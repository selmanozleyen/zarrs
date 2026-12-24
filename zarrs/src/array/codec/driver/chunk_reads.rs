//! Multi-chunk reads for callers that hold a codec chain and a storage handle rather than an
//! [`Array`](crate::array::Array).
//!
//! [`retrieve_chunks_into`] reads and decodes the chunks of one read on Rayon, sharing its threads.

use std::ops::ControlFlow;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use maybe_send_sync::{MaybeSend, MaybeSync};
#[cfg(not(target_arch = "wasm32"))]
use rayon::iter::ParallelIterator;
use zarrs_chunk_grid::Indexer;
use zarrs_codec::plan::{
    ByteSource, DecodeRequest, PlanIndexer, PrepareDecode, PreparedDecoder, Task, TaskTarget,
    TaskValue,
};
use zarrs_codec::{
    ArrayBytesTarget, ArrayCodecTraits, ArrayToBytesCodecTraits, CodecError, CodecOptions,
    CowBytes, copy_fill_value_into,
};
use zarrs_storage::{Bytes, ReadHints, StorageError, StoreKey, SyncReadableStorageTraits};

use super::{drive, drive_prepare_then};
use crate::IntoConcurrentLimitIterator;
use crate::array::codec::CodecIoError;
use crate::array::codec::planned_partial_decoder::{
    NoExternalHandle, expect_prepared_value, plan_and_drive_decode_into_sync,
    plan_and_drive_ranged_whole_decode_into_sync, should_ranged_whole_decode,
};
use crate::array::{ChunkShape, CodecChainBound, Resources};

/// The error of a [`retrieve_chunks_into`] read: the key of the chunk that failed, and why.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
#[error("{key}: {source}")]
pub struct ChunkReadError {
    /// The store key of the chunk that failed.
    pub key: StoreKey,
    /// Why it failed.
    #[source]
    pub source: CodecIoError,
}

impl From<ChunkReadError> for crate::array::ArrayError {
    fn from(err: ChunkReadError) -> Self {
        err.source.into()
    }
}

impl ChunkReadError {
    fn new(key: &StoreKey, source: impl Into<CodecIoError>) -> Self {
        Self {
            key: key.clone(),
            source: source.into(),
        }
    }
}

/// One chunk of a [`retrieve_chunks_into`] read.
pub struct ChunkRead<'a> {
    /// The store key of the encoded chunk.
    pub key: StoreKey,
    /// The shape of the chunk.
    pub shape: ChunkShape,
    /// The elements of the chunk to read, e.g. an [`ArraySubset`](crate::array::ArraySubset) or a
    /// box list such as `Vec<ArraySubset>`.
    pub indexer: PlanIndexer<'a>,
    /// Where the elements of `indexer` are written, with as many elements as `indexer`.
    ///
    /// The targets of the chunks of a read must be disjoint.
    pub target: ArrayBytesTarget<'a>,
    /// A slot for the chunk's prepared decoder, kept by the caller across reads of a chunk that
    /// does not change (see [`PreparedSlot`]).
    pub prepared: Option<&'a PreparedSlot>,
}

/// A chunk's prepared decoder, kept across partial reads of a chunk that does not change.
///
/// A partial read of a chunk fills an empty slot with its prepared decoder if that decoder still
/// reads the chunk (for a shard: its decoded index), and plans from a filled slot without
/// preparing it again. A decoder that holds all of the chunk (a whole fetched chunk) or knows it
/// is missing is not kept, so a slot holds no chunk data and a chunk written later is seen. A read
/// that finds the chunk changed since its decoder was prepared empties the slot.
#[derive(Debug, Default)]
pub struct PreparedSlot(Mutex<Option<Arc<dyn PreparedDecoder>>>);

impl PreparedSlot {
    /// Create an empty slot.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if the slot holds a prepared decoder.
    #[must_use]
    pub fn is_filled(&self) -> bool {
        self.get().is_some()
    }

    fn get(&self) -> Option<Arc<dyn PreparedDecoder>> {
        lock(&self.0).clone()
    }

    fn fill(&self, prepared: &Arc<dyn PreparedDecoder>) {
        if prepared.needs_external_io() {
            lock(&self.0).get_or_insert_with(|| Arc::clone(prepared));
        }
    }

    fn clear(&self) {
        lock(&self.0).take();
    }
}

/// Retrieve the elements of each of `reads` into its target with the codecs `codecs`, reading the
/// chunks from `storage`.
///
/// The chunks are read and decoded on Rayon, sharing the [`Resources::compute_target`] threads (at
/// least two each with at most half as many chunks as threads; a single chunk on the calling
/// thread).
///
/// A chunk that changes between the requests of its read (a store with conditional reads reports
/// [`StorageError::PreconditionFailed`]) is read again whole.
///
/// # Errors
/// Returns a [`ChunkReadError`] naming the chunk if reading or decoding a chunk fails, or an
/// indexer or target does not match its chunk.
pub fn retrieve_chunks_into(
    codecs: &Arc<CodecChainBound>,
    storage: &Arc<dyn SyncReadableStorageTraits>,
    reads: Vec<ChunkRead<'_>>,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<(), ChunkReadError> {
    let reads: Vec<Mutex<Option<ChunkRead<'_>>>> = reads
        .into_iter()
        .map(|read| Mutex::new(Some(read)))
        .collect();
    retrieve_chunks_with(
        codecs,
        storage,
        reads.len(),
        &|index| Ok(lock(&reads[index]).take().expect("each chunk is read once")),
        options,
        resources,
    )
}

/// [`retrieve_chunks_into`] for `num_chunks` chunks, each [`ChunkRead`] made by `read` from its
/// index only when the chunk starts, so a read holds the description of a few chunks at a time.
pub(crate) fn retrieve_chunks_with<'a, E, R>(
    codecs: &Arc<CodecChainBound>,
    storage: &Arc<dyn SyncReadableStorageTraits>,
    num_chunks: usize,
    read: &R,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<(), E>
where
    E: From<ChunkReadError> + MaybeSend,
    R: Fn(usize) -> Result<ChunkRead<'a>, E> + MaybeSync,
{
    if num_chunks == 0 {
        return Ok(());
    }
    let threads = match resources.compute_target() {
        0 => rayon::current_num_threads(),
        target => target,
    }
    .max(1);
    let decoders = threads.min(num_chunks);
    let reader = ChunkReader {
        codecs,
        storage,
        read_hints: storage.read_hints(),
        options,
    };

    // The chunks share the threads (a single chunk on this thread); the reads of a chunk may
    // overlap
    let chunk_resources = resources.clone().with_compute_target(threads / decoders);
    (0..num_chunks)
        .concurrent_limit(decoders)
        .try_for_each(|index| -> Result<(), E> {
            let mut chunk = read(index)?;
            Ok(reader.run(&mut chunk, &chunk_resources)?)
        })
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

struct ChunkReader<'r> {
    codecs: &'r Arc<CodecChainBound>,
    storage: &'r Arc<dyn SyncReadableStorageTraits>,
    read_hints: ReadHints,
    options: &'r CodecOptions,
}

/// The planned partial decode of a chunk.
enum PlannedRead<'a, 's> {
    /// Ready to drive.
    Task(Task<'a>),
    /// Prepare the decoder with `prepare`, keep it in `slot`, then plan `request` from it.
    Prepare {
        prepare: Task<'static>,
        slot: &'s PreparedSlot,
        request: DecodeRequest<'a>,
    },
}

impl ChunkReader<'_> {
    /// Returns `true` if `read` is read with one request and decoded whole.
    fn fetches_whole(&self, indexer: &dyn Indexer, shape: &ChunkShape) -> bool {
        Self::covers(indexer, shape)
            && !should_ranged_whole_decode(self.codecs, self.read_hints, shape)
    }

    fn covers(indexer: &dyn Indexer, shape: &ChunkShape) -> bool {
        indexer.covers_array(bytemuck::must_cast_slice(shape.as_slice()))
    }

    /// Plan the partial decode of `request` of a chunk with `shape`, from its prepared decoder
    /// if `slot` holds one.
    fn plan_partial<'a, 's>(
        &self,
        shape: &ChunkShape,
        request: DecodeRequest<'a>,
        slot: Option<&'s PreparedSlot>,
    ) -> Result<PlannedRead<'a, 's>, CodecError> {
        let codec: Arc<dyn ArrayToBytesCodecTraits> = self.codecs.clone();
        let Some(slot) = slot else {
            return Ok(PlannedRead::Task(codec.plan_decode(
                ByteSource::external(),
                shape,
                request,
                self.options,
            )?));
        };
        if let Some(prepared) = slot.get() {
            return Ok(PlannedRead::Task(
                prepared.plan_decode(request, self.options)?,
            ));
        }
        match codec.prepare_decode(ByteSource::external(), shape, self.options)? {
            PrepareDecode::Ready(prepared) => {
                slot.fill(&prepared);
                Ok(PlannedRead::Task(
                    prepared.plan_decode(request, self.options)?,
                ))
            }
            PrepareDecode::Plan(prepare) => Ok(PlannedRead::Prepare {
                prepare,
                slot,
                request,
            }),
        }
    }

    /// The continuation of a prepare step: keep the decoder in `slot`, plan `request` from it.
    fn then_plan<'a>(
        &self,
        slot: &PreparedSlot,
        request: DecodeRequest<'a>,
    ) -> impl FnOnce(TaskValue<'static>) -> Result<ControlFlow<(), Task<'a>>, CodecError> {
        let options = *self.options;
        move |value| {
            let prepared = expect_prepared_value(value)?;
            slot.fill(&prepared);
            Ok(ControlFlow::Continue(
                prepared.plan_decode(request, &options)?,
            ))
        }
    }

    /// Read and decode `read` into its target.
    fn run(&self, read: &mut ChunkRead<'_>, resources: &Resources) -> Result<(), ChunkReadError> {
        self.run_inner(read, resources)
            .map_err(|err| ChunkReadError::new(&read.key, err))
    }

    fn run_inner(
        &self,
        read: &mut ChunkRead<'_>,
        resources: &Resources,
    ) -> Result<(), CodecIoError> {
        if self.fetches_whole(read.indexer.as_indexer(), &read.shape) {
            let bytes = self.storage.get(&read.key)?;
            return decode_whole(
                self.codecs,
                bytes,
                &read.shape,
                &mut read.target,
                self.options,
                resources,
            );
        }
        match self.run_planned(read, resources) {
            // The chunk changed between the requests of the read: read and decode all of it
            Err(CodecIoError::Storage(StorageError::PreconditionFailed(_))) => {
                self.reread(read, resources)
            }
            result => result,
        }
    }

    /// Read and decode `read`, which is not fetched whole, with a planned drive.
    fn run_planned(
        &self,
        read: &mut ChunkRead<'_>,
        resources: &Resources,
    ) -> Result<(), CodecIoError> {
        let handle = (Arc::clone(self.storage), read.key.clone());
        if Self::covers(read.indexer.as_indexer(), &read.shape) {
            return plan_and_drive_ranged_whole_decode_into_sync(
                self.codecs.clone(),
                &handle,
                &read.shape,
                &mut read.target,
                self.options,
                resources,
            );
        }
        let request = DecodeRequest {
            indexer: PlanIndexer::Borrowed(read.indexer.as_indexer()),
            target: TaskTarget::Into(read.target.reborrow()),
        };
        match self.plan_partial(&read.shape, request, read.prepared)? {
            PlannedRead::Task(task) => drive(task, &handle, self.options, resources).map(drop),
            // One drive, so the index and data reads share prefetch and version state
            PlannedRead::Prepare {
                prepare,
                slot,
                request,
            } => drive_prepare_then(
                prepare,
                &handle,
                self.options,
                resources,
                self.then_plan(slot, request),
            )
            .map(drop),
        }
    }

    /// Read all of `read`'s chunk with one request and decode its elements, as when the chunk
    /// changed between the requests of a planned read.
    fn reread(&self, read: &mut ChunkRead<'_>, resources: &Resources) -> Result<(), CodecIoError> {
        // The decoder prepared for the chunk before it changed no longer reads it
        if let Some(slot) = read.prepared {
            slot.clear();
        }
        let source = match self.storage.get(&read.key)? {
            Some(encoded) => ByteSource::memory(CowBytes::Shared(encoded)),
            None => ByteSource::missing(),
        };
        plan_and_drive_decode_into_sync(
            self.codecs.clone(),
            source,
            &NoExternalHandle,
            &read.shape,
            read.indexer.as_indexer(),
            &mut read.target,
            self.options,
            resources,
        )
    }
}

/// Decode the whole chunk `bytes` with `shape` (the fill value if [`None`]) into `target`.
fn decode_whole(
    codecs: &CodecChainBound,
    bytes: Option<Bytes>,
    shape: &ChunkShape,
    target: &mut ArrayBytesTarget<'_>,
    options: &CodecOptions,
    resources: &Resources,
) -> Result<(), CodecIoError> {
    if let Some(bytes) = bytes {
        codecs.decode_into(
            CowBytes::Shared(bytes).into(),
            shape,
            target,
            options,
            resources.compute(),
        )?;
    } else {
        copy_fill_value_into(
            codecs.data_type(),
            codecs
                .fill_value()
                .ok_or(zarrs_codec::CodecError::UndefinedFillValue)?,
            target,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use unsafe_cell_slice::UnsafeCellSlice;
    use zarrs_storage::store::MemoryStore;

    use super::*;
    use crate::array::{ArrayBuilder, ArrayBytesFixedDisjointView, ArraySubset, data_type};

    /// Read box lists and whole chunks of a sharded and an unsharded array, with at least twice as
    /// many decode threads as chunks and fewer.
    #[test]
    fn retrieve_chunks_into_box_lists() -> Result<(), Box<dyn std::error::Error>> {
        for (sharded, threads) in itertools::iproduct!([false, true], [2, 6]) {
            let store = Arc::new(MemoryStore::default());
            let mut builder = ArrayBuilder::new(vec![12, 8], vec![4, 8], data_type::uint16(), 7u16);
            if sharded {
                builder.subchunk_shape(vec![2, 4]);
            }
            let array = builder.build(store.clone(), "/array")?;
            let data: Vec<u16> = (0..96).collect();
            // Leave the last chunk missing, so it reads as the fill value
            array.store_array_subset(&[0..8, 0..8], &data[..64], &Resources::default())?;
            let storage: Arc<dyn SyncReadableStorageTraits> = store;
            let codecs = array.codecs_bound();

            // Chunk 0: rows 1, 2 and 3; chunk 1: all of it, as one subset, so it is fetched whole;
            // chunk 2 (missing): rows 0 and 3, columns 2..6
            let boxes: Vec<(Vec<u64>, Vec<ArraySubset>)> = vec![
                (
                    vec![0, 0],
                    vec![
                        ArraySubset::new_with_ranges(&[3..4, 0..8]),
                        ArraySubset::new_with_ranges(&[1..3, 0..8]),
                    ],
                ),
                (
                    vec![1, 0],
                    vec![ArraySubset::new_with_ranges(&[0..4, 0..8])],
                ),
                (
                    vec![2, 0],
                    vec![
                        ArraySubset::new_with_ranges(&[0..1, 2..6]),
                        ArraySubset::new_with_ranges(&[3..4, 2..6]),
                    ],
                ),
            ];
            let mut expected: Vec<u16> = Vec::new();
            for (chunk, chunk_boxes) in &boxes {
                for subset in chunk_boxes {
                    let start = [subset.start()[0] + chunk[0] * 4, subset.start()[1]];
                    let subset = ArraySubset::new_with_start_shape(start, subset.shape())?;
                    expected.extend(
                        array.retrieve_array_subset::<Vec<u16>>(&subset, &Resources::default())?,
                    );
                }
            }
            assert_eq!(&expected[expected.len() - 8..], &[7u16; 8]);

            let mut output = vec![0u8; expected.len() * 2];
            let output_shape = [expected.len() as u64];
            let cells = UnsafeCellSlice::new(&mut output);
            let mut offset = 0u64;
            let mut reads = Vec::new();
            for (chunk, chunk_boxes) in &boxes {
                let len: u64 = chunk_boxes.iter().map(ArraySubset::num_elements).sum();
                // SAFETY: the output segments of the chunks are disjoint
                let view = unsafe {
                    ArrayBytesFixedDisjointView::new(
                        cells,
                        2,
                        &output_shape,
                        ArraySubset::new_with_ranges(&[offset..offset + len]),
                    )?
                };
                offset += len;
                reads.push(ChunkRead {
                    key: array.chunk_key(chunk)?,
                    shape: array.chunk_shape(chunk)?,
                    indexer: match chunk_boxes.as_slice() {
                        [subset] => PlanIndexer::Borrowed(subset),
                        _ => PlanIndexer::Borrowed(chunk_boxes),
                    },
                    target: ArrayBytesTarget::from(view),
                    prepared: None,
                });
            }
            let resources = Resources::default()
                .with_compute_target(threads)
                .with_io_target(8);
            retrieve_chunks_into(
                &codecs,
                &storage,
                reads,
                &CodecOptions::default(),
                &resources,
            )?;
            let output: Vec<u16> = output
                .chunks_exact(2)
                .map(|b| u16::from_ne_bytes([b[0], b[1]]))
                .collect();
            assert_eq!(output, expected, "sharded={sharded} threads={threads}");
        }
        Ok(())
    }

    /// A failed read names its chunk.
    #[test]
    fn retrieve_chunks_into_names_the_failed_chunk() -> Result<(), Box<dyn std::error::Error>> {
        let store = Arc::new(MemoryStore::default());
        let mut builder = ArrayBuilder::new(vec![8, 8], vec![4, 8], data_type::uint16(), 0u16);
        builder.subchunk_shape(vec![2, 4]);
        let array = builder.build(store.clone(), "/array")?;
        let key = array.chunk_key(&[1, 0])?;
        // Too short to hold the shard index
        zarrs_storage::SyncWritableStorageTraits::set(store.as_ref(), &key, vec![0u8; 3].into())?;
        let storage: Arc<dyn SyncReadableStorageTraits> = store;
        let boxes = vec![ArraySubset::new_with_ranges(&[1..2, 2..6])];
        let mut output = vec![0u8; 8];
        // SAFETY: this is the only view of `output`
        let view = unsafe {
            ArrayBytesFixedDisjointView::new(
                UnsafeCellSlice::new(&mut output),
                2,
                &[4],
                ArraySubset::new_with_shape(vec![4]),
            )?
        };
        let read = ChunkRead {
            key: key.clone(),
            shape: array.chunk_shape(&[1, 0])?,
            indexer: PlanIndexer::Borrowed(&boxes),
            target: ArrayBytesTarget::from(view),
            prepared: None,
        };
        let err = retrieve_chunks_into(
            &array.codecs_bound(),
            &storage,
            vec![read],
            &CodecOptions::default(),
            &Resources::default(),
        )
        .unwrap_err();
        assert_eq!(err.key, key);
        assert!(err.to_string().starts_with(key.as_str()), "{err}");
        Ok(())
    }

    /// Read `boxes` of the chunk at `chunk` of `array` twice with one prepared slot, returning the
    /// output and the store requests of each read.
    fn read_twice_with_slot(
        array: &crate::array::Array<MemoryStore>,
        store: Arc<MemoryStore>,
        chunk: &[u64],
        boxes: &Vec<ArraySubset>,
        slot: &PreparedSlot,
    ) -> Result<(Vec<u16>, [usize; 2]), Box<dyn std::error::Error>> {
        use zarrs_storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;

        let metrics = Arc::new(PerformanceMetricsStorageAdapter::new(store));
        let storage: Arc<dyn SyncReadableStorageTraits> = metrics.clone();
        let len = usize::try_from(Indexer::len(boxes))?;
        let mut requests = [0; 2];
        let mut output = vec![0u8; len * 2];
        for requests in &mut requests {
            // SAFETY: this is the only view of `output`
            let view = unsafe {
                ArrayBytesFixedDisjointView::new(
                    UnsafeCellSlice::new(&mut output),
                    2,
                    &[len as u64],
                    ArraySubset::new_with_shape(vec![len as u64]),
                )?
            };
            let before = metrics.reads();
            retrieve_chunks_into(
                &array.codecs_bound(),
                &storage,
                vec![ChunkRead {
                    key: array.chunk_key(chunk)?,
                    shape: array.chunk_shape(chunk)?,
                    indexer: PlanIndexer::Borrowed(boxes),
                    target: ArrayBytesTarget::from(view),
                    prepared: Some(slot),
                }],
                &CodecOptions::default(),
                &Resources::default(),
            )?;
            *requests = metrics.reads() - before;
        }
        let output = output
            .chunks_exact(2)
            .map(|b| u16::from_ne_bytes([b[0], b[1]]))
            .collect();
        Ok((output, requests))
    }

    /// A shard's slot keeps its index, so a second read skips the index request. A missing shard
    /// and a compressed unsharded chunk leave the slot empty.
    #[test]
    fn retrieve_chunks_into_keeps_only_shard_indexes() -> Result<(), Box<dyn std::error::Error>> {
        let boxes = vec![
            ArraySubset::new_with_ranges(&[1..2, 0..8]),
            ArraySubset::new_with_ranges(&[6..7, 0..8]),
        ];
        let data: Vec<u16> = (0..64).collect();
        let expected = [&data[8..16], &data[48..56]].concat();
        for sharded in [true, false] {
            let store = Arc::new(MemoryStore::default());
            let mut builder = ArrayBuilder::new(vec![16, 8], vec![8, 8], data_type::uint16(), 7u16);
            if sharded {
                builder.subchunk_shape(vec![2, 8]);
            } else {
                // Partially decoded by decoding the whole chunk, which its slot must not keep
                builder.bytes_to_bytes_codecs(vec![Arc::new(crate::array::codec::ZstdCodec::new(
                    1, false,
                ))]);
            }
            let array = builder.build(store.clone(), "/array")?;
            array.store_array_subset(&[0..8, 0..8], &data, &Resources::default())?;

            let slot = PreparedSlot::new();
            let (output, requests) =
                read_twice_with_slot(&array, store.clone(), &[0, 0], &boxes, &slot)?;
            assert_eq!(output, expected);
            assert_eq!(slot.is_filled(), sharded);
            if sharded {
                assert_eq!(requests[0], requests[1] + 1, "{requests:?}");
            }

            // Chunk 1 was never written
            let slot = PreparedSlot::new();
            let (output, _) = read_twice_with_slot(&array, store, &[1, 0], &boxes, &slot)?;
            assert_eq!(output, vec![7u16; 16]);
            assert!(!slot.is_filled());
        }
        Ok(())
    }
}
