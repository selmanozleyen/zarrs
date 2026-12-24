//! Multi-chunk reads for callers that hold a codec chain and a storage handle rather than an
//! [`Array`](crate::array::Array).
//!
//! [`retrieve_chunks_into`] reads and decodes the chunks of one read on Rayon, sharing its threads.
//! Each chunk is first read without waiting for data I/O while the store serves such reads (e.g.
//! from the OS page cache, see
//! [`try_get_partial_many`](SyncReadableStorageTraits::try_get_partial_many)), then, if they would
//! wait, with requests coalesced for reads that wait.

use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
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
use zarrs_storage::byte_range::ByteRangeIterator;
use zarrs_storage::{
    Bytes, PartialReadMeta, PartialReadOptions, ReadHints, StorageError, StoreKey,
    SyncBytesIterator, SyncMaybeBytesIterator, SyncReadableStorageTraits, TryRead,
};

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
/// Each chunk is first read without waiting for data I/O while the store serves such reads
/// ([`try_get_partial_many`](SyncReadableStorageTraits::try_get_partial_many), e.g. from the page
/// cache), with requests coalesced as the store hints ([`ReadHints::coalescing`]). A chunk the
/// store does not serve so is then read with waiting, on the same thread, with requests coalesced
/// by [`Resources::read_coalescing`] if set, else by the store's hint for reads that block
/// ([`ReadHints::blocking_coalescing`]) if the store answered that its reads would block or could
/// not tell, else by [`ReadHints::coalescing`].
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

    let cached = CachedReads::new(&reader);

    // The chunks share the threads (a single chunk on this thread); the reads of a chunk may
    // overlap
    let chunk_resources = resources.clone().with_compute_target(threads / decoders);
    (0..num_chunks)
        .concurrent_limit(decoders)
        .try_for_each(|index| -> Result<(), E> {
            let mut chunk = read(index)?;
            let tried = cached.read(&mut chunk, &chunk_resources)?;
            if tried == Tried::Served {
                return Ok(());
            }
            let resources = tried.resources(&chunk_resources, reader.read_hints);
            Ok(reader.run(&mut chunk, &resources)?)
        })
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Reads of chunks that do not wait for data I/O, until the store answers that it never serves
/// one.
struct CachedReads<'r> {
    reader: &'r ChunkReader<'r>,
    supported: AtomicBool,
}

impl<'r> CachedReads<'r> {
    fn new(reader: &'r ChunkReader<'r>) -> Self {
        Self {
            reader,
            supported: AtomicBool::new(true),
        }
    }

    /// Read and decode `read` on this thread if the store serves all of its reads without waiting.
    ///
    /// If it does not, the chunk is unread and its target partly written. A decoder prepared by
    /// this read is not kept, so the read that waits prepares its own, pinned to the version of
    /// the chunk it reads.
    fn read(
        &self,
        read: &mut ChunkRead<'_>,
        resources: &Resources,
    ) -> Result<Tried, ChunkReadError> {
        let Some(try_reads) = self.try_reads() else {
            return Ok(Tried::Unsupported);
        };
        let storage: Arc<dyn SyncReadableStorageTraits> = try_reads.clone();
        let reader = ChunkReader {
            storage: &storage,
            ..*self.reader
        };
        let prepared = read.prepared.filter(|slot| !slot.is_filled());
        let result = reader.run(read, &Self::resources(resources));
        self.finish(&try_reads, prepared, result)
    }

    /// A store that serves only the reads of `self`'s store that do not wait, while it serves
    /// any.
    fn try_reads(&self) -> Option<Arc<TryReads>> {
        self.supported.load(Ordering::Relaxed).then(|| {
            Arc::new(TryReads {
                storage: Arc::clone(self.reader.storage),
                read_hints: self.reader.read_hints,
                outcome: AtomicU8::new(SERVED),
            })
        })
    }

    /// The resources of a read that does not wait: requests that do not wait cost little, so on
    /// the thread that reads, coalesced as the store hints, not as the caller's coalescing, which
    /// is for reads that wait.
    fn resources(resources: &Resources) -> Resources {
        resources
            .clone()
            .with_read_coalescing(None)
            .with_sync_io_pool_threshold(None)
    }

    /// What the read with `try_reads` found, given its `result`: a chunk not served is to be read
    /// again with waiting, without the decoder `prepared` by this read.
    fn finish<E>(
        &self,
        try_reads: &TryReads,
        prepared: Option<&PreparedSlot>,
        result: Result<(), E>,
    ) -> Result<Tried, E> {
        let tried = match try_reads.outcome.load(Ordering::Relaxed) {
            SERVED => return result.map(|()| Tried::Served),
            UNSUPPORTED => {
                self.supported.store(false, Ordering::Relaxed);
                Tried::Unsupported
            }
            _ => Tried::WouldBlock,
        };
        if let Some(slot) = prepared {
            slot.clear();
        }
        Ok(tried)
    }
}

/// What a read of a chunk that does not wait found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tried {
    /// The store served all of its reads.
    Served,
    /// The store answered that a read would block, so the chunk's reads wait for data I/O.
    WouldBlock,
    /// The store does not serve reads that do not wait: whether the chunk's reads wait is unknown.
    Unsupported,
}

impl Tried {
    /// The resources of the read that waits of a chunk that was not served: its requests
    /// coalesced by [`ReadHints::blocking_coalescing`] if the store answered they would block, or
    /// could not tell (as they may), unless the caller sets [`Resources::read_coalescing`].
    fn resources(self, resources: &Resources, hints: ReadHints) -> Resources {
        match (self, hints.blocking_coalescing) {
            (Self::WouldBlock | Self::Unsupported, Some(blocking))
                if resources.read_coalescing().is_none() =>
            {
                resources.clone().with_read_coalescing(Some(blocking))
            }
            _ => resources.clone(),
        }
    }
}

/// The outcomes of the reads of a [`TryReads`]: all served, one would wait, or one found the store
/// never serves a read that does not wait.
const SERVED: u8 = 0;
const WOULD_WAIT: u8 = 1;
const UNSUPPORTED: u8 = 2;

/// A store that serves only reads that do not wait for data I/O; one that would fails, noting it.
struct TryReads {
    storage: Arc<dyn SyncReadableStorageTraits>,
    read_hints: ReadHints,
    outcome: AtomicU8,
}

impl TryReads {
    /// Note the outcome of a read that is not served, and fail it.
    fn not_served(&self, outcome: u8) -> StorageError {
        self.outcome.fetch_max(outcome, Ordering::Relaxed);
        StorageError::Other("a read would wait for data I/O".to_string())
    }
}

impl SyncReadableStorageTraits for TryReads {
    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<SyncMaybeBytesIterator<'a>, StorageError> {
        Ok(self
            .get_partial_many_with_meta(key, byte_ranges, &PartialReadOptions::default())?
            .map(|(bytes, _)| bytes))
    }

    #[allow(clippy::wildcard_enum_match_arm)]
    fn get_partial_many_with_meta<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
        options: &PartialReadOptions<'_>,
    ) -> Result<Option<(SyncBytesIterator<'a>, PartialReadMeta)>, StorageError> {
        match self.storage.try_get_partial_many(key, byte_ranges, options) {
            Ok(TryRead::Ready(read)) => Ok(read),
            Ok(TryRead::Unsupported) => Err(self.not_served(UNSUPPORTED)),
            // `WouldBlock`, an answer added later, or an error, which the read that waits meets
            // again if it is not transient
            _ => Err(self.not_served(WOULD_WAIT)),
        }
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        // The size a read of no byte ranges reports
        match self.get_partial_many_with_meta(
            key,
            Box::new(std::iter::empty()),
            &PartialReadOptions::default(),
        )? {
            None => Ok(None),
            Some((_, meta)) => match meta.total_size {
                Some(size) => Ok(Some(size)),
                None => Err(self.not_served(WOULD_WAIT)),
            },
        }
    }

    fn supports_get_partial(&self) -> bool {
        self.read_hints.supports_get_partial
    }

    fn read_hints(&self) -> ReadHints {
        self.read_hints
    }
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
    #[cfg(feature = "async")]
    use std::time::Duration;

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

    /// A store whose every request takes `delay`.
    ///
    /// It serves a read that does not wait of the keys of `serves`, if set, and answers that it
    /// never serves one otherwise.
    #[cfg(feature = "async")]
    struct SlowStore {
        inner: Arc<MemoryStore>,
        delay: Duration,
        coalescing: Mutex<Option<zarrs_storage::ReadCoalescing>>,
        blocking_coalescing: Mutex<Option<zarrs_storage::ReadCoalescing>>,
        /// The byte ranges of each read that waits and each read served without waiting.
        ranges: Mutex<(Vec<usize>, Vec<usize>)>,
        fails: Mutex<Option<StoreKey>>,
        serves: Mutex<Option<Vec<StoreKey>>>,
        /// The reads that do not wait asked for.
        tries: std::sync::atomic::AtomicUsize,
    }

    #[cfg(feature = "async")]
    impl SlowStore {
        fn new(inner: Arc<MemoryStore>, delay: Duration) -> Self {
            Self {
                inner,
                delay,
                coalescing: Mutex::new(None),
                blocking_coalescing: Mutex::new(None),
                ranges: Mutex::default(),
                fails: Mutex::new(None),
                serves: Mutex::new(None),
                tries: 0.into(),
            }
        }
    }

    #[cfg(feature = "async")]
    impl SyncReadableStorageTraits for SlowStore {
        fn get_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: zarrs_storage::byte_range::ByteRangeIterator<'a>,
        ) -> Result<zarrs_storage::SyncMaybeBytesIterator<'a>, zarrs_storage::StorageError>
        {
            std::thread::sleep(self.delay);
            if self.fails.lock().unwrap().as_ref() == Some(key) {
                return Err(zarrs_storage::StorageError::Other("failed".to_string()));
            }
            let byte_ranges: Vec<_> = byte_ranges.collect();
            self.ranges.lock().unwrap().0.push(byte_ranges.len());
            SyncReadableStorageTraits::get_partial_many(
                self.inner.as_ref(),
                key,
                Box::new(byte_ranges.into_iter()),
            )
        }

        fn try_get_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: zarrs_storage::byte_range::ByteRangeIterator<'a>,
            options: &PartialReadOptions<'_>,
        ) -> Result<
            TryRead<Option<(SyncBytesIterator<'a>, PartialReadMeta)>>,
            zarrs_storage::StorageError,
        > {
            use std::sync::atomic::Ordering::SeqCst;
            self.tries.fetch_add(1, SeqCst);
            let Some(serves) = self.serves.lock().unwrap().clone() else {
                return Ok(TryRead::Unsupported);
            };
            let byte_ranges: Vec<_> = byte_ranges.collect();
            if !serves.contains(key) {
                return Ok(TryRead::WouldBlock);
            }
            if self.fails.lock().unwrap().as_ref() == Some(key) {
                return Err(zarrs_storage::StorageError::Other("failed".to_string()));
            }
            self.ranges.lock().unwrap().1.push(byte_ranges.len());
            self.inner
                .try_get_partial_many(key, Box::new(byte_ranges.into_iter()), options)
        }

        fn read_hints(&self) -> ReadHints {
            ReadHints::default()
                .with_supports_get_partial(true)
                .with_coalescing(*self.coalescing.lock().unwrap())
                .with_blocking_coalescing(*self.blocking_coalescing.lock().unwrap())
        }

        fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, zarrs_storage::StorageError> {
            SyncReadableStorageTraits::size_key(self.inner.as_ref(), key)
        }

        fn supports_get_partial(&self) -> bool {
            true
        }
    }

    /// Read the 8 chunks (of 4 rows) of a sharded or unsharded array of 32 rows from `storage`,
    /// with `decoders` decoders, and check them.
    #[cfg(feature = "async")]
    fn read_eight_chunks(
        array: &crate::array::Array<MemoryStore>,
        storage: &Arc<dyn SyncReadableStorageTraits>,
        resources: &Resources,
    ) -> Result<(), ChunkReadError> {
        let mut output = vec![0u8; 256 * 2];
        let cells = UnsafeCellSlice::new(&mut output);
        let mut reads = Vec::new();
        for chunk in 0..8u64 {
            // SAFETY: the output segments of the chunks are disjoint
            let view = unsafe {
                ArrayBytesFixedDisjointView::new(
                    cells,
                    2,
                    &[256],
                    ArraySubset::new_with_ranges(&[chunk * 32..(chunk + 1) * 32]),
                )
                .unwrap()
            };
            reads.push(ChunkRead {
                key: array.chunk_key(&[chunk, 0]).unwrap(),
                shape: array.chunk_shape(&[chunk, 0]).unwrap(),
                indexer: PlanIndexer::Borrowed(&*ROWS),
                target: ArrayBytesTarget::from(view),
                prepared: None,
            });
        }
        retrieve_chunks_into(
            &array.codecs_bound(),
            storage,
            reads,
            &CodecOptions::default(),
            resources,
        )?;
        let output: Vec<u16> = output
            .chunks_exact(2)
            .map(|b| u16::from_ne_bytes([b[0], b[1]]))
            .collect();
        assert_eq!(output, (0..256).collect::<Vec<u16>>());
        Ok(())
    }

    /// Rows 0..2 and 2..4 of a chunk of 4 rows of 8, as two boxes.
    #[cfg(feature = "async")]
    static ROWS: std::sync::LazyLock<Vec<ArraySubset>> = std::sync::LazyLock::new(|| {
        vec![
            ArraySubset::new_with_ranges(&[0..2, 0..8]),
            ArraySubset::new_with_ranges(&[2..4, 0..8]),
        ]
    });

    /// An array of 32 rows of 8, in 8 chunks of 4 rows, sharded into subchunks of 2 rows or not.
    #[cfg(feature = "async")]
    fn eight_chunks(
        sharded: bool,
    ) -> Result<(Arc<MemoryStore>, crate::array::Array<MemoryStore>), Box<dyn std::error::Error>>
    {
        let store = Arc::new(MemoryStore::default());
        let mut builder = ArrayBuilder::new(vec![32, 8], vec![4, 8], data_type::uint16(), 0u16);
        if sharded {
            builder.subchunk_shape(vec![2, 8]);
        }
        let array = builder.build(store.clone(), "/array")?;
        let data: Vec<u16> = (0..256).collect();
        array.store_array_subset(&[0..32, 0..8], &data, &Resources::default())?;
        Ok((store, array))
    }

    /// A store that never serves a read that does not wait is asked no more than once per chunk
    /// read at once (2 decoders here, for 8 chunks), and a chunk that fails in a read that does not
    /// wait fails the read, naming it.
    #[cfg(feature = "async")]
    #[test]
    fn retrieve_chunks_into_reads_without_waiting_until_unsupported()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::sync::atomic::Ordering::SeqCst;
        let (store, array) = eight_chunks(true)?;
        let slow = Arc::new(SlowStore::new(store, Duration::from_millis(1)));
        let storage: Arc<dyn SyncReadableStorageTraits> = slow.clone();
        let resources = Resources::default()
            .with_compute_target(2)
            .with_io_target(2);
        read_eight_chunks(&array, &storage, &resources)?;
        let tries = slow.tries.load(SeqCst);
        assert!((1..=2).contains(&tries), "{tries} reads that do not wait");

        let keys: Vec<StoreKey> = (0..8)
            .map(|chunk| array.chunk_key(&[chunk, 0]))
            .collect::<Result<_, _>>()?;
        *slow.serves.lock().unwrap() = Some(keys.clone());
        *slow.fails.lock().unwrap() = Some(keys[5].clone());
        let err = read_eight_chunks(&array, &storage, &resources).unwrap_err();
        assert_eq!(err.key, keys[5]);
        Ok(())
    }

    /// A read of the chunks of an array in a filesystem store, just written, is served without
    /// waiting from the page cache where the store serves such reads (on Linux).
    #[cfg(feature = "async")]
    #[test]
    fn retrieve_chunks_into_from_a_filesystem() -> Result<(), Box<dyn std::error::Error>> {
        use std::sync::atomic::AtomicUsize;

        /// A store that counts the reads it serves without waiting.
        struct Counting(Arc<dyn SyncReadableStorageTraits>, AtomicUsize);
        impl SyncReadableStorageTraits for Counting {
            fn get_partial_many<'a>(
                &'a self,
                key: &StoreKey,
                byte_ranges: ByteRangeIterator<'a>,
            ) -> Result<SyncMaybeBytesIterator<'a>, StorageError> {
                self.0.get_partial_many(key, byte_ranges)
            }
            fn try_get_partial_many<'a>(
                &'a self,
                key: &StoreKey,
                byte_ranges: ByteRangeIterator<'a>,
                options: &PartialReadOptions<'_>,
            ) -> Result<TryRead<Option<(SyncBytesIterator<'a>, PartialReadMeta)>>, StorageError>
            {
                let read = self.0.try_get_partial_many(key, byte_ranges, options)?;
                if matches!(read, TryRead::Ready(_)) {
                    self.1.fetch_add(1, Ordering::Relaxed);
                }
                Ok(read)
            }
            fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
                self.0.size_key(key)
            }
            fn supports_get_partial(&self) -> bool {
                true
            }
            fn read_hints(&self) -> ReadHints {
                self.0.read_hints()
            }
        }

        for sharded in [false, true] {
            let dir = tempfile::tempdir()?;
            let store = Arc::new(zarrs_filesystem::FilesystemStore::new(dir.path())?);
            let mut builder = ArrayBuilder::new(vec![32, 8], vec![4, 8], data_type::uint16(), 0u16);
            if sharded {
                builder.subchunk_shape(vec![2, 8]);
            }
            let array = builder.build(store.clone(), "/array")?;
            let data: Vec<u16> = (0..256).collect();
            array.store_array_subset(&[0..32, 0..8], &data, &Resources::default())?;
            // Whether the store serves a read of a chunk just written without waiting (on Linux,
            // unless the file system or kernel cannot tell)
            let serves = matches!(
                store.try_get_partial_many(
                    &array.chunk_key(&[0, 0])?,
                    Box::new(std::iter::once(
                        zarrs_storage::byte_range::ByteRange::FromStart(0, Some(1))
                    )),
                    &PartialReadOptions::default(),
                )?,
                TryRead::Ready(_)
            );
            let counting = Arc::new(Counting(store, AtomicUsize::new(0)));
            let storage: Arc<dyn SyncReadableStorageTraits> = counting.clone();
            let mut output = vec![0u8; 256 * 2];
            let cells = UnsafeCellSlice::new(&mut output);
            let mut reads = Vec::new();
            for chunk in 0..8u64 {
                // SAFETY: the output segments of the chunks are disjoint
                let view = unsafe {
                    ArrayBytesFixedDisjointView::new(
                        cells,
                        2,
                        &[256],
                        ArraySubset::new_with_ranges(&[chunk * 32..(chunk + 1) * 32]),
                    )?
                };
                reads.push(ChunkRead {
                    key: array.chunk_key(&[chunk, 0])?,
                    shape: array.chunk_shape(&[chunk, 0])?,
                    indexer: PlanIndexer::Borrowed(&*ROWS),
                    target: ArrayBytesTarget::from(view),
                    prepared: None,
                });
            }
            retrieve_chunks_into(
                &array.codecs_bound(),
                &storage,
                reads,
                &CodecOptions::default(),
                &Resources::default()
                    .with_compute_target(2)
                    .with_io_target(8),
            )?;
            let output: Vec<u16> = output
                .chunks_exact(2)
                .map(|b| u16::from_ne_bytes([b[0], b[1]]))
                .collect();
            assert_eq!(output, data);
            assert_eq!(counting.1.load(Ordering::Relaxed) > 0, serves);
        }
        Ok(())
    }

    /// A read that does not wait, and one that waits without knowing it would block, coalesce
    /// their byte ranges as the store's general hint; a read the store answered would block, as its
    /// hint for blocking reads, if any.
    #[cfg(feature = "async")]
    #[test]
    fn retrieve_chunks_into_coalesces_as_the_store_hints() -> Result<(), Box<dyn std::error::Error>>
    {
        use zarrs_storage::ReadCoalescing;
        let store = Arc::new(MemoryStore::default());
        let mut builder = ArrayBuilder::new(vec![64, 8], vec![32, 8], data_type::uint16(), 0u16);
        builder.subchunk_shape(vec![4, 8]);
        let array = builder.build(store.clone(), "/array")?;
        let data: Vec<u16> = (0..512).collect();
        array.store_array_subset(&[0..64, 0..8], &data, &Resources::default())?;
        let keys: Vec<StoreKey> = (0..2)
            .map(|shard| array.chunk_key(&[shard, 0]))
            .collect::<Result<_, _>>()?;
        // Row 1 of every other subchunk: byte ranges of 16 bytes, 112 bytes apart
        let boxes: Vec<ArraySubset> = (0..4)
            .map(|i| ArraySubset::new_with_ranges(&[i * 8 + 1..i * 8 + 2, 0..8]))
            .collect();
        // Each shard's index, then its 4 data ranges: 4 requests, or 1 merged
        let (apart, merged) = (2 + 2 * 4, 2 + 2);
        // (keys served without waiting, if the store serves such reads; blocking hint, caller's
        // coalescing, requests served and waited); the caller's coalescing merges nothing, and a
        // store that cannot tell whether a read blocks has its reads coalesced as if they block
        let cases = vec![
            (Some(keys.clone()), true, false, (apart, 0)),
            (Some(vec![]), true, false, (0, merged)),
            (Some(vec![]), true, true, (0, apart)),
            (Some(vec![]), false, false, (0, apart)),
            (None, true, false, (0, merged)),
            (None, true, true, (0, apart)),
            (None, false, false, (0, apart)),
        ];
        // With twice as many decoders as shards, and fewer
        for ((serves, blocking, caller, expected), threads) in itertools::iproduct!(cases, [4, 1]) {
            let slow = Arc::new(SlowStore::new(store.clone(), Duration::ZERO));
            *slow.coalescing.lock().unwrap() = Some(ReadCoalescing::new(0, 1 << 20));
            *slow.blocking_coalescing.lock().unwrap() =
                blocking.then(|| ReadCoalescing::new(1024, 1 << 20));
            *slow.serves.lock().unwrap() = serves.clone();
            let storage: Arc<dyn SyncReadableStorageTraits> = slow.clone();
            let mut output = vec![0u8; 2 * 4 * 8 * 2];
            let cells = UnsafeCellSlice::new(&mut output);
            let mut reads = Vec::new();
            for (shard, key) in keys.iter().enumerate() {
                let start = shard as u64 * 32;
                // SAFETY: the output segments of the shards are disjoint
                let view = unsafe {
                    ArrayBytesFixedDisjointView::new(
                        cells,
                        2,
                        &[64],
                        ArraySubset::new_with_ranges(&[start..start + 32]),
                    )?
                };
                reads.push(ChunkRead {
                    key: key.clone(),
                    shape: array.chunk_shape(&[shard as u64, 0])?,
                    indexer: PlanIndexer::Borrowed(&boxes),
                    target: ArrayBytesTarget::from(view),
                    prepared: None,
                });
            }
            retrieve_chunks_into(
                &array.codecs_bound(),
                &storage,
                reads,
                &CodecOptions::default(),
                &Resources::default()
                    .with_compute_target(threads)
                    .with_read_coalescing(caller.then(|| ReadCoalescing::new(0, 1 << 20))),
            )?;
            let output: Vec<u16> = output
                .chunks_exact(2)
                .map(|b| u16::from_ne_bytes([b[0], b[1]]))
                .collect();
            let rows: Vec<u16> = (0..2u16)
                .flat_map(|shard| {
                    (0..4u16)
                        .flat_map(move |i| (0..8).map(move |c| (shard * 32 + i * 8 + 1) * 8 + c))
                })
                .collect();
            assert_eq!(output, rows);
            let (waited, served) = slow.ranges.lock().unwrap().clone();
            assert!(waited.iter().chain(&served).all(|&ranges| ranges == 1));
            assert_eq!(
                (served.len(), waited.len()),
                expected,
                "{serves:?} {blocking} {caller} {threads}"
            );
        }
        Ok(())
    }
}
