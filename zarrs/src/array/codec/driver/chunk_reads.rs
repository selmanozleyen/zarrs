//! Multi-chunk reads for callers that hold a codec chain and a storage handle rather than an
//! [`Array`](crate::array::Array).
//!
//! [`retrieve_chunks_into`] runs the chunks of one read with the same scheduling as a synchronous
//! multi-chunk array subset read: chunks run on Rayon with [`ChunkConcurrency`] sized from
//! [`Resources`], until a [`ChunkIoProbe`] finds that a storage request takes longer than
//! [`Resources::sync_io_pool_threshold`], and the rest run with [`drive_chunks_on_pool`].

use std::convert::Infallible;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use rayon::iter::ParallelIterator;
use zarrs_chunk_grid::Indexer;
use zarrs_codec::plan::{ByteSource, DecodeRequest, PlanIndexer, TaskTarget};
use zarrs_codec::{
    ArrayBytesTarget, ArrayCodecTraits, ArrayToBytesCodecTraits, CodecOptions, CowBytes,
    copy_fill_value_into,
};
use zarrs_storage::{Bytes, ReadHints, StoreKey, SyncReadableStorageTraits};

use super::{
    ChunkIoProbe, ChunkIoSample, ChunkWork, SyncIoHint, drive_chunks_on_pool, drive_with_io_hint,
};
use crate::IntoConcurrentLimitIterator;
use crate::array::codec::CodecIoError;
use crate::array::codec::planned_partial_decoder::{
    fixed_decoded_elem_size, plan_and_drive_ranged_whole_decode_into_sync,
    should_ranged_whole_decode,
};
use crate::array::concurrency::ChunkConcurrency;
use crate::array::{ChunkShape, CodecChainBound, Resources};
use crate::config::global_config;

/// The error of a [`retrieve_chunks_into`] read: the key of the chunk that failed, and why.
#[derive(Debug, thiserror::Error)]
#[error("{key}: {source}")]
pub struct ChunkReadError {
    /// The store key of the chunk that failed.
    pub key: StoreKey,
    /// Why it failed.
    #[source]
    pub source: CodecIoError,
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
    pub indexer: &'a dyn Indexer,
    /// Where the elements of `indexer` are written, with as many elements as `indexer`.
    ///
    /// The targets of the chunks of a read must be disjoint.
    pub target: ArrayBytesTarget<'a>,
}

/// Retrieve the elements of each of `reads` into its target with the codecs `codecs`, reading the
/// chunks from `storage`.
///
/// The chunks are read and decoded with the scheduling of a synchronous multi-chunk array read:
/// - up to `compute_outer` chunks run concurrently on Rayon, where `compute_outer` is derived from
///   [`Resources::compute_target`], [`Config::chunk_concurrent_minimum`](crate::config::Config::chunk_concurrent_minimum)
///   and the recommended concurrency of `codecs` for the shape of the first chunk,
/// - while the first chunk runs, its storage requests are timed, and if they take longer than
///   [`Resources::sync_io_pool_threshold`], the chunks that have not started run on the lazy
///   synchronous I/O pool with up to `io_outer` chunks in flight (from [`Resources::io_target`]),
///   each fetched and decoded on its pool worker, with fetched bytes bounded by
///   [`Resources::fetched_bytes_limit`].
///
/// A chunk whose `indexer` covers it (see [`Indexer::covers_array`]) is read with one request (or
/// with ranged requests, if the store hints that whole chunk reads should be ranged and `codecs`
/// supports it), and any other chunk is read with a planned partial decode, whose byte ranges the
/// driver coalesces.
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
    let Some(first) = reads.first() else {
        return Ok(());
    };
    let num_chunks = reads.len();
    let codec_concurrency = codecs
        .recommended_concurrency(&first.shape)
        .map_err(|err| ChunkReadError::new(&first.key, err))?;
    let concurrency = ChunkConcurrency::new(
        num_chunks,
        global_config().chunk_concurrent_minimum(),
        resources,
        &codec_concurrency,
    );
    let read_hints = storage.read_hints();
    let reader = ChunkReader {
        codecs,
        storage,
        read_hints,
        options,
    };

    let probe = ChunkIoProbe::new(
        num_chunks,
        concurrency.io_outer,
        concurrency.compute_outer,
        &concurrency.io_resources,
    );
    let deferred = Mutex::new(Vec::new());
    reads
        .concurrent_limit(concurrency.compute_outer)
        .try_for_each(|mut read| {
            let sample = match probe.as_ref().map(ChunkIoProbe::begin) {
                None => None,
                Some(Some(sample)) => Some(sample),
                Some(None) => {
                    lock(&deferred).push(read);
                    return Ok(());
                }
            };
            let sample = probe
                .as_ref()
                .zip(sample.filter(|sample| sample.is_timed()));
            reader.run(&mut read, &concurrency.compute_resources, sample)
        })?;

    let deferred = deferred
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner);
    if deferred.is_empty() {
        return Ok(());
    }
    let elem_size = fixed_decoded_elem_size(codecs.data_type()).unwrap_or(1);
    // A deferred chunk is fetched and decoded on its I/O pool worker: a fetch that finished
    // would otherwise wait to be decoded in a batch on the calling thread, so cheap fetches of
    // chunks with costly decodes would decode one at a time.
    drive_chunks_on_pool(
        deferred,
        concurrency.io_outer,
        concurrency.compute_outer,
        &concurrency.io_resources,
        |read: ChunkRead<'_>| {
            // Estimate the bytes held by a chunk as its decoded size
            let budget_bytes = usize::try_from(
                read.shape
                    .iter()
                    .map(|size| size.get())
                    .product::<u64>()
                    .saturating_mul(elem_size),
            )
            .unwrap_or(usize::MAX);
            Ok::<_, ChunkReadError>(ChunkWork::<Infallible, _>::Pool {
                job: read,
                budget_bytes,
            })
        },
        &|never: Infallible| match never {},
        &|never: Infallible| match never {},
        &|mut read: ChunkRead<'_>| reader.run(&mut read, &concurrency.io_resources, None),
        |()| {},
    )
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

impl ChunkReader<'_> {
    /// Read and decode `read` into its target: a chunk its indexer covers with one request (or
    /// ranged requests), any other with a planned partial decode. A timed `sample` times the
    /// single request, or else the whole retrieval.
    fn run(
        &self,
        read: &mut ChunkRead<'_>,
        resources: &Resources,
        sample: Option<(&ChunkIoProbe, ChunkIoSample)>,
    ) -> Result<(), ChunkReadError> {
        self.run_inner(read, resources, sample)
            .map_err(|err| ChunkReadError::new(&read.key, err))
    }

    fn run_inner(
        &self,
        read: &mut ChunkRead<'_>,
        resources: &Resources,
        sample: Option<(&ChunkIoProbe, ChunkIoSample)>,
    ) -> Result<(), CodecIoError> {
        let covers = read
            .indexer
            .covers_array(bytemuck::must_cast_slice(read.shape.as_slice()));
        if covers && !should_ranged_whole_decode(self.codecs, self.read_hints, &read.shape) {
            let bytes = if let Some((probe, sample)) = sample {
                let sample = sample.restart();
                let bytes = self.storage.get(&read.key);
                probe.end_fetch(sample);
                bytes
            } else {
                self.storage.get(&read.key)
            }?;
            return self.decode_whole(bytes, read, resources);
        }
        let handle = (Arc::clone(self.storage), read.key.clone());
        let codec: Arc<dyn ArrayToBytesCodecTraits> = self.codecs.clone();
        let result = if covers {
            plan_and_drive_ranged_whole_decode_into_sync(
                codec,
                &handle,
                &read.shape,
                &mut read.target,
                self.options,
                resources,
            )
        } else {
            // Time the drive's first request, so a slow store shows as slow even when it is
            // hidden in a partial read whose decode may take the time.
            let request = DecodeRequest {
                indexer: PlanIndexer::Borrowed(read.indexer),
                target: TaskTarget::Into(read.target.reborrow()),
            };
            let task =
                codec.plan_decode(ByteSource::external(), &read.shape, request, self.options)?;
            let io_hint = SyncIoHint::default();
            let result = drive_with_io_hint(task, &handle, self.options, resources, &io_hint);
            if let Some((probe, sample)) = sample {
                probe.end_measured(sample, io_hint.measured_io_ns());
            }
            return result.map(|_| ());
        };
        if let Some((probe, sample)) = sample {
            probe.end_run(sample);
        }
        result
    }

    /// Decode the whole chunk `bytes` of `read` (the fill value if [`None`]) into its target.
    fn decode_whole(
        &self,
        bytes: Option<Bytes>,
        read: &mut ChunkRead<'_>,
        resources: &Resources,
    ) -> Result<(), CodecIoError> {
        if let Some(bytes) = bytes {
            self.codecs.decode_into(
                CowBytes::Shared(bytes).into(),
                &read.shape,
                &mut read.target,
                self.options,
                resources.compute(),
            )?;
        } else {
            copy_fill_value_into(
                self.codecs.data_type(),
                self.codecs
                    .fill_value()
                    .ok_or(zarrs_codec::CodecError::UndefinedFillValue)?,
                &mut read.target,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use unsafe_cell_slice::UnsafeCellSlice;
    use zarrs_storage::store::MemoryStore;

    use super::*;
    use crate::array::{ArrayBuilder, ArrayBytesFixedDisjointView, ArraySubset, data_type};

    /// Read box lists and whole chunks of a sharded and an unsharded array, inline and on the I/O pool.
    #[test]
    fn retrieve_chunks_into_box_lists() -> Result<(), Box<dyn std::error::Error>> {
        for (sharded, threshold) in itertools::iproduct!(
            [false, true],
            [None, Some(Duration::ZERO), Some(Duration::from_mins(1))]
        ) {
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
                        [subset] => subset,
                        _ => chunk_boxes,
                    },
                    target: ArrayBytesTarget::from(view),
                });
            }
            let resources = Resources::default()
                .with_compute_target(2)
                .with_io_target(8)
                .with_sync_io_pool_threshold(threshold);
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
            assert_eq!(
                output, expected,
                "sharded={sharded} threshold={threshold:?}"
            );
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
            indexer: &boxes,
            target: ArrayBytesTarget::from(view),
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
}
