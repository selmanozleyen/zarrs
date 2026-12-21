//! Multi-chunk reads for callers that hold a codec chain and a storage handle rather than an
//! [`Array`](crate::array::Array).
//!
//! [`retrieve_chunks_into`] runs the chunks of one read on Rayon, one at a time on each thread,
//! until a [`ChunkIoProbe`] finds that a storage request takes longer than
//! [`Resources::sync_io_pool_threshold`]. The rest are read and decoded in two steps: their
//! requests run on a pool of readers, many at a time, and each is decoded on Rayon as it lands.
//! No decode runs in parallel with itself.

use std::ops::ControlFlow;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Duration;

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

use super::{
    ChunkIoProbe, ChunkIoSample, SyncIoHint, drive_prepare_then_with_io_hint, drive_with_io_hint,
};
use crate::IntoConcurrentLimitIterator;
use crate::array::codec::CodecIoError;
use crate::array::codec::planned_partial_decoder::{
    NoExternalHandle, expect_prepared_value, plan_and_drive_decode_into_sync,
    plan_and_drive_ranged_whole_decode_into_sync, should_ranged_whole_decode,
};
use crate::array::{ChunkShape, CodecChainBound, Resources, StoreLatency};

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
/// is missing is not kept, so a slot holds no chunk data and a chunk written later is seen.
#[derive(Debug, Default)]
pub struct PreparedSlot(OnceLock<Arc<dyn PreparedDecoder>>);

impl PreparedSlot {
    /// Create an empty slot.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if the slot holds a prepared decoder.
    #[must_use]
    pub fn is_filled(&self) -> bool {
        self.0.get().is_some()
    }

    fn fill(&self, prepared: &Arc<dyn PreparedDecoder>) {
        if prepared.needs_external_io() {
            let _ = self.0.set(Arc::clone(prepared));
        }
    }
}

/// Retrieve the elements of each of `reads` into its target with the codecs `codecs`, reading the
/// chunks from `storage`.
///
/// The chunks are read and decoded as by a read pool and a decode pool, with no parallelism nested
/// in a chunk's decode:
/// - each of `decoders` Rayon threads, `decoders` being [`Resources::compute_target`] (every Rayon
///   thread if `0`, at most the number of chunks), reads and decodes one chunk at a time with a
///   single-threaded decode,
/// - while the first chunks run, a chunk's first storage request is timed, and if it takes longer
///   than [`Resources::sync_io_pool_threshold`], the chunks that have not started are read in two
///   steps (with the `async` feature, from a thread that is not a Rayon worker): their storage
///   requests, including those of every subchunk of a shard, run on a pool of
///   [`Resources::io_target`] reader threads (at most 128), and each decode (of a whole chunk, or
///   of a group of nearby subchunks read together) runs single-threaded on Rayon as soon as its
///   bytes land, while the other requests stay in flight. The chunks in flight are bounded by the
///   reader count and by [`Resources::fetched_bytes_limit`],
/// - with a [`Resources::store_latency`] that an earlier read found slow, no request is timed and
///   every chunk is read in two steps.
/// - in two steps, unless [`Resources::read_coalescing`] is set, byte ranges up to 64 KiB apart
///   are read in one request if the store hints at coalescing at all, as a request of a slow
///   store costs more than reading that much more.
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
pub(crate) fn retrieve_chunks_with<'a, E>(
    codecs: &Arc<CodecChainBound>,
    storage: &Arc<dyn SyncReadableStorageTraits>,
    num_chunks: usize,
    read: &(dyn Fn(usize) -> Result<ChunkRead<'a>, E> + Sync),
    options: &CodecOptions,
    resources: &Resources,
) -> Result<(), E>
where
    E: From<ChunkReadError> + Send,
{
    if num_chunks == 0 {
        return Ok(());
    }
    let decoders = match resources.compute_target() {
        0 => rayon::current_num_threads(),
        target => target,
    }
    .min(num_chunks)
    .max(1);
    let readers = match resources.io_target() {
        0 => MAX_READERS,
        target => target.min(MAX_READERS),
    };
    // A decode is single-threaded; the reads of a chunk may overlap.
    let chunk_resources = resources.clone().with_compute_target(1);
    let reader = ChunkReader {
        codecs,
        storage,
        read_hints: storage.read_hints(),
        options,
    };

    // The two-step read waits on its decodes, so not from a Rayon worker, which may be needed to
    // run them.
    let two_step = cfg!(feature = "async") && rayon::current_thread_index().is_none();
    let probe = two_step
        .then(|| ChunkIoProbe::new(num_chunks, readers, decoders, resources))
        .flatten();
    let latency = resources.store_latency();
    if let (Some(probe), Some(ns)) = (&probe, latency.and_then(StoreLatency::ns)) {
        probe.assume(ns);
    }
    let deferred = Mutex::new(Vec::new());
    (0..num_chunks)
        .concurrent_limit(decoders)
        .try_for_each(|index| -> Result<(), E> {
            let sample = match probe.as_ref().map(ChunkIoProbe::begin) {
                None => None,
                Some(Some(sample)) => Some(sample),
                Some(None) => {
                    lock(&deferred).push(index);
                    return Ok(());
                }
            };
            let sample = probe
                .as_ref()
                .zip(sample.filter(|sample| sample.is_timed()));
            let mut chunk = read(index)?;
            Ok(reader.run(&mut chunk, &chunk_resources, sample)?)
        })?;
    if let (Some(latency), Some(ns)) = (latency, probe.as_ref().and_then(ChunkIoProbe::measured_ns))
    {
        latency.record(Duration::from_nanos(ns));
    }

    let deferred = deferred
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner);
    if deferred.is_empty() {
        return Ok(());
    }
    #[cfg(feature = "async")]
    {
        two_step::read(&reader, &deferred, read, readers, chunk_resources)
    }
    #[cfg(not(feature = "async"))]
    {
        unreachable!("chunks are deferred only to the two-step read")
    }
}

/// The most reader threads of a two-step read.
const MAX_READERS: usize = 128;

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
        if let Some(prepared) = slot.0.get() {
            return Ok(PlannedRead::Task(
                Arc::clone(prepared).plan_decode(request, self.options)?,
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

    /// Read and decode `read` into its target. A timed `sample` times the chunk's first request.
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
        if self.fetches_whole(read.indexer.as_indexer(), &read.shape) {
            let bytes = if let Some((probe, sample)) = sample {
                let sample = sample.restart();
                let bytes = self.storage.get(&read.key);
                probe.end_fetch(sample);
                bytes
            } else {
                self.storage.get(&read.key)
            }?;
            return decode_whole(
                self.codecs,
                bytes,
                &read.shape,
                &mut read.target,
                self.options,
                resources,
            );
        }
        let handle = (Arc::clone(self.storage), read.key.clone());
        if Self::covers(read.indexer.as_indexer(), &read.shape) {
            let result = plan_and_drive_ranged_whole_decode_into_sync(
                self.codecs.clone(),
                &handle,
                &read.shape,
                &mut read.target,
                self.options,
                resources,
            );
            if let Some((probe, sample)) = sample {
                probe.end_run(sample);
            }
            return result;
        }
        // Time the drive's first request, so a slow store shows as slow even when it is hidden
        // in a partial read whose decode may take the time.
        let request = DecodeRequest {
            indexer: PlanIndexer::Borrowed(read.indexer.as_indexer()),
            target: TaskTarget::Into(read.target.reborrow()),
        };
        let io_hint = SyncIoHint::default();
        let result = match self.plan_partial(&read.shape, request, read.prepared)? {
            PlannedRead::Task(task) => {
                drive_with_io_hint(task, &handle, self.options, resources, &io_hint).map(drop)
            }
            // One drive, so the index and data reads share prefetch and version state
            PlannedRead::Prepare {
                prepare,
                slot,
                request,
            } => drive_prepare_then_with_io_hint(
                prepare,
                &handle,
                self.options,
                resources,
                Some(&io_hint),
                self.then_plan(slot, request),
            )
            .map(drop),
        };
        if let Some((probe, sample)) = sample {
            probe.end_measured(sample, io_hint.measured_io_ns());
        }
        match result {
            // The chunk changed between the requests of the read: read and decode all of it
            Err(CodecIoError::Storage(StorageError::PreconditionFailed(_))) => {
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
            result => result,
        }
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

/// The two-step read of the chunks of a slow store: requests on a reader pool, decodes on Rayon.
#[cfg(feature = "async")]
mod two_step {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};

    use futures::{StreamExt, TryStreamExt};
    use zarrs_codec::plan::{DecodeRequest, PlanIndexer, TaskTarget};
    use zarrs_codec::{ArrayBytesTarget, ArrayCodecTraits};
    use zarrs_storage::byte_range::ByteRangeIterator;
    use zarrs_storage::storage_adapter::sync_to_async::{
        SyncToAsyncSpawnBlocking, SyncToAsyncStorageAdapter,
    };
    use zarrs_storage::{
        AsyncReadableStorageTraits, Bytes, PartialReadMeta, PartialReadOptions, ReadCoalescing,
        ReadHints, StorageError, StoreKey, SyncBytesIterator, SyncMaybeBytesIterator,
        SyncReadableStorageTraits,
    };

    use super::super::io_pool::IoPool;
    use super::super::{
        async_drive_offload, async_drive_prepare_then_offload, run_spawned, spawn_on_rayon,
        with_offload_scope,
    };
    use super::{ChunkRead, ChunkReadError, ChunkReader, PlannedRead, decode_whole, lock};
    use crate::array::codec::CodecIoError;
    use crate::array::codec::planned_partial_decoder::{
        fixed_decoded_elem_size, plan_ranged_whole_decode_static,
    };
    use crate::array::{Resources, StoreLatency};
    use std::time::Duration;

    /// Read and decode `deferred` in two steps. This thread drives the chunks, as many at once
    /// as keep `readers` busy within the fetched bytes limit: their requests run on a pool of
    /// `readers` threads, and each decode runs single-threaded on Rayon as its bytes land.
    pub(super) fn read<'a, E>(
        reader: &ChunkReader<'_>,
        deferred: &[usize],
        read: &(dyn Fn(usize) -> Result<ChunkRead<'a>, E> + Sync),
        readers: usize,
        chunk_resources: Resources,
    ) -> Result<(), E>
    where
        E: From<ChunkReadError>,
    {
        let storage = match (
            chunk_resources.store_latency(),
            chunk_resources.sync_io_pool_threshold(),
        ) {
            (Some(latency), Some(threshold)) => Arc::new(TimedStorage {
                storage: Arc::clone(reader.storage),
                latency: latency.clone(),
                threshold,
            }),
            _ => Arc::clone(reader.storage),
        };
        let pooled: Arc<PooledStorage> = Arc::new(SyncToAsyncStorageAdapter::new(
            storage,
            IoPoolSpawnBlocking(reader_pool(readers)),
        ));
        // Hold no more chunks' worth of decoded elements than the fetched bytes limit, judged by
        // the first chunk
        let mut chunks = deferred.iter().map(|&index| read(index));
        let first = chunks.next().expect("deferred chunks")?;
        let elem_size = fixed_decoded_elem_size(reader.codecs.data_type()).unwrap_or(1);
        let chunk_bytes = first
            .indexer
            .as_indexer()
            .len()
            .saturating_mul(elem_size)
            .max(1);
        let in_flight = chunk_resources
            .fetched_bytes_limit()
            .map_or(readers, |limit| {
                usize::try_from(limit as u64 / chunk_bytes).unwrap_or(usize::MAX)
            })
            .clamp(1, readers);
        let mut resources = chunk_resources.with_compute_offload_threshold(Some(0));
        if resources.read_coalescing().is_none() {
            resources = resources.with_read_coalescing(slow_store_coalescing(reader.read_hints));
        }
        let (pooled, resources) = (&pooled, &resources);
        with_offload_scope(|| {
            futures::executor::block_on(
                futures::stream::iter(std::iter::once(Ok(first)).chain(chunks))
                    .map(|chunk| async move {
                        let chunk = chunk?;
                        let key = chunk.key.clone();
                        run(reader, chunk, pooled, resources)
                            .await
                            .map_err(|err| ChunkReadError::new(&key, err).into())
                    })
                    .buffer_unordered(in_flight)
                    .try_for_each(|()| futures::future::ready(Ok(()))),
            )
        })
    }

    /// The byte ranges that a request of a slow store reads together: those the store hints at,
    /// and those up to [`SLOW_STORE_GAP`] apart, as a request costs more than reading that gap.
    fn slow_store_coalescing(hints: ReadHints) -> Option<ReadCoalescing> {
        hints.coalescing.map(|coalescing| {
            ReadCoalescing::new(
                coalescing.max_gap.max(SLOW_STORE_GAP),
                coalescing.max_coalesced_bytes,
            )
        })
    }

    /// The least gap between byte ranges that a slow store reads in one request.
    ///
    /// A store read in two steps took at least [`Resources::sync_io_pool_threshold`] (100 µs by
    /// default) for a request, enough to read about this much more from a local disk. On a cold
    /// read of every eighth row of a local array, this gap read several times faster than the
    /// filesystem hint of 4 KiB, which a warm read, inline, keeps: there it reads less.
    const SLOW_STORE_GAP: u64 = 64 << 10;

    /// Read `read` with its requests on the reader pool and its decodes offloaded to Rayon.
    ///
    /// Runs in [`with_offload_scope`] on its thread, which waits for every decode offloaded here.
    async fn run(
        reader: &ChunkReader<'_>,
        read: ChunkRead<'_>,
        pooled: &Arc<PooledStorage>,
        resources: &Resources,
    ) -> Result<(), CodecIoError> {
        let ChunkRead {
            key,
            shape,
            indexer,
            target,
            prepared,
        } = read;
        // SAFETY: this runs in `with_offload_scope` on the thread that polls it, and every decode
        // below is offloaded from that thread (the offload driver offloads only from the thread
        // that polls it), so the scope waits for each decode before `indexer` and `target` are
        // given back to the caller.
        let (indexer, mut target) = unsafe {
            (
                std::mem::transmute::<PlanIndexer<'_>, PlanIndexer<'static>>(indexer),
                std::mem::transmute::<ArrayBytesTarget<'_>, ArrayBytesTarget<'static>>(target),
            )
        };
        let options = reader.options;
        if reader.fetches_whole(indexer.as_indexer(), &shape) {
            let bytes = pooled.get(&key).await?;
            let (codecs, options, resources) =
                (Arc::clone(reader.codecs), *options, resources.clone());
            return spawn_on_rayon(move || {
                Ok(decode_whole(
                    &codecs,
                    bytes,
                    &shape,
                    &mut target,
                    &options,
                    &resources,
                ))
            })
            .await?;
        }
        let handle = (Arc::clone(pooled), key);
        if ChunkReader::covers(indexer.as_indexer(), &shape) {
            let task = plan_ranged_whole_decode_static(
                reader.codecs.clone(),
                &shape,
                TaskTarget::Into(target),
                options,
            )?;
            async_drive_offload(task, &handle, options, resources).await?;
            return Ok(());
        }
        let request = DecodeRequest {
            indexer,
            target: TaskTarget::Into(target),
        };
        match reader.plan_partial(&shape, request, prepared)? {
            PlannedRead::Task(task) => {
                async_drive_offload(task, &handle, options, resources).await?;
            }
            PlannedRead::Prepare {
                prepare,
                slot,
                request,
            } => {
                let _ = async_drive_prepare_then_offload(
                    prepare,
                    &handle,
                    options,
                    resources,
                    reader.then_plan(slot, request),
                )
                .await?;
            }
        }
        Ok(())
    }

    /// The I/O pool of `readers` threads, kept for later reads with as many readers.
    fn reader_pool(readers: usize) -> &'static IoPool {
        static POOLS: OnceLock<Mutex<HashMap<usize, &'static IoPool>>> = OnceLock::new();
        let mut pools = lock(POOLS.get_or_init(Mutex::default));
        pools
            .entry(readers)
            .or_insert_with(|| Box::leak(Box::new(IoPool::new(readers))))
    }

    /// A sync store whose requests run on a reader pool as futures.
    type PooledStorage =
        SyncToAsyncStorageAdapter<dyn SyncReadableStorageTraits, IoPoolSpawnBlocking>;

    /// Runs blocking storage requests on a reader pool.
    struct IoPoolSpawnBlocking(&'static IoPool);

    impl SyncToAsyncSpawnBlocking for IoPoolSpawnBlocking {
        fn spawn_blocking<F, R>(&self, f: F) -> impl std::future::Future<Output = R> + Send
        where
            F: FnOnce() -> R + Send + 'static,
            R: Send + 'static,
        {
            let pool = self.0;
            let result = run_spawned(|job| pool.spawn(job), f);
            async move {
                result
                    .await
                    .expect("a reader pool job was dropped without running")
            }
        }
    }

    /// A store whose range reads record in `latency` how long they took beyond moving their bytes
    /// (at a gigabyte per second), when that is under `threshold`: a store found slow has become
    /// fast, say once its files are in the page cache. Net of its bytes, a large request of a
    /// fast store, such as a range coalesced across a wide gap, is not taken for a slow one.
    struct TimedStorage {
        storage: Arc<dyn SyncReadableStorageTraits>,
        latency: StoreLatency,
        threshold: Duration,
    }

    impl TimedStorage {
        fn timed<'a, T>(
            &self,
            read: impl FnOnce() -> Result<Option<(SyncBytesIterator<'a>, T)>, StorageError>,
        ) -> Result<Option<(SyncBytesIterator<'a>, T)>, StorageError> {
            let start = std::time::Instant::now();
            let Some((bytes, meta)) = read()? else {
                return Ok(None);
            };
            let bytes: Vec<_> = bytes.collect();
            let len: usize = bytes.iter().flatten().map(Bytes::len).sum();
            let net = start
                .elapsed()
                .saturating_sub(Duration::from_nanos(len as u64));
            if net < self.threshold {
                self.latency.record(net);
            }
            Ok(Some((Box::new(bytes.into_iter()), meta)))
        }
    }

    impl SyncReadableStorageTraits for TimedStorage {
        fn get_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: ByteRangeIterator<'a>,
        ) -> Result<SyncMaybeBytesIterator<'a>, StorageError> {
            Ok(self
                .timed(|| {
                    Ok(self
                        .storage
                        .get_partial_many(key, byte_ranges)?
                        .map(|bytes| (bytes, ())))
                })?
                .map(|(bytes, ())| bytes))
        }

        fn get_partial_many_with_meta<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: ByteRangeIterator<'a>,
            options: &PartialReadOptions<'_>,
        ) -> Result<Option<(SyncBytesIterator<'a>, PartialReadMeta)>, StorageError> {
            self.timed(|| {
                self.storage
                    .get_partial_many_with_meta(key, byte_ranges, options)
            })
        }

        fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
            self.storage.size_key(key)
        }

        fn supports_get_partial(&self) -> bool {
            self.storage.supports_get_partial()
        }

        fn read_hints(&self) -> ReadHints {
            self.storage.read_hints()
        }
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
                        [subset] => PlanIndexer::Borrowed(subset),
                        _ => PlanIndexer::Borrowed(chunk_boxes),
                    },
                    target: ArrayBytesTarget::from(view),
                    prepared: None,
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

    /// A store whose every request takes `delay` (in nanoseconds), recording the most requests in
    /// flight at once and the requests made from a Rayon worker.
    #[cfg(feature = "async")]
    struct SlowStore {
        inner: Arc<MemoryStore>,
        delay: std::sync::atomic::AtomicU64,
        active: std::sync::atomic::AtomicUsize,
        peak: std::sync::atomic::AtomicUsize,
        on_rayon: std::sync::atomic::AtomicUsize,
        ranges: std::sync::atomic::AtomicUsize,
        coalescing: Option<zarrs_storage::ReadCoalescing>,
    }

    #[cfg(feature = "async")]
    impl SlowStore {
        fn new(inner: Arc<MemoryStore>, delay: Duration) -> Self {
            Self {
                inner,
                delay: std::sync::atomic::AtomicU64::new(
                    delay.as_nanos().try_into().unwrap_or(u64::MAX),
                ),
                active: 0.into(),
                peak: 0.into(),
                on_rayon: 0.into(),
                ranges: 0.into(),
                coalescing: None,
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
            use std::sync::atomic::Ordering::SeqCst;
            let active = self.active.fetch_add(1, SeqCst) + 1;
            self.peak.fetch_max(active, SeqCst);
            if rayon::current_thread_index().is_some() {
                self.on_rayon.fetch_add(1, SeqCst);
            }
            std::thread::sleep(Duration::from_nanos(self.delay.load(SeqCst)));
            self.active.fetch_sub(1, SeqCst);
            let byte_ranges: Vec<_> = byte_ranges.collect();
            self.ranges.fetch_add(byte_ranges.len(), SeqCst);
            SyncReadableStorageTraits::get_partial_many(
                self.inner.as_ref(),
                key,
                Box::new(byte_ranges.into_iter()),
            )
        }

        fn read_hints(&self) -> ReadHints {
            ReadHints::default()
                .with_supports_get_partial(true)
                .with_coalescing(self.coalescing)
        }

        fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, zarrs_storage::StorageError> {
            SyncReadableStorageTraits::size_key(self.inner.as_ref(), key)
        }

        fn supports_get_partial(&self) -> bool {
            true
        }
    }

    /// With a slow store, the reads of every shard and of every subchunk of a shard are in flight
    /// together, far more than there are compute threads.
    #[cfg(feature = "async")]
    #[test]
    fn retrieve_chunks_into_keeps_many_reads_in_flight() -> Result<(), Box<dyn std::error::Error>> {
        let store = Arc::new(MemoryStore::default());
        let mut builder = ArrayBuilder::new(vec![64, 8], vec![16, 8], data_type::uint16(), 0u16);
        builder.subchunk_shape(vec![4, 8]);
        let array = builder.build(store.clone(), "/array")?;
        let data: Vec<u16> = (0..512).collect();
        array.store_array_subset(&[0..64, 0..8], &data, &Resources::default())?;
        let slow = Arc::new(SlowStore::new(store, Duration::from_millis(20)));
        let storage: Arc<dyn SyncReadableStorageTraits> = slow.clone();

        // One row of each of the 4 subchunks of each of the 4 shards
        let boxes: Vec<ArraySubset> = (0..4)
            .map(|i| ArraySubset::new_with_ranges(&[i * 4 + 1..i * 4 + 2, 0..8]))
            .collect();
        let slots: Vec<PreparedSlot> = (0..4).map(|_| PreparedSlot::new()).collect();
        let resources = Resources::default()
            .with_compute_target(2)
            .with_io_target(32)
            .with_sync_io_pool_threshold(Some(Duration::ZERO));
        for _ in 0..2 {
            let mut output = vec![0u8; 4 * 4 * 8 * 2];
            let cells = UnsafeCellSlice::new(&mut output);
            let mut reads = Vec::new();
            for (shard, slot) in slots.iter().enumerate() {
                let start = shard as u64 * 32;
                // SAFETY: the output segments of the shards are disjoint
                let view = unsafe {
                    ArrayBytesFixedDisjointView::new(
                        cells,
                        2,
                        &[128],
                        ArraySubset::new_with_ranges(&[start..start + 32]),
                    )?
                };
                reads.push(ChunkRead {
                    key: array.chunk_key(&[shard as u64, 0])?,
                    shape: array.chunk_shape(&[shard as u64, 0])?,
                    indexer: PlanIndexer::Borrowed(&boxes),
                    target: ArrayBytesTarget::from(view),
                    prepared: Some(slot),
                });
            }
            slow.peak.store(0, std::sync::atomic::Ordering::SeqCst);
            retrieve_chunks_into(
                &array.codecs_bound(),
                &storage,
                reads,
                &CodecOptions::default(),
                &resources,
            )?;
            let output: Vec<u16> = output
                .chunks_exact(2)
                .map(|b| u16::from_ne_bytes([b[0], b[1]]))
                .collect();
            let expected: Vec<u16> = (0..4u16)
                .flat_map(|shard| {
                    (0..4u16)
                        .flat_map(move |i| (0..8).map(move |c| (shard * 16 + i * 4 + 1) * 8 + c))
                })
                .collect();
            assert_eq!(output, expected);
        }
        // With the indexes kept, the second read is 16 subchunk reads: more of them were in flight
        // at once than there are shards (so a shard's subchunk reads overlap) or compute threads
        let peak = slow.peak.load(std::sync::atomic::Ordering::SeqCst);
        assert!(peak > 4, "only {peak} reads were in flight at once");
        Ok(())
    }

    /// A read given the latency of a store an earlier read found slow sends no request from a Rayon
    /// worker, and once the store has become fast, the next read times a request again.
    #[cfg(feature = "async")]
    #[test]
    fn retrieve_chunks_into_remembers_a_slow_store() -> Result<(), Box<dyn std::error::Error>> {
        use std::sync::atomic::Ordering::SeqCst;
        let store = Arc::new(MemoryStore::default());
        let array = ArrayBuilder::new(vec![32, 8], vec![4, 8], data_type::uint16(), 0u16)
            .build(store.clone(), "/array")?;
        let data: Vec<u16> = (0..256).collect();
        array.store_array_subset(&[0..32, 0..8], &data, &Resources::default())?;
        let slow = Arc::new(SlowStore::new(store, Duration::from_millis(20)));
        let storage: Arc<dyn SyncReadableStorageTraits> = slow.clone();
        let threshold = Duration::from_millis(5);
        let latency = StoreLatency::new();
        let resources = Resources::default()
            .with_compute_target(2)
            .with_io_target(8)
            .with_sync_io_pool_threshold(Some(threshold))
            .with_store_latency(Some(latency.clone()));
        // Returns the number of requests sent from a Rayon worker, i.e. while timing the store
        let read_all = || -> Result<usize, Box<dyn std::error::Error>> {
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
                    indexer: PlanIndexer::Borrowed(&*ALL),
                    target: ArrayBytesTarget::from(view),
                    prepared: None,
                });
            }
            slow.on_rayon.store(0, SeqCst);
            retrieve_chunks_into(
                &array.codecs_bound(),
                &storage,
                reads,
                &CodecOptions::default(),
                &resources,
            )?;
            let output: Vec<u16> = output
                .chunks_exact(2)
                .map(|b| u16::from_ne_bytes([b[0], b[1]]))
                .collect();
            assert_eq!(output, data);
            Ok(slow.on_rayon.load(SeqCst))
        };

        // The first read times the store from a Rayon worker and finds it slow
        assert!(read_all()? > 0);
        assert!(latency.get().is_some_and(|latency| latency >= threshold));
        // The next one sends every request from the reader pool
        assert_eq!(read_all()?, 0);
        // Its requests show that the store has become fast, so the next read times it again
        slow.delay.store(0, SeqCst);
        assert_eq!(read_all()?, 0);
        assert!(latency.get().is_some_and(|latency| latency < threshold));
        assert!(read_all()? > 0);
        Ok(())
    }

    /// A large request on the reader pool that took less than moving its bytes takes, here 1.5 ms
    /// for 2 MiB, shows that the store is fast, so the next read times a request again.
    #[cfg(feature = "async")]
    #[test]
    fn retrieve_chunks_into_nets_out_the_bytes_of_a_request()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::sync::atomic::Ordering::SeqCst;
        const CHUNK: u64 = 2 << 20;
        let store = Arc::new(MemoryStore::default());
        let array = ArrayBuilder::new(
            vec![3 * 2048, 1024],
            vec![2048, 1024],
            data_type::uint8(),
            0u8,
        )
        .build(store.clone(), "/array")?;
        let data = vec![1u8; 3 * 2048 * 1024];
        array.store_array_subset(&[0..3 * 2048, 0..1024], &data, &Resources::default())?;
        let slow = Arc::new(SlowStore::new(store, Duration::from_micros(1500)));
        let storage: Arc<dyn SyncReadableStorageTraits> = slow.clone();
        let threshold = Duration::from_millis(1);
        let latency = StoreLatency::new();
        let resources = Resources::default()
            .with_compute_target(2)
            .with_io_target(8)
            .with_sync_io_pool_threshold(Some(threshold))
            .with_store_latency(Some(latency.clone()));
        let whole = [ArraySubset::new_with_ranges(&[0..2048, 0..1024])];
        let read_all = || -> Result<usize, Box<dyn std::error::Error>> {
            let mut output = vec![0u8; data.len()];
            let cells = UnsafeCellSlice::new(&mut output);
            let mut reads = Vec::new();
            for chunk in 0..3u64 {
                // SAFETY: the output segments of the chunks are disjoint
                let view = unsafe {
                    ArrayBytesFixedDisjointView::new(
                        cells,
                        1,
                        &[3 * CHUNK],
                        ArraySubset::new_with_ranges(&[chunk * CHUNK..(chunk + 1) * CHUNK]),
                    )?
                };
                reads.push(ChunkRead {
                    key: array.chunk_key(&[chunk, 0])?,
                    shape: array.chunk_shape(&[chunk, 0])?,
                    indexer: PlanIndexer::Borrowed(&whole),
                    target: ArrayBytesTarget::from(view),
                    prepared: None,
                });
            }
            slow.on_rayon.store(0, SeqCst);
            retrieve_chunks_into(
                &array.codecs_bound(),
                &storage,
                reads,
                &CodecOptions::default(),
                &resources,
            )?;
            assert_eq!(output, data);
            Ok(slow.on_rayon.load(SeqCst))
        };

        // The first chunks are timed inline and found slow, the rest are read on the reader pool
        assert!(read_all()? > 0);
        assert!(latency.get().is_some_and(|latency| latency < threshold));
        assert!(read_all()? > 0);
        Ok(())
    }

    /// A slow store's byte ranges up to 64 KiB apart are read together, a fast store's only as far
    /// apart as the store hints.
    #[cfg(feature = "async")]
    #[test]
    fn retrieve_chunks_into_reads_a_slow_store_across_wider_gaps()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::sync::atomic::Ordering::SeqCst;
        let store = Arc::new(MemoryStore::default());
        let array = ArrayBuilder::new(vec![2048, 256], vec![1024, 256], data_type::uint8(), 0u8)
            .build(store.clone(), "/array")?;
        let row = |row: u64| u8::try_from(row % 251).expect("below 251");
        let data: Vec<u8> = (0..2048 * 256).map(|i| row(i / 256)).collect();
        array.store_array_subset(&[0..2048, 0..256], &data, &Resources::default())?;
        let mut slow = SlowStore::new(store, Duration::ZERO);
        slow.coalescing = Some(zarrs_storage::ReadCoalescing::new(4 << 10, 1 << 20));
        let slow = Arc::new(slow);
        let storage: Arc<dyn SyncReadableStorageTraits> = slow.clone();
        // Every 32nd row of each chunk: 256 byte rows 7936 bytes apart
        let rows: Vec<ArraySubset> = (0..32)
            .map(|i| ArraySubset::new_with_ranges(&[i * 32..i * 32 + 1, 0..256]))
            .collect();
        for (threshold, ranges) in [(None, 64), (Some(Duration::ZERO), 2)] {
            let resources = Resources::default()
                .with_compute_target(1)
                .with_io_target(8)
                .with_sync_io_pool_threshold(threshold);
            let mut output = vec![0u8; 2 * 32 * 256];
            let cells = UnsafeCellSlice::new(&mut output);
            let mut reads = Vec::new();
            for chunk in 0..2u64 {
                // SAFETY: the output segments of the chunks are disjoint
                let view = unsafe {
                    ArrayBytesFixedDisjointView::new(
                        cells,
                        1,
                        &[2 * 32 * 256],
                        ArraySubset::new_with_ranges(&[chunk * 8192..(chunk + 1) * 8192]),
                    )?
                };
                reads.push(ChunkRead {
                    key: array.chunk_key(&[chunk, 0])?,
                    shape: array.chunk_shape(&[chunk, 0])?,
                    indexer: PlanIndexer::Borrowed(&rows),
                    target: ArrayBytesTarget::from(view),
                    prepared: None,
                });
            }
            slow.ranges.store(0, SeqCst);
            retrieve_chunks_into(
                &array.codecs_bound(),
                &storage,
                reads,
                &CodecOptions::default(),
                &resources,
            )?;
            let expected: Vec<u8> = (0..64u64).flat_map(|i| [row(i * 32); 256]).collect();
            assert_eq!(output, expected);
            assert_eq!(slow.ranges.load(SeqCst), ranges, "threshold {threshold:?}");
        }
        Ok(())
    }

    /// A read from a Rayon worker, which the two-step read could block, reads inline.
    #[test]
    fn retrieve_chunks_into_from_a_rayon_worker() -> Result<(), Box<dyn std::error::Error>> {
        let store = Arc::new(MemoryStore::default());
        let mut builder = ArrayBuilder::new(vec![16, 8], vec![4, 8], data_type::uint16(), 0u16);
        builder.subchunk_shape(vec![2, 8]);
        let array = builder.build(store.clone(), "/array")?;
        let data: Vec<u16> = (0..128).collect();
        array.store_array_subset(&[0..16, 0..8], &data, &Resources::default())?;
        let storage: Arc<dyn SyncReadableStorageTraits> = store;
        let resources = Resources::default()
            .with_compute_target(2)
            .with_io_target(8)
            .with_sync_io_pool_threshold(Some(Duration::ZERO));
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
        let output = pool.install(
            || -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>> {
                let mut output = vec![0u8; 128 * 2];
                let cells = UnsafeCellSlice::new(&mut output);
                let mut reads = Vec::new();
                for chunk in 0..4u64 {
                    // SAFETY: the output segments of the chunks are disjoint
                    let view = unsafe {
                        ArrayBytesFixedDisjointView::new(
                            cells,
                            2,
                            &[128],
                            ArraySubset::new_with_ranges(&[chunk * 32..(chunk + 1) * 32]),
                        )?
                    };
                    reads.push(ChunkRead {
                        key: array.chunk_key(&[chunk, 0])?,
                        shape: array.chunk_shape(&[chunk, 0])?,
                        indexer: PlanIndexer::Borrowed(&*ALL),
                        target: ArrayBytesTarget::from(view),
                        prepared: None,
                    });
                }
                retrieve_chunks_into(
                    &array.codecs_bound(),
                    &storage,
                    reads,
                    &CodecOptions::default(),
                    &resources,
                )?;
                Ok(output)
            },
        );
        let output: Vec<u16> = output
            .map_err(|err| err.to_string())?
            .chunks_exact(2)
            .map(|b| u16::from_ne_bytes([b[0], b[1]]))
            .collect();
        assert_eq!(output, data);
        Ok(())
    }

    /// Two boxes that together are a 4 x 8 chunk.
    static ALL: std::sync::LazyLock<Vec<ArraySubset>> = std::sync::LazyLock::new(|| {
        vec![
            ArraySubset::new_with_ranges(&[0..2, 0..8]),
            ArraySubset::new_with_ranges(&[2..4, 0..8]),
        ]
    });
}
