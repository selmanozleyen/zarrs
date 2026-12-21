//! Multi-chunk reads for callers that hold a codec chain and a storage handle rather than an
//! [`Array`](crate::array::Array).
//!
//! [`retrieve_chunks_into`] runs the chunks of one read on Rayon, one at a time on each thread,
//! until a [`ChunkIoProbe`] finds that a storage request takes longer than
//! [`Resources::sync_io_pool_threshold`]. The rest are read and decoded in two steps: their
//! requests run on a pool of readers, many at a time, and each is decoded on Rayon as it lands.
//! No decode runs in parallel with itself.

use std::ops::ControlFlow;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Duration;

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

use super::{
    ChunkIoProbe, ChunkIoSample, SyncIoHint, drive_prepare_then_with_io_hint, drive_with_io_hint,
};
use crate::IntoConcurrentLimitIterator;
#[cfg(not(target_arch = "wasm32"))]
use crate::array::StoreLatency;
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
/// Chunks are read and decoded on up to [`Resources::compute_target`] Rayon threads, each decode
/// single-threaded unless there are fewer chunks than threads. With the `async` feature, and not
/// from a Rayon worker or another executor, chunks of a store slower than
/// [`Resources::sync_io_pool_threshold`] (or found slow earlier, see [`Resources::store_latency`])
/// are read with up to [`Resources::io_target`] requests in flight within
/// [`Resources::fetched_bytes_limit`], each decode starting as its bytes land; their byte ranges
/// up to 64 KiB apart are read together unless [`Resources::read_coalescing`] is set.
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
    let readers = match resources.io_target() {
        0 => MAX_READERS,
        target => target.min(MAX_READERS),
    };
    // Fewer chunks than threads share the threads; the reads of a chunk may overlap
    let chunk_resources = resources.clone().with_compute_target(threads / decoders);
    let reader = ChunkReader {
        codecs,
        storage,
        read_hints: storage.read_hints(),
        options,
    };

    // The two-step read blocks on its requests and decodes, so not from a Rayon worker, which may
    // be needed to run them, nor from within another executor.
    #[cfg(all(feature = "async", not(target_arch = "wasm32")))]
    let two_step = rayon::current_thread_index().is_none() && futures::executor::enter().is_ok();
    #[cfg(not(all(feature = "async", not(target_arch = "wasm32"))))]
    let two_step = false;
    let probe = two_step
        .then(|| ChunkIoProbe::new(num_chunks, readers, decoders, resources))
        .flatten();
    #[cfg(not(target_arch = "wasm32"))]
    if let (Some(probe), Some(trusted)) = (
        &probe,
        resources.store_latency().and_then(StoreLatency::trusted),
    ) {
        probe.assume(u64::try_from(trusted.as_nanos()).unwrap_or(u64::MAX));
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
    #[cfg(not(target_arch = "wasm32"))]
    if let (Some(latency), Some(ns)) = (
        resources.store_latency(),
        probe.as_ref().and_then(ChunkIoProbe::measured_ns),
    ) {
        latency.record(Duration::from_nanos(ns));
    }

    let deferred = deferred
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner);
    if deferred.is_empty() {
        return Ok(());
    }
    #[cfg(all(feature = "async", not(target_arch = "wasm32")))]
    {
        // Each decode is offloaded to Rayon on its own
        two_step::read(
            &reader,
            &deferred,
            read,
            readers,
            &chunk_resources.with_compute_target(1),
        )
    }
    #[cfg(not(all(feature = "async", not(target_arch = "wasm32"))))]
    {
        unreachable!("chunks are deferred only to the two-step read")
    }
}

/// The slow end of how fast a store copies a whole chunk from memory (the page cache): 4 GB/s.
#[cfg(not(target_arch = "wasm32"))]
const PAGE_CACHE_BYTES_PER_NS: u64 = 4;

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
            let bytes = self.get_whole(&read.key, sample)?;
            return decode_whole(
                self.codecs,
                bytes,
                &read.shape,
                &mut read.target,
                self.options,
                resources,
            );
        }
        match self.run_planned(read, resources, sample) {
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
        sample: Option<(&ChunkIoProbe, ChunkIoSample)>,
    ) -> Result<(), CodecIoError> {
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
        #[cfg(not(target_arch = "wasm32"))]
        if let Some((probe, sample)) = sample {
            probe.end_measured(sample, io_hint.measured_io_ns());
        }
        result
    }

    /// Get all of the chunk at `key` with one request. A timed `sample` times the request net of
    /// moving its bytes at [`PAGE_CACHE_BYTES_PER_NS`], so a large chunk of a fast store is not
    /// taken for a slow store.
    fn get_whole(
        &self,
        key: &StoreKey,
        sample: Option<(&ChunkIoProbe, ChunkIoSample)>,
    ) -> Result<Option<Bytes>, StorageError> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some((probe, sample)) = sample {
            let start = std::time::Instant::now();
            let bytes = self.storage.get(key);
            let len = bytes
                .as_ref()
                .ok()
                .and_then(Option::as_ref)
                .map_or(0, Bytes::len);
            let moving = Duration::from_nanos(len as u64 / PAGE_CACHE_BYTES_PER_NS);
            let net = start.elapsed().saturating_sub(moving);
            probe.end_measured(
                sample,
                Some(u64::try_from(net.as_nanos()).unwrap_or(u64::MAX)),
            );
            return bytes;
        }
        #[cfg(target_arch = "wasm32")]
        let _ = sample;
        self.storage.get(key)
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

/// The two-step read of the chunks of a slow store: requests on a reader pool, decodes on Rayon.
#[cfg(all(feature = "async", not(target_arch = "wasm32")))]
mod two_step {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};

    use futures::StreamExt;
    use zarrs_codec::plan::{DecodeRequest, PlanIndexer, TaskTarget};
    use zarrs_codec::{ArrayBytesTarget, ArrayCodecTraits};
    use zarrs_storage::storage_adapter::sync_to_async::{
        SyncToAsyncSpawnBlocking, SyncToAsyncStorageAdapter,
    };
    use zarrs_storage::{
        AsyncReadableStorageTraits, ReadCoalescing, ReadHints, StorageError,
        SyncReadableStorageTraits,
    };

    use super::super::coalesce::effective_read_coalescing;
    use super::super::io_pool::IoPool;
    use super::super::{
        async_drive_offload, async_drive_prepare_then_offload, run_spawned, spawn_on_rayon,
        with_offload_scope,
    };
    use super::{ChunkRead, ChunkReadError, ChunkReader, PlannedRead, decode_whole, lock};
    use crate::array::Resources;
    use crate::array::codec::CodecIoError;
    use crate::array::codec::planned_partial_decoder::{
        fixed_decoded_elem_size, plan_ranged_whole_decode_static,
    };

    /// Read and decode `deferred` in two steps. This thread drives the chunks, as many at once
    /// as keep `readers` busy within the fetched bytes limit: their requests run on a pool of
    /// `readers` threads, and each decode runs single-threaded on Rayon as its bytes land.
    pub(super) fn read<'a, E>(
        reader: &ChunkReader<'_>,
        deferred: &[usize],
        read: &(dyn Fn(usize) -> Result<ChunkRead<'a>, E> + Sync),
        readers: usize,
        chunk_resources: &Resources,
    ) -> Result<(), E>
    where
        E: From<ChunkReadError>,
    {
        let pooled: Arc<PooledStorage> = Arc::new(SyncToAsyncStorageAdapter::new(
            Arc::clone(reader.storage),
            IoPoolSpawnBlocking(reader_pool(readers)),
        ));
        let mut resources = chunk_resources
            .clone()
            .with_compute_offload_threshold(Some(0));
        if resources.read_coalescing().is_none() {
            resources = resources.with_read_coalescing(slow_store_coalescing(reader.read_hints));
        }
        let fetched_bytes = chunk_fetched_bytes(reader, &resources);
        let limit = resources
            .fetched_bytes_limit()
            .map_or(u64::MAX, |limit| limit as u64);
        let (pooled, resources) = (&pooled, &resources);
        let read_chunk = |mut chunk: ChunkRead<'a>| async move {
            match run(reader, &mut chunk, pooled, resources).await {
                Ok(()) => Ok(None),
                Err(CodecIoError::Storage(StorageError::PreconditionFailed(_))) => Ok(Some(chunk)),
                Err(err) => Err(ChunkReadError::new(&chunk.key, err)),
            }
        };
        // Start chunks while readers are free and, but for one, the bytes the chunks in flight
        // may fetch are within the limit. A chunk that changed between the requests of its read
        // is read again inline once every decode offloaded for it has finished.
        let mut changed = Vec::new();
        with_offload_scope(|| {
            futures::executor::block_on(async {
                let mut chunks = deferred.iter().map(|&index| read(index)).peekable();
                let mut in_flight = futures::stream::FuturesUnordered::new();
                let mut bytes = 0u64;
                loop {
                    while in_flight.len() < readers {
                        let Some(chunk) = chunks.next_if(|chunk| {
                            in_flight.is_empty()
                                || chunk.as_ref().map_or(true, |chunk| {
                                    bytes.saturating_add(fetched_bytes(chunk)) <= limit
                                })
                        }) else {
                            break;
                        };
                        let chunk = chunk?;
                        let chunk_bytes = fetched_bytes(&chunk);
                        bytes = bytes.saturating_add(chunk_bytes);
                        let read = read_chunk(chunk);
                        in_flight.push(async move { (chunk_bytes, read.await) });
                    }
                    let Some((chunk_bytes, result)) = in_flight.next().await else {
                        return Ok::<(), E>(());
                    };
                    bytes -= chunk_bytes;
                    changed.extend(result.map_err(E::from)?);
                }
            })
        })?;
        for mut chunk in changed {
            reader
                .reread(&mut chunk, chunk_resources)
                .map_err(|err| ChunkReadError::new(&chunk.key, err))?;
        }
        Ok(())
    }

    /// The bytes a chunk read may fetch, for the fetched bytes limit: its selected elements and a
    /// coalescing gap after each of its boxes, within the whole chunk.
    fn chunk_fetched_bytes(
        reader: &ChunkReader<'_>,
        resources: &Resources,
    ) -> impl Fn(&ChunkRead<'_>) -> u64 {
        let elem_size = fixed_decoded_elem_size(reader.codecs.data_type()).unwrap_or(1);
        let gap = effective_read_coalescing(resources, reader.read_hints.coalescing)
            .map_or(0, |coalescing| coalescing.max_gap);
        move |chunk| {
            let indexer = chunk.indexer.as_indexer();
            let boxes = indexer
                .as_array_subsets()
                .map_or(1, |boxes| boxes.len() as u64);
            let whole = chunk
                .shape
                .iter()
                .map(|extent| extent.get())
                .fold(elem_size, u64::saturating_mul);
            indexer
                .len()
                .saturating_mul(elem_size)
                .saturating_add(boxes.saturating_mul(gap))
                .min(whole)
        }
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
    /// A request of a store read in two steps took at least
    /// [`Resources::sync_io_pool_threshold`] (100 µs by default), in which a local disk reads tens
    /// of KiB more.
    const SLOW_STORE_GAP: u64 = 64 << 10;

    /// Read `read` with its requests on the reader pool and its decodes offloaded to Rayon.
    ///
    /// Runs in [`with_offload_scope`] on its thread, which waits for every decode offloaded here.
    async fn run(
        reader: &ChunkReader<'_>,
        read: &mut ChunkRead<'_>,
        pooled: &Arc<PooledStorage>,
        resources: &Resources,
    ) -> Result<(), CodecIoError> {
        let (key, shape, prepared) = (read.key.clone(), read.shape.clone(), read.prepared);
        // SAFETY: this runs in `with_offload_scope` on the thread that polls it, and every decode
        // below is offloaded from that thread (the offload driver offloads only from the thread
        // that polls it), so the scope waits for each decode before `read` is used again or given
        // back to the caller.
        let (indexer, mut target) = unsafe {
            (
                std::mem::transmute::<PlanIndexer<'_>, PlanIndexer<'static>>(
                    PlanIndexer::Borrowed(read.indexer.as_indexer()),
                ),
                std::mem::transmute::<ArrayBytesTarget<'_>, ArrayBytesTarget<'static>>(
                    read.target.reborrow(),
                ),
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
        coalescing: Mutex<Option<zarrs_storage::ReadCoalescing>>,
        fails: Mutex<Option<StoreKey>>,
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
                coalescing: Mutex::new(None),
                fails: Mutex::new(None),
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
            if self.fails.lock().unwrap().as_ref() == Some(key) {
                return Err(zarrs_storage::StorageError::Other("failed".to_string()));
            }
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
                .with_coalescing(*self.coalescing.lock().unwrap())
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
    /// worker while that latency is trusted, and times a request again once it is not.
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
        let latency = StoreLatency::trusted_for(Duration::from_mins(10));
        let untrusted = StoreLatency::trusted_for(Duration::ZERO);
        let resources = Resources::default()
            .with_compute_target(2)
            .with_io_target(8)
            .with_sync_io_pool_threshold(Some(threshold));
        // Returns the number of requests sent from a Rayon worker, i.e. while timing the store
        let read_all = |latency: &StoreLatency| -> Result<usize, Box<dyn std::error::Error>> {
            let resources = resources.clone().with_store_latency(Some(latency.clone()));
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
        assert!(read_all(&latency)? > 0);
        assert!(latency.get().is_some_and(|latency| latency >= threshold));
        // The next one sends every request from the reader pool
        assert_eq!(read_all(&latency)?, 0);
        // A latency no longer trusted is measured again, here once the store has become fast
        assert!(read_all(&untrusted)? > 0);
        assert!(untrusted.get().is_some_and(|latency| latency >= threshold));
        assert!(read_all(&untrusted)? > 0);
        slow.delay.store(0, SeqCst);
        assert!(read_all(&untrusted)? > 0);
        assert!(untrusted.get().is_some_and(|latency| latency < threshold));
        Ok(())
    }

    /// A whole chunk fetch is timed net of moving its bytes: 0.5 ms for a 4 MiB chunk is a fast
    /// store, read inline, and 0.5 ms for a small chunk a slow one.
    #[cfg(feature = "async")]
    #[test]
    fn retrieve_chunks_into_times_a_whole_chunk_net_of_its_bytes()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::sync::atomic::Ordering::SeqCst;
        for (rows, inline) in [(4096u64, true), (4, false)] {
            let store = Arc::new(MemoryStore::default());
            let array = ArrayBuilder::new(
                vec![6 * rows, 1024],
                vec![rows, 1024],
                data_type::uint8(),
                0u8,
            )
            .build(store.clone(), "/array")?;
            let data = vec![1u8; usize::try_from(6 * rows * 1024)?];
            array.store_array_subset(&[0..6 * rows, 0..1024], &data, &Resources::default())?;
            let slow = Arc::new(SlowStore::new(store, Duration::from_micros(500)));
            let storage: Arc<dyn SyncReadableStorageTraits> = slow.clone();
            let resources = Resources::default()
                .with_compute_target(2)
                .with_io_target(8)
                .with_sync_io_pool_threshold(Some(Duration::from_micros(250)));
            let whole = ArraySubset::new_with_ranges(&[0..rows, 0..1024]);
            let mut output = vec![0u8; data.len()];
            let cells = UnsafeCellSlice::new(&mut output);
            let mut reads = Vec::new();
            for chunk in 0..6u64 {
                let len = rows * 1024;
                // SAFETY: the output segments of the chunks are disjoint
                let view = unsafe {
                    ArrayBytesFixedDisjointView::new(
                        cells,
                        1,
                        &[6 * len],
                        ArraySubset::new_with_ranges(&[chunk * len..(chunk + 1) * len]),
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
            retrieve_chunks_into(
                &array.codecs_bound(),
                &storage,
                reads,
                &CodecOptions::default(),
                &resources,
            )?;
            assert_eq!(output, data);
            // Inline, every request is sent from a Rayon worker
            let pooled = 6 - slow.on_rayon.load(SeqCst);
            assert_eq!(
                pooled == 0,
                inline,
                "{rows} rows: {pooled} requests on the reader pool"
            );
        }
        Ok(())
    }

    /// A slow store's chunks in flight fetch no more than the fetched bytes limit, but for one.
    #[cfg(feature = "async")]
    #[test]
    fn retrieve_chunks_into_keeps_to_the_fetched_bytes_limit()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::sync::atomic::Ordering::SeqCst;
        let store = Arc::new(MemoryStore::default());
        let array = ArrayBuilder::new(vec![32, 8], vec![4, 8], data_type::uint16(), 0u16)
            .build(store.clone(), "/array")?;
        let data: Vec<u16> = (0..256).collect();
        array.store_array_subset(&[0..32, 0..8], &data, &Resources::default())?;
        let slow = Arc::new(SlowStore::new(store, Duration::from_millis(5)));
        let storage: Arc<dyn SyncReadableStorageTraits> = slow.clone();
        // A chunk is 64 bytes
        for (limit, most) in [(Some(64), 1), (Some(128), 2), (None, 8)] {
            let resources = Resources::default()
                .with_compute_target(1)
                .with_io_target(8)
                .with_sync_io_pool_threshold(Some(Duration::ZERO))
                .with_fetched_bytes_limit(limit);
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
            slow.peak.store(0, SeqCst);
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
            let peak = slow.peak.load(SeqCst);
            assert!(peak <= most, "limit {limit:?}: {peak} requests at once");
            assert!(
                limit.is_some() || peak > 2,
                "{peak} requests at once without a limit"
            );
        }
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
        let slow = Arc::new(SlowStore::new(store, Duration::ZERO));
        let storage: Arc<dyn SyncReadableStorageTraits> = slow.clone();
        // Every 32nd row of each chunk: 256 byte rows 7936 bytes apart
        let rows: Vec<ArraySubset> = (0..32)
            .map(|i| ArraySubset::new_with_ranges(&[i * 32..i * 32 + 1, 0..256]))
            .collect();
        let hint = Some(zarrs_storage::ReadCoalescing::new(4 << 10, 1 << 20));
        let cases = [
            // Inline, with the store's hint
            (None, hint, None, 64),
            // In two steps: each chunk's rows in one request
            (Some(Duration::ZERO), hint, None, 2),
            // A coalesced request is still at most the hinted size: 8 rows of 64 KiB
            (
                Some(Duration::ZERO),
                Some(zarrs_storage::ReadCoalescing::new(4 << 10, 64 << 10)),
                None,
                8,
            ),
            // No coalescing without a hint, or with the caller's
            (Some(Duration::ZERO), None, None, 64),
            (Some(Duration::ZERO), hint, hint, 64),
        ];
        for (threshold, store_hint, caller, ranges) in cases {
            slow.coalescing.lock().unwrap().clone_from(&store_hint);
            let resources = Resources::default()
                .with_compute_target(1)
                .with_io_target(8)
                .with_sync_io_pool_threshold(threshold)
                .with_read_coalescing(caller);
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
            assert_eq!(
                slow.ranges.load(SeqCst),
                ranges,
                "threshold {threshold:?}, hint {store_hint:?}, caller {caller:?}"
            );
        }
        Ok(())
    }

    /// A chunk that fails while others are in flight on the reader pool fails the read, naming it.
    #[cfg(feature = "async")]
    #[test]
    fn retrieve_chunks_into_names_a_chunk_failed_in_flight()
    -> Result<(), Box<dyn std::error::Error>> {
        let store = Arc::new(MemoryStore::default());
        let array = ArrayBuilder::new(vec![32, 8], vec![4, 8], data_type::uint16(), 0u16)
            .build(store.clone(), "/array")?;
        let data: Vec<u16> = (0..256).collect();
        array.store_array_subset(&[0..32, 0..8], &data, &Resources::default())?;
        let slow = Arc::new(SlowStore::new(store, Duration::from_millis(2)));
        let failing = array.chunk_key(&[5, 0])?;
        *slow.fails.lock().unwrap() = Some(failing.clone());
        let storage: Arc<dyn SyncReadableStorageTraits> = slow.clone();
        let resources = Resources::default()
            .with_compute_target(1)
            .with_io_target(8)
            .with_sync_io_pool_threshold(Some(Duration::ZERO));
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
        let err = retrieve_chunks_into(
            &array.codecs_bound(),
            &storage,
            reads,
            &CodecOptions::default(),
            &resources,
        )
        .unwrap_err();
        assert_eq!(err.key, failing);
        Ok(())
    }

    /// A read from within another executor, in which the two-step read could not block, reads
    /// inline.
    #[cfg(feature = "async")]
    #[test]
    fn retrieve_chunks_into_from_an_executor() -> Result<(), Box<dyn std::error::Error>> {
        let store = Arc::new(MemoryStore::default());
        let array = ArrayBuilder::new(vec![16, 8], vec![4, 8], data_type::uint16(), 0u16)
            .build(store.clone(), "/array")?;
        let data: Vec<u16> = (0..128).collect();
        array.store_array_subset(&[0..16, 0..8], &data, &Resources::default())?;
        let storage: Arc<dyn SyncReadableStorageTraits> = store;
        let resources = Resources::default()
            .with_compute_target(1)
            .with_io_target(8)
            .with_sync_io_pool_threshold(Some(Duration::ZERO));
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
        futures::executor::block_on(async {
            retrieve_chunks_into(
                &array.codecs_bound(),
                &storage,
                reads,
                &CodecOptions::default(),
                &resources,
            )
        })?;
        let output: Vec<u16> = output
            .chunks_exact(2)
            .map(|b| u16::from_ne_bytes([b[0], b[1]]))
            .collect();
        assert_eq!(output, data);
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
