//! Multi-chunk reads for callers that hold a codec chain and a storage handle rather than an
//! [`Array`](crate::array::Array).
//!
//! [`retrieve_chunks_into`] reads the chunks of one read as a read pool and a decode pool would.
//! Each chunk is first read without waiting for data I/O while the store serves such reads (e.g.
//! from the OS page cache, see
//! [`try_get_partial_many`](SyncReadableStorageTraits::try_get_partial_many)), then, if they would
//! wait, with requests coalesced for reads that wait. With two or more chunks and more than half
//! as many as Rayon threads (so on Rayon each would have a single thread), each chunk's read is
//! started on a reader thread, many at a time, its larger decode steps running single-threaded on
//! Rayon as its bytes land, and the rest of its read carrying on where a step it waited for
//! finished (with the `async` feature); otherwise the chunks are read and decoded on Rayon,
//! sharing its threads.
//!
//! The selection of a chunk whose stored bytes are its elements is read straight into its target
//! from a store that reads into buffers
//! ([`reads_into`](SyncReadableStorageTraits::reads_into)), with no read buffer to decode.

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
/// that finds the chunk changed since its decoder was prepared empties the slot. A read of a shard
/// straight into its target keeps the index it reads, as a prepared decoder of the shard.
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
/// With two or more chunks and more than half as many as [`Resources::compute_target`] Rayon
/// threads, so that on Rayon each would have a single thread (and with the `async` feature, not
/// from a Rayon worker, an I/O pool worker or another executor), as many chunks as the larger of
/// [`Resources::io_target`] and those Rayon threads (at most 128) are read at a time, as many as
/// fit [`Resources::fetched_bytes_limit`], each started on a reader thread, with up to
/// [`Resources::io_target`] requests that wait in flight. Each of its decode steps of at least
/// [`Resources::compute_offload_threshold`] bytes runs single-threaded on Rayon as its bytes land,
/// and the rest of the chunk's read carries on there, with no thread waiting for it; a smaller
/// step runs where the read is. Otherwise each chunk is read and decoded on Rayon, the chunks
/// sharing the threads (at least two each with at most half as many chunks as threads; a single
/// chunk on the calling thread).
///
/// The selection of a chunk whose stored bytes are its elements (its codecs pass its bytes through,
/// alone or as the subchunk codecs of a shard) is read straight into its target from a store that
/// reads into buffers ([`reads_into`](SyncReadableStorageTraits::reads_into)): its stored runs in
/// one read, which reads through the gaps between them of at most the coalescing gap. If such a
/// read finds the chunk is not as expected, it is read as any other, which writes its target again.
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
        raw: raw::layout(codecs, storage.read_hints(), storage.reads_into()),
    };

    let cached = CachedReads::new(&reader);

    // Two or more chunks that would each have a single Rayon thread (more than half as many chunks
    // as threads) gain nothing from reading on Rayon: a reader pool and a decode pool, so no Rayon
    // thread waits for I/O, and only the decode steps that are worth it wake Rayon. (A single chunk
    // is read on the calling thread.) A two-step read blocks until its chunks are read, so not from
    // a Rayon worker, which may be needed to run their decodes, a reader, or within another
    // executor.
    #[cfg(all(feature = "async", not(target_arch = "wasm32")))]
    if num_chunks > 1
        && threads / decoders < 2
        && rayon::current_thread_index().is_none()
        && !super::io_pool::IoPool::in_any_pool()
        && futures::executor::enter().is_ok()
    {
        // At least as many chunks in flight as decoders
        let readers = match resources.io_target() {
            0 => MAX_READERS,
            target => target.max(threads).min(MAX_READERS),
        };
        return two_step::read(
            &reader,
            &cached,
            num_chunks,
            read,
            readers,
            &resources.clone().with_compute_target(1),
        );
    }

    // The chunks share the threads (a single chunk on this thread); the reads of a chunk may
    // overlap
    let chunk_resources = resources.clone().with_compute_target(threads / decoders);
    (0..num_chunks)
        .concurrent_limit(decoders)
        .try_for_each(|index| -> Result<(), E> {
            let mut chunk = read(index)?;
            if read_raw(&reader, &cached, &mut chunk, &chunk_resources, || ())? {
                return Ok(());
            }
            let tried = cached.read(&mut chunk, &chunk_resources)?;
            if tried == Tried::Served {
                return Ok(());
            }
            let resources = tried.resources(&chunk_resources, reader.read_hints);
            Ok(reader.run(&mut chunk, &resources)?)
        })
}

/// The most chunks in flight, and reader threads, of a two-step read.
#[cfg(all(feature = "async", not(target_arch = "wasm32")))]
const MAX_READERS: usize = 128;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Reads of chunks that do not wait for data I/O, until the store answers that it never serves
/// one.
struct CachedReads<'r> {
    reader: &'r ChunkReader<'r>,
    supported: AtomicBool,
    /// Whether the store reads into buffers, as it answered so far.
    reads_into: AtomicBool,
    /// Whether the store reads into buffers without waiting, as it answered so far.
    tries_into: AtomicBool,
}

impl<'r> CachedReads<'r> {
    fn new(reader: &'r ChunkReader<'r>) -> Self {
        Self {
            reader,
            supported: AtomicBool::new(true),
            reads_into: AtomicBool::new(true),
            tries_into: AtomicBool::new(true),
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
    /// How the stored bytes of a chunk are its elements, if they are.
    raw: Option<raw::Layout<'r>>,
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

/// Read the selection of `chunk` straight into its target if its stored bytes are its elements:
/// first without waiting while the store serves such reads, then with waiting, holding what `wait`
/// returns (e.g. a permit for a request) while it does, the ranges of each read coalesced as for
/// any other read.
///
/// Returns `false` if the chunk is to be read as any other (e.g. it is missing, or its stored bytes
/// are not its elements); its target may then be partly written.
fn read_raw<W>(
    reader: &ChunkReader<'_>,
    cached: &CachedReads<'_>,
    chunk: &mut ChunkRead<'_>,
    resources: &Resources,
    wait: impl FnOnce() -> W,
) -> Result<bool, ChunkReadError> {
    let Some(layout) = reader.raw else {
        return Ok(false);
    };
    if !cached.reads_into.load(Ordering::Relaxed) {
        return Ok(false);
    }
    let key = chunk.key.clone();
    let storage = reader.storage.as_ref();
    let hints = reader.read_hints;
    let max_gap =
        |coalescing: Option<zarrs_storage::ReadCoalescing>| coalescing.map_or(0, |c| c.max_gap);
    let mut tried = Tried::Unsupported;
    if cached.supported.load(Ordering::Relaxed) && cached.tries_into.load(Ordering::Relaxed) {
        // Coalesced as the store hints, as any read that does not wait
        let gap = max_gap(hints.coalescing);
        match raw::read(
            layout,
            reader.codecs,
            storage,
            chunk,
            false,
            gap,
            reader.options,
        ) {
            Ok(raw::Read::Done) => return Ok(true),
            Ok(raw::Read::Other) => return Ok(false),
            Ok(raw::Read::Copies) => {
                cached.reads_into.store(false, Ordering::Relaxed);
                return Ok(false);
            }
            Ok(raw::Read::Unsupported) => cached.tries_into.store(false, Ordering::Relaxed),
            // An error, as a read that waits meets it again unless it is transient
            Ok(raw::Read::WouldBlock) | Err(_) => tried = Tried::WouldBlock,
        }
    }
    let resources = tried.resources(resources, hints);
    let gap = max_gap(super::coalesce::effective_read_coalescing(
        &resources,
        hints.coalescing,
    ));
    let _waiting = wait();
    match raw::read(
        layout,
        reader.codecs,
        storage,
        chunk,
        true,
        gap,
        reader.options,
    )
    .map_err(|err| ChunkReadError::new(&key, err))?
    {
        raw::Read::Done => Ok(true),
        raw::Read::Copies => {
            cached.reads_into.store(false, Ordering::Relaxed);
            Ok(false)
        }
        raw::Read::Other | raw::Read::WouldBlock | raw::Read::Unsupported => Ok(false),
    }
}

/// Reads of selections of chunks whose stored bytes are their elements, straight into their
/// targets.
mod raw {
    use std::mem::MaybeUninit;
    use std::num::NonZeroU64;
    use std::ops::Range;

    use zarrs_codec::{
        ArrayBytesFixedDisjointView, ArrayBytesTarget, ArrayCodecTraits, ArrayToBytesCodecTraits,
        CodecError, CodecOptions,
    };
    use zarrs_storage::byte_range::ByteRange;
    use zarrs_storage::{
        PartialReadMeta, PartialReadOptions, ReadHints, ReadIntoBuffers, StorageError, StoreKey,
        SyncReadableStorageTraits, TryRead,
    };

    use super::{ChunkRead, PreparedSlot};
    use crate::array::CodecChainBound;
    use crate::array::codec::CodecIoError;
    use crate::array::codec::array_to_bytes::sharding::{
        ShardingCodecBound, ShardingIndexLocation, decode_index_of, index_encoded_size,
        prepared_shard, prepared_shard_index,
    };
    use crate::array::codec::planned_partial_decoder::fixed_decoded_elem_size;

    /// The fewest bytes on average of the buffers of a read: reads of many shorter buffers (e.g.
    /// of a selection of single columns) are slower than a read and a copy.
    const MIN_BUFFER_LEN: u64 = 256;

    /// The most runs of stored bytes of a chunk read straight into its target: a selection of
    /// more is read as any other, sparing their bookkeeping.
    const MAX_PIECES: usize = 1 << 16;

    /// How the stored bytes of a chunk may be its elements.
    #[derive(Clone, Copy)]
    pub(super) enum Layout<'c> {
        /// The stored bytes of a chunk may be its elements.
        Chunk,
        /// A chunk is a shard whose subchunks' stored bytes may be their elements.
        Shard(&'c ShardingCodecBound),
    }

    /// How the stored bytes of a chunk encoded with `codecs` may be its elements, if a store with
    /// `hints` reads straight into buffers (`reads_into`).
    ///
    /// A shard is read with a request for its index and others for its subchunks, so not from a
    /// store with conditional reads, which the reads of a shard that may change use to see one
    /// version of it.
    pub(super) fn layout(
        codecs: &CodecChainBound,
        hints: ReadHints,
        reads_into: bool,
    ) -> Option<Layout<'_>> {
        if !reads_into
            || !codecs.array_to_array_codecs().is_empty()
            || !codecs.bytes_to_bytes_codecs().is_empty()
        {
            return None;
        }
        match codecs
            .array_to_bytes_codec()
            .as_any()
            .downcast_ref::<ShardingCodecBound>()
        {
            Some(_) if hints.supports_conditional_read => None,
            Some(sharding) => Some(Layout::Shard(sharding)),
            None => Some(Layout::Chunk),
        }
    }

    /// The end of a raw read.
    pub(super) enum Read {
        /// The selection is read into its target.
        Done,
        /// The chunk is to be read as any other: it is missing, its stored bytes are not its
        /// elements, or they are not as expected.
        Other,
        /// A read would wait.
        WouldBlock,
        /// The store never reads into buffers without waiting.
        Unsupported,
        /// The store does not read into buffers: it copies.
        Copies,
    }

    /// Selected bytes of a chunk: where they are stored (`None` if in a missing subchunk, so the
    /// fill value) and where they go among the bytes of the target, in C order.
    #[derive(Clone, Copy, Debug)]
    struct Piece {
        stored: Option<u64>,
        target: u64,
        len: u64,
    }

    /// What the reads of a stored chunk must find.
    #[derive(Clone, Copy)]
    enum Expect {
        /// A value of this size.
        Size(u64),
        /// A shard, of this size if known, whose subchunks lie between its index and its end.
        Shard {
            index_size: u64,
            location: ShardingIndexLocation,
            size: Option<u64>,
        },
    }

    impl Expect {
        /// Whether a read of `range` of a value of `size` finds what it must.
        fn holds(self, size: Option<u64>, range: Range<u64>) -> bool {
            let Some(size) = size else {
                return false;
            };
            match self {
                Self::Size(expected) => size == expected && range.end <= size,
                Self::Shard {
                    index_size,
                    location,
                    size: expected,
                } => {
                    let data = data_region(index_size, location, size);
                    expected.is_none_or(|expected| expected == size)
                        && data.start <= range.start
                        && range.end <= data.end
                }
            }
        }
    }

    /// The bytes of a shard of `size` that its subchunks lie in.
    fn data_region(index_size: u64, location: ShardingIndexLocation, size: u64) -> Range<u64> {
        match location {
            ShardingIndexLocation::Start => index_size..size,
            ShardingIndexLocation::End => 0..size.saturating_sub(index_size),
        }
    }

    /// Read the selection of `chunk`, encoded with `codecs` laid out as `layout`, into its
    /// target, with waiting if `wait`, coalescing ranges at most `max_gap` bytes apart.
    pub(super) fn read(
        layout: Layout<'_>,
        codecs: &CodecChainBound,
        storage: &dyn SyncReadableStorageTraits,
        chunk: &mut ChunkRead<'_>,
        wait: bool,
        max_gap: u64,
        options: &CodecOptions,
    ) -> Result<Read, CodecIoError> {
        let ChunkRead {
            key,
            shape,
            indexer,
            target,
            prepared,
        } = chunk;
        let ArrayBytesTarget::Fixed(view) = target else {
            return Ok(Read::Other);
        };
        let indexer = indexer.as_indexer();
        let element_size = view.data_type_size();
        if indexer.is_empty()
            || view.num_elements() != indexer.len()
            || fixed_decoded_elem_size(codecs.data_type()) != Some(element_size as u64)
        {
            return Ok(Read::Other);
        }
        // Regions of the target too short to read into one by one, unless there is only one
        let region = view.contiguous_bytes_len() as u64;
        if region < MIN_BUFFER_LEN && region < view.num_elements() * element_size as u64 {
            return Ok(Read::Other);
        }
        let shape_u64: Vec<u64> = shape.iter().map(|extent| extent.get()).collect();
        // A whole shard with no slot to keep its index in is read with one request, as any other
        if matches!(layout, Layout::Shard(_))
            && prepared.is_none()
            && indexer.covers_array(&shape_u64)
        {
            return Ok(Read::Other);
        }
        // The selected bytes, in the order of the elements of the target
        let ranges = indexer
            .iter_contiguous_byte_ranges(&shape_u64, element_size)
            .map_err(|err| CodecError::Other(err.to_string()))?;
        match layout {
            Layout::Chunk => {
                if !codecs.is_decode_passthrough(shape)? {
                    return Ok(Read::Other);
                }
                let mut target = 0;
                let mut pieces = Vec::new();
                for range in ranges {
                    if pieces.len() == MAX_PIECES {
                        return Ok(Read::Other);
                    }
                    let len = range.end - range.start;
                    pieces.push(Piece {
                        stored: Some(range.start),
                        target,
                        len,
                    });
                    target += len;
                }
                let size = shape_u64.iter().product::<u64>() * element_size as u64;
                let expect = Expect::Size(size);
                read_pieces(storage, key, view, pieces, expect, &[], None, wait, max_gap)
            }
            Layout::Shard(codec) => {
                let shard = Shard {
                    codec,
                    key,
                    shape,
                    element_size: element_size as u64,
                };
                match shard.pieces(storage, ranges, *prepared, wait, options)? {
                    Ok((pieces, expect)) => {
                        let fill_value = codec.fill_value.as_ne_bytes();
                        let slot = *prepared;
                        read_pieces(
                            storage, key, view, pieces, expect, fill_value, slot, wait, max_gap,
                        )
                    }
                    Err(read) => Ok(read),
                }
            }
        }
    }

    /// A shard whose subchunks' stored bytes may be their elements.
    struct Shard<'s> {
        codec: &'s ShardingCodecBound,
        key: &'s StoreKey,
        shape: &'s [NonZeroU64],
        element_size: u64,
    }

    impl Shard<'_> {
        /// Where the selected `ranges` of the bytes of the shard, as if it were stored as its
        /// elements, are stored, from its index (that kept in `slot`, else read and then kept),
        /// and what the reads of them must find.
        #[allow(clippy::wildcard_enum_match_arm)]
        fn pieces(
            &self,
            storage: &dyn SyncReadableStorageTraits,
            ranges: impl Iterator<Item = Range<u64>>,
            slot: Option<&PreparedSlot>,
            wait: bool,
            options: &CodecOptions,
        ) -> Result<Result<(Vec<Piece>, Expect), Read>, CodecIoError> {
            let (codec, shape) = (self.codec, self.shape);
            let inner = &codec.subchunk_shape;
            if shape.is_empty()
                || inner.len() != shape.len()
                || std::iter::zip(shape, inner).any(|(s, i)| s.get() % i.get() != 0)
                || !codec.inner_codecs.is_decode_passthrough(inner)?
            {
                return Ok(Err(Read::Other));
            }
            let shape: Vec<u64> = shape.iter().map(|extent| extent.get()).collect();
            let inner: Vec<u64> = inner.iter().map(|extent| extent.get()).collect();
            let per_shard: Vec<u64> = std::iter::zip(&shape, &inner).map(|(s, i)| s / i).collect();
            let per_shard_nz: Vec<NonZeroU64> = per_shard
                .iter()
                .map(|&n| NonZeroU64::new(n).expect("non-zero"))
                .collect();
            let element_size = self.element_size;
            let Some(located) = locate(&shape, &inner, &per_shard, element_size, ranges) else {
                return Ok(Err(Read::Other));
            };

            let index_size = index_encoded_size(codec, &per_shard_nz)?;
            let inner_bytes = inner.iter().product::<u64>() * element_size;
            let location = codec.index_location;
            let kept = slot.and_then(PreparedSlot::get);
            let (entries, size): (Option<std::borrow::Cow<'_, [u64]>>, Option<u64>) =
                match kept.as_deref().and_then(prepared_shard_index) {
                    Some(entries) => (Some(entries.into()), None),
                    None => {
                        match self.read_index(storage, index_size, &per_shard_nz, wait, options)? {
                            Ok((entries, size)) => (Some(entries.into()), Some(size)),
                            Err(read) => return Ok(Err(read)),
                        }
                    }
                };
            if let Some(entries) = &entries {
                // Each stored subchunk holds its elements, after the index of a shard that starts
                // with its index, and (if the size of the shard is known) before the end of the
                // data of the shard
                let data = size.map_or(0..u64::MAX, |size| data_region(index_size, location, size));
                let first = match location {
                    ShardingIndexLocation::Start => index_size,
                    ShardingIndexLocation::End => 0,
                };
                let valid = |&[offset, len]: &[u64; 2]| {
                    (offset, len) == (u64::MAX, u64::MAX)
                        || (len == inner_bytes
                            && offset >= first.max(data.start)
                            && offset.checked_add(len).is_some_and(|end| end <= data.end))
                };
                if !entries.as_chunks::<2>().0.iter().all(valid) {
                    // A kept index no longer reads the shard
                    if let Some(slot) = slot.filter(|_| size.is_none()) {
                        slot.clear();
                    }
                    return Ok(Err(Read::Other));
                }
                // Keep an index just read and found valid
                if let Some(slot) = slot.filter(|_| size.is_some()) {
                    slot.fill(&prepared_shard(codec, self.shape, entries.to_vec())?);
                }
            }
            let pieces = located
                .into_iter()
                .map(|(subchunk, within, target, len)| {
                    let stored = entries.as_ref().and_then(|entries| {
                        let index = usize::try_from(subchunk).expect("an index of the index");
                        let (offset, size) = (entries[2 * index], entries[2 * index + 1]);
                        ((offset, size) != (u64::MAX, u64::MAX)).then(|| offset + within)
                    });
                    Piece {
                        stored,
                        target,
                        len,
                    }
                })
                .collect();
            let expect = Expect::Shard {
                index_size,
                location,
                size,
            };
            Ok(Ok((pieces, expect)))
        }

        /// Read and decode the index of the shard, and its size.
        #[allow(clippy::wildcard_enum_match_arm)]
        fn read_index(
            &self,
            storage: &dyn SyncReadableStorageTraits,
            index_size: u64,
            per_shard: &[NonZeroU64],
            wait: bool,
            options: &CodecOptions,
        ) -> Result<Result<(Vec<u64>, u64), Read>, CodecIoError> {
            let range = match self.codec.index_location {
                ShardingIndexLocation::Start => ByteRange::FromStart(0, Some(index_size)),
                ShardingIndexLocation::End => ByteRange::Suffix(index_size),
            };
            let ranges = || Box::new([range].into_iter());
            let read = if wait {
                storage.get_partial_many_with_meta(
                    self.key,
                    ranges(),
                    &PartialReadOptions::default(),
                )?
            } else {
                match storage.try_get_partial_many(
                    self.key,
                    ranges(),
                    &PartialReadOptions::default(),
                )? {
                    TryRead::Ready(read) => read,
                    TryRead::Unsupported => return Ok(Err(Read::Unsupported)),
                    _ => return Ok(Err(Read::WouldBlock)),
                }
            };
            let Some((
                mut index,
                PartialReadMeta {
                    total_size: Some(size),
                    ..
                },
            )) = read
            else {
                return Ok(Err(Read::Other));
            };
            let index = index
                .next()
                .ok_or_else(|| StorageError::Other("a read of one range read none".into()))??;
            let entries = decode_index_of(self.codec, &index, per_shard, options)?;
            Ok(Ok((entries, size)))
        }
    }

    /// `pieces` merged where next to each other where they are stored too, then split at the
    /// contiguous regions (of `region` bytes) of the target.
    fn tile(pieces: Vec<Piece>, region: u64) -> Vec<Piece> {
        let mut merged: Vec<Piece> = Vec::with_capacity(pieces.len());
        for piece in pieces {
            if let Some(last) = merged.last_mut()
                && last.target + last.len == piece.target
                && match (last.stored, piece.stored) {
                    (Some(last_stored), Some(stored)) => last_stored + last.len == stored,
                    (None, None) => true,
                    _ => false,
                }
            {
                last.len += piece.len;
            } else {
                merged.push(piece);
            }
        }
        let mut split = Vec::with_capacity(merged.len());
        for mut piece in merged {
            while piece.len > 0 {
                let len = piece.len.min(region - piece.target % region);
                split.push(Piece { len, ..piece });
                piece.target += len;
                piece.len -= len;
                piece.stored = piece.stored.map(|stored| stored + len);
            }
        }
        split
    }

    /// Where the selected `ranges` of the bytes of a shard of `shape`, as if it were stored as its
    /// elements of `element_size` bytes, lie in its subchunks of `inner` (`per_shard` of them along
    /// each dimension): `(subchunk, offset in it, offset in the target, bytes)` of each run, or
    /// `None` if they are too many or too short to read into buffers.
    fn locate(
        shape: &[u64],
        inner: &[u64],
        per_shard: &[u64],
        element_size: u64,
        ranges: impl Iterator<Item = Range<u64>>,
    ) -> Option<Vec<(u64, u64, u64, u64)>> {
        // Where the selected bytes lie in the subchunks: runs of elements in C order stored
        // contiguously, to the end of a block of a subchunk through the trailing dimensions in
        // which the subchunks span the shard
        let dims = shape.len();
        let split = (1..dims)
            .rev()
            .find(|&dim| inner[dim] != shape[dim])
            .unwrap_or(0);
        let trailing: u64 = shape[split + 1..].iter().product();
        let block = inner[split] * trailing;
        let mut coords = vec![0u64; dims];
        let mut located = Vec::new();
        let mut target = 0u64;
        for range in ranges {
            let mut at = range.start;
            while at < range.end {
                if located.len() == MAX_PIECES {
                    return None;
                }
                let mut element = at / element_size;
                for dim in (0..dims).rev() {
                    coords[dim] = element % shape[dim];
                    element /= shape[dim];
                }
                let (mut subchunk, mut within, mut tail) = (0u64, 0u64, 0u64);
                for dim in 0..dims {
                    subchunk = subchunk * per_shard[dim] + coords[dim] / inner[dim];
                    within = within * inner[dim] + coords[dim] % inner[dim];
                }
                for dim in split + 1..dims {
                    tail = tail * shape[dim] + coords[dim];
                }
                let into_block = coords[split] % inner[split] * trailing + tail;
                let len = ((block - into_block) * element_size).min(range.end - at);
                located.push((subchunk, within * element_size, target, len));
                target += len;
                at += len;
            }
        }
        (located.len() <= 1 || target >= located.len() as u64 * MIN_BUFFER_LEN).then_some(located)
    }

    /// Read `pieces` of `key` into `view`, filling those not stored with `fill_value`, with waiting
    /// if `wait`, the pieces stored at most `max_gap` bytes apart with one read (of the bytes
    /// between them too), emptying `slot` if the chunk is not as its kept index says.
    #[allow(clippy::too_many_arguments)]
    fn read_pieces(
        storage: &dyn SyncReadableStorageTraits,
        key: &StoreKey,
        view: &mut ArrayBytesFixedDisjointView<'_>,
        pieces: Vec<Piece>,
        expect: Expect,
        fill_value: &[u8],
        slot: Option<&PreparedSlot>,
        wait: bool,
        max_gap: u64,
    ) -> Result<Read, CodecIoError> {
        let element_size = view.data_type_size();
        if fill_value.len() != element_size && pieces.iter().any(|piece| piece.stored.is_none()) {
            return Ok(Read::Other);
        }
        let region = view.contiguous_bytes_len() as u64;
        if region == 0 {
            return Ok(Read::Other);
        }
        let split = tile(pieces, region);
        let (buffers, bytes) = split
            .iter()
            .filter(|piece| piece.stored.is_some())
            .fold((0, 0), |(buffers, bytes), piece| {
                (buffers + 1, bytes + piece.len)
            });
        if buffers > 1 && bytes < buffers * MIN_BUFFER_LEN {
            return Ok(Read::Other);
        }
        // The pieces tile the regions of the target in order
        let tiling = || CodecError::Other("the selection does not match its target".into());
        // SAFETY: each region is filled with the fill value or through `ReadIntoBuffers`, and the
        // selection is read only if all of them are
        let mut regions = unsafe { view.regions_mut() }.into_iter();
        let mut rest: &mut [MaybeUninit<u8>] = &mut [];
        let mut reads = Vec::with_capacity(usize::try_from(buffers).unwrap_or_default());
        for piece in &split {
            if rest.is_empty() {
                rest = regions.next().ok_or_else(tiling)?;
            }
            let len = usize::try_from(piece.len).map_err(|_| tiling())?;
            if len > rest.len() {
                return Err(tiling().into());
            }
            let (buffer, tail) = std::mem::take(&mut rest).split_at_mut(len);
            rest = tail;
            match piece.stored {
                Some(stored) => reads.push((stored, buffer)),
                None => {
                    for element in buffer.chunks_exact_mut(element_size) {
                        for (byte, &fill) in element.iter_mut().zip(fill_value) {
                            byte.write(fill);
                        }
                    }
                }
            }
        }
        if !rest.is_empty() || regions.next().is_some() {
            return Err(tiling().into());
        }
        // Read the pieces in the order they are stored, those at most `max_gap` apart in one read
        reads.sort_by_key(|(stored, _)| *stored);
        let Some(&(start, _)) = reads.first() else {
            return Ok(Read::Done);
        };
        let (mut end, mut gaps, mut buffers) = (
            start,
            Vec::with_capacity(reads.len()),
            Vec::with_capacity(reads.len()),
        );
        for (stored, buffer) in reads {
            let Some(gap) = stored.checked_sub(end) else {
                // A selection of some elements more than once
                return Ok(Read::Other);
            };
            let Ok(gap) = usize::try_from(gap) else {
                return Ok(Read::Other);
            };
            gaps.push(gap);
            end = stored + buffer.len() as u64;
            buffers.push(buffer);
        }
        if usize::try_from(end - start).is_err() {
            return Ok(Read::Other);
        }
        let max_gap = usize::try_from(max_gap).unwrap_or(usize::MAX);
        let read = io(storage, key, start, &mut buffers, &gaps, max_gap, wait);
        let read = match (read, slot) {
            // The chunk may have changed, so that an index kept for it reads past its end
            (Err(_), Some(slot)) => {
                slot.clear();
                return Ok(Read::Other);
            }
            (read, _) => read?,
        };
        match read {
            Ok(meta) if expect.holds(meta.total_size, start..end) => {}
            Ok(_) => {
                // The chunk changed: an index kept for it no longer reads it
                if let Some(slot) = slot {
                    slot.clear();
                }
                return Ok(Read::Other);
            }
            Err(read) => return Ok(read),
        }
        Ok(Read::Done)
    }

    /// Read `key` from `offset` into all of `buffers`, skipping `gaps[i]` bytes before buffer
    /// `i` (reading those of at most `max_read_gap` bytes with the buffers around them), with
    /// waiting if `wait`: the metadata of the read, or why it did not fill them.
    #[allow(clippy::wildcard_enum_match_arm)]
    fn io(
        storage: &dyn SyncReadableStorageTraits,
        key: &StoreKey,
        offset: u64,
        buffers: &mut [&mut [MaybeUninit<u8>]],
        gaps: &[usize],
        max_read_gap: usize,
        wait: bool,
    ) -> Result<Result<PartialReadMeta, Read>, StorageError> {
        let mut buffers = ReadIntoBuffers::with_gaps(buffers, gaps).with_max_read_gap(max_read_gap);
        let options = PartialReadOptions::default();
        let read = if wait {
            match storage.read_into(key, offset, &mut buffers, &options) {
                Err(StorageError::Unsupported(_)) => return Ok(Err(Read::Copies)),
                read => read?,
            }
        } else {
            match storage.try_read_into(key, offset, &mut buffers, &options)? {
                TryRead::Ready(read) => read,
                TryRead::Unsupported => return Ok(Err(Read::Unsupported)),
                _ => return Ok(Err(Read::WouldBlock)),
            }
        };
        match read {
            Some(meta) if buffers.is_full() => Ok(Ok(meta)),
            Some(_) => Err(StorageError::Other(format!(
                "a read into buffers read {} of its {} bytes",
                buffers.consumed(),
                buffers.len()
            ))),
            None => Ok(Err(Read::Other)),
        }
    }
}

/// The two-step read of many chunks: each chunk started on a reader thread, its larger decode steps
/// on Rayon.
#[cfg(all(feature = "async", not(target_arch = "wasm32")))]
mod two_step {
    use std::cell::{Cell, RefCell};
    use std::collections::VecDeque;
    use std::future::Future;
    use std::panic::AssertUnwindSafe;
    use std::pin::Pin;
    use std::sync::atomic::{AtomicU8, Ordering};
    use std::sync::{Arc, Mutex, OnceLock, mpsc};
    use std::task::{Context, Poll, Wake, Waker};

    use zarrs_codec::plan::{DecodeRequest, PlanIndexer, TaskTarget};
    use zarrs_codec::{ArrayBytesTarget, ArrayCodecTraits};
    use zarrs_storage::storage_adapter::sync_to_async::{
        SyncToAsyncSpawnBlocking, SyncToAsyncStorageAdapter,
    };
    use zarrs_storage::{AsyncReadableStorageTraits, StorageError, SyncReadableStorageTraits};

    use super::super::coalesce::effective_read_coalescing;
    use super::super::io_pool::IoPool;
    use super::super::{
        OffloadScope, async_drive_offload, async_drive_prepare_then_offload, should_offload,
        spawn_on_rayon,
    };
    use super::{
        CachedReads, ChunkRead, ChunkReadError, ChunkReader, PlannedRead, Tried, decode_whole, lock,
    };
    use crate::array::Resources;
    use crate::array::codec::CodecIoError;
    use crate::array::codec::planned_partial_decoder::{
        fixed_decoded_elem_size, plan_ranged_whole_decode_static,
    };

    /// Read and decode the `num_chunks` chunks made by `read` in two steps, up to `readers` at a
    /// time, each started on a reader thread.
    ///
    /// Each chunk is read as many at a time as fit the fetched bytes limit (but for one): first
    /// without waiting, with `cached`, while the store serves such reads, then, if a read would
    /// wait, with waiting. Each decode step of at least [`Resources::compute_offload_threshold`]
    /// bytes runs single-threaded on Rayon as its bytes land; a smaller one (e.g. copying a small
    /// uncompressed inner chunk) runs where the read is. A chunk's read is a [`ChunkTask`], which
    /// no thread waits for: after a step on Rayon or a request, it carries on where that finished.
    pub(super) fn read<'a, E>(
        reader: &ChunkReader<'_>,
        cached: &CachedReads<'_>,
        num_chunks: usize,
        read: &(dyn Fn(usize) -> Result<ChunkRead<'a>, E> + Sync),
        readers: usize,
        resources: &Resources,
    ) -> Result<(), E>
    where
        E: From<ChunkReadError>,
    {
        // The requests in flight at once, of the reads that wait
        let permits = Arc::new(Permits::new(match resources.io_target() {
            0 => super::MAX_READERS,
            target => target,
        }));
        let storage: Arc<ReaderStorage> = Arc::new(SyncToAsyncStorageAdapter::new(
            Arc::clone(reader.storage),
            RequestPoolSpawnBlocking(Arc::clone(&permits)),
        ));
        let permits = &permits;
        // The bytes a chunk may fetch, with the wider of the gaps its reads may coalesce across
        let (general, blocking) = (
            chunk_fetched_bytes(reader, resources),
            chunk_fetched_bytes(
                reader,
                &Tried::WouldBlock.resources(resources, reader.read_hints),
            ),
        );
        let fetched_bytes = move |chunk: &ChunkRead<'_>| general(chunk).max(blocking(chunk));
        let limit = resources
            .fetched_bytes_limit()
            .map_or(u64::MAX, |limit| limit as u64);
        let storage = &storage;
        let (done, finished) = mpsc::channel();
        reader_pool().scope(|io| {
            let mut chunks = (0..num_chunks).map(read).peekable();
            let mut in_flight = InFlight {
                chunks: 0,
                finished: &finished,
            };
            let (mut bytes, mut failed, mut panicked) = (0u64, None, None);
            loop {
                while in_flight.chunks < readers && failed.is_none() && panicked.is_none() {
                    let Some(chunk) = chunks.next_if(|chunk| {
                        in_flight.chunks == 0
                            || chunk.as_ref().is_ok_and(|chunk| {
                                bytes.saturating_add(fetched_bytes(chunk)) <= limit
                            })
                    }) else {
                        break;
                    };
                    let chunk = match chunk {
                        Ok(chunk) => chunk,
                        Err(err) => {
                            failed = Some(err);
                            break;
                        }
                    };
                    let chunk_bytes = fetched_bytes(&chunk);
                    bytes = bytes.saturating_add(chunk_bytes);
                    let steps = Arc::new(OffloadScope::default());
                    let future: Pin<Box<dyn Future<Output = ChunkResult> + Send + '_>> =
                        Box::pin(read_chunk(
                            reader,
                            cached,
                            chunk,
                            storage,
                            permits,
                            resources,
                            Arc::clone(&steps),
                        ));
                    // SAFETY: the read borrows the state of this read and the chunk's target, and
                    // owns the chunk, whose target and indexer its decode steps on Rayon borrow.
                    // The read drops the chunk only once every step counted in `steps` (each it
                    // offloads) has finished, also if it panics; a task reports its read once its
                    // future is dropped; and this returns, or unwinds (`in_flight`), only once every
                    // task has reported. So nothing is used after what it borrows.
                    let future = unsafe {
                        std::mem::transmute::<
                            Pin<Box<dyn Future<Output = ChunkResult> + Send + '_>>,
                            ChunkFuture,
                        >(future)
                    };
                    let task = Arc::new(ChunkTask {
                        future: Mutex::new(Some(future)),
                        state: AtomicU8::new(IDLE),
                        steps,
                        done: done.clone(),
                        bytes: chunk_bytes,
                    });
                    io.spawn(move || task.wake());
                    in_flight.chunks += 1;
                }
                if in_flight.chunks == 0 {
                    if let Some(panic) = panicked {
                        std::panic::resume_unwind(panic);
                    }
                    return failed.map_or(Ok(()), Err);
                }
                let (chunk_bytes, result) = finished.recv().expect("a chunk task sends its result");
                in_flight.chunks -= 1;
                bytes = bytes.saturating_sub(chunk_bytes);
                match result {
                    Ok(Ok(())) => {}
                    Ok(Err(err)) => {
                        failed.get_or_insert(E::from(err));
                    }
                    Err(panic) => {
                        panicked.get_or_insert(panic);
                    }
                }
            }
        })
    }

    type ChunkResult = Result<(), ChunkReadError>;
    type ChunkFuture = Pin<Box<dyn Future<Output = ChunkResult> + Send + 'static>>;

    /// Read and decode `chunk`: first without waiting while the store serves such reads, its
    /// requests where the read is; then, if one would wait, with waiting, its requests on the
    /// request pool. Its larger decode steps run on Rayon, counted in `steps`. A chunk that changed
    /// between the requests of its read is read again whole.
    ///
    /// `chunk` is dropped only once every step has finished, also if the read panics, as its
    /// steps may borrow its target and indexer.
    async fn read_chunk(
        reader: &ChunkReader<'_>,
        cached: &CachedReads<'_>,
        mut chunk: ChunkRead<'_>,
        storage: &Arc<ReaderStorage>,
        permits: &Permits,
        resources: &Resources,
        steps: Arc<OffloadScope>,
    ) -> ChunkResult {
        let mut read = Box::pin(futures::FutureExt::catch_unwind(AssertUnwindSafe(
            read_chunk_steps(
                reader, cached, &mut chunk, storage, permits, resources, &steps,
            ),
        )));
        let result = read.as_mut().await;
        let dropped = std::panic::catch_unwind(AssertUnwindSafe(move || drop(read)));
        steps.finished().await;
        drop(chunk);
        dropped
            .and(result)
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    }

    /// [`read_chunk`], but for waiting for its last steps and dropping `chunk`.
    async fn read_chunk_steps(
        reader: &ChunkReader<'_>,
        cached: &CachedReads<'_>,
        chunk: &mut ChunkRead<'_>,
        storage: &Arc<ReaderStorage>,
        permits: &Permits,
        resources: &Resources,
        steps: &OffloadScope,
    ) -> ChunkResult {
        // A read straight into the target that waits is a request of its own, on this thread (the
        // reader that starts the chunk)
        let wait = || futures::executor::block_on(permits.acquire());
        if super::read_raw(reader, cached, chunk, resources, wait)? {
            return Ok(());
        }
        let tried = try_chunk(reader, cached, chunk, resources).await;
        // A step of a read that stopped waiting for it may still write the target
        steps.finished().await;
        let tried = tried.map_err(|err| ChunkReadError::new(&chunk.key, err))?;
        if tried == Tried::Served {
            return Ok(());
        }
        let resources = tried.resources(resources, reader.read_hints);
        on_reader().await;
        let result = run(reader, chunk, storage, &resources).await;
        // A step of a read that stopped waiting for it may still write the target
        steps.finished().await;
        match result {
            Err(CodecIoError::Storage(StorageError::PreconditionFailed(_))) => {
                on_reader().await;
                reader.reread(chunk, &resources)
            }
            result => result,
        }
        .map_err(|err| ChunkReadError::new(&chunk.key, err))
    }

    thread_local! {
        /// Set by a chunk read that asks the task polling it to carry it on on a reader.
        static TO_READER: Cell<bool> = const { Cell::new(false) };
    }

    /// Carry on on a reader thread: a read that waits offloads its decode steps only if it starts
    /// off Rayon, and a read again whole blocks on its requests, as a Rayon thread or a request
    /// thread a read carries on on should not. Carries on here if the reader pool runs it here.
    fn on_reader() -> impl Future<Output = ()> {
        let mut asked = false;
        std::future::poll_fn(move |_| {
            if asked || reader_pool().is_current() {
                return Poll::Ready(());
            }
            asked = true;
            TO_READER.set(true);
            Poll::Pending
        })
    }

    /// Read and decode `chunk` if the store serves all of its reads without waiting, its requests
    /// where the read is and its larger decode steps on Rayon.
    async fn try_chunk(
        reader: &ChunkReader<'_>,
        cached: &CachedReads<'_>,
        chunk: &mut ChunkRead<'_>,
        resources: &Resources,
    ) -> Result<Tried, CodecIoError> {
        let Some(try_reads) = cached.try_reads() else {
            return Ok(Tried::Unsupported);
        };
        let try_storage: Arc<dyn SyncReadableStorageTraits> = try_reads.clone();
        let try_reader = ChunkReader {
            storage: &try_storage,
            ..*reader
        };
        let storage = Arc::new(SyncToAsyncStorageAdapter::new(
            Arc::clone(&try_storage),
            InlineSpawnBlocking,
        ));
        let prepared = chunk.prepared.filter(|slot| !slot.is_filled());
        let resources = CachedReads::resources(resources);
        let result = run(&try_reader, chunk, &storage, &resources).await;
        cached.finish(&try_reads, prepared, result)
    }

    /// The chunks of a two-step read in flight: while unwinding, waits for them to finish.
    struct InFlight<'f> {
        chunks: usize,
        finished: &'f mpsc::Receiver<(u64, std::thread::Result<ChunkResult>)>,
    }

    impl Drop for InFlight<'_> {
        fn drop(&mut self) {
            while self.chunks > 0 && self.finished.recv().is_ok() {
                self.chunks -= 1;
            }
        }
    }

    /// A chunk's read in flight, polled first by the reader that starts it, then by whichever
    /// thread wakes it: a Rayon thread that finished a decode step it waits for, a request thread
    /// that finished a request, or a thread that gave back a request permit it waits for. So no
    /// thread waits for its decode steps or requests (but for a read straight into the target, and
    /// a read again whole, which block on their requests), and the rest of the read carries on
    /// where the step it waited for finished, as a read pool hands a chunk to a decode pool.
    struct ChunkTask {
        /// The read, until it finishes.
        future: Mutex<Option<ChunkFuture>>,
        /// [`IDLE`], [`POLLED`], [`WOKEN`] while polled, [`MOVING`] to a reader, or
        /// [`FINISHED`].
        state: AtomicU8,
        /// The decode steps the read offloaded to Rayon.
        steps: Arc<OffloadScope>,
        /// Where the read sends its result, with `bytes`, its bytes in flight.
        done: mpsc::Sender<(u64, std::thread::Result<ChunkResult>)>,
        bytes: u64,
    }

    const IDLE: u8 = 0;
    const POLLED: u8 = 1;
    const WOKEN: u8 = 2;
    const FINISHED: u8 = 3;
    const MOVING: u8 = 4;

    thread_local! {
        /// The chunk tasks woken on this thread while it polls one, polled in turn after it, so
        /// that a task is not polled within the poll of another.
        static WOKEN_TASKS: RefCell<Option<VecDeque<Arc<ChunkTask>>>> = const { RefCell::new(None) };
    }

    /// This thread polls the chunk tasks woken on it in turn ([`WOKEN_TASKS`]) until dropped.
    struct PollingTasks;

    impl Drop for PollingTasks {
        fn drop(&mut self) {
            // Should a poll unwind, the tasks woken meanwhile are polled on readers
            for task in WOKEN_TASKS.take().into_iter().flatten() {
                reader_pool().spawn(move || ChunkTask::run(task));
            }
        }
    }

    /// A wake polls the task on the waking thread (after the task it polls, if any, or again by
    /// the thread polling it), within the waker's `wake`: a future of the read must not wake it
    /// while holding a lock that polling the read takes (as the channels of requests and decode
    /// steps, [`Permits`] and [`OffloadScope`] do not).
    impl Wake for ChunkTask {
        fn wake(self: Arc<Self>) {
            let mut state = self.state.load(Ordering::Acquire);
            loop {
                let next = match state {
                    IDLE => POLLED,
                    POLLED => WOKEN,
                    // Finished, or to be polled by a reader anyway
                    _ => return,
                };
                match self.state.compare_exchange_weak(
                    state,
                    next,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) if next == POLLED => break,
                    Ok(_) => return,
                    Err(actual) => state = actual,
                }
            }
            // A Rayon thread polling a task may decode on: a task woken meanwhile (e.g. given a
            // request permit) is polled by a reader rather than after it
            let polling = WOKEN_TASKS.with_borrow(Option::is_some);
            if polling && rayon::current_thread_index().is_some() {
                reader_pool().spawn(move || Self::run(self));
            } else {
                Self::run(self);
            }
        }
    }

    impl ChunkTask {
        /// Poll `task`, which the caller has set [`POLLED`]: after the task this thread polls, if
        /// any, else now, then the tasks woken meanwhile on this thread.
        fn run(task: Arc<Self>) {
            let task = WOKEN_TASKS.with_borrow_mut(|tasks| {
                if let Some(tasks) = tasks.as_mut() {
                    tasks.push_back(task);
                    None
                } else {
                    *tasks = Some(VecDeque::new());
                    Some(task)
                }
            });
            let Some(task) = task else {
                return;
            };
            let _polling = PollingTasks;
            let mut task = Some(task);
            while let Some(polled) = task {
                polled.poll();
                task = WOKEN_TASKS
                    .with_borrow_mut(|tasks| tasks.as_mut().and_then(VecDeque::pop_front));
            }
        }

        /// Poll the read until it waits or finishes; the caller has set the state to [`POLLED`].
        fn poll(self: &Arc<Self>) {
            let waker = Waker::from(Arc::clone(self));
            let mut cx = Context::from_waker(&waker);
            let mut future = lock(&self.future);
            loop {
                let Some(read) = future.as_mut() else {
                    return;
                };
                let polled = std::panic::catch_unwind(AssertUnwindSafe(|| {
                    self.steps.enter(|| read.as_mut().poll(&mut cx))
                }));
                let to_reader = TO_READER.take();
                let result = match polled {
                    Ok(Poll::Pending) if to_reader => {
                        // Nothing else wakes the read now: a reader polls it next
                        drop(future);
                        self.state.store(MOVING, Ordering::Release);
                        let task = Arc::clone(self);
                        reader_pool().spawn(move || {
                            task.state.store(POLLED, Ordering::Release);
                            Self::run(task);
                        });
                        return;
                    }
                    Ok(Poll::Pending) => {
                        // Idle, unless woken while polled
                        if self
                            .state
                            .compare_exchange(POLLED, IDLE, Ordering::AcqRel, Ordering::Acquire)
                            .is_ok()
                        {
                            return;
                        }
                        self.state.store(POLLED, Ordering::Release);
                        continue;
                    }
                    Ok(Poll::Ready(result)) => Ok(result),
                    Err(panic) => Err(panic),
                };
                self.state.store(FINISHED, Ordering::Release);
                let dropped = std::panic::catch_unwind(AssertUnwindSafe(|| *future = None));
                drop(future);
                // The read has waited for its decode steps, so nothing it borrows is used after
                // its result is sent ([`read_chunk`])
                let _ = self.done.send((self.bytes, dropped.and(result)));
                return;
            }
        }
    }

    /// The bytes a chunk read may fetch, for the fetched bytes limit: its selected elements and a
    /// coalescing gap after each of its boxes, within the whole chunk. An upper bound: with a wide
    /// gap, a strided chunk counts as about all of it, so fewer such chunks are in flight at once.
    fn chunk_fetched_bytes(
        reader: &ChunkReader<'_>,
        resources: &Resources,
    ) -> impl Fn(&ChunkRead<'_>) -> u64 + use<> {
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

    /// Read `read` with its requests spawned by `S` and its decode steps of at least
    /// [`Resources::compute_offload_threshold`] bytes offloaded to Rayon.
    ///
    /// Polled within the [`OffloadScope`] of its chunk task, which counts every decode offloaded
    /// here; the task waits for them before `read` is used again.
    async fn run<S: SyncToAsyncSpawnBlocking + 'static>(
        reader: &ChunkReader<'_>,
        read: &mut ChunkRead<'_>,
        storage: &Arc<SyncToAsyncStorageAdapter<dyn SyncReadableStorageTraits, S>>,
        resources: &Resources,
    ) -> Result<(), CodecIoError> {
        let (key, shape, prepared) = (read.key.clone(), read.shape.clone(), read.prepared);
        // SAFETY: this is polled within the offload scope of its chunk task, which counts every
        // decode offloaded below (the offload driver offloads only from the thread that polls
        // it), and the task waits for each before `read` is used again or given back.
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
            let bytes = storage.get(&key).await?;
            // As the driver estimates a step: the larger of its decoded and its read bytes
            let decoded = fixed_decoded_elem_size(reader.codecs.data_type()).map_or(0, |size| {
                shape
                    .iter()
                    .map(|extent| extent.get())
                    .fold(size, u64::saturating_mul)
            });
            let work = bytes
                .as_ref()
                .map_or(0, |bytes| bytes.len() as u64)
                .max(decoded);
            if !should_offload(work, resources) {
                return decode_whole(
                    reader.codecs,
                    bytes,
                    &shape,
                    &mut target,
                    options,
                    resources,
                );
            }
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
        let handle = (Arc::clone(storage), key);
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

    /// The reader threads of every two-step read, which start its chunks' reads and make its
    /// requests that block (of a read straight into the target, or of a read again whole).
    fn reader_pool() -> &'static IoPool {
        static POOL: OnceLock<IoPool> = OnceLock::new();
        POOL.get_or_init(|| IoPool::new(super::MAX_READERS))
    }

    /// Runs a storage request that does not wait on the thread that asks for it: the reader that
    /// started the chunk's read, or a Rayon thread the read carries on on after a decode step.
    struct InlineSpawnBlocking;

    impl SyncToAsyncSpawnBlocking for InlineSpawnBlocking {
        fn spawn_blocking<F, R>(&self, f: F) -> impl std::future::Future<Output = R> + Send
        where
            F: FnOnce() -> R + Send + 'static,
            R: Send + 'static,
        {
            std::future::ready(f())
        }
    }

    /// A sync store whose requests run on the request pool, so the requests of a chunk's step
    /// run at once.
    type ReaderStorage =
        SyncToAsyncStorageAdapter<dyn SyncReadableStorageTraits, RequestPoolSpawnBlocking>;

    /// The threads of the requests that wait of every two-step read, where a read carries on
    /// after a request (running its decode steps smaller than the offload threshold). A request
    /// waits for nothing but its store, and nothing waits on this pool but its requests.
    fn request_pool() -> &'static IoPool {
        static POOL: OnceLock<IoPool> = OnceLock::new();
        POOL.get_or_init(|| IoPool::new(super::MAX_READERS))
    }

    /// Runs a blocking storage request on the request pool, as many of a read at once as it has
    /// permits.
    struct RequestPoolSpawnBlocking(Arc<Permits>);

    impl SyncToAsyncSpawnBlocking for RequestPoolSpawnBlocking {
        fn spawn_blocking<F, R>(&self, f: F) -> impl std::future::Future<Output = R> + Send
        where
            F: FnOnce() -> R + Send + 'static,
            R: Send + 'static,
        {
            let permits = Arc::clone(&self.0);
            async move {
                let _permit = permits.acquire().await;
                let (sender, receiver) = futures::channel::oneshot::channel();
                request_pool().spawn(move || {
                    // A request of a read that has stopped waiting for it is not made
                    if !sender.is_canceled() {
                        let _ = sender.send(std::panic::catch_unwind(AssertUnwindSafe(f)));
                    }
                });
                match receiver.await {
                    Ok(Ok(value)) => value,
                    Ok(Err(panic)) => std::panic::resume_unwind(panic),
                    Err(futures::channel::oneshot::Canceled) => {
                        unreachable!("a request job sends its result while it is awaited")
                    }
                }
            }
        }
    }

    /// The permits of the requests of a read in flight at once, each given back to the read that
    /// has waited longest for one, if any.
    struct Permits {
        state: Mutex<PermitState>,
    }

    struct PermitState {
        /// The permits not taken or given to a waiting read.
        free: usize,
        /// The reads waiting for a permit, longest first, by the number of their wait.
        waiting: VecDeque<(u64, Waker)>,
        /// The number of the next wait.
        next: u64,
    }

    /// A permit of [`Permits`], given back when dropped.
    struct Permit<'p>(&'p Permits);

    /// A wait for a permit of [`Permits`].
    struct Acquire<'p> {
        permits: &'p Permits,
        /// The number of the wait while it waits.
        waiting: Option<u64>,
    }

    impl Permits {
        fn new(permits: usize) -> Self {
            Self {
                state: Mutex::new(PermitState {
                    free: permits.max(1),
                    waiting: VecDeque::new(),
                    next: 0,
                }),
            }
        }

        /// Wait for a permit.
        fn acquire(&self) -> Acquire<'_> {
            Acquire {
                permits: self,
                waiting: None,
            }
        }

        /// Give a permit to the read that has waited longest for one, or keep it free.
        fn give_back(&self) {
            let waker = {
                let mut state = lock(&self.state);
                let waiting = state.waiting.pop_front();
                if waiting.is_none() {
                    state.free += 1;
                }
                waiting
            };
            if let Some((_, waker)) = waker {
                waker.wake();
            }
        }
    }

    impl<'p> Future for Acquire<'p> {
        type Output = Permit<'p>;

        fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Permit<'p>> {
            let mut state = lock(&self.permits.state);
            let Some(number) = self.waiting else {
                if state.free > 0 {
                    state.free -= 1;
                    return Poll::Ready(Permit(self.permits));
                }
                let number = state.next;
                state.next += 1;
                state.waiting.push_back((number, cx.waker().clone()));
                drop(state);
                self.waiting = Some(number);
                return Poll::Pending;
            };
            if let Some((_, waker)) = state.waiting.iter_mut().find(|(n, _)| *n == number) {
                waker.clone_from(cx.waker());
                return Poll::Pending;
            }
            // Given a permit
            drop(state);
            self.waiting = None;
            Poll::Ready(Permit(self.permits))
        }
    }

    impl Drop for Acquire<'_> {
        fn drop(&mut self) {
            let Some(number) = self.waiting else {
                return;
            };
            let mut state = lock(&self.permits.state);
            if let Some(index) = state.waiting.iter().position(|(n, _)| *n == number) {
                state.waiting.remove(index);
            } else {
                // Given a permit it did not take
                drop(state);
                self.permits.give_back();
            }
        }
    }

    impl Drop for Permit<'_> {
        fn drop(&mut self) {
            self.0.give_back();
        }
    }

    #[cfg(test)]
    mod tests {
        use std::sync::atomic::AtomicBool;
        use std::sync::atomic::Ordering::SeqCst;

        use super::*;

        fn task(
            future: ChunkFuture,
            done: &mpsc::Sender<(u64, std::thread::Result<ChunkResult>)>,
        ) -> Arc<ChunkTask> {
            Arc::new(ChunkTask {
                future: Mutex::new(Some(future)),
                state: AtomicU8::new(IDLE),
                steps: Arc::new(OffloadScope::default()),
                done: done.clone(),
                bytes: 0,
            })
        }

        /// A read that asks to carry on on a reader does, from a Rayon thread.
        #[test]
        fn a_chunk_task_carries_on_on_a_reader() {
            let (done, finished) = mpsc::channel();
            let on_a_reader = Arc::new(AtomicBool::new(false));
            let flag = Arc::clone(&on_a_reader);
            let read = task(
                Box::pin(async move {
                    assert!(rayon::current_thread_index().is_some());
                    on_reader().await;
                    flag.store(reader_pool().is_current(), SeqCst);
                    Ok(())
                }),
                &done,
            );
            rayon::spawn(move || read.wake());
            let (_, result) = finished.recv().unwrap();
            assert!(result.is_ok_and(|result| result.is_ok()));
            assert!(on_a_reader.load(SeqCst));
        }

        /// A task woken while this thread polls another is polled after it, on this thread.
        #[test]
        fn a_chunk_task_woken_in_a_poll_is_polled_after_it() {
            let (done, finished) = mpsc::channel();
            let (first_done, thread) = (
                Arc::new(AtomicBool::new(false)),
                std::thread::current().id(),
            );
            let after = Arc::clone(&first_done);
            let second = task(
                Box::pin(async move {
                    assert!(after.load(SeqCst));
                    assert_eq!(std::thread::current().id(), thread);
                    Ok(())
                }),
                &done,
            );
            let woken = Waker::from(Arc::clone(&second));
            let first = task(
                Box::pin(async move {
                    woken.wake();
                    first_done.store(true, SeqCst);
                    Ok(())
                }),
                &done,
            );
            first.wake();
            for _ in 0..2 {
                let (_, result) = finished.recv().unwrap();
                assert!(result.is_ok_and(|result| result.is_ok()));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "async")]
    use std::num::NonZeroU64;
    #[cfg(feature = "async")]
    use std::sync::atomic::AtomicUsize;
    #[cfg(feature = "async")]
    use std::time::Duration;

    #[cfg(feature = "async")]
    use zarrs_storage::ReadIntoBuffers;

    use unsafe_cell_slice::UnsafeCellSlice;
    use zarrs_storage::store::MemoryStore;

    use super::*;
    use crate::array::{ArrayBuilder, ArrayBytesFixedDisjointView, ArraySubset, data_type};

    /// Read box lists and whole chunks of a sharded and an unsharded array, with at least twice as
    /// many decode threads as chunks and fewer (with the `async` feature, a two-step read of a
    /// store that serves every read without waiting).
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

    /// A store whose every request takes `delay`, recording the most requests in
    /// flight at once and the requests made from a Rayon worker.
    ///
    /// It serves a read that does not wait of the keys of `serves`, if set, from a Rayon worker,
    /// and answers that it never serves one otherwise.
    #[cfg(feature = "async")]
    struct SlowStore {
        inner: Arc<MemoryStore>,
        delay: Duration,
        active: std::sync::atomic::AtomicUsize,
        peak: std::sync::atomic::AtomicUsize,
        on_rayon: std::sync::atomic::AtomicUsize,
        coalescing: Mutex<Option<zarrs_storage::ReadCoalescing>>,
        blocking_coalescing: Mutex<Option<zarrs_storage::ReadCoalescing>>,
        /// The byte ranges of each read that waits and each read served without waiting.
        ranges: Mutex<(Vec<usize>, Vec<usize>)>,
        fails: Mutex<Option<StoreKey>>,
        serves: Mutex<Option<Vec<StoreKey>>>,
        /// The reads that do not wait asked for, those asked for from a Rayon worker, and those
        /// served from a Rayon worker.
        tries: std::sync::atomic::AtomicUsize,
        tried_on_rayon: std::sync::atomic::AtomicUsize,
        served_on_rayon: std::sync::atomic::AtomicUsize,
        /// Whether reads that do not wait of `serves` are served only for suffix byte ranges
        /// (e.g. a shard index at its end).
        serves_suffixes: std::sync::atomic::AtomicBool,
        /// The keys of the reads that wait.
        waited: Mutex<Vec<StoreKey>>,
    }

    #[cfg(feature = "async")]
    impl SlowStore {
        fn new(inner: Arc<MemoryStore>, delay: Duration) -> Self {
            Self {
                inner,
                delay,
                active: 0.into(),
                peak: 0.into(),
                on_rayon: 0.into(),
                coalescing: Mutex::new(None),
                blocking_coalescing: Mutex::new(None),
                ranges: Mutex::default(),
                fails: Mutex::new(None),
                serves: Mutex::new(None),
                tries: 0.into(),
                tried_on_rayon: 0.into(),
                served_on_rayon: 0.into(),
                serves_suffixes: false.into(),
                waited: Mutex::new(Vec::new()),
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
            std::thread::sleep(self.delay);
            self.active.fetch_sub(1, SeqCst);
            self.waited.lock().unwrap().push(key.clone());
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
            if rayon::current_thread_index().is_some() {
                self.tried_on_rayon.fetch_add(1, SeqCst);
            }
            let Some(serves) = self.serves.lock().unwrap().clone() else {
                return Ok(TryRead::Unsupported);
            };
            let byte_ranges: Vec<_> = byte_ranges.collect();
            let suffixes = byte_ranges
                .iter()
                .all(|range| matches!(range, zarrs_storage::byte_range::ByteRange::Suffix(_)));
            if !serves.contains(key) || (self.serves_suffixes.load(SeqCst) && !suffixes) {
                return Ok(TryRead::WouldBlock);
            }
            if self.fails.lock().unwrap().as_ref() == Some(key) {
                return Err(zarrs_storage::StorageError::Other("failed".to_string()));
            }
            if rayon::current_thread_index().is_some() {
                self.served_on_rayon.fetch_add(1, SeqCst);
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

    /// With more shards than decoders, every shard is read on its own reader, so more reads are in
    /// flight at once than there are decoders.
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
            .with_io_target(32);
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
        // Each of the 4 shards is read on its own reader, more at once than the 2 decoders
        let peak = slow.peak.load(std::sync::atomic::Ordering::SeqCst);
        assert!(peak > 2, "only {peak} reads were in flight at once");
        Ok(())
    }

    /// The requests of a step of a chunk's read run at once, though the chunk has one reader.
    #[cfg(feature = "async")]
    #[test]
    fn retrieve_chunks_into_overlaps_the_requests_of_a_chunk()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::sync::atomic::Ordering::SeqCst;
        let store = Arc::new(MemoryStore::default());
        let mut builder = ArrayBuilder::new(vec![64, 8], vec![32, 8], data_type::uint16(), 0u16);
        builder.subchunk_shape(vec![4, 8]);
        let array = builder.build(store.clone(), "/array")?;
        let data: Vec<u16> = (0..512).collect();
        array.store_array_subset(&[0..64, 0..8], &data, &Resources::default())?;
        let slow = Arc::new(SlowStore::new(store, Duration::from_millis(20)));
        // No coalescing, so each subchunk is a request of its own
        *slow.coalescing.lock().unwrap() = Some(zarrs_storage::ReadCoalescing::new(0, 0));
        let storage: Arc<dyn SyncReadableStorageTraits> = slow.clone();
        // One row of each of the 8 subchunks of each of the 2 shards
        let boxes: Vec<ArraySubset> = (0..8)
            .map(|i| ArraySubset::new_with_ranges(&[i * 4 + 1..i * 4 + 2, 0..8]))
            .collect();
        let mut output = vec![0u8; 2 * 8 * 8 * 2];
        let cells = UnsafeCellSlice::new(&mut output);
        let mut reads = Vec::new();
        for shard in 0..2u64 {
            // SAFETY: the output segments of the shards are disjoint
            let view = unsafe {
                ArrayBytesFixedDisjointView::new(
                    cells,
                    2,
                    &[128],
                    ArraySubset::new_with_ranges(&[shard * 64..(shard + 1) * 64]),
                )?
            };
            reads.push(ChunkRead {
                key: array.chunk_key(&[shard, 0])?,
                shape: array.chunk_shape(&[shard, 0])?,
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
                .with_compute_target(1)
                .with_io_target(8),
        )?;
        let output: Vec<u16> = output
            .chunks_exact(2)
            .map(|b| u16::from_ne_bytes([b[0], b[1]]))
            .collect();
        let expected: Vec<u16> = (0..2u16)
            .flat_map(|shard| {
                (0..8u16).flat_map(move |i| (0..8).map(move |c| (shard * 32 + i * 4 + 1) * 8 + c))
            })
            .collect();
        assert_eq!(output, expected);
        let peak = slow.peak.load(SeqCst);
        // More than one request of each of the 2 shards, and no more than `io_target`
        assert!(peak > 2, "only {peak} requests were in flight at once");
        assert!(peak <= 8, "{peak} requests were in flight at once");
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

    /// A read whose store panics on a reader or a decoder panics too, after its other chunks are
    /// done.
    #[cfg(feature = "async")]
    #[test]
    fn retrieve_chunks_into_passes_on_a_panic() -> Result<(), Box<dyn std::error::Error>> {
        /// Panics on any read, or only on reads that wait if `.0` is `false`.
        struct PanickingStore(bool);
        impl SyncReadableStorageTraits for PanickingStore {
            fn try_get_partial_many<'a>(
                &'a self,
                _key: &StoreKey,
                _byte_ranges: zarrs_storage::byte_range::ByteRangeIterator<'a>,
                _options: &PartialReadOptions<'_>,
            ) -> Result<
                TryRead<Option<(SyncBytesIterator<'a>, PartialReadMeta)>>,
                zarrs_storage::StorageError,
            > {
                assert!(!self.0, "the store failed");
                Ok(TryRead::WouldBlock)
            }
            fn get_partial_many<'a>(
                &'a self,
                _key: &StoreKey,
                _byte_ranges: zarrs_storage::byte_range::ByteRangeIterator<'a>,
            ) -> Result<zarrs_storage::SyncMaybeBytesIterator<'a>, zarrs_storage::StorageError>
            {
                panic!("the store failed")
            }
            fn size_key(
                &self,
                _key: &StoreKey,
            ) -> Result<Option<u64>, zarrs_storage::StorageError> {
                panic!("the store failed")
            }
            fn supports_get_partial(&self) -> bool {
                true
            }
        }
        let array = ArrayBuilder::new(vec![32, 8], vec![4, 8], data_type::uint16(), 0u16)
            .build(Arc::new(MemoryStore::default()), "/array")?;
        for on_try in [false, true] {
            let storage: Arc<dyn SyncReadableStorageTraits> = Arc::new(PanickingStore(on_try));
            let resources = Resources::default()
                .with_compute_target(1)
                .with_io_target(8);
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
            let codecs = array.codecs_bound();
            let read = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                retrieve_chunks_into(
                    &codecs,
                    &storage,
                    reads,
                    &CodecOptions::default(),
                    &resources,
                )
            }));
            assert!(read.is_err());
        }
        Ok(())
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

    /// Single rows of chunks whose reads share one request permit, with every decode step on
    /// Rayon, are read right: a permit given back goes to a read waiting for one, and each read
    /// carries on where the request or the decode step it waited for finished. With shard
    /// indexes served without waiting but not their data, a read without waiting carries on on
    /// Rayon after decoding the index, tries the data there, and so reads it with waiting.
    #[cfg(feature = "async")]
    #[test]
    fn retrieve_chunks_into_carries_reads_across_threads() -> Result<(), Box<dyn std::error::Error>>
    {
        use std::sync::atomic::Ordering::SeqCst;
        let row = [ArraySubset::new_with_ranges(&[1..2, 0..8])];
        for (sharded, _) in itertools::iproduct!([false, true], 0..4) {
            let (store, array) = eight_chunks(sharded)?;
            let slow = Arc::new(SlowStore::new(store, Duration::from_micros(100)));
            let keys: Vec<StoreKey> = (0..8)
                .map(|chunk| array.chunk_key(&[chunk, 0]))
                .collect::<Result<_, _>>()?;
            *slow.serves.lock().unwrap() = Some(keys);
            slow.serves_suffixes.store(true, SeqCst);
            let storage: Arc<dyn SyncReadableStorageTraits> = slow.clone();
            let resources = Resources::default()
                .with_compute_target(4)
                .with_io_target(1)
                .with_compute_offload_threshold(Some(0));
            let mut output = vec![0u8; 8 * 8 * 2];
            let cells = UnsafeCellSlice::new(&mut output);
            let mut reads = Vec::new();
            for chunk in 0..8u64 {
                // SAFETY: the output segments of the chunks are disjoint
                let view = unsafe {
                    ArrayBytesFixedDisjointView::new(
                        cells,
                        2,
                        &[64],
                        ArraySubset::new_with_ranges(&[chunk * 8..(chunk + 1) * 8]),
                    )?
                };
                reads.push(ChunkRead {
                    key: array.chunk_key(&[chunk, 0])?,
                    shape: array.chunk_shape(&[chunk, 0])?,
                    indexer: PlanIndexer::Borrowed(&row),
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
            let output: Vec<u16> = output
                .chunks_exact(2)
                .map(|b| u16::from_ne_bytes([b[0], b[1]]))
                .collect();
            let expected: Vec<u16> = (0..8u16)
                .flat_map(|chunk| (chunk * 32 + 8..chunk * 32 + 16).collect::<Vec<_>>())
                .collect();
            assert_eq!(output, expected);
            assert_eq!(slow.peak.load(SeqCst), 1);
            assert!(slow.waited.lock().unwrap().len() >= 8);
            assert_eq!(slow.tried_on_rayon.load(SeqCst) > 0, sharded);
        }
        Ok(())
    }

    /// Only a chunk whose reads would wait is read with reads that wait. With more than half as
    /// many chunks as decoders (so each would have a single decoder), every chunk is started on a
    /// reader, which first tries without waiting, with its decode steps on Rayon or where the read
    /// is by the offload threshold; else on the decoders, at least two for each chunk.
    #[cfg(feature = "async")]
    #[test]
    fn retrieve_chunks_into_reads_without_waiting_first() -> Result<(), Box<dyn std::error::Error>>
    {
        use std::sync::atomic::Ordering::SeqCst;
        for (sharded, decoders, threshold) in itertools::iproduct!(
            [false, true],
            [2, 8, 15, 16],
            [Some(0), Some(64 * 1024), None]
        ) {
            let (store, array) = eight_chunks(sharded)?;
            let slow = Arc::new(SlowStore::new(store, Duration::from_millis(1)));
            let served: Vec<StoreKey> = (0..8)
                .step_by(2)
                .map(|chunk| array.chunk_key(&[chunk, 0]))
                .collect::<Result<_, _>>()?;
            *slow.serves.lock().unwrap() = Some(served.clone());
            let storage: Arc<dyn SyncReadableStorageTraits> = slow.clone();
            let resources = Resources::default()
                .with_compute_target(decoders)
                .with_io_target(8)
                .with_compute_offload_threshold(threshold);
            read_eight_chunks(&array, &storage, &resources)?;
            let waited = slow.waited.lock().unwrap().clone();
            assert!(!waited.is_empty());
            assert!(waited.iter().all(|key| !served.contains(key)), "{waited:?}");
            assert_eq!(slow.on_rayon.load(SeqCst) == 0, decoders < 16);
            // (These reads fetch whole chunks, so no read carries on on Rayon and reads more)
            assert_eq!(slow.served_on_rayon.load(SeqCst) == 0, decoders < 16);
            assert!(slow.tries.load(SeqCst) >= served.len());
        }
        Ok(())
    }

    /// A store that never serves a read that does not wait is asked no more than once per chunk
    /// read at once (2 readers here, for 8 chunks), and a chunk that fails in a read that does not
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

    /// A store that counts its reads into buffers.
    #[cfg(feature = "async")]
    struct CountingReadsInto(Arc<zarrs_filesystem::FilesystemStore>, AtomicUsize);

    #[cfg(feature = "async")]
    impl SyncReadableStorageTraits for CountingReadsInto {
        fn get_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: ByteRangeIterator<'a>,
        ) -> Result<SyncMaybeBytesIterator<'a>, StorageError> {
            self.0.get_partial_many(key, byte_ranges)
        }
        fn get_partial_many_with_meta<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: ByteRangeIterator<'a>,
            options: &PartialReadOptions<'_>,
        ) -> Result<Option<(SyncBytesIterator<'a>, PartialReadMeta)>, StorageError> {
            self.0.get_partial_many_with_meta(key, byte_ranges, options)
        }
        fn try_get_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: ByteRangeIterator<'a>,
            options: &PartialReadOptions<'_>,
        ) -> Result<TryRead<Option<(SyncBytesIterator<'a>, PartialReadMeta)>>, StorageError>
        {
            self.0.try_get_partial_many(key, byte_ranges, options)
        }
        fn read_into(
            &self,
            key: &StoreKey,
            offset: u64,
            buffers: &mut ReadIntoBuffers<'_, '_>,
            options: &PartialReadOptions<'_>,
        ) -> Result<Option<PartialReadMeta>, StorageError> {
            self.1.fetch_add(1, Ordering::Relaxed);
            self.0.read_into(key, offset, buffers, options)
        }
        fn try_read_into(
            &self,
            key: &StoreKey,
            offset: u64,
            buffers: &mut ReadIntoBuffers<'_, '_>,
            options: &PartialReadOptions<'_>,
        ) -> Result<TryRead<Option<PartialReadMeta>>, StorageError> {
            self.1.fetch_add(1, Ordering::Relaxed);
            self.0.try_read_into(key, offset, buffers, options)
        }
        fn reads_into(&self) -> bool {
            self.0.reads_into()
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

    /// The value of the array [`write_raw_array`] writes at `row`, `col`: rows 8..16 are not
    /// written (missing chunks) and rows 16..18 hold the fill value 7 (missing subchunks of a shard).
    #[cfg(feature = "async")]
    fn raw_value(row: u64, col: u64) -> u16 {
        if (8..18).contains(&row) {
            7
        } else {
            u16::try_from(100 + row * 512 + col).unwrap()
        }
    }

    /// Write an array of 32 by 512 `uint16` in chunks of 8 by 256 to `store`: shards of subchunks
    /// of 2 by `subchunk_cols` with their index at `index_location` if given, its bytes swapped if
    /// `swap`.
    #[cfg(feature = "async")]
    fn write_raw_array(
        store: &Arc<zarrs_filesystem::FilesystemStore>,
        index_location: Option<
            crate::array::codec::array_to_bytes::sharding::ShardingIndexLocation,
        >,
        subchunk_cols: u64,
        swap: bool,
    ) -> Result<crate::array::Array<zarrs_filesystem::FilesystemStore>, Box<dyn std::error::Error>>
    {
        use crate::array::UnboundArrayToBytesCodecTraits;
        use crate::array::codec::BytesCodec;
        use crate::array::codec::array_to_bytes::bytes::Endianness;
        use crate::array::codec::array_to_bytes::sharding::ShardingCodecBuilder;

        let swapped = if cfg!(target_endian = "little") {
            Endianness::Big
        } else {
            Endianness::Little
        };
        let bytes: Arc<dyn UnboundArrayToBytesCodecTraits> =
            Arc::new(BytesCodec::new(Some(if swap {
                swapped
            } else {
                Endianness::native()
            })));
        let mut builder = ArrayBuilder::new(vec![32, 512], vec![8, 256], data_type::uint16(), 7u16);
        if let Some(index_location) = index_location {
            let subchunk_shape = [2, subchunk_cols]
                .map(|n| NonZeroU64::new(n).unwrap())
                .to_vec();
            builder.array_to_bytes_codec(Arc::new(
                ShardingCodecBuilder::new(subchunk_shape, &data_type::uint16())
                    .index_location(index_location)
                    .array_to_bytes_codec(bytes)
                    .build(),
            ));
        } else {
            builder.array_to_bytes_codec(bytes);
        }
        let array = builder.build(store.clone(), "/array")?;
        array.store_metadata()?;
        for rows in [0..8, 16..32] {
            let data: Vec<u16> = rows
                .clone()
                .flat_map(|row| (0..512).map(move |col| raw_value(row, col)))
                .collect();
            array.store_array_subset(&[rows, 0..512], &data, &Resources::default())?;
        }
        Ok(array)
    }

    /// A layout of [`write_raw_array`]: where the index of a shard is, if sharded, and the columns
    /// of a subchunk.
    #[cfg(feature = "async")]
    type RawLayout = (
        Option<crate::array::codec::array_to_bytes::sharding::ShardingIndexLocation>,
        u64,
    );

    /// The layouts of [`write_raw_array`]: unsharded, and shards with their index at either end, of
    /// subchunks as wide as the chunks or half as wide.
    #[cfg(feature = "async")]
    fn raw_layouts() -> [RawLayout; 5] {
        use crate::array::codec::array_to_bytes::sharding::ShardingIndexLocation;
        [
            (None, 256),
            (Some(ShardingIndexLocation::End), 256),
            (Some(ShardingIndexLocation::Start), 256),
            (Some(ShardingIndexLocation::End), 128),
            (Some(ShardingIndexLocation::Start), 128),
        ]
    }

    /// Whole chunks and subsets of chunks whose stored bytes are their elements, alone or as the
    /// subchunks of a shard, are read straight into strided targets, filling missing chunks and
    /// subchunks, on readers and on decoders (where the store reads into buffers); a chunk whose
    /// bytes are swapped is read as any other.
    #[cfg(feature = "async")]
    #[test]
    fn retrieve_chunks_into_reads_raw_chunks_into_targets() -> Result<(), Box<dyn std::error::Error>>
    {
        for ((index_location, subchunk_cols), swap, threads) in
            itertools::iproduct!(raw_layouts(), [false, true], [1, 64])
        {
            let dir = tempfile::tempdir()?;
            let store = Arc::new(zarrs_filesystem::FilesystemStore::new(dir.path())?);
            write_raw_array(&store, index_location, subchunk_cols, swap)?;
            let counting = Arc::new(CountingReadsInto(store, AtomicUsize::new(0)));
            let array = crate::array::Array::open(counting.clone(), "/array")?;
            let resources = Resources::default().with_compute_target(threads);
            for (rows, cols) in [(0..32, 0..512), (3..29, 128..384)] {
                let read: Vec<u16> =
                    array.retrieve_array_subset(&[rows.clone(), cols.clone()], &resources)?;
                let expected: Vec<u16> = rows
                    .flat_map(|row| cols.clone().map(move |col| raw_value(row, col)))
                    .collect();
                assert_eq!(
                    read, expected,
                    "{index_location:?} {subchunk_cols} swapped {swap}"
                );
            }
            let reads_into = counting.1.load(Ordering::Relaxed);
            let reads_into_buffers = cfg!(target_os = "linux") && !swap;
            assert_eq!(
                reads_into > 0,
                reads_into_buffers,
                "{index_location:?} {subchunk_cols} swapped {swap}: {reads_into} reads into buffers"
            );
        }
        Ok(())
    }

    /// Selections of rows of chunks whose stored bytes are their elements, in any order, alone or
    /// in shards with their index at either end, are read straight into their targets (keeping
    /// the index of each shard in its slot), and selections of narrow columns or of rows more than
    /// once as any other, on readers and on decoders.
    #[cfg(feature = "async")]
    #[test]
    fn retrieve_chunks_into_reads_raw_selections_into_targets()
    -> Result<(), Box<dyn std::error::Error>> {
        /// Boxes of rows and columns of a chunk of 8 by 256, and whether they are read into buffers.
        type Selection<'s> = (&'s [(u64, u64)], std::ops::Range<u64>, bool);
        let selections: [Selection<'_>; 4] = [
            (&[(0, 1), (3, 4), (6, 7)], 0..256, true),
            (&[(5, 6), (1, 3), (7, 8)], 0..256, true),
            (&[(0, 8)], 0..2, false),
            (&[(3, 4), (3, 4), (6, 7)], 0..256, false),
        ];
        for ((index_location, subchunk_cols), selection, threads) in
            itertools::iproduct!(raw_layouts(), 0..selections.len(), [1, 64])
        {
            let (rows, cols, into_buffers) = &selections[selection];
            let dir = tempfile::tempdir()?;
            let store = Arc::new(zarrs_filesystem::FilesystemStore::new(dir.path())?);
            write_raw_array(&store, index_location, subchunk_cols, false)?;
            let counting = Arc::new(CountingReadsInto(store, AtomicUsize::new(0)));
            let array = crate::array::Array::open(counting.clone(), "/array")?;
            let boxes: Vec<ArraySubset> = rows
                .iter()
                .map(|&(start, end)| ArraySubset::new_with_ranges(&[start..end, cols.clone()]))
                .collect();
            let chunks: Vec<[u64; 2]> = itertools::iproduct!(0..4u64, 0..2u64)
                .map(|(row, col)| [row, col])
                .collect();
            let slots: Vec<PreparedSlot> = chunks.iter().map(|_| PreparedSlot::new()).collect();
            for _ in 0..2 {
                let read = read_boxes(&array, &counting, &boxes, &chunks, &slots, threads)?;
                let expected: Vec<u16> = chunks
                    .iter()
                    .flat_map(|&[chunk_row, chunk_col]| {
                        boxes.iter().flat_map(move |subset| {
                            let ranges = subset.to_ranges();
                            let (rows, cols) = (ranges[0].clone(), ranges[1].clone());
                            rows.flat_map(move |row| {
                                cols.clone().map(move |col| {
                                    raw_value(chunk_row * 8 + row, chunk_col * 256 + col)
                                })
                            })
                        })
                    })
                    .collect();
                assert_eq!(read, expected, "{index_location:?} selection {selection}");
            }
            if cfg!(target_os = "linux") {
                let reads_into = counting.1.load(Ordering::Relaxed);
                assert_eq!(
                    reads_into > 0,
                    *into_buffers,
                    "{index_location:?} selection {selection}: {reads_into} reads into buffers"
                );
                if *into_buffers && index_location.is_some() {
                    // The shards that are stored (not those of rows 8..16) keep their index
                    let kept = slots.iter().filter(|slot| slot.is_filled()).count();
                    assert_eq!(kept, 6, "{index_location:?} selection {selection}");
                }
            }
        }
        Ok(())
    }

    /// Read the `boxes` of each of `chunks` of `array` from `storage`, keeping their decoders in
    /// `slots`, with `threads` decoders: the elements of each chunk's boxes in turn.
    #[cfg(feature = "async")]
    fn read_boxes(
        array: &crate::array::Array<CountingReadsInto>,
        storage: &Arc<CountingReadsInto>,
        boxes: &Vec<ArraySubset>,
        chunks: &[[u64; 2]],
        slots: &[PreparedSlot],
        threads: usize,
    ) -> Result<Vec<u16>, Box<dyn std::error::Error>> {
        let per_chunk: u64 = boxes.iter().map(ArraySubset::num_elements).sum();
        let total = per_chunk * chunks.len() as u64;
        let mut output = vec![0u8; usize::try_from(total)? * 2];
        let cells = UnsafeCellSlice::new(&mut output);
        let mut reads = Vec::new();
        for (index, (chunk, slot)) in std::iter::zip(chunks, slots).enumerate() {
            let start = index as u64 * per_chunk;
            // SAFETY: the output segments of the chunks are disjoint
            let view = unsafe {
                ArrayBytesFixedDisjointView::new(
                    cells,
                    2,
                    &[total],
                    ArraySubset::new_with_ranges(&[start..start + per_chunk]),
                )?
            };
            reads.push(ChunkRead {
                key: array.chunk_key(chunk)?,
                shape: array.chunk_shape(chunk)?,
                indexer: PlanIndexer::Borrowed(boxes),
                target: ArrayBytesTarget::from(view),
                prepared: Some(slot),
            });
        }
        let storage: Arc<dyn SyncReadableStorageTraits> = storage.clone();
        retrieve_chunks_into(
            &array.codecs_bound(),
            &storage,
            reads,
            &CodecOptions::default(),
            &Resources::default().with_compute_target(threads),
        )?;
        Ok(output
            .chunks_exact(2)
            .map(|b| u16::from_ne_bytes([b[0], b[1]]))
            .collect())
    }

    /// A store that forwards the reads of a filesystem store, its hints and its reads into buffers,
    /// counting those, but does not say it reads into buffers (`reads_into`).
    #[cfg(feature = "async")]
    struct Unsaid(Arc<zarrs_filesystem::FilesystemStore>, AtomicUsize);

    #[cfg(feature = "async")]
    impl SyncReadableStorageTraits for Unsaid {
        fn get_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: ByteRangeIterator<'a>,
        ) -> Result<SyncMaybeBytesIterator<'a>, StorageError> {
            self.0.get_partial_many(key, byte_ranges)
        }
        fn get_partial_many_with_meta<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: ByteRangeIterator<'a>,
            options: &PartialReadOptions<'_>,
        ) -> Result<Option<(SyncBytesIterator<'a>, PartialReadMeta)>, StorageError> {
            self.0.get_partial_many_with_meta(key, byte_ranges, options)
        }
        fn try_get_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: ByteRangeIterator<'a>,
            options: &PartialReadOptions<'_>,
        ) -> Result<TryRead<Option<(SyncBytesIterator<'a>, PartialReadMeta)>>, StorageError>
        {
            self.0.try_get_partial_many(key, byte_ranges, options)
        }
        fn read_into(
            &self,
            key: &StoreKey,
            offset: u64,
            buffers: &mut ReadIntoBuffers<'_, '_>,
            options: &PartialReadOptions<'_>,
        ) -> Result<Option<PartialReadMeta>, StorageError> {
            self.1.fetch_add(1, Ordering::Relaxed);
            self.0.read_into(key, offset, buffers, options)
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

    /// A store that does not say it reads into buffers, though it forwards the hints of one that
    /// does, is read as any other, never into buffers.
    #[cfg(feature = "async")]
    #[test]
    fn retrieve_chunks_into_reads_as_any_other_from_stores_that_copy()
    -> Result<(), Box<dyn std::error::Error>> {
        for ((index_location, subchunk_cols), threads) in
            itertools::iproduct!(raw_layouts(), [1, 64])
        {
            let dir = tempfile::tempdir()?;
            let store = Arc::new(zarrs_filesystem::FilesystemStore::new(dir.path())?);
            write_raw_array(&store, index_location, subchunk_cols, false)?;
            let storage = Arc::new(Unsaid(store, AtomicUsize::new(0)));
            let array = crate::array::Array::open(storage.clone(), "/array")?;
            let read: Vec<u16> = array.retrieve_array_subset(
                &[3..29, 128..384],
                &Resources::default().with_compute_target(threads),
            )?;
            let expected: Vec<u16> = (3..29)
                .flat_map(|row| (128..384).map(move |col| raw_value(row, col)))
                .collect();
            assert_eq!(read, expected, "{index_location:?} {subchunk_cols}");
            assert_eq!(storage.1.load(Ordering::Relaxed), 0);
        }
        Ok(())
    }

    /// A shard rewritten smaller after its index was kept is read from its new index: the read
    /// straight into the target finds the kept index reads past its data, empties the slot and
    /// reads it as any other.
    #[cfg(feature = "async")]
    #[test]
    fn retrieve_chunks_into_reads_raw_shards_rewritten() -> Result<(), Box<dyn std::error::Error>> {
        use crate::array::codec::array_to_bytes::sharding::ShardingIndexLocation;

        for index_location in [ShardingIndexLocation::End, ShardingIndexLocation::Start] {
            let dir = tempfile::tempdir()?;
            let store = Arc::new(zarrs_filesystem::FilesystemStore::new(dir.path())?);
            let written = write_raw_array(&store, Some(index_location), 256, false)?;
            let counting = Arc::new(CountingReadsInto(store, AtomicUsize::new(0)));
            let array = crate::array::Array::open(counting.clone(), "/array")?;
            let boxes = vec![ArraySubset::new_with_ranges(&[0..8, 0..256])];
            let chunks = [[0, 0]];
            let slots = [PreparedSlot::new()];
            read_boxes(&array, &counting, &boxes, &chunks, &slots, 1)?;
            assert!(slots[0].is_filled() || !cfg!(target_os = "linux"));
            // Rows 0..6 hold the fill value: three of the four subchunks are no longer stored
            written.store_array_subset(&[0..6, 0..256], &[7u16; 6 * 256], &Resources::default())?;
            let read = read_boxes(&array, &counting, &boxes, &chunks, &slots, 1)?;
            let expected: Vec<u16> = (0..8)
                .flat_map(|row| {
                    (0..256).map(move |col| if row < 6 { 7 } else { raw_value(row, col) })
                })
                .collect();
            assert_eq!(read, expected, "{index_location:?}");
        }
        Ok(())
    }

    /// A three-dimensional array whose stored bytes are its elements, in shards whose subchunks
    /// span its trailing dimensions or not, is read straight into its target.
    #[cfg(feature = "async")]
    #[test]
    fn retrieve_chunks_into_reads_raw_3d() -> Result<(), Box<dyn std::error::Error>> {
        for subchunk_shape in [None, Some([1, 6, 128]), Some([2, 3, 128]), Some([1, 2, 64])] {
            let dir = tempfile::tempdir()?;
            let store = Arc::new(zarrs_filesystem::FilesystemStore::new(dir.path())?);
            let mut builder =
                ArrayBuilder::new(vec![4, 6, 128], vec![2, 6, 128], data_type::uint32(), 0u32);
            if let Some(subchunk_shape) = subchunk_shape {
                builder.subchunk_shape(subchunk_shape.to_vec());
            }
            let array = builder.build(store.clone(), "/array")?;
            array.store_metadata()?;
            let data: Vec<u32> = (1..=4 * 6 * 128).collect();
            array.store_array_subset(&[0..4, 0..6, 0..128], &data, &Resources::default())?;
            let counting = Arc::new(CountingReadsInto(store, AtomicUsize::new(0)));
            let array = crate::array::Array::open(counting.clone(), "/array")?;
            for subset in [[0..4, 0..6, 0..128], [1..4, 1..5, 0..128]] {
                let read: Vec<u32> = array
                    .retrieve_array_subset(&subset, &Resources::default().with_compute_target(1))?;
                let expected: Vec<u32> =
                    itertools::iproduct!(subset[0].clone(), subset[1].clone(), subset[2].clone())
                        .map(|(i, j, k)| u32::try_from(1 + (i * 6 + j) * 128 + k).unwrap())
                        .collect();
                assert_eq!(read, expected, "{subchunk_shape:?} {subset:?}");
            }
            if cfg!(target_os = "linux") {
                assert!(counting.1.load(Ordering::Relaxed) > 0, "{subchunk_shape:?}");
            }
        }
        Ok(())
    }

    /// A chunk read straight into its target that is stored with more or fewer bytes than its
    /// elements fails the read, as any other read of it does.
    #[cfg(feature = "async")]
    #[test]
    fn retrieve_chunks_into_rejects_raw_chunks_of_another_size()
    -> Result<(), Box<dyn std::error::Error>> {
        for (extra, threads) in itertools::iproduct!([true, false], [1, 64]) {
            let dir = tempfile::tempdir()?;
            let store = Arc::new(zarrs_filesystem::FilesystemStore::new(dir.path())?);
            let array = ArrayBuilder::new(vec![16, 256], vec![8, 256], data_type::uint16(), 0u16)
                .build(store.clone(), "/array")?;
            array.store_metadata()?;
            let data: Vec<u16> = (0..16 * 256).map(|i| u16::try_from(i).unwrap()).collect();
            array.store_array_subset(&[0..16, 0..256], &data, &Resources::default())?;
            let path = store.key_to_fspath(&array.chunk_key(&[1, 0])?);
            let mut bytes = std::fs::read(&path)?;
            if extra {
                bytes.extend([1, 2]);
            } else {
                bytes.truncate(bytes.len() - 2);
            }
            std::fs::write(&path, bytes)?;
            let array = crate::array::Array::open(store, "/array")?;
            let read: Result<Vec<u16>, _> = array.retrieve_array_subset(
                &array.subset_all(),
                &Resources::default().with_compute_target(threads),
            );
            assert!(read.is_err(), "extra {extra}");
        }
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
        // On Rayon (twice as many decoders as shards) and in two steps (fewer)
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

    /// A chunk that fails while others are in flight fails the read, naming it.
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
            .with_io_target(8);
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
            .with_io_target(8);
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
            .with_io_target(8);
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
