//! Bounded storage reads and independent decoder workers.
//!
//! Supply storage with any array storage transformers already applied.
//! Use [`ReadPipeline::scope`] when workers borrow a destination. Run the
//! driver outside both worker pools, polling storage futures on the calling
//! runtime. A session charges each block until its last consumer drops it.
//! Release an index block before reserving its payload to avoid waiting on
//! the same reservation.
//!
//! ```
//! use zarrs::array::codec::read_pipeline::{ReadPipeline, ReadSource};
//! use zarrs::storage::{SyncReadableStorage, StoreKey, byte_range::ByteRange, store::MemoryStore};
//! use futures::{stream, TryStreamExt};
//! # fn example() -> Result<(), zarrs::array::CodecError> {
//! let store: SyncReadableStorage = std::sync::Arc::new(MemoryStore::new());
//! let pool = ReadPipeline::new(4, 2, 1 << 20)?;
//! pool.scope(ReadSource::Sync(&store), |session| {
//!     let requests = stream::iter(["a", "b"].into_iter().map(Ok));
//!     futures::executor::block_on(requests.try_for_each_concurrent(session.max_in_flight(), |key| async move {
//!         let key = StoreKey::new(key).unwrap();
//!         let block = session.fetch_range(&key, ByteRange::FromStart(0, None), 4096).await?;
//!         session.run_on_decode_worker(move || {
//!             if let Some(block) = block { let _data = block.bytes(); }
//!             Ok(())
//!         }).await
//!     }))
//! })
//! # }
//! # example().unwrap();
//! ```
use crate::array::CodecError;
#[cfg(feature = "async")]
use crate::storage::AsyncReadableStorage;
use crate::storage::{Bytes, StoreKey, SyncReadableStorage, byte_range::ByteRange};
#[cfg(feature = "async")]
use futures::StreamExt;
use rayon::{Scope, ThreadPool, ThreadPoolBuilder};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use tokio::sync::{Semaphore, oneshot};

type Result<T> = std::result::Result<T, CodecError>;
// Keep whole reads on get(). For partial reads retain the reported object size
// so a suffix index can be validated without a second storage request.
#[ambisync::ambisync]
async fn async_read_range(
    store: &AsyncReadableStorage,
    key: &StoreKey,
    range: ByteRange,
) -> Result<Option<(Bytes, Option<u64>)>> {
    if range == ByteRange::FromStart(0, None) {
        return Ok(store.get(key).await?.map(|bytes| {
            let size = bytes.len() as u64;
            (bytes, Some(size))
        }));
    }
    let Some(mut parts) = store
        .get_partial_many(key, Box::new(std::iter::once(range)))
        .await?
    else {
        return Ok(None);
    };
    let bytes = parts.values.next().await.ok_or("missing range")??;
    let size = match (parts.size, range) {
        (None, ByteRange::Suffix(_)) => store.size_key(key).await?,
        (size, _) => size,
    };
    Ok(Some((bytes, size)))
}

// Share a pool across live arrays of the same width, without fixing settings
// to those of the first call or retaining every configuration forever.
fn shared_worker_pool(kind: &'static str, width: usize) -> Result<Arc<ThreadPool>> {
    #[derive(Default)]
    struct Registry {
        live: HashMap<(&'static str, usize), Weak<ThreadPool>>,
        // Keep only the most recently created pool per stage warm between arrays.
        warm: HashMap<&'static str, Arc<ThreadPool>>,
    }
    static POOLS: OnceLock<Mutex<Registry>> = OnceLock::new();
    let mut pools = POOLS
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(pool) = pools.live.get(&(kind, width)).and_then(Weak::upgrade) {
        return Ok(pool);
    }
    pools.live.retain(|_, pool| pool.strong_count() > 0);
    let pool = Arc::new(
        ThreadPoolBuilder::new()
            .num_threads(width)
            .thread_name(move |i| format!("zarrs-{kind}-{i}"))
            .build()
            .map_err(|e| CodecError::Other(e.to_string()))?,
    );
    pools.live.insert((kind, width), Arc::downgrade(&pool));
    pools.warm.insert(kind, pool.clone());
    Ok(pool)
}

/// Worker limits shared by batches of reads. Equal pool widths reuse workers.
pub struct ReadPipeline {
    readers: usize,
    read: OnceLock<Arc<ThreadPool>>,
    decode: Arc<ThreadPool>,
    #[cfg(feature = "async")]
    requests: Semaphore,
    ahead: usize,
}

/// Source of one batch. Async requests run on the caller's runtime.
#[derive(Clone, Copy)]
pub enum ReadSource<'a> {
    /// Blocking storage, served by reader threads.
    Sync(&'a SyncReadableStorage),
    /// Native storage futures, with a limit on outstanding requests.
    #[cfg(feature = "async")]
    Async(&'a AsyncReadableStorage),
}

impl ReadSource<'_> {
    fn supports_get_partial(self) -> bool {
        match self {
            Self::Sync(store) => store.supports_get_partial(),
            #[cfg(feature = "async")]
            Self::Async(store) => store.supports_get_partial(),
        }
    }
}

impl ReadPipeline {
    /// Set independent reader and decoder capacities and a byte budget per batch.
    /// A single over-budget read may proceed alone. Unknown lengths are estimated.
    ///
    /// # Errors
    /// Invalid limits or failure to create worker threads.
    pub fn new(readers: usize, decoders: usize, ahead: usize) -> Result<Self> {
        if readers == 0
            || decoders == 0
            || ahead == 0
            || readers > rayon::max_num_threads()
            || decoders > rayon::max_num_threads()
        {
            return Err("invalid read pipeline limits".into());
        }
        Ok(Self {
            readers,
            read: OnceLock::new(),
            decode: shared_worker_pool("decode", decoders)?,
            #[cfg(feature = "async")]
            requests: Semaphore::new(readers),
            ahead,
        })
    }

    /// Drive a batch with scoped workers. Tasks may borrow the caller's buffers.
    /// All submitted workers drain on success, error or unwind. When using an
    /// asynchronous store, poll the driver on a compatible runtime.
    ///
    /// # Errors
    /// Propagates worker creation and driver errors.
    pub fn scope<'env, T>(
        &self,
        source: ReadSource<'_>,
        driver: impl FnOnce(ReadSession<'_, 'env>) -> Result<T>,
    ) -> Result<T> {
        let budget = Budget::new(self.ahead);
        self.decode.in_place_scope(|decode| {
            let session = ReadSession {
                pipeline: self,
                source,
                decode,
                read: None,
                budget: &budget,
            };
            match source {
                ReadSource::Sync(_) => {
                    if self.read.get().is_none() {
                        let _ = self.read.set(shared_worker_pool("read", self.readers)?);
                    }
                    self.read
                        .get()
                        .ok_or("missing reader pool")?
                        .in_place_scope(|read| {
                            driver(ReadSession {
                                read: Some(read),
                                ..session
                            })
                        })
                }
                #[cfg(feature = "async")]
                ReadSource::Async(_) => driver(session),
            }
        })
    }

    /// Drive native reads directly from an async task. Decode closures own their
    /// inputs so dropping a future cannot invalidate a running worker's buffers.
    /// This waits for submitted decodes even on error. A cancelled task may leave already submitted decode work running.
    ///
    /// # Errors
    /// Returns any error reported by the driver.
    #[cfg(feature = "async")]
    pub async fn run_async<T, F>(&self, store: &AsyncReadableStorage, driver: F) -> Result<T>
    where
        F: for<'a> AsyncFnOnce(ReadSession<'a, 'static>) -> Result<T>,
    {
        let budget = Budget::new(self.ahead);
        // Each submitted job holds a sender until it finishes. Dropping
        // a sibling future on error must not let writes escape the batch.
        let (live, mut done) = tokio::sync::mpsc::channel::<()>(1);
        let workers = OwnedJobs(&self.decode, live);
        let result = driver(ReadSession {
            pipeline: self,
            source: ReadSource::Async(store),
            decode: &workers,
            read: None,
            budget: &budget,
        })
        .await;
        drop(workers);
        done.recv().await;
        result
    }
}

// Scoped jobs may borrow the caller's data. Only owned jobs may outlive
// a cancelled native async driver.
trait Submit<'env>: Sync {
    fn submit(&self, job: Box<dyn FnOnce() + Send + 'env>);
}
impl<'env> Submit<'env> for Scope<'env> {
    fn submit(&self, job: Box<dyn FnOnce() + Send + 'env>) {
        self.spawn(move |_| job());
    }
}
#[cfg(feature = "async")]
struct OwnedJobs<'a>(&'a ThreadPool, tokio::sync::mpsc::Sender<()>);
#[cfg(feature = "async")]
impl Submit<'static> for OwnedJobs<'_> {
    fn submit(&self, job: Box<dyn FnOnce() + Send + 'static>) {
        let live = self.1.clone();
        self.0.spawn(move || {
            let _guard = live;
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
        });
    }
}

/// A driver for a single batch. Each step releases its worker before the next.
#[derive(Clone, Copy)]
pub struct ReadSession<'s, 'env> {
    pipeline: &'s ReadPipeline,
    source: ReadSource<'s>,
    read: Option<&'s Scope<'env>>,
    decode: &'s dyn Submit<'env>,
    budget: &'s Budget,
}

impl<'env> ReadSession<'_, 'env> {
    /// Maximum number of outer jobs to keep in flight.
    #[must_use]
    pub fn max_in_flight(self) -> usize {
        self.pipeline.readers + self.pipeline.decode.current_num_threads()
    }
    /// Run a CPU operation independently of the read stage.
    ///
    /// # Errors
    /// Propagates the callback error or a stopped worker.
    pub async fn run_on_decode_worker<T: Send + 'env>(
        self,
        f: impl FnOnce() -> Result<T> + Send + 'env,
    ) -> Result<T> {
        let (send, recv) = oneshot::channel();
        self.decode.submit(Box::new(move || {
            let _ = send.send(f());
        }));
        recv.await
            .map_err(|_| CodecError::from("decode worker stopped"))?
    }

    /// Fetch one physical request. Known-length ranges charge their exact
    /// length. Open-ended ranges use `estimate` until the block is dropped.
    ///
    /// # Errors
    /// Returns storage errors or a short-range error.
    pub async fn fetch_range(
        self,
        key: &StoreKey,
        range: ByteRange,
        estimate: usize,
    ) -> Result<Option<ReadBlock>> {
        let n = match range {
            ByteRange::FromStart(_, Some(n)) | ByteRange::Suffix(n) => {
                usize::try_from(n).map_err(|_| "range too large")?
            }
            ByteRange::FromStart(_, None) => estimate.max(1),
        };
        let permit = self.budget.reserve_bytes(n).await;
        let (result, permit) = match self.source {
            ReadSource::Sync(store) => {
                let key = key.clone();
                let store = store.clone();
                let (send, recv) = oneshot::channel();
                self.read.ok_or("missing reader pool")?.spawn(move |_| {
                    let value = read_range(&store, &key, range);
                    let _ = send.send(value.map(|value| (value, permit)));
                });
                recv.await
                    .map_err(|_| CodecError::from("read worker stopped"))??
            }
            #[cfg(feature = "async")]
            ReadSource::Async(store) => {
                let _request = self
                    .pipeline
                    .requests
                    .acquire()
                    .await
                    .map_err(|_| "closed pipeline")?;
                let value = async_read_range(store, key, range).await?;
                (value, permit)
            }
        };
        let Some((bytes, size)) = result else {
            return Ok(None);
        };
        if !matches!(range, ByteRange::FromStart(_, None)) && bytes.len() != n {
            return Err("incorrect range length".into());
        }
        Ok(Some(ReadBlock {
            bytes,
            size,
            _permit: permit,
        }))
    }
}

use tokio::sync::OwnedSemaphorePermit;
// One reservation covers the backing allocation, including any gaps between
// the logical ranges. An over-budget request is admitted alone.
struct Budget {
    bytes: Arc<Semaphore>,
    limit: usize,
    quantum: usize,
}

impl Budget {
    fn new(limit: usize) -> Self {
        let quantum = limit
            .div_ceil(Semaphore::MAX_PERMITS.min(u32::MAX as usize))
            .max(1);
        let limit = limit.div_ceil(quantum);
        Self {
            bytes: Arc::new(Semaphore::new(limit)),
            limit,
            quantum,
        }
    }
    async fn reserve_bytes(&self, bytes: usize) -> OwnedSemaphorePermit {
        let n = bytes.div_ceil(self.quantum).min(self.limit);
        self.bytes
            .clone()
            .acquire_many_owned(u32::try_from(n).expect("budget fits"))
            .await
            .expect("open budget")
    }
}

/// A fetched allocation and its reservation. Move this into the decode
/// closure to keep the reservation active until consumption.
pub struct ReadBlock {
    bytes: Bytes,
    size: Option<u64>,
    _permit: OwnedSemaphorePermit,
}
impl ReadBlock {
    /// Bytes for this request.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
    /// Full object size when reported by the store.
    #[must_use]
    pub fn object_size(&self) -> Option<u64> {
        self.size
    }
}

mod chunks;
pub use chunks::{ChunkReader, ChunkSelection};
