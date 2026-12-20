//! Spike (2026-12-20): read random inner chunks of a sharded array from an async store with
//! injected latency, three ways, interleaved in one process.
//!
//! - `spy`: zarrs-python #55. A sync sharding decoder over a spy learns the index range, the
//!   index is read with a permit, a sync decoder is built over a serve-once source, then each
//!   subchunk's bytes are fetched under the permits and decoded off the runtime.
//! - `zarrs-index`: the index through `ShardingPartialDecoder::async_new` under a permit, then
//!   the same fetch and decode as `spy`.
//! - `zarrs-decode`: zarrs' async partial decoder does everything (fetch and decode on the
//!   runtime, concurrency by zarrs, no permits).
//!
//! cargo run --release --example spike_async_index --features async

use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::{StreamExt, TryStreamExt, stream};
use tokio::sync::Semaphore;
use zarrs::array::codec::{ShardingCodecBound, ShardingPartialDecoder};
use zarrs::array::{
    ArrayBuilder, ArraySubset, ArrayToBytesCodecTraits, AsyncArrayPartialDecoderTraits,
    CodecChainBound, CodecOptions, CowBytes, Resources, SyncBytesPartialDecoderTraits, data_type,
};
use zarrs::storage::byte_range::{ByteRange, ByteRangeIterator};
use zarrs::storage::store::MemoryStore;
use zarrs::storage::{
    AsyncMaybeBytesIterator, AsyncReadableStorageTraits, Bytes, StorageError, StoreKey,
    SyncReadableStorageTraits,
};
use zarrs_codec::{CodecError, CodecSpecificOptions};

/// An async store over memory: every request sleeps `latency` first and is counted.
struct Remote {
    inner: Arc<MemoryStore>,
    latency: Duration,
    requests: AtomicU64,
}

#[maybe_send_sync::async_trait]
impl AsyncReadableStorageTraits for Remote {
    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
        self.requests.fetch_add(1, Ordering::Relaxed);
        tokio::time::sleep(self.latency).await;
        let got: Option<Vec<Result<Bytes, StorageError>>> =
            SyncReadableStorageTraits::get_partial_many(&*self.inner, key, byte_ranges)?
                .map(Iterator::collect);
        Ok(got.map(|v| Box::pin(stream::iter(v)) as _))
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.requests.fetch_add(1, Ordering::Relaxed);
        tokio::time::sleep(self.latency).await;
        SyncReadableStorageTraits::size_key(&*self.inner, key)
    }

    fn supports_get_partial(&self) -> bool {
        true
    }
}

// --- #55's read_index.rs, as it is there --------------------------------------------------
#[derive(Default)]
struct IndexRange(Mutex<Option<ByteRange>>);

impl SyncBytesPartialDecoderTraits for IndexRange {
    fn exists(&self) -> Result<bool, StorageError> {
        Ok(false)
    }
    fn size_held(&self) -> usize {
        0
    }
    fn partial_decode_many(
        &self,
        mut decoded_regions: ByteRangeIterator,
        _: &CodecOptions,
        _: &Resources,
    ) -> Result<Option<Vec<CowBytes<'_>>>, CodecError> {
        let mut seen = self.0.lock().unwrap();
        if seen.is_none() {
            *seen = decoded_regions.next();
        }
        Ok(None)
    }
    fn supports_partial_decode(&self) -> bool {
        true
    }
}

/// Serves the index once; nothing else is asked of it in this bench (no nested levels).
struct ReadIndex(Mutex<Option<Bytes>>);

impl SyncBytesPartialDecoderTraits for ReadIndex {
    fn exists(&self) -> Result<bool, StorageError> {
        Ok(true)
    }
    fn size_held(&self) -> usize {
        0
    }
    fn partial_decode_many(
        &self,
        _: ByteRangeIterator,
        _: &CodecOptions,
        _: &Resources,
    ) -> Result<Option<Vec<CowBytes<'_>>>, CodecError> {
        Ok(self.0.lock().unwrap().take().map(|b| vec![CowBytes::Shared(b)]))
    }
    fn supports_partial_decode(&self) -> bool {
        true
    }
}
// ------------------------------------------------------------------------------------------

struct Setup {
    remote: Arc<Remote>,
    sharding: ShardingCodecBound,
    chain: Arc<CodecChainBound>,
    shard_shape: Vec<NonZeroU64>,
    keys: Vec<StoreKey>,
    /// (shard, subchunk indices within the shard)
    wanted: Vec<(usize, Vec<u64>)>,
}

/// Locates of every wanted subchunk: (shard, subchunk byte range).
type Located = Vec<(usize, Vec<u64>, Option<ByteRange>)>;

fn opts() -> (CodecOptions, Resources) {
    (CodecOptions::default(), Resources::default())
}

async fn index_spy(s: &Setup, permits: &Semaphore) -> Result<Located, CodecError> {
    let (o, r) = opts();
    let level = |input: Arc<dyn SyncBytesPartialDecoderTraits>| {
        ShardingPartialDecoder::new(
            input,
            &s.shard_shape,
            s.sharding.subchunk_shape().clone(),
            s.sharding.inner_codecs().clone(),
            s.sharding.index_codecs(),
            s.sharding.index_location(),
            &o,
            &r,
            s.sharding.options().clone(),
        )
    };
    let spy = Arc::new(IndexRange::default());
    level(spy.clone())?;
    let range = spy.0.lock().unwrap().take().expect("index range");
    let bytes = futures::future::try_join_all(s.keys.iter().map(|key| async move {
        let _p = permits.acquire().await.unwrap();
        s.remote.get_partial(key, range).await
    }))
    .await?;
    let decoders = bytes
        .into_iter()
        .map(|b| level(Arc::new(ReadIndex(Mutex::new(b)))))
        .collect::<Result<Vec<_>, _>>()?;
    locate(s, |shard, idx| decoders[shard].subchunk_byte_range(idx))
}

async fn index_zarrs(s: &Setup, permits: &Semaphore) -> Result<Located, CodecError> {
    let (o, r) = opts();
    let decoders = futures::future::try_join_all(s.keys.iter().map(|key| {
        let (o, r) = (&o, &r);
        async move {
            let _p = permits.acquire().await.unwrap();
            let input = Arc::new((s.remote.clone(), key.clone()));
            ShardingPartialDecoder::async_new(
                input,
                &s.shard_shape,
                s.sharding.subchunk_shape().clone(),
                s.sharding.inner_codecs().clone(),
                s.sharding.index_codecs(),
                s.sharding.index_location(),
                o,
                r,
                s.sharding.options().clone(),
            )
            .await
        }
    }))
    .await?;
    locate(s, |shard, idx| decoders[shard].subchunk_byte_range(idx))
}

fn locate(
    s: &Setup,
    f: impl Fn(usize, &[u64]) -> Result<Option<ByteRange>, CodecError>,
) -> Result<Located, CodecError> {
    s.wanted
        .iter()
        .map(|(shard, idx)| Ok((*shard, idx.clone(), f(*shard, idx)?)))
        .collect()
}

/// #55's `fetch_async` (one range per unit here: random subchunks rarely touch), decodes handed
/// off the runtime as #55 hands them to the decode pool.
async fn fetch_decode(s: &Setup, located: Located, permits: &Semaphore) -> usize {
    let sub = s.sharding.subchunk_shape().clone();
    let tasks = located.into_iter().map(|(shard, _, range)| {
        let sub = sub.clone();
        async move {
            let Some(range) = range else { return 0 };
            let bytes = {
                let _p = permits.acquire().await.unwrap();
                s.remote.get_partial(&s.keys[shard], range).await.unwrap().unwrap()
            };
            let inner = s.sharding.inner_codecs().clone();
            tokio::task::spawn_blocking(move || {
                let (o, r) = opts();
                inner
                    .decode(CowBytes::Shared(bytes), &sub, &o, r.compute())
                    .unwrap()
                    .size()
            })
            .await
            .unwrap()
        }
    });
    futures::future::join_all(tasks).await.into_iter().sum()
}

/// zarrs end to end: one async partial decoder per shard, one partial decode per subchunk.
async fn zarrs_decode(s: &Setup, in_flight: usize) -> usize {
    let (o, r) = opts();
    let decoders: Vec<Arc<dyn AsyncArrayPartialDecoderTraits>> =
        futures::future::try_join_all(s.keys.iter().map(|key| {
            let (o, r) = (&o, &r);
            async move {
                s.chain
                    .clone()
                    .async_partial_decoder(
                        Arc::new((s.remote.clone(), key.clone())),
                        &s.shard_shape,
                        o,
                        r,
                    )
                    .await
            }
        }))
        .await
        .unwrap();
    let sub = s.sharding.subchunk_shape().clone();
    stream::iter(s.wanted.iter())
        .map(|(shard, idx)| {
            let start: Vec<u64> = idx.iter().zip(&sub).map(|(i, n)| i * n.get()).collect();
            let shape: Vec<u64> = sub.iter().map(|n| n.get()).collect();
            let subset = ArraySubset::new_with_start_shape(start, shape).unwrap();
            let (o, r, d) = (&o, &r, &decoders[*shard]);
            async move { d.partial_decode(&subset, o, r).await.map(|b| b.size()) }
        })
        .buffer_unordered(in_flight)
        .try_fold(0, |a, n| async move { Ok(a + n) })
        .await
        .unwrap()
}

/// Fisher-Yates seeded from the clock: no fixed seed, so reps draw different subchunks.
fn shuffle(v: &mut [u64]) {
    let mut x = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64
        | 1;
    for i in (1..v.len()).rev() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        v.swap(i, (x % (i as u64 + 1)) as usize);
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 16 shards of [4096, 256] u32 (4 MiB), subchunks [64, 256] (64 KiB, 64 per shard).
    let (rows, cols, shard_rows, sub_rows) = (65536u64, 256u64, 4096u64, 64u64);
    let mem = Arc::new(MemoryStore::new());
    let array = ArrayBuilder::new(
        vec![rows, cols],
        vec![shard_rows, cols],
        data_type::uint32(),
        0u32,
    )
    .subchunk_shape(vec![sub_rows, cols])
    .build(mem.clone(), "/a")?;
    array.store_metadata()?;
    let shards = rows / shard_rows;
    for s in 0..shards {
        let data: Vec<u32> = (0..shard_rows * cols).map(|i| (s * 7 + i) as u32).collect();
        array.store_chunk(&[s, 0], data, &Resources::default())?;
    }
    let chain = array.codecs().with_context(
        array.data_type().clone(),
        Some(array.fill_value().clone()),
        &CodecSpecificOptions::default(),
    )?;
    let sharding = chain
        .array_to_bytes_codec()
        .as_any()
        .downcast_ref::<ShardingCodecBound>()
        .expect("sharded")
        .clone();
    let keys: Vec<StoreKey> = (0..shards)
        .map(|s| array.chunk_key(&[s, 0]))
        .collect::<Result<_, _>>()?;
    let shard_shape = vec![NonZeroU64::new(shard_rows).unwrap(), NonZeroU64::new(cols).unwrap()];

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let (n, in_flight) = (256usize, 64usize);
    let reps: usize = std::env::var("REPS").map_or(7, |r| r.parse().unwrap());
    let per_shard = shard_rows / sub_rows;
    let expected = n * (sub_rows * cols * 4) as usize;

    println!("latency  arm           median_ms  min_ms  max_ms  requests");
    for latency_ms in [1u64, 5] {
        let remote = Arc::new(Remote {
            inner: mem.clone(),
            latency: Duration::from_millis(latency_ms),
            requests: AtomicU64::new(0),
        });
        let mut times: [Vec<f64>; 3] = Default::default();
        let mut reqs = [0u64; 3];
        for rep in 0..reps {
            // A fresh draw per rep, no fixed seed; without replacement.
            let mut all: Vec<u64> = (0..shards * per_shard).collect();
            shuffle(&mut all);
            let wanted = all[..n]
                .iter()
                .map(|&g| ((g / per_shard) as usize, vec![g % per_shard, 0]))
                .collect();
            let s = Setup {
                remote: remote.clone(),
                sharding: sharding.clone(),
                chain: chain.clone(),
                shard_shape: shard_shape.clone(),
                keys: keys.clone(),
                wanted,
            };
            if rep == 0 {
                // Both ways of reading the index locate every subchunk at the same bytes.
                let permits = Semaphore::new(in_flight);
                let (a, b) = rt.block_on(async {
                    (
                        index_spy(&s, &permits).await.unwrap(),
                        index_zarrs(&s, &permits).await.unwrap(),
                    )
                });
                assert_eq!(a, b);
                assert!(a.iter().all(|(_, _, r)| r.is_some()));
            }
            // Rotate which arm goes first, so none always meets the same state.
            for k in 0..3 {
                let arm = (k + rep) % 3;
                remote.requests.store(0, Ordering::Relaxed);
                let permits = Semaphore::new(in_flight);
                let t = Instant::now();
                let got = rt.block_on(async {
                    match arm {
                        0 => fetch_decode(&s, index_spy(&s, &permits).await.unwrap(), &permits).await,
                        1 => fetch_decode(&s, index_zarrs(&s, &permits).await.unwrap(), &permits).await,
                        _ => zarrs_decode(&s, in_flight).await,
                    }
                });
                times[arm].push(t.elapsed().as_secs_f64() * 1e3);
                assert_eq!(got, expected, "arm {arm} decoded the wrong amount");
                reqs[arm] = remote.requests.load(Ordering::Relaxed);
            }
        }
        for (arm, name) in ["spy (#55)", "zarrs-index", "zarrs-decode"].iter().enumerate() {
            let t = &mut times[arm];
            t.sort_by(f64::total_cmp);
            println!(
                "{latency_ms} ms     {name:<13} {:>9.1} {:>7.1} {:>7.1}  {}",
                t[t.len() / 2],
                t[0],
                t[t.len() - 1],
                reqs[arm]
            );
        }
    }
    Ok(())
}
