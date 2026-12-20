//! Spike (2026-12-20): can a zarrs cache hold the shard index decoders zarrs-python #49 keeps in an
//! unbounded `HashMap<StoreKey, HashMap<Vec<u64>, Arc<ShardDecoder>>>`?
//!
//! Each arm answers "where is subchunk `s` of shard `k`" through `ShardingPartialDecoder::subchunk_byte_range`:
//! - `hashmap`: #49's array-level cache, a `Mutex<HashMap<..>>`, unbounded.
//! - `locator`: the prototyped `SubchunkLocator` (a `quick_cache` keyed `(StoreKey, level path)`, weighed by
//!   `size_held()`, bounded in bytes), sized to hold every shard.
//! - `locator_small`: the same with a quarter of the working set, so it evicts.
//! - `zarrs_pd`: zarrs' own `SyncChunkCachePartialDecoder`, keyed by shard chunk indices, the decoder stored as
//!   `Arc<dyn SyncArrayPartialDecoderTraits>` and downcast back on each lookup.
//!
//! Run: `cargo run --release --example spike_shard_index_cache` (env `LOOKUPS`, default 200000; `REPS`, default 7)

use std::any::Any;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use zarrs::array::cache::{SyncChunkCachePartialDecoder, SyncChunkCacheTraits};
use zarrs::array::codec::array_to_bytes::sharding::{
    ShardingCodecBound, ShardingPartialDecoder, SubchunkLocator,
};
use zarrs::array::{
    ArrayBuilder, CodecChainBound, CodecOptions, CodecSpecificOptions, FillValue, Resources,
    SyncArrayPartialDecoderTraits, SyncBytesPartialDecoderTraits, data_type,
};
use zarrs::filesystem::FilesystemStore;
use zarrs::storage::{StoreKey, SyncReadableStorage as ReadableStorage};

type ShardDecoder = ShardingPartialDecoder<dyn SyncBytesPartialDecoderTraits>;

const SHARDS: [u64; 2] = [40, 25]; // 1000 shards
const SHARD: u64 = 64;
const SUB: u64 = 8; // 64 subchunks per shard

struct Ctx {
    store: ReadableStorage,
    sharding: ShardingCodecBound,
    chain: Arc<CodecChainBound>,
    keys: Vec<StoreKey>,
}

impl Ctx {
    fn build(&self, shard: usize) -> ShardDecoder {
        let input: Arc<dyn SyncBytesPartialDecoderTraits> =
            Arc::new((self.store.clone(), self.keys[shard].clone()));
        let shape = [SHARD.try_into().unwrap(), SHARD.try_into().unwrap()];
        ShardingPartialDecoder::new(
            input,
            &shape,
            self.sharding.subchunk_shape().clone(),
            self.sharding.inner_codecs().clone(),
            self.sharding.index_codecs(),
            self.sharding.index_location(),
            &CodecOptions::default(),
            &Resources::default(),
            self.sharding.options().clone(),
        )
        .unwrap()
    }
}

enum Arm {
    HashMap(Mutex<HashMap<StoreKey, HashMap<Vec<u64>, Arc<ShardDecoder>>>>),
    Locator(SubchunkLocator),
    ZarrsPd(SyncChunkCachePartialDecoder),
}

impl Arm {
    fn new(name: &str, ctx: &Ctx, per_shard: u64) -> Self {
        let n = SHARDS[0] * SHARDS[1];
        match name {
            "hashmap" => Self::HashMap(Mutex::new(HashMap::new())),
            "locator" => Self::Locator(SubchunkLocator::new(&ctx.chain, per_shard * n).unwrap()),
            "locator_small" => {
                Self::Locator(SubchunkLocator::new(&ctx.chain, per_shard * n / 4).unwrap())
            }
            "zarrs_pd" => Self::ZarrsPd(SyncChunkCachePartialDecoder::new_size_limit(
                per_shard * n,
                Some(per_shard),
            )),
            _ => unreachable!(),
        }
    }

    /// The byte range of subchunk `sub` of `shard`, as (offset, length).
    fn lookup(&self, ctx: &Ctx, shard: usize, sub: [u64; 2]) -> (u64, u64) {
        let range = match self {
            Self::HashMap(m) => {
                let key = &ctx.keys[shard];
                let found = m
                    .lock()
                    .unwrap()
                    .get(key)
                    .and_then(|l| l.get(&[][..]))
                    .cloned();
                let d = found.unwrap_or_else(|| {
                    let built = Arc::new(ctx.build(shard));
                    m.lock()
                        .unwrap()
                        .entry(key.clone())
                        .or_default()
                        .insert(Vec::new(), built.clone());
                    built
                });
                d.subchunk_byte_range(&sub).unwrap()
            }
            Self::Locator(l) => {
                let key = &ctx.keys[shard];
                l.locate(
                    key,
                    &[SHARD.try_into().unwrap(), SHARD.try_into().unwrap()],
                    &[sub[0] * SUB, sub[1] * SUB],
                    &|| Arc::new((ctx.store.clone(), key.clone())),
                    &CodecOptions::default(),
                    &Resources::default(),
                )
                .unwrap()
            }
            Self::ZarrsPd(c) => {
                let idx = [shard as u64 / SHARDS[1], shard as u64 % SHARDS[1]][..].into();
                let d = c
                    .try_get_or_insert_with(idx, &mut || {
                        let d: Arc<dyn SyncArrayPartialDecoderTraits> = Arc::new(ctx.build(shard));
                        Ok(d)
                    })
                    .unwrap();
                let any: &dyn Any = &*d;
                any.downcast_ref::<ShardDecoder>()
                    .expect("a sharding decoder")
                    .subchunk_byte_range(&sub)
                    .unwrap()
            }
        };
        let r = range.expect("subchunk written");
        (r.start(0), r.length(0))
    }
}

fn xorshift(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

fn env_or(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[allow(non_snake_case)]
    let (LOOKUPS, REPS) = (env_or("LOOKUPS", 200_000), env_or("REPS", 7));
    let dir = std::env::temp_dir().join("zarrs-spike-shard-index-cache");
    let _ = std::fs::remove_dir_all(&dir);
    let store = Arc::new(FilesystemStore::new(&dir)?);
    let array = ArrayBuilder::new(
        vec![SHARDS[0] * SHARD, SHARDS[1] * SHARD],
        vec![SHARD, SHARD],
        data_type::uint16(),
        0u16,
    )
    .subchunk_shape(vec![SUB, SUB])
    .build(store.clone(), "/a")?;
    array.store_metadata()?;
    let n = (SHARDS[0] * SHARDS[1]) as usize;
    let mut keys = Vec::with_capacity(n);
    for i in 0..SHARDS[0] {
        for j in 0..SHARDS[1] {
            let v: Vec<u16> = (0..SHARD * SHARD).map(|x| (x + i + j) as u16 | 1).collect();
            array.store_chunk(&[i, j], &v, &Resources::default())?;
            keys.push(array.chunk_key(&[i, j])?);
        }
    }

    let bound: Arc<CodecChainBound> = array.codecs().with_context(
        data_type::uint16(),
        Some(FillValue::from(0u16)),
        &CodecSpecificOptions::default(),
    )?;
    let sharding = bound
        .array_to_bytes_codec()
        .as_any()
        .downcast_ref::<ShardingCodecBound>()
        .expect("sharded")
        .clone();
    let ctx = Ctx {
        store: store as ReadableStorage,
        sharding,
        chain: bound,
        keys,
    };

    let one = ctx.build(0);
    let per_shard = SyncArrayPartialDecoderTraits::size_held(&one) as u64 + 256;
    println!(
        "{n} shards x {} subchunks; size_held per shard decoder {} B (+256 B struct estimate); unbounded total {:.1} KiB",
        (SHARD / SUB).pow(2),
        per_shard - 256,
        (per_shard * n as u64) as f64 / 1024.0
    );

    // Same answers from every arm.
    let arms = ["hashmap", "locator", "locator_small", "zarrs_pd"];
    for a in &arms[1..] {
        let (x, y) = (
            Arm::new("hashmap", &ctx, per_shard),
            Arm::new(a, &ctx, per_shard),
        );
        for s in 0..n {
            assert_eq!(
                x.lookup(&ctx, s, [s as u64 % 8, 3]),
                y.lookup(&ctx, s, [s as u64 % 8, 3])
            );
        }
    }

    let mut seed = Instant::now().elapsed().as_nanos() as u64
        ^ std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos() as u64
        | 1;
    let mut cold: HashMap<&str, Vec<f64>> = HashMap::new();
    let mut warm: HashMap<&str, Vec<f64>> = HashMap::new();
    eprintln!("answers agree across arms; timing");
    for rep in 0..REPS {
        let draws: Vec<(usize, [u64; 2])> = (0..LOOKUPS)
            .map(|_| {
                let r = xorshift(&mut seed);
                ((r % n as u64) as usize, [(r >> 20) % 8, (r >> 30) % 8])
            })
            .collect();
        for k in 0..arms.len() {
            let name = arms[(rep + k) % arms.len()];
            eprintln!("rep {rep} {name}");
            let arm = Arm::new(name, &ctx, per_shard);
            // Cold: every shard built once, in draw order.
            let t = Instant::now();
            for s in 0..n {
                std::hint::black_box(arm.lookup(&ctx, s, [0, 0]));
            }
            cold.entry(name)
                .or_default()
                .push(t.elapsed().as_nanos() as f64 / n as f64);
            let t = Instant::now();
            let mut sum = 0u64;
            for &(s, sub) in &draws {
                sum = sum.wrapping_add(arm.lookup(&ctx, s, sub).0);
            }
            std::hint::black_box(sum);
            warm.entry(name)
                .or_default()
                .push(t.elapsed().as_nanos() as f64 / LOOKUPS as f64);
        }
    }
    let stat = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        (v[v.len() / 2], v[0], v[v.len() - 1])
    };
    println!("{REPS} reps, A/B order rotated per rep; ns per lookup, median [min, max]");
    println!(
        "{:<12} {:>28} {:>28}",
        "arm", "cold (build every shard)", "warm (random lookups)"
    );
    for a in arms {
        let (cm, c0, c1) = stat(cold.get_mut(a).unwrap());
        let (wm, w0, w1) = stat(warm.get_mut(a).unwrap());
        println!("{a:<12} {cm:>10.0} [{c0:>6.0}, {c1:>6.0}] {wm:>10.1} [{w0:>6.1}, {w1:>6.1}]");
    }
    Ok(())
}
