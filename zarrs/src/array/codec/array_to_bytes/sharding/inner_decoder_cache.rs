//! Share inner decoders that materialize an entire subchunk for a partial read.

use super::CodecChain;
use std::sync::{Arc, OnceLock};

use quick_cache::{
    Weighter,
    sync::{Cache, GuardResult},
};

// Experimental retention target per shard decoder, excluding in-flight reads.
const RETAINED_BYTES: u64 = 64 << 20;

// The offset and shape are fixed by the shard index. Never reuse data decoded
// under a different checksum policy.
type Key = (usize, bool);
type Decoders<D> = Cache<Key, D, DecoderBytes>;

#[derive(Clone)]
pub(super) struct DecoderBytes;

impl Weighter<Key, Arc<dyn zarrs_codec::ArrayPartialDecoderTraits>> for DecoderBytes {
    fn weight(&self, _: &Key, decoder: &Arc<dyn zarrs_codec::ArrayPartialDecoderTraits>) -> u64 {
        decoder.size_held().max(1) as u64
    }
}

#[cfg(feature = "async")]
impl Weighter<Key, Arc<dyn zarrs_codec::AsyncArrayPartialDecoderTraits>> for DecoderBytes {
    fn weight(
        &self,
        _: &Key,
        decoder: &Arc<dyn zarrs_codec::AsyncArrayPartialDecoderTraits>,
    ) -> u64 {
        decoder.size_held().max(1) as u64
    }
}

pub(super) struct InnerDecoderCache<D>(OnceLock<Decoders<D>>);

impl<D: Clone> InnerDecoderCache<D>
where
    DecoderBytes: Weighter<Key, D>,
{
    pub(super) const fn new() -> Self {
        Self(OnceLock::new())
    }

    pub(super) fn size_held(&self) -> usize {
        self.0.get().map_or(0, |cache| {
            usize::try_from(cache.weight()).unwrap_or(usize::MAX)
        })
    }

    pub(super) fn for_read(&self, codecs: &CodecChain) -> Option<&Decoders<D>> {
        // Passthrough and partial codecs can already read just the requested bytes.
        codecs
            .bytes_to_bytes_codecs()
            .iter()
            .any(|codec| !codec.partial_decoder_capability().partial_decode)
            .then(|| {
                self.0
                    .get_or_init(|| Cache::with_weighter(1, RETAINED_BYTES, DecoderBytes))
            })
    }
}

pub(super) fn get_or_decode<E>(
    cache: &Decoders<Arc<dyn zarrs_codec::ArrayPartialDecoderTraits>>,
    key: Key,
    create: impl FnOnce() -> Result<Arc<dyn zarrs_codec::ArrayPartialDecoderTraits>, E>,
) -> Result<Arc<dyn zarrs_codec::ArrayPartialDecoderTraits>, E> {
    // As in the chunk cache, bound waits on Rayon. A nested job may be
    // waiting for an initialisation lower on the same worker's stack.
    let timeout = rayon::current_thread_index().map(|_| std::time::Duration::from_secs(1));
    match cache.get_value_or_guard(&key, timeout) {
        GuardResult::Value(value) => Ok(value),
        GuardResult::Guard(guard) => {
            let value = create()?;
            let _ = guard.insert(value.clone());
            Ok(value)
        }
        GuardResult::Timeout => create(),
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn nested_rayon_miss_can_decode_uncached() {
    let cache = Cache::with_weighter(1, RETAINED_BYTES, DecoderBytes);
    let key = (0, false);
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            let GuardResult::Guard(_pending) = cache.get_value_or_guard(&key, None) else {
                panic!("expected an empty cache");
            };
            // The outer job cannot finish the initialisation until this one returns.
            let result = get_or_decode(&cache, key, || Err("uncached"));
            assert_eq!(result.err(), Some("uncached"));
        });
    assert!(cache.get(&key).is_none());
}
