use std::num::NonZeroU64;
use std::sync::Arc;

use zarrs_codec::{CodecError, CodecOptions, Resources, SyncBytesPartialDecoderTraits};
use zarrs_storage::StoreKey;
use zarrs_storage::byte_range::ByteRange;

use super::{ShardingCodecBound, ShardingPartialDecoder};
use crate::array::{ChunkShape, CodecChainBound};
use zarrs_codec::ByteIntervalPartialDecoder;
use zarrs_codec::SyncArrayPartialDecoderTraits as _;

type LevelDecoder = ShardingPartialDecoder<dyn SyncBytesPartialDecoderTraits>;
/// A store key and the subchunk path to a sharding level (empty for the outermost level).
type LevelKey = (StoreKey, Vec<u64>);

/// A borrowed [`LevelKey`], hashed the same way.
#[derive(Hash)]
struct LevelKeyRef<'a>(&'a StoreKey, &'a [u64]);

impl quick_cache::Equivalent<LevelKey> for LevelKeyRef<'_> {
    fn equivalent(&self, key: &LevelKey) -> bool {
        *self.0 == key.0 && *self.1 == *key.1
    }
}

#[derive(Clone)]
struct SizeHeld;

impl quick_cache::Weighter<LevelKey, Arc<LevelDecoder>> for SizeHeld {
    fn weight(&self, key: &LevelKey, decoder: &Arc<LevelDecoder>) -> u64 {
        let held = decoder.size_held() + key.0.as_str().len() + key.1.len() * size_of::<u64>();
        u64::try_from(held).unwrap_or(u64::MAX).max(1)
    }
}

/// Where the innermost subchunks of a (possibly nested) sharded chunk are in its store value, with
/// the decoded shard indexes kept in a cache bounded in bytes.
///
/// The levels are the `sharding_indexed` codecs from the outermost inward, stopping at a level with
/// an array-to-array or bytes-to-bytes codec beside it: such a level's whole chunk is innermost.
///
/// The cache assumes the store values do not change; call [`invalidate`](Self::invalidate) after a
/// write.
pub struct SubchunkLocator {
    levels: Vec<ShardingCodecBound>,
    inner_codecs: Arc<CodecChainBound>,
    cache: quick_cache::sync::Cache<LevelKey, Arc<LevelDecoder>, SizeHeld>,
}

impl SubchunkLocator {
    /// A locator for `codecs`, or `None` if its array-to-bytes codec is not a bare `sharding_indexed`
    /// codec. The cache holds at most `capacity_bytes` of decoded shard indexes.
    #[must_use]
    pub fn new(codecs: &Arc<CodecChainBound>, capacity_bytes: u64) -> Option<Self> {
        let mut levels = Vec::new();
        let mut current = codecs.clone();
        while let Some(sharding) = current
            .array_to_bytes_codec()
            .as_any()
            .downcast_ref::<ShardingCodecBound>()
        {
            if !current.array_to_array_codecs().is_empty()
                || !current.bytes_to_bytes_codecs().is_empty()
            {
                break;
            }
            levels.push(sharding.clone());
            current = sharding.inner_codecs().clone();
        }
        if levels.is_empty() {
            return None;
        }
        // At least one entry per KiB of capacity is an over-estimate of the entry count.
        let estimated_items = usize::try_from(capacity_bytes / 1024)
            .unwrap_or(usize::MAX)
            .max(16);
        Some(Self {
            levels,
            inner_codecs: current,
            cache: quick_cache::sync::Cache::with_weighter(
                estimated_items,
                capacity_bytes,
                SizeHeld,
            ),
        })
    }

    /// The shape of an innermost subchunk.
    #[must_use]
    pub fn subchunk_shape(&self) -> &ChunkShape {
        // `new` refuses a chain without a sharding level.
        self.levels[self.levels.len() - 1].subchunk_shape()
    }

    /// The codecs that decode an innermost subchunk.
    #[must_use]
    pub fn inner_codecs(&self) -> &Arc<CodecChainBound> {
        &self.inner_codecs
    }

    /// The bytes the cache holds.
    #[must_use]
    pub fn cached_bytes(&self) -> u64 {
        self.cache.weight()
    }

    /// Whether the outermost index of `key` is cached, without reading or reordering anything.
    #[must_use]
    pub fn contains(&self, key: &StoreKey) -> bool {
        self.cache.contains_key(&LevelKeyRef(key, &[]))
    }

    /// Drop what the cache holds for `key`, at every level.
    pub fn invalidate(&self, key: &StoreKey) {
        let held: Vec<LevelKey> = self
            .cache
            .iter()
            .filter(|((k, _), _)| k == key)
            .map(|(k, _)| k)
            .collect();
        for k in held {
            self.cache.remove(&k);
        }
    }

    /// The byte range, in the store value `key`, of the innermost subchunk holding the element at
    /// `position` (relative to the shard of shape `shard_shape`), or `None` if any level says it is
    /// absent. `input` opens the store value; it is called only when the outermost index is not
    /// cached.
    ///
    /// # Errors
    /// Returns a [`CodecError`] if an index cannot be read or decoded, or `position` is outside the shard.
    pub fn locate(
        &self,
        key: &StoreKey,
        shard_shape: &[NonZeroU64],
        position: &[u64],
        input: &dyn Fn() -> Arc<dyn SyncBytesPartialDecoderTraits>,
        options: &CodecOptions,
        resources: &Resources,
    ) -> Result<Option<ByteRange>, CodecError> {
        let mut shape: &[NonZeroU64] = shard_shape;
        let mut offset: Vec<u64> = position.to_vec();
        // (offset, length) in the store value of the level being descended into.
        let mut extent: Option<(u64, u64)> = None;
        // The grid indices of every level so far; a level's cache key is the prefix before its own.
        let mut path: Vec<u64> = Vec::with_capacity(self.levels.len() * offset.len());
        for (depth, level) in self.levels.iter().enumerate() {
            let sub = level.subchunk_shape();
            if sub.len() != shape.len() || sub.len() != offset.len() {
                return Err(CodecError::Other(format!(
                    "{key}: level {depth} has {} axes against a shard of {} and a position of {}",
                    sub.len(),
                    shape.len(),
                    offset.len()
                )));
            }
            let prefix = path.len();
            for (o, s) in offset.iter_mut().zip(sub.iter()) {
                path.push(*o / s.get());
                *o %= s.get();
            }
            let (level_path, grid_index) = path.split_at(prefix);
            // Look up by reference so a hit does not clone the key.
            let decoder = match self.cache.get(&LevelKeyRef(key, level_path)) {
                Some(decoder) => decoder,
                None => {
                    self.cache
                        .get_or_insert_with(&(key.clone(), level_path.to_vec()), || {
                            let source = input();
                            let source: Arc<dyn SyncBytesPartialDecoderTraits> = match extent {
                                None => source,
                                Some((base, len)) => {
                                    Arc::new(ByteIntervalPartialDecoder::new(source, base, len))
                                }
                            };
                            ShardingPartialDecoder::new(
                                source,
                                shape,
                                sub.clone(),
                                level.inner_codecs().clone(),
                                level.index_codecs(),
                                level.index_location(),
                                options,
                                resources,
                                level.options().clone(),
                            )
                            .map(Arc::new)
                        })?
                }
            };
            let Some(range) = decoder.subchunk_byte_range(grid_index)? else {
                return Ok(None);
            };
            let base = extent.map_or(0, |(base, _)| base);
            extent = Some((base + range.start(0), range.length(0)));
            shape = sub;
        }
        Ok(extent.map(|(start, length)| ByteRange::FromStart(start, Some(length))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::{ArrayBuilder, ArraySubset, CodecSpecificOptions, data_type};
    use crate::storage::store::MemoryStore;
    use crate::storage::{StorageHandle, SyncReadableStorageTraits};

    /// A borrowed key must hash like the owned one, or every lookup misses into the slow path.
    #[test]
    fn level_key_ref_hashes_like_level_key() {
        use std::hash::BuildHasher;
        let hasher = quick_cache::DefaultHashBuilder::default();
        let key: StoreKey = "a/c/0/1".try_into().unwrap();
        let owned: LevelKey = (key.clone(), vec![3, 4]);
        assert_eq!(
            hasher.hash_one(&owned),
            hasher.hash_one(LevelKeyRef(&key, &[3, 4]))
        );
    }

    /// Every subchunk's located bytes decode to the subchunk the array reads, through two levels.
    #[test]
    fn locate_nested_subchunks() {
        let store = Arc::new(MemoryStore::new());
        let inner = crate::array::codec::array_to_bytes::sharding::ShardingCodecBuilder::new(
            vec![NonZeroU64::new(2).unwrap(); 2],
            &data_type::uint16(),
        )
        .build_arc();
        let array = ArrayBuilder::new(vec![16, 16], vec![8, 8], data_type::uint16(), 0u16)
            .array_to_bytes_codec(
                crate::array::codec::array_to_bytes::sharding::ShardingCodecBuilder::new(
                    vec![NonZeroU64::new(4).unwrap(); 2],
                    &data_type::uint16(),
                )
                .array_to_bytes_codec(inner)
                .build_arc(),
            )
            .build(store.clone(), "/a")
            .unwrap();
        let data: Vec<u16> = (0..256).map(|x| x + 1).collect();
        array
            .store_array_subset(&array.subset_all(), &data, &Resources::default())
            .unwrap();

        let bound = array
            .codecs()
            .with_context(
                data_type::uint16(),
                Some(crate::array::FillValue::from(0u16)),
                &CodecSpecificOptions::default(),
            )
            .unwrap();
        let locator = SubchunkLocator::new(&bound, 1 << 20).unwrap();
        assert_eq!(locator.levels.len(), 2);
        let shard_shape = [NonZeroU64::new(8).unwrap(); 2];
        let store_dyn: Arc<dyn SyncReadableStorageTraits> = store.clone();
        for (si, sj) in [(0u64, 0u64), (1, 1)] {
            let key = array.chunk_key(&[si, sj]).unwrap();
            for i in (0..8).step_by(2) {
                for j in (0..8).step_by(2) {
                    let range = locator
                        .locate(
                            &key,
                            &shard_shape,
                            &[i, j],
                            &|| Arc::new((StorageHandle::new(store_dyn.clone()), key.clone())),
                            &CodecOptions::default(),
                            &Resources::default(),
                        )
                        .unwrap()
                        .unwrap();
                    let bytes = store_dyn.get_partial(&key, range).unwrap().unwrap();
                    let expect: Vec<u16> = array
                        .retrieve_array_subset(
                            &ArraySubset::new_with_ranges(&[
                                si * 8 + i..si * 8 + i + 2,
                                sj * 8 + j..sj * 8 + j + 2,
                            ]),
                            &Resources::default(),
                        )
                        .unwrap();
                    let got: Vec<u16> = bytes
                        .chunks_exact(2)
                        .map(|b| u16::from_le_bytes([b[0], b[1]]))
                        .collect();
                    assert_eq!(got, expect);
                }
            }
        }
        // Two shards, each an outer index and four inner indexes.
        assert_eq!(locator.cache.len(), 2 * (1 + 4));
        assert!(locator.contains(&array.chunk_key(&[0, 0]).unwrap()));
        locator.invalidate(&array.chunk_key(&[0, 0]).unwrap());
        assert_eq!(locator.cache.len(), 5);
        assert!(!locator.contains(&array.chunk_key(&[0, 0]).unwrap()));
    }
}
