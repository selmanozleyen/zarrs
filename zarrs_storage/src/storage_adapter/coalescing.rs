//! A storage adapter that merges nearby byte ranges into fewer, larger reads.

use std::sync::Arc;

#[cfg(feature = "async")]
use crate::async_prelude::*;
use crate::sync_prelude::*;

/// Merges nearby byte ranges of each `get_partial_many` call into fewer, larger reads.
///
/// The bounded byte ranges of a call are sorted by offset. A range is read together with the
/// ranges before it if it starts at most `max_gap_bytes` after their read ends, and the read
/// stays at most `max_coalesced_bytes` long. Each requested range is then sliced out of its read
/// without a copy, so it keeps that whole read in memory until it is dropped.
///
/// The gap trades bytes for requests: `0` merges only touching or overlapping ranges. A good gap
/// depends on the store: small on a local SSD, larger on a spinning disk or an object store.
/// zarr-python merges the reads of a shard by the same rules, with a gap of 1 MiB and at most
/// 16 MiB per read by default.
///
/// Ranges with no length ([`ByteRange::FromStart`] with [`None`], and [`ByteRange::Suffix`]) are
/// read on their own.
///
/// ### Example
/// ```rust
/// # use std::sync::Arc;
/// # use zarrs_storage::store::MemoryStore;
/// # use zarrs_storage::storage_adapter::coalescing::CoalescingStorageAdapter;
/// let store = Arc::new(MemoryStore::new());
/// let store = Arc::new(CoalescingStorageAdapter::new(store, 1 << 20, 16 << 20));
/// ```
#[derive(Debug)]
pub struct CoalescingStorageAdapter<TStorage: ?Sized> {
    storage: Arc<TStorage>,
    max_gap_bytes: u64,
    max_coalesced_bytes: u64,
}

impl<TStorage: ?Sized> CoalescingStorageAdapter<TStorage> {
    /// Create a new coalescing storage adapter.
    ///
    /// Byte ranges at most `max_gap_bytes` apart are read together, in reads of at most
    /// `max_coalesced_bytes`.
    #[must_use]
    pub fn new(storage: Arc<TStorage>, max_gap_bytes: u64, max_coalesced_bytes: u64) -> Self {
        Self {
            storage,
            max_gap_bytes,
            max_coalesced_bytes,
        }
    }

    /// The largest gap, in bytes, between byte ranges that are read together.
    #[must_use]
    pub fn max_gap_bytes(&self) -> u64 {
        self.max_gap_bytes
    }

    /// The largest read, in bytes, that byte ranges are merged into.
    #[must_use]
    pub fn max_coalesced_bytes(&self) -> u64 {
        self.max_coalesced_bytes
    }

    /// The reads for `ranges`, and where each range is in them.
    fn plan(&self, ranges: &[ByteRange]) -> (Vec<ByteRange>, Vec<Slot>) {
        plan(ranges, self.max_gap_bytes, self.max_coalesced_bytes)
    }
}

/// Where a requested byte range is in the reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Slot {
    /// `len` bytes at `start` of read `read`.
    Slice {
        read: usize,
        start: usize,
        len: usize,
    },
    /// All of read `read`.
    Whole { read: usize },
}

/// The reads for `ranges`, and where each range is in them.
fn plan(ranges: &[ByteRange], max_gap: u64, max_coalesced: u64) -> (Vec<ByteRange>, Vec<Slot>) {
    let mut reads = Vec::new();
    let mut slots = vec![Slot::Whole { read: 0 }; ranges.len()];
    // (start, end, index in `ranges`) of each bounded range
    let mut bounded = Vec::with_capacity(ranges.len());
    for (i, range) in ranges.iter().enumerate() {
        if let ByteRange::FromStart(offset, Some(length)) = *range {
            bounded.push((offset, offset.saturating_add(length), i));
        } else {
            slots[i] = Slot::Whole { read: reads.len() };
            reads.push(*range);
        }
    }
    bounded.sort_unstable();

    let mut first = 0; // the first range of the current read, in `bounded`
    let mut end: u64 = 0; // where the current read ends
    for (k, &(start, range_end, _)) in bounded.iter().enumerate() {
        let read_start = bounded[first].0;
        if k > first
            && (start > end.saturating_add(max_gap)
                || range_end.max(end) - read_start > max_coalesced)
        {
            push_read(&mut reads, &mut slots, &bounded[first..k], end);
            first = k;
        }
        end = if k == first {
            range_end
        } else {
            end.max(range_end)
        };
    }
    if first < bounded.len() {
        push_read(&mut reads, &mut slots, &bounded[first..], end);
    }
    (reads, slots)
}

/// Add the read of `members` up to `end`, and where each member is in it.
fn push_read(
    reads: &mut Vec<ByteRange>,
    slots: &mut [Slot],
    members: &[(u64, u64, usize)],
    end: u64,
) {
    let read = reads.len();
    let start = members[0].0;
    reads.push(ByteRange::FromStart(start, Some(end - start)));
    for &(range_start, range_end, i) in members {
        // Bytes this long are in memory once read, so the casts do not truncate.
        #[allow(clippy::cast_possible_truncation)]
        let slot = Slot::Slice {
            read,
            start: (range_start - start) as usize,
            len: (range_end - range_start) as usize,
        };
        slots[i] = slot;
    }
}

/// Each requested byte range, sliced out of `reads`.
fn slice(reads: &[Bytes], slots: &[Slot]) -> Vec<Result<Bytes, StorageError>> {
    slots
        .iter()
        .map(|slot| match *slot {
            Slot::Whole { read } => Ok(reads[read].clone()),
            Slot::Slice { read, start, len } => {
                let bytes = &reads[read];
                if start + len > bytes.len() {
                    return Err(StorageError::Other(format!(
                        "a merged read returned {} bytes, short of the {} its byte ranges need",
                        bytes.len(),
                        start + len
                    )));
                }
                Ok(bytes.slice(start..start + len))
            }
        })
        .collect()
}

impl<TStorage: ?Sized + SyncReadableStorageTraits> SyncReadableStorageTraits
    for CoalescingStorageAdapter<TStorage>
{
    fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        self.storage.get(key)
    }

    fn get_partial(
        &self,
        key: &StoreKey,
        byte_range: ByteRange,
    ) -> Result<MaybeBytes, StorageError> {
        self.storage.get_partial(key, byte_range)
    }

    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<SyncMaybePartialValues<'a>, StorageError> {
        let ranges: Vec<ByteRange> = byte_ranges.collect();
        let (reads, slots) = self.plan(&ranges);
        if reads.len() == ranges.len() {
            // Nothing to merge
            return self
                .storage
                .get_partial_many(key, Box::new(ranges.into_iter()));
        }
        let Some(PartialValues { values, size }) = self
            .storage
            .get_partial_many(key, Box::new(reads.into_iter()))?
        else {
            return Ok(None);
        };
        let reads = values.collect::<Result<Vec<Bytes>, _>>()?;
        Ok(Some(PartialValues {
            values: Box::new(slice(&reads, &slots).into_iter()),
            size,
        }))
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.storage.size_key(key)
    }

    fn supports_get_partial(&self) -> bool {
        self.storage.supports_get_partial()
    }
}

impl<TStorage: ?Sized + SyncListableStorageTraits> SyncListableStorageTraits
    for CoalescingStorageAdapter<TStorage>
{
    fn list(&self) -> Result<StoreKeys, StorageError> {
        self.storage.list()
    }

    fn list_prefix(&self, prefix: &StorePrefix) -> Result<StoreKeys, StorageError> {
        self.storage.list_prefix(prefix)
    }

    fn list_dir(&self, prefix: &StorePrefix) -> Result<StoreKeysPrefixes, StorageError> {
        self.storage.list_dir(prefix)
    }

    fn size(&self) -> Result<u64, StorageError> {
        self.storage.size()
    }

    fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError> {
        self.storage.size_prefix(prefix)
    }
}

impl<TStorage: ?Sized + SyncWritableStorageTraits> SyncWritableStorageTraits
    for CoalescingStorageAdapter<TStorage>
{
    fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        self.storage.set(key, value)
    }

    fn set_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        self.storage.set_partial_many(key, offset_values)
    }

    fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        self.storage.erase(key)
    }

    fn erase_many(&self, keys: &[StoreKey]) -> Result<(), StorageError> {
        self.storage.erase_many(keys)
    }

    fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
        self.storage.erase_prefix(prefix)
    }

    fn flush(&self) -> Result<(), StorageError> {
        self.storage.flush()
    }

    fn supports_set_partial(&self) -> bool {
        self.storage.supports_set_partial()
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<TStorage: ?Sized + AsyncReadableStorageTraits> AsyncReadableStorageTraits
    for CoalescingStorageAdapter<TStorage>
{
    async fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        self.storage.get(key).await
    }

    async fn get_partial(
        &self,
        key: &StoreKey,
        byte_range: ByteRange,
    ) -> Result<MaybeBytes, StorageError> {
        self.storage.get_partial(key, byte_range).await
    }

    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybePartialValues<'a>, StorageError> {
        use futures::{stream, TryStreamExt};

        let ranges: Vec<ByteRange> = byte_ranges.collect();
        let (reads, slots) = self.plan(&ranges);
        if reads.len() == ranges.len() {
            // Nothing to merge
            return self
                .storage
                .get_partial_many(key, Box::new(ranges.into_iter()))
                .await;
        }
        let Some(PartialValues { values, size }) = self
            .storage
            .get_partial_many(key, Box::new(reads.into_iter()))
            .await?
        else {
            return Ok(None);
        };
        let reads: Vec<Bytes> = values.try_collect().await?;
        Ok(Some(PartialValues {
            values: Box::pin(stream::iter(slice(&reads, &slots))),
            size,
        }))
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.storage.size_key(key).await
    }

    fn supports_get_partial(&self) -> bool {
        self.storage.supports_get_partial()
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<TStorage: ?Sized + AsyncListableStorageTraits> AsyncListableStorageTraits
    for CoalescingStorageAdapter<TStorage>
{
    async fn list(&self) -> Result<StoreKeys, StorageError> {
        self.storage.list().await
    }

    async fn list_prefix(&self, prefix: &StorePrefix) -> Result<StoreKeys, StorageError> {
        self.storage.list_prefix(prefix).await
    }

    async fn list_dir(&self, prefix: &StorePrefix) -> Result<StoreKeysPrefixes, StorageError> {
        self.storage.list_dir(prefix).await
    }

    async fn size(&self) -> Result<u64, StorageError> {
        self.storage.size().await
    }

    async fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError> {
        self.storage.size_prefix(prefix).await
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<TStorage: ?Sized + AsyncWritableStorageTraits> AsyncWritableStorageTraits
    for CoalescingStorageAdapter<TStorage>
{
    async fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError> {
        self.storage.set(key, value).await
    }

    async fn set_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        self.storage.set_partial_many(key, offset_values).await
    }

    async fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        self.storage.erase(key).await
    }

    async fn erase_many(&self, keys: &[StoreKey]) -> Result<(), StorageError> {
        self.storage.erase_many(keys).await
    }

    async fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
        self.storage.erase_prefix(prefix).await
    }

    async fn flush(&self) -> Result<(), StorageError> {
        self.storage.flush().await
    }

    fn supports_set_partial(&self) -> bool {
        self.storage.supports_set_partial()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;
    use crate::store::MemoryStore;
    use crate::store_test;

    fn r(offset: u64, length: u64) -> ByteRange {
        ByteRange::FromStart(offset, Some(length))
    }

    fn s(read: usize, start: usize, len: usize) -> Slot {
        Slot::Slice { read, start, len }
    }

    #[test]
    fn plan_merges_within_the_gap() {
        // Unsorted, a 4-byte gap, a 10-byte gap, an overlap and a suffix
        let ranges = [r(20, 4), r(0, 4), r(8, 4), r(10, 4), ByteRange::Suffix(3)];
        let (reads, slots) = plan(&ranges, 4, u64::MAX);
        assert_eq!(reads, [ByteRange::Suffix(3), r(0, 14), r(20, 4)]);
        assert_eq!(
            slots,
            [
                s(2, 0, 4),
                s(1, 0, 4),
                s(1, 8, 4),
                s(1, 10, 4),
                Slot::Whole { read: 0 }
            ]
        );
        assert_eq!(
            plan(&ranges, 0, u64::MAX).0,
            [ByteRange::Suffix(3), r(0, 4), r(8, 6), r(20, 4)]
        );
        assert_eq!(
            plan(&ranges, u64::MAX, u64::MAX).0,
            [ByteRange::Suffix(3), r(0, 24)]
        );
    }

    #[test]
    fn plan_measures_the_gap_from_the_end_of_the_read() {
        // The second range ends before the first, so the gap to the third is from 100
        let ranges = [r(0, 100), r(10, 2), r(102, 4)];
        assert_eq!(plan(&ranges, 2, u64::MAX).0, [r(0, 106)]);
        let ranges = [r(0, 100), r(10, 2), r(103, 4)];
        assert_eq!(plan(&ranges, 2, u64::MAX).0, [r(0, 100), r(103, 4)]);
    }

    #[test]
    fn plan_limits_the_read_size() {
        let ranges = [r(0, 4), r(4, 4), r(8, 4), r(12, 4)];
        assert_eq!(plan(&ranges, 0, 8).0, [r(0, 8), r(8, 8)]);
        // A range longer than the limit is read on its own
        let ranges = [r(0, 4), r(4, 20), r(24, 4)];
        assert_eq!(plan(&ranges, 0, 8).0, ranges);
        // Ranges with no length are never merged
        let ranges = [r(0, 4), ByteRange::FromStart(4, None), r(8, 4)];
        assert_eq!(
            plan(&ranges, 0, u64::MAX).0,
            [ByteRange::FromStart(4, None), r(0, 4), r(8, 4)]
        );
    }

    #[ambisync::test(
        sync(fns("async_{}"), types("Async{} => Sync{}")),
        async(feature = "async")
    )]
    async fn async_reads_match_the_store() {
        let store = Arc::new(MemoryStore::new());
        let key = StoreKey::new("a").unwrap();
        let value: Vec<u8> = (0..=255).collect();
        AsyncWritableStorageTraits::set(&*store, &key, CowBytes::from(value.clone()))
            .await
            .unwrap();
        let metrics = Arc::new(PerformanceMetricsStorageAdapter::new(store));

        let ranges = [
            r(200, 10),
            r(0, 16),
            r(32, 16),
            r(40, 2),
            ByteRange::Suffix(5),
        ];
        let expected = [
            &value[200..210],
            &value[0..16],
            &value[32..48],
            &value[40..42],
            &value[251..],
        ];
        for (max_gap, max_coalesced, reads) in [
            (0, u64::MAX, 4),
            (16, u64::MAX, 3),
            (u64::MAX, u64::MAX, 2),
            (u64::MAX, 48, 3),
        ] {
            metrics.reset();
            let adapter = CoalescingStorageAdapter::new(metrics.clone(), max_gap, max_coalesced);
            let partial = AsyncReadableStorageTraits::get_partial_many(
                &adapter,
                &key,
                Box::new(ranges.into_iter()),
            )
            .await
            .unwrap()
            .unwrap();
            assert_eq!(partial.size, Some(256));
            let values: Vec<Bytes> = ambisync::alt!(
                sync => partial.values.collect::<Result<_, _>>(),
                async => futures::TryStreamExt::try_collect(partial.values).await
            )
            .unwrap();
            assert_eq!(values, expected, "gap {max_gap}, max {max_coalesced}");
            assert_eq!(metrics.reads(), reads, "gap {max_gap}, max {max_coalesced}");
        }

        let adapter = CoalescingStorageAdapter::new(metrics, u64::MAX, u64::MAX);
        let missing = AsyncReadableStorageTraits::get_partial_many(
            &adapter,
            &StoreKey::new("b").unwrap(),
            Box::new(ranges.into_iter()),
        )
        .await
        .unwrap();
        assert!(missing.is_none());
    }

    #[test]
    fn out_of_bounds_ranges_are_errors() {
        let store = Arc::new(MemoryStore::new());
        let key = StoreKey::new("a").unwrap();
        SyncWritableStorageTraits::set(&*store, &key, CowBytes::from(vec![0u8; 8])).unwrap();
        let adapter = CoalescingStorageAdapter::new(store, u64::MAX, u64::MAX);
        // The merged read of 0..10 fails, so the whole call fails
        let ranges = Box::new([r(0, 4), r(6, 4)].into_iter());
        assert!(SyncReadableStorageTraits::get_partial_many(&adapter, &key, ranges).is_err());
    }

    #[test]
    fn coalescing() {
        let store = Arc::new(MemoryStore::new());
        let store = Arc::new(CoalescingStorageAdapter::new(store, 1 << 20, 16 << 20));
        store_test::store_write(&store).unwrap();
        store_test::store_read(&store).unwrap();
        store_test::store_list(&store).unwrap();
        store_test::store_list_size(&store).unwrap();
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn async_coalescing() {
        let store = Arc::new(MemoryStore::new());
        let store = Arc::new(CoalescingStorageAdapter::new(store, 1 << 20, 16 << 20));
        store_test::async_store_write(&store).await.unwrap();
        store_test::async_store_read(&store).await.unwrap();
        store_test::async_store_list(&store).await.unwrap();
        store_test::async_store_list_size(&store).await.unwrap();
    }
}
