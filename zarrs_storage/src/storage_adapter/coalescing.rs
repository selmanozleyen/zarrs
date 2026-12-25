//! A storage adapter that merges nearby byte ranges into fewer, larger reads.

use std::sync::Arc;

#[cfg(feature = "async")]
use crate::async_prelude::*;
use crate::sync_prelude::*;

/// zarr-python's default largest gap, in bytes, between byte ranges that are read together.
pub const DEFAULT_MAX_GAP_BYTES: u64 = 1 << 20;

/// zarr-python's default largest read, in bytes, of merged byte ranges.
pub const DEFAULT_MAX_COALESCED_BYTES: u64 = 16 << 20;

/// Merges nearby byte ranges of each `get_partial_many` call into fewer, larger reads.
///
/// The bounded byte ranges of a call are sorted by offset. A range is read together with the
/// ranges before it if it starts at most `max_gap_bytes` after their read ends, and the read
/// stays at most `max_coalesced_bytes` long. These are the rules zarr-python merges the reads of
/// a shard by, and its defaults: a gap of 1 MiB and reads of at most 16 MiB. With
/// [`with_gaps_at_most_range_lengths`](Self::with_gaps_at_most_range_lengths), a gap must also be
/// no longer than the range after it.
///
/// Only the ranges of one call are merged, such as those of a partial decode of a chunk with the
/// `bytes` codec. zarrs reads each subchunk of a shard in its own call, so those are not merged.
///
/// The gap trades bytes for requests: `0` merges only touching or overlapping ranges. A good gap
/// depends on the store: about a page on a local file system, which reads whole pages anyway, and
/// larger on a spinning disk or an object store.
///
/// Each requested range is sliced out of its read without a copy, so it keeps that whole read in
/// memory until it is dropped: up to `max_coalesced_bytes`, or the range's own length if that is
/// longer. Copy a value that is kept for long, e.g. in a cache.
///
/// A range read on its own, including ranges with no length ([`ByteRange::FromStart`] with
/// [`None`], and [`ByteRange::Suffix`]) and ranges whose end overflows a [`u64`], comes back as
/// the inner store returns it. Ranges that share a read share its errors, and are errors if it
/// comes back shorter than they need.
///
/// ### Example
/// ```rust
/// # use std::sync::Arc;
/// # use zarrs_storage::store::MemoryStore;
/// # use zarrs_storage::storage_adapter::coalescing::CoalescingStorageAdapter;
/// let store = Arc::new(MemoryStore::new());
/// let store = Arc::new(CoalescingStorageAdapter::new(store).with_max_gap_bytes(4096));
/// ```
#[derive(Debug)]
pub struct CoalescingStorageAdapter<TStorage: ?Sized> {
    storage: Arc<TStorage>,
    max_gap_bytes: u64,
    max_coalesced_bytes: u64,
    gaps_at_most_range_lengths: bool,
}

impl<TStorage: ?Sized> CoalescingStorageAdapter<TStorage> {
    /// Create a new coalescing storage adapter with zarr-python's defaults: byte ranges at most
    /// 1 MiB apart are read together, in reads of at most 16 MiB.
    #[must_use]
    pub fn new(storage: Arc<TStorage>) -> Self {
        Self {
            storage,
            max_gap_bytes: DEFAULT_MAX_GAP_BYTES,
            max_coalesced_bytes: DEFAULT_MAX_COALESCED_BYTES,
            gaps_at_most_range_lengths: false,
        }
    }

    /// Set the largest gap, in bytes, between byte ranges that are read together.
    #[must_use]
    pub fn with_max_gap_bytes(mut self, max_gap_bytes: u64) -> Self {
        self.max_gap_bytes = max_gap_bytes;
        self
    }

    /// Set the largest read, in bytes, of merged byte ranges.
    ///
    /// A range longer than this is read on its own. It is also the most that a returned range
    /// keeps in memory beyond its own bytes.
    #[must_use]
    pub fn with_max_coalesced_bytes(mut self, max_coalesced_bytes: u64) -> Self {
        self.max_coalesced_bytes = max_coalesced_bytes;
        self
    }

    /// Set whether a gap must also be no longer than the range after it, so that a merged read
    /// is at most twice as long as the ranges it holds. Off by default, which matches zarr-python.
    ///
    /// Short ranges far apart are then read on their own, e.g. a column of a chunk stored by row.
    #[must_use]
    pub fn with_gaps_at_most_range_lengths(mut self, gaps_at_most_range_lengths: bool) -> Self {
        self.gaps_at_most_range_lengths = gaps_at_most_range_lengths;
        self
    }

    /// The largest gap, in bytes, between byte ranges that are read together.
    #[must_use]
    pub fn max_gap_bytes(&self) -> u64 {
        self.max_gap_bytes
    }

    /// The largest read, in bytes, of merged byte ranges.
    #[must_use]
    pub fn max_coalesced_bytes(&self) -> u64 {
        self.max_coalesced_bytes
    }

    /// Whether a gap must also be no longer than the range after it.
    #[must_use]
    pub fn gaps_at_most_range_lengths(&self) -> bool {
        self.gaps_at_most_range_lengths
    }

    /// The reads for `ranges`, and where each range is in them.
    fn plan(&self, ranges: &[ByteRange]) -> (Vec<ByteRange>, Vec<Slot>) {
        plan(
            ranges,
            self.max_gap_bytes,
            self.max_coalesced_bytes,
            self.gaps_at_most_range_lengths,
        )
    }
}

/// Where a requested byte range is in the reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Slot {
    /// `len` bytes at `start` of read `read`, which other ranges share.
    Slice { read: usize, start: u64, len: u64 },
    /// All of read `read`, which no other range shares.
    Whole { read: usize },
}

/// The reads for `ranges`, and where each range is in them.
fn plan(
    ranges: &[ByteRange],
    max_gap: u64,
    max_coalesced: u64,
    gaps_at_most_range_lengths: bool,
) -> (Vec<ByteRange>, Vec<Slot>) {
    let mut reads = Vec::new();
    // Every slot is set below
    let mut slots = vec![Slot::Whole { read: 0 }; ranges.len()];
    // (start, end, index in `ranges`) of each bounded range
    let mut bounded = Vec::with_capacity(ranges.len());
    for (i, range) in ranges.iter().enumerate() {
        let bounds = match *range {
            ByteRange::FromStart(offset, Some(length)) => {
                offset.checked_add(length).map(|end| (offset, end))
            }
            _ => None,
        };
        if let Some((start, end)) = bounds {
            bounded.push((start, end, i));
        } else {
            slots[i] = Slot::Whole { read: reads.len() };
            reads.push(*range);
        }
    }
    // By offset alone and stable, as zarr-python sorts
    bounded.sort_by_key(|&(start, _, _)| start);

    let mut first = 0; // the first range of the current read, in `bounded`
    let mut end: u64 = 0; // where the current read ends
    for (k, &(start, range_end, _)) in bounded.iter().enumerate() {
        let read_start = bounded[first].0;
        let gap = if gaps_at_most_range_lengths {
            max_gap.min(range_end - start)
        } else {
            max_gap
        };
        if k > first
            && (start > end.saturating_add(gap) || range_end.max(end) - read_start > max_coalesced)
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
    if let [(_, _, i)] = *members {
        // Read as asked
        slots[i] = Slot::Whole { read };
        return;
    }
    for &(range_start, range_end, i) in members {
        slots[i] = Slot::Slice {
            read,
            start: range_start - start,
            len: range_end - range_start,
        };
    }
}

/// Each requested byte range, sliced out of `reads`, the values of the planned reads.
///
/// Returns an error if the store returned another number of values than reads planned.
fn slice(
    reads: &[Result<Bytes, StorageError>],
    planned: usize,
    slots: &[Slot],
) -> Result<Vec<Result<Bytes, StorageError>>, StorageError> {
    if reads.len() != planned {
        return Err(StorageError::Other(format!(
            "expected {planned} values from the store, got {}",
            reads.len()
        )));
    }
    Ok(slots
        .iter()
        .map(|slot| match *slot {
            Slot::Whole { read } => reads[read].clone(),
            Slot::Slice { read, start, len } => {
                let bytes = reads[read].as_ref().map_err(Clone::clone)?;
                // In `u64`, so that a short read cannot wrap on a 32-bit target
                let end = start + len;
                if end > bytes.len() as u64 {
                    return Err(StorageError::Other(format!(
                        "a merged read returned {} bytes, short of the {end} its byte ranges need",
                        bytes.len(),
                    )));
                }
                // Both are at most `bytes.len()`, so they fit in `usize`
                #[allow(clippy::cast_possible_truncation)]
                Ok(bytes.slice(start as usize..end as usize))
            }
        })
        .collect())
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
        let planned = reads.len();
        let Some(PartialValues { values, size }) = self
            .storage
            .get_partial_many(key, Box::new(reads.into_iter()))?
        else {
            return Ok(None);
        };
        let reads: Vec<Result<Bytes, StorageError>> = values.collect();
        Ok(Some(PartialValues {
            values: Box::new(slice(&reads, planned, &slots)?.into_iter()),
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
        use futures::{stream, StreamExt};

        let ranges: Vec<ByteRange> = byte_ranges.collect();
        let (reads, slots) = self.plan(&ranges);
        if reads.len() == ranges.len() {
            // Nothing to merge
            return self
                .storage
                .get_partial_many(key, Box::new(ranges.into_iter()))
                .await;
        }
        let planned = reads.len();
        let Some(PartialValues { values, size }) = self
            .storage
            .get_partial_many(key, Box::new(reads.into_iter()))
            .await?
        else {
            return Ok(None);
        };
        let reads: Vec<Result<Bytes, StorageError>> = values.collect().await;
        Ok(Some(PartialValues {
            values: Box::pin(stream::iter(slice(&reads, planned, &slots)?)),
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

    fn s(read: usize, start: u64, len: u64) -> Slot {
        Slot::Slice { read, start, len }
    }

    #[test]
    fn plan_merges_within_the_gap() {
        // Unsorted, a 4-byte gap, an overlap, a 6-byte gap and a suffix
        let ranges = [r(20, 4), r(0, 4), r(8, 4), r(10, 4), ByteRange::Suffix(3)];
        let (reads, slots) = plan(&ranges, 4, u64::MAX, false);
        assert_eq!(reads, [ByteRange::Suffix(3), r(0, 14), r(20, 4)]);
        assert_eq!(
            slots,
            [
                Slot::Whole { read: 2 },
                s(1, 0, 4),
                s(1, 8, 4),
                s(1, 10, 4),
                Slot::Whole { read: 0 }
            ]
        );
        assert_eq!(
            plan(&ranges, 0, u64::MAX, false).0,
            [ByteRange::Suffix(3), r(0, 4), r(8, 6), r(20, 4)]
        );
        assert_eq!(
            plan(&ranges, u64::MAX, u64::MAX, false).0,
            [ByteRange::Suffix(3), r(0, 24)]
        );
    }

    #[test]
    fn plan_measures_the_gap_from_the_end_of_the_read() {
        // The second range ends before the first, so the gap to the third is from 100
        let ranges = [r(0, 100), r(10, 2), r(102, 4)];
        assert_eq!(plan(&ranges, 2, u64::MAX, false).0, [r(0, 106)]);
        let ranges = [r(0, 100), r(10, 2), r(103, 4)];
        assert_eq!(plan(&ranges, 2, u64::MAX, false).0, [r(0, 100), r(103, 4)]);
    }

    #[test]
    fn plan_keeps_ranges_with_the_same_offset_in_order() {
        // As zarr-python's stable sort by offset does
        let ranges = [r(0, 5), r(5, 15), r(5, 5)];
        assert_eq!(plan(&ranges, 0, 10, false).0, [r(0, 5), r(5, 15), r(5, 5)]);
    }

    #[test]
    fn plan_reads_a_range_whose_end_overflows_as_asked() {
        let far = ByteRange::FromStart(u64::MAX - 3, Some(10));
        let (reads, slots) = plan(&[r(0, 4), far], u64::MAX, u64::MAX, false);
        assert_eq!(reads, [far, r(0, 4)]);
        assert_eq!(slots[1], Slot::Whole { read: 0 });
    }

    #[test]
    fn plan_with_gaps_at_most_range_lengths() {
        // A 4-byte gap before a 4-byte range joins it to the read; a 5-byte gap does not
        assert_eq!(plan(&[r(0, 4), r(8, 4)], 100, u64::MAX, true).0, [r(0, 12)]);
        assert_eq!(
            plan(&[r(0, 4), r(9, 4)], 100, u64::MAX, true).0,
            [r(0, 4), r(9, 4)]
        );
        // The largest gap still applies to long ranges
        assert_eq!(
            plan(&[r(0, 100), r(150, 100)], 40, u64::MAX, true).0,
            [r(0, 100), r(150, 100)]
        );
        // A column of a chunk stored by row: 8 bytes of every 2048
        let column: Vec<ByteRange> = (0..4).map(|row| r(row * 2048 + 56, 8)).collect();
        assert_eq!(plan(&column, 4096, u64::MAX, true).0, column);
        assert_eq!(
            plan(&column, 4096, u64::MAX, false).0,
            [r(56, 3 * 2048 + 8)]
        );
    }

    #[test]
    fn plan_limits_the_read_size() {
        let ranges = [r(0, 4), r(4, 4), r(8, 4), r(12, 4)];
        assert_eq!(plan(&ranges, 0, 8, false).0, [r(0, 8), r(8, 8)]);
        // A range longer than the limit is read on its own
        let ranges = [r(0, 4), r(4, 20), r(24, 4)];
        assert_eq!(plan(&ranges, 0, 8, false).0, ranges);
        // Ranges with no length are never merged
        let ranges = [r(0, 4), ByteRange::FromStart(4, None), r(8, 4)];
        assert_eq!(
            plan(&ranges, 0, u64::MAX, false).0,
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
            let adapter = CoalescingStorageAdapter::new(metrics.clone())
                .with_max_gap_bytes(max_gap)
                .with_max_coalesced_bytes(max_coalesced);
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

        let adapter = CoalescingStorageAdapter::new(metrics).with_max_gap_bytes(u64::MAX);
        let missing = AsyncReadableStorageTraits::get_partial_many(
            &adapter,
            &StoreKey::new("b").unwrap(),
            Box::new(ranges.into_iter()),
        )
        .await
        .unwrap();
        assert!(missing.is_none());
    }

    #[ambisync::test(
        sync(fns("async_{}"), types("Async{} => Sync{}")),
        async(feature = "async")
    )]
    async fn async_out_of_bounds_ranges_are_errors() {
        let store = Arc::new(MemoryStore::new());
        let key = StoreKey::new("a").unwrap();
        let value: Vec<u8> = (0..16).collect();
        AsyncWritableStorageTraits::set(&*store, &key, CowBytes::from(value))
            .await
            .unwrap();
        let adapter = CoalescingStorageAdapter::new(store).with_max_gap_bytes(0);
        // 0..2 is read on its own; 4..8 and 8..18 share the read 4..18, which fails
        let ranges = Box::new([r(0, 2), r(4, 4), r(8, 10)].into_iter());
        let partial = AsyncReadableStorageTraits::get_partial_many(&adapter, &key, ranges)
            .await
            .unwrap()
            .unwrap();
        let values: Vec<Result<Bytes, StorageError>> = ambisync::alt!(
            sync => partial.values.collect(),
            async => futures::StreamExt::collect(partial.values).await
        );
        assert_eq!(values[0].as_ref().unwrap(), &Bytes::from_static(&[0, 1]));
        assert!(values[1].is_err());
        assert!(values[2].is_err());
    }

    /// A store whose partial reads come back `cut` bytes short, or without their last value.
    struct Faulty {
        inner: MemoryStore,
        cut: usize,
        drop_last: bool,
    }

    impl SyncReadableStorageTraits for Faulty {
        fn get_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: ByteRangeIterator<'a>,
        ) -> Result<SyncMaybePartialValues<'a>, StorageError> {
            let Some(partial) =
                SyncReadableStorageTraits::get_partial_many(&self.inner, key, byte_ranges)?
            else {
                return Ok(None);
            };
            let mut values = partial.values.collect::<Result<Vec<Bytes>, _>>()?;
            if self.drop_last {
                values.pop();
            }
            let values: Vec<_> = values
                .into_iter()
                .map(|value| Ok(value.slice(..value.len().saturating_sub(self.cut))))
                .collect();
            Ok(Some(PartialValues::new(Box::new(values.into_iter()))))
        }

        fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
            SyncReadableStorageTraits::size_key(&self.inner, key)
        }

        fn supports_get_partial(&self) -> bool {
            true
        }
    }

    #[cfg(feature = "async")]
    #[maybe_send_sync::async_trait]
    impl AsyncReadableStorageTraits for Faulty {
        async fn get_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: ByteRangeIterator<'a>,
        ) -> Result<AsyncMaybePartialValues<'a>, StorageError> {
            let partial = SyncReadableStorageTraits::get_partial_many(self, key, byte_ranges)?;
            Ok(partial.map(|partial| {
                let values: Vec<_> = partial.values.collect();
                PartialValues::new(Box::pin(futures::stream::iter(values)) as AsyncBytesIterator)
            }))
        }

        async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
            SyncReadableStorageTraits::size_key(self, key)
        }

        fn supports_get_partial(&self) -> bool {
            true
        }
    }

    fn faulty(cut: usize, drop_last: bool) -> (Arc<Faulty>, StoreKey) {
        let key = StoreKey::new("a").unwrap();
        let inner = MemoryStore::new();
        let value: Vec<u8> = (0..16).collect();
        SyncWritableStorageTraits::set(&inner, &key, CowBytes::from(value)).unwrap();
        let store = Faulty {
            inner,
            cut,
            drop_last,
        };
        (Arc::new(store), key)
    }

    #[ambisync::test(
        sync(fns("async_{}"), types("Async{} => Sync{}")),
        async(feature = "async")
    )]
    async fn async_ranges_share_the_errors_of_their_read() {
        let (store, key) = faulty(1, false);
        let adapter = CoalescingStorageAdapter::new(store).with_max_gap_bytes(0);
        let ranges = Box::new([r(0, 4), r(4, 4), r(10, 2)].into_iter());
        let partial = AsyncReadableStorageTraits::get_partial_many(&adapter, &key, ranges)
            .await
            .unwrap()
            .unwrap();
        let values: Vec<Result<Bytes, StorageError>> = ambisync::alt!(
            sync => partial.values.collect(),
            async => futures::StreamExt::collect(partial.values).await
        );
        // Read 0..8 comes back as 0..7: the first range is whole, the second is not
        assert_eq!(
            values[0].as_ref().unwrap(),
            &Bytes::from_static(&[0, 1, 2, 3])
        );
        assert!(values[1].is_err());
        // 10..12 is read on its own, so it comes back as the store returns it
        assert_eq!(values[2].as_ref().unwrap(), &Bytes::from_static(&[10]));
    }

    #[ambisync::test(
        sync(fns("async_{}"), types("Async{} => Sync{}")),
        async(feature = "async")
    )]
    async fn async_missing_values_are_an_error() {
        let (store, key) = faulty(0, true);
        let adapter = CoalescingStorageAdapter::new(store).with_max_gap_bytes(0);
        let ranges = Box::new([r(0, 4), r(4, 4)].into_iter());
        assert!(
            AsyncReadableStorageTraits::get_partial_many(&adapter, &key, ranges)
                .await
                .is_err()
        );
    }

    #[test]
    fn coalescing() {
        let store = Arc::new(MemoryStore::new());
        let store = Arc::new(CoalescingStorageAdapter::new(store));
        store_test::store_write(&store).unwrap();
        store_test::store_read(&store).unwrap();
        store_test::store_list(&store).unwrap();
        store_test::store_list_size(&store).unwrap();
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn async_coalescing() {
        let store = Arc::new(MemoryStore::new());
        let store = Arc::new(CoalescingStorageAdapter::new(store));
        store_test::async_store_write(&store).await.unwrap();
        store_test::async_store_read(&store).await.unwrap();
        store_test::async_store_list(&store).await.unwrap();
        store_test::async_store_list_size(&store).await.unwrap();
    }
}
