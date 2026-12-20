//! A storage adapter that merges nearby byte ranges into fewer, larger reads.

use std::sync::Arc;

use crate::byte_range::{ByteRange, ByteRangeIterator};
#[cfg(feature = "async")]
use crate::{AsyncMaybeBytesIterator, AsyncReadableStorageTraits};
use crate::{
    Bytes, MaybeBytes, StorageError, StoreKey, SyncMaybeBytesIterator, SyncReadableStorageTraits,
};

/// Merges the byte ranges of one `get_partial_many` call whose gaps are at most `max_gap` bytes
/// into one read each, and slices every requested range out of its read without a copy.
///
/// The gap trades bytes for requests: `0` merges only touching or overlapping ranges, and
/// [`u64::MAX`] reads one span from the first range to the last, which never reads more requests
/// or bytes than reading the whole value would. The right gap depends on the store: a few KiB on
/// a local SSD, more on a spinning disk or an object store.
///
/// Ranges with no length ([`ByteRange::FromStart`] with `None`, or [`ByteRange::Suffix`]) are read
/// as they are.
#[derive(Debug)]
pub struct CoalescingStorageAdapter<TStorage: ?Sized> {
    storage: Arc<TStorage>,
    max_gap: u64,
}

impl<TStorage: ?Sized> CoalescingStorageAdapter<TStorage> {
    /// Create a new coalescing storage adapter over `storage`.
    #[must_use]
    pub fn new(storage: Arc<TStorage>, max_gap: u64) -> Self {
        Self { storage, max_gap }
    }

    /// The largest gap, in bytes, between two ranges that are read together.
    #[must_use]
    pub fn max_gap(&self) -> u64 {
        self.max_gap
    }
}

/// Where a requested range is in the merged reads.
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

/// The merged reads for `ranges`, and where each requested range is in them.
fn plan(ranges: &[ByteRange], max_gap: u64) -> (Vec<ByteRange>, Vec<Slot>) {
    let mut bounded: Vec<(u64, u64, usize)> = Vec::with_capacity(ranges.len());
    let mut slots = vec![Slot::Whole { read: 0 }; ranges.len()];
    let mut reads = Vec::new();
    for (i, range) in ranges.iter().enumerate() {
        if let ByteRange::FromStart(offset, Some(len)) = range {
            bounded.push((*offset, offset.saturating_add(*len), i));
        } else {
            slots[i] = Slot::Whole { read: reads.len() };
            reads.push(*range);
        }
    }
    bounded.sort_unstable_by_key(|&(start, _, _)| start);
    let mut group: Option<(u64, u64, usize)> = None; // (start, end, first member in `bounded`)
    for k in 0..bounded.len() {
        let (s, e, _) = bounded[k];
        group = match group {
            Some((gs, ge, first)) if s <= ge.saturating_add(max_gap) => {
                Some((gs, ge.max(e), first))
            }
            Some((gs, ge, first)) => {
                flush(&mut reads, &mut slots, &bounded[first..k], gs, ge);
                Some((s, e, k))
            }
            None => Some((s, e, k)),
        };
    }
    if let Some((gs, ge, first)) = group {
        flush(&mut reads, &mut slots, &bounded[first..], gs, ge);
    }
    (reads, slots)
}

/// Record one merged read of `start..end` and where each of its `members` is in it.
fn flush(
    reads: &mut Vec<ByteRange>,
    slots: &mut [Slot],
    members: &[(u64, u64, usize)],
    start: u64,
    end: u64,
) {
    let read = reads.len();
    reads.push(ByteRange::FromStart(start, Some(end - start)));
    for &(s, e, i) in members {
        // A range is smaller than the value it is read from, so these fit in `usize`.
        #[allow(clippy::cast_possible_truncation)]
        {
            slots[i] = Slot::Slice {
                read,
                start: (s - start) as usize,
                len: (e - s) as usize,
            };
        }
    }
}

/// Each requested range, sliced out of the merged `reads`.
fn slice(reads: &[Bytes], slots: &[Slot]) -> Vec<Result<Bytes, StorageError>> {
    slots
        .iter()
        .map(|slot| match *slot {
            Slot::Whole { read } => Ok(reads[read].clone()),
            Slot::Slice { read, start, len } => {
                let bytes = &reads[read];
                if start + len > bytes.len() {
                    return Err(StorageError::Other(format!(
                        "a merged read returned {} bytes, short of the {} its ranges need",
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

    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<SyncMaybeBytesIterator<'a>, StorageError> {
        let ranges: Vec<ByteRange> = byte_ranges.collect();
        let (reads, slots) = plan(&ranges, self.max_gap);
        if reads.len() == ranges.len() {
            return self
                .storage
                .get_partial_many(key, Box::new(ranges.into_iter()));
        }
        let Some(read) = self
            .storage
            .get_partial_many(key, Box::new(reads.into_iter()))?
        else {
            return Ok(None);
        };
        let read = read.collect::<Result<Vec<Bytes>, _>>()?;
        Ok(Some(Box::new(slice(&read, &slots).into_iter())))
    }

    fn get_partial(
        &self,
        key: &StoreKey,
        byte_range: ByteRange,
    ) -> Result<MaybeBytes, StorageError> {
        self.storage.get_partial(key, byte_range)
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.storage.size_key(key)
    }

    fn supports_get_partial(&self) -> bool {
        self.storage.supports_get_partial()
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

    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
        use futures::{stream, StreamExt, TryStreamExt};
        let ranges: Vec<ByteRange> = byte_ranges.collect();
        let (reads, slots) = plan(&ranges, self.max_gap);
        if reads.len() == ranges.len() {
            return self
                .storage
                .get_partial_many(key, Box::new(ranges.into_iter()))
                .await;
        }
        let Some(read) = self
            .storage
            .get_partial_many(key, Box::new(reads.into_iter()))
            .await?
        else {
            return Ok(None);
        };
        let read: Vec<Bytes> = read.try_collect().await?;
        Ok(Some(stream::iter(slice(&read, &slots)).boxed()))
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.storage.size_key(key).await
    }

    fn supports_get_partial(&self) -> bool {
        self.storage.supports_get_partial()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;
    use crate::store::MemoryStore;
    use crate::SyncWritableStorageTraits;

    fn r(offset: u64, len: u64) -> ByteRange {
        ByteRange::FromStart(offset, Some(len))
    }

    #[test]
    fn plan_merges_within_the_gap_only() {
        // Unsorted, a 4-byte gap, a 10-byte gap, an overlap and an unbounded range.
        let ranges = [r(20, 4), r(0, 4), r(8, 4), r(10, 4), ByteRange::Suffix(3)];
        let (reads, slots) = plan(&ranges, 4);
        assert_eq!(reads, vec![ByteRange::Suffix(3), r(0, 14), r(20, 4)]);
        assert_eq!(
            slots,
            vec![
                Slot::Slice {
                    read: 2,
                    start: 0,
                    len: 4
                },
                Slot::Slice {
                    read: 1,
                    start: 0,
                    len: 4
                },
                Slot::Slice {
                    read: 1,
                    start: 8,
                    len: 4
                },
                Slot::Slice {
                    read: 1,
                    start: 10,
                    len: 4
                },
                Slot::Whole { read: 0 },
            ]
        );
        assert_eq!(plan(&ranges, 0).0.len(), 4);
        assert_eq!(
            plan(&ranges, u64::MAX).0,
            vec![ByteRange::Suffix(3), r(0, 24)]
        );
    }

    #[test]
    fn reads_match_the_inner_store() -> Result<(), Box<dyn std::error::Error>> {
        let store = Arc::new(MemoryStore::new());
        let key = StoreKey::new("a")?;
        let value: Vec<u8> = (0..=255).collect();
        store.set(&key, Bytes::from(value.clone()).into())?;
        let metrics = Arc::new(PerformanceMetricsStorageAdapter::new(store.clone()));
        let ranges = vec![
            r(200, 10),
            r(0, 16),
            r(32, 16),
            r(40, 2),
            ByteRange::Suffix(5),
        ];
        for (gap, reads) in [(0, 4), (16, 3), (u64::MAX, 2)] {
            metrics.reset();
            let adapter = CoalescingStorageAdapter::new(metrics.clone(), gap);
            let got: Vec<Bytes> = SyncReadableStorageTraits::get_partial_many(
                &adapter,
                &key,
                Box::new(ranges.clone().into_iter()),
            )?
            .expect("present")
            .collect::<Result<_, _>>()?;
            let want: Vec<Bytes> = SyncReadableStorageTraits::get_partial_many(
                &*store,
                &key,
                Box::new(ranges.clone().into_iter()),
            )?
            .expect("present")
            .collect::<Result<_, _>>()?;
            assert_eq!(got, want, "gap {gap}");
            assert_eq!(metrics.reads(), reads, "gap {gap}");
        }
        let missing = StoreKey::new("b")?;
        let adapter = CoalescingStorageAdapter::new(store, 16);
        assert!(SyncReadableStorageTraits::get_partial_many(
            &adapter,
            &missing,
            Box::new(ranges.into_iter())
        )?
        .is_none());
        Ok(())
    }
}
