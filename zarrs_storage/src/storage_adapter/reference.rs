//! A read-only storage adapter that serves keys from references into another store.
//!
//! Each key of the adapter is either inline bytes or a byte range of a key of an inner store.
//! This is the model of [kerchunk](https://fsspec.github.io/kerchunk/spec.html) references:
//! the metadata of an array is held inline and each chunk points at `(target, offset, length)` in
//! some file.
//!
//! A byte range requested for a key becomes the matching byte range of its target, so partial
//! reads (e.g. of a shard index and its inner chunks) reach the inner store as partial reads.

use std::collections::HashMap;
use std::sync::Arc;

use crate::byte_range::{ByteRange, ByteRangeIterator, InvalidByteRangeError};
#[cfg(feature = "async")]
use crate::{AsyncMaybeBytesIterator, AsyncReadableStorageTraits, AsyncWritableStorageTraits};
use crate::{
    Bytes, CowBytes, MaybeSend, MaybeSync, OffsetBytesIterator, StorageError, StoreKey,
    StorePrefix, SyncMaybeBytesIterator, SyncReadableStorageTraits, SyncWritableStorageTraits,
};

/// The value of a key of a [`ReferenceStorageAdapter`].
#[derive(Debug, Clone)]
pub enum Reference {
    /// The value is these bytes.
    Inline(Bytes),
    /// The value is the whole value of a key of the inner store.
    Whole(StoreKey),
    /// The value is `length` bytes at `offset` of a key of the inner store.
    Range {
        /// The key of the inner store.
        target: StoreKey,
        /// The offset of the value in the target.
        offset: u64,
        /// The length of the value.
        length: u64,
    },
}

/// A read-only storage adapter that serves each key from a [`Reference`] into an inner store.
///
/// Keys that are not in the references are not found. A reference whose target is not found is an
/// error, not a missing key, so it is never read as a fill value. Writes return
/// [`StorageError::ReadOnly`].
#[derive(Debug)]
pub struct ReferenceStorageAdapter<TStorage: ?Sized> {
    storage: Arc<TStorage>,
    references: HashMap<StoreKey, Reference>,
}

impl<TStorage: ?Sized> ReferenceStorageAdapter<TStorage> {
    /// Create a new reference storage adapter reading `references` through `storage`.
    #[must_use]
    pub fn new(storage: Arc<TStorage>, references: HashMap<StoreKey, Reference>) -> Self {
        Self {
            storage,
            references,
        }
    }
}

/// Where a request for a key goes: the bytes of an inline value, or the target of a reference.
enum Resolved<'a> {
    Inline(&'a Bytes),
    Target(&'a StoreKey, Vec<ByteRange>),
}

/// Map a byte range of a value of `length` bytes at `offset` to the byte range of the target.
fn map_range(
    byte_range: ByteRange,
    offset: u64,
    length: u64,
) -> Result<ByteRange, InvalidByteRangeError> {
    let invalid = || InvalidByteRangeError::new(byte_range, length);
    let range = byte_range.checked_range(length).ok_or_else(invalid)?;
    offset.checked_add(length).ok_or_else(invalid)?;
    Ok(ByteRange::FromStart(
        offset + range.start,
        Some(range.end - range.start),
    ))
}

fn missing_target(key: &StoreKey, target: &StoreKey) -> StorageError {
    StorageError::Other(format!(
        "reference {key} points at {target}, which is not found"
    ))
}

/// Slice `byte_range` from inline `bytes`.
fn slice_inline(bytes: &Bytes, byte_range: ByteRange) -> Result<Bytes, StorageError> {
    let range = byte_range
        .checked_range_usize(bytes.len())
        .ok_or_else(|| InvalidByteRangeError::new(byte_range, bytes.len() as u64))?;
    Ok(bytes.slice(range))
}

impl<TStorage: ?Sized> ReferenceStorageAdapter<TStorage> {
    fn resolve(
        &self,
        key: &StoreKey,
        byte_ranges: impl Iterator<Item = ByteRange>,
    ) -> Result<Option<Resolved<'_>>, StorageError> {
        Ok(match self.references.get(key) {
            None => None,
            Some(Reference::Inline(bytes)) => Some(Resolved::Inline(bytes)),
            Some(Reference::Whole(target)) => Some(Resolved::Target(target, byte_ranges.collect())),
            Some(Reference::Range {
                target,
                offset,
                length,
            }) => Some(Resolved::Target(
                target,
                byte_ranges
                    .map(|byte_range| map_range(byte_range, *offset, *length))
                    .collect::<Result<_, _>>()?,
            )),
        })
    }

    fn reference_size(&self, key: &StoreKey) -> Option<Result<u64, &StoreKey>> {
        self.references.get(key).map(|reference| match reference {
            Reference::Inline(bytes) => Ok(bytes.len() as u64),
            Reference::Range { length, .. } => Ok(*length),
            Reference::Whole(target) => Err(target),
        })
    }
}

impl<TStorage: ?Sized + SyncReadableStorageTraits> SyncReadableStorageTraits
    for ReferenceStorageAdapter<TStorage>
{
    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<SyncMaybeBytesIterator<'a>, StorageError> {
        let byte_ranges: Vec<ByteRange> = byte_ranges.collect();
        match self.resolve(key, byte_ranges.iter().copied())? {
            None => Ok(None),
            Some(Resolved::Inline(bytes)) => Ok(Some(Box::new(
                byte_ranges
                    .into_iter()
                    .map(move |byte_range| slice_inline(bytes, byte_range)),
            ))),
            Some(Resolved::Target(target, byte_ranges)) => self
                .storage
                .get_partial_many(target, Box::new(byte_ranges.into_iter()))?
                .ok_or_else(|| missing_target(key, target))
                .map(Some),
        }
    }

    fn get_partial_into(
        &self,
        key: &StoreKey,
        byte_range: ByteRange,
        buf: &mut Vec<u8>,
    ) -> Result<bool, StorageError> {
        match self.resolve(key, std::iter::once(byte_range))? {
            None => Ok(false),
            Some(Resolved::Inline(bytes)) => {
                let bytes = slice_inline(bytes, byte_range)?;
                buf.clear();
                buf.extend_from_slice(&bytes);
                Ok(true)
            }
            Some(Resolved::Target(target, byte_ranges)) => {
                if self.storage.get_partial_into(target, byte_ranges[0], buf)? {
                    Ok(true)
                } else {
                    Err(missing_target(key, target))
                }
            }
        }
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        match self.reference_size(key) {
            None => Ok(None),
            Some(Ok(size)) => Ok(Some(size)),
            Some(Err(target)) => self
                .storage
                .size_key(target)?
                .ok_or_else(|| missing_target(key, target))
                .map(Some),
        }
    }

    fn supports_get_partial(&self) -> bool {
        self.storage.supports_get_partial()
    }
}

impl<TStorage: ?Sized + MaybeSend + MaybeSync> SyncWritableStorageTraits
    for ReferenceStorageAdapter<TStorage>
{
    fn set(&self, _key: &StoreKey, _value: CowBytes<'_>) -> Result<(), StorageError> {
        Err(StorageError::ReadOnly)
    }

    fn set_partial_many<'a>(
        &'a self,
        _key: &StoreKey,
        _offset_values: OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        Err(StorageError::ReadOnly)
    }

    fn erase(&self, _key: &StoreKey) -> Result<(), StorageError> {
        Err(StorageError::ReadOnly)
    }

    fn erase_prefix(&self, _prefix: &StorePrefix) -> Result<(), StorageError> {
        Err(StorageError::ReadOnly)
    }

    fn supports_set_partial(&self) -> bool {
        false
    }

    fn flush(&self) -> Result<(), StorageError> {
        Ok(())
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<TStorage: ?Sized + AsyncReadableStorageTraits> AsyncReadableStorageTraits
    for ReferenceStorageAdapter<TStorage>
{
    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
        let byte_ranges: Vec<ByteRange> = byte_ranges.collect();
        match self.resolve(key, byte_ranges.iter().copied())? {
            None => Ok(None),
            Some(Resolved::Inline(bytes)) => Ok(Some(Box::pin(futures::stream::iter(
                byte_ranges
                    .into_iter()
                    .map(move |byte_range| slice_inline(bytes, byte_range)),
            )))),
            Some(Resolved::Target(target, byte_ranges)) => self
                .storage
                .get_partial_many(target, Box::new(byte_ranges.into_iter()))
                .await?
                .ok_or_else(|| missing_target(key, target))
                .map(Some),
        }
    }

    async fn get_partial_into(
        &self,
        key: &StoreKey,
        byte_range: ByteRange,
        buf: &mut Vec<u8>,
    ) -> Result<bool, StorageError> {
        match self.resolve(key, std::iter::once(byte_range))? {
            None => Ok(false),
            Some(Resolved::Inline(bytes)) => {
                let bytes = slice_inline(bytes, byte_range)?;
                buf.clear();
                buf.extend_from_slice(&bytes);
                Ok(true)
            }
            Some(Resolved::Target(target, byte_ranges)) => {
                if self
                    .storage
                    .get_partial_into(target, byte_ranges[0], buf)
                    .await?
                {
                    Ok(true)
                } else {
                    Err(missing_target(key, target))
                }
            }
        }
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        match self.reference_size(key) {
            None => Ok(None),
            Some(Ok(size)) => Ok(Some(size)),
            Some(Err(target)) => self
                .storage
                .size_key(target)
                .await?
                .ok_or_else(|| missing_target(key, target))
                .map(Some),
        }
    }

    fn supports_get_partial(&self) -> bool {
        self.storage.supports_get_partial()
    }
}

#[cfg(feature = "async")]
#[maybe_send_sync::async_trait]
impl<TStorage: ?Sized + MaybeSend + MaybeSync> AsyncWritableStorageTraits
    for ReferenceStorageAdapter<TStorage>
{
    async fn set(&self, _key: &StoreKey, _value: CowBytes<'_>) -> Result<(), StorageError> {
        Err(StorageError::ReadOnly)
    }

    async fn set_partial_many<'a>(
        &'a self,
        _key: &StoreKey,
        _offset_values: OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError> {
        Err(StorageError::ReadOnly)
    }

    async fn erase(&self, _key: &StoreKey) -> Result<(), StorageError> {
        Err(StorageError::ReadOnly)
    }

    async fn erase_prefix(&self, _prefix: &StorePrefix) -> Result<(), StorageError> {
        Err(StorageError::ReadOnly)
    }

    fn supports_set_partial(&self) -> bool {
        false
    }

    async fn flush(&self) -> Result<(), StorageError> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::MemoryStore;

    fn adapter() -> ReferenceStorageAdapter<MemoryStore> {
        let inner = MemoryStore::new();
        SyncWritableStorageTraits::set(
            &inner,
            &"data.bin".try_into().unwrap(),
            (0u8..100).collect::<Vec<_>>().into(),
        )
        .unwrap();
        let references = HashMap::from([
            (
                "zarr.json".try_into().unwrap(),
                Reference::Inline(Bytes::from_static(b"{}")),
            ),
            (
                "c/0".try_into().unwrap(),
                Reference::Range {
                    target: "data.bin".try_into().unwrap(),
                    offset: 10,
                    length: 20,
                },
            ),
            (
                "c/1".try_into().unwrap(),
                Reference::Whole("data.bin".try_into().unwrap()),
            ),
            (
                "c/2".try_into().unwrap(),
                Reference::Whole("missing.bin".try_into().unwrap()),
            ),
            (
                "c/4".try_into().unwrap(),
                Reference::Range {
                    target: "missing.bin".try_into().unwrap(),
                    offset: 0,
                    length: 4,
                },
            ),
            (
                "c/5".try_into().unwrap(),
                Reference::Range {
                    target: "data.bin".try_into().unwrap(),
                    offset: u64::MAX - 1,
                    length: 4,
                },
            ),
        ]);
        ReferenceStorageAdapter::new(Arc::new(inner), references)
    }

    #[test]
    fn reference_reads() {
        let store: crate::SyncReadableWritableStorage = Arc::new(adapter());
        let key = |k: &str| StoreKey::new(k).unwrap();

        assert_eq!(store.get(&key("zarr.json")).unwrap().unwrap(), &b"{}"[..]);
        assert_eq!(store.size_key(&key("zarr.json")).unwrap(), Some(2));

        // Ranges are relative to the reference, and stay inside it
        let c0 = key("c/0");
        assert_eq!(store.size_key(&c0).unwrap(), Some(20));
        assert_eq!(
            store.get(&c0).unwrap().unwrap(),
            (10u8..30).collect::<Vec<_>>()
        );
        assert_eq!(
            store
                .get_partial(&c0, ByteRange::FromStart(2, Some(3)))
                .unwrap()
                .unwrap(),
            &[12u8, 13, 14][..]
        );
        assert_eq!(
            store
                .get_partial(&c0, ByteRange::Suffix(2))
                .unwrap()
                .unwrap(),
            &[28u8, 29][..]
        );
        let many: Vec<Bytes> = store
            .get_partial_many(
                &c0,
                Box::new([ByteRange::FromStart(0, Some(1)), ByteRange::Suffix(1)].into_iter()),
            )
            .unwrap()
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(many, [&[10u8][..], &[29u8][..]]);
        assert!(store
            .get_partial(&c0, ByteRange::FromStart(15, Some(10)))
            .is_err());

        let mut buf = vec![0xff; 64];
        assert!(store
            .get_partial_into(&c0, ByteRange::FromStart(18, None), &mut buf)
            .unwrap());
        assert_eq!(buf, [28u8, 29]);
        assert!(store
            .get_partial_into(&key("zarr.json"), ByteRange::Suffix(1), &mut buf)
            .unwrap());
        assert_eq!(buf, b"}");

        // Whole references pass ranges through
        assert_eq!(store.size_key(&key("c/1")).unwrap(), Some(100));
        assert_eq!(
            store
                .get_partial(&key("c/1"), ByteRange::Suffix(1))
                .unwrap()
                .unwrap(),
            &[99u8][..]
        );

        // Unreferenced keys are not found
        assert!(store.get(&key("c/3")).unwrap().is_none());
        assert!(!store
            .get_partial_into(&key("c/3"), ByteRange::FromStart(0, None), &mut buf)
            .unwrap());

        // A missing target is an error, never a missing key (which would read as a fill value)
        for k in ["c/2", "c/4"] {
            assert!(store.get(&key(k)).is_err());
            assert!(store
                .get_partial_into(&key(k), ByteRange::FromStart(0, Some(1)), &mut buf)
                .is_err());
        }
        assert!(store.size_key(&key("c/2")).is_err());

        // A reference past u64::MAX is an invalid range, not an overflow
        assert!(matches!(
            store.get(&key("c/5")),
            Err(StorageError::InvalidByteRangeError(_))
        ));

        // Read-only
        assert!(matches!(
            store.set(&c0, vec![0u8].into()),
            Err(StorageError::ReadOnly)
        ));
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn reference_reads_async() {
        use crate::storage_adapter::sync_to_async::{
            SyncToAsyncSpawnBlocking, SyncToAsyncStorageAdapter,
        };

        struct TokioSpawnBlocking;
        #[allow(clippy::manual_async_fn)]
        impl SyncToAsyncSpawnBlocking for TokioSpawnBlocking {
            fn spawn_blocking<F, R>(&self, f: F) -> impl std::future::Future<Output = R> + Send
            where
                F: FnOnce() -> R + Send + 'static,
                R: Send + 'static,
            {
                async { tokio::task::spawn_blocking(f).await.unwrap() }
            }
        }

        let sync = adapter();
        let inner = Arc::new(SyncToAsyncStorageAdapter::new(
            sync.storage.clone(),
            TokioSpawnBlocking,
        ));
        let store = ReferenceStorageAdapter::new(inner, sync.references.clone());
        let c0 = StoreKey::new("c/0").unwrap();
        assert_eq!(
            AsyncReadableStorageTraits::get_partial(&store, &c0, ByteRange::Suffix(2))
                .await
                .unwrap()
                .unwrap(),
            &[28u8, 29][..]
        );
        let mut buf = Vec::new();
        assert!(AsyncReadableStorageTraits::get_partial_into(
            &store,
            &c0,
            ByteRange::FromStart(0, Some(1)),
            &mut buf
        )
        .await
        .unwrap());
        assert_eq!(buf, [10u8]);
        assert_eq!(
            AsyncReadableStorageTraits::size_key(&store, &c0)
                .await
                .unwrap(),
            Some(20)
        );
        for k in ["c/2", "c/4"] {
            let k = StoreKey::new(k).unwrap();
            assert!(AsyncReadableStorageTraits::get(&store, &k).await.is_err());
            assert!(AsyncReadableStorageTraits::get_partial_into(
                &store,
                &k,
                ByteRange::FromStart(0, Some(1)),
                &mut buf
            )
            .await
            .is_err());
        }
        assert!(
            AsyncReadableStorageTraits::size_key(&store, &StoreKey::new("c/2").unwrap())
                .await
                .is_err()
        );
    }
}
