use std::sync::Arc;

use auto_impl::auto_impl;

use super::byte_range::{ByteRange, ByteRangeIterator, InvalidByteRangeError};
use super::{
    MaybeBytes, MaybeSend, MaybeSync, OffsetBytesIterator, PartialReadMeta, PartialReadOptions,
    StorageError, StoreKey, StoreKeys, StoreKeysPrefixes, StorePrefix, StorePrefixes,
    SyncBytesIterator, SyncMaybeBytesIterator, TryRead,
};
use crate::{CowBytes, ReadHints, ReadIntoBuffers, SyncMultipartWriter, WriteHints, WritePayload};

/// Readable storage traits.
#[auto_impl(Arc)]
pub trait SyncReadableStorageTraits: MaybeSend + MaybeSync {
    /// Retrieve the value (bytes) associated with a given [`StoreKey`].
    ///
    /// Returns [`None`] if the key is not found.
    ///
    /// # Errors
    /// Returns a [`StorageError`] if there is an underlying storage error.
    fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        self.get_partial(key, ByteRange::FromStart(0, None))
    }

    /// Retrieve partial bytes from a list of byte ranges for a store key.
    ///
    /// Returns [`None`] if the key is not found.
    ///
    /// # Errors
    /// Returns a [`StorageError`] if there is an underlying storage error.
    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<SyncMaybeBytesIterator<'a>, StorageError>;

    /// Retrieve partial bytes along with optional metadata (total size and object version).
    ///
    /// Returns [`None`] if the key is not found.
    ///
    /// The default implementation rejects conditional reads (`options.if_match.is_some()`) with
    /// [`StorageError::Unsupported`] and delegates to [`get_partial_many`](Self::get_partial_many)
    /// with empty metadata.
    ///
    /// # Errors
    /// Returns [`StorageError::PreconditionFailed`] if `options.if_match` does not match the stored
    /// object's version, [`StorageError::Unsupported`] if conditional reads are unsupported, or
    /// another [`StorageError`] on storage failure.
    fn get_partial_many_with_meta<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
        options: &PartialReadOptions<'_>,
    ) -> Result<Option<(SyncBytesIterator<'a>, PartialReadMeta)>, StorageError> {
        if options.if_match.is_some() {
            return Err(StorageError::Unsupported(
                "conditional partial reads (if_match) are not supported by this store".to_string(),
            ));
        }
        Ok(self
            .get_partial_many(key, byte_ranges)?
            .map(|bytes| (bytes, PartialReadMeta::default())))
    }

    /// Retrieve partial bytes and their metadata as
    /// [`get_partial_many_with_meta`](Self::get_partial_many_with_meta) does, but only if that
    /// does not wait for data I/O: the bytes are in memory or the OS page cache.
    ///
    /// The read is all or nothing: returns [`TryRead::WouldBlock`], having read nothing, if any byte
    /// range would wait, or if the store cannot tell for this read (e.g. a conditional read it
    /// cannot serve). The iterator of a [`TryRead::Ready`] read does no I/O.
    ///
    /// The default implementation returns [`TryRead::Unsupported`]: the store never serves a read
    /// without waiting.
    ///
    /// # Errors
    /// Returns a [`StorageError`] as [`get_partial_many_with_meta`](Self::get_partial_many_with_meta)
    /// does.
    fn try_get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
        options: &PartialReadOptions<'_>,
    ) -> Result<TryRead<Option<(SyncBytesIterator<'a>, PartialReadMeta)>>, StorageError> {
        let _ = (key, byte_ranges, options);
        Ok(TryRead::Unsupported)
    }

    /// Read the [`remaining`](ReadIntoBuffers::remaining) bytes of the value at `key` from
    /// `offset` into the unfilled part of `buffers`, in order, and return the metadata of the read.
    ///
    /// Returns [`None`] if the key is not found. The reader may assume initialised only the bytes
    /// of the buffers the read [`filled`](ReadIntoBuffers::filled): on an error, or if the value
    /// ends first, some may not be.
    ///
    /// The default implementation reads each run of buffers and gaps of at most
    /// [`max_read_gap`](ReadIntoBuffers::max_read_gap) bytes as one range with
    /// [`get_partial_many_with_meta`](Self::get_partial_many_with_meta), and copies it into the
    /// buffers. A store that reads straight into them (e.g. with vectored reads of a file) spares
    /// that copy, and says so with [`ReadHints::reads_into`].
    ///
    /// # Errors
    /// Returns a [`StorageError`] if the value ends before the buffers are filled or there is an
    /// underlying storage error.
    fn read_into(
        &self,
        key: &StoreKey,
        offset: u64,
        buffers: &mut ReadIntoBuffers<'_, '_>,
    ) -> Result<Option<PartialReadMeta>, StorageError> {
        let ranges = read_into_ranges(buffers, offset);
        let Some((bytes, meta)) = self.get_partial_many_with_meta(
            key,
            Box::new(ranges.clone().into_iter()),
            &PartialReadOptions::default(),
        )?
        else {
            return Ok(None);
        };
        put_bytes(bytes, buffers, &ranges)?;
        Ok(Some(meta))
    }

    /// Read into `buffers` as [`read_into`](Self::read_into) does, but only if that does not wait
    /// for data I/O, as [`try_get_partial_many`](Self::try_get_partial_many) does.
    ///
    /// Returns [`TryRead::WouldBlock`], with the buffers possibly partly filled, if the read would
    /// wait.
    ///
    /// The default implementation reads the runs of buffers with
    /// [`try_get_partial_many`](Self::try_get_partial_many) and copies them into the buffers.
    ///
    /// # Errors
    /// Returns a [`StorageError`] as [`read_into`](Self::read_into) does.
    fn try_read_into(
        &self,
        key: &StoreKey,
        offset: u64,
        buffers: &mut ReadIntoBuffers<'_, '_>,
    ) -> Result<TryRead<Option<PartialReadMeta>>, StorageError> {
        let ranges = read_into_ranges(buffers, offset);
        let read = self.try_get_partial_many(
            key,
            Box::new(ranges.clone().into_iter()),
            &PartialReadOptions::default(),
        )?;
        Ok(match read {
            TryRead::Ready(None) => TryRead::Ready(None),
            TryRead::Ready(Some((bytes, meta))) => {
                put_bytes(bytes, buffers, &ranges)?;
                TryRead::Ready(Some(meta))
            }
            TryRead::Unsupported => TryRead::Unsupported,
            _ => TryRead::WouldBlock,
        })
    }

    /// Retrieve partial bytes from a single byte range for a store key.
    ///
    /// Returns [`None`] if the key is not found.
    ///
    /// # Errors
    /// Returns a [`StorageError`] if there is an underlying storage error.
    fn get_partial(
        &self,
        key: &StoreKey,
        byte_range: ByteRange,
    ) -> Result<MaybeBytes, StorageError> {
        let mut bytes = self.get_partial_many(key, Box::new([byte_range].into_iter()))?;
        if let Some(bytes) = &mut bytes {
            let output = bytes.next().expect("one byte range")?;
            debug_assert!(bytes.next().is_none());
            Ok(Some(output))
        } else {
            Ok(None)
        }
    }

    /// Return the size in bytes of the value at `key`.
    ///
    /// Returns [`None`] if the key is not found.
    ///
    /// # Errors
    /// Returns a [`StorageError`] if there is an underlying storage error.
    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError>;

    /// Returns whether this store supports partial reads.
    ///
    /// If this returns `true`, the store can efficiently handle `get_partial` and `get_partial_many` operations.
    /// If this returns `false`, partial reads will fall back to a full read operation.
    fn supports_get_partial(&self) -> bool;

    /// Returns consolidated read capability and optimization hints of this store.
    fn read_hints(&self) -> ReadHints {
        ReadHints {
            supports_get_partial: self.supports_get_partial(),
            ..Default::default()
        }
    }
}

/// The byte ranges of the runs of the unread `buffers` (read at `offset`): each starts after the
/// gap before it, and ends before a gap longer than their
/// [`max_read_gap`](ReadIntoBuffers::max_read_gap).
fn read_into_ranges(buffers: &ReadIntoBuffers<'_, '_>, offset: u64) -> Vec<ByteRange> {
    let max_read_gap = buffers.max_read_gap() as u64;
    let mut ranges = Vec::new();
    let (mut at, mut run) = (offset, None::<(u64, u64)>);
    for (gap, len) in buffers.unread_parts() {
        let start = at + gap;
        run = match run {
            Some((run_start, _)) if gap <= max_read_gap => Some((run_start, start + len)),
            Some((run_start, run_end)) => {
                ranges.push(ByteRange::FromStart(run_start, Some(run_end - run_start)));
                Some((start, start + len))
            }
            None => Some((start, start + len)),
        };
        at = start + len;
    }
    if let Some((run_start, run_end)) = run {
        ranges.push(ByteRange::FromStart(run_start, Some(run_end - run_start)));
    }
    ranges
}

/// Put the bytes read for `ranges`, the runs of `buffers`, into them, which they must fill.
fn put_bytes(
    mut bytes: SyncBytesIterator<'_>,
    buffers: &mut ReadIntoBuffers<'_, '_>,
    ranges: &[ByteRange],
) -> Result<(), StorageError> {
    for &range in ranges {
        let bytes = bytes
            .next()
            .ok_or_else(|| StorageError::Other("a read read fewer ranges than asked".into()))??;
        let ByteRange::FromStart(offset, Some(length)) = range else {
            unreachable!("a range from the start of a length")
        };
        if bytes.len() as u64 != length {
            return Err(InvalidByteRangeError::new(range, offset + bytes.len() as u64).into());
        }
        // The gap before the run, not read
        let _ = buffers.skip_gap();
        buffers.put_slice(&bytes);
    }
    Ok(())
}

/// Listable storage traits.
#[auto_impl(Arc)]
pub trait SyncListableStorageTraits: MaybeSend + MaybeSync {
    /// Retrieve all [`StoreKeys`] in the store.
    ///
    /// # Errors
    /// Returns a [`StorageError`] if there is an underlying error with the store.
    fn list(&self) -> Result<StoreKeys, StorageError>;

    /// Retrieve all [`StoreKeys`] with a given [`StorePrefix`].
    ///
    /// # Errors
    /// Returns a [`StorageError`] if the prefix is not a directory or there is an underlying error with the store.
    fn list_prefix(&self, prefix: &StorePrefix) -> Result<StoreKeys, StorageError>;

    /// Retrieve all [`StoreKeys`] and [`StorePrefix`] which are direct children of [`StorePrefix`].
    ///
    /// # Errors
    /// Returns a [`StorageError`] if the prefix is not a directory or there is an underlying error with the store.
    ///
    fn list_dir(&self, prefix: &StorePrefix) -> Result<StoreKeysPrefixes, StorageError>;

    /// Return the size in bytes of all keys under `prefix`.
    ///
    /// # Errors
    /// Returns a `StorageError` if the store does not support `size()` or there is an underlying error with the store.
    fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError>;

    /// Return the total size in bytes of the storage.
    ///
    /// # Errors
    /// Returns a `StorageError` if the store does not support `size()` or there is an underlying error with the store.
    fn size(&self) -> Result<u64, StorageError> {
        self.size_prefix(&StorePrefix::root())
    }
}

/// Set partial values for a store.
///
/// This method reads entire values, updates them, and replaces them.
/// Stores can use this internally if they do not support updating/appending without replacement.
///
/// # Errors
/// Returns a [`StorageError`] if an underlying store operation fails.
///
/// # Panics
/// Panics if a key ends beyond `usize::MAX`.
pub fn store_set_partial_many<T: SyncReadableWritableStorageTraits>(
    store: &T,
    key: &StoreKey,
    offset_values: OffsetBytesIterator,
) -> Result<(), StorageError> {
    // Read the store key
    let bytes_out = store.get(key)?.unwrap_or_default();
    let mut bytes_out: bytes::BytesMut = bytes_out.into();

    // Update the store key
    for (offset, value) in offset_values {
        let offset = usize::try_from(offset).unwrap();
        if bytes_out.len() < offset + value.len() {
            bytes_out.resize(offset + value.len(), 0);
        }
        bytes_out[offset..offset + value.len()].copy_from_slice(&value);
    }

    // Write the store key
    store.set(key, bytes_out.into())
}

/// Writable storage traits.
///
/// # Implementing `flush`
///
/// [`flush`](Self::flush) has no default implementation, so that a store wrapping another cannot
/// silently skip forwarding it.
///
/// **Make writes durable:**
/// - Stores that acknowledge a write before it is durable, e.g. `zarrs_filesystem`'s
///   `FilesystemStore` with `WriteDurability::None` or `WriteDurability::Ordered`.
/// - Stores that buffer or defer writes, e.g.
///   [`DeferredWriteStorageAdapter`](crate::storage_adapter::deferred_write::DeferredWriteStorageAdapter),
///   a write-back cache, or a zip writer.
///
/// **Forward:**
/// - Every adapter or storage transformer that wraps another store.
///
/// **Return `Ok(())`:**
/// - Stores where every completed write is already durable: object stores via `object_store` or
///   `opendal` (a successful PUT is durable; for other backends, durability is whatever the
///   backend provides).
/// - In-memory stores, which have nothing to make durable.
/// - Transactional stores (e.g. icechunk), unless the store has uploads still in flight:
///   `flush` does not commit.
#[auto_impl(Arc)]
pub trait SyncWritableStorageTraits: MaybeSend + MaybeSync {
    /// Store bytes at a [`StoreKey`].
    ///
    /// # Errors
    /// Returns a [`StorageError`] on failure to store.
    fn set(&self, key: &StoreKey, value: CowBytes<'_>) -> Result<(), StorageError>;

    /// Store a potentially non-contiguous [`WritePayload`] at a [`StoreKey`].
    ///
    /// The default implementation flattens `value` with [`WritePayload::into_contiguous`]
    /// and delegates to [`set`](Self::set).
    ///
    /// # Errors
    /// Returns a [`StorageError`] on failure to store.
    fn set_payload(&self, key: &StoreKey, value: WritePayload<'_>) -> Result<(), StorageError> {
        self.set(key, value.into_contiguous())
    }

    /// Store bytes from an offset and value.
    ///
    /// # Errors
    /// Returns a [`StorageError`] on failure to store.
    fn set_partial(
        &self,
        key: &StoreKey,
        offset: u64,
        value: CowBytes<'_>,
    ) -> Result<(), StorageError> {
        self.set_partial_many(key, Box::new([(offset, value)].into_iter()))
    }

    /// Store bytes from a [`OffsetBytesIterator`].
    ///
    /// # Errors
    /// Returns a [`StorageError`] on failure to store.
    fn set_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator<'a>,
    ) -> Result<(), StorageError>;

    /// Erase a [`StoreKey`].
    ///
    /// # Errors
    /// Returns a [`StorageError`] if there is an underlying storage error.
    fn erase(&self, key: &StoreKey) -> Result<(), StorageError>;

    /// Erase a list of [`StoreKey`].
    ///
    /// # Errors
    /// Returns a [`StorageError`] if there is an underlying storage error.
    fn erase_many(&self, keys: &[StoreKey]) -> Result<(), StorageError> {
        keys.iter().try_for_each(|key| self.erase(key))?;
        Ok(())
    }

    /// Erase all [`StoreKey`] under [`StorePrefix`].
    ///
    /// # Errors
    /// Returns a [`StorageError`] is the prefix is not in the store, or the erase otherwise fails.
    fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError>;

    /// Returns whether this store supports partial writes.
    ///
    /// If this returns `true`, the store can efficiently handle `set_partial` and `set_partial_many` operations.
    /// If this returns `false`, partial sets will fall back to a full read and write operation.
    fn supports_set_partial(&self) -> bool;

    /// Returns consolidated write and multipart capabilities of this store.
    fn write_hints(&self) -> WriteHints {
        WriteHints {
            supports_set_partial: self.supports_set_partial(),
            ..Default::default()
        }
    }

    /// Begin a streaming multipart write to a [`StoreKey`].
    ///
    /// Written bytes are invisible to readers until [`SyncMultipartWriter::finish`] succeeds.
    /// The default implementation returns [`StorageError::Unsupported`], matching
    /// [`WriteHints::multipart`] having `supported == false`.
    ///
    /// # Errors
    /// Returns [`StorageError::Unsupported`] if this store does not support multipart writes,
    /// or another [`StorageError`] if creating the writer fails.
    fn set_multipart(&self, key: &StoreKey) -> Result<Box<dyn SyncMultipartWriter>, StorageError> {
        let _ = key;
        Err(StorageError::Unsupported(
            "multipart writes are not supported by this store".to_string(),
        ))
    }

    /// Make the writes that have returned durable at the store's destination.
    ///
    /// Once `flush` returns `Ok`, every write that returned before it was called is durable.
    /// Writes concurrent with `flush` may or may not be covered.
    /// Unlike [`std::io::Write::flush`], this means durable (e.g. surviving a power failure), not
    /// just handed to the operating system.
    ///
    /// `flush` does not commit transactions (e.g. icechunk sessions), and stores are not flushed
    /// on [`Drop`].
    ///
    /// See [implementing `flush`](SyncWritableStorageTraits#implementing-flush).
    ///
    /// # Errors
    /// Returns a [`StorageError`] if a write could not be made durable. Writes since the last
    /// successful `flush` may then be lost. Whether retrying helps depends on the store: a
    /// filesystem reports a write-back error once and may drop the data, so a retry can succeed
    /// without it, whereas a store that defers writes can keep them and retry.
    fn flush(&self) -> Result<(), StorageError>;
}

/// A supertrait of [`SyncReadableStorageTraits`] and [`SyncWritableStorageTraits`].
pub trait SyncReadableWritableStorageTraits:
    SyncReadableStorageTraits + SyncWritableStorageTraits
{
    /// Return a readable version of the store.
    fn readable(self: Arc<Self>) -> Arc<dyn SyncReadableStorageTraits>;

    /// Return a writable version of the store.
    fn writable(self: Arc<Self>) -> Arc<dyn SyncWritableStorageTraits>;
}

impl<T> SyncReadableWritableStorageTraits for T
where
    T: SyncReadableStorageTraits + SyncWritableStorageTraits + 'static,
{
    fn readable(self: Arc<Self>) -> Arc<dyn SyncReadableStorageTraits> {
        self
    }

    fn writable(self: Arc<Self>) -> Arc<dyn SyncWritableStorageTraits> {
        self
    }
}

/// A supertrait of [`SyncReadableStorageTraits`] and [`SyncListableStorageTraits`].
pub trait SyncReadableListableStorageTraits:
    SyncReadableStorageTraits + SyncListableStorageTraits
{
    /// Return a readable version of the store.
    fn readable(self: Arc<Self>) -> Arc<dyn SyncReadableStorageTraits>;

    /// Return a listable version of the store.
    fn listable(self: Arc<Self>) -> Arc<dyn SyncListableStorageTraits>;
}

impl<T> SyncReadableListableStorageTraits for T
where
    T: SyncReadableStorageTraits + SyncListableStorageTraits + 'static,
{
    fn readable(self: Arc<Self>) -> Arc<dyn SyncReadableStorageTraits> {
        self
    }

    fn listable(self: Arc<Self>) -> Arc<dyn SyncListableStorageTraits> {
        self
    }
}

/// A supertrait of [`SyncReadableWritableStorageTraits`] and [`SyncListableStorageTraits`].
pub trait SyncReadableWritableListableStorageTraits:
    SyncReadableWritableStorageTraits + SyncListableStorageTraits
{
    /// Return a readable and writable version of the store.
    fn readable_writable(self: Arc<Self>) -> Arc<dyn SyncReadableWritableStorageTraits>;

    /// Return a readable and listable version of the store.
    fn readable_listable(self: Arc<Self>) -> Arc<dyn SyncReadableListableStorageTraits>;

    /// Return a listable version of the store.
    fn listable(self: Arc<Self>) -> Arc<dyn SyncListableStorageTraits>;
}

impl<T> SyncReadableWritableListableStorageTraits for T
where
    T: SyncReadableWritableStorageTraits + SyncListableStorageTraits + 'static,
{
    fn readable_writable(self: Arc<Self>) -> Arc<dyn SyncReadableWritableStorageTraits> {
        self
    }

    fn readable_listable(self: Arc<Self>) -> Arc<dyn SyncReadableListableStorageTraits> {
        self
    }

    fn listable(self: Arc<Self>) -> Arc<dyn SyncListableStorageTraits> {
        self
    }
}

/// Discover the children of a store prefix.
///
/// # Errors
/// Returns a [`StorageError`] if there is an underlying error with the store.
pub fn discover_children<
    TStorage: ?Sized + SyncReadableStorageTraits + SyncListableStorageTraits,
>(
    storage: &Arc<TStorage>,
    prefix: &StorePrefix,
) -> Result<StorePrefixes, StorageError> {
    let children: Result<Vec<_>, _> = storage
        .list_dir(prefix)?
        .prefixes()
        .iter()
        .filter(|v| !v.as_str().starts_with("__"))
        .map(|v| StorePrefix::new(v.as_str()))
        .collect();
    Ok(children?)
}
