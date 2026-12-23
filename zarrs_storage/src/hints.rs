//! Storage capability and optimization hints.

/// How nearby byte ranges of the same key should be coalesced and large spans split.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct ReadCoalescing {
    /// Maximum byte gap between adjacent ranges that may be merged into one request.
    pub max_gap: u64,
    /// Maximum total byte length of a coalesced range request.
    pub max_coalesced_bytes: u64,
}

impl ReadCoalescing {
    /// Create a new [`ReadCoalescing`] hint.
    #[must_use]
    pub const fn new(max_gap: u64, max_coalesced_bytes: u64) -> Self {
        Self {
            max_gap,
            max_coalesced_bytes,
        }
    }
}

/// Consolidated read capability and optimization hints of a store.
#[non_exhaustive]
#[allow(clippy::struct_excessive_bools)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Default)]
pub struct ReadHints {
    /// True if `get_partial` / `get_partial_many` avoids reading the whole value.
    pub supports_get_partial: bool,
    /// True if partial reads return `total_size` without extra I/O.
    pub reports_size_on_partial_read: bool,
    /// True if conditional `if_match` reads are supported for multi-request snapshot consistency.
    pub supports_conditional_read: bool,
    /// Optional range coalescing hint for reads not known to block on data I/O (e.g. 4 KiB / 1 MiB
    /// for a local filesystem; `None` in memory).
    pub coalescing: Option<ReadCoalescing>,
    /// Optional range coalescing hint for reads known to block on data I/O: those the store
    /// answered [`TryRead::WouldBlock`](crate::TryRead::WouldBlock) for, from
    /// [`try_get_partial_many`](crate::SyncReadableStorageTraits::try_get_partial_many).
    ///
    /// Such a read waits for the device, which costs more than reading the bytes between two
    /// ranges further apart than [`coalescing`](Self::coalescing) merges (e.g. 64 KiB / 1 MiB for a
    /// local filesystem, under its default 128 KiB readahead). `None` coalesces them as
    /// `coalescing` does; `max_coalesced_bytes == 0` disables coalescing for them.
    ///
    /// Only a read that first tries not to wait knows it blocks: zarrs' multi-chunk read
    /// (`retrieve_chunks_into`). A store that never answers `WouldBlock` (e.g. the filesystem store
    /// with direct I/O or off Linux) reads as `coalescing` hints.
    pub blocking_coalescing: Option<ReadCoalescing>,
    /// True if [`read_into`](crate::SyncReadableStorageTraits::read_into) and
    /// [`try_read_into`](crate::SyncReadableStorageTraits::try_read_into) read straight into the
    /// buffers, without a copy, and report the total size of the value read.
    ///
    /// A reader may then read a value whose stored bytes are its decoded bytes straight into its
    /// destination. Otherwise reading into buffers copies, which spares the reader nothing.
    pub reads_into: bool,
    /// Minimum decoded chunk size (bytes) at which ranged parallel whole-chunk reads are worthwhile.
    ///
    /// `None` disables ranged whole-chunk reads (e.g. `MemoryStore`).
    pub ranged_read_min_bytes: Option<u64>,
    /// Optional speculative metadata prefetch size (bytes) for initial header/footer reads.
    pub prefetch_bytes: Option<u64>,
}

impl ReadHints {
    /// Set whether reads into buffers read straight into them and report the total size.
    #[must_use]
    pub const fn with_reads_into(mut self, reads_into: bool) -> Self {
        self.reads_into = reads_into;
        self
    }

    /// Set whether partial reads avoid reading the whole value.
    #[must_use]
    pub const fn with_supports_get_partial(mut self, supports_get_partial: bool) -> Self {
        self.supports_get_partial = supports_get_partial;
        self
    }

    /// Set whether partial reads report `total_size` at zero extra I/O cost.
    #[must_use]
    pub const fn with_reports_size_on_partial_read(
        mut self,
        reports_size_on_partial_read: bool,
    ) -> Self {
        self.reports_size_on_partial_read = reports_size_on_partial_read;
        self
    }

    /// Set whether conditional `if_match` reads are supported.
    #[must_use]
    pub const fn with_supports_conditional_read(mut self, supports_conditional_read: bool) -> Self {
        self.supports_conditional_read = supports_conditional_read;
        self
    }

    /// Set the range coalescing hint.
    #[must_use]
    pub const fn with_coalescing(mut self, coalescing: Option<ReadCoalescing>) -> Self {
        self.coalescing = coalescing;
        self
    }

    /// Set the range coalescing hint for reads known to block on data I/O.
    #[must_use]
    pub const fn with_blocking_coalescing(
        mut self,
        blocking_coalescing: Option<ReadCoalescing>,
    ) -> Self {
        self.blocking_coalescing = blocking_coalescing;
        self
    }

    /// Set the minimum chunk size for ranged whole-chunk reads.
    #[must_use]
    pub const fn with_ranged_read_min_bytes(mut self, ranged_read_min_bytes: Option<u64>) -> Self {
        self.ranged_read_min_bytes = ranged_read_min_bytes;
        self
    }

    /// Set the speculative metadata prefetch size.
    #[must_use]
    pub const fn with_prefetch_bytes(mut self, prefetch_bytes: Option<u64>) -> Self {
        self.prefetch_bytes = prefetch_bytes;
        self
    }
}

/// Patch capability of a store's multipart writer before `finish`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Default)]
pub enum MultipartPatch {
    /// Patching already-written bytes is not supported.
    #[default]
    Unsupported,
    /// Patching is supported within the first `u64` bytes written (e.g. via first-part holdback).
    ///
    /// This bound is independent of [`MultipartCapabilities::min_part_size`].
    Prefix(u64),
    /// Patching is supported at any offset within the bytes already written.
    Anywhere,
}

impl MultipartPatch {
    /// Return `true` if a patch of `len` bytes starting at `offset` is allowed by this patch capability.
    #[must_use]
    pub fn supports_range(self, offset: u64, len: u64) -> bool {
        match self {
            Self::Unsupported => false,
            Self::Prefix(max_prefix) => {
                offset.checked_add(len).is_some_and(|end| end <= max_prefix)
            }
            Self::Anywhere => offset.checked_add(len).is_some(),
        }
    }
}

/// Multipart streaming write capabilities of a store.
#[non_exhaustive]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Default)]
pub struct MultipartCapabilities {
    /// True if native streaming multipart writes are supported and beneficial over whole-value `set`.
    pub supported: bool,
    /// Whether and where `patch(offset, bytes)` is supported before `finish`.
    pub patch: MultipartPatch,
    /// Minimum intermediate part size required by the backend (0 on local filesystems or Azure; 5 MiB on S3/GCS).
    pub min_part_size: u64,
    /// Preferred upload/write buffering size (e.g. 1 MiB on local filesystems; 5–16 MiB on cloud object stores).
    pub preferred_part_size: u64,
}

impl MultipartCapabilities {
    /// Set whether native streaming multipart writes are supported.
    #[must_use]
    pub const fn with_supported(mut self, supported: bool) -> Self {
        self.supported = supported;
        self
    }

    /// Set the multipart patch capability.
    #[must_use]
    pub const fn with_patch(mut self, patch: MultipartPatch) -> Self {
        self.patch = patch;
        self
    }

    /// Set the minimum intermediate part size in bytes.
    #[must_use]
    pub const fn with_min_part_size(mut self, min_part_size: u64) -> Self {
        self.min_part_size = min_part_size;
        self
    }

    /// Set the preferred part buffering size in bytes.
    #[must_use]
    pub const fn with_preferred_part_size(mut self, preferred_part_size: u64) -> Self {
        self.preferred_part_size = preferred_part_size;
        self
    }
}

/// Consolidated write and multipart capabilities of a store.
#[non_exhaustive]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Default)]
pub struct WriteHints {
    /// True if `set_partial` / `set_partial_many` updates in place without read-modify-write.
    pub supports_set_partial: bool,
    /// True if whole-value `set`, `set_payload`, and finished multipart writes replace the key atomically.
    pub atomic_replace: bool,
    /// Multipart streaming capabilities of this store.
    pub multipart: MultipartCapabilities,
}

impl WriteHints {
    /// Set whether partial writes update in place.
    #[must_use]
    pub const fn with_supports_set_partial(mut self, supports_set_partial: bool) -> Self {
        self.supports_set_partial = supports_set_partial;
        self
    }

    /// Set whether whole-value writes replace the key atomically.
    #[must_use]
    pub const fn with_atomic_replace(mut self, atomic_replace: bool) -> Self {
        self.atomic_replace = atomic_replace;
        self
    }

    /// Set the multipart streaming capabilities.
    #[must_use]
    pub const fn with_multipart(mut self, multipart: MultipartCapabilities) -> Self {
        self.multipart = multipart;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multipart_patch_supports_range() {
        assert!(!MultipartPatch::Unsupported.supports_range(0, 0));
        assert!(!MultipartPatch::Unsupported.supports_range(0, 4));

        let prefix = MultipartPatch::Prefix(1024);
        assert!(prefix.supports_range(0, 0));
        assert!(prefix.supports_range(0, 1024));
        assert!(prefix.supports_range(100, 924));
        assert!(!prefix.supports_range(100, 925));
        assert!(!prefix.supports_range(u64::MAX, 1));

        assert!(MultipartPatch::Anywhere.supports_range(0, 1024));
        assert!(MultipartPatch::Anywhere.supports_range(1_000_000, 4096));
        assert!(!MultipartPatch::Anywhere.supports_range(u64::MAX, 1));
    }

    #[test]
    fn write_hints_builders() {
        let hints = WriteHints::default()
            .with_supports_set_partial(true)
            .with_atomic_replace(true)
            .with_multipart(
                MultipartCapabilities::default()
                    .with_supported(true)
                    .with_patch(MultipartPatch::Prefix(5 * 1024 * 1024))
                    .with_min_part_size(5 * 1024 * 1024)
                    .with_preferred_part_size(8 * 1024 * 1024),
            );
        assert!(hints.supports_set_partial);
        assert!(hints.atomic_replace);
        assert!(hints.multipart.supported);
        assert_eq!(
            hints.multipart.patch,
            MultipartPatch::Prefix(5 * 1024 * 1024)
        );
        assert_eq!(hints.multipart.min_part_size, 5 * 1024 * 1024);
        assert_eq!(hints.multipart.preferred_part_size, 8 * 1024 * 1024);
    }

    #[test]
    fn read_hints_builders() {
        let coalescing = ReadCoalescing::new(64 * 1024, 16 * 1024 * 1024);
        let hints = ReadHints::default()
            .with_supports_get_partial(true)
            .with_reports_size_on_partial_read(true)
            .with_supports_conditional_read(true)
            .with_coalescing(Some(coalescing))
            .with_ranged_read_min_bytes(Some(16 * 1024 * 1024))
            .with_prefetch_bytes(Some(64 * 1024))
            .with_blocking_coalescing(Some(ReadCoalescing::new(64 << 10, 1 << 20)));
        assert!(hints.supports_get_partial);
        assert_eq!(
            hints.blocking_coalescing,
            Some(ReadCoalescing::new(64 << 10, 1 << 20))
        );
        assert!(hints.reports_size_on_partial_read);
        assert!(hints.supports_conditional_read);
        assert_eq!(hints.coalescing, Some(coalescing));
        assert_eq!(hints.ranged_read_min_bytes, Some(16 * 1024 * 1024));
        assert_eq!(hints.prefetch_bytes, Some(64 * 1024));
    }
}
