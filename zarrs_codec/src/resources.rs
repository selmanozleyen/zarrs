//! Compute resources available to an operation.

/// Compute resources available to an encode or decode.
///
/// These are passed to the encode and decode methods of codecs, which never read storage.
///
/// The default compute target is the host parallelism reported by
/// [`std::thread::available_parallelism`], falling back to `1`, and no decode buffers are kept
/// ([`kept_decode_buffer_limit`](Self::kept_decode_buffer_limit)).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputeResources {
    compute_target: usize,
    kept_decode_buffer_limit: usize,
}

impl Default for ComputeResources {
    fn default() -> Self {
        Self {
            compute_target: std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1),
            kept_decode_buffer_limit: 0,
        }
    }
}

impl ComputeResources {
    /// Create compute resources with the given compute target.
    ///
    /// Concurrency is unconstrained if `compute_target` is set to zero.
    #[must_use]
    pub const fn new(compute_target: usize) -> Self {
        Self {
            compute_target,
            kept_decode_buffer_limit: 0,
        }
    }

    /// Return the compute target.
    ///
    /// This is the number of concurrent compute (encoding/decoding) operations to target.
    /// Concurrency is unconstrained if the compute target is set to zero.
    #[must_use]
    pub fn compute_target(&self) -> usize {
        self.compute_target
    }

    /// Set the compute target.
    pub fn set_compute_target(&mut self, compute_target: usize) -> &mut Self {
        self.compute_target = compute_target;
        self
    }

    /// Set the compute target.
    #[must_use]
    pub fn with_compute_target(mut self, compute_target: usize) -> Self {
        self.compute_target = compute_target;
        self
    }

    /// Return the kept decode buffer limit (`0`, the default, keeps none).
    ///
    /// A read that decodes a chunk's stored bytes before reading its elements from them (a read of
    /// part of a chunk, e.g. a few rows of a `zstd` chunk; a read of a chunk whose outermost
    /// bytes-to-bytes codec is a checksum; or a prepared partial decoder) with a bytes-to-bytes
    /// codec that decodes into buffers decodes them into a buffer that the thread kept from such a
    /// read of a chunk of the same decoded size, if that size is fixed and at most this many bytes,
    /// rather than into a new allocation: so a thread decoding many chunks does not page in a new
    /// buffer for each. A decoded chunk that is kept (e.g. by a cached partial decoder) keeps its
    /// buffer, of its own size, from reuse.
    ///
    /// The buffer of such a decoded value goes back to the thread that drops it, which keeps it in
    /// place of any it kept until it next reads so or exits: so each thread keeps at most one
    /// buffer, of at most this many bytes, and lowering the limit does not free kept buffers.
    #[must_use]
    pub fn kept_decode_buffer_limit(&self) -> usize {
        self.kept_decode_buffer_limit
    }

    /// Set the kept decode buffer limit (see
    /// [`kept_decode_buffer_limit`](Self::kept_decode_buffer_limit)).
    pub fn set_kept_decode_buffer_limit(&mut self, kept_decode_buffer_limit: usize) -> &mut Self {
        self.kept_decode_buffer_limit = kept_decode_buffer_limit;
        self
    }

    /// Set the kept decode buffer limit (see
    /// [`kept_decode_buffer_limit`](Self::kept_decode_buffer_limit)).
    #[must_use]
    pub fn with_kept_decode_buffer_limit(mut self, kept_decode_buffer_limit: usize) -> Self {
        self.kept_decode_buffer_limit = kept_decode_buffer_limit;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_unconstrained_targets() {
        let compute = ComputeResources::default();
        let expected = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        assert_eq!(compute.compute_target(), expected);

        let unconstrained = compute.with_compute_target(0);
        assert_eq!(unconstrained.compute_target(), 0);
    }

    #[test]
    fn compute_setters_and_overrides() {
        let mut compute = ComputeResources::new(12);
        assert_eq!(compute.compute_target(), 12);
        let clone = compute.clone();
        compute.set_compute_target(5);
        assert_eq!(compute.compute_target(), 5);
        assert_eq!(clone.compute_target(), 12);
        assert_eq!(compute.kept_decode_buffer_limit(), 0);
        compute.set_kept_decode_buffer_limit(1 << 20);
        assert_eq!(compute.kept_decode_buffer_limit(), 1 << 20);
        assert_eq!(
            compute
                .clone()
                .with_kept_decode_buffer_limit(7)
                .kept_decode_buffer_limit(),
            7
        );
        assert_eq!(compute.with_compute_target(3).compute_target(), 3);
    }
}
