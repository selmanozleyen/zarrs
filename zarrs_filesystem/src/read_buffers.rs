//! Read buffers kept for reuse across reads.
//!
//! A read returns its bytes in a buffer that is typically freed on another thread, the one that
//! decodes them. Freed there, a large buffer goes back to the allocator arena of the thread that
//! allocated it, under that arena's lock, and the next read faults in fresh pages. Kept here
//! instead, it is reused by a later read of the same size class.

use std::sync::{Arc, Mutex, PoisonError, Weak};

use bytes::Bytes;

/// The read buffers of a store kept for reuse, holding at most `limit` bytes of capacity.
#[derive(Debug)]
pub(crate) struct ReadBuffers {
    kept: Mutex<Kept>,
    limit: usize,
}

#[derive(Debug, Default)]
struct Kept {
    buffers: Vec<Vec<u8>>,
    bytes: usize,
}

impl ReadBuffers {
    pub(crate) fn new(limit: usize) -> Arc<Self> {
        Arc::new(Self {
            kept: Mutex::default(),
            limit,
        })
    }

    /// An empty buffer with room for `len` bytes: a kept one of its size class (`len` rounded up
    /// to a power of two) if any, else a new one.
    pub(crate) fn take(&self, len: usize) -> Vec<u8> {
        let capacity = len.checked_next_power_of_two().unwrap_or(len);
        if capacity <= self.limit {
            let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(index) = kept.buffers.iter().position(|b| b.capacity() == capacity) {
                let buffer = kept.buffers.swap_remove(index);
                kept.bytes -= capacity;
                return buffer;
            }
        }
        Vec::with_capacity(capacity)
    }

    /// The bytes of `buffer`, which is kept for reuse once they are dropped.
    pub(crate) fn share(self: &Arc<Self>, buffer: Vec<u8>) -> Bytes {
        Bytes::from_owner(Recycled {
            buffer,
            buffers: Arc::downgrade(self),
        })
    }

    fn give_back(&self, mut buffer: Vec<u8>) {
        let capacity = buffer.capacity();
        let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        if kept.bytes + capacity <= self.limit {
            buffer.clear();
            kept.bytes += capacity;
            kept.buffers.push(buffer);
        }
    }
}

/// A read buffer that goes back to its [`ReadBuffers`], if the store still exists, when the last
/// [`Bytes`] of it is dropped.
struct Recycled {
    buffer: Vec<u8>,
    buffers: Weak<ReadBuffers>,
}

impl AsRef<[u8]> for Recycled {
    fn as_ref(&self) -> &[u8] {
        &self.buffer
    }
}

impl Drop for Recycled {
    fn drop(&mut self) {
        if let Some(buffers) = self.buffers.upgrade() {
            buffers.give_back(std::mem::take(&mut self.buffer));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kept_bytes(buffers: &ReadBuffers) -> usize {
        buffers.kept.lock().unwrap().bytes
    }

    #[test]
    fn buffers_are_reused_by_size_class_within_the_limit() {
        let buffers = ReadBuffers::new(64);
        let mut buffer = buffers.take(20);
        assert_eq!(buffer.capacity(), 32);
        buffer.extend_from_slice(&[7; 20]);
        let ptr = buffer.as_ptr();
        let bytes = buffers.share(buffer);
        let slice = bytes.slice(4..8);
        drop(bytes);
        // Still shared by `slice`
        assert_eq!(kept_bytes(&buffers), 0);
        assert_eq!(&slice[..], &[7; 4]);
        drop(slice);
        assert_eq!(kept_bytes(&buffers), 32);
        // Another size class gets a new buffer, the same one gets the kept one back, empty
        assert_eq!(buffers.take(16).capacity(), 16);
        assert_eq!(kept_bytes(&buffers), 32);
        let again = buffers.take(17);
        assert_eq!((again.as_ptr(), again.len()), (ptr, 0));
        assert_eq!(kept_bytes(&buffers), 0);

        // Past the limit a buffer is not kept
        drop(buffers.share(buffers.take(48)));
        assert_eq!(kept_bytes(&buffers), 64);
        drop(buffers.share(buffers.take(1)));
        assert_eq!(kept_bytes(&buffers), 64);
    }

    #[test]
    fn a_buffer_outliving_its_store_is_freed() {
        let buffers = ReadBuffers::new(64);
        let bytes = buffers.share(buffers.take(8));
        drop(buffers);
        drop(bytes);
    }
}
