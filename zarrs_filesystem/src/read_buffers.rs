//! Read buffers kept for reuse across reads.
//!
//! A read returns its bytes in a buffer that is typically freed on another thread, the one that
//! decodes them. Freed there, a large buffer goes back to the allocator arena of the thread that
//! allocated it, under that arena's lock, and the next read faults in fresh pages. Kept here
//! instead, it is reused by a later read of the same size class.

use std::sync::{Arc, Mutex, PoisonError, Weak};

use bytes::Bytes;

/// The smallest read whose buffer is kept: smaller allocations are cheap.
const MIN_KEPT: usize = 64 << 10;

/// The read buffers of a store kept for reuse, holding at most `limit` bytes of capacity.
///
/// A kept buffer has a power of two capacity, its size class.
#[derive(Debug)]
pub(crate) struct ReadBuffers {
    kept: Mutex<Kept>,
    limit: usize,
}

#[derive(Debug, Default)]
struct Kept {
    /// The kept buffers of capacity `1 << class`, indexed by `class`.
    classes: Vec<Vec<Vec<u8>>>,
    bytes: usize,
}

impl ReadBuffers {
    pub(crate) fn new(limit: usize) -> Arc<Self> {
        Arc::new(Self {
            kept: Mutex::default(),
            limit,
        })
    }

    /// The size class of a read of `len` bytes, if its buffer may be kept.
    fn class(&self, len: usize) -> Option<usize> {
        let capacity = len.checked_next_power_of_two()?;
        (len >= MIN_KEPT && capacity <= self.limit).then(|| capacity.trailing_zeros() as usize)
    }

    /// Read `len` bytes with `read`, which fills an empty buffer with room for them, into a kept
    /// buffer of their size class or a new one.
    ///
    /// Bytes of a buffer that may be kept are shared, so they cannot be taken back as a [`Vec`]
    /// without a copy.
    pub(crate) fn read<E>(
        self: &Arc<Self>,
        len: usize,
        read: impl FnOnce(&mut Vec<u8>) -> Result<(), E>,
    ) -> Result<Bytes, E> {
        let Some(class) = self.class(len) else {
            let mut buffer = Vec::with_capacity(len);
            read(&mut buffer)?;
            return Ok(Bytes::from(buffer));
        };
        let kept = {
            let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
            let buffer = kept.classes.get_mut(class).and_then(Vec::pop);
            if buffer.is_some() {
                kept.bytes -= 1 << class;
            }
            buffer
        };
        let mut buffer = kept.unwrap_or_else(|| Vec::with_capacity(1 << class));
        let read = read(&mut buffer);
        let recycled = Recycled {
            buffer,
            buffers: Arc::downgrade(self),
        };
        read.map(|()| Bytes::from_owner(recycled))
    }

    /// Keep `buffer`, making room by dropping kept buffers of other size classes, unless it does
    /// not fit.
    fn give_back(&self, mut buffer: Vec<u8>) {
        let capacity = buffer.capacity();
        let class = capacity.trailing_zeros() as usize;
        let mut dropped = Vec::new();
        let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        if kept.classes.len() <= class {
            kept.classes.resize_with(class + 1, Vec::new);
        }
        while kept.bytes + capacity > self.limit {
            let Some(other) = (0..kept.classes.len())
                .filter(|&other| other != class)
                .max_by_key(|&other| kept.classes[other].len() << other)
                .and_then(|other| kept.classes[other].pop())
            else {
                break;
            };
            kept.bytes -= other.capacity();
            dropped.push(other);
        }
        if kept.bytes + capacity <= self.limit {
            buffer.clear();
            kept.bytes += capacity;
            kept.classes[class].push(buffer);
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

    fn fill(len: usize) -> impl FnOnce(&mut Vec<u8>) -> Result<(), ()> {
        move |buffer| {
            assert!(buffer.is_empty() && buffer.capacity() >= len);
            buffer.resize(len, 7);
            Ok(())
        }
    }

    #[test]
    fn buffers_are_reused_by_size_class() {
        let buffers = ReadBuffers::new(1 << 20);
        let len = MIN_KEPT + 1;
        let bytes = buffers.read(len, fill(len)).unwrap();
        let ptr = bytes.as_ptr();
        let slice = bytes.slice(4..8);
        drop(bytes);
        // Still shared by `slice`
        assert_eq!(kept_bytes(&buffers), 0);
        assert_eq!(&slice[..], &[7; 4]);
        drop(slice);
        assert_eq!(kept_bytes(&buffers), 2 * MIN_KEPT);
        // Another size class gets a new buffer, the same one gets the kept one back
        drop(buffers.read(MIN_KEPT, fill(MIN_KEPT)).unwrap());
        assert_eq!(kept_bytes(&buffers), 3 * MIN_KEPT);
        let again = buffers.read(2 * MIN_KEPT, fill(2 * MIN_KEPT)).unwrap();
        assert_eq!(again.as_ptr(), ptr);
        assert_eq!(kept_bytes(&buffers), MIN_KEPT);
    }

    #[test]
    fn small_large_and_failed_reads_are_not_kept() {
        let buffers = ReadBuffers::new(4 * MIN_KEPT);
        // Too small to keep, or too large: read into an exact, unshared buffer
        for len in [MIN_KEPT - 1, 4 * MIN_KEPT + 1] {
            let bytes = buffers.read(len, fill(len)).unwrap();
            assert_eq!(bytes.len(), len);
            assert!(bytes.try_into_mut().is_ok());
            assert_eq!(kept_bytes(&buffers), 0);
        }
        // A failed read gives its buffer back
        assert!(buffers.read(MIN_KEPT, |_| Err(())).is_err());
        assert_eq!(kept_bytes(&buffers), MIN_KEPT);
    }

    #[test]
    fn a_full_pool_drops_other_size_classes() {
        let buffers = ReadBuffers::new(4 * MIN_KEPT);
        let small: Vec<_> = (0..4)
            .map(|_| buffers.read(MIN_KEPT, fill(MIN_KEPT)).unwrap())
            .collect();
        drop(small);
        assert_eq!(kept_bytes(&buffers), 4 * MIN_KEPT);
        drop(buffers.read(2 * MIN_KEPT, fill(2 * MIN_KEPT)).unwrap());
        assert_eq!(kept_bytes(&buffers), 4 * MIN_KEPT);
        let kept = buffers.kept.lock().unwrap();
        assert_eq!(
            kept.classes.iter().map(Vec::len).collect::<Vec<_>>()[16..],
            [2, 1]
        );
    }

    #[test]
    fn a_buffer_outliving_its_store_is_freed() {
        let buffers = ReadBuffers::new(1 << 20);
        let weak = Arc::downgrade(&buffers);
        let bytes = buffers.read(MIN_KEPT, fill(MIN_KEPT)).unwrap();
        drop(buffers);
        assert!(weak.upgrade().is_none());
        assert_eq!(bytes.len(), MIN_KEPT);
    }
}
