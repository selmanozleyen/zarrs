//! Buffers a store reads a byte range of a value into.

use std::mem::MaybeUninit;

/// Buffers that a store reads one byte range of a value into, in order, without exposing their
/// unwritten bytes as initialised.
///
/// Like [`std::io::BorrowedCursor`], a store fills them with initialised bytes with
/// [`put_slice`](Self::put_slice), or with reads into [`unfilled_mut`](Self::unfilled_mut) followed
/// by [`advance`](Self::advance), both of which are `unsafe`. The reader learns how many bytes
/// were written from [`filled`](Self::filled): only those may be assumed initialised.
#[derive(Debug)]
pub struct ReadIntoBuffers<'a, 'b> {
    buffers: &'a mut [&'b mut [MaybeUninit<u8>]],
    /// The buffer being filled.
    index: usize,
    /// The filled bytes of the buffer being filled.
    offset: usize,
    filled: usize,
    len: usize,
}

impl<'a, 'b> ReadIntoBuffers<'a, 'b> {
    /// Wrap `buffers`, none of whose bytes are filled.
    pub fn new(buffers: &'a mut [&'b mut [MaybeUninit<u8>]]) -> Self {
        let len = buffers.iter().map(|buffer| buffer.len()).sum();
        let mut buffers = Self {
            buffers,
            index: 0,
            offset: 0,
            filled: 0,
            len,
        };
        buffers.skip_full();
        buffers
    }

    /// The bytes of all the buffers.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the buffers hold no bytes.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The bytes filled, from the start of the first buffer.
    #[must_use]
    pub const fn filled(&self) -> usize {
        self.filled
    }

    /// The bytes not yet filled.
    #[must_use]
    pub const fn remaining(&self) -> usize {
        self.len - self.filled
    }

    /// Returns `true` if every byte is filled.
    #[must_use]
    pub const fn is_full(&self) -> bool {
        self.filled == self.len
    }

    /// Fill the next `bytes.len()` bytes with `bytes`.
    ///
    /// # Panics
    /// Panics if `bytes` is longer than the [`remaining`](Self::remaining) bytes.
    pub fn put_slice(&mut self, mut bytes: &[u8]) {
        assert!(
            bytes.len() <= self.remaining(),
            "{} bytes put into buffers with {} bytes remaining",
            bytes.len(),
            self.remaining()
        );
        while !bytes.is_empty() {
            let buffer = &mut self.buffers[self.index][self.offset..];
            let n = buffer.len().min(bytes.len());
            let (head, tail) = bytes.split_at(n);
            // SAFETY: `buffer` has at least `n` writable bytes, which do not overlap `head`
            unsafe {
                std::ptr::copy_nonoverlapping(head.as_ptr(), buffer.as_mut_ptr().cast::<u8>(), n);
            }
            bytes = tail;
            self.advance_unchecked(n);
        }
    }

    /// The unfilled bytes, in order: the rest of the buffer being filled, then the buffers after
    /// it.
    ///
    /// # Safety
    /// The caller must not write uninitialised bytes to them: they may hold initialised bytes that
    /// the owner of the buffers relies on.
    pub unsafe fn unfilled_mut(
        &mut self,
    ) -> impl Iterator<Item = &mut [MaybeUninit<u8>]> + use<'_, 'a, 'b> {
        let offset = self.offset;
        self.buffers
            .get_mut(self.index..)
            .unwrap_or_default()
            .iter_mut()
            .enumerate()
            .map(move |(i, buffer)| {
                if i == 0 {
                    &mut buffer[offset..]
                } else {
                    &mut buffer[..]
                }
            })
    }

    /// Mark the next `n` unfilled bytes filled.
    ///
    /// # Safety
    /// The next `n` unfilled bytes must be initialised, e.g. written by a read into
    /// [`unfilled_mut`](Self::unfilled_mut).
    ///
    /// # Panics
    /// Panics if `n` exceeds the [`remaining`](Self::remaining) bytes.
    pub unsafe fn advance(&mut self, n: usize) {
        assert!(
            n <= self.remaining(),
            "{n} bytes filled in buffers with {} bytes remaining",
            self.remaining()
        );
        self.advance_unchecked(n);
    }

    /// Mark the next `n` (at most the remaining) unfilled bytes filled.
    fn advance_unchecked(&mut self, mut n: usize) {
        self.filled += n;
        while n > 0 {
            let step = (self.buffers[self.index].len() - self.offset).min(n);
            self.offset += step;
            n -= step;
            self.skip_full();
        }
    }

    /// Move past the buffers that are filled.
    fn skip_full(&mut self) {
        while self
            .buffers
            .get(self.index)
            .is_some_and(|buffer| self.offset == buffer.len())
        {
            self.index += 1;
            self.offset = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_into_buffers_fill_in_order() {
        let mut a = [MaybeUninit::<u8>::uninit(); 3];
        let mut b: [MaybeUninit<u8>; 0] = [];
        let mut c = [MaybeUninit::<u8>::uninit(); 4];
        let mut buffers: [&mut [MaybeUninit<u8>]; 3] = [&mut a, &mut b, &mut c];
        let mut cursor = ReadIntoBuffers::new(&mut buffers);
        assert_eq!((cursor.len(), cursor.remaining()), (7, 7));
        cursor.put_slice(&[1, 2]);
        // SAFETY: only initialised bytes are written
        let unfilled: Vec<usize> = unsafe { cursor.unfilled_mut() }.map(|b| b.len()).collect();
        assert_eq!(unfilled, [1, 0, 4]);
        {
            // SAFETY: only initialised bytes are written
            let mut unfilled = unsafe { cursor.unfilled_mut() };
            unfilled.next().unwrap()[0].write(3);
            unfilled.next();
            unfilled.next().unwrap()[0].write(4);
        }
        // SAFETY: the next two bytes were written
        unsafe { cursor.advance(2) };
        cursor.put_slice(&[5, 6, 7]);
        assert!(cursor.is_full());
        // SAFETY: every byte is filled
        let bytes: Vec<u8> = a
            .iter()
            .chain(&c)
            .map(|byte| unsafe { byte.assume_init() })
            .collect();
        assert_eq!(bytes, [1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    #[should_panic(expected = "remaining")]
    fn read_into_buffers_refuse_too_many_bytes() {
        let mut a = [MaybeUninit::<u8>::uninit(); 2];
        let mut buffers: [&mut [MaybeUninit<u8>]; 1] = [&mut a];
        ReadIntoBuffers::new(&mut buffers).put_slice(&[1, 2, 3]);
    }
}
