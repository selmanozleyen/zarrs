//! Buffers a store reads a byte range of a value into.

use crate::{MaybeSend, MaybeSync, StorageError, StoreKey};
use std::mem::MaybeUninit;

/// Optional synchronous I/O into disjoint regions, without a staging buffer.
///
/// # Safety
/// Implementors must never replace the cursor, deinitialise any bytes or retain
/// pointers after returning, even on failure. Only advance past initialised bytes.
pub unsafe trait ReadIntoStorage: MaybeSend + MaybeSync {
    /// Open one value for concurrent positioned reads, or return `None` if missing.
    ///
    /// # Errors
    /// Returns an error if the value cannot be opened.
    fn open_read(
        &self,
        key: &StoreKey,
    ) -> Result<Option<std::sync::Arc<dyn ReadIntoHandle>>, StorageError>;

    /// Read once, returning the value size or `None` for a missing key.
    ///
    /// # Errors
    /// Returns an error on I/O failure or an invalid range.
    fn read_into(
        &self,
        key: &StoreKey,
        offset: u64,
        output: &mut ReadIntoBuffers<'_, '_>,
    ) -> Result<Option<u64>, StorageError> {
        let Some(handle) = self.open_read(key)? else {
            return Ok(None);
        };
        handle.read_into(offset, output)?;
        Ok(Some(handle.size()))
    }
}

/// Positioned reads from one open value. The caller must not race a write to this key.
///
/// # Safety
/// Implementations must uphold the cursor guarantees of [`ReadIntoStorage`].
pub unsafe trait ReadIntoHandle: MaybeSend + MaybeSync {
    /// Size of the open value in bytes.
    fn size(&self) -> u64;

    /// Fill the cursor at the given offset. Check [`ReadIntoBuffers::is_full`] on success.
    ///
    /// # Errors
    /// Returns an error on I/O failure or an invalid range.
    fn read_into(
        &self,
        offset: u64,
        output: &mut ReadIntoBuffers<'_, '_>,
    ) -> Result<(), StorageError>;
}

/// Buffers that a store reads one byte range of a value into, in order, skipping the bytes of
/// the range between them (the gaps), without exposing their unwritten bytes as initialised.
///
/// A store reads a gap of at most [`max_read_gap`](Self::max_read_gap) bytes (by default none)
/// with the buffers around it, discarding its bytes, or starts another read after it; it starts
/// another read after a longer gap, [`skip_gap`](Self::skip_gap)ping it.
///
/// Like [`std::io::BorrowedCursor`], a store reads the range into them with the safe
/// [`put_slice`](Self::put_slice), or with reads into [`unfilled_mut`](Self::unfilled_mut) followed
/// by [`advance`](Self::advance), which are `unsafe`. The reader learns how much of the range was
/// read from [`is_full`](Self::is_full): only the buffer bytes of the bytes read may be assumed
/// initialised.
pub struct ReadIntoBuffers<'a, 'b> {
    buffers: &'a mut [&'b mut [MaybeUninit<u8>]],
    /// The bytes of the range skipped before each buffer, if any are.
    gaps: &'a [usize],
    /// The buffer whose gap or bytes are being read.
    index: usize,
    /// The bytes of the gap and the buffer being read that are read.
    offset: usize,
    read: usize,
    len: usize,
    max_read_gap: usize,
}

/// A part of the unread bytes of [`ReadIntoBuffers`].
#[derive(Debug)]
pub enum Unfilled<'s> {
    /// Bytes of the range to skip: to read and discard.
    Skip(usize),
    /// Bytes of the range to read into this buffer.
    Fill(&'s mut [MaybeUninit<u8>]),
}

impl std::fmt::Debug for ReadIntoBuffers<'_, '_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReadIntoBuffers")
            .field("buffers", &self.buffers.len())
            .field("len", &self.len)
            .field("consumed", &self.read)
            .field("max_read_gap", &self.max_read_gap)
            .finish_non_exhaustive()
    }
}

impl<'a, 'b> ReadIntoBuffers<'a, 'b> {
    /// Wrap `buffers`, which a range of their total length is read into.
    pub fn new(buffers: &'a mut [&'b mut [MaybeUninit<u8>]]) -> Self {
        Self::with_gaps(buffers, &[])
    }

    /// Wrap `buffers`, which a range is read into, skipping `gaps[i]` bytes before buffer `i`.
    ///
    /// # Panics
    /// Panics if `gaps` is not empty and has another length than `buffers`, or if the range is
    /// longer than [`usize::MAX`] bytes.
    pub fn with_gaps(buffers: &'a mut [&'b mut [MaybeUninit<u8>]], gaps: &'a [usize]) -> Self {
        assert!(
            gaps.is_empty() || gaps.len() == buffers.len(),
            "{} gaps for {} buffers",
            gaps.len(),
            buffers.len()
        );
        let len = buffers
            .iter()
            .map(|buffer| buffer.len())
            .chain(gaps.iter().copied())
            .try_fold(0usize, usize::checked_add)
            .expect("a range of at most usize::MAX bytes");
        let mut buffers = Self {
            buffers,
            gaps,
            index: 0,
            offset: 0,
            read: 0,
            len,
            max_read_gap: 0,
        };
        buffers.skip_read();
        buffers
    }

    /// Read gaps of at most `max_read_gap` bytes with the buffers around them, and start another
    /// read after a longer gap (by default, after every gap).
    #[must_use]
    pub const fn with_max_read_gap(mut self, max_read_gap: usize) -> Self {
        self.max_read_gap = max_read_gap;
        self
    }

    /// The longest gap to read with the buffers around it.
    #[must_use]
    pub const fn max_read_gap(&self) -> usize {
        self.max_read_gap
    }

    /// If the next unread bytes are those of a gap, mark them read and return their length.
    ///
    /// A store skips a gap longer than [`max_read_gap`](Self::max_read_gap) so, and reads on after
    /// it.
    pub fn skip_gap(&mut self) -> Option<usize> {
        let gap = self.gap(self.index);
        (self.index < self.buffers.len() && self.offset < gap).then(|| {
            let n = gap - self.offset;
            self.advance_unchecked(n);
            n
        })
    }

    /// The bytes of the range: of the buffers and the gaps between them.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the range is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The bytes of the range read, those of its gaps included.
    #[must_use]
    pub const fn consumed(&self) -> usize {
        self.read
    }

    /// The bytes of the range not yet read.
    #[must_use]
    pub const fn remaining(&self) -> usize {
        self.len - self.read
    }

    /// Returns `true` if all of the range is read.
    #[must_use]
    pub const fn is_full(&self) -> bool {
        self.read == self.len
    }

    /// The unread bytes of each gap and the buffer after it, from the one being read, in order:
    /// where a store that reads with [`put_slice`](Self::put_slice) reads.
    pub fn unread_parts(&self) -> impl Iterator<Item = (u64, u64)> + use<'_, 'a, 'b> {
        (self.index..self.buffers.len()).map(|index| {
            let (gap, len) = (self.gap(index), self.buffers[index].len());
            let read = if index == self.index { self.offset } else { 0 };
            (
                gap.saturating_sub(read) as u64,
                (len - read.saturating_sub(gap)) as u64,
            )
        })
    }

    /// The bytes skipped before buffer `index`.
    fn gap(&self, index: usize) -> usize {
        self.gaps.get(index).copied().unwrap_or(0)
    }

    /// Read the next `bytes.len()` bytes of the range from `bytes`.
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
            let gap = self.gap(self.index);
            let n = if self.offset < gap {
                (gap - self.offset).min(bytes.len())
            } else {
                let buffer = &mut self.buffers[self.index][self.offset - gap..];
                let n = buffer.len().min(bytes.len());
                // SAFETY: `buffer` has at least `n` writable bytes, which do not overlap `bytes`
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bytes.as_ptr(),
                        buffer.as_mut_ptr().cast::<u8>(),
                        n,
                    );
                }
                n
            };
            bytes = &bytes[n..];
            self.advance_unchecked(n);
        }
    }

    /// The unread bytes of the range, in order: the rest of the gap or buffer being read, then the
    /// gaps and buffers after it.
    ///
    /// # Safety
    /// The caller must not write uninitialised bytes to the buffers: they may hold initialised
    /// bytes that the owner of the buffers relies on.
    pub unsafe fn unfilled_mut(&mut self) -> impl Iterator<Item = Unfilled<'_>> + use<'_, 'a, 'b> {
        let (first, offset, gaps) = (self.index, self.offset, self.gaps);
        self.buffers
            .iter_mut()
            .enumerate()
            .skip(first)
            .flat_map(move |(index, buffer)| {
                let gap = gaps.get(index).copied().unwrap_or(0);
                let read = if index == first { offset } else { 0 };
                let skip = gap.saturating_sub(read);
                let buffer = &mut buffer[read.saturating_sub(gap)..];
                let skip = (skip > 0).then_some(Unfilled::Skip(skip));
                let fill = (!buffer.is_empty()).then_some(Unfilled::Fill(buffer));
                skip.into_iter().chain(fill)
            })
    }

    /// Mark the next `n` bytes of the range read.
    ///
    /// # Safety
    /// The bytes of the buffers among them must be initialised, e.g. written by a read into
    /// [`unfilled_mut`](Self::unfilled_mut).
    ///
    /// # Panics
    /// Panics if `n` exceeds the [`remaining`](Self::remaining) bytes.
    pub unsafe fn advance(&mut self, n: usize) {
        assert!(
            n <= self.remaining(),
            "{n} bytes read into buffers with {} bytes remaining",
            self.remaining()
        );
        self.advance_unchecked(n);
    }

    /// Mark the next `n` (at most the remaining) bytes of the range read.
    fn advance_unchecked(&mut self, mut n: usize) {
        self.read += n;
        while n > 0 {
            let segment = self.gap(self.index) + self.buffers[self.index].len();
            let step = (segment - self.offset).min(n);
            self.offset += step;
            n -= step;
            self.skip_read();
        }
    }

    /// Move past the gaps and buffers that are read.
    fn skip_read(&mut self) {
        while self.index < self.buffers.len()
            && self.offset == self.gap(self.index) + self.buffers[self.index].len()
        {
            self.index += 1;
            self.offset = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lens(cursor: &mut ReadIntoBuffers<'_, '_>) -> Vec<(bool, usize)> {
        // SAFETY: nothing is written
        unsafe { cursor.unfilled_mut() }
            .map(|unfilled| match unfilled {
                Unfilled::Skip(n) => (false, n),
                Unfilled::Fill(buffer) => (true, buffer.len()),
            })
            .collect()
    }

    #[test]
    fn read_into_buffers_fill_in_order() {
        let mut a = [MaybeUninit::<u8>::uninit(); 3];
        let mut b: [MaybeUninit<u8>; 0] = [];
        let mut c = [MaybeUninit::<u8>::uninit(); 4];
        let mut buffers: [&mut [MaybeUninit<u8>]; 3] = [&mut a, &mut b, &mut c];
        let mut cursor = ReadIntoBuffers::new(&mut buffers);
        assert_eq!((cursor.len(), cursor.remaining()), (7, 7));
        cursor.put_slice(&[1, 2]);
        assert_eq!(lens(&mut cursor), [(true, 1), (true, 4)]);
        {
            // SAFETY: only initialised bytes are written
            let mut unfilled = unsafe { cursor.unfilled_mut() };
            let Some(Unfilled::Fill(rest)) = unfilled.next() else {
                panic!()
            };
            rest[0].write(3);
            let Some(Unfilled::Fill(rest)) = unfilled.next() else {
                panic!()
            };
            rest[0].write(4);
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
    fn read_into_buffers_skip_gaps() {
        let mut a = [MaybeUninit::<u8>::uninit(); 2];
        let mut b = [MaybeUninit::<u8>::uninit(); 2];
        let mut buffers: [&mut [MaybeUninit<u8>]; 2] = [&mut a, &mut b];
        let gaps = [1, 3];
        let mut cursor = ReadIntoBuffers::with_gaps(&mut buffers, &gaps);
        assert_eq!(cursor.len(), 8);
        assert_eq!(
            lens(&mut cursor),
            [(false, 1), (true, 2), (false, 3), (true, 2)]
        );
        cursor.put_slice(&[0, 1, 2, 0]);
        assert_eq!(lens(&mut cursor), [(false, 2), (true, 2)]);
        cursor.put_slice(&[0, 0, 3, 4]);
        assert!(cursor.is_full());
        // SAFETY: every byte is filled
        let bytes: Vec<u8> = a
            .iter()
            .chain(&b)
            .map(|byte| unsafe { byte.assume_init() })
            .collect();
        assert_eq!(bytes, [1, 2, 3, 4]);
    }

    #[test]
    fn read_into_buffers_skip_long_gaps() {
        let mut a = [MaybeUninit::<u8>::uninit(); 2];
        let mut b = [MaybeUninit::<u8>::uninit(); 2];
        let mut buffers: [&mut [MaybeUninit<u8>]; 2] = [&mut a, &mut b];
        let gaps = [0, 5];
        let mut cursor = ReadIntoBuffers::with_gaps(&mut buffers, &gaps).with_max_read_gap(4);
        assert_eq!((cursor.max_read_gap(), cursor.skip_gap()), (4, None));
        cursor.put_slice(&[1, 2]);
        assert_eq!(cursor.skip_gap(), Some(5));
        assert_eq!(cursor.skip_gap(), None);
        cursor.put_slice(&[3, 4]);
        assert!(cursor.is_full());
        assert_eq!(cursor.skip_gap(), None);
    }

    #[test]
    #[should_panic(expected = "remaining")]
    fn read_into_buffers_refuse_too_many_bytes() {
        let mut a = [MaybeUninit::<u8>::uninit(); 2];
        let mut buffers: [&mut [MaybeUninit<u8>]; 1] = [&mut a];
        ReadIntoBuffers::new(&mut buffers).put_slice(&[1, 2, 3]);
    }
}
