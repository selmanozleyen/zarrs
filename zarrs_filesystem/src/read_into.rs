//! Positioned reads into disjoint output regions.
use std::os::fd::RawFd;
use zarrs_storage::{read_into::Unfilled, ReadIntoBuffers};

/// The most buffers of one vectored read (`IOV_MAX` on Linux).
const MAX_IOVECS: usize = 1024;

/// The `iovec`s of the first (at most [`MAX_IOVECS`]) unread parts of `buffers`, up to a gap longer
/// than their [`max_read_gap`](ReadIntoBuffers::max_read_gap), the bytes of shorter gaps read into
/// `scratch`, which is only ever written (by the kernel), never read.
fn iovecs(buffers: &mut ReadIntoBuffers<'_, '_>, scratch: &mut Vec<u8>) -> Vec<libc::iovec> {
    let max_read_gap = buffers.max_read_gap();
    // SAFETY: the reads into these buffers write only initialised bytes
    let parts: Vec<Unfilled<'_>> = unsafe { buffers.unfilled_mut() }
        .take_while(|part| !matches!(part, Unfilled::Skip(n) if *n > max_read_gap))
        .take(MAX_IOVECS)
        .collect();
    let skip = parts
        .iter()
        .map(|part| match part {
            Unfilled::Skip(n) => *n,
            Unfilled::Fill(_) => 0,
        })
        .max()
        .unwrap_or(0);
    scratch.reserve(skip);
    let scratch = scratch.as_mut_ptr();
    parts
        .into_iter()
        .map(|part| match part {
            Unfilled::Skip(n) => libc::iovec {
                iov_base: scratch.cast(),
                iov_len: n,
            },
            Unfilled::Fill(buffer) => libc::iovec {
                iov_base: buffer.as_mut_ptr().cast(),
                iov_len: buffer.len(),
            },
        })
        .filter(|iov| iov.iov_len > 0)
        .collect()
}

/// Read the remaining bytes of `buffers` from `fd` at `offset`, waiting for them.
///
/// Returns an [`UnexpectedEof`](std::io::ErrorKind::UnexpectedEof) error if the file ends first.
pub(crate) fn read_vectored(
    fd: RawFd,
    buffers: &mut ReadIntoBuffers<'_, '_>,
    offset: u64,
) -> std::io::Result<()> {
    let mut at = offset;
    let mut scratch = Vec::new();
    while !buffers.is_full() {
        // A read starts after the gap before it
        if let Some(gap) = buffers.skip_gap() {
            at += gap as u64;
            continue;
        }
        let iovecs = iovecs(buffers, &mut scratch);
        let pos = libc::off_t::try_from(at)
            .map_err(|_| std::io::Error::from(std::io::ErrorKind::InvalidInput))?;
        let count = libc::c_int::try_from(iovecs.len()).expect("at most IOV_MAX");
        // SAFETY: each `iovec` is a writable buffer of `iov_len` bytes, which outlives the call
        let read = unsafe {
            if count == 1 {
                libc::pread(fd, iovecs[0].iov_base, iovecs[0].iov_len, pos)
            } else {
                libc::preadv(fd, iovecs.as_ptr(), count, pos)
            }
        };
        match usize::try_from(read) {
            Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            Ok(read) => {
                // SAFETY: the read wrote `read` bytes at the start of the unfilled bytes
                unsafe { buffers.advance(read) };
                at += read as u64;
            }
            Err(_) => {
                let err = std::io::Error::last_os_error();
                if err.kind() != std::io::ErrorKind::Interrupted {
                    return Err(err);
                }
            }
        }
    }
    Ok(())
}
