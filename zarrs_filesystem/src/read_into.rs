//! Positioned file reads. Only the syscall receives pointers to uninitialised memory.
use std::{fs::File, io, mem::MaybeUninit, os::fd::AsRawFd};

const MAX_IOVECS: usize = 1024;
// Darwin limits the total length of a vectored read, including discarded bytes.
const MAX_BYTES: usize = i32::MAX as usize;

pub(super) fn read_vectored(
    file: &File,
    offset: u64,
    buffers: &mut [&mut [MaybeUninit<u8>]],
    gaps: &[usize],
) -> io::Result<()> {
    read_batches::<MAX_BYTES>(file, offset, buffers, gaps)
}

fn read_batches<const LIMIT: usize>(
    file: &File,
    mut offset: u64,
    buffers: &mut [&mut [MaybeUninit<u8>]],
    gaps: &[usize],
) -> io::Result<()> {
    let fd = file.as_raw_fd();
    let mut scratch = Vec::<u8>::new();
    let mut vecs = Vec::new();
    let mut single = [libc::iovec {
        iov_base: std::ptr::null_mut(),
        iov_len: 0,
    }];
    let mut next = buffers
        .iter_mut()
        .enumerate()
        .map(|(i, b)| (gaps.get(i).copied().unwrap_or(0), &mut b[..]))
        .peekable();

    while let Some((gap, _)) = next.peek_mut() {
        offset += std::mem::take(gap) as u64;
        vecs.clear();
        let mut bytes = 0;
        let mut discard = 0;
        while let Some((gap, buf)) = next.peek_mut() {
            if buf.is_empty() {
                if *gap != 0 {
                    break;
                }
                next.next();
                continue;
            }
            if *gap >= LIMIT - bytes || vecs.len() + 1 + usize::from(*gap != 0) > MAX_IOVECS {
                break;
            }
            if *gap != 0 {
                discard = discard.max(*gap);
                vecs.push(libc::iovec {
                    iov_base: std::ptr::null_mut(),
                    iov_len: *gap,
                });
                bytes += std::mem::take(gap);
            }
            let len = buf.len().min(LIMIT - bytes);
            let (part, rest) = std::mem::take(buf).split_at_mut(len);
            *buf = rest;
            let region = libc::iovec {
                iov_base: part.as_mut_ptr().cast(),
                iov_len: len,
            };
            bytes += len;
            if buf.is_empty() {
                next.next();
            }
            if vecs.is_empty() && (next.peek().is_none() || bytes == LIMIT) {
                single[0] = region;
                break;
            }
            vecs.push(region);
        }
        if bytes == 0 {
            continue;
        }
        if discard != 0 {
            scratch.try_reserve(discard).map_err(io::Error::other)?;
            for v in &mut vecs {
                if v.iov_base.is_null() {
                    v.iov_base = scratch.as_mut_ptr().cast();
                }
            }
        }
        let mut batch = if vecs.is_empty() {
            &mut single[..]
        } else {
            &mut vecs[..]
        };
        while let Some(first) = batch.first() {
            let at = libc::off_t::try_from(offset).map_err(|_| io::ErrorKind::InvalidInput)?;
            // SAFETY: every region is a disjoint mutable subslice or points into
            // the live discard allocation. Neither allocation moves during the
            // syscall. Only the returned prefix has been initialised.
            let n = unsafe {
                if batch.len() == 1 {
                    libc::pread(fd, first.iov_base, first.iov_len, at)
                } else {
                    libc::preadv(
                        fd,
                        batch.as_ptr(),
                        libc::c_int::try_from(batch.len()).unwrap(),
                        at,
                    )
                }
            };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            if n == 0 {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            offset += n.unsigned_abs() as u64;
            batch = advance(batch, n.unsigned_abs());
        }
    }
    Ok(())
}

// A short read can end in a destination or in the scratch space for a gap.
fn advance(mut batch: &mut [libc::iovec], mut n: usize) -> &mut [libc::iovec] {
    while n != 0 {
        let first = &mut batch[0];
        if n < first.iov_len {
            first.iov_base = first.iov_base.wrapping_byte_add(n);
            first.iov_len -= n;
            break;
        }
        n -= first.iov_len;
        batch = &mut batch[1..];
    }
    batch
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn check<const LIMIT: usize>(lengths: &[usize], gaps: &[usize]) {
        let mut file = tempfile::tempfile().unwrap();
        let data = (0..lengths.iter().chain(gaps).sum::<usize>() + 7)
            .map(|x| u8::try_from(x % 251).unwrap())
            .collect::<Vec<_>>();
        file.write_all(&data).unwrap();
        let mut outputs = lengths
            .iter()
            .map(|&len| vec![MaybeUninit::new(255); len])
            .collect::<Vec<_>>();
        let mut buffers = outputs
            .iter_mut()
            .map(Vec::as_mut_slice)
            .collect::<Vec<_>>();
        read_batches::<LIMIT>(&file, 7, &mut buffers, gaps).unwrap();
        let mut pos = 7;
        for (i, dst) in outputs.iter().enumerate() {
            pos += gaps.get(i).copied().unwrap_or(0);
            for b in dst {
                // SAFETY: destinations were initialised before the operation.
                assert_eq!(unsafe { b.assume_init() }, data[pos]);
                pos += 1;
            }
        }
    }

    #[test]
    fn bounded_vectors() {
        check::<3>(&[], &[]);
        check::<3>(&[1, 0, 3, 10, 4, 0], &[2, 0, 1, 6, 1, 3]);
        check::<7>(&[2, 2, 1, 11, 0, 1], &[0, 2, 0, 0, 4, 0]);
        check::<MAX_BYTES>(&[1; 1025], &[]);
        check::<MAX_BYTES>(&[2; 1025], &[3; 1025]);
    }

    #[test]
    fn eof_after_short_read() {
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(&[1, 2, 3, 4]).unwrap();
        for gap in [0, 1, 3] {
            let mut first = [MaybeUninit::uninit(); 2];
            let mut last = [MaybeUninit::uninit(); 3];
            let err = read_vectored(&file, 0, &mut [&mut first, &mut last], &[0, gap]).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
        }
    }
}
