//! Reads of file data in the page cache, which do not wait for data I/O.
//!
//! Linux answers whether a read would wait in two ways:
//! - `preadv2` with `RWF_NOWAIT` (Linux 4.14) reads the bytes if they are all in the page cache,
//!   and fails with `EAGAIN` (or reads fewer bytes) otherwise: the check and the read are one call.
//! - `cachestat` (Linux 6.5) counts the pages of a range in the page cache. It also works on file
//!   systems that refuse `RWF_NOWAIT` (e.g. the Lustre client), but a page can be evicted between
//!   the check and the read, which then waits, as any read does. Since CVE-2025-21691, it answers
//!   only for a file the caller owns or may write.
//!
//! The reads of a file start with `RWF_NOWAIT` and move to `cachestat` once its file system
//! refuses the flag, then to answering that every read would wait once the kernel has neither.
//!
//! Opening a file may wait as well, on a network file system for a server round trip that the
//! kernel cannot tell in advance. On a local file system, `openat2` with `RESOLVE_CACHED`
//! (Linux 5.12) opens a file only if its path is in the kernel's lookup cache, and with
//! `RESOLVE_NO_XDEV` only on the same file system as the store's root.

use std::ffi::CString;
use std::mem::MaybeUninit;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use zarrs_storage::read_into::Unfilled;
use zarrs_storage::ReadIntoBuffers;

/// `RWF_NOWAIT` of `linux/fs.h`, which the `libc` crate does not define for Linux.
const RWF_NOWAIT: libc::c_int = 0x8;

/// The `cachestat` system call number of the generic system call table (Linux 5.1 and later),
/// which the `libc` crate does not define for every architecture.
#[cfg(any(
    all(target_arch = "x86_64", target_pointer_width = "64"),
    target_arch = "x86",
    target_arch = "aarch64",
    target_arch = "arm",
    target_arch = "riscv64",
    target_arch = "riscv32",
    target_arch = "loongarch64",
    target_arch = "powerpc",
    target_arch = "powerpc64",
    target_arch = "s390x",
))]
const SYS_CACHESTAT: Option<libc::c_long> = Some(451);
#[cfg(not(any(
    all(target_arch = "x86_64", target_pointer_width = "64"),
    target_arch = "x86",
    target_arch = "aarch64",
    target_arch = "arm",
    target_arch = "riscv64",
    target_arch = "riscv32",
    target_arch = "loongarch64",
    target_arch = "powerpc",
    target_arch = "powerpc64",
    target_arch = "s390x",
)))]
const SYS_CACHESTAT: Option<libc::c_long> = None;

/// Local file systems, whose open of a file with a cached path does no I/O (the magic numbers of
/// `linux/magic.h`): ext2/3/4, XFS, Btrfs, F2FS, tmpfs, overlayfs and ZFS.
const LOCAL_FILE_SYSTEMS: [u32; 7] = [
    0xEF53,
    0x5846_5342,
    0x9123_683E,
    0xF2F5_2010,
    0x0102_1994,
    0x794C_7630,
    0x2FC1_2FC1,
];

/// The opening of the files under a store's root without waiting.
#[derive(Debug)]
pub(crate) struct PageCacheOpens {
    /// The root, if it is a directory on a local file system.
    root: Option<OwnedFd>,
    /// Whether the kernel opens files without waiting (`openat2` with `RESOLVE_CACHED`).
    opens: AtomicBool,
}

/// A file opened without waiting.
pub(crate) enum Open {
    File(std::fs::File),
    /// The file does not exist.
    Missing,
    /// Opening the file may wait.
    WouldBlock,
}

impl PageCacheOpens {
    /// The opens of the files under `root`, if it is a directory on a local file system.
    pub(crate) fn new(root: &Path) -> Self {
        let root = open_dir(root).filter(is_local);
        Self {
            opens: AtomicBool::new(root.is_some()),
            root,
        }
    }

    /// Returns `true` if files may ever be opened without waiting.
    pub(crate) fn opens(&self) -> bool {
        self.opens.load(Ordering::Relaxed)
    }

    /// Open the file at `path` under the root for reading if that does not wait.
    pub(crate) fn open(&self, path: &str) -> Open {
        let Some(root) = self.root.as_ref().filter(|_| self.opens()) else {
            return Open::WouldBlock;
        };
        let Ok(path) = CString::new(path) else {
            return Open::WouldBlock;
        };
        match open_cached(root, &path) {
            Ok(file) => Open::File(file),
            Err(err) => match err.raw_os_error() {
                // A negative entry of the lookup cache is a fact of a local file system
                Some(libc::ENOENT) => Open::Missing,
                // Kernels before 5.12 (`EINVAL`: an unknown flag) or 5.6 (no `openat2`)
                Some(libc::EINVAL | libc::ENOSYS) => {
                    self.opens.store(false, Ordering::Relaxed);
                    Open::WouldBlock
                }
                // `EAGAIN`: the path is not cached; `EXDEV`: on another file system; others: the
                // waiting open reports them
                _ => Open::WouldBlock,
            },
        }
    }
}

/// Open the directory `dir` as a path (no I/O on its contents).
fn open_dir(dir: &Path) -> Option<OwnedFd> {
    let dir = CString::new(dir.as_os_str().as_bytes()).ok()?;
    // SAFETY: `dir` is a C string
    let fd = unsafe {
        libc::open(
            dir.as_ptr(),
            libc::O_PATH | libc::O_DIRECTORY | libc::O_CLOEXEC,
        )
    };
    // SAFETY: a new descriptor, owned by nothing else
    (fd >= 0).then(|| unsafe { OwnedFd::from_raw_fd(fd) })
}

/// Whether the directory `dir` is on a local file system.
fn is_local(dir: &OwnedFd) -> bool {
    let mut stat = MaybeUninit::<libc::statfs>::uninit();
    // SAFETY: `dir` is open and `stat` has room for a `statfs`
    if unsafe { libc::fstatfs(dir.as_raw_fd(), stat.as_mut_ptr()) } != 0 {
        return false;
    }
    // SAFETY: `fstatfs` succeeded, so it filled `stat`
    let file_system = unsafe { stat.assume_init() }.f_type;
    // The magic numbers are 32 bits, in a field that is signed on some architectures
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    LOCAL_FILE_SYSTEMS.contains(&(file_system as u32))
}

/// `struct open_how` of `linux/openat2.h`.
#[repr(C)]
struct OpenHow {
    flags: u64,
    mode: u64,
    resolve: u64,
}

/// Open `path` under `root` for reading if every component of it is in the kernel's lookup cache
/// and on the file system of `root`.
fn open_cached(root: &OwnedFd, path: &CString) -> std::io::Result<std::fs::File> {
    let how = OpenHow {
        #[allow(clippy::cast_sign_loss)]
        flags: (libc::O_RDONLY | libc::O_CLOEXEC) as u64,
        mode: 0,
        resolve: libc::RESOLVE_CACHED | libc::RESOLVE_NO_XDEV,
    };
    // SAFETY: `path` is a C string and `how` an `open_how` of the size passed
    let fd = unsafe {
        libc::syscall(
            libc::SYS_openat2,
            root.as_raw_fd(),
            path.as_ptr(),
            &raw const how,
            size_of::<OpenHow>(),
        )
    };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `fd` is a new descriptor, owned by nothing else
    #[allow(clippy::cast_possible_truncation)]
    Ok(unsafe { std::fs::File::from_raw_fd(fd as RawFd) })
}

/// How the reads of an open file ask the kernel whether they would wait.
const NOWAIT: u8 = 0;
const CACHESTAT: u8 = 1;
const NEITHER: u8 = 2;

/// The reads of an open file, learning from the kernel's answers how to ask whether they would
/// wait.
#[derive(Debug)]
pub(crate) struct PageCacheReads(AtomicU8);

impl PageCacheReads {
    pub(crate) fn new() -> Self {
        Self(AtomicU8::new(NOWAIT))
    }

    /// Read `buf.len()` bytes of `fd` at `offset` into `buf`, if they are in the page cache.
    ///
    /// Returns `false`, with `buf` in an unspecified state, if the read would wait (or the kernel
    /// cannot tell). Returns an error if a read of data in the page cache fails.
    pub(crate) fn read_at(
        &self,
        fd: RawFd,
        buf: &mut [MaybeUninit<u8>],
        offset: u64,
    ) -> std::io::Result<bool> {
        if buf.is_empty() {
            return Ok(true);
        }
        if self.0.load(Ordering::Relaxed) == NOWAIT {
            match read_nowait(fd, buf, offset) {
                Nowait::Read(read) => return Ok(read == buf.len()),
                Nowait::WouldBlock => return Ok(false),
                Nowait::Error(err) => return Err(err),
                Nowait::Refused => self.0.store(CACHESTAT, Ordering::Relaxed),
            }
        }
        if self.0.load(Ordering::Relaxed) == CACHESTAT {
            match cached_pages(fd, offset, buf.len() as u64) {
                Cachestat::All => return read_cached(fd, buf, offset).map(|()| true),
                Cachestat::NotAll => return Ok(false),
                Cachestat::Unsupported => self.0.store(NEITHER, Ordering::Relaxed),
            }
        }
        Ok(false)
    }
}

impl PageCacheReads {
    /// Read the remaining bytes of `buffers` from `fd` at `offset`, if they are in the page cache,
    /// as [`read_at`](Self::read_at) does, with vectored reads.
    ///
    /// Returns `false`, with `buffers` possibly partly filled, if the read would wait.
    pub(crate) fn read_vectored_at(
        &self,
        fd: RawFd,
        buffers: &mut ReadIntoBuffers<'_, '_>,
        offset: u64,
    ) -> std::io::Result<bool> {
        if buffers.is_full() {
            return Ok(true);
        }
        let start = buffers.consumed();
        let at = |buffers: &ReadIntoBuffers<'_, '_>| offset + (buffers.consumed() - start) as u64;
        if self.0.load(Ordering::Relaxed) == NOWAIT {
            let mut scratch = Vec::new();
            while !buffers.is_full() {
                // A read starts after the gap before it
                if buffers.skip_gap().is_some() {
                    continue;
                }
                let iovecs = iovecs(buffers, &mut scratch);
                let length: usize = iovecs.iter().map(|iov| iov.iov_len).sum();
                match preadv2_nowait(fd, &iovecs, at(buffers)) {
                    Nowait::Read(read) => {
                        // SAFETY: the read wrote `read` bytes at the start of the unfilled bytes
                        unsafe { buffers.advance(read) };
                        if read < length {
                            // A short read stops at a page that is not cached (or, on Linux 5.9
                            // and 5.10, may stop early): the rest would wait
                            return Ok(false);
                        }
                    }
                    Nowait::WouldBlock => return Ok(false),
                    Nowait::Error(err) => return Err(err),
                    Nowait::Refused => {
                        self.0.store(CACHESTAT, Ordering::Relaxed);
                        break;
                    }
                }
            }
            if buffers.is_full() {
                return Ok(true);
            }
        }
        if self.0.load(Ordering::Relaxed) == CACHESTAT {
            // Each run read, not the long gaps skipped between them
            match cached_runs(fd, buffers, at(buffers)) {
                Cachestat::All => return read_vectored(fd, buffers, at(buffers)).map(|()| true),
                Cachestat::NotAll => return Ok(false),
                Cachestat::Unsupported => self.0.store(NEITHER, Ordering::Relaxed),
            }
        }
        Ok(false)
    }
}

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
        let pos = libc::off64_t::try_from(at)
            .map_err(|_| std::io::Error::from(std::io::ErrorKind::InvalidInput))?;
        let count = libc::c_int::try_from(iovecs.len()).expect("at most IOV_MAX");
        // SAFETY: each `iovec` is a writable buffer of `iov_len` bytes, which outlives the call
        let read = unsafe { libc::preadv64(fd, iovecs.as_ptr(), count, pos) };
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

/// `preadv2` with `RWF_NOWAIT` of `iovecs` at `offset`.
fn preadv2_nowait(fd: RawFd, iovecs: &[libc::iovec], offset: u64) -> Nowait {
    // x32 takes the offset in one register, which the call below does not pass
    if cfg!(all(target_arch = "x86_64", target_pointer_width = "32")) {
        return Nowait::Refused;
    }
    #[allow(clippy::cast_possible_truncation)]
    let (low, high) = (offset as libc::c_ulong, (offset >> 32) as libc::c_ulong);
    // SAFETY: each `iovec` is a writable buffer of `iov_len` bytes, which outlives the call
    let read = unsafe {
        libc::syscall(
            libc::SYS_preadv2,
            fd,
            iovecs.as_ptr(),
            iovecs.len() as libc::c_ulong,
            low,
            high,
            RWF_NOWAIT,
        )
    };
    if let Ok(read) = usize::try_from(read) {
        return Nowait::Read(read);
    }
    let err = std::io::Error::last_os_error();
    match err.raw_os_error() {
        // `EAGAIN`: not all cached; `EINTR`: the waiting read tries again
        Some(libc::EAGAIN | libc::EINTR) => Nowait::WouldBlock,
        // Kernels before 4.14 (or 4.6, without `preadv2`) and file systems without `RWF_NOWAIT`
        // (e.g. the Lustre client)
        Some(libc::EOPNOTSUPP | libc::ENOSYS) => Nowait::Refused,
        _ => Nowait::Error(err),
    }
}

enum Nowait {
    /// The bytes read, up to the first that is not cached.
    Read(usize),
    /// The first byte is not cached.
    WouldBlock,
    /// The file system or kernel refuses `RWF_NOWAIT`.
    Refused,
    Error(std::io::Error),
}

fn read_nowait(fd: RawFd, buf: &mut [MaybeUninit<u8>], offset: u64) -> Nowait {
    let iov = libc::iovec {
        iov_base: buf.as_mut_ptr().cast(),
        iov_len: buf.len(),
    };
    preadv2_nowait(fd, &[iov], offset)
}

enum Cachestat {
    /// Every page of the range is in the page cache.
    All,
    /// A page of the range is not in the page cache, or the kernel does not say for this file.
    NotAll,
    /// The kernel has no `cachestat`.
    Unsupported,
}

/// Whether the runs of the unread `buffers` (read at `offset`) are all in the page cache: the
/// buffers and the gaps between them, but not the gaps longer than their
/// [`max_read_gap`](ReadIntoBuffers::max_read_gap), which are not read, nor the gap before the
/// first.
fn cached_runs(fd: RawFd, buffers: &ReadIntoBuffers<'_, '_>, offset: u64) -> Cachestat {
    let max_read_gap = buffers.max_read_gap() as u64;
    let (mut at, mut run) = (offset, None::<(u64, u64)>);
    let mut runs = Vec::new();
    for (gap, len) in buffers.unread_parts() {
        let start = at + gap;
        run = match run {
            Some((run_start, _)) if gap <= max_read_gap => Some((run_start, start + len)),
            Some(done) => {
                runs.push(done);
                Some((start, start + len))
            }
            None => Some((start, start + len)),
        };
        at = start + len;
    }
    runs.extend(run);
    for (start, end) in runs.into_iter().filter(|(start, end)| end > start) {
        match cached_pages(fd, start, end - start) {
            Cachestat::All => {}
            other => return other,
        }
    }
    Cachestat::All
}

/// `struct cachestat_range` of `linux/mman.h`.
#[repr(C)]
struct CachestatRange {
    off: u64,
    len: u64,
}

/// `struct cachestat` of `linux/mman.h`.
#[repr(C)]
#[derive(Default)]
#[allow(clippy::struct_field_names)]
struct CachestatCounts {
    nr_cache: u64,
    nr_dirty: u64,
    nr_writeback: u64,
    nr_evicted: u64,
    nr_recently_evicted: u64,
}

/// Whether the `len` (non-zero) bytes of `fd` at `offset` are all in the page cache.
fn cached_pages(fd: RawFd, offset: u64, len: u64) -> Cachestat {
    let Some(sys_cachestat) = SYS_CACHESTAT else {
        return Cachestat::Unsupported;
    };
    let Some(last) = offset.checked_add(len - 1) else {
        return Cachestat::NotAll;
    };
    let page_size = page_size::get() as u64;
    let pages = last / page_size - offset / page_size + 1;
    let range = CachestatRange { off: offset, len };
    let mut counts = CachestatCounts::default();
    // SAFETY: `range` and `counts` are a `cachestat_range` and a `cachestat`
    let result = unsafe {
        libc::syscall(
            sys_cachestat,
            fd,
            &raw const range,
            &raw mut counts,
            0 as libc::c_uint,
        )
    };
    if result == 0 {
        return if counts.nr_cache >= pages {
            Cachestat::All
        } else {
            Cachestat::NotAll
        };
    }
    match std::io::Error::last_os_error().raw_os_error() {
        Some(libc::ENOSYS) => Cachestat::Unsupported,
        // `EPERM`: a file the caller neither owns nor may write; others: a file system without a
        // page cache
        _ => Cachestat::NotAll,
    }
}

/// Read all of `buf` of `fd` at `offset`, which is in the page cache.
fn read_cached(fd: RawFd, buf: &mut [MaybeUninit<u8>], offset: u64) -> std::io::Result<()> {
    let mut done = 0;
    while done < buf.len() {
        let rest = &mut buf[done..];
        let at = libc::off64_t::try_from(offset + done as u64)
            .map_err(|_| std::io::Error::from(std::io::ErrorKind::InvalidInput))?;
        // SAFETY: `rest` is a writable buffer of `rest.len()` bytes
        let read = unsafe { libc::pread64(fd, rest.as_mut_ptr().cast(), rest.len(), at) };
        match usize::try_from(read) {
            Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            Ok(read) => done += read,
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

#[cfg(test)]
#[allow(clippy::cast_possible_truncation)]
mod tests {
    use std::io::Write;

    use super::*;

    fn init(buf: &[MaybeUninit<u8>]) -> Vec<u8> {
        // SAFETY: the read filled `buf`
        buf.iter().map(|b| unsafe { b.assume_init() }).collect()
    }

    /// Whether `dir` is on a local file system whose pages are dropped from the page cache on
    /// request, where every check below must hold (not tmpfs, whose pages are the file).
    fn checks_hold(dir: &Path) -> bool {
        let Some(dir) = open_dir(dir).filter(is_local) else {
            return false;
        };
        let mut stat = MaybeUninit::<libc::statfs>::uninit();
        // SAFETY: `dir` is open and `stat` has room for a `statfs`
        if unsafe { libc::fstatfs(dir.as_raw_fd(), stat.as_mut_ptr()) } != 0 {
            return false;
        }
        // SAFETY: `fstatfs` succeeded, so it filled `stat`
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let file_system = unsafe { stat.assume_init() }.f_type as u32;
        file_system != 0x0102_1994
    }

    /// A read of a file just written (so in the page cache) is served; one of its pages dropped
    /// from the cache is not.
    #[test]
    fn reads_cached_data() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let mut file = tempfile::tempfile_in(dir.path())?;
        let data: Vec<u8> = (0..(1u32 << 20)).map(|i| i as u8).collect();
        file.write_all(&data)?;
        file.sync_all()?;
        let strict = checks_hold(dir.path());
        // `cachestat` first: a read with `RWF_NOWAIT` that misses may start reading ahead
        for mode in [CACHESTAT, NOWAIT] {
            let reads = PageCacheReads(AtomicU8::new(mode));
            let mut buf = vec![MaybeUninit::<u8>::uninit(); 4096];
            let offset = 8192 + u64::from(mode) * 4096;
            // Read normally first, so the pages are cached
            std::os::unix::fs::FileExt::read_exact_at(&file, &mut [0; 4096], offset)?;
            let served = reads.read_at(file.as_raw_fd(), &mut buf, offset)?;
            // A kernel without `cachestat` (before 6.5) serves no read with it
            assert!(served || !strict || reads.0.load(Ordering::Relaxed) == NEITHER);
            if served {
                assert_eq!(init(&buf), data[offset as usize..offset as usize + 4096]);
            }
            // Drop all of the file, as a large folio is dropped only whole
            // SAFETY: dropping clean pages from the cache changes no data
            unsafe {
                libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
            }
            let served = reads.read_at(file.as_raw_fd(), &mut buf, 1 << 19)?;
            assert!(!(served && strict));
            if served {
                assert_eq!(init(&buf), data[1 << 19..(1 << 19) + 4096]);
            }
            assert!(reads.read_at(file.as_raw_fd(), &mut [], 0)?);
        }
        Ok(())
    }

    /// A file whose path was just looked up opens without waiting on a local file system; a path
    /// that does not exist is missing.
    #[test]
    fn opens_cached_paths() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        std::fs::create_dir(dir.path().join("a"))?;
        std::fs::write(dir.path().join("a/file"), b"data")?;
        let opens = PageCacheOpens::new(dir.path());
        assert_eq!(opens.opens(), is_local(&open_dir(dir.path()).unwrap()));
        assert!(dir.path().join("a/file").exists());
        assert!(!dir.path().join("a/missing").exists());
        let strict = checks_hold(dir.path());
        match opens.open("a/file") {
            Open::File(file) => assert_eq!(std::io::read_to_string(file)?, "data"),
            Open::Missing => panic!("the file exists"),
            // Not a local file system, or a kernel before 5.12
            Open::WouldBlock => assert!(!strict || !opens.opens()),
        }
        match opens.open("a/missing") {
            Open::Missing => {}
            Open::File(_) => panic!("the file does not exist"),
            Open::WouldBlock => assert!(!strict || !opens.opens()),
        }
        // A path out of the root's file system would wait
        assert!(!matches!(opens.open("/proc/self/stat"), Open::File(_)));
        Ok(())
    }
}
