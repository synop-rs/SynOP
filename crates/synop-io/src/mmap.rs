//! Zero-external-dependency POSIX read-only `mmap` wrapper (`MmapFile`)
//! enabling zero-copy checkpoint parsing (`Safetensors` v1 and `GGUF` v3) directly from OS page cache.

use std::fs::File;
use std::io;
use std::path::Path;

#[cfg(unix)]
mod imp {
    use core::ffi::{c_int, c_void};
    use std::fs::File;
    use std::io;
    use std::os::unix::io::AsRawFd;

    const PROT_READ: c_int = 1;
    const MAP_PRIVATE: c_int = 2;

    extern "C" {
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> c_int;
    }

    pub struct MmapInner {
        ptr: *mut c_void,
        len: usize,
    }

    // SAFETY: read-only private mapping is immutable and safe to share across threads.
    unsafe impl Send for MmapInner {}
    unsafe impl Sync for MmapInner {}

    impl MmapInner {
        pub fn from_file(file: &File, len: usize) -> io::Result<Self> {
            if len == 0 {
                return Ok(Self {
                    ptr: core::ptr::null_mut(),
                    len: 0,
                });
            }
            // SAFETY: valid file descriptor, non-zero length, read-only private mapping.
            let ptr = unsafe {
                mmap(
                    core::ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr == usize::MAX as *mut c_void {
                return Err(io::Error::last_os_error());
            }
            Ok(Self { ptr, len })
        }

        #[inline]
        pub fn as_bytes(&self) -> &[u8] {
            if self.len == 0 {
                &[]
            } else {
                // SAFETY: `ptr` is a valid read-only mapping of `len` bytes until Drop.
                unsafe { core::slice::from_raw_parts(self.ptr as *const u8, self.len) }
            }
        }
    }

    impl Drop for MmapInner {
        fn drop(&mut self) {
            if self.len > 0 && !self.ptr.is_null() {
                // SAFETY: `self.ptr` and `self.len` were returned by a successful `mmap` call in
                // `from_file` and are unmapped at most once when `MmapInner` is dropped.
                unsafe {
                    let _ = munmap(self.ptr, self.len);
                }
            }
        }
    }
}

#[cfg(not(unix))]
mod imp {
    use std::fs::File;
    use std::io::{self, Read};

    pub struct MmapInner {
        buf: Vec<u8>,
    }

    impl MmapInner {
        pub fn from_file(file: &File, len: usize) -> io::Result<Self> {
            let mut f = file.try_clone()?;
            let mut buf = Vec::with_capacity(len);
            f.read_to_end(&mut buf)?;
            Ok(Self { buf })
        }

        #[inline]
        pub fn as_bytes(&self) -> &[u8] {
            &self.buf
        }
    }
}

/// Read-only memory-mapped file handle (`MAP_PRIVATE | PROT_READ` on Unix).
pub struct MmapFile {
    inner: imp::MmapInner,
}

impl MmapFile {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        let inner = imp::MmapInner::from_file(&file, len)?;
        Ok(Self { inner })
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        self.inner.as_bytes()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.inner.as_bytes().len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
