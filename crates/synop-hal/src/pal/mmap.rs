//! Cross-OS read-only file memory mapping (`OsMmapFile`) inside the `synop-hal::pal` OS firewall.
//!
//! - Unix (Linux / macOS / BSD): zero-copy POSIX `mmap(PROT_READ, MAP_PRIVATE)` + `munmap`.
//! - Windows: zero-copy Win32 `CreateFileMappingW(PAGE_READONLY)` + `MapViewOfFile(FILE_MAP_READ)`.
//! - Other targets (e.g., WASI): safe `Read::read_to_end` fallback.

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
            offset: isize,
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
                // SAFETY: `self.ptr` and `self.len` were returned by `mmap` and unmapped once on Drop.
                unsafe {
                    let _ = munmap(self.ptr, self.len);
                }
            }
        }
    }
}

#[cfg(windows)]
mod imp {
    use core::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::os::windows::io::AsRawHandle;

    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x0004;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileMappingW(
            h_file: *mut c_void,
            lp_file_mapping_attributes: *mut c_void,
            fl_protect: u32,
            dw_maximum_size_high: u32,
            dw_maximum_size_low: u32,
            lp_name: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(
            h_file_mapping_object: *mut c_void,
            dw_desired_access: u32,
            dw_file_offset_high: u32,
            dw_file_offset_low: u32,
            dw_number_of_bytes_to_map: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(lp_base_address: *const c_void) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    pub struct MmapInner {
        ptr: *mut c_void,
        len: usize,
    }

    // SAFETY: read-only file view is immutable and safe to share across threads.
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
            // SAFETY: valid Win32 file handle; mapping handle is closed immediately after view creation
            // (Win32 retains the section object while the mapped view remains open).
            let mapping = unsafe {
                CreateFileMappingW(
                    file.as_raw_handle() as *mut c_void,
                    core::ptr::null_mut(),
                    PAGE_READONLY,
                    0,
                    0,
                    core::ptr::null(),
                )
            };
            if mapping.is_null() {
                return Err(io::Error::last_os_error());
            }
            let ptr = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len) };
            let err = if ptr.is_null() {
                Some(io::Error::last_os_error())
            } else {
                None
            };
            unsafe {
                let _ = CloseHandle(mapping);
            }
            if let Some(e) = err {
                return Err(e);
            }
            Ok(Self { ptr, len })
        }

        #[inline]
        pub fn as_bytes(&self) -> &[u8] {
            if self.len == 0 {
                &[]
            } else {
                // SAFETY: `ptr` is a valid read-only mapped view of `len` bytes until Drop.
                unsafe { core::slice::from_raw_parts(self.ptr as *const u8, self.len) }
            }
        }
    }

    impl Drop for MmapInner {
        fn drop(&mut self) {
            if self.len > 0 && !self.ptr.is_null() {
                // SAFETY: `self.ptr` was returned by `MapViewOfFile` and unmapped once on Drop.
                unsafe {
                    let _ = UnmapViewOfFile(self.ptr as *const c_void);
                }
            }
        }
    }
}

#[cfg(not(any(unix, windows)))]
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

/// Cross-OS zero-copy read-only memory-mapped file handle backed by `synop-hal::pal`.
pub struct OsMmapFile {
    inner: imp::MmapInner,
}

impl OsMmapFile {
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
