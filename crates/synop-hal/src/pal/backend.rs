//! Module `037`: OS Firewall Boundary (`dlopen`/`dlsym`/`dlclose`, fork epoch, PAL errors).
//!
//! Isolates all `#[cfg(target_os)]` and raw POSIX/OS FFI behind a zero-dependency boundary.

use core::ffi::{c_char, c_int, c_void, CStr};
use core::fmt;
use core::ptr::NonNull;
use std::ffi::CString;
use std::path::{Path, PathBuf};

use crate::pal::loader::LibrarySearchPolicy;

/// 2-byte NUMA node identifier (`u16::MAX` = unspecified).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct NumaNodeId(pub u16);

impl NumaNodeId {
    pub const UNSPECIFIED: Self = Self(u16::MAX);
}

/// 1-byte huge page allocation policy.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum HugePagePolicy {
    #[default]
    Default = 0,
    PreferTransparent = 1,
    Explicit2MiB = 2,
    Never = 3,
}

/// Process-lifetime fork epoch stamp (`(pid, generation)`) guarding GPU contexts across `fork()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ForkEpochStamp {
    pub pid: u32,
    pub epoch: u64,
}

impl ForkEpochStamp {
    #[inline]
    pub fn current() -> Self {
        let pid = std::process::id();
        Self {
            pid,
            epoch: pid as u64,
        }
    }

    #[inline]
    pub fn verify_current(self) -> Result<(), (u64, u64)> {
        let cur = Self::current();
        if cur.pid == self.pid && cur.epoch == self.epoch {
            Ok(())
        } else {
            Err((self.epoch, cur.epoch))
        }
    }
}

/// Opaque OS shared-library handle (`*mut c_void` from `dlopen`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawLibHandle(pub NonNull<c_void>);

// SAFETY: OS library handles (`dlopen` / `HMODULE`) are process-global opaque handles safe to send across threads.
unsafe impl Send for RawLibHandle {}
// SAFETY: OS library handles (`dlopen` / `HMODULE`) are safe to share across threads for concurrent symbol lookup.
unsafe impl Sync for RawLibHandle {}

/// Compact 24-byte PAL error enum (`Copy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PalError {
    NotFound { raw: i32 },
    SymbolNotFound { raw: i32 },
    PermissionDenied { raw: i32 },
    InvalidArgument { raw: i32 },
    OsRaw { raw: i32 },
}

impl fmt::Display for PalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NotFound { raw } => write!(f, "PAL resource not found (raw={raw})"),
            Self::SymbolNotFound { raw } => write!(f, "PAL symbol not found (raw={raw})"),
            Self::PermissionDenied { raw } => write!(f, "PAL permission denied (raw={raw})"),
            Self::InvalidArgument { raw } => write!(f, "PAL invalid argument (raw={raw})"),
            Self::OsRaw { raw } => write!(f, "PAL OS error (raw={raw})"),
        }
    }
}

impl std::error::Error for PalError {}

/// OS Platform Abstraction Layer backend (POSIX `dlopen`/`dlsym`/`dlclose`, zero external crates).
pub struct OsPal;

#[cfg(windows)]
mod win32_dl {
    use super::*;

    #[repr(C)]
    pub struct SystemInfo {
        pub oem_id: u32,
        pub page_size: u32,
        pub min_app_addr: *mut c_void,
        pub max_app_addr: *mut c_void,
        pub active_proc_mask: usize,
        pub number_of_processors: u32,
        pub processor_type: u32,
        pub alloc_granularity: u32,
        pub processor_level: u16,
        pub processor_revision: u16,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        pub fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
        pub fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
        pub fn GetLastError() -> u32;
        pub fn GetSystemInfo(lp_system_info: *mut SystemInfo);
    }
}

#[cfg(unix)]
mod unix_dl {
    use super::*;

    pub const RTLD_NOW: c_int = 0x0002;
    pub const RTLD_LOCAL: c_int = 0x0000;

    unsafe extern "C" {
        pub fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        pub fn dlclose(handle: *mut c_void) -> c_int;
        pub fn dlerror() -> *const c_char;
    }

    pub fn last_dlerror() -> String {
        // SAFETY: `dlerror` returns either NULL or a NUL-terminated error string owned by libdl.
        let p = unsafe { dlerror() };
        if p.is_null() {
            String::new()
        } else {
            // SAFETY: non-null pointer returned by `dlerror` is a valid C string until next dl* call.
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        }
    }
}

impl OsPal {
    pub fn select_os_candidates<'a>(
        linux: &'a [&'static str],
        windows: &'a [&'static str],
        macos: &'a [&'static str],
    ) -> &'a [&'static str] {
        #[cfg(target_os = "linux")]
        {
            let _ = (windows, macos);
            linux
        }
        #[cfg(target_os = "windows")]
        {
            let _ = (linux, macos);
            windows
        }
        #[cfg(target_os = "macos")]
        {
            let _ = (linux, windows);
            macos
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
        {
            let _ = (linux, windows, macos);
            &[]
        }
    }

    pub fn open_library(
        name_or_path: &str,
        policy: LibrarySearchPolicy,
    ) -> Result<(RawLibHandle, PathBuf), (PalError, String)> {
        if policy.requires_explicit_abs_path() && !Path::new(name_or_path).is_absolute() {
            return Err((
                PalError::InvalidArgument { raw: 22 },
                "ExplicitAbsPathOnly policy requires an absolute path".to_owned(),
            ));
        }
        let c_name = CString::new(name_or_path).map_err(|_| {
            (
                PalError::InvalidArgument { raw: 22 },
                "interior NUL byte in library path".to_owned(),
            )
        })?;

        #[cfg(unix)]
        {
            // Clear stale dlerror before dlopen.
            let _ = unix_dl::last_dlerror();
            // SAFETY: `c_name` is a valid NUL-terminated CString; RTLD_NOW | RTLD_LOCAL isolates symbols.
            let ptr = unsafe { unix_dl::dlopen(c_name.as_ptr(), unix_dl::RTLD_NOW | unix_dl::RTLD_LOCAL) };
            match NonNull::new(ptr) {
                Some(nn) => Ok((RawLibHandle(nn), PathBuf::from(name_or_path))),
                None => {
                    let detail = unix_dl::last_dlerror();
                    Err((PalError::NotFound { raw: 2 }, detail))
                }
            }
        }
        #[cfg(windows)]
        {
            let _ = c_name;
            let wide: Vec<u16> = name_or_path.encode_utf16().chain(core::iter::once(0)).collect();
            // SAFETY: `wide` is a valid NUL-terminated UTF-16 path.
            let ptr = unsafe { win32_dl::LoadLibraryW(wide.as_ptr()) };
            match NonNull::new(ptr) {
                Some(nn) => Ok((RawLibHandle(nn), PathBuf::from(name_or_path))),
                None => {
                    // SAFETY: `GetLastError` reads thread-local Win32 error code.
                    let code = unsafe { win32_dl::GetLastError() } as i32;
                    Err((
                        PalError::NotFound { raw: code },
                        format!("LoadLibraryW failed with Win32 error {code}"),
                    ))
                }
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = c_name;
            Err((
                PalError::NotFound { raw: 2 },
                "dynamic loading unsupported on this target".to_owned(),
            ))
        }
    }

    /// # Safety
    /// `handle` must be a valid live shared-library handle returned by [`Self::open_library`].
    pub unsafe fn resolve_symbol(
        handle: &RawLibHandle,
        symbol: &CStr,
    ) -> Result<NonNull<c_void>, PalError> {
        #[cfg(unix)]
        {
            // SAFETY: caller guarantees `handle` is live and `symbol` is a valid CStr.
            let ptr = unsafe { unix_dl::dlsym(handle.0.as_ptr(), symbol.as_ptr()) };
            NonNull::new(ptr).ok_or(PalError::SymbolNotFound { raw: 2 })
        }
        #[cfg(windows)]
        {
            // SAFETY: caller guarantees `handle` is a live HMODULE and `symbol` is a valid CStr.
            let ptr = unsafe { win32_dl::GetProcAddress(handle.0.as_ptr(), symbol.as_ptr()) };
            NonNull::new(ptr).ok_or_else(|| {
                let code = unsafe { win32_dl::GetLastError() } as i32;
                PalError::SymbolNotFound { raw: code }
            })
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (handle, symbol);
            Err(PalError::SymbolNotFound { raw: 2 })
        }
    }

    /// # Safety
    /// `handle` must be a valid handle that will not be used again after closing.
    pub unsafe fn close_library(handle: RawLibHandle) {
        #[cfg(unix)]
        {
            // SAFETY: caller guarantees unique ownership at drop time.
            let _ = unsafe { unix_dl::dlclose(handle.0.as_ptr()) };
        }
        #[cfg(windows)]
        {
            // SAFETY: caller guarantees unique ownership of HMODULE at drop time.
            let _ = unsafe { win32_dl::FreeLibrary(handle.0.as_ptr()) };
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = handle;
        }
    }

    pub fn canonicalize_explicit_library_path(path: &Path) -> Result<PathBuf, PalError> {
        if !path.is_absolute() {
            return Err(PalError::InvalidArgument { raw: 22 });
        }
        std::fs::canonicalize(path).map_err(|_| PalError::NotFound { raw: 2 })
    }

    pub fn is_symlink_or_reparse_point(path: &Path) -> Result<bool, PalError> {
        let meta = std::fs::symlink_metadata(path).map_err(|_| PalError::NotFound { raw: 2 })?;
        Ok(meta.file_type().is_symlink())
    }

    /// Queries the OS virtual memory page size in bytes (`sysconf` on POSIX, `GetSystemInfo` on Windows).
    pub fn os_page_size() -> usize {
        #[cfg(unix)]
        {
            extern "C" {
                fn sysconf(name: c_int) -> isize;
            }
            #[cfg(target_os = "linux")]
            const SC_PAGESIZE: c_int = 30;
            #[cfg(target_os = "macos")]
            const SC_PAGESIZE: c_int = 29;
            #[cfg(not(any(target_os = "linux", target_os = "macos")))]
            const SC_PAGESIZE: c_int = 30;
            // SAFETY: `sysconf(_SC_PAGESIZE)` is async-signal-safe and takes no pointers.
            let sz = unsafe { sysconf(SC_PAGESIZE) };
            if sz > 0 { sz as usize } else { 4096 }
        }
        #[cfg(windows)]
        {
            let mut info = core::mem::MaybeUninit::<win32_dl::SystemInfo>::zeroed();
            // SAFETY: `info` is a valid out-pointer to `SYSTEM_INFO`.
            unsafe {
                win32_dl::GetSystemInfo(info.as_mut_ptr());
                let sz = info.assume_init().page_size as usize;
                if sz > 0 { sz } else { 4096 }
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            4096
        }
    }
}

/// Zero-crate OS CSPRNG facade (`042::pal::Csprng`) backed by `/dev/urandom` on Unix.
pub struct Csprng;

impl Csprng {
    /// Fills `buf` with cryptographically secure random bytes from the OS.
    pub fn fill_bytes(buf: &mut [u8]) -> Result<(), PalError> {
        if buf.is_empty() {
            return Ok(());
        }
        #[cfg(unix)]
        {
            use std::io::Read;
            let mut f = std::fs::File::open("/dev/urandom")
                .map_err(|e| PalError::OsRaw { raw: e.raw_os_error().unwrap_or(5) })?;
            f.read_exact(buf)
                .map_err(|e| PalError::OsRaw { raw: e.raw_os_error().unwrap_or(5) })?;
            Ok(())
        }
        #[cfg(not(unix))]
        {
            let _ = buf;
            Err(PalError::NotFound { raw: 38 })
        }
    }

    /// Draws an unbiased 64-bit seed from OS entropy.
    pub fn next_u64() -> Result<u64, PalError> {
        let mut bytes = [0u8; 8];
        Self::fill_bytes(&mut bytes)?;
        Ok(u64::from_le_bytes(bytes))
    }

    /// Draws a 64-bit Philox4x32 key pair `[u32; 2]` from OS entropy.
    pub fn next_philox_key() -> Result<[u32; 2], PalError> {
        let mut bytes = [0u8; 8];
        Self::fill_bytes(&mut bytes)?;
        Ok([
            u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        ])
    }
}
