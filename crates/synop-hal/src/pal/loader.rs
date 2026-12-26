//! Module `040`: Dynamic Loader, Non-Panicking Driver Probe & ZIP-Slip Path Firewall.
//!
//! Zero `#[cfg(target_os)]` in this module — all OS calls delegate to `037` (`OsPal`).

use core::ffi::{c_void, CStr};
use core::fmt;
use core::marker::PhantomData;
use core::ptr::NonNull;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::pal::backend::{OsPal, PalError, RawLibHandle};

/// Library search security policy (blocks CWD DLL hijacking).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LibrarySearchPolicy {
    SystemOnly = 0,
    SystemAndBundled = 1,
    ExplicitAbsPathOnly = 2,
}

impl LibrarySearchPolicy {
    pub const fn allows_relative_name(self) -> bool {
        !matches!(self, Self::ExplicitAbsPathOnly)
    }

    pub const fn allows_bundled_sidecar(self) -> bool {
        matches!(self, Self::SystemAndBundled)
    }

    pub const fn requires_explicit_abs_path(self) -> bool {
        matches!(self, Self::ExplicitAbsPathOnly)
    }
}

/// Non-null raw symbol pointer (`!Send + !Sync`) with compile-time function-pointer size/align check.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawSymbolPtr {
    ptr: NonNull<c_void>,
    _not_send_sync: PhantomData<*mut c_void>,
}

impl RawSymbolPtr {
    /// # Safety
    /// `ptr` must be a valid non-null symbol address from `dlsym`.
    #[inline]
    pub const unsafe fn from_non_null(ptr: NonNull<c_void>) -> Self {
        Self {
            ptr,
            _not_send_sync: PhantomData,
        }
    }

    #[inline]
    pub fn from_raw(ptr: *mut c_void) -> Option<Self> {
        NonNull::new(ptr).map(|nn| Self {
            ptr: nn,
            _not_send_sync: PhantomData,
        })
    }

    #[inline]
    pub const fn as_ptr(self) -> *mut c_void {
        self.ptr.as_ptr()
    }

    #[inline]
    pub const fn as_non_null(self) -> NonNull<c_void> {
        self.ptr
    }

    /// Transmutes the raw symbol pointer into an `extern "C" fn` type `F`.
    ///
    /// # Safety
    /// `F` must match the exact ABI signature of the resolved C symbol, and the owning
    /// [`DynamicLib`] must outlive any invocation of the returned function pointer.
    #[inline]
    pub unsafe fn transmute_fn<F: Copy>(self) -> F {
        const {
            assert!(core::mem::size_of::<F>() == core::mem::size_of::<usize>());
            assert!(core::mem::align_of::<F>() == core::mem::align_of::<usize>());
        }
        // SAFETY: compile-time const assert guarantees exact size & alignment match with `*mut c_void`.
        unsafe { core::mem::transmute_copy::<*mut c_void, F>(&self.ptr.as_ptr()) }
    }

    /// # Safety
    /// Symbol must point to static data of type `T` with proper alignment.
    #[inline]
    pub unsafe fn cast_data<T>(self) -> Option<NonNull<T>> {
        if (self.ptr.as_ptr() as usize) % core::mem::align_of::<T>() != 0 {
            return None;
        }
        Some(self.ptr.cast::<T>())
    }
}

/// RAII dynamically loaded shared library (`Send + Sync`).
///
/// Any `*ApiVTable` holding function pointers from this library MUST place `_lib: Arc<DynamicLib>`
/// as its **LAST** struct field (RFC 1857 drop order) so GPU contexts drop before `dlclose`.
pub struct DynamicLib {
    handle: RawLibHandle,
    resolved_path: PathBuf,
    policy: LibrarySearchPolicy,
    close_on_drop: bool,
}

// SAFETY: `RawLibHandle` is Send and `DynamicLib` transfers exclusive ownership of the handle.
unsafe impl Send for DynamicLib {}
// SAFETY: `RawLibHandle` is Sync and `DynamicLib` performs read-only `dlsym` lookups on shared references.
unsafe impl Sync for DynamicLib {}

impl fmt::Debug for DynamicLib {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DynamicLib")
            .field("resolved_path", &self.resolved_path)
            .field("policy", &self.policy)
            .finish()
    }
}

impl DynamicLib {
    pub fn open(name_or_path: &str, policy: LibrarySearchPolicy) -> Result<Self, LoaderError> {
        if name_or_path.contains('\0') {
            return Err(LoaderError::InteriorNul {
                input: name_or_path.to_owned(),
            });
        }
        if policy.requires_explicit_abs_path() && !Path::new(name_or_path).is_absolute() {
            return Err(LoaderError::PolicyViolation {
                path: name_or_path.to_owned(),
                policy,
                reason: "ExplicitAbsPathOnly requires an absolute path",
            });
        }
        let (handle, resolved_path) =
            OsPal::open_library(name_or_path, policy).map_err(|(pe, detail)| match pe {
                PalError::NotFound { .. } => LoaderError::LibraryNotFound {
                    name: name_or_path.to_owned(),
                    policy,
                    os_detail: detail,
                },
                PalError::InvalidArgument { raw }
                | PalError::PermissionDenied { raw }
                | PalError::SymbolNotFound { raw }
                | PalError::OsRaw { raw } => LoaderError::LoadFailed {
                    name: name_or_path.to_owned(),
                    policy,
                    os_code: raw,
                    os_detail: detail,
                },
            })?;
        Ok(Self {
            handle,
            resolved_path,
            policy,
            close_on_drop: true,
        })
    }

    pub fn open_arc(
        name_or_path: &str,
        policy: LibrarySearchPolicy,
    ) -> Result<Arc<Self>, LoaderError> {
        Ok(Arc::new(Self::open(name_or_path, policy)?))
    }

    pub fn open_explicit(abs_path: &Path) -> Result<Self, LoaderError> {
        let canonical = PathNormalizer::validate_explicit_library_path(abs_path)?;
        let s = canonical.to_str().ok_or(LoaderError::InvalidUtf8Path {
            detail: "library path is not valid UTF-8",
        })?;
        Self::open(s, LibrarySearchPolicy::ExplicitAbsPathOnly)
    }

    pub fn get_symbol(&self, symbol: &CStr) -> Result<RawSymbolPtr, LoaderError> {
        // SAFETY: `self.handle` is guaranteed live for `&self`.
        let nn = unsafe { OsPal::resolve_symbol(&self.handle, symbol) }.map_err(|_| {
            LoaderError::SymbolNotFound {
                library: self.resolved_path.clone(),
                symbol: symbol.to_string_lossy().into_owned(),
            }
        })?;
        // SAFETY: `nn` came directly from `dlsym`.
        Ok(unsafe { RawSymbolPtr::from_non_null(nn) })
    }

    pub fn try_get_symbol(&self, symbol: &CStr) -> Option<RawSymbolPtr> {
        self.get_symbol(symbol).ok()
    }

    pub fn resolver(self: &Arc<Self>) -> SymbolResolver {
        SymbolResolver::new(Arc::clone(self))
    }

    pub fn resolved_path(&self) -> &Path {
        &self.resolved_path
    }

    pub const fn policy(&self) -> LibrarySearchPolicy {
        self.policy
    }

    pub const fn raw_handle(&self) -> NonNull<c_void> {
        self.handle.0
    }
}

impl Drop for DynamicLib {
    fn drop(&mut self) {
        if self.close_on_drop {
            // SAFETY: `DynamicLib` owns this handle exclusively upon final Arc drop.
            unsafe { OsPal::close_library(self.handle) };
        }
    }
}

/// Retains an `Arc<DynamicLib>` while resolving typed C symbols.
#[derive(Debug, Clone)]
pub struct SymbolResolver {
    lib: Arc<DynamicLib>,
}

impl SymbolResolver {
    pub const fn new(lib: Arc<DynamicLib>) -> Self {
        Self { lib }
    }

    pub fn library(&self) -> &Arc<DynamicLib> {
        &self.lib
    }

    pub fn into_library(self) -> Arc<DynamicLib> {
        self.lib
    }

    pub fn resolve_raw(&self, symbol: &CStr) -> Result<RawSymbolPtr, LoaderError> {
        self.lib.get_symbol(symbol)
    }

    pub fn resolve_optional_raw(&self, symbol: &CStr) -> Option<RawSymbolPtr> {
        self.lib.try_get_symbol(symbol)
    }

    /// # Safety
    /// `F` must match the exact C ABI signature of `symbol`.
    pub unsafe fn resolve_fn<F: Copy>(&self, symbol: &CStr) -> Result<F, LoaderError> {
        let raw = self.resolve_raw(symbol)?;
        // SAFETY: delegated to caller's ABI contract.
        Ok(unsafe { raw.transmute_fn::<F>() })
    }

    /// # Safety
    /// `F` must match the exact C ABI signature of `symbol`.
    pub unsafe fn resolve_optional_fn<F: Copy>(&self, symbol: &CStr) -> Option<F> {
        let raw = self.resolve_optional_raw(symbol)?;
        // SAFETY: delegated to caller's ABI contract.
        Some(unsafe { raw.transmute_fn::<F>() })
    }

    pub fn verify_all_present(&self, symbols: &[&'static CStr]) -> Result<(), LoaderError> {
        for &sym in symbols {
            let _ = self.resolve_raw(sym)?;
        }
        Ok(())
    }
}

/// Callback signature used to query a dynamically loaded driver's ABI version.
pub type AbiProbeFn = fn(&SymbolResolver) -> Result<u32, LoaderError>;

/// Declarative, non-panicking driver probe specification (`Copy`).
#[derive(Clone, Copy)]
pub struct DriverProbeSpec {
    pub driver_name: &'static str,
    pub linux_candidates: &'static [&'static str],
    pub windows_candidates: &'static [&'static str],
    pub macos_candidates: &'static [&'static str],
    pub required_symbols: &'static [&'static CStr],
    pub abi_probe_fn: Option<AbiProbeFn>,
    pub min_abi_version: u32,
    pub policy: LibrarySearchPolicy,
}

impl fmt::Debug for DriverProbeSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DriverProbeSpec")
            .field("driver_name", &self.driver_name)
            .field("min_abi_version", &self.min_abi_version)
            .field("policy", &self.policy)
            .finish()
    }
}

impl DriverProbeSpec {
    pub fn candidates_for_current_os(&self) -> &'static [&'static str] {
        OsPal::select_os_candidates(
            self.linux_candidates,
            self.windows_candidates,
            self.macos_candidates,
        )
    }

    /// Single-open TOCTOU-free probe: moves the opened `Arc<DynamicLib>` directly into `Found`.
    pub fn probe(&self) -> DriverProbeResult {
        let candidates = self.candidates_for_current_os();
        for &cand in candidates {
            let Ok(lib) = DynamicLib::open_arc(cand, self.policy) else {
                continue;
            };
            let resolver = lib.resolver();
            for &sym in self.required_symbols {
                if resolver.resolve_optional_raw(sym).is_none() {
                    return DriverProbeResult::IncompatibleAbi {
                        driver_name: self.driver_name,
                        path: lib.resolved_path().to_path_buf(),
                        found_abi_version: None,
                        min_required_abi: self.min_abi_version,
                        missing_symbol: Some(sym),
                    };
                }
            }
            let abi_version = if let Some(probe_fn) = self.abi_probe_fn {
                match probe_fn(&resolver) {
                    Ok(v) if v >= self.min_abi_version => v,
                    Ok(v) => {
                        return DriverProbeResult::IncompatibleAbi {
                            driver_name: self.driver_name,
                            path: lib.resolved_path().to_path_buf(),
                            found_abi_version: Some(v),
                            min_required_abi: self.min_abi_version,
                            missing_symbol: None,
                        };
                    }
                    Err(_) => {
                        return DriverProbeResult::IncompatibleAbi {
                            driver_name: self.driver_name,
                            path: lib.resolved_path().to_path_buf(),
                            found_abi_version: None,
                            min_required_abi: self.min_abi_version,
                            missing_symbol: None,
                        };
                    }
                }
            } else {
                self.min_abi_version
            };
            let path = lib.resolved_path().to_path_buf();
            return DriverProbeResult::Found {
                lib,
                path,
                abi_version,
            };
        }
        DriverProbeResult::NotInstalled {
            driver_name: self.driver_name,
            tried_candidates: candidates,
        }
    }

    pub fn probe_explicit(&self, abs_path: &Path) -> DriverProbeResult {
        let Ok(lib) = DynamicLib::open_explicit(abs_path).map(Arc::new) else {
            return DriverProbeResult::NotInstalled {
                driver_name: self.driver_name,
                tried_candidates: &[],
            };
        };
        let resolver = lib.resolver();
        for &sym in self.required_symbols {
            if resolver.resolve_optional_raw(sym).is_none() {
                return DriverProbeResult::IncompatibleAbi {
                    driver_name: self.driver_name,
                    path: lib.resolved_path().to_path_buf(),
                    found_abi_version: None,
                    min_required_abi: self.min_abi_version,
                    missing_symbol: Some(sym),
                };
            }
        }
        let abi_version = match self.abi_probe_fn {
            Some(f) => match f(&resolver) {
                Ok(v) if v >= self.min_abi_version => v,
                Ok(v) => {
                    return DriverProbeResult::IncompatibleAbi {
                        driver_name: self.driver_name,
                        path: lib.resolved_path().to_path_buf(),
                        found_abi_version: Some(v),
                        min_required_abi: self.min_abi_version,
                        missing_symbol: None,
                    };
                }
                Err(_) => {
                    return DriverProbeResult::IncompatibleAbi {
                        driver_name: self.driver_name,
                        path: lib.resolved_path().to_path_buf(),
                        found_abi_version: None,
                        min_required_abi: self.min_abi_version,
                        missing_symbol: None,
                    };
                }
            },
            None => self.min_abi_version,
        };
        let path = lib.resolved_path().to_path_buf();
        DriverProbeResult::Found {
            lib,
            path,
            abi_version,
        }
    }
}

/// Non-panicking outcome of [`DriverProbeSpec::probe`].
#[derive(Debug)]
pub enum DriverProbeResult {
    Found {
        lib: Arc<DynamicLib>,
        path: PathBuf,
        abi_version: u32,
    },
    NotInstalled {
        driver_name: &'static str,
        tried_candidates: &'static [&'static str],
    },
    IncompatibleAbi {
        driver_name: &'static str,
        path: PathBuf,
        found_abi_version: Option<u32>,
        min_required_abi: u32,
        missing_symbol: Option<&'static CStr>,
    },
}

impl DriverProbeResult {
    pub const fn is_found(&self) -> bool {
        matches!(self, Self::Found { .. })
    }

    pub fn into_lib(self) -> Option<(Arc<DynamicLib>, u32)> {
        match self {
            Self::Found {
                lib, abi_version, ..
            } => Some((lib, abi_version)),
            _ => None,
        }
    }

    pub const fn abi_version(&self) -> Option<u32> {
        match *self {
            Self::Found { abi_version, .. } => Some(abi_version),
            _ => None,
        }
    }

    pub fn path(&self) -> Option<&Path> {
        match self {
            Self::Found { path, .. } | Self::IncompatibleAbi { path, .. } => Some(path.as_path()),
            Self::NotInstalled { .. } => None,
        }
    }
}

/// ZIP-Slip & explicit library path security firewall (`0B` ZST).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PathNormalizer;

impl PathNormalizer {
    pub const MAX_SAFE_REL_PATH_BYTES: usize = 4096;

    pub fn is_windows_reserved_component(component: &str) -> bool {
        let stem = component.split('.').next().unwrap_or(component);
        let upper = stem.to_ascii_uppercase();
        matches!(
            upper.as_str(),
            "CON"
                | "PRN"
                | "AUX"
                | "NUL"
                | "COM1"
                | "COM2"
                | "COM3"
                | "COM4"
                | "COM5"
                | "COM6"
                | "COM7"
                | "COM8"
                | "COM9"
                | "LPT1"
                | "LPT2"
                | "LPT3"
                | "LPT4"
                | "LPT5"
                | "LPT6"
                | "LPT7"
                | "LPT8"
                | "LPT9"
        )
    }

    pub fn validate_archive_entry(raw: &str) -> Result<(), LoaderError> {
        if raw.is_empty() || raw.len() > Self::MAX_SAFE_REL_PATH_BYTES {
            return Err(LoaderError::PathTraversal {
                raw_path: raw.to_owned(),
                reason: "empty or exceeds 4096-byte limit",
            });
        }
        if raw.bytes().any(|b| b < 0x20 || b == b'\\' || b == b':') {
            return Err(LoaderError::PathTraversal {
                raw_path: raw.to_owned(),
                reason: "contains control byte, backslash, or drive/ADS colon",
            });
        }
        if raw.starts_with('/') {
            return Err(LoaderError::PathTraversal {
                raw_path: raw.to_owned(),
                reason: "leading slash not allowed in archive entry",
            });
        }
        for seg in raw.split('/') {
            if seg.is_empty()
                || seg == "."
                || seg == ".."
                || seg.ends_with('.')
                || seg.ends_with(' ')
                || Self::is_windows_reserved_component(seg)
            {
                return Err(LoaderError::PathTraversal {
                    raw_path: raw.to_owned(),
                    reason: "invalid or traversal path segment",
                });
            }
        }
        Ok(())
    }

    pub fn normalize_archive_entry(raw: &str) -> Result<String, LoaderError> {
        Self::validate_archive_entry(raw)?;
        Ok(raw.to_owned())
    }

    pub fn join_confined(base_dir: &Path, archive_entry: &str) -> Result<PathBuf, LoaderError> {
        let norm = Self::normalize_archive_entry(archive_entry)?;
        let joined = base_dir.join(&norm);
        if joined.exists() && OsPal::is_symlink_or_reparse_point(&joined).unwrap_or(false) {
            return Err(LoaderError::SymlinkEscape { path: joined });
        }
        Ok(joined)
    }

    pub fn validate_explicit_library_path(path: &Path) -> Result<PathBuf, LoaderError> {
        if !path.is_absolute() {
            return Err(LoaderError::PolicyViolation {
                path: path.display().to_string(),
                policy: LibrarySearchPolicy::ExplicitAbsPathOnly,
                reason: "explicit library path must be absolute",
            });
        }
        OsPal::canonicalize_explicit_library_path(path)
            .map_err(|e| LoaderError::from_pal_error(e, "canonicalize_explicit_library_path"))
    }
}

/// Loader error type (`Display + Error + Send + Sync`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoaderError {
    LibraryNotFound {
        name: String,
        policy: LibrarySearchPolicy,
        os_detail: String,
    },
    LoadFailed {
        name: String,
        policy: LibrarySearchPolicy,
        os_code: i32,
        os_detail: String,
    },
    SymbolNotFound {
        library: PathBuf,
        symbol: String,
    },
    IncompatibleAbi {
        driver_name: &'static str,
        found_version: Option<u32>,
        min_required: u32,
    },
    PolicyViolation {
        path: String,
        policy: LibrarySearchPolicy,
        reason: &'static str,
    },
    PathTraversal {
        raw_path: String,
        reason: &'static str,
    },
    SymlinkEscape {
        path: PathBuf,
    },
    InteriorNul {
        input: String,
    },
    InvalidUtf8Path {
        detail: &'static str,
    },
}

impl LoaderError {
    pub fn from_pal_error(err: PalError, ctx: &str) -> Self {
        Self::LoadFailed {
            name: ctx.to_owned(),
            policy: LibrarySearchPolicy::SystemOnly,
            os_code: match err {
                PalError::NotFound { raw }
                | PalError::SymbolNotFound { raw }
                | PalError::PermissionDenied { raw }
                | PalError::InvalidArgument { raw }
                | PalError::OsRaw { raw } => raw,
            },
            os_detail: err.to_string(),
        }
    }
}

impl fmt::Display for LoaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LibraryNotFound {
                name,
                policy,
                os_detail,
            } => write!(f, "library '{name}' not found ({policy:?}): {os_detail}"),
            Self::LoadFailed {
                name,
                os_code,
                os_detail,
                ..
            } => write!(f, "failed to load '{name}' (code={os_code}): {os_detail}"),
            Self::SymbolNotFound { library, symbol } => {
                write!(f, "symbol '{symbol}' not found in {}", library.display())
            }
            Self::IncompatibleAbi {
                driver_name,
                found_version,
                min_required,
            } => write!(
                f,
                "driver '{driver_name}' ABI incompatible (found={found_version:?}, min={min_required})"
            ),
            Self::PolicyViolation {
                path,
                policy,
                reason,
            } => write!(f, "library policy violation ({policy:?}) for '{path}': {reason}"),
            Self::PathTraversal { raw_path, reason } => {
                write!(f, "path traversal blocked for '{raw_path}': {reason}")
            }
            Self::SymlinkEscape { path } => {
                write!(f, "symlink escape blocked at {}", path.display())
            }
            Self::InteriorNul { input } => write!(f, "interior NUL byte in '{input}'"),
            Self::InvalidUtf8Path { detail } => write!(f, "invalid UTF-8 path: {detail}"),
        }
    }
}

impl std::error::Error for LoaderError {}
