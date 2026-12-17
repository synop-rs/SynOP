//! Pure C99 ABI PanicFirewall & `dlclose`-safe `Copy` TLS `ErrorSlot` (1032 bytes).
//!
//! Guarantees that no Rust panic ever unwinds across `extern "C"` and that every NULL pointer
//! or non-finite value crossing the C/C++ boundary is converted into a structured `SynopStatus`
//! error code + UTF-8 diagnostic message.

use core::cell::Cell;
use core::ffi::c_char;
use core::ptr::NonNull;
use std::panic::{catch_unwind, AssertUnwindSafe};

use synop_compute::ComputeError;

/// Fixed-width C99 ABI status code (0 = OK).
pub type SynopStatus = u32;

pub const SYNOP_OK: SynopStatus = 0;
pub const SYNOP_ERR_NULL_POINTER: SynopStatus = 1;
pub const SYNOP_ERR_INVALID_ARG: SynopStatus = 2;
pub const SYNOP_ERR_NON_FINITE: SynopStatus = 3;
pub const SYNOP_ERR_OUT_OF_DOMAIN: SynopStatus = 4;
pub const SYNOP_ERR_COMPUTE: SynopStatus = 5;
pub const SYNOP_ERR_RL: SynopStatus = 6;
pub const SYNOP_ERR_PANIC: SynopStatus = 255;

/// `1032`-byte `Copy` (`!needs_drop`) TLS error slot, safe across `dlclose`/`FreeLibrary`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ErrorSlot {
    pub code: SynopStatus,
    pub len: u32,
    pub msg: [u8; 1024],
}

const _: () = {
    assert!(core::mem::size_of::<ErrorSlot>() == 1032);
    assert!(!core::mem::needs_drop::<ErrorSlot>());
};

impl ErrorSlot {
    pub const EMPTY: Self = Self {
        code: SYNOP_OK,
        len: 0,
        msg: [0u8; 1024],
    };

    pub fn from_error(code: SynopStatus, text: &str) -> Self {
        let mut slot = Self {
            code,
            len: 0,
            msg: [0u8; 1024],
        };
        let bytes = text.as_bytes();
        // Reserve at least 1 byte for NUL terminator.
        let copy_len = bytes.len().min(1023);
        slot.msg[..copy_len].copy_from_slice(&bytes[..copy_len]);
        slot.msg[copy_len] = 0;
        slot.len = copy_len as u32;
        slot
    }
}

thread_local! {
    static LAST_ERROR: Cell<ErrorSlot> = const { Cell::new(ErrorSlot::EMPTY) };
    // Stable NUL-terminated buffer returned by `synop_last_error_utf8` until the next FFI error on this thread.
    static LAST_ERROR_BUF: core::cell::UnsafeCell<[u8; 1024]> = const { core::cell::UnsafeCell::new([0u8; 1024]) };
}

pub(crate) type FfiResult<T> = Result<T, (SynopStatus, String)>;

#[inline]
pub(crate) fn clear_last_error() {
    LAST_ERROR.with(|slot| slot.set(ErrorSlot::EMPTY));
}

#[inline]
pub(crate) fn set_last_error(code: SynopStatus, msg: &str) -> SynopStatus {
    let entry = ErrorSlot::from_error(code, msg);
    LAST_ERROR.with(|slot| slot.set(entry));
    LAST_ERROR_BUF.with(|buf| {
        // SAFETY: `LAST_ERROR_BUF` is thread-local and only mutated synchronously on this thread
        // inside `set_last_error`; no reference is held across calls.
        unsafe {
            (*buf.get()).copy_from_slice(&entry.msg);
        }
    });
    code
}

/// PanicFirewall: executes `f` inside `catch_unwind`, trapping any panic or `Err` into TLS
/// `ErrorSlot` and returning a fixed-width `SynopStatus` across `extern "C"`.
pub(crate) fn ffi_guard<F>(f: F) -> SynopStatus
where
    F: FnOnce() -> FfiResult<()>,
{
    clear_last_error();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => SYNOP_OK,
        Ok(Err((code, msg))) => set_last_error(code, &msg),
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                format!("Rust panic caught at FFI boundary: {s}")
            } else if let Some(s) = payload.downcast_ref::<String>() {
                format!("Rust panic caught at FFI boundary: {s}")
            } else {
                "Rust panic caught at FFI boundary".to_string()
            };
            set_last_error(SYNOP_ERR_PANIC, &msg)
        }
    }
}

#[inline]
pub(crate) fn map_compute_err(e: ComputeError) -> (SynopStatus, String) {
    let code = match &e {
        ComputeError::NonFinite { .. } => SYNOP_ERR_NON_FINITE,
        ComputeError::InvalidArgument(_) => SYNOP_ERR_INVALID_ARG,
        ComputeError::Hal(synop_hal::HalError::NullPointer { .. }) => SYNOP_ERR_NULL_POINTER,
        _ => SYNOP_ERR_COMPUTE,
    };
    (code, format!("{e}"))
}

#[inline]
pub(crate) fn require_non_null<'a, T>(ptr: *const T, name: &str) -> FfiResult<&'a T> {
    let nn = NonNull::new(ptr as *mut T)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null pointer: {name}")))?;
    // SAFETY: Caller passes a valid pointer to a live `T` for the duration of the FFI call;
    // null has been rejected above via `NonNull::new`.
    Ok(unsafe { nn.as_ref() })
}

#[inline]
pub(crate) fn require_non_null_mut<'a, T>(ptr: *mut T, name: &str) -> FfiResult<&'a mut T> {
    let mut nn = NonNull::new(ptr)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null pointer: {name}")))?;
    // SAFETY: Caller passes a valid exclusive pointer to a live `T` for the duration of the FFI call;
    // null has been rejected above via `NonNull::new`.
    Ok(unsafe { nn.as_mut() })
}

#[inline]
pub(crate) fn require_slice<'a, T>(ptr: *const T, len: usize, name: &str) -> FfiResult<&'a [T]> {
    if len == 0 {
        return Ok(&[]);
    }
    let nn = NonNull::new(ptr as *mut T)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null slice pointer: {name}")))?;
    // SAFETY: `len > 0`, `nn` is non-null, and caller guarantees `len` contiguous initialized `T` elements.
    Ok(unsafe { core::slice::from_raw_parts(nn.as_ptr(), len) })
}

#[inline]
pub(crate) fn require_slice_mut<'a, T>(ptr: *mut T, len: usize, name: &str) -> FfiResult<&'a mut [T]> {
    if len == 0 {
        return Ok(&mut []);
    }
    let nn = NonNull::new(ptr)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null mut slice pointer: {name}")))?;
    // SAFETY: `len > 0`, `nn` is non-null, and caller guarantees `len` contiguous writable `T` elements.
    Ok(unsafe { core::slice::from_raw_parts_mut(nn.as_ptr(), len) })
}

/// Returns the last thread-local FFI error message as a NUL-terminated UTF-8 C string.
/// If `out_len` is non-null, writes the byte length (excluding NUL).
#[no_mangle]
pub extern "C" fn synop_last_error_utf8(out_len: *mut usize) -> *const c_char {
    let len = LAST_ERROR.with(|slot| slot.get().len as usize);
    if let Some(out) = NonNull::new(out_len) {
        // SAFETY: `out` is non-null and writable per C API contract.
        unsafe {
            *out.as_ptr() = len;
        }
    }
    LAST_ERROR_BUF.with(|buf| buf.get() as *const c_char)
}

/// Returns the last thread-local `SynopStatus` error code (`SYNOP_OK == 0` when clean).
#[no_mangle]
pub extern "C" fn synop_last_error_code() -> SynopStatus {
    LAST_ERROR.with(|slot| slot.get().code)
}

/// Clears the thread-local FFI error slot.
#[no_mangle]
pub extern "C" fn synop_clear_last_error() {
    clear_last_error();
}
