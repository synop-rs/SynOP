//! Shared helpers, fixed-layout C99 POD structs, and opaque handles for `tensor`.

use core::ffi::{c_char, CStr};
use core::ptr::NonNull;
use synop_tensor::{BsrMatrix, CooMatrix, CscMatrix, CsrMatrix, Tensor as L2Tensor, TensorError};
use crate::firewall::{
    require_slice_mut, FfiResult, SynopStatus, SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG,
    SYNOP_ERR_NULL_POINTER,
};
use crate::SynopTensorHandle;

// ============================================================================
// Internal Helpers
// ============================================================================

#[inline]
pub(super) fn map_tensor_err(e: TensorError) -> (SynopStatus, String) {
    let code = match &e {
        TensorError::InvalidArgument(_)
        | TensorError::InvalidArgumentDetail(_)
        | TensorError::ShapeMismatch(_) => SYNOP_ERR_INVALID_ARG,
        _ => SYNOP_ERR_COMPUTE,
    };
    (code, format!("{e}"))
}

#[inline]
pub(super) fn to_l2(h: &SynopTensorHandle) -> L2Tensor {
    L2Tensor::from_dense(h.as_dense().clone())
}

#[inline]
pub(super) fn from_l2(t: L2Tensor) -> *mut SynopTensorHandle {
    SynopTensorHandle::into_raw(t.into_dense())
}

#[inline]
pub(super) fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` was verified non-null above; caller guarantees a valid NUL-terminated C string
    // living for the duration of this FFI call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

#[inline]
pub(super) fn optional_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<Option<&'a str>> {
    match NonNull::new(ptr as *mut c_char) {
        None => Ok(None),
        Some(nn) => {
            // SAFETY: `nn` is non-null; caller guarantees a valid NUL-terminated C string for this call.
            let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
            cstr.to_str()
                .map(Some)
                .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
        }
    }
}

#[inline]
pub(super) fn copy_str_buf<const N: usize>(s: &str) -> [u8; N] {
    let mut buf = [0u8; N];
    if N == 0 {
        return buf;
    }
    let mut copy_len = s.len().min(N - 1);
    while copy_len > 0 && !s.is_char_boundary(copy_len) {
        copy_len -= 1;
    }
    buf[..copy_len].copy_from_slice(&s.as_bytes()[..copy_len]);
    buf[copy_len] = 0;
    buf
}

#[inline]
pub(super) fn write_cstr_buf(
    s: &str,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> FfiResult<()> {
    let bytes = s.as_bytes();
    if let Some(olen) = NonNull::new(out_len) {
        // SAFETY: `olen` is non-null and writable per C API contract.
        unsafe {
            *olen.as_ptr() = bytes.len();
        }
    }
    if out_buf.is_null() && buf_cap == 0 {
        if out_len.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "both out_buf and out_len are null".to_string(),
            ));
        }
        return Ok(());
    }
    let dst = require_slice_mut(out_buf as *mut u8, buf_cap, "out_buf")?;
    if buf_cap < bytes.len() + 1 {
        return Err((
            SYNOP_ERR_INVALID_ARG,
            format!("out_buf too small: need {}, got {buf_cap}", bytes.len() + 1),
        ));
    }
    dst[..bytes.len()].copy_from_slice(bytes);
    dst[bytes.len()] = 0;
    Ok(())
}

// ============================================================================
// Fixed-Layout C99 POD Structs
// ============================================================================

/// C99 POD snapshot of `synop_tensor::TensorMeta` (`184` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopTensorMetaInfo {
    pub dims: [i64; 5],
    pub strides: [i64; 5],
    pub numel: u64,
    pub byte_offset: u64,
    pub byte_len: u64,
    pub rank: u32,
    pub flags: u32,
    pub is_contiguous: u8,
    pub is_conjugated: u8,
    pub is_negated: u8,
    pub _pad0: [u8; 5],
    pub storage_format: [u8; 64],
}

/// C99 POD linalg GPU telemetry counters (`24` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopLinalgTelemetryInfo {
    pub cusolver_handle_creates: u64,
    pub cusolver_svd_calls: u64,
    pub gpu_krylov_kernel_launches: u64,
}

/// C99 POD output of `slogdet` (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopSlogdetResult {
    pub sign: f64,
    pub logabsdet: f64,
}

/// C99 POD convergence summary for Krylov iterative solvers (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopKrylovStats {
    pub rel_residual: f64,
    pub iterations: u32,
    pub _pad0: u32,
}

/// C99 POD neighbor edge from `radius_search` (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopRadiusNeighbor {
    pub query_idx: u32,
    pub point_idx: u32,
    pub dist: f64,
}

/// C99 POD backend catalog & compile-time witness for all 45 `synop-tensor` `pub use` symbols
/// (`48` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopTensorBackendCatalog {
    pub cusolver_handle_creates: u64,
    pub cusolver_svd_calls: u64,
    pub gpu_krylov_kernel_launches: u64,
    pub cusolver_vtable_bytes: u32,
    pub csr_device_buffers_bytes: u32,
    pub inline_shape_strides_bytes: u32,
    pub tensor_meta_bytes: u32,
    pub pub_use_symbol_count: u32,
    pub linalg_backends_registered: u8,
    pub sparse_spatial_backends_registered: u8,
    pub _pad0: [u8; 2],
}

const _: () = {
    assert!(core::mem::size_of::<SynopTensorMetaInfo>() == 184);
    assert!(!core::mem::needs_drop::<SynopTensorMetaInfo>());
    assert!(core::mem::size_of::<SynopLinalgTelemetryInfo>() == 24);
    assert!(!core::mem::needs_drop::<SynopLinalgTelemetryInfo>());
    assert!(core::mem::size_of::<SynopSlogdetResult>() == 16);
    assert!(!core::mem::needs_drop::<SynopSlogdetResult>());
    assert!(core::mem::size_of::<SynopKrylovStats>() == 16);
    assert!(!core::mem::needs_drop::<SynopKrylovStats>());
    assert!(core::mem::size_of::<SynopRadiusNeighbor>() == 16);
    assert!(!core::mem::needs_drop::<SynopRadiusNeighbor>());
    assert!(core::mem::size_of::<SynopTensorBackendCatalog>() == 48);
    assert!(!core::mem::needs_drop::<SynopTensorBackendCatalog>());
};

// ============================================================================
// Opaque 8-Byte RAII Handles (CSR / COO / CSC / BSR)
// ============================================================================

/// Opaque 8-byte C handle owning a `synop_tensor::CsrMatrix`.
pub struct SynopCsrMatrixHandle {
    pub(super) inner: CsrMatrix,
}

impl SynopCsrMatrixHandle {
    pub(super) fn into_raw(inner: CsrMatrix) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_tensor::CooMatrix`.
pub struct SynopCooMatrixHandle {
    pub(super) inner: CooMatrix,
}

impl SynopCooMatrixHandle {
    pub(super) fn into_raw(inner: CooMatrix) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_tensor::CscMatrix`.
pub struct SynopCscMatrixHandle {
    pub(super) inner: CscMatrix,
}

impl SynopCscMatrixHandle {
    pub(super) fn into_raw(inner: CscMatrix) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_tensor::BsrMatrix`.
pub struct SynopBsrMatrixHandle {
    pub(super) inner: BsrMatrix,
}

impl SynopBsrMatrixHandle {
    pub(super) fn into_raw(inner: BsrMatrix) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}
