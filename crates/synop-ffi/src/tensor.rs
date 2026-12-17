//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 2 Tensor, Linear Algebra,
//! Sparse Matrix & Spatial/Graph primitives (`synop-tensor`, 45/45 `pub use` parity).
//!
//! Every entry point is guarded by `crate::firewall::ffi_guard` (PanicFirewall), validates
//! every pointer / C string / slice via `NonNull` / `CStr` / `require_*`, uses fixed-layout
//! `#[repr(C)]` POD structs verified with compile-time `size_of` / `!needs_drop` assertions,
//! and exposes 8-byte opaque RAII handles for `CsrMatrix`, `CooMatrix`, `CscMatrix`, and
//! `BsrMatrix`.

use core::ffi::{c_char, CStr};
use core::ptr::NonNull;

use synop_dtype::ScalarDType;
use synop_tensor::{
    ball_query as rust_ball_query, cusolver_handle_creates as rust_cusolver_handle_creates,
    cusolver_svd_calls as rust_cusolver_svd_calls, einsum as rust_einsum,
    farthest_point_sampling as rust_fps, gpu_krylov_kernel_launches as rust_gpu_krylov_launches,
    grouped_mm as rust_grouped_mm, knn_search as rust_knn_search,
    radius_search as rust_radius_search, scaled_mm as rust_scaled_mm,
    scatter_reduce as rust_scatter_reduce, scatter_softmax_gpu as rust_scatter_softmax_gpu,
    BsrMatrix, CooMatrix, CscMatrix, CsrMatrix, DenseLinearOperator, EighResult, EinsumSpec,
    ExactDecompositionEngine, InlineShapeStrides, KnnResult, KrylovIterativeSolver,
    LinalgBackendRegistry, LuResult, QrResult, RandomizedSpectralEngine, ScatterReduceOp,
    SparseSpatialBackendRegistry, SvdResult, Tensor as L2Tensor, TensorError, TensorMeta,
};

use crate::firewall::{
    ffi_guard, require_non_null, require_non_null_mut, require_slice, require_slice_mut, FfiResult,
    SynopStatus, SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE,
    SYNOP_ERR_NULL_POINTER,
};
use crate::foundation::parse_dtype;
use crate::{cpu_ctx, SynopTensorHandle};

// ============================================================================
// Internal Helpers
// ============================================================================

#[inline]
fn map_tensor_err(e: TensorError) -> (SynopStatus, String) {
    let code = match &e {
        TensorError::InvalidArgument(_)
        | TensorError::InvalidArgumentDetail(_)
        | TensorError::ShapeMismatch(_) => SYNOP_ERR_INVALID_ARG,
        _ => SYNOP_ERR_COMPUTE,
    };
    (code, format!("{e}"))
}

#[inline]
fn to_l2(h: &SynopTensorHandle) -> L2Tensor {
    L2Tensor::from_dense(h.as_dense().clone())
}

#[inline]
fn from_l2(t: L2Tensor) -> *mut SynopTensorHandle {
    SynopTensorHandle::into_raw(t.into_dense())
}

#[inline]
fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` was verified non-null above; caller guarantees a valid NUL-terminated C string
    // living for the duration of this FFI call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

#[inline]
fn optional_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<Option<&'a str>> {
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
fn copy_str_buf<const N: usize>(s: &str) -> [u8; N] {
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
fn write_cstr_buf(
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
    inner: CsrMatrix,
}

impl SynopCsrMatrixHandle {
    fn into_raw(inner: CsrMatrix) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_tensor::CooMatrix`.
pub struct SynopCooMatrixHandle {
    inner: CooMatrix,
}

impl SynopCooMatrixHandle {
    fn into_raw(inner: CooMatrix) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_tensor::CscMatrix`.
pub struct SynopCscMatrixHandle {
    inner: CscMatrix,
}

impl SynopCscMatrixHandle {
    fn into_raw(inner: CscMatrix) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_tensor::BsrMatrix`.
pub struct SynopBsrMatrixHandle {
    inner: BsrMatrix,
}

impl SynopBsrMatrixHandle {
    fn into_raw(inner: BsrMatrix) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

// ============================================================================
// 1. Einsum & Meta
// ============================================================================

/// Evaluates generalized Einstein summation `equation_cstr` over `operands[0..num_operands]`.
#[no_mangle]
pub extern "C" fn synop_tensor_einsum(
    equation_cstr: *const c_char,
    operands: *const *const SynopTensorHandle,
    num_operands: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let equation = require_cstr(equation_cstr, "equation_cstr")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ptrs = require_slice(operands, num_operands, "operands")?;
        let ctx = cpu_ctx()?;
        let mut owned = Vec::with_capacity(num_operands);
        for (i, &p) in ptrs.iter().enumerate() {
            let h = require_non_null(p, &format!("operands[{i}]"))?;
            owned.push(to_l2(h));
        }
        let refs: Vec<&L2Tensor> = owned.iter().collect();
        let out = rust_einsum(&ctx, equation, &refs).map_err(map_tensor_err)?;
        *out_slot = from_l2(out);
        Ok(())
    })
}

/// Parses an Einstein summation specification and writes the resolved output subscripts into
/// `out_output_subscripts` (NUL-terminated) plus `out_input_count` (if non-null).
#[no_mangle]
pub extern "C" fn synop_tensor_parse_einsum_spec(
    equation_cstr: *const c_char,
    operand_ranks: *const u32,
    num_operands: usize,
    out_output_subscripts: *mut c_char,
    out_cap: usize,
    out_len: *mut usize,
    out_input_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let equation = require_cstr(equation_cstr, "equation_cstr")?;
        let ranks_u32 = require_slice(operand_ranks, num_operands, "operand_ranks")?;
        let ranks: Vec<usize> = ranks_u32.iter().map(|&r| r as usize).collect();
        let spec = EinsumSpec::parse(equation, &ranks).map_err(map_tensor_err)?;
        if let Some(oic) = NonNull::new(out_input_count) {
            // SAFETY: `oic` is non-null and writable per C API contract.
            unsafe {
                *oic.as_ptr() = spec.inputs.len();
            }
        }
        let out_str: String = spec.output.iter().collect();
        write_cstr_buf(&out_str, out_output_subscripts, out_cap, out_len)
    })
}

/// Populates `SynopTensorMetaInfo` from `synop_tensor::Tensor::meta()`.
#[no_mangle]
pub extern "C" fn synop_tensor_meta_info(
    handle: *const SynopTensorHandle,
    out: *mut SynopTensorMetaInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let l2 = to_l2(h);
        let m: TensorMeta = l2.meta().map_err(map_tensor_err)?;
        let fmt_str = format!("{:?}", m.storage_format);
        *out_ref = SynopTensorMetaInfo {
            dims: m.inline.dims,
            strides: m.inline.strides,
            numel: m.numel,
            byte_offset: m.byte_offset,
            byte_len: m.byte_len,
            rank: u32::from(m.rank),
            flags: m.flags,
            is_contiguous: u8::from(m.is_contiguous),
            is_conjugated: u8::from(m.is_conjugated),
            is_negated: u8::from(m.is_negated),
            _pad0: [0u8; 5],
            storage_format: copy_str_buf(&fmt_str),
        };
        Ok(())
    })
}

/// Reads live `synop-tensor` GPU linalg & Krylov telemetry counters.
#[no_mangle]
pub extern "C" fn synop_linalg_telemetry_counters(
    out: *mut SynopLinalgTelemetryInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let _ = (
            LinalgBackendRegistry::global(),
            SparseSpatialBackendRegistry::global(),
        );
        *out_ref = SynopLinalgTelemetryInfo {
            cusolver_handle_creates: rust_cusolver_handle_creates() as u64,
            cusolver_svd_calls: rust_cusolver_svd_calls() as u64,
            gpu_krylov_kernel_launches: rust_gpu_krylov_launches() as u64,
        };
        Ok(())
    })
}

// ============================================================================
// 2. Exact Linear Algebra (`ExactDecompositionEngine`)
// ============================================================================

/// Cholesky decomposition `A = L L^T` (or `U^T U` when `upper == true`).
#[no_mangle]
pub extern "C" fn synop_linalg_cholesky(
    a: *const SynopTensorHandle,
    upper: bool,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let eng = ExactDecompositionEngine::new();
        let out = eng.cholesky(&ctx, &to_l2(ha), upper).map_err(map_tensor_err)?;
        *out_slot = from_l2(out);
        Ok(())
    })
}

/// Partial-pivoting LU factorization `P A = L U`.
/// Writes permutation indices into `out_p[0..p_cap]` (if `out_p != NULL`), actual length into
/// `out_p_len` (if non-null), and permutation sign (`+1.0` / `-1.0`) into `out_sign` (if non-null).
#[no_mangle]
pub extern "C" fn synop_linalg_lu(
    a: *const SynopTensorHandle,
    out_l: *mut *mut SynopTensorHandle,
    out_u: *mut *mut SynopTensorHandle,
    out_p: *mut u32,
    p_cap: usize,
    out_p_len: *mut usize,
    out_sign: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let l_slot = require_non_null_mut(out_l, "out_l")?;
        let u_slot = require_non_null_mut(out_u, "out_u")?;
        let ctx = cpu_ctx()?;
        let eng = ExactDecompositionEngine::new();
        let res: LuResult = eng.lu(&ctx, &to_l2(ha)).map_err(map_tensor_err)?;
        if let Some(opl) = NonNull::new(out_p_len) {
            // SAFETY: `opl` is non-null and writable per C API contract.
            unsafe {
                *opl.as_ptr() = res.p.len();
            }
        }
        if !out_p.is_null() || p_cap > 0 {
            let p_dst = require_slice_mut(out_p, p_cap, "out_p")?;
            if p_cap < res.p.len() {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("out_p capacity {p_cap} < pivot count {}", res.p.len()),
                ));
            }
            for (slot, &idx) in p_dst.iter_mut().zip(res.p.iter()) {
                *slot = idx as u32;
            }
        }
        if let Some(os) = NonNull::new(out_sign) {
            // SAFETY: `os` is non-null and writable per C API contract.
            unsafe {
                *os.as_ptr() = res.sign;
            }
        }
        *l_slot = from_l2(res.l);
        *u_slot = from_l2(res.u);
        Ok(())
    })
}

/// QR decomposition `A = Q R`.
#[no_mangle]
pub extern "C" fn synop_linalg_qr(
    a: *const SynopTensorHandle,
    full_matrices: bool,
    out_q: *mut *mut SynopTensorHandle,
    out_r: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let q_slot = require_non_null_mut(out_q, "out_q")?;
        let r_slot = require_non_null_mut(out_r, "out_r")?;
        let ctx = cpu_ctx()?;
        let eng = ExactDecompositionEngine::new();
        let res: QrResult = eng
            .qr(&ctx, &to_l2(ha), full_matrices)
            .map_err(map_tensor_err)?;
        *q_slot = from_l2(res.q);
        *r_slot = from_l2(res.r);
        Ok(())
    })
}

/// Symmetric eigendecomposition `A = V diag(w) V^T`.
#[no_mangle]
pub extern "C" fn synop_linalg_eigh(
    a: *const SynopTensorHandle,
    out_eigenvalues: *mut *mut SynopTensorHandle,
    out_eigenvectors: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let val_slot = require_non_null_mut(out_eigenvalues, "out_eigenvalues")?;
        let vec_slot = require_non_null_mut(out_eigenvectors, "out_eigenvectors")?;
        let ctx = cpu_ctx()?;
        let eng = ExactDecompositionEngine::new();
        let res: EighResult = eng.eigh(&ctx, &to_l2(ha)).map_err(map_tensor_err)?;
        *val_slot = from_l2(res.eigenvalues);
        *vec_slot = from_l2(res.eigenvectors);
        Ok(())
    })
}

/// Singular Value Decomposition `A = U diag(S) V^T`.
#[no_mangle]
pub extern "C" fn synop_linalg_svd(
    a: *const SynopTensorHandle,
    full_matrices: bool,
    out_u: *mut *mut SynopTensorHandle,
    out_s: *mut *mut SynopTensorHandle,
    out_vt: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let u_slot = require_non_null_mut(out_u, "out_u")?;
        let s_slot = require_non_null_mut(out_s, "out_s")?;
        let vt_slot = require_non_null_mut(out_vt, "out_vt")?;
        let ctx = cpu_ctx()?;
        let eng = ExactDecompositionEngine::new();
        let res: SvdResult = eng
            .svd(&ctx, &to_l2(ha), full_matrices)
            .map_err(map_tensor_err)?;
        *u_slot = from_l2(res.u);
        *s_slot = from_l2(res.s);
        *vt_slot = from_l2(res.vt);
        Ok(())
    })
}

/// Solves dense linear system `A X = B`.
#[no_mangle]
pub extern "C" fn synop_linalg_solve(
    a: *const SynopTensorHandle,
    b: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b, "b")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let eng = ExactDecompositionEngine::new();
        let out = eng
            .solve(&ctx, &to_l2(ha), &to_l2(hb))
            .map_err(map_tensor_err)?;
        *out_slot = from_l2(out);
        Ok(())
    })
}

/// Solves triangular system `A X = B` (`upper` selects upper vs lower triangular).
#[no_mangle]
pub extern "C" fn synop_linalg_triangular_solve(
    a: *const SynopTensorHandle,
    b: *const SynopTensorHandle,
    upper: bool,
    unit_diagonal: bool,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b, "b")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let eng = ExactDecompositionEngine::new();
        let out = eng
            .triangular_solve(&ctx, &to_l2(ha), &to_l2(hb), upper, unit_diagonal)
            .map_err(map_tensor_err)?;
        *out_slot = from_l2(out);
        Ok(())
    })
}

/// Matrix inverse `A^{-1}`.
#[no_mangle]
pub extern "C" fn synop_linalg_inv(
    a: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let eng = ExactDecompositionEngine::new();
        let out = eng.inv(&ctx, &to_l2(ha)).map_err(map_tensor_err)?;
        *out_slot = from_l2(out);
        Ok(())
    })
}

/// Moore-Penrose pseudoinverse `A^+` with singular-value cutoff `rcond`.
#[no_mangle]
pub extern "C" fn synop_linalg_pinv(
    a: *const SynopTensorHandle,
    rcond: f64,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if !rcond.is_finite() || rcond < 0.0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("pinv rcond must be finite and >= 0, got {rcond}"),
            ));
        }
        let ctx = cpu_ctx()?;
        let eng = ExactDecompositionEngine::new();
        let out = eng.pinv(&ctx, &to_l2(ha), rcond).map_err(map_tensor_err)?;
        *out_slot = from_l2(out);
        Ok(())
    })
}

/// Determinant `det(A)`.
#[no_mangle]
pub extern "C" fn synop_linalg_det(a: *const SynopTensorHandle, out_det: *mut f64) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let out = require_non_null_mut(out_det, "out_det")?;
        let ctx = cpu_ctx()?;
        let eng = ExactDecompositionEngine::new();
        *out = eng.det(&ctx, &to_l2(ha)).map_err(map_tensor_err)?;
        Ok(())
    })
}

/// Sign and log-absolute-determinant `(sign, log|det(A)|)`.
#[no_mangle]
pub extern "C" fn synop_linalg_slogdet(
    a: *const SynopTensorHandle,
    out: *mut SynopSlogdetResult,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let ctx = cpu_ctx()?;
        let eng = ExactDecompositionEngine::new();
        let (sign, logabsdet) = eng.slogdet(&ctx, &to_l2(ha)).map_err(map_tensor_err)?;
        *out_ref = SynopSlogdetResult { sign, logabsdet };
        Ok(())
    })
}

/// Matrix norm (`has_ord == false` computes Frobenius norm; otherwise spectral / p-norm `ord`).
#[no_mangle]
pub extern "C" fn synop_linalg_matrix_norm(
    a: *const SynopTensorHandle,
    has_ord: bool,
    ord: f64,
    out_norm: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let out = require_non_null_mut(out_norm, "out_norm")?;
        let ctx = cpu_ctx()?;
        let eng = ExactDecompositionEngine::new();
        let ord_opt = if has_ord { Some(ord) } else { None };
        *out = eng
            .matrix_norm(&ctx, &to_l2(ha), ord_opt)
            .map_err(map_tensor_err)?;
        Ok(())
    })
}

/// Nuclear (trace) norm `sum_i sigma_i(A)`.
#[no_mangle]
pub extern "C" fn synop_linalg_nuclear_norm(
    a: *const SynopTensorHandle,
    out_norm: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let out = require_non_null_mut(out_norm, "out_norm")?;
        let ctx = cpu_ctx()?;
        let eng = ExactDecompositionEngine::new();
        *out = eng.nuclear_norm(&ctx, &to_l2(ha)).map_err(map_tensor_err)?;
        Ok(())
    })
}

/// 2-norm condition number `sigma_max / sigma_min`.
#[no_mangle]
pub extern "C" fn synop_linalg_cond(
    a: *const SynopTensorHandle,
    out_cond: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let out = require_non_null_mut(out_cond, "out_cond")?;
        let ctx = cpu_ctx()?;
        let eng = ExactDecompositionEngine::new();
        *out = eng.cond(&ctx, &to_l2(ha)).map_err(map_tensor_err)?;
        Ok(())
    })
}

/// Matrix exponential `exp(A)` via scaling & squaring Padé approximation.
#[no_mangle]
pub extern "C" fn synop_linalg_matrix_exp(
    a: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let eng = ExactDecompositionEngine::new();
        let out = eng.matrix_exp(&ctx, &to_l2(ha)).map_err(map_tensor_err)?;
        *out_slot = from_l2(out);
        Ok(())
    })
}

/// Symmetric positive-definite matrix square root `A^{1/2}` and inverse square root `A^{-1/2}`.
#[no_mangle]
pub extern "C" fn synop_linalg_matrix_sqrt_spd(
    a: *const SynopTensorHandle,
    eps: f64,
    out_sqrt: *mut *mut SynopTensorHandle,
    out_inv_sqrt: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let sqrt_slot = require_non_null_mut(out_sqrt, "out_sqrt")?;
        let inv_slot = require_non_null_mut(out_inv_sqrt, "out_inv_sqrt")?;
        if !eps.is_finite() || eps < 0.0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("matrix_sqrt_spd eps must be finite and >= 0, got {eps}"),
            ));
        }
        let ctx = cpu_ctx()?;
        let eng = ExactDecompositionEngine::new();
        let (s, is) = eng
            .matrix_sqrt_spd(&ctx, &to_l2(ha), eps)
            .map_err(map_tensor_err)?;
        *sqrt_slot = from_l2(s);
        *inv_slot = from_l2(is);
        Ok(())
    })
}

/// Muon-style quintic Newton-Schulz orthogonalization of 2D gradient tensor `g`.
#[no_mangle]
pub extern "C" fn synop_linalg_newton_schulz_orthogonalize(
    g: *const SynopTensorHandle,
    steps: u32,
    eps: f64,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hg = require_non_null(g, "g")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if !eps.is_finite() || eps <= 0.0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("newton_schulz eps must be finite and > 0, got {eps}"),
            ));
        }
        let ctx = cpu_ctx()?;
        let out = ExactDecompositionEngine::newton_schulz_orthogonalize_tensor(
            &ctx,
            &to_l2(hg),
            steps as usize,
            eps,
        )
        .map_err(map_tensor_err)?;
        *out_slot = from_l2(out);
        Ok(())
    })
}

// ============================================================================
// 3. Krylov Iterative Solvers, Randomized Spectral Ops & Scaled/Grouped GEMM
// ============================================================================

/// Conjugate Gradient (CG) solver for SPD system `A x = b`.
#[no_mangle]
pub extern "C" fn synop_linalg_solve_cg(
    a: *const SynopTensorHandle,
    b: *const SynopTensorHandle,
    max_iters: u32,
    rtol: f64,
    atol: f64,
    out_solution: *mut *mut SynopTensorHandle,
    out_stats: *mut SynopKrylovStats,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b, "b")?;
        let sol_slot = require_non_null_mut(out_solution, "out_solution")?;
        let ctx = cpu_ctx()?;
        let op = DenseLinearOperator::new(to_l2(ha), true, true).map_err(map_tensor_err)?;
        let solver = KrylovIterativeSolver::new(max_iters, rtol, atol);
        let (x, iterations, rel_residual) = solver
            .solve_cg(&ctx, &op, &to_l2(hb), None)
            .map_err(map_tensor_err)?;
        if let Some(st) = NonNull::new(out_stats) {
            // SAFETY: `st` is non-null and writable per C API contract.
            unsafe {
                *st.as_ptr() = SynopKrylovStats {
                    rel_residual,
                    iterations,
                    _pad0: 0,
                };
            }
        }
        *sol_slot = from_l2(x);
        Ok(())
    })
}

/// Restarted GMRES(`restart_m`) solver for general nonsymmetric system `A x = b`.
#[no_mangle]
pub extern "C" fn synop_linalg_solve_gmres(
    a: *const SynopTensorHandle,
    b: *const SynopTensorHandle,
    restart_m: u16,
    max_iters: u32,
    rtol: f64,
    out_solution: *mut *mut SynopTensorHandle,
    out_stats: *mut SynopKrylovStats,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b, "b")?;
        let sol_slot = require_non_null_mut(out_solution, "out_solution")?;
        let ctx = cpu_ctx()?;
        let op = DenseLinearOperator::new(to_l2(ha), false, false).map_err(map_tensor_err)?;
        let solver = KrylovIterativeSolver::for_deq_gmres(restart_m, max_iters, rtol);
        let (x, iterations, rel_residual) = solver
            .solve_gmres(&ctx, &op, &to_l2(hb), None)
            .map_err(map_tensor_err)?;
        if let Some(st) = NonNull::new(out_stats) {
            // SAFETY: `st` is non-null and writable per C API contract.
            unsafe {
                *st.as_ptr() = SynopKrylovStats {
                    rel_residual,
                    iterations,
                    _pad0: 0,
                };
            }
        }
        *sol_slot = from_l2(x);
        Ok(())
    })
}

/// Halko-Martinsson-Tropp randomized truncated SVD (`A ≈ U diag(S) V^T`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_linalg_randomized_svd(
    a: *const SynopTensorHandle,
    target_rank: u32,
    oversampling: u32,
    power_iterations: u32,
    seed: u64,
    out_u: *mut *mut SynopTensorHandle,
    out_s: *mut *mut SynopTensorHandle,
    out_vt: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let u_slot = require_non_null_mut(out_u, "out_u")?;
        let s_slot = require_non_null_mut(out_s, "out_s")?;
        let vt_slot = require_non_null_mut(out_vt, "out_vt")?;
        let ctx = cpu_ctx()?;
        let op = DenseLinearOperator::new(to_l2(ha), false, false).map_err(map_tensor_err)?;
        let eng =
            RandomizedSpectralEngine::new(oversampling as usize, power_iterations as usize, seed);
        let res = eng
            .randomized_svd(&ctx, &op, target_rank as usize)
            .map_err(map_tensor_err)?;
        *u_slot = from_l2(res.u);
        *s_slot = from_l2(res.s);
        *vt_slot = from_l2(res.vt);
        Ok(())
    })
}

/// Stochastic Hutchinson trace estimator `E[z^T A z]`.
#[no_mangle]
pub extern "C" fn synop_linalg_hutchinson_trace(
    a: *const SynopTensorHandle,
    num_samples: u32,
    seed: u64,
    out_trace: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let out = require_non_null_mut(out_trace, "out_trace")?;
        let ctx = cpu_ctx()?;
        let op = DenseLinearOperator::new(to_l2(ha), false, false).map_err(map_tensor_err)?;
        let eng = RandomizedSpectralEngine::new(8, 2, seed);
        *out = eng
            .hutchinson_trace(&ctx, &op, num_samples as usize)
            .map_err(map_tensor_err)?;
        Ok(())
    })
}

/// Scaled matrix multiply `(scale_a * A) @ (scale_b * B)` cast to `out_dtype_cstr` (NULL = `"f32"`).
#[no_mangle]
pub extern "C" fn synop_linalg_scaled_mm(
    a: *const SynopTensorHandle,
    b: *const SynopTensorHandle,
    scale_a: f32,
    scale_b: f32,
    out_dtype_cstr: *const c_char,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b, "b")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if !scale_a.is_finite() || !scale_b.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("non-finite scaled_mm scale: scale_a={scale_a}, scale_b={scale_b}"),
            ));
        }
        let dt = match optional_cstr(out_dtype_cstr, "out_dtype_cstr")? {
            Some(name) if !name.is_empty() => parse_dtype(name)?,
            _ => ScalarDType::F32,
        };
        let ctx = cpu_ctx()?;
        let out = rust_scaled_mm(&ctx, &to_l2(ha), &to_l2(hb), scale_a, scale_b, dt)
            .map_err(map_tensor_err)?;
        *out_slot = from_l2(out);
        Ok(())
    })
}

/// MoE variable-length grouped matrix multiply over packed tokens and `expert_weights[0..num_experts]`.
#[no_mangle]
pub extern "C" fn synop_linalg_grouped_mm(
    x_packed: *const SynopTensorHandle,
    expert_weights: *const *const SynopTensorHandle,
    num_experts: usize,
    group_ends: *const u32,
    num_groups: usize,
    transpose_w: bool,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x_packed, "x_packed")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let w_ptrs = require_slice(expert_weights, num_experts, "expert_weights")?;
        let ends_u32 = require_slice(group_ends, num_groups, "group_ends")?;
        let ctx = cpu_ctx()?;
        let mut owned = Vec::with_capacity(num_experts);
        for (i, &p) in w_ptrs.iter().enumerate() {
            let hw = require_non_null(p, &format!("expert_weights[{i}]"))?;
            owned.push(to_l2(hw));
        }
        let refs: Vec<&L2Tensor> = owned.iter().collect();
        let ends: Vec<usize> = ends_u32.iter().map(|&e| e as usize).collect();
        let out = rust_grouped_mm(&ctx, &to_l2(hx), &refs, &ends, transpose_w)
            .map_err(map_tensor_err)?;
        *out_slot = from_l2(out);
        Ok(())
    })
}

// ============================================================================
// 4. Sparse Matrices (`CSR`, `COO`, `CSC`, `BSR`)
// ============================================================================

/// Builds a `SynopCsrMatrixHandle` from a 2D dense tensor, pruning entries with `|x| <= eps`.
#[no_mangle]
pub extern "C" fn synop_sparse_csr_from_dense(
    dense: *const SynopTensorHandle,
    eps: f32,
    out_handle: *mut *mut SynopCsrMatrixHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hd = require_non_null(dense, "dense")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if !eps.is_finite() || eps < 0.0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("csr_from_dense eps must be finite and >= 0, got {eps}"),
            ));
        }
        let ctx = cpu_ctx()?;
        let csr = CsrMatrix::from_dense(&ctx, &to_l2(hd), eps).map_err(map_tensor_err)?;
        *out_slot = SynopCsrMatrixHandle::into_raw(csr);
        Ok(())
    })
}

/// Frees a `SynopCsrMatrixHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_sparse_csr_free(handle: *mut SynopCsrMatrixHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopCsrMatrixHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries `(rows, cols)` of a CSR matrix.
#[no_mangle]
pub extern "C" fn synop_sparse_csr_shape(
    handle: *const SynopCsrMatrixHandle,
    out_rows: *mut usize,
    out_cols: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let r = require_non_null_mut(out_rows, "out_rows")?;
        let c = require_non_null_mut(out_cols, "out_cols")?;
        *r = h.inner.rows;
        *c = h.inner.cols;
        Ok(())
    })
}

/// Queries the stored nonzero count (`nnz`) of a CSR matrix.
#[no_mangle]
pub extern "C" fn synop_sparse_csr_nnz(
    handle: *const SynopCsrMatrixHandle,
    out_nnz: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_nnz, "out_nnz")?;
        *out = h.inner.nnz();
        Ok(())
    })
}

/// Returns the transpose `A^T` as a newly allocated CSR matrix handle.
#[no_mangle]
pub extern "C" fn synop_sparse_csr_transpose(
    handle: *const SynopCsrMatrixHandle,
    out_handle: *mut *mut SynopCsrMatrixHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopCsrMatrixHandle::into_raw(h.inner.transpose());
        Ok(())
    })
}

/// Converts a CSR matrix into a newly allocated CSC matrix handle.
#[no_mangle]
pub extern "C" fn synop_sparse_csr_to_csc(
    handle: *const SynopCsrMatrixHandle,
    out_handle: *mut *mut SynopCscMatrixHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopCscMatrixHandle::into_raw(h.inner.to_csc());
        Ok(())
    })
}

/// Computes Sparse-Dense Matrix Multiply `Y = A_csr @ rhs`.
#[no_mangle]
pub extern "C" fn synop_sparse_csr_spmm(
    handle: *const SynopCsrMatrixHandle,
    rhs: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hr = require_non_null(rhs, "rhs")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = h.inner.spmm(&ctx, &to_l2(hr)).map_err(map_tensor_err)?;
        *out_slot = from_l2(out);
        Ok(())
    })
}

/// Computes Sparse-Dense Matrix-Vector product `y = A_csr @ x`.
#[no_mangle]
pub extern "C" fn synop_sparse_csr_spmv(
    handle: *const SynopCsrMatrixHandle,
    x: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = h.inner.spmv(&ctx, &to_l2(hx)).map_err(map_tensor_err)?;
        *out_slot = from_l2(out);
        Ok(())
    })
}

/// Computes Sampled Dense-Dense Matrix Multiplication `S = A_pattern * (lhs @ rhs^T)`.
#[no_mangle]
pub extern "C" fn synop_sparse_csr_sddmm(
    handle: *const SynopCsrMatrixHandle,
    lhs: *const SynopTensorHandle,
    rhs: *const SynopTensorHandle,
    out_handle: *mut *mut SynopCsrMatrixHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hl = require_non_null(lhs, "lhs")?;
        let hr = require_non_null(rhs, "rhs")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = h
            .inner
            .sddmm(&ctx, &to_l2(hl), &to_l2(hr))
            .map_err(map_tensor_err)?;
        *out_slot = SynopCsrMatrixHandle::into_raw(out);
        Ok(())
    })
}

/// Creates a `SynopCooMatrixHandle` from coordinate triplets `(row_indices, col_indices, values)`.
#[no_mangle]
pub extern "C" fn synop_sparse_coo_new(
    rows: usize,
    cols: usize,
    row_indices: *const i32,
    col_indices: *const i32,
    values: *const f32,
    nnz: usize,
    out_handle: *mut *mut SynopCooMatrixHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let r_idx = require_slice(row_indices, nnz, "row_indices")?;
        let c_idx = require_slice(col_indices, nnz, "col_indices")?;
        let vals = require_slice(values, nnz, "values")?;
        let coo = CooMatrix::new(rows, cols, r_idx.to_vec(), c_idx.to_vec(), vals.to_vec())
            .map_err(map_tensor_err)?;
        *out_slot = SynopCooMatrixHandle::into_raw(coo);
        Ok(())
    })
}

/// Frees a `SynopCooMatrixHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_sparse_coo_free(handle: *mut SynopCooMatrixHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopCooMatrixHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries `(rows, cols)` of a COO matrix.
#[no_mangle]
pub extern "C" fn synop_sparse_coo_shape(
    handle: *const SynopCooMatrixHandle,
    out_rows: *mut usize,
    out_cols: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let r = require_non_null_mut(out_rows, "out_rows")?;
        let c = require_non_null_mut(out_cols, "out_cols")?;
        *r = h.inner.rows;
        *c = h.inner.cols;
        Ok(())
    })
}

/// Queries the nonzero count (`nnz`) of a COO matrix.
#[no_mangle]
pub extern "C" fn synop_sparse_coo_nnz(
    handle: *const SynopCooMatrixHandle,
    out_nnz: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_nnz, "out_nnz")?;
        *out = h.inner.nnz();
        Ok(())
    })
}

/// Converts a COO matrix into a newly allocated CSR matrix handle.
#[no_mangle]
pub extern "C" fn synop_sparse_coo_to_csr(
    handle: *const SynopCooMatrixHandle,
    out_handle: *mut *mut SynopCsrMatrixHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopCsrMatrixHandle::into_raw(h.inner.to_csr());
        Ok(())
    })
}

/// Constructs a CSC matrix handle from an existing CSR matrix handle.
#[no_mangle]
pub extern "C" fn synop_sparse_csc_from_csr(
    csr: *const SynopCsrMatrixHandle,
    out_handle: *mut *mut SynopCscMatrixHandle,
) -> SynopStatus {
    synop_sparse_csr_to_csc(csr, out_handle)
}

/// Frees a `SynopCscMatrixHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_sparse_csc_free(handle: *mut SynopCscMatrixHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopCscMatrixHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries `(nrows, ncols)` of a CSC matrix.
#[no_mangle]
pub extern "C" fn synop_sparse_csc_shape(
    handle: *const SynopCscMatrixHandle,
    out_rows: *mut usize,
    out_cols: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let r = require_non_null_mut(out_rows, "out_rows")?;
        let c = require_non_null_mut(out_cols, "out_cols")?;
        *r = h.inner.nrows;
        *c = h.inner.ncols;
        Ok(())
    })
}

/// Queries the nonzero count (`nnz`) of a CSC matrix.
#[no_mangle]
pub extern "C" fn synop_sparse_csc_nnz(
    handle: *const SynopCscMatrixHandle,
    out_nnz: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_nnz, "out_nnz")?;
        *out = h.inner.nnz();
        Ok(())
    })
}

/// Computes `Y = A_csc @ x`.
#[no_mangle]
pub extern "C" fn synop_sparse_csc_spmm(
    handle: *const SynopCscMatrixHandle,
    x: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = h.inner.spmm(&ctx, &to_l2(hx)).map_err(map_tensor_err)?;
        *out_slot = from_l2(out);
        Ok(())
    })
}

/// Constructs a Block Sparse Row (`BSR`) matrix handle.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_sparse_bsr_new(
    block_rows: usize,
    block_cols: usize,
    block_r: usize,
    block_c: usize,
    row_ptr: *const u32,
    row_ptr_len: usize,
    col_idx: *const u32,
    col_idx_len: usize,
    blocks: *const f32,
    blocks_len: usize,
    out_handle: *mut *mut SynopBsrMatrixHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let rp = require_slice(row_ptr, row_ptr_len, "row_ptr")?;
        let ci = require_slice(col_idx, col_idx_len, "col_idx")?;
        let bl = require_slice(blocks, blocks_len, "blocks")?;
        let rp_usize: Vec<usize> = rp.iter().map(|&v| v as usize).collect();
        let ci_usize: Vec<usize> = ci.iter().map(|&v| v as usize).collect();
        let bsr = BsrMatrix::new(
            block_rows,
            block_cols,
            block_r,
            block_c,
            rp_usize,
            ci_usize,
            bl.to_vec(),
        )
        .map_err(map_tensor_err)?;
        *out_slot = SynopBsrMatrixHandle::into_raw(bsr);
        Ok(())
    })
}

/// Frees a `SynopBsrMatrixHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_sparse_bsr_free(handle: *mut SynopBsrMatrixHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopBsrMatrixHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries logical dense shape `(block_rows * block_r, block_cols * block_c)` of a BSR matrix.
#[no_mangle]
pub extern "C" fn synop_sparse_bsr_shape(
    handle: *const SynopBsrMatrixHandle,
    out_rows: *mut usize,
    out_cols: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let r = require_non_null_mut(out_rows, "out_rows")?;
        let c = require_non_null_mut(out_cols, "out_cols")?;
        *r = h.inner.block_rows * h.inner.block_r;
        *c = h.inner.block_cols * h.inner.block_c;
        Ok(())
    })
}

/// Queries the total stored scalar count (`num_blocks * block_r * block_c`) of a BSR matrix.
#[no_mangle]
pub extern "C" fn synop_sparse_bsr_nnz(
    handle: *const SynopBsrMatrixHandle,
    out_nnz: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_nnz, "out_nnz")?;
        *out = h.inner.blocks.len();
        Ok(())
    })
}

/// Computes Block-Sparse Matrix Multiply `Y = A_bsr @ x`.
#[no_mangle]
pub extern "C" fn synop_sparse_bsr_spmm(
    handle: *const SynopBsrMatrixHandle,
    x: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = h.inner.spmm(&ctx, &to_l2(hx)).map_err(map_tensor_err)?;
        *out_slot = from_l2(out);
        Ok(())
    })
}

// ============================================================================
// 5. Spatial & Graph Primitives
// ============================================================================

/// Exact FP32 k-Nearest Neighbors search (`points: [N, D]`, `queries: [Q, D]`).
/// Writes row-major `[Q * k]` neighbor indices into `out_indices` and squared distances into
/// `out_dists_sq`. Passing `out_indices == NULL && out_dists_sq == NULL && cap == 0` queries the
/// required count in `out_total`.
#[no_mangle]
pub extern "C" fn synop_spatial_knn_search(
    points: *const SynopTensorHandle,
    queries: *const SynopTensorHandle,
    k: u32,
    out_indices: *mut u32,
    out_dists_sq: *mut f32,
    cap: usize,
    out_total: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(points, "points")?;
        let hq = require_non_null(queries, "queries")?;
        let ctx = cpu_ctx()?;
        let res: KnnResult = rust_knn_search(&ctx, &to_l2(hp), &to_l2(hq), k as usize)
            .map_err(map_tensor_err)?;
        let total = res.indices.len().saturating_mul(k as usize);
        if let Some(ot) = NonNull::new(out_total) {
            // SAFETY: `ot` is non-null and writable per C API contract.
            unsafe {
                *ot.as_ptr() = total;
            }
        }
        if out_indices.is_null() && out_dists_sq.is_null() && cap == 0 {
            if out_total.is_null() {
                return Err((
                    SYNOP_ERR_NULL_POINTER,
                    "out_indices, out_dists_sq, and out_total are all null".to_string(),
                ));
            }
            return Ok(());
        }
        let idx_dst = require_slice_mut(out_indices, cap, "out_indices")?;
        let dist_dst = require_slice_mut(out_dists_sq, cap, "out_dists_sq")?;
        if cap < total {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("knn output capacity {cap} < required {total}"),
            ));
        }
        let mut cursor = 0usize;
        for (i_row, d_row) in res.indices.iter().zip(res.dists_sq.iter()) {
            for (&idx, &d2) in i_row.iter().zip(d_row.iter()) {
                idx_dst[cursor] = idx as u32;
                dist_dst[cursor] = d2;
                cursor += 1;
            }
        }
        Ok(())
    })
}

/// Exact FP32 Euclidean radius neighbor search (`points: [N, D]`, `queries: [Q, D]`).
/// Passing `out_neighbors == NULL && cap == 0` queries the matched edge count in `out_count`.
#[no_mangle]
pub extern "C" fn synop_spatial_radius_search(
    points: *const SynopTensorHandle,
    queries: *const SynopTensorHandle,
    radius: f32,
    out_neighbors: *mut SynopRadiusNeighbor,
    cap: usize,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(points, "points")?;
        let hq = require_non_null(queries, "queries")?;
        if !radius.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("radius_search radius must be finite, got {radius}"),
            ));
        }
        let ctx = cpu_ctx()?;
        let edges =
            rust_radius_search(&ctx, &to_l2(hp), &to_l2(hq), radius).map_err(map_tensor_err)?;
        let total = edges.len();
        if let Some(oc) = NonNull::new(out_count) {
            // SAFETY: `oc` is non-null and writable per C API contract.
            unsafe {
                *oc.as_ptr() = total;
            }
        }
        if out_neighbors.is_null() && cap == 0 {
            if out_count.is_null() {
                return Err((
                    SYNOP_ERR_NULL_POINTER,
                    "both out_neighbors and out_count are null".to_string(),
                ));
            }
            return Ok(());
        }
        let dst = require_slice_mut(out_neighbors, cap, "out_neighbors")?;
        if cap < total {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_neighbors capacity {cap} < edge count {total}"),
            ));
        }
        for (slot, (q, p, dist)) in dst.iter_mut().zip(edges.into_iter()) {
            *slot = SynopRadiusNeighbor {
                query_idx: q as u32,
                point_idx: p as u32,
                dist: f64::from(dist),
            };
        }
        Ok(())
    })
}

/// PointNet++ capped-K ball query (`points: [N, D]`, `queries: [Q, D]`).
/// Writes row-major `[Q * max_samples]` point indices into `out_indices` (`UINT32_MAX` if no match).
#[no_mangle]
pub extern "C" fn synop_spatial_ball_query(
    points: *const SynopTensorHandle,
    queries: *const SynopTensorHandle,
    radius: f32,
    max_samples: u32,
    out_indices: *mut u32,
    cap: usize,
    out_total: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(points, "points")?;
        let hq = require_non_null(queries, "queries")?;
        if !radius.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("ball_query radius must be finite, got {radius}"),
            ));
        }
        let ctx = cpu_ctx()?;
        let rows = rust_ball_query(&ctx, &to_l2(hp), &to_l2(hq), radius, max_samples as usize)
            .map_err(map_tensor_err)?;
        let total = rows.len().saturating_mul(max_samples as usize);
        if let Some(ot) = NonNull::new(out_total) {
            // SAFETY: `ot` is non-null and writable per C API contract.
            unsafe {
                *ot.as_ptr() = total;
            }
        }
        if out_indices.is_null() && cap == 0 {
            if out_total.is_null() {
                return Err((
                    SYNOP_ERR_NULL_POINTER,
                    "both out_indices and out_total are null".to_string(),
                ));
            }
            return Ok(());
        }
        let dst = require_slice_mut(out_indices, cap, "out_indices")?;
        if cap < total {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("ball_query out_indices capacity {cap} < required {total}"),
            ));
        }
        let mut cursor = 0usize;
        for row in rows {
            for idx in row {
                dst[cursor] = if idx == usize::MAX {
                    u32::MAX
                } else {
                    idx as u32
                };
                cursor += 1;
            }
        }
        Ok(())
    })
}

/// Greedy Farthest Point Sampling (`points: [N, D]`), writing `num_samples` indices into `out_indices`.
#[no_mangle]
pub extern "C" fn synop_spatial_farthest_point_sampling(
    points: *const SynopTensorHandle,
    num_samples: u32,
    start_idx: u32,
    out_indices: *mut u32,
    cap: usize,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(points, "points")?;
        let ctx = cpu_ctx()?;
        let res = rust_fps(&ctx, &to_l2(hp), num_samples as usize, start_idx as usize)
            .map_err(map_tensor_err)?;
        let count = res.len();
        if let Some(oc) = NonNull::new(out_count) {
            // SAFETY: `oc` is non-null and writable per C API contract.
            unsafe {
                *oc.as_ptr() = count;
            }
        }
        if out_indices.is_null() && cap == 0 {
            if out_count.is_null() {
                return Err((
                    SYNOP_ERR_NULL_POINTER,
                    "both out_indices and out_count are null".to_string(),
                ));
            }
            return Ok(());
        }
        let dst = require_slice_mut(out_indices, cap, "out_indices")?;
        if cap < count {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("fps out_indices capacity {cap} < count {count}"),
            ));
        }
        for (slot, idx) in dst.iter_mut().zip(res.into_iter()) {
            *slot = idx as u32;
        }
        Ok(())
    })
}

/// Segmented scatter-reduce (`sum`, `mean`, `max`, `min`) for graph neural network aggregation.
#[no_mangle]
pub extern "C" fn synop_spatial_scatter_reduce(
    src: *const SynopTensorHandle,
    dst_indices: *const u32,
    edge_count: usize,
    num_dst: u32,
    reduce_cstr: *const c_char,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hs = require_non_null(src, "src")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let dst_u32 = require_slice(dst_indices, edge_count, "dst_indices")?;
        let mode = optional_cstr(reduce_cstr, "reduce_cstr")?.unwrap_or("sum");
        let op = match mode.to_ascii_lowercase().as_str() {
            "sum" => ScatterReduceOp::Sum,
            "mean" => ScatterReduceOp::Mean,
            "max" => ScatterReduceOp::Max,
            "min" => ScatterReduceOp::Min,
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!(
                        "unknown scatter_reduce mode '{other}' (expected 'sum', 'mean', 'max', 'min')"
                    ),
                ))
            }
        };
        let ctx = cpu_ctx()?;
        let dst: Vec<usize> = dst_u32.iter().map(|&i| i as usize).collect();
        let out = rust_scatter_reduce(&ctx, &to_l2(hs), &dst, num_dst as usize, op)
            .map_err(map_tensor_err)?;
        *out_slot = from_l2(out);
        Ok(())
    })
}

/// Numerically stable per-destination-node edge softmax (`[E, H] -> [E, H]`) for GAT / GraphTransformer.
#[no_mangle]
pub extern "C" fn synop_spatial_scatter_softmax(
    edge_logits: *const SynopTensorHandle,
    dst_indices: *const u32,
    edge_count: usize,
    num_dst: u32,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hl = require_non_null(edge_logits, "edge_logits")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let dst_u32 = require_slice(dst_indices, edge_count, "dst_indices")?;
        let ctx = cpu_ctx()?;
        let dst: Vec<usize> = dst_u32.iter().map(|&i| i as usize).collect();
        let out = rust_scatter_softmax_gpu(&ctx, &to_l2(hl), &dst, num_dst as usize)
            .map_err(map_tensor_err)?;
        *out_slot = from_l2(out);
        Ok(())
    })
}

// ============================================================================
// 6. Full 45/45 `synop-tensor` `pub use` Backend Catalog & Type Witness
// ============================================================================

/// Live Layer 2 backend metadata & compile-time type-coverage witness anchoring all 45
/// `synop-tensor` `pub use` symbols.
#[no_mangle]
#[allow(clippy::type_complexity)]
pub extern "C" fn synop_tensor_backend_catalog(
    out: *mut SynopTensorBackendCatalog,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let _ = (
            LinalgBackendRegistry::global(),
            SparseSpatialBackendRegistry::global(),
        );
        let _scatter_softmax_fn: fn(
            &[f32],
            &[usize],
            usize,
            usize,
        ) -> synop_tensor::TensorResult<Vec<f32>> = synop_tensor::scatter_softmax;
        let _witness: Option<(
            synop_tensor::EighResult,
            synop_tensor::KnnResult,
            synop_tensor::LuResult,
            synop_tensor::QrResult,
            synop_tensor::SvdResult,
            synop_tensor::CpuLinalgBackend,
            synop_tensor::CudaLinalgBackend,
            synop_tensor::CpuSparseSpatialBackend,
            synop_tensor::CudaSparseSpatialBackend,
            synop_tensor::CsrDeviceBuffers,
            synop_tensor::CudaSolverHandle,
            synop_tensor::CusolverDnVTable,
            synop_tensor::TensorResult<()>,
            Box<dyn synop_tensor::LinalgBackend>,
            Box<dyn synop_tensor::LinearOperator>,
            Box<dyn synop_tensor::SparseSpatialBackend>,
        )> = None;
        *out_ref = SynopTensorBackendCatalog {
            cusolver_handle_creates: rust_cusolver_handle_creates() as u64,
            cusolver_svd_calls: rust_cusolver_svd_calls() as u64,
            gpu_krylov_kernel_launches: rust_gpu_krylov_launches() as u64,
            cusolver_vtable_bytes: core::mem::size_of::<synop_tensor::CusolverDnVTable>() as u32,
            csr_device_buffers_bytes: core::mem::size_of::<synop_tensor::CsrDeviceBuffers>() as u32,
            inline_shape_strides_bytes: core::mem::size_of::<InlineShapeStrides>() as u32,
            tensor_meta_bytes: core::mem::size_of::<TensorMeta>() as u32,
            pub_use_symbol_count: 45,
            linalg_backends_registered: 1,
            sparse_spatial_backends_registered: 1,
            _pad0: [0u8; 2],
        };
        Ok(())
    })
}
