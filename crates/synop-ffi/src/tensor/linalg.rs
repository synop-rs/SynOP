//! Einsum, metadata, exact decompositions, Krylov solvers, and scaled/grouped GEMM.

use core::ffi::c_char;
use core::ptr::NonNull;
use synop_dtype::ScalarDType;
use synop_tensor::{
    cusolver_handle_creates as rust_cusolver_handle_creates,
    cusolver_svd_calls as rust_cusolver_svd_calls, einsum as rust_einsum,
    gpu_krylov_kernel_launches as rust_gpu_krylov_launches, grouped_mm as rust_grouped_mm,
    scaled_mm as rust_scaled_mm, DenseLinearOperator, EighResult, EinsumSpec,
    ExactDecompositionEngine, KrylovIterativeSolver, LinalgBackendRegistry, LuResult, QrResult,
    RandomizedSpectralEngine, SparseSpatialBackendRegistry, SvdResult, Tensor as L2Tensor,
    TensorMeta,
};
use crate::firewall::{
    ffi_guard, require_non_null, require_non_null_mut, require_slice, require_slice_mut,
    SynopStatus, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE,
};
use crate::foundation::parse_dtype;
use crate::{cpu_ctx, SynopTensorHandle};

use super::types::{
    SynopKrylovStats, SynopLinalgTelemetryInfo, SynopSlogdetResult, SynopTensorMetaInfo,
    copy_str_buf, from_l2, map_tensor_err, optional_cstr, require_cstr, to_l2, write_cstr_buf,
};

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
