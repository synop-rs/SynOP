//! Jacobian, gradient check, and tensor norm C99 ABI entry points.

use core::cell::Cell;
use core::ffi::c_void;
use synop_inspect::{
    GradCheckConfig, GradientChecker, JacobianLens, JacobianLensConfig, NormChecker,
    NormCheckerConfig,
};
use crate::firewall::{
    ffi_guard, require_non_null_mut, require_slice, require_slice_mut, SynopStatus,
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER,
};

use super::types::{
    SynopAdjointCheckInfo, SynopDiagScalarFn, SynopDiagVecFn, SynopGradCheckInfo,
    SynopJacobianSpectrumInfo, SynopTensorNormInfo, invoke_scalar_cb, invoke_vec_cb,
    map_inspect_err, parse_fd_method, write_spectrum_outputs,
};

// ============================================================================
// 4. 16 Pure C99 ABI Functions
// ============================================================================

/// 1. Exact cyclic Jacobi SVD spectral analysis of a row-major `out_dim x in_dim` Jacobian.
#[no_mangle]
pub extern "C" fn synop_diag_jacobian_exact_matrix(
    jac_row_major: *const f64,
    out_dim: usize,
    in_dim: usize,
    out_info: *mut SynopJacobianSpectrumInfo,
    out_svs: *mut f64,
    sv_cap: usize,
    out_sv_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let info_out = require_non_null_mut(out_info, "out_info")?;
        if out_dim == 0 || in_dim == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "out_dim and in_dim must be > 0".to_string(),
            ));
        }
        let total = out_dim.checked_mul(in_dim).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("out_dim({out_dim}) * in_dim({in_dim}) overflowed usize"),
            )
        })?;
        let jac = require_slice(jac_row_major, total, "jac_row_major")?;
        let report = JacobianLens::analyze_exact_matrix(jac, out_dim, in_dim)
            .map_err(map_inspect_err)?;
        write_spectrum_outputs(&report, info_out, out_svs, sv_cap, out_sv_len)
    })
}

/// 2. Matrix-free randomized Hutchinson + subspace iteration Jacobian spectral analysis.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_diag_jacobian_matrix_free(
    in_dim: usize,
    out_dim: usize,
    power_iters: usize,
    top_k: usize,
    hutchinson_probes: usize,
    seed: u64,
    jvp_fn: SynopDiagVecFn,
    vjp_fn: SynopDiagVecFn,
    user_data: *mut c_void,
    out_info: *mut SynopJacobianSpectrumInfo,
    out_svs: *mut f64,
    sv_cap: usize,
    out_sv_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let info_out = require_non_null_mut(out_info, "out_info")?;
        let jvp = jvp_fn.ok_or_else(|| {
            (
                SYNOP_ERR_NULL_POINTER,
                "null callback pointer: jvp_fn".to_string(),
            )
        })?;
        let vjp = vjp_fn.ok_or_else(|| {
            (
                SYNOP_ERR_NULL_POINTER,
                "null callback pointer: vjp_fn".to_string(),
            )
        })?;

        let cfg = JacobianLensConfig {
            power_iters,
            top_k,
            hutchinson_probes,
            seed,
            ..JacobianLensConfig::default()
        };
        let lens = JacobianLens::new(cfg).map_err(map_inspect_err)?;
        let cb_status = Cell::new(None);
        let report = lens
            .analyze_matrix_free(
                in_dim,
                out_dim,
                |v| invoke_vec_cb(jvp, v, out_dim, user_data, &cb_status, "jvp_fn"),
                |u| invoke_vec_cb(vjp, u, in_dim, user_data, &cb_status, "vjp_fn"),
            )
            .map_err(|e| match cb_status.get() {
                Some(st) => (st, e.to_string()),
                None => map_inspect_err(e),
            })?;
        write_spectrum_outputs(&report, info_out, out_svs, sv_cap, out_sv_len)
    })
}

/// 3. Per-input column L2 sensitivities (`out_in_sens[in_dim]`) and per-output row L2
///    sensitivities (`out_out_sens[out_dim]`) of a row-major `out_dim x in_dim` Jacobian.
#[no_mangle]
pub extern "C" fn synop_diag_jacobian_sensitivity(
    jac_row_major: *const f64,
    out_dim: usize,
    in_dim: usize,
    out_in_sens: *mut f64,
    out_out_sens: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        if out_in_sens.is_null() && out_out_sens.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "both out_in_sens and out_out_sens are null".to_string(),
            ));
        }
        if out_dim == 0 || in_dim == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "out_dim and in_dim must be > 0".to_string(),
            ));
        }
        let total = out_dim.checked_mul(in_dim).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("out_dim({out_dim}) * in_dim({in_dim}) overflowed usize"),
            )
        })?;
        let jac = require_slice(jac_row_major, total, "jac_row_major")?;
        let smap = JacobianLens::sensitivity_from_matrix(jac, out_dim, in_dim, in_dim)
            .map_err(map_inspect_err)?;
        if !out_in_sens.is_null() {
            let dst = require_slice_mut(out_in_sens, in_dim, "out_in_sens")?;
            dst.copy_from_slice(&smap.input_l2_sensitivities);
        }
        if !out_out_sens.is_null() {
            let dst = require_slice_mut(out_out_sens, out_dim, "out_out_sens")?;
            dst.copy_from_slice(&smap.output_l2_sensitivities);
        }
        Ok(())
    })
}

/// 4. Scalar gradient checker (Forward 1st / Central 2nd / Richardson 4th finite differences).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_diag_grad_check_scalar(
    x: *const f64,
    len: usize,
    analytic_grad: *const f64,
    method: u32,
    eps: f64,
    rtol: f64,
    atol: f64,
    f_fn: SynopDiagScalarFn,
    user_data: *mut c_void,
    out_info: *mut SynopGradCheckInfo,
    out_numeric_grad: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let info_out = require_non_null_mut(out_info, "out_info")?;
        let f_cb = f_fn.ok_or_else(|| {
            (
                SYNOP_ERR_NULL_POINTER,
                "null callback pointer: f_fn".to_string(),
            )
        })?;
        let fd_method = parse_fd_method(method)?;
        let x_slice = require_slice(x, len, "x")?;
        let grad_slice = require_slice(analytic_grad, len, "analytic_grad")?;

        let mut cfg = GradCheckConfig::for_method(fd_method);
        cfg.eps = eps;
        cfg.rtol = rtol;
        cfg.atol = atol;

        let checker = GradientChecker::new(cfg);
        let cb_status = Cell::new(None);
        let rep = checker
            .check_scalar_grad(x_slice, grad_slice, |pt| {
                invoke_scalar_cb(f_cb, pt, user_data, &cb_status)
            })
            .map_err(|e| match cb_status.get() {
                Some(st) => (st, e.to_string()),
                None => map_inspect_err(e),
            })?;

        *info_out = SynopGradCheckInfo {
            num_elements: rep.num_elements as u64,
            worst_index: rep.worst_index as u64,
            non_finite_count: rep.non_finite_count as u64,
            max_abs_err: rep.max_abs_err,
            max_rel_err: rep.max_rel_err,
            mean_abs_err: rep.mean_abs_err,
            passed: u8::from(rep.passed),
            method: method as u8,
            _pad0: [0u8; 6],
        };
        if !out_numeric_grad.is_null() {
            let dst = require_slice_mut(out_numeric_grad, len, "out_numeric_grad")?;
            dst.copy_from_slice(&rep.numeric_grad);
        }
        Ok(())
    })
}

/// 5. Matrix-free O(1) VJP/JVP adjoint consistency test (`<J v, u> == <v, J^T u>`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_diag_grad_check_adjoint(
    in_dim: usize,
    out_dim: usize,
    num_probes: usize,
    rtol: f64,
    atol: f64,
    seed: u64,
    jvp_fn: SynopDiagVecFn,
    vjp_fn: SynopDiagVecFn,
    user_data: *mut c_void,
    out_info: *mut SynopAdjointCheckInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let info_out = require_non_null_mut(out_info, "out_info")?;
        let jvp = jvp_fn.ok_or_else(|| {
            (
                SYNOP_ERR_NULL_POINTER,
                "null callback pointer: jvp_fn".to_string(),
            )
        })?;
        let vjp = vjp_fn.ok_or_else(|| {
            (
                SYNOP_ERR_NULL_POINTER,
                "null callback pointer: vjp_fn".to_string(),
            )
        })?;

        let cfg = GradCheckConfig {
            adjoint_probes: num_probes,
            rtol,
            atol,
            seed,
            ..GradCheckConfig::default()
        };
        let checker = GradientChecker::new(cfg);
        let cb_status = Cell::new(None);
        let rep = checker
            .check_adjoint_vjp_jvp(
                in_dim,
                out_dim,
                |v| invoke_vec_cb(jvp, v, out_dim, user_data, &cb_status, "jvp_fn"),
                |u| invoke_vec_cb(vjp, u, in_dim, user_data, &cb_status, "vjp_fn"),
            )
            .map_err(|e| match cb_status.get() {
                Some(st) => (st, e.to_string()),
                None => map_inspect_err(e),
            })?;

        *info_out = SynopAdjointCheckInfo {
            num_probes: rep.num_probes as u64,
            worst_probe: rep.worst_probe as u64,
            non_finite_count: rep.non_finite_count as u64,
            max_abs_err: rep.max_abs_err,
            max_rel_err: rep.max_rel_err,
            passed: u8::from(rep.passed),
            _pad0: [0u8; 7],
        };
        Ok(())
    })
}

/// 6. Matrix-free Hessian symmetry test (`<u, H v> == <v, H u>`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_diag_grad_check_hessian_symmetry(
    dim: usize,
    num_probes: usize,
    rtol: f64,
    atol: f64,
    seed: u64,
    hvp_fn: SynopDiagVecFn,
    user_data: *mut c_void,
    out_info: *mut SynopAdjointCheckInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let info_out = require_non_null_mut(out_info, "out_info")?;
        let hvp = hvp_fn.ok_or_else(|| {
            (
                SYNOP_ERR_NULL_POINTER,
                "null callback pointer: hvp_fn".to_string(),
            )
        })?;

        let cfg = GradCheckConfig {
            adjoint_probes: num_probes,
            rtol,
            atol,
            seed,
            ..GradCheckConfig::default()
        };
        let checker = GradientChecker::new(cfg);
        let cb_status = Cell::new(None);
        let nf_counter = Cell::new(0u64);
        let rep = checker
            .check_hessian_symmetry(dim, |v| {
                let out = invoke_vec_cb(hvp, v, dim, user_data, &cb_status, "hvp_fn")?;
                let nf = out.iter().filter(|x| !x.is_finite()).count() as u64;
                nf_counter.set(nf_counter.get().saturating_add(nf));
                Ok(out)
            })
            .map_err(|e| match cb_status.get() {
                Some(st) => (st, e.to_string()),
                None => map_inspect_err(e),
            })?;

        let dot_nf = u64::from(!rep.u_h_v_at_worst.is_finite() || !rep.v_h_u_at_worst.is_finite());
        let non_finite_count = nf_counter.get().max(dot_nf);

        *info_out = SynopAdjointCheckInfo {
            num_probes: rep.num_probes as u64,
            worst_probe: rep.worst_probe as u64,
            non_finite_count,
            max_abs_err: rep.max_abs_err,
            max_rel_err: rep.max_rel_err,
            passed: u8::from(rep.passed),
            _pad0: [0u8; 7],
        };
        Ok(())
    })
}

/// 7. Exact L1/L2/Linf/RMS/crest/sparsity/FP8-headroom and optional 2D spectral norm + stable rank.
#[no_mangle]
pub extern "C" fn synop_diag_tensor_norms(
    data: *const f32,
    len: usize,
    rows: usize,
    cols: usize,
    power_iters: usize,
    out_info: *mut SynopTensorNormInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let info_out = require_non_null_mut(out_info, "out_info")?;
        let slice = require_slice(data, len, "data")?;
        let shape = if rows > 0 && cols > 0 {
            let expected = rows.checked_mul(cols).ok_or_else(|| {
                (
                    SYNOP_ERR_INVALID_ARG,
                    format!("rows({rows}) * cols({cols}) overflowed usize"),
                )
            })?;
            if expected != len {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("matrix shape {rows}x{cols} ({expected}) != len ({len})"),
                ));
            }
            Some((rows, cols))
        } else if rows > 0 || cols > 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("both rows and cols must be > 0 or both 0 (got rows={rows}, cols={cols})"),
            ));
        } else {
            None
        };

        let mut cfg = NormCheckerConfig::default();
        if power_iters > 0 {
            cfg.spectral_power_iters = power_iters;
        }
        let checker = NormChecker::new(cfg).map_err(map_inspect_err)?;
        let m = checker.compute_tensor_norms(slice, shape);
        *info_out = SynopTensorNormInfo {
            numel: m.numel as u64,
            nan_count: m.nan_count as u64,
            pos_inf_count: m.pos_inf_count as u64,
            neg_inf_count: m.neg_inf_count as u64,
            l1_norm: m.l1_norm,
            l2_norm: m.l2_norm,
            linf_norm: m.linf_norm,
            rms_norm: m.rms_norm,
            crest_factor: m.crest_factor,
            zero_fraction: m.zero_fraction,
            subnormal_fraction: m.subnormal_fraction,
            fp8_e4m3_headroom_db: m.fp8_e4m3_headroom_db,
            spectral_norm: m.spectral_norm.unwrap_or(-1.0),
            stable_rank: m.stable_rank.unwrap_or(-1.0),
        };
        Ok(())
    })
}
