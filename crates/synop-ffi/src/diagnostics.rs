//! Pure C99 ABI (`extern "C"`) bindings for the `synop-inspect` Deep Diagnostics Suite:
//! - [`JacobianLens`]: exact cyclic Jacobi SVD, matrix-free JVP/VJP spectral analysis, sensitivity maps
//! - [`GradientChecker`]: Forward 1st / Central 2nd / Richardson 4th scalar grad check,
//!   matrix-free VJP/JVP adjoint check, Hessian symmetry check
//! - [`NormChecker`]: 1D/2D tensor norms, FP8 headroom, power-iteration spectral norm & stable rank
//! - [`DiagnosticsSuite`]: stateful multi-layer observer + RFC 8259 JSON / Markdown / HTML exporters
//!
//! Every entry point is guarded by [`crate::firewall::ffi_guard`] with strict `NonNull` / `CStr` /
//! slice validation and fixed-layout `#[repr(C)]` PODs.

use core::cell::Cell;
use core::ffi::{c_char, c_void, CStr};
use core::ptr::NonNull;

use synop_inspect::{
    DiagnosticFinding, DiagnosticsSnapshot, DiagnosticsSuite, FiniteDiffMethod, GradCheckConfig,
    GradCheckSummary, GradientChecker, InspectError, InspectResult, JacobianLayerSummary,
    JacobianLens, JacobianLensConfig, LayerFlowRatio, LayerNormInput, NormCheckReport, NormChecker,
    NormCheckerConfig, SeverityLevel,
};

use crate::firewall::{
    ffi_guard, require_non_null, require_non_null_mut, require_slice, require_slice_mut, FfiResult,
    SynopStatus, SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER, SYNOP_OK,
};

// ============================================================================
// 1. C99 Callback Typedefs
// ============================================================================

/// Scalar function callback `f: R^n -> R` across the C99 ABI.
pub type SynopDiagScalarFn = Option<
    unsafe extern "C" fn(
        x: *const f64,
        len: usize,
        user_data: *mut c_void,
        out_val: *mut f64,
    ) -> SynopStatus,
>;

/// Vector linear-map callback (`JVP`, `VJP`, or `HVP`) across the C99 ABI.
pub type SynopDiagVecFn = Option<
    unsafe extern "C" fn(
        v: *const f64,
        in_len: usize,
        user_data: *mut c_void,
        out_y: *mut f64,
        out_len: usize,
    ) -> SynopStatus,
>;

/// Optional user-data destructor callback across the C99 ABI.
pub type SynopDiagDropFn = Option<unsafe extern "C" fn(user_data: *mut c_void)>;

// ============================================================================
// 2. Fixed-Layout `#[repr(C)]` POD Structs (Exact ABI Sizes)
// ============================================================================

/// C99 POD summary of `JacobianSpectrumReport` (`80` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopJacobianSpectrumInfo {
    pub in_dim: u64,
    pub out_dim: u64,
    pub sigma_max: f64,
    pub sigma_min: f64,
    pub condition_number: f64,
    pub frobenius_norm_sq: f64,
    pub frobenius_norm: f64,
    pub mean_squared_gain_chi1: f64,
    pub stable_rank: f64,
    pub effective_rank: f64,
}

/// C99 POD summary of `GradCheckReport` (`56` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopGradCheckInfo {
    pub num_elements: u64,
    pub worst_index: u64,
    pub non_finite_count: u64,
    pub max_abs_err: f64,
    pub max_rel_err: f64,
    pub mean_abs_err: f64,
    pub passed: u8,
    pub method: u8,
    pub _pad0: [u8; 6],
}

/// C99 POD summary of `AdjointCheckReport` / `HessianSymmetryReport` (`48` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopAdjointCheckInfo {
    pub num_probes: u64,
    pub worst_probe: u64,
    pub non_finite_count: u64,
    pub max_abs_err: f64,
    pub max_rel_err: f64,
    pub passed: u8,
    pub _pad0: [u8; 7],
}

/// C99 POD summary of `TensorNormMetrics` (`112` bytes, `align(8)`).
///
/// `spectral_norm` and `stable_rank` are `-1.0` when 1D or not computed.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopTensorNormInfo {
    pub numel: u64,
    pub nan_count: u64,
    pub pos_inf_count: u64,
    pub neg_inf_count: u64,
    pub l1_norm: f64,
    pub l2_norm: f64,
    pub linf_norm: f64,
    pub rms_norm: f64,
    pub crest_factor: f64,
    pub zero_fraction: f64,
    pub subnormal_fraction: f64,
    pub fp8_e4m3_headroom_db: f64,
    pub spectral_norm: f64,
    pub stable_rank: f64,
}

/// C99 POD summary of per-layer norm health (`64` bytes, `align(8)`).
///
/// Absent optional metrics (`grad_l2`, `update_l2`, ratios, `grad_norm_z_score`) are `-1.0`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopLayerHealthInfo {
    pub weight_l2: f64,
    pub grad_l2: f64,
    pub update_l2: f64,
    pub update_to_weight_ratio: f64,
    pub grad_to_weight_ratio: f64,
    pub grad_norm_z_score: f64,
    pub clip_saturated: u8,
    pub has_critical: u8,
    pub finding_count: u16,
    pub _pad0: [u8; 4],
    pub path_id: u32,
    pub _pad1: u32,
}

const _: () = {
    assert!(core::mem::size_of::<SynopJacobianSpectrumInfo>() == 80);
    assert!(core::mem::size_of::<SynopGradCheckInfo>() == 56);
    assert!(core::mem::size_of::<SynopAdjointCheckInfo>() == 48);
    assert!(core::mem::size_of::<SynopTensorNormInfo>() == 112);
    assert!(core::mem::size_of::<SynopLayerHealthInfo>() == 64);
};

// ============================================================================
// 3. Opaque Handle: `SynopDiagnosticsSuiteHandle`
// ============================================================================

/// Opaque 8-byte C handle owning a stateful `DiagnosticsSuite` plus accumulated
/// `JacobianLayerSummary`s, `GradCheckSummary`s, and the latest unified `DiagnosticsSnapshot`.
pub struct SynopDiagnosticsSuiteHandle {
    suite: DiagnosticsSuite,
    step: u64,
    norm_report: Option<NormCheckReport>,
    jacobians: Vec<JacobianLayerSummary>,
    grad_checks: Vec<GradCheckSummary>,
    snapshot: DiagnosticsSnapshot,
}

impl SynopDiagnosticsSuiteHandle {
    fn new(model_name: &str) -> Self {
        let suite = DiagnosticsSuite::with_defaults(model_name);
        let snapshot = DiagnosticsSnapshot::new(0, model_name);
        Self {
            suite,
            step: 0,
            norm_report: None,
            jacobians: Vec::new(),
            grad_checks: Vec::new(),
            snapshot,
        }
    }

    fn rebuild_snapshot(&mut self) {
        let mut extra_findings: Vec<DiagnosticFinding> = Vec::new();
        for j in &self.jacobians {
            if j.is_exploding {
                extra_findings.push(DiagnosticFinding {
                    severity: SeverityLevel::Warn,
                    category: "jacobian_exploding",
                    path_id: j.path_id,
                    message: format!(
                        "layer '{}' Jacobian sigma_max={:.3e} (log={:.3}) indicates exploding gain",
                        j.layer_name, j.sigma_max, j.log_sigma_max
                    ),
                });
            } else if j.is_vanishing {
                extra_findings.push(DiagnosticFinding {
                    severity: SeverityLevel::Warn,
                    category: "jacobian_vanishing",
                    path_id: j.path_id,
                    message: format!(
                        "layer '{}' Jacobian sigma_max={:.3e} (log={:.3}) indicates vanishing gain",
                        j.layer_name, j.sigma_max, j.log_sigma_max
                    ),
                });
            }
        }
        for g in &self.grad_checks {
            if !g.passed {
                extra_findings.push(DiagnosticFinding {
                    severity: SeverityLevel::Critical,
                    category: "gradcheck_failed",
                    path_id: g.path_id,
                    message: format!(
                        "gradcheck '{}' failed ({}/{} elements, max_rel_err={:.3e}, cosine={:.6})",
                        g.name, g.num_failed, g.num_checked, g.max_rel_error, g.cosine_similarity
                    ),
                });
            }
        }

        let mut snap = DiagnosticsSnapshot::new(self.step, self.suite.model_name());
        if let Some(ref nr) = self.norm_report {
            snap = snap.with_norm_report(nr.clone());
        }
        snap = snap
            .with_jacobian_layers(self.jacobians.clone())
            .with_grad_checks(self.grad_checks.clone())
            .with_findings(extra_findings);
        self.snapshot = snap;
    }

    fn merge_or_replace_norm_report(&mut self, step: u64, rep: NormCheckReport) {
        let eps = self.suite.norm_checker().config().eps;
        let flow_min = self.suite.norm_checker().config().layer_flow_ratio_min;
        let flow_max = self.suite.norm_checker().config().layer_flow_ratio_max;

        let same_step = self.norm_report.as_ref().is_some_and(|r| r.step == step);
        if same_step {
            if let Some(ref mut existing) = self.norm_report {
                // Compute adjacent-layer gradient flow ratio if previous & new layer both have finite grads.
                let prev_grad = existing.layers.iter().rev().find_map(|l| {
                    l.grad_norms.as_ref().and_then(|g| {
                        if !g.has_non_finite() && g.l2_norm.is_finite() {
                            Some((l.layer_name.clone(), l.path_id, g.l2_norm))
                        } else {
                            None
                        }
                    })
                });
                if let (Some((prev_name, _, prev_l2)), Some(new_layer)) =
                    (prev_grad, rep.layers.first())
                {
                    if let Some(ref gn) = new_layer.grad_norms {
                        if !gn.has_non_finite() && gn.l2_norm.is_finite() {
                            let denom = if gn.l2_norm > eps { gn.l2_norm } else { eps };
                            let ratio = prev_l2 / denom;
                            existing.flow_ratios.push(LayerFlowRatio {
                                from_layer: prev_name.clone(),
                                to_layer: new_layer.layer_name.clone(),
                                grad_norm_ratio: ratio,
                            });
                            if ratio < flow_min {
                                existing.inspect_report.push_finding(
                                    SeverityLevel::Warn,
                                    "vanishing_gradient_flow",
                                    new_layer.path_id,
                                    format!(
                                        "gradient flow ratio '{}' -> '{}' = {:.3e} below min {:.3e}",
                                        prev_name, new_layer.layer_name, ratio, flow_min
                                    ),
                                );
                            } else if ratio > flow_max {
                                existing.inspect_report.push_finding(
                                    SeverityLevel::Warn,
                                    "exploding_gradient_flow",
                                    new_layer.path_id,
                                    format!(
                                        "gradient flow ratio '{}' -> '{}' = {:.3e} above max {:.3e}",
                                        prev_name, new_layer.layer_name, ratio, flow_max
                                    ),
                                );
                            }
                        }
                    }
                }

                existing.layers.extend(rep.layers);
                existing
                    .inspect_report
                    .findings
                    .extend(rep.inspect_report.findings);

                let mut param_sq = 0.0f64;
                let mut grad_sq = 0.0f64;
                let mut with_grads = 0usize;
                let mut saturated = 0usize;
                for l in &existing.layers {
                    if l.weight_norms.l2_norm.is_finite() {
                        param_sq += l.weight_norms.l2_norm * l.weight_norms.l2_norm;
                    }
                    if let Some(ref g) = l.grad_norms {
                        with_grads += 1;
                        if g.l2_norm.is_finite() {
                            grad_sq += g.l2_norm * g.l2_norm;
                        }
                        if l.clip_saturated {
                            saturated += 1;
                        }
                    }
                }
                existing.global_param_l2 = param_sq.sqrt();
                existing.global_grad_l2 = grad_sq.sqrt();
                existing.clip_saturation_rate = if with_grads > 0 {
                    (saturated as f64) / (with_grads as f64)
                } else {
                    0.0
                };
            }
        } else {
            self.step = step;
            self.norm_report = Some(rep);
        }
    }
}

// ============================================================================
// Internal Helpers
// ============================================================================

#[inline]
fn map_inspect_err(e: InspectError) -> (SynopStatus, String) {
    match e {
        InspectError::InvalidArgument(_)
        | InspectError::InvalidArgumentDetail(_)
        | InspectError::EmptyObservation(_)
        | InspectError::ExplicitDequantRequired { .. }
        | InspectError::SessionLimitExceeded { .. } => (SYNOP_ERR_INVALID_ARG, e.to_string()),
        InspectError::Compute(_) | InspectError::Tensor(_) => (SYNOP_ERR_COMPUTE, e.to_string()),
    }
}

#[inline]
fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` is non-null; caller guarantees a valid NUL-terminated C string for this call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

#[inline]
fn parse_fd_method(method: u32) -> FfiResult<FiniteDiffMethod> {
    match method {
        0 => Ok(FiniteDiffMethod::Forward1st),
        1 => Ok(FiniteDiffMethod::Central2nd),
        2 => Ok(FiniteDiffMethod::Richardson4th),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown FiniteDiffMethod tag {other} (expected 0=Forward1st, 1=Central2nd, 2=Richardson4th)"),
        )),
    }
}

#[inline]
fn write_spectrum_outputs(
    report: &synop_inspect::JacobianSpectrumReport,
    out_info: &mut SynopJacobianSpectrumInfo,
    out_svs: *mut f64,
    sv_cap: usize,
    out_sv_len: *mut usize,
) -> FfiResult<()> {
    *out_info = SynopJacobianSpectrumInfo {
        in_dim: report.in_dim as u64,
        out_dim: report.out_dim as u64,
        sigma_max: report.sigma_max,
        sigma_min: report.sigma_min,
        condition_number: report.condition_number,
        frobenius_norm_sq: report.frobenius_norm_sq,
        frobenius_norm: report.frobenius_norm,
        mean_squared_gain_chi1: report.mean_squared_gain_chi1,
        stable_rank: report.stable_rank,
        effective_rank: report.effective_rank,
    };
    let sv_len = report.singular_values.len();
    if let Some(olen) = NonNull::new(out_sv_len) {
        // SAFETY: `olen` is non-null and writable per C API contract.
        unsafe {
            *olen.as_ptr() = sv_len;
        }
    }
    if !out_svs.is_null() && sv_cap > 0 {
        let dst = require_slice_mut(out_svs, sv_cap, "out_svs")?;
        let copy_n = sv_len.min(sv_cap);
        dst[..copy_n].copy_from_slice(&report.singular_values[..copy_n]);
    }
    Ok(())
}

#[inline]
fn write_export_string(
    text: &str,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> FfiResult<()> {
    let bytes = text.as_bytes();
    let required = bytes.len() + 1;
    if let Some(olen) = NonNull::new(out_len) {
        // SAFETY: `olen` is non-null and writable per C API contract.
        unsafe {
            *olen.as_ptr() = required;
        }
    }
    if out_buf.is_null() {
        if out_len.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "both out_buf and out_len are null".to_string(),
            ));
        }
        return Ok(());
    }
    let dst = require_slice_mut(out_buf as *mut u8, buf_cap, "out_buf")?;
    if buf_cap < required {
        return Err((
            SYNOP_ERR_INVALID_ARG,
            format!("out_buf too small: need {required} (incl. NUL), got {buf_cap}"),
        ));
    }
    dst[..bytes.len()].copy_from_slice(bytes);
    dst[bytes.len()] = 0;
    Ok(())
}

fn invoke_vec_cb(
    cb: unsafe extern "C" fn(*const f64, usize, *mut c_void, *mut f64, usize) -> SynopStatus,
    v: &[f64],
    out_len: usize,
    user_data: *mut c_void,
    cb_status: &Cell<Option<SynopStatus>>,
    label: &str,
) -> InspectResult<Vec<f64>> {
    let mut out = vec![0.0f64; out_len];
    // SAFETY: `v` has `v.len()` readable doubles, `out` has `out_len` writable doubles, and
    // `cb` / `user_data` are valid for the synchronous lifetime of the FFI invocation.
    let st = unsafe { cb(v.as_ptr(), v.len(), user_data, out.as_mut_ptr(), out_len) };
    if st != SYNOP_OK {
        cb_status.set(Some(st));
        return Err(InspectError::InvalidArgumentDetail(format!(
            "{label} callback failed with status {st}"
        )));
    }
    Ok(out)
}

fn invoke_scalar_cb(
    cb: unsafe extern "C" fn(*const f64, usize, *mut c_void, *mut f64) -> SynopStatus,
    x: &[f64],
    user_data: *mut c_void,
    cb_status: &Cell<Option<SynopStatus>>,
) -> InspectResult<f64> {
    let mut out = 0.0f64;
    // SAFETY: `x` has `x.len()` readable doubles, `&mut out` is writable, and `cb` / `user_data`
    // are valid for the synchronous lifetime of the FFI invocation.
    let st = unsafe { cb(x.as_ptr(), x.len(), user_data, &mut out) };
    if st != SYNOP_OK {
        cb_status.set(Some(st));
        return Err(InspectError::InvalidArgumentDetail(format!(
            "scalar callback failed with status {st}"
        )));
    }
    Ok(out)
}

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

/// 8. Allocates a new opaque `SynopDiagnosticsSuiteHandle` for `model_name`.
#[no_mangle]
pub extern "C" fn synop_diag_suite_new(
    model_name: *const c_char,
    out_handle: *mut *mut SynopDiagnosticsSuiteHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let name = require_cstr(model_name, "model_name")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopDiagnosticsSuiteHandle::new(name)));
        Ok(())
    })
}

/// 9. Frees a `SynopDiagnosticsSuiteHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_diag_suite_free(handle: *mut SynopDiagnosticsSuiteHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_diag_suite_new` and is freed at most once.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// 10. Observes a single layer's weights (and optional grads/updates) at `step`, updates online
///     Welford baselines and the suite snapshot, and writes per-layer health into `out_health`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_diag_suite_observe_layer(
    handle: *mut SynopDiagnosticsSuiteHandle,
    step: u64,
    path_id: u32,
    layer_name: *const c_char,
    weights: *const f32,
    w_len: usize,
    rows: usize,
    cols: usize,
    grads: *const f32,
    g_len: usize,
    updates: *const f32,
    u_len: usize,
    clip_threshold: f64,
    out_health: *mut SynopLayerHealthInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let name = require_cstr(layer_name, "layer_name")?;
        let w_slice = require_slice(weights, w_len, "weights")?;

        let g_slice = if !grads.is_null() {
            Some(require_slice(grads, g_len, "grads")?)
        } else {
            None
        };
        let u_slice = if !updates.is_null() {
            Some(require_slice(updates, u_len, "updates")?)
        } else {
            None
        };

        let clip_opt = if clip_threshold.is_nan() || clip_threshold.is_infinite() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "clip_threshold must be finite".to_string(),
            ));
        } else if clip_threshold > 0.0 {
            Some(clip_threshold)
        } else {
            None
        };

        let mut input = LayerNormInput::new(path_id, name, w_slice);
        if rows > 0 && cols > 0 {
            let expected = rows.checked_mul(cols).ok_or_else(|| {
                (
                    SYNOP_ERR_INVALID_ARG,
                    format!("rows({rows}) * cols({cols}) overflowed usize"),
                )
            })?;
            if expected != w_len {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("weight shape {rows}x{cols} ({expected}) != w_len ({w_len})"),
                ));
            }
            input = input.with_weight_shape(rows, cols);
        } else if rows > 0 || cols > 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("both rows and cols must be > 0 or both 0 (got rows={rows}, cols={cols})"),
            ));
        }
        if let Some(g) = g_slice {
            input = input.with_grads(g);
        }
        if let Some(u) = u_slice {
            input = input.with_updates(u);
        }

        let rep = h
            .suite
            .norm_checker_mut()
            .observe_step(step, &[input], clip_opt)
            .map_err(map_inspect_err)?;

        let layer = rep.layers.first().ok_or_else(|| {
            (
                SYNOP_ERR_COMPUTE,
                "NormChecker::observe_step returned empty layer list".to_string(),
            )
        })?;
        let finding_count = rep.inspect_report.findings.len().min(u16::MAX as usize) as u16;
        let has_critical = rep
            .inspect_report
            .findings
            .iter()
            .any(|f| f.severity == SeverityLevel::Critical);

        let health = SynopLayerHealthInfo {
            weight_l2: layer.weight_norms.l2_norm,
            grad_l2: layer.grad_norms.as_ref().map_or(-1.0, |g| g.l2_norm),
            update_l2: layer.update_norms.as_ref().map_or(-1.0, |u| u.l2_norm),
            update_to_weight_ratio: layer.update_to_weight_ratio.unwrap_or(-1.0),
            grad_to_weight_ratio: layer.grad_to_weight_ratio.unwrap_or(-1.0),
            grad_norm_z_score: layer.grad_norm_z_score.unwrap_or(-1.0),
            clip_saturated: u8::from(layer.clip_saturated),
            has_critical: u8::from(has_critical),
            finding_count,
            _pad0: [0u8; 4],
            path_id: layer.path_id,
            _pad1: 0,
        };

        h.merge_or_replace_norm_report(step, rep);
        h.rebuild_snapshot();

        if let Some(out) = NonNull::new(out_health) {
            // SAFETY: `out` is non-null and writable per C API contract.
            unsafe {
                *out.as_ptr() = health;
            }
        }
        Ok(())
    })
}

/// 11. Records a Jacobian spectrum summary into the diagnostics suite snapshot.
#[no_mangle]
pub extern "C" fn synop_diag_suite_record_jacobian(
    handle: *mut SynopDiagnosticsSuiteHandle,
    path_id: u32,
    layer_name: *const c_char,
    spec: *const SynopJacobianSpectrumInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let name = require_cstr(layer_name, "layer_name")?;
        let s = require_non_null(spec, "spec")?;
        let cfg = JacobianLensConfig::default();
        let is_vanishing = !s.sigma_max.is_finite() || s.sigma_max < cfg.vanishing_threshold;
        let is_exploding = !s.sigma_max.is_finite() || s.sigma_max > cfg.exploding_threshold;
        let summary = JacobianLayerSummary::new(
            path_id,
            name,
            s.sigma_max,
            s.sigma_min,
            s.condition_number,
            s.frobenius_norm,
            s.stable_rank,
            s.effective_rank,
            is_vanishing,
            is_exploding,
        );
        h.jacobians.push(summary);
        h.rebuild_snapshot();
        Ok(())
    })
}

/// 12. Records a gradient check summary into the diagnostics suite snapshot.
#[no_mangle]
pub extern "C" fn synop_diag_suite_record_grad_check(
    handle: *mut SynopDiagnosticsSuiteHandle,
    path_id: u32,
    name: *const c_char,
    gc: *const SynopGradCheckInfo,
    rtol: f64,
    atol: f64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let label = require_cstr(name, "name")?;
        let g = require_non_null(gc, "gc")?;
        if !rtol.is_finite() || rtol < 0.0 || !atol.is_finite() || atol < 0.0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "rtol and atol must be finite and >= 0.0".to_string(),
            ));
        }
        let passed = g.passed != 0;
        let summary = GradCheckSummary {
            path_id,
            name: label.to_owned(),
            passed,
            max_abs_error: g.max_abs_err,
            max_rel_error: g.max_rel_err,
            cosine_similarity: if passed { 1.0 } else { 0.0 },
            num_checked: g.num_elements as usize,
            num_failed: if passed {
                0
            } else {
                (g.non_finite_count as usize).max(1)
            },
            rtol,
            atol,
        };
        h.grad_checks.push(summary);
        h.rebuild_snapshot();
        Ok(())
    })
}

/// 13. Exports the current suite snapshot as RFC 8259 JSON (standard 2-pass size query when
///     `out_buf == NULL`, writing required byte length including NUL into `out_len`).
#[no_mangle]
pub extern "C" fn synop_diag_suite_export_json(
    handle: *const SynopDiagnosticsSuiteHandle,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let json = h.snapshot.to_json();
        write_export_string(&json, out_buf, buf_cap, out_len)
    })
}

/// 14. Exports the current suite snapshot as GitHub-Flavored Markdown (2-pass size query).
#[no_mangle]
pub extern "C" fn synop_diag_suite_export_markdown(
    handle: *const SynopDiagnosticsSuiteHandle,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let md = h.snapshot.to_markdown();
        write_export_string(&md, out_buf, buf_cap, out_len)
    })
}

/// 15. Exports the current suite snapshot as a self-contained interactive SVG HTML dashboard
///     (2-pass size query).
#[no_mangle]
pub extern "C" fn synop_diag_suite_export_html(
    handle: *const SynopDiagnosticsSuiteHandle,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let html = h.snapshot.to_html();
        write_export_string(&html, out_buf, buf_cap, out_len)
    })
}

/// 16. Queries whether the current suite snapshot contains any `Critical` diagnostic finding.
#[no_mangle]
pub extern "C" fn synop_diag_suite_has_critical(
    handle: *const SynopDiagnosticsSuiteHandle,
    out_has_critical: *mut u8,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_has_critical, "out_has_critical")?;
        *out = u8::from(h.snapshot.has_critical());
        Ok(())
    })
}
