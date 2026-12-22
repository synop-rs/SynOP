//! C99 callback typedefs, POD structs, `SynopDiagnosticsSuiteHandle`, and helpers.

use core::cell::Cell;
use core::ffi::{c_char, c_void, CStr};
use core::ptr::NonNull;
use synop_inspect::{
    DiagnosticFinding, DiagnosticsSnapshot, DiagnosticsSuite, FiniteDiffMethod, GradCheckSummary,
    InspectError, InspectResult, JacobianLayerSummary, LayerFlowRatio, NormCheckReport,
    SeverityLevel,
};
use crate::firewall::{
    require_slice_mut, FfiResult, SynopStatus, SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG,
    SYNOP_ERR_NULL_POINTER, SYNOP_OK,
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
    pub(super) suite: DiagnosticsSuite,
    step: u64,
    norm_report: Option<NormCheckReport>,
    pub(super) jacobians: Vec<JacobianLayerSummary>,
    pub(super) grad_checks: Vec<GradCheckSummary>,
    pub(super) snapshot: DiagnosticsSnapshot,
}

impl SynopDiagnosticsSuiteHandle {
    pub(super) fn new(model_name: &str) -> Self {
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

    pub(super) fn rebuild_snapshot(&mut self) {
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

    pub(super) fn merge_or_replace_norm_report(&mut self, step: u64, rep: NormCheckReport) {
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
pub(super) fn map_inspect_err(e: InspectError) -> (SynopStatus, String) {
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
pub(super) fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` is non-null; caller guarantees a valid NUL-terminated C string for this call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

#[inline]
pub(super) fn parse_fd_method(method: u32) -> FfiResult<FiniteDiffMethod> {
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
pub(super) fn write_spectrum_outputs(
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
pub(super) fn write_export_string(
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

pub(super) fn invoke_vec_cb(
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

pub(super) fn invoke_scalar_cb(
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
