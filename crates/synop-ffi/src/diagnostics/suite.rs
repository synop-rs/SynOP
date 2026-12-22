//! Diagnostics suite lifecycle, recording, export, and alert C99 ABI entry points.

use core::ffi::c_char;
use core::ptr::NonNull;
use synop_inspect::{
    GradCheckSummary, JacobianLayerSummary, JacobianLensConfig, LayerNormInput, SeverityLevel,
};
use crate::firewall::{
    ffi_guard, require_non_null, require_non_null_mut, require_slice, SynopStatus,
    SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG,
};

use super::types::{
    SynopDiagnosticsSuiteHandle, SynopGradCheckInfo, SynopJacobianSpectrumInfo,
    SynopLayerHealthInfo, map_inspect_err, require_cstr, write_export_string,
};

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
