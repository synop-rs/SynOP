use napi::bindgen_prelude::*;
use napi::{Env, JsUnknown};
use napi_derive::napi;
use synop_inspect::{
    AdjointCheckReport,
    DiagnosticsSuite,
    GradCheckConfig,
    GradCheckReport,
    GradCheckSummary,
    JacobianLayerSummary,
    JacobianLensConfig,
    JacobianSpectrumReport,
    LayerIsometryRecord,
    LayerNormInput,
};

use super::checks::{OwnedLayerNormInput, resolve_matrix_shape};
use super::interop::{
    inspect_err,
    js_unknown_to_f32_vec,
    opt_js_unknown_to_f32_vec,
    parse_finite_diff_method,
    parse_step,
};
use super::types::{
    AdjointCheckReportInfo,
    DynamicalIsometryProfileInfo,
    GradCheckConfigInput,
    GradCheckReportInfo,
    JacobianLensConfigInput,
    JacobianSpectrumInfo,
    NormCheckerConfigInput,
    build_grad_check_config,
    build_jacobian_config,
    build_norm_config,
};

// ============================================================================
// 4. Unified DiagnosticsSuite Class
// ============================================================================

struct SuiteInner {
    suite: DiagnosticsSuite,
    jac_config: JacobianLensConfig,
    grad_config: GradCheckConfig,
    current_step: u64,
    next_path_id: u32,
    pending_layers: Vec<OwnedLayerNormInput>,
    pending_jacobians: Vec<JacobianLayerSummary>,
    pending_grad_checks: Vec<GradCheckSummary>,
    pending_grad_clip: Option<f64>,
    dirty: bool,
}

impl SuiteInner {
    fn alloc_path_id(&mut self, explicit: Option<u32>) -> u32 {
        match explicit {
            Some(id) => {
                if id >= self.next_path_id {
                    self.next_path_id = id.saturating_add(1);
                }
                id
            }
            None => {
                let id = self.next_path_id;
                self.next_path_id = self.next_path_id.saturating_add(1);
                id
            }
        }
    }

    fn ensure_snapshot(&mut self) -> Result<()> {
        if !self.dirty && self.suite.latest().is_some() {
            return Ok(());
        }
        let borrowed: Vec<LayerNormInput<'_>> = self
            .pending_layers
            .iter()
            .map(OwnedLayerNormInput::as_borrowed)
            .collect();
        self.suite
            .run_step(
                self.current_step,
                &borrowed,
                self.pending_grad_clip,
                self.pending_jacobians.clone(),
                self.pending_grad_checks.clone(),
                Vec::new(),
            )
            .map_err(inspect_err)?;
        self.dirty = false;
        Ok(())
    }
}

/// Unified stateful diagnostics suite aggregating layer norms, Jacobian spectra, and GradCheck
/// results with RFC 8259 JSON, Markdown, and self-contained interactive SVG HTML exporters.
#[napi]
pub struct NativeDiagnosticsSuite {
    inner: Option<SuiteInner>,
}

impl NativeDiagnosticsSuite {
    fn inner_ref(&self) -> Result<&SuiteInner> {
        self.inner
            .as_ref()
            .ok_or_else(|| Error::from_reason("DiagnosticsSuite has already been disposed"))
    }

    fn inner_mut(&mut self) -> Result<&mut SuiteInner> {
        self.inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("DiagnosticsSuite has already been disposed"))
    }
}

#[napi]
impl NativeDiagnosticsSuite {
    #[napi(constructor)]
    pub fn new(
        model_name: String,
        norm_config: Option<NormCheckerConfigInput>,
        jac_config: Option<JacobianLensConfigInput>,
        grad_config: Option<GradCheckConfigInput>,
    ) -> Result<Self> {
        let norm_cfg = build_norm_config(norm_config)?;
        let jac_cfg = build_jacobian_config(jac_config)?;
        let grad_cfg = build_grad_check_config(grad_config)?;
        let suite = DiagnosticsSuite::new(model_name, norm_cfg).map_err(inspect_err)?;
        Ok(Self {
            inner: Some(SuiteInner {
                suite,
                jac_config: jac_cfg,
                grad_config: grad_cfg,
                current_step: 0,
                next_path_id: 0,
                pending_layers: Vec::new(),
                pending_jacobians: Vec::new(),
                pending_grad_checks: Vec::new(),
                pending_grad_clip: None,
                dirty: true,
            }),
        })
    }

    #[napi(getter)]
    pub fn model_name(&self) -> Result<String> {
        Ok(self.inner_ref()?.suite.model_name().to_owned())
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    /// Deterministically releases all Rust-side diagnostic buffers and history (idempotent).
    #[napi]
    pub fn dispose(&mut self) {
        self.inner = None;
    }

    /// Sets the active step index for the pending snapshot.
    #[napi]
    pub fn set_step(&mut self, step: i64) -> Result<()> {
        let step_u64 = parse_step(step)?;
        let inner = self.inner_mut()?;
        inner.current_step = step_u64;
        inner.dirty = true;
        Ok(())
    }

    /// Sets an optional gradient-clipping threshold for clip-saturation detection.
    #[napi]
    pub fn set_grad_clip_threshold(&mut self, threshold: Option<f64>) -> Result<()> {
        let inner = self.inner_mut()?;
        inner.pending_grad_clip = threshold;
        inner.dirty = true;
        Ok(())
    }

    /// Records a layer's weights (and optional 2D shape, gradients, activations, parameter updates)
    /// into the current diagnostics step.
    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn observe_layer(
        &mut self,
        env: Env,
        layer_name: String,
        weights: JsUnknown,
        path_id: Option<u32>,
        rows: Option<u32>,
        cols: Option<u32>,
        grads: Option<JsUnknown>,
        activations: Option<JsUnknown>,
        updates: Option<JsUnknown>,
    ) -> Result<()> {
        let weights_vec = js_unknown_to_f32_vec(env, weights, "observeLayer weights")?;
        let weight_shape = resolve_matrix_shape(rows, cols)?;
        let grads_vec = opt_js_unknown_to_f32_vec(env, grads, "observeLayer grads")?;
        let acts_vec = opt_js_unknown_to_f32_vec(env, activations, "observeLayer activations")?;
        let updates_vec = opt_js_unknown_to_f32_vec(env, updates, "observeLayer updates")?;

        let inner = self.inner_mut()?;
        let pid = inner.alloc_path_id(path_id);
        inner.pending_layers.push(OwnedLayerNormInput {
            path_id: pid,
            layer_name,
            weights: weights_vec,
            weight_shape,
            grads: grads_vec,
            activations: acts_vec,
            updates: updates_vec,
        });
        inner.dirty = true;
        Ok(())
    }

    /// Records a layer's [`JacobianSpectrumInfo`] into the current diagnostics step.
    #[napi]
    pub fn record_jacobian(
        &mut self,
        layer_name: String,
        spectrum: JacobianSpectrumInfo,
        path_id: Option<u32>,
    ) -> Result<()> {
        let inner = self.inner_mut()?;
        let pid = inner.alloc_path_id(path_id);
        let report: JacobianSpectrumReport = (&spectrum).into();
        let summary =
            JacobianLayerSummary::from_spectrum(pid, layer_name, &report, &inner.jac_config);
        inner.pending_jacobians.push(summary);
        inner.dirty = true;
        Ok(())
    }

    /// Records all layers from a [`DynamicalIsometryProfileInfo`] into the current step.
    #[napi]
    pub fn record_isometry_profile(
        &mut self,
        profile: DynamicalIsometryProfileInfo,
        start_path_id: Option<u32>,
    ) -> Result<()> {
        let inner = self.inner_mut()?;
        let mut next_explicit = start_path_id;
        for rec_info in profile.layers {
            let pid = inner.alloc_path_id(next_explicit);
            if let Some(ref mut cur) = next_explicit {
                *cur = cur.saturating_add(1);
            }
            let rec = LayerIsometryRecord {
                layer_index: rec_info.layer_index as usize,
                layer_name: rec_info.layer_name,
                in_dim: rec_info.in_dim as usize,
                out_dim: rec_info.out_dim as usize,
                sigma_max: rec_info.sigma_max,
                sigma_min: rec_info.sigma_min,
                condition_number: rec_info.condition_number,
                mean_squared_gain_chi1: rec_info.mean_squared_gain_chi1,
                stable_rank: rec_info.stable_rank,
                log_sigma_max: rec_info.log_sigma_max,
                cumulative_log_gain: rec_info.cumulative_log_gain,
            };
            let summary = JacobianLayerSummary::from_isometry_record(pid, &rec, &inner.jac_config);
            inner.pending_jacobians.push(summary);
        }
        inner.dirty = true;
        Ok(())
    }

    /// Records a [`GradCheckReportInfo`] into the current diagnostics step.
    #[napi]
    pub fn record_grad_check(
        &mut self,
        name: String,
        report: GradCheckReportInfo,
        path_id: Option<u32>,
    ) -> Result<()> {
        let method = parse_finite_diff_method(&report.method)?;
        let inner = self.inner_mut()?;
        let pid = inner.alloc_path_id(path_id);
        let rust_rep = GradCheckReport {
            method,
            num_elements: report.num_elements as usize,
            passed: report.passed,
            max_abs_err: report.max_abs_err,
            max_rel_err: report.max_rel_err,
            mean_abs_err: report.mean_abs_err,
            worst_index: report.worst_index as usize,
            analytic_at_worst: report.analytic_at_worst,
            numeric_at_worst: report.numeric_at_worst,
            non_finite_count: report.non_finite_count as usize,
            numeric_grad: report.numeric_grad,
        };
        let summary = GradCheckSummary::from_grad_report(pid, name, &rust_rep, &inner.grad_config);
        inner.pending_grad_checks.push(summary);
        inner.dirty = true;
        Ok(())
    }

    /// Records an [`AdjointCheckReportInfo`] into the current diagnostics step.
    #[napi]
    pub fn record_adjoint_check(
        &mut self,
        name: String,
        report: AdjointCheckReportInfo,
        path_id: Option<u32>,
    ) -> Result<()> {
        let inner = self.inner_mut()?;
        let pid = inner.alloc_path_id(path_id);
        let rust_rep = AdjointCheckReport {
            num_probes: report.num_probes as usize,
            passed: report.passed,
            max_abs_err: report.max_abs_err,
            max_rel_err: report.max_rel_err,
            worst_probe: report.worst_probe as usize,
            jvp_dot_at_worst: report.jvp_dot_at_worst,
            vjp_dot_at_worst: report.vjp_dot_at_worst,
            non_finite_count: report.non_finite_count as usize,
        };
        let summary =
            GradCheckSummary::from_adjoint_report(pid, name, &rust_rep, &inner.grad_config);
        inner.pending_grad_checks.push(summary);
        inner.dirty = true;
        Ok(())
    }

    /// Commits the current pending observations as a snapshot and clears staging buffers for
    /// the next step.
    #[napi]
    pub fn flush_step(&mut self, next_step: Option<i64>) -> Result<()> {
        let next_u64 = match next_step {
            Some(s) => Some(parse_step(s)?),
            None => None,
        };
        let inner = self.inner_mut()?;
        inner.ensure_snapshot()?;
        inner.pending_layers.clear();
        inner.pending_jacobians.clear();
        inner.pending_grad_checks.clear();
        inner.current_step = next_u64.unwrap_or_else(|| inner.current_step.saturating_add(1));
        inner.dirty = false;
        Ok(())
    }

    /// Exports the latest diagnostics snapshot as strictly valid RFC 8259 JSON.
    #[napi]
    pub fn to_json(&mut self) -> Result<String> {
        let inner = self.inner_mut()?;
        inner.ensure_snapshot()?;
        inner.suite.export_latest_json().map_err(inspect_err)
    }

    /// Exports the latest diagnostics snapshot as GitHub-Flavored Markdown.
    #[napi]
    pub fn to_markdown(&mut self) -> Result<String> {
        let inner = self.inner_mut()?;
        inner.ensure_snapshot()?;
        inner.suite.export_latest_markdown().map_err(inspect_err)
    }

    /// Exports the latest diagnostics snapshot as a self-contained interactive SVG HTML5 dashboard.
    #[napi]
    pub fn to_html(&mut self) -> Result<String> {
        let inner = self.inner_mut()?;
        inner.ensure_snapshot()?;
        inner.suite.export_latest_html().map_err(inspect_err)
    }

    /// Returns `true` if any finding in the latest diagnostics snapshot has `CRITICAL` severity.
    #[napi]
    pub fn has_critical(&mut self) -> Result<bool> {
        let inner = self.inner_mut()?;
        inner.ensure_snapshot()?;
        Ok(inner
            .suite
            .latest()
            .is_some_and(|snap| snap.has_critical()))
    }
}
