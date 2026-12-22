use crate::grad_checker::{AdjointCheckReport, GradCheckConfig, GradCheckReport};
use crate::jacobian_lens::{JacobianLensConfig, JacobianSpectrumReport, LayerIsometryRecord};
use crate::norm_checker::{
    LayerNormHealth, LayerNormInput, NormCheckReport, NormChecker, NormCheckerConfig,
    TensorNormMetrics,
};
use crate::session::{InspectError, InspectResult};
use crate::telemetry_reports::{DiagnosticFinding, SeverityLevel};

use super::export_markdown::{fmt_fixed3, fmt_fixed6, fmt_sci};

// ============================================================================
// Lightweight Cross-Module Summary Structs
// ============================================================================

/// Compact per-layer norm health summary derived from [`LayerNormHealth`].
#[derive(Debug, Clone, PartialEq)]
pub struct NormLayerSummary {
    pub path_id: u32,
    pub layer_name: String,
    pub weight_l2: f64,
    pub weight_linf: f64,
    pub weight_spectral_norm: Option<f64>,
    pub weight_stable_rank: Option<f64>,
    pub grad_l2: Option<f64>,
    pub grad_crest_factor: Option<f64>,
    pub update_to_weight_ratio: Option<f64>,
    pub grad_to_weight_ratio: Option<f64>,
    pub grad_norm_z_score: Option<f64>,
    pub fp8_headroom_db: f64,
    pub has_non_finite: bool,
    pub clip_saturated: bool,
}

impl From<&LayerNormHealth> for NormLayerSummary {
    fn from(h: &LayerNormHealth) -> Self {
        let has_non_finite = h.weight_norms.has_non_finite()
            || h.grad_norms.as_ref().is_some_and(TensorNormMetrics::has_non_finite)
            || h.activation_norms
                .as_ref()
                .is_some_and(TensorNormMetrics::has_non_finite)
            || h.update_norms
                .as_ref()
                .is_some_and(TensorNormMetrics::has_non_finite);
        Self {
            path_id: h.path_id,
            layer_name: h.layer_name.clone(),
            weight_l2: h.weight_norms.l2_norm,
            weight_linf: h.weight_norms.linf_norm,
            weight_spectral_norm: h.weight_norms.spectral_norm,
            weight_stable_rank: h.weight_norms.stable_rank,
            grad_l2: h.grad_norms.as_ref().map(|g| g.l2_norm),
            grad_crest_factor: h.grad_norms.as_ref().map(|g| g.crest_factor),
            update_to_weight_ratio: h.update_to_weight_ratio,
            grad_to_weight_ratio: h.grad_to_weight_ratio,
            grad_norm_z_score: h.grad_norm_z_score,
            fp8_headroom_db: h.weight_norms.fp8_e4m3_headroom_db,
            has_non_finite,
            clip_saturated: h.clip_saturated,
        }
    }
}

/// Lightweight per-layer Jacobian singular-value spectrum summary.
#[derive(Debug, Clone, PartialEq)]
pub struct JacobianLayerSummary {
    pub path_id: u32,
    pub layer_name: String,
    pub sigma_max: f64,
    pub sigma_min: f64,
    pub condition_number: f64,
    pub frobenius_norm: f64,
    pub stable_rank: f64,
    pub effective_rank: f64,
    /// Natural log of top singular value `ln(max(sigma_max, 1e-30))`.
    pub log_sigma_max: f64,
    pub is_vanishing: bool,
    pub is_exploding: bool,
}

impl JacobianLayerSummary {
    /// Constructs a [`JacobianLayerSummary`] and computes `log_sigma_max` automatically.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        path_id: u32,
        layer_name: impl Into<String>,
        sigma_max: f64,
        sigma_min: f64,
        condition_number: f64,
        frobenius_norm: f64,
        stable_rank: f64,
        effective_rank: f64,
        is_vanishing: bool,
        is_exploding: bool,
    ) -> Self {
        let log_sigma_max = if sigma_max.is_finite() {
            sigma_max.max(1e-30).ln()
        } else {
            f64::NAN
        };
        Self {
            path_id,
            layer_name: layer_name.into(),
            sigma_max,
            sigma_min,
            condition_number,
            frobenius_norm,
            stable_rank,
            effective_rank,
            log_sigma_max,
            is_vanishing,
            is_exploding,
        }
    }

    /// Adapts a full [`JacobianSpectrumReport`] into a dashboard summary using `cfg` thresholds.
    pub fn from_spectrum(
        path_id: u32,
        layer_name: impl Into<String>,
        report: &JacobianSpectrumReport,
        cfg: &JacobianLensConfig,
    ) -> Self {
        let is_vanishing = !report.sigma_max.is_finite() || report.sigma_max < cfg.vanishing_threshold;
        let is_exploding = !report.sigma_max.is_finite() || report.sigma_max > cfg.exploding_threshold;
        Self::new(
            path_id,
            layer_name,
            report.sigma_max,
            report.sigma_min,
            report.condition_number,
            report.frobenius_norm,
            report.stable_rank,
            report.effective_rank,
            is_vanishing,
            is_exploding,
        )
    }

    /// Adapts a [`LayerIsometryRecord`] into a dashboard summary using `cfg` thresholds.
    pub fn from_isometry_record(
        path_id: u32,
        rec: &LayerIsometryRecord,
        cfg: &JacobianLensConfig,
    ) -> Self {
        let frob = (rec.mean_squared_gain_chi1 * (rec.in_dim as f64)).max(0.0).sqrt();
        let is_vanishing = !rec.sigma_max.is_finite() || rec.sigma_max < cfg.vanishing_threshold;
        let is_exploding = !rec.sigma_max.is_finite() || rec.sigma_max > cfg.exploding_threshold;
        Self::new(
            path_id,
            rec.layer_name.clone(),
            rec.sigma_max,
            rec.sigma_min,
            rec.condition_number,
            frob,
            rec.stable_rank,
            rec.stable_rank,
            is_vanishing,
            is_exploding,
        )
    }
}

/// Lightweight analytical-vs-numerical gradient check summary.
#[derive(Debug, Clone, PartialEq)]
pub struct GradCheckSummary {
    pub path_id: u32,
    pub name: String,
    pub passed: bool,
    pub max_abs_error: f64,
    pub max_rel_error: f64,
    pub cosine_similarity: f64,
    pub num_checked: usize,
    pub num_failed: usize,
    pub rtol: f64,
    pub atol: f64,
}

impl GradCheckSummary {
    /// Adapts a [`GradCheckReport`] into a dashboard summary.
    pub fn from_grad_report(
        path_id: u32,
        name: impl Into<String>,
        report: &GradCheckReport,
        cfg: &GradCheckConfig,
    ) -> Self {
        Self {
            path_id,
            name: name.into(),
            passed: report.passed,
            max_abs_error: report.max_abs_err,
            max_rel_error: report.max_rel_err,
            cosine_similarity: if report.passed { 1.0 } else { 0.0 },
            num_checked: report.num_elements,
            num_failed: if report.passed {
                0
            } else {
                report.non_finite_count.max(1)
            },
            rtol: cfg.rtol,
            atol: cfg.atol,
        }
    }

    /// Adapts a matrix-free [`AdjointCheckReport`] into a dashboard summary.
    pub fn from_adjoint_report(
        path_id: u32,
        name: impl Into<String>,
        report: &AdjointCheckReport,
        cfg: &GradCheckConfig,
    ) -> Self {
        Self {
            path_id,
            name: name.into(),
            passed: report.passed,
            max_abs_error: report.max_abs_err,
            max_rel_error: report.max_rel_err,
            cosine_similarity: if report.passed { 1.0 } else { 0.0 },
            num_checked: report.num_probes,
            num_failed: if report.passed {
                0
            } else {
                report.non_finite_count.max(1)
            },
            rtol: cfg.rtol,
            atol: cfg.atol,
        }
    }
}

// ============================================================================
// Unified Snapshot & Exporters
// ============================================================================

/// Complete point-in-time diagnostics snapshot aggregating norm health, Jacobian spectrum,
/// gradient verification, and structured anomaly findings.
#[derive(Debug, Clone)]
pub struct DiagnosticsSnapshot {
    pub step: u64,
    pub model_name: String,
    pub norm_report: Option<NormCheckReport>,
    pub jacobian_layers: Vec<JacobianLayerSummary>,
    pub grad_checks: Vec<GradCheckSummary>,
    pub findings: Vec<DiagnosticFinding>,
}

impl DiagnosticsSnapshot {
    /// Creates an empty snapshot for `model_name` at `step`.
    pub fn new(step: u64, model_name: impl Into<String>) -> Self {
        Self {
            step,
            model_name: model_name.into(),
            norm_report: None,
            jacobian_layers: Vec::new(),
            grad_checks: Vec::new(),
            findings: Vec::new(),
        }
    }

    pub fn with_norm_report(mut self, report: NormCheckReport) -> Self {
        self.norm_report = Some(report);
        self
    }

    pub fn with_jacobian_layers(mut self, layers: Vec<JacobianLayerSummary>) -> Self {
        self.jacobian_layers = layers;
        self
    }

    pub fn with_grad_checks(mut self, checks: Vec<GradCheckSummary>) -> Self {
        self.grad_checks = checks;
        self
    }

    pub fn with_findings(mut self, findings: Vec<DiagnosticFinding>) -> Self {
        self.findings = findings;
        self
    }

    /// Returns lightweight [`NormLayerSummary`] entries from `norm_report`, if present.
    pub fn norm_summaries(&self) -> Vec<NormLayerSummary> {
        match &self.norm_report {
            Some(rep) => rep.layers.iter().map(NormLayerSummary::from).collect(),
            None => Vec::new(),
        }
    }

    /// Returns all findings from `norm_report.inspect_report` plus top-level `self.findings`.
    pub fn all_findings(&self) -> Vec<&DiagnosticFinding> {
        let norm_len = self
            .norm_report
            .as_ref()
            .map_or(0, |r| r.inspect_report.findings.len());
        let mut out = Vec::with_capacity(norm_len + self.findings.len());
        if let Some(ref rep) = self.norm_report {
            for f in &rep.inspect_report.findings {
                out.push(f);
            }
        }
        for f in &self.findings {
            out.push(f);
        }
        out
    }

    /// Counts findings matching `sev` across both `norm_report` and top-level `findings`.
    pub fn count_by_severity(&self, sev: SeverityLevel) -> usize {
        self.all_findings()
            .into_iter()
            .filter(|f| f.severity == sev)
            .count()
    }

    /// Returns `true` if any finding has [`SeverityLevel::Critical`].
    pub fn has_critical(&self) -> bool {
        self.all_findings()
            .into_iter()
            .any(|f| f.severity == SeverityLevel::Critical)
    }
}

// ============================================================================
// DiagnosticsSuite Orchestrator
// ============================================================================

/// Stateful diagnostics orchestrator combining [`NormChecker`], Jacobian spectrum summaries,
/// GradCheck results, and bounded snapshot history with JSON / Markdown / HTML export.
#[derive(Debug, Clone)]
pub struct DiagnosticsSuite {
    model_name: String,
    norm_checker: NormChecker,
    history: Vec<DiagnosticsSnapshot>,
    max_history: usize,
}

impl DiagnosticsSuite {
    pub const DEFAULT_MAX_HISTORY: usize = 256;

    /// Creates a new suite with a validated [`NormCheckerConfig`].
    pub fn new(
        model_name: impl Into<String>,
        norm_config: NormCheckerConfig,
    ) -> InspectResult<Self> {
        let norm_checker = NormChecker::new(norm_config)?;
        Ok(Self {
            model_name: model_name.into(),
            norm_checker,
            history: Vec::new(),
            max_history: Self::DEFAULT_MAX_HISTORY,
        })
    }

    /// Creates a new suite with default [`NormCheckerConfig`].
    pub fn with_defaults(model_name: impl Into<String>) -> Self {
        Self {
            model_name: model_name.into(),
            norm_checker: NormChecker::default(),
            history: Vec::new(),
            max_history: Self::DEFAULT_MAX_HISTORY,
        }
    }

    /// Sets the maximum number of retained historical snapshots (clamped to `>= 1`).
    pub fn with_max_history(mut self, max_history: usize) -> Self {
        self.max_history = max_history.max(1);
        if self.history.len() > self.max_history {
            let excess = self.history.len() - self.max_history;
            self.history.drain(0..excess);
        }
        self
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    pub const fn norm_checker(&self) -> &NormChecker {
        &self.norm_checker
    }

    pub fn norm_checker_mut(&mut self) -> &mut NormChecker {
        &mut self.norm_checker
    }

    pub fn history(&self) -> &[DiagnosticsSnapshot] {
        &self.history
    }

    pub fn latest(&self) -> Option<&DiagnosticsSnapshot> {
        self.history.last()
    }

    /// Runs a full diagnostics pass for `step`, synthesizing automatic findings from
    /// failing gradchecks and vanishing/exploding Jacobian layers alongside [`NormChecker`].
    pub fn run_step(
        &mut self,
        step: u64,
        layers: &[LayerNormInput<'_>],
        grad_clip_threshold: Option<f64>,
        jacobian_layers: Vec<JacobianLayerSummary>,
        grad_checks: Vec<GradCheckSummary>,
        mut extra_findings: Vec<DiagnosticFinding>,
    ) -> InspectResult<DiagnosticsSnapshot> {
        let norm_report = if layers.is_empty() {
            None
        } else {
            Some(self.norm_checker.observe_step(step, layers, grad_clip_threshold)?)
        };

        for j in &jacobian_layers {
            if j.is_exploding {
                extra_findings.push(DiagnosticFinding {
                    severity: SeverityLevel::Warn,
                    category: "jacobian_exploding",
                    path_id: j.path_id,
                    message: format!(
                        "layer '{}' Jacobian sigma_max={} (log={}) indicates exploding gain",
                        j.layer_name,
                        fmt_sci(j.sigma_max),
                        fmt_fixed3(j.log_sigma_max)
                    ),
                });
            } else if j.is_vanishing {
                extra_findings.push(DiagnosticFinding {
                    severity: SeverityLevel::Warn,
                    category: "jacobian_vanishing",
                    path_id: j.path_id,
                    message: format!(
                        "layer '{}' Jacobian sigma_max={} (log={}) indicates vanishing gain",
                        j.layer_name,
                        fmt_sci(j.sigma_max),
                        fmt_fixed3(j.log_sigma_max)
                    ),
                });
            }
        }

        for g in &grad_checks {
            if !g.passed {
                extra_findings.push(DiagnosticFinding {
                    severity: SeverityLevel::Critical,
                    category: "gradcheck_failed",
                    path_id: g.path_id,
                    message: format!(
                        "gradcheck '{}' failed ({}/{} elements, max_rel_err={}, cosine={})",
                        g.name,
                        g.num_failed,
                        g.num_checked,
                        fmt_sci(g.max_rel_error),
                        fmt_fixed6(g.cosine_similarity)
                    ),
                });
            }
        }

        let snapshot = DiagnosticsSnapshot {
            step,
            model_name: self.model_name.clone(),
            norm_report,
            jacobian_layers,
            grad_checks,
            findings: extra_findings,
        };

        if crate::telemetry_reports::env_warn_non_finite_enabled() {
            use std::io::Write;
            let mut err = std::io::stderr().lock();
            for f in snapshot.all_findings() {
                if f.severity >= SeverityLevel::Warn {
                    let tag = match f.severity {
                        SeverityLevel::Info => "INFO",
                        SeverityLevel::Warn => "WARN",
                        SeverityLevel::Critical => "CRITICAL",
                    };
                    let _ = writeln!(
                        err,
                        "[SYNOP {tag}] model={} step={} cat={} path={}: {}",
                        snapshot.model_name, snapshot.step, f.category, f.path_id, f.message
                    );
                }
            }
            let _ = err.flush();
        }

        if self.history.len() >= self.max_history {
            self.history.remove(0);
        }
        self.history.push(snapshot.clone());
        Ok(snapshot)
    }

    /// Exports the latest recorded snapshot as RFC 8259 JSON.
    pub fn export_latest_json(&self) -> InspectResult<String> {
        self.latest()
            .map(DiagnosticsSnapshot::to_json)
            .ok_or(InspectError::EmptyObservation("no diagnostics snapshot recorded"))
    }

    /// Exports the latest recorded snapshot as Markdown.
    pub fn export_latest_markdown(&self) -> InspectResult<String> {
        self.latest()
            .map(DiagnosticsSnapshot::to_markdown)
            .ok_or(InspectError::EmptyObservation("no diagnostics snapshot recorded"))
    }

    /// Exports the latest recorded snapshot as a self-contained HTML dashboard.
    pub fn export_latest_html(&self) -> InspectResult<String> {
        self.latest()
            .map(DiagnosticsSnapshot::to_html)
            .ok_or(InspectError::EmptyObservation("no diagnostics snapshot recorded"))
    }
}
