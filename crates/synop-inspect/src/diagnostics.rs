//! Unified Training & Numerical Diagnostics Suite (`DiagnosticsSuite`, `DiagnosticsSnapshot`)
//! and Zero-Dependency RFC 8259 JSON / GitHub-Flavored Markdown / Self-Contained Interactive
//! HTML Dashboard Exporters.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero external crates, zero `.unwrap()`/`.expect()` in
//! production paths, and `f64::total_cmp` for all float ordering.

use core::fmt::Write as _;

use crate::grad_checker::{AdjointCheckReport, GradCheckConfig, GradCheckReport};
use crate::jacobian_lens::{JacobianLensConfig, JacobianSpectrumReport, LayerIsometryRecord};
use crate::norm_checker::{
    LayerFlowRatio, LayerNormHealth, LayerNormInput, NormCheckReport, NormChecker,
    NormCheckerConfig, TensorNormMetrics,
};
use crate::session::{InspectError, InspectResult};
use crate::telemetry_reports::{DiagnosticFinding, SeverityLevel};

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

    // ------------------------------------------------------------------------
    // 1. Zero-Dependency RFC 8259 JSON Exporter
    // ------------------------------------------------------------------------

    /// Serializes this snapshot to strictly valid RFC 8259 JSON.
    ///
    /// Non-finite floats (`NaN`, `+/-Infinity`) are encoded as `null` to guarantee strict
    /// RFC 8259 compliance; non-finite element counts remain preserved in `TensorNormMetrics`.
    pub fn to_json(&self) -> String {
        let all_findings = self.all_findings();
        let critical_count = all_findings
            .iter()
            .filter(|f| f.severity == SeverityLevel::Critical)
            .count();
        let warn_count = all_findings
            .iter()
            .filter(|f| f.severity == SeverityLevel::Warn)
            .count();
        let info_count = all_findings
            .iter()
            .filter(|f| f.severity == SeverityLevel::Info)
            .count();
        let norm_layer_count = self.norm_report.as_ref().map_or(0, |r| r.layers.len());
        let grad_passed_count = self.grad_checks.iter().filter(|g| g.passed).count();

        let mut out = String::with_capacity(4096);
        out.push('{');
        let _ = write!(out, "\"step\":{},\"model_name\":", self.step);
        push_json_string(&mut out, &self.model_name);

        // Summary block
        let _ = write!(
            out,
            ",\"summary\":{{\"critical_count\":{},\"warn_count\":{},\"info_count\":{},\"has_critical\":{},\"norm_layer_count\":{},\"jacobian_layer_count\":{},\"grad_check_count\":{},\"grad_check_passed_count\":{}}}",
            critical_count,
            warn_count,
            info_count,
            critical_count > 0,
            norm_layer_count,
            self.jacobian_layers.len(),
            self.grad_checks.len(),
            grad_passed_count,
        );

        // Norm report
        out.push_str(",\"norm_report\":");
        match &self.norm_report {
            None => out.push_str("null"),
            Some(rep) => write_norm_report_json(&mut out, rep),
        }

        // Jacobian layers
        out.push_str(",\"jacobian_layers\":[");
        for (i, j) in self.jacobian_layers.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_jacobian_json(&mut out, j);
        }
        out.push(']');

        // Grad checks
        out.push_str(",\"grad_checks\":[");
        for (i, g) in self.grad_checks.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_grad_check_json(&mut out, g);
        }
        out.push(']');

        // All findings
        out.push_str(",\"findings\":[");
        for (i, f) in all_findings.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_finding_json(&mut out, f);
        }
        out.push_str("]}");
        out
    }

    // ------------------------------------------------------------------------
    // 2. Zero-Dependency Markdown Exporter
    // ------------------------------------------------------------------------

    /// Renders a clean GitHub-Flavored Markdown report with severity summary, layer norms,
    /// update/weight ratios, gradient flow ratios, Jacobian spectrum, and gradcheck tables.
    pub fn to_markdown(&self) -> String {
        let all_findings = self.all_findings();
        let critical_count = all_findings
            .iter()
            .filter(|f| f.severity == SeverityLevel::Critical)
            .count();
        let warn_count = all_findings
            .iter()
            .filter(|f| f.severity == SeverityLevel::Warn)
            .count();
        let info_count = all_findings
            .iter()
            .filter(|f| f.severity == SeverityLevel::Info)
            .count();
        let status = overall_status_label(critical_count, warn_count);

        let mut md = String::with_capacity(4096);
        let _ = writeln!(
            md,
            "# SynOP Diagnostics Report — {} (Step {})",
            escape_md_inline(&self.model_name),
            self.step
        );
        md.push('\n');

        // Summary table
        md.push_str("## Summary\n\n");
        md.push_str("| Metric | Value |\n| --- | --- |\n");
        let _ = writeln!(md, "| Overall Status | **{status}** |");
        let _ = writeln!(
            md,
            "| Findings (Critical / Warn / Info) | {} / {} / {} |",
            critical_count, warn_count, info_count
        );
        if let Some(ref rep) = self.norm_report {
            let _ = writeln!(md, "| Global Param L2 | {} |", fmt_sci(rep.global_param_l2));
            let _ = writeln!(md, "| Global Grad L2 | {} |", fmt_sci(rep.global_grad_l2));
            let _ = writeln!(
                md,
                "| Clip Saturation Rate | {:.1}% |",
                rep.clip_saturation_rate * 100.0
            );
        }
        if !self.grad_checks.is_empty() {
            let passed = self.grad_checks.iter().filter(|g| g.passed).count();
            let _ = writeln!(
                md,
                "| GradCheck Pass Rate | {} / {} |",
                passed,
                self.grad_checks.len()
            );
        }
        md.push('\n');

        // Findings
        md.push_str("## Findings\n\n");
        if all_findings.is_empty() {
            md.push_str("_No diagnostic anomalies detected._\n\n");
        } else {
            md.push_str("| Severity | Category | Path ID | Message |\n| --- | --- | --- | --- |\n");
            for f in &all_findings {
                let _ = writeln!(
                    md,
                    "| {} | `{}` | {} | {} |",
                    severity_label(f.severity),
                    escape_md_cell(f.category),
                    f.path_id,
                    escape_md_cell(&f.message)
                );
            }
            md.push('\n');
        }

        // Layer norms
        if let Some(ref rep) = self.norm_report {
            if !rep.layers.is_empty() {
                md.push_str("## Layer Norms & Update Ratios\n\n");
                md.push_str(
                    "| Layer | Param L2 | Grad L2 | Update/Weight | Grad/Weight | Crest (W/G) | Z-Score | Spectral | Stable Rank | FP8 Headroom (dB) | Flags |\n",
                );
                md.push_str(
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n",
                );
                for l in &rep.layers {
                    let grad_l2 = l
                        .grad_norms
                        .as_ref()
                        .map_or_else(|| "-".to_string(), |g| fmt_sci(g.l2_norm));
                    let uw = l
                        .update_to_weight_ratio
                        .map_or_else(|| "-".to_string(), fmt_sci);
                    let gw = l
                        .grad_to_weight_ratio
                        .map_or_else(|| "-".to_string(), fmt_sci);
                    let crest = match &l.grad_norms {
                        Some(g) => format!("{:.2} / {:.2}", l.weight_norms.crest_factor, g.crest_factor),
                        None => format!("{:.2} / -", l.weight_norms.crest_factor),
                    };
                    let z = l
                        .grad_norm_z_score
                        .map_or_else(|| "-".to_string(), |v| format!("{v:+.2}"));
                    let spec = l
                        .weight_norms
                        .spectral_norm
                        .map_or_else(|| "-".to_string(), fmt_sci);
                    let srank = l
                        .weight_norms
                        .stable_rank
                        .map_or_else(|| "-".to_string(), |v| format!("{v:.2}"));
                    let fp8 = fmt_fixed2(l.weight_norms.fp8_e4m3_headroom_db);
                    let mut flags = Vec::new();
                    if l.weight_norms.has_non_finite()
                        || l.grad_norms
                            .as_ref()
                            .is_some_and(TensorNormMetrics::has_non_finite)
                    {
                        flags.push("NON-FINITE");
                    }
                    if l.clip_saturated {
                        flags.push("CLIPPED");
                    }
                    let flag_str = if flags.is_empty() {
                        "OK".to_string()
                    } else {
                        flags.join(", ")
                    };
                    let _ = writeln!(
                        md,
                        "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                        escape_md_cell(&l.layer_name),
                        fmt_sci(l.weight_norms.l2_norm),
                        grad_l2,
                        uw,
                        gw,
                        crest,
                        z,
                        spec,
                        srank,
                        fp8,
                        flag_str
                    );
                }
                md.push('\n');
            }

            if !rep.flow_ratios.is_empty() {
                md.push_str("## Adjacent Layer Gradient Flow\n\n");
                md.push_str("| From Layer | To Layer | Grad Norm Ratio |\n| --- | --- | ---: |\n");
                for fr in &rep.flow_ratios {
                    let _ = writeln!(
                        md,
                        "| {} | {} | {} |",
                        escape_md_cell(&fr.from_layer),
                        escape_md_cell(&fr.to_layer),
                        fmt_sci(fr.grad_norm_ratio)
                    );
                }
                md.push('\n');
            }
        }

        // Jacobian summary
        if !self.jacobian_layers.is_empty() {
            md.push_str("## Jacobian Spectrum\n\n");
            md.push_str(
                "| Layer | sigma_max | sigma_min | log(sigma_max) | Cond | Stable Rank | Eff Rank | Status |\n",
            );
            md.push_str("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n");
            for j in &self.jacobian_layers {
                let status = jacobian_status_label(j);
                let _ = writeln!(
                    md,
                    "| {} | {} | {} | {} | {} | {} | {} | {} |",
                    escape_md_cell(&j.layer_name),
                    fmt_sci(j.sigma_max),
                    fmt_sci(j.sigma_min),
                    fmt_fixed3(j.log_sigma_max),
                    fmt_sci(j.condition_number),
                    fmt_fixed2(j.stable_rank),
                    fmt_fixed2(j.effective_rank),
                    status
                );
            }
            md.push('\n');
        }

        // GradCheck summary
        if !self.grad_checks.is_empty() {
            md.push_str("## Gradient Verification (GradCheck)\n\n");
            md.push_str(
                "| Name | Status | Max Abs Err | Max Rel Err | Cosine Sim | Checked | Failed |\n",
            );
            md.push_str("| --- | --- | ---: | ---: | ---: | ---: | ---: |\n");
            for g in &self.grad_checks {
                let _ = writeln!(
                    md,
                    "| {} | {} | {} | {} | {} | {} | {} |",
                    escape_md_cell(&g.name),
                    if g.passed { "PASS" } else { "FAIL" },
                    fmt_sci(g.max_abs_error),
                    fmt_sci(g.max_rel_error),
                    fmt_fixed6(g.cosine_similarity),
                    g.num_checked,
                    g.num_failed
                );
            }
            md.push('\n');
        }

        md
    }

    // ------------------------------------------------------------------------
    // 3. Self-Contained Interactive HTML Dashboard Exporter (Zero External Deps)
    // ------------------------------------------------------------------------

    /// Renders a self-contained single-file HTML5 dashboard with dark observability styling,
    /// summary KPI cards, inline SVG bar charts (Jacobian `log(sigma_max)`, Update-to-Weight
    /// Ratio, GradCheck max relative error), and a client-side filterable findings table.
    ///
    /// Contains ZERO external CSS, JS, font, or CDN references.
    pub fn to_html(&self) -> String {
        let all_findings = self.all_findings();
        let critical_count = all_findings
            .iter()
            .filter(|f| f.severity == SeverityLevel::Critical)
            .count();
        let warn_count = all_findings
            .iter()
            .filter(|f| f.severity == SeverityLevel::Warn)
            .count();
        let info_count = all_findings
            .iter()
            .filter(|f| f.severity == SeverityLevel::Info)
            .count();
        let status = overall_status_label(critical_count, warn_count);
        let status_class = if critical_count > 0 {
            "badge-critical"
        } else if warn_count > 0 {
            "badge-warn"
        } else {
            "badge-ok"
        };

        let global_param_l2 = self
            .norm_report
            .as_ref()
            .map_or_else(|| "—".to_string(), |r| fmt_sci(r.global_param_l2));
        let global_grad_l2 = self
            .norm_report
            .as_ref()
            .map_or_else(|| "—".to_string(), |r| fmt_sci(r.global_grad_l2));
        let clip_rate = self.norm_report.as_ref().map_or_else(
            || "—".to_string(),
            |r| format!("{:.1}%", r.clip_saturation_rate * 100.0),
        );

        let gradcheck_kpi = if self.grad_checks.is_empty() {
            "—".to_string()
        } else {
            let passed = self.grad_checks.iter().filter(|g| g.passed).count();
            format!("{passed} / {}", self.grad_checks.len())
        };

        let max_jac_sigma = self
            .jacobian_layers
            .iter()
            .map(|j| j.sigma_max)
            .filter(|v| v.is_finite())
            .max_by(f64::total_cmp)
            .map_or_else(|| "—".to_string(), fmt_sci);

        let jac_svg = render_jacobian_log_sigma_svg(&self.jacobian_layers);
        let uw_svg = render_update_weight_svg(self.norm_report.as_ref());
        let gc_svg = render_gradcheck_error_svg(&self.grad_checks);

        let mut html = String::with_capacity(16384);
        html.push_str("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n");
        html.push_str("<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n");
        let _ = writeln!(
            html,
            "<title>SynOP Diagnostics — {} (Step {})</title>",
            escape_html(&self.model_name),
            self.step
        );
        html.push_str("<style>\n");
        html.push_str(DASHBOARD_CSS);
        html.push_str("\n</style>\n</head>\n<body>\n<div class=\"container\">\n");

        // Header
        html.push_str("<header class=\"header\">\n<div>\n<h1>SynOP Diagnostics Dashboard</h1>\n");
        let _ = writeln!(
            html,
            "<p class=\"subtitle\">Model: <strong>{}</strong> &middot; Step <strong>{}</strong></p>",
            escape_html(&self.model_name),
            self.step
        );
        html.push_str("</div>\n");
        let _ = writeln!(
            html,
            "<span class=\"badge {status_class}\">{status}</span>\n</header>\n"
        );

        // KPI Cards
        html.push_str("<section class=\"kpi-grid\">\n");
        push_kpi_card(
            &mut html,
            "Critical Findings",
            &critical_count.to_string(),
            if critical_count > 0 { "kpi-critical" } else { "kpi-ok" },
        );
        push_kpi_card(
            &mut html,
            "Warnings",
            &warn_count.to_string(),
            if warn_count > 0 { "kpi-warn" } else { "kpi-ok" },
        );
        push_kpi_card(&mut html, "Global Param L2", &global_param_l2, "kpi-neutral");
        push_kpi_card(&mut html, "Global Grad L2", &global_grad_l2, "kpi-neutral");
        push_kpi_card(&mut html, "Clip Saturation", &clip_rate, "kpi-neutral");
        push_kpi_card(&mut html, "Max Jacobian sigma", &max_jac_sigma, "kpi-neutral");
        push_kpi_card(&mut html, "GradCheck Passed", &gradcheck_kpi, "kpi-neutral");
        push_kpi_card(&mut html, "Info Findings", &info_count.to_string(), "kpi-neutral");
        html.push_str("</section>\n");

        // Charts Grid
        html.push_str("<section class=\"charts-grid\">\n");
        html.push_str("<div class=\"card\"><h2>Jacobian Layer Gain — log(sigma_max)</h2>\n");
        html.push_str(&jac_svg);
        html.push_str("</div>\n");

        html.push_str("<div class=\"card\"><h2>Update-to-Weight Ratio — log10(||dW|| / ||W||)</h2>\n");
        html.push_str(&uw_svg);
        html.push_str("</div>\n");

        html.push_str("<div class=\"card\"><h2>GradCheck Max Relative Error — log10(max_rel_err)</h2>\n");
        html.push_str(&gc_svg);
        html.push_str("</div>\n");
        html.push_str("</section>\n");

        // Filterable Findings Table
        html.push_str("<section class=\"card\">\n<div class=\"card-head\">\n<h2>Diagnostic Findings</h2>\n");
        html.push_str("<div class=\"controls\">\n");
        let _ = writeln!(
            html,
            "<button class=\"pill active\" data-sev=\"ALL\" onclick=\"filterFindings('ALL', this)\">All ({})</button>",
            all_findings.len()
        );
        let _ = writeln!(
            html,
            "<button class=\"pill\" data-sev=\"CRITICAL\" onclick=\"filterFindings('CRITICAL', this)\">Critical ({critical_count})</button>"
        );
        let _ = writeln!(
            html,
            "<button class=\"pill\" data-sev=\"WARN\" onclick=\"filterFindings('WARN', this)\">Warn ({warn_count})</button>"
        );
        let _ = writeln!(
            html,
            "<button class=\"pill\" data-sev=\"INFO\" onclick=\"filterFindings('INFO', this)\">Info ({info_count})</button>"
        );
        html.push_str("<input id=\"finding-search\" type=\"search\" placeholder=\"Search findings...\" oninput=\"applyFilters()\">\n");
        html.push_str("</div>\n</div>\n");

        if all_findings.is_empty() {
            html.push_str("<p class=\"empty\">No diagnostic anomalies detected.</p>\n");
        } else {
            html.push_str("<div class=\"table-wrap\"><table id=\"findings-table\">\n<thead><tr><th>Severity</th><th>Category</th><th>Path ID</th><th>Message</th></tr></thead>\n<tbody>\n");
            for f in &all_findings {
                let sev = severity_label(f.severity);
                let sev_cls = match f.severity {
                    SeverityLevel::Critical => "sev-critical",
                    SeverityLevel::Warn => "sev-warn",
                    SeverityLevel::Info => "sev-info",
                };
                let _ = writeln!(
                    html,
                    "<tr data-sev=\"{sev}\"><td><span class=\"tag {sev_cls}\">{sev}</span></td><td><code>{}</code></td><td class=\"num\">{}</td><td>{}</td></tr>",
                    escape_html(f.category),
                    f.path_id,
                    escape_html(&f.message)
                );
            }
            html.push_str("</tbody></table></div>\n");
        }
        html.push_str("</section>\n");

        // Layer Norms Table
        if let Some(ref rep) = self.norm_report {
            if !rep.layers.is_empty() {
                html.push_str("<section class=\"card\"><h2>Layer Norms &amp; Dynamics</h2>\n<div class=\"table-wrap\"><table>\n");
                html.push_str("<thead><tr><th>Layer</th><th>Param L2</th><th>Grad L2</th><th>Update/Weight</th><th>Grad/Weight</th><th>Crest (W)</th><th>Z-Score</th><th>Spectral</th><th>Stable Rank</th><th>FP8 (dB)</th></tr></thead>\n<tbody>\n");
                for l in &rep.layers {
                    let grad_l2 = l
                        .grad_norms
                        .as_ref()
                        .map_or_else(|| "—".to_string(), |g| fmt_sci(g.l2_norm));
                    let uw = l
                        .update_to_weight_ratio
                        .map_or_else(|| "—".to_string(), fmt_sci);
                    let gw = l
                        .grad_to_weight_ratio
                        .map_or_else(|| "—".to_string(), fmt_sci);
                    let z = l
                        .grad_norm_z_score
                        .map_or_else(|| "—".to_string(), |v| format!("{v:+.2}"));
                    let spec = l
                        .weight_norms
                        .spectral_norm
                        .map_or_else(|| "—".to_string(), fmt_sci);
                    let srank = l
                        .weight_norms
                        .stable_rank
                        .map_or_else(|| "—".to_string(), |v| format!("{v:.2}"));
                    let _ = writeln!(
                        html,
                        "<tr><td>{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td class=\"num\">{:.2}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td></tr>",
                        escape_html(&l.layer_name),
                        fmt_sci(l.weight_norms.l2_norm),
                        grad_l2,
                        uw,
                        gw,
                        l.weight_norms.crest_factor,
                        z,
                        spec,
                        srank,
                        fmt_fixed2(l.weight_norms.fp8_e4m3_headroom_db)
                    );
                }
                html.push_str("</tbody></table></div></section>\n");
            }
        }

        // Jacobian Spectrum Table
        if !self.jacobian_layers.is_empty() {
            html.push_str("<section class=\"card\"><h2>Jacobian Spectrum</h2>\n<div class=\"table-wrap\"><table>\n");
            html.push_str("<thead><tr><th>Layer</th><th>sigma_max</th><th>sigma_min</th><th>log(sigma_max)</th><th>Cond</th><th>Stable Rank</th><th>Eff Rank</th><th>Status</th></tr></thead>\n<tbody>\n");
            for j in &self.jacobian_layers {
                let st = jacobian_status_label(j);
                let cls = if j.is_exploding || j.is_vanishing {
                    "sev-warn"
                } else {
                    "sev-ok"
                };
                let _ = writeln!(
                    html,
                    "<tr><td>{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td><span class=\"tag {cls}\">{st}</span></td></tr>",
                    escape_html(&j.layer_name),
                    fmt_sci(j.sigma_max),
                    fmt_sci(j.sigma_min),
                    fmt_fixed3(j.log_sigma_max),
                    fmt_sci(j.condition_number),
                    fmt_fixed2(j.stable_rank),
                    fmt_fixed2(j.effective_rank),
                );
            }
            html.push_str("</tbody></table></div></section>\n");
        }

        // GradCheck Table
        if !self.grad_checks.is_empty() {
            html.push_str("<section class=\"card\"><h2>Gradient Verification</h2>\n<div class=\"table-wrap\"><table>\n");
            html.push_str("<thead><tr><th>Name</th><th>Status</th><th>Max Abs Err</th><th>Max Rel Err</th><th>Cosine Sim</th><th>Checked</th><th>Failed</th></tr></thead>\n<tbody>\n");
            for g in &self.grad_checks {
                let (st, cls) = if g.passed {
                    ("PASS", "sev-ok")
                } else {
                    ("FAIL", "sev-critical")
                };
                let _ = writeln!(
                    html,
                    "<tr><td>{}</td><td><span class=\"tag {cls}\">{st}</span></td><td class=\"num\">{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td></tr>",
                    escape_html(&g.name),
                    fmt_sci(g.max_abs_error),
                    fmt_sci(g.max_rel_error),
                    fmt_fixed6(g.cosine_similarity),
                    g.num_checked,
                    g.num_failed
                );
            }
            html.push_str("</tbody></table></div></section>\n");
        }

        html.push_str("</div>\n<script>\n");
        html.push_str(DASHBOARD_JS);
        html.push_str("\n</script>\n</body>\n</html>\n");
        html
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

// ============================================================================
// JSON Formatting Helpers (RFC 8259)
// ============================================================================

fn push_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_json_f64(out: &mut String, v: f64) {
    if !v.is_finite() {
        out.push_str("null");
        return;
    }
    let clean = if v == 0.0 { 0.0 } else { v };
    let abs = clean.abs();
    if abs == 0.0 || (1e-6..1e15).contains(&abs) {
        let _ = write!(out, "{clean}");
    } else {
        let _ = write!(out, "{clean:e}");
    }
}

fn push_json_opt_f64(out: &mut String, v: Option<f64>) {
    match v {
        Some(x) => push_json_f64(out, x),
        None => out.push_str("null"),
    }
}

fn write_tensor_norms_json(out: &mut String, m: &TensorNormMetrics) {
    let _ = write!(out, "{{\"numel\":{},\"l1_norm\":", m.numel);
    push_json_f64(out, m.l1_norm);
    out.push_str(",\"l2_norm\":");
    push_json_f64(out, m.l2_norm);
    out.push_str(",\"linf_norm\":");
    push_json_f64(out, m.linf_norm);
    out.push_str(",\"rms_norm\":");
    push_json_f64(out, m.rms_norm);
    out.push_str(",\"crest_factor\":");
    push_json_f64(out, m.crest_factor);
    out.push_str(",\"zero_fraction\":");
    push_json_f64(out, m.zero_fraction);
    out.push_str(",\"subnormal_fraction\":");
    push_json_f64(out, m.subnormal_fraction);
    let _ = write!(
        out,
        ",\"nan_count\":{},\"pos_inf_count\":{},\"neg_inf_count\":{},\"fp8_e4m3_headroom_db\":",
        m.nan_count, m.pos_inf_count, m.neg_inf_count
    );
    push_json_f64(out, m.fp8_e4m3_headroom_db);
    out.push_str(",\"bf16_min_normal_margin\":");
    push_json_f64(out, m.bf16_min_normal_margin);
    out.push_str(",\"spectral_norm\":");
    push_json_opt_f64(out, m.spectral_norm);
    out.push_str(",\"stable_rank\":");
    push_json_opt_f64(out, m.stable_rank);
    out.push('}');
}

fn write_opt_tensor_norms_json(out: &mut String, m: Option<&TensorNormMetrics>) {
    match m {
        Some(v) => write_tensor_norms_json(out, v),
        None => out.push_str("null"),
    }
}

fn write_layer_health_json(out: &mut String, l: &LayerNormHealth) {
    let _ = write!(out, "{{\"path_id\":{},\"layer_name\":", l.path_id);
    push_json_string(out, &l.layer_name);
    out.push_str(",\"weight_norms\":");
    write_tensor_norms_json(out, &l.weight_norms);
    out.push_str(",\"grad_norms\":");
    write_opt_tensor_norms_json(out, l.grad_norms.as_ref());
    out.push_str(",\"activation_norms\":");
    write_opt_tensor_norms_json(out, l.activation_norms.as_ref());
    out.push_str(",\"update_norms\":");
    write_opt_tensor_norms_json(out, l.update_norms.as_ref());
    out.push_str(",\"update_to_weight_ratio\":");
    push_json_opt_f64(out, l.update_to_weight_ratio);
    out.push_str(",\"grad_to_weight_ratio\":");
    push_json_opt_f64(out, l.grad_to_weight_ratio);
    out.push_str(",\"grad_norm_z_score\":");
    push_json_opt_f64(out, l.grad_norm_z_score);
    let _ = write!(out, ",\"clip_saturated\":{}}}", l.clip_saturated);
}

fn write_flow_ratio_json(out: &mut String, fr: &LayerFlowRatio) {
    out.push_str("{\"from_layer\":");
    push_json_string(out, &fr.from_layer);
    out.push_str(",\"to_layer\":");
    push_json_string(out, &fr.to_layer);
    out.push_str(",\"grad_norm_ratio\":");
    push_json_f64(out, fr.grad_norm_ratio);
    out.push('}');
}

fn write_norm_report_json(out: &mut String, rep: &NormCheckReport) {
    let _ = write!(out, "{{\"step\":{},\"global_param_l2\":", rep.step);
    push_json_f64(out, rep.global_param_l2);
    out.push_str(",\"global_grad_l2\":");
    push_json_f64(out, rep.global_grad_l2);
    out.push_str(",\"clip_saturation_rate\":");
    push_json_f64(out, rep.clip_saturation_rate);
    out.push_str(",\"layers\":[");
    for (i, l) in rep.layers.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_layer_health_json(out, l);
    }
    out.push_str("],\"flow_ratios\":[");
    for (i, fr) in rep.flow_ratios.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_flow_ratio_json(out, fr);
    }
    out.push_str("]}");
}

fn write_jacobian_json(out: &mut String, j: &JacobianLayerSummary) {
    let _ = write!(out, "{{\"path_id\":{},\"layer_name\":", j.path_id);
    push_json_string(out, &j.layer_name);
    out.push_str(",\"sigma_max\":");
    push_json_f64(out, j.sigma_max);
    out.push_str(",\"sigma_min\":");
    push_json_f64(out, j.sigma_min);
    out.push_str(",\"condition_number\":");
    push_json_f64(out, j.condition_number);
    out.push_str(",\"frobenius_norm\":");
    push_json_f64(out, j.frobenius_norm);
    out.push_str(",\"stable_rank\":");
    push_json_f64(out, j.stable_rank);
    out.push_str(",\"effective_rank\":");
    push_json_f64(out, j.effective_rank);
    out.push_str(",\"log_sigma_max\":");
    push_json_f64(out, j.log_sigma_max);
    let _ = write!(
        out,
        ",\"is_vanishing\":{},\"is_exploding\":{}}}",
        j.is_vanishing, j.is_exploding
    );
}

fn write_grad_check_json(out: &mut String, g: &GradCheckSummary) {
    let _ = write!(out, "{{\"path_id\":{},\"name\":", g.path_id);
    push_json_string(out, &g.name);
    let _ = write!(out, ",\"passed\":{},\"max_abs_error\":", g.passed);
    push_json_f64(out, g.max_abs_error);
    out.push_str(",\"max_rel_error\":");
    push_json_f64(out, g.max_rel_error);
    out.push_str(",\"cosine_similarity\":");
    push_json_f64(out, g.cosine_similarity);
    let _ = write!(
        out,
        ",\"num_checked\":{},\"num_failed\":{},\"rtol\":",
        g.num_checked, g.num_failed
    );
    push_json_f64(out, g.rtol);
    out.push_str(",\"atol\":");
    push_json_f64(out, g.atol);
    out.push('}');
}

fn write_finding_json(out: &mut String, f: &DiagnosticFinding) {
    out.push_str("{\"severity\":");
    push_json_string(out, severity_label(f.severity));
    out.push_str(",\"category\":");
    push_json_string(out, f.category);
    let _ = write!(out, ",\"path_id\":{},\"message\":", f.path_id);
    push_json_string(out, &f.message);
    out.push('}');
}

// ============================================================================
// Markdown / HTML / SVG Formatting Helpers
// ============================================================================

fn severity_label(sev: SeverityLevel) -> &'static str {
    match sev {
        SeverityLevel::Info => "INFO",
        SeverityLevel::Warn => "WARN",
        SeverityLevel::Critical => "CRITICAL",
    }
}

fn overall_status_label(critical: usize, warn: usize) -> &'static str {
    if critical > 0 {
        "CRITICAL"
    } else if warn > 0 {
        "WARNING"
    } else {
        "HEALTHY"
    }
}

fn jacobian_status_label(j: &JacobianLayerSummary) -> &'static str {
    if j.is_exploding {
        "EXPLODING"
    } else if j.is_vanishing {
        "VANISHING"
    } else {
        "OK"
    }
}

fn fmt_sci(v: f64) -> String {
    if v.is_nan() {
        "NaN".to_string()
    } else if v.is_infinite() {
        if v.is_sign_positive() {
            "+Inf".to_string()
        } else {
            "-Inf".to_string()
        }
    } else {
        format!("{v:.3e}")
    }
}

fn fmt_fixed2(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.2}")
    } else {
        fmt_sci(v)
    }
}

fn fmt_fixed3(v: f64) -> String {
    if v.is_finite() {
        format!("{v:+.3}")
    } else {
        fmt_sci(v)
    }
}

fn fmt_fixed6(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.6}")
    } else {
        fmt_sci(v)
    }
}

fn escape_md_inline(s: &str) -> String {
    s.replace(['\r', '\n'], " ")
}

fn escape_md_cell(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '|' => out.push_str("\\|"),
            '\r' | '\n' => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

fn escape_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            c => out.push(c),
        }
    }
    out
}

fn truncate_label(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        return s.to_string();
    }
    if max_chars <= 1 {
        return s.chars().take(max_chars).collect();
    }
    let mut out: String = s.chars().take(max_chars - 1).collect();
    out.push('…');
    out
}

fn push_kpi_card(html: &mut String, label: &str, value: &str, cls: &str) {
    let _ = writeln!(
        html,
        "<div class=\"kpi {cls}\"><span class=\"kpi-label\">{}</span><span class=\"kpi-value\">{}</span></div>",
        escape_html(label),
        escape_html(value)
    );
}

/// Inline SVG horizontal diverging bar chart for Jacobian `log(sigma_max)` per layer.
fn render_jacobian_log_sigma_svg(layers: &[JacobianLayerSummary]) -> String {
    if layers.is_empty() {
        return "<p class=\"empty\">No Jacobian spectrum observations.</p>".to_string();
    }
    let values: Vec<(&str, f64, &str)> = layers
        .iter()
        .map(|j| {
            let v = if j.log_sigma_max.is_finite() {
                j.log_sigma_max.clamp(-20.0, 20.0)
            } else {
                0.0
            };
            let color = if j.is_exploding {
                "#f43f5e"
            } else if j.is_vanishing {
                "#f59e0b"
            } else {
                "#38bdf8"
            };
            (j.layer_name.as_str(), v, color)
        })
        .collect();

    let max_abs = values
        .iter()
        .map(|(_, v, _)| v.abs())
        .max_by(f64::total_cmp)
        .unwrap_or(1.0)
        .max(1.0);

    let row_h = 26.0f64;
    let pad_top = 18.0f64;
    let pad_bottom = 26.0f64;
    let label_w = 135.0f64;
    let chart_w = 340.0f64;
    let total_w = label_w + chart_w + 75.0;
    let total_h = pad_top + pad_bottom + (values.len() as f64) * row_h;
    let zero_x = label_w + chart_w * 0.5;
    let half_w = chart_w * 0.48;

    let mut svg = String::with_capacity(2048);
    let _ = writeln!(
        svg,
        "<svg viewBox=\"0 0 {total_w:.0} {total_h:.0}\" class=\"chart-svg\" role=\"img\" aria-label=\"Jacobian log sigma_max chart\">"
    );
    // Zero reference axis
    let _ = writeln!(
        svg,
        "<line x1=\"{zero_x:.1}\" y1=\"{pad_top:.1}\" x2=\"{zero_x:.1}\" y2=\"{:.1}\" stroke=\"#64748b\" stroke-dasharray=\"3,3\" stroke-width=\"1\"/>",
        total_h - pad_bottom
    );
    let _ = writeln!(
        svg,
        "<text x=\"{zero_x:.1}\" y=\"{:.1}\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"middle\">0.0</text>",
        total_h - 8.0
    );

    for (idx, (name, val, color)) in values.iter().enumerate() {
        let y = pad_top + (idx as f64) * row_h;
        let bar_y = y + 4.0;
        let bar_h = 16.0;
        let scaled = (val / max_abs) * half_w;
        let (bx, bw) = if scaled >= 0.0 {
            (zero_x, scaled.max(2.0))
        } else {
            (zero_x + scaled, (-scaled).max(2.0))
        };
        let short_name = truncate_label(name, 18);
        let _ = writeln!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" fill=\"#cbd5e1\" font-size=\"11\" text-anchor=\"end\">{}</text>",
            label_w - 8.0,
            y + 16.0,
            escape_html(&short_name)
        );
        let _ = writeln!(
            svg,
            "<rect x=\"{bx:.1}\" y=\"{bar_y:.1}\" width=\"{bw:.1}\" height=\"{bar_h:.1}\" rx=\"3\" fill=\"{color}\"><title>{}: log(sigma_max) = {val:+.3}</title></rect>",
            escape_html(name)
        );
        let _ = writeln!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"start\">{val:+.2}</text>",
            label_w + chart_w + 8.0,
            y + 16.0
        );
    }

    svg.push_str("</svg>");
    svg
}

/// Inline SVG horizontal bar chart for layer-wise `log10(update_to_weight_ratio)`.
fn render_update_weight_svg(norm_report: Option<&NormCheckReport>) -> String {
    let Some(rep) = norm_report else {
        return "<p class=\"empty\">No norm report observations.</p>".to_string();
    };
    let rows: Vec<(&str, f64, f64)> = rep
        .layers
        .iter()
        .filter_map(|l| {
            let r = l.update_to_weight_ratio?;
            if !r.is_finite() {
                return None;
            }
            let log_r = r.max(1e-12).log10().clamp(-8.0, 1.0);
            Some((l.layer_name.as_str(), r, log_r))
        })
        .collect();

    if rows.is_empty() {
        return "<p class=\"empty\">No update-to-weight ratios recorded.</p>".to_string();
    }

    let min_log = -8.0f64;
    let max_log = 1.0f64;
    let span = max_log - min_log;

    let row_h = 26.0f64;
    let pad_top = 18.0f64;
    let pad_bottom = 26.0f64;
    let label_w = 135.0f64;
    let chart_w = 340.0f64;
    let total_w = label_w + chart_w + 75.0;
    let total_h = pad_top + pad_bottom + (rows.len() as f64) * row_h;

    let x_for = |lv: f64| label_w + ((lv - min_log) / span).clamp(0.0, 1.0) * chart_w;
    let band_x1 = x_for(-5.0);
    let band_x2 = x_for(-2.0);
    let crit_x = x_for(-1.0);

    let mut svg = String::with_capacity(2048);
    let _ = writeln!(
        svg,
        "<svg viewBox=\"0 0 {total_w:.0} {total_h:.0}\" class=\"chart-svg\" role=\"img\" aria-label=\"Update to weight ratio chart\">"
    );
    // Healthy band [1e-5, 1e-2]
    let _ = writeln!(
        svg,
        "<rect x=\"{band_x1:.1}\" y=\"{pad_top:.1}\" width=\"{:.1}\" height=\"{:.1}\" fill=\"#10b981\" fill-opacity=\"0.12\"/>",
        band_x2 - band_x1,
        total_h - pad_top - pad_bottom
    );
    // Critical threshold marker 1e-1
    let _ = writeln!(
        svg,
        "<line x1=\"{crit_x:.1}\" y1=\"{pad_top:.1}\" x2=\"{crit_x:.1}\" y2=\"{:.1}\" stroke=\"#f43f5e\" stroke-dasharray=\"3,3\" stroke-width=\"1\"/>",
        total_h - pad_bottom
    );
    let _ = writeln!(
        svg,
        "<text x=\"{band_x1:.1}\" y=\"{:.1}\" fill=\"#6ee7b7\" font-size=\"9\" text-anchor=\"middle\">1e-5</text>",
        total_h - 8.0
    );
    let _ = writeln!(
        svg,
        "<text x=\"{band_x2:.1}\" y=\"{:.1}\" fill=\"#6ee7b7\" font-size=\"9\" text-anchor=\"middle\">1e-2</text>",
        total_h - 8.0
    );
    let _ = writeln!(
        svg,
        "<text x=\"{crit_x:.1}\" y=\"{:.1}\" fill=\"#fda4af\" font-size=\"9\" text-anchor=\"middle\">1e-1</text>",
        total_h - 8.0
    );

    for (idx, (name, raw_r, log_r)) in rows.iter().enumerate() {
        let y = pad_top + (idx as f64) * row_h;
        let bw = (x_for(*log_r) - label_w).max(2.0);
        let color = if *raw_r > 1e-1 {
            "#f43f5e"
        } else if *raw_r > 1e-2 || *raw_r < 1e-5 {
            "#f59e0b"
        } else {
            "#10b981"
        };
        let short_name = truncate_label(name, 18);
        let _ = writeln!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" fill=\"#cbd5e1\" font-size=\"11\" text-anchor=\"end\">{}</text>",
            label_w - 8.0,
            y + 16.0,
            escape_html(&short_name)
        );
        let _ = writeln!(
            svg,
            "<rect x=\"{label_w:.1}\" y=\"{:.1}\" width=\"{bw:.1}\" height=\"16\" rx=\"3\" fill=\"{color}\"><title>{}: update/weight = {}</title></rect>",
            y + 4.0,
            escape_html(name),
            fmt_sci(*raw_r)
        );
        let _ = writeln!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"start\">{}</text>",
            label_w + chart_w + 8.0,
            y + 16.0,
            fmt_sci(*raw_r)
        );
    }

    svg.push_str("</svg>");
    svg
}

/// Inline SVG horizontal bar chart for GradCheck max relative error (`log10` scale).
fn render_gradcheck_error_svg(checks: &[GradCheckSummary]) -> String {
    if checks.is_empty() {
        return "<p class=\"empty\">No gradient check runs recorded.</p>".to_string();
    }
    let min_log = -9.0f64;
    let max_log = 1.0f64;
    let span = max_log - min_log;

    let row_h = 26.0f64;
    let pad_top = 18.0f64;
    let pad_bottom = 26.0f64;
    let label_w = 135.0f64;
    let chart_w = 340.0f64;
    let total_w = label_w + chart_w + 75.0;
    let total_h = pad_top + pad_bottom + (checks.len() as f64) * row_h;

    let x_for = |lv: f64| label_w + ((lv - min_log) / span).clamp(0.0, 1.0) * chart_w;

    let mut svg = String::with_capacity(2048);
    let _ = writeln!(
        svg,
        "<svg viewBox=\"0 0 {total_w:.0} {total_h:.0}\" class=\"chart-svg\" role=\"img\" aria-label=\"GradCheck max relative error chart\">"
    );

    // Axis ticks at 1e-6, 1e-3, 1e0
    for (lv, lbl) in [(-6.0, "1e-6"), (-3.0, "1e-3"), (0.0, "1e0")] {
        let x = x_for(lv);
        let _ = writeln!(
            svg,
            "<line x1=\"{x:.1}\" y1=\"{pad_top:.1}\" x2=\"{x:.1}\" y2=\"{:.1}\" stroke=\"#334155\" stroke-dasharray=\"2,3\" stroke-width=\"1\"/>",
            total_h - pad_bottom
        );
        let _ = writeln!(
            svg,
            "<text x=\"{x:.1}\" y=\"{:.1}\" fill=\"#94a3b8\" font-size=\"9\" text-anchor=\"middle\">{lbl}</text>",
            total_h - 8.0
        );
    }

    for (idx, g) in checks.iter().enumerate() {
        let y = pad_top + (idx as f64) * row_h;
        let log_err = if g.max_rel_error.is_finite() {
            g.max_rel_error.max(1e-12).log10().clamp(min_log, max_log)
        } else {
            max_log
        };
        let bw = (x_for(log_err) - label_w).max(2.0);
        let color = if g.passed { "#10b981" } else { "#f43f5e" };
        let short_name = truncate_label(&g.name, 18);
        let _ = writeln!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" fill=\"#cbd5e1\" font-size=\"11\" text-anchor=\"end\">{}</text>",
            label_w - 8.0,
            y + 16.0,
            escape_html(&short_name)
        );
        let _ = writeln!(
            svg,
            "<rect x=\"{label_w:.1}\" y=\"{:.1}\" width=\"{bw:.1}\" height=\"16\" rx=\"3\" fill=\"{color}\"><title>{}: max_rel_err = {} ({})</title></rect>",
            y + 4.0,
            escape_html(&g.name),
            fmt_sci(g.max_rel_error),
            if g.passed { "PASS" } else { "FAIL" }
        );
        let _ = writeln!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"start\">{}</text>",
            label_w + chart_w + 8.0,
            y + 16.0,
            fmt_sci(g.max_rel_error)
        );
    }

    svg.push_str("</svg>");
    svg
}

const DASHBOARD_CSS: &str = r#"
:root {
  --bg: #0f172a;
  --surface: #1e293b;
  --border: #334155;
  --text: #e2e8f0;
  --muted: #94a3b8;
  --ok: #10b981;
  --warn: #f59e0b;
  --crit: #f43f5e;
  --info: #38bdf8;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
  line-height: 1.5;
}
.container { max-width: 1320px; margin: 0 auto; padding: 24px; }
.header {
  display: flex; justify-content: space-between; align-items: center;
  border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 20px;
}
h1 { margin: 0; font-size: 1.5rem; letter-spacing: -0.02em; }
h2 { margin: 0 0 12px 0; font-size: 1.05rem; color: #f8fafc; }
.subtitle { margin: 4px 0 0 0; color: var(--muted); font-size: 0.9rem; }
.badge {
  padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: 0.8rem;
  letter-spacing: 0.06em;
}
.badge-ok { background: rgba(16,185,129,0.18); color: #6ee7b7; border: 1px solid #10b981; }
.badge-warn { background: rgba(245,158,11,0.18); color: #fcd34d; border: 1px solid #f59e0b; }
.badge-critical { background: rgba(244,63,94,0.2); color: #fda4af; border: 1px solid #f43f5e; }
.kpi-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 12px; margin-bottom: 20px;
}
.kpi {
  background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
  padding: 14px; display: flex; flex-direction: column; gap: 4px;
}
.kpi-label { font-size: 0.75rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
.kpi-value { font-size: 1.3rem; font-weight: 700; font-variant-numeric: tabular-nums; }
.kpi-critical .kpi-value { color: #fda4af; }
.kpi-warn .kpi-value { color: #fcd34d; }
.kpi-ok .kpi-value { color: #6ee7b7; }
.charts-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
  gap: 16px; margin-bottom: 20px;
}
.card {
  background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
  padding: 16px; margin-bottom: 20px;
}
.charts-grid .card { margin-bottom: 0; }
.chart-svg { width: 100%; height: auto; display: block; }
.card-head {
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
  gap: 12px; margin-bottom: 12px;
}
.card-head h2 { margin: 0; }
.controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.pill {
  background: #0f172a; color: var(--text); border: 1px solid var(--border);
  border-radius: 999px; padding: 4px 12px; font-size: 0.8rem; cursor: pointer;
}
.pill.active { background: #38bdf8; color: #0f172a; border-color: #38bdf8; font-weight: 700; }
#finding-search {
  background: #0f172a; color: var(--text); border: 1px solid var(--border);
  border-radius: 6px; padding: 5px 10px; font-size: 0.85rem;
}
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
th { color: var(--muted); font-weight: 600; white-space: nowrap; }
td.num { text-align: right; font-variant-numeric: tabular-nums; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
code {
  background: rgba(15,23,42,0.7); padding: 2px 6px; border-radius: 4px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.8rem;
}
.tag { padding: 2px 8px; border-radius: 4px; font-size: 0.72rem; font-weight: 700; }
.sev-critical { background: rgba(244,63,94,0.2); color: #fda4af; }
.sev-warn { background: rgba(245,158,11,0.2); color: #fcd34d; }
.sev-info { background: rgba(56,189,248,0.2); color: #7dd3fc; }
.sev-ok { background: rgba(16,185,129,0.2); color: #6ee7b7; }
.empty { color: var(--muted); font-style: italic; margin: 8px 0; }
"#;

const DASHBOARD_JS: &str = r#"
var activeSeverity = 'ALL';
function filterFindings(sev, btn) {
  activeSeverity = sev;
  var buttons = document.querySelectorAll('.pill');
  for (var i = 0; i < buttons.length; i++) {
    buttons[i].classList.remove('active');
  }
  if (btn) btn.classList.add('active');
  applyFilters();
}
function applyFilters() {
  var table = document.getElementById('findings-table');
  if (!table) return;
  var input = document.getElementById('finding-search');
  var query = input ? input.value.toLowerCase() : '';
  var rows = table.querySelectorAll('tbody tr');
  for (var i = 0; i < rows.length; i++) {
    var row = rows[i];
    var sev = row.getAttribute('data-sev') || '';
    var text = row.textContent ? row.textContent.toLowerCase() : '';
    var sevMatch = (activeSeverity === 'ALL') || (sev === activeSeverity);
    var txtMatch = (query === '') || (text.indexOf(query) !== -1);
    row.style.display = (sevMatch && txtMatch) ? '' : 'none';
  }
}
"#;

// ============================================================================
// Unit Tests (including strict RFC 8259 JSON parser validation)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Strict zero-dependency RFC 8259 recursive-descent JSON validator for tests.
    struct JsonValidator<'a> {
        bytes: &'a [u8],
        pos: usize,
    }

    impl<'a> JsonValidator<'a> {
        fn validate(input: &'a str) -> Result<(), String> {
            let mut v = Self {
                bytes: input.as_bytes(),
                pos: 0,
            };
            v.skip_ws();
            v.parse_value()?;
            v.skip_ws();
            if v.pos != v.bytes.len() {
                return Err(format!("trailing bytes at offset {}", v.pos));
            }
            Ok(())
        }

        fn skip_ws(&mut self) {
            while self.pos < self.bytes.len()
                && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
            {
                self.pos += 1;
            }
        }

        fn peek(&self) -> Option<u8> {
            self.bytes.get(self.pos).copied()
        }

        fn parse_value(&mut self) -> Result<(), String> {
            self.skip_ws();
            match self.peek() {
                Some(b'{') => self.parse_object(),
                Some(b'[') => self.parse_array(),
                Some(b'"') => self.parse_string(),
                Some(b't') => self.expect_literal(b"true"),
                Some(b'f') => self.expect_literal(b"false"),
                Some(b'n') => self.expect_literal(b"null"),
                Some(b'-' | b'0'..=b'9') => self.parse_number(),
                other => Err(format!("unexpected byte {other:?} at {}", self.pos)),
            }
        }

        fn expect_literal(&mut self, lit: &[u8]) -> Result<(), String> {
            if self.bytes[self.pos..].starts_with(lit) {
                self.pos += lit.len();
                Ok(())
            } else {
                Err(format!("expected {:?} at {}", lit, self.pos))
            }
        }

        fn parse_object(&mut self) -> Result<(), String> {
            self.pos += 1; // '{'
            self.skip_ws();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(());
            }
            loop {
                self.skip_ws();
                if self.peek() != Some(b'"') {
                    return Err(format!("expected object key string at {}", self.pos));
                }
                self.parse_string()?;
                self.skip_ws();
                if self.peek() != Some(b':') {
                    return Err(format!("expected ':' at {}", self.pos));
                }
                self.pos += 1;
                self.parse_value()?;
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => {
                        self.pos += 1;
                        return Ok(());
                    }
                    other => return Err(format!("expected ',' or '}}' got {other:?} at {}", self.pos)),
                }
            }
        }

        fn parse_array(&mut self) -> Result<(), String> {
            self.pos += 1; // '['
            self.skip_ws();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(());
            }
            loop {
                self.parse_value()?;
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b']') => {
                        self.pos += 1;
                        return Ok(());
                    }
                    other => return Err(format!("expected ',' or ']' got {other:?} at {}", self.pos)),
                }
            }
        }

        fn parse_string(&mut self) -> Result<(), String> {
            self.pos += 1; // '"'
            while self.pos < self.bytes.len() {
                let b = self.bytes[self.pos];
                if b == b'"' {
                    self.pos += 1;
                    return Ok(());
                }
                if b < 0x20 {
                    return Err(format!("unescaped control byte 0x{b:02x} at {}", self.pos));
                }
                if b == b'\\' {
                    self.pos += 1;
                    let esc = self.peek().ok_or_else(|| "unterminated escape".to_string())?;
                    match esc {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => self.pos += 1,
                        b'u' => {
                            self.pos += 1;
                            for _ in 0..4 {
                                let h = self.peek().ok_or_else(|| "short unicode escape".to_string())?;
                                if !h.is_ascii_hexdigit() {
                                    return Err(format!("invalid hex in \\u at {}", self.pos));
                                }
                                self.pos += 1;
                            }
                        }
                        _ => return Err(format!("invalid escape 0x{esc:02x} at {}", self.pos)),
                    }
                } else {
                    self.pos += 1;
                }
            }
            Err("unterminated string".to_string())
        }

        fn parse_number(&mut self) -> Result<(), String> {
            if self.peek() == Some(b'-') {
                self.pos += 1;
            }
            match self.peek() {
                Some(b'0') => self.pos += 1,
                Some(b'1'..=b'9') => {
                    while matches!(self.peek(), Some(b'0'..=b'9')) {
                        self.pos += 1;
                    }
                }
                _ => return Err(format!("invalid number integer part at {}", self.pos)),
            }
            if self.peek() == Some(b'.') {
                self.pos += 1;
                if !matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(format!("expected digit after '.' at {}", self.pos));
                }
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            if matches!(self.peek(), Some(b'e' | b'E')) {
                self.pos += 1;
                if matches!(self.peek(), Some(b'+' | b'-')) {
                    self.pos += 1;
                }
                if !matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(format!("expected exponent digit at {}", self.pos));
                }
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            Ok(())
        }
    }

    fn sample_snapshot() -> DiagnosticsSnapshot {
        let mut suite = DiagnosticsSuite::with_defaults("SynOP-Transformer-Tiny");
        let w0 = [1.0f32, 0.2, -0.3, 0.8];
        let g0 = [0.05f32, -0.04, 0.02, 0.03];
        let u0 = [0.001f32, -0.001, 0.0005, 0.0008];

        let w1 = [0.5f32, -0.5, 0.5, 0.5];
        let g1 = [0.06f32, 0.01, -0.02, 0.04];
        let u1 = [0.2f32, 0.2, 0.2, 0.2]; // Critical update/weight > 0.1

        let inputs = [
            LayerNormInput::new(10, "blocks.0.qkv", &w0)
                .with_weight_shape(2, 2)
                .with_grads(&g0)
                .with_updates(&u0),
            LayerNormInput::new(11, "blocks.0.mlp", &w1)
                .with_weight_shape(2, 2)
                .with_grads(&g1)
                .with_updates(&u1),
        ];

        let jacs = vec![
            JacobianLayerSummary::new(10, "blocks.0.qkv", 1.15, 0.72, 1.60, 1.36, 1.40, 1.95, false, false),
            JacobianLayerSummary::new(11, "blocks.0.mlp", 8.50, 0.05, 170.0, 8.52, 1.01, 1.12, false, true),
        ];
        let gcs = vec![
            GradCheckSummary {
                path_id: 10,
                name: "qkv_linear".to_string(),
                passed: true,
                max_abs_error: 1.2e-6,
                max_rel_error: 3.4e-6,
                cosine_similarity: 0.999999,
                num_checked: 32,
                num_failed: 0,
                rtol: 1e-3,
                atol: 1e-5,
            },
            GradCheckSummary {
                path_id: 11,
                name: "mlp_gelu".to_string(),
                passed: false,
                max_abs_error: 4.5e-2,
                max_rel_error: 1.8e-1,
                cosine_similarity: 0.912345,
                num_checked: 32,
                num_failed: 4,
                rtol: 1e-3,
                atol: 1e-5,
            },
        ];

        suite
            .run_step(42, &inputs, Some(1.0), jacs, gcs, Vec::new())
            .expect("run_step ok")
    }

    #[test]
    fn test_json_export_is_strict_rfc8259_including_adversarial_and_non_finite() {
        let mut snap = sample_snapshot();
        // Inject adversarial strings & non-finite floats
        snap.model_name = "Model \"Alpha\" \\ \n\t \x07 <script>".to_string();
        snap.jacobian_layers.push(JacobianLayerSummary {
            path_id: 99,
            layer_name: "nan|layer\n\"bad\"".to_string(),
            sigma_max: f64::NAN,
            sigma_min: f64::NEG_INFINITY,
            condition_number: f64::INFINITY,
            frobenius_norm: -0.0,
            stable_rank: 1.0,
            effective_rank: 1.0,
            log_sigma_max: f64::NAN,
            is_vanishing: false,
            is_exploding: true,
        });

        let json = snap.to_json();
        JsonValidator::validate(&json).expect("output must be valid RFC 8259 JSON");
        assert!(!json.contains("NaN"));
        assert!(!json.contains("Infinity"));
        assert!(json.contains("\"step\":42"));
        assert!(json.contains("\"gradcheck_failed\""));
    }

    #[test]
    fn test_markdown_export_tables_and_escaping() {
        let mut snap = sample_snapshot();
        snap.findings.push(DiagnosticFinding {
            severity: SeverityLevel::Info,
            category: "note",
            path_id: 7,
            message: "pipe | and\nnewline".to_string(),
        });

        let md = snap.to_markdown();
        assert!(md.contains("# SynOP Diagnostics Report"));
        assert!(md.contains("## Layer Norms & Update Ratios"));
        assert!(md.contains("## Adjacent Layer Gradient Flow"));
        assert!(md.contains("## Jacobian Spectrum"));
        assert!(md.contains("## Gradient Verification (GradCheck)"));
        assert!(md.contains("blocks.0.qkv"));
        assert!(md.contains("PASS"));
        assert!(md.contains("FAIL"));
        // Pipe inside table cell must be escaped
        assert!(md.contains("pipe \\| and newline"));
    }

    #[test]
    fn test_html_export_self_contained_svg_and_xss_safe() {
        let mut snap = sample_snapshot();
        snap.model_name = "Model<script>alert(1)</script>".to_string();

        let html = snap.to_html();
        assert!(html.starts_with("<!DOCTYPE html>"));
        assert!(html.contains("<svg "));
        assert!(html.contains("filterFindings("));
        assert!(html.contains("applyFilters()"));
        // Zero external URLs / CDN links
        assert!(!html.contains("http://"));
        assert!(!html.contains("https://"));
        // Dynamic model name is strictly HTML-escaped
        assert!(!html.contains("Model<script>alert(1)</script>"));
        assert!(html.contains("Model&lt;script&gt;alert(1)&lt;/script&gt;"));
    }

    #[test]
    fn test_diagnostics_suite_history_and_empty_exports() {
        let mut suite = DiagnosticsSuite::with_defaults("test-net").with_max_history(2);
        assert!(suite.export_latest_json().is_err());
        assert!(suite.export_latest_markdown().is_err());
        assert!(suite.export_latest_html().is_err());

        let w = [1.0f32, 2.0, 3.0, 4.0];
        let input = LayerNormInput::new(1, "l0", &w);
        for step in 0..4 {
            let snap = suite
                .run_step(step, &[input], None, Vec::new(), Vec::new(), Vec::new())
                .expect("step ok");
            assert_eq!(snap.step, step);
        }
        assert_eq!(suite.history().len(), 2);
        assert_eq!(suite.latest().expect("latest").step, 3);
        assert!(suite.export_latest_json().is_ok());
        assert!(suite.export_latest_markdown().is_ok());
        assert!(suite.export_latest_html().is_ok());
        assert_eq!(suite.latest().expect("latest").norm_summaries().len(), 1);
    }
}
