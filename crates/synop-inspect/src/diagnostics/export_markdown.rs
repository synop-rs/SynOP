use core::fmt::Write as _;

use crate::norm_checker::TensorNormMetrics;
use crate::telemetry_reports::SeverityLevel;

use super::{DiagnosticsSnapshot, JacobianLayerSummary};

impl DiagnosticsSnapshot {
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
}

// ============================================================================
// Markdown / HTML / SVG Formatting Helpers
// ============================================================================

pub(super) fn severity_label(sev: SeverityLevel) -> &'static str {
    match sev {
        SeverityLevel::Info => "INFO",
        SeverityLevel::Warn => "WARN",
        SeverityLevel::Critical => "CRITICAL",
    }
}

pub(super) fn overall_status_label(critical: usize, warn: usize) -> &'static str {
    if critical > 0 {
        "CRITICAL"
    } else if warn > 0 {
        "WARNING"
    } else {
        "HEALTHY"
    }
}

pub(super) fn jacobian_status_label(j: &JacobianLayerSummary) -> &'static str {
    if j.is_exploding {
        "EXPLODING"
    } else if j.is_vanishing {
        "VANISHING"
    } else {
        "OK"
    }
}

pub(super) fn fmt_sci(v: f64) -> String {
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

pub(super) fn fmt_fixed2(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.2}")
    } else {
        fmt_sci(v)
    }
}

pub(super) fn fmt_fixed3(v: f64) -> String {
    if v.is_finite() {
        format!("{v:+.3}")
    } else {
        fmt_sci(v)
    }
}

pub(super) fn fmt_fixed6(v: f64) -> String {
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
