use core::fmt::Write as _;

use crate::norm_checker::NormCheckReport;
use crate::telemetry_reports::SeverityLevel;

use super::export_markdown::{
    fmt_fixed2, fmt_fixed3, fmt_fixed6, fmt_sci, jacobian_status_label, overall_status_label,
    severity_label,
};
use super::{DiagnosticsSnapshot, GradCheckSummary, JacobianLayerSummary};

impl DiagnosticsSnapshot {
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
