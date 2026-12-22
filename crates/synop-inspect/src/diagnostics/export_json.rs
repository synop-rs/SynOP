use core::fmt::Write as _;

use crate::norm_checker::{
    LayerFlowRatio, LayerNormHealth, NormCheckReport, TensorNormMetrics,
};
use crate::telemetry_reports::{DiagnosticFinding, SeverityLevel};

use super::export_markdown::severity_label;
use super::{DiagnosticsSnapshot, GradCheckSummary, JacobianLayerSummary};

impl DiagnosticsSnapshot {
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
