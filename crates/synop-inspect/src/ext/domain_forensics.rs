use synop_compute::ComputeContext;
use synop_math::probability::shannon_entropy;
use synop_tensor::Tensor;

use crate::session::{InspectError, InspectResult};

// ============================================================================
// Class 153: Domain Forensics (Attention Entropy/Sink, MoE Collapse, SNN Firing Rate)
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub struct AttentionForensics {
    pub mean_entropy_nats: f64,
    pub sink_token_mass_pos0: f64,
    pub collapsed_head_count: u32,
}

/// Analyzes `[num_heads, seq_q, seq_k]` attention probabilities for entropy & pos-0 attention sink mass.
pub fn analyze_attention_weights(
    ctx: &ComputeContext,
    attn_probs: &Tensor,
) -> InspectResult<AttentionForensics> {
    let shp = attn_probs.shape();
    if shp.len() != 3 {
        return Err(InspectError::InvalidArgument("analyze_attention_weights expects [H, Q, K]"));
    }
    let (h, q, k) = (shp[0], shp[1], shp[2]);
    let v = attn_probs.to_f64_vec(ctx)?;
    let mut total_ent = 0.0f64;
    let mut total_sink = 0.0f64;
    let mut collapsed = 0u32;
    for hi in 0..h {
        let mut head_ent = 0.0f64;
        for qi in 0..q {
            let row = &v[(hi * q + qi) * k..(hi * q + qi + 1) * k];
            total_sink += row[0];
            let ent = shannon_entropy(row).unwrap_or_else(|_| {
                let mut h = 0.0f64;
                for &p in row {
                    if p > 1e-12 {
                        h -= p * p.ln();
                    }
                }
                h
            });
            head_ent += ent;
            total_ent += ent;
        }
        if (head_ent / (q.max(1) as f64)) < 0.05 {
            collapsed += 1;
        }
    }
    let rows = (h * q).max(1) as f64;
    Ok(AttentionForensics {
        mean_entropy_nats: total_ent / rows,
        sink_token_mass_pos0: total_sink / rows,
        collapsed_head_count: collapsed,
    })
}

#[derive(Debug, Clone, Copy)]
pub struct MoeRoutingForensics {
    pub num_experts: usize,
    pub load_cv: f64,
    pub gini_coefficient: f64,
    pub dead_expert_count: usize,
}

/// Analyzes MoE expert routing counts for load imbalance (CV, Gini) and expert collapse.
pub fn analyze_moe_routing(expert_token_counts: &[u64]) -> InspectResult<MoeRoutingForensics> {
    let e = expert_token_counts.len();
    if e == 0 {
        return Err(InspectError::InvalidArgument("expert_token_counts empty"));
    }
    let total: f64 = expert_token_counts.iter().map(|&c| c as f64).sum();
    let mean = total / (e as f64);
    let var = expert_token_counts
        .iter()
        .map(|&c| {
            let d = (c as f64) - mean;
            d * d
        })
        .sum::<f64>()
        / (e as f64);
    let load_cv = if mean > 1e-12 { var.sqrt() / mean } else { 0.0 };
    let dead = expert_token_counts.iter().filter(|&&c| c == 0).count();

    let mut sorted: Vec<f64> = expert_token_counts.iter().map(|&c| c as f64).collect();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let gini = if total > 1e-12 {
        let weighted: f64 = sorted
            .iter()
            .enumerate()
            .map(|(i, &x)| ((2 * (i + 1)) as isize - (e as isize) - 1) as f64 * x)
            .sum();
        weighted / ((e as f64) * total)
    } else {
        0.0
    };
    Ok(MoeRoutingForensics {
        num_experts: e,
        load_cv,
        gini_coefficient: gini.clamp(0.0, 1.0),
        dead_expert_count: dead,
    })
}

#[derive(Debug, Clone, Copy)]
pub struct SpikeForensics {
    pub mean_firing_rate: f64,
    pub silent_neuron_ratio: f64,
    pub saturated_neuron_ratio: f64,
}

/// Analyzes SNN spike tensor `[timesteps, neurons]` (binary 0/1 spikes) for silent/saturated neurons.
pub fn analyze_spike_rates(ctx: &ComputeContext, spikes: &Tensor) -> InspectResult<SpikeForensics> {
    let shp = spikes.shape();
    if shp.len() != 2 {
        return Err(InspectError::InvalidArgument("analyze_spike_rates expects [T, N]"));
    }
    let (t, n) = (shp[0], shp[1]);
    let v = spikes.to_f64_vec(ctx)?;
    let mut rates = vec![0.0f64; n];
    for ti in 0..t {
        for ni in 0..n {
            if v[ti * n + ni] > 0.5 {
                rates[ni] += 1.0;
            }
        }
    }
    for r in &mut rates {
        *r /= t.max(1) as f64;
    }
    let mean_rate = rates.iter().sum::<f64>() / (n.max(1) as f64);
    let silent = rates.iter().filter(|&&r| r <= 1e-9).count() as f64 / (n.max(1) as f64);
    let saturated = rates.iter().filter(|&&r| r >= 0.999).count() as f64 / (n.max(1) as f64);
    Ok(SpikeForensics {
        mean_firing_rate: mean_rate,
        silent_neuron_ratio: silent,
        saturated_neuron_ratio: saturated,
    })
}

/// Configuration thresholds for LLM output-logit Shannon entropy & overflow forensics.
#[derive(Debug, Clone, Copy)]
pub struct LogitEntropyConfig {
    /// Absolute logit magnitude beyond which `exp(logit)` approaches `f32` overflow (`exp(88.7)`).
    pub overflow_logit_threshold: f64,
    /// Normalized entropy (`H / ln(V)`) below which a position is flagged as collapsed.
    pub low_entropy_ratio_threshold: f64,
    /// Normalized entropy (`H / ln(V)`) above which a position is flagged as near-uniform.
    pub high_entropy_ratio_threshold: f64,
}

impl Default for LogitEntropyConfig {
    fn default() -> Self {
        Self {
            overflow_logit_threshold: 80.0,
            low_entropy_ratio_threshold: 0.02,
            high_entropy_ratio_threshold: 0.98,
        }
    }
}

impl LogitEntropyConfig {
    pub fn validate(&self) -> InspectResult<()> {
        if !self.overflow_logit_threshold.is_finite() || self.overflow_logit_threshold <= 0.0 {
            return Err(InspectError::InvalidArgument(
                "overflow_logit_threshold must be finite and > 0",
            ));
        }
        if !self.low_entropy_ratio_threshold.is_finite()
            || !self.high_entropy_ratio_threshold.is_finite()
            || self.low_entropy_ratio_threshold < 0.0
            || self.high_entropy_ratio_threshold > 1.0
            || self.low_entropy_ratio_threshold >= self.high_entropy_ratio_threshold
        {
            return Err(InspectError::InvalidArgument(
                "entropy ratio thresholds must satisfy 0 <= low < high <= 1",
            ));
        }
        Ok(())
    }
}

/// Exact LLM output-distribution forensics computed over logits `[..., V]` via stable log-sum-exp.
#[derive(Debug, Clone, Copy)]
pub struct LogitEntropyForensics {
    pub mean_entropy_nats: f64,
    pub min_entropy_nats: f64,
    pub max_entropy_nats: f64,
    pub normalized_entropy: f64,
    pub perplexity: f64,
    pub mean_top1_prob: f64,
    pub mean_top1_top2_margin: f64,
    pub max_abs_logit: f64,
    pub z_loss_mean: f64,
    pub non_finite_count: u64,
    pub overflow_risk_positions: u64,
    pub low_entropy_positions: u64,
    pub high_entropy_positions: u64,
    pub num_positions: u64,
    pub vocab_size: u64,
}

impl LogitEntropyForensics {
    /// Returns `true` if any `NaN`/`±Inf`, overflow risk, or entropy collapse/uniform anomaly occurred.
    #[inline]
    pub const fn has_alerts(&self) -> bool {
        self.non_finite_count > 0
            || self.overflow_risk_positions > 0
            || self.low_entropy_positions > 0
            || self.high_entropy_positions > 0
    }

    /// Appends structured `Critical` / `Warn` diagnostic alerts for detected anomalies.
    pub fn append_findings(
        &self,
        report: &mut crate::telemetry_reports::InspectReport,
        path_id: u32,
        layer_name: &str,
        cfg: &LogitEntropyConfig,
    ) {
        use crate::telemetry_reports::SeverityLevel;
        if self.non_finite_count > 0 {
            report.push_finding(
                SeverityLevel::Critical,
                "logit_non_finite",
                path_id,
                format!(
                    "LLM logits '{}' contain {} non-finite value(s) (NaN/Inf)",
                    layer_name, self.non_finite_count
                ),
            );
        }
        if self.overflow_risk_positions > 0 {
            report.push_finding(
                SeverityLevel::Warn,
                "logit_overflow_risk",
                path_id,
                format!(
                    "LLM logits '{}' overflow risk: {}/{} positions exceed |logit|>{:.1} (max_abs={:.3e})",
                    layer_name,
                    self.overflow_risk_positions,
                    self.num_positions,
                    cfg.overflow_logit_threshold,
                    self.max_abs_logit
                ),
            );
        }
        if self.low_entropy_positions > 0 {
            report.push_finding(
                SeverityLevel::Warn,
                "logit_entropy_collapse",
                path_id,
                format!(
                    "LLM logits '{}' entropy collapse: {}/{} positions below norm_H<{:.3} (mean_norm_H={:.4})",
                    layer_name,
                    self.low_entropy_positions,
                    self.num_positions,
                    cfg.low_entropy_ratio_threshold,
                    self.normalized_entropy
                ),
            );
        }
        if self.high_entropy_positions > 0 {
            report.push_finding(
                SeverityLevel::Warn,
                "logit_entropy_uniform",
                path_id,
                format!(
                    "LLM logits '{}' near-uniform entropy: {}/{} positions above norm_H>{:.3} (mean_norm_H={:.4})",
                    layer_name,
                    self.high_entropy_positions,
                    self.num_positions,
                    cfg.high_entropy_ratio_threshold,
                    self.normalized_entropy
                ),
            );
        }
    }
}

/// Computes exact Shannon entropy, normalized entropy, distribution perplexity, top-1 probability,
/// top-1/top-2 margin, z-loss mean, and `NaN`/`±Inf`/overflow alerts over logits `[..., vocab_size]`.
///
/// Uses shifted log-sum-exp so extreme finite logits never overflow `exp`. Never aborts on `NaN`/`±Inf`:
/// instead counts them in `non_finite_count` and excludes affected rows from finite entropy averages.
pub fn analyze_logit_entropy(
    ctx: &ComputeContext,
    logits: &Tensor,
    cfg: LogitEntropyConfig,
) -> InspectResult<LogitEntropyForensics> {
    cfg.validate()?;
    let shp = logits.shape();
    if shp.is_empty() {
        return Err(InspectError::InvalidArgument(
            "analyze_logit_entropy expects rank >= 1 tensor [..., vocab_size]",
        ));
    }
    let vocab = shp[shp.len() - 1];
    if vocab == 0 {
        return Err(InspectError::InvalidArgument(
            "analyze_logit_entropy expects vocab_size >= 1",
        ));
    }
    let v = logits.to_f64_vec(ctx)?;
    if v.is_empty() {
        return Err(InspectError::EmptyObservation("logits tensor is empty"));
    }
    let num_pos = v.len() / vocab;
    let ln_v = if vocab > 1 { (vocab as f64).ln() } else { 0.0 };

    let mut non_finite_count = 0u64;
    let mut overflow_risk_positions = 0u64;
    let mut low_entropy_positions = 0u64;
    let mut high_entropy_positions = 0u64;
    let mut valid_pos = 0u64;

    let mut sum_ent = 0.0f64;
    let mut min_ent = f64::INFINITY;
    let mut max_ent = f64::NEG_INFINITY;
    let mut sum_top1_prob = 0.0f64;
    let mut sum_margin = 0.0f64;
    let mut global_max_abs = 0.0f64;
    let mut sum_z_loss = 0.0f64;

    for row_idx in 0..num_pos {
        let row = &v[row_idx * vocab..(row_idx + 1) * vocab];
        let mut row_non_finite = 0u64;
        let mut row_max = f64::NEG_INFINITY;
        let mut row_second = f64::NEG_INFINITY;
        let mut row_max_abs = 0.0f64;

        for &x in row {
            if !x.is_finite() {
                row_non_finite += 1;
                continue;
            }
            let ax = x.abs();
            if ax > row_max_abs {
                row_max_abs = ax;
            }
            if x >= row_max {
                row_second = row_max;
                row_max = x;
            } else if x > row_second {
                row_second = x;
            }
        }

        non_finite_count += row_non_finite;
        if row_max_abs > global_max_abs {
            global_max_abs = row_max_abs;
        }
        if row_max_abs > cfg.overflow_logit_threshold {
            overflow_risk_positions += 1;
        }
        if row_non_finite > 0 {
            continue;
        }

        // Stable shifted log-sum-exp: log(sum exp(x - row_max)) + row_max
        let mut sum_exp = 0.0f64;
        let mut sum_x_exp = 0.0f64;
        for &x in row {
            let e = (x - row_max).exp();
            sum_exp += e;
            sum_x_exp += (x - row_max) * e;
        }
        let log_sum_exp_shift = sum_exp.ln();
        let lse = row_max + log_sum_exp_shift;
        // Exact Shannon entropy H = log(Z) - E_p[x - row_max]
        let ent = (log_sum_exp_shift - (sum_x_exp / sum_exp)).max(0.0);
        let top1_prob = (1.0 / sum_exp).clamp(0.0, 1.0);
        let margin = if vocab > 1 { row_max - row_second } else { 0.0 };

        valid_pos += 1;
        sum_ent += ent;
        if ent < min_ent {
            min_ent = ent;
        }
        if ent > max_ent {
            max_ent = ent;
        }
        sum_top1_prob += top1_prob;
        sum_margin += margin;
        sum_z_loss += lse * lse;

        if ln_v > 0.0 {
            let norm_h = (ent / ln_v).clamp(0.0, 1.0);
            if norm_h < cfg.low_entropy_ratio_threshold {
                low_entropy_positions += 1;
            }
            if norm_h > cfg.high_entropy_ratio_threshold {
                high_entropy_positions += 1;
            }
        }
    }

    let (mean_ent, min_e, max_e, norm_ent, ppl, mean_top1, mean_margin, z_loss_mean) =
        if valid_pos > 0 {
            let inv = 1.0 / (valid_pos as f64);
            let me = sum_ent * inv;
            let ne = if ln_v > 0.0 { (me / ln_v).clamp(0.0, 1.0) } else { 0.0 };
            (
                me,
                min_ent,
                max_ent,
                ne,
                me.min(80.0).exp(),
                sum_top1_prob * inv,
                sum_margin * inv,
                sum_z_loss * inv,
            )
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        };

    Ok(LogitEntropyForensics {
        mean_entropy_nats: mean_ent,
        min_entropy_nats: min_e,
        max_entropy_nats: max_e,
        normalized_entropy: norm_ent,
        perplexity: ppl,
        mean_top1_prob: mean_top1,
        mean_top1_top2_margin: mean_margin,
        max_abs_logit: global_max_abs,
        z_loss_mean,
        non_finite_count,
        overflow_risk_positions,
        low_entropy_positions,
        high_entropy_positions,
        num_positions: num_pos as u64,
        vocab_size: vocab as u64,
    })
}

#[cfg(test)]
mod logit_entropy_tests {
    use super::*;
    use crate::telemetry_reports::{InspectReport, SeverityLevel};

    #[test]
    fn logit_entropy_uniform_and_collapse_and_nonfinite() {
        let ctx = ComputeContext::cpu(1).unwrap();
        let cfg = LogitEntropyConfig::default();

        // 1. Uniform logits [2, 4] -> normalized_entropy == 1.0, perplexity == 4.0
        let uni = Tensor::from_f32(&ctx, &[2, 4], &[0.0; 8]).unwrap();
        let rep_u = analyze_logit_entropy(&ctx, &uni, cfg).unwrap();
        assert!((rep_u.normalized_entropy - 1.0).abs() < 1e-9);
        assert!((rep_u.perplexity - 4.0).abs() < 1e-9);
        assert_eq!(rep_u.high_entropy_positions, 2);
        assert_eq!(rep_u.non_finite_count, 0);
        assert_eq!(rep_u.overflow_risk_positions, 0);
        assert!(rep_u.has_alerts());

        // 2. Peaked/overflow logits [1, 4] -> overflow_risk == 1, low_entropy == 1, margin == 100
        let peaked = Tensor::from_f32(&ctx, &[1, 4], &[100.0, 0.0, 0.0, 0.0]).unwrap();
        let rep_p = analyze_logit_entropy(&ctx, &peaked, cfg).unwrap();
        assert_eq!(rep_p.overflow_risk_positions, 1);
        assert_eq!(rep_p.low_entropy_positions, 1);
        assert!((rep_p.mean_top1_prob - 1.0).abs() < 1e-9);
        assert!((rep_p.mean_top1_top2_margin - 100.0).abs() < 1e-6);
        assert!((rep_p.max_abs_logit - 100.0).abs() < 1e-6);
        assert!(rep_p.z_loss_mean > 9000.0);

        // 3. Non-finite logits [2, 3]: row 0 has NaN/+Inf/-Inf, row 1 is finite
        let nf = Tensor::from_f32(
            &ctx,
            &[2, 3],
            &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, 0.0, 0.0],
        )
        .unwrap();
        let rep_nf = analyze_logit_entropy(&ctx, &nf, cfg).unwrap();
        assert_eq!(rep_nf.non_finite_count, 3);
        assert_eq!(rep_nf.num_positions, 2);
        assert!((rep_nf.normalized_entropy - 1.0).abs() < 1e-9);
        assert!(rep_nf.has_alerts());

        let mut report = InspectReport::new(7);
        rep_nf.append_findings(&mut report, 42, "lm_head", &cfg);
        assert!(report.has_critical());
        assert!(report.count_by_severity(SeverityLevel::Critical) >= 1);
        let msg = report.format_warnings(SeverityLevel::Warn);
        assert!(msg.contains("[SYNOP CRITICAL] step=7 cat=logit_non_finite path=42:"));
        assert!(msg.contains("3 non-finite value(s)"));

        // 4. Warning helpers
        report.push_non_finite_warning(9, "grad_w", 2, 1);
        report.push_overflow_warning(10, "fp8_act", 600.0, 448.0);
        let mut seen = Vec::new();
        let count = report.emit_findings_to_callback(SeverityLevel::Warn, |sev, line| {
            seen.push((sev, line.to_string()));
        });
        assert_eq!(count, seen.len());
        assert!(seen.iter().any(|(_, l)| l.contains("cat=non_finite_detected")));
        assert!(seen.iter().any(|(_, l)| l.contains("cat=overflow_risk")));
    }
}
