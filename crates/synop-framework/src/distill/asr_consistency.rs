//! Offline-to-Streaming Unified ASR Consistency Distillation (`OfflineStreamingConsistencyTrainer`).
//!
//! Inspired by NVIDIA Unified Streaming/Offline ASR and Alibaba Uni-ASR:
//! distills full-context offline ASR teacher frame/token logits into low-latency
//! streaming chunked student logits using temperature-scaled divergence
//! (`OpdDivergenceKind`: Forward KL, Reverse KL, Generalized JSD, Skew KL) plus
//! optional frame-aligned CE/CTC supervision (`ce_weight`), while tracking
//! offline-vs-streaming top-1 agreement and exact analytical `d_student_logits`.
//!
//! Pure non-RL audio distillation — belongs strictly under `crate::distill`.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap};
use crate::core::numeric::{ensure_finite_f64, ensure_finite_f64_slice, ensure_finite_metrics};
use crate::distill::losses::OpdDivergenceKind;

/// Configuration for [`OfflineStreamingConsistencyTrainer`].
#[derive(Debug, Clone, PartialEq)]
pub struct AsrConsistencyConfig {
    /// Softmax temperature `T > 0` for offline-to-streaming distillation (with Hinton `T^2` scaling).
    pub temperature: f64,
    /// Divergence family between offline teacher and streaming student distributions.
    pub divergence: OpdDivergenceKind,
    /// Weight on temperature-scaled offline-vs-streaming divergence loss (`>= 0.0`).
    pub distill_weight: f64,
    /// Weight on optional frame-level CE/CTC target supervision (`>= 0.0`).
    pub ce_weight: f64,
    /// Streaming chunk latency metadata in milliseconds (`> 0.0`).
    pub streaming_chunk_ms: f64,
    /// Optional CTC blank token index for tracking non-blank top-1 agreement.
    pub blank_token_id: Option<usize>,
}

impl Default for AsrConsistencyConfig {
    fn default() -> Self {
        Self {
            temperature: 2.0,
            divergence: OpdDivergenceKind::ForwardKl,
            distill_weight: 1.0,
            ce_weight: 0.5,
            streaming_chunk_ms: 160.0,
            blank_token_id: None,
        }
    }
}

impl AsrConsistencyConfig {
    /// Sets the softmax distillation temperature `T > 0`.
    pub fn with_temperature(mut self, temperature: f64) -> Self {
        self.temperature = temperature;
        self
    }

    /// Sets the divergence family (`ForwardKl`, `ReverseKl`, `GeneralizedJsd`, `SkewKl`).
    pub fn with_divergence(mut self, divergence: OpdDivergenceKind) -> Self {
        self.divergence = divergence;
        self
    }

    /// Sets the offline-to-streaming distillation weight (`>= 0.0`).
    pub fn with_distill_weight(mut self, distill_weight: f64) -> Self {
        self.distill_weight = distill_weight;
        self
    }

    /// Sets the CE/CTC target supervision weight (`>= 0.0`).
    pub fn with_ce_weight(mut self, ce_weight: f64) -> Self {
        self.ce_weight = ce_weight;
        self
    }

    /// Sets streaming chunk latency metadata in milliseconds (`> 0.0`).
    pub fn with_streaming_chunk_ms(mut self, streaming_chunk_ms: f64) -> Self {
        self.streaming_chunk_ms = streaming_chunk_ms;
        self
    }

    /// Sets the optional CTC blank token ID for non-blank top-1 agreement telemetry.
    pub fn with_blank_token_id(mut self, blank_token_id: usize) -> Self {
        self.blank_token_id = Some(blank_token_id);
        self
    }

    /// Validates all configuration invariants.
    pub fn validate(&self) -> FrameworkResult<()> {
        ensure_finite_f64("AsrConsistencyConfig::temperature", self.temperature)?;
        if self.temperature <= 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "AsrConsistencyConfig::temperature must be > 0, got {}",
                self.temperature
            )));
        }
        ensure_finite_f64("AsrConsistencyConfig::distill_weight", self.distill_weight)?;
        if self.distill_weight < 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "AsrConsistencyConfig::distill_weight must be >= 0, got {}",
                self.distill_weight
            )));
        }
        ensure_finite_f64("AsrConsistencyConfig::ce_weight", self.ce_weight)?;
        if self.ce_weight < 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "AsrConsistencyConfig::ce_weight must be >= 0, got {}",
                self.ce_weight
            )));
        }
        ensure_finite_f64(
            "AsrConsistencyConfig::streaming_chunk_ms",
            self.streaming_chunk_ms,
        )?;
        if self.streaming_chunk_ms <= 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "AsrConsistencyConfig::streaming_chunk_ms must be > 0, got {}",
                self.streaming_chunk_ms
            )));
        }
        match self.divergence {
            OpdDivergenceKind::ForwardKl | OpdDivergenceKind::ReverseKl => {}
            OpdDivergenceKind::GeneralizedJsd { beta } => {
                ensure_finite_f64("AsrConsistencyConfig::jsd_beta", beta)?;
                if beta <= 0.0 || beta >= 1.0 {
                    return Err(FrameworkError::InvalidConfig(format!(
                        "GeneralizedJsd beta must be in (0, 1), got {beta}"
                    )));
                }
            }
            OpdDivergenceKind::SkewKl { alpha } => {
                ensure_finite_f64("AsrConsistencyConfig::skew_alpha", alpha)?;
                if !(0.0..1.0).contains(&alpha) {
                    return Err(FrameworkError::InvalidConfig(format!(
                        "SkewKl alpha must be in [0, 1), got {alpha}"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Output of a multi-frame offline-to-streaming ASR consistency distillation step.
#[derive(Debug, Clone, PartialEq)]
pub struct AsrConsistencyStepOutput {
    /// Number of active (unmasked) frames evaluated.
    pub active_frames: usize,
    /// Mean temperature-scaled offline-vs-streaming divergence across active frames.
    pub distill_loss: f64,
    /// Mean unscaled CE/CTC target loss across labeled active frames (`0.0` if no targets).
    pub ce_loss: f64,
    /// Weighted total loss: `distill_weight * distill_loss + ce_weight * ce_loss`.
    pub total_loss: f64,
    /// Per-frame temperature-scaled divergence (`0.0` for masked frames).
    pub per_frame_divergence: Vec<f64>,
    /// Fraction of active frames where streaming top-1 token equals offline teacher top-1 token.
    pub top1_agreement: f64,
    /// Fraction of non-blank active frames where streaming top-1 matches offline top-1
    /// (`None` if `blank_token_id` is unset or no non-blank teacher frames are present).
    pub non_blank_top1_agreement: Option<f64>,
    /// Exact analytical gradient `d(total_loss) / d(streaming_logits[frame][vocab])`.
    pub d_student_logits: Vec<Vec<f64>>,
    /// Structured scalar metrics emitted for this step.
    pub metrics: MetricMap,
}

#[inline]
fn log_add_exp(a: f64, b: f64) -> f64 {
    let hi = a.max(b);
    let lo = a.min(b);
    hi + (lo - hi).exp().ln_1p()
}

fn log_softmax_and_probs(logits: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let max_u = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum_exp = 0.0;
    for &u in logits {
        sum_exp += (u - max_u).exp();
    }
    let log_z = max_u + sum_exp.ln();
    let mut log_probs = Vec::with_capacity(logits.len());
    let mut probs = Vec::with_capacity(logits.len());
    for &u in logits {
        let lp = u - log_z;
        log_probs.push(lp);
        probs.push(lp.exp());
    }
    (log_probs, probs)
}

#[inline]
fn argmax_slice(xs: &[f64]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = xs[0];
    for (i, &v) in xs.iter().enumerate().skip(1) {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx
}

fn divergence_and_grad_u(
    log_p: &[f64],
    p: &[f64],
    log_q: &[f64],
    q: &[f64],
    kind: OpdDivergenceKind,
) -> (f64, Vec<f64>) {
    let v = p.len();
    match kind {
        OpdDivergenceKind::ForwardKl => {
            let mut kl = 0.0;
            let mut grad_u = Vec::with_capacity(v);
            for i in 0..v {
                if q[i] > 0.0 {
                    kl += q[i] * (log_q[i] - log_p[i]);
                }
                grad_u.push(p[i] - q[i]);
            }
            (kl.max(0.0), grad_u)
        }
        OpdDivergenceKind::ReverseKl => {
            let mut rkl_raw = 0.0;
            for i in 0..v {
                if p[i] > 0.0 {
                    rkl_raw += p[i] * (log_p[i] - log_q[i]);
                }
            }
            let grad_u = (0..v)
                .map(|i| p[i] * ((log_p[i] - log_q[i]) - rkl_raw))
                .collect();
            (rkl_raw.max(0.0), grad_u)
        }
        OpdDivergenceKind::GeneralizedJsd { beta } => {
            let one_minus_beta = 1.0 - beta;
            let ln_beta = beta.ln();
            let ln_one_minus_beta = one_minus_beta.ln();

            let mut log_m = Vec::with_capacity(v);
            let mut kl_q_m = 0.0;
            let mut kl_p_m = 0.0;
            for i in 0..v {
                let lmi = log_add_exp(ln_beta + log_q[i], ln_one_minus_beta + log_p[i]);
                log_m.push(lmi);
                if q[i] > 0.0 {
                    kl_q_m += q[i] * (log_q[i] - lmi);
                }
                if p[i] > 0.0 {
                    kl_p_m += p[i] * (log_p[i] - lmi);
                }
            }
            let jsd = (beta * kl_q_m + one_minus_beta * kl_p_m).max(0.0);
            let grad_u = (0..v)
                .map(|i| one_minus_beta * p[i] * ((log_p[i] - log_m[i]) - kl_p_m))
                .collect();
            (jsd, grad_u)
        }
        OpdDivergenceKind::SkewKl { alpha } => {
            if alpha == 0.0 {
                return divergence_and_grad_u(log_p, p, log_q, q, OpdDivergenceKind::ReverseKl);
            }
            let ln_alpha = alpha.ln();
            let ln_one_minus_alpha = (1.0 - alpha).ln();

            let mut g = Vec::with_capacity(v);
            let mut loss_raw = 0.0;
            let mut dot_pg = 0.0;
            for i in 0..v {
                let lmi = log_add_exp(ln_alpha + log_p[i], ln_one_minus_alpha + log_q[i]);
                let diff = log_p[i] - lmi;
                let ratio = (ln_alpha + log_p[i] - lmi).exp();
                let gi = diff - ratio;
                g.push(gi);
                if p[i] > 0.0 {
                    loss_raw += p[i] * diff;
                    dot_pg += p[i] * gi;
                }
            }
            let grad_u = (0..v).map(|i| p[i] * (g[i] - dot_pg)).collect();
            (loss_raw.max(0.0), grad_u)
        }
    }
}

/// Evaluates offline-to-streaming ASR consistency distillation over a frame sequence
/// `streaming_logits[T][V]` vs frozen full-context `offline_logits[T][V]`.
pub fn asr_consistency_sequence_step(
    streaming_logits: &[&[f64]],
    offline_logits: &[&[f64]],
    target_tokens: Option<&[Option<usize>]>,
    frame_mask: Option<&[bool]>,
    cfg: &AsrConsistencyConfig,
) -> FrameworkResult<AsrConsistencyStepOutput> {
    const CTX: &str = "asr_consistency_sequence_step";
    cfg.validate()?;

    let num_frames = streaming_logits.len();
    if num_frames == 0 {
        return Err(FrameworkError::EmptyBatch(CTX));
    }
    if offline_logits.len() != num_frames {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{num_frames} offline_logits frames"),
            actual: format!("{}", offline_logits.len()),
        });
    }
    if let Some(targets) = target_tokens {
        if targets.len() != num_frames {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{num_frames} target_tokens entries"),
                actual: format!("{}", targets.len()),
            });
        }
    }
    if let Some(mask) = frame_mask {
        if mask.len() != num_frames {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{num_frames} frame_mask entries"),
                actual: format!("{}", mask.len()),
            });
        }
    }

    let vocab_size = streaming_logits[0].len();
    if vocab_size == 0 {
        return Err(FrameworkError::EmptyBatch(CTX));
    }
    if let Some(blank_id) = cfg.blank_token_id {
        if blank_id >= vocab_size {
            return Err(FrameworkError::InvalidConfig(format!(
                "{CTX}: blank_token_id {blank_id} out of bounds for vocab size {vocab_size}"
            )));
        }
    }

    for f in 0..num_frames {
        if streaming_logits[f].len() != vocab_size || offline_logits[f].len() != vocab_size {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{vocab_size} logits at frame {f}"),
                actual: format!(
                    "streaming={}, offline={}",
                    streaming_logits[f].len(),
                    offline_logits[f].len()
                ),
            });
        }
        ensure_finite_f64_slice("asr_consistency::streaming_logits", streaming_logits[f])?;
        ensure_finite_f64_slice("asr_consistency::offline_logits", offline_logits[f])?;
        if let Some(targets) = target_tokens {
            if let Some(y) = targets[f] {
                if y >= vocab_size {
                    return Err(FrameworkError::InvalidConfig(format!(
                        "{CTX}: target_token {y} at frame {f} out of bounds for vocab size {vocab_size}"
                    )));
                }
            }
        }
    }

    let active_frames = match frame_mask {
        Some(mask) => mask.iter().filter(|&&m| m).count(),
        None => num_frames,
    };

    if active_frames == 0 {
        let mut metrics = MetricMap::new();
        metrics.insert("asr_consistency/total_loss", 0.0);
        metrics.insert("asr_consistency/distill_loss", 0.0);
        metrics.insert("asr_consistency/ce_loss", 0.0);
        metrics.insert("asr_consistency/top1_agreement", 1.0);
        metrics.insert("asr_consistency/active_frames", 0.0);
        metrics.insert("asr_consistency/streaming_chunk_ms", cfg.streaming_chunk_ms);
        return Ok(AsrConsistencyStepOutput {
            active_frames: 0,
            distill_loss: 0.0,
            ce_loss: 0.0,
            total_loss: 0.0,
            per_frame_divergence: vec![0.0; num_frames],
            top1_agreement: 1.0,
            non_blank_top1_agreement: None,
            d_student_logits: vec![vec![0.0; vocab_size]; num_frames],
            metrics,
        });
    }

    let labeled_active_frames = match target_tokens {
        Some(targets) => (0..num_frames)
            .filter(|&f| frame_mask.is_none_or(|m| m[f]) && targets[f].is_some())
            .count(),
        None => 0,
    };

    let temp = cfg.temperature;
    let inv_temp = 1.0 / temp;
    let temp_sq = ensure_finite_f64("asr_consistency::temp_sq", temp * temp)?;
    let inv_active = 1.0 / (active_frames as f64);
    let inv_labeled = if labeled_active_frames > 0 {
        1.0 / (labeled_active_frames as f64)
    } else {
        0.0
    };

    let mut per_frame_divergence = vec![0.0; num_frames];
    let mut d_student_logits = vec![vec![0.0; vocab_size]; num_frames];
    let mut distill_acc = 0.0;
    let mut ce_acc = 0.0;
    let mut top1_matches = 0usize;
    let mut non_blank_total = 0usize;
    let mut non_blank_matches = 0usize;

    for f in 0..num_frames {
        if frame_mask.is_some_and(|m| !m[f]) {
            continue;
        }
        let z_s = streaming_logits[f];
        let z_t = offline_logits[f];

        let scaled_s: Vec<f64> = z_s.iter().map(|&z| z * inv_temp).collect();
        let scaled_t: Vec<f64> = z_t.iter().map(|&z| z * inv_temp).collect();
        ensure_finite_f64_slice("asr_consistency::scaled_streaming", &scaled_s)?;
        ensure_finite_f64_slice("asr_consistency::scaled_offline", &scaled_t)?;

        let (log_p_s_t, p_s_t) = log_softmax_and_probs(&scaled_s);
        let (log_p_t_t, p_t_t) = log_softmax_and_probs(&scaled_t);

        let (raw_div, grad_u_div) =
            divergence_and_grad_u(&log_p_s_t, &p_s_t, &log_p_t_t, &p_t_t, cfg.divergence);
        let frame_div = ensure_finite_f64("asr_consistency::frame_div", temp_sq * raw_div)?;
        per_frame_divergence[f] = frame_div;
        distill_acc += frame_div;

        if cfg.distill_weight > 0.0 {
            let scale = cfg.distill_weight * temp * inv_active;
            for (dst, &gu) in d_student_logits[f].iter_mut().zip(grad_u_div.iter()) {
                *dst += scale * gu;
            }
        }

        if let Some(y) = target_tokens.and_then(|ts| ts[f]) {
            let (log_p_s_1, p_s_1) = if (temp - 1.0).abs() == 0.0 {
                (log_p_s_t, p_s_t)
            } else {
                log_softmax_and_probs(z_s)
            };
            let frame_ce = ensure_finite_f64("asr_consistency::frame_ce", -log_p_s_1[y])?;
            ce_acc += frame_ce;
            if cfg.ce_weight > 0.0 {
                let ce_scale = cfg.ce_weight * inv_labeled;
                for (v_idx, dst) in d_student_logits[f].iter_mut().enumerate() {
                    let ind = if v_idx == y { 1.0 } else { 0.0 };
                    *dst += ce_scale * (p_s_1[v_idx] - ind);
                }
            }
        }

        ensure_finite_f64_slice("asr_consistency::d_student_logits", &d_student_logits[f])?;

        let s_top1 = argmax_slice(z_s);
        let t_top1 = argmax_slice(z_t);
        if s_top1 == t_top1 {
            top1_matches += 1;
        }
        if let Some(blank_id) = cfg.blank_token_id {
            if t_top1 != blank_id {
                non_blank_total += 1;
                if s_top1 == t_top1 {
                    non_blank_matches += 1;
                }
            }
        }
    }

    let distill_loss = ensure_finite_f64("asr_consistency::distill_loss", distill_acc * inv_active)?;
    let ce_loss = ensure_finite_f64("asr_consistency::ce_loss", ce_acc * inv_labeled)?;
    let total_loss = ensure_finite_f64(
        "asr_consistency::total_loss",
        cfg.distill_weight * distill_loss + cfg.ce_weight * ce_loss,
    )?;
    let top1_agreement = ensure_finite_f64(
        "asr_consistency::top1_agreement",
        (top1_matches as f64) * inv_active,
    )?;
    let non_blank_top1_agreement = if non_blank_total > 0 {
        Some((non_blank_matches as f64) / (non_blank_total as f64))
    } else {
        None
    };

    let mut metrics = MetricMap::new();
    metrics.insert("asr_consistency/total_loss", total_loss);
    metrics.insert("asr_consistency/distill_loss", distill_loss);
    metrics.insert("asr_consistency/ce_loss", ce_loss);
    metrics.insert("asr_consistency/top1_agreement", top1_agreement);
    metrics.insert("asr_consistency/active_frames", active_frames as f64);
    metrics.insert("asr_consistency/streaming_chunk_ms", cfg.streaming_chunk_ms);
    if let Some(nb) = non_blank_top1_agreement {
        metrics.insert("asr_consistency/non_blank_top1_agreement", nb);
    }
    ensure_finite_metrics(CTX, &metrics)?;

    Ok(AsrConsistencyStepOutput {
        active_frames,
        distill_loss,
        ce_loss,
        total_loss,
        per_frame_divergence,
        top1_agreement,
        non_blank_top1_agreement,
        d_student_logits,
        metrics,
    })
}

/// Convenience single-frame wrapper around [`asr_consistency_sequence_step`].
pub fn asr_consistency_frame_step(
    streaming_logits: &[f64],
    offline_logits: &[f64],
    target_token: Option<usize>,
    cfg: &AsrConsistencyConfig,
) -> FrameworkResult<AsrConsistencyStepOutput> {
    let s = [streaming_logits];
    let t = [offline_logits];
    let targets = [target_token];
    asr_consistency_sequence_step(
        &s,
        &t,
        if target_token.is_some() {
            Some(&targets)
        } else {
            None
        },
        None,
        cfg,
    )
}

/// Stateful offline-to-streaming ASR consistency distillation trainer tracking
/// running losses, offline-vs-streaming top-1 agreement, and lifecycle callbacks.
pub struct OfflineStreamingConsistencyTrainer {
    cfg: AsrConsistencyConfig,
    callbacks: CallbackChain,
    total_steps: usize,
    total_active_frames: usize,
    mean_loss: f64,
    mean_distill_loss: f64,
    mean_ce_loss: f64,
    mean_top1_agreement: f64,
    last_total_loss: f64,
}

impl OfflineStreamingConsistencyTrainer {
    /// Creates a new [`OfflineStreamingConsistencyTrainer`] after validating `cfg`.
    pub fn new(cfg: AsrConsistencyConfig) -> FrameworkResult<Self> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            callbacks: CallbackChain::new(),
            total_steps: 0,
            total_active_frames: 0,
            mean_loss: 0.0,
            mean_distill_loss: 0.0,
            mean_ce_loss: 0.0,
            mean_top1_agreement: 0.0,
            last_total_loss: 0.0,
        })
    }

    /// Attaches a lifecycle callback receiving `TrainEvent::StepEnd` metrics.
    pub fn with_callback(mut self, cb: Arc<dyn Callback>) -> Self {
        self.callbacks.push(cb);
        self
    }

    /// Returns the active configuration.
    pub fn config(&self) -> &AsrConsistencyConfig {
        &self.cfg
    }

    /// Total number of completed steps.
    pub fn total_steps(&self) -> usize {
        self.total_steps
    }

    /// Cumulative active audio frames distilled across all steps.
    pub fn total_active_frames(&self) -> usize {
        self.total_active_frames
    }

    /// Running mean total loss across steps.
    pub fn mean_loss(&self) -> f64 {
        self.mean_loss
    }

    /// Running mean offline-vs-streaming divergence loss across steps.
    pub fn mean_distill_loss(&self) -> f64 {
        self.mean_distill_loss
    }

    /// Running mean CE/CTC supervision loss across steps.
    pub fn mean_ce_loss(&self) -> f64 {
        self.mean_ce_loss
    }

    /// Running mean offline-vs-streaming top-1 agreement across steps (`in [0, 1]`).
    pub fn mean_top1_agreement(&self) -> f64 {
        self.mean_top1_agreement
    }

    /// Total loss recorded on the most recent step.
    pub fn last_total_loss(&self) -> f64 {
        self.last_total_loss
    }

    /// Resets running telemetry accumulators without changing configuration or callbacks.
    pub fn reset_telemetry(&mut self) {
        self.total_steps = 0;
        self.total_active_frames = 0;
        self.mean_loss = 0.0;
        self.mean_distill_loss = 0.0;
        self.mean_ce_loss = 0.0;
        self.mean_top1_agreement = 0.0;
        self.last_total_loss = 0.0;
    }

    /// Executes one multi-frame offline-to-streaming ASR consistency distillation step.
    pub fn step_sequence(
        &mut self,
        streaming_logits: &[&[f64]],
        offline_logits: &[&[f64]],
        target_tokens: Option<&[Option<usize>]>,
        frame_mask: Option<&[bool]>,
    ) -> FrameworkResult<AsrConsistencyStepOutput> {
        let out = asr_consistency_sequence_step(
            streaming_logits,
            offline_logits,
            target_tokens,
            frame_mask,
            &self.cfg,
        )?;

        let next_step = self.total_steps + 1;
        let _ = self.callbacks.emit(TrainEvent::StepEnd {
            step: next_step,
            metrics: &out.metrics,
        })?;

        self.total_steps = next_step;
        self.total_active_frames += out.active_frames;
        let inv_steps = 1.0 / (self.total_steps as f64);
        self.mean_loss += (out.total_loss - self.mean_loss) * inv_steps;
        self.mean_distill_loss += (out.distill_loss - self.mean_distill_loss) * inv_steps;
        self.mean_ce_loss += (out.ce_loss - self.mean_ce_loss) * inv_steps;
        self.mean_top1_agreement += (out.top1_agreement - self.mean_top1_agreement) * inv_steps;
        self.last_total_loss = out.total_loss;

        Ok(out)
    }

    /// Executes one single-frame offline-to-streaming ASR consistency distillation step.
    pub fn step_frame(
        &mut self,
        streaming_logits: &[f64],
        offline_logits: &[f64],
        target_token: Option<usize>,
    ) -> FrameworkResult<AsrConsistencyStepOutput> {
        let s = [streaming_logits];
        let t = [offline_logits];
        let targets = [target_token];
        self.step_sequence(
            &s,
            &t,
            if target_token.is_some() {
                Some(&targets)
            } else {
                None
            },
            None,
        )
    }
}
