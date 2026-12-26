//! Model-Agnostic Elastic Depth Distillation (`DepthDistillationTrainer`).
//!
//! Trains looped / elastic-depth sequence models to align shallower-loop output
//! distributions with deeper-loop predictions while preserving top-depth behavior via an
//! optional frozen reference anchor. Works with any looped transformer or recurrent-depth
//! backbone without model-specific assumptions.
//!
//! ## Distillation Modes ([`DepthDistillationMode`])
//! - [`DepthDistillationMode::Ladder`]: depth ladder `k <- k + 1` for every shallower
//!   depth `k in 1..max_loops`, while depth `max_loops` is anchored against an optional
//!   frozen reference policy (`anchor_kl_weight`).
//! - [`DepthDistillationMode::TopTeacher`]: every shallower depth `k in 1..max_loops`
//!   distills directly from the deepest loop `max_loops`.
//!
//! ## Exact Objectives & Analytical Gradients
//! For student logits `z_S`, frozen teacher logits `z_T`, optional frozen anchor logits
//! `z_A`, optional ground-truth token `y`, and distillation temperature `T > 0`:
//! - `kl_loss = T^2 * D(p_T^{(T)}, p_S^{(T)})` supporting all [`OpdDivergenceKind`]
//!   variants (`ForwardKl`, `ReverseKl`, `GeneralizedJsd { beta }`, `SkewKl { alpha }`)
//! - `ce_loss = -log p_S^{(1)}(y)` when `target_token` is provided
//! - `anchor_kl_loss = KL(p_A^{(1)} || p_S^{(1)})` when `anchor_logits` is provided
//! - `total_loss = kl_weight * kl_loss + ce_weight * ce_loss + anchor_kl_weight * anchor_kl_loss`
//! - `d_student_logits = d(total_loss) / d(z_S)` computed analytically in `f64`
//! - `self_spec_accept_prob = sum_v min(p_T^{(1)}(v), p_S^{(1)}(v)) in [0, 1]`, the exact
//!   theoretical 1-token self-speculative acceptance probability for `loop_draft`.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap};
use crate::core::numeric::{ensure_finite_f64, ensure_finite_f64_slice, ensure_finite_metrics};
use crate::distill::losses::OpdDivergenceKind;

/// Distillation topology across depths `1..=max_loops`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DepthDistillationMode {
    /// Each shallower depth `k in 1..max_loops` distills from its immediate deeper
    /// neighbor `k + 1` (depth ladder `k <- k + 1`), while depth `max_loops` is
    /// regularized against an optional frozen reference anchor.
    #[default]
    Ladder,
    /// Every shallower depth `k in 1..max_loops` distills directly from the deepest
    /// loop `max_loops`.
    TopTeacher,
}

/// Configuration for model-agnostic elastic depth distillation.
#[derive(Debug, Clone, PartialEq)]
pub struct DepthDistillationConfig {
    /// Maximum number of recurrent/elastic loops `K_max >= 2`.
    pub max_loops: usize,
    /// Softmax temperature `T > 0` applied to student and teacher logits in `kl_loss`
    /// (with Hinton `T^2` loss scaling).
    pub temperature: f64,
    /// Depth pairing schedule (`Ladder` or `TopTeacher`).
    pub mode: DepthDistillationMode,
    /// Divergence family between teacher and student temperature-scaled distributions.
    /// Symmetric Jensen-Shannon divergence corresponds to
    /// `OpdDivergenceKind::GeneralizedJsd { beta: 0.5 }`.
    pub divergence: OpdDivergenceKind,
    /// Weight on temperature-scaled distillation divergence `kl_loss` (`>= 0`).
    pub kl_weight: f64,
    /// Weight on optional unscaled ground-truth cross-entropy `ce_loss` (`>= 0`).
    pub ce_weight: f64,
    /// Weight on optional unscaled Forward-KL anchor regularization `KL(p_anchor || p_student)` (`>= 0`).
    pub anchor_kl_weight: f64,
}

impl Default for DepthDistillationConfig {
    fn default() -> Self {
        Self {
            max_loops: 4,
            temperature: 1.0,
            mode: DepthDistillationMode::Ladder,
            divergence: OpdDivergenceKind::ForwardKl,
            kl_weight: 1.0,
            ce_weight: 0.0,
            anchor_kl_weight: 0.05,
        }
    }
}

impl DepthDistillationConfig {
    /// Creates a default config with the specified `max_loops`.
    pub fn with_max_loops(mut self, max_loops: usize) -> Self {
        self.max_loops = max_loops;
        self
    }

    /// Sets the distillation softmax temperature `T > 0`.
    pub fn with_temperature(mut self, temperature: f64) -> Self {
        self.temperature = temperature;
        self
    }

    /// Sets the depth pairing mode (`Ladder` or `TopTeacher`).
    pub fn with_mode(mut self, mode: DepthDistillationMode) -> Self {
        self.mode = mode;
        self
    }

    /// Sets the divergence family.
    pub fn with_divergence(mut self, divergence: OpdDivergenceKind) -> Self {
        self.divergence = divergence;
        self
    }

    /// Sets the distillation divergence weight (`>= 0`).
    pub fn with_kl_weight(mut self, kl_weight: f64) -> Self {
        self.kl_weight = kl_weight;
        self
    }

    /// Sets the ground-truth cross-entropy weight (`>= 0`).
    pub fn with_ce_weight(mut self, ce_weight: f64) -> Self {
        self.ce_weight = ce_weight;
        self
    }

    /// Sets the reference anchor Forward-KL weight (`>= 0`).
    pub fn with_anchor_kl_weight(mut self, anchor_kl_weight: f64) -> Self {
        self.anchor_kl_weight = anchor_kl_weight;
        self
    }

    /// Validates all configuration invariants, rejecting non-finite or out-of-domain fields.
    pub fn validate(&self) -> FrameworkResult<()> {
        if self.max_loops < 2 {
            return Err(FrameworkError::InvalidConfig(format!(
                "DepthDistillationConfig::max_loops must be >= 2, got {}",
                self.max_loops
            )));
        }
        ensure_finite_f64("DepthDistillationConfig::temperature", self.temperature)?;
        if self.temperature <= 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "DepthDistillationConfig::temperature must be > 0, got {}",
                self.temperature
            )));
        }
        ensure_finite_f64("DepthDistillationConfig::kl_weight", self.kl_weight)?;
        if self.kl_weight < 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "DepthDistillationConfig::kl_weight must be >= 0, got {}",
                self.kl_weight
            )));
        }
        ensure_finite_f64("DepthDistillationConfig::ce_weight", self.ce_weight)?;
        if self.ce_weight < 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "DepthDistillationConfig::ce_weight must be >= 0, got {}",
                self.ce_weight
            )));
        }
        ensure_finite_f64(
            "DepthDistillationConfig::anchor_kl_weight",
            self.anchor_kl_weight,
        )?;
        if self.anchor_kl_weight < 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "DepthDistillationConfig::anchor_kl_weight must be >= 0, got {}",
                self.anchor_kl_weight
            )));
        }
        match self.divergence {
            OpdDivergenceKind::ForwardKl | OpdDivergenceKind::ReverseKl => {}
            OpdDivergenceKind::GeneralizedJsd { beta } => {
                ensure_finite_f64("DepthDistillationConfig::jsd_beta", beta)?;
                if beta <= 0.0 || beta >= 1.0 {
                    return Err(FrameworkError::InvalidConfig(format!(
                        "GeneralizedJsd beta must be in (0, 1), got {beta}"
                    )));
                }
            }
            OpdDivergenceKind::SkewKl { alpha } => {
                ensure_finite_f64("DepthDistillationConfig::skew_alpha", alpha)?;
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

/// Output of a single `(student_depth, teacher_depth)` elastic depth distillation evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct DepthDistillationStepOutput {
    /// 1-based student loop depth `k`.
    pub student_depth: usize,
    /// 1-based teacher loop depth (`k + 1` in `Ladder`, `max_loops` in `TopTeacher`).
    pub teacher_depth: usize,
    /// Temperature-scaled divergence `T^2 * D(p_teacher^{(T)}, p_student^{(T)})`.
    pub kl_loss: f64,
    /// Unscaled cross-entropy `-log p_student^{(1)}(target_token)` (`0.0` if `target_token` is `None`).
    pub ce_loss: f64,
    /// Unscaled Forward-KL `KL(p_anchor^{(1)} || p_student^{(1)})` (`0.0` if `anchor_logits` is `None`).
    pub anchor_kl_loss: f64,
    /// Weighted total loss: `kl_weight * kl_loss + ce_weight * ce_loss + anchor_kl_weight * anchor_kl_loss`.
    pub total_loss: f64,
    /// Whether student and teacher share the same top-1 argmax token.
    pub teacher_student_top1_match: bool,
    /// Exact theoretical 1-token self-speculative acceptance probability
    /// `sum_v min(p_teacher(v), p_student(v)) in [0, 1]` for `loop_draft`.
    pub self_spec_accept_prob: f64,
    /// Exact analytical gradient `d(total_loss) / d(student_logits)`.
    pub d_student_logits: Vec<f64>,
}

/// Aggregate report returned by [`DepthDistillationTrainer::step_multi_depth`].
#[derive(Debug, Clone, PartialEq)]
pub struct DepthDistillationBatchReport {
    /// 1-based trainer step index after recording this step.
    pub step: usize,
    /// Per-pair distillation outputs in canonical schedule order (`len == max_loops - 1`).
    pub pair_outputs: Vec<DepthDistillationStepOutput>,
    /// Unscaled Forward-KL `KL(p_anchor || p_{max_loops})` on the deepest loop
    /// (`0.0` if `anchor_top_logits` is `None`).
    pub anchor_kl_loss: f64,
    /// Unscaled cross-entropy `-log p_{max_loops}(target)` on the deepest loop
    /// (`0.0` if `target_token` is `None`).
    pub anchor_ce_loss: f64,
    /// Mean `total_loss` across all scheduled `(student, teacher)` pairs.
    pub mean_pair_loss: f64,
    /// Aggregate total loss: `mean_pair_loss + anchor_kl_weight * anchor_kl_loss + ce_weight * anchor_ce_loss`.
    pub total_loss: f64,
    /// Exact per-depth logit gradients `[max_loops][vocab_size]`:
    /// - indices `0..max_loops - 1`: `d(total_loss) / d(z_k)` with stop-gradient on teacher depths
    /// - index `max_loops - 1`: `d(total_loss) / d(z_{max_loops})` from anchor KL + top-depth CE.
    pub per_depth_grads: Vec<Vec<f64>>,
    /// Mean theoretical 1-token `loop_draft` self-speculative acceptance probability across pairs.
    pub mean_self_spec_accept_prob: f64,
    /// Fraction of scheduled pairs whose student and teacher top-1 tokens match.
    pub top1_match_rate: f64,
    /// Structured scalar metrics map emitted to callbacks.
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

#[inline]
fn forward_kl_from_log_probs(log_q: &[f64], q: &[f64], log_p: &[f64]) -> f64 {
    let mut kl = 0.0;
    for ((&qi, &lqi), &lpi) in q.iter().zip(log_q.iter()).zip(log_p.iter()) {
        if qi > 0.0 {
            kl += qi * (lqi - lpi);
        }
    }
    kl.max(0.0)
}

/// Computes `sum_v min(p_teacher(v), p_student(v))` via the exact simplex identity
/// `1 - 0.5 * sum_v |p_teacher(v) - p_student(v)|`, guaranteeing exact `1.0` when
/// `p_teacher == p_student` and strict membership in `[0.0, 1.0]`.
#[inline]
fn self_speculative_accept_prob(p_teacher: &[f64], p_student: &[f64]) -> f64 {
    let l1_diff: f64 = p_teacher
        .iter()
        .zip(p_student.iter())
        .map(|(&pt, &ps)| (pt - ps).abs())
        .sum();
    (1.0 - 0.5 * l1_diff).clamp(0.0, 1.0)
}

/// Evaluates unscaled divergence `D(p_T, p_S)` and exact analytical gradient
/// `dD / du_S` where `p_S = softmax(u_S)` and `p_T = softmax(u_T)`.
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
            // KL(q || p) = sum_j q_j (log q_j - log p_j)
            // d/du_i = p_i - q_i
            let kl = forward_kl_from_log_probs(log_q, q, log_p);
            let grad_u = p.iter().zip(q.iter()).map(|(&pi, &qi)| pi - qi).collect();
            (kl, grad_u)
        }
        OpdDivergenceKind::ReverseKl => {
            // KL(p || q) = sum_j p_j (log p_j - log q_j)
            // d/du_i = p_i * ((log p_i - log q_i) - KL_raw(p || q))
            let mut rkl_raw = 0.0;
            for ((&pi, &lpi), &lqi) in p.iter().zip(log_p.iter()).zip(log_q.iter()) {
                if pi > 0.0 {
                    rkl_raw += pi * (lpi - lqi);
                }
            }
            let grad_u = p
                .iter()
                .zip(log_p.iter())
                .zip(log_q.iter())
                .map(|((&pi, &lpi), &lqi)| pi * ((lpi - lqi) - rkl_raw))
                .collect();
            (rkl_raw.max(0.0), grad_u)
        }
        OpdDivergenceKind::GeneralizedJsd { beta } => {
            // m = beta * q + (1 - beta) * p
            // JSD_beta(q || p) = beta * KL(q || m) + (1 - beta) * KL(p || m)
            // d(JSD_beta) / dp_j = (1 - beta) * (log p_j - log m_j)
            // d(JSD_beta) / du_i = (1 - beta) * p_i * ((log p_i - log m_i) - KL(p || m))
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
            let grad_u = p
                .iter()
                .zip(log_p.iter())
                .zip(log_m.iter())
                .map(|((&pi, &lpi), &lmi)| one_minus_beta * pi * ((lpi - lmi) - kl_p_m))
                .collect();
            (jsd, grad_u)
        }
        OpdDivergenceKind::SkewKl { alpha } => {
            // m = alpha * p + (1 - alpha) * q
            // SkewKL_alpha = KL(p || m) = sum_j p_j (log p_j - log m_j)
            // d(SkewKL_alpha) / dp_j = (log p_j - log m_j) + 1 - alpha * p_j / m_j
            // Applying softmax Jacobian eliminates the constant +1:
            // g_j = (log p_j - log m_j) - alpha * p_j / m_j
            // d/du_i = p_i * (g_i - sum_j p_j * g_j)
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
            let grad_u = p
                .iter()
                .zip(g.iter())
                .map(|(&pi, &gi)| pi * (gi - dot_pg))
                .collect();
            (loss_raw.max(0.0), grad_u)
        }
    }
}

/// Returns the canonical `(student_depth, teacher_depth)` pairs for `1..max_loops`.
///
/// - [`DepthDistillationMode::Ladder`]: `[(1, 2), (2, 3), ..., (max_loops - 1, max_loops)]`
/// - [`DepthDistillationMode::TopTeacher`]: `[(1, max_loops), (2, max_loops), ..., (max_loops - 1, max_loops)]`
pub fn depth_ladder_schedule(
    max_loops: usize,
    mode: DepthDistillationMode,
) -> FrameworkResult<Vec<(usize, usize)>> {
    if max_loops < 2 {
        return Err(FrameworkError::InvalidConfig(format!(
            "depth_ladder_schedule: max_loops must be >= 2, got {max_loops}"
        )));
    }
    let mut pairs = Vec::with_capacity(max_loops - 1);
    for student_depth in 1..max_loops {
        let teacher_depth = match mode {
            DepthDistillationMode::Ladder => student_depth + 1,
            DepthDistillationMode::TopTeacher => max_loops,
        };
        pairs.push((student_depth, teacher_depth));
    }
    Ok(pairs)
}

/// Evaluates one elastic depth distillation step between `student_logits` at `student_depth`
/// and frozen `teacher_logits` at `teacher_depth`, with optional frozen `anchor_logits`
/// regularization and optional ground-truth `target_token` cross-entropy.
pub fn depth_distillation_step(
    student_logits: &[f64],
    teacher_logits: &[f64],
    anchor_logits: Option<&[f64]>,
    target_token: Option<usize>,
    student_depth: usize,
    teacher_depth: usize,
    cfg: &DepthDistillationConfig,
) -> FrameworkResult<DepthDistillationStepOutput> {
    const CTX: &str = "depth_distillation_step";
    cfg.validate()?;

    if student_depth == 0 || student_depth > cfg.max_loops {
        return Err(FrameworkError::InvalidConfig(format!(
            "{CTX}: student_depth {student_depth} must be in 1..={}",
            cfg.max_loops
        )));
    }
    if teacher_depth == 0 || teacher_depth > cfg.max_loops {
        return Err(FrameworkError::InvalidConfig(format!(
            "{CTX}: teacher_depth {teacher_depth} must be in 1..={}",
            cfg.max_loops
        )));
    }
    if student_depth > teacher_depth {
        return Err(FrameworkError::InvalidConfig(format!(
            "{CTX}: student_depth ({student_depth}) must be <= teacher_depth ({teacher_depth})"
        )));
    }

    let vocab_size = student_logits.len();
    if vocab_size == 0 {
        return Err(FrameworkError::EmptyBatch(CTX));
    }
    if teacher_logits.len() != vocab_size {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{vocab_size} teacher_logits"),
            actual: format!("{}", teacher_logits.len()),
        });
    }
    ensure_finite_f64_slice("depth_distillation_step::student_logits", student_logits)?;
    ensure_finite_f64_slice("depth_distillation_step::teacher_logits", teacher_logits)?;

    if let Some(anchor) = anchor_logits {
        if anchor.len() != vocab_size {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{vocab_size} anchor_logits"),
                actual: format!("{}", anchor.len()),
            });
        }
        ensure_finite_f64_slice("depth_distillation_step::anchor_logits", anchor)?;
    }

    if let Some(y) = target_token {
        if y >= vocab_size {
            return Err(FrameworkError::InvalidConfig(format!(
                "{CTX}: target_token {y} out of bounds for vocab size {vocab_size}"
            )));
        }
    }

    // Temperature-scaled distributions for distillation divergence.
    let temp = cfg.temperature;
    let inv_temp = 1.0 / temp;
    let temp_sq = ensure_finite_f64("depth_distillation_step::temp_sq", temp * temp)?;

    let scaled_student: Vec<f64> = student_logits.iter().map(|&z| z * inv_temp).collect();
    let scaled_teacher: Vec<f64> = teacher_logits.iter().map(|&z| z * inv_temp).collect();
    ensure_finite_f64_slice(
        "depth_distillation_step::scaled_student_logits",
        &scaled_student,
    )?;
    ensure_finite_f64_slice(
        "depth_distillation_step::scaled_teacher_logits",
        &scaled_teacher,
    )?;

    let (log_p_s_t, p_s_t) = log_softmax_and_probs(&scaled_student);
    let (log_p_t_t, p_t_t) = log_softmax_and_probs(&scaled_teacher);

    // Unscaled (T = 1.0) distributions for CE, anchor KL, and self-speculative acceptance probability.
    let (log_p_s_1, p_s_1) = if (temp - 1.0).abs() == 0.0 {
        (log_p_s_t.clone(), p_s_t.clone())
    } else {
        log_softmax_and_probs(student_logits)
    };
    let p_t_1 = if (temp - 1.0).abs() == 0.0 {
        p_t_t.clone()
    } else {
        log_softmax_and_probs(teacher_logits).1
    };

    // 1. Temperature-scaled distillation divergence: kl_loss = T^2 * D(p_T^{(T)}, p_S^{(T)}).
    // Chain rule: d(kl_loss) / dz_S = T^2 * (1 / T) * dD / du_S = T * dD / du_S.
    let (raw_div, grad_u_div) =
        divergence_and_grad_u(&log_p_s_t, &p_s_t, &log_p_t_t, &p_t_t, cfg.divergence);
    let kl_loss = ensure_finite_f64("depth_distillation_step::kl_loss", temp_sq * raw_div)?;

    let mut d_student_logits = vec![0.0; vocab_size];
    if cfg.kl_weight > 0.0 {
        let kl_grad_scale = cfg.kl_weight * temp;
        for (dst, &gu) in d_student_logits.iter_mut().zip(grad_u_div.iter()) {
            *dst += kl_grad_scale * gu;
        }
    }

    // 2. Optional ground-truth token cross-entropy at T = 1.0:
    // ce_loss = -log p_S^{(1)}(y), d(ce_loss) / dz_i = p_S^{(1)}(i) - 1[i == y].
    let ce_loss = if let Some(y) = target_token {
        let loss_ce = -log_p_s_1[y];
        if cfg.ce_weight > 0.0 {
            for (i, dst) in d_student_logits.iter_mut().enumerate() {
                let target_ind = if i == y { 1.0 } else { 0.0 };
                *dst += cfg.ce_weight * (p_s_1[i] - target_ind);
            }
        }
        ensure_finite_f64("depth_distillation_step::ce_loss", loss_ce)?
    } else {
        0.0
    };

    // 3. Optional Forward-KL anchor regularization at T = 1.0:
    // anchor_kl_loss = KL(p_anchor^{(1)} || p_S^{(1)}), d/dz_i = p_S^{(1)}(i) - p_anchor^{(1)}(i).
    let anchor_kl_loss = if let Some(anchor) = anchor_logits {
        let (log_p_a, p_a) = log_softmax_and_probs(anchor);
        let loss_anc = forward_kl_from_log_probs(&log_p_a, &p_a, &log_p_s_1);
        if cfg.anchor_kl_weight > 0.0 {
            for ((dst, &ps), &pa) in d_student_logits
                .iter_mut()
                .zip(p_s_1.iter())
                .zip(p_a.iter())
            {
                *dst += cfg.anchor_kl_weight * (ps - pa);
            }
        }
        ensure_finite_f64("depth_distillation_step::anchor_kl_loss", loss_anc)?
    } else {
        0.0
    };

    let total_loss = ensure_finite_f64(
        "depth_distillation_step::total_loss",
        cfg.kl_weight * kl_loss + cfg.ce_weight * ce_loss + cfg.anchor_kl_weight * anchor_kl_loss,
    )?;
    ensure_finite_f64_slice("depth_distillation_step::d_student_logits", &d_student_logits)?;

    let teacher_student_top1_match = argmax_slice(student_logits) == argmax_slice(teacher_logits);
    let self_spec_accept_prob = ensure_finite_f64(
        "depth_distillation_step::self_spec_accept_prob",
        self_speculative_accept_prob(&p_t_1, &p_s_1),
    )?;

    Ok(DepthDistillationStepOutput {
        student_depth,
        teacher_depth,
        kl_loss,
        ce_loss,
        anchor_kl_loss,
        total_loss,
        teacher_student_top1_match,
        self_spec_accept_prob,
        d_student_logits,
    })
}

/// Stateful elastic depth distillation trainer tracking running per-depth KL divergence,
/// `loop_draft` self-speculative acceptance probability, and lifecycle callbacks.
pub struct DepthDistillationTrainer {
    cfg: DepthDistillationConfig,
    schedule: Vec<(usize, usize)>,
    callbacks: CallbackChain,
    total_steps: usize,
    per_depth_mean_kl: Vec<f64>,
    per_depth_mean_accept_prob: Vec<f64>,
    last_total_loss: f64,
}

impl DepthDistillationTrainer {
    /// Creates a new `DepthDistillationTrainer` after validating `cfg`.
    pub fn new(cfg: DepthDistillationConfig) -> FrameworkResult<Self> {
        cfg.validate()?;
        let schedule = depth_ladder_schedule(cfg.max_loops, cfg.mode)?;
        let num_pairs = schedule.len();
        Ok(Self {
            cfg,
            schedule,
            callbacks: CallbackChain::new(),
            total_steps: 0,
            per_depth_mean_kl: vec![0.0; num_pairs],
            per_depth_mean_accept_prob: vec![0.0; num_pairs],
            last_total_loss: 0.0,
        })
    }

    /// Attaches a lifecycle callback receiving `TrainEvent::StepEnd` metrics.
    pub fn with_callback(mut self, cb: Arc<dyn Callback>) -> Self {
        self.callbacks.push(cb);
        self
    }

    /// Returns the active distillation configuration.
    pub fn config(&self) -> &DepthDistillationConfig {
        &self.cfg
    }

    /// Returns the canonical `(student_depth, teacher_depth)` schedule.
    pub fn schedule(&self) -> &[(usize, usize)] {
        &self.schedule
    }

    /// Total number of completed `step_multi_depth` calls.
    pub fn total_steps(&self) -> usize {
        self.total_steps
    }

    /// Running mean temperature-scaled `kl_loss` per student depth `1..max_loops`
    /// (index `k - 1` corresponds to student depth `k`).
    pub fn per_depth_mean_kl(&self) -> &[f64] {
        &self.per_depth_mean_kl
    }

    /// Running mean theoretical 1-token `loop_draft` acceptance probability per student
    /// depth `1..max_loops` (index `k - 1` corresponds to student depth `k`).
    pub fn per_depth_mean_accept_prob(&self) -> &[f64] {
        &self.per_depth_mean_accept_prob
    }

    /// Aggregate `total_loss` recorded on the most recent step (`0.0` before step 1).
    pub fn last_total_loss(&self) -> f64 {
        self.last_total_loss
    }

    /// Resets running telemetry accumulators without changing configuration or callbacks.
    pub fn reset_telemetry(&mut self) {
        self.total_steps = 0;
        self.per_depth_mean_kl.fill(0.0);
        self.per_depth_mean_accept_prob.fill(0.0);
        self.last_total_loss = 0.0;
    }

    /// Evaluates one multi-depth distillation step across all depths `1..=max_loops`.
    ///
    /// - `depth_logits` must have length `cfg.max_loops`, where `depth_logits[k - 1]` holds
    ///   logits emitted after loop `k`.
    /// - All scheduled `(student_depth, teacher_depth)` pairs are distilled with stop-gradient
    ///   semantics on the teacher depth.
    /// - The deepest loop (`max_loops`) is regularized against optional `anchor_top_logits`
    ///   (`anchor_kl_weight`) and optional `target_token` (`ce_weight`).
    pub fn step_multi_depth(
        &mut self,
        depth_logits: &[&[f64]],
        anchor_top_logits: Option<&[f64]>,
        target_token: Option<usize>,
    ) -> FrameworkResult<DepthDistillationBatchReport> {
        const CTX: &str = "DepthDistillationTrainer::step_multi_depth";
        self.cfg.validate()?;

        let max_loops = self.cfg.max_loops;
        if depth_logits.len() != max_loops {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{max_loops} depth logit slices"),
                actual: format!("{}", depth_logits.len()),
            });
        }

        let vocab_size = depth_logits[0].len();
        if vocab_size == 0 {
            return Err(FrameworkError::EmptyBatch(CTX));
        }
        for (idx, logits) in depth_logits.iter().enumerate() {
            if logits.len() != vocab_size {
                return Err(FrameworkError::ShapeMismatch {
                    expected: format!("{vocab_size} logits at depth {}", idx + 1),
                    actual: format!("{}", logits.len()),
                });
            }
            ensure_finite_f64_slice(
                &format!("DepthDistillationTrainer::depth_{}_logits", idx + 1),
                logits,
            )?;
        }

        if let Some(anchor) = anchor_top_logits {
            if anchor.len() != vocab_size {
                return Err(FrameworkError::ShapeMismatch {
                    expected: format!("{vocab_size} anchor_top_logits"),
                    actual: format!("{}", anchor.len()),
                });
            }
            ensure_finite_f64_slice("DepthDistillationTrainer::anchor_top_logits", anchor)?;
        }

        if let Some(y) = target_token {
            if y >= vocab_size {
                return Err(FrameworkError::InvalidConfig(format!(
                    "{CTX}: target_token {y} out of bounds for vocab size {vocab_size}"
                )));
            }
        }

        let num_pairs = self.schedule.len();
        let inv_pairs = 1.0 / (num_pairs as f64);

        let mut pair_outputs = Vec::with_capacity(num_pairs);
        let mut per_depth_grads = Vec::with_capacity(max_loops);
        let mut pair_loss_acc = 0.0;
        let mut accept_prob_acc = 0.0;
        let mut top1_matches = 0usize;

        for &(student_depth, teacher_depth) in &self.schedule {
            let out = depth_distillation_step(
                depth_logits[student_depth - 1],
                depth_logits[teacher_depth - 1],
                None,
                target_token,
                student_depth,
                teacher_depth,
                &self.cfg,
            )?;
            pair_loss_acc += out.total_loss;
            accept_prob_acc += out.self_spec_accept_prob;
            if out.teacher_student_top1_match {
                top1_matches += 1;
            }
            let scaled_grad: Vec<f64> = out.d_student_logits.iter().map(|&g| g * inv_pairs).collect();
            per_depth_grads.push(scaled_grad);
            pair_outputs.push(out);
        }

        // Anchor depth K_max: Forward-KL against optional frozen reference anchor + optional CE.
        let top_logits = depth_logits[max_loops - 1];
        let (log_p_top, p_top) = log_softmax_and_probs(top_logits);
        let mut d_top_logits = vec![0.0; vocab_size];

        let anchor_kl_loss = if let Some(anchor) = anchor_top_logits {
            let (log_p_anchor, p_anchor) = log_softmax_and_probs(anchor);
            let kl = forward_kl_from_log_probs(&log_p_anchor, &p_anchor, &log_p_top);
            if self.cfg.anchor_kl_weight > 0.0 {
                for ((dst, &pt), &pa) in d_top_logits
                    .iter_mut()
                    .zip(p_top.iter())
                    .zip(p_anchor.iter())
                {
                    *dst += self.cfg.anchor_kl_weight * (pt - pa);
                }
            }
            ensure_finite_f64("DepthDistillationTrainer::anchor_kl_loss", kl)?
        } else {
            0.0
        };

        let anchor_ce_loss = if let Some(y) = target_token {
            let ce = -log_p_top[y];
            if self.cfg.ce_weight > 0.0 {
                for (i, dst) in d_top_logits.iter_mut().enumerate() {
                    let target_ind = if i == y { 1.0 } else { 0.0 };
                    *dst += self.cfg.ce_weight * (p_top[i] - target_ind);
                }
            }
            ensure_finite_f64("DepthDistillationTrainer::anchor_ce_loss", ce)?
        } else {
            0.0
        };

        ensure_finite_f64_slice("DepthDistillationTrainer::d_top_logits", &d_top_logits)?;
        per_depth_grads.push(d_top_logits);

        let mean_pair_loss =
            ensure_finite_f64("DepthDistillationTrainer::mean_pair_loss", pair_loss_acc * inv_pairs)?;
        let total_loss = ensure_finite_f64(
            "DepthDistillationTrainer::total_loss",
            mean_pair_loss
                + self.cfg.anchor_kl_weight * anchor_kl_loss
                + self.cfg.ce_weight * anchor_ce_loss,
        )?;
        let mean_self_spec_accept_prob = ensure_finite_f64(
            "DepthDistillationTrainer::mean_self_spec_accept_prob",
            accept_prob_acc * inv_pairs,
        )?;
        let top1_match_rate = ensure_finite_f64(
            "DepthDistillationTrainer::top1_match_rate",
            (top1_matches as f64) * inv_pairs,
        )?;

        let mut metrics = MetricMap::new();
        metrics.insert("depth_distill/total_loss", total_loss);
        metrics.insert("depth_distill/mean_pair_loss", mean_pair_loss);
        metrics.insert("depth_distill/anchor_kl_loss", anchor_kl_loss);
        metrics.insert("depth_distill/anchor_ce_loss", anchor_ce_loss);
        metrics.insert("depth_distill/mean_accept_prob", mean_self_spec_accept_prob);
        metrics.insert("depth_distill/top1_match_rate", top1_match_rate);
        for out in &pair_outputs {
            metrics.insert(
                format!("depth_distill/depth_{}_kl", out.student_depth),
                out.kl_loss,
            );
            metrics.insert(
                format!("depth_distill/depth_{}_accept_prob", out.student_depth),
                out.self_spec_accept_prob,
            );
        }
        ensure_finite_metrics(CTX, &metrics)?;

        let next_step = self.total_steps + 1;
        let _ = self.callbacks.emit(TrainEvent::StepEnd {
            step: next_step,
            metrics: &metrics,
        })?;

        // Commit telemetry atomically after all validations and callbacks succeed.
        self.total_steps = next_step;
        let inv_steps = 1.0 / (self.total_steps as f64);
        for (idx, out) in pair_outputs.iter().enumerate() {
            self.per_depth_mean_kl[idx] += (out.kl_loss - self.per_depth_mean_kl[idx]) * inv_steps;
            self.per_depth_mean_accept_prob[idx] +=
                (out.self_spec_accept_prob - self.per_depth_mean_accept_prob[idx]) * inv_steps;
        }
        self.last_total_loss = total_loss;

        Ok(DepthDistillationBatchReport {
            step: next_step,
            pair_outputs,
            anchor_kl_loss,
            anchor_ce_loss,
            mean_pair_loss,
            total_loss,
            per_depth_grads,
            mean_self_spec_accept_prob,
            top1_match_rate,
            metrics,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::callback::HistoryCallback;

    const FD_EPS: f64 = 1e-6;
    const FD_TOL: f64 = 1e-5;

    fn central_fd_student_grad(
        student_logits: &[f64],
        teacher_logits: &[f64],
        anchor_logits: Option<&[f64]>,
        target_token: Option<usize>,
        student_depth: usize,
        teacher_depth: usize,
        cfg: &DepthDistillationConfig,
    ) -> Vec<f64> {
        let mut num_grad = vec![0.0; student_logits.len()];
        for i in 0..student_logits.len() {
            let mut plus = student_logits.to_vec();
            let mut minus = student_logits.to_vec();
            plus[i] += FD_EPS;
            minus[i] -= FD_EPS;
            let l_plus = depth_distillation_step(
                &plus,
                teacher_logits,
                anchor_logits,
                target_token,
                student_depth,
                teacher_depth,
                cfg,
            )
            .unwrap()
            .total_loss;
            let l_minus = depth_distillation_step(
                &minus,
                teacher_logits,
                anchor_logits,
                target_token,
                student_depth,
                teacher_depth,
                cfg,
            )
            .unwrap()
            .total_loss;
            num_grad[i] = (l_plus - l_minus) / (2.0 * FD_EPS);
        }
        num_grad
    }

    fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0f64, f64::max)
    }

    #[test]
    fn finite_diff_gradients_all_divergences_temp_ce_and_anchor() {
        let student = [1.25, -0.70, 0.45, -1.80, 0.92, 0.11];
        let teacher = [0.60, 0.15, 1.35, -0.95, 0.40, -0.55];
        let anchor = [-0.20, 0.85, 0.30, 0.10, -0.75, 0.42];
        let target_token = Some(2usize);

        let divergences = [
            ("ForwardKl", OpdDivergenceKind::ForwardKl),
            ("ReverseKl", OpdDivergenceKind::ReverseKl),
            (
                "GeneralizedJsd(0.5)",
                OpdDivergenceKind::GeneralizedJsd { beta: 0.5 },
            ),
            (
                "GeneralizedJsd(0.3)",
                OpdDivergenceKind::GeneralizedJsd { beta: 0.3 },
            ),
            ("SkewKl(0.25)", OpdDivergenceKind::SkewKl { alpha: 0.25 }),
            ("SkewKl(0.0)", OpdDivergenceKind::SkewKl { alpha: 0.0 }),
        ];

        let temperatures = [0.65, 1.0, 2.35];

        for &(div_name, divergence) in &divergences {
            for &temp in &temperatures {
                let cfg = DepthDistillationConfig {
                    max_loops: 4,
                    temperature: temp,
                    mode: DepthDistillationMode::Ladder,
                    divergence,
                    kl_weight: 0.85,
                    ce_weight: 0.35,
                    anchor_kl_weight: 0.22,
                };

                let out = depth_distillation_step(
                    &student,
                    &teacher,
                    Some(&anchor),
                    target_token,
                    1,
                    2,
                    &cfg,
                )
                .unwrap();

                let fd_grad = central_fd_student_grad(
                    &student,
                    &teacher,
                    Some(&anchor),
                    target_token,
                    1,
                    2,
                    &cfg,
                );
                let max_err = max_abs_diff(&out.d_student_logits, &fd_grad);
                assert!(
                    max_err < FD_TOL,
                    "{div_name} @ T={temp}: analytical vs FD max abs error {max_err:.3e} >= {FD_TOL:.1e}\nanalytical={:?}\nfd={:?}",
                    out.d_student_logits,
                    fd_grad
                );

                // Shift-invariance of softmax implies sum_i dL/dz_i == 0.
                let grad_sum: f64 = out.d_student_logits.iter().sum();
                assert!(
                    grad_sum.abs() < 1e-11,
                    "{div_name} @ T={temp}: gradient sum {grad_sum:.3e} != 0"
                );

                // Loss decomposition identity check.
                let expected_total = cfg.kl_weight * out.kl_loss
                    + cfg.ce_weight * out.ce_loss
                    + cfg.anchor_kl_weight * out.anchor_kl_loss;
                assert!((out.total_loss - expected_total).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn schedules_ladder_vs_top_teacher() {
        let ladder = depth_ladder_schedule(4, DepthDistillationMode::Ladder).unwrap();
        assert_eq!(ladder, vec![(1, 2), (2, 3), (3, 4)]);

        let top = depth_ladder_schedule(4, DepthDistillationMode::TopTeacher).unwrap();
        assert_eq!(top, vec![(1, 4), (2, 4), (3, 4)]);

        let two_loop_ladder = depth_ladder_schedule(2, DepthDistillationMode::Ladder).unwrap();
        assert_eq!(two_loop_ladder, vec![(1, 2)]);

        assert!(matches!(
            depth_ladder_schedule(1, DepthDistillationMode::Ladder),
            Err(FrameworkError::InvalidConfig(_))
        ));
        assert!(matches!(
            depth_ladder_schedule(0, DepthDistillationMode::TopTeacher),
            Err(FrameworkError::InvalidConfig(_))
        ));
    }

    #[test]
    fn self_spec_accept_prob_identity_and_divergence() {
        let logits = [1.4, -0.3, 2.1, 0.0, -1.5];
        let cfg = DepthDistillationConfig::default();

        // Identical logits -> exact accept prob == 1.0, top1 match, zero KL & zero grad.
        let same = depth_distillation_step(&logits, &logits, None, None, 1, 2, &cfg).unwrap();
        assert_eq!(same.self_spec_accept_prob, 1.0);
        assert!(same.teacher_student_top1_match);
        assert!(same.kl_loss.abs() < 1e-12);
        assert!(same.d_student_logits.iter().all(|&g| g.abs() < 1e-12));

        // Constant logit shift -> still identical distribution -> accept prob == 1.0.
        let shifted: Vec<f64> = logits.iter().map(|&z| z + 17.25).collect();
        let same_shifted =
            depth_distillation_step(&logits, &shifted, None, None, 1, 2, &cfg).unwrap();
        assert!((same_shifted.self_spec_accept_prob - 1.0).abs() < 1e-12);
        assert!(same_shifted.teacher_student_top1_match);

        // Divergent distributions -> strictly < 1.0 and >= 0.0.
        let diverged = [-1.5, 2.8, -0.4, 0.9, 1.1];
        let diff = depth_distillation_step(&logits, &diverged, None, None, 1, 2, &cfg).unwrap();
        assert!(diff.self_spec_accept_prob >= 0.0 && diff.self_spec_accept_prob < 1.0);
        assert!(!diff.teacher_student_top1_match);
        assert!(diff.kl_loss > 0.0);

        // Direct definition check: sum_v min(p_T(v), p_S(v)).
        let (_, p_s) = log_softmax_and_probs(&logits);
        let (_, p_t) = log_softmax_and_probs(&diverged);
        let direct_overlap: f64 = p_t.iter().zip(p_s.iter()).map(|(&a, &b)| a.min(b)).sum();
        assert!((diff.self_spec_accept_prob - direct_overlap).abs() < 1e-12);
    }

    #[test]
    fn rejects_invalid_inputs_nan_inf_empty_shape_and_target_oob() {
        let cfg = DepthDistillationConfig::default();
        let valid = [0.2, -0.5, 1.1];

        // Empty slices.
        assert!(matches!(
            depth_distillation_step(&[], &[], None, None, 1, 2, &cfg),
            Err(FrameworkError::EmptyBatch(_))
        ));

        // Shape mismatches.
        assert!(matches!(
            depth_distillation_step(&valid, &[0.1, 0.2], None, None, 1, 2, &cfg),
            Err(FrameworkError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            depth_distillation_step(&valid, &valid, Some(&[0.1, 0.2]), None, 1, 2, &cfg),
            Err(FrameworkError::ShapeMismatch { .. })
        ));

        // NaN and Inf rejection in student, teacher, anchor.
        assert!(matches!(
            depth_distillation_step(&[f64::NAN, 0.0, 1.0], &valid, None, None, 1, 2, &cfg),
            Err(FrameworkError::NumericalError(_))
        ));
        assert!(matches!(
            depth_distillation_step(&valid, &[0.0, f64::INFINITY, 1.0], None, None, 1, 2, &cfg),
            Err(FrameworkError::NumericalError(_))
        ));
        assert!(matches!(
            depth_distillation_step(
                &valid,
                &valid,
                Some(&[0.0, f64::NEG_INFINITY, 1.0]),
                None,
                1,
                2,
                &cfg
            ),
            Err(FrameworkError::NumericalError(_))
        ));

        // Out-of-range target token.
        assert!(matches!(
            depth_distillation_step(&valid, &valid, None, Some(3), 1, 2, &cfg),
            Err(FrameworkError::InvalidConfig(_))
        ));

        // Invalid depths.
        assert!(matches!(
            depth_distillation_step(&valid, &valid, None, None, 0, 2, &cfg),
            Err(FrameworkError::InvalidConfig(_))
        ));
        assert!(matches!(
            depth_distillation_step(&valid, &valid, None, None, 3, 2, &cfg),
            Err(FrameworkError::InvalidConfig(_))
        ));
        assert!(matches!(
            depth_distillation_step(&valid, &valid, None, None, 1, 5, &cfg),
            Err(FrameworkError::InvalidConfig(_))
        ));

        // Invalid configs.
        let invalid_configs = [
            DepthDistillationConfig {
                max_loops: 1,
                ..Default::default()
            },
            DepthDistillationConfig {
                temperature: 0.0,
                ..Default::default()
            },
            DepthDistillationConfig {
                temperature: f64::NAN,
                ..Default::default()
            },
            DepthDistillationConfig {
                kl_weight: -0.1,
                ..Default::default()
            },
            DepthDistillationConfig {
                ce_weight: -0.1,
                ..Default::default()
            },
            DepthDistillationConfig {
                anchor_kl_weight: f64::INFINITY,
                ..Default::default()
            },
            DepthDistillationConfig {
                divergence: OpdDivergenceKind::GeneralizedJsd { beta: 1.0 },
                ..Default::default()
            },
            DepthDistillationConfig {
                divergence: OpdDivergenceKind::GeneralizedJsd { beta: 0.0 },
                ..Default::default()
            },
            DepthDistillationConfig {
                divergence: OpdDivergenceKind::SkewKl { alpha: 1.0 },
                ..Default::default()
            },
            DepthDistillationConfig {
                divergence: OpdDivergenceKind::SkewKl { alpha: -0.1 },
                ..Default::default()
            },
        ];
        for bad_cfg in &invalid_configs {
            assert!(bad_cfg.validate().is_err(), "expected invalid: {bad_cfg:?}");
        }
    }

    #[test]
    fn extreme_logits_and_single_token_vocab_are_numerically_stable() {
        let extreme_s = [1000.0, -1000.0, 0.0];
        let extreme_t = [-1000.0, 1000.0, 0.0];
        for divergence in [
            OpdDivergenceKind::ForwardKl,
            OpdDivergenceKind::ReverseKl,
            OpdDivergenceKind::GeneralizedJsd { beta: 0.5 },
            OpdDivergenceKind::SkewKl { alpha: 0.2 },
        ] {
            let cfg = DepthDistillationConfig::default()
                .with_divergence(divergence)
                .with_temperature(1.5)
                .with_ce_weight(0.2);
            let out = depth_distillation_step(
                &extreme_s,
                &extreme_t,
                Some(&extreme_t),
                Some(1),
                1,
                2,
                &cfg,
            )
            .unwrap();
            assert!(out.total_loss.is_finite());
            assert!(out.d_student_logits.iter().all(|g| g.is_finite()));
            assert!(out.self_spec_accept_prob >= 0.0 && out.self_spec_accept_prob <= 1.0);

            // Single-token vocabulary edge case.
            let single = depth_distillation_step(&[2.5], &[-3.1], Some(&[0.0]), Some(0), 1, 2, &cfg)
                .unwrap();
            assert_eq!(single.kl_loss, 0.0);
            assert_eq!(single.ce_loss, 0.0);
            assert_eq!(single.anchor_kl_loss, 0.0);
            assert_eq!(single.self_spec_accept_prob, 1.0);
            assert_eq!(single.d_student_logits, vec![0.0]);
        }
    }

    #[test]
    fn trainer_step_multi_depth_telemetry_callbacks_and_convergence() {
        let cfg = DepthDistillationConfig {
            max_loops: 4,
            temperature: 1.5,
            mode: DepthDistillationMode::Ladder,
            divergence: OpdDivergenceKind::GeneralizedJsd { beta: 0.5 },
            kl_weight: 1.0,
            ce_weight: 0.1,
            anchor_kl_weight: 0.05,
        };
        let history = HistoryCallback::new();
        let mut trainer = DepthDistillationTrainer::new(cfg)
            .unwrap()
            .with_callback(history.clone());

        assert_eq!(trainer.total_steps(), 0);
        assert_eq!(trainer.per_depth_mean_kl(), &[0.0, 0.0, 0.0]);
        assert_eq!(trainer.per_depth_mean_accept_prob(), &[0.0, 0.0, 0.0]);
        assert_eq!(trainer.last_total_loss(), 0.0);

        // Frozen anchor and initial per-depth logits (depths 1..=4).
        let anchor_top = [0.2, 1.6, -0.4, 0.5, -0.9];
        let mut depths = [
            vec![-0.8, 0.1, 1.2, -0.3, 0.4],      // depth 1 (furthest from top)
            vec![-0.3, 0.7, 0.5, 0.0, -0.2],      // depth 2
            vec![0.0, 1.2, -0.1, 0.3, -0.6],      // depth 3
            vec![0.25, 1.55, -0.35, 0.45, -0.85], // depth 4 (near anchor)
        ];

        // Rejected bad batch must not mutate telemetry.
        let bad_refs: Vec<&[f64]> = depths[..3].iter().map(Vec::as_slice).collect();
        assert!(matches!(
            trainer.step_multi_depth(&bad_refs, Some(&anchor_top), Some(1)),
            Err(FrameworkError::ShapeMismatch { .. })
        ));
        assert_eq!(trainer.total_steps(), 0);

        // Run multi-step gradient descent updating shallower depths with returned grads.
        let mut kl_history: Vec<Vec<f64>> = Vec::new();
        let mut accept_history: Vec<Vec<f64>> = Vec::new();
        let mut first_accept = 0.0;
        let mut last_accept = 0.0;
        let mut first_loss = 0.0;
        let mut last_loss = 0.0;

        let lr = 1.2;
        let num_steps = 150;
        for step_idx in 0..num_steps {
            let refs: Vec<&[f64]> = depths.iter().map(Vec::as_slice).collect();
            let report = trainer
                .step_multi_depth(&refs, Some(&anchor_top), Some(1))
                .unwrap();

            assert_eq!(report.step, step_idx + 1);
            assert_eq!(report.pair_outputs.len(), 3);
            assert_eq!(report.per_depth_grads.len(), 4);
            assert_eq!(report.pair_outputs[0].student_depth, 1);
            assert_eq!(report.pair_outputs[0].teacher_depth, 2);
            assert_eq!(report.pair_outputs[1].student_depth, 2);
            assert_eq!(report.pair_outputs[1].teacher_depth, 3);
            assert_eq!(report.pair_outputs[2].student_depth, 3);
            assert_eq!(report.pair_outputs[2].teacher_depth, 4);

            if step_idx == 0 {
                first_accept = report.mean_self_spec_accept_prob;
                first_loss = report.total_loss;
            }
            last_accept = report.mean_self_spec_accept_prob;
            last_loss = report.total_loss;

            kl_history.push(report.pair_outputs.iter().map(|o| o.kl_loss).collect());
            accept_history.push(
                report
                    .pair_outputs
                    .iter()
                    .map(|o| o.self_spec_accept_prob)
                    .collect(),
            );

            // Apply gradient step across all depths (including anchor-regularized depth 4).
            for (d, grad) in depths.iter_mut().zip(report.per_depth_grads.iter()) {
                for (z, &g) in d.iter_mut().zip(grad.iter()) {
                    *z -= lr * g;
                }
            }
        }

        // Verify running telemetry matches exact arithmetic means over all steps.
        assert_eq!(trainer.total_steps(), num_steps);
        assert!((trainer.last_total_loss() - last_loss).abs() < 1e-12);
        for d in 0..3 {
            let expected_mean_kl =
                kl_history.iter().map(|v| v[d]).sum::<f64>() / (num_steps as f64);
            let expected_mean_accept =
                accept_history.iter().map(|v| v[d]).sum::<f64>() / (num_steps as f64);
            assert!(
                (trainer.per_depth_mean_kl()[d] - expected_mean_kl).abs() < 1e-11,
                "depth {} mean kl mismatch",
                d + 1
            );
            assert!(
                (trainer.per_depth_mean_accept_prob()[d] - expected_mean_accept).abs() < 1e-11,
                "depth {} mean accept mismatch",
                d + 1
            );
        }

        // Verify optimization converged: total loss decreased and self-spec acceptance increased.
        assert!(
            last_loss < first_loss,
            "expected total loss to decrease ({first_loss} -> {last_loss})"
        );
        assert!(
            last_accept > first_accept && last_accept > 0.90,
            "expected mean accept prob to rise toward 1 ({first_accept} -> {last_accept})"
        );

        // Verify callback history captured every step.
        assert_eq!(history.step_history().len(), num_steps);

        // Verify reset_telemetry clears accumulators cleanly.
        trainer.reset_telemetry();
        assert_eq!(trainer.total_steps(), 0);
        assert_eq!(trainer.per_depth_mean_kl(), &[0.0, 0.0, 0.0]);
        assert_eq!(trainer.per_depth_mean_accept_prob(), &[0.0, 0.0, 0.0]);
        assert_eq!(trainer.last_total_loss(), 0.0);
    }

    #[test]
    fn trainer_top_teacher_mode_and_depth1_exact_fd_grad() {
        let cfg = DepthDistillationConfig {
            max_loops: 4,
            temperature: 1.75,
            mode: DepthDistillationMode::TopTeacher,
            divergence: OpdDivergenceKind::ForwardKl,
            kl_weight: 0.9,
            ce_weight: 0.25,
            anchor_kl_weight: 0.15,
        };
        let mut trainer = DepthDistillationTrainer::new(cfg.clone()).unwrap();
        let d1 = [0.4, -0.9, 1.1, 0.2];
        let d2 = [-0.3, 0.8, 0.5, -0.6];
        let d3 = [1.0, 0.2, -0.7, 0.9];
        let d4 = [0.7, 1.4, -0.2, -0.8];
        let anchor = [0.5, 1.0, 0.1, -0.4];

        let report = trainer
            .step_multi_depth(&[&d1, &d2, &d3, &d4], Some(&anchor), Some(1))
            .unwrap();
        assert_eq!(
            report
                .pair_outputs
                .iter()
                .map(|o| (o.student_depth, o.teacher_depth))
                .collect::<Vec<_>>(),
            vec![(1, 4), (2, 4), (3, 4)]
        );

        // Depth 1 is never a teacher, so d(report.total_loss)/d(d1) must match per_depth_grads[0]
        // via direct central finite differences on step_multi_depth.
        let mut fd_d1 = vec![0.0; d1.len()];
        for i in 0..d1.len() {
            let mut p = d1;
            let mut m = d1;
            p[i] += FD_EPS;
            m[i] -= FD_EPS;
            let mut t_plus = DepthDistillationTrainer::new(cfg.clone()).unwrap();
            let mut t_minus = DepthDistillationTrainer::new(cfg.clone()).unwrap();
            let lp = t_plus
                .step_multi_depth(&[&p, &d2, &d3, &d4], Some(&anchor), Some(1))
                .unwrap()
                .total_loss;
            let lm = t_minus
                .step_multi_depth(&[&m, &d2, &d3, &d4], Some(&anchor), Some(1))
                .unwrap()
                .total_loss;
            fd_d1[i] = (lp - lm) / (2.0 * FD_EPS);
        }
        let err = max_abs_diff(&report.per_depth_grads[0], &fd_d1);
        assert!(
            err < FD_TOL,
            "multi-depth depth-1 grad mismatch: err={err:.3e}"
        );

        // Verify anchor-only gradient at depth 4 via finite difference on anchor_kl_loss & anchor_ce_loss.
        let mut fd_d4_anchor = vec![0.0; d4.len()];
        for i in 0..d4.len() {
            let mut p = d4;
            let mut m = d4;
            p[i] += FD_EPS;
            m[i] -= FD_EPS;
            let mut t_plus = DepthDistillationTrainer::new(cfg.clone()).unwrap();
            let mut t_minus = DepthDistillationTrainer::new(cfg.clone()).unwrap();
            let rp = t_plus
                .step_multi_depth(&[&d1, &d2, &d3, &p], Some(&anchor), Some(1))
                .unwrap();
            let rm = t_minus
                .step_multi_depth(&[&d1, &d2, &d3, &m], Some(&anchor), Some(1))
                .unwrap();
            let ap = cfg.anchor_kl_weight * rp.anchor_kl_loss + cfg.ce_weight * rp.anchor_ce_loss;
            let am = cfg.anchor_kl_weight * rm.anchor_kl_loss + cfg.ce_weight * rm.anchor_ce_loss;
            fd_d4_anchor[i] = (ap - am) / (2.0 * FD_EPS);
        }
        let err4 = max_abs_diff(&report.per_depth_grads[3], &fd_d4_anchor);
        assert!(
            err4 < FD_TOL,
            "multi-depth top anchor grad mismatch: err={err4:.3e}"
        );
    }
}
