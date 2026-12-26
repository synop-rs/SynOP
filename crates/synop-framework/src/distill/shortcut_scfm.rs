//! Shortcut Models / Self-Consistent Flow Matching Distillation (`ShortcutScfmTrainer`).
//!
//! Implements step-size `d`-conditioned self-consistency velocity distillation:
//!
//! - Midpoint state: `x_{t+d} = x_t + d * s_1` where `s_1 = s_theta(x_t, t, d)`
//! - Stop-gradient self-consistency target: `s_tgt = 0.5 * (s_1 + s_2)` where
//!   `s_2 = s_theta(x_{t+d}, t + d, d)`
//! - Self-consistency loss: `L_sc = (1 / D) * ||s_2d - s_tgt||_2^2`
//! - Optional flow-matching anchor loss (`fm_weight * (1 / D) * ||s_base - v_true||_2^2`)
//! - Optional SCFM cumulative consistency loss over span `2d`:
//!   `L_cum = (4 * d^2 / D) * ||s_2d - s_cum_tgt||_2^2`
//! - Exact analytical gradients `d_s_2d` (and optional `d_s_base`) verified via central
//!   finite differences.
//!
//! Pure non-RL diffusion/flow distillation — belongs strictly under `crate::distill`.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap};
use crate::core::numeric::{ensure_finite_f64, ensure_finite_f64_slice, ensure_finite_metrics};

/// Configuration for [`ShortcutScfmTrainer`].
#[derive(Debug, Clone, PartialEq)]
pub struct ShortcutScfmConfig {
    /// Weight on the `2d` self-consistency velocity MSE term (`>= 0.0`).
    pub sc_weight: f64,
    /// Weight on the optional `d = 0` flow-matching anchor MSE term (`>= 0.0`).
    pub fm_weight: f64,
    /// Weight on the optional SCFM cumulative displacement consistency term (`>= 0.0`).
    pub cumulative_weight: f64,
}

impl Default for ShortcutScfmConfig {
    fn default() -> Self {
        Self {
            sc_weight: 1.0,
            fm_weight: 0.25,
            cumulative_weight: 0.1,
        }
    }
}

impl ShortcutScfmConfig {
    /// Sets the self-consistency loss weight (`>= 0.0`).
    pub fn with_sc_weight(mut self, sc_weight: f64) -> Self {
        self.sc_weight = sc_weight;
        self
    }

    /// Sets the flow-matching anchor loss weight (`>= 0.0`).
    pub fn with_fm_weight(mut self, fm_weight: f64) -> Self {
        self.fm_weight = fm_weight;
        self
    }

    /// Sets the cumulative consistency loss weight (`>= 0.0`).
    pub fn with_cumulative_weight(mut self, cumulative_weight: f64) -> Self {
        self.cumulative_weight = cumulative_weight;
        self
    }

    /// Validates all configuration invariants.
    pub fn validate(&self) -> FrameworkResult<()> {
        ensure_finite_f64("ShortcutScfmConfig::sc_weight", self.sc_weight)?;
        if self.sc_weight < 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "ShortcutScfmConfig::sc_weight must be >= 0, got {}",
                self.sc_weight
            )));
        }
        ensure_finite_f64("ShortcutScfmConfig::fm_weight", self.fm_weight)?;
        if self.fm_weight < 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "ShortcutScfmConfig::fm_weight must be >= 0, got {}",
                self.fm_weight
            )));
        }
        ensure_finite_f64(
            "ShortcutScfmConfig::cumulative_weight",
            self.cumulative_weight,
        )?;
        if self.cumulative_weight < 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "ShortcutScfmConfig::cumulative_weight must be >= 0, got {}",
                self.cumulative_weight
            )));
        }
        Ok(())
    }
}

/// Output of a single Shortcut / SCFM velocity distillation step.
#[derive(Debug, Clone, PartialEq)]
pub struct ShortcutScfmStepOutput {
    /// Start timestep `t`.
    pub t: f64,
    /// Sub-step size `d > 0` (`t + 2d <= 1`).
    pub step_size_d: f64,
    /// Stop-gradient self-consistency target velocity `0.5 * (s_1 + s_2)`.
    pub s_target: Vec<f64>,
    /// Unweighted self-consistency MSE `(1 / D) * ||s_2d - s_target||_2^2`.
    pub sc_loss: f64,
    /// Unweighted flow-matching anchor MSE `(1 / D) * ||s_base - v_true||_2^2` (`0.0` if omitted).
    pub fm_loss: f64,
    /// Unweighted cumulative consistency displacement MSE `(4 * d^2 / D) * ||s_2d - s_cum||_2^2`
    /// (`0.0` if omitted).
    pub cumulative_loss: f64,
    /// Weighted total loss: `sc_weight * sc_loss + fm_weight * fm_loss + cumulative_weight * cumulative_loss`.
    pub total_loss: f64,
    /// Exact analytical gradient `d(total_loss) / d(s_2d)`.
    pub d_s_2d: Vec<f64>,
    /// Exact analytical gradient `d(total_loss) / d(s_base)` when `fm_anchor` is supplied.
    pub d_s_base: Option<Vec<f64>>,
    /// Structured scalar metrics emitted for this step.
    pub metrics: MetricMap,
}

/// Computes the shortcut Euler midpoint state `x_{t+d} = x_t + d * s_1`.
pub fn shortcut_midpoint_state(x_t: &[f64], s_1: &[f64], d: f64) -> FrameworkResult<Vec<f64>> {
    if x_t.is_empty() {
        return Err(FrameworkError::EmptyBatch("shortcut_midpoint_state"));
    }
    if x_t.len() != s_1.len() {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{} s_1 elements", x_t.len()),
            actual: format!("{}", s_1.len()),
        });
    }
    ensure_finite_f64_slice("shortcut_midpoint_state::x_t", x_t)?;
    ensure_finite_f64_slice("shortcut_midpoint_state::s_1", s_1)?;
    ensure_finite_f64("shortcut_midpoint_state::d", d)?;
    if d <= 0.0 || d > 1.0 {
        return Err(FrameworkError::InvalidConfig(format!(
            "shortcut_midpoint_state: step size d must be in (0, 1], got {d}"
        )));
    }
    let out: Vec<f64> = x_t
        .iter()
        .zip(s_1.iter())
        .map(|(&x, &v)| x + d * v)
        .collect();
    ensure_finite_f64_slice("shortcut_midpoint_state::out", &out)?;
    Ok(out)
}

/// Aggregates `M >= 1` equal-substep velocities into a cumulative average velocity target
/// `s_cum = (1 / M) * sum_m s^{(m)}` over `[t, t + 2d]`.
pub fn cumulative_velocity_from_steps(step_velocities: &[&[f64]]) -> FrameworkResult<Vec<f64>> {
    if step_velocities.is_empty() {
        return Err(FrameworkError::EmptyBatch("cumulative_velocity_from_steps"));
    }
    let dim = step_velocities[0].len();
    if dim == 0 {
        return Err(FrameworkError::EmptyBatch("cumulative_velocity_from_steps"));
    }
    let mut acc = vec![0.0; dim];
    for (idx, step_v) in step_velocities.iter().enumerate() {
        if step_v.len() != dim {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{dim} velocity dims at step {idx}"),
                actual: format!("{}", step_v.len()),
            });
        }
        ensure_finite_f64_slice("cumulative_velocity_from_steps::step_v", step_v)?;
        for (dst, &v) in acc.iter_mut().zip(step_v.iter()) {
            *dst += v;
        }
    }
    let inv_m = 1.0 / (step_velocities.len() as f64);
    for v in &mut acc {
        *v *= inv_m;
    }
    ensure_finite_f64_slice("cumulative_velocity_from_steps::out", &acc)?;
    Ok(acc)
}

/// Returns dyadic shortcut step sizes `[2^-max_pow2, ..., 1/2]` for `max_pow2 >= 1`.
pub fn shortcut_step_sizes(max_pow2: usize) -> FrameworkResult<Vec<f64>> {
    if max_pow2 == 0 || max_pow2 > 30 {
        return Err(FrameworkError::InvalidConfig(format!(
            "shortcut_step_sizes: max_pow2 must be in 1..=30, got {max_pow2}"
        )));
    }
    let mut sizes = Vec::with_capacity(max_pow2);
    for k in (1..=max_pow2).rev() {
        sizes.push(1.0 / ((1u64 << k) as f64));
    }
    Ok(sizes)
}

/// Evaluates a single Shortcut / SCFM distillation step with exact analytical gradients.
#[allow(clippy::too_many_arguments)]
pub fn shortcut_scfm_step(
    s_2d: &[f64],
    s_1: &[f64],
    s_2: &[f64],
    t: f64,
    step_size_d: f64,
    fm_anchor: Option<(&[f64], &[f64])>,
    cumulative_target: Option<&[f64]>,
    cfg: &ShortcutScfmConfig,
) -> FrameworkResult<ShortcutScfmStepOutput> {
    const CTX: &str = "shortcut_scfm_step";
    cfg.validate()?;

    let dim = s_2d.len();
    if dim == 0 {
        return Err(FrameworkError::EmptyBatch(CTX));
    }
    if s_1.len() != dim || s_2.len() != dim {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("all velocity slices length {dim}"),
            actual: format!("s_1={}, s_2={}", s_1.len(), s_2.len()),
        });
    }

    ensure_finite_f64_slice("shortcut_scfm_step::s_2d", s_2d)?;
    ensure_finite_f64_slice("shortcut_scfm_step::s_1", s_1)?;
    ensure_finite_f64_slice("shortcut_scfm_step::s_2", s_2)?;
    ensure_finite_f64("shortcut_scfm_step::t", t)?;
    ensure_finite_f64("shortcut_scfm_step::step_size_d", step_size_d)?;

    if !(0.0..1.0).contains(&t) {
        return Err(FrameworkError::InvalidConfig(format!(
            "{CTX}: t must be in [0, 1), got {t}"
        )));
    }
    if step_size_d <= 0.0 || t + 2.0 * step_size_d > 1.0 + 1e-9 {
        return Err(FrameworkError::InvalidConfig(format!(
            "{CTX}: step_size_d must satisfy d > 0 and t + 2d <= 1, got t={t}, d={step_size_d}"
        )));
    }

    if let Some((s_base, v_true)) = fm_anchor {
        if s_base.len() != dim || v_true.len() != dim {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("fm_anchor slices length {dim}"),
                actual: format!("s_base={}, v_true={}", s_base.len(), v_true.len()),
            });
        }
        ensure_finite_f64_slice("shortcut_scfm_step::s_base", s_base)?;
        ensure_finite_f64_slice("shortcut_scfm_step::v_true", v_true)?;
    }

    if let Some(s_cum) = cumulative_target {
        if s_cum.len() != dim {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{dim} cumulative_target elements"),
                actual: format!("{}", s_cum.len()),
            });
        }
        ensure_finite_f64_slice("shortcut_scfm_step::cumulative_target", s_cum)?;
    }

    let inv_dim = 1.0 / (dim as f64);

    // 1. Self-consistency term: s_tgt = 0.5 * (s_1 + s_2) (stop-gradient).
    let mut s_target = Vec::with_capacity(dim);
    let mut sc_sq_sum = 0.0;
    let mut d_s_2d = vec![0.0; dim];
    let sc_grad_scale = cfg.sc_weight * 2.0 * inv_dim;
    for i in 0..dim {
        let tgt = 0.5 * (s_1[i] + s_2[i]);
        let diff = s_2d[i] - tgt;
        sc_sq_sum += diff * diff;
        d_s_2d[i] += sc_grad_scale * diff;
        s_target.push(tgt);
    }
    let sc_loss = ensure_finite_f64("shortcut_scfm_step::sc_loss", sc_sq_sum * inv_dim)?;

    // 2. Optional Flow Matching anchor loss: fm_weight * (1 / D) * ||s_base - v_true||_2^2.
    let (fm_loss, d_s_base) = if let Some((s_base, v_true)) = fm_anchor {
        let mut fm_sq_sum = 0.0;
        let mut grad_base = Vec::with_capacity(dim);
        let fm_grad_scale = cfg.fm_weight * 2.0 * inv_dim;
        for i in 0..dim {
            let diff = s_base[i] - v_true[i];
            fm_sq_sum += diff * diff;
            grad_base.push(fm_grad_scale * diff);
        }
        ensure_finite_f64_slice("shortcut_scfm_step::d_s_base", &grad_base)?;
        let loss_val = ensure_finite_f64("shortcut_scfm_step::fm_loss", fm_sq_sum * inv_dim)?;
        (loss_val, Some(grad_base))
    } else {
        (0.0, None)
    };

    // 3. Optional SCFM cumulative consistency term over span 2d:
    // L_cum = (1 / D) * sum_i (2d * (s_2d[i] - s_cum[i]))^2 = (4 d^2 / D) * ||s_2d - s_cum||^2.
    let cumulative_loss = if let Some(s_cum) = cumulative_target {
        let span_2d = 2.0 * step_size_d;
        let span_sq = span_2d * span_2d;
        let mut cum_sq_sum = 0.0;
        let cum_grad_scale = cfg.cumulative_weight * 2.0 * span_sq * inv_dim;
        for i in 0..dim {
            let diff = s_2d[i] - s_cum[i];
            cum_sq_sum += span_sq * diff * diff;
            d_s_2d[i] += cum_grad_scale * diff;
        }
        ensure_finite_f64("shortcut_scfm_step::cumulative_loss", cum_sq_sum * inv_dim)?
    } else {
        0.0
    };

    let total_loss = ensure_finite_f64(
        "shortcut_scfm_step::total_loss",
        cfg.sc_weight * sc_loss
            + cfg.fm_weight * fm_loss
            + cfg.cumulative_weight * cumulative_loss,
    )?;
    ensure_finite_f64_slice("shortcut_scfm_step::d_s_2d", &d_s_2d)?;

    let mut metrics = MetricMap::new();
    metrics.insert("shortcut_scfm/total_loss", total_loss);
    metrics.insert("shortcut_scfm/sc_loss", sc_loss);
    metrics.insert("shortcut_scfm/fm_loss", fm_loss);
    metrics.insert("shortcut_scfm/cumulative_loss", cumulative_loss);
    metrics.insert("shortcut_scfm/step_size_d", step_size_d);
    ensure_finite_metrics(CTX, &metrics)?;

    Ok(ShortcutScfmStepOutput {
        t,
        step_size_d,
        s_target,
        sc_loss,
        fm_loss,
        cumulative_loss,
        total_loss,
        d_s_2d,
        d_s_base,
        metrics,
    })
}

/// Stateful Shortcut Models / SCFM distillation trainer with running telemetry and callbacks.
pub struct ShortcutScfmTrainer {
    cfg: ShortcutScfmConfig,
    callbacks: CallbackChain,
    total_steps: usize,
    mean_total_loss: f64,
    mean_sc_loss: f64,
    mean_fm_loss: f64,
    mean_cumulative_loss: f64,
    last_total_loss: f64,
}

impl ShortcutScfmTrainer {
    /// Creates a new [`ShortcutScfmTrainer`] after validating `cfg`.
    pub fn new(cfg: ShortcutScfmConfig) -> FrameworkResult<Self> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            callbacks: CallbackChain::new(),
            total_steps: 0,
            mean_total_loss: 0.0,
            mean_sc_loss: 0.0,
            mean_fm_loss: 0.0,
            mean_cumulative_loss: 0.0,
            last_total_loss: 0.0,
        })
    }

    /// Attaches a lifecycle callback receiving `TrainEvent::StepEnd` metrics.
    pub fn with_callback(mut self, cb: Arc<dyn Callback>) -> Self {
        self.callbacks.push(cb);
        self
    }

    /// Returns the active configuration.
    pub fn config(&self) -> &ShortcutScfmConfig {
        &self.cfg
    }

    /// Total number of completed `step_shortcut` calls.
    pub fn total_steps(&self) -> usize {
        self.total_steps
    }

    /// Running mean total Shortcut/SCFM loss.
    pub fn mean_total_loss(&self) -> f64 {
        self.mean_total_loss
    }

    /// Running mean self-consistency velocity MSE loss.
    pub fn mean_sc_loss(&self) -> f64 {
        self.mean_sc_loss
    }

    /// Running mean flow-matching anchor MSE loss.
    pub fn mean_fm_loss(&self) -> f64 {
        self.mean_fm_loss
    }

    /// Running mean cumulative consistency loss.
    pub fn mean_cumulative_loss(&self) -> f64 {
        self.mean_cumulative_loss
    }

    /// Total loss recorded on the most recent step.
    pub fn last_total_loss(&self) -> f64 {
        self.last_total_loss
    }

    /// Resets running telemetry accumulators without modifying configuration or callbacks.
    pub fn reset_telemetry(&mut self) {
        self.total_steps = 0;
        self.mean_total_loss = 0.0;
        self.mean_sc_loss = 0.0;
        self.mean_fm_loss = 0.0;
        self.mean_cumulative_loss = 0.0;
        self.last_total_loss = 0.0;
    }

    /// Executes one Shortcut / SCFM distillation step, emits callbacks, and atomically updates telemetry.
    #[allow(clippy::too_many_arguments)]
    pub fn step_shortcut(
        &mut self,
        s_2d: &[f64],
        s_1: &[f64],
        s_2: &[f64],
        t: f64,
        step_size_d: f64,
        fm_anchor: Option<(&[f64], &[f64])>,
        cumulative_target: Option<&[f64]>,
    ) -> FrameworkResult<ShortcutScfmStepOutput> {
        let out = shortcut_scfm_step(
            s_2d,
            s_1,
            s_2,
            t,
            step_size_d,
            fm_anchor,
            cumulative_target,
            &self.cfg,
        )?;

        let next_step = self.total_steps + 1;
        let _ = self.callbacks.emit(TrainEvent::StepEnd {
            step: next_step,
            metrics: &out.metrics,
        })?;

        self.total_steps = next_step;
        let inv_steps = 1.0 / (self.total_steps as f64);
        self.mean_total_loss += (out.total_loss - self.mean_total_loss) * inv_steps;
        self.mean_sc_loss += (out.sc_loss - self.mean_sc_loss) * inv_steps;
        self.mean_fm_loss += (out.fm_loss - self.mean_fm_loss) * inv_steps;
        self.mean_cumulative_loss +=
            (out.cumulative_loss - self.mean_cumulative_loss) * inv_steps;
        self.last_total_loss = out.total_loss;

        Ok(out)
    }
}
