//! MeanFlow Average-Velocity Distillation Trainer (`MeanFlowTrainer`).
//!
//! Implements the MeanFlow average-velocity identity (Geng et al., NeurIPS Oral /
//! Decoupled MeanFlow) over continuous intervals `[r, t]` (`0 <= r <= t <= 1`):
//!
//! - Target average velocity (stop-gradient):
//!   `u_tgt = v_t - (t - r) * jvp_du_dt`
//! - Adaptive `p`-norm loss weighting (stop-gradient on weight):
//!   `w = sg(1 / (||u_pred - u_tgt||_2^2 + c)^p)`
//!   `L = w * (1 / D) * sum_i (u_pred[i] - u_tgt[i])^2`
//! - Exact analytical gradient `d_u_pred[i] = w * (2 / D) * (u_pred[i] - u_tgt[i])`,
//!   which is simultaneously the exact derivative of the fixed-weight MSE surrogate AND
//!   the exact unconstrained derivative of the smooth adaptive `p`-norm potential
//!   `Phi_p(u_pred)` (equal to `(1 / D) * ln(1 + ||u - u_tgt||_2^2 / c)` at `p = 1`).
//!
//! Pure non-RL diffusion/flow distillation — belongs strictly under `crate::distill`.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap};
use crate::core::numeric::{ensure_finite_f64, ensure_finite_f64_slice, ensure_finite_metrics};

/// Configuration for [`MeanFlowTrainer`].
#[derive(Debug, Clone, PartialEq)]
pub struct MeanFlowConfig {
    /// Adaptive `p`-norm exponent (`p >= 0.0`; `p = 0.0` recovers unweighted MSE,
    /// `p = 0.5` corresponds to Pseudo-Huber gradient scaling, `p = 1.0` to log-Cauchy scaling).
    pub adaptive_p: f64,
    /// Positive stabilization constant `c > 0.0` inside `1 / (||err||_2^2 + c)^p`.
    pub adaptive_c: f64,
    /// Optional L2 norm clip applied to the stop-gradient JVP tangent `jvp_du_dt` (`> 0.0`).
    pub jvp_clip_norm: Option<f64>,
}

impl Default for MeanFlowConfig {
    fn default() -> Self {
        Self {
            adaptive_p: 1.0,
            adaptive_c: 1e-3,
            jvp_clip_norm: None,
        }
    }
}

impl MeanFlowConfig {
    /// Sets the adaptive `p`-norm exponent (`>= 0.0`).
    pub fn with_adaptive_p(mut self, adaptive_p: f64) -> Self {
        self.adaptive_p = adaptive_p;
        self
    }

    /// Sets the positive stabilization constant `c > 0.0`.
    pub fn with_adaptive_c(mut self, adaptive_c: f64) -> Self {
        self.adaptive_c = adaptive_c;
        self
    }

    /// Sets an optional L2 norm clip for the JVP tangent vector (`> 0.0`).
    pub fn with_jvp_clip_norm(mut self, max_norm: f64) -> Self {
        self.jvp_clip_norm = Some(max_norm);
        self
    }

    /// Validates all configuration invariants.
    pub fn validate(&self) -> FrameworkResult<()> {
        ensure_finite_f64("MeanFlowConfig::adaptive_p", self.adaptive_p)?;
        if self.adaptive_p < 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "MeanFlowConfig::adaptive_p must be >= 0, got {}",
                self.adaptive_p
            )));
        }
        ensure_finite_f64("MeanFlowConfig::adaptive_c", self.adaptive_c)?;
        if self.adaptive_c <= 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "MeanFlowConfig::adaptive_c must be > 0, got {}",
                self.adaptive_c
            )));
        }
        if let Some(max_norm) = self.jvp_clip_norm {
            ensure_finite_f64("MeanFlowConfig::jvp_clip_norm", max_norm)?;
            if max_norm <= 0.0 {
                return Err(FrameworkError::InvalidConfig(format!(
                    "MeanFlowConfig::jvp_clip_norm must be > 0, got {max_norm}"
                )));
            }
        }
        Ok(())
    }
}

/// Output of a single MeanFlow distillation step over interval `[r, t]`.
#[derive(Debug, Clone, PartialEq)]
pub struct MeanFlowStepOutput {
    /// Interval start time `r in [0, t]`.
    pub r: f64,
    /// Interval end time `t in [r, 1]`.
    pub t: f64,
    /// Interval span `t - r >= 0`.
    pub interval_span: f64,
    /// Stop-gradient target average velocity `u_tgt = v_t - (t - r) * jvp_du_dt`.
    pub u_target: Vec<f64>,
    /// Stop-gradient adaptive weight `w = 1 / (||u_pred - u_tgt||_2^2 + c)^p`.
    pub adaptive_weight: f64,
    /// Unweighted mean squared velocity residual `(1 / D) * ||u_pred - u_tgt||_2^2`.
    pub mse_loss: f64,
    /// Adaptive `p`-norm loss `w * mse_loss`.
    pub loss: f64,
    /// Smooth adaptive potential `Phi_p(u_pred)` whose unconstrained gradient equals `d_u_pred`
    /// identically for every `p >= 0`.
    pub effective_potential_loss: f64,
    /// RMS MeanFlow identity residual `sqrt(mse_loss)` (exact 1-NFE velocity residual at `r=0, t=1`).
    pub one_step_nfe_residual: f64,
    /// Exact analytical gradient `d_u_pred[i] = w * (2 / D) * (u_pred[i] - u_tgt[i])`.
    pub d_u_pred: Vec<f64>,
    /// Structured scalar metrics emitted for this step.
    pub metrics: MetricMap,
}

/// Evaluates the exact MeanFlow average-velocity loss and analytical gradient `d_u_pred`
/// over interval `[r, t]` (`0 <= r <= t <= 1`) without mutating trainer state.
pub fn mean_flow_step(
    u_pred: &[f64],
    v_t: &[f64],
    jvp_du_dt: &[f64],
    r: f64,
    t: f64,
    cfg: &MeanFlowConfig,
) -> FrameworkResult<MeanFlowStepOutput> {
    const CTX: &str = "mean_flow_step";
    cfg.validate()?;

    let dim = u_pred.len();
    if dim == 0 {
        return Err(FrameworkError::EmptyBatch(CTX));
    }
    if v_t.len() != dim || jvp_du_dt.len() != dim {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("all slices length {dim}"),
            actual: format!("v_t={}, jvp_du_dt={}", v_t.len(), jvp_du_dt.len()),
        });
    }

    ensure_finite_f64_slice("mean_flow_step::u_pred", u_pred)?;
    ensure_finite_f64_slice("mean_flow_step::v_t", v_t)?;
    ensure_finite_f64_slice("mean_flow_step::jvp_du_dt", jvp_du_dt)?;
    ensure_finite_f64("mean_flow_step::r", r)?;
    ensure_finite_f64("mean_flow_step::t", t)?;

    if !(0.0..=1.0).contains(&r) || !(0.0..=1.0).contains(&t) || r > t {
        return Err(FrameworkError::InvalidConfig(format!(
            "{CTX}: interval [r, t] must satisfy 0 <= r <= t <= 1, got r={r}, t={t}"
        )));
    }

    let span = t - r;

    // Optional L2 norm clipping of stop-gradient JVP tangent for numerical stability.
    let jvp_scale = if let Some(max_norm) = cfg.jvp_clip_norm {
        let norm_sq: f64 = jvp_du_dt.iter().map(|&x| x * x).sum();
        let norm = norm_sq.sqrt();
        if norm > max_norm {
            max_norm / norm
        } else {
            1.0
        }
    } else {
        1.0
    };

    let mut u_target = Vec::with_capacity(dim);
    let mut sq_err_sum = 0.0;
    for i in 0..dim {
        let ut = v_t[i] - span * (jvp_scale * jvp_du_dt[i]);
        let diff = u_pred[i] - ut;
        sq_err_sum += diff * diff;
        u_target.push(ut);
    }
    ensure_finite_f64_slice("mean_flow_step::u_target", &u_target)?;
    let sq_err_sum = ensure_finite_f64("mean_flow_step::sq_err_sum", sq_err_sum)?;

    let inv_dim = 1.0 / (dim as f64);
    let mse_loss = ensure_finite_f64("mean_flow_step::mse_loss", sq_err_sum * inv_dim)?;
    let denom_base = ensure_finite_f64("mean_flow_step::denom_base", sq_err_sum + cfg.adaptive_c)?;
    let adaptive_weight = ensure_finite_f64(
        "mean_flow_step::adaptive_weight",
        denom_base.powf(-cfg.adaptive_p),
    )?;
    let loss = ensure_finite_f64("mean_flow_step::loss", adaptive_weight * mse_loss)?;

    // Exact antiderivative potential Phi_p whose unconstrained derivative wrt u_pred equals d_u_pred:
    // d(Phi_p)/du_i = (1 / D) * (sq_err_sum + c)^(-p) * 2 * (u_i - u_tgt_i) = adaptive_weight * (2/D) * diff_i.
    let effective_potential_loss = if (cfg.adaptive_p - 1.0).abs() < 1e-12 {
        inv_dim * (sq_err_sum / cfg.adaptive_c).ln_1p()
    } else {
        let q = 1.0 - cfg.adaptive_p;
        inv_dim * (denom_base.powf(q) - cfg.adaptive_c.powf(q)) / q
    };
    let effective_potential_loss = ensure_finite_f64(
        "mean_flow_step::effective_potential_loss",
        effective_potential_loss,
    )?;

    let one_step_nfe_residual =
        ensure_finite_f64("mean_flow_step::one_step_nfe_residual", mse_loss.sqrt())?;

    let grad_scale = adaptive_weight * 2.0 * inv_dim;
    let d_u_pred: Vec<f64> = u_pred
        .iter()
        .zip(u_target.iter())
        .map(|(&up, &ut)| grad_scale * (up - ut))
        .collect();
    ensure_finite_f64_slice("mean_flow_step::d_u_pred", &d_u_pred)?;

    let mut metrics = MetricMap::new();
    metrics.insert("mean_flow/loss", loss);
    metrics.insert("mean_flow/mse_loss", mse_loss);
    metrics.insert("mean_flow/effective_potential_loss", effective_potential_loss);
    metrics.insert("mean_flow/adaptive_weight", adaptive_weight);
    metrics.insert("mean_flow/one_step_nfe_residual", one_step_nfe_residual);
    metrics.insert("mean_flow/interval_span", span);
    ensure_finite_metrics(CTX, &metrics)?;

    Ok(MeanFlowStepOutput {
        r,
        t,
        interval_span: span,
        u_target,
        adaptive_weight,
        mse_loss,
        loss,
        effective_potential_loss,
        one_step_nfe_residual,
        d_u_pred,
        metrics,
    })
}

/// Evaluates the fixed-weight MeanFlow surrogate `fixed_weight * (1 / D) * ||u_pred - u_target||_2^2`
/// (useful for explicit stop-gradient loss verification).
pub fn mean_flow_fixed_weight_surrogate(
    u_pred: &[f64],
    u_target: &[f64],
    fixed_weight: f64,
) -> FrameworkResult<f64> {
    if u_pred.is_empty() {
        return Err(FrameworkError::EmptyBatch("mean_flow_fixed_weight_surrogate"));
    }
    if u_pred.len() != u_target.len() {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{} u_target elements", u_pred.len()),
            actual: format!("{}", u_target.len()),
        });
    }
    ensure_finite_f64_slice("mean_flow_fixed_weight_surrogate::u_pred", u_pred)?;
    ensure_finite_f64_slice("mean_flow_fixed_weight_surrogate::u_target", u_target)?;
    ensure_finite_f64("mean_flow_fixed_weight_surrogate::fixed_weight", fixed_weight)?;
    let sum_sq: f64 = u_pred
        .iter()
        .zip(u_target.iter())
        .map(|(&a, &b)| {
            let d = a - b;
            d * d
        })
        .sum();
    ensure_finite_f64(
        "mean_flow_fixed_weight_surrogate::loss",
        fixed_weight * sum_sq / (u_pred.len() as f64),
    )
}

/// Stateful MeanFlow distillation trainer tracking running loss, 1-NFE velocity residual,
/// and lifecycle callbacks.
pub struct MeanFlowTrainer {
    cfg: MeanFlowConfig,
    callbacks: CallbackChain,
    total_steps: usize,
    mean_loss: f64,
    one_step_nfe_residual: f64,
    last_loss: f64,
    last_one_step_nfe_residual: f64,
}

impl MeanFlowTrainer {
    /// Creates a new [`MeanFlowTrainer`] after validating `cfg`.
    pub fn new(cfg: MeanFlowConfig) -> FrameworkResult<Self> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            callbacks: CallbackChain::new(),
            total_steps: 0,
            mean_loss: 0.0,
            one_step_nfe_residual: 0.0,
            last_loss: 0.0,
            last_one_step_nfe_residual: 0.0,
        })
    }

    /// Attaches a lifecycle callback receiving `TrainEvent::StepEnd` metrics.
    pub fn with_callback(mut self, cb: Arc<dyn Callback>) -> Self {
        self.callbacks.push(cb);
        self
    }

    /// Returns the active configuration.
    pub fn config(&self) -> &MeanFlowConfig {
        &self.cfg
    }

    /// Total number of completed `step_mean_flow` calls.
    pub fn total_steps(&self) -> usize {
        self.total_steps
    }

    /// Running mean adaptive MeanFlow loss across all steps.
    pub fn mean_loss(&self) -> f64 {
        self.mean_loss
    }

    /// Running mean 1-NFE RMS velocity residual across all steps.
    pub fn one_step_nfe_residual(&self) -> f64 {
        self.one_step_nfe_residual
    }

    /// Adaptive loss recorded on the most recent step.
    pub fn last_loss(&self) -> f64 {
        self.last_loss
    }

    /// 1-NFE RMS velocity residual recorded on the most recent step.
    pub fn last_one_step_nfe_residual(&self) -> f64 {
        self.last_one_step_nfe_residual
    }

    /// Resets running telemetry accumulators without changing configuration or callbacks.
    pub fn reset_telemetry(&mut self) {
        self.total_steps = 0;
        self.mean_loss = 0.0;
        self.one_step_nfe_residual = 0.0;
        self.last_loss = 0.0;
        self.last_one_step_nfe_residual = 0.0;
    }

    /// Executes one MeanFlow average-velocity distillation step, emits callbacks, and
    /// atomically updates trainer telemetry (`total_steps`, `mean_loss`, `one_step_nfe_residual`).
    pub fn step_mean_flow(
        &mut self,
        u_pred: &[f64],
        v_t: &[f64],
        jvp_du_dt: &[f64],
        r: f64,
        t: f64,
    ) -> FrameworkResult<MeanFlowStepOutput> {
        let out = mean_flow_step(u_pred, v_t, jvp_du_dt, r, t, &self.cfg)?;

        let next_step = self.total_steps + 1;
        let _ = self.callbacks.emit(TrainEvent::StepEnd {
            step: next_step,
            metrics: &out.metrics,
        })?;

        self.total_steps = next_step;
        let inv_steps = 1.0 / (self.total_steps as f64);
        self.mean_loss += (out.loss - self.mean_loss) * inv_steps;
        self.one_step_nfe_residual +=
            (out.one_step_nfe_residual - self.one_step_nfe_residual) * inv_steps;
        self.last_loss = out.loss;
        self.last_one_step_nfe_residual = out.one_step_nfe_residual;

        Ok(out)
    }
}
