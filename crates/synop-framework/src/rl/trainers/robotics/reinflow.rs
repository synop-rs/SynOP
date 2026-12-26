//! ReinFlow: Online RL for Flow Matching Robotics Policies (`ReinFlowTrainer`).
//!
//! Converts a `K`-step Flow Matching ODE denoising policy into a tractable Gaussian SDE
//! exploration policy by injecting learnable per-step exploration noise `sigma_k = exp(log_sigma_k) > 0`:
//!
//! - Exact diagonal Gaussian step log-probability:
//!   `log pi_theta(a_{k+1} | a_k, s, t_k) = -0.5 * sum_d ( ((a_{k+1,d} - mu_{k,d}) / sigma_{k,d})^2 + 2 * log_sigma_{k,d} + ln(2*pi) )`
//! - Trajectory log-probability summed over all `K` denoising steps:
//!   `log pi_theta(tau) = sum_{k=0}^{K-1} log pi_theta(a_{k+1} | a_k, s, t_k)`
//! - Exact diagonal Gaussian joint differential entropy:
//!   `H(pi_theta) = sum_{k=0}^{K-1} sum_{d=0}^{D-1} (log_sigma_{k,d} + 0.5 * (1 + ln(2*pi)))`
//! - PPO/GRPO clipped surrogate objective with entropy regularization (`-entropy_coef * H(pi)`)
//!   and optional reference-policy KL penalty (`kl_beta * KL`), yielding exact analytical
//!   gradients `(d_mu, d_log_sigma)` verified against central finite differences.
//!
//! Pure RL robotics trainer — belongs strictly under `crate::rl::trainers::robotics`.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap};
use crate::core::numeric::{ensure_finite_f64, ensure_finite_f64_slice, ensure_finite_metrics};
use crate::rl::advantage::GrpoGroupNormalizer;
use crate::rl::losses::{kl_divergence, KlEstimator};

const LN_2PI: f64 = 1.837_877_066_409_345_3;
const LOG_RATIO_CLAMP: f64 = 20.0;

/// Configuration for [`ReinFlowTrainer`].
#[derive(Debug, Clone, PartialEq)]
pub struct ReinFlowConfig {
    /// Lower PPO/GRPO ratio clip margin (`clip_low in (0, 1)` -> floor `1 - clip_low`).
    pub clip_low: f64,
    /// Upper PPO/GRPO ratio clip margin (`clip_high > 0` -> ceiling `1 + clip_high`).
    pub clip_high: f64,
    /// Entropy bonus weight (`>= 0.0`); subtracted from loss as `-entropy_coef * H(pi)`.
    pub entropy_coef: f64,
    /// Optional reference-policy KL penalty weight (`>= 0.0`).
    pub kl_beta: f64,
    /// Schulman KL estimator family (`K1`, `K2`, `K3`).
    pub kl_estimator: KlEstimator,
    /// Minimum allowed `log_sigma` (`>= -20.0`, prevents `sigma -> 0` singularity).
    pub min_log_sigma: f64,
    /// Maximum allowed `log_sigma` (`<= 10.0`, prevents `sigma -> inf` overflow).
    pub max_log_sigma: f64,
    /// Whether `step_group` uses Dr.GRPO (no std division) instead of standard GRPO normalization.
    pub use_dr_grpo: bool,
}

impl Default for ReinFlowConfig {
    fn default() -> Self {
        Self {
            clip_low: 0.2,
            clip_high: 0.2,
            entropy_coef: 0.01,
            kl_beta: 0.02,
            kl_estimator: KlEstimator::K3,
            min_log_sigma: -10.0,
            max_log_sigma: 2.0,
            use_dr_grpo: false,
        }
    }
}

impl ReinFlowConfig {
    /// Sets symmetric or asymmetric PPO/GRPO clip margins.
    pub fn with_clip_range(mut self, clip_low: f64, clip_high: f64) -> Self {
        self.clip_low = clip_low;
        self.clip_high = clip_high;
        self
    }

    /// Sets the Gaussian entropy regularization weight (`>= 0.0`).
    pub fn with_entropy_coef(mut self, entropy_coef: f64) -> Self {
        self.entropy_coef = entropy_coef;
        self
    }

    /// Sets the reference KL penalty coefficient (`>= 0.0`).
    pub fn with_kl_beta(mut self, kl_beta: f64) -> Self {
        self.kl_beta = kl_beta;
        self
    }

    /// Sets the KL estimator family.
    pub fn with_kl_estimator(mut self, kl_estimator: KlEstimator) -> Self {
        self.kl_estimator = kl_estimator;
        self
    }

    /// Sets valid `log_sigma` domain bounds (`-20.0 <= min < max <= 10.0`).
    pub fn with_log_sigma_bounds(mut self, min_log_sigma: f64, max_log_sigma: f64) -> Self {
        self.min_log_sigma = min_log_sigma;
        self.max_log_sigma = max_log_sigma;
        self
    }

    /// Validates all configuration invariants.
    pub fn validate(&self) -> FrameworkResult<()> {
        ensure_finite_f64("ReinFlowConfig::clip_low", self.clip_low)?;
        if self.clip_low <= 0.0 || self.clip_low >= 1.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "ReinFlowConfig::clip_low must be in (0, 1), got {}",
                self.clip_low
            )));
        }
        ensure_finite_f64("ReinFlowConfig::clip_high", self.clip_high)?;
        if self.clip_high <= 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "ReinFlowConfig::clip_high must be > 0, got {}",
                self.clip_high
            )));
        }
        ensure_finite_f64("ReinFlowConfig::entropy_coef", self.entropy_coef)?;
        if self.entropy_coef < 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "ReinFlowConfig::entropy_coef must be >= 0, got {}",
                self.entropy_coef
            )));
        }
        ensure_finite_f64("ReinFlowConfig::kl_beta", self.kl_beta)?;
        if self.kl_beta < 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "ReinFlowConfig::kl_beta must be >= 0, got {}",
                self.kl_beta
            )));
        }
        ensure_finite_f64("ReinFlowConfig::min_log_sigma", self.min_log_sigma)?;
        ensure_finite_f64("ReinFlowConfig::max_log_sigma", self.max_log_sigma)?;
        if self.min_log_sigma < -20.0
            || self.max_log_sigma > 10.0
            || self.min_log_sigma >= self.max_log_sigma
        {
            return Err(FrameworkError::InvalidConfig(format!(
                "ReinFlowConfig log_sigma bounds must satisfy -20 <= min < max <= 10, got [{}, {}]",
                self.min_log_sigma, self.max_log_sigma
            )));
        }
        Ok(())
    }
}

/// Output of a single ReinFlow SDE trajectory surrogate evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct ReinFlowStepOutput {
    /// Total Gaussian log-probability summed over all `K` denoising steps.
    pub total_log_prob: f64,
    /// Per-step Gaussian log-probabilities (`len == K`).
    pub per_step_log_probs: Vec<f64>,
    /// Importance sampling ratio `exp(clamp(new_log_prob - old_log_prob, -20, 20))`.
    pub importance_ratio: f64,
    /// Whether the PPO/GRPO ratio clip was active.
    pub clipped: bool,
    /// Clipped policy surrogate loss `-min(r * A, clip(r) * A)`.
    pub policy_loss: f64,
    /// Exact joint diagonal Gaussian differential entropy `H(pi_theta)`.
    pub entropy: f64,
    /// Reference-policy KL divergence (`0.0` if `ref_log_prob` is `None`).
    pub kl_loss: f64,
    /// Approximate on-policy KL `(r - 1) - log_ratio`.
    pub approx_kl: f64,
    /// Total objective `policy_loss - entropy_coef * entropy + kl_beta * kl_loss`.
    pub total_loss: f64,
    /// Exact analytical gradient `d(total_loss) / d(mu[k][d])`.
    pub d_mu: Vec<Vec<f64>>,
    /// Exact analytical gradient `d(total_loss) / d(log_sigma[k][d])`.
    pub d_log_sigma: Vec<Vec<f64>>,
    /// Structured scalar metrics emitted for this trajectory.
    pub metrics: MetricMap,
}

/// Trajectory input for group-relative GRPO updates via [`ReinFlowTrainer::step_group`].
#[derive(Debug, Clone, Copy)]
pub struct ReinFlowTrajectoryInput<'a> {
    /// Group identifier shared by rollouts from the same initial state/prompt.
    pub group_id: u64,
    /// Episode / chunk return used to compute group-relative advantage.
    pub reward: f64,
    /// Per-step predicted ODE->SDE means `mu[k][d]`.
    pub mu: &'a [&'a [f64]],
    /// Per-step learnable log-standard-deviations `log_sigma[k][d]`.
    pub log_sigma: &'a [&'a [f64]],
    /// Sampled SDE trajectory actions `a_{k+1}[d]` at each denoising step `k`.
    pub next_actions: &'a [&'a [f64]],
    /// Behavior policy trajectory log-probability recorded during rollout.
    pub old_log_prob: f64,
    /// Optional reference policy trajectory log-probability for KL anchoring.
    pub ref_log_prob: Option<f64>,
}

/// Group-level aggregate report returned by [`ReinFlowTrainer::step_group`].
#[derive(Debug, Clone, PartialEq)]
pub struct ReinFlowGroupReport {
    /// 1-based trainer step index after recording this update.
    pub step: usize,
    /// Group-normalized advantages assigned to each trajectory.
    pub advantages: Vec<f64>,
    /// Per-trajectory outputs (with gradients scaled by `1 / group_batch_size` for mean loss).
    pub trajectory_outputs: Vec<ReinFlowStepOutput>,
    /// Mean total loss across all trajectories in the batch.
    pub mean_total_loss: f64,
    /// Mean policy surrogate loss.
    pub mean_policy_loss: f64,
    /// Mean Gaussian trajectory entropy.
    pub mean_entropy: f64,
    /// Mean reference KL divergence.
    pub mean_kl: f64,
    /// Fraction of trajectories with active ratio clipping.
    pub clip_fraction: f64,
    /// Mean trajectory reward before group normalization.
    pub mean_reward: f64,
    /// Structured scalar metrics emitted to callbacks.
    pub metrics: MetricMap,
}

#[inline]
fn kl_grad_wrt_log_pi(log_pi: f64, log_ref: f64, kind: KlEstimator) -> f64 {
    match kind {
        KlEstimator::K1 => 1.0,
        KlEstimator::K2 => log_pi - log_ref,
        KlEstimator::K3 => {
            let diff = log_ref - log_pi;
            if diff <= -LOG_RATIO_CLAMP || diff >= LOG_RATIO_CLAMP {
                1.0
            } else {
                1.0 - diff.exp()
            }
        }
    }
}

fn validate_trajectory_slices(
    ctx: &'static str,
    mu: &[&[f64]],
    log_sigma: &[&[f64]],
    next_actions: &[&[f64]],
    bounds: Option<(f64, f64)>,
) -> FrameworkResult<(usize, usize)> {
    let num_steps = mu.len();
    if num_steps == 0 {
        return Err(FrameworkError::EmptyBatch(ctx));
    }
    if log_sigma.len() != num_steps || next_actions.len() != num_steps {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{num_steps} denoising steps across mu, log_sigma, next_actions"),
            actual: format!(
                "log_sigma={}, next_actions={}",
                log_sigma.len(),
                next_actions.len()
            ),
        });
    }
    let action_dim = mu[0].len();
    if action_dim == 0 {
        return Err(FrameworkError::EmptyBatch(ctx));
    }

    for k in 0..num_steps {
        if mu[k].len() != action_dim
            || log_sigma[k].len() != action_dim
            || next_actions[k].len() != action_dim
        {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{action_dim} action dims at step {k}"),
                actual: format!(
                    "mu={}, log_sigma={}, next_actions={}",
                    mu[k].len(),
                    log_sigma[k].len(),
                    next_actions[k].len()
                ),
            });
        }
        ensure_finite_f64_slice("reinflow::mu", mu[k])?;
        ensure_finite_f64_slice("reinflow::log_sigma", log_sigma[k])?;
        ensure_finite_f64_slice("reinflow::next_actions", next_actions[k])?;
        if let Some((lo, hi)) = bounds {
            for (d, &ls) in log_sigma[k].iter().enumerate() {
                if ls < lo || ls > hi {
                    return Err(FrameworkError::InvalidConfig(format!(
                        "{ctx}: log_sigma[{k}][{d}]={ls} outside allowed [{lo}, {hi}]"
                    )));
                }
            }
        }
    }

    Ok((num_steps, action_dim))
}

/// Computes exact diagonal Gaussian log-probability summed over all `K` ODE->SDE steps:
/// `log pi(a_{k+1} | a_k, s, t_k) = -0.5 * sum_d (((a_{k+1,d} - mu_{k,d}) / sigma_{k,d})^2 + 2*log_sigma_{k,d} + ln(2*pi))`.
pub fn reinflow_gaussian_log_prob(
    mu: &[&[f64]],
    log_sigma: &[&[f64]],
    next_actions: &[&[f64]],
) -> FrameworkResult<(f64, Vec<f64>)> {
    let (num_steps, action_dim) = validate_trajectory_slices(
        "reinflow_gaussian_log_prob",
        mu,
        log_sigma,
        next_actions,
        Some((-20.0, 10.0)),
    )?;

    let mut per_step = Vec::with_capacity(num_steps);
    let mut total = 0.0;
    for k in 0..num_steps {
        let mut step_sum = 0.0;
        for d in 0..action_dim {
            let ls = log_sigma[k][d];
            let inv_var = (-2.0 * ls).exp();
            let diff = next_actions[k][d] - mu[k][d];
            step_sum += -0.5 * (diff * diff * inv_var + 2.0 * ls + LN_2PI);
        }
        let step_lp = ensure_finite_f64("reinflow_gaussian_log_prob::step_lp", step_sum)?;
        per_step.push(step_lp);
        total += step_lp;
    }
    let total = ensure_finite_f64("reinflow_gaussian_log_prob::total", total)?;
    Ok((total, per_step))
}

/// Evaluates the ReinFlow PPO/GRPO clipped surrogate objective with entropy regularization
/// and exact analytical gradients `(d_mu, d_log_sigma)`.
pub fn reinflow_step_loss(
    mu: &[&[f64]],
    log_sigma: &[&[f64]],
    next_actions: &[&[f64]],
    old_log_prob: f64,
    advantage: f64,
    ref_log_prob: Option<f64>,
    cfg: &ReinFlowConfig,
) -> FrameworkResult<ReinFlowStepOutput> {
    const CTX: &str = "reinflow_step_loss";
    cfg.validate()?;

    let (num_steps, action_dim) = validate_trajectory_slices(
        CTX,
        mu,
        log_sigma,
        next_actions,
        Some((cfg.min_log_sigma, cfg.max_log_sigma)),
    )?;
    ensure_finite_f64("reinflow_step_loss::old_log_prob", old_log_prob)?;
    ensure_finite_f64("reinflow_step_loss::advantage", advantage)?;
    if let Some(rlp) = ref_log_prob {
        ensure_finite_f64("reinflow_step_loss::ref_log_prob", rlp)?;
    }

    let mut per_step_log_probs = Vec::with_capacity(num_steps);
    let mut total_log_prob = 0.0;
    let mut entropy = 0.0;
    let mut d_logp_d_mu = Vec::with_capacity(num_steps);
    let mut d_logp_d_log_sigma = Vec::with_capacity(num_steps);

    for k in 0..num_steps {
        let mut step_lp = 0.0;
        let mut g_mu = Vec::with_capacity(action_dim);
        let mut g_ls = Vec::with_capacity(action_dim);
        for d in 0..action_dim {
            let ls = log_sigma[k][d];
            let inv_var = (-2.0 * ls).exp();
            let diff = next_actions[k][d] - mu[k][d];
            let z_sq = diff * diff * inv_var;
            step_lp += -0.5 * (z_sq + 2.0 * ls + LN_2PI);
            entropy += ls + 0.5 * (1.0 + LN_2PI);
            // d(log pi) / d(mu) = (a - mu) / sigma^2
            g_mu.push(diff * inv_var);
            // d(log pi) / d(log_sigma) = (a - mu)^2 / sigma^2 - 1
            g_ls.push(z_sq - 1.0);
        }
        let step_lp = ensure_finite_f64("reinflow_step_loss::step_lp", step_lp)?;
        per_step_log_probs.push(step_lp);
        total_log_prob += step_lp;
        d_logp_d_mu.push(g_mu);
        d_logp_d_log_sigma.push(g_ls);
    }

    let total_log_prob = ensure_finite_f64("reinflow_step_loss::total_log_prob", total_log_prob)?;
    let entropy = ensure_finite_f64("reinflow_step_loss::entropy", entropy)?;

    let raw_log_ratio = total_log_prob - old_log_prob;
    let log_ratio = raw_log_ratio.clamp(-LOG_RATIO_CLAMP, LOG_RATIO_CLAMP);
    let ratio_clamped_by_exp = raw_log_ratio.abs() >= LOG_RATIO_CLAMP;
    let ratio = log_ratio.exp();
    let clipped_ratio = ratio.clamp(1.0 - cfg.clip_low, 1.0 + cfg.clip_high);

    let surr1 = ratio * advantage;
    let surr2 = clipped_ratio * advantage;
    let use_clipped = surr2 < surr1;
    let clipped = (ratio - clipped_ratio).abs() > 1e-12;
    let policy_loss = ensure_finite_f64("reinflow_step_loss::policy_loss", -surr1.min(surr2))?;
    let approx_kl = ensure_finite_f64(
        "reinflow_step_loss::approx_kl",
        (ratio - 1.0) - log_ratio,
    )?;

    let mut d_loss_d_log_pi = if use_clipped || ratio_clamped_by_exp {
        0.0
    } else {
        -ratio * advantage
    };

    let kl_loss = if let Some(ref_lp) = ref_log_prob {
        let kl = ensure_finite_f64(
            "reinflow_step_loss::kl_loss",
            kl_divergence(total_log_prob, ref_lp, cfg.kl_estimator),
        )?;
        d_loss_d_log_pi += cfg.kl_beta * kl_grad_wrt_log_pi(total_log_prob, ref_lp, cfg.kl_estimator);
        kl
    } else {
        0.0
    };

    let total_loss = ensure_finite_f64(
        "reinflow_step_loss::total_loss",
        policy_loss - cfg.entropy_coef * entropy + cfg.kl_beta * kl_loss,
    )?;

    let mut d_mu = Vec::with_capacity(num_steps);
    let mut d_log_sigma = Vec::with_capacity(num_steps);
    for k in 0..num_steps {
        let step_d_mu: Vec<f64> = d_logp_d_mu[k]
            .iter()
            .map(|&g| d_loss_d_log_pi * g)
            .collect();
        let step_d_ls: Vec<f64> = d_logp_d_log_sigma[k]
            .iter()
            .map(|&g| d_loss_d_log_pi * g - cfg.entropy_coef)
            .collect();
        ensure_finite_f64_slice("reinflow_step_loss::d_mu", &step_d_mu)?;
        ensure_finite_f64_slice("reinflow_step_loss::d_log_sigma", &step_d_ls)?;
        d_mu.push(step_d_mu);
        d_log_sigma.push(step_d_ls);
    }

    let mut metrics = MetricMap::new();
    metrics.insert("reinflow/total_loss", total_loss);
    metrics.insert("reinflow/policy_loss", policy_loss);
    metrics.insert("reinflow/entropy", entropy);
    metrics.insert("reinflow/kl_loss", kl_loss);
    metrics.insert("reinflow/approx_kl", approx_kl);
    metrics.insert("reinflow/importance_ratio", ratio);
    metrics.insert("reinflow/clipped", if clipped { 1.0 } else { 0.0 });
    ensure_finite_metrics(CTX, &metrics)?;

    Ok(ReinFlowStepOutput {
        total_log_prob,
        per_step_log_probs,
        importance_ratio: ratio,
        clipped,
        policy_loss,
        entropy,
        kl_loss,
        approx_kl,
        total_loss,
        d_mu,
        d_log_sigma,
        metrics,
    })
}

/// Stateful ReinFlow online RL trainer for Flow Matching robotics policies.
pub struct ReinFlowTrainer {
    cfg: ReinFlowConfig,
    callbacks: CallbackChain,
    total_steps: usize,
    total_trajectories: usize,
    mean_loss: f64,
    mean_entropy: f64,
    mean_clip_fraction: f64,
    mean_approx_kl: f64,
    last_total_loss: f64,
}

impl ReinFlowTrainer {
    /// Creates a new [`ReinFlowTrainer`] after validating `cfg`.
    pub fn new(cfg: ReinFlowConfig) -> FrameworkResult<Self> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            callbacks: CallbackChain::new(),
            total_steps: 0,
            total_trajectories: 0,
            mean_loss: 0.0,
            mean_entropy: 0.0,
            mean_clip_fraction: 0.0,
            mean_approx_kl: 0.0,
            last_total_loss: 0.0,
        })
    }

    /// Attaches a lifecycle callback receiving `TrainEvent::StepEnd` metrics.
    pub fn with_callback(mut self, cb: Arc<dyn Callback>) -> Self {
        self.callbacks.push(cb);
        self
    }

    /// Returns the active configuration.
    pub fn config(&self) -> &ReinFlowConfig {
        &self.cfg
    }

    /// Total number of completed trainer steps.
    pub fn total_steps(&self) -> usize {
        self.total_steps
    }

    /// Cumulative trajectories processed across all steps.
    pub fn total_trajectories(&self) -> usize {
        self.total_trajectories
    }

    /// Running mean total loss across steps.
    pub fn mean_loss(&self) -> f64 {
        self.mean_loss
    }

    /// Running mean Gaussian trajectory entropy across steps.
    pub fn mean_entropy(&self) -> f64 {
        self.mean_entropy
    }

    /// Running mean ratio clip fraction across steps.
    pub fn mean_clip_fraction(&self) -> f64 {
        self.mean_clip_fraction
    }

    /// Running mean approximate on-policy KL across steps.
    pub fn mean_approx_kl(&self) -> f64 {
        self.mean_approx_kl
    }

    /// Total loss recorded on the most recent step.
    pub fn last_total_loss(&self) -> f64 {
        self.last_total_loss
    }

    /// Resets running telemetry accumulators without changing configuration or callbacks.
    pub fn reset_telemetry(&mut self) {
        self.total_steps = 0;
        self.total_trajectories = 0;
        self.mean_loss = 0.0;
        self.mean_entropy = 0.0;
        self.mean_clip_fraction = 0.0;
        self.mean_approx_kl = 0.0;
        self.last_total_loss = 0.0;
    }

    /// Executes one single-trajectory PPO/GRPO ReinFlow step and atomically updates telemetry.
    pub fn step_trajectory(
        &mut self,
        mu: &[&[f64]],
        log_sigma: &[&[f64]],
        next_actions: &[&[f64]],
        old_log_prob: f64,
        advantage: f64,
        ref_log_prob: Option<f64>,
    ) -> FrameworkResult<ReinFlowStepOutput> {
        let out = reinflow_step_loss(
            mu,
            log_sigma,
            next_actions,
            old_log_prob,
            advantage,
            ref_log_prob,
            &self.cfg,
        )?;

        let next_step = self.total_steps + 1;
        let _ = self.callbacks.emit(TrainEvent::StepEnd {
            step: next_step,
            metrics: &out.metrics,
        })?;

        self.total_steps = next_step;
        self.total_trajectories += 1;
        let inv_steps = 1.0 / (self.total_steps as f64);
        let clip_f = if out.clipped { 1.0 } else { 0.0 };
        self.mean_loss += (out.total_loss - self.mean_loss) * inv_steps;
        self.mean_entropy += (out.entropy - self.mean_entropy) * inv_steps;
        self.mean_clip_fraction += (clip_f - self.mean_clip_fraction) * inv_steps;
        self.mean_approx_kl += (out.approx_kl - self.mean_approx_kl) * inv_steps;
        self.last_total_loss = out.total_loss;

        Ok(out)
    }

    /// Executes one group-relative GRPO ReinFlow update over a batch of SDE trajectories,
    /// computing group-normalized advantages from trajectory rewards.
    pub fn step_group(
        &mut self,
        trajectories: &[ReinFlowTrajectoryInput<'_>],
    ) -> FrameworkResult<ReinFlowGroupReport> {
        const CTX: &str = "ReinFlowTrainer::step_group";
        if trajectories.is_empty() {
            return Err(FrameworkError::EmptyBatch(CTX));
        }

        let mut group_ids = Vec::with_capacity(trajectories.len());
        let mut rewards_f32 = Vec::with_capacity(trajectories.len());
        let mut reward_sum = 0.0;
        for traj in trajectories {
            let r = ensure_finite_f64("ReinFlowTrainer::reward", traj.reward)?;
            group_ids.push(traj.group_id);
            rewards_f32.push(r as f32);
            reward_sum += r;
        }

        let normalizer = if self.cfg.use_dr_grpo {
            GrpoGroupNormalizer::dr_grpo()
        } else {
            GrpoGroupNormalizer::standard()
        };
        let advs_f32 = normalizer.compute(&group_ids, &rewards_f32)?;
        let advantages: Vec<f64> = advs_f32.iter().map(|&a| a as f64).collect();

        let inv_n = 1.0 / (trajectories.len() as f64);
        let mut outputs = Vec::with_capacity(trajectories.len());
        let mut total_loss_acc = 0.0;
        let mut policy_loss_acc = 0.0;
        let mut entropy_acc = 0.0;
        let mut kl_acc = 0.0;
        let mut approx_kl_acc = 0.0;
        let mut clipped_count = 0usize;

        for (traj, &adv) in trajectories.iter().zip(advantages.iter()) {
            let mut out = reinflow_step_loss(
                traj.mu,
                traj.log_sigma,
                traj.next_actions,
                traj.old_log_prob,
                adv,
                traj.ref_log_prob,
                &self.cfg,
            )?;
            total_loss_acc += out.total_loss;
            policy_loss_acc += out.policy_loss;
            entropy_acc += out.entropy;
            kl_acc += out.kl_loss;
            approx_kl_acc += out.approx_kl;
            if out.clipped {
                clipped_count += 1;
            }
            for row in &mut out.d_mu {
                for g in row.iter_mut() {
                    *g *= inv_n;
                }
            }
            for row in &mut out.d_log_sigma {
                for g in row.iter_mut() {
                    *g *= inv_n;
                }
            }
            outputs.push(out);
        }

        let mean_total_loss =
            ensure_finite_f64("ReinFlowTrainer::mean_total_loss", total_loss_acc * inv_n)?;
        let mean_policy_loss =
            ensure_finite_f64("ReinFlowTrainer::mean_policy_loss", policy_loss_acc * inv_n)?;
        let mean_entropy =
            ensure_finite_f64("ReinFlowTrainer::mean_entropy", entropy_acc * inv_n)?;
        let mean_kl = ensure_finite_f64("ReinFlowTrainer::mean_kl", kl_acc * inv_n)?;
        let mean_approx_kl =
            ensure_finite_f64("ReinFlowTrainer::mean_approx_kl", approx_kl_acc * inv_n)?;
        let clip_fraction = (clipped_count as f64) * inv_n;
        let mean_reward = ensure_finite_f64("ReinFlowTrainer::mean_reward", reward_sum * inv_n)?;

        let mut metrics = MetricMap::new();
        metrics.insert("reinflow/total_loss", mean_total_loss);
        metrics.insert("reinflow/policy_loss", mean_policy_loss);
        metrics.insert("reinflow/entropy", mean_entropy);
        metrics.insert("reinflow/kl_loss", mean_kl);
        metrics.insert("reinflow/approx_kl", mean_approx_kl);
        metrics.insert("reinflow/clip_fraction", clip_fraction);
        metrics.insert("reinflow/reward_mean", mean_reward);
        ensure_finite_metrics(CTX, &metrics)?;

        let next_step = self.total_steps + 1;
        let _ = self.callbacks.emit(TrainEvent::StepEnd {
            step: next_step,
            metrics: &metrics,
        })?;

        self.total_steps = next_step;
        self.total_trajectories += trajectories.len();
        let inv_steps = 1.0 / (self.total_steps as f64);
        self.mean_loss += (mean_total_loss - self.mean_loss) * inv_steps;
        self.mean_entropy += (mean_entropy - self.mean_entropy) * inv_steps;
        self.mean_clip_fraction += (clip_fraction - self.mean_clip_fraction) * inv_steps;
        self.mean_approx_kl += (mean_approx_kl - self.mean_approx_kl) * inv_steps;
        self.last_total_loss = mean_total_loss;

        Ok(ReinFlowGroupReport {
            step: next_step,
            advantages,
            trajectory_outputs: outputs,
            mean_total_loss,
            mean_policy_loss,
            mean_entropy,
            mean_kl,
            clip_fraction,
            mean_reward,
            metrics,
        })
    }
}
