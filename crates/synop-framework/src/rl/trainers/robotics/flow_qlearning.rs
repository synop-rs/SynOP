//! Flow Q-Learning (`FlowQlearningTrainer` / FQL — ICML 2025, Park, Li & Levine).
//!
//! Eliminates unstable backpropagation-through-time (BPTT) across multi-step flow ODEs
//! via the exact 3-term FQL update:
//!
//! 1. Multi-step Flow BC loss on replay/expert actions:
//!    `L_bc = (1 / D) * ||v_pred - (a1_data - a0_noise)||_2^2` -> exact `d_v_pred`.
//! 2. Bellman TD critic loss:
//!    `L_q = (q_pred - (reward + gamma * (1 - done) * next_target_q))^2` -> exact `d_q_pred`.
//! 3. One-step distilled actor loss (zero ODE backprop!):
//!    `L_pi1 = -q_1step + alpha_distill * (1 / D) * ||a_1step - a_flow_sg||_2^2` ->
//!    exact analytical gradient `d_a_1step = -d_q_da + alpha_distill * (2 / D) * (a_1step - a_flow_sg)`.
//!
//! Pure offline/online RL robotics trainer — belongs strictly under `crate::rl::trainers::robotics`.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap};
use crate::core::numeric::{ensure_finite_f64, ensure_finite_f64_slice, ensure_finite_metrics};

/// Configuration for [`FlowQlearningTrainer`].
#[derive(Debug, Clone, PartialEq)]
pub struct FlowQlearningConfig {
    /// Bellman discount factor `gamma in [0.0, 1.0]`.
    pub gamma: f64,
    /// Distillation regularization coefficient `alpha_distill >= 0.0` anchoring the 1-step
    /// actor to the stop-gradient multi-step flow ODE output `a_flow_sg`.
    pub alpha_distill: f64,
    /// Loss weight on Flow BC term (`>= 0.0`).
    pub bc_weight: f64,
    /// Loss weight on Bellman TD critic term (`>= 0.0`).
    pub critic_weight: f64,
    /// Loss weight on 1-step distilled actor term (`>= 0.0`).
    pub actor_weight: f64,
}

impl Default for FlowQlearningConfig {
    fn default() -> Self {
        Self {
            gamma: 0.99,
            alpha_distill: 10.0,
            bc_weight: 1.0,
            critic_weight: 1.0,
            actor_weight: 1.0,
        }
    }
}

impl FlowQlearningConfig {
    /// Sets the Bellman discount factor `gamma in [0.0, 1.0]`.
    pub fn with_gamma(mut self, gamma: f64) -> Self {
        self.gamma = gamma;
        self
    }

    /// Sets the 1-step actor flow-distillation coefficient `alpha_distill >= 0.0`.
    pub fn with_alpha_distill(mut self, alpha_distill: f64) -> Self {
        self.alpha_distill = alpha_distill;
        self
    }

    /// Sets individual term weights `(bc_weight, critic_weight, actor_weight)`.
    pub fn with_term_weights(
        mut self,
        bc_weight: f64,
        critic_weight: f64,
        actor_weight: f64,
    ) -> Self {
        self.bc_weight = bc_weight;
        self.critic_weight = critic_weight;
        self.actor_weight = actor_weight;
        self
    }

    /// Validates all configuration invariants.
    pub fn validate(&self) -> FrameworkResult<()> {
        ensure_finite_f64("FlowQlearningConfig::gamma", self.gamma)?;
        if !(0.0..=1.0).contains(&self.gamma) {
            return Err(FrameworkError::InvalidConfig(format!(
                "FlowQlearningConfig::gamma must be in [0, 1], got {}",
                self.gamma
            )));
        }
        ensure_finite_f64("FlowQlearningConfig::alpha_distill", self.alpha_distill)?;
        if self.alpha_distill < 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "FlowQlearningConfig::alpha_distill must be >= 0, got {}",
                self.alpha_distill
            )));
        }
        ensure_finite_f64("FlowQlearningConfig::bc_weight", self.bc_weight)?;
        if self.bc_weight < 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "FlowQlearningConfig::bc_weight must be >= 0, got {}",
                self.bc_weight
            )));
        }
        ensure_finite_f64("FlowQlearningConfig::critic_weight", self.critic_weight)?;
        if self.critic_weight < 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "FlowQlearningConfig::critic_weight must be >= 0, got {}",
                self.critic_weight
            )));
        }
        ensure_finite_f64("FlowQlearningConfig::actor_weight", self.actor_weight)?;
        if self.actor_weight < 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "FlowQlearningConfig::actor_weight must be >= 0, got {}",
                self.actor_weight
            )));
        }
        Ok(())
    }
}

/// Inputs for a single 3-term Flow Q-Learning step.
#[derive(Debug, Clone, Copy)]
pub struct FqlStepInput<'a> {
    /// Multi-step flow policy velocity prediction `v_theta(a_t, s, t)` (`len == D`).
    pub v_pred: &'a [f64],
    /// Initial Gaussian noise action `a_0` (`len == D`).
    pub a0_noise: &'a [f64],
    /// Replay/expert action `a_1` (`len == D`).
    pub a1_data: &'a [f64],
    /// Online critic prediction `Q_psi(s, a)` on replay transition.
    pub q_pred: f64,
    /// Observed transition reward `r`.
    pub reward: f64,
    /// Episode termination flag `d` (`true` zeros bootstrap term).
    pub done: bool,
    /// Target critic prediction `Q_{psi_bar}(s', a')` (stop-gradient).
    pub next_target_q: f64,
    /// One-step distilled actor output `a_1step = pi_1(s, z)` (`len == D`).
    pub a_1step: &'a [f64],
    /// Stop-gradient multi-step flow ODE action `a_flow_sg = sg(ODE_K(v_theta; s, z))` (`len == D`).
    pub a_flow_sg: &'a [f64],
    /// Critic value `Q_psi(s, a_1step)` evaluated at the 1-step actor action.
    pub q_1step: f64,
    /// Critic action gradient `d Q_psi(s, a) / d a` evaluated at `a_1step` (`len == D`).
    pub d_q_da: &'a [f64],
}

/// Output of a single 3-term Flow Q-Learning step with exact analytical gradients.
#[derive(Debug, Clone, PartialEq)]
pub struct FqlStepOutput {
    /// Flow BC velocity MSE `(1 / D) * ||v_pred - (a1 - a0)||_2^2`.
    pub bc_loss: f64,
    /// Bellman TD target `y = reward + gamma * (1 - done) * next_target_q`.
    pub td_target: f64,
    /// TD error `q_pred - td_target`.
    pub td_error: f64,
    /// Critic Bellman MSE `(q_pred - td_target)^2`.
    pub critic_loss: f64,
    /// Unweighted 1-step distillation MSE `(1 / D) * ||a_1step - a_flow_sg||_2^2`.
    pub distill_mse: f64,
    /// One-step distilled actor loss `-q_1step + alpha_distill * distill_mse`.
    pub actor_loss: f64,
    /// Weighted combined loss `bc_weight * bc_loss + critic_weight * critic_loss + actor_weight * actor_loss`.
    pub total_loss: f64,
    /// Exact analytical gradient `d(total_loss) / d(v_pred)`.
    pub d_v_pred: Vec<f64>,
    /// Exact analytical gradient `d(total_loss) / d(q_pred)`.
    pub d_q_pred: f64,
    /// Exact analytical gradient `d(total_loss) / d(a_1step)` (zero ODE backprop!).
    pub d_a_1step: Vec<f64>,
    /// Structured scalar metrics emitted for this step.
    pub metrics: MetricMap,
}

/// Aggregate batch report returned by [`FlowQlearningTrainer::step_fql_batch`].
#[derive(Debug, Clone, PartialEq)]
pub struct FqlBatchReport {
    /// 1-based trainer step index after recording this batch.
    pub step: usize,
    /// Per-item outputs (gradients scaled by `1 / batch_size` for batch mean loss).
    pub item_outputs: Vec<FqlStepOutput>,
    /// Batch mean Flow BC loss.
    pub mean_bc_loss: f64,
    /// Batch mean Bellman critic loss.
    pub mean_critic_loss: f64,
    /// Batch mean 1-step distilled actor loss.
    pub mean_actor_loss: f64,
    /// Batch mean 1-step distillation MSE.
    pub mean_distill_mse: f64,
    /// Batch mean combined total loss.
    pub mean_total_loss: f64,
    /// Batch mean `Q(s, a_1step)`.
    pub mean_q_1step: f64,
    /// Structured scalar metrics emitted to callbacks.
    pub metrics: MetricMap,
}

/// Computes the linear rectified-flow action interpolant `a_t = (1 - t) * a_0 + t * a_1`
/// for `t in [0.0, 1.0]`.
pub fn flow_bc_interpolant(a0_noise: &[f64], a1_data: &[f64], t: f64) -> FrameworkResult<Vec<f64>> {
    if a0_noise.is_empty() {
        return Err(FrameworkError::EmptyBatch("flow_bc_interpolant"));
    }
    if a0_noise.len() != a1_data.len() {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{} a1_data dims", a0_noise.len()),
            actual: format!("{}", a1_data.len()),
        });
    }
    ensure_finite_f64_slice("flow_bc_interpolant::a0_noise", a0_noise)?;
    ensure_finite_f64_slice("flow_bc_interpolant::a1_data", a1_data)?;
    ensure_finite_f64("flow_bc_interpolant::t", t)?;
    if !(0.0..=1.0).contains(&t) {
        return Err(FrameworkError::InvalidConfig(format!(
            "flow_bc_interpolant: t must be in [0, 1], got {t}"
        )));
    }
    let one_minus_t = 1.0 - t;
    let out: Vec<f64> = a0_noise
        .iter()
        .zip(a1_data.iter())
        .map(|(&a0, &a1)| one_minus_t * a0 + t * a1)
        .collect();
    ensure_finite_f64_slice("flow_bc_interpolant::out", &out)?;
    Ok(out)
}

/// Evaluates one exact 3-term FQL step (Flow BC + Bellman TD Critic + 1-Step Distilled Actor)
/// and returns exact analytical gradients `d_v_pred`, `d_q_pred`, and `d_a_1step`.
pub fn fql_step(input: &FqlStepInput<'_>, cfg: &FlowQlearningConfig) -> FrameworkResult<FqlStepOutput> {
    const CTX: &str = "fql_step";
    cfg.validate()?;

    let dim = input.v_pred.len();
    if dim == 0 {
        return Err(FrameworkError::EmptyBatch(CTX));
    }
    if input.a0_noise.len() != dim
        || input.a1_data.len() != dim
        || input.a_1step.len() != dim
        || input.a_flow_sg.len() != dim
        || input.d_q_da.len() != dim
    {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("all action/velocity slices length {dim}"),
            actual: format!(
                "a0={}, a1={}, a_1step={}, a_flow_sg={}, d_q_da={}",
                input.a0_noise.len(),
                input.a1_data.len(),
                input.a_1step.len(),
                input.a_flow_sg.len(),
                input.d_q_da.len()
            ),
        });
    }

    ensure_finite_f64_slice("fql_step::v_pred", input.v_pred)?;
    ensure_finite_f64_slice("fql_step::a0_noise", input.a0_noise)?;
    ensure_finite_f64_slice("fql_step::a1_data", input.a1_data)?;
    ensure_finite_f64("fql_step::q_pred", input.q_pred)?;
    ensure_finite_f64("fql_step::reward", input.reward)?;
    ensure_finite_f64("fql_step::next_target_q", input.next_target_q)?;
    ensure_finite_f64_slice("fql_step::a_1step", input.a_1step)?;
    ensure_finite_f64_slice("fql_step::a_flow_sg", input.a_flow_sg)?;
    ensure_finite_f64("fql_step::q_1step", input.q_1step)?;
    ensure_finite_f64_slice("fql_step::d_q_da", input.d_q_da)?;

    let inv_dim = 1.0 / (dim as f64);

    // 1. Multi-step Flow BC loss: (1 / D) * ||v_pred - (a1 - a0)||_2^2.
    let mut bc_sq_sum = 0.0;
    let mut d_v_pred = Vec::with_capacity(dim);
    let bc_grad_scale = cfg.bc_weight * 2.0 * inv_dim;
    for i in 0..dim {
        let v_target = input.a1_data[i] - input.a0_noise[i];
        let diff = input.v_pred[i] - v_target;
        bc_sq_sum += diff * diff;
        d_v_pred.push(bc_grad_scale * diff);
    }
    let bc_loss = ensure_finite_f64("fql_step::bc_loss", bc_sq_sum * inv_dim)?;
    ensure_finite_f64_slice("fql_step::d_v_pred", &d_v_pred)?;

    // 2. Bellman TD critic loss: (q_pred - (r + gamma * (1 - d) * next_target_q))^2.
    let not_done = if input.done { 0.0 } else { 1.0 };
    let td_target = ensure_finite_f64(
        "fql_step::td_target",
        input.reward + cfg.gamma * not_done * input.next_target_q,
    )?;
    let td_error = ensure_finite_f64("fql_step::td_error", input.q_pred - td_target)?;
    let critic_loss = ensure_finite_f64("fql_step::critic_loss", td_error * td_error)?;
    let d_q_pred = ensure_finite_f64("fql_step::d_q_pred", cfg.critic_weight * 2.0 * td_error)?;

    // 3. One-step distilled actor loss (zero ODE backprop!):
    // L_pi1 = -Q(s, a_1step) + alpha_distill * (1 / D) * ||a_1step - a_flow_sg||_2^2
    // d(actor_weight * L_pi1) / d(a_1step[i]) = actor_weight * (-d_q_da[i] + alpha_distill * (2 / D) * (a_1step[i] - a_flow_sg[i]))
    let mut distill_sq_sum = 0.0;
    let mut d_a_1step = Vec::with_capacity(dim);
    let distill_grad_scale = cfg.alpha_distill * 2.0 * inv_dim;
    for i in 0..dim {
        let diff = input.a_1step[i] - input.a_flow_sg[i];
        distill_sq_sum += diff * diff;
        d_a_1step.push(cfg.actor_weight * (-input.d_q_da[i] + distill_grad_scale * diff));
    }
    let distill_mse = ensure_finite_f64("fql_step::distill_mse", distill_sq_sum * inv_dim)?;
    let actor_loss = ensure_finite_f64(
        "fql_step::actor_loss",
        -input.q_1step + cfg.alpha_distill * distill_mse,
    )?;
    ensure_finite_f64_slice("fql_step::d_a_1step", &d_a_1step)?;

    let total_loss = ensure_finite_f64(
        "fql_step::total_loss",
        cfg.bc_weight * bc_loss + cfg.critic_weight * critic_loss + cfg.actor_weight * actor_loss,
    )?;

    let mut metrics = MetricMap::new();
    metrics.insert("fql/total_loss", total_loss);
    metrics.insert("fql/bc_loss", bc_loss);
    metrics.insert("fql/critic_loss", critic_loss);
    metrics.insert("fql/actor_loss", actor_loss);
    metrics.insert("fql/distill_mse", distill_mse);
    metrics.insert("fql/q_1step", input.q_1step);
    metrics.insert("fql/td_target", td_target);
    ensure_finite_metrics(CTX, &metrics)?;

    Ok(FqlStepOutput {
        bc_loss,
        td_target,
        td_error,
        critic_loss,
        distill_mse,
        actor_loss,
        total_loss,
        d_v_pred,
        d_q_pred,
        d_a_1step,
        metrics,
    })
}

/// Stateful Flow Q-Learning (FQL) trainer tracking running BC, critic, actor, and
/// 1-step distillation telemetry with lifecycle callbacks.
pub struct FlowQlearningTrainer {
    cfg: FlowQlearningConfig,
    callbacks: CallbackChain,
    total_steps: usize,
    mean_bc_loss: f64,
    mean_critic_loss: f64,
    mean_actor_loss: f64,
    mean_distill_mse: f64,
    mean_q_value: f64,
    last_total_loss: f64,
}

impl FlowQlearningTrainer {
    /// Creates a new [`FlowQlearningTrainer`] after validating `cfg`.
    pub fn new(cfg: FlowQlearningConfig) -> FrameworkResult<Self> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            callbacks: CallbackChain::new(),
            total_steps: 0,
            mean_bc_loss: 0.0,
            mean_critic_loss: 0.0,
            mean_actor_loss: 0.0,
            mean_distill_mse: 0.0,
            mean_q_value: 0.0,
            last_total_loss: 0.0,
        })
    }

    /// Attaches a lifecycle callback receiving `TrainEvent::StepEnd` metrics.
    pub fn with_callback(mut self, cb: Arc<dyn Callback>) -> Self {
        self.callbacks.push(cb);
        self
    }

    /// Returns the active configuration.
    pub fn config(&self) -> &FlowQlearningConfig {
        &self.cfg
    }

    /// Total number of completed FQL steps.
    pub fn total_steps(&self) -> usize {
        self.total_steps
    }

    /// Running mean Flow BC loss.
    pub fn mean_bc_loss(&self) -> f64 {
        self.mean_bc_loss
    }

    /// Running mean Bellman critic loss.
    pub fn mean_critic_loss(&self) -> f64 {
        self.mean_critic_loss
    }

    /// Running mean 1-step distilled actor loss.
    pub fn mean_actor_loss(&self) -> f64 {
        self.mean_actor_loss
    }

    /// Running mean 1-step distillation MSE `||a_1step - a_flow_sg||^2 / D`.
    pub fn mean_distill_mse(&self) -> f64 {
        self.mean_distill_mse
    }

    /// Running mean `Q(s, a_1step)` evaluated at 1-step actor outputs.
    pub fn mean_q_value(&self) -> f64 {
        self.mean_q_value
    }

    /// Combined total loss recorded on the most recent step.
    pub fn last_total_loss(&self) -> f64 {
        self.last_total_loss
    }

    /// Resets running telemetry accumulators without changing configuration or callbacks.
    pub fn reset_telemetry(&mut self) {
        self.total_steps = 0;
        self.mean_bc_loss = 0.0;
        self.mean_critic_loss = 0.0;
        self.mean_actor_loss = 0.0;
        self.mean_distill_mse = 0.0;
        self.mean_q_value = 0.0;
        self.last_total_loss = 0.0;
    }

    /// Executes one single-transition 3-term FQL update and atomically updates telemetry.
    pub fn step_fql(&mut self, input: &FqlStepInput<'_>) -> FrameworkResult<FqlStepOutput> {
        let out = fql_step(input, &self.cfg)?;

        let next_step = self.total_steps + 1;
        let _ = self.callbacks.emit(TrainEvent::StepEnd {
            step: next_step,
            metrics: &out.metrics,
        })?;

        self.total_steps = next_step;
        let inv_steps = 1.0 / (self.total_steps as f64);
        self.mean_bc_loss += (out.bc_loss - self.mean_bc_loss) * inv_steps;
        self.mean_critic_loss += (out.critic_loss - self.mean_critic_loss) * inv_steps;
        self.mean_actor_loss += (out.actor_loss - self.mean_actor_loss) * inv_steps;
        self.mean_distill_mse += (out.distill_mse - self.mean_distill_mse) * inv_steps;
        self.mean_q_value += (input.q_1step - self.mean_q_value) * inv_steps;
        self.last_total_loss = out.total_loss;

        Ok(out)
    }

    /// Executes one batched 3-term FQL update, averaging losses and scaling item gradients by `1 / B`.
    pub fn step_fql_batch(
        &mut self,
        batch: &[FqlStepInput<'_>],
    ) -> FrameworkResult<FqlBatchReport> {
        const CTX: &str = "FlowQlearningTrainer::step_fql_batch";
        if batch.is_empty() {
            return Err(FrameworkError::EmptyBatch(CTX));
        }

        let inv_b = 1.0 / (batch.len() as f64);
        let mut outputs = Vec::with_capacity(batch.len());
        let mut bc_acc = 0.0;
        let mut critic_acc = 0.0;
        let mut actor_acc = 0.0;
        let mut distill_acc = 0.0;
        let mut total_acc = 0.0;
        let mut q_acc = 0.0;

        for item in batch {
            let mut out = fql_step(item, &self.cfg)?;
            bc_acc += out.bc_loss;
            critic_acc += out.critic_loss;
            actor_acc += out.actor_loss;
            distill_acc += out.distill_mse;
            total_acc += out.total_loss;
            q_acc += item.q_1step;

            for g in &mut out.d_v_pred {
                *g *= inv_b;
            }
            out.d_q_pred *= inv_b;
            for g in &mut out.d_a_1step {
                *g *= inv_b;
            }
            outputs.push(out);
        }

        let mean_bc_loss = ensure_finite_f64("FlowQlearningTrainer::mean_bc_loss", bc_acc * inv_b)?;
        let mean_critic_loss =
            ensure_finite_f64("FlowQlearningTrainer::mean_critic_loss", critic_acc * inv_b)?;
        let mean_actor_loss =
            ensure_finite_f64("FlowQlearningTrainer::mean_actor_loss", actor_acc * inv_b)?;
        let mean_distill_mse =
            ensure_finite_f64("FlowQlearningTrainer::mean_distill_mse", distill_acc * inv_b)?;
        let mean_total_loss =
            ensure_finite_f64("FlowQlearningTrainer::mean_total_loss", total_acc * inv_b)?;
        let mean_q_1step = ensure_finite_f64("FlowQlearningTrainer::mean_q_1step", q_acc * inv_b)?;

        let mut metrics = MetricMap::new();
        metrics.insert("fql/total_loss", mean_total_loss);
        metrics.insert("fql/bc_loss", mean_bc_loss);
        metrics.insert("fql/critic_loss", mean_critic_loss);
        metrics.insert("fql/actor_loss", mean_actor_loss);
        metrics.insert("fql/distill_mse", mean_distill_mse);
        metrics.insert("fql/q_1step", mean_q_1step);
        ensure_finite_metrics(CTX, &metrics)?;

        let next_step = self.total_steps + 1;
        let _ = self.callbacks.emit(TrainEvent::StepEnd {
            step: next_step,
            metrics: &metrics,
        })?;

        self.total_steps = next_step;
        let inv_steps = 1.0 / (self.total_steps as f64);
        self.mean_bc_loss += (mean_bc_loss - self.mean_bc_loss) * inv_steps;
        self.mean_critic_loss += (mean_critic_loss - self.mean_critic_loss) * inv_steps;
        self.mean_actor_loss += (mean_actor_loss - self.mean_actor_loss) * inv_steps;
        self.mean_distill_mse += (mean_distill_mse - self.mean_distill_mse) * inv_steps;
        self.mean_q_value += (mean_q_1step - self.mean_q_value) * inv_steps;
        self.last_total_loss = mean_total_loss;

        Ok(FqlBatchReport {
            step: next_step,
            item_outputs: outputs,
            mean_bc_loss,
            mean_critic_loss,
            mean_actor_loss,
            mean_distill_mse,
            mean_total_loss,
            mean_q_1step,
            metrics,
        })
    }
}
