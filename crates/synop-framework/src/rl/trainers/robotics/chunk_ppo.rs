//! Robotics & VLA Action-Chunk On-Policy PPO Trainer (`RoboticsChunkPpoTrainer`).
//!
//! Combines:
//! - Receding-horizon action-chunk rollouts (`[horizon * action_dim]`)
//! - Joint-limit + consecutive slew-rate (`max_action_delta`) safety clamping with finite guards
//!   and configurable violation penalty shaping
//! - Pretrained Behavior Cloning (BC) / VLA reference KL anchoring (`kl_beta`, `KlEstimator`)
//! - Optional Dyna / World-Action-Model (WAM) synthetic rollout mixing (`ChunkWorldImaginer`)
//!   with configurable `imagined_loss_weight` gradient scaling
//! - Optional `WeightSyncPort` atomic publication and `CallbackChain` lifecycle telemetry.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackAction, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap, TrainConfig};
use crate::core::numeric::{
    ensure_finite_f32, ensure_finite_f64, ensure_finite_metrics, ensure_finite_scalar,
};
use crate::core::trainer::StepSummary;
use crate::rl::advantage::GaeEstimator;
use crate::rl::losses::{ppo_clip_loss_masked, KlEstimator};
use crate::rl::space::ActionChunkTransition;
use crate::rl::spi::{ActionChunkEnv, ActionChunkPolicy, ChunkWorldImaginer, WeightSyncPort};

/// Enforces joint position bounds `[low[d], high[d]]` and optional consecutive step
/// slew-rate limit `|a[t, d] - a[t - 1, d]| <= max_delta` over a flattened
/// `[horizon * action_dim]` action chunk.
///
/// Rejects any non-finite (`NaN`/`Inf`) input immediately and returns
/// `(safe_chunk, violation_count)`.
pub fn clamp_action_chunk_safe(
    raw_chunk: &[f32],
    horizon: usize,
    action_dim: usize,
    low: &[f32],
    high: &[f32],
    max_delta: Option<f32>,
) -> FrameworkResult<(Vec<f32>, u32)> {
    let expected_len = horizon.saturating_mul(action_dim);
    if raw_chunk.len() != expected_len {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("action chunk length {expected_len} ({horizon} x {action_dim})"),
            actual: format!("{}", raw_chunk.len()),
        });
    }
    if low.len() != action_dim || high.len() != action_dim {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("action bounds length {action_dim}"),
            actual: format!("low={}, high={}", low.len(), high.len()),
        });
    }
    ensure_finite_f32("clamp_action_chunk_safe::raw_chunk", raw_chunk)?;
    ensure_finite_f32("clamp_action_chunk_safe::low", low)?;
    ensure_finite_f32("clamp_action_chunk_safe::high", high)?;
    for d in 0..action_dim {
        if low[d] > high[d] {
            return Err(FrameworkError::InvalidConfig(format!(
                "action bound low[{d}] ({}) > high[{d}] ({})",
                low[d], high[d]
            )));
        }
    }
    if let Some(md) = max_delta {
        ensure_finite_scalar("clamp_action_chunk_safe::max_delta", md)?;
        if md < 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "max_action_delta must be >= 0, got {md}"
            )));
        }
    }

    let mut safe = raw_chunk.to_vec();
    let mut violations = 0u32;

    for t in 0..horizon {
        for d in 0..action_dim {
            let idx = t * action_dim + d;
            let mut val = safe[idx];

            let bound_clamped = val.clamp(low[d], high[d]);
            if bound_clamped != val {
                violations = violations.saturating_add(1);
                val = bound_clamped;
            }

            if t > 0 {
                if let Some(md) = max_delta {
                    let prev = safe[(t - 1) * action_dim + d];
                    let delta = val - prev;
                    if delta.abs() > md {
                        violations = violations.saturating_add(1);
                        val = (prev + delta.clamp(-md, md)).clamp(low[d], high[d]);
                    }
                }
            }

            safe[idx] = val;
        }
    }

    Ok((safe, violations))
}

/// Configuration for [`RoboticsChunkPpoTrainer`].
#[derive(Debug, Clone, PartialEq)]
pub struct RoboticsChunkPpoConfig {
    pub train: TrainConfig,
    /// Number of real action chunks collected per training iteration (default `16`).
    pub rollout_chunks: usize,
    /// Number of PPO optimization epochs per iteration (default `4`).
    pub ppo_epochs: usize,
    /// Discount factor `gamma in [0, 1]` (default `0.99`).
    pub gamma: f64,
    /// GAE smoothing parameter `lambda in [0, 1]` (default `0.95`).
    pub gae_lambda: f64,
    /// Symmetric PPO clipping epsilon (default `0.2`).
    pub clip_range: f64,
    /// Critic value-loss coefficient (default `0.5`).
    pub vf_coef: f64,
    /// Policy entropy bonus coefficient (default `0.005`).
    pub entropy_coef: f64,
    /// Pretrained VLA / BC reference policy KL anchor weight (default `0.05`).
    pub kl_beta: f64,
    /// KL divergence estimator used for reference policy anchoring (default `KlEstimator::K3`).
    pub kl_estimator: KlEstimator,
    /// Reward penalty subtracted per safety clamp violation (default `0.1`).
    pub safety_penalty_coef: f64,
    /// Whether to enforce joint limits and slew-rate clamping before stepping `env` (default `true`).
    pub enforce_safety_bounds: bool,
    /// Dyna / WAM imagination rollout horizon (`0` = real-only; `> 0` mixes imagined chunks
    /// when a [`ChunkWorldImaginer`] is attached) (default `0`).
    pub imagination_horizon: usize,
    /// Relative policy gradient weight applied to imagined transitions (default `0.5`).
    pub imagined_loss_weight: f64,
}

impl Default for RoboticsChunkPpoConfig {
    fn default() -> Self {
        Self {
            train: TrainConfig::default(),
            rollout_chunks: 16,
            ppo_epochs: 4,
            gamma: 0.99,
            gae_lambda: 0.95,
            clip_range: 0.2,
            vf_coef: 0.5,
            entropy_coef: 0.005,
            kl_beta: 0.05,
            kl_estimator: KlEstimator::K3,
            safety_penalty_coef: 0.1,
            enforce_safety_bounds: true,
            imagination_horizon: 0,
            imagined_loss_weight: 0.5,
        }
    }
}

impl RoboticsChunkPpoConfig {
    pub fn validate(&self) -> FrameworkResult<()> {
        self.train.validate()?;
        if self.rollout_chunks == 0 {
            return Err(FrameworkError::InvalidConfig(
                "RoboticsChunkPpoConfig::rollout_chunks must be >= 1".to_owned(),
            ));
        }
        if self.ppo_epochs == 0 {
            return Err(FrameworkError::InvalidConfig(
                "RoboticsChunkPpoConfig::ppo_epochs must be >= 1".to_owned(),
            ));
        }
        ensure_finite_f64("RoboticsChunkPpoConfig::gamma", self.gamma)?;
        ensure_finite_f64("RoboticsChunkPpoConfig::gae_lambda", self.gae_lambda)?;
        ensure_finite_f64("RoboticsChunkPpoConfig::clip_range", self.clip_range)?;
        ensure_finite_f64("RoboticsChunkPpoConfig::vf_coef", self.vf_coef)?;
        ensure_finite_f64("RoboticsChunkPpoConfig::entropy_coef", self.entropy_coef)?;
        ensure_finite_f64("RoboticsChunkPpoConfig::kl_beta", self.kl_beta)?;
        ensure_finite_f64(
            "RoboticsChunkPpoConfig::safety_penalty_coef",
            self.safety_penalty_coef,
        )?;
        ensure_finite_f64(
            "RoboticsChunkPpoConfig::imagined_loss_weight",
            self.imagined_loss_weight,
        )?;
        if !(0.0..=1.0).contains(&self.gamma) || !(0.0..=1.0).contains(&self.gae_lambda) {
            return Err(FrameworkError::InvalidConfig(
                "RoboticsChunkPpoConfig gamma and gae_lambda must lie in [0, 1]".to_owned(),
            ));
        }
        if self.clip_range < 0.0
            || self.vf_coef < 0.0
            || self.entropy_coef < 0.0
            || self.kl_beta < 0.0
            || self.safety_penalty_coef < 0.0
            || self.imagined_loss_weight < 0.0
        {
            return Err(FrameworkError::InvalidConfig(
                "RoboticsChunkPpoConfig loss/penalty/kl coefficients must be >= 0".to_owned(),
            ));
        }
        Ok(())
    }
}

/// On-policy Robotics / VLA Action-Chunk PPO trainer with safety bounds, pretrained BC/KL
/// anchoring, and optional Dyna / World-Action-Model imagination mixing.
pub struct RoboticsChunkPpoTrainer<P: ActionChunkPolicy, E: ActionChunkEnv> {
    config: RoboticsChunkPpoConfig,
    policy: P,
    env: E,
    imaginer: Option<Box<dyn ChunkWorldImaginer>>,
    weight_sync: Option<Arc<dyn WeightSyncPort>>,
    callbacks: CallbackChain,
    current_obs: Vec<f32>,
    step: usize,
    chunk_steps_total: usize,
    reset_counter: u64,
}

impl<P: ActionChunkPolicy, E: ActionChunkEnv> RoboticsChunkPpoTrainer<P, E> {
    pub fn new(config: RoboticsChunkPpoConfig, policy: P, mut env: E) -> FrameworkResult<Self> {
        config.validate()?;
        let action_dim = env.action_dim();
        let horizon = env.chunk_horizon();
        if action_dim == 0 || horizon == 0 {
            return Err(FrameworkError::InvalidConfig(
                "ActionChunkEnv action_dim and chunk_horizon must be >= 1".to_owned(),
            ));
        }
        let (low, high) = env.action_bounds();
        if low.len() != action_dim || high.len() != action_dim {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("action_bounds length {action_dim}"),
                actual: format!("low={}, high={}", low.len(), high.len()),
            });
        }
        ensure_finite_f32("ActionChunkEnv::action_bounds.low", &low)?;
        ensure_finite_f32("ActionChunkEnv::action_bounds.high", &high)?;
        for d in 0..action_dim {
            if low[d] > high[d] {
                return Err(FrameworkError::InvalidConfig(format!(
                    "ActionChunkEnv bound low[{d}] ({}) > high[{d}] ({})",
                    low[d], high[d]
                )));
            }
        }
        if let Some(md) = env.max_action_delta() {
            ensure_finite_scalar("ActionChunkEnv::max_action_delta", md)?;
            if md < 0.0 {
                return Err(FrameworkError::InvalidConfig(format!(
                    "ActionChunkEnv max_action_delta must be >= 0, got {md}"
                )));
            }
        }

        let current_obs = env.reset_chunk(Some(config.train.seed))?;
        ensure_finite_f32("RoboticsChunkPpoTrainer::init_obs", &current_obs)?;

        Ok(Self {
            config,
            policy,
            env,
            imaginer: None,
            weight_sync: None,
            callbacks: CallbackChain::new(),
            current_obs,
            step: 0,
            chunk_steps_total: 0,
            reset_counter: 0,
        })
    }

    pub fn with_imaginer(mut self, imaginer: Box<dyn ChunkWorldImaginer>) -> Self {
        self.imaginer = Some(imaginer);
        self
    }

    pub fn with_weight_sync(mut self, port: Arc<dyn WeightSyncPort>) -> Self {
        self.weight_sync = Some(port);
        self
    }

    pub fn with_callback(mut self, cb: Arc<dyn Callback>) -> Self {
        self.callbacks.push(cb);
        self
    }

    pub fn policy(&self) -> &P {
        &self.policy
    }

    pub fn policy_mut(&mut self) -> &mut P {
        &mut self.policy
    }

    pub fn env(&self) -> &E {
        &self.env
    }

    pub fn env_mut(&mut self) -> &mut E {
        &mut self.env
    }

    pub fn config(&self) -> &RoboticsChunkPpoConfig {
        &self.config
    }

    pub fn chunk_steps_total(&self) -> usize {
        self.chunk_steps_total
    }

    /// Executes one full action-chunk PPO iteration:
    /// 1. Collects `rollout_chunks` real chunks with optional joint & slew-rate safety clamping
    /// 2. Computes exact GAE over real chunks
    /// 3. Optionally imagines Dyna/WAM synthetic chunks and computes segmented GAE
    /// 4. Runs `ppo_epochs` clipped PPO + pretrained BC/KL anchor updates with imagined gradient scaling
    /// 5. Optionally synchronizes weights via `WeightSyncPort` and emits telemetry callbacks.
    pub fn train_step(&mut self) -> FrameworkResult<StepSummary> {
        let horizon = self.env.chunk_horizon();
        let action_dim = self.env.action_dim();
        let (bounds_low, bounds_high) = self.env.action_bounds();
        let max_delta = self.env.max_action_delta();
        let rollout_chunks = self.config.rollout_chunks;

        let mut real_transitions = Vec::with_capacity(rollout_chunks);
        let mut raw_reward_sum = 0.0f64;
        let mut shaped_reward_sum = 0.0f64;
        let mut total_safety_violations = 0u64;

        for _ in 0..rollout_chunks {
            let (raw_chunk, raw_lp, raw_ref_lp, value) =
                self.policy
                    .act_chunk(&self.current_obs, horizon, action_dim)?;
            ensure_finite_scalar("RoboticsChunkPpoTrainer::act_chunk::log_prob", raw_lp)?;
            if let Some(rlp) = raw_ref_lp {
                ensure_finite_scalar("RoboticsChunkPpoTrainer::act_chunk::ref_log_prob", rlp)?;
            }
            ensure_finite_scalar("RoboticsChunkPpoTrainer::act_chunk::value", value)?;

            let (safe_chunk, violations) = if self.config.enforce_safety_bounds {
                clamp_action_chunk_safe(
                    &raw_chunk,
                    horizon,
                    action_dim,
                    &bounds_low,
                    &bounds_high,
                    max_delta,
                )?
            } else {
                let expected_len = horizon.saturating_mul(action_dim);
                if raw_chunk.len() != expected_len {
                    return Err(FrameworkError::ShapeMismatch {
                        expected: format!("action chunk length {expected_len}"),
                        actual: format!("{}", raw_chunk.len()),
                    });
                }
                ensure_finite_f32("RoboticsChunkPpoTrainer::raw_chunk", &raw_chunk)?;
                (raw_chunk, 0u32)
            };

            let (exec_lp, exec_ref_lp) = if violations > 0 {
                let (lp, ref_lp, _, _) = self
                    .policy
                    .evaluate_chunk(&self.current_obs, &safe_chunk)?;
                ensure_finite_scalar("RoboticsChunkPpoTrainer::clamped_log_prob", lp)?;
                if let Some(rlp) = ref_lp {
                    ensure_finite_scalar("RoboticsChunkPpoTrainer::clamped_ref_log_prob", rlp)?;
                }
                (lp, ref_lp.or(raw_ref_lp))
            } else {
                (raw_lp, raw_ref_lp)
            };

            let step_out = self.env.step_chunk(&safe_chunk)?;
            let raw_rew = ensure_finite_scalar("RoboticsChunkPpoTrainer::reward", step_out.reward)?;
            ensure_finite_f32("RoboticsChunkPpoTrainer::next_obs", &step_out.obs)?;

            let shaped_rew = ensure_finite_scalar(
                "RoboticsChunkPpoTrainer::shaped_reward",
                raw_rew - (self.config.safety_penalty_coef as f32) * (violations as f32),
            )?;

            raw_reward_sum += raw_rew as f64;
            shaped_reward_sum += shaped_rew as f64;
            total_safety_violations += violations as u64;

            real_transitions.push(ActionChunkTransition {
                obs: self.current_obs.clone(),
                action_chunk: safe_chunk,
                horizon,
                action_dim,
                reward: shaped_rew,
                next_obs: step_out.obs.clone(),
                terminated: step_out.terminated,
                truncated: step_out.truncated,
                log_prob: exec_lp,
                ref_log_prob: exec_ref_lp,
                value,
                safety_violations: violations,
                is_imagined: false,
            });
            self.chunk_steps_total += 1;

            if step_out.done() {
                self.reset_counter = self.reset_counter.wrapping_add(1);
                let reset_seed = self.config.train.seed.wrapping_add(self.reset_counter);
                let new_obs = self.env.reset_chunk(Some(reset_seed))?;
                ensure_finite_f32("RoboticsChunkPpoTrainer::reset_obs", &new_obs)?;
                self.current_obs = new_obs;
            } else {
                self.current_obs = step_out.obs;
            }
        }

        let real_gae = GaeEstimator {
            gamma: self.config.gamma,
            lambda: self.config.gae_lambda,
            normalize: true,
        };
        let real_rewards: Vec<f32> = real_transitions.iter().map(|t| t.reward).collect();
        let real_values: Vec<f32> = real_transitions.iter().map(|t| t.value).collect();
        let real_dones: Vec<bool> = real_transitions.iter().map(|t| t.done()).collect();
        let real_last_v = if real_dones.last().copied().unwrap_or(true) {
            0.0
        } else {
            ensure_finite_scalar(
                "RoboticsChunkPpoTrainer::real_bootstrap",
                self.policy
                    .value(&real_transitions.last().unwrap().next_obs)?,
            )?
        };
        let real_gae_out = real_gae.compute(&real_rewards, &real_values, &real_dones, real_last_v)?;

        // Optional Dyna / World-Action-Model (WAM) synthetic rollout generation + segmented GAE.
        let mut imagined_transitions = Vec::new();
        let mut imagined_advantages = Vec::new();
        let mut imagined_returns = Vec::new();

        if self.config.imagination_horizon > 0 {
            if let Some(ref mut imaginer) = self.imaginer {
                let seed_obs: Vec<Vec<f32>> =
                    real_transitions.iter().map(|t| t.obs.clone()).collect();
                let mut raw_imagined = imaginer.imagine_chunk_transitions(
                    &seed_obs,
                    self.config.imagination_horizon,
                    &mut self.policy,
                )?;

                for tr in &mut raw_imagined {
                    tr.is_imagined = true;
                    ensure_finite_f32("RoboticsChunkPpoTrainer::imag_obs", &tr.obs)?;
                    ensure_finite_f32("RoboticsChunkPpoTrainer::imag_next_obs", &tr.next_obs)?;
                    ensure_finite_f32("RoboticsChunkPpoTrainer::imag_chunk", &tr.action_chunk)?;
                    ensure_finite_scalar("RoboticsChunkPpoTrainer::imag_reward", tr.reward)?;
                    ensure_finite_scalar("RoboticsChunkPpoTrainer::imag_log_prob", tr.log_prob)?;
                    ensure_finite_scalar("RoboticsChunkPpoTrainer::imag_value", tr.value)?;
                    if let Some(rlp) = tr.ref_log_prob {
                        ensure_finite_scalar("RoboticsChunkPpoTrainer::imag_ref_log_prob", rlp)?;
                    }
                }

                if !raw_imagined.is_empty() {
                    let seg_gae = GaeEstimator {
                        gamma: self.config.gamma,
                        lambda: self.config.gae_lambda,
                        normalize: false,
                    };
                    let seg_len = if raw_imagined.len()
                        == seed_obs.len().saturating_mul(self.config.imagination_horizon)
                    {
                        self.config.imagination_horizon
                    } else {
                        raw_imagined.len()
                    };

                    for seg in raw_imagined.chunks(seg_len) {
                        let seg_r: Vec<f32> = seg.iter().map(|t| t.reward).collect();
                        let seg_v: Vec<f32> = seg.iter().map(|t| t.value).collect();
                        let seg_d: Vec<bool> = seg.iter().map(|t| t.done()).collect();
                        let seg_last_v = if seg_d.last().copied().unwrap_or(true) {
                            0.0
                        } else {
                            ensure_finite_scalar(
                                "RoboticsChunkPpoTrainer::imag_bootstrap",
                                self.policy.value(&seg.last().unwrap().next_obs)?,
                            )?
                        };
                        let gae_out = seg_gae.compute(&seg_r, &seg_v, &seg_d, seg_last_v)?;
                        imagined_advantages.extend(gae_out.advantages);
                        imagined_returns.extend(gae_out.returns);
                    }

                    normalize_advantages_in_place(&mut imagined_advantages)?;
                    imagined_transitions = raw_imagined;
                }
            }
        }

        let n_real = real_transitions.len();
        let n_imag = imagined_transitions.len();
        let reward_mean = raw_reward_sum / (n_real as f64);
        let shaped_reward_mean = shaped_reward_sum / (n_real as f64);

        let mut rollout_metrics = MetricMap::new();
        rollout_metrics.insert("robotics/reward_mean", reward_mean);
        rollout_metrics.insert("robotics/shaped_reward_mean", shaped_reward_mean);
        rollout_metrics.insert("robotics/safety_violations", total_safety_violations as f64);
        rollout_metrics.insert("robotics/real_chunks", n_real as f64);
        rollout_metrics.insert("robotics/imagined_chunks", n_imag as f64);
        let _ = self.callbacks.emit(TrainEvent::RolloutEnd {
            step: self.step + 1,
            sample_count: n_real + n_imag,
            metrics: &rollout_metrics,
        })?;

        let mut all_transitions = Vec::with_capacity(n_real + n_imag);
        all_transitions.extend(real_transitions);
        all_transitions.extend(imagined_transitions);

        let mut all_returns = Vec::with_capacity(n_real + n_imag);
        all_returns.extend(real_gae_out.returns);
        all_returns.extend(imagined_returns);

        let real_advs = real_gae_out.advantages;
        let real_old_lps: Vec<f32> = all_transitions[..n_real]
            .iter()
            .map(|t| t.log_prob)
            .collect();
        let imag_old_lps: Vec<f32> = all_transitions[n_real..]
            .iter()
            .map(|t| t.log_prob)
            .collect();

        let mut last_total_loss = 0.0;
        let mut last_policy_loss = 0.0;
        let mut last_value_loss = 0.0;
        let mut last_kl_anchor = 0.0;
        let mut last_clip_fraction = 0.0;
        let mut last_grad_norm = 0.0;

        for _ in 0..self.config.ppo_epochs {
            let mut new_lps = Vec::with_capacity(n_real + n_imag);
            let mut eval_ref_lps = Vec::with_capacity(n_real + n_imag);
            let mut new_vals = Vec::with_capacity(n_real + n_imag);

            for tr in &all_transitions {
                let (lp, ref_lp, val, _ent) =
                    self.policy.evaluate_chunk(&tr.obs, &tr.action_chunk)?;
                new_lps.push(lp);
                eval_ref_lps.push(tr.ref_log_prob.or(ref_lp));
                new_vals.push(val);
            }
            ensure_finite_f32("RoboticsChunkPpoTrainer::new_lps", &new_lps)?;
            ensure_finite_f32("RoboticsChunkPpoTrainer::new_vals", &new_vals)?;

            let real_ref_vec = resolve_optional_ref_lps(&eval_ref_lps[..n_real], &real_old_lps)?;
            let real_out = ppo_clip_loss_masked(
                &new_lps[..n_real],
                &real_old_lps,
                &real_advs,
                None,
                self.config.clip_range,
                self.config.clip_range,
                self.config.entropy_coef,
                real_ref_vec.as_deref(),
                self.config.kl_beta,
                self.config.kl_estimator,
            )?;

            let (policy_loss, kl_anchor, clip_fraction, combined_policy_total, combined_grads) =
                if n_imag > 0 {
                    let imag_ref_vec =
                        resolve_optional_ref_lps(&eval_ref_lps[n_real..], &imag_old_lps)?;
                    let imag_out = ppo_clip_loss_masked(
                        &new_lps[n_real..],
                        &imag_old_lps,
                        &imagined_advantages,
                        None,
                        self.config.clip_range,
                        self.config.clip_range,
                        self.config.entropy_coef,
                        imag_ref_vec.as_deref(),
                        self.config.kl_beta,
                        self.config.kl_estimator,
                    )?;

                    let w_imag = self.config.imagined_loss_weight;
                    let norm = 1.0 / (1.0 + w_imag);
                    let real_scale = norm as f32;
                    let imag_scale = (w_imag * norm) as f32;

                    let mut grads = Vec::with_capacity(n_real + n_imag);
                    for g in real_out.log_prob_grads {
                        grads.push(g * real_scale);
                    }
                    for g in imag_out.log_prob_grads {
                        grads.push(g * imag_scale);
                    }

                    let pol_loss = (real_out.policy_loss + w_imag * imag_out.policy_loss) * norm;
                    let kl_loss = (real_out.kl_loss + w_imag * imag_out.kl_loss) * norm;
                    let tot_pol = (real_out.total_loss + w_imag * imag_out.total_loss) * norm;
                    let clip_f = (real_out.clip_fraction * (n_real as f64)
                        + imag_out.clip_fraction * (n_imag as f64))
                        / ((n_real + n_imag) as f64);

                    (pol_loss, kl_loss, clip_f, tot_pol, grads)
                } else {
                    (
                        real_out.policy_loss,
                        real_out.kl_loss,
                        real_out.clip_fraction,
                        real_out.total_loss,
                        real_out.log_prob_grads,
                    )
                };

            let vf_loss = ensure_finite_f64(
                "RoboticsChunkPpoTrainer::value_loss",
                new_vals
                    .iter()
                    .zip(all_returns.iter())
                    .map(|(&v, &r)| {
                        let d = (v as f64) - (r as f64);
                        0.5 * d * d
                    })
                    .sum::<f64>()
                    / (all_returns.len().max(1) as f64),
            )?;

            last_policy_loss = policy_loss;
            last_value_loss = vf_loss;
            last_kl_anchor = kl_anchor;
            last_clip_fraction = clip_fraction;
            last_total_loss = ensure_finite_f64(
                "RoboticsChunkPpoTrainer::total_loss",
                combined_policy_total + self.config.vf_coef * vf_loss,
            )?;

            last_grad_norm = ensure_finite_f64(
                "RoboticsChunkPpoTrainer::grad_norm",
                self.policy.update_chunk_policy(
                    &all_transitions,
                    &combined_grads,
                    &all_returns,
                    self.config.vf_coef,
                    self.config.train.learning_rate,
                    self.config.train.max_grad_norm,
                )?,
            )?;
        }

        self.step += 1;
        let mut gen = self.policy.weight_generation();

        if let (Some(every), Some(port)) =
            (self.config.train.weight_sync_every, &self.weight_sync)
        {
            if every > 0 && self.step % every == 0 {
                let params = self.policy.snapshot_params()?;
                let receipt = port.sync_weights(gen, &params)?;
                gen = receipt.generation;
                let _ = self.callbacks.emit(TrainEvent::WeightSync {
                    step: self.step,
                    generation: gen,
                })?;
            }
        }

        let mut metrics = MetricMap::new();
        metrics.insert("robotics/reward_mean", reward_mean);
        metrics.insert("robotics/shaped_reward_mean", shaped_reward_mean);
        metrics.insert("robotics/safety_violations", total_safety_violations as f64);
        metrics.insert("robotics/real_chunks", n_real as f64);
        metrics.insert("robotics/imagined_chunks", n_imag as f64);
        metrics.insert("robotics/policy_loss", last_policy_loss);
        metrics.insert("robotics/value_loss", last_value_loss);
        metrics.insert("robotics/kl_anchor", last_kl_anchor);
        metrics.insert("robotics/clip_fraction", last_clip_fraction);
        metrics.insert("robotics/grad_norm", last_grad_norm);
        ensure_finite_metrics("RoboticsChunkPpoTrainer::train_step", &metrics)?;

        let action = self.callbacks.emit(TrainEvent::StepEnd {
            step: self.step,
            metrics: &metrics,
        })?;
        if action == CallbackAction::StopTraining {
            metrics.insert("train/stop_requested", 1.0);
        }

        Ok(StepSummary {
            step: self.step,
            loss: last_total_loss,
            grad_norm: last_grad_norm,
            weight_generation: gen,
            metrics,
        })
    }
}

fn resolve_optional_ref_lps(
    opt_refs: &[Option<f32>],
    fallback_old: &[f32],
) -> FrameworkResult<Option<Vec<f32>>> {
    if !opt_refs.iter().any(Option::is_some) {
        return Ok(None);
    }
    let resolved: Vec<f32> = opt_refs
        .iter()
        .zip(fallback_old.iter())
        .map(|(r, &old)| r.unwrap_or(old))
        .collect();
    ensure_finite_f32("RoboticsChunkPpoTrainer::ref_log_probs", &resolved)?;
    Ok(Some(resolved))
}

fn normalize_advantages_in_place(advs: &mut [f32]) -> FrameworkResult<()> {
    if advs.len() <= 1 {
        return Ok(());
    }
    ensure_finite_f32("RoboticsChunkPpoTrainer::imagined_advantages", advs)?;
    let n = advs.len() as f64;
    let mean = advs.iter().map(|&a| a as f64).sum::<f64>() / n;
    let var = advs
        .iter()
        .map(|&a| {
            let d = (a as f64) - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let denom = var.sqrt() + 1e-8;
    for a in advs.iter_mut() {
        *a = (((*a as f64) - mean) / denom) as f32;
    }
    ensure_finite_f32("RoboticsChunkPpoTrainer::normalized_imagined_advantages", advs)
}
