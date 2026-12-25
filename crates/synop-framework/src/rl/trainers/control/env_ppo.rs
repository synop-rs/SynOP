//! On-Policy Vectorized Environment PPO Trainer (`EnvPpoTrainer`) for discrete
//! and continuous control, robotics, and world-model policies.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap, TrainConfig};
use crate::core::trainer::StepSummary;
use crate::rl::advantage::GaeEstimator;
use crate::core::numeric::{ensure_finite_f32, ensure_finite_f64, ensure_finite_metrics, ensure_finite_scalar};
use crate::rl::losses::{ppo_clip_loss, KlEstimator};
use crate::rl::space::{Action, EnvTransition};
use crate::rl::spi::VecEnv;

/// Result of querying a `ControlActorCritic` on a single observation.
#[derive(Debug, Clone, PartialEq)]
pub struct ActorCriticAction {
    pub action: Action,
    pub log_prob: f32,
    pub value: f32,
}

/// Evaluation of `(obs, action)` under current policy & critic.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActorCriticEval {
    pub log_prob: f32,
    pub value: f32,
    pub entropy: f32,
}

/// Open SPI for on-policy actor-critic networks (MLP, CNN, ViT, VLA, SSM).
pub trait ControlActorCritic: Send + Sync {
    fn act(&mut self, obs: &[f32]) -> FrameworkResult<ActorCriticAction>;
    fn value(&self, obs: &[f32]) -> FrameworkResult<f32>;
    fn evaluate(&self, obs: &[f32], action: &Action) -> FrameworkResult<ActorCriticEval>;

    /// Applies one PPO parameter update given per-transition `dL/d(log_prob)` and
    /// value targets `returns`, returning the gradient norm.
    fn update(
        &mut self,
        transitions: &[EnvTransition],
        log_prob_grads: &[f32],
        returns: &[f32],
        vf_coef: f64,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64>;

    fn weight_generation(&self) -> u64;
}

#[derive(Debug, Clone, PartialEq)]
pub struct EnvPpoConfig {
    pub train: TrainConfig,
    pub rollout_steps: usize,
    pub ppo_epochs: usize,
    pub gamma: f64,
    pub gae_lambda: f64,
    pub clip_range: f64,
    pub vf_coef: f64,
    pub entropy_coef: f64,
}

impl Default for EnvPpoConfig {
    fn default() -> Self {
        Self {
            train: TrainConfig::default(),
            rollout_steps: 32,
            ppo_epochs: 4,
            gamma: 0.99,
            gae_lambda: 0.95,
            clip_range: 0.2,
            vf_coef: 0.5,
            entropy_coef: 0.01,
        }
    }
}

pub struct EnvPpoTrainer<A: ControlActorCritic, E: VecEnv> {
    config: EnvPpoConfig,
    agent: A,
    env: E,
    current_obs: Vec<Vec<f32>>,
    callbacks: CallbackChain,
    step: usize,
    env_steps_total: usize,
}

impl<A: ControlActorCritic, E: VecEnv> EnvPpoTrainer<A, E> {
    pub fn new(config: EnvPpoConfig, agent: A, mut env: E) -> FrameworkResult<Self> {
        config.train.validate()?;
        if config.rollout_steps == 0 || config.ppo_epochs == 0 {
            return Err(FrameworkError::InvalidConfig(
                "EnvPpoConfig rollout_steps and ppo_epochs must be >= 1".to_owned(),
            ));
        }
        let current_obs = env.reset_all(Some(config.train.seed))?;
        Ok(Self {
            config,
            agent,
            env,
            current_obs,
            callbacks: CallbackChain::new(),
            step: 0,
            env_steps_total: 0,
        })
    }

    pub fn with_callback(mut self, cb: Arc<dyn Callback>) -> Self {
        self.callbacks.push(cb);
        self
    }

    pub fn agent(&self) -> &A {
        &self.agent
    }

    pub fn agent_mut(&mut self) -> &mut A {
        &mut self.agent
    }

    pub fn env_steps_total(&self) -> usize {
        self.env_steps_total
    }

    /// Collects `rollout_steps * num_envs` transitions, computes per-env GAE, and runs
    /// `ppo_epochs` clipped actor-critic updates.
    pub fn train_step(&mut self) -> FrameworkResult<StepSummary> {
        let num_envs = self.env.num_envs();
        let horizon = self.config.rollout_steps;
        let mut per_env_traj: Vec<Vec<EnvTransition>> =
            (0..num_envs).map(|_| Vec::with_capacity(horizon)).collect();
        let mut reward_sum = 0.0;
        let mut episodes_completed = 0usize;

        for _ in 0..horizon {
            let mut actions = Vec::with_capacity(num_envs);
            let mut log_probs = Vec::with_capacity(num_envs);
            let mut values = Vec::with_capacity(num_envs);
            for obs in &self.current_obs {
                let ac = self.agent.act(obs)?;
                actions.push(ac.action);
                log_probs.push(ac.log_prob);
                values.push(ac.value);
            }

            let step_outs = self.env.step_all(&actions)?;
            for i in 0..num_envs {
                let st = &step_outs[i];
                let rew = ensure_finite_scalar("EnvPpoTrainer::env_reward", st.reward)?;
                reward_sum += rew as f64;
                if st.done() {
                    episodes_completed += 1;
                }
                per_env_traj[i].push(EnvTransition {
                    obs: self.current_obs[i].clone(),
                    action: actions[i].clone(),
                    reward: st.reward,
                    next_obs: st.obs.clone(),
                    terminated: st.terminated,
                    truncated: st.truncated,
                    log_prob: log_probs[i],
                    value: values[i],
                });
                self.current_obs[i] = st.obs.clone();
            }
            self.env_steps_total += num_envs;
        }

        let gae = GaeEstimator {
            gamma: self.config.gamma,
            lambda: self.config.gae_lambda,
            normalize: true,
        };

        let mut flat_transitions = Vec::with_capacity(num_envs * horizon);
        let mut flat_advantages = Vec::with_capacity(num_envs * horizon);
        let mut flat_returns = Vec::with_capacity(num_envs * horizon);

        for i in 0..num_envs {
            let traj = &per_env_traj[i];
            let rewards: Vec<f32> = traj.iter().map(|t| t.reward).collect();
            let values: Vec<f32> = traj.iter().map(|t| t.value).collect();
            let dones: Vec<bool> = traj.iter().map(|t| t.done()).collect();
            let last_v = if dones.last().copied().unwrap_or(true) {
                0.0
            } else {
                self.agent.value(&self.current_obs[i])?
            };
            let gae_out = gae.compute(&rewards, &values, &dones, last_v)?;
            flat_transitions.extend(traj.iter().cloned());
            flat_advantages.extend(gae_out.advantages);
            flat_returns.extend(gae_out.returns);
        }

        let old_lps: Vec<f32> = flat_transitions.iter().map(|t| t.log_prob).collect();
        let mut last_loss = 0.0;
        let mut last_vf = 0.0;
        let mut last_clip = 0.0;
        let mut last_grad_norm = 0.0;

        for _ in 0..self.config.ppo_epochs {
            let mut new_lps = Vec::with_capacity(flat_transitions.len());
            let mut new_vals = Vec::with_capacity(flat_transitions.len());
            for tr in &flat_transitions {
                let ev = self.agent.evaluate(&tr.obs, &tr.action)?;
                new_lps.push(ev.log_prob);
                new_vals.push(ev.value);
            }

            let out = ppo_clip_loss(
                &new_lps,
                &old_lps,
                &flat_advantages,
                self.config.clip_range,
                self.config.clip_range,
                self.config.entropy_coef,
                None,
                0.0,
                KlEstimator::K3,
            )?;

            ensure_finite_f32("EnvPpoTrainer::new_vals", &new_vals)?;
            let vf_loss: f64 = ensure_finite_f64(
                "EnvPpoTrainer::vf_loss",
                new_vals
                    .iter()
                    .zip(flat_returns.iter())
                    .map(|(&v, &r)| {
                        let d = (v as f64) - (r as f64);
                        0.5 * d * d
                    })
                    .sum::<f64>()
                    / (flat_returns.len().max(1) as f64),
            )?;

            last_loss = ensure_finite_f64(
                "EnvPpoTrainer::total_loss",
                out.total_loss + self.config.vf_coef * vf_loss,
            )?;
            last_vf = vf_loss;
            last_clip = out.clip_fraction;
            last_grad_norm = ensure_finite_f64(
                "EnvPpoTrainer::grad_norm",
                self.agent.update(
                    &flat_transitions,
                    &out.log_prob_grads,
                    &flat_returns,
                    self.config.vf_coef,
                    self.config.train.learning_rate,
                    self.config.train.max_grad_norm,
                )?,
            )?;
        }

        self.step += 1;
        let mean_step_reward = reward_sum / ((num_envs * horizon) as f64);
        let mut metrics = MetricMap::new();
        metrics.insert("env_ppo/loss", last_loss);
        metrics.insert("env_ppo/value_loss", last_vf);
        metrics.insert("env_ppo/clip_fraction", last_clip);
        metrics.insert("env_ppo/mean_step_reward", mean_step_reward);
        metrics.insert("env_ppo/episodes_completed", episodes_completed as f64);
        metrics.insert("env_ppo/env_steps_total", self.env_steps_total as f64);
        metrics.insert("train/grad_norm", last_grad_norm);
        ensure_finite_metrics("EnvPpoTrainer::train_step", &metrics)?;

        let _ = self.callbacks.emit(TrainEvent::StepEnd {
            step: self.step,
            metrics: &metrics,
        })?;

        Ok(StepSummary {
            step: self.step,
            loss: last_loss,
            grad_norm: last_grad_norm,
            weight_generation: self.agent.weight_generation(),
            metrics,
        })
    }
}
