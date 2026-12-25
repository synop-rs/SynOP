//! Off-Policy Soft Actor-Critic Trainer (`SacTrainer`) with twin Q critics,
//! automatic entropy temperature (`alpha`) tuning, ReplayBuffer SPI, and Polyak target updates.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap, TrainConfig};
use crate::core::trainer::StepSummary;
use crate::core::numeric::{ensure_finite_f64, ensure_finite_metrics, ensure_finite_scalar};
use crate::rl::losses::{sac_actor_loss, sac_alpha_loss, sac_critic_loss};
use crate::rl::space::{Action, EnvTransition};
use crate::rl::spi::{Env, ReplayBuffer};

/// Sampled continuous action and its log-density under the current stochastic actor.
#[derive(Debug, Clone, PartialEq)]
pub struct SacActorSample {
    pub action: Vec<f32>,
    pub log_prob: f32,
}

/// Open SPI for SAC neural backends (twin critics `Q1/Q2`, target critics, squashed Gaussian actor).
pub trait SacAgentBackend: Send + Sync {
    fn sample_action(&mut self, obs: &[f32], deterministic: bool) -> FrameworkResult<SacActorSample>;
    fn eval_q_pair(&self, obs: &[f32], action: &[f32]) -> FrameworkResult<(f32, f32)>;
    fn eval_target_q_pair(&self, obs: &[f32], action: &[f32]) -> FrameworkResult<(f32, f32)>;

    /// Updates twin critics against soft Bellman targets; returns grad norm.
    fn update_critics(
        &mut self,
        transitions: &[EnvTransition],
        targets: &[f32],
        is_weights: &[f32],
        learning_rate: f64,
    ) -> FrameworkResult<f64>;

    /// Updates actor to minimize `alpha * log_pi - min(Q1, Q2)`; returns grad norm.
    fn update_actor(
        &mut self,
        obs_batch: &[Vec<f32>],
        alpha: f64,
        learning_rate: f64,
    ) -> FrameworkResult<f64>;

    /// Polyak soft target update: `theta_target <- tau * theta + (1 - tau) * theta_target`.
    fn soft_update_targets(&mut self, tau: f64) -> FrameworkResult<()>;

    fn weight_generation(&self) -> u64;
}

#[derive(Debug, Clone, PartialEq)]
pub struct SacConfig {
    pub train: TrainConfig,
    pub gamma: f64,
    pub tau: f64,
    pub batch_size: usize,
    pub learning_starts: usize,
    pub initial_alpha: f64,
    pub auto_alpha: bool,
    pub target_entropy: f64,
    pub alpha_lr: f64,
}

impl Default for SacConfig {
    fn default() -> Self {
        Self {
            train: TrainConfig::default(),
            gamma: 0.99,
            tau: 0.005,
            batch_size: 32,
            learning_starts: 32,
            initial_alpha: 0.2,
            auto_alpha: true,
            target_entropy: -1.0,
            alpha_lr: 3e-4,
        }
    }
}

pub struct SacTrainer<A: SacAgentBackend, E: Env, B: ReplayBuffer> {
    config: SacConfig,
    agent: A,
    env: E,
    replay: B,
    current_obs: Vec<f32>,
    log_alpha: f64,
    callbacks: CallbackChain,
    env_steps: usize,
    grad_steps: usize,
}

impl<A: SacAgentBackend, E: Env, B: ReplayBuffer> SacTrainer<A, E, B> {
    pub fn new(config: SacConfig, agent: A, mut env: E, replay: B) -> FrameworkResult<Self> {
        config.train.validate()?;
        if config.batch_size == 0 || !(0.0..=1.0).contains(&config.tau) {
            return Err(FrameworkError::InvalidConfig(
                "SacConfig requires batch_size >= 1 and tau in [0, 1]".to_owned(),
            ));
        }
        let current_obs = env.reset(Some(config.train.seed))?;
        let log_alpha = config.initial_alpha.max(1e-6).ln();
        Ok(Self {
            config,
            agent,
            env,
            replay,
            current_obs,
            log_alpha,
            callbacks: CallbackChain::new(),
            env_steps: 0,
            grad_steps: 0,
        })
    }

    pub fn with_callback(mut self, cb: Arc<dyn Callback>) -> Self {
        self.callbacks.push(cb);
        self
    }

    pub fn alpha(&self) -> f64 {
        self.log_alpha.exp()
    }

    pub fn agent(&self) -> &A {
        &self.agent
    }

    pub fn replay_len(&self) -> usize {
        self.replay.len()
    }

    /// Executes `collect_steps` environment interactions and (once warmed up) one SAC gradient step.
    pub fn train_step(&mut self, collect_steps: usize) -> FrameworkResult<StepSummary> {
        let mut reward_acc = 0.0;
        for _ in 0..collect_steps.max(1) {
            let sampled = self.agent.sample_action(&self.current_obs, false)?;
            let action = Action::Continuous(sampled.action);
            let out = self.env.step(&action)?;
            let rew = ensure_finite_scalar("SacTrainer::env_reward", out.reward)?;
            reward_acc += rew as f64;
            let tr = EnvTransition {
                obs: self.current_obs.clone(),
                action,
                reward: out.reward,
                next_obs: out.obs.clone(),
                terminated: out.terminated,
                truncated: out.truncated,
                log_prob: sampled.log_prob,
                value: 0.0,
            };
            self.replay.push(tr);
            self.env_steps += 1;
            if out.done() {
                self.current_obs = self.env.reset(Some(self.config.train.seed + self.env_steps as u64))?;
            } else {
                self.current_obs = out.obs;
            }
        }

        let mut critic_loss = 0.0;
        let mut actor_loss = 0.0;
        let mut alpha_loss = 0.0;
        let mut grad_norm = 0.0;

        if self.replay.len() >= self.config.learning_starts.max(self.config.batch_size) {
            let batch = self.replay.sample(self.config.batch_size)?;
            let alpha = self.log_alpha.exp();
            let n = batch.transitions.len();

            let mut q_preds = Vec::with_capacity(n);
            let mut q_targets = Vec::with_capacity(n);
            let mut obs_batch = Vec::with_capacity(n);
            let mut cur_log_probs = Vec::with_capacity(n);
            let mut cur_min_qs = Vec::with_capacity(n);

            for tr in &batch.transitions {
                let act = tr.action.as_continuous().ok_or_else(|| {
                    FrameworkError::InvalidConfig("SacTrainer requires Continuous actions".to_owned())
                })?;
                let (q1, q2) = self.agent.eval_q_pair(&tr.obs, act)?;
                q_preds.push(0.5 * (q1 + q2));

                let next_sample = self.agent.sample_action(&tr.next_obs, false)?;
                let (tq1, tq2) = self
                    .agent
                    .eval_target_q_pair(&tr.next_obs, &next_sample.action)?;
                let min_tq = tq1.min(tq2) as f64;
                let non_term = if tr.terminated { 0.0 } else { 1.0 };
                let target = (tr.reward as f64)
                    + self.config.gamma * non_term * (min_tq - alpha * (next_sample.log_prob as f64));
                q_targets.push(target as f32);

                let cur_sample = self.agent.sample_action(&tr.obs, false)?;
                let (cq1, cq2) = self.agent.eval_q_pair(&tr.obs, &cur_sample.action)?;
                cur_log_probs.push(cur_sample.log_prob);
                cur_min_qs.push(cq1.min(cq2));
                obs_batch.push(tr.obs.clone());
            }

            let (c_loss, td_errors) =
                sac_critic_loss(&q_preds, &q_targets, Some(&batch.weights))?;
            critic_loss = c_loss;
            let _ = self.replay.update_priorities(&batch.indices, &td_errors);

            let c_gn = ensure_finite_f64(
                "SacTrainer::critic_grad_norm",
                self.agent.update_critics(
                    &batch.transitions,
                    &q_targets,
                    &batch.weights,
                    self.config.train.learning_rate,
                )?,
            )?;

            actor_loss = sac_actor_loss(&cur_log_probs, &cur_min_qs, alpha)?;
            let a_gn = ensure_finite_f64(
                "SacTrainer::actor_grad_norm",
                self.agent.update_actor(
                    &obs_batch,
                    alpha,
                    self.config.train.learning_rate,
                )?,
            )?;
            grad_norm = ensure_finite_f64("SacTrainer::grad_norm", (c_gn * c_gn + a_gn * a_gn).sqrt())?;

            if self.config.auto_alpha {
                let (al, g_log_alpha) =
                    sac_alpha_loss(self.log_alpha, &cur_log_probs, self.config.target_entropy)?;
                alpha_loss = al;
                self.log_alpha = (self.log_alpha - self.config.alpha_lr * g_log_alpha).clamp(-10.0, 4.0);
            }

            self.agent.soft_update_targets(self.config.tau)?;
            self.grad_steps += 1;
        }

        let mut metrics = MetricMap::new();
        metrics.insert("sac/critic_loss", critic_loss);
        metrics.insert("sac/actor_loss", actor_loss);
        metrics.insert("sac/alpha_loss", alpha_loss);
        metrics.insert("sac/alpha", self.alpha());
        metrics.insert("sac/mean_step_reward", reward_acc / (collect_steps.max(1) as f64));
        metrics.insert("sac/env_steps", self.env_steps as f64);
        metrics.insert("train/grad_norm", grad_norm);
        ensure_finite_metrics("SacTrainer::train_step", &metrics)?;

        let _ = self.callbacks.emit(TrainEvent::StepEnd {
            step: self.grad_steps,
            metrics: &metrics,
        })?;

        Ok(StepSummary {
            step: self.grad_steps,
            loss: critic_loss + actor_loss,
            grad_norm,
            weight_generation: self.agent.weight_generation(),
            metrics,
        })
    }
}
