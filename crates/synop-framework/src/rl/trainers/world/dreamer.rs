//! Model-Based World Model RL Trainer (`DreamerTrainer` — DreamerV3 / Dyna style).
//!
//! 1. Interacts with real `Env`, pushing transitions to `ReplayBuffer`
//! 2. Updates latent world model dynamics/reward/continue heads on replay batches
//! 3. Imagines latent rollouts of length `imagination_horizon`
//! 4. Computes `dreamer_lambda_returns` + normalized advantages and trains actor-critic in imagination.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap, TrainConfig};
use crate::core::trainer::StepSummary;
use crate::rl::losses::dreamer_lambda_returns;
use crate::core::numeric::{ensure_finite_f32, ensure_finite_f64, ensure_finite_metrics, ensure_finite_scalar};
use crate::rl::space::EnvTransition;
use crate::rl::spi::{Env, ReplayBuffer, WorldModelBackend};

#[derive(Debug, Clone, PartialEq)]
pub struct DreamerConfig {
    pub train: TrainConfig,
    pub world_model_lr: f64,
    pub batch_size: usize,
    pub learning_starts: usize,
    pub imagination_horizon: usize,
    pub gamma: f64,
    pub lambda: f64,
}

impl Default for DreamerConfig {
    fn default() -> Self {
        Self {
            train: TrainConfig::default(),
            world_model_lr: 3e-4,
            batch_size: 16,
            learning_starts: 16,
            imagination_horizon: 8,
            gamma: 0.99,
            lambda: 0.95,
        }
    }
}

pub struct DreamerTrainer<W: WorldModelBackend, E: Env, B: ReplayBuffer> {
    config: DreamerConfig,
    world: W,
    env: E,
    replay: B,
    current_obs: Vec<f32>,
    callbacks: CallbackChain,
    env_steps: usize,
    grad_steps: usize,
}

impl<W: WorldModelBackend, E: Env, B: ReplayBuffer> DreamerTrainer<W, E, B> {
    pub fn new(config: DreamerConfig, world: W, mut env: E, replay: B) -> FrameworkResult<Self> {
        config.train.validate()?;
        if config.imagination_horizon == 0 || config.batch_size == 0 {
            return Err(FrameworkError::InvalidConfig(
                "DreamerConfig imagination_horizon and batch_size must be >= 1".to_owned(),
            ));
        }
        let current_obs = env.reset(Some(config.train.seed))?;
        Ok(Self {
            config,
            world,
            env,
            replay,
            current_obs,
            callbacks: CallbackChain::new(),
            env_steps: 0,
            grad_steps: 0,
        })
    }

    pub fn with_callback(mut self, cb: Arc<dyn Callback>) -> Self {
        self.callbacks.push(cb);
        self
    }

    pub fn world(&self) -> &W {
        &self.world
    }

    pub fn train_step(&mut self, collect_steps: usize) -> FrameworkResult<StepSummary> {
        let mut real_reward_acc = 0.0;
        for _ in 0..collect_steps.max(1) {
            let (action, log_prob, value) = self.world.act_real(&self.current_obs)?;
            let step_out = self.env.step(&action)?;
            let rew = ensure_finite_scalar("DreamerTrainer::env_reward", step_out.reward)?;
            real_reward_acc += rew as f64;
            self.replay.push(EnvTransition {
                obs: self.current_obs.clone(),
                action,
                reward: step_out.reward,
                next_obs: step_out.obs.clone(),
                terminated: step_out.terminated,
                truncated: step_out.truncated,
                log_prob,
                value,
            });
            self.env_steps += 1;
            if step_out.done() {
                self.current_obs =
                    self.env.reset(Some(self.config.train.seed + self.env_steps as u64))?;
            } else {
                self.current_obs = step_out.obs;
            }
        }

        let mut wm_total = 0.0;
        let mut actor_loss = 0.0;
        let mut critic_loss = 0.0;
        let mut grad_norm = 0.0;
        let mut dyn_kl = 0.0;

        if self.replay.len() >= self.config.learning_starts.max(self.config.batch_size) {
            let batch = self.replay.sample(self.config.batch_size)?;
            let wm_stats = self
                .world
                .update_world_model(&batch.transitions, self.config.world_model_lr)?;
            dyn_kl = ensure_finite_f64("DreamerTrainer::dynamics_kl", wm_stats.dynamics_kl)?;
            wm_total = ensure_finite_f64(
                "DreamerTrainer::world_model_loss",
                wm_stats.dynamics_kl
                    + wm_stats.recon_loss
                    + wm_stats.reward_loss
                    + wm_stats.continue_loss,
            )?;
            ensure_finite_f64("DreamerTrainer::wm_grad_norm", wm_stats.grad_norm)?;

            let start_obs: Vec<Vec<f32>> = batch.transitions.iter().map(|t| t.obs.clone()).collect();
            let imaginations = self
                .world
                .imagine_rollouts(&start_obs, self.config.imagination_horizon)?;

            let mut all_returns = Vec::with_capacity(imaginations.len());
            let mut all_advs = Vec::with_capacity(imaginations.len());
            for im in &imaginations {
                let rets = dreamer_lambda_returns(
                    &im.predicted_rewards,
                    &im.values,
                    &im.predicted_continues,
                    self.config.gamma,
                    self.config.lambda,
                )?;
                let advs: Vec<f32> = rets
                    .iter()
                    .zip(im.values.iter())
                    .map(|(&r, &v)| r - v)
                    .collect();
                ensure_finite_f32("DreamerTrainer::imagined_advantages", &advs)?;
                all_returns.push(rets);
                all_advs.push(advs);
            }

            let (a_loss, c_loss, ac_gn) = self.world.update_actor_critic_imagined(
                &imaginations,
                &all_returns,
                &all_advs,
                self.config.train.learning_rate,
            )?;
            actor_loss = ensure_finite_f64("DreamerTrainer::actor_loss", a_loss)?;
            critic_loss = ensure_finite_f64("DreamerTrainer::critic_loss", c_loss)?;
            ensure_finite_f64("DreamerTrainer::ac_grad_norm", ac_gn)?;
            grad_norm = ensure_finite_f64(
                "DreamerTrainer::grad_norm",
                (wm_stats.grad_norm.powi(2) + ac_gn.powi(2)).sqrt(),
            )?;
            self.grad_steps += 1;
        }

        let total_loss = wm_total + actor_loss + critic_loss;
        let mut metrics = MetricMap::new();
        metrics.insert("dreamer/total_loss", total_loss);
        metrics.insert("dreamer/world_model_loss", wm_total);
        metrics.insert("dreamer/dynamics_kl", dyn_kl);
        metrics.insert("dreamer/actor_loss", actor_loss);
        metrics.insert("dreamer/critic_loss", critic_loss);
        metrics.insert("dreamer/real_step_reward", real_reward_acc / (collect_steps.max(1) as f64));
        metrics.insert("dreamer/env_steps", self.env_steps as f64);
        metrics.insert("train/grad_norm", grad_norm);
        ensure_finite_metrics("DreamerTrainer::train_step", &metrics)?;

        let _ = self.callbacks.emit(TrainEvent::StepEnd {
            step: self.grad_steps,
            metrics: &metrics,
        })?;

        Ok(StepSummary {
            step: self.grad_steps,
            loss: total_loss,
            grad_norm,
            weight_generation: self.world.weight_generation(),
            metrics,
        })
    }
}
