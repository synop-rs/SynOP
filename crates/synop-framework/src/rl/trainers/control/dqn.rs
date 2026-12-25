//! Off-Policy Double-DQN Trainer (`DqnTrainer`) for discrete control with linear
//! epsilon-greedy exploration, ReplayBuffer / PER priority feedback, Huber loss,
//! and periodic hard or Polyak soft target network synchronization.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap, TrainConfig};
use crate::core::trainer::StepSummary;
use crate::rl::losses::double_dqn_huber_loss;
use crate::core::numeric::{ensure_finite_f32, ensure_finite_f64, ensure_finite_metrics, ensure_finite_scalar};
use crate::rl::space::{Action, ActionSpace, EnvTransition};
use crate::rl::spi::{DeterministicRng, Env, ReplayBuffer};

/// Open SPI for discrete Q-network backends (MLP, Dueling-DQN, C51-mean, CNN).
pub trait DqnAgentBackend: Send + Sync {
    fn q_values(&self, obs: &[f32]) -> FrameworkResult<Vec<f32>>;
    fn target_q_values(&self, obs: &[f32]) -> FrameworkResult<Vec<f32>>;

    fn update_q_network(
        &mut self,
        transitions: &[EnvTransition],
        targets: &[f32],
        is_weights: &[f32],
        huber_delta: f64,
        learning_rate: f64,
    ) -> FrameworkResult<f64>;

    /// Syncs target Q-network with online Q-network (`tau == 1.0` for hard copy).
    fn sync_target_network(&mut self, tau: f64) -> FrameworkResult<()>;

    fn weight_generation(&self) -> u64;
}

#[derive(Debug, Clone, PartialEq)]
pub struct DqnConfig {
    pub train: TrainConfig,
    pub gamma: f64,
    pub batch_size: usize,
    pub learning_starts: usize,
    pub target_update_every: usize,
    pub target_tau: f64,
    pub huber_delta: f64,
    pub eps_start: f64,
    pub eps_end: f64,
    pub eps_decay_steps: usize,
}

impl Default for DqnConfig {
    fn default() -> Self {
        Self {
            train: TrainConfig::default(),
            gamma: 0.99,
            batch_size: 32,
            learning_starts: 32,
            target_update_every: 10,
            target_tau: 1.0,
            huber_delta: 1.0,
            eps_start: 1.0,
            eps_end: 0.05,
            eps_decay_steps: 500,
        }
    }
}

pub struct DqnTrainer<A: DqnAgentBackend, E: Env, B: ReplayBuffer> {
    config: DqnConfig,
    agent: A,
    env: E,
    replay: B,
    num_actions: usize,
    current_obs: Vec<f32>,
    rng: DeterministicRng,
    callbacks: CallbackChain,
    env_steps: usize,
    grad_steps: usize,
}

impl<A: DqnAgentBackend, E: Env, B: ReplayBuffer> DqnTrainer<A, E, B> {
    pub fn new(config: DqnConfig, agent: A, mut env: E, replay: B) -> FrameworkResult<Self> {
        config.train.validate()?;
        let num_actions = match env.action_space() {
            ActionSpace::Discrete(n) if n > 0 => n,
            other => {
                return Err(FrameworkError::InvalidConfig(format!(
                    "DqnTrainer requires Discrete action space, got {other:?}"
                )))
            }
        };
        let current_obs = env.reset(Some(config.train.seed))?;
        let rng = DeterministicRng::new(config.train.seed ^ 0xD00D_F00D);
        Ok(Self {
            config,
            agent,
            env,
            replay,
            num_actions,
            current_obs,
            rng,
            callbacks: CallbackChain::new(),
            env_steps: 0,
            grad_steps: 0,
        })
    }

    pub fn with_callback(mut self, cb: Arc<dyn Callback>) -> Self {
        self.callbacks.push(cb);
        self
    }

    pub fn epsilon(&self) -> f64 {
        let decay = self.config.eps_decay_steps.max(1) as f64;
        let frac = ((self.env_steps as f64) / decay).min(1.0);
        self.config.eps_start + frac * (self.config.eps_end - self.config.eps_start)
    }

    pub fn agent(&self) -> &A {
        &self.agent
    }

    fn select_action(&mut self, obs: &[f32]) -> FrameworkResult<usize> {
        if self.rng.next_f64() < self.epsilon() {
            Ok(self.rng.next_usize(self.num_actions))
        } else {
            let qs = self.agent.q_values(obs)?;
            let best = qs
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0);
            Ok(best)
        }
    }

    pub fn train_step(&mut self, collect_steps: usize) -> FrameworkResult<StepSummary> {
        let mut reward_acc = 0.0;
        for _ in 0..collect_steps.max(1) {
            let obs = self.current_obs.clone();
            let a_idx = self.select_action(&obs)?;
            let action = Action::Discrete(a_idx);
            let out = self.env.step(&action)?;
            let rew = ensure_finite_scalar("DqnTrainer::env_reward", out.reward)?;
            reward_acc += rew as f64;
            self.replay.push(EnvTransition {
                obs: self.current_obs.clone(),
                action,
                reward: out.reward,
                next_obs: out.obs.clone(),
                terminated: out.terminated,
                truncated: out.truncated,
                log_prob: 0.0,
                value: 0.0,
            });
            self.env_steps += 1;
            if out.done() {
                self.current_obs =
                    self.env.reset(Some(self.config.train.seed + self.env_steps as u64))?;
            } else {
                self.current_obs = out.obs;
            }
        }

        let mut loss = 0.0;
        let mut grad_norm = 0.0;

        if self.replay.len() >= self.config.learning_starts.max(self.config.batch_size) {
            let batch = self.replay.sample(self.config.batch_size)?;
            let n = batch.transitions.len();
            let mut q_taken = Vec::with_capacity(n);
            let mut targets = Vec::with_capacity(n);

            for tr in &batch.transitions {
                let act = tr.action.as_discrete().ok_or_else(|| {
                    FrameworkError::InvalidConfig("DqnTrainer requires Discrete actions".to_owned())
                })?;
                let qs = self.agent.q_values(&tr.obs)?;
                ensure_finite_f32("DqnTrainer::q_values", &qs)?;
                q_taken.push(qs[act]);

                // Double-DQN: online argmax action evaluated by target Q-network.
                let next_online_qs = self.agent.q_values(&tr.next_obs)?;
                ensure_finite_f32("DqnTrainer::next_online_q_values", &next_online_qs)?;
                let best_next_a = next_online_qs
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                let next_target_qs = self.agent.target_q_values(&tr.next_obs)?;
                ensure_finite_f32("DqnTrainer::next_target_q_values", &next_target_qs)?;
                let non_term = if tr.terminated { 0.0 } else { 1.0 };
                let target = (tr.reward as f64)
                    + self.config.gamma * non_term * (next_target_qs[best_next_a] as f64);
                targets.push(target as f32);
            }

            let (huber, td_errors) = double_dqn_huber_loss(
                &q_taken,
                &targets,
                self.config.huber_delta,
                Some(&batch.weights),
            )?;
            loss = huber;
            let _ = self.replay.update_priorities(&batch.indices, &td_errors);

            grad_norm = ensure_finite_f64(
                "DqnTrainer::grad_norm",
                self.agent.update_q_network(
                    &batch.transitions,
                    &targets,
                    &batch.weights,
                    self.config.huber_delta,
                    self.config.train.learning_rate,
                )?,
            )?;
            self.grad_steps += 1;

            if self.config.target_update_every > 0
                && self.grad_steps % self.config.target_update_every == 0
            {
                self.agent.sync_target_network(self.config.target_tau)?;
            }
        }

        let mut metrics = MetricMap::new();
        metrics.insert("dqn/loss", loss);
        metrics.insert("dqn/epsilon", self.epsilon());
        metrics.insert("dqn/mean_step_reward", reward_acc / (collect_steps.max(1) as f64));
        metrics.insert("dqn/env_steps", self.env_steps as f64);
        metrics.insert("train/grad_norm", grad_norm);
        ensure_finite_metrics("DqnTrainer::train_step", &metrics)?;

        let _ = self.callbacks.emit(TrainEvent::StepEnd {
            step: self.grad_steps,
            metrics: &metrics,
        })?;

        Ok(StepSummary {
            step: self.grad_steps,
            loss,
            grad_norm,
            weight_generation: self.agent.weight_generation(),
            metrics,
        })
    }
}
