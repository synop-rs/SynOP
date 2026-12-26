//! Centralized Training, Decentralized Execution (CTDE) Multi-Agent PPO Trainer (`MappoTrainer`).
//!
//! Supports both:
//! - **CTDE MAPPO** (`use_centralized_critic = true`): decentralized per-agent actors conditioned
//!   solely on local observations `o_i`, paired with a centralized value function `V_i(s_global)`
//!   conditioned on the joint global state.
//! - **IPPO** (`use_centralized_critic = false`): fully independent per-agent actors and critics
//!   conditioned exclusively on local observations `o_i`.
//!
//! Includes configurable cooperative/individual reward blending (`w * r_i + (1 - w) * r_team`),
//! per-agent GAE with centralized value bootstrapping, clipped PPO surrogate + entropy bonus,
//! optional `WeightSyncPort` publication, and full `CallbackChain` lifecycle telemetry.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackAction, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap, TrainConfig};
use crate::core::numeric::{
    ensure_finite_f32, ensure_finite_f64, ensure_finite_metrics, ensure_finite_scalar,
};
use crate::core::trainer::StepSummary;
use crate::rl::advantage::GaeEstimator;
use crate::rl::losses::{ppo_clip_loss_masked, KlEstimator};
use crate::rl::space::MultiAgentTransition;
use crate::rl::spi::{MultiAgentActorCritic, MultiAgentEnv, WeightSyncPort};

/// Configuration for [`MappoTrainer`].
#[derive(Debug, Clone, PartialEq)]
pub struct MappoConfig {
    pub train: TrainConfig,
    /// Number of synchronous multi-agent environment steps per rollout (default `32`).
    pub rollout_steps: usize,
    /// Number of PPO optimization epochs over each collected rollout (default `4`).
    pub ppo_epochs: usize,
    /// Discount factor `gamma in [0, 1]` (default `0.99`).
    pub gamma: f64,
    /// GAE smoothing parameter `lambda in [0, 1]` (default `0.95`).
    pub gae_lambda: f64,
    /// Symmetric PPO clipping epsilon (default `0.2`).
    pub clip_range: f64,
    /// Critic value-loss coefficient (default `0.5`).
    pub vf_coef: f64,
    /// Policy entropy bonus coefficient (default `0.01`).
    pub entropy_coef: f64,
    /// Blends `w * r_i + (1 - w) * r_team`: `0.0` = pure cooperative team reward,
    /// `1.0` = pure individual agent reward (default `0.5`).
    pub individual_reward_weight: f64,
    /// Whether to normalize per-agent GAE advantages to zero mean / unit std (default `true`).
    pub normalize_advantages: bool,
    /// `true` = CTDE MAPPO (centralized critic on `global_state`);
    /// `false` = IPPO (decentralized critic on local `obs_i`) (default `true`).
    pub use_centralized_critic: bool,
}

impl Default for MappoConfig {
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
            individual_reward_weight: 0.5,
            normalize_advantages: true,
            use_centralized_critic: true,
        }
    }
}

impl MappoConfig {
    pub fn validate(&self) -> FrameworkResult<()> {
        self.train.validate()?;
        if self.rollout_steps == 0 {
            return Err(FrameworkError::InvalidConfig(
                "MappoConfig::rollout_steps must be >= 1".to_owned(),
            ));
        }
        if self.ppo_epochs == 0 {
            return Err(FrameworkError::InvalidConfig(
                "MappoConfig::ppo_epochs must be >= 1".to_owned(),
            ));
        }
        ensure_finite_f64("MappoConfig::gamma", self.gamma)?;
        ensure_finite_f64("MappoConfig::gae_lambda", self.gae_lambda)?;
        ensure_finite_f64("MappoConfig::clip_range", self.clip_range)?;
        ensure_finite_f64("MappoConfig::vf_coef", self.vf_coef)?;
        ensure_finite_f64("MappoConfig::entropy_coef", self.entropy_coef)?;
        ensure_finite_f64(
            "MappoConfig::individual_reward_weight",
            self.individual_reward_weight,
        )?;
        if !(0.0..=1.0).contains(&self.gamma) {
            return Err(FrameworkError::InvalidConfig(
                "MappoConfig::gamma must lie in [0, 1]".to_owned(),
            ));
        }
        if !(0.0..=1.0).contains(&self.gae_lambda) {
            return Err(FrameworkError::InvalidConfig(
                "MappoConfig::gae_lambda must lie in [0, 1]".to_owned(),
            ));
        }
        if self.clip_range < 0.0 || self.vf_coef < 0.0 || self.entropy_coef < 0.0 {
            return Err(FrameworkError::InvalidConfig(
                "MappoConfig clip_range, vf_coef, and entropy_coef must be >= 0".to_owned(),
            ));
        }
        if !(0.0..=1.0).contains(&self.individual_reward_weight) {
            return Err(FrameworkError::InvalidConfig(
                "MappoConfig::individual_reward_weight must lie in [0, 1]".to_owned(),
            ));
        }
        Ok(())
    }
}

/// On-policy CTDE Multi-Agent PPO (MAPPO / IPPO) trainer.
pub struct MappoTrainer<A: MultiAgentActorCritic, E: MultiAgentEnv> {
    config: MappoConfig,
    actor_critic: A,
    env: E,
    current_obs_per_agent: Vec<Vec<f32>>,
    current_global_state: Vec<f32>,
    weight_sync: Option<Arc<dyn WeightSyncPort>>,
    callbacks: CallbackChain,
    step: usize,
    env_steps_total: usize,
    reset_counter: u64,
}

impl<A: MultiAgentActorCritic, E: MultiAgentEnv> MappoTrainer<A, E> {
    pub fn new(config: MappoConfig, actor_critic: A, mut env: E) -> FrameworkResult<Self> {
        config.validate()?;
        let num_agents = env.num_agents();
        if num_agents == 0 {
            return Err(FrameworkError::InvalidConfig(
                "MappoTrainer requires MultiAgentEnv with num_agents >= 1".to_owned(),
            ));
        }
        let (current_obs_per_agent, current_global_state) =
            env.reset_multi(Some(config.train.seed))?;
        if current_obs_per_agent.len() != num_agents {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{num_agents} initial agent observations"),
                actual: format!("{} observations", current_obs_per_agent.len()),
            });
        }
        for (i, obs) in current_obs_per_agent.iter().enumerate() {
            ensure_finite_f32(&format!("MappoTrainer::init_obs[{i}]"), obs)?;
        }
        ensure_finite_f32("MappoTrainer::init_global_state", &current_global_state)?;

        Ok(Self {
            config,
            actor_critic,
            env,
            current_obs_per_agent,
            current_global_state,
            weight_sync: None,
            callbacks: CallbackChain::new(),
            step: 0,
            env_steps_total: 0,
            reset_counter: 0,
        })
    }

    pub fn with_weight_sync(mut self, port: Arc<dyn WeightSyncPort>) -> Self {
        self.weight_sync = Some(port);
        self
    }

    pub fn with_callback(mut self, cb: Arc<dyn Callback>) -> Self {
        self.callbacks.push(cb);
        self
    }

    pub fn actor_critic(&self) -> &A {
        &self.actor_critic
    }

    pub fn actor_critic_mut(&mut self) -> &mut A {
        &mut self.actor_critic
    }

    pub fn env(&self) -> &E {
        &self.env
    }

    pub fn env_mut(&mut self) -> &mut E {
        &mut self.env
    }

    pub fn config(&self) -> &MappoConfig {
        &self.config
    }

    pub fn env_steps_total(&self) -> usize {
        self.env_steps_total
    }

    /// Collects `rollout_steps` synchronous multi-agent steps, computes per-agent GAE
    /// with centralized (MAPPO) or local (IPPO) value bootstrapping, runs `ppo_epochs`
    /// clipped surrogate updates, and optionally synchronizes weights via `WeightSyncPort`.
    pub fn train_step(&mut self) -> FrameworkResult<StepSummary> {
        let num_agents = self.env.num_agents();
        let horizon = self.config.rollout_steps;
        let w_ind = self.config.individual_reward_weight;
        let w_team = 1.0 - w_ind;

        let mut per_agent_traj: Vec<Vec<MultiAgentTransition>> =
            (0..num_agents).map(|_| Vec::with_capacity(horizon)).collect();
        let mut team_reward_sum = 0.0f64;
        let mut agent_reward_sum = 0.0f64;
        let mut episodes_completed = 0usize;

        for _ in 0..horizon {
            let mut actions = Vec::with_capacity(num_agents);
            let mut log_probs = Vec::with_capacity(num_agents);
            let mut values = Vec::with_capacity(num_agents);

            for i in 0..num_agents {
                let obs_i = &self.current_obs_per_agent[i];
                let (action, lp) = self.actor_critic.act(i, obs_i)?;
                let lp = ensure_finite_scalar("MappoTrainer::act::log_prob", lp)?;

                let critic_state: &[f32] = if self.config.use_centralized_critic {
                    &self.current_global_state
                } else {
                    obs_i
                };
                let val = ensure_finite_scalar(
                    "MappoTrainer::central_value",
                    self.actor_critic.central_value(critic_state, i)?,
                )?;

                actions.push(action);
                log_probs.push(lp);
                values.push(val);
            }

            let step_out = self.env.step_multi(&actions)?;
            if step_out.obs_per_agent.len() != num_agents
                || step_out.rewards_per_agent.len() != num_agents
                || step_out.terminated_per_agent.len() != num_agents
            {
                return Err(FrameworkError::ShapeMismatch {
                    expected: format!(
                        "obs/rewards/terminated all length {num_agents} from MultiAgentEnv"
                    ),
                    actual: format!(
                        "obs={}, rewards={}, terminated={}",
                        step_out.obs_per_agent.len(),
                        step_out.rewards_per_agent.len(),
                        step_out.terminated_per_agent.len()
                    ),
                });
            }

            let team_rew =
                ensure_finite_scalar("MappoTrainer::team_reward", step_out.team_reward)?;
            ensure_finite_f32("MappoTrainer::rewards_per_agent", &step_out.rewards_per_agent)?;
            ensure_finite_f32("MappoTrainer::next_global_state", &step_out.global_state)?;
            for (i, obs) in step_out.obs_per_agent.iter().enumerate() {
                ensure_finite_f32(&format!("MappoTrainer::next_obs[{i}]"), obs)?;
            }

            team_reward_sum += team_rew as f64;

            for i in 0..num_agents {
                let r_ind = step_out.rewards_per_agent[i] as f64;
                let blended = ensure_finite_scalar(
                    "MappoTrainer::blended_reward",
                    (w_ind * r_ind + w_team * (team_rew as f64)) as f32,
                )?;
                agent_reward_sum += blended as f64;

                let (critic_state, next_critic_state) = if self.config.use_centralized_critic {
                    (
                        self.current_global_state.clone(),
                        step_out.global_state.clone(),
                    )
                } else {
                    (
                        self.current_obs_per_agent[i].clone(),
                        step_out.obs_per_agent[i].clone(),
                    )
                };

                per_agent_traj[i].push(MultiAgentTransition {
                    agent_idx: i,
                    obs: self.current_obs_per_agent[i].clone(),
                    global_state: critic_state,
                    action: actions[i].clone(),
                    reward: blended,
                    next_obs: step_out.obs_per_agent[i].clone(),
                    next_global_state: next_critic_state,
                    terminated: step_out.terminated_per_agent[i],
                    truncated: step_out.truncated,
                    log_prob: log_probs[i],
                    value: values[i],
                });
            }

            self.env_steps_total += 1;

            if step_out.all_done() {
                episodes_completed += 1;
                self.reset_counter = self.reset_counter.wrapping_add(1);
                let reset_seed = self.config.train.seed.wrapping_add(self.reset_counter);
                let (new_obs, new_global) = self.env.reset_multi(Some(reset_seed))?;
                if new_obs.len() != num_agents {
                    return Err(FrameworkError::ShapeMismatch {
                        expected: format!("{num_agents} reset agent observations"),
                        actual: format!("{} observations", new_obs.len()),
                    });
                }
                for (i, obs) in new_obs.iter().enumerate() {
                    ensure_finite_f32(&format!("MappoTrainer::reset_obs[{i}]"), obs)?;
                }
                ensure_finite_f32("MappoTrainer::reset_global_state", &new_global)?;
                self.current_obs_per_agent = new_obs;
                self.current_global_state = new_global;
            } else {
                self.current_obs_per_agent = step_out.obs_per_agent;
                self.current_global_state = step_out.global_state;
            }
        }

        let team_reward_mean = team_reward_sum / (horizon as f64);
        let agent_reward_mean = agent_reward_sum / ((horizon * num_agents) as f64);

        let mut rollout_metrics = MetricMap::new();
        rollout_metrics.insert("mappo/team_reward_mean", team_reward_mean);
        rollout_metrics.insert("mappo/agent_reward_mean", agent_reward_mean);
        rollout_metrics.insert("mappo/episodes_completed", episodes_completed as f64);
        let _ = self.callbacks.emit(TrainEvent::RolloutEnd {
            step: self.step + 1,
            sample_count: horizon * num_agents,
            metrics: &rollout_metrics,
        })?;

        let gae = GaeEstimator {
            gamma: self.config.gamma,
            lambda: self.config.gae_lambda,
            normalize: self.config.normalize_advantages,
        };

        let total_transitions = num_agents * horizon;
        let mut flat_transitions = Vec::with_capacity(total_transitions);
        let mut flat_advantages = Vec::with_capacity(total_transitions);
        let mut flat_returns = Vec::with_capacity(total_transitions);

        for (i, traj) in per_agent_traj.iter().enumerate() {
            let rewards: Vec<f32> = traj.iter().map(|t| t.reward).collect();
            let values: Vec<f32> = traj.iter().map(|t| t.value).collect();
            let dones: Vec<bool> = traj.iter().map(|t| t.done()).collect();
            let last_v = if dones.last().copied().unwrap_or(true) {
                0.0
            } else {
                let boot_state = &traj.last().unwrap().next_global_state;
                ensure_finite_scalar(
                    "MappoTrainer::bootstrap_value",
                    self.actor_critic.central_value(boot_state, i)?,
                )?
            };
            let gae_out = gae.compute(&rewards, &values, &dones, last_v)?;
            flat_transitions.extend(traj.iter().cloned());
            flat_advantages.extend(gae_out.advantages);
            flat_returns.extend(gae_out.returns);
        }

        let old_lps: Vec<f32> = flat_transitions.iter().map(|t| t.log_prob).collect();
        let mut last_total_loss = 0.0;
        let mut last_policy_loss = 0.0;
        let mut last_value_loss = 0.0;
        let mut last_entropy = 0.0;
        let mut last_clip_fraction = 0.0;
        let mut last_grad_norm = 0.0;

        for _ in 0..self.config.ppo_epochs {
            let mut new_lps = Vec::with_capacity(flat_transitions.len());
            let mut new_vals = Vec::with_capacity(flat_transitions.len());
            let mut entropies = Vec::with_capacity(flat_transitions.len());

            for tr in &flat_transitions {
                let (lp, val, ent) = self.actor_critic.evaluate(
                    tr.agent_idx,
                    &tr.obs,
                    &tr.global_state,
                    &tr.action,
                )?;
                new_lps.push(lp);
                new_vals.push(val);
                entropies.push(ent);
            }
            ensure_finite_f32("MappoTrainer::new_lps", &new_lps)?;
            ensure_finite_f32("MappoTrainer::new_vals", &new_vals)?;
            ensure_finite_f32("MappoTrainer::entropies", &entropies)?;

            let out = ppo_clip_loss_masked(
                &new_lps,
                &old_lps,
                &flat_advantages,
                None,
                self.config.clip_range,
                self.config.clip_range,
                self.config.entropy_coef,
                None,
                0.0,
                KlEstimator::K3,
            )?;

            let vf_loss = ensure_finite_f64(
                "MappoTrainer::value_loss",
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
            let mean_entropy = ensure_finite_f64(
                "MappoTrainer::entropy",
                entropies.iter().map(|&e| e as f64).sum::<f64>()
                    / (entropies.len().max(1) as f64),
            )?;

            last_policy_loss = out.policy_loss;
            last_value_loss = vf_loss;
            last_entropy = mean_entropy;
            last_clip_fraction = out.clip_fraction;
            last_total_loss = ensure_finite_f64(
                "MappoTrainer::total_loss",
                out.total_loss + self.config.vf_coef * vf_loss,
            )?;

            last_grad_norm = ensure_finite_f64(
                "MappoTrainer::grad_norm",
                self.actor_critic.update_batch(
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
        let mut gen = self.actor_critic.weight_generation();

        if let (Some(every), Some(port)) =
            (self.config.train.weight_sync_every, &self.weight_sync)
        {
            if every > 0 && self.step % every == 0 {
                let params = self.actor_critic.snapshot_params()?;
                let receipt = port.sync_weights(gen, &params)?;
                gen = receipt.generation;
                let _ = self.callbacks.emit(TrainEvent::WeightSync {
                    step: self.step,
                    generation: gen,
                })?;
            }
        }

        let mut metrics = MetricMap::new();
        metrics.insert("mappo/team_reward_mean", team_reward_mean);
        metrics.insert("mappo/agent_reward_mean", agent_reward_mean);
        metrics.insert("mappo/policy_loss", last_policy_loss);
        metrics.insert("mappo/value_loss", last_value_loss);
        metrics.insert("mappo/entropy", last_entropy);
        metrics.insert("mappo/clip_fraction", last_clip_fraction);
        metrics.insert("mappo/grad_norm", last_grad_norm);
        metrics.insert("mappo/env_steps_total", self.env_steps_total as f64);
        metrics.insert("mappo/episodes_completed", episodes_completed as f64);
        ensure_finite_metrics("MappoTrainer::train_step", &metrics)?;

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
