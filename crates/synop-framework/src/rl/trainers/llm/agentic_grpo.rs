//! Multi-Turn Tool-Use & Multi-Agent Role-Graph On-Policy RLVR Trainer (`AgenticGrpoTrainer`).
//!
//! Combines:
//! - Strict `<tool_response>` / environment token masking (`loss_mask[t] == 0` -> exact `0.0` gradient)
//! - Modern on-policy surrogates (`SurrogateObjective::PpoClip`, `Cispo`, `Gspo`)
//! - DAPO dynamic group filtering (`drop_zero_std_groups`) + Clip-Higher (`clip_low=0.2, clip_high=0.28`)
//! - Group-relative outcome advantages (`StandardGrpo`, `DrGrpo`, `Rloo`)
//! - Per-turn discounted process-reward credit assignment across `turn_boundaries`
//! - Async rollout staleness / policy-lag guard (`max_policy_lag`)
//! - Pluggable `ReferencePolicy`, `WeightSyncPort`, `Callback`, and `CheckpointPort`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::core::callback::{Callback, CallbackAction, CallbackChain, TrainEvent};
use crate::core::checkpoint::{CheckpointMeta, CheckpointPort, CheckpointSnapshot};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap, TrainConfig};
use crate::core::numeric::{ensure_finite_f32, ensure_finite_f64, ensure_finite_metrics};
use crate::core::trainer::{StepSummary, TrainRunSummary};
use crate::rl::advantage::{GrpoGroupNormalizer, RlooEstimator};
use crate::rl::losses::{surrogate_policy_loss_masked, KlEstimator, SurrogateObjective};
use crate::rl::space::{RolloutPrompt, RolloutSample, SamplePayload};
use crate::rl::spi::{PolicyBackend, ReferencePolicy, RewardFn, RolloutBackend, WeightSyncPort};
use crate::rl::trainers::llm::grpo::{filter_zero_std_groups, GrpoAdvantageKind};

/// Configuration for [`AgenticGrpoTrainer`].
#[derive(Debug, Clone, PartialEq)]
pub struct AgenticGrpoConfig {
    pub train: TrainConfig,
    pub group_size: usize,
    pub ppo_epochs: usize,
    /// Lower clipping epsilon (default `0.2`).
    pub clip_low: f64,
    /// Upper clipping epsilon (DAPO Clip-Higher default `0.28`).
    pub clip_high: f64,
    pub kl_beta: f64,
    pub kl_estimator: KlEstimator,
    pub surrogate: SurrogateObjective,
    pub advantage_kind: GrpoAdvantageKind,
    /// DAPO dynamic sampling: drop prompt groups with reward std `< 1e-6`.
    pub drop_zero_std_groups: bool,
    /// Optional staleness / policy-lag guard: samples with
    /// `policy.weight_generation().saturating_sub(traj.policy_generation) > max_lag`
    /// are excluded before scoring and gradient updates.
    pub max_policy_lag: Option<u64>,
    /// Discount factor `gamma in [0, 1]` applied backwards across per-turn `turn_rewards`.
    pub turn_gamma: f64,
    /// Weight blending discounted per-turn process returns into token advantages alongside
    /// terminal group-relative outcome advantage (`0.0` disables process-reward shaping).
    pub turn_reward_weight: f64,
}

impl Default for AgenticGrpoConfig {
    fn default() -> Self {
        Self {
            train: TrainConfig::default(),
            group_size: 4,
            ppo_epochs: 1,
            clip_low: 0.2,
            clip_high: 0.28,
            kl_beta: 0.04,
            kl_estimator: KlEstimator::K3,
            surrogate: SurrogateObjective::PpoClip,
            advantage_kind: GrpoAdvantageKind::StandardGrpo,
            drop_zero_std_groups: true,
            max_policy_lag: None,
            turn_gamma: 0.99,
            turn_reward_weight: 1.0,
        }
    }
}

impl AgenticGrpoConfig {
    pub fn validate(&self) -> FrameworkResult<()> {
        self.train.validate()?;
        if self.group_size == 0 {
            return Err(FrameworkError::InvalidConfig(
                "AgenticGrpoConfig::group_size must be >= 1".to_owned(),
            ));
        }
        if self.ppo_epochs == 0 {
            return Err(FrameworkError::InvalidConfig(
                "AgenticGrpoConfig::ppo_epochs must be >= 1".to_owned(),
            ));
        }
        ensure_finite_f64("AgenticGrpoConfig::clip_low", self.clip_low)?;
        ensure_finite_f64("AgenticGrpoConfig::clip_high", self.clip_high)?;
        ensure_finite_f64("AgenticGrpoConfig::kl_beta", self.kl_beta)?;
        ensure_finite_f64("AgenticGrpoConfig::turn_gamma", self.turn_gamma)?;
        ensure_finite_f64(
            "AgenticGrpoConfig::turn_reward_weight",
            self.turn_reward_weight,
        )?;
        if self.clip_low < 0.0 || self.clip_high < 0.0 {
            return Err(FrameworkError::InvalidConfig(
                "AgenticGrpoConfig clip_low and clip_high must be >= 0".to_owned(),
            ));
        }
        if self.kl_beta < 0.0 {
            return Err(FrameworkError::InvalidConfig(
                "AgenticGrpoConfig::kl_beta must be >= 0".to_owned(),
            ));
        }
        if !(0.0..=1.0).contains(&self.turn_gamma) {
            return Err(FrameworkError::InvalidConfig(
                "AgenticGrpoConfig::turn_gamma must lie in [0, 1]".to_owned(),
            ));
        }
        Ok(())
    }
}

/// On-policy RLVR trainer for multi-turn tool-use agents and multi-agent role graphs.
pub struct AgenticGrpoTrainer<P: PolicyBackend> {
    config: AgenticGrpoConfig,
    policy: P,
    rollout: Arc<dyn RolloutBackend>,
    reward_fn: Arc<dyn RewardFn>,
    ref_policy: Option<Arc<dyn ReferencePolicy>>,
    weight_sync: Option<Arc<dyn WeightSyncPort>>,
    callbacks: CallbackChain,
    checkpoint_port: Option<Arc<dyn CheckpointPort>>,
    step: usize,
}

impl<P: PolicyBackend> AgenticGrpoTrainer<P> {
    pub fn new(
        config: AgenticGrpoConfig,
        policy: P,
        rollout: Arc<dyn RolloutBackend>,
        reward_fn: Arc<dyn RewardFn>,
    ) -> FrameworkResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            policy,
            rollout,
            reward_fn,
            ref_policy: None,
            weight_sync: None,
            callbacks: CallbackChain::new(),
            checkpoint_port: None,
            step: 0,
        })
    }

    pub fn with_ref_policy(mut self, rp: Arc<dyn ReferencePolicy>) -> Self {
        self.ref_policy = Some(rp);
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

    pub fn with_checkpoint_port(mut self, port: Arc<dyn CheckpointPort>) -> Self {
        self.checkpoint_port = Some(port);
        self
    }

    pub fn policy(&self) -> &P {
        &self.policy
    }

    pub fn policy_mut(&mut self) -> &mut P {
        &mut self.policy
    }

    pub fn config(&self) -> &AgenticGrpoConfig {
        &self.config
    }

    pub fn step(&self) -> usize {
        self.step
    }

    /// Computes per-token advantages blending terminal group-relative outcome advantage
    /// with backwards-discounted per-turn process rewards across each turn span.
    fn build_token_advantages(
        &self,
        sample: &RolloutSample,
        outcome_adv: f32,
        seq_len: usize,
    ) -> FrameworkResult<Vec<f32>> {
        match &sample.payload {
            SamplePayload::Agentic(ag) => {
                if ag.loss_mask.len() != seq_len {
                    return Err(FrameworkError::ShapeMismatch {
                        expected: format!("loss_mask length {seq_len}"),
                        actual: format!("{}", ag.loss_mask.len()),
                    });
                }
                let mut token_adv = vec![0.0f32; seq_len];
                if ag.turn_rewards.is_empty() || self.config.turn_reward_weight == 0.0 {
                    for t in 0..seq_len {
                        if ag.loss_mask[t] != 0 {
                            token_adv[t] = outcome_adv;
                        }
                    }
                    return Ok(token_adv);
                }

                ensure_finite_f32("AgenticTrajectory::turn_rewards", &ag.turn_rewards)?;
                let spans = ag.turn_spans();
                if ag.turn_rewards.len() > spans.len() {
                    return Err(FrameworkError::ShapeMismatch {
                        expected: format!("at most {} turn_rewards for {} turns", spans.len(), spans.len()),
                        actual: format!("{} turn_rewards", ag.turn_rewards.len()),
                    });
                }

                let num_turns = spans.len();
                let mut discounted = vec![0.0f64; num_turns];
                let mut running = 0.0f64;
                for k in (0..num_turns).rev() {
                    let r_k = ag.turn_rewards.get(k).copied().unwrap_or(0.0) as f64;
                    running = r_k + self.config.turn_gamma * running;
                    discounted[k] = running;
                }

                for (k, &(start, end)) in spans.iter().enumerate() {
                    let shaped =
                        (outcome_adv as f64) + self.config.turn_reward_weight * discounted[k];
                    let clamped_end = end.min(seq_len);
                    for t in start..clamped_end {
                        if ag.loss_mask[t] != 0 {
                            token_adv[t] = shaped as f32;
                        }
                    }
                }
                ensure_finite_f32("AgenticGrpoTrainer::token_advantages", &token_adv)?;
                Ok(token_adv)
            }
            SamplePayload::Tokens(_) => Ok(vec![outcome_adv; seq_len]),
            _ => Err(FrameworkError::InvalidConfig(
                "AgenticGrpoTrainer requires SamplePayload::Agentic or SamplePayload::Tokens"
                    .to_owned(),
            )),
        }
    }

    /// Runs one complete agentic RLVR iteration:
    /// rollout -> policy-lag guard -> reward scoring -> DAPO dynamic group filtering ->
    /// per-turn process + outcome credit assignment -> masked surrogate optimization ->
    /// optional weight hot-swap & checkpoint.
    pub fn train_step(&mut self, prompts: &[RolloutPrompt]) -> FrameworkResult<StepSummary> {
        if prompts.is_empty() {
            return Err(FrameworkError::EmptyBatch("AgenticGrpoTrainer::train_step"));
        }

        let raw_samples = self.rollout.generate(prompts, self.config.group_size)?;
        if raw_samples.is_empty() {
            return Err(FrameworkError::EmptyBatch(
                "AgenticGrpoTrainer rollout returned 0 samples",
            ));
        }

        let current_gen = self.policy.weight_generation();
        let mut max_policy_lag = 0u64;
        let mut dropped_stale_samples = 0usize;
        let mut fresh_samples = Vec::with_capacity(raw_samples.len());

        for sample in raw_samples {
            let sample_gen = match &sample.payload {
                SamplePayload::Agentic(ag) => {
                    if ag.old_log_probs.len() != ag.response_ids.len() {
                        return Err(FrameworkError::ShapeMismatch {
                            expected: format!("old_log_probs length {}", ag.response_ids.len()),
                            actual: format!("{}", ag.old_log_probs.len()),
                        });
                    }
                    if ag.loss_mask.len() != ag.response_ids.len() {
                        return Err(FrameworkError::ShapeMismatch {
                            expected: format!("loss_mask length {}", ag.response_ids.len()),
                            actual: format!("{}", ag.loss_mask.len()),
                        });
                    }
                    ag.policy_generation
                }
                SamplePayload::Tokens(_) => current_gen,
                _ => {
                    return Err(FrameworkError::InvalidConfig(
                        "AgenticGrpoTrainer requires SamplePayload::Agentic or SamplePayload::Tokens"
                            .to_owned(),
                    ))
                }
            };
            let lag = current_gen.saturating_sub(sample_gen);
            if lag > max_policy_lag {
                max_policy_lag = lag;
            }
            if let Some(max_lag) = self.config.max_policy_lag {
                if lag > max_lag {
                    dropped_stale_samples += 1;
                    continue;
                }
            }
            fresh_samples.push(sample);
        }

        let (reward_mean, active_samples, active_rewards, active_groups, dropped_zero_std_groups) =
            if fresh_samples.is_empty() {
                (0.0, Vec::new(), Vec::new(), 0usize, 0usize)
            } else {
                let outcomes = self.reward_fn.score(&fresh_samples)?;
                if outcomes.len() != fresh_samples.len() {
                    return Err(FrameworkError::ShapeMismatch {
                        expected: format!("{} reward outcomes", fresh_samples.len()),
                        actual: format!("{}", outcomes.len()),
                    });
                }
                let rewards: Vec<f32> = outcomes.iter().map(|o| o.score).collect();
                ensure_finite_f32("AgenticGrpoTrainer::rewards", &rewards)?;
                let r_mean =
                    rewards.iter().map(|&r| r as f64).sum::<f64>() / (rewards.len() as f64);

                let mut rollout_metrics = MetricMap::new();
                rollout_metrics.insert("rollout/reward_mean", r_mean);
                rollout_metrics.insert("rollout/sample_count", fresh_samples.len() as f64);
                rollout_metrics.insert("agentic/max_policy_lag", max_policy_lag as f64);
                let _ = self.callbacks.emit(TrainEvent::RolloutEnd {
                    step: self.step + 1,
                    sample_count: fresh_samples.len(),
                    metrics: &rollout_metrics,
                })?;

                if self.config.drop_zero_std_groups {
                    let (kept_s, kept_r, act_g, drop_g) =
                        filter_zero_std_groups(fresh_samples, rewards);
                    (r_mean, kept_s, kept_r, act_g, drop_g)
                } else {
                    let distinct_groups: BTreeMap<u64, ()> =
                        fresh_samples.iter().map(|s| (s.group_id, ())).collect();
                    let act_g = distinct_groups.len();
                    (r_mean, fresh_samples, rewards, act_g, 0usize)
                }
            };

        // Token-mask, turn-count, and role-graph observability over active trajectories.
        let mut total_tokens = 0usize;
        let mut active_tokens = 0usize;
        let mut total_turns = 0usize;
        let mut unique_roles: BTreeSet<String> = BTreeSet::new();
        for s in &active_samples {
            match &s.payload {
                SamplePayload::Agentic(ag) => {
                    total_tokens += ag.loss_mask.len();
                    active_tokens += ag.active_token_count();
                    total_turns += ag.num_turns();
                    for role in &ag.agent_roles {
                        unique_roles.insert(role.clone());
                    }
                }
                SamplePayload::Tokens(tok) => {
                    total_tokens += tok.response_ids.len();
                    active_tokens += tok.response_ids.len();
                    total_turns += usize::from(!tok.response_ids.is_empty());
                }
                _ => {}
            }
        }
        let masked_tokens = total_tokens.saturating_sub(active_tokens);
        let active_token_fraction = if total_tokens > 0 {
            (active_tokens as f64) / (total_tokens as f64)
        } else {
            0.0
        };
        let mean_turns = if active_samples.is_empty() {
            0.0
        } else {
            (total_turns as f64) / (active_samples.len() as f64)
        };

        let mut last_loss = 0.0;
        let mut last_kl = 0.0;
        let mut last_clip_frac = 0.0;
        let mut last_grad_norm = 0.0;

        if !active_samples.is_empty() {
            let group_ids: Vec<u64> = active_samples.iter().map(|s| s.group_id).collect();
            let outcome_advs = match self.config.advantage_kind {
                GrpoAdvantageKind::StandardGrpo => {
                    GrpoGroupNormalizer::standard().compute(&group_ids, &active_rewards)?
                }
                GrpoAdvantageKind::DrGrpo => {
                    GrpoGroupNormalizer::dr_grpo().compute(&group_ids, &active_rewards)?
                }
                GrpoAdvantageKind::Rloo => RlooEstimator.compute(&group_ids, &active_rewards)?,
            };

            let ref_lps = match &self.ref_policy {
                Some(rp) => {
                    let lps = rp.ref_log_probs(&active_samples)?;
                    if lps.len() != active_samples.len() {
                        return Err(FrameworkError::ShapeMismatch {
                            expected: format!("{} ref_log_prob vectors", active_samples.len()),
                            actual: format!("{}", lps.len()),
                        });
                    }
                    Some(lps)
                }
                None => None,
            };

            for _epoch in 0..self.config.ppo_epochs {
                let new_lps = self.policy.compute_log_probs(&active_samples)?;
                if new_lps.len() != active_samples.len() {
                    return Err(FrameworkError::ShapeMismatch {
                        expected: format!("{} policy log_prob vectors", active_samples.len()),
                        actual: format!("{}", new_lps.len()),
                    });
                }

                let mut epoch_loss = 0.0;
                let mut epoch_kl = 0.0;
                let mut epoch_clip = 0.0;
                let mut sample_grads = Vec::with_capacity(active_samples.len());

                for (i, sample) in active_samples.iter().enumerate() {
                    let new_lp = &new_lps[i];
                    let (old_lp, loss_mask): (&[f32], Option<&[u8]>) = match &sample.payload {
                        SamplePayload::Agentic(ag) => {
                            (&ag.old_log_probs, Some(ag.loss_mask.as_slice()))
                        }
                        SamplePayload::Tokens(t) => (&t.old_log_probs, None),
                        _ => unreachable!("validated above"),
                    };
                    let token_advs =
                        self.build_token_advantages(sample, outcome_advs[i], new_lp.len())?;
                    let ref_slice = ref_lps.as_ref().map(|v| v[i].as_slice());

                    let out = surrogate_policy_loss_masked(
                        self.config.surrogate,
                        new_lp,
                        old_lp,
                        &token_advs,
                        loss_mask,
                        self.config.clip_low,
                        self.config.clip_high,
                        0.0,
                        ref_slice,
                        self.config.kl_beta,
                        self.config.kl_estimator,
                    )?;
                    epoch_loss += out.total_loss;
                    epoch_kl += out.kl_loss;
                    epoch_clip += out.clip_fraction;
                    sample_grads.push(out.log_prob_grads);
                }

                let inv_n = 1.0 / (active_samples.len() as f64);
                last_loss = epoch_loss * inv_n;
                last_kl = epoch_kl * inv_n;
                last_clip_frac = epoch_clip * inv_n;

                let scale = inv_n as f32;
                for g in &mut sample_grads {
                    for v in g.iter_mut() {
                        *v *= scale;
                    }
                }

                last_grad_norm = ensure_finite_f64(
                    "AgenticGrpoTrainer::grad_norm",
                    self.policy.apply_step(
                        &active_samples,
                        &sample_grads,
                        self.config.train.learning_rate,
                        self.config.train.max_grad_norm,
                    )?,
                )?;
            }
        }

        self.step += 1;
        let mut gen = self.policy.weight_generation();

        if let (Some(every), Some(port)) = (self.config.train.weight_sync_every, &self.weight_sync)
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
        metrics.insert("agentic/active_token_fraction", active_token_fraction);
        metrics.insert("agentic/masked_tokens", masked_tokens as f64);
        metrics.insert("agentic/active_groups", active_groups as f64);
        metrics.insert(
            "agentic/dropped_zero_std_groups",
            dropped_zero_std_groups as f64,
        );
        metrics.insert("agentic/dropped_stale_samples", dropped_stale_samples as f64);
        metrics.insert("agentic/mean_turns", mean_turns);
        metrics.insert("agentic/max_policy_lag", max_policy_lag as f64);
        metrics.insert("agentic/unique_roles", unique_roles.len() as f64);
        metrics.insert("rl/loss", last_loss);
        metrics.insert("rl/kl", last_kl);
        metrics.insert("rl/clip_fraction", last_clip_frac);
        metrics.insert("rl/grad_norm", last_grad_norm);
        metrics.insert("rollout/reward_mean", reward_mean);
        ensure_finite_metrics("AgenticGrpoTrainer::train_step", &metrics)?;

        let action = self.callbacks.emit(TrainEvent::StepEnd {
            step: self.step,
            metrics: &metrics,
        })?;
        if action == CallbackAction::StopTraining {
            metrics.insert("train/stop_requested", 1.0);
        }

        if let (Some(every), Some(port)) =
            (self.config.train.checkpoint_every, &self.checkpoint_port)
        {
            if every > 0 && self.step % every == 0 {
                let tag = format!("agentic_grpo_step_{}", self.step);
                let snap = CheckpointSnapshot {
                    meta: CheckpointMeta {
                        step: self.step,
                        tag: tag.clone(),
                        weight_generation: gen,
                        metrics: metrics.clone(),
                    },
                    params: self.policy.snapshot_params()?,
                    extras: Default::default(),
                };
                let saved = port.save(&snap)?;
                let _ = self.callbacks.emit(TrainEvent::CheckpointSaved {
                    step: self.step,
                    tag: &saved,
                })?;
            }
        }

        Ok(StepSummary {
            step: self.step,
            loss: last_loss,
            grad_norm: last_grad_norm,
            weight_generation: gen,
            metrics,
        })
    }

    pub fn train_prompt_batches(
        &mut self,
        batches: &[Vec<RolloutPrompt>],
    ) -> FrameworkResult<TrainRunSummary> {
        let max_steps = self.config.train.max_steps.min(batches.len());
        let _ = self.callbacks.emit(TrainEvent::TrainStart { max_steps })?;
        let mut last = None;
        let mut stopped_early = false;

        for batch in batches.iter().take(max_steps) {
            let summary = self.train_step(batch)?;
            let stop = summary.metrics.get("train/stop_requested").unwrap_or(0.0) > 0.5;
            last = Some(summary);
            if stop {
                stopped_early = true;
                break;
            }
        }
        let _ = self.callbacks.emit(TrainEvent::TrainEnd {
            total_steps: self.step,
        })?;

        let last = last.ok_or(FrameworkError::EmptyBatch(
            "AgenticGrpoTrainer::train_prompt_batches",
        ))?;
        Ok(TrainRunSummary {
            total_steps: self.step,
            stopped_early,
            final_loss: last.loss,
            final_weight_generation: last.weight_generation,
            last_metrics: last.metrics,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;
    use crate::core::clip_grad_norm_l2;
    use crate::rl::space::AgenticTrajectory;
    use crate::rl::spi::{FnReward, RewardOutcome, WeightSyncReceipt};
    use crate::runtime::CachedRefPolicy;

    struct RecordingAgenticPolicy {
        weights: Vec<f32>,
        gen: u64,
        last_sample_grads: Vec<Vec<f32>>,
    }

    impl RecordingAgenticPolicy {
        fn new(vocab: usize, initial_gen: u64) -> Self {
            Self {
                weights: vec![-1.0; vocab],
                gen: initial_gen,
                last_sample_grads: Vec::new(),
            }
        }
    }

    impl PolicyBackend for RecordingAgenticPolicy {
        fn compute_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
            let mut out = Vec::with_capacity(samples.len());
            for s in samples {
                let ag = s.as_agentic().expect("agentic sample");
                let lps = ag
                    .response_ids
                    .iter()
                    .map(|&tid| self.weights[(tid as usize) % self.weights.len()])
                    .collect();
                out.push(lps);
            }
            Ok(out)
        }

        fn apply_step(
            &mut self,
            samples: &[RolloutSample],
            sample_grad_signals: &[Vec<f32>],
            learning_rate: f64,
            max_grad_norm: Option<f64>,
        ) -> FrameworkResult<f64> {
            self.last_sample_grads = sample_grad_signals.to_vec();
            let mut grads = vec![0.0f32; self.weights.len()];
            for (s, sig) in samples.iter().zip(sample_grad_signals.iter()) {
                let ag = s.as_agentic().expect("agentic sample");
                for (&tid, &g) in ag.response_ids.iter().zip(sig.iter()) {
                    grads[(tid as usize) % self.weights.len()] += g;
                }
            }
            let norm = if let Some(max_n) = max_grad_norm {
                clip_grad_norm_l2(&mut grads, max_n)
            } else {
                grads.iter().map(|&g| (g as f64) * (g as f64)).sum::<f64>().sqrt()
            };
            for (w, g) in self.weights.iter_mut().zip(grads.iter()) {
                *w -= (learning_rate as f32) * *g;
            }
            self.gen += 1;
            Ok(norm)
        }

        fn weight_generation(&self) -> u64 {
            self.gen
        }

        fn snapshot_params(&self) -> FrameworkResult<BTreeMap<String, Vec<f32>>> {
            let mut m = BTreeMap::new();
            m.insert("agentic.logits_bias".to_owned(), self.weights.clone());
            Ok(m)
        }
    }

    struct MockWeightSync {
        synced_gen: AtomicU64,
        sync_calls: AtomicU64,
    }

    impl MockWeightSync {
        fn new() -> Self {
            Self {
                synced_gen: AtomicU64::new(0),
                sync_calls: AtomicU64::new(0),
            }
        }
    }

    impl WeightSyncPort for MockWeightSync {
        fn sync_weights(
            &self,
            generation: u64,
            params: &BTreeMap<String, Vec<f32>>,
        ) -> FrameworkResult<WeightSyncReceipt> {
            let bumped = generation.saturating_add(10);
            self.synced_gen.store(bumped, Ordering::SeqCst);
            self.sync_calls.fetch_add(1, Ordering::SeqCst);
            Ok(WeightSyncReceipt {
                generation: bumped,
                synced_tensors: params.len(),
                backend_tag: "mock_agentic_sync".to_owned(),
            })
        }
    }

    struct MultiTurnRoleRollout {
        policy_gen: u64,
    }

    impl RolloutBackend for MultiTurnRoleRollout {
        fn generate(
            &self,
            prompts: &[RolloutPrompt],
            group_size: usize,
        ) -> FrameworkResult<Vec<RolloutSample>> {
            let mut out = Vec::new();
            let mut sid = 1u64;
            for p in prompts {
                for g in 0..group_size {
                    // Token IDs:
                    // Turn 0 (planner): [0, 1] active
                    // Tool output:      [6, 7] masked (0) -> weights[6], weights[7] MUST NEVER CHANGE!
                    // Turn 1 (worker):  [2, 3] (high reward) or [4, 5] (low reward) active
                    let (act_t1, turn_rew) = if g % 2 == 0 {
                        ([2u32, 3u32], vec![0.2, 0.8])
                    } else {
                        ([4u32, 5u32], vec![0.0, -0.5])
                    };
                    let response_ids = vec![0, 1, 6, 7, act_t1[0], act_t1[1]];
                    let traj = AgenticTrajectory {
                        prompt_ids: p.token_ids.clone(),
                        response_ids: response_ids.clone(),
                        old_log_probs: vec![-1.0; response_ids.len()],
                        ref_log_probs: Some(vec![-1.0; response_ids.len()]),
                        values: None,
                        loss_mask: vec![1, 1, 0, 0, 1, 1],
                        turn_boundaries: vec![0, 4, 6],
                        turn_rewards: turn_rew,
                        agent_roles: vec!["planner".to_owned(), "worker".to_owned()],
                        policy_generation: self.policy_gen,
                        finish_reason: "stop".to_owned(),
                    };
                    out.push(RolloutSample::agentic(sid, p.prompt_id, traj));
                    sid += 1;
                }
            }
            Ok(out)
        }
    }

    #[test]
    fn agentic_grpo_masks_tool_tokens_filters_zero_std_groups_and_syncs_weights() {
        // Prompt 100 has mixed rewards (active group); Prompt 200 has constant reward (dropped by DAPO!).
        let reward_fn = Arc::new(FnReward::new("role_verifier", |samples| {
            Ok(samples
                .iter()
                .map(|s| {
                    if s.group_id == 200 {
                        RewardOutcome::scalar(1.0)
                    } else {
                        let ag = s.as_agentic().unwrap();
                        let score = if ag.response_ids[4] == 2 { 1.0 } else { 0.0 };
                        RewardOutcome::scalar(score)
                    }
                })
                .collect())
        }));

        let weight_sync = Arc::new(MockWeightSync::new());
        let mut cfg = AgenticGrpoConfig::default();
        cfg.train.learning_rate = 0.25;
        cfg.group_size = 4;
        cfg.surrogate = SurrogateObjective::Cispo;
        cfg.drop_zero_std_groups = true;
        cfg.turn_gamma = 0.5;
        cfg.turn_reward_weight = 0.5;

        let mut trainer = AgenticGrpoTrainer::new(
            cfg,
            RecordingAgenticPolicy::new(8, 0),
            Arc::new(MultiTurnRoleRollout { policy_gen: 0 }),
            reward_fn,
        )
        .unwrap()
        .with_ref_policy(Arc::new(CachedRefPolicy))
        .with_weight_sync(Arc::clone(&weight_sync) as Arc<dyn WeightSyncPort>);

        let prompts = vec![
            RolloutPrompt::from_tokens(100, vec![10, 11]),
            RolloutPrompt::from_tokens(200, vec![12, 13]),
        ];
        let summary = trainer.train_step(&prompts).unwrap();

        // DAPO kept group 100 and dropped zero-std group 200.
        assert_eq!(summary.metrics.get("agentic/active_groups"), Some(1.0));
        assert_eq!(
            summary.metrics.get("agentic/dropped_zero_std_groups"),
            Some(1.0)
        );
        // 4 samples in active group, each has 4 active / 2 masked tokens -> 8 masked tokens, 2/3 active.
        assert_eq!(summary.metrics.get("agentic/masked_tokens"), Some(8.0));
        assert!(
            (summary.metrics.get("agentic/active_token_fraction").unwrap() - (4.0 / 6.0)).abs()
                < 1e-12
        );
        assert_eq!(summary.metrics.get("agentic/mean_turns"), Some(2.0));
        assert_eq!(summary.metrics.get("agentic/max_policy_lag"), Some(0.0));

        // Exact zero gradient on <tool_response> tokens (indices 2 and 3 in every sequence),
        // so tool-only vocab weights 6 and 7 are completely untouched!
        for sig in &trainer.policy().last_sample_grads {
            assert_eq!(sig[2], 0.0);
            assert_eq!(sig[3], 0.0);
        }
        assert_eq!(trainer.policy().weights[6], -1.0);
        assert_eq!(trainer.policy().weights[7], -1.0);

        // Positive-reward worker tokens (2, 3) increased over negative-reward worker tokens (4, 5).
        assert!(trainer.policy().weights[2] > trainer.policy().weights[4]);
        assert!(trainer.policy().weights[3] > trainer.policy().weights[5]);

        // WeightSyncPort called and bumped generation!
        assert_eq!(weight_sync.sync_calls.load(Ordering::SeqCst), 1);
        assert_eq!(summary.weight_generation, 11);
        assert_eq!(weight_sync.synced_gen.load(Ordering::SeqCst), 11);
    }

    #[test]
    fn agentic_grpo_policy_lag_guard_drops_stale_rollouts_cleanly() {
        // Policy starts at generation 10, rollout produces stale generation 3 -> lag = 7 > max_policy_lag(2).
        let reward_fn = Arc::new(FnReward::new("always_one", |samples| {
            Ok(samples.iter().map(|_| RewardOutcome::scalar(1.0)).collect())
        }));
        let mut cfg = AgenticGrpoConfig {
            max_policy_lag: Some(2),
            surrogate: SurrogateObjective::Gspo,
            ..Default::default()
        };
        cfg.train.weight_sync_every = None;

        let mut trainer = AgenticGrpoTrainer::new(
            cfg,
            RecordingAgenticPolicy::new(8, 10),
            Arc::new(MultiTurnRoleRollout { policy_gen: 3 }),
            reward_fn,
        )
        .unwrap();

        let prompts = vec![RolloutPrompt::from_tokens(1, vec![10])];
        let summary = trainer.train_step(&prompts).unwrap();

        assert_eq!(summary.metrics.get("agentic/max_policy_lag"), Some(7.0));
        assert_eq!(
            summary.metrics.get("agentic/dropped_stale_samples"),
            Some(4.0)
        );
        assert_eq!(summary.metrics.get("agentic/active_groups"), Some(0.0));
        assert_eq!(summary.grad_norm, 0.0);
        // Policy weight generation unchanged because stale batch was skipped.
        assert_eq!(trainer.policy().weight_generation(), 10);
    }

    #[test]
    fn agentic_grpo_per_turn_process_reward_discounting_assigns_exact_turn_credits() {
        let cfg = AgenticGrpoConfig {
            turn_gamma: 0.5,
            turn_reward_weight: 1.0,
            ..Default::default()
        };

        let trainer = AgenticGrpoTrainer::new(
            cfg,
            RecordingAgenticPolicy::new(8, 0),
            Arc::new(MultiTurnRoleRollout { policy_gen: 0 }),
            Arc::new(FnReward::new("noop", |s| {
                Ok(s.iter().map(|_| RewardOutcome::scalar(0.0)).collect())
            })),
        )
        .unwrap();

        // 3 turns: [0..2) active, [2..4) masked tool output, [4..6) active.
        // Turn spans from [0, 2, 4, 6]: turn 0=(0..2), turn 1=(2..4), turn 2=(4..6).
        let traj = AgenticTrajectory {
            prompt_ids: vec![1],
            response_ids: vec![0, 1, 6, 7, 2, 3],
            old_log_probs: vec![-1.0; 6],
            ref_log_probs: None,
            values: None,
            loss_mask: vec![1, 1, 0, 0, 1, 1],
            turn_boundaries: vec![2, 4, 6],
            turn_rewards: vec![0.4, 0.0, 1.0],
            agent_roles: vec![
                "planner".to_owned(),
                "tool".to_owned(),
                "verifier".to_owned(),
            ],
            policy_generation: 0,
            finish_reason: "stop".to_owned(),
        };
        let sample = RolloutSample::agentic(1, 1, traj);

        // Discounted turn returns with gamma=0.5:
        // G_2 = 1.0
        // G_1 = 0.0 + 0.5 * 1.0 = 0.5 (masked tokens stay 0.0)
        // G_0 = 0.4 + 0.5 * 0.5 = 0.65
        // With outcome_adv = 0.5:
        // turn 0 active tokens = 0.5 + 0.65 = 1.15
        // turn 1 masked tokens = 0.0
        // turn 2 active tokens = 0.5 + 1.0 = 1.5
        let advs = trainer.build_token_advantages(&sample, 0.5, 6).unwrap();
        assert!((advs[0] - 1.15).abs() < 1e-6);
        assert!((advs[1] - 1.15).abs() < 1e-6);
        assert_eq!(advs[2], 0.0);
        assert_eq!(advs[3], 0.0);
        assert!((advs[4] - 1.5).abs() < 1e-6);
        assert!((advs[5] - 1.5).abs() < 1e-6);
    }

    #[test]
    fn grpo_trainer_supports_agentic_mask_gspo_and_dapo_dynamic_filtering() {
        use crate::rl::trainers::llm::grpo::{GrpoConfig, GrpoTrainer};

        let reward_fn = Arc::new(FnReward::new("mixed_and_flat", |samples| {
            Ok(samples
                .iter()
                .map(|s| {
                    if s.group_id == 999 {
                        RewardOutcome::scalar(0.5)
                    } else {
                        let ag = s.as_agentic().unwrap();
                        RewardOutcome::scalar(if ag.response_ids[4] == 2 { 1.0 } else { 0.0 })
                    }
                })
                .collect())
        }));

        let mut cfg = GrpoConfig::default();
        cfg.train.learning_rate = 0.2;
        cfg.group_size = 4;
        cfg.surrogate = SurrogateObjective::Gspo;
        cfg.drop_zero_std_groups = true;

        let mut trainer = GrpoTrainer::new(
            cfg,
            RecordingAgenticPolicy::new(8, 0),
            Arc::new(MultiTurnRoleRollout { policy_gen: 0 }),
            reward_fn,
        )
        .unwrap()
        .with_ref_policy(Arc::new(CachedRefPolicy));

        let prompts = vec![
            RolloutPrompt::from_tokens(1, vec![10]),
            RolloutPrompt::from_tokens(999, vec![20]),
        ];
        let summary = trainer.train_step(&prompts).unwrap();
        assert_eq!(summary.metrics.get("grpo/active_groups"), Some(1.0));
        assert_eq!(
            summary.metrics.get("grpo/dropped_zero_std_groups"),
            Some(1.0)
        );
        // Tool tokens (vocab 6, 7) masked out -> zero gradient -> weights untouched!
        assert_eq!(trainer.policy().weights[6], -1.0);
        assert_eq!(trainer.policy().weights[7], -1.0);
        // Winning tokens (2, 3) moved higher than losing tokens (4, 5).
        assert!(trainer.policy().weights[2] > trainer.policy().weights[4]);
    }
}
