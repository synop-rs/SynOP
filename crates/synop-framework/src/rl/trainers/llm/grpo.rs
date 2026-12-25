//! TRL-style Group Relative Policy Optimization Trainer (`GrpoTrainer`),
//! supporting standard GRPO, Dr.GRPO, and RLOO with pluggable `RolloutBackend`,
//! multi-reward `RewardFn`/`CompositeReward`, `ReferencePolicy`, and `WeightSyncPort`.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackAction, CallbackChain, TrainEvent};
use crate::core::checkpoint::{CheckpointMeta, CheckpointPort, CheckpointSnapshot};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap, TrainConfig};
use crate::core::trainer::{StepSummary, TrainRunSummary};
use crate::rl::advantage::{GrpoGroupNormalizer, RlooEstimator};
use crate::core::numeric::{ensure_finite_f64, ensure_finite_metrics};
use crate::rl::losses::{grpo_loss, KlEstimator};
use crate::rl::space::{RolloutPrompt, SamplePayload};
use crate::rl::spi::{PolicyBackend, ReferencePolicy, RewardFn, RolloutBackend, WeightSyncPort};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GrpoAdvantageKind {
    #[default]
    StandardGrpo,
    DrGrpo,
    Rloo,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GrpoConfig {
    pub train: TrainConfig,
    pub group_size: usize,
    pub ppo_epochs: usize,
    pub clip_low: f64,
    pub clip_high: f64,
    pub kl_beta: f64,
    pub kl_estimator: KlEstimator,
    pub advantage_kind: GrpoAdvantageKind,
}

impl Default for GrpoConfig {
    fn default() -> Self {
        Self {
            train: TrainConfig::default(),
            group_size: 4,
            ppo_epochs: 1,
            clip_low: 0.2,
            clip_high: 0.2,
            kl_beta: 0.04,
            kl_estimator: KlEstimator::K3,
            advantage_kind: GrpoAdvantageKind::StandardGrpo,
        }
    }
}

impl GrpoConfig {
    pub fn validate(&self) -> FrameworkResult<()> {
        self.train.validate()?;
        if self.group_size == 0 {
            return Err(FrameworkError::InvalidConfig(
                "GrpoConfig::group_size must be >= 1".to_owned(),
            ));
        }
        if self.ppo_epochs == 0 {
            return Err(FrameworkError::InvalidConfig(
                "GrpoConfig::ppo_epochs must be >= 1".to_owned(),
            ));
        }
        Ok(())
    }
}

pub struct GrpoTrainer<P: PolicyBackend> {
    config: GrpoConfig,
    policy: P,
    rollout: Arc<dyn RolloutBackend>,
    reward_fn: Arc<dyn RewardFn>,
    ref_policy: Option<Arc<dyn ReferencePolicy>>,
    weight_sync: Option<Arc<dyn WeightSyncPort>>,
    callbacks: CallbackChain,
    checkpoint_port: Option<Arc<dyn CheckpointPort>>,
    step: usize,
}

impl<P: PolicyBackend> GrpoTrainer<P> {
    pub fn new(
        config: GrpoConfig,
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

    /// Runs one complete GRPO iteration: rollout -> reward -> group advantage ->
    /// `ppo_epochs` clipped surrogate updates -> optional weight hot-swap & checkpoint.
    pub fn train_step(&mut self, prompts: &[RolloutPrompt]) -> FrameworkResult<StepSummary> {
        if prompts.is_empty() {
            return Err(FrameworkError::EmptyBatch("GrpoTrainer::train_step"));
        }

        let samples = self.rollout.generate(prompts, self.config.group_size)?;
        if samples.is_empty() {
            return Err(FrameworkError::EmptyBatch("GrpoTrainer rollout returned 0 samples"));
        }

        let outcomes = self.reward_fn.score(&samples)?;
        if outcomes.len() != samples.len() {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{} reward outcomes", samples.len()),
                actual: format!("{}", outcomes.len()),
            });
        }

        let group_ids: Vec<u64> = samples.iter().map(|s| s.group_id).collect();
        let rewards: Vec<f32> = outcomes.iter().map(|o| o.score).collect();
        let reward_mean = rewards.iter().map(|&r| r as f64).sum::<f64>() / (rewards.len() as f64);

        let advantages = match self.config.advantage_kind {
            GrpoAdvantageKind::StandardGrpo => {
                GrpoGroupNormalizer::standard().compute(&group_ids, &rewards)?
            }
            GrpoAdvantageKind::DrGrpo => {
                GrpoGroupNormalizer::dr_grpo().compute(&group_ids, &rewards)?
            }
            GrpoAdvantageKind::Rloo => RlooEstimator.compute(&group_ids, &rewards)?,
        };

        let ref_lps = match &self.ref_policy {
            Some(rp) => Some(rp.ref_log_probs(&samples)?),
            None => None,
        };

        let mut rollout_metrics = MetricMap::new();
        rollout_metrics.insert("rollout/reward_mean", reward_mean);
        rollout_metrics.insert("rollout/sample_count", samples.len() as f64);
        let _ = self.callbacks.emit(TrainEvent::RolloutEnd {
            step: self.step + 1,
            sample_count: samples.len(),
            metrics: &rollout_metrics,
        })?;

        let mut last_loss = 0.0;
        let mut last_kl = 0.0;
        let mut last_clip_frac = 0.0;
        let mut last_grad_norm = 0.0;

        for _epoch in 0..self.config.ppo_epochs {
            let new_lps = self.policy.compute_log_probs(&samples)?;
            let mut epoch_loss = 0.0;
            let mut epoch_kl = 0.0;
            let mut epoch_clip = 0.0;
            let mut sample_grads = Vec::with_capacity(samples.len());

            for (i, sample) in samples.iter().enumerate() {
                let old_lp_owned: Vec<f32>;
                let old_lp: &[f32] = match &sample.payload {
                    SamplePayload::Tokens(t) => &t.old_log_probs,
                    SamplePayload::Denoising(d) => &d.step_log_probs,
                    SamplePayload::Video(v) => &v.chunk_log_probs,
                    SamplePayload::AudioLm(a) => {
                        old_lp_owned = a.flatten_old_log_probs();
                        &old_lp_owned
                    }
                    SamplePayload::Control(_) | SamplePayload::WorldImagination(_) => {
                        return Err(FrameworkError::InvalidConfig(
                            "GrpoTrainer expects Token, Denoising, Video, or AudioLm samples"
                                .to_owned(),
                        ))
                    }
                };
                let new_lp = &new_lps[i];
                let seq_len = new_lp.len();
                let adv_vec = vec![advantages[i]; seq_len];
                let ref_slice = ref_lps.as_ref().map(|v| v[i].as_slice());

                let out = grpo_loss(
                    new_lp,
                    old_lp,
                    ref_slice,
                    &adv_vec,
                    self.config.clip_low,
                    self.config.clip_high,
                    self.config.kl_beta,
                    self.config.kl_estimator,
                )?;
                epoch_loss += out.total_loss;
                epoch_kl += out.kl_loss;
                epoch_clip += out.clip_fraction;
                sample_grads.push(out.log_prob_grads);
            }

            let inv_n = 1.0 / (samples.len() as f64);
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
                "GrpoTrainer::grad_norm",
                self.policy.apply_step(
                    &samples,
                    &sample_grads,
                    self.config.train.learning_rate,
                    self.config.train.max_grad_norm,
                )?,
            )?;
        }

        self.step += 1;
        let mut gen = self.policy.weight_generation();

        if let (Some(every), Some(port)) = (self.config.train.weight_sync_every, &self.weight_sync) {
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
        metrics.insert("grpo/loss", last_loss);
        metrics.insert("grpo/kl", last_kl);
        metrics.insert("grpo/clip_fraction", last_clip_frac);
        metrics.insert("grpo/reward_mean", reward_mean);
        metrics.insert("train/grad_norm", last_grad_norm);
        ensure_finite_metrics("GrpoTrainer::train_step", &metrics)?;

        let action = self.callbacks.emit(TrainEvent::StepEnd {
            step: self.step,
            metrics: &metrics,
        })?;
        if action == CallbackAction::StopTraining {
            metrics.insert("train/stop_requested", 1.0);
        }

        if let (Some(every), Some(port)) = (self.config.train.checkpoint_every, &self.checkpoint_port)
        {
            if every > 0 && self.step % every == 0 {
                let tag = format!("grpo_step_{}", self.step);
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

        let last = last.ok_or(FrameworkError::EmptyBatch("GrpoTrainer::train_prompt_batches"))?;
        Ok(TrainRunSummary {
            total_steps: self.step,
            stopped_early,
            final_loss: last.loss,
            final_weight_generation: last.weight_generation,
            last_metrics: last.metrics,
        })
    }
}
