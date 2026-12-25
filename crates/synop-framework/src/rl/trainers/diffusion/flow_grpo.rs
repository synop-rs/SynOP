//! Image & Video Diffusion / Flow-Matching RL Trainer (`FlowGrpoTrainer`):
//! unified DDPO, Flow-GRPO, and DanceGRPO over 5D `[B, T, C, H, W]` latent trajectories
//! (`T == 1` image, `T > 1` video) with optional temporal-consistency step weighting.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap, TrainConfig};
use crate::core::trainer::StepSummary;
use crate::rl::advantage::{GrpoGroupNormalizer, RlooEstimator};
use crate::rl::losses::{ddpo_flow_grpo_loss, KlEstimator};
use crate::core::numeric::{ensure_finite_f64, ensure_finite_metrics};
use crate::rl::space::RolloutPrompt;
use crate::rl::spi::{PolicyBackend, ReferencePolicy, RewardFn, RolloutBackend, WeightSyncPort};
use crate::rl::trainers::llm::GrpoAdvantageKind;

#[derive(Debug, Clone, PartialEq)]
pub struct FlowGrpoConfig {
    pub train: TrainConfig,
    pub group_size: usize,
    pub ppo_epochs: usize,
    pub clip_low: f64,
    pub clip_high: f64,
    pub kl_beta: f64,
    pub kl_estimator: KlEstimator,
    pub advantage_kind: GrpoAdvantageKind,
    /// Optional multiplicative boost applied to video trajectories (`T > 1`) during early-to-mid
    /// denoising steps where global motion & temporal coherence form.
    pub video_early_step_boost: f32,
}

impl Default for FlowGrpoConfig {
    fn default() -> Self {
        Self {
            train: TrainConfig::default(),
            group_size: 4,
            ppo_epochs: 1,
            clip_low: 0.1,
            clip_high: 0.1,
            kl_beta: 0.02,
            kl_estimator: KlEstimator::K3,
            advantage_kind: GrpoAdvantageKind::StandardGrpo,
            video_early_step_boost: 1.0,
        }
    }
}

pub struct FlowGrpoTrainer<P: PolicyBackend> {
    config: FlowGrpoConfig,
    policy: P,
    rollout: Arc<dyn RolloutBackend>,
    reward_fn: Arc<dyn RewardFn>,
    ref_policy: Option<Arc<dyn ReferencePolicy>>,
    weight_sync: Option<Arc<dyn WeightSyncPort>>,
    callbacks: CallbackChain,
    step: usize,
}

impl<P: PolicyBackend> FlowGrpoTrainer<P> {
    pub fn new(
        config: FlowGrpoConfig,
        policy: P,
        rollout: Arc<dyn RolloutBackend>,
        reward_fn: Arc<dyn RewardFn>,
    ) -> FrameworkResult<Self> {
        config.train.validate()?;
        if config.group_size == 0 || config.ppo_epochs == 0 {
            return Err(FrameworkError::InvalidConfig(
                "FlowGrpoConfig group_size and ppo_epochs must be >= 1".to_owned(),
            ));
        }
        Ok(Self {
            config,
            policy,
            rollout,
            reward_fn,
            ref_policy: None,
            weight_sync: None,
            callbacks: CallbackChain::new(),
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

    pub fn policy(&self) -> &P {
        &self.policy
    }

    pub fn train_step(&mut self, prompts: &[RolloutPrompt]) -> FrameworkResult<StepSummary> {
        if prompts.is_empty() {
            return Err(FrameworkError::EmptyBatch("FlowGrpoTrainer::train_step"));
        }

        let samples = self.rollout.generate(prompts, self.config.group_size)?;
        if samples.is_empty() {
            return Err(FrameworkError::EmptyBatch("FlowGrpoTrainer rollout empty"));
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

        let mut video_count = 0usize;
        let mut mean_frames = 0.0;
        for s in &samples {
            let traj = s.as_denoising().ok_or_else(|| {
                FrameworkError::InvalidConfig(
                    "FlowGrpoTrainer requires DenoisingTrajectory samples".to_owned(),
                )
            })?;
            if traj.is_video() {
                video_count += 1;
            }
            mean_frames += traj.num_frames() as f64;
        }
        mean_frames /= samples.len() as f64;

        let mut last_loss = 0.0;
        let mut last_kl = 0.0;
        let mut last_clip = 0.0;
        let mut last_grad_norm = 0.0;

        for _ in 0..self.config.ppo_epochs {
            let new_lps = self.policy.compute_log_probs(&samples)?;
            let mut loss_acc = 0.0;
            let mut kl_acc = 0.0;
            let mut clip_acc = 0.0;
            let mut sample_grads = Vec::with_capacity(samples.len());

            for (i, s) in samples.iter().enumerate() {
                let traj = s.as_denoising().ok_or_else(|| {
                    FrameworkError::InvalidConfig(
                        "FlowGrpoTrainer requires DenoisingTrajectory samples".to_owned(),
                    )
                })?;
                let ref_slice = ref_lps
                    .as_ref()
                    .map(|r| r[i].as_slice())
                    .or(traj.step_ref_log_probs.as_deref());

                // Build effective per-step weights (incorporating video early-step boost if T > 1).
                let computed_weights: Option<Vec<f32>> = if let Some(w) = &traj.step_weights {
                    Some(w.clone())
                } else if traj.is_video() && (self.config.video_early_step_boost - 1.0).abs() > 1e-6
                {
                    let n_steps = traj.step_log_probs.len().max(1);
                    let half = n_steps / 2;
                    Some(
                        (0..n_steps)
                            .map(|t| {
                                if t <= half {
                                    self.config.video_early_step_boost.max(0.0)
                                } else {
                                    1.0
                                }
                            })
                            .collect(),
                    )
                } else {
                    None
                };

                let out = ddpo_flow_grpo_loss(
                    &new_lps[i],
                    &traj.step_log_probs,
                    ref_slice,
                    computed_weights.as_deref(),
                    advantages[i],
                    self.config.clip_low,
                    self.config.clip_high,
                    self.config.kl_beta,
                    self.config.kl_estimator,
                )?;
                loss_acc += out.total_loss;
                kl_acc += out.kl_loss;
                clip_acc += out.clip_fraction;
                sample_grads.push(out.log_prob_grads);
            }

            let inv_n = 1.0 / (samples.len() as f64);
            last_loss = loss_acc * inv_n;
            last_kl = kl_acc * inv_n;
            last_clip = clip_acc * inv_n;
            for g in &mut sample_grads {
                for v in g.iter_mut() {
                    *v *= inv_n as f32;
                }
            }
            last_grad_norm = ensure_finite_f64(
                "FlowGrpoTrainer::grad_norm",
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
        metrics.insert("flow_grpo/loss", last_loss);
        metrics.insert("flow_grpo/kl", last_kl);
        metrics.insert("flow_grpo/clip_fraction", last_clip);
        metrics.insert("flow_grpo/reward_mean", reward_mean);
        metrics.insert("flow_grpo/video_ratio", (video_count as f64) / (samples.len() as f64));
        metrics.insert("flow_grpo/mean_frames", mean_frames);
        metrics.insert("train/grad_norm", last_grad_norm);
        ensure_finite_metrics("FlowGrpoTrainer::train_step", &metrics)?;

        let _ = self.callbacks.emit(TrainEvent::StepEnd {
            step: self.step,
            metrics: &metrics,
        })?;

        Ok(StepSummary {
            step: self.step,
            loss: last_loss,
            grad_norm: last_grad_norm,
            weight_generation: gen,
            metrics,
        })
    }
}
