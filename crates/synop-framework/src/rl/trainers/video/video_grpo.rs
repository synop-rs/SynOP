//! Video-Native GRPO / DanceGRPO Trainer (`VideoGrpoTrainer`).
//!
//! Operates directly on `VideoTrajectory` payloads supporting Diffusion Forcing
//! (`per_frame_timesteps`), causal chunk boundaries, multi-axis rewards (aesthetics,
//! motion dynamics, VQA), and explicit temporal-consistency / anti-flicker penalties.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap, TrainConfig};
use crate::core::trainer::StepSummary;
use crate::rl::advantage::{GrpoGroupNormalizer, RlooEstimator};
use crate::rl::losses::{ddpo_flow_grpo_loss, KlEstimator};
use crate::core::numeric::{ensure_finite_f64, ensure_finite_metrics, ensure_finite_scalar};
use crate::distill::losses::video_temporal_consistency_loss;
use crate::rl::space::RolloutPrompt;
use crate::rl::spi::{PolicyBackend, ReferencePolicy, RewardFn, RolloutBackend, WeightSyncPort};
use crate::rl::trainers::llm::GrpoAdvantageKind;

#[derive(Debug, Clone, PartialEq)]
pub struct VideoGrpoConfig {
    pub train: TrainConfig,
    pub group_size: usize,
    pub ppo_epochs: usize,
    pub clip_low: f64,
    pub clip_high: f64,
    pub kl_beta: f64,
    pub kl_estimator: KlEstimator,
    pub advantage_kind: GrpoAdvantageKind,
    /// Penalty weight subtracted from raw reward for 1st-order frame latent jumps.
    pub temporal_smoothness_penalty: f64,
    /// Penalty weight subtracted from raw reward for 2nd-order frame flicker.
    pub flicker_penalty: f64,
    /// Weight multiplier applied to early causal chunks where global scene layout & motion form.
    pub early_chunk_weight: f32,
}

impl Default for VideoGrpoConfig {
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
            temporal_smoothness_penalty: 0.1,
            flicker_penalty: 0.2,
            early_chunk_weight: 1.25,
        }
    }
}

pub struct VideoGrpoTrainer<P: PolicyBackend> {
    config: VideoGrpoConfig,
    policy: P,
    rollout: Arc<dyn RolloutBackend>,
    reward_fn: Arc<dyn RewardFn>,
    ref_policy: Option<Arc<dyn ReferencePolicy>>,
    weight_sync: Option<Arc<dyn WeightSyncPort>>,
    callbacks: CallbackChain,
    step: usize,
}

impl<P: PolicyBackend> VideoGrpoTrainer<P> {
    pub fn new(
        config: VideoGrpoConfig,
        policy: P,
        rollout: Arc<dyn RolloutBackend>,
        reward_fn: Arc<dyn RewardFn>,
    ) -> FrameworkResult<Self> {
        config.train.validate()?;
        if config.group_size == 0 || config.ppo_epochs == 0 {
            return Err(FrameworkError::InvalidConfig(
                "VideoGrpoConfig group_size and ppo_epochs must be >= 1".to_owned(),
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
            return Err(FrameworkError::EmptyBatch("VideoGrpoTrainer::train_step"));
        }

        let samples = self.rollout.generate(prompts, self.config.group_size)?;
        if samples.is_empty() {
            return Err(FrameworkError::EmptyBatch("VideoGrpoTrainer rollout empty"));
        }

        let outcomes = self.reward_fn.score(&samples)?;
        if outcomes.len() != samples.len() {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{} reward outcomes", samples.len()),
                actual: format!("{}", outcomes.len()),
            });
        }

        let mut group_ids = Vec::with_capacity(samples.len());
        let mut shaped_rewards = Vec::with_capacity(samples.len());
        let mut raw_reward_sum = 0.0;
        let mut temporal_pen_sum = 0.0;
        let mut mean_frames = 0.0;
        let mut mean_chunks = 0.0;

        for (s, out) in samples.iter().zip(outcomes.iter()) {
            let vid = s.as_video().ok_or_else(|| {
                FrameworkError::InvalidConfig(
                    "VideoGrpoTrainer requires SamplePayload::Video samples".to_owned(),
                )
            })?;
            let temp_pen = video_temporal_consistency_loss(
                &vid.frame_latents,
                self.config.temporal_smoothness_penalty,
                self.config.flicker_penalty,
            )?;
            let raw_score = ensure_finite_scalar("VideoGrpoTrainer::reward", out.score)?;
            let r_shaped = (raw_score as f64) - temp_pen;
            group_ids.push(s.group_id);
            shaped_rewards.push(r_shaped as f32);
            raw_reward_sum += out.score as f64;
            temporal_pen_sum += temp_pen;
            mean_frames += vid.num_frames() as f64;
            mean_chunks += vid.num_chunks() as f64;
        }

        let inv_n = 1.0 / (samples.len() as f64);
        let advantages = match self.config.advantage_kind {
            GrpoAdvantageKind::StandardGrpo => {
                GrpoGroupNormalizer::standard().compute(&group_ids, &shaped_rewards)?
            }
            GrpoAdvantageKind::DrGrpo => {
                GrpoGroupNormalizer::dr_grpo().compute(&group_ids, &shaped_rewards)?
            }
            GrpoAdvantageKind::Rloo => RlooEstimator.compute(&group_ids, &shaped_rewards)?,
        };

        let ref_lps = match &self.ref_policy {
            Some(rp) => Some(rp.ref_log_probs(&samples)?),
            None => None,
        };

        let mut last_loss = 0.0;
        let mut last_kl = 0.0;
        let mut last_clip = 0.0;
        let mut last_grad_norm = 0.0;

        for _ in 0..self.config.ppo_epochs {
            let new_lps = self.policy.compute_log_probs(&samples)?;
            let mut loss_acc = 0.0;
            let mut kl_acc = 0.0;
            let mut clip_acc = 0.0;
            let mut grads = Vec::with_capacity(samples.len());

            for (i, s) in samples.iter().enumerate() {
                let vid = s.as_video().ok_or_else(|| {
                    FrameworkError::InvalidConfig(
                        "VideoGrpoTrainer requires SamplePayload::Video samples".to_owned(),
                    )
                })?;
                let n_steps = vid.chunk_log_probs.len().max(1);
                let half = n_steps / 2;
                let chunk_weights: Vec<f32> = (0..n_steps)
                    .map(|idx| {
                        if idx <= half {
                            self.config.early_chunk_weight.max(0.0)
                        } else {
                            1.0
                        }
                    })
                    .collect();

                let ref_slice = ref_lps
                    .as_ref()
                    .map(|r| r[i].as_slice())
                    .or(vid.chunk_ref_log_probs.as_deref());

                let out = ddpo_flow_grpo_loss(
                    &new_lps[i],
                    &vid.chunk_log_probs,
                    ref_slice,
                    Some(&chunk_weights),
                    advantages[i],
                    self.config.clip_low,
                    self.config.clip_high,
                    self.config.kl_beta,
                    self.config.kl_estimator,
                )?;
                loss_acc += out.total_loss;
                kl_acc += out.kl_loss;
                clip_acc += out.clip_fraction;
                grads.push(out.log_prob_grads);
            }

            last_loss = loss_acc * inv_n;
            last_kl = kl_acc * inv_n;
            last_clip = clip_acc * inv_n;
            for g in &mut grads {
                for v in g.iter_mut() {
                    *v *= inv_n as f32;
                }
            }
            last_grad_norm = ensure_finite_f64(
                "VideoGrpoTrainer::grad_norm",
                self.policy.apply_step(
                    &samples,
                    &grads,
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
        metrics.insert("video_grpo/loss", last_loss);
        metrics.insert("video_grpo/kl", last_kl);
        metrics.insert("video_grpo/clip_fraction", last_clip);
        metrics.insert("video_grpo/raw_reward_mean", raw_reward_sum * inv_n);
        metrics.insert("video_grpo/temporal_penalty_mean", temporal_pen_sum * inv_n);
        metrics.insert("video_grpo/mean_frames", mean_frames * inv_n);
        metrics.insert("video_grpo/mean_chunks", mean_chunks * inv_n);
        metrics.insert("train/grad_norm", last_grad_norm);
        ensure_finite_metrics("VideoGrpoTrainer::train_step", &metrics)?;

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
