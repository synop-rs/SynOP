//! ReFL / DRaFT Direct Differentiable Reward Fine-Tuning Trainer (`ReflTrainer`)
//! for Image & Video Diffusion / Flow models.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap, TrainConfig};
use crate::core::trainer::StepSummary;
use crate::core::numeric::{ensure_finite_f32, ensure_finite_metrics};
use crate::distill::losses::refl_direct_reward_loss;
use crate::rl::space::{DenoisingTrajectory, RolloutSample};
use crate::rl::spi::PolicyBackend;

/// Open SPI for differentiable reward models (e.g., ImageReward, HPSv2, PickScore,
/// VideoAlign) returning both scalar reward and gradient `d(reward) / d(prediction)`.
pub trait DifferentiableReward: Send + Sync {
    fn score_and_grad(&self, traj: &DenoisingTrajectory, pred: &[f32])
        -> FrameworkResult<(f32, Vec<f32>)>;
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReflConfig {
    pub train: TrainConfig,
    /// Weight multiplying `-reward` in the direct optimization objective.
    pub reward_scale: f64,
    /// Anchor MSE weight preventing drift from pretrained velocity/noise predictions.
    pub anchor_weight: f64,
    /// Maximum number of late denoising steps backpropagated through (DRaFT-K).
    pub trunc_backprop_steps: usize,
}

impl Default for ReflConfig {
    fn default() -> Self {
        Self {
            train: TrainConfig::default(),
            reward_scale: 1.0,
            anchor_weight: 0.1,
            trunc_backprop_steps: 1,
        }
    }
}

pub struct ReflTrainer<P: PolicyBackend> {
    config: ReflConfig,
    policy: P,
    diff_reward: Arc<dyn DifferentiableReward>,
    callbacks: CallbackChain,
    step: usize,
}

impl<P: PolicyBackend> ReflTrainer<P> {
    pub fn new(
        config: ReflConfig,
        policy: P,
        diff_reward: Arc<dyn DifferentiableReward>,
    ) -> FrameworkResult<Self> {
        config.train.validate()?;
        Ok(Self {
            config,
            policy,
            diff_reward,
            callbacks: CallbackChain::new(),
            step: 0,
        })
    }

    pub fn with_callback(mut self, cb: Arc<dyn Callback>) -> Self {
        self.callbacks.push(cb);
        self
    }

    pub fn policy(&self) -> &P {
        &self.policy
    }

    pub fn train_step(&mut self, trajectories: &[DenoisingTrajectory]) -> FrameworkResult<StepSummary> {
        if trajectories.is_empty() {
            return Err(FrameworkError::EmptyBatch("ReflTrainer::train_step"));
        }
        let samples: Vec<RolloutSample> = trajectories
            .iter()
            .enumerate()
            .map(|(i, t)| RolloutSample::denoising(i as u64, i as u64, t.clone()))
            .collect();

        let preds = self.policy.compute_log_probs(&samples)?;
        let inv_n = 1.0 / (trajectories.len() as f64);

        let mut loss_acc = 0.0;
        let mut reward_acc = 0.0;
        let mut grads = Vec::with_capacity(trajectories.len());

        for (i, traj) in trajectories.iter().enumerate() {
            let pred = if preds[i].is_empty() {
                traj.pred_velocity_or_eps.as_slice()
            } else {
                preds[i].as_slice()
            };
            let (rew, d_rew_d_pred) = self.diff_reward.score_and_grad(traj, pred)?;
            ensure_finite_f32("ReflTrainer::d_rew_d_pred", &d_rew_d_pred)?;
            let (loss_i, mut anchor_g) = refl_direct_reward_loss(
                rew,
                self.config.reward_scale,
                pred,
                traj.ref_velocity_or_eps.as_deref(),
                self.config.anchor_weight,
            )?;

            if d_rew_d_pred.len() != anchor_g.len() {
                return Err(FrameworkError::ShapeMismatch {
                    expected: format!("{} reward grad elements", anchor_g.len()),
                    actual: format!("{}", d_rew_d_pred.len()),
                });
            }
            for (g, &dr) in anchor_g.iter_mut().zip(d_rew_d_pred.iter()) {
                *g = ((*g as f64 - self.config.reward_scale * (dr as f64)) * inv_n) as f32;
            }
            ensure_finite_f32("ReflTrainer::combined_grad", &anchor_g)?;
            loss_acc += loss_i;
            reward_acc += rew as f64;
            grads.push(anchor_g);
        }

        let mean_loss = loss_acc * inv_n;
        let mean_reward = reward_acc * inv_n;
        let grad_norm = self.policy.apply_step(
            &samples,
            &grads,
            self.config.train.learning_rate,
            self.config.train.max_grad_norm,
        )?;
        self.step += 1;

        let mut metrics = MetricMap::new();
        metrics.insert("refl/loss", mean_loss);
        metrics.insert("refl/reward_mean", mean_reward);
        metrics.insert("refl/trunc_steps", self.config.trunc_backprop_steps as f64);
        metrics.insert("train/grad_norm", grad_norm);
        ensure_finite_metrics("ReflTrainer::train_step", &metrics)?;

        let _ = self.callbacks.emit(TrainEvent::StepEnd {
            step: self.step,
            metrics: &metrics,
        })?;

        Ok(StepSummary {
            step: self.step,
            loss: mean_loss,
            grad_norm,
            weight_generation: self.policy.weight_generation(),
            metrics,
        })
    }
}
