//! Diffusion-DPO / Flow-DPO Trainer (`DiffusionDpoTrainer`) for Image (`T = 1`)
//! and Video (`T > 1`) generative preference pairs.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap, TrainConfig};
use crate::core::trainer::StepSummary;
use crate::alignment::losses::diffusion_dpo_loss;
use crate::core::numeric::ensure_finite_metrics;
use crate::rl::space::{DenoisingTrajectory, PreferencePair, RolloutSample};
use crate::rl::spi::PolicyBackend;

#[derive(Debug, Clone, PartialEq)]
pub struct DiffusionDpoConfig {
    pub train: TrainConfig,
    /// DPO inverse temperature (typically `500.0..5000.0` for diffusion MSE, `1.0..10.0` for normalized flow velocity).
    pub beta: f64,
}

impl Default for DiffusionDpoConfig {
    fn default() -> Self {
        Self {
            train: TrainConfig::default(),
            beta: 100.0,
        }
    }
}

/// Trains a diffusion/flow model (via `PolicyBackend`, where `compute_log_probs` returns
/// current predicted velocity/noise flattened tensors for each `DenoisingTrajectory`)
/// on `(chosen, rejected)` image or video preference pairs.
pub struct DiffusionDpoTrainer<P: PolicyBackend> {
    config: DiffusionDpoConfig,
    policy: P,
    callbacks: CallbackChain,
    step: usize,
}

impl<P: PolicyBackend> DiffusionDpoTrainer<P> {
    pub fn new(config: DiffusionDpoConfig, policy: P) -> FrameworkResult<Self> {
        config.train.validate()?;
        if !config.beta.is_finite() || config.beta <= 0.0 {
            return Err(FrameworkError::InvalidConfig(
                "DiffusionDpoConfig::beta must be finite and > 0".to_owned(),
            ));
        }
        Ok(Self {
            config,
            policy,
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

    pub fn train_step(
        &mut self,
        pairs: &[PreferencePair<DenoisingTrajectory>],
    ) -> FrameworkResult<StepSummary> {
        if pairs.is_empty() {
            return Err(FrameworkError::EmptyBatch("DiffusionDpoTrainer::train_step"));
        }

        let mut samples = Vec::with_capacity(pairs.len() * 2);
        for (i, p) in pairs.iter().enumerate() {
            samples.push(RolloutSample::denoising(
                (i * 2) as u64,
                p.prompt_id,
                p.chosen.clone(),
            ));
            samples.push(RolloutSample::denoising(
                (i * 2 + 1) as u64,
                p.prompt_id,
                p.rejected.clone(),
            ));
        }

        let preds = self.policy.compute_log_probs(&samples)?;
        let mut loss_acc = 0.0;
        let mut margin_acc = 0.0;
        let mut correct = 0usize;
        let mut grads = Vec::with_capacity(samples.len());

        for (i, pair) in pairs.iter().enumerate() {
            let model_w = if preds[i * 2].is_empty() {
                pair.chosen.pred_velocity_or_eps.as_slice()
            } else {
                preds[i * 2].as_slice()
            };
            let model_l = if preds[i * 2 + 1].is_empty() {
                pair.rejected.pred_velocity_or_eps.as_slice()
            } else {
                preds[i * 2 + 1].as_slice()
            };
            let ref_w = pair
                .chosen
                .ref_velocity_or_eps
                .as_deref()
                .unwrap_or(pair.chosen.pred_velocity_or_eps.as_slice());
            let ref_l = pair
                .rejected
                .ref_velocity_or_eps
                .as_deref()
                .unwrap_or(pair.rejected.pred_velocity_or_eps.as_slice());

            let (l, m, gw, gl) = diffusion_dpo_loss(
                model_w,
                &pair.chosen.target_velocity_or_eps,
                ref_w,
                model_l,
                &pair.rejected.target_velocity_or_eps,
                ref_l,
                self.config.beta,
            )?;
            loss_acc += l;
            margin_acc += m;
            if m > 0.0 {
                correct += 1;
            }
            grads.push(gw);
            grads.push(gl);
        }

        let inv_n = 1.0 / (pairs.len() as f64);
        let mean_loss = loss_acc * inv_n;
        let mean_margin = margin_acc * inv_n;
        let accuracy = (correct as f64) * inv_n;

        for g in &mut grads {
            for v in g.iter_mut() {
                *v *= inv_n as f32;
            }
        }
        let grad_norm = self.policy.apply_step(
            &samples,
            &grads,
            self.config.train.learning_rate,
            self.config.train.max_grad_norm,
        )?;
        self.step += 1;

        let mut metrics = MetricMap::new();
        metrics.insert("diffusion_dpo/loss", mean_loss);
        metrics.insert("diffusion_dpo/margin", mean_margin);
        metrics.insert("diffusion_dpo/accuracy", accuracy);
        metrics.insert("train/grad_norm", grad_norm);
        ensure_finite_metrics("DiffusionDpoTrainer::train_step", &metrics)?;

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
