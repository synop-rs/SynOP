//! Bradley-Terry Pairwise Reward Model Trainer (`RewardTrainer`, TRL-style).

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap, TrainConfig};
use crate::core::trainer::StepSummary;
use crate::alignment::losses::bradley_terry_reward_loss;
use crate::core::numeric::ensure_finite_metrics;
use crate::rl::space::{PreferencePair, RolloutSample, TokenRollout};
use crate::rl::spi::PolicyBackend;

#[derive(Debug, Clone, PartialEq)]
pub struct RewardConfig {
    pub train: TrainConfig,
    /// Optional margin `m >= 0` in `-log sigmoid(r_chosen - r_rejected - m)`.
    pub margin: f64,
}

impl Default for RewardConfig {
    fn default() -> Self {
        Self {
            train: TrainConfig::default(),
            margin: 0.0,
        }
    }
}

/// Trains a scalar reward model (represented via `PolicyBackend` emitting a single scalar
/// score per sample in `compute_values` or summed `compute_log_probs`) on preference pairs.
pub struct RewardTrainer<P: PolicyBackend> {
    config: RewardConfig,
    model: P,
    callbacks: CallbackChain,
    step: usize,
}

impl<P: PolicyBackend> RewardTrainer<P> {
    pub fn new(config: RewardConfig, model: P) -> FrameworkResult<Self> {
        config.train.validate()?;
        Ok(Self {
            config,
            model,
            callbacks: CallbackChain::new(),
            step: 0,
        })
    }

    pub fn with_callback(mut self, cb: Arc<dyn Callback>) -> Self {
        self.callbacks.push(cb);
        self
    }

    pub fn model(&self) -> &P {
        &self.model
    }

    pub fn train_step(
        &mut self,
        pairs: &[PreferencePair<TokenRollout>],
    ) -> FrameworkResult<StepSummary> {
        if pairs.is_empty() {
            return Err(FrameworkError::EmptyBatch("RewardTrainer::train_step"));
        }

        let mut samples = Vec::with_capacity(pairs.len() * 2);
        for (i, pair) in pairs.iter().enumerate() {
            samples.push(RolloutSample::tokens(
                (i * 2) as u64,
                pair.prompt_id,
                pair.chosen.clone(),
            ));
            samples.push(RolloutSample::tokens(
                (i * 2 + 1) as u64,
                pair.prompt_id,
                pair.rejected.clone(),
            ));
        }

        // Prefer `compute_values` if provided, otherwise fall back to mean of `compute_log_probs`.
        let raw_values = self.model.compute_values(&samples)?;
        let use_values = raw_values.iter().all(|v| !v.is_empty());
        let raw_scores: Vec<f32> = if use_values {
            raw_values.iter().map(|v| *v.last().unwrap_or(&0.0)).collect()
        } else {
            let lps = self.model.compute_log_probs(&samples)?;
            lps.iter()
                .map(|v| {
                    if v.is_empty() {
                        0.0
                    } else {
                        v.iter().sum::<f32>() / (v.len() as f32)
                    }
                })
                .collect()
        };

        let mut chosen_scores = Vec::with_capacity(pairs.len());
        let mut rejected_scores = Vec::with_capacity(pairs.len());
        for chunk in raw_scores.chunks_exact(2) {
            chosen_scores.push(chunk[0]);
            rejected_scores.push(chunk[1]);
        }

        let out = bradley_terry_reward_loss(&chosen_scores, &rejected_scores, self.config.margin)?;

        let mut grads = Vec::with_capacity(samples.len());
        for i in 0..pairs.len() {
            let c_len = pairs[i].chosen.response_ids.len().max(1);
            let r_len = pairs[i].rejected.response_ids.len().max(1);
            grads.push(vec![out.chosen_grads[i] / (c_len as f32); c_len]);
            grads.push(vec![out.rejected_grads[i] / (r_len as f32); r_len]);
        }

        let grad_norm = self.model.apply_step(
            &samples,
            &grads,
            self.config.train.learning_rate,
            self.config.train.max_grad_norm,
        )?;
        self.step += 1;

        let mut metrics = MetricMap::new();
        metrics.insert("rm/loss", out.loss);
        metrics.insert("rm/accuracy", out.accuracy);
        metrics.insert("rm/margin", out.margin_mean);
        metrics.insert("rm/chosen_mean", out.chosen_reward_mean);
        metrics.insert("rm/rejected_mean", out.rejected_reward_mean);
        metrics.insert("train/grad_norm", grad_norm);
        ensure_finite_metrics("RewardTrainer::train_step", &metrics)?;

        let _ = self.callbacks.emit(TrainEvent::StepEnd {
            step: self.step,
            metrics: &metrics,
        })?;

        Ok(StepSummary {
            step: self.step,
            loss: out.loss,
            grad_norm,
            weight_generation: self.model.weight_generation(),
            metrics,
        })
    }
}
