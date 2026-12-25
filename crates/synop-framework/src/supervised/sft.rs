//! Supervised Fine-Tuning (`SftTrainer`) with completion-only masked cross-entropy.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackAction, CallbackChain, TrainEvent};
use crate::core::checkpoint::{CheckpointMeta, CheckpointPort, CheckpointSnapshot};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap, TrainConfig};
use crate::core::trainer::{StepSummary, TrainRunSummary};
use crate::core::numeric::ensure_finite_metrics;
use crate::supervised::losses::sft_masked_ce_loss;
use crate::rl::space::{RolloutSample, SftSample, TokenRollout};
use crate::rl::spi::PolicyBackend;

#[derive(Debug, Clone, PartialEq)]
pub struct SftConfig {
    pub train: TrainConfig,
    pub completion_only: bool,
}

impl Default for SftConfig {
    fn default() -> Self {
        Self {
            train: TrainConfig::default(),
            completion_only: true,
        }
    }
}

pub struct SftTrainer<P: PolicyBackend> {
    config: SftConfig,
    policy: P,
    callbacks: CallbackChain,
    checkpoint_port: Option<Arc<dyn CheckpointPort>>,
    step: usize,
}

impl<P: PolicyBackend> SftTrainer<P> {
    pub fn new(config: SftConfig, policy: P) -> FrameworkResult<Self> {
        config.train.validate()?;
        Ok(Self {
            config,
            policy,
            callbacks: CallbackChain::new(),
            checkpoint_port: None,
            step: 0,
        })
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

    /// Executes a single SFT optimization step on a batch of `SftSample`s.
    pub fn train_step(&mut self, batch: &[SftSample]) -> FrameworkResult<StepSummary> {
        if batch.is_empty() {
            return Err(FrameworkError::EmptyBatch("SftTrainer::train_step"));
        }

        let rollout_view: Vec<RolloutSample> = batch
            .iter()
            .enumerate()
            .map(|(idx, s)| {
                RolloutSample::tokens(
                    idx as u64,
                    idx as u64,
                    TokenRollout {
                        prompt_ids: s.input_ids.clone(),
                        response_ids: s.target_ids.clone(),
                        old_log_probs: vec![0.0; s.target_ids.len()],
                        ref_log_probs: None,
                        values: None,
                        finish_reason: "sft".to_owned(),
                    },
                )
            })
            .collect();

        let log_probs = self.policy.compute_log_probs(&rollout_view)?;
        if log_probs.len() != batch.len() {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{} log_prob sequences", batch.len()),
                actual: format!("{}", log_probs.len()),
            });
        }

        let mut total_loss = 0.0;
        let mut total_active_tokens = 0usize;
        let mut sample_grads = Vec::with_capacity(batch.len());

        for (lp, sample) in log_probs.iter().zip(batch.iter()) {
            let mask: Vec<bool> = if self.config.completion_only {
                sample.loss_mask.clone()
            } else {
                vec![true; lp.len()]
            };
            total_active_tokens += mask.iter().filter(|&&m| m).count();
            let (loss_i, grads_i) = sft_masked_ce_loss(lp, &mask)?;
            total_loss += loss_i;
            sample_grads.push(grads_i);
        }

        let mean_loss = total_loss / (batch.len() as f64);
        let scale = 1.0 / (batch.len() as f32);
        for g_vec in &mut sample_grads {
            for g in g_vec.iter_mut() {
                *g *= scale;
            }
        }

        let grad_norm = self.policy.apply_step(
            &rollout_view,
            &sample_grads,
            self.config.train.learning_rate,
            self.config.train.max_grad_norm,
        )?;
        self.step += 1;
        let gen = self.policy.weight_generation();

        let mut metrics = MetricMap::new();
        metrics.insert("sft/loss", mean_loss);
        metrics.insert("sft/perplexity", mean_loss.min(20.0).exp());
        metrics.insert("sft/active_tokens", total_active_tokens as f64);
        metrics.insert("train/grad_norm", grad_norm);
        ensure_finite_metrics("SftTrainer::train_step", &metrics)?;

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
                let tag = format!("sft_step_{}", self.step);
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
            loss: mean_loss,
            grad_norm,
            weight_generation: gen,
            metrics,
        })
    }

    pub fn train_batches(&mut self, batches: &[Vec<SftSample>]) -> FrameworkResult<TrainRunSummary> {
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

        let last = last.ok_or(FrameworkError::EmptyBatch("SftTrainer::train_batches"))?;
        Ok(TrainRunSummary {
            total_steps: self.step,
            stopped_early,
            final_loss: last.loss,
            final_weight_generation: last.weight_generation,
            last_metrics: last.metrics,
        })
    }
}
