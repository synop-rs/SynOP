//! Offline Preference Optimization Trainer (`DpoTrainer`):
//! unified support for DPO, IPO, cDPO, SimPO, ORPO (paired) and KTO (unpaired).

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap, TrainConfig};
use crate::core::trainer::StepSummary;
use crate::alignment::losses::{dpo_loss, kto_loss, orpo_loss, DpoLossKind};
use crate::core::numeric::ensure_finite_metrics;
use crate::rl::space::{KtoSample, PreferencePair, RolloutSample, TokenRollout};
use crate::rl::spi::{PolicyBackend, ReferencePolicy};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PreferenceAlgorithm {
    Dpo(DpoLossKind),
    Orpo { lambda: f64 },
    Kto {
        desirable_weight: f64,
        undesirable_weight: f64,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct DpoConfig {
    pub train: TrainConfig,
    pub beta: f64,
    pub algorithm: PreferenceAlgorithm,
    /// If `true`, divides sequence log-prob by response token count (required for SimPO & ORPO).
    pub length_normalize: bool,
}

impl Default for DpoConfig {
    fn default() -> Self {
        Self {
            train: TrainConfig::default(),
            beta: 0.1,
            algorithm: PreferenceAlgorithm::Dpo(DpoLossKind::Sigmoid),
            length_normalize: false,
        }
    }
}

pub struct DpoTrainer<P: PolicyBackend> {
    config: DpoConfig,
    policy: P,
    ref_policy: Option<Arc<dyn ReferencePolicy>>,
    callbacks: CallbackChain,
    step: usize,
}

impl<P: PolicyBackend> DpoTrainer<P> {
    pub fn new(
        config: DpoConfig,
        policy: P,
        ref_policy: Option<Arc<dyn ReferencePolicy>>,
    ) -> FrameworkResult<Self> {
        config.train.validate()?;
        if !config.beta.is_finite() || config.beta <= 0.0 {
            return Err(FrameworkError::InvalidConfig(
                "DpoConfig::beta must be finite and > 0".to_owned(),
            ));
        }
        Ok(Self {
            config,
            policy,
            ref_policy,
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

    fn reduce_seq_logp(&self, token_lps: &[f32], force_avg: bool) -> f32 {
        if token_lps.is_empty() {
            return 0.0;
        }
        let sum: f32 = token_lps.iter().sum();
        if self.config.length_normalize || force_avg {
            sum / (token_lps.len() as f32)
        } else {
            sum
        }
    }

    /// Runs one paired preference optimization step (DPO / IPO / cDPO / SimPO / ORPO).
    pub fn train_step(
        &mut self,
        pairs: &[PreferencePair<TokenRollout>],
    ) -> FrameworkResult<StepSummary> {
        if pairs.is_empty() {
            return Err(FrameworkError::EmptyBatch("DpoTrainer::train_step"));
        }

        let mut samples = Vec::with_capacity(pairs.len() * 2);
        for (i, p) in pairs.iter().enumerate() {
            samples.push(RolloutSample::tokens(
                (i * 2) as u64,
                p.prompt_id,
                p.chosen.clone(),
            ));
            samples.push(RolloutSample::tokens(
                (i * 2 + 1) as u64,
                p.prompt_id,
                p.rejected.clone(),
            ));
        }

        let pol_lps = self.policy.compute_log_probs(&samples)?;
        let ref_lps = match &self.ref_policy {
            Some(rp) => Some(rp.ref_log_probs(&samples)?),
            None => None,
        };

        let force_avg = matches!(
            self.config.algorithm,
            PreferenceAlgorithm::Orpo { .. }
                | PreferenceAlgorithm::Dpo(DpoLossKind::SimPo { .. })
        );

        let mut pol_c = Vec::with_capacity(pairs.len());
        let mut pol_r = Vec::with_capacity(pairs.len());
        let mut ref_c = Vec::with_capacity(pairs.len());
        let mut ref_r = Vec::with_capacity(pairs.len());

        for i in 0..pairs.len() {
            pol_c.push(self.reduce_seq_logp(&pol_lps[i * 2], force_avg));
            pol_r.push(self.reduce_seq_logp(&pol_lps[i * 2 + 1], force_avg));
            if let Some(rl) = &ref_lps {
                ref_c.push(self.reduce_seq_logp(&rl[i * 2], force_avg));
                ref_r.push(self.reduce_seq_logp(&rl[i * 2 + 1], force_avg));
            }
        }

        let out = match self.config.algorithm {
            PreferenceAlgorithm::Dpo(kind) => dpo_loss(
                &pol_c,
                &pol_r,
                ref_lps.as_ref().map(|_| ref_c.as_slice()),
                ref_lps.as_ref().map(|_| ref_r.as_slice()),
                self.config.beta,
                kind,
            )?,
            PreferenceAlgorithm::Orpo { lambda } => orpo_loss(&pol_c, &pol_r, lambda)?,
            PreferenceAlgorithm::Kto { .. } => {
                return Err(FrameworkError::InvalidConfig(
                    "use train_kto_step for unpaired KTO samples".to_owned(),
                ));
            }
        };

        let mut grads = Vec::with_capacity(samples.len());
        for i in 0..pairs.len() {
            let c_len = pol_lps[i * 2].len().max(1);
            let r_len = pol_lps[i * 2 + 1].len().max(1);
            let c_scale = if self.config.length_normalize || force_avg {
                1.0 / (c_len as f32)
            } else {
                1.0
            };
            let r_scale = if self.config.length_normalize || force_avg {
                1.0 / (r_len as f32)
            } else {
                1.0
            };
            grads.push(vec![out.chosen_grads[i] * c_scale; c_len]);
            grads.push(vec![out.rejected_grads[i] * r_scale; r_len]);
        }

        let grad_norm = self.policy.apply_step(
            &samples,
            &grads,
            self.config.train.learning_rate,
            self.config.train.max_grad_norm,
        )?;
        self.step += 1;

        let mut metrics = MetricMap::new();
        metrics.insert("dpo/loss", out.loss);
        metrics.insert("dpo/accuracy", out.accuracy);
        metrics.insert("dpo/margin", out.margin_mean);
        metrics.insert("dpo/chosen_reward", out.chosen_reward_mean);
        metrics.insert("dpo/rejected_reward", out.rejected_reward_mean);
        metrics.insert("train/grad_norm", grad_norm);
        ensure_finite_metrics("DpoTrainer::train_step", &metrics)?;

        let _ = self.callbacks.emit(TrainEvent::StepEnd {
            step: self.step,
            metrics: &metrics,
        })?;

        Ok(StepSummary {
            step: self.step,
            loss: out.loss,
            grad_norm,
            weight_generation: self.policy.weight_generation(),
            metrics,
        })
    }

    /// Runs one unpaired binary-feedback KTO optimization step.
    pub fn train_kto_step(
        &mut self,
        batch: &[KtoSample<TokenRollout>],
    ) -> FrameworkResult<StepSummary> {
        if batch.is_empty() {
            return Err(FrameworkError::EmptyBatch("DpoTrainer::train_kto_step"));
        }
        let (dw, uw) = match self.config.algorithm {
            PreferenceAlgorithm::Kto {
                desirable_weight,
                undesirable_weight,
            } => (desirable_weight, undesirable_weight),
            _ => (1.0, 1.0),
        };

        let samples: Vec<RolloutSample> = batch
            .iter()
            .enumerate()
            .map(|(i, s)| RolloutSample::tokens(i as u64, s.prompt_id, s.sample.clone()))
            .collect();

        let pol_lps = self.policy.compute_log_probs(&samples)?;
        let ref_lps = match &self.ref_policy {
            Some(rp) => rp.ref_log_probs(&samples)?,
            None => pol_lps.clone(),
        };

        let pol_seq: Vec<f32> = pol_lps
            .iter()
            .map(|v| self.reduce_seq_logp(v, false))
            .collect();
        let ref_seq: Vec<f32> = ref_lps
            .iter()
            .map(|v| self.reduce_seq_logp(v, false))
            .collect();
        let desirable: Vec<bool> = batch.iter().map(|s| s.desirable).collect();

        let (loss, seq_grads) = kto_loss(&pol_seq, &ref_seq, &desirable, self.config.beta, dw, uw)?;

        let mut grads = Vec::with_capacity(samples.len());
        for (i, lp) in pol_lps.iter().enumerate() {
            let len = lp.len().max(1);
            let scale = if self.config.length_normalize {
                1.0 / (len as f32)
            } else {
                1.0
            };
            grads.push(vec![seq_grads[i] * scale; len]);
        }

        let grad_norm = self.policy.apply_step(
            &samples,
            &grads,
            self.config.train.learning_rate,
            self.config.train.max_grad_norm,
        )?;
        self.step += 1;

        let mut metrics = MetricMap::new();
        metrics.insert("kto/loss", loss);
        metrics.insert("train/grad_norm", grad_norm);
        ensure_finite_metrics("DpoTrainer::train_kto_step", &metrics)?;
        let _ = self.callbacks.emit(TrainEvent::StepEnd {
            step: self.step,
            metrics: &metrics,
        })?;

        Ok(StepSummary {
            step: self.step,
            loss,
            grad_norm,
            weight_generation: self.policy.weight_generation(),
            metrics,
        })
    }
}
