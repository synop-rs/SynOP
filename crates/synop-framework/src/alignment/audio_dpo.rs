//! Audio Language Model Preference Optimization Trainer (`AudioLmDpoTrainer`).
//!
//! Optimizes paired Speech/Audio preferences (`PreferencePair<AudioLmRollout>`)
//! with DPO / IPO / cDPO / SimPO over joint text + multi-codebook RVQ log-probabilities.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap, TrainConfig};
use crate::core::trainer::StepSummary;
use crate::alignment::losses::{dpo_loss, DpoLossKind};
use crate::core::numeric::ensure_finite_metrics;
use crate::rl::space::{AudioLmRollout, PreferencePair, RolloutSample};
use crate::rl::spi::{PolicyBackend, ReferencePolicy};
use crate::rl::trainers::audio_lm::audio_grpo::unflatten_audio_log_probs;

#[derive(Debug, Clone, PartialEq)]
pub struct AudioLmDpoConfig {
    pub train: TrainConfig,
    pub beta: f64,
    pub loss_kind: DpoLossKind,
    pub text_weight: f64,
    pub codebook_weights: Vec<f64>,
    pub length_normalize: bool,
}

impl Default for AudioLmDpoConfig {
    fn default() -> Self {
        Self {
            train: TrainConfig::default(),
            beta: 0.1,
            loss_kind: DpoLossKind::Sigmoid,
            text_weight: 1.0,
            codebook_weights: vec![1.0, 0.5, 0.25, 0.25],
            length_normalize: true,
        }
    }
}

pub struct AudioLmDpoTrainer<P: PolicyBackend> {
    config: AudioLmDpoConfig,
    policy: P,
    ref_policy: Option<Arc<dyn ReferencePolicy>>,
    callbacks: CallbackChain,
    step: usize,
}

impl<P: PolicyBackend> AudioLmDpoTrainer<P> {
    pub fn new(
        config: AudioLmDpoConfig,
        policy: P,
        ref_policy: Option<Arc<dyn ReferencePolicy>>,
    ) -> FrameworkResult<Self> {
        config.train.validate()?;
        if !config.beta.is_finite() || config.beta <= 0.0 {
            return Err(FrameworkError::InvalidConfig(
                "AudioLmDpoConfig::beta must be finite and > 0".to_owned(),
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

    fn weighted_scalar_and_factors(&self, aud: &AudioLmRollout, flat: &[f32]) -> FrameworkResult<(f32, Vec<f32>)> {
        let (text, cbs) = unflatten_audio_log_probs(aud, flat)?;
        let mut total_w = 0.0;
        let mut acc = 0.0;
        let mut factors = Vec::with_capacity(flat.len());

        let reduce = |slice: &[f32], len_norm: bool| -> (f64, f64) {
            if slice.is_empty() {
                return (0.0, 0.0);
            }
            let s: f64 = slice.iter().map(|&v| v as f64).sum();
            if len_norm {
                (s / (slice.len() as f64), 1.0 / (slice.len() as f64))
            } else {
                (s, 1.0)
            }
        };

        let (t_val, t_scale) = reduce(&text, self.config.length_normalize);
        if !text.is_empty() && self.config.text_weight > 0.0 {
            total_w += self.config.text_weight;
            acc += self.config.text_weight * t_val;
            factors.extend(vec![(self.config.text_weight * t_scale) as f32; text.len()]);
        } else {
            factors.extend(vec![0.0f32; text.len()]);
        }

        for (q, cb) in cbs.iter().enumerate() {
            let wq = self.config.codebook_weights.get(q).copied().unwrap_or(1.0).max(0.0);
            let (c_val, c_scale) = reduce(cb, self.config.length_normalize);
            if !cb.is_empty() && wq > 0.0 {
                total_w += wq;
                acc += wq * c_val;
                factors.extend(vec![(wq * c_scale) as f32; cb.len()]);
            } else {
                factors.extend(vec![0.0f32; cb.len()]);
            }
        }

        let inv_w = if total_w > 0.0 { 1.0 / total_w } else { 1.0 };
        for f in &mut factors {
            *f *= inv_w as f32;
        }
        Ok(((acc * inv_w) as f32, factors))
    }

    pub fn train_step(
        &mut self,
        pairs: &[PreferencePair<AudioLmRollout>],
    ) -> FrameworkResult<StepSummary> {
        if pairs.is_empty() {
            return Err(FrameworkError::EmptyBatch("AudioLmDpoTrainer::train_step"));
        }

        let mut samples = Vec::with_capacity(pairs.len() * 2);
        for (i, p) in pairs.iter().enumerate() {
            samples.push(RolloutSample::audio_lm(
                (i * 2) as u64,
                p.prompt_id,
                p.chosen.clone(),
            ));
            samples.push(RolloutSample::audio_lm(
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

        let mut pol_c = Vec::with_capacity(pairs.len());
        let mut pol_r = Vec::with_capacity(pairs.len());
        let mut ref_c = Vec::with_capacity(pairs.len());
        let mut ref_r = Vec::with_capacity(pairs.len());
        let mut chosen_factors = Vec::with_capacity(pairs.len());
        let mut rejected_factors = Vec::with_capacity(pairs.len());

        for (i, pair) in pairs.iter().enumerate() {
            let (pc, cf) = self.weighted_scalar_and_factors(&pair.chosen, &pol_lps[i * 2])?;
            let (pr, rf) = self.weighted_scalar_and_factors(&pair.rejected, &pol_lps[i * 2 + 1])?;
            pol_c.push(pc);
            pol_r.push(pr);
            chosen_factors.push(cf);
            rejected_factors.push(rf);
            if let Some(rl) = &ref_lps {
                let (rc, _) = self.weighted_scalar_and_factors(&pair.chosen, &rl[i * 2])?;
                let (rr, _) = self.weighted_scalar_and_factors(&pair.rejected, &rl[i * 2 + 1])?;
                ref_c.push(rc);
                ref_r.push(rr);
            }
        }

        let out = dpo_loss(
            &pol_c,
            &pol_r,
            ref_lps.as_ref().map(|_| ref_c.as_slice()),
            ref_lps.as_ref().map(|_| ref_r.as_slice()),
            self.config.beta,
            self.config.loss_kind,
        )?;

        let mut grads = Vec::with_capacity(samples.len());
        for i in 0..pairs.len() {
            grads.push(
                chosen_factors[i]
                    .iter()
                    .map(|&f| f * out.chosen_grads[i])
                    .collect(),
            );
            grads.push(
                rejected_factors[i]
                    .iter()
                    .map(|&f| f * out.rejected_grads[i])
                    .collect(),
            );
        }

        let grad_norm = self.policy.apply_step(
            &samples,
            &grads,
            self.config.train.learning_rate,
            self.config.train.max_grad_norm,
        )?;
        self.step += 1;

        let mut metrics = MetricMap::new();
        metrics.insert("audio_lm_dpo/loss", out.loss);
        metrics.insert("audio_lm_dpo/accuracy", out.accuracy);
        metrics.insert("audio_lm_dpo/margin", out.margin_mean);
        metrics.insert("train/grad_norm", grad_norm);
        ensure_finite_metrics("AudioLmDpoTrainer::train_step", &metrics)?;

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
}
