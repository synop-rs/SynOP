//! PPO-RLHF Trainer (`PpoTrainer`, TRL-style): per-token KL reward shaping, GAE-lambda,
//! clipped policy surrogate + value regression + optional weight synchronization.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap, TrainConfig};
use crate::core::trainer::StepSummary;
use crate::rl::advantage::GaeEstimator;
use crate::core::numeric::{ensure_finite_f32, ensure_finite_f64, ensure_finite_metrics, ensure_finite_scalar};
use crate::rl::losses::{kl_divergence, ppo_clip_loss, KlEstimator};
use crate::rl::space::RolloutPrompt;
use crate::rl::spi::{PolicyBackend, ReferencePolicy, RewardFn, RolloutBackend, WeightSyncPort};

#[derive(Debug, Clone, PartialEq)]
pub struct PpoConfig {
    pub train: TrainConfig,
    pub ppo_epochs: usize,
    pub gamma: f64,
    pub gae_lambda: f64,
    pub clip_range: f64,
    pub vf_coef: f64,
    pub entropy_coef: f64,
    pub kl_coef: f64,
    pub kl_estimator: KlEstimator,
}

impl Default for PpoConfig {
    fn default() -> Self {
        Self {
            train: TrainConfig::default(),
            ppo_epochs: 2,
            gamma: 1.0,
            gae_lambda: 0.95,
            clip_range: 0.2,
            vf_coef: 0.5,
            entropy_coef: 0.01,
            kl_coef: 0.05,
            kl_estimator: KlEstimator::K3,
        }
    }
}

pub struct PpoTrainer<P: PolicyBackend> {
    config: PpoConfig,
    policy: P,
    rollout: Arc<dyn RolloutBackend>,
    reward_fn: Arc<dyn RewardFn>,
    ref_policy: Option<Arc<dyn ReferencePolicy>>,
    weight_sync: Option<Arc<dyn WeightSyncPort>>,
    callbacks: CallbackChain,
    step: usize,
}

impl<P: PolicyBackend> PpoTrainer<P> {
    pub fn new(
        config: PpoConfig,
        policy: P,
        rollout: Arc<dyn RolloutBackend>,
        reward_fn: Arc<dyn RewardFn>,
    ) -> FrameworkResult<Self> {
        config.train.validate()?;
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
            return Err(FrameworkError::EmptyBatch("PpoTrainer::train_step"));
        }

        let samples = self.rollout.generate(prompts, 1)?;
        let outcomes = self.reward_fn.score(&samples)?;
        let ref_lps = match &self.ref_policy {
            Some(rp) => Some(rp.ref_log_probs(&samples)?),
            None => None,
        };
        let old_values = self.policy.compute_values(&samples)?;

        let gae = GaeEstimator {
            gamma: self.config.gamma,
            lambda: self.config.gae_lambda,
            normalize: true,
        };

        let mut per_sample_adv = Vec::with_capacity(samples.len());
        let mut per_sample_ret = Vec::with_capacity(samples.len());
        let mut reward_mean = 0.0;

        for (i, sample) in samples.iter().enumerate() {
            let tok = sample.as_tokens().ok_or_else(|| {
                FrameworkError::InvalidConfig("PpoTrainer requires TokenRollout samples".to_owned())
            })?;
            let t_len = tok.old_log_probs.len().max(1);
            let mut token_rewards = vec![0.0f32; t_len];
            if let Some(ref_all) = &ref_lps {
                for t in 0..t_len {
                    let kl = kl_divergence(
                        tok.old_log_probs[t] as f64,
                        ref_all[i][t] as f64,
                        self.config.kl_estimator,
                    );
                    token_rewards[t] = (-self.config.kl_coef * kl) as f32;
                }
            }
            token_rewards[t_len - 1] += ensure_finite_scalar("PpoTrainer::reward", outcomes[i].score)?;
            reward_mean += outcomes[i].score as f64;

            let vals = if old_values[i].len() == t_len {
                old_values[i].clone()
            } else {
                tok.values
                    .clone()
                    .unwrap_or_else(|| vec![0.0f32; t_len])
            };
            let mut dones = vec![false; t_len];
            dones[t_len - 1] = true;
            let gae_out = gae.compute(&token_rewards, &vals, &dones, 0.0)?;
            per_sample_adv.push(gae_out.advantages);
            per_sample_ret.push(gae_out.returns);
        }
        reward_mean /= samples.len() as f64;

        let mut last_total = 0.0;
        let mut last_vf_loss = 0.0;
        let mut last_clip = 0.0;
        let mut last_grad_norm = 0.0;

        for _ in 0..self.config.ppo_epochs.max(1) {
            let new_lps = self.policy.compute_log_probs(&samples)?;
            let new_vals = self.policy.compute_values(&samples)?;
            let mut total_loss = 0.0;
            let mut vf_loss_acc = 0.0;
            let mut clip_acc = 0.0;
            let mut grads = Vec::with_capacity(samples.len());

            for (i, sample) in samples.iter().enumerate() {
                let tok = sample.as_tokens().ok_or_else(|| {
                    FrameworkError::InvalidConfig(
                        "PpoTrainer requires TokenRollout samples".to_owned(),
                    )
                })?;
                let out = ppo_clip_loss(
                    &new_lps[i],
                    &tok.old_log_probs,
                    &per_sample_adv[i],
                    self.config.clip_range,
                    self.config.clip_range,
                    self.config.entropy_coef,
                    ref_lps.as_ref().map(|r| r[i].as_slice()),
                    self.config.kl_coef,
                    self.config.kl_estimator,
                )?;
                let vf_loss = if new_vals[i].len() == per_sample_ret[i].len() {
                    ensure_finite_f32("PpoTrainer::new_vals", &new_vals[i])?;
                    let s: f64 = new_vals[i]
                        .iter()
                        .zip(per_sample_ret[i].iter())
                        .map(|(&v, &r)| {
                            let d = (v as f64) - (r as f64);
                            0.5 * d * d
                        })
                        .sum();
                    ensure_finite_f64(
                        "PpoTrainer::vf_loss",
                        s / (per_sample_ret[i].len().max(1) as f64),
                    )?
                } else {
                    0.0
                };
                total_loss += out.total_loss + self.config.vf_coef * vf_loss;
                vf_loss_acc += vf_loss;
                clip_acc += out.clip_fraction;
                grads.push(out.log_prob_grads);
            }

            let inv_n = 1.0 / (samples.len() as f64);
            last_total = ensure_finite_f64("PpoTrainer::total_loss", total_loss * inv_n)?;
            last_vf_loss = ensure_finite_f64("PpoTrainer::vf_loss_mean", vf_loss_acc * inv_n)?;
            last_clip = ensure_finite_f64("PpoTrainer::clip_fraction", clip_acc * inv_n)?;
            for g in &mut grads {
                for v in g.iter_mut() {
                    *v *= inv_n as f32;
                }
            }
            last_grad_norm = ensure_finite_f64(
                "PpoTrainer::grad_norm",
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
        metrics.insert("ppo/loss", last_total);
        metrics.insert("ppo/value_loss", last_vf_loss);
        metrics.insert("ppo/clip_fraction", last_clip);
        metrics.insert("ppo/reward_mean", reward_mean);
        metrics.insert("train/grad_norm", last_grad_norm);
        ensure_finite_metrics("PpoTrainer::train_step", &metrics)?;

        let _ = self.callbacks.emit(TrainEvent::StepEnd {
            step: self.step,
            metrics: &metrics,
        })?;

        Ok(StepSummary {
            step: self.step,
            loss: last_total,
            grad_norm: last_grad_norm,
            weight_generation: gen,
            metrics,
        })
    }
}
