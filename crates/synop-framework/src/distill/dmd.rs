//! Distribution Matching Distillation (`DmdTrainer` — DMD & DMD2) for 1-step and few-step
//! Image, Video, and Audio diffusion/flow generators.
//!
//! Implements the two-time-scale DMD2 loop:
//! 1. Online Fake Score Critic updates (`fake_score_steps_per_gen_step`) tracking `p_fake`
//! 2. Optional DMD2 GAN Discriminator update on real vs fake noisy latents
//! 3. Generator update via DMD score difference `(s_fake - s_real)` + optional GAN + regression anchor.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap, TrainConfig};
use crate::core::trainer::StepSummary;
use crate::distill::losses::{dmd2_gan_critic_loss, dmd2_gan_generator_loss, dmd_regression_anchor_loss, dmd_score_matching_grad, fake_score_denoising_loss};
use crate::core::numeric::{ensure_finite_f32, ensure_finite_metrics, ensure_finite_scalar};
use crate::rl::spi::{GeneratorBackend, ScoreCriticBackend, WeightSyncPort};

/// Single training item for DMD / DMD2.
#[derive(Debug, Clone, PartialEq)]
pub struct DmdBatchItem {
    /// Input Gaussian noise `z` fed into the 1-step/few-step student generator.
    pub noise: Vec<f32>,
    /// Conditioning vector (prompt embedding, frame context, speaker embedding, etc.).
    pub conditioning: Vec<f32>,
    /// Noise injected when re-noising `x_fake` (and optional `real_sample`) to `x_t`.
    pub diffusion_noise: Vec<f32>,
    /// Flow/diffusion timestep `t in (0, 1)`.
    pub timestep: f32,
    /// Optional real sample `x_real` (used by DMD2 GAN discriminator head).
    pub real_sample: Option<Vec<f32>>,
    /// Optional teacher ODE regression anchor `x_anchor` (used by original DMD regression loss).
    pub ode_anchor: Option<Vec<f32>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DmdConfig {
    pub train: TrainConfig,
    /// Learning rate for online Fake Score critic (often >= generator LR in DMD2).
    pub fake_score_lr: f64,
    /// Two-time-scale ratio: how many fake score critic updates per 1 generator update (DMD2: 3..5).
    pub fake_score_steps_per_gen_step: usize,
    /// Normalize DMD score gradient by `mean(|x_fake - s_real|)` as in DMD/DMD2.
    pub normalize_dmd_grad: bool,
    /// Weight on optional DMD2 GAN generator loss (`0.0` disables GAN head).
    pub gan_weight: f64,
    /// Weight on optional teacher ODE regression anchor (`0.0` for pure DMD2 without paired ODE data).
    pub regression_anchor_weight: f64,
}

impl Default for DmdConfig {
    fn default() -> Self {
        Self {
            train: TrainConfig::default(),
            fake_score_lr: 1e-4,
            fake_score_steps_per_gen_step: 2,
            normalize_dmd_grad: true,
            gan_weight: 0.0,
            regression_anchor_weight: 0.0,
        }
    }
}

pub struct DmdTrainer<G: GeneratorBackend, S: ScoreCriticBackend> {
    config: DmdConfig,
    generator: G,
    score_critic: S,
    weight_sync: Option<Arc<dyn WeightSyncPort>>,
    callbacks: CallbackChain,
    step: usize,
}

impl<G: GeneratorBackend, S: ScoreCriticBackend> DmdTrainer<G, S> {
    pub fn new(config: DmdConfig, generator: G, score_critic: S) -> FrameworkResult<Self> {
        config.train.validate()?;
        if !config.fake_score_lr.is_finite() || config.fake_score_lr <= 0.0 {
            return Err(FrameworkError::InvalidConfig(
                "DmdConfig::fake_score_lr must be finite and > 0".to_owned(),
            ));
        }
        Ok(Self {
            config,
            generator,
            score_critic,
            weight_sync: None,
            callbacks: CallbackChain::new(),
            step: 0,
        })
    }

    pub fn with_weight_sync(mut self, port: Arc<dyn WeightSyncPort>) -> Self {
        self.weight_sync = Some(port);
        self
    }

    pub fn with_callback(mut self, cb: Arc<dyn Callback>) -> Self {
        self.callbacks.push(cb);
        self
    }

    pub fn generator(&self) -> &G {
        &self.generator
    }

    pub fn score_critic(&self) -> &S {
        &self.score_critic
    }

    /// Rectified-flow linear interpolation `x_t = (1 - t) * x_0 + t * eps`.
    fn renoise(x0: &[f32], eps: &[f32], t: f32) -> FrameworkResult<Vec<f32>> {
        if x0.len() != eps.len() {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{} diffusion_noise elements", x0.len()),
                actual: format!("{}", eps.len()),
            });
        }
        ensure_finite_f32("DmdTrainer::renoise::x0", x0)?;
        ensure_finite_f32("DmdTrainer::renoise::eps", eps)?;
        let t = ensure_finite_scalar("DmdTrainer::renoise::t", t)?.clamp(1e-4, 1.0 - 1e-4);
        let out: Vec<f32> = x0
            .iter()
            .zip(eps.iter())
            .map(|(&x, &e)| (1.0 - t) * x + t * e)
            .collect();
        ensure_finite_f32("DmdTrainer::renoise::out", &out)?;
        Ok(out)
    }

    pub fn train_step(&mut self, batch: &[DmdBatchItem]) -> FrameworkResult<StepSummary> {
        if batch.is_empty() {
            return Err(FrameworkError::EmptyBatch("DmdTrainer::train_step"));
        }

        // 1. Generate fake samples x_fake = G_theta(z, c, 1.0)
        let mut fake_samples = Vec::with_capacity(batch.len());
        let mut fake_noisy = Vec::with_capacity(batch.len());
        let mut conds = Vec::with_capacity(batch.len());
        let mut timesteps = Vec::with_capacity(batch.len());
        let mut noises = Vec::with_capacity(batch.len());

        for item in batch {
            let x_fake = self
                .generator
                .generate(&item.noise, &item.conditioning, 1.0)?;
            let x_t = Self::renoise(&x_fake, &item.diffusion_noise, item.timestep)?;
            fake_samples.push(x_fake);
            fake_noisy.push(x_t);
            conds.push(item.conditioning.clone());
            timesteps.push(item.timestep);
            noises.push(item.noise.clone());
        }

        // 2. Two-time-scale online Fake Score Critic updates tracking p_fake
        let mut fake_critic_loss = 0.0;
        let critic_steps = self.config.fake_score_steps_per_gen_step.max(1);
        for _ in 0..critic_steps {
            let mut loss_acc = 0.0;
            for i in 0..batch.len() {
                let pred_fake = self
                    .score_critic
                    .predict_fake_score(&fake_noisy[i], &conds[i], timesteps[i])?;
                loss_acc += fake_score_denoising_loss(&pred_fake, &fake_samples[i], 1.0)?;
            }
            fake_critic_loss = loss_acc / (batch.len() as f64);
            let _ = self.score_critic.update_fake_score(
                &fake_noisy,
                &conds,
                &timesteps,
                &fake_samples,
                self.config.fake_score_lr,
            )?;
        }

        // 3. Optional DMD2 GAN discriminator step when real_sample is supplied
        let mut gan_critic_loss = 0.0;
        let mut gan_gen_loss = 0.0;
        let has_real_samples =
            self.config.gan_weight > 0.0 && batch.iter().all(|b| b.real_sample.is_some());
        if has_real_samples {
            let mut real_noisy = Vec::with_capacity(batch.len());
            let mut real_logits = Vec::with_capacity(batch.len());
            let mut fake_logits = Vec::with_capacity(batch.len());
            for (i, item) in batch.iter().enumerate() {
                let r = item.real_sample.as_deref().ok_or_else(|| {
                    FrameworkError::InvalidConfig(
                        "DmdTrainer: real_sample missing despite has_real_samples".to_owned(),
                    )
                })?;
                let r_t = Self::renoise(r, &item.diffusion_noise, item.timestep)?;
                if let (Some(rl), Some(fl)) = (
                    self.score_critic.gan_logit(&r_t, &conds[i], timesteps[i])?,
                    self.score_critic
                        .gan_logit(&fake_noisy[i], &conds[i], timesteps[i])?,
                ) {
                    real_logits.push(rl);
                    fake_logits.push(fl);
                }
                real_noisy.push(r_t);
            }
            if !real_logits.is_empty() {
                gan_critic_loss = dmd2_gan_critic_loss(&real_logits, &fake_logits)?;
                gan_gen_loss = dmd2_gan_generator_loss(&fake_logits)?;
                let _ = self.score_critic.update_gan_critic(
                    &real_noisy,
                    &fake_noisy,
                    &conds,
                    &timesteps,
                    self.config.fake_score_lr,
                )?;
            }
        }

        // 4. Generator DMD score-matching step (+ optional ODE regression anchor)
        let inv_n = 1.0 / (batch.len() as f64);
        let mut dmd_loss_acc = 0.0;
        let mut anchor_loss_acc = 0.0;
        let mut gen_grads = Vec::with_capacity(batch.len());

        for (i, item) in batch.iter().enumerate() {
            let real_s = self
                .score_critic
                .predict_real_score(&fake_noisy[i], &conds[i], timesteps[i])?;
            let fake_s = self
                .score_critic
                .predict_fake_score(&fake_noisy[i], &conds[i], timesteps[i])?;
            let (dmd_l, mut g) = dmd_score_matching_grad(
                &fake_samples[i],
                &real_s,
                &fake_s,
                1.0,
                self.config.normalize_dmd_grad,
            )?;
            dmd_loss_acc += dmd_l;

            if self.config.regression_anchor_weight > 0.0 {
                if let Some(anchor) = &item.ode_anchor {
                    let (al, ag) = dmd_regression_anchor_loss(
                        &fake_samples[i],
                        anchor,
                        self.config.regression_anchor_weight,
                    )?;
                    anchor_loss_acc += al;
                    for (dst, &src) in g.iter_mut().zip(ag.iter()) {
                        *dst += src;
                    }
                }
            }

            for v in &mut g {
                *v *= inv_n as f32;
            }
            gen_grads.push(g);
        }

        let gen_timesteps = vec![1.0f32; batch.len()];
        let grad_norm = self.generator.apply_generator_step(
            &noises,
            &conds,
            &gen_timesteps,
            &gen_grads,
            self.config.train.learning_rate,
            self.config.train.max_grad_norm,
        )?;
        self.step += 1;

        let mut gen = self.generator.weight_generation();
        if let (Some(every), Some(port)) = (self.config.train.weight_sync_every, &self.weight_sync) {
            if every > 0 && self.step % every == 0 {
                let params = self.generator.snapshot_params()?;
                let receipt = port.sync_weights(gen, &params)?;
                gen = receipt.generation;
                let _ = self.callbacks.emit(TrainEvent::WeightSync {
                    step: self.step,
                    generation: gen,
                })?;
            }
        }

        let dmd_loss = dmd_loss_acc * inv_n;
        let anchor_loss = anchor_loss_acc * inv_n;
        let total_loss = dmd_loss + anchor_loss + self.config.gan_weight * gan_gen_loss;

        let mut metrics = MetricMap::new();
        metrics.insert("dmd/loss", total_loss);
        metrics.insert("dmd/score_matching_loss", dmd_loss);
        metrics.insert("dmd/fake_critic_loss", fake_critic_loss);
        metrics.insert("dmd/anchor_loss", anchor_loss);
        metrics.insert("dmd/gan_critic_loss", gan_critic_loss);
        metrics.insert("dmd/gan_gen_loss", gan_gen_loss);
        metrics.insert("train/grad_norm", grad_norm);
        ensure_finite_metrics("DmdTrainer::train_step", &metrics)?;

        let _ = self.callbacks.emit(TrainEvent::StepEnd {
            step: self.step,
            metrics: &metrics,
        })?;

        Ok(StepSummary {
            step: self.step,
            loss: total_loss,
            grad_norm,
            weight_generation: gen,
            metrics,
        })
    }
}
