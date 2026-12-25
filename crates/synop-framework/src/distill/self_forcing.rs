//! CausVid / Self-Forcing Autoregressive Causal Video Distillation (`SelfForcingVideoTrainer`).
//!
//! Eliminates train/inference exposure bias in long-horizon autoregressive video generators
//! by rolling out causal frame chunks conditioned on the **student's own prior generated chunks**
//! (KV-cache / latent context), updating the online Fake Score critic on self-rolled chunks,
//! and applying causal DMD score matching + cross-chunk boundary continuity regularization.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap, TrainConfig};
use crate::core::trainer::StepSummary;
use crate::distill::losses::{dmd_score_matching_grad, fake_score_denoising_loss, video_temporal_consistency_loss};
use crate::core::numeric::{ensure_finite_f32, ensure_finite_metrics, ensure_finite_scalar};
use crate::rl::spi::{GeneratorBackend, ScoreCriticBackend, WeightSyncPort};

/// Single autoregressive video self-forcing training item consisting of `K` causal chunks.
#[derive(Debug, Clone, PartialEq)]
pub struct SelfForcingVideoItem {
    /// Per-chunk initial Gaussian noise `[num_chunks][chunk_latent_dim]`.
    pub chunk_noises: Vec<Vec<f32>>,
    /// Per-chunk re-noising vectors for DMD score evaluation `[num_chunks][chunk_latent_dim]`.
    pub chunk_diff_noises: Vec<Vec<f32>>,
    /// Per-chunk independent Diffusion Forcing timesteps `[num_chunks]`.
    pub chunk_timesteps: Vec<f32>,
    /// Prompt / camera / action conditioning vector shared across chunks.
    pub prompt_conditioning: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SelfForcingConfig {
    pub train: TrainConfig,
    pub fake_score_lr: f64,
    pub fake_score_steps_per_gen_step: usize,
    pub normalize_dmd_grad: bool,
    /// Cross-chunk temporal continuity weight penalizing seam jumps between chunk `k-1` and `k`.
    pub boundary_continuity_weight: f64,
    /// Number of trailing chunks that receive direct DMD gradients (gradient truncation for long videos).
    pub grad_horizon_chunks: Option<usize>,
}

impl Default for SelfForcingConfig {
    fn default() -> Self {
        Self {
            train: TrainConfig::default(),
            fake_score_lr: 1e-4,
            fake_score_steps_per_gen_step: 2,
            normalize_dmd_grad: true,
            boundary_continuity_weight: 0.1,
            grad_horizon_chunks: None,
        }
    }
}

pub struct SelfForcingVideoTrainer<G: GeneratorBackend, S: ScoreCriticBackend> {
    config: SelfForcingConfig,
    generator: G,
    score_critic: S,
    weight_sync: Option<Arc<dyn WeightSyncPort>>,
    callbacks: CallbackChain,
    step: usize,
}

impl<G: GeneratorBackend, S: ScoreCriticBackend> SelfForcingVideoTrainer<G, S> {
    pub fn new(config: SelfForcingConfig, generator: G, score_critic: S) -> FrameworkResult<Self> {
        config.train.validate()?;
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

    fn build_causal_cond(prompt_cond: &[f32], prev_chunk: Option<&[f32]>) -> Vec<f32> {
        let mut cond = Vec::with_capacity(prompt_cond.len() + prev_chunk.map_or(0, <[f32]>::len));
        cond.extend_from_slice(prompt_cond);
        if let Some(prev) = prev_chunk {
            cond.extend_from_slice(prev);
        }
        cond
    }

    fn renoise(x0: &[f32], eps: &[f32], t: f32) -> FrameworkResult<Vec<f32>> {
        if x0.len() != eps.len() {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{} chunk_diff_noises", x0.len()),
                actual: format!("{}", eps.len()),
            });
        }
        ensure_finite_f32("SelfForcingVideoTrainer::renoise::x0", x0)?;
        ensure_finite_f32("SelfForcingVideoTrainer::renoise::eps", eps)?;
        let t = ensure_finite_scalar("SelfForcingVideoTrainer::renoise::t", t)?
            .clamp(1e-4, 1.0 - 1e-4);
        let out: Vec<f32> = x0
            .iter()
            .zip(eps.iter())
            .map(|(&x, &e)| (1.0 - t) * x + t * e)
            .collect();
        ensure_finite_f32("SelfForcingVideoTrainer::renoise::out", &out)?;
        Ok(out)
    }

    /// Executes one Self-Forcing causal video distillation step:
    /// autoregressive student self-rollout -> online Fake Score critic update ->
    /// causal chunk DMD + cross-chunk boundary continuity gradient update.
    pub fn train_step(&mut self, batch: &[SelfForcingVideoItem]) -> FrameworkResult<StepSummary> {
        if batch.is_empty() {
            return Err(FrameworkError::EmptyBatch("SelfForcingVideoTrainer::train_step"));
        }

        let mut all_noises = Vec::new();
        let mut all_conds = Vec::new();
        let mut all_gen_ts = Vec::new();
        let mut all_score_ts = Vec::new();
        let mut all_fake_clean = Vec::new();
        let mut all_fake_noisy = Vec::new();
        let mut chunk_grad_enabled = Vec::new();
        let mut boundary_loss_acc = 0.0;
        let mut boundary_grad_offsets: Vec<Vec<f32>> = Vec::new();

        // 1. Autoregressive self-forcing rollout per video item
        for item in batch {
            let k = item.chunk_noises.len();
            if k == 0 || item.chunk_diff_noises.len() != k || item.chunk_timesteps.len() != k {
                return Err(FrameworkError::ShapeMismatch {
                    expected: format!("equal non-zero chunk arrays (chunks={k})"),
                    actual: format!(
                        "diff_noises={}, timesteps={}",
                        item.chunk_diff_noises.len(),
                        item.chunk_timesteps.len()
                    ),
                });
            }
            let grad_start = self
                .config
                .grad_horizon_chunks
                .map_or(0, |h| k.saturating_sub(h));

            let mut generated_chunks: Vec<Vec<f32>> = Vec::with_capacity(k);
            for c_idx in 0..k {
                let prev = generated_chunks.last().map(Vec::as_slice);
                let causal_cond = Self::build_causal_cond(&item.prompt_conditioning, prev);
                let chunk_clean = self.generator.generate(
                    &item.chunk_noises[c_idx],
                    &causal_cond,
                    item.chunk_timesteps[c_idx],
                )?;
                let chunk_noisy = Self::renoise(
                    &chunk_clean,
                    &item.chunk_diff_noises[c_idx],
                    item.chunk_timesteps[c_idx],
                )?;

                // Cross-chunk continuity gradient pushing chunk k closer to previous chunk seam.
                let mut seam_g = vec![0.0f32; chunk_clean.len()];
                if let Some(prev_c) = prev {
                    if prev_c.len() == chunk_clean.len() && self.config.boundary_continuity_weight > 0.0 {
                        let scale = (2.0 * self.config.boundary_continuity_weight
                            / (chunk_clean.len().max(1) as f64)) as f32;
                        for j in 0..chunk_clean.len() {
                            seam_g[j] = scale * (chunk_clean[j] - prev_c[j]);
                        }
                    }
                }

                all_noises.push(item.chunk_noises[c_idx].clone());
                all_conds.push(causal_cond);
                all_gen_ts.push(item.chunk_timesteps[c_idx]);
                all_score_ts.push(item.chunk_timesteps[c_idx]);
                all_fake_clean.push(chunk_clean.clone());
                all_fake_noisy.push(chunk_noisy);
                chunk_grad_enabled.push(c_idx >= grad_start);
                boundary_grad_offsets.push(seam_g);
                generated_chunks.push(chunk_clean);
            }

            boundary_loss_acc += video_temporal_consistency_loss(
                &generated_chunks,
                self.config.boundary_continuity_weight,
                0.0,
            )?;
        }

        // 2. Online Fake Score Critic update over self-rolled chunks
        let total_chunks = all_fake_clean.len();
        let mut fake_critic_loss = 0.0;
        for _ in 0..self.config.fake_score_steps_per_gen_step.max(1) {
            let mut acc = 0.0;
            for i in 0..total_chunks {
                let pred = self.score_critic.predict_fake_score(
                    &all_fake_noisy[i],
                    &all_conds[i],
                    all_score_ts[i],
                )?;
                acc += fake_score_denoising_loss(&pred, &all_fake_clean[i], 1.0)?;
            }
            fake_critic_loss = acc / (total_chunks as f64);
            let _ = self.score_critic.update_fake_score(
                &all_fake_noisy,
                &all_conds,
                &all_score_ts,
                &all_fake_clean,
                self.config.fake_score_lr,
            )?;
        }

        // 3. Causal chunk DMD score-matching + boundary continuity generator update
        let inv_chunks = 1.0 / (total_chunks as f64);
        let mut dmd_loss_acc = 0.0;
        let mut gen_grads = Vec::with_capacity(total_chunks);
        for i in 0..total_chunks {
            let real_s = self.score_critic.predict_real_score(
                &all_fake_noisy[i],
                &all_conds[i],
                all_score_ts[i],
            )?;
            let fake_s = self.score_critic.predict_fake_score(
                &all_fake_noisy[i],
                &all_conds[i],
                all_score_ts[i],
            )?;
            let (l, mut g) = dmd_score_matching_grad(
                &all_fake_clean[i],
                &real_s,
                &fake_s,
                1.0,
                self.config.normalize_dmd_grad,
            )?;
            dmd_loss_acc += l;
            if chunk_grad_enabled[i] {
                for (dst, &seam) in g.iter_mut().zip(boundary_grad_offsets[i].iter()) {
                    *dst = (*dst + seam) * (inv_chunks as f32);
                }
            } else {
                g.fill(0.0);
            }
            gen_grads.push(g);
        }

        let grad_norm = self.generator.apply_generator_step(
            &all_noises,
            &all_conds,
            &all_gen_ts,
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

        let dmd_loss = dmd_loss_acc * inv_chunks;
        let boundary_loss = boundary_loss_acc / (batch.len() as f64);
        let total_loss = dmd_loss + boundary_loss;

        let mut metrics = MetricMap::new();
        metrics.insert("self_forcing/loss", total_loss);
        metrics.insert("self_forcing/dmd_loss", dmd_loss);
        metrics.insert("self_forcing/fake_critic_loss", fake_critic_loss);
        metrics.insert("self_forcing/boundary_loss", boundary_loss);
        metrics.insert("self_forcing/total_chunks", total_chunks as f64);
        metrics.insert("train/grad_norm", grad_norm);
        ensure_finite_metrics("SelfForcingVideoTrainer::train_step", &metrics)?;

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
