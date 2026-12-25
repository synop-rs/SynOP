//! Continuous-Time Consistency Model / sCM Distillation (`ScmTrainer`).
//!
//! Enforces self-consistency `G_theta(x_t, c, t) == stop_grad(G_theta(x_{t-dt}, c, t-dt))`
//! with Pseudo-Huber loss and tangent-warmup weighting for fast 1-to-2 step sampling.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap, TrainConfig};
use crate::core::trainer::StepSummary;
use crate::core::numeric::{ensure_finite_f32, ensure_finite_metrics, ensure_finite_scalar};
use crate::distill::losses::scm_consistency_loss;
use crate::rl::spi::GeneratorBackend;

#[derive(Debug, Clone, PartialEq)]
pub struct ScmBatchItem {
    /// Clean data latent `x_0`.
    pub clean_sample: Vec<f32>,
    /// Gaussian noise `eps`.
    pub noise: Vec<f32>,
    pub conditioning: Vec<f32>,
    /// Upper continuous timestep `t in (dt, 1]`.
    pub t_high: f32,
    /// Adjacent lower continuous timestep `t_low = t_high - dt`.
    pub t_low: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScmConfig {
    pub train: TrainConfig,
    /// Pseudo-Huber transition constant `c`.
    pub huber_c: f64,
    /// Linear tangent warmup steps stabilizing early continuous-time consistency training.
    pub tangent_warmup_steps: usize,
}

impl Default for ScmConfig {
    fn default() -> Self {
        Self {
            train: TrainConfig::default(),
            huber_c: 0.05,
            tangent_warmup_steps: 10,
        }
    }
}

pub struct ScmTrainer<G: GeneratorBackend> {
    config: ScmConfig,
    generator: G,
    callbacks: CallbackChain,
    step: usize,
}

impl<G: GeneratorBackend> ScmTrainer<G> {
    pub fn new(config: ScmConfig, generator: G) -> FrameworkResult<Self> {
        config.train.validate()?;
        Ok(Self {
            config,
            generator,
            callbacks: CallbackChain::new(),
            step: 0,
        })
    }

    pub fn with_callback(mut self, cb: Arc<dyn Callback>) -> Self {
        self.callbacks.push(cb);
        self
    }

    pub fn generator(&self) -> &G {
        &self.generator
    }

    /// TrigFlow spherical interpolation `x_t = cos(theta) * x_0 + sin(theta) * eps`,
    /// where `theta = (pi / 2) * t`.
    fn trigflow_state(x0: &[f32], eps: &[f32], t: f32) -> FrameworkResult<Vec<f32>> {
        if x0.len() != eps.len() {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{} noise elements", x0.len()),
                actual: format!("{}", eps.len()),
            });
        }
        ensure_finite_f32("ScmTrainer::trigflow_state::x0", x0)?;
        ensure_finite_f32("ScmTrainer::trigflow_state::eps", eps)?;
        let t = ensure_finite_scalar("ScmTrainer::trigflow_state::t", t)?;
        let theta = (t.clamp(0.0, 1.0) as f64) * std::f64::consts::FRAC_PI_2;
        let c = theta.cos() as f32;
        let s = theta.sin() as f32;
        let out: Vec<f32> = x0
            .iter()
            .zip(eps.iter())
            .map(|(&x, &e)| c * x + s * e)
            .collect();
        ensure_finite_f32("ScmTrainer::trigflow_state::out", &out)?;
        Ok(out)
    }

    pub fn train_step(&mut self, batch: &[ScmBatchItem]) -> FrameworkResult<StepSummary> {
        if batch.is_empty() {
            return Err(FrameworkError::EmptyBatch("ScmTrainer::train_step"));
        }

        let warmup = if self.config.tangent_warmup_steps == 0 {
            1.0
        } else {
            (((self.step + 1) as f64) / (self.config.tangent_warmup_steps as f64)).min(1.0)
        };

        let inv_n = 1.0 / (batch.len() as f64);
        let mut x_high_batch = Vec::with_capacity(batch.len());
        let mut conds = Vec::with_capacity(batch.len());
        let mut t_highs = Vec::with_capacity(batch.len());
        let mut grads = Vec::with_capacity(batch.len());
        let mut loss_acc = 0.0;

        for item in batch {
            let x_hi = Self::trigflow_state(&item.clean_sample, &item.noise, item.t_high)?;
            let x_lo = Self::trigflow_state(&item.clean_sample, &item.noise, item.t_low)?;
            let pred_hi = self
                .generator
                .generate(&x_hi, &item.conditioning, item.t_high)?;
            // Stop-grad boundary target: when t_low == 0, exact clean sample; else teacher/EMA self-pred.
            let target_lo = if item.t_low <= 1e-4 {
                item.clean_sample.clone()
            } else {
                self.generator
                    .generate(&x_lo, &item.conditioning, item.t_low)?
            };

            let (l, mut g) = scm_consistency_loss(&pred_hi, &target_lo, self.config.huber_c, warmup)?;
            loss_acc += l;
            for v in &mut g {
                *v *= inv_n as f32;
            }
            x_high_batch.push(x_hi);
            conds.push(item.conditioning.clone());
            t_highs.push(item.t_high);
            grads.push(g);
        }

        let mean_loss = loss_acc * inv_n;
        let grad_norm = self.generator.apply_generator_step(
            &x_high_batch,
            &conds,
            &t_highs,
            &grads,
            self.config.train.learning_rate,
            self.config.train.max_grad_norm,
        )?;
        self.step += 1;

        let mut metrics = MetricMap::new();
        metrics.insert("scm/loss", mean_loss);
        metrics.insert("scm/warmup_scale", warmup);
        metrics.insert("train/grad_norm", grad_norm);
        ensure_finite_metrics("ScmTrainer::train_step", &metrics)?;

        let _ = self.callbacks.emit(TrainEvent::StepEnd {
            step: self.step,
            metrics: &metrics,
        })?;

        Ok(StepSummary {
            step: self.step,
            loss: mean_loss,
            grad_norm,
            weight_generation: self.generator.weight_generation(),
            metrics,
        })
    }
}
