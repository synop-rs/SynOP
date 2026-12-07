//! Device-resident Decoupled Weight-Decay `AdamW` optimizer backed by fused CPU/GPU `adamw_step`.

use std::sync::Arc;

use synop_compute::{ComputeContext, ComputeResult, DenseTensor, adamw_step};

#[derive(Clone, Copy, Debug)]
pub struct AdamWConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
        }
    }
}

struct ParamMoments {
    m: DenseTensor,
    v: DenseTensor,
}

/// Fused AdamW optimizer managing device-resident `(m, v)` states across CPU or CUDA GPU.
pub struct AdamW {
    ctx: Arc<ComputeContext>,
    cfg: AdamWConfig,
    step_count: u32,
    moments: Vec<ParamMoments>,
}

impl AdamW {
    pub fn new(ctx: Arc<ComputeContext>, params: &[&DenseTensor], cfg: AdamWConfig) -> ComputeResult<Self> {
        let mut moments = Vec::with_capacity(params.len());
        for p in params {
            let dims: Vec<i64> = p
                .shape()
                .as_slice()
                .iter()
                .map(|d| d.as_concrete().unwrap_or(0))
                .collect();
            moments.push(ParamMoments {
                m: DenseTensor::zeros_f32(&ctx, &dims)?,
                v: DenseTensor::zeros_f32(&ctx, &dims)?,
            });
        }
        Ok(Self {
            ctx,
            cfg,
            step_count: 0,
            moments,
        })
    }

    pub const fn step_count(&self) -> u32 {
        self.step_count
    }

    /// Applies one fused AdamW update step in-place to every parameter tensor.
    pub fn step(
        &mut self,
        params: &mut [&mut DenseTensor],
        grads: &[&DenseTensor],
    ) -> ComputeResult<()> {
        assert_eq!(params.len(), self.moments.len());
        assert_eq!(grads.len(), self.moments.len());
        self.step_count += 1;
        for i in 0..params.len() {
            let pm = &mut self.moments[i];
            adamw_step(
                &self.ctx,
                params[i],
                grads[i],
                &mut pm.m,
                &mut pm.v,
                self.cfg.lr,
                self.cfg.beta1,
                self.cfg.beta2,
                self.cfg.eps,
                self.cfg.weight_decay,
                self.step_count,
            )?;
        }
        Ok(())
    }
}
