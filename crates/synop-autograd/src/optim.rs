//! Device-resident Decoupled Weight-Decay `AdamW`, global gradient norm clipping (`clip_grad_norm_`),
//! `CosineWarmupScheduler`, and micro-batch `GradAccumulator` on CPU & CUDA GPU.

use std::sync::Arc;

use synop_compute::{
    ComputeContext, ComputeResult, DenseTensor, adamw_step, add, l2_norm_sq_f32, scale_inplace_f32,
};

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

    pub const fn lr(&self) -> f32 {
        self.cfg.lr
    }

    pub fn set_lr(&mut self, lr: f32) {
        self.cfg.lr = lr;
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

/// Global L2 gradient norm clipping on device (`CPU` or `CUDA`) without full-tensor D2H copies.
/// Returns the pre-clip global L2 norm (`f32`).
pub fn clip_grad_norm_(
    ctx: &ComputeContext,
    grads: &mut [DenseTensor],
    max_norm: f32,
) -> ComputeResult<f32> {
    let mut total_sq = 0.0f64;
    for g in grads.iter() {
        total_sq += l2_norm_sq_f32(ctx, g)?;
    }
    let total_norm = total_sq.sqrt() as f32;
    if total_norm.is_finite() && total_norm > max_norm && max_norm > 0.0 {
        let clip_coef = max_norm / (total_norm + 1e-6);
        for g in grads.iter_mut() {
            scale_inplace_f32(ctx, g, clip_coef)?;
        }
    }
    Ok(total_norm)
}

/// Linear warmup followed by cosine decay learning rate schedule.
#[derive(Clone, Copy, Debug)]
pub struct CosineWarmupScheduler {
    pub base_lr: f32,
    pub min_lr: f32,
    pub warmup_steps: usize,
    pub total_steps: usize,
}

impl CosineWarmupScheduler {
    pub fn lr_at(&self, step: usize) -> f32 {
        if self.warmup_steps > 0 && step < self.warmup_steps {
            return self.base_lr * ((step + 1) as f32 / self.warmup_steps as f32);
        }
        if step >= self.total_steps {
            return self.min_lr;
        }
        let decay_steps = self.total_steps.saturating_sub(self.warmup_steps).max(1);
        let progress = ((step - self.warmup_steps) as f32 / decay_steps as f32).clamp(0.0, 1.0);
        let cosine = 0.5 * (1.0 + (core::f32::consts::PI * progress).cos());
        self.min_lr + (self.base_lr - self.min_lr) * cosine
    }
}

/// Device-resident micro-batch gradient accumulator (`sum(micro_grads) / micro_steps`).
pub struct GradAccumulator {
    accum: Vec<DenseTensor>,
    count: usize,
}

impl GradAccumulator {
    pub fn new() -> Self {
        Self {
            accum: Vec::new(),
            count: 0,
        }
    }

    pub const fn micro_steps(&self) -> usize {
        self.count
    }

    pub fn add_micro_grads(
        &mut self,
        ctx: &ComputeContext,
        micro_grads: Vec<DenseTensor>,
    ) -> ComputeResult<()> {
        if self.accum.is_empty() {
            self.accum = micro_grads;
        } else {
            assert_eq!(self.accum.len(), micro_grads.len());
            for (acc, g) in self.accum.iter_mut().zip(micro_grads.iter()) {
                *acc = add(ctx, acc, g)?;
            }
        }
        self.count += 1;
        Ok(())
    }

    /// Finalizes by dividing accumulated gradients by `micro_steps` in-place on device and resetting.
    pub fn finish_mean(&mut self, ctx: &ComputeContext) -> ComputeResult<Vec<DenseTensor>> {
        let mut out = core::mem::take(&mut self.accum);
        let c = self.count;
        self.count = 0;
        if c > 1 {
            let inv = 1.0f32 / (c as f32);
            for g in &mut out {
                scale_inplace_f32(ctx, g, inv)?;
            }
        }
        Ok(out)
    }
}

impl Default for GradAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

/// SGD with Momentum, optional Nesterov acceleration, and Weight Decay (CPU & CUDA GPU).
#[derive(Clone, Copy, Debug)]
pub struct SgdConfig {
    pub lr: f32,
    pub momentum: f32,
    pub weight_decay: f32,
    pub nesterov: bool,
}

impl Default for SgdConfig {
    fn default() -> Self {
        Self {
            lr: 1e-2,
            momentum: 0.9,
            weight_decay: 0.0,
            nesterov: false,
        }
    }
}

/// Device-resident SGD + Momentum optimizer (zero host roundtrips during `step`).
pub struct Sgd {
    ctx: Arc<ComputeContext>,
    cfg: SgdConfig,
    step_count: u32,
    velocities: Vec<DenseTensor>,
}

impl Sgd {
    pub fn new(ctx: Arc<ComputeContext>, params: &[&DenseTensor], cfg: SgdConfig) -> ComputeResult<Self> {
        let mut velocities = Vec::with_capacity(params.len());
        for p in params {
            let dims: Vec<i64> = p
                .shape()
                .as_slice()
                .iter()
                .map(|d| d.as_concrete().unwrap_or(0))
                .collect();
            velocities.push(DenseTensor::zeros_f32(&ctx, &dims)?);
        }
        Ok(Self {
            ctx,
            cfg,
            step_count: 0,
            velocities,
        })
    }

    pub fn set_lr(&mut self, lr: f32) {
        self.cfg.lr = lr;
    }

    pub fn step(
        &mut self,
        params: &mut [&mut DenseTensor],
        grads: &[&DenseTensor],
    ) -> ComputeResult<()> {
        assert_eq!(params.len(), self.velocities.len());
        assert_eq!(grads.len(), self.velocities.len());
        self.step_count += 1;
        for i in 0..params.len() {
            // Effective gradient: g_eff = g + weight_decay * p
            let g_eff = if self.cfg.weight_decay != 0.0 {
                let mut z = DenseTensor::allocate(&self.ctx, &dims_of(params[i]), params[i].dtype())?;
                synop_compute::zero_f32(&self.ctx, &mut z)?;
                let mut wd_p = add(&self.ctx, params[i], &z)?;
                scale_inplace_f32(&self.ctx, &mut wd_p, self.cfg.weight_decay)?;
                add(&self.ctx, grads[i], &wd_p)?
            } else {
                grads[i].clone()
            };

            let update = if self.cfg.momentum != 0.0 {
                if self.step_count > 1 {
                    scale_inplace_f32(&self.ctx, &mut self.velocities[i], self.cfg.momentum)?;
                    self.velocities[i] = add(&self.ctx, &self.velocities[i], &g_eff)?;
                } else {
                    let mut z = DenseTensor::allocate(&self.ctx, &dims_of(&g_eff), g_eff.dtype())?;
                    synop_compute::zero_f32(&self.ctx, &mut z)?;
                    self.velocities[i] = add(&self.ctx, &g_eff, &z)?;
                }
                if self.cfg.nesterov {
                    let mut z = DenseTensor::allocate(&self.ctx, &dims_of(&self.velocities[i]), self.velocities[i].dtype())?;
                    synop_compute::zero_f32(&self.ctx, &mut z)?;
                    let mut mv = add(&self.ctx, &self.velocities[i], &z)?;
                    scale_inplace_f32(&self.ctx, &mut mv, self.cfg.momentum)?;
                    add(&self.ctx, &g_eff, &mv)?
                } else {
                    let mut z = DenseTensor::allocate(&self.ctx, &dims_of(&self.velocities[i]), self.velocities[i].dtype())?;
                    synop_compute::zero_f32(&self.ctx, &mut z)?;
                    add(&self.ctx, &self.velocities[i], &z)?
                }
            } else {
                let mut z = DenseTensor::allocate(&self.ctx, &dims_of(&g_eff), g_eff.dtype())?;
                synop_compute::zero_f32(&self.ctx, &mut z)?;
                add(&self.ctx, &g_eff, &z)?
            };

            let mut step_delta = update;
            scale_inplace_f32(&self.ctx, &mut step_delta, -self.cfg.lr)?;
            *params[i] = add(&self.ctx, params[i], &step_delta)?;
        }
        Ok(())
    }
}

fn dims_of(t: &DenseTensor) -> Vec<i64> {
    let d = t.dims();
    (0..t.rank()).map(|i| d[i] as i64).collect()
}
