use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_math::{
    CosineAnnealingWarmRestarts, CosineWarmupScheduler, ExponentialLR, GradAccumulator,
    GradScaler, LinearLR, LrScheduler, MultiStepLR, OneCycleLR, PolynomialLR, ReduceLROnPlateau,
    StepLR, clip_grad_norm_ as rust_clip_grad_norm,
};
use synop_compute::DenseTensor;

use crate::{NativeTensor, compute_err, cpu_ctx};

use super::optimizers_state::NativeAdamW;

// ============================================================================
// GradScaler, GradAccumulator, clip_grad_norm
// ============================================================================

#[napi]
pub struct NativeClipGradNormResult {
    total_norm: f64,
    grads: Vec<DenseTensor>,
}

#[napi]
impl NativeClipGradNormResult {
    #[napi(getter)]
    pub fn total_norm(&self) -> f64 {
        self.total_norm
    }
    #[napi]
    pub fn grads(&self) -> Vec<NativeTensor> {
        self.grads
            .iter()
            .cloned()
            .map(NativeTensor::from_inner)
            .collect()
    }
}

#[napi]
pub fn autograd_clip_grad_norm(
    grads: Vec<&NativeTensor>,
    max_norm: f64,
) -> Result<NativeClipGradNormResult> {
    let ctx = cpu_ctx()?;
    let mut owned: Vec<DenseTensor> = Vec::with_capacity(grads.len());
    for g in &grads {
        owned.push(g.tensor_ref()?.clone());
    }
    let total_norm = rust_clip_grad_norm(&ctx, &mut owned, max_norm as f32).map_err(compute_err)?;
    Ok(NativeClipGradNormResult {
        total_norm: total_norm as f64,
        grads: owned,
    })
}

#[napi]
pub struct NativeGradScaler {
    inner: GradScaler,
}

#[napi]
impl NativeGradScaler {
    #[napi(constructor)]
    pub fn new(
        init_scale: Option<f64>,
        growth_factor: Option<f64>,
        backoff_factor: Option<f64>,
        growth_interval: Option<u32>,
    ) -> Self {
        Self {
            inner: GradScaler::new(
                init_scale.unwrap_or(65536.0) as f32,
                growth_factor.unwrap_or(2.0) as f32,
                backoff_factor.unwrap_or(0.5) as f32,
                growth_interval.unwrap_or(2000) as usize,
            ),
        }
    }

    #[napi(getter)]
    pub fn scale(&self) -> f64 {
        self.inner.scale as f64
    }

    #[napi(getter)]
    pub fn skipped_steps(&self) -> u32 {
        self.inner.skipped_steps as u32
    }

    #[napi]
    pub fn scale_grads(&self, grads: Vec<&NativeTensor>) -> Result<Vec<NativeTensor>> {
        let ctx = cpu_ctx()?;
        let mut owned: Vec<DenseTensor> = Vec::with_capacity(grads.len());
        for g in &grads {
            owned.push(g.tensor_ref()?.clone());
        }
        self.inner
            .scale_grads_inplace(&ctx, &mut owned)
            .map_err(compute_err)?;
        Ok(owned.into_iter().map(NativeTensor::from_inner).collect())
    }

 /// Unscales `grads`, checks finiteness, applies `AdamW.step()` if finite, and updates scale.
    #[napi]
    pub fn step_adamw(
        &mut self,
        opt: &mut NativeAdamW,
        params: Vec<&NativeTensor>,
        grads: Vec<&NativeTensor>,
    ) -> Result<NativeGradScalerStepResult> {
        let ctx = cpu_ctx()?;
        let mut p_owned: Vec<DenseTensor> = Vec::with_capacity(params.len());
        for p in &params {
            p_owned.push(p.tensor_ref()?.clone());
        }
        let mut g_owned: Vec<DenseTensor> = Vec::with_capacity(grads.len());
        for g in &grads {
            g_owned.push(g.tensor_ref()?.clone());
        }
        let applied = {
            let mut prefs: Vec<&mut DenseTensor> = p_owned.iter_mut().collect();
            self.inner
                .step_and_update(&ctx, &mut opt.inner, &mut prefs, &mut g_owned)
                .map_err(compute_err)?
        };
        Ok(NativeGradScalerStepResult {
            applied,
            params: p_owned,
        })
    }
}

#[napi]
pub struct NativeGradScalerStepResult {
    applied: bool,
    params: Vec<DenseTensor>,
}

#[napi]
impl NativeGradScalerStepResult {
    #[napi(getter)]
    pub fn applied(&self) -> bool {
        self.applied
    }

    #[napi]
    pub fn params(&self) -> Vec<NativeTensor> {
        self.params
            .iter()
            .cloned()
            .map(NativeTensor::from_inner)
            .collect()
    }
}

#[napi]
pub struct NativeGradAccumulator {
    inner: GradAccumulator,
}

#[napi]
impl NativeGradAccumulator {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            inner: GradAccumulator::new(),
        }
    }

    #[napi(getter)]
    pub fn micro_steps(&self) -> u32 {
        self.inner.micro_steps() as u32
    }

    #[napi]
    pub fn add_micro_grads(&mut self, grads: Vec<&NativeTensor>) -> Result<()> {
        let ctx = cpu_ctx()?;
        let mut owned: Vec<DenseTensor> = Vec::with_capacity(grads.len());
        for g in &grads {
            owned.push(g.tensor_ref()?.clone());
        }
        self.inner
            .add_micro_grads(&ctx, owned)
            .map_err(compute_err)
    }

    #[napi]
    pub fn finish_mean(&mut self) -> Result<Vec<NativeTensor>> {
        let ctx = cpu_ctx()?;
        let out = self.inner.finish_mean(&ctx).map_err(compute_err)?;
        Ok(out.into_iter().map(NativeTensor::from_inner).collect())
    }
}

impl Default for NativeGradAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Complete 9-Scheduler Suite
// ============================================================================

#[napi]
pub fn autograd_cosine_warmup_lr(
    base_lr: f64,
    min_lr: f64,
    warmup_steps: u32,
    total_steps: u32,
    step: u32,
) -> f64 {
    let s = CosineWarmupScheduler {
        base_lr: base_lr as f32,
        min_lr: min_lr as f32,
        warmup_steps: warmup_steps as usize,
        total_steps: total_steps as usize,
    };
    s.lr_at(step as usize) as f64
}

#[napi]
pub fn autograd_step_lr(base_lr: f64, step_size: u32, gamma: f64, step: u32) -> f64 {
    StepLR {
        base_lr: base_lr as f32,
        step_size: step_size as usize,
        gamma: gamma as f32,
    }
    .lr_at(step as usize) as f64
}

#[napi]
pub fn autograd_multi_step_lr(
    base_lr: f64,
    milestones: Vec<u32>,
    gamma: f64,
    step: u32,
) -> f64 {
    MultiStepLR {
        base_lr: base_lr as f32,
        milestones: milestones.into_iter().map(|m| m as usize).collect(),
        gamma: gamma as f32,
    }
    .lr_at(step as usize) as f64
}

#[napi]
pub fn autograd_exponential_lr(base_lr: f64, gamma: f64, step: u32) -> f64 {
    ExponentialLR {
        base_lr: base_lr as f32,
        gamma: gamma as f32,
    }
    .lr_at(step as usize) as f64
}

#[napi]
pub fn autograd_linear_lr(
    base_lr: f64,
    start_factor: f64,
    end_factor: f64,
    total_iters: u32,
    step: u32,
) -> f64 {
    LinearLR {
        base_lr: base_lr as f32,
        start_factor: start_factor as f32,
        end_factor: end_factor as f32,
        total_iters: total_iters as usize,
    }
    .lr_at(step as usize) as f64
}

#[napi]
pub fn autograd_polynomial_lr(
    base_lr: f64,
    end_lr: f64,
    total_iters: u32,
    power: f64,
    step: u32,
) -> f64 {
    PolynomialLR {
        base_lr: base_lr as f32,
        end_lr: end_lr as f32,
        total_iters: total_iters as usize,
        power: power as f32,
    }
    .lr_at(step as usize) as f64
}

#[napi]
pub fn autograd_one_cycle_lr(
    max_lr: f64,
    total_steps: u32,
    pct_start: Option<f64>,
    div_factor: Option<f64>,
    final_div_factor: Option<f64>,
    step: u32,
) -> f64 {
    OneCycleLR {
        max_lr: max_lr as f32,
        total_steps: total_steps as usize,
        pct_start: pct_start.unwrap_or(0.3) as f32,
        div_factor: div_factor.unwrap_or(25.0) as f32,
        final_div_factor: final_div_factor.unwrap_or(1e4) as f32,
    }
    .lr_at(step as usize) as f64
}

#[napi]
pub fn autograd_cosine_warm_restarts_lr(
    base_lr: f64,
    t_0: u32,
    t_mult: Option<u32>,
    eta_min: Option<f64>,
    step: u32,
) -> f64 {
    CosineAnnealingWarmRestarts {
        base_lr: base_lr as f32,
        eta_min: eta_min.unwrap_or(0.0) as f32,
        t_0: t_0 as usize,
        t_mult: t_mult.unwrap_or(1) as usize,
    }
    .lr_at(step as usize) as f64
}

#[napi]
pub struct NativeReduceLrOnPlateau {
    inner: ReduceLROnPlateau,
}

#[napi]
impl NativeReduceLrOnPlateau {
    #[napi(constructor)]
    pub fn new(
        initial_lr: f64,
        factor: Option<f64>,
        patience: Option<u32>,
        min_lr: Option<f64>,
    ) -> Self {
        Self {
            inner: ReduceLROnPlateau::new(
                initial_lr as f32,
                factor.unwrap_or(0.1) as f32,
                patience.unwrap_or(10) as usize,
                min_lr.unwrap_or(0.0) as f32,
            ),
        }
    }

    #[napi(getter)]
    pub fn lr(&self) -> f64 {
        self.inner.lr as f64
    }

    #[napi]
    pub fn step_metric(&mut self, metric: f64) -> f64 {
        self.inner.step_metric(metric as f32) as f64
    }
}

#[napi]
pub struct NativeCosineWarmupScheduler {
    inner: CosineWarmupScheduler,
}

#[napi]
impl NativeCosineWarmupScheduler {
    #[napi(constructor)]
    pub fn new(base_lr: f64, min_lr: f64, warmup_steps: u32, total_steps: u32) -> Self {
        Self {
            inner: CosineWarmupScheduler {
                base_lr: base_lr as f32,
                min_lr: min_lr as f32,
                warmup_steps: warmup_steps as usize,
                total_steps: total_steps as usize,
            },
        }
    }

    #[napi]
    pub fn lr_at(&self, step: u32) -> f64 {
        self.inner.lr_at(step as usize) as f64
    }
}

#[napi]
pub struct NativeStepLR {
    inner: StepLR,
}

#[napi]
impl NativeStepLR {
    #[napi(constructor)]
    pub fn new(base_lr: f64, step_size: u32, gamma: f64) -> Self {
        Self {
            inner: StepLR {
                base_lr: base_lr as f32,
                step_size: step_size as usize,
                gamma: gamma as f32,
            },
        }
    }

    #[napi]
    pub fn lr_at(&self, step: u32) -> f64 {
        self.inner.lr_at(step as usize) as f64
    }
}

#[napi]
pub struct NativeMultiStepLR {
    inner: MultiStepLR,
}

#[napi]
impl NativeMultiStepLR {
    #[napi(constructor)]
    pub fn new(base_lr: f64, milestones: Vec<u32>, gamma: f64) -> Self {
        Self {
            inner: MultiStepLR {
                base_lr: base_lr as f32,
                milestones: milestones.into_iter().map(|m| m as usize).collect(),
                gamma: gamma as f32,
            },
        }
    }

    #[napi]
    pub fn lr_at(&self, step: u32) -> f64 {
        self.inner.lr_at(step as usize) as f64
    }
}

#[napi]
pub struct NativeExponentialLR {
    inner: ExponentialLR,
}

#[napi]
impl NativeExponentialLR {
    #[napi(constructor)]
    pub fn new(base_lr: f64, gamma: f64) -> Self {
        Self {
            inner: ExponentialLR {
                base_lr: base_lr as f32,
                gamma: gamma as f32,
            },
        }
    }

    #[napi]
    pub fn lr_at(&self, step: u32) -> f64 {
        self.inner.lr_at(step as usize) as f64
    }
}

#[napi]
pub struct NativeLinearLR {
    inner: LinearLR,
}

#[napi]
impl NativeLinearLR {
    #[napi(constructor)]
    pub fn new(
        base_lr: f64,
        start_factor: Option<f64>,
        end_factor: Option<f64>,
        total_iters: Option<u32>,
    ) -> Self {
        Self {
            inner: LinearLR {
                base_lr: base_lr as f32,
                start_factor: start_factor.unwrap_or(1.0 / 3.0) as f32,
                end_factor: end_factor.unwrap_or(1.0) as f32,
                total_iters: total_iters.unwrap_or(5) as usize,
            },
        }
    }

    #[napi]
    pub fn lr_at(&self, step: u32) -> f64 {
        self.inner.lr_at(step as usize) as f64
    }
}

#[napi]
pub struct NativePolynomialLR {
    inner: PolynomialLR,
}

#[napi]
impl NativePolynomialLR {
    #[napi(constructor)]
    pub fn new(
        base_lr: f64,
        end_lr: Option<f64>,
        total_iters: Option<u32>,
        power: Option<f64>,
    ) -> Self {
        Self {
            inner: PolynomialLR {
                base_lr: base_lr as f32,
                end_lr: end_lr.unwrap_or(0.0) as f32,
                total_iters: total_iters.unwrap_or(100) as usize,
                power: power.unwrap_or(1.0) as f32,
            },
        }
    }

    #[napi]
    pub fn lr_at(&self, step: u32) -> f64 {
        self.inner.lr_at(step as usize) as f64
    }
}

#[napi]
pub struct NativeOneCycleLR {
    inner: OneCycleLR,
}

#[napi]
impl NativeOneCycleLR {
    #[napi(constructor)]
    pub fn new(
        max_lr: f64,
        total_steps: u32,
        pct_start: Option<f64>,
        div_factor: Option<f64>,
        final_div_factor: Option<f64>,
    ) -> Self {
        Self {
            inner: OneCycleLR {
                max_lr: max_lr as f32,
                total_steps: total_steps as usize,
                pct_start: pct_start.unwrap_or(0.3) as f32,
                div_factor: div_factor.unwrap_or(25.0) as f32,
                final_div_factor: final_div_factor.unwrap_or(1e4) as f32,
            },
        }
    }

    #[napi]
    pub fn lr_at(&self, step: u32) -> f64 {
        self.inner.lr_at(step as usize) as f64
    }
}

#[napi]
pub struct NativeCosineAnnealingWarmRestarts {
    inner: CosineAnnealingWarmRestarts,
}

#[napi]
impl NativeCosineAnnealingWarmRestarts {
    #[napi(constructor)]
    pub fn new(base_lr: f64, t_0: u32, t_mult: Option<u32>, eta_min: Option<f64>) -> Self {
        Self {
            inner: CosineAnnealingWarmRestarts {
                base_lr: base_lr as f32,
                eta_min: eta_min.unwrap_or(0.0) as f32,
                t_0: t_0 as usize,
                t_mult: t_mult.unwrap_or(1) as usize,
            },
        }
    }

    #[napi]
    pub fn lr_at(&self, step: u32) -> f64 {
        self.inner.lr_at(step as usize) as f64
    }
}

#[napi]
pub struct NativeReduceLROnPlateau {
    inner: ReduceLROnPlateau,
}

#[napi]
impl NativeReduceLROnPlateau {
    #[napi(constructor)]
    pub fn new(
        initial_lr: f64,
        factor: Option<f64>,
        patience: Option<u32>,
        min_lr: Option<f64>,
    ) -> Self {
        Self {
            inner: ReduceLROnPlateau::new(
                initial_lr as f32,
                factor.unwrap_or(0.1) as f32,
                patience.unwrap_or(10) as usize,
                min_lr.unwrap_or(0.0) as f32,
            ),
        }
    }

    #[napi(getter)]
    pub fn lr(&self) -> f64 {
        self.inner.lr as f64
    }

    #[napi]
    pub fn step_metric(&mut self, metric: f64) -> f64 {
        self.inner.step_metric(metric as f32) as f64
    }
}
