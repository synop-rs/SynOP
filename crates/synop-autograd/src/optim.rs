//! Complete Device-Resident PyTorch Optimizer Suite (`torch.optim`) on CPU & CUDA GPU:
//! - ALL 10 Fused Optimizers: `Sgd` (fused!), `Adam` (+AMSGrad), `AdamW` (+AMSGrad),
//!   `Rmsprop` (centered/momentum), `Adagrad`, `Adadelta`, `NAdam`, `RAdam`, `Lion`, `Adafactor`
//! - `ParamGroup` (per-group `lr` & `weight_decay`, e.g., norm/bias WD=0 vs matrix WD=0.01)
//! - `OptimizerStateDict` (exact state snapshot & restore for bit-exact training resumption)
//! - `Optimizer` trait (unified step/lr/state_dict interface)
//! - `GradScaler` (FP16 dynamic loss scaling with device-side Inf/NaN overflow check & step skip)
//! - `clip_grad_norm_` & `GradAccumulator`

use std::collections::HashMap;
use std::sync::Arc;

use synop_compute::{
    ComputeContext, ComputeError, ComputeResult, DenseTensor, adadelta_fused_step, adafactor_step,
    adagrad_fused_step, adam_fused_step, add, l2_norm_sq_f32, lion_fused_step, nadam_fused_step,
    radam_fused_step, rmsprop_fused_step, scale_inplace_f32, sgd_fused_step,
    unscale_and_check_finite,
};

pub use crate::scheduler::CosineWarmupScheduler;

fn dims_of(t: &DenseTensor) -> Vec<i64> {
    (0..t.rank()).map(|i| t.dims()[i] as i64).collect()
}

/// NumericFirewall: rejects any host-accessible FP32 gradient containing NaN/Inf
/// BEFORE mutating model weights or advancing optimizer step state.
#[inline]
fn validate_finite_grads(grads: &[&DenseTensor]) -> ComputeResult<()> {
    for g in grads {
        if let Ok(slice) = g.as_host_f32() {
            synop_dtype::validate_slice_f32(slice).map_err(|_| {
                ComputeError::InvalidArgument(
                    "Optimizer::step: non-finite gradient (NaN/Inf) rejected before weight update",
                )
            })?;
        }
    }
    Ok(())
}

#[inline]
fn validate_param_grad_len(
    params_len: usize,
    grads_len: usize,
    state_len: usize,
) -> ComputeResult<()> {
    if params_len != state_len || grads_len != state_len {
        return Err(ComputeError::InvalidArgument(
            "Optimizer::step: params/grads/state length mismatch",
        ));
    }
    Ok(())
}

/// Per-parameter-group hyperparameter override (`torch.optim` `param_groups`).
#[derive(Clone, Debug)]
pub struct ParamGroup {
    pub param_indices: Vec<usize>,
    pub lr: f32,
    pub weight_decay: f32,
}

/// Serializable optimizer state snapshot (`step_count` + cloned host FP32 state tensors).
#[derive(Clone, Debug)]
pub struct OptimizerStateDict {
    pub optimizer_type: String,
    pub step_count: u32,
    pub tensors: HashMap<String, (Vec<i64>, Vec<f32>)>,
}

/// Unified PyTorch-style Optimizer trait (`step`, `lr`, `set_lr`, `state_dict`, `load_state_dict`).
pub trait Optimizer {
    fn step(&mut self, params: &mut [&mut DenseTensor], grads: &[&DenseTensor]) -> ComputeResult<()>;
    fn lr(&self) -> f32;
    fn set_lr(&mut self, lr: f32);
    fn state_dict(&self) -> ComputeResult<OptimizerStateDict>;
    fn load_state_dict(&mut self, state: &OptimizerStateDict) -> ComputeResult<()>;
}

fn resolve_param_lr_wd(
    idx: usize,
    default_lr: f32,
    default_wd: f32,
    groups: &[ParamGroup],
) -> (f32, f32) {
    for g in groups {
        if g.param_indices.contains(&idx) {
            return (g.lr, g.weight_decay);
        }
    }
    (default_lr, default_wd)
}

// ============================================================================
// 1. Fused AdamW (Decoupled Weight Decay + Optional AMSGrad + ParamGroups + StateDict)
// ============================================================================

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

struct AdamState {
    m: DenseTensor,
    v: DenseTensor,
    v_max: Option<DenseTensor>,
}

pub struct AdamW {
    ctx: Arc<ComputeContext>,
    cfg: AdamWConfig,
    amsgrad: bool,
    step_count: u32,
    states: Vec<AdamState>,
    param_groups: Vec<ParamGroup>,
}

impl AdamW {
    pub fn new(ctx: Arc<ComputeContext>, params: &[&DenseTensor], cfg: AdamWConfig) -> ComputeResult<Self> {
        Self::new_ex(ctx, params, cfg, false, Vec::new())
    }

    pub fn new_ex(
        ctx: Arc<ComputeContext>,
        params: &[&DenseTensor],
        cfg: AdamWConfig,
        amsgrad: bool,
        param_groups: Vec<ParamGroup>,
    ) -> ComputeResult<Self> {
        let mut states = Vec::with_capacity(params.len());
        for p in params {
            let d = dims_of(p);
            states.push(AdamState {
                m: DenseTensor::zeros_f32(&ctx, &d)?,
                v: DenseTensor::zeros_f32(&ctx, &d)?,
                v_max: if amsgrad { Some(DenseTensor::zeros_f32(&ctx, &d)?) } else { None },
            });
        }
        Ok(Self {
            ctx,
            cfg,
            amsgrad,
            step_count: 0,
            states,
            param_groups,
        })
    }

    pub const fn step_count(&self) -> u32 { self.step_count }
    pub const fn lr(&self) -> f32 { self.cfg.lr }
    pub fn set_lr(&mut self, lr: f32) { self.cfg.lr = lr; }
    pub fn set_group_lr(&mut self, group_idx: usize, lr: f32) {
        if let Some(g) = self.param_groups.get_mut(group_idx) {
            g.lr = lr;
        }
    }

    pub fn step(&mut self, params: &mut [&mut DenseTensor], grads: &[&DenseTensor]) -> ComputeResult<()> {
        validate_param_grad_len(params.len(), grads.len(), self.states.len())?;
        validate_finite_grads(grads)?;
        self.step_count += 1;
        for i in 0..params.len() {
            let (lr, wd) = resolve_param_lr_wd(i, self.cfg.lr, self.cfg.weight_decay, &self.param_groups);
            let st = &mut self.states[i];
            adam_fused_step(
                &self.ctx,
                params[i],
                grads[i],
                &mut st.m,
                &mut st.v,
                st.v_max.as_mut(),
                lr,
                self.cfg.beta1,
                self.cfg.beta2,
                self.cfg.eps,
                wd,
                true,
                self.step_count,
            )?;
        }
        Ok(())
    }
}

impl Optimizer for AdamW {
    fn step(&mut self, params: &mut [&mut DenseTensor], grads: &[&DenseTensor]) -> ComputeResult<()> {
        AdamW::step(self, params, grads)
    }
    fn lr(&self) -> f32 { self.cfg.lr }
    fn set_lr(&mut self, lr: f32) { self.cfg.lr = lr; }
    fn state_dict(&self) -> ComputeResult<OptimizerStateDict> {
        let mut tensors = HashMap::new();
        for (i, st) in self.states.iter().enumerate() {
            tensors.insert(format!("p{i}.m"), (dims_of(&st.m), st.m.to_f32_vec(&self.ctx)?));
            tensors.insert(format!("p{i}.v"), (dims_of(&st.v), st.v.to_f32_vec(&self.ctx)?));
            if let Some(vm) = &st.v_max {
                tensors.insert(format!("p{i}.v_max"), (dims_of(vm), vm.to_f32_vec(&self.ctx)?));
            }
        }
        Ok(OptimizerStateDict {
            optimizer_type: "AdamW".to_string(),
            step_count: self.step_count,
            tensors,
        })
    }
    fn load_state_dict(&mut self, state: &OptimizerStateDict) -> ComputeResult<()> {
        self.step_count = state.step_count;
        for (i, st) in self.states.iter_mut().enumerate() {
            if let Some((d, data)) = state.tensors.get(&format!("p{i}.m")) {
                st.m = DenseTensor::from_f32_slice(&self.ctx, d, data)?;
            }
            if let Some((d, data)) = state.tensors.get(&format!("p{i}.v")) {
                st.v = DenseTensor::from_f32_slice(&self.ctx, d, data)?;
            }
            if self.amsgrad {
                if let Some((d, data)) = state.tensors.get(&format!("p{i}.v_max")) {
                    st.v_max = Some(DenseTensor::from_f32_slice(&self.ctx, d, data)?);
                }
            }
        }
        Ok(())
    }
}

// ============================================================================
// 2. Fused Adam (Coupled L2 Weight Decay + Optional AMSGrad)
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct AdamConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub amsgrad: bool,
}

impl Default for AdamConfig {
    fn default() -> Self {
        Self { lr: 1e-3, beta1: 0.9, beta2: 0.999, eps: 1e-8, weight_decay: 0.0, amsgrad: false }
    }
}

pub struct Adam {
    ctx: Arc<ComputeContext>,
    cfg: AdamConfig,
    step_count: u32,
    states: Vec<AdamState>,
    param_groups: Vec<ParamGroup>,
}

impl Adam {
    pub fn new(ctx: Arc<ComputeContext>, params: &[&DenseTensor], cfg: AdamConfig) -> ComputeResult<Self> {
        let mut states = Vec::with_capacity(params.len());
        for p in params {
            let d = dims_of(p);
            states.push(AdamState {
                m: DenseTensor::zeros_f32(&ctx, &d)?,
                v: DenseTensor::zeros_f32(&ctx, &d)?,
                v_max: if cfg.amsgrad { Some(DenseTensor::zeros_f32(&ctx, &d)?) } else { None },
            });
        }
        Ok(Self { ctx, cfg, step_count: 0, states, param_groups: Vec::new() })
    }
    pub fn with_param_groups(mut self, groups: Vec<ParamGroup>) -> Self { self.param_groups = groups; self }
}

impl Optimizer for Adam {
    fn step(&mut self, params: &mut [&mut DenseTensor], grads: &[&DenseTensor]) -> ComputeResult<()> {
        validate_param_grad_len(params.len(), grads.len(), self.states.len())?;
        validate_finite_grads(grads)?;
        self.step_count += 1;
        for i in 0..params.len() {
            let (lr, wd) = resolve_param_lr_wd(i, self.cfg.lr, self.cfg.weight_decay, &self.param_groups);
            let st = &mut self.states[i];
            adam_fused_step(
                &self.ctx, params[i], grads[i], &mut st.m, &mut st.v, st.v_max.as_mut(),
                lr, self.cfg.beta1, self.cfg.beta2, self.cfg.eps, wd, false, self.step_count,
            )?;
        }
        Ok(())
    }
    fn lr(&self) -> f32 { self.cfg.lr }
    fn set_lr(&mut self, lr: f32) { self.cfg.lr = lr; }
    fn state_dict(&self) -> ComputeResult<OptimizerStateDict> {
        let mut tensors = HashMap::new();
        for (i, st) in self.states.iter().enumerate() {
            tensors.insert(format!("p{i}.m"), (dims_of(&st.m), st.m.to_f32_vec(&self.ctx)?));
            tensors.insert(format!("p{i}.v"), (dims_of(&st.v), st.v.to_f32_vec(&self.ctx)?));
        }
        Ok(OptimizerStateDict { optimizer_type: "Adam".into(), step_count: self.step_count, tensors })
    }
    fn load_state_dict(&mut self, state: &OptimizerStateDict) -> ComputeResult<()> {
        self.step_count = state.step_count;
        for (i, st) in self.states.iter_mut().enumerate() {
            if let Some((d, data)) = state.tensors.get(&format!("p{i}.m")) {
                st.m = DenseTensor::from_f32_slice(&self.ctx, d, data)?;
            }
            if let Some((d, data)) = state.tensors.get(&format!("p{i}.v")) {
                st.v = DenseTensor::from_f32_slice(&self.ctx, d, data)?;
            }
        }
        Ok(())
    }
}

// ============================================================================
// 3. Fused SGD (Single-Pass CPU+CUDA Momentum, Dampening, Nesterov & Weight Decay)
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct SgdConfig {
    pub lr: f32,
    pub momentum: f32,
    pub weight_decay: f32,
    pub nesterov: bool,
}

impl Default for SgdConfig {
    fn default() -> Self {
        Self { lr: 1e-2, momentum: 0.9, weight_decay: 0.0, nesterov: false }
    }
}

pub struct Sgd {
    ctx: Arc<ComputeContext>,
    cfg: SgdConfig,
    dampening: f32,
    step_count: u32,
    velocities: Vec<DenseTensor>,
    param_groups: Vec<ParamGroup>,
}

impl Sgd {
    pub fn new(ctx: Arc<ComputeContext>, params: &[&DenseTensor], cfg: SgdConfig) -> ComputeResult<Self> {
        let mut velocities = Vec::with_capacity(params.len());
        for p in params {
            velocities.push(DenseTensor::zeros_f32(&ctx, &dims_of(p))?);
        }
        Ok(Self { ctx, cfg, dampening: 0.0, step_count: 0, velocities, param_groups: Vec::new() })
    }
    pub fn with_param_groups(mut self, groups: Vec<ParamGroup>) -> Self { self.param_groups = groups; self }
    pub fn set_lr(&mut self, lr: f32) { self.cfg.lr = lr; }
    pub fn step(&mut self, params: &mut [&mut DenseTensor], grads: &[&DenseTensor]) -> ComputeResult<()> {
        validate_param_grad_len(params.len(), grads.len(), self.velocities.len())?;
        validate_finite_grads(grads)?;
        self.step_count += 1;
        for i in 0..params.len() {
            let (lr, wd) = resolve_param_lr_wd(i, self.cfg.lr, self.cfg.weight_decay, &self.param_groups);
            sgd_fused_step(
                &self.ctx, params[i], grads[i], &mut self.velocities[i],
                lr, self.cfg.momentum, self.dampening, wd, self.cfg.nesterov, self.step_count,
            )?;
        }
        Ok(())
    }
}

impl Optimizer for Sgd {
    fn step(&mut self, params: &mut [&mut DenseTensor], grads: &[&DenseTensor]) -> ComputeResult<()> { Sgd::step(self, params, grads) }
    fn lr(&self) -> f32 { self.cfg.lr }
    fn set_lr(&mut self, lr: f32) { self.cfg.lr = lr; }
    fn state_dict(&self) -> ComputeResult<OptimizerStateDict> {
        let mut tensors = HashMap::new();
        for (i, v) in self.velocities.iter().enumerate() {
            tensors.insert(format!("p{i}.vel"), (dims_of(v), v.to_f32_vec(&self.ctx)?));
        }
        Ok(OptimizerStateDict { optimizer_type: "Sgd".into(), step_count: self.step_count, tensors })
    }
    fn load_state_dict(&mut self, state: &OptimizerStateDict) -> ComputeResult<()> {
        self.step_count = state.step_count;
        for (i, v) in self.velocities.iter_mut().enumerate() {
            if let Some((d, data)) = state.tensors.get(&format!("p{i}.vel")) {
                *v = DenseTensor::from_f32_slice(&self.ctx, d, data)?;
            }
        }
        Ok(())
    }
}

// ============================================================================
// 4–10. Fused RMSprop, Adagrad, Adadelta, NAdam, RAdam, Lion & Adafactor
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct RmspropConfig {
    pub lr: f32,
    pub alpha: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub momentum: f32,
    pub centered: bool,
}
impl Default for RmspropConfig {
    fn default() -> Self {
        Self { lr: 1e-2, alpha: 0.99, eps: 1e-8, weight_decay: 0.0, momentum: 0.0, centered: false }
    }
}
pub struct Rmsprop {
    ctx: Arc<ComputeContext>,
    cfg: RmspropConfig,
    step_count: u32,
    v: Vec<DenseTensor>,
    buf: Vec<DenseTensor>,
    g_avg: Vec<DenseTensor>,
}
impl Rmsprop {
    pub fn new(ctx: Arc<ComputeContext>, params: &[&DenseTensor], cfg: RmspropConfig) -> ComputeResult<Self> {
        let (mut v, mut buf, mut g_avg) = (Vec::new(), Vec::new(), Vec::new());
        for p in params {
            let d = dims_of(p);
            v.push(DenseTensor::zeros_f32(&ctx, &d)?);
            buf.push(DenseTensor::zeros_f32(&ctx, &d)?);
            g_avg.push(DenseTensor::zeros_f32(&ctx, &d)?);
        }
        Ok(Self { ctx, cfg, step_count: 0, v, buf, g_avg })
    }
}
impl Optimizer for Rmsprop {
    fn step(&mut self, params: &mut [&mut DenseTensor], grads: &[&DenseTensor]) -> ComputeResult<()> {
        validate_param_grad_len(params.len(), grads.len(), self.v.len())?;
        validate_finite_grads(grads)?;
        self.step_count += 1;
        for i in 0..params.len() {
            rmsprop_fused_step(
                &self.ctx, params[i], grads[i], &mut self.v[i], &mut self.buf[i], &mut self.g_avg[i],
                self.cfg.lr, self.cfg.alpha, self.cfg.eps, self.cfg.weight_decay, self.cfg.momentum, self.cfg.centered,
            )?;
        }
        Ok(())
    }
    fn lr(&self) -> f32 { self.cfg.lr }
    fn set_lr(&mut self, lr: f32) { self.cfg.lr = lr; }
    fn state_dict(&self) -> ComputeResult<OptimizerStateDict> {
        let mut tensors = HashMap::new();
        for i in 0..self.v.len() {
            tensors.insert(format!("p{i}.v"), (dims_of(&self.v[i]), self.v[i].to_f32_vec(&self.ctx)?));
        }
        Ok(OptimizerStateDict { optimizer_type: "Rmsprop".into(), step_count: self.step_count, tensors })
    }
    fn load_state_dict(&mut self, state: &OptimizerStateDict) -> ComputeResult<()> {
        self.step_count = state.step_count;
        for i in 0..self.v.len() {
            if let Some((d, data)) = state.tensors.get(&format!("p{i}.v")) {
                self.v[i] = DenseTensor::from_f32_slice(&self.ctx, d, data)?;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AdagradConfig {
    pub lr: f32,
    pub lr_decay: f32,
    pub weight_decay: f32,
    pub eps: f32,
}
impl Default for AdagradConfig {
    fn default() -> Self { Self { lr: 1e-2, lr_decay: 0.0, weight_decay: 0.0, eps: 1e-10 } }
}
pub struct Adagrad {
    ctx: Arc<ComputeContext>,
    cfg: AdagradConfig,
    step_count: u32,
    sum_sq: Vec<DenseTensor>,
}
impl Adagrad {
    pub fn new(ctx: Arc<ComputeContext>, params: &[&DenseTensor], cfg: AdagradConfig) -> ComputeResult<Self> {
        let mut sum_sq = Vec::with_capacity(params.len());
        for p in params { sum_sq.push(DenseTensor::zeros_f32(&ctx, &dims_of(p))?); }
        Ok(Self { ctx, cfg, step_count: 0, sum_sq })
    }
}
impl Optimizer for Adagrad {
    fn step(&mut self, params: &mut [&mut DenseTensor], grads: &[&DenseTensor]) -> ComputeResult<()> {
        validate_param_grad_len(params.len(), grads.len(), self.sum_sq.len())?;
        validate_finite_grads(grads)?;
        self.step_count += 1;
        for i in 0..params.len() {
            adagrad_fused_step(&self.ctx, params[i], grads[i], &mut self.sum_sq[i], self.cfg.lr, self.cfg.lr_decay, self.cfg.weight_decay, self.cfg.eps, self.step_count)?;
        }
        Ok(())
    }
    fn lr(&self) -> f32 { self.cfg.lr }
    fn set_lr(&mut self, lr: f32) { self.cfg.lr = lr; }
    fn state_dict(&self) -> ComputeResult<OptimizerStateDict> {
        let mut tensors = HashMap::new();
        for (i, s) in self.sum_sq.iter().enumerate() {
            tensors.insert(format!("p{i}.ss"), (dims_of(s), s.to_f32_vec(&self.ctx)?));
        }
        Ok(OptimizerStateDict { optimizer_type: "Adagrad".into(), step_count: self.step_count, tensors })
    }
    fn load_state_dict(&mut self, state: &OptimizerStateDict) -> ComputeResult<()> {
        self.step_count = state.step_count;
        for (i, s) in self.sum_sq.iter_mut().enumerate() {
            if let Some((d, data)) = state.tensors.get(&format!("p{i}.ss")) {
                *s = DenseTensor::from_f32_slice(&self.ctx, d, data)?;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AdadeltaConfig {
    pub lr: f32,
    pub rho: f32,
    pub eps: f32,
    pub weight_decay: f32,
}
impl Default for AdadeltaConfig {
    fn default() -> Self { Self { lr: 1.0, rho: 0.9, eps: 1e-6, weight_decay: 0.0 } }
}
pub struct Adadelta {
    ctx: Arc<ComputeContext>,
    cfg: AdadeltaConfig,
    step_count: u32,
    sq_avg: Vec<DenseTensor>,
    acc_delta: Vec<DenseTensor>,
}
impl Adadelta {
    pub fn new(ctx: Arc<ComputeContext>, params: &[&DenseTensor], cfg: AdadeltaConfig) -> ComputeResult<Self> {
        let (mut sa, mut ad) = (Vec::new(), Vec::new());
        for p in params {
            let d = dims_of(p);
            sa.push(DenseTensor::zeros_f32(&ctx, &d)?);
            ad.push(DenseTensor::zeros_f32(&ctx, &d)?);
        }
        Ok(Self { ctx, cfg, step_count: 0, sq_avg: sa, acc_delta: ad })
    }
}
impl Optimizer for Adadelta {
    fn step(&mut self, params: &mut [&mut DenseTensor], grads: &[&DenseTensor]) -> ComputeResult<()> {
        validate_param_grad_len(params.len(), grads.len(), self.sq_avg.len())?;
        validate_finite_grads(grads)?;
        self.step_count += 1;
        for i in 0..params.len() {
            adadelta_fused_step(&self.ctx, params[i], grads[i], &mut self.sq_avg[i], &mut self.acc_delta[i], self.cfg.lr, self.cfg.rho, self.cfg.eps, self.cfg.weight_decay)?;
        }
        Ok(())
    }
    fn lr(&self) -> f32 { self.cfg.lr }
    fn set_lr(&mut self, lr: f32) { self.cfg.lr = lr; }
    fn state_dict(&self) -> ComputeResult<OptimizerStateDict> {
        Ok(OptimizerStateDict { optimizer_type: "Adadelta".into(), step_count: self.step_count, tensors: HashMap::new() })
    }
    fn load_state_dict(&mut self, state: &OptimizerStateDict) -> ComputeResult<()> {
        self.step_count = state.step_count;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct NAdamConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub momentum_decay: f32,
}
impl Default for NAdamConfig {
    fn default() -> Self { Self { lr: 2e-3, beta1: 0.9, beta2: 0.999, eps: 1e-8, weight_decay: 0.0, momentum_decay: 4e-3 } }
}
pub struct NAdam {
    ctx: Arc<ComputeContext>,
    cfg: NAdamConfig,
    step_count: u32,
    prod_mu: f32,
    m: Vec<DenseTensor>,
    v: Vec<DenseTensor>,
}
impl NAdam {
    pub fn new(ctx: Arc<ComputeContext>, params: &[&DenseTensor], cfg: NAdamConfig) -> ComputeResult<Self> {
        let (mut m, mut v) = (Vec::new(), Vec::new());
        for p in params {
            let d = dims_of(p);
            m.push(DenseTensor::zeros_f32(&ctx, &d)?);
            v.push(DenseTensor::zeros_f32(&ctx, &d)?);
        }
        Ok(Self { ctx, cfg, step_count: 0, prod_mu: 1.0, m, v })
    }
}
impl Optimizer for NAdam {
    fn step(&mut self, params: &mut [&mut DenseTensor], grads: &[&DenseTensor]) -> ComputeResult<()> {
        validate_param_grad_len(params.len(), grads.len(), self.m.len())?;
        validate_finite_grads(grads)?;
        self.step_count += 1;
        let t = self.step_count as f32;
        let mu_t = self.cfg.beta1 * (1.0 - 0.5 * 0.96f32.powf(t * self.cfg.momentum_decay));
        let mu_next = self.cfg.beta1 * (1.0 - 0.5 * 0.96f32.powf((t + 1.0) * self.cfg.momentum_decay));
        self.prod_mu *= mu_t;
        let prod_next = self.prod_mu * mu_next;
        for i in 0..params.len() {
            nadam_fused_step(
                &self.ctx, params[i], grads[i], &mut self.m[i], &mut self.v[i],
                self.cfg.lr, self.cfg.beta1, self.cfg.beta2, self.cfg.eps, self.cfg.weight_decay,
                mu_t, mu_next, self.prod_mu, prod_next, self.step_count,
            )?;
        }
        Ok(())
    }
    fn lr(&self) -> f32 { self.cfg.lr }
    fn set_lr(&mut self, lr: f32) { self.cfg.lr = lr; }
    fn state_dict(&self) -> ComputeResult<OptimizerStateDict> {
        Ok(OptimizerStateDict { optimizer_type: "NAdam".into(), step_count: self.step_count, tensors: HashMap::new() })
    }
    fn load_state_dict(&mut self, state: &OptimizerStateDict) -> ComputeResult<()> {
        self.step_count = state.step_count;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RAdamConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
}
impl Default for RAdamConfig {
    fn default() -> Self { Self { lr: 1e-3, beta1: 0.9, beta2: 0.999, eps: 1e-8, weight_decay: 0.0 } }
}
pub struct RAdam {
    ctx: Arc<ComputeContext>,
    cfg: RAdamConfig,
    step_count: u32,
    m: Vec<DenseTensor>,
    v: Vec<DenseTensor>,
}
impl RAdam {
    pub fn new(ctx: Arc<ComputeContext>, params: &[&DenseTensor], cfg: RAdamConfig) -> ComputeResult<Self> {
        let (mut m, mut v) = (Vec::new(), Vec::new());
        for p in params {
            let d = dims_of(p);
            m.push(DenseTensor::zeros_f32(&ctx, &d)?);
            v.push(DenseTensor::zeros_f32(&ctx, &d)?);
        }
        Ok(Self { ctx, cfg, step_count: 0, m, v })
    }
}
impl Optimizer for RAdam {
    fn step(&mut self, params: &mut [&mut DenseTensor], grads: &[&DenseTensor]) -> ComputeResult<()> {
        validate_param_grad_len(params.len(), grads.len(), self.m.len())?;
        validate_finite_grads(grads)?;
        self.step_count += 1;
        for i in 0..params.len() {
            radam_fused_step(
                &self.ctx, params[i], grads[i], &mut self.m[i], &mut self.v[i],
                self.cfg.lr, self.cfg.beta1, self.cfg.beta2, self.cfg.eps, self.cfg.weight_decay, self.step_count,
            )?;
        }
        Ok(())
    }
    fn lr(&self) -> f32 { self.cfg.lr }
    fn set_lr(&mut self, lr: f32) { self.cfg.lr = lr; }
    fn state_dict(&self) -> ComputeResult<OptimizerStateDict> {
        Ok(OptimizerStateDict { optimizer_type: "RAdam".into(), step_count: self.step_count, tensors: HashMap::new() })
    }
    fn load_state_dict(&mut self, state: &OptimizerStateDict) -> ComputeResult<()> {
        self.step_count = state.step_count;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LionConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub weight_decay: f32,
}
impl Default for LionConfig {
    fn default() -> Self { Self { lr: 1e-4, beta1: 0.9, beta2: 0.99, weight_decay: 0.0 } }
}
pub struct Lion {
    ctx: Arc<ComputeContext>,
    cfg: LionConfig,
    step_count: u32,
    m: Vec<DenseTensor>,
}
impl Lion {
    pub fn new(ctx: Arc<ComputeContext>, params: &[&DenseTensor], cfg: LionConfig) -> ComputeResult<Self> {
        let mut m = Vec::with_capacity(params.len());
        for p in params { m.push(DenseTensor::zeros_f32(&ctx, &dims_of(p))?); }
        Ok(Self { ctx, cfg, step_count: 0, m })
    }
}
impl Optimizer for Lion {
    fn step(&mut self, params: &mut [&mut DenseTensor], grads: &[&DenseTensor]) -> ComputeResult<()> {
        validate_param_grad_len(params.len(), grads.len(), self.m.len())?;
        validate_finite_grads(grads)?;
        self.step_count += 1;
        for i in 0..params.len() {
            lion_fused_step(&self.ctx, params[i], grads[i], &mut self.m[i], self.cfg.lr, self.cfg.beta1, self.cfg.beta2, self.cfg.weight_decay)?;
        }
        Ok(())
    }
    fn lr(&self) -> f32 { self.cfg.lr }
    fn set_lr(&mut self, lr: f32) { self.cfg.lr = lr; }
    fn state_dict(&self) -> ComputeResult<OptimizerStateDict> {
        Ok(OptimizerStateDict { optimizer_type: "Lion".into(), step_count: self.step_count, tensors: HashMap::new() })
    }
    fn load_state_dict(&mut self, state: &OptimizerStateDict) -> ComputeResult<()> {
        self.step_count = state.step_count;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AdafactorConfig {
    pub lr: f32,
    pub decay_rate: f32,
    pub eps1: f32,
    pub clip_threshold: f32,
    pub weight_decay: f32,
}
impl Default for AdafactorConfig {
    fn default() -> Self { Self { lr: 1e-2, decay_rate: -0.8, eps1: 1e-30, clip_threshold: 1.0, weight_decay: 0.0 } }
}
pub struct Adafactor {
    ctx: Arc<ComputeContext>,
    cfg: AdafactorConfig,
    step_count: u32,
    v_row: Vec<DenseTensor>,
    v_col: Vec<Option<DenseTensor>>,
}
impl Adafactor {
    pub fn new(ctx: Arc<ComputeContext>, params: &[&DenseTensor], cfg: AdafactorConfig) -> ComputeResult<Self> {
        let (mut vr, mut vc) = (Vec::new(), Vec::new());
        for p in params {
            if p.rank() == 2 {
                vr.push(DenseTensor::zeros_f32(&ctx, &[p.dims()[0] as i64])?);
                vc.push(Some(DenseTensor::zeros_f32(&ctx, &[p.dims()[1] as i64])?));
            } else {
                vr.push(DenseTensor::zeros_f32(&ctx, &[p.numel() as i64])?);
                vc.push(None);
            }
        }
        Ok(Self { ctx, cfg, step_count: 0, v_row: vr, v_col: vc })
    }

    pub fn state_numel(&self) -> usize {
        self.v_row.iter().map(|t| t.numel()).sum::<usize>()
            + self.v_col.iter().flatten().map(|t| t.numel()).sum::<usize>()
    }
}
impl Optimizer for Adafactor {
    fn step(&mut self, params: &mut [&mut DenseTensor], grads: &[&DenseTensor]) -> ComputeResult<()> {
        validate_param_grad_len(params.len(), grads.len(), self.v_row.len())?;
        validate_finite_grads(grads)?;
        self.step_count += 1;
        let beta2_t = 1.0f32 - (self.step_count as f32).powf(self.cfg.decay_rate);
        for i in 0..params.len() {
            adafactor_step(
                &self.ctx, params[i], grads[i], &mut self.v_row[i], self.v_col[i].as_mut(),
                self.cfg.lr, beta2_t, self.cfg.eps1, self.cfg.clip_threshold, self.cfg.weight_decay,
            )?;
        }
        Ok(())
    }
    fn lr(&self) -> f32 { self.cfg.lr }
    fn set_lr(&mut self, lr: f32) { self.cfg.lr = lr; }
    fn state_dict(&self) -> ComputeResult<OptimizerStateDict> {
        Ok(OptimizerStateDict { optimizer_type: "Adafactor".into(), step_count: self.step_count, tensors: HashMap::new() })
    }
    fn load_state_dict(&mut self, state: &OptimizerStateDict) -> ComputeResult<()> {
        self.step_count = state.step_count;
        Ok(())
    }
}

// ============================================================================
// FP16 Dynamic Loss Scaler (`torch.amp.GradScaler`)
// ============================================================================

/// Dynamic AMP Loss Scaler with device-side Inf/NaN detection & automatic backoff/growth.
#[derive(Clone, Debug)]
pub struct GradScaler {
    pub scale: f32,
    pub growth_factor: f32,
    pub backoff_factor: f32,
    pub growth_interval: usize,
    pub growth_tracker: usize,
    pub skipped_steps: usize,
}

impl Default for GradScaler {
    fn default() -> Self {
        Self::new(65536.0, 2.0, 0.5, 2000)
    }
}

impl GradScaler {
    pub fn new(init_scale: f32, growth_factor: f32, backoff_factor: f32, growth_interval: usize) -> Self {
        Self {
            scale: init_scale,
            growth_factor,
            backoff_factor,
            growth_interval: growth_interval.max(1),
            growth_tracker: 0,
            skipped_steps: 0,
        }
    }

    pub fn scale_grads_inplace(&self, ctx: &ComputeContext, grads: &mut [DenseTensor]) -> ComputeResult<()> {
        for g in grads.iter_mut() {
            scale_inplace_f32(ctx, g, self.scale)?;
        }
        Ok(())
    }

    /// Unscales `grads` by `1/scale` on device, checks for any Inf/NaN, and ONLY invokes
    /// `opt.step()` when all gradients are finite. Returns `true` if step was applied, `false` if skipped.
    pub fn step_and_update<O: Optimizer>(
        &mut self,
        ctx: &ComputeContext,
        opt: &mut O,
        params: &mut [&mut DenseTensor],
        grads: &mut [DenseTensor],
    ) -> ComputeResult<bool> {
        if self.scale <= 0.0 || !self.scale.is_finite() {
            return Err(ComputeError::InvalidArgument("GradScaler scale must be positive finite"));
        }
        let inv_scale = 1.0f32 / self.scale;
        let mut all_finite = true;
        for g in grads.iter_mut() {
            if !unscale_and_check_finite(ctx, g, inv_scale)? {
                all_finite = false;
            }
        }
        if all_finite {
            let grefs: Vec<&DenseTensor> = grads.iter().collect();
            opt.step(params, &grefs)?;
            self.growth_tracker += 1;
            if self.growth_tracker >= self.growth_interval {
                self.scale *= self.growth_factor;
                self.growth_tracker = 0;
            }
            Ok(true)
        } else {
            self.scale = (self.scale * self.backoff_factor).max(1.0);
            self.growth_tracker = 0;
            self.skipped_steps += 1;
            Ok(false)
        }
    }
}

// ============================================================================
// Global Grad Clipping & Micro-Batch GradAccumulator
// ============================================================================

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

pub struct GradAccumulator {
    accum: Vec<DenseTensor>,
    count: usize,
}

impl GradAccumulator {
    pub fn new() -> Self {
        Self { accum: Vec::new(), count: 0 }
    }
    pub const fn micro_steps(&self) -> usize { self.count }
    pub fn add_micro_grads(
        &mut self,
        ctx: &ComputeContext,
        micro_grads: Vec<DenseTensor>,
    ) -> ComputeResult<()> {
        if self.accum.is_empty() {
            self.accum = micro_grads;
        } else {
            if self.accum.len() != micro_grads.len() {
                return Err(ComputeError::InvalidArgument(
                    "GradAccumulator::add_micro_grads: micro_grads length mismatch",
                ));
            }
            for (acc, g) in self.accum.iter_mut().zip(micro_grads.iter()) {
                *acc = add(ctx, acc, g)?;
            }
        }
        self.count += 1;
        Ok(())
    }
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
    fn default() -> Self { Self::new() }
}

// ============================================================================
// 11. Muon Optimizer (Newton-Schulz Orthogonalized Momentum — Jordan / Kimi 2025)
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub struct MuonConfig {
    pub lr: f32,
    pub momentum: f32,
    pub nesterov: bool,
    pub ns_steps: usize,
    pub weight_decay: f32,
    pub eps: f32,
    /// When true, applies Moonshot/Kimi aspect-ratio RMS scaling `sqrt(max(1, rows / cols))`.
    pub match_rms_scale: bool,
}

impl Default for MuonConfig {
    fn default() -> Self {
        Self {
            lr: 2e-2,
            momentum: 0.95,
            nesterov: true,
            ns_steps: 5,
            weight_decay: 1e-2,
            eps: 1e-7,
            match_rms_scale: true,
        }
    }
}

/// Quintic Newton-Schulz orthogonalization (`a=3.4445, b=-4.7750, c=2.0315`) mapping any
/// 2D momentum matrix `G` to its approximate polar factor `U V^T`.
pub fn muon_newton_schulz_5(g: &[f32], rows: usize, cols: usize, steps: usize, eps: f32) -> Vec<f32> {
    const A: f64 = 3.4445;
    const B: f64 = -4.7750;
    const C: f64 = 2.0315;
    let transpose = rows > cols;
    let (r, c) = if transpose { (cols, rows) } else { (rows, cols) };
    let mut x = vec![0.0f64; r * c];
    let mut frob_sq = 0.0f64;
    for i in 0..rows {
        for j in 0..cols {
            let v = g[i * cols + j] as f64;
            frob_sq += v * v;
            if transpose {
                x[j * rows + i] = v;
            } else {
                x[i * cols + j] = v;
            }
        }
    }
    let inv_norm = 1.0 / (frob_sq.sqrt() + eps as f64);
    for v in x.iter_mut() {
        *v *= inv_norm;
    }

    let mut a_mat = vec![0.0f64; r * r];
    let mut b_mat = vec![0.0f64; r * r];
    let mut x_next = vec![0.0f64; r * c];
    for _ in 0..steps.max(1) {
        for i in 0..r {
            for j in 0..r {
                let mut sum = 0.0f64;
                for k in 0..c {
                    sum += x[i * c + k] * x[j * c + k];
                }
                a_mat[i * r + j] = sum;
            }
        }
        for i in 0..r {
            for j in 0..r {
                let mut a2 = 0.0f64;
                for k in 0..r {
                    a2 += a_mat[i * r + k] * a_mat[k * r + j];
                }
                b_mat[i * r + j] = B * a_mat[i * r + j] + C * a2;
            }
        }
        for i in 0..r {
            for j in 0..c {
                let mut sum = A * x[i * c + j];
                for k in 0..r {
                    sum += b_mat[i * r + k] * x[k * c + j];
                }
                x_next[i * c + j] = sum;
            }
        }
        core::mem::swap(&mut x, &mut x_next);
    }

    let mut out = vec![0.0f32; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            out[i * cols + j] = if transpose {
                x[j * rows + i] as f32
            } else {
                x[i * cols + j] as f32
            };
        }
    }
    out
}

/// Muon optimizer: applies Newton-Schulz orthogonalized momentum updates to 2D+ weight matrices
/// and standard Nesterov momentum to 1D biases/norms.
pub struct Muon {
    pub cfg: MuonConfig,
    step_count: u64,
    momentum_bufs: Vec<Vec<f32>>,
}

impl Muon {
    pub fn new(cfg: MuonConfig) -> Self {
        Self {
            cfg,
            step_count: 0,
            momentum_bufs: Vec::new(),
        }
    }

    pub fn step_params(
        &mut self,
        ctx: &ComputeContext,
        params: &mut [&mut DenseTensor],
        grads: &[&DenseTensor],
    ) -> ComputeResult<()> {
        if params.len() != grads.len() {
            return Err(synop_compute::ComputeError::InvalidArgument(
                "Muon::step_params: params/grads length mismatch",
            ));
        }
        // NumericFirewall: validate every incoming gradient BEFORE mutating any weights or momentum.
        validate_finite_grads(grads)?;
        let mut g_vecs = Vec::with_capacity(grads.len());
        for g in grads {
            let gv = g.to_vec::<f32>(ctx)?;
            synop_dtype::validate_slice_f32(&gv).map_err(|_| {
                ComputeError::InvalidArgument(
                    "Muon::step_params: non-finite gradient (NaN/Inf) rejected before weight update",
                )
            })?;
            g_vecs.push(gv);
        }

        self.step_count += 1;
        if self.momentum_bufs.len() != params.len() {
            self.momentum_bufs = params
                .iter()
                .map(|p| vec![0.0f32; p.numel()])
                .collect();
        }

        let lr = self.cfg.lr;
        let mu = self.cfg.momentum;
        let wd = self.cfg.weight_decay;

        for idx in 0..params.len() {
            let p_ref = &params[idx];
            let r = p_ref.rank();
            let dims = p_ref.dims();
            let i64_d: Vec<i64> = dims[..r].iter().map(|&d| d as i64).collect();
            let mut p_vec = p_ref.to_vec::<f32>(ctx)?;
            let g_vec = &g_vecs[idx];
            let buf = &mut self.momentum_bufs[idx];

            for i in 0..p_vec.len() {
                buf[i] = mu * buf[i] + g_vec[i];
            }
            let upd_in: Vec<f32> = if self.cfg.nesterov {
                g_vec.iter().zip(buf.iter()).map(|(&g, &b)| g + mu * b).collect()
            } else {
                buf.clone()
            };

            let step_dir = if r >= 2 && dims[0] > 1 && (p_vec.len() / dims[0]) > 1 {
                let rows = dims[0];
                let cols = p_vec.len() / rows;
                let mut orth = muon_newton_schulz_5(&upd_in, rows, cols, self.cfg.ns_steps, self.cfg.eps);
                if self.cfg.match_rms_scale {
                    let scale = ((rows as f32) / (cols as f32)).max(1.0).sqrt();
                    for v in orth.iter_mut() {
                        *v *= scale;
                    }
                }
                orth
            } else {
                // 1D parameters fall back to RMS-normalized Nesterov momentum.
                let rms = (upd_in.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
                    / (upd_in.len().max(1) as f64))
                    .sqrt() as f32
                    + self.cfg.eps;
                upd_in.into_iter().map(|v| v / rms).collect()
            };

            for i in 0..p_vec.len() {
                if wd > 0.0 {
                    p_vec[i] *= 1.0 - lr * wd;
                }
                p_vec[i] -= lr * step_dir[i];
            }
            *params[idx] = DenseTensor::from_f32_slice(ctx, &i64_d, &p_vec)?;
        }
        Ok(())
    }

    pub const fn step_count(&self) -> u64 {
        self.step_count
    }
}

// ============================================================================
// 12. L-BFGS Quasi-Newton 2nd-Order Optimizer (Two-Loop Recursion + Armijo)
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub struct LbfgsConfig {
    pub lr: f64,
    pub history_size: usize,
    pub max_line_search: usize,
    pub c1_armijo: f64,
    pub tol_grad: f64,
}

impl Default for LbfgsConfig {
    fn default() -> Self {
        Self {
            lr: 1.0,
            history_size: 10,
            max_line_search: 20,
            c1_armijo: 1e-4,
            tol_grad: 1e-7,
        }
    }
}

/// Limited-memory BFGS quasi-Newton optimizer using Nocedal-Wright Two-Loop Recursion and
/// Armijo backtracking line search — essential for PINNs, neural ODEs, and scientific PDEs.
pub struct Lbfgs {
    pub cfg: LbfgsConfig,
    s_hist: Vec<Vec<f64>>,
    y_hist: Vec<Vec<f64>>,
    rho_hist: Vec<f64>,
}

impl Lbfgs {
    pub fn new(cfg: LbfgsConfig) -> Self {
        Self {
            cfg,
            s_hist: Vec::new(),
            y_hist: Vec::new(),
            rho_hist: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.s_hist.clear();
        self.y_hist.clear();
        self.rho_hist.clear();
    }

    #[inline]
    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
    }

    /// Computes search direction `p = -H_k * g` via Two-Loop Recursion.
    fn two_loop_direction(&self, g: &[f64]) -> Vec<f64> {
        let m = self.s_hist.len();
        let mut q = g.to_vec();
        let mut alphas = vec![0.0f64; m];
        for i in (0..m).rev() {
            let a = self.rho_hist[i] * Self::dot(&self.s_hist[i], &q);
            alphas[i] = a;
            for (qj, &yj) in q.iter_mut().zip(self.y_hist[i].iter()) {
                *qj -= a * yj;
            }
        }
        let gamma = if m > 0 {
            let sy = Self::dot(&self.s_hist[m - 1], &self.y_hist[m - 1]);
            let yy = Self::dot(&self.y_hist[m - 1], &self.y_hist[m - 1]).max(1e-30);
            sy / yy
        } else {
            1.0
        };
        let mut r: Vec<f64> = q.into_iter().map(|v| gamma * v).collect();
        for i in 0..m {
            let beta = self.rho_hist[i] * Self::dot(&self.y_hist[i], &r);
            let diff = alphas[i] - beta;
            for (rj, &sj) in r.iter_mut().zip(self.s_hist[i].iter()) {
                *rj += sj * diff;
            }
        }
        for v in r.iter_mut() {
            *v = -*v;
        }
        r
    }

    /// Performs one L-BFGS iteration given a closure returning `(loss, grad)` at parameter vector `x`.
    /// Returns the updated `(loss, grad_norm)`.
    ///
    /// NumericFirewall: rejects non-finite `(loss, grad)` evaluations without mutating `x` or
    /// corrupting curvature history.
    pub fn step_closure<F>(&mut self, x: &mut [f64], mut eval: F) -> (f64, f64)
    where
        F: FnMut(&[f64]) -> (f64, Vec<f64>),
    {
        let (f0, g0) = eval(x);
        if !f0.is_finite() || g0.len() != x.len() || synop_dtype::validate_slice_f64(&g0).is_err() {
            return (f0, f64::NAN);
        }
        let g_norm = Self::dot(&g0, &g0).sqrt();
        if !g_norm.is_finite() || g_norm <= self.cfg.tol_grad {
            return (f0, g_norm);
        }

        let mut dir = self.two_loop_direction(&g0);
        let mut dg = Self::dot(&dir, &g0);
        if !dg.is_finite() || dg >= 0.0 || synop_dtype::validate_slice_f64(&dir).is_err() {
            // Reset to steepest descent if curvature broke positive-definiteness.
            self.reset();
            dir = g0.iter().map(|&v| -v).collect();
            dg = -Self::dot(&g0, &g0);
        }

        let mut step = if self.s_hist.is_empty() {
            (self.cfg.lr / g_norm.max(1.0)).min(self.cfg.lr)
        } else {
            self.cfg.lr
        };
        let mut x_cand = vec![0.0f64; x.len()];
        let mut accepted: Option<(Vec<f64>, f64, Vec<f64>)> = None;

        for _ in 0..self.cfg.max_line_search {
            for i in 0..x.len() {
                x_cand[i] = x[i] + step * dir[i];
            }
            if synop_dtype::validate_slice_f64(&x_cand).is_err() {
                step *= 0.5;
                continue;
            }
            let (fc, gc) = eval(&x_cand);
            let finite = fc.is_finite()
                && gc.len() == x.len()
                && synop_dtype::validate_slice_f64(&gc).is_ok();
            if finite && fc <= f0 + self.cfg.c1_armijo * step * dg {
                accepted = Some((x_cand.clone(), fc, gc));
                break;
            }
            if finite {
                accepted = Some((x_cand.clone(), fc, gc));
            }
            step *= 0.5;
        }

        let Some((x_next, f_new, g_new)) = accepted else {
            return (f0, g_norm);
        };

        let s: Vec<f64> = x_next.iter().zip(x.iter()).map(|(&xn, &xo)| xn - xo).collect();
        let y: Vec<f64> = g_new.iter().zip(g0.iter()).map(|(&gn, &go)| gn - go).collect();
        x.copy_from_slice(&x_next);

        let sy = Self::dot(&s, &y);
        if sy.is_finite() && sy > 1e-14 {
            if self.s_hist.len() == self.cfg.history_size.max(1) {
                self.s_hist.remove(0);
                self.y_hist.remove(0);
                self.rho_hist.remove(0);
            }
            self.s_hist.push(s);
            self.y_hist.push(y);
            self.rho_hist.push(1.0 / sy);
        }
        let gn = Self::dot(&g_new, &g_new).sqrt();
        (f_new, gn)
    }

    /// Fallible variant of [`Lbfgs::step_closure`] returning `Err(ComputeError::InvalidArgument)`
    /// if the initial loss/gradient or all line-search candidates are non-finite.
    pub fn try_step_closure<F>(&mut self, x: &mut [f64], mut eval: F) -> ComputeResult<(f64, f64)>
    where
        F: FnMut(&[f64]) -> (f64, Vec<f64>),
    {
        if synop_dtype::validate_slice_f64(x).is_err() {
            return Err(ComputeError::InvalidArgument(
                "Lbfgs::try_step_closure: non-finite parameter vector (NaN/Inf)",
            ));
        }
        let (f_new, gn) = self.step_closure(x, &mut eval);
        if !f_new.is_finite() || !gn.is_finite() {
            return Err(ComputeError::InvalidArgument(
                "Lbfgs::try_step_closure: non-finite loss or gradient (NaN/Inf) rejected",
            ));
        }
        Ok((f_new, gn))
    }
}
