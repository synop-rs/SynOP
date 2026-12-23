use std::borrow::Borrow;
use std::collections::HashMap;
use std::sync::Arc;

use synop_compute::{
    ComputeContext, ComputeResult, DenseTensor, adadelta_fused_step, adafactor_step,
    adagrad_fused_step, adam_fused_step, lion_fused_step, nadam_fused_step, radam_fused_step,
    rmsprop_fused_step, sgd_fused_step,
};

use super::{
    Optimizer, OptimizerStateDict, ParamGroup, VerifiedGrads, dims_of, resolve_param_lr_wd,
    validate_finite_grads, validate_param_grad_len,
};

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

    fn step_inner<G: Borrow<DenseTensor>>(
        &mut self,
        params: &mut [&mut DenseTensor],
        grads: &[G],
    ) -> ComputeResult<()> {
        validate_param_grad_len(params.len(), grads.len(), self.states.len())?;
        self.step_count += 1;
        for i in 0..params.len() {
            let (lr, wd) = resolve_param_lr_wd(i, self.cfg.lr, self.cfg.weight_decay, &self.param_groups);
            let st = &mut self.states[i];
            adam_fused_step(
                &self.ctx,
                params[i],
                grads[i].borrow(),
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

    pub fn step(&mut self, params: &mut [&mut DenseTensor], grads: &[&DenseTensor]) -> ComputeResult<()> {
        validate_finite_grads(grads)?;
        self.step_inner(params, grads)
    }
}

impl Optimizer for AdamW {
    fn step(&mut self, params: &mut [&mut DenseTensor], grads: &[&DenseTensor]) -> ComputeResult<()> {
        AdamW::step(self, params, grads)
    }
    fn step_verified(
        &mut self,
        params: &mut [&mut DenseTensor],
        grads: VerifiedGrads<'_>,
    ) -> ComputeResult<()> {
        self.step_inner(params, grads.as_slice())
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

    fn step_inner<G: Borrow<DenseTensor>>(
        &mut self,
        params: &mut [&mut DenseTensor],
        grads: &[G],
    ) -> ComputeResult<()> {
        validate_param_grad_len(params.len(), grads.len(), self.states.len())?;
        self.step_count += 1;
        for i in 0..params.len() {
            let (lr, wd) = resolve_param_lr_wd(i, self.cfg.lr, self.cfg.weight_decay, &self.param_groups);
            let st = &mut self.states[i];
            adam_fused_step(
                &self.ctx, params[i], grads[i].borrow(), &mut st.m, &mut st.v, st.v_max.as_mut(),
                lr, self.cfg.beta1, self.cfg.beta2, self.cfg.eps, wd, false, self.step_count,
            )?;
        }
        Ok(())
    }
}

impl Optimizer for Adam {
    fn step(&mut self, params: &mut [&mut DenseTensor], grads: &[&DenseTensor]) -> ComputeResult<()> {
        validate_finite_grads(grads)?;
        self.step_inner(params, grads)
    }
    fn step_verified(
        &mut self,
        params: &mut [&mut DenseTensor],
        grads: VerifiedGrads<'_>,
    ) -> ComputeResult<()> {
        self.step_inner(params, grads.as_slice())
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
    fn step_inner<G: Borrow<DenseTensor>>(
        &mut self,
        params: &mut [&mut DenseTensor],
        grads: &[G],
    ) -> ComputeResult<()> {
        validate_param_grad_len(params.len(), grads.len(), self.velocities.len())?;
        self.step_count += 1;
        for i in 0..params.len() {
            let (lr, wd) = resolve_param_lr_wd(i, self.cfg.lr, self.cfg.weight_decay, &self.param_groups);
            sgd_fused_step(
                &self.ctx, params[i], grads[i].borrow(), &mut self.velocities[i],
                lr, self.cfg.momentum, self.dampening, wd, self.cfg.nesterov, self.step_count,
            )?;
        }
        Ok(())
    }
    pub fn step(&mut self, params: &mut [&mut DenseTensor], grads: &[&DenseTensor]) -> ComputeResult<()> {
        validate_finite_grads(grads)?;
        self.step_inner(params, grads)
    }
}

impl Optimizer for Sgd {
    fn step(&mut self, params: &mut [&mut DenseTensor], grads: &[&DenseTensor]) -> ComputeResult<()> { Sgd::step(self, params, grads) }
    fn step_verified(
        &mut self,
        params: &mut [&mut DenseTensor],
        grads: VerifiedGrads<'_>,
    ) -> ComputeResult<()> {
        self.step_inner(params, grads.as_slice())
    }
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
    fn step_inner<G: Borrow<DenseTensor>>(
        &mut self,
        params: &mut [&mut DenseTensor],
        grads: &[G],
    ) -> ComputeResult<()> {
        validate_param_grad_len(params.len(), grads.len(), self.v.len())?;
        self.step_count += 1;
        for i in 0..params.len() {
            rmsprop_fused_step(
                &self.ctx, params[i], grads[i].borrow(), &mut self.v[i], &mut self.buf[i], &mut self.g_avg[i],
                self.cfg.lr, self.cfg.alpha, self.cfg.eps, self.cfg.weight_decay, self.cfg.momentum, self.cfg.centered,
            )?;
        }
        Ok(())
    }
}
impl Optimizer for Rmsprop {
    fn step(&mut self, params: &mut [&mut DenseTensor], grads: &[&DenseTensor]) -> ComputeResult<()> {
        validate_finite_grads(grads)?;
        self.step_inner(params, grads)
    }
    fn step_verified(
        &mut self,
        params: &mut [&mut DenseTensor],
        grads: VerifiedGrads<'_>,
    ) -> ComputeResult<()> {
        self.step_inner(params, grads.as_slice())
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
    fn step_inner<G: Borrow<DenseTensor>>(
        &mut self,
        params: &mut [&mut DenseTensor],
        grads: &[G],
    ) -> ComputeResult<()> {
        validate_param_grad_len(params.len(), grads.len(), self.sum_sq.len())?;
        self.step_count += 1;
        for i in 0..params.len() {
            adagrad_fused_step(&self.ctx, params[i], grads[i].borrow(), &mut self.sum_sq[i], self.cfg.lr, self.cfg.lr_decay, self.cfg.weight_decay, self.cfg.eps, self.step_count)?;
        }
        Ok(())
    }
}
impl Optimizer for Adagrad {
    fn step(&mut self, params: &mut [&mut DenseTensor], grads: &[&DenseTensor]) -> ComputeResult<()> {
        validate_finite_grads(grads)?;
        self.step_inner(params, grads)
    }
    fn step_verified(
        &mut self,
        params: &mut [&mut DenseTensor],
        grads: VerifiedGrads<'_>,
    ) -> ComputeResult<()> {
        self.step_inner(params, grads.as_slice())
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
    fn step_inner<G: Borrow<DenseTensor>>(
        &mut self,
        params: &mut [&mut DenseTensor],
        grads: &[G],
    ) -> ComputeResult<()> {
        validate_param_grad_len(params.len(), grads.len(), self.sq_avg.len())?;
        self.step_count += 1;
        for i in 0..params.len() {
            adadelta_fused_step(&self.ctx, params[i], grads[i].borrow(), &mut self.sq_avg[i], &mut self.acc_delta[i], self.cfg.lr, self.cfg.rho, self.cfg.eps, self.cfg.weight_decay)?;
        }
        Ok(())
    }
}
impl Optimizer for Adadelta {
    fn step(&mut self, params: &mut [&mut DenseTensor], grads: &[&DenseTensor]) -> ComputeResult<()> {
        validate_finite_grads(grads)?;
        self.step_inner(params, grads)
    }
    fn step_verified(
        &mut self,
        params: &mut [&mut DenseTensor],
        grads: VerifiedGrads<'_>,
    ) -> ComputeResult<()> {
        self.step_inner(params, grads.as_slice())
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
    fn step_inner<G: Borrow<DenseTensor>>(
        &mut self,
        params: &mut [&mut DenseTensor],
        grads: &[G],
    ) -> ComputeResult<()> {
        validate_param_grad_len(params.len(), grads.len(), self.m.len())?;
        self.step_count += 1;
        let t = self.step_count as f32;
        let mu_t = self.cfg.beta1 * (1.0 - 0.5 * 0.96f32.powf(t * self.cfg.momentum_decay));
        let mu_next = self.cfg.beta1 * (1.0 - 0.5 * 0.96f32.powf((t + 1.0) * self.cfg.momentum_decay));
        self.prod_mu *= mu_t;
        let prod_next = self.prod_mu * mu_next;
        for i in 0..params.len() {
            nadam_fused_step(
                &self.ctx, params[i], grads[i].borrow(), &mut self.m[i], &mut self.v[i],
                self.cfg.lr, self.cfg.beta1, self.cfg.beta2, self.cfg.eps, self.cfg.weight_decay,
                mu_t, mu_next, self.prod_mu, prod_next, self.step_count,
            )?;
        }
        Ok(())
    }
}
impl Optimizer for NAdam {
    fn step(&mut self, params: &mut [&mut DenseTensor], grads: &[&DenseTensor]) -> ComputeResult<()> {
        validate_finite_grads(grads)?;
        self.step_inner(params, grads)
    }
    fn step_verified(
        &mut self,
        params: &mut [&mut DenseTensor],
        grads: VerifiedGrads<'_>,
    ) -> ComputeResult<()> {
        self.step_inner(params, grads.as_slice())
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
    fn step_inner<G: Borrow<DenseTensor>>(
        &mut self,
        params: &mut [&mut DenseTensor],
        grads: &[G],
    ) -> ComputeResult<()> {
        validate_param_grad_len(params.len(), grads.len(), self.m.len())?;
        self.step_count += 1;
        for i in 0..params.len() {
            radam_fused_step(
                &self.ctx, params[i], grads[i].borrow(), &mut self.m[i], &mut self.v[i],
                self.cfg.lr, self.cfg.beta1, self.cfg.beta2, self.cfg.eps, self.cfg.weight_decay, self.step_count,
            )?;
        }
        Ok(())
    }
}
impl Optimizer for RAdam {
    fn step(&mut self, params: &mut [&mut DenseTensor], grads: &[&DenseTensor]) -> ComputeResult<()> {
        validate_finite_grads(grads)?;
        self.step_inner(params, grads)
    }
    fn step_verified(
        &mut self,
        params: &mut [&mut DenseTensor],
        grads: VerifiedGrads<'_>,
    ) -> ComputeResult<()> {
        self.step_inner(params, grads.as_slice())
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
    fn step_inner<G: Borrow<DenseTensor>>(
        &mut self,
        params: &mut [&mut DenseTensor],
        grads: &[G],
    ) -> ComputeResult<()> {
        validate_param_grad_len(params.len(), grads.len(), self.m.len())?;
        self.step_count += 1;
        for i in 0..params.len() {
            lion_fused_step(&self.ctx, params[i], grads[i].borrow(), &mut self.m[i], self.cfg.lr, self.cfg.beta1, self.cfg.beta2, self.cfg.weight_decay)?;
        }
        Ok(())
    }
}
impl Optimizer for Lion {
    fn step(&mut self, params: &mut [&mut DenseTensor], grads: &[&DenseTensor]) -> ComputeResult<()> {
        validate_finite_grads(grads)?;
        self.step_inner(params, grads)
    }
    fn step_verified(
        &mut self,
        params: &mut [&mut DenseTensor],
        grads: VerifiedGrads<'_>,
    ) -> ComputeResult<()> {
        self.step_inner(params, grads.as_slice())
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

    fn step_inner<G: Borrow<DenseTensor>>(
        &mut self,
        params: &mut [&mut DenseTensor],
        grads: &[G],
    ) -> ComputeResult<()> {
        validate_param_grad_len(params.len(), grads.len(), self.v_row.len())?;
        self.step_count += 1;
        let beta2_t = 1.0f32 - (self.step_count as f32).powf(self.cfg.decay_rate);
        for i in 0..params.len() {
            adafactor_step(
                &self.ctx, params[i], grads[i].borrow(), &mut self.v_row[i], self.v_col[i].as_mut(),
                self.cfg.lr, beta2_t, self.cfg.eps1, self.cfg.clip_threshold, self.cfg.weight_decay,
            )?;
        }
        Ok(())
    }
}
impl Optimizer for Adafactor {
    fn step(&mut self, params: &mut [&mut DenseTensor], grads: &[&DenseTensor]) -> ComputeResult<()> {
        validate_finite_grads(grads)?;
        self.step_inner(params, grads)
    }
    fn step_verified(
        &mut self,
        params: &mut [&mut DenseTensor],
        grads: VerifiedGrads<'_>,
    ) -> ComputeResult<()> {
        self.step_inner(params, grads.as_slice())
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
