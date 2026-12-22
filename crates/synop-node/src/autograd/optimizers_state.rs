use std::collections::HashMap;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_autograd::{
    Adadelta, AdadeltaConfig, Adagrad, AdagradConfig, Adam, AdamConfig, AdamW, AdamWConfig,
    Optimizer, OptimizerStateDict, ParamGroup, Rmsprop, RmspropConfig, Sgd, SgdConfig,
};

use crate::{NativeTensor, compute_err, cpu_ctx};

use super::common::{optimizer_load_state_dict, optimizer_state_dict, step_optimizer};

// ParamGroup, OptimizerStateDict & Complete 12-Optimizer Suite
// ============================================================================

/// Per-parameter-group LR / weight-decay specification (`synop_autograd::ParamGroup`).
#[napi]
pub struct NativeParamGroup {
    pub(crate) inner: ParamGroup,
}

#[napi]
impl NativeParamGroup {
    #[napi(constructor)]
    pub fn new(param_indices: Vec<u32>, lr: f64, weight_decay: Option<f64>) -> Self {
        Self {
            inner: ParamGroup {
                param_indices: param_indices.into_iter().map(|i| i as usize).collect(),
                lr: lr as f32,
                weight_decay: weight_decay.unwrap_or(0.0) as f32,
            },
        }
    }

    #[napi(getter)]
    pub fn param_indices(&self) -> Vec<u32> {
        self.inner.param_indices.iter().map(|&i| i as u32).collect()
    }

    #[napi(getter)]
    pub fn lr(&self) -> f64 {
        self.inner.lr as f64
    }

    #[napi(getter)]
    pub fn weight_decay(&self) -> f64 {
        self.inner.weight_decay as f64
    }
}

#[napi(object)]
pub struct OptimizerStateTensorEntry {
    pub key: String,
    pub shape: Vec<i64>,
    pub values: Float32Array,
}

/// Serializable optimizer state dictionary (`synop_autograd::OptimizerStateDict`).
#[napi]
pub struct NativeOptimizerStateDict {
    pub(crate) inner: OptimizerStateDict,
}

#[napi]
impl NativeOptimizerStateDict {
    #[napi(constructor)]
    pub fn new(optimizer_type: String, step_count: Option<u32>) -> Self {
        Self {
            inner: OptimizerStateDict {
                optimizer_type,
                step_count: step_count.unwrap_or(0),
                tensors: HashMap::new(),
            },
        }
    }

    #[napi(getter)]
    pub fn optimizer_type(&self) -> String {
        self.inner.optimizer_type.clone()
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.inner.step_count
    }

    #[napi]
    pub fn tensor_keys(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.inner.tensors.keys().cloned().collect();
        keys.sort();
        keys
    }

    #[napi]
    pub fn tensor_entries(&self) -> Vec<OptimizerStateTensorEntry> {
        let mut keys: Vec<&String> = self.inner.tensors.keys().collect();
        keys.sort();
        keys.into_iter()
            .filter_map(|k| {
                self.inner.tensors.get(k).map(|(shape, vals)| OptimizerStateTensorEntry {
                    key: k.clone(),
                    shape: shape.clone(),
                    values: Float32Array::new(vals.clone()),
                })
            })
            .collect()
    }

    #[napi]
    pub fn insert_tensor(&mut self, key: String, shape: Vec<i64>, values: Float32Array) {
        self.inner.tensors.insert(key, (shape, values.to_vec()));
    }
}

#[napi]
pub struct NativeAdamW {
    pub(super) inner: AdamW,
}

#[napi]
impl NativeAdamW {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        params: Vec<&NativeTensor>,
        lr: Option<f64>,
        beta1: Option<f64>,
        beta2: Option<f64>,
        eps: Option<f64>,
        weight_decay: Option<f64>,
        amsgrad: Option<bool>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut refs = Vec::with_capacity(params.len());
        for p in &params {
            refs.push(p.tensor_ref()?);
        }
        let cfg = AdamWConfig {
            lr: lr.unwrap_or(1e-3) as f32,
            beta1: beta1.unwrap_or(0.9) as f32,
            beta2: beta2.unwrap_or(0.999) as f32,
            eps: eps.unwrap_or(1e-8) as f32,
            weight_decay: weight_decay.unwrap_or(0.01) as f32,
        };
        let inner = AdamW::new_ex(ctx, &refs, cfg, amsgrad.unwrap_or(false), Vec::new())
            .map_err(compute_err)?;
        Ok(Self { inner })
    }

    #[napi(factory)]
    #[allow(clippy::too_many_arguments)]
    pub fn with_param_groups(
        params: Vec<&NativeTensor>,
        param_groups: Vec<&NativeParamGroup>,
        lr: Option<f64>,
        beta1: Option<f64>,
        beta2: Option<f64>,
        eps: Option<f64>,
        weight_decay: Option<f64>,
        amsgrad: Option<bool>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut refs = Vec::with_capacity(params.len());
        for p in &params {
            refs.push(p.tensor_ref()?);
        }
        let groups: Vec<ParamGroup> = param_groups.into_iter().map(|g| g.inner.clone()).collect();
        let cfg = AdamWConfig {
            lr: lr.unwrap_or(1e-3) as f32,
            beta1: beta1.unwrap_or(0.9) as f32,
            beta2: beta2.unwrap_or(0.999) as f32,
            eps: eps.unwrap_or(1e-8) as f32,
            weight_decay: weight_decay.unwrap_or(0.01) as f32,
        };
        let inner = AdamW::new_ex(ctx, &refs, cfg, amsgrad.unwrap_or(false), groups)
            .map_err(compute_err)?;
        Ok(Self { inner })
    }

    #[napi(getter)]
    pub fn lr(&self) -> f64 {
        self.inner.lr() as f64
    }
    #[napi]
    pub fn set_lr(&mut self, lr: f64) {
        self.inner.set_lr(lr as f32);
    }
    #[napi]
    pub fn set_group_lr(&mut self, group_idx: u32, lr: f64) {
        self.inner.set_group_lr(group_idx as usize, lr as f32);
    }
    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.inner.step_count()
    }
    #[napi]
    pub fn state_dict(&self) -> Result<NativeOptimizerStateDict> {
        optimizer_state_dict(&self.inner)
    }
    #[napi]
    pub fn load_state_dict(&mut self, state: &NativeOptimizerStateDict) -> Result<()> {
        optimizer_load_state_dict(&mut self.inner, state)
    }
    #[napi]
    pub fn step(
        &mut self,
        params: Vec<&NativeTensor>,
        grads: Vec<&NativeTensor>,
    ) -> Result<Vec<NativeTensor>> {
        step_optimizer(&mut self.inner, params, grads)
    }
}

#[napi]
pub struct NativeAdam {
    inner: Adam,
}

#[napi]
impl NativeAdam {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        params: Vec<&NativeTensor>,
        lr: Option<f64>,
        beta1: Option<f64>,
        beta2: Option<f64>,
        eps: Option<f64>,
        weight_decay: Option<f64>,
        amsgrad: Option<bool>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut refs = Vec::with_capacity(params.len());
        for p in &params {
            refs.push(p.tensor_ref()?);
        }
        let cfg = AdamConfig {
            lr: lr.unwrap_or(1e-3) as f32,
            beta1: beta1.unwrap_or(0.9) as f32,
            beta2: beta2.unwrap_or(0.999) as f32,
            eps: eps.unwrap_or(1e-8) as f32,
            weight_decay: weight_decay.unwrap_or(0.0) as f32,
            amsgrad: amsgrad.unwrap_or(false),
        };
        Ok(Self {
            inner: Adam::new(ctx, &refs, cfg).map_err(compute_err)?,
        })
    }
    #[napi(getter)]
    pub fn lr(&self) -> f64 {
        self.inner.lr() as f64
    }
    #[napi]
    pub fn set_lr(&mut self, lr: f64) {
        self.inner.set_lr(lr as f32);
    }
    #[napi]
    pub fn state_dict(&self) -> Result<NativeOptimizerStateDict> {
        optimizer_state_dict(&self.inner)
    }
    #[napi]
    pub fn load_state_dict(&mut self, state: &NativeOptimizerStateDict) -> Result<()> {
        optimizer_load_state_dict(&mut self.inner, state)
    }
    #[napi]
    pub fn step(
        &mut self,
        params: Vec<&NativeTensor>,
        grads: Vec<&NativeTensor>,
    ) -> Result<Vec<NativeTensor>> {
        step_optimizer(&mut self.inner, params, grads)
    }
}

#[napi]
pub struct NativeSgd {
    inner: Sgd,
}

#[napi]
impl NativeSgd {
    #[napi(constructor)]
    pub fn new(
        params: Vec<&NativeTensor>,
        lr: Option<f64>,
        momentum: Option<f64>,
        weight_decay: Option<f64>,
        nesterov: Option<bool>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut refs = Vec::with_capacity(params.len());
        for p in &params {
            refs.push(p.tensor_ref()?);
        }
        let cfg = SgdConfig {
            lr: lr.unwrap_or(1e-2) as f32,
            momentum: momentum.unwrap_or(0.9) as f32,
            weight_decay: weight_decay.unwrap_or(0.0) as f32,
            nesterov: nesterov.unwrap_or(false),
        };
        Ok(Self {
            inner: Sgd::new(ctx, &refs, cfg).map_err(compute_err)?,
        })
    }
    #[napi(getter)]
    pub fn lr(&self) -> f64 {
        self.inner.lr() as f64
    }
    #[napi]
    pub fn set_lr(&mut self, lr: f64) {
        self.inner.set_lr(lr as f32);
    }
    #[napi]
    pub fn state_dict(&self) -> Result<NativeOptimizerStateDict> {
        optimizer_state_dict(&self.inner)
    }
    #[napi]
    pub fn load_state_dict(&mut self, state: &NativeOptimizerStateDict) -> Result<()> {
        optimizer_load_state_dict(&mut self.inner, state)
    }
    #[napi]
    pub fn step(
        &mut self,
        params: Vec<&NativeTensor>,
        grads: Vec<&NativeTensor>,
    ) -> Result<Vec<NativeTensor>> {
        step_optimizer(&mut self.inner, params, grads)
    }
}

#[napi]
pub struct NativeRmsprop {
    inner: Rmsprop,
}

#[napi]
impl NativeRmsprop {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        params: Vec<&NativeTensor>,
        lr: Option<f64>,
        alpha: Option<f64>,
        eps: Option<f64>,
        weight_decay: Option<f64>,
        momentum: Option<f64>,
        centered: Option<bool>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut refs = Vec::with_capacity(params.len());
        for p in &params {
            refs.push(p.tensor_ref()?);
        }
        let cfg = RmspropConfig {
            lr: lr.unwrap_or(1e-2) as f32,
            alpha: alpha.unwrap_or(0.99) as f32,
            eps: eps.unwrap_or(1e-8) as f32,
            weight_decay: weight_decay.unwrap_or(0.0) as f32,
            momentum: momentum.unwrap_or(0.0) as f32,
            centered: centered.unwrap_or(false),
        };
        Ok(Self {
            inner: Rmsprop::new(ctx, &refs, cfg).map_err(compute_err)?,
        })
    }
    #[napi(getter)]
    pub fn lr(&self) -> f64 {
        self.inner.lr() as f64
    }
    #[napi]
    pub fn set_lr(&mut self, lr: f64) {
        self.inner.set_lr(lr as f32);
    }
    #[napi]
    pub fn state_dict(&self) -> Result<NativeOptimizerStateDict> {
        optimizer_state_dict(&self.inner)
    }
    #[napi]
    pub fn load_state_dict(&mut self, state: &NativeOptimizerStateDict) -> Result<()> {
        optimizer_load_state_dict(&mut self.inner, state)
    }
    #[napi]
    pub fn step(
        &mut self,
        params: Vec<&NativeTensor>,
        grads: Vec<&NativeTensor>,
    ) -> Result<Vec<NativeTensor>> {
        step_optimizer(&mut self.inner, params, grads)
    }
}

#[napi]
pub struct NativeAdagrad {
    inner: Adagrad,
}

#[napi]
impl NativeAdagrad {
    #[napi(constructor)]
    pub fn new(
        params: Vec<&NativeTensor>,
        lr: Option<f64>,
        lr_decay: Option<f64>,
        weight_decay: Option<f64>,
        eps: Option<f64>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut refs = Vec::with_capacity(params.len());
        for p in &params {
            refs.push(p.tensor_ref()?);
        }
        let cfg = AdagradConfig {
            lr: lr.unwrap_or(1e-2) as f32,
            lr_decay: lr_decay.unwrap_or(0.0) as f32,
            weight_decay: weight_decay.unwrap_or(0.0) as f32,
            eps: eps.unwrap_or(1e-10) as f32,
        };
        Ok(Self {
            inner: Adagrad::new(ctx, &refs, cfg).map_err(compute_err)?,
        })
    }
    #[napi(getter)]
    pub fn lr(&self) -> f64 {
        self.inner.lr() as f64
    }
    #[napi]
    pub fn set_lr(&mut self, lr: f64) {
        self.inner.set_lr(lr as f32);
    }
    #[napi]
    pub fn state_dict(&self) -> Result<NativeOptimizerStateDict> {
        optimizer_state_dict(&self.inner)
    }
    #[napi]
    pub fn load_state_dict(&mut self, state: &NativeOptimizerStateDict) -> Result<()> {
        optimizer_load_state_dict(&mut self.inner, state)
    }
    #[napi]
    pub fn step(
        &mut self,
        params: Vec<&NativeTensor>,
        grads: Vec<&NativeTensor>,
    ) -> Result<Vec<NativeTensor>> {
        step_optimizer(&mut self.inner, params, grads)
    }
}

#[napi]
pub struct NativeAdadelta {
    inner: Adadelta,
}

#[napi]
impl NativeAdadelta {
    #[napi(constructor)]
    pub fn new(
        params: Vec<&NativeTensor>,
        lr: Option<f64>,
        rho: Option<f64>,
        eps: Option<f64>,
        weight_decay: Option<f64>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut refs = Vec::with_capacity(params.len());
        for p in &params {
            refs.push(p.tensor_ref()?);
        }
        let cfg = AdadeltaConfig {
            lr: lr.unwrap_or(1.0) as f32,
            rho: rho.unwrap_or(0.9) as f32,
            eps: eps.unwrap_or(1e-6) as f32,
            weight_decay: weight_decay.unwrap_or(0.0) as f32,
        };
        Ok(Self {
            inner: Adadelta::new(ctx, &refs, cfg).map_err(compute_err)?,
        })
    }
    #[napi(getter)]
    pub fn lr(&self) -> f64 {
        self.inner.lr() as f64
    }
    #[napi]
    pub fn set_lr(&mut self, lr: f64) {
        self.inner.set_lr(lr as f32);
    }
    #[napi]
    pub fn state_dict(&self) -> Result<NativeOptimizerStateDict> {
        optimizer_state_dict(&self.inner)
    }
    #[napi]
    pub fn load_state_dict(&mut self, state: &NativeOptimizerStateDict) -> Result<()> {
        optimizer_load_state_dict(&mut self.inner, state)
    }
    #[napi]
    pub fn step(
        &mut self,
        params: Vec<&NativeTensor>,
        grads: Vec<&NativeTensor>,
    ) -> Result<Vec<NativeTensor>> {
        step_optimizer(&mut self.inner, params, grads)
    }
}
