use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_autograd::{
    Adafactor, AdafactorConfig, Lbfgs, LbfgsConfig, Lion, LionConfig, Muon, MuonConfig, NAdam,
    NAdamConfig, Optimizer, RAdam, RAdamConfig, muon_newton_schulz_5 as rust_muon_newton_schulz_5,
};
use synop_compute::DenseTensor;

use crate::{NativeTensor, compute_err, cpu_ctx};

use super::common::{optimizer_load_state_dict, optimizer_state_dict, step_optimizer};
use super::optimizers_state::NativeOptimizerStateDict;

#[napi]
pub struct NativeNAdam {
    inner: NAdam,
}

#[napi]
impl NativeNAdam {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        params: Vec<&NativeTensor>,
        lr: Option<f64>,
        beta1: Option<f64>,
        beta2: Option<f64>,
        eps: Option<f64>,
        weight_decay: Option<f64>,
        momentum_decay: Option<f64>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut refs = Vec::with_capacity(params.len());
        for p in &params {
            refs.push(p.tensor_ref()?);
        }
        let cfg = NAdamConfig {
            lr: lr.unwrap_or(2e-3) as f32,
            beta1: beta1.unwrap_or(0.9) as f32,
            beta2: beta2.unwrap_or(0.999) as f32,
            eps: eps.unwrap_or(1e-8) as f32,
            weight_decay: weight_decay.unwrap_or(0.0) as f32,
            momentum_decay: momentum_decay.unwrap_or(4e-3) as f32,
        };
        Ok(Self {
            inner: NAdam::new(ctx, &refs, cfg).map_err(compute_err)?,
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
pub struct NativeRAdam {
    inner: RAdam,
}

#[napi]
impl NativeRAdam {
    #[napi(constructor)]
    pub fn new(
        params: Vec<&NativeTensor>,
        lr: Option<f64>,
        beta1: Option<f64>,
        beta2: Option<f64>,
        eps: Option<f64>,
        weight_decay: Option<f64>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut refs = Vec::with_capacity(params.len());
        for p in &params {
            refs.push(p.tensor_ref()?);
        }
        let cfg = RAdamConfig {
            lr: lr.unwrap_or(1e-3) as f32,
            beta1: beta1.unwrap_or(0.9) as f32,
            beta2: beta2.unwrap_or(0.999) as f32,
            eps: eps.unwrap_or(1e-8) as f32,
            weight_decay: weight_decay.unwrap_or(0.0) as f32,
        };
        Ok(Self {
            inner: RAdam::new(ctx, &refs, cfg).map_err(compute_err)?,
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
pub struct NativeLion {
    inner: Lion,
}

#[napi]
impl NativeLion {
    #[napi(constructor)]
    pub fn new(
        params: Vec<&NativeTensor>,
        lr: Option<f64>,
        beta1: Option<f64>,
        beta2: Option<f64>,
        weight_decay: Option<f64>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut refs = Vec::with_capacity(params.len());
        for p in &params {
            refs.push(p.tensor_ref()?);
        }
        let cfg = LionConfig {
            lr: lr.unwrap_or(1e-4) as f32,
            beta1: beta1.unwrap_or(0.9) as f32,
            beta2: beta2.unwrap_or(0.99) as f32,
            weight_decay: weight_decay.unwrap_or(0.0) as f32,
        };
        Ok(Self {
            inner: Lion::new(ctx, &refs, cfg).map_err(compute_err)?,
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
pub struct NativeAdafactor {
    inner: Adafactor,
}

#[napi]
impl NativeAdafactor {
    #[napi(constructor)]
    pub fn new(
        params: Vec<&NativeTensor>,
        lr: Option<f64>,
        decay_rate: Option<f64>,
        eps1: Option<f64>,
        clip_threshold: Option<f64>,
        weight_decay: Option<f64>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut refs = Vec::with_capacity(params.len());
        for p in &params {
            refs.push(p.tensor_ref()?);
        }
        let cfg = AdafactorConfig {
            lr: lr.unwrap_or(1e-3) as f32,
            decay_rate: decay_rate.unwrap_or(-0.8) as f32,
            eps1: eps1.unwrap_or(1e-30) as f32,
            clip_threshold: clip_threshold.unwrap_or(1.0) as f32,
            weight_decay: weight_decay.unwrap_or(0.0) as f32,
        };
        Ok(Self {
            inner: Adafactor::new(ctx, &refs, cfg).map_err(compute_err)?,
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
    #[napi(getter)]
    pub fn state_numel(&self) -> u32 {
        self.inner.state_numel() as u32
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
pub fn autograd_muon_newton_schulz_5(
    g: Float32Array,
    rows: u32,
    cols: u32,
    steps: Option<u32>,
    eps: Option<f64>,
) -> Result<Float32Array> {
    let r = rows as usize;
    let c = cols as usize;
    if g.len() != r * c {
        return Err(Error::new(
            Status::InvalidArg,
            "g length must equal rows * cols",
        ));
    }
    Ok(Float32Array::new(rust_muon_newton_schulz_5(
        g.as_ref(),
        r,
        c,
        steps.unwrap_or(5) as usize,
        eps.unwrap_or(1e-7) as f32,
    )))
}

#[napi]
pub struct NativeMuon {
    inner: Muon,
}

#[napi]
impl NativeMuon {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        lr: Option<f64>,
        momentum: Option<f64>,
        nesterov: Option<bool>,
        ns_steps: Option<u32>,
        weight_decay: Option<f64>,
        eps: Option<f64>,
        match_rms_scale: Option<bool>,
    ) -> Self {
        Self {
            inner: Muon::new(MuonConfig {
                lr: lr.unwrap_or(0.02) as f32,
                momentum: momentum.unwrap_or(0.95) as f32,
                nesterov: nesterov.unwrap_or(true),
                ns_steps: ns_steps.unwrap_or(5) as usize,
                weight_decay: weight_decay.unwrap_or(0.0) as f32,
                eps: eps.unwrap_or(1e-7) as f32,
                match_rms_scale: match_rms_scale.unwrap_or(true),
            }),
        }
    }

    #[napi(getter)]
    pub fn step_count(&self) -> BigInt {
        BigInt::from(self.inner.step_count())
    }

    #[napi]
    pub fn step(
        &mut self,
        params: Vec<&NativeTensor>,
        grads: Vec<&NativeTensor>,
    ) -> Result<Vec<NativeTensor>> {
        if params.len() != grads.len() {
            return Err(Error::new(
                Status::InvalidArg,
                "params and grads length mismatch",
            ));
        }
        let ctx = cpu_ctx()?;
        let mut owned: Vec<DenseTensor> = Vec::with_capacity(params.len());
        for p in &params {
            owned.push(p.tensor_ref()?.clone());
        }
        let mut g_owned: Vec<DenseTensor> = Vec::with_capacity(grads.len());
        for g in &grads {
            g_owned.push(g.tensor_ref()?.clone());
        }
        let grefs: Vec<&DenseTensor> = g_owned.iter().collect();
        {
            let mut prefs: Vec<&mut DenseTensor> = owned.iter_mut().collect();
            self.inner
                .step_params(&ctx, &mut prefs, &grefs)
                .map_err(compute_err)?;
        }
        Ok(owned.into_iter().map(NativeTensor::from_inner).collect())
    }
}

#[napi(object)]
pub struct LbfgsEvalResult {
    pub loss: f64,
    pub grad: Vec<f64>,
}

#[napi(object)]
pub struct LbfgsStepResult {
    pub x: Vec<f64>,
    pub loss: f64,
    pub grad_norm: f64,
}

#[napi]
pub struct NativeLbfgs {
    inner: Lbfgs,
}

#[napi]
impl NativeLbfgs {
    #[napi(constructor)]
    pub fn new(
        lr: Option<f64>,
        history_size: Option<u32>,
        max_line_search: Option<u32>,
        c1_armijo: Option<f64>,
        tol_grad: Option<f64>,
    ) -> Self {
        Self {
            inner: Lbfgs::new(LbfgsConfig {
                lr: lr.unwrap_or(1.0),
                history_size: history_size.unwrap_or(10) as usize,
                max_line_search: max_line_search.unwrap_or(20) as usize,
                c1_armijo: c1_armijo.unwrap_or(1e-4),
                tol_grad: tol_grad.unwrap_or(1e-6),
            }),
        }
    }

    #[napi]
    pub fn reset(&mut self) {
        self.inner.reset();
    }

    /// Runs one Armijo backtracking L-BFGS step using JS callback `evalFn(x: number[]) -> { loss, grad }`.
    #[napi]
    pub fn step_closure(&mut self, x: Vec<f64>, eval_fn: JsFunction) -> Result<LbfgsStepResult> {
        let mut x_mut = x;
        let mut js_err: Option<Error> = None;
        let (loss, grad_norm) = self.inner.step_closure(&mut x_mut, |cur| {
            if js_err.is_some() {
                return (f64::INFINITY, vec![0.0; cur.len()]);
            }
            match eval_fn.call1::<Vec<f64>, LbfgsEvalResult>(cur.to_vec()) {
                Ok(res) => (res.loss, res.grad),
                Err(e) => {
                    js_err = Some(e);
                    (f64::INFINITY, vec![0.0; cur.len()])
                }
            }
        });
        if let Some(e) = js_err {
            return Err(e);
        }
        Ok(LbfgsStepResult {
            x: x_mut,
            loss,
            grad_norm,
        })
    }
}
