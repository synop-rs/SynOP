//! Layer 3a (`synop-autograd`) Node-API v9 bindings:
//! - Reverse-mode `NativeTape`, `NativeTrackedTensor`, `NativeGradStore`
//! - Complete 12-Optimizer Suite (`NativeAdamW`, `NativeAdam`, `NativeSgd`, `NativeRmsprop`,
//!   `NativeAdagrad`, `NativeAdadelta`, `NativeNAdam`, `NativeRAdam`, `NativeLion`,
//!   `NativeAdafactor`, `NativeMuon` + `autograd_muon_newton_schulz_5`, `NativeLbfgs`)
//! - `NativeParamGroup`, `NativeOptimizerStateDict`, `NativeGradScaler`, `NativeGradAccumulator`,
//!   `autograd_clip_grad_norm`
//! - Complete 9-Scheduler Suite (both functional helpers and classes: `NativeCosineWarmupScheduler`,
//!   `NativeStepLR`, `NativeMultiStepLR`, `NativeExponentialLR`, `NativeLinearLR`,
//!   `NativePolynomialLR`, `NativeOneCycleLR`, `NativeCosineAnnealingWarmRestarts`,
//!   `NativeReduceLrOnPlateau`, `NativeReduceLROnPlateau`)
//! - Forward-mode AD (`NativeDualTensor`, `NativeForwardDualGuard`, `autograd_jvp`,
//!   `autograd_kth_directional_derivative`, `autograd_pinn_pde_derivatives`, `autograd_hvp`,
//!   `autograd_hvp_quadratic`)
//! - Implicit / Scientific AD (`NativeImplicitIftSolver`, `NativeNeuralOdeAdjoint`)
//! - Runtime capability catalog (`autograd_runtime_catalog`)

use std::cell::RefCell;
use std::collections::HashMap;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_autograd::{
    clip_grad_norm_ as rust_clip_grad_norm, jvp as rust_jvp,
    kth_directional_derivative as rust_kth_directional_derivative,
    muon_newton_schulz_5 as rust_muon_newton_schulz_5,
    pinn_pde_derivatives as rust_pinn_pde_derivatives, Adadelta, AdadeltaConfig, Adafactor,
    AdafactorConfig, Adagrad, AdagradConfig, Adam, AdamConfig, AdamW, AdamWConfig,
    CosineAnnealingWarmRestarts, CosineWarmupScheduler, DiffLevelId, DualTensor, ExponentialLR,
    ForwardDualGuard, GradAccumulator, GradScaler, GradStore, HvpLinearOperator,
    ImplicitIftSolver, Lbfgs, LbfgsConfig, LinearLR, Lion, LionConfig, LrScheduler, MultiStepLR,
    Muon, MuonConfig, NAdam, NAdamConfig, NeuralOdeAdjoint, NodeId, OneCycleLR, Optimizer,
    OptimizerStateDict, ParamGroup, PolynomialLR, RAdam, RAdamConfig, ReduceLROnPlateau, Rmsprop,
    RmspropConfig, Sgd, SgdConfig, StepLR, Tape, TrackedTensor,
};
use synop_compute::{
    matmul as rust_matmul, ComputeContext, ComputeError, ComputeResult, DenseTensor, LossReduction,
};
use synop_tensor::{LinearOperator, Tensor as L2Tensor};

use crate::{compute_err, cpu_ctx, NativeTensor};

fn parse_pair_usize(v: &[u32], name: &str) -> Result<[usize; 2]> {
    if v.len() != 2 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{name} must have length 2, got {}", v.len()),
        ));
    }
    Ok([v[0] as usize, v[1] as usize])
}

fn optimizer_state_dict<O: Optimizer>(opt: &O) -> Result<NativeOptimizerStateDict> {
    Ok(NativeOptimizerStateDict {
        inner: opt.state_dict().map_err(compute_err)?,
    })
}

fn optimizer_load_state_dict<O: Optimizer>(
    opt: &mut O,
    state: &NativeOptimizerStateDict,
) -> Result<()> {
    opt.load_state_dict(&state.inner).map_err(compute_err)
}

fn matvec_dense(
    ctx: &ComputeContext,
    mat: &DenseTensor,
    vec_or_mat: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    if vec_or_mat.rank() == 1 {
        let n = vec_or_mat.dims()[0] as i64;
        let col = vec_or_mat.reshape(&[n, 1])?;
        let out = rust_matmul(ctx, mat, &col, false)?;
        let out_rows = out.dims()[0] as i64;
        out.reshape(&[out_rows])
    } else {
        rust_matmul(ctx, mat, vec_or_mat, false)
    }
}

fn invoke_dual_callback(
    func: &JsFunction,
    dual: &DualTensor,
    err_slot: &RefCell<Option<Error>>,
    err_msg: &'static str,
) -> std::result::Result<DualTensor, ComputeError> {
    if err_slot.borrow().is_some() {
        return Err(ComputeError::InvalidArgument(err_msg));
    }
    let js_dual = NativeDualTensor {
        inner: dual.clone(),
    };
    match func.call1::<NativeDualTensor, ClassInstance<NativeDualTensor>>(js_dual) {
        Ok(out) => Ok(out.inner.clone()),
        Err(e) => {
            *err_slot.borrow_mut() = Some(e);
            Err(ComputeError::InvalidArgument(err_msg))
        }
    }
}

fn parse_reduction(name: &str) -> Result<LossReduction> {
    match name.to_ascii_lowercase().as_str() {
        "mean" => Ok(LossReduction::Mean),
        "sum" => Ok(LossReduction::Sum),
        "none" => Ok(LossReduction::None),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown reduction '{other}' (expected 'mean', 'sum', 'none')"),
        )),
    }
}

fn step_optimizer<O: Optimizer>(
    opt: &mut O,
    params: Vec<&NativeTensor>,
    grads: Vec<&NativeTensor>,
) -> Result<Vec<NativeTensor>> {
    if params.len() != grads.len() {
        return Err(Error::new(
            Status::InvalidArg,
            "params and grads length mismatch",
        ));
    }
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
        opt.step(&mut prefs, &grefs).map_err(compute_err)?;
    }
    Ok(owned.into_iter().map(NativeTensor::from_inner).collect())
}

// ============================================================================
// Reverse-Mode Autograd Tape
// ============================================================================

#[napi]
pub struct NativeTrackedTensor {
    pub(crate) inner: TrackedTensor,
}

#[napi]
impl NativeTrackedTensor {
    #[napi(getter)]
    pub fn id(&self) -> u32 {
        self.inner.id().0 as u32
    }

    #[napi(getter)]
    pub fn requires_grad(&self) -> bool {
        self.inner.requires_grad()
    }

    #[napi(getter)]
    pub fn shape(&self) -> Vec<i64> {
        let d = self.inner.data().dims();
        d[..self.inner.data().rank()]
            .iter()
            .map(|&v| v as i64)
            .collect()
    }

    #[napi]
    pub fn tensor(&self) -> NativeTensor {
        NativeTensor::from_inner(self.inner.data().clone())
    }
}

#[napi]
pub struct NativeGradStore {
    inner: GradStore,
}

#[napi]
impl NativeGradStore {
    #[napi]
    pub fn get(&self, tracked: &NativeTrackedTensor) -> Option<NativeTensor> {
        self.inner
            .get(&tracked.inner)
            .cloned()
            .map(NativeTensor::from_inner)
    }

    #[napi]
    pub fn get_by_id(&self, node_id: u32) -> Option<NativeTensor> {
        self.inner
            .get_by_id(NodeId(node_id as usize))
            .cloned()
            .map(NativeTensor::from_inner)
    }
}

#[napi(object)]
pub struct TapeLossNode {
    pub loss: f64,
    pub node_id: u32,
}

#[napi]
pub struct NativeLifStepResult {
    spikes: TrackedTensor,
    v_next: TrackedTensor,
}

#[napi]
impl NativeLifStepResult {
    #[napi]
    pub fn spikes(&self) -> NativeTrackedTensor {
        NativeTrackedTensor {
            inner: self.spikes.clone(),
        }
    }

    #[napi]
    pub fn v_next(&self) -> NativeTrackedTensor {
        NativeTrackedTensor {
            inner: self.v_next.clone(),
        }
    }
}

#[napi]
pub struct NativeTape {
    pub(crate) inner: Tape,
}

#[napi]
impl NativeTape {
    #[napi(constructor)]
    pub fn new() -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: Tape::new(ctx),
        })
    }

    #[napi]
    pub fn leaf(
        &mut self,
        tensor: &NativeTensor,
        requires_grad: Option<bool>,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .leaf(tensor.tensor_ref()?.clone(), requires_grad.unwrap_or(true)),
        })
    }

    #[napi]
    pub fn add(
        &mut self,
        a: &NativeTrackedTensor,
        b: &NativeTrackedTensor,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.add(&a.inner, &b.inner).map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn sub(
        &mut self,
        a: &NativeTrackedTensor,
        b: &NativeTrackedTensor,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.sub(&a.inner, &b.inner).map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn mul(
        &mut self,
        a: &NativeTrackedTensor,
        b: &NativeTrackedTensor,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.mul(&a.inner, &b.inner).map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn div(
        &mut self,
        a: &NativeTrackedTensor,
        b: &NativeTrackedTensor,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.div(&a.inner, &b.inner).map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn scale(&mut self, x: &NativeTrackedTensor, factor: f64) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .scale(&x.inner, factor as f32)
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn matmul(
        &mut self,
        a: &NativeTrackedTensor,
        b: &NativeTrackedTensor,
        transpose_b: Option<bool>,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .matmul(&a.inner, &b.inner, transpose_b.unwrap_or(false))
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn add_bias(
        &mut self,
        x: &NativeTrackedTensor,
        bias: &NativeTrackedTensor,
        axis: u32,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .add_bias(&x.inner, &bias.inner, axis as usize)
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn reshape(
        &mut self,
        x: &NativeTrackedTensor,
        new_dims: Vec<i64>,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .reshape(&x.inner, &new_dims)
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn permute(
        &mut self,
        x: &NativeTrackedTensor,
        perm: Vec<u32>,
    ) -> Result<NativeTrackedTensor> {
        let p: Vec<usize> = perm.into_iter().map(|d| d as usize).collect();
        Ok(NativeTrackedTensor {
            inner: self.inner.permute(&x.inner, &p).map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn cat(
        &mut self,
        tensors: Vec<&NativeTrackedTensor>,
        dim: u32,
    ) -> Result<NativeTrackedTensor> {
        let refs: Vec<&TrackedTensor> = tensors.iter().map(|t| &t.inner).collect();
        Ok(NativeTrackedTensor {
            inner: self.inner.cat(&refs, dim as usize).map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn stack(
        &mut self,
        tensors: Vec<&NativeTrackedTensor>,
        dim: u32,
    ) -> Result<NativeTrackedTensor> {
        let refs: Vec<&TrackedTensor> = tensors.iter().map(|t| &t.inner).collect();
        Ok(NativeTrackedTensor {
            inner: self.inner.stack(&refs, dim as usize).map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn sum_dim(
        &mut self,
        x: &NativeTrackedTensor,
        dim: u32,
        keepdim: Option<bool>,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .sum_dim(&x.inner, dim as usize, keepdim.unwrap_or(false))
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn mean_dim(
        &mut self,
        x: &NativeTrackedTensor,
        dim: u32,
        keepdim: Option<bool>,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .mean_dim(&x.inner, dim as usize, keepdim.unwrap_or(false))
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn rmsnorm(
        &mut self,
        x: &NativeTrackedTensor,
        w: &NativeTrackedTensor,
        eps: Option<f64>,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .rmsnorm(&x.inner, &w.inner, eps.unwrap_or(1e-5) as f32)
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn layernorm(
        &mut self,
        x: &NativeTrackedTensor,
        gamma: &NativeTrackedTensor,
        beta: &NativeTrackedTensor,
        eps: Option<f64>,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .layernorm(&x.inner, &gamma.inner, &beta.inner, eps.unwrap_or(1e-5) as f32)
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn groupnorm(
        &mut self,
        x: &NativeTrackedTensor,
        gamma: &NativeTrackedTensor,
        beta: &NativeTrackedTensor,
        num_groups: u32,
        eps: Option<f64>,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .groupnorm(
                    &x.inner,
                    &gamma.inner,
                    &beta.inner,
                    num_groups as usize,
                    eps.unwrap_or(1e-5) as f32,
                )
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn softmax(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.softmax(&x.inner).map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn log_softmax(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.log_softmax(&x.inner).map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn swiglu(
        &mut self,
        gate: &NativeTrackedTensor,
        up: &NativeTrackedTensor,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .swiglu(&gate.inner, &up.inner)
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn sdpa(
        &mut self,
        q: &NativeTrackedTensor,
        k: &NativeTrackedTensor,
        v: &NativeTrackedTensor,
        is_causal: Option<bool>,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .sdpa(&q.inner, &k.inner, &v.inner, is_causal.unwrap_or(false))
                .map_err(compute_err)?,
        })
    }

    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d(
        &mut self,
        x: &NativeTrackedTensor,
        w: &NativeTrackedTensor,
        bias: Option<&NativeTrackedTensor>,
        stride: Option<u32>,
        padding: Option<u32>,
        dilation: Option<u32>,
        groups: Option<u32>,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .conv1d(
                    &x.inner,
                    &w.inner,
                    bias.map(|b| &b.inner),
                    stride.unwrap_or(1) as usize,
                    padding.unwrap_or(0) as usize,
                    dilation.unwrap_or(1) as usize,
                    groups.unwrap_or(1) as usize,
                )
                .map_err(compute_err)?,
        })
    }

    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d(
        &mut self,
        x: &NativeTrackedTensor,
        w: &NativeTrackedTensor,
        bias: Option<&NativeTrackedTensor>,
        stride: Option<Vec<u32>>,
        padding: Option<Vec<u32>>,
        dilation: Option<Vec<u32>>,
        groups: Option<u32>,
    ) -> Result<NativeTrackedTensor> {
        let s = match stride {
            Some(ref v) => parse_pair_usize(v, "stride")?,
            None => [1, 1],
        };
        let p = match padding {
            Some(ref v) => parse_pair_usize(v, "padding")?,
            None => [0, 0],
        };
        let d = match dilation {
            Some(ref v) => parse_pair_usize(v, "dilation")?,
            None => [1, 1],
        };
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .conv2d(
                    &x.inner,
                    &w.inner,
                    bias.map(|b| &b.inner),
                    s,
                    p,
                    d,
                    groups.unwrap_or(1) as usize,
                )
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn max_pool2d(
        &mut self,
        x: &NativeTrackedTensor,
        kernel: Vec<u32>,
        stride: Option<Vec<u32>>,
        padding: Option<Vec<u32>>,
    ) -> Result<NativeTrackedTensor> {
        let k = parse_pair_usize(&kernel, "kernel")?;
        let s = match stride {
            Some(ref v) => parse_pair_usize(v, "stride")?,
            None => k,
        };
        let p = match padding {
            Some(ref v) => parse_pair_usize(v, "padding")?,
            None => [0, 0],
        };
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .max_pool2d(&x.inner, k, s, p)
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn avg_pool2d(
        &mut self,
        x: &NativeTrackedTensor,
        kernel: Vec<u32>,
        stride: Option<Vec<u32>>,
        padding: Option<Vec<u32>>,
    ) -> Result<NativeTrackedTensor> {
        let k = parse_pair_usize(&kernel, "kernel")?;
        let s = match stride {
            Some(ref v) => parse_pair_usize(v, "stride")?,
            None => k,
        };
        let p = match padding {
            Some(ref v) => parse_pair_usize(v, "padding")?,
            None => [0, 0],
        };
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .avg_pool2d(&x.inner, k, s, p)
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn adaptive_avg_pool2d(
        &mut self,
        x: &NativeTrackedTensor,
        out_hw: Vec<u32>,
    ) -> Result<NativeTrackedTensor> {
        let hw = parse_pair_usize(&out_hw, "out_hw")?;
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .adaptive_avg_pool2d(&x.inner, hw)
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn lif_step(
        &mut self,
        x: &NativeTrackedTensor,
        v_prev: &NativeTrackedTensor,
        beta: Option<f64>,
        threshold: Option<f64>,
        surrogate_alpha: Option<f64>,
    ) -> Result<NativeLifStepResult> {
        let (spikes, v_next) = self
            .inner
            .lif_step(
                &x.inner,
                &v_prev.inner,
                beta.unwrap_or(0.9) as f32,
                threshold.unwrap_or(1.0) as f32,
                surrogate_alpha.unwrap_or(2.0) as f32,
            )
            .map_err(compute_err)?;
        Ok(NativeLifStepResult { spikes, v_next })
    }

    #[napi]
    pub fn ssm_scan(
        &mut self,
        x: &NativeTrackedTensor,
        a: &NativeTrackedTensor,
        b_in: &NativeTrackedTensor,
        c_out: &NativeTrackedTensor,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .ssm_scan(&x.inner, &a.inner, &b_in.inner, &c_out.inner)
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn dropout(
        &mut self,
        x: &NativeTrackedTensor,
        p: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .dropout(
                    &x.inner,
                    p.unwrap_or(0.1) as f32,
                    seed.map_or(42u64, |b| b.get_u64().1),
                )
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn relu(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.relu(&x.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn gelu(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.gelu(&x.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn silu(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.silu(&x.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn sigmoid(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.sigmoid(&x.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn tanh(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.tanh(&x.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn exp(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.exp(&x.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn log(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.log(&x.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn sqrt(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.sqrt(&x.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn abs(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.abs(&x.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn neg(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.neg(&x.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn sin(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.sin(&x.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn cos(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.cos(&x.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn pow_scalar(&mut self, x: &NativeTrackedTensor, p: f64) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .pow_scalar(&x.inner, p as f32)
                .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn clamp(
        &mut self,
        x: &NativeTrackedTensor,
        lo: f64,
        hi: f64,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .clamp(&x.inner, lo as f32, hi as f32)
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn cross_entropy_loss(
        &mut self,
        logits: &NativeTrackedTensor,
        targets: &NativeTensor,
    ) -> Result<TapeLossNode> {
        let (loss, id) = self
            .inner
            .cross_entropy_loss(&logits.inner, targets.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(TapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
        })
    }

    #[napi]
    pub fn nll_loss(
        &mut self,
        log_probs: &NativeTrackedTensor,
        targets: &NativeTensor,
        ignore_index: Option<u32>,
        reduction: Option<String>,
    ) -> Result<TapeLossNode> {
        let red = parse_reduction(reduction.as_deref().unwrap_or("mean"))?;
        let (loss, id) = self
            .inner
            .nll_loss(&log_probs.inner, targets.tensor_ref()?, ignore_index, red)
            .map_err(compute_err)?;
        Ok(TapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
        })
    }

    #[napi]
    pub fn mse_loss(
        &mut self,
        pred: &NativeTrackedTensor,
        target: &NativeTensor,
    ) -> Result<TapeLossNode> {
        let (loss, id) = self
            .inner
            .mse_loss(&pred.inner, target.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(TapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
        })
    }

    #[napi]
    pub fn l1_loss(
        &mut self,
        pred: &NativeTrackedTensor,
        target: &NativeTensor,
    ) -> Result<TapeLossNode> {
        let (loss, id) = self
            .inner
            .l1_loss(&pred.inner, target.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(TapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
        })
    }

    #[napi]
    pub fn huber_loss(
        &mut self,
        pred: &NativeTrackedTensor,
        target: &NativeTensor,
        delta: Option<f64>,
    ) -> Result<TapeLossNode> {
        let (loss, id) = self
            .inner
            .huber_loss(&pred.inner, target.tensor_ref()?, delta.unwrap_or(1.0) as f32)
            .map_err(compute_err)?;
        Ok(TapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
        })
    }

    #[napi]
    pub fn smooth_l1_loss(
        &mut self,
        pred: &NativeTrackedTensor,
        target: &NativeTensor,
        beta: Option<f64>,
        reduction: Option<String>,
    ) -> Result<TapeLossNode> {
        let red = parse_reduction(reduction.as_deref().unwrap_or("mean"))?;
        let (loss, id) = self
            .inner
            .smooth_l1_loss(
                &pred.inner,
                target.tensor_ref()?,
                beta.unwrap_or(1.0) as f32,
                red,
            )
            .map_err(compute_err)?;
        Ok(TapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
        })
    }

    #[napi]
    pub fn bce_with_logits_loss(
        &mut self,
        logits: &NativeTrackedTensor,
        targets: &NativeTensor,
    ) -> Result<TapeLossNode> {
        let (loss, id) = self
            .inner
            .bce_with_logits_loss(&logits.inner, targets.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(TapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
        })
    }

    #[napi]
    pub fn kl_div_loss(
        &mut self,
        log_probs: &NativeTrackedTensor,
        target_probs: &NativeTensor,
    ) -> Result<TapeLossNode> {
        let (loss, id) = self
            .inner
            .kl_div_loss(&log_probs.inner, target_probs.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(TapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
        })
    }

    #[napi]
    pub fn backward(
        &self,
        root: &NativeTrackedTensor,
        grad_out: Option<&NativeTensor>,
    ) -> Result<NativeGradStore> {
        let ctx = cpu_ctx()?;
        let dy = match grad_out {
            Some(g) => g.tensor_ref()?.clone(),
            None => {
                let shp = root.shape();
                let numel = root.inner.data().numel();
                DenseTensor::from_f32_slice(&ctx, &shp, &vec![1.0f32; numel])
                    .map_err(compute_err)?
            }
        };
        let store = self.inner.backward(&root.inner, dy).map_err(compute_err)?;
        Ok(NativeGradStore { inner: store })
    }

    #[napi]
    pub fn backward_from_loss(&self, loss_id: u32) -> Result<NativeGradStore> {
        let store = self
            .inner
            .backward_from_loss(NodeId(loss_id as usize))
            .map_err(compute_err)?;
        Ok(NativeGradStore { inner: store })
    }
}

// ============================================================================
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
    inner: AdamW,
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

// ============================================================================
// Forward-Mode AD (DualTensor, ForwardDualGuard, jvp, kth, PINN, HVP) & Implicit/ODE
// ============================================================================

#[napi]
pub struct NativeDualTensor {
    inner: DualTensor,
}

#[napi]
impl NativeDualTensor {
    #[napi(factory)]
    pub fn constant(primal: &NativeTensor) -> Result<Self> {
        Ok(Self {
            inner: DualTensor::constant(primal.tensor_ref()?.clone()),
        })
    }

    #[napi(factory)]
    pub fn new_dual(
        primal: &NativeTensor,
        tangent: &NativeTensor,
        level: Option<u32>,
    ) -> Result<Self> {
        let lvl = DiffLevelId::new(level.unwrap_or(1).max(1)).unwrap();
        Ok(Self {
            inner: DualTensor::new(
                primal.tensor_ref()?.clone(),
                lvl,
                tangent.tensor_ref()?.clone(),
            )
            .map_err(compute_err)?,
        })
    }

    #[napi(getter)]
    pub fn nesting_order(&self) -> u32 {
        self.inner.nesting_order() as u32
    }

    #[napi]
    pub fn primal(&self) -> NativeTensor {
        NativeTensor::from_inner(self.inner.primal().clone())
    }

    #[napi]
    pub fn tangent(&self, level: Option<u32>) -> Option<NativeTensor> {
        let lvl = DiffLevelId::new(level.unwrap_or(1).max(1))?;
        self.inner
            .tangent_at(lvl)
            .cloned()
            .map(NativeTensor::from_inner)
    }

    #[napi]
    pub fn add(&self, rhs: &NativeDualTensor) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.add(&ctx, &rhs.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn sub(&self, rhs: &NativeDualTensor) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.sub(&ctx, &rhs.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn mul(&self, rhs: &NativeDualTensor) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.mul(&ctx, &rhs.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn div(&self, rhs: &NativeDualTensor) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.div(&ctx, &rhs.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn matmul(&self, rhs: &NativeDualTensor) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.matmul(&ctx, &rhs.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn scale(&self, s: f64) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.scale(&ctx, s as f32).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn add_scalar(&self, c: f64) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.add_scalar(&ctx, c as f32).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn recip(&self) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.recip(&ctx).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn sin(&self) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.sin(&ctx).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn cos(&self) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.cos(&ctx).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn exp(&self) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.exp(&ctx).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn log(&self) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.log(&ctx).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn sqrt(&self) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.sqrt(&ctx).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn tanh(&self) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.tanh(&ctx).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn sigmoid(&self) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.sigmoid(&ctx).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn silu(&self) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.silu(&ctx).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn gelu(&self) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.gelu(&ctx).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn relu(&self) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.relu(&ctx).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn softmax_last(&self) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.softmax_last(&ctx).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn sum_axis(&self, dim: u32, keepdim: Option<bool>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self
                .inner
                .sum_axis(&ctx, dim as usize, keepdim.unwrap_or(false))
                .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn reshape(&self, dims: Vec<i64>) -> Result<Self> {
        Ok(Self {
            inner: self.inner.reshape(&dims).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn transpose(&self, dim0: u32, dim1: u32) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self
                .inner
                .transpose(&ctx, dim0 as usize, dim1 as usize)
                .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn pow_u32(&self, exp: u32) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.pow_u32(&ctx, exp).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn sum_all(&self) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: self.inner.sum_all(&ctx).map_err(compute_err)?,
        })
    }
}

/// Forward-mode nesting guard metadata & lifecycle verifier (`synop_autograd::ForwardDualGuard`).
#[napi]
pub struct NativeForwardDualGuard {
    max_depth: u32,
}

impl Default for NativeForwardDualGuard {
    fn default() -> Self {
        Self::new()
    }
}

#[napi]
impl NativeForwardDualGuard {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            max_depth: ForwardDualGuard::MAX_NESTING_DEPTH as u32,
        }
    }

    #[napi(getter)]
    pub fn max_depth(&self) -> u32 {
        self.max_depth
    }

    #[napi]
    pub fn max_nesting_depth() -> u32 {
        ForwardDualGuard::MAX_NESTING_DEPTH as u32
    }

    #[napi]
    pub fn current_level() -> Option<u32> {
        ForwardDualGuard::current_level().map(DiffLevelId::raw)
    }

    /// Enters `depth` nested forward-AD dual levels and validates stack guard lifecycle.
    #[napi]
    pub fn verify_nested_enter(depth: Option<u32>) -> Result<u32> {
        let d = depth.unwrap_or(1) as usize;
        let mut guards = Vec::with_capacity(d);
        for _ in 0..d {
            guards.push(ForwardDualGuard::enter().map_err(compute_err)?);
        }
        Ok(guards.len() as u32)
    }
}

#[napi]
pub struct NativeJvpResult {
    primal: DenseTensor,
    tangent: DenseTensor,
}

#[napi]
impl NativeJvpResult {
    #[napi]
    pub fn primal(&self) -> NativeTensor {
        NativeTensor::from_inner(self.primal.clone())
    }

    #[napi]
    pub fn tangent(&self) -> NativeTensor {
        NativeTensor::from_inner(self.tangent.clone())
    }
}

/// Forward-mode Jacobian-Vector Product `autogradJvp(fn, primal, tangent)`.
#[napi]
pub fn autograd_jvp(
    func: JsFunction,
    primal: &NativeTensor,
    tangent: &NativeTensor,
) -> Result<NativeJvpResult> {
    let ctx = cpu_ctx()?;
    let err_slot: RefCell<Option<Error>> = RefCell::new(None);
    let res = rust_jvp(
        &ctx,
        |_c, d| invoke_dual_callback(&func, d, &err_slot, "jvp JS callback failed"),
        primal.tensor_ref()?,
        tangent.tensor_ref()?,
    );
    if let Some(e) = err_slot.into_inner() {
        return Err(e);
    }
    let (p, t) = res.map_err(compute_err)?;
    Ok(NativeJvpResult {
        primal: p,
        tangent: t,
    })
}

/// Arbitrary k-th order directional derivative `D^order_v f(x)` via nested forward-mode `DualTensor`.
#[napi]
pub fn autograd_kth_directional_derivative(
    func: JsFunction,
    primal: &NativeTensor,
    direction: &NativeTensor,
    order: Option<u32>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let err_slot: RefCell<Option<Error>> = RefCell::new(None);
    let res = rust_kth_directional_derivative(
        &ctx,
        |_c, d| {
            invoke_dual_callback(
                &func,
                d,
                &err_slot,
                "kth_directional_derivative JS callback failed",
            )
        },
        primal.tensor_ref()?,
        direction.tensor_ref()?,
        order.unwrap_or(2) as usize,
    );
    if let Some(e) = err_slot.into_inner() {
        return Err(e);
    }
    Ok(NativeTensor::from_inner(res.map_err(compute_err)?))
}

#[napi]
pub struct NativePinnDerivatives {
    u: DenseTensor,
    d1: DenseTensor,
    d2: DenseTensor,
}

#[napi]
impl NativePinnDerivatives {
    #[napi]
    pub fn u(&self) -> NativeTensor {
        NativeTensor::from_inner(self.u.clone())
    }

    #[napi]
    pub fn d1(&self) -> NativeTensor {
        NativeTensor::from_inner(self.d1.clone())
    }

    #[napi]
    pub fn d2(&self) -> NativeTensor {
        NativeTensor::from_inner(self.d2.clone())
    }
}

/// Exact Physics-Informed Neural Network (PINN) derivatives `(u, du/dx, d^2u/dx^2)` along `direction`.
#[napi]
pub fn autograd_pinn_pde_derivatives(
    func: JsFunction,
    coords: &NativeTensor,
    direction: &NativeTensor,
) -> Result<NativePinnDerivatives> {
    let ctx = cpu_ctx()?;
    let err_slot: RefCell<Option<Error>> = RefCell::new(None);
    let res = rust_pinn_pde_derivatives(
        &ctx,
        |_c, d| {
            invoke_dual_callback(
                &func,
                d,
                &err_slot,
                "pinn_pde_derivatives JS callback failed",
            )
        },
        coords.tensor_ref()?,
        direction.tensor_ref()?,
    );
    if let Some(e) = err_slot.into_inner() {
        return Err(e);
    }
    let (u, d1, d2) = res.map_err(compute_err)?;
    Ok(NativePinnDerivatives { u, d1, d2 })
}

/// Exact Hessian-vector product `H(x) @ v` via forward-mode JVP of JS gradient callback `gradFn(dual)`.
#[napi]
pub fn autograd_hvp(
    grad_fn: JsFunction,
    point: &NativeTensor,
    vector: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let err_slot: RefCell<Option<Error>> = RefCell::new(None);
    let res = rust_jvp(
        &ctx,
        |_c, d| invoke_dual_callback(&grad_fn, d, &err_slot, "hvp grad_fn JS callback failed"),
        point.tensor_ref()?,
        vector.tensor_ref()?,
    );
    if let Some(e) = err_slot.into_inner() {
        return Err(e);
    }
    let (_, hv) = res.map_err(compute_err)?;
    Ok(NativeTensor::from_inner(hv))
}

/// Matrix-free Hessian-vector product `H(x) @ v` backed directly by `synop_autograd::HvpLinearOperator`
/// (`impl synop_tensor::LinearOperator`) for a symmetric quadratic gradient `grad(x) = H @ x`.
#[napi]
pub fn autograd_hvp_quadratic(
    hessian_matrix: &NativeTensor,
    point: &NativeTensor,
    vector: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let h_mat = hessian_matrix.tensor_ref()?.clone();
    let p_ref = point.tensor_ref()?;
    let is_1d = p_ref.rank() == 1;
    let n = p_ref.dims()[0] as i64;
    let op = HvpLinearOperator::new(p_ref.clone(), move |c, dual| {
        let h_dual = DualTensor::constant(h_mat.clone());
        if is_1d {
            let col = dual.reshape(&[n, 1])?;
            let out = h_dual.matmul(c, &col)?;
            out.reshape(&[n])
        } else {
            h_dual.matmul(c, dual)
        }
    });
    let v_l2 = L2Tensor::from_dense(vector.tensor_ref()?.clone());
    let out = op
        .matvec(&ctx, &v_l2)
        .map_err(|e| Error::from_reason(format!("HvpLinearOperator error: {e:?}")))?;
    Ok(NativeTensor::from_inner(out.into_dense()))
}

#[napi]
pub struct NativeFixedPointResult {
    z_star: DenseTensor,
    iterations: u32,
    residual: f64,
}

#[napi]
impl NativeFixedPointResult {
    #[napi]
    pub fn z_star(&self) -> NativeTensor {
        NativeTensor::from_inner(self.z_star.clone())
    }

    #[napi(getter)]
    pub fn iterations(&self) -> u32 {
        self.iterations
    }

    #[napi(getter)]
    pub fn residual(&self) -> f64 {
        self.residual
    }
}

#[napi]
pub struct NativeImplicitVjpResult {
    grad_theta: DenseTensor,
    gmres_iters: u32,
    residual: f64,
}

#[napi]
impl NativeImplicitVjpResult {
    #[napi]
    pub fn grad_theta(&self) -> NativeTensor {
        NativeTensor::from_inner(self.grad_theta.clone())
    }

    #[napi(getter)]
    pub fn gmres_iters(&self) -> u32 {
        self.gmres_iters
    }

    #[napi(getter)]
    pub fn residual(&self) -> f64 {
        self.residual
    }
}

#[napi]
pub struct NativeImplicitIftSolver {
    inner: ImplicitIftSolver,
}

#[napi]
impl NativeImplicitIftSolver {
    #[napi(constructor)]
    pub fn new(max_fwd_iters: Option<u32>, fwd_tol: Option<f64>) -> Self {
        let mut inner = ImplicitIftSolver::default();
        if let Some(m) = max_fwd_iters {
            inner.max_fwd_iters = m as usize;
        }
        if let Some(t) = fwd_tol {
            inner.fwd_tol = t;
        }
        Self { inner }
    }

    /// Finds fixed point `z* = g(z*)` using JS callback `gFn(z: NativeTensor) -> NativeTensor`.
    #[napi]
    pub fn solve_fixed_point(
        &self,
        z0: &NativeTensor,
        g_fn: JsFunction,
    ) -> Result<NativeFixedPointResult> {
        let ctx = cpu_ctx()?;
        let err_slot: RefCell<Option<Error>> = RefCell::new(None);
        let res = self.inner.solve_fixed_point(&ctx, z0.tensor_ref()?, |_c, z| {
            if err_slot.borrow().is_some() {
                return Err(ComputeError::InvalidArgument(
                    "solve_fixed_point JS callback failed",
                ));
            }
            match g_fn.call1::<NativeTensor, ClassInstance<NativeTensor>>(
                NativeTensor::from_inner(z.clone()),
            ) {
                Ok(out) => match out.tensor_ref() {
                    Ok(t) => Ok(t.clone()),
                    Err(e) => {
                        *err_slot.borrow_mut() = Some(e);
                        Err(ComputeError::InvalidArgument(
                            "solve_fixed_point callback returned disposed tensor",
                        ))
                    }
                },
                Err(e) => {
                    *err_slot.borrow_mut() = Some(e);
                    Err(ComputeError::InvalidArgument(
                        "solve_fixed_point JS callback failed",
                    ))
                }
            }
        });
        if let Some(e) = err_slot.into_inner() {
            return Err(e);
        }
        let (z_star, iters, residual) = res.map_err(compute_err)?;
        Ok(NativeFixedPointResult {
            z_star,
            iterations: iters as u32,
            residual,
        })
    }

    /// Solves exact O(1)-memory implicit gradient `(I - J_z^T) w = dl_dz`, `grad_theta = J_theta^T w` via GMRES.
    #[napi]
    pub fn implicit_vjp_linear(
        &self,
        z_star: &NativeTensor,
        dl_dz: &NativeTensor,
        jacobian_z_t: &NativeTensor,
        jacobian_theta_t: &NativeTensor,
    ) -> Result<NativeImplicitVjpResult> {
        let ctx = cpu_ctx()?;
        let jz_t = jacobian_z_t.tensor_ref()?.clone();
        let jt_t = jacobian_theta_t.tensor_ref()?.clone();
        let (grad_theta, gmres_iters, residual) = self
            .inner
            .implicit_vjp(
                &ctx,
                z_star.tensor_ref()?,
                dl_dz.tensor_ref()?,
                move |c, v| matvec_dense(c, &jz_t, v),
                move |c, w| matvec_dense(c, &jt_t, w),
            )
            .map_err(compute_err)?;
        Ok(NativeImplicitVjpResult {
            grad_theta,
            gmres_iters,
            residual,
        })
    }
}

#[napi]
pub struct NativeOdeAdjointResult {
    z0_reconstructed: DenseTensor,
    grad_z0: DenseTensor,
    grad_theta: DenseTensor,
}

#[napi]
impl NativeOdeAdjointResult {
    #[napi]
    pub fn z0_reconstructed(&self) -> NativeTensor {
        NativeTensor::from_inner(self.z0_reconstructed.clone())
    }

    #[napi]
    pub fn grad_z0(&self) -> NativeTensor {
        NativeTensor::from_inner(self.grad_z0.clone())
    }

    #[napi]
    pub fn grad_theta(&self) -> NativeTensor {
        NativeTensor::from_inner(self.grad_theta.clone())
    }
}

#[napi]
pub struct NativeNeuralOdeAdjoint {
    inner: NeuralOdeAdjoint,
}

#[napi]
impl NativeNeuralOdeAdjoint {
    #[napi(constructor)]
    pub fn new(num_steps: Option<u32>) -> Self {
        Self {
            inner: NeuralOdeAdjoint::new(num_steps.unwrap_or(16) as usize),
        }
    }

    #[napi(getter)]
    pub fn num_steps(&self) -> u32 {
        self.inner.num_steps as u32
    }

    /// Integrates `dz/dt = f(z, t)` from `t0` to `t1` using RK4 with JS callback `fFn(z, t) -> NativeTensor`.
    #[napi]
    pub fn integrate_rk4(
        &self,
        z0: &NativeTensor,
        t0: f64,
        t1: f64,
        f_fn: JsFunction,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let err_slot: RefCell<Option<Error>> = RefCell::new(None);
        let res = self.inner.integrate_rk4(
            &ctx,
            z0.tensor_ref()?,
            t0 as f32,
            t1 as f32,
            |_c, z, t| {
                if err_slot.borrow().is_some() {
                    return Err(ComputeError::InvalidArgument(
                        "integrate_rk4 JS callback failed",
                    ));
                }
                match f_fn.call2::<NativeTensor, f64, ClassInstance<NativeTensor>>(
                    NativeTensor::from_inner(z.clone()),
                    t as f64,
                ) {
                    Ok(out) => match out.tensor_ref() {
                        Ok(ten) => Ok(ten.clone()),
                        Err(e) => {
                            *err_slot.borrow_mut() = Some(e);
                            Err(ComputeError::InvalidArgument(
                                "integrate_rk4 callback returned disposed tensor",
                            ))
                        }
                    },
                    Err(e) => {
                        *err_slot.borrow_mut() = Some(e);
                        Err(ComputeError::InvalidArgument(
                            "integrate_rk4 JS callback failed",
                        ))
                    }
                }
            },
        );
        if let Some(e) = err_slot.into_inner() {
            return Err(e);
        }
        Ok(NativeTensor::from_inner(res.map_err(compute_err)?))
    }

    /// O(1)-memory backward augmented adjoint ODE (`t1 -> t0`) with JS callbacks `fFn(z, t)`,
    /// `vjpZFn(z, az, t)`, and `vjpThetaFn(z, az, t)`.
    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn backward_adjoint(
        &self,
        z1: &NativeTensor,
        dl_dz1: &NativeTensor,
        theta_shape: Vec<i64>,
        t0: f64,
        t1: f64,
        f_fn: JsFunction,
        vjp_z_fn: JsFunction,
        vjp_theta_fn: JsFunction,
    ) -> Result<NativeOdeAdjointResult> {
        let ctx = cpu_ctx()?;
        let err_slot: RefCell<Option<Error>> = RefCell::new(None);
        let res = self.inner.backward_adjoint(
            &ctx,
            z1.tensor_ref()?,
            dl_dz1.tensor_ref()?,
            &theta_shape,
            t0 as f32,
            t1 as f32,
            |_c, z, t| {
                if err_slot.borrow().is_some() {
                    return Err(ComputeError::InvalidArgument(
                        "backward_adjoint f_fn JS callback failed",
                    ));
                }
                match f_fn.call2::<NativeTensor, f64, ClassInstance<NativeTensor>>(
                    NativeTensor::from_inner(z.clone()),
                    t as f64,
                ) {
                    Ok(out) => match out.tensor_ref() {
                        Ok(ten) => Ok(ten.clone()),
                        Err(e) => {
                            *err_slot.borrow_mut() = Some(e);
                            Err(ComputeError::InvalidArgument(
                                "backward_adjoint f_fn returned disposed tensor",
                            ))
                        }
                    },
                    Err(e) => {
                        *err_slot.borrow_mut() = Some(e);
                        Err(ComputeError::InvalidArgument(
                            "backward_adjoint f_fn JS callback failed",
                        ))
                    }
                }
            },
            |_c, z, az, t| {
                if err_slot.borrow().is_some() {
                    return Err(ComputeError::InvalidArgument(
                        "backward_adjoint vjp_z JS callback failed",
                    ));
                }
                match vjp_z_fn.call3::<NativeTensor, NativeTensor, f64, ClassInstance<NativeTensor>>(
                    NativeTensor::from_inner(z.clone()),
                    NativeTensor::from_inner(az.clone()),
                    t as f64,
                ) {
                    Ok(out) => match out.tensor_ref() {
                        Ok(ten) => Ok(ten.clone()),
                        Err(e) => {
                            *err_slot.borrow_mut() = Some(e);
                            Err(ComputeError::InvalidArgument(
                                "backward_adjoint vjp_z returned disposed tensor",
                            ))
                        }
                    },
                    Err(e) => {
                        *err_slot.borrow_mut() = Some(e);
                        Err(ComputeError::InvalidArgument(
                            "backward_adjoint vjp_z JS callback failed",
                        ))
                    }
                }
            },
            |_c, z, az, t| {
                if err_slot.borrow().is_some() {
                    return Err(ComputeError::InvalidArgument(
                        "backward_adjoint vjp_theta JS callback failed",
                    ));
                }
                match vjp_theta_fn
                    .call3::<NativeTensor, NativeTensor, f64, ClassInstance<NativeTensor>>(
                        NativeTensor::from_inner(z.clone()),
                        NativeTensor::from_inner(az.clone()),
                        t as f64,
                    ) {
                    Ok(out) => match out.tensor_ref() {
                        Ok(ten) => Ok(ten.clone()),
                        Err(e) => {
                            *err_slot.borrow_mut() = Some(e);
                            Err(ComputeError::InvalidArgument(
                                "backward_adjoint vjp_theta returned disposed tensor",
                            ))
                        }
                    },
                    Err(e) => {
                        *err_slot.borrow_mut() = Some(e);
                        Err(ComputeError::InvalidArgument(
                            "backward_adjoint vjp_theta JS callback failed",
                        ))
                    }
                }
            },
        );
        if let Some(e) = err_slot.into_inner() {
            return Err(e);
        }
        let (z0_reconstructed, grad_z0, grad_theta) = res.map_err(compute_err)?;
        Ok(NativeOdeAdjointResult {
            z0_reconstructed,
            grad_z0,
            grad_theta,
        })
    }
}

#[napi(object)]
pub struct AutogradRuntimeCatalog {
    pub exported_symbol_count: u32,
    pub optimizer_count: u32,
    pub scheduler_count: u32,
    pub max_forward_dual_nesting: u32,
    pub forward_dual_guard_bytes: u32,
    pub diff_level_id_bytes: u32,
    pub optimizers: Vec<String>,
    pub schedulers: Vec<String>,
}

/// Zero-extra-pass fused gradient L2 norm + finite verification + optional in-place clipping.
#[napi]
pub fn autograd_clip_and_verify_grads(grads: Vec<&NativeTensor>, max_norm: f64) -> Result<f64> {
    let ctx = cpu_ctx()?;
    let max_pos = synop_dtype::PositiveF32::try_new(max_norm as f32)
        .map_err(|e| Error::new(Status::InvalidArg, format!("max_norm: {e}")))?;
    let mut owned = Vec::with_capacity(grads.len());
    for g in &grads {
        owned.push(g.tensor_ref()?.clone());
    }
    let verified = synop_autograd::VerifiedGrads::clip_and_verify(&ctx, &mut owned, max_pos)
        .map_err(compute_err)?;
    Ok(verified.total_norm().get() as f64)
}

/// Live Layer 3a autograd capability catalog with compile-time witness over all `synop_autograd` `pub use` symbols.
#[napi]
#[allow(clippy::type_complexity)]
pub fn autograd_runtime_catalog() -> AutogradRuntimeCatalog {
    let _verified_witness: Option<synop_autograd::VerifiedGrads<'static>> = None;
    let _type_witness: Option<(
        (
            DiffLevelId,
            DualTensor,
            ForwardDualGuard,
            ImplicitIftSolver,
            NeuralOdeAdjoint,
            GradStore,
            NodeId,
            Tape,
            TrackedTensor,
        ),
        (
            Adadelta,
            AdadeltaConfig,
            Adafactor,
            AdafactorConfig,
            Adagrad,
            AdagradConfig,
            Adam,
            AdamConfig,
            AdamW,
            AdamWConfig,
            GradAccumulator,
            GradScaler,
            Lbfgs,
            LbfgsConfig,
            Lion,
            LionConfig,
        ),
        (
            Muon,
            MuonConfig,
            NAdam,
            NAdamConfig,
            OptimizerStateDict,
            ParamGroup,
            RAdam,
            RAdamConfig,
            Rmsprop,
            RmspropConfig,
            Sgd,
            SgdConfig,
            Box<dyn Optimizer>,
            Box<dyn LrScheduler>,
        ),
        (
            CosineAnnealingWarmRestarts,
            CosineWarmupScheduler,
            ExponentialLR,
            LinearLR,
            MultiStepLR,
            OneCycleLR,
            PolynomialLR,
            ReduceLROnPlateau,
            StepLR,
        ),
    )> = None;
    AutogradRuntimeCatalog {
        exported_symbol_count: 54,
        optimizer_count: 12,
        scheduler_count: 9,
        max_forward_dual_nesting: ForwardDualGuard::MAX_NESTING_DEPTH as u32,
        forward_dual_guard_bytes: std::mem::size_of::<ForwardDualGuard>() as u32,
        diff_level_id_bytes: std::mem::size_of::<DiffLevelId>() as u32,
        optimizers: vec![
            "AdamW".to_string(),
            "Adam".to_string(),
            "Sgd".to_string(),
            "Rmsprop".to_string(),
            "Adagrad".to_string(),
            "Adadelta".to_string(),
            "NAdam".to_string(),
            "RAdam".to_string(),
            "Lion".to_string(),
            "Adafactor".to_string(),
            "Muon".to_string(),
            "Lbfgs".to_string(),
        ],
        schedulers: vec![
            "CosineWarmupScheduler".to_string(),
            "StepLR".to_string(),
            "MultiStepLR".to_string(),
            "ExponentialLR".to_string(),
            "LinearLR".to_string(),
            "PolynomialLR".to_string(),
            "OneCycleLR".to_string(),
            "CosineAnnealingWarmRestarts".to_string(),
            "ReduceLROnPlateau".to_string(),
        ],
    }
}
