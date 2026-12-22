use std::cell::RefCell;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_autograd::{DualTensor, GradStore, NodeId, Optimizer, TrackedTensor};
use synop_compute::{
    ComputeContext, ComputeError, ComputeResult, DenseTensor, LossReduction,
    matmul as rust_matmul,
};

use crate::{NativeTensor, compute_err};

use super::forward_ad::NativeDualTensor;
use super::optimizers_state::NativeOptimizerStateDict;

pub(super) fn parse_pair_usize(v: &[u32], name: &str) -> Result<[usize; 2]> {
    if v.len() != 2 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{name} must have length 2, got {}", v.len()),
        ));
    }
    Ok([v[0] as usize, v[1] as usize])
}

pub(super) fn optimizer_state_dict<O: Optimizer>(opt: &O) -> Result<NativeOptimizerStateDict> {
    Ok(NativeOptimizerStateDict {
        inner: opt.state_dict().map_err(compute_err)?,
    })
}

pub(super) fn optimizer_load_state_dict<O: Optimizer>(
    opt: &mut O,
    state: &NativeOptimizerStateDict,
) -> Result<()> {
    opt.load_state_dict(&state.inner).map_err(compute_err)
}

pub(super) fn matvec_dense(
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

pub(super) fn invoke_dual_callback(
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

pub(super) fn parse_reduction(name: &str) -> Result<LossReduction> {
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

pub(super) fn step_optimizer<O: Optimizer>(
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
    pub(super) inner: GradStore,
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
    pub(super) spikes: TrackedTensor,
    pub(super) v_next: TrackedTensor,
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
