//! Complete Device-Resident PyTorch Optimizer Suite (`torch.optim`) on CPU & CUDA GPU:
//! - ALL 10 Fused Optimizers: `Sgd` (fused!), `Adam` (+AMSGrad), `AdamW` (+AMSGrad),
//!   `Rmsprop` (centered/momentum), `Adagrad`, `Adadelta`, `NAdam`, `RAdam`, `Lion`, `Adafactor`
//! - `ParamGroup` (per-group `lr` & `weight_decay`, e.g., norm/bias WD=0 vs matrix WD=0.01)
//! - `OptimizerStateDict` (exact state snapshot & restore for bit-exact training resumption)
//! - `Optimizer` trait (unified step/lr/state_dict interface)
//! - `GradScaler` (FP16 dynamic loss scaling with device-side Inf/NaN overflow check & step skip)
//! - `clip_grad_norm_` & `GradAccumulator`

mod grad_utils;
mod offload;
mod sam;
mod second_order_muon;
mod sgd_adam;

pub use crate::scheduler::CosineWarmupScheduler;
pub use grad_utils::{GradAccumulator, GradScaler, VerifiedGrads, clip_grad_norm_};
pub use offload::{AsyncGradOffloader, OffloadAdamWConfig, OffloadOptimizerKind, OffloadStepStats};
pub use sam::{Sam, SamConfig};
pub use second_order_muon::{Lbfgs, LbfgsConfig, Muon, MuonConfig, muon_newton_schulz_5};
pub use sgd_adam::{
    Adadelta, AdadeltaConfig, Adafactor, AdafactorConfig, Adagrad, AdagradConfig, Adam,
    AdamConfig, AdamW, AdamWConfig, Lion, LionConfig, NAdam, NAdamConfig, RAdam, RAdamConfig,
    Rmsprop, RmspropConfig, Sgd, SgdConfig,
};

use std::collections::HashMap;

use synop_compute::{ComputeError, ComputeResult, DenseTensor};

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

/// Unified PyTorch-style Optimizer trait (`step`, `step_verified`, `lr`, `set_lr`, `state_dict`, `load_state_dict`).
pub trait Optimizer {
    fn step(&mut self, params: &mut [&mut DenseTensor], grads: &[&DenseTensor]) -> ComputeResult<()>;

    /// Executes an optimizer step consuming a compile-time-verified [`VerifiedGrads`] affine token.
    ///
    /// Guarantees that all gradients passed finite verification (and optional L2 clipping) and
    /// the context's [`synop_compute::DeviceNumericStatus`] latch was clean before mutating weights.
    fn step_verified(
        &mut self,
        params: &mut [&mut DenseTensor],
        grads: VerifiedGrads<'_>,
    ) -> ComputeResult<()> {
        let refs: Vec<&DenseTensor> = grads.as_slice().iter().collect();
        self.step(params, &refs)
    }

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
