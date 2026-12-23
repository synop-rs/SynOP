//! Bridge between `synop-nn` (`Module` / `UnaryModule` / `Sequential`) and
//! `synop_autograd::GradEngine`.
//!
//! Provides [`Parameter`] and [`BoundModule<M>`] so any `UnaryModule` gets stable [`ParamId`]s,
//! freeze/unfreeze control, named parameter hook lookup, and one-call `GradEngine`-controlled
//! `train_step` with zero manual `leaves` matching or weight cloning.

use std::collections::HashSet;

use synop_autograd::{
    GradEngine, GradMode, NodeId, Optimizer, ParamId, StepOutcome, Tape, TrackedTensor,
};
use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

use crate::module::{ExecMode, ForwardCtx, UnaryModule};

/// Trainable parameter bundling a stable [`ParamId`], backing [`DenseTensor`], and freeze flag.
#[derive(Clone)]
pub struct Parameter {
    pub id: ParamId,
    pub tensor: DenseTensor,
    pub requires_grad: bool,
}

impl Parameter {
    pub fn new(tensor: DenseTensor) -> Self {
        Self {
            id: ParamId::next(),
            tensor,
            requires_grad: true,
        }
    }

    pub fn frozen(tensor: DenseTensor) -> Self {
        Self {
            id: ParamId::next(),
            tensor,
            requires_grad: false,
        }
    }

    pub const fn id(&self) -> ParamId {
        self.id
    }

    pub const fn requires_grad(&self) -> bool {
        self.requires_grad
    }

    pub fn set_requires_grad(&mut self, requires_grad: bool) {
        self.requires_grad = requires_grad;
    }
}

/// Wraps any [`UnaryModule`] (e.g. `Sequential`, `Linear`, `ResidualBlock`) with stable
/// [`ParamId`] bindings so [`GradEngine`] can drive forward, backward, hooks, accumulation,
/// finite verification, and in-place optimizer updates without manual leaf indexing.
pub struct BoundModule<M: UnaryModule> {
    module: M,
    param_ids: Vec<ParamId>,
    named_ids: Vec<(String, ParamId)>,
    frozen_ids: HashSet<ParamId>,
    rng_seed: u64,
}

impl<M: UnaryModule> BoundModule<M> {
    pub fn new(module: M) -> Self {
        let named = module.named_parameters("");
        let param_count = module.param_refs().len();
        let param_ids: Vec<ParamId> = (0..param_count).map(|_| ParamId::next()).collect();
        let named_ids: Vec<(String, ParamId)> = named
            .into_iter()
            .zip(param_ids.iter().copied())
            .map(|((name, _), id)| (name, id))
            .collect();
        Self {
            module,
            param_ids,
            named_ids,
            frozen_ids: HashSet::new(),
            rng_seed: 0x51A0_0001,
        }
    }

    pub fn with_rng_seed(mut self, seed: u64) -> Self {
        self.rng_seed = seed;
        self
    }

    pub fn module(&self) -> &M {
        &self.module
    }

    pub fn module_mut(&mut self) -> &mut M {
        &mut self.module
    }

    pub fn into_inner(self) -> M {
        self.module
    }

    pub fn param_refs(&self) -> Vec<&DenseTensor> {
        self.module.param_refs()
    }

    pub fn param_ids(&self) -> &[ParamId] {
        &self.param_ids
    }

    pub fn named_param_ids(&self) -> &[(String, ParamId)] {
        &self.named_ids
    }

    /// Looks up the stable [`ParamId`] for a named parameter (e.g. `"0.weight"` or `"2.bias"`).
    pub fn param_id_by_name(&self, name: &str) -> Option<ParamId> {
        self.named_ids
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, id)| *id)
    }

    /// Freezes a parameter by [`ParamId`]; its gradient is zeroed before optimizer step.
    pub fn freeze(&mut self, id: ParamId) {
        self.frozen_ids.insert(id);
    }

    /// Unfreezes a previously frozen parameter.
    pub fn unfreeze(&mut self, id: ParamId) {
        self.frozen_ids.remove(&id);
    }

    pub fn is_frozen(&self, id: ParamId) -> bool {
        self.frozen_ids.contains(&id)
    }

    /// Zero-tape inference forward pass.
    pub fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        self.module.forward_infer(ctx, x)
    }

    /// Runs a full [`GradEngine`]-controlled training step:
    /// `forward_train` → `loss_fn` → `backward_and_accumulate` → hooks → frozen-param masking →
    /// `VerifiedGrads` verification/clipping → in-place `opt.step_verified`.
    pub fn train_step<O, F>(
        &mut self,
        engine: &mut GradEngine,
        opt: &mut O,
        x: &DenseTensor,
        loss_fn: F,
    ) -> ComputeResult<(f32, StepOutcome)>
    where
        O: Optimizer,
        F: FnOnce(&mut Tape, &TrackedTensor) -> ComputeResult<(f32, NodeId)>,
    {
        let mode = engine.policy().mode;
        let is_train = matches!(mode, GradMode::Train | GradMode::Checkpointed);
        let mut tape = engine.new_tape();
        let tx = tape.leaf(x.clone(), false);
        let mut leaves = Vec::with_capacity(self.param_ids.len());
        let fctx = ForwardCtx {
            mode: if is_train { ExecMode::Train } else { ExecMode::Eval },
            rng_seed: self.rng_seed,
        };
        self.rng_seed = self.rng_seed.wrapping_add(1);

        let logits = self.module.forward_train(&mut tape, &tx, fctx, &mut leaves)?;
        let (loss_val, loss_id) = loss_fn(&mut tape, &logits)?;

        if !is_train {
            return Ok((loss_val, StepOutcome::NoGrad));
        }

        if leaves.len() != self.param_ids.len() {
            return Err(ComputeError::InvalidArgument(
                "BoundModule::train_step: forward_train leaf count does not match bound ParamIds",
            ));
        }

        let bindings: Vec<(ParamId, TrackedTensor)> = self
            .param_ids
            .iter()
            .copied()
            .zip(leaves.into_iter())
            .collect();

        match engine.backward_and_accumulate_consuming(tape, loss_id, &bindings)? {
            None => Ok((
                loss_val,
                StepOutcome::Accumulating {
                    micro_step: engine.current_micro_step(),
                    accum_steps: engine.policy().accum_steps.max(1),
                },
            )),
            Some(mut gmap) => {
                if !self.frozen_ids.is_empty() {
                    let ctx = engine.ctx();
                    for &fid in &self.frozen_ids {
                        if let Some(g) = gmap.get_mut(fid) {
                            let dims: Vec<i64> =
                                (0..g.rank()).map(|i| g.dims()[i] as i64).collect();
                            *g = DenseTensor::zeros(ctx, &dims, g.dtype())?;
                        }
                    }
                }
                let mut param_entries: Vec<(ParamId, &mut DenseTensor)> = self
                    .param_ids
                    .iter()
                    .copied()
                    .zip(self.module.param_muts().into_iter())
                    .collect();
                let outcome = engine.apply_grads(&mut param_entries, &mut gmap, opt)?;
                Ok((loss_val, outcome))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use synop_autograd::{AdamW, AdamWConfig, GradEngine, GradPolicy, StepOutcome};
    use synop_compute::{ComputeContext, DenseTensor};

    use super::*;
    use crate::layers::{Linear, SplitMix64};
    use crate::module::{Activation, Sequential};

    #[test]
    fn bound_sequential_trains_and_respects_freeze() {
        let ctx = ComputeContext::cpu(2).expect("ctx");
        let mut r1 = SplitMix64::new(7);
        let mut r2 = SplitMix64::new(13);

        let seq = Sequential::new(vec![])
            .push(Linear::new_with_bias(&ctx, 4, 8, &mut r1).expect("fc1"))
            .push(Activation::relu())
            .push(Linear::new_with_bias(&ctx, 8, 3, &mut r2).expect("fc2"));

        let mut model = BoundModule::new(seq);
        assert_eq!(model.param_ids().len(), 4);
        let fc1_w_id = model.param_id_by_name("0.weight").expect("0.weight");
        let fc1_w_before = model.param_refs()[0].to_f32_vec(&ctx).expect("before");
        model.freeze(fc1_w_id);

        let mut opt = AdamW::new(
            Arc::clone(&ctx),
            &model.param_refs(),
            AdamWConfig {
                lr: 0.05,
                weight_decay: 0.0,
                ..Default::default()
            },
        )
        .expect("opt");

        let policy = GradPolicy::default().with_clip_l2(5.0).expect("clip");
        let mut engine = GradEngine::with_policy(Arc::clone(&ctx), policy);

        let xb = DenseTensor::from_f32_slice(&ctx, &[2, 4], &[0.5, -0.2, 0.8, 0.1, -0.3, 0.7, 0.2, 0.9])
            .expect("xb");
        let yb = DenseTensor::from_u32_slice(&ctx, &[2], &[0, 2]).expect("yb");

        let (loss1, out1) = model
            .train_step(&mut engine, &mut opt, &xb, |tape, logits| {
                tape.cross_entropy_loss(logits, &yb)
            })
            .expect("step 1");
        assert!(matches!(out1, StepOutcome::Applied { step_count: 1, .. }));

        let (loss2, _) = model
            .train_step(&mut engine, &mut opt, &xb, |tape, logits| {
                tape.cross_entropy_loss(logits, &yb)
            })
            .expect("step 2");
        assert!(loss2 < loss1, "expected loss to decrease: {loss1} -> {loss2}");

        let fc1_w_after = model.param_refs()[0].to_f32_vec(&ctx).expect("after");
        assert_eq!(fc1_w_before, fc1_w_after, "frozen parameter must not change");
    }
}
