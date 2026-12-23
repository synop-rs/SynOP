//! Bridge between `synop-nn` (`Module` / `UnaryModule` / `Sequential`) and
//! `synop_math::GradEngine`.
//!
//! Provides [`Parameter`] and [`BoundModule<M>`] so any `UnaryModule` gets stable [`ParamId`]s,
//! freeze/unfreeze control, named parameter hook lookup, and one-call `GradEngine`-controlled
//! `train_step` with zero manual `leaves` matching or weight cloning.

use std::collections::HashSet;

use synop_math::{
    Differential, DomainAuditReport, GradEngine, GradMode, MathDomainController, MathSpace,
    NodeId, Optimizer, ParamId, RiemannianSpace, StepOutcome, Tape, TrackedTensor,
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
    domain_controller: Option<MathDomainController>,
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
            domain_controller: None,
        }
    }

    /// Constructs a `BoundModule` and automatically binds any mathematical domain contracts
    /// declared by the module tree via `Module::default_domain_specs("")`.
    pub fn new_with_module_domains(module: M, tol: f64) -> ComputeResult<Self> {
        let specs = module.default_domain_specs("");
        let mut bm = Self::new(module);
        if !specs.is_empty() {
            let mut ctrl = MathDomainController::new(tol)?;
            for (path, rspace) in specs {
                if let Some(pid) = bm.param_id_by_name(&path) {
                    ctrl.register_riemannian_boxed(pid, path, rspace, tol);
                }
            }
            bm.domain_controller = Some(ctrl);
        }
        Ok(bm)
    }

    /// Attaches a pre-configured [`MathDomainController`] governing parameter space contracts.
    pub fn with_domain_controller(mut self, controller: MathDomainController) -> Self {
        self.domain_controller = Some(controller);
        self
    }

    pub fn domain_controller(&self) -> Option<&MathDomainController> {
        self.domain_controller.as_ref()
    }

    pub fn domain_controller_mut(&mut self) -> Option<&mut MathDomainController> {
        self.domain_controller.as_mut()
    }

    /// Binds a named parameter to an axiom-checked [`MathSpace`] (auto-creating a controller if needed).
    pub fn bind_param_space<S>(
        &mut self,
        name: &str,
        space: S,
        tol: f64,
    ) -> ComputeResult<ParamId>
    where
        S: MathSpace + Send + Sync + 'static,
    {
        let pid = self.param_id_by_name(name).ok_or(ComputeError::InvalidArgument(
            "BoundModule::bind_param_space: parameter name not found",
        ))?;
        let ctrl = match self.domain_controller.as_mut() {
            Some(c) => c,
            None => {
                self.domain_controller = Some(MathDomainController::new(tol)?);
                self.domain_controller.as_mut().expect("just inserted")
            }
        };
        ctrl.register_space_with_tol(pid, name, space, tol);
        Ok(pid)
    }

    /// Binds a named parameter to a smooth [`RiemannianSpace`] supporting projection repair and
    /// intrinsic Riemannian updates.
    pub fn bind_param_riemannian<S>(
        &mut self,
        name: &str,
        space: S,
        tol: f64,
    ) -> ComputeResult<ParamId>
    where
        S: RiemannianSpace + Send + Sync + 'static,
    {
        let pid = self.param_id_by_name(name).ok_or(ComputeError::InvalidArgument(
            "BoundModule::bind_param_riemannian: parameter name not found",
        ))?;
        let ctrl = match self.domain_controller.as_mut() {
            Some(c) => c,
            None => {
                self.domain_controller = Some(MathDomainController::new(tol)?);
                self.domain_controller.as_mut().expect("just inserted")
            }
        };
        ctrl.register_riemannian_with_tol(pid, name, space, tol);
        Ok(pid)
    }

    /// Audits all domain-registered parameters against their declared mathematical space axioms.
    pub fn audit_domains(&self, ctx: &ComputeContext) -> ComputeResult<DomainAuditReport> {
        let Some(ctrl) = self.domain_controller.as_ref() else {
            return Ok(DomainAuditReport {
                all_valid: true,
                entries: Vec::new(),
            });
        };
        let refs = self.module.param_refs();
        let pairs: Vec<(ParamId, &DenseTensor)> = self
            .param_ids
            .iter()
            .copied()
            .zip(refs.into_iter())
            .collect();
        ctrl.audit_all(ctx, &pairs)
    }

    /// Projects all registered [`RiemannianSpace`] parameters back onto their manifolds.
    pub fn repair_domains(&mut self, ctx: &ComputeContext) -> ComputeResult<usize> {
        let Some(ctrl) = self.domain_controller.as_ref() else {
            return Ok(0);
        };
        let mut pairs: Vec<(ParamId, &mut DenseTensor)> = self
            .param_ids
            .iter()
            .copied()
            .zip(self.module.param_muts().into_iter())
            .collect();
        ctrl.repair_all(ctx, &mut pairs)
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
                if let Some(ctrl) = self.domain_controller.as_ref() {
                    if matches!(outcome, StepOutcome::Applied { .. }) {
                        ctrl.repair_all(engine.ctx(), &mut param_entries)?;
                    }
                }
                Ok((loss_val, outcome))
            }
        }
    }

    /// Runs a domain-controlled Riemannian training step using the attached [`MathDomainController`]:
    /// `forward_train` → `loss_fn` → consuming backward → `Differential::from_vjp` →
    /// intrinsic `MathDomainController::step_all` → post-step `audit_domains`.
    ///
    /// Parameters registered on a [`RiemannianSpace`] receive intrinsic manifold updates
    /// (`tangent_project + retract`), unregistered parameters receive Euclidean updates,
    /// frozen parameters are skipped, and algebraic parameters are blocked from differential updates.
    pub fn train_step_riemannian<F>(
        &mut self,
        engine: &mut GradEngine,
        x: &DenseTensor,
        lr: f64,
        loss_fn: F,
    ) -> ComputeResult<(f32, DomainAuditReport)>
    where
        F: FnOnce(&mut Tape, &TrackedTensor) -> ComputeResult<(f32, NodeId)>,
    {
        if self.domain_controller.is_none() {
            return Err(ComputeError::InvalidArgument(
                "BoundModule::train_step_riemannian: no MathDomainController attached",
            ));
        }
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
            let report = self.audit_domains(engine.ctx())?;
            return Ok((loss_val, report));
        }
        if leaves.len() != self.param_ids.len() {
            return Err(ComputeError::InvalidArgument(
                "BoundModule::train_step_riemannian: leaf count mismatch",
            ));
        }
        let bindings: Vec<(ParamId, TrackedTensor)> = self
            .param_ids
            .iter()
            .copied()
            .zip(leaves.into_iter())
            .collect();

        if let Some(gmap) = engine.backward_and_accumulate_consuming(tape, loss_id, &bindings)? {
            let mut diffs = Vec::with_capacity(self.param_ids.len());
            for &pid in &self.param_ids {
                if self.frozen_ids.contains(&pid) {
                    continue;
                }
                if let Some(g) = gmap.get(pid) {
                    diffs.push((pid, Differential::from_vjp(g.clone())));
                }
            }
            let ctrl = self.domain_controller.as_ref().expect("checked above");
            let mut param_entries: Vec<(ParamId, &mut DenseTensor)> = self
                .param_ids
                .iter()
                .copied()
                .zip(self.module.param_muts().into_iter())
                .collect();
            ctrl.step_all(engine.ctx(), &mut param_entries, &diffs, lr)?;
        }

        let report = self.audit_domains(engine.ctx())?;
        Ok((loss_val, report))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use synop_math::{AdamW, AdamWConfig, GradEngine, GradPolicy, StepOutcome};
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

    #[test]
    fn bound_sequential_riemannian_domain_training_preserves_manifolds() {
        use synop_math::{Manifold, PoincareBall, StiefelManifold};

        let ctx = ComputeContext::cpu(2).expect("ctx");
        let mut r1 = SplitMix64::new(101);
        let mut r2 = SplitMix64::new(202);

        // Linear(4 -> 8) has weight shape [8, 4] (rows=8 >= cols=4 -> Stiefel(8, 4))
        // and bias shape [8] (-> PoincareBall(1.0)).
        // Linear(8 -> 3) has weight shape [3, 8] (-> Manifold::Sphere).
        let seq = Sequential::new(vec![])
            .push(Linear::new_with_bias(&ctx, 4, 8, &mut r1).expect("fc1"))
            .push(Activation::relu())
            .push(Linear::new_with_bias(&ctx, 8, 3, &mut r2).expect("fc2"));

        let mut model = BoundModule::new(seq);
        model
            .bind_param_riemannian("0.weight", StiefelManifold::new(8, 4).unwrap(), 1e-4)
            .expect("bind stiefel");
        model
            .bind_param_riemannian("0.bias", PoincareBall::new(1.0).unwrap(), 1e-4)
            .expect("bind poincare");
        model
            .bind_param_riemannian("2.weight", Manifold::Sphere, 1e-4)
            .expect("bind sphere");

        // Initial random weights are not yet on manifolds -> repair projects all 3
        let repaired = model.repair_domains(&ctx).expect("repair");
        assert_eq!(repaired, 3);
        assert!(model.audit_domains(&ctx).expect("audit").all_valid);

        let mut engine = GradEngine::new(Arc::clone(&ctx));
        let xb = DenseTensor::from_f32_slice(&ctx, &[2, 4], &[0.5, -0.2, 0.8, 0.1, -0.3, 0.7, 0.2, 0.9])
            .expect("xb");
        let yb = DenseTensor::from_u32_slice(&ctx, &[2], &[0, 2]).expect("yb");

        let (loss1, rep1) = model
            .train_step_riemannian(&mut engine, &xb, 0.2, |tape, logits| {
                tape.cross_entropy_loss(logits, &yb)
            })
            .expect("riemannian step 1");
        assert!(rep1.all_valid, "post-step 1 manifold violation: {:?}", rep1.violations());

        let (loss2, rep2) = model
            .train_step_riemannian(&mut engine, &xb, 0.2, |tape, logits| {
                tape.cross_entropy_loss(logits, &yb)
            })
            .expect("riemannian step 2");
        assert!(rep2.all_valid, "post-step 2 manifold violation: {:?}", rep2.violations());
        assert!(loss2 < loss1, "expected Riemannian loss decrease: {loss1} -> {loss2}");
    }
}
