//! First-class Analysis Engine (`AnalysisEngine`, `ParamId`, `GradPolicy`, `GradHook`, `GradMap`).
//!
//! Unifies reverse-mode VJP (`Tape`), forward-mode & higher-order differentiation (`DualTensor`),
//! numerical integration & ODE solvers (`calculus.rs`), micro-batch accumulation, hooks, and
//! `VerifiedGrads` finite-value verification under a single mathematical analysis engine.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_dtype::PositiveF32;

use crate::optim::{GradAccumulator, GradScaler, Optimizer, VerifiedGrads};
use crate::tape::{NodeId, Tape, TrackedTensor};

static NEXT_PARAM_ID: AtomicU64 = AtomicU64::new(1);

/// Stable, globally unique identifier for a trainable parameter.
///
/// Replaces fragile index-based matching between `forward_train` leaves and `param_muts()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ParamId(u64);

impl ParamId {
    /// Allocates a fresh unique parameter identifier.
    #[inline]
    pub fn next() -> Self {
        Self(NEXT_PARAM_ID.fetch_add(1, Ordering::Relaxed))
    }

    /// Reconstructs a `ParamId` from a raw `u64` value (for FFI/serialization).
    #[inline]
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    /// Returns the raw numeric identifier.
    #[inline]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Execution mode for the gradient engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GradMode {
    Train,
    NoGrad,
    Inference,
    Checkpointed,
}

/// Engine policy when a `NaN` or `±Inf` gradient is encountered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NonFinitePolicy {
    /// Rejects the optimizer update cleanly without mutating weights and returns
    /// [`StepOutcome::SkippedNonFinite`].
    RejectStep,
    /// Immediately propagates `Err(ComputeError::NonFinite { .. })`.
    StrictError,
}

/// Gradient clipping policy applied inside `VerifiedGrads` single-pass verification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClipPolicy {
    None,
    GlobalL2(PositiveF32),
}

/// Declarative configuration controlling [`GradEngine`] behavior.
#[derive(Clone, Debug)]
pub struct GradPolicy {
    pub mode: GradMode,
    pub non_finite: NonFinitePolicy,
    pub clip: ClipPolicy,
    pub accum_steps: usize,
    pub use_grad_scaler: bool,
    pub init_loss_scale: f32,
}

impl Default for GradPolicy {
    fn default() -> Self {
        Self {
            mode: GradMode::Train,
            non_finite: NonFinitePolicy::RejectStep,
            clip: ClipPolicy::None,
            accum_steps: 1,
            use_grad_scaler: false,
            init_loss_scale: 65_536.0,
        }
    }
}

impl GradPolicy {
    pub fn with_mode(mut self, mode: GradMode) -> Self {
        self.mode = mode;
        self
    }

    pub fn with_non_finite(mut self, non_finite: NonFinitePolicy) -> Self {
        self.non_finite = non_finite;
        self
    }

    pub fn with_clip_l2(mut self, max_norm: f32) -> ComputeResult<Self> {
        let pos = PositiveF32::try_new(max_norm)
            .map_err(|_| ComputeError::InvalidArgument("GradPolicy::with_clip_l2: max_norm must be finite > 0"))?;
        self.clip = ClipPolicy::GlobalL2(pos);
        Ok(self)
    }

    pub fn with_accum_steps(mut self, accum_steps: usize) -> ComputeResult<Self> {
        if accum_steps == 0 {
            return Err(ComputeError::InvalidArgument(
                "GradPolicy::with_accum_steps: accum_steps must be >= 1",
            ));
        }
        self.accum_steps = accum_steps;
        Ok(self)
    }

    pub fn with_grad_scaler(mut self, enabled: bool, init_loss_scale: f32) -> Self {
        self.use_grad_scaler = enabled;
        if init_loss_scale.is_finite() && init_loss_scale > 0.0 {
            self.init_loss_scale = init_loss_scale;
        }
        self
    }
}

/// Hook invoked on a parameter's gradient after backward/accumulation and before finite verification.
///
/// Ideal for distributed AllReduce, gradient masking, or telemetry without rewriting model loops.
pub type GradHook =
    Arc<dyn Fn(&ComputeContext, ParamId, &mut DenseTensor) -> ComputeResult<()> + Send + Sync>;

/// Deterministic, `ParamId`-keyed collection of gradients produced by [`GradEngine`].
#[derive(Clone, Default)]
pub struct GradMap {
    entries: Vec<(ParamId, DenseTensor)>,
}

impl core::fmt::Debug for GradMap {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let ids: Vec<u64> = self.entries.iter().map(|(id, _)| id.as_u64()).collect();
        f.debug_struct("GradMap")
            .field("len", &self.entries.len())
            .field("param_ids", &ids)
            .finish()
    }
}

impl GradMap {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub fn insert(&mut self, id: ParamId, grad: DenseTensor) {
        if let Some((_, existing)) = self.entries.iter_mut().find(|(k, _)| *k == id) {
            *existing = grad;
        } else {
            self.entries.push((id, grad));
        }
    }

    pub fn get(&self, id: ParamId) -> Option<&DenseTensor> {
        self.entries.iter().find(|(k, _)| *k == id).map(|(_, v)| v)
    }

    pub fn get_mut(&mut self, id: ParamId) -> Option<&mut DenseTensor> {
        self.entries
            .iter_mut()
            .find(|(k, _)| *k == id)
            .map(|(_, v)| v)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (ParamId, &DenseTensor)> {
        self.entries.iter().map(|(k, v)| (*k, v))
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = (ParamId, &mut DenseTensor)> {
        self.entries.iter_mut().map(|(k, v)| (*k, v))
    }

    /// Reorders gradients to match `target_ids` strictly by [`ParamId`].
    pub fn take_ordered(&mut self, target_ids: &[ParamId]) -> ComputeResult<Vec<DenseTensor>> {
        let mut by_id: HashMap<ParamId, DenseTensor> = self.entries.drain(..).collect();
        let mut ordered = Vec::with_capacity(target_ids.len());
        for &id in target_ids {
            let g = by_id.remove(&id).ok_or(ComputeError::InvalidArgument(
                "GradMap::take_ordered: missing gradient for ParamId",
            ))?;
            ordered.push(g);
        }
        Ok(ordered)
    }
}

/// Outcome of a [`GradEngine`] optimization step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StepOutcome {
    /// Gradients passed verification and optimizer mutated parameters in-place.
    Applied { grad_norm: f32, step_count: u64 },
    /// Micro-batch gradient accumulated; waiting for remaining micro-steps.
    Accumulating {
        micro_step: usize,
        accum_steps: usize,
    },
    /// Non-finite gradient detected under [`NonFinitePolicy::RejectStep`]; weights untouched.
    SkippedNonFinite { skipped_total: u64 },
    /// Engine is in `NoGrad` or `Inference` mode; no backward or update performed.
    NoGrad,
}

/// First-class Analysis Engine unifying reverse-mode VJP, forward/higher-order differentiation,
/// numerical integration / ODE solving, accumulation, hooks, finite verification, and optimizer stepping.
pub struct AnalysisEngine {
    ctx: Arc<ComputeContext>,
    policy: GradPolicy,
    accumulator: GradAccumulator,
    accum_param_ids: Vec<ParamId>,
    micro_step: usize,
    param_hooks: HashMap<ParamId, Vec<GradHook>>,
    global_hooks: Vec<GradHook>,
    scaler: Option<GradScaler>,
    step_count: u64,
    skipped_non_finite: u64,
}

/// Alias for [`AnalysisEngine`] in calculus contexts.
pub type CalculusEngine = AnalysisEngine;

/// Backward-compatible alias for [`AnalysisEngine`] in 1st-order gradient contexts.
pub type GradEngine = AnalysisEngine;

impl AnalysisEngine {
    pub fn new(ctx: Arc<ComputeContext>) -> Self {
        Self::with_policy(ctx, GradPolicy::default())
    }

    pub fn with_policy(ctx: Arc<ComputeContext>, policy: GradPolicy) -> Self {
        let scaler = if policy.use_grad_scaler {
            Some(GradScaler::new(policy.init_loss_scale, 2.0, 0.5, 2000))
        } else {
            None
        };
        Self {
            ctx,
            policy,
            accumulator: GradAccumulator::new(),
            accum_param_ids: Vec::new(),
            micro_step: 0,
            param_hooks: HashMap::new(),
            global_hooks: Vec::new(),
            scaler,
            step_count: 0,
            skipped_non_finite: 0,
        }
    }

    pub fn ctx(&self) -> &Arc<ComputeContext> {
        &self.ctx
    }

    pub fn policy(&self) -> &GradPolicy {
        &self.policy
    }

    pub fn set_policy(&mut self, policy: GradPolicy) {
        if policy.use_grad_scaler && self.scaler.is_none() {
            self.scaler = Some(GradScaler::new(policy.init_loss_scale, 2.0, 0.5, 2000));
        } else if !policy.use_grad_scaler {
            self.scaler = None;
        }
        self.policy = policy;
    }

    pub fn step_count(&self) -> u64 {
        self.step_count
    }

    pub fn skipped_non_finite(&self) -> u64 {
        self.skipped_non_finite
    }

    pub fn current_micro_step(&self) -> usize {
        self.micro_step
    }

    /// Registers a hook executed on gradients belonging to `param_id`.
    pub fn register_param_hook(&mut self, param_id: ParamId, hook: GradHook) {
        self.param_hooks.entry(param_id).or_default().push(hook);
    }

    /// Registers a hook executed on every parameter gradient in deterministic order.
    pub fn register_global_hook(&mut self, hook: GradHook) {
        self.global_hooks.push(hook);
    }

    pub fn clear_hooks(&mut self) {
        self.param_hooks.clear();
        self.global_hooks.clear();
    }

    /// Resets any partially accumulated micro-batch gradients.
    pub fn zero_grad(&mut self) {
        self.accumulator = GradAccumulator::new();
        self.accum_param_ids.clear();
        self.micro_step = 0;
    }

    /// Creates a fresh [`Tape`] bound to this engine's [`ComputeContext`].
    pub fn new_tape(&self) -> Tape {
        Tape::new(Arc::clone(&self.ctx))
    }

    /// Runs reverse-mode backward on `tape`, accumulates micro-batch gradients, and runs hooks
    /// once `policy.accum_steps` micro-batches have been collected.
    ///
    /// Returns `Ok(None)` while still accumulating or when in `NoGrad`/`Inference` mode.
    pub fn backward_and_accumulate(
        &mut self,
        tape: &Tape,
        loss_id: NodeId,
        bindings: &[(ParamId, TrackedTensor)],
    ) -> ComputeResult<Option<GradMap>> {
        if matches!(self.policy.mode, GradMode::NoGrad | GradMode::Inference) {
            return Ok(None);
        }

        let grads = tape.backward_from_loss(loss_id)?;
        self.collect_and_accumulate(&grads, bindings)
    }

    /// Consuming variant of [`Self::backward_and_accumulate`] that releases each tape node's saved
    /// forward activations and intermediate gradients immediately during the reverse sweep.
    pub fn backward_and_accumulate_consuming(
        &mut self,
        tape: Tape,
        loss_id: NodeId,
        bindings: &[(ParamId, TrackedTensor)],
    ) -> ComputeResult<Option<GradMap>> {
        if matches!(self.policy.mode, GradMode::NoGrad | GradMode::Inference) {
            return Ok(None);
        }

        let grads = tape.into_backward_from_loss(loss_id)?;
        self.collect_and_accumulate(&grads, bindings)
    }

    fn collect_and_accumulate(
        &mut self,
        grads: &crate::tape::GradStore,
        bindings: &[(ParamId, TrackedTensor)],
    ) -> ComputeResult<Option<GradMap>> {
        let mut micro_ids = Vec::with_capacity(bindings.len());
        let mut micro_grads = Vec::with_capacity(bindings.len());

        for (pid, leaf) in bindings {
            let g = if let Some(found) = grads.get(leaf) {
                found.clone()
            } else {
                let dims: Vec<i64> = (0..leaf.data().rank())
                    .map(|i| leaf.data().dims()[i] as i64)
                    .collect();
                DenseTensor::zeros(&self.ctx, &dims, leaf.data().dtype())?
            };
            micro_ids.push(*pid);
            micro_grads.push(g);
        }

        let accum_steps = self.policy.accum_steps.max(1);
        if accum_steps == 1 {
            let mut gmap = GradMap::new();
            for (pid, g) in micro_ids.into_iter().zip(micro_grads.into_iter()) {
                gmap.insert(pid, g);
            }
            self.run_hooks(&mut gmap)?;
            return Ok(Some(gmap));
        }

        if self.micro_step == 0 {
            self.accum_param_ids = micro_ids;
        } else if self.accum_param_ids != micro_ids {
            return Err(ComputeError::InvalidArgument(
                "GradEngine::backward_and_accumulate: ParamId set changed across micro-batches",
            ));
        }

        self.accumulator.add_micro_grads(&self.ctx, micro_grads)?;
        self.micro_step += 1;

        if self.micro_step < accum_steps {
            return Ok(None);
        }

        let mean_grads = self.accumulator.finish_mean(&self.ctx)?;
        let ids = core::mem::take(&mut self.accum_param_ids);
        self.micro_step = 0;

        let mut gmap = GradMap::new();
        for (pid, g) in ids.into_iter().zip(mean_grads.into_iter()) {
            gmap.insert(pid, g);
        }
        self.run_hooks(&mut gmap)?;
        Ok(Some(gmap))
    }

    fn run_hooks(&self, gmap: &mut GradMap) -> ComputeResult<()> {
        for (pid, grad) in gmap.iter_mut() {
            if let Some(hooks) = self.param_hooks.get(&pid) {
                for hook in hooks {
                    hook(&self.ctx, pid, grad)?;
                }
            }
            for hook in &self.global_hooks {
                hook(&self.ctx, pid, grad)?;
            }
        }
        Ok(())
    }

    /// Aligns `grad_map` to `param_entries` by [`ParamId`], verifies finiteness (and optional
    /// L2 clipping / loss scaling), and executes `opt.step_verified(...)` in-place.
    pub fn apply_grads<O: Optimizer>(
        &mut self,
        param_entries: &mut [(ParamId, &mut DenseTensor)],
        grad_map: &mut GradMap,
        opt: &mut O,
    ) -> ComputeResult<StepOutcome> {
        if matches!(self.policy.mode, GradMode::NoGrad | GradMode::Inference) {
            return Ok(StepOutcome::NoGrad);
        }

        let target_ids: Vec<ParamId> = param_entries.iter().map(|(id, _)| *id).collect();
        let mut ordered_grads = grad_map.take_ordered(&target_ids)?;
        let mut param_refs: Vec<&mut DenseTensor> = param_entries
            .iter_mut()
            .map(|(_, tensor)| &mut **tensor)
            .collect();

        if let Some(scaler) = self.scaler.as_mut() {
            let applied = scaler.step_and_update(&self.ctx, opt, &mut param_refs, &mut ordered_grads)?;
            if applied {
                self.step_count += 1;
                return Ok(StepOutcome::Applied {
                    grad_norm: 0.0,
                    step_count: self.step_count,
                });
            }
            self.skipped_non_finite += 1;
            return match self.policy.non_finite {
                NonFinitePolicy::RejectStep => Ok(StepOutcome::SkippedNonFinite {
                    skipped_total: self.skipped_non_finite,
                }),
                NonFinitePolicy::StrictError => Err(ComputeError::InvalidArgument(
                    "GradEngine: GradScaler detected overflow/non-finite gradient under StrictError policy",
                )),
            };
        }

        let verify_result = match self.policy.clip {
            ClipPolicy::None => VerifiedGrads::verify(&self.ctx, &ordered_grads),
            ClipPolicy::GlobalL2(max_norm) => {
                VerifiedGrads::clip_and_verify(&self.ctx, &mut ordered_grads, max_norm)
            }
        };

        match verify_result {
            Ok(verified) => {
                let grad_norm = verified.total_norm().get();
                opt.step_verified(&mut param_refs, verified)?;
                self.step_count += 1;
                Ok(StepOutcome::Applied {
                    grad_norm,
                    step_count: self.step_count,
                })
            }
            Err(ComputeError::NonFinite { op, index, kind }) => {
                self.skipped_non_finite += 1;
                match self.policy.non_finite {
                    NonFinitePolicy::RejectStep => Ok(StepOutcome::SkippedNonFinite {
                        skipped_total: self.skipped_non_finite,
                    }),
                    NonFinitePolicy::StrictError => Err(ComputeError::NonFinite { op, index, kind }),
                }
            }
            Err(other) => Err(other),
        }
    }

    /// Executes a complete engine-controlled step (tape creation → forward/loss → backward →
    /// accumulation → hooks → `VerifiedGrads` → `opt.step_verified`).
    pub fn run_step<O, F>(
        &mut self,
        param_entries: &mut [(ParamId, &mut DenseTensor)],
        opt: &mut O,
        forward_loss: F,
    ) -> ComputeResult<(f32, StepOutcome)>
    where
        O: Optimizer,
        F: FnOnce(&mut Tape, &[(ParamId, TrackedTensor)]) -> ComputeResult<(f32, NodeId)>,
    {
        let mut tape = self.new_tape();
        let req_grad = !matches!(self.policy.mode, GradMode::NoGrad | GradMode::Inference);
        let bindings: Vec<(ParamId, TrackedTensor)> = param_entries
            .iter()
            .map(|(pid, tensor)| (*pid, tape.leaf((*tensor).clone(), req_grad)))
            .collect();

        let (loss_val, loss_id) = forward_loss(&mut tape, &bindings)?;
        if !req_grad {
            return Ok((loss_val, StepOutcome::NoGrad));
        }

        match self.backward_and_accumulate_consuming(tape, loss_id, &bindings)? {
            None => Ok((
                loss_val,
                StepOutcome::Accumulating {
                    micro_step: self.micro_step,
                    accum_steps: self.policy.accum_steps.max(1),
                },
            )),
            Some(mut gmap) => {
                let outcome = self.apply_grads(param_entries, &mut gmap, opt)?;
                Ok((loss_val, outcome))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optim::{AdamW, AdamWConfig};

    #[test]
    fn param_id_monotonic_and_unique() {
        let a = ParamId::next();
        let b = ParamId::next();
        assert_ne!(a, b);
        assert!(b.as_u64() > a.as_u64());
    }

    #[test]
    fn grad_engine_accumulation_hook_and_step() {
        let ctx = ComputeContext::cpu(2).expect("cpu ctx");
        let mut w = DenseTensor::from_f32_slice(&ctx, &[2, 2], &[1.0, 2.0, 3.0, 4.0]).expect("w");
        let pid = ParamId::next();
        let mut opt = AdamW::new(
            Arc::clone(&ctx),
            &[&w],
            AdamWConfig {
                lr: 0.1,
                weight_decay: 0.0,
                ..Default::default()
            },
        )
        .expect("opt");

        let policy = GradPolicy::default()
            .with_accum_steps(2)
            .expect("accum")
            .with_clip_l2(5.0)
            .expect("clip");
        let mut engine = GradEngine::with_policy(Arc::clone(&ctx), policy);

        let hook_calls = Arc::new(AtomicU64::new(0));
        let hc = Arc::clone(&hook_calls);
        engine.register_param_hook(
            pid,
            Arc::new(move |_ctx, _id, _g| {
                hc.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }),
        );

        let target = DenseTensor::from_f32_slice(&ctx, &[2, 2], &[0.0, 0.0, 0.0, 0.0]).expect("t");
        let mut entries = vec![(pid, &mut w)];
        let (_, out1) = engine
            .run_step(&mut entries, &mut opt, |tape, bindings| {
                tape.mse_loss(&bindings[0].1, &target)
            })
            .expect("step 1");
        assert_eq!(
            out1,
            StepOutcome::Accumulating {
                micro_step: 1,
                accum_steps: 2
            }
        );
        assert_eq!(hook_calls.load(Ordering::Relaxed), 0);

        let (_, out2) = engine
            .run_step(&mut entries, &mut opt, |tape, bindings| {
                tape.mse_loss(&bindings[0].1, &target)
            })
            .expect("step 2");
        assert!(matches!(out2, StepOutcome::Applied { step_count: 1, .. }));
        assert_eq!(hook_calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn grad_engine_rejects_non_finite_hook_gradient() {
        let ctx = ComputeContext::cpu(2).expect("cpu ctx");
        let mut w = DenseTensor::from_f32_slice(&ctx, &[2], &[1.0, 2.0]).expect("w");
        let orig = w.to_f32_vec(&ctx).expect("orig");
        let target = DenseTensor::from_f32_slice(&ctx, &[2], &[0.0, 0.0]).expect("t");
        let pid = ParamId::next();
        let mut opt = AdamW::new(Arc::clone(&ctx), &[&w], AdamWConfig::default()).expect("opt");

        let mut engine = GradEngine::with_policy(
            Arc::clone(&ctx),
            GradPolicy::default().with_non_finite(NonFinitePolicy::RejectStep),
        );
        engine.register_param_hook(
            pid,
            Arc::new(|ctx, _id, g| {
                *g = DenseTensor::from_f32_slice(ctx, &[2], &[f32::NAN, 1.0])?;
                Ok(())
            }),
        );

        let mut entries = vec![(pid, &mut w)];
        let (_, outcome) = engine
            .run_step(&mut entries, &mut opt, |tape, bindings| {
                tape.mse_loss(&bindings[0].1, &target)
            })
            .expect("rejected cleanly");
        assert_eq!(
            outcome,
            StepOutcome::SkippedNonFinite { skipped_total: 1 }
        );
        assert_eq!(w.to_f32_vec(&ctx).expect("after"), orig);
    }
}
