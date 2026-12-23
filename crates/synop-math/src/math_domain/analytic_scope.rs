//! Analytic Domain Scope (`AnalyticScope`) — activates `Tape` and [`Differential`] strictly
//! inside an [`AnalysisEngine`] region and blocks differentiation on non-differentiable domains.

use std::sync::Arc;

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

use crate::differential::Differential;
use crate::engine::AnalysisEngine;
use crate::forward_dual::{DualTensor, jvp, kth_directional_derivative};
use crate::math_hierarchy::{MathBranch, MathSpace};
use crate::tape::{NodeId, Tape, TrackedTensor};

use super::math_tensor::MathTensor;
use super::{f64_to_tensor, tensor_dims_i64};

/// Scoped analytic region opened by [`AnalysisEngine`].
///
/// Outside `AnalyticScope`, plain [`DenseTensor`] values have zero differentiation overhead.
/// Inside `AnalyticScope`, reverse-mode VJP, forward-mode JVP, and $k$-th order derivatives
/// produce first-class [`Differential`] values, while discrete algebraic spaces are explicitly
/// blocked from differentiation.
pub struct AnalyticScope<'a> {
    engine: &'a AnalysisEngine,
    tape: Tape,
}

impl<'a> AnalyticScope<'a> {
    /// Opens a fresh analytic scope bound to `engine` and executes closure `f`.
    pub fn enter<R, F>(engine: &'a AnalysisEngine, f: F) -> ComputeResult<R>
    where
        F: FnOnce(AnalyticScope<'a>) -> ComputeResult<R>,
    {
        let scope = Self {
            engine,
            tape: Tape::new(Arc::clone(engine.ctx())),
        };
        f(scope)
    }

    /// Borrows the owning [`AnalysisEngine`].
    #[inline]
    pub fn engine(&self) -> &'a AnalysisEngine {
        self.engine
    }

    /// Borrows the underlying [`ComputeContext`].
    #[inline]
    pub fn ctx(&self) -> &Arc<ComputeContext> {
        self.engine.ctx()
    }

    /// Borrows the active reverse-mode [`Tape`].
    #[inline]
    pub fn tape(&self) -> &Tape {
        &self.tape
    }

    /// Mutably borrows the active reverse-mode [`Tape`] for recording differentiable ops.
    #[inline]
    pub fn tape_mut(&mut self) -> &mut Tape {
        &mut self.tape
    }

    /// Registers an unconstrained Euclidean [`DenseTensor`] as a differentiable leaf variable.
    pub fn track_free(&mut self, tensor: DenseTensor) -> TrackedTensor {
        self.tape.leaf(tensor, true)
    }

    /// Registers an axiom-verified [`MathTensor<S>`] as a differentiable leaf variable,
    /// **blocking** non-differentiable algebraic spaces (`MathBranch::Algebra`) with a clear error.
    pub fn track_in_space<S: MathSpace>(
        &mut self,
        mt: &MathTensor<S>,
    ) -> ComputeResult<TrackedTensor> {
        if mt.branch() == MathBranch::Algebra {
            return Err(ComputeError::InvalidArgument(
                "AnalyticScope::track_in_space: algebraic domain does not support Differential tracking; lift via a MathBridge first",
            ));
        }
        mt.verify_axioms(self.engine.ctx())?;
        Ok(self.tape.leaf(mt.inner().clone(), true))
    }

    /// Consumes this scope's tape, executes reverse-mode backpropagation from `root`
    /// with unit upstream sensitivity (`ones_like(root)`), releasing intermediate saved tensors
    /// mid-sweep, and returns one [`Differential`] per target.
    pub fn into_differentials(
        self,
        root: &TrackedTensor,
        targets: &[TrackedTensor],
    ) -> ComputeResult<Vec<Differential>> {
        let dims = tensor_dims_i64(root.data());
        let ones_f64 = vec![1.0_f64; root.data().numel()];
        let grad_out = f64_to_tensor(self.engine.ctx(), &dims, root.data().dtype(), &ones_f64)?;
        let grads = self.tape.into_backward(root, grad_out)?;
        let mut out = Vec::with_capacity(targets.len());
        for t in targets {
            let diff = grads.differential(t).ok_or(ComputeError::InvalidArgument(
                "AnalyticScope::into_differentials: target has no gradient contribution to root",
            ))?;
            out.push(diff);
        }
        Ok(out)
    }

    /// Consumes this scope's tape and backpropagates from a scalar loss [`NodeId`]
    /// (e.g. `cross_entropy_loss`, `triplet_loss`, `pair_loss`), returning one [`Differential`] per target.
    pub fn into_loss_differentials(
        self,
        loss_id: NodeId,
        targets: &[TrackedTensor],
    ) -> ComputeResult<Vec<Differential>> {
        let grads = self.tape.into_backward_from_loss(loss_id)?;
        let mut out = Vec::with_capacity(targets.len());
        for t in targets {
            let diff = grads.differential(t).ok_or(ComputeError::InvalidArgument(
                "AnalyticScope::into_loss_differentials: target has no gradient contribution to loss",
            ))?;
            out.push(diff);
        }
        Ok(out)
    }

    /// Computes a forward-mode Jacobian-vector product (JVP) and returns `(primal, Differential)`.
    pub fn forward_jvp<F>(
        &self,
        f: F,
        primal: &DenseTensor,
        tangent: &DenseTensor,
    ) -> ComputeResult<(DenseTensor, Differential)>
    where
        F: Fn(&ComputeContext, &DualTensor) -> ComputeResult<DualTensor>,
    {
        let (y, dy) = jvp(self.engine.ctx(), f, primal, tangent)?;
        Ok((y, Differential::from_jvp(dy)))
    }

    /// Computes a $k$-th order directional derivative and packages it as a `Differential`
    /// with `order = k` and tag `"kth_derivative"`.
    pub fn kth_derivative<F>(
        &self,
        f: F,
        primal: &DenseTensor,
        direction: &DenseTensor,
        order: u32,
    ) -> ComputeResult<Differential>
    where
        F: Fn(&ComputeContext, &DualTensor) -> ComputeResult<DualTensor>,
    {
        let deriv = kth_directional_derivative(
            self.engine.ctx(),
            f,
            primal,
            direction,
            order as usize,
        )?;
        Ok(Differential::new(None, Some(deriv), order, "kth_derivative"))
    }
}
