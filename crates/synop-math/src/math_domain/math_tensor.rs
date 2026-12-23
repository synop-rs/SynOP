//! Axiom-verified [`MathTensor<S>`] binding a pure [`DenseTensor`] to a mathematical space `S: MathSpace`.

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

use crate::differential::Differential;
use crate::math_hierarchy::{
    MathBranch, MathBridge, MathSpace, MetricSpace, ProbabilitySpace, RiemannianSpace,
};

use super::{f64_to_tensor, tensor_dims_i64, tensor_to_f64};

/// A tensor mathematically certified to belong to space `S: MathSpace` within tolerance `tol`.
///
/// Operations that stay inside `MathTensor<S>` (`try_map`, `try_binary`, `riemannian_step`,
/// `lift_via`) automatically reject any output that leaves the declared axiom system.
/// Call [`MathTensor::into_raw`] at any time to drop domain constraints and compute freely on
/// plain [`DenseTensor`].
#[derive(Clone)]
pub struct MathTensor<S: MathSpace> {
    tensor: DenseTensor,
    space: S,
    tol: f64,
}

impl<S: MathSpace> MathTensor<S> {
    /// Wraps `tensor` in mathematical space `S` after strictly verifying `S::check_axioms`.
    pub fn try_new(
        ctx: &ComputeContext,
        tensor: DenseTensor,
        space: S,
        tol: f64,
    ) -> ComputeResult<Self> {
        if !tol.is_finite() || tol < 0.0 {
            return Err(ComputeError::InvalidArgument(
                "MathTensor::try_new: tol must be finite and >= 0",
            ));
        }
        let vals = tensor_to_f64(ctx, &tensor)?;
        space.check_axioms(&vals, tol)?;
        Ok(Self { tensor, space, tol })
    }

    /// Borrows the underlying raw [`DenseTensor`].
    #[inline]
    pub fn inner(&self) -> &DenseTensor {
        &self.tensor
    }

    /// Borrows the declared mathematical space `S`.
    #[inline]
    pub fn space(&self) -> &S {
        &self.space
    }

    /// Returns the mathematical branch owning this tensor's space.
    #[inline]
    pub fn branch(&self) -> MathBranch {
        self.space.branch()
    }

    /// Returns the axiom verification tolerance.
    #[inline]
    pub const fn tol(&self) -> f64 {
        self.tol
    }

    /// Releases domain guards and returns the underlying raw [`DenseTensor`].
    #[inline]
    pub fn into_raw(self) -> DenseTensor {
        self.tensor
    }

    /// Re-verifies that the tensor currently satisfies `S`'s axioms.
    pub fn verify_axioms(&self, ctx: &ComputeContext) -> ComputeResult<()> {
        let vals = tensor_to_f64(ctx, &self.tensor)?;
        self.space.check_axioms(&vals, self.tol)
    }

    /// Applies a unary tensor transform `f` and **rejects** the result if it leaves space `S`.
    pub fn try_map<F>(self, ctx: &ComputeContext, f: F) -> ComputeResult<Self>
    where
        F: FnOnce(&DenseTensor) -> ComputeResult<DenseTensor>,
    {
        let next = f(&self.tensor)?;
        Self::try_new(ctx, next, self.space, self.tol)
    }

    /// Applies a binary tensor transform `f(self, other)` and **rejects** the result if it leaves space `S`.
    pub fn try_binary<F>(&self, other: &Self, ctx: &ComputeContext, f: F) -> ComputeResult<Self>
    where
        S: Clone,
        F: FnOnce(&DenseTensor, &DenseTensor) -> ComputeResult<DenseTensor>,
    {
        let next = f(&self.tensor, &other.tensor)?;
        Self::try_new(ctx, next, self.space.clone(), self.tol)
    }

    /// Lifts this `MathTensor<S>` across a cross-branch [`MathBridge<S, Dst>`] into `MathTensor<Dst>`,
    /// verifying source axioms, applying the bridge morphism, and verifying target axioms.
    pub fn lift_via<Dst, B>(
        &self,
        ctx: &ComputeContext,
        bridge: &B,
        dst_dims: &[i64],
        dst_tol: f64,
    ) -> ComputeResult<MathTensor<Dst>>
    where
        Dst: MathSpace + Clone,
        B: MathBridge<S, Dst>,
    {
        let src_vals = tensor_to_f64(ctx, &self.tensor)?;
        let dst_vals = bridge.verified_transform(&src_vals, self.tol.max(dst_tol))?;
        let dst_tensor = f64_to_tensor(ctx, dst_dims, self.tensor.dtype(), &dst_vals)?;
        MathTensor::try_new(ctx, dst_tensor, bridge.target_space().clone(), dst_tol)
    }
}

impl<S: MetricSpace> MathTensor<S> {
    /// Computes the intrinsic metric / geodesic distance $d_S(\text{self}, \text{other})$.
    pub fn distance_to(&self, other: &Self, ctx: &ComputeContext) -> ComputeResult<f64> {
        let a = tensor_to_f64(ctx, &self.tensor)?;
        let b = tensor_to_f64(ctx, &other.tensor)?;
        self.space.distance(&a, &b)
    }
}

impl<S: RiemannianSpace> MathTensor<S> {
    /// Projects an arbitrary raw `DenseTensor` onto Riemannian space `S` and wraps it as an
    /// axiom-verified `MathTensor<S>`.
    pub fn project_into(
        ctx: &ComputeContext,
        tensor: DenseTensor,
        space: S,
        tol: f64,
    ) -> ComputeResult<Self> {
        let dims = tensor_dims_i64(&tensor);
        let dtype = tensor.dtype();
        let raw = tensor_to_f64(ctx, &tensor)?;
        let projected = space.project_point(&raw)?;
        let proj_tensor = f64_to_tensor(ctx, &dims, dtype, &projected)?;
        Self::try_new(ctx, proj_tensor, space, tol)
    }

    /// Performs an intrinsic Riemannian gradient descent step staying strictly on manifold `S`.
    pub fn riemannian_step(
        &self,
        ctx: &ComputeContext,
        euclid_grad: &DenseTensor,
        lr: f64,
    ) -> ComputeResult<Self>
    where
        S: Clone,
    {
        let dims = tensor_dims_i64(&self.tensor);
        let dtype = self.tensor.dtype();
        let x = tensor_to_f64(ctx, &self.tensor)?;
        let g = tensor_to_f64(ctx, euclid_grad)?;
        let updated = self.space.riemannian_update(&x, &g, lr)?;
        let next_tensor = f64_to_tensor(ctx, &dims, dtype, &updated)?;
        Self::try_new(ctx, next_tensor, self.space.clone(), self.tol)
    }

    /// Performs an intrinsic Riemannian update directly from an analytic [`Differential`]'s VJP.
    pub fn riemannian_step_from_diff(
        &self,
        ctx: &ComputeContext,
        diff: &Differential,
        lr: f64,
    ) -> ComputeResult<Self>
    where
        S: Clone,
    {
        let vjp = diff.vjp().ok_or(ComputeError::InvalidArgument(
            "MathTensor::riemannian_step_from_diff: Differential has no VJP gradient",
        ))?;
        self.riemannian_step(ctx, vjp, lr)
    }
}

impl<S: ProbabilitySpace> MathTensor<S> {
    /// Evaluates the exact log-density $\ln p(x)$ of this point under probability space `S`.
    pub fn log_density(&self, ctx: &ComputeContext) -> ComputeResult<f64> {
        let x = tensor_to_f64(ctx, &self.tensor)?;
        self.space.log_density(&x)
    }

    /// Returns the exact entropy (in nats) of probability space `S`.
    pub fn entropy_nats(&self) -> ComputeResult<f64> {
        self.space.entropy_nats()
    }
}
