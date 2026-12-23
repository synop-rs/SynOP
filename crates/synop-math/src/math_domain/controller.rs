//! Heterogeneous multi-parameter Mathematical Domain Controller (`MathDomainController`).
//!
//! Registers arbitrary [`MathSpace`] and [`RiemannianSpace`] contracts per [`ParamId`],
//! audits axiom compliance across mixed branches (`Algebra`, `Geometry`, `Analysis`, `Probability`),
//! repairs manifold drift via exact projection, and executes space-aware updates from [`Differential`].

use std::collections::HashMap;
use std::sync::Arc;

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

use crate::differential::Differential;
use crate::engine::ParamId;
use crate::math_hierarchy::{MathBranch, MathSpace, RiemannianSpace};

use super::{f64_to_tensor, tensor_dims_i64, tensor_to_f64};

/// Per-parameter entry inside [`DomainAuditReport`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DomainAuditEntry {
    pub param_id: ParamId,
    pub param_name: String,
    pub space_name: &'static str,
    pub branch: MathBranch,
    pub valid: bool,
}

/// Summary of auditing all registered parameters against their declared mathematical spaces.
#[derive(Clone, Debug)]
pub struct DomainAuditReport {
    pub all_valid: bool,
    pub entries: Vec<DomainAuditEntry>,
}

impl DomainAuditReport {
    /// Returns only the parameters that violated their space axioms.
    pub fn violations(&self) -> Vec<&DomainAuditEntry> {
        self.entries.iter().filter(|e| !e.valid).collect()
    }
}

enum RegisteredSpace {
    AxiomOnly(Box<dyn MathSpace + Send + Sync>),
    Riemannian(Arc<dyn RiemannianSpace + Send + Sync>),
}

impl RegisteredSpace {
    fn as_math_space(&self) -> &(dyn MathSpace + Send + Sync) {
        match self {
            Self::AxiomOnly(s) => s.as_ref(),
            Self::Riemannian(r) => r.as_ref(),
        }
    }
}

struct ControlledParam {
    name: String,
    space: RegisteredSpace,
    tol: f64,
}

/// Central controller governing mathematical space contracts for heterogeneous model parameters.
pub struct MathDomainController {
    default_tol: f64,
    registry: HashMap<ParamId, ControlledParam>,
    order: Vec<ParamId>,
}

impl MathDomainController {
    pub fn new(default_tol: f64) -> ComputeResult<Self> {
        if !default_tol.is_finite() || default_tol < 0.0 {
            return Err(ComputeError::InvalidArgument(
                "MathDomainController::new: default_tol must be finite and >= 0",
            ));
        }
        Ok(Self {
            default_tol,
            registry: HashMap::new(),
            order: Vec::new(),
        })
    }

    pub const fn default_tol(&self) -> f64 {
        self.default_tol
    }

    pub fn len(&self) -> usize {
        self.registry.len()
    }

    pub fn is_empty(&self) -> bool {
        self.registry.is_empty()
    }

    /// Registers an axiom-checked mathematical space (e.g. `PrimeField`, `SO3`, `Domain`, `Dirichlet`)
    /// for `param_id`.
    pub fn register_space<S>(&mut self, param_id: ParamId, name: impl Into<String>, space: S)
    where
        S: MathSpace + Send + Sync + 'static,
    {
        self.register_space_with_tol(param_id, name, space, self.default_tol);
    }

    pub fn register_space_with_tol<S>(
        &mut self,
        param_id: ParamId,
        name: impl Into<String>,
        space: S,
        tol: f64,
    ) where
        S: MathSpace + Send + Sync + 'static,
    {
        if !self.registry.contains_key(&param_id) {
            self.order.push(param_id);
        }
        self.registry.insert(
            param_id,
            ControlledParam {
                name: name.into(),
                space: RegisteredSpace::AxiomOnly(Box::new(space)),
                tol,
            },
        );
    }

    /// Registers a smooth [`RiemannianSpace`] (e.g. `Manifold::Sphere`, `PoincareBall`,
    /// `StiefelManifold`, `SpaceSpec`) supporting audit, projection repair, and Riemannian steps.
    pub fn register_riemannian<S>(&mut self, param_id: ParamId, name: impl Into<String>, space: S)
    where
        S: RiemannianSpace + Send + Sync + 'static,
    {
        self.register_riemannian_with_tol(param_id, name, space, self.default_tol);
    }

    pub fn register_riemannian_with_tol<S>(
        &mut self,
        param_id: ParamId,
        name: impl Into<String>,
        space: S,
        tol: f64,
    ) where
        S: RiemannianSpace + Send + Sync + 'static,
    {
        if !self.registry.contains_key(&param_id) {
            self.order.push(param_id);
        }
        self.registry.insert(
            param_id,
            ControlledParam {
                name: name.into(),
                space: RegisteredSpace::Riemannian(Arc::new(space)),
                tol,
            },
        );
    }

    /// Registers a boxed [`RiemannianSpace`] trait object (for dynamic layer declarations).
    pub fn register_riemannian_boxed(
        &mut self,
        param_id: ParamId,
        name: impl Into<String>,
        space: Box<dyn RiemannianSpace + Send + Sync>,
        tol: f64,
    ) {
        self.register_riemannian_arc(param_id, name, Arc::from(space), tol);
    }

    /// Registers a shared `Arc<dyn RiemannianSpace>` without cloning or moving ownership.
    pub fn register_riemannian_arc(
        &mut self,
        param_id: ParamId,
        name: impl Into<String>,
        space: Arc<dyn RiemannianSpace + Send + Sync>,
        tol: f64,
    ) {
        if !self.registry.contains_key(&param_id) {
            self.order.push(param_id);
        }
        self.registry.insert(
            param_id,
            ControlledParam {
                name: name.into(),
                space: RegisteredSpace::Riemannian(space),
                tol,
            },
        );
    }

    /// Audits whether a single parameter satisfies its registered space axioms.
    /// Unregistered parameters are treated as unconstrained Euclidean (`Ok(true)`).
    pub fn audit_one(
        &self,
        ctx: &ComputeContext,
        param_id: ParamId,
        tensor: &DenseTensor,
    ) -> ComputeResult<bool> {
        let Some(entry) = self.registry.get(&param_id) else {
            return Ok(true);
        };
        let vals = tensor_to_f64(ctx, tensor)?;
        entry.space.as_math_space().contains_point(&vals, entry.tol)
    }

    /// Audits a batch of `(ParamId, &DenseTensor)` pairs and returns a structured [`DomainAuditReport`].
    pub fn audit_all(
        &self,
        ctx: &ComputeContext,
        params: &[(ParamId, &DenseTensor)],
    ) -> ComputeResult<DomainAuditReport> {
        let mut entries = Vec::with_capacity(params.len());
        let mut all_valid = true;
        for &(id, tensor) in params {
            if let Some(ctrl) = self.registry.get(&id) {
                let space = ctrl.space.as_math_space();
                let vals = tensor_to_f64(ctx, tensor)?;
                let valid = space.contains_point(&vals, ctrl.tol)?;
                if !valid {
                    all_valid = false;
                }
                entries.push(DomainAuditEntry {
                    param_id: id,
                    param_name: ctrl.name.clone(),
                    space_name: space.space_name(),
                    branch: space.branch(),
                    valid,
                });
            }
        }
        Ok(DomainAuditReport { all_valid, entries })
    }

    /// Repairs manifold drift for a registered [`RiemannianSpace`] parameter by projecting it
    /// back onto its manifold in-place. Returns `Ok(true)` if modified, `Ok(false)` if unregistered.
    pub fn repair_one(
        &self,
        ctx: &ComputeContext,
        param_id: ParamId,
        tensor: &mut DenseTensor,
    ) -> ComputeResult<bool> {
        let Some(ctrl) = self.registry.get(&param_id) else {
            return Ok(false);
        };
        let RegisteredSpace::Riemannian(space) = &ctrl.space else {
            return Err(ComputeError::InvalidArgument(
                "MathDomainController::repair_one: parameter space is not a RiemannianSpace and cannot be projected",
            ));
        };
        let dims = tensor_dims_i64(tensor);
        let dtype = tensor.dtype();
        let vals = tensor_to_f64(ctx, tensor)?;
        let projected = space.project_point(&vals)?;
        space.check_axioms(&projected, ctrl.tol)?;
        *tensor = f64_to_tensor(ctx, &dims, dtype, &projected)?;
        Ok(true)
    }

    /// Returns `true` if `param_id` is registered as a [`RiemannianSpace`].
    pub fn is_riemannian(&self, param_id: ParamId) -> bool {
        matches!(
            self.registry.get(&param_id).map(|c| &c.space),
            Some(RegisteredSpace::Riemannian(_))
        )
    }

    /// Projects all registered [`RiemannianSpace`] parameters in `params` back onto their manifolds,
    /// leaving unregistered and non-Riemannian parameters untouched. Returns the number repaired.
    pub fn repair_all(
        &self,
        ctx: &ComputeContext,
        params: &mut [(ParamId, &mut DenseTensor)],
    ) -> ComputeResult<usize> {
        let mut count = 0usize;
        for (pid, tensor) in params.iter_mut() {
            if self.is_riemannian(*pid) && self.repair_one(ctx, *pid, tensor)? {
                count += 1;
            }
        }
        Ok(count)
    }

    /// Executes a space-aware update on `tensor` using an analytic [`Differential`]'s VJP:
    /// - `RiemannianSpace`: intrinsic `riemannian_update` + post-step axiom check
    /// - `MathBranch::Algebra`: explicitly **blocked** (cannot apply differential steps to discrete algebra)
    /// - Unregistered parameter: standard Euclidean gradient step `x - lr * g`
    pub fn step_one(
        &self,
        ctx: &ComputeContext,
        param_id: ParamId,
        tensor: &mut DenseTensor,
        diff: &Differential,
        lr: f64,
    ) -> ComputeResult<()> {
        if !lr.is_finite() || lr < 0.0 {
            return Err(ComputeError::InvalidArgument(
                "MathDomainController::step_one: lr must be finite and >= 0",
            ));
        }
        let vjp = diff.vjp().ok_or(ComputeError::InvalidArgument(
            "MathDomainController::step_one: Differential carries no VJP gradient",
        ))?;
        let dims = tensor_dims_i64(tensor);
        let dtype = tensor.dtype();
        let x = tensor_to_f64(ctx, tensor)?;
        let g = tensor_to_f64(ctx, vjp)?;
        if x.len() != g.len() {
            return Err(ComputeError::InvalidArgument(
                "MathDomainController::step_one: parameter and Differential length mismatch",
            ));
        }

        let updated = match self.registry.get(&param_id) {
            None => x
                .iter()
                .zip(g.iter())
                .map(|(&xi, &gi)| xi - lr * gi)
                .collect::<Vec<f64>>(),
            Some(ctrl) => {
                if ctrl.space.as_math_space().branch() == MathBranch::Algebra {
                    return Err(ComputeError::InvalidArgument(
                        "MathDomainController::step_one: Differential step forbidden on AlgebraicSpace parameter",
                    ));
                }
                match &ctrl.space {
                    RegisteredSpace::Riemannian(rspace) => {
                        let next = rspace.riemannian_update(&x, &g, lr)?;
                        rspace.check_axioms(&next, ctrl.tol)?;
                        next
                    }
                    RegisteredSpace::AxiomOnly(mspace) => {
                        let next: Vec<f64> =
                            x.iter().zip(g.iter()).map(|(&xi, &gi)| xi - lr * gi).collect();
                        mspace.check_axioms(&next, ctrl.tol)?;
                        next
                    }
                }
            }
        };

        *tensor = f64_to_tensor(ctx, &dims, dtype, &updated)?;
        Ok(())
    }

    /// Applies [`Self::step_one`] across a batch of parameters matched by [`ParamId`], returning
    /// the number of updated parameters.
    pub fn step_all(
        &self,
        ctx: &ComputeContext,
        params: &mut [(ParamId, &mut DenseTensor)],
        diffs: &[(ParamId, Differential)],
        lr: f64,
    ) -> ComputeResult<usize> {
        let mut updated = 0usize;
        for (pid, diff) in diffs {
            if let Some((_, tensor)) = params.iter_mut().find(|(id, _)| id == pid) {
                self.step_one(ctx, *pid, tensor, diff, lr)?;
                updated += 1;
            }
        }
        Ok(updated)
    }
}
