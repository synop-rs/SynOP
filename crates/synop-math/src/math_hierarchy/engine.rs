//! Canonical `MathEngine` trait covering all 5 orthogonal branches:
//! - `AlgebraEngine` (`MathBranch::Algebra`, `supports_differential = false`)
//! - `GeometryEngine` (`MathBranch::Geometry`, `supports_differential = false`)
//! - `AnalysisEngine` (`MathBranch::Analysis`, `supports_differential = true`)
//! - `ProbabilityEngine` (`MathBranch::Probability`, `supports_differential = false`)
//! - `OptimizationEngine` (`MathBranch::Optimization`, `supports_differential = false`)

use synop_compute::ComputeResult;

use crate::algebra_engine::AlgebraEngine;
use crate::engine::AnalysisEngine;
use crate::geometry::{MetricTensor, ricci_and_scalar_curvature, sectional_curvature};
use crate::probability::ProbabilityEngine;

use super::MathBranch;
use super::space::RiemannianSpace;

/// Root trait for SynOP mathematical engines declaring branch ownership and whether
/// [`crate::Differential`] tracking is enabled.
pub trait MathEngine {
    fn engine_name(&self) -> &'static str;
    fn branch(&self) -> MathBranch;
    fn supports_differential(&self) -> bool;
}

/// First-class engine for Branch 2 (`Geometry`): curvature evaluation and intrinsic manifold ops.
#[derive(Clone, Copy, Debug, Default)]
pub struct GeometryEngine;

impl GeometryEngine {
    pub const fn new() -> Self {
        Self
    }

    pub fn ricci_and_scalar<F>(
        &self,
        metric_fn: &F,
        x: &[f64],
        h: f64,
    ) -> ComputeResult<(Vec<f64>, f64)>
    where
        F: Fn(&[f64]) -> ComputeResult<MetricTensor>,
    {
        ricci_and_scalar_curvature(metric_fn, x, h)
    }

    pub fn sectional<F>(
        &self,
        metric_fn: &F,
        x: &[f64],
        u: &[f64],
        v: &[f64],
        h: f64,
    ) -> ComputeResult<f64>
    where
        F: Fn(&[f64]) -> ComputeResult<MetricTensor>,
    {
        sectional_curvature(metric_fn, x, u, v, h)
    }

    pub fn project_on<S: RiemannianSpace>(&self, space: &S, x: &[f64]) -> ComputeResult<Vec<f64>> {
        space.project_point(x)
    }
}

/// First-class engine for Branch 5 (`Optimization`): coordinates Riemannian and constrained steps.
#[derive(Clone, Copy, Debug, Default)]
pub struct OptimizationEngine;

impl OptimizationEngine {
    pub const fn new() -> Self {
        Self
    }

    pub fn riemannian_step<S: RiemannianSpace>(
        &self,
        space: &S,
        x: &[f64],
        euclid_grad: &[f64],
        lr: f64,
    ) -> ComputeResult<Vec<f64>> {
        space.riemannian_update(x, euclid_grad, lr)
    }
}

impl MathEngine for AlgebraEngine {
    fn engine_name(&self) -> &'static str {
        "AlgebraEngine"
    }
    fn branch(&self) -> MathBranch {
        MathBranch::Algebra
    }
    fn supports_differential(&self) -> bool {
        false
    }
}

impl MathEngine for GeometryEngine {
    fn engine_name(&self) -> &'static str {
        "GeometryEngine"
    }
    fn branch(&self) -> MathBranch {
        MathBranch::Geometry
    }
    fn supports_differential(&self) -> bool {
        false
    }
}

impl MathEngine for AnalysisEngine {
    fn engine_name(&self) -> &'static str {
        "AnalysisEngine"
    }
    fn branch(&self) -> MathBranch {
        MathBranch::Analysis
    }
    fn supports_differential(&self) -> bool {
        true
    }
}

impl MathEngine for ProbabilityEngine {
    fn engine_name(&self) -> &'static str {
        "ProbabilityEngine"
    }
    fn branch(&self) -> MathBranch {
        MathBranch::Probability
    }
    fn supports_differential(&self) -> bool {
        false
    }
}

impl MathEngine for OptimizationEngine {
    fn engine_name(&self) -> &'static str {
        "OptimizationEngine"
    }
    fn branch(&self) -> MathBranch {
        MathBranch::Optimization
    }
    fn supports_differential(&self) -> bool {
        false
    }
}
