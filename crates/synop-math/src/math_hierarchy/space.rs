//! Canonical `MathSpace` inheritance hierarchy spanning all orthogonal mathematical branches:
//! - `MathSpace` (root axiom checker)
//! - `AlgebraicSpace` (`PrimeField`, `ModRing`, `SO3`, `SE3`)
//! - `MetricSpace` → `RiemannianSpace` (`Manifold`, `SpaceSpec`, `PoincareBall`, `StiefelManifold`)
//! - `MeasureSpace` (`Domain`) → `ProbabilitySpace` (`Categorical`, `Normal`, `Dirichlet`)

use synop_compute::{ComputeError, ComputeResult};

use crate::algebra::{ModRing, PrimeField, SE3, SO3};
use crate::analysis::{Domain, NormKind, SpaceSpec, vector_distance};
use crate::geometry::{Manifold, PoincareBall, StiefelManifold};
use crate::probability::{Categorical, Dirichlet, Normal};

use super::MathBranch;

/// Root trait for every mathematical space/domain in SynOP.
pub trait MathSpace {
    fn space_name(&self) -> &'static str;
    fn branch(&self) -> MathBranch;
    fn contains_point(&self, x: &[f64], tol: f64) -> ComputeResult<bool>;

    /// Verifies that `x` satisfies this space's axioms within `tol`, returning an error on violation.
    fn check_axioms(&self, x: &[f64], tol: f64) -> ComputeResult<()> {
        if !self.contains_point(x, tol)? {
            return Err(ComputeError::InvalidArgument(
                "MathSpace::check_axioms: point violates declared space axioms",
            ));
        }
        Ok(())
    }
}

/// Branch 1 (`Algebra`): discrete rings/fields and continuous Lie groups.
pub trait AlgebraicSpace: MathSpace {
    fn is_discrete(&self) -> bool;
}

/// Branch 2 (`Geometry`, base): spaces equipped with a distance function.
pub trait MetricSpace: MathSpace {
    fn distance(&self, a: &[f64], b: &[f64]) -> ComputeResult<f64>;
}

/// Branch 2 (`Geometry`, manifold): smooth manifolds supporting projection and Riemannian updates.
pub trait RiemannianSpace: MetricSpace {
    fn project_point(&self, x: &[f64]) -> ComputeResult<Vec<f64>>;
    fn riemannian_update(&self, x: &[f64], euclid_grad: &[f64], lr: f64) -> ComputeResult<Vec<f64>>;
}

/// Branch 3/4 (`Analysis` & `Probability`): spaces equipped with a measure / volume.
pub trait MeasureSpace: MathSpace {
    fn total_measure(&self) -> Option<f64>;
}

/// Branch 4 (`Probability`): unit-measure probability spaces with log-density and entropy.
pub trait ProbabilitySpace: MeasureSpace {
    fn log_density(&self, x: &[f64]) -> ComputeResult<f64>;
    fn entropy_nats(&self) -> ComputeResult<f64>;
}

// ============================================================================
// Branch 1: Algebra Implementations
// ============================================================================

impl MathSpace for PrimeField {
    fn space_name(&self) -> &'static str {
        "PrimeField"
    }
    fn branch(&self) -> MathBranch {
        MathBranch::Algebra
    }
    fn contains_point(&self, x: &[f64], tol: f64) -> ComputeResult<bool> {
        let p = self.modulus() as f64;
        Ok(x.iter().all(|&v| {
            v.is_finite() && v >= -tol && v < p + tol && (v - v.round()).abs() <= tol
        }))
    }
}

impl AlgebraicSpace for PrimeField {
    fn is_discrete(&self) -> bool {
        true
    }
}

impl MathSpace for ModRing {
    fn space_name(&self) -> &'static str {
        "ModRing"
    }
    fn branch(&self) -> MathBranch {
        MathBranch::Algebra
    }
    fn contains_point(&self, x: &[f64], tol: f64) -> ComputeResult<bool> {
        let m = self.modulus() as f64;
        Ok(x.iter().all(|&v| {
            v.is_finite() && v >= -tol && v < m + tol && (v - v.round()).abs() <= tol
        }))
    }
}

impl AlgebraicSpace for ModRing {
    fn is_discrete(&self) -> bool {
        true
    }
}

impl MathSpace for SO3 {
    fn space_name(&self) -> &'static str {
        "SO3"
    }
    fn branch(&self) -> MathBranch {
        MathBranch::Algebra
    }
    fn contains_point(&self, x: &[f64], tol: f64) -> ComputeResult<bool> {
        if x.len() != 9 || !x.iter().all(|v| v.is_finite()) {
            return Ok(false);
        }
        for i in 0..3 {
            for j in 0..3 {
                let dot = x[i] * x[j] + x[3 + i] * x[3 + j] + x[6 + i] * x[6 + j];
                let expected = if i == j { 1.0 } else { 0.0 };
                if (dot - expected).abs() > tol {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
}

impl AlgebraicSpace for SO3 {
    fn is_discrete(&self) -> bool {
        false
    }
}

impl MathSpace for SE3 {
    fn space_name(&self) -> &'static str {
        "SE3"
    }
    fn branch(&self) -> MathBranch {
        MathBranch::Algebra
    }
    fn contains_point(&self, x: &[f64], tol: f64) -> ComputeResult<bool> {
        if x.len() != 12 || !x.iter().all(|v| v.is_finite()) {
            return Ok(false);
        }
        self.rot.contains_point(&x[..9], tol)
    }
}

impl AlgebraicSpace for SE3 {
    fn is_discrete(&self) -> bool {
        false
    }
}

// ============================================================================
// Branch 2: Geometry Implementations
// ============================================================================

impl MathSpace for Manifold {
    fn space_name(&self) -> &'static str {
        match self {
            Manifold::Euclidean => "Manifold::Euclidean",
            Manifold::Sphere => "Manifold::Sphere",
            Manifold::Simplex => "Manifold::Simplex",
            Manifold::Birkhoff { .. } => "Manifold::Birkhoff",
        }
    }
    fn branch(&self) -> MathBranch {
        MathBranch::Geometry
    }
    fn contains_point(&self, x: &[f64], tol: f64) -> ComputeResult<bool> {
        self.contains(x, tol)
    }
}

impl MetricSpace for Manifold {
    fn distance(&self, a: &[f64], b: &[f64]) -> ComputeResult<f64> {
        self.geodesic_dist(a, b)
    }
}

impl RiemannianSpace for Manifold {
    fn project_point(&self, x: &[f64]) -> ComputeResult<Vec<f64>> {
        self.project(x)
    }
    fn riemannian_update(&self, x: &[f64], euclid_grad: &[f64], lr: f64) -> ComputeResult<Vec<f64>> {
        self.riemannian_step(x, euclid_grad, lr)
    }
}

impl MathSpace for PoincareBall {
    fn space_name(&self) -> &'static str {
        "PoincareBall"
    }
    fn branch(&self) -> MathBranch {
        MathBranch::Geometry
    }
    fn contains_point(&self, x: &[f64], tol: f64) -> ComputeResult<bool> {
        self.contains(x, tol)
    }
}

impl MetricSpace for PoincareBall {
    fn distance(&self, a: &[f64], b: &[f64]) -> ComputeResult<f64> {
        self.geodesic_dist(a, b)
    }
}

impl RiemannianSpace for PoincareBall {
    fn project_point(&self, x: &[f64]) -> ComputeResult<Vec<f64>> {
        self.project(x)
    }
    fn riemannian_update(&self, x: &[f64], euclid_grad: &[f64], lr: f64) -> ComputeResult<Vec<f64>> {
        self.riemannian_step(x, euclid_grad, lr)
    }
}

impl MathSpace for StiefelManifold {
    fn space_name(&self) -> &'static str {
        "StiefelManifold"
    }
    fn branch(&self) -> MathBranch {
        MathBranch::Geometry
    }
    fn contains_point(&self, x: &[f64], tol: f64) -> ComputeResult<bool> {
        self.contains(x, tol)
    }
}

impl MetricSpace for StiefelManifold {
    fn distance(&self, a: &[f64], b: &[f64]) -> ComputeResult<f64> {
        vector_distance(a, b, NormKind::L2)
    }
}

impl RiemannianSpace for StiefelManifold {
    fn project_point(&self, x: &[f64]) -> ComputeResult<Vec<f64>> {
        self.project(x)
    }
    fn riemannian_update(&self, x: &[f64], euclid_grad: &[f64], lr: f64) -> ComputeResult<Vec<f64>> {
        self.riemannian_step(x, euclid_grad, lr)
    }
}

impl MathSpace for SpaceSpec {
    fn space_name(&self) -> &'static str {
        match self {
            SpaceSpec::Free => "SpaceSpec::Free",
            SpaceSpec::Projected(_) => "SpaceSpec::Projected",
            SpaceSpec::Intrinsic(_) => "SpaceSpec::Intrinsic",
        }
    }
    fn branch(&self) -> MathBranch {
        MathBranch::Geometry
    }
    fn contains_point(&self, x: &[f64], tol: f64) -> ComputeResult<bool> {
        self.contains(x, tol)
    }
}

impl MetricSpace for SpaceSpec {
    fn distance(&self, a: &[f64], b: &[f64]) -> ComputeResult<f64> {
        match self {
            SpaceSpec::Intrinsic(m) => m.geodesic_dist(a, b),
            _ => vector_distance(a, b, NormKind::L2),
        }
    }
}

impl RiemannianSpace for SpaceSpec {
    fn project_point(&self, x: &[f64]) -> ComputeResult<Vec<f64>> {
        match self {
            SpaceSpec::Free => Ok(x.to_vec()),
            SpaceSpec::Projected(d) => d.project(x),
            SpaceSpec::Intrinsic(m) => m.project(x),
        }
    }
    fn riemannian_update(&self, x: &[f64], euclid_grad: &[f64], lr: f64) -> ComputeResult<Vec<f64>> {
        self.apply_step(x, euclid_grad, lr)
    }
}

// ============================================================================
// Branch 3: Analysis Implementations
// ============================================================================

impl MathSpace for Domain {
    fn space_name(&self) -> &'static str {
        "Domain"
    }
    fn branch(&self) -> MathBranch {
        MathBranch::Analysis
    }
    fn contains_point(&self, x: &[f64], tol: f64) -> ComputeResult<bool> {
        self.contains(x, tol)
    }
}

impl MeasureSpace for Domain {
    fn total_measure(&self) -> Option<f64> {
        self.measure()
    }
}

// ============================================================================
// Branch 4: Probability Implementations
// ============================================================================

impl MathSpace for Categorical {
    fn space_name(&self) -> &'static str {
        "Categorical"
    }
    fn branch(&self) -> MathBranch {
        MathBranch::Probability
    }
    fn contains_point(&self, x: &[f64], tol: f64) -> ComputeResult<bool> {
        if x.len() != 1 || !x[0].is_finite() {
            return Ok(false);
        }
        let k = x[0].round();
        Ok((x[0] - k).abs() <= tol && k >= 0.0 && (k as usize) < self.dim())
    }
}

impl MeasureSpace for Categorical {
    fn total_measure(&self) -> Option<f64> {
        Some(1.0)
    }
}

impl ProbabilitySpace for Categorical {
    fn log_density(&self, x: &[f64]) -> ComputeResult<f64> {
        if x.len() != 1 {
            return Err(ComputeError::InvalidArgument(
                "Categorical::log_density: expected 1D category index",
            ));
        }
        self.log_prob(x[0].round() as usize)
    }
    fn entropy_nats(&self) -> ComputeResult<f64> {
        self.entropy()
    }
}

impl MathSpace for Normal {
    fn space_name(&self) -> &'static str {
        "Normal"
    }
    fn branch(&self) -> MathBranch {
        MathBranch::Probability
    }
    fn contains_point(&self, x: &[f64], _tol: f64) -> ComputeResult<bool> {
        Ok(x.len() == 1 && x[0].is_finite())
    }
}

impl MeasureSpace for Normal {
    fn total_measure(&self) -> Option<f64> {
        Some(1.0)
    }
}

impl ProbabilitySpace for Normal {
    fn log_density(&self, x: &[f64]) -> ComputeResult<f64> {
        if x.len() != 1 {
            return Err(ComputeError::InvalidArgument(
                "Normal::log_density: expected 1D scalar point",
            ));
        }
        self.log_pdf(x[0])
    }
    fn entropy_nats(&self) -> ComputeResult<f64> {
        Ok(self.entropy())
    }
}

impl MathSpace for Dirichlet {
    fn space_name(&self) -> &'static str {
        "Dirichlet"
    }
    fn branch(&self) -> MathBranch {
        MathBranch::Probability
    }
    fn contains_point(&self, x: &[f64], tol: f64) -> ComputeResult<bool> {
        if x.len() != self.dim() || !x.iter().all(|v| v.is_finite()) {
            return Ok(false);
        }
        let pos = x.iter().all(|&v| v > -tol);
        let sum: f64 = x.iter().sum();
        Ok(pos && (sum - 1.0).abs() <= tol)
    }
}

impl MeasureSpace for Dirichlet {
    fn total_measure(&self) -> Option<f64> {
        Some(1.0)
    }
}

impl ProbabilitySpace for Dirichlet {
    fn log_density(&self, x: &[f64]) -> ComputeResult<f64> {
        self.log_pdf(x)
    }
    fn entropy_nats(&self) -> ComputeResult<f64> {
        self.entropy()
    }
}
