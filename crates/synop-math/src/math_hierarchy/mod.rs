//! Canonical Mathematical Branch Hierarchy (`MathBranch`, `MathSpace`, `MathEngine`, `MathBridge`).
//!
//! Organizes SynOP's 5 orthogonal mathematical branches into a strict, cycle-free trait hierarchy:
//! - [`space`][]: `MathSpace` → `AlgebraicSpace` / `MetricSpace` → `RiemannianSpace` / `MeasureSpace` → `ProbabilitySpace`
//! - [`engine`][]: `MathEngine` (`AlgebraEngine`, `AnalysisEngine`, `ProbabilityEngine`)
//! - [`bridge`][]: `MathBridge<Src, Dst>` (`So3ExpBridge`, `KernelLiftBridge`, `FourierBridge`)

pub mod bridge;
pub mod engine;
pub mod space;

pub use bridge::{FourierBridge, KernelLiftBridge, MathBridge, So3ExpBridge};
pub use engine::{GeometryEngine, MathEngine, OptimizationEngine};
pub use space::{
    AlgebraicSpace, MathSpace, MeasureSpace, MetricSpace, ProbabilitySpace, RiemannianSpace,
};

/// The 5 orthogonal mathematical branches (+ cross-branch bridge) in SynOP's Layer 3 DAG.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MathBranch {
    Algebra,
    Geometry,
    Analysis,
    Probability,
    Optimization,
    Bridge,
}
