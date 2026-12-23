//! Layer 2 Tensor & Differential Geometry module.
//!
//! Strictly depends ONLY on `crate::algebra`, `synop-compute`, and `synop-dtype`
//! (zero dependency on `crate::analysis`, preserving the acyclic `algebra -> geometry -> analysis` DAG).
//!
//! Organized by mathematical concept:
//! - [`metric`]: `IndexVariance`, `MetricTensor` ($g_{ij}$, raising/lowering, Cholesky PD test, signature)
//! - [`exterior`]: `wedge_product`, `hodge_dual_3d`, `two_form_norm`, `interior_product`
//! - [`curvature`]: `christoffel_symbols`, `riemann_curvature_tensor`, `ricci_and_scalar_curvature`, `sectional_curvature`
//! - [`manifolds`]: `Manifold` (`Euclidean`, `Sphere`, `Simplex`, `Birkhoff`), `PoincareBall` (hyperbolic), `StiefelManifold` ($X^T X = I_p$)

pub mod curvature;
pub mod exterior;
pub mod manifolds;
pub mod metric;

pub use curvature::{
    christoffel_symbols, ricci_and_scalar_curvature, riemann_curvature_tensor, sectional_curvature,
};
pub use exterior::{hodge_dual_3d, interior_product, two_form_norm, wedge_product};
pub use manifolds::{Manifold, PoincareBall, StiefelManifold};
pub use metric::{IndexVariance, MetricTensor};

use synop_compute::{ComputeError, ComputeResult};
use synop_dtype::NonFiniteError;

pub(crate) fn check_finite(v: f64, op: &'static str, idx: usize) -> ComputeResult<f64> {
    if let Some(kind) = NonFiniteError::classify_f64(v) {
        return Err(ComputeError::NonFinite { op, index: idx, kind });
    }
    Ok(v)
}

pub(crate) fn check_finite_slice(xs: &[f64], op: &'static str) -> ComputeResult<()> {
    for (i, &v) in xs.iter().enumerate() {
        check_finite(v, op, i)?;
    }
    Ok(())
}
