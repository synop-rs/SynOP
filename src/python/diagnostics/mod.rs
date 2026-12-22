//! PyO3 bindings for `synop-inspect` Deep Diagnostics Suite exposed on `synop._core.inspect`:
//! - [`PyJacobianLens`] (`JacobianLens`): exact Jacobi SVD, JVP materialization, matrix-free
//!   Hutchinson/Rayleigh-Ritz spectral analysis, multi-layer dynamical isometry, and sensitivity maps.
//! - [`PyGradientChecker`] (`GradientChecker`): 1st/2nd/4th-order Richardson finite-difference
//!   scalar & Jacobian checks, matrix-free VJP-JVP adjoint test, Hessian symmetry, grad-of-grad
//!   (HVP), and bitwise determinism checks.
//! - [`PyNormChecker`] (`NormChecker`): multi-norm tensor statistics, FP8/BF16 headroom, 2D
//!   spectral norm / stable rank, update-to-weight & grad-to-weight ratios, adjacent-layer flow,
//!   and online Welford spike alerts.
//! - [`PyDiagnosticsSuite`] (`DiagnosticsSuite`): unified step/layer diagnostics aggregator with
//!   RFC 8259 JSON, Markdown, self-contained SVG HTML, and Jupyter `_repr_html_()` support.

mod helpers;
mod checkers;
mod suite;

use pyo3::prelude::*;

pub use checkers::{PyGradientChecker, PyJacobianLens, PyNormChecker};
pub use suite::{PyDiagnosticsSuite};
use helpers::{
    OwnedLayerInput,
    adjoint_report_to_dict,
    call_nullary_to_vec,
    call_vec_to_scalar,
    call_vec_to_vec,
    determinism_report_to_dict,
    ensure_callable,
    finding_to_dict,
    grad_check_report_to_dict,
    hessian_sym_report_to_dict,
    inspect_err,
    isometry_profile_to_dict,
    layer_health_to_dict,
    norm_report_to_dict,
    parse_fd_method,
    sensitivity_to_dict,
    spectrum_to_dict,
    tensor_norms_to_dict,
};

/// Registers Deep Diagnostics Suite classes onto the existing `synop._core.inspect` submodule.
pub fn register_diagnostics_into(
    _py: Python<'_>,
    inspect_module: &Bound<'_, PyModule>,
) -> PyResult<()> {
    inspect_module.add_class::<PyJacobianLens>()?;
    inspect_module.add_class::<PyGradientChecker>()?;
    inspect_module.add_class::<PyNormChecker>()?;
    inspect_module.add_class::<PyDiagnosticsSuite>()?;
    Ok(())
}
