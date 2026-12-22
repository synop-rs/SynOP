//! Pure C99 ABI (`extern "C"`) bindings for the `synop-inspect` Deep Diagnostics Suite:
//! - [`JacobianLens`]: exact cyclic Jacobi SVD, matrix-free JVP/VJP spectral analysis, sensitivity maps
//! - [`GradientChecker`]: Forward 1st / Central 2nd / Richardson 4th scalar grad check,
//!   matrix-free VJP/JVP adjoint check, Hessian symmetry check
//! - [`NormChecker`]: 1D/2D tensor norms, FP8 headroom, power-iteration spectral norm & stable rank
//! - [`DiagnosticsSuite`]: stateful multi-layer observer + RFC 8259 JSON / Markdown / HTML exporters
//!
//! Every entry point is guarded by [`crate::firewall::ffi_guard`] with strict `NonNull` / `CStr` /
//! slice validation and fixed-layout `#[repr(C)]` PODs.

mod types;
mod checks;
mod suite;

pub use types::{
    SynopDiagScalarFn, SynopDiagVecFn, SynopDiagDropFn, SynopJacobianSpectrumInfo,
    SynopGradCheckInfo, SynopAdjointCheckInfo, SynopTensorNormInfo, SynopLayerHealthInfo,
    SynopDiagnosticsSuiteHandle,
};
pub use checks::{
    synop_diag_jacobian_exact_matrix, synop_diag_jacobian_matrix_free,
    synop_diag_jacobian_sensitivity, synop_diag_grad_check_scalar, synop_diag_grad_check_adjoint,
    synop_diag_grad_check_hessian_symmetry, synop_diag_tensor_norms,
};
pub use suite::{
    synop_diag_suite_new, synop_diag_suite_free, synop_diag_suite_observe_layer,
    synop_diag_suite_record_jacobian, synop_diag_suite_record_grad_check,
    synop_diag_suite_export_json, synop_diag_suite_export_markdown, synop_diag_suite_export_html,
    synop_diag_suite_has_critical,
};
