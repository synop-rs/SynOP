//! Layer 3b Deep Diagnostics Suite (`synop_inspect`) Node-API v9 bindings:
//! - [`JacobianLens`]: exact Jacobi SVD, matrix-free JVP/VJP spectral analysis, multi-layer
//!   dynamical isometry profiling, and column/row $L_2$ sensitivity maps.
//! - [`GradientChecker`]: Forward 1st / Central 2nd / Richardson 4th finite-difference scalar &
//!   Jacobian checks, matrix-free VJP/JVP adjoint check, Hessian symmetry, gradgrad check, and
//!   bitwise determinism verification.
//! - [`NormChecker`]: exact tensor norm & dynamic-range metrics (`L1/L2/Linf/RMS/Crest`,
//!   FP8 E4M3 headroom, BF16 min-normal margin, 2D power-iteration spectral norm & stable rank)
//!   and stateful step-level norm health / update-to-weight / Welford spike monitoring.
//! - [`NativeDiagnosticsSuite`]: unified stateful orchestrator with RFC 8259 JSON, GitHub-Flavored
//!   Markdown, self-contained interactive SVG HTML exporters, and deterministic `dispose()` RAII.

mod interop;
mod types;
mod checks;
mod suite;

pub use types::{
    JacobianLensConfigInput,
    JacobianSpectrumInfo,
    LayerIsometryRecordInfo,
    DynamicalIsometryProfileInfo,
    TopInfluentialInputInfo,
    SensitivityMapInfo,
    GradCheckConfigInput,
    GradCheckReportInfo,
    AdjointCheckReportInfo,
    HessianSymmetryReportInfo,
    DeterminismCheckReportInfo,
    NormCheckerConfigInput,
    TensorNormMetricsInfo,
    DiagnosticFindingInfo,
    LayerNormHealthInfo,
    LayerFlowRatioInfo,
    NormCheckReportInfo,
};
pub use checks::{
    diag_jacobian_exact_matrix,
    diag_jacobian_matrix_free,
    diag_jacobian_dynamical_isometry,
    diag_jacobian_sensitivity,
    diag_grad_check_scalar,
    diag_grad_check_jacobian,
    diag_grad_check_adjoint,
    diag_grad_check_hessian_symmetry,
    diag_grad_check_gradgrad,
    diag_grad_check_determinism,
    diag_tensor_norms,
    NativeNormChecker,
};
pub use suite::NativeDiagnosticsSuite;
