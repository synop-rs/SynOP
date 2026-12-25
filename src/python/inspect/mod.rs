//! Layer 3b (`synop-inspect`) PyO3 bindings exposed as `synop._core.inspect`:
//! - Non-finite scanner (`scan_non_finite`)
//! - Parameter spectral, distribution, and snapshot-delta geometry
//! - Gradient conflict & micro-batch SNR analyzers
//! - Activation Welford + SmoothQuant channel equalization (`ActivationDistributionProbe`)
//! - Hessian top-k eigenspectrum & Hutchinson trace (`analyze_hessian_matrix`)
//! - Representation similarity (`linear_cka`, `orthogonal_procrustes`)
//! - N-Shadow O(1) quantization sensitivity forensics (`QuantSensitivityForensics`)
//! - Domain forensics (`analyze_attention_weights`, `analyze_moe_routing`, `analyze_spike_rates`)
//! - Streaming statistics & reports (`OnlineWelfordState`, `TelemetryCollector`, `InspectReport`)

mod analyzers;
mod sessions;
mod weight_editor_py;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use synop_inspect::{GradSyncStage, InspectError, SeverityLevel};
use synop_tensor::Tensor as L2Tensor;

use super::PyTensor;

pub use analyzers::{
    PyActivationDistributionProbe,
    PyGradConflictAnalyzer,
    PyGradScaleAndSnrAnalyzer,
    PyInspectReport,
    PyOnlineWelfordState,
    PyQuantSensitivityForensics,
    PyTelemetryCollector,
};
pub use sessions::{
    PyActiveSessionRegistry,
    PyGradTap,
    PyPluginRegistry,
    PyProbeSession,
    PyProbeSessionStream,
    PyProbeWeaveDirective,
};
use analyzers::{
    analyze_attention_weights,
    analyze_hessian_matrix,
    analyze_logit_entropy,
    analyze_moe_routing,
    analyze_param_delta,
    analyze_param_distribution,
    analyze_param_spectral,
    analyze_spike_rates,
    linear_cka,
    orthogonal_procrustes,
    scan_non_finite,
};
use sessions::{compute_channel_equalization, recommend_precision_map};

pub(super) fn inspect_err(e: InspectError) -> PyErr {
    match e {
        InspectError::InvalidArgument(_)
        | InspectError::InvalidArgumentDetail(_)
        | InspectError::EmptyObservation(_) => PyValueError::new_err(e.to_string()),
        _ => PyRuntimeError::new_err(e.to_string()),
    }
}

pub(super) fn to_l2(t: &PyTensor) -> L2Tensor {
    L2Tensor::from_dense(t.inner.clone())
}

pub(super) fn parse_grad_stage(name: &str) -> PyResult<GradSyncStage> {
    match name.to_ascii_lowercase().as_str() {
        "pre" | "pre_sync" | "presync" => Ok(GradSyncStage::PreSync),
        "post" | "post_sync" | "postsync" => Ok(GradSyncStage::PostSync),
        other => Err(PyValueError::new_err(format!(
            "unknown grad stage '{other}' (expected 'pre_sync' or 'post_sync')"
        ))),
    }
}

pub(super) fn parse_severity(name: &str) -> PyResult<SeverityLevel> {
    match name.to_ascii_lowercase().as_str() {
        "info" => Ok(SeverityLevel::Info),
        "warning" | "warn" => Ok(SeverityLevel::Warn),
        "critical" | "error" => Ok(SeverityLevel::Critical),
        other => Err(PyValueError::new_err(format!(
            "unknown severity '{other}' (expected info/warning/critical)"
        ))),
    }
}

pub fn register_inspect_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "inspect")?;
    m.add_class::<PyQuantSensitivityForensics>()?;
    m.add_class::<PyActivationDistributionProbe>()?;
    m.add_class::<PyGradConflictAnalyzer>()?;
    m.add_class::<PyGradScaleAndSnrAnalyzer>()?;
    m.add_class::<PyOnlineWelfordState>()?;
    m.add_class::<PyTelemetryCollector>()?;
    m.add_class::<PyInspectReport>()?;
    m.add_class::<PyProbeWeaveDirective>()?;
    m.add_class::<PyProbeSessionStream>()?;
    m.add_class::<PyProbeSession>()?;
    m.add_class::<PyActiveSessionRegistry>()?;
    m.add_class::<PyPluginRegistry>()?;
    m.add_class::<PyGradTap>()?;
    m.add_function(wrap_pyfunction!(compute_channel_equalization, &m)?)?;
    m.add_function(wrap_pyfunction!(recommend_precision_map, &m)?)?;
    m.add_function(wrap_pyfunction!(scan_non_finite, &m)?)?;
    m.add_function(wrap_pyfunction!(analyze_param_spectral, &m)?)?;
    m.add_function(wrap_pyfunction!(analyze_param_distribution, &m)?)?;
    m.add_function(wrap_pyfunction!(analyze_param_delta, &m)?)?;
    m.add_function(wrap_pyfunction!(analyze_hessian_matrix, &m)?)?;
    m.add_function(wrap_pyfunction!(linear_cka, &m)?)?;
    m.add_function(wrap_pyfunction!(orthogonal_procrustes, &m)?)?;
    m.add_function(wrap_pyfunction!(analyze_attention_weights, &m)?)?;
    m.add_function(wrap_pyfunction!(analyze_moe_routing, &m)?)?;
    m.add_function(wrap_pyfunction!(analyze_spike_rates, &m)?)?;
    m.add_function(wrap_pyfunction!(analyze_logit_entropy, &m)?)?;
    m.add_function(wrap_pyfunction!(weight_editor_py::audit_weight_tensor, &m)?)?;
    m.add_function(wrap_pyfunction!(weight_editor_py::edit_patch_indices, &m)?)?;
    m.add_function(wrap_pyfunction!(weight_editor_py::edit_reinit_rows, &m)?)?;
    m.add_function(wrap_pyfunction!(weight_editor_py::edit_rescale_spectral, &m)?)?;
    m.add_function(wrap_pyfunction!(weight_editor_py::edit_project_out_direction, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
