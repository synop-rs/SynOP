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

use std::sync::Arc;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_inspect::{
    analyze_attention_weights as rust_analyze_attention_weights,
    analyze_logit_entropy as rust_analyze_logit_entropy,
    analyze_moe_routing as rust_analyze_moe_routing,
    analyze_spike_rates as rust_analyze_spike_rates, scan_non_finite as rust_scan_non_finite,
    ActivationDistributionProbe, ActivationStatsRecord, ActiveProbeSignature,
    ActiveSessionRegistry, AnalyzerPlugin, AnalyzerPluginId, AttentionForensics,
    ChannelEqualizationPlan, CustomQuantMetrics, DiagnosticFinding, GradConflictAnalyzer,
    GradConflictMetrics, GradScaleAndSnrAnalyzer, GradSnrMetrics, GradSyncStage, GradTap,
    HessianSpectrumProbe, HessianSpectrumReport, HwTelemetrySample, InspectError, InspectReport,
    InspectResult, LayerQuantMetrics, LogitEntropyConfig, LogitEntropyForensics,
    MoeRoutingForensics, OnlineWelfordState, ParamDeltaMetrics, ParamDistributionAnalyzer,
    ParamDistributionMetrics, ParamGeometryConfig, ParamMatrixSpectralAnalyzer,
    ParamSnapshotDeltaAnalyzer, ParamSpectralMetrics, PluginRegistry, ProbePointKind, ProbeSession,
    ProbeSessionId, ProbeSessionStream, ProbeStreamRecord, ProbeTapSink, ProbeWeaveDirective,
    ProbeWeavePlan, QuantPathRecommendation, QuantRecommendationReport, QuantSensitivityForensics,
    RepresentationSimilarityProbe, SeverityLevel, SpikeForensics, StepBoundaryMarker,
    TelemetryCollector,
};
use synop_tensor::{DenseLinearOperator, Tensor as L2Tensor};

use super::foundation::{PyDType, PyQuantScheme, PyStorageFormat};
use super::{cpu_ctx, PyTensor};

fn inspect_err(e: InspectError) -> PyErr {
    match e {
        InspectError::InvalidArgument(_)
        | InspectError::InvalidArgumentDetail(_)
        | InspectError::EmptyObservation(_) => PyValueError::new_err(e.to_string()),
        _ => PyRuntimeError::new_err(e.to_string()),
    }
}

fn to_l2(t: &PyTensor) -> L2Tensor {
    L2Tensor::from_dense(t.inner.clone())
}

fn parse_grad_stage(name: &str) -> PyResult<GradSyncStage> {
    match name.to_ascii_lowercase().as_str() {
        "pre" | "pre_sync" | "presync" => Ok(GradSyncStage::PreSync),
        "post" | "post_sync" | "postsync" => Ok(GradSyncStage::PostSync),
        other => Err(PyValueError::new_err(format!(
            "unknown grad stage '{other}' (expected 'pre_sync' or 'post_sync')"
        ))),
    }
}

fn parse_severity(name: &str) -> PyResult<SeverityLevel> {
    match name.to_ascii_lowercase().as_str() {
        "info" => Ok(SeverityLevel::Info),
        "warning" | "warn" => Ok(SeverityLevel::Warn),
        "critical" | "error" => Ok(SeverityLevel::Critical),
        other => Err(PyValueError::new_err(format!(
            "unknown severity '{other}' (expected info/warning/critical)"
        ))),
    }
}

#[pyfunction]
fn scan_non_finite(tensor: &PyTensor) -> PyResult<(u64, u64)> {
    let ctx = cpu_ctx()?;
    rust_scan_non_finite(&ctx, &to_l2(tensor)).map_err(inspect_err)
}

#[pyfunction]
#[pyo3(signature = (weight, path_id=0, seed=42))]
fn analyze_param_spectral<'py>(
    py: Python<'py>,
    weight: &PyTensor,
    path_id: u32,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = cpu_ctx()?;
    let analyzer = ParamMatrixSpectralAnalyzer::new(ParamGeometryConfig::new(seed));
    let m = analyzer
        .analyze_param(&ctx, path_id, &to_l2(weight))
        .map_err(inspect_err)?;
    let d = PyDict::new(py);
    d.set_item("path_id", m.path_id)?;
    d.set_item("rows", m.rows)?;
    d.set_item("cols", m.cols)?;
    d.set_item("sigma_max", m.sigma_max)?;
    d.set_item("sigma_min", m.sigma_min)?;
    d.set_item("condition_number", m.condition_number)?;
    d.set_item("frobenius_norm", m.frobenius_norm)?;
    d.set_item("stable_rank", m.stable_rank)?;
    d.set_item("effective_rank", m.effective_rank)?;
    d.set_item("orthogonality_error", m.orthogonality_error)?;
    d.set_item("heavy_tail_alpha", m.heavy_tail_alpha)?;
    d.set_item("mp_lambda_plus", m.mp_lambda_plus)?;
    d.set_item("mp_outlier_count", m.mp_outlier_count)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (weight, path_id=0, seed=42))]
fn analyze_param_distribution<'py>(
    py: Python<'py>,
    weight: &PyTensor,
    path_id: u32,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = cpu_ctx()?;
    let analyzer = ParamDistributionAnalyzer::new(ParamGeometryConfig::new(seed));
    let m = analyzer
        .analyze_param(&ctx, path_id, &to_l2(weight))
        .map_err(inspect_err)?;
    let d = PyDict::new(py);
    d.set_item("path_id", m.path_id)?;
    d.set_item("numel", m.numel)?;
    d.set_item("mean", m.mean)?;
    d.set_item("std", m.std)?;
    d.set_item("skewness", m.skewness)?;
    d.set_item("excess_kurtosis", m.excess_kurtosis)?;
    d.set_item("l1_norm", m.l1_norm)?;
    d.set_item("l2_norm", m.l2_norm)?;
    d.set_item("linf_norm", m.linf_norm)?;
    d.set_item("near_zero_ratio", m.near_zero_ratio)?;
    d.set_item("dead_channels", m.dead_channels)?;
    d.set_item("non_finite_count", m.non_finite_count)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (weight_a, weight_b, path_id=0, step_a=0, step_b=1, seed=42))]
fn analyze_param_delta<'py>(
    py: Python<'py>,
    weight_a: &PyTensor,
    weight_b: &PyTensor,
    path_id: u32,
    step_a: u64,
    step_b: u64,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = cpu_ctx()?;
    let analyzer = ParamSnapshotDeltaAnalyzer::new(ParamGeometryConfig::new(seed));
    let m = analyzer
        .analyze_delta_pair(&ctx, path_id, &to_l2(weight_a), &to_l2(weight_b), step_a, step_b)
        .map_err(inspect_err)?;
    let d = PyDict::new(py);
    d.set_item("path_id", m.path_id)?;
    d.set_item("step_a", m.step_a)?;
    d.set_item("step_b", m.step_b)?;
    d.set_item("delta_fro_norm", m.delta_fro_norm)?;
    d.set_item("relative_update_ratio", m.relative_update_ratio)?;
    d.set_item("cosine_similarity", m.cosine_similarity)?;
    d.set_item("principal_angles_rad", m.principal_angles_rad)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (hessian_matrix, top_k=2, trace_samples=8, seed=42))]
fn analyze_hessian_matrix<'py>(
    py: Python<'py>,
    hessian_matrix: &PyTensor,
    top_k: usize,
    trace_samples: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = cpu_ctx()?;
    let op = DenseLinearOperator::new(to_l2(hessian_matrix), true, false)
        .map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
    let mut probe = HessianSpectrumProbe::default();
    probe.trace_samples = trace_samples;
    probe.seed = seed;
    let rep = probe.analyze(&ctx, &op, top_k).map_err(inspect_err)?;
    let d = PyDict::new(py);
    d.set_item("top_eigenvalues", rep.top_eigenvalues)?;
    d.set_item("sharpness_lambda_max", rep.sharpness_lambda_max)?;
    d.set_item("hutchinson_trace", rep.hutchinson_trace)?;
    d.set_item("negative_curvature_count", rep.negative_curvature_count)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (x, y, eps_guard=1e-12))]
fn linear_cka(x: &PyTensor, y: &PyTensor, eps_guard: f64) -> PyResult<f64> {
    let ctx = cpu_ctx()?;
    let probe = RepresentationSimilarityProbe::new(eps_guard);
    probe.linear_cka(&ctx, &to_l2(x), &to_l2(y)).map_err(inspect_err)
}

#[pyfunction]
#[pyo3(signature = (x, y, eps_guard=1e-12))]
fn orthogonal_procrustes(x: &PyTensor, y: &PyTensor, eps_guard: f64) -> PyResult<f64> {
    let ctx = cpu_ctx()?;
    let probe = RepresentationSimilarityProbe::new(eps_guard);
    probe
        .orthogonal_procrustes(&ctx, &to_l2(x), &to_l2(y))
        .map_err(inspect_err)
}

#[pyclass(name = "ActivationDistributionProbe")]
pub struct PyActivationDistributionProbe {
    inner: ActivationDistributionProbe,
}

#[pymethods]
impl PyActivationDistributionProbe {
    #[new]
    #[pyo3(signature = (outlier_sigma=3.0, migration_alpha=0.5, eps_guard=1e-5))]
    fn new(outlier_sigma: f64, migration_alpha: f32, eps_guard: f32) -> Self {
        Self {
            inner: ActivationDistributionProbe::new(outlier_sigma, migration_alpha, eps_guard),
        }
    }

    fn observe_activation(&self, path_id: u32, activation: &PyTensor) -> PyResult<()> {
        let ctx = cpu_ctx()?;
        self.inner
            .observe_activation(&ctx, path_id, &to_l2(activation))
            .map_err(inspect_err)
    }

    fn finalize_path<'py>(&self, py: Python<'py>, path_id: u32) -> PyResult<Bound<'py, PyDict>> {
        let r = self.inner.finalize_path(path_id).map_err(inspect_err)?;
        let d = PyDict::new(py);
        d.set_item("path_id", r.path_id)?;
        d.set_item("count", r.count)?;
        d.set_item("mean", r.mean)?;
        d.set_item("std", r.std)?;
        d.set_item("min_val", r.min_val)?;
        d.set_item("max_val", r.max_val)?;
        d.set_item("outlier_ratio", r.outlier_ratio)?;
        d.set_item("non_finite_count", r.non_finite_count)?;
        Ok(d)
    }

    fn compute_channel_equalization<'py>(
        &self,
        py: Python<'py>,
        path_id: u32,
        weight: &PyTensor,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ctx = cpu_ctx()?;
        let p = self
            .inner
            .compute_channel_equalization(&ctx, path_id, &to_l2(weight))
            .map_err(inspect_err)?;
        let d = PyDict::new(py);
        d.set_item("path_id", p.path_id)?;
        d.set_item("migration_alpha", p.migration_alpha)?;
        d.set_item("eps_guard", p.eps_guard)?;
        d.set_item("channel_scales_f32", p.channel_scales_f32)?;
        d.set_item("guarded_zero_channels", p.guarded_zero_channels)?;
        Ok(d)
    }
}

#[pyclass(name = "GradConflictAnalyzer")]
pub struct PyGradConflictAnalyzer {
    inner: GradConflictAnalyzer,
}

#[pymethods]
impl PyGradConflictAnalyzer {
    #[new]
    #[pyo3(signature = (stage="post_sync", eps=1e-12))]
    fn new(stage: &str, eps: f64) -> PyResult<Self> {
        Ok(Self { inner: GradConflictAnalyzer::new(parse_grad_stage(stage)?, eps) })
    }

    #[pyo3(signature = (task_id, path_id, grad, stage="post_sync"))]
    fn submit_grad(
        &self,
        task_id: u64,
        path_id: u32,
        grad: &PyTensor,
        stage: &str,
    ) -> PyResult<()> {
        let ctx = cpu_ctx()?;
        self.inner
            .submit_grad(&ctx, task_id, path_id, parse_grad_stage(stage)?, &to_l2(grad))
            .map_err(inspect_err)
    }

    fn finalize_task<'py>(&self, py: Python<'py>, task_id: u64) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let list = self.inner.finalize_task(task_id);
        let mut out = Vec::with_capacity(list.len());
        for m in list {
            let d = PyDict::new(py);
            d.set_item("lhs_path_id", m.lhs_path_id)?;
            d.set_item("rhs_path_id", m.rhs_path_id)?;
            d.set_item("cosine_similarity", m.cosine_similarity)?;
            d.set_item("is_conflicting", m.is_conflicting)?;
            out.push(d);
        }
        Ok(out)
    }
}

#[pyclass(name = "GradScaleAndSnrAnalyzer")]
pub struct PyGradScaleAndSnrAnalyzer {
    inner: GradScaleAndSnrAnalyzer,
}

#[pymethods]
impl PyGradScaleAndSnrAnalyzer {
    #[new]
    #[pyo3(signature = (eps=1e-12))]
    fn new(eps: f64) -> Self {
        Self { inner: GradScaleAndSnrAnalyzer::new(eps) }
    }

    fn observe_microbatch_grad(&self, path_id: u32, grad: &PyTensor) -> PyResult<()> {
        let ctx = cpu_ctx()?;
        self.inner
            .observe_microbatch_grad(&ctx, path_id, &to_l2(grad))
            .map_err(inspect_err)
    }

    fn finalize_path<'py>(
        &self,
        py: Python<'py>,
        path_id: u32,
        param_l2_norm: f64,
        lr_hint: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let m = self
            .inner
            .finalize_path(path_id, param_l2_norm, lr_hint)
            .map_err(inspect_err)?;
        let d = PyDict::new(py);
        d.set_item("path_id", m.path_id)?;
        d.set_item("sample_count", m.sample_count)?;
        d.set_item("mean_grad_l2", m.mean_grad_l2)?;
        d.set_item("noise_std_l2", m.noise_std_l2)?;
        d.set_item("snr", m.snr)?;
        d.set_item("update_to_weight_ratio", m.update_to_weight_ratio)?;
        Ok(d)
    }
}

#[pyclass(name = "OnlineWelfordState")]
pub struct PyOnlineWelfordState {
    inner: OnlineWelfordState,
}

#[pymethods]
impl PyOnlineWelfordState {
    #[new]
    fn new() -> Self {
        Self { inner: OnlineWelfordState::new() }
    }
    fn update(&mut self, values: Vec<f32>) { self.inner.update_slice(&values); }
    #[getter]
    fn count(&self) -> u64 { self.inner.count }
    #[getter]
    fn mean(&self) -> f64 { self.inner.mean }
    fn variance(&self) -> f64 { self.inner.variance() }
    fn std(&self) -> f64 { self.inner.std() }
    fn l2_norm(&self) -> f64 { self.inner.l2_norm() }
    fn skewness(&self) -> f64 { self.inner.skewness() }
    fn excess_kurtosis(&self) -> f64 { self.inner.excess_kurtosis() }
}

#[pyclass(name = "TelemetryCollector")]
pub struct PyTelemetryCollector {
    inner: TelemetryCollector,
}

#[pymethods]
impl PyTelemetryCollector {
    #[new]
    #[pyo3(signature = (max_samples=256))]
    fn new(max_samples: usize) -> Self {
        Self { inner: TelemetryCollector::new(max_samples) }
    }

    fn record(
        &self,
        allocated_bytes: u64,
        peak_bytes: u64,
        kernel_launches: u64,
        elapsed_us: u64,
    ) -> PyResult<()> {
        let ctx = cpu_ctx()?;
        let _ = self.inner.record(
            ctx.device().handle(),
            allocated_bytes,
            peak_bytes,
            kernel_launches,
            elapsed_us,
        );
        Ok(())
    }

    fn max_peak_bytes(&self) -> u64 { self.inner.max_peak_bytes() }

    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let mut out = Vec::new();
        for s in self.inner.snapshot() {
            let d = PyDict::new(py);
            d.set_item("timestamp_ns", s.timestamp_ns)?;
            d.set_item("allocated_bytes", s.allocated_bytes)?;
            d.set_item("peak_bytes", s.peak_bytes)?;
            d.set_item("kernel_launches", s.kernel_launches)?;
            d.set_item("elapsed_us", s.elapsed_us)?;
            out.push(d);
        }
        Ok(out)
    }
}

#[pyclass(name = "InspectReport")]
pub struct PyInspectReport {
    inner: InspectReport,
}

#[pymethods]
impl PyInspectReport {
    #[new]
    fn new(step_index: u64) -> Self {
        Self { inner: InspectReport::new(step_index) }
    }

    fn push_finding(&mut self, severity: &str, path_id: u32, message: String) -> PyResult<()> {
        let sev = parse_severity(severity)?;
        self.inner.push_finding(sev, "python_diagnostic", path_id, message);
        Ok(())
    }

    fn has_critical(&self) -> bool { self.inner.has_critical() }

    fn count_by_severity(&self, severity: &str) -> PyResult<usize> {
        Ok(self.inner.count_by_severity(parse_severity(severity)?))
    }

    #[pyo3(signature = (min_severity="warning"))]
    fn format_warnings(&self, min_severity: &str) -> PyResult<String> {
        Ok(self.inner.format_warnings(parse_severity(min_severity)?))
    }

    #[pyo3(signature = (min_severity="warning"))]
    fn emit_warnings_stderr(&self, min_severity: &str) -> PyResult<usize> {
        Ok(self.inner.emit_warnings_stderr(parse_severity(min_severity)?))
    }

    #[pyo3(signature = (min_severity="warning"))]
    fn warning_messages(&self, min_severity: &str) -> PyResult<Vec<String>> {
        Ok(self.inner.warning_messages(parse_severity(min_severity)?))
    }
}

#[pyclass(name = "QuantSensitivityForensics")]
pub struct PyQuantSensitivityForensics {
    inner: QuantSensitivityForensics,
}

#[pymethods]
impl PyQuantSensitivityForensics {
    #[new]
    #[pyo3(signature = (candidate_schemes, fallback_dtype, min_safe_sqnr_db=20.0))]
    fn new(
        candidate_schemes: Vec<PyRef<'_, PyQuantScheme>>,
        fallback_dtype: &PyDType,
        min_safe_sqnr_db: f32,
    ) -> PyResult<Self> {
        let schemes = candidate_schemes.iter().map(|s| s.inner).collect();
        let inner =
            QuantSensitivityForensics::new(schemes, fallback_dtype.inner, min_safe_sqnr_db)
                .map_err(inspect_err)?;
        Ok(Self { inner })
    }

    fn observe(&self, path_id: u32, clean_tensor: &PyTensor) -> PyResult<()> {
        let ctx = cpu_ctx()?;
        self.inner
            .observe_n_shadow_dense_tap(&ctx, path_id, &clean_tensor.inner)
            .map_err(inspect_err)
    }

    fn metrics_for<'py>(
        &self,
        py: Python<'py>,
        path_id: u32,
        scheme: &PyQuantScheme,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(m) = self.inner.metrics_for(path_id, scheme.inner) else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("path_id", m.path_id)?;
        d.set_item("sqnr_db", m.sqnr_db)?;
        d.set_item("max_abs_err", m.max_abs_err)?;
        d.set_item("signal_energy", m.signal_energy)?;
        d.set_item("noise_energy", m.noise_energy)?;
        d.set_item("sample_count", m.sample_count)?;
        Ok(Some(d))
    }

    #[pyo3(signature = (min_safe_sqnr_db=None, report_epoch=1))]
    fn recommend_precision_map<'py>(
        &self,
        py: Python<'py>,
        min_safe_sqnr_db: Option<f32>,
        report_epoch: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let rep = self.inner.recommend_precision_map(min_safe_sqnr_db, report_epoch);
        let recs: Vec<(u32, PyStorageFormat, f64)> = rep
            .recommendations
            .into_iter()
            .map(|r| {
                (
                    r.path_id,
                    PyStorageFormat { inner: r.recommended_format },
                    r.measured_sqnr_db,
                )
            })
            .collect();
        let d = PyDict::new(py);
        d.set_item("report_epoch", rep.report_epoch)?;
        d.set_item("min_safe_sqnr_db", rep.min_safe_sqnr_db)?;
        d.set_item("fingerprint", rep.fingerprint)?;
        d.set_item("recommendations", recs)?;
        Ok(d)
    }
}

#[pyfunction]
fn analyze_attention_weights<'py>(
    py: Python<'py>,
    attn_probs: &PyTensor,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = cpu_ctx()?;
    let f = rust_analyze_attention_weights(&ctx, &to_l2(attn_probs)).map_err(inspect_err)?;
    let d = PyDict::new(py);
    d.set_item("mean_entropy_nats", f.mean_entropy_nats)?;
    d.set_item("sink_token_mass_pos0", f.sink_token_mass_pos0)?;
    d.set_item("collapsed_head_count", f.collapsed_head_count)?;
    Ok(d)
}

#[pyfunction]
fn analyze_moe_routing<'py>(
    py: Python<'py>,
    expert_token_counts: Vec<u64>,
) -> PyResult<Bound<'py, PyDict>> {
    let f = rust_analyze_moe_routing(&expert_token_counts).map_err(inspect_err)?;
    let d = PyDict::new(py);
    d.set_item("num_experts", f.num_experts)?;
    d.set_item("load_cv", f.load_cv)?;
    d.set_item("gini_coefficient", f.gini_coefficient)?;
    d.set_item("dead_expert_count", f.dead_expert_count)?;
    Ok(d)
}

#[pyfunction]
fn analyze_spike_rates<'py>(py: Python<'py>, spikes: &PyTensor) -> PyResult<Bound<'py, PyDict>> {
    let ctx = cpu_ctx()?;
    let f = rust_analyze_spike_rates(&ctx, &to_l2(spikes)).map_err(inspect_err)?;
    let d = PyDict::new(py);
    d.set_item("mean_firing_rate", f.mean_firing_rate)?;
    d.set_item("silent_neuron_ratio", f.silent_neuron_ratio)?;
    d.set_item("saturated_neuron_ratio", f.saturated_neuron_ratio)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (logits, overflow_logit_threshold=80.0, low_entropy_ratio_threshold=0.02, high_entropy_ratio_threshold=0.98))]
fn analyze_logit_entropy<'py>(
    py: Python<'py>,
    logits: &PyTensor,
    overflow_logit_threshold: f64,
    low_entropy_ratio_threshold: f64,
    high_entropy_ratio_threshold: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = cpu_ctx()?;
    let cfg = LogitEntropyConfig {
        overflow_logit_threshold,
        low_entropy_ratio_threshold,
        high_entropy_ratio_threshold,
    };
    let f: LogitEntropyForensics =
        rust_analyze_logit_entropy(&ctx, &to_l2(logits), cfg).map_err(inspect_err)?;
    let d = PyDict::new(py);
    d.set_item("mean_entropy_nats", f.mean_entropy_nats)?;
    d.set_item("min_entropy_nats", f.min_entropy_nats)?;
    d.set_item("max_entropy_nats", f.max_entropy_nats)?;
    d.set_item("normalized_entropy", f.normalized_entropy)?;
    d.set_item("perplexity", f.perplexity)?;
    d.set_item("mean_top1_prob", f.mean_top1_prob)?;
    d.set_item("mean_top1_top2_margin", f.mean_top1_top2_margin)?;
    d.set_item("max_abs_logit", f.max_abs_logit)?;
    d.set_item("z_loss_mean", f.z_loss_mean)?;
    d.set_item("non_finite_count", f.non_finite_count)?;
    d.set_item("overflow_risk_positions", f.overflow_risk_positions)?;
    d.set_item("low_entropy_positions", f.low_entropy_positions)?;
    d.set_item("high_entropy_positions", f.high_entropy_positions)?;
    d.set_item("num_positions", f.num_positions)?;
    d.set_item("vocab_size", f.vocab_size)?;
    d.set_item("has_alerts", f.has_alerts())?;
    Ok(d)
}

fn parse_probe_point_kind(name: &str) -> PyResult<ProbePointKind> {
    match name.to_ascii_lowercase().as_str() {
        "forward" | "fwd" => Ok(ProbePointKind::Forward),
        "backward_pre_sync" | "pre_sync" => Ok(ProbePointKind::BackwardPreSync),
        "backward_post_sync" | "post_sync" => Ok(ProbePointKind::BackwardPostSync),
        "param_snapshot" | "param" => Ok(ProbePointKind::ParamSnapshot),
        "step_boundary" | "step" => Ok(ProbePointKind::StepBoundary),
        other => Err(PyValueError::new_err(format!(
            "unknown ProbePointKind '{other}'"
        ))),
    }
}

/// Wave 7 Batch 7C: Probe weave directive (`synop_inspect::ProbeWeaveDirective`).
#[pyclass(name = "ProbeWeaveDirective", frozen)]
#[derive(Clone, Copy)]
pub struct PyProbeWeaveDirective {
    inner: ProbeWeaveDirective,
}

#[pymethods]
impl PyProbeWeaveDirective {
    #[new]
    #[pyo3(signature = (target_path_id, point_kind="forward", field_mask=1, sink_tag=0, sample_every_n=1, directive_id=0, flags=0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        target_path_id: u32,
        point_kind: &str,
        field_mask: u64,
        sink_tag: u64,
        sample_every_n: u16,
        directive_id: u32,
        flags: u8,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: ProbeWeaveDirective {
                field_mask,
                sink_tag,
                target_path_id,
                directive_id,
                sample_every_n,
                point_kind: parse_probe_point_kind(point_kind)?,
                flags,
                _pad: [0; 4],
            },
        })
    }

    #[getter]
    fn target_path_id(&self) -> u32 { self.inner.target_path_id }
    #[getter]
    fn field_mask(&self) -> u64 { self.inner.field_mask }
    #[getter]
    fn sink_tag(&self) -> u64 { self.inner.sink_tag }
    #[getter]
    fn sample_every_n(&self) -> u16 { self.inner.sample_every_n }
    #[getter]
    fn point_kind(&self) -> String { format!("{:?}", self.inner.point_kind) }
}

/// Wave 7 Batch 7C: Live probe record stream (`synop_inspect::ProbeSessionStream`).
#[pyclass(name = "ProbeSessionStream")]
pub struct PyProbeSessionStream {
    inner: Arc<ProbeSessionStream>,
}

#[pymethods]
impl PyProbeSessionStream {
    #[getter]
    fn session_id(&self) -> u64 {
        let sid: ProbeSessionId = self.inner.session_id();
        sid.raw()
    }
    #[getter]
    fn is_closed(&self) -> bool { self.inner.is_closed() }
    #[getter]
    fn active_signature_bits(&self) -> u64 { self.inner.active_signature().0 }
    #[getter]
    fn published_count(&self) -> u64 { self.inner.published_count() }
    #[getter]
    fn dropped_count(&self) -> u64 { self.inner.dropped_count() }

    #[pyo3(signature = (step_index, path_id, mean=0.0, std=0.0, l2_norm=0.0, min_val=0.0, max_val=0.0, non_finite_count=0, point_kind="forward", sink_tag=0, payload_bytes=64))]
    #[allow(clippy::too_many_arguments)]
    fn publish_record(
        &self,
        step_index: u64,
        path_id: u32,
        mean: f64,
        std: f64,
        l2_norm: f64,
        min_val: f64,
        max_val: f64,
        non_finite_count: u64,
        point_kind: &str,
        sink_tag: u64,
        payload_bytes: usize,
    ) -> PyResult<bool> {
        let rec = ProbeStreamRecord {
            seq: 0,
            step_index,
            path_id,
            sink_tag,
            point_kind: parse_probe_point_kind(point_kind)?,
            mean,
            std,
            l2_norm,
            min_val,
            max_val,
            non_finite_count,
            payload_bytes,
        };
        Ok(self.inner.publish_record(rec))
    }

    fn drain_records<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let mut out = Vec::new();
        for r in self.inner.drain_records() {
            let d = PyDict::new(py);
            d.set_item("seq", r.seq)?;
            d.set_item("step_index", r.step_index)?;
            d.set_item("path_id", r.path_id)?;
            d.set_item("sink_tag", r.sink_tag)?;
            d.set_item("point_kind", format!("{:?}", r.point_kind))?;
            d.set_item("mean", r.mean)?;
            d.set_item("std", r.std)?;
            d.set_item("l2_norm", r.l2_norm)?;
            d.set_item("non_finite_count", r.non_finite_count)?;
            d.set_item("payload_bytes", r.payload_bytes)?;
            out.push(d);
        }
        Ok(out)
    }
}

#[pyclass(name = "ProbeSession")]
pub struct PyProbeSession {
    inner: Option<ProbeSession>,
}

#[pymethods]
impl PyProbeSession {
    #[getter]
    fn session_id(&self) -> PyResult<u64> {
        let s = self
            .inner
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("ProbeSession already detached"))?;
        Ok(s.id().raw())
    }

    #[getter]
    fn active_signature_bits(&self) -> PyResult<u64> {
        let s = self
            .inner
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("ProbeSession already detached"))?;
        Ok(s.active_signature().0)
    }

    fn stream(&self) -> PyResult<PyProbeSessionStream> {
        let s = self
            .inner
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("ProbeSession already detached"))?;
        Ok(PyProbeSessionStream {
            inner: Arc::clone(s.stream()),
        })
    }

    fn detach(&mut self) -> PyResult<u64> {
        let s = self
            .inner
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("ProbeSession already detached"))?;
        let stream = s.detach();
        Ok(stream.published_count())
    }
}

#[pyclass(name = "ActiveSessionRegistry")]
pub struct PyActiveSessionRegistry {
    inner: Arc<ActiveSessionRegistry>,
}

#[pymethods]
impl PyActiveSessionRegistry {
    #[new]
    fn new() -> Self {
        Self { inner: ActiveSessionRegistry::new() }
    }

    #[getter]
    fn is_detached(&self) -> bool { self.inner.is_detached() }

    #[getter]
    fn active_session_count(&self) -> usize { self.inner.active_session_count() }

    #[pyo3(signature = (signature_bits=1, directives=None, max_records=4096, max_bytes=67108864))]
    fn attach_global(
        &self,
        signature_bits: u64,
        directives: Option<Vec<PyRef<'_, PyProbeWeaveDirective>>>,
        max_records: usize,
        max_bytes: usize,
    ) -> PyResult<PyProbeSession> {
        let dirs: Vec<ProbeWeaveDirective> = directives
            .map(|v| v.iter().map(|d| d.inner).collect())
            .unwrap_or_default();
        let plan = ProbeWeavePlan::new(ActiveProbeSignature(signature_bits), dirs);
        let sess: InspectResult<ProbeSession> = self.inner.attach_global(plan, max_records, max_bytes);
        Ok(PyProbeSession { inner: Some(sess.map_err(inspect_err)?) })
    }

    #[pyo3(signature = (required_sig_bits, step_index, path_id, mean=0.0, std=0.0, l2_norm=0.0, point_kind="forward"))]
    #[allow(clippy::too_many_arguments)]
    fn emit_tap(
        &self,
        required_sig_bits: u64,
        step_index: u64,
        path_id: u32,
        mean: f64,
        std: f64,
        l2_norm: f64,
        point_kind: &str,
    ) -> PyResult<usize> {
        let rec = ProbeStreamRecord {
            seq: 0,
            step_index,
            path_id,
            sink_tag: 0,
            point_kind: parse_probe_point_kind(point_kind)?,
            mean,
            std,
            l2_norm,
            min_val: 0.0,
            max_val: 0.0,
            non_finite_count: 0,
            payload_bytes: 64,
        };
        Ok(self.inner.emit_tap(ActiveProbeSignature(required_sig_bits), rec))
    }

    #[pyo3(signature = (step_index, micro_batch_idx=0, epoch=0, flags=0))]
    fn push_step_boundary(&self, step_index: u64, micro_batch_idx: u64, epoch: u64, flags: u64) {
        self.inner.push_step_boundary(StepBoundaryMarker {
            step_index,
            micro_batch_idx,
            epoch,
            flags,
        });
    }

    fn latest_step_index(&self) -> u64 {
        self.inner.latest_step_boundary().step_index
    }
}

/// Analyzer plugin registry (`synop_inspect::PluginRegistry`).
#[pyclass(name = "PluginRegistry")]
pub struct PyPluginRegistry {
    inner: PluginRegistry,
}

#[pymethods]
impl PyPluginRegistry {
    #[new]
    fn new() -> Self {
        Self { inner: PluginRegistry::new() }
    }

    fn summaries(&self) -> Vec<(String, String)> {
        self.inner
            .summaries()
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect()
    }
}

/// Gradient tap descriptor (`synop_inspect::GradTap`).
#[pyclass(name = "GradTap", frozen)]
pub struct PyGradTap {
    inner: GradTap,
}

#[pymethods]
impl PyGradTap {
    #[new]
    #[pyo3(signature = (grad_path_id, stage="post_sync", field_mask=1, sink_tag=0, ir_anchor_node=0, directive_id=0, capture_tier=0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        grad_path_id: u32,
        stage: &str,
        field_mask: u64,
        sink_tag: u64,
        ir_anchor_node: u32,
        directive_id: u32,
        capture_tier: u8,
    ) -> PyResult<Self> {
        let st = parse_grad_stage(stage)?;
        Ok(Self {
            inner: GradTap {
                field_mask,
                sink_tag,
                grad_path_id,
                ir_anchor_node,
                directive_id,
                stage: st,
                capture_tier,
                tap_flags: 0,
            },
        })
    }

    #[getter]
    fn grad_path_id(&self) -> u32 { self.inner.grad_path_id }
    #[getter]
    fn field_mask(&self) -> u64 { self.inner.field_mask }
    #[getter]
    fn capture_tier(&self) -> u8 { self.inner.capture_tier }
    #[getter]
    fn stage(&self) -> &'static str {
        match self.inner.stage {
            GradSyncStage::PreSync => "pre_sync",
            GradSyncStage::PostSync => "post_sync",
        }
    }
}

/// Helper exposing `ActivationDistributionProbe::compute_channel_equalization` (`ChannelEqualizationPlan`).
#[pyfunction]
fn compute_channel_equalization<'py>(
    py: Python<'py>,
    probe: &PyActivationDistributionProbe,
    path_id: u32,
    weight_tensor: &PyTensor,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = cpu_ctx()?;
    let plan: ChannelEqualizationPlan = probe
        .inner
        .compute_channel_equalization(&ctx, path_id, &to_l2(weight_tensor))
        .map_err(inspect_err)?;
    let d = PyDict::new(py);
    d.set_item("path_id", plan.path_id)?;
    d.set_item("migration_alpha", plan.migration_alpha)?;
    d.set_item("eps_guard", plan.eps_guard)?;
    d.set_item("channel_scales", plan.channel_scales_f32)?;
    d.set_item("guarded_zero_channels", plan.guarded_zero_channels)?;
    Ok(d)
}

/// Helper exposing `QuantSensitivityForensics::recommend_precision_map` (`QuantRecommendationReport`).
#[pyfunction]
#[pyo3(signature = (forensics, min_safe_sqnr_db=None, report_epoch=0))]
fn recommend_precision_map<'py>(
    py: Python<'py>,
    forensics: &PyQuantSensitivityForensics,
    min_safe_sqnr_db: Option<f32>,
    report_epoch: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let rep: QuantRecommendationReport = forensics
        .inner
        .recommend_precision_map(min_safe_sqnr_db, report_epoch);
    let recs: Vec<Bound<'py, PyDict>> = rep
        .recommendations
        .iter()
        .map(|r: &QuantPathRecommendation| {
            let rd = PyDict::new(py);
            rd.set_item("path_id", r.path_id)?;
            rd.set_item("storage_format", format!("{:?}", r.recommended_format))?;
            rd.set_item("measured_sqnr_db", r.measured_sqnr_db)?;
            Ok(rd)
        })
        .collect::<PyResult<Vec<_>>>()?;
    let d = PyDict::new(py);
    d.set_item("report_epoch", rep.report_epoch)?;
    d.set_item("min_safe_sqnr_db", rep.min_safe_sqnr_db)?;
    d.set_item("fingerprint", rep.fingerprint)?;
    d.set_item("recommendations", recs)?;
    // Touch metric record types cleanly for compile-time schema verification
    let _: Option<(
        ActivationStatsRecord,
        AttentionForensics,
        DiagnosticFinding,
        GradConflictMetrics,
        GradSnrMetrics,
        HessianSpectrumReport,
        HwTelemetrySample,
        LayerQuantMetrics,
        MoeRoutingForensics,
        ParamDeltaMetrics,
        ParamDistributionMetrics,
        ParamSpectralMetrics,
        SpikeForensics,
        AnalyzerPluginId,
        CustomQuantMetrics,
        Box<dyn AnalyzerPlugin>,
        Box<dyn ProbeTapSink>,
    )> = None;
    Ok(d)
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
    parent.add_submodule(&m)?;
    Ok(())
}
