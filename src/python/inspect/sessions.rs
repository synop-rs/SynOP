//! Submodule `inspect::sessions` (split verbatim from `inspect.rs`).

use std::sync::Arc;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_inspect::{
    ActivationStatsRecord,
    ActiveProbeSignature,
    ActiveSessionRegistry,
    AnalyzerPlugin,
    AnalyzerPluginId,
    AttentionForensics,
    ChannelEqualizationPlan,
    CustomQuantMetrics,
    DiagnosticFinding,
    GradConflictMetrics,
    GradSnrMetrics,
    GradSyncStage,
    GradTap,
    HessianSpectrumReport,
    HwTelemetrySample,
    InspectResult,
    LayerQuantMetrics,
    MoeRoutingForensics,
    ParamDeltaMetrics,
    ParamDistributionMetrics,
    ParamSpectralMetrics,
    PluginRegistry,
    ProbePointKind,
    ProbeSession,
    ProbeSessionId,
    ProbeSessionStream,
    ProbeStreamRecord,
    ProbeTapSink,
    ProbeWeaveDirective,
    ProbeWeavePlan,
    QuantPathRecommendation,
    QuantRecommendationReport,
    SpikeForensics,
    StepBoundaryMarker,
};

use crate::python::{PyTensor, cpu_ctx};

use super::{
    PyActivationDistributionProbe,
    PyQuantSensitivityForensics,
    inspect_err,
    parse_grad_stage,
    to_l2,
};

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
    pub(super) inner: ProbeWeaveDirective,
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
    pub(super) inner: Arc<ProbeSessionStream>,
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
    pub(super) inner: Option<ProbeSession>,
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
    pub(super) inner: Arc<ActiveSessionRegistry>,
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
    pub(super) inner: PluginRegistry,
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
    pub(super) inner: GradTap,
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
pub(super) fn compute_channel_equalization<'py>(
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
pub(super) fn recommend_precision_map<'py>(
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
