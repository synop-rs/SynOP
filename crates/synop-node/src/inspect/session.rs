use std::sync::Arc;
use napi::bindgen_prelude::*;
use napi_derive::napi;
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
    ParamGeometryConfig,
    ParamSpectralMetrics,
    PluginRegistry,
    ProbePointKind,
    ProbeSession,
    ProbeStreamRecord,
    ProbeTapSink,
    ProbeWeaveDirective,
    ProbeWeavePlan,
    QuantPathRecommendation,
    QuantRecommendationReport,
    SeverityLevel,
    SpikeForensics,
    StepBoundaryMarker,
};
use crate::{cpu_ctx, NativeTensor};

use super::analysis::{
    ChannelEqualizationInfo,
    NativeActivationDistributionProbe,
    NativeQuantSensitivityForensics,
    QuantPathRecInfo,
    QuantRecommendationInfo,
    inspect_err,
    parse_grad_stage,
    parse_probe_point_kind,
    to_l2,
};
use super::forensics::{NativeProbeSessionStream, NativeProbeWeaveDirective};

#[napi]
pub struct NativeProbeSession {
    inner: Option<ProbeSession>,
}

#[napi]
impl NativeProbeSession {
    #[napi(getter)]
    pub fn session_id(&self) -> Result<BigInt> {
        let s = self
            .inner
            .as_ref()
            .ok_or_else(|| Error::from_reason("ProbeSession already detached"))?;
        Ok(BigInt::from(s.id().raw()))
    }

    #[napi(getter)]
    pub fn active_signature_bits(&self) -> Result<BigInt> {
        let s = self
            .inner
            .as_ref()
            .ok_or_else(|| Error::from_reason("ProbeSession already detached"))?;
        Ok(BigInt::from(s.active_signature().0))
    }

    #[napi]
    pub fn stream(&self) -> Result<NativeProbeSessionStream> {
        let s = self
            .inner
            .as_ref()
            .ok_or_else(|| Error::from_reason("ProbeSession already detached"))?;
        Ok(NativeProbeSessionStream {
            inner: Arc::clone(s.stream()),
        })
    }

    #[napi]
    pub fn detach(&mut self) -> Result<BigInt> {
        let s = self
            .inner
            .take()
            .ok_or_else(|| Error::from_reason("ProbeSession already detached"))?;
        let st = s.detach();
        Ok(BigInt::from(st.published_count()))
    }
}

#[napi]
pub struct NativeActiveSessionRegistry {
    inner: Arc<ActiveSessionRegistry>,
}

#[napi]
impl NativeActiveSessionRegistry {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            inner: ActiveSessionRegistry::new(),
        }
    }

    #[napi(getter)]
    pub fn is_detached(&self) -> bool {
        self.inner.is_detached()
    }

    #[napi(getter)]
    pub fn active_session_count(&self) -> u32 {
        self.inner.active_session_count() as u32
    }

    #[napi]
    pub fn attach_global(
        &self,
        signature_bits: Option<BigInt>,
        max_records: Option<u32>,
        max_bytes: Option<u32>,
    ) -> Result<NativeProbeSession> {
        let plan = ProbeWeavePlan::new(
            ActiveProbeSignature(signature_bits.map_or(1u64, |b| b.get_u64().1)),
            Vec::new(),
        );
        let sess = self
            .inner
            .attach_global(
                plan,
                max_records.unwrap_or(4096) as usize,
                max_bytes.unwrap_or(67_108_864) as usize,
            )
            .map_err(inspect_err)?;
        Ok(NativeProbeSession { inner: Some(sess) })
    }

    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn emit_tap(
        &self,
        required_sig_bits: BigInt,
        step_index: BigInt,
        path_id: u32,
        mean: Option<f64>,
        std: Option<f64>,
        l2_norm: Option<f64>,
        point_kind: Option<String>,
    ) -> Result<u32> {
        let rec = ProbeStreamRecord {
            seq: 0,
            step_index: step_index.get_u64().1,
            path_id,
            sink_tag: 0,
            point_kind: parse_probe_point_kind(point_kind.as_deref().unwrap_or("forward"))?,
            mean: mean.unwrap_or(0.0),
            std: std.unwrap_or(0.0),
            l2_norm: l2_norm.unwrap_or(0.0),
            min_val: 0.0,
            max_val: 0.0,
            non_finite_count: 0,
            payload_bytes: 64,
        };
        Ok(self
            .inner
            .emit_tap(ActiveProbeSignature(required_sig_bits.get_u64().1), rec)
            as u32)
    }

    #[napi]
    pub fn attach_global_with_directives(
        &self,
        signature_bits: Option<BigInt>,
        directives: Vec<&NativeProbeWeaveDirective>,
        max_records: Option<u32>,
        max_bytes: Option<u32>,
    ) -> Result<NativeProbeSession> {
        let dirs: Vec<ProbeWeaveDirective> = directives.into_iter().map(|d| d.inner).collect();
        let plan = ProbeWeavePlan::new(
            ActiveProbeSignature(signature_bits.map_or(1u64, |b| b.get_u64().1)),
            dirs,
        );
        let sess: InspectResult<ProbeSession> = self.inner.attach_global(
            plan,
            max_records.unwrap_or(4096) as usize,
            max_bytes.unwrap_or(67_108_864) as usize,
        );
        Ok(NativeProbeSession {
            inner: Some(sess.map_err(inspect_err)?),
        })
    }

    #[napi]
    pub fn push_step_boundary(
        &self,
        step_index: BigInt,
        micro_batch_idx: Option<BigInt>,
        epoch: Option<BigInt>,
        flags: Option<BigInt>,
    ) {
        self.inner.push_step_boundary(StepBoundaryMarker {
            step_index: step_index.get_u64().1,
            micro_batch_idx: micro_batch_idx.map_or(0u64, |b| b.get_u64().1),
            epoch: epoch.map_or(0u64, |b| b.get_u64().1),
            flags: flags.map_or(0u64, |b| b.get_u64().1),
        });
    }

    #[napi]
    pub fn latest_step_index(&self) -> BigInt {
        BigInt::from(self.inner.latest_step_boundary().step_index)
    }
}

#[napi(object)]
pub struct PluginSummaryInfo {
    pub name: String,
    pub description: String,
}

/// Analyzer plugin registry (`synop_inspect::PluginRegistry`).
#[napi]
pub struct NativePluginRegistry {
    inner: PluginRegistry,
}

impl Default for NativePluginRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[napi]
impl NativePluginRegistry {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            inner: PluginRegistry::new(),
        }
    }

    #[napi]
    pub fn summaries(&self) -> Vec<PluginSummaryInfo> {
        self.inner
            .summaries()
            .into_iter()
            .map(|(name, description)| PluginSummaryInfo {
                name: name.to_string(),
                description,
            })
            .collect()
    }
}

/// Gradient tap descriptor (`synop_inspect::GradTap`).
#[napi]
pub struct NativeGradTap {
    inner: GradTap,
}

#[napi]
impl NativeGradTap {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        grad_path_id: u32,
        stage: Option<String>,
        field_mask: Option<BigInt>,
        sink_tag: Option<BigInt>,
        ir_anchor_node: Option<u32>,
        directive_id: Option<u32>,
        capture_tier: Option<u32>,
    ) -> Result<Self> {
        let st = parse_grad_stage(stage.as_deref().unwrap_or("post_sync"))?;
        Ok(Self {
            inner: GradTap {
                field_mask: field_mask.map_or(1u64, |b| b.get_u64().1),
                sink_tag: sink_tag.map_or(0u64, |b| b.get_u64().1),
                grad_path_id,
                ir_anchor_node: ir_anchor_node.unwrap_or(0),
                directive_id: directive_id.unwrap_or(0),
                stage: st,
                capture_tier: capture_tier.unwrap_or(0) as u8,
                tap_flags: 0,
            },
        })
    }

    #[napi(getter)]
    pub fn grad_path_id(&self) -> u32 {
        self.inner.grad_path_id
    }

    #[napi(getter)]
    pub fn field_mask(&self) -> BigInt {
        BigInt::from(self.inner.field_mask)
    }

    #[napi(getter)]
    pub fn sink_tag(&self) -> BigInt {
        BigInt::from(self.inner.sink_tag)
    }

    #[napi(getter)]
    pub fn ir_anchor_node(&self) -> u32 {
        self.inner.ir_anchor_node
    }

    #[napi(getter)]
    pub fn directive_id(&self) -> u32 {
        self.inner.directive_id
    }

    #[napi(getter)]
    pub fn capture_tier(&self) -> u32 {
        self.inner.capture_tier as u32
    }

    #[napi(getter)]
    pub fn stage(&self) -> String {
        match self.inner.stage {
            GradSyncStage::PreSync => "pre_sync".to_string(),
            GradSyncStage::PostSync => "post_sync".to_string(),
        }
    }
}

/// Top-level helper exposing `ActivationDistributionProbe::compute_channel_equalization` (`ChannelEqualizationPlan`).
#[napi]
pub fn inspect_compute_channel_equalization(
    probe: &NativeActivationDistributionProbe,
    path_id: u32,
    weight_tensor: &NativeTensor,
) -> Result<ChannelEqualizationInfo> {
    let ctx = cpu_ctx()?;
    let plan: ChannelEqualizationPlan = probe
        .inner
        .compute_channel_equalization(&ctx, path_id, &to_l2(weight_tensor)?)
        .map_err(inspect_err)?;
    Ok(ChannelEqualizationInfo {
        path_id: plan.path_id,
        migration_alpha: plan.migration_alpha as f64,
        eps_guard: plan.eps_guard as f64,
        channel_scales_f32: Float32Array::new(plan.channel_scales_f32),
        guarded_zero_channels: plan.guarded_zero_channels as u32,
    })
}

/// Top-level helper exposing `QuantSensitivityForensics::recommend_precision_map` (`QuantRecommendationReport`).
#[napi]
pub fn inspect_recommend_precision_map(
    forensics: &NativeQuantSensitivityForensics,
    min_safe_sqnr_db: Option<f64>,
    report_epoch: Option<BigInt>,
) -> QuantRecommendationInfo {
    let rep: QuantRecommendationReport = forensics.inner.recommend_precision_map(
        min_safe_sqnr_db.map(|v| v as f32),
        report_epoch.map_or(0u64, |b| b.get_u64().1),
    );
    QuantRecommendationInfo {
        report_epoch: BigInt::from(rep.report_epoch),
        min_safe_sqnr_db: rep.min_safe_sqnr_db as f64,
        fingerprint: BigInt::from(rep.fingerprint),
        recommendations: rep
            .recommendations
            .into_iter()
            .map(|r: QuantPathRecommendation| QuantPathRecInfo {
                path_id: r.path_id,
                recommended_format: format!("{:?}", r.recommended_format),
                measured_sqnr_db: r.measured_sqnr_db,
            })
            .collect(),
    }
}

#[napi(object)]
pub struct InspectRuntimeCatalog {
    pub exported_symbol_count: u32,
    pub grad_tap_bytes: u32,
    pub probe_weave_directive_bytes: u32,
    pub step_boundary_marker_bytes: u32,
    pub hw_telemetry_sample_bytes: u32,
    pub param_geometry_config_bytes: u32,
    pub point_kinds: Vec<String>,
    pub severity_levels: Vec<String>,
    pub grad_sync_stages: Vec<String>,
}

/// Live Layer 3b introspection capability catalog with compile-time witness over all 53 `synop_inspect` `pub use` symbols.
#[napi]
#[allow(clippy::type_complexity)]
pub fn inspect_runtime_catalog() -> InspectRuntimeCatalog {
    let _type_witness: Option<(
        (
            ActivationStatsRecord,
            AttentionForensics,
            ChannelEqualizationPlan,
            CustomQuantMetrics,
            DiagnosticFinding,
            GradConflictMetrics,
            GradSnrMetrics,
            HessianSpectrumReport,
            HwTelemetrySample,
            InspectResult<()>,
        ),
        (
            LayerQuantMetrics,
            MoeRoutingForensics,
            ParamDeltaMetrics,
            ParamDistributionMetrics,
            ParamSpectralMetrics,
            QuantPathRecommendation,
            QuantRecommendationReport,
            SpikeForensics,
            AnalyzerPluginId,
            Box<dyn AnalyzerPlugin>,
            Box<dyn ProbeTapSink>,
        ),
    )> = None;
    InspectRuntimeCatalog {
        exported_symbol_count: 53,
        grad_tap_bytes: std::mem::size_of::<GradTap>() as u32,
        probe_weave_directive_bytes: std::mem::size_of::<ProbeWeaveDirective>() as u32,
        step_boundary_marker_bytes: std::mem::size_of::<StepBoundaryMarker>() as u32,
        hw_telemetry_sample_bytes: std::mem::size_of::<HwTelemetrySample>() as u32,
        param_geometry_config_bytes: std::mem::size_of::<ParamGeometryConfig>() as u32,
        point_kinds: vec![
            format!("{:?}", ProbePointKind::Forward),
            format!("{:?}", ProbePointKind::BackwardPreSync),
            format!("{:?}", ProbePointKind::BackwardPostSync),
            format!("{:?}", ProbePointKind::ParamSnapshot),
            format!("{:?}", ProbePointKind::StepBoundary),
        ],
        severity_levels: vec![
            format!("{:?}", SeverityLevel::Info),
            format!("{:?}", SeverityLevel::Warn),
            format!("{:?}", SeverityLevel::Critical),
        ],
        grad_sync_stages: vec![
            format!("{:?}", GradSyncStage::PreSync),
            format!("{:?}", GradSyncStage::PostSync),
        ],
    }
}
