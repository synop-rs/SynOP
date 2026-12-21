//! Layer 3b (`synop-inspect`) Node-API v9 bindings:
//! - Non-finite scanner (`inspect_scan_non_finite`)
//! - Parameter spectral, distribution, and snapshot-delta geometry
//! - Hessian eigenspectrum & representation similarity (`inspect_linear_cka`, `inspect_orthogonal_procrustes`)
//! - Activation Welford + SmoothQuant channel equalization (`NativeActivationDistributionProbe`,
//!   `inspect_compute_channel_equalization`)
//! - Gradient conflict, SNR & gradient tap (`NativeGradConflictAnalyzer`,
//!   `NativeGradScaleAndSnrAnalyzer`, `NativeGradTap`)
//! - N-Shadow quantization sensitivity forensics (`NativeQuantSensitivityForensics`,
//!   `inspect_recommend_precision_map`)
//! - Domain forensics (`inspect_analyze_attention_weights`, `inspect_analyze_moe_routing`,
//!   `inspect_analyze_spike_rates`)
//! - Streaming telemetry, plugins & live probe session registry (`NativeOnlineWelfordState`,
//!   `NativeTelemetryCollector`, `NativeInspectReport`, `NativeProbeWeaveDirective`,
//!   `NativeProbeSessionStream`, `NativeProbeSession`, `NativeActiveSessionRegistry`,
//!   `NativePluginRegistry`)
//! - Runtime capability catalog (`inspect_runtime_catalog`)

use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;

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

use crate::foundation::{parse_dtype, parse_quant_scheme};
use crate::{cpu_ctx, NativeTensor};

fn inspect_err(e: InspectError) -> Error {
    match e {
        InspectError::InvalidArgument(_)
        | InspectError::InvalidArgumentDetail(_)
        | InspectError::EmptyObservation(_) => Error::new(Status::InvalidArg, e.to_string()),
        _ => Error::new(Status::GenericFailure, e.to_string()),
    }
}

fn to_l2(t: &NativeTensor) -> Result<L2Tensor> {
    Ok(L2Tensor::from_dense(t.tensor_ref()?.clone()))
}

fn parse_grad_stage(name: &str) -> Result<GradSyncStage> {
    match name.to_ascii_lowercase().as_str() {
        "pre" | "pre_sync" | "presync" => Ok(GradSyncStage::PreSync),
        "post" | "post_sync" | "postsync" => Ok(GradSyncStage::PostSync),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown grad stage '{other}'"),
        )),
    }
}

fn parse_severity(name: &str) -> Result<SeverityLevel> {
    match name.to_ascii_lowercase().as_str() {
        "info" => Ok(SeverityLevel::Info),
        "warning" | "warn" => Ok(SeverityLevel::Warn),
        "critical" | "error" => Ok(SeverityLevel::Critical),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown severity '{other}'"),
        )),
    }
}

fn parse_probe_point_kind(name: &str) -> Result<ProbePointKind> {
    match name.to_ascii_lowercase().as_str() {
        "forward" | "fwd" => Ok(ProbePointKind::Forward),
        "backward_pre_sync" | "pre_sync" => Ok(ProbePointKind::BackwardPreSync),
        "backward_post_sync" | "post_sync" => Ok(ProbePointKind::BackwardPostSync),
        "param_snapshot" | "param" => Ok(ProbePointKind::ParamSnapshot),
        "step_boundary" | "step" => Ok(ProbePointKind::StepBoundary),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown ProbePointKind '{other}'"),
        )),
    }
}

#[napi(object)]
pub struct NonFiniteCounts {
    pub nan_count: BigInt,
    pub inf_count: BigInt,
}

#[napi]
pub fn inspect_scan_non_finite(tensor: &NativeTensor) -> Result<NonFiniteCounts> {
    let ctx = cpu_ctx()?;
    let (nans, infs) = rust_scan_non_finite(&ctx, &to_l2(tensor)?).map_err(inspect_err)?;
    Ok(NonFiniteCounts {
        nan_count: BigInt::from(nans),
        inf_count: BigInt::from(infs),
    })
}

#[napi(object)]
pub struct ParamSpectralInfo {
    pub path_id: u32,
    pub rows: u32,
    pub cols: u32,
    pub sigma_max: f64,
    pub sigma_min: f64,
    pub condition_number: f64,
    pub frobenius_norm: f64,
    pub stable_rank: f64,
    pub effective_rank: f64,
    pub orthogonality_error: f64,
    pub heavy_tail_alpha: f64,
    pub mp_lambda_plus: f64,
    pub mp_outlier_count: u32,
}

#[napi]
pub fn inspect_analyze_param_spectral(
    weight: &NativeTensor,
    path_id: Option<u32>,
    seed: Option<BigInt>,
) -> Result<ParamSpectralInfo> {
    let ctx = cpu_ctx()?;
    let analyzer = ParamMatrixSpectralAnalyzer::new(ParamGeometryConfig::new(
        seed.map_or(42u64, |b| b.get_u64().1),
    ));
    let m = analyzer
        .analyze_param(&ctx, path_id.unwrap_or(0), &to_l2(weight)?)
        .map_err(inspect_err)?;
    Ok(ParamSpectralInfo {
        path_id: m.path_id,
        rows: m.rows as u32,
        cols: m.cols as u32,
        sigma_max: m.sigma_max,
        sigma_min: m.sigma_min,
        condition_number: m.condition_number,
        frobenius_norm: m.frobenius_norm,
        stable_rank: m.stable_rank,
        effective_rank: m.effective_rank,
        orthogonality_error: m.orthogonality_error,
        heavy_tail_alpha: m.heavy_tail_alpha,
        mp_lambda_plus: m.mp_lambda_plus,
        mp_outlier_count: m.mp_outlier_count as u32,
    })
}

#[napi(object)]
pub struct ParamDistributionInfo {
    pub path_id: u32,
    pub numel: BigInt,
    pub mean: f64,
    pub std: f64,
    pub skewness: f64,
    pub excess_kurtosis: f64,
    pub l1_norm: f64,
    pub l2_norm: f64,
    pub linf_norm: f64,
    pub near_zero_ratio: f64,
    pub dead_channels: u32,
    pub non_finite_count: BigInt,
}

#[napi]
pub fn inspect_analyze_param_distribution(
    weight: &NativeTensor,
    path_id: Option<u32>,
    seed: Option<BigInt>,
) -> Result<ParamDistributionInfo> {
    let ctx = cpu_ctx()?;
    let analyzer = ParamDistributionAnalyzer::new(ParamGeometryConfig::new(
        seed.map_or(42u64, |b| b.get_u64().1),
    ));
    let m = analyzer
        .analyze_param(&ctx, path_id.unwrap_or(0), &to_l2(weight)?)
        .map_err(inspect_err)?;
    Ok(ParamDistributionInfo {
        path_id: m.path_id,
        numel: BigInt::from(m.numel as u64),
        mean: m.mean,
        std: m.std,
        skewness: m.skewness,
        excess_kurtosis: m.excess_kurtosis,
        l1_norm: m.l1_norm,
        l2_norm: m.l2_norm,
        linf_norm: m.linf_norm,
        near_zero_ratio: m.near_zero_ratio,
        dead_channels: m.dead_channels as u32,
        non_finite_count: BigInt::from(m.non_finite_count),
    })
}

#[napi(object)]
pub struct ParamDeltaInfo {
    pub path_id: u32,
    pub step_a: BigInt,
    pub step_b: BigInt,
    pub delta_fro_norm: f64,
    pub relative_update_ratio: f64,
    pub cosine_similarity: f64,
    pub principal_angles_rad: Vec<f64>,
}

#[napi]
pub fn inspect_analyze_param_delta(
    weight_a: &NativeTensor,
    weight_b: &NativeTensor,
    path_id: Option<u32>,
    step_a: Option<BigInt>,
    step_b: Option<BigInt>,
    seed: Option<BigInt>,
) -> Result<ParamDeltaInfo> {
    let ctx = cpu_ctx()?;
    let analyzer = ParamSnapshotDeltaAnalyzer::new(ParamGeometryConfig::new(
        seed.map_or(42u64, |b| b.get_u64().1),
    ));
    let m = analyzer
        .analyze_delta_pair(
            &ctx,
            path_id.unwrap_or(0),
            &to_l2(weight_a)?,
            &to_l2(weight_b)?,
            step_a.map_or(0u64, |b| b.get_u64().1),
            step_b.map_or(1u64, |b| b.get_u64().1),
        )
        .map_err(inspect_err)?;
    Ok(ParamDeltaInfo {
        path_id: m.path_id,
        step_a: BigInt::from(m.step_a),
        step_b: BigInt::from(m.step_b),
        delta_fro_norm: m.delta_fro_norm,
        relative_update_ratio: m.relative_update_ratio,
        cosine_similarity: m.cosine_similarity,
        principal_angles_rad: m.principal_angles_rad,
    })
}

#[napi(object)]
pub struct HessianSpectrumInfo {
    pub top_eigenvalues: Vec<f64>,
    pub sharpness_lambda_max: f64,
    pub hutchinson_trace: f64,
    pub negative_curvature_count: u32,
}

#[napi]
pub fn inspect_analyze_hessian_matrix(
    hessian_matrix: &NativeTensor,
    top_k: Option<u32>,
    trace_samples: Option<u32>,
    seed: Option<BigInt>,
) -> Result<HessianSpectrumInfo> {
    let ctx = cpu_ctx()?;
    let op = DenseLinearOperator::new(to_l2(hessian_matrix)?, true, false)
        .map_err(|e| Error::new(Status::InvalidArg, format!("{e:?}")))?;
    let mut probe = HessianSpectrumProbe::default();
    probe.trace_samples = trace_samples.unwrap_or(8) as usize;
    probe.seed = seed.map_or(42u64, |b| b.get_u64().1);
    let rep = probe
        .analyze(&ctx, &op, top_k.unwrap_or(2) as usize)
        .map_err(inspect_err)?;
    Ok(HessianSpectrumInfo {
        top_eigenvalues: rep.top_eigenvalues,
        sharpness_lambda_max: rep.sharpness_lambda_max,
        hutchinson_trace: rep.hutchinson_trace,
        negative_curvature_count: rep.negative_curvature_count as u32,
    })
}

#[napi]
pub fn inspect_linear_cka(
    x: &NativeTensor,
    y: &NativeTensor,
    eps_guard: Option<f64>,
) -> Result<f64> {
    let ctx = cpu_ctx()?;
    let probe = RepresentationSimilarityProbe::new(eps_guard.unwrap_or(1e-12));
    probe
        .linear_cka(&ctx, &to_l2(x)?, &to_l2(y)?)
        .map_err(inspect_err)
}

#[napi]
pub fn inspect_orthogonal_procrustes(
    x: &NativeTensor,
    y: &NativeTensor,
    eps_guard: Option<f64>,
) -> Result<f64> {
    let ctx = cpu_ctx()?;
    let probe = RepresentationSimilarityProbe::new(eps_guard.unwrap_or(1e-12));
    probe
        .orthogonal_procrustes(&ctx, &to_l2(x)?, &to_l2(y)?)
        .map_err(inspect_err)
}

#[napi(object)]
pub struct ActivationStatsInfo {
    pub path_id: u32,
    pub count: BigInt,
    pub mean: f64,
    pub std: f64,
    pub min_val: f64,
    pub max_val: f64,
    pub outlier_ratio: f64,
    pub non_finite_count: BigInt,
}

#[napi(object)]
pub struct ChannelEqualizationInfo {
    pub path_id: u32,
    pub migration_alpha: f64,
    pub eps_guard: f64,
    pub channel_scales_f32: Float32Array,
    pub guarded_zero_channels: u32,
}

#[napi]
pub struct NativeActivationDistributionProbe {
    inner: ActivationDistributionProbe,
}

#[napi]
impl NativeActivationDistributionProbe {
    #[napi(constructor)]
    pub fn new(
        outlier_sigma: Option<f64>,
        migration_alpha: Option<f64>,
        eps_guard: Option<f64>,
    ) -> Self {
        Self {
            inner: ActivationDistributionProbe::new(
                outlier_sigma.unwrap_or(3.0),
                migration_alpha.unwrap_or(0.5) as f32,
                eps_guard.unwrap_or(1e-5) as f32,
            ),
        }
    }

    #[napi]
    pub fn observe_activation(&self, path_id: u32, activation: &NativeTensor) -> Result<()> {
        let ctx = cpu_ctx()?;
        self.inner
            .observe_activation(&ctx, path_id, &to_l2(activation)?)
            .map_err(inspect_err)
    }

    #[napi]
    pub fn finalize_path(&self, path_id: u32) -> Result<ActivationStatsInfo> {
        let r = self.inner.finalize_path(path_id).map_err(inspect_err)?;
        Ok(ActivationStatsInfo {
            path_id: r.path_id,
            count: BigInt::from(r.count),
            mean: r.mean,
            std: r.std,
            min_val: r.min_val,
            max_val: r.max_val,
            outlier_ratio: r.outlier_ratio,
            non_finite_count: BigInt::from(r.non_finite_count),
        })
    }

    #[napi]
    pub fn compute_channel_equalization(
        &self,
        path_id: u32,
        weight: &NativeTensor,
    ) -> Result<ChannelEqualizationInfo> {
        let ctx = cpu_ctx()?;
        let p = self
            .inner
            .compute_channel_equalization(&ctx, path_id, &to_l2(weight)?)
            .map_err(inspect_err)?;
        Ok(ChannelEqualizationInfo {
            path_id: p.path_id,
            migration_alpha: p.migration_alpha as f64,
            eps_guard: p.eps_guard as f64,
            channel_scales_f32: Float32Array::new(p.channel_scales_f32),
            guarded_zero_channels: p.guarded_zero_channels as u32,
        })
    }
}

#[napi(object)]
pub struct GradConflictInfo {
    pub lhs_path_id: u32,
    pub rhs_path_id: u32,
    pub cosine_similarity: f64,
    pub is_conflicting: bool,
}

#[napi]
pub struct NativeGradConflictAnalyzer {
    inner: GradConflictAnalyzer,
}

#[napi]
impl NativeGradConflictAnalyzer {
    #[napi(constructor)]
    pub fn new(stage: Option<String>, eps: Option<f64>) -> Result<Self> {
        Ok(Self {
            inner: GradConflictAnalyzer::new(
                parse_grad_stage(stage.as_deref().unwrap_or("post_sync"))?,
                eps.unwrap_or(1e-12),
            ),
        })
    }

    #[napi]
    pub fn submit_grad(
        &self,
        task_id: BigInt,
        path_id: u32,
        grad: &NativeTensor,
        stage: Option<String>,
    ) -> Result<()> {
        let ctx = cpu_ctx()?;
        self.inner
            .submit_grad(
                &ctx,
                task_id.get_u64().1,
                path_id,
                parse_grad_stage(stage.as_deref().unwrap_or("post_sync"))?,
                &to_l2(grad)?,
            )
            .map_err(inspect_err)
    }

    #[napi]
    pub fn finalize_task(&self, task_id: BigInt) -> Vec<GradConflictInfo> {
        self.inner
            .finalize_task(task_id.get_u64().1)
            .into_iter()
            .map(|m| GradConflictInfo {
                lhs_path_id: m.lhs_path_id,
                rhs_path_id: m.rhs_path_id,
                cosine_similarity: m.cosine_similarity,
                is_conflicting: m.is_conflicting,
            })
            .collect()
    }
}

#[napi(object)]
pub struct GradSnrInfo {
    pub path_id: u32,
    pub sample_count: u32,
    pub mean_grad_l2: f64,
    pub noise_std_l2: f64,
    pub snr: f64,
    pub update_to_weight_ratio: f64,
}

#[napi]
pub struct NativeGradScaleAndSnrAnalyzer {
    inner: GradScaleAndSnrAnalyzer,
}

#[napi]
impl NativeGradScaleAndSnrAnalyzer {
    #[napi(constructor)]
    pub fn new(eps: Option<f64>) -> Self {
        Self {
            inner: GradScaleAndSnrAnalyzer::new(eps.unwrap_or(1e-12)),
        }
    }

    #[napi]
    pub fn observe_microbatch_grad(&self, path_id: u32, grad: &NativeTensor) -> Result<()> {
        let ctx = cpu_ctx()?;
        self.inner
            .observe_microbatch_grad(&ctx, path_id, &to_l2(grad)?)
            .map_err(inspect_err)
    }

    #[napi]
    pub fn finalize_path(
        &self,
        path_id: u32,
        param_l2_norm: f64,
        lr_hint: f64,
    ) -> Result<GradSnrInfo> {
        let m = self
            .inner
            .finalize_path(path_id, param_l2_norm, lr_hint)
            .map_err(inspect_err)?;
        Ok(GradSnrInfo {
            path_id: m.path_id,
            sample_count: m.sample_count as u32,
            mean_grad_l2: m.mean_grad_l2,
            noise_std_l2: m.noise_std_l2,
            snr: m.snr,
            update_to_weight_ratio: m.update_to_weight_ratio,
        })
    }
}

#[napi(object)]
pub struct LayerQuantMetricsInfo {
    pub path_id: u32,
    pub sqnr_db: f64,
    pub max_abs_err: f64,
    pub signal_energy: f64,
    pub noise_energy: f64,
    pub sample_count: BigInt,
}

#[napi(object)]
pub struct QuantPathRecInfo {
    pub path_id: u32,
    pub recommended_format: String,
    pub measured_sqnr_db: f64,
}

#[napi(object)]
pub struct QuantRecommendationInfo {
    pub report_epoch: BigInt,
    pub min_safe_sqnr_db: f64,
    pub fingerprint: BigInt,
    pub recommendations: Vec<QuantPathRecInfo>,
}

#[napi]
pub struct NativeQuantSensitivityForensics {
    inner: QuantSensitivityForensics,
}

#[napi]
impl NativeQuantSensitivityForensics {
    #[napi(constructor)]
    pub fn new(
        candidate_schemes: Vec<String>,
        fallback_dtype: String,
        min_safe_sqnr_db: Option<f64>,
    ) -> Result<Self> {
        let mut schemes = Vec::with_capacity(candidate_schemes.len());
        for s in &candidate_schemes {
            schemes.push(parse_quant_scheme(s)?);
        }
        let fb = parse_dtype(&fallback_dtype)?;
        let inner = QuantSensitivityForensics::new(
            schemes,
            fb,
            min_safe_sqnr_db.unwrap_or(20.0) as f32,
        )
        .map_err(inspect_err)?;
        Ok(Self { inner })
    }

    #[napi]
    pub fn observe(&self, path_id: u32, clean_tensor: &NativeTensor) -> Result<()> {
        let ctx = cpu_ctx()?;
        self.inner
            .observe_n_shadow_dense_tap(&ctx, path_id, clean_tensor.tensor_ref()?)
            .map_err(inspect_err)
    }

    #[napi]
    pub fn metrics_for(
        &self,
        path_id: u32,
        scheme: String,
    ) -> Result<Option<LayerQuantMetricsInfo>> {
        let qs = parse_quant_scheme(&scheme)?;
        Ok(self
            .inner
            .metrics_for(path_id, qs)
            .map(|m| LayerQuantMetricsInfo {
                path_id: m.path_id,
                sqnr_db: m.sqnr_db,
                max_abs_err: m.max_abs_err,
                signal_energy: m.signal_energy,
                noise_energy: m.noise_energy,
                sample_count: BigInt::from(m.sample_count),
            }))
    }

    #[napi]
    pub fn recommend_precision_map(
        &self,
        min_safe_sqnr_db: Option<f64>,
        report_epoch: Option<BigInt>,
    ) -> QuantRecommendationInfo {
        let rep = self.inner.recommend_precision_map(
            min_safe_sqnr_db.map(|v| v as f32),
            report_epoch.map_or(1u64, |b| b.get_u64().1),
        );
        QuantRecommendationInfo {
            report_epoch: BigInt::from(rep.report_epoch),
            min_safe_sqnr_db: rep.min_safe_sqnr_db as f64,
            fingerprint: BigInt::from(rep.fingerprint),
            recommendations: rep
                .recommendations
                .into_iter()
                .map(|r| QuantPathRecInfo {
                    path_id: r.path_id,
                    recommended_format: format!("{:?}", r.recommended_format),
                    measured_sqnr_db: r.measured_sqnr_db,
                })
                .collect(),
        }
    }
}

#[napi(object)]
pub struct AttentionForensicsInfo {
    pub mean_entropy_nats: f64,
    pub sink_token_mass_pos0: f64,
    pub collapsed_head_count: u32,
}

#[napi]
pub fn inspect_analyze_attention_weights(attn_probs: &NativeTensor) -> Result<AttentionForensicsInfo> {
    let ctx = cpu_ctx()?;
    let f = rust_analyze_attention_weights(&ctx, &to_l2(attn_probs)?).map_err(inspect_err)?;
    Ok(AttentionForensicsInfo {
        mean_entropy_nats: f.mean_entropy_nats,
        sink_token_mass_pos0: f.sink_token_mass_pos0,
        collapsed_head_count: f.collapsed_head_count as u32,
    })
}

#[napi(object)]
pub struct MoeRoutingForensicsInfo {
    pub num_experts: u32,
    pub load_cv: f64,
    pub gini_coefficient: f64,
    pub dead_expert_count: u32,
}

#[napi]
pub fn inspect_analyze_moe_routing(expert_token_counts: Vec<BigInt>) -> Result<MoeRoutingForensicsInfo> {
    let counts: Vec<u64> = expert_token_counts.into_iter().map(|b| b.get_u64().1).collect();
    let f = rust_analyze_moe_routing(&counts).map_err(inspect_err)?;
    Ok(MoeRoutingForensicsInfo {
        num_experts: f.num_experts as u32,
        load_cv: f.load_cv,
        gini_coefficient: f.gini_coefficient,
        dead_expert_count: f.dead_expert_count as u32,
    })
}

#[napi(object)]
pub struct SpikeForensicsInfo {
    pub mean_firing_rate: f64,
    pub silent_neuron_ratio: f64,
    pub saturated_neuron_ratio: f64,
}

#[napi]
pub fn inspect_analyze_spike_rates(spikes: &NativeTensor) -> Result<SpikeForensicsInfo> {
    let ctx = cpu_ctx()?;
    let f = rust_analyze_spike_rates(&ctx, &to_l2(spikes)?).map_err(inspect_err)?;
    Ok(SpikeForensicsInfo {
        mean_firing_rate: f.mean_firing_rate,
        silent_neuron_ratio: f.silent_neuron_ratio,
        saturated_neuron_ratio: f.saturated_neuron_ratio,
    })
}

#[napi(object)]
pub struct LogitEntropyForensicsInfo {
    pub mean_entropy_nats: f64,
    pub min_entropy_nats: f64,
    pub max_entropy_nats: f64,
    pub normalized_entropy: f64,
    pub perplexity: f64,
    pub mean_top1_prob: f64,
    pub mean_top1_top2_margin: f64,
    pub max_abs_logit: f64,
    pub z_loss_mean: f64,
    pub non_finite_count: BigInt,
    pub overflow_risk_positions: BigInt,
    pub low_entropy_positions: BigInt,
    pub high_entropy_positions: BigInt,
    pub num_positions: BigInt,
    pub vocab_size: BigInt,
    pub has_alerts: bool,
}

#[napi]
pub fn inspect_analyze_logit_entropy(
    logits: &NativeTensor,
    overflow_logit_threshold: Option<f64>,
    low_entropy_ratio_threshold: Option<f64>,
    high_entropy_ratio_threshold: Option<f64>,
) -> Result<LogitEntropyForensicsInfo> {
    let ctx = cpu_ctx()?;
    let cfg = LogitEntropyConfig {
        overflow_logit_threshold: overflow_logit_threshold.unwrap_or(80.0),
        low_entropy_ratio_threshold: low_entropy_ratio_threshold.unwrap_or(0.02),
        high_entropy_ratio_threshold: high_entropy_ratio_threshold.unwrap_or(0.98),
    };
    let f: LogitEntropyForensics =
        rust_analyze_logit_entropy(&ctx, &to_l2(logits)?, cfg).map_err(inspect_err)?;
    Ok(LogitEntropyForensicsInfo {
        mean_entropy_nats: f.mean_entropy_nats,
        min_entropy_nats: f.min_entropy_nats,
        max_entropy_nats: f.max_entropy_nats,
        normalized_entropy: f.normalized_entropy,
        perplexity: f.perplexity,
        mean_top1_prob: f.mean_top1_prob,
        mean_top1_top2_margin: f.mean_top1_top2_margin,
        max_abs_logit: f.max_abs_logit,
        z_loss_mean: f.z_loss_mean,
        non_finite_count: BigInt::from(f.non_finite_count),
        overflow_risk_positions: BigInt::from(f.overflow_risk_positions),
        low_entropy_positions: BigInt::from(f.low_entropy_positions),
        high_entropy_positions: BigInt::from(f.high_entropy_positions),
        num_positions: BigInt::from(f.num_positions),
        vocab_size: BigInt::from(f.vocab_size),
        has_alerts: f.has_alerts(),
    })
}

#[napi]
pub struct NativeOnlineWelfordState {
    inner: OnlineWelfordState,
}

#[napi]
impl NativeOnlineWelfordState {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            inner: OnlineWelfordState::new(),
        }
    }
    #[napi]
    pub fn update(&mut self, values: Float32Array) {
        self.inner.update_slice(values.as_ref());
    }
    #[napi(getter)]
    pub fn count(&self) -> BigInt {
        BigInt::from(self.inner.count)
    }
    #[napi(getter)]
    pub fn mean(&self) -> f64 {
        self.inner.mean
    }
    #[napi]
    pub fn variance(&self) -> f64 {
        self.inner.variance()
    }
    #[napi]
    pub fn std(&self) -> f64 {
        self.inner.std()
    }
    #[napi]
    pub fn l2_norm(&self) -> f64 {
        self.inner.l2_norm()
    }
    #[napi]
    pub fn skewness(&self) -> f64 {
        self.inner.skewness()
    }
    #[napi]
    pub fn excess_kurtosis(&self) -> f64 {
        self.inner.excess_kurtosis()
    }
}

#[napi(object)]
pub struct HwTelemetrySampleInfo {
    pub timestamp_ns: BigInt,
    pub allocated_bytes: BigInt,
    pub peak_bytes: BigInt,
    pub kernel_launches: BigInt,
    pub elapsed_us: BigInt,
}

#[napi]
pub struct NativeTelemetryCollector {
    inner: TelemetryCollector,
}

#[napi]
impl NativeTelemetryCollector {
    #[napi(constructor)]
    pub fn new(max_samples: Option<u32>) -> Self {
        Self {
            inner: TelemetryCollector::new(max_samples.unwrap_or(256) as usize),
        }
    }

    #[napi]
    pub fn record(
        &self,
        allocated_bytes: BigInt,
        peak_bytes: BigInt,
        kernel_launches: BigInt,
        elapsed_us: BigInt,
    ) -> Result<()> {
        let ctx = cpu_ctx()?;
        let _ = self.inner.record(
            ctx.device().handle(),
            allocated_bytes.get_u64().1,
            peak_bytes.get_u64().1,
            kernel_launches.get_u64().1,
            elapsed_us.get_u64().1,
        );
        Ok(())
    }

    #[napi]
    pub fn max_peak_bytes(&self) -> BigInt {
        BigInt::from(self.inner.max_peak_bytes())
    }

    #[napi]
    pub fn snapshot(&self) -> Vec<HwTelemetrySampleInfo> {
        self.inner
            .snapshot()
            .into_iter()
            .map(|s| HwTelemetrySampleInfo {
                timestamp_ns: BigInt::from(s.timestamp_ns),
                allocated_bytes: BigInt::from(s.allocated_bytes),
                peak_bytes: BigInt::from(s.peak_bytes),
                kernel_launches: BigInt::from(s.kernel_launches),
                elapsed_us: BigInt::from(s.elapsed_us),
            })
            .collect()
    }
}

#[napi]
pub struct NativeInspectReport {
    inner: InspectReport,
}

#[napi]
impl NativeInspectReport {
    #[napi(constructor)]
    pub fn new(step_index: BigInt) -> Self {
        Self {
            inner: InspectReport::new(step_index.get_u64().1),
        }
    }
    #[napi]
    pub fn push_finding(&mut self, severity: String, path_id: u32, message: String) -> Result<()> {
        let sev = parse_severity(&severity)?;
        self.inner
            .push_finding(sev, "ts_diagnostic", path_id, message);
        Ok(())
    }
    #[napi]
    pub fn has_critical(&self) -> bool {
        self.inner.has_critical()
    }
    #[napi]
    pub fn count_by_severity(&self, severity: String) -> Result<u32> {
        Ok(self.inner.count_by_severity(parse_severity(&severity)?) as u32)
    }
    #[napi]
    pub fn format_warnings(&self, min_severity: Option<String>) -> Result<String> {
        let sev = parse_severity(min_severity.as_deref().unwrap_or("warning"))?;
        Ok(self.inner.format_warnings(sev))
    }
    #[napi]
    pub fn warning_messages(&self, min_severity: Option<String>) -> Result<Vec<String>> {
        let sev = parse_severity(min_severity.as_deref().unwrap_or("warning"))?;
        Ok(self.inner.warning_messages(sev))
    }
    #[napi]
    pub fn emit_warnings_stderr(&self, min_severity: Option<String>) -> Result<u32> {
        let sev = parse_severity(min_severity.as_deref().unwrap_or("warning"))?;
        Ok(self.inner.emit_warnings_stderr(sev) as u32)
    }
}

/// Probe weave directive (`synop_inspect::ProbeWeaveDirective`).
#[napi]
pub struct NativeProbeWeaveDirective {
    pub(crate) inner: ProbeWeaveDirective,
}

#[napi]
impl NativeProbeWeaveDirective {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        target_path_id: u32,
        point_kind: Option<String>,
        field_mask: Option<BigInt>,
        sink_tag: Option<BigInt>,
        sample_every_n: Option<u32>,
        directive_id: Option<u32>,
        flags: Option<u32>,
    ) -> Result<Self> {
        Ok(Self {
            inner: ProbeWeaveDirective {
                field_mask: field_mask.map_or(1u64, |b| b.get_u64().1),
                sink_tag: sink_tag.map_or(0u64, |b| b.get_u64().1),
                target_path_id,
                directive_id: directive_id.unwrap_or(0),
                sample_every_n: sample_every_n.unwrap_or(1) as u16,
                point_kind: parse_probe_point_kind(point_kind.as_deref().unwrap_or("forward"))?,
                flags: flags.unwrap_or(0) as u8,
                _pad: [0; 4],
            },
        })
    }

    #[napi(getter)]
    pub fn target_path_id(&self) -> u32 {
        self.inner.target_path_id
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
    pub fn sample_every_n(&self) -> u32 {
        self.inner.sample_every_n as u32
    }

    #[napi(getter)]
    pub fn directive_id(&self) -> u32 {
        self.inner.directive_id
    }

    #[napi(getter)]
    pub fn flags(&self) -> u32 {
        self.inner.flags as u32
    }

    #[napi(getter)]
    pub fn point_kind(&self) -> String {
        format!("{:?}", self.inner.point_kind)
    }
}

#[napi(object)]
pub struct ProbeStreamRecordInfo {
    pub seq: BigInt,
    pub step_index: BigInt,
    pub path_id: u32,
    pub sink_tag: BigInt,
    pub point_kind: String,
    pub mean: f64,
    pub std: f64,
    pub l2_norm: f64,
    pub min_val: f64,
    pub max_val: f64,
    pub non_finite_count: BigInt,
    pub payload_bytes: u32,
}

#[napi]
pub struct NativeProbeSessionStream {
    inner: Arc<ProbeSessionStream>,
}

#[napi]
impl NativeProbeSessionStream {
    #[napi(getter)]
    pub fn session_id(&self) -> BigInt {
        let sid: ProbeSessionId = self.inner.session_id();
        BigInt::from(sid.raw())
    }
    #[napi(getter)]
    pub fn is_closed(&self) -> bool {
        self.inner.is_closed()
    }
    #[napi(getter)]
    pub fn active_signature_bits(&self) -> BigInt {
        BigInt::from(self.inner.active_signature().0)
    }
    #[napi(getter)]
    pub fn published_count(&self) -> BigInt {
        BigInt::from(self.inner.published_count())
    }
    #[napi(getter)]
    pub fn dropped_count(&self) -> BigInt {
        BigInt::from(self.inner.dropped_count())
    }
    #[napi]
    pub fn drain_count(&self) -> u32 {
        self.inner.drain_records().len() as u32
    }
    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn publish_record(
        &self,
        step_index: BigInt,
        path_id: u32,
        mean: Option<f64>,
        std: Option<f64>,
        l2_norm: Option<f64>,
        min_val: Option<f64>,
        max_val: Option<f64>,
        non_finite_count: Option<BigInt>,
        point_kind: Option<String>,
        sink_tag: Option<BigInt>,
        payload_bytes: Option<u32>,
    ) -> Result<bool> {
        let rec = ProbeStreamRecord {
            seq: 0,
            step_index: step_index.get_u64().1,
            path_id,
            sink_tag: sink_tag.map_or(0u64, |b| b.get_u64().1),
            point_kind: parse_probe_point_kind(point_kind.as_deref().unwrap_or("forward"))?,
            mean: mean.unwrap_or(0.0),
            std: std.unwrap_or(0.0),
            l2_norm: l2_norm.unwrap_or(0.0),
            min_val: min_val.unwrap_or(0.0),
            max_val: max_val.unwrap_or(0.0),
            non_finite_count: non_finite_count.map_or(0u64, |b| b.get_u64().1),
            payload_bytes: payload_bytes.unwrap_or(64) as usize,
        };
        Ok(self.inner.publish_record(rec))
    }
    #[napi]
    pub fn drain_records(&self) -> Vec<ProbeStreamRecordInfo> {
        self.inner
            .drain_records()
            .into_iter()
            .map(|r| ProbeStreamRecordInfo {
                seq: BigInt::from(r.seq),
                step_index: BigInt::from(r.step_index),
                path_id: r.path_id,
                sink_tag: BigInt::from(r.sink_tag),
                point_kind: format!("{:?}", r.point_kind),
                mean: r.mean,
                std: r.std,
                l2_norm: r.l2_norm,
                min_val: r.min_val,
                max_val: r.max_val,
                non_finite_count: BigInt::from(r.non_finite_count),
                payload_bytes: r.payload_bytes as u32,
            })
            .collect()
    }
}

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
