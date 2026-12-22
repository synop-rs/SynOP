use napi::bindgen_prelude::*;
use napi_derive::napi;
use synop_inspect::{
    scan_non_finite as rust_scan_non_finite,
    ActivationDistributionProbe,
    GradConflictAnalyzer,
    GradScaleAndSnrAnalyzer,
    GradSyncStage,
    HessianSpectrumProbe,
    InspectError,
    ParamDistributionAnalyzer,
    ParamGeometryConfig,
    ParamMatrixSpectralAnalyzer,
    ParamSnapshotDeltaAnalyzer,
    ProbePointKind,
    QuantSensitivityForensics,
    RepresentationSimilarityProbe,
    SeverityLevel,
};
use synop_tensor::{DenseLinearOperator, Tensor as L2Tensor};
use crate::foundation::{parse_dtype, parse_quant_scheme};
use crate::{cpu_ctx, NativeTensor};

pub(super) fn inspect_err(e: InspectError) -> Error {
    match e {
        InspectError::InvalidArgument(_)
        | InspectError::InvalidArgumentDetail(_)
        | InspectError::EmptyObservation(_) => Error::new(Status::InvalidArg, e.to_string()),
        _ => Error::new(Status::GenericFailure, e.to_string()),
    }
}

pub(super) fn to_l2(t: &NativeTensor) -> Result<L2Tensor> {
    Ok(L2Tensor::from_dense(t.tensor_ref()?.clone()))
}

pub(super) fn parse_grad_stage(name: &str) -> Result<GradSyncStage> {
    match name.to_ascii_lowercase().as_str() {
        "pre" | "pre_sync" | "presync" => Ok(GradSyncStage::PreSync),
        "post" | "post_sync" | "postsync" => Ok(GradSyncStage::PostSync),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown grad stage '{other}'"),
        )),
    }
}

pub(super) fn parse_severity(name: &str) -> Result<SeverityLevel> {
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

pub(super) fn parse_probe_point_kind(name: &str) -> Result<ProbePointKind> {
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
    pub(super) inner: ActivationDistributionProbe,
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
    pub(super) inner: QuantSensitivityForensics,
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
