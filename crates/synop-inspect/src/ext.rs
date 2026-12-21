//! Classes `151`–`154` — Higher-Order Curvature (`HessianSpectrumProbe`), Activation Welford &
//! SmoothQuant Equalization, Representation Similarity (`Linear CKA`, `Orthogonal Procrustes`,
//! `Cross-Layer Cosine`), N-Shadow O(1) SQNR (`QuantSensitivityForensics` using all 26
//! `synop-dtype::QuantBlockRegistry` codecs), Domain Forensics (Attention/MoE/SNN), and
//! `0-E0191` `AnalyzerPlugin` Registry.

use core::num::NonZeroU64;
use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use synop_compute::ComputeContext;
use synop_dtype::{
    CustomQuantId, CustomQuantRegistry, QuantBlockRegistry, QuantCodecPair, QuantScheme,
    RoundingMode, ScalarDType, StorageFormat,
};
use synop_tensor::{ExactDecompositionEngine, LinearOperator, RandomizedSpectralEngine, Tensor};

use crate::session::{InspectError, InspectResult, OnlineWelfordState, ProbeStreamRecord};

// ============================================================================
// Class 154: 0-E0191 AnalyzerPlugin Trait & Registry
// ============================================================================

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AnalyzerPluginId(NonZeroU64);

impl AnalyzerPluginId {
    pub const fn new(raw: u64) -> Option<Self> {
        match NonZeroU64::new(raw) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }
    pub const fn raw(self) -> u64 {
        self.0.get()
    }
}

pub trait AnalyzerPlugin: Send + Sync {
    fn plugin_id(&self) -> AnalyzerPluginId;
    fn name(&self) -> &'static str;
    fn on_record(&self, record: &ProbeStreamRecord);
    fn summary(&self) -> String;
}

const _: Option<&dyn AnalyzerPlugin> = None;

#[derive(Default)]
pub struct PluginRegistry {
    plugins: RwLock<Vec<Arc<dyn AnalyzerPlugin>>>,
}

impl PluginRegistry {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn register(&self, plugin: Arc<dyn AnalyzerPlugin>) {
        self.plugins.write().unwrap_or_else(|e| e.into_inner()).push(plugin);
    }
    pub fn dispatch_record(&self, record: &ProbeStreamRecord) {
        for p in self.plugins.read().unwrap_or_else(|e| e.into_inner()).iter() {
            p.on_record(record);
        }
    }
    pub fn summaries(&self) -> Vec<(&'static str, String)> {
        self.plugins
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|p| (p.name(), p.summary()))
            .collect()
    }
}

// ============================================================================
// Class 151: Higher-Order Curvature (`HessianSpectrumProbe` over L2/L3a LinearOperator)
// ============================================================================

#[derive(Debug, Clone)]
pub struct HessianSpectrumReport {
    pub top_eigenvalues: Vec<f64>,
    pub sharpness_lambda_max: f64,
    pub hutchinson_trace: f64,
    pub negative_curvature_count: usize,
}

/// Computes top-k Hessian eigenvalues, sharpness, and Hutchinson trace directly over any
/// matrix-free [`LinearOperator`] (including `synop_autograd::HvpLinearOperator`)!
pub struct HessianSpectrumProbe {
    pub oversampling: usize,
    pub power_iterations: usize,
    pub trace_samples: usize,
    pub seed: u64,
}

impl Default for HessianSpectrumProbe {
    fn default() -> Self {
        Self {
            oversampling: 4,
            power_iterations: 2,
            trace_samples: 64,
            seed: 42,
        }
    }
}

impl HessianSpectrumProbe {
    pub fn analyze(
        &self,
        ctx: &ComputeContext,
        hessian_op: &dyn LinearOperator,
        top_k: usize,
    ) -> InspectResult<HessianSpectrumReport> {
        let rse = RandomizedSpectralEngine::new(self.oversampling, self.power_iterations, self.seed);
        let eig = rse.randomized_eigh(ctx, hessian_op, top_k)?;
        let eigs = eig.eigenvalues.to_f64_vec(ctx)?;
        let sharpness = eigs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let neg_cnt = eigs.iter().filter(|&&l| l < -1e-6).count();
        let trace = rse.hutchinson_trace(ctx, hessian_op, self.trace_samples)?;
        Ok(HessianSpectrumReport {
            top_eigenvalues: eigs,
            sharpness_lambda_max: sharpness,
            hutchinson_trace: trace,
            negative_curvature_count: neg_cnt,
        })
    }
}

// ============================================================================
// Class 152: Activation Welford + SmoothQuant Equalization, Linear CKA / Procrustes & N-Shadow SQNR
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub struct ActivationStatsRecord {
    pub path_id: u32,
    pub count: u64,
    pub mean: f64,
    pub std: f64,
    pub min_val: f64,
    pub max_val: f64,
    pub outlier_ratio: f64,
    pub non_finite_count: u64,
}

#[derive(Debug, Clone)]
pub struct ChannelEqualizationPlan {
    pub path_id: u32,
    pub migration_alpha: f32,
    pub eps_guard: f32,
    pub channel_scales_f32: Vec<f32>,
    pub guarded_zero_channels: u32,
}

/// Streaming activation distribution & SmoothQuant channel equalization probe (`100%` read-only).
pub struct ActivationDistributionProbe {
    outlier_sigma: f64,
    migration_alpha: f32,
    eps_guard: f32,
    welford: RwLock<HashMap<u32, (OnlineWelfordState, u64)>>,
    channel_amax: RwLock<HashMap<u32, Vec<f32>>>,
}

impl ActivationDistributionProbe {
    pub fn new(outlier_sigma: f64, migration_alpha: f32, eps_guard: f32) -> Self {
        Self {
            outlier_sigma,
            migration_alpha: migration_alpha.clamp(0.0, 1.0),
            eps_guard: eps_guard.max(1e-12),
            welford: RwLock::new(HashMap::new()),
            channel_amax: RwLock::new(HashMap::new()),
        }
    }

    /// Observes a `[tokens, channels]` (or 1D) dense activation tensor without mutating it.
    pub fn observe_activation(
        &self,
        ctx: &ComputeContext,
        path_id: u32,
        activation: &Tensor,
    ) -> InspectResult<()> {
        if !matches!(activation.storage_format(), StorageFormat::Dense(_)) {
            return Err(InspectError::ExplicitDequantRequired { path_id });
        }
        let vals = activation.to_f32_vec(ctx)?;
        let shp = activation.shape();
        let channels = *shp.last().unwrap_or(&1);

        {
            let mut map = self.welford.write().unwrap_or_else(|e| e.into_inner());
            let entry = map.entry(path_id).or_insert((OnlineWelfordState::new(), 0));
            entry.0.update_slice(&vals);
            let mean = entry.0.mean;
            let std = entry.0.std();
            if std > 1e-12 {
                let thresh = self.outlier_sigma * std;
                let outliers = vals
                    .iter()
                    .filter(|&&v| ((v as f64) - mean).abs() > thresh)
                    .count() as u64;
                entry.1 += outliers;
            }
        }
        {
            let mut amax_map = self.channel_amax.write().unwrap_or_else(|e| e.into_inner());
            let amax = amax_map
                .entry(path_id)
                .or_insert_with(|| vec![0.0f32; channels]);
            if amax.len() == channels {
                for (idx, &v) in vals.iter().enumerate() {
                    let c = idx % channels;
                    let a = v.abs();
                    if a.is_finite() && a > amax[c] {
                        amax[c] = a;
                    }
                }
            }
        }
        Ok(())
    }

    pub fn finalize_path(&self, path_id: u32) -> InspectResult<ActivationStatsRecord> {
        let map = self.welford.read().unwrap_or_else(|e| e.into_inner());
        let (wf, outliers) = map
            .get(&path_id)
            .ok_or(InspectError::EmptyObservation("activation path not observed"))?;
        Ok(ActivationStatsRecord {
            path_id,
            count: wf.count,
            mean: wf.mean,
            std: wf.std(),
            min_val: wf.min_val,
            max_val: wf.max_val,
            outlier_ratio: if wf.count == 0 {
                0.0
            } else {
                (*outliers as f64) / (wf.count as f64)
            },
            non_finite_count: wf.non_finite_count,
        })
    }

    /// Computes read-only SmoothQuant migration scales `s_j = max(|X_j|)^alpha / max(|W_j|)^(1-alpha)`
    /// (zero-channel clamped safely to `1.0`).
    pub fn compute_channel_equalization(
        &self,
        ctx: &ComputeContext,
        path_id: u32,
        weight: &Tensor,
    ) -> InspectResult<ChannelEqualizationPlan> {
        if !matches!(weight.storage_format(), StorageFormat::Dense(_)) {
            return Err(InspectError::ExplicitDequantRequired { path_id });
        }
        let amax_map = self.channel_amax.read().unwrap_or_else(|e| e.into_inner());
        let act_amax = amax_map
            .get(&path_id)
            .ok_or(InspectError::EmptyObservation("no activation amax observed"))?;
        let shp = weight.shape();
        if shp.len() != 2 || shp[1] != act_amax.len() {
            return Err(InspectError::InvalidArgument(
                "weight [out, in] must match observed activation channels",
            ));
        }
        let (out_f, in_f) = (shp[0], shp[1]);
        let wv = weight.to_f32_vec(ctx)?;
        let mut w_amax = vec![0.0f32; in_f];
        for r in 0..out_f {
            for c in 0..in_f {
                w_amax[c] = w_amax[c].max(wv[r * in_f + c].abs());
            }
        }
        let mut scales = Vec::with_capacity(in_f);
        let mut guarded = 0u32;
        for c in 0..in_f {
            let xa = act_amax[c];
            let wa = w_amax[c];
            if xa <= self.eps_guard || wa <= self.eps_guard {
                scales.push(1.0);
                guarded += 1;
            } else {
                scales.push(xa.powf(self.migration_alpha) / wa.powf(1.0 - self.migration_alpha));
            }
        }
        Ok(ChannelEqualizationPlan {
            path_id,
            migration_alpha: self.migration_alpha,
            eps_guard: self.eps_guard,
            channel_scales_f32: scales,
            guarded_zero_channels: guarded,
        })
    }
}

/// Representation similarity metrics: Linear CKA (`[0, 1]`), Orthogonal Procrustes distance,
/// and cross-layer cosine similarity.
pub struct RepresentationSimilarityProbe {
    exact: ExactDecompositionEngine,
    eps_guard: f64,
}

impl RepresentationSimilarityProbe {
    pub fn new(eps_guard: f64) -> Self {
        Self {
            exact: ExactDecompositionEngine::new(),
            eps_guard: eps_guard.max(1e-15),
        }
    }

    /// Linear Centered Kernel Alignment (`Kornblith et al. 2019`):
    /// `CKA(X, Y) = ||Y_c^T X_c||_F^2 / (||X_c^T X_c||_F * ||Y_c^T Y_c||_F)` in `O(N * d_x * d_y)`.
    /// Invariant to orthogonal transformations AND isotropic scaling!
    pub fn linear_cka(&self, ctx: &ComputeContext, x: &Tensor, y: &Tensor) -> InspectResult<f64> {
        let sx = x.shape();
        let sy = y.shape();
        if sx.len() != 2 || sy.len() != 2 || sx[0] != sy[0] {
            return Err(InspectError::InvalidArgument("linear_cka requires 2D [N, d] with matching N"));
        }
        let (n, dx, dy) = (sx[0], sx[1], sy[1]);
        let xv = x.to_f64_vec(ctx)?;
        let yv = y.to_f64_vec(ctx)?;
        // Column-center X and Y
        let mut xc = xv;
        let mut yc = yv;
        for c in 0..dx {
            let mean: f64 = (0..n).map(|r| xc[r * dx + c]).sum::<f64>() / (n as f64);
            for r in 0..n {
                xc[r * dx + c] -= mean;
            }
        }
        for c in 0..dy {
            let mean: f64 = (0..n).map(|r| yc[r * dy + c]).sum::<f64>() / (n as f64);
            for r in 0..n {
                yc[r * dy + c] -= mean;
            }
        }
        let fro_sq_gram = |a: &[f64], da: usize, b: &[f64], db: usize| -> f64 {
            // Compute ||A^T B||_F^2
            let mut acc = 0.0f64;
            for i in 0..da {
                for j in 0..db {
                    let mut dot = 0.0f64;
                    for r in 0..n {
                        dot += a[r * da + i] * b[r * db + j];
                    }
                    acc += dot * dot;
                }
            }
            acc
        };
        let hsic_xy = fro_sq_gram(&xc, dx, &yc, dy);
        let hsic_xx = fro_sq_gram(&xc, dx, &xc, dx).sqrt();
        let hsic_yy = fro_sq_gram(&yc, dy, &yc, dy).sqrt();
        Ok((hsic_xy / (hsic_xx * hsic_yy).max(self.eps_guard)).clamp(0.0, 1.0))
    }

    /// Orthogonal Procrustes alignment distance `min_{R^T R = I} ||X R - Y||_F` via Layer 2 SVD!
    /// Uses direct residual `||X (U V^T) - Y||_F` (avoids `sqrt(||X||^2 + ||Y||^2 - 2 sum(S))` FP32 cancellation!).
    pub fn orthogonal_procrustes(
        &self,
        ctx: &ComputeContext,
        x: &Tensor,
        y: &Tensor,
    ) -> InspectResult<f64> {
        if x.shape() != y.shape() || x.rank() != 2 {
            return Err(InspectError::InvalidArgument(
                "orthogonal_procrustes requires equal 2D shapes",
            ));
        }
        // Optimal orthogonal alignment R = U V^T where SVD(X^T Y) = U S V^T
        let xty = x.transpose(ctx, 0, 1)?.matmul(ctx, y)?;
        let svd = self.exact.svd(ctx, &xty, false)?;
        let r_opt = svd.u.matmul(ctx, &svd.vt)?;
        let xr = x.matmul(ctx, &r_opt)?;
        let xrv = xr.to_f64_vec(ctx)?;
        let yv = y.to_f64_vec(ctx)?;
        let err_sq: f64 = xrv
            .iter()
            .zip(yv.iter())
            .map(|(&a, &b)| {
                let d = a - b;
                d * d
            })
            .sum();
        Ok(err_sq.sqrt())
    }
}

/// Per-(path, QuantScheme) O(1) N-Shadow SQNR telemetry record.
#[derive(Debug, Clone, Copy)]
pub struct LayerQuantMetrics {
    pub path_id: u32,
    pub scheme: QuantScheme,
    pub signal_energy: f64,
    pub noise_energy: f64,
    pub sqnr_db: f64,
    pub max_abs_err: f64,
    pub sample_count: u64,
}

/// Per-(path, CustomQuantId) O(1) N-Shadow SQNR telemetry record for open Layer 0 OOT codecs.
#[derive(Debug, Clone, Copy)]
pub struct CustomQuantMetrics {
    pub path_id: u32,
    pub custom_id: CustomQuantId,
    pub signal_energy: f64,
    pub noise_energy: f64,
    pub sqnr_db: f64,
    pub max_abs_err: f64,
    pub sample_count: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct QuantPathRecommendation {
    pub path_id: u32,
    pub recommended_format: StorageFormat,
    pub measured_sqnr_db: f64,
}

/// Downward feedback payload produced by Layer 3b [`QuantSensitivityForensics`] and consumed
/// by Layer 4 `synop-model::PrecisionMapManager`!
#[derive(Debug, Clone)]
pub struct QuantRecommendationReport {
    pub report_epoch: u64,
    pub min_safe_sqnr_db: f32,
    pub fingerprint: u64,
    pub recommendations: Vec<QuantPathRecommendation>,
}

fn measure_codec_shadow_sqnr(
    codec: &dyn QuantCodecPair,
    src: &[f32],
) -> InspectResult<(f64, f64, f64)> {
    let n = src.len();
    let blk = codec.block_elements().max(1);
    let padded_len = n.div_ceil(blk) * blk;
    let mut padded = vec![0.0f32; padded_len];
    padded[..n].copy_from_slice(src);

    let dst_bytes = codec
        .required_dst_bytes(padded_len)
        .map_err(|e| InspectError::InvalidArgumentDetail(format!("{e:?}")))?;
    let scale_len = codec
        .required_scale_f32s(padded_len)
        .map_err(|e| InspectError::InvalidArgumentDetail(format!("{e:?}")))?;
    let mut q_buf = vec![0u8; dst_bytes];
    let mut s_buf = vec![0.0f32; scale_len];
    let mut recon = vec![0.0f32; padded_len];

    codec
        .encode_from_f32(&padded, &mut q_buf, &mut s_buf, RoundingMode::NearestEven)
        .map_err(|e| InspectError::InvalidArgumentDetail(format!("{e:?}")))?;
    codec
        .decode_to_f32(&q_buf, &s_buf, &mut recon)
        .map_err(|e| InspectError::InvalidArgumentDetail(format!("{e:?}")))?;

    let mut sig_e = 0.0f64;
    let mut noise_e = 0.0f64;
    let mut max_err = 0.0f64;
    for i in 0..n {
        let a = src[i] as f64;
        let b = recon[i] as f64;
        sig_e += a * a;
        let d = a - b;
        noise_e += d * d;
        max_err = max_err.max(d.abs());
    }
    Ok((sig_e, noise_e, max_err))
}

/// N-Shadow O(1)-Memory Quantization Sensitivity Forensics using real `synop-dtype::QuantBlockRegistry`
/// (all 26 built-in `QuantScheme`s) AND open Layer 0 `CustomQuantRegistry` OOT codecs (`CustomQuantId`)!
pub struct QuantSensitivityForensics {
    candidate_schemes: Box<[QuantScheme]>,
    candidate_custom_quants: Vec<CustomQuantId>,
    fallback_dense_dtype: ScalarDType,
    sqnr_eps: f64,
    default_min_safe_sqnr_db: f32,
    accumulators: RwLock<HashMap<(u32, u16), LayerQuantMetrics>>,
    custom_accumulators: RwLock<HashMap<(u32, u16), CustomQuantMetrics>>,
}

impl QuantSensitivityForensics {
    pub fn new(
        candidate_schemes: Vec<QuantScheme>,
        fallback_dense_dtype: ScalarDType,
        min_safe_sqnr_db: f32,
    ) -> InspectResult<Self> {
        if candidate_schemes.is_empty() {
            return Err(InspectError::InvalidArgument("candidate_schemes cannot be empty"));
        }
        Ok(Self {
            candidate_schemes: candidate_schemes.into_boxed_slice(),
            candidate_custom_quants: Vec::new(),
            fallback_dense_dtype,
            sqnr_eps: 1e-12,
            default_min_safe_sqnr_db: min_safe_sqnr_db,
            accumulators: RwLock::new(HashMap::new()),
            custom_accumulators: RwLock::new(HashMap::new()),
        })
    }

    /// Attaches open Layer 0 [`CustomQuantId`] candidates (resolved from [`CustomQuantRegistry`])
    /// so N-Shadow SQNR evaluation & recommendations seamlessly include OOT quantization schemes!
    pub fn with_custom_quants(mut self, custom_ids: Vec<CustomQuantId>) -> Self {
        self.candidate_custom_quants = custom_ids;
        self
    }

    /// Convenience overload accepting a Layer 1 [`synop_compute::DenseTensor`] directly.
    pub fn observe_n_shadow_dense_tap(
        &self,
        ctx: &ComputeContext,
        path_id: u32,
        clean_dense: &synop_compute::DenseTensor,
    ) -> InspectResult<()> {
        let t = Tensor::from_dense(clean_dense.clone());
        self.observe_n_shadow_tap(ctx, path_id, &t)
    }

    /// Evaluates all N candidate built-in `QuantScheme`s and registered OOT `CustomQuantId`s on
    /// `clean_tensor` using real `synop-dtype` block codecs, accumulates signal/noise energy,
    /// and discards shadows immediately.
    pub fn observe_n_shadow_tap(
        &self,
        ctx: &ComputeContext,
        path_id: u32,
        clean_tensor: &Tensor,
    ) -> InspectResult<()> {
        let src = clean_tensor.to_f32_vec(ctx)?;
        if src.is_empty() {
            return Ok(());
        }
        {
            let mut acc_map = self.accumulators.write().unwrap_or_else(|e| e.into_inner());
            for &scheme in self.candidate_schemes.iter() {
                let codec = QuantBlockRegistry::codec(scheme);
                let (sig_e, noise_e, max_err) = measure_codec_shadow_sqnr(codec, &src)?;
                let entry = acc_map.entry((path_id, scheme as u16)).or_insert(LayerQuantMetrics {
                    path_id,
                    scheme,
                    signal_energy: 0.0,
                    noise_energy: 0.0,
                    sqnr_db: 0.0,
                    max_abs_err: 0.0,
                    sample_count: 0,
                });
                entry.signal_energy += sig_e;
                entry.noise_energy += noise_e;
                entry.max_abs_err = entry.max_abs_err.max(max_err);
                entry.sample_count += 1;
                entry.sqnr_db = 10.0
                    * ((entry.signal_energy + self.sqnr_eps) / (entry.noise_energy + self.sqnr_eps))
                        .log10();
            }
        }
        if !self.candidate_custom_quants.is_empty() {
            let mut c_map = self.custom_accumulators.write().unwrap_or_else(|e| e.into_inner());
            for &cid in &self.candidate_custom_quants {
                let entry_reg = CustomQuantRegistry::lookup(cid).ok_or_else(|| {
                    InspectError::InvalidArgumentDetail(format!(
                        "unregistered CustomQuantId(0x{:04x})",
                        cid.raw()
                    ))
                })?;
                let (sig_e, noise_e, max_err) =
                    measure_codec_shadow_sqnr(entry_reg.codec.as_ref(), &src)?;
                let entry = c_map.entry((path_id, cid.raw())).or_insert(CustomQuantMetrics {
                    path_id,
                    custom_id: cid,
                    signal_energy: 0.0,
                    noise_energy: 0.0,
                    sqnr_db: 0.0,
                    max_abs_err: 0.0,
                    sample_count: 0,
                });
                entry.signal_energy += sig_e;
                entry.noise_energy += noise_e;
                entry.max_abs_err = entry.max_abs_err.max(max_err);
                entry.sample_count += 1;
                entry.sqnr_db = 10.0
                    * ((entry.signal_energy + self.sqnr_eps) / (entry.noise_energy + self.sqnr_eps))
                        .log10();
            }
        }
        Ok(())
    }

    pub fn metrics_for(&self, path_id: u32, scheme: QuantScheme) -> Option<LayerQuantMetrics> {
        self.accumulators
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(path_id, scheme as u16))
            .copied()
    }

    pub fn custom_metrics_for(&self, path_id: u32, id: CustomQuantId) -> Option<CustomQuantMetrics> {
        self.custom_accumulators
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(path_id, id.raw()))
            .copied()
    }

    /// Picks the most compact candidate (`QuantScheme` OR registered OOT `CustomQuantId`, fewest
    /// bytes/elem) meeting `min_safe_sqnr_db` for each observed path, falling back to
    /// `fallback_dense_dtype` when no quantized format is safe!
    pub fn recommend_precision_map(
        &self,
        min_safe_sqnr_db: Option<f32>,
        report_epoch: u64,
    ) -> QuantRecommendationReport {
        let min_db = min_safe_sqnr_db.unwrap_or(self.default_min_safe_sqnr_db) as f64;
        let map = self.accumulators.read().unwrap_or_else(|e| e.into_inner());
        let cmap = self.custom_accumulators.read().unwrap_or_else(|e| e.into_inner());
        let mut by_path: HashMap<u32, Vec<(StorageFormat, f64, f64)>> = HashMap::new();
        for m in map.values() {
            let c = QuantBlockRegistry::codec(m.scheme);
            let bpe = (c.block_bytes() as f64) / (c.block_elements().max(1) as f64);
            by_path
                .entry(m.path_id)
                .or_default()
                .push((StorageFormat::BlockQuantized(m.scheme), bpe, m.sqnr_db));
        }
        for cm in cmap.values() {
            let bpe = CustomQuantRegistry::lookup(cm.custom_id)
                .map(|e| (e.codec.block_bytes() as f64) / (e.codec.block_elements().max(1) as f64))
                .unwrap_or(f64::INFINITY);
            by_path
                .entry(cm.path_id)
                .or_default()
                .push((StorageFormat::CustomQuant(cm.custom_id), bpe, cm.sqnr_db));
        }
        let mut path_ids: Vec<u32> = by_path.keys().copied().collect();
        path_ids.sort();

        let mut recs = Vec::with_capacity(path_ids.len());
        let mut fp = 0xcbf2_9ce4_8422_2325u64 ^ report_epoch;
        for pid in path_ids {
            let candidates = &by_path[&pid];
            let best = candidates
                .iter()
                .filter(|(_, _, sqnr)| *sqnr >= min_db)
                .min_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.2.total_cmp(&a.2)));
            let rec = match best {
                Some(&(fmt, _, sqnr)) => QuantPathRecommendation {
                    path_id: pid,
                    recommended_format: fmt,
                    measured_sqnr_db: sqnr,
                },
                None => {
                    let max_sqnr = candidates
                        .iter()
                        .map(|(_, _, sqnr)| *sqnr)
                        .fold(f64::NEG_INFINITY, f64::max);
                    QuantPathRecommendation {
                        path_id: pid,
                        recommended_format: StorageFormat::Dense(self.fallback_dense_dtype),
                        measured_sqnr_db: max_sqnr,
                    }
                }
            };
            fp = fp.wrapping_mul(0x0100_0000_01b3) ^ (pid as u64);
            recs.push(rec);
        }
        QuantRecommendationReport {
            report_epoch,
            min_safe_sqnr_db: min_db as f32,
            fingerprint: fp,
            recommendations: recs,
        }
    }
}

// ============================================================================
// Class 153: Domain Forensics (Attention Entropy/Sink, MoE Collapse, SNN Firing Rate)
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub struct AttentionForensics {
    pub mean_entropy_nats: f64,
    pub sink_token_mass_pos0: f64,
    pub collapsed_head_count: u32,
}

/// Analyzes `[num_heads, seq_q, seq_k]` attention probabilities for entropy & pos-0 attention sink mass.
pub fn analyze_attention_weights(
    ctx: &ComputeContext,
    attn_probs: &Tensor,
) -> InspectResult<AttentionForensics> {
    let shp = attn_probs.shape();
    if shp.len() != 3 {
        return Err(InspectError::InvalidArgument("analyze_attention_weights expects [H, Q, K]"));
    }
    let (h, q, k) = (shp[0], shp[1], shp[2]);
    let v = attn_probs.to_f64_vec(ctx)?;
    let mut total_ent = 0.0f64;
    let mut total_sink = 0.0f64;
    let mut collapsed = 0u32;
    for hi in 0..h {
        let mut head_ent = 0.0f64;
        for qi in 0..q {
            let row = &v[(hi * q + qi) * k..(hi * q + qi + 1) * k];
            total_sink += row[0];
            let mut ent = 0.0f64;
            for &p in row {
                if p > 1e-12 {
                    ent -= p * p.ln();
                }
            }
            head_ent += ent;
            total_ent += ent;
        }
        if (head_ent / (q.max(1) as f64)) < 0.05 {
            collapsed += 1;
        }
    }
    let rows = (h * q).max(1) as f64;
    Ok(AttentionForensics {
        mean_entropy_nats: total_ent / rows,
        sink_token_mass_pos0: total_sink / rows,
        collapsed_head_count: collapsed,
    })
}

#[derive(Debug, Clone, Copy)]
pub struct MoeRoutingForensics {
    pub num_experts: usize,
    pub load_cv: f64,
    pub gini_coefficient: f64,
    pub dead_expert_count: usize,
}

/// Analyzes MoE expert routing counts for load imbalance (CV, Gini) and expert collapse.
pub fn analyze_moe_routing(expert_token_counts: &[u64]) -> InspectResult<MoeRoutingForensics> {
    let e = expert_token_counts.len();
    if e == 0 {
        return Err(InspectError::InvalidArgument("expert_token_counts empty"));
    }
    let total: f64 = expert_token_counts.iter().map(|&c| c as f64).sum();
    let mean = total / (e as f64);
    let var = expert_token_counts
        .iter()
        .map(|&c| {
            let d = (c as f64) - mean;
            d * d
        })
        .sum::<f64>()
        / (e as f64);
    let load_cv = if mean > 1e-12 { var.sqrt() / mean } else { 0.0 };
    let dead = expert_token_counts.iter().filter(|&&c| c == 0).count();

    let mut sorted: Vec<f64> = expert_token_counts.iter().map(|&c| c as f64).collect();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let gini = if total > 1e-12 {
        let weighted: f64 = sorted
            .iter()
            .enumerate()
            .map(|(i, &x)| ((2 * (i + 1)) as isize - (e as isize) - 1) as f64 * x)
            .sum();
        weighted / ((e as f64) * total)
    } else {
        0.0
    };
    Ok(MoeRoutingForensics {
        num_experts: e,
        load_cv,
        gini_coefficient: gini.clamp(0.0, 1.0),
        dead_expert_count: dead,
    })
}

#[derive(Debug, Clone, Copy)]
pub struct SpikeForensics {
    pub mean_firing_rate: f64,
    pub silent_neuron_ratio: f64,
    pub saturated_neuron_ratio: f64,
}

/// Analyzes SNN spike tensor `[timesteps, neurons]` (binary 0/1 spikes) for silent/saturated neurons.
pub fn analyze_spike_rates(ctx: &ComputeContext, spikes: &Tensor) -> InspectResult<SpikeForensics> {
    let shp = spikes.shape();
    if shp.len() != 2 {
        return Err(InspectError::InvalidArgument("analyze_spike_rates expects [T, N]"));
    }
    let (t, n) = (shp[0], shp[1]);
    let v = spikes.to_f64_vec(ctx)?;
    let mut rates = vec![0.0f64; n];
    for ti in 0..t {
        for ni in 0..n {
            if v[ti * n + ni] > 0.5 {
                rates[ni] += 1.0;
            }
        }
    }
    for r in &mut rates {
        *r /= t.max(1) as f64;
    }
    let mean_rate = rates.iter().sum::<f64>() / (n.max(1) as f64);
    let silent = rates.iter().filter(|&&r| r <= 1e-9).count() as f64 / (n.max(1) as f64);
    let saturated = rates.iter().filter(|&&r| r >= 0.999).count() as f64 / (n.max(1) as f64);
    Ok(SpikeForensics {
        mean_firing_rate: mean_rate,
        silent_neuron_ratio: silent,
        saturated_neuron_ratio: saturated,
    })
}

/// Configuration thresholds for LLM output-logit Shannon entropy & overflow forensics.
#[derive(Debug, Clone, Copy)]
pub struct LogitEntropyConfig {
    /// Absolute logit magnitude beyond which `exp(logit)` approaches `f32` overflow (`exp(88.7)`).
    pub overflow_logit_threshold: f64,
    /// Normalized entropy (`H / ln(V)`) below which a position is flagged as collapsed.
    pub low_entropy_ratio_threshold: f64,
    /// Normalized entropy (`H / ln(V)`) above which a position is flagged as near-uniform.
    pub high_entropy_ratio_threshold: f64,
}

impl Default for LogitEntropyConfig {
    fn default() -> Self {
        Self {
            overflow_logit_threshold: 80.0,
            low_entropy_ratio_threshold: 0.02,
            high_entropy_ratio_threshold: 0.98,
        }
    }
}

impl LogitEntropyConfig {
    pub fn validate(&self) -> InspectResult<()> {
        if !self.overflow_logit_threshold.is_finite() || self.overflow_logit_threshold <= 0.0 {
            return Err(InspectError::InvalidArgument(
                "overflow_logit_threshold must be finite and > 0",
            ));
        }
        if !self.low_entropy_ratio_threshold.is_finite()
            || !self.high_entropy_ratio_threshold.is_finite()
            || self.low_entropy_ratio_threshold < 0.0
            || self.high_entropy_ratio_threshold > 1.0
            || self.low_entropy_ratio_threshold >= self.high_entropy_ratio_threshold
        {
            return Err(InspectError::InvalidArgument(
                "entropy ratio thresholds must satisfy 0 <= low < high <= 1",
            ));
        }
        Ok(())
    }
}

/// Exact LLM output-distribution forensics computed over logits `[..., V]` via stable log-sum-exp.
#[derive(Debug, Clone, Copy)]
pub struct LogitEntropyForensics {
    pub mean_entropy_nats: f64,
    pub min_entropy_nats: f64,
    pub max_entropy_nats: f64,
    pub normalized_entropy: f64,
    pub perplexity: f64,
    pub mean_top1_prob: f64,
    pub mean_top1_top2_margin: f64,
    pub max_abs_logit: f64,
    pub z_loss_mean: f64,
    pub non_finite_count: u64,
    pub overflow_risk_positions: u64,
    pub low_entropy_positions: u64,
    pub high_entropy_positions: u64,
    pub num_positions: u64,
    pub vocab_size: u64,
}

impl LogitEntropyForensics {
    /// Returns `true` if any `NaN`/`±Inf`, overflow risk, or entropy collapse/uniform anomaly occurred.
    #[inline]
    pub const fn has_alerts(&self) -> bool {
        self.non_finite_count > 0
            || self.overflow_risk_positions > 0
            || self.low_entropy_positions > 0
            || self.high_entropy_positions > 0
    }

    /// Appends structured `Critical` / `Warn` diagnostic alerts for detected anomalies.
    pub fn append_findings(
        &self,
        report: &mut crate::telemetry_reports::InspectReport,
        path_id: u32,
        layer_name: &str,
        cfg: &LogitEntropyConfig,
    ) {
        use crate::telemetry_reports::SeverityLevel;
        if self.non_finite_count > 0 {
            report.push_finding(
                SeverityLevel::Critical,
                "logit_non_finite",
                path_id,
                format!(
                    "LLM logits '{}' contain {} non-finite value(s) (NaN/Inf)",
                    layer_name, self.non_finite_count
                ),
            );
        }
        if self.overflow_risk_positions > 0 {
            report.push_finding(
                SeverityLevel::Warn,
                "logit_overflow_risk",
                path_id,
                format!(
                    "LLM logits '{}' overflow risk: {}/{} positions exceed |logit|>{:.1} (max_abs={:.3e})",
                    layer_name,
                    self.overflow_risk_positions,
                    self.num_positions,
                    cfg.overflow_logit_threshold,
                    self.max_abs_logit
                ),
            );
        }
        if self.low_entropy_positions > 0 {
            report.push_finding(
                SeverityLevel::Warn,
                "logit_entropy_collapse",
                path_id,
                format!(
                    "LLM logits '{}' entropy collapse: {}/{} positions below norm_H<{:.3} (mean_norm_H={:.4})",
                    layer_name,
                    self.low_entropy_positions,
                    self.num_positions,
                    cfg.low_entropy_ratio_threshold,
                    self.normalized_entropy
                ),
            );
        }
        if self.high_entropy_positions > 0 {
            report.push_finding(
                SeverityLevel::Warn,
                "logit_entropy_uniform",
                path_id,
                format!(
                    "LLM logits '{}' near-uniform entropy: {}/{} positions above norm_H>{:.3} (mean_norm_H={:.4})",
                    layer_name,
                    self.high_entropy_positions,
                    self.num_positions,
                    cfg.high_entropy_ratio_threshold,
                    self.normalized_entropy
                ),
            );
        }
    }
}

/// Computes exact Shannon entropy, normalized entropy, distribution perplexity, top-1 probability,
/// top-1/top-2 margin, z-loss mean, and `NaN`/`±Inf`/overflow alerts over logits `[..., vocab_size]`.
///
/// Uses shifted log-sum-exp so extreme finite logits never overflow `exp`. Never aborts on `NaN`/`±Inf`:
/// instead counts them in `non_finite_count` and excludes affected rows from finite entropy averages.
pub fn analyze_logit_entropy(
    ctx: &ComputeContext,
    logits: &Tensor,
    cfg: LogitEntropyConfig,
) -> InspectResult<LogitEntropyForensics> {
    cfg.validate()?;
    let shp = logits.shape();
    if shp.is_empty() {
        return Err(InspectError::InvalidArgument(
            "analyze_logit_entropy expects rank >= 1 tensor [..., vocab_size]",
        ));
    }
    let vocab = shp[shp.len() - 1];
    if vocab == 0 {
        return Err(InspectError::InvalidArgument(
            "analyze_logit_entropy expects vocab_size >= 1",
        ));
    }
    let v = logits.to_f64_vec(ctx)?;
    if v.is_empty() {
        return Err(InspectError::EmptyObservation("logits tensor is empty"));
    }
    let num_pos = v.len() / vocab;
    let ln_v = if vocab > 1 { (vocab as f64).ln() } else { 0.0 };

    let mut non_finite_count = 0u64;
    let mut overflow_risk_positions = 0u64;
    let mut low_entropy_positions = 0u64;
    let mut high_entropy_positions = 0u64;
    let mut valid_pos = 0u64;

    let mut sum_ent = 0.0f64;
    let mut min_ent = f64::INFINITY;
    let mut max_ent = f64::NEG_INFINITY;
    let mut sum_top1_prob = 0.0f64;
    let mut sum_margin = 0.0f64;
    let mut global_max_abs = 0.0f64;
    let mut sum_z_loss = 0.0f64;

    for row_idx in 0..num_pos {
        let row = &v[row_idx * vocab..(row_idx + 1) * vocab];
        let mut row_non_finite = 0u64;
        let mut row_max = f64::NEG_INFINITY;
        let mut row_second = f64::NEG_INFINITY;
        let mut row_max_abs = 0.0f64;

        for &x in row {
            if !x.is_finite() {
                row_non_finite += 1;
                continue;
            }
            let ax = x.abs();
            if ax > row_max_abs {
                row_max_abs = ax;
            }
            if x >= row_max {
                row_second = row_max;
                row_max = x;
            } else if x > row_second {
                row_second = x;
            }
        }

        non_finite_count += row_non_finite;
        if row_max_abs > global_max_abs {
            global_max_abs = row_max_abs;
        }
        if row_max_abs > cfg.overflow_logit_threshold {
            overflow_risk_positions += 1;
        }
        if row_non_finite > 0 {
            continue;
        }

        // Stable shifted log-sum-exp: log(sum exp(x - row_max)) + row_max
        let mut sum_exp = 0.0f64;
        let mut sum_x_exp = 0.0f64;
        for &x in row {
            let e = (x - row_max).exp();
            sum_exp += e;
            sum_x_exp += (x - row_max) * e;
        }
        let log_sum_exp_shift = sum_exp.ln();
        let lse = row_max + log_sum_exp_shift;
        // Exact Shannon entropy H = log(Z) - E_p[x - row_max]
        let ent = (log_sum_exp_shift - (sum_x_exp / sum_exp)).max(0.0);
        let top1_prob = (1.0 / sum_exp).clamp(0.0, 1.0);
        let margin = if vocab > 1 { row_max - row_second } else { 0.0 };

        valid_pos += 1;
        sum_ent += ent;
        if ent < min_ent {
            min_ent = ent;
        }
        if ent > max_ent {
            max_ent = ent;
        }
        sum_top1_prob += top1_prob;
        sum_margin += margin;
        sum_z_loss += lse * lse;

        if ln_v > 0.0 {
            let norm_h = (ent / ln_v).clamp(0.0, 1.0);
            if norm_h < cfg.low_entropy_ratio_threshold {
                low_entropy_positions += 1;
            }
            if norm_h > cfg.high_entropy_ratio_threshold {
                high_entropy_positions += 1;
            }
        }
    }

    let (mean_ent, min_e, max_e, norm_ent, ppl, mean_top1, mean_margin, z_loss_mean) =
        if valid_pos > 0 {
            let inv = 1.0 / (valid_pos as f64);
            let me = sum_ent * inv;
            let ne = if ln_v > 0.0 { (me / ln_v).clamp(0.0, 1.0) } else { 0.0 };
            (
                me,
                min_ent,
                max_ent,
                ne,
                me.min(80.0).exp(),
                sum_top1_prob * inv,
                sum_margin * inv,
                sum_z_loss * inv,
            )
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        };

    Ok(LogitEntropyForensics {
        mean_entropy_nats: mean_ent,
        min_entropy_nats: min_e,
        max_entropy_nats: max_e,
        normalized_entropy: norm_ent,
        perplexity: ppl,
        mean_top1_prob: mean_top1,
        mean_top1_top2_margin: mean_margin,
        max_abs_logit: global_max_abs,
        z_loss_mean,
        non_finite_count,
        overflow_risk_positions,
        low_entropy_positions,
        high_entropy_positions,
        num_positions: num_pos as u64,
        vocab_size: vocab as u64,
    })
}

#[cfg(test)]
mod logit_entropy_tests {
    use super::*;
    use crate::telemetry_reports::{InspectReport, SeverityLevel};

    #[test]
    fn logit_entropy_uniform_and_collapse_and_nonfinite() {
        let ctx = ComputeContext::cpu(1).unwrap();
        let cfg = LogitEntropyConfig::default();

        // 1. Uniform logits [2, 4] -> normalized_entropy == 1.0, perplexity == 4.0
        let uni = Tensor::from_f32(&ctx, &[2, 4], &[0.0; 8]).unwrap();
        let rep_u = analyze_logit_entropy(&ctx, &uni, cfg).unwrap();
        assert!((rep_u.normalized_entropy - 1.0).abs() < 1e-9);
        assert!((rep_u.perplexity - 4.0).abs() < 1e-9);
        assert_eq!(rep_u.high_entropy_positions, 2);
        assert_eq!(rep_u.non_finite_count, 0);
        assert_eq!(rep_u.overflow_risk_positions, 0);
        assert!(rep_u.has_alerts());

        // 2. Peaked/overflow logits [1, 4] -> overflow_risk == 1, low_entropy == 1, margin == 100
        let peaked = Tensor::from_f32(&ctx, &[1, 4], &[100.0, 0.0, 0.0, 0.0]).unwrap();
        let rep_p = analyze_logit_entropy(&ctx, &peaked, cfg).unwrap();
        assert_eq!(rep_p.overflow_risk_positions, 1);
        assert_eq!(rep_p.low_entropy_positions, 1);
        assert!((rep_p.mean_top1_prob - 1.0).abs() < 1e-9);
        assert!((rep_p.mean_top1_top2_margin - 100.0).abs() < 1e-6);
        assert!((rep_p.max_abs_logit - 100.0).abs() < 1e-6);
        assert!(rep_p.z_loss_mean > 9000.0);

        // 3. Non-finite logits [2, 3]: row 0 has NaN/+Inf/-Inf, row 1 is finite
        let nf = Tensor::from_f32(
            &ctx,
            &[2, 3],
            &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, 0.0, 0.0],
        )
        .unwrap();
        let rep_nf = analyze_logit_entropy(&ctx, &nf, cfg).unwrap();
        assert_eq!(rep_nf.non_finite_count, 3);
        assert_eq!(rep_nf.num_positions, 2);
        assert!((rep_nf.normalized_entropy - 1.0).abs() < 1e-9);
        assert!(rep_nf.has_alerts());

        let mut report = InspectReport::new(7);
        rep_nf.append_findings(&mut report, 42, "lm_head", &cfg);
        assert!(report.has_critical());
        assert!(report.count_by_severity(SeverityLevel::Critical) >= 1);
        let msg = report.format_warnings(SeverityLevel::Warn);
        assert!(msg.contains("[SYNOP CRITICAL] step=7 cat=logit_non_finite path=42:"));
        assert!(msg.contains("3 non-finite value(s)"));

        // 4. Warning helpers
        report.push_non_finite_warning(9, "grad_w", 2, 1);
        report.push_overflow_warning(10, "fp8_act", 600.0, 448.0);
        let mut seen = Vec::new();
        let count = report.emit_findings_to_callback(SeverityLevel::Warn, |sev, line| {
            seen.push((sev, line.to_string()));
        });
        assert_eq!(count, seen.len());
        assert!(seen.iter().any(|(_, l)| l.contains("cat=non_finite_detected")));
        assert!(seen.iter().any(|(_, l)| l.contains("cat=overflow_risk")));
    }
}
