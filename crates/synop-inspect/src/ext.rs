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
