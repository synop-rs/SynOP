use core::num::NonZeroU64;
use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use synop_compute::ComputeContext;
use synop_dtype::StorageFormat;
use synop_tensor::{
    ExactDecompositionEngine, LinearOperator, RandomizedSpectralEngine, Tensor,
};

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
