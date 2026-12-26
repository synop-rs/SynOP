//! Classes `149`–`150` — Parameter Matrix Spectral/ESD/MP/Heavy-Tail Geometry, Distribution,
//! Delta-W Principal Angles, Pre/Post-Sync `GradTap`, Pairwise Gradient Conflict Barrier,
//! Streaming Grad SNR & INV-5 Read-Only Non-Finite Scanner.

use std::collections::HashMap;
use std::sync::RwLock;

use synop_compute::ComputeContext;
use synop_dtype::{ScalarDType, StorageFormat};
use synop_tensor::{
    DenseLinearOperator, ExactDecompositionEngine, RandomizedSpectralEngine, Tensor,
};

/// Enforces the explicit-dequant policy and actually dequantizes non-Dense tensors
/// (`BlockQuantized` / `CustomQuant` / `PackedSubByte` / `BitPacked1`) via Layer 1
/// `DenseTensor::dequantize` when `allow_explicit_dequant` is enabled!
fn resolve_dense_for_inspect(
    ctx: &ComputeContext,
    path_id: u32,
    tensor: &Tensor,
    allow_explicit_dequant: bool,
) -> InspectResult<Tensor> {
    if matches!(tensor.storage_format(), StorageFormat::Dense(_)) {
        return Ok(tensor.clone());
    }
    if !allow_explicit_dequant {
        return Err(InspectError::ExplicitDequantRequired { path_id });
    }
    let deq = tensor
        .as_dense()
        .dequantize(ctx, ScalarDType::F32)
        .map_err(|e| InspectError::InvalidArgumentDetail(format!("explicit dequant failed: {e:?}")))?;
    Ok(Tensor::from_dense(deq))
}

use crate::session::{GradSyncStage, InspectError, InspectResult, OnlineWelfordState};

// ============================================================================
// Class 149: 64B ParamGeometryConfig & Parameter Analyzers
// ============================================================================

/// Class `149` `ParamGeometryConfig`: `#[repr(C)]`, **EXACT 64B (1x CL)**, `align(8)`, 0-pad.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParamGeometryConfig {
    pub near_zero_eps: f64,
    pub dead_channel_eps: f64,
    pub rand_svd_seed: u64,
    pub rand_svd_rank: u32,
    pub rand_svd_oversampling: u32,
    pub rand_svd_power_iters: u32,
    pub exact_svd_max_dim: u32,
    pub principal_angle_rank_k: u32,
    pub mp_tail_min_eigs: u16,
    pub flags: u8,
    pub _pad: [u8; 17],
}

const _: () = {
    assert!(core::mem::size_of::<ParamGeometryConfig>() == 64);
    assert!(core::mem::align_of::<ParamGeometryConfig>() == 8);
};

impl ParamGeometryConfig {
    pub const FLAG_COMPUTE_ORTHOGONALITY: u8 = 1 << 0;
    pub const FLAG_HEAVY_TAIL_ESD: u8 = 1 << 1;
    pub const FLAG_COMPUTE_MP_DEVIATION: u8 = 1 << 2;
    pub const FLAG_ALLOW_EXPLICIT_DEQUANT: u8 = 1 << 4;

    pub const fn new(seed: u64) -> Self {
        Self {
            near_zero_eps: 1e-6,
            dead_channel_eps: 1e-12,
            rand_svd_seed: seed,
            rand_svd_rank: 32,
            rand_svd_oversampling: 8,
            rand_svd_power_iters: 2,
            exact_svd_max_dim: 128,
            principal_angle_rank_k: 8,
            mp_tail_min_eigs: 4,
            flags: Self::FLAG_COMPUTE_ORTHOGONALITY
                | Self::FLAG_HEAVY_TAIL_ESD
                | Self::FLAG_COMPUTE_MP_DEVIATION,
            _pad: [0u8; 17],
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ParamSpectralMetrics {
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

/// Spectral / Empirical Spectral Density (ESD) / Marchenko-Pastur / Hill power-law analyzer.
pub struct ParamMatrixSpectralAnalyzer {
    config: ParamGeometryConfig,
    exact: ExactDecompositionEngine,
    collected: RwLock<Vec<ParamSpectralMetrics>>,
}

impl ParamMatrixSpectralAnalyzer {
    pub fn new(config: ParamGeometryConfig) -> Self {
        Self {
            config,
            exact: ExactDecompositionEngine::new(),
            collected: RwLock::new(Vec::new()),
        }
    }

    pub fn analyze_param(
        &self,
        ctx: &ComputeContext,
        path_id: u32,
        weight: &Tensor,
    ) -> InspectResult<ParamSpectralMetrics> {
        let allow_deq = (self.config.flags & ParamGeometryConfig::FLAG_ALLOW_EXPLICIT_DEQUANT) != 0;
        let dense_w = resolve_dense_for_inspect(ctx, path_id, weight, allow_deq)?;
        let shp = dense_w.shape();
        if shp.len() != 2 {
            return Err(InspectError::InvalidArgument(
                "ParamMatrixSpectralAnalyzer requires 2D weight matrix",
            ));
        }
        let (m, n) = (shp[0], shp[1]);
        let max_dim = m.max(n) as u32;
        let svd = if max_dim <= self.config.exact_svd_max_dim {
            self.exact.svd(ctx, &dense_w, false)?
        } else {
            let op = DenseLinearOperator::new(dense_w, false, false)?;
            let rse = RandomizedSpectralEngine::new(
                self.config.rand_svd_oversampling as usize,
                self.config.rand_svd_power_iters as usize,
                self.config.rand_svd_seed,
            );
            rse.randomized_svd(ctx, &op, (self.config.rand_svd_rank as usize).min(m.min(n)))?
        };

        let sv: Vec<f64> = svd.s.to_f64_vec(ctx)?;
        let sigma_max = sv.first().copied().unwrap_or(0.0);
        let sigma_min = sv.last().copied().unwrap_or(0.0);
        let cond = if sigma_min <= 1e-15 {
            f64::INFINITY
        } else {
            sigma_max / sigma_min
        };
        let fro_sq: f64 = sv.iter().map(|&s| s * s).sum();
        let fro = fro_sq.sqrt();
        let stable_rank = if sigma_max > 1e-15 {
            fro_sq / (sigma_max * sigma_max)
        } else {
            0.0
        };
        // Effective rank = exp(Shannon entropy of normalized singular values) via L3 `synop-math`.
        let s_sum: f64 = sv.iter().sum::<f64>().max(1e-30);
        let probs: Vec<f64> = sv.iter().map(|&s| (s / s_sum).max(0.0)).collect();
        let entropy = synop_math::shannon_entropy(&probs).unwrap_or(0.0);
        let effective_rank = entropy.exp();

        // Orthogonality error ||W^T W - I||_F (for m >= n) or ||W W^T - I||_F (for m < n)
        let orth_err = if (self.config.flags & ParamGeometryConfig::FLAG_COMPUTE_ORTHOGONALITY) != 0
        {
            // Singular values of (W^T W - I) are |sigma_i^2 - 1|! Exact O(k) from SVD with 0 extra matmul!
            let k_full = m.min(n);
            let mut err_sq = 0.0f64;
            for i in 0..k_full {
                let s = sv.get(i).copied().unwrap_or(0.0);
                let d = s * s - 1.0;
                err_sq += d * d;
            }
            err_sq.sqrt()
        } else {
            0.0
        };

        // Marchenko-Pastur upper edge & Hill power-law tail exponent alpha on ESD eigenvalues lambda_i = s_i^2 / m
        let (alpha, mp_plus, mp_outliers) =
            Self::fit_heavy_tail_and_mp(&sv, m as u32, n as u32, self.config.mp_tail_min_eigs);

        let metrics = ParamSpectralMetrics {
            path_id,
            rows: m as u32,
            cols: n as u32,
            sigma_max,
            sigma_min,
            condition_number: cond,
            frobenius_norm: fro,
            stable_rank,
            effective_rank,
            orthogonality_error: orth_err,
            heavy_tail_alpha: alpha,
            mp_lambda_plus: mp_plus,
            mp_outlier_count: mp_outliers,
        };
        self.collected.write().unwrap_or_else(|e| e.into_inner()).push(metrics);
        Ok(metrics)
    }

    pub fn fit_heavy_tail_and_mp(
        singular_values_desc: &[f64],
        rows: u32,
        cols: u32,
        min_tail_eigs: u16,
    ) -> (f64, f64, u32) {
        let eigs: Vec<f64> = singular_values_desc
            .iter()
            .map(|&s| (s * s) / (rows.max(1) as f64))
            .filter(|&l| l > 1e-15)
            .collect();
        if eigs.len() < (min_tail_eigs as usize).max(2) {
            return (0.0, 0.0, 0);
        }
        let q = (rows.min(cols) as f64) / (rows.max(cols).max(1) as f64);
        let median_eig = eigs[eigs.len() / 2];
        let mp_plus = median_eig * (1.0 + q.sqrt()).powi(2);
        let outliers = eigs.iter().filter(|&&l| l > mp_plus).count() as u32;

        // Hill estimator on top half of ESD eigenvalues
        let tail_k = (eigs.len() / 2).max(min_tail_eigs as usize).min(eigs.len());
        let l_min = eigs[tail_k - 1].max(1e-15);
        let log_sum: f64 = eigs[..tail_k]
            .iter()
            .map(|&l| (l / l_min).max(1.0).ln())
            .sum();
        let alpha = if log_sum > 1e-12 {
            1.0 + (tail_k as f64) / log_sum
        } else {
            f64::INFINITY
        };
        (alpha, mp_plus, outliers)
    }

    pub fn drain_metrics(&self) -> Vec<ParamSpectralMetrics> {
        core::mem::take(&mut *self.collected.write().unwrap_or_else(|e| e.into_inner()))
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ParamDistributionMetrics {
    pub path_id: u32,
    pub numel: u64,
    pub mean: f64,
    pub std: f64,
    pub skewness: f64,
    pub excess_kurtosis: f64,
    pub l1_norm: f64,
    pub l2_norm: f64,
    pub linf_norm: f64,
    pub near_zero_ratio: f64,
    pub dead_channels: u32,
    pub non_finite_count: u64,
}

/// 100% read-only single-pass distribution & dead-channel analyzer.
pub struct ParamDistributionAnalyzer {
    config: ParamGeometryConfig,
}

impl ParamDistributionAnalyzer {
    pub fn new(config: ParamGeometryConfig) -> Self {
        Self { config }
    }

    pub fn analyze_param(
        &self,
        ctx: &ComputeContext,
        path_id: u32,
        weight: &Tensor,
    ) -> InspectResult<ParamDistributionMetrics> {
        let allow_deq = (self.config.flags & ParamGeometryConfig::FLAG_ALLOW_EXPLICIT_DEQUANT) != 0;
        let dense_w = resolve_dense_for_inspect(ctx, path_id, weight, allow_deq)?;
        let vals = dense_w.to_f32_vec(ctx)?;
        let mut wf = OnlineWelfordState::new();
        wf.update_slice(&vals);
        let near_zero = vals
            .iter()
            .filter(|&&v| (v as f64).abs() <= self.config.near_zero_eps)
            .count();
        let shp = dense_w.shape();
        let mut dead_channels = 0u32;
        if shp.len() >= 2 {
            let out_ch = shp[0];
            let inner = vals.len() / out_ch.max(1);
            for ch in 0..out_ch {
                let row = &vals[ch * inner..(ch + 1) * inner];
                let norm = row.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
                if norm <= self.config.dead_channel_eps {
                    dead_channels += 1;
                }
            }
        }
        let linf = wf.min_val.abs().max(wf.max_val.abs());
        Ok(ParamDistributionMetrics {
            path_id,
            numel: vals.len() as u64,
            mean: wf.mean,
            std: wf.std(),
            skewness: wf.skewness(),
            excess_kurtosis: wf.excess_kurtosis(),
            l1_norm: wf.sum_abs,
            l2_norm: wf.l2_norm(),
            linf_norm: if linf.is_finite() { linf } else { 0.0 },
            near_zero_ratio: (near_zero as f64) / (vals.len().max(1) as f64),
            dead_channels,
            non_finite_count: wf.non_finite_count,
        })
    }
}

#[derive(Debug, Clone)]
pub struct ParamDeltaMetrics {
    pub path_id: u32,
    pub step_a: u64,
    pub step_b: u64,
    pub delta_fro_norm: f64,
    pub relative_update_ratio: f64,
    pub cosine_similarity: f64,
    /// Top-k subspace principal angles (radians, `[0, pi/2]`) between `W_a` and `W_b` column spaces.
    pub principal_angles_rad: Vec<f64>,
}

/// Computes snapshot parameter drift & Björck-Golub subspace principal angles via Layer 2 QR + SVD.
pub struct ParamSnapshotDeltaAnalyzer {
    config: ParamGeometryConfig,
    exact: ExactDecompositionEngine,
}

impl ParamSnapshotDeltaAnalyzer {
    pub fn new(config: ParamGeometryConfig) -> Self {
        Self {
            config,
            exact: ExactDecompositionEngine::new(),
        }
    }

    pub fn analyze_delta_pair(
        &self,
        ctx: &ComputeContext,
        path_id: u32,
        weight_a: &Tensor,
        weight_b: &Tensor,
        step_a: u64,
        step_b: u64,
    ) -> InspectResult<ParamDeltaMetrics> {
        let allow_deq = (self.config.flags & ParamGeometryConfig::FLAG_ALLOW_EXPLICIT_DEQUANT) != 0;
        let dense_a = resolve_dense_for_inspect(ctx, path_id, weight_a, allow_deq)?;
        let dense_b = resolve_dense_for_inspect(ctx, path_id, weight_b, allow_deq)?;
        let va = dense_a.to_f64_vec(ctx)?;
        let vb = dense_b.to_f64_vec(ctx)?;
        if va.len() != vb.len() {
            return Err(InspectError::InvalidArgument("delta pair tensor size mismatch"));
        }
        let mut d_sq = 0.0f64;
        let mut a_sq = 0.0f64;
        let mut b_sq = 0.0f64;
        let mut dot = 0.0f64;
        for (&x, &y) in va.iter().zip(vb.iter()) {
            let d = y - x;
            d_sq += d * d;
            a_sq += x * x;
            b_sq += y * y;
            dot += x * y;
        }
        let delta_fro = d_sq.sqrt();
        let a_fro = a_sq.sqrt();
        let b_fro = b_sq.sqrt();
        let rel = delta_fro / a_fro.max(1e-15);
        let cos = dot / (a_fro * b_fro).max(1e-15);

        let mut angles = Vec::new();
        if dense_a.rank() == 2 && dense_b.rank() == 2 {
            let qa = self.exact.qr(ctx, &dense_a, false)?.q;
            let qb = self.exact.qr(ctx, &dense_b, false)?.q;
            let qat_qb = qa.transpose(ctx, 0, 1)?.matmul(ctx, &qb)?;
            let sv = self.exact.svd(ctx, &qat_qb, false)?.s.to_f64_vec(ctx)?;
            let k = (self.config.principal_angle_rank_k as usize).min(sv.len());
            for &s in &sv[..k] {
                angles.push(s.clamp(-1.0, 1.0).acos());
            }
        }
        Ok(ParamDeltaMetrics {
            path_id,
            step_a,
            step_b,
            delta_fro_norm: delta_fro,
            relative_update_ratio: rel,
            cosine_similarity: cos,
            principal_angles_rad: angles,
        })
    }
}

// ============================================================================
// Class 150: 32B GradTap, Conflict Barrier, Streaming SNR & Read-Only Non-Finite Scanner
// ============================================================================

/// Class `150` `GradTap`: `#[repr(C)]`, **EXACT 32B**, `align(8)`, 0-pad.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GradTap {
    pub field_mask: u64,
    pub sink_tag: u64,
    pub grad_path_id: u32,
    pub ir_anchor_node: u32,
    pub directive_id: u32,
    pub stage: GradSyncStage,
    pub capture_tier: u8,
    pub tap_flags: u16,
}

const _: () = {
    assert!(core::mem::size_of::<GradTap>() == 32);
    assert!(core::mem::align_of::<GradTap>() == 8);
};

#[derive(Debug, Clone, Copy)]
pub struct GradConflictMetrics {
    pub lhs_path_id: u32,
    pub rhs_path_id: u32,
    pub stage: GradSyncStage,
    pub cosine_similarity: f64,
    pub is_conflicting: bool,
}

/// Multi-task / multi-layer gradient conflict analyzer (cosine < 0 indicates destructive interference!).
pub struct GradConflictAnalyzer {
    stage_filter: GradSyncStage,
    eps: f64,
    pending: RwLock<HashMap<(u64, u32), Vec<f64>>>,
}

impl GradConflictAnalyzer {
    pub fn new(stage_filter: GradSyncStage, eps: f64) -> Self {
        Self {
            stage_filter,
            eps: eps.max(1e-15),
            pending: RwLock::new(HashMap::new()),
        }
    }

    pub fn submit_grad(
        &self,
        ctx: &ComputeContext,
        task_id: u64,
        path_id: u32,
        stage: GradSyncStage,
        grad: &Tensor,
    ) -> InspectResult<()> {
        if stage != self.stage_filter {
            return Ok(());
        }
        let v = grad.to_f64_vec(ctx)?;
        self.pending.write().unwrap_or_else(|e| e.into_inner()).insert((task_id, path_id), v);
        Ok(())
    }

    /// Joins all arrived gradients for `task_id`, computes all pairwise cosines, and frees pending buffers!
    pub fn finalize_task(&self, task_id: u64) -> Vec<GradConflictMetrics> {
        let mut map = self.pending.write().unwrap_or_else(|e| e.into_inner());
        let mut entries: Vec<(u32, Vec<f64>)> = Vec::new();
        let keys: Vec<(u64, u32)> = map.keys().copied().filter(|&(t, _)| t == task_id).collect();
        for k in keys {
            if let Some(v) = map.remove(&k) {
                entries.push((k.1, v));
            }
        }
        entries.sort_by_key(|(pid, _)| *pid);
        let mut out = Vec::new();
        for i in 0..entries.len() {
            for j in (i + 1)..entries.len() {
                let (p1, g1) = &entries[i];
                let (p2, g2) = &entries[j];
                if g1.len() != g2.len() {
                    continue;
                }
                let mut dot = 0.0f64;
                let mut n1 = 0.0f64;
                let mut n2 = 0.0f64;
                for (&a, &b) in g1.iter().zip(g2.iter()) {
                    dot += a * b;
                    n1 += a * a;
                    n2 += b * b;
                }
                let cos = dot / (n1.sqrt() * n2.sqrt()).max(self.eps);
                out.push(GradConflictMetrics {
                    lhs_path_id: *p1,
                    rhs_path_id: *p2,
                    stage: self.stage_filter,
                    cosine_similarity: cos,
                    is_conflicting: cos < 0.0,
                });
            }
        }
        out
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GradSnrMetrics {
    pub path_id: u32,
    pub sample_count: u64,
    pub mean_grad_l2: f64,
    pub noise_std_l2: f64,
    pub snr: f64,
    pub update_to_weight_ratio: f64,
}

/// Per-`path_id` streaming Welford statistics: `(count, running_mean, running_m2)`.
type GradSnrStats = (u64, Vec<f64>, Vec<f64>);

/// Zero-residue streaming Gradient SNR analyzer (`0B` `.grad_sample` retention).
pub struct GradScaleAndSnrAnalyzer {
    eps: f64,
    accum: RwLock<HashMap<u32, GradSnrStats>>,
}

impl GradScaleAndSnrAnalyzer {
    pub fn new(eps: f64) -> Self {
        Self {
            eps: eps.max(1e-15),
            accum: RwLock::new(HashMap::new()),
        }
    }

    pub fn observe_microbatch_grad(
        &self,
        ctx: &ComputeContext,
        path_id: u32,
        grad: &Tensor,
    ) -> InspectResult<()> {
        let g = grad.to_f64_vec(ctx)?;
        let mut map = self.accum.write().unwrap_or_else(|e| e.into_inner());
        let entry = map
            .entry(path_id)
            .or_insert_with(|| (0, vec![0.0; g.len()], vec![0.0; g.len()]));
        if entry.1.len() != g.len() {
            return Err(InspectError::InvalidArgument("microbatch grad length changed"));
        }
        entry.0 += 1;
        let n = entry.0 as f64;
        for i in 0..g.len() {
            let delta = g[i] - entry.1[i];
            entry.1[i] += delta / n;
            let delta2 = g[i] - entry.1[i];
            entry.2[i] += delta * delta2;
        }
        Ok(())
    }

    pub fn finalize_path(
        &self,
        path_id: u32,
        param_l2_norm: f64,
        lr_hint: f64,
    ) -> InspectResult<GradSnrMetrics> {
        let mut map = self.accum.write().unwrap_or_else(|e| e.into_inner());
        let (cnt, mean, m2) = map
            .remove(&path_id)
            .ok_or(InspectError::EmptyObservation("no microbatch gradients observed"))?;
        let mean_l2 = mean.iter().map(|&x| x * x).sum::<f64>().sqrt();
        let var_sum: f64 = if cnt > 1 {
            m2.iter().map(|&x| x / ((cnt - 1) as f64)).sum()
        } else {
            0.0
        };
        let noise_std = var_sum.sqrt();
        let snr = mean_l2 / noise_std.max(self.eps);
        let update_ratio = (lr_hint * mean_l2) / param_l2_norm.max(self.eps);
        Ok(GradSnrMetrics {
            path_id,
            sample_count: cnt,
            mean_grad_l2: mean_l2,
            noise_std_l2: noise_std,
            snr,
            update_to_weight_ratio: update_ratio,
        })
    }
}

/// INV-5 100% Read-Only Non-Finite Scanner: counts `(nan_count, inf_count)` without mutating `tensor`.
pub fn scan_non_finite(ctx: &ComputeContext, tensor: &Tensor) -> InspectResult<(u64, u64)> {
    let vals = tensor.to_f32_vec(ctx)?;
    let mut nans = 0u64;
    let mut infs = 0u64;
    for &v in &vals {
        if v.is_nan() {
            nans += 1;
        } else if v.is_infinite() {
            infs += 1;
        }
    }
    Ok((nans, infs))
}
