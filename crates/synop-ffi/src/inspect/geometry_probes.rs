use core::ptr::NonNull;

use synop_inspect::{
    ActivationDistributionProbe, ActivationStatsRecord, ChannelEqualizationPlan,
    HessianSpectrumProbe, ParamDistributionAnalyzer, ParamGeometryConfig,
    ParamMatrixSpectralAnalyzer, ParamSnapshotDeltaAnalyzer, RepresentationSimilarityProbe,
    scan_non_finite as rust_scan_non_finite,
};
use synop_tensor::DenseLinearOperator;

use crate::{
    SynopTensorHandle, cpu_ctx,
};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, require_non_null, require_non_null_mut,
    require_slice_mut,
};

use super::types::{
    SynopActivationProbeHandle, SynopActivationStatsInfo, SynopChannelEqualizationInfo,
    SynopHessianSpectrumInfo, SynopNonFiniteCounts, SynopParamDeltaInfo,
    SynopParamDistributionInfo, SynopParamSpectralInfo, map_inspect_err, to_l2,
};

// ============================================================================
// 1. Non-Finite Scanner & Parameter Geometry (Spectral, Distribution, Delta)
// ============================================================================

/// Read-only INV-5 non-finite scanner (`NaN` / `±Inf` counts without mutating tensor storage).
#[no_mangle]
pub extern "C" fn synop_inspect_scan_non_finite(
    tensor: *const SynopTensorHandle,
    out: *mut SynopNonFiniteCounts,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(tensor, "tensor")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let ctx = cpu_ctx()?;
        let (nan_count, inf_count) =
            rust_scan_non_finite(&ctx, &to_l2(h)).map_err(map_inspect_err)?;
        *out_ref = SynopNonFiniteCounts {
            nan_count,
            inf_count,
        };
        Ok(())
    })
}

/// Computes matrix spectral geometry (SVD, ESD, Marchenko-Pastur, Hill heavy-tail alpha).
#[no_mangle]
pub extern "C" fn synop_inspect_analyze_param_spectral(
    weight: *const SynopTensorHandle,
    path_id: u32,
    seed: u64,
    out: *mut SynopParamSpectralInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(weight, "weight")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let ctx = cpu_ctx()?;
        let analyzer = ParamMatrixSpectralAnalyzer::new(ParamGeometryConfig::new(seed));
        let m = analyzer
            .analyze_param(&ctx, path_id, &to_l2(h))
            .map_err(map_inspect_err)?;
        *out_ref = SynopParamSpectralInfo {
            sigma_max: m.sigma_max,
            sigma_min: m.sigma_min,
            condition_number: m.condition_number,
            frobenius_norm: m.frobenius_norm,
            stable_rank: m.stable_rank,
            effective_rank: m.effective_rank,
            orthogonality_error: m.orthogonality_error,
            heavy_tail_alpha: m.heavy_tail_alpha,
            mp_lambda_plus: m.mp_lambda_plus,
            path_id: m.path_id,
            rows: m.rows,
            cols: m.cols,
            mp_outlier_count: m.mp_outlier_count,
        };
        Ok(())
    })
}

/// Computes parameter distribution moments, norms, near-zero ratio, and dead channels.
#[no_mangle]
pub extern "C" fn synop_inspect_analyze_param_distribution(
    weight: *const SynopTensorHandle,
    path_id: u32,
    seed: u64,
    out: *mut SynopParamDistributionInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(weight, "weight")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let ctx = cpu_ctx()?;
        let analyzer = ParamDistributionAnalyzer::new(ParamGeometryConfig::new(seed));
        let m = analyzer
            .analyze_param(&ctx, path_id, &to_l2(h))
            .map_err(map_inspect_err)?;
        *out_ref = SynopParamDistributionInfo {
            numel: m.numel,
            non_finite_count: m.non_finite_count,
            mean: m.mean,
            std_dev: m.std,
            skewness: m.skewness,
            excess_kurtosis: m.excess_kurtosis,
            l1_norm: m.l1_norm,
            l2_norm: m.l2_norm,
            linf_norm: m.linf_norm,
            near_zero_ratio: m.near_zero_ratio,
            path_id: m.path_id,
            dead_channels: m.dead_channels,
        };
        Ok(())
    })
}

/// Computes parameter snapshot delta metrics and subspace principal angles (radians).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_inspect_analyze_param_delta(
    weight_a: *const SynopTensorHandle,
    weight_b: *const SynopTensorHandle,
    path_id: u32,
    step_a: u64,
    step_b: u64,
    seed: u64,
    out_info: *mut SynopParamDeltaInfo,
    out_angles: *mut f64,
    angles_cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(weight_a, "weight_a")?;
        let hb = require_non_null(weight_b, "weight_b")?;
        let out_ref = require_non_null_mut(out_info, "out_info")?;
        let ctx = cpu_ctx()?;
        let analyzer = ParamSnapshotDeltaAnalyzer::new(ParamGeometryConfig::new(seed));
        let m = analyzer
            .analyze_delta_pair(&ctx, path_id, &to_l2(ha), &to_l2(hb), step_a, step_b)
            .map_err(map_inspect_err)?;
        *out_ref = SynopParamDeltaInfo {
            step_a: m.step_a,
            step_b: m.step_b,
            delta_fro_norm: m.delta_fro_norm,
            relative_update_ratio: m.relative_update_ratio,
            cosine_similarity: m.cosine_similarity,
            path_id: m.path_id,
            angle_count: m.principal_angles_rad.len() as u32,
        };
        if !(out_angles.is_null() && angles_cap == 0) {
            let dst = require_slice_mut(out_angles, angles_cap, "out_angles")?;
            let n = m.principal_angles_rad.len().min(angles_cap);
            dst[..n].copy_from_slice(&m.principal_angles_rad[..n]);
        }
        Ok(())
    })
}

// ============================================================================
// 2. Hessian Eigenspectrum & Representation Similarity (CKA / Procrustes)
// ============================================================================

/// Computes top-k Hessian eigenvalues, sharpness `lambda_max`, and Hutchinson trace.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_inspect_analyze_hessian_matrix(
    hessian_matrix: *const SynopTensorHandle,
    top_k: usize,
    trace_samples: usize,
    seed: u64,
    out_info: *mut SynopHessianSpectrumInfo,
    out_eigenvalues: *mut f64,
    eigs_cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let hh = require_non_null(hessian_matrix, "hessian_matrix")?;
        let out_ref = require_non_null_mut(out_info, "out_info")?;
        let ctx = cpu_ctx()?;
        let op = DenseLinearOperator::new(to_l2(hh), true, false)
            .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("DenseLinearOperator: {e:?}")))?;
        let probe = HessianSpectrumProbe {
            trace_samples,
            seed,
            ..HessianSpectrumProbe::default()
        };
        let rep = probe.analyze(&ctx, &op, top_k).map_err(map_inspect_err)?;
        *out_ref = SynopHessianSpectrumInfo {
            sharpness_lambda_max: rep.sharpness_lambda_max,
            hutchinson_trace: rep.hutchinson_trace,
            negative_curvature_count: rep.negative_curvature_count as u32,
            eigenvalue_count: rep.top_eigenvalues.len() as u32,
        };
        if !(out_eigenvalues.is_null() && eigs_cap == 0) {
            let dst = require_slice_mut(out_eigenvalues, eigs_cap, "out_eigenvalues")?;
            let n = rep.top_eigenvalues.len().min(eigs_cap);
            dst[..n].copy_from_slice(&rep.top_eigenvalues[..n]);
        }
        Ok(())
    })
}

/// Computes Linear Centered Kernel Alignment (CKA) similarity in `[0, 1]` between `x` and `y`.
#[no_mangle]
pub extern "C" fn synop_inspect_linear_cka(
    x: *const SynopTensorHandle,
    y: *const SynopTensorHandle,
    eps_guard: f64,
    out_cka: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hy = require_non_null(y, "y")?;
        let out = require_non_null_mut(out_cka, "out_cka")?;
        let ctx = cpu_ctx()?;
        let probe = RepresentationSimilarityProbe::new(eps_guard);
        *out = probe
            .linear_cka(&ctx, &to_l2(hx), &to_l2(hy))
            .map_err(map_inspect_err)?;
        Ok(())
    })
}

/// Computes Orthogonal Procrustes dissimilarity between representation matrices `x` and `y`.
#[no_mangle]
pub extern "C" fn synop_inspect_orthogonal_procrustes(
    x: *const SynopTensorHandle,
    y: *const SynopTensorHandle,
    eps_guard: f64,
    out_dist: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hy = require_non_null(y, "y")?;
        let out = require_non_null_mut(out_dist, "out_dist")?;
        let ctx = cpu_ctx()?;
        let probe = RepresentationSimilarityProbe::new(eps_guard);
        *out = probe
            .orthogonal_procrustes(&ctx, &to_l2(hx), &to_l2(hy))
            .map_err(map_inspect_err)?;
        Ok(())
    })
}

// ============================================================================
// 3. Activation Distribution Probe & SmoothQuant Channel Equalization
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_inspect_activation_probe_new(
    outlier_sigma: f64,
    migration_alpha: f32,
    eps_guard: f32,
    out_handle: *mut *mut SynopActivationProbeHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopActivationProbeHandle::into_raw(ActivationDistributionProbe::new(
            outlier_sigma,
            migration_alpha,
            eps_guard,
        ));
        Ok(())
    })
}

/// Frees a `SynopActivationProbeHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_inspect_activation_probe_free(handle: *mut SynopActivationProbeHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopActivationProbeHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_inspect_activation_probe_observe(
    handle: *const SynopActivationProbeHandle,
    path_id: u32,
    activation: *const SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ha = require_non_null(activation, "activation")?;
        let ctx = cpu_ctx()?;
        h.inner
            .observe_activation(&ctx, path_id, &to_l2(ha))
            .map_err(map_inspect_err)
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_activation_probe_finalize_path(
    handle: *const SynopActivationProbeHandle,
    path_id: u32,
    out: *mut SynopActivationStatsInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let r: ActivationStatsRecord = h.inner.finalize_path(path_id).map_err(map_inspect_err)?;
        *out_ref = SynopActivationStatsInfo {
            count: r.count,
            non_finite_count: r.non_finite_count,
            mean: r.mean,
            std_dev: r.std,
            min_val: r.min_val,
            max_val: r.max_val,
            outlier_ratio: r.outlier_ratio,
            path_id: r.path_id,
            _pad0: 0,
        };
        Ok(())
    })
}

/// Computes SmoothQuant channel equalization scales for `path_id` + `weight`.
/// Passing `out_scales == NULL && scales_cap == 0` queries `out_info->scale_count`.
#[no_mangle]
pub extern "C" fn synop_inspect_activation_probe_channel_equalization(
    handle: *const SynopActivationProbeHandle,
    path_id: u32,
    weight: *const SynopTensorHandle,
    out_info: *mut SynopChannelEqualizationInfo,
    out_scales: *mut f32,
    scales_cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hw = require_non_null(weight, "weight")?;
        let out_ref = require_non_null_mut(out_info, "out_info")?;
        let ctx = cpu_ctx()?;
        let p: ChannelEqualizationPlan = h
            .inner
            .compute_channel_equalization(&ctx, path_id, &to_l2(hw))
            .map_err(map_inspect_err)?;
        *out_ref = SynopChannelEqualizationInfo {
            path_id: p.path_id,
            guarded_zero_channels: p.guarded_zero_channels,
            scale_count: p.channel_scales_f32.len() as u32,
            migration_alpha: p.migration_alpha,
            eps_guard: p.eps_guard,
            _pad0: 0,
        };
        if !(out_scales.is_null() && scales_cap == 0) {
            let dst = require_slice_mut(out_scales, scales_cap, "out_scales")?;
            if scales_cap < p.channel_scales_f32.len() {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!(
                        "out_scales cap {scales_cap} < channel count {}",
                        p.channel_scales_f32.len()
                    ),
                ));
            }
            dst[..p.channel_scales_f32.len()].copy_from_slice(&p.channel_scales_f32);
        }
        Ok(())
    })
}
