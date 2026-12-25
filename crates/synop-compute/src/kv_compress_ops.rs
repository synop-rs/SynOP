//! Layer 1 Model-Agnostic KV-Cache Compression & Head-Profiling Primitives (CPU + Fused CUDA NVRTC):
//! - [`obs_window_attn_scores`]: observation-window causal attention importance scoring with GQA & softcap
//! - [`pool1d_importance_scores`]: symmetric 1D Max/Avg pooling over token importance scores
//! - [`select_obs_window_indices`]: sink + observation-window pinning + deterministic top-K token selection
//!   (supports both per-head and cross-head-shared selection for SnapKV and FastKV)
//! - [`gather_kv_by_head_indices`]: shared 1D `[K]` or per-head 2D `[H_kv, K]` KV gather
//! - [`rope_with_pos_ids`]: full/partial, split-half/interleaved RoPE with arbitrary I32 `pos_ids`
//! - [`compute_head_retrieval_scores`]: middle-context attention mass per KV head for DuoAttention calibration
//! - [`reorder_weight_rows_by_heads`] / [`reorder_weight_cols_by_heads`]: dtype-preserving head permutation
//!   for zero-gather contiguous head partitioning

use synop_dtype::ScalarDType;

use crate::backend::{resolve_dispatch_mode, shared_cpu_bridge_ctx, DomainDispatchMode};
use crate::kernels::{kv_compress_cpu as kcpu, kv_compress_cuda as kcuda};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
use crate::tensor_core_ops::{index_select, mean_dim};

/// 1D pooling mode for smoothing observation-window token importance scores.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KvPoolKind {
    Max,
    Avg,
}

/// Parameters for [`select_obs_window_indices`].
#[derive(Clone, Copy, Debug)]
pub struct ObsWindowSelectParams {
    pub obs_window: usize,
    pub num_sink_tokens: usize,
    pub kv_budget: usize,
    pub pool_kernel: usize,
    pub pool_kind: KvPoolKind,
    pub scale: f32,
    pub logit_softcap: Option<f32>,
    pub shared_across_heads: bool,
}

fn validate_qk_shd(
    q_shd: &DenseTensor,
    k_shd: &DenseTensor,
    obs_window: usize,
    op_name: &'static str,
) -> ComputeResult<(usize, usize, usize, usize)> {
    if q_shd.rank() != 3 || k_shd.rank() != 3 {
        return Err(ComputeError::InvalidArgument(op_name));
    }
    if q_shd.dtype() != ScalarDType::F32 || k_shd.dtype() != ScalarDType::F32 {
        return Err(ComputeError::InvalidArgument(
            "q_shd and k_shd must be ScalarDType::F32",
        ));
    }
    let qd = q_shd.dims();
    let kd = k_shd.dims();
    let (s, h_q, d) = (qd[0], qd[1], qd[2]);
    let h_kv = kd[1];
    if s == 0 || h_q == 0 || h_kv == 0 || d == 0 || kd[0] != s || kd[2] != d {
        return Err(ComputeError::InvalidArgument(
            "q_shd [S,H_q,D] and k_shd [S,H_kv,D] shape mismatch or empty dimension",
        ));
    }
    if h_q % h_kv != 0 {
        return Err(ComputeError::InvalidArgument(
            "H_q must be an integer multiple of H_kv",
        ));
    }
    if obs_window == 0 {
        return Err(ComputeError::InvalidArgument("obs_window must be > 0"));
    }
    Ok((s, h_q, h_kv, d))
}

/// Computes causal observation-window attention importance scores `[H_kv, S]` (F32).
///
/// For each query `t_q` in `[S - W_obs, S)` (`W_obs = obs_window.min(S)`), evaluates
/// causal softmax over `0..=t_q` with optional `softcap * tanh(l / softcap)`, sums
/// probabilities over `t_q` and query heads in each GQA group, and averages by `W_obs * (H_q / H_kv)`.
pub fn obs_window_attn_scores(
    ctx: &ComputeContext,
    q_shd: &DenseTensor,
    k_shd: &DenseTensor,
    obs_window: usize,
    scale: f32,
    logit_softcap: Option<f32>,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, q_shd, k_shd);
    let (s, _h_q, h_kv, _d) = validate_qk_shd(
        q_shd,
        k_shd,
        obs_window,
        "obs_window_attn_scores expects 3D q_shd [S,H_q,D] and k_shd [S,H_kv,D]",
    )?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut out = DenseTensor::allocate(ctx, &[h_kv as i64, s as i64], ScalarDType::F32)?;
            kcpu::cpu_obs_window_attn_scores(
                ctx.require_cpu_device()?,
                q_shd,
                k_shd,
                obs_window,
                scale,
                logit_softcap,
                &mut out,
            )?;
            Ok(out)
        }
        DomainDispatchMode::NativeCuda => {
            let mut out = DenseTensor::allocate(ctx, &[h_kv as i64, s as i64], ScalarDType::F32)?;
            kcuda::cuda_obs_window_attn_scores(
                ctx,
                q_shd,
                k_shd,
                obs_window,
                scale,
                logit_softcap,
                &mut out,
            )?;
            Ok(out)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let qh = q_shd.to_device(ctx, &cpu)?;
            let kh = k_shd.to_device(ctx, &cpu)?;
            obs_window_attn_scores(&cpu, &qh, &kh, obs_window, scale, logit_softcap)?
                .to_device(&cpu, ctx)
        }
    }
}

/// Applies symmetric 1D pooling (`Max` or `Avg`, `padding = pool_kernel / 2`, same length)
/// to importance scores `scores_hs: [H, S]` (F32).
pub fn pool1d_importance_scores(
    ctx: &ComputeContext,
    scores_hs: &DenseTensor,
    pool_kernel: usize,
    pool_kind: KvPoolKind,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, scores_hs);
    if scores_hs.rank() != 2 || scores_hs.dtype() != ScalarDType::F32 {
        return Err(ComputeError::InvalidArgument(
            "pool1d_importance_scores expects 2D F32 tensor [H, S]",
        ));
    }
    if pool_kernel <= 1 {
        return Ok(scores_hs.clone());
    }
    let sd = scores_hs.dims();
    let (h, s) = (sd[0], sd[1]);
    if h == 0 || s == 0 {
        return DenseTensor::allocate(ctx, &[h as i64, s as i64], ScalarDType::F32);
    }
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut out = DenseTensor::allocate(ctx, &[h as i64, s as i64], ScalarDType::F32)?;
            kcpu::cpu_pool1d_importance_scores(
                ctx.require_cpu_device()?,
                scores_hs,
                pool_kernel,
                pool_kind,
                &mut out,
            )?;
            Ok(out)
        }
        DomainDispatchMode::NativeCuda => {
            let mut out = DenseTensor::allocate(ctx, &[h as i64, s as i64], ScalarDType::F32)?;
            kcuda::cuda_pool1d_importance_scores(ctx, scores_hs, pool_kernel, pool_kind, &mut out)?;
            Ok(out)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let sh = scores_hs.to_device(ctx, &cpu)?;
            pool1d_importance_scores(&cpu, &sh, pool_kernel, pool_kind)?.to_device(&cpu, ctx)
        }
    }
}

/// Selects kept KV token indices (`U32`, strictly ascending) using observation-window attention
/// importance scores, optional cross-head averaging, 1D pooling, sink + observation-window pinning,
/// and deterministic middle top-K selection.
///
/// Returns `[k_keep]` when `params.shared_across_heads == true`, or `[H_kv, k_keep]` otherwise,
/// where `k_keep = params.kv_budget.min(S)`.
pub fn select_obs_window_indices(
    ctx: &ComputeContext,
    q_shd: &DenseTensor,
    k_shd: &DenseTensor,
    params: &ObsWindowSelectParams,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, q_shd, k_shd);
    let (s, _h_q, h_kv, _d) = validate_qk_shd(
        q_shd,
        k_shd,
        params.obs_window,
        "select_obs_window_indices expects 3D q_shd [S,H_q,D] and k_shd [S,H_kv,D]",
    )?;
    if params.kv_budget == 0 {
        return Err(ComputeError::InvalidArgument("kv_budget must be > 0"));
    }

    let k_keep = params.kv_budget.min(s);
    let w_obs = params.obs_window.min(s);
    let sink_n = params.num_sink_tokens.min(s);
    let h_eff = if params.shared_across_heads { 1 } else { h_kv };
    let out_shape: Vec<i64> = if params.shared_across_heads {
        vec![k_keep as i64]
    } else {
        vec![h_kv as i64, k_keep as i64]
    };

    // Fast path when no middle top-K tokens are needed (full keep or sink + obs window fills budget)
    if k_keep == s || sink_n + w_obs >= k_keep {
        let indices =
            kcpu::cpu_select_obs_window_from_pooled(None, &[], h_eff, s, sink_n, w_obs, k_keep);
        return DenseTensor::from_u32_slice(ctx, &out_shape, &indices);
    }

    let scores = obs_window_attn_scores(
        ctx,
        q_shd,
        k_shd,
        params.obs_window,
        params.scale,
        params.logit_softcap,
    )?;
    let scores_eff = if params.shared_across_heads && h_kv > 1 {
        mean_dim(ctx, &scores, 0, true)?
    } else {
        scores
    };
    let pooled = pool1d_importance_scores(ctx, &scores_eff, params.pool_kernel, params.pool_kind)?;

    let indices = match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let pooled_s = pooled.as_host_f32()?;
            kcpu::cpu_select_obs_window_from_pooled(
                Some(ctx.require_cpu_device()?),
                pooled_s,
                h_eff,
                s,
                sink_n,
                w_obs,
                k_keep,
            )
        }
        DomainDispatchMode::NativeCuda | DomainDispatchMode::HostBridged => {
            let pooled_host = pooled.to_f32_vec(ctx)?;
            kcpu::cpu_select_obs_window_from_pooled(
                None,
                &pooled_host,
                h_eff,
                s,
                sink_n,
                w_obs,
                k_keep,
            )
        }
    };
    DenseTensor::from_u32_slice(ctx, &out_shape, &indices)
}

/// Gathers `x_shd: [S, H_kv, D]` (F32) along sequence dimension using shared 1D `[K]` or
/// per-head 2D `[H_kv, K]` `U32` indices -> `[K, H_kv, D]` (F32).
pub fn gather_kv_by_head_indices(
    ctx: &ComputeContext,
    x_shd: &DenseTensor,
    indices: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x_shd, indices);
    if x_shd.rank() != 3 || x_shd.dtype() != ScalarDType::F32 {
        return Err(ComputeError::InvalidArgument(
            "gather_kv_by_head_indices expects 3D F32 x_shd [S, H_kv, D]",
        ));
    }
    if indices.dtype() != ScalarDType::U32 {
        return Err(ComputeError::InvalidArgument(
            "gather_kv_by_head_indices expects U32 indices",
        ));
    }
    let xd = x_shd.dims();
    let (s, h_kv, d) = (xd[0], xd[1], xd[2]);
    let (k_keep, per_head) = match indices.rank() {
        1 => (indices.dims()[0], false),
        2 => {
            if indices.dims()[0] != h_kv {
                return Err(ComputeError::InvalidArgument(
                    "gather_kv_by_head_indices 2D indices dim 0 must equal H_kv",
                ));
            }
            (indices.dims()[1], true)
        }
        _ => {
            return Err(ComputeError::InvalidArgument(
                "gather_kv_by_head_indices expects 1D [K] or 2D [H_kv, K] indices",
            ))
        }
    };
    if s == 0 && k_keep > 0 {
        return Err(ComputeError::InvalidArgument(
            "gather_kv_by_head_indices cannot gather from empty sequence",
        ));
    }
    if k_keep == 0 || h_kv == 0 || d == 0 {
        return DenseTensor::allocate(
            ctx,
            &[k_keep as i64, h_kv as i64, d as i64],
            ScalarDType::F32,
        );
    }

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut out = DenseTensor::allocate(
                ctx,
                &[k_keep as i64, h_kv as i64, d as i64],
                ScalarDType::F32,
            )?;
            kcpu::cpu_gather_kv_by_head_indices(
                ctx.require_cpu_device()?,
                x_shd,
                indices,
                per_head,
                &mut out,
            )?;
            Ok(out)
        }
        DomainDispatchMode::NativeCuda => {
            let mut out = DenseTensor::allocate(
                ctx,
                &[k_keep as i64, h_kv as i64, d as i64],
                ScalarDType::F32,
            )?;
            kcuda::cuda_gather_kv_by_head_indices(ctx, x_shd, indices, per_head, &mut out)?;
            Ok(out)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let xh = x_shd.to_device(ctx, &cpu)?;
            let ih = indices.to_device(ctx, &cpu)?;
            gather_kv_by_head_indices(&cpu, &xh, &ih)?.to_device(&cpu, ctx)
        }
    }
}

/// Applies Rotary Position Embedding with arbitrary `I32` `pos_ids` (`[S]` or `[B, S]`) on
/// `x_bhsd: [B, H, S, D]` (F32).
///
/// Supports full RoPE (`rope_dim == D`), partial RoPE (`0 < rope_dim < D`, pass-through tail),
/// split-half (`interleaved = false`), and even/odd interleaved (`interleaved = true`).
pub fn rope_with_pos_ids(
    ctx: &ComputeContext,
    x_bhsd: &DenseTensor,
    pos_ids: &DenseTensor,
    rope_dim: usize,
    theta: f32,
    interleaved: bool,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x_bhsd, pos_ids);
    if x_bhsd.rank() != 4 || x_bhsd.dtype() != ScalarDType::F32 {
        return Err(ComputeError::InvalidArgument(
            "rope_with_pos_ids expects 4D F32 x_bhsd [B, H, S, D]",
        ));
    }
    if pos_ids.dtype() != ScalarDType::I32 {
        return Err(ComputeError::InvalidArgument(
            "rope_with_pos_ids expects I32 pos_ids",
        ));
    }
    let xd = x_bhsd.dims();
    let (b, h, s, d) = (xd[0], xd[1], xd[2], xd[3]);
    if rope_dim == 0 || rope_dim > d || rope_dim % 2 != 0 {
        return Err(ComputeError::InvalidArgument(
            "rope_with_pos_ids requires even 0 < rope_dim <= D",
        ));
    }
    if !theta.is_finite() || theta <= 0.0 {
        return Err(ComputeError::InvalidArgument(
            "rope_with_pos_ids requires finite positive theta",
        ));
    }
    let pos_batched = match pos_ids.rank() {
        1 => {
            if pos_ids.dims()[0] != s {
                return Err(ComputeError::InvalidArgument(
                    "rope_with_pos_ids 1D pos_ids length must equal S",
                ));
            }
            false
        }
        2 => {
            if pos_ids.dims()[0] != b || pos_ids.dims()[1] != s {
                return Err(ComputeError::InvalidArgument(
                    "rope_with_pos_ids 2D pos_ids shape must equal [B, S]",
                ));
            }
            true
        }
        _ => {
            return Err(ComputeError::InvalidArgument(
                "rope_with_pos_ids expects 1D [S] or 2D [B, S] pos_ids",
            ))
        }
    };
    let out_shape = [b as i64, h as i64, s as i64, d as i64];
    if b == 0 || h == 0 || s == 0 || d == 0 {
        return DenseTensor::allocate(ctx, &out_shape, ScalarDType::F32);
    }

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut out = DenseTensor::allocate(ctx, &out_shape, ScalarDType::F32)?;
            kcpu::cpu_rope_with_pos_ids(
                ctx.require_cpu_device()?,
                x_bhsd,
                pos_ids,
                rope_dim,
                theta,
                interleaved,
                pos_batched,
                &mut out,
            )?;
            Ok(out)
        }
        DomainDispatchMode::NativeCuda => {
            let mut out = DenseTensor::allocate(ctx, &out_shape, ScalarDType::F32)?;
            kcuda::cuda_rope_with_pos_ids(
                ctx,
                x_bhsd,
                pos_ids,
                rope_dim,
                theta,
                interleaved,
                pos_batched,
                &mut out,
            )?;
            Ok(out)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let xh = x_bhsd.to_device(ctx, &cpu)?;
            let ph = pos_ids.to_device(ctx, &cpu)?;
            rope_with_pos_ids(&cpu, &xh, &ph, rope_dim, theta, interleaved)?.to_device(&cpu, ctx)
        }
    }
}

/// Computes per-KV-head retrieval scores `[H_kv]` (F32 in `[0.0, 1.0]`) for DuoAttention
/// retrieval-vs-streaming head calibration.
///
/// Accumulates each tail query's (`t_q` in `[S - W_obs, S)`) causal softmax attention mass in the
/// middle context range `sink_tokens <= t_k < t_q.saturating_sub(recent_window)` and averages over
/// `W_obs * (H_q / H_kv)`. High values indicate retrieval heads; low values indicate streaming heads.
#[allow(clippy::too_many_arguments)]
pub fn compute_head_retrieval_scores(
    ctx: &ComputeContext,
    q_shd: &DenseTensor,
    k_shd: &DenseTensor,
    obs_window: usize,
    sink_tokens: usize,
    recent_window: usize,
    scale: f32,
    logit_softcap: Option<f32>,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, q_shd, k_shd);
    let (_s, _h_q, h_kv, _d) = validate_qk_shd(
        q_shd,
        k_shd,
        obs_window,
        "compute_head_retrieval_scores expects 3D q_shd [S,H_q,D] and k_shd [S,H_kv,D]",
    )?;

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut out = DenseTensor::allocate(ctx, &[h_kv as i64], ScalarDType::F32)?;
            kcpu::cpu_compute_head_retrieval_scores(
                ctx.require_cpu_device()?,
                q_shd,
                k_shd,
                obs_window,
                sink_tokens,
                recent_window,
                scale,
                logit_softcap,
                &mut out,
            )?;
            Ok(out)
        }
        DomainDispatchMode::NativeCuda => {
            let mut out = DenseTensor::allocate(ctx, &[h_kv as i64], ScalarDType::F32)?;
            kcuda::cuda_compute_head_retrieval_scores(
                ctx,
                q_shd,
                k_shd,
                obs_window,
                sink_tokens,
                recent_window,
                scale,
                logit_softcap,
                &mut out,
            )?;
            Ok(out)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let qh = q_shd.to_device(ctx, &cpu)?;
            let kh = k_shd.to_device(ctx, &cpu)?;
            compute_head_retrieval_scores(
                &cpu,
                &qh,
                &kh,
                obs_window,
                sink_tokens,
                recent_window,
                scale,
                logit_softcap,
            )?
            .to_device(&cpu, ctx)
        }
    }
}

fn validate_head_order(head_order: &[usize], num_heads: usize) -> ComputeResult<Vec<u32>> {
    if head_order.len() != num_heads {
        return Err(ComputeError::InvalidArgument(
            "head_order length must equal number of heads",
        ));
    }
    let mut seen = vec![false; num_heads];
    let mut idx = Vec::with_capacity(num_heads);
    for &h in head_order {
        if h >= num_heads {
            return Err(ComputeError::InvalidArgument(
                "head_order contains out-of-bounds head index",
            ));
        }
        if seen[h] {
            return Err(ComputeError::InvalidArgument(
                "head_order contains duplicate head index",
            ));
        }
        seen[h] = true;
        idx.push(h as u32);
    }
    Ok(idx)
}

/// Permutes rows of a 1D `[H*D]` or 2D `[H*D, in]` weight/bias tensor by `head_order`
/// (each head spans `head_dim` contiguous rows), preserving original `ScalarDType` (`F32`, `BF16`, `F16`, ...).
pub fn reorder_weight_rows_by_heads(
    ctx: &ComputeContext,
    w: &DenseTensor,
    head_order: &[usize],
    head_dim: usize,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, w);
    if head_dim == 0 {
        return Err(ComputeError::InvalidArgument("head_dim must be > 0"));
    }
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::HostBridged {
        let cpu = shared_cpu_bridge_ctx()?;
        let wh = w.to_device(ctx, &cpu)?;
        return reorder_weight_rows_by_heads(&cpu, &wh, head_order, head_dim)?.to_device(&cpu, ctx);
    }
    match w.rank() {
        1 => {
            let total_rows = w.dims()[0];
            if total_rows == 0 || total_rows % head_dim != 0 {
                return Err(ComputeError::InvalidArgument(
                    "reorder_weight_rows_by_heads: dim 0 must be a positive multiple of head_dim",
                ));
            }
            let num_heads = total_rows / head_dim;
            let idx_u32 = validate_head_order(head_order, num_heads)?;
            let idx_t = DenseTensor::from_u32_slice(ctx, &[num_heads as i64], &idx_u32)?;
            let view = w.reshape(&[num_heads as i64, head_dim as i64])?;
            let reordered = index_select(ctx, &view, 0, &idx_t)?;
            reordered.reshape(&[total_rows as i64])
        }
        2 => {
            let (total_rows, in_dim) = (w.dims()[0], w.dims()[1]);
            if total_rows == 0 || total_rows % head_dim != 0 {
                return Err(ComputeError::InvalidArgument(
                    "reorder_weight_rows_by_heads: dim 0 must be a positive multiple of head_dim",
                ));
            }
            let num_heads = total_rows / head_dim;
            let idx_u32 = validate_head_order(head_order, num_heads)?;
            let idx_t = DenseTensor::from_u32_slice(ctx, &[num_heads as i64], &idx_u32)?;
            let view = w.reshape(&[num_heads as i64, (head_dim * in_dim) as i64])?;
            let reordered = index_select(ctx, &view, 0, &idx_t)?;
            reordered.reshape(&[total_rows as i64, in_dim as i64])
        }
        _ => Err(ComputeError::InvalidArgument(
            "reorder_weight_rows_by_heads expects 1D [H*D] or 2D [H*D, in] tensor",
        )),
    }
}

/// Permutes columns of a 2D `[out, H*D]` weight tensor by `head_order`
/// (each head spans `head_dim` contiguous columns), preserving original `ScalarDType` (`F32`, `BF16`, `F16`, ...).
pub fn reorder_weight_cols_by_heads(
    ctx: &ComputeContext,
    w: &DenseTensor,
    head_order: &[usize],
    head_dim: usize,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, w);
    if head_dim == 0 {
        return Err(ComputeError::InvalidArgument("head_dim must be > 0"));
    }
    if w.rank() != 2 {
        return Err(ComputeError::InvalidArgument(
            "reorder_weight_cols_by_heads expects 2D [out, H*D] tensor",
        ));
    }
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::HostBridged {
        let cpu = shared_cpu_bridge_ctx()?;
        let wh = w.to_device(ctx, &cpu)?;
        return reorder_weight_cols_by_heads(&cpu, &wh, head_order, head_dim)?.to_device(&cpu, ctx);
    }
    let (out_dim, total_cols) = (w.dims()[0], w.dims()[1]);
    if total_cols == 0 || total_cols % head_dim != 0 {
        return Err(ComputeError::InvalidArgument(
            "reorder_weight_cols_by_heads: dim 1 must be a positive multiple of head_dim",
        ));
    }
    let num_heads = total_cols / head_dim;
    let idx_u32 = validate_head_order(head_order, num_heads)?;
    let idx_t = DenseTensor::from_u32_slice(ctx, &[num_heads as i64], &idx_u32)?;
    let view = w.reshape(&[out_dim as i64, num_heads as i64, head_dim as i64])?;
    let reordered = index_select(ctx, &view, 1, &idx_t)?;
    reordered.reshape(&[out_dim as i64, total_cols as i64])
}
