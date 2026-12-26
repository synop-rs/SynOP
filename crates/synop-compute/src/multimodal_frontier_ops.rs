//! Layer 1 Model-Agnostic Multimodal, Sparse Video/Spatiotemporal, Quantized Attention,
//! Transducer, and Spectral Action Codec Primitives (CPU + Fused CUDA NVRTC).
//!
//! - [`radial_spatiotemporal_attn`]: Hierarchical `O(N log N)` radial spatiotemporal sparse
//!   attention for 3D `(T, S)` sequences with temporal distance decay and optional causal masking
//! - [`svg2_semantic_block_sparse_attn`]: Deterministic semantic k-means permutation +
//!   centroid-routed block-sparse attention with scatter-back to original token order
//! - [`sage_smooth_quant_attn`]: Channel-wise key outlier smoothing + per-block symmetric INT8
//!   dot-product attention with stabilized online softmax and FP32 value aggregation
//! - [`tdt_transducer_forward_loss`] & [`tdt_greedy_decode`]: Exact log-space Token-and-Duration
//!   Transducer forward negative log-likelihood and frame-skipping greedy decoding
//! - [`fast_dct_action_encode`] & [`fast_dct_action_decode`]: Orthonormal Type-II DCT / Type-III
//!   IDCT quantized trajectory codec along the horizon axis `[B, H, A]`

use synop_dtype::ScalarDType;

use crate::backend::{resolve_dispatch_mode, shared_cpu_bridge_ctx, DomainDispatchMode};
use crate::kernels::{multimodal_frontier_cpu as mfcpu, multimodal_frontier_cuda as mfcuda};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

#[inline]
fn require_dense_f32(t: &DenseTensor, msg: &'static str) -> ComputeResult<()> {
    if !t.is_dense() || t.dtype() != ScalarDType::F32 {
        return Err(ComputeError::InvalidArgument(msg));
    }
    Ok(())
}

fn validate_qkv_4d(
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    op_name: &'static str,
) -> ComputeResult<(usize, usize, usize, usize, usize)> {
    require_dense_f32(q, op_name)?;
    require_dense_f32(k, op_name)?;
    require_dense_f32(v, op_name)?;
    if q.rank() != 4 || k.rank() != 4 || v.rank() != 4 {
        return Err(ComputeError::InvalidArgument(op_name));
    }
    let qd = q.dims();
    let kd = k.dims();
    let vd = v.dims();
    let (batch, h_q, n, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
    let h_kv = kd[1];
    if batch == 0
        || h_q == 0
        || h_kv == 0
        || n == 0
        || head_dim == 0
        || h_q % h_kv != 0
        || kd[..4] != [batch, h_kv, n, head_dim]
        || vd[..4] != [batch, h_kv, n, head_dim]
    {
        return Err(ComputeError::InvalidArgument(op_name));
    }
    Ok((batch, h_q, h_kv, n, head_dim))
}

/// Hierarchical `O(N log N)` radial spatiotemporal sparse attention for 3D `(T, S)` sequences.
///
/// Token index `i = t * spatial_tokens + s`. At temporal distance `dt = |t_q - t_k|`, the
/// permitted spatial half-window decays as `band(dt) = (base_band_width >> floor_log2(dt + 1)).max(1)`.
/// When `causal_temporal` is `true`, future frames (`t_k > t_q`) are masked out.
///
/// Returns `(out: [B, H, N, D] F32, active_density in (0, 1])`.
#[allow(clippy::too_many_arguments)]
pub fn radial_spatiotemporal_attn(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    frames: usize,
    spatial_tokens: usize,
    base_band_width: usize,
    causal_temporal: bool,
) -> ComputeResult<(DenseTensor, f32)> {
    ensure_contiguous!(ctx, q, k, v);
    let (batch, h_q, _h_kv, n, head_dim) = validate_qkv_4d(
        q,
        k,
        v,
        "radial_spatiotemporal_attn expects F32 [B,H,N,D] Q and [B,H_kv,N,D] K/V with H % H_kv == 0",
    )?;
    if frames == 0 || spatial_tokens == 0 || frames.checked_mul(spatial_tokens) != Some(n) {
        return Err(ComputeError::InvalidArgument(
            "radial_spatiotemporal_attn requires frames >= 1, spatial_tokens >= 1, and frames * spatial_tokens == N",
        ));
    }

    let mut out = DenseTensor::allocate(
        ctx,
        &[batch as i64, h_q as i64, n as i64, head_dim as i64],
        ScalarDType::F32,
    )?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            mfcuda::cuda_radial_spatiotemporal_attn(
                ctx,
                q,
                k,
                v,
                frames,
                spatial_tokens,
                base_band_width,
                causal_temporal,
                &mut out,
            )?;
            let density = mfcpu::radial_spatiotemporal_density(
                frames,
                spatial_tokens,
                base_band_width,
                causal_temporal,
            );
            Ok((out, density))
        }
        DomainDispatchMode::NativeCpu => {
            let density = mfcpu::cpu_radial_spatiotemporal_attn(
                ctx.require_cpu_device()?,
                q,
                k,
                v,
                frames,
                spatial_tokens,
                base_band_width,
                causal_temporal,
                &mut out,
            )?;
            Ok((out, density))
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let (oh, density) = radial_spatiotemporal_attn(
                &cpu,
                &q.to_device(ctx, &cpu)?,
                &k.to_device(ctx, &cpu)?,
                &v.to_device(ctx, &cpu)?,
                frames,
                spatial_tokens,
                base_band_width,
                causal_temporal,
            )?;
            Ok((oh.to_device(&cpu, ctx)?, density))
        }
    }
}

/// Deterministic semantic k-means permutation + centroid-routed block-sparse attention.
///
/// Partitions key tokens per `(batch, h_kv)` using strided deterministic initialization and
/// `kmeans_iters` Lloyd iterations, permutes `K`/`V` into contiguous cluster blocks, scores each
/// query against cluster centroids, selects `top_k_clusters` (plus the query's own cluster to
/// guarantee strictly positive softmax normalization), attends over the densified subset, and
/// scatters outputs back to original token order.
///
/// When `top_k_clusters == num_clusters`, output matches exact dense scaled dot-product attention.
/// Returns `(out: [B, H, N, D] F32, active_density in (0, 1])`.
#[allow(clippy::too_many_arguments)]
pub fn svg2_semantic_block_sparse_attn(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    num_clusters: usize,
    top_k_clusters: usize,
    kmeans_iters: usize,
    causal: bool,
) -> ComputeResult<(DenseTensor, f32)> {
    ensure_contiguous!(ctx, q, k, v);
    let (batch, h_q, _h_kv, n, head_dim) = validate_qkv_4d(
        q,
        k,
        v,
        "svg2_semantic_block_sparse_attn expects F32 [B,H,N,D] Q and [B,H_kv,N,D] K/V with H % H_kv == 0",
    )?;
    if num_clusters == 0 || num_clusters > n {
        return Err(ComputeError::InvalidArgument(
            "svg2_semantic_block_sparse_attn requires 1 <= num_clusters <= N",
        ));
    }
    if top_k_clusters == 0 || top_k_clusters > num_clusters {
        return Err(ComputeError::InvalidArgument(
            "svg2_semantic_block_sparse_attn requires 1 <= top_k_clusters <= num_clusters",
        ));
    }

    let mut out = DenseTensor::allocate(
        ctx,
        &[batch as i64, h_q as i64, n as i64, head_dim as i64],
        ScalarDType::F32,
    )?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            let density = mfcuda::cuda_svg2_semantic_block_sparse_attn(
                ctx,
                q,
                k,
                v,
                num_clusters,
                top_k_clusters,
                kmeans_iters,
                causal,
                &mut out,
            )?;
            Ok((out, density))
        }
        DomainDispatchMode::NativeCpu => {
            let density = mfcpu::cpu_svg2_semantic_block_sparse_attn(
                ctx.require_cpu_device()?,
                q,
                k,
                v,
                num_clusters,
                top_k_clusters,
                kmeans_iters,
                causal,
                &mut out,
            )?;
            Ok((out, density))
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let (oh, density) = svg2_semantic_block_sparse_attn(
                &cpu,
                &q.to_device(ctx, &cpu)?,
                &k.to_device(ctx, &cpu)?,
                &v.to_device(ctx, &cpu)?,
                num_clusters,
                top_k_clusters,
                kmeans_iters,
                causal,
            )?;
            Ok((oh.to_device(&cpu, ctx)?, density))
        }
    }
}

/// Outlier-smoothed per-block symmetric INT8 quantized attention.
///
/// 1. Subtracts channel-wise key mean `k_mean[d] = mean_t K[t, d]` (softmax-invariant shift).
/// 2. Quantizes `Q` and `K_smooth` per sequence block of `block_size` tokens into symmetric INT8 (`[-127, 127]`).
/// 3. Computes dequantized integer dot-product logits, online stabilized softmax, and FP32 value aggregation.
pub fn sage_smooth_quant_attn(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    block_size: usize,
    causal: bool,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, q, k, v);
    let (batch, h_q, _h_kv, n, head_dim) = validate_qkv_4d(
        q,
        k,
        v,
        "sage_smooth_quant_attn expects F32 [B,H,N,D] Q and [B,H_kv,N,D] K/V with H % H_kv == 0",
    )?;
    if block_size == 0 {
        return Err(ComputeError::InvalidArgument(
            "sage_smooth_quant_attn requires block_size >= 1",
        ));
    }

    let mut out = DenseTensor::allocate(
        ctx,
        &[batch as i64, h_q as i64, n as i64, head_dim as i64],
        ScalarDType::F32,
    )?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            mfcuda::cuda_sage_smooth_quant_attn(ctx, q, k, v, block_size, causal, &mut out)?;
            Ok(out)
        }
        DomainDispatchMode::NativeCpu => {
            mfcpu::cpu_sage_smooth_quant_attn(
                ctx.require_cpu_device()?,
                q,
                k,
                v,
                block_size,
                causal,
                &mut out,
            )?;
            Ok(out)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let oh = sage_smooth_quant_attn(
                &cpu,
                &q.to_device(ctx, &cpu)?,
                &k.to_device(ctx, &cpu)?,
                &v.to_device(ctx, &cpu)?,
                block_size,
                causal,
            )?;
            oh.to_device(&cpu, ctx)
        }
    }
}

/// Exact log-space Token-and-Duration Transducer (TDT) forward negative log-likelihood loss.
///
/// - `token_logits`: `[B, T, U+1, V]` (F32, finite)
/// - `duration_logits`: `[B, T, U+1, D_dur]` (F32, finite)
/// - `targets`: `[B][U_b]` non-blank target label sequences (`0 <= y < V`, `y != blank_id`)
/// - `input_lengths`: `[B]` valid frame lengths (`1 <= T_b <= T`)
/// - `durations`: `[D_dur]` candidate frame advances (must be non-empty and contain at least one `d > 0`)
/// - `blank_id`: blank symbol index (`< V`)
///
/// Returns batch-mean negative log-likelihood (strictly finite and `>= 0.0`).
#[allow(clippy::too_many_arguments)]
pub fn tdt_transducer_forward_loss(
    ctx: &ComputeContext,
    token_logits: &DenseTensor,
    duration_logits: &DenseTensor,
    targets: &[Vec<u32>],
    input_lengths: &[usize],
    durations: &[usize],
    blank_id: u32,
) -> ComputeResult<f32> {
    ensure_contiguous!(ctx, token_logits, duration_logits);
    require_dense_f32(
        token_logits,
        "tdt_transducer_forward_loss requires dense F32 token_logits",
    )?;
    require_dense_f32(
        duration_logits,
        "tdt_transducer_forward_loss requires dense F32 duration_logits",
    )?;
    if token_logits.rank() != 4 || duration_logits.rank() != 4 {
        return Err(ComputeError::InvalidArgument(
            "tdt_transducer_forward_loss expects 4D [B,T,U+1,V] and [B,T,U+1,D_dur] logits",
        ));
    }

    let td = token_logits.dims();
    let dd = duration_logits.dims();
    let (batch, t_max, u_p1, vocab) = (td[0], td[1], td[2], td[3]);
    let d_dur = dd[3];
    if batch == 0
        || t_max == 0
        || u_p1 == 0
        || vocab == 0
        || d_dur == 0
        || dd[..3] != [batch, t_max, u_p1]
    {
        return Err(ComputeError::InvalidArgument(
            "tdt_transducer_forward_loss shape mismatch or empty dimension",
        ));
    }
    if durations.is_empty() || durations.len() != d_dur {
        return Err(ComputeError::InvalidArgument(
            "tdt_transducer_forward_loss durations length must match duration_logits last dim and be non-empty",
        ));
    }
    if !durations.iter().any(|&d| d > 0) {
        return Err(ComputeError::InvalidArgument(
            "tdt_transducer_forward_loss durations must contain at least one positive duration for blank transitions",
        ));
    }
    if (blank_id as usize) >= vocab {
        return Err(ComputeError::InvalidArgument(
            "tdt_transducer_forward_loss blank_id out of vocab range",
        ));
    }
    if targets.len() != batch || input_lengths.len() != batch {
        return Err(ComputeError::InvalidArgument(
            "tdt_transducer_forward_loss targets/input_lengths batch size mismatch",
        ));
    }
    for bi in 0..batch {
        let t_b = input_lengths[bi];
        if t_b == 0 || t_b > t_max {
            return Err(ComputeError::InvalidArgument(
                "tdt_transducer_forward_loss input_lengths must satisfy 1 <= T_b <= T",
            ));
        }
        if targets[bi].len() + 1 > u_p1 {
            return Err(ComputeError::InvalidArgument(
                "tdt_transducer_forward_loss target length exceeds U+1 axis",
            ));
        }
        for &tok in &targets[bi] {
            if (tok as usize) >= vocab || tok == blank_id {
                return Err(ComputeError::InvalidArgument(
                    "tdt_transducer_forward_loss target label out of range or equals blank_id",
                ));
            }
        }
    }

    let tok_host = token_logits.to_f32_vec(ctx)?;
    let dur_host = duration_logits.to_f32_vec(ctx)?;
    if !tok_host.iter().all(|v| v.is_finite()) || !dur_host.iter().all(|v| v.is_finite()) {
        return Err(ComputeError::InvalidArgument(
            "tdt_transducer_forward_loss received non-finite logits",
        ));
    }

    mfcpu::cpu_tdt_transducer_forward_loss_slice(
        &tok_host,
        &dur_host,
        batch,
        t_max,
        u_p1,
        vocab,
        d_dur,
        targets,
        input_lengths,
        durations,
        blank_id,
    )
}

/// Single-utterance Token-and-Duration Transducer greedy decoding with multi-frame skipping.
///
/// - `token_logits`: `[T, V]` (F32, finite)
/// - `duration_logits`: `[T, D_dur]` (F32, finite)
/// - `durations`: `[D_dur]` candidate frame skips (non-empty, containing at least one `d > 0`)
/// - `blank_id`: blank token index (`< V`)
/// - `max_symbols_per_step`: maximum zero-duration emissions permitted at a single frame (`>= 1`)
///
/// Returns `(emitted_tokens, frame_timestamps, frames_skipped)`.
pub fn tdt_greedy_decode(
    ctx: &ComputeContext,
    token_logits: &DenseTensor,
    duration_logits: &DenseTensor,
    durations: &[usize],
    blank_id: u32,
    max_symbols_per_step: usize,
) -> ComputeResult<(Vec<u32>, Vec<usize>, usize)> {
    ensure_contiguous!(ctx, token_logits, duration_logits);
    require_dense_f32(
        token_logits,
        "tdt_greedy_decode requires dense F32 token_logits",
    )?;
    require_dense_f32(
        duration_logits,
        "tdt_greedy_decode requires dense F32 duration_logits",
    )?;
    if token_logits.rank() != 2 || duration_logits.rank() != 2 {
        return Err(ComputeError::InvalidArgument(
            "tdt_greedy_decode expects 2D [T,V] and [T,D_dur] logits",
        ));
    }
    let td = token_logits.dims();
    let dd = duration_logits.dims();
    let (t_len, vocab) = (td[0], td[1]);
    let d_dur = dd[1];
    if dd[0] != t_len || vocab == 0 || d_dur == 0 || durations.len() != d_dur {
        return Err(ComputeError::InvalidArgument(
            "tdt_greedy_decode shape or durations length mismatch",
        ));
    }
    if !durations.iter().any(|&d| d > 0) {
        return Err(ComputeError::InvalidArgument(
            "tdt_greedy_decode durations must contain at least one positive duration",
        ));
    }
    if (blank_id as usize) >= vocab {
        return Err(ComputeError::InvalidArgument(
            "tdt_greedy_decode blank_id out of vocab range",
        ));
    }
    if max_symbols_per_step == 0 {
        return Err(ComputeError::InvalidArgument(
            "tdt_greedy_decode requires max_symbols_per_step >= 1",
        ));
    }
    if t_len == 0 {
        return Ok((Vec::new(), Vec::new(), 0));
    }

    let tok_host = token_logits.to_f32_vec(ctx)?;
    let dur_host = duration_logits.to_f32_vec(ctx)?;
    if !tok_host.iter().all(|v| v.is_finite()) || !dur_host.iter().all(|v| v.is_finite()) {
        return Err(ComputeError::InvalidArgument(
            "tdt_greedy_decode received non-finite logits",
        ));
    }

    mfcpu::cpu_tdt_greedy_decode_slice(
        &tok_host,
        &dur_host,
        t_len,
        vocab,
        d_dur,
        durations,
        blank_id,
        max_symbols_per_step,
    )
}

/// Orthonormal Type-II DCT action-chunk encoder along the horizon axis `H` of `[B, H, A]`.
///
/// Computes exact orthonormal DCT-II spectral coefficients `coeffs_f32: [B, H, A]` (F32) and
/// quantized integer token bins `tokens_i32 = round(coeffs_f32 * scale): [B, H, A]` (I32).
///
/// Returns `(quantized_tokens_i32, exact_coeffs_f32)`.
pub fn fast_dct_action_encode(
    ctx: &ComputeContext,
    actions: &DenseTensor,
    scale: f32,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, actions);
    require_dense_f32(
        actions,
        "fast_dct_action_encode requires dense F32 actions [B,H,A]",
    )?;
    if actions.rank() != 3 {
        return Err(ComputeError::InvalidArgument(
            "fast_dct_action_encode expects 3D tensor [B,H,A]",
        ));
    }
    let ad = actions.dims();
    let (batch, horizon, action_dim) = (ad[0], ad[1], ad[2]);
    if batch == 0 || horizon == 0 || action_dim == 0 {
        return Err(ComputeError::InvalidArgument(
            "fast_dct_action_encode requires non-empty [B,H,A] dimensions",
        ));
    }
    if !scale.is_finite() || scale <= 0.0 {
        return Err(ComputeError::InvalidArgument(
            "fast_dct_action_encode requires finite scale > 0",
        ));
    }

    let shape = [batch as i64, horizon as i64, action_dim as i64];
    let mut tokens_i32 = DenseTensor::allocate(ctx, &shape, ScalarDType::I32)?;
    let mut coeffs_f32 = DenseTensor::allocate(ctx, &shape, ScalarDType::F32)?;

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            mfcuda::cuda_fast_dct_action_encode(
                ctx,
                actions,
                scale,
                &mut tokens_i32,
                &mut coeffs_f32,
            )?;
            Ok((tokens_i32, coeffs_f32))
        }
        DomainDispatchMode::NativeCpu => {
            mfcpu::cpu_fast_dct_action_encode(
                ctx.require_cpu_device()?,
                actions,
                scale,
                &mut tokens_i32,
                &mut coeffs_f32,
            )?;
            Ok((tokens_i32, coeffs_f32))
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let (th, ch) = fast_dct_action_encode(&cpu, &actions.to_device(ctx, &cpu)?, scale)?;
            Ok((th.to_device(&cpu, ctx)?, ch.to_device(&cpu, ctx)?))
        }
    }
}

/// Dequantization + orthonormal Type-III IDCT action-chunk decoder along the horizon axis `H`.
///
/// Accepts `tokens: [B, H, A]` as either `ScalarDType::I32` (quantized bins) or `ScalarDType::F32`
/// (continuous coefficients; pass `scale = 1.0` for exact unquantized round-trip) and reconstructs
/// `[B, H, A]` (F32).
pub fn fast_dct_action_decode(
    ctx: &ComputeContext,
    tokens: &DenseTensor,
    scale: f32,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, tokens);
    if !tokens.is_dense()
        || !matches!(tokens.dtype(), ScalarDType::I32 | ScalarDType::F32)
    {
        return Err(ComputeError::InvalidArgument(
            "fast_dct_action_decode requires dense I32 or F32 tokens [B,H,A]",
        ));
    }
    if tokens.rank() != 3 {
        return Err(ComputeError::InvalidArgument(
            "fast_dct_action_decode expects 3D tensor [B,H,A]",
        ));
    }
    let td = tokens.dims();
    let (batch, horizon, action_dim) = (td[0], td[1], td[2]);
    if batch == 0 || horizon == 0 || action_dim == 0 {
        return Err(ComputeError::InvalidArgument(
            "fast_dct_action_decode requires non-empty [B,H,A] dimensions",
        ));
    }
    if !scale.is_finite() || scale <= 0.0 {
        return Err(ComputeError::InvalidArgument(
            "fast_dct_action_decode requires finite scale > 0",
        ));
    }

    let shape = [batch as i64, horizon as i64, action_dim as i64];
    let mut out = DenseTensor::allocate(ctx, &shape, ScalarDType::F32)?;

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            mfcuda::cuda_fast_dct_action_decode(ctx, tokens, scale, &mut out)?;
            Ok(out)
        }
        DomainDispatchMode::NativeCpu => {
            mfcpu::cpu_fast_dct_action_decode(ctx.require_cpu_device()?, tokens, scale, &mut out)?;
            Ok(out)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let oh = fast_dct_action_decode(&cpu, &tokens.to_device(ctx, &cpu)?, scale)?;
            oh.to_device(&cpu, ctx)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::sdpa;

    fn pseudo_vec(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / ((1u64 << 31) as f32);
            out.push((u - 0.5) * 2.0);
        }
        out
    }

    fn ref_dense_sdpa_gqa(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        batch: usize,
        h_q: usize,
        h_kv: usize,
        n: usize,
        d: usize,
        causal: bool,
    ) -> Vec<f32> {
        let gqa = h_q / h_kv;
        let scale = 1.0f64 / (d as f64).sqrt();
        let mut out = vec![0.0f32; batch * h_q * n * d];
        for bi in 0..batch {
            for hi in 0..h_q {
                let kv_hi = hi / gqa;
                for qi in 0..n {
                    let k_end = if causal { qi + 1 } else { n };
                    let q_off = ((bi * h_q + hi) * n + qi) * d;
                    let mut scores = Vec::with_capacity(k_end);
                    let mut m_max = f64::NEG_INFINITY;
                    for ki in 0..k_end {
                        let k_off = ((bi * h_kv + kv_hi) * n + ki) * d;
                        let mut dot = 0.0f64;
                        for m in 0..d {
                            dot += (q[q_off + m] as f64) * (k[k_off + m] as f64);
                        }
                        let sc = dot * scale;
                        if sc > m_max {
                            m_max = sc;
                        }
                        scores.push(sc);
                    }
                    let mut l_sum = 0.0f64;
                    let mut acc = vec![0.0f64; d];
                    for (ki, &sc) in scores.iter().enumerate() {
                        let p = (sc - m_max).exp();
                        l_sum += p;
                        let v_off = ((bi * h_kv + kv_hi) * n + ki) * d;
                        for m in 0..d {
                            acc[m] += p * (v[v_off + m] as f64);
                        }
                    }
                    let o_off = ((bi * h_q + hi) * n + qi) * d;
                    for m in 0..d {
                        out[o_off + m] = (acc[m] / l_sum) as f32;
                    }
                }
            }
        }
        out
    }

    #[test]
    fn test_radial_spatiotemporal_attn_dense_match_sparsity_and_causal() {
        let ctx = ComputeContext::cpu(4).unwrap();

        // 1. Exact dense SDPA match when frames == 1 and base_band_width >= spatial_tokens
        let (b, h_q, h_kv, s_hw, d) = (2usize, 4, 2, 12, 16);
        let q_vec = pseudo_vec(b * h_q * s_hw * d, 101);
        let k_vec = pseudo_vec(b * h_kv * s_hw * d, 102);
        let v_vec = pseudo_vec(b * h_kv * s_hw * d, 103);
        let q = DenseTensor::from_f32_slice(&ctx, &[b as i64, h_q as i64, s_hw as i64, d as i64], &q_vec).unwrap();
        let k = DenseTensor::from_f32_slice(&ctx, &[b as i64, h_kv as i64, s_hw as i64, d as i64], &k_vec).unwrap();
        let v = DenseTensor::from_f32_slice(&ctx, &[b as i64, h_kv as i64, s_hw as i64, d as i64], &v_vec).unwrap();

        let (out_dense, density_dense) =
            radial_spatiotemporal_attn(&ctx, &q, &k, &v, 1, s_hw, s_hw, false).unwrap();
        assert!((density_dense - 1.0).abs() < 1e-6);

        let (sdpa_ref, _) = sdpa(&ctx, &q, &k, &v, false).unwrap();
        let got = out_dense.to_f32_vec(&ctx).unwrap();
        let want = sdpa_ref.to_f32_vec(&ctx).unwrap();
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                (g - w).abs() < 1e-5,
                "radial single-frame dense mismatch at {i}: got={g}, want={w}"
            );
        }

        // 2. Multi-frame sparse decay across 8 frames x 16 spatial tokens (non-causal & causal)
        let (frames, sp, d2) = (8usize, 16usize, 8usize);
        let n = frames * sp;
        let q2_v = pseudo_vec(h_q * n * d2, 201);
        let k2_v = pseudo_vec(h_kv * n * d2, 202);
        let v2_v = pseudo_vec(h_kv * n * d2, 203);
        let q2 = DenseTensor::from_f32_slice(&ctx, &[1, h_q as i64, n as i64, d2 as i64], &q2_v).unwrap();
        let k2 = DenseTensor::from_f32_slice(&ctx, &[1, h_kv as i64, n as i64, d2 as i64], &k2_v).unwrap();
        let v2 = DenseTensor::from_f32_slice(&ctx, &[1, h_kv as i64, n as i64, d2 as i64], &v2_v).unwrap();

        let (out_sparse, density_sparse) =
            radial_spatiotemporal_attn(&ctx, &q2, &k2, &v2, frames, sp, 8, false).unwrap();
        assert!(
            density_sparse > 0.0 && density_sparse < 0.6,
            "expected sparse density in (0, 0.6), got {density_sparse}"
        );
        assert!(out_sparse.to_f32_vec(&ctx).unwrap().iter().all(|x| x.is_finite()));

        // Causal temporal masking: perturbing future frames (t >= 1) must NOT alter frame t == 0 output!
        let (out_causal_a, density_causal) =
            radial_spatiotemporal_attn(&ctx, &q2, &k2, &v2, frames, sp, 8, true).unwrap();
        assert!(
            density_causal > 0.0 && density_causal < density_sparse,
            "causal density {density_causal} should be strictly less than non-causal {density_sparse}"
        );

        let mut v2_pert = v2_v.clone();
        for hi in 0..h_kv {
            for t in 1..frames {
                for s in 0..sp {
                    let off = (hi * n + t * sp + s) * d2;
                    for m in 0..d2 {
                        v2_pert[off + m] += 100.0;
                    }
                }
            }
        }
        let v2_p =
            DenseTensor::from_f32_slice(&ctx, &[1, h_kv as i64, n as i64, d2 as i64], &v2_pert)
                .unwrap();
        let (out_causal_b, _) =
            radial_spatiotemporal_attn(&ctx, &q2, &k2, &v2_p, frames, sp, 8, true).unwrap();

        let ca = out_causal_a.to_f32_vec(&ctx).unwrap();
        let cb = out_causal_b.to_f32_vec(&ctx).unwrap();
        for hi in 0..h_q {
            for s in 0..sp {
                let off = (hi * n + s) * d2;
                for m in 0..d2 {
                    assert!(
                        (ca[off + m] - cb[off + m]).abs() < 1e-6,
                        "causal temporal leakage into frame 0 at head={hi}, s={s}, d={m}"
                    );
                }
            }
        }

        // Validation rejections
        assert!(radial_spatiotemporal_attn(&ctx, &q2, &k2, &v2, 0, sp, 4, false).is_err());
        assert!(radial_spatiotemporal_attn(&ctx, &q2, &k2, &v2, frames, sp + 1, 4, false).is_err());
    }

    #[test]
    fn test_svg2_semantic_block_sparse_attn_exact_match_and_sparsity() {
        let ctx = ComputeContext::cpu(4).unwrap();
        let (b, h_q, h_kv, n, d) = (2usize, 4, 2, 32, 16);
        let q_vec = pseudo_vec(b * h_q * n * d, 301);
        let k_vec = pseudo_vec(b * h_kv * n * d, 302);
        let v_vec = pseudo_vec(b * h_kv * n * d, 303);
        let q = DenseTensor::from_f32_slice(&ctx, &[b as i64, h_q as i64, n as i64, d as i64], &q_vec).unwrap();
        let k = DenseTensor::from_f32_slice(&ctx, &[b as i64, h_kv as i64, n as i64, d as i64], &k_vec).unwrap();
        let v = DenseTensor::from_f32_slice(&ctx, &[b as i64, h_kv as i64, n as i64, d as i64], &v_vec).unwrap();

        // 1. Exact dense SDPA match when top_k_clusters == num_clusters (both non-causal and causal)
        for &causal in &[false, true] {
            let (out, density) =
                svg2_semantic_block_sparse_attn(&ctx, &q, &k, &v, 8, 8, 4, causal).unwrap();
            let got = out.to_f32_vec(&ctx).unwrap();
            let want = ref_dense_sdpa_gqa(&q_vec, &k_vec, &v_vec, b, h_q, h_kv, n, d, causal);
            for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                assert!(
                    (g - w).abs() < 1e-5,
                    "svg2 dense match (causal={causal}) failed at {i}: got={g}, want={w}"
                );
            }
            if !causal {
                assert!((density - 1.0).abs() < 1e-6);
            } else {
                let expected = ((n + 1) as f32) / ((2 * n) as f32);
                assert!((density - expected).abs() < 1e-5);
            }
        }

        // 2. Sparse regime: top_k_clusters < num_clusters -> active_density < 0.5
        let (out_sparse, density_sparse) =
            svg2_semantic_block_sparse_attn(&ctx, &q, &k, &v, 8, 2, 4, false).unwrap();
        assert!(
            density_sparse > 0.0 && density_sparse < 0.5,
            "expected svg2 sparse density in (0, 0.5), got {density_sparse}"
        );
        assert!(out_sparse.to_f32_vec(&ctx).unwrap().iter().all(|x| x.is_finite()));

        // Determinism check
        let (out_sparse_2, density_sparse_2) =
            svg2_semantic_block_sparse_attn(&ctx, &q, &k, &v, 8, 2, 4, false).unwrap();
        assert_eq!(density_sparse, density_sparse_2);
        assert_eq!(
            out_sparse.to_f32_vec(&ctx).unwrap(),
            out_sparse_2.to_f32_vec(&ctx).unwrap()
        );

        // Validation rejections
        assert!(svg2_semantic_block_sparse_attn(&ctx, &q, &k, &v, 0, 1, 4, false).is_err());
        assert!(svg2_semantic_block_sparse_attn(&ctx, &q, &k, &v, n + 1, 1, 4, false).is_err());
        assert!(svg2_semantic_block_sparse_attn(&ctx, &q, &k, &v, 8, 0, 4, false).is_err());
        assert!(svg2_semantic_block_sparse_attn(&ctx, &q, &k, &v, 8, 9, 4, false).is_err());
    }

    #[test]
    fn test_sage_smooth_quant_attn_outlier_invariance_and_accuracy() {
        let ctx = ComputeContext::cpu(4).unwrap();
        let (b, h_q, h_kv, n, d) = (2usize, 4, 2, 32, 32);
        let q_vec = pseudo_vec(b * h_q * n * d, 401);
        let k_clean = pseudo_vec(b * h_kv * n * d, 402);
        let v_vec = pseudo_vec(b * h_kv * n * d, 403);

        // Add extreme +500.0 channel outliers to selected key channels
        let mut k_outlier = k_clean.clone();
        for bi in 0..b {
            for hi in 0..h_kv {
                for t in 0..n {
                    let off = ((bi * h_kv + hi) * n + t) * d;
                    k_outlier[off] += 500.0;
                    k_outlier[off + 3] -= 500.0;
                    k_outlier[off + 7] += 500.0;
                }
            }
        }

        let q = DenseTensor::from_f32_slice(&ctx, &[b as i64, h_q as i64, n as i64, d as i64], &q_vec).unwrap();
        let kc = DenseTensor::from_f32_slice(&ctx, &[b as i64, h_kv as i64, n as i64, d as i64], &k_clean).unwrap();
        let ko = DenseTensor::from_f32_slice(&ctx, &[b as i64, h_kv as i64, n as i64, d as i64], &k_outlier).unwrap();
        let v = DenseTensor::from_f32_slice(&ctx, &[b as i64, h_kv as i64, n as i64, d as i64], &v_vec).unwrap();

        for &causal in &[false, true] {
            let out_clean = sage_smooth_quant_attn(&ctx, &q, &kc, &v, 16, causal).unwrap();
            let out_outlier = sage_smooth_quant_attn(&ctx, &q, &ko, &v, 16, causal).unwrap();
            let ref_fp32 = ref_dense_sdpa_gqa(&q_vec, &k_clean, &v_vec, b, h_q, h_kv, n, d, causal);

            let oc = out_clean.to_f32_vec(&ctx).unwrap();
            let oo = out_outlier.to_f32_vec(&ctx).unwrap();

            let mut shift_diff_max = 0.0f32;
            let mut mse_outlier = 0.0f64;
            for i in 0..oc.len() {
                shift_diff_max = shift_diff_max.max((oc[i] - oo[i]).abs());
                let diff = (oo[i] as f64) - (ref_fp32[i] as f64);
                mse_outlier += diff * diff;
            }
            mse_outlier /= oc.len() as f64;

            assert!(
                shift_diff_max < 1e-2,
                "sage shift invariance violated (causal={causal}): max_diff={shift_diff_max}"
            );
            assert!(
                mse_outlier < 2e-2,
                "sage MSE under +500.0 outliers too high (causal={causal}): mse={mse_outlier}"
            );
        }

        // Validation rejection
        assert!(sage_smooth_quant_attn(&ctx, &q, &kc, &v, 0, false).is_err());
    }

    #[test]
    fn test_tdt_transducer_forward_loss_bruteforce_prob_sum_and_greedy_skip() {
        let ctx = ComputeContext::cpu(4).unwrap();
        let durations = [0usize, 1, 2];
        let blank_id = 0u32;

        // 1. Exhaustive brute-force path enumeration on (T=2, U=1, V=2, dur=[0,1,2])
        let (b, t, u_p1, v, d_dur) = (1usize, 2usize, 2usize, 2usize, 3usize);
        let tok_logits_v = vec![
            // t=0, u=0..1
            0.3f32, -0.4, -0.2, 0.7,
            // t=1, u=0..1
            0.5, -0.1, 0.8, -0.6,
        ];
        let dur_logits_v = vec![
            // t=0, u=0..1
            -0.3f32, 0.4, 0.2, 0.1, -0.5, 0.6,
            // t=1, u=0..1
            0.2, 0.9, -0.4, -0.2, 0.3, 0.5,
        ];
        let tok_t = DenseTensor::from_f32_slice(
            &ctx,
            &[b as i64, t as i64, u_p1 as i64, v as i64],
            &tok_logits_v,
        )
        .unwrap();
        let dur_t = DenseTensor::from_f32_slice(
            &ctx,
            &[b as i64, t as i64, u_p1 as i64, d_dur as i64],
            &dur_logits_v,
        )
        .unwrap();

        let loss = tdt_transducer_forward_loss(
            &ctx,
            &tok_t,
            &dur_t,
            &[vec![1u32]],
            &[2usize],
            &durations,
            blank_id,
        )
        .unwrap();
        assert!(loss.is_finite() && loss >= 0.0);

        let softmax = |xs: &[f32]| -> Vec<f64> {
            let m = xs.iter().fold(f64::NEG_INFINITY, |acc, &x| acc.max(x as f64));
            let exps: Vec<f64> = xs.iter().map(|&x| ((x as f64) - m).exp()).collect();
            let s: f64 = exps.iter().sum();
            exps.into_iter().map(|e| e / s).collect()
        };
        let pt = |ti: usize, ui: usize, sym: usize| -> f64 {
            let off = (ti * u_p1 + ui) * v;
            softmax(&tok_logits_v[off..off + v])[sym]
        };
        let pd = |ti: usize, ui: usize, di: usize| -> f64 {
            let off = (ti * u_p1 + ui) * d_dur;
            softmax(&dur_logits_v[off..off + d_dur])[di]
        };

        // All 6 valid paths from (0,0) to (2,1) for T=2, U=1, dur=[0,1,2]:
        let p1 = pt(0, 0, 1) * pd(0, 0, 0) * pt(0, 1, 0) * pd(0, 1, 2); // (0,0)->(0,1)->(2,1)
        let p2 = pt(0, 0, 1) * pd(0, 0, 0) * pt(0, 1, 0) * pd(0, 1, 1) * pt(1, 1, 0) * pd(1, 1, 1);
        let p3 = pt(0, 0, 1) * pd(0, 0, 1) * pt(1, 1, 0) * pd(1, 1, 1); // (0,0)->(1,1)->(2,1)
        let p4 = pt(0, 0, 1) * pd(0, 0, 2); // (0,0)->(2,1)
        let p5 = pt(0, 0, 0) * pd(0, 0, 1) * pt(1, 0, 1) * pd(1, 0, 0) * pt(1, 1, 0) * pd(1, 1, 1);
        let p6 = pt(0, 0, 0) * pd(0, 0, 1) * pt(1, 0, 1) * pd(1, 0, 1); // (0,0)->(1,0)->(2,1)
        let p_brute = p1 + p2 + p3 + p4 + p5 + p6;
        let p_dp = (-(loss as f64)).exp();
        assert!(
            (p_dp - p_brute).abs() < 1e-5,
            "TDT brute-force mismatch: p_dp={p_dp}, p_brute={p_brute}"
        );

        // 2. Exact analytical probability sum == 1.0 on (T=2, U=1, V=2, dur=[0,1,2])
        // Construct normalized valid lattice where all mass at u=0 emits token 1 (split across d=0,1,2)
        // and all mass at u=1 transitions to (2,1) via blank (d=1,2 at t=0 and d=1 at t=1).
        let big = 40.0f32;
        let tok_norm = vec![
            // t=0: u=0 must emit tok=1; u=1 must emit blank=0
            -big, big, big, -big,
            // t=1: u=0 unused; u=1 must emit blank=0
            big, -big, big, -big,
        ];
        let dur_norm = vec![
            // t=0: u=0 uses all 3 durations [0,1,2] arbitrarily; u=1 uses d in {1,2}
            0.2f32, 0.7, -0.3, -big, 0.4, -0.1,
            // t=1: u=0 unused; u=1 uses d=1 only (no overshoot past T=2)
            -big, big, -big, -big, big, -big,
        ];
        let tok_nt = DenseTensor::from_f32_slice(&ctx, &[1, 2, 2, 2], &tok_norm).unwrap();
        let dur_nt = DenseTensor::from_f32_slice(&ctx, &[1, 2, 2, 3], &dur_norm).unwrap();
        let loss_one = tdt_transducer_forward_loss(
            &ctx,
            &tok_nt,
            &dur_nt,
            &[vec![1u32]],
            &[2usize],
            &durations,
            blank_id,
        )
        .unwrap();
        let prob_sum = (-(loss_one as f64)).exp();
        assert!(
            (prob_sum - 1.0).abs() < 1e-5,
            "TDT analytical probability sum expected 1.0, got {prob_sum} (loss={loss_one})"
        );

        // 2b. Exhaustive sequence-partition sum == 1.0 across all valid outputs y in {[], [1], [1,1]}
        //     for T=2, V=2, dur=[0,1,2] with non-degenerate stochastic token & duration probabilities
        let part_tok = vec![
            // t=0: u=0..2 (same arbitrary token dist across u: 0.4 vs -0.2)
            0.4f32, -0.2, 0.4, -0.2, 0.4, -0.2,
            // t=1: u=0..2 (arbitrary token dist: -0.3 vs 0.6)
            -0.3, 0.6, -0.3, 0.6, -0.3, 0.6,
        ];
        let part_dur = vec![
            // t=0: d=0 disabled, d in {1,2} split arbitrarily (0.5 vs -0.1)
            -big, 0.5, -0.1, -big, 0.5, -0.1, -big, 0.5, -0.1,
            // t=1: d=1 only (no overshoot past T=2)
            -big, big, -big, -big, big, -big, -big, big, -big,
        ];
        let p_tok_t = DenseTensor::from_f32_slice(&ctx, &[1, 2, 3, 2], &part_tok).unwrap();
        let p_dur_t = DenseTensor::from_f32_slice(&ctx, &[1, 2, 3, 3], &part_dur).unwrap();
        let mut partition_prob = 0.0f64;
        for seq in [vec![], vec![1u32], vec![1u32, 1u32]] {
            let l_seq = tdt_transducer_forward_loss(
                &ctx,
                &p_tok_t,
                &p_dur_t,
                &[seq],
                &[2usize],
                &durations,
                blank_id,
            )
            .unwrap();
            partition_prob += (-(l_seq as f64)).exp();
        }
        assert!(
            (partition_prob - 1.0).abs() < 1e-5,
            "TDT exhaustive sequence partition sum expected 1.0, got {partition_prob}"
        );

        // 3. TDT greedy decode with multi-frame duration skipping
        // T=6, V=3 (blank=0, tok=1, tok=2), durations=[0,1,2,3]
        let g_tok = vec![
            0.0f32, 5.0, 0.0, // t=0: emit 1, dur=3 -> skips frames 1,2 (2 skipped)
            0.0, 0.0, 5.0,    // t=1: skipped!
            0.0, 0.0, 5.0,    // t=2: skipped!
            5.0, 0.0, 0.0,    // t=3: blank, dur=2 -> skips frame 4 (1 skipped)
            0.0, 5.0, 0.0,    // t=4: skipped!
            0.0, 0.0, 5.0,    // t=5: emit 2, dur=1 -> t=6 done
        ];
        let g_dur = vec![
            0.0f32, 0.0, 0.0, 5.0, // t=0 -> d=3
            0.0, 5.0, 0.0, 0.0,    // t=1
            0.0, 5.0, 0.0, 0.0,    // t=2
            0.0, 0.0, 5.0, 0.0,    // t=3 -> d=2
            0.0, 5.0, 0.0, 0.0,    // t=4
            0.0, 5.0, 0.0, 0.0,    // t=5 -> d=1
        ];
        let g_tok_t = DenseTensor::from_f32_slice(&ctx, &[6, 3], &g_tok).unwrap();
        let g_dur_t = DenseTensor::from_f32_slice(&ctx, &[6, 4], &g_dur).unwrap();
        let (emitted, stamps, skipped) =
            tdt_greedy_decode(&ctx, &g_tok_t, &g_dur_t, &[0, 1, 2, 3], 0, 4).unwrap();
        assert_eq!(emitted, vec![1u32, 2u32]);
        assert_eq!(stamps, vec![0usize, 5usize]);
        assert_eq!(skipped, 3usize);

        // 4. Validation rejections: empty durations, invalid blank_id, out-of-range targets, non-finite logits
        assert!(tdt_transducer_forward_loss(&ctx, &tok_t, &dur_t, &[vec![1]], &[2], &[], 0).is_err());
        assert!(tdt_transducer_forward_loss(&ctx, &tok_t, &dur_t, &[vec![1]], &[2], &durations, 2).is_err());
        assert!(tdt_transducer_forward_loss(&ctx, &tok_t, &dur_t, &[vec![2]], &[2], &durations, 0).is_err());
        assert!(tdt_transducer_forward_loss(&ctx, &tok_t, &dur_t, &[vec![0]], &[2], &durations, 0).is_err());
        let mut bad_tok = tok_logits_v.clone();
        bad_tok[0] = f32::NAN;
        let bad_tok_t = DenseTensor::from_f32_slice(&ctx, &[1, 2, 2, 2], &bad_tok).unwrap();
        assert!(tdt_transducer_forward_loss(
            &ctx,
            &bad_tok_t,
            &dur_t,
            &[vec![1]],
            &[2],
            &durations,
            0
        )
        .is_err());
    }

    #[test]
    fn test_fast_dct_action_codec_orthonormal_and_quantized_roundtrip() {
        let ctx = ComputeContext::cpu(4).unwrap();
        let (b, h, a) = (2usize, 16usize, 7usize);

        // 1. General multi-frequency trajectory chunk [2, 16, 7]: exact orthonormal IDCT(DCT(x)) == x
        //    and Parseval-bounded quantized RMS error <= 0.5 / scale.
        let mut actions_vec = vec![0.0f32; b * h * a];
        for bi in 0..b {
            for hi in 0..h {
                let phase = (hi as f32) / (h as f32) * std::f32::consts::TAU;
                for ai in 0..a {
                    let freq = 1.0 + 0.25 * (ai as f32);
                    let offset = (bi as f32) * 0.7 + (ai as f32) * 0.15;
                    actions_vec[(bi * h + hi) * a + ai] =
                        (phase * freq + offset).sin() + 0.3 * (phase * 0.5 + offset).cos();
                }
            }
        }
        let actions =
            DenseTensor::from_f32_slice(&ctx, &[b as i64, h as i64, a as i64], &actions_vec)
                .unwrap();

        let scale = 100.0f32;
        let (tokens_i32, coeffs_f32) = fast_dct_action_encode(&ctx, &actions, scale).unwrap();
        assert_eq!(tokens_i32.dtype(), ScalarDType::I32);
        assert_eq!(coeffs_f32.dtype(), ScalarDType::F32);
        assert_eq!(&tokens_i32.dims()[..3], &[b, h, a]);
        assert_eq!(&coeffs_f32.dims()[..3], &[b, h, a]);

        // Exact orthonormal IDCT(DCT(x)) == x on unquantized F32 coeffs (scale = 1.0)
        let recon_exact = fast_dct_action_decode(&ctx, &coeffs_f32, 1.0).unwrap();
        let recon_exact_v = recon_exact.to_f32_vec(&ctx).unwrap();
        let mut max_exact_err = 0.0f32;
        for (&got, &want) in recon_exact_v.iter().zip(actions_vec.iter()) {
            max_exact_err = max_exact_err.max((got - want).abs());
        }
        assert!(
            max_exact_err < 1e-5,
            "orthonormal IDCT(DCT(x)) error too high: max_abs_err={max_exact_err}"
        );

        // Quantized I32 round-trip: exact Parseval RMS bound (< 0.5 / scale) and coefficient-space bound (<= 0.5 / scale)
        let recon_quant = fast_dct_action_decode(&ctx, &tokens_i32, scale).unwrap();
        let recon_quant_v = recon_quant.to_f32_vec(&ctx).unwrap();
        let mut mse = 0.0f64;
        for (&got, &want) in recon_quant_v.iter().zip(actions_vec.iter()) {
            let err = (got as f64) - (want as f64);
            mse += err * err;
        }
        let rms_err = (mse / (actions_vec.len() as f64)).sqrt() as f32;
        assert!(
            rms_err < 0.5 / scale,
            "quantized round-trip RMS error too high: rms={rms_err}, bound={}",
            0.5 / scale
        );

        // 2. Smooth low-frequency robot action chunk [2, 16, 7]: max_abs_err strictly < 0.5 / scale
        let mut smooth_vec = vec![0.0f32; b * h * a];
        for bi in 0..b {
            for hi in 0..h {
                let u = ((hi as f32) + 0.5) / (h as f32) * std::f32::consts::PI;
                for ai in 0..a {
                    let c0 = 0.4 * ((bi as f32) + 0.5) - 0.1 * (ai as f32);
                    let c1 = 0.8 + 0.1 * (ai as f32);
                    let c2 = -0.35 + 0.05 * (bi as f32);
                    smooth_vec[(bi * h + hi) * a + ai] = c0 + c1 * u.cos() + c2 * (2.0 * u).cos();
                }
            }
        }
        let smooth_t =
            DenseTensor::from_f32_slice(&ctx, &[b as i64, h as i64, a as i64], &smooth_vec)
                .unwrap();
        let (smooth_tok, smooth_coeffs) = fast_dct_action_encode(&ctx, &smooth_t, scale).unwrap();
        let smooth_exact = fast_dct_action_decode(&ctx, &smooth_coeffs, 1.0)
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();
        for (&got, &want) in smooth_exact.iter().zip(smooth_vec.iter()) {
            assert!((got - want).abs() < 1e-5);
        }
        let smooth_recon = fast_dct_action_decode(&ctx, &smooth_tok, scale)
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();
        let mut smooth_max_err = 0.0f32;
        for (&got, &want) in smooth_recon.iter().zip(smooth_vec.iter()) {
            smooth_max_err = smooth_max_err.max((got - want).abs());
        }
        assert!(
            smooth_max_err < 0.5 / scale,
            "smooth robot chunk quantized max_abs_err too high: max={smooth_max_err}, bound={}",
            0.5 / scale
        );

        // 3. Validation rejections
        assert!(fast_dct_action_encode(&ctx, &actions, 0.0).is_err());
        assert!(fast_dct_action_encode(&ctx, &actions, -1.0).is_err());
        assert!(fast_dct_action_encode(&ctx, &actions, f32::NAN).is_err());
        assert!(fast_dct_action_decode(&ctx, &tokens_i32, 0.0).is_err());
    }

    #[test]
    fn test_multimodal_frontier_cuda_symbols_present() {
        let src = crate::kernels::multimodal_frontier_cuda::MULTIMODAL_FRONTIER_CUDA_SRC;
        for sym in [
            "synop_radial_spatiotemporal_attn",
            "synop_svg2_kmeans_cluster",
            "synop_svg2_block_sparse_attn",
            "synop_sage_k_mean",
            "synop_sage_quant_blocks",
            "synop_sage_smooth_quant_attn",
            "synop_fast_dct_ii",
            "synop_fast_idct_iii",
        ] {
            assert!(
                src.contains(sym),
                "missing CUDA NVRTC entry symbol `{sym}` in multimodal_frontier.cu"
            );
        }
    }
}
