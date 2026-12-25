//! Layer 1 Public Production Serving Attention Primitives (CPU + Fused CUDA NVRTC):
//! - [`paged_kv_scatter`]: Scatters new K/V tokens directly into physical KV pages (F32 / INT8 / FP8_E4M3FN)
//! - [`paged_attention_splitk`]: Non-contiguous PagedAttention + FlashDecoding Split-K exact LSE reduction
//!   with GQA, sliding window, Gemma logit soft-capping, and on-the-fly INT8/FP8 KV dequantization
//! - [`flash_attn_varlen`]: Zero-padding ragged `cu_seqlens_q`/`cu_seqlens_k` FlashAttention for
//!   Continuous Batching, Mixed Chunked Prefill+Decode, and H-Net dynamic chunks
//! - [`cascade_merge_lse`]: Exact 2-stage FlashAttention-2 Shared-Prefix / Cascade LSE merge
//! - [`absorbed_mla_paged_attention`]: DeepSeek Absorbed MLA directly over compressed `c_KV` pages

use synop_dtype::ScalarDType;

use crate::backend::{resolve_dispatch_mode, DomainDispatchMode};
use crate::kernels::{serving_attn_cpu as scpu, serving_attn_cuda as scuda};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

/// Storage precision of physical paged KV-cache blocks for [`paged_kv_scatter`] and
/// [`paged_attention_splitk`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KvCacheStorageMode {
    F32,
    /// Symmetric per-(page, offset, head) INT8 quantization (`k_cache`/`v_cache` as `I8`/`U8`, scales as `F32`).
    Int8PerToken,
    /// OCP FP8 E4M3FN per-(page, offset, head) quantization (`k_cache`/`v_cache` as `F8E4M3FN`/`U8`, scales as `F32`).
    Fp8E4M3PerToken,
}

/// Parameters for [`paged_attention_splitk`].
#[derive(Clone, Copy, Debug)]
pub struct PagedAttentionParams {
    pub scale: f32,
    /// Number of Split-K partitions for FlashDecoding parallel reduction (`1` = single-pass, `>1` = Split-K).
    pub num_splits: usize,
    pub kv_mode: KvCacheStorageMode,
    pub sliding_window: Option<usize>,
    /// Number of initial sink tokens (`0..num_sink_tokens`) permanently kept visible alongside `sliding_window`
    /// (StreamingLLM / PagedAttentionSink: attends iff `t < num_sink_tokens || t >= ctx_len - window`).
    pub num_sink_tokens: usize,
    pub logit_softcap: Option<f32>,
}

impl PagedAttentionParams {
    pub fn default_for_head_dim(head_dim: usize) -> Self {
        Self {
            scale: 1.0f32 / (head_dim.max(1) as f32).sqrt(),
            num_splits: 1,
            kv_mode: KvCacheStorageMode::F32,
            sliding_window: None,
            num_sink_tokens: 0,
            logit_softcap: None,
        }
    }
}

/// Parameters for [`flash_attn_varlen`].
#[derive(Clone, Copy, Debug)]
pub struct VarlenFlashAttnParams {
    pub scale: f32,
    pub is_causal: bool,
    pub sliding_window: Option<usize>,
    pub logit_softcap: Option<f32>,
}

impl VarlenFlashAttnParams {
    pub fn causal(head_dim: usize) -> Self {
        Self {
            scale: 1.0f32 / (head_dim.max(1) as f32).sqrt(),
            is_causal: true,
            sliding_window: None,
            logit_softcap: None,
        }
    }

    pub fn bidirectional(head_dim: usize) -> Self {
        Self {
            scale: 1.0f32 / (head_dim.max(1) as f32).sqrt(),
            is_causal: false,
            sliding_window: None,
            logit_softcap: None,
        }
    }
}

/// Helper: constructs an `I32` 1D or 2D `DenseTensor` from host `&[i32]` (for `block_tables`,
/// `context_lens`, `slot_mapping`, `cu_seqlens_*`).
pub fn i32_tensor_from_slice(
    ctx: &ComputeContext,
    shape: &[i64],
    data: &[i32],
) -> ComputeResult<DenseTensor> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    DenseTensor::from_raw_bytes(
        ctx,
        shape,
        synop_dtype::StorageFormat::Dense(ScalarDType::I32),
        &bytes,
    )
}

/// Scatters new K/V tokens `[num_tokens, H_kv, D]` directly into physical KV pages
/// `[num_blocks, block_size, H_kv, D]` via `slot_mapping[num_tokens]`, with optional
/// on-the-fly INT8 or FP8 E4M3FN quantization.
#[allow(clippy::too_many_arguments)]
pub fn paged_kv_scatter(
    ctx: &ComputeContext,
    k_new: &DenseTensor,
    v_new: &DenseTensor,
    slot_mapping: &DenseTensor,
    k_cache: &mut DenseTensor,
    v_cache: &mut DenseTensor,
    k_scales: Option<&mut DenseTensor>,
    v_scales: Option<&mut DenseTensor>,
    mode: KvCacheStorageMode,
) -> ComputeResult<()> {
    ensure_contiguous!(ctx, k_new, v_new, slot_mapping);
    ensure_contiguous_mut!(k_cache, v_cache);
    ensure_contiguous_opt_mut!(k_scales, v_scales);
    if k_new.rank() != 3 || v_new.rank() != 3 || k_cache.rank() != 4 || v_cache.rank() != 4 {
        return Err(ComputeError::InvalidArgument(
            "paged_kv_scatter expects k/v_new [N,H_kv,D] and k/v_cache [B_phys,blk,H_kv,D]",
        ));
    }
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => scpu::cpu_paged_kv_scatter(
            ctx.require_cpu_device()?,
            k_new,
            v_new,
            slot_mapping,
            k_cache,
            v_cache,
            k_scales,
            v_scales,
            mode,
        ),
        DomainDispatchMode::NativeCuda => scuda::cuda_paged_kv_scatter(
            ctx,
            k_new,
            v_new,
            slot_mapping,
            k_cache,
            v_cache,
            k_scales,
            v_scales,
            mode,
        ),
        DomainDispatchMode::HostBridged => Err(ComputeError::InvalidArgument(
            "unsupported device for paged_kv_scatter",
        )),
    }
}

/// Non-contiguous PagedAttention + FlashDecoding Split-K with exact FP32 online-softmax & LSE merge,
/// supporting GQA, sliding window, Gemma soft-capping, and on-the-fly INT8/FP8 KV dequantization.
/// Returns `(out: [B, H_q, D], lse: [B, H_q])`.
#[allow(clippy::too_many_arguments)]
pub fn paged_attention_splitk(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k_cache: &DenseTensor,
    v_cache: &DenseTensor,
    k_scales: Option<&DenseTensor>,
    v_scales: Option<&DenseTensor>,
    block_tables: &DenseTensor,
    context_lens: &DenseTensor,
    params: &PagedAttentionParams,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, q, k_cache, v_cache, block_tables, context_lens);
    ensure_contiguous_opt!(ctx, k_scales, v_scales);
    if q.rank() != 3 || k_cache.rank() != 4 || v_cache.rank() != 4 || block_tables.rank() != 2 {
        return Err(ComputeError::InvalidArgument(
            "paged_attention_splitk shape mismatch",
        ));
    }
    let qd = q.dims();
    let (b, h_q, head_dim) = (qd[0], qd[1], qd[2]);
    let h_kv = k_cache.dims()[2];
    if head_dim == 0 || head_dim > 256 || h_kv == 0 || h_q % h_kv != 0 {
        return Err(ComputeError::InvalidArgument(
            "paged_attention_splitk requires 1 <= head_dim <= 256 and h_q % h_kv == 0",
        ));
    }
    let mut out = DenseTensor::allocate(ctx, &[b as i64, h_q as i64, head_dim as i64], ScalarDType::F32)?;
    let mut lse = DenseTensor::allocate(ctx, &[b as i64, h_q as i64], ScalarDType::F32)?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => scpu::cpu_paged_attn_splitk(
            ctx.require_cpu_device()?,
            q,
            k_cache,
            v_cache,
            k_scales,
            v_scales,
            block_tables,
            context_lens,
            params,
            &mut out,
            &mut lse,
        )?,
        DomainDispatchMode::NativeCuda => scuda::cuda_paged_attn_splitk(
            ctx,
            q,
            k_cache,
            v_cache,
            k_scales,
            v_scales,
            block_tables,
            context_lens,
            params,
            &mut out,
            &mut lse,
        )?,
        DomainDispatchMode::HostBridged => {
            return Err(ComputeError::InvalidArgument(
                "unsupported device for paged_attention_splitk",
            ))
        }
    }
    Ok((out, lse))
}

/// Zero-padding Ragged / Varlen FlashAttention (`q[total_q, H_q, D]`, `k/v[total_k, H_kv, D]`,
/// `cu_seqlens_q[B+1]`, `cu_seqlens_k[B+1]`). Returns `(out: [total_q, H_q, D], lse: [total_q, H_q])`.
pub fn flash_attn_varlen(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    cu_seqlens_q: &DenseTensor,
    cu_seqlens_k: &DenseTensor,
    params: &VarlenFlashAttnParams,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, q, k, v, cu_seqlens_q, cu_seqlens_k);
    if q.rank() != 3 || k.rank() != 3 || v.rank() != 3 {
        return Err(ComputeError::InvalidArgument(
            "flash_attn_varlen expects 3D packed ragged [total_tok, H, D] tensors",
        ));
    }
    let qd = q.dims();
    let (total_q, h_q, head_dim) = (qd[0], qd[1], qd[2]);
    let h_kv = k.dims()[1];
    if head_dim == 0 || head_dim > 256 || h_kv == 0 || h_q % h_kv != 0 {
        return Err(ComputeError::InvalidArgument(
            "flash_attn_varlen requires 1 <= head_dim <= 256 and h_q % h_kv == 0",
        ));
    }
    let mut out = DenseTensor::allocate(
        ctx,
        &[total_q as i64, h_q as i64, head_dim as i64],
        ScalarDType::F32,
    )?;
    let mut lse = DenseTensor::allocate(ctx, &[total_q as i64, h_q as i64], ScalarDType::F32)?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => scpu::cpu_flash_attn_varlen(
            ctx.require_cpu_device()?,
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            params,
            &mut out,
            &mut lse,
        )?,
        DomainDispatchMode::NativeCuda => scuda::cuda_flash_attn_varlen(
            ctx,
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            params,
            &mut out,
            &mut lse,
        )?,
        DomainDispatchMode::HostBridged => {
            return Err(ComputeError::InvalidArgument(
                "unsupported device for flash_attn_varlen",
            ))
        }
    }
    Ok((out, lse))
}

/// Exact FlashAttention-2 Cascade / Shared-Prefix 2-stage LSE merge:
/// combines `(o1, lse1)` + `(o2, lse2)` into exact `(o_merged, lse_merged)`.
pub fn cascade_merge_lse(
    ctx: &ComputeContext,
    o1: &DenseTensor,
    lse1: &DenseTensor,
    o2: &DenseTensor,
    lse2: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, o1, lse1, o2, lse2);
    if o1.numel() != o2.numel() || lse1.numel() != lse2.numel() {
        return Err(ComputeError::InvalidArgument(
            "cascade_merge_lse shape mismatch between stage 1 and stage 2",
        ));
    }
    let orig_dtype = o1.dtype();
    let o_shape: Vec<i64> = o1.dims()[..o1.rank()].iter().map(|&d| d as i64).collect();
    let l_shape: Vec<i64> = lse1.dims()[..lse1.rank()].iter().map(|&d| d as i64).collect();
    let (o1_f32, o2_f32);
    let (o1_ref, o2_ref) = if orig_dtype != ScalarDType::F32 {
        o1_f32 = o1.cast(ctx, ScalarDType::F32)?;
        o2_f32 = o2.cast(ctx, ScalarDType::F32)?;
        (&o1_f32, &o2_f32)
    } else {
        (o1, o2)
    };
    let mut o_out = DenseTensor::allocate(ctx, &o_shape, ScalarDType::F32)?;
    let mut l_out = DenseTensor::allocate(ctx, &l_shape, ScalarDType::F32)?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => scpu::cpu_cascade_merge_lse(
            ctx.require_cpu_device()?,
            o1_ref,
            lse1,
            o2_ref,
            lse2,
            &mut o_out,
            &mut l_out,
        )?,
        DomainDispatchMode::NativeCuda => {
            scuda::cuda_cascade_merge_lse(ctx, o1_ref, lse1, o2_ref, lse2, &mut o_out, &mut l_out)?
        }
        DomainDispatchMode::HostBridged => {
            return Err(ComputeError::InvalidArgument(
                "unsupported device for cascade_merge_lse",
            ))
        }
    }
    let o_final = if orig_dtype != ScalarDType::F32 {
        o_out.cast(ctx, orig_dtype)?
    } else {
        o_out
    };
    Ok((o_final, l_out))
}

/// DeepSeek Absorbed MLA PagedAttention over compressed latent pages
/// `c_kv_cache[num_blocks, block_size, kv_lora_rank]` (`kv_lora_rank <= 512`).
/// Returns `(out_latent: [B, H, kv_lora_rank], lse: [B, H])`.
pub fn absorbed_mla_paged_attention(
    ctx: &ComputeContext,
    q_absorbed: &DenseTensor,
    c_kv_cache: &DenseTensor,
    block_tables: &DenseTensor,
    context_lens: &DenseTensor,
    scale: f32,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, q_absorbed, c_kv_cache, block_tables, context_lens);
    if q_absorbed.rank() != 3 || c_kv_cache.rank() != 3 || block_tables.rank() != 2 {
        return Err(ComputeError::InvalidArgument(
            "absorbed_mla_paged_attention shape mismatch",
        ));
    }
    let qd = q_absorbed.dims();
    let (b, h, r) = (qd[0], qd[1], qd[2]);
    if r == 0 || r > 512 || c_kv_cache.dims()[2] != r {
        return Err(ComputeError::InvalidArgument(
            "absorbed_mla_paged_attention requires 1 <= kv_lora_rank <= 512 matching c_kv_cache",
        ));
    }
    let mut out = DenseTensor::allocate(ctx, &[b as i64, h as i64, r as i64], ScalarDType::F32)?;
    let mut lse = DenseTensor::allocate(ctx, &[b as i64, h as i64], ScalarDType::F32)?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => scpu::cpu_absorbed_mla_paged(
            ctx.require_cpu_device()?,
            q_absorbed,
            c_kv_cache,
            block_tables,
            context_lens,
            scale,
            &mut out,
            &mut lse,
        )?,
        DomainDispatchMode::NativeCuda => scuda::cuda_absorbed_mla_paged(
            ctx,
            q_absorbed,
            c_kv_cache,
            block_tables,
            context_lens,
            scale,
            &mut out,
            &mut lse,
        )?,
        DomainDispatchMode::HostBridged => {
            return Err(ComputeError::InvalidArgument(
                "unsupported device for absorbed_mla_paged_attention",
            ))
        }
    }
    Ok((out, lse))
}

/// Decoupled Attention Sink (StreamingLLM) decode over separate pinned sink KV (`[S_sink, H_kv, D]`)
/// and sliding-window KV (`[S_win, H_kv, D]`) tensors using exact FlashAttention + `cascade_merge_lse`.
///
/// Works for both single-sequence decode (`q: [1, H_q, D]`) and multi-query verification (`q: [K, H_q, D]`).
/// Returns `(out: [B, H_q, D], lse: [B, H_q])`.
#[allow(clippy::too_many_arguments)]
pub fn attention_sink_decode(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k_sink: &DenseTensor,
    v_sink: &DenseTensor,
    k_win: &DenseTensor,
    v_win: &DenseTensor,
    scale: f32,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    attention_sink_decode_ex(ctx, q, k_sink, v_sink, k_win, v_win, scale, None)
}

/// Extended StreamingLLM Attention Sink decode supporting `logit_softcap`.
#[allow(clippy::too_many_arguments)]
pub fn attention_sink_decode_ex(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k_sink: &DenseTensor,
    v_sink: &DenseTensor,
    k_win: &DenseTensor,
    v_win: &DenseTensor,
    scale: f32,
    logit_softcap: Option<f32>,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, q, k_sink, v_sink, k_win, v_win);
    if q.rank() != 3 || k_sink.rank() != 3 || k_win.rank() != 3 {
        return Err(ComputeError::InvalidArgument(
            "attention_sink_decode_ex expects q [B,H_q,D] and k/v [S,H_kv,D]",
        ));
    }
    let b = q.dims()[0];
    let s_sink = k_sink.dims()[0];
    let s_win = k_win.dims()[0];
    let params = VarlenFlashAttnParams {
        scale,
        is_causal: false,
        sliding_window: None,
        logit_softcap,
    };
    let cu_q = i32_tensor_from_slice(ctx, &[2], &[0, b as i32])?;
    if s_sink == 0 && s_win == 0 {
        return Err(ComputeError::InvalidArgument(
            "attention_sink_decode_ex requires non-empty sink or window KV",
        ));
    }
    if s_sink == 0 {
        let cu_w = i32_tensor_from_slice(ctx, &[2], &[0, s_win as i32])?;
        return flash_attn_varlen(ctx, q, k_win, v_win, &cu_q, &cu_w, &params);
    }
    if s_win == 0 {
        let cu_s = i32_tensor_from_slice(ctx, &[2], &[0, s_sink as i32])?;
        return flash_attn_varlen(ctx, q, k_sink, v_sink, &cu_q, &cu_s, &params);
    }
    let cu_s = i32_tensor_from_slice(ctx, &[2], &[0, s_sink as i32])?;
    let cu_w = i32_tensor_from_slice(ctx, &[2], &[0, s_win as i32])?;
    let (o_sink, lse_sink) = flash_attn_varlen(ctx, q, k_sink, v_sink, &cu_q, &cu_s, &params)?;
    let (o_win, lse_win) = flash_attn_varlen(ctx, q, k_win, v_win, &cu_q, &cu_w, &params)?;
    cascade_merge_lse(ctx, &o_sink, &lse_sink, &o_win, &lse_win)
}
