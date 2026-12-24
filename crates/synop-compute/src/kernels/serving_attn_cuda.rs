//! Layer 1 Fused CUDA NVRTC Kernels for Production Serving Attention Optimizations:
//! - `synop_paged_kv_scatter_f32` / `synop_paged_kv_scatter_i8` / `synop_paged_kv_scatter_fp8`
//! - `synop_paged_attn_splitk_stage1` + `synop_paged_attn_splitk_reduce` (PagedAttention + FlashDecoding
//!   Split-K with exact LSE reduction, GQA, sliding window, Gemma softcap, on-the-fly INT8/FP8 KV dequant!)
//! - `synop_flash_attn_varlen_fwd` (Zero-Padding Ragged `cu_seqlens_q`/`cu_seqlens_k` FlashAttention)
//! - `synop_cascade_merge_lse` (Exact 2-Stage Shared-Prefix Cascade LSE Merge)
//! - `synop_absorbed_mla_paged_fwd` (DeepSeek Absorbed MLA directly over compressed `c_KV` pages)

use std::sync::OnceLock;

use synop_hal::{DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::kernels::cuda_common::CUDA_COMMON_PTX_HELPERS;
use crate::serving_attn::{KvCacheStorageMode, PagedAttentionParams, VarlenFlashAttnParams};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

pub const SERVING_ATTN_CUDA_SRC: &str = include_str!("shaders/serving_attn.cu");

fn compile_srv_fn(
    ctx: &ComputeContext,
    entry: &'static str,
) -> ComputeResult<std::sync::Arc<dyn synop_hal::CompiledKernel>> {
    static FULL_SRC: OnceLock<String> = OnceLock::new();
    let src = FULL_SRC.get_or_init(|| format!("{}\n{}", CUDA_COMMON_PTX_HELPERS, SERVING_ATTN_CUDA_SRC));
    ctx.get_or_compile_source(
        entry,
        entry,
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        src.as_bytes(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_paged_kv_scatter(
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
    let nd = k_new.dims();
    let (num_tokens, h_kv, head_dim) = (nd[0], nd[1], nd[2]);
    let cd = k_cache.dims();
    let max_slots = cd[0] * cd[1];
    match mode {
        KvCacheStorageMode::F32 => {
            let kern = compile_srv_fn(ctx, "synop_paged_kv_scatter_f32")?;
            let bufs: [&dyn DeviceBuffer; 5] = [
                k_new.buffer(),
                v_new.buffer(),
                slot_mapping.buffer(),
                k_cache.buffer(),
                v_cache.buffer(),
            ];
            let scalars = [num_tokens as u64, h_kv as u64, head_dim as u64, max_slots as u64];
            let total = num_tokens * h_kv * head_dim;
            let args = KernelArgs::new(LaunchGrid::new_1d(total.div_ceil(256) as u32, 256), &bufs, &scalars);
            ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
        }
        KvCacheStorageMode::Int8PerToken | KvCacheStorageMode::Fp8E4M3PerToken => {
            let ks = k_scales.ok_or(ComputeError::InvalidArgument(
                "quantized paged_kv_scatter requires k_scales tensor",
            ))?;
            let vs = v_scales.ok_or(ComputeError::InvalidArgument(
                "quantized paged_kv_scatter requires v_scales tensor",
            ))?;
            let qmode = if mode == KvCacheStorageMode::Int8PerToken { 1u64 } else { 2u64 };
            let kern = compile_srv_fn(ctx, "synop_paged_kv_scatter_quant")?;
            let bufs: [&dyn DeviceBuffer; 7] = [
                k_new.buffer(),
                v_new.buffer(),
                slot_mapping.buffer(),
                k_cache.buffer(),
                v_cache.buffer(),
                ks.buffer(),
                vs.buffer(),
            ];
            let scalars = [num_tokens as u64, h_kv as u64, head_dim as u64, max_slots as u64, qmode];
            let total = num_tokens * h_kv;
            let args = KernelArgs::new(LaunchGrid::new_1d(total.div_ceil(128) as u32, 128), &bufs, &scalars);
            ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_paged_attn_splitk(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k_cache: &DenseTensor,
    v_cache: &DenseTensor,
    k_scales: Option<&DenseTensor>,
    v_scales: Option<&DenseTensor>,
    block_tables: &DenseTensor,
    context_lens: &DenseTensor,
    params: &PagedAttentionParams,
    out: &mut DenseTensor,
    lse_out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q.dims();
    let (b, h_q, head_dim) = (qd[0], qd[1], qd[2]);
    let cd = k_cache.dims();
    let (block_size, h_kv) = (cd[1], cd[2]);
    let max_blocks = block_tables.dims()[1];
    let num_splits = params.num_splits.max(1);
    let kv_mode_u64 = match params.kv_mode {
        KvCacheStorageMode::F32 => 0u64,
        KvCacheStorageMode::Int8PerToken => 1u64,
        KvCacheStorageMode::Fp8E4M3PerToken => 2u64,
    };

    let part_o = DenseTensor::allocate(
        ctx,
        &[b as i64, h_q as i64, num_splits as i64, head_dim as i64],
        synop_dtype::ScalarDType::F32,
    )?;
    let part_lse = DenseTensor::allocate(
        ctx,
        &[b as i64, h_q as i64, num_splits as i64],
        synop_dtype::ScalarDType::F32,
    )?;

    let ks_buf: &dyn DeviceBuffer = k_scales.map_or(q.buffer(), |t| t.buffer());
    let vs_buf: &dyn DeviceBuffer = v_scales.map_or(q.buffer(), |t| t.buffer());
    let k1 = compile_srv_fn(ctx, "synop_paged_attn_splitk_stage1")?;
    let b1: [&dyn DeviceBuffer; 9] = [
        q.buffer(),
        k_cache.buffer(),
        v_cache.buffer(),
        ks_buf,
        vs_buf,
        block_tables.buffer(),
        context_lens.buffer(),
        part_o.buffer(),
        part_lse.buffer(),
    ];
    let s1 = [
        b as u64,
        h_q as u64,
        h_kv as u64,
        head_dim as u64,
        block_size as u64,
        max_blocks as u64,
        num_splits as u64,
        kv_mode_u64,
        params.sliding_window.unwrap_or(0) as u64,
        params.scale.to_bits() as u64,
        params.logit_softcap.unwrap_or(0.0).to_bits() as u64,
    ];
    let total1 = b * h_q * num_splits;
    let a1 = KernelArgs::new(LaunchGrid::new_1d(total1.div_ceil(128) as u32, 128), &b1, &s1);
    ctx.device().launch(ctx.stream().as_ref(), k1.as_ref(), &a1, &ctx.exec_ctx())?;

    let k2 = compile_srv_fn(ctx, "synop_paged_attn_splitk_reduce")?;
    let b2: [&dyn DeviceBuffer; 4] = [part_o.buffer(), part_lse.buffer(), out.buffer(), lse_out.buffer()];
    let s2 = [(b * h_q) as u64, num_splits as u64, head_dim as u64];
    let a2 = KernelArgs::new(LaunchGrid::new_1d((b * h_q).div_ceil(128) as u32, 128), &b2, &s2);
    ctx.device().launch(ctx.stream().as_ref(), k2.as_ref(), &a2, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_flash_attn_varlen(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    cu_seqlens_q: &DenseTensor,
    cu_seqlens_k: &DenseTensor,
    params: &VarlenFlashAttnParams,
    out: &mut DenseTensor,
    lse_out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q.dims();
    let (total_q, h_q, head_dim) = (qd[0], qd[1], qd[2]);
    let h_kv = k.dims()[1];
    let batch = cu_seqlens_q.dims()[0] - 1;
    let kern = compile_srv_fn(ctx, "synop_flash_attn_varlen_fwd")?;
    let bufs: [&dyn DeviceBuffer; 7] = [
        q.buffer(),
        k.buffer(),
        v.buffer(),
        cu_seqlens_q.buffer(),
        cu_seqlens_k.buffer(),
        out.buffer(),
        lse_out.buffer(),
    ];
    let scalars = [
        batch as u64,
        total_q as u64,
        h_q as u64,
        h_kv as u64,
        head_dim as u64,
        if params.is_causal { 1u64 } else { 0u64 },
        params.sliding_window.unwrap_or(0) as u64,
        params.scale.to_bits() as u64,
        params.logit_softcap.unwrap_or(0.0).to_bits() as u64,
    ];
    let total = total_q * h_q;
    let args = KernelArgs::new(LaunchGrid::new_1d(total.div_ceil(128) as u32, 128), &bufs, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_cascade_merge_lse(
    ctx: &ComputeContext,
    o1: &DenseTensor,
    lse1: &DenseTensor,
    o2: &DenseTensor,
    lse2: &DenseTensor,
    o_out: &mut DenseTensor,
    lse_out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = lse1.numel();
    let d = o1.numel() / n.max(1);
    let kern = compile_srv_fn(ctx, "synop_cascade_merge_lse")?;
    let bufs: [&dyn DeviceBuffer; 6] = [
        o1.buffer(),
        lse1.buffer(),
        o2.buffer(),
        lse2.buffer(),
        o_out.buffer(),
        lse_out.buffer(),
    ];
    let scalars = [n as u64, d as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(n.div_ceil(128) as u32, 128), &bufs, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_absorbed_mla_paged(
    ctx: &ComputeContext,
    q_absorbed: &DenseTensor,
    c_kv_cache: &DenseTensor,
    block_tables: &DenseTensor,
    context_lens: &DenseTensor,
    scale: f32,
    out_latent: &mut DenseTensor,
    lse_out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q_absorbed.dims();
    let (b, h, r) = (qd[0], qd[1], qd[2]);
    let block_size = c_kv_cache.dims()[1];
    let max_blocks = block_tables.dims()[1];
    let kern = compile_srv_fn(ctx, "synop_absorbed_mla_paged_fwd")?;
    let bufs: [&dyn DeviceBuffer; 6] = [
        q_absorbed.buffer(),
        c_kv_cache.buffer(),
        block_tables.buffer(),
        context_lens.buffer(),
        out_latent.buffer(),
        lse_out.buffer(),
    ];
    let scalars = [
        b as u64,
        h as u64,
        r as u64,
        block_size as u64,
        max_blocks as u64,
        scale.to_bits() as u64,
    ];
    let args = KernelArgs::new(LaunchGrid::new_1d((b * h).div_ceil(128) as u32, 128), &bufs, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}
