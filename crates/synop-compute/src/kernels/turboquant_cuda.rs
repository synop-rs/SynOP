//! Layer 1 Fused CUDA NVRTC Launchers for TurboQuant × PagedAttention.

use std::sync::OnceLock;

use synop_hal::{DeviceBuffer, KernelArgs, LaunchGrid};

use crate::kernels::cuda_common::compile_cuda_with_common;
use crate::serving_attn::PagedAttentionParams;
use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};
use crate::turboquant::TurboQuantConfig;

pub const TURBOQUANT_CUDA_SRC: &str = include_str!("shaders/turboquant.cu");

fn compile_tq_fn(
    ctx: &ComputeContext,
    entry: &'static str,
) -> ComputeResult<std::sync::Arc<dyn synop_hal::CompiledKernel>> {
    static FULL_SRC: OnceLock<String> = OnceLock::new();
    compile_cuda_with_common(ctx, &FULL_SRC, TURBOQUANT_CUDA_SRC, entry)
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_turboquant_paged_kv_scatter(
    ctx: &ComputeContext,
    k_new: &DenseTensor,
    v_new: &DenseTensor,
    slot_mapping: &DenseTensor,
    k_packed: &mut DenseTensor,
    v_packed: &mut DenseTensor,
    k_norms: &mut DenseTensor,
    v_norms: &mut DenseTensor,
    k_qjl_signs: Option<&mut DenseTensor>,
    k_qjl_gammas: Option<&mut DenseTensor>,
    cfg: &TurboQuantConfig,
) -> ComputeResult<()> {
    let nd = k_new.dims();
    let (num_tokens, h_kv, head_dim) = (nd[0], nd[1], nd[2]);
    let max_slots = k_packed.dims()[0] * k_packed.dims()[1];
    let qjl_s_buf: &dyn DeviceBuffer = k_qjl_signs.as_deref().map_or(k_packed.buffer(), |t| t.buffer());
    let qjl_g_buf: &dyn DeviceBuffer = k_qjl_gammas.as_deref().map_or(k_norms.buffer(), |t| t.buffer());

    let kern = compile_tq_fn(ctx, "synop_tq_paged_kv_scatter")?;
    let bufs: [&dyn DeviceBuffer; 9] = [
        k_new.buffer(),
        v_new.buffer(),
        slot_mapping.buffer(),
        k_packed.buffer(),
        v_packed.buffer(),
        k_norms.buffer(),
        v_norms.buffer(),
        qjl_s_buf,
        qjl_g_buf,
    ];
    let scalars = [
        num_tokens as u64,
        h_kv as u64,
        head_dim as u64,
        max_slots as u64,
        cfg.bits_k.bits() as u64,
        cfg.bits_v.bits() as u64,
        if cfg.enable_qjl_k { 1u64 } else { 0u64 },
        cfg.seed_k,
        cfg.seed_v,
        cfg.seed_qjl,
    ];
    let grid = LaunchGrid::new_1d((num_tokens * h_kv).max(1) as u32, head_dim as u32);
    let args = KernelArgs::new(grid, &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_turboquant_paged_attn_splitk(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k_packed: &DenseTensor,
    v_packed: &DenseTensor,
    k_norms: &DenseTensor,
    v_norms: &DenseTensor,
    k_qjl_signs: Option<&DenseTensor>,
    k_qjl_gammas: Option<&DenseTensor>,
    block_tables: &DenseTensor,
    context_lens: &DenseTensor,
    params: &PagedAttentionParams,
    cfg: &TurboQuantConfig,
    out: &mut DenseTensor,
    lse_out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q.dims();
    let (b, h_q, head_dim) = (qd[0], qd[1], qd[2]);
    let cd = k_packed.dims();
    let (block_size, h_kv) = (cd[1], cd[2]);
    let max_blocks = block_tables.dims()[1];
    let num_splits = params.num_splits.max(1);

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

    let qjl_s_buf: &dyn DeviceBuffer = k_qjl_signs.map_or(k_packed.buffer(), |t| t.buffer());
    let qjl_g_buf: &dyn DeviceBuffer = k_qjl_gammas.map_or(k_norms.buffer(), |t| t.buffer());

    let k1 = compile_tq_fn(ctx, "synop_tq_paged_attn_splitk_stage1")?;
    let b1: [&dyn DeviceBuffer; 11] = [
        q.buffer(),
        k_packed.buffer(),
        v_packed.buffer(),
        k_norms.buffer(),
        v_norms.buffer(),
        qjl_s_buf,
        qjl_g_buf,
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
        cfg.bits_k.bits() as u64,
        cfg.bits_v.bits() as u64,
        if cfg.enable_qjl_k { 1u64 } else { 0u64 },
        params.sliding_window.unwrap_or(0) as u64,
        params.num_sink_tokens as u64,
        params.scale.to_bits() as u64,
        params.logit_softcap.unwrap_or(0.0).to_bits() as u64,
        cfg.seed_k,
        cfg.seed_qjl,
    ];
    let g1 = LaunchGrid::new_1d((b * h_q * num_splits).max(1) as u32, head_dim as u32);
    let a1 = KernelArgs::new(g1, &b1, &s1);
    ctx.device()
        .launch(ctx.stream().as_ref(), k1.as_ref(), &a1, &ctx.exec_ctx())?;

    let k2 = compile_tq_fn(ctx, "synop_tq_paged_attn_splitk_reduce")?;
    let b2: [&dyn DeviceBuffer; 4] = [part_o.buffer(), part_lse.buffer(), out.buffer(), lse_out.buffer()];
    let s2 = [(b * h_q) as u64, num_splits as u64, head_dim as u64, cfg.seed_v];
    let g2 = LaunchGrid::new_1d((b * h_q).max(1) as u32, head_dim as u32);
    let a2 = KernelArgs::new(g2, &b2, &s2);
    ctx.device()
        .launch(ctx.stream().as_ref(), k2.as_ref(), &a2, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_turboquant_dequantize_slots(
    ctx: &ComputeContext,
    slot_mapping: &DenseTensor,
    k_packed: &DenseTensor,
    v_packed: &DenseTensor,
    k_norms: &DenseTensor,
    v_norms: &DenseTensor,
    head_dim: usize,
    cfg: &TurboQuantConfig,
    k_out: &mut DenseTensor,
    v_out: &mut DenseTensor,
) -> ComputeResult<()> {
    let num_tokens = slot_mapping.dims()[0];
    let h_kv = k_packed.dims()[2];
    let max_slots = k_packed.dims()[0] * k_packed.dims()[1];
    let kern = compile_tq_fn(ctx, "synop_tq_dequantize_slots")?;
    let bufs: [&dyn DeviceBuffer; 7] = [
        slot_mapping.buffer(),
        k_packed.buffer(),
        v_packed.buffer(),
        k_norms.buffer(),
        v_norms.buffer(),
        k_out.buffer(),
        v_out.buffer(),
    ];
    let scalars = [
        num_tokens as u64,
        h_kv as u64,
        head_dim as u64,
        max_slots as u64,
        cfg.bits_k.bits() as u64,
        cfg.bits_v.bits() as u64,
        cfg.seed_k,
        cfg.seed_v,
    ];
    let grid = LaunchGrid::new_1d((num_tokens * h_kv).max(1) as u32, head_dim as u32);
    let args = KernelArgs::new(grid, &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_turboquant_flash_attn(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k_tq: &crate::turboquant::TurboQuantCompressedTensor,
    v_tq: &crate::turboquant::TurboQuantCompressedTensor,
    s_kv: usize,
    is_causal: bool,
    scale: f32,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
    cfg: &TurboQuantConfig,
    out: &mut DenseTensor,
    lse_out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q.dims();
    let (b, s_q, h_q, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
    let h_kv = k_tq.num_heads;
    let qjl_s_buf: &dyn DeviceBuffer = k_tq
        .qjl_signs
        .as_ref()
        .map_or(k_tq.packed.buffer(), |t| t.buffer());
    let qjl_g_buf: &dyn DeviceBuffer = k_tq
        .qjl_gammas
        .as_ref()
        .map_or(k_tq.norms.buffer(), |t| t.buffer());

    let kern = compile_tq_fn(ctx, "synop_tq_flash_attn_fwd")?;
    let bufs: [&dyn DeviceBuffer; 9] = [
        q.buffer(),
        k_tq.packed.buffer(),
        v_tq.packed.buffer(),
        k_tq.norms.buffer(),
        v_tq.norms.buffer(),
        qjl_s_buf,
        qjl_g_buf,
        out.buffer(),
        lse_out.buffer(),
    ];
    let scalars = [
        b as u64,
        s_q as u64,
        s_kv as u64,
        h_q as u64,
        h_kv as u64,
        head_dim as u64,
        cfg.bits_k.bits() as u64,
        cfg.bits_v.bits() as u64,
        if cfg.enable_qjl_k { 1u64 } else { 0u64 },
        if is_causal { 1u64 } else { 0u64 },
        scale.to_bits() as u64,
        sliding_window.unwrap_or(0) as u64,
        logit_softcap.unwrap_or(0.0).to_bits() as u64,
        cfg.seed_k,
        cfg.seed_v,
        cfg.seed_qjl,
    ];
    let grid = LaunchGrid::new_1d((b * s_q * h_q).max(1) as u32, head_dim as u32);
    let args = KernelArgs::new(grid, &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}
