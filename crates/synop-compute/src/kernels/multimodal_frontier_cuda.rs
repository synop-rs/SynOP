//! Layer 1 Fused CUDA NVRTC Launchers for Multimodal Spatiotemporal, Block-Sparse,
//! Outlier-Smoothed Quantized Attention, and Orthonormal Spectral Action Codec Primitives.

use std::sync::OnceLock;

use synop_dtype::ScalarDType;
use synop_hal::{DeviceBuffer, KernelArgs, LaunchGrid};

use crate::kernels::cuda_common::compile_cuda_with_common;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

pub const MULTIMODAL_FRONTIER_CUDA_SRC: &str = include_str!("shaders/multimodal_frontier.cu");

const MAX_WARP_GRID_BLOCKS: usize = 65_535;

fn compile_mf_fn(
    ctx: &ComputeContext,
    entry: &'static str,
) -> ComputeResult<std::sync::Arc<dyn synop_hal::CompiledKernel>> {
    static FULL_SRC: OnceLock<String> = OnceLock::new();
    compile_cuda_with_common(ctx, &FULL_SRC, MULTIMODAL_FRONTIER_CUDA_SRC, entry)
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_radial_spatiotemporal_attn(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    frames: usize,
    spatial_tokens: usize,
    base_band_width: usize,
    causal_temporal: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q.dims();
    let (batch, h_q, n, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
    let h_kv = k.dims()[1];
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    let kern = compile_mf_fn(ctx, "synop_radial_spatiotemporal_attn")?;
    let bufs: [&dyn DeviceBuffer; 4] = [q.buffer(), k.buffer(), v.buffer(), out.buffer()];
    let scalars = [
        batch as u64,
        h_q as u64,
        h_kv as u64,
        frames as u64,
        spatial_tokens as u64,
        head_dim as u64,
        base_band_width as u64,
        u64::from(causal_temporal),
        scale.to_bits() as u64,
    ];
    let total_rows = batch * h_q * n;
    let blocks = total_rows.clamp(1, MAX_WARP_GRID_BLOCKS) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(blocks, 32), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_svg2_semantic_block_sparse_attn(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    num_clusters: usize,
    top_k_clusters: usize,
    kmeans_iters: usize,
    causal: bool,
    out: &mut DenseTensor,
) -> ComputeResult<f32> {
    let qd = q.dims();
    let (batch, h_q, n, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
    let h_kv = k.dims()[1];
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    let centroids = DenseTensor::allocate(
        ctx,
        &[batch as i64, h_kv as i64, num_clusters as i64, head_dim as i64],
        ScalarDType::F32,
    )?;
    let centroids_next = DenseTensor::allocate(
        ctx,
        &[batch as i64, h_kv as i64, num_clusters as i64, head_dim as i64],
        ScalarDType::F32,
    )?;
    let counts = DenseTensor::allocate(
        ctx,
        &[batch as i64, h_kv as i64, num_clusters as i64],
        ScalarDType::I32,
    )?;
    let assign = DenseTensor::allocate(
        ctx,
        &[batch as i64, h_kv as i64, n as i64],
        ScalarDType::I32,
    )?;
    let cluster_offsets = DenseTensor::allocate(
        ctx,
        &[batch as i64, h_kv as i64, (num_clusters + 1) as i64],
        ScalarDType::I32,
    )?;
    let perm = DenseTensor::allocate(
        ctx,
        &[batch as i64, h_kv as i64, n as i64],
        ScalarDType::I32,
    )?;
    let k_perm = DenseTensor::allocate(
        ctx,
        &[batch as i64, h_kv as i64, n as i64, head_dim as i64],
        ScalarDType::F32,
    )?;
    let v_perm = DenseTensor::allocate(
        ctx,
        &[batch as i64, h_kv as i64, n as i64, head_dim as i64],
        ScalarDType::F32,
    )?;

    let k_cluster = compile_mf_fn(ctx, "synop_svg2_kmeans_cluster")?;
    let b_cluster: [&dyn DeviceBuffer; 10] = [
        k.buffer(),
        v.buffer(),
        centroids.buffer(),
        centroids_next.buffer(),
        counts.buffer(),
        assign.buffer(),
        cluster_offsets.buffer(),
        perm.buffer(),
        k_perm.buffer(),
        v_perm.buffer(),
    ];
    let s_cluster = [
        batch as u64,
        h_kv as u64,
        n as u64,
        head_dim as u64,
        num_clusters as u64,
        kmeans_iters as u64,
    ];
    let head_blocks = (batch * h_kv).clamp(1, MAX_WARP_GRID_BLOCKS) as u32;
    let args_cluster = KernelArgs::new(LaunchGrid::new_1d(head_blocks, 32), &b_cluster, &s_cluster);
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_cluster.as_ref(),
        &args_cluster,
        &ctx.exec_ctx(),
    )?;

    let total_rows = batch * h_q * n;
    let c_scores = DenseTensor::allocate(
        ctx,
        &[total_rows as i64, num_clusters as i64],
        ScalarDType::F32,
    )?;
    let sel_mask = DenseTensor::allocate(
        ctx,
        &[total_rows as i64, num_clusters as i64],
        ScalarDType::U8,
    )?;
    let active_counts = DenseTensor::allocate(ctx, &[total_rows as i64], ScalarDType::U32)?;

    let k_attn = compile_mf_fn(ctx, "synop_svg2_block_sparse_attn")?;
    let b_attn: [&dyn DeviceBuffer; 11] = [
        q.buffer(),
        k_perm.buffer(),
        v_perm.buffer(),
        centroids.buffer(),
        perm.buffer(),
        cluster_offsets.buffer(),
        assign.buffer(),
        c_scores.buffer(),
        sel_mask.buffer(),
        out.buffer(),
        active_counts.buffer(),
    ];
    let s_attn = [
        batch as u64,
        h_q as u64,
        h_kv as u64,
        n as u64,
        head_dim as u64,
        num_clusters as u64,
        top_k_clusters as u64,
        u64::from(causal),
        scale.to_bits() as u64,
    ];
    let row_blocks = total_rows.clamp(1, MAX_WARP_GRID_BLOCKS) as u32;
    let args_attn = KernelArgs::new(LaunchGrid::new_1d(row_blocks, 32), &b_attn, &s_attn);
    ctx.device()
        .launch(ctx.stream().as_ref(), k_attn.as_ref(), &args_attn, &ctx.exec_ctx())?;

    let counts_host = active_counts.to_u32_vec(ctx)?;
    let total_active: u64 = counts_host.iter().map(|&c| c as u64).sum();
    let total_possible = (batch as f64) * (h_q as f64) * (n as f64) * (n as f64);
    Ok(((total_active as f64) / total_possible).clamp(0.0, 1.0) as f32)
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_sage_smooth_quant_attn(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    block_size: usize,
    causal: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q.dims();
    let (batch, h_q, n, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
    let h_kv = k.dims()[1];
    let num_blocks = n.div_ceil(block_size);
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();

    let k_mean = DenseTensor::allocate(
        ctx,
        &[batch as i64, h_kv as i64, head_dim as i64],
        ScalarDType::F32,
    )?;
    let q_i8 = DenseTensor::allocate(
        ctx,
        &[batch as i64, h_q as i64, n as i64, head_dim as i64],
        ScalarDType::I8,
    )?;
    let k_i8 = DenseTensor::allocate(
        ctx,
        &[batch as i64, h_kv as i64, n as i64, head_dim as i64],
        ScalarDType::I8,
    )?;
    let q_scales = DenseTensor::allocate(
        ctx,
        &[batch as i64, h_q as i64, num_blocks as i64],
        ScalarDType::F32,
    )?;
    let k_scales = DenseTensor::allocate(
        ctx,
        &[batch as i64, h_kv as i64, num_blocks as i64],
        ScalarDType::F32,
    )?;

    // 1. Channel-wise key mean
    let km_kern = compile_mf_fn(ctx, "synop_sage_k_mean")?;
    let km_bufs: [&dyn DeviceBuffer; 2] = [k.buffer(), k_mean.buffer()];
    let km_scalars = [batch as u64, h_kv as u64, n as u64, head_dim as u64];
    let km_total = batch * h_kv * head_dim;
    let km_args = KernelArgs::new(
        LaunchGrid::new_1d(km_total.div_ceil(256).max(1) as u32, 256),
        &km_bufs,
        &km_scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), km_kern.as_ref(), &km_args, &ctx.exec_ctx())?;

    // 2. Per-block symmetric INT8 quantization for Q and smoothed K
    let qb_kern = compile_mf_fn(ctx, "synop_sage_quant_blocks")?;
    let q_bufs: [&dyn DeviceBuffer; 4] = [q.buffer(), k_mean.buffer(), q_i8.buffer(), q_scales.buffer()];
    let q_scalars = [
        batch as u64,
        h_q as u64,
        n as u64,
        head_dim as u64,
        block_size as u64,
        num_blocks as u64,
        0u64,
    ];
    let q_grid = (batch * h_q * num_blocks).clamp(1, MAX_WARP_GRID_BLOCKS) as u32;
    let q_args = KernelArgs::new(LaunchGrid::new_1d(q_grid, 32), &q_bufs, &q_scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), qb_kern.as_ref(), &q_args, &ctx.exec_ctx())?;

    let k_bufs: [&dyn DeviceBuffer; 4] = [k.buffer(), k_mean.buffer(), k_i8.buffer(), k_scales.buffer()];
    let k_scalars = [
        batch as u64,
        h_kv as u64,
        n as u64,
        head_dim as u64,
        block_size as u64,
        num_blocks as u64,
        1u64,
    ];
    let k_grid = (batch * h_kv * num_blocks).clamp(1, MAX_WARP_GRID_BLOCKS) as u32;
    let k_args = KernelArgs::new(LaunchGrid::new_1d(k_grid, 32), &k_bufs, &k_scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), qb_kern.as_ref(), &k_args, &ctx.exec_ctx())?;

    // 3. Fused quantized QK dot + online softmax + FP32 V aggregation
    let attn_kern = compile_mf_fn(ctx, "synop_sage_smooth_quant_attn")?;
    let attn_bufs: [&dyn DeviceBuffer; 6] = [
        q_i8.buffer(),
        k_i8.buffer(),
        v.buffer(),
        q_scales.buffer(),
        k_scales.buffer(),
        out.buffer(),
    ];
    let attn_scalars = [
        batch as u64,
        h_q as u64,
        h_kv as u64,
        n as u64,
        head_dim as u64,
        block_size as u64,
        num_blocks as u64,
        u64::from(causal),
        inv_sqrt_d.to_bits() as u64,
    ];
    let row_blocks = (batch * h_q * n).clamp(1, MAX_WARP_GRID_BLOCKS) as u32;
    let attn_args = KernelArgs::new(LaunchGrid::new_1d(row_blocks, 32), &attn_bufs, &attn_scalars);
    ctx.device().launch(
        ctx.stream().as_ref(),
        attn_kern.as_ref(),
        &attn_args,
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_fast_dct_action_encode(
    ctx: &ComputeContext,
    actions: &DenseTensor,
    scale: f32,
    tokens_i32: &mut DenseTensor,
    coeffs_f32: &mut DenseTensor,
) -> ComputeResult<()> {
    let ad = actions.dims();
    let (batch, horizon, action_dim) = (ad[0], ad[1], ad[2]);
    let kern = compile_mf_fn(ctx, "synop_fast_dct_ii")?;
    let bufs: [&dyn DeviceBuffer; 3] = [actions.buffer(), tokens_i32.buffer(), coeffs_f32.buffer()];
    let scalars = [
        batch as u64,
        horizon as u64,
        action_dim as u64,
        scale.to_bits() as u64,
    ];
    let total = batch * horizon * action_dim;
    let args = KernelArgs::new(
        LaunchGrid::new_1d(total.div_ceil(256).max(1) as u32, 256),
        &bufs,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_fast_dct_action_decode(
    ctx: &ComputeContext,
    tokens: &DenseTensor,
    scale: f32,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let td = tokens.dims();
    let (batch, horizon, action_dim) = (td[0], td[1], td[2]);
    let is_i32 = match tokens.dtype() {
        ScalarDType::I32 => 1u64,
        ScalarDType::F32 => 0u64,
        _ => {
            return Err(ComputeError::InvalidArgument(
                "fast_dct_action_decode requires I32 or F32 tokens",
            ))
        }
    };
    let kern = compile_mf_fn(ctx, "synop_fast_idct_iii")?;
    let bufs: [&dyn DeviceBuffer; 2] = [tokens.buffer(), out.buffer()];
    let scalars = [
        batch as u64,
        horizon as u64,
        action_dim as u64,
        scale.to_bits() as u64,
        is_i32,
    ];
    let total = batch * horizon * action_dim;
    let args = KernelArgs::new(
        LaunchGrid::new_1d(total.div_ceil(256).max(1) as u32, 256),
        &bufs,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}
