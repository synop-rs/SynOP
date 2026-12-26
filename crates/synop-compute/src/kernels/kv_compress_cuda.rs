//! Layer 1 Fused CUDA NVRTC Launchers for Model-Agnostic KV-Cache Compression, Head Profiling,
//! and Dynamic Block-Sparse PagedAttention Bounding-Box Primitives:
//! - `synop_obs_window_attn_scores`
//! - `synop_pool1d_importance_scores`
//! - `synop_gather_kv_by_head_indices`
//! - `synop_rope_with_pos_ids`
//! - `synop_head_retrieval_scores`
//! - `synop_paged_kv_block_minmax_reset`
//! - `synop_paged_kv_block_minmax_update`
//! - `synop_quest_block_sparse_scores`

use std::sync::OnceLock;

use synop_hal::{DeviceBuffer, LaunchGrid};

use crate::kernels::cuda_common::{compile_cuda_with_common, launch_1d, launch_grid};
use crate::kv_compress_ops::KvPoolKind;
use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

pub const KV_COMPRESS_CUDA_SRC: &str = include_str!("shaders/kv_compress.cu");

fn compile_kv_fn(
    ctx: &ComputeContext,
    entry: &'static str,
) -> ComputeResult<std::sync::Arc<dyn synop_hal::CompiledKernel>> {
    static FULL_SRC: OnceLock<String> = OnceLock::new();
    compile_cuda_with_common(ctx, &FULL_SRC, KV_COMPRESS_CUDA_SRC, entry)
}

fn cuda_zero_f32_buf(ctx: &ComputeContext, dst: &mut DenseTensor) -> ComputeResult<()> {
    let n = dst.numel() as u64;
    if n == 0 {
        return Ok(());
    }
    let kern = compile_kv_fn(ctx, "synop_kv_zero_f32")?;
    let bufs: [&dyn DeviceBuffer; 1] = [dst.buffer()];
    launch_1d(ctx, &kern, n, 256, &bufs, &[n])
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_obs_window_attn_scores(
    ctx: &ComputeContext,
    q_shd: &DenseTensor,
    k_shd: &DenseTensor,
    obs_window: usize,
    scale: f32,
    logit_softcap: Option<f32>,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q_shd.dims();
    let (s, h_q, d) = (qd[0], qd[1], qd[2]);
    let h_kv = k_shd.dims()[1];
    let w_obs = obs_window.min(s);

    cuda_zero_f32_buf(ctx, out)?;
    let kern = compile_kv_fn(ctx, "synop_obs_window_attn_scores")?;
    let bufs: [&dyn DeviceBuffer; 3] = [q_shd.buffer(), k_shd.buffer(), out.buffer()];
    let scalars = [
        s as u64,
        h_q as u64,
        h_kv as u64,
        d as u64,
        w_obs as u64,
        scale.to_bits() as u64,
        logit_softcap.unwrap_or(0.0).to_bits() as u64,
    ];
    let blocks = (h_q * w_obs) as u32;
    launch_grid(ctx, &kern, LaunchGrid::new_1d(blocks, 256), &bufs, &scalars)
}

pub fn cuda_pool1d_importance_scores(
    ctx: &ComputeContext,
    scores_hs: &DenseTensor,
    pool_kernel: usize,
    pool_kind: KvPoolKind,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let sd = scores_hs.dims();
    let (h, s) = (sd[0], sd[1]);
    let total = (h * s) as u64;
    if total == 0 {
        return Ok(());
    }
    let kind_code = match pool_kind {
        KvPoolKind::Max => 0u64,
        KvPoolKind::Avg => 1u64,
    };
    let kern = compile_kv_fn(ctx, "synop_pool1d_importance_scores")?;
    let bufs: [&dyn DeviceBuffer; 2] = [scores_hs.buffer(), out.buffer()];
    let scalars = [h as u64, s as u64, pool_kernel as u64, kind_code];
    launch_1d(ctx, &kern, total, 256, &bufs, &scalars)
}

pub fn cuda_gather_kv_by_head_indices(
    ctx: &ComputeContext,
    x_shd: &DenseTensor,
    indices: &DenseTensor,
    per_head: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x_shd.dims();
    let (s, h_kv, d) = (xd[0], xd[1], xd[2]);
    let k_keep = out.dims()[0];
    let total = (k_keep * h_kv * d) as u64;
    if total == 0 {
        return Ok(());
    }
    let kern = compile_kv_fn(ctx, "synop_gather_kv_by_head_indices")?;
    let bufs: [&dyn DeviceBuffer; 3] = [x_shd.buffer(), indices.buffer(), out.buffer()];
    let scalars = [
        s as u64,
        h_kv as u64,
        d as u64,
        k_keep as u64,
        u64::from(per_head),
    ];
    launch_1d(ctx, &kern, total, 256, &bufs, &scalars)
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_rope_with_pos_ids(
    ctx: &ComputeContext,
    x_bhsd: &DenseTensor,
    pos_ids: &DenseTensor,
    rope_dim: usize,
    theta: f32,
    interleaved: bool,
    pos_batched: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x_bhsd.dims();
    let (b, h, s, d) = (xd[0], xd[1], xd[2], xd[3]);
    let total = (b * h * s * d) as u64;
    if total == 0 {
        return Ok(());
    }
    let kern = compile_kv_fn(ctx, "synop_rope_with_pos_ids")?;
    let bufs: [&dyn DeviceBuffer; 3] = [x_bhsd.buffer(), pos_ids.buffer(), out.buffer()];
    let scalars = [
        b as u64,
        h as u64,
        s as u64,
        d as u64,
        rope_dim as u64,
        theta.to_bits() as u64,
        u64::from(interleaved),
        u64::from(pos_batched),
    ];
    launch_1d(ctx, &kern, total, 256, &bufs, &scalars)
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_compute_head_retrieval_scores(
    ctx: &ComputeContext,
    q_shd: &DenseTensor,
    k_shd: &DenseTensor,
    obs_window: usize,
    sink_tokens: usize,
    recent_window: usize,
    scale: f32,
    logit_softcap: Option<f32>,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q_shd.dims();
    let (s, h_q, d) = (qd[0], qd[1], qd[2]);
    let h_kv = k_shd.dims()[1];
    let w_obs = obs_window.min(s);

    cuda_zero_f32_buf(ctx, out)?;
    let kern = compile_kv_fn(ctx, "synop_head_retrieval_scores")?;
    let bufs: [&dyn DeviceBuffer; 3] = [q_shd.buffer(), k_shd.buffer(), out.buffer()];
    let scalars = [
        s as u64,
        h_q as u64,
        h_kv as u64,
        d as u64,
        w_obs as u64,
        sink_tokens as u64,
        recent_window as u64,
        scale.to_bits() as u64,
        logit_softcap.unwrap_or(0.0).to_bits() as u64,
    ];
    let blocks = (h_q * w_obs) as u32;
    launch_grid(ctx, &kern, LaunchGrid::new_1d(blocks, 256), &bufs, &scalars)?;

    let clamp_k = compile_kv_fn(ctx, "synop_kv_clamp_01_f32")?;
    let c_bufs: [&dyn DeviceBuffer; 1] = [out.buffer()];
    launch_1d(ctx, &clamp_k, h_kv as u64, 256, &c_bufs, &[h_kv as u64])
}

pub fn cuda_paged_kv_block_minmax_reset(
    ctx: &ComputeContext,
    block_ids: &DenseTensor,
    k_block_min: &mut DenseTensor,
    k_block_max: &mut DenseTensor,
) -> ComputeResult<()> {
    let r = block_ids.dims()[0];
    let md = k_block_min.dims();
    let (num_blocks, h_kv, d) = (md[0], md[1], md[2]);
    let total = (r * h_kv * d) as u64;
    if total == 0 {
        return Ok(());
    }
    let kern = compile_kv_fn(ctx, "synop_paged_kv_block_minmax_reset")?;
    let bufs: [&dyn DeviceBuffer; 3] = [
        block_ids.buffer(),
        k_block_min.buffer(),
        k_block_max.buffer(),
    ];
    let scalars = [r as u64, num_blocks as u64, h_kv as u64, d as u64];
    launch_1d(ctx, &kern, total, 256, &bufs, &scalars)
}

pub fn cuda_paged_kv_block_minmax_update(
    ctx: &ComputeContext,
    k_new: &DenseTensor,
    slot_mapping: &DenseTensor,
    block_size: usize,
    k_block_min: &mut DenseTensor,
    k_block_max: &mut DenseTensor,
) -> ComputeResult<()> {
    let kd = k_new.dims();
    let (n, h_kv, d) = (kd[0], kd[1], kd[2]);
    let num_blocks = k_block_min.dims()[0];
    let total = (n * h_kv * d) as u64;
    if total == 0 {
        return Ok(());
    }
    let kern = compile_kv_fn(ctx, "synop_paged_kv_block_minmax_update")?;
    let bufs: [&dyn DeviceBuffer; 4] = [
        k_new.buffer(),
        slot_mapping.buffer(),
        k_block_min.buffer(),
        k_block_max.buffer(),
    ];
    let scalars = [
        n as u64,
        h_kv as u64,
        d as u64,
        block_size as u64,
        num_blocks as u64,
    ];
    launch_1d(ctx, &kern, total, 256, &bufs, &scalars)
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_quest_block_sparse_scores(
    ctx: &ComputeContext,
    q_bhd: &DenseTensor,
    k_block_min: &DenseTensor,
    k_block_max: &DenseTensor,
    block_tables: &DenseTensor,
    num_blocks_per_seq: &DenseTensor,
    scale: f32,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q_bhd.dims();
    let (b, h_q, d) = (qd[0], qd[1], qd[2]);
    let md = k_block_min.dims();
    let (num_blocks, h_kv) = (md[0], md[1]);
    let max_blocks = block_tables.dims()[1];
    let total_items = (b * h_kv * max_blocks) as u64;
    if total_items == 0 {
        return Ok(());
    }
    let kern = compile_kv_fn(ctx, "synop_quest_block_sparse_scores")?;
    let bufs: [&dyn DeviceBuffer; 6] = [
        q_bhd.buffer(),
        k_block_min.buffer(),
        k_block_max.buffer(),
        block_tables.buffer(),
        num_blocks_per_seq.buffer(),
        out.buffer(),
    ];
    let scalars = [
        b as u64,
        h_q as u64,
        h_kv as u64,
        d as u64,
        num_blocks as u64,
        max_blocks as u64,
        scale.to_bits() as u64,
    ];
    // 1 warp (32 lanes) per (b, h_kv, j) output entry; 8 warps (256 threads) per CTA.
    launch_1d(ctx, &kern, total_items * 32, 256, &bufs, &scalars)
}
