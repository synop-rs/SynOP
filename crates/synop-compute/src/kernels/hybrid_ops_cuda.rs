//! Layer 1 Fused CUDA NVRTC Launchers for Model-Agnostic Hybrid Sequence & Attention Primitives.

use std::sync::OnceLock;

use synop_hal::{DeviceBuffer, KernelArgs, LaunchGrid};

use crate::kernels::cuda_common::compile_cuda_with_common;
use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

pub const HYBRID_OPS_CUDA_SRC: &str = include_str!("shaders/hybrid_ops.cu");

fn compile_hybrid_fn(
    ctx: &ComputeContext,
    entry: &'static str,
) -> ComputeResult<std::sync::Arc<dyn synop_hal::CompiledKernel>> {
    static FULL_SRC: OnceLock<String> = OnceLock::new();
    compile_cuda_with_common(ctx, &FULL_SRC, HYBRID_OPS_CUDA_SRC, entry)
}

pub fn cuda_rmsnorm_zero_centered(
    ctx: &ComputeContext,
    x: &DenseTensor,
    weight: &DenseTensor,
    eps: f32,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let d = weight.dims()[0];
    let rows = x.numel() / d;
    let kern = compile_hybrid_fn(ctx, "synop_rmsnorm_zc")?;
    let bufs: [&dyn DeviceBuffer; 3] = [x.buffer(), weight.buffer(), out.buffer()];
    let scalars = [rows as u64, d as u64, eps.to_bits() as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(rows.max(1) as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_rmsnorm_gated(
    ctx: &ComputeContext,
    x: &DenseTensor,
    gate: &DenseTensor,
    weight: &DenseTensor,
    eps: f32,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let d = weight.dims()[0];
    let rows = x.numel() / d;
    let kern = compile_hybrid_fn(ctx, "synop_rmsnorm_gated")?;
    let bufs: [&dyn DeviceBuffer; 4] = [x.buffer(), gate.buffer(), weight.buffer(), out.buffer()];
    let scalars = [rows as u64, d as u64, eps.to_bits() as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(rows.max(1) as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_partial_mrope(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    pos_thw: &DenseTensor,
    rotary_dim: usize,
    rope_theta: f32,
    mrope_section: [usize; 3],
    q_out: &mut DenseTensor,
    k_out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q.dims();
    let (batch, h_q, seq_len, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
    let h_kv = k.dims()[1];
    let kern = compile_hybrid_fn(ctx, "synop_partial_mrope_one")?;

    let launch_one = |src: &DenseTensor, dst: &mut DenseTensor, nh: usize| -> ComputeResult<()> {
        let bufs: [&dyn DeviceBuffer; 3] = [src.buffer(), pos_thw.buffer(), dst.buffer()];
        let scalars = [
            batch as u64,
            nh as u64,
            seq_len as u64,
            head_dim as u64,
            rotary_dim as u64,
            rope_theta.to_bits() as u64,
            mrope_section[1] as u64,
            mrope_section[2] as u64,
        ];
        let total = batch * nh * seq_len * head_dim;
        let args = KernelArgs::new(
            LaunchGrid::new_1d(total.div_ceil(256).max(1) as u32, 256),
            &bufs,
            &scalars,
        );
        ctx.device()
            .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
        Ok(())
    };
    launch_one(q, q_out, h_q)?;
    launch_one(k, k_out, h_kv)?;
    Ok(())
}

pub fn cuda_causal_conv1d_silu(
    ctx: &ComputeContext,
    x: &DenseTensor,
    weight: &DenseTensor,
    conv_state: &mut DenseTensor,
    k: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let (batch, channels, seq_len) = (xd[0], xd[1], xd[2]);
    let kern = compile_hybrid_fn(ctx, "synop_causal_conv1d_silu")?;
    let bufs: [&dyn DeviceBuffer; 4] = [x.buffer(), weight.buffer(), conv_state.buffer(), out.buffer()];
    let scalars = [batch as u64, channels as u64, seq_len as u64, k as u64];
    let total = batch * channels;
    let args = KernelArgs::new(
        LaunchGrid::new_1d(total.div_ceil(256).max(1) as u32, 256),
        &bufs,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_gated_deltanet_recurrence(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    a: &DenseTensor,
    b: &DenseTensor,
    a_log: &DenseTensor,
    dt_bias: &DenseTensor,
    state: &mut DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q.dims();
    let vd = v.dims();
    let (batch, seq_len, h_k, d_k) = (qd[0], qd[1], qd[2], qd[3]);
    let (h_v, d_v) = (vd[2], vd[3]);
    let kern = compile_hybrid_fn(ctx, "synop_gated_deltanet_recurrence")?;
    let bufs: [&dyn DeviceBuffer; 9] = [
        q.buffer(),
        k.buffer(),
        v.buffer(),
        a.buffer(),
        b.buffer(),
        a_log.buffer(),
        dt_bias.buffer(),
        state.buffer(),
        out.buffer(),
    ];
    let scalars = [
        batch as u64,
        seq_len as u64,
        h_k as u64,
        h_v as u64,
        d_k as u64,
        d_v as u64,
    ];
    let grid = LaunchGrid::new_1d((batch * h_v).max(1) as u32, d_v.max(d_k).max(1) as u32);
    let args = KernelArgs::new(grid, &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_embedding_gather_f32(
    ctx: &ComputeContext,
    table: &DenseTensor,
    ids: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let vocab = table.dims()[0];
    let hidden = table.dims()[1];
    let n_tokens = ids.numel();
    let fn_name = match table.dtype() {
        synop_dtype::ScalarDType::BF16 => "synop_embedding_bf16_to_f32",
        synop_dtype::ScalarDType::F32 => "synop_embedding_f32",
        _ => {
            return Err(crate::tensor::ComputeError::InvalidArgument(
                "embedding_gather_f32 requires BF16 or F32 embedding table",
            ))
        }
    };
    let kern = compile_hybrid_fn(ctx, fn_name)?;
    let bufs: [&dyn DeviceBuffer; 3] = [table.buffer(), ids.buffer(), out.buffer()];
    let scalars = [n_tokens as u64, vocab as u64, hidden as u64];
    let total = n_tokens * hidden;
    let args = KernelArgs::new(
        LaunchGrid::new_1d(total.div_ceil(256).max(1) as u32, 256),
        &bufs,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_gated_deltaproduct_recurrence(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    a: &DenseTensor,
    b: &DenseTensor,
    a_log: &DenseTensor,
    dt_bias: &DenseTensor,
    allow_neg_eigval: bool,
    state: &mut DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q.dims();
    let vd = v.dims();
    let (batch, seq_len, h_k, d_k) = (qd[0], qd[1], qd[2], qd[3]);
    let (n_h, h_v, d_v) = (vd[2], vd[3], vd[4]);
    if batch == 0 || seq_len == 0 {
        return Ok(());
    }
    let kern = compile_hybrid_fn(ctx, "synop_gated_deltaproduct_recurrence")?;
    let bufs: [&dyn DeviceBuffer; 9] = [
        q.buffer(),
        k.buffer(),
        v.buffer(),
        a.buffer(),
        b.buffer(),
        a_log.buffer(),
        dt_bias.buffer(),
        state.buffer(),
        out.buffer(),
    ];
    let scalars = [
        batch as u64,
        seq_len as u64,
        n_h as u64,
        h_k as u64,
        h_v as u64,
        d_k as u64,
        d_v as u64,
        u64::from(allow_neg_eigval),
    ];
    let block_dim = d_v.max(d_k).clamp(1, 1024) as u32;
    let grid = LaunchGrid::new_1d((batch * h_v).max(1) as u32, block_dim);
    let args = KernelArgs::new(grid, &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_adaln_rmsnorm(
    ctx: &ComputeContext,
    x: &DenseTensor,
    weight: &DenseTensor,
    scale: &DenseTensor,
    shift: &DenseTensor,
    eps: f32,
    scale_per_row: bool,
    shift_per_row: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let d = weight.dims()[0];
    let rows = x.numel() / d;
    if rows == 0 {
        return Ok(());
    }
    let kern = compile_hybrid_fn(ctx, "synop_adaln_rmsnorm")?;
    let bufs: [&dyn DeviceBuffer; 5] = [
        x.buffer(),
        weight.buffer(),
        scale.buffer(),
        shift.buffer(),
        out.buffer(),
    ];
    let scalars = [
        rows as u64,
        d as u64,
        eps.to_bits() as u64,
        u64::from(scale_per_row),
        u64::from(shift_per_row),
    ];
    let args = KernelArgs::new(LaunchGrid::new_1d(rows as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_adaptive_delta_state_update(
    ctx: &ComputeContext,
    state: &DenseTensor,
    proposal: &DenseTensor,
    gate_logits: &DenseTensor,
    base_alpha_raw: &DenseTensor,
    d: usize,
    gate_per_elem: bool,
    alpha_per_dim: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let total = state.numel();
    if total == 0 {
        return Ok(());
    }
    let rows = total / d;
    let kern = compile_hybrid_fn(ctx, "synop_adaptive_delta_update")?;
    let bufs: [&dyn DeviceBuffer; 5] = [
        state.buffer(),
        proposal.buffer(),
        gate_logits.buffer(),
        base_alpha_raw.buffer(),
        out.buffer(),
    ];
    let scalars = [
        rows as u64,
        d as u64,
        u64::from(gate_per_elem),
        u64::from(alpha_per_dim),
    ];
    let args = KernelArgs::new(
        LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
        &bufs,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}
