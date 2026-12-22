//! Zero-Allocation Static-Buffer CPU & CUDA Kernels for `synop-graph`:
//! - Forward & Fused: `FusedAddRmsNorm`, `FusedBiasAct`, `Add`, `Sub`, `Mul`, `Scale`,
//!   `Activation`, `AddBias`, `RmsNorm`, `SwiGlu`, `MatMul` (cuBLASLt / BLIS)
//! - Backward & Loss: `ActivationBwd`, `BiasBwd`, `RmsNormBwd`, `SwiGluBwd`, `MseLossGrad`,
//!   and tiled `MatMul` with `transpose_a = true` — all with ZERO runtime allocations so the
//!   entire forward + rematerialization + backward graph captures cleanly into `CUgraphExec`!

mod cuda_src;
mod elementwise;
mod llm_ops;
mod norm_matmul;

pub use elementwise::{
    activation_bwd_into, activation_into, add_bias_into, add_into, bias_bwd_into,
    fused_bias_act_into, mul_into, scale_into, sub_into,
};
pub use llm_ops::{
    adamw_in_graph_into, causal_sdpa_bwd_into, causal_sdpa_into, ce_loss_grad_into,
    embedding_bwd_into, embedding_into, inc_u32_into, rope_into,
};
pub use norm_matmul::{
    fused_add_rmsnorm_into, matmul_into, mse_loss_grad_into, rmsnorm_bwd_into, rmsnorm_into,
    swiglu_bwd_into, swiglu_into,
};

use synop_compute::{ActivationOp, ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_hal::{CopyEndpoint, KernelSpec};

use cuda_src::CUDA_GRAPH_KERNELS_SRC;

fn compile_g_fn(
    ctx: &ComputeContext,
    entry: &'static str,
) -> ComputeResult<std::sync::Arc<dyn synop_hal::CompiledKernel>> {
    ctx.get_or_compile_source(
        entry,
        entry,
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        CUDA_GRAPH_KERNELS_SRC.as_bytes(),
    )
}

fn act_code(op: ActivationOp) -> u64 {
    op.tag_and_params().0 as u64
}

#[inline]
fn cpu_apply_act(v: f32, op: ActivationOp) -> f32 {
    op.eval_fwd(v)
}

#[inline]
fn cpu_apply_act_deriv(v: f32, op: ActivationOp) -> f32 {
    op.eval_bwd(v, 1.0)
}

#[inline]
fn cpu_f32_ref(t: &DenseTensor, numel: usize) -> ComputeResult<&[f32]> {
    let s = t.as_host_f32()?;
    Ok(&s[..numel])
}

#[inline]
fn write_cpu_f32(ctx: &ComputeContext, out: &DenseTensor, data: &[f32]) -> ComputeResult<()> {
    if out.buffer().as_host_slice().is_none() {
        return Err(ComputeError::InvalidArgument(
            "expected host-accessible output tensor",
        ));
    }
    if data.is_empty() {
        return Ok(());
    }
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_ne_bytes());
    }
    ctx.device().copy_async(
        ctx.stream().as_ref(),
        CopyEndpoint::host_slice(&bytes, false),
        CopyEndpoint::device_buf(out.buffer(), 0),
        bytes.len(),
    )?;
    Ok(())
}

#[inline]
fn write_cpu_u32(ctx: &ComputeContext, out: &DenseTensor, data: &[u32]) -> ComputeResult<()> {
    if out.buffer().as_host_slice().is_none() {
        return Err(ComputeError::InvalidArgument(
            "expected host-accessible output tensor",
        ));
    }
    if data.is_empty() {
        return Ok(());
    }
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_ne_bytes());
    }
    ctx.device().copy_async(
        ctx.stream().as_ref(),
        CopyEndpoint::host_slice(&bytes, false),
        CopyEndpoint::device_buf(out.buffer(), 0),
        bytes.len(),
    )?;
    Ok(())
}
