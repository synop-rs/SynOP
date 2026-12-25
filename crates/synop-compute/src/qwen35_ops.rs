//! Layer 1 Native Qwen3.5 Hybrid Architecture Compute Primitives (CPU + Fused CUDA NVRTC).
//!
//! Covers all five Qwen3.5-4B hot primitives with exact bit-level parity to official `transformers`:
//! - [`qwen35_rmsnorm_zero_centered`]: `x * rsqrt(mean(x^2) + eps) * (1.0 + weight)`
//! - [`qwen35_rmsnorm_gated`]: `(x * rsqrt(mean(x^2) + eps) * weight) * silu(gate)`
//! - [`qwen35_partial_mrope`]: Interleaved 3D Multimodal RoPE (`mrope_section = [11, 11, 10]`,
//!   `partial_rotary_factor = 0.25`, `rotary_dim = 64`, `pass_dim = 192`)
//! - [`qwen35_causal_conv1d_silu`]: Unified prefill / chunked-prefill / O(1) decode depthwise
//!   causal Conv1d + SiLU with in-place `[B, C, K-1]` ring-buffer state update
//! - [`qwen35_gated_deltanet_recurrence`]: Exact Qwen3.5 Gated DeltaNet recurrence with GVA
//!   (`H_v / H_k`), L2-normalized Q/K (`eps = 1e-6`), `q / sqrt(D_k)`, `g = -exp(A_log) * softplus(a + dt_bias)`,
//!   `beta = sigmoid(b)`, and in-place F32 recurrent state `[B, H_v, D_k, D_v]`

use synop_dtype::ScalarDType;

use crate::backend::{resolve_dispatch_mode, DomainDispatchMode};
use crate::kernels::{qwen35_cpu as qcpu, qwen35_cuda as qcuda};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

/// Zero-centered RMSNorm: `y = x * rsqrt(mean(x^2, -1) + eps) * (1.0 + weight)`.
pub fn qwen35_rmsnorm_zero_centered(
    ctx: &ComputeContext,
    x: &DenseTensor,
    weight: &DenseTensor,
    eps: f32,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x, weight);
    if x.rank() < 1 || weight.rank() != 1 || x.dims()[x.rank() - 1] != weight.dims()[0] {
        return Err(ComputeError::InvalidArgument(
            "qwen35_rmsnorm_zero_centered shape mismatch",
        ));
    }
    let out_dims: Vec<i64> = x.dims()[..x.rank()].iter().map(|&d| d as i64).collect();
    let mut out = DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32)?;
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        qcuda::cuda_qwen35_rmsnorm_zero_centered(ctx, x, weight, eps, &mut out)?;
        return Ok(out);
    }
    qcpu::cpu_qwen35_rmsnorm_zero_centered(ctx.require_cpu_device()?, x, weight, eps, &mut out)?;
    Ok(out)
}

/// SiLU-gated RMSNorm: `y = (x * rsqrt(mean(x^2, -1) + eps) * weight) * silu(gate)`.
pub fn qwen35_rmsnorm_gated(
    ctx: &ComputeContext,
    x: &DenseTensor,
    gate: &DenseTensor,
    weight: &DenseTensor,
    eps: f32,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x, gate, weight);
    if x.dims() != gate.dims() || weight.rank() != 1 || x.dims()[x.rank() - 1] != weight.dims()[0] {
        return Err(ComputeError::InvalidArgument(
            "qwen35_rmsnorm_gated shape mismatch",
        ));
    }
    let out_dims: Vec<i64> = x.dims()[..x.rank()].iter().map(|&d| d as i64).collect();
    let mut out = DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32)?;
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        qcuda::cuda_qwen35_rmsnorm_gated(ctx, x, gate, weight, eps, &mut out)?;
        return Ok(out);
    }
    qcpu::cpu_qwen35_rmsnorm_gated(ctx.require_cpu_device()?, x, gate, weight, eps, &mut out)?;
    Ok(out)
}

/// Applies Qwen3.5 Partial Interleaved 3D MRoPE to `q: [B, H_q, S, D]` and `k: [B, H_kv, S, D]`.
/// `pos_thw` has shape `[3, B, S]` (I32: T, H, W positions; for pure text all 3 rows are identical).
pub fn qwen35_partial_mrope(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    pos_thw: &DenseTensor,
    rotary_dim: usize,
    rope_theta: f32,
    mrope_section: [usize; 3],
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, q, k, pos_thw);
    if q.rank() != 4 || k.rank() != 4 || pos_thw.rank() != 3 {
        return Err(ComputeError::InvalidArgument(
            "qwen35_partial_mrope expects q/k [B,H,S,D] and pos_thw [3,B,S]",
        ));
    }
    let qd = q.dims();
    let kd = k.dims();
    let pd = pos_thw.dims();
    if pd[0] != 3 || pd[1] != qd[0] || pd[2] != qd[2] || kd[0] != qd[0] || kd[2] != qd[2] || kd[3] != qd[3] {
        return Err(ComputeError::InvalidArgument(
            "qwen35_partial_mrope dimension mismatch",
        ));
    }
    if rotary_dim == 0 || rotary_dim > qd[3] || !rotary_dim.is_multiple_of(2) {
        return Err(ComputeError::InvalidArgument(
            "qwen35_partial_mrope requires even 0 < rotary_dim <= head_dim",
        ));
    }
    let q_dims: Vec<i64> = qd[..4].iter().map(|&d| d as i64).collect();
    let k_dims: Vec<i64> = kd[..4].iter().map(|&d| d as i64).collect();
    let mut q_out = DenseTensor::allocate(ctx, &q_dims, ScalarDType::F32)?;
    let mut k_out = DenseTensor::allocate(ctx, &k_dims, ScalarDType::F32)?;
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        qcuda::cuda_qwen35_partial_mrope(
            ctx,
            q,
            k,
            pos_thw,
            rotary_dim,
            rope_theta,
            mrope_section,
            &mut q_out,
            &mut k_out,
        )?;
        return Ok((q_out, k_out));
    }
    qcpu::cpu_qwen35_partial_mrope(
        ctx.require_cpu_device()?,
        q,
        k,
        pos_thw,
        rotary_dim,
        rope_theta,
        mrope_section,
        &mut q_out,
        &mut k_out,
    )?;
    Ok((q_out, k_out))
}

/// Unified causal depthwise Conv1d + SiLU with in-place `[B, C, K-1]` state buffer update.
/// - `x`: `[B, C, S]` (F32)
/// - `weight`: `[C, K]` or `[C, 1, K]` (F32)
/// - `conv_state`: `&mut [B, C, K-1]` (F32, updated in-place to the trailing `K-1` inputs)
pub fn qwen35_causal_conv1d_silu(
    ctx: &ComputeContext,
    x: &DenseTensor,
    weight: &DenseTensor,
    conv_state: &mut DenseTensor,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x, weight);
    ensure_contiguous_mut!(conv_state);
    if x.rank() != 3 || conv_state.rank() != 3 {
        return Err(ComputeError::InvalidArgument(
            "qwen35_causal_conv1d_silu expects x [B,C,S] and conv_state [B,C,K-1]",
        ));
    }
    let xd = x.dims();
    let (b, c, s) = (xd[0], xd[1], xd[2]);
    let k = match weight.rank() {
        2 => {
            if weight.dims()[0] != c {
                return Err(ComputeError::InvalidArgument("conv1d weight channel mismatch"));
            }
            weight.dims()[1]
        }
        3 => {
            if weight.dims()[0] != c || weight.dims()[1] != 1 {
                return Err(ComputeError::InvalidArgument("conv1d weight shape mismatch"));
            }
            weight.dims()[2]
        }
        _ => return Err(ComputeError::InvalidArgument("conv1d weight must be [C,K] or [C,1,K]")),
    };
    if k < 2 || &conv_state.dims()[..3] != &[b, c, k - 1] {
        return Err(ComputeError::InvalidArgument(
            "conv_state shape must be [B, C, K-1]",
        ));
    }
    let mut out = DenseTensor::allocate(ctx, &[b as i64, c as i64, s as i64], ScalarDType::F32)?;
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        qcuda::cuda_qwen35_causal_conv1d_silu(ctx, x, weight, conv_state, k, &mut out)?;
        return Ok(out);
    }
    qcpu::cpu_qwen35_causal_conv1d_silu(ctx.require_cpu_device()?, x, weight, conv_state, k, &mut out)?;
    Ok(out)
}

/// Exact Qwen3.5 Gated DeltaNet recurrence (prefill `S >= 1` and O(1) decode `S == 1`).
///
/// - `q`, `k`: `[B, S, H_k, D_k]` (F32, unnormalized — L2-norm `eps=1e-6` + `q / sqrt(D_k)` fused inside)
/// - `v`: `[B, S, H_v, D_v]` (F32, `H_v % H_k == 0`)
/// - `a`, `b`: `[B, S, H_v]` (F32, pre-activation projections)
/// - `a_log`, `dt_bias`: `[H_v]` (F32)
/// - `state`: `&mut [B, H_v, D_k, D_v]` (F32, updated in-place!)
#[allow(clippy::too_many_arguments)]
pub fn qwen35_gated_deltanet_recurrence(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    a: &DenseTensor,
    b: &DenseTensor,
    a_log: &DenseTensor,
    dt_bias: &DenseTensor,
    state: &mut DenseTensor,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, q, k, v, a, b, a_log, dt_bias);
    ensure_contiguous_mut!(state);
    if q.rank() != 4 || k.rank() != 4 || v.rank() != 4 || a.rank() != 3 || b.rank() != 3 || state.rank() != 4 {
        return Err(ComputeError::InvalidArgument(
            "qwen35_gated_deltanet_recurrence tensor rank mismatch",
        ));
    }
    let qd = q.dims();
    let vd = v.dims();
    let (batch, seq_len, h_k, d_k) = (qd[0], qd[1], qd[2], qd[3]);
    let (h_v, d_v) = (vd[2], vd[3]);
    if &k.dims()[..4] != &qd[..4]
        || vd[0] != batch
        || vd[1] != seq_len
        || &a.dims()[..3] != &[batch, seq_len, h_v]
        || &b.dims()[..3] != &[batch, seq_len, h_v]
        || a_log.dims()[0] != h_v
        || dt_bias.dims()[0] != h_v
        || &state.dims()[..4] != &[batch, h_v, d_k, d_v]
        || h_k == 0
        || !h_v.is_multiple_of(h_k)
    {
        return Err(ComputeError::InvalidArgument(
            "qwen35_gated_deltanet_recurrence shape mismatch",
        ));
    }
    let mut out = DenseTensor::allocate(
        ctx,
        &[batch as i64, seq_len as i64, h_v as i64, d_v as i64],
        ScalarDType::F32,
    )?;
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        qcuda::cuda_qwen35_gated_deltanet_recurrence(
            ctx, q, k, v, a, b, a_log, dt_bias, state, &mut out,
        )?;
        return Ok(out);
    }
    qcpu::cpu_qwen35_gated_deltanet_recurrence(
        ctx.require_cpu_device()?,
        q,
        k,
        v,
        a,
        b,
        a_log,
        dt_bias,
        state,
        &mut out,
    )?;
    Ok(out)
}

/// Direct BF16 or F32 embedding table lookup (`table: [vocab, H]`, `ids: [N] (U32)`) -> F32 `[N, H]`.
/// Avoids casting multi-gigabyte BF16 vocab tables (e.g., Qwen3.5-4B `248320 × 2560`) to F32.
pub fn qwen35_embedding_f32(
    ctx: &ComputeContext,
    table: &DenseTensor,
    ids: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, table, ids);
    if table.rank() != 2 || ids.dtype() != ScalarDType::U32 {
        return Err(ComputeError::InvalidArgument(
            "qwen35_embedding_f32 expects table [vocab, H] (BF16/F32) and U32 ids",
        ));
    }
    let n = ids.numel();
    let hidden = table.dims()[1];
    let mut out = DenseTensor::allocate(ctx, &[n as i64, hidden as i64], ScalarDType::F32)?;
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        qcuda::cuda_qwen35_embedding_f32(ctx, table, ids, &mut out)?;
        return Ok(out);
    }
    qcpu::cpu_qwen35_embedding_f32(ctx.require_cpu_device()?, table, ids, &mut out)?;
    Ok(out)
}
