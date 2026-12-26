//! Layer 1 Model-Agnostic Hybrid Sequence & Attention Compute Primitives (CPU + Fused CUDA NVRTC).
//!
//! Reusable primitives for modern hybrid SSM/DeltaNet/DeltaProduct + GQA/MRoPE and adaptive-delta
//! looped architectures:
//! - [`rmsnorm_zero_centered`]: `x * rsqrt(mean(x^2) + eps) * (1.0 + weight)`
//! - [`rmsnorm_gated`]: `(x * rsqrt(mean(x^2) + eps) * weight) * silu(gate)`
//! - [`adaln_rmsnorm`]: `(x * rsqrt(mean(x^2) + eps) * weight) * (1.0 + scale) + shift`
//! - [`partial_mrope`]: Interleaved 3D Multimodal RoPE (`mrope_section = [11, 11, 10]`,
//!   `partial_rotary_factor = 0.25`, `rotary_dim = 64`, `pass_dim = 192`)
//! - [`causal_conv1d_silu`]: Unified prefill / chunked-prefill / O(1) decode depthwise
//!   causal Conv1d + SiLU with in-place `[B, C, K-1]` ring-buffer state update
//! - [`gated_deltanet_recurrence`]: Exact Gated DeltaNet recurrence with GVA
//!   (`H_v / H_k`), L2-normalized Q/K (`eps = 1e-6`), `q / sqrt(D_k)`, `g = -exp(A_log) * softplus(a + dt_bias)`,
//!   `beta = sigmoid(b)`, and in-place F32 recurrent state `[B, H_v, D_k, D_v]`
//! - [`gated_deltaproduct_recurrence`]: Householder-product linear RNN recurrence with `n_h >= 1`
//!   sequential rank-1 Householder micro-steps per token, optional negative eigenvalues
//!   (`beta = 2 * sigmoid(b)`), GVA (`H_v % H_k == 0`), and in-place F32 state `[B, H_v, D_k, D_v]`
//! - [`adaptive_delta_state_update`]: Gated adaptive-delta state interpolation
//!   `state + sigmoid(gate_logits) * softplus(base_alpha_raw) * (proposal - state)`

use std::borrow::Cow;

use synop_dtype::ScalarDType;

use crate::backend::{
    copy_back_inplace, resolve_dispatch_mode, shared_cpu_bridge_ctx, DomainDispatchMode,
};
use crate::kernels::{hybrid_ops_cpu as hcpu, hybrid_ops_cuda as hcuda};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

/// Zero-centered RMSNorm: `y = x * rsqrt(mean(x^2, -1) + eps) * (1.0 + weight)`.
pub fn rmsnorm_zero_centered(
    ctx: &ComputeContext,
    x: &DenseTensor,
    weight: &DenseTensor,
    eps: f32,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x, weight);
    if x.rank() < 1 || weight.rank() != 1 || x.dims()[x.rank() - 1] != weight.dims()[0] {
        return Err(ComputeError::InvalidArgument(
            "rmsnorm_zero_centered shape mismatch",
        ));
    }
    let out_dims: Vec<i64> = x.dims()[..x.rank()].iter().map(|&d| d as i64).collect();
    let mut out = DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32)?;
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        hcuda::cuda_rmsnorm_zero_centered(ctx, x, weight, eps, &mut out)?;
        return Ok(out);
    }
    hcpu::cpu_rmsnorm_zero_centered(ctx.require_cpu_device()?, x, weight, eps, &mut out)?;
    Ok(out)
}

/// SiLU-gated RMSNorm: `y = (x * rsqrt(mean(x^2, -1) + eps) * weight) * silu(gate)`.
pub fn rmsnorm_gated(
    ctx: &ComputeContext,
    x: &DenseTensor,
    gate: &DenseTensor,
    weight: &DenseTensor,
    eps: f32,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x, gate, weight);
    if x.dims() != gate.dims() || weight.rank() != 1 || x.dims()[x.rank() - 1] != weight.dims()[0] {
        return Err(ComputeError::InvalidArgument(
            "rmsnorm_gated shape mismatch",
        ));
    }
    let out_dims: Vec<i64> = x.dims()[..x.rank()].iter().map(|&d| d as i64).collect();
    let mut out = DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32)?;
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        hcuda::cuda_rmsnorm_gated(ctx, x, gate, weight, eps, &mut out)?;
        return Ok(out);
    }
    hcpu::cpu_rmsnorm_gated(ctx.require_cpu_device()?, x, gate, weight, eps, &mut out)?;
    Ok(out)
}

/// Applies Partial Interleaved 3D MRoPE to `q: [B, H_q, S, D]` and `k: [B, H_kv, S, D]`.
/// `pos_thw` has shape `[3, B, S]` (I32: T, H, W positions; for pure text all 3 rows are identical).
pub fn partial_mrope(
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
            "partial_mrope expects q/k [B,H,S,D] and pos_thw [3,B,S]",
        ));
    }
    let qd = q.dims();
    let kd = k.dims();
    let pd = pos_thw.dims();
    if pd[0] != 3 || pd[1] != qd[0] || pd[2] != qd[2] || kd[0] != qd[0] || kd[2] != qd[2] || kd[3] != qd[3] {
        return Err(ComputeError::InvalidArgument(
            "partial_mrope dimension mismatch",
        ));
    }
    if rotary_dim == 0 || rotary_dim > qd[3] || rotary_dim % 2 != 0 {
        return Err(ComputeError::InvalidArgument(
            "partial_mrope requires even 0 < rotary_dim <= head_dim",
        ));
    }
    let q_dims: Vec<i64> = qd[..4].iter().map(|&d| d as i64).collect();
    let k_dims: Vec<i64> = kd[..4].iter().map(|&d| d as i64).collect();
    let mut q_out = DenseTensor::allocate(ctx, &q_dims, ScalarDType::F32)?;
    let mut k_out = DenseTensor::allocate(ctx, &k_dims, ScalarDType::F32)?;
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        hcuda::cuda_partial_mrope(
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
    hcpu::cpu_partial_mrope(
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
pub fn causal_conv1d_silu(
    ctx: &ComputeContext,
    x: &DenseTensor,
    weight: &DenseTensor,
    conv_state: &mut DenseTensor,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x, weight);
    ensure_contiguous_mut!(conv_state);
    if x.rank() != 3 || conv_state.rank() != 3 {
        return Err(ComputeError::InvalidArgument(
            "causal_conv1d_silu expects x [B,C,S] and conv_state [B,C,K-1]",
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
    if k < 2 || conv_state.dims()[..3] != [b, c, k - 1] {
        return Err(ComputeError::InvalidArgument(
            "conv_state shape must be [B, C, K-1]",
        ));
    }
    let mut out = DenseTensor::allocate(ctx, &[b as i64, c as i64, s as i64], ScalarDType::F32)?;
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        hcuda::cuda_causal_conv1d_silu(ctx, x, weight, conv_state, k, &mut out)?;
        return Ok(out);
    }
    hcpu::cpu_causal_conv1d_silu(ctx.require_cpu_device()?, x, weight, conv_state, k, &mut out)?;
    Ok(out)
}

/// Exact Gated DeltaNet recurrence (prefill `S >= 1` and O(1) decode `S == 1`).
///
/// - `q`, `k`: `[B, S, H_k, D_k]` (F32, unnormalized — L2-norm `eps=1e-6` + `q / sqrt(D_k)` fused inside)
/// - `v`: `[B, S, H_v, D_v]` (F32, `H_v % H_k == 0`)
/// - `a`, `b`: `[B, S, H_v]` (F32, pre-activation projections)
/// - `a_log`, `dt_bias`: `[H_v]` (F32)
/// - `state`: `&mut [B, H_v, D_k, D_v]` (F32, updated in-place!)
#[allow(clippy::too_many_arguments)]
pub fn gated_deltanet_recurrence(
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
            "gated_deltanet_recurrence tensor rank mismatch",
        ));
    }
    let qd = q.dims();
    let vd = v.dims();
    let (batch, seq_len, h_k, d_k) = (qd[0], qd[1], qd[2], qd[3]);
    let (h_v, d_v) = (vd[2], vd[3]);
    if k.dims()[..4] != qd[..4]
        || vd[0] != batch
        || vd[1] != seq_len
        || a.dims()[..3] != [batch, seq_len, h_v]
        || b.dims()[..3] != [batch, seq_len, h_v]
        || a_log.dims()[0] != h_v
        || dt_bias.dims()[0] != h_v
        || state.dims()[..4] != [batch, h_v, d_k, d_v]
        || h_k == 0
        || h_v % h_k != 0
    {
        return Err(ComputeError::InvalidArgument(
            "gated_deltanet_recurrence shape mismatch",
        ));
    }
    let mut out = DenseTensor::allocate(
        ctx,
        &[batch as i64, seq_len as i64, h_v as i64, d_v as i64],
        ScalarDType::F32,
    )?;
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        hcuda::cuda_gated_deltanet_recurrence(
            ctx, q, k, v, a, b, a_log, dt_bias, state, &mut out,
        )?;
        return Ok(out);
    }
    hcpu::cpu_gated_deltanet_recurrence(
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
/// Avoids casting multi-gigabyte BF16 vocab tables (e.g., `248320 × 2560`) to F32.
pub fn embedding_gather_f32(
    ctx: &ComputeContext,
    table: &DenseTensor,
    ids: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, table, ids);
    if table.rank() != 2 || ids.dtype() != ScalarDType::U32 {
        return Err(ComputeError::InvalidArgument(
            "embedding_gather_f32 expects table [vocab, H] (BF16/F32) and U32 ids",
        ));
    }
    let n = ids.numel();
    let hidden = table.dims()[1];
    let mut out = DenseTensor::allocate(ctx, &[n as i64, hidden as i64], ScalarDType::F32)?;
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        hcuda::cuda_embedding_gather_f32(ctx, table, ids, &mut out)?;
        return Ok(out);
    }
    hcpu::cpu_embedding_gather_f32(ctx.require_cpu_device()?, table, ids, &mut out)?;
    Ok(out)
}

#[inline]
fn require_dense_f32(t: &DenseTensor, msg: &'static str) -> ComputeResult<()> {
    if !t.is_dense() || t.dtype() != ScalarDType::F32 {
        return Err(ComputeError::InvalidArgument(msg));
    }
    Ok(())
}

/// Exact Gated DeltaProduct recurrence (Householder-product linear RNN, prefill `S >= 1` and O(1) decode `S == 1`).
///
/// For each `(batch, hv)` (`hk = hv / (H_v / H_k)`) and token `t = 0..S`:
/// 1. `g = -exp(a_log[hv]) * softplus(a[bi, t, hv] + dt_bias[hv])`, `S *= exp(g)`.
/// 2. For `j = 0..n_h`:
///    - `k_hat = L2Norm(k[bi, t, j, hk, :], eps = 1e-6)`
///    - `beta = sigmoid(b[bi, t, j, hv]) * (if allow_neg_eigval { 2.0 } else { 1.0 })`
///    - `kv_mem = S^T k_hat`, `delta = (v[bi, t, j, hv, :] - kv_mem) * beta`, `S += k_hat * delta^T`.
/// 3. `q_hat = L2Norm(q[bi, t, hk, :], eps = 1e-6) / sqrt(D_k)`, `out[bi, t, hv, :] = S^T q_hat`.
///
/// - `q`: `[B, S, H_k, D_k]` (F32, unnormalized)
/// - `k`: `[B, S, n_h, H_k, D_k]` (F32, per-Householder-step keys)
/// - `v`: `[B, S, n_h, H_v, D_v]` (F32, per-Householder-step values, `H_v % H_k == 0`)
/// - `a`: `[B, S, H_v]` (F32, forget-gate pre-activation)
/// - `b`: `[B, S, n_h, H_v]` (F32, per-Householder-step beta pre-activation)
/// - `a_log`, `dt_bias`: `[H_v]` (F32)
/// - `state`: `&mut [B, H_v, D_k, D_v]` (F32, updated in-place)
///
/// Returns `[B, S, H_v, D_v]` (F32).
#[allow(clippy::too_many_arguments)]
pub fn gated_deltaproduct_recurrence(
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
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, q, k, v, a, b, a_log, dt_bias);
    ensure_contiguous_mut!(state);
    if state.is_immutable() {
        return Err(ComputeError::InvalidArgument(
            "gated_deltaproduct_recurrence requires mutable state tensor",
        ));
    }
    const F32_MSG: &str = "gated_deltaproduct_recurrence requires dense F32 tensors";
    require_dense_f32(q, F32_MSG)?;
    require_dense_f32(k, F32_MSG)?;
    require_dense_f32(v, F32_MSG)?;
    require_dense_f32(a, F32_MSG)?;
    require_dense_f32(b, F32_MSG)?;
    require_dense_f32(a_log, F32_MSG)?;
    require_dense_f32(dt_bias, F32_MSG)?;
    require_dense_f32(state, F32_MSG)?;

    if q.rank() != 4
        || k.rank() != 5
        || v.rank() != 5
        || a.rank() != 3
        || b.rank() != 4
        || a_log.rank() != 1
        || dt_bias.rank() != 1
        || state.rank() != 4
    {
        return Err(ComputeError::InvalidArgument(
            "gated_deltaproduct_recurrence tensor rank mismatch",
        ));
    }

    let qd = q.dims();
    let kd = k.dims();
    let vd = v.dims();
    let (batch, seq_len, h_k, d_k) = (qd[0], qd[1], qd[2], qd[3]);
    let n_h = kd[2];
    let (h_v, d_v) = (vd[3], vd[4]);

    if n_h == 0
        || h_k == 0
        || h_v == 0
        || d_k == 0
        || d_v == 0
        || h_v % h_k != 0
        || kd[..5] != [batch, seq_len, n_h, h_k, d_k]
        || vd[..5] != [batch, seq_len, n_h, h_v, d_v]
        || a.dims()[..3] != [batch, seq_len, h_v]
        || b.dims()[..4] != [batch, seq_len, n_h, h_v]
        || a_log.dims()[0] != h_v
        || dt_bias.dims()[0] != h_v
        || state.dims()[..4] != [batch, h_v, d_k, d_v]
    {
        return Err(ComputeError::InvalidArgument(
            "gated_deltaproduct_recurrence shape mismatch",
        ));
    }

    let mut out = DenseTensor::allocate(
        ctx,
        &[batch as i64, seq_len as i64, h_v as i64, d_v as i64],
        ScalarDType::F32,
    )?;
    if batch == 0 || seq_len == 0 {
        return Ok(out);
    }

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            hcuda::cuda_gated_deltaproduct_recurrence(
                ctx,
                q,
                k,
                v,
                a,
                b,
                a_log,
                dt_bias,
                allow_neg_eigval,
                state,
                &mut out,
            )?;
            Ok(out)
        }
        DomainDispatchMode::NativeCpu => {
            hcpu::cpu_gated_deltaproduct_recurrence(
                ctx.require_cpu_device()?,
                q,
                k,
                v,
                a,
                b,
                a_log,
                dt_bias,
                allow_neg_eigval,
                state,
                &mut out,
            )?;
            Ok(out)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let qh = q.to_device(ctx, &cpu)?;
            let kh = k.to_device(ctx, &cpu)?;
            let vh = v.to_device(ctx, &cpu)?;
            let ah = a.to_device(ctx, &cpu)?;
            let bh = b.to_device(ctx, &cpu)?;
            let alogh = a_log.to_device(ctx, &cpu)?;
            let dtbh = dt_bias.to_device(ctx, &cpu)?;
            let mut sh = state.to_device(ctx, &cpu)?;
            let oh = gated_deltaproduct_recurrence(
                &cpu,
                &qh,
                &kh,
                &vh,
                &ah,
                &bh,
                &alogh,
                &dtbh,
                allow_neg_eigval,
                &mut sh,
            )?;
            copy_back_inplace(&cpu, &sh, ctx, state)?;
            oh.to_device(&cpu, ctx)
        }
    }
}

fn resolve_adaln_modulation<'a>(
    ctx: &ComputeContext,
    param: &'a DenseTensor,
    x_dims: &[usize],
    out_dims: &[i64],
    d: usize,
    rows: usize,
) -> ComputeResult<(Cow<'a, DenseTensor>, bool)> {
    require_dense_f32(param, "adaln_rmsnorm requires dense F32 tensors")?;
    let pr = param.rank();
    let xr = x_dims.len();
    if pr == 0 || pr > xr {
        return Err(ComputeError::InvalidArgument(
            "adaln_rmsnorm scale/shift rank mismatch",
        ));
    }
    let pd = param.dims();
    if pd[pr - 1] != d {
        return Err(ComputeError::InvalidArgument(
            "adaln_rmsnorm scale/shift last dimension mismatch",
        ));
    }
    if pr == xr && &pd[..pr] == x_dims {
        let single_row = x_dims[..xr - 1].iter().all(|&dim| dim == 1);
        return Ok((Cow::Borrowed(param), !single_row));
    }
    if pd[..pr - 1].iter().all(|&dim| dim == 1) {
        return Ok((Cow::Borrowed(param), false));
    }
    let pad = xr - pr;
    for i in 0..(pr - 1) {
        let p_dim = pd[i];
        let x_dim = x_dims[pad + i];
        if p_dim != 1 && p_dim != x_dim {
            return Err(ComputeError::InvalidArgument(
                "adaln_rmsnorm scale/shift shape not broadcastable to x",
            ));
        }
    }
    if rows == 0 {
        return Ok((Cow::Borrowed(param), false));
    }
    let expanded = param.expand_view(out_dims)?.contiguous(ctx)?;
    Ok((Cow::Owned(expanded), true))
}

/// AdaLN-modulated RMSNorm:
/// `y = (x * rsqrt(mean(x^2, -1) + eps) * weight) * (1.0 + scale) + shift`.
///
/// - `x`: `[..., D]` (F32)
/// - `weight`: `[D]` (F32)
/// - `scale`: `[D]` or `[..., D]` matching `x` leading dims (or broadcastable `[1, ..., D]`) (F32)
/// - `shift`: `[D]` or matching/broadcastable `[..., D]` shape (F32)
/// - `eps`: finite non-negative epsilon
pub fn adaln_rmsnorm(
    ctx: &ComputeContext,
    x: &DenseTensor,
    weight: &DenseTensor,
    scale: &DenseTensor,
    shift: &DenseTensor,
    eps: f32,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x, weight, scale, shift);
    if !eps.is_finite() || eps < 0.0 {
        return Err(ComputeError::InvalidArgument(
            "adaln_rmsnorm requires finite non-negative eps",
        ));
    }
    const F32_MSG: &str = "adaln_rmsnorm requires dense F32 tensors";
    require_dense_f32(x, F32_MSG)?;
    require_dense_f32(weight, F32_MSG)?;
    if x.rank() < 1 || weight.rank() != 1 {
        return Err(ComputeError::InvalidArgument(
            "adaln_rmsnorm expects x [..., D] and weight [D]",
        ));
    }
    let xr = x.rank();
    let xd = x.dims();
    let x_dims = &xd[..xr];
    let d = x_dims[xr - 1];
    if d == 0 || weight.dims()[0] != d {
        return Err(ComputeError::InvalidArgument(
            "adaln_rmsnorm hidden dimension mismatch",
        ));
    }
    let rows = x.numel() / d;
    let out_dims: Vec<i64> = x_dims.iter().map(|&dim| dim as i64).collect();
    let (scale_buf, scale_per_row) =
        resolve_adaln_modulation(ctx, scale, x_dims, &out_dims, d, rows)?;
    let (shift_buf, shift_per_row) =
        resolve_adaln_modulation(ctx, shift, x_dims, &out_dims, d, rows)?;

    let mut out = DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32)?;
    if rows == 0 {
        return Ok(out);
    }

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            hcuda::cuda_adaln_rmsnorm(
                ctx,
                x,
                weight,
                scale_buf.as_ref(),
                shift_buf.as_ref(),
                eps,
                scale_per_row,
                shift_per_row,
                &mut out,
            )?;
            Ok(out)
        }
        DomainDispatchMode::NativeCpu => {
            hcpu::cpu_adaln_rmsnorm(
                ctx.require_cpu_device()?,
                x,
                weight,
                scale_buf.as_ref(),
                shift_buf.as_ref(),
                eps,
                scale_per_row,
                shift_per_row,
                &mut out,
            )?;
            Ok(out)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let xh = x.to_device(ctx, &cpu)?;
            let wh = weight.to_device(ctx, &cpu)?;
            let sch = scale_buf.as_ref().to_device(ctx, &cpu)?;
            let shh = shift_buf.as_ref().to_device(ctx, &cpu)?;
            adaln_rmsnorm(&cpu, &xh, &wh, &sch, &shh, eps)?.to_device(&cpu, ctx)
        }
    }
}

/// Adaptive-delta gated state update:
/// `out = state + sigmoid(gate_logits) * softplus(base_alpha_raw) * (proposal - state)`
/// where `softplus(u) = if u > 20.0 { u } else if u < -20.0 { exp(u) } else { ln(1 + exp(u)) }`.
///
/// - `state`: `[..., D]` (F32)
/// - `proposal`: `[..., D]` (F32, exact same shape as `state`)
/// - `gate_logits`: `[..., 1]` or `[..., D]` (F32, identical leading dims as `state`)
/// - `base_alpha_raw`: `[1]` or `[D]` (F32)
pub fn adaptive_delta_state_update(
    ctx: &ComputeContext,
    state: &DenseTensor,
    proposal: &DenseTensor,
    gate_logits: &DenseTensor,
    base_alpha_raw: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, state, proposal, gate_logits, base_alpha_raw);
    const F32_MSG: &str = "adaptive_delta_state_update requires dense F32 tensors";
    require_dense_f32(state, F32_MSG)?;
    require_dense_f32(proposal, F32_MSG)?;
    require_dense_f32(gate_logits, F32_MSG)?;
    require_dense_f32(base_alpha_raw, F32_MSG)?;

    let rank = state.rank();
    if rank < 1
        || proposal.rank() != rank
        || gate_logits.rank() != rank
        || base_alpha_raw.rank() != 1
    {
        return Err(ComputeError::InvalidArgument(
            "adaptive_delta_state_update tensor rank mismatch",
        ));
    }

    let sd = state.dims();
    let pd = proposal.dims();
    let gd = gate_logits.dims();
    let d = sd[rank - 1];
    if d == 0 || pd[..rank] != sd[..rank] || gd[..rank - 1] != sd[..rank - 1] {
        return Err(ComputeError::InvalidArgument(
            "adaptive_delta_state_update shape mismatch",
        ));
    }

    let gate_d = gd[rank - 1];
    if gate_d != 1 && gate_d != d {
        return Err(ComputeError::InvalidArgument(
            "adaptive_delta_state_update gate_logits last dim must be 1 or D",
        ));
    }

    let alpha_n = base_alpha_raw.dims()[0];
    if alpha_n != 1 && alpha_n != d {
        return Err(ComputeError::InvalidArgument(
            "adaptive_delta_state_update base_alpha_raw shape must be [1] or [D]",
        ));
    }

    let gate_per_elem = gate_d == d && d > 1;
    let alpha_per_dim = alpha_n == d && d > 1;
    let out_dims: Vec<i64> = sd[..rank].iter().map(|&dim| dim as i64).collect();
    let mut out = DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32)?;
    if state.numel() == 0 {
        return Ok(out);
    }

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            hcuda::cuda_adaptive_delta_state_update(
                ctx,
                state,
                proposal,
                gate_logits,
                base_alpha_raw,
                d,
                gate_per_elem,
                alpha_per_dim,
                &mut out,
            )?;
            Ok(out)
        }
        DomainDispatchMode::NativeCpu => {
            hcpu::cpu_adaptive_delta_state_update(
                ctx.require_cpu_device()?,
                state,
                proposal,
                gate_logits,
                base_alpha_raw,
                d,
                gate_per_elem,
                alpha_per_dim,
                &mut out,
            )?;
            Ok(out)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let sh = state.to_device(ctx, &cpu)?;
            let ph = proposal.to_device(ctx, &cpu)?;
            let gh = gate_logits.to_device(ctx, &cpu)?;
            let ah = base_alpha_raw.to_device(ctx, &cpu)?;
            adaptive_delta_state_update(&cpu, &sh, &ph, &gh, &ah)?.to_device(&cpu, ctx)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::hybrid_ops_cuda::HYBRID_OPS_CUDA_SRC;
    use crate::ops::rmsnorm;

    fn pseudo_vec(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u1 = (((s >> 11) as f64) / ((1u64 << 53) as f64)).clamp(1e-7, 1.0 - 1e-7);
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u2 = ((s >> 11) as f64) / ((1u64 << 53) as f64);
                ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
            })
            .collect()
    }

    fn ref_softplus_f64(u: f64) -> f64 {
        if u > 20.0 {
            u
        } else if u < -20.0 {
            u.exp()
        } else {
            (1.0 + u.exp()).ln()
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ref_gated_deltaproduct_f64(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        a: &[f32],
        b: &[f32],
        a_log: &[f32],
        dt_bias: &[f32],
        allow_neg_eigval: bool,
        batch: usize,
        seq_len: usize,
        n_h: usize,
        h_k: usize,
        h_v: usize,
        d_k: usize,
        d_v: usize,
        state: &mut [f64],
    ) -> Vec<f64> {
        let gva = h_v / h_k;
        let q_scale = 1.0 / (d_k as f64).sqrt();
        let beta_scale = if allow_neg_eigval { 2.0 } else { 1.0 };
        let mut out = vec![0.0f64; batch * seq_len * h_v * d_v];
        for bi in 0..batch {
            for hv in 0..h_v {
                let hk = hv / gva;
                let neg_exp_a = -(a_log[hv] as f64).exp();
                let dtb = dt_bias[hv] as f64;
                let s_off = (bi * h_v + hv) * d_k * d_v;
                for t in 0..seq_len {
                    let bt = bi * seq_len + t;
                    let a_off = bt * h_v + hv;
                    let g = neg_exp_a * ref_softplus_f64(a[a_off] as f64 + dtb);
                    let decay = g.exp();
                    for idx in 0..(d_k * d_v) {
                        state[s_off + idx] *= decay;
                    }
                    for j in 0..n_h {
                        let btj = bt * n_h + j;
                        let k_off = (btj * h_k + hk) * d_k;
                        let v_off = (btj * h_v + hv) * d_v;
                        let b_off = btj * h_v + hv;
                        let mut ksq = 0.0f64;
                        for dk in 0..d_k {
                            let kv = k[k_off + dk] as f64;
                            ksq += kv * kv;
                        }
                        let inv_k = 1.0 / (ksq + 1e-6).sqrt();
                        let k_hat: Vec<f64> =
                            (0..d_k).map(|dk| (k[k_off + dk] as f64) * inv_k).collect();
                        let beta = (1.0 / (1.0 + (-(b[b_off] as f64)).exp())) * beta_scale;
                        let mut kv_mem = vec![0.0f64; d_v];
                        for dk in 0..d_k {
                            for dv in 0..d_v {
                                kv_mem[dv] += state[s_off + dk * d_v + dv] * k_hat[dk];
                            }
                        }
                        for dk in 0..d_k {
                            for dv in 0..d_v {
                                let delta = (v[v_off + dv] as f64 - kv_mem[dv]) * beta;
                                state[s_off + dk * d_v + dv] += k_hat[dk] * delta;
                            }
                        }
                    }
                    let q_off = (bt * h_k + hk) * d_k;
                    let mut qsq = 0.0f64;
                    for dk in 0..d_k {
                        let qv = q[q_off + dk] as f64;
                        qsq += qv * qv;
                    }
                    let inv_q = q_scale / (qsq + 1e-6).sqrt();
                    let o_off = (bt * h_v + hv) * d_v;
                    for dk in 0..d_k {
                        let qh = (q[q_off + dk] as f64) * inv_q;
                        for dv in 0..d_v {
                            out[o_off + dv] += state[s_off + dk * d_v + dv] * qh;
                        }
                    }
                }
            }
        }
        out
    }

    #[test]
    fn test_gated_deltaproduct_nh1_matches_deltanet_prefill_and_decode() {
        let ctx = ComputeContext::cpu(4).unwrap();
        let (batch, seq_len, h_k, h_v, d_k, d_v) = (2usize, 6, 2, 6, 16, 12);
        let q_d = pseudo_vec(batch * seq_len * h_k * d_k, 101);
        let k_d = pseudo_vec(batch * seq_len * h_k * d_k, 102);
        let v_d = pseudo_vec(batch * seq_len * h_v * d_v, 103);
        let a_d = pseudo_vec(batch * seq_len * h_v, 104);
        let b_d = pseudo_vec(batch * seq_len * h_v, 105);
        let alog_d = pseudo_vec(h_v, 106);
        let dtb_d = pseudo_vec(h_v, 107);

        let qt = DenseTensor::from_f32_slice(
            &ctx,
            &[batch as i64, seq_len as i64, h_k as i64, d_k as i64],
            &q_d,
        )
        .unwrap();
        let kt_dn = DenseTensor::from_f32_slice(
            &ctx,
            &[batch as i64, seq_len as i64, h_k as i64, d_k as i64],
            &k_d,
        )
        .unwrap();
        let vt_dn = DenseTensor::from_f32_slice(
            &ctx,
            &[batch as i64, seq_len as i64, h_v as i64, d_v as i64],
            &v_d,
        )
        .unwrap();
        let at = DenseTensor::from_f32_slice(
            &ctx,
            &[batch as i64, seq_len as i64, h_v as i64],
            &a_d,
        )
        .unwrap();
        let bt_dn = DenseTensor::from_f32_slice(
            &ctx,
            &[batch as i64, seq_len as i64, h_v as i64],
            &b_d,
        )
        .unwrap();
        let kt_dp = DenseTensor::from_f32_slice(
            &ctx,
            &[batch as i64, seq_len as i64, 1, h_k as i64, d_k as i64],
            &k_d,
        )
        .unwrap();
        let vt_dp = DenseTensor::from_f32_slice(
            &ctx,
            &[batch as i64, seq_len as i64, 1, h_v as i64, d_v as i64],
            &v_d,
        )
        .unwrap();
        let bt_dp = DenseTensor::from_f32_slice(
            &ctx,
            &[batch as i64, seq_len as i64, 1, h_v as i64],
            &b_d,
        )
        .unwrap();
        let alogt = DenseTensor::from_f32_slice(&ctx, &[h_v as i64], &alog_d).unwrap();
        let dtbt = DenseTensor::from_f32_slice(&ctx, &[h_v as i64], &dtb_d).unwrap();

        let state_shape = [batch as i64, h_v as i64, d_k as i64, d_v as i64];
        let mut s_dn = DenseTensor::zeros(&ctx, &state_shape, ScalarDType::F32).unwrap();
        let mut s_dp = DenseTensor::zeros(&ctx, &state_shape, ScalarDType::F32).unwrap();
        let mut s_step = DenseTensor::zeros(&ctx, &state_shape, ScalarDType::F32).unwrap();

        let o_dn = gated_deltanet_recurrence(
            &ctx, &qt, &kt_dn, &vt_dn, &at, &bt_dn, &alogt, &dtbt, &mut s_dn,
        )
        .unwrap();
        let o_dp = gated_deltaproduct_recurrence(
            &ctx, &qt, &kt_dp, &vt_dp, &at, &bt_dp, &alogt, &dtbt, false, &mut s_dp,
        )
        .unwrap();

        let dn_vals = o_dn.as_host_f32().unwrap();
        let dp_vals = o_dp.as_host_f32().unwrap();
        for (i, (&x, &y)) in dn_vals.iter().zip(dp_vals.iter()).enumerate() {
            assert!(
                (x - y).abs() < 1e-5,
                "prefill mismatch at {i}: deltanet={x}, deltaproduct={y}"
            );
        }
        for (i, (&x, &y)) in s_dn
            .as_host_f32()
            .unwrap()
            .iter()
            .zip(s_dp.as_host_f32().unwrap().iter())
            .enumerate()
        {
            assert!(
                (x - y).abs() < 1e-5,
                "prefill state mismatch at {i}: deltanet={x}, deltaproduct={y}"
            );
        }

        // Sequential 1-token decode equivalence
        for t in 0..seq_len {
            let mut qt_s = Vec::with_capacity(batch * h_k * d_k);
            let mut kt_s = Vec::with_capacity(batch * h_k * d_k);
            let mut vt_s = Vec::with_capacity(batch * h_v * d_v);
            let mut at_s = Vec::with_capacity(batch * h_v);
            let mut bt_s = Vec::with_capacity(batch * h_v);
            for bi in 0..batch {
                let qko = (bi * seq_len + t) * h_k * d_k;
                qt_s.extend_from_slice(&q_d[qko..qko + h_k * d_k]);
                kt_s.extend_from_slice(&k_d[qko..qko + h_k * d_k]);
                let vo = (bi * seq_len + t) * h_v * d_v;
                vt_s.extend_from_slice(&v_d[vo..vo + h_v * d_v]);
                let abo = (bi * seq_len + t) * h_v;
                at_s.extend_from_slice(&a_d[abo..abo + h_v]);
                bt_s.extend_from_slice(&b_d[abo..abo + h_v]);
            }
            let q1 = DenseTensor::from_f32_slice(
                &ctx,
                &[batch as i64, 1, h_k as i64, d_k as i64],
                &qt_s,
            )
            .unwrap();
            let k1 = DenseTensor::from_f32_slice(
                &ctx,
                &[batch as i64, 1, 1, h_k as i64, d_k as i64],
                &kt_s,
            )
            .unwrap();
            let v1 = DenseTensor::from_f32_slice(
                &ctx,
                &[batch as i64, 1, 1, h_v as i64, d_v as i64],
                &vt_s,
            )
            .unwrap();
            let a1 = DenseTensor::from_f32_slice(&ctx, &[batch as i64, 1, h_v as i64], &at_s)
                .unwrap();
            let b1 =
                DenseTensor::from_f32_slice(&ctx, &[batch as i64, 1, 1, h_v as i64], &bt_s)
                    .unwrap();
            let o1 = gated_deltaproduct_recurrence(
                &ctx, &q1, &k1, &v1, &a1, &b1, &alogt, &dtbt, false, &mut s_step,
            )
            .unwrap();
            let os1 = o1.as_host_f32().unwrap();
            for bi in 0..batch {
                let fo = (bi * seq_len + t) * h_v * d_v;
                let so = bi * h_v * d_v;
                for i in 0..(h_v * d_v) {
                    assert!(
                        (os1[so + i] - dn_vals[fo + i]).abs() < 1e-5,
                        "decode mismatch at t={t}, bi={bi}, i={i}: step={}, prefill={}",
                        os1[so + i],
                        dn_vals[fo + i]
                    );
                }
            }
        }
        for (i, (&x, &y)) in s_dn
            .as_host_f32()
            .unwrap()
            .iter()
            .zip(s_step.as_host_f32().unwrap().iter())
            .enumerate()
        {
            assert!(
                (x - y).abs() < 1e-5,
                "decode final state mismatch at {i}: deltanet={x}, step={y}"
            );
        }
    }

    #[test]
    fn test_gated_deltaproduct_nh3_neg_eigval_gva_decode_and_norm_bound() {
        let ctx = ComputeContext::cpu(4).unwrap();
        let (batch, seq_len, n_h, h_k, h_v, d_k, d_v) = (2usize, 32, 3, 4, 12, 8, 4);
        let q_d = pseudo_vec(batch * seq_len * h_k * d_k, 201);
        let k_d = pseudo_vec(batch * seq_len * n_h * h_k * d_k, 202);
        let v_d = pseudo_vec(batch * seq_len * n_h * h_v * d_v, 203);
        // Very weak forget decay so stability tests actual Householder reflections (beta in (1, 2))
        let a_d: Vec<f32> = pseudo_vec(batch * seq_len * h_v, 204)
            .into_iter()
            .map(|x| x * 0.25 - 3.0)
            .collect();
        // Positive pre-activations -> sigmoid(b) > 0.5 -> beta = 2 * sigmoid(b) > 1.0 (negative eigenvalues!)
        let b_d: Vec<f32> = pseudo_vec(batch * seq_len * n_h * h_v, 205)
            .into_iter()
            .map(|x| x.abs() + 0.8)
            .collect();
        let alog_d = vec![-2.5f32; h_v];
        let dtb_d = vec![-1.0f32; h_v];

        let qt = DenseTensor::from_f32_slice(
            &ctx,
            &[batch as i64, seq_len as i64, h_k as i64, d_k as i64],
            &q_d,
        )
        .unwrap();
        let kt = DenseTensor::from_f32_slice(
            &ctx,
            &[
                batch as i64,
                seq_len as i64,
                n_h as i64,
                h_k as i64,
                d_k as i64,
            ],
            &k_d,
        )
        .unwrap();
        let vt = DenseTensor::from_f32_slice(
            &ctx,
            &[
                batch as i64,
                seq_len as i64,
                n_h as i64,
                h_v as i64,
                d_v as i64,
            ],
            &v_d,
        )
        .unwrap();
        let at = DenseTensor::from_f32_slice(
            &ctx,
            &[batch as i64, seq_len as i64, h_v as i64],
            &a_d,
        )
        .unwrap();
        let bt = DenseTensor::from_f32_slice(
            &ctx,
            &[batch as i64, seq_len as i64, n_h as i64, h_v as i64],
            &b_d,
        )
        .unwrap();
        let alogt = DenseTensor::from_f32_slice(&ctx, &[h_v as i64], &alog_d).unwrap();
        let dtbt = DenseTensor::from_f32_slice(&ctx, &[h_v as i64], &dtb_d).unwrap();

        let state_shape = [batch as i64, h_v as i64, d_k as i64, d_v as i64];
        let mut s_full = DenseTensor::zeros(&ctx, &state_shape, ScalarDType::F32).unwrap();
        let o_full = gated_deltaproduct_recurrence(
            &ctx,
            &qt,
            &kt,
            &vt,
            &at,
            &bt,
            &alogt,
            &dtbt,
            true,
            &mut s_full,
        )
        .unwrap();
        let of = o_full.as_host_f32().unwrap();

        // Cross-check against independent f64 reference
        let mut ref_state = vec![0.0f64; batch * h_v * d_k * d_v];
        let ref_out = ref_gated_deltaproduct_f64(
            &q_d,
            &k_d,
            &v_d,
            &a_d,
            &b_d,
            &alog_d,
            &dtb_d,
            true,
            batch,
            seq_len,
            n_h,
            h_k,
            h_v,
            d_k,
            d_v,
            &mut ref_state,
        );
        for (i, (&got, &want)) in of.iter().zip(ref_out.iter()).enumerate() {
            assert!(
                (got as f64 - want).abs() < 1e-4,
                "f64 ref mismatch at {i}: got={got}, want={want}"
            );
        }

        // Sequential 1-token decode equivalence + Frobenius norm boundedness across all 32 tokens
        let mut s_step = DenseTensor::zeros(&ctx, &state_shape, ScalarDType::F32).unwrap();
        let mut max_frob = 0.0f32;
        for t in 0..seq_len {
            let mut qt_s = Vec::with_capacity(batch * h_k * d_k);
            let mut kt_s = Vec::with_capacity(batch * n_h * h_k * d_k);
            let mut vt_s = Vec::with_capacity(batch * n_h * h_v * d_v);
            let mut at_s = Vec::with_capacity(batch * h_v);
            let mut bt_s = Vec::with_capacity(batch * n_h * h_v);
            for bi in 0..batch {
                let qo = (bi * seq_len + t) * h_k * d_k;
                qt_s.extend_from_slice(&q_d[qo..qo + h_k * d_k]);
                let ko = (bi * seq_len + t) * n_h * h_k * d_k;
                kt_s.extend_from_slice(&k_d[ko..ko + n_h * h_k * d_k]);
                let vo = (bi * seq_len + t) * n_h * h_v * d_v;
                vt_s.extend_from_slice(&v_d[vo..vo + n_h * h_v * d_v]);
                let ao = (bi * seq_len + t) * h_v;
                at_s.extend_from_slice(&a_d[ao..ao + h_v]);
                let bo = (bi * seq_len + t) * n_h * h_v;
                bt_s.extend_from_slice(&b_d[bo..bo + n_h * h_v]);
            }
            let q1 = DenseTensor::from_f32_slice(
                &ctx,
                &[batch as i64, 1, h_k as i64, d_k as i64],
                &qt_s,
            )
            .unwrap();
            let k1 = DenseTensor::from_f32_slice(
                &ctx,
                &[batch as i64, 1, n_h as i64, h_k as i64, d_k as i64],
                &kt_s,
            )
            .unwrap();
            let v1 = DenseTensor::from_f32_slice(
                &ctx,
                &[batch as i64, 1, n_h as i64, h_v as i64, d_v as i64],
                &vt_s,
            )
            .unwrap();
            let a1 = DenseTensor::from_f32_slice(&ctx, &[batch as i64, 1, h_v as i64], &at_s)
                .unwrap();
            let b1 = DenseTensor::from_f32_slice(
                &ctx,
                &[batch as i64, 1, n_h as i64, h_v as i64],
                &bt_s,
            )
            .unwrap();
            let o1 = gated_deltaproduct_recurrence(
                &ctx,
                &q1,
                &k1,
                &v1,
                &a1,
                &b1,
                &alogt,
                &dtbt,
                true,
                &mut s_step,
            )
            .unwrap();
            let os1 = o1.as_host_f32().unwrap();
            assert!(os1.iter().all(|v| v.is_finite()));
            for bi in 0..batch {
                let fo = (bi * seq_len + t) * h_v * d_v;
                let so = bi * h_v * d_v;
                for i in 0..(h_v * d_v) {
                    assert!(
                        (os1[so + i] - of[fo + i]).abs() < 1e-5,
                        "nh=3 decode mismatch at t={t}, bi={bi}, i={i}: step={}, prefill={}",
                        os1[so + i],
                        of[fo + i]
                    );
                }
            }
            let st_slice = s_step.as_host_f32().unwrap();
            assert!(st_slice.iter().all(|v| v.is_finite()));
            let frob = st_slice.iter().map(|&x| x * x).sum::<f32>().sqrt();
            assert!(frob.is_finite(), "Frobenius norm non-finite at t={t}");
            if frob > max_frob {
                max_frob = frob;
            }
        }
        // State stays well-bounded (non-exploding) across 32 tokens with n_h=3 and beta in (1, 2)
        assert!(
            max_frob > 0.0 && max_frob < 500.0,
            "unexpected state Frobenius norm bound: {max_frob}"
        );
        for (i, (&x, &y)) in s_full
            .as_host_f32()
            .unwrap()
            .iter()
            .zip(s_step.as_host_f32().unwrap().iter())
            .enumerate()
        {
            assert!(
                (x - y).abs() < 1e-5,
                "nh=3 final state mismatch at {i}: full={x}, step={y}"
            );
        }
    }

    #[test]
    fn test_gated_deltaproduct_validation_and_cuda_symbols() {
        let ctx = ComputeContext::cpu(2).unwrap();
        let q = DenseTensor::zeros(&ctx, &[1, 2, 2, 4], ScalarDType::F32).unwrap();
        let k = DenseTensor::zeros(&ctx, &[1, 2, 2, 2, 4], ScalarDType::F32).unwrap();
        let v = DenseTensor::zeros(&ctx, &[1, 2, 2, 4, 4], ScalarDType::F32).unwrap();
        let a = DenseTensor::zeros(&ctx, &[1, 2, 4], ScalarDType::F32).unwrap();
        let b = DenseTensor::zeros(&ctx, &[1, 2, 2, 4], ScalarDType::F32).unwrap();
        let alog = DenseTensor::zeros(&ctx, &[4], ScalarDType::F32).unwrap();
        let dtb = DenseTensor::zeros(&ctx, &[4], ScalarDType::F32).unwrap();
        let mut st = DenseTensor::zeros(&ctx, &[1, 4, 4, 4], ScalarDType::F32).unwrap();

        // Non-divisible H_v / H_k
        let v_bad_gva = DenseTensor::zeros(&ctx, &[1, 2, 2, 3, 4], ScalarDType::F32).unwrap();
        let a_bad = DenseTensor::zeros(&ctx, &[1, 2, 3], ScalarDType::F32).unwrap();
        let b_bad = DenseTensor::zeros(&ctx, &[1, 2, 2, 3], ScalarDType::F32).unwrap();
        let alog_bad = DenseTensor::zeros(&ctx, &[3], ScalarDType::F32).unwrap();
        let dtb_bad = DenseTensor::zeros(&ctx, &[3], ScalarDType::F32).unwrap();
        let mut st_bad = DenseTensor::zeros(&ctx, &[1, 3, 4, 4], ScalarDType::F32).unwrap();
        assert!(gated_deltaproduct_recurrence(
            &ctx, &q, &k, &v_bad_gva, &a_bad, &b_bad, &alog_bad, &dtb_bad, false, &mut st_bad,
        )
        .is_err());

        // n_h == 0 rejected
        let k_zero_nh = DenseTensor::zeros(&ctx, &[1, 2, 0, 2, 4], ScalarDType::F32).unwrap();
        let v_zero_nh = DenseTensor::zeros(&ctx, &[1, 2, 0, 4, 4], ScalarDType::F32).unwrap();
        let b_zero_nh = DenseTensor::zeros(&ctx, &[1, 2, 0, 4], ScalarDType::F32).unwrap();
        assert!(gated_deltaproduct_recurrence(
            &ctx, &q, &k_zero_nh, &v_zero_nh, &a, &b_zero_nh, &alog, &dtb, false, &mut st,
        )
        .is_err());

        // Non-F32 dtype rejected
        let q_bf16 = q.cast(&ctx, ScalarDType::BF16).unwrap();
        assert!(gated_deltaproduct_recurrence(
            &ctx, &q_bf16, &k, &v, &a, &b, &alog, &dtb, false, &mut st,
        )
        .is_err());

        // Immutable state rejected
        let mut st_imm = DenseTensor::zeros(&ctx, &[1, 4, 4, 4], ScalarDType::F32)
            .unwrap()
            .into_immutable();
        assert!(gated_deltaproduct_recurrence(
            &ctx, &q, &k, &v, &a, &b, &alog, &dtb, false, &mut st_imm,
        )
        .is_err());

        // Verify all 3 CUDA entry points are embedded in HYBRID_OPS_CUDA_SRC
        assert!(HYBRID_OPS_CUDA_SRC.contains("synop_gated_deltaproduct_recurrence"));
        assert!(HYBRID_OPS_CUDA_SRC.contains("synop_adaln_rmsnorm"));
        assert!(HYBRID_OPS_CUDA_SRC.contains("synop_adaptive_delta_update"));
    }

    #[test]
    fn test_adaln_rmsnorm_identity_matches_rmsnorm() {
        let ctx = ComputeContext::cpu(4).unwrap();
        let (b, s, d) = (2usize, 5, 32);
        let x_d = pseudo_vec(b * s * d, 301);
        let w_d = pseudo_vec(d, 302);
        let xt = DenseTensor::from_f32_slice(&ctx, &[b as i64, s as i64, d as i64], &x_d).unwrap();
        let wt = DenseTensor::from_f32_slice(&ctx, &[d as i64], &w_d).unwrap();
        let eps = 1e-6f32;

        let (y_rms, _rstd) = rmsnorm(&ctx, &xt, &wt, eps).unwrap();
        let rms_vals = y_rms.as_host_f32().unwrap();

        // 1D zero scale/shift
        let zero_1d = DenseTensor::zeros(&ctx, &[d as i64], ScalarDType::F32).unwrap();
        let y_id_1d = adaln_rmsnorm(&ctx, &xt, &wt, &zero_1d, &zero_1d, eps).unwrap();
        for (i, (&got, &want)) in y_id_1d
            .as_host_f32()
            .unwrap()
            .iter()
            .zip(rms_vals.iter())
            .enumerate()
        {
            assert!(
                (got - want).abs() < 1e-5,
                "1D zero AdaLN mismatch at {i}: got={got}, rms={want}"
            );
        }

        // Per-row zero scale/shift
        let zero_3d =
            DenseTensor::zeros(&ctx, &[b as i64, s as i64, d as i64], ScalarDType::F32).unwrap();
        let y_id_3d = adaln_rmsnorm(&ctx, &xt, &wt, &zero_3d, &zero_3d, eps).unwrap();
        for (i, (&got, &want)) in y_id_3d
            .as_host_f32()
            .unwrap()
            .iter()
            .zip(rms_vals.iter())
            .enumerate()
        {
            assert!(
                (got - want).abs() < 1e-5,
                "per-row zero AdaLN mismatch at {i}: got={got}, rms={want}"
            );
        }
    }

    #[test]
    fn test_adaln_rmsnorm_nonzero_broadcast_per_row_and_validation() {
        let ctx = ComputeContext::cpu(4).unwrap();
        let (b, s, d) = (2usize, 4, 24);
        let rows = b * s;
        let x_d = pseudo_vec(rows * d, 401);
        let w_d = pseudo_vec(d, 402);
        let sc_1d = pseudo_vec(d, 403);
        let sh_1d = pseudo_vec(d, 404);
        let sc_3d = pseudo_vec(rows * d, 405);
        let sh_3d = pseudo_vec(rows * d, 406);
        let sc_b1d = pseudo_vec(b * d, 407);
        let sh_b1d = pseudo_vec(b * d, 408);
        let eps = 1e-5f32;

        let xt = DenseTensor::from_f32_slice(&ctx, &[b as i64, s as i64, d as i64], &x_d).unwrap();
        let wt = DenseTensor::from_f32_slice(&ctx, &[d as i64], &w_d).unwrap();
        let sc1t = DenseTensor::from_f32_slice(&ctx, &[d as i64], &sc_1d).unwrap();
        let sh1t = DenseTensor::from_f32_slice(&ctx, &[d as i64], &sh_1d).unwrap();
        let sc_sing = DenseTensor::from_f32_slice(&ctx, &[1, 1, d as i64], &sc_1d).unwrap();
        let sh_sing = DenseTensor::from_f32_slice(&ctx, &[1, 1, d as i64], &sh_1d).unwrap();
        let sc3t =
            DenseTensor::from_f32_slice(&ctx, &[b as i64, s as i64, d as i64], &sc_3d).unwrap();
        let sh3t =
            DenseTensor::from_f32_slice(&ctx, &[b as i64, s as i64, d as i64], &sh_3d).unwrap();
        let scbt = DenseTensor::from_f32_slice(&ctx, &[b as i64, 1, d as i64], &sc_b1d).unwrap();
        let shbt = DenseTensor::from_f32_slice(&ctx, &[b as i64, 1, d as i64], &sh_b1d).unwrap();

        let ref_adaln = |sc_fn: &dyn Fn(usize, usize) -> f64,
                         sh_fn: &dyn Fn(usize, usize) -> f64|
         -> Vec<f64> {
            let mut out = vec![0.0f64; rows * d];
            for r in 0..rows {
                let mut sq = 0.0f64;
                for c in 0..d {
                    let xv = x_d[r * d + c] as f64;
                    sq += xv * xv;
                }
                let rstd = 1.0 / (sq / d as f64 + eps as f64).sqrt();
                for c in 0..d {
                    let norm = (x_d[r * d + c] as f64) * rstd * (w_d[c] as f64);
                    out[r * d + c] = norm * (1.0 + sc_fn(r, c)) + sh_fn(r, c);
                }
            }
            out
        };

        // 1. [D] broadcast
        let y_1d = adaln_rmsnorm(&ctx, &xt, &wt, &sc1t, &sh1t, eps).unwrap();
        let want_1d = ref_adaln(&|_, c| sc_1d[c] as f64, &|_, c| sh_1d[c] as f64);
        for (i, (&g, &w)) in y_1d
            .as_host_f32()
            .unwrap()
            .iter()
            .zip(want_1d.iter())
            .enumerate()
        {
            assert!((g as f64 - w).abs() < 1e-5, "[D] mismatch at {i}: {g} vs {w}");
        }

        // 2. [1, 1, D] broadcast matches [D]
        let y_sing = adaln_rmsnorm(&ctx, &xt, &wt, &sc_sing, &sh_sing, eps).unwrap();
        for (i, (&g, &w)) in y_sing
            .as_host_f32()
            .unwrap()
            .iter()
            .zip(want_1d.iter())
            .enumerate()
        {
            assert!(
                (g as f64 - w).abs() < 1e-5,
                "[1,1,D] mismatch at {i}: {g} vs {w}"
            );
        }

        // 3. Per-row [B, S, D]
        let y_3d = adaln_rmsnorm(&ctx, &xt, &wt, &sc3t, &sh3t, eps).unwrap();
        let want_3d = ref_adaln(
            &|r, c| sc_3d[r * d + c] as f64,
            &|r, c| sh_3d[r * d + c] as f64,
        );
        for (i, (&g, &w)) in y_3d
            .as_host_f32()
            .unwrap()
            .iter()
            .zip(want_3d.iter())
            .enumerate()
        {
            assert!(
                (g as f64 - w).abs() < 1e-5,
                "[B,S,D] mismatch at {i}: {g} vs {w}"
            );
        }

        // 4. Per-batch [B, 1, D] broadcast
        let y_b1d = adaln_rmsnorm(&ctx, &xt, &wt, &scbt, &shbt, eps).unwrap();
        let want_b1d = ref_adaln(
            &|r, c| sc_b1d[(r / s) * d + c] as f64,
            &|r, c| sh_b1d[(r / s) * d + c] as f64,
        );
        for (i, (&g, &w)) in y_b1d
            .as_host_f32()
            .unwrap()
            .iter()
            .zip(want_b1d.iter())
            .enumerate()
        {
            assert!(
                (g as f64 - w).abs() < 1e-5,
                "[B,1,D] mismatch at {i}: {g} vs {w}"
            );
        }

        // 5. Validation checks
        assert!(adaln_rmsnorm(&ctx, &xt, &wt, &sc1t, &sh1t, -1e-6).is_err());
        assert!(adaln_rmsnorm(&ctx, &xt, &wt, &sc1t, &sh1t, f32::NAN).is_err());
        let bad_last = DenseTensor::zeros(&ctx, &[d as i64 + 1], ScalarDType::F32).unwrap();
        assert!(adaln_rmsnorm(&ctx, &xt, &wt, &bad_last, &sh1t, eps).is_err());
        let bad_lead =
            DenseTensor::zeros(&ctx, &[s as i64, b as i64, d as i64], ScalarDType::F32).unwrap();
        assert!(adaln_rmsnorm(&ctx, &xt, &wt, &bad_lead, &sh1t, eps).is_err());
        let x_bf16 = xt.cast(&ctx, ScalarDType::BF16).unwrap();
        assert!(adaln_rmsnorm(&ctx, &x_bf16, &wt, &sc1t, &sh1t, eps).is_err());
    }

    #[test]
    fn test_adaptive_delta_state_update_scalar_vector_and_validation() {
        let ctx = ComputeContext::cpu(4).unwrap();
        let (b, s, d) = (2usize, 5, 16);
        let rows = b * s;
        let st_d = pseudo_vec(rows * d, 501);
        let pr_d = pseudo_vec(rows * d, 502);
        let g_scalar_d = pseudo_vec(rows, 503);
        let g_vec_d = pseudo_vec(rows * d, 504);
        // Include extreme softplus boundary values (< -20, middle, > 20)
        let mut a_vec_d = pseudo_vec(d, 505);
        a_vec_d[0] = -25.0;
        a_vec_d[1] = -20.0;
        a_vec_d[2] = 0.0;
        a_vec_d[3] = 20.0;
        a_vec_d[4] = 25.0;
        let a_scalar_d = vec![-0.75f32];

        let st = DenseTensor::from_f32_slice(&ctx, &[b as i64, s as i64, d as i64], &st_d).unwrap();
        let pr = DenseTensor::from_f32_slice(&ctx, &[b as i64, s as i64, d as i64], &pr_d).unwrap();
        let g_sc =
            DenseTensor::from_f32_slice(&ctx, &[b as i64, s as i64, 1], &g_scalar_d).unwrap();
        let g_vc =
            DenseTensor::from_f32_slice(&ctx, &[b as i64, s as i64, d as i64], &g_vec_d).unwrap();
        let a_sc = DenseTensor::from_f32_slice(&ctx, &[1], &a_scalar_d).unwrap();
        let a_vc = DenseTensor::from_f32_slice(&ctx, &[d as i64], &a_vec_d).unwrap();

        let check_case = |got: &DenseTensor,
                          g_fn: &dyn Fn(usize, usize) -> f64,
                          a_fn: &dyn Fn(usize) -> f64,
                          label: &str| {
            let vals = got.as_host_f32().unwrap();
            assert_eq!(vals.len(), rows * d);
            for r in 0..rows {
                for c in 0..d {
                    let idx = r * d + c;
                    let gate = 1.0 / (1.0 + (-g_fn(r, c)).exp());
                    let alpha = ref_softplus_f64(a_fn(c));
                    let s_val = st_d[idx] as f64;
                    let p_val = pr_d[idx] as f64;
                    let want = s_val + gate * alpha * (p_val - s_val);
                    assert!(
                        (vals[idx] as f64 - want).abs() < 1e-5,
                        "{label} mismatch at ({r},{c}): got={}, want={want}",
                        vals[idx]
                    );
                }
            }
        };

        // 1. Scalar gate [..., 1] + scalar alpha [1]
        let y_ss = adaptive_delta_state_update(&ctx, &st, &pr, &g_sc, &a_sc).unwrap();
        check_case(
            &y_ss,
            &|r, _| g_scalar_d[r] as f64,
            &|_| a_scalar_d[0] as f64,
            "scalar+scalar",
        );

        // 2. Vector gate [..., D] + vector alpha [D]
        let y_vv = adaptive_delta_state_update(&ctx, &st, &pr, &g_vc, &a_vc).unwrap();
        check_case(
            &y_vv,
            &|r, c| g_vec_d[r * d + c] as f64,
            &|c| a_vec_d[c] as f64,
            "vector+vector",
        );

        // 3. Scalar gate [..., 1] + vector alpha [D]
        let y_sv = adaptive_delta_state_update(&ctx, &st, &pr, &g_sc, &a_vc).unwrap();
        check_case(
            &y_sv,
            &|r, _| g_scalar_d[r] as f64,
            &|c| a_vec_d[c] as f64,
            "scalar+vector",
        );

        // 4. Vector gate [..., D] + scalar alpha [1]
        let y_vs = adaptive_delta_state_update(&ctx, &st, &pr, &g_vc, &a_sc).unwrap();
        check_case(
            &y_vs,
            &|r, c| g_vec_d[r * d + c] as f64,
            &|_| a_scalar_d[0] as f64,
            "vector+scalar",
        );

        // 5. Invalid shape & dtype rejections
        let pr_bad =
            DenseTensor::zeros(&ctx, &[b as i64, s as i64, d as i64 + 1], ScalarDType::F32)
                .unwrap();
        assert!(adaptive_delta_state_update(&ctx, &st, &pr_bad, &g_sc, &a_sc).is_err());

        // Missing trailing dim on gate_logits ([B, S] instead of [B, S, 1])
        let g_rank_bad = DenseTensor::zeros(&ctx, &[b as i64, s as i64], ScalarDType::F32).unwrap();
        assert!(adaptive_delta_state_update(&ctx, &st, &pr, &g_rank_bad, &a_sc).is_err());

        // Wrong leading dims on gate_logits ([S, B, 1])
        let g_lead_bad =
            DenseTensor::zeros(&ctx, &[s as i64, b as i64, 1], ScalarDType::F32).unwrap();
        assert!(adaptive_delta_state_update(&ctx, &st, &pr, &g_lead_bad, &a_sc).is_err());

        // Invalid last dim on gate_logits (neither 1 nor D)
        let g_last_bad =
            DenseTensor::zeros(&ctx, &[b as i64, s as i64, 3], ScalarDType::F32).unwrap();
        assert!(adaptive_delta_state_update(&ctx, &st, &pr, &g_last_bad, &a_sc).is_err());

        // Invalid base_alpha_raw numel ([3] when D=16) and rank ([1, 1])
        let a_len_bad = DenseTensor::zeros(&ctx, &[3], ScalarDType::F32).unwrap();
        assert!(adaptive_delta_state_update(&ctx, &st, &pr, &g_sc, &a_len_bad).is_err());
        let a_rank_bad = DenseTensor::zeros(&ctx, &[1, 1], ScalarDType::F32).unwrap();
        assert!(adaptive_delta_state_update(&ctx, &st, &pr, &g_sc, &a_rank_bad).is_err());

        // Non-F32 dtype rejection
        let st_bf16 = st.cast(&ctx, ScalarDType::BF16).unwrap();
        assert!(adaptive_delta_state_update(&ctx, &st_bf16, &pr, &g_sc, &a_sc).is_err());
    }
}
