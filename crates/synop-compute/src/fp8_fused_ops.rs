//! Layer 1 Model-Agnostic FP8 Scaled Linear & Fused Decode Micro-Ops (CPU + CUDA NVRTC/cuBLASLt).
//!
//! Provides:
//! - [`quantize_weight_to_fp8_e4m3`] & [`quantize_weight_to_fp8_e5m2`]: per-tensor or
//!   per-output-channel FP8 weight quantization helpers returning `(w_fp8 [N, K], w_scale [1 or N])`.
//! - [`fp8_scaled_linear`]: dual-path FP8 (`E4M3FN` / `E5M2`) scaled linear supporting
//!   per-tensor `[1]` and per-channel `[N]` scales, optional bias, hardware FP8 Tensor Cores
//!   (SM89+ `cuBLASLt` with zero-host-sync GPU absmax when `M >= 16`), and warp-cooperative
//!   vectorized FP8 GEMV for low-batch decode (`M < 16`).
//! - [`fused_residual_rmsnorm`]: single-launch `(residual + delta, rmsnorm(residual + delta, weight, eps))`.
//! - [`fused_silu_mul`]: single-launch typed `silu(gate) * up` across `F32`, `BF16`, and `F16`.

use synop_dtype::{f32_slice_to_e4m3fn_rne, f32_slice_to_e5m2_rne, ScalarDType, StorageFormat};

use crate::backend::{resolve_dispatch_mode, shared_cpu_bridge_ctx, DomainDispatchMode};
use crate::kernels::cpu_pool::cpu_parallel_rows_mut;
use crate::kernels::{fused_decode_cpu as fdcpu, fused_decode_cuda as fdcuda};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

fn quantize_weight_to_fp8_common(
    ctx: &ComputeContext,
    w: &DenseTensor,
    is_e5m2: bool,
    per_channel: bool,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, w);
    if w.rank() != 2 {
        return Err(ComputeError::InvalidArgument(
            "quantize_weight_to_fp8 expects a 2D [out_features, in_features] weight matrix",
        ));
    }
    let n = w.dims()[0];
    let k = w.dims()[1];
    let wf = w.to_f32_vec(ctx)?;
    let max_val = if is_e5m2 { 57344.0f32 } else { 448.0f32 };

    let scales: Vec<f32> = if per_channel {
        let mut sc = vec![1.0f32; n];
        for r in 0..n {
            let row = &wf[r * k..(r + 1) * k];
            let mut amax = 0.0f32;
            for &v in row {
                let av = v.abs();
                if av > amax {
                    amax = av;
                }
            }
            sc[r] = if amax > 1e-12f32 { amax / max_val } else { 1.0f32 };
        }
        sc
    } else {
        let mut amax = 0.0f32;
        for &v in &wf {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        vec![if amax > 1e-12f32 { amax / max_val } else { 1.0f32 }]
    };

    let mut q_bytes = vec![0u8; n * k];
    if n > 0 && k > 0 {
        let min_rows = (n / 16).clamp(1, 16);
        cpu_parallel_rows_mut(&mut q_bytes, k, min_rows, |r0, chunk| {
            let n_rows = chunk.len() / k;
            let mut scaled_row = vec![0.0f32; k];
            for local_r in 0..n_rows {
                let row = r0 + local_r;
                let inv_sc = 1.0f32 / if per_channel { scales[row] } else { scales[0] };
                let src = &wf[row * k..(row + 1) * k];
                for j in 0..k {
                    scaled_row[j] = src[j] * inv_sc;
                }
                let dst = &mut chunk[local_r * k..(local_r + 1) * k];
                if is_e5m2 {
                    f32_slice_to_e5m2_rne(&scaled_row, dst).expect("FP8 E5M2 encode");
                } else {
                    f32_slice_to_e4m3fn_rne(&scaled_row, dst).expect("FP8 E4M3FN encode");
                }
            }
        });
    }

    let fp8_dt = if is_e5m2 {
        ScalarDType::F8E5M2
    } else {
        ScalarDType::F8E4M3FN
    };
    let w_fp8 = DenseTensor::from_raw_bytes(
        ctx,
        &[n as i64, k as i64],
        StorageFormat::Dense(fp8_dt),
        &q_bytes,
    )?;
    let scale_dims = if per_channel { [n as i64] } else { [1i64] };
    let w_scale = DenseTensor::from_f32_slice(ctx, &scale_dims, &scales)?;
    Ok((w_fp8, w_scale))
}

/// Quantizes a 2D weight matrix `[N, K]` into `F8E4M3FN` plus per-tensor `[1]` or
/// per-output-channel `[N]` `F32` scale factors on `ctx`.
pub fn quantize_weight_to_fp8_e4m3(
    ctx: &ComputeContext,
    w: &DenseTensor,
    per_channel: bool,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    quantize_weight_to_fp8_common(ctx, w, false, per_channel)
}

/// Quantizes a 2D weight matrix `[N, K]` into `F8E5M2` plus per-tensor `[1]` or
/// per-output-channel `[N]` `F32` scale factors on `ctx`.
pub fn quantize_weight_to_fp8_e5m2(
    ctx: &ComputeContext,
    w: &DenseTensor,
    per_channel: bool,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    quantize_weight_to_fp8_common(ctx, w, true, per_channel)
}

/// Fast FP8 (`E4M3FN` or `E5M2`) Scaled Linear:
/// `y[..., N] = x[..., K] @ (w_scale * dequant_fp8(w_fp8[N, K]))^T (+ bias)`.
///
/// - `x`: `[..., K]` (`F32`, `BF16`, or `F16`, rank >= 2)
/// - `w_fp8`: `[N, K]` (`F8E4M3FN`, `F8E5M2`, or `U8` raw FP8 bytes)
/// - `w_scale`: `[1]` scalar OR `[N]` per-output-channel `F32`
/// - `is_e5m2`: `false` for `E4M3FN`, `true` for `E5M2`
/// - `bias`: optional `[N]` (`F32`, `BF16`, or `F16`)
pub fn fp8_scaled_linear(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w_fp8: &DenseTensor,
    w_scale: &DenseTensor,
    is_e5m2: bool,
    bias: Option<&DenseTensor>,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x, w_fp8, w_scale);
    ensure_contiguous_opt!(ctx, bias);

    let rank = x.rank();
    if rank < 2 {
        return Err(ComputeError::InvalidArgument(
            "fp8_scaled_linear expects rank >= 2 input [..., K]",
        ));
    }
    if !matches!(x.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16) {
        return Err(ComputeError::InvalidArgument(
            "fp8_scaled_linear expects F32, BF16, or F16 input",
        ));
    }
    if w_fp8.rank() != 2
        || !matches!(
            w_fp8.dtype(),
            ScalarDType::F8E4M3FN | ScalarDType::F8E5M2 | ScalarDType::U8
        )
    {
        return Err(ComputeError::InvalidArgument(
            "fp8_scaled_linear expects 2D F8E4M3FN, F8E5M2, or U8 w_fp8 [N, K]",
        ));
    }
    let xd = x.dims();
    let k = xd[rank - 1];
    let n = w_fp8.dims()[0];
    if w_fp8.dims()[1] != k {
        return Err(ComputeError::InvalidArgument(
            "fp8_scaled_linear K dimension mismatch",
        ));
    }
    if w_scale.dtype() != ScalarDType::F32 || (w_scale.numel() != 1 && w_scale.numel() != n) {
        return Err(ComputeError::InvalidArgument(
            "fp8_scaled_linear w_scale must be F32 with numel 1 or N",
        ));
    }
    if let Some(b) = bias {
        if b.rank() != 1
            || b.dims()[0] != n
            || !matches!(b.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
        {
            return Err(ComputeError::InvalidArgument(
                "fp8_scaled_linear bias must be 1D F32/BF16/F16 [N]",
            ));
        }
    }

    let mut out_dims: Vec<i64> = xd[..rank].iter().map(|&d| d as i64).collect();
    out_dims[rank - 1] = n as i64;
    let mut out = DenseTensor::allocate(ctx, &out_dims, x.dtype())?;

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            fdcpu::cpu_fp8_scaled_linear(x, w_fp8, w_scale, is_e5m2, bias, &mut out)?;
        }
        DomainDispatchMode::NativeCuda => {
            fdcuda::cuda_fp8_scaled_linear(ctx, x, w_fp8, w_scale, is_e5m2, bias, &mut out)?;
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let xh = x.to_device(ctx, &cpu)?;
            let wh = w_fp8.to_device(ctx, &cpu)?;
            let sh = w_scale.to_device(ctx, &cpu)?;
            let bh = match bias {
                Some(b) => Some(b.to_device(ctx, &cpu)?),
                None => None,
            };
            let yh = fp8_scaled_linear(&cpu, &xh, &wh, &sh, is_e5m2, bh.as_ref())?;
            return yh.to_device(&cpu, ctx);
        }
    }
    Ok(out)
}

/// Single-launch fused Residual Add + RMSNorm:
/// returns `(new_residual = residual + delta, rmsnorm(new_residual, weight, eps))`.
///
/// Accepts arbitrary rank `>= 1` (`F32`, `BF16`, or `F16`) for `residual` and `delta` with matching
/// shape and dtype, and 1D `[hidden]` (`F32`, `BF16`, or `F16`) for `weight`.
pub fn fused_residual_rmsnorm(
    ctx: &ComputeContext,
    residual: &DenseTensor,
    delta: &DenseTensor,
    weight: &DenseTensor,
    eps: f32,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, residual, delta, weight);

    let rank = residual.rank();
    if rank < 1 || delta.rank() != rank || residual.dims()[..rank] != delta.dims()[..rank] {
        return Err(ComputeError::InvalidArgument(
            "fused_residual_rmsnorm expects matching shapes for residual and delta (rank >= 1)",
        ));
    }
    if residual.dtype() != delta.dtype()
        || !matches!(
            residual.dtype(),
            ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16
        )
    {
        return Err(ComputeError::InvalidArgument(
            "fused_residual_rmsnorm expects matching F32, BF16, or F16 residual and delta",
        ));
    }
    let hidden = residual.dims()[rank - 1];
    if weight.rank() != 1
        || weight.dims()[0] != hidden
        || !matches!(
            weight.dtype(),
            ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16
        )
    {
        return Err(ComputeError::InvalidArgument(
            "fused_residual_rmsnorm expects 1D F32/BF16/F16 weight matching last dim",
        ));
    }

    let out_dims: Vec<i64> = residual.dims()[..rank].iter().map(|&d| d as i64).collect();
    let mut new_residual = DenseTensor::allocate(ctx, &out_dims, residual.dtype())?;
    let mut normed = DenseTensor::allocate(ctx, &out_dims, residual.dtype())?;

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            fdcpu::cpu_fused_residual_rmsnorm(
                ctx.require_cpu_device()?,
                residual,
                delta,
                weight,
                eps,
                &mut new_residual,
                &mut normed,
            )?;
        }
        DomainDispatchMode::NativeCuda => {
            fdcuda::cuda_fused_residual_rmsnorm(
                ctx,
                residual,
                delta,
                weight,
                eps,
                &mut new_residual,
                &mut normed,
            )?;
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let rh = residual.to_device(ctx, &cpu)?;
            let dh = delta.to_device(ctx, &cpu)?;
            let wh = weight.to_device(ctx, &cpu)?;
            let (nr, nm) = fused_residual_rmsnorm(&cpu, &rh, &dh, &wh, eps)?;
            return Ok((nr.to_device(&cpu, ctx)?, nm.to_device(&cpu, ctx)?));
        }
    }
    Ok((new_residual, normed))
}

/// Single-launch fused SiLU-Mul (`silu(gate) * up`) supporting arbitrary N-D `F32`, `BF16`, and
/// `F16` tensors with zero intermediate dtype copies.
pub fn fused_silu_mul(
    ctx: &ComputeContext,
    gate: &DenseTensor,
    up: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, gate, up);

    let rank = gate.rank();
    if rank < 1 || up.rank() != rank || gate.dims()[..rank] != up.dims()[..rank] {
        return Err(ComputeError::InvalidArgument(
            "fused_silu_mul expects matching shapes for gate and up",
        ));
    }
    if gate.dtype() != up.dtype()
        || !matches!(
            gate.dtype(),
            ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16
        )
    {
        return Err(ComputeError::InvalidArgument(
            "fused_silu_mul expects matching F32, BF16, or F16 gate and up",
        ));
    }

    let out_dims: Vec<i64> = gate.dims()[..rank].iter().map(|&d| d as i64).collect();
    let mut out = DenseTensor::allocate(ctx, &out_dims, gate.dtype())?;

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            fdcpu::cpu_fused_silu_mul(gate, up, &mut out)?;
        }
        DomainDispatchMode::NativeCuda => {
            fdcuda::cuda_fused_silu_mul(ctx, gate, up, &mut out)?;
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let gh = gate.to_device(ctx, &cpu)?;
            let uh = up.to_device(ctx, &cpu)?;
            let yh = fused_silu_mul(&cpu, &gh, &uh)?;
            return yh.to_device(&cpu, ctx);
        }
    }
    Ok(out)
}
