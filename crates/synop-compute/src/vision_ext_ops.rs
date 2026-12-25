//! Pluggable Backend-Dispatched Vision Extensions (`interpolate_2d`, `pad_2d`, `grouped_dropout`).
//! Zero hardcoded `DeviceKind::CUDA` branches — routed via [`crate::backend::resolve_dispatch_mode`]
//! with automatic Host-Bridge fallback for external OOT device plugins.

use crate::backend::{resolve_dispatch_mode, shared_cpu_bridge_ctx, DomainDispatchMode};
use crate::kernels::vision_ext_cpu::{self as vcpu, InterpolateMode, PadMode};
use crate::kernels::vision_ext_cuda as vcuda;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

pub fn interpolate_2d(
    ctx: &ComputeContext,
    x: &DenseTensor,
    out_hw: [usize; 2],
    mode: InterpolateMode,
    align_corners: bool,
) -> ComputeResult<DenseTensor> {
    let x = x.as_contiguous(ctx)?;
    let x = x.as_ref();
    if x.rank() != 4 {
        return Err(ComputeError::InvalidArgument("interpolate_2d expects 4D NCHW"));
    }
    let xd = x.dims();
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut out = DenseTensor::allocate(
                ctx,
                &[xd[0] as i64, xd[1] as i64, out_hw[0] as i64, out_hw[1] as i64],
                x.dtype(),
            )?;
            vcpu::cpu_interpolate_2d_fwd_f32(ctx.require_cpu_device()?, x, mode, align_corners, &mut out)?;
            Ok(out)
        }
        DomainDispatchMode::NativeCuda => {
            let mut out = DenseTensor::allocate(
                ctx,
                &[xd[0] as i64, xd[1] as i64, out_hw[0] as i64, out_hw[1] as i64],
                x.dtype(),
            )?;
            vcuda::cuda_interpolate_2d_fwd_f32(ctx, x, mode, align_corners, &mut out)?;
            Ok(out)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let xh = x.to_device(ctx, &cpu)?;
            interpolate_2d(&cpu, &xh, out_hw, mode, align_corners)?.to_device(&cpu, ctx)
        }
    }
}

pub fn interpolate_2d_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    in_dims: &[i64],
    mode: InterpolateMode,
    align_corners: bool,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, dy);
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut dx = DenseTensor::allocate(ctx, in_dims, dy.dtype())?;
            vcpu::cpu_interpolate_2d_bwd_f32(ctx.require_cpu_device()?, dy, mode, align_corners, &mut dx)?;
            Ok(dx)
        }
        DomainDispatchMode::NativeCuda => {
            let mut dx = DenseTensor::allocate(ctx, in_dims, dy.dtype())?;
            vcuda::cuda_interpolate_2d_bwd_f32(ctx, dy, mode, align_corners, &mut dx)?;
            Ok(dx)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let dyh = dy.to_device(ctx, &cpu)?;
            interpolate_2d_bwd(&cpu, &dyh, in_dims, mode, align_corners)?.to_device(&cpu, ctx)
        }
    }
}

pub fn pad_2d(
    ctx: &ComputeContext,
    x: &DenseTensor,
    pad: [usize; 4],
    mode: PadMode,
) -> ComputeResult<DenseTensor> {
    let x = x.as_contiguous(ctx)?;
    let x = x.as_ref();
    if x.rank() != 4 {
        return Err(ComputeError::InvalidArgument("pad_2d expects 4D NCHW"));
    }
    let xd = x.dims();
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut out = DenseTensor::allocate(
                ctx,
                &[xd[0] as i64, xd[1] as i64, (xd[2] + pad[2] + pad[3]) as i64, (xd[3] + pad[0] + pad[1]) as i64],
                x.dtype(),
            )?;
            vcpu::cpu_pad_2d_fwd_f32(ctx.require_cpu_device()?, x, pad, mode, &mut out)?;
            Ok(out)
        }
        DomainDispatchMode::NativeCuda => {
            let mut out = DenseTensor::allocate(
                ctx,
                &[xd[0] as i64, xd[1] as i64, (xd[2] + pad[2] + pad[3]) as i64, (xd[3] + pad[0] + pad[1]) as i64],
                x.dtype(),
            )?;
            vcuda::cuda_pad_2d_fwd_f32(ctx, x, pad, mode, &mut out)?;
            Ok(out)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let xh = x.to_device(ctx, &cpu)?;
            pad_2d(&cpu, &xh, pad, mode)?.to_device(&cpu, ctx)
        }
    }
}

pub fn pad_2d_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    in_dims: &[i64],
    pad: [usize; 4],
    mode: PadMode,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, dy);
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut dx = DenseTensor::allocate(ctx, in_dims, dy.dtype())?;
            vcpu::cpu_pad_2d_bwd_f32(ctx.require_cpu_device()?, dy, pad, mode, &mut dx)?;
            Ok(dx)
        }
        DomainDispatchMode::NativeCuda => {
            let mut dx = DenseTensor::allocate(ctx, in_dims, dy.dtype())?;
            vcuda::cuda_pad_2d_bwd_f32(ctx, dy, pad, mode, &mut dx)?;
            Ok(dx)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let dyh = dy.to_device(ctx, &cpu)?;
            pad_2d_bwd(&cpu, &dyh, in_dims, pad, mode)?.to_device(&cpu, ctx)
        }
    }
}

pub fn grouped_dropout(
    ctx: &ComputeContext,
    x: &DenseTensor,
    group_size: usize,
    p: f32,
    seed: u64,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x);
    let dims: Vec<i64> = (0..x.rank()).map(|i| x.dims()[i] as i64).collect();
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut out = DenseTensor::allocate(ctx, &dims, x.dtype())?;
            vcpu::cpu_grouped_dropout_f32(ctx.require_cpu_device()?, x, group_size, p, seed, &mut out)?;
            Ok(out)
        }
        DomainDispatchMode::NativeCuda => {
            let mut out = DenseTensor::allocate(ctx, &dims, x.dtype())?;
            vcuda::cuda_grouped_dropout_f32(ctx, x, group_size, p, seed, &mut out)?;
            Ok(out)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let xh = x.to_device(ctx, &cpu)?;
            grouped_dropout(&cpu, &xh, group_size, p, seed)?.to_device(&cpu, ctx)
        }
    }
}
