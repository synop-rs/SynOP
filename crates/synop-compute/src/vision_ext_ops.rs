//! Unified CPU/CUDA Dispatch for Priority 3A Vision Extensions (`interpolate_2d`, `pad_2d`, `grouped_dropout`).

use synop_hal::DeviceKind;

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
    if x.rank() != 4 {
        return Err(ComputeError::InvalidArgument("interpolate_2d expects 4D NCHW"));
    }
    let xd = x.dims();
    let mut out = DenseTensor::allocate(
        ctx,
        &[xd[0] as i64, xd[1] as i64, out_hw[0] as i64, out_hw[1] as i64],
        x.dtype(),
    )?;
    match ctx.device_kind() {
        DeviceKind::CPU => vcpu::cpu_interpolate_2d_fwd_f32(x, mode, align_corners, &mut out)?,
        DeviceKind::CUDA => vcuda::cuda_interpolate_2d_fwd_f32(ctx, x, mode, align_corners, &mut out)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for interpolate_2d")),
    }
    Ok(out)
}

pub fn interpolate_2d_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    in_dims: &[i64],
    mode: InterpolateMode,
    align_corners: bool,
) -> ComputeResult<DenseTensor> {
    let mut dx = DenseTensor::allocate(ctx, in_dims, dy.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => vcpu::cpu_interpolate_2d_bwd_f32(dy, mode, align_corners, &mut dx)?,
        DeviceKind::CUDA => vcuda::cuda_interpolate_2d_bwd_f32(ctx, dy, mode, align_corners, &mut dx)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for interpolate_2d_bwd")),
    }
    Ok(dx)
}

pub fn pad_2d(
    ctx: &ComputeContext,
    x: &DenseTensor,
    pad: [usize; 4], // [left, right, top, bottom]
    mode: PadMode,
) -> ComputeResult<DenseTensor> {
    if x.rank() != 4 {
        return Err(ComputeError::InvalidArgument("pad_2d expects 4D NCHW"));
    }
    let xd = x.dims();
    let mut out = DenseTensor::allocate(
        ctx,
        &[
            xd[0] as i64,
            xd[1] as i64,
            (xd[2] + pad[2] + pad[3]) as i64,
            (xd[3] + pad[0] + pad[1]) as i64,
        ],
        x.dtype(),
    )?;
    match ctx.device_kind() {
        DeviceKind::CPU => vcpu::cpu_pad_2d_fwd_f32(x, pad, mode, &mut out)?,
        DeviceKind::CUDA => vcuda::cuda_pad_2d_fwd_f32(ctx, x, pad, mode, &mut out)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for pad_2d")),
    }
    Ok(out)
}

pub fn pad_2d_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    in_dims: &[i64],
    pad: [usize; 4],
    mode: PadMode,
) -> ComputeResult<DenseTensor> {
    let mut dx = DenseTensor::allocate(ctx, in_dims, dy.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => vcpu::cpu_pad_2d_bwd_f32(dy, pad, mode, &mut dx)?,
        DeviceKind::CUDA => vcuda::cuda_pad_2d_bwd_f32(ctx, dy, pad, mode, &mut dx)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for pad_2d_bwd")),
    }
    Ok(dx)
}

pub fn grouped_dropout(
    ctx: &ComputeContext,
    x: &DenseTensor,
    group_size: usize,
    p: f32,
    seed: u64,
) -> ComputeResult<DenseTensor> {
    let dims: Vec<i64> = (0..x.rank()).map(|i| x.dims()[i] as i64).collect();
    let mut out = DenseTensor::allocate(ctx, &dims, x.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => vcpu::cpu_grouped_dropout_f32(x, group_size, p, seed, &mut out)?,
        DeviceKind::CUDA => vcuda::cuda_grouped_dropout_f32(ctx, x, group_size, p, seed, &mut out)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for grouped_dropout")),
    }
    Ok(out)
}
