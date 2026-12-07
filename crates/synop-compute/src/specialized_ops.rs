//! Unified CPU/CUDA L1 Dispatch for Specialized Deep Learning Domains:
//! `conv3d`, `conv_transpose2d`, `deform_conv2d`, `spectral_conv1d`, `ssm_scan`,
//! `ctc_loss_fwd_bwd`, and `triplet_margin_loss_fwd_bwd`.

use synop_hal::DeviceKind;

use crate::kernels::specialized_cpu as scpu;
use crate::kernels::specialized_cuda as scuda;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

fn dims_vec(t: &DenseTensor) -> Vec<i64> {
    let d = t.dims();
    (0..t.rank()).map(|i| d[i] as i64).collect()
}

pub fn conv3d(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w: &DenseTensor,
    bias: Option<&DenseTensor>,
    stride: [usize; 3],
    padding: [usize; 3],
) -> ComputeResult<DenseTensor> {
    let xd = x.dims();
    let wd = w.dims();
    let d_out = (xd[2] + 2 * padding[0] - wd[2]) / stride[0] + 1;
    let h_out = (xd[3] + 2 * padding[1] - wd[3]) / stride[1] + 1;
    let w_out = (xd[4] + 2 * padding[2] - wd[4]) / stride[2] + 1;
    let mut out = DenseTensor::allocate(
        ctx,
        &[xd[0] as i64, wd[0] as i64, d_out as i64, h_out as i64, w_out as i64],
        x.dtype(),
    )?;
    match ctx.device_kind() {
        DeviceKind::CPU => {
            scpu::cpu_conv3d_fwd_f32(ctx.cpu_device().unwrap(), x, w, bias, stride, padding, &mut out)?
        }
        DeviceKind::CUDA => scuda::cuda_conv3d_fwd_f32(ctx, x, w, bias, stride, padding, &mut out)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for conv3d")),
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn conv3d_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    w: &DenseTensor,
    has_bias: bool,
    stride: [usize; 3],
    padding: [usize; 3],
) -> ComputeResult<(DenseTensor, DenseTensor, Option<DenseTensor>)> {
    let mut dx = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    let mut dw = DenseTensor::allocate(ctx, &dims_vec(w), w.dtype())?;
    let mut db = if has_bias {
        Some(DenseTensor::allocate(ctx, &[w.dims()[0] as i64], w.dtype())?)
    } else {
        None
    };
    match ctx.device_kind() {
        DeviceKind::CPU => scpu::cpu_conv3d_bwd_f32(
            ctx.cpu_device().unwrap(),
            dy,
            x,
            w,
            stride,
            padding,
            &mut dx,
            &mut dw,
            db.as_mut(),
        )?,
        DeviceKind::CUDA => scuda::cuda_conv3d_bwd_f32(
            ctx,
            dy,
            x,
            w,
            stride,
            padding,
            &mut dx,
            &mut dw,
            db.as_mut(),
        )?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for conv3d_bwd")),
    }
    Ok((dx, dw, db))
}

pub fn conv_transpose2d(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w: &DenseTensor,
    bias: Option<&DenseTensor>,
    stride: [usize; 2],
    padding: [usize; 2],
) -> ComputeResult<DenseTensor> {
    let xd = x.dims();
    let wd = w.dims();
    let h_out = (xd[2] - 1) * stride[0] + wd[2] - 2 * padding[0];
    let w_out = (xd[3] - 1) * stride[1] + wd[3] - 2 * padding[1];
    let mut out = DenseTensor::allocate(
        ctx,
        &[xd[0] as i64, wd[1] as i64, h_out as i64, w_out as i64],
        x.dtype(),
    )?;
    match ctx.device_kind() {
        DeviceKind::CPU => scpu::cpu_conv_transpose2d_fwd_f32(
            ctx.cpu_device().unwrap(),
            x,
            w,
            bias,
            stride,
            padding,
            &mut out,
        )?,
        DeviceKind::CUDA => {
            scuda::cuda_conv_transpose2d_fwd_f32(ctx, x, w, bias, stride, padding, &mut out)?
        }
        _ => return Err(ComputeError::InvalidArgument("unsupported device for conv_transpose2d")),
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn conv_transpose2d_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    w: &DenseTensor,
    has_bias: bool,
    stride: [usize; 2],
    padding: [usize; 2],
) -> ComputeResult<(DenseTensor, DenseTensor, Option<DenseTensor>)> {
    let mut dx = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    let mut dw = DenseTensor::allocate(ctx, &dims_vec(w), w.dtype())?;
    let mut db = if has_bias {
        Some(DenseTensor::allocate(ctx, &[w.dims()[1] as i64], w.dtype())?)
    } else {
        None
    };
    match ctx.device_kind() {
        DeviceKind::CPU => scpu::cpu_conv_transpose2d_bwd_f32(
            ctx.cpu_device().unwrap(),
            dy,
            x,
            w,
            stride,
            padding,
            &mut dx,
            &mut dw,
            db.as_mut(),
        )?,
        DeviceKind::CUDA => scuda::cuda_conv_transpose2d_bwd_f32(
            ctx,
            dy,
            x,
            w,
            stride,
            padding,
            &mut dx,
            &mut dw,
            db.as_mut(),
        )?,
        _ => {
            return Err(ComputeError::InvalidArgument(
                "unsupported device for conv_transpose2d_bwd",
            ))
        }
    }
    Ok((dx, dw, db))
}

#[allow(clippy::too_many_arguments)]
pub fn deform_conv2d(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w: &DenseTensor,
    offset: &DenseTensor,
    mask: &DenseTensor,
    stride: [usize; 2],
    padding: [usize; 2],
) -> ComputeResult<DenseTensor> {
    let xd = x.dims();
    let wd = w.dims();
    let h_out = (xd[2] + 2 * padding[0] - wd[2]) / stride[0] + 1;
    let w_out = (xd[3] + 2 * padding[1] - wd[3]) / stride[1] + 1;
    let mut out = DenseTensor::allocate(
        ctx,
        &[xd[0] as i64, wd[0] as i64, h_out as i64, w_out as i64],
        x.dtype(),
    )?;
    match ctx.device_kind() {
        DeviceKind::CPU => scpu::cpu_deform_conv2d_fwd_f32(
            ctx.cpu_device().unwrap(),
            x,
            w,
            offset,
            mask,
            stride,
            padding,
            &mut out,
        )?,
        DeviceKind::CUDA => {
            scuda::cuda_deform_conv2d_fwd_f32(ctx, x, w, offset, mask, stride, padding, &mut out)?
        }
        _ => return Err(ComputeError::InvalidArgument("unsupported device for deform_conv2d")),
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn deform_conv2d_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    w: &DenseTensor,
    offset: &DenseTensor,
    mask: &DenseTensor,
    stride: [usize; 2],
    padding: [usize; 2],
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, DenseTensor)> {
    let mut dx = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    let mut dw = DenseTensor::allocate(ctx, &dims_vec(w), w.dtype())?;
    let mut doff = DenseTensor::allocate(ctx, &dims_vec(offset), offset.dtype())?;
    let mut dmask = DenseTensor::allocate(ctx, &dims_vec(mask), mask.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => scpu::cpu_deform_conv2d_bwd_f32(
            ctx.cpu_device().unwrap(),
            dy,
            x,
            w,
            offset,
            mask,
            stride,
            padding,
            &mut dx,
            &mut dw,
            &mut doff,
            &mut dmask,
        )?,
        DeviceKind::CUDA => scuda::cuda_deform_conv2d_bwd_f32(
            ctx,
            dy,
            x,
            w,
            offset,
            mask,
            stride,
            padding,
            &mut dx,
            &mut dw,
            &mut doff,
            &mut dmask,
        )?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for deform_conv2d_bwd")),
    }
    Ok((dx, dw, doff, dmask))
}

pub fn spectral_conv1d(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w_real: &DenseTensor,
    w_imag: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let xd = x.dims();
    let wd = w_real.dims();
    let mut out = DenseTensor::allocate(
        ctx,
        &[xd[0] as i64, wd[0] as i64, xd[2] as i64],
        x.dtype(),
    )?;
    match ctx.device_kind() {
        DeviceKind::CPU => scpu::cpu_spectral_conv1d_fwd_f32(
            ctx.cpu_device().unwrap(),
            x,
            w_real,
            w_imag,
            &mut out,
        )?,
        DeviceKind::CUDA => scuda::cuda_spectral_conv1d_fwd_f32(ctx, x, w_real, w_imag, &mut out)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for spectral_conv1d")),
    }
    Ok(out)
}

pub fn spectral_conv1d_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    w_real: &DenseTensor,
    w_imag: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    let mut dx = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    let mut dwr = DenseTensor::allocate(ctx, &dims_vec(w_real), w_real.dtype())?;
    let mut dwi = DenseTensor::allocate(ctx, &dims_vec(w_imag), w_imag.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => scpu::cpu_spectral_conv1d_bwd_f32(
            ctx.cpu_device().unwrap(),
            dy,
            x,
            w_real,
            w_imag,
            &mut dx,
            &mut dwr,
            &mut dwi,
        )?,
        DeviceKind::CUDA => scuda::cuda_spectral_conv1d_bwd_f32(
            ctx,
            dy,
            x,
            w_real,
            w_imag,
            &mut dx,
            &mut dwr,
            &mut dwi,
        )?,
        _ => {
            return Err(ComputeError::InvalidArgument(
                "unsupported device for spectral_conv1d_bwd",
            ))
        }
    }
    Ok((dx, dwr, dwi))
}

/// Selective State Space Scan forward: returns `(y[B, T, D], h_states[B, T, D, N])`.
pub fn ssm_scan(
    ctx: &ComputeContext,
    x: &DenseTensor,
    a: &DenseTensor,
    b_in: &DenseTensor,
    c_out: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let xd = x.dims();
    let n_state = b_in.dims()[2];
    if n_state > 32 {
        return Err(ComputeError::InvalidArgument("ssm_scan supports n_state <= 32"));
    }
    let mut y = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    let mut h = DenseTensor::allocate(
        ctx,
        &[xd[0] as i64, xd[1] as i64, xd[2] as i64, n_state as i64],
        x.dtype(),
    )?;
    match ctx.device_kind() {
        DeviceKind::CPU => scpu::cpu_ssm_scan_fwd_f32(
            ctx.cpu_device().unwrap(),
            x,
            a,
            b_in,
            c_out,
            &mut y,
            &mut h,
        )?,
        DeviceKind::CUDA => scuda::cuda_ssm_scan_fwd_f32(ctx, x, a, b_in, c_out, &mut y, &mut h)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for ssm_scan")),
    }
    Ok((y, h))
}

#[allow(clippy::too_many_arguments)]
pub fn ssm_scan_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    a: &DenseTensor,
    b_in: &DenseTensor,
    c_out: &DenseTensor,
    h_states: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, DenseTensor)> {
    let mut dx = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    let mut da = DenseTensor::allocate(ctx, &dims_vec(a), a.dtype())?;
    let mut db = DenseTensor::allocate(ctx, &dims_vec(b_in), b_in.dtype())?;
    let mut dc = DenseTensor::allocate(ctx, &dims_vec(c_out), c_out.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => scpu::cpu_ssm_scan_bwd_f32(
            ctx.cpu_device().unwrap(),
            dy,
            x,
            a,
            b_in,
            c_out,
            h_states,
            &mut dx,
            &mut da,
            &mut db,
            &mut dc,
        )?,
        DeviceKind::CUDA => scuda::cuda_ssm_scan_bwd_f32(
            ctx,
            dy,
            x,
            a,
            b_in,
            c_out,
            h_states,
            &mut dx,
            &mut da,
            &mut db,
            &mut dc,
        )?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for ssm_scan_bwd")),
    }
    Ok((dx, da, db, dc))
}

/// Pure-Rust FP64 log-space CTC Loss (`logits: [T, B, V]`) working seamlessly on CPU and GPU!
pub fn ctc_loss_fwd_bwd(
    ctx: &ComputeContext,
    logits: &DenseTensor,
    targets: &[Vec<u32>],
    blank: u32,
) -> ComputeResult<(f32, DenseTensor)> {
    let ld = logits.dims();
    if logits.rank() != 3 {
        return Err(ComputeError::InvalidArgument("ctc_loss expects 3D logits [T, B, V]"));
    }
    let host_logits = logits.to_f32_vec(ctx)?;
    let (loss, dlogits_host) =
        scpu::compute_ctc_loss_host(&host_logits, ld[0], ld[1], ld[2], targets, blank)?;
    let dlogits = DenseTensor::from_f32_slice(ctx, &dims_vec(logits), &dlogits_host)?;
    Ok((loss, dlogits))
}

/// TripletMarginLoss (`anchor[B, D], positive[B, D], negative[B, D]`) -> `(loss, dA, dP, dN)`.
pub fn triplet_margin_loss_fwd_bwd(
    ctx: &ComputeContext,
    anchor: &DenseTensor,
    positive: &DenseTensor,
    negative: &DenseTensor,
    margin: f32,
    eps: f32,
) -> ComputeResult<(f32, DenseTensor, DenseTensor, DenseTensor)> {
    let d = dims_vec(anchor);
    let mut da = DenseTensor::allocate(ctx, &d, anchor.dtype())?;
    let mut dp = DenseTensor::allocate(ctx, &d, anchor.dtype())?;
    let mut dn = DenseTensor::allocate(ctx, &d, anchor.dtype())?;
    let loss = match ctx.device_kind() {
        DeviceKind::CPU => scpu::cpu_triplet_margin_fwd_bwd_f32(
            anchor, positive, negative, margin, eps, &mut da, &mut dp, &mut dn,
        )?,
        DeviceKind::CUDA => scuda::cuda_triplet_margin_fwd_bwd_f32(
            ctx, anchor, positive, negative, margin, eps, &mut da, &mut dp, &mut dn,
        )?,
        _ => {
            return Err(ComputeError::InvalidArgument(
                "unsupported device for triplet_margin_loss",
            ))
        }
    };
    Ok((loss, da, dp, dn))
}
