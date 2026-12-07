//! Unified CPU/CUDA L1 Dispatch for Universal PyTorch Operators:
//! Activations (`ReLU`/`GELU`/`SiLU`/`Sigmoid`/`Tanh`), `sub`/`mul`/`add_bias`/`dropout`,
//! `LayerNorm`/`GroupNorm`/`BatchNorm2d`, `Conv2d`/`Conv1d`/`MaxPool2d`/`AvgPool2d`/`AdaptiveAvgPool2d`,
//! `MSE`/`L1`/`Huber`/`BCEWithLogits`/`KLDiv`, `GcnAggregate`, and `LifStep`.

use synop_dtype::ScalarDType;
use synop_hal::DeviceKind;

use crate::kernels::universal_cpu::{self as ucpu, ActivationOp};
use crate::kernels::universal_cuda as ucuda;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

fn dims_vec(t: &DenseTensor) -> Vec<i64> {
    let d = t.dims();
    (0..t.rank()).map(|i| d[i] as i64).collect()
}

pub fn activation(
    ctx: &ComputeContext,
    x: &DenseTensor,
    op: ActivationOp,
) -> ComputeResult<DenseTensor> {
    let mut y = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => ucpu::cpu_activation_fwd_f32(ctx.cpu_device().unwrap(), x, op, &mut y)?,
        DeviceKind::CUDA => ucuda::cuda_activation_fwd_f32(ctx, x, op, &mut y)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for activation")),
    }
    Ok(y)
}

pub fn activation_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    op: ActivationOp,
) -> ComputeResult<DenseTensor> {
    let mut dx = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => {
            ucpu::cpu_activation_bwd_f32(ctx.cpu_device().unwrap(), dy, x, op, &mut dx)?
        }
        DeviceKind::CUDA => ucuda::cuda_activation_bwd_f32(ctx, dy, x, op, &mut dx)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for activation_bwd")),
    }
    Ok(dx)
}

pub fn sub(ctx: &ComputeContext, a: &DenseTensor, b: &DenseTensor) -> ComputeResult<DenseTensor> {
    let mut y = DenseTensor::allocate(ctx, &dims_vec(a), a.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => ucpu::cpu_sub_f32(ctx.cpu_device().unwrap(), a, b, &mut y)?,
        DeviceKind::CUDA => ucuda::cuda_sub_f32(ctx, a, b, &mut y)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for sub")),
    }
    Ok(y)
}

pub fn mul(ctx: &ComputeContext, a: &DenseTensor, b: &DenseTensor) -> ComputeResult<DenseTensor> {
    let mut y = DenseTensor::allocate(ctx, &dims_vec(a), a.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => ucpu::cpu_mul_f32(ctx.cpu_device().unwrap(), a, b, &mut y)?,
        DeviceKind::CUDA => ucuda::cuda_mul_f32(ctx, a, b, &mut y)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for mul")),
    }
    Ok(y)
}

/// Adds 1D `bias[C]` along `axis` (e.g., last axis for Linear `[..., C]`, axis 1 for NCHW `[N, C, H, W]`).
pub fn add_bias(
    ctx: &ComputeContext,
    x: &DenseTensor,
    bias: &DenseTensor,
    axis: usize,
) -> ComputeResult<DenseTensor> {
    let rank = x.rank();
    if axis >= rank {
        return Err(ComputeError::InvalidArgument("add_bias axis out of bounds"));
    }
    let xd = x.dims();
    let c_dim = xd[axis];
    if bias.numel() != c_dim {
        return Err(ComputeError::InvalidArgument("add_bias length mismatch"));
    }
    let spatial: usize = xd[axis + 1..rank].iter().product::<usize>().max(1);
    let mut y = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => {
            ucpu::cpu_add_bias_f32(ctx.cpu_device().unwrap(), x, bias, c_dim, spatial, &mut y)?
        }
        DeviceKind::CUDA => ucuda::cuda_add_bias_f32(ctx, x, bias, c_dim, spatial, &mut y)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for add_bias")),
    }
    Ok(y)
}

pub fn bias_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    axis: usize,
) -> ComputeResult<DenseTensor> {
    let rank = dy.rank();
    let dd = dy.dims();
    let c_dim = dd[axis];
    let spatial: usize = dd[axis + 1..rank].iter().product::<usize>().max(1);
    let mut db = DenseTensor::allocate(ctx, &[c_dim as i64], dy.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => {
            ucpu::cpu_bias_bwd_f32(ctx.cpu_device().unwrap(), dy, c_dim, spatial, &mut db)?
        }
        DeviceKind::CUDA => ucuda::cuda_bias_bwd_f32(ctx, dy, c_dim, spatial, &mut db)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for bias_bwd")),
    }
    Ok(db)
}

/// Stateless Philox4x32 Dropout (apply same `(p, seed)` for backward!).
pub fn dropout(
    ctx: &ComputeContext,
    x: &DenseTensor,
    p: f32,
    seed: u64,
) -> ComputeResult<DenseTensor> {
    let mut y = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => ucpu::cpu_dropout_f32(ctx.cpu_device().unwrap(), x, p, seed, &mut y)?,
        DeviceKind::CUDA => ucuda::cuda_dropout_f32(ctx, x, p, seed, &mut y)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for dropout")),
    }
    Ok(y)
}

/// LayerNorm forward over the last dimension: returns `(y, mean, rstd)`.
pub fn layernorm(
    ctx: &ComputeContext,
    x: &DenseTensor,
    gamma: &DenseTensor,
    beta: &DenseTensor,
    eps: f32,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    let d = x.dims()[x.rank() - 1];
    let rows = x.numel() / d;
    let mut y = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    let mut mean = DenseTensor::allocate(ctx, &[rows as i64], ScalarDType::F32)?;
    let mut rstd = DenseTensor::allocate(ctx, &[rows as i64], ScalarDType::F32)?;
    match ctx.device_kind() {
        DeviceKind::CPU => ucpu::cpu_layernorm_fwd_f32(
            ctx.cpu_device().unwrap(),
            x,
            gamma,
            beta,
            eps,
            &mut y,
            &mut mean,
            &mut rstd,
        )?,
        DeviceKind::CUDA => {
            ucuda::cuda_layernorm_fwd_f32(ctx, x, gamma, beta, eps, &mut y, &mut mean, &mut rstd)?
        }
        _ => return Err(ComputeError::InvalidArgument("unsupported device for layernorm")),
    }
    Ok((y, mean, rstd))
}

pub fn layernorm_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    gamma: &DenseTensor,
    mean: &DenseTensor,
    rstd: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    let d = gamma.numel();
    let mut dx = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    let mut dg = DenseTensor::allocate(ctx, &[d as i64], ScalarDType::F32)?;
    let mut db = DenseTensor::allocate(ctx, &[d as i64], ScalarDType::F32)?;
    match ctx.device_kind() {
        DeviceKind::CPU => ucpu::cpu_layernorm_bwd_f32(
            ctx.cpu_device().unwrap(),
            dy,
            x,
            gamma,
            mean,
            rstd,
            &mut dx,
            &mut dg,
            &mut db,
        )?,
        DeviceKind::CUDA => {
            ucuda::cuda_layernorm_bwd_f32(ctx, dy, x, gamma, mean, rstd, &mut dx, &mut dg, &mut db)?
        }
        _ => return Err(ComputeError::InvalidArgument("unsupported device for layernorm_bwd")),
    }
    Ok((dx, dg, db))
}

/// GroupNorm forward on `[N, C, ...]`: returns `(y, mean[N*G], rstd[N*G])`.
pub fn groupnorm(
    ctx: &ComputeContext,
    x: &DenseTensor,
    gamma: &DenseTensor,
    beta: &DenseTensor,
    num_groups: usize,
    eps: f32,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    let xd = x.dims();
    let (n, c) = (xd[0], xd[1]);
    if num_groups == 0 || c % num_groups != 0 {
        return Err(ComputeError::InvalidArgument(
            "groupnorm channels must be divisible by num_groups",
        ));
    }
    let mut y = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    let mut mean = DenseTensor::allocate(ctx, &[(n * num_groups) as i64], ScalarDType::F32)?;
    let mut rstd = DenseTensor::allocate(ctx, &[(n * num_groups) as i64], ScalarDType::F32)?;
    match ctx.device_kind() {
        DeviceKind::CPU => ucpu::cpu_groupnorm_fwd_f32(
            ctx.cpu_device().unwrap(),
            x,
            gamma,
            beta,
            num_groups,
            eps,
            &mut y,
            &mut mean,
            &mut rstd,
        )?,
        DeviceKind::CUDA => ucuda::cuda_groupnorm_fwd_f32(
            ctx,
            x,
            gamma,
            beta,
            num_groups,
            eps,
            &mut y,
            &mut mean,
            &mut rstd,
        )?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for groupnorm")),
    }
    Ok((y, mean, rstd))
}

#[allow(clippy::too_many_arguments)]
pub fn groupnorm_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    gamma: &DenseTensor,
    mean: &DenseTensor,
    rstd: &DenseTensor,
    num_groups: usize,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    let c = gamma.numel();
    let mut dx = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    let mut dg = DenseTensor::allocate(ctx, &[c as i64], ScalarDType::F32)?;
    let mut db = DenseTensor::allocate(ctx, &[c as i64], ScalarDType::F32)?;
    match ctx.device_kind() {
        DeviceKind::CPU => ucpu::cpu_groupnorm_bwd_f32(
            ctx.cpu_device().unwrap(),
            dy,
            x,
            gamma,
            mean,
            rstd,
            num_groups,
            &mut dx,
            &mut dg,
            &mut db,
        )?,
        DeviceKind::CUDA => ucuda::cuda_groupnorm_bwd_f32(
            ctx,
            dy,
            x,
            gamma,
            mean,
            rstd,
            num_groups,
            &mut dx,
            &mut dg,
            &mut db,
        )?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for groupnorm_bwd")),
    }
    Ok((dx, dg, db))
}

/// Pure-functional BatchNorm2d forward (`[N, C, H, W]`):
/// returns `(y, save_mean, save_rstd, new_running_mean, new_running_var)`.
#[allow(clippy::too_many_arguments)]
pub fn batchnorm2d(
    ctx: &ComputeContext,
    x: &DenseTensor,
    gamma: &DenseTensor,
    beta: &DenseTensor,
    running_mean: &DenseTensor,
    running_var: &DenseTensor,
    is_train: bool,
    momentum: f32,
    eps: f32,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, DenseTensor, DenseTensor)> {
    let c = x.dims()[1];
    let mut y = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    let mut sm = DenseTensor::allocate(ctx, &[c as i64], ScalarDType::F32)?;
    let mut sr = DenseTensor::allocate(ctx, &[c as i64], ScalarDType::F32)?;
    let mut nrm = DenseTensor::allocate(ctx, &[c as i64], ScalarDType::F32)?;
    let mut nrv = DenseTensor::allocate(ctx, &[c as i64], ScalarDType::F32)?;
    match ctx.device_kind() {
        DeviceKind::CPU => ucpu::cpu_batchnorm2d_fwd_f32(
            ctx.cpu_device().unwrap(),
            x,
            gamma,
            beta,
            running_mean,
            running_var,
            is_train,
            momentum,
            eps,
            &mut y,
            &mut sm,
            &mut sr,
            &mut nrm,
            &mut nrv,
        )?,
        DeviceKind::CUDA => ucuda::cuda_batchnorm2d_fwd_f32(
            ctx,
            x,
            gamma,
            beta,
            running_mean,
            running_var,
            is_train,
            momentum,
            eps,
            &mut y,
            &mut sm,
            &mut sr,
            &mut nrm,
            &mut nrv,
        )?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for batchnorm2d")),
    }
    Ok((y, sm, sr, nrm, nrv))
}

pub fn batchnorm2d_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    gamma: &DenseTensor,
    save_mean: &DenseTensor,
    save_rstd: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    let c = gamma.numel();
    let mut dx = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    let mut dg = DenseTensor::allocate(ctx, &[c as i64], ScalarDType::F32)?;
    let mut db = DenseTensor::allocate(ctx, &[c as i64], ScalarDType::F32)?;
    match ctx.device_kind() {
        DeviceKind::CPU => ucpu::cpu_batchnorm2d_bwd_f32(
            ctx.cpu_device().unwrap(),
            dy,
            x,
            gamma,
            save_mean,
            save_rstd,
            &mut dx,
            &mut dg,
            &mut db,
        )?,
        DeviceKind::CUDA => ucuda::cuda_batchnorm2d_bwd_f32(
            ctx,
            dy,
            x,
            gamma,
            save_mean,
            save_rstd,
            &mut dx,
            &mut dg,
            &mut db,
        )?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for batchnorm2d_bwd")),
    }
    Ok((dx, dg, db))
}

/// Conv2d forward (`[N, C_in, H, W]`, `w[C_out, C_in/groups, kH, kW]`, optional `bias[C_out]`).
#[allow(clippy::too_many_arguments)]
pub fn conv2d(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w: &DenseTensor,
    bias: Option<&DenseTensor>,
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
) -> ComputeResult<DenseTensor> {
    let xd = x.dims();
    let wd = w.dims();
    let (n, h_in, w_in) = (xd[0], xd[2], xd[3]);
    let (c_out, kh, kw) = (wd[0], wd[2], wd[3]);
    let h_out = (h_in + 2 * padding[0] - dilation[0] * (kh - 1) - 1) / stride[0] + 1;
    let w_out = (w_in + 2 * padding[1] - dilation[1] * (kw - 1) - 1) / stride[1] + 1;
    let mut out = DenseTensor::allocate(
        ctx,
        &[n as i64, c_out as i64, h_out as i64, w_out as i64],
        x.dtype(),
    )?;
    match ctx.device_kind() {
        DeviceKind::CPU => ucpu::cpu_conv2d_fwd_f32(
            ctx.cpu_device().unwrap(),
            x,
            w,
            bias,
            stride,
            padding,
            dilation,
            groups,
            &mut out,
        )?,
        DeviceKind::CUDA => {
            ucuda::cuda_conv2d_fwd_f32(ctx, x, w, bias, stride, padding, dilation, groups, &mut out)?
        }
        _ => return Err(ComputeError::InvalidArgument("unsupported device for conv2d")),
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn conv2d_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    w: &DenseTensor,
    has_bias: bool,
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
) -> ComputeResult<(DenseTensor, DenseTensor, Option<DenseTensor>)> {
    let mut dx = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    let mut dw = DenseTensor::allocate(ctx, &dims_vec(w), w.dtype())?;
    let mut db = if has_bias {
        Some(DenseTensor::allocate(ctx, &[w.dims()[0] as i64], w.dtype())?)
    } else {
        None
    };
    match ctx.device_kind() {
        DeviceKind::CPU => ucpu::cpu_conv2d_bwd_f32(
            ctx.cpu_device().unwrap(),
            dy,
            x,
            w,
            stride,
            padding,
            dilation,
            groups,
            &mut dx,
            &mut dw,
            db.as_mut(),
        )?,
        DeviceKind::CUDA => ucuda::cuda_conv2d_bwd_f32(
            ctx,
            dy,
            x,
            w,
            stride,
            padding,
            dilation,
            groups,
            &mut dx,
            &mut dw,
            db.as_mut(),
        )?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for conv2d_bwd")),
    }
    Ok((dx, dw, db))
}

/// Conv1d forward (`[N, C_in, L]`, `w[C_out, C_in/groups, kL]`) via zero-copy `H=1` reshape to Conv2d!
#[allow(clippy::too_many_arguments)]
pub fn conv1d(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w: &DenseTensor,
    bias: Option<&DenseTensor>,
    stride: usize,
    padding: usize,
    dilation: usize,
    groups: usize,
) -> ComputeResult<DenseTensor> {
    let xd = x.dims();
    let wd = w.dims();
    let x4 = x.reshape(&[xd[0] as i64, xd[1] as i64, 1, xd[2] as i64])?;
    let w4 = w.reshape(&[wd[0] as i64, wd[1] as i64, 1, wd[2] as i64])?;
    let y4 = conv2d(
        ctx,
        &x4,
        &w4,
        bias,
        [1, stride],
        [0, padding],
        [1, dilation],
        groups,
    )?;
    let yd = y4.dims();
    y4.reshape(&[yd[0] as i64, yd[1] as i64, yd[3] as i64])
}

#[allow(clippy::too_many_arguments)]
pub fn conv1d_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    w: &DenseTensor,
    has_bias: bool,
    stride: usize,
    padding: usize,
    dilation: usize,
    groups: usize,
) -> ComputeResult<(DenseTensor, DenseTensor, Option<DenseTensor>)> {
    let dyd = dy.dims();
    let xd = x.dims();
    let wd = w.dims();
    let dy4 = dy.reshape(&[dyd[0] as i64, dyd[1] as i64, 1, dyd[2] as i64])?;
    let x4 = x.reshape(&[xd[0] as i64, xd[1] as i64, 1, xd[2] as i64])?;
    let w4 = w.reshape(&[wd[0] as i64, wd[1] as i64, 1, wd[2] as i64])?;
    let (dx4, dw4, db) = conv2d_bwd(
        ctx,
        &dy4,
        &x4,
        &w4,
        has_bias,
        [1, stride],
        [0, padding],
        [1, dilation],
        groups,
    )?;
    let dx = dx4.reshape(&[xd[0] as i64, xd[1] as i64, xd[2] as i64])?;
    let dw = dw4.reshape(&[wd[0] as i64, wd[1] as i64, wd[2] as i64])?;
    Ok((dx, dw, db))
}

/// MaxPool2d forward: returns `(out, argmax_u32)`.
pub fn max_pool2d(
    ctx: &ComputeContext,
    x: &DenseTensor,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let xd = x.dims();
    let h_out = (xd[2] + 2 * padding[0] - kernel[0]) / stride[0] + 1;
    let w_out = (xd[3] + 2 * padding[1] - kernel[1]) / stride[1] + 1;
    let out_dims = [xd[0] as i64, xd[1] as i64, h_out as i64, w_out as i64];
    let mut out = DenseTensor::allocate(ctx, &out_dims, x.dtype())?;
    let mut argmax = DenseTensor::allocate(ctx, &out_dims, ScalarDType::U32)?;
    match ctx.device_kind() {
        DeviceKind::CPU => ucpu::cpu_max_pool2d_fwd_f32(
            ctx.cpu_device().unwrap(),
            x,
            kernel,
            stride,
            padding,
            &mut out,
            &mut argmax,
        )?,
        DeviceKind::CUDA => {
            ucuda::cuda_max_pool2d_fwd_f32(ctx, x, kernel, stride, padding, &mut out, &mut argmax)?
        }
        _ => return Err(ComputeError::InvalidArgument("unsupported device for max_pool2d")),
    }
    Ok((out, argmax))
}

pub fn max_pool2d_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    argmax: &DenseTensor,
    in_dims: &[i64],
) -> ComputeResult<DenseTensor> {
    let mut dx = DenseTensor::allocate(ctx, in_dims, dy.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => {
            ucpu::cpu_max_pool2d_bwd_f32(ctx.cpu_device().unwrap(), dy, argmax, &mut dx)?
        }
        DeviceKind::CUDA => ucuda::cuda_max_pool2d_bwd_f32(ctx, dy, argmax, &mut dx)?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for max_pool2d_bwd")),
    }
    Ok(dx)
}

pub fn avg_pool2d(
    ctx: &ComputeContext,
    x: &DenseTensor,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
) -> ComputeResult<DenseTensor> {
    let xd = x.dims();
    let h_out = (xd[2] + 2 * padding[0] - kernel[0]) / stride[0] + 1;
    let w_out = (xd[3] + 2 * padding[1] - kernel[1]) / stride[1] + 1;
    let mut out = DenseTensor::allocate(
        ctx,
        &[xd[0] as i64, xd[1] as i64, h_out as i64, w_out as i64],
        x.dtype(),
    )?;
    match ctx.device_kind() {
        DeviceKind::CPU => ucpu::cpu_avg_pool2d_fwd_f32(
            ctx.cpu_device().unwrap(),
            x,
            kernel,
            stride,
            padding,
            false,
            &mut out,
        )?,
        DeviceKind::CUDA => {
            ucuda::cuda_avg_pool2d_fwd_f32(ctx, x, kernel, stride, padding, false, &mut out)?
        }
        _ => return Err(ComputeError::InvalidArgument("unsupported device for avg_pool2d")),
    }
    Ok(out)
}

pub fn avg_pool2d_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    in_dims: &[i64],
) -> ComputeResult<DenseTensor> {
    let mut dx = DenseTensor::allocate(ctx, in_dims, dy.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => ucpu::cpu_avg_pool2d_bwd_f32(
            ctx.cpu_device().unwrap(),
            dy,
            kernel,
            stride,
            padding,
            false,
            &mut dx,
        )?,
        DeviceKind::CUDA => {
            ucuda::cuda_avg_pool2d_bwd_f32(ctx, dy, kernel, stride, padding, false, &mut dx)?
        }
        _ => return Err(ComputeError::InvalidArgument("unsupported device for avg_pool2d_bwd")),
    }
    Ok(dx)
}

pub fn adaptive_avg_pool2d(
    ctx: &ComputeContext,
    x: &DenseTensor,
    out_hw: [usize; 2],
) -> ComputeResult<DenseTensor> {
    let xd = x.dims();
    let mut out = DenseTensor::allocate(
        ctx,
        &[xd[0] as i64, xd[1] as i64, out_hw[0] as i64, out_hw[1] as i64],
        x.dtype(),
    )?;
    match ctx.device_kind() {
        DeviceKind::CPU => ucpu::cpu_avg_pool2d_fwd_f32(
            ctx.cpu_device().unwrap(),
            x,
            [1, 1],
            [1, 1],
            [0, 0],
            true,
            &mut out,
        )?,
        DeviceKind::CUDA => {
            ucuda::cuda_avg_pool2d_fwd_f32(ctx, x, [1, 1], [1, 1], [0, 0], true, &mut out)?
        }
        _ => {
            return Err(ComputeError::InvalidArgument(
                "unsupported device for adaptive_avg_pool2d",
            ))
        }
    }
    Ok(out)
}

pub fn adaptive_avg_pool2d_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    in_dims: &[i64],
) -> ComputeResult<DenseTensor> {
    let mut dx = DenseTensor::allocate(ctx, in_dims, dy.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => ucpu::cpu_avg_pool2d_bwd_f32(
            ctx.cpu_device().unwrap(),
            dy,
            [1, 1],
            [1, 1],
            [0, 0],
            true,
            &mut dx,
        )?,
        DeviceKind::CUDA => {
            ucuda::cuda_avg_pool2d_bwd_f32(ctx, dy, [1, 1], [1, 1], [0, 0], true, &mut dx)?
        }
        _ => {
            return Err(ComputeError::InvalidArgument(
                "unsupported device for adaptive_avg_pool2d_bwd",
            ))
        }
    }
    Ok(dx)
}

pub fn mse_loss_fwd_bwd(
    ctx: &ComputeContext,
    pred: &DenseTensor,
    target: &DenseTensor,
) -> ComputeResult<(f32, DenseTensor)> {
    let mut dp = DenseTensor::allocate(ctx, &dims_vec(pred), pred.dtype())?;
    let loss = match ctx.device_kind() {
        DeviceKind::CPU => ucpu::cpu_mse_loss_fwd_bwd_f32(pred, target, &mut dp)?,
        DeviceKind::CUDA => {
            ucuda::cuda_loss_fwd_bwd_f32(ctx, pred, target, pred.numel(), 0, 0.0, &mut dp)?
        }
        _ => return Err(ComputeError::InvalidArgument("unsupported device for mse_loss")),
    };
    Ok((loss, dp))
}

pub fn l1_loss_fwd_bwd(
    ctx: &ComputeContext,
    pred: &DenseTensor,
    target: &DenseTensor,
) -> ComputeResult<(f32, DenseTensor)> {
    let mut dp = DenseTensor::allocate(ctx, &dims_vec(pred), pred.dtype())?;
    let loss = match ctx.device_kind() {
        DeviceKind::CPU => ucpu::cpu_l1_loss_fwd_bwd_f32(pred, target, &mut dp)?,
        DeviceKind::CUDA => {
            ucuda::cuda_loss_fwd_bwd_f32(ctx, pred, target, pred.numel(), 1, 0.0, &mut dp)?
        }
        _ => return Err(ComputeError::InvalidArgument("unsupported device for l1_loss")),
    };
    Ok((loss, dp))
}

pub fn huber_loss_fwd_bwd(
    ctx: &ComputeContext,
    pred: &DenseTensor,
    target: &DenseTensor,
    delta: f32,
) -> ComputeResult<(f32, DenseTensor)> {
    let mut dp = DenseTensor::allocate(ctx, &dims_vec(pred), pred.dtype())?;
    let loss = match ctx.device_kind() {
        DeviceKind::CPU => ucpu::cpu_huber_loss_fwd_bwd_f32(pred, target, delta, &mut dp)?,
        DeviceKind::CUDA => {
            ucuda::cuda_loss_fwd_bwd_f32(ctx, pred, target, pred.numel(), 2, delta, &mut dp)?
        }
        _ => return Err(ComputeError::InvalidArgument("unsupported device for huber_loss")),
    };
    Ok((loss, dp))
}

pub fn bce_with_logits_fwd_bwd(
    ctx: &ComputeContext,
    logits: &DenseTensor,
    targets: &DenseTensor,
) -> ComputeResult<(f32, DenseTensor)> {
    let mut dx = DenseTensor::allocate(ctx, &dims_vec(logits), logits.dtype())?;
    let loss = match ctx.device_kind() {
        DeviceKind::CPU => ucpu::cpu_bce_with_logits_fwd_bwd_f32(logits, targets, &mut dx)?,
        DeviceKind::CUDA => {
            ucuda::cuda_loss_fwd_bwd_f32(ctx, logits, targets, logits.numel(), 3, 0.0, &mut dx)?
        }
        _ => {
            return Err(ComputeError::InvalidArgument(
                "unsupported device for bce_with_logits",
            ))
        }
    };
    Ok((loss, dx))
}

pub fn kl_div_fwd_bwd(
    ctx: &ComputeContext,
    log_probs: &DenseTensor,
    target_probs: &DenseTensor,
) -> ComputeResult<(f32, DenseTensor)> {
    let rows = log_probs.dims()[0];
    let mut dlq = DenseTensor::allocate(ctx, &dims_vec(log_probs), log_probs.dtype())?;
    let loss = match ctx.device_kind() {
        DeviceKind::CPU => ucpu::cpu_kl_div_fwd_bwd_f32(log_probs, target_probs, &mut dlq)?,
        DeviceKind::CUDA => {
            ucuda::cuda_loss_fwd_bwd_f32(ctx, log_probs, target_probs, rows, 4, 0.0, &mut dlq)?
        }
        _ => return Err(ComputeError::InvalidArgument("unsupported device for kl_div")),
    };
    Ok((loss, dlq))
}

/// Graph Neural Network sparse COO message passing (`out[dst[e]] += w[e] * x[src[e]]`).
pub fn gcn_aggregate(
    ctx: &ComputeContext,
    x: &DenseTensor,
    edge_src: &DenseTensor,
    edge_dst: &DenseTensor,
    edge_weight: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let mut out = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => {
            ucpu::cpu_gcn_aggregate_fwd_f32(x, edge_src, edge_dst, edge_weight, &mut out)?
        }
        DeviceKind::CUDA => {
            ucuda::cuda_gcn_agg_f32(ctx, x, edge_src, edge_dst, edge_weight, &mut out)?
        }
        _ => return Err(ComputeError::InvalidArgument("unsupported device for gcn_aggregate")),
    }
    Ok(out)
}

pub fn gcn_aggregate_bwd(
    ctx: &ComputeContext,
    dout: &DenseTensor,
    edge_src: &DenseTensor,
    edge_dst: &DenseTensor,
    edge_weight: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let mut dx = DenseTensor::allocate(ctx, &dims_vec(dout), dout.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => {
            ucpu::cpu_gcn_aggregate_bwd_f32(dout, edge_src, edge_dst, edge_weight, &mut dx)?
        }
        // Transpose edge direction: from = edge_dst, to = edge_src!
        DeviceKind::CUDA => {
            ucuda::cuda_gcn_agg_f32(ctx, dout, edge_dst, edge_src, edge_weight, &mut dx)?
        }
        _ => {
            return Err(ComputeError::InvalidArgument(
                "unsupported device for gcn_aggregate_bwd",
            ))
        }
    }
    Ok(dx)
}

/// Pure-functional LIF Spiking Neuron step: returns `(spikes, v_next, v_pre)`.
pub fn lif_step(
    ctx: &ComputeContext,
    x: &DenseTensor,
    v_prev: &DenseTensor,
    beta: f32,
    threshold: f32,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    let d = dims_vec(x);
    let mut spikes = DenseTensor::allocate(ctx, &d, x.dtype())?;
    let mut v_next = DenseTensor::allocate(ctx, &d, x.dtype())?;
    let mut v_pre = DenseTensor::allocate(ctx, &d, x.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => ucpu::cpu_lif_step_fwd_f32(
            x,
            v_prev,
            beta,
            threshold,
            &mut spikes,
            &mut v_next,
            &mut v_pre,
        )?,
        DeviceKind::CUDA => ucuda::cuda_lif_step_fwd_f32(
            ctx,
            x,
            v_prev,
            beta,
            threshold,
            &mut spikes,
            &mut v_next,
            &mut v_pre,
        )?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for lif_step")),
    }
    Ok((spikes, v_next, v_pre))
}

#[allow(clippy::too_many_arguments)]
pub fn lif_step_bwd(
    ctx: &ComputeContext,
    dspikes: &DenseTensor,
    dv_next: &DenseTensor,
    v_pre: &DenseTensor,
    beta: f32,
    threshold: f32,
    surrogate_alpha: f32,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let d = dims_vec(v_pre);
    let mut dx = DenseTensor::allocate(ctx, &d, v_pre.dtype())?;
    let mut dvp = DenseTensor::allocate(ctx, &d, v_pre.dtype())?;
    match ctx.device_kind() {
        DeviceKind::CPU => ucpu::cpu_lif_step_bwd_f32(
            dspikes,
            dv_next,
            v_pre,
            beta,
            threshold,
            surrogate_alpha,
            &mut dx,
            &mut dvp,
        )?,
        DeviceKind::CUDA => ucuda::cuda_lif_step_bwd_f32(
            ctx,
            dspikes,
            dv_next,
            v_pre,
            beta,
            threshold,
            surrogate_alpha,
            &mut dx,
            &mut dvp,
        )?,
        _ => return Err(ComputeError::InvalidArgument("unsupported device for lif_step_bwd")),
    }
    Ok((dx, dvp))
}
