//! Unified CPU/CUDA L1 Dispatch for Universal PyTorch Operators:
//! Activations (`ReLU`/`GELU`/`SiLU`/`Sigmoid`/`Tanh`), `sub`/`mul`/`add_bias`/`dropout`,
//! `LayerNorm`/`GroupNorm`/`BatchNorm2d`, `Conv2d`/`Conv1d`/`MaxPool2d`/`AvgPool2d`/`AdaptiveAvgPool2d`,
//! `MSE`/`L1`/`Huber`/`BCEWithLogits`/`KLDiv`, `GcnAggregate`, and `LifStep`.

use synop_dtype::{ScalarDType, StorageFormat};
use crate::backend::{
    resolve_dispatch_mode, shared_cpu_bridge_ctx, BackendRegistry, DomainDispatchMode,
};
use crate::kernels::tensor_core_cpu::BinaryBroadcastOp;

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
    let x = x.as_contiguous(ctx)?;
    let x = x.as_ref();
    let dt = x.dtype();
    if dt == ScalarDType::BF16
        && x.numel() % 8 == 0
        && resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
    {
        let mut y = DenseTensor::allocate(ctx, &dims_vec(x), ScalarDType::BF16)?;
        ucuda::cuda_activation_fwd_bf16_vec8(ctx, x, op, &mut y)?;
        return Ok(y);
    }
    if dt != ScalarDType::F32 {
        let x32 = x.cast(ctx, ScalarDType::F32)?;
        let y32 = activation(ctx, &x32, op)?;
        return y32.cast(ctx, dt);
    }
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut y = DenseTensor::allocate(ctx, &dims_vec(x), ScalarDType::F32)?;
            ucpu::cpu_activation_fwd_f32(ctx.require_cpu_device()?, x, op, &mut y)?;
            Ok(y)
        }
        DomainDispatchMode::NativeCuda => {
            let mut y = DenseTensor::allocate(ctx, &dims_vec(x), ScalarDType::F32)?;
            ucuda::cuda_activation_fwd_f32(ctx, x, op, &mut y)?;
            Ok(y)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            activation(&cpu, &x.to_device(ctx, &cpu)?, op)?.to_device(&cpu, ctx)
        }
    }
}

pub fn activation_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    op: ActivationOp,
) -> ComputeResult<DenseTensor> {
    let dy = dy.as_contiguous(ctx)?;
    let x = x.as_contiguous(ctx)?;
    let (dy, x) = (dy.as_ref(), x.as_ref());
    let dt = x.dtype();
    if dt != ScalarDType::F32 || dy.dtype() != ScalarDType::F32 {
        let dy32 = if dy.dtype() == ScalarDType::F32 { dy.clone() } else { dy.cast(ctx, ScalarDType::F32)? };
        let x32 = if dt == ScalarDType::F32 { x.clone() } else { x.cast(ctx, ScalarDType::F32)? };
        let dx32 = activation_bwd(ctx, &dy32, &x32, op)?;
        return if dt == ScalarDType::F32 { Ok(dx32) } else { dx32.cast(ctx, dt) };
    }
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut dx = DenseTensor::allocate(ctx, &dims_vec(x), ScalarDType::F32)?;
            ucpu::cpu_activation_bwd_f32(ctx.require_cpu_device()?, dy, x, op, &mut dx)?;
            Ok(dx)
        }
        DomainDispatchMode::NativeCuda => {
            let mut dx = DenseTensor::allocate(ctx, &dims_vec(x), ScalarDType::F32)?;
            ucuda::cuda_activation_bwd_f32(ctx, dy, x, op, &mut dx)?;
            Ok(dx)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            activation_bwd(&cpu, &dy.to_device(ctx, &cpu)?, &x.to_device(ctx, &cpu)?, op)?
                .to_device(&cpu, ctx)
        }
    }
}

pub fn sub(ctx: &ComputeContext, a: &DenseTensor, b: &DenseTensor) -> ComputeResult<DenseTensor> {
    if (!a.is_contiguous() || !b.is_contiguous())
        && a.rank() == b.rank()
        && a.dims()[..a.rank()] == b.dims()[..b.rank()]
        && a.dtype() == b.dtype()
    {
        return crate::tensor::strided_binary_op(ctx, a, b, 1);
    }
    if a.storage_format() != StorageFormat::Dense(ScalarDType::F32)
        || b.storage_format() != StorageFormat::Dense(ScalarDType::F32)
        || resolve_dispatch_mode(ctx)? == DomainDispatchMode::HostBridged
    {
        return BackendRegistry::global()
            .get(ctx.device_kind())?
            .binary_broadcast_typed(ctx, a, b, BinaryBroadcastOp::Sub);
    }
    let mut y = DenseTensor::allocate(ctx, &dims_vec(a), a.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ucpu::cpu_sub_f32(ctx.require_cpu_device()?, a, b, &mut y)?,
        DomainDispatchMode::NativeCuda => ucuda::cuda_sub_f32(ctx, a, b, &mut y)?,
        DomainDispatchMode::HostBridged => unreachable!(),
    }
    Ok(y)
}

pub fn mul(ctx: &ComputeContext, a: &DenseTensor, b: &DenseTensor) -> ComputeResult<DenseTensor> {
    if (!a.is_contiguous() || !b.is_contiguous())
        && a.rank() == b.rank()
        && a.dims()[..a.rank()] == b.dims()[..b.rank()]
        && a.dtype() == b.dtype()
    {
        return crate::tensor::strided_binary_op(ctx, a, b, 2);
    }
    if a.storage_format() != StorageFormat::Dense(ScalarDType::F32)
        || b.storage_format() != StorageFormat::Dense(ScalarDType::F32)
        || resolve_dispatch_mode(ctx)? == DomainDispatchMode::HostBridged
    {
        return BackendRegistry::global()
            .get(ctx.device_kind())?
            .binary_broadcast_typed(ctx, a, b, BinaryBroadcastOp::Mul);
    }
    let mut y = DenseTensor::allocate(ctx, &dims_vec(a), a.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ucpu::cpu_mul_f32(ctx.require_cpu_device()?, a, b, &mut y)?,
        DomainDispatchMode::NativeCuda => ucuda::cuda_mul_f32(ctx, a, b, &mut y)?,
        DomainDispatchMode::HostBridged => unreachable!(),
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
    let x = x.as_contiguous(ctx)?;
    let bias = bias.as_contiguous(ctx)?;
    let (x, bias) = (x.as_ref(), bias.as_ref());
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
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut y = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
            ucpu::cpu_add_bias_f32(ctx.require_cpu_device()?, x, bias, c_dim, spatial, &mut y)?;
            Ok(y)
        }
        DomainDispatchMode::NativeCuda => {
            let mut y = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
            ucuda::cuda_add_bias_f32(ctx, x, bias, c_dim, spatial, &mut y)?;
            Ok(y)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            add_bias(&cpu, &x.to_device(ctx, &cpu)?, &bias.to_device(ctx, &cpu)?, axis)?
                .to_device(&cpu, ctx)
        }
    }
}

pub fn bias_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    axis: usize,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, dy);
    let rank = dy.rank();
    let dd = dy.dims();
    let c_dim = dd[axis];
    let spatial: usize = dd[axis + 1..rank].iter().product::<usize>().max(1);
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut db = DenseTensor::allocate(ctx, &[c_dim as i64], dy.dtype())?;
            ucpu::cpu_bias_bwd_f32(ctx.require_cpu_device()?, dy, c_dim, spatial, &mut db)?;
            Ok(db)
        }
        DomainDispatchMode::NativeCuda => {
            let mut db = DenseTensor::allocate(ctx, &[c_dim as i64], dy.dtype())?;
            ucuda::cuda_bias_bwd_f32(ctx, dy, c_dim, spatial, &mut db)?;
            Ok(db)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            bias_bwd(&cpu, &dy.to_device(ctx, &cpu)?, axis)?.to_device(&cpu, ctx)
        }
    }
}

/// Stateless Philox4x32 Dropout (apply same `(p, seed)` for backward!).
pub fn dropout(
    ctx: &ComputeContext,
    x: &DenseTensor,
    p: f32,
    seed: u64,
) -> ComputeResult<DenseTensor> {
    let x = x.as_contiguous(ctx)?;
    let x = x.as_ref();
    let mut y = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ucpu::cpu_dropout_f32(ctx.require_cpu_device()?, x, p, seed, &mut y)?,
        DomainDispatchMode::NativeCuda => ucuda::cuda_dropout_f32(ctx, x, p, seed, &mut y)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for dropout")),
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
    let x = x.as_contiguous(ctx)?;
    let gamma = gamma.as_contiguous(ctx)?;
    let beta = beta.as_contiguous(ctx)?;
    let (x, gamma, beta) = (x.as_ref(), gamma.as_ref(), beta.as_ref());
    let d = x.dims()[x.rank() - 1];
    let rows = x.numel() / d;
    let mut y = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    let mut mean = DenseTensor::allocate(ctx, &[rows as i64], ScalarDType::F32)?;
    let mut rstd = DenseTensor::allocate(ctx, &[rows as i64], ScalarDType::F32)?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ucpu::cpu_layernorm_fwd_f32(
            ctx.require_cpu_device()?,
            x,
            gamma,
            beta,
            eps,
            &mut y,
            &mut mean,
            &mut rstd,
        )?,
        DomainDispatchMode::NativeCuda => {
            ucuda::cuda_layernorm_fwd_f32(ctx, x, gamma, beta, eps, &mut y, &mut mean, &mut rstd)?
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for layernorm")),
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
    let dy = dy.as_contiguous(ctx)?;
    let x = x.as_contiguous(ctx)?;
    let gamma = gamma.as_contiguous(ctx)?;
    let mean = mean.as_contiguous(ctx)?;
    let rstd = rstd.as_contiguous(ctx)?;
    let (dy, x, gamma, mean, rstd) = (dy.as_ref(), x.as_ref(), gamma.as_ref(), mean.as_ref(), rstd.as_ref());
    let d = gamma.numel();
    let mut dx = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    let mut dg = DenseTensor::allocate(ctx, &[d as i64], ScalarDType::F32)?;
    let mut db = DenseTensor::allocate(ctx, &[d as i64], ScalarDType::F32)?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ucpu::cpu_layernorm_bwd_f32(
            ctx.require_cpu_device()?,
            dy,
            x,
            gamma,
            mean,
            rstd,
            &mut dx,
            &mut dg,
            &mut db,
        )?,
        DomainDispatchMode::NativeCuda => {
            ucuda::cuda_layernorm_bwd_f32(ctx, dy, x, gamma, mean, rstd, &mut dx, &mut dg, &mut db)?
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for layernorm_bwd")),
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
    let x = x.as_contiguous(ctx)?;
    let gamma = gamma.as_contiguous(ctx)?;
    let beta = beta.as_contiguous(ctx)?;
    let (x, gamma, beta) = (x.as_ref(), gamma.as_ref(), beta.as_ref());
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
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ucpu::cpu_groupnorm_fwd_f32(
            ctx.require_cpu_device()?,
            x,
            gamma,
            beta,
            num_groups,
            eps,
            &mut y,
            &mut mean,
            &mut rstd,
        )?,
        DomainDispatchMode::NativeCuda => ucuda::cuda_groupnorm_fwd_f32(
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
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for groupnorm")),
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
    let dy = dy.as_contiguous(ctx)?;
    let x = x.as_contiguous(ctx)?;
    let gamma = gamma.as_contiguous(ctx)?;
    let mean = mean.as_contiguous(ctx)?;
    let rstd = rstd.as_contiguous(ctx)?;
    let (dy, x, gamma, mean, rstd) = (dy.as_ref(), x.as_ref(), gamma.as_ref(), mean.as_ref(), rstd.as_ref());
    let c = gamma.numel();
    let mut dx = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    let mut dg = DenseTensor::allocate(ctx, &[c as i64], ScalarDType::F32)?;
    let mut db = DenseTensor::allocate(ctx, &[c as i64], ScalarDType::F32)?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ucpu::cpu_groupnorm_bwd_f32(
            ctx.require_cpu_device()?,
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
        DomainDispatchMode::NativeCuda => ucuda::cuda_groupnorm_bwd_f32(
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
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for groupnorm_bwd")),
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
    let x = x.as_contiguous(ctx)?;
    let gamma = gamma.as_contiguous(ctx)?;
    let beta = beta.as_contiguous(ctx)?;
    let running_mean = running_mean.as_contiguous(ctx)?;
    let running_var = running_var.as_contiguous(ctx)?;
    let (x, gamma, beta, running_mean, running_var) = (x.as_ref(), gamma.as_ref(), beta.as_ref(), running_mean.as_ref(), running_var.as_ref());
    let c = x.dims()[1];
    let mut y = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    let mut sm = DenseTensor::allocate(ctx, &[c as i64], ScalarDType::F32)?;
    let mut sr = DenseTensor::allocate(ctx, &[c as i64], ScalarDType::F32)?;
    let mut nrm = DenseTensor::allocate(ctx, &[c as i64], ScalarDType::F32)?;
    let mut nrv = DenseTensor::allocate(ctx, &[c as i64], ScalarDType::F32)?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ucpu::cpu_batchnorm2d_fwd_f32(
            ctx.require_cpu_device()?,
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
        DomainDispatchMode::NativeCuda => ucuda::cuda_batchnorm2d_fwd_f32(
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
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for batchnorm2d")),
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
    ensure_contiguous!(ctx, dy, x, gamma, save_mean, save_rstd);
    let c = gamma.numel();
    let mut dx = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    let mut dg = DenseTensor::allocate(ctx, &[c as i64], ScalarDType::F32)?;
    let mut db = DenseTensor::allocate(ctx, &[c as i64], ScalarDType::F32)?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ucpu::cpu_batchnorm2d_bwd_f32(
            ctx.require_cpu_device()?,
            dy,
            x,
            gamma,
            save_mean,
            save_rstd,
            &mut dx,
            &mut dg,
            &mut db,
        )?,
        DomainDispatchMode::NativeCuda => ucuda::cuda_batchnorm2d_bwd_f32(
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
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for batchnorm2d_bwd")),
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
    let x = x.as_contiguous(ctx)?;
    let w = w.as_contiguous(ctx)?;
    let bias_owned = match bias {
        Some(b) => Some(b.as_contiguous(ctx)?),
        None => None,
    };
    let (x, w, bias) = (x.as_ref(), w.as_ref(), bias_owned.as_deref());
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
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ucpu::cpu_conv2d_fwd_f32(
            ctx.require_cpu_device()?,
            x,
            w,
            bias,
            stride,
            padding,
            dilation,
            groups,
            &mut out,
        )?,
        DomainDispatchMode::NativeCuda => {
            ucuda::cuda_conv2d_fwd_f32(ctx, x, w, bias, stride, padding, dilation, groups, &mut out)?
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for conv2d")),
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
    let dy = dy.as_contiguous(ctx)?;
    let x = x.as_contiguous(ctx)?;
    let w = w.as_contiguous(ctx)?;
    let (dy, x, w) = (dy.as_ref(), x.as_ref(), w.as_ref());
    let mut dx = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    let mut dw = DenseTensor::allocate(ctx, &dims_vec(w), w.dtype())?;
    let mut db = if has_bias {
        Some(DenseTensor::allocate(ctx, &[w.dims()[0] as i64], w.dtype())?)
    } else {
        None
    };
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ucpu::cpu_conv2d_bwd_f32(
            ctx.require_cpu_device()?,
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
        DomainDispatchMode::NativeCuda => ucuda::cuda_conv2d_bwd_f32(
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
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for conv2d_bwd")),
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
    let x = x.as_contiguous(ctx)?;
    let w = w.as_contiguous(ctx)?;
    let (x, w) = (x.as_ref(), w.as_ref());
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
    let dy = dy.as_contiguous(ctx)?;
    let x = x.as_contiguous(ctx)?;
    let w = w.as_contiguous(ctx)?;
    let (dy, x, w) = (dy.as_ref(), x.as_ref(), w.as_ref());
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
    let x = x.as_contiguous(ctx)?;
    let x = x.as_ref();
    let xd = x.dims();
    let h_out = (xd[2] + 2 * padding[0] - kernel[0]) / stride[0] + 1;
    let w_out = (xd[3] + 2 * padding[1] - kernel[1]) / stride[1] + 1;
    let out_dims = [xd[0] as i64, xd[1] as i64, h_out as i64, w_out as i64];
    let mut out = DenseTensor::allocate(ctx, &out_dims, x.dtype())?;
    let mut argmax = DenseTensor::allocate(ctx, &out_dims, ScalarDType::U32)?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ucpu::cpu_max_pool2d_fwd_f32(
            ctx.require_cpu_device()?,
            x,
            kernel,
            stride,
            padding,
            &mut out,
            &mut argmax,
        )?,
        DomainDispatchMode::NativeCuda => {
            ucuda::cuda_max_pool2d_fwd_f32(ctx, x, kernel, stride, padding, &mut out, &mut argmax)?
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for max_pool2d")),
    }
    Ok((out, argmax))
}

pub fn max_pool2d_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    argmax: &DenseTensor,
    in_dims: &[i64],
) -> ComputeResult<DenseTensor> {
    let dy = dy.as_contiguous(ctx)?;
    let argmax = argmax.as_contiguous(ctx)?;
    let (dy, argmax) = (dy.as_ref(), argmax.as_ref());
    let mut dx = DenseTensor::allocate(ctx, in_dims, dy.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            ucpu::cpu_max_pool2d_bwd_f32(ctx.require_cpu_device()?, dy, argmax, &mut dx)?
        }
        DomainDispatchMode::NativeCuda => ucuda::cuda_max_pool2d_bwd_f32(ctx, dy, argmax, &mut dx)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for max_pool2d_bwd")),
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
    let x = x.as_contiguous(ctx)?;
    let x = x.as_ref();
    let xd = x.dims();
    let h_out = (xd[2] + 2 * padding[0] - kernel[0]) / stride[0] + 1;
    let w_out = (xd[3] + 2 * padding[1] - kernel[1]) / stride[1] + 1;
    let mut out = DenseTensor::allocate(
        ctx,
        &[xd[0] as i64, xd[1] as i64, h_out as i64, w_out as i64],
        x.dtype(),
    )?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ucpu::cpu_avg_pool2d_fwd_f32(
            ctx.require_cpu_device()?,
            x,
            kernel,
            stride,
            padding,
            false,
            &mut out,
        )?,
        DomainDispatchMode::NativeCuda => {
            ucuda::cuda_avg_pool2d_fwd_f32(ctx, x, kernel, stride, padding, false, &mut out)?
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for avg_pool2d")),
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
    ensure_contiguous!(ctx, dy);
    let mut dx = DenseTensor::allocate(ctx, in_dims, dy.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ucpu::cpu_avg_pool2d_bwd_f32(
            ctx.require_cpu_device()?,
            dy,
            kernel,
            stride,
            padding,
            false,
            &mut dx,
        )?,
        DomainDispatchMode::NativeCuda => {
            ucuda::cuda_avg_pool2d_bwd_f32(ctx, dy, kernel, stride, padding, false, &mut dx)?
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for avg_pool2d_bwd")),
    }
    Ok(dx)
}

pub fn adaptive_avg_pool2d(
    ctx: &ComputeContext,
    x: &DenseTensor,
    out_hw: [usize; 2],
) -> ComputeResult<DenseTensor> {
    let x = x.as_contiguous(ctx)?;
    let x = x.as_ref();
    let xd = x.dims();
    let mut out = DenseTensor::allocate(
        ctx,
        &[xd[0] as i64, xd[1] as i64, out_hw[0] as i64, out_hw[1] as i64],
        x.dtype(),
    )?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ucpu::cpu_avg_pool2d_fwd_f32(
            ctx.require_cpu_device()?,
            x,
            [1, 1],
            [1, 1],
            [0, 0],
            true,
            &mut out,
        )?,
        DomainDispatchMode::NativeCuda => {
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
    ensure_contiguous!(ctx, dy);
    let mut dx = DenseTensor::allocate(ctx, in_dims, dy.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ucpu::cpu_avg_pool2d_bwd_f32(
            ctx.require_cpu_device()?,
            dy,
            [1, 1],
            [1, 1],
            [0, 0],
            true,
            &mut dx,
        )?,
        DomainDispatchMode::NativeCuda => {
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
    let pred = pred.as_contiguous(ctx)?;
    let target = target.as_contiguous(ctx)?;
    let (pred, target) = (pred.as_ref(), target.as_ref());
    let (loss, dp) = match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut dp = DenseTensor::allocate(ctx, &dims_vec(pred), pred.dtype())?;
            let loss = ucpu::cpu_mse_loss_fwd_bwd_f32(pred, target, &mut dp)?;
            (loss, dp)
        }
        DomainDispatchMode::NativeCuda => {
            let mut dp = DenseTensor::allocate(ctx, &dims_vec(pred), pred.dtype())?;
            let loss = ucuda::cuda_loss_fwd_bwd_f32(ctx, pred, target, pred.numel(), 0, 0.0, &mut dp)?;
            (loss, dp)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let (loss, dph) = mse_loss_fwd_bwd(
                &cpu,
                &pred.to_device(ctx, &cpu)?,
                &target.to_device(ctx, &cpu)?,
            )?;
            (loss, dph.to_device(&cpu, ctx)?)
        }
    };
    ctx.assert_finite_f32_if_strict(loss, "mse_loss_fwd_bwd")?;
    dp.assert_finite_if_strict(ctx, "mse_loss_fwd_bwd")?;
    Ok((loss, dp))
}

pub fn l1_loss_fwd_bwd(
    ctx: &ComputeContext,
    pred: &DenseTensor,
    target: &DenseTensor,
) -> ComputeResult<(f32, DenseTensor)> {
    let pred = pred.as_contiguous(ctx)?;
    let target = target.as_contiguous(ctx)?;
    let (pred, target) = (pred.as_ref(), target.as_ref());
    let mut dp = DenseTensor::allocate(ctx, &dims_vec(pred), pred.dtype())?;
    let loss = match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ucpu::cpu_l1_loss_fwd_bwd_f32(pred, target, &mut dp)?,
        DomainDispatchMode::NativeCuda => {
            ucuda::cuda_loss_fwd_bwd_f32(ctx, pred, target, pred.numel(), 1, 0.0, &mut dp)?
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for l1_loss")),
    };
    ctx.assert_finite_f32_if_strict(loss, "l1_loss_fwd_bwd")?;
    dp.assert_finite_if_strict(ctx, "l1_loss_fwd_bwd")?;
    Ok((loss, dp))
}

pub fn huber_loss_fwd_bwd(
    ctx: &ComputeContext,
    pred: &DenseTensor,
    target: &DenseTensor,
    delta: f32,
) -> ComputeResult<(f32, DenseTensor)> {
    let pred = pred.as_contiguous(ctx)?;
    let target = target.as_contiguous(ctx)?;
    let (pred, target) = (pred.as_ref(), target.as_ref());
    let mut dp = DenseTensor::allocate(ctx, &dims_vec(pred), pred.dtype())?;
    let loss = match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ucpu::cpu_huber_loss_fwd_bwd_f32(pred, target, delta, &mut dp)?,
        DomainDispatchMode::NativeCuda => {
            ucuda::cuda_loss_fwd_bwd_f32(ctx, pred, target, pred.numel(), 2, delta, &mut dp)?
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for huber_loss")),
    };
    ctx.assert_finite_f32_if_strict(loss, "huber_loss_fwd_bwd")?;
    dp.assert_finite_if_strict(ctx, "huber_loss_fwd_bwd")?;
    Ok((loss, dp))
}

pub fn bce_with_logits_fwd_bwd(
    ctx: &ComputeContext,
    logits: &DenseTensor,
    targets: &DenseTensor,
) -> ComputeResult<(f32, DenseTensor)> {
    let logits = logits.as_contiguous(ctx)?;
    let targets = targets.as_contiguous(ctx)?;
    let (logits, targets) = (logits.as_ref(), targets.as_ref());
    let mut dx = DenseTensor::allocate(ctx, &dims_vec(logits), logits.dtype())?;
    let loss = match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ucpu::cpu_bce_with_logits_fwd_bwd_f32(logits, targets, &mut dx)?,
        DomainDispatchMode::NativeCuda => {
            ucuda::cuda_loss_fwd_bwd_f32(ctx, logits, targets, logits.numel(), 3, 0.0, &mut dx)?
        }
        _ => {
            return Err(ComputeError::InvalidArgument(
                "unsupported device for bce_with_logits",
            ))
        }
    };
    ctx.assert_finite_f32_if_strict(loss, "bce_with_logits_fwd_bwd")?;
    dx.assert_finite_if_strict(ctx, "bce_with_logits_fwd_bwd")?;
    Ok((loss, dx))
}

pub fn kl_div_fwd_bwd(
    ctx: &ComputeContext,
    log_probs: &DenseTensor,
    target_probs: &DenseTensor,
) -> ComputeResult<(f32, DenseTensor)> {
    let log_probs = log_probs.as_contiguous(ctx)?;
    let target_probs = target_probs.as_contiguous(ctx)?;
    let (log_probs, target_probs) = (log_probs.as_ref(), target_probs.as_ref());
    let rows = log_probs.dims()[0];
    let mut dlq = DenseTensor::allocate(ctx, &dims_vec(log_probs), log_probs.dtype())?;
    let loss = match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ucpu::cpu_kl_div_fwd_bwd_f32(log_probs, target_probs, &mut dlq)?,
        DomainDispatchMode::NativeCuda => {
            ucuda::cuda_loss_fwd_bwd_f32(ctx, log_probs, target_probs, rows, 4, 0.0, &mut dlq)?
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for kl_div")),
    };
    ctx.assert_finite_f32_if_strict(loss, "kl_div_fwd_bwd")?;
    dlq.assert_finite_if_strict(ctx, "kl_div_fwd_bwd")?;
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
    ensure_contiguous!(ctx, x, edge_src, edge_dst, edge_weight);
    let mut out = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            ucpu::cpu_gcn_aggregate_fwd_f32(x, edge_src, edge_dst, edge_weight, &mut out)?
        }
        DomainDispatchMode::NativeCuda => {
            ucuda::cuda_gcn_agg_f32(ctx, x, edge_src, edge_dst, edge_weight, &mut out)?
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for gcn_aggregate")),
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
    ensure_contiguous!(ctx, dout, edge_src, edge_dst, edge_weight);
    let mut dx = DenseTensor::allocate(ctx, &dims_vec(dout), dout.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            ucpu::cpu_gcn_aggregate_bwd_f32(dout, edge_src, edge_dst, edge_weight, &mut dx)?
        }
        // Transpose edge direction: from = edge_dst, to = edge_src!
        DomainDispatchMode::NativeCuda => {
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
    ensure_contiguous!(ctx, x, v_prev);
    let d = dims_vec(x);
    let mut spikes = DenseTensor::allocate(ctx, &d, x.dtype())?;
    let mut v_next = DenseTensor::allocate(ctx, &d, x.dtype())?;
    let mut v_pre = DenseTensor::allocate(ctx, &d, x.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ucpu::cpu_lif_step_fwd_f32(
            x,
            v_prev,
            beta,
            threshold,
            &mut spikes,
            &mut v_next,
            &mut v_pre,
        )?,
        DomainDispatchMode::NativeCuda => ucuda::cuda_lif_step_fwd_f32(
            ctx,
            x,
            v_prev,
            beta,
            threshold,
            &mut spikes,
            &mut v_next,
            &mut v_pre,
        )?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for lif_step")),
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
    ensure_contiguous!(ctx, dspikes, dv_next, v_pre);
    let d = dims_vec(v_pre);
    let mut dx = DenseTensor::allocate(ctx, &d, v_pre.dtype())?;
    let mut dvp = DenseTensor::allocate(ctx, &d, v_pre.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ucpu::cpu_lif_step_bwd_f32(
            dspikes,
            dv_next,
            v_pre,
            beta,
            threshold,
            surrogate_alpha,
            &mut dx,
            &mut dvp,
        )?,
        DomainDispatchMode::NativeCuda => ucuda::cuda_lif_step_bwd_f32(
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
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for lif_step_bwd")),
    }
    Ok((dx, dvp))
}
