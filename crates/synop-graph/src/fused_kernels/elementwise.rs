use synop_compute::{
    ActivationOp, ComputeContext, ComputeError, ComputeResult, DenseTensor, DomainDispatchMode,
};
use synop_hal::{DeviceBuffer, KernelArgs, LaunchGrid};

use crate::backend_compiler::resolve_graph_dispatch_mode;

use super::{
    act_code, compile_g_fn, cpu_apply_act, cpu_apply_act_deriv, cpu_f32_ref, write_cpu_f32,
};

pub fn add_into(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    out: &DenseTensor,
    numel: usize,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let as_ = cpu_f32_ref(a, numel)?;
            let bs_ = cpu_f32_ref(b, numel)?;
            let mut os = vec![0.0f32; numel];
            for i in 0..numel {
                os[i] = as_[i] + bs_[i];
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_add")?;
            let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256), &bufs, &[numel as u64]),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

pub fn sub_into(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    out: &DenseTensor,
    numel: usize,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let as_ = cpu_f32_ref(a, numel)?;
            let bs_ = cpu_f32_ref(b, numel)?;
            let mut os = vec![0.0f32; numel];
            for i in 0..numel {
                os[i] = as_[i] - bs_[i];
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_sub")?;
            let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256), &bufs, &[numel as u64]),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

pub fn mul_into(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    out: &DenseTensor,
    numel: usize,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let as_ = cpu_f32_ref(a, numel)?;
            let bs_ = cpu_f32_ref(b, numel)?;
            let mut os = vec![0.0f32; numel];
            for i in 0..numel {
                os[i] = as_[i] * bs_[i];
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_mul")?;
            let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256), &bufs, &[numel as u64]),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

pub fn scale_into(
    ctx: &ComputeContext,
    x: &DenseTensor,
    factor_bits: u32,
    out: &DenseTensor,
    numel: usize,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let factor = f32::from_bits(factor_bits);
            let xs = cpu_f32_ref(x, numel)?;
            let mut os = vec![0.0f32; numel];
            for i in 0..numel {
                os[i] = xs[i] * factor;
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_scale")?;
            let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256),
                    &bufs,
                    &[numel as u64, factor_bits as u64],
                ),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

pub fn activation_into(
    ctx: &ComputeContext,
    x: &DenseTensor,
    op: ActivationOp,
    out: &DenseTensor,
    numel: usize,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let xs = cpu_f32_ref(x, numel)?;
            let mut os = vec![0.0f32; numel];
            for i in 0..numel {
                os[i] = cpu_apply_act(xs[i], op);
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_act")?;
            let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256),
                    &bufs,
                    &[numel as u64, act_code(op)],
                ),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

pub fn activation_bwd_into(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    op: ActivationOp,
    out: &DenseTensor,
    numel: usize,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let dys = cpu_f32_ref(dy, numel)?;
            let xs = cpu_f32_ref(x, numel)?;
            let mut os = vec![0.0f32; numel];
            for i in 0..numel {
                os[i] = dys[i] * cpu_apply_act_deriv(xs[i], op);
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_act_bwd")?;
            let bufs: [&dyn DeviceBuffer; 3] = [dy.buffer(), x.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256),
                    &bufs,
                    &[numel as u64, act_code(op)],
                ),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

pub fn add_bias_into(
    ctx: &ComputeContext,
    x: &DenseTensor,
    bias: &DenseTensor,
    dims: &[i64],
    axis: usize,
    out: &DenseTensor,
) -> ComputeResult<()> {
    let dim = dims[axis] as usize;
    let inner: usize = dims[axis + 1..].iter().map(|&d| d as usize).product::<usize>().max(1);
    let numel: usize = dims.iter().map(|&d| d as usize).product();
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let xs = cpu_f32_ref(x, numel)?;
            let bs = cpu_f32_ref(bias, dim)?;
            let mut os = vec![0.0f32; numel];
            for i in 0..numel {
                os[i] = xs[i] + bs[(i / inner) % dim];
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_add_bias")?;
            let bufs: [&dyn DeviceBuffer; 3] = [x.buffer(), bias.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256),
                    &bufs,
                    &[numel as u64, dim as u64, inner as u64],
                ),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

pub fn bias_bwd_into(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    dy_dims: &[i64],
    axis: usize,
    dim: usize,
    out: &DenseTensor,
) -> ComputeResult<()> {
    let outer: usize = dy_dims[..axis].iter().map(|&d| d as usize).product::<usize>().max(1);
    let inner: usize = dy_dims[axis + 1..].iter().map(|&d| d as usize).product::<usize>().max(1);
    let numel = outer * dim * inner;
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let dys = cpu_f32_ref(dy, numel)?;
            let mut os = vec![0.0f32; dim];
            for o in 0..outer {
                for (c, out_c) in os.iter_mut().enumerate().take(dim) {
                    let base = (o * dim + c) * inner;
                    let mut acc = 0.0f32;
                    for i in 0..inner {
                        acc += dys[base + i];
                    }
                    *out_c += acc;
                }
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_bias_bwd")?;
            let bufs: [&dyn DeviceBuffer; 2] = [dy.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(dim as u32, 256),
                    &bufs,
                    &[outer as u64, dim as u64, inner as u64],
                ),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

/// Real single-pass Fused Bias + Activation kernel (`act(x + bias)`).
#[allow(clippy::too_many_arguments)]
pub fn fused_bias_act_into(
    ctx: &ComputeContext,
    x: &DenseTensor,
    bias: &DenseTensor,
    dims: &[i64],
    axis: usize,
    op: ActivationOp,
    out: &DenseTensor,
) -> ComputeResult<()> {
    let dim = dims[axis] as usize;
    let inner: usize = dims[axis + 1..].iter().map(|&d| d as usize).product::<usize>().max(1);
    let numel: usize = dims.iter().map(|&d| d as usize).product();
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let xs = cpu_f32_ref(x, numel)?;
            let bs = cpu_f32_ref(bias, dim)?;
            let mut os = vec![0.0f32; numel];
            for i in 0..numel {
                os[i] = cpu_apply_act(xs[i] + bs[(i / inner) % dim], op);
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_fused_bias_act")?;
            let bufs: [&dyn DeviceBuffer; 3] = [x.buffer(), bias.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256),
                    &bufs,
                    &[numel as u64, dim as u64, inner as u64, act_code(op)],
                ),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}
