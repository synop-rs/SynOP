use synop_compute::{
    ComputeContext, ComputeError, ComputeResult, DenseTensor, DomainDispatchMode,
};
use synop_dtype::ScalarDType;
use synop_hal::{DeviceBuffer, KernelArgs, LaunchGrid, blis_gemm_f32};

use crate::backend_compiler::resolve_graph_dispatch_mode;

use super::{compile_g_fn, cpu_f32_ref, write_cpu_f32};

pub fn rmsnorm_into(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w: &DenseTensor,
    rows: usize,
    cols: usize,
    eps_bits: u32,
    out: &DenseTensor,
) -> ComputeResult<()> {
    let eps = f32::from_bits(eps_bits);
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let xs = cpu_f32_ref(x, rows * cols)?;
            let ws = cpu_f32_ref(w, cols)?;
            let mut os = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let base = r * cols;
                let mut ss = 0.0f32;
                for j in 0..cols {
                    let v = xs[base + j];
                    ss += v * v;
                }
                let rstd = 1.0f32 / (ss / cols as f32 + eps).sqrt();
                for j in 0..cols {
                    os[base + j] = xs[base + j] * rstd * ws[j];
                }
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_rmsnorm")?;
            let bufs: [&dyn DeviceBuffer; 3] = [x.buffer(), w.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(rows as u32, 256),
                    &bufs,
                    &[rows as u64, cols as u64, eps_bits as u64],
                ),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_bwd_into(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    w: &DenseTensor,
    rows: usize,
    cols: usize,
    eps_bits: u32,
    out_dx: &DenseTensor,
    out_dw: &DenseTensor,
) -> ComputeResult<()> {
    let eps = f32::from_bits(eps_bits);
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let dys = cpu_f32_ref(dy, rows * cols)?;
            let xs = cpu_f32_ref(x, rows * cols)?;
            let ws = cpu_f32_ref(w, cols)?;
            let mut dxs = vec![0.0f32; rows * cols];
            let mut dws = vec![0.0f32; cols];
            for r in 0..rows {
                let base = r * cols;
                let mut ss = 0.0f32;
                let mut dot = 0.0f32;
                for j in 0..cols {
                    let xv = xs[base + j];
                    ss += xv * xv;
                    dot += dys[base + j] * ws[j] * xv;
                }
                let rstd = 1.0f32 / (ss / cols as f32 + eps).sqrt();
                let coeff = dot * (rstd * rstd * rstd) / cols as f32;
                for j in 0..cols {
                    let xv = xs[base + j];
                    let g = dys[base + j];
                    dxs[base + j] = g * ws[j] * rstd - xv * coeff;
                    dws[j] += g * xv * rstd;
                }
            }
            write_cpu_f32(ctx, out_dx, &dxs)?;
            write_cpu_f32(ctx, out_dw, &dws)?;
        }
        DomainDispatchMode::NativeCuda => {
            let kz = compile_g_fn(ctx, "synop_g_zero")?;
            ctx.device().launch(
                ctx.stream().as_ref(),
                kz.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(cols.div_ceil(256) as u32, 256),
                    &[out_dw.buffer()],
                    &[cols as u64],
                ),
                &ctx.exec_ctx(),
            )?;
            let k = compile_g_fn(ctx, "synop_g_rmsnorm_bwd")?;
            let bufs: [&dyn DeviceBuffer; 5] = [
                dy.buffer(),
                x.buffer(),
                w.buffer(),
                out_dx.buffer(),
                out_dw.buffer(),
            ];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(rows as u32, 256),
                    &bufs,
                    &[rows as u64, cols as u64, eps_bits as u64],
                ),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

/// Real single-pass Fused Residual-Add + RMSNorm (`(a + b, rmsnorm(a + b, w, eps))`).
#[allow(clippy::too_many_arguments)]
pub fn fused_add_rmsnorm_into(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    w: &DenseTensor,
    rows: usize,
    cols: usize,
    eps_bits: u32,
    out_res: &DenseTensor,
    out_norm: &DenseTensor,
) -> ComputeResult<()> {
    let eps = f32::from_bits(eps_bits);
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let as_ = cpu_f32_ref(a, rows * cols)?;
            let bs_ = cpu_f32_ref(b, rows * cols)?;
            let ws = cpu_f32_ref(w, cols)?;
            let mut res = vec![0.0f32; rows * cols];
            let mut norm = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let base = r * cols;
                let mut ss = 0.0f32;
                for j in 0..cols {
                    let v = as_[base + j] + bs_[base + j];
                    res[base + j] = v;
                    ss += v * v;
                }
                let rstd = 1.0f32 / (ss / cols as f32 + eps).sqrt();
                for j in 0..cols {
                    norm[base + j] = res[base + j] * rstd * ws[j];
                }
            }
            write_cpu_f32(ctx, out_res, &res)?;
            write_cpu_f32(ctx, out_norm, &norm)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_fused_add_rmsnorm")?;
            let bufs: [&dyn DeviceBuffer; 5] = [
                a.buffer(),
                b.buffer(),
                w.buffer(),
                out_res.buffer(),
                out_norm.buffer(),
            ];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(rows as u32, 256),
                    &bufs,
                    &[rows as u64, cols as u64, eps_bits as u64],
                ),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

pub fn swiglu_into(
    ctx: &ComputeContext,
    gate: &DenseTensor,
    up: &DenseTensor,
    out: &DenseTensor,
    numel: usize,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let gs = cpu_f32_ref(gate, numel)?;
            let us = cpu_f32_ref(up, numel)?;
            let mut os = vec![0.0f32; numel];
            for i in 0..numel {
                let g = gs[i];
                os[i] = (g / (1.0 + (-g).exp())) * us[i];
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_swiglu")?;
            let bufs: [&dyn DeviceBuffer; 3] = [gate.buffer(), up.buffer(), out.buffer()];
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

pub fn swiglu_bwd_into(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    gate: &DenseTensor,
    up: &DenseTensor,
    out_dgate: &DenseTensor,
    out_dup: &DenseTensor,
    numel: usize,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let dys = cpu_f32_ref(dy, numel)?;
            let gs = cpu_f32_ref(gate, numel)?;
            let us = cpu_f32_ref(up, numel)?;
            let mut dg = vec![0.0f32; numel];
            let mut du = vec![0.0f32; numel];
            for i in 0..numel {
                let g = gs[i];
                let u = us[i];
                let go = dys[i];
                let s = 1.0f32 / (1.0 + (-g).exp());
                let silu_g = g * s;
                let dsilu_g = s + g * s * (1.0 - s);
                dg[i] = go * u * dsilu_g;
                du[i] = go * silu_g;
            }
            write_cpu_f32(ctx, out_dgate, &dg)?;
            write_cpu_f32(ctx, out_dup, &du)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_swiglu_bwd")?;
            let bufs: [&dyn DeviceBuffer; 5] = [
                dy.buffer(),
                gate.buffer(),
                up.buffer(),
                out_dgate.buffer(),
                out_dup.buffer(),
            ];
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

pub fn mse_loss_grad_into(
    ctx: &ComputeContext,
    pred: &DenseTensor,
    target: &DenseTensor,
    out_loss: &DenseTensor,
    out_dpred: &DenseTensor,
    numel: usize,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let ps = cpu_f32_ref(pred, numel)?;
            let ts = cpu_f32_ref(target, numel)?;
            let mut dp = vec![0.0f32; numel];
            let inv_n = 1.0f32 / numel as f32;
            let two_inv_n = 2.0f32 * inv_n;
            let mut sq = 0.0f64;
            for i in 0..numel {
                let d = ps[i] - ts[i];
                dp[i] = two_inv_n * d;
                sq += (d as f64) * (d as f64);
            }
            let loss = (sq / numel as f64) as f32;
            write_cpu_f32(ctx, out_loss, &[loss])?;
            write_cpu_f32(ctx, out_dpred, &dp)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_mse_loss_grad")?;
            let bufs: [&dyn DeviceBuffer; 4] = [
                pred.buffer(),
                target.buffer(),
                out_loss.buffer(),
                out_dpred.buffer(),
            ];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d(1, 256), &bufs, &[numel as u64]),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_into(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    m: usize,
    n: usize,
    k: usize,
    transpose_a: bool,
    transpose_b: bool,
    out: &DenseTensor,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let as_ = cpu_f32_ref(a, m * k)?;
            let bs_ = cpu_f32_ref(b, n * k)?;
            let mut os = vec![0.0f32; m * n];
            if !transpose_a && !transpose_b {
                blis_gemm_f32(m, n, k, 1.0, as_, k, bs_, n, 0.0, &mut os, n);
            } else {
                let cpu = ctx
                    .service::<synop_hal::CpuDevice>()
                    .ok_or(ComputeError::InvalidArgument("CpuDevice service required for CPU graph matmul"))?;
                cpu.pool().parallel_for_chunks_mut(&mut os, n, 4, |r, out_row| {
                    for c in 0..n {
                        let mut acc = 0.0f32;
                        for p in 0..k {
                            let av = if transpose_a { as_[p * m + r] } else { as_[r * k + p] };
                            let bv = if transpose_b { bs_[c * k + p] } else { bs_[p * n + c] };
                            acc += av * bv;
                        }
                        out_row[c] = acc;
                    }
                });
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            if !transpose_a {
                let blas = ctx
                    .service::<synop_hal::CudaBlasService>()
                    .ok_or(ComputeError::InvalidArgument("CudaBlasService required for graph matmul"))?;
                blas.gemm_row_major(
                    ctx.stream().as_ref(),
                    m,
                    n,
                    k,
                    ScalarDType::F32,
                    ScalarDType::F32,
                    ScalarDType::F32,
                    transpose_b,
                    false,
                    1.0,
                    a.buffer(),
                    b.buffer(),
                    0.0,
                    out.buffer(),
                    None,
                    None,
                )?;
            } else {
                let kern = compile_g_fn(ctx, "synop_g_matmul_ta")?;
                let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
                let tiles = m.div_ceil(16) * n.div_ceil(16);
                ctx.device().launch(
                    ctx.stream().as_ref(),
                    kern.as_ref(),
                    &KernelArgs::new(
                        LaunchGrid::new_1d(tiles as u32, 256),
                        &bufs,
                        &[m as u64, n as u64, k as u64, transpose_b as u64],
                    ),
                    &ctx.exec_ctx(),
                )?;
            }
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}
