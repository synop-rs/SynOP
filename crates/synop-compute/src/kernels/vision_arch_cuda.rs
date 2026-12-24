//! CUDA launchers for Vision / Detection / SAM 2-3 / DINOv2-3 architectures:
//! `adaln_zero`, `mrope_3d`, `natten_2d`, `roi_align_2d`, `dino_koleo_loss`, `dino_sinkhorn_knopp`.

use std::sync::{Arc, OnceLock};

use synop_dtype::ScalarDType;
use synop_hal::{CompiledKernel, DeviceBuffer, LaunchGrid};

use crate::kernels::cuda_common::{compile_cuda_with_common, float_dtype_code, launch_1d, launch_grid};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

const VISION_ARCH_CUDA_BODY: &str = include_str!("shaders/vision_arch.cu");

fn compile_vision(ctx: &ComputeContext, entry: &'static str) -> ComputeResult<Arc<dyn CompiledKernel>> {
    static SRC: OnceLock<String> = OnceLock::new();
    compile_cuda_with_common(ctx, &SRC, VISION_ARCH_CUDA_BODY, entry)
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_adaln_zero(
    ctx: &ComputeContext,
    x: &DenseTensor,
    shift: &DenseTensor,
    scale: &DenseTensor,
    gate: Option<&DenseTensor>,
    residual: Option<&DenseTensor>,
    eps: f32,
) -> ComputeResult<DenseTensor> {
    let xd = x.dims();
    let d = xd[x.rank() - 1];
    let n = x.numel() / d;
    let dt_code = float_dtype_code(x.dtype())?;
    let bcast_cond = u64::from(shift.numel() == d);
    let has_gr = u64::from(gate.is_some() && residual.is_some());
    let out_dims: Vec<i64> = (0..x.rank()).map(|i| xd[i] as i64).collect();
    let out = DenseTensor::allocate(ctx, &out_dims, x.dtype())?;
    let kern = compile_vision(ctx, "synop_adaln_zero")?;
    let bufs: [&dyn DeviceBuffer; 6] = [
        x.buffer(),
        shift.buffer(),
        scale.buffer(),
        gate.map_or(x.buffer(), |t| t.buffer()),
        residual.map_or(x.buffer(), |t| t.buffer()),
        out.buffer(),
    ];
    launch_grid(
        ctx,
        &kern,
        LaunchGrid::new_1d(n as u32, 256),
        &bufs,
        &[n as u64, d as u64, eps.to_bits() as u64, has_gr, bcast_cond, dt_code],
    )?;
    Ok(out)
}

pub fn cuda_mrope_3d(
    ctx: &ComputeContext,
    x: &DenseTensor,
    pos_t: &DenseTensor,
    pos_h: &DenseTensor,
    pos_w: &DenseTensor,
    theta_base: f32,
) -> ComputeResult<DenseTensor> {
    if x.rank() != 4 {
        return Err(ComputeError::InvalidArgument("mrope_3d expects 4D x [B, H, S, D]"));
    }
    let xd = x.dims();
    let (b, h, s, d) = (xd[0], xd[1], xd[2], xd[3]);
    let half_d = d / 2;
    let (pairs_t, pairs_h) = (half_d / 3, half_d / 3);
    let dt_code = float_dtype_code(x.dtype())?;
    let out = DenseTensor::allocate(ctx, &[b as i64, h as i64, s as i64, d as i64], x.dtype())?;
    let kern = compile_vision(ctx, "synop_mrope_3d")?;
    launch_1d(
        ctx,
        &kern,
        (b * h * s * half_d) as u64,
        256,
        &[x.buffer(), pos_t.buffer(), pos_h.buffer(), pos_w.buffer(), out.buffer()],
        &[b as u64, h as u64, s as u64, d as u64, pairs_t as u64, pairs_h as u64, theta_base.to_bits() as u64, dt_code],
    )?;
    Ok(out)
}

pub fn cuda_natten_2d(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    kernel_size: usize,
    scale: f32,
) -> ComputeResult<DenseTensor> {
    if q.rank() != 5 {
        return Err(ComputeError::InvalidArgument("natten_2d expects 5D [B, H, Ht, Wt, D]"));
    }
    let qd = q.dims();
    let (b, h, ht, wt, d) = (qd[0], qd[1], qd[2], qd[3], qd[4]);
    if d > 128 {
        return Err(ComputeError::InvalidArgument("natten_2d CUDA kernel supports D <= 128"));
    }
    let dt_code = float_dtype_code(q.dtype())?;
    let out = DenseTensor::allocate(ctx, &[b as i64, h as i64, ht as i64, wt as i64, d as i64], q.dtype())?;
    let kern = compile_vision(ctx, "synop_natten_2d_fwd")?;
    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [(b * h) as u32, (ht * wt).div_ceil(4) as u32, 1];
    grid.block = [32, 4, 1];
    launch_grid(
        ctx,
        &kern,
        grid,
        &[q.buffer(), k.buffer(), v.buffer(), out.buffer()],
        &[(b * h) as u64, ht as u64, wt as u64, d as u64, kernel_size as u64, scale.to_bits() as u64, dt_code],
    )?;
    Ok(out)
}

pub fn cuda_roi_align_2d(
    ctx: &ComputeContext,
    input: &DenseTensor,
    rois: &DenseTensor,
    oh: usize,
    ow: usize,
    spatial_scale: f32,
    sampling_ratio: usize,
) -> ComputeResult<DenseTensor> {
    let id = input.dims();
    let rd = rois.dims();
    let (c, h, w, m) = (id[1], id[2], id[3], rd[0]);
    let out = DenseTensor::allocate(ctx, &[m as i64, c as i64, oh as i64, ow as i64], ScalarDType::F32)?;
    let kern = compile_vision(ctx, "synop_roi_align_2d")?;
    launch_1d(
        ctx,
        &kern,
        (m * c * oh * ow) as u64,
        256,
        &[input.buffer(), rois.buffer(), out.buffer()],
        &[m as u64, c as u64, h as u64, w as u64, oh as u64, ow as u64, spatial_scale.to_bits() as u64, sampling_ratio as u64],
    )?;
    Ok(out)
}

/// Optimized KoLeo: 1-pass L2-norm + cuBLASLt Gram matrix (`Xn @ Xn^T`) + row max-cos reduction.
pub fn cuda_dino_koleo_loss(ctx: &ComputeContext, x: &DenseTensor, eps: f32) -> ComputeResult<f32> {
    let xd = x.dims();
    let (n, d) = (xd[0], xd[1]);
    let xn = DenseTensor::allocate(ctx, &[n as i64, d as i64], ScalarDType::F32)?;
    let k_norm = compile_vision(ctx, "synop_l2_normalize_rows_f32")?;
    launch_grid(ctx, &k_norm, LaunchGrid::new_1d(n as u32, 256), &[x.buffer(), xn.buffer()], &[n as u64, d as u64])?;

    let gram = crate::ops::matmul_ex(ctx, &xn, &xn, false, true)?;
    let row_loss = DenseTensor::allocate(ctx, &[n as i64], ScalarDType::F32)?;
    let k_koleo = compile_vision(ctx, "synop_dino_koleo_from_gram")?;
    launch_grid(
        ctx,
        &k_koleo,
        LaunchGrid::new_1d(n as u32, 256),
        &[gram.buffer(), row_loss.buffer()],
        &[n as u64, eps.to_bits() as u64],
    )?;
    let vals = row_loss.to_f32_vec(ctx)?;
    Ok(vals.iter().sum::<f32>() / (n.max(1) as f32))
}

/// Optimized Sinkhorn-Knopp: 100% GPU-resident with zero host synchronization.
pub fn cuda_dino_sinkhorn_knopp(
    ctx: &ComputeContext,
    logits: &DenseTensor,
    temp: f32,
    iters: usize,
) -> ComputeResult<DenseTensor> {
    let ld = logits.dims();
    let (n, k) = (ld[0], ld[1]);
    let tot = (n * k) as u64;
    let q = DenseTensor::allocate(ctx, &[n as i64, k as i64], ScalarDType::F32)?;
    let max_buf = DenseTensor::allocate(ctx, &[1], ScalarDType::F32)?;
    let inv_t = 1.0f32 / temp.max(1e-6);

    let k_max = compile_vision(ctx, "synop_global_max_f32")?;
    launch_grid(ctx, &k_max, LaunchGrid::new_1d(1, 256), &[logits.buffer(), max_buf.buffer()], &[tot])?;

    let k_init = compile_vision(ctx, "synop_dino_sk_init")?;
    launch_1d(
        ctx,
        &k_init,
        tot,
        256,
        &[logits.buffer(), max_buf.buffer(), q.buffer()],
        &[n as u64, k as u64, inv_t.to_bits() as u64],
    )?;

    let k_col = compile_vision(ctx, "synop_dino_sk_norm_cols")?;
    let k_row = compile_vision(ctx, "synop_dino_sk_norm_rows")?;
    for _ in 0..iters {
        launch_grid(ctx, &k_col, LaunchGrid::new_1d(k as u32, 256), &[q.buffer()], &[n as u64, k as u64])?;
        launch_grid(ctx, &k_row, LaunchGrid::new_1d(n as u32, 256), &[q.buffer()], &[n as u64, k as u64])?;
    }
    Ok(q)
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_adaln_zero_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    x: &DenseTensor,
    shift: &DenseTensor,
    scale: &DenseTensor,
    gate: Option<&DenseTensor>,
    eps: f32,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, Option<DenseTensor>)> {
    let xd = x.dims();
    let d = xd[x.rank() - 1];
    let n = x.numel() / d;
    let dt_code = float_dtype_code(x.dtype())?;
    let bcast_cond = u64::from(shift.numel() == d);
    let has_gate = u64::from(gate.is_some());
    let out_dims: Vec<i64> = (0..x.rank()).map(|i| xd[i] as i64).collect();
    let cond_dims: Vec<i64> = (0..shift.rank()).map(|i| shift.dims()[i] as i64).collect();

    let dx = DenseTensor::allocate(ctx, &out_dims, x.dtype())?;
    let is_bcast = bcast_cond != 0;
    let dshift = if is_bcast {
        DenseTensor::zeros(ctx, &cond_dims, ScalarDType::F32)?
    } else {
        DenseTensor::allocate(ctx, &cond_dims, shift.dtype())?
    };
    let dscale = if is_bcast {
        DenseTensor::zeros(ctx, &cond_dims, ScalarDType::F32)?
    } else {
        DenseTensor::allocate(ctx, &cond_dims, scale.dtype())?
    };
    let dgate = match gate {
        Some(g) => Some(if is_bcast {
            DenseTensor::zeros(ctx, &cond_dims, ScalarDType::F32)?
        } else {
            DenseTensor::allocate(ctx, &cond_dims, g.dtype())?
        }),
        None => None,
    };
    let kern = compile_vision(ctx, "synop_adaln_zero_bwd")?;
    let bufs: [&dyn DeviceBuffer; 9] = [
        grad_out.buffer(),
        x.buffer(),
        shift.buffer(),
        scale.buffer(),
        gate.map_or(x.buffer(), |t| t.buffer()),
        dx.buffer(),
        dshift.buffer(),
        dscale.buffer(),
        dgate.as_ref().map_or(dshift.buffer(), |t| t.buffer()),
    ];
    launch_grid(
        ctx,
        &kern,
        LaunchGrid::new_1d(n as u32, 256),
        &bufs,
        &[n as u64, d as u64, eps.to_bits() as u64, has_gate, bcast_cond, dt_code],
    )?;
    if !is_bcast {
        return Ok((dx, dshift, dscale, dgate));
    }
    let dsh = if shift.dtype() == ScalarDType::F32 { dshift } else { dshift.cast(ctx, shift.dtype())? };
    let dsc = if scale.dtype() == ScalarDType::F32 { dscale } else { dscale.cast(ctx, scale.dtype())? };
    let dg = match (dgate, gate) {
        (Some(t), Some(g)) => Some(if g.dtype() == ScalarDType::F32 { t } else { t.cast(ctx, g.dtype())? }),
        _ => None,
    };
    Ok((dx, dsh, dsc, dg))
}

pub fn cuda_mrope_3d_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    pos_t: &DenseTensor,
    pos_h: &DenseTensor,
    pos_w: &DenseTensor,
    theta_base: f32,
) -> ComputeResult<DenseTensor> {
    let xd = grad_out.dims();
    let (b, h, s, d) = (xd[0], xd[1], xd[2], xd[3]);
    let half_d = d / 2;
    let (pairs_t, pairs_h) = (half_d / 3, half_d / 3);
    let dt_code = float_dtype_code(grad_out.dtype())?;
    let dx = DenseTensor::allocate(ctx, &[b as i64, h as i64, s as i64, d as i64], grad_out.dtype())?;
    let kern = compile_vision(ctx, "synop_mrope_3d_bwd")?;
    launch_1d(
        ctx,
        &kern,
        (b * h * s * half_d) as u64,
        256,
        &[grad_out.buffer(), pos_t.buffer(), pos_h.buffer(), pos_w.buffer(), dx.buffer()],
        &[b as u64, h as u64, s as u64, d as u64, pairs_t as u64, pairs_h as u64, theta_base.to_bits() as u64, dt_code],
    )?;
    Ok(dx)
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_roi_align_2d_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    rois: &DenseTensor,
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    spatial_scale: f32,
    sampling_ratio: usize,
) -> ComputeResult<DenseTensor> {
    let gd = grad_out.dims();
    let (m, oh, ow) = (gd[0], gd[2], gd[3]);
    let dx = DenseTensor::zeros(ctx, &[n as i64, c as i64, h as i64, w as i64], ScalarDType::F32)?;
    let kern = compile_vision(ctx, "synop_roi_align_2d_bwd")?;
    launch_1d(
        ctx,
        &kern,
        (m * c * oh * ow) as u64,
        256,
        &[grad_out.buffer(), rois.buffer(), dx.buffer()],
        &[m as u64, c as u64, h as u64, w as u64, oh as u64, ow as u64, spatial_scale.to_bits() as u64, sampling_ratio as u64],
    )?;
    Ok(dx)
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_natten_2d_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    out: &DenseTensor,
    kernel_size: usize,
    scale: f32,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    let qd = q.dims();
    let (b, h, ht, wt, d) = (qd[0], qd[1], qd[2], qd[3], qd[4]);
    let bh = b * h;
    let hw = ht * wt;
    let dt_code = float_dtype_code(q.dtype())?;
    let shape = [b as i64, h as i64, ht as i64, wt as i64, d as i64];
    let dq = DenseTensor::allocate(ctx, &shape, q.dtype())?;
    let dk = DenseTensor::allocate(ctx, &shape, q.dtype())?;
    let dv = DenseTensor::allocate(ctx, &shape, q.dtype())?;
    let lse = DenseTensor::allocate(ctx, &[bh as i64, hw as i64], ScalarDType::F32)?;
    let d_dot = DenseTensor::allocate(ctx, &[bh as i64, hw as i64], ScalarDType::F32)?;

    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [bh as u32, hw.div_ceil(4) as u32, 1];
    grid.block = [32, 4, 1];
    let sc = [bh as u64, ht as u64, wt as u64, d as u64, kernel_size as u64, scale.to_bits() as u64, dt_code];

    let k_dq = compile_vision(ctx, "synop_natten_2d_bwd_dq")?;
    launch_grid(ctx, &k_dq, grid, &[q.buffer(), k.buffer(), v.buffer(), out.buffer(), grad_out.buffer(), dq.buffer(), lse.buffer(), d_dot.buffer()], &sc)?;

    let k_dkv = compile_vision(ctx, "synop_natten_2d_bwd_dkv")?;
    launch_grid(ctx, &k_dkv, grid, &[q.buffer(), k.buffer(), v.buffer(), grad_out.buffer(), lse.buffer(), d_dot.buffer(), dk.buffer(), dv.buffer()], &sc)?;
    Ok((dq, dk, dv))
}
