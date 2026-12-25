//! Unified CPU/CUDA L1 Dispatch for Specialized Deep Learning Domains:
//! `conv3d`, `conv_transpose2d`, `deform_conv2d`, `spectral_conv1d`, `ssm_scan`,
//! `ctc_loss_fwd_bwd`, and `triplet_margin_loss_fwd_bwd`.

use crate::backend::{resolve_dispatch_mode, DomainDispatchMode};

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
    if x.rank() != 5 || w.rank() != 5 || x.dims()[1] != w.dims()[1] {
        return Err(ComputeError::InvalidArgument(
            "conv3d expects input [N,Ci,D,H,W] and weight [Co,Ci,Kd,Kh,Kw]",
        ));
    }
    let io_dtype = x.dtype();
    if io_dtype != synop_dtype::ScalarDType::F32 {
        let x32 = x.contiguous(ctx)?.cast(ctx, synop_dtype::ScalarDType::F32)?;
        let w32 = w.contiguous(ctx)?.cast(ctx, synop_dtype::ScalarDType::F32)?;
        let b32 = match bias {
            Some(b) => Some(b.contiguous(ctx)?.cast(ctx, synop_dtype::ScalarDType::F32)?),
            None => None,
        };
        return conv3d(ctx, &x32, &w32, b32.as_ref(), stride, padding)?.cast(ctx, io_dtype);
    }
    let xc = x.contiguous(ctx)?;
    let wc = w.contiguous(ctx)?;
    let bc = match bias {
        Some(b) => Some(b.contiguous(ctx)?),
        None => None,
    };
    let xd = xc.dims();
    let wd = wc.dims();
    let d_out = (xd[2] + 2 * padding[0] - wd[2]) / stride[0] + 1;
    let h_out = (xd[3] + 2 * padding[1] - wd[3]) / stride[1] + 1;
    let w_out = (xd[4] + 2 * padding[2] - wd[4]) / stride[2] + 1;
    let mut out = DenseTensor::allocate(
        ctx,
        &[xd[0] as i64, wd[0] as i64, d_out as i64, h_out as i64, w_out as i64],
        synop_dtype::ScalarDType::F32,
    )?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            scpu::cpu_conv3d_fwd_f32(ctx.require_cpu_device()?, &xc, &wc, bc.as_ref(), stride, padding, &mut out)?
        }
        DomainDispatchMode::NativeCuda => scuda::cuda_conv3d_fwd_f32(ctx, &xc, &wc, bc.as_ref(), stride, padding, &mut out)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for conv3d")),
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
    ensure_contiguous!(ctx, dy, x, w);
    let mut dx = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    let mut dw = DenseTensor::allocate(ctx, &dims_vec(w), w.dtype())?;
    let mut db = if has_bias {
        Some(DenseTensor::allocate(ctx, &[w.dims()[0] as i64], w.dtype())?)
    } else {
        None
    };
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => scpu::cpu_conv3d_bwd_f32(
            ctx.require_cpu_device()?,
            dy,
            x,
            w,
            stride,
            padding,
            &mut dx,
            &mut dw,
            db.as_mut(),
        )?,
        DomainDispatchMode::NativeCuda => scuda::cuda_conv3d_bwd_f32(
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
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for conv3d_bwd")),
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
    ensure_contiguous!(ctx, x, w);
    ensure_contiguous_opt!(ctx, bias);
    conv_transpose2d_ex(ctx, x, w, bias, stride, padding, [0, 0])
}

#[allow(clippy::too_many_arguments)]
pub fn conv_transpose2d_ex(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w: &DenseTensor,
    bias: Option<&DenseTensor>,
    stride: [usize; 2],
    padding: [usize; 2],
    output_padding: [usize; 2],
) -> ComputeResult<DenseTensor> {
    if x.rank() != 4 || w.rank() != 4 || x.dims()[1] != w.dims()[0] {
        return Err(ComputeError::InvalidArgument(
            "conv_transpose2d expects input [N,Ci,Hi,Wi] and weight [Ci,Co,Kh,Kw]",
        ));
    }
    if stride[0] == 0 || stride[1] == 0 {
        return Err(ComputeError::InvalidArgument("conv_transpose2d: stride must be >= 1"));
    }
    let io_dtype = x.dtype();
    if io_dtype != synop_dtype::ScalarDType::F32 {
        let x32 = x.contiguous(ctx)?.cast(ctx, synop_dtype::ScalarDType::F32)?;
        let w32 = w.contiguous(ctx)?.cast(ctx, synop_dtype::ScalarDType::F32)?;
        let b32 = match bias {
            Some(b) => Some(b.contiguous(ctx)?.cast(ctx, synop_dtype::ScalarDType::F32)?),
            None => None,
        };
        return conv_transpose2d_ex(ctx, &x32, &w32, b32.as_ref(), stride, padding, output_padding)?
            .cast(ctx, io_dtype);
    }
    let xc = x.contiguous(ctx)?;
    let wc = w.contiguous(ctx)?;
    let bc = match bias {
        Some(b) => Some(b.contiguous(ctx)?),
        None => None,
    };
    let xd = xc.dims();
    let wd = wc.dims();
    let h_out = (xd[2] - 1) * stride[0] + wd[2] + output_padding[0] - 2 * padding[0];
    let w_out = (xd[3] - 1) * stride[1] + wd[3] + output_padding[1] - 2 * padding[1];
    let mut out = DenseTensor::allocate(
        ctx,
        &[xd[0] as i64, wd[1] as i64, h_out as i64, w_out as i64],
        synop_dtype::ScalarDType::F32,
    )?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => scpu::cpu_conv_transpose2d_fwd_f32(
            ctx.require_cpu_device()?,
            &xc,
            &wc,
            bc.as_ref(),
            stride,
            padding,
            &mut out,
        )?,
        DomainDispatchMode::NativeCuda => {
            scuda::cuda_conv_transpose2d_fwd_f32(ctx, &xc, &wc, bc.as_ref(), stride, padding, &mut out)?
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for conv_transpose2d")),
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
    ensure_contiguous!(ctx, dy, x, w);
    let mut dx = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    let mut dw = DenseTensor::allocate(ctx, &dims_vec(w), w.dtype())?;
    let mut db = if has_bias {
        Some(DenseTensor::allocate(ctx, &[w.dims()[1] as i64], w.dtype())?)
    } else {
        None
    };
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => scpu::cpu_conv_transpose2d_bwd_f32(
            ctx.require_cpu_device()?,
            dy,
            x,
            w,
            stride,
            padding,
            &mut dx,
            &mut dw,
            db.as_mut(),
        )?,
        DomainDispatchMode::NativeCuda => scuda::cuda_conv_transpose2d_bwd_f32(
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
    ensure_contiguous!(ctx, x, w, offset, mask);
    let xd = x.dims();
    let wd = w.dims();
    let h_out = (xd[2] + 2 * padding[0] - wd[2]) / stride[0] + 1;
    let w_out = (xd[3] + 2 * padding[1] - wd[3]) / stride[1] + 1;
    let mut out = DenseTensor::allocate(
        ctx,
        &[xd[0] as i64, wd[0] as i64, h_out as i64, w_out as i64],
        x.dtype(),
    )?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => scpu::cpu_deform_conv2d_fwd_f32(
            ctx.require_cpu_device()?,
            x,
            w,
            offset,
            mask,
            stride,
            padding,
            &mut out,
        )?,
        DomainDispatchMode::NativeCuda => {
            scuda::cuda_deform_conv2d_fwd_f32(ctx, x, w, offset, mask, stride, padding, &mut out)?
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for deform_conv2d")),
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
    ensure_contiguous!(ctx, dy, x, w, offset, mask);
    let mut dx = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    let mut dw = DenseTensor::allocate(ctx, &dims_vec(w), w.dtype())?;
    let mut doff = DenseTensor::allocate(ctx, &dims_vec(offset), offset.dtype())?;
    let mut dmask = DenseTensor::allocate(ctx, &dims_vec(mask), mask.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => scpu::cpu_deform_conv2d_bwd_f32(
            ctx.require_cpu_device()?,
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
        DomainDispatchMode::NativeCuda => scuda::cuda_deform_conv2d_bwd_f32(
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
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for deform_conv2d_bwd")),
    }
    Ok((dx, dw, doff, dmask))
}

pub fn spectral_conv1d(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w_real: &DenseTensor,
    w_imag: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x, w_real, w_imag);
    let xd = x.dims();
    let wd = w_real.dims();
    let mut out = DenseTensor::allocate(
        ctx,
        &[xd[0] as i64, wd[0] as i64, xd[2] as i64],
        x.dtype(),
    )?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => scpu::cpu_spectral_conv1d_fwd_f32(
            ctx.require_cpu_device()?,
            x,
            w_real,
            w_imag,
            &mut out,
        )?,
        DomainDispatchMode::NativeCuda => scuda::cuda_spectral_conv1d_fwd_f32(ctx, x, w_real, w_imag, &mut out)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for spectral_conv1d")),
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
    ensure_contiguous!(ctx, dy, x, w_real, w_imag);
    let mut dx = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    let mut dwr = DenseTensor::allocate(ctx, &dims_vec(w_real), w_real.dtype())?;
    let mut dwi = DenseTensor::allocate(ctx, &dims_vec(w_imag), w_imag.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => scpu::cpu_spectral_conv1d_bwd_f32(
            ctx.require_cpu_device()?,
            dy,
            x,
            w_real,
            w_imag,
            &mut dx,
            &mut dwr,
            &mut dwi,
        )?,
        DomainDispatchMode::NativeCuda => scuda::cuda_spectral_conv1d_bwd_f32(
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
    ensure_contiguous!(ctx, x, a, b_in, c_out);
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
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => scpu::cpu_ssm_scan_fwd_f32(
            ctx.require_cpu_device()?,
            x,
            a,
            b_in,
            c_out,
            &mut y,
            &mut h,
        )?,
        DomainDispatchMode::NativeCuda => scuda::cuda_ssm_scan_fwd_f32(ctx, x, a, b_in, c_out, &mut y, &mut h)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for ssm_scan")),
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
    ensure_contiguous!(ctx, dy, x, a, b_in, c_out, h_states);
    let mut dx = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    let mut da = DenseTensor::allocate(ctx, &dims_vec(a), a.dtype())?;
    let mut db = DenseTensor::allocate(ctx, &dims_vec(b_in), b_in.dtype())?;
    let mut dc = DenseTensor::allocate(ctx, &dims_vec(c_out), c_out.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => scpu::cpu_ssm_scan_bwd_f32(
            ctx.require_cpu_device()?,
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
        DomainDispatchMode::NativeCuda => scuda::cuda_ssm_scan_bwd_f32(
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
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for ssm_scan_bwd")),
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
    ensure_contiguous!(ctx, logits);
    let ld = logits.dims();
    if logits.rank() != 3 {
        return Err(ComputeError::InvalidArgument("ctc_loss expects 3D logits [T, B, V]"));
    }
    let host_logits = logits.to_f32_vec(ctx)?;
    let (loss, dlogits_host) =
        scpu::compute_ctc_loss_host(&host_logits, ld[0], ld[1], ld[2], targets, blank)?;
    ctx.assert_finite_f32_if_strict(loss, "ctc_loss_fwd_bwd")?;
    let dlogits = DenseTensor::from_f32_slice(ctx, &dims_vec(logits), &dlogits_host)?;
    dlogits.assert_finite_if_strict(ctx, "ctc_loss_fwd_bwd")?;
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
    ensure_contiguous!(ctx, anchor, positive, negative);
    let d = dims_vec(anchor);
    let mut da = DenseTensor::allocate(ctx, &d, anchor.dtype())?;
    let mut dp = DenseTensor::allocate(ctx, &d, anchor.dtype())?;
    let mut dn = DenseTensor::allocate(ctx, &d, anchor.dtype())?;
    let loss = match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => scpu::cpu_triplet_margin_fwd_bwd_f32(
            anchor, positive, negative, margin, eps, &mut da, &mut dp, &mut dn,
        )?,
        DomainDispatchMode::NativeCuda => scuda::cuda_triplet_margin_fwd_bwd_f32(
            ctx, anchor, positive, negative, margin, eps, &mut da, &mut dp, &mut dn,
        )?,
        _ => {
            return Err(ComputeError::InvalidArgument(
                "unsupported device for triplet_margin_loss",
            ))
        }
    };
    ctx.assert_finite_f32_if_strict(loss, "triplet_margin_loss_fwd_bwd")?;
    da.assert_finite_if_strict(ctx, "triplet_margin_loss_fwd_bwd")?;
    dp.assert_finite_if_strict(ctx, "triplet_margin_loss_fwd_bwd")?;
    dn.assert_finite_if_strict(ctx, "triplet_margin_loss_fwd_bwd")?;
    Ok((loss, da, dp, dn))
}

// ============================================================================
// 8. 3D Spherical Harmonics (l=0,1,2) & E(3)/SE(3) Clebsch-Gordan Equivariant TP
// ============================================================================

/// Computes real orthonormal 3D spherical harmonics Y_{lm}(r_hat) for l in {0, 1, 2}.
/// Strictly FP32 coordinates (`coords: [N, 3]`) -> `y_sh: [N, 9]`.
pub fn spherical_harmonics_l012(
    ctx: &ComputeContext,
    coords: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, coords);
    if coords.rank() != 2 || coords.dims()[1] != 3 {
        return Err(ComputeError::InvalidArgument("spherical_harmonics_l012 expects [N, 3] coords"));
    }
    let mut out = DenseTensor::allocate(ctx, &[coords.dims()[0] as i64, 9], coords.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => scpu::cpu_spherical_harmonics_l012_f32(coords, &mut out)?,
        DomainDispatchMode::NativeCuda => scuda::cuda_spherical_harmonics_l012_f32(ctx, coords, &mut out)?,
        _ => {
            return Err(ComputeError::InvalidArgument(
                "unsupported device for spherical_harmonics_l012",
            ))
        }
    }
    Ok(out)
}

/// Exact SO(3)-equivariant Clebsch-Gordan Tensor Product over irreps `0⊕1⊕2` (`9` components).
/// - `x: [N, C_in, 9]`, `y_sh: [N, 9]`, `w: [C_out, C_in, 9]` -> `out: [N, C_out, 9]`.
pub fn e3_cg_tp(
    ctx: &ComputeContext,
    x: &DenseTensor,
    y_sh: &DenseTensor,
    w: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x, y_sh, w);
    let xd = x.dims();
    let wd = w.dims();
    if x.rank() != 3 || xd[2] != 9 || y_sh.rank() != 2 || y_sh.dims()[1] != 9 || w.rank() != 3 || wd[2] != 9 {
        return Err(ComputeError::InvalidArgument("e3_cg_tp shape mismatch (expected 9-irrep 0⊕1⊕2)"));
    }
    let mut out = DenseTensor::allocate(ctx, &[xd[0] as i64, wd[0] as i64, 9], x.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            scpu::cpu_e3_cg_tp_fwd_f32(ctx.require_cpu_device()?, x, y_sh, w, &mut out)?
        }
        DomainDispatchMode::NativeCuda => scuda::cuda_e3_cg_tp_fwd_f32(ctx, x, y_sh, w, &mut out)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for e3_cg_tp")),
    }
    Ok(out)
}

/// Analytical backward pass for `e3_cg_tp`: returns `(dx, dy_sh, dw)`.
pub fn e3_cg_tp_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    y_sh: &DenseTensor,
    w: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, dy, x, y_sh, w);
    let mut dx = DenseTensor::allocate(ctx, &dims_vec(x), x.dtype())?;
    let mut dy_sh = DenseTensor::allocate(ctx, &dims_vec(y_sh), y_sh.dtype())?;
    let mut dw = DenseTensor::allocate(ctx, &dims_vec(w), w.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => scpu::cpu_e3_cg_tp_bwd_f32(
            ctx.require_cpu_device()?,
            dy,
            x,
            y_sh,
            w,
            &mut dx,
            &mut dy_sh,
            &mut dw,
        )?,
        DomainDispatchMode::NativeCuda => {
            scuda::cuda_e3_cg_tp_bwd_f32(ctx, dy, x, y_sh, w, &mut dx, &mut dy_sh, &mut dw)?
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for e3_cg_tp_bwd")),
    }
    Ok((dx, dy_sh, dw))
}

// ============================================================================
// 9. 3D Sparse Voxel Rulebook Submanifold Convolution (Zero-Atomic CSR/CSC/Tap)
// ============================================================================

/// Precomputed 3D sparse voxel rulebook (CSR by output, CSC by input, and Tap-grouped)
/// stored directly in device memory (`U32`) for atomic-free forward & backward execution.
#[derive(Clone)]
pub struct VoxelRulebook {
    pub n_active: usize,
    pub kernel_size: [usize; 3],
    pub total_rules: usize,
    // CSR grouped by out_idx (Forward)
    pub out_ptr: DenseTensor,
    pub out_in: DenseTensor,
    pub out_tap: DenseTensor,
    // CSC grouped by in_idx (Backward dFeats)
    pub in_ptr: DenseTensor,
    pub in_out: DenseTensor,
    pub in_tap: DenseTensor,
    // Grouped by kernel tap (Backward dWeight)
    pub tap_ptr: DenseTensor,
    pub tap_in: DenseTensor,
    pub tap_out: DenseTensor,
}

impl VoxelRulebook {
    /// Builds a submanifold 3D rulebook from active voxel coordinates `coords: &[[i32; 4]]`
    /// where each entry is `(batch, z, y, x)`.
    /// Kernel tap indexing `(kz, ky, kx)` uses centered offsets `(kz - kD/2, ky - kH/2, kx - kW/2)`,
    /// matching dense `Conv3d` with `stride = [1, 1, 1]` and `padding = [kD/2, kH/2, kW/2]`.
    pub fn build(
        ctx: &ComputeContext,
        coords: &[[i32; 4]],
        kernel_size: [usize; 3],
    ) -> ComputeResult<Self> {
        let n_active = coords.len();
        let [kd, kh, kw] = kernel_size;
        let k_vol = kd * kh * kw;
        let pad_d = (kd / 2) as i32;
        let pad_h = (kh / 2) as i32;
        let pad_w = (kw / 2) as i32;

        let mut coord_map = std::collections::HashMap::<[i32; 4], u32>::with_capacity(n_active * 2);
        for (idx, &c) in coords.iter().enumerate() {
            coord_map.insert(c, idx as u32);
        }

        let mut out_buckets: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_active];
        let mut in_buckets: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_active];
        let mut tap_buckets: Vec<Vec<(u32, u32)>> = vec![Vec::new(); k_vol];
        let mut total_rules = 0usize;

        for (out_idx, &[b, oz, oy, ox]) in coords.iter().enumerate() {
            let oi = out_idx as u32;
            for kz in 0..kd {
                for ky in 0..kh {
                    for kx in 0..kw {
                        let key = [
                            b,
                            oz + (kz as i32) - pad_d,
                            oy + (ky as i32) - pad_h,
                            ox + (kx as i32) - pad_w,
                        ];
                        if let Some(&ii) = coord_map.get(&key) {
                            let tap = ((kz * kh + ky) * kw + kx) as u32;
                            out_buckets[out_idx].push((ii, tap));
                            in_buckets[ii as usize].push((oi, tap));
                            tap_buckets[tap as usize].push((ii, oi));
                            total_rules += 1;
                        }
                    }
                }
            }
        }

        let pack_buckets = |buckets: &[Vec<(u32, u32)>]| -> (Vec<u32>, Vec<u32>, Vec<u32>) {
            let mut ptr = Vec::with_capacity(buckets.len() + 1);
            let mut a = Vec::with_capacity(total_rules.max(1));
            let mut b = Vec::with_capacity(total_rules.max(1));
            ptr.push(0u32);
            for bucket in buckets {
                for &(x, y) in bucket {
                    a.push(x);
                    b.push(y);
                }
                ptr.push(a.len() as u32);
            }
            if a.is_empty() {
                a.push(0);
                b.push(0);
            }
            (ptr, a, b)
        };

        let (op, oi_v, ot_v) = pack_buckets(&out_buckets);
        let (ip, io_v, it_v) = pack_buckets(&in_buckets);
        let (tp, ti_v, to_v) = pack_buckets(&tap_buckets);

        Ok(Self {
            n_active,
            kernel_size,
            total_rules,
            out_ptr: DenseTensor::from_u32_slice(ctx, &[op.len() as i64], &op)?,
            out_in: DenseTensor::from_u32_slice(ctx, &[oi_v.len() as i64], &oi_v)?,
            out_tap: DenseTensor::from_u32_slice(ctx, &[ot_v.len() as i64], &ot_v)?,
            in_ptr: DenseTensor::from_u32_slice(ctx, &[ip.len() as i64], &ip)?,
            in_out: DenseTensor::from_u32_slice(ctx, &[io_v.len() as i64], &io_v)?,
            in_tap: DenseTensor::from_u32_slice(ctx, &[it_v.len() as i64], &it_v)?,
            tap_ptr: DenseTensor::from_u32_slice(ctx, &[tp.len() as i64], &tp)?,
            tap_in: DenseTensor::from_u32_slice(ctx, &[ti_v.len() as i64], &ti_v)?,
            tap_out: DenseTensor::from_u32_slice(ctx, &[to_v.len() as i64], &to_v)?,
        })
    }
}

/// 3D Submanifold Sparse Voxel Convolution forward (`feats: [N_active, C_in]`, `weight: [K_vol, C_in, C_out]`).
pub fn sparse_conv3d_rulebook(
    ctx: &ComputeContext,
    feats: &DenseTensor,
    weight: &DenseTensor,
    bias: Option<&DenseTensor>,
    rulebook: &VoxelRulebook,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, feats, weight);
    ensure_contiguous_opt!(ctx, bias);
    let fd = feats.dims();
    let wd = weight.dims();
    if feats.rank() != 2 || weight.rank() != 3 || fd[0] != rulebook.n_active || fd[1] != wd[1] {
        return Err(ComputeError::InvalidArgument("sparse_conv3d_rulebook shape mismatch"));
    }
    let mut out = DenseTensor::allocate(ctx, &[fd[0] as i64, wd[2] as i64], feats.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => scpu::cpu_sparse_conv3d_fwd_f32(
            ctx.require_cpu_device()?,
            feats,
            weight,
            bias,
            &rulebook.out_ptr,
            &rulebook.out_in,
            &rulebook.out_tap,
            &mut out,
        )?,
        DomainDispatchMode::NativeCuda => scuda::cuda_sparse_conv3d_fwd_f32(
            ctx,
            feats,
            weight,
            bias,
            &rulebook.out_ptr,
            &rulebook.out_in,
            &rulebook.out_tap,
            &mut out,
        )?,
        _ => {
            return Err(ComputeError::InvalidArgument(
                "unsupported device for sparse_conv3d_rulebook",
            ))
        }
    }
    Ok(out)
}

/// 3D Submanifold Sparse Voxel Convolution backward: returns `(dFeats, dWeight, Option<dBias>)`.
pub fn sparse_conv3d_rulebook_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    feats: &DenseTensor,
    weight: &DenseTensor,
    has_bias: bool,
    rulebook: &VoxelRulebook,
) -> ComputeResult<(DenseTensor, DenseTensor, Option<DenseTensor>)> {
    ensure_contiguous!(ctx, dy, feats, weight);
    let mut dfeats = DenseTensor::allocate(ctx, &dims_vec(feats), feats.dtype())?;
    let mut dweight = DenseTensor::allocate(ctx, &dims_vec(weight), weight.dtype())?;
    let mut dbias = if has_bias {
        Some(DenseTensor::allocate(ctx, &[weight.dims()[2] as i64], weight.dtype())?)
    } else {
        None
    };
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => scpu::cpu_sparse_conv3d_bwd_f32(
            ctx.require_cpu_device()?,
            dy,
            feats,
            weight,
            &rulebook.in_ptr,
            &rulebook.in_out,
            &rulebook.in_tap,
            &rulebook.tap_ptr,
            &rulebook.tap_in,
            &rulebook.tap_out,
            &mut dfeats,
            &mut dweight,
            dbias.as_mut(),
        )?,
        DomainDispatchMode::NativeCuda => scuda::cuda_sparse_conv3d_bwd_f32(
            ctx,
            dy,
            feats,
            weight,
            &rulebook.in_ptr,
            &rulebook.in_out,
            &rulebook.in_tap,
            &rulebook.tap_ptr,
            &rulebook.tap_in,
            &rulebook.tap_out,
            &mut dfeats,
            &mut dweight,
            dbias.as_mut(),
        )?,
        _ => {
            return Err(ComputeError::InvalidArgument(
                "unsupported device for sparse_conv3d_rulebook_bwd",
            ))
        }
    }
    Ok((dfeats, dweight, dbias))
}

/// Recurrence update rule for [`linear_attention_recurrence`] (CPU + fused CUDA NVRTC).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LinearAttnRecurrenceMode {
    /// Additive linear attention / RetNet / GLA / Mamba-2 SSD:
    /// `S_t = Diag(alpha_t) * S_{t-1} + beta_t * k_t v_t^T`.
    Additive,
    /// Householder / Delta-rule erasure (DeltaNet / GDN / KDA / GDN-2):
    /// `S_dec = Diag(alpha_t) * S_{t-1}`, `u_t = S_dec^T k_erase_t`,
    /// `S_t = S_dec + beta_t * k_t (v_t - u_t)^T`.
    GatedDelta,
}

/// Unified Layer 1 Linear Attention / GLA / Mamba-2 SSD / DeltaNet / GDN / GDN-2 / KDA recurrence
/// executing natively on CPU or fused CUDA NVRTC (`synop_s_linear_attn_fwd`).
///
/// Tensor shapes:
/// - `q`, `k`:       `[B, H, T, D_k]` (`D_k <= 256`)
/// - `k_erase`:      optional `[B, H, T, D_k]` (defaults to `k` when `None`; decoupled for GDN-2 / RWKV-7)
/// - `v`:            `[B, H, T, D_v]`
/// - `alpha`:        `[B, H, T, 1]` (scalar head decay: GDN/RetNet/SSD) or `[B, H, T, D_k]` (channel decay: KDA/GLA/GDN-2)
/// - `beta`:         `[B, H, T]` (delta step size / write weight)
/// - `init_state`:   optional `[B, H, D_k, D_v]` recurrent state from prior chunk/step
///
/// Returns `(y: [B, H, T, D_v], final_state: [B, H, D_k, D_v])`.
#[allow(clippy::too_many_arguments)]
pub fn linear_attention_recurrence(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    k_erase: Option<&DenseTensor>,
    v: &DenseTensor,
    alpha: &DenseTensor,
    beta: &DenseTensor,
    init_state: Option<&DenseTensor>,
    mode: LinearAttnRecurrenceMode,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, q, k, v, alpha, beta);
    ensure_contiguous_opt!(ctx, k_erase, init_state);
    if q.rank() != 4 || k.rank() != 4 || v.rank() != 4 || beta.rank() != 3 {
        return Err(ComputeError::InvalidArgument(
            "linear_attention_recurrence expects q/k/v [B,H,T,D] and beta [B,H,T]",
        ));
    }
    let qd = q.dims();
    let kd = k.dims();
    let vd = v.dims();
    let bd = beta.dims();
    let (b, h, t_len, d_k) = (qd[0], qd[1], qd[2], qd[3]);
    let d_v = vd[3];
    if d_k == 0 || d_k > 256 || d_v == 0 {
        return Err(ComputeError::InvalidArgument(
            "linear_attention_recurrence requires 1 <= d_k <= 256 and d_v >= 1",
        ));
    }
    if kd[0] != b || kd[1] != h || kd[2] != t_len || kd[3] != d_k
        || vd[0] != b || vd[1] != h || vd[2] != t_len
        || bd[0] != b || bd[1] != h || bd[2] != t_len
    {
        return Err(ComputeError::InvalidArgument(
            "linear_attention_recurrence shape mismatch across q/k/v/beta",
        ));
    }

    let ke_ref = k_erase.unwrap_or(k);
    if ke_ref.rank() != 4 || ke_ref.dims()[..4] != [b, h, t_len, d_k] {
        return Err(ComputeError::InvalidArgument(
            "linear_attention_recurrence k_erase must match [B, H, T, D_k]",
        ));
    }

    let ad = alpha.dims();
    let decay_is_vec = if alpha.rank() == 4 && ad[0] == b && ad[1] == h && ad[2] == t_len {
        if ad[3] == 1 {
            false
        } else if ad[3] == d_k {
            true
        } else {
            return Err(ComputeError::InvalidArgument(
                "linear_attention_recurrence alpha last dim must be 1 or d_k",
            ));
        }
    } else if alpha.rank() == 3 && ad[0] == b && ad[1] == h && ad[2] == t_len {
        false
    } else {
        return Err(ComputeError::InvalidArgument(
            "linear_attention_recurrence alpha must be [B,H,T], [B,H,T,1], or [B,H,T,D_k]",
        ));
    };

    if let Some(st) = init_state {
        if st.rank() != 4 || st.dims()[..4] != [b, h, d_k, d_v] {
            return Err(ComputeError::InvalidArgument(
                "linear_attention_recurrence init_state must be [B, H, D_k, D_v]",
            ));
        }
    }

    let mut y = DenseTensor::allocate(ctx, &[b as i64, h as i64, t_len as i64, d_v as i64], q.dtype())?;
    let mut final_state = DenseTensor::allocate(
        ctx,
        &[b as i64, h as i64, d_k as i64, d_v as i64],
        q.dtype(),
    )?;
    let use_delta = matches!(mode, LinearAttnRecurrenceMode::GatedDelta);

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => scpu::cpu_linear_attn_recurrence_fwd_f32(
            ctx.require_cpu_device()?,
            q,
            k,
            ke_ref,
            v,
            alpha,
            beta,
            init_state,
            &mut y,
            &mut final_state,
            decay_is_vec,
            use_delta,
        )?,
        DomainDispatchMode::NativeCuda => scuda::cuda_linear_attn_recurrence_fwd_f32(
            ctx,
            q,
            k,
            ke_ref,
            v,
            alpha,
            beta,
            init_state,
            &mut y,
            &mut final_state,
            decay_is_vec,
            use_delta,
        )?,
        DomainDispatchMode::HostBridged => {
            return Err(ComputeError::InvalidArgument(
                "unsupported device for linear_attention_recurrence",
            ))
        }
    }
    Ok((y, final_state))
}
