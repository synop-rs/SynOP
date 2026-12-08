//! Specialized Multi-Core CPU Kernels (Forward + Backward) completing Part 6 (`113`, `116`, `119`, `121`):
//! - `Conv3d` (`[N, C_in, D, H, W]`) & `ConvTranspose2d` (`[N, C_in, H, W] -> [N, C_out, H_out, W_out]`)
//! - `DeformConv2d` (`DCNv2` bilinear sampling + modulation masks with exact `dX/dW/dOffset/dMask`)
//! - `SpectralConv1d` (Fourier Neural Operator with exact Wirtinger complex backward `dX/dW_real/dW_imag`)
//! - `SsmScan` (`Mamba2`-style selective state-space scan with exact reverse-time BPTT adjoint)
//! - `CtcLoss` (pure-Rust FP64 log-space forward-backward DP) & `TripletMarginLoss`

use synop_hal::CpuDevice;

use crate::kernels::universal_cpu::cpu_bias_bwd_f32;
use crate::tensor::{ComputeError, ComputeResult, DenseTensor};

// ============================================================================
// 1. Conv3d (`[N, C_in, D, H, W] * [C_out, C_in, kD, kH, kW] + optional bias`)
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub fn cpu_conv3d_fwd_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    w: &DenseTensor,
    bias: Option<&DenseTensor>,
    stride: [usize; 3],
    padding: [usize; 3],
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w.dims();
    let od = out.dims();
    let (n, c_in, d_in, h_in, w_in) = (xd[0], xd[1], xd[2], xd[3], xd[4]);
    let (c_out, kd, kh, kw) = (wd[0], wd[2], wd[3], wd[4]);
    let (d_out, h_out, w_out) = (od[2], od[3], od[4]);

    let xs = x.as_host_f32()?;
    let ws = w.as_host_f32()?;
    let bs = match bias {
        Some(b) => Some(b.as_host_f32()?),
        None => None,
    };
    let yp = out.as_host_f32_mut()?.as_mut_ptr() as usize;

    cpu.pool().parallel_for(n * c_out, 2, move |i0, i1| {
        for idx in i0..i1 {
            let ni = idx / c_out;
            let oc = idx % c_out;
            let bv = bs.map(|b| b[oc]).unwrap_or(0.0);
            let y_base = (ni * c_out + oc) * d_out * h_out * w_out;
            for odi in 0..d_out {
                for ohi in 0..h_out {
                    for owi in 0..w_out {
                        let mut acc = bv as f64;
                        for ic in 0..c_in {
                            let x_ic = (ni * c_in + ic) * d_in * h_in * w_in;
                            let w_ic = (oc * c_in + ic) * kd * kh * kw;
                            for r0 in 0..kd {
                                let id = (odi * stride[0] + r0) as isize - padding[0] as isize;
                                if id < 0 || id >= d_in as isize {
                                    continue;
                                }
                                for r1 in 0..kh {
                                    let ih = (ohi * stride[1] + r1) as isize - padding[1] as isize;
                                    if ih < 0 || ih >= h_in as isize {
                                        continue;
                                    }
                                    for r2 in 0..kw {
                                        let iw = (owi * stride[2] + r2) as isize - padding[2] as isize;
                                        if iw < 0 || iw >= w_in as isize {
                                            continue;
                                        }
                                        let x_idx = x_ic
                                            + ((id as usize * h_in + ih as usize) * w_in + iw as usize);
                                        let w_idx = w_ic + (r0 * kh + r1) * kw + r2;
                                        acc += (xs[x_idx] as f64) * (ws[w_idx] as f64);
                                    }
                                }
                            }
                        }
                        unsafe {
                            *(yp as *mut f32).add(y_base + (odi * h_out + ohi) * w_out + owi) =
                                acc as f32;
                        }
                    }
                }
            }
        }
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_conv3d_bwd_f32(
    cpu: &CpuDevice,
    dy: &DenseTensor,
    x: &DenseTensor,
    w: &DenseTensor,
    stride: [usize; 3],
    padding: [usize; 3],
    dx: &mut DenseTensor,
    dw: &mut DenseTensor,
    dbias: Option<&mut DenseTensor>,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w.dims();
    let od = dy.dims();
    let (n, c_in, d_in, h_in, w_in) = (xd[0], xd[1], xd[2], xd[3], xd[4]);
    let (c_out, kd, kh, kw) = (wd[0], wd[2], wd[3], wd[4]);
    let (d_out, h_out, w_out) = (od[2], od[3], od[4]);

    let dys = dy.as_host_f32()?;
    let xs = x.as_host_f32()?;
    let ws = w.as_host_f32()?;
    let dxp = dx.as_host_f32_mut()?.as_mut_ptr() as usize;
    let dwp = dw.as_host_f32_mut()?.as_mut_ptr() as usize;

    // dX
    cpu.pool().parallel_for(n * c_in, 2, move |i0, i1| {
        for idx in i0..i1 {
            let ni = idx / c_in;
            let ic = idx % c_in;
            let dx_base = (ni * c_in + ic) * d_in * h_in * w_in;
            for id in 0..d_in {
                for ih in 0..h_in {
                    for iw in 0..w_in {
                        let mut acc = 0.0f64;
                        for oc in 0..c_out {
                            let dy_b = (ni * c_out + oc) * d_out * h_out * w_out;
                            let w_b = (oc * c_in + ic) * kd * kh * kw;
                            for r0 in 0..kd {
                                let nd = id as isize + padding[0] as isize - r0 as isize;
                                if nd < 0 || nd % stride[0] as isize != 0 {
                                    continue;
                                }
                                let odi = (nd / stride[0] as isize) as usize;
                                if odi >= d_out {
                                    continue;
                                }
                                for r1 in 0..kh {
                                    let nh = ih as isize + padding[1] as isize - r1 as isize;
                                    if nh < 0 || nh % stride[1] as isize != 0 {
                                        continue;
                                    }
                                    let ohi = (nh / stride[1] as isize) as usize;
                                    if ohi >= h_out {
                                        continue;
                                    }
                                    for r2 in 0..kw {
                                        let nw = iw as isize + padding[2] as isize - r2 as isize;
                                        if nw < 0 || nw % stride[2] as isize != 0 {
                                            continue;
                                        }
                                        let owi = (nw / stride[2] as isize) as usize;
                                        if owi >= w_out {
                                            continue;
                                        }
                                        acc += (dys[dy_b + (odi * h_out + ohi) * w_out + owi]
                                            as f64)
                                            * (ws[w_b + (r0 * kh + r1) * kw + r2] as f64);
                                    }
                                }
                            }
                        }
                        unsafe {
                            *(dxp as *mut f32).add(dx_base + (id * h_in + ih) * w_in + iw) =
                                acc as f32;
                        }
                    }
                }
            }
        }
    });

    // dW
    cpu.pool().parallel_for(c_out, 1, move |oc0, oc1| {
        for oc in oc0..oc1 {
            for ic in 0..c_in {
                let dw_b = (oc * c_in + ic) * kd * kh * kw;
                for r0 in 0..kd {
                    for r1 in 0..kh {
                        for r2 in 0..kw {
                            let mut acc = 0.0f64;
                            for ni in 0..n {
                                let dy_b = (ni * c_out + oc) * d_out * h_out * w_out;
                                let x_b = (ni * c_in + ic) * d_in * h_in * w_in;
                                for odi in 0..d_out {
                                    let id = (odi * stride[0] + r0) as isize - padding[0] as isize;
                                    if id < 0 || id >= d_in as isize {
                                        continue;
                                    }
                                    for ohi in 0..h_out {
                                        let ih =
                                            (ohi * stride[1] + r1) as isize - padding[1] as isize;
                                        if ih < 0 || ih >= h_in as isize {
                                            continue;
                                        }
                                        for owi in 0..w_out {
                                            let iw = (owi * stride[2] + r2) as isize
                                                - padding[2] as isize;
                                            if iw < 0 || iw >= w_in as isize {
                                                continue;
                                            }
                                            acc += (dys[dy_b + (odi * h_out + ohi) * w_out + owi]
                                                as f64)
                                                * (xs[x_b
                                                    + ((id as usize * h_in + ih as usize) * w_in
                                                        + iw as usize)]
                                                    as f64);
                                        }
                                    }
                                }
                            }
                            unsafe {
                                *(dwp as *mut f32).add(dw_b + (r0 * kh + r1) * kw + r2) =
                                    acc as f32;
                            }
                        }
                    }
                }
            }
        }
    });

    if let Some(db) = dbias {
        cpu_bias_bwd_f32(cpu, dy, c_out, d_out * h_out * w_out, db)?;
    }
    Ok(())
}

// ============================================================================
// 2. ConvTranspose2d (`[N, C_in, H, W] * [C_in, C_out, kH, kW] + optional bias`)
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub fn cpu_conv_transpose2d_fwd_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    w: &DenseTensor,
    bias: Option<&DenseTensor>,
    stride: [usize; 2],
    padding: [usize; 2],
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w.dims();
    let od = out.dims();
    let (n, c_in, h_in, w_in) = (xd[0], xd[1], xd[2], xd[3]);
    let (c_out, kh, kw) = (wd[1], wd[2], wd[3]);
    let (h_out, w_out) = (od[2], od[3]);

    let xs = x.as_host_f32()?;
    let ws = w.as_host_f32()?;
    let bs = match bias {
        Some(b) => Some(b.as_host_f32()?),
        None => None,
    };
    let yp = out.as_host_f32_mut()?.as_mut_ptr() as usize;

    cpu.pool().parallel_for(n * c_out, 2, move |i0, i1| {
        for idx in i0..i1 {
            let ni = idx / c_out;
            let oc = idx % c_out;
            let bv = bs.map(|b| b[oc]).unwrap_or(0.0);
            let y_b = (ni * c_out + oc) * h_out * w_out;
            for oh in 0..h_out {
                for ow in 0..w_out {
                    let mut acc = bv as f64;
                    for ic in 0..c_in {
                        let x_b = (ni * c_in + ic) * h_in * w_in;
                        let w_b = (ic * c_out + oc) * kh * kw;
                        for r in 0..kh {
                            let nh = oh as isize + padding[0] as isize - r as isize;
                            if nh < 0 || nh % stride[0] as isize != 0 {
                                continue;
                            }
                            let ih = (nh / stride[0] as isize) as usize;
                            if ih >= h_in {
                                continue;
                            }
                            for s in 0..kw {
                                let nw = ow as isize + padding[1] as isize - s as isize;
                                if nw < 0 || nw % stride[1] as isize != 0 {
                                    continue;
                                }
                                let iw = (nw / stride[1] as isize) as usize;
                                if iw >= w_in {
                                    continue;
                                }
                                acc += (xs[x_b + ih * w_in + iw] as f64)
                                    * (ws[w_b + r * kw + s] as f64);
                            }
                        }
                    }
                    unsafe { *(yp as *mut f32).add(y_b + oh * w_out + ow) = acc as f32 };
                }
            }
        }
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_conv_transpose2d_bwd_f32(
    cpu: &CpuDevice,
    dy: &DenseTensor,
    x: &DenseTensor,
    w: &DenseTensor,
    stride: [usize; 2],
    padding: [usize; 2],
    dx: &mut DenseTensor,
    dw: &mut DenseTensor,
    dbias: Option<&mut DenseTensor>,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w.dims();
    let od = dy.dims();
    let (n, c_in, h_in, w_in) = (xd[0], xd[1], xd[2], xd[3]);
    let (c_out, kh, kw) = (wd[1], wd[2], wd[3]);
    let (h_out, w_out) = (od[2], od[3]);

    let dys = dy.as_host_f32()?;
    let xs = x.as_host_f32()?;
    let ws = w.as_host_f32()?;
    let dxp = dx.as_host_f32_mut()?.as_mut_ptr() as usize;
    let dwp = dw.as_host_f32_mut()?.as_mut_ptr() as usize;

    // dX (is forward Conv2d of dy with w!)
    cpu.pool().parallel_for(n * c_in, 2, move |i0, i1| {
        for idx in i0..i1 {
            let ni = idx / c_in;
            let ic = idx % c_in;
            let dx_b = (ni * c_in + ic) * h_in * w_in;
            for ih in 0..h_in {
                for iw in 0..w_in {
                    let mut acc = 0.0f64;
                    for oc in 0..c_out {
                        let dy_b = (ni * c_out + oc) * h_out * w_out;
                        let w_b = (ic * c_out + oc) * kh * kw;
                        for r in 0..kh {
                            let oh = (ih * stride[0] + r) as isize - padding[0] as isize;
                            if oh < 0 || oh >= h_out as isize {
                                continue;
                            }
                            for s in 0..kw {
                                let ow = (iw * stride[1] + s) as isize - padding[1] as isize;
                                if ow < 0 || ow >= w_out as isize {
                                    continue;
                                }
                                acc += (dys[dy_b + oh as usize * w_out + ow as usize] as f64)
                                    * (ws[w_b + r * kw + s] as f64);
                            }
                        }
                    }
                    unsafe { *(dxp as *mut f32).add(dx_b + ih * w_in + iw) = acc as f32 };
                }
            }
        }
    });

    // dW[ic, oc, r, s]
    cpu.pool().parallel_for(c_in * c_out, 2, move |i0, i1| {
        for idx in i0..i1 {
            let ic = idx / c_out;
            let oc = idx % c_out;
            let dw_b = (ic * c_out + oc) * kh * kw;
            for r in 0..kh {
                for s in 0..kw {
                    let mut acc = 0.0f64;
                    for ni in 0..n {
                        let x_b = (ni * c_in + ic) * h_in * w_in;
                        let dy_b = (ni * c_out + oc) * h_out * w_out;
                        for ih in 0..h_in {
                            let oh = (ih * stride[0] + r) as isize - padding[0] as isize;
                            if oh < 0 || oh >= h_out as isize {
                                continue;
                            }
                            for iw in 0..w_in {
                                let ow = (iw * stride[1] + s) as isize - padding[1] as isize;
                                if ow < 0 || ow >= w_out as isize {
                                    continue;
                                }
                                acc += (xs[x_b + ih * w_in + iw] as f64)
                                    * (dys[dy_b + oh as usize * w_out + ow as usize] as f64);
                            }
                        }
                    }
                    unsafe { *(dwp as *mut f32).add(dw_b + r * kw + s) = acc as f32 };
                }
            }
        }
    });

    if let Some(db) = dbias {
        cpu_bias_bwd_f32(cpu, dy, c_out, h_out * w_out, db)?;
    }
    Ok(())
}

// ============================================================================
// 3. DeformConv2d (DCNv2: Bilinear Sampling + Modulation Masks, Exact 4-way Backward)
// ============================================================================

#[inline]
fn bilinear_sample_with_grad(
    img: &[f32],
    h_in: usize,
    w_in: usize,
    y: f32,
    x: f32,
) -> (f32, f32, f32) {
    let y_low = y.floor() as isize;
    let x_low = x.floor() as isize;
    let y_high = y_low + 1;
    let x_high = x_low + 1;
    let ly = y - (y_low as f32);
    let lx = x - (x_low as f32);
    let hy = 1.0 - ly;
    let hx = 1.0 - lx;

    let get = |yi: isize, xi: isize| -> f32 {
        if yi >= 0 && yi < h_in as isize && xi >= 0 && xi < w_in as isize {
            img[yi as usize * w_in + xi as usize]
        } else {
            0.0
        }
    };
    let v00 = get(y_low, x_low);
    let v01 = get(y_low, x_high);
    let v10 = get(y_high, x_low);
    let v11 = get(y_high, x_high);

    let val = hy * hx * v00 + hy * lx * v01 + ly * hx * v10 + ly * lx * v11;
    let dval_dy = -hx * v00 - lx * v01 + hx * v10 + lx * v11;
    let dval_dx = -hy * v00 + hy * v01 - ly * v10 + ly * v11;
    (val, dval_dy, dval_dx)
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_deform_conv2d_fwd_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    w: &DenseTensor,
    offset: &DenseTensor,
    mask: &DenseTensor,
    stride: [usize; 2],
    padding: [usize; 2],
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w.dims();
    let od = out.dims();
    let (n, c_in, h_in, w_in) = (xd[0], xd[1], xd[2], xd[3]);
    let (c_out, kh, kw) = (wd[0], wd[2], wd[3]);
    let (h_out, w_out) = (od[2], od[3]);
    let k_taps = kh * kw;

    let xs = x.as_host_f32()?;
    let ws = w.as_host_f32()?;
    let offs = offset.as_host_f32()?;
    let masks = mask.as_host_f32()?;
    let yp = out.as_host_f32_mut()?.as_mut_ptr() as usize;

    cpu.pool().parallel_for(n * c_out, 2, move |i0, i1| {
        for idx in i0..i1 {
            let ni = idx / c_out;
            let oc = idx % c_out;
            let y_b = (ni * c_out + oc) * h_out * w_out;
            for oh in 0..h_out {
                for ow in 0..w_out {
                    let mut acc = 0.0f64;
                    for ic in 0..c_in {
                        let img = &xs[(ni * c_in + ic) * h_in * w_in..(ni * c_in + ic + 1) * h_in * w_in];
                        let w_b = (oc * c_in + ic) * k_taps;
                        for r in 0..kh {
                            for s in 0..kw {
                                let k = r * kw + s;
                                let oy_idx = ((ni * (2 * k_taps) + 2 * k) * h_out + oh) * w_out + ow;
                                let ox_idx = ((ni * (2 * k_taps) + 2 * k + 1) * h_out + oh) * w_out + ow;
                                let m_idx = ((ni * k_taps + k) * h_out + oh) * w_out + ow;
                                let h_im = (oh * stride[0] + r) as f32 - (padding[0] as f32) + offs[oy_idx];
                                let w_im = (ow * stride[1] + s) as f32 - (padding[1] as f32) + offs[ox_idx];
                                let (val, _, _) = bilinear_sample_with_grad(img, h_in, w_in, h_im, w_im);
                                acc += (ws[w_b + k] as f64) * (masks[m_idx] as f64) * (val as f64);
                            }
                        }
                    }
                    unsafe { *(yp as *mut f32).add(y_b + oh * w_out + ow) = acc as f32 };
                }
            }
        }
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_deform_conv2d_bwd_f32(
    _cpu: &CpuDevice,
    dy: &DenseTensor,
    x: &DenseTensor,
    w: &DenseTensor,
    offset: &DenseTensor,
    mask: &DenseTensor,
    stride: [usize; 2],
    padding: [usize; 2],
    dx: &mut DenseTensor,
    dw: &mut DenseTensor,
    doffset: &mut DenseTensor,
    dmask: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w.dims();
    let od = dy.dims();
    let (n, c_in, h_in, w_in) = (xd[0], xd[1], xd[2], xd[3]);
    let (c_out, kh, kw) = (wd[0], wd[2], wd[3]);
    let (h_out, w_out) = (od[2], od[3]);
    let k_taps = kh * kw;

    let dys = dy.as_host_f32()?;
    let xs = x.as_host_f32()?;
    let ws = w.as_host_f32()?;
    let offs = offset.as_host_f32()?;
    let masks = mask.as_host_f32()?;

    let dxs = dx.as_host_f32_mut()?;
    let dws = dw.as_host_f32_mut()?;
    let doffs = doffset.as_host_f32_mut()?;
    let dms = dmask.as_host_f32_mut()?;
    dxs.fill(0.0);
    dws.fill(0.0);
    doffs.fill(0.0);
    dms.fill(0.0);

    for ni in 0..n {
        for oh in 0..h_out {
            for ow in 0..w_out {
                for r in 0..kh {
                    for s in 0..kw {
                        let k = r * kw + s;
                        let oy_idx = ((ni * (2 * k_taps) + 2 * k) * h_out + oh) * w_out + ow;
                        let ox_idx = ((ni * (2 * k_taps) + 2 * k + 1) * h_out + oh) * w_out + ow;
                        let m_idx = ((ni * k_taps + k) * h_out + oh) * w_out + ow;
                        let h_im = (oh * stride[0] + r) as f32 - (padding[0] as f32) + offs[oy_idx];
                        let w_im = (ow * stride[1] + s) as f32 - (padding[1] as f32) + offs[ox_idx];
                        let m_val = masks[m_idx];

                        let y_low = h_im.floor() as isize;
                        let x_low = w_im.floor() as isize;
                        let ly = h_im - (y_low as f32);
                        let lx = w_im - (x_low as f32);
                        let hy = 1.0 - ly;
                        let hx = 1.0 - lx;

                        for ic in 0..c_in {
                            let img_base = (ni * c_in + ic) * h_in * w_in;
                            let img = &xs[img_base..img_base + h_in * w_in];
                            let (val, dv_dy, dv_dx) =
                                bilinear_sample_with_grad(img, h_in, w_in, h_im, w_im);

                            let mut g_tap = 0.0f32;
                            for oc in 0..c_out {
                                let go = dys[((ni * c_out + oc) * h_out + oh) * w_out + ow];
                                let w_idx = (oc * c_in + ic) * k_taps + k;
                                g_tap += go * ws[w_idx];
                                dws[w_idx] += go * m_val * val;
                            }
                            dms[m_idx] += g_tap * val;
                            doffs[oy_idx] += g_tap * m_val * dv_dy;
                            doffs[ox_idx] += g_tap * m_val * dv_dx;

                            let gm = g_tap * m_val;
                            let corners = [
                                (y_low, x_low, hy * hx),
                                (y_low, x_low + 1, hy * lx),
                                (y_low + 1, x_low, ly * hx),
                                (y_low + 1, x_low + 1, ly * lx),
                            ];
                            for (yi, xi, bw) in corners {
                                if yi >= 0 && yi < h_in as isize && xi >= 0 && xi < w_in as isize {
                                    dxs[img_base + yi as usize * w_in + xi as usize] += gm * bw;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

// ============================================================================
// 4. SpectralConv1d (Fourier Neural Operator — O(L log L) Radix-2 FFT + Direct Fallback)
// ============================================================================

#[inline]
fn rfft_mode_scale(k: usize, len: usize) -> f64 {
    if k == 0 || (len % 2 == 0 && k == len / 2) {
        1.0
    } else {
        2.0
    }
}

/// Exact iterative Radix-2 Cooley-Tukey `O(N log N)` Complex FFT (`inverse == false` -> exp(-i 2pi k t / N),
/// `inverse == true` -> unnormalized exp(+i 2pi k t / N)). Requires `re.len() == im.len()` power of two.
fn radix2_fft_inplace(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    debug_assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { 1.0f64 } else { -1.0f64 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = sign * 2.0 * core::f64::consts::PI / (len as f64);
        let (wlen_r, wlen_i) = (ang.cos(), ang.sin());
        let mut i = 0usize;
        while i < n {
            let (mut wr, mut wi) = (1.0f64, 0.0f64);
            for k in 0..half {
                let u_r = re[i + k];
                let u_i = im[i + k];
                let v_r = re[i + k + half] * wr - im[i + k + half] * wi;
                let v_i = re[i + k + half] * wi + im[i + k + half] * wr;
                re[i + k] = u_r + v_r;
                im[i + k] = u_i + v_i;
                re[i + k + half] = u_r - v_r;
                im[i + k + half] = u_i - v_i;
                let nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
            i += len;
        }
        len <<= 1;
    }
}

pub fn cpu_spectral_conv1d_fwd_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    w_real: &DenseTensor,
    w_imag: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w_real.dims();
    let (b, c_in, len) = (xd[0], xd[1], xd[2]);
    let (c_out, modes) = (wd[0], wd[2]);
    let xs = x.as_host_f32()?;
    let wr = w_real.as_host_f32()?;
    let wi = w_imag.as_host_f32()?;
    let yp = out.as_host_f32_mut()?.as_mut_ptr() as usize;
    let two_pi_over_l = 2.0 * core::f64::consts::PI / (len as f64);
    let use_fft = len.is_power_of_two() && len >= 4;

    cpu.pool().parallel_for(b, 1, move |b0, b1| {
        let mut xr = vec![0.0f64; c_in * modes];
        let mut xi = vec![0.0f64; c_in * modes];
        let mut yr = vec![0.0f64; c_out * modes];
        let mut yi = vec![0.0f64; c_out * modes];
        let mut fft_r = if use_fft { vec![0.0f64; len] } else { Vec::new() };
        let mut fft_i = if use_fft { vec![0.0f64; len] } else { Vec::new() };

        for bi in b0..b1 {
            // 1. O(L log L) Radix-2 FFT (or direct DFT for non-power-of-two L)
            for ic in 0..c_in {
                let x_row = &xs[(bi * c_in + ic) * len..(bi * c_in + ic + 1) * len];
                if use_fft {
                    for t in 0..len {
                        fft_r[t] = x_row[t] as f64;
                        fft_i[t] = 0.0;
                    }
                    radix2_fft_inplace(&mut fft_r, &mut fft_i, false);
                    for k in 0..modes {
                        xr[ic * modes + k] = fft_r[k];
                        xi[ic * modes + k] = fft_i[k];
                    }
                } else {
                    for k in 0..modes {
                        let (mut sr, mut si) = (0.0f64, 0.0f64);
                        for t in 0..len {
                            let ang = two_pi_over_l * (k as f64) * (t as f64);
                            let xv = x_row[t] as f64;
                            sr += xv * ang.cos();
                            si -= xv * ang.sin();
                        }
                        xr[ic * modes + k] = sr;
                        xi[ic * modes + k] = si;
                    }
                }
            }
            // 2. Complex spectral multiplication
            for oc in 0..c_out {
                for k in 0..modes {
                    let (mut ar, mut ai) = (0.0f64, 0.0f64);
                    for ic in 0..c_in {
                        let w_idx = (oc * c_in + ic) * modes + k;
                        let r = xr[ic * modes + k];
                        let im = xi[ic * modes + k];
                        let wrv = wr[w_idx] as f64;
                        let wiv = wi[w_idx] as f64;
                        ar += r * wrv - im * wiv;
                        ai += r * wiv + im * wrv;
                    }
                    yr[oc * modes + k] = ar;
                    yi[oc * modes + k] = ai;
                }
            }
            // 3. O(L log L) Hermitian IFFT back to real signal
            let inv_l = 1.0 / (len as f64);
            for oc in 0..c_out {
                let y_base = (bi * c_out + oc) * len;
                if use_fft {
                    fft_r.fill(0.0);
                    fft_i.fill(0.0);
                    for k in 0..modes {
                        let ck = rfft_mode_scale(k, len);
                        fft_r[k] = yr[oc * modes + k] * ck;
                        fft_i[k] = yi[oc * modes + k] * ck;
                    }
                    radix2_fft_inplace(&mut fft_r, &mut fft_i, true);
                    for t in 0..len {
                        unsafe { *(yp as *mut f32).add(y_base + t) = (fft_r[t] * inv_l) as f32 };
                    }
                } else {
                    for t in 0..len {
                        let mut acc = 0.0f64;
                        for k in 0..modes {
                            let ang = two_pi_over_l * (k as f64) * (t as f64);
                            let ck = rfft_mode_scale(k, len);
                            acc += ck
                                * (yr[oc * modes + k] * ang.cos() - yi[oc * modes + k] * ang.sin());
                        }
                        unsafe { *(yp as *mut f32).add(y_base + t) = (acc * inv_l) as f32 };
                    }
                }
            }
        }
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_spectral_conv1d_bwd_f32(
    _cpu: &CpuDevice,
    dy: &DenseTensor,
    x: &DenseTensor,
    w_real: &DenseTensor,
    w_imag: &DenseTensor,
    dx: &mut DenseTensor,
    dw_real: &mut DenseTensor,
    dw_imag: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w_real.dims();
    let (b, c_in, len) = (xd[0], xd[1], xd[2]);
    let (c_out, modes) = (wd[0], wd[2]);

    let dys = dy.as_host_f32()?;
    let xs = x.as_host_f32()?;
    let wr = w_real.as_host_f32()?;
    let wi = w_imag.as_host_f32()?;
    let dxs = dx.as_host_f32_mut()?;
    let dwr = dw_real.as_host_f32_mut()?;
    let dwi = dw_imag.as_host_f32_mut()?;
    dwr.fill(0.0);
    dwi.fill(0.0);

    let two_pi_over_l = 2.0 * core::f64::consts::PI / (len as f64);
    let inv_l = 1.0 / (len as f64);
    let use_fft = len.is_power_of_two() && len >= 4;

    let mut xr = vec![0.0f64; c_in * modes];
    let mut xi = vec![0.0f64; c_in * modes];
    let mut dyr = vec![0.0f64; c_out * modes];
    let mut dyi = vec![0.0f64; c_out * modes];
    let mut dxr = vec![0.0f64; c_in * modes];
    let mut dxi = vec![0.0f64; c_in * modes];
    let mut fft_r = if use_fft { vec![0.0f64; len] } else { Vec::new() };
    let mut fft_i = if use_fft { vec![0.0f64; len] } else { Vec::new() };

    for bi in 0..b {
        for ic in 0..c_in {
            let x_row = &xs[(bi * c_in + ic) * len..(bi * c_in + ic + 1) * len];
            if use_fft {
                for t in 0..len {
                    fft_r[t] = x_row[t] as f64;
                    fft_i[t] = 0.0;
                }
                radix2_fft_inplace(&mut fft_r, &mut fft_i, false);
                for k in 0..modes {
                    xr[ic * modes + k] = fft_r[k];
                    xi[ic * modes + k] = fft_i[k];
                }
            } else {
                for k in 0..modes {
                    let (mut sr, mut si) = (0.0f64, 0.0f64);
                    for t in 0..len {
                        let ang = two_pi_over_l * (k as f64) * (t as f64);
                        let xv = x_row[t] as f64;
                        sr += xv * ang.cos();
                        si -= xv * ang.sin();
                    }
                    xr[ic * modes + k] = sr;
                    xi[ic * modes + k] = si;
                }
            }
        }
        for oc in 0..c_out {
            let dy_row = &dys[(bi * c_out + oc) * len..(bi * c_out + oc + 1) * len];
            if use_fft {
                for t in 0..len {
                    fft_r[t] = dy_row[t] as f64;
                    fft_i[t] = 0.0;
                }
                radix2_fft_inplace(&mut fft_r, &mut fft_i, false);
                for k in 0..modes {
                    let ck = rfft_mode_scale(k, len) * inv_l;
                    dyr[oc * modes + k] = fft_r[k] * ck;
                    dyi[oc * modes + k] = fft_i[k] * ck;
                }
            } else {
                for k in 0..modes {
                    let ck = rfft_mode_scale(k, len) * inv_l;
                    let (mut sr, mut si) = (0.0f64, 0.0f64);
                    for t in 0..len {
                        let ang = two_pi_over_l * (k as f64) * (t as f64);
                        let gv = dy_row[t] as f64;
                        sr += gv * ang.cos();
                        si -= gv * ang.sin();
                    }
                    dyr[oc * modes + k] = sr * ck;
                    dyi[oc * modes + k] = si * ck;
                }
            }
        }
        dxr.fill(0.0);
        dxi.fill(0.0);
        for oc in 0..c_out {
            for ic in 0..c_in {
                for k in 0..modes {
                    let w_idx = (oc * c_in + ic) * modes + k;
                    let gr = dyr[oc * modes + k];
                    let gi = dyi[oc * modes + k];
                    let r = xr[ic * modes + k];
                    let im = xi[ic * modes + k];
                    dwr[w_idx] += (gr * r + gi * im) as f32;
                    dwi[w_idx] += (-gr * im + gi * r) as f32;
                    let wrv = wr[w_idx] as f64;
                    let wiv = wi[w_idx] as f64;
                    dxr[ic * modes + k] += gr * wrv + gi * wiv;
                    dxi[ic * modes + k] += -gr * wiv + gi * wrv;
                }
            }
        }
        for ic in 0..c_in {
            let dx_base = (bi * c_in + ic) * len;
            if use_fft {
                fft_r.fill(0.0);
                fft_i.fill(0.0);
                for k in 0..modes {
                    fft_r[k] = dxr[ic * modes + k];
                    fft_i[k] = dxi[ic * modes + k];
                }
                radix2_fft_inplace(&mut fft_r, &mut fft_i, true);
                for t in 0..len {
                    dxs[dx_base + t] = fft_r[t] as f32;
                }
            } else {
                for t in 0..len {
                    let mut acc = 0.0f64;
                    for k in 0..modes {
                        let ang = two_pi_over_l * (k as f64) * (t as f64);
                        acc += dxr[ic * modes + k] * ang.cos() - dxi[ic * modes + k] * ang.sin();
                    }
                    dxs[dx_base + t] = acc as f32;
                }
            }
        }
    }
    Ok(())
}

// ============================================================================
// 5. Selective State Space Scan (`SsmScan`: Mamba2-style Recurrence Forward + Reverse Adjoint)
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub fn cpu_ssm_scan_fwd_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    a: &DenseTensor,
    b_in: &DenseTensor,
    c_out: &DenseTensor,
    y_out: &mut DenseTensor,
    h_states: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let (b, t_len, d) = (xd[0], xd[1], xd[2]);
    let n_state = b_in.dims()[2];

    let xs = x.as_host_f32()?;
    let as_ = a.as_host_f32()?;
    let bs = b_in.as_host_f32()?;
    let cs = c_out.as_host_f32()?;
    let yp = y_out.as_host_f32_mut()?.as_mut_ptr() as usize;
    let hp = h_states.as_host_f32_mut()?.as_mut_ptr() as usize;

    cpu.pool().parallel_for(b * d, 4, move |i0, i1| {
        let mut h = vec![0.0f32; n_state];
        for bd in i0..i1 {
            let bi = bd / d;
            let di = bd % d;
            h.fill(0.0);
            for t in 0..t_len {
                let x_idx = (bi * t_len + t) * d + di;
                let xv = xs[x_idx];
                let av = as_[x_idx];
                let bc_base = (bi * t_len + t) * n_state;
                let h_base = ((bi * t_len + t) * d + di) * n_state;
                let mut yv = 0.0f32;
                for n in 0..n_state {
                    let hn = av * h[n] + bs[bc_base + n] * xv;
                    h[n] = hn;
                    unsafe { *(hp as *mut f32).add(h_base + n) = hn };
                    yv += cs[bc_base + n] * hn;
                }
                unsafe { *(yp as *mut f32).add(x_idx) = yv };
            }
        }
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_ssm_scan_bwd_f32(
    _cpu: &CpuDevice,
    dy: &DenseTensor,
    x: &DenseTensor,
    a: &DenseTensor,
    b_in: &DenseTensor,
    c_out: &DenseTensor,
    h_states: &DenseTensor,
    dx: &mut DenseTensor,
    da: &mut DenseTensor,
    db: &mut DenseTensor,
    dc: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let (b, t_len, d) = (xd[0], xd[1], xd[2]);
    let n_state = b_in.dims()[2];

    let dys = dy.as_host_f32()?;
    let xs = x.as_host_f32()?;
    let as_ = a.as_host_f32()?;
    let bs = b_in.as_host_f32()?;
    let cs = c_out.as_host_f32()?;
    let hs = h_states.as_host_f32()?;

    let dxs = dx.as_host_f32_mut()?;
    let das = da.as_host_f32_mut()?;
    let dbs = db.as_host_f32_mut()?;
    let dcs = dc.as_host_f32_mut()?;
    dbs.fill(0.0);
    dcs.fill(0.0);

    let mut dh_next = vec![0.0f32; n_state];
    for bi in 0..b {
        for di in 0..d {
            dh_next.fill(0.0);
            for t in (0..t_len).rev() {
                let x_idx = (bi * t_len + t) * d + di;
                let go = dys[x_idx];
                let xv = xs[x_idx];
                let av = as_[x_idx];
                let bc_base = (bi * t_len + t) * n_state;
                let h_base = ((bi * t_len + t) * d + di) * n_state;

                let mut dx_acc = 0.0f32;
                let mut da_acc = 0.0f32;
                for n in 0..n_state {
                    let hn = hs[h_base + n];
                    let h_prev = if t > 0 {
                        hs[((bi * t_len + (t - 1)) * d + di) * n_state + n]
                    } else {
                        0.0
                    };
                    dcs[bc_base + n] += go * hn;
                    let dh = dh_next[n] + go * cs[bc_base + n];
                    dbs[bc_base + n] += dh * xv;
                    dx_acc += dh * bs[bc_base + n];
                    da_acc += dh * h_prev;
                    dh_next[n] = dh * av;
                }
                dxs[x_idx] = dx_acc;
                das[x_idx] = da_acc;
            }
        }
    }
    Ok(())
}

// ============================================================================
// 6. CTC Loss (Exact FP64 Log-Space Forward-Backward DP — Zero cuDNN/warp-ctc)
// ============================================================================

#[inline]
fn log_add_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// Computes exact CTC loss + gradient w.r.t. unnormalized `logits[T, B, V]` on host slices.
pub fn compute_ctc_loss_host(
    logits: &[f32],
    t_len: usize,
    batch: usize,
    vocab: usize,
    targets: &[Vec<u32>],
    blank: u32,
) -> ComputeResult<(f32, Vec<f32>)> {
    if targets.len() != batch {
        return Err(ComputeError::InvalidArgument("CTC targets batch mismatch"));
    }
    let mut dlogits = vec![0.0f32; t_len * batch * vocab];
    let mut total_loss = 0.0f64;

    for bi in 0..batch {
        let tgt = &targets[bi];
        let l = tgt.len();
        let sp = 2 * l + 1;
        let mut ext = vec![blank as usize; sp];
        for (i, &tok) in tgt.iter().enumerate() {
            ext[2 * i + 1] = tok as usize;
        }

        // Compute log_softmax & softmax per timestep t
        let mut log_p = vec![0.0f64; t_len * vocab];
        let mut probs = vec![0.0f64; t_len * vocab];
        for t in 0..t_len {
            let base = (t * batch + bi) * vocab;
            let mut mx = f64::NEG_INFINITY;
            for v in 0..vocab {
                mx = mx.max(logits[base + v] as f64);
            }
            let mut sum_e = 0.0f64;
            for v in 0..vocab {
                sum_e += ((logits[base + v] as f64) - mx).exp();
            }
            let lse = mx + sum_e.ln();
            for v in 0..vocab {
                let lp = (logits[base + v] as f64) - lse;
                log_p[t * vocab + v] = lp;
                probs[t * vocab + v] = lp.exp();
            }
        }

        // Forward alpha[T, S']
        let mut alpha = vec![f64::NEG_INFINITY; t_len * sp];
        alpha[0] = log_p[ext[0]];
        if sp > 1 {
            alpha[1] = log_p[ext[1]];
        }
        for t in 1..t_len {
            for s in 0..sp {
                let mut acc = alpha[(t - 1) * sp + s];
                if s >= 1 {
                    acc = log_add_exp(acc, alpha[(t - 1) * sp + (s - 1)]);
                }
                if s >= 2 && ext[s] != blank as usize && ext[s] != ext[s - 2] {
                    acc = log_add_exp(acc, alpha[(t - 1) * sp + (s - 2)]);
                }
                alpha[t * sp + s] = acc + log_p[t * vocab + ext[s]];
            }
        }
        let log_lik = if sp > 1 {
            log_add_exp(alpha[(t_len - 1) * sp + (sp - 1)], alpha[(t_len - 1) * sp + (sp - 2)])
        } else {
            alpha[(t_len - 1) * sp]
        };

        // Backward beta[T, S'] (exclusive of emission at t)
        let mut beta = vec![f64::NEG_INFINITY; t_len * sp];
        beta[(t_len - 1) * sp + (sp - 1)] = 0.0;
        if sp > 1 {
            beta[(t_len - 1) * sp + (sp - 2)] = 0.0;
        }
        for t in (0..t_len - 1).rev() {
            for s in 0..sp {
                let mut acc = beta[(t + 1) * sp + s] + log_p[(t + 1) * vocab + ext[s]];
                if s + 1 < sp {
                    acc = log_add_exp(
                        acc,
                        beta[(t + 1) * sp + (s + 1)] + log_p[(t + 1) * vocab + ext[s + 1]],
                    );
                }
                if s + 2 < sp && ext[s + 2] != blank as usize && ext[s + 2] != ext[s] {
                    acc = log_add_exp(
                        acc,
                        beta[(t + 1) * sp + (s + 2)] + log_p[(t + 1) * vocab + ext[s + 2]],
                    );
                }
                beta[t * sp + s] = acc;
            }
        }

        let norm = (batch as f64) * (l.max(1) as f64);
        total_loss += -log_lik / norm;

        // Exact gradient: dlogits[t, bi, v] = (prob[t, v] - sum_{s: ext[s]==v} exp(alpha+beta-log_lik)) / norm
        let mut post = vec![0.0f64; vocab];
        for t in 0..t_len {
            post.fill(0.0);
            for s in 0..sp {
                let ab = alpha[t * sp + s] + beta[t * sp + s];
                if ab.is_finite() && log_lik.is_finite() {
                    post[ext[s]] += (ab - log_lik).exp();
                }
            }
            let base = (t * batch + bi) * vocab;
            for v in 0..vocab {
                dlogits[base + v] = ((probs[t * vocab + v] - post[v]) / norm) as f32;
            }
        }
    }

    Ok((total_loss as f32, dlogits))
}

// ============================================================================
// 7. TripletMarginLoss (`anchor[B, D], positive[B, D], negative[B, D]`)
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub fn cpu_triplet_margin_fwd_bwd_f32(
    anchor: &DenseTensor,
    positive: &DenseTensor,
    negative: &DenseTensor,
    margin: f32,
    eps: f32,
    da: &mut DenseTensor,
    dp: &mut DenseTensor,
    dn: &mut DenseTensor,
) -> ComputeResult<f32> {
    let (b, d) = (anchor.dims()[0], anchor.dims()[1]);
    let a_s = anchor.as_host_f32()?;
    let p_s = positive.as_host_f32()?;
    let n_s = negative.as_host_f32()?;
    let das = da.as_host_f32_mut()?;
    let dps = dp.as_host_f32_mut()?;
    let dns = dn.as_host_f32_mut()?;
    das.fill(0.0);
    dps.fill(0.0);
    dns.fill(0.0);

    let inv_b = 1.0f32 / (b as f32);
    let mut total = 0.0f64;
    for bi in 0..b {
        let base = bi * d;
        let mut sq_ap = eps as f64;
        let mut sq_an = eps as f64;
        for j in 0..d {
            let dap = (a_s[base + j] - p_s[base + j]) as f64;
            let dan = (a_s[base + j] - n_s[base + j]) as f64;
            sq_ap += dap * dap;
            sq_an += dan * dan;
        }
        let d_ap = sq_ap.sqrt() as f32;
        let d_an = sq_an.sqrt() as f32;
        let raw = d_ap - d_an + margin;
        if raw > 0.0 {
            total += raw as f64;
            for j in 0..d {
                let g_ap = (a_s[base + j] - p_s[base + j]) / d_ap;
                let g_an = (a_s[base + j] - n_s[base + j]) / d_an;
                das[base + j] = (g_ap - g_an) * inv_b;
                dps[base + j] = -g_ap * inv_b;
                dns[base + j] = g_an * inv_b;
            }
        }
    }
    Ok((total / b as f64) as f32)
}

// ============================================================================
// 8. 3D Spherical Harmonics (l=0,1,2) & E(3)/SE(3) Clebsch-Gordan Tensor Product
// ============================================================================

/// Computes real orthonormal 3D spherical harmonics Y_{lm}(r_hat) for l in {0, 1, 2} (9 components).
/// Input: `coords[N, 3]` (strictly FP32 `(x, y, z)`). Output: `y_sh[N, 9]`.
/// Basis order (e3nn convention):
/// - idx 0: l=0: 1
/// - idx 1..4: l=1: sqrt(3) * [y, z, x]
/// - idx 4..9: l=2: sqrt(15) * [xy, yz, (2z^2 - x^2 - y^2)/(2*sqrt(3)), xz, (x^2 - y^2)/2]
pub fn cpu_spherical_harmonics_l012_f32(
    coords: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = coords.dims()[0];
    let cs = coords.as_host_f32()?;
    let os = out.as_host_f32_mut()?;
    let s3 = 3.0f32.sqrt();
    let s5_half = 5.0f32.sqrt() * 0.5;
    let s15 = 15.0f32.sqrt();
    let s15_half = s15 * 0.5;
    for i in 0..n {
        let x = cs[i * 3];
        let y = cs[i * 3 + 1];
        let z = cs[i * 3 + 2];
        let inv_r = 1.0f32 / (x * x + y * y + z * z + 1e-12f32).sqrt();
        let ux = x * inv_r;
        let uy = y * inv_r;
        let uz = z * inv_r;
        let o = i * 9;
        os[o] = 1.0;
        os[o + 1] = s3 * uy;
        os[o + 2] = s3 * uz;
        os[o + 3] = s3 * ux;
        os[o + 4] = s15 * ux * uy;
        os[o + 5] = s15 * uy * uz;
        os[o + 6] = s5_half * (2.0 * uz * uz - ux * ux - uy * uy);
        os[o + 7] = s15 * ux * uz;
        os[o + 8] = s15_half * (ux * ux - uy * uy);
    }
    Ok(())
}

/// Exact SO(3)-equivariant Clebsch-Gordan Tensor Product over irreps `0⊕1⊕2` (9 components).
/// - `x`: `[N, C_in, 9]`
/// - `y_sh`: `[N, 9]`
/// - `w`: `[C_out, C_in, 9]` (learnable scalar weights for the 9 equivariant CG paths)
/// - `out`: `[N, C_out, 9]`
pub fn cpu_e3_cg_tp_fwd_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    y_sh: &DenseTensor,
    w: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = x.dims()[0];
    let c_in = x.dims()[1];
    let c_out = w.dims()[0];
    let xs = x.as_host_f32()?;
    let ys = y_sh.as_host_f32()?;
    let ws = w.as_host_f32()?;
    let op = out.as_host_f32_mut()?.as_mut_ptr() as usize;

    let inv_s2 = 1.0f32 / 2.0f32.sqrt();
    let inv_s3 = 1.0f32 / 3.0f32.sqrt();
    let inv_s5 = 1.0f32 / 5.0f32.sqrt();
    let inv_s6 = 1.0f32 / 6.0f32.sqrt();

    cpu.pool().parallel_for(n * c_out, 16, move |i0, i1| {
        for no in i0..i1 {
            let ni = no / c_out;
            let oc = no % c_out;
            let yb = ni * 9;
            let y0 = ys[yb];
            let y1 = ys[yb + 1]; // y
            let y2 = ys[yb + 2]; // z
            let y3 = ys[yb + 3]; // x
            let y4 = ys[yb + 4];
            let y5 = ys[yb + 5];
            let y6 = ys[yb + 6];
            let y7 = ys[yb + 7];
            let y8 = ys[yb + 8];

            let mut acc = [0.0f32; 9];
            for ic in 0..c_in {
                let xb = (ni * c_in + ic) * 9;
                let wb = (oc * c_in + ic) * 9;
                let x0 = xs[xb];
                let x1 = xs[xb + 1]; // y
                let x2 = xs[xb + 2]; // z
                let x3 = xs[xb + 3]; // x
                let x4 = xs[xb + 4];
                let x5 = xs[xb + 5];
                let x6 = xs[xb + 6];
                let x7 = xs[xb + 7];
                let x8 = xs[xb + 8];

                let w0 = ws[wb];
                let w1 = ws[wb + 1];
                let w2 = ws[wb + 2];
                let w3 = ws[wb + 3];
                let w4 = ws[wb + 4];
                let w5 = ws[wb + 5];
                let w6 = ws[wb + 6];
                let w7 = ws[wb + 7];
                let w8 = ws[wb + 8];

                // l=0 outputs: 0x0->0, 1x1->0, 2x2->0
                let dot1 = (x1 * y1 + x2 * y2 + x3 * y3) * inv_s3;
                let dot2 = (x4 * y4 + x5 * y5 + x6 * y6 + x7 * y7 + x8 * y8) * inv_s5;
                acc[0] += w0 * (x0 * y0) + w1 * dot1 + w2 * dot2;

                // l=1 outputs (y, z, x): 0x1->1, 1x0->1, 1x1->1 (cross product)
                let c_y = (x2 * y3 - x3 * y2) * inv_s2;
                let c_z = (x3 * y1 - x1 * y3) * inv_s2;
                let c_x = (x1 * y2 - x2 * y1) * inv_s2;
                acc[1] += w3 * (x0 * y1) + w4 * (x1 * y0) + w5 * c_y;
                acc[2] += w3 * (x0 * y2) + w4 * (x2 * y0) + w5 * c_z;
                acc[3] += w3 * (x0 * y3) + w4 * (x3 * y0) + w5 * c_x;

                // l=2 outputs: 0x2->2, 2x0->2, 1x1->2 (symmetric traceless)
                let t4 = (x3 * y1 + x1 * y3) * inv_s2;
                let t5 = (x1 * y2 + x2 * y1) * inv_s2;
                let t6 = (2.0 * x2 * y2 - x3 * y3 - x1 * y1) * inv_s6;
                let t7 = (x3 * y2 + x2 * y3) * inv_s2;
                let t8 = (x3 * y3 - x1 * y1) * inv_s2;
                acc[4] += w6 * (x0 * y4) + w7 * (x4 * y0) + w8 * t4;
                acc[5] += w6 * (x0 * y5) + w7 * (x5 * y0) + w8 * t5;
                acc[6] += w6 * (x0 * y6) + w7 * (x6 * y0) + w8 * t6;
                acc[7] += w6 * (x0 * y7) + w7 * (x7 * y0) + w8 * t7;
                acc[8] += w6 * (x0 * y8) + w7 * (x8 * y0) + w8 * t8;
            }
            let ob = no * 9;
            for k in 0..9 {
                unsafe { *(op as *mut f32).add(ob + k) = acc[k] };
            }
        }
    });
    Ok(())
}

/// Exact analytical backward pass for `e3_cg_tp`: computes `dx`, `dy_sh`, and `dw`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_e3_cg_tp_bwd_f32(
    _cpu: &CpuDevice,
    dy: &DenseTensor,
    x: &DenseTensor,
    y_sh: &DenseTensor,
    w: &DenseTensor,
    dx: &mut DenseTensor,
    dy_sh: &mut DenseTensor,
    dw: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = x.dims()[0];
    let c_in = x.dims()[1];
    let c_out = w.dims()[0];
    let dys = dy.as_host_f32()?;
    let xs = x.as_host_f32()?;
    let ys = y_sh.as_host_f32()?;
    let ws = w.as_host_f32()?;
    let dxs = dx.as_host_f32_mut()?;
    let dysh = dy_sh.as_host_f32_mut()?;
    let dws = dw.as_host_f32_mut()?;
    dxs.fill(0.0);
    dysh.fill(0.0);
    dws.fill(0.0);

    let inv_s2 = 1.0f32 / 2.0f32.sqrt();
    let inv_s3 = 1.0f32 / 3.0f32.sqrt();
    let inv_s5 = 1.0f32 / 5.0f32.sqrt();
    let inv_s6 = 1.0f32 / 6.0f32.sqrt();

    for ni in 0..n {
        let yb = ni * 9;
        let (y0, y1, y2, y3) = (ys[yb], ys[yb + 1], ys[yb + 2], ys[yb + 3]);
        let (y4, y5, y6, y7, y8) = (ys[yb + 4], ys[yb + 5], ys[yb + 6], ys[yb + 7], ys[yb + 8]);

        for oc in 0..c_out {
            let ob = (ni * c_out + oc) * 9;
            let (g0, g1, g2, g3) = (dys[ob], dys[ob + 1], dys[ob + 2], dys[ob + 3]);
            let (g4, g5, g6, g7, g8) =
                (dys[ob + 4], dys[ob + 5], dys[ob + 6], dys[ob + 7], dys[ob + 8]);

            for ic in 0..c_in {
                let xb = (ni * c_in + ic) * 9;
                let wb = (oc * c_in + ic) * 9;
                let (x0, x1, x2, x3) = (xs[xb], xs[xb + 1], xs[xb + 2], xs[xb + 3]);
                let (x4, x5, x6, x7, x8) =
                    (xs[xb + 4], xs[xb + 5], xs[xb + 6], xs[xb + 7], xs[xb + 8]);
                let (w0, w1, w2) = (ws[wb], ws[wb + 1], ws[wb + 2]);
                let (w3, w4, w5) = (ws[wb + 3], ws[wb + 4], ws[wb + 5]);
                let (w6, w7, w8) = (ws[wb + 6], ws[wb + 7], ws[wb + 8]);

                // dW
                dws[wb] += g0 * (x0 * y0);
                dws[wb + 1] += g0 * (x1 * y1 + x2 * y2 + x3 * y3) * inv_s3;
                dws[wb + 2] += g0 * (x4 * y4 + x5 * y5 + x6 * y6 + x7 * y7 + x8 * y8) * inv_s5;
                dws[wb + 3] += x0 * (g1 * y1 + g2 * y2 + g3 * y3);
                dws[wb + 4] += y0 * (g1 * x1 + g2 * x2 + g3 * x3);
                dws[wb + 5] += (g1 * (x2 * y3 - x3 * y2)
                    + g2 * (x3 * y1 - x1 * y3)
                    + g3 * (x1 * y2 - x2 * y1))
                    * inv_s2;
                dws[wb + 6] += x0 * (g4 * y4 + g5 * y5 + g6 * y6 + g7 * y7 + g8 * y8);
                dws[wb + 7] += y0 * (g4 * x4 + g5 * x5 + g6 * x6 + g7 * x7 + g8 * x8);
                dws[wb + 8] += g4 * (x3 * y1 + x1 * y3) * inv_s2
                    + g5 * (x1 * y2 + x2 * y1) * inv_s2
                    + g6 * (2.0 * x2 * y2 - x3 * y3 - x1 * y1) * inv_s6
                    + g7 * (x3 * y2 + x2 * y3) * inv_s2
                    + g8 * (x3 * y3 - x1 * y1) * inv_s2;

                // dX
                let gw1 = g0 * w1 * inv_s3;
                let gw2 = g0 * w2 * inv_s5;
                let gw5 = w5 * inv_s2;
                let gw8_2 = w8 * inv_s2;
                let gw8_6 = w8 * inv_s6;

                dxs[xb] += g0 * w0 * y0
                    + w3 * (g1 * y1 + g2 * y2 + g3 * y3)
                    + w6 * (g4 * y4 + g5 * y5 + g6 * y6 + g7 * y7 + g8 * y8);
                dxs[xb + 1] += gw1 * y1
                    + w4 * g1 * y0
                    + gw5 * (g3 * y2 - g2 * y3)
                    + gw8_2 * (g4 * y3 + g5 * y2 - g8 * y1)
                    - gw8_6 * g6 * y1;
                dxs[xb + 2] += gw1 * y2
                    + w4 * g2 * y0
                    + gw5 * (g1 * y3 - g3 * y1)
                    + gw8_2 * (g5 * y1 + g7 * y3)
                    + gw8_6 * (2.0 * g6 * y2);
                dxs[xb + 3] += gw1 * y3
                    + w4 * g3 * y0
                    + gw5 * (g2 * y1 - g1 * y2)
                    + gw8_2 * (g4 * y1 + g7 * y2 + g8 * y3)
                    - gw8_6 * g6 * y3;
                dxs[xb + 4] += gw2 * y4 + w7 * g4 * y0;
                dxs[xb + 5] += gw2 * y5 + w7 * g5 * y0;
                dxs[xb + 6] += gw2 * y6 + w7 * g6 * y0;
                dxs[xb + 7] += gw2 * y7 + w7 * g7 * y0;
                dxs[xb + 8] += gw2 * y8 + w7 * g8 * y0;

                // dY_sh
                dysh[yb] += g0 * w0 * x0
                    + w4 * (g1 * x1 + g2 * x2 + g3 * x3)
                    + w7 * (g4 * x4 + g5 * x5 + g6 * x6 + g7 * x7 + g8 * x8);
                dysh[yb + 1] += gw1 * x1
                    + w3 * g1 * x0
                    + gw5 * (g2 * x3 - g3 * x2)
                    + gw8_2 * (g4 * x3 + g5 * x2 - g8 * x1)
                    - gw8_6 * g6 * x1;
                dysh[yb + 2] += gw1 * x2
                    + w3 * g2 * x0
                    + gw5 * (g3 * x1 - g1 * x3)
                    + gw8_2 * (g5 * x1 + g7 * x3)
                    + gw8_6 * (2.0 * g6 * x2);
                dysh[yb + 3] += gw1 * x3
                    + w3 * g3 * x0
                    + gw5 * (g1 * x2 - g2 * x1)
                    + gw8_2 * (g4 * x1 + g7 * x2 + g8 * x3)
                    - gw8_6 * g6 * x3;
                dysh[yb + 4] += gw2 * x4 + w6 * g4 * x0;
                dysh[yb + 5] += gw2 * x5 + w6 * g5 * x0;
                dysh[yb + 6] += gw2 * x6 + w6 * g6 * x0;
                dysh[yb + 7] += gw2 * x7 + w6 * g7 * x0;
                dysh[yb + 8] += gw2 * x8 + w6 * g8 * x0;
            }
        }
    }
    Ok(())
}

// ============================================================================
// 9. 3D Sparse Voxel Rulebook Submanifold Convolution (Zero-Atomic CSR/CSC/Tap)
// ============================================================================

/// Forward: `out[out_idx, oc] = bias[oc] + sum_{r in out_ptr[out_idx]} feats[in_idx, ic] * w[tap, ic, oc]`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_sparse_conv3d_fwd_f32(
    cpu: &CpuDevice,
    feats: &DenseTensor,
    weight: &DenseTensor,
    bias: Option<&DenseTensor>,
    out_ptr: &DenseTensor,
    out_in: &DenseTensor,
    out_tap: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n_active = feats.dims()[0];
    let c_in = feats.dims()[1];
    let c_out = weight.dims()[2];
    let fs = feats.as_host_f32()?;
    let ws = weight.as_host_f32()?;
    let bs = match bias {
        Some(b) => Some(b.as_host_f32()?),
        None => None,
    };
    let ptrs = out_ptr.as_host_u32()?;
    let ins = out_in.as_host_u32()?;
    let taps = out_tap.as_host_u32()?;
    let op = out.as_host_f32_mut()?.as_mut_ptr() as usize;

    cpu.pool().parallel_for(n_active, 8, move |i0, i1| {
        for oi in i0..i1 {
            let start = ptrs[oi] as usize;
            let end = ptrs[oi + 1] as usize;
            let ob = oi * c_out;
            for oc in 0..c_out {
                let mut acc = bs.map(|b| b[oc]).unwrap_or(0.0f32);
                for r in start..end {
                    let ii = ins[r] as usize;
                    let tap = taps[r] as usize;
                    let fb = ii * c_in;
                    let wb = tap * c_in * c_out;
                    for ic in 0..c_in {
                        acc += fs[fb + ic] * ws[wb + ic * c_out + oc];
                    }
                }
                unsafe { *(op as *mut f32).add(ob + oc) = acc };
            }
        }
    });
    Ok(())
}

/// Backward: zero-atomic CSC `dFeats`, tap-grouped `dWeight`, and `dBias`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_sparse_conv3d_bwd_f32(
    cpu: &CpuDevice,
    dy: &DenseTensor,
    feats: &DenseTensor,
    weight: &DenseTensor,
    in_ptr: &DenseTensor,
    in_out: &DenseTensor,
    in_tap: &DenseTensor,
    tap_ptr: &DenseTensor,
    tap_in: &DenseTensor,
    tap_out: &DenseTensor,
    dfeats: &mut DenseTensor,
    dweight: &mut DenseTensor,
    dbias: Option<&mut DenseTensor>,
) -> ComputeResult<()> {
    let n_active = feats.dims()[0];
    let k_vol = weight.dims()[0];
    let c_in = weight.dims()[1];
    let c_out = weight.dims()[2];
    let dys = dy.as_host_f32()?;
    let fs = feats.as_host_f32()?;
    let ws = weight.as_host_f32()?;

    // 1. dFeats via CSC (grouped by in_idx)
    let i_ptrs = in_ptr.as_host_u32()?;
    let i_outs = in_out.as_host_u32()?;
    let i_taps = in_tap.as_host_u32()?;
    let dfp = dfeats.as_host_f32_mut()?.as_mut_ptr() as usize;
    cpu.pool().parallel_for(n_active, 8, move |i0, i1| {
        for ii in i0..i1 {
            let start = i_ptrs[ii] as usize;
            let end = i_ptrs[ii + 1] as usize;
            let fb = ii * c_in;
            for ic in 0..c_in {
                let mut acc = 0.0f32;
                for r in start..end {
                    let oi = i_outs[r] as usize;
                    let tap = i_taps[r] as usize;
                    let dyb = oi * c_out;
                    let wb = (tap * c_in + ic) * c_out;
                    for oc in 0..c_out {
                        acc += dys[dyb + oc] * ws[wb + oc];
                    }
                }
                unsafe { *(dfp as *mut f32).add(fb + ic) = acc };
            }
        }
    });

    // 2. dWeight via tap-grouped rules
    let t_ptrs = tap_ptr.as_host_u32()?;
    let t_ins = tap_in.as_host_u32()?;
    let t_outs = tap_out.as_host_u32()?;
    let dwp = dweight.as_host_f32_mut()?.as_mut_ptr() as usize;
    cpu.pool().parallel_for(k_vol * c_in * c_out, 16, move |i0, i1| {
        for idx in i0..i1 {
            let oc = idx % c_out;
            let ic = (idx / c_out) % c_in;
            let tap = idx / (c_in * c_out);
            let start = t_ptrs[tap] as usize;
            let end = t_ptrs[tap + 1] as usize;
            let mut acc = 0.0f32;
            for r in start..end {
                let ii = t_ins[r] as usize;
                let oi = t_outs[r] as usize;
                acc += fs[ii * c_in + ic] * dys[oi * c_out + oc];
            }
            unsafe { *(dwp as *mut f32).add(idx) = acc };
        }
    });

    // 3. dBias
    if let Some(db) = dbias {
        let dbs = db.as_host_f32_mut()?;
        dbs.fill(0.0);
        for oi in 0..n_active {
            let base = oi * c_out;
            for oc in 0..c_out {
                dbs[oc] += dys[base + oc];
            }
        }
    }
    Ok(())
}

/// Unified CPU kernel for Linear Attention / GLA / Mamba-2 SSD / DeltaNet / GDN / GDN-2 / KDA.
///
/// Parallelizes across all `B * H * D_v` independent state columns `S[b, h, :, vi]`:
/// - `q, k, k_erase`: `[B, H, T, D_k]`
/// - `v, y_out`:      `[B, H, T, D_v]`
/// - `alpha`:         `[B, H, T, 1]` (scalar decay) or `[B, H, T, D_k]` (vector channel decay: KDA/GLA/GDN-2)
/// - `beta`:          `[B, H, T]` (write/delta step size)
/// - `init_state`:    optional `[B, H, D_k, D_v]`
/// - `final_state`:   `[B, H, D_k, D_v]`
#[allow(clippy::too_many_arguments)]
pub fn cpu_linear_attn_recurrence_fwd_f32(
    cpu: &CpuDevice,
    q: &DenseTensor,
    k: &DenseTensor,
    k_erase: &DenseTensor,
    v: &DenseTensor,
    alpha: &DenseTensor,
    beta: &DenseTensor,
    init_state: Option<&DenseTensor>,
    y_out: &mut DenseTensor,
    final_state: &mut DenseTensor,
    decay_is_vec: bool,
    use_delta: bool,
) -> ComputeResult<()> {
    let qd = q.dims();
    let (b, h, t_len, d_k) = (qd[0], qd[1], qd[2], qd[3]);
    let d_v = v.dims()[3];

    let qs = q.as_host_f32()?;
    let ks = k.as_host_f32()?;
    let kes = k_erase.as_host_f32()?;
    let vs = v.as_host_f32()?;
    let als = alpha.as_host_f32()?;
    let bts = beta.as_host_f32()?;
    let init_ptr = match init_state {
        Some(st) => st.as_host_f32()?.as_ptr() as usize,
        None => 0usize,
    };
    let yp = y_out.as_host_f32_mut()?.as_mut_ptr() as usize;
    let sp = final_state.as_host_f32_mut()?.as_mut_ptr() as usize;

    let total_cols = b * h * d_v;
    cpu.pool().parallel_for(total_cols, 8, move |i0, i1| {
        let mut col = vec![0.0f32; d_k];
        for idx in i0..i1 {
            let vi = idx % d_v;
            let bh = idx / d_v;
            let state_bh_base = bh * d_k * d_v;
            if init_ptr != 0 {
                for di in 0..d_k {
                    col[di] = unsafe { *(init_ptr as *const f32).add(state_bh_base + di * d_v + vi) };
                }
            } else {
                col.fill(0.0);
            }

            for t in 0..t_len {
                let bht = bh * t_len + t;
                let k_base = bht * d_k;
                let v_val = vs[bht * d_v + vi];
                let beta_t = bts[bht];

                // 1. Decay S <- Diag(alpha_t) * S
                if decay_is_vec {
                    let a_base = bht * d_k;
                    for di in 0..d_k {
                        col[di] *= als[a_base + di];
                    }
                } else {
                    let g = als[bht];
                    for di in 0..d_k {
                        col[di] *= g;
                    }
                }

                // 2. Delta erasure u = (S_dec)^T k_erase, delta = beta * (v - u)
                let delta = if use_delta {
                    let mut u = 0.0f32;
                    for di in 0..d_k {
                        u += kes[k_base + di] * col[di];
                    }
                    beta_t * (v_val - u)
                } else {
                    beta_t * v_val
                };

                // 3. Rank-1 write S <- S + k * delta, and readout y = q^T S
                let mut yv = 0.0f32;
                for di in 0..d_k {
                    let s_new = col[di] + ks[k_base + di] * delta;
                    col[di] = s_new;
                    yv += qs[k_base + di] * s_new;
                }
                unsafe { *(yp as *mut f32).add(bht * d_v + vi) = yv };
            }

            for di in 0..d_k {
                unsafe { *(sp as *mut f32).add(state_bh_base + di * d_v + vi) = col[di] };
            }
        }
    });
    Ok(())
}
