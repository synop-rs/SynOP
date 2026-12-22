//! CPU Conv3d, ConvTranspose2d, and DeformConv2d (DCNv2) kernels.

use synop_hal::CpuDevice;

use crate::kernels::universal_cpu::cpu_bias_bwd_f32;
use crate::tensor::{ComputeResult, DenseTensor};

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
    let ys = out.as_host_f32_mut()?;
    let out_vol = d_out * h_out * w_out;

    cpu.pool()
        .parallel_for_chunks_mut(&mut ys[..n * c_out * out_vol], out_vol, 2, |idx, y_chunk| {
            let ni = idx / c_out;
            let oc = idx % c_out;
            let bv = bs.map(|b| b[oc]).unwrap_or(0.0);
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
                        y_chunk[(odi * h_out + ohi) * w_out + owi] = acc as f32;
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
    let dxs = dx.as_host_f32_mut()?;
    let dws = dw.as_host_f32_mut()?;
    let in_vol = d_in * h_in * w_in;
    let k_vol = kd * kh * kw;

    // dX
    cpu.pool()
        .parallel_for_chunks_mut(&mut dxs[..n * c_in * in_vol], in_vol, 2, |idx, dx_chunk| {
            let ni = idx / c_in;
            let ic = idx % c_in;
            for id in 0..d_in {
                for ih in 0..h_in {
                    for iw in 0..w_in {
                        let mut acc = 0.0f64;
                        for oc in 0..c_out {
                            let dy_b = (ni * c_out + oc) * d_out * h_out * w_out;
                            let w_b = (oc * c_in + ic) * k_vol;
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
                        dx_chunk[(id * h_in + ih) * w_in + iw] = acc as f32;
                    }
                }
            }
        });

    // dW
    let dw_oc_len = c_in * k_vol;
    cpu.pool()
        .parallel_for_chunks_mut(&mut dws[..c_out * dw_oc_len], dw_oc_len, 1, |oc, dw_oc| {
            for ic in 0..c_in {
                let dw_ic = ic * k_vol;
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
                            dw_oc[dw_ic + (r0 * kh + r1) * kw + r2] = acc as f32;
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
    let ys = out.as_host_f32_mut()?;
    let out_hw = h_out * w_out;

    cpu.pool()
        .parallel_for_chunks_mut(&mut ys[..n * c_out * out_hw], out_hw, 2, |idx, y_chunk| {
            let ni = idx / c_out;
            let oc = idx % c_out;
            let bv = bs.map(|b| b[oc]).unwrap_or(0.0);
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
                    y_chunk[oh * w_out + ow] = acc as f32;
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
    let dxs = dx.as_host_f32_mut()?;
    let dws = dw.as_host_f32_mut()?;
    let in_hw = h_in * w_in;
    let k_hw = kh * kw;

    // dX (is forward Conv2d of dy with w!)
    cpu.pool()
        .parallel_for_chunks_mut(&mut dxs[..n * c_in * in_hw], in_hw, 2, |idx, dx_chunk| {
            let ni = idx / c_in;
            let ic = idx % c_in;
            for ih in 0..h_in {
                for iw in 0..w_in {
                    let mut acc = 0.0f64;
                    for oc in 0..c_out {
                        let dy_b = (ni * c_out + oc) * h_out * w_out;
                        let w_b = (ic * c_out + oc) * k_hw;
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
                    dx_chunk[ih * w_in + iw] = acc as f32;
                }
            }
        });

    // dW[ic, oc, r, s]
    cpu.pool()
        .parallel_for_chunks_mut(&mut dws[..c_in * c_out * k_hw], k_hw, 2, |idx, dw_chunk| {
            let ic = idx / c_out;
            let oc = idx % c_out;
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
                    dw_chunk[r * kw + s] = acc as f32;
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
    let ys = out.as_host_f32_mut()?;
    let out_hw = h_out * w_out;

    cpu.pool()
        .parallel_for_chunks_mut(&mut ys[..n * c_out * out_hw], out_hw, 2, |idx, y_chunk| {
            let ni = idx / c_out;
            let oc = idx % c_out;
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
                    y_chunk[oh * w_out + ow] = acc as f32;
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
