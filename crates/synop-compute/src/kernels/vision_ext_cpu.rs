//! Priority 3A Multi-Core CPU Kernels for Vision Extensions:
//! - `interpolate_2d` (`Nearest` & `Bilinear`, `align_corners`) Forward + Backward
//! - `pad_2d` (`Zero`, `Reflection`, `Replication`) Forward + Backward
//! - `dropout2d` (Spatial channel-wise Philox4x32 dropout — bit-exact CPU == GPU)

use synop_dtype::{Philox4x32, PhiloxKey};
use synop_hal::CpuDevice;

use crate::tensor::{ComputeResult, DenseTensor};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum InterpolateMode {
    Nearest = 0,
    Bilinear = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum PadMode {
    Zero = 0,
    Reflection = 1,
    Replication = 2,
}

#[inline]
fn bilinear_coord(o: usize, in_size: usize, out_size: usize, align_corners: bool) -> f32 {
    if align_corners {
        if out_size <= 1 {
            0.0
        } else {
            (o as f32) * ((in_size - 1) as f32) / ((out_size - 1) as f32)
        }
    } else {
        let scale = (in_size as f32) / (out_size as f32);
        ((o as f32 + 0.5) * scale - 0.5).clamp(0.0, (in_size - 1) as f32)
    }
}

pub fn cpu_interpolate_2d_fwd_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    mode: InterpolateMode,
    align_corners: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let od = out.dims();
    let (n, c, ih, iw) = (xd[0], xd[1], xd[2], xd[3]);
    let (oh, ow) = (od[2], od[3]);
    let xs = x.as_host_f32()?;
    let os = out.as_host_f32_mut()?;
    let out_hw = oh * ow;

    cpu.pool()
        .parallel_for_chunks_mut(&mut os[..n * c * out_hw], out_hw, 4, |nc, dst| {
            let in_b = nc * ih * iw;
            match mode {
                InterpolateMode::Nearest => {
                    for y in 0..oh {
                        let sy = ((y * ih) / oh).min(ih - 1);
                        for x_i in 0..ow {
                            let sx = ((x_i * iw) / ow).min(iw - 1);
                            dst[y * ow + x_i] = xs[in_b + sy * iw + sx];
                        }
                    }
                }
                InterpolateMode::Bilinear => {
                    for y in 0..oh {
                        let fy = bilinear_coord(y, ih, oh, align_corners);
                        let y0 = (fy.floor() as usize).min(ih - 1);
                        let y1 = (y0 + 1).min(ih - 1);
                        let wy = fy - y0 as f32;
                        for x_i in 0..ow {
                            let fx = bilinear_coord(x_i, iw, ow, align_corners);
                            let x0 = (fx.floor() as usize).min(iw - 1);
                            let x1 = (x0 + 1).min(iw - 1);
                            let wx = fx - x0 as f32;
                            let v00 = xs[in_b + y0 * iw + x0];
                            let v01 = xs[in_b + y0 * iw + x1];
                            let v10 = xs[in_b + y1 * iw + x0];
                            let v11 = xs[in_b + y1 * iw + x1];
                            let top = v00 * (1.0 - wx) + v01 * wx;
                            let bot = v10 * (1.0 - wx) + v11 * wx;
                            dst[y * ow + x_i] = top * (1.0 - wy) + bot * wy;
                        }
                    }
                }
            }
        });
    Ok(())
}

pub fn cpu_interpolate_2d_bwd_f32(
    cpu: &CpuDevice,
    dy: &DenseTensor,
    mode: InterpolateMode,
    align_corners: bool,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let od = dy.dims();
    let xd = dx.dims();
    let (n, c, ih, iw) = (xd[0], xd[1], xd[2], xd[3]);
    let (oh, ow) = (od[2], od[3]);
    let dys = dy.as_host_f32()?;
    let dxs = dx.as_host_f32_mut()?;
    let in_hw = ih * iw;
    let out_hw = oh * ow;

    cpu.pool()
        .parallel_for_chunks_mut(&mut dxs[..n * c * in_hw], in_hw, 4, |nc, dst| {
            dst.fill(0.0);
            let out_b = nc * out_hw;
            match mode {
                InterpolateMode::Nearest => {
                    for y in 0..oh {
                        let sy = ((y * ih) / oh).min(ih - 1);
                        for x_i in 0..ow {
                            let sx = ((x_i * iw) / ow).min(iw - 1);
                            dst[sy * iw + sx] += dys[out_b + y * ow + x_i];
                        }
                    }
                }
                InterpolateMode::Bilinear => {
                    for y in 0..oh {
                        let fy = bilinear_coord(y, ih, oh, align_corners);
                        let y0 = (fy.floor() as usize).min(ih - 1);
                        let y1 = (y0 + 1).min(ih - 1);
                        let wy = fy - y0 as f32;
                        for x_i in 0..ow {
                            let fx = bilinear_coord(x_i, iw, ow, align_corners);
                            let x0 = (fx.floor() as usize).min(iw - 1);
                            let x1 = (x0 + 1).min(iw - 1);
                            let wx = fx - x0 as f32;
                            let g = dys[out_b + y * ow + x_i];
                            dst[y0 * iw + x0] += g * (1.0 - wy) * (1.0 - wx);
                            dst[y0 * iw + x1] += g * (1.0 - wy) * wx;
                            dst[y1 * iw + x0] += g * wy * (1.0 - wx);
                            dst[y1 * iw + x1] += g * wy * wx;
                        }
                    }
                }
            }
        });
    Ok(())
}

#[inline]
fn map_pad_coord(c: i32, size: i32, mode: PadMode) -> Option<usize> {
    if c >= 0 && c < size {
        return Some(c as usize);
    }
    match mode {
        PadMode::Zero => None,
        PadMode::Replication => Some(c.clamp(0, size - 1) as usize),
        PadMode::Reflection => {
            if size <= 1 {
                return Some(0);
            }
            let mut r = c;
            while r < 0 || r >= size {
                if r < 0 {
                    r = -r;
                }
                if r >= size {
                    r = 2 * (size - 1) - r;
                }
            }
            Some(r as usize)
        }
    }
}

pub fn cpu_pad_2d_fwd_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    pad: [usize; 4], // [left, right, top, bottom]
    mode: PadMode,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let od = out.dims();
    let (n, c, ih, iw) = (xd[0], xd[1], xd[2], xd[3]);
    let (oh, ow) = (od[2], od[3]);
    let xs = x.as_host_f32()?;
    let os = out.as_host_f32_mut()?;
    let out_hw = oh * ow;
    cpu.pool()
        .parallel_for_chunks_mut(&mut os[..n * c * out_hw], out_hw, 4, |nc, dst| {
            let in_b = nc * ih * iw;
            for y in 0..oh {
                let sy = map_pad_coord(y as i32 - pad[2] as i32, ih as i32, mode);
                for x_i in 0..ow {
                    let sx = map_pad_coord(x_i as i32 - pad[0] as i32, iw as i32, mode);
                    dst[y * ow + x_i] = match (sy, sx) {
                        (Some(ry), Some(rx)) => xs[in_b + ry * iw + rx],
                        _ => 0.0,
                    };
                }
            }
        });
    Ok(())
}

pub fn cpu_pad_2d_bwd_f32(
    cpu: &CpuDevice,
    dy: &DenseTensor,
    pad: [usize; 4],
    mode: PadMode,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let od = dy.dims();
    let xd = dx.dims();
    let (n, c, ih, iw) = (xd[0], xd[1], xd[2], xd[3]);
    let (oh, ow) = (od[2], od[3]);
    let dys = dy.as_host_f32()?;
    let dxs = dx.as_host_f32_mut()?;
    let in_hw = ih * iw;
    let out_hw = oh * ow;
    cpu.pool()
        .parallel_for_chunks_mut(&mut dxs[..n * c * in_hw], in_hw, 4, |nc, dst| {
            dst.fill(0.0);
            let out_b = nc * out_hw;
            for y in 0..oh {
                let sy = map_pad_coord(y as i32 - pad[2] as i32, ih as i32, mode);
                for x_i in 0..ow {
                    let sx = map_pad_coord(x_i as i32 - pad[0] as i32, iw as i32, mode);
                    if let (Some(ry), Some(rx)) = (sy, sx) {
                        dst[ry * iw + rx] += dys[out_b + y * ow + x_i];
                    }
                }
            }
        });
    Ok(())
}

/// Spatial channel-wise Dropout2d (`[N, C, H, W]`) or per-sample DropPath (`spatial_group = C*H*W`).
/// Uses exact Philox4x32 lane `(group_idx >> 2, group_idx & 3)` matching CUDA bit-for-bit (`0.00e0`).
pub fn cpu_grouped_dropout_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    group_size: usize,
    p: f32,
    seed: u64,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xs = x.as_host_f32()?;
    let os = out.as_host_f32_mut()?;
    let scale = if p < 1.0 { 1.0 / (1.0 - p) } else { 0.0 };
    let key = PhiloxKey::from_u64(seed, 0xD20B_5DA7);
    let n_groups = xs.len() / group_size;
    cpu.pool()
        .parallel_for_chunks_mut(&mut os[..n_groups * group_size], group_size, 8, |g, dst| {
            let u = Philox4x32::sample_unit_f32(key, g as u64);
            let m = if u >= p { scale } else { 0.0 };
            let base = g * group_size;
            for i in 0..group_size {
                dst[i] = xs[base + i] * m;
            }
        });
    Ok(())
}
