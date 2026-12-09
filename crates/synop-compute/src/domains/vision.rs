//! L1 Vision Domain Ops (`torchvision` & `timm`: RoIAlign2D, GridSample2D, NMS, GIoU, Swin Windows).

#![allow(unused_imports)]
use core::f64::consts::PI;

use synop_dtype::{PhiloxKey, RngDomain, ScalarDType};
use synop_hal::{DeviceBuffer, DeviceKind, KernelArgs, KernelSpec, LaunchGrid};

use crate::rng::PhiloxSampler;
use crate::special_domain_ops::{istft, stft, SurrogateGradKind, WindowKind};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

/// Native CUDA NVRTC kernels for AELIF, RNN-T, RoIAlign2D, GridSample2D, 3DGS Rasterize, HashGrid.
use super::cuda_src::{
    is_cuda_ctx, log_add_exp_f64, parallel_for_ctx, parallel_for_range, tensor_dims, to_i64_dims,
    AUDIO_VISION_3D_CUDA_SRC,
};

// ============================================================================
// 3. torchvision / timm Vision Ops (RoIAlign, GridSample, NMS, GIoU, Swin Windows)
// ============================================================================

/// Exact `torchvision.ops.roi_align` forward (`feat: [N, C, H, W]`, `rois: [R, 5]`).
#[allow(clippy::too_many_arguments)]
pub fn roi_align_2d(
    ctx: &ComputeContext,
    feat: &DenseTensor,
    rois: &DenseTensor,
    pooled_h: usize,
    pooled_w: usize,
    spatial_scale: f32,
    sampling_ratio: i32,
    aligned: bool,
) -> ComputeResult<DenseTensor> {
    if feat.rank() != 4 || rois.rank() != 2 || rois.dims()[1] != 5 {
        return Err(ComputeError::InvalidArgument("roi_align_2d: expect feat [N,C,H,W] & rois [R,5]"));
    }
    let fd = feat.dims();
    let (_n, c, h, w) = (fd[0], fd[1], fd[2], fd[3]);
    let num_rois = rois.dims()[0];
    let out_shape = [num_rois as i64, c as i64, pooled_h as i64, pooled_w as i64];

    if is_cuda_ctx(ctx) {
        let out = DenseTensor::allocate(ctx, &out_shape, ScalarDType::F32)?;
        let kern = ctx.get_or_compile_source(
            "synop_roi_align_2d_f32",
            "synop_roi_align_2d_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 3] = [feat.buffer(), rois.buffer(), out.buffer()];
        let total = (num_rois * c * pooled_h * pooled_w).max(1);
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
                &bufs,
                &[
                    num_rois as u64,
                    c as u64,
                    h as u64,
                    w as u64,
                    pooled_h as u64,
                    pooled_w as u64,
                    spatial_scale.to_bits() as u64,
                    (sampling_ratio as i64) as u64,
                    u64::from(aligned),
                ],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok(out);
    }

    let fh = feat.to_vec::<f32>(ctx)?;
    let rh = rois.to_vec::<f32>(ctx)?;
    let mut out = vec![0.0f32; num_rois * c * pooled_h * pooled_w];
    let offset = if aligned { 0.5f32 } else { 0.0f32 };
    let out_ptr = out.as_mut_ptr() as usize;

    parallel_for_ctx(ctx, num_rois * c, 4, |rc0, rc1| {
        let dst = out_ptr as *mut f32;
        for rc in rc0..rc1 {
            let r = rc / c;
            let ch = rc % c;
            let b = rh[r * 5] as usize;
            let x1 = rh[r * 5 + 1] * spatial_scale - offset;
            let y1 = rh[r * 5 + 2] * spatial_scale - offset;
            let x2 = rh[r * 5 + 3] * spatial_scale - offset;
            let y2 = rh[r * 5 + 4] * spatial_scale - offset;
            let rw = if aligned { x2 - x1 } else { (x2 - x1).max(1.0) };
            let rh_sz = if aligned { y2 - y1 } else { (y2 - y1).max(1.0) };
            let bin_h = rh_sz / (pooled_h as f32);
            let bin_w = rw / (pooled_w as f32);
            let gh = if sampling_ratio > 0 {
                sampling_ratio as usize
            } else {
                (rh_sz / (pooled_h as f32)).ceil().max(1.0) as usize
            };
            let gw = if sampling_ratio > 0 {
                sampling_ratio as usize
            } else {
                (rw / (pooled_w as f32)).ceil().max(1.0) as usize
            };
            let count = (gh * gw) as f32;

            let plane = &fh[(b * c + ch) * h * w..(b * c + ch + 1) * h * w];
            for ph in 0..pooled_h {
                for pw in 0..pooled_w {
                    let mut acc = 0.0f32;
                    for iy in 0..gh {
                        let y = y1 + (ph as f32) * bin_h + ((iy as f32) + 0.5) * bin_h / (gh as f32);
                        for ix in 0..gw {
                            let x = x1 + (pw as f32) * bin_w + ((ix as f32) + 0.5) * bin_w / (gw as f32);
                            if y < -1.0 || y > h as f32 || x < -1.0 || x > w as f32 {
                                continue;
                            }
                            let mut yc = y.max(0.0);
                            let mut xc = x.max(0.0);
                            let mut yl = yc.floor() as usize;
                            let mut xl = xc.floor() as usize;
                            let yh = if yl >= h - 1 {
                                yl = h - 1;
                                yc = yl as f32;
                                yl
                            } else {
                                yl + 1
                            };
                            let xh = if xl >= w - 1 {
                                xl = w - 1;
                                xc = xl as f32;
                                xl
                            } else {
                                xl + 1
                            };
                            let ly = yc - (yl as f32);
                            let lx = xc - (xl as f32);
                            let hy = 1.0 - ly;
                            let hx = 1.0 - lx;
                            acc += hy * hx * plane[yl * w + xl]
                                + hy * lx * plane[yl * w + xh]
                                + ly * hx * plane[yh * w + xl]
                                + ly * lx * plane[yh * w + xh];
                        }
                    }
                    // SAFETY: disjoint `(r, ch)` planes.
                    unsafe {
                        *dst.add((rc * pooled_h + ph) * pooled_w + pw) = acc / count;
                    }
                }
            }
        }
    });
    DenseTensor::from_f32_slice(ctx, &out_shape, &out)
}

/// Padding mode for `grid_sample_2d` (`torch.nn.functional.grid_sample`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridPaddingMode {
    Zeros = 0,
    Border = 1,
    Reflection = 2,
}

#[inline]
fn reflect_coord(v: f32, low: f32, high: f32) -> f32 {
    let span = high - low;
    if span <= 0.0 {
        return low;
    }
    let two_span = 2.0 * span;
    let mut t = (v - low) % two_span;
    if t < 0.0 {
        t += two_span;
    }
    if t > span {
        t = two_span - t;
    }
    low + t
}

#[inline]
fn sample_plane_cpu(plane: &[f32], h: usize, w: usize, y: isize, x: isize, mode: GridPaddingMode) -> f32 {
    match mode {
        GridPaddingMode::Zeros => {
            if y < 0 || y >= h as isize || x < 0 || x >= w as isize {
                0.0
            } else {
                plane[(y as usize) * w + (x as usize)]
            }
        }
        GridPaddingMode::Border => {
            let yc = y.clamp(0, (h - 1) as isize) as usize;
            let xc = x.clamp(0, (w - 1) as isize) as usize;
            plane[yc * w + xc]
        }
        GridPaddingMode::Reflection => {
            let yc = (reflect_coord(y as f32, 0.0, (h - 1) as f32).round() as isize)
                .clamp(0, (h - 1) as isize) as usize;
            let xc = (reflect_coord(x as f32, 0.0, (w - 1) as f32).round() as isize)
                .clamp(0, (w - 1) as isize) as usize;
            plane[yc * w + xc]
        }
    }
}

/// Differentiable 2D spatial grid sampling (`F.grid_sample`, `input: [N,C,H,W]`, `grid: [N,Ho,Wo,2]`).
pub fn grid_sample_2d(
    ctx: &ComputeContext,
    input: &DenseTensor,
    grid: &DenseTensor,
    nearest: bool,
    pad_mode: GridPaddingMode,
    align_corners: bool,
) -> ComputeResult<DenseTensor> {
    if input.rank() != 4 || grid.rank() != 4 || grid.dims()[3] != 2 {
        return Err(ComputeError::InvalidArgument("grid_sample_2d: expect input [N,C,H,W] & grid [N,Ho,Wo,2]"));
    }
    let id = input.dims();
    let gd = grid.dims();
    if id[0] != gd[0] {
        return Err(ComputeError::InvalidArgument("grid_sample_2d: batch size mismatch"));
    }
    let (n, c, in_h, in_w) = (id[0], id[1], id[2], id[3]);
    let (out_h, out_w) = (gd[1], gd[2]);
    let out_shape = [n as i64, c as i64, out_h as i64, out_w as i64];

    if is_cuda_ctx(ctx) {
        let out = DenseTensor::allocate(ctx, &out_shape, ScalarDType::F32)?;
        let kern = ctx.get_or_compile_source(
            "synop_grid_sample_2d_f32",
            "synop_grid_sample_2d_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 3] = [input.buffer(), grid.buffer(), out.buffer()];
        let total = (n * c * out_h * out_w).max(1);
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
                &bufs,
                &[
                    n as u64,
                    c as u64,
                    in_h as u64,
                    in_w as u64,
                    out_h as u64,
                    out_w as u64,
                    u64::from(nearest),
                    pad_mode as u64,
                    u64::from(align_corners),
                ],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok(out);
    }

    let ih = input.to_vec::<f32>(ctx)?;
    let gh = grid.to_vec::<f32>(ctx)?;
    let mut out = vec![0.0f32; n * c * out_h * out_w];
    let out_ptr = out.as_mut_ptr() as usize;

    parallel_for_ctx(ctx, n * c, 4, |bc0, bc1| {
        let dst = out_ptr as *mut f32;
        for bc in bc0..bc1 {
            let b = bc / c;
            let plane = &ih[bc * in_h * in_w..(bc + 1) * in_h * in_w];
            for oh in 0..out_h {
                for ow in 0..out_w {
                    let g_off = ((b * out_h + oh) * out_w + ow) * 2;
                    let gx = gh[g_off];
                    let gy = gh[g_off + 1];
                    let (ix, iy) = if align_corners {
                        (
                            (gx + 1.0) * 0.5 * ((in_w - 1) as f32),
                            (gy + 1.0) * 0.5 * ((in_h - 1) as f32),
                        )
                    } else {
                        (
                            ((gx + 1.0) * (in_w as f32) - 1.0) * 0.5,
                            ((gy + 1.0) * (in_h as f32) - 1.0) * 0.5,
                        )
                    };
                    let dst_idx = (bc * out_h + oh) * out_w + ow;
                    let val = if nearest {
                        let x0 = (ix + 0.5).floor() as isize;
                        let y0 = (iy + 0.5).floor() as isize;
                        sample_plane_cpu(plane, in_h, in_w, y0, x0, pad_mode)
                    } else {
                        let x0 = ix.floor() as isize;
                        let y0 = iy.floor() as isize;
                        let wx1 = ix - (x0 as f32);
                        let wy1 = iy - (y0 as f32);
                        let wx0 = 1.0 - wx1;
                        let wy0 = 1.0 - wy1;
                        let v00 = sample_plane_cpu(plane, in_h, in_w, y0, x0, pad_mode);
                        let v01 = sample_plane_cpu(plane, in_h, in_w, y0, x0 + 1, pad_mode);
                        let v10 = sample_plane_cpu(plane, in_h, in_w, y0 + 1, x0, pad_mode);
                        let v11 = sample_plane_cpu(plane, in_h, in_w, y0 + 1, x0 + 1, pad_mode);
                        wy0 * (wx0 * v00 + wx1 * v01) + wy1 * (wx0 * v10 + wx1 * v11)
                    };
                    // SAFETY: disjoint `(b, ch)` planes.
                    unsafe {
                        *dst.add(dst_idx) = val;
                    }
                }
            }
        }
    });
    DenseTensor::from_f32_slice(ctx, &out_shape, &out)
}

/// Pairwise Intersection-over-Union (`torchvision.ops.box_iou`) for `[N, 4]` and `[M, 4]` xyxy boxes.
pub fn box_iou_matrix(boxes1: &[[f32; 4]], boxes2: &[[f32; 4]]) -> Vec<Vec<f32>> {
    let mut out = vec![vec![0.0f32; boxes2.len()]; boxes1.len()];
    for (i, a) in boxes1.iter().enumerate() {
        let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
        for (j, b) in boxes2.iter().enumerate() {
            let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
            let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
            let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
            let inter = iw * ih;
            let union = (area_a + area_b - inter).max(1e-9);
            out[i][j] = inter / union;
        }
    }
    out
}

/// Greedy Non-Maximum Suppression (`torchvision.ops.nms`).
pub fn nms_2d(boxes: &[[f32; 4]], scores: &[f32], iou_threshold: f32) -> Vec<usize> {
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_by(|&i, &j| scores[j].partial_cmp(&scores[i]).unwrap_or(core::cmp::Ordering::Equal));
    let mut suppressed = vec![false; boxes.len()];
    let mut keep = Vec::new();
    for idx_pos in 0..order.len() {
        let i = order[idx_pos];
        if suppressed[i] {
            continue;
        }
        keep.push(i);
        let a = boxes[i];
        let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
        for &j in &order[idx_pos + 1..] {
            if suppressed[j] {
                continue;
            }
            let b = boxes[j];
            let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
            let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
            let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
            let inter = iw * ih;
            let iou = inter / (area_a + area_b - inter).max(1e-9);
            if iou > iou_threshold {
                suppressed[j] = true;
            }
        }
    }
    keep
}

/// Generalized IoU loss (`torchvision.ops.generalized_box_iou_loss`) for paired xyxy boxes.
pub fn giou_loss_boxes(pred: &[[f32; 4]], target: &[[f32; 4]]) -> f32 {
    if pred.is_empty() || pred.len() != target.len() {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for (p, t) in pred.iter().zip(target.iter()) {
        let area_p = (p[2] - p[0]).max(0.0) * (p[3] - p[1]).max(0.0);
        let area_t = (t[2] - t[0]).max(0.0) * (t[3] - t[1]).max(0.0);
        let inter = (p[2].min(t[2]) - p[0].max(t[0])).max(0.0)
            * (p[3].min(t[3]) - p[1].max(t[1])).max(0.0);
        let union = (area_p + area_t - inter).max(1e-9);
        let iou = inter / union;
        let enc_w = (p[2].max(t[2]) - p[0].min(t[0])).max(0.0);
        let enc_h = (p[3].max(t[3]) - p[1].min(t[1])).max(0.0);
        let enc_area = (enc_w * enc_h).max(1e-9);
        let giou = iou - (enc_area - union) / enc_area;
        sum += 1.0 - giou;
    }
    sum / (pred.len() as f32)
}

/// Swin Transformer 2D window partition: `[B, H, W, C]` -> `[B * (H/Ws) * (W/Ws), Ws * Ws, C]`.
pub fn window_partition_2d(
    x: &[f32],
    b: usize,
    h: usize,
    w: usize,
    c: usize,
    ws: usize,
) -> ComputeResult<Vec<f32>> {
    if h % ws != 0 || w % ws != 0 {
        return Err(ComputeError::InvalidArgument("window_partition_2d: H and W must be divisible by window_size"));
    }
    let nh = h / ws;
    let nw = w / ws;
    let total_wins = b * nh * nw;
    let mut out = vec![0.0f32; x.len()];
    let out_ptr = out.as_mut_ptr() as usize;
    parallel_for_range(total_wins, 8, |w0, w1| {
        let dst_base = out_ptr as *mut f32;
        for win_idx in w0..w1 {
            let ww = win_idx % nw;
            let tmp = win_idx / nw;
            let wh = tmp % nh;
            let bi = tmp / nh;
            for dy in 0..ws {
                for dx in 0..ws {
                    let y = wh * ws + dy;
                    let x_pos = ww * ws + dx;
                    let src = ((bi * h + y) * w + x_pos) * c;
                    let dst = ((win_idx * ws + dy) * ws + dx) * c;
                    // SAFETY: disjoint window indices `win_idx in w0..w1`.
                    unsafe {
                        core::ptr::copy_nonoverlapping(x.as_ptr().add(src), dst_base.add(dst), c);
                    }
                }
            }
        }
    });
    Ok(out)
}

/// Inverse of [`window_partition_2d`]: `[B * (H/Ws) * (W/Ws), Ws * Ws, C]` -> `[B, H, W, C]`.
pub fn window_reverse_2d(
    windows: &[f32],
    b: usize,
    h: usize,
    w: usize,
    c: usize,
    ws: usize,
) -> ComputeResult<Vec<f32>> {
    if h % ws != 0 || w % ws != 0 {
        return Err(ComputeError::InvalidArgument("window_reverse_2d: H and W must be divisible by window_size"));
    }
    let nh = h / ws;
    let nw = w / ws;
    let total_wins = b * nh * nw;
    let mut out = vec![0.0f32; windows.len()];
    let out_ptr = out.as_mut_ptr() as usize;
    parallel_for_range(total_wins, 8, |w0, w1| {
        let dst_base = out_ptr as *mut f32;
        for win_idx in w0..w1 {
            let ww = win_idx % nw;
            let tmp = win_idx / nw;
            let wh = tmp % nh;
            let bi = tmp / nh;
            for dy in 0..ws {
                for dx in 0..ws {
                    let y = wh * ws + dy;
                    let x_pos = ww * ws + dx;
                    let src = ((win_idx * ws + dy) * ws + dx) * c;
                    let dst = ((bi * h + y) * w + x_pos) * c;
                    // SAFETY: disjoint `(bi, wh, ww)` spatial tiles.
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            windows.as_ptr().add(src),
                            dst_base.add(dst),
                            c,
                        );
                    }
                }
            }
        }
    });
    Ok(out)
}

/// 2D cyclic shift along `(H, W)` for Swin Shifted-Window Multi-Head Self-Attention (SW-MSA).
pub fn cyclic_shift_2d(
    x: &[f32],
    b: usize,
    h: usize,
    w: usize,
    c: usize,
    shift_h: isize,
    shift_w: isize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    let hi = h as isize;
    let wi = w as isize;
    let out_ptr = out.as_mut_ptr() as usize;
    parallel_for_range(b * h, 8, |bh0, bh1| {
        let dst_base = out_ptr as *mut f32;
        for bh in bh0..bh1 {
            let bi = bh / h;
            let y = bh % h;
            let ny = (((y as isize + shift_h) % hi + hi) % hi) as usize;
            for xp in 0..w {
                let nx = (((xp as isize + shift_w) % wi + wi) % wi) as usize;
                let src = ((bi * h + y) * w + xp) * c;
                let dst = ((bi * h + ny) * w + nx) * c;
                // SAFETY: bijection on `(bi, y) -> (bi, ny)`.
                unsafe {
                    core::ptr::copy_nonoverlapping(x.as_ptr().add(src), dst_base.add(dst), c);
                }
            }
        }
    });
    out
}

/// GPU/CPU device-resident Swin 2D window partition (`[B, H, W, C]` -> `[B*(H/Ws)*(W/Ws), Ws*Ws, C]`).
pub fn window_partition_2d_tensor(
    ctx: &ComputeContext,
    x: &DenseTensor,
    b: usize,
    h: usize,
    w: usize,
    c: usize,
    ws: usize,
) -> ComputeResult<DenseTensor> {
    if h % ws != 0 || w % ws != 0 {
        return Err(ComputeError::InvalidArgument(
            "window_partition_2d_tensor: H and W must be divisible by window_size",
        ));
    }
    let out_shape = [(b * (h / ws) * (w / ws)) as i64, (ws * ws) as i64, c as i64];
    if is_cuda_ctx(ctx) {
        let out = DenseTensor::allocate(ctx, &out_shape, ScalarDType::F32)?;
        let kern = ctx.get_or_compile_source(
            "synop_window_partition_2d_f32",
            "synop_window_partition_2d_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
        let total = (b * h * w * c).max(1);
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
                &bufs,
                &[b as u64, h as u64, w as u64, c as u64, ws as u64, 0u64],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok(out);
    }
    let vec = window_partition_2d(&x.to_vec::<f32>(ctx)?, b, h, w, c, ws)?;
    DenseTensor::from_f32_slice(ctx, &out_shape, &vec)
}

/// GPU/CPU device-resident Swin 2D window reverse (`[B*(H/Ws)*(W/Ws), Ws*Ws, C]` -> `[B, H, W, C]`).
pub fn window_reverse_2d_tensor(
    ctx: &ComputeContext,
    windows: &DenseTensor,
    b: usize,
    h: usize,
    w: usize,
    c: usize,
    ws: usize,
) -> ComputeResult<DenseTensor> {
    if h % ws != 0 || w % ws != 0 {
        return Err(ComputeError::InvalidArgument(
            "window_reverse_2d_tensor: H and W must be divisible by window_size",
        ));
    }
    let out_shape = [b as i64, h as i64, w as i64, c as i64];
    if is_cuda_ctx(ctx) {
        let out = DenseTensor::allocate(ctx, &out_shape, ScalarDType::F32)?;
        let kern = ctx.get_or_compile_source(
            "synop_window_partition_2d_f32",
            "synop_window_partition_2d_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 2] = [windows.buffer(), out.buffer()];
        let total = (b * h * w * c).max(1);
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
                &bufs,
                &[b as u64, h as u64, w as u64, c as u64, ws as u64, 1u64],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok(out);
    }
    let vec = window_reverse_2d(&windows.to_vec::<f32>(ctx)?, b, h, w, c, ws)?;
    DenseTensor::from_f32_slice(ctx, &out_shape, &vec)
}

/// GPU/CPU device-resident Swin 2D cyclic shift along `(H, W)` on `[B, H, W, C]`.
#[allow(clippy::too_many_arguments)]
pub fn cyclic_shift_2d_tensor(
    ctx: &ComputeContext,
    x: &DenseTensor,
    b: usize,
    h: usize,
    w: usize,
    c: usize,
    shift_h: isize,
    shift_w: isize,
) -> ComputeResult<DenseTensor> {
    let out_shape = [b as i64, h as i64, w as i64, c as i64];
    if is_cuda_ctx(ctx) {
        let out = DenseTensor::allocate(ctx, &out_shape, ScalarDType::F32)?;
        let kern = ctx.get_or_compile_source(
            "synop_cyclic_shift_2d_f32",
            "synop_cyclic_shift_2d_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
        let total = (b * h * w * c).max(1);
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
                &bufs,
                &[
                    b as u64,
                    h as u64,
                    w as u64,
                    c as u64,
                    (shift_h as i64) as u64,
                    (shift_w as i64) as u64,
                ],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok(out);
    }
    let vec = cyclic_shift_2d(&x.to_vec::<f32>(ctx)?, b, h, w, c, shift_h, shift_w);
    DenseTensor::from_f32_slice(ctx, &out_shape, &vec)
}

/// GPU/CPU device-resident pairwise Box IoU matrix (`boxes1: [N, 4]`, `boxes2: [M, 4]` -> `[N, M]`).
pub fn box_iou_matrix_tensor(
    ctx: &ComputeContext,
    boxes1: &DenseTensor,
    boxes2: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    if boxes1.rank() != 2 || boxes1.dims()[1] != 4 || boxes2.rank() != 2 || boxes2.dims()[1] != 4 {
        return Err(ComputeError::InvalidArgument(
            "box_iou_matrix_tensor: expect boxes1 [N,4] and boxes2 [M,4]",
        ));
    }
    let n = boxes1.dims()[0];
    let m = boxes2.dims()[0];
    let out_shape = [n as i64, m as i64];
    if is_cuda_ctx(ctx) {
        let out = DenseTensor::allocate(ctx, &out_shape, ScalarDType::F32)?;
        let kern = ctx.get_or_compile_source(
            "synop_box_iou_matrix_f32",
            "synop_box_iou_matrix_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 3] = [boxes1.buffer(), boxes2.buffer(), out.buffer()];
        let total = (n * m).max(1);
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
                &bufs,
                &[n as u64, m as u64],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok(out);
    }
    let b1 = boxes1.to_vec::<f32>(ctx)?;
    let b2 = boxes2.to_vec::<f32>(ctx)?;
    let mut out = vec![0.0f32; n * m];
    let out_ptr = out.as_mut_ptr() as usize;
    parallel_for_ctx(ctx, n, 16, |i0, i1| {
        let dst = out_ptr as *mut f32;
        for i in i0..i1 {
            let ax0 = b1[i * 4];
            let ay0 = b1[i * 4 + 1];
            let ax1 = b1[i * 4 + 2];
            let ay1 = b1[i * 4 + 3];
            let area_a = (ax1 - ax0).max(0.0) * (ay1 - ay0).max(0.0);
            for j in 0..m {
                let bx0 = b2[j * 4];
                let by0 = b2[j * 4 + 1];
                let bx1 = b2[j * 4 + 2];
                let by1 = b2[j * 4 + 3];
                let area_b = (bx1 - bx0).max(0.0) * (by1 - by0).max(0.0);
                let iw = (ax1.min(bx1) - ax0.max(bx0)).max(0.0);
                let ih = (ay1.min(by1) - ay0.max(by0)).max(0.0);
                let inter = iw * ih;
                let uni = (area_a + area_b - inter).max(1e-9);
                unsafe {
                    *dst.add(i * m + j) = inter / uni;
                }
            }
        }
    });
    DenseTensor::from_f32_slice(ctx, &out_shape, &out)
}

/// GPU/CPU NCHW spatial flip (`vertical = false` flips width, `vertical = true` flips height).
pub fn flip_nchw_tensor(
    ctx: &ComputeContext,
    x: &DenseTensor,
    vertical: bool,
) -> ComputeResult<DenseTensor> {
    if x.rank() != 4 {
        return Err(ComputeError::InvalidArgument("flip_nchw_tensor: expect 4D [N, C, H, W]"));
    }
    let d = x.dims();
    let (n, c, h, w) = (d[0], d[1], d[2], d[3]);
    let out_shape = [n as i64, c as i64, h as i64, w as i64];
    if is_cuda_ctx(ctx) {
        let out = DenseTensor::allocate(ctx, &out_shape, ScalarDType::F32)?;
        let kern = ctx.get_or_compile_source(
            "synop_flip_nchw_f32",
            "synop_flip_nchw_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
        let total = (n * c * h * w).max(1);
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
                &bufs,
                &[n as u64, c as u64, h as u64, w as u64, u64::from(vertical)],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok(out);
    }
    let xh = x.to_vec::<f32>(ctx)?;
    let mut out = vec![0.0f32; xh.len()];
    let out_ptr = out.as_mut_ptr() as usize;
    let hw = h * w;
    parallel_for_ctx(ctx, n * c, 4, |bc0, bc1| {
        let dst = out_ptr as *mut f32;
        for bc in bc0..bc1 {
            let base = bc * hw;
            for y in 0..h {
                let sy = if vertical { h - 1 - y } else { y };
                for xp in 0..w {
                    let sx = if vertical { xp } else { w - 1 - xp };
                    // SAFETY: disjoint `(b, c)` planes.
                    unsafe {
                        *dst.add(base + y * w + xp) = xh[base + sy * w + sx];
                    }
                }
            }
        }
    });
    DenseTensor::from_f32_slice(ctx, &out_shape, &out)
}

/// GPU/CPU NCHW channel-wise normalization `(x - mean[c]) / std[c]`.
pub fn normalize_nchw_tensor(
    ctx: &ComputeContext,
    x: &DenseTensor,
    mean: &[f32],
    std: &[f32],
) -> ComputeResult<DenseTensor> {
    if x.rank() != 4 {
        return Err(ComputeError::InvalidArgument("normalize_nchw_tensor: expect 4D [N, C, H, W]"));
    }
    let d = x.dims();
    let (n, c, h, w) = (d[0], d[1], d[2], d[3]);
    if mean.len() != c || std.len() != c {
        return Err(ComputeError::InvalidArgument("normalize_nchw_tensor: mean/std len != C"));
    }
    let inv_std: Vec<f32> = std.iter().map(|&s| 1.0 / s.max(1e-8)).collect();
    let out_shape = [n as i64, c as i64, h as i64, w as i64];
    let hw = h * w;
    if is_cuda_ctx(ctx) {
        let out = DenseTensor::allocate(ctx, &out_shape, ScalarDType::F32)?;
        let d_mean = DenseTensor::from_f32_slice(ctx, &[c as i64], mean)?;
        let d_inv = DenseTensor::from_f32_slice(ctx, &[c as i64], &inv_std)?;
        let kern = ctx.get_or_compile_source(
            "synop_normalize_nchw_f32",
            "synop_normalize_nchw_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 4] = [x.buffer(), d_mean.buffer(), d_inv.buffer(), out.buffer()];
        let total = (n * c * hw).max(1);
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
                &bufs,
                &[n as u64, c as u64, hw as u64],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok(out);
    }
    let xh = x.to_vec::<f32>(ctx)?;
    let mut out = vec![0.0f32; xh.len()];
    let out_ptr = out.as_mut_ptr() as usize;
    parallel_for_ctx(ctx, n * c, 4, |bc0, bc1| {
        let dst = out_ptr as *mut f32;
        for bc in bc0..bc1 {
            let ch = bc % c;
            let m = mean[ch];
            let inv = inv_std[ch];
            let base = bc * hw;
            for p in 0..hw {
                unsafe {
                    *dst.add(base + p) = (xh[base + p] - m) * inv;
                }
            }
        }
    });
    DenseTensor::from_f32_slice(ctx, &out_shape, &out)
}

