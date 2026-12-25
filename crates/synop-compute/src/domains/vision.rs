#![forbid(unsafe_code)]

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
use super::{parallel_chunks_mut_ctx, parallel_chunks_mut_scoped};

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
    ensure_contiguous!(ctx, feat, rois);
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
    let plane_out = pooled_h * pooled_w;
    let mut out = vec![0.0f32; num_rois * c * plane_out];
    let offset = if aligned { 0.5f32 } else { 0.0f32 };

    parallel_chunks_mut_ctx(ctx, &mut out, plane_out, 4, |rc, dst_plane| {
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
                dst_plane[ph * pooled_w + pw] = acc / count;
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
    let inp_c = input.contiguous(ctx)?;
    let grd_c = grid.contiguous(ctx)?;
    let io_dtype = inp_c.dtype();
    if io_dtype != ScalarDType::F32 || grd_c.dtype() != ScalarDType::F32 {
        let i32 = inp_c.cast(ctx, ScalarDType::F32)?;
        let g32 = grd_c.cast(ctx, ScalarDType::F32)?;
        return grid_sample_2d(ctx, &i32, &g32, nearest, pad_mode, align_corners)?.cast(ctx, io_dtype);
    }
    let id = inp_c.dims();
    let gd = grd_c.dims();
    if id[0] != gd[0] {
        return Err(ComputeError::InvalidArgument("grid_sample_2d: batch size mismatch"));
    }
    let (n, c, in_h, in_w) = (id[0], id[1], id[2], id[3]);
    let (out_h, out_w) = (gd[1], gd[2]);
    let out_shape = [n as i64, c as i64, out_h as i64, out_w as i64];

    if is_cuda_ctx(ctx) {
        let out = DenseTensor::allocate(ctx, &out_shape, ScalarDType::F32)?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let kern = ctx.get_or_compile_source(
            "synop_grid_sample_2d_f32",
            "synop_grid_sample_2d_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 3] = [inp_c.buffer(), grd_c.buffer(), out.buffer()];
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

    let ih = inp_c.to_vec::<f32>(ctx)?;
    let gh = grd_c.to_vec::<f32>(ctx)?;
    let plane_out = out_h * out_w;
    let mut out = vec![0.0f32; n * c * plane_out];

    parallel_chunks_mut_ctx(ctx, &mut out, plane_out, 4, |bc, dst_plane| {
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
                let val = if nearest {
                    let x0 = ix.round_ties_even() as isize;
                    let y0 = iy.round_ties_even() as isize;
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
                dst_plane[oh * out_w + ow] = val;
            }
        }
    });
    DenseTensor::from_f32_slice(ctx, &out_shape, &out)
}

#[inline]
fn map_coord_cpu(c: isize, size: usize, mode: GridPaddingMode) -> Option<usize> {
    match mode {
        GridPaddingMode::Zeros => {
            if c >= 0 && c < size as isize {
                Some(c as usize)
            } else {
                None
            }
        }
        GridPaddingMode::Border => Some(c.clamp(0, (size - 1) as isize) as usize),
        GridPaddingMode::Reflection => {
            let r = (reflect_coord(c as f32, 0.0, (size - 1) as f32).round() as isize)
                .clamp(0, (size - 1) as isize);
            Some(r as usize)
        }
    }
}

/// Backward pass for `grid_sample_2d` returning `(d_input, d_grid)`.
pub fn grid_sample_2d_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    input: &DenseTensor,
    grid: &DenseTensor,
    nearest: bool,
    pad_mode: GridPaddingMode,
    align_corners: bool,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    if input.rank() != 4 || grid.rank() != 4 || grad_out.rank() != 4 || grid.dims()[3] != 2 {
        return Err(ComputeError::InvalidArgument(
            "grid_sample_2d_bwd: expect grad_out [N,C,Ho,Wo], input [N,C,H,W], grid [N,Ho,Wo,2]",
        ));
    }
    let go_c = grad_out.contiguous(ctx)?;
    let inp_c = input.contiguous(ctx)?;
    let grd_c = grid.contiguous(ctx)?;
    let io_dtype = inp_c.dtype();
    if io_dtype != ScalarDType::F32 || grd_c.dtype() != ScalarDType::F32 || go_c.dtype() != ScalarDType::F32 {
        let g32 = go_c.cast(ctx, ScalarDType::F32)?;
        let i32 = inp_c.cast(ctx, ScalarDType::F32)?;
        let gr32 = grd_c.cast(ctx, ScalarDType::F32)?;
        let (di, dg) = grid_sample_2d_bwd(ctx, &g32, &i32, &gr32, nearest, pad_mode, align_corners)?;
        return Ok((di.cast(ctx, io_dtype)?, dg.cast(ctx, grd_c.dtype())?));
    }
    let id = inp_c.dims();
    let gd = grd_c.dims();
    let (n, c, in_h, in_w) = (id[0], id[1], id[2], id[3]);
    let (out_h, out_w) = (gd[1], gd[2]);
    let in_shape = [n as i64, c as i64, in_h as i64, in_w as i64];
    let grid_shape = [n as i64, out_h as i64, out_w as i64, 2i64];

    if is_cuda_ctx(ctx) {
        let d_input = DenseTensor::zeros(ctx, &in_shape, ScalarDType::F32)?;
        let d_grid = DenseTensor::allocate(ctx, &grid_shape, ScalarDType::F32)?;
        let total_sp = n * out_h * out_w;
        if total_sp == 0 {
            return Ok((d_input, d_grid));
        }
        let kern = ctx.get_or_compile_source(
            "synop_grid_sample_2d_bwd_f32",
            "synop_grid_sample_2d_bwd_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 5] = [
            go_c.buffer(),
            inp_c.buffer(),
            grd_c.buffer(),
            d_input.buffer(),
            d_grid.buffer(),
        ];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d((total_sp * 32).div_ceil(256) as u32, 256),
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
        return Ok((d_input, d_grid));
    }

    let goh = go_c.to_vec::<f32>(ctx)?;
    let ih = inp_c.to_vec::<f32>(ctx)?;
    let gh = grd_c.to_vec::<f32>(ctx)?;
    let mut din = vec![0.0f32; n * c * in_h * in_w];
    let mut dgrd = vec![0.0f32; n * out_h * out_w * 2];
    let plane_in = in_h * in_w;
    let plane_out = out_h * out_w;

    for b in 0..n {
        for oh in 0..out_h {
            for ow in 0..out_w {
                let sp = (b * out_h + oh) * out_w + ow;
                let gx = gh[sp * 2];
                let gy = gh[sp * 2 + 1];
                let (ix, iy, gix_m, giy_m) = if align_corners {
                    let mx = 0.5 * ((in_w - 1) as f32);
                    let my = 0.5 * ((in_h - 1) as f32);
                    ((gx + 1.0) * mx, (gy + 1.0) * my, mx, my)
                } else {
                    let mx = 0.5 * (in_w as f32);
                    let my = 0.5 * (in_h as f32);
                    (((gx + 1.0) * (in_w as f32) - 1.0) * 0.5, ((gy + 1.0) * (in_h as f32) - 1.0) * 0.5, mx, my)
                };
                if nearest {
                    let mx0 = map_coord_cpu(ix.round_ties_even() as isize, in_w, pad_mode);
                    let my0 = map_coord_cpu(iy.round_ties_even() as isize, in_h, pad_mode);
                    if let (Some(y0), Some(x0)) = (my0, mx0) {
                        for ch in 0..c {
                            let bc = b * c + ch;
                            let go = goh[bc * plane_out + oh * out_w + ow];
                            din[bc * plane_in + y0 * in_w + x0] += go;
                        }
                    }
                    continue;
                }
                let x0 = ix.floor() as isize;
                let y0 = iy.floor() as isize;
                let wx1 = ix - (x0 as f32);
                let wy1 = iy - (y0 as f32);
                let wx0 = 1.0 - wx1;
                let wy0 = 1.0 - wy1;
                let mx0 = map_coord_cpu(x0, in_w, pad_mode);
                let mx1 = map_coord_cpu(x0 + 1, in_w, pad_mode);
                let my0 = map_coord_cpu(y0, in_h, pad_mode);
                let my1 = map_coord_cpu(y0 + 1, in_h, pad_mode);
                let mut gix = 0.0f32;
                let mut giy = 0.0f32;
                for ch in 0..c {
                    let bc = b * c + ch;
                    let go = goh[bc * plane_out + oh * out_w + ow];
                    let in_base = bc * plane_in;
                    let mut v00 = 0.0f32;
                    let mut v01 = 0.0f32;
                    let mut v10 = 0.0f32;
                    let mut v11 = 0.0f32;
                    if let (Some(y), Some(x)) = (my0, mx0) {
                        let o = in_base + y * in_w + x;
                        v00 = ih[o];
                        din[o] += go * wy0 * wx0;
                    }
                    if let (Some(y), Some(x)) = (my0, mx1) {
                        let o = in_base + y * in_w + x;
                        v01 = ih[o];
                        din[o] += go * wy0 * wx1;
                    }
                    if let (Some(y), Some(x)) = (my1, mx0) {
                        let o = in_base + y * in_w + x;
                        v10 = ih[o];
                        din[o] += go * wy1 * wx0;
                    }
                    if let (Some(y), Some(x)) = (my1, mx1) {
                        let o = in_base + y * in_w + x;
                        v11 = ih[o];
                        din[o] += go * wy1 * wx1;
                    }
                    gix += go * (wy0 * (v01 - v00) + wy1 * (v11 - v10));
                    giy += go * (wx0 * (v10 - v00) + wx1 * (v11 - v01));
                }
                dgrd[sp * 2] = gix * gix_m;
                dgrd[sp * 2 + 1] = giy * giy_m;
            }
        }
    }
    Ok((
        DenseTensor::from_f32_slice(ctx, &in_shape, &din)?,
        DenseTensor::from_f32_slice(ctx, &grid_shape, &dgrd)?,
    ))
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
///
/// Boxes with non-finite (`NaN`/`±Inf`) scores are rejected before sorting, and remaining scores
/// are ordered via IEEE-754 total order (`f32::total_cmp`) so NaN inputs cannot violate sort
/// transitivity. Use [`try_nms_2d`] to return `Err(ComputeError::InvalidArgument)` on non-finite scores.
pub fn nms_2d(boxes: &[[f32; 4]], scores: &[f32], iou_threshold: f32) -> Vec<usize> {
    let n = boxes.len().min(scores.len());
    let mut order: Vec<usize> = (0..n).filter(|&i| scores[i].is_finite()).collect();
    order.sort_by(|&i, &j| scores[j].total_cmp(&scores[i]));
    let mut suppressed = vec![false; n];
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

/// Fallible variant of [`nms_2d`] that rejects non-finite scores or threshold with
/// `Err(ComputeError::InvalidArgument)` before sorting via `f32::total_cmp`.
pub fn try_nms_2d(boxes: &[[f32; 4]], scores: &[f32], iou_threshold: f32) -> ComputeResult<Vec<usize>> {
    if boxes.len() != scores.len() {
        return Err(ComputeError::InvalidArgument("nms_2d: boxes and scores length mismatch"));
    }
    if !iou_threshold.is_finite() {
        return Err(ComputeError::InvalidArgument("nms_2d: iou_threshold must be finite"));
    }
    if scores.iter().any(|s| !s.is_finite()) {
        return Err(ComputeError::InvalidArgument("nms_2d: scores contain non-finite value"));
    }
    Ok(nms_2d(boxes, scores, iou_threshold))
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
    _b: usize,
    h: usize,
    w: usize,
    c: usize,
    ws: usize,
) -> ComputeResult<Vec<f32>> {
    if ws == 0 || h % ws != 0 || w % ws != 0 {
        return Err(ComputeError::InvalidArgument("window_partition_2d: H and W must be divisible by window_size"));
    }
    let nh = h / ws;
    let nw = w / ws;
    let win_stride = ws * ws * c;
    let mut out = vec![0.0f32; x.len()];
    parallel_chunks_mut_scoped(&mut out, win_stride, 8, |win_idx, dst_win| {
        let ww = win_idx % nw;
        let tmp = win_idx / nw;
        let wh = tmp % nh;
        let bi = tmp / nh;
        for dy in 0..ws {
            for dx in 0..ws {
                let y = wh * ws + dy;
                let x_pos = ww * ws + dx;
                let src = ((bi * h + y) * w + x_pos) * c;
                let dst = (dy * ws + dx) * c;
                dst_win[dst..dst + c].copy_from_slice(&x[src..src + c]);
            }
        }
    });
    Ok(out)
}

/// Inverse of [`window_partition_2d`]: `[B * (H/Ws) * (W/Ws), Ws * Ws, C]` -> `[B, H, W, C]`.
pub fn window_reverse_2d(
    windows: &[f32],
    _b: usize,
    h: usize,
    w: usize,
    c: usize,
    ws: usize,
) -> ComputeResult<Vec<f32>> {
    if ws == 0 || h % ws != 0 || w % ws != 0 {
        return Err(ComputeError::InvalidArgument("window_reverse_2d: H and W must be divisible by window_size"));
    }
    let nh = h / ws;
    let nw = w / ws;
    let row_stride = w * c;
    let mut out = vec![0.0f32; windows.len()];
    parallel_chunks_mut_scoped(&mut out, row_stride, 8, |bh, dst_row| {
        let bi = bh / h;
        let y = bh % h;
        let wh = y / ws;
        let dy = y % ws;
        let tile_row_elems = ws * c;
        for ww in 0..nw {
            let win_idx = (bi * nh + wh) * nw + ww;
            let src = (win_idx * ws + dy) * tile_row_elems;
            let dst = ww * tile_row_elems;
            dst_row[dst..dst + tile_row_elems].copy_from_slice(&windows[src..src + tile_row_elems]);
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
    if b == 0 || h == 0 || w == 0 || c == 0 {
        return out;
    }
    let hi = h as isize;
    let wi = w as isize;
    let row_stride = w * c;
    parallel_chunks_mut_scoped(&mut out, row_stride, 8, |bh, dst_row| {
        let bi = bh / h;
        let ny = bh % h;
        let y = (((ny as isize - shift_h) % hi + hi) % hi) as usize;
        for xp in 0..w {
            let nx = (((xp as isize + shift_w) % wi + wi) % wi) as usize;
            let src = ((bi * h + y) * w + xp) * c;
            let dst = nx * c;
            dst_row[dst..dst + c].copy_from_slice(&x[src..src + c]);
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
    ensure_contiguous!(ctx, x);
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
    ensure_contiguous!(ctx, windows);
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
    ensure_contiguous!(ctx, x);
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
    ensure_contiguous!(ctx, boxes1, boxes2);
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
    parallel_chunks_mut_ctx(ctx, &mut out, m, 16, |i, dst_row| {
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
            dst_row[j] = inter / uni;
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
    ensure_contiguous!(ctx, x);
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
    let hw = h * w;
    parallel_chunks_mut_ctx(ctx, &mut out, hw, 4, |bc, dst_plane| {
        let base = bc * hw;
        for y in 0..h {
            let sy = if vertical { h - 1 - y } else { y };
            for xp in 0..w {
                let sx = if vertical { xp } else { w - 1 - xp };
                dst_plane[y * w + xp] = xh[base + sy * w + sx];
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
    ensure_contiguous!(ctx, x);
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
    parallel_chunks_mut_ctx(ctx, &mut out, hw, 4, |bc, dst_plane| {
        let ch = bc % c;
        let m = mean[ch];
        let inv = inv_std[ch];
        let base = bc * hw;
        for p in 0..hw {
            dst_plane[p] = (xh[base + p] - m) * inv;
        }
    });
    DenseTensor::from_f32_slice(ctx, &out_shape, &out)
}

