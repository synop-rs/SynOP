//! `torchvision.transforms.v2` & `timm` Parallel Vision Data Augmentation (`synop-vision::transforms`).
//!
//! GPU CUDA + CPU `parallel_for_ctx` accelerated image transforms on `[N, C, H, W]`:
//! - Spatial: `horizontal_flip_nchw`, `vertical_flip_nchw`, `random_horizontal_flip_nchw`,
//!   `random_vertical_flip_nchw`, `pad_nchw`, `center_crop_nchw`, `random_crop_nchw`,
//!   `random_resized_crop_nchw`
//! - Photometric: `color_jitter_nchw` (brightness / contrast / saturation / hue),
//!   `normalize_image_nchw`, `random_erasing_nchw`
//! - Batch Mixing: `mixup_cutmix_batch`
//! - Composable Pipeline: `VisionTransformOp` & `VisionPipeline` (`Compose`)

use synop_compute::{
    flip_nchw_tensor, normalize_nchw_tensor, parallel_for_ctx, ComputeContext, ComputeError,
    ComputeResult, DenseTensor, PhiloxSampler,
};
use synop_dtype::{PhiloxKey, RngDomain};

/// Border padding mode for [`VisionTransforms::pad_nchw`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PadMode {
    Constant(f32),
    Reflect,
    Edge,
}

/// Composable transform operation for [`VisionPipeline`].
#[derive(Debug, Clone)]
pub enum VisionTransformOp {
    HorizontalFlip,
    VerticalFlip,
    RandomHorizontalFlip { p: f32 },
    RandomVerticalFlip { p: f32 },
    Pad { pad_top: usize, pad_bottom: usize, pad_left: usize, pad_right: usize, mode: PadMode },
    CenterCrop { out_h: usize, out_w: usize },
    RandomCrop { out_h: usize, out_w: usize },
    RandomResizedCrop { out_h: usize, out_w: usize, scale_min: f32, scale_max: f32 },
    ColorJitter { brightness: f32, contrast: f32, saturation: f32, hue: f32 },
    RandomErasing { p: f32, scale_min: f32, scale_max: f32, value: f32 },
    Normalize { mean: Vec<f32>, std: Vec<f32> },
}

/// Composable `torchvision.transforms.v2.Compose` pipeline.
#[derive(Debug, Clone, Default)]
pub struct VisionPipeline {
    pub ops: Vec<VisionTransformOp>,
}

impl VisionPipeline {
    pub fn new(ops: Vec<VisionTransformOp>) -> Self {
        Self { ops }
    }

    pub fn push(mut self, op: VisionTransformOp) -> Self {
        self.ops.push(op);
        self
    }

    /// Applies all transforms in order with deterministic per-op Philox sub-seeds.
    pub fn apply(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        seed: u64,
    ) -> ComputeResult<DenseTensor> {
        let mut cur = x.clone();
        for (idx, op) in self.ops.iter().enumerate() {
            let sub_seed = seed.wrapping_add((idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            cur = match op {
                VisionTransformOp::HorizontalFlip => {
                    VisionTransforms::horizontal_flip_nchw(ctx, &cur)?
                }
                VisionTransformOp::VerticalFlip => {
                    VisionTransforms::vertical_flip_nchw(ctx, &cur)?
                }
                VisionTransformOp::RandomHorizontalFlip { p } => {
                    VisionTransforms::random_horizontal_flip_nchw(ctx, &cur, *p, sub_seed)?
                }
                VisionTransformOp::RandomVerticalFlip { p } => {
                    VisionTransforms::random_vertical_flip_nchw(ctx, &cur, *p, sub_seed)?
                }
                VisionTransformOp::Pad {
                    pad_top,
                    pad_bottom,
                    pad_left,
                    pad_right,
                    mode,
                } => VisionTransforms::pad_nchw(
                    ctx,
                    &cur,
                    *pad_top,
                    *pad_bottom,
                    *pad_left,
                    *pad_right,
                    *mode,
                )?,
                VisionTransformOp::CenterCrop { out_h, out_w } => {
                    VisionTransforms::center_crop_nchw(ctx, &cur, *out_h, *out_w)?
                }
                VisionTransformOp::RandomCrop { out_h, out_w } => {
                    VisionTransforms::random_crop_nchw(ctx, &cur, *out_h, *out_w, sub_seed)?
                }
                VisionTransformOp::RandomResizedCrop {
                    out_h,
                    out_w,
                    scale_min,
                    scale_max,
                } => VisionTransforms::random_resized_crop_nchw(
                    ctx,
                    &cur,
                    *out_h,
                    *out_w,
                    *scale_min,
                    *scale_max,
                    sub_seed,
                )?,
                VisionTransformOp::ColorJitter {
                    brightness,
                    contrast,
                    saturation,
                    hue,
                } => VisionTransforms::color_jitter_nchw(
                    ctx,
                    &cur,
                    *brightness,
                    *contrast,
                    *saturation,
                    *hue,
                    sub_seed,
                )?,
                VisionTransformOp::RandomErasing {
                    p,
                    scale_min,
                    scale_max,
                    value,
                } => VisionTransforms::random_erasing_nchw(
                    ctx,
                    &cur,
                    *p,
                    *scale_min,
                    *scale_max,
                    *value,
                    sub_seed,
                )?,
                VisionTransformOp::Normalize { mean, std } => {
                    VisionTransforms::normalize_image_nchw(ctx, &cur, mean, std)?
                }
            };
        }
        Ok(cur)
    }
}

/// Stateless `torchvision.transforms.v2` / `timm` image preprocessing & augmentation utilities.
pub struct VisionTransforms;

impl VisionTransforms {
    /// Deterministic horizontal flip along width axis (`[N, C, H, W]`), GPU CUDA + CPU parallel.
    pub fn horizontal_flip_nchw(
        ctx: &ComputeContext,
        x: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        flip_nchw_tensor(ctx, x, false)
    }

    /// Deterministic vertical flip along height axis (`[N, C, H, W]`), GPU CUDA + CPU parallel.
    pub fn vertical_flip_nchw(
        ctx: &ComputeContext,
        x: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        flip_nchw_tensor(ctx, x, true)
    }

    /// Per-sample Philox-seeded random horizontal flip (`[N, C, H, W]`, `p in [0, 1]`).
    pub fn random_horizontal_flip_nchw(
        ctx: &ComputeContext,
        x: &DenseTensor,
        p: f32,
        seed: u64,
    ) -> ComputeResult<DenseTensor> {
        Self::random_flip_impl(ctx, x, p, seed, false)
    }

    /// Per-sample Philox-seeded random vertical flip (`[N, C, H, W]`, `p in [0, 1]`).
    pub fn random_vertical_flip_nchw(
        ctx: &ComputeContext,
        x: &DenseTensor,
        p: f32,
        seed: u64,
    ) -> ComputeResult<DenseTensor> {
        Self::random_flip_impl(ctx, x, p, seed, true)
    }

    fn random_flip_impl(
        ctx: &ComputeContext,
        x: &DenseTensor,
        p: f32,
        seed: u64,
        vertical: bool,
    ) -> ComputeResult<DenseTensor> {
        if x.rank() != 4 {
            return Err(ComputeError::InvalidArgument("random_flip_nchw: expect 4D [N, C, H, W]"));
        }
        if p <= 0.0 {
            return Ok(x.clone());
        }
        if p >= 1.0 {
            return flip_nchw_tensor(ctx, x, vertical);
        }
        let d = x.dims();
        let (n, c, h, w) = (d[0], d[1], d[2], d[3]);
        let mut rng = PhiloxSampler::from_key(PhiloxKey::from_seed_domain(seed, RngDomain::DROPOUT));
        let flags: Vec<bool> = (0..n).map(|_| (rng.next_unit_f64() as f32) < p).collect();
        if flags.iter().all(|&f| f) {
            return flip_nchw_tensor(ctx, x, vertical);
        }
        if flags.iter().all(|&f| !f) {
            return Ok(x.clone());
        }
        let xh = x.to_vec::<f32>(ctx)?;
        let mut out = vec![0.0f32; xh.len()];
        let out_ptr = out.as_mut_ptr() as usize;
        let hw = h * w;
        parallel_for_ctx(ctx, n * c, 4, |bc0, bc1| {
            let dst = out_ptr as *mut f32;
            for bc in bc0..bc1 {
                let b = bc / c;
                let base = bc * hw;
                let do_flip = flags[b];
                for y in 0..h {
                    let sy = if do_flip && vertical { h - 1 - y } else { y };
                    for xp in 0..w {
                        let sx = if do_flip && !vertical { w - 1 - xp } else { xp };
                        unsafe {
                            *dst.add(base + y * w + xp) = xh[base + sy * w + sx];
                        }
                    }
                }
            }
        });
        DenseTensor::from_f32_slice(ctx, &[n as i64, c as i64, h as i64, w as i64], &out)
    }

    /// Spatial padding on `[N, C, H, W]` with `Constant`, `Reflect`, or `Edge` mode.
    #[allow(clippy::too_many_arguments)]
    pub fn pad_nchw(
        ctx: &ComputeContext,
        x: &DenseTensor,
        pad_top: usize,
        pad_bottom: usize,
        pad_left: usize,
        pad_right: usize,
        mode: PadMode,
    ) -> ComputeResult<DenseTensor> {
        if x.rank() != 4 {
            return Err(ComputeError::InvalidArgument("pad_nchw: expect 4D [N, C, H, W]"));
        }
        let d = x.dims();
        let (n, c, h, w) = (d[0], d[1], d[2], d[3]);
        let oh = h + pad_top + pad_bottom;
        let ow = w + pad_left + pad_right;
        let xh = x.to_vec::<f32>(ctx)?;
        let mut out = vec![0.0f32; n * c * oh * ow];
        let out_ptr = out.as_mut_ptr() as usize;
        let in_hw = h * w;
        let out_hw = oh * ow;

        let map_coord = |coord: isize, len: usize| -> Option<usize> {
            match mode {
                PadMode::Constant(_) => {
                    if coord < 0 || coord >= len as isize {
                        None
                    } else {
                        Some(coord as usize)
                    }
                }
                PadMode::Edge => Some(coord.clamp(0, (len - 1) as isize) as usize),
                PadMode::Reflect => {
                    if len <= 1 {
                        return Some(0);
                    }
                    let span = (len - 1) as isize;
                    let period = 2 * span;
                    let mut m = coord % period;
                    if m < 0 {
                        m += period;
                    }
                    if m > span {
                        m = period - m;
                    }
                    Some(m as usize)
                }
            }
        };
        let fill_val = match mode {
            PadMode::Constant(v) => v,
            _ => 0.0,
        };

        parallel_for_ctx(ctx, n * c, 4, |bc0, bc1| {
            let dst = out_ptr as *mut f32;
            for bc in bc0..bc1 {
                let in_base = bc * in_hw;
                let out_base = bc * out_hw;
                for y in 0..oh {
                    let sy = map_coord(y as isize - pad_top as isize, h);
                    for xp in 0..ow {
                        let sx = map_coord(xp as isize - pad_left as isize, w);
                        let v = match (sy, sx) {
                            (Some(iy), Some(ix)) => xh[in_base + iy * w + ix],
                            _ => fill_val,
                        };
                        unsafe {
                            *dst.add(out_base + y * ow + xp) = v;
                        }
                    }
                }
            }
        });
        DenseTensor::from_f32_slice(ctx, &[n as i64, c as i64, oh as i64, ow as i64], &out)
    }

    /// Center crop `[N, C, H, W]` -> `[N, C, out_h, out_w]`.
    pub fn center_crop_nchw(
        ctx: &ComputeContext,
        x: &DenseTensor,
        out_h: usize,
        out_w: usize,
    ) -> ComputeResult<DenseTensor> {
        if x.rank() != 4 {
            return Err(ComputeError::InvalidArgument("center_crop_nchw: expect 4D [N, C, H, W]"));
        }
        let d = x.dims();
        let (n, _c, h, w) = (d[0], d[1], d[2], d[3]);
        if out_h == 0 || out_w == 0 || out_h > h || out_w > w {
            return Err(ComputeError::InvalidArgument(
                "center_crop_nchw: crop dimensions must be in 1..=H/W",
            ));
        }
        let top = (h - out_h) / 2;
        let left = (w - out_w) / 2;
        let coords = vec![(top, left); n];
        Self::crop_with_coords(ctx, x, &coords, out_h, out_w)
    }

    /// Per-sample Philox-seeded random crop `[N, C, H, W]` -> `[N, C, out_h, out_w]`.
    pub fn random_crop_nchw(
        ctx: &ComputeContext,
        x: &DenseTensor,
        out_h: usize,
        out_w: usize,
        seed: u64,
    ) -> ComputeResult<DenseTensor> {
        if x.rank() != 4 {
            return Err(ComputeError::InvalidArgument("random_crop_nchw: expect 4D [N, C, H, W]"));
        }
        let d = x.dims();
        let (n, _c, h, w) = (d[0], d[1], d[2], d[3]);
        if out_h == 0 || out_w == 0 || out_h > h || out_w > w {
            return Err(ComputeError::InvalidArgument(
                "random_crop_nchw: crop dimensions must be in 1..=H/W",
            ));
        }
        let mut rng = PhiloxSampler::from_key(PhiloxKey::from_seed_domain(seed, RngDomain::DROPOUT));
        let max_y = h - out_h + 1;
        let max_x = w - out_w + 1;
        let coords: Vec<(usize, usize)> = (0..n)
            .map(|_| {
                let top = rng.next_bounded_u64(max_y as u64) as usize;
                let left = rng.next_bounded_u64(max_x as u64) as usize;
                (top, left)
            })
            .collect();
        Self::crop_with_coords(ctx, x, &coords, out_h, out_w)
    }

    fn crop_with_coords(
        ctx: &ComputeContext,
        x: &DenseTensor,
        coords: &[(usize, usize)],
        out_h: usize,
        out_w: usize,
    ) -> ComputeResult<DenseTensor> {
        let d = x.dims();
        let (n, c, h, w) = (d[0], d[1], d[2], d[3]);
        let xh = x.to_vec::<f32>(ctx)?;
        let mut out = vec![0.0f32; n * c * out_h * out_w];
        let out_ptr = out.as_mut_ptr() as usize;
        let in_hw = h * w;
        let out_hw = out_h * out_w;
        parallel_for_ctx(ctx, n * c, 4, |bc0, bc1| {
            let dst = out_ptr as *mut f32;
            for bc in bc0..bc1 {
                let b = bc / c;
                let (top, left) = coords[b];
                let in_base = bc * in_hw;
                let out_base = bc * out_hw;
                for y in 0..out_h {
                    let src_row = in_base + (top + y) * w + left;
                    let dst_row = out_base + y * out_w;
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            xh.as_ptr().add(src_row),
                            dst.add(dst_row),
                            out_w,
                        );
                    }
                }
            }
        });
        DenseTensor::from_f32_slice(ctx, &[n as i64, c as i64, out_h as i64, out_w as i64], &out)
    }

    /// `torchvision.transforms.v2.RandomResizedCrop` with bilinear interpolation on `[N, C, H, W]`.
    #[allow(clippy::too_many_arguments)]
    pub fn random_resized_crop_nchw(
        ctx: &ComputeContext,
        x: &DenseTensor,
        out_h: usize,
        out_w: usize,
        scale_min: f32,
        scale_max: f32,
        seed: u64,
    ) -> ComputeResult<DenseTensor> {
        if x.rank() != 4 || out_h == 0 || out_w == 0 {
            return Err(ComputeError::InvalidArgument(
                "random_resized_crop_nchw: expect 4D [N, C, H, W] and positive out_h/out_w",
            ));
        }
        let d = x.dims();
        let (n, c, h, w) = (d[0], d[1], d[2], d[3]);
        let s_lo = scale_min.clamp(0.05, 1.0);
        let s_hi = scale_max.clamp(s_lo, 1.0);
        let mut rng = PhiloxSampler::from_key(PhiloxKey::from_seed_domain(seed, RngDomain::DROPOUT));
        let boxes: Vec<(f32, f32, f32, f32)> = (0..n)
            .map(|_| {
                let area_scale = s_lo + (s_hi - s_lo) * (rng.next_unit_f64() as f32);
                let side = area_scale.sqrt();
                let ch = ((h as f32) * side).clamp(1.0, h as f32);
                let cw = ((w as f32) * side).clamp(1.0, w as f32);
                let y0 = ((h as f32) - ch).max(0.0) * (rng.next_unit_f64() as f32);
                let x0 = ((w as f32) - cw).max(0.0) * (rng.next_unit_f64() as f32);
                (y0, x0, ch, cw)
            })
            .collect();

        let xh = x.to_vec::<f32>(ctx)?;
        let mut out = vec![0.0f32; n * c * out_h * out_w];
        let out_ptr = out.as_mut_ptr() as usize;
        let in_hw = h * w;
        let out_hw = out_h * out_w;

        parallel_for_ctx(ctx, n * c, 4, |bc0, bc1| {
            let dst = out_ptr as *mut f32;
            for bc in bc0..bc1 {
                let b = bc / c;
                let (y0, x0, ch, cw) = boxes[b];
                let in_base = bc * in_hw;
                let out_base = bc * out_hw;
                for oy in 0..out_h {
                    let sy = (y0 + ((oy as f32) + 0.5) * ch / (out_h as f32) - 0.5)
                        .clamp(0.0, (h - 1) as f32);
                    let yl = sy.floor() as usize;
                    let yh = (yl + 1).min(h - 1);
                    let wy = sy - (yl as f32);
                    for ox in 0..out_w {
                        let sx = (x0 + ((ox as f32) + 0.5) * cw / (out_w as f32) - 0.5)
                            .clamp(0.0, (w - 1) as f32);
                        let xl = sx.floor() as usize;
                        let xh_i = (xl + 1).min(w - 1);
                        let wx = sx - (xl as f32);
                        let v00 = xh[in_base + yl * w + xl];
                        let v01 = xh[in_base + yl * w + xh_i];
                        let v10 = xh[in_base + yh * w + xl];
                        let v11 = xh[in_base + yh * w + xh_i];
                        let val = (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01)
                            + wy * ((1.0 - wx) * v10 + wx * v11);
                        unsafe {
                            *dst.add(out_base + oy * out_w + ox) = val;
                        }
                    }
                }
            }
        });
        DenseTensor::from_f32_slice(ctx, &[n as i64, c as i64, out_h as i64, out_w as i64], &out)
    }

    /// `torchvision.transforms.v2.ColorJitter` on `[N, 3, H, W]` images in `[0, 1]`.
    /// Factors: `brightness/contrast/saturation` in `[0, 1]` sample multiplier `[1-f, 1+f]`;
    /// `hue` in `[0, 0.5]` shifts hue angle in `[-hue, +hue]`.
    #[allow(clippy::too_many_arguments)]
    pub fn color_jitter_nchw(
        ctx: &ComputeContext,
        x: &DenseTensor,
        brightness: f32,
        contrast: f32,
        saturation: f32,
        hue: f32,
        seed: u64,
    ) -> ComputeResult<DenseTensor> {
        if x.rank() != 4 || x.dims()[1] != 3 {
            return Err(ComputeError::InvalidArgument(
                "color_jitter_nchw: expect 4D RGB tensor [N, 3, H, W]",
            ));
        }
        let d = x.dims();
        let (n, _c, h, w) = (d[0], d[1], d[2], d[3]);
        let hw = h * w;
        let mut rng = PhiloxSampler::from_key(PhiloxKey::from_seed_domain(seed, RngDomain::DROPOUT));
        let factors: Vec<(f32, f32, f32, f32)> = (0..n)
            .map(|_| {
                let bf = if brightness > 0.0 {
                    (1.0 - brightness).max(0.0) + 2.0 * brightness * (rng.next_unit_f64() as f32)
                } else {
                    1.0
                };
                let cf = if contrast > 0.0 {
                    (1.0 - contrast).max(0.0) + 2.0 * contrast * (rng.next_unit_f64() as f32)
                } else {
                    1.0
                };
                let sf = if saturation > 0.0 {
                    (1.0 - saturation).max(0.0) + 2.0 * saturation * (rng.next_unit_f64() as f32)
                } else {
                    1.0
                };
                let hf = if hue > 0.0 {
                    let hc = hue.clamp(0.0, 0.5);
                    -hc + 2.0 * hc * (rng.next_unit_f64() as f32)
                } else {
                    0.0
                };
                (bf, cf, sf, hf)
            })
            .collect();

        let xh = x.to_vec::<f32>(ctx)?;
        let mut out = vec![0.0f32; xh.len()];
        let out_ptr = out.as_mut_ptr() as usize;

        parallel_for_ctx(ctx, n, 1, |b0, b1| {
            let dst = out_ptr as *mut f32;
            for b in b0..b1 {
                let (bf, cf, sf, hf) = factors[b];
                let r_base = (b * 3) * hw;
                let g_base = (b * 3 + 1) * hw;
                let b_base = (b * 3 + 2) * hw;

                // Mean luma for contrast adjustment (matching torchvision BT.601 weights)
                let mut luma_sum = 0.0f64;
                for p in 0..hw {
                    let r = (xh[r_base + p] * bf).clamp(0.0, 1.0);
                    let g = (xh[g_base + p] * bf).clamp(0.0, 1.0);
                    let bl = (xh[b_base + p] * bf).clamp(0.0, 1.0);
                    luma_sum += (0.2989 * r + 0.5870 * g + 0.1140 * bl) as f64;
                }
                let mean_luma = (luma_sum / (hw.max(1) as f64)) as f32;

                for p in 0..hw {
                    // 1. Brightness
                    let mut r = (xh[r_base + p] * bf).clamp(0.0, 1.0);
                    let mut g = (xh[g_base + p] * bf).clamp(0.0, 1.0);
                    let mut bl = (xh[b_base + p] * bf).clamp(0.0, 1.0);
                    // 2. Contrast
                    r = (mean_luma + cf * (r - mean_luma)).clamp(0.0, 1.0);
                    g = (mean_luma + cf * (g - mean_luma)).clamp(0.0, 1.0);
                    bl = (mean_luma + cf * (bl - mean_luma)).clamp(0.0, 1.0);
                    // 3. Saturation
                    let gray = 0.2989 * r + 0.5870 * g + 0.1140 * bl;
                    r = (gray + sf * (r - gray)).clamp(0.0, 1.0);
                    g = (gray + sf * (g - gray)).clamp(0.0, 1.0);
                    bl = (gray + sf * (bl - gray)).clamp(0.0, 1.0);
                    // 4. Hue shift via exact RGB <-> HSV
                    if hf.abs() > 1e-7 {
                        let (mut hh, ss, vv) = rgb_to_hsv(r, g, bl);
                        hh = (hh + hf).rem_euclid(1.0);
                        let (nr, ng, nb) = hsv_to_rgb(hh, ss, vv);
                        r = nr.clamp(0.0, 1.0);
                        g = ng.clamp(0.0, 1.0);
                        bl = nb.clamp(0.0, 1.0);
                    }
                    unsafe {
                        *dst.add(r_base + p) = r;
                        *dst.add(g_base + p) = g;
                        *dst.add(b_base + p) = bl;
                    }
                }
            }
        });
        DenseTensor::from_f32_slice(ctx, &[n as i64, 3, h as i64, w as i64], &out)
    }

    /// `timm` / `torchvision.transforms.v2.RandomErasing` (Cutout) on `[N, C, H, W]`.
    #[allow(clippy::too_many_arguments)]
    pub fn random_erasing_nchw(
        ctx: &ComputeContext,
        x: &DenseTensor,
        p: f32,
        scale_min: f32,
        scale_max: f32,
        value: f32,
        seed: u64,
    ) -> ComputeResult<DenseTensor> {
        if x.rank() != 4 {
            return Err(ComputeError::InvalidArgument(
                "random_erasing_nchw: expect 4D [N, C, H, W]",
            ));
        }
        let d = x.dims();
        let (n, c, h, w) = (d[0], d[1], d[2], d[3]);
        let s_lo = scale_min.clamp(0.01, 0.9);
        let s_hi = scale_max.clamp(s_lo, 0.95);
        let mut rng = PhiloxSampler::from_key(PhiloxKey::from_seed_domain(seed, RngDomain::DROPOUT));
        let rects: Vec<Option<(usize, usize, usize, usize)>> = (0..n)
            .map(|_| {
                if (rng.next_unit_f64() as f32) >= p {
                    return None;
                }
                let area_frac = s_lo + (s_hi - s_lo) * (rng.next_unit_f64() as f32);
                let side = area_frac.sqrt();
                let eh = ((h as f32) * side).round().clamp(1.0, h as f32) as usize;
                let ew = ((w as f32) * side).round().clamp(1.0, w as f32) as usize;
                let y0 = rng.next_bounded_u64((h - eh + 1) as u64) as usize;
                let x0 = rng.next_bounded_u64((w - ew + 1) as u64) as usize;
                Some((y0, y0 + eh, x0, x0 + ew))
            })
            .collect();

        let xh = x.to_vec::<f32>(ctx)?;
        let mut out = xh.clone();
        let out_ptr = out.as_mut_ptr() as usize;
        let hw = h * w;
        parallel_for_ctx(ctx, n * c, 4, |bc0, bc1| {
            let dst = out_ptr as *mut f32;
            for bc in bc0..bc1 {
                let b = bc / c;
                if let Some((y0, y1, x0, x1)) = rects[b] {
                    let base = bc * hw;
                    for y in y0..y1 {
                        for xp in x0..x1 {
                            unsafe {
                                *dst.add(base + y * w + xp) = value;
                            }
                        }
                    }
                }
            }
        });
        DenseTensor::from_f32_slice(ctx, &[n as i64, c as i64, h as i64, w as i64], &out)
    }

    /// Channel-wise ImageNet normalization on `[N, C, H, W]` (GPU CUDA + CPU `parallel_for_ctx`).
    pub fn normalize_image_nchw(
        ctx: &ComputeContext,
        x: &DenseTensor,
        mean: &[f32],
        std: &[f32],
    ) -> ComputeResult<DenseTensor> {
        normalize_nchw_tensor(ctx, x, mean, std)
    }

    /// Deterministic Philox-seeded Mixup / CutMix (`timm.data.Mixup`) on `[N, C, H, W]` + soft labels `[N, num_classes]`.
    /// Returns `(mixed_images, mixed_soft_labels, effective_lambda)`.
    pub fn mixup_cutmix_batch(
        ctx: &ComputeContext,
        images: &DenseTensor,
        labels: &[usize],
        num_classes: usize,
        use_cutmix: bool,
        seed: u64,
    ) -> ComputeResult<(DenseTensor, DenseTensor, f32)> {
        let d = images.dims();
        let (n, c, h, w) = (d[0], d[1], d[2], d[3]);
        if labels.len() != n {
            return Err(ComputeError::InvalidArgument("mixup_cutmix_batch: labels len != batch"));
        }
        let mut rng = PhiloxSampler::from_key(PhiloxKey::from_seed_domain(seed, RngDomain::DROPOUT));
        let lam_raw = (0.2 + 0.6 * rng.next_unit_f64()) as f32;
        let ih = images.to_vec::<f32>(ctx)?;
        let mut out_img = ih.clone();
        let out_ptr = out_img.as_mut_ptr() as usize;
        let hw = h * w;

        let eff_lam = if use_cutmix {
            let cut_rat = (1.0 - lam_raw).sqrt();
            let cw = ((w as f32) * cut_rat).round().max(1.0) as usize;
            let ch_sz = ((h as f32) * cut_rat).round().max(1.0) as usize;
            let cx = rng.next_bounded_u64(w as u64) as usize;
            let cy = rng.next_bounded_u64(h as u64) as usize;
            let x1 = cx.saturating_sub(cw / 2);
            let y1 = cy.saturating_sub(ch_sz / 2);
            let x2 = (x1 + cw).min(w);
            let y2 = (y1 + ch_sz).min(h);
            parallel_for_ctx(ctx, n * c, 4, |bc0, bc1| {
                let dst = out_ptr as *mut f32;
                for bc in bc0..bc1 {
                    let b = bc / c;
                    let ch = bc % c;
                    let partner = (b + 1) % n;
                    let b_base = bc * hw;
                    let p_base = (partner * c + ch) * hw;
                    for y in y1..y2 {
                        for xp in x1..x2 {
                            unsafe {
                                *dst.add(b_base + y * w + xp) = ih[p_base + y * w + xp];
                            }
                        }
                    }
                }
            });
            1.0 - (((x2 - x1) * (y2 - y1)) as f32) / ((h * w) as f32)
        } else {
            parallel_for_ctx(ctx, n * c, 4, |bc0, bc1| {
                let dst = out_ptr as *mut f32;
                for bc in bc0..bc1 {
                    let b = bc / c;
                    let ch = bc % c;
                    let partner = (b + 1) % n;
                    let b1 = bc * hw;
                    let b2 = (partner * c + ch) * hw;
                    for p in 0..hw {
                        unsafe {
                            *dst.add(b1 + p) = lam_raw * ih[b1 + p] + (1.0 - lam_raw) * ih[b2 + p];
                        }
                    }
                }
            });
            lam_raw
        };

        let mut soft = vec![0.0f32; n * num_classes];
        for b in 0..n {
            let partner = (b + 1) % n;
            soft[b * num_classes + labels[b].min(num_classes - 1)] += eff_lam;
            soft[b * num_classes + labels[partner].min(num_classes - 1)] += 1.0 - eff_lam;
        }
        Ok((
            DenseTensor::from_f32_slice(ctx, &[n as i64, c as i64, h as i64, w as i64], &out_img)?,
            DenseTensor::from_f32_slice(ctx, &[n as i64, num_classes as i64], &soft)?,
            eff_lam,
        ))
    }
}

#[inline]
fn rgb_to_hsv(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let delta = max_c - min_c;
    let h = if delta < 1e-7 {
        0.0
    } else if (max_c - r).abs() < 1e-7 {
        ((g - b) / delta).rem_euclid(6.0) / 6.0
    } else if (max_c - g).abs() < 1e-7 {
        (((b - r) / delta) + 2.0) / 6.0
    } else {
        (((r - g) / delta) + 4.0) / 6.0
    };
    let s = if max_c < 1e-7 { 0.0 } else { delta / max_c };
    (h, s, max_c)
}

#[inline]
fn hsv_to_rgb(h: f32, s: f32, v: f32) -> (f32, f32, f32) {
    if s < 1e-7 {
        return (v, v, v);
    }
    let h6 = h * 6.0;
    let sector = h6.floor() as i32;
    let f = h6 - (sector as f32);
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    match sector.rem_euclid(6) {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    }
}
