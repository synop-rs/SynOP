#![forbid(unsafe_code)]

//! L1 3D & Neural Rendering Domain Ops (3DGS EWA/Rasterizer, Instant-NGP HashGrid, NeRF Volume Render).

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
use super::{
    parallel_2_bands_mut_scoped, parallel_2_chunks_mut_ctx, parallel_4_chunks_mut_scoped,
    parallel_chunks_mut_ctx,
};

// ============================================================================
// 4. 3D Gaussian Splatting (3DGS) & Instant-NGP Multi-Resolution HashGrid
// ============================================================================

/// Pinhole camera model for 3DGS & NeRF rendering.
#[derive(Debug, Clone, Copy)]
pub struct CameraIntrinsics {
    pub width: usize,
    pub height: usize,
    pub fx: f32,
    pub fy: f32,
    pub cx: f32,
    pub cy: f32,
    pub view_r: [f32; 9],
    pub view_t: [f32; 3],
}

impl CameraIntrinsics {
    pub fn identity(width: usize, height: usize, focal: f32) -> Self {
        Self {
            width,
            height,
            fx: focal,
            fy: focal,
            cx: (width as f32) * 0.5,
            cy: (height as f32) * 0.5,
            view_r: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            view_t: [0.0, 0.0, 0.0],
        }
    }
}

/// Depth-sorted 2D projected splat set ready for front-to-back rasterization.
#[derive(Debug, Clone)]
pub struct ProjectedSplatSet {
    pub indices: Vec<usize>,
    pub means2d: Vec<f32>,
    pub conics: Vec<f32>,
    pub colors: Vec<f32>,
    pub opacities: Vec<f32>,
    pub depths: Vec<f32>,
}

/// Projects 3D Gaussians `(means, log_scales, quats, sh_dc, opacity_logits)` to depth-sorted 2D splats
/// using EWA perspective covariance projection `Sigma_2D = J W Sigma_3D W^T J^T + 0.3 I` and SH-0 RGB.
///
/// Non-finite depths or degenerate covariances are safely skipped, and depths are sorted with IEEE-754
/// total order (`f32::total_cmp`) so NaN hazards cannot panic or violate strict weak ordering.
/// Use [`try_gaussian_3d_project_splats`] to reject non-finite inputs with `Err(ComputeError::InvalidArgument)`.
pub fn gaussian_3d_project_splats(
    means3d: &[f32],
    log_scales: &[f32],
    quats_wxyz: &[f32],
    sh_dc: &[f32],
    opacity_logits: &[f32],
    cam: &CameraIntrinsics,
) -> ProjectedSplatSet {
    project_splats_inner(means3d, log_scales, quats_wxyz, sh_dc, opacity_logits, cam, false)
        .expect("infallible splat projection never returns Err")
}

/// Fallible variant of [`gaussian_3d_project_splats`] that validates all projected depths and
/// inputs are finite (returning `Err(ComputeError::InvalidArgument)` on `NaN`/`Inf`) before sorting
/// with `f32::total_cmp`.
pub fn try_gaussian_3d_project_splats(
    means3d: &[f32],
    log_scales: &[f32],
    quats_wxyz: &[f32],
    sh_dc: &[f32],
    opacity_logits: &[f32],
    cam: &CameraIntrinsics,
) -> ComputeResult<ProjectedSplatSet> {
    let n = opacity_logits.len();
    if means3d.len() != n * 3
        || log_scales.len() != n * 3
        || quats_wxyz.len() != n * 4
        || sh_dc.len() != n * 3
    {
        return Err(ComputeError::InvalidArgument(
            "gaussian_3d_project_splats: input slice length mismatch",
        ));
    }
    project_splats_inner(means3d, log_scales, quats_wxyz, sh_dc, opacity_logits, cam, true)
}

fn project_splats_inner(
    means3d: &[f32],
    log_scales: &[f32],
    quats_wxyz: &[f32],
    sh_dc: &[f32],
    opacity_logits: &[f32],
    cam: &CameraIntrinsics,
    strict_finite: bool,
) -> ComputeResult<ProjectedSplatSet> {
    let n = opacity_logits.len();
    const SH_C0: f32 = 0.282_094_8;
    type ProjectedSplatItem = (f32, usize, [f32; 2], [f32; 3], [f32; 3], f32);
    let mut items: Vec<ProjectedSplatItem> = Vec::with_capacity(n);

    for i in 0..n {
        let (px, py, pz) = (means3d[i * 3], means3d[i * 3 + 1], means3d[i * 3 + 2]);
        let r = &cam.view_r;
        let tx = r[0] * px + r[1] * py + r[2] * pz + cam.view_t[0];
        let ty = r[3] * px + r[4] * py + r[5] * pz + cam.view_t[1];
        let tz = r[6] * px + r[7] * py + r[8] * pz + cam.view_t[2];
        if !tz.is_finite() {
            if strict_finite {
                return Err(ComputeError::InvalidArgument(
                    "gaussian_3d_project_splats: non-finite projected depth",
                ));
            }
            continue;
        }
        if tz <= 0.1 {
            continue;
        }

        let (qw, qx, qy, qz) = (
            quats_wxyz[i * 4],
            quats_wxyz[i * 4 + 1],
            quats_wxyz[i * 4 + 2],
            quats_wxyz[i * 4 + 3],
        );
        let qn = (qw * qw + qx * qx + qy * qy + qz * qz).sqrt().max(1e-9);
        let (w, x, y, z) = (qw / qn, qx / qn, qy / qn, qz / qn);
        let rq = [
            1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y),
            2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
            2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y),
        ];

        let sx = log_scales[i * 3].clamp(-10.0, 5.0).exp();
        let sy = log_scales[i * 3 + 1].clamp(-10.0, 5.0).exp();
        let sz = log_scales[i * 3 + 2].clamp(-10.0, 5.0).exp();
        let m = [
            rq[0] * sx, rq[1] * sy, rq[2] * sz,
            rq[3] * sx, rq[4] * sy, rq[5] * sz,
            rq[6] * sx, rq[7] * sy, rq[8] * sz,
        ];
        let mut s3 = [0.0f32; 9];
        for row in 0..3 {
            for col in 0..3 {
                s3[row * 3 + col] = m[row * 3] * m[col * 3]
                    + m[row * 3 + 1] * m[col * 3 + 1]
                    + m[row * 3 + 2] * m[col * 3 + 2];
            }
        }

        let inv_z = 1.0 / tz;
        let inv_z2 = inv_z * inv_z;
        let j0 = [cam.fx * inv_z, 0.0, -cam.fx * tx * inv_z2];
        let j1 = [0.0, cam.fy * inv_z, -cam.fy * ty * inv_z2];
        let mut t23 = [[0.0f32; 3]; 2];
        for col in 0..3 {
            t23[0][col] = j0[0] * r[col] + j0[1] * r[3 + col] + j0[2] * r[6 + col];
            t23[1][col] = j1[0] * r[col] + j1[1] * r[3 + col] + j1[2] * r[6 + col];
        }

        let mut ts = [[0.0f32; 3]; 2];
        for row in 0..2 {
            for col in 0..3 {
                ts[row][col] = t23[row][0] * s3[col] + t23[row][1] * s3[3 + col] + t23[row][2] * s3[6 + col];
            }
        }
        let cov_a = ts[0][0] * t23[0][0] + ts[0][1] * t23[0][1] + ts[0][2] * t23[0][2] + 0.3;
        let cov_b = ts[0][0] * t23[1][0] + ts[0][1] * t23[1][1] + ts[0][2] * t23[1][2];
        let cov_c = ts[1][0] * t23[1][0] + ts[1][1] * t23[1][1] + ts[1][2] * t23[1][2] + 0.3;
        let det = cov_a * cov_c - cov_b * cov_b;
        if !det.is_finite() {
            if strict_finite {
                return Err(ComputeError::InvalidArgument(
                    "gaussian_3d_project_splats: non-finite 2D covariance determinant",
                ));
            }
            continue;
        }
        if det <= 1e-8 {
            continue;
        }
        let inv_det = 1.0 / det;
        let conic = [cov_c * inv_det, -cov_b * inv_det, cov_a * inv_det];

        let u = cam.fx * tx * inv_z + cam.cx;
        let v = cam.fy * ty * inv_z + cam.cy;
        let rgb = [
            (sh_dc[i * 3] * SH_C0 + 0.5).clamp(0.0, 1.0),
            (sh_dc[i * 3 + 1] * SH_C0 + 0.5).clamp(0.0, 1.0),
            (sh_dc[i * 3 + 2] * SH_C0 + 0.5).clamp(0.0, 1.0),
        ];
        let op = 1.0 / (1.0 + (-opacity_logits[i]).exp());
        if !u.is_finite() || !v.is_finite() || !op.is_finite() {
            if strict_finite {
                return Err(ComputeError::InvalidArgument(
                    "gaussian_3d_project_splats: non-finite projected screen coordinate or opacity",
                ));
            }
            continue;
        }
        items.push((tz, i, [u, v], conic, rgb, op));
    }

    items.sort_by(|a, b| a.0.total_cmp(&b.0));

    let k = items.len();
    let mut indices = Vec::with_capacity(k);
    let mut means2d = Vec::with_capacity(k * 2);
    let mut conics = Vec::with_capacity(k * 3);
    let mut colors = Vec::with_capacity(k * 3);
    let mut opacities = Vec::with_capacity(k);
    let mut depths = Vec::with_capacity(k);
    for (z, idx, m2, cn, rgb, op) in items {
        indices.push(idx);
        means2d.extend_from_slice(&m2);
        conics.extend_from_slice(&cn);
        colors.extend_from_slice(&rgb);
        opacities.push(op);
        depths.push(z);
    }
    Ok(ProjectedSplatSet {
        indices,
        means2d,
        conics,
        colors,
        opacities,
        depths,
    })
}

/// 3DGS front-to-back alpha-compositing rasterizer forward (`[H, W, 3]` image + `[H, W]` transmittance).
#[allow(clippy::too_many_arguments)]
pub fn gaussian_splat_rasterize_fwd(
    ctx: &ComputeContext,
    means2d: &DenseTensor,
    conics: &DenseTensor,
    colors: &DenseTensor,
    opacities: &DenseTensor,
    bg_rgb: [f32; 3],
    height: usize,
    width: usize,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, means2d, conics, colors, opacities);
    let num_splats = opacities.numel();
    let img_shape = [height as i64, width as i64, 3];
    let tr_shape = [height as i64, width as i64];

    if is_cuda_ctx(ctx) {
        let out_img = DenseTensor::allocate(ctx, &img_shape, ScalarDType::F32)?;
        let out_tr = DenseTensor::allocate(ctx, &tr_shape, ScalarDType::F32)?;
        let d_bg = DenseTensor::from_f32_slice(ctx, &[3], &bg_rgb)?;
        let kern = ctx.get_or_compile_source(
            "synop_gaussian_splat_rasterize_fwd_f32",
            "synop_gaussian_splat_rasterize_fwd_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 7] = [
            means2d.buffer(),
            conics.buffer(),
            colors.buffer(),
            opacities.buffer(),
            d_bg.buffer(),
            out_img.buffer(),
            out_tr.buffer(),
        ];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d((height * width).div_ceil(256).max(1) as u32, 256),
                &bufs,
                &[num_splats as u64, height as u64, width as u64],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok((out_img, out_tr));
    }

    let m2 = means2d.to_vec::<f32>(ctx)?;
    let cn = conics.to_vec::<f32>(ctx)?;
    let col = colors.to_vec::<f32>(ctx)?;
    let op = opacities.to_vec::<f32>(ctx)?;

    let mut img = vec![0.0f32; height * width * 3];
    let mut trans = vec![1.0f32; height * width];

    parallel_2_chunks_mut_ctx(ctx, &mut img, width * 3, &mut trans, width, 4, |py, im_row, tr_row| {
        let fy = (py as f32) + 0.5;
        for px in 0..width {
            let fx = (px as f32) + 0.5;
            let mut t_rem = 1.0f32;
            let mut acc = [0.0f32; 3];
            for i in 0..num_splats {
                let dx = fx - m2[i * 2];
                let dy = fy - m2[i * 2 + 1];
                let a = cn[i * 3];
                let b = cn[i * 3 + 1];
                let c = cn[i * 3 + 2];
                let power = -0.5 * (a * dx * dx + 2.0 * b * dx * dy + c * dy * dy);
                if power > 0.0 || power < -20.0 {
                    continue;
                }
                let alpha = (op[i] * power.exp()).min(0.99);
                if alpha < (1.0 / 255.0) {
                    continue;
                }
                let w = t_rem * alpha;
                acc[0] += w * col[i * 3];
                acc[1] += w * col[i * 3 + 1];
                acc[2] += w * col[i * 3 + 2];
                t_rem *= 1.0 - alpha;
                if t_rem < 1e-4 {
                    break;
                }
            }
            im_row[px * 3] = acc[0] + t_rem * bg_rgb[0];
            im_row[px * 3 + 1] = acc[1] + t_rem * bg_rgb[1];
            im_row[px * 3 + 2] = acc[2] + t_rem * bg_rgb[2];
            tr_row[px] = t_rem;
        }
    });
    Ok((
        DenseTensor::from_f32_slice(ctx, &img_shape, &img)?,
        DenseTensor::from_f32_slice(ctx, &tr_shape, &trans)?,
    ))
}

/// GPU/CPU device-resident analytical backward pass for 3DGS rasterizer:
/// returns `(d_means2d, d_conics, d_colors, d_opacities)` as [`DenseTensor`]s.
#[allow(clippy::too_many_arguments)]
pub fn gaussian_splat_rasterize_bwd_tensor(
    ctx: &ComputeContext,
    d_img: &DenseTensor,
    means2d: &DenseTensor,
    conics: &DenseTensor,
    colors: &DenseTensor,
    opacities: &DenseTensor,
    bg_rgb: [f32; 3],
    height: usize,
    width: usize,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, d_img, means2d, conics, colors, opacities);
    let n = opacities.numel();
    let m2_shape = [n as i64, 2];
    let cn_shape = [n as i64, 3];
    let op_shape = [n as i64];

    if is_cuda_ctx(ctx) {
        let d_m2 = DenseTensor::zeros_f32(ctx, &m2_shape)?;
        let d_cn = DenseTensor::zeros_f32(ctx, &cn_shape)?;
        let d_col = DenseTensor::zeros_f32(ctx, &cn_shape)?;
        let d_op = DenseTensor::zeros_f32(ctx, &op_shape)?;
        let d_bg = DenseTensor::from_f32_slice(ctx, &[3], &bg_rgb)?;
        let kern = ctx.get_or_compile_source(
            "synop_gaussian_splat_rasterize_bwd_f32",
            "synop_gaussian_splat_rasterize_bwd_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 10] = [
            d_img.buffer(),
            means2d.buffer(),
            conics.buffer(),
            colors.buffer(),
            opacities.buffer(),
            d_bg.buffer(),
            d_m2.buffer(),
            d_cn.buffer(),
            d_col.buffer(),
            d_op.buffer(),
        ];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d((height * width).div_ceil(256).max(1) as u32, 256),
                &bufs,
                &[n as u64, height as u64, width as u64],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok((d_m2, d_cn, d_col, d_op));
    }

    let (dm2, dcn, dcol, dop) = gaussian_splat_rasterize_bwd(
        &d_img.to_vec::<f32>(ctx)?,
        &means2d.to_vec::<f32>(ctx)?,
        &conics.to_vec::<f32>(ctx)?,
        &colors.to_vec::<f32>(ctx)?,
        &opacities.to_vec::<f32>(ctx)?,
        bg_rgb,
        height,
        width,
    );
    Ok((
        DenseTensor::from_f32_slice(ctx, &m2_shape, &dm2)?,
        DenseTensor::from_f32_slice(ctx, &cn_shape, &dcn)?,
        DenseTensor::from_f32_slice(ctx, &cn_shape, &dcol)?,
        DenseTensor::from_f32_slice(ctx, &op_shape, &dop)?,
    ))
}

/// Analytical backward pass for 3DGS rasterizer: `(d_means2d, d_conics, d_colors, d_opacities)`.
#[allow(clippy::too_many_arguments)]
pub fn gaussian_splat_rasterize_bwd(
    d_img: &[f32],
    means2d: &[f32],
    conics: &[f32],
    colors: &[f32],
    opacities: &[f32],
    bg_rgb: [f32; 3],
    height: usize,
    width: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = opacities.len();
    let mut d_m2 = vec![0.0f32; n * 2];
    let mut d_cn = vec![0.0f32; n * 3];
    let mut d_col = vec![0.0f32; n * 3];
    let mut d_op = vec![0.0f32; n];

    for py in 0..height {
        let fy = (py as f32) + 0.5;
        for px in 0..width {
            let fx = (px as f32) + 0.5;
            let pid = py * width + px;
            let dl = [d_img[pid * 3], d_img[pid * 3 + 1], d_img[pid * 3 + 2]];

            let mut contrib: Vec<(usize, f32, f32, f32, f32, f32)> = Vec::new();
            let mut t_rem = 1.0f32;
            for i in 0..n {
                let dx = fx - means2d[i * 2];
                let dy = fy - means2d[i * 2 + 1];
                let a = conics[i * 3];
                let b = conics[i * 3 + 1];
                let c = conics[i * 3 + 2];
                let power = -0.5 * (a * dx * dx + 2.0 * b * dx * dy + c * dy * dy);
                if power > 0.0 || power < -20.0 {
                    continue;
                }
                let g_val = power.exp();
                let raw_alpha = opacities[i] * g_val;
                if raw_alpha < (1.0 / 255.0) {
                    continue;
                }
                let alpha = raw_alpha.min(0.99);
                contrib.push((i, t_rem, alpha, g_val, dx, dy));
                t_rem *= 1.0 - alpha;
                if t_rem < 1e-4 {
                    break;
                }
            }

            let mut accum_rec = bg_rgb;
            for &(i, t_i, alpha, g_val, dx, dy) in contrib.iter().rev() {
                let w = t_i * alpha;
                d_col[i * 3] += dl[0] * w;
                d_col[i * 3 + 1] += dl[1] * w;
                d_col[i * 3 + 2] += dl[2] * w;

                let d_alpha = t_i
                    * (dl[0] * (colors[i * 3] - accum_rec[0])
                        + dl[1] * (colors[i * 3 + 1] - accum_rec[1])
                        + dl[2] * (colors[i * 3 + 2] - accum_rec[2]));
                if opacities[i] * g_val < 0.99 {
                    d_op[i] += d_alpha * g_val;
                    let d_power = d_alpha * alpha;
                    let a = conics[i * 3];
                    let b = conics[i * 3 + 1];
                    let c = conics[i * 3 + 2];
                    d_m2[i * 2] += d_power * (a * dx + b * dy);
                    d_m2[i * 2 + 1] += d_power * (b * dx + c * dy);
                    d_cn[i * 3] += -0.5 * d_power * dx * dx;
                    d_cn[i * 3 + 1] += -d_power * dx * dy;
                    d_cn[i * 3 + 2] += -0.5 * d_power * dy * dy;
                }
                accum_rec[0] = alpha * colors[i * 3] + (1.0 - alpha) * accum_rec[0];
                accum_rec[1] = alpha * colors[i * 3 + 1] + (1.0 - alpha) * accum_rec[1];
                accum_rec[2] = alpha * colors[i * 3 + 2] + (1.0 - alpha) * accum_rec[2];
            }
        }
    }
    (d_m2, d_cn, d_col, d_op)
}

/// Instant-NGP Multi-Resolution HashGrid configuration (Müller et al. 2022).
#[derive(Debug, Clone, Copy)]
pub struct HashGridConfig {
    pub num_levels: usize,
    pub table_size: usize,
    pub feat_dim: usize,
    pub base_resolution: u32,
    pub per_level_scale: f32,
}

impl Default for HashGridConfig {
    fn default() -> Self {
        Self {
            num_levels: 8,
            table_size: 4096,
            feat_dim: 2,
            base_resolution: 8,
            per_level_scale: 1.5,
        }
    }
}

impl HashGridConfig {
    pub fn level_resolutions(&self) -> Vec<u32> {
        (0..self.num_levels)
            .map(|l| {
                ((self.base_resolution as f64) * (self.per_level_scale as f64).powi(l as i32))
                    .floor()
                    .max(1.0) as u32
            })
            .collect()
    }

    pub fn out_dim(&self) -> usize {
        self.num_levels * self.feat_dim
    }
}

#[inline]
fn ngp_spatial_hash(x: u32, y: u32, z: u32, table_size: usize) -> usize {
    let h = x ^ y.wrapping_mul(2_654_435_761) ^ z.wrapping_mul(805_459_861);
    (h as usize) % table_size
}

/// Instant-NGP Multi-Resolution HashGrid trilinear encoding forward (`coords: [N, 3] in [0,1]^3`).
pub fn hash_grid_encode_fwd(
    ctx: &ComputeContext,
    coords: &DenseTensor,
    table: &DenseTensor,
    cfg: HashGridConfig,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, coords, table);
    if coords.rank() != 2 || coords.dims()[1] != 3 {
        return Err(ComputeError::InvalidArgument("hash_grid_encode_fwd: coords must be [N, 3]"));
    }
    let n_pts = coords.dims()[0];
    let expected_table = cfg.num_levels * cfg.table_size * cfg.feat_dim;
    if table.numel() != expected_table {
        return Err(ComputeError::InvalidArgument("hash_grid_encode_fwd: table size mismatch"));
    }
    let ress = cfg.level_resolutions();
    let out_shape = [n_pts as i64, cfg.out_dim() as i64];

    if is_cuda_ctx(ctx) {
        let out = DenseTensor::allocate(ctx, &out_shape, ScalarDType::F32)?;
        let d_ress = DenseTensor::from_slice::<u32>(ctx, &[ress.len() as i64], &ress)?;
        let kern = ctx.get_or_compile_source(
            "synop_hash_grid_encode_fwd_f32",
            "synop_hash_grid_encode_fwd_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 4] = [
            coords.buffer(),
            table.buffer(),
            d_ress.buffer(),
            out.buffer(),
        ];
        let total = (n_pts * cfg.num_levels).max(1);
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
                &bufs,
                &[
                    n_pts as u64,
                    cfg.num_levels as u64,
                    cfg.table_size as u64,
                    cfg.feat_dim as u64,
                ],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok(out);
    }

    let ch = coords.to_vec::<f32>(ctx)?;
    let th = table.to_vec::<f32>(ctx)?;
    let out_dim = cfg.out_dim();
    let mut out = vec![0.0f32; n_pts * out_dim];

    parallel_chunks_mut_ctx(ctx, &mut out, out_dim, 64, |pt, dst_pt| {
        let cx = ch[pt * 3].clamp(0.0, 1.0);
        let cy = ch[pt * 3 + 1].clamp(0.0, 1.0);
        let cz = ch[pt * 3 + 2].clamp(0.0, 1.0);
        for (lvl, &res_u) in ress.iter().enumerate() {
            let res = res_u as f32;
            let (sx, sy, sz) = (cx * res, cy * res, cz * res);
            let (x0, y0, z0) = (sx.floor() as u32, sy.floor() as u32, sz.floor() as u32);
            let (tx, ty, tz) = (sx - x0 as f32, sy - y0 as f32, sz - z0 as f32);
            let lvl_base = lvl * cfg.table_size * cfg.feat_dim;
            let dst_lvl = &mut dst_pt[lvl * cfg.feat_dim..(lvl + 1) * cfg.feat_dim];
            for dz in 0..2u32 {
                let wz = if dz == 1 { tz } else { 1.0 - tz };
                for dy in 0..2u32 {
                    let wy = if dy == 1 { ty } else { 1.0 - ty };
                    for dx in 0..2u32 {
                        let wx = if dx == 1 { tx } else { 1.0 - tx };
                        let w = wx * wy * wz;
                        let slot = ngp_spatial_hash(x0 + dx, y0 + dy, z0 + dz, cfg.table_size);
                        for f in 0..cfg.feat_dim {
                            dst_lvl[f] += w * th[lvl_base + slot * cfg.feat_dim + f];
                        }
                    }
                }
            }
        }
    });
    DenseTensor::from_f32_slice(ctx, &out_shape, &out)
}

/// Exact scatter-add backward pass for Instant-NGP HashGrid, returning `d_table`.
/// Runs natively via NVRTC CUDA `atomicAdd` kernel on CUDA devices and level-parallel CPU threads otherwise.
pub fn hash_grid_encode_bwd(
    ctx: &ComputeContext,
    coords: &DenseTensor,
    d_out: &DenseTensor,
    cfg: HashGridConfig,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, coords, d_out);
    let n_pts = coords.dims()[0];
    let ress = cfg.level_resolutions();
    let table_shape = [cfg.num_levels as i64, cfg.table_size as i64, cfg.feat_dim as i64];

    if is_cuda_ctx(ctx) {
        let d_table = DenseTensor::zeros_f32(ctx, &table_shape)?;
        let d_ress = DenseTensor::from_slice::<u32>(ctx, &[ress.len() as i64], &ress)?;
        let kern = ctx.get_or_compile_source(
            "synop_hash_grid_encode_bwd_f32",
            "synop_hash_grid_encode_bwd_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 4] = [
            coords.buffer(),
            d_out.buffer(),
            d_ress.buffer(),
            d_table.buffer(),
        ];
        let total = (n_pts * cfg.num_levels).max(1);
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
                &bufs,
                &[
                    n_pts as u64,
                    cfg.num_levels as u64,
                    cfg.table_size as u64,
                    cfg.feat_dim as u64,
                ],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok(d_table);
    }

    let ch = coords.to_vec::<f32>(ctx)?;
    let doh = d_out.to_vec::<f32>(ctx)?;
    let lvl_stride = cfg.table_size * cfg.feat_dim;
    let mut d_table = vec![0.0f32; cfg.num_levels * lvl_stride];

    // Parallelize across levels: each level owns a completely disjoint slice of `d_table` (lock-free!).
    parallel_chunks_mut_ctx(ctx, &mut d_table, lvl_stride, 1, |lvl, dt_lvl| {
        let res = ress[lvl] as f32;
        for pt in 0..n_pts {
            let cx = ch[pt * 3].clamp(0.0, 1.0);
            let cy = ch[pt * 3 + 1].clamp(0.0, 1.0);
            let cz = ch[pt * 3 + 2].clamp(0.0, 1.0);
            let (sx, sy, sz) = (cx * res, cy * res, cz * res);
            let (x0, y0, z0) = (sx.floor() as u32, sy.floor() as u32, sz.floor() as u32);
            let (tx, ty, tz) = (sx - x0 as f32, sy - y0 as f32, sz - z0 as f32);
            let out_base = (pt * cfg.num_levels + lvl) * cfg.feat_dim;
            for dz in 0..2u32 {
                let wz = if dz == 1 { tz } else { 1.0 - tz };
                for dy in 0..2u32 {
                    let wy = if dy == 1 { ty } else { 1.0 - ty };
                    for dx in 0..2u32 {
                        let wx = if dx == 1 { tx } else { 1.0 - tx };
                        let w = wx * wy * wz;
                        let slot = ngp_spatial_hash(x0 + dx, y0 + dy, z0 + dz, cfg.table_size);
                        let slot_base = slot * cfg.feat_dim;
                        for f in 0..cfg.feat_dim {
                            dt_lvl[slot_base + f] += w * doh[out_base + f];
                        }
                    }
                }
            }
        }
    });
    DenseTensor::from_f32_slice(ctx, &table_shape, &d_table)
}

/// GPU/CPU device-resident NeRF volumetric emission-absorption quadrature forward.
#[allow(clippy::too_many_arguments)]
pub fn nerf_volume_render_fwd_tensor(
    ctx: &ComputeContext,
    sigmas: &DenseTensor,
    rgbs: &DenseTensor,
    deltas: &DenseTensor,
    z_vals: &DenseTensor,
    n_rays: usize,
    n_samples: usize,
    bg_rgb: [f32; 3],
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, sigmas, rgbs, deltas, z_vals);
    let rgb_shape = [n_rays as i64, 3];
    let ray_shape = [n_rays as i64];
    let w_shape = [n_rays as i64, n_samples as i64];

    if is_cuda_ctx(ctx) {
        let rgb_out = DenseTensor::allocate(ctx, &rgb_shape, ScalarDType::F32)?;
        let depth_out = DenseTensor::allocate(ctx, &ray_shape, ScalarDType::F32)?;
        let acc_out = DenseTensor::allocate(ctx, &ray_shape, ScalarDType::F32)?;
        let weights = DenseTensor::allocate(ctx, &w_shape, ScalarDType::F32)?;
        let d_bg = DenseTensor::from_f32_slice(ctx, &[3], &bg_rgb)?;
        let kern = ctx.get_or_compile_source(
            "synop_nerf_volume_render_fwd_f32",
            "synop_nerf_volume_render_fwd_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 9] = [
            sigmas.buffer(),
            rgbs.buffer(),
            deltas.buffer(),
            z_vals.buffer(),
            d_bg.buffer(),
            rgb_out.buffer(),
            depth_out.buffer(),
            acc_out.buffer(),
            weights.buffer(),
        ];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n_rays.div_ceil(256).max(1) as u32, 256),
                &bufs,
                &[n_rays as u64, n_samples as u64],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok((rgb_out, depth_out, acc_out, weights));
    }

    let (ro, do_, ao, wo) = nerf_volume_render_fwd(
        &sigmas.to_vec::<f32>(ctx)?,
        &rgbs.to_vec::<f32>(ctx)?,
        &deltas.to_vec::<f32>(ctx)?,
        &z_vals.to_vec::<f32>(ctx)?,
        n_rays,
        n_samples,
        bg_rgb,
    );
    Ok((
        DenseTensor::from_f32_slice(ctx, &rgb_shape, &ro)?,
        DenseTensor::from_f32_slice(ctx, &ray_shape, &do_)?,
        DenseTensor::from_f32_slice(ctx, &ray_shape, &ao)?,
        DenseTensor::from_f32_slice(ctx, &w_shape, &wo)?,
    ))
}

/// GPU/CPU device-resident NeRF volumetric emission-absorption backward pass.
#[allow(clippy::too_many_arguments)]
pub fn nerf_volume_render_bwd_tensor(
    ctx: &ComputeContext,
    d_rgb: &DenseTensor,
    sigmas: &DenseTensor,
    rgbs: &DenseTensor,
    deltas: &DenseTensor,
    n_rays: usize,
    n_samples: usize,
    bg_rgb: [f32; 3],
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, d_rgb, sigmas, rgbs, deltas);
    let sig_shape = [n_rays as i64, n_samples as i64];
    let col_shape = [n_rays as i64, n_samples as i64, 3];

    if is_cuda_ctx(ctx) {
        let d_sig = DenseTensor::allocate(ctx, &sig_shape, ScalarDType::F32)?;
        let d_col = DenseTensor::allocate(ctx, &col_shape, ScalarDType::F32)?;
        let d_bg = DenseTensor::from_f32_slice(ctx, &[3], &bg_rgb)?;
        let kern = ctx.get_or_compile_source(
            "synop_nerf_volume_render_bwd_f32",
            "synop_nerf_volume_render_bwd_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 7] = [
            d_rgb.buffer(),
            sigmas.buffer(),
            rgbs.buffer(),
            deltas.buffer(),
            d_bg.buffer(),
            d_sig.buffer(),
            d_col.buffer(),
        ];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n_rays.div_ceil(256).max(1) as u32, 256),
                &bufs,
                &[n_rays as u64, n_samples as u64],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok((d_sig, d_col));
    }

    let (ds, dc) = nerf_volume_render_bwd(
        &d_rgb.to_vec::<f32>(ctx)?,
        &sigmas.to_vec::<f32>(ctx)?,
        &rgbs.to_vec::<f32>(ctx)?,
        &deltas.to_vec::<f32>(ctx)?,
        n_rays,
        n_samples,
        bg_rgb,
    );
    Ok((
        DenseTensor::from_f32_slice(ctx, &sig_shape, &ds)?,
        DenseTensor::from_f32_slice(ctx, &col_shape, &dc)?,
    ))
}

/// NeRF volumetric emission-absorption quadrature forward (multi-threaded CPU slice API).
pub fn nerf_volume_render_fwd(
    sigmas: &[f32],
    rgbs: &[f32],
    deltas: &[f32],
    z_vals: &[f32],
    n_rays: usize,
    n_samples: usize,
    bg_rgb: [f32; 3],
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut rgb_out = vec![0.0f32; n_rays * 3];
    let mut depth_out = vec![0.0f32; n_rays];
    let mut acc_out = vec![0.0f32; n_rays];
    let mut weights = vec![0.0f32; n_rays * n_samples];

    if n_samples == 0 {
        for rgb in rgb_out.chunks_exact_mut(3) {
            rgb.copy_from_slice(&bg_rgb);
        }
        return (rgb_out, depth_out, acc_out, weights);
    }

    parallel_4_chunks_mut_scoped(
        &mut rgb_out,
        3,
        &mut depth_out,
        1,
        &mut acc_out,
        1,
        &mut weights,
        n_samples,
        32,
        |r, ro, do_, ao, wo| {
            let mut t_rem = 1.0f32;
            let mut c_acc = [0.0f32; 3];
            let mut d_acc = 0.0f32;
            let mut w_acc = 0.0f32;
            for (s, wo_slot) in wo[..n_samples].iter_mut().enumerate() {
                let idx = r * n_samples + s;
                let alpha = 1.0 - (-sigmas[idx].max(0.0) * deltas[idx].max(0.0)).exp();
                let w = t_rem * alpha;
                *wo_slot = w;
                c_acc[0] += w * rgbs[idx * 3];
                c_acc[1] += w * rgbs[idx * 3 + 1];
                c_acc[2] += w * rgbs[idx * 3 + 2];
                d_acc += w * z_vals[idx];
                w_acc += w;
                t_rem *= 1.0 - alpha;
            }
            ro[0] = c_acc[0] + t_rem * bg_rgb[0];
            ro[1] = c_acc[1] + t_rem * bg_rgb[1];
            ro[2] = c_acc[2] + t_rem * bg_rgb[2];
            do_[0] = d_acc;
            ao[0] = w_acc;
        },
    );
    (rgb_out, depth_out, acc_out, weights)
}

/// Analytical backward pass for [`nerf_volume_render_fwd`] given `d_rgb [N_rays*3]` (multi-threaded CPU slice API).
#[allow(clippy::too_many_arguments)]
pub fn nerf_volume_render_bwd(
    d_rgb: &[f32],
    sigmas: &[f32],
    rgbs: &[f32],
    deltas: &[f32],
    n_rays: usize,
    n_samples: usize,
    bg_rgb: [f32; 3],
) -> (Vec<f32>, Vec<f32>) {
    let mut d_sig = vec![0.0f32; n_rays * n_samples];
    let mut d_col = vec![0.0f32; n_rays * n_samples * 3];
    if n_samples == 0 {
        return (d_sig, d_col);
    }

    parallel_2_bands_mut_scoped(
        &mut d_sig,
        n_samples,
        &mut d_col,
        n_samples * 3,
        32,
        |r0, ds_band, dc_band| {
            let mut t_arr = vec![0.0f32; n_samples];
            let mut a_arr = vec![0.0f32; n_samples];
            for (rel, (ds_ray, dc_ray)) in ds_band
                .chunks_exact_mut(n_samples)
                .zip(dc_band.chunks_exact_mut(n_samples * 3))
                .enumerate()
            {
                let r = r0 + rel;
                let dl = [d_rgb[r * 3], d_rgb[r * 3 + 1], d_rgb[r * 3 + 2]];
                let mut t_rem = 1.0f32;
                for s in 0..n_samples {
                    let idx = r * n_samples + s;
                    let alpha = 1.0 - (-sigmas[idx].max(0.0) * deltas[idx].max(0.0)).exp();
                    t_arr[s] = t_rem;
                    a_arr[s] = alpha;
                    t_rem *= 1.0 - alpha;
                }
                let mut c_suffix = bg_rgb;
                for s in (0..n_samples).rev() {
                    let idx = r * n_samples + s;
                    let alpha = a_arr[s];
                    let t_i = t_arr[s];
                    let w = t_i * alpha;
                    dc_ray[s * 3] = dl[0] * w;
                    dc_ray[s * 3 + 1] = dl[1] * w;
                    dc_ray[s * 3 + 2] = dl[2] * w;
                    let d_alpha = t_i
                        * (dl[0] * (rgbs[idx * 3] - c_suffix[0])
                            + dl[1] * (rgbs[idx * 3 + 1] - c_suffix[1])
                            + dl[2] * (rgbs[idx * 3 + 2] - c_suffix[2]));
                    if sigmas[idx] > 0.0 {
                        ds_ray[s] = d_alpha * (1.0 - alpha) * deltas[idx].max(0.0);
                    }
                    c_suffix[0] = alpha * rgbs[idx * 3] + (1.0 - alpha) * c_suffix[0];
                    c_suffix[1] = alpha * rgbs[idx * 3 + 1] + (1.0 - alpha) * c_suffix[1];
                    c_suffix[2] = alpha * rgbs[idx * 3 + 2] + (1.0 - alpha) * c_suffix[2];
                }
            }
        },
    );
    (d_sig, d_col)
}

/// GPU/CPU PointNet++ L2 ball query (`points: [B, N, D]`, `queries: [B, M, D]` -> `[B, M, K]` i32).
#[allow(clippy::too_many_arguments)]
pub fn ball_query_gpu(
    ctx: &ComputeContext,
    points: &DenseTensor,
    queries: &DenseTensor,
    b: usize,
    n: usize,
    m: usize,
    d: usize,
    radius: f32,
    max_samples: usize,
) -> ComputeResult<Option<DenseTensor>> {
    ensure_contiguous!(ctx, points, queries);
    if !is_cuda_ctx(ctx) {
        return Ok(None);
    }
    let out_shape = [b as i64, m as i64, max_samples as i64];
    let out = DenseTensor::allocate(ctx, &out_shape, ScalarDType::I32)?;
    let kern = ctx.get_or_compile_source(
        "synop_ball_query_f32",
        "synop_ball_query_f32",
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
    )?;
    let bufs: [&dyn DeviceBuffer; 3] = [points.buffer(), queries.buffer(), out.buffer()];
    let total = (b * m).max(1);
    let r2 = radius * radius;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
            &bufs,
            &[
                b as u64,
                n as u64,
                m as u64,
                d as u64,
                max_samples as u64,
                r2.to_bits() as u64,
            ],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(Some(out))
}

/// GPU GNN scatter-sum (`src: [E, F]`, `index: [E]` i32 -> `dst: [num_nodes, F]`).
pub fn scatter_sum_gpu(
    ctx: &ComputeContext,
    src: &DenseTensor,
    index: &[i32],
    num_nodes: usize,
) -> ComputeResult<Option<DenseTensor>> {
    ensure_contiguous!(ctx, src);
    if !is_cuda_ctx(ctx) {
        return Ok(None);
    }
    let edges = index.len();
    let feat_dim = src.numel().checked_div(edges).unwrap_or(0);
    let out_shape = [num_nodes as i64, feat_dim as i64];
    let dst = DenseTensor::zeros_f32(ctx, &out_shape)?;
    if edges == 0 || feat_dim == 0 {
        return Ok(Some(dst));
    }
    let d_idx = DenseTensor::from_slice::<i32>(ctx, &[edges as i64], index)?;
    let kern = ctx.get_or_compile_source(
        "synop_scatter_sum_f32",
        "synop_scatter_sum_f32",
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
    )?;
    let bufs: [&dyn DeviceBuffer; 3] = [src.buffer(), d_idx.buffer(), dst.buffer()];
    let total = (edges * feat_dim).max(1);
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
            &bufs,
            &[edges as u64, num_nodes as u64, feat_dim as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(Some(dst))
}
