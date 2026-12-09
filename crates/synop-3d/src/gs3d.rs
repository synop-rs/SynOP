//! 3D Gaussian Splatting Scene Module (`synop-3d::gs3d`).

#![allow(unused_imports)]
use synop_compute::{
    activation, compute_deltas, gaussian_3d_project_splats, gaussian_splat_rasterize_bwd,
    gaussian_splat_rasterize_fwd, griffin_lim, hash_grid_encode_bwd, hash_grid_encode_fwd, mfcc,
    mu_law_decode, mu_law_encode, nerf_volume_render_bwd, nerf_volume_render_fwd, preemphasis,
    resample_sinc, rnnt_loss_fwd_bwd, spec_augment, ActivationOp, CameraIntrinsics, ComputeContext,
    ComputeError, ComputeResult, DenseTensor, HashGridConfig, MelScaleKind, ProjectedSplatSet,
};

use synop_nn::layers::{Embedding, Linear, SplitMix64};
use synop_nn::module::{
    join_param_path, Module, NoopParamOverlay, ParamOverlay, PortModule, TensorPacket, UnaryModule,
};

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}


// ============================================================================
// 3. 3D Gaussian Splatting Scene (`GaussianSplat3dScene`, Kerbl et al. 2023)
// ============================================================================

/// Learnable 3D Gaussian Splatting scene with EWA projection, live CUDA rasterization,
/// analytical backward gradients, and adaptive density control (`densify_and_prune`).
pub struct GaussianSplat3dScene {
    pub num_gaussians: usize,
    pub means3d: DenseTensor,        // [N, 3]
    pub log_scales: DenseTensor,     // [N, 3]
    pub quats_wxyz: DenseTensor,     // [N, 4]
    pub sh_dc: DenseTensor,          // [N, 3]
    pub opacity_logits: DenseTensor, // [N]
}

impl GaussianSplat3dScene {
    pub fn new(ctx: &ComputeContext, num_gaussians: usize, rng: &mut SplitMix64) -> ComputeResult<Self> {
        let mut means = Vec::with_capacity(num_gaussians * 3);
        let mut scales = Vec::with_capacity(num_gaussians * 3);
        let mut quats = Vec::with_capacity(num_gaussians * 4);
        let mut sh = Vec::with_capacity(num_gaussians * 3);
        let mut ops = Vec::with_capacity(num_gaussians);
        for _ in 0..num_gaussians {
            means.push(rng.next_normal(0.5));
            means.push(rng.next_normal(0.5));
            means.push(2.5 + rng.next_normal(0.3));
            scales.extend_from_slice(&[-1.5f32, -1.5, -1.5]);
            quats.extend_from_slice(&[1.0f32, 0.0, 0.0, 0.0]);
            sh.push(rng.next_normal(0.8));
            sh.push(rng.next_normal(0.8));
            sh.push(rng.next_normal(0.8));
            ops.push(0.5f32);
        }
        Ok(Self {
            num_gaussians,
            means3d: DenseTensor::from_f32_slice(ctx, &[num_gaussians as i64, 3], &means)?,
            log_scales: DenseTensor::from_f32_slice(ctx, &[num_gaussians as i64, 3], &scales)?,
            quats_wxyz: DenseTensor::from_f32_slice(ctx, &[num_gaussians as i64, 4], &quats)?,
            sh_dc: DenseTensor::from_f32_slice(ctx, &[num_gaussians as i64, 3], &sh)?,
            opacity_logits: DenseTensor::from_f32_slice(ctx, &[num_gaussians as i64], &ops)?,
        })
    }

    /// Projects & rasterizes the 3D scene from `cam` into `(rgb [H,W,3], transmittance [H,W], projected)`.
    pub fn render_camera(
        &self,
        ctx: &ComputeContext,
        cam: &CameraIntrinsics,
        bg_rgb: [f32; 3],
    ) -> ComputeResult<(DenseTensor, DenseTensor, ProjectedSplatSet)> {
        let proj = gaussian_3d_project_splats(
            &self.means3d.to_vec::<f32>(ctx)?,
            &self.log_scales.to_vec::<f32>(ctx)?,
            &self.quats_wxyz.to_vec::<f32>(ctx)?,
            &self.sh_dc.to_vec::<f32>(ctx)?,
            &self.opacity_logits.to_vec::<f32>(ctx)?,
            cam,
        );
        let k = proj.indices.len();
        if k == 0 {
            let mut img = vec![0.0f32; cam.height * cam.width * 3];
            for px in 0..(cam.height * cam.width) {
                img[px * 3..px * 3 + 3].copy_from_slice(&bg_rgb);
            }
            return Ok((
                DenseTensor::from_f32_slice(ctx, &[cam.height as i64, cam.width as i64, 3], &img)?,
                DenseTensor::from_f32_slice(
                    ctx,
                    &[cam.height as i64, cam.width as i64],
                    &vec![1.0f32; cam.height * cam.width],
                )?,
                proj,
            ));
        }
        let d_m2 = DenseTensor::from_f32_slice(ctx, &[k as i64, 2], &proj.means2d)?;
        let d_cn = DenseTensor::from_f32_slice(ctx, &[k as i64, 3], &proj.conics)?;
        let d_col = DenseTensor::from_f32_slice(ctx, &[k as i64, 3], &proj.colors)?;
        let d_op = DenseTensor::from_f32_slice(ctx, &[k as i64], &proj.opacities)?;
        let (img, tr) = gaussian_splat_rasterize_fwd(
            ctx, &d_m2, &d_cn, &d_col, &d_op, bg_rgb, cam.height, cam.width,
        )?;
        Ok((img, tr, proj))
    }

    /// Computes analytical backward gradients `(d_means2d, d_conics, d_colors, d_opacities)` for `proj`.
    pub fn backward_raster(
        d_img: &[f32],
        proj: &ProjectedSplatSet,
        bg_rgb: [f32; 3],
        height: usize,
        width: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        gaussian_splat_rasterize_bwd(
            d_img,
            &proj.means2d,
            &proj.conics,
            &proj.colors,
            &proj.opacities,
            bg_rgb,
            height,
            width,
        )
    }

    /// Adaptive density control: clones high-gradient splats and prunes near-transparent splats.
    pub fn densify_and_prune(
        &mut self,
        ctx: &ComputeContext,
        grad_norms: &[f32],
        grad_threshold: f32,
        min_opacity: f32,
    ) -> ComputeResult<(usize, usize)> {
        let means = self.means3d.to_vec::<f32>(ctx)?;
        let scales = self.log_scales.to_vec::<f32>(ctx)?;
        let quats = self.quats_wxyz.to_vec::<f32>(ctx)?;
        let sh = self.sh_dc.to_vec::<f32>(ctx)?;
        let ops = self.opacity_logits.to_vec::<f32>(ctx)?;

        let mut n_m = Vec::new();
        let mut n_s = Vec::new();
        let mut n_q = Vec::new();
        let mut n_sh = Vec::new();
        let mut n_o = Vec::new();
        let mut cloned = 0usize;
        let mut pruned = 0usize;

        for i in 0..self.num_gaussians {
            if sigmoid_f32(ops[i]) < min_opacity {
                pruned += 1;
                continue;
            }
            n_m.extend_from_slice(&means[i * 3..i * 3 + 3]);
            n_s.extend_from_slice(&scales[i * 3..i * 3 + 3]);
            n_q.extend_from_slice(&quats[i * 4..i * 4 + 4]);
            n_sh.extend_from_slice(&sh[i * 3..i * 3 + 3]);
            n_o.push(ops[i]);

            if i < grad_norms.len() && grad_norms[i] >= grad_threshold {
                cloned += 1;
                n_m.extend_from_slice(&[means[i * 3] + 0.01, means[i * 3 + 1], means[i * 3 + 2]]);
                n_s.extend_from_slice(&[scales[i * 3] - 0.2, scales[i * 3 + 1] - 0.2, scales[i * 3 + 2] - 0.2]);
                n_q.extend_from_slice(&quats[i * 4..i * 4 + 4]);
                n_sh.extend_from_slice(&sh[i * 3..i * 3 + 3]);
                n_o.push(ops[i]);
            }
        }
        self.num_gaussians = n_o.len();
        if self.num_gaussians > 0 {
            self.means3d = DenseTensor::from_f32_slice(ctx, &[self.num_gaussians as i64, 3], &n_m)?;
            self.log_scales = DenseTensor::from_f32_slice(ctx, &[self.num_gaussians as i64, 3], &n_s)?;
            self.quats_wxyz = DenseTensor::from_f32_slice(ctx, &[self.num_gaussians as i64, 4], &n_q)?;
            self.sh_dc = DenseTensor::from_f32_slice(ctx, &[self.num_gaussians as i64, 3], &n_sh)?;
            self.opacity_logits = DenseTensor::from_f32_slice(ctx, &[self.num_gaussians as i64], &n_o)?;
        }
        Ok((cloned, pruned))
    }
}

impl Module for GaussianSplat3dScene {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        vec![&self.means3d, &self.log_scales, &self.quats_wxyz, &self.sh_dc, &self.opacity_logits]
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        vec![
            &mut self.means3d,
            &mut self.log_scales,
            &mut self.quats_wxyz,
            &mut self.sh_dc,
            &mut self.opacity_logits,
        ]
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        vec![
            (join_param_path(prefix, "means3d"), &self.means3d),
            (join_param_path(prefix, "log_scales"), &self.log_scales),
            (join_param_path(prefix, "quats_wxyz"), &self.quats_wxyz),
            (join_param_path(prefix, "sh_dc"), &self.sh_dc),
            (join_param_path(prefix, "opacity_logits"), &self.opacity_logits),
        ]
    }
}

impl PortModule for GaussianSplat3dScene {
    fn input_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_INPUT]
    }
    fn output_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_OUTPUT]
    }
    fn forward_ports(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
    ) -> ComputeResult<TensorPacket> {
        self.forward_ports_with_overlay(ctx, inputs, "", &NoopParamOverlay)
    }

    fn forward_ports_with_overlay(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<TensorPacket> {
        let mut cam = CameraIntrinsics::identity(16, 16, 16.0);
        if let Ok(t) = inputs.require(TensorPacket::PORT_INPUT) {
            let v = t.to_vec::<f32>(ctx)?;
            if v.len() >= 3 {
                cam.view_t = [v[0], v[1], v[2]];
            }
        }
        let resolved = GaussianSplat3dScene {
            num_gaussians: self.num_gaussians,
            means3d: overlay.resolve(ctx, &join_param_path(prefix, "means3d"), &self.means3d)?,
            log_scales: overlay.resolve(ctx, &join_param_path(prefix, "log_scales"), &self.log_scales)?,
            quats_wxyz: overlay.resolve(ctx, &join_param_path(prefix, "quats_wxyz"), &self.quats_wxyz)?,
            sh_dc: overlay.resolve(ctx, &join_param_path(prefix, "sh_dc"), &self.sh_dc)?,
            opacity_logits: overlay.resolve(
                ctx,
                &join_param_path(prefix, "opacity_logits"),
                &self.opacity_logits,
            )?,
        };
        let (img, _, _) = resolved.render_camera(ctx, &cam, [0.0, 0.0, 0.0])?;
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, img))
    }
}

