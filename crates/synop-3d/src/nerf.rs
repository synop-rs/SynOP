//! Instant-NGP Multi-Resolution HashGrid NeRF Module (`synop-3d::nerf`).

#![allow(unused_imports)]
use synop_compute::{
    activation, compute_deltas, gaussian_3d_project_splats, gaussian_splat_rasterize_bwd,
    gaussian_splat_rasterize_fwd, griffin_lim, hash_grid_encode_bwd, hash_grid_encode_fwd, mfcc,
    mu_law_decode, mu_law_encode, nerf_volume_render_bwd, nerf_volume_render_fwd,
    nerf_volume_render_fwd_tensor, preemphasis,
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
// 4. Instant-NGP NeRF Multi-Resolution HashGrid (`InstantNgpNerfModel`)
// ============================================================================

/// Instant-NGP Neural Radiance Field combining a learnable Multi-Resolution HashGrid
/// (`hash_grid_encode_fwd`/`bwd`) with a compact 2-layer density/RGB MLP and volumetric ray renderer.
pub struct InstantNgpNerfModel {
    pub cfg: HashGridConfig,
    pub hash_table: DenseTensor, // [L, T, F]
    pub mlp_fc1: Linear,
    pub mlp_out: Linear,         // 4 outputs: [sigma_raw, r_logit, g_logit, b_logit]
}

impl InstantNgpNerfModel {
    pub fn new(
        ctx: &ComputeContext,
        cfg: HashGridConfig,
        hidden_dim: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let total = cfg.num_levels * cfg.table_size * cfg.feat_dim;
        let init = rng.normal_vec(total, 1e-3);
        let hash_table = DenseTensor::from_f32_slice(
            ctx,
            &[cfg.num_levels as i64, cfg.table_size as i64, cfg.feat_dim as i64],
            &init,
        )?;
        Ok(Self {
            cfg,
            hash_table,
            mlp_fc1: Linear::new_with_bias(ctx, cfg.out_dim(), hidden_dim, rng)?,
            mlp_out: Linear::new_with_bias(ctx, hidden_dim, 4, rng)?,
        })
    }

    /// Evaluates 3D points `[N, 3]` in `[0, 1]^3`, returning `(sigmas [N], rgbs [N*3])`.
    pub fn query_points(
        &self,
        ctx: &ComputeContext,
        coords: &DenseTensor,
    ) -> ComputeResult<(Vec<f32>, Vec<f32>)> {
        self.query_points_with_overlay(ctx, coords, "", &NoopParamOverlay)
    }

    /// Evaluates 3D points with live [`ParamOverlay`] and device-resident HashGrid + MLP ReLU.
    pub fn query_points_with_overlay(
        &self,
        ctx: &ComputeContext,
        coords: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<(Vec<f32>, Vec<f32>)> {
        let tab = overlay.resolve(ctx, &join_param_path(prefix, "hash_table"), &self.hash_table)?;
        let enc = hash_grid_encode_fwd(ctx, coords, &tab, self.cfg)?;
        let h1 = self.mlp_fc1.forward_infer_with_overlay(
            ctx,
            &enc,
            &join_param_path(prefix, "mlp_fc1"),
            overlay,
        )?;
        let h1_act = activation(ctx, &h1, ActivationOp::Relu)?;
        let raw = self
            .mlp_out
            .forward_infer_with_overlay(ctx, &h1_act, &join_param_path(prefix, "mlp_out"), overlay)?
            .to_vec::<f32>(ctx)?;
        let n = coords.dims()[0];

        let mut sigmas = Vec::with_capacity(n);
        let mut rgbs = Vec::with_capacity(n * 3);
        for i in 0..n {
            let s_raw = raw[i * 4];
            let sigma = if s_raw > 20.0 { s_raw } else { (1.0 + s_raw.exp()).ln() };
            sigmas.push(sigma);
            rgbs.push(sigmoid_f32(raw[i * 4 + 1]));
            rgbs.push(sigmoid_f32(raw[i * 4 + 2]));
            rgbs.push(sigmoid_f32(raw[i * 4 + 3]));
        }
        Ok((sigmas, rgbs))
    }

    /// Renders `n_rays` rays sampled at `n_samples` depths (`coords: [n_rays*n_samples, 3]`).
    /// Returns `(rgb [n_rays, 3], depth [n_rays], opacity [n_rays])`.
    pub fn render_rays(
        &self,
        ctx: &ComputeContext,
        coords: &DenseTensor,
        deltas: &[f32],
        z_vals: &[f32],
        n_rays: usize,
        n_samples: usize,
        bg_rgb: [f32; 3],
    ) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
        if coords.dims()[0] != n_rays * n_samples {
            return Err(ComputeError::InvalidArgument("InstantNgpNerfModel::render_rays: coords len != n_rays*n_samples"));
        }
        let (sigmas, rgbs) = self.query_points(ctx, coords)?;
        let sig_t = DenseTensor::from_f32_slice(ctx, &[n_rays as i64, n_samples as i64], &sigmas)?;
        let rgb_t = DenseTensor::from_f32_slice(ctx, &[n_rays as i64, n_samples as i64, 3], &rgbs)?;
        let del_t = DenseTensor::from_f32_slice(ctx, &[n_rays as i64, n_samples as i64], deltas)?;
        let zv_t = DenseTensor::from_f32_slice(ctx, &[n_rays as i64, n_samples as i64], z_vals)?;
        let (rgb, depth, acc, _) = nerf_volume_render_fwd_tensor(
            ctx, &sig_t, &rgb_t, &del_t, &zv_t, n_rays, n_samples, bg_rgb,
        )?;
        Ok((rgb, depth, acc))
    }

    /// Analytical backward pass through volume rendering & HashGrid table scatter-add.
    pub fn backward_hash_grid(
        &self,
        ctx: &ComputeContext,
        coords: &DenseTensor,
        d_enc: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        hash_grid_encode_bwd(ctx, coords, d_enc, self.cfg)
    }

    /// Exposes exact volume-render backward gradients `(d_sigmas, d_rgbs)`.
    pub fn backward_volume_render(
        d_rgb: &[f32],
        sigmas: &[f32],
        rgbs: &[f32],
        deltas: &[f32],
        n_rays: usize,
        n_samples: usize,
        bg_rgb: [f32; 3],
    ) -> (Vec<f32>, Vec<f32>) {
        nerf_volume_render_bwd(d_rgb, sigmas, rgbs, deltas, n_rays, n_samples, bg_rgb)
    }
}

impl Module for InstantNgpNerfModel {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = vec![&self.hash_table];
        p.extend(self.mlp_fc1.param_refs());
        p.extend(self.mlp_out.param_refs());
        p
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = vec![&mut self.hash_table];
        p.extend(self.mlp_fc1.param_muts());
        p.extend(self.mlp_out.param_muts());
        p
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = vec![(join_param_path(prefix, "hash_table"), &self.hash_table)];
        p.extend(self.mlp_fc1.named_parameters(&join_param_path(prefix, "mlp_fc1")));
        p.extend(self.mlp_out.named_parameters(&join_param_path(prefix, "mlp_out")));
        p
    }
}

impl PortModule for InstantNgpNerfModel {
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
        let coords = inputs.require(TensorPacket::PORT_INPUT)?;
        let n = coords.dims()[0];
        let (sigmas, rgbs) = self.query_points_with_overlay(ctx, coords, prefix, overlay)?;
        let mut out = Vec::with_capacity(n * 4);
        for i in 0..n {
            out.push(sigmas[i]);
            out.extend_from_slice(&rgbs[i * 3..i * 3 + 3]);
        }
        Ok(TensorPacket::single(
            TensorPacket::PORT_OUTPUT,
            DenseTensor::from_f32_slice(ctx, &[n as i64, 4], &out)?,
        ))
    }
}
