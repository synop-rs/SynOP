//! PointNet++ 3D Point-Cloud Set Abstraction (`synop-3d::pointnet`).

#![allow(unused_imports)]
use synop_compute::{
    activation, add, log_mel_spectrogram, permute_nd, scale_inplace_f32, sdpa,
    spectral_conv2d_bwd, spectral_conv2d_fwd, transpose_12, ttt_linear_inner_step, ActivationOp,
    ComputeContext, ComputeError, ComputeResult, DenseTensor,
};
use synop_tensor::{ball_query, farthest_point_sampling, Tensor};

use synop_nn::layers::{Linear, RmsNorm, SplitMix64};
use synop_nn::module::{
    join_param_path, Module, NoopParamOverlay, ParamOverlay, PortModule, TensorPacket, UnaryModule,
};


// ============================================================================
// 3. 3D Point Cloud: PointNet++ Set Abstraction (FPS + BallQuery + MLP + MaxPool)
// ============================================================================

/// PointNet++ Set Abstraction Layer (Qi et al., NeurIPS 2017):
/// 1. Selects `num_centroids` via deterministic L2 `farthest_point_sampling`
/// 2. Groups `max_samples` neighbors within `radius` via L2 `ball_query`
/// 3. Applies shared PointNet MLP to `[p_j - p_c || f_j]` and max-pools per centroid.
pub struct PointNet2SetAbstraction {
    pub num_centroids: usize,
    pub radius: f32,
    pub max_samples: usize,
    pub coord_dim: usize,
    pub in_feat_dim: usize,
    pub out_dim: usize,
    pub mlp_1: Linear,
    pub mlp_2: Linear,
}

impl PointNet2SetAbstraction {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &ComputeContext,
        num_centroids: usize,
        radius: f32,
        max_samples: usize,
        coord_dim: usize,
        in_feat_dim: usize,
        hidden_dim: usize,
        out_dim: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        Ok(Self {
            num_centroids,
            radius,
            max_samples,
            coord_dim,
            in_feat_dim,
            out_dim,
            mlp_1: Linear::new_with_bias(ctx, coord_dim + in_feat_dim, hidden_dim, rng)?,
            mlp_2: Linear::new_with_bias(ctx, hidden_dim, out_dim, rng)?,
        })
    }

    /// Forward pass taking `coords [N, coord_dim]` and optional `features [N, in_feat_dim]`.
    /// Returns `(centroid_coords [S, coord_dim], pooled_features [S, out_dim], centroid_indices)`.
    pub fn forward_infer(
        &self,
        ctx: &ComputeContext,
        coords: &DenseTensor,
        features: Option<&DenseTensor>,
    ) -> ComputeResult<(DenseTensor, DenseTensor, Vec<usize>)> {
        let coords_t = Tensor::from_dense(coords.clone());
        let centroids = farthest_point_sampling(ctx, &coords_t, self.num_centroids, 0)
            .map_err(|_| ComputeError::InvalidArgument("PointNet2 FPS failed"))?;
        let ch = coords.to_vec::<f32>(ctx)?;
        let fh = match features {
            Some(f) => f.to_vec::<f32>(ctx)?,
            None => Vec::new(),
        };

        let s = centroids.len();
        let mut cent_coords = vec![0.0f32; s * self.coord_dim];
        for (ci, &pt_idx) in centroids.iter().enumerate() {
            cent_coords[ci * self.coord_dim..(ci + 1) * self.coord_dim]
                .copy_from_slice(&ch[pt_idx * self.coord_dim..(pt_idx + 1) * self.coord_dim]);
        }
        let queries_t = Tensor::from_f32(ctx, &[s as i64, self.coord_dim as i64], &cent_coords)
            .map_err(|_| ComputeError::InvalidArgument("PointNet2 query tensor failed"))?;
        let groups = ball_query(ctx, &coords_t, &queries_t, self.radius, self.max_samples)
            .map_err(|_| ComputeError::InvalidArgument("PointNet2 ball_query failed"))?;

        let in_cat = self.coord_dim + self.in_feat_dim;
        let mut grouped = vec![0.0f32; s * self.max_samples * in_cat];
        for ci in 0..s {
            let c_row = &cent_coords[ci * self.coord_dim..(ci + 1) * self.coord_dim];
            for (ki, &nb) in groups[ci].iter().enumerate() {
                let pt = if nb == usize::MAX { centroids[ci] } else { nb };
                let dst = &mut grouped[(ci * self.max_samples + ki) * in_cat..(ci * self.max_samples + ki + 1) * in_cat];
                for j in 0..self.coord_dim {
                    dst[j] = ch[pt * self.coord_dim + j] - c_row[j];
                }
                if self.in_feat_dim > 0 {
                    dst[self.coord_dim..].copy_from_slice(
                        &fh[pt * self.in_feat_dim..(pt + 1) * self.in_feat_dim],
                    );
                }
            }
        }

        let g_t = DenseTensor::from_f32_slice(
            ctx,
            &[(s * self.max_samples) as i64, in_cat as i64],
            &grouped,
        )?;
        let h1 = self.mlp_1.forward_infer(ctx, &g_t)?.to_vec::<f32>(ctx)?;
        let h1_relu: Vec<f32> = h1.into_iter().map(|v| v.max(0.0)).collect();
        let h1_dim = h1_relu.len() / (s * self.max_samples);
        let h1_t = DenseTensor::from_f32_slice(
            ctx,
            &[(s * self.max_samples) as i64, h1_dim as i64],
            &h1_relu,
        )?;
        let h2 = self.mlp_2.forward_infer(ctx, &h1_t)?.to_vec::<f32>(ctx)?;

        // Symmetric max-pooling over each local ball group
        let mut pooled = vec![f32::NEG_INFINITY; s * self.out_dim];
        for ci in 0..s {
            for ki in 0..self.max_samples {
                let row = &h2[(ci * self.max_samples + ki) * self.out_dim..(ci * self.max_samples + ki + 1) * self.out_dim];
                let dst = &mut pooled[ci * self.out_dim..(ci + 1) * self.out_dim];
                for j in 0..self.out_dim {
                    if row[j] > dst[j] {
                        dst[j] = row[j];
                    }
                }
            }
        }

        Ok((
            DenseTensor::from_f32_slice(ctx, &[s as i64, self.coord_dim as i64], &cent_coords)?,
            DenseTensor::from_f32_slice(ctx, &[s as i64, self.out_dim as i64], &pooled)?,
            centroids,
        ))
    }
}

impl Module for PointNet2SetAbstraction {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = self.mlp_1.param_refs();
        p.extend(self.mlp_2.param_refs());
        p
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = self.mlp_1.param_muts();
        p.extend(self.mlp_2.param_muts());
        p
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = self.mlp_1.named_parameters(&join_param_path(prefix, "mlp_1"));
        p.extend(self.mlp_2.named_parameters(&join_param_path(prefix, "mlp_2")));
        p
    }
}

