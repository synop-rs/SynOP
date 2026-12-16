//! Layer 3 (`synop-3d`) Node-API v9 bindings (100.0% `synop-3d` 13 `pub use` & Python parity):
//! - 3D Gaussian Splatting (3DGS): `NativeCameraIntrinsics`, `NativeProjectedSplatSet`,
//!   `NativeGaussianSplat3dScene`, `three_d_gaussian_3d_project_splats`,
//!   `three_d_gaussian_splat_rasterize_fwd`, `three_d_gaussian_splat_rasterize_bwd`,
//!   `three_d_gaussian_splat_rasterize_bwd_flat`
//! - Instant-NGP Multi-Resolution HashGrid & NeRF: `NativeHashGridConfig`,
//!   `NativeInstantNgpNerfModel`, `three_d_hash_grid_encode_fwd`, `three_d_hash_grid_encode_bwd`,
//!   `three_d_nerf_volume_render_fwd`, `three_d_nerf_volume_render_fwd_flat`,
//!   `three_d_nerf_volume_render_bwd`, `three_d_nerf_volume_render_bwd_tensor`
//! - 3D Point Clouds: `NativePointNet2SetAbstraction`

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_3d::ops::{
    gaussian_splat_rasterize_bwd_tensor as rust_gs_bwd_tensor,
    nerf_volume_render_bwd_tensor as rust_nerf_bwd_tensor,
    nerf_volume_render_fwd_tensor as rust_nerf_fwd_tensor,
};
use synop_3d::{
    gaussian_3d_project_splats as rust_project_splats,
    gaussian_splat_rasterize_bwd as rust_gs_bwd_flat,
    gaussian_splat_rasterize_fwd as rust_gs_fwd, hash_grid_encode_bwd as rust_hash_bwd,
    hash_grid_encode_fwd as rust_hash_fwd, nerf_volume_render_bwd as rust_nerf_bwd,
    nerf_volume_render_fwd as rust_nerf_fwd_flat, CameraIntrinsics, GaussianSplat3dScene,
    HashGridConfig, InstantNgpNerfModel, PointNet2SetAbstraction, ProjectedSplatSet,
};
use synop_nn::SplitMix64;

use crate::{compute_err, cpu_ctx, NativeTensor};

fn parse_bg(bg_rgb: Option<Vec<f64>>) -> Result<[f32; 3]> {
    match bg_rgb {
        None => Ok([0.0, 0.0, 0.0]),
        Some(v) if v.len() == 3 => Ok([v[0] as f32, v[1] as f32, v[2] as f32]),
        Some(_) => Err(Error::new(
            Status::InvalidArg,
            "bgRgb must have length 3",
        )),
    }
}

#[napi]
pub struct NativeCameraIntrinsics {
    inner: CameraIntrinsics,
}

#[napi]
impl NativeCameraIntrinsics {
    #[napi(factory)]
    pub fn identity(width: u32, height: u32, focal: f64) -> Self {
        Self {
            inner: CameraIntrinsics::identity(width as usize, height as usize, focal as f32),
        }
    }
    #[napi(getter)]
    pub fn width(&self) -> u32 {
        self.inner.width as u32
    }
    #[napi(getter)]
    pub fn height(&self) -> u32 {
        self.inner.height as u32
    }
    #[napi(getter)]
    pub fn fx(&self) -> f64 {
        self.inner.fx as f64
    }
    #[napi(getter)]
    pub fn fy(&self) -> f64 {
        self.inner.fy as f64
    }
}

#[napi]
#[derive(Clone)]
pub struct NativeProjectedSplatSet {
    inner: ProjectedSplatSet,
}

#[napi]
impl NativeProjectedSplatSet {
    #[napi(getter)]
    pub fn count(&self) -> u32 {
        self.inner.indices.len() as u32
    }
    #[napi(getter)]
    pub fn indices(&self) -> Vec<u32> {
        self.inner.indices.iter().map(|&i| i as u32).collect()
    }
    #[napi(getter)]
    pub fn means2d(&self) -> Float32Array {
        Float32Array::new(self.inner.means2d.clone())
    }
    #[napi(getter)]
    pub fn conics(&self) -> Float32Array {
        Float32Array::new(self.inner.conics.clone())
    }
    #[napi(getter)]
    pub fn colors(&self) -> Float32Array {
        Float32Array::new(self.inner.colors.clone())
    }
    #[napi(getter)]
    pub fn opacities(&self) -> Float32Array {
        Float32Array::new(self.inner.opacities.clone())
    }
    #[napi(getter)]
    pub fn depths(&self) -> Float32Array {
        Float32Array::new(self.inner.depths.clone())
    }
}

#[napi]
pub fn three_d_gaussian_3d_project_splats(
    means3d: Float32Array,
    log_scales: Float32Array,
    quats_wxyz: Float32Array,
    sh_dc: Float32Array,
    opacity_logits: Float32Array,
    cam: &NativeCameraIntrinsics,
) -> Result<NativeProjectedSplatSet> {
    let n = opacity_logits.len();
    if means3d.len() != n * 3
        || log_scales.len() != n * 3
        || quats_wxyz.len() != n * 4
        || sh_dc.len() != n * 3
    {
        return Err(Error::new(
            Status::InvalidArg,
            "gaussian_3d_project_splats: input slice length mismatch",
        ));
    }
    let set = rust_project_splats(
        means3d.as_ref(),
        log_scales.as_ref(),
        quats_wxyz.as_ref(),
        sh_dc.as_ref(),
        opacity_logits.as_ref(),
        &cam.inner,
    );
    Ok(NativeProjectedSplatSet { inner: set })
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn three_d_gaussian_splat_rasterize_fwd(
    means2d: &NativeTensor,
    conics: &NativeTensor,
    colors: &NativeTensor,
    opacities: &NativeTensor,
    height: u32,
    width: u32,
    bg_rgb: Option<Vec<f64>>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let bg = parse_bg(bg_rgb)?;
    let (img, tr) = rust_gs_fwd(
        &ctx,
        means2d.tensor_ref()?,
        conics.tensor_ref()?,
        colors.tensor_ref()?,
        opacities.tensor_ref()?,
        bg,
        height as usize,
        width as usize,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(img),
        NativeTensor::from_inner(tr),
    ])
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn three_d_gaussian_splat_rasterize_bwd(
    d_img: &NativeTensor,
    means2d: &NativeTensor,
    conics: &NativeTensor,
    colors: &NativeTensor,
    opacities: &NativeTensor,
    height: u32,
    width: u32,
    bg_rgb: Option<Vec<f64>>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let bg = parse_bg(bg_rgb)?;
    let (dm, dc, dcol, dop) = rust_gs_bwd_tensor(
        &ctx,
        d_img.tensor_ref()?,
        means2d.tensor_ref()?,
        conics.tensor_ref()?,
        colors.tensor_ref()?,
        opacities.tensor_ref()?,
        bg,
        height as usize,
        width as usize,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(dm),
        NativeTensor::from_inner(dc),
        NativeTensor::from_inner(dcol),
        NativeTensor::from_inner(dop),
    ])
}

#[napi(object)]
pub struct GaussianSplatBwdFlatResult {
    pub d_means2d: Float32Array,
    pub d_conics: Float32Array,
    pub d_colors: Float32Array,
    pub d_opacities: Float32Array,
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn three_d_gaussian_splat_rasterize_bwd_flat(
    d_img: Float32Array,
    means2d: Float32Array,
    conics: Float32Array,
    colors: Float32Array,
    opacities: Float32Array,
    height: u32,
    width: u32,
    bg_rgb: Option<Vec<f64>>,
) -> Result<GaussianSplatBwdFlatResult> {
    let h = height as usize;
    let w = width as usize;
    let n = opacities.len();
    if d_img.len() != h.saturating_mul(w).saturating_mul(3)
        || means2d.len() != n * 2
        || conics.len() != n * 3
        || colors.len() != n * 3
    {
        return Err(Error::new(
            Status::InvalidArg,
            "gaussian_splat_rasterize_bwd_flat: input slice length mismatch",
        ));
    }
    let bg = parse_bg(bg_rgb)?;
    let (dm, dc, dcol, dop) = rust_gs_bwd_flat(
        d_img.as_ref(),
        means2d.as_ref(),
        conics.as_ref(),
        colors.as_ref(),
        opacities.as_ref(),
        bg,
        h,
        w,
    );
    Ok(GaussianSplatBwdFlatResult {
        d_means2d: Float32Array::new(dm),
        d_conics: Float32Array::new(dc),
        d_colors: Float32Array::new(dcol),
        d_opacities: Float32Array::new(dop),
    })
}

#[napi]
pub struct NativeGaussianSplatRenderResult {
    image: synop_compute::DenseTensor,
    transmittance: synop_compute::DenseTensor,
    projected: ProjectedSplatSet,
}

#[napi]
impl NativeGaussianSplatRenderResult {
    #[napi]
    pub fn image(&self) -> NativeTensor {
        NativeTensor::from_inner(self.image.clone())
    }
    #[napi]
    pub fn transmittance(&self) -> NativeTensor {
        NativeTensor::from_inner(self.transmittance.clone())
    }
    #[napi(getter)]
    pub fn projected_count(&self) -> u32 {
        self.projected.indices.len() as u32
    }
    #[napi]
    pub fn projected_splats(&self) -> NativeProjectedSplatSet {
        NativeProjectedSplatSet {
            inner: self.projected.clone(),
        }
    }
}

#[napi]
pub struct NativeGaussianSplat3dScene {
    inner: GaussianSplat3dScene,
}

#[napi]
impl NativeGaussianSplat3dScene {
    #[napi(constructor)]
    pub fn new(num_gaussians: u32, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: GaussianSplat3dScene::new(&ctx, num_gaussians as usize, &mut rng)
                .map_err(compute_err)?,
        })
    }

    #[napi(getter)]
    pub fn num_gaussians(&self) -> u32 {
        self.inner.num_gaussians as u32
    }

    #[napi]
    pub fn render_camera(
        &self,
        cam: &NativeCameraIntrinsics,
        bg_rgb: Option<Vec<f64>>,
    ) -> Result<NativeGaussianSplatRenderResult> {
        let ctx = cpu_ctx()?;
        let bg = parse_bg(bg_rgb)?;
        let (image, transmittance, proj) = self
            .inner
            .render_camera(&ctx, &cam.inner, bg)
            .map_err(compute_err)?;
        Ok(NativeGaussianSplatRenderResult {
            image,
            transmittance,
            projected: proj,
        })
    }

    #[napi]
    pub fn densify_and_prune(
        &mut self,
        grad_norms: Float32Array,
        grad_threshold: Option<f64>,
        min_opacity: Option<f64>,
    ) -> Result<Vec<u32>> {
        let ctx = cpu_ctx()?;
        let (added, pruned) = self
            .inner
            .densify_and_prune(
                &ctx,
                grad_norms.as_ref(),
                grad_threshold.unwrap_or(0.05) as f32,
                min_opacity.unwrap_or(0.01) as f32,
            )
            .map_err(compute_err)?;
        Ok(vec![added as u32, pruned as u32])
    }
}

#[napi]
pub struct NativeHashGridConfig {
    inner: HashGridConfig,
}

#[napi]
impl NativeHashGridConfig {
    #[napi(constructor)]
    pub fn new(
        num_levels: Option<u32>,
        table_size: Option<u32>,
        feat_dim: Option<u32>,
        base_resolution: Option<u32>,
        per_level_scale: Option<f64>,
    ) -> Self {
        Self {
            inner: HashGridConfig {
                num_levels: num_levels.unwrap_or(8) as usize,
                table_size: table_size.unwrap_or(4096) as usize,
                feat_dim: feat_dim.unwrap_or(2) as usize,
                base_resolution: base_resolution.unwrap_or(8),
                per_level_scale: per_level_scale.unwrap_or(1.5) as f32,
            },
        }
    }
    #[napi(getter)]
    pub fn num_levels(&self) -> u32 {
        self.inner.num_levels as u32
    }
    #[napi(getter)]
    pub fn table_size(&self) -> u32 {
        self.inner.table_size as u32
    }
    #[napi(getter)]
    pub fn feat_dim(&self) -> u32 {
        self.inner.feat_dim as u32
    }
    #[napi(getter)]
    pub fn out_dim(&self) -> u32 {
        self.inner.out_dim() as u32
    }
    #[napi]
    pub fn level_resolutions(&self) -> Vec<u32> {
        self.inner.level_resolutions()
    }
}

#[napi]
pub fn three_d_hash_grid_encode_fwd(
    coords: &NativeTensor,
    table: &NativeTensor,
    cfg: &NativeHashGridConfig,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        rust_hash_fwd(&ctx, coords.tensor_ref()?, table.tensor_ref()?, cfg.inner)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn three_d_hash_grid_encode_bwd(
    coords: &NativeTensor,
    d_out: &NativeTensor,
    cfg: &NativeHashGridConfig,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        rust_hash_bwd(&ctx, coords.tensor_ref()?, d_out.tensor_ref()?, cfg.inner)
            .map_err(compute_err)?,
    ))
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn three_d_nerf_volume_render_fwd(
    sigmas: &NativeTensor,
    rgbs: &NativeTensor,
    deltas: &NativeTensor,
    z_vals: &NativeTensor,
    n_rays: u32,
    n_samples: u32,
    bg_rgb: Option<Vec<f64>>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let bg = parse_bg(bg_rgb)?;
    let (rgb, depth, acc, weights) = rust_nerf_fwd_tensor(
        &ctx,
        sigmas.tensor_ref()?,
        rgbs.tensor_ref()?,
        deltas.tensor_ref()?,
        z_vals.tensor_ref()?,
        n_rays as usize,
        n_samples as usize,
        bg,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(rgb),
        NativeTensor::from_inner(depth),
        NativeTensor::from_inner(acc),
        NativeTensor::from_inner(weights),
    ])
}

#[napi(object)]
pub struct NerfVolumeRenderFwdFlatResult {
    pub rgb: Float32Array,
    pub depth: Float32Array,
    pub acc: Float32Array,
    pub weights: Float32Array,
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn three_d_nerf_volume_render_fwd_flat(
    sigmas: Float32Array,
    rgbs: Float32Array,
    deltas: Float32Array,
    z_vals: Float32Array,
    n_rays: u32,
    n_samples: u32,
    bg_rgb: Option<Vec<f64>>,
) -> Result<NerfVolumeRenderFwdFlatResult> {
    let nr = n_rays as usize;
    let ns = n_samples as usize;
    let total = nr.saturating_mul(ns);
    if sigmas.len() != total
        || rgbs.len() != total.saturating_mul(3)
        || deltas.len() != total
        || z_vals.len() != total
    {
        return Err(Error::new(
            Status::InvalidArg,
            "nerf_volume_render_fwd_flat: input slice length mismatch",
        ));
    }
    let bg = parse_bg(bg_rgb)?;
    let (rgb, depth, acc, weights) = rust_nerf_fwd_flat(
        sigmas.as_ref(),
        rgbs.as_ref(),
        deltas.as_ref(),
        z_vals.as_ref(),
        nr,
        ns,
        bg,
    );
    Ok(NerfVolumeRenderFwdFlatResult {
        rgb: Float32Array::new(rgb),
        depth: Float32Array::new(depth),
        acc: Float32Array::new(acc),
        weights: Float32Array::new(weights),
    })
}

#[napi(object)]
pub struct NerfVolumeRenderBwdResult {
    pub d_sigmas: Float32Array,
    pub d_rgbs: Float32Array,
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn three_d_nerf_volume_render_bwd(
    d_rgb: Float32Array,
    sigmas: Float32Array,
    rgbs: Float32Array,
    deltas: Float32Array,
    n_rays: u32,
    n_samples: u32,
    bg_rgb: Option<Vec<f64>>,
) -> Result<NerfVolumeRenderBwdResult> {
    let nr = n_rays as usize;
    let ns = n_samples as usize;
    let total = nr.saturating_mul(ns);
    if d_rgb.len() != nr.saturating_mul(3)
        || sigmas.len() != total
        || rgbs.len() != total.saturating_mul(3)
        || deltas.len() != total
    {
        return Err(Error::new(
            Status::InvalidArg,
            "nerf_volume_render_bwd: input slice length mismatch",
        ));
    }
    let bg = parse_bg(bg_rgb)?;
    let (d_sigmas, d_rgbs) = rust_nerf_bwd(
        d_rgb.as_ref(),
        sigmas.as_ref(),
        rgbs.as_ref(),
        deltas.as_ref(),
        nr,
        ns,
        bg,
    );
    Ok(NerfVolumeRenderBwdResult {
        d_sigmas: Float32Array::new(d_sigmas),
        d_rgbs: Float32Array::new(d_rgbs),
    })
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn three_d_nerf_volume_render_bwd_tensor(
    d_rgb: &NativeTensor,
    sigmas: &NativeTensor,
    rgbs: &NativeTensor,
    deltas: &NativeTensor,
    n_rays: u32,
    n_samples: u32,
    bg_rgb: Option<Vec<f64>>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let bg = parse_bg(bg_rgb)?;
    let (d_sigmas, d_rgbs) = rust_nerf_bwd_tensor(
        &ctx,
        d_rgb.tensor_ref()?,
        sigmas.tensor_ref()?,
        rgbs.tensor_ref()?,
        deltas.tensor_ref()?,
        n_rays as usize,
        n_samples as usize,
        bg,
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(d_sigmas),
        NativeTensor::from_inner(d_rgbs),
    ])
}

#[napi(object)]
pub struct NerfQueryPointsResult {
    pub sigmas: Float32Array,
    pub rgbs: Float32Array,
}

#[napi]
pub struct NativeInstantNgpNerfModel {
    inner: InstantNgpNerfModel,
}

#[napi]
impl NativeInstantNgpNerfModel {
    #[napi(constructor)]
    pub fn new(
        cfg: &NativeHashGridConfig,
        hidden_dim: Option<u32>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: InstantNgpNerfModel::new(
                &ctx,
                cfg.inner,
                hidden_dim.unwrap_or(32) as usize,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn query_points(&self, coords: &NativeTensor) -> Result<NerfQueryPointsResult> {
        let ctx = cpu_ctx()?;
        let (sigmas, rgbs) = self
            .inner
            .query_points(&ctx, coords.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(NerfQueryPointsResult {
            sigmas: Float32Array::new(sigmas),
            rgbs: Float32Array::new(rgbs),
        })
    }

    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn render_rays(
        &self,
        coords: &NativeTensor,
        deltas: Float32Array,
        z_vals: Float32Array,
        n_rays: u32,
        n_samples: u32,
        bg_rgb: Option<Vec<f64>>,
    ) -> Result<Vec<NativeTensor>> {
        let ctx = cpu_ctx()?;
        let bg = parse_bg(bg_rgb)?;
        let (rgb, depth, acc) = self
            .inner
            .render_rays(
                &ctx,
                coords.tensor_ref()?,
                deltas.as_ref(),
                z_vals.as_ref(),
                n_rays as usize,
                n_samples as usize,
                bg,
            )
            .map_err(compute_err)?;
        Ok(vec![
            NativeTensor::from_inner(rgb),
            NativeTensor::from_inner(depth),
            NativeTensor::from_inner(acc),
        ])
    }
}

#[napi]
pub struct NativePointNet2Result {
    centroid_coords: synop_compute::DenseTensor,
    pooled_features: synop_compute::DenseTensor,
    centroid_indices: Vec<u32>,
}

#[napi]
impl NativePointNet2Result {
    #[napi]
    pub fn centroid_coords(&self) -> NativeTensor {
        NativeTensor::from_inner(self.centroid_coords.clone())
    }
    #[napi]
    pub fn pooled_features(&self) -> NativeTensor {
        NativeTensor::from_inner(self.pooled_features.clone())
    }
    #[napi(getter)]
    pub fn centroid_indices(&self) -> Vec<u32> {
        self.centroid_indices.clone()
    }
}

#[napi]
pub struct NativePointNet2SetAbstraction {
    inner: PointNet2SetAbstraction,
}

#[napi]
impl NativePointNet2SetAbstraction {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        num_centroids: u32,
        radius: f64,
        max_samples: u32,
        coord_dim: u32,
        in_feat_dim: u32,
        hidden_dim: u32,
        out_dim: u32,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: PointNet2SetAbstraction::new(
                &ctx,
                num_centroids as usize,
                radius as f32,
                max_samples as usize,
                coord_dim as usize,
                in_feat_dim as usize,
                hidden_dim as usize,
                out_dim as usize,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(
        &self,
        coords: &NativeTensor,
        features: Option<&NativeTensor>,
    ) -> Result<NativePointNet2Result> {
        let ctx = cpu_ctx()?;
        let fref = match features {
            Some(f) => Some(f.tensor_ref()?),
            None => None,
        };
        let (cc, pf, idx) = self
            .inner
            .forward_infer(&ctx, coords.tensor_ref()?, fref)
            .map_err(compute_err)?;
        Ok(NativePointNet2Result {
            centroid_coords: cc,
            pooled_features: pf,
            centroid_indices: idx.into_iter().map(|i| i as u32).collect(),
        })
    }
}
