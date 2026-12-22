//! Node-API v9 bindings for `synop-nn` deformable attention, 3D video patchify/deconv,
//! diffusion timestep/CFG helpers, and AlphaFold2 FAPE loss.

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_nn::{
    ConvTranspose3d, MSDeformAttnConfig, MultiScaleDeformableAttention, PatchEmbed3d, Rigid3D,
    SinusoidalTimestepEmbed, SplitMix64, Unpatchify3d, cfg_combine as rust_cfg_combine,
    fape_loss as rust_fape_loss,
};

use crate::{NativeTensor, compute_err, cpu_ctx};

#[napi]
pub struct NativeMultiScaleDeformableAttention {
    inner: MultiScaleDeformableAttention,
}
#[napi]
impl NativeMultiScaleDeformableAttention {
    #[napi(constructor)]
    pub fn new(
        d_model: u32,
        n_levels: u32,
        n_heads: u32,
        n_points: u32,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let cfg = MSDeformAttnConfig {
            d_model: d_model as usize,
            n_levels: n_levels as usize,
            n_heads: n_heads as usize,
            n_points: n_points as usize,
        };
        Ok(Self {
            inner: MultiScaleDeformableAttention::new(&ctx, cfg, &mut rng).map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(
        &self,
        query: &NativeTensor,
        reference_points: &NativeTensor,
        input_flatten: &NativeTensor,
        spatial_shapes: Vec<Vec<u32>>,
    ) -> Result<NativeTensor> {
        let mut shapes = Vec::with_capacity(spatial_shapes.len());
        for pair in spatial_shapes {
            if pair.len() != 2 {
                return Err(Error::new(Status::InvalidArg, "spatial_shapes entries must be [H, W]"));
            }
            shapes.push((pair[0] as usize, pair[1] as usize));
        }
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward(&ctx, query.tensor_ref()?, reference_points.tensor_ref()?, input_flatten.tensor_ref()?, &shapes)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeConvTranspose3d {
    inner: ConvTranspose3d,
}
#[napi]
impl NativeConvTranspose3d {
    #[napi(constructor)]
    pub fn new(
        in_channels: u32,
        out_channels: u32,
        kernel_size: Vec<u32>,
        stride: Option<Vec<u32>>,
        padding: Option<Vec<u32>>,
        with_bias: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        if kernel_size.len() != 3 {
            return Err(Error::new(Status::InvalidArg, "kernel_size must have length 3"));
        }
        let s = stride.unwrap_or_else(|| vec![1, 1, 1]);
        let p = padding.unwrap_or_else(|| vec![0, 0, 0]);
        if s.len() != 3 || p.len() != 3 {
            return Err(Error::new(Status::InvalidArg, "stride and padding must have length 3"));
        }
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: ConvTranspose3d::new(
                &ctx,
                in_channels as usize,
                out_channels as usize,
                [kernel_size[0] as usize, kernel_size[1] as usize, kernel_size[2] as usize],
                [s[0] as usize, s[1] as usize, s[2] as usize],
                [p[0] as usize, p[1] as usize, p[2] as usize],
                [0, 0, 0],
                with_bias.unwrap_or(true),
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner.forward(&ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativePatchEmbed3d {
    inner: PatchEmbed3d,
}
#[napi]
impl NativePatchEmbed3d {
    #[napi(constructor)]
    pub fn new(
        in_channels: u32,
        d_model: u32,
        patch_size: Vec<u32>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        if patch_size.len() != 3 {
            return Err(Error::new(Status::InvalidArg, "patch_size must have length 3"));
        }
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: PatchEmbed3d::new(
                &ctx,
                in_channels as usize,
                d_model as usize,
                [patch_size[0] as usize, patch_size[1] as usize, patch_size[2] as usize],
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let (tokens, _) = self.inner.forward(&ctx, x.tensor_ref()?).map_err(compute_err)?;
        Ok(NativeTensor::from_inner(tokens))
    }
}

#[napi]
pub struct NativeUnpatchify3d {
    inner: Unpatchify3d,
}
#[napi]
impl NativeUnpatchify3d {
    #[napi(constructor)]
    pub fn new(
        d_model: u32,
        out_channels: u32,
        patch_size: Vec<u32>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        if patch_size.len() != 3 {
            return Err(Error::new(Status::InvalidArg, "patch_size must have length 3"));
        }
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: Unpatchify3d::new(
                &ctx,
                d_model as usize,
                out_channels as usize,
                [patch_size[0] as usize, patch_size[1] as usize, patch_size[2] as usize],
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, tokens: &NativeTensor, grid: Vec<u32>) -> Result<NativeTensor> {
        if grid.len() != 3 {
            return Err(Error::new(Status::InvalidArg, "grid must have length 3 [gt, gh, gw]"));
        }
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward(&ctx, tokens.tensor_ref()?, [grid[0] as usize, grid[1] as usize, grid[2] as usize])
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeSinusoidalTimestepEmbed {
    inner: SinusoidalTimestepEmbed,
}
#[napi]
impl NativeSinusoidalTimestepEmbed {
    #[napi(constructor)]
    pub fn new(freq_dim: u32, d_out: u32, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: SinusoidalTimestepEmbed::new(&ctx, freq_dim as usize, d_out as usize, &mut rng)
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, timesteps: Vec<f64>) -> Result<NativeTensor> {
        let ts: Vec<f32> = timesteps.into_iter().map(|v| v as f32).collect();
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner.forward(&ctx, &ts).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub fn nn_cfg_combine(
    uncond: &NativeTensor,
    cond: &NativeTensor,
    guidance_scale: f64,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        rust_cfg_combine(&ctx, uncond.tensor_ref()?, cond.tensor_ref()?, guidance_scale as f32)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn nn_fape_loss(
    pred_rot_flat: Vec<f64>,
    pred_trans_flat: Vec<f64>,
    true_rot_flat: Vec<f64>,
    true_trans_flat: Vec<f64>,
    pred_points_flat: Vec<f64>,
    true_points_flat: Vec<f64>,
    clamp_dist: Option<f64>,
    length_scale: Option<f64>,
    eps: Option<f64>,
) -> Result<f64> {
    if pred_rot_flat.is_empty()
        || pred_rot_flat.len() % 9 != 0
        || pred_trans_flat.len() * 3 != pred_rot_flat.len()
        || true_rot_flat.len() != pred_rot_flat.len()
        || true_trans_flat.len() != pred_trans_flat.len()
        || pred_points_flat.is_empty()
        || pred_points_flat.len() % 3 != 0
        || true_points_flat.len() != pred_points_flat.len()
    {
        return Err(Error::new(Status::InvalidArg, "invalid FAPE frame/point buffer lengths"));
    }
    let to_f32 = |v: Vec<f64>| -> Vec<f32> { v.into_iter().map(|x| x as f32).collect() };
    let (pr, pt, tr, tt, pp, tp) = (
        to_f32(pred_rot_flat),
        to_f32(pred_trans_flat),
        to_f32(true_rot_flat),
        to_f32(true_trans_flat),
        to_f32(pred_points_flat),
        to_f32(true_points_flat),
    );
    let pred_frames = Rigid3D {
        rot: pr.chunks_exact(9).map(|c| c.try_into().unwrap_or([0.0; 9])).collect(),
        trans: pt.chunks_exact(3).map(|c| c.try_into().unwrap_or([0.0; 3])).collect(),
    };
    let true_frames = Rigid3D {
        rot: tr.chunks_exact(9).map(|c| c.try_into().unwrap_or([0.0; 9])).collect(),
        trans: tt.chunks_exact(3).map(|c| c.try_into().unwrap_or([0.0; 3])).collect(),
    };
    let pred_pts: Vec<[f32; 3]> = pp.chunks_exact(3).map(|c| c.try_into().unwrap_or([0.0; 3])).collect();
    let true_pts: Vec<[f32; 3]> = tp.chunks_exact(3).map(|c| c.try_into().unwrap_or([0.0; 3])).collect();
    let loss = rust_fape_loss(
        &pred_frames,
        &true_frames,
        &pred_pts,
        &true_pts,
        clamp_dist.unwrap_or(10.0) as f32,
        length_scale.unwrap_or(10.0) as f32,
        eps.unwrap_or(1e-8) as f32,
    )
    .map_err(compute_err)?;
    Ok(loss as f64)
}
