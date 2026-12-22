use napi::bindgen_prelude::*;
use napi_derive::napi;
use synop_nn::SplitMix64;
use synop_vision::{
    AdaptiveAvgPool2d,
    AvgPool2d,
    BatchNorm1d,
    BatchNorm2d,
    Conv1d,
    Conv2d,
    ConvNeXtBlock,
    DropPath,
    Dropout2d,
    FeaturePyramidNetwork,
    GridPaddingMode,
    GroupNorm,
    InstanceNorm2d,
    LayerNorm,
    LayerScale2d,
    MaxPool2d,
    MbConvBlock,
    Pad2d,
    PadMode,
    PatchEmbed2d,
    PixelShuffle,
    PixelUnshuffle,
    SqueezeExcite2d,
    SwinTransformerBlock,
    Upsample2d,
    VisionPipeline,
    VisionTransformOp,
    VisionTransforms,
    VitVisionBlock,
};
use crate::{compute_err, cpu_ctx, NativeTensor};

#[napi]
pub struct NativeLayerScale2d {
    inner: LayerScale2d,
}
#[napi]
impl NativeLayerScale2d {
    #[napi(constructor)]
    pub fn new(channels: u32, init_value: Option<f64>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: LayerScale2d::new(&ctx, channels as usize, init_value.unwrap_or(1e-6) as f32)
                .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward_nchw(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_nchw(&ctx, x.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
    #[napi]
    pub fn forward_last_dim(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_last_dim(&ctx, x.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeSqueezeExcite2d {
    inner: SqueezeExcite2d,
}
#[napi]
impl NativeSqueezeExcite2d {
    #[napi(constructor)]
    pub fn new(channels: u32, rd_ratio: Option<f64>, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: SqueezeExcite2d::new(
                &ctx,
                channels as usize,
                rd_ratio.unwrap_or(0.25) as f32,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(&ctx, x.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeMbConvBlock {
    inner: MbConvBlock,
}
#[napi]
impl NativeMbConvBlock {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: u32,
        out_channels: u32,
        expand_ratio: Option<u32>,
        kernel_size: Option<u32>,
        stride: Option<u32>,
        se_ratio: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: MbConvBlock::new(
                &ctx,
                in_channels as usize,
                out_channels as usize,
                expand_ratio.unwrap_or(4) as usize,
                kernel_size.unwrap_or(3) as usize,
                stride.unwrap_or(1) as usize,
                se_ratio.unwrap_or(0.25) as f32,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(&ctx, x.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeConvNeXtBlock {
    inner: ConvNeXtBlock,
}
#[napi]
impl NativeConvNeXtBlock {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        channels: u32,
        grid_h: u32,
        grid_w: u32,
        kernel_size: Option<u32>,
        mlp_ratio: Option<u32>,
        layer_scale_init: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: ConvNeXtBlock::new(
                &ctx,
                channels as usize,
                grid_h as usize,
                grid_w as usize,
                kernel_size.unwrap_or(7) as usize,
                mlp_ratio.unwrap_or(4) as usize,
                layer_scale_init.unwrap_or(1e-6) as f32,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_nchw(&ctx, x.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeSwinTransformerBlock {
    inner: SwinTransformerBlock,
}
#[napi]
impl NativeSwinTransformerBlock {
    #[napi(constructor)]
    pub fn new(
        dim: u32,
        num_heads: u32,
        window_size: u32,
        shift_size: Option<u32>,
        mlp_ratio: Option<u32>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: SwinTransformerBlock::new(
                &ctx,
                dim as usize,
                num_heads as usize,
                window_size as usize,
                shift_size.unwrap_or(0) as usize,
                mlp_ratio.unwrap_or(4) as usize,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward_nhwc(
        &self,
        x: &NativeTensor,
        b: u32,
        h: u32,
        w: u32,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_nhwc(&ctx, x.tensor_ref()?, b as usize, h as usize, w as usize)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativePatchEmbed2d {
    inner: PatchEmbed2d,
}
#[napi]
impl NativePatchEmbed2d {
    #[napi(constructor)]
    pub fn new(
        in_chans: u32,
        embed_dim: u32,
        patch_size: u32,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: PatchEmbed2d::new(
                &ctx,
                in_chans as usize,
                embed_dim as usize,
                patch_size as usize,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(&ctx, x.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeVitVisionBlock {
    inner: VitVisionBlock,
}
#[napi]
impl NativeVitVisionBlock {
    #[napi(constructor)]
    pub fn new(
        dim: u32,
        num_heads: u32,
        mlp_ratio: Option<u32>,
        layer_scale_init: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: VitVisionBlock::new(
                &ctx,
                dim as usize,
                num_heads as usize,
                mlp_ratio.unwrap_or(4) as usize,
                layer_scale_init.unwrap_or(1e-5) as f32,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_tokens(&ctx, x.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeFeaturePyramidNetwork {
    inner: FeaturePyramidNetwork,
}
#[napi]
impl NativeFeaturePyramidNetwork {
    #[napi(constructor)]
    pub fn new(
        in_channels_list: Vec<u32>,
        out_channels: u32,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let ch: Vec<usize> = in_channels_list.into_iter().map(|c| c as usize).collect();
        Ok(Self {
            inner: FeaturePyramidNetwork::new(&ctx, &ch, out_channels as usize, &mut rng)
                .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward_pyramid(&self, features: Vec<&NativeTensor>) -> Result<Vec<NativeTensor>> {
        let ctx = cpu_ctx()?;
        let mut refs = Vec::with_capacity(features.len());
        for f in &features {
            refs.push(f.tensor_ref()?);
        }
        let outs = self
            .inner
            .forward_pyramid(&ctx, &refs)
            .map_err(compute_err)?;
        Ok(outs.into_iter().map(NativeTensor::from_inner).collect())
    }
}

#[napi(object)]
pub struct VisionLayerCatalog {
    pub exported_symbol_count: u32,
    pub blocks: Vec<String>,
    pub reexported_nn_layers: Vec<String>,
    pub pad_modes: Vec<String>,
    pub grid_padding_modes: Vec<String>,
}

/// Returns the live `synop-vision` catalog covering all 43 `pub use` symbols
/// (including the 16 `synop-nn` spatial/normalization layers exposed via `nn.rs`).
#[napi]
#[allow(clippy::type_complexity)]
pub fn vision_layer_catalog() -> VisionLayerCatalog {
    let _witness: Option<(
        (
            AdaptiveAvgPool2d,
            AvgPool2d,
            BatchNorm1d,
            BatchNorm2d,
            Conv1d,
            Conv2d,
            DropPath,
            Dropout2d,
        ),
        (
            GroupNorm,
            InstanceNorm2d,
            LayerNorm,
            MaxPool2d,
            Pad2d,
            PixelShuffle,
            PixelUnshuffle,
            Upsample2d,
        ),
        (
            ConvNeXtBlock,
            FeaturePyramidNetwork,
            LayerScale2d,
            MbConvBlock,
            PatchEmbed2d,
            SqueezeExcite2d,
            SwinTransformerBlock,
            VitVisionBlock,
        ),
        (GridPaddingMode, PadMode, VisionPipeline, VisionTransformOp, VisionTransforms),
    )> = None;

    VisionLayerCatalog {
        exported_symbol_count: 43,
        blocks: vec![
            "LayerScale2d".to_string(),
            "SqueezeExcite2d".to_string(),
            "MbConvBlock".to_string(),
            "ConvNeXtBlock".to_string(),
            "SwinTransformerBlock".to_string(),
            "PatchEmbed2d".to_string(),
            "VitVisionBlock".to_string(),
            "FeaturePyramidNetwork".to_string(),
        ],
        reexported_nn_layers: vec![
            "AdaptiveAvgPool2d".to_string(),
            "AvgPool2d".to_string(),
            "BatchNorm1d".to_string(),
            "BatchNorm2d".to_string(),
            "Conv1d".to_string(),
            "Conv2d".to_string(),
            "DropPath".to_string(),
            "Dropout2d".to_string(),
            "GroupNorm".to_string(),
            "InstanceNorm2d".to_string(),
            "LayerNorm".to_string(),
            "MaxPool2d".to_string(),
            "Pad2d".to_string(),
            "PixelShuffle".to_string(),
            "PixelUnshuffle".to_string(),
            "Upsample2d".to_string(),
        ],
        pad_modes: vec![
            "constant".to_string(),
            "reflect".to_string(),
            "edge".to_string(),
        ],
        grid_padding_modes: vec![
            "zeros".to_string(),
            "border".to_string(),
            "reflection".to_string(),
        ],
    }
}
