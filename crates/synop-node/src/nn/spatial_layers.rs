use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::InterpolateMode;
use synop_nn::{
    AdaptiveAvgPool2d, AvgPool2d, BatchNorm1d, BatchNorm2d, Conv3d, ConvTranspose2d, DropPath,
    Dropout, Dropout2d, Flatten, InstanceNorm2d, MaxPool2d, PReLU, Pad2d, PixelShuffle,
    PixelUnshuffle, RunningNormStats, SplitMix64, UnaryModule, Upsample2d,
};

use crate::{NativeTensor, compute_err, cpu_ctx};

use super::helpers::{parse_usize2, parse_usize3, parse_usize4};

// ============================================================================
// Spatial, Norm, Pooling, Padding, Dropout & Activation Layers
// ============================================================================

#[napi]
pub struct NativeBatchNorm1d {
    inner: BatchNorm1d,
}

#[napi]
impl NativeBatchNorm1d {
    #[napi(constructor)]
    pub fn new(num_features: u32, momentum: Option<f64>, eps: Option<f64>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: BatchNorm1d::new(
                &ctx,
                num_features as usize,
                momentum.unwrap_or(0.1) as f32,
                eps.unwrap_or(1e-5) as f32,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            UnaryModule::forward_infer(&self.inner, &ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeBatchNorm2d {
    inner: BatchNorm2d,
}

#[napi]
impl NativeBatchNorm2d {
    #[napi(constructor)]
    pub fn new(num_features: u32, momentum: Option<f64>, eps: Option<f64>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: BatchNorm2d::new(
                &ctx,
                num_features as usize,
                momentum.unwrap_or(0.1) as f32,
                eps.unwrap_or(1e-5) as f32,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            UnaryModule::forward_infer(&self.inner, &ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeInstanceNorm2d {
    inner: InstanceNorm2d,
}

#[napi]
impl NativeInstanceNorm2d {
    #[napi(constructor)]
    pub fn new(num_features: u32, eps: Option<f64>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: InstanceNorm2d::new(&ctx, num_features as usize, eps.unwrap_or(1e-5) as f32)
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            UnaryModule::forward_infer(&self.inner, &ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeRunningNormStats {
    inner: RunningNormStats,
}

#[napi]
impl NativeRunningNormStats {
    #[napi(constructor)]
    pub fn new(num_features: u32) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: RunningNormStats::new(&ctx, num_features as usize).map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn running_mean(&self) -> NativeTensor {
        NativeTensor::from_inner(self.inner.running_mean.clone())
    }

    #[napi]
    pub fn running_var(&self) -> NativeTensor {
        NativeTensor::from_inner(self.inner.running_var.clone())
    }
}

#[napi]
pub struct NativeConv3d {
    inner: Conv3d,
}

#[napi]
impl NativeConv3d {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: u32,
        out_channels: u32,
        kernel_size: Vec<u32>,
        stride: Option<Vec<u32>>,
        padding: Option<Vec<u32>>,
        bias: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let ks = parse_usize3(&kernel_size, "kernel_size")?;
        let st = match stride {
            Some(v) => parse_usize3(&v, "stride")?,
            None => [1, 1, 1],
        };
        let pd = match padding {
            Some(v) => parse_usize3(&v, "padding")?,
            None => [0, 0, 0],
        };
        Ok(Self {
            inner: Conv3d::new(
                &ctx,
                in_channels as usize,
                out_channels as usize,
                ks,
                st,
                pd,
                bias.unwrap_or(true),
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            UnaryModule::forward_infer(&self.inner, &ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeConvTranspose2d {
    inner: ConvTranspose2d,
}

#[napi]
impl NativeConvTranspose2d {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: u32,
        out_channels: u32,
        kernel_size: Vec<u32>,
        stride: Option<Vec<u32>>,
        padding: Option<Vec<u32>>,
        bias: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let ks = parse_usize2(&kernel_size, "kernel_size")?;
        let st = match stride {
            Some(v) => parse_usize2(&v, "stride")?,
            None => [1, 1],
        };
        let pd = match padding {
            Some(v) => parse_usize2(&v, "padding")?,
            None => [0, 0],
        };
        Ok(Self {
            inner: ConvTranspose2d::new(
                &ctx,
                in_channels as usize,
                out_channels as usize,
                ks,
                st,
                pd,
                bias.unwrap_or(true),
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            UnaryModule::forward_infer(&self.inner, &ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeMaxPool2d {
    inner: MaxPool2d,
}

#[napi]
impl NativeMaxPool2d {
    #[napi(constructor)]
    pub fn new(
        kernel: Vec<u32>,
        stride: Option<Vec<u32>>,
        padding: Option<Vec<u32>>,
    ) -> Result<Self> {
        let k = parse_usize2(&kernel, "kernel")?;
        let st = match stride {
            Some(v) => parse_usize2(&v, "stride")?,
            None => k,
        };
        let pd = match padding {
            Some(v) => parse_usize2(&v, "padding")?,
            None => [0, 0],
        };
        Ok(Self {
            inner: MaxPool2d::new(k, st, pd),
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            UnaryModule::forward_infer(&self.inner, &ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeAvgPool2d {
    inner: AvgPool2d,
}

#[napi]
impl NativeAvgPool2d {
    #[napi(constructor)]
    pub fn new(
        kernel: Vec<u32>,
        stride: Option<Vec<u32>>,
        padding: Option<Vec<u32>>,
    ) -> Result<Self> {
        let k = parse_usize2(&kernel, "kernel")?;
        let st = match stride {
            Some(v) => parse_usize2(&v, "stride")?,
            None => k,
        };
        let pd = match padding {
            Some(v) => parse_usize2(&v, "padding")?,
            None => [0, 0],
        };
        Ok(Self {
            inner: AvgPool2d::new(k, st, pd),
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            UnaryModule::forward_infer(&self.inner, &ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeAdaptiveAvgPool2d {
    inner: AdaptiveAvgPool2d,
}

#[napi]
impl NativeAdaptiveAvgPool2d {
    #[napi(constructor)]
    pub fn new(out_hw: Vec<u32>) -> Result<Self> {
        let hw = parse_usize2(&out_hw, "out_hw")?;
        Ok(Self {
            inner: AdaptiveAvgPool2d::new(hw),
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            UnaryModule::forward_infer(&self.inner, &ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeUpsample2d {
    inner: Upsample2d,
}

#[napi]
impl NativeUpsample2d {
    #[napi(constructor)]
    pub fn new(
        out_hw: Vec<u32>,
        mode: Option<String>,
        align_corners: Option<bool>,
    ) -> Result<Self> {
        let hw = parse_usize2(&out_hw, "out_hw")?;
        let m = match mode
            .as_deref()
            .unwrap_or("bilinear")
            .to_ascii_lowercase()
            .as_str()
        {
            "nearest" => InterpolateMode::Nearest,
            "bilinear" => InterpolateMode::Bilinear,
            other => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("unknown upsample mode '{other}'"),
                ))
            }
        };
        Ok(Self {
            inner: Upsample2d::new(hw, m, align_corners.unwrap_or(false)),
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            UnaryModule::forward_infer(&self.inner, &ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativePixelShuffle {
    inner: PixelShuffle,
}

#[napi]
impl NativePixelShuffle {
    #[napi(constructor)]
    pub fn new(upscale_factor: u32) -> Self {
        Self {
            inner: PixelShuffle::new(upscale_factor as usize),
        }
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            UnaryModule::forward_infer(&self.inner, &ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativePixelUnshuffle {
    inner: PixelUnshuffle,
}

#[napi]
impl NativePixelUnshuffle {
    #[napi(constructor)]
    pub fn new(downscale_factor: u32) -> Self {
        Self {
            inner: PixelUnshuffle::new(downscale_factor as usize),
        }
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            UnaryModule::forward_infer(&self.inner, &ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativePad2d {
    inner: Pad2d,
}

#[napi]
impl NativePad2d {
    #[napi(constructor)]
    pub fn new(pad: Vec<u32>, mode: Option<String>) -> Result<Self> {
        let p = parse_usize4(&pad, "pad")?;
        let inner = match mode
            .as_deref()
            .unwrap_or("zero")
            .to_ascii_lowercase()
            .as_str()
        {
            "zero" | "constant" => Pad2d::zero(p),
            "reflect" | "reflection" => Pad2d::reflection(p),
            "replicate" | "replication" => Pad2d::replication(p),
            other => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("unknown pad mode '{other}'"),
                ))
            }
        };
        Ok(Self { inner })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            UnaryModule::forward_infer(&self.inner, &ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeDropout {
    inner: Dropout,
}

#[napi]
impl NativeDropout {
    #[napi(constructor)]
    pub fn new(p: Option<f64>) -> Self {
        Self {
            inner: Dropout {
                p: p.unwrap_or(0.5) as f32,
            },
        }
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            UnaryModule::forward_infer(&self.inner, &ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeDropout2d {
    inner: Dropout2d,
}

#[napi]
impl NativeDropout2d {
    #[napi(constructor)]
    pub fn new(p: Option<f64>) -> Self {
        Self {
            inner: Dropout2d::new(p.unwrap_or(0.5) as f32),
        }
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            UnaryModule::forward_infer(&self.inner, &ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeDropPath {
    inner: DropPath,
}

#[napi]
impl NativeDropPath {
    #[napi(constructor)]
    pub fn new(drop_prob: Option<f64>) -> Self {
        Self {
            inner: DropPath::new(drop_prob.unwrap_or(0.1) as f32),
        }
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            UnaryModule::forward_infer(&self.inner, &ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativePReLU {
    inner: PReLU,
}

#[napi]
impl NativePReLU {
    #[napi(constructor)]
    pub fn new(num_parameters: Option<u32>, init: Option<f64>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: PReLU::new(
                &ctx,
                num_parameters.unwrap_or(1) as usize,
                init.unwrap_or(0.25) as f32,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            UnaryModule::forward_infer(&self.inner, &ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeFlatten {
    inner: Flatten,
}

#[napi]
impl NativeFlatten {
    #[napi(constructor)]
    pub fn new(start_dim: Option<u32>) -> Self {
        Self {
            inner: Flatten {
                start_dim: start_dim.unwrap_or(1) as usize,
            },
        }
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            UnaryModule::forward_infer(&self.inner, &ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}
