use napi::bindgen_prelude::*;
use napi_derive::napi;
use synop_vision::{VisionPipeline, VisionTransformOp, VisionTransforms};
use crate::{compute_err, cpu_ctx, NativeTensor};

use super::ops::parse_transform_pad_mode;

#[napi]
pub struct NativeMixupCutmixResult {
    images: synop_compute::DenseTensor,
    labels: synop_compute::DenseTensor,
    lam: f64,
}

#[napi]
impl NativeMixupCutmixResult {
    #[napi]
    pub fn images(&self) -> NativeTensor {
        NativeTensor::from_inner(self.images.clone())
    }
    #[napi]
    pub fn labels(&self) -> NativeTensor {
        NativeTensor::from_inner(self.labels.clone())
    }
    #[napi(getter)]
    pub fn lam(&self) -> f64 {
        self.lam
    }
}

#[napi]
pub struct NativeVisionTransforms {}

#[napi]
impl NativeVisionTransforms {
    #[napi]
    pub fn horizontal_flip_nchw(x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            VisionTransforms::horizontal_flip_nchw(&ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }

    #[napi]
    pub fn vertical_flip_nchw(x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            VisionTransforms::vertical_flip_nchw(&ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }

    #[napi]
    pub fn random_horizontal_flip_nchw(
        x: &NativeTensor,
        p: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            VisionTransforms::random_horizontal_flip_nchw(
                &ctx,
                x.tensor_ref()?,
                p.unwrap_or(0.5) as f32,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?,
        ))
    }

    #[napi]
    pub fn random_horizontal_flip(
        x: &NativeTensor,
        p: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<NativeTensor> {
        Self::random_horizontal_flip_nchw(x, p, seed)
    }

    #[napi]
    pub fn random_vertical_flip_nchw(
        x: &NativeTensor,
        p: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            VisionTransforms::random_vertical_flip_nchw(
                &ctx,
                x.tensor_ref()?,
                p.unwrap_or(0.5) as f32,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?,
        ))
    }

    #[napi]
    pub fn random_vertical_flip(
        x: &NativeTensor,
        p: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<NativeTensor> {
        Self::random_vertical_flip_nchw(x, p, seed)
    }

    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn pad_nchw(
        x: &NativeTensor,
        pad_top: u32,
        pad_bottom: u32,
        pad_left: u32,
        pad_right: u32,
        mode: Option<String>,
        fill: Option<f64>,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let pm = parse_transform_pad_mode(
            mode.as_deref().unwrap_or("constant"),
            fill.unwrap_or(0.0) as f32,
        )?;
        Ok(NativeTensor::from_inner(
            VisionTransforms::pad_nchw(
                &ctx,
                x.tensor_ref()?,
                pad_top as usize,
                pad_bottom as usize,
                pad_left as usize,
                pad_right as usize,
                pm,
            )
            .map_err(compute_err)?,
        ))
    }

    #[napi]
    pub fn center_crop_nchw(x: &NativeTensor, out_h: u32, out_w: u32) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            VisionTransforms::center_crop_nchw(&ctx, x.tensor_ref()?, out_h as usize, out_w as usize)
                .map_err(compute_err)?,
        ))
    }

    #[napi]
    pub fn random_crop_nchw(
        x: &NativeTensor,
        out_h: u32,
        out_w: u32,
        seed: Option<BigInt>,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            VisionTransforms::random_crop_nchw(
                &ctx,
                x.tensor_ref()?,
                out_h as usize,
                out_w as usize,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?,
        ))
    }

    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn random_resized_crop_nchw(
        x: &NativeTensor,
        out_h: u32,
        out_w: u32,
        scale_min: Option<f64>,
        scale_max: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            VisionTransforms::random_resized_crop_nchw(
                &ctx,
                x.tensor_ref()?,
                out_h as usize,
                out_w as usize,
                scale_min.unwrap_or(0.08) as f32,
                scale_max.unwrap_or(1.0) as f32,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?,
        ))
    }

    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn color_jitter_nchw(
        x: &NativeTensor,
        brightness: Option<f64>,
        contrast: Option<f64>,
        saturation: Option<f64>,
        hue: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            VisionTransforms::color_jitter_nchw(
                &ctx,
                x.tensor_ref()?,
                brightness.unwrap_or(0.2) as f32,
                contrast.unwrap_or(0.2) as f32,
                saturation.unwrap_or(0.2) as f32,
                hue.unwrap_or(0.1) as f32,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?,
        ))
    }

    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn random_erasing_nchw(
        x: &NativeTensor,
        p: Option<f64>,
        scale_min: Option<f64>,
        scale_max: Option<f64>,
        value: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            VisionTransforms::random_erasing_nchw(
                &ctx,
                x.tensor_ref()?,
                p.unwrap_or(0.5) as f32,
                scale_min.unwrap_or(0.02) as f32,
                scale_max.unwrap_or(0.33) as f32,
                value.unwrap_or(0.0) as f32,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?,
        ))
    }

    #[napi]
    pub fn normalize_image_nchw(
        x: &NativeTensor,
        mean: Float32Array,
        std: Float32Array,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            VisionTransforms::normalize_image_nchw(
                &ctx,
                x.tensor_ref()?,
                mean.as_ref(),
                std.as_ref(),
            )
            .map_err(compute_err)?,
        ))
    }

    #[napi]
    pub fn mixup_cutmix_batch(
        images: &NativeTensor,
        labels: Vec<u32>,
        num_classes: u32,
        use_cutmix: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<NativeMixupCutmixResult> {
        let ctx = cpu_ctx()?;
        let lbls: Vec<usize> = labels.into_iter().map(|v| v as usize).collect();
        let (img, lbl, lam) = VisionTransforms::mixup_cutmix_batch(
            &ctx,
            images.tensor_ref()?,
            &lbls,
            num_classes as usize,
            use_cutmix.unwrap_or(false),
            seed.map_or(42u64, |b| b.get_u64().1),
        )
        .map_err(compute_err)?;
        Ok(NativeMixupCutmixResult {
            images: img,
            labels: lbl,
            lam: lam as f64,
        })
    }

    #[napi]
    pub fn mixup_nchw(
        images: &NativeTensor,
        labels: Vec<u32>,
        num_classes: u32,
        seed: Option<BigInt>,
    ) -> Result<NativeMixupCutmixResult> {
        Self::mixup_cutmix_batch(images, labels, num_classes, Some(false), seed)
    }

    #[napi]
    pub fn cutmix_nchw(
        images: &NativeTensor,
        labels: Vec<u32>,
        num_classes: u32,
        seed: Option<BigInt>,
    ) -> Result<NativeMixupCutmixResult> {
        Self::mixup_cutmix_batch(images, labels, num_classes, Some(true), seed)
    }
}

#[napi]
pub struct NativeVisionPipeline {
    inner: VisionPipeline,
}

#[napi]
impl NativeVisionPipeline {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            inner: VisionPipeline::new(Vec::new()),
        }
    }
    #[napi]
    pub fn add_horizontal_flip(&mut self) {
        self.inner.ops.push(VisionTransformOp::HorizontalFlip);
    }
    #[napi]
    pub fn add_vertical_flip(&mut self) {
        self.inner.ops.push(VisionTransformOp::VerticalFlip);
    }
    #[napi]
    pub fn add_random_horizontal_flip(&mut self, p: Option<f64>) {
        self.inner.ops.push(VisionTransformOp::RandomHorizontalFlip {
            p: p.unwrap_or(0.5) as f32,
        });
    }
    #[napi]
    pub fn add_random_vertical_flip(&mut self, p: Option<f64>) {
        self.inner.ops.push(VisionTransformOp::RandomVerticalFlip {
            p: p.unwrap_or(0.5) as f32,
        });
    }
    #[napi]
    pub fn add_center_crop(&mut self, out_h: u32, out_w: u32) {
        self.inner.ops.push(VisionTransformOp::CenterCrop {
            out_h: out_h as usize,
            out_w: out_w as usize,
        });
    }
    #[napi]
    pub fn add_random_crop(&mut self, out_h: u32, out_w: u32) {
        self.inner.ops.push(VisionTransformOp::RandomCrop {
            out_h: out_h as usize,
            out_w: out_w as usize,
        });
    }
    #[napi]
    pub fn add_random_resized_crop(
        &mut self,
        out_h: u32,
        out_w: u32,
        scale_min: Option<f64>,
        scale_max: Option<f64>,
    ) {
        self.inner.ops.push(VisionTransformOp::RandomResizedCrop {
            out_h: out_h as usize,
            out_w: out_w as usize,
            scale_min: scale_min.unwrap_or(0.08) as f32,
            scale_max: scale_max.unwrap_or(1.0) as f32,
        });
    }
    #[napi]
    pub fn add_color_jitter(
        &mut self,
        brightness: Option<f64>,
        contrast: Option<f64>,
        saturation: Option<f64>,
        hue: Option<f64>,
    ) {
        self.inner.ops.push(VisionTransformOp::ColorJitter {
            brightness: brightness.unwrap_or(0.2) as f32,
            contrast: contrast.unwrap_or(0.2) as f32,
            saturation: saturation.unwrap_or(0.2) as f32,
            hue: hue.unwrap_or(0.1) as f32,
        });
    }
    #[napi]
    pub fn add_random_erasing(
        &mut self,
        p: Option<f64>,
        scale_min: Option<f64>,
        scale_max: Option<f64>,
        value: Option<f64>,
    ) {
        self.inner.ops.push(VisionTransformOp::RandomErasing {
            p: p.unwrap_or(0.5) as f32,
            scale_min: scale_min.unwrap_or(0.02) as f32,
            scale_max: scale_max.unwrap_or(0.33) as f32,
            value: value.unwrap_or(0.0) as f32,
        });
    }
    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn add_pad(
        &mut self,
        pad_top: u32,
        pad_bottom: u32,
        pad_left: u32,
        pad_right: u32,
        mode: Option<String>,
        fill: Option<f64>,
    ) -> Result<()> {
        let pm = parse_transform_pad_mode(
            mode.as_deref().unwrap_or("constant"),
            fill.unwrap_or(0.0) as f32,
        )?;
        self.inner.ops.push(VisionTransformOp::Pad {
            pad_top: pad_top as usize,
            pad_bottom: pad_bottom as usize,
            pad_left: pad_left as usize,
            pad_right: pad_right as usize,
            mode: pm,
        });
        Ok(())
    }
    #[napi]
    pub fn add_normalize(&mut self, mean: Float32Array, std: Float32Array) {
        self.inner.ops.push(VisionTransformOp::Normalize {
            mean: mean.as_ref().to_vec(),
            std: std.as_ref().to_vec(),
        });
    }
    #[napi(getter)]
    pub fn num_ops(&self) -> u32 {
        self.inner.ops.len() as u32
    }
    #[napi]
    pub fn apply(&self, x: &NativeTensor, seed: Option<BigInt>) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .apply(&ctx, x.tensor_ref()?, seed.map_or(42u64, |b| b.get_u64().1))
                .map_err(compute_err)?,
        ))
    }
}

impl Default for NativeVisionPipeline {
    fn default() -> Self {
        Self::new()
    }
}
