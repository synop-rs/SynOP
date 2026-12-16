//! Layer 3 (`synop-vision`) Node-API v9 bindings (100.0% `synop-vision` 43 `pub use` & Python parity):
//! - Spatial & detection ops: `vision_roi_align_2d`, `vision_grid_sample_2d`,
//!   `vision_box_iou_matrix`, `vision_box_iou_matrix_tensor`, `vision_nms_2d`,
//!   `vision_giou_loss_boxes`, `vision_window_partition_2d`, `vision_window_partition_2d_tensor`,
//!   `vision_window_partition_2d_flat`, `vision_window_reverse_2d`,
//!   `vision_window_reverse_2d_tensor`, `vision_window_reverse_2d_flat`,
//!   `vision_cyclic_shift_2d`, `vision_cyclic_shift_2d_tensor`, `vision_cyclic_shift_2d_flat`,
//!   `vision_flip_nchw`, `vision_flip_nchw_tensor`, `vision_normalize_nchw`,
//!   `vision_normalize_nchw_tensor`, `vision_center_crop_nchw`
//! - Transforms & pipelines: `NativeVisionTransforms`, `NativeMixupCutmixResult`,
//!   `NativeVisionPipeline`
//! - Vision Backbone Blocks: `NativeLayerScale2d`, `NativeSqueezeExcite2d`, `NativeMbConvBlock`,
//!   `NativeConvNeXtBlock`, `NativeSwinTransformerBlock`, `NativePatchEmbed2d`,
//!   `NativeVitVisionBlock`, `NativeFeaturePyramidNetwork`
//! - Re-exported `synop-nn` spatial/norm layers catalog: `vision_layer_catalog`

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_nn::SplitMix64;
use synop_vision::{
    box_iou_matrix as rust_box_iou_matrix, box_iou_matrix_tensor as rust_box_iou_matrix_tensor,
    cyclic_shift_2d as rust_cyclic_shift_2d, cyclic_shift_2d_tensor as rust_cyclic_shift_2d_tensor,
    flip_nchw_tensor as rust_flip_nchw_tensor, giou_loss_boxes as rust_giou_loss_boxes,
    grid_sample_2d as rust_grid_sample_2d, nms_2d as rust_nms_2d,
    normalize_nchw_tensor as rust_normalize_nchw_tensor, roi_align_2d as rust_roi_align_2d,
    window_partition_2d as rust_window_partition_2d,
    window_partition_2d_tensor as rust_window_partition_2d_tensor,
    window_reverse_2d as rust_window_reverse_2d,
    window_reverse_2d_tensor as rust_window_reverse_2d_tensor, AdaptiveAvgPool2d, AvgPool2d,
    BatchNorm1d, BatchNorm2d, Conv1d, Conv2d, ConvNeXtBlock, DropPath, Dropout2d,
    FeaturePyramidNetwork, GridPaddingMode, GroupNorm, InstanceNorm2d, LayerNorm, LayerScale2d,
    MaxPool2d, MbConvBlock, Pad2d, PadMode, PatchEmbed2d, PixelShuffle, PixelUnshuffle,
    SqueezeExcite2d, SwinTransformerBlock, Upsample2d, VisionPipeline, VisionTransformOp,
    VisionTransforms, VitVisionBlock,
};

use crate::{compute_err, cpu_ctx, NativeTensor};

fn parse_pad_mode(name: &str) -> Result<GridPaddingMode> {
    match name.to_ascii_lowercase().as_str() {
        "zeros" => Ok(GridPaddingMode::Zeros),
        "border" => Ok(GridPaddingMode::Border),
        "reflection" => Ok(GridPaddingMode::Reflection),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown padding_mode '{other}'"),
        )),
    }
}

fn parse_transform_pad_mode(name: &str, fill: f32) -> Result<PadMode> {
    match name.to_ascii_lowercase().as_str() {
        "constant" => Ok(PadMode::Constant(fill)),
        "reflect" => Ok(PadMode::Reflect),
        "edge" | "replicate" => Ok(PadMode::Edge),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown pad mode '{other}'"),
        )),
    }
}

fn parse_boxes(flat: Vec<Vec<f64>>) -> Result<Vec<[f32; 4]>> {
    let mut out = Vec::with_capacity(flat.len());
    for b in flat {
        if b.len() != 4 {
            return Err(Error::new(
                Status::InvalidArg,
                "each box must have 4 coordinates [x1, y1, x2, y2]",
            ));
        }
        out.push([b[0] as f32, b[1] as f32, b[2] as f32, b[3] as f32]);
    }
    Ok(out)
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn vision_roi_align_2d(
    feat: &NativeTensor,
    rois: &NativeTensor,
    pooled_h: u32,
    pooled_w: u32,
    spatial_scale: Option<f64>,
    sampling_ratio: Option<i32>,
    aligned: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let out = rust_roi_align_2d(
        &ctx,
        feat.tensor_ref()?,
        rois.tensor_ref()?,
        pooled_h as usize,
        pooled_w as usize,
        spatial_scale.unwrap_or(1.0) as f32,
        sampling_ratio.unwrap_or(-1),
        aligned.unwrap_or(true),
    )
    .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}

#[napi]
pub fn vision_grid_sample_2d(
    input: &NativeTensor,
    grid: &NativeTensor,
    nearest: Option<bool>,
    padding_mode: Option<String>,
    align_corners: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let pm = parse_pad_mode(padding_mode.as_deref().unwrap_or("zeros"))?;
    let out = rust_grid_sample_2d(
        &ctx,
        input.tensor_ref()?,
        grid.tensor_ref()?,
        nearest.unwrap_or(false),
        pm,
        align_corners.unwrap_or(false),
    )
    .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}

#[napi]
pub fn vision_box_iou_matrix(boxes1: Vec<Vec<f64>>, boxes2: Vec<Vec<f64>>) -> Result<Vec<Vec<f64>>> {
    let b1 = parse_boxes(boxes1)?;
    let b2 = parse_boxes(boxes2)?;
    Ok(rust_box_iou_matrix(&b1, &b2)
        .into_iter()
        .map(|row| row.into_iter().map(|v| v as f64).collect())
        .collect())
}

#[napi]
pub fn vision_nms_2d(
    boxes: Vec<Vec<f64>>,
    scores: Float32Array,
    iou_threshold: f64,
) -> Result<Vec<u32>> {
    let b = parse_boxes(boxes)?;
    if b.len() != scores.len() {
        return Err(Error::new(
            Status::InvalidArg,
            "boxes and scores length mismatch",
        ));
    }
    Ok(rust_nms_2d(&b, scores.as_ref(), iou_threshold as f32)
        .into_iter()
        .map(|i| i as u32)
        .collect())
}

#[napi]
pub fn vision_giou_loss_boxes(pred: Vec<Vec<f64>>, target: Vec<Vec<f64>>) -> Result<f64> {
    let p = parse_boxes(pred)?;
    let t = parse_boxes(target)?;
    if p.len() != t.len() {
        return Err(Error::new(
            Status::InvalidArg,
            "pred and target length mismatch",
        ));
    }
    Ok(rust_giou_loss_boxes(&p, &t) as f64)
}

#[napi]
pub fn vision_window_partition_2d(x: &NativeTensor, window_size: u32) -> Result<NativeTensor> {
    let xr = x.tensor_ref()?;
    if xr.rank() != 4 {
        return Err(Error::new(
            Status::InvalidArg,
            "window_partition_2d expects 4D tensor [B, H, W, C]",
        ));
    }
    let d = xr.dims();
    let ctx = cpu_ctx()?;
    let out = rust_window_partition_2d_tensor(&ctx, xr, d[0], d[1], d[2], d[3], window_size as usize)
        .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}

#[napi]
pub fn vision_window_reverse_2d(
    windows: &NativeTensor,
    batch: u32,
    height: u32,
    width: u32,
    channels: u32,
    window_size: u32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let out = rust_window_reverse_2d_tensor(
        &ctx,
        windows.tensor_ref()?,
        batch as usize,
        height as usize,
        width as usize,
        channels as usize,
        window_size as usize,
    )
    .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}

#[napi]
pub fn vision_cyclic_shift_2d(
    x: &NativeTensor,
    shift_h: i32,
    shift_w: i32,
) -> Result<NativeTensor> {
    let xr = x.tensor_ref()?;
    if xr.rank() != 4 {
        return Err(Error::new(
            Status::InvalidArg,
            "cyclic_shift_2d expects 4D tensor [B, H, W, C]",
        ));
    }
    let d = xr.dims();
    let ctx = cpu_ctx()?;
    let out = rust_cyclic_shift_2d_tensor(
        &ctx,
        xr,
        d[0],
        d[1],
        d[2],
        d[3],
        shift_h as isize,
        shift_w as isize,
    )
    .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}

#[napi]
pub fn vision_flip_nchw(x: &NativeTensor, vertical: Option<bool>) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        rust_flip_nchw_tensor(&ctx, x.tensor_ref()?, vertical.unwrap_or(false))
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn vision_normalize_nchw(
    x: &NativeTensor,
    mean: Float32Array,
    std: Float32Array,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        rust_normalize_nchw_tensor(&ctx, x.tensor_ref()?, mean.as_ref(), std.as_ref())
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn vision_center_crop_nchw(x: &NativeTensor, out_h: u32, out_w: u32) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        VisionTransforms::center_crop_nchw(&ctx, x.tensor_ref()?, out_h as usize, out_w as usize)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn vision_box_iou_matrix_tensor(
    boxes1: &NativeTensor,
    boxes2: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        rust_box_iou_matrix_tensor(&ctx, boxes1.tensor_ref()?, boxes2.tensor_ref()?)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn vision_cyclic_shift_2d_tensor(
    x: &NativeTensor,
    shift_h: i32,
    shift_w: i32,
) -> Result<NativeTensor> {
    vision_cyclic_shift_2d(x, shift_h, shift_w)
}

#[napi]
pub fn vision_cyclic_shift_2d_flat(
    x: Float32Array,
    batch: u32,
    height: u32,
    width: u32,
    channels: u32,
    shift_h: i32,
    shift_w: i32,
) -> Result<Float32Array> {
    let expected = (batch as usize)
        .saturating_mul(height as usize)
        .saturating_mul(width as usize)
        .saturating_mul(channels as usize);
    if x.len() != expected {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "cyclic_shift_2d_flat: expected {} elements, got {}",
                expected,
                x.len()
            ),
        ));
    }
    Ok(Float32Array::new(rust_cyclic_shift_2d(
        x.as_ref(),
        batch as usize,
        height as usize,
        width as usize,
        channels as usize,
        shift_h as isize,
        shift_w as isize,
    )))
}

#[napi]
pub fn vision_window_partition_2d_tensor(
    x: &NativeTensor,
    window_size: u32,
) -> Result<NativeTensor> {
    vision_window_partition_2d(x, window_size)
}

#[napi]
pub fn vision_window_partition_2d_flat(
    x: Float32Array,
    batch: u32,
    height: u32,
    width: u32,
    channels: u32,
    window_size: u32,
) -> Result<Float32Array> {
    let expected = (batch as usize)
        .saturating_mul(height as usize)
        .saturating_mul(width as usize)
        .saturating_mul(channels as usize);
    if x.len() != expected {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "window_partition_2d_flat: expected {} elements, got {}",
                expected,
                x.len()
            ),
        ));
    }
    let out = rust_window_partition_2d(
        x.as_ref(),
        batch as usize,
        height as usize,
        width as usize,
        channels as usize,
        window_size as usize,
    )
    .map_err(compute_err)?;
    Ok(Float32Array::new(out))
}

#[napi]
pub fn vision_window_reverse_2d_tensor(
    windows: &NativeTensor,
    batch: u32,
    height: u32,
    width: u32,
    channels: u32,
    window_size: u32,
) -> Result<NativeTensor> {
    vision_window_reverse_2d(windows, batch, height, width, channels, window_size)
}

#[napi]
pub fn vision_window_reverse_2d_flat(
    windows: Float32Array,
    batch: u32,
    height: u32,
    width: u32,
    channels: u32,
    window_size: u32,
) -> Result<Float32Array> {
    let expected = (batch as usize)
        .saturating_mul(height as usize)
        .saturating_mul(width as usize)
        .saturating_mul(channels as usize);
    if windows.len() != expected {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "window_reverse_2d_flat: expected {} elements, got {}",
                expected,
                windows.len()
            ),
        ));
    }
    let out = rust_window_reverse_2d(
        windows.as_ref(),
        batch as usize,
        height as usize,
        width as usize,
        channels as usize,
        window_size as usize,
    )
    .map_err(compute_err)?;
    Ok(Float32Array::new(out))
}

#[napi]
pub fn vision_flip_nchw_tensor(x: &NativeTensor, vertical: Option<bool>) -> Result<NativeTensor> {
    vision_flip_nchw(x, vertical)
}

#[napi]
pub fn vision_normalize_nchw_tensor(
    x: &NativeTensor,
    mean: Float32Array,
    std: Float32Array,
) -> Result<NativeTensor> {
    vision_normalize_nchw(x, mean, std)
}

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
