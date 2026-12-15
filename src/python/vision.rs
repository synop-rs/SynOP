//! Layer 3 (`synop-vision`) PyO3 bindings exposed as `synop._core.vision`:
//! - Spatial & detection ops: `roi_align_2d`, `grid_sample_2d`, `box_iou_matrix`, `nms_2d`,
//!   `giou_loss_boxes`, `window_partition_2d`, `window_reverse_2d`, `cyclic_shift_2d`,
//!   `flip_nchw_tensor`, `normalize_nchw_tensor`
//! - `VisionTransforms`: horizontal/vertical flip, random flip, pad, center/random/resized crop,
//!   color jitter, random erasing, normalize, Mixup/CutMix
//! - Vision Backbone Blocks: `LayerScale2d`, `SqueezeExcite2d`, `MbConvBlock`, `ConvNeXtBlock`,
//!   `SwinTransformerBlock`, `PatchEmbed2d`, `VitVisionBlock`, `FeaturePyramidNetwork`

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use synop_compute::ComputeError;
use synop_nn::SplitMix64;
use synop_vision::{
    box_iou_matrix as rust_box_iou_matrix, box_iou_matrix_tensor as rust_box_iou_matrix_tensor,
    cyclic_shift_2d as rust_cyclic_shift_2d, cyclic_shift_2d_tensor as rust_cyclic_shift_2d_tensor,
    flip_nchw_tensor as rust_flip_nchw_tensor, giou_loss_boxes as rust_giou_loss_boxes,
    grid_sample_2d as rust_grid_sample_2d, nms_2d as rust_nms_2d,
    normalize_nchw_tensor as rust_normalize_nchw_tensor, roi_align_2d as rust_roi_align_2d,
    window_partition_2d_tensor as rust_window_partition_2d_tensor,
    window_reverse_2d_tensor as rust_window_reverse_2d_tensor, ConvNeXtBlock,
    FeaturePyramidNetwork, GridPaddingMode, LayerScale2d, MbConvBlock, PadMode, PatchEmbed2d,
    SqueezeExcite2d, SwinTransformerBlock, VisionPipeline, VisionTransformOp, VisionTransforms,
    VitVisionBlock,
};

use super::{cpu_ctx, PyTensor};

fn compute_err(e: ComputeError) -> PyErr {
    match e {
        ComputeError::InvalidArgument(_) => PyValueError::new_err(format!("{e:?}")),
        _ => PyRuntimeError::new_err(format!("{e:?}")),
    }
}

fn parse_pad_mode(name: &str) -> PyResult<GridPaddingMode> {
    match name.to_ascii_lowercase().as_str() {
        "zeros" => Ok(GridPaddingMode::Zeros),
        "border" => Ok(GridPaddingMode::Border),
        "reflection" => Ok(GridPaddingMode::Reflection),
        other => Err(PyValueError::new_err(format!(
            "unknown padding_mode '{other}' (expected 'zeros', 'border', 'reflection')"
        ))),
    }
}

fn parse_transform_pad_mode(name: &str, fill: f32) -> PyResult<PadMode> {
    match name.to_ascii_lowercase().as_str() {
        "constant" => Ok(PadMode::Constant(fill)),
        "reflect" => Ok(PadMode::Reflect),
        "edge" | "replicate" => Ok(PadMode::Edge),
        other => Err(PyValueError::new_err(format!(
            "unknown pad mode '{other}' (expected 'constant', 'reflect', 'edge')"
        ))),
    }
}

// ============================================================================
// Spatial & Detection Ops
// ============================================================================

#[pyfunction]
#[pyo3(signature = (feat, rois, pooled_h, pooled_w, spatial_scale=1.0, sampling_ratio=-1, aligned=true))]
fn roi_align_2d(
    feat: &PyTensor,
    rois: &PyTensor,
    pooled_h: usize,
    pooled_w: usize,
    spatial_scale: f32,
    sampling_ratio: i32,
    aligned: bool,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let out = rust_roi_align_2d(
        &ctx,
        &feat.inner,
        &rois.inner,
        pooled_h,
        pooled_w,
        spatial_scale,
        sampling_ratio,
        aligned,
    )
    .map_err(compute_err)?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (input, grid, nearest=false, padding_mode="zeros", align_corners=false))]
fn grid_sample_2d(
    input: &PyTensor,
    grid: &PyTensor,
    nearest: bool,
    padding_mode: &str,
    align_corners: bool,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let pm = parse_pad_mode(padding_mode)?;
    let out = rust_grid_sample_2d(&ctx, &input.inner, &grid.inner, nearest, pm, align_corners)
        .map_err(compute_err)?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn box_iou_matrix(boxes1: Vec<[f32; 4]>, boxes2: Vec<[f32; 4]>) -> Vec<Vec<f32>> {
    rust_box_iou_matrix(&boxes1, &boxes2)
}

#[pyfunction]
fn nms_2d(boxes: Vec<[f32; 4]>, scores: Vec<f32>, iou_threshold: f32) -> PyResult<Vec<usize>> {
    if boxes.len() != scores.len() {
        return Err(PyValueError::new_err("boxes and scores length mismatch"));
    }
    Ok(rust_nms_2d(&boxes, &scores, iou_threshold))
}

#[pyfunction]
fn giou_loss_boxes(pred: Vec<[f32; 4]>, target: Vec<[f32; 4]>) -> PyResult<f32> {
    if pred.len() != target.len() {
        return Err(PyValueError::new_err("pred and target length mismatch"));
    }
    Ok(rust_giou_loss_boxes(&pred, &target))
}

#[pyfunction]
fn window_partition_2d(x: &PyTensor, window_size: usize) -> PyResult<PyTensor> {
    if x.inner.rank() != 4 {
        return Err(PyValueError::new_err(
            "window_partition_2d expects 4D tensor [B, H, W, C]",
        ));
    }
    let d = x.inner.dims();
    let ctx = cpu_ctx()?;
    let out = rust_window_partition_2d_tensor(&ctx, &x.inner, d[0], d[1], d[2], d[3], window_size)
        .map_err(compute_err)?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn window_reverse_2d(
    windows: &PyTensor,
    batch: usize,
    height: usize,
    width: usize,
    channels: usize,
    window_size: usize,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let out = rust_window_reverse_2d_tensor(
        &ctx,
        &windows.inner,
        batch,
        height,
        width,
        channels,
        window_size,
    )
    .map_err(compute_err)?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn cyclic_shift_2d(x: &PyTensor, shift_h: isize, shift_w: isize) -> PyResult<PyTensor> {
    if x.inner.rank() != 4 {
        return Err(PyValueError::new_err(
            "cyclic_shift_2d expects 4D tensor [B, H, W, C]",
        ));
    }
    let ctx = cpu_ctx()?;
    let d = x.inner.dims();
    let host = x.inner.to_f32_vec(&ctx).map_err(compute_err)?;
    let shifted = rust_cyclic_shift_2d(&host, d[0], d[1], d[2], d[3], shift_h, shift_w);
    let shape = [d[0] as i64, d[1] as i64, d[2] as i64, d[3] as i64];
    let out = synop_compute::DenseTensor::from_f32_slice(&ctx, &shape, &shifted)
        .map_err(compute_err)?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (x, vertical=false))]
fn flip_nchw_tensor(x: &PyTensor, vertical: bool) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let out = rust_flip_nchw_tensor(&ctx, &x.inner, vertical).map_err(compute_err)?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn normalize_nchw_tensor(x: &PyTensor, mean: Vec<f32>, std: Vec<f32>) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let out = rust_normalize_nchw_tensor(&ctx, &x.inner, &mean, &std).map_err(compute_err)?;
    Ok(PyTensor { inner: out })
}

// ============================================================================
// VisionTransforms (torchvision + timm parity)
// ============================================================================

#[pyclass(name = "VisionTransforms", frozen)]
pub struct PyVisionTransforms;

#[pymethods]
impl PyVisionTransforms {
    #[staticmethod]
    fn horizontal_flip_nchw(x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: VisionTransforms::horizontal_flip_nchw(&ctx, &x.inner).map_err(compute_err)?,
        })
    }

    #[staticmethod]
    fn vertical_flip_nchw(x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: VisionTransforms::vertical_flip_nchw(&ctx, &x.inner).map_err(compute_err)?,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (x, p=0.5, seed=42))]
    fn random_horizontal_flip_nchw(x: &PyTensor, p: f32, seed: u64) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: VisionTransforms::random_horizontal_flip_nchw(&ctx, &x.inner, p, seed)
                .map_err(compute_err)?,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (x, p=0.5, seed=42))]
    fn random_vertical_flip_nchw(x: &PyTensor, p: f32, seed: u64) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: VisionTransforms::random_vertical_flip_nchw(&ctx, &x.inner, p, seed)
                .map_err(compute_err)?,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (x, pad_top, pad_bottom, pad_left, pad_right, mode="constant", fill=0.0))]
    fn pad_nchw(
        x: &PyTensor,
        pad_top: usize,
        pad_bottom: usize,
        pad_left: usize,
        pad_right: usize,
        mode: &str,
        fill: f32,
    ) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let pm = parse_transform_pad_mode(mode, fill)?;
        Ok(PyTensor {
            inner: VisionTransforms::pad_nchw(&ctx, &x.inner, pad_top, pad_bottom, pad_left, pad_right, pm)
                .map_err(compute_err)?,
        })
    }

    #[staticmethod]
    fn center_crop_nchw(x: &PyTensor, out_h: usize, out_w: usize) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: VisionTransforms::center_crop_nchw(&ctx, &x.inner, out_h, out_w)
                .map_err(compute_err)?,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (x, out_h, out_w, seed=42))]
    fn random_crop_nchw(x: &PyTensor, out_h: usize, out_w: usize, seed: u64) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: VisionTransforms::random_crop_nchw(&ctx, &x.inner, out_h, out_w, seed)
                .map_err(compute_err)?,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (x, out_h, out_w, scale_min=0.08, scale_max=1.0, seed=42))]
    fn random_resized_crop_nchw(
        x: &PyTensor,
        out_h: usize,
        out_w: usize,
        scale_min: f32,
        scale_max: f32,
        seed: u64,
    ) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: VisionTransforms::random_resized_crop_nchw(
                &ctx, &x.inner, out_h, out_w, scale_min, scale_max, seed,
            )
            .map_err(compute_err)?,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (x, brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, seed=42))]
    fn color_jitter_nchw(
        x: &PyTensor,
        brightness: f32,
        contrast: f32,
        saturation: f32,
        hue: f32,
        seed: u64,
    ) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: VisionTransforms::color_jitter_nchw(
                &ctx, &x.inner, brightness, contrast, saturation, hue, seed,
            )
            .map_err(compute_err)?,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (x, p=0.5, scale_min=0.02, scale_max=0.33, value=0.0, seed=42))]
    fn random_erasing_nchw(
        x: &PyTensor,
        p: f32,
        scale_min: f32,
        scale_max: f32,
        value: f32,
        seed: u64,
    ) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: VisionTransforms::random_erasing_nchw(
                &ctx, &x.inner, p, scale_min, scale_max, value, seed,
            )
            .map_err(compute_err)?,
        })
    }

    #[staticmethod]
    fn normalize_image_nchw(x: &PyTensor, mean: Vec<f32>, std: Vec<f32>) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: VisionTransforms::normalize_image_nchw(&ctx, &x.inner, &mean, &std)
                .map_err(compute_err)?,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (images, labels, num_classes, use_cutmix=false, seed=42))]
    fn mixup_cutmix_batch(
        images: &PyTensor,
        labels: Vec<usize>,
        num_classes: usize,
        use_cutmix: bool,
        seed: u64,
    ) -> PyResult<(PyTensor, PyTensor, f32)> {
        let ctx = cpu_ctx()?;
        let (img, lbl, lam) = VisionTransforms::mixup_cutmix_batch(
            &ctx,
            &images.inner,
            &labels,
            num_classes,
            use_cutmix,
            seed,
        )
        .map_err(compute_err)?;
        Ok((PyTensor { inner: img }, PyTensor { inner: lbl }, lam))
    }
}

// ============================================================================
// Vision Backbone Blocks (timm / torchvision parity)
// ============================================================================

#[pyclass(name = "LayerScale2d")]
pub struct PyLayerScale2d {
    inner: LayerScale2d,
}
#[pymethods]
impl PyLayerScale2d {
    #[new]
    #[pyo3(signature = (channels, init_value=1e-6))]
    fn new(channels: usize, init_value: f32) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: LayerScale2d::new(&ctx, channels, init_value).map_err(compute_err)? })
    }
    fn forward_nchw(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_nchw(&ctx, &x.inner).map_err(compute_err)? })
    }
    fn forward_last_dim(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_last_dim(&ctx, &x.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "SqueezeExcite2d")]
pub struct PySqueezeExcite2d {
    inner: SqueezeExcite2d,
}
#[pymethods]
impl PySqueezeExcite2d {
    #[new]
    #[pyo3(signature = (channels, rd_ratio=0.25, seed=42))]
    fn new(channels: usize, rd_ratio: f32, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: SqueezeExcite2d::new(&ctx, channels, rd_ratio, &mut rng).map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_infer(&ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "MbConvBlock")]
pub struct PyMbConvBlock {
    inner: MbConvBlock,
}
#[pymethods]
impl PyMbConvBlock {
    #[new]
    #[pyo3(signature = (in_channels, out_channels, expand_ratio=4, kernel_size=3, stride=1, se_ratio=0.25, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        in_channels: usize,
        out_channels: usize,
        expand_ratio: usize,
        kernel_size: usize,
        stride: usize,
        se_ratio: f32,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: MbConvBlock::new(
                &ctx,
                in_channels,
                out_channels,
                expand_ratio,
                kernel_size,
                stride,
                se_ratio,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_infer(&ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "ConvNeXtBlock")]
pub struct PyConvNeXtBlock {
    inner: ConvNeXtBlock,
}
#[pymethods]
impl PyConvNeXtBlock {
    #[new]
    #[pyo3(signature = (channels, grid_h, grid_w, kernel_size=7, mlp_ratio=4, layer_scale_init=1e-6, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        channels: usize,
        grid_h: usize,
        grid_w: usize,
        kernel_size: usize,
        mlp_ratio: usize,
        layer_scale_init: f32,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: ConvNeXtBlock::new(
                &ctx,
                channels,
                grid_h,
                grid_w,
                kernel_size,
                mlp_ratio,
                layer_scale_init,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_nchw(&ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "SwinTransformerBlock")]
pub struct PySwinTransformerBlock {
    inner: SwinTransformerBlock,
}
#[pymethods]
impl PySwinTransformerBlock {
    #[new]
    #[pyo3(signature = (dim, num_heads, window_size, shift_size=0, mlp_ratio=4, seed=42))]
    fn new(
        dim: usize,
        num_heads: usize,
        window_size: usize,
        shift_size: usize,
        mlp_ratio: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: SwinTransformerBlock::new(
                &ctx,
                dim,
                num_heads,
                window_size,
                shift_size,
                mlp_ratio,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    fn forward_nhwc(&self, x: &PyTensor, b: usize, h: usize, w: usize) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.forward_nhwc(&ctx, &x.inner, b, h, w).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "PatchEmbed2d")]
pub struct PyPatchEmbed2d {
    inner: PatchEmbed2d,
}
#[pymethods]
impl PyPatchEmbed2d {
    #[new]
    #[pyo3(signature = (in_chans, embed_dim, patch_size, seed=42))]
    fn new(in_chans: usize, embed_dim: usize, patch_size: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: PatchEmbed2d::new(&ctx, in_chans, embed_dim, patch_size, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_infer(&ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "VitVisionBlock")]
pub struct PyVitVisionBlock {
    inner: VitVisionBlock,
}
#[pymethods]
impl PyVitVisionBlock {
    #[new]
    #[pyo3(signature = (dim, num_heads, mlp_ratio=4, layer_scale_init=1e-5, seed=42))]
    fn new(
        dim: usize,
        num_heads: usize,
        mlp_ratio: usize,
        layer_scale_init: f32,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: VitVisionBlock::new(&ctx, dim, num_heads, mlp_ratio, layer_scale_init, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_tokens(&ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "FeaturePyramidNetwork")]
pub struct PyFeaturePyramidNetwork {
    inner: FeaturePyramidNetwork,
}
#[pymethods]
impl PyFeaturePyramidNetwork {
    #[new]
    #[pyo3(signature = (in_channels_list, out_channels, seed=42))]
    fn new(in_channels_list: Vec<usize>, out_channels: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: FeaturePyramidNetwork::new(&ctx, &in_channels_list, out_channels, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward_pyramid(&self, features: Vec<PyRef<'_, PyTensor>>) -> PyResult<Vec<PyTensor>> {
        let ctx = cpu_ctx()?;
        let refs: Vec<&synop_compute::DenseTensor> = features.iter().map(|f| &f.inner).collect();
        let outs = self.inner.forward_pyramid(&ctx, &refs).map_err(compute_err)?;
        Ok(outs.into_iter().map(|inner| PyTensor { inner }).collect())
    }
}

#[pyfunction]
fn box_iou_matrix_tensor(boxes1: &PyTensor, boxes2: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: rust_box_iou_matrix_tensor(&ctx, &boxes1.inner, &boxes2.inner)
            .map_err(compute_err)?,
    })
}

#[pyfunction]
fn cyclic_shift_2d_tensor(x: &PyTensor, shift_h: isize, shift_w: isize) -> PyResult<PyTensor> {
    if x.inner.rank() != 4 {
        return Err(PyValueError::new_err("cyclic_shift_2d_tensor expects 4D [B, H, W, C]"));
    }
    let ctx = cpu_ctx()?;
    let d = x.inner.dims();
    Ok(PyTensor {
        inner: rust_cyclic_shift_2d_tensor(&ctx, &x.inner, d[0], d[1], d[2], d[3], shift_h, shift_w)
            .map_err(compute_err)?,
    })
}

#[pyclass(name = "VisionPipeline")]
pub struct PyVisionPipeline {
    inner: VisionPipeline,
}

#[pymethods]
impl PyVisionPipeline {
    #[new]
    fn new() -> Self {
        Self { inner: VisionPipeline::new(Vec::new()) }
    }

    fn add_horizontal_flip(&mut self) {
        self.inner.ops.push(VisionTransformOp::HorizontalFlip);
    }

    fn add_vertical_flip(&mut self) {
        self.inner.ops.push(VisionTransformOp::VerticalFlip);
    }

    #[pyo3(signature = (p=0.5))]
    fn add_random_horizontal_flip(&mut self, p: f32) {
        self.inner.ops.push(VisionTransformOp::RandomHorizontalFlip { p });
    }

    fn add_center_crop(&mut self, out_h: usize, out_w: usize) {
        self.inner.ops.push(VisionTransformOp::CenterCrop { out_h, out_w });
    }

    fn add_random_crop(&mut self, out_h: usize, out_w: usize) {
        self.inner.ops.push(VisionTransformOp::RandomCrop { out_h, out_w });
    }

    #[pyo3(signature = (pad_top, pad_bottom, pad_left, pad_right, mode="constant", fill=0.0))]
    fn add_pad(
        &mut self,
        pad_top: usize,
        pad_bottom: usize,
        pad_left: usize,
        pad_right: usize,
        mode: &str,
        fill: f32,
    ) -> PyResult<()> {
        let pm = parse_transform_pad_mode(mode, fill)?;
        self.inner.ops.push(VisionTransformOp::Pad {
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            mode: pm,
        });
        Ok(())
    }

    fn add_normalize(&mut self, mean: Vec<f32>, std: Vec<f32>) {
        self.inner.ops.push(VisionTransformOp::Normalize { mean, std });
    }

    #[getter]
    fn num_ops(&self) -> usize {
        self.inner.ops.len()
    }

    #[pyo3(signature = (x, seed=42))]
    fn apply(&self, x: &PyTensor, seed: u64) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.apply(&ctx, &x.inner, seed).map_err(compute_err)? })
    }
}

pub fn register_vision_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "vision")?;
    m.add_class::<PyVisionTransforms>()?;
    m.add_class::<PyVisionPipeline>()?;
    m.add_class::<PyLayerScale2d>()?;
    m.add_class::<PySqueezeExcite2d>()?;
    m.add_class::<PyMbConvBlock>()?;
    m.add_class::<PyConvNeXtBlock>()?;
    m.add_class::<PySwinTransformerBlock>()?;
    m.add_class::<PyPatchEmbed2d>()?;
    m.add_class::<PyVitVisionBlock>()?;
    m.add_class::<PyFeaturePyramidNetwork>()?;
    m.add_function(wrap_pyfunction!(roi_align_2d, &m)?)?;
    m.add_function(wrap_pyfunction!(grid_sample_2d, &m)?)?;
    m.add_function(wrap_pyfunction!(box_iou_matrix, &m)?)?;
    m.add_function(wrap_pyfunction!(nms_2d, &m)?)?;
    m.add_function(wrap_pyfunction!(giou_loss_boxes, &m)?)?;
    m.add_function(wrap_pyfunction!(window_partition_2d, &m)?)?;
    m.add_function(wrap_pyfunction!(window_reverse_2d, &m)?)?;
    m.add_function(wrap_pyfunction!(cyclic_shift_2d, &m)?)?;
    m.add_function(wrap_pyfunction!(flip_nchw_tensor, &m)?)?;
    m.add_function(wrap_pyfunction!(normalize_nchw_tensor, &m)?)?;
    m.add_function(wrap_pyfunction!(box_iou_matrix_tensor, &m)?)?;
    m.add_function(wrap_pyfunction!(cyclic_shift_2d_tensor, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
