//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 3 Vision Ecosystem
//! (`synop-vision`, 43/43 `pub use` parity).
//!
//! Exposes spatial & detection kernels (RoIAlign2D, GridSample2D, Box IoU, NMS, GIoU,
//! Swin window partition/reverse, cyclic shift, flip/normalize), `VisionTransforms` &
//! `VisionPipeline`, 8 vision backbone blocks (`LayerScale2d`, `SqueezeExcite2d`,
//! `MbConvBlock`, `ConvNeXtBlock`, `SwinTransformerBlock`, `PatchEmbed2d`,
//! `VitVisionBlock`, `FeaturePyramidNetwork`), and the full 43-symbol layer catalog
//! (including all 16 re-exported `synop-nn` spatial/normalization layers).

use core::ptr::NonNull;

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

use crate::firewall::{
    ffi_guard, map_compute_err, require_non_null, require_non_null_mut, require_slice,
    require_slice_mut, FfiResult, SynopStatus, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER,
};
use crate::{cpu_ctx, SynopTensorHandle};

// ============================================================================
// C99 Tag Constants
// ============================================================================

pub const SYNOP_VISION_GRID_PAD_ZEROS: u32 = 0;
pub const SYNOP_VISION_GRID_PAD_BORDER: u32 = 1;
pub const SYNOP_VISION_GRID_PAD_REFLECTION: u32 = 2;

pub const SYNOP_VISION_PAD_CONSTANT: u32 = 0;
pub const SYNOP_VISION_PAD_REFLECT: u32 = 1;
pub const SYNOP_VISION_PAD_EDGE: u32 = 2;

// ============================================================================
// Internal Helpers
// ============================================================================

#[inline]
fn decode_grid_pad_mode(tag: u32) -> FfiResult<GridPaddingMode> {
    match tag {
        SYNOP_VISION_GRID_PAD_ZEROS => Ok(GridPaddingMode::Zeros),
        SYNOP_VISION_GRID_PAD_BORDER => Ok(GridPaddingMode::Border),
        SYNOP_VISION_GRID_PAD_REFLECTION => Ok(GridPaddingMode::Reflection),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown GridPaddingMode tag {other}"),
        )),
    }
}

#[inline]
fn decode_pad_mode(tag: u32, fill: f32) -> FfiResult<PadMode> {
    match tag {
        SYNOP_VISION_PAD_CONSTANT => Ok(PadMode::Constant(fill)),
        SYNOP_VISION_PAD_REFLECT => Ok(PadMode::Reflect),
        SYNOP_VISION_PAD_EDGE => Ok(PadMode::Edge),
        other => Err((SYNOP_ERR_INVALID_ARG, format!("unknown PadMode tag {other}"))),
    }
}

#[inline]
fn write_f32_buf(src: &[f32], out_buf: *mut f32, cap: usize, out_len: *mut usize) -> FfiResult<()> {
    if let Some(olen) = NonNull::new(out_len) {
        // SAFETY: `olen` is non-null and writable per C API contract.
        unsafe {
            *olen.as_ptr() = src.len();
        }
    }
    if out_buf.is_null() && cap == 0 {
        if out_len.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "both out_buf and out_len are null".to_string(),
            ));
        }
        return Ok(());
    }
    let dst = require_slice_mut(out_buf, cap, "out_buf")?;
    if cap < src.len() {
        return Err((
            SYNOP_ERR_INVALID_ARG,
            format!("out_buf capacity {cap} < required {}", src.len()),
        ));
    }
    dst[..src.len()].copy_from_slice(src);
    Ok(())
}

#[inline]
fn write_u32_buf(src: &[u32], out_buf: *mut u32, cap: usize, out_len: *mut usize) -> FfiResult<()> {
    if let Some(olen) = NonNull::new(out_len) {
        // SAFETY: `olen` is non-null and writable per C API contract.
        unsafe {
            *olen.as_ptr() = src.len();
        }
    }
    if out_buf.is_null() && cap == 0 {
        if out_len.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "both out_buf and out_len are null".to_string(),
            ));
        }
        return Ok(());
    }
    let dst = require_slice_mut(out_buf, cap, "out_buf")?;
    if cap < src.len() {
        return Err((
            SYNOP_ERR_INVALID_ARG,
            format!("out_buf capacity {cap} < required {}", src.len()),
        ));
    }
    dst[..src.len()].copy_from_slice(src);
    Ok(())
}

#[inline]
fn boxes_to_arrays(boxes: &[SynopVisionBox4]) -> Vec<[f32; 4]> {
    boxes.iter().map(|b| [b.x1, b.y1, b.x2, b.y2]).collect()
}

// ============================================================================
// Fixed-Layout C99 POD Structs
// ============================================================================

/// C99 POD 2D axis-aligned bounding box `[x1, y1, x2, y2]` (`16` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopVisionBox4 {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

/// C99 POD layer catalog & compile-time witness anchoring all 43 `synop-vision` `pub use` symbols
/// (`128` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopVisionLayerCatalog {
    pub pub_use_symbol_count: u32,
    pub block_count: u32,
    pub reexported_nn_layer_count: u32,
    pub op_fn_count: u32,
    pub adaptive_avg_pool2d_bytes: u32,
    pub avg_pool2d_bytes: u32,
    pub batch_norm1d_bytes: u32,
    pub batch_norm2d_bytes: u32,
    pub conv1d_bytes: u32,
    pub conv2d_bytes: u32,
    pub drop_path_bytes: u32,
    pub dropout2d_bytes: u32,
    pub group_norm_bytes: u32,
    pub instance_norm2d_bytes: u32,
    pub layer_norm_bytes: u32,
    pub max_pool2d_bytes: u32,
    pub pad2d_bytes: u32,
    pub pixel_shuffle_bytes: u32,
    pub pixel_unshuffle_bytes: u32,
    pub upsample2d_bytes: u32,
    pub convnext_block_bytes: u32,
    pub fpn_bytes: u32,
    pub layer_scale2d_bytes: u32,
    pub mbconv_block_bytes: u32,
    pub patch_embed2d_bytes: u32,
    pub squeeze_excite2d_bytes: u32,
    pub swin_block_bytes: u32,
    pub vit_block_bytes: u32,
    pub grid_padding_mode_bytes: u32,
    pub pad_mode_bytes: u32,
    pub vision_pipeline_bytes: u32,
    pub vision_transform_op_bytes: u32,
}

const _: () = {
    assert!(core::mem::size_of::<SynopVisionBox4>() == 16);
    assert!(!core::mem::needs_drop::<SynopVisionBox4>());
    assert!(core::mem::size_of::<SynopVisionLayerCatalog>() == 128);
    assert!(!core::mem::needs_drop::<SynopVisionLayerCatalog>());
};

// ============================================================================
// Opaque 8-Byte RAII Handles
// ============================================================================

/// Opaque 8-byte C handle owning a `synop_vision::VisionPipeline`.
pub struct SynopVisionPipelineHandle {
    inner: VisionPipeline,
}

impl SynopVisionPipelineHandle {
    fn into_raw(inner: VisionPipeline) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_vision::LayerScale2d`.
pub struct SynopVisionLayerScale2dHandle {
    inner: LayerScale2d,
}

impl SynopVisionLayerScale2dHandle {
    fn into_raw(inner: LayerScale2d) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_vision::SqueezeExcite2d`.
pub struct SynopVisionSqueezeExcite2dHandle {
    inner: SqueezeExcite2d,
}

impl SynopVisionSqueezeExcite2dHandle {
    fn into_raw(inner: SqueezeExcite2d) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_vision::MbConvBlock`.
pub struct SynopVisionMbConvBlockHandle {
    inner: MbConvBlock,
}

impl SynopVisionMbConvBlockHandle {
    fn into_raw(inner: MbConvBlock) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_vision::ConvNeXtBlock`.
pub struct SynopVisionConvNeXtBlockHandle {
    inner: ConvNeXtBlock,
}

impl SynopVisionConvNeXtBlockHandle {
    fn into_raw(inner: ConvNeXtBlock) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_vision::SwinTransformerBlock`.
pub struct SynopVisionSwinBlockHandle {
    inner: SwinTransformerBlock,
}

impl SynopVisionSwinBlockHandle {
    fn into_raw(inner: SwinTransformerBlock) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_vision::PatchEmbed2d`.
pub struct SynopVisionPatchEmbed2dHandle {
    inner: PatchEmbed2d,
}

impl SynopVisionPatchEmbed2dHandle {
    fn into_raw(inner: PatchEmbed2d) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_vision::VitVisionBlock`.
pub struct SynopVisionVitBlockHandle {
    inner: VitVisionBlock,
}

impl SynopVisionVitBlockHandle {
    fn into_raw(inner: VitVisionBlock) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_vision::FeaturePyramidNetwork`.
pub struct SynopVisionFpnHandle {
    inner: FeaturePyramidNetwork,
}

impl SynopVisionFpnHandle {
    fn into_raw(inner: FeaturePyramidNetwork) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

// ============================================================================
// 1. Spatial, Detection & Window Ops
// ============================================================================

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_vision_roi_align_2d(
    feat: *const SynopTensorHandle,
    rois: *const SynopTensorHandle,
    pooled_h: u32,
    pooled_w: u32,
    spatial_scale: f32,
    sampling_ratio: i32,
    aligned: bool,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hf = require_non_null(feat, "feat")?;
        let hr = require_non_null(rois, "rois")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_roi_align_2d(
            &ctx,
            hf.as_dense(),
            hr.as_dense(),
            pooled_h as usize,
            pooled_w as usize,
            spatial_scale,
            sampling_ratio,
            aligned,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_grid_sample_2d(
    input: *const SynopTensorHandle,
    grid: *const SynopTensorHandle,
    nearest: bool,
    padding_mode: u32,
    align_corners: bool,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hi = require_non_null(input, "input")?;
        let hg = require_non_null(grid, "grid")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let pm = decode_grid_pad_mode(padding_mode)?;
        let ctx = cpu_ctx()?;
        let out = rust_grid_sample_2d(&ctx, hi.as_dense(), hg.as_dense(), nearest, pm, align_corners)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Computes pairwise IoU matrix flattened row-major `[n1 * n2]` into `out_iou[0..cap]`.
#[no_mangle]
pub extern "C" fn synop_vision_box_iou_matrix(
    boxes1: *const SynopVisionBox4,
    n1: usize,
    boxes2: *const SynopVisionBox4,
    n2: usize,
    out_iou: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let b1 = boxes_to_arrays(require_slice(boxes1, n1, "boxes1")?);
        let b2 = boxes_to_arrays(require_slice(boxes2, n2, "boxes2")?);
        let mat = rust_box_iou_matrix(&b1, &b2);
        let mut flat = Vec::with_capacity(n1.saturating_mul(n2));
        for row in mat {
            flat.extend_from_slice(&row);
        }
        write_f32_buf(&flat, out_iou, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_box_iou_matrix_tensor(
    boxes1: *const SynopTensorHandle,
    boxes2: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h1 = require_non_null(boxes1, "boxes1")?;
        let h2 = require_non_null(boxes2, "boxes2")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_box_iou_matrix_tensor(&ctx, h1.as_dense(), h2.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_nms_2d(
    boxes: *const SynopVisionBox4,
    scores: *const f32,
    count: usize,
    iou_threshold: f32,
    out_keep: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let b = boxes_to_arrays(require_slice(boxes, count, "boxes")?);
        let s = require_slice(scores, count, "scores")?;
        let kept: Vec<u32> = rust_nms_2d(&b, s, iou_threshold)
            .into_iter()
            .map(|i| i as u32)
            .collect();
        write_u32_buf(&kept, out_keep, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_giou_loss_boxes(
    pred: *const SynopVisionBox4,
    target: *const SynopVisionBox4,
    count: usize,
    out_loss: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let p = boxes_to_arrays(require_slice(pred, count, "pred")?);
        let t = boxes_to_arrays(require_slice(target, count, "target")?);
        let out = require_non_null_mut(out_loss, "out_loss")?;
        *out = rust_giou_loss_boxes(&p, &t);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_window_partition_2d_tensor(
    x: *const SynopTensorHandle,
    window_size: u32,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let xr = hx.as_dense();
        if xr.rank() != 4 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "window_partition_2d expects 4D tensor [B, H, W, C]".to_string(),
            ));
        }
        let d = xr.dims();
        let ctx = cpu_ctx()?;
        let out = rust_window_partition_2d_tensor(
            &ctx,
            xr,
            d[0],
            d[1],
            d[2],
            d[3],
            window_size as usize,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_vision_window_partition_2d_flat(
    x: *const f32,
    x_len: usize,
    batch: u32,
    height: u32,
    width: u32,
    channels: u32,
    window_size: u32,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let xs = require_slice(x, x_len, "x")?;
        let expected = (batch as usize)
            .saturating_mul(height as usize)
            .saturating_mul(width as usize)
            .saturating_mul(channels as usize);
        if xs.len() != expected {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("window_partition_2d_flat: expected {expected} elements, got {}", xs.len()),
            ));
        }
        let out = rust_window_partition_2d(
            xs,
            batch as usize,
            height as usize,
            width as usize,
            channels as usize,
            window_size as usize,
        )
        .map_err(map_compute_err)?;
        write_f32_buf(&out, out_buf, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_window_reverse_2d_tensor(
    windows: *const SynopTensorHandle,
    batch: u32,
    height: u32,
    width: u32,
    channels: u32,
    window_size: u32,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hw = require_non_null(windows, "windows")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_window_reverse_2d_tensor(
            &ctx,
            hw.as_dense(),
            batch as usize,
            height as usize,
            width as usize,
            channels as usize,
            window_size as usize,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_vision_window_reverse_2d_flat(
    windows: *const f32,
    windows_len: usize,
    batch: u32,
    height: u32,
    width: u32,
    channels: u32,
    window_size: u32,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let ws = require_slice(windows, windows_len, "windows")?;
        let expected = (batch as usize)
            .saturating_mul(height as usize)
            .saturating_mul(width as usize)
            .saturating_mul(channels as usize);
        if ws.len() != expected {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("window_reverse_2d_flat: expected {expected} elements, got {}", ws.len()),
            ));
        }
        let out = rust_window_reverse_2d(
            ws,
            batch as usize,
            height as usize,
            width as usize,
            channels as usize,
            window_size as usize,
        )
        .map_err(map_compute_err)?;
        write_f32_buf(&out, out_buf, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_cyclic_shift_2d_tensor(
    x: *const SynopTensorHandle,
    shift_h: i32,
    shift_w: i32,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let xr = hx.as_dense();
        if xr.rank() != 4 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "cyclic_shift_2d expects 4D tensor [B, H, W, C]".to_string(),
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
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_vision_cyclic_shift_2d_flat(
    x: *const f32,
    x_len: usize,
    batch: u32,
    height: u32,
    width: u32,
    channels: u32,
    shift_h: i32,
    shift_w: i32,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let xs = require_slice(x, x_len, "x")?;
        let expected = (batch as usize)
            .saturating_mul(height as usize)
            .saturating_mul(width as usize)
            .saturating_mul(channels as usize);
        if xs.len() != expected {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("cyclic_shift_2d_flat: expected {expected} elements, got {}", xs.len()),
            ));
        }
        let out = rust_cyclic_shift_2d(
            xs,
            batch as usize,
            height as usize,
            width as usize,
            channels as usize,
            shift_h as isize,
            shift_w as isize,
        );
        write_f32_buf(&out, out_buf, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_flip_nchw_tensor(
    x: *const SynopTensorHandle,
    vertical: bool,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_flip_nchw_tensor(&ctx, hx.as_dense(), vertical).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_normalize_nchw_tensor(
    x: *const SynopTensorHandle,
    mean: *const f32,
    std_vals: *const f32,
    channels: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let mean_s = require_slice(mean, channels, "mean")?;
        let std_s = require_slice(std_vals, channels, "std_vals")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_normalize_nchw_tensor(&ctx, hx.as_dense(), mean_s, std_s)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

// ============================================================================
// 2. VisionTransforms Static Operations
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_vision_horizontal_flip_nchw(
    x: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = VisionTransforms::horizontal_flip_nchw(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_vertical_flip_nchw(
    x: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out =
            VisionTransforms::vertical_flip_nchw(&ctx, hx.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_random_horizontal_flip_nchw(
    x: *const SynopTensorHandle,
    p: f32,
    seed: u64,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = VisionTransforms::random_horizontal_flip_nchw(&ctx, hx.as_dense(), p, seed)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_random_vertical_flip_nchw(
    x: *const SynopTensorHandle,
    p: f32,
    seed: u64,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = VisionTransforms::random_vertical_flip_nchw(&ctx, hx.as_dense(), p, seed)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_vision_pad_nchw(
    x: *const SynopTensorHandle,
    pad_top: u32,
    pad_bottom: u32,
    pad_left: u32,
    pad_right: u32,
    pad_mode: u32,
    fill: f32,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let pm = decode_pad_mode(pad_mode, fill)?;
        let ctx = cpu_ctx()?;
        let out = VisionTransforms::pad_nchw(
            &ctx,
            hx.as_dense(),
            pad_top as usize,
            pad_bottom as usize,
            pad_left as usize,
            pad_right as usize,
            pm,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_center_crop_nchw(
    x: *const SynopTensorHandle,
    out_h: u32,
    out_w: u32,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = VisionTransforms::center_crop_nchw(
            &ctx,
            hx.as_dense(),
            out_h as usize,
            out_w as usize,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_random_crop_nchw(
    x: *const SynopTensorHandle,
    out_h: u32,
    out_w: u32,
    seed: u64,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = VisionTransforms::random_crop_nchw(
            &ctx,
            hx.as_dense(),
            out_h as usize,
            out_w as usize,
            seed,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_random_resized_crop_nchw(
    x: *const SynopTensorHandle,
    out_h: u32,
    out_w: u32,
    scale_min: f32,
    scale_max: f32,
    seed: u64,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = VisionTransforms::random_resized_crop_nchw(
            &ctx,
            hx.as_dense(),
            out_h as usize,
            out_w as usize,
            scale_min,
            scale_max,
            seed,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_color_jitter_nchw(
    x: *const SynopTensorHandle,
    brightness: f32,
    contrast: f32,
    saturation: f32,
    hue: f32,
    seed: u64,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = VisionTransforms::color_jitter_nchw(
            &ctx,
            hx.as_dense(),
            brightness,
            contrast,
            saturation,
            hue,
            seed,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_random_erasing_nchw(
    x: *const SynopTensorHandle,
    p: f32,
    scale_min: f32,
    scale_max: f32,
    value: f32,
    seed: u64,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = VisionTransforms::random_erasing_nchw(
            &ctx,
            hx.as_dense(),
            p,
            scale_min,
            scale_max,
            value,
            seed,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_normalize_image_nchw(
    x: *const SynopTensorHandle,
    mean: *const f32,
    std_vals: *const f32,
    channels: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let mean_s = require_slice(mean, channels, "mean")?;
        let std_s = require_slice(std_vals, channels, "std_vals")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = VisionTransforms::normalize_image_nchw(&ctx, hx.as_dense(), mean_s, std_s)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_vision_mixup_cutmix_batch(
    images: *const SynopTensorHandle,
    labels: *const u32,
    num_labels: usize,
    num_classes: u32,
    use_cutmix: bool,
    seed: u64,
    out_images: *mut *mut SynopTensorHandle,
    out_labels: *mut *mut SynopTensorHandle,
    out_lam: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let hi = require_non_null(images, "images")?;
        let lbl_s = require_slice(labels, num_labels, "labels")?;
        let out_img_slot = require_non_null_mut(out_images, "out_images")?;
        let out_lbl_slot = require_non_null_mut(out_labels, "out_labels")?;
        let out_lam_ref = require_non_null_mut(out_lam, "out_lam")?;
        let lbls: Vec<usize> = lbl_s.iter().map(|&v| v as usize).collect();
        let ctx = cpu_ctx()?;
        let (img, lbl, lam) = VisionTransforms::mixup_cutmix_batch(
            &ctx,
            hi.as_dense(),
            &lbls,
            num_classes as usize,
            use_cutmix,
            seed,
        )
        .map_err(map_compute_err)?;
        *out_img_slot = SynopTensorHandle::into_raw(img);
        *out_lbl_slot = SynopTensorHandle::into_raw(lbl);
        *out_lam_ref = lam;
        Ok(())
    })
}

// ============================================================================
// 3. VisionPipeline (8B RAII Handle)
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_vision_pipeline_new(
    out_handle: *mut *mut SynopVisionPipelineHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopVisionPipelineHandle::into_raw(VisionPipeline::new(Vec::new()));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_pipeline_free(handle: *mut SynopVisionPipelineHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopVisionPipelineHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_vision_pipeline_num_ops(
    handle: *const SynopVisionPipelineHandle,
    out_num_ops: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_num_ops, "out_num_ops")?;
        *out = h.inner.ops.len();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_pipeline_add_horizontal_flip(
    handle: *mut SynopVisionPipelineHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner.ops.push(VisionTransformOp::HorizontalFlip);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_pipeline_add_vertical_flip(
    handle: *mut SynopVisionPipelineHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner.ops.push(VisionTransformOp::VerticalFlip);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_pipeline_add_random_horizontal_flip(
    handle: *mut SynopVisionPipelineHandle,
    p: f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner
            .ops
            .push(VisionTransformOp::RandomHorizontalFlip { p });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_pipeline_add_random_vertical_flip(
    handle: *mut SynopVisionPipelineHandle,
    p: f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner
            .ops
            .push(VisionTransformOp::RandomVerticalFlip { p });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_pipeline_add_center_crop(
    handle: *mut SynopVisionPipelineHandle,
    out_h: u32,
    out_w: u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner.ops.push(VisionTransformOp::CenterCrop {
            out_h: out_h as usize,
            out_w: out_w as usize,
        });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_pipeline_add_random_crop(
    handle: *mut SynopVisionPipelineHandle,
    out_h: u32,
    out_w: u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner.ops.push(VisionTransformOp::RandomCrop {
            out_h: out_h as usize,
            out_w: out_w as usize,
        });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_pipeline_add_random_resized_crop(
    handle: *mut SynopVisionPipelineHandle,
    out_h: u32,
    out_w: u32,
    scale_min: f32,
    scale_max: f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner.ops.push(VisionTransformOp::RandomResizedCrop {
            out_h: out_h as usize,
            out_w: out_w as usize,
            scale_min,
            scale_max,
        });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_pipeline_add_color_jitter(
    handle: *mut SynopVisionPipelineHandle,
    brightness: f32,
    contrast: f32,
    saturation: f32,
    hue: f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner.ops.push(VisionTransformOp::ColorJitter {
            brightness,
            contrast,
            saturation,
            hue,
        });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_pipeline_add_random_erasing(
    handle: *mut SynopVisionPipelineHandle,
    p: f32,
    scale_min: f32,
    scale_max: f32,
    value: f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner.ops.push(VisionTransformOp::RandomErasing {
            p,
            scale_min,
            scale_max,
            value,
        });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_pipeline_add_pad(
    handle: *mut SynopVisionPipelineHandle,
    pad_top: u32,
    pad_bottom: u32,
    pad_left: u32,
    pad_right: u32,
    pad_mode: u32,
    fill: f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let pm = decode_pad_mode(pad_mode, fill)?;
        h.inner.ops.push(VisionTransformOp::Pad {
            pad_top: pad_top as usize,
            pad_bottom: pad_bottom as usize,
            pad_left: pad_left as usize,
            pad_right: pad_right as usize,
            mode: pm,
        });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_pipeline_add_normalize(
    handle: *mut SynopVisionPipelineHandle,
    mean: *const f32,
    std_vals: *const f32,
    channels: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let mean_s = require_slice(mean, channels, "mean")?;
        let std_s = require_slice(std_vals, channels, "std_vals")?;
        h.inner.ops.push(VisionTransformOp::Normalize {
            mean: mean_s.to_vec(),
            std: std_s.to_vec(),
        });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_pipeline_apply(
    handle: *const SynopVisionPipelineHandle,
    x: *const SynopTensorHandle,
    seed: u64,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = h.inner.apply(&ctx, hx.as_dense(), seed).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

// ============================================================================
// 4. Vision Backbone Blocks (8 × 8B RAII Handles)
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_vision_layer_scale2d_new(
    channels: u32,
    init_value: f32,
    out_handle: *mut *mut SynopVisionLayerScale2dHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let ls = LayerScale2d::new(&ctx, channels as usize, init_value).map_err(map_compute_err)?;
        *out_slot = SynopVisionLayerScale2dHandle::into_raw(ls);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_layer_scale2d_free(handle: *mut SynopVisionLayerScale2dHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopVisionLayerScale2dHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_vision_layer_scale2d_forward_nchw(
    handle: *const SynopVisionLayerScale2dHandle,
    x: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = h.inner.forward_nchw(&ctx, hx.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_layer_scale2d_forward_last_dim(
    handle: *const SynopVisionLayerScale2dHandle,
    x: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = h
            .inner
            .forward_last_dim(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_squeeze_excite2d_new(
    channels: u32,
    rd_ratio: f32,
    seed: u64,
    out_handle: *mut *mut SynopVisionSqueezeExcite2dHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let se = SqueezeExcite2d::new(&ctx, channels as usize, rd_ratio, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopVisionSqueezeExcite2dHandle::into_raw(se);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_squeeze_excite2d_free(handle: *mut SynopVisionSqueezeExcite2dHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopVisionSqueezeExcite2dHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_vision_squeeze_excite2d_forward(
    handle: *const SynopVisionSqueezeExcite2dHandle,
    x: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = h
            .inner
            .forward_infer(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_vision_mbconv_block_new(
    in_channels: u32,
    out_channels: u32,
    expand_ratio: u32,
    kernel_size: u32,
    stride: u32,
    se_ratio: f32,
    seed: u64,
    out_handle: *mut *mut SynopVisionMbConvBlockHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let blk = MbConvBlock::new(
            &ctx,
            in_channels as usize,
            out_channels as usize,
            expand_ratio as usize,
            kernel_size as usize,
            stride as usize,
            se_ratio,
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopVisionMbConvBlockHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_mbconv_block_free(handle: *mut SynopVisionMbConvBlockHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopVisionMbConvBlockHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_vision_mbconv_block_forward(
    handle: *const SynopVisionMbConvBlockHandle,
    x: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = h
            .inner
            .forward_infer(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_vision_convnext_block_new(
    channels: u32,
    grid_h: u32,
    grid_w: u32,
    kernel_size: u32,
    mlp_ratio: u32,
    layer_scale_init: f32,
    seed: u64,
    out_handle: *mut *mut SynopVisionConvNeXtBlockHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let blk = ConvNeXtBlock::new(
            &ctx,
            channels as usize,
            grid_h as usize,
            grid_w as usize,
            kernel_size as usize,
            mlp_ratio as usize,
            layer_scale_init,
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopVisionConvNeXtBlockHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_convnext_block_free(handle: *mut SynopVisionConvNeXtBlockHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopVisionConvNeXtBlockHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_vision_convnext_block_forward(
    handle: *const SynopVisionConvNeXtBlockHandle,
    x: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = h.inner.forward_nchw(&ctx, hx.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_swin_block_new(
    dim: u32,
    num_heads: u32,
    window_size: u32,
    shift_size: u32,
    mlp_ratio: u32,
    seed: u64,
    out_handle: *mut *mut SynopVisionSwinBlockHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let blk = SwinTransformerBlock::new(
            &ctx,
            dim as usize,
            num_heads as usize,
            window_size as usize,
            shift_size as usize,
            mlp_ratio as usize,
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopVisionSwinBlockHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_swin_block_free(handle: *mut SynopVisionSwinBlockHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopVisionSwinBlockHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_vision_swin_block_forward_nhwc(
    handle: *const SynopVisionSwinBlockHandle,
    x: *const SynopTensorHandle,
    batch: u32,
    height: u32,
    width: u32,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = h
            .inner
            .forward_nhwc(
                &ctx,
                hx.as_dense(),
                batch as usize,
                height as usize,
                width as usize,
            )
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_patch_embed2d_new(
    in_chans: u32,
    embed_dim: u32,
    patch_size: u32,
    seed: u64,
    out_handle: *mut *mut SynopVisionPatchEmbed2dHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let pe = PatchEmbed2d::new(
            &ctx,
            in_chans as usize,
            embed_dim as usize,
            patch_size as usize,
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopVisionPatchEmbed2dHandle::into_raw(pe);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_patch_embed2d_free(handle: *mut SynopVisionPatchEmbed2dHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopVisionPatchEmbed2dHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_vision_patch_embed2d_forward(
    handle: *const SynopVisionPatchEmbed2dHandle,
    x: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = h
            .inner
            .forward_infer(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_vit_block_new(
    dim: u32,
    num_heads: u32,
    mlp_ratio: u32,
    layer_scale_init: f32,
    seed: u64,
    out_handle: *mut *mut SynopVisionVitBlockHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let blk = VitVisionBlock::new(
            &ctx,
            dim as usize,
            num_heads as usize,
            mlp_ratio as usize,
            layer_scale_init,
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopVisionVitBlockHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_vit_block_free(handle: *mut SynopVisionVitBlockHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopVisionVitBlockHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_vision_vit_block_forward(
    handle: *const SynopVisionVitBlockHandle,
    x: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = h
            .inner
            .forward_tokens(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_fpn_new(
    in_channels_list: *const u32,
    num_levels: usize,
    out_channels: u32,
    seed: u64,
    out_handle: *mut *mut SynopVisionFpnHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ch_s = require_slice(in_channels_list, num_levels, "in_channels_list")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ch: Vec<usize> = ch_s.iter().map(|&c| c as usize).collect();
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let fpn = FeaturePyramidNetwork::new(&ctx, &ch, out_channels as usize, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopVisionFpnHandle::into_raw(fpn);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_vision_fpn_free(handle: *mut SynopVisionFpnHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopVisionFpnHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_vision_fpn_forward_pyramid(
    handle: *const SynopVisionFpnHandle,
    features: *const *const SynopTensorHandle,
    num_levels: usize,
    out_features: *mut *mut SynopTensorHandle,
    out_cap: usize,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ptrs = require_slice(features, num_levels, "features")?;
        let mut refs = Vec::with_capacity(num_levels);
        for (i, &p) in ptrs.iter().enumerate() {
            let hf = require_non_null(p, &format!("features[{i}]"))?;
            refs.push(hf.as_dense());
        }
        let ctx = cpu_ctx()?;
        let outs = h
            .inner
            .forward_pyramid(&ctx, &refs)
            .map_err(map_compute_err)?;
        if let Some(oc) = NonNull::new(out_count) {
            // SAFETY: `oc` is non-null and writable per C API contract.
            unsafe {
                *oc.as_ptr() = outs.len();
            }
        }
        let dst = require_slice_mut(out_features, out_cap, "out_features")?;
        if out_cap < outs.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_features capacity {out_cap} < required {}", outs.len()),
            ));
        }
        for (slot, tensor) in dst.iter_mut().zip(outs.into_iter()) {
            *slot = SynopTensorHandle::into_raw(tensor);
        }
        Ok(())
    })
}

// ============================================================================
// 5. Full 43-Symbol Layer Catalog
// ============================================================================

/// Populates `SynopVisionLayerCatalog` with compile-time verified sizes anchoring all 43
/// `synop-vision` `pub use` symbols (including the 16 re-exported `synop-nn` spatial/norm layers).
#[no_mangle]
pub extern "C" fn synop_vision_layer_catalog(out: *mut SynopVisionLayerCatalog) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = SynopVisionLayerCatalog {
            pub_use_symbol_count: 43,
            block_count: 8,
            reexported_nn_layer_count: 16,
            op_fn_count: 14,
            adaptive_avg_pool2d_bytes: core::mem::size_of::<AdaptiveAvgPool2d>() as u32,
            avg_pool2d_bytes: core::mem::size_of::<AvgPool2d>() as u32,
            batch_norm1d_bytes: core::mem::size_of::<BatchNorm1d>() as u32,
            batch_norm2d_bytes: core::mem::size_of::<BatchNorm2d>() as u32,
            conv1d_bytes: core::mem::size_of::<Conv1d>() as u32,
            conv2d_bytes: core::mem::size_of::<Conv2d>() as u32,
            drop_path_bytes: core::mem::size_of::<DropPath>() as u32,
            dropout2d_bytes: core::mem::size_of::<Dropout2d>() as u32,
            group_norm_bytes: core::mem::size_of::<GroupNorm>() as u32,
            instance_norm2d_bytes: core::mem::size_of::<InstanceNorm2d>() as u32,
            layer_norm_bytes: core::mem::size_of::<LayerNorm>() as u32,
            max_pool2d_bytes: core::mem::size_of::<MaxPool2d>() as u32,
            pad2d_bytes: core::mem::size_of::<Pad2d>() as u32,
            pixel_shuffle_bytes: core::mem::size_of::<PixelShuffle>() as u32,
            pixel_unshuffle_bytes: core::mem::size_of::<PixelUnshuffle>() as u32,
            upsample2d_bytes: core::mem::size_of::<Upsample2d>() as u32,
            convnext_block_bytes: core::mem::size_of::<ConvNeXtBlock>() as u32,
            fpn_bytes: core::mem::size_of::<FeaturePyramidNetwork>() as u32,
            layer_scale2d_bytes: core::mem::size_of::<LayerScale2d>() as u32,
            mbconv_block_bytes: core::mem::size_of::<MbConvBlock>() as u32,
            patch_embed2d_bytes: core::mem::size_of::<PatchEmbed2d>() as u32,
            squeeze_excite2d_bytes: core::mem::size_of::<SqueezeExcite2d>() as u32,
            swin_block_bytes: core::mem::size_of::<SwinTransformerBlock>() as u32,
            vit_block_bytes: core::mem::size_of::<VitVisionBlock>() as u32,
            grid_padding_mode_bytes: core::mem::size_of::<GridPaddingMode>() as u32,
            pad_mode_bytes: core::mem::size_of::<PadMode>() as u32,
            vision_pipeline_bytes: core::mem::size_of::<VisionPipeline>() as u32,
            vision_transform_op_bytes: core::mem::size_of::<VisionTransformOp>() as u32,
        };
        Ok(())
    })
}
