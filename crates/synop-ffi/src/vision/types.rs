use core::ptr::NonNull;

use synop_vision::{
    ConvNeXtBlock, FeaturePyramidNetwork, GridPaddingMode, LayerScale2d, MbConvBlock, PadMode,
    PatchEmbed2d, SqueezeExcite2d, SwinTransformerBlock, VisionPipeline, VitVisionBlock,
};

use crate::firewall::{
    FfiResult, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER, require_slice_mut,
};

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
pub(super) fn decode_grid_pad_mode(tag: u32) -> FfiResult<GridPaddingMode> {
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
pub(super) fn decode_pad_mode(tag: u32, fill: f32) -> FfiResult<PadMode> {
    match tag {
        SYNOP_VISION_PAD_CONSTANT => Ok(PadMode::Constant(fill)),
        SYNOP_VISION_PAD_REFLECT => Ok(PadMode::Reflect),
        SYNOP_VISION_PAD_EDGE => Ok(PadMode::Edge),
        other => Err((SYNOP_ERR_INVALID_ARG, format!("unknown PadMode tag {other}"))),
    }
}

#[inline]
pub(super) fn write_f32_buf(src: &[f32], out_buf: *mut f32, cap: usize, out_len: *mut usize) -> FfiResult<()> {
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
pub(super) fn write_u32_buf(src: &[u32], out_buf: *mut u32, cap: usize, out_len: *mut usize) -> FfiResult<()> {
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
pub(super) fn boxes_to_arrays(boxes: &[SynopVisionBox4]) -> Vec<[f32; 4]> {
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
    pub(super) inner: VisionPipeline,
}

impl SynopVisionPipelineHandle {
    pub(super) fn into_raw(inner: VisionPipeline) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_vision::LayerScale2d`.
pub struct SynopVisionLayerScale2dHandle {
    pub(super) inner: LayerScale2d,
}

impl SynopVisionLayerScale2dHandle {
    pub(super) fn into_raw(inner: LayerScale2d) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_vision::SqueezeExcite2d`.
pub struct SynopVisionSqueezeExcite2dHandle {
    pub(super) inner: SqueezeExcite2d,
}

impl SynopVisionSqueezeExcite2dHandle {
    pub(super) fn into_raw(inner: SqueezeExcite2d) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_vision::MbConvBlock`.
pub struct SynopVisionMbConvBlockHandle {
    pub(super) inner: MbConvBlock,
}

impl SynopVisionMbConvBlockHandle {
    pub(super) fn into_raw(inner: MbConvBlock) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_vision::ConvNeXtBlock`.
pub struct SynopVisionConvNeXtBlockHandle {
    pub(super) inner: ConvNeXtBlock,
}

impl SynopVisionConvNeXtBlockHandle {
    pub(super) fn into_raw(inner: ConvNeXtBlock) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_vision::SwinTransformerBlock`.
pub struct SynopVisionSwinBlockHandle {
    pub(super) inner: SwinTransformerBlock,
}

impl SynopVisionSwinBlockHandle {
    pub(super) fn into_raw(inner: SwinTransformerBlock) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_vision::PatchEmbed2d`.
pub struct SynopVisionPatchEmbed2dHandle {
    pub(super) inner: PatchEmbed2d,
}

impl SynopVisionPatchEmbed2dHandle {
    pub(super) fn into_raw(inner: PatchEmbed2d) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_vision::VitVisionBlock`.
pub struct SynopVisionVitBlockHandle {
    pub(super) inner: VitVisionBlock,
}

impl SynopVisionVitBlockHandle {
    pub(super) fn into_raw(inner: VitVisionBlock) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_vision::FeaturePyramidNetwork`.
pub struct SynopVisionFpnHandle {
    pub(super) inner: FeaturePyramidNetwork,
}

impl SynopVisionFpnHandle {
    pub(super) fn into_raw(inner: FeaturePyramidNetwork) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}
