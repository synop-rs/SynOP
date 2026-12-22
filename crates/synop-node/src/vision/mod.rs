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

mod ops;
mod transforms;
mod blocks;

pub use ops::{
    vision_roi_align_2d,
    vision_grid_sample_2d,
    vision_box_iou_matrix,
    vision_nms_2d,
    vision_giou_loss_boxes,
    vision_window_partition_2d,
    vision_window_reverse_2d,
    vision_cyclic_shift_2d,
    vision_flip_nchw,
    vision_normalize_nchw,
    vision_center_crop_nchw,
    vision_box_iou_matrix_tensor,
    vision_cyclic_shift_2d_tensor,
    vision_cyclic_shift_2d_flat,
    vision_window_partition_2d_tensor,
    vision_window_partition_2d_flat,
    vision_window_reverse_2d_tensor,
    vision_window_reverse_2d_flat,
    vision_flip_nchw_tensor,
    vision_normalize_nchw_tensor,
};
pub use transforms::{
    NativeMixupCutmixResult,
    NativeVisionTransforms,
    NativeVisionPipeline,
};
pub use blocks::{
    NativeLayerScale2d,
    NativeSqueezeExcite2d,
    NativeMbConvBlock,
    NativeConvNeXtBlock,
    NativeSwinTransformerBlock,
    NativePatchEmbed2d,
    NativeVitVisionBlock,
    NativeFeaturePyramidNetwork,
    VisionLayerCatalog,
    vision_layer_catalog,
};
