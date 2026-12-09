//! # `synop-vision`
//!
//! SynOP Vision Ecosystem (`torchvision` + `timm` equivalent, zero external crates):
//! - [`ops`]: RoIAlign2D, GridSample2D, Box IoU, NMS, GIoU, Swin window partition/reverse
//! - [`transforms`]: `VisionTransforms` (crop/flip/jitter/normalize/Mixup/CutMix)
//! - [`blocks`]: `ConvNeXtBlock`, `SwinTransformerBlock`, `VitVisionBlock`, `MbConvBlock`,
//!   `SqueezeExcite2d`, `LayerScale2d`, `PatchEmbed2d`, `FeaturePyramidNetwork`

pub mod blocks;
pub mod ops;
pub mod transforms;

pub use blocks::{
    ConvNeXtBlock, FeaturePyramidNetwork, LayerScale2d, MbConvBlock, PatchEmbed2d,
    SqueezeExcite2d, SwinTransformerBlock, VitVisionBlock,
};
pub use ops::{
    box_iou_matrix, box_iou_matrix_tensor, cyclic_shift_2d, cyclic_shift_2d_tensor,
    flip_nchw_tensor, giou_loss_boxes, grid_sample_2d, nms_2d, normalize_nchw_tensor, roi_align_2d,
    window_partition_2d, window_partition_2d_tensor, window_reverse_2d, window_reverse_2d_tensor,
    GridPaddingMode,
};
pub use transforms::{PadMode, VisionPipeline, VisionTransformOp, VisionTransforms};

// Core vision normalization & spatial layers from `synop-nn`
pub use synop_nn::{
    AdaptiveAvgPool2d, AvgPool2d, BatchNorm1d, BatchNorm2d, Conv1d, Conv2d, DropPath, Dropout2d,
    GroupNorm, InstanceNorm2d, LayerNorm, MaxPool2d, Pad2d, PixelShuffle, PixelUnshuffle,
    Upsample2d,
};
