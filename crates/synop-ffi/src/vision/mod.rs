//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 3 Vision Ecosystem
//! (`synop-vision`, 43/43 `pub use` parity).
//!
//! Exposes spatial & detection kernels (RoIAlign2D, GridSample2D, Box IoU, NMS, GIoU,
//! Swin window partition/reverse, cyclic shift, flip/normalize), `VisionTransforms` &
//! `VisionPipeline`, 8 vision backbone blocks (`LayerScale2d`, `SqueezeExcite2d`,
//! `MbConvBlock`, `ConvNeXtBlock`, `SwinTransformerBlock`, `PatchEmbed2d`,
//! `VitVisionBlock`, `FeaturePyramidNetwork`), and the full 43-symbol layer catalog
//! (including all 16 re-exported `synop-nn` spatial/normalization layers).

mod types;
mod ops;
mod transforms;
mod backbones_catalog;

pub use self::types::{
    SYNOP_VISION_GRID_PAD_BORDER, SYNOP_VISION_GRID_PAD_REFLECTION, SYNOP_VISION_GRID_PAD_ZEROS,
    SYNOP_VISION_PAD_CONSTANT, SYNOP_VISION_PAD_EDGE, SYNOP_VISION_PAD_REFLECT, SynopVisionBox4,
    SynopVisionConvNeXtBlockHandle, SynopVisionFpnHandle, SynopVisionLayerCatalog,
    SynopVisionLayerScale2dHandle, SynopVisionMbConvBlockHandle, SynopVisionPatchEmbed2dHandle,
    SynopVisionPipelineHandle, SynopVisionSqueezeExcite2dHandle, SynopVisionSwinBlockHandle,
    SynopVisionVitBlockHandle,
};
pub use self::ops::{
    synop_vision_box_iou_matrix, synop_vision_box_iou_matrix_tensor,
    synop_vision_cyclic_shift_2d_flat, synop_vision_cyclic_shift_2d_tensor,
    synop_vision_flip_nchw_tensor, synop_vision_giou_loss_boxes, synop_vision_grid_sample_2d,
    synop_vision_nms_2d, synop_vision_normalize_nchw_tensor, synop_vision_roi_align_2d,
    synop_vision_window_partition_2d_flat, synop_vision_window_partition_2d_tensor,
    synop_vision_window_reverse_2d_flat, synop_vision_window_reverse_2d_tensor,
};
pub use self::transforms::{
    synop_vision_center_crop_nchw, synop_vision_color_jitter_nchw,
    synop_vision_horizontal_flip_nchw, synop_vision_mixup_cutmix_batch,
    synop_vision_normalize_image_nchw, synop_vision_pad_nchw,
    synop_vision_pipeline_add_center_crop, synop_vision_pipeline_add_color_jitter,
    synop_vision_pipeline_add_horizontal_flip, synop_vision_pipeline_add_normalize,
    synop_vision_pipeline_add_pad, synop_vision_pipeline_add_random_crop,
    synop_vision_pipeline_add_random_erasing, synop_vision_pipeline_add_random_horizontal_flip,
    synop_vision_pipeline_add_random_resized_crop, synop_vision_pipeline_add_random_vertical_flip,
    synop_vision_pipeline_add_vertical_flip, synop_vision_pipeline_apply,
    synop_vision_pipeline_free, synop_vision_pipeline_new, synop_vision_pipeline_num_ops,
    synop_vision_random_crop_nchw, synop_vision_random_erasing_nchw,
    synop_vision_random_horizontal_flip_nchw, synop_vision_random_resized_crop_nchw,
    synop_vision_random_vertical_flip_nchw, synop_vision_vertical_flip_nchw,
};
pub use self::backbones_catalog::{
    synop_vision_convnext_block_forward, synop_vision_convnext_block_free,
    synop_vision_convnext_block_new, synop_vision_fpn_forward_pyramid, synop_vision_fpn_free,
    synop_vision_fpn_new, synop_vision_layer_catalog, synop_vision_layer_scale2d_forward_last_dim,
    synop_vision_layer_scale2d_forward_nchw, synop_vision_layer_scale2d_free,
    synop_vision_layer_scale2d_new, synop_vision_mbconv_block_forward,
    synop_vision_mbconv_block_free, synop_vision_mbconv_block_new,
    synop_vision_patch_embed2d_forward, synop_vision_patch_embed2d_free,
    synop_vision_patch_embed2d_new, synop_vision_squeeze_excite2d_forward,
    synop_vision_squeeze_excite2d_free, synop_vision_squeeze_excite2d_new,
    synop_vision_swin_block_forward_nhwc, synop_vision_swin_block_free,
    synop_vision_swin_block_new, synop_vision_vit_block_forward, synop_vision_vit_block_free,
    synop_vision_vit_block_new,
};
