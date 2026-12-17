/* Pure ISO C99 ABI subheader for SynOP Layer 3 Vision Ecosystem
 * (`synop-vision`, 43/43 `pub use` parity).
 * Included inside `synop_c.h` after `SynopStatus` and `SynopTensorHandle` (or standalone).
 * Passes `gcc -std=c99 -Wall -Wextra -Werror -pedantic` and
 * `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`. */
#ifndef SYNOP_C_VISION_H_
#define SYNOP_C_VISION_H_

#ifndef SYNOP_C_H_
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "synop_c.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* GridPaddingMode tags */
#define SYNOP_VISION_GRID_PAD_ZEROS      0u
#define SYNOP_VISION_GRID_PAD_BORDER     1u
#define SYNOP_VISION_GRID_PAD_REFLECTION 2u

/* VisionTransforms PadMode tags */
#define SYNOP_VISION_PAD_CONSTANT 0u
#define SYNOP_VISION_PAD_REFLECT  1u
#define SYNOP_VISION_PAD_EDGE     2u

/* Opaque 8-byte RAII handles owned by Rust (`libsynop_ffi`). */
typedef struct SynopVisionPipelineHandle SynopVisionPipelineHandle;
typedef struct SynopVisionLayerScale2dHandle SynopVisionLayerScale2dHandle;
typedef struct SynopVisionSqueezeExcite2dHandle SynopVisionSqueezeExcite2dHandle;
typedef struct SynopVisionMbConvBlockHandle SynopVisionMbConvBlockHandle;
typedef struct SynopVisionConvNeXtBlockHandle SynopVisionConvNeXtBlockHandle;
typedef struct SynopVisionSwinBlockHandle SynopVisionSwinBlockHandle;
typedef struct SynopVisionPatchEmbed2dHandle SynopVisionPatchEmbed2dHandle;
typedef struct SynopVisionVitBlockHandle SynopVisionVitBlockHandle;
typedef struct SynopVisionFpnHandle SynopVisionFpnHandle;

/* Fixed-layout POD structs matching `crates/synop-ffi/src/vision.rs` `#[repr(C)]` exact sizes. */

typedef struct SynopVisionBox4 {
    float x1;
    float y1;
    float x2;
    float y2;
} SynopVisionBox4;
SYNOP_STATIC_ASSERT(sizeof(SynopVisionBox4) == 16, "SynopVisionBox4 size");

typedef struct SynopVisionLayerCatalog {
    uint32_t pub_use_symbol_count;
    uint32_t block_count;
    uint32_t reexported_nn_layer_count;
    uint32_t op_fn_count;
    uint32_t adaptive_avg_pool2d_bytes;
    uint32_t avg_pool2d_bytes;
    uint32_t batch_norm1d_bytes;
    uint32_t batch_norm2d_bytes;
    uint32_t conv1d_bytes;
    uint32_t conv2d_bytes;
    uint32_t drop_path_bytes;
    uint32_t dropout2d_bytes;
    uint32_t group_norm_bytes;
    uint32_t instance_norm2d_bytes;
    uint32_t layer_norm_bytes;
    uint32_t max_pool2d_bytes;
    uint32_t pad2d_bytes;
    uint32_t pixel_shuffle_bytes;
    uint32_t pixel_unshuffle_bytes;
    uint32_t upsample2d_bytes;
    uint32_t convnext_block_bytes;
    uint32_t fpn_bytes;
    uint32_t layer_scale2d_bytes;
    uint32_t mbconv_block_bytes;
    uint32_t patch_embed2d_bytes;
    uint32_t squeeze_excite2d_bytes;
    uint32_t swin_block_bytes;
    uint32_t vit_block_bytes;
    uint32_t grid_padding_mode_bytes;
    uint32_t pad_mode_bytes;
    uint32_t vision_pipeline_bytes;
    uint32_t vision_transform_op_bytes;
} SynopVisionLayerCatalog;
SYNOP_STATIC_ASSERT(sizeof(SynopVisionLayerCatalog) == 128, "SynopVisionLayerCatalog size");

/* 1. Spatial, Detection & Window Ops */
SynopStatus synop_vision_roi_align_2d(
    const SynopTensorHandle* feat,
    const SynopTensorHandle* rois,
    uint32_t pooled_h,
    uint32_t pooled_w,
    float spatial_scale,
    int32_t sampling_ratio,
    bool aligned,
    SynopTensorHandle** out_handle
);
SynopStatus synop_vision_grid_sample_2d(
    const SynopTensorHandle* input,
    const SynopTensorHandle* grid,
    bool nearest,
    uint32_t padding_mode,
    bool align_corners,
    SynopTensorHandle** out_handle
);
SynopStatus synop_vision_box_iou_matrix(
    const SynopVisionBox4* boxes1,
    size_t n1,
    const SynopVisionBox4* boxes2,
    size_t n2,
    float* out_iou,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_vision_box_iou_matrix_tensor(
    const SynopTensorHandle* boxes1,
    const SynopTensorHandle* boxes2,
    SynopTensorHandle** out_handle
);
SynopStatus synop_vision_nms_2d(
    const SynopVisionBox4* boxes,
    const float* scores,
    size_t count,
    float iou_threshold,
    uint32_t* out_keep,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_vision_giou_loss_boxes(
    const SynopVisionBox4* pred,
    const SynopVisionBox4* target,
    size_t count,
    float* out_loss
);
SynopStatus synop_vision_window_partition_2d_tensor(
    const SynopTensorHandle* x,
    uint32_t window_size,
    SynopTensorHandle** out_handle
);
SynopStatus synop_vision_window_partition_2d_flat(
    const float* x,
    size_t x_len,
    uint32_t batch,
    uint32_t height,
    uint32_t width,
    uint32_t channels,
    uint32_t window_size,
    float* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_vision_window_reverse_2d_tensor(
    const SynopTensorHandle* windows,
    uint32_t batch,
    uint32_t height,
    uint32_t width,
    uint32_t channels,
    uint32_t window_size,
    SynopTensorHandle** out_handle
);
SynopStatus synop_vision_window_reverse_2d_flat(
    const float* windows,
    size_t windows_len,
    uint32_t batch,
    uint32_t height,
    uint32_t width,
    uint32_t channels,
    uint32_t window_size,
    float* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_vision_cyclic_shift_2d_tensor(
    const SynopTensorHandle* x,
    int32_t shift_h,
    int32_t shift_w,
    SynopTensorHandle** out_handle
);
SynopStatus synop_vision_cyclic_shift_2d_flat(
    const float* x,
    size_t x_len,
    uint32_t batch,
    uint32_t height,
    uint32_t width,
    uint32_t channels,
    int32_t shift_h,
    int32_t shift_w,
    float* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_vision_flip_nchw_tensor(
    const SynopTensorHandle* x,
    bool vertical,
    SynopTensorHandle** out_handle
);
SynopStatus synop_vision_normalize_nchw_tensor(
    const SynopTensorHandle* x,
    const float* mean,
    const float* std_vals,
    size_t channels,
    SynopTensorHandle** out_handle
);

/* 2. VisionTransforms Static Ops */
SynopStatus synop_vision_horizontal_flip_nchw(
    const SynopTensorHandle* x,
    SynopTensorHandle** out_handle
);
SynopStatus synop_vision_vertical_flip_nchw(
    const SynopTensorHandle* x,
    SynopTensorHandle** out_handle
);
SynopStatus synop_vision_random_horizontal_flip_nchw(
    const SynopTensorHandle* x,
    float p,
    uint64_t seed,
    SynopTensorHandle** out_handle
);
SynopStatus synop_vision_random_vertical_flip_nchw(
    const SynopTensorHandle* x,
    float p,
    uint64_t seed,
    SynopTensorHandle** out_handle
);
SynopStatus synop_vision_pad_nchw(
    const SynopTensorHandle* x,
    uint32_t pad_top,
    uint32_t pad_bottom,
    uint32_t pad_left,
    uint32_t pad_right,
    uint32_t pad_mode,
    float fill,
    SynopTensorHandle** out_handle
);
SynopStatus synop_vision_center_crop_nchw(
    const SynopTensorHandle* x,
    uint32_t out_h,
    uint32_t out_w,
    SynopTensorHandle** out_handle
);
SynopStatus synop_vision_random_crop_nchw(
    const SynopTensorHandle* x,
    uint32_t out_h,
    uint32_t out_w,
    uint64_t seed,
    SynopTensorHandle** out_handle
);
SynopStatus synop_vision_random_resized_crop_nchw(
    const SynopTensorHandle* x,
    uint32_t out_h,
    uint32_t out_w,
    float scale_min,
    float scale_max,
    uint64_t seed,
    SynopTensorHandle** out_handle
);
SynopStatus synop_vision_color_jitter_nchw(
    const SynopTensorHandle* x,
    float brightness,
    float contrast,
    float saturation,
    float hue,
    uint64_t seed,
    SynopTensorHandle** out_handle
);
SynopStatus synop_vision_random_erasing_nchw(
    const SynopTensorHandle* x,
    float p,
    float scale_min,
    float scale_max,
    float value,
    uint64_t seed,
    SynopTensorHandle** out_handle
);
SynopStatus synop_vision_normalize_image_nchw(
    const SynopTensorHandle* x,
    const float* mean,
    const float* std_vals,
    size_t channels,
    SynopTensorHandle** out_handle
);
SynopStatus synop_vision_mixup_cutmix_batch(
    const SynopTensorHandle* images,
    const uint32_t* labels,
    size_t num_labels,
    uint32_t num_classes,
    bool use_cutmix,
    uint64_t seed,
    SynopTensorHandle** out_images,
    SynopTensorHandle** out_labels,
    float* out_lam
);

/* 3. VisionPipeline Handle */
SynopStatus synop_vision_pipeline_new(SynopVisionPipelineHandle** out_handle);
void synop_vision_pipeline_free(SynopVisionPipelineHandle* handle);
SynopStatus synop_vision_pipeline_num_ops(
    const SynopVisionPipelineHandle* handle,
    size_t* out_num_ops
);
SynopStatus synop_vision_pipeline_add_horizontal_flip(SynopVisionPipelineHandle* handle);
SynopStatus synop_vision_pipeline_add_vertical_flip(SynopVisionPipelineHandle* handle);
SynopStatus synop_vision_pipeline_add_random_horizontal_flip(
    SynopVisionPipelineHandle* handle,
    float p
);
SynopStatus synop_vision_pipeline_add_random_vertical_flip(
    SynopVisionPipelineHandle* handle,
    float p
);
SynopStatus synop_vision_pipeline_add_center_crop(
    SynopVisionPipelineHandle* handle,
    uint32_t out_h,
    uint32_t out_w
);
SynopStatus synop_vision_pipeline_add_random_crop(
    SynopVisionPipelineHandle* handle,
    uint32_t out_h,
    uint32_t out_w
);
SynopStatus synop_vision_pipeline_add_random_resized_crop(
    SynopVisionPipelineHandle* handle,
    uint32_t out_h,
    uint32_t out_w,
    float scale_min,
    float scale_max
);
SynopStatus synop_vision_pipeline_add_color_jitter(
    SynopVisionPipelineHandle* handle,
    float brightness,
    float contrast,
    float saturation,
    float hue
);
SynopStatus synop_vision_pipeline_add_random_erasing(
    SynopVisionPipelineHandle* handle,
    float p,
    float scale_min,
    float scale_max,
    float value
);
SynopStatus synop_vision_pipeline_add_pad(
    SynopVisionPipelineHandle* handle,
    uint32_t pad_top,
    uint32_t pad_bottom,
    uint32_t pad_left,
    uint32_t pad_right,
    uint32_t pad_mode,
    float fill
);
SynopStatus synop_vision_pipeline_add_normalize(
    SynopVisionPipelineHandle* handle,
    const float* mean,
    const float* std_vals,
    size_t channels
);
SynopStatus synop_vision_pipeline_apply(
    const SynopVisionPipelineHandle* handle,
    const SynopTensorHandle* x,
    uint64_t seed,
    SynopTensorHandle** out_handle
);

/* 4. Vision Backbone Blocks */
SynopStatus synop_vision_layer_scale2d_new(
    uint32_t channels,
    float init_value,
    SynopVisionLayerScale2dHandle** out_handle
);
void synop_vision_layer_scale2d_free(SynopVisionLayerScale2dHandle* handle);
SynopStatus synop_vision_layer_scale2d_forward_nchw(
    const SynopVisionLayerScale2dHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_handle
);
SynopStatus synop_vision_layer_scale2d_forward_last_dim(
    const SynopVisionLayerScale2dHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_handle
);

SynopStatus synop_vision_squeeze_excite2d_new(
    uint32_t channels,
    float rd_ratio,
    uint64_t seed,
    SynopVisionSqueezeExcite2dHandle** out_handle
);
void synop_vision_squeeze_excite2d_free(SynopVisionSqueezeExcite2dHandle* handle);
SynopStatus synop_vision_squeeze_excite2d_forward(
    const SynopVisionSqueezeExcite2dHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_handle
);

SynopStatus synop_vision_mbconv_block_new(
    uint32_t in_channels,
    uint32_t out_channels,
    uint32_t expand_ratio,
    uint32_t kernel_size,
    uint32_t stride,
    float se_ratio,
    uint64_t seed,
    SynopVisionMbConvBlockHandle** out_handle
);
void synop_vision_mbconv_block_free(SynopVisionMbConvBlockHandle* handle);
SynopStatus synop_vision_mbconv_block_forward(
    const SynopVisionMbConvBlockHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_handle
);

SynopStatus synop_vision_convnext_block_new(
    uint32_t channels,
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t kernel_size,
    uint32_t mlp_ratio,
    float layer_scale_init,
    uint64_t seed,
    SynopVisionConvNeXtBlockHandle** out_handle
);
void synop_vision_convnext_block_free(SynopVisionConvNeXtBlockHandle* handle);
SynopStatus synop_vision_convnext_block_forward(
    const SynopVisionConvNeXtBlockHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_handle
);

SynopStatus synop_vision_swin_block_new(
    uint32_t dim,
    uint32_t num_heads,
    uint32_t window_size,
    uint32_t shift_size,
    uint32_t mlp_ratio,
    uint64_t seed,
    SynopVisionSwinBlockHandle** out_handle
);
void synop_vision_swin_block_free(SynopVisionSwinBlockHandle* handle);
SynopStatus synop_vision_swin_block_forward_nhwc(
    const SynopVisionSwinBlockHandle* handle,
    const SynopTensorHandle* x,
    uint32_t batch,
    uint32_t height,
    uint32_t width,
    SynopTensorHandle** out_handle
);

SynopStatus synop_vision_patch_embed2d_new(
    uint32_t in_chans,
    uint32_t embed_dim,
    uint32_t patch_size,
    uint64_t seed,
    SynopVisionPatchEmbed2dHandle** out_handle
);
void synop_vision_patch_embed2d_free(SynopVisionPatchEmbed2dHandle* handle);
SynopStatus synop_vision_patch_embed2d_forward(
    const SynopVisionPatchEmbed2dHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_handle
);

SynopStatus synop_vision_vit_block_new(
    uint32_t dim,
    uint32_t num_heads,
    uint32_t mlp_ratio,
    float layer_scale_init,
    uint64_t seed,
    SynopVisionVitBlockHandle** out_handle
);
void synop_vision_vit_block_free(SynopVisionVitBlockHandle* handle);
SynopStatus synop_vision_vit_block_forward(
    const SynopVisionVitBlockHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_handle
);

SynopStatus synop_vision_fpn_new(
    const uint32_t* in_channels_list,
    size_t num_levels,
    uint32_t out_channels,
    uint64_t seed,
    SynopVisionFpnHandle** out_handle
);
void synop_vision_fpn_free(SynopVisionFpnHandle* handle);
SynopStatus synop_vision_fpn_forward_pyramid(
    const SynopVisionFpnHandle* handle,
    const SynopTensorHandle* const* features,
    size_t num_levels,
    SynopTensorHandle** out_features,
    size_t out_cap,
    size_t* out_count
);

/* 5. Full 43-Symbol Layer Catalog */
SynopStatus synop_vision_layer_catalog(SynopVisionLayerCatalog* out);

#ifdef __cplusplus
}
#endif

#endif /* SYNOP_C_VISION_H_ */
