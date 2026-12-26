//! # `synop-vision`
//!
//! SynOP Vision Ecosystem (`torchvision` + `timm` equivalent, zero external crates):
//! - [`ops`]: RoIAlign2D, GridSample2D, Box IoU, NMS, GIoU, Swin window partition/reverse
//! - [`transforms`][]: `VisionTransforms` (crop/flip/jitter/normalize/Mixup/CutMix)
//! - [`blocks`]: `ConvNeXtBlock`, `SwinTransformerBlock`, `VitVisionBlock`, `MbConvBlock`,
//!   `SqueezeExcite2d`, `LayerScale2d`, `PatchEmbed2d`, `FeaturePyramidNetwork`
//! - [`multimodal_routers`]: `VisualResolutionRouter` (InternVL3.5 ViR),
//!   `HierarchicalVideoCompressor` (InternVideo HiCo), `Vjepa3dPredictorBlock` (V-JEPA 2-AC)

#![forbid(unsafe_code)]

pub mod blocks;
pub mod multimodal_routers;
pub mod ops;
pub mod transforms;

/// Safe parallel chunked mutation using `ctx`'s `CpuWorkStealingPool` when available,
/// or scoped OS threads over disjoint `chunks_mut` bands otherwise (e.g. host staging for GPU).
pub(crate) fn parallel_chunks_mut_ctx<T: Send, F>(
    ctx: &synop_compute::ComputeContext,
    data: &mut [T],
    chunk_len: usize,
    grain_chunks: usize,
    f: F,
) where
    F: Fn(usize, &mut [T]) + Sync,
{
    if chunk_len == 0 || data.is_empty() {
        return;
    }
    if let Some(cpu) = ctx.cpu_device() {
        cpu.pool()
            .parallel_for_chunks_mut(data, chunk_len, grain_chunks, f);
        return;
    }
    let n_chunks = data.len() / chunk_len;
    if n_chunks == 0 {
        return;
    }
    let grain = grain_chunks.max(1);
    if n_chunks <= grain {
        for (idx, chunk) in data.chunks_exact_mut(chunk_len).enumerate() {
            f(idx, chunk);
        }
        return;
    }
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(n_chunks.div_ceil(grain));
    if threads <= 1 {
        for (idx, chunk) in data.chunks_exact_mut(chunk_len).enumerate() {
            f(idx, chunk);
        }
        return;
    }
    let chunks_per_thread = n_chunks.div_ceil(threads);
    let elems_per_thread = chunks_per_thread * chunk_len;
    let f_ref = &f;
    std::thread::scope(|s| {
        for (t_idx, band) in data[..n_chunks * chunk_len]
            .chunks_mut(elems_per_thread)
            .enumerate()
        {
            let base_chunk = t_idx * chunks_per_thread;
            s.spawn(move || {
                for (rel, chunk) in band.chunks_exact_mut(chunk_len).enumerate() {
                    f_ref(base_chunk + rel, chunk);
                }
            });
        }
    });
}

pub use blocks::{
    ConvNeXtBlock, FeaturePyramidNetwork, LayerScale2d, MbConvBlock, PatchEmbed2d,
    SqueezeExcite2d, SwinTransformerBlock, VitVisionBlock,
};
pub use multimodal_routers::{
    HiCoCompressionStats, HierarchicalVideoCompressor, VisualResolutionRouter, VisualRoutingOutput,
    Vjepa3dPredictorBlock,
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
