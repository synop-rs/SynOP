use core::ptr::NonNull;

use synop_nn::SplitMix64;
use synop_vision::{
    AdaptiveAvgPool2d, AvgPool2d, BatchNorm1d, BatchNorm2d, Conv1d, Conv2d, ConvNeXtBlock,
    DropPath, Dropout2d, FeaturePyramidNetwork, GridPaddingMode, GroupNorm, InstanceNorm2d,
    LayerNorm, LayerScale2d, MaxPool2d, MbConvBlock, Pad2d, PadMode, PatchEmbed2d, PixelShuffle,
    PixelUnshuffle, SqueezeExcite2d, SwinTransformerBlock, Upsample2d, VisionPipeline,
    VisionTransformOp, VitVisionBlock,
};

use crate::{
    SynopTensorHandle, cpu_ctx,
};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, map_compute_err, require_non_null,
    require_non_null_mut, require_slice, require_slice_mut,
};

use super::types::{
    SynopVisionConvNeXtBlockHandle, SynopVisionFpnHandle, SynopVisionLayerCatalog,
    SynopVisionLayerScale2dHandle, SynopVisionMbConvBlockHandle, SynopVisionPatchEmbed2dHandle,
    SynopVisionSqueezeExcite2dHandle, SynopVisionSwinBlockHandle, SynopVisionVitBlockHandle,
};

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
