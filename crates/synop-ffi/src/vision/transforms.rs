use core::ptr::NonNull;

use synop_vision::{
    VisionPipeline, VisionTransformOp, VisionTransforms,
};

use crate::{
    SynopTensorHandle, cpu_ctx,
};
use crate::firewall::{
    SynopStatus, ffi_guard, map_compute_err, require_non_null, require_non_null_mut, require_slice,
};

use super::types::{
    SynopVisionPipelineHandle, decode_pad_mode,
};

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
