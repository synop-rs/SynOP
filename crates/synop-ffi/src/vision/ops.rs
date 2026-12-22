use synop_vision::{
    box_iou_matrix as rust_box_iou_matrix, box_iou_matrix_tensor as rust_box_iou_matrix_tensor,
    cyclic_shift_2d as rust_cyclic_shift_2d, cyclic_shift_2d_tensor as rust_cyclic_shift_2d_tensor,
    flip_nchw_tensor as rust_flip_nchw_tensor, giou_loss_boxes as rust_giou_loss_boxes,
    grid_sample_2d as rust_grid_sample_2d, nms_2d as rust_nms_2d,
    normalize_nchw_tensor as rust_normalize_nchw_tensor, roi_align_2d as rust_roi_align_2d,
    window_partition_2d as rust_window_partition_2d,
    window_partition_2d_tensor as rust_window_partition_2d_tensor,
    window_reverse_2d as rust_window_reverse_2d,
    window_reverse_2d_tensor as rust_window_reverse_2d_tensor,
};

use crate::{
    SynopTensorHandle, cpu_ctx,
};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, map_compute_err, require_non_null,
    require_non_null_mut, require_slice,
};

use super::types::{
    SynopVisionBox4, boxes_to_arrays, decode_grid_pad_mode, write_f32_buf, write_u32_buf,
};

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
