use core::ptr::NonNull;
use synop_compute::{
    adaptive_avg_pool2d as rust_adaptive_avg_pool2d, argmax_dim as rust_argmax_dim,
    avg_pool2d as rust_avg_pool2d, cat_dim as rust_cat_dim, conv1d as rust_conv1d,
    conv2d as rust_conv2d, cumsum_dim as rust_cumsum_dim, index_select as rust_index_select,
    interpolate_2d as rust_interpolate_2d, logsumexp_dim as rust_logsumexp_dim,
    max_pool2d as rust_max_pool2d, mean_dim as rust_mean_dim, pad_2d as rust_pad_2d,
    permute_nd as rust_permute_nd, slice_dim as rust_slice_dim, stack_dim as rust_stack_dim,
    sum_dim as rust_sum_dim, topk_dim as rust_topk_dim, tril_triu as rust_tril_triu,
    var_dim as rust_var_dim, where_select as rust_where_select,
};
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER, SynopStatus, ffi_guard, map_compute_err,
    require_non_null, require_non_null_mut, require_slice,
};

use super::types::{
    decode_interpolate_mode, decode_pad_mode, optional_tensor, write_optional_tensor,
};

// ============================================================================
// 6. Reductions & Shape / Index Ops
// ============================================================================

/// Reduces `x` by summation along `dim`.
#[no_mangle]
pub extern "C" fn synop_compute_sum_dim(
    x: *const SynopTensorHandle,
    dim: usize,
    keepdim: bool,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_sum_dim(&ctx, hx.as_dense(), dim, keepdim).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Reduces `x` by arithmetic mean along `dim`.
#[no_mangle]
pub extern "C" fn synop_compute_mean_dim(
    x: *const SynopTensorHandle,
    dim: usize,
    keepdim: bool,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_mean_dim(&ctx, hx.as_dense(), dim, keepdim).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Reduces `x` by variance along `dim` (`unbiased`: Bessel's `N - 1` correction).
#[no_mangle]
pub extern "C" fn synop_compute_var_dim(
    x: *const SynopTensorHandle,
    dim: usize,
    unbiased: bool,
    keepdim: bool,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out =
            rust_var_dim(&ctx, hx.as_dense(), dim, unbiased, keepdim).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Numerically stable `logsumexp` reduction along `dim`.
#[no_mangle]
pub extern "C" fn synop_compute_logsumexp_dim(
    x: *const SynopTensorHandle,
    dim: usize,
    keepdim: bool,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_logsumexp_dim(&ctx, hx.as_dense(), dim, keepdim).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Returns `U32` argmax indices of `x` along `dim`.
#[no_mangle]
pub extern "C" fn synop_compute_argmax_dim(
    x: *const SynopTensorHandle,
    dim: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_argmax_dim(&ctx, hx.as_dense(), dim).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Cumulative sum of `x` along `dim` (forward or `reverse`).
#[no_mangle]
pub extern "C" fn synop_compute_cumsum_dim(
    x: *const SynopTensorHandle,
    dim: usize,
    reverse: bool,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_cumsum_dim(&ctx, hx.as_dense(), dim, reverse).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Top-K values & `U32` indices along `dim` (`out_indices` is optional and may be `NULL`).
#[no_mangle]
pub extern "C" fn synop_compute_topk_dim(
    x: *const SynopTensorHandle,
    k: usize,
    dim: usize,
    largest: bool,
    out_values: *mut *mut SynopTensorHandle,
    out_indices: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_val_slot = require_non_null_mut(out_values, "out_values")?;
        let ctx = cpu_ctx()?;
        let (vals, idx) =
            rust_topk_dim(&ctx, hx.as_dense(), k, dim, largest).map_err(map_compute_err)?;
        *out_val_slot = SynopTensorHandle::into_raw(vals);
        write_optional_tensor(out_indices, idx);
        Ok(())
    })
}

/// Concatenates `tensors[0..count]` along `dim`.
#[no_mangle]
pub extern "C" fn synop_compute_cat_dim(
    tensors: *const *const SynopTensorHandle,
    count: usize,
    dim: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        if count == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "cat_dim requires count > 0".to_string(),
            ));
        }
        let ptrs = require_slice(tensors, count, "tensors")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let mut refs = Vec::with_capacity(count);
        for (i, &p) in ptrs.iter().enumerate() {
            let nn = NonNull::new(p as *mut SynopTensorHandle).ok_or_else(|| {
                (
                    SYNOP_ERR_NULL_POINTER,
                    format!("null tensor handle at index {i}"),
                )
            })?;
            // SAFETY: each element in `ptrs` is a live `SynopTensorHandle` validated non-null above.
            refs.push(unsafe { nn.as_ref().as_dense() });
        }
        let ctx = cpu_ctx()?;
        let out = rust_cat_dim(&ctx, &refs, dim).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Stacks `tensors[0..count]` along a new dimension `dim`.
#[no_mangle]
pub extern "C" fn synop_compute_stack_dim(
    tensors: *const *const SynopTensorHandle,
    count: usize,
    dim: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        if count == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "stack_dim requires count > 0".to_string(),
            ));
        }
        let ptrs = require_slice(tensors, count, "tensors")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let mut refs = Vec::with_capacity(count);
        for (i, &p) in ptrs.iter().enumerate() {
            let nn = NonNull::new(p as *mut SynopTensorHandle).ok_or_else(|| {
                (
                    SYNOP_ERR_NULL_POINTER,
                    format!("null tensor handle at index {i}"),
                )
            })?;
            // SAFETY: each element in `ptrs` is a live `SynopTensorHandle` validated non-null above.
            refs.push(unsafe { nn.as_ref().as_dense() });
        }
        let ctx = cpu_ctx()?;
        let out = rust_stack_dim(&ctx, &refs, dim).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Slices `x` along `dim` on `[start, end)`.
#[no_mangle]
pub extern "C" fn synop_compute_slice_dim(
    x: *const SynopTensorHandle,
    dim: usize,
    start: usize,
    end: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_slice_dim(&ctx, hx.as_dense(), dim, start, end).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// General N-D axis permutation `perm[0..perm_len]`.
#[no_mangle]
pub extern "C" fn synop_compute_permute_nd(
    x: *const SynopTensorHandle,
    perm: *const usize,
    perm_len: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let perm_s = require_slice(perm, perm_len, "perm")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_permute_nd(&ctx, hx.as_dense(), perm_s).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Selects slices from `x` along `dim` using `U32` 1-D `indices`.
#[no_mangle]
pub extern "C" fn synop_compute_index_select(
    x: *const SynopTensorHandle,
    dim: usize,
    indices: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hi = require_non_null(indices, "indices")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_index_select(&ctx, hx.as_dense(), dim, hi.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Elementwise `mask != 0.0 ? x : y`.
#[no_mangle]
pub extern "C" fn synop_compute_where_select(
    mask: *const SynopTensorHandle,
    x: *const SynopTensorHandle,
    y: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hm = require_non_null(mask, "mask")?;
        let hx = require_non_null(x, "x")?;
        let hy = require_non_null(y, "y")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_where_select(&ctx, hm.as_dense(), hx.as_dense(), hy.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Lower (`upper == false`) or upper (`upper == true`) triangular part of `x` at `diagonal`.
#[no_mangle]
pub extern "C" fn synop_compute_tril_triu(
    x: *const SynopTensorHandle,
    diagonal: i32,
    upper: bool,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_tril_triu(&ctx, hx.as_dense(), diagonal, upper).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

// ============================================================================
// 7. Conv / Pool / Vision Ops
// ============================================================================

/// 1-D convolution (`bias` is optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_conv1d(
    x: *const SynopTensorHandle,
    w: *const SynopTensorHandle,
    bias: *const SynopTensorHandle,
    stride: usize,
    padding: usize,
    dilation: usize,
    groups: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hw = require_non_null(w, "w")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_conv1d(
            &ctx,
            hx.as_dense(),
            hw.as_dense(),
            optional_tensor(bias),
            stride,
            padding,
            dilation,
            groups,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// 2-D convolution (`bias` is optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_conv2d(
    x: *const SynopTensorHandle,
    w: *const SynopTensorHandle,
    bias: *const SynopTensorHandle,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    dil_h: usize,
    dil_w: usize,
    groups: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hw = require_non_null(w, "w")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_conv2d(
            &ctx,
            hx.as_dense(),
            hw.as_dense(),
            optional_tensor(bias),
            [stride_h, stride_w],
            [pad_h, pad_w],
            [dil_h, dil_w],
            groups,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// 2-D max pooling (`out_argmax` is optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_max_pool2d(
    x: *const SynopTensorHandle,
    kernel_h: usize,
    kernel_w: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    out_y: *mut *mut SynopTensorHandle,
    out_argmax: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_y_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let (y, argmax) = rust_max_pool2d(
            &ctx,
            hx.as_dense(),
            [kernel_h, kernel_w],
            [stride_h, stride_w],
            [pad_h, pad_w],
        )
        .map_err(map_compute_err)?;
        *out_y_slot = SynopTensorHandle::into_raw(y);
        write_optional_tensor(out_argmax, argmax);
        Ok(())
    })
}

/// 2-D average pooling.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_avg_pool2d(
    x: *const SynopTensorHandle,
    kernel_h: usize,
    kernel_w: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_avg_pool2d(
            &ctx,
            hx.as_dense(),
            [kernel_h, kernel_w],
            [stride_h, stride_w],
            [pad_h, pad_w],
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// 2-D adaptive average pooling to spatial size `[out_h, out_w]`.
#[no_mangle]
pub extern "C" fn synop_compute_adaptive_avg_pool2d(
    x: *const SynopTensorHandle,
    out_h: usize,
    out_w: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_adaptive_avg_pool2d(&ctx, hx.as_dense(), [out_h, out_w])
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// 2-D spatial interpolation (`0=Nearest, 1=Bilinear`).
#[no_mangle]
pub extern "C" fn synop_compute_interpolate_2d(
    x: *const SynopTensorHandle,
    out_h: usize,
    out_w: usize,
    mode: u32,
    align_corners: bool,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let imode = decode_interpolate_mode(mode)?;
        let ctx = cpu_ctx()?;
        let out = rust_interpolate_2d(&ctx, hx.as_dense(), [out_h, out_w], imode, align_corners)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// 2-D spatial padding (`pad = [left, right, top, bottom]`, `0=Zero, 1=Reflection, 2=Replication`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_pad_2d(
    x: *const SynopTensorHandle,
    pad_left: usize,
    pad_right: usize,
    pad_top: usize,
    pad_bottom: usize,
    mode: u32,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let pmode = decode_pad_mode(mode)?;
        let ctx = cpu_ctx()?;
        let out = rust_pad_2d(
            &ctx,
            hx.as_dense(),
            [pad_left, pad_right, pad_top, pad_bottom],
            pmode,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

