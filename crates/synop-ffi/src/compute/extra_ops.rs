use synop_compute::{
    C64, cast_bf16_to_f32 as rust_cast_bf16_to_f32, cast_f32_to_bf16 as rust_cast_f32_to_bf16,
    conv3d as rust_conv3d, conv_transpose2d as rust_conv_transpose2d,
    cosine_embedding_loss_fwd_bwd as rust_cosine_embedding_loss_fwd_bwd,
    ctc_loss_fwd_bwd as rust_ctc_loss_fwd_bwd, fft_2d as rust_fft_2d,
    gather_dim as rust_gather_dim, log_softmax as rust_log_softmax,
    margin_ranking_loss_fwd_bwd as rust_margin_ranking_loss_fwd_bwd,
    max_min_dim as rust_max_min_dim, scatter_add_dim as rust_scatter_add_dim,
    transpose_12 as rust_transpose_12,
    triplet_margin_loss_fwd_bwd as rust_triplet_margin_loss_fwd_bwd,
};
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SynopStatus, ffi_guard, map_compute_err,
    require_non_null, require_non_null_mut, require_slice, require_slice_mut,
};

use super::types::{SynopComplex64, optional_tensor, write_optional_tensor};

// ============================================================================
// 10c. Additional Math / Shape / Reduction / Cast / FFT / Conv / Losses
// ============================================================================

/// Gathers values from `x` along `dim` using `U32` `indices` tensor.
#[no_mangle]
pub extern "C" fn synop_compute_gather_dim(
    x: *const SynopTensorHandle,
    dim: usize,
    indices: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hi = require_non_null(indices, "indices")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if dim >= hi.as_dense().rank() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("gather_dim: dim {dim} out of range for indices rank {}", hi.as_dense().rank()),
            ));
        }
        let ctx = cpu_ctx()?;
        let out = rust_gather_dim(&ctx, hx.as_dense(), dim, hi.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Scatters and adds `src` into a zero-initialized tensor of shape `out_dims[0..out_rank]` along `dim`.
#[no_mangle]
pub extern "C" fn synop_compute_scatter_add_dim(
    out_dims: *const i64,
    out_rank: usize,
    dim: usize,
    indices: *const SynopTensorHandle,
    src: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        if out_rank == 0 || dim >= out_rank {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("scatter_add_dim: dim {dim} out of range for out_rank {out_rank}"),
            ));
        }
        let dims_s = require_slice(out_dims, out_rank, "out_dims")?;
        for &d in dims_s {
            if d <= 0 {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("scatter_add_dim: out_dims entries must be > 0, got {d}"),
                ));
            }
        }
        let hi = require_non_null(indices, "indices")?;
        let hs = require_non_null(src, "src")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if dim >= hi.as_dense().rank() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("scatter_add_dim: dim {dim} out of range for indices rank {}", hi.as_dense().rank()),
            ));
        }
        let ctx = cpu_ctx()?;
        let out = rust_scatter_add_dim(&ctx, dims_s, dim, hi.as_dense(), hs.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Reduces `x` by max (`is_max == true`) or min (`is_max == false`) along `dim`,
/// producing values and `U32` argmax/argmin indices (`out_indices` is optional and may be `NULL`).
#[no_mangle]
pub extern "C" fn synop_compute_max_min_dim(
    x: *const SynopTensorHandle,
    dim: usize,
    is_max: bool,
    keepdim: bool,
    out_values: *mut *mut SynopTensorHandle,
    out_indices: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_val_slot = require_non_null_mut(out_values, "out_values")?;
        let ctx = cpu_ctx()?;
        let (vals, idx) = rust_max_min_dim(&ctx, hx.as_dense(), dim, is_max, keepdim)
            .map_err(map_compute_err)?;
        *out_val_slot = SynopTensorHandle::into_raw(vals);
        write_optional_tensor(out_indices, idx);
        Ok(())
    })
}

/// 4-D axis 1<->2 transpose (`[B, D1, D2, D3] -> [B, D2, D1, D3]`).
#[no_mangle]
pub extern "C" fn synop_compute_transpose_12(
    x: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_transpose_12(&ctx, hx.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Separable 2-D complex FFT / IFFT on a row-major `[rows, cols]` grid of `SynopComplex64`.
#[no_mangle]
pub extern "C" fn synop_compute_fft_2d(
    input: *const SynopComplex64,
    input_len: usize,
    rows: usize,
    cols: usize,
    inverse: bool,
    out: *mut SynopComplex64,
    out_cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let req = rows
            .checked_mul(cols)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "fft_2d: rows * cols overflow".to_string()))?;
        let inp = require_slice(input, input_len, "input")?;
        if inp.len() != req {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("fft_2d: input_len {} != rows * cols ({req})", inp.len()),
            ));
        }
        if out_cap < req {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("fft_2d: out capacity {out_cap} < required {req}"),
            ));
        }
        let dst = require_slice_mut(out, req, "out")?;
        let mut c_in = Vec::with_capacity(req);
        for (i, z) in inp.iter().enumerate() {
            if !z.re.is_finite() || !z.im.is_finite() {
                return Err((
                    SYNOP_ERR_NON_FINITE,
                    format!("fft_2d: non-finite complex input at index {i}"),
                ));
            }
            c_in.push(C64::new(z.re, z.im));
        }
        let res = rust_fft_2d(&c_in, rows, cols, inverse).map_err(map_compute_err)?;
        for (slot, v) in dst.iter_mut().zip(res.iter()) {
            *slot = SynopComplex64 { re: v.re, im: v.im };
        }
        Ok(())
    })
}

/// Casts an `F32` tensor to `BF16`.
#[no_mangle]
pub extern "C" fn synop_compute_cast_f32_to_bf16(
    x: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_cast_f32_to_bf16(&ctx, hx.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Casts a `BF16` tensor to `F32`.
#[no_mangle]
pub extern "C" fn synop_compute_cast_bf16_to_f32(
    x: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_cast_bf16_to_f32(&ctx, hx.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Numerically stable `log_softmax` over the last dimension of `x`.
#[no_mangle]
pub extern "C" fn synop_compute_log_softmax(
    x: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_log_softmax(&ctx, hx.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// 3-D convolution (`x[N, C_in, D, H, W]`, `w[C_out, C_in, kD, kH, kW]`, optional `bias[C_out]`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_conv3d(
    x: *const SynopTensorHandle,
    w: *const SynopTensorHandle,
    bias: *const SynopTensorHandle,
    stride_d: usize,
    stride_h: usize,
    stride_w: usize,
    pad_d: usize,
    pad_h: usize,
    pad_w: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hw = require_non_null(w, "w")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if hx.as_dense().rank() != 5 || hw.as_dense().rank() != 5 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "conv3d expects 5D x[N,C_in,D,H,W] and 5D w[C_out,C_in,kD,kH,kW]".to_string(),
            ));
        }
        if stride_d == 0 || stride_h == 0 || stride_w == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "conv3d stride components must be > 0".to_string(),
            ));
        }
        let ctx = cpu_ctx()?;
        let out = rust_conv3d(
            &ctx,
            hx.as_dense(),
            hw.as_dense(),
            optional_tensor(bias),
            [stride_d, stride_h, stride_w],
            [pad_d, pad_h, pad_w],
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// 2-D transposed convolution (`x[N, C_in, H, W]`, `w[C_in, C_out, kH, kW]`, optional `bias[C_out]`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_conv_transpose2d(
    x: *const SynopTensorHandle,
    w: *const SynopTensorHandle,
    bias: *const SynopTensorHandle,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hw = require_non_null(w, "w")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if hx.as_dense().rank() != 4 || hw.as_dense().rank() != 4 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "conv_transpose2d expects 4D x and 4D w tensors".to_string(),
            ));
        }
        if stride_h == 0 || stride_w == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "conv_transpose2d stride components must be > 0".to_string(),
            ));
        }
        let ctx = cpu_ctx()?;
        let out = rust_conv_transpose2d(
            &ctx,
            hx.as_dense(),
            hw.as_dense(),
            optional_tensor(bias),
            [stride_h, stride_w],
            [pad_h, pad_w],
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Connectionist Temporal Classification (CTC) loss + gradient over 3-D `logits[T, B, V]`.
/// Ragged per-batch targets are supplied as flattened `targets_flat[0..targets_flat_len]`
/// partitioned by `target_lengths[0..batch_size]`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_ctc_loss_fwd_bwd(
    logits: *const SynopTensorHandle,
    targets_flat: *const u32,
    targets_flat_len: usize,
    target_lengths: *const usize,
    batch_size: usize,
    blank: u32,
    out_loss: *mut f32,
    out_grad: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hl = require_non_null(logits, "logits")?;
        let flat_s = require_slice(targets_flat, targets_flat_len, "targets_flat")?;
        let lens_s = require_slice(target_lengths, batch_size, "target_lengths")?;
        let loss_ref = require_non_null_mut(out_loss, "out_loss")?;
        let grad_slot = require_non_null_mut(out_grad, "out_grad")?;
        let mut total = 0usize;
        for &l in lens_s {
            total = total
                .checked_add(l)
                .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "ctc_loss: target_lengths sum overflow".to_string()))?;
        }
        if total != flat_s.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("ctc_loss: sum(target_lengths)={total} != targets_flat_len={}", flat_s.len()),
            ));
        }
        let mut targets = Vec::with_capacity(batch_size);
        let mut offset = 0usize;
        for &l in lens_s {
            targets.push(flat_s[offset..offset + l].to_vec());
            offset += l;
        }
        let ctx = cpu_ctx()?;
        let (loss, grad) =
            rust_ctc_loss_fwd_bwd(&ctx, hl.as_dense(), &targets, blank).map_err(map_compute_err)?;
        *loss_ref = loss;
        *grad_slot = SynopTensorHandle::into_raw(grad);
        Ok(())
    })
}

/// Cosine embedding loss + gradients (`x1[B, D]`, `x2[B, D]`, `y_sign[B]` in `{-1.0, +1.0}`).
/// `out_dx2` is optional and may be `NULL`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_cosine_embedding_loss_fwd_bwd(
    x1: *const SynopTensorHandle,
    x2: *const SynopTensorHandle,
    y_sign: *const SynopTensorHandle,
    margin: f32,
    eps: f32,
    out_loss: *mut f32,
    out_dx1: *mut *mut SynopTensorHandle,
    out_dx2: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx1 = require_non_null(x1, "x1")?;
        let hx2 = require_non_null(x2, "x2")?;
        let hy = require_non_null(y_sign, "y_sign")?;
        let loss_ref = require_non_null_mut(out_loss, "out_loss")?;
        let dx1_slot = require_non_null_mut(out_dx1, "out_dx1")?;
        if hx1.as_dense().rank() != 2 || hx2.as_dense().rank() != 2 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "cosine_embedding_loss expects 2D x1[B,D] and x2[B,D]".to_string(),
            ));
        }
        let ctx = cpu_ctx()?;
        let (loss, dx1, dx2) = rust_cosine_embedding_loss_fwd_bwd(
            &ctx,
            hx1.as_dense(),
            hx2.as_dense(),
            hy.as_dense(),
            margin,
            eps,
        )
        .map_err(map_compute_err)?;
        *loss_ref = loss;
        *dx1_slot = SynopTensorHandle::into_raw(dx1);
        write_optional_tensor(out_dx2, dx2);
        Ok(())
    })
}

/// Margin ranking loss + gradients (`out_dx2` is optional and may be `NULL`).
#[no_mangle]
pub extern "C" fn synop_compute_margin_ranking_loss_fwd_bwd(
    x1: *const SynopTensorHandle,
    x2: *const SynopTensorHandle,
    y_sign: *const SynopTensorHandle,
    margin: f32,
    out_loss: *mut f32,
    out_dx1: *mut *mut SynopTensorHandle,
    out_dx2: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx1 = require_non_null(x1, "x1")?;
        let hx2 = require_non_null(x2, "x2")?;
        let hy = require_non_null(y_sign, "y_sign")?;
        let loss_ref = require_non_null_mut(out_loss, "out_loss")?;
        let dx1_slot = require_non_null_mut(out_dx1, "out_dx1")?;
        let ctx = cpu_ctx()?;
        let (loss, dx1, dx2) = rust_margin_ranking_loss_fwd_bwd(
            &ctx,
            hx1.as_dense(),
            hx2.as_dense(),
            hy.as_dense(),
            margin,
        )
        .map_err(map_compute_err)?;
        *loss_ref = loss;
        *dx1_slot = SynopTensorHandle::into_raw(dx1);
        write_optional_tensor(out_dx2, dx2);
        Ok(())
    })
}

/// Triplet margin loss + gradients (`anchor[B, D]`, `positive[B, D]`, `negative[B, D]`).
/// `out_d_positive` and `out_d_negative` are optional and may be `NULL`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_triplet_margin_loss_fwd_bwd(
    anchor: *const SynopTensorHandle,
    positive: *const SynopTensorHandle,
    negative: *const SynopTensorHandle,
    margin: f32,
    eps: f32,
    out_loss: *mut f32,
    out_d_anchor: *mut *mut SynopTensorHandle,
    out_d_positive: *mut *mut SynopTensorHandle,
    out_d_negative: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(anchor, "anchor")?;
        let hp = require_non_null(positive, "positive")?;
        let hn = require_non_null(negative, "negative")?;
        let loss_ref = require_non_null_mut(out_loss, "out_loss")?;
        let da_slot = require_non_null_mut(out_d_anchor, "out_d_anchor")?;
        let ctx = cpu_ctx()?;
        let (loss, da, dp, dn) = rust_triplet_margin_loss_fwd_bwd(
            &ctx,
            ha.as_dense(),
            hp.as_dense(),
            hn.as_dense(),
            margin,
            eps,
        )
        .map_err(map_compute_err)?;
        *loss_ref = loss;
        *da_slot = SynopTensorHandle::into_raw(da);
        write_optional_tensor(out_d_positive, dp);
        write_optional_tensor(out_d_negative, dn);
        Ok(())
    })
}

