use core::ptr::NonNull;
use synop_compute::{
    activation_bwd as rust_activation_bwd, binary_broadcast_bwd as rust_binary_broadcast_bwd,
    conv1d_bwd as rust_conv1d_bwd, conv2d_bwd as rust_conv2d_bwd,
    embedding_bwd as rust_embedding_bwd, geglu_bwd as rust_geglu_bwd,
    groupnorm_bwd as rust_groupnorm_bwd, log_softmax_bwd as rust_log_softmax_bwd,
    rmsnorm_bwd as rust_rmsnorm_bwd, rope_bwd as rust_rope_bwd, softmax_bwd as rust_softmax_bwd,
    ssm_scan_bwd as rust_ssm_scan_bwd, swiglu_bwd as rust_swiglu_bwd,
};
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, map_compute_err, require_non_null,
    require_non_null_mut,
};

use super::types::{decode_activation_op, decode_binary_op, write_optional_tensor};

// ============================================================================
// 10e. Core Backward Kernels
// ============================================================================

/// Backward pass for elementwise activations (`0..=17`, matching `ActivationOp`).
#[no_mangle]
pub extern "C" fn synop_compute_activation_bwd(
    dy: *const SynopTensorHandle,
    x: *const SynopTensorHandle,
    op: u32,
    param1: f32,
    param2: f32,
    out_dx: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdy = require_non_null(dy, "dy")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_dx, "out_dx")?;
        let aop = decode_activation_op(op, param1, param2)?;
        let ctx = cpu_ctx()?;
        let dx = rust_activation_bwd(&ctx, hdy.as_dense(), hx.as_dense(), aop)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(dx);
        Ok(())
    })
}

/// Backward pass for N-D broadcasting binary ops (`0=Add..5=Min`; `out_db` is optional).
#[no_mangle]
pub extern "C" fn synop_compute_binary_broadcast_bwd(
    dy: *const SynopTensorHandle,
    a: *const SynopTensorHandle,
    b: *const SynopTensorHandle,
    op: u32,
    out_da: *mut *mut SynopTensorHandle,
    out_db: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdy = require_non_null(dy, "dy")?;
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b, "b")?;
        let out_da_slot = require_non_null_mut(out_da, "out_da")?;
        let bop = decode_binary_op(op)?;
        let ctx = cpu_ctx()?;
        let (da, db) =
            rust_binary_broadcast_bwd(&ctx, hdy.as_dense(), ha.as_dense(), hb.as_dense(), bop)
                .map_err(map_compute_err)?;
        *out_da_slot = SynopTensorHandle::into_raw(da);
        write_optional_tensor(out_db, db);
        Ok(())
    })
}

/// Backward pass for 1-D convolution (`out_dw` and `out_db` are optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_conv1d_bwd(
    dy: *const SynopTensorHandle,
    x: *const SynopTensorHandle,
    w: *const SynopTensorHandle,
    has_bias: bool,
    stride: usize,
    padding: usize,
    dilation: usize,
    groups: usize,
    out_dx: *mut *mut SynopTensorHandle,
    out_dw: *mut *mut SynopTensorHandle,
    out_db: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdy = require_non_null(dy, "dy")?;
        let hx = require_non_null(x, "x")?;
        let hw = require_non_null(w, "w")?;
        let out_dx_slot = require_non_null_mut(out_dx, "out_dx")?;
        if hdy.as_dense().rank() != 3 || hx.as_dense().rank() != 3 || hw.as_dense().rank() != 3 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "conv1d_bwd expects 3D dy, x, and w tensors".to_string(),
            ));
        }
        if stride == 0 || dilation == 0 || groups == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "conv1d_bwd requires stride, dilation, and groups > 0".to_string(),
            ));
        }
        let ctx = cpu_ctx()?;
        let (dx, dw, db) = rust_conv1d_bwd(
            &ctx,
            hdy.as_dense(),
            hx.as_dense(),
            hw.as_dense(),
            has_bias,
            stride,
            padding,
            dilation,
            groups,
        )
        .map_err(map_compute_err)?;
        *out_dx_slot = SynopTensorHandle::into_raw(dx);
        write_optional_tensor(out_dw, dw);
        if let Some(nn) = NonNull::new(out_db) {
            // SAFETY: `nn` is non-null and writable per C API contract.
            unsafe {
                *nn.as_ptr() = match db {
                    Some(t) => SynopTensorHandle::into_raw(t),
                    None => core::ptr::null_mut(),
                };
            }
        }
        Ok(())
    })
}

/// Backward pass for 2-D convolution (`out_dw` and `out_db` are optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_conv2d_bwd(
    dy: *const SynopTensorHandle,
    x: *const SynopTensorHandle,
    w: *const SynopTensorHandle,
    has_bias: bool,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    dil_h: usize,
    dil_w: usize,
    groups: usize,
    out_dx: *mut *mut SynopTensorHandle,
    out_dw: *mut *mut SynopTensorHandle,
    out_db: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdy = require_non_null(dy, "dy")?;
        let hx = require_non_null(x, "x")?;
        let hw = require_non_null(w, "w")?;
        let out_dx_slot = require_non_null_mut(out_dx, "out_dx")?;
        if hdy.as_dense().rank() != 4 || hx.as_dense().rank() != 4 || hw.as_dense().rank() != 4 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "conv2d_bwd expects 4D dy, x, and w tensors".to_string(),
            ));
        }
        if stride_h == 0 || stride_w == 0 || dil_h == 0 || dil_w == 0 || groups == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "conv2d_bwd requires stride, dilation, and groups > 0".to_string(),
            ));
        }
        let ctx = cpu_ctx()?;
        let (dx, dw, db) = rust_conv2d_bwd(
            &ctx,
            hdy.as_dense(),
            hx.as_dense(),
            hw.as_dense(),
            has_bias,
            [stride_h, stride_w],
            [pad_h, pad_w],
            [dil_h, dil_w],
            groups,
        )
        .map_err(map_compute_err)?;
        *out_dx_slot = SynopTensorHandle::into_raw(dx);
        write_optional_tensor(out_dw, dw);
        if let Some(nn) = NonNull::new(out_db) {
            // SAFETY: `nn` is non-null and writable per C API contract.
            unsafe {
                *nn.as_ptr() = match db {
                    Some(t) => SynopTensorHandle::into_raw(t),
                    None => core::ptr::null_mut(),
                };
            }
        }
        Ok(())
    })
}

/// Backward pass for token embedding lookup (scatter-adds `dout` into `[vocab, D]`).
#[no_mangle]
pub extern "C" fn synop_compute_embedding_bwd(
    dout: *const SynopTensorHandle,
    ids: *const SynopTensorHandle,
    vocab: usize,
    out_dtable: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdout = require_non_null(dout, "dout")?;
        let hids = require_non_null(ids, "ids")?;
        let out_slot = require_non_null_mut(out_dtable, "out_dtable")?;
        if hdout.as_dense().rank() == 0 || vocab == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "embedding_bwd requires dout.rank() >= 1 and vocab > 0".to_string(),
            ));
        }
        let ctx = cpu_ctx()?;
        let dtable = rust_embedding_bwd(&ctx, hdout.as_dense(), hids.as_dense(), vocab)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(dtable);
        Ok(())
    })
}

/// Backward pass for RMSNorm (`out_dweight` is optional and may be `NULL`).
#[no_mangle]
pub extern "C" fn synop_compute_rmsnorm_bwd(
    dy: *const SynopTensorHandle,
    x: *const SynopTensorHandle,
    weight: *const SynopTensorHandle,
    rstd: *const SynopTensorHandle,
    out_dx: *mut *mut SynopTensorHandle,
    out_dweight: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdy = require_non_null(dy, "dy")?;
        let hx = require_non_null(x, "x")?;
        let hw = require_non_null(weight, "weight")?;
        let hr = require_non_null(rstd, "rstd")?;
        let out_dx_slot = require_non_null_mut(out_dx, "out_dx")?;
        let ctx = cpu_ctx()?;
        let (dx, dweight) =
            rust_rmsnorm_bwd(&ctx, hdy.as_dense(), hx.as_dense(), hw.as_dense(), hr.as_dense())
                .map_err(map_compute_err)?;
        *out_dx_slot = SynopTensorHandle::into_raw(dx);
        write_optional_tensor(out_dweight, dweight);
        Ok(())
    })
}

/// Backward pass for GroupNorm (`out_dgamma`, `out_dbeta` are optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_groupnorm_bwd(
    dy: *const SynopTensorHandle,
    x: *const SynopTensorHandle,
    gamma: *const SynopTensorHandle,
    mean: *const SynopTensorHandle,
    rstd: *const SynopTensorHandle,
    num_groups: usize,
    out_dx: *mut *mut SynopTensorHandle,
    out_dgamma: *mut *mut SynopTensorHandle,
    out_dbeta: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdy = require_non_null(dy, "dy")?;
        let hx = require_non_null(x, "x")?;
        let hg = require_non_null(gamma, "gamma")?;
        let hm = require_non_null(mean, "mean")?;
        let hr = require_non_null(rstd, "rstd")?;
        let out_dx_slot = require_non_null_mut(out_dx, "out_dx")?;
        let ctx = cpu_ctx()?;
        let (dx, dgamma, dbeta) = rust_groupnorm_bwd(
            &ctx,
            hdy.as_dense(),
            hx.as_dense(),
            hg.as_dense(),
            hm.as_dense(),
            hr.as_dense(),
            num_groups,
        )
        .map_err(map_compute_err)?;
        *out_dx_slot = SynopTensorHandle::into_raw(dx);
        write_optional_tensor(out_dgamma, dgamma);
        write_optional_tensor(out_dbeta, dbeta);
        Ok(())
    })
}

/// Backward pass for Softmax over the last dimension (`(dy, y) -> dx`).
#[no_mangle]
pub extern "C" fn synop_compute_softmax_bwd(
    dy: *const SynopTensorHandle,
    y: *const SynopTensorHandle,
    out_dx: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdy = require_non_null(dy, "dy")?;
        let hy = require_non_null(y, "y")?;
        let out_slot = require_non_null_mut(out_dx, "out_dx")?;
        let ctx = cpu_ctx()?;
        let dx = rust_softmax_bwd(&ctx, hdy.as_dense(), hy.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(dx);
        Ok(())
    })
}

/// Backward pass for LogSoftmax over the last dimension (`(dy, y) -> dx`).
#[no_mangle]
pub extern "C" fn synop_compute_log_softmax_bwd(
    dy: *const SynopTensorHandle,
    y: *const SynopTensorHandle,
    out_dx: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdy = require_non_null(dy, "dy")?;
        let hy = require_non_null(y, "y")?;
        let out_slot = require_non_null_mut(out_dx, "out_dx")?;
        let ctx = cpu_ctx()?;
        let dx =
            rust_log_softmax_bwd(&ctx, hdy.as_dense(), hy.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(dx);
        Ok(())
    })
}

/// Backward pass for Rotary Position Embedding (`RoPE`).
#[no_mangle]
pub extern "C" fn synop_compute_rope_bwd(
    dy: *const SynopTensorHandle,
    theta: f32,
    pos_offset: usize,
    out_dx: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdy = require_non_null(dy, "dy")?;
        let out_slot = require_non_null_mut(out_dx, "out_dx")?;
        let ctx = cpu_ctx()?;
        let dx =
            rust_rope_bwd(&ctx, hdy.as_dense(), theta, pos_offset).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(dx);
        Ok(())
    })
}

/// Backward pass for fused SwiGLU (`out_dup` is optional and may be `NULL`).
#[no_mangle]
pub extern "C" fn synop_compute_swiglu_bwd(
    dy: *const SynopTensorHandle,
    gate: *const SynopTensorHandle,
    up: *const SynopTensorHandle,
    out_dgate: *mut *mut SynopTensorHandle,
    out_dup: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdy = require_non_null(dy, "dy")?;
        let hg = require_non_null(gate, "gate")?;
        let hu = require_non_null(up, "up")?;
        let out_dg_slot = require_non_null_mut(out_dgate, "out_dgate")?;
        let ctx = cpu_ctx()?;
        let (dgate, dup) =
            rust_swiglu_bwd(&ctx, hdy.as_dense(), hg.as_dense(), hu.as_dense())
                .map_err(map_compute_err)?;
        *out_dg_slot = SynopTensorHandle::into_raw(dgate);
        write_optional_tensor(out_dup, dup);
        Ok(())
    })
}

/// Backward pass for fused GeGLU (`out_dup` is optional and may be `NULL`).
#[no_mangle]
pub extern "C" fn synop_compute_geglu_bwd(
    dy: *const SynopTensorHandle,
    gate: *const SynopTensorHandle,
    up: *const SynopTensorHandle,
    out_dgate: *mut *mut SynopTensorHandle,
    out_dup: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdy = require_non_null(dy, "dy")?;
        let hg = require_non_null(gate, "gate")?;
        let hu = require_non_null(up, "up")?;
        let out_dg_slot = require_non_null_mut(out_dgate, "out_dgate")?;
        let ctx = cpu_ctx()?;
        let (dgate, dup) =
            rust_geglu_bwd(&ctx, hdy.as_dense(), hg.as_dense(), hu.as_dense())
                .map_err(map_compute_err)?;
        *out_dg_slot = SynopTensorHandle::into_raw(dgate);
        write_optional_tensor(out_dup, dup);
        Ok(())
    })
}

/// Backward pass for Selective State-Space Model (Mamba) scan (`out_da`, `out_db`, `out_dc` optional).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_ssm_scan_bwd(
    dy: *const SynopTensorHandle,
    x: *const SynopTensorHandle,
    a: *const SynopTensorHandle,
    b_in: *const SynopTensorHandle,
    c_out: *const SynopTensorHandle,
    h_states: *const SynopTensorHandle,
    out_dx: *mut *mut SynopTensorHandle,
    out_da: *mut *mut SynopTensorHandle,
    out_db: *mut *mut SynopTensorHandle,
    out_dc: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdy = require_non_null(dy, "dy")?;
        let hx = require_non_null(x, "x")?;
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b_in, "b_in")?;
        let hc = require_non_null(c_out, "c_out")?;
        let hh = require_non_null(h_states, "h_states")?;
        let out_dx_slot = require_non_null_mut(out_dx, "out_dx")?;
        let ctx = cpu_ctx()?;
        let (dx, da, db, dc) = rust_ssm_scan_bwd(
            &ctx,
            hdy.as_dense(),
            hx.as_dense(),
            ha.as_dense(),
            hb.as_dense(),
            hc.as_dense(),
            hh.as_dense(),
        )
        .map_err(map_compute_err)?;
        *out_dx_slot = SynopTensorHandle::into_raw(dx);
        write_optional_tensor(out_da, da);
        write_optional_tensor(out_db, db);
        write_optional_tensor(out_dc, dc);
        Ok(())
    })
}

