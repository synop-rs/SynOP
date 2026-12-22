use synop_compute::{
    TypedTensor, Unverified, activation as rust_activation, add_bias as rust_add_bias,
    apply_additive_mask as rust_apply_additive_mask, batchnorm2d as rust_batchnorm2d,
    binary_broadcast as rust_binary_broadcast, cmp_broadcast as rust_cmp_broadcast,
    dropout as rust_dropout, embedding as rust_embedding, geglu as rust_geglu,
    groupnorm as rust_groupnorm, layernorm as rust_layernorm,
    log_softmax_mask_safe as rust_log_softmax_mask_safe, masked_fill as rust_masked_fill,
    prelu as rust_prelu, rmsnorm as rust_rmsnorm, swiglu as rust_swiglu,
    unary_math as rust_unary_math,
};
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SynopStatus, ffi_guard, map_compute_err, require_non_null, require_non_null_mut,
};

use super::types::{
    decode_activation_op, decode_binary_op, decode_cmp_op, decode_unary_op,
    write_optional_tensor,
};

// ============================================================================
// 4. Core Tensor Ops, Broadcast, Cmp, Activations, Unary Math & MaskSafe Ops
// ============================================================================

/// N-D broadcasting binary op (`0=Add, 1=Sub, 2=Mul, 3=Div, 4=Max, 5=Min`).
#[no_mangle]
pub extern "C" fn synop_compute_binary_broadcast(
    a: *const SynopTensorHandle,
    b: *const SynopTensorHandle,
    op: u32,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b, "b")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let bop = decode_binary_op(op)?;
        let ctx = cpu_ctx()?;
        let out =
            rust_binary_broadcast(&ctx, ha.as_dense(), hb.as_dense(), bop).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// N-D broadcasting comparison (`0=Eq, 1=Ne, 2=Lt, 3=Le, 4=Gt, 5=Ge`).
#[no_mangle]
pub extern "C" fn synop_compute_cmp_broadcast(
    a: *const SynopTensorHandle,
    b: *const SynopTensorHandle,
    op: u32,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b, "b")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let cop = decode_cmp_op(op)?;
        let ctx = cpu_ctx()?;
        let out =
            rust_cmp_broadcast(&ctx, ha.as_dense(), hb.as_dense(), cop).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Replaces elements of `x` where `mask != 0.0` with `value`.
#[no_mangle]
pub extern "C" fn synop_compute_masked_fill(
    x: *const SynopTensorHandle,
    mask: *const SynopTensorHandle,
    value: f32,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hm = require_non_null(mask, "mask")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_masked_fill(&ctx, hx.as_dense(), hm.as_dense(), value)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Elementwise activation (`0..=17`, matching `ActivationOp::tag_and_params`).
#[no_mangle]
pub extern "C" fn synop_compute_activation(
    x: *const SynopTensorHandle,
    op: u32,
    param1: f32,
    param2: f32,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let aop = decode_activation_op(op, param1, param2)?;
        let ctx = cpu_ctx()?;
        let out = rust_activation(&ctx, hx.as_dense(), aop).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Elementwise unary math (`0..=9`, matching `UnaryMathOp::tag_and_params`).
#[no_mangle]
pub extern "C" fn synop_compute_unary_math(
    x: *const SynopTensorHandle,
    op: u32,
    param1: f32,
    param2: f32,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let uop = decode_unary_op(op, param1, param2)?;
        let ctx = cpu_ctx()?;
        let out = rust_unary_math(&ctx, hx.as_dense(), uop).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Fused SwiGLU (`silu(gate) * up`).
#[no_mangle]
pub extern "C" fn synop_compute_swiglu(
    gate: *const SynopTensorHandle,
    up: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hg = require_non_null(gate, "gate")?;
        let hu = require_non_null(up, "up")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_swiglu(&ctx, hg.as_dense(), hu.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Fused GeGLU (`gelu(gate) * up`).
#[no_mangle]
pub extern "C" fn synop_compute_geglu(
    gate: *const SynopTensorHandle,
    up: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hg = require_non_null(gate, "gate")?;
        let hu = require_non_null(up, "up")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_geglu(&ctx, hg.as_dense(), hu.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Parametric ReLU (`PReLU`) with scalar or per-channel `weight`.
#[no_mangle]
pub extern "C" fn synop_compute_prelu(
    x: *const SynopTensorHandle,
    weight: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hw = require_non_null(weight, "weight")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_prelu(&ctx, hx.as_dense(), hw.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Embedding table lookup (`table[V, D]`, `ids[...]` of dtype `U32`).
#[no_mangle]
pub extern "C" fn synop_compute_embedding(
    table: *const SynopTensorHandle,
    ids: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ht = require_non_null(table, "table")?;
        let hi = require_non_null(ids, "ids")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_embedding(&ctx, ht.as_dense(), hi.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Adds 1-D `bias` along `axis` of `x`.
#[no_mangle]
pub extern "C" fn synop_compute_add_bias(
    x: *const SynopTensorHandle,
    bias: *const SynopTensorHandle,
    axis: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hb = require_non_null(bias, "bias")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out =
            rust_add_bias(&ctx, hx.as_dense(), hb.as_dense(), axis).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Deterministic Philox inverted dropout with drop probability `p` and seed `seed`.
#[no_mangle]
pub extern "C" fn synop_compute_dropout(
    x: *const SynopTensorHandle,
    p: f32,
    seed: u64,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_dropout(&ctx, hx.as_dense(), p, seed).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Applies an additive `MaskSafe` mask (`0.0` / `-Inf`) to `Finite` `scores`, producing a
/// `MaskSafe` tensor (`TypedTensor<Finite> + TypedTensor<MaskSafe> -> TypedTensor<MaskSafe>`).
#[no_mangle]
pub extern "C" fn synop_compute_apply_additive_mask(
    scores: *const SynopTensorHandle,
    mask: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hs = require_non_null(scores, "scores")?;
        let hm = require_non_null(mask, "mask")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let fs = TypedTensor::<Unverified>::from_raw(hs.as_dense().clone())
            .verify_finite(&ctx, "synop_compute_apply_additive_mask(scores)")
            .map_err(map_compute_err)?;
        let mm = TypedTensor::<Unverified>::from_raw(hm.as_dense().clone())
            .verify_mask_safe(&ctx, "synop_compute_apply_additive_mask(mask)")
            .map_err(map_compute_err)?;
        let out = rust_apply_additive_mask(&ctx, &fs, &mm).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out.into_dense());
        Ok(())
    })
}

/// Purifying `MaskSafe -> Finite` log-softmax across the C99 boundary.
#[no_mangle]
pub extern "C" fn synop_compute_log_softmax_mask_safe(
    logits: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hl = require_non_null(logits, "logits")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let ms = TypedTensor::<Unverified>::from_raw(hl.as_dense().clone())
            .verify_mask_safe(&ctx, "synop_compute_log_softmax_mask_safe")
            .map_err(map_compute_err)?;
        let out = rust_log_softmax_mask_safe(&ctx, &ms).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out.into_dense());
        Ok(())
    })
}

// ============================================================================
// 5. Normalization Ops
// ============================================================================

/// RMSNorm forward (`out_rstd` is optional and may be `NULL`).
#[no_mangle]
pub extern "C" fn synop_compute_rmsnorm(
    x: *const SynopTensorHandle,
    weight: *const SynopTensorHandle,
    eps: f32,
    out_y: *mut *mut SynopTensorHandle,
    out_rstd: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hw = require_non_null(weight, "weight")?;
        let out_y_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let (y, rstd) =
            rust_rmsnorm(&ctx, hx.as_dense(), hw.as_dense(), eps).map_err(map_compute_err)?;
        *out_y_slot = SynopTensorHandle::into_raw(y);
        write_optional_tensor(out_rstd, rstd);
        Ok(())
    })
}

/// LayerNorm forward (`out_mean` and `out_rstd` are optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_layernorm(
    x: *const SynopTensorHandle,
    gamma: *const SynopTensorHandle,
    beta: *const SynopTensorHandle,
    eps: f32,
    out_y: *mut *mut SynopTensorHandle,
    out_mean: *mut *mut SynopTensorHandle,
    out_rstd: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hg = require_non_null(gamma, "gamma")?;
        let hb = require_non_null(beta, "beta")?;
        let out_y_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let (y, mean, rstd) = rust_layernorm(
            &ctx,
            hx.as_dense(),
            hg.as_dense(),
            hb.as_dense(),
            eps,
        )
        .map_err(map_compute_err)?;
        *out_y_slot = SynopTensorHandle::into_raw(y);
        write_optional_tensor(out_mean, mean);
        write_optional_tensor(out_rstd, rstd);
        Ok(())
    })
}

/// GroupNorm forward (`out_mean` and `out_rstd` are optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_groupnorm(
    x: *const SynopTensorHandle,
    gamma: *const SynopTensorHandle,
    beta: *const SynopTensorHandle,
    num_groups: usize,
    eps: f32,
    out_y: *mut *mut SynopTensorHandle,
    out_mean: *mut *mut SynopTensorHandle,
    out_rstd: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hg = require_non_null(gamma, "gamma")?;
        let hb = require_non_null(beta, "beta")?;
        let out_y_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let (y, mean, rstd) = rust_groupnorm(
            &ctx,
            hx.as_dense(),
            hg.as_dense(),
            hb.as_dense(),
            num_groups,
            eps,
        )
        .map_err(map_compute_err)?;
        *out_y_slot = SynopTensorHandle::into_raw(y);
        write_optional_tensor(out_mean, mean);
        write_optional_tensor(out_rstd, rstd);
        Ok(())
    })
}

/// BatchNorm2D forward (`out_saved_mean`, `out_saved_rstd`, `out_new_running_mean`,
/// and `out_new_running_var` are optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_batchnorm2d(
    x: *const SynopTensorHandle,
    gamma: *const SynopTensorHandle,
    beta: *const SynopTensorHandle,
    running_mean: *const SynopTensorHandle,
    running_var: *const SynopTensorHandle,
    is_train: bool,
    momentum: f32,
    eps: f32,
    out_y: *mut *mut SynopTensorHandle,
    out_saved_mean: *mut *mut SynopTensorHandle,
    out_saved_rstd: *mut *mut SynopTensorHandle,
    out_new_running_mean: *mut *mut SynopTensorHandle,
    out_new_running_var: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hg = require_non_null(gamma, "gamma")?;
        let hb = require_non_null(beta, "beta")?;
        let hrm = require_non_null(running_mean, "running_mean")?;
        let hrv = require_non_null(running_var, "running_var")?;
        let out_y_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let (y, sm, sr, nrm, nrv) = rust_batchnorm2d(
            &ctx,
            hx.as_dense(),
            hg.as_dense(),
            hb.as_dense(),
            hrm.as_dense(),
            hrv.as_dense(),
            is_train,
            momentum,
            eps,
        )
        .map_err(map_compute_err)?;
        *out_y_slot = SynopTensorHandle::into_raw(y);
        write_optional_tensor(out_saved_mean, sm);
        write_optional_tensor(out_saved_rstd, sr);
        write_optional_tensor(out_new_running_mean, nrm);
        write_optional_tensor(out_new_running_var, nrv);
        Ok(())
    })
}

