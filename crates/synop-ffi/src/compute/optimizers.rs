use synop_compute::{
    adadelta_fused_step as rust_adadelta_fused_step, adafactor_step as rust_adafactor_step,
    adagrad_fused_step as rust_adagrad_fused_step, adam_fused_step as rust_adam_fused_step,
    adamw_step as rust_adamw_step, l2_norm_sq_f32 as rust_l2_norm_sq_f32,
    layernorm_bwd as rust_layernorm_bwd, lion_fused_step as rust_lion_fused_step,
    nadam_fused_step as rust_nadam_fused_step, radam_fused_step as rust_radam_fused_step,
    rmsprop_fused_step as rust_rmsprop_fused_step, scale_inplace_f32 as rust_scale_inplace_f32,
    sdpa_bwd as rust_sdpa_bwd, sgd_fused_step as rust_sgd_fused_step,
    unary_math_bwd as rust_unary_math_bwd,
};
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SynopStatus, ffi_guard, map_compute_err, require_non_null, require_non_null_mut,
};

use super::types::{check_distinct_ptrs, decode_unary_op, write_optional_tensor};

// ============================================================================
// 10. Standalone Backward & Fused Optimizers
// ============================================================================

/// Backward pass for unary math ops (`0..=9`).
#[no_mangle]
pub extern "C" fn synop_compute_unary_math_bwd(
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
        let uop = decode_unary_op(op, param1, param2)?;
        let ctx = cpu_ctx()?;
        let dx = rust_unary_math_bwd(&ctx, hdy.as_dense(), hx.as_dense(), uop)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(dx);
        Ok(())
    })
}

/// Backward pass for LayerNorm (`out_dgamma`, `out_dbeta` are optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_layernorm_bwd(
    dy: *const SynopTensorHandle,
    x: *const SynopTensorHandle,
    gamma: *const SynopTensorHandle,
    mean: *const SynopTensorHandle,
    rstd: *const SynopTensorHandle,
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
        let (dx, dgamma, dbeta) = rust_layernorm_bwd(
            &ctx,
            hdy.as_dense(),
            hx.as_dense(),
            hg.as_dense(),
            hm.as_dense(),
            hr.as_dense(),
        )
        .map_err(map_compute_err)?;
        *out_dx_slot = SynopTensorHandle::into_raw(dx);
        write_optional_tensor(out_dgamma, dgamma);
        write_optional_tensor(out_dbeta, dbeta);
        Ok(())
    })
}

/// Backward pass for Scaled Dot-Product Attention (`out_dk`, `out_dv` optional).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_sdpa_bwd(
    do_t: *const SynopTensorHandle,
    q: *const SynopTensorHandle,
    k: *const SynopTensorHandle,
    v: *const SynopTensorHandle,
    o: *const SynopTensorHandle,
    lse: *const SynopTensorHandle,
    is_causal: bool,
    out_dq: *mut *mut SynopTensorHandle,
    out_dk: *mut *mut SynopTensorHandle,
    out_dv: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdo = require_non_null(do_t, "do_t")?;
        let hq = require_non_null(q, "q")?;
        let hk = require_non_null(k, "k")?;
        let hv = require_non_null(v, "v")?;
        let ho = require_non_null(o, "o")?;
        let hlse = require_non_null(lse, "lse")?;
        let out_dq_slot = require_non_null_mut(out_dq, "out_dq")?;
        let ctx = cpu_ctx()?;
        let (dq, dk, dv) = rust_sdpa_bwd(
            &ctx,
            hdo.as_dense(),
            hq.as_dense(),
            hk.as_dense(),
            hv.as_dense(),
            ho.as_dense(),
            hlse.as_dense(),
            is_causal,
        )
        .map_err(map_compute_err)?;
        *out_dq_slot = SynopTensorHandle::into_raw(dq);
        write_optional_tensor(out_dk, dk);
        write_optional_tensor(out_dv, dv);
        Ok(())
    })
}

/// In-place fused AdamW optimizer step.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_adamw_step(
    param: *mut SynopTensorHandle,
    grad: *const SynopTensorHandle,
    m: *mut SynopTensorHandle,
    v: *mut SynopTensorHandle,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u32,
) -> SynopStatus {
    ffi_guard(|| {
        check_distinct_ptrs(&[param as *const _, grad, m as *const _, v as *const _])?;
        let hp = require_non_null_mut(param, "param")?;
        let hg = require_non_null(grad, "grad")?;
        let hm = require_non_null_mut(m, "m")?;
        let hv = require_non_null_mut(v, "v")?;
        let ctx = cpu_ctx()?;
        rust_adamw_step(
            &ctx,
            hp.as_dense_mut(),
            hg.as_dense(),
            hm.as_dense_mut(),
            hv.as_dense_mut(),
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            step,
        )
        .map_err(map_compute_err)
    })
}

/// In-place fused Adam / AdamW / AMSGrad optimizer step (`v_max` is optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_adam_fused_step(
    param: *mut SynopTensorHandle,
    grad: *const SynopTensorHandle,
    m: *mut SynopTensorHandle,
    v: *mut SynopTensorHandle,
    v_max: *mut SynopTensorHandle,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    decoupled_wd: bool,
    step: u32,
) -> SynopStatus {
    ffi_guard(|| {
        check_distinct_ptrs(&[
            param as *const _,
            grad,
            m as *const _,
            v as *const _,
            v_max as *const _,
        ])?;
        let hp = require_non_null_mut(param, "param")?;
        let hg = require_non_null(grad, "grad")?;
        let hm = require_non_null_mut(m, "m")?;
        let hv = require_non_null_mut(v, "v")?;
        let hv_max = if v_max.is_null() {
            None
        } else {
            Some(require_non_null_mut(v_max, "v_max")?.as_dense_mut())
        };
        let ctx = cpu_ctx()?;
        rust_adam_fused_step(
            &ctx,
            hp.as_dense_mut(),
            hg.as_dense(),
            hm.as_dense_mut(),
            hv.as_dense_mut(),
            hv_max,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            decoupled_wd,
            step,
        )
        .map_err(map_compute_err)
    })
}

/// In-place fused SGD with momentum / dampening / Nesterov optimizer step.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_sgd_fused_step(
    param: *mut SynopTensorHandle,
    grad: *const SynopTensorHandle,
    vel: *mut SynopTensorHandle,
    lr: f32,
    momentum: f32,
    dampening: f32,
    weight_decay: f32,
    nesterov: bool,
    step: u32,
) -> SynopStatus {
    ffi_guard(|| {
        check_distinct_ptrs(&[param as *const _, grad, vel as *const _])?;
        let hp = require_non_null_mut(param, "param")?;
        let hg = require_non_null(grad, "grad")?;
        let hv = require_non_null_mut(vel, "vel")?;
        let ctx = cpu_ctx()?;
        rust_sgd_fused_step(
            &ctx,
            hp.as_dense_mut(),
            hg.as_dense(),
            hv.as_dense_mut(),
            lr,
            momentum,
            dampening,
            weight_decay,
            nesterov,
            step,
        )
        .map_err(map_compute_err)
    })
}

/// Computes squared L2 norm `sum(x_i^2)` in F64 accumulation.
#[no_mangle]
pub extern "C" fn synop_compute_l2_norm_sq_f32(
    x: *const SynopTensorHandle,
    out_norm_sq: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_ref = require_non_null_mut(out_norm_sq, "out_norm_sq")?;
        let ctx = cpu_ctx()?;
        *out_ref = rust_l2_norm_sq_f32(&ctx, hx.as_dense()).map_err(map_compute_err)?;
        Ok(())
    })
}

/// Scales `dst` in-place by `scale`.
#[no_mangle]
pub extern "C" fn synop_compute_scale_inplace_f32(
    dst: *mut SynopTensorHandle,
    scale: f32,
) -> SynopStatus {
    ffi_guard(|| {
        let hd = require_non_null_mut(dst, "dst")?;
        let ctx = cpu_ctx()?;
        rust_scale_inplace_f32(&ctx, hd.as_dense_mut(), scale).map_err(map_compute_err)
    })
}

// ============================================================================
// 10b. Additional Fused Optimizers (RMSProp, Adagrad, Adadelta, NAdam, RAdam, Lion, Adafactor)
// ============================================================================

/// In-place fused RMSProp optimizer step (supports momentum and centered mode).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_rmsprop_fused_step(
    param: *mut SynopTensorHandle,
    grad: *const SynopTensorHandle,
    v: *mut SynopTensorHandle,
    buf: *mut SynopTensorHandle,
    g_avg: *mut SynopTensorHandle,
    lr: f32,
    alpha: f32,
    eps: f32,
    weight_decay: f32,
    momentum: f32,
    centered: bool,
) -> SynopStatus {
    ffi_guard(|| {
        check_distinct_ptrs(&[
            param as *const _,
            grad,
            v as *const _,
            buf as *const _,
            g_avg as *const _,
        ])?;
        let hp = require_non_null_mut(param, "param")?;
        let hg = require_non_null(grad, "grad")?;
        let hv = require_non_null_mut(v, "v")?;
        let hb = require_non_null_mut(buf, "buf")?;
        let hga = require_non_null_mut(g_avg, "g_avg")?;
        let ctx = cpu_ctx()?;
        rust_rmsprop_fused_step(
            &ctx,
            hp.as_dense_mut(),
            hg.as_dense(),
            hv.as_dense_mut(),
            hb.as_dense_mut(),
            hga.as_dense_mut(),
            lr,
            alpha,
            eps,
            weight_decay,
            momentum,
            centered,
        )
        .map_err(map_compute_err)
    })
}

/// In-place fused Adagrad optimizer step.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_adagrad_fused_step(
    param: *mut SynopTensorHandle,
    grad: *const SynopTensorHandle,
    sum_sq: *mut SynopTensorHandle,
    lr: f32,
    lr_decay: f32,
    weight_decay: f32,
    eps: f32,
    step: u32,
) -> SynopStatus {
    ffi_guard(|| {
        check_distinct_ptrs(&[param as *const _, grad, sum_sq as *const _])?;
        let hp = require_non_null_mut(param, "param")?;
        let hg = require_non_null(grad, "grad")?;
        let hss = require_non_null_mut(sum_sq, "sum_sq")?;
        let ctx = cpu_ctx()?;
        rust_adagrad_fused_step(
            &ctx,
            hp.as_dense_mut(),
            hg.as_dense(),
            hss.as_dense_mut(),
            lr,
            lr_decay,
            weight_decay,
            eps,
            step,
        )
        .map_err(map_compute_err)
    })
}

/// In-place fused Adadelta optimizer step.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_adadelta_fused_step(
    param: *mut SynopTensorHandle,
    grad: *const SynopTensorHandle,
    sq_avg: *mut SynopTensorHandle,
    acc_delta: *mut SynopTensorHandle,
    lr: f32,
    rho: f32,
    eps: f32,
    weight_decay: f32,
) -> SynopStatus {
    ffi_guard(|| {
        check_distinct_ptrs(&[
            param as *const _,
            grad,
            sq_avg as *const _,
            acc_delta as *const _,
        ])?;
        let hp = require_non_null_mut(param, "param")?;
        let hg = require_non_null(grad, "grad")?;
        let hsa = require_non_null_mut(sq_avg, "sq_avg")?;
        let had = require_non_null_mut(acc_delta, "acc_delta")?;
        let ctx = cpu_ctx()?;
        rust_adadelta_fused_step(
            &ctx,
            hp.as_dense_mut(),
            hg.as_dense(),
            hsa.as_dense_mut(),
            had.as_dense_mut(),
            lr,
            rho,
            eps,
            weight_decay,
        )
        .map_err(map_compute_err)
    })
}

/// In-place fused NAdam optimizer step.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_nadam_fused_step(
    param: *mut SynopTensorHandle,
    grad: *const SynopTensorHandle,
    m: *mut SynopTensorHandle,
    v: *mut SynopTensorHandle,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    mu_t: f32,
    mu_next: f32,
    prod_mu_t: f32,
    prod_mu_next: f32,
    step: u32,
) -> SynopStatus {
    ffi_guard(|| {
        check_distinct_ptrs(&[param as *const _, grad, m as *const _, v as *const _])?;
        let hp = require_non_null_mut(param, "param")?;
        let hg = require_non_null(grad, "grad")?;
        let hm = require_non_null_mut(m, "m")?;
        let hv = require_non_null_mut(v, "v")?;
        let ctx = cpu_ctx()?;
        rust_nadam_fused_step(
            &ctx,
            hp.as_dense_mut(),
            hg.as_dense(),
            hm.as_dense_mut(),
            hv.as_dense_mut(),
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            mu_t,
            mu_next,
            prod_mu_t,
            prod_mu_next,
            step,
        )
        .map_err(map_compute_err)
    })
}

/// In-place fused RAdam (Rectified Adam) optimizer step.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_radam_fused_step(
    param: *mut SynopTensorHandle,
    grad: *const SynopTensorHandle,
    m: *mut SynopTensorHandle,
    v: *mut SynopTensorHandle,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u32,
) -> SynopStatus {
    ffi_guard(|| {
        check_distinct_ptrs(&[param as *const _, grad, m as *const _, v as *const _])?;
        let hp = require_non_null_mut(param, "param")?;
        let hg = require_non_null(grad, "grad")?;
        let hm = require_non_null_mut(m, "m")?;
        let hv = require_non_null_mut(v, "v")?;
        let ctx = cpu_ctx()?;
        rust_radam_fused_step(
            &ctx,
            hp.as_dense_mut(),
            hg.as_dense(),
            hm.as_dense_mut(),
            hv.as_dense_mut(),
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            step,
        )
        .map_err(map_compute_err)
    })
}

/// In-place fused Lion (EvoLved Sign Momentum) optimizer step.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_lion_fused_step(
    param: *mut SynopTensorHandle,
    grad: *const SynopTensorHandle,
    m: *mut SynopTensorHandle,
    lr: f32,
    beta1: f32,
    beta2: f32,
    weight_decay: f32,
) -> SynopStatus {
    ffi_guard(|| {
        check_distinct_ptrs(&[param as *const _, grad, m as *const _])?;
        let hp = require_non_null_mut(param, "param")?;
        let hg = require_non_null(grad, "grad")?;
        let hm = require_non_null_mut(m, "m")?;
        let ctx = cpu_ctx()?;
        rust_lion_fused_step(
            &ctx,
            hp.as_dense_mut(),
            hg.as_dense(),
            hm.as_dense_mut(),
            lr,
            beta1,
            beta2,
            weight_decay,
        )
        .map_err(map_compute_err)
    })
}

/// In-place Adafactor step (`v_col` is optional and may be `NULL` for 1-D/unfactored parameters).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_adafactor_step(
    param: *mut SynopTensorHandle,
    grad: *const SynopTensorHandle,
    v_row: *mut SynopTensorHandle,
    v_col: *mut SynopTensorHandle,
    lr: f32,
    beta2_t: f32,
    eps1: f32,
    clip_threshold: f32,
    weight_decay: f32,
) -> SynopStatus {
    ffi_guard(|| {
        check_distinct_ptrs(&[
            param as *const _,
            grad,
            v_row as *const _,
            v_col as *const _,
        ])?;
        let hp = require_non_null_mut(param, "param")?;
        let hg = require_non_null(grad, "grad")?;
        let hvr = require_non_null_mut(v_row, "v_row")?;
        let hvc = if v_col.is_null() {
            None
        } else {
            Some(require_non_null_mut(v_col, "v_col")?.as_dense_mut())
        };
        let ctx = cpu_ctx()?;
        rust_adafactor_step(
            &ctx,
            hp.as_dense_mut(),
            hg.as_dense(),
            hvr.as_dense_mut(),
            hvc,
            lr,
            beta2_t,
            eps1,
            clip_threshold,
            weight_decay,
        )
        .map_err(map_compute_err)
    })
}

