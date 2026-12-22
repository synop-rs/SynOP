use synop_compute::{
    AelifParams, C64, QuantizedTensorQ4_0, aelif_step as rust_aelif_step,
    bce_with_logits_fwd_bwd as rust_bce_with_logits_fwd_bwd,
    cross_entropy_fwd_bwd as rust_cross_entropy_fwd_bwd, fft_1d as rust_fft_1d,
    huber_loss_fwd_bwd as rust_huber_loss_fwd_bwd, kl_div_fwd_bwd as rust_kl_div_fwd_bwd,
    l1_loss_fwd_bwd as rust_l1_loss_fwd_bwd, lif_step as rust_lif_step,
    moe_topk_permute_fwd as rust_moe_topk_permute_fwd,
    moe_unpermute_combine_fwd as rust_moe_unpermute_combine_fwd,
    mse_loss_fwd_bwd as rust_mse_loss_fwd_bwd, nll_loss_fwd_bwd as rust_nll_loss_fwd_bwd,
    quantized_linear_q4_0 as rust_quantized_linear_q4_0, rope as rust_rope, sdpa as rust_sdpa,
    smooth_l1_loss_fwd_bwd as rust_smooth_l1_loss_fwd_bwd, ssm_scan as rust_ssm_scan,
    ttt_linear_inner_step as rust_ttt_linear_inner_step,
};
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SynopStatus, ffi_guard, map_compute_err,
    require_non_null, require_non_null_mut, require_slice, require_slice_mut,
};

use super::types::{SynopAelifParams, SynopComplex64, decode_loss_reduction, write_optional_tensor};

// ============================================================================
// 8. Attention / RoPE / SSM / Quant / MoE / SNN / Spectral
// ============================================================================

/// Scaled Dot-Product Attention (`out_lse` is optional and may be `NULL`).
#[no_mangle]
pub extern "C" fn synop_compute_sdpa(
    q: *const SynopTensorHandle,
    k: *const SynopTensorHandle,
    v: *const SynopTensorHandle,
    is_causal: bool,
    out_o: *mut *mut SynopTensorHandle,
    out_lse: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hq = require_non_null(q, "q")?;
        let hk = require_non_null(k, "k")?;
        let hv = require_non_null(v, "v")?;
        let out_o_slot = require_non_null_mut(out_o, "out_o")?;
        let ctx = cpu_ctx()?;
        let (o, lse) = rust_sdpa(&ctx, hq.as_dense(), hk.as_dense(), hv.as_dense(), is_causal)
            .map_err(map_compute_err)?;
        *out_o_slot = SynopTensorHandle::into_raw(o);
        write_optional_tensor(out_lse, lse);
        Ok(())
    })
}

/// Rotary Position Embedding (`RoPE`).
#[no_mangle]
pub extern "C" fn synop_compute_rope(
    x: *const SynopTensorHandle,
    theta: f32,
    pos_offset: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_rope(&ctx, hx.as_dense(), theta, pos_offset).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Selective State-Space Model (Mamba) scan (`out_h` is optional and may be `NULL`).
#[no_mangle]
pub extern "C" fn synop_compute_ssm_scan(
    x: *const SynopTensorHandle,
    a: *const SynopTensorHandle,
    b_in: *const SynopTensorHandle,
    c_out: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
    out_h: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b_in, "b_in")?;
        let hc = require_non_null(c_out, "c_out")?;
        let out_y_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let (y, h) = rust_ssm_scan(
            &ctx,
            hx.as_dense(),
            ha.as_dense(),
            hb.as_dense(),
            hc.as_dense(),
        )
        .map_err(map_compute_err)?;
        *out_y_slot = SynopTensorHandle::into_raw(y);
        write_optional_tensor(out_h, h);
        Ok(())
    })
}

/// Quantizes `weights_f32[out_features, in_features]` into GGUF `Q4_0` and runs
/// `synop_compute::quantized_linear_q4_0(x, w_q4_0)`.
#[no_mangle]
pub extern "C" fn synop_compute_quantized_linear_q4_0(
    x: *const SynopTensorHandle,
    weights_f32: *const f32,
    weights_len: usize,
    out_features: usize,
    in_features: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let w_s = require_slice(weights_f32, weights_len, "weights_f32")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let qw = QuantizedTensorQ4_0::quantize_from_f32(&ctx, out_features, in_features, w_s)
            .map_err(map_compute_err)?;
        let out = rust_quantized_linear_q4_0(&ctx, hx.as_dense(), &qw).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Leaky Integrate-and-Fire (LIF) SNN neuron step (`out_v_next`, `out_v_pre` optional).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_lif_step(
    x: *const SynopTensorHandle,
    v_prev: *const SynopTensorHandle,
    beta: f32,
    threshold: f32,
    out_spikes: *mut *mut SynopTensorHandle,
    out_v_next: *mut *mut SynopTensorHandle,
    out_v_pre: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hv = require_non_null(v_prev, "v_prev")?;
        let out_s_slot = require_non_null_mut(out_spikes, "out_spikes")?;
        let ctx = cpu_ctx()?;
        let (spikes, v_next, v_pre) =
            rust_lif_step(&ctx, hx.as_dense(), hv.as_dense(), beta, threshold)
                .map_err(map_compute_err)?;
        *out_s_slot = SynopTensorHandle::into_raw(spikes);
        write_optional_tensor(out_v_next, v_next);
        write_optional_tensor(out_v_pre, v_pre);
        Ok(())
    })
}

/// Writes `AelifParams::default()` into `out`.
#[no_mangle]
pub extern "C" fn synop_compute_aelif_params_default(out: *mut SynopAelifParams) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let d = AelifParams::default();
        *out_ref = SynopAelifParams {
            c_mem: d.c_mem,
            g_leak: d.g_leak,
            e_leak: d.e_leak,
            v_thresh: d.v_thresh,
            delta_t: d.delta_t,
            v_peak: d.v_peak,
            v_reset: d.v_reset,
            tau_w: d.tau_w,
            a_subthresh: d.a_subthresh,
            b_spike_adapt: d.b_spike_adapt,
            dt: d.dt,
            exp_clamp: d.exp_clamp,
        };
        Ok(())
    })
}

/// Adaptive Exponential LIF (AdEx / AELIF) SNN neuron step (`out_v_next`, `out_w_next`, `out_v_pre` optional).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_aelif_step(
    current: *const SynopTensorHandle,
    v_prev: *const SynopTensorHandle,
    w_prev: *const SynopTensorHandle,
    params: *const SynopAelifParams,
    out_spikes: *mut *mut SynopTensorHandle,
    out_v_next: *mut *mut SynopTensorHandle,
    out_w_next: *mut *mut SynopTensorHandle,
    out_v_pre: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hc = require_non_null(current, "current")?;
        let hv = require_non_null(v_prev, "v_prev")?;
        let hw = require_non_null(w_prev, "w_prev")?;
        let p = require_non_null(params, "params")?;
        let out_s_slot = require_non_null_mut(out_spikes, "out_spikes")?;
        let ap = AelifParams {
            c_mem: p.c_mem,
            g_leak: p.g_leak,
            e_leak: p.e_leak,
            v_thresh: p.v_thresh,
            delta_t: p.delta_t,
            v_peak: p.v_peak,
            v_reset: p.v_reset,
            tau_w: p.tau_w,
            a_subthresh: p.a_subthresh,
            b_spike_adapt: p.b_spike_adapt,
            dt: p.dt,
            exp_clamp: p.exp_clamp,
        };
        let ctx = cpu_ctx()?;
        let (spikes, v_next, w_next, v_pre) =
            rust_aelif_step(&ctx, hc.as_dense(), hv.as_dense(), hw.as_dense(), ap)
                .map_err(map_compute_err)?;
        *out_s_slot = SynopTensorHandle::into_raw(spikes);
        write_optional_tensor(out_v_next, v_next);
        write_optional_tensor(out_w_next, w_next);
        write_optional_tensor(out_v_pre, v_pre);
        Ok(())
    })
}

/// MoE Top-K token permutation (`x[T, D]`, `src_tokens[M]` of dtype `I32`).
#[no_mangle]
pub extern "C" fn synop_compute_moe_topk_permute(
    x: *const SynopTensorHandle,
    src_tokens: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hs = require_non_null(src_tokens, "src_tokens")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_moe_topk_permute_fwd(&ctx, hx.as_dense(), hs.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// MoE unpermute & weighted scatter-combine (`expert_out[M, D]`, `src_tokens[M]` `I32`, `weights[M]` `F32`).
#[no_mangle]
pub extern "C" fn synop_compute_moe_unpermute_combine(
    expert_out: *const SynopTensorHandle,
    src_tokens: *const SynopTensorHandle,
    weights: *const SynopTensorHandle,
    num_tokens: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let he = require_non_null(expert_out, "expert_out")?;
        let hs = require_non_null(src_tokens, "src_tokens")?;
        let hw = require_non_null(weights, "weights")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_moe_unpermute_combine_fwd(
            &ctx,
            he.as_dense(),
            hs.as_dense(),
            hw.as_dense(),
            num_tokens,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// 1-D FFT / IFFT (radix-2 + Bluestein arbitrary-length) over `SynopComplex64[0..len]`.
#[no_mangle]
pub extern "C" fn synop_compute_fft_1d(
    input: *const SynopComplex64,
    len: usize,
    inverse: bool,
    out: *mut SynopComplex64,
    out_cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let inp = require_slice(input, len, "input")?;
        if out_cap < len {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out capacity {out_cap} < len {len}"),
            ));
        }
        let dst = require_slice_mut(out, len, "out")?;
        let mut c_in = Vec::with_capacity(len);
        for (i, z) in inp.iter().enumerate() {
            if !z.re.is_finite() || !z.im.is_finite() {
                return Err((
                    SYNOP_ERR_NON_FINITE,
                    format!("non-finite complex input at index {i}"),
                ));
            }
            c_in.push(C64::new(z.re, z.im));
        }
        let res = rust_fft_1d(&c_in, inverse);
        for (slot, v) in dst.iter_mut().zip(res.iter()) {
            *slot = SynopComplex64 { re: v.re, im: v.im };
        }
        Ok(())
    })
}

/// Test-Time Training (TTT-Linear) inner fast-weight update + query residual
/// (`out_w_next`, `out_b_next` are optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_ttt_linear_inner_step(
    xk: *const SynopTensorHandle,
    xv: *const SynopTensorHandle,
    xq: *const SynopTensorHandle,
    w_fast: *const SynopTensorHandle,
    b_fast: *const SynopTensorHandle,
    eta: *const f32,
    eta_len: usize,
    eps: f32,
    out_y: *mut *mut SynopTensorHandle,
    out_w_next: *mut *mut SynopTensorHandle,
    out_b_next: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hxk = require_non_null(xk, "xk")?;
        let hxv = require_non_null(xv, "xv")?;
        let hxq = require_non_null(xq, "xq")?;
        let hwf = require_non_null(w_fast, "w_fast")?;
        let hbf = require_non_null(b_fast, "b_fast")?;
        let eta_s = require_slice(eta, eta_len, "eta")?;
        let out_y_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let (y, w_next, b_next) = rust_ttt_linear_inner_step(
            &ctx,
            hxk.as_dense(),
            hxv.as_dense(),
            hxq.as_dense(),
            hwf.as_dense(),
            hbf.as_dense(),
            eta_s,
            eps,
        )
        .map_err(map_compute_err)?;
        *out_y_slot = SynopTensorHandle::into_raw(y);
        write_optional_tensor(out_w_next, w_next);
        write_optional_tensor(out_b_next, b_next);
        Ok(())
    })
}

// ============================================================================
// 9. Loss Forward + Backward (`scalar loss + SynopTensorHandle* grad`)
// ============================================================================

/// Cross-entropy loss + gradient (`logits[N, V]`, `targets[N]` of dtype `U32`).
#[no_mangle]
pub extern "C" fn synop_compute_cross_entropy_fwd_bwd(
    logits: *const SynopTensorHandle,
    targets: *const SynopTensorHandle,
    out_loss: *mut f32,
    out_grad: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hl = require_non_null(logits, "logits")?;
        let ht = require_non_null(targets, "targets")?;
        let loss_ref = require_non_null_mut(out_loss, "out_loss")?;
        let grad_slot = require_non_null_mut(out_grad, "out_grad")?;
        let ctx = cpu_ctx()?;
        let (loss, grad) =
            rust_cross_entropy_fwd_bwd(&ctx, hl.as_dense(), ht.as_dense()).map_err(map_compute_err)?;
        *loss_ref = loss;
        *grad_slot = SynopTensorHandle::into_raw(grad);
        Ok(())
    })
}

/// Mean-squared-error loss + gradient.
#[no_mangle]
pub extern "C" fn synop_compute_mse_loss_fwd_bwd(
    pred: *const SynopTensorHandle,
    target: *const SynopTensorHandle,
    out_loss: *mut f32,
    out_grad: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(pred, "pred")?;
        let ht = require_non_null(target, "target")?;
        let loss_ref = require_non_null_mut(out_loss, "out_loss")?;
        let grad_slot = require_non_null_mut(out_grad, "out_grad")?;
        let ctx = cpu_ctx()?;
        let (loss, grad) =
            rust_mse_loss_fwd_bwd(&ctx, hp.as_dense(), ht.as_dense()).map_err(map_compute_err)?;
        *loss_ref = loss;
        *grad_slot = SynopTensorHandle::into_raw(grad);
        Ok(())
    })
}

/// L1 (MAE) loss + gradient.
#[no_mangle]
pub extern "C" fn synop_compute_l1_loss_fwd_bwd(
    pred: *const SynopTensorHandle,
    target: *const SynopTensorHandle,
    out_loss: *mut f32,
    out_grad: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(pred, "pred")?;
        let ht = require_non_null(target, "target")?;
        let loss_ref = require_non_null_mut(out_loss, "out_loss")?;
        let grad_slot = require_non_null_mut(out_grad, "out_grad")?;
        let ctx = cpu_ctx()?;
        let (loss, grad) =
            rust_l1_loss_fwd_bwd(&ctx, hp.as_dense(), ht.as_dense()).map_err(map_compute_err)?;
        *loss_ref = loss;
        *grad_slot = SynopTensorHandle::into_raw(grad);
        Ok(())
    })
}

/// Huber loss + gradient with transition threshold `delta`.
#[no_mangle]
pub extern "C" fn synop_compute_huber_loss_fwd_bwd(
    pred: *const SynopTensorHandle,
    target: *const SynopTensorHandle,
    delta: f32,
    out_loss: *mut f32,
    out_grad: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(pred, "pred")?;
        let ht = require_non_null(target, "target")?;
        let loss_ref = require_non_null_mut(out_loss, "out_loss")?;
        let grad_slot = require_non_null_mut(out_grad, "out_grad")?;
        let ctx = cpu_ctx()?;
        let (loss, grad) = rust_huber_loss_fwd_bwd(&ctx, hp.as_dense(), ht.as_dense(), delta)
            .map_err(map_compute_err)?;
        *loss_ref = loss;
        *grad_slot = SynopTensorHandle::into_raw(grad);
        Ok(())
    })
}

/// Binary cross-entropy with logits + gradient.
#[no_mangle]
pub extern "C" fn synop_compute_bce_with_logits_fwd_bwd(
    logits: *const SynopTensorHandle,
    targets: *const SynopTensorHandle,
    out_loss: *mut f32,
    out_grad: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hl = require_non_null(logits, "logits")?;
        let ht = require_non_null(targets, "targets")?;
        let loss_ref = require_non_null_mut(out_loss, "out_loss")?;
        let grad_slot = require_non_null_mut(out_grad, "out_grad")?;
        let ctx = cpu_ctx()?;
        let (loss, grad) = rust_bce_with_logits_fwd_bwd(&ctx, hl.as_dense(), ht.as_dense())
            .map_err(map_compute_err)?;
        *loss_ref = loss;
        *grad_slot = SynopTensorHandle::into_raw(grad);
        Ok(())
    })
}

/// KL-divergence loss + gradient (`log_probs`, `target_probs`).
#[no_mangle]
pub extern "C" fn synop_compute_kl_div_fwd_bwd(
    log_probs: *const SynopTensorHandle,
    target_probs: *const SynopTensorHandle,
    out_loss: *mut f32,
    out_grad: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hl = require_non_null(log_probs, "log_probs")?;
        let ht = require_non_null(target_probs, "target_probs")?;
        let loss_ref = require_non_null_mut(out_loss, "out_loss")?;
        let grad_slot = require_non_null_mut(out_grad, "out_grad")?;
        let ctx = cpu_ctx()?;
        let (loss, grad) =
            rust_kl_div_fwd_bwd(&ctx, hl.as_dense(), ht.as_dense()).map_err(map_compute_err)?;
        *loss_ref = loss;
        *grad_slot = SynopTensorHandle::into_raw(grad);
        Ok(())
    })
}

/// Smooth L1 loss + gradient (`reduction: 0=Mean, 1=Sum, 2=None`).
#[no_mangle]
pub extern "C" fn synop_compute_smooth_l1_loss_fwd_bwd(
    pred: *const SynopTensorHandle,
    target: *const SynopTensorHandle,
    beta: f32,
    reduction: u32,
    out_loss: *mut f32,
    out_grad: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(pred, "pred")?;
        let ht = require_non_null(target, "target")?;
        let loss_ref = require_non_null_mut(out_loss, "out_loss")?;
        let grad_slot = require_non_null_mut(out_grad, "out_grad")?;
        let red = decode_loss_reduction(reduction)?;
        let ctx = cpu_ctx()?;
        let (loss, grad) =
            rust_smooth_l1_loss_fwd_bwd(&ctx, hp.as_dense(), ht.as_dense(), beta, red)
                .map_err(map_compute_err)?;
        *loss_ref = loss;
        *grad_slot = SynopTensorHandle::into_raw(grad);
        Ok(())
    })
}

/// Negative log-likelihood loss + gradient (`targets` `U32`; `ignore_index < 0` disables ignore).
#[no_mangle]
pub extern "C" fn synop_compute_nll_loss_fwd_bwd(
    log_probs: *const SynopTensorHandle,
    targets: *const SynopTensorHandle,
    ignore_index: i64,
    reduction: u32,
    out_loss: *mut f32,
    out_grad: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hl = require_non_null(log_probs, "log_probs")?;
        let ht = require_non_null(targets, "targets")?;
        let loss_ref = require_non_null_mut(out_loss, "out_loss")?;
        let grad_slot = require_non_null_mut(out_grad, "out_grad")?;
        let red = decode_loss_reduction(reduction)?;
        let ign = if ignore_index < 0 {
            None
        } else {
            let v = u32::try_from(ignore_index).map_err(|_| {
                (
                    SYNOP_ERR_INVALID_ARG,
                    format!("ignore_index out of u32 range: {ignore_index}"),
                )
            })?;
            Some(v)
        };
        let ctx = cpu_ctx()?;
        let (loss, grad) = rust_nll_loss_fwd_bwd(&ctx, hl.as_dense(), ht.as_dense(), ign, red)
            .map_err(map_compute_err)?;
        *loss_ref = loss;
        *grad_slot = SynopTensorHandle::into_raw(grad);
        Ok(())
    })
}

