use synop_autograd::NodeId;
use synop_compute::DenseTensor;
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SynopStatus, ffi_guard, map_compute_err, require_non_null, require_non_null_mut,
};

use super::types::{
    SynopGradStoreHandle, SynopTapeHandle, SynopTapeLossNode, SynopTrackedTensorHandle,
    parse_reduction_tag,
};

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_autograd_tape_conv2d(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    w: *const SynopTrackedTensorHandle,
    bias: *const SynopTrackedTensorHandle,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    dil_h: usize,
    dil_w: usize,
    groups: usize,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let hw = require_non_null(w, "w")?;
        let bias_opt = if bias.is_null() {
            None
        } else {
            Some(&require_non_null(bias, "bias")?.inner)
        };
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .conv2d(
                &hx.inner,
                &hw.inner,
                bias_opt,
                [stride_h, stride_w],
                [pad_h, pad_w],
                [dil_h, dil_w],
                groups,
            )
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_autograd_tape_max_pool2d(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    kernel_h: usize,
    kernel_w: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .max_pool2d(&hx.inner, [kernel_h, kernel_w], [stride_h, stride_w], [pad_h, pad_w])
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_autograd_tape_avg_pool2d(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    kernel_h: usize,
    kernel_w: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .avg_pool2d(&hx.inner, [kernel_h, kernel_w], [stride_h, stride_w], [pad_h, pad_w])
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_adaptive_avg_pool2d(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    out_h: usize,
    out_w: usize,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .adaptive_avg_pool2d(&hx.inner, [out_h, out_w])
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_autograd_tape_lif_step(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    v_prev: *const SynopTrackedTensorHandle,
    beta: f32,
    threshold: f32,
    surrogate_alpha: f32,
    out_spikes: *mut *mut SynopTrackedTensorHandle,
    out_v_next: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let hv = require_non_null(v_prev, "v_prev")?;
        let out_s = require_non_null_mut(out_spikes, "out_spikes")?;
        let out_v = require_non_null_mut(out_v_next, "out_v_next")?;
        let (spikes, v_next) = t
            .inner
            .lif_step(&hx.inner, &hv.inner, beta, threshold, surrogate_alpha)
            .map_err(map_compute_err)?;
        *out_s = SynopTrackedTensorHandle::into_raw(spikes);
        *out_v = SynopTrackedTensorHandle::into_raw(v_next);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_ssm_scan(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    a: *const SynopTrackedTensorHandle,
    b_in: *const SynopTrackedTensorHandle,
    c_out: *const SynopTrackedTensorHandle,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b_in, "b_in")?;
        let hc = require_non_null(c_out, "c_out")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .ssm_scan(&hx.inner, &ha.inner, &hb.inner, &hc.inner)
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_dropout(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    p: f32,
    seed: u64,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .dropout(&hx.inner, p, seed)
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_pow_scalar(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    p: f32,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t.inner.pow_scalar(&hx.inner, p).map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_clamp(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    lo: f32,
    hi: f32,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t.inner.clamp(&hx.inner, lo, hi).map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_cross_entropy_loss(
    tape: *mut SynopTapeHandle,
    logits: *const SynopTrackedTensorHandle,
    targets: *const SynopTensorHandle,
    out: *mut SynopTapeLossNode,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hl = require_non_null(logits, "logits")?;
        let ht = require_non_null(targets, "targets")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let (loss, id) = t
            .inner
            .cross_entropy_loss(&hl.inner, ht.as_dense())
            .map_err(map_compute_err)?;
        *out_ref = SynopTapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_nll_loss(
    tape: *mut SynopTapeHandle,
    log_probs: *const SynopTrackedTensorHandle,
    targets: *const SynopTensorHandle,
    has_ignore_index: bool,
    ignore_index: u32,
    reduction: u32,
    out: *mut SynopTapeLossNode,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hl = require_non_null(log_probs, "log_probs")?;
        let ht = require_non_null(targets, "targets")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let red = parse_reduction_tag(reduction)?;
        let ign = if has_ignore_index {
            Some(ignore_index)
        } else {
            None
        };
        let (loss, id) = t
            .inner
            .nll_loss(&hl.inner, ht.as_dense(), ign, red)
            .map_err(map_compute_err)?;
        *out_ref = SynopTapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_mse_loss(
    tape: *mut SynopTapeHandle,
    pred: *const SynopTrackedTensorHandle,
    target: *const SynopTensorHandle,
    out: *mut SynopTapeLossNode,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hp = require_non_null(pred, "pred")?;
        let ht = require_non_null(target, "target")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let (loss, id) = t
            .inner
            .mse_loss(&hp.inner, ht.as_dense())
            .map_err(map_compute_err)?;
        *out_ref = SynopTapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_l1_loss(
    tape: *mut SynopTapeHandle,
    pred: *const SynopTrackedTensorHandle,
    target: *const SynopTensorHandle,
    out: *mut SynopTapeLossNode,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hp = require_non_null(pred, "pred")?;
        let ht = require_non_null(target, "target")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let (loss, id) = t
            .inner
            .l1_loss(&hp.inner, ht.as_dense())
            .map_err(map_compute_err)?;
        *out_ref = SynopTapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_huber_loss(
    tape: *mut SynopTapeHandle,
    pred: *const SynopTrackedTensorHandle,
    target: *const SynopTensorHandle,
    delta: f32,
    out: *mut SynopTapeLossNode,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hp = require_non_null(pred, "pred")?;
        let ht = require_non_null(target, "target")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let (loss, id) = t
            .inner
            .huber_loss(&hp.inner, ht.as_dense(), delta)
            .map_err(map_compute_err)?;
        *out_ref = SynopTapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_smooth_l1_loss(
    tape: *mut SynopTapeHandle,
    pred: *const SynopTrackedTensorHandle,
    target: *const SynopTensorHandle,
    beta: f32,
    reduction: u32,
    out: *mut SynopTapeLossNode,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hp = require_non_null(pred, "pred")?;
        let ht = require_non_null(target, "target")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let red = parse_reduction_tag(reduction)?;
        let (loss, id) = t
            .inner
            .smooth_l1_loss(&hp.inner, ht.as_dense(), beta, red)
            .map_err(map_compute_err)?;
        *out_ref = SynopTapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_bce_with_logits_loss(
    tape: *mut SynopTapeHandle,
    logits: *const SynopTrackedTensorHandle,
    targets: *const SynopTensorHandle,
    out: *mut SynopTapeLossNode,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hl = require_non_null(logits, "logits")?;
        let ht = require_non_null(targets, "targets")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let (loss, id) = t
            .inner
            .bce_with_logits_loss(&hl.inner, ht.as_dense())
            .map_err(map_compute_err)?;
        *out_ref = SynopTapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_kl_div_loss(
    tape: *mut SynopTapeHandle,
    log_probs: *const SynopTrackedTensorHandle,
    target_probs: *const SynopTensorHandle,
    out: *mut SynopTapeLossNode,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hl = require_non_null(log_probs, "log_probs")?;
        let ht = require_non_null(target_probs, "target_probs")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let (loss, id) = t
            .inner
            .kl_div_loss(&hl.inner, ht.as_dense())
            .map_err(map_compute_err)?;
        *out_ref = SynopTapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

/// Runs reverse-mode backpropagation from `root` with optional `grad_out` (NULL => ones).
#[no_mangle]
pub extern "C" fn synop_autograd_tape_backward(
    tape: *const SynopTapeHandle,
    root: *const SynopTrackedTensorHandle,
    grad_out: *const SynopTensorHandle,
    out_grads: *mut *mut SynopGradStoreHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null(tape, "tape")?;
        let hr = require_non_null(root, "root")?;
        let out_slot = require_non_null_mut(out_grads, "out_grads")?;
        let ctx = cpu_ctx()?;
        let dy = if grad_out.is_null() {
            let d = hr.inner.data();
            let shp: Vec<i64> = d.dims()[..d.rank()].iter().map(|&v| v as i64).collect();
            let ones = vec![1.0f32; d.numel()];
            DenseTensor::from_f32_slice(&ctx, &shp, &ones).map_err(map_compute_err)?
        } else {
            require_non_null(grad_out, "grad_out")?.as_dense().clone()
        };
        let store = t.inner.backward(&hr.inner, dy).map_err(map_compute_err)?;
        *out_slot = SynopGradStoreHandle::into_raw(store);
        Ok(())
    })
}

/// Runs reverse-mode backpropagation from a scalar loss `NodeId`.
#[no_mangle]
pub extern "C" fn synop_autograd_tape_backward_from_loss(
    tape: *const SynopTapeHandle,
    loss_id: u32,
    out_grads: *mut *mut SynopGradStoreHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null(tape, "tape")?;
        let out_slot = require_non_null_mut(out_grads, "out_grads")?;
        let store = t
            .inner
            .backward_from_loss(NodeId(loss_id as usize))
            .map_err(map_compute_err)?;
        *out_slot = SynopGradStoreHandle::into_raw(store);
        Ok(())
    })
}

