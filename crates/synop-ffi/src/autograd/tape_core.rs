use core::ptr::NonNull;
use synop_autograd::{NodeId, Tape};
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SynopStatus, ffi_guard, map_compute_err, require_non_null, require_non_null_mut,
    require_slice,
};

use super::types::{SynopGradStoreHandle, SynopTapeHandle, SynopTrackedTensorHandle};

// ============================================================================
// 1. Reverse-Mode Autograd Tape, TrackedTensor & GradStore
// ============================================================================

/// Frees a `SynopTrackedTensorHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_autograd_tracked_free(handle: *mut SynopTrackedTensorHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopTrackedTensorHandle::into_raw` and is freed at most once.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the tape `NodeId` of a tracked tensor.
#[no_mangle]
pub extern "C" fn synop_autograd_tracked_id(
    handle: *const SynopTrackedTensorHandle,
    out_id: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_id, "out_id")?;
        *out = h.inner.id().0 as u32;
        Ok(())
    })
}

/// Queries whether a tracked tensor requires gradients.
#[no_mangle]
pub extern "C" fn synop_autograd_tracked_requires_grad(
    handle: *const SynopTrackedTensorHandle,
    out_req: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_req, "out_req")?;
        *out = h.inner.requires_grad();
        Ok(())
    })
}

/// Clones the underlying `DenseTensor` of a tracked tensor into a new `SynopTensorHandle`.
#[no_mangle]
pub extern "C" fn synop_autograd_tracked_tensor(
    handle: *const SynopTrackedTensorHandle,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        *out_slot = SynopTensorHandle::into_raw(h.inner.data().clone());
        Ok(())
    })
}

/// Frees a `SynopGradStoreHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_autograd_grad_store_free(handle: *mut SynopGradStoreHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopGradStoreHandle::into_raw` and is freed at most once.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Looks up the gradient for `tracked`; sets `*out_found = true` and `*out_grad` if present.
#[no_mangle]
pub extern "C" fn synop_autograd_grad_store_get(
    store: *const SynopGradStoreHandle,
    tracked: *const SynopTrackedTensorHandle,
    out_grad: *mut *mut SynopTensorHandle,
    out_found: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let s = require_non_null(store, "store")?;
        let t = require_non_null(tracked, "tracked")?;
        let out_slot = require_non_null_mut(out_grad, "out_grad")?;
        let found_slot = require_non_null_mut(out_found, "out_found")?;
        match s.inner.get(&t.inner) {
            Some(g) => {
                *out_slot = SynopTensorHandle::into_raw(g.clone());
                *found_slot = true;
            }
            None => {
                *out_slot = core::ptr::null_mut();
                *found_slot = false;
            }
        }
        Ok(())
    })
}

/// Looks up the gradient by raw `NodeId`; sets `*out_found = true` and `*out_grad` if present.
#[no_mangle]
pub extern "C" fn synop_autograd_grad_store_get_by_id(
    store: *const SynopGradStoreHandle,
    node_id: u32,
    out_grad: *mut *mut SynopTensorHandle,
    out_found: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let s = require_non_null(store, "store")?;
        let out_slot = require_non_null_mut(out_grad, "out_grad")?;
        let found_slot = require_non_null_mut(out_found, "out_found")?;
        match s.inner.get_by_id(NodeId(node_id as usize)) {
            Some(g) => {
                *out_slot = SynopTensorHandle::into_raw(g.clone());
                *found_slot = true;
            }
            None => {
                *out_slot = core::ptr::null_mut();
                *found_slot = false;
            }
        }
        Ok(())
    })
}

/// Creates a new reverse-mode `Tape` bound to the shared CPU compute context.
#[no_mangle]
pub extern "C" fn synop_autograd_tape_new(out_handle: *mut *mut SynopTapeHandle) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        *out_slot = SynopTapeHandle::into_raw(Tape::new(ctx));
        Ok(())
    })
}

/// Frees a `SynopTapeHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_autograd_tape_free(handle: *mut SynopTapeHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopTapeHandle::into_raw` and is freed at most once.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Registers a leaf tensor on the tape.
#[no_mangle]
pub extern "C" fn synop_autograd_tape_leaf(
    tape: *mut SynopTapeHandle,
    tensor: *const SynopTensorHandle,
    requires_grad: bool,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let h = require_non_null(tensor, "tensor")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let tr = t.inner.leaf(h.as_dense().clone(), requires_grad);
        *out_slot = SynopTrackedTensorHandle::into_raw(tr);
        Ok(())
    })
}

macro_rules! tape_binary_op {
    ($fn_name:ident, $method:ident) => {
        #[no_mangle]
        pub extern "C" fn $fn_name(
            tape: *mut SynopTapeHandle,
            a: *const SynopTrackedTensorHandle,
            b: *const SynopTrackedTensorHandle,
            out_tracked: *mut *mut SynopTrackedTensorHandle,
        ) -> SynopStatus {
            ffi_guard(|| {
                let t = require_non_null_mut(tape, "tape")?;
                let ha = require_non_null(a, "a")?;
                let hb = require_non_null(b, "b")?;
                let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
                let res = t.inner.$method(&ha.inner, &hb.inner).map_err(map_compute_err)?;
                *out_slot = SynopTrackedTensorHandle::into_raw(res);
                Ok(())
            })
        }
    };
}

macro_rules! tape_unary_op {
    ($fn_name:ident, $method:ident) => {
        #[no_mangle]
        pub extern "C" fn $fn_name(
            tape: *mut SynopTapeHandle,
            x: *const SynopTrackedTensorHandle,
            out_tracked: *mut *mut SynopTrackedTensorHandle,
        ) -> SynopStatus {
            ffi_guard(|| {
                let t = require_non_null_mut(tape, "tape")?;
                let hx = require_non_null(x, "x")?;
                let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
                let res = t.inner.$method(&hx.inner).map_err(map_compute_err)?;
                *out_slot = SynopTrackedTensorHandle::into_raw(res);
                Ok(())
            })
        }
    };
}

tape_binary_op!(synop_autograd_tape_add, add);
tape_binary_op!(synop_autograd_tape_sub, sub);
tape_binary_op!(synop_autograd_tape_mul, mul);
tape_binary_op!(synop_autograd_tape_div, div);
tape_binary_op!(synop_autograd_tape_swiglu, swiglu);

tape_unary_op!(synop_autograd_tape_softmax, softmax);
tape_unary_op!(synop_autograd_tape_log_softmax, log_softmax);
tape_unary_op!(synop_autograd_tape_relu, relu);
tape_unary_op!(synop_autograd_tape_gelu, gelu);
tape_unary_op!(synop_autograd_tape_silu, silu);
tape_unary_op!(synop_autograd_tape_sigmoid, sigmoid);
tape_unary_op!(synop_autograd_tape_tanh, tanh);
tape_unary_op!(synop_autograd_tape_exp, exp);
tape_unary_op!(synop_autograd_tape_log, log);
tape_unary_op!(synop_autograd_tape_sqrt, sqrt);
tape_unary_op!(synop_autograd_tape_abs, abs);
tape_unary_op!(synop_autograd_tape_neg, neg);
tape_unary_op!(synop_autograd_tape_sin, sin);
tape_unary_op!(synop_autograd_tape_cos, cos);

#[no_mangle]
pub extern "C" fn synop_autograd_tape_scale(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    factor: f32,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t.inner.scale(&hx.inner, factor).map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_matmul(
    tape: *mut SynopTapeHandle,
    a: *const SynopTrackedTensorHandle,
    b: *const SynopTrackedTensorHandle,
    transpose_b: bool,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b, "b")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .matmul(&ha.inner, &hb.inner, transpose_b)
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_add_bias(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    bias: *const SynopTrackedTensorHandle,
    axis: usize,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let hb = require_non_null(bias, "bias")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .add_bias(&hx.inner, &hb.inner, axis)
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_reshape(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    dims: *const i64,
    rank: usize,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let dims_s = require_slice(dims, rank, "dims")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t.inner.reshape(&hx.inner, dims_s).map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_permute(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    perm: *const usize,
    rank: usize,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let perm_s = require_slice(perm, rank, "perm")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t.inner.permute(&hx.inner, perm_s).map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_cat(
    tape: *mut SynopTapeHandle,
    tensors: *const *const SynopTrackedTensorHandle,
    count: usize,
    dim: usize,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let ptrs = require_slice(tensors, count, "tensors")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let mut refs = Vec::with_capacity(count);
        for (i, &p) in ptrs.iter().enumerate() {
            let h = require_non_null(p, &format!("tensors[{i}]"))?;
            refs.push(&h.inner);
        }
        let res = t.inner.cat(&refs, dim).map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_stack(
    tape: *mut SynopTapeHandle,
    tensors: *const *const SynopTrackedTensorHandle,
    count: usize,
    dim: usize,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let ptrs = require_slice(tensors, count, "tensors")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let mut refs = Vec::with_capacity(count);
        for (i, &p) in ptrs.iter().enumerate() {
            let h = require_non_null(p, &format!("tensors[{i}]"))?;
            refs.push(&h.inner);
        }
        let res = t.inner.stack(&refs, dim).map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_sum_dim(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    dim: usize,
    keepdim: bool,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .sum_dim(&hx.inner, dim, keepdim)
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_mean_dim(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    dim: usize,
    keepdim: bool,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .mean_dim(&hx.inner, dim, keepdim)
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_rmsnorm(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    w: *const SynopTrackedTensorHandle,
    eps: f32,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let hw = require_non_null(w, "w")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .rmsnorm(&hx.inner, &hw.inner, eps)
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_layernorm(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    gamma: *const SynopTrackedTensorHandle,
    beta: *const SynopTrackedTensorHandle,
    eps: f32,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let hg = require_non_null(gamma, "gamma")?;
        let hb = require_non_null(beta, "beta")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .layernorm(&hx.inner, &hg.inner, &hb.inner, eps)
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_groupnorm(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    gamma: *const SynopTrackedTensorHandle,
    beta: *const SynopTrackedTensorHandle,
    num_groups: usize,
    eps: f32,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hx = require_non_null(x, "x")?;
        let hg = require_non_null(gamma, "gamma")?;
        let hb = require_non_null(beta, "beta")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .groupnorm(&hx.inner, &hg.inner, &hb.inner, num_groups, eps)
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_tape_sdpa(
    tape: *mut SynopTapeHandle,
    q: *const SynopTrackedTensorHandle,
    k: *const SynopTrackedTensorHandle,
    v: *const SynopTrackedTensorHandle,
    is_causal: bool,
    out_tracked: *mut *mut SynopTrackedTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let t = require_non_null_mut(tape, "tape")?;
        let hq = require_non_null(q, "q")?;
        let hk = require_non_null(k, "k")?;
        let hv = require_non_null(v, "v")?;
        let out_slot = require_non_null_mut(out_tracked, "out_tracked")?;
        let res = t
            .inner
            .sdpa(&hq.inner, &hk.inner, &hv.inner, is_causal)
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_autograd_tape_conv1d(
    tape: *mut SynopTapeHandle,
    x: *const SynopTrackedTensorHandle,
    w: *const SynopTrackedTensorHandle,
    bias: *const SynopTrackedTensorHandle,
    stride: usize,
    padding: usize,
    dilation: usize,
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
            .conv1d(&hx.inner, &hw.inner, bias_opt, stride, padding, dilation, groups)
            .map_err(map_compute_err)?;
        *out_slot = SynopTrackedTensorHandle::into_raw(res);
        Ok(())
    })
}

