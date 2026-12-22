use core::ffi::c_char;
use core::ptr::NonNull;
use synop_compute::DenseTensor;
use synop_nn::{Embedding, Linear, RmsNorm, SplitMix64};
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SynopStatus, ffi_guard, map_compute_err, require_non_null, require_non_null_mut,
    require_slice,
};
use crate::foundation::parse_quant_scheme;

use super::handles::{SynopNnEmbeddingHandle, SynopNnLinearHandle, SynopNnRmsNormHandle};
use super::types::{optional_tensor, require_cstr};

// ============================================================================
// 1. Core Layers: Linear, Embedding, RmsNorm, UnaryModule & Sequential
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_nn_linear_new(
    in_features: usize,
    out_features: usize,
    bias: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnLinearHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let lin = if bias {
            Linear::new_with_bias(&ctx, in_features, out_features, &mut rng)
        } else {
            Linear::new(&ctx, in_features, out_features, &mut rng)
        }
        .map_err(map_compute_err)?;
        *out_slot = SynopNnLinearHandle::into_raw(lin);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_linear_dims(
    handle: *const SynopNnLinearHandle,
    out_in_features: *mut usize,
    out_out_features: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        if let Some(oi) = NonNull::new(out_in_features) {
            // SAFETY: `oi` is non-null and writable.
            unsafe {
                *oi.as_ptr() = h.inner.in_features;
            }
        }
        if let Some(oo) = NonNull::new(out_out_features) {
            // SAFETY: `oo` is non-null and writable.
            unsafe {
                *oo.as_ptr() = h.inner.out_features;
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_linear_weight(
    handle: *const SynopNnLinearHandle,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        *out_slot = SynopTensorHandle::into_raw(h.inner.weight.clone());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_linear_bias(
    handle: *const SynopNnLinearHandle,
    out_tensor: *mut *mut SynopTensorHandle,
    out_has_bias: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let has = h.inner.bias.is_some();
        if let Some(hb) = NonNull::new(out_has_bias) {
            // SAFETY: `hb` is non-null and writable.
            unsafe {
                *hb.as_ptr() = has;
            }
        }
        if let Some(slot) = NonNull::new(out_tensor) {
            let ptr = match &h.inner.bias {
                Some(b) => SynopTensorHandle::into_raw(b.clone()),
                None => core::ptr::null_mut(),
            };
            // SAFETY: `slot` is non-null and writable.
            unsafe {
                *slot.as_ptr() = ptr;
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_linear_set_weight(
    handle: *mut SynopNnLinearHandle,
    weight: *const SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let w = require_non_null(weight, "weight")?;
        h.inner.weight = w.as_dense().clone();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_linear_set_bias(
    handle: *mut SynopNnLinearHandle,
    bias: *const SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner.bias = optional_tensor(bias).cloned();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_linear_forward(
    handle: *const SynopNnLinearHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_infer(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_linear_quantize_block(
    handle: *const SynopNnLinearHandle,
    scheme_cstr: *const c_char,
    out_handle: *mut *mut SynopNnLinearHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let scheme_str = require_cstr(scheme_cstr, "scheme_cstr")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let scheme = parse_quant_scheme(scheme_str)?;
        let ctx = cpu_ctx()?;
        let q = h
            .inner
            .quantize_block(&ctx, scheme)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnLinearHandle::into_raw(q);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_embedding_new(
    vocab_size: usize,
    d_model: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnEmbeddingHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let emb = Embedding::new(&ctx, vocab_size, d_model, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnEmbeddingHandle::into_raw(emb);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_embedding_weight(
    handle: *const SynopNnEmbeddingHandle,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        *out_slot = SynopTensorHandle::into_raw(h.inner.weight.clone());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_embedding_forward(
    handle: *const SynopNnEmbeddingHandle,
    token_ids: *const u32,
    len: usize,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ids = require_slice(token_ids, len, "token_ids")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let id_t = DenseTensor::from_slice::<u32>(&ctx, &[len as i64], ids)
            .map_err(map_compute_err)?;
        let y = h.inner.forward_infer(&ctx, &id_t).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_rmsnorm_new(
    d_model: usize,
    eps: f32,
    out_handle: *mut *mut SynopNnRmsNormHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let rn = RmsNorm::new(&ctx, d_model, eps).map_err(map_compute_err)?;
        *out_slot = SynopNnRmsNormHandle::into_raw(rn);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_rmsnorm_weight(
    handle: *const SynopNnRmsNormHandle,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        *out_slot = SynopTensorHandle::into_raw(h.inner.weight.clone());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_rmsnorm_eps(
    handle: *const SynopNnRmsNormHandle,
    out_eps: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_eps, "out_eps")?;
        *out = h.inner.eps;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_rmsnorm_forward(
    handle: *const SynopNnRmsNormHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_infer(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

