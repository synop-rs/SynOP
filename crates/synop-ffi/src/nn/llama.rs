use core::ffi::c_char;
use core::ptr::NonNull;
use synop_compute::{DenseTensor, QuantizedTensorQ4_0};
use synop_nn::{
    KvCache, LlamaBlock, LlamaForCausalLM, QuantizedLinearQ4_0, QuantizedLlamaForCausalLM,
    SplitMix64,
};
use synop_opschema::PrecisionPolicy;
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, map_compute_err,
    require_non_null, require_non_null_mut, require_slice,
};

use super::handles::{
    SynopNnKvCacheHandle, SynopNnLlamaBlockHandle, SynopNnLlamaHandle,
    SynopNnQuantizedLinearQ40Handle, SynopNnQuantizedLlamaHandle,
};
use super::types::{SynopNnLlamaConfig, require_cstr};

// ============================================================================
// 5. LlamaForCausalLM, LlamaBlock, KvCache & Q4_0 Quantized Llama
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_nn_kv_cache_new(
    n_layers: usize,
    batch_size: usize,
    n_kv_heads: usize,
    max_seq_len: usize,
    head_dim: usize,
    out_handle: *mut *mut SynopNnKvCacheHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let cache = KvCache::new(&ctx, n_layers, batch_size, n_kv_heads, max_seq_len, head_dim)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnKvCacheHandle::into_raw(cache);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_kv_cache_info(
    handle: *const SynopNnKvCacheHandle,
    out_seq_len: *mut usize,
    out_max_seq_len: *mut usize,
    out_num_layers: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        if let Some(os) = NonNull::new(out_seq_len) {
            // SAFETY: `os` is non-null and writable.
            unsafe {
                *os.as_ptr() = h.inner.seq_len();
            }
        }
        if let Some(om) = NonNull::new(out_max_seq_len) {
            // SAFETY: `om` is non-null and writable.
            unsafe {
                *om.as_ptr() = h.inner.max_seq_len();
            }
        }
        if let Some(on) = NonNull::new(out_num_layers) {
            // SAFETY: `on` is non-null and writable.
            unsafe {
                *on.as_ptr() = h.inner.num_layers();
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_kv_cache_reset(handle: *mut SynopNnKvCacheHandle) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner.reset();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_llama_block_new(
    cfg: *const SynopNnLlamaConfig,
    seed: u64,
    out_handle: *mut *mut SynopNnLlamaBlockHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let c = require_non_null(cfg, "cfg")?.to_rust()?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let blk = LlamaBlock::new(&ctx, &c, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnLlamaBlockHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_llama_block_forward(
    handle: *const SynopNnLlamaBlockHandle,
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
            .forward_infer(&ctx, hx.as_dense(), 0, None)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_llama_block_num_params(
    handle: *const SynopNnLlamaBlockHandle,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        let mut named = Vec::new();
        h.inner.append_named_params(0, &mut named);
        *out = named.len();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_llama_new(
    cfg: *const SynopNnLlamaConfig,
    seed: u64,
    out_handle: *mut *mut SynopNnLlamaHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let c = require_non_null(cfg, "cfg")?.to_rust()?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let model = LlamaForCausalLM::init_deterministic(&ctx, c, seed).map_err(map_compute_err)?;
        *out_slot = SynopNnLlamaHandle::into_raw(model);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_llama_forward(
    handle: *const SynopNnLlamaHandle,
    token_ids: *const u32,
    batch: usize,
    seq_len: usize,
    out_logits: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let total = batch.checked_mul(seq_len).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "batch * seq_len overflow".to_string(),
            )
        })?;
        let ids = require_slice(token_ids, total, "token_ids")?;
        let out_slot = require_non_null_mut(out_logits, "out_logits")?;
        let ctx = cpu_ctx()?;
        let id_t = DenseTensor::from_slice::<u32>(&ctx, &[batch as i64, seq_len as i64], ids)
            .map_err(map_compute_err)?;
        let logits = h.inner.forward_infer(&ctx, &id_t).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(logits);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_llama_prefill(
    handle: *const SynopNnLlamaHandle,
    token_ids: *const u32,
    batch: usize,
    seq_len: usize,
    cache: *mut SynopNnKvCacheHandle,
    out_logits: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hc = require_non_null_mut(cache, "cache")?;
        let total = batch.checked_mul(seq_len).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "batch * seq_len overflow".to_string(),
            )
        })?;
        let ids = require_slice(token_ids, total, "token_ids")?;
        let out_slot = require_non_null_mut(out_logits, "out_logits")?;
        let ctx = cpu_ctx()?;
        let id_t = DenseTensor::from_slice::<u32>(&ctx, &[batch as i64, seq_len as i64], ids)
            .map_err(map_compute_err)?;
        let logits = h
            .inner
            .prefill(&ctx, &id_t, &mut hc.inner)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(logits);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_llama_decode_step(
    handle: *const SynopNnLlamaHandle,
    next_token_ids: *const u32,
    batch: usize,
    cache: *mut SynopNnKvCacheHandle,
    out_logits: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hc = require_non_null_mut(cache, "cache")?;
        let ids = require_slice(next_token_ids, batch, "next_token_ids")?;
        let out_slot = require_non_null_mut(out_logits, "out_logits")?;
        let ctx = cpu_ctx()?;
        let id_t = DenseTensor::from_slice::<u32>(&ctx, &[batch as i64, 1], ids)
            .map_err(map_compute_err)?;
        let logits = h
            .inner
            .decode_step(&ctx, &id_t, &mut hc.inner)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(logits);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_llama_forward_backward_loss(
    handle: *const SynopNnLlamaHandle,
    token_ids: *const u32,
    targets: *const u32,
    batch: usize,
    seq_len: usize,
    out_loss: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_loss, "out_loss")?;
        let total = batch.checked_mul(seq_len).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "batch * seq_len overflow".to_string(),
            )
        })?;
        let ids = require_slice(token_ids, total, "token_ids")?;
        let tgts = require_slice(targets, total, "targets")?;
        let ctx = cpu_ctx()?;
        let id_t = DenseTensor::from_slice::<u32>(&ctx, &[batch as i64, seq_len as i64], ids)
            .map_err(map_compute_err)?;
        // `LlamaModel::forward_backward` reshapes logits to 2D `[batch * seq_len, vocab]`
        // before calling `tape.cross_entropy_loss(&logits2d, targets)`, which expects 1D `[N]`.
        let tgt_t = DenseTensor::from_slice::<u32>(&ctx, &[total as i64], tgts)
            .map_err(map_compute_err)?;
        let (loss, _grads) = h
            .inner
            .forward_backward(ctx, PrecisionPolicy::Fp32Strict, &id_t, &tgt_t)
            .map_err(map_compute_err)?;
        *out = loss as f64;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_llama_save_safetensors(
    handle: *const SynopNnLlamaHandle,
    path_cstr: *const c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let path = require_cstr(path_cstr, "path_cstr")?;
        let ctx = cpu_ctx()?;
        h.inner
            .save_safetensors(path, &ctx)
            .map_err(|e| (SYNOP_ERR_COMPUTE, format!("save_safetensors error: {e}")))
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_llama_load_safetensors(
    handle: *mut SynopNnLlamaHandle,
    path_cstr: *const c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let path = require_cstr(path_cstr, "path_cstr")?;
        let ctx = cpu_ctx()?;
        h.inner
            .load_safetensors(path, &ctx)
            .map_err(|e| (SYNOP_ERR_COMPUTE, format!("load_safetensors error: {e}")))
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_llama_export_gguf_q4_0(
    handle: *const SynopNnLlamaHandle,
    path_cstr: *const c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let path = require_cstr(path_cstr, "path_cstr")?;
        let ctx = cpu_ctx()?;
        h.inner
            .export_gguf_q4_0(path, &ctx)
            .map_err(|e| (SYNOP_ERR_COMPUTE, format!("export_gguf_q4_0 error: {e}")))
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_quantized_linear_q4_0_from_f32(
    weights: *const f32,
    len: usize,
    out_features: usize,
    in_features: usize,
    out_handle: *mut *mut SynopNnQuantizedLinearQ40Handle,
) -> SynopStatus {
    ffi_guard(|| {
        let w = require_slice(weights, len, "weights")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let qt = QuantizedTensorQ4_0::quantize_from_f32(&ctx, out_features, in_features, w)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnQuantizedLinearQ40Handle::into_raw(QuantizedLinearQ4_0 { weight: qt });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_quantized_linear_q4_0_forward(
    handle: *const SynopNnQuantizedLinearQ40Handle,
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
pub extern "C" fn synop_nn_quantized_llama_load_gguf_mmap(
    path_cstr: *const c_char,
    out_handle: *mut *mut SynopNnQuantizedLlamaHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let path = require_cstr(path_cstr, "path_cstr")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let model = QuantizedLlamaForCausalLM::load_gguf_mmap(path, &ctx)
            .map_err(|e| (SYNOP_ERR_COMPUTE, format!("quantized llama gguf error: {e:?}")))?;
        *out_slot = SynopNnQuantizedLlamaHandle::into_raw(model);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_quantized_llama_forward(
    handle: *const SynopNnQuantizedLlamaHandle,
    tokens: *const SynopTensorHandle,
    out_logits: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ht = require_non_null(tokens, "tokens")?;
        let out_slot = require_non_null_mut(out_logits, "out_logits")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_infer(&ctx, ht.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_quantized_llama_prefill(
    handle: *const SynopNnQuantizedLlamaHandle,
    prompt: *const SynopTensorHandle,
    cache: *mut SynopNnKvCacheHandle,
    out_logits: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hp = require_non_null(prompt, "prompt")?;
        let hc = require_non_null_mut(cache, "cache")?;
        let out_slot = require_non_null_mut(out_logits, "out_logits")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .prefill(&ctx, hp.as_dense(), &mut hc.inner)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_quantized_llama_decode_step(
    handle: *const SynopNnQuantizedLlamaHandle,
    next_tokens: *const SynopTensorHandle,
    cache: *mut SynopNnKvCacheHandle,
    out_logits: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ht = require_non_null(next_tokens, "next_tokens")?;
        let hc = require_non_null_mut(cache, "cache")?;
        let out_slot = require_non_null_mut(out_logits, "out_logits")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .decode_step(&ctx, ht.as_dense(), &mut hc.inner)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

