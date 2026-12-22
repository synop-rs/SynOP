use core::ffi::c_char;
use core::ptr::NonNull;
use synop_compute::{
    DenseTensor, FlashAttnCallDesc, Generator, GeneratorArg,
    bernoulli_tensor as rust_bernoulli_tensor, flash_attn_dispatch as rust_flash_attn_dispatch,
    i32_tensor_from_slice, multinomial_rows as rust_multinomial_rows,
    promote_dtypes as rust_promote_dtypes, rand_tensor as rust_rand_tensor,
    randn_tensor as rust_randn_tensor,
    resolve_flash_attention_version as rust_resolve_flash_attention_version,
};
use synop_dtype::ScalarDType;
use synop_hal::GpuArchProfile;
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SynopStatus, ffi_guard, map_compute_err,
    require_non_null, require_non_null_mut, require_slice, require_slice_mut,
};
use crate::foundation::parse_dtype;

use super::types::{
    SynopFlashAttnReceipt, SynopGeneratorHandle, copy_str_buf, optional_cstr, parse_fa_version,
    require_cstr, write_cstr_buf, write_optional_tensor,
};

// ============================================================================
// 1. Integer Tensor Ingress / Readback Helpers (`U32` & `I32`)
// ============================================================================

/// Creates a `U32` `SynopTensorHandle` (for embeddings, targets, `index_select`, etc.).
#[no_mangle]
pub extern "C" fn synop_compute_tensor_from_u32(
    data: *const u32,
    data_len: usize,
    dims: *const i64,
    rank: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let data_s = require_slice(data, data_len, "data")?;
        let dims_s = require_slice(dims, rank, "dims")?;
        let ctx = cpu_ctx()?;
        let t = DenseTensor::from_u32_slice(&ctx, dims_s, data_s).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(t);
        Ok(())
    })
}

/// Creates an `I32` `SynopTensorHandle` (for MoE `src_tokens`, slot mappings, etc.).
#[no_mangle]
pub extern "C" fn synop_compute_tensor_from_i32(
    data: *const i32,
    data_len: usize,
    dims: *const i64,
    rank: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let data_s = require_slice(data, data_len, "data")?;
        let dims_s = require_slice(dims, rank, "dims")?;
        let ctx = cpu_ctx()?;
        let t = i32_tensor_from_slice(&ctx, dims_s, data_s).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(t);
        Ok(())
    })
}

/// Copies `U32` tensor contents (e.g. `argmax_dim`, `topk_dim`, `max_pool2d` indices) into `out_data[0..cap]`.
#[no_mangle]
pub extern "C" fn synop_compute_tensor_copy_u32(
    handle: *const SynopTensorHandle,
    out_data: *mut u32,
    cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ctx = cpu_ctx()?;
        let vec = h.as_dense().to_u32_vec(&ctx).map_err(map_compute_err)?;
        let dst = require_slice_mut(out_data, cap, "out_data")?;
        if cap < vec.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_data capacity {cap} < numel {}", vec.len()),
            ));
        }
        dst[..vec.len()].copy_from_slice(&vec);
        Ok(())
    })
}

/// Copies `I32` tensor contents into `out_data[0..cap]`.
#[no_mangle]
pub extern "C" fn synop_compute_tensor_copy_i32(
    handle: *const SynopTensorHandle,
    out_data: *mut i32,
    cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        if h.as_dense().dtype() != ScalarDType::I32 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "tensor is not ScalarDType::I32".to_string(),
            ));
        }
        let ctx = cpu_ctx()?;
        let raw = h.as_dense().to_raw_bytes(&ctx).map_err(map_compute_err)?;
        let n = h.as_dense().numel();
        let dst = require_slice_mut(out_data, cap, "out_data")?;
        if cap < n || raw.len() != n * 4 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_data capacity {cap} < numel {n}"),
            ));
        }
        for (slot, chunk) in dst[..n].iter_mut().zip(raw.chunks_exact(4)) {
            *slot = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        Ok(())
    })
}

// ============================================================================
// 2. Philox `SynopGeneratorHandle`
// ============================================================================

/// Creates a deterministic Philox `SynopGeneratorHandle` seeded with `seed`.
#[no_mangle]
pub extern "C" fn synop_generator_new(
    seed: u64,
    out_handle: *mut *mut SynopGeneratorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopGeneratorHandle::into_raw(Generator::manual_seed(seed));
        Ok(())
    })
}

/// Frees a `SynopGeneratorHandle` (NULL-safe no-op, like C `free`).
#[no_mangle]
pub extern "C" fn synop_generator_free(handle: *mut SynopGeneratorHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopGeneratorHandle::into_raw`
        // and is freed at most once.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the generator's initial seed (`Generator::initial_seed()`).
#[no_mangle]
pub extern "C" fn synop_generator_seed(
    handle: *const SynopGeneratorHandle,
    out_seed: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_ref = require_non_null_mut(out_seed, "out_seed")?;
        *out_ref = h.inner.initial_seed();
        Ok(())
    })
}

/// Reseeds the generator in-place and resets its draw counter (`Generator::reseed(seed)`).
#[no_mangle]
pub extern "C" fn synop_generator_reseed(
    handle: *mut SynopGeneratorHandle,
    seed: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner.reseed(seed);
        Ok(())
    })
}

/// Forks an independent child `SynopGeneratorHandle` via cryptographic `fold_in(tag)`.
#[no_mangle]
pub extern "C" fn synop_generator_fork(
    handle: *const SynopGeneratorHandle,
    tag: u64,
    out_handle: *mut *mut SynopGeneratorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopGeneratorHandle::into_raw(h.inner.fork(tag));
        Ok(())
    })
}

/// Draws a uniform `[0, 1)` F32 tensor of shape `dims[0..rank]` from `handle`.
#[no_mangle]
pub extern "C" fn synop_generator_uniform_f32(
    handle: *mut SynopGeneratorHandle,
    dims: *const i64,
    rank: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let dims_s = require_slice(dims, rank, "dims")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let t = rust_rand_tensor(&ctx, dims_s, GeneratorArg::Single(&mut h.inner))
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(t);
        Ok(())
    })
}

/// Draws a standard normal `N(0, 1)` F32 tensor of shape `dims[0..rank]` from `handle`.
#[no_mangle]
pub extern "C" fn synop_generator_randn_f32(
    handle: *mut SynopGeneratorHandle,
    dims: *const i64,
    rank: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let dims_s = require_slice(dims, rank, "dims")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let t = rust_randn_tensor(&ctx, dims_s, GeneratorArg::Single(&mut h.inner))
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(t);
        Ok(())
    })
}

/// Draws a Bernoulli `{0.0, 1.0}` F32 tensor from elementwise probabilities `probs`.
#[no_mangle]
pub extern "C" fn synop_generator_bernoulli_f32(
    handle: *mut SynopGeneratorHandle,
    probs: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let hp = require_non_null(probs, "probs")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let t = rust_bernoulli_tensor(&ctx, hp.as_dense(), &mut h.inner)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(t);
        Ok(())
    })
}

/// Draws `num_samples` categorical indices per row from row-major `probs_2d[rows, cols]`
/// into row-major `out_indices[0..rows * num_samples]`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_generator_multinomial_rows(
    handle: *mut SynopGeneratorHandle,
    probs_2d: *const f32,
    probs_len: usize,
    rows: usize,
    cols: usize,
    num_samples: usize,
    replacement: bool,
    out_indices: *mut u32,
    out_cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let req_probs = rows
            .checked_mul(cols)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "rows * cols overflow".to_string()))?;
        let req_out = rows
            .checked_mul(num_samples)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "rows * num_samples overflow".to_string()))?;
        let probs_s = require_slice(probs_2d, probs_len, "probs_2d")?;
        if probs_s.len() != req_probs {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("probs_len {} != rows * cols ({req_probs})", probs_s.len()),
            ));
        }
        let dst = require_slice_mut(out_indices, out_cap, "out_indices")?;
        if out_cap < req_out {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_indices capacity {out_cap} < required {req_out}"),
            ));
        }
        let sampled = rust_multinomial_rows(
            probs_s,
            rows,
            cols,
            num_samples,
            replacement,
            &mut h.inner,
        )
        .map_err(map_compute_err)?;
        for (r, row_vals) in sampled.iter().enumerate() {
            let base = r * num_samples;
            dst[base..base + row_vals.len()].copy_from_slice(row_vals);
        }
        Ok(())
    })
}

// ============================================================================
// 3. Dtype Promotion & FlashAttention Dispatch
// ============================================================================

/// Promotes two `ScalarDType` names via `synop_compute::promote_dtypes` into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_compute_promote_dtypes(
    dtype_a: *const c_char,
    dtype_b: *const c_char,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let a = parse_dtype(require_cstr(dtype_a, "dtype_a")?)?;
        let b = parse_dtype(require_cstr(dtype_b, "dtype_b")?)?;
        let promoted = rust_promote_dtypes(a, b).map_err(map_compute_err)?;
        write_cstr_buf(promoted.canonical_name(), out_buf, buf_cap, out_len)
    })
}

/// Resolves the active `FlashAttentionVersion` for CUDA SM `(sm_major, sm_minor)` with optional
/// override `requested_cstr` (`NULL` auto-selects from `GpuArchProfile`).
#[no_mangle]
pub extern "C" fn synop_compute_resolve_flash_attn_version(
    sm_major: u32,
    sm_minor: u32,
    requested_cstr: *const c_char,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let maj = u16::try_from(sm_major).map_err(|_| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("sm_major out of u16 range: {sm_major}"),
            )
        })?;
        let min = u16::try_from(sm_minor).map_err(|_| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("sm_minor out of u16 range: {sm_minor}"),
            )
        })?;
        let profile = GpuArchProfile::from_cuda_sm(maj, min);
        let req = match optional_cstr(requested_cstr, "requested_cstr")? {
            Some(name) if !name.is_empty() => Some(parse_fa_version(name)?),
            _ => None,
        };
        let resolved =
            rust_resolve_flash_attention_version(&profile, req).map_err(map_compute_err)?;
        write_cstr_buf(resolved.as_str(), out_buf, buf_cap, out_len)
    })
}

/// Dispatches unified FlashAttention (`flash_attn_dispatch`) across CPU/GPU backends.
/// `sliding_window == 0` disables sliding window; `has_softcap == false` disables logit softcap;
/// `requested_ver_cstr`, `out_lse`, and `out_receipt` are optional (may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_dispatch_flash_attn(
    q: *const SynopTensorHandle,
    k: *const SynopTensorHandle,
    v: *const SynopTensorHandle,
    is_causal: bool,
    scale: f32,
    sliding_window: usize,
    logit_softcap: f32,
    has_softcap: bool,
    requested_ver_cstr: *const c_char,
    out_o: *mut *mut SynopTensorHandle,
    out_lse: *mut *mut SynopTensorHandle,
    out_receipt: *mut SynopFlashAttnReceipt,
) -> SynopStatus {
    ffi_guard(|| {
        let hq = require_non_null(q, "q")?;
        let hk = require_non_null(k, "k")?;
        let hv = require_non_null(v, "v")?;
        let out_o_slot = require_non_null_mut(out_o, "out_o")?;
        let req_ver = match optional_cstr(requested_ver_cstr, "requested_ver_cstr")? {
            Some(name) if !name.is_empty() => Some(parse_fa_version(name)?),
            _ => None,
        };
        if !scale.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                "dispatch_flash_attn scale must be finite".to_string(),
            ));
        }
        let eff_scale = if scale <= 0.0 && hq.as_dense().rank() == 4 && hq.as_dense().dims()[3] > 0
        {
            1.0f32 / (hq.as_dense().dims()[3] as f32).sqrt()
        } else {
            scale
        };
        let desc = FlashAttnCallDesc {
            q: hq.as_dense(),
            k: hk.as_dense(),
            v: hv.as_dense(),
            is_causal,
            scale: eff_scale,
            sliding_window: if sliding_window == 0 {
                None
            } else {
                Some(sliding_window)
            },
            logit_softcap: if has_softcap {
                Some(logit_softcap)
            } else {
                None
            },
            requested_version: req_ver,
        };
        let ctx = cpu_ctx()?;
        let (o, lse, receipt) = rust_flash_attn_dispatch(&ctx, &desc).map_err(map_compute_err)?;
        *out_o_slot = SynopTensorHandle::into_raw(o);
        write_optional_tensor(out_lse, lse);
        if let Some(rcpt_nn) = NonNull::new(out_receipt) {
            let fam = format!("{:?}", receipt.arch_family);
            // SAFETY: `rcpt_nn` is non-null and writable per C API contract.
            unsafe {
                *rcpt_nn.as_ptr() = SynopFlashAttnReceipt {
                    sm_arch: receipt.sm_arch,
                    used_external_port: u8::from(receipt.used_external_port),
                    _pad0: [0; 3],
                    backend_name: copy_str_buf(receipt.backend_name),
                    version: copy_str_buf(receipt.version.as_str()),
                    arch_family: copy_str_buf(&fam),
                };
            }
        }
        Ok(())
    })
}

