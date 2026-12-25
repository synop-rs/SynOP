use core::ptr::NonNull;
use synop_compute::{
    Generator, GeneratorArg, PagedAttentionParams, VarlenFlashAttnParams,
    bernoulli_tensor as rust_bernoulli_tensor, flash_attn_varlen as rust_flash_attn_varlen,
    linear_attention_recurrence as rust_linear_attention_recurrence,
    multinomial_rows as rust_multinomial_rows,
    paged_attention_splitk as rust_paged_attention_splitk,
    parallel_associative_scan as rust_parallel_associative_scan,
    rand_tensor as rust_rand_tensor, randn_tensor as rust_randn_tensor,
    sample_gumbel_max_logits as rust_sample_gumbel_max_logits,
};
use synop_dtype::{PhiloxKey, RngDomain};
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SynopStatus, ffi_guard, map_compute_err,
    require_non_null, require_non_null_mut, require_slice, require_slice_mut,
};

use super::types::{
    SynopGeneratorHandle, decode_kv_cache_mode, decode_linear_attn_mode, optional_tensor,
    write_optional_tensor,
};

// ============================================================================
// 10d. Additional Attention / Sequence / RNG Kernels
// ============================================================================

/// Linear Attention / GLA / Mamba-2 SSD / Gated DeltaNet recurrence
/// (`mode: 0=Additive, 1=GatedDelta`; `k_erase`, `init_state`, `out_final_state` optional).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_linear_attention_recurrence(
    q: *const SynopTensorHandle,
    k: *const SynopTensorHandle,
    k_erase: *const SynopTensorHandle,
    v: *const SynopTensorHandle,
    alpha: *const SynopTensorHandle,
    beta: *const SynopTensorHandle,
    init_state: *const SynopTensorHandle,
    mode: u32,
    out_y: *mut *mut SynopTensorHandle,
    out_final_state: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hq = require_non_null(q, "q")?;
        let hk = require_non_null(k, "k")?;
        let hv = require_non_null(v, "v")?;
        let halpha = require_non_null(alpha, "alpha")?;
        let hbeta = require_non_null(beta, "beta")?;
        let out_y_slot = require_non_null_mut(out_y, "out_y")?;
        let rmode = decode_linear_attn_mode(mode)?;
        let ctx = cpu_ctx()?;
        let (y, final_state) = rust_linear_attention_recurrence(
            &ctx,
            hq.as_dense(),
            hk.as_dense(),
            optional_tensor(k_erase),
            hv.as_dense(),
            halpha.as_dense(),
            hbeta.as_dense(),
            optional_tensor(init_state),
            rmode,
        )
        .map_err(map_compute_err)?;
        *out_y_slot = SynopTensorHandle::into_raw(y);
        write_optional_tensor(out_final_state, final_state);
        Ok(())
    })
}

/// Zero-padding ragged / variable-length FlashAttention (`q[total_q, H_q, D]`, `k/v[total_k, H_kv, D]`,
/// `cu_seqlens_q[B+1]`, `cu_seqlens_k[B+1]` of dtype `I32`).
/// `scale <= 0.0` defaults to `1/sqrt(D)`; `sliding_window == 0` disables sliding window; `out_lse` optional.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_flash_attn_varlen(
    q: *const SynopTensorHandle,
    k: *const SynopTensorHandle,
    v: *const SynopTensorHandle,
    cu_seqlens_q: *const SynopTensorHandle,
    cu_seqlens_k: *const SynopTensorHandle,
    scale: f32,
    is_causal: bool,
    sliding_window: usize,
    logit_softcap: f32,
    has_softcap: bool,
    out_o: *mut *mut SynopTensorHandle,
    out_lse: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hq = require_non_null(q, "q")?;
        let hk = require_non_null(k, "k")?;
        let hv = require_non_null(v, "v")?;
        let hcq = require_non_null(cu_seqlens_q, "cu_seqlens_q")?;
        let hck = require_non_null(cu_seqlens_k, "cu_seqlens_k")?;
        let out_o_slot = require_non_null_mut(out_o, "out_o")?;
        if !scale.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                "flash_attn_varlen scale must be finite".to_string(),
            ));
        }
        if has_softcap && !logit_softcap.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                "flash_attn_varlen logit_softcap must be finite".to_string(),
            ));
        }
        let eff_scale = if scale <= 0.0 && hq.as_dense().rank() == 3 && hq.as_dense().dims()[2] > 0
        {
            1.0f32 / (hq.as_dense().dims()[2] as f32).sqrt()
        } else {
            scale
        };
        let params = VarlenFlashAttnParams {
            scale: eff_scale,
            is_causal,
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
        };
        let ctx = cpu_ctx()?;
        let (o, lse) = rust_flash_attn_varlen(
            &ctx,
            hq.as_dense(),
            hk.as_dense(),
            hv.as_dense(),
            hcq.as_dense(),
            hck.as_dense(),
            &params,
        )
        .map_err(map_compute_err)?;
        *out_o_slot = SynopTensorHandle::into_raw(o);
        write_optional_tensor(out_lse, lse);
        Ok(())
    })
}

/// Non-contiguous PagedAttention + FlashDecoding Split-K (`kv_mode: 0=F32, 1=Int8PerToken, 2=Fp8E4M3PerToken`).
/// `k_scales`, `v_scales`, and `out_lse` are optional and may be `NULL`.
/// `scale <= 0.0` defaults to `1/sqrt(D)`; `num_splits == 0` defaults to `1`; `sliding_window == 0` disables window.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_paged_attention_splitk(
    q: *const SynopTensorHandle,
    k_cache: *const SynopTensorHandle,
    v_cache: *const SynopTensorHandle,
    k_scales: *const SynopTensorHandle,
    v_scales: *const SynopTensorHandle,
    block_tables: *const SynopTensorHandle,
    context_lens: *const SynopTensorHandle,
    scale: f32,
    num_splits: usize,
    kv_mode: u32,
    sliding_window: usize,
    logit_softcap: f32,
    has_softcap: bool,
    out_o: *mut *mut SynopTensorHandle,
    out_lse: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hq = require_non_null(q, "q")?;
        let hkc = require_non_null(k_cache, "k_cache")?;
        let hvc = require_non_null(v_cache, "v_cache")?;
        let hbt = require_non_null(block_tables, "block_tables")?;
        let hcl = require_non_null(context_lens, "context_lens")?;
        let out_o_slot = require_non_null_mut(out_o, "out_o")?;
        let mode = decode_kv_cache_mode(kv_mode)?;
        if !scale.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                "paged_attention_splitk scale must be finite".to_string(),
            ));
        }
        if has_softcap && !logit_softcap.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                "paged_attention_splitk logit_softcap must be finite".to_string(),
            ));
        }
        let eff_scale = if scale <= 0.0 && hq.as_dense().rank() == 3 && hq.as_dense().dims()[2] > 0
        {
            1.0f32 / (hq.as_dense().dims()[2] as f32).sqrt()
        } else {
            scale
        };
        let params = PagedAttentionParams {
            scale: eff_scale,
            num_splits: num_splits.max(1),
            kv_mode: mode,
            sliding_window: if sliding_window == 0 {
                None
            } else {
                Some(sliding_window)
            },
            num_sink_tokens: 0,
            logit_softcap: if has_softcap {
                Some(logit_softcap)
            } else {
                None
            },
        };
        let ctx = cpu_ctx()?;
        let (o, lse) = rust_paged_attention_splitk(
            &ctx,
            hq.as_dense(),
            hkc.as_dense(),
            hvc.as_dense(),
            optional_tensor(k_scales),
            optional_tensor(v_scales),
            hbt.as_dense(),
            hcl.as_dense(),
            &params,
        )
        .map_err(map_compute_err)?;
        *out_o_slot = SynopTensorHandle::into_raw(o);
        write_optional_tensor(out_lse, lse);
        Ok(())
    })
}

/// Blelloch tree-parallel associative scan (`h[t] = a[t] * h[t-1] + b[t]`) over 3-D `[B, T, D]` tensors.
#[no_mangle]
pub extern "C" fn synop_compute_parallel_associative_scan(
    a: *const SynopTensorHandle,
    b: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b, "b")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_parallel_associative_scan(&ctx, ha.as_dense(), hb.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Draws a uniform `[0, 1)` F32 tensor of shape `dims[0..rank]`.
/// Uses `gen` when non-null, otherwise stateless `GeneratorArg::DefaultSeed(default_seed)`.
#[no_mangle]
pub extern "C" fn synop_compute_rand_tensor(
    gen: *mut SynopGeneratorHandle,
    default_seed: u64,
    dims: *const i64,
    rank: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let dims_s = require_slice(dims, rank, "dims")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let t = if gen.is_null() {
            rust_rand_tensor(&ctx, dims_s, GeneratorArg::DefaultSeed(default_seed))
        } else {
            let h = require_non_null_mut(gen, "gen")?;
            rust_rand_tensor(&ctx, dims_s, GeneratorArg::Single(&mut h.inner))
        }
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(t);
        Ok(())
    })
}

/// Draws a standard normal `N(0, 1)` F32 tensor of shape `dims[0..rank]`.
/// Uses `gen` when non-null, otherwise stateless `GeneratorArg::DefaultSeed(default_seed)`.
#[no_mangle]
pub extern "C" fn synop_compute_randn_tensor(
    gen: *mut SynopGeneratorHandle,
    default_seed: u64,
    dims: *const i64,
    rank: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let dims_s = require_slice(dims, rank, "dims")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let t = if gen.is_null() {
            rust_randn_tensor(&ctx, dims_s, GeneratorArg::DefaultSeed(default_seed))
        } else {
            let h = require_non_null_mut(gen, "gen")?;
            rust_randn_tensor(&ctx, dims_s, GeneratorArg::Single(&mut h.inner))
        }
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(t);
        Ok(())
    })
}

/// Draws a Bernoulli `{0.0, 1.0}` F32 tensor from `probs`.
/// Uses `gen` when non-null, otherwise a deterministic `Generator::manual_seed(default_seed)`.
#[no_mangle]
pub extern "C" fn synop_compute_bernoulli_tensor(
    gen: *mut SynopGeneratorHandle,
    default_seed: u64,
    probs: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(probs, "probs")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let t = if gen.is_null() {
            let mut local_gen = Generator::manual_seed(default_seed);
            rust_bernoulli_tensor(&ctx, hp.as_dense(), &mut local_gen)
        } else {
            let h = require_non_null_mut(gen, "gen")?;
            rust_bernoulli_tensor(&ctx, hp.as_dense(), &mut h.inner)
        }
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(t);
        Ok(())
    })
}

/// Draws `num_samples` categorical indices per row from row-major `probs_2d[rows, cols]`
/// into row-major `out_indices[0..rows * num_samples]`.
/// Uses `gen` when non-null, otherwise a deterministic `Generator::manual_seed(default_seed)`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_multinomial_rows(
    gen: *mut SynopGeneratorHandle,
    default_seed: u64,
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
        let sampled = if gen.is_null() {
            let mut local_gen = Generator::manual_seed(default_seed);
            rust_multinomial_rows(probs_s, rows, cols, num_samples, replacement, &mut local_gen)
        } else {
            let h = require_non_null_mut(gen, "gen")?;
            rust_multinomial_rows(probs_s, rows, cols, num_samples, replacement, &mut h.inner)
        }
        .map_err(map_compute_err)?;
        for (r, row_vals) in sampled.iter().enumerate() {
            let base = r * num_samples;
            dst[base..base + row_vals.len()].copy_from_slice(row_vals);
        }
        Ok(())
    })
}

/// Stateless exact Gumbel-Max / greedy logit sampler (`out_prob` is optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_sample_gumbel_max_logits(
    logits: *const f32,
    logits_len: usize,
    temperature: f32,
    has_forbidden: bool,
    forbidden_token: u32,
    seed: u64,
    out_token: *mut u32,
    out_prob: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let logits_s = require_slice(logits, logits_len, "logits")?;
        let tok_ref = require_non_null_mut(out_token, "out_token")?;
        if !temperature.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                "sample_gumbel_max_logits temperature must be finite".to_string(),
            ));
        }
        let key = PhiloxKey::from_seed_domain(seed, RngDomain::TOKEN_SAMPLE);
        let forbid = if has_forbidden {
            Some(forbidden_token)
        } else {
            None
        };
        let (tok, prob) = rust_sample_gumbel_max_logits(logits_s, temperature, forbid, key)
            .map_err(map_compute_err)?;
        *tok_ref = tok;
        if let Some(p_nn) = NonNull::new(out_prob) {
            // SAFETY: `p_nn` is non-null and writable per C API contract.
            unsafe {
                *p_nn.as_ptr() = prob;
            }
        }
        Ok(())
    })
}

