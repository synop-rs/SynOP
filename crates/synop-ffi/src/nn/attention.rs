use core::ffi::c_char;
use core::ptr::NonNull;
use std::sync::Arc;
use synop_nn::{
    AttentionMaskMode, AvgPoolCompressor, FpsL2KMeansCompressor, HeavyKvCompressor,
    HybridSequenceBlock, IdentityCompressor, InputInjectionMode,
    LinearAttention, LinearAttentionConfig, LoopedTransformerBlock, LoopedTransformerConfig,
    MultiHeadAttention, NoopParamOverlay, PortModule, PositionEncodingKind, SequenceMixer,
    SequenceMixerKind, SoftmaxPoolCompressor, SparseAttentionBlock, SparseAttentionConfig,
    SplitMix64, TensorPacket, UniversalAttention, UniversalAttentionConfig, sparse_attn_forward,
};
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, map_compute_err,
    require_non_null, require_non_null_mut,
};

use super::handles::{
    SynopNnHybridBlockHandle, SynopNnKvCompressorHandle, SynopNnLinearAttnHandle,
    SynopNnLoopedBlockHandle, SynopNnMhaHandle, SynopNnSparseAttnHandle,
    SynopNnUniversalAttnHandle,
};
use super::types::{
    optional_tensor, parse_linear_attn_variant, require_cstr, write_cstr_buf,
    write_optional_tensor,
};

// ============================================================================
// 3. Frontier Attention, Sparse Attention, KV Compressors, Linear/Hybrid/Looped
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_nn_mha_new(
    d_model: usize,
    n_heads: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnMhaHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let mha = MultiHeadAttention::new(&ctx, d_model, n_heads, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnMhaHandle::into_raw(mha);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_mha_forward(
    handle: *const SynopNnMhaHandle,
    q_in: *const SynopTensorHandle,
    kv_in: *const SynopTensorHandle,
    is_causal: bool,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hq = require_non_null(q_in, "q_in")?;
        let hkv = require_non_null(kv_in, "kv_in")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_infer(&ctx, hq.as_dense(), hkv.as_dense(), is_causal)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_universal_attn_causal_gqa(
    d_model: usize,
    n_heads: usize,
    n_kv_heads: usize,
    rope_theta: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnUniversalAttnHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = UniversalAttentionConfig::causal_gqa(d_model, n_heads, n_kv_heads, rope_theta);
        let ua = UniversalAttention::new_gqa(&ctx, &cfg, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnUniversalAttnHandle::into_raw(ua);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_universal_attn_bidirectional(
    d_model: usize,
    n_heads: usize,
    qk_norm: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnUniversalAttnHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = UniversalAttentionConfig::bidirectional(d_model, n_heads, qk_norm);
        let ua = UniversalAttention::new_gqa(&ctx, &cfg, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnUniversalAttnHandle::into_raw(ua);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_universal_attn_causal_mla(
    d_model: usize,
    n_heads: usize,
    q_lora_rank: usize,
    kv_lora_rank: usize,
    qk_head_dim: usize,
    v_head_dim: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnUniversalAttnHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let ua = UniversalAttention::new_mla(
            &ctx,
            d_model,
            n_heads,
            q_lora_rank,
            kv_lora_rank,
            qk_head_dim,
            v_head_dim,
            AttentionMaskMode::Causal,
            PositionEncodingKind::Rope {
                theta: 10000.0,
                pos_offset: 0,
            },
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnUniversalAttnHandle::into_raw(ua);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_universal_attn_forward(
    handle: *const SynopNnUniversalAttnHandle,
    hidden: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(hidden, "hidden")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_attention_with_overlay(
                &ctx,
                hx.as_dense(),
                None,
                None,
                None,
                "",
                &NoopParamOverlay,
            )
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_sparse_attn_gated_mla(
    d_model: usize,
    num_q_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    block_tokens: usize,
    top_k_blocks: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnSparseAttnHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let cfg = SparseAttentionConfig::gated_mla(
            d_model,
            num_q_heads,
            head_dim,
            rotary_dim,
            block_tokens,
            top_k_blocks,
        );
        let blk = SparseAttentionBlock::new(&ctx, cfg, None, seed).map_err(map_compute_err)?;
        *out_slot = SynopNnSparseAttnHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_sparse_attn_forward(
    handle: *const SynopNnSparseAttnHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = sparse_attn_forward(&ctx, &h.inner, hx.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_kv_compressor_avg_pool(
    window: usize,
    out_handle: *mut *mut SynopNnKvCompressorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = AvgPoolCompressor::new(window).map_err(map_compute_err)?;
        *out_slot = SynopNnKvCompressorHandle::into_raw(Box::new(c));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_kv_compressor_softmax_pool(
    window: usize,
    d_idx: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnKvCompressorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let c = SoftmaxPoolCompressor::new(&ctx, window, d_idx, seed).map_err(map_compute_err)?;
        *out_slot = SynopNnKvCompressorHandle::into_raw(Box::new(c));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_kv_compressor_fps_kmeans(
    block_tokens: usize,
    centroids_per_block: usize,
    iters: usize,
    out_handle: *mut *mut SynopNnKvCompressorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = FpsL2KMeansCompressor::new(block_tokens, centroids_per_block, iters)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnKvCompressorHandle::into_raw(Box::new(c));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_kv_compressor_heavy(
    window: usize,
    residual_blend: f32,
    out_handle: *mut *mut SynopNnKvCompressorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = HeavyKvCompressor::new(window, residual_blend).map_err(map_compute_err)?;
        *out_slot = SynopNnKvCompressorHandle::into_raw(Box::new(c));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_kv_compressor_identity(
    out_handle: *mut *mut SynopNnKvCompressorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnKvCompressorHandle::into_raw(Box::new(IdentityCompressor));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_kv_compressor_ratio(
    handle: *const SynopNnKvCompressorHandle,
    out_ratio: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_ratio, "out_ratio")?;
        *out = h.inner.compression_ratio();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_kv_compressor_compress_keys(
    handle: *const SynopNnKvCompressorHandle,
    keys: *const SynopTensorHandle,
    out_compressed: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hk = require_non_null(keys, "keys")?;
        let out_slot = require_non_null_mut(out_compressed, "out_compressed")?;
        let ctx = cpu_ctx()?;
        let out = h
            .inner
            .compress_keys(&ctx, hk.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_linear_attn_new(
    variant_cstr: *const c_char,
    d_model: usize,
    n_heads: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnLinearAttnHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let v_str = require_cstr(variant_cstr, "variant_cstr")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let var = parse_linear_attn_variant(v_str)?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = LinearAttentionConfig::for_variant(var, d_model, n_heads);
        let la = LinearAttention::new(&ctx, &cfg, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnLinearAttnHandle::into_raw(la);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_linear_attn_forward(
    handle: *const SynopNnLinearAttnHandle,
    hidden: *const SynopTensorHandle,
    init_state: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
    out_state: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(hidden, "hidden")?;
        let out_y_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let (y, st) = h
            .inner
            .forward_linear_attn_with_state(
                &ctx,
                hx.as_dense(),
                optional_tensor(init_state),
                "",
                &NoopParamOverlay,
            )
            .map_err(map_compute_err)?;
        *out_y_slot = SynopTensorHandle::into_raw(y);
        write_optional_tensor(out_state, st);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_hybrid_block_new(
    d_model: usize,
    n_heads: usize,
    d_ff: usize,
    variant_cstr: *const c_char,
    norm_eps: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnHybridBlockHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let v_str = require_cstr(variant_cstr, "variant_cstr")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let var = parse_linear_attn_variant(v_str)?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = LinearAttentionConfig::for_variant(var, d_model, n_heads);
        let mixer: Arc<dyn SequenceMixer> =
            Arc::new(LinearAttention::new(&ctx, &cfg, &mut rng).map_err(map_compute_err)?);
        let blk = HybridSequenceBlock::new(&ctx, mixer, d_ff, norm_eps, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnHybridBlockHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_hybrid_block_mixer_kind(
    handle: *const SynopNnHybridBlockHandle,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let kind: SequenceMixerKind = h.inner.mixer_kind();
        let text = format!("{kind:?}");
        write_cstr_buf(&text, out_buf, buf_cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_hybrid_block_forward(
    handle: *const SynopNnHybridBlockHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let mut pkt = TensorPacket::new();
        pkt.insert(TensorPacket::PORT_HIDDEN, hx.as_dense().clone());
        let out_pkt = h.inner.forward_ports(&ctx, &pkt).map_err(map_compute_err)?;
        let y = out_pkt.get(TensorPacket::PORT_OUTPUT).ok_or_else(|| {
            (
                SYNOP_ERR_COMPUTE,
                "HybridSequenceBlock missing output port".to_string(),
            )
        })?;
        *out_slot = SynopTensorHandle::into_raw(y.clone());
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_looped_block_new(
    d_model: usize,
    d_ff: usize,
    num_heads: usize,
    min_loops: usize,
    max_loops: usize,
    halting_threshold: f32,
    has_halting: bool,
    injection_mode_tag: u32,
    seed: u64,
    out_handle: *mut *mut SynopNnLoopedBlockHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inj = match injection_mode_tag {
            0 => InputInjectionMode::None,
            1 => InputInjectionMode::Additive,
            2 => InputInjectionMode::Gated,
            _ => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown InputInjectionMode tag {injection_mode_tag}"),
                ))
            }
        };
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let min_l = min_loops.max(1);
        let max_l = max_loops.max(min_l);
        let cfg = LoopedTransformerConfig {
            d_model,
            d_ff,
            min_loops: min_l,
            max_loops: max_l,
            input_injection: inj,
            use_step_embedding: true,
            halting_threshold: if has_halting {
                Some(halting_threshold)
            } else {
                None
            },
            norm_eps: 1e-5,
        };
        let attn_cfg = UniversalAttentionConfig::causal_gqa(d_model, num_heads, num_heads, 10000.0);
        let mixer: Arc<dyn SequenceMixer> = Arc::new(
            UniversalAttention::new_gqa(&ctx, &attn_cfg, &mut rng).map_err(map_compute_err)?,
        );
        let blk =
            LoopedTransformerBlock::new(&ctx, cfg, vec![mixer], &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnLoopedBlockHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_looped_block_forward(
    handle: *const SynopNnLoopedBlockHandle,
    x: *const SynopTensorHandle,
    override_max_loops: usize,
    out_y: *mut *mut SynopTensorHandle,
    out_loops_executed: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let mut pkt = TensorPacket::new();
        pkt.insert(TensorPacket::PORT_HIDDEN, hx.as_dense().clone());
        let ov = if override_max_loops == 0 {
            None
        } else {
            Some(override_max_loops)
        };
        let (y, loops) = h
            .inner
            .forward_looped_with_overlay(&ctx, &pkt, ov, "", &NoopParamOverlay)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        if let Some(ol) = NonNull::new(out_loops_executed) {
            // SAFETY: `ol` is non-null and writable.
            unsafe {
                *ol.as_ptr() = loops;
            }
        }
        Ok(())
    })
}

