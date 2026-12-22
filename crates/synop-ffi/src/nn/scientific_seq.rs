use core::ffi::c_char;
use core::ptr::NonNull;
use std::sync::Arc;
use synop_autograd::Tape;
use synop_compute::{VoxelRulebook, i32_tensor_from_slice};
use synop_nn::{
    DynamicChunkRouter, EngramConfig, EngramMemoryBlock, EquivariantTpLayer, Fno2dBlock,
    GruCell, HNetBlock, HNetConfig, HNetRaggedBackbone, LstmCell, LutTokenCanonicalizer,
    MemoryTableResidency, MultiHeadNgramHasher, NoopParamOverlay, SpectralConv2d, SplitMix64,
    SubmanifoldSparseConv3d, TokenCanonicalizer, TttLinearBlock,
};
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER, SynopStatus, ffi_guard, map_compute_err,
    require_non_null, require_non_null_mut, require_slice,
};

use super::handles::{
    SynopNnDynamicChunkRouterHandle, SynopNnEngramHandle, SynopNnEquivariantTpHandle,
    SynopNnFno2dHandle, SynopNnGruCellHandle, SynopNnHNetHandle, SynopNnHNetRaggedHandle,
    SynopNnLstmCellHandle, SynopNnNgramHasherHandle, SynopNnSparseConv3dHandle,
    SynopNnSpectralConv2dHandle, SynopNnTokenCanonHandle, SynopNnTttLinearHandle,
    SynopNnVoxelRulebookHandle,
};
use super::types::{require_cstr, write_optional_tensor, write_slice_out};

// ============================================================================
// 6. Engram Memory, H-Net, Scientific (FNO2D, Spectral2D, TTT), Equivariant, Sparse 3D, RNNs
// ============================================================================

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_engram_new(
    d_model: usize,
    d_mem: usize,
    vocab_size: usize,
    ngram_orders: *const u32,
    num_orders: usize,
    heads_per_order: usize,
    base_buckets_per_head: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnEngramHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let orders = if ngram_orders.is_null() || num_orders == 0 {
            vec![2usize, 3]
        } else {
            require_slice(ngram_orders, num_orders, "ngram_orders")?
                .iter()
                .map(|&v| v as usize)
                .collect()
        };
        let ctx = cpu_ctx()?;
        let cfg = EngramConfig {
            d_model,
            d_mem,
            ngram_orders: orders,
            heads_per_order,
            base_buckets_per_head,
            residency: MemoryTableResidency::DeviceHbm,
        };
        let canon = Arc::new(LutTokenCanonicalizer::identity(vocab_size));
        let blk = EngramMemoryBlock::new(&ctx, cfg, canon, seed).map_err(map_compute_err)?;
        *out_slot = SynopNnEngramHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_engram_forward(
    handle: *const SynopNnEngramHandle,
    hidden: *const SynopTensorHandle,
    token_ids: *const u32,
    num_tokens: usize,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hh = require_non_null(hidden, "hidden")?;
        let ids = require_slice(token_ids, num_tokens, "token_ids")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let (y, _gate) = h
            .inner
            .forward_engram(&ctx, hh.as_dense(), ids)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_token_canon_identity(
    vocab_size: usize,
    out_handle: *mut *mut SynopNnTokenCanonHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnTokenCanonHandle::into_raw(LutTokenCanonicalizer::identity(vocab_size));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_token_canon_from_surfaces(
    surfaces: *const *const c_char,
    count: usize,
    out_handle: *mut *mut SynopNnTokenCanonHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ptrs = require_slice(surfaces, count, "surfaces")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let mut refs: Vec<&str> = Vec::with_capacity(count);
        for (i, &p) in ptrs.iter().enumerate() {
            refs.push(require_cstr(p, &format!("surfaces[{i}]"))?);
        }
        *out_slot = SynopNnTokenCanonHandle::into_raw(LutTokenCanonicalizer::from_vocab_surfaces(&refs));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_token_canon_unique_count(
    handle: *const SynopNnTokenCanonHandle,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.unique_canonical_count();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_token_canon_canonicalize(
    handle: *const SynopNnTokenCanonHandle,
    raw_ids: *const u32,
    len: usize,
    out_ids: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ids = require_slice(raw_ids, len, "raw_ids")?;
        let canon = TokenCanonicalizer::canonicalize_ids(&h.inner, ids);
        write_slice_out(&canon, out_ids, cap, out_len, "out_ids")
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_ngram_hasher_new(
    ngram_orders: *const u32,
    num_orders: usize,
    heads_per_order: usize,
    base_buckets: usize,
    out_handle: *mut *mut SynopNnNgramHasherHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let orders = if ngram_orders.is_null() || num_orders == 0 {
            vec![2usize, 3]
        } else {
            require_slice(ngram_orders, num_orders, "ngram_orders")?
                .iter()
                .map(|&v| v as usize)
                .collect()
        };
        let hasher = MultiHeadNgramHasher::new(orders, heads_per_order, base_buckets)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnNgramHasherHandle::into_raw(hasher);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_ngram_hasher_info(
    handle: *const SynopNnNgramHasherHandle,
    out_total_heads: *mut usize,
    out_total_entries: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        if let Some(oh) = NonNull::new(out_total_heads) {
            // SAFETY: `oh` is non-null and writable.
            unsafe {
                *oh.as_ptr() = h.inner.num_total_heads();
            }
        }
        if let Some(oe) = NonNull::new(out_total_entries) {
            // SAFETY: `oe` is non-null and writable.
            unsafe {
                *oe.as_ptr() = h.inner.total_entries();
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_ngram_hasher_hash_sequence(
    handle: *const SynopNnNgramHasherHandle,
    canonical_ids: *const u32,
    len: usize,
    out_hashes: *mut i32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ids = require_slice(canonical_ids, len, "canonical_ids")?;
        let hashes = h.inner.hash_sequence(ids);
        write_slice_out(&hashes, out_hashes, cap, out_len, "out_hashes")
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_hnet_new(
    d_byte: usize,
    d_main: usize,
    n_main_heads: usize,
    n_main_kv_heads: usize,
    d_ff_byte: usize,
    d_ff_main: usize,
    boundary_threshold: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnHNetHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = HNetConfig {
            d_byte,
            d_main,
            n_main_heads,
            n_main_kv_heads: if n_main_kv_heads == 0 {
                n_main_heads
            } else {
                n_main_kv_heads
            },
            d_ff_byte: if d_ff_byte == 0 { d_byte * 2 } else { d_ff_byte },
            d_ff_main: if d_ff_main == 0 { d_main * 2 } else { d_ff_main },
            boundary_threshold,
            norm_eps: 1e-5,
        };
        let blk = HNetBlock::new(&ctx, cfg, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnHNetHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_hnet_forward(
    handle: *const SynopNnHNetHandle,
    hidden: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
    out_boundary_probs: *mut f32,
    probs_cap: usize,
    out_probs_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hh = require_non_null(hidden, "hidden")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let (y, probs) = h
            .inner
            .forward_hnet_with_overlay(&ctx, hh.as_dense(), "", &NoopParamOverlay)
            .map_err(map_compute_err)?;
        if !out_boundary_probs.is_null() || !out_probs_len.is_null() {
            write_slice_out(
                &probs,
                out_boundary_probs,
                probs_cap,
                out_probs_len,
                "out_boundary_probs",
            )?;
        }
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_hnet_ragged_new(
    d_main: usize,
    n_heads: usize,
    n_kv_heads: usize,
    d_ff: usize,
    norm_eps: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnHNetRaggedHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let bb = HNetRaggedBackbone::new(
            &ctx,
            d_main,
            n_heads,
            if n_kv_heads == 0 { n_heads } else { n_kv_heads },
            if d_ff == 0 { d_main * 2 } else { d_ff },
            norm_eps,
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnHNetRaggedHandle::into_raw(bb);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_hnet_ragged_forward(
    handle: *const SynopNnHNetRaggedHandle,
    packed: *const SynopTensorHandle,
    cu_seqlens: *const i32,
    num_cu: usize,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hp = require_non_null(packed, "packed")?;
        let cu_s = require_slice(cu_seqlens, num_cu, "cu_seqlens")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let cu = i32_tensor_from_slice(&ctx, &[num_cu as i64], cu_s).map_err(map_compute_err)?;
        let y = h
            .inner
            .forward_ragged(&ctx, hp.as_dense(), &cu, "", &NoopParamOverlay)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_chunk_router_new(
    d_byte: usize,
    threshold: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnDynamicChunkRouterHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let router = DynamicChunkRouter::new(&ctx, d_byte, threshold, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnDynamicChunkRouterHandle::into_raw(router);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_chunk_router_route(
    handle: *const SynopNnDynamicChunkRouterHandle,
    hidden: *const SynopTensorHandle,
    out_probs: *mut f32,
    out_boundaries: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hh = require_non_null(hidden, "hidden")?;
        let ctx = cpu_ctx()?;
        let (probs, bounds) = h
            .inner
            .route(&ctx, hh.as_dense(), "", &NoopParamOverlay)
            .map_err(map_compute_err)?;
        write_slice_out(&probs, out_probs, cap, out_len, "out_probs")?;
        if !out_boundaries.is_null() {
            let b_u8: Vec<u8> = bounds.into_iter().map(u8::from).collect();
            write_slice_out(&b_u8, out_boundaries, cap, core::ptr::null_mut(), "out_boundaries")?;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_fno2d_new(
    channels: usize,
    grid_h: usize,
    grid_w: usize,
    modes_h: usize,
    modes_w: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnFno2dHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let fno = Fno2dBlock::new(&ctx, channels, grid_h, grid_w, modes_h, modes_w, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnFno2dHandle::into_raw(fno);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_fno2d_forward(
    handle: *const SynopNnFno2dHandle,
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
            .forward_grid(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_spectral_conv2d_new(
    c_in: usize,
    c_out: usize,
    modes_h: usize,
    modes_w: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnSpectralConv2dHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let sc = SpectralConv2d::new(&ctx, c_in, c_out, modes_h, modes_w, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnSpectralConv2dHandle::into_raw(sc);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_spectral_conv2d_forward(
    handle: *const SynopNnSpectralConv2dHandle,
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
            .forward(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_ttt_linear_new(
    hidden_size: usize,
    mini_batch_size: usize,
    base_lr: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnTttLinearHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let blk = TttLinearBlock::new(&ctx, hidden_size, mini_batch_size, base_lr, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnTttLinearHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_ttt_linear_forward(
    handle: *const SynopNnTttLinearHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
    out_w: *mut *mut SynopTensorHandle,
    out_b: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let (y, w, b) = h
            .inner
            .forward_adapt(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        write_optional_tensor(out_w, w);
        write_optional_tensor(out_b, b);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_equivariant_tp_new(
    in_channels: usize,
    out_channels: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnEquivariantTpHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let layer = EquivariantTpLayer::new(&ctx, in_channels, out_channels, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnEquivariantTpHandle::into_raw(layer);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_equivariant_tp_forward(
    handle: *const SynopNnEquivariantTpHandle,
    x: *const SynopTensorHandle,
    coords: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let hc = require_non_null(coords, "coords")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_infer(&ctx, hx.as_dense(), hc.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_voxel_rulebook_build(
    coords_flat_4: *const i32,
    num_voxels: usize,
    k_d: usize,
    k_h: usize,
    k_w: usize,
    out_handle: *mut *mut SynopNnVoxelRulebookHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let flat = require_slice(
            coords_flat_4,
            num_voxels.checked_mul(4).ok_or_else(|| {
                (
                    SYNOP_ERR_INVALID_ARG,
                    "num_voxels * 4 overflow".to_string(),
                )
            })?,
            "coords_flat_4",
        )?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut coords = Vec::with_capacity(num_voxels);
        for chunk in flat.chunks_exact(4) {
            coords.push([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        let rb = VoxelRulebook::build(&ctx, &coords, [k_d, k_h, k_w]).map_err(map_compute_err)?;
        *out_slot = SynopNnVoxelRulebookHandle::into_raw(rb);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_voxel_rulebook_stats(
    handle: *const SynopNnVoxelRulebookHandle,
    out_n_active: *mut usize,
    out_total_rules: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        if let Some(oa) = NonNull::new(out_n_active) {
            // SAFETY: `oa` is non-null and writable.
            unsafe {
                *oa.as_ptr() = h.inner.n_active;
            }
        }
        if let Some(ot) = NonNull::new(out_total_rules) {
            // SAFETY: `ot` is non-null and writable.
            unsafe {
                *ot.as_ptr() = h.inner.total_rules;
            }
        }
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_sparse_conv3d_new(
    in_channels: usize,
    out_channels: usize,
    k_d: usize,
    k_h: usize,
    k_w: usize,
    with_bias: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnSparseConv3dHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let conv = SubmanifoldSparseConv3d::new(
            &ctx,
            in_channels,
            out_channels,
            [k_d, k_h, k_w],
            with_bias,
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnSparseConv3dHandle::into_raw(conv);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_sparse_conv3d_forward(
    handle: *const SynopNnSparseConv3dHandle,
    feats: *const SynopTensorHandle,
    rulebook: *const SynopNnVoxelRulebookHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hf = require_non_null(feats, "feats")?;
        let hr = require_non_null(rulebook, "rulebook")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_infer(&ctx, hf.as_dense(), &hr.inner)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_gru_cell_new(
    input_size: usize,
    hidden_size: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnGruCellHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let gru = GruCell::new(&ctx, input_size, hidden_size, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnGruCellHandle::into_raw(gru);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_gru_cell_unroll(
    handle: *const SynopNnGruCellHandle,
    xs: *const *const SynopTensorHandle,
    steps: usize,
    h0: *const SynopTensorHandle,
    out_hn: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let x_ptrs = require_slice(xs, steps, "xs")?;
        let hh0 = require_non_null(h0, "h0")?;
        let out_slot = require_non_null_mut(out_hn, "out_hn")?;
        let ctx = cpu_ctx()?;
        let mut tape = Tape::new(ctx);
        let mut x_leaves = Vec::with_capacity(steps);
        for (i, &p) in x_ptrs.iter().enumerate() {
            let nn = NonNull::new(p as *mut SynopTensorHandle).ok_or_else(|| {
                (
                    SYNOP_ERR_NULL_POINTER,
                    format!("null GRU step tensor at index {i}"),
                )
            })?;
            // SAFETY: `nn` is non-null and points to a live `SynopTensorHandle`.
            let t = unsafe { nn.as_ref().as_dense().clone() };
            x_leaves.push(tape.leaf(t, false));
        }
        let h0_leaf = tape.leaf(hh0.as_dense().clone(), false);
        let mut param_leaves = Vec::new();
        let hn = h
            .inner
            .unroll_train(&mut tape, &x_leaves, &h0_leaf, &mut param_leaves)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(hn.data().clone());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_lstm_cell_new(
    input_size: usize,
    hidden_size: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnLstmCellHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let lstm =
            LstmCell::new(&ctx, input_size, hidden_size, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnLstmCellHandle::into_raw(lstm);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_lstm_cell_unroll(
    handle: *const SynopNnLstmCellHandle,
    xs: *const *const SynopTensorHandle,
    steps: usize,
    h0: *const SynopTensorHandle,
    c0: *const SynopTensorHandle,
    out_hn: *mut *mut SynopTensorHandle,
    out_cn: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let x_ptrs = require_slice(xs, steps, "xs")?;
        let hh0 = require_non_null(h0, "h0")?;
        let hc0 = require_non_null(c0, "c0")?;
        let out_hn_slot = require_non_null_mut(out_hn, "out_hn")?;
        let ctx = cpu_ctx()?;
        let mut tape = Tape::new(ctx);
        let mut x_leaves = Vec::with_capacity(steps);
        for (i, &p) in x_ptrs.iter().enumerate() {
            let nn = NonNull::new(p as *mut SynopTensorHandle).ok_or_else(|| {
                (
                    SYNOP_ERR_NULL_POINTER,
                    format!("null LSTM step tensor at index {i}"),
                )
            })?;
            // SAFETY: `nn` is non-null and points to a live `SynopTensorHandle`.
            let t = unsafe { nn.as_ref().as_dense().clone() };
            x_leaves.push(tape.leaf(t, false));
        }
        let h0_leaf = tape.leaf(hh0.as_dense().clone(), false);
        let c0_leaf = tape.leaf(hc0.as_dense().clone(), false);
        let mut param_leaves = Vec::new();
        let (hn, cn) = h
            .inner
            .unroll_train(&mut tape, &x_leaves, &h0_leaf, &c0_leaf, &mut param_leaves)
            .map_err(map_compute_err)?;
        *out_hn_slot = SynopTensorHandle::into_raw(hn.data().clone());
        write_optional_tensor(out_cn, cn.data().clone());
        Ok(())
    })
}

