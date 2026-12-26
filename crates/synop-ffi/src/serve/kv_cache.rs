use core::ptr::NonNull;
use std::sync::Arc;
use synop_hal::DeviceHandle;
use synop_serve::{
    KvBlockQuantDesc, KvCacheManager, KvRewindReceipt, PagedKvPool, PrefixCacheMetrics,
    PrefixMatchResult, PrefixRadixCache, RecurrentKvCacheMode, dyadic_eviction_order,
};
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER, SynopStatus, ffi_guard, require_non_null,
    require_non_null_mut, require_slice, require_slice_mut,
};

use super::handles::{
    SynopServeKvCacheManagerHandle, SynopServeKvQuantDescHandle, SynopServePagedKvPoolHandle,
    SynopServePrefixRadixCacheHandle,
};
use super::types::{
    SYNOP_SERVE_RECURRENT_KV_LAST_LOOP, SYNOP_SERVE_RECURRENT_KV_PER_LOOP,
    SynopServeKvQuantDescInfo, SynopServeKvRewindInfo, SynopServePrefixCacheMetrics,
    SynopServePrefixMatchInfo, map_serve_err, parse_optional_mm_hash, require_req_id,
    require_seq_id,
};

// ============================================================================
// 2. Paged KV Pool, KvCacheManager & 4-Tuple PrefixRadixCache
// ============================================================================

/// Creates a dense F32 `KvBlockQuantDesc`.
#[no_mangle]
pub extern "C" fn synop_serve_kv_quant_desc_dense_f32(
    page_size_tokens: u32,
    num_kv_heads: u32,
    head_dim: u32,
    num_layers: u32,
    out_handle: *mut *mut SynopServeKvQuantDescHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner =
            KvBlockQuantDesc::dense_f32(page_size_tokens, num_kv_heads, head_dim, num_layers)
                .map_err(map_serve_err)?;
        *out_slot = Box::into_raw(Box::new(SynopServeKvQuantDescHandle { inner }));
        Ok(())
    })
}

/// Reads metadata fields from a `SynopServeKvQuantDescHandle`.
#[no_mangle]
pub extern "C" fn synop_serve_kv_quant_desc_info(
    handle: *const SynopServeKvQuantDescHandle,
    out_info: *mut SynopServeKvQuantDescInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_info, "out_info")?;
        *out = SynopServeKvQuantDescInfo {
            block_bytes: h.inner.block_bytes,
            page_size_tokens: h.inner.page_size_tokens,
            num_kv_heads: h.inner.num_kv_heads,
            head_dim: h.inner.head_dim,
            quant_fingerprint: h.inner.quant_fingerprint(),
        };
        Ok(())
    })
}

/// Creates a `PagedKvPool` backed by the shared CPU device handle.
#[no_mangle]
pub extern "C" fn synop_serve_paged_kv_pool_new(
    quant_desc: *const SynopServeKvQuantDescHandle,
    total_blocks: u32,
    out_handle: *mut *mut SynopServePagedKvPoolHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let qd = require_non_null(quant_desc, "quant_desc")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let dev: DeviceHandle = ctx.device().handle();
        let inner = PagedKvPool::new(dev, qd.inner, total_blocks).map_err(map_serve_err)?;
        *out_slot = Box::into_raw(Box::new(SynopServePagedKvPoolHandle { inner }));
        Ok(())
    })
}

/// Queries total, free, and pinned block counts of a `PagedKvPool`.
#[no_mangle]
pub extern "C" fn synop_serve_paged_kv_pool_stats(
    handle: *const SynopServePagedKvPoolHandle,
    out_total: *mut u32,
    out_free: *mut u32,
    out_pinned: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        if let Some(p) = NonNull::new(out_total) {
            // SAFETY: `p` is non-null and writable per C API contract.
            unsafe {
                *p.as_ptr() = h.inner.total_blocks();
            }
        }
        if let Some(p) = NonNull::new(out_free) {
            // SAFETY: `p` is non-null and writable per C API contract.
            unsafe {
                *p.as_ptr() = h.inner.free_blocks();
            }
        }
        if let Some(p) = NonNull::new(out_pinned) {
            // SAFETY: `p` is non-null and writable per C API contract.
            unsafe {
                *p.as_ptr() = h.inner.pinned_blocks();
            }
        }
        Ok(())
    })
}

/// Creates a 4-tuple isolated `PrefixRadixCache` attached to `pool`.
#[no_mangle]
pub extern "C" fn synop_serve_prefix_radix_cache_new(
    pool: *const SynopServePagedKvPoolHandle,
    quant_desc: *const SynopServeKvQuantDescHandle,
    max_cached_pages: u32,
    out_handle: *mut *mut SynopServePrefixRadixCacheHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(pool, "pool")?;
        let qd = require_non_null(quant_desc, "quant_desc")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = PrefixRadixCache::new(
            hp.inner.device(),
            Arc::clone(&hp.inner),
            &qd.inner,
            max_cached_pages,
        )
        .map_err(map_serve_err)?;
        *out_slot = Box::into_raw(Box::new(SynopServePrefixRadixCacheHandle {
            pool: Arc::clone(&hp.inner),
            inner,
            page_size_tokens: qd.inner.page_size_tokens,
        }));
        Ok(())
    })
}

/// Allocates full pages from the backing pool and inserts a committed prompt prefix.
#[no_mangle]
pub extern "C" fn synop_serve_prefix_radix_insert_pages(
    handle: *const SynopServePrefixRadixCacheHandle,
    prompt_tokens: *const u32,
    prompt_len: usize,
    adapter_slot_id: u64,
    mm_hash_bytes: *const u8,
    mm_hash_len: usize,
    out_inserted_pages: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let tokens = require_slice(prompt_tokens, prompt_len, "prompt_tokens")?;
        let mh = parse_optional_mm_hash(mm_hash_bytes, mm_hash_len)?;
        let full_pages = tokens.len() / (h.page_size_tokens as usize);
        let mut leases = Vec::with_capacity(full_pages);
        for _ in 0..full_pages {
            leases.push(h.pool.alloc_block().map_err(map_serve_err)?);
        }
        let n = h
            .inner
            .insert_committed_prefix(tokens, adapter_slot_id, mh, &leases)
            .map_err(map_serve_err)?;
        if let Some(out) = NonNull::new(out_inserted_pages) {
            // SAFETY: `out` is non-null and writable per C API contract.
            unsafe {
                *out.as_ptr() = n as u64;
            }
        }
        Ok(())
    })
}

/// Matches the longest cached prefix in the 4-tuple isolated radix cache.
#[no_mangle]
pub extern "C" fn synop_serve_prefix_radix_match(
    handle: *const SynopServePrefixRadixCacheHandle,
    prompt_tokens: *const u32,
    prompt_len: usize,
    adapter_slot_id: u64,
    mm_hash_bytes: *const u8,
    mm_hash_len: usize,
    out_match: *mut SynopServePrefixMatchInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let tokens = require_slice(prompt_tokens, prompt_len, "prompt_tokens")?;
        let out_ref = require_non_null_mut(out_match, "out_match")?;
        let mh = parse_optional_mm_hash(mm_hash_bytes, mm_hash_len)?;
        let res: PrefixMatchResult = h
            .inner
            .match_prefix_and_fork(tokens, adapter_slot_id, mh, false)
            .map_err(map_serve_err)?;
        *out_ref = SynopServePrefixMatchInfo {
            recompute_saved_tokens: res.recompute_saved_tokens as u64,
            matched_pages: res.matched_pages as u32,
            matched_tokens: res.matched_tokens as u32,
            remaining_token_offset: res.remaining_token_offset as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

/// Snapshots `PrefixCacheMetrics` for a `PrefixRadixCache`.
#[no_mangle]
pub extern "C" fn synop_serve_prefix_radix_metrics(
    handle: *const SynopServePrefixRadixCacheHandle,
    out_metrics: *mut SynopServePrefixCacheMetrics,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_metrics, "out_metrics")?;
        let m: PrefixCacheMetrics = h.inner.metrics_snapshot();
        *out = SynopServePrefixCacheMetrics {
            lookup_total: m.lookup_total,
            hit_tokens_total: m.hit_tokens_total,
            miss_tokens_total: m.miss_tokens_total,
            token_hit_ratio: m.token_hit_ratio(),
            cached_pages_current: m.cached_pages_current as u64,
            evicted_pages_total: m.evicted_pages_total,
            active_nodes_current: m.active_nodes_current,
            pinned_pages_current: m.pinned_pages_current,
        };
        Ok(())
    })
}

/// Creates a `KvCacheManager` attached to `pool`.
#[no_mangle]
pub extern "C" fn synop_serve_kv_cache_manager_new(
    pool: *const SynopServePagedKvPoolHandle,
    quant_desc: *const SynopServeKvQuantDescHandle,
    out_handle: *mut *mut SynopServeKvCacheManagerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(pool, "pool")?;
        let qd = require_non_null(quant_desc, "quant_desc")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = KvCacheManager::new(hp.inner.device(), qd.inner, Arc::clone(&hp.inner))
            .map_err(map_serve_err)?;
        *out_slot = Box::into_raw(Box::new(SynopServeKvCacheManagerHandle { inner }));
        Ok(())
    })
}

/// Queries free, used, and pinned page counts of a `KvCacheManager`.
#[no_mangle]
pub extern "C" fn synop_serve_kv_cache_manager_stats(
    handle: *const SynopServeKvCacheManagerHandle,
    out_free: *mut u32,
    out_used: *mut u32,
    out_pinned: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        if let Some(p) = NonNull::new(out_free) {
            // SAFETY: `p` is non-null and writable per C API contract.
            unsafe {
                *p.as_ptr() = h.inner.free_pages();
            }
        }
        if let Some(p) = NonNull::new(out_used) {
            // SAFETY: `p` is non-null and writable per C API contract.
            unsafe {
                *p.as_ptr() = h.inner.used_pages();
            }
        }
        if let Some(p) = NonNull::new(out_pinned) {
            // SAFETY: `p` is non-null and writable per C API contract.
            unsafe {
                *p.as_ptr() = h.inner.pinned_pages();
            }
        }
        Ok(())
    })
}

/// Allocates initial KV pages for a sequence.
#[no_mangle]
pub extern "C" fn synop_serve_kv_cache_allocate_sequence(
    handle: *const SynopServeKvCacheManagerHandle,
    req_id: u64,
    seq_id: u64,
    initial_pages: u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let rid = require_req_id(req_id, "req_id")?;
        let sid = require_seq_id(seq_id, "seq_id")?;
        h.inner
            .allocate_sequence(rid, sid, initial_pages)
            .map_err(map_serve_err)
    })
}

/// Updates the committed token length of a sequence in the `KvCacheManager`.
#[no_mangle]
pub extern "C" fn synop_serve_kv_cache_set_token_len(
    handle: *const SynopServeKvCacheManagerHandle,
    seq_id: u64,
    token_len: u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sid = require_seq_id(seq_id, "seq_id")?;
        h.inner
            .set_sequence_token_len(sid, token_len)
            .map_err(map_serve_err)
    })
}

/// Writes real `DenseTensor` K/V page payloads for `(seq_id, logical_page_idx)`.
#[no_mangle]
pub extern "C" fn synop_serve_kv_cache_write_page_tensors(
    handle: *const SynopServeKvCacheManagerHandle,
    seq_id: u64,
    logical_page_idx: u32,
    k_page: *const SynopTensorHandle,
    v_page: *const SynopTensorHandle,
    out_block_id: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sid = require_seq_id(seq_id, "seq_id")?;
        let hk = require_non_null(k_page, "k_page")?;
        let hv = require_non_null(v_page, "v_page")?;
        let bid = h
            .inner
            .write_page_tensors(
                sid,
                logical_page_idx as usize,
                hk.as_dense().clone(),
                hv.as_dense().clone(),
            )
            .map_err(map_serve_err)?;
        if let Some(out) = NonNull::new(out_block_id) {
            // SAFETY: `out` is non-null and writable per C API contract.
            unsafe {
                *out.as_ptr() = bid.0;
            }
        }
        Ok(())
    })
}

/// Reads back K/V page `DenseTensor`s for `(seq_id, logical_page_idx)`.
#[no_mangle]
pub extern "C" fn synop_serve_kv_cache_read_page_tensors(
    handle: *const SynopServeKvCacheManagerHandle,
    seq_id: u64,
    logical_page_idx: u32,
    out_k: *mut *mut SynopTensorHandle,
    out_v: *mut *mut SynopTensorHandle,
    out_found: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sid = require_seq_id(seq_id, "seq_id")?;
        let ok = require_non_null_mut(out_k, "out_k")?;
        let ov = require_non_null_mut(out_v, "out_v")?;
        let found = require_non_null_mut(out_found, "out_found")?;
        match h
            .inner
            .read_page_tensors(sid, logical_page_idx as usize)
            .map_err(map_serve_err)?
        {
            Some((k, v)) => {
                *ok = SynopTensorHandle::into_raw(k);
                *ov = SynopTensorHandle::into_raw(v);
                *found = true;
            }
            None => {
                *ok = core::ptr::null_mut();
                *ov = core::ptr::null_mut();
                *found = false;
            }
        }
        Ok(())
    })
}

/// Rewinds KV pages for a sequence back to `new_token_len` (speculative rollback).
#[no_mangle]
pub extern "C" fn synop_serve_kv_cache_rewind_sequence(
    handle: *const SynopServeKvCacheManagerHandle,
    seq_id: u64,
    new_token_len: u32,
    out_info: *mut SynopServeKvRewindInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sid = require_seq_id(seq_id, "seq_id")?;
        let out = require_non_null_mut(out_info, "out_info")?;
        let rec: KvRewindReceipt = h
            .inner
            .rewind_sequence_pages(sid, new_token_len)
            .map_err(map_serve_err)?;
        *out = SynopServeKvRewindInfo {
            seq_id_raw: rec.seq_id_raw,
            reclaimed_bytes: rec.reclaimed_bytes,
            previous_token_len: rec.previous_token_len,
            committed_token_len: rec.committed_token_len,
            reclaimed_immediately_pages: rec.reclaimed_immediately_pages,
            deferred_pinned_pages: rec.deferred_pinned_pages,
        };
        Ok(())
    })
}

/// Frees all KV pages belonging to `seq_id`.
#[no_mangle]
pub extern "C" fn synop_serve_kv_cache_free_sequence(
    handle: *const SynopServeKvCacheManagerHandle,
    seq_id: u64,
    out_freed_pages: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sid = require_seq_id(seq_id, "seq_id")?;
        let freed = h.inner.free_sequence(sid).map_err(map_serve_err)? as u32;
        if let Some(out) = NonNull::new(out_freed_pages) {
            // SAFETY: `out` is non-null and writable per C API contract.
            unsafe {
                *out.as_ptr() = freed;
            }
        }
        Ok(())
    })
}

/// Resolves the effective KV-cache loop slot count for `RecurrentKvCacheMode`.
/// `mode_tag`: `0 = PerLoop`, `1 = LastLoop`. Rejects unknown `mode_tag` or `max_loops == 0`.
#[no_mangle]
pub extern "C" fn synop_serve_recurrent_kv_effective_slots(
    mode_tag: u32,
    max_loops: usize,
    out_slots: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out_slots, "out_slots")?;
        let mode = match mode_tag {
            SYNOP_SERVE_RECURRENT_KV_PER_LOOP => RecurrentKvCacheMode::PerLoop,
            SYNOP_SERVE_RECURRENT_KV_LAST_LOOP => RecurrentKvCacheMode::LastLoop,
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!(
                        "unknown RecurrentKvCacheMode tag {other} (expected 0=PerLoop, 1=LastLoop)"
                    ),
                ));
            }
        };
        if max_loops == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "recurrent_kv_effective_slots requires max_loops >= 1".to_string(),
            ));
        }
        *out_ref = mode.effective_loop_slots(max_loops);
        Ok(())
    })
}

/// Computes the exact SubCubic-LLM dyadic binary-partition eviction order over `[0, num_groups)`
/// via `synop_serve::dyadic_eviction_order`.
///
/// Always writes `num_groups` to `*out_len`. Copies the permutation into `out_order[0..out_cap]`.
/// When `num_groups == 0`, `out_order` may be `NULL` iff `out_cap == 0`.
/// Returns `SYNOP_ERR_NULL_POINTER` if `out_len` is `NULL` or `out_order` is `NULL` with
/// `out_cap > 0` or `num_groups > 0`, and `SYNOP_ERR_INVALID_ARG` if `out_cap < num_groups`.
#[no_mangle]
pub extern "C" fn synop_subcubic_dyadic_eviction_order(
    num_groups: usize,
    out_order: *mut usize,
    out_cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let out_len_ref = require_non_null_mut(out_len, "out_len")?;
        if out_cap > 0 && out_order.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: out_order".to_string()));
        }
        *out_len_ref = num_groups;
        if num_groups == 0 {
            return Ok(());
        }
        if out_order.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: out_order".to_string()));
        }
        if out_cap < num_groups {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "subcubic_dyadic_eviction_order: out_cap {out_cap} < num_groups {num_groups}"
                ),
            ));
        }
        let dst = require_slice_mut(out_order, out_cap, "out_order")?;
        let order = dyadic_eviction_order(num_groups);
        *out_len_ref = order.len();
        if out_cap < order.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "subcubic_dyadic_eviction_order: out_cap {out_cap} < required {}",
                    order.len()
                ),
            ));
        }
        dst[..order.len()].copy_from_slice(&order);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::firewall::SYNOP_OK;
    use core::ptr;

    #[test]
    fn recurrent_kv_effective_slots_modes_and_validation() {
        let mut slots = 0usize;
        assert_eq!(
            synop_serve_recurrent_kv_effective_slots(
                SYNOP_SERVE_RECURRENT_KV_PER_LOOP,
                4,
                ptr::null_mut(),
            ),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_serve_recurrent_kv_effective_slots(2, 4, &mut slots),
            SYNOP_ERR_INVALID_ARG
        );
        assert_eq!(
            synop_serve_recurrent_kv_effective_slots(
                SYNOP_SERVE_RECURRENT_KV_PER_LOOP,
                0,
                &mut slots,
            ),
            SYNOP_ERR_INVALID_ARG
        );
        assert_eq!(
            synop_serve_recurrent_kv_effective_slots(
                SYNOP_SERVE_RECURRENT_KV_LAST_LOOP,
                0,
                &mut slots,
            ),
            SYNOP_ERR_INVALID_ARG
        );

        assert_eq!(
            synop_serve_recurrent_kv_effective_slots(
                SYNOP_SERVE_RECURRENT_KV_PER_LOOP,
                4,
                &mut slots,
            ),
            SYNOP_OK
        );
        assert_eq!(slots, 4);

        assert_eq!(
            synop_serve_recurrent_kv_effective_slots(
                SYNOP_SERVE_RECURRENT_KV_LAST_LOOP,
                4,
                &mut slots,
            ),
            SYNOP_OK
        );
        assert_eq!(slots, 1);
    }

    #[test]
    fn subcubic_dyadic_eviction_order_validation_and_permutation() {
        let mut buf = [0usize; 8];
        let mut len = 99usize;

        assert_eq!(
            synop_subcubic_dyadic_eviction_order(8, buf.as_mut_ptr(), 8, ptr::null_mut()),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_subcubic_dyadic_eviction_order(8, ptr::null_mut(), 8, &mut len),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_subcubic_dyadic_eviction_order(8, ptr::null_mut(), 0, &mut len),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(len, 8);
        assert_eq!(
            synop_subcubic_dyadic_eviction_order(8, buf.as_mut_ptr(), 4, &mut len),
            SYNOP_ERR_INVALID_ARG
        );
        assert_eq!(len, 8);

        assert_eq!(
            synop_subcubic_dyadic_eviction_order(0, ptr::null_mut(), 0, &mut len),
            SYNOP_OK
        );
        assert_eq!(len, 0);

        assert_eq!(
            synop_subcubic_dyadic_eviction_order(8, buf.as_mut_ptr(), buf.len(), &mut len),
            SYNOP_OK
        );
        assert_eq!(len, 8);
        assert_eq!(buf[0], 4);
        assert_eq!(&buf[..8], dyadic_eviction_order(8).as_slice());

        let mut sorted = buf.to_vec();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..8).collect::<Vec<_>>());
    }
}

