use core::ptr::NonNull;

use synop_graph::{
    FusionPolicy, MemoryPlanner, PointsToAliasDb, SymbolicGuardCache, TieredJitEngine,
};

use crate::cpu_ctx;
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, require_non_null, require_non_null_mut,
    require_slice, require_slice_mut,
};

use super::types::{
    SynopIrGraphHandle, SynopMemoryPlanHandle, SynopPointsToAliasDbHandle,
    SynopSymbolicGuardCacheHandle, SynopTieredJitEngineHandle, map_graph_err,
};

// ============================================================================
// 5. Static Liveness MemoryPlan
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_memory_plan_from_graph(
    graph: *const SynopIrGraphHandle,
    out_handle: *mut *mut SynopMemoryPlanHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hg = require_non_null(graph, "graph")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let plan = MemoryPlanner::plan(&hg.inner);
        *out_slot = Box::into_raw(Box::new(SynopMemoryPlanHandle { inner: plan }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_memory_plan_free(handle: *mut SynopMemoryPlanHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_memory_plan_from_graph`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_memory_plan_slot_count(
    handle: *const SynopMemoryPlanHandle,
    out_slots: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_slots, "out_slots")?;
        *out = h.inner.slots.len() as u32;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_memory_plan_naive_bytes(
    handle: *const SynopMemoryPlanHandle,
    out_bytes: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_bytes, "out_bytes")?;
        *out = h.inner.naive_intermediate_bytes as u64;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_memory_plan_planned_bytes(
    handle: *const SynopMemoryPlanHandle,
    out_bytes: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_bytes, "out_bytes")?;
        *out = h.inner.planned_intermediate_bytes as u64;
        Ok(())
    })
}

// ============================================================================
// 6. PointsToAliasDb
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_alias_db_analyze(
    graph: *const SynopIrGraphHandle,
    plan: *const SynopMemoryPlanHandle,
    out_handle: *mut *mut SynopPointsToAliasDbHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hg = require_non_null(graph, "graph")?;
        let hp = require_non_null(plan, "plan")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let db = PointsToAliasDb::analyze(&hg.inner, &hp.inner).map_err(map_graph_err)?;
        *out_slot = Box::into_raw(Box::new(SynopPointsToAliasDbHandle { inner: db }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_alias_db_free(handle: *mut SynopPointsToAliasDbHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_alias_db_analyze`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_alias_db_verify_hazard_free(
    handle: *const SynopPointsToAliasDbHandle,
    out_ok: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        if let Some(ok_ptr) = NonNull::new(out_ok) {
            // SAFETY: `ok_ptr` is non-null and writable per C API contract.
            unsafe {
                *ok_ptr.as_ptr() = false;
            }
        }
        h.inner.verify_hazard_free().map_err(map_graph_err)?;
        if let Some(ok_ptr) = NonNull::new(out_ok) {
            // SAFETY: `ok_ptr` is non-null and writable per C API contract.
            unsafe {
                *ok_ptr.as_ptr() = true;
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_alias_db_hazard_count(
    handle: *const SynopPointsToAliasDbHandle,
    out_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.hazard_count as u32;
        Ok(())
    })
}

// ============================================================================
// 7. 7-Layer SymbolicGuardCache
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_guard_cache_new(
    out_handle: *mut *mut SynopSymbolicGuardCacheHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopSymbolicGuardCacheHandle {
            inner: SymbolicGuardCache::new(),
        }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_guard_cache_free(handle: *mut SynopSymbolicGuardCacheHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_guard_cache_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_guard_cache_hits(
    handle: *const SynopSymbolicGuardCacheHandle,
    out_hits: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_hits, "out_hits")?;
        *out = h.inner.hits();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_guard_cache_misses(
    handle: *const SynopSymbolicGuardCacheHandle,
    out_misses: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_misses, "out_misses")?;
        *out = h.inner.misses();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_guard_cache_len(
    handle: *const SynopSymbolicGuardCacheHandle,
    out_len: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_len, "out_len")?;
        *out = h.inner.len() as u32;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_guard_cache_is_empty(
    handle: *const SynopSymbolicGuardCacheHandle,
    out_empty: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_empty, "out_empty")?;
        *out = h.inner.is_empty();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_guard_cache_invalidate_precision_epoch(
    handle: *const SynopSymbolicGuardCacheHandle,
    old_epoch: u64,
    out_evicted: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let evicted = h.inner.invalidate_precision_epoch(old_epoch);
        if let Some(oe) = NonNull::new(out_evicted) {
            // SAFETY: `oe` is non-null and writable per C API contract.
            unsafe {
                *oe.as_ptr() = evicted as u32;
            }
        }
        Ok(())
    })
}

// ============================================================================
// 8. 4-Tier Adaptive TieredJitEngine
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_tiered_jit_new(
    graph: *const SynopIrGraphHandle,
    tier1_threshold: u64,
    tier2_threshold: u64,
    out_handle: *mut *mut SynopTieredJitEngineHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hg = require_non_null(graph, "graph")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let t1 = if tier1_threshold == 0 { 2 } else { tier1_threshold };
        let t2 = if tier2_threshold == 0 { 8 } else { tier2_threshold };
        let engine = TieredJitEngine::new(ctx, hg.inner.clone(), FusionPolicy::default(), t1, t2)
            .map_err(map_graph_err)?;
        *out_slot = Box::into_raw(Box::new(SynopTieredJitEngineHandle { inner: engine }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_tiered_jit_free(handle: *mut SynopTieredJitEngineHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_tiered_jit_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_tiered_jit_call_count(
    handle: *const SynopTieredJitEngineHandle,
    out_count: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.call_count();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_tiered_jit_artifact_count(
    handle: *const SynopTieredJitEngineHandle,
    out_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.artifacts().len() as u32;
        Ok(())
    })
}

/// Runs one step of `TieredJitEngine`, flattening all output F32 buffers in order into `out_buf[0..out_cap]`.
/// Writes total output float count to `out_len` if non-null. If `out_buf == NULL && out_cap == 0`,
/// executes the step and reports `out_len` without copying output data.
#[no_mangle]
pub extern "C" fn synop_tiered_jit_run_f32(
    handle: *mut SynopTieredJitEngineHandle,
    inputs: *const *const f32,
    input_lens: *const usize,
    num_inputs: usize,
    out_buf: *mut f32,
    out_cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let in_ptrs = require_slice(inputs, num_inputs, "inputs")?;
        let lens = require_slice(input_lens, num_inputs, "input_lens")?;

        let mut slices = Vec::with_capacity(num_inputs);
        for (i, (&ptr, &len)) in in_ptrs.iter().zip(lens.iter()).enumerate() {
            slices.push(require_slice(ptr, len, &format!("inputs[{i}]"))?);
        }

        let outs = h.inner.run_f32(&slices).map_err(map_graph_err)?;
        let total: usize = outs.iter().map(Vec::len).sum();
        if let Some(ol) = NonNull::new(out_len) {
            // SAFETY: `ol` is non-null and writable per C API contract.
            unsafe {
                *ol.as_ptr() = total;
            }
        }
        if out_buf.is_null() && out_cap == 0 {
            return Ok(());
        }
        let dst = require_slice_mut(out_buf, out_cap, "out_buf")?;
        if out_cap < total {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_buf capacity {out_cap} < total output floats {total}"),
            ));
        }
        let mut offset = 0usize;
        for v in outs {
            dst[offset..offset + v.len()].copy_from_slice(&v);
            offset += v.len();
        }
        Ok(())
    })
}
