//! Pure C99 ABI bindings for `synop-dist` PD disaggregation, CFG parallelism,
//! 2D Hybrid Ulysses+Ring CP, and RL RolloutLearnerResharder.

use core::ffi::c_char;
use core::ptr::NonNull;
use std::sync::Arc;

use synop_compute::ComputeContext;
use synop_dist::{
    CfgParallelExecutor, HybridUlyssesRingCp, PdDisaggregationCoordinator, Placement,
    RolloutLearnerResharder,
};

use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, require_non_null, require_non_null_mut,
    require_slice, require_slice_mut,
};
use crate::SynopTensorHandle;

use super::types::{
    SynopDTensorHandle, SynopDeviceMeshHandle, SynopPlacementHandle, build_world_ctxs,
    map_dist_err, require_cstr,
};

pub struct SynopPdCoordinatorHandle {
    inner: PdDisaggregationCoordinator,
    ctxs: Vec<Arc<ComputeContext>>,
}

pub struct SynopCfgParallelHandle {
    inner: CfgParallelExecutor,
    ctxs: Vec<Arc<ComputeContext>>,
}

pub struct SynopHybridCpHandle {
    inner: HybridUlyssesRingCp,
    ctxs: Vec<Arc<ComputeContext>>,
}

#[no_mangle]
pub extern "C" fn synop_dist_pd_coordinator_new(
    prefill_ranks: *const usize,
    n_prefill: usize,
    decode_ranks: *const usize,
    n_decode: usize,
    out_handle: *mut *mut SynopPdCoordinatorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let p = require_slice(prefill_ranks, n_prefill, "prefill_ranks")?.to_vec();
        let d = require_slice(decode_ranks, n_decode, "decode_ranks")?.to_vec();
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let max_rank = p.iter().chain(d.iter()).copied().max().unwrap_or(0) + 1;
        let ctxs = build_world_ctxs(max_rank)?;
        let inner = PdDisaggregationCoordinator::new(p, d).map_err(map_dist_err)?;
        *out_slot = Box::into_raw(Box::new(SynopPdCoordinatorHandle { inner, ctxs }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_dist_pd_coordinator_free(handle: *mut SynopPdCoordinatorHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: allocated by `Box::into_raw` in `synop_dist_pd_coordinator_new`.
        unsafe { drop(Box::from_raw(nn.as_ptr())) };
    }
}

#[no_mangle]
pub extern "C" fn synop_dist_pd_transfer_kv_block(
    handle: *const SynopPdCoordinatorHandle,
    request_id: u64,
    src_prefill_rank: usize,
    dst_decode_rank: usize,
    k_src: *const SynopTensorHandle,
    v_src: *const SynopTensorHandle,
    out_k_dst: *mut *mut SynopTensorHandle,
    out_v_dst: *mut *mut SynopTensorHandle,
    out_bytes_transferred: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let k = require_non_null(k_src, "k_src")?;
        let v = require_non_null(v_src, "v_src")?;
        let ok = require_non_null_mut(out_k_dst, "out_k_dst")?;
        let ov = require_non_null_mut(out_v_dst, "out_v_dst")?;
        let ob = require_non_null_mut(out_bytes_transferred, "out_bytes_transferred")?;
        let pkt = h
            .inner
            .transfer_kv_block(&h.ctxs, request_id, src_prefill_rank, dst_decode_rank, k.as_dense(), v.as_dense())
            .map_err(map_dist_err)?;
        *ok = SynopTensorHandle::into_raw(pkt.k_block);
        *ov = SynopTensorHandle::into_raw(pkt.v_block);
        *ob = pkt.bytes_transferred;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_dist_cfg_parallel_new(
    mesh: *const SynopDeviceMeshHandle,
    cfg_dim_name: *const c_char,
    out_handle: *mut *mut SynopCfgParallelHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let m = require_non_null(mesh, "mesh")?;
        let dim = require_cstr(cfg_dim_name, "cfg_dim_name")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctxs = build_world_ctxs(m.inner.world_size())?;
        let inner = CfgParallelExecutor::new(Arc::clone(&m.inner), dim).map_err(map_dist_err)?;
        *out_slot = Box::into_raw(Box::new(SynopCfgParallelHandle { inner, ctxs }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_dist_cfg_parallel_free(handle: *mut SynopCfgParallelHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: allocated by `Box::into_raw` in `synop_dist_cfg_parallel_new`.
        unsafe { drop(Box::from_raw(nn.as_ptr())) };
    }
}

#[no_mangle]
pub extern "C" fn synop_dist_cfg_parallel_combine(
    handle: *const SynopCfgParallelHandle,
    branch_preds: *const *const SynopTensorHandle,
    world_size: usize,
    guidance_scale: f32,
    out_tensors: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ins_ptrs = require_slice(branch_preds, world_size, "branch_preds")?;
        let outs_slots = require_slice_mut(out_tensors, world_size, "out_tensors")?;
        let mut preds = Vec::with_capacity(world_size);
        for &p in ins_ptrs {
            preds.push(require_non_null(p, "branch_preds[i]")?.as_dense().clone());
        }
        let res = h.inner.combine(&h.ctxs, &preds, guidance_scale).map_err(map_dist_err)?;
        for (slot, t) in outs_slots.iter_mut().zip(res.into_iter()) {
            *slot = SynopTensorHandle::into_raw(t);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_dist_hybrid_cp_new(
    mesh: *const SynopDeviceMeshHandle,
    cp_ring_dim: *const c_char,
    cp_ulysses_dim: *const c_char,
    causal: u8,
    out_handle: *mut *mut SynopHybridCpHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let m = require_non_null(mesh, "mesh")?;
        let rd = require_cstr(cp_ring_dim, "cp_ring_dim")?;
        let ud = require_cstr(cp_ulysses_dim, "cp_ulysses_dim")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctxs = build_world_ctxs(m.inner.world_size())?;
        let inner =
            HybridUlyssesRingCp::new(Arc::clone(&m.inner), rd, ud, causal != 0).map_err(map_dist_err)?;
        *out_slot = Box::into_raw(Box::new(SynopHybridCpHandle { inner, ctxs }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_dist_hybrid_cp_free(handle: *mut SynopHybridCpHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: allocated by `Box::into_raw` in `synop_dist_hybrid_cp_new`.
        unsafe { drop(Box::from_raw(nn.as_ptr())) };
    }
}

#[no_mangle]
pub extern "C" fn synop_dist_hybrid_cp_forward(
    handle: *const SynopHybridCpHandle,
    q_chunks: *const *const SynopTensorHandle,
    k_chunks: *const *const SynopTensorHandle,
    v_chunks: *const *const SynopTensorHandle,
    world_size: usize,
    out_tensors: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let q_ptrs = require_slice(q_chunks, world_size, "q_chunks")?;
        let k_ptrs = require_slice(k_chunks, world_size, "k_chunks")?;
        let v_ptrs = require_slice(v_chunks, world_size, "v_chunks")?;
        let out_slots = require_slice_mut(out_tensors, world_size, "out_tensors")?;
        let mut qs = Vec::with_capacity(world_size);
        let mut ks = Vec::with_capacity(world_size);
        let mut vs = Vec::with_capacity(world_size);
        for i in 0..world_size {
            qs.push(require_non_null(q_ptrs[i], "q_chunks[i]")?.as_dense().clone());
            ks.push(require_non_null(k_ptrs[i], "k_chunks[i]")?.as_dense().clone());
            vs.push(require_non_null(v_ptrs[i], "v_chunks[i]")?.as_dense().clone());
        }
        let outs = h.inner.forward(&h.ctxs, &qs, &ks, &vs).map_err(map_dist_err)?;
        for (slot, t) in out_slots.iter_mut().zip(outs.into_iter()) {
            *slot = SynopTensorHandle::into_raw(t);
        }
        Ok(())
    })
}

/// Reshards an RL learner `DTensor` into rollout inference `Placement`s on device.
#[no_mangle]
pub extern "C" fn synop_dist_reshard_learner_to_rollout(
    learner_dtensor: *const SynopDTensorHandle,
    rollout_placements: *const *const SynopPlacementHandle,
    num_placements: usize,
    out_dtensor: *mut *mut SynopDTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        if num_placements == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "synop_dist_reshard_learner_to_rollout requires num_placements > 0".to_owned(),
            ));
        }
        let dt = require_non_null(learner_dtensor, "learner_dtensor")?;
        let p_ptrs = require_slice(rollout_placements, num_placements, "rollout_placements")?;
        let out_slot = require_non_null_mut(out_dtensor, "out_dtensor")?;
        let mut pls: Vec<Placement> = Vec::with_capacity(num_placements);
        for &pp in p_ptrs {
            pls.push(require_non_null(pp, "rollout_placements[i]")?.inner);
        }
        let ctxs = build_world_ctxs(dt.inner.mesh().world_size())?;
        let resharded =
            RolloutLearnerResharder::reshard_learner_to_rollout(&ctxs, &dt.inner, &pls)
                .map_err(map_dist_err)?;
        *out_slot = Box::into_raw(Box::new(SynopDTensorHandle {
            _ctxs: ctxs,
            inner: resharded,
        }));
        Ok(())
    })
}
