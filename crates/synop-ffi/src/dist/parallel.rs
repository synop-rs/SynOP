//! Tensor parallelism, FSDP2/HSDP, and legacy DDP/FSDP C99 ABI.

use core::ffi::c_char;
use core::ptr::NonNull;
use std::sync::Arc;
use synop_dist::{
    fully_shard as rust_fully_shard, CollectiveBackend, ColwiseParallelLinear, CpuOffloadPolicy,
    DdpGroup, FsdpShardedParam, FullyShardConfig, FullyShardedModel, InProcessCollectiveBackend,
    MixedPrecisionPolicy, MlpBlockUnit, ReshardAfterForwardPolicy, RowwiseParallelLinear,
    TensorParallelMlp,
};
use crate::firewall::{
    ffi_guard, require_non_null, require_non_null_mut, require_slice, require_slice_mut,
    SynopStatus, SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG,
};
use crate::SynopTensorHandle;

use super::types::{
    SynopColwiseParallelLinearHandle, SynopDdpGroupHandle, SynopDeviceMeshHandle,
    SynopFullyShardConfigHandle, SynopFullyShardedModelHandle, SynopRowwiseParallelLinearHandle,
    SynopTensorParallelMlpHandle, build_world_ctxs, map_dist_err, require_cstr,
};

// ============================================================================
// 4. Tensor Parallelism (ColwiseParallelLinear, RowwiseParallelLinear, TensorParallelMlp)
// ============================================================================

/// Creates a column-parallel linear layer (`synop_dist::ColwiseParallelLinear::from_full_weight`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_dist_colwise_linear_from_full_weight(
    mesh: *const SynopDeviceMeshHandle,
    tp_dim_name: *const c_char,
    w_full: *const f32,
    w_len: usize,
    out_features: u32,
    in_features: u32,
    sequence_parallel_input: bool,
    out_handle: *mut *mut SynopColwiseParallelLinearHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hm = require_non_null(mesh, "mesh")?;
        let dim = require_cstr(tp_dim_name, "tp_dim_name")?;
        let w = require_slice(w_full, w_len, "w_full")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctxs = build_world_ctxs(hm.inner.world_size())?;
        let inner = ColwiseParallelLinear::from_full_weight(
            Arc::clone(&hm.inner),
            dim,
            &ctxs,
            w,
            out_features as usize,
            in_features as usize,
            sequence_parallel_input,
        )
        .map_err(map_dist_err)?;
        *out_slot = Box::into_raw(Box::new(SynopColwiseParallelLinearHandle { ctxs, inner }));
        Ok(())
    })
}

/// Frees a `SynopColwiseParallelLinearHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_dist_colwise_linear_free(handle: *mut SynopColwiseParallelLinearHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_dist_colwise_linear_from_full_weight`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the local output feature count per TP rank.
#[no_mangle]
pub extern "C" fn synop_dist_colwise_linear_out_features_local(
    handle: *const SynopColwiseParallelLinearHandle,
    out_features: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_features, "out_features")?;
        *out = h.inner.out_features_local() as u32;
        Ok(())
    })
}

/// Executes forward pass on `ColwiseParallelLinear` across `count` rank inputs, writing `count` outputs.
#[no_mangle]
pub extern "C" fn synop_dist_colwise_linear_forward(
    handle: *const SynopColwiseParallelLinearHandle,
    inputs: *const *const SynopTensorHandle,
    count: usize,
    out_tensors: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let in_ptrs = require_slice(inputs, count, "inputs")?;
        let out_slots = require_slice_mut(out_tensors, count, "out_tensors")?;
        let mut ins = Vec::with_capacity(count);
        for (i, &p) in in_ptrs.iter().enumerate() {
            ins.push(require_non_null(p, &format!("inputs[{i}]"))?.as_dense().clone());
        }
        let outs = h.inner.forward(&h.ctxs, &ins).map_err(map_dist_err)?;
        if outs.len() != count {
            return Err((
                SYNOP_ERR_COMPUTE,
                format!("colwise forward produced {} outputs, expected {count}", outs.len()),
            ));
        }
        for (slot, t) in out_slots.iter_mut().zip(outs.into_iter()) {
            *slot = SynopTensorHandle::into_raw(t);
        }
        Ok(())
    })
}

/// Creates a row-parallel linear layer (`synop_dist::RowwiseParallelLinear::from_full_weight`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_dist_rowwise_linear_from_full_weight(
    mesh: *const SynopDeviceMeshHandle,
    tp_dim_name: *const c_char,
    w_full: *const f32,
    w_len: usize,
    out_features: u32,
    in_features: u32,
    sequence_parallel_output: bool,
    out_handle: *mut *mut SynopRowwiseParallelLinearHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hm = require_non_null(mesh, "mesh")?;
        let dim = require_cstr(tp_dim_name, "tp_dim_name")?;
        let w = require_slice(w_full, w_len, "w_full")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctxs = build_world_ctxs(hm.inner.world_size())?;
        let inner = RowwiseParallelLinear::from_full_weight(
            Arc::clone(&hm.inner),
            dim,
            &ctxs,
            w,
            out_features as usize,
            in_features as usize,
            sequence_parallel_output,
        )
        .map_err(map_dist_err)?;
        *out_slot = Box::into_raw(Box::new(SynopRowwiseParallelLinearHandle { ctxs, inner }));
        Ok(())
    })
}

/// Frees a `SynopRowwiseParallelLinearHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_dist_rowwise_linear_free(handle: *mut SynopRowwiseParallelLinearHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_dist_rowwise_linear_from_full_weight`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the local input feature count per TP rank.
#[no_mangle]
pub extern "C" fn synop_dist_rowwise_linear_in_features_local(
    handle: *const SynopRowwiseParallelLinearHandle,
    out_features: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_features, "out_features")?;
        *out = h.inner.in_features_local() as u32;
        Ok(())
    })
}

/// Executes forward pass on `RowwiseParallelLinear` across `count` sharded rank inputs.
#[no_mangle]
pub extern "C" fn synop_dist_rowwise_linear_forward(
    handle: *const SynopRowwiseParallelLinearHandle,
    sharded_inputs: *const *const SynopTensorHandle,
    count: usize,
    out_tensors: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let in_ptrs = require_slice(sharded_inputs, count, "sharded_inputs")?;
        let out_slots = require_slice_mut(out_tensors, count, "out_tensors")?;
        let mut ins = Vec::with_capacity(count);
        for (i, &p) in in_ptrs.iter().enumerate() {
            ins.push(
                require_non_null(p, &format!("sharded_inputs[{i}]"))?
                    .as_dense()
                    .clone(),
            );
        }
        let outs = h.inner.forward(&h.ctxs, &ins).map_err(map_dist_err)?;
        if outs.len() != count {
            return Err((
                SYNOP_ERR_COMPUTE,
                format!("rowwise forward produced {} outputs, expected {count}", outs.len()),
            ));
        }
        for (slot, t) in out_slots.iter_mut().zip(outs.into_iter()) {
            *slot = SynopTensorHandle::into_raw(t);
        }
        Ok(())
    })
}

/// Creates a 2-layer Tensor-Parallel / Sequence-Parallel MLP (`synop_dist::TensorParallelMlp`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_dist_tp_mlp_from_full_weights(
    mesh: *const SynopDeviceMeshHandle,
    tp_dim_name: *const c_char,
    w1_full: *const f32,
    w1_len: usize,
    w2_full: *const f32,
    w2_len: usize,
    hidden_dim: u32,
    ffn_dim: u32,
    sequence_parallel: bool,
    out_handle: *mut *mut SynopTensorParallelMlpHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hm = require_non_null(mesh, "mesh")?;
        let dim = require_cstr(tp_dim_name, "tp_dim_name")?;
        let w1 = require_slice(w1_full, w1_len, "w1_full")?;
        let w2 = require_slice(w2_full, w2_len, "w2_full")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctxs = build_world_ctxs(hm.inner.world_size())?;
        let inner = TensorParallelMlp::from_full_weights(
            Arc::clone(&hm.inner),
            dim,
            &ctxs,
            w1,
            w2,
            hidden_dim as usize,
            ffn_dim as usize,
            sequence_parallel,
        )
        .map_err(map_dist_err)?;
        *out_slot = Box::into_raw(Box::new(SynopTensorParallelMlpHandle { ctxs, inner }));
        Ok(())
    })
}

/// Frees a `SynopTensorParallelMlpHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_dist_tp_mlp_free(handle: *mut SynopTensorParallelMlpHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_dist_tp_mlp_from_full_weights`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Executes forward pass on `TensorParallelMlp` across `count` rank inputs.
#[no_mangle]
pub extern "C" fn synop_dist_tp_mlp_forward(
    handle: *const SynopTensorParallelMlpHandle,
    inputs: *const *const SynopTensorHandle,
    count: usize,
    out_tensors: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let in_ptrs = require_slice(inputs, count, "inputs")?;
        let out_slots = require_slice_mut(out_tensors, count, "out_tensors")?;
        let mut ins = Vec::with_capacity(count);
        for (i, &p) in in_ptrs.iter().enumerate() {
            ins.push(require_non_null(p, &format!("inputs[{i}]"))?.as_dense().clone());
        }
        let outs = h.inner.forward(&h.ctxs, &ins).map_err(map_dist_err)?;
        if outs.len() != count {
            return Err((
                SYNOP_ERR_COMPUTE,
                format!("tp_mlp forward produced {} outputs, expected {count}", outs.len()),
            ));
        }
        for (slot, t) in out_slots.iter_mut().zip(outs.into_iter()) {
            *slot = SynopTensorHandle::into_raw(t);
        }
        Ok(())
    })
}

// ============================================================================
// 5. FSDP2 / 2D HSDP (`FullyShardConfig`, `FullyShardedModel`)
// ============================================================================

/// Creates a `synop_dist::FullyShardConfig` handle.
#[no_mangle]
pub extern "C" fn synop_dist_fully_shard_config_new(
    reshard_after_forward: bool,
    cpu_offload: bool,
    coalesce_all_gather: bool,
    coalesce_reduce_scatter: bool,
    prefetch_depth: u32,
    out_handle: *mut *mut SynopFullyShardConfigHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let cfg = FullyShardConfig {
            mp_policy: MixedPrecisionPolicy::default(),
            reshard_after_forward: if reshard_after_forward {
                ReshardAfterForwardPolicy::Always
            } else {
                ReshardAfterForwardPolicy::Never
            },
            offload_policy: if cpu_offload {
                CpuOffloadPolicy::CpuPinned { pin_memory: true }
            } else {
                CpuOffloadPolicy::Disabled
            },
            coalesce_all_gather,
            coalesce_reduce_scatter,
            prefetch_depth: prefetch_depth as usize,
        };
        *out_slot = Box::into_raw(Box::new(SynopFullyShardConfigHandle { inner: cfg }));
        Ok(())
    })
}

/// Frees a `SynopFullyShardConfigHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_dist_fully_shard_config_free(handle: *mut SynopFullyShardConfigHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_dist_fully_shard_config_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Creates a root `synop_dist::FullyShardedModel` container over `mesh` with `root_cfg`.
#[no_mangle]
pub extern "C" fn synop_dist_fully_sharded_model_new(
    mesh: *const SynopDeviceMeshHandle,
    root_cfg: *const SynopFullyShardConfigHandle,
    out_handle: *mut *mut SynopFullyShardedModelHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hm = require_non_null(mesh, "mesh")?;
        let hc = require_non_null(root_cfg, "root_cfg")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctxs = build_world_ctxs(hm.inner.world_size())?;
        let inner =
            FullyShardedModel::new(Arc::clone(&hm.inner), hc.inner).map_err(map_dist_err)?;
        *out_slot = Box::into_raw(Box::new(SynopFullyShardedModelHandle { ctxs, inner }));
        Ok(())
    })
}

/// Frees a `SynopFullyShardedModelHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_dist_fully_sharded_model_free(handle: *mut SynopFullyShardedModelHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_dist_fully_sharded_model_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Shards an `MlpBlockUnit` into `model` via `synop_dist::fully_shard`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_dist_fully_sharded_model_shard_mlp_unit(
    handle: *mut SynopFullyShardedModelHandle,
    name_cstr: *const c_char,
    hidden_dim: u32,
    ffn_dim: u32,
    w1_init: *const f32,
    w1_len: usize,
    w2_init: *const f32,
    w2_len: usize,
    cfg: *const SynopFullyShardConfigHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let name = require_cstr(name_cstr, "name_cstr")?;
        let w1 = require_slice(w1_init, w1_len, "w1_init")?;
        let w2 = require_slice(w2_init, w2_len, "w2_init")?;
        let hc = require_non_null(cfg, "cfg")?;
        let unit = MlpBlockUnit::new(
            name.to_string(),
            hidden_dim as usize,
            ffn_dim as usize,
            w1.to_vec(),
            w2.to_vec(),
        )
        .map_err(map_dist_err)?;
        rust_fully_shard(&mut h.inner, &h.ctxs, unit, hc.inner).map_err(map_dist_err)
    })
}

/// Queries the number of sharded units registered in `FullyShardedModel`.
#[no_mangle]
pub extern "C" fn synop_dist_fully_sharded_model_num_units(
    handle: *const SynopFullyShardedModelHandle,
    out_units: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_units, "out_units")?;
        *out = h.inner.num_units() as u32;
        Ok(())
    })
}

/// Queries whether the model is configured on a 2D HSDP (`[replicate, shard]`) mesh.
#[no_mangle]
pub extern "C" fn synop_dist_fully_sharded_model_is_hsdp_2d(
    handle: *const SynopFullyShardedModelHandle,
    out_is_hsdp: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_is_hsdp, "out_is_hsdp")?;
        *out = h.inner.is_hsdp_2d();
        Ok(())
    })
}

// ============================================================================
// 6. Legacy 1D DDP & FSDP (`DdpGroup`, `FsdpShardedParam`)
// ============================================================================

/// Creates a 1D `synop_dist::DdpGroup` with `world_size` in-process ranks.
#[no_mangle]
pub extern "C" fn synop_dist_ddp_group_new(
    world_size: u32,
    out_handle: *mut *mut SynopDdpGroupHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let w = world_size as usize;
        let ctxs = build_world_ctxs(w)?;
        let backend: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(w);
        let inner = DdpGroup::new(ctxs, backend).map_err(map_dist_err)?;
        *out_slot = Box::into_raw(Box::new(SynopDdpGroupHandle { inner }));
        Ok(())
    })
}

/// Frees a `SynopDdpGroupHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_dist_ddp_group_free(handle: *mut SynopDdpGroupHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_dist_ddp_group_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Synchronizes (AllReduce-averages) one gradient tensor per rank across `handle`,
/// writing `count` newly owned `SynopTensorHandle`s to `out_synced[0..count]`.
#[no_mangle]
pub extern "C" fn synop_dist_ddp_group_sync_gradients(
    handle: *const SynopDdpGroupHandle,
    per_rank_grads: *const *const SynopTensorHandle,
    count: usize,
    out_synced: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let in_ptrs = require_slice(per_rank_grads, count, "per_rank_grads")?;
        let out_slots = require_slice_mut(out_synced, count, "out_synced")?;
        let mut buckets = Vec::with_capacity(count);
        for (i, &p) in in_ptrs.iter().enumerate() {
            let ht = require_non_null(p, &format!("per_rank_grads[{i}]"))?;
            buckets.push(vec![ht.as_dense().clone()]);
        }
        h.inner.sync_gradients(&mut buckets).map_err(map_dist_err)?;
        for (slot, mut bucket) in out_slots.iter_mut().zip(buckets.into_iter()) {
            *slot = SynopTensorHandle::into_raw(bucket.remove(0));
        }
        Ok(())
    })
}

/// Shards an F32 parameter across `world_size` ranks (`FsdpShardedParam`) and runs `all_gather_full`,
/// writing `world_size` newly owned full `SynopTensorHandle`s to `out_gathered[0..out_cap]`.
#[no_mangle]
pub extern "C" fn synop_dist_fsdp_shard_all_gather(
    world_size: u32,
    full_dims: *const i64,
    rank: usize,
    init_data: *const f32,
    data_len: usize,
    out_gathered: *mut *mut SynopTensorHandle,
    out_cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let w = world_size as usize;
        if w == 0 {
            return Err((SYNOP_ERR_INVALID_ARG, "world_size must be >= 1".to_string()));
        }
        let dims = require_slice(full_dims, rank, "full_dims")?;
        let data = require_slice(init_data, data_len, "init_data")?;
        let out_slots = require_slice_mut(out_gathered, out_cap, "out_gathered")?;
        if out_cap < w {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_gathered capacity {out_cap} < world_size {w}"),
            ));
        }
        let ctxs = build_world_ctxs(w)?;
        let backend: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(w);
        let sp = FsdpShardedParam::from_f32_slice(&ctxs, dims, data).map_err(map_dist_err)?;
        let full = sp.all_gather_full(&ctxs, backend.as_ref()).map_err(map_dist_err)?;
        for (slot, t) in out_slots.iter_mut().zip(full.into_iter()) {
            *slot = SynopTensorHandle::into_raw(t);
        }
        Ok(())
    })
}
