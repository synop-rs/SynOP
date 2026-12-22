//! N-D `DeviceMesh`, `Placement`, and `DTensor` C99 ABI.

use core::ffi::c_char;
use core::ptr::NonNull;
use std::sync::Arc;
use synop_compute::ComputeContext;
use synop_dist::{
    distribute_tensor as rust_distribute_tensor, init_device_mesh as rust_init_device_mesh,
    InProcessCollectiveBackend, Placement,
};
use crate::firewall::{
    ffi_guard, require_non_null, require_non_null_mut, require_slice, require_slice_mut,
    SynopStatus, SYNOP_ERR_INVALID_ARG,
};
use crate::SynopTensorHandle;

use super::types::{
    SYNOP_PLACEMENT_PARTIAL, SYNOP_PLACEMENT_REPLICATE, SYNOP_PLACEMENT_SHARD, SynopDTensorHandle,
    SynopDeviceMeshHandle, SynopPlacementHandle, build_world_ctxs, map_dist_err, optional_cstr,
    parse_reduce_op, require_cstr,
};

// ============================================================================
// 1. N-D DeviceMesh
// ============================================================================

/// Initializes an in-process N-D `DeviceMesh` (`synop_dist::init_device_mesh`).
#[no_mangle]
pub extern "C" fn synop_dist_device_mesh_new(
    mesh_shape: *const u32,
    dim_names: *const *const c_char,
    ndim: usize,
    out_handle: *mut *mut SynopDeviceMeshHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if ndim == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "DeviceMesh requires ndim >= 1".to_string(),
            ));
        }
        let shape_u32 = require_slice(mesh_shape, ndim, "mesh_shape")?;
        let name_ptrs = require_slice(dim_names, ndim, "dim_names")?;

        let mut shape = Vec::with_capacity(ndim);
        let mut world_size = 1usize;
        for &d in shape_u32 {
            if d == 0 {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    "DeviceMesh dimension size must be >= 1".to_string(),
                ));
            }
            let du = d as usize;
            world_size = world_size.checked_mul(du).ok_or_else(|| {
                (SYNOP_ERR_INVALID_ARG, "DeviceMesh world_size overflow".to_string())
            })?;
            shape.push(du);
        }

        let mut names = Vec::with_capacity(ndim);
        for (i, &p) in name_ptrs.iter().enumerate() {
            names.push(require_cstr(p, &format!("dim_names[{i}]"))?);
        }

        let mut ctxs = Vec::with_capacity(world_size);
        for _ in 0..world_size {
            ctxs.push(ComputeContext::cpu(1).map_err(map_dist_err)?);
        }
        let backend = InProcessCollectiveBackend::new(world_size);
        let mesh = rust_init_device_mesh(&ctxs, &shape, &names, backend).map_err(map_dist_err)?;
        *out_slot = Box::into_raw(Box::new(SynopDeviceMeshHandle { inner: mesh }));
        Ok(())
    })
}

/// Frees a `SynopDeviceMeshHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_dist_device_mesh_free(handle: *mut SynopDeviceMeshHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_dist_device_mesh_new` and is freed at most once.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the number of mesh dimensions (`ndim`).
#[no_mangle]
pub extern "C" fn synop_dist_device_mesh_ndim(
    handle: *const SynopDeviceMeshHandle,
    out_ndim: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_ndim, "out_ndim")?;
        *out = h.inner.ndim() as u32;
        Ok(())
    })
}

/// Queries total world size (`prod(mesh_shape)`).
#[no_mangle]
pub extern "C" fn synop_dist_device_mesh_world_size(
    handle: *const SynopDeviceMeshHandle,
    out_world_size: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_world_size, "out_world_size")?;
        *out = h.inner.world_size() as u32;
        Ok(())
    })
}

/// Queries the size of a named mesh dimension.
#[no_mangle]
pub extern "C" fn synop_dist_device_mesh_dim_size(
    handle: *const SynopDeviceMeshHandle,
    dim_name: *const c_char,
    out_size: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let name = require_cstr(dim_name, "dim_name")?;
        let out = require_non_null_mut(out_size, "out_size")?;
        *out = h.inner.dim_size(name).map_err(map_dist_err)? as u32;
        Ok(())
    })
}

/// Writes the N-D coordinate of `global_rank` into `out_coords[0..cap]`.
/// Supports two-phase sizing when `out_coords == NULL && cap == 0` (writes `ndim` to `out_len`).
#[no_mangle]
pub extern "C" fn synop_dist_device_mesh_coord_of(
    handle: *const SynopDeviceMeshHandle,
    global_rank: u32,
    out_coords: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let coords = h.inner.coord_of(global_rank as usize).map_err(map_dist_err)?;
        if let Some(ol) = NonNull::new(out_len) {
            // SAFETY: `ol` is non-null and writable per C API contract.
            unsafe {
                *ol.as_ptr() = coords.len();
            }
        }
        if out_coords.is_null() && cap == 0 {
            return Ok(());
        }
        let dst = require_slice_mut(out_coords, cap, "out_coords")?;
        if cap < coords.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_coords capacity {cap} < ndim {}", coords.len()),
            ));
        }
        for (dst_slot, &c) in dst.iter_mut().zip(coords.iter()) {
            *dst_slot = c as u32;
        }
        Ok(())
    })
}

/// Converts an N-D mesh coordinate tuple to its global rank.
#[no_mangle]
pub extern "C" fn synop_dist_device_mesh_global_rank_at(
    handle: *const SynopDeviceMeshHandle,
    coords: *const u32,
    ndim: usize,
    out_rank: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let cs_u32 = require_slice(coords, ndim, "coords")?;
        let out = require_non_null_mut(out_rank, "out_rank")?;
        let cs: Vec<usize> = cs_u32.iter().map(|&c| c as usize).collect();
        *out = h.inner.global_rank_at(&cs).map_err(map_dist_err)? as u32;
        Ok(())
    })
}

/// Writes the flattened row-major rank subgroups along axis `dim_name` into `out_flat_ranks[0..cap]`.
/// Each of the `out_num_groups` groups has length `out_group_size`.
/// Supports two-phase sizing when `out_flat_ranks == NULL && cap == 0`.
#[no_mangle]
pub extern "C" fn synop_dist_device_mesh_axis_group_ranks(
    handle: *const SynopDeviceMeshHandle,
    dim_name: *const c_char,
    out_flat_ranks: *mut u32,
    cap: usize,
    out_num_groups: *mut usize,
    out_group_size: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let name = require_cstr(dim_name, "dim_name")?;
        let groups = h.inner.axis_groups_named(name).map_err(map_dist_err)?;
        let num_groups = groups.len();
        let group_size = groups.first().map_or(0, |g| g.global_ranks.len());
        let total = num_groups * group_size;

        if let Some(ong) = NonNull::new(out_num_groups) {
            // SAFETY: `ong` is non-null and writable per C API contract.
            unsafe {
                *ong.as_ptr() = num_groups;
            }
        }
        if let Some(ogs) = NonNull::new(out_group_size) {
            // SAFETY: `ogs` is non-null and writable per C API contract.
            unsafe {
                *ogs.as_ptr() = group_size;
            }
        }
        if out_flat_ranks.is_null() && cap == 0 {
            return Ok(());
        }
        let dst = require_slice_mut(out_flat_ranks, cap, "out_flat_ranks")?;
        if cap < total {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_flat_ranks capacity {cap} < total ranks {total}"),
            ));
        }
        let mut cursor = 0usize;
        for g in groups {
            for &r in &g.global_ranks {
                dst[cursor] = r as u32;
                cursor += 1;
            }
        }
        Ok(())
    })
}

// ============================================================================
// 2. Placement
// ============================================================================

/// Creates a `Placement::Shard(dim)` handle.
#[no_mangle]
pub extern "C" fn synop_dist_placement_shard(
    dim: u32,
    out_handle: *mut *mut SynopPlacementHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopPlacementHandle {
            inner: Placement::Shard(dim as usize),
        }));
        Ok(())
    })
}

/// Creates a `Placement::Replicate` handle.
#[no_mangle]
pub extern "C" fn synop_dist_placement_replicate(
    out_handle: *mut *mut SynopPlacementHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopPlacementHandle {
            inner: Placement::Replicate,
        }));
        Ok(())
    })
}

/// Creates a `Placement::Partial(reduce_op)` handle (`reduce_op_cstr == NULL` defaults to `"sum"`).
#[no_mangle]
pub extern "C" fn synop_dist_placement_partial(
    reduce_op_cstr: *const c_char,
    out_handle: *mut *mut SynopPlacementHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let op_name = optional_cstr(reduce_op_cstr, "reduce_op_cstr")?.unwrap_or("sum");
        let op = parse_reduce_op(op_name)?;
        *out_slot = Box::into_raw(Box::new(SynopPlacementHandle {
            inner: Placement::Partial(op),
        }));
        Ok(())
    })
}

/// Frees a `SynopPlacementHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_dist_placement_free(handle: *mut SynopPlacementHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_dist_placement_*` and is freed at most once.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the placement kind (`SYNOP_PLACEMENT_SHARD=0`, `REPLICATE=1`, `PARTIAL=2`).
#[no_mangle]
pub extern "C" fn synop_dist_placement_kind(
    handle: *const SynopPlacementHandle,
    out_kind: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_kind, "out_kind")?;
        *out = match h.inner {
            Placement::Shard(_) => SYNOP_PLACEMENT_SHARD,
            Placement::Replicate => SYNOP_PLACEMENT_REPLICATE,
            Placement::Partial(_) => SYNOP_PLACEMENT_PARTIAL,
        };
        Ok(())
    })
}

/// Queries the shard dimension if `handle` is `Placement::Shard(dim)`.
/// Sets `*out_is_shard = true` and `*out_dim = dim` when sharded; otherwise `*out_is_shard = false`, `*out_dim = 0`.
#[no_mangle]
pub extern "C" fn synop_dist_placement_shard_dim(
    handle: *const SynopPlacementHandle,
    out_dim: *mut u32,
    out_is_shard: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_d = require_non_null_mut(out_dim, "out_dim")?;
        let out_flag = require_non_null_mut(out_is_shard, "out_is_shard")?;
        match h.inner {
            Placement::Shard(d) => {
                *out_d = d as u32;
                *out_flag = true;
            }
            _ => {
                *out_d = 0;
                *out_flag = false;
            }
        }
        Ok(())
    })
}

// ============================================================================
// 3. DTensor
// ============================================================================

/// Distributes a global `SynopTensorHandle` across `mesh` according to `placements[0..num_placements]`.
#[no_mangle]
pub extern "C" fn synop_dist_distribute_dtensor(
    mesh: *const SynopDeviceMeshHandle,
    global_tensor: *const SynopTensorHandle,
    placements: *const *const SynopPlacementHandle,
    num_placements: usize,
    out_handle: *mut *mut SynopDTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hm = require_non_null(mesh, "mesh")?;
        let ht = require_non_null(global_tensor, "global_tensor")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let p_ptrs = require_slice(placements, num_placements, "placements")?;

        let mut ps = Vec::with_capacity(num_placements);
        for (i, &p) in p_ptrs.iter().enumerate() {
            let hp = require_non_null(p, &format!("placements[{i}]"))?;
            ps.push(hp.inner);
        }

        let ctxs = build_world_ctxs(hm.inner.world_size())?;
        let dt = rust_distribute_tensor(Arc::clone(&hm.inner), &ctxs, ht.as_dense(), &ps)
            .map_err(map_dist_err)?;
        *out_slot = Box::into_raw(Box::new(SynopDTensorHandle {
            _ctxs: ctxs,
            inner: dt,
        }));
        Ok(())
    })
}

/// Frees a `SynopDTensorHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_dist_dtensor_free(handle: *mut SynopDTensorHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_dist_distribute_dtensor` and is freed at most once.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the local shard byte footprint per rank.
#[no_mangle]
pub extern "C" fn synop_dist_dtensor_local_bytes_per_rank(
    handle: *const SynopDTensorHandle,
    out_bytes: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_bytes, "out_bytes")?;
        *out = h.inner.local_bytes_per_rank() as u64;
        Ok(())
    })
}

/// Queries the number of per-rank local shards owned by this `DTensor`.
#[no_mangle]
pub extern "C" fn synop_dist_dtensor_shard_count(
    handle: *const SynopDTensorHandle,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.local_shards().len();
        Ok(())
    })
}

/// Clones the local shard at `rank_idx` into a newly owned `SynopTensorHandle`.
#[no_mangle]
pub extern "C" fn synop_dist_dtensor_local_shard_at(
    handle: *const SynopDTensorHandle,
    rank_idx: usize,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        let shard = h.inner.local_shards().get(rank_idx).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "DTensor shard index {rank_idx} out of bounds (count={})",
                    h.inner.local_shards().len()
                ),
            )
        })?;
        *out_slot = SynopTensorHandle::into_raw(shard.clone());
        Ok(())
    })
}
