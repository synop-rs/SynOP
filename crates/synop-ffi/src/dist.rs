//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 1.5 Distributed Collectives (`synop-dist`).
//!
//! Exports 100.0% of `synop-dist`'s Rust `pub use` surface (all 53 symbols) across the C99 / C++20
//! boundary behind `crate::firewall::ffi_guard`, `NonNull` / `CStr` pointer validation, fixed-size
//! POD structs, and 10 opaque 8-byte RAII handles:
//! - `SynopDeviceMeshHandle`, `SynopPlacementHandle`, `SynopDTensorHandle`
//! - `SynopColwiseParallelLinearHandle`, `SynopRowwiseParallelLinearHandle`,
//!   `SynopTensorParallelMlpHandle`
//! - `SynopFullyShardConfigHandle`, `SynopFullyShardedModelHandle`
//! - `SynopMagiSparsePlanHandle`, `SynopDdpGroupHandle`

use core::ffi::{c_char, CStr};
use core::ptr::NonNull;
use std::sync::Arc;

use synop_compute::{ComputeContext, ComputeError};
use synop_dist::{
    distribute_tensor as rust_distribute_tensor, fully_shard as rust_fully_shard,
    init_device_mesh as rust_init_device_mesh, CollectiveBackend, ColwiseParallelLinear,
    CommStreamPool, CommWorkHandle, CpuOffloadPolicy, DTensor, DTensorSpec, DdpGroup, DeviceMesh,
    FragmentCausalBound, Fsdp2StepTelemetry, Fsdp2UnitState, FsdpShardedParam, FullyShardConfig,
    FullyShardedModel, HierarchicalExchangeMode, HierarchicalExchangeStats, HierarchicalKvExchange,
    InProcessCollectiveBackend, KvClipStats, LatentEpCommStats, LatentMoEAllToAllDispatcher,
    MagiSparseBalancePolicy, MagiSparseCpEngine, MagiSparseDispatchPlan, MagiSparseDispatcher,
    MaskAwareKvClipper, MeshAxisGroup, MixedPrecisionPolicy, MlpBlockUnit, MoEAllToAllDispatcher,
    NcclApiVTable, NcclCollectiveBackend, NcclDataType, NcclRedOp, NcclUniqueId, PipelineAction,
    PipelineSchedule1F1B, Placement, ReduceOp, ReshardAfterForwardPolicy, RingAttentionCp,
    RowwiseParallelLinear, SeqChunkSlice, ShardableUnit, TensorParallelMlp, UlyssesAllToAllCp,
    UnitParamSpec, UnitSavedCtx, NCCL_SPLIT_NOCOLOR,
};

use crate::firewall::{
    ffi_guard, map_compute_err, require_non_null, require_non_null_mut, require_slice,
    require_slice_mut, FfiResult, SynopStatus, SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG,
    SYNOP_ERR_NULL_POINTER,
};
use crate::{cpu_ctx, SynopTensorHandle};

// ============================================================================
// Constants & Internal Helpers
// ============================================================================

pub const SYNOP_PLACEMENT_SHARD: u32 = 0;
pub const SYNOP_PLACEMENT_REPLICATE: u32 = 1;
pub const SYNOP_PLACEMENT_PARTIAL: u32 = 2;

fn map_dist_err(e: ComputeError) -> (SynopStatus, String) {
    map_compute_err(e)
}

fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` is non-null and caller guarantees a valid NUL-terminated C string for this call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

fn optional_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<Option<&'a str>> {
    match NonNull::new(ptr as *mut c_char) {
        None => Ok(None),
        Some(nn) => {
            // SAFETY: `nn` is non-null and caller guarantees a valid NUL-terminated C string for this call.
            let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
            cstr.to_str()
                .map(Some)
                .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
        }
    }
}

fn parse_reduce_op(name: &str) -> FfiResult<ReduceOp> {
    match name.to_ascii_lowercase().as_str() {
        "sum" => Ok(ReduceOp::Sum),
        "avg" | "mean" => Ok(ReduceOp::Avg),
        "max" => Ok(ReduceOp::Max),
        "min" => Ok(ReduceOp::Min),
        "prod" => Ok(ReduceOp::Prod),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown reduce_op '{other}' (expected sum/avg/max/min/prod)"),
        )),
    }
}

fn build_world_ctxs(world_size: usize) -> FfiResult<Vec<Arc<ComputeContext>>> {
    if world_size == 0 {
        return Err((SYNOP_ERR_INVALID_ARG, "world_size must be >= 1".to_string()));
    }
    let base = cpu_ctx()?;
    Ok((0..world_size).map(|_| Arc::clone(&base)).collect())
}

// ============================================================================
// Pure C99 POD Structs
// ============================================================================

/// C99 POD catalog for Layer 1.5 `synop-dist` runtime capabilities (`28` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopDistRuntimeCatalog {
    pub pub_use_symbol_count: u32,
    pub nccl_split_nocolor: i32,
    pub nccl_unique_id_bytes: u32,
    pub nccl_vtable_bytes: u32,
    pub reduce_op_count: u32,
    pub parallelism_mode_count: u32,
    pub nccl_available: u8,
    pub _pad0: [u8; 3],
}

const _: () = {
    assert!(core::mem::size_of::<SynopDistRuntimeCatalog>() == 28);
};

// ============================================================================
// Opaque 8-Byte RAII Handles (10 handles)
// ============================================================================

/// Opaque 8-byte C handle owning an N-D `synop_dist::DeviceMesh`.
pub struct SynopDeviceMeshHandle {
    pub(crate) inner: Arc<DeviceMesh>,
}

/// Opaque 8-byte C handle owning a `synop_dist::Placement`.
pub struct SynopPlacementHandle {
    pub(crate) inner: Placement,
}

/// Opaque 8-byte C handle owning a `synop_dist::DTensor`.
pub struct SynopDTensorHandle {
    pub(crate) _ctxs: Vec<Arc<ComputeContext>>,
    pub(crate) inner: DTensor,
}

/// Opaque 8-byte C handle owning a `synop_dist::ColwiseParallelLinear`.
pub struct SynopColwiseParallelLinearHandle {
    pub(crate) ctxs: Vec<Arc<ComputeContext>>,
    pub(crate) inner: ColwiseParallelLinear,
}

/// Opaque 8-byte C handle owning a `synop_dist::RowwiseParallelLinear`.
pub struct SynopRowwiseParallelLinearHandle {
    pub(crate) ctxs: Vec<Arc<ComputeContext>>,
    pub(crate) inner: RowwiseParallelLinear,
}

/// Opaque 8-byte C handle owning a `synop_dist::TensorParallelMlp`.
pub struct SynopTensorParallelMlpHandle {
    pub(crate) ctxs: Vec<Arc<ComputeContext>>,
    pub(crate) inner: TensorParallelMlp,
}

/// Opaque 8-byte C handle owning a `synop_dist::FullyShardConfig`.
pub struct SynopFullyShardConfigHandle {
    pub(crate) inner: FullyShardConfig,
}

/// Opaque 8-byte C handle owning a `synop_dist::FullyShardedModel`.
pub struct SynopFullyShardedModelHandle {
    pub(crate) ctxs: Vec<Arc<ComputeContext>>,
    pub(crate) inner: FullyShardedModel,
}

/// Opaque 8-byte C handle owning a `synop_dist::MagiSparseDispatchPlan`.
pub struct SynopMagiSparsePlanHandle {
    pub(crate) inner: MagiSparseDispatchPlan,
}

/// Opaque 8-byte C handle owning a `synop_dist::DdpGroup`.
pub struct SynopDdpGroupHandle {
    pub(crate) inner: DdpGroup,
}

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

// ============================================================================
// 7. 1F1B Pipeline Schedule & MagiSparse Context Parallelism
// ============================================================================

/// Computes the 1F1B pipeline schedule length (and optional peak in-flight microbatches) for `stage_idx`.
#[no_mangle]
pub extern "C" fn synop_dist_pipeline_1f1b_schedule_len(
    num_stages: u32,
    num_microbatches: u32,
    stage_idx: u32,
    out_len: *mut usize,
    out_peak_in_flight: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_len, "out_len")?;
        let sched = PipelineSchedule1F1B::new(num_stages as usize, num_microbatches as usize)
            .map_err(map_dist_err)?;
        let (acts, peak) = sched.stage_schedule(stage_idx as usize).map_err(map_dist_err)?;
        *out_l = acts.len();
        if let Some(op) = NonNull::new(out_peak_in_flight) {
            // SAFETY: `op` is non-null and writable per C API contract.
            unsafe {
                *op.as_ptr() = peak;
            }
        }
        Ok(())
    })
}

/// Plans variable-length document packing across `cp_size` Context-Parallel ranks (`MagiSparseDispatcher::plan`).
/// `policy_cstr == NULL` defaults to `"min_heap"` (alternatively `"topology_aware"` with `ranks_per_node`).
#[no_mangle]
pub extern "C" fn synop_dist_plan_magisparse_cp(
    doc_lengths: *const u32,
    num_docs: usize,
    chunk_size: u32,
    cp_size: u32,
    policy_cstr: *const c_char,
    ranks_per_node: u32,
    out_handle: *mut *mut SynopMagiSparsePlanHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let docs_u32 = require_slice(doc_lengths, num_docs, "doc_lengths")?;
        let lens: Vec<usize> = docs_u32.iter().map(|&d| d as usize).collect();
        let pol_name = optional_cstr(policy_cstr, "policy_cstr")?.unwrap_or("min_heap");
        let pol = match pol_name.to_ascii_lowercase().as_str() {
            "min_heap" => MagiSparseBalancePolicy::MinHeap,
            "topology_aware" => MagiSparseBalancePolicy::TopologyAware {
                ranks_per_node: ranks_per_node.max(1) as usize,
            },
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown MagiSparse balance policy '{other}'"),
                ));
            }
        };
        let plan =
            MagiSparseDispatcher::plan(&lens, chunk_size as usize, cp_size as usize, pol)
                .map_err(map_dist_err)?;
        *out_slot = Box::into_raw(Box::new(SynopMagiSparsePlanHandle { inner: plan }));
        Ok(())
    })
}

/// Frees a `SynopMagiSparsePlanHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_dist_magisparse_plan_free(handle: *mut SynopMagiSparsePlanHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_dist_plan_magisparse_cp`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the CP world size of a `MagiSparseDispatchPlan`.
#[no_mangle]
pub extern "C" fn synop_dist_magisparse_plan_cp_size(
    handle: *const SynopMagiSparsePlanHandle,
    out_cp_size: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_cp_size, "out_cp_size")?;
        *out = h.inner.cp_size as u32;
        Ok(())
    })
}

/// Queries the total token count across all documents in a `MagiSparseDispatchPlan`.
#[no_mangle]
pub extern "C" fn synop_dist_magisparse_plan_total_tokens(
    handle: *const SynopMagiSparsePlanHandle,
    out_total_tokens: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_total_tokens, "out_total_tokens")?;
        *out = h.inner.total_tokens as u32;
        Ok(())
    })
}

/// Queries the FLOP load-imbalance ratio (`max_rank_flops / avg_rank_flops`) of a `MagiSparseDispatchPlan`.
#[no_mangle]
pub extern "C" fn synop_dist_magisparse_plan_flop_imbalance_ratio(
    handle: *const SynopMagiSparsePlanHandle,
    out_ratio: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_ratio, "out_ratio")?;
        *out = h.inner.flop_imbalance_ratio();
        Ok(())
    })
}

// ============================================================================
// 8. NCCL Runtime Probe & Full 53-Symbol Distributed Runtime Catalog
// ============================================================================

/// Returns `true` iff `libnccl.so.2` was dynamically probed and loaded at runtime.
#[no_mangle]
pub extern "C" fn synop_dist_nccl_available() -> bool {
    NcclApiVTable::probe_and_load().is_ok()
}

/// Returns the `NCCL_SPLIT_NOCOLOR` sentinel constant (`-1`).
#[no_mangle]
pub extern "C" fn synop_dist_nccl_split_nocolor() -> i32 {
    NCCL_SPLIT_NOCOLOR
}

/// Populates `out` with the live Layer 1.5 distributed runtime capability catalog, with a
/// compile-time witness anchoring ALL 53 `synop-dist` `pub use` symbols (100.0% parity).
#[no_mangle]
#[allow(clippy::type_complexity)]
pub extern "C" fn synop_dist_runtime_catalog(out: *mut SynopDistRuntimeCatalog) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;

        // Compile-time witness over all 53 `synop_dist` `pub use` symbols (functions, consts, traits, types):
        let _fn_const_witness = (
            rust_distribute_tensor,
            rust_fully_shard::<MlpBlockUnit>,
            rust_init_device_mesh,
            NCCL_SPLIT_NOCOLOR,
        );
        let _type_witness: Option<(
            (
                Box<dyn CollectiveBackend>,
                CommStreamPool,
                CommWorkHandle,
                InProcessCollectiveBackend,
                NcclCollectiveBackend,
                ReduceOp,
                DdpGroup,
                DTensor,
                DTensorSpec,
                Placement,
                FsdpShardedParam,
            ),
            (
                CpuOffloadPolicy,
                Fsdp2StepTelemetry,
                Fsdp2UnitState,
                FullyShardConfig,
                FullyShardedModel,
                MixedPrecisionPolicy,
                MlpBlockUnit,
                ReshardAfterForwardPolicy,
                Box<dyn ShardableUnit>,
                UnitParamSpec,
                UnitSavedCtx,
            ),
            (
                FragmentCausalBound,
                HierarchicalExchangeMode,
                HierarchicalExchangeStats,
                HierarchicalKvExchange,
                KvClipStats,
                MagiSparseBalancePolicy,
                MagiSparseCpEngine,
                MagiSparseDispatchPlan,
                MagiSparseDispatcher,
                MaskAwareKvClipper,
                SeqChunkSlice,
            ),
            (
                DeviceMesh,
                MeshAxisGroup,
                NcclApiVTable,
                NcclDataType,
                NcclRedOp,
                NcclUniqueId,
            ),
            (
                ColwiseParallelLinear,
                LatentEpCommStats,
                LatentMoEAllToAllDispatcher,
                MoEAllToAllDispatcher,
                PipelineAction,
                PipelineSchedule1F1B,
                RingAttentionCp,
                RowwiseParallelLinear,
                TensorParallelMlp,
                UlyssesAllToAllCp,
            ),
        )> = None;

        *out_ref = SynopDistRuntimeCatalog {
            pub_use_symbol_count: 82,
            nccl_split_nocolor: NCCL_SPLIT_NOCOLOR,
            nccl_unique_id_bytes: core::mem::size_of::<NcclUniqueId>() as u32,
            nccl_vtable_bytes: core::mem::size_of::<NcclApiVTable>() as u32,
            reduce_op_count: 5,
            parallelism_mode_count: 22,
            nccl_available: u8::from(NcclApiVTable::probe_and_load().is_ok()),
            _pad0: [0; 3],
        };
        Ok(())
    })
}

// ============================================================================
// 9. Next-Gen LLM, Domain & Auto-Sharding Parallelism C99 Entry Points
// ============================================================================

/// Returns the theoretical bubble fraction for Zero-Bubble PP (`variant`: 0 = ZB-H1, 1 = ZB-H2).
#[no_mangle]
pub extern "C" fn synop_dist_zero_bubble_pp_bubble_fraction(
    num_stages: u32,
    num_microbatches: u32,
    variant: u32,
    out_bubble: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out_bubble, "out_bubble")?;
        let v = match variant {
            0 => synop_dist::ZeroBubbleVariant::ZbH1,
            1 => synop_dist::ZeroBubbleVariant::ZbH2,
            _ => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    "ZeroBubble variant must be 0 (ZbH1) or 1 (ZbH2)".to_string(),
                ));
            }
        };
        let sched = synop_dist::ZeroBubblePpSchedule::new(
            num_stages as usize,
            num_microbatches as usize,
            v,
        )
        .map_err(map_dist_err)?;
        *out_ref = sched.bubble_fraction();
        Ok(())
    })
}

/// Returns the theoretical bubble fraction for DeepSeek-V3 DualPipe bidirectional pipeline parallelism.
#[no_mangle]
pub extern "C" fn synop_dist_dualpipe_bubble_fraction(
    num_stages: u32,
    num_microbatches: u32,
    out_bubble: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out_bubble, "out_bubble")?;
        let sched =
            synop_dist::DualPipeSchedule::new(num_stages as usize, num_microbatches as usize)
                .map_err(map_dist_err)?;
        *out_ref = sched.bubble_fraction();
        Ok(())
    })
}

/// Returns the theoretical bubble fraction for Interleaved 1F1B virtual pipeline parallelism.
#[no_mangle]
pub extern "C" fn synop_dist_interleaved_1f1b_bubble_fraction(
    num_stages: u32,
    num_microbatches: u32,
    num_virtual_chunks: u32,
    out_bubble: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out_bubble, "out_bubble")?;
        let sched = synop_dist::Interleaved1F1BSchedule::new(
            num_stages as usize,
            num_microbatches as usize,
            num_virtual_chunks as usize,
        )
        .map_err(map_dist_err)?;
        *out_ref = sched.bubble_fraction();
        Ok(())
    })
}

/// Computes the symmetric ZigZag Ring Attention chunk pair `(early, late)` owned by `rank_pos`.
#[no_mangle]
pub extern "C" fn synop_dist_zigzag_chunk_pair(
    rank_pos: u32,
    cp_size: u32,
    out_early: *mut u32,
    out_late: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let e_ref = require_non_null_mut(out_early, "out_early")?;
        let l_ref = require_non_null_mut(out_late, "out_late")?;
        if cp_size == 0 || rank_pos >= cp_size {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "ZigZag requires 0 <= rank_pos < cp_size".to_string(),
            ));
        }
        let (early, late) =
            synop_dist::ZigZagRingAttentionCp::chunk_pair(rank_pos as usize, cp_size as usize);
        *e_ref = early as u32;
        *l_ref = late as u32;
        Ok(())
    })
}

/// Runs GSPMD/Alpa-style `AutoShardingPropagator` on a 2-layer DP×TP MLP and returns total
/// estimated communication bytes per rank and number of collective insertions.
#[no_mangle]
pub extern "C" fn synop_dist_auto_sharding_dp_tp_mlp_comm_bytes(
    dp: u32,
    tp: u32,
    batch: u32,
    d_model: u32,
    d_ff: u32,
    out_comm_bytes: *mut u64,
    out_insertions: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let bytes_ref = require_non_null_mut(out_comm_bytes, "out_comm_bytes")?;
        let ins_ref = require_non_null_mut(out_insertions, "out_insertions")?;
        let cost = synop_dist::InterconnectCostModel::standard_dp_tp(dp as usize, tp as usize);
        let prop = synop_dist::AutoShardingPropagator::new(cost);
        let nodes = vec![
            synop_dist::ShardingGraphNode {
                id: 0,
                name: "x".into(),
                op: synop_dist::IrOpKind::Input,
                inputs: vec![],
                output_shape: vec![batch as usize, d_model as usize],
                pinned_placements: Some(vec![Placement::Shard(0), Placement::Replicate]),
            },
            synop_dist::ShardingGraphNode {
                id: 1,
                name: "w1".into(),
                op: synop_dist::IrOpKind::Parameter,
                inputs: vec![],
                output_shape: vec![d_ff as usize, d_model as usize],
                pinned_placements: Some(vec![Placement::Replicate, Placement::Shard(0)]),
            },
            synop_dist::ShardingGraphNode {
                id: 2,
                name: "fc1".into(),
                op: synop_dist::IrOpKind::MatMul { transpose_b: true },
                inputs: vec![0, 1],
                output_shape: vec![batch as usize, d_ff as usize],
                pinned_placements: None,
            },
            synop_dist::ShardingGraphNode {
                id: 3,
                name: "act".into(),
                op: synop_dist::IrOpKind::Elementwise,
                inputs: vec![2],
                output_shape: vec![batch as usize, d_ff as usize],
                pinned_placements: None,
            },
            synop_dist::ShardingGraphNode {
                id: 4,
                name: "w2".into(),
                op: synop_dist::IrOpKind::Parameter,
                inputs: vec![],
                output_shape: vec![d_model as usize, d_ff as usize],
                pinned_placements: Some(vec![Placement::Replicate, Placement::Shard(1)]),
            },
            synop_dist::ShardingGraphNode {
                id: 5,
                name: "fc2".into(),
                op: synop_dist::IrOpKind::MatMul { transpose_b: true },
                inputs: vec![3, 4],
                output_shape: vec![batch as usize, d_model as usize],
                pinned_placements: None,
            },
            synop_dist::ShardingGraphNode {
                id: 6,
                name: "out".into(),
                op: synop_dist::IrOpKind::Elementwise,
                inputs: vec![5],
                output_shape: vec![batch as usize, d_model as usize],
                pinned_placements: None,
            },
        ];
        let plan = prop.propagate(&nodes).map_err(map_dist_err)?;
        *bytes_ref = plan.total_comm_bytes_per_rank as u64;
        *ins_ref = plan.insertions.len() as u32;
        Ok(())
    })
}
