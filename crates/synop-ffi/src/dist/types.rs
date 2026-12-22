//! Shared constants, helpers, C99 POD structs, and opaque handles for `dist`.

use core::ffi::{c_char, CStr};
use core::ptr::NonNull;
use std::sync::Arc;
use synop_compute::{ComputeContext, ComputeError};
use synop_dist::{
    ColwiseParallelLinear, DTensor, DdpGroup, DeviceMesh, FullyShardConfig, FullyShardedModel,
    MagiSparseDispatchPlan, Placement, ReduceOp, RowwiseParallelLinear, TensorParallelMlp,
};
use crate::firewall::{
    map_compute_err, FfiResult, SynopStatus, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER,
};
use crate::cpu_ctx;

// ============================================================================
// Constants & Internal Helpers
// ============================================================================

pub const SYNOP_PLACEMENT_SHARD: u32 = 0;
pub const SYNOP_PLACEMENT_REPLICATE: u32 = 1;
pub const SYNOP_PLACEMENT_PARTIAL: u32 = 2;

pub(super) fn map_dist_err(e: ComputeError) -> (SynopStatus, String) {
    map_compute_err(e)
}

pub(super) fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` is non-null and caller guarantees a valid NUL-terminated C string for this call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

pub(super) fn optional_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<Option<&'a str>> {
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

pub(super) fn parse_reduce_op(name: &str) -> FfiResult<ReduceOp> {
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

pub(super) fn build_world_ctxs(world_size: usize) -> FfiResult<Vec<Arc<ComputeContext>>> {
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
