use core::ffi::c_char;
use core::ptr::NonNull;

use synop_graph::{
    FusionPolicy, GraphBuilder, MemoryPlanner, PointsToAliasDb, SynopModelContainer, ValueId,
    cse_pass as rust_cse_pass, dce_pass as rust_dce_pass, fusion_pass as rust_fusion_pass,
    general_fusion_pass as rust_general_fusion_pass, optimize_graph as rust_optimize_graph,
};

use crate::{
    SynopTensorHandle, cpu_ctx,
};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, require_non_null, require_non_null_mut,
    require_slice, require_slice_mut,
};

use super::types::{
    SynopGeneralFusionReport, SynopGraphBuilderHandle, SynopIrGraphHandle, SynopPassReport,
    map_graph_err, optional_cstr, parse_activation, parse_dtype, require_cstr,
    to_general_fusion_report, to_pass_report,
};

// ============================================================================
// 1. GraphBuilder
// ============================================================================

/// Creates a new SSA `GraphBuilder`.
#[no_mangle]
pub extern "C" fn synop_graph_builder_new(
    out_handle: *mut *mut SynopGraphBuilderHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopGraphBuilderHandle {
            inner: Some(GraphBuilder::new()),
        }));
        Ok(())
    })
}

/// Frees a `SynopGraphBuilderHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_graph_builder_free(handle: *mut SynopGraphBuilderHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_graph_builder_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Adds a graph input value with `dims[0..rank]` and optional `dtype_cstr` (NULL = F32).
#[no_mangle]
pub extern "C" fn synop_graph_builder_input(
    handle: *mut SynopGraphBuilderHandle,
    dims: *const i64,
    rank: usize,
    dtype_cstr: *const c_char,
    out_val: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let dims_s = require_slice(dims, rank, "dims")?;
        let dt = parse_dtype(optional_cstr(dtype_cstr, "dtype_cstr")?)?;
        let out = require_non_null_mut(out_val, "out_val")?;
        let id = h.builder_mut()?.input(dims_s, dt).map_err(map_graph_err)?;
        *out = id.0;
        Ok(())
    })
}

/// Adds a named parameter tensor to the graph.
#[no_mangle]
pub extern "C" fn synop_graph_builder_param(
    handle: *mut SynopGraphBuilderHandle,
    name_cstr: *const c_char,
    tensor: *const SynopTensorHandle,
    out_val: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let name = require_cstr(name_cstr, "name_cstr")?;
        let ht = require_non_null(tensor, "tensor")?;
        let out = require_non_null_mut(out_val, "out_val")?;
        let id = h
            .builder_mut()?
            .param(name.to_string(), ht.as_dense().clone())
            .map_err(map_graph_err)?;
        *out = id.0;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_graph_builder_add(
    handle: *mut SynopGraphBuilderHandle,
    a: u32,
    b: u32,
    out_val: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_val, "out_val")?;
        let id = h
            .builder_mut()?
            .add(ValueId(a), ValueId(b))
            .map_err(map_graph_err)?;
        *out = id.0;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_graph_builder_sub(
    handle: *mut SynopGraphBuilderHandle,
    a: u32,
    b: u32,
    out_val: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_val, "out_val")?;
        let id = h
            .builder_mut()?
            .sub(ValueId(a), ValueId(b))
            .map_err(map_graph_err)?;
        *out = id.0;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_graph_builder_mul(
    handle: *mut SynopGraphBuilderHandle,
    a: u32,
    b: u32,
    out_val: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_val, "out_val")?;
        let id = h
            .builder_mut()?
            .mul(ValueId(a), ValueId(b))
            .map_err(map_graph_err)?;
        *out = id.0;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_graph_builder_scale(
    handle: *mut SynopGraphBuilderHandle,
    x: u32,
    factor: f32,
    out_val: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_val, "out_val")?;
        let id = h
            .builder_mut()?
            .scale(ValueId(x), factor)
            .map_err(map_graph_err)?;
        *out = id.0;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_graph_builder_matmul(
    handle: *mut SynopGraphBuilderHandle,
    a: u32,
    b: u32,
    transpose_b: bool,
    out_val: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_val, "out_val")?;
        let id = h
            .builder_mut()?
            .matmul(ValueId(a), ValueId(b), transpose_b)
            .map_err(map_graph_err)?;
        *out = id.0;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_graph_builder_activation(
    handle: *mut SynopGraphBuilderHandle,
    x: u32,
    kind_cstr: *const c_char,
    out_val: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let op = parse_activation(optional_cstr(kind_cstr, "kind_cstr")?)?;
        let out = require_non_null_mut(out_val, "out_val")?;
        let id = h
            .builder_mut()?
            .activation(ValueId(x), op)
            .map_err(map_graph_err)?;
        *out = id.0;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_graph_builder_rmsnorm(
    handle: *mut SynopGraphBuilderHandle,
    x: u32,
    weight: u32,
    eps: f32,
    out_val: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_val, "out_val")?;
        let id = h
            .builder_mut()?
            .rmsnorm(ValueId(x), ValueId(weight), eps)
            .map_err(map_graph_err)?;
        *out = id.0;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_graph_builder_swiglu(
    handle: *mut SynopGraphBuilderHandle,
    gate: u32,
    up: u32,
    out_val: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_val, "out_val")?;
        let id = h
            .builder_mut()?
            .swiglu(ValueId(gate), ValueId(up))
            .map_err(map_graph_err)?;
        *out = id.0;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_graph_builder_set_outputs(
    handle: *mut SynopGraphBuilderHandle,
    outputs: *const u32,
    count: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let ids_raw = require_slice(outputs, count, "outputs")?;
        let ids: Vec<ValueId> = ids_raw.iter().map(|&v| ValueId(v)).collect();
        h.builder_mut()?.set_outputs(&ids);
        Ok(())
    })
}

/// Consumes the builder and returns a finalized `SynopIrGraphHandle`.
#[no_mangle]
pub extern "C" fn synop_graph_builder_build(
    handle: *mut SynopGraphBuilderHandle,
    out_graph: *mut *mut SynopIrGraphHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out_slot = require_non_null_mut(out_graph, "out_graph")?;
        let gb = h.inner.take().ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "GraphBuilder already consumed by build()".to_string(),
            )
        })?;
        let graph = gb.build().map_err(map_graph_err)?;
        *out_slot = Box::into_raw(Box::new(SynopIrGraphHandle { inner: graph }));
        Ok(())
    })
}

// ============================================================================
// 2. IrGraph Introspection, Compiler Passes & AOT Container
// ============================================================================

/// Frees a `SynopIrGraphHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_ir_graph_free(handle: *mut SynopIrGraphHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_graph_*` / `synop_ir_graph_*`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_ir_graph_num_nodes(
    handle: *const SynopIrGraphHandle,
    out_nodes: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_nodes, "out_nodes")?;
        *out = h.inner.nodes.len() as u32;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_ir_graph_num_values(
    handle: *const SynopIrGraphHandle,
    out_values: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_values, "out_values")?;
        *out = h.inner.values.len() as u32;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_ir_graph_live_compute_ops(
    handle: *const SynopIrGraphHandle,
    out_ops: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_ops, "out_ops")?;
        *out = h.inner.live_compute_ops() as u32;
        Ok(())
    })
}

/// Plans memory and verifies zero WAW/WAR slot-overlap hazards via `PointsToAliasDb`.
#[no_mangle]
pub extern "C" fn synop_ir_graph_verify_alias_hazard_free(
    handle: *const SynopIrGraphHandle,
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
        let mp = MemoryPlanner::plan(&h.inner);
        let db = PointsToAliasDb::analyze(&h.inner, &mp).map_err(map_graph_err)?;
        db.verify_hazard_free().map_err(map_graph_err)?;
        if let Some(ok_ptr) = NonNull::new(out_ok) {
            // SAFETY: `ok_ptr` is non-null and writable per C API contract.
            unsafe {
                *ok_ptr.as_ptr() = true;
            }
        }
        Ok(())
    })
}

/// Runs the full `DCE -> CSE -> Fusion` optimization pipeline on `handle` in place.
#[no_mangle]
pub extern "C" fn synop_ir_graph_optimize(
    handle: *mut SynopIrGraphHandle,
    out_report: *mut SynopPassReport,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let rep = rust_optimize_graph(&mut h.inner);
        if let Some(or) = NonNull::new(out_report) {
            // SAFETY: `or` is non-null and writable per C API contract.
            unsafe {
                *or.as_ptr() = to_pass_report(&rep);
            }
        }
        Ok(())
    })
}

/// Runs epoch-scoped Common Subexpression Elimination (`cse_pass`) on `handle` in place.
#[no_mangle]
pub extern "C" fn synop_ir_graph_cse_pass(
    handle: *mut SynopIrGraphHandle,
    out_deduped: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let n = rust_cse_pass(&mut h.inner);
        if let Some(od) = NonNull::new(out_deduped) {
            // SAFETY: `od` is non-null and writable per C API contract.
            unsafe {
                *od.as_ptr() = n as u32;
            }
        }
        Ok(())
    })
}

/// Runs Dead Code Elimination (`dce_pass`) on `handle` in place.
#[no_mangle]
pub extern "C" fn synop_ir_graph_dce_pass(
    handle: *mut SynopIrGraphHandle,
    out_removed: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let n = rust_dce_pass(&mut h.inner);
        if let Some(or) = NonNull::new(out_removed) {
            // SAFETY: `or` is non-null and writable per C API contract.
            unsafe {
                *or.as_ptr() = n as u32;
            }
        }
        Ok(())
    })
}

/// Runs pattern fusion (`FusedAddRmsNorm`, `FusedBiasAct`) on `handle` in place.
#[no_mangle]
pub extern "C" fn synop_ir_graph_fusion_pass(
    handle: *mut SynopIrGraphHandle,
    out_fused_add_rmsnorm: *mut u32,
    out_fused_bias_act: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let (a, b) = rust_fusion_pass(&mut h.inner);
        if let Some(oa) = NonNull::new(out_fused_add_rmsnorm) {
            // SAFETY: `oa` is non-null and writable per C API contract.
            unsafe {
                *oa.as_ptr() = a as u32;
            }
        }
        if let Some(ob) = NonNull::new(out_fused_bias_act) {
            // SAFETY: `ob` is non-null and writable per C API contract.
            unsafe {
                *ob.as_ptr() = b as u32;
            }
        }
        Ok(())
    })
}

/// Runs generalized DAG subgraph fusion (`general_fusion_pass`) on `handle` in place.
#[no_mangle]
pub extern "C" fn synop_ir_graph_general_fusion_pass(
    handle: *mut SynopIrGraphHandle,
    out_report: *mut SynopGeneralFusionReport,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let rep = rust_general_fusion_pass(&mut h.inner, FusionPolicy::default());
        if let Some(or) = NonNull::new(out_report) {
            // SAFETY: `or` is non-null and writable per C API contract.
            unsafe {
                *or.as_ptr() = to_general_fusion_report(&rep);
            }
        }
        Ok(())
    })
}

/// Serializes `handle` into a zero-pickle `SynopModelContainer` AOT binary blob.
/// Supports two-phase sizing when `out_buf == NULL && cap == 0` (writes exact byte count to `out_len`).
#[no_mangle]
pub extern "C" fn synop_ir_graph_save_aot_bytes(
    handle: *const SynopIrGraphHandle,
    out_buf: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ctx = cpu_ctx()?;
        let bytes = SynopModelContainer::save_bytes(&h.inner, &ctx).map_err(map_graph_err)?;
        if let Some(ol) = NonNull::new(out_len) {
            // SAFETY: `ol` is non-null and writable per C API contract.
            unsafe {
                *ol.as_ptr() = bytes.len();
            }
        }
        if out_buf.is_null() && cap == 0 {
            return Ok(());
        }
        let dst = require_slice_mut(out_buf, cap, "out_buf")?;
        if cap < bytes.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_buf capacity {cap} < AOT bytes {}", bytes.len()),
            ));
        }
        dst[..bytes.len()].copy_from_slice(&bytes);
        Ok(())
    })
}

/// Deserializes a `SynopModelContainer` AOT binary blob into a new `SynopIrGraphHandle`.
#[no_mangle]
pub extern "C" fn synop_ir_graph_load_aot_bytes(
    raw: *const u8,
    len: usize,
    out_graph: *mut *mut SynopIrGraphHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let bytes = require_slice(raw, len, "raw")?;
        let out_slot = require_non_null_mut(out_graph, "out_graph")?;
        let ctx = cpu_ctx()?;
        let graph = SynopModelContainer::load_bytes(bytes, &ctx).map_err(map_graph_err)?;
        *out_slot = Box::into_raw(Box::new(SynopIrGraphHandle { inner: graph }));
        Ok(())
    })
}
