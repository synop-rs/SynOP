use core::ffi::c_char;
use core::ptr::NonNull;

use synop_graph::{
    FusionPolicy, GraphExecutor, GraphTracer, TracedTensor,
};

use crate::{
    SynopTensorHandle, cpu_ctx,
};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, require_non_null, require_non_null_mut,
    require_slice, require_slice_mut,
};

use super::types::{
    SynopGraphExecutorHandle, SynopGraphTracerHandle, SynopIrGraphHandle, map_graph_err,
    optional_cstr, parse_dtype,
};

// ============================================================================
// 3. GraphExecutor
// ============================================================================

/// Compiles `graph` into a static zero-allocation `GraphExecutor` (standard or native W^X JIT).
#[no_mangle]
pub extern "C" fn synop_graph_executor_compile(
    graph: *const SynopIrGraphHandle,
    optimize: bool,
    jit: bool,
    out_handle: *mut *mut SynopGraphExecutorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hg = require_non_null(graph, "graph")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let exec = if jit {
            GraphExecutor::compile_jit(ctx, hg.inner.clone(), FusionPolicy::default())
                .map_err(map_graph_err)?
        } else {
            GraphExecutor::compile(ctx, hg.inner.clone(), optimize).map_err(map_graph_err)?
        };
        *out_slot = Box::into_raw(Box::new(SynopGraphExecutorHandle { inner: exec }));
        Ok(())
    })
}

/// Frees a `SynopGraphExecutorHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_graph_executor_free(handle: *mut SynopGraphExecutorHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_graph_executor_compile`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_graph_executor_live_kernel_count(
    handle: *const SynopGraphExecutorHandle,
    out_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.live_kernel_count() as u32;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_graph_executor_jit_kernel_count(
    handle: *const SynopGraphExecutorHandle,
    out_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.jit_kernel_infos().len() as u32;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_graph_executor_set_input_f32(
    handle: *const SynopGraphExecutorHandle,
    slot: u32,
    data: *const f32,
    len: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let slice = require_slice(data, len, "data")?;
        h.inner
            .set_input_f32(slot as usize, slice)
            .map_err(map_graph_err)
    })
}

#[no_mangle]
pub extern "C" fn synop_graph_executor_execute(
    handle: *const SynopGraphExecutorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        h.inner.execute().map_err(map_graph_err)
    })
}

/// Copies F32 output `out_idx` into `out_buf[0..cap]`.
/// Supports two-phase sizing when `out_buf == NULL && cap == 0`.
#[no_mangle]
pub extern "C" fn synop_graph_executor_read_output_f32(
    handle: *const SynopGraphExecutorHandle,
    out_idx: u32,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let vals = h
            .inner
            .read_output_f32(out_idx as usize)
            .map_err(map_graph_err)?;
        if let Some(ol) = NonNull::new(out_len) {
            // SAFETY: `ol` is non-null and writable per C API contract.
            unsafe {
                *ol.as_ptr() = vals.len();
            }
        }
        if out_buf.is_null() && cap == 0 {
            return Ok(());
        }
        let dst = require_slice_mut(out_buf, cap, "out_buf")?;
        if cap < vals.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_buf capacity {cap} < output len {}", vals.len()),
            ));
        }
        dst[..vals.len()].copy_from_slice(&vals);
        Ok(())
    })
}

/// Clones output `out_idx` into a newly owned `SynopTensorHandle`.
#[no_mangle]
pub extern "C" fn synop_graph_executor_output_tensor(
    handle: *const SynopGraphExecutorHandle,
    out_idx: u32,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        let t = h
            .inner
            .output_tensor(out_idx as usize)
            .map_err(map_graph_err)?;
        *out_slot = SynopTensorHandle::into_raw(t);
        Ok(())
    })
}

// ============================================================================
// 4. Dynamic GraphTracer
// ============================================================================

/// Creates a new dynamic `GraphTracer`.
#[no_mangle]
pub extern "C" fn synop_graph_tracer_new(
    out_handle: *mut *mut SynopGraphTracerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopGraphTracerHandle {
            inner: Some(GraphTracer::new()),
            traced: Vec::new(),
        }));
        Ok(())
    })
}

/// Frees a `SynopGraphTracerHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_graph_tracer_free(handle: *mut SynopGraphTracerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_graph_tracer_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_graph_tracer_input(
    handle: *mut SynopGraphTracerHandle,
    dims: *const i64,
    rank: usize,
    dtype_cstr: *const c_char,
    out_tid: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let dims_s = require_slice(dims, rank, "dims")?;
        let dt = parse_dtype(optional_cstr(dtype_cstr, "dtype_cstr")?)?;
        let out = require_non_null_mut(out_tid, "out_tid")?;
        let t = h.tracer_mut()?.input(dims_s, dt).map_err(map_graph_err)?;
        *out = h.push_traced(t);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_graph_tracer_add(
    handle: *mut SynopGraphTracerHandle,
    a: u32,
    b: u32,
    out_tid: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_tid, "out_tid")?;
        let ta = h.get_traced(a, "a")?;
        let tb = h.get_traced(b, "b")?;
        let t = h.tracer_mut()?.add(&ta, &tb).map_err(map_graph_err)?;
        *out = h.push_traced(t);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_graph_tracer_sub(
    handle: *mut SynopGraphTracerHandle,
    a: u32,
    b: u32,
    out_tid: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_tid, "out_tid")?;
        let ta = h.get_traced(a, "a")?;
        let tb = h.get_traced(b, "b")?;
        let t = h.tracer_mut()?.sub(&ta, &tb).map_err(map_graph_err)?;
        *out = h.push_traced(t);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_graph_tracer_mul(
    handle: *mut SynopGraphTracerHandle,
    a: u32,
    b: u32,
    out_tid: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_tid, "out_tid")?;
        let ta = h.get_traced(a, "a")?;
        let tb = h.get_traced(b, "b")?;
        let t = h.tracer_mut()?.mul(&ta, &tb).map_err(map_graph_err)?;
        *out = h.push_traced(t);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_graph_tracer_scale(
    handle: *mut SynopGraphTracerHandle,
    x: u32,
    factor: f32,
    out_tid: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_tid, "out_tid")?;
        let tx = h.get_traced(x, "x")?;
        let t = h.tracer_mut()?.scale(&tx, factor).map_err(map_graph_err)?;
        *out = h.push_traced(t);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_graph_tracer_relu(
    handle: *mut SynopGraphTracerHandle,
    x: u32,
    out_tid: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_tid, "out_tid")?;
        let tx = h.get_traced(x, "x")?;
        let t = h.tracer_mut()?.relu(&tx).map_err(map_graph_err)?;
        *out = h.push_traced(t);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_graph_tracer_gelu(
    handle: *mut SynopGraphTracerHandle,
    x: u32,
    out_tid: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_tid, "out_tid")?;
        let tx = h.get_traced(x, "x")?;
        let t = h.tracer_mut()?.gelu(&tx).map_err(map_graph_err)?;
        *out = h.push_traced(t);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_graph_tracer_silu(
    handle: *mut SynopGraphTracerHandle,
    x: u32,
    out_tid: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_tid, "out_tid")?;
        let tx = h.get_traced(x, "x")?;
        let t = h.tracer_mut()?.silu(&tx).map_err(map_graph_err)?;
        *out = h.push_traced(t);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_graph_tracer_matmul(
    handle: *mut SynopGraphTracerHandle,
    a: u32,
    b: u32,
    transpose_b: bool,
    out_tid: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_tid, "out_tid")?;
        let ta = h.get_traced(a, "a")?;
        let tb = h.get_traced(b, "b")?;
        let t = h
            .tracer_mut()?
            .matmul(&ta, &tb, transpose_b)
            .map_err(map_graph_err)?;
        *out = h.push_traced(t);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_graph_tracer_swiglu(
    handle: *mut SynopGraphTracerHandle,
    gate: u32,
    up: u32,
    out_tid: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_tid, "out_tid")?;
        let tg = h.get_traced(gate, "gate")?;
        let tu = h.get_traced(up, "up")?;
        let t = h.tracer_mut()?.swiglu(&tg, &tu).map_err(map_graph_err)?;
        *out = h.push_traced(t);
        Ok(())
    })
}

/// Finalizes `GraphTracer` with `outputs[0..count]` traced tensor IDs and returns a static `SynopIrGraphHandle`.
#[no_mangle]
pub extern "C" fn synop_graph_tracer_finish(
    handle: *mut SynopGraphTracerHandle,
    outputs: *const u32,
    count: usize,
    out_graph: *mut *mut SynopIrGraphHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out_slot = require_non_null_mut(out_graph, "out_graph")?;
        let out_tids = require_slice(outputs, count, "outputs")?;

        let mut owned_outs = Vec::with_capacity(count);
        for (i, &tid) in out_tids.iter().enumerate() {
            owned_outs.push(h.get_traced(tid, &format!("outputs[{i}]"))?);
        }
        let tr = h.inner.take().ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "GraphTracer already finalized by finish()".to_string(),
            )
        })?;
        let refs: Vec<&TracedTensor> = owned_outs.iter().collect();
        let graph = tr.finish(&refs).map_err(map_graph_err)?;
        *out_slot = Box::into_raw(Box::new(SynopIrGraphHandle { inner: graph }));
        Ok(())
    })
}
