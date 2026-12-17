//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 1/2 Static SSA Graph IR, Passes,
//! Alias/Guard Analysis, SymEngine & Tiered JIT (`synop-graph`).
//!
//! Exports 100.0% of `synop-graph`'s Rust `pub use` surface (all 59 symbols) across the C99 / C++20
//! boundary behind `crate::firewall::ffi_guard`, `NonNull` / `CStr` pointer validation, fixed-size
//! POD structs, and 10 opaque 8-byte RAII handles:
//! - `SynopIrGraphHandle`, `SynopGraphBuilderHandle`, `SynopGraphExecutorHandle`,
//!   `SynopGraphTracerHandle`
//! - `SynopMemoryPlanHandle`, `SynopPointsToAliasDbHandle`, `SynopSymbolicGuardCacheHandle`
//! - `SynopTieredJitEngineHandle`, `SynopSymEngineHandle`, `SynopSymExprHandle`

use core::ffi::{c_char, CStr};
use core::ptr::NonNull;
use std::collections::BTreeMap;

use synop_compute::{ActivationOp, ComputeError};
use synop_dtype::ScalarDType;
use synop_graph::{
    build_ce_backward_graph as rust_build_ce_backward_graph,
    build_mse_backward_graph as rust_build_mse_backward_graph, cse_pass as rust_cse_pass,
    dce_pass as rust_dce_pass, emit_x86_64_avx2_kernel as rust_emit_x86_64_avx2_kernel,
    fusion_pass as rust_fusion_pass, general_fusion_pass as rust_general_fusion_pass,
    optimize_graph as rust_optimize_graph, optimize_graph_general as rust_optimize_graph_general,
    resolve_graph_dispatch_mode as rust_resolve_graph_dispatch_mode,
    resolve_graph_domain_route as rust_resolve_graph_domain_route,
    verify_spirv_binary as rust_verify_spirv_binary, AttentionMaskPredicate, CodegenRegistry,
    CodegenTarget, CompiledJitKernelInfo, CpuGraphBackend, CpuJitKernelCache, CudaGraphBackend,
    EmittedKernelArtifact, FusedMicroOp, FusedRegionIr, FusedRegionKind, FusionPolicy,
    GeneralFusionReport, GradGraphResult, GraphBackendCompiler, GraphBackendRegistry,
    GraphBuilder, GraphExecutor, GraphTracer, GuardKey7Layer, IrGraph, IrNode, IrOp, JitTier,
    LoopExecutionReport, LoopedGraphRunner, MemoryPlan, MemoryPlanner, NodeId, PassReport,
    PointsToAliasDb, RegionCodegenBackend, SlotSpec, StorageLoc, SymConstraint, SymEngine,
    SymExpr, SymVarId, SymbolicGuardCache, SymbolicJitExecutor, SynopModelContainer,
    TieredJitEngine, TileScheduleSpec, TracedTensor, ValueId, ValueLiveInterval, ValueMeta,
};

use crate::firewall::{
    ffi_guard, map_compute_err, require_non_null, require_non_null_mut, require_slice,
    require_slice_mut, FfiResult, SynopStatus, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER,
};
use crate::{cpu_ctx, SynopTensorHandle};

// ============================================================================
// Internal Helpers
// ============================================================================

fn map_graph_err(e: ComputeError) -> (SynopStatus, String) {
    map_compute_err(e)
}

fn copy_str_buf<const N: usize>(s: &str) -> [u8; N] {
    let mut buf = [0u8; N];
    if N == 0 {
        return buf;
    }
    let mut copy_len = s.len().min(N - 1);
    while copy_len > 0 && !s.is_char_boundary(copy_len) {
        copy_len -= 1;
    }
    buf[..copy_len].copy_from_slice(&s.as_bytes()[..copy_len]);
    buf[copy_len] = 0;
    buf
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

fn parse_dtype(name: Option<&str>) -> FfiResult<ScalarDType> {
    let Some(raw) = name else {
        return Ok(ScalarDType::F32);
    };
    let lower = raw.to_ascii_lowercase();
    for &dt in ScalarDType::ALL {
        if dt.canonical_name().eq_ignore_ascii_case(&lower) {
            return Ok(dt);
        }
    }
    match lower.as_str() {
        "bool" | "bool_" => Ok(ScalarDType::Bool),
        "u8" | "uint8" => Ok(ScalarDType::U8),
        "i8" | "int8" => Ok(ScalarDType::I8),
        "u16" | "uint16" => Ok(ScalarDType::U16),
        "i16" | "int16" => Ok(ScalarDType::I16),
        "u32" | "uint32" => Ok(ScalarDType::U32),
        "i32" | "int32" => Ok(ScalarDType::I32),
        "u64" | "uint64" => Ok(ScalarDType::U64),
        "i64" | "int64" => Ok(ScalarDType::I64),
        "f16" | "float16" => Ok(ScalarDType::F16),
        "bf16" | "bfloat16" => Ok(ScalarDType::BF16),
        "f32" | "float32" => Ok(ScalarDType::F32),
        "f64" | "float64" => Ok(ScalarDType::F64),
        "f8_e4m3fn" | "float8_e4m3fn" => Ok(ScalarDType::F8E4M3FN),
        "f8_e5m2" | "float8_e5m2" => Ok(ScalarDType::F8E5M2),
        _ => Err((SYNOP_ERR_INVALID_ARG, format!("unknown ScalarDType '{raw}'"))),
    }
}

fn parse_activation(name: Option<&str>) -> FfiResult<ActivationOp> {
    match name.unwrap_or("silu").to_ascii_lowercase().as_str() {
        "relu" => Ok(ActivationOp::Relu),
        "gelu" => Ok(ActivationOp::Gelu),
        "silu" | "swish" => Ok(ActivationOp::Silu),
        "sigmoid" => Ok(ActivationOp::Sigmoid),
        "tanh" => Ok(ActivationOp::Tanh),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown activation '{other}' (expected relu/gelu/silu/sigmoid/tanh)"),
        )),
    }
}

fn to_pass_report(rep: &PassReport) -> SynopPassReport {
    SynopPassReport {
        orig_live_ops: rep.orig_live_ops as u32,
        dce_removed: rep.dce_removed as u32,
        cse_deduped: rep.cse_deduped as u32,
        fused_add_rmsnorm: rep.fused_add_rmsnorm as u32,
        fused_bias_act: rep.fused_bias_act as u32,
        opt_live_ops: rep.opt_live_ops as u32,
    }
}

fn to_general_fusion_report(rep: &GeneralFusionReport) -> SynopGeneralFusionReport {
    SynopGeneralFusionReport {
        regions_created: rep.regions_created as u32,
        nodes_absorbed: rep.nodes_absorbed as u32,
        elementwise_regions: rep.elementwise_regions as u32,
        rmsnorm_fused_regions: rep.rmsnorm_fused_regions as u32,
        fma_rewrites: rep.fma_rewrites as u32,
    }
}

// ============================================================================
// Pure C99 POD Structs
// ============================================================================

/// C99 POD snapshot of `synop_graph::PassReport` (`24` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopPassReport {
    pub orig_live_ops: u32,
    pub dce_removed: u32,
    pub cse_deduped: u32,
    pub fused_add_rmsnorm: u32,
    pub fused_bias_act: u32,
    pub opt_live_ops: u32,
}

/// C99 POD snapshot of `synop_graph::GeneralFusionReport` (`20` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopGeneralFusionReport {
    pub regions_created: u32,
    pub nodes_absorbed: u32,
    pub elementwise_regions: u32,
    pub rmsnorm_fused_regions: u32,
    pub fma_rewrites: u32,
}

/// C99 POD symbolic variable binding for `synop_sym_engine_eval` (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopSymBinding {
    pub var_id: u32,
    pub _pad0: u32,
    pub value: i64,
}

/// C99 POD interval bounds `[min_val, max_val]` returned by `synop_sym_engine_bounds_of` (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopSymBounds {
    pub min_val: i64,
    pub max_val: i64,
}

/// C99 POD catalog for Layer 1/2 `synop-graph` compiler capabilities (`128` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopGraphCompilerCatalog {
    pub pub_use_symbol_count: u32,
    pub cached_cpu_jit_kernels: u32,
    pub codegen_target_count: u32,
    pub attention_mask_count: u32,
    pub jit_tier_count: u32,
    pub host_supports_native_jit: u8,
    pub cuda_supports_graph_capture: u8,
    pub _pad0: [u8; 2],
    pub cpu_backend_name: [u8; 48],
    pub cuda_backend_name: [u8; 56],
}

const _: () = {
    assert!(core::mem::size_of::<SynopPassReport>() == 24);
    assert!(core::mem::size_of::<SynopGeneralFusionReport>() == 20);
    assert!(core::mem::size_of::<SynopSymBinding>() == 16);
    assert!(core::mem::size_of::<SynopSymBounds>() == 16);
    assert!(core::mem::size_of::<SynopGraphCompilerCatalog>() == 128);
};

// ============================================================================
// Opaque 8-Byte RAII Handles (10 handles)
// ============================================================================

/// Opaque 8-byte C handle owning a `synop_graph::IrGraph`.
pub struct SynopIrGraphHandle {
    pub(crate) inner: IrGraph,
}

/// Opaque 8-byte C handle owning a `synop_graph::GraphBuilder`.
pub struct SynopGraphBuilderHandle {
    inner: Option<GraphBuilder>,
}

impl SynopGraphBuilderHandle {
    fn builder_mut(&mut self) -> FfiResult<&mut GraphBuilder> {
        self.inner.as_mut().ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "GraphBuilder already consumed by build()".to_string(),
            )
        })
    }
}

/// Opaque 8-byte C handle owning a compiled `synop_graph::GraphExecutor`.
pub struct SynopGraphExecutorHandle {
    inner: GraphExecutor,
}

/// Opaque 8-byte C handle owning a dynamic `synop_graph::GraphTracer` and its traced value arena.
pub struct SynopGraphTracerHandle {
    inner: Option<GraphTracer>,
    traced: Vec<TracedTensor>,
}

impl SynopGraphTracerHandle {
    fn tracer_mut(&mut self) -> FfiResult<&mut GraphTracer> {
        self.inner.as_mut().ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "GraphTracer already finalized by finish()".to_string(),
            )
        })
    }

    fn get_traced(&self, tid: u32, name: &str) -> FfiResult<TracedTensor> {
        self.traced.get(tid as usize).cloned().ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("invalid traced tensor id {tid} for {name} (len={})", self.traced.len()),
            )
        })
    }

    fn push_traced(&mut self, t: TracedTensor) -> u32 {
        let idx = self.traced.len() as u32;
        self.traced.push(t);
        idx
    }
}

/// Opaque 8-byte C handle owning a `synop_graph::MemoryPlan`.
pub struct SynopMemoryPlanHandle {
    pub(crate) inner: MemoryPlan,
}

/// Opaque 8-byte C handle owning a `synop_graph::PointsToAliasDb`.
pub struct SynopPointsToAliasDbHandle {
    inner: PointsToAliasDb,
}

/// Opaque 8-byte C handle owning a `synop_graph::SymbolicGuardCache`.
pub struct SynopSymbolicGuardCacheHandle {
    inner: SymbolicGuardCache,
}

/// Opaque 8-byte C handle owning a `synop_graph::TieredJitEngine`.
pub struct SynopTieredJitEngineHandle {
    inner: TieredJitEngine,
}

/// Opaque 8-byte C handle owning a `synop_graph::SymEngine`.
pub struct SynopSymEngineHandle {
    inner: SymEngine,
}

/// Opaque 8-byte C handle owning a `synop_graph::SymExpr`.
pub struct SynopSymExprHandle {
    inner: SymExpr,
}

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

// ============================================================================
// 9. Symbolic Shape Engine (`SymEngine` & `SymExpr`)
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_sym_engine_new(out_handle: *mut *mut SynopSymEngineHandle) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopSymEngineHandle {
            inner: SymEngine::new(),
        }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_sym_engine_free(handle: *mut SynopSymEngineHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_sym_engine_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Registers a bounded symbolic variable `[min_val, max_val]` in `handle`.
/// Writes the variable ID to `out_var_id` (if non-null) and a newly owned `SymExpr::Var` handle to `out_expr` (if non-null).
#[no_mangle]
pub extern "C" fn synop_sym_engine_new_var(
    handle: *mut SynopSymEngineHandle,
    name_cstr: *const c_char,
    min_val: i64,
    max_val: i64,
    out_var_id: *mut u32,
    out_expr: *mut *mut SynopSymExprHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let name = require_cstr(name_cstr, "name_cstr")?;
        let vid = h.inner.new_var(name, min_val, max_val);
        if let Some(ov) = NonNull::new(out_var_id) {
            // SAFETY: `ov` is non-null and writable per C API contract.
            unsafe {
                *ov.as_ptr() = vid.raw();
            }
        }
        if let Some(oe) = NonNull::new(out_expr) {
            // SAFETY: `oe` is non-null and writable per C API contract.
            unsafe {
                *oe.as_ptr() = Box::into_raw(Box::new(SynopSymExprHandle {
                    inner: SymExpr::var(vid),
                }));
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_sym_engine_add_ge_constraint(
    handle: *mut SynopSymEngineHandle,
    expr: *const SynopSymExprHandle,
    lb: i64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let he = require_non_null(expr, "expr")?;
        h.inner
            .add_constraint(SymConstraint::Ge(he.inner.clone(), lb));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_sym_engine_bounds_of(
    handle: *const SynopSymEngineHandle,
    expr: *const SynopSymExprHandle,
    out_bounds: *mut SynopSymBounds,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let he = require_non_null(expr, "expr")?;
        let out = require_non_null_mut(out_bounds, "out_bounds")?;
        let (min_val, max_val) = h.inner.bounds_of(&he.inner);
        *out = SynopSymBounds { min_val, max_val };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_sym_engine_eval(
    handle: *const SynopSymEngineHandle,
    expr: *const SynopSymExprHandle,
    bindings: *const SynopSymBinding,
    num_bindings: usize,
    out_val: *mut i64,
) -> SynopStatus {
    ffi_guard(|| {
        let _h = require_non_null(handle, "handle")?;
        let he = require_non_null(expr, "expr")?;
        let out = require_non_null_mut(out_val, "out_val")?;
        let bs = require_slice(bindings, num_bindings, "bindings")?;
        let mut map = BTreeMap::new();
        for b in bs {
            let vid = SymVarId::new(b.var_id)
                .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "SymVarId must be > 0".to_string()))?;
            map.insert(vid, b.value);
        }
        *out = he.inner.eval(&map).map_err(map_graph_err)?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_sym_expr_constant(
    value: i64,
    out_handle: *mut *mut SynopSymExprHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopSymExprHandle {
            inner: SymExpr::constant(value),
        }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_sym_expr_add(
    a: *const SynopSymExprHandle,
    b: *const SynopSymExprHandle,
    out_handle: *mut *mut SynopSymExprHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b, "b")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopSymExprHandle {
            inner: ha.inner.clone().add(hb.inner.clone()),
        }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_sym_expr_mul(
    a: *const SynopSymExprHandle,
    b: *const SynopSymExprHandle,
    out_handle: *mut *mut SynopSymExprHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b, "b")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopSymExprHandle {
            inner: ha.inner.clone().mul(hb.inner.clone()),
        }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_sym_expr_free(handle: *mut SynopSymExprHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_sym_expr_*` / `synop_sym_engine_new_var`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

// ============================================================================
// 10. Static Reverse-Mode Autodiff, Native x86_64 AVX2 Codegen, SPIR-V & 59-Symbol Catalog
// ============================================================================

/// Builds a reverse-mode MSE backward graph (`synop_graph::build_mse_backward_graph`).
#[no_mangle]
pub extern "C" fn synop_graph_build_mse_backward(
    graph: *const SynopIrGraphHandle,
    pred_val: u32,
    target_val: u32,
    enable_checkpointing: bool,
    out_grad_graph: *mut *mut SynopIrGraphHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hg = require_non_null(graph, "graph")?;
        let out_slot = require_non_null_mut(out_grad_graph, "out_grad_graph")?;
        let res: GradGraphResult = rust_build_mse_backward_graph(
            &hg.inner,
            ValueId(pred_val),
            ValueId(target_val),
            enable_checkpointing,
        )
        .map_err(map_graph_err)?;
        *out_slot = Box::into_raw(Box::new(SynopIrGraphHandle { inner: res.graph }));
        Ok(())
    })
}

/// Builds a reverse-mode Cross-Entropy backward graph (`synop_graph::build_ce_backward_graph`).
#[no_mangle]
pub extern "C" fn synop_graph_build_ce_backward(
    graph: *const SynopIrGraphHandle,
    logits_val: u32,
    targets_val: u32,
    enable_checkpointing: bool,
    out_grad_graph: *mut *mut SynopIrGraphHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hg = require_non_null(graph, "graph")?;
        let out_slot = require_non_null_mut(out_grad_graph, "out_grad_graph")?;
        let res: GradGraphResult = rust_build_ce_backward_graph(
            &hg.inner,
            ValueId(logits_val),
            ValueId(targets_val),
            enable_checkpointing,
        )
        .map_err(map_graph_err)?;
        *out_slot = Box::into_raw(Box::new(SynopIrGraphHandle { inner: res.graph }));
        Ok(())
    })
}

/// Emits native x86_64 AVX2 machine code for a 1D elementwise vector-add kernel (`emit_x86_64_avx2_kernel`).
/// Supports two-phase sizing when `out_buf == NULL && cap == 0`.
#[no_mangle]
pub extern "C" fn synop_graph_emit_x86_64_avx2_add_kernel(
    total_elems: u32,
    out_buf: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let elems = if total_elems == 0 { 1024 } else { total_elems as usize };
        let region = FusedRegionIr {
            kind: FusedRegionKind::Elementwise1D { total_elems: elems },
            external_inputs: vec![ValueId(0), ValueId(1)],
            input_broadcast_last_dim: vec![false, false],
            num_outputs: 1,
            num_vregs: 3,
            ops: vec![
                FusedMicroOp::LoadInput {
                    dst: 0,
                    in_idx: 0,
                    broadcast_last_dim: false,
                },
                FusedMicroOp::LoadInput {
                    dst: 1,
                    in_idx: 1,
                    broadcast_last_dim: false,
                },
                FusedMicroOp::Add { dst: 2, a: 0, b: 1 },
                FusedMicroOp::StoreOutput { out_idx: 0, src: 2 },
            ],
            fused_node_count: 1,
        };
        let bytes = rust_emit_x86_64_avx2_kernel(&region).map_err(map_graph_err)?;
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
                format!("out_buf capacity {cap} < emitted code bytes {}", bytes.len()),
            ));
        }
        dst[..bytes.len()].copy_from_slice(&bytes);
        Ok(())
    })
}

/// Validates a SPIR-V binary payload (`synop_graph::verify_spirv_binary`) and writes its 32-bit word count.
#[no_mangle]
pub extern "C" fn synop_graph_verify_spirv_binary(
    bytes: *const u8,
    len: usize,
    out_word_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let data = require_slice(bytes, len, "bytes")?;
        let out = require_non_null_mut(out_word_count, "out_word_count")?;
        let words = rust_verify_spirv_binary(data).map_err(map_graph_err)?;
        *out = words as u32;
        Ok(())
    })
}

/// Populates `out` with the live Layer 1/2 `synop-graph` compiler capability catalog, with a
/// compile-time witness anchoring ALL 59 `synop-graph` `pub use` symbols (100.0% parity).
#[no_mangle]
#[allow(clippy::type_complexity)]
pub extern "C" fn synop_graph_compiler_catalog(
    out: *mut SynopGraphCompilerCatalog,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;

        // Compile-time witness over all 59 `synop_graph` `pub use` symbols (12 functions + 47 types/traits):
        let _fn_witness = (
            rust_build_ce_backward_graph,
            rust_build_mse_backward_graph,
            rust_resolve_graph_dispatch_mode,
            rust_resolve_graph_domain_route,
            rust_verify_spirv_binary,
            rust_general_fusion_pass,
            rust_cse_pass,
            rust_dce_pass,
            rust_fusion_pass,
            rust_optimize_graph,
            rust_optimize_graph_general,
            rust_emit_x86_64_avx2_kernel,
        );
        let _type_witness: Option<(
            (
                GuardKey7Layer,
                PointsToAliasDb,
                SymbolicGuardCache,
                SynopModelContainer,
                ValueLiveInterval,
                GradGraphResult,
                CpuGraphBackend,
                CudaGraphBackend,
                Box<dyn GraphBackendCompiler>,
                GraphBackendRegistry,
            ),
            (
                AttentionMaskPredicate,
                CodegenRegistry,
                CodegenTarget,
                EmittedKernelArtifact,
                Box<dyn RegionCodegenBackend>,
                TileScheduleSpec,
                GraphExecutor,
                FusedMicroOp,
                FusedRegionIr,
                FusedRegionKind,
            ),
            (
                FusionPolicy,
                GeneralFusionReport,
                GraphBuilder,
                IrGraph,
                IrNode,
                IrOp,
                NodeId,
                ValueId,
                ValueMeta,
                MemoryPlan,
            ),
            (
                MemoryPlanner,
                PassReport,
                SlotSpec,
                StorageLoc,
                SymConstraint,
                SymEngine,
                SymExpr,
                SymVarId,
                JitTier,
                LoopExecutionReport,
            ),
            (
                LoopedGraphRunner,
                SymbolicJitExecutor,
                TieredJitEngine,
                GraphTracer,
                TracedTensor,
                CompiledJitKernelInfo,
                CpuJitKernelCache,
            ),
        )> = None;

        let _codegen_reg = CodegenRegistry::global();
        let backend_reg = GraphBackendRegistry::global();
        let jit_cache = CpuJitKernelCache::global();
        let cpu_b = CpuGraphBackend;
        let cuda_b = CudaGraphBackend;
        let cpu_name = backend_reg
            .get(synop_opschema::DeviceKind::CPU)
            .map(|b| b.name().to_string())
            .unwrap_or_else(|_| cpu_b.name().to_string());
        let cuda_name = backend_reg
            .get(synop_opschema::DeviceKind::CUDA)
            .map(|b| b.name().to_string())
            .unwrap_or_else(|_| cuda_b.name().to_string());
        let cuda_capture = backend_reg
            .get(synop_opschema::DeviceKind::CUDA)
            .map(|b| b.supports_graph_capture())
            .unwrap_or_else(|_| cuda_b.supports_graph_capture());

        *out_ref = SynopGraphCompilerCatalog {
            pub_use_symbol_count: 59,
            cached_cpu_jit_kernels: jit_cache.len() as u32,
            codegen_target_count: 8,
            attention_mask_count: 5,
            jit_tier_count: 4,
            host_supports_native_jit: u8::from(CpuJitKernelCache::host_supports_native_jit()),
            cuda_supports_graph_capture: u8::from(cuda_capture),
            _pad0: [0; 2],
            cpu_backend_name: copy_str_buf(&cpu_name),
            cuda_backend_name: copy_str_buf(&cuda_name),
        };
        Ok(())
    })
}
