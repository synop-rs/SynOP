use core::ffi::c_char;
use core::ptr::NonNull;
use std::collections::BTreeMap;

use synop_graph::{
    AttentionMaskPredicate, CodegenRegistry, CodegenTarget, CompiledJitKernelInfo, CpuGraphBackend,
    CpuJitKernelCache, CudaGraphBackend, EmittedKernelArtifact, FusedMicroOp, FusedRegionIr,
    FusedRegionKind, FusionPolicy, GeneralFusionReport, GradGraphResult, GraphBackendCompiler,
    GraphBackendRegistry, GraphBuilder, GraphExecutor, GraphTracer, GuardKey7Layer, IrGraph,
    IrNode, IrOp, JitTier, LoopExecutionReport, LoopedGraphRunner, MemoryPlan, MemoryPlanner,
    NodeId, PassReport, PointsToAliasDb, RegionCodegenBackend, SlotSpec, StorageLoc, SymConstraint,
    SymEngine, SymExpr, SymVarId, SymbolicGuardCache, SymbolicJitExecutor, SynopModelContainer,
    TieredJitEngine, TileScheduleSpec, TracedTensor, ValueId, ValueLiveInterval, ValueMeta,
    build_ce_backward_graph as rust_build_ce_backward_graph,
    build_mse_backward_graph as rust_build_mse_backward_graph, cse_pass as rust_cse_pass,
    dce_pass as rust_dce_pass, emit_x86_64_avx2_kernel as rust_emit_x86_64_avx2_kernel,
    fusion_pass as rust_fusion_pass, general_fusion_pass as rust_general_fusion_pass,
    optimize_graph as rust_optimize_graph, optimize_graph_general as rust_optimize_graph_general,
    resolve_graph_dispatch_mode as rust_resolve_graph_dispatch_mode,
    resolve_graph_domain_route as rust_resolve_graph_domain_route,
    verify_spirv_binary as rust_verify_spirv_binary,
};

use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, require_non_null, require_non_null_mut,
    require_slice, require_slice_mut,
};

use super::types::{
    SynopGraphCompilerCatalog, SynopIrGraphHandle, SynopSymBinding, SynopSymBounds,
    SynopSymEngineHandle, SynopSymExprHandle, copy_str_buf, map_graph_err, require_cstr,
};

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
