use napi::bindgen_prelude::*;
use napi_derive::napi;
use synop_graph::{
    build_ce_backward_graph as rust_build_ce_backward_graph,
    build_mse_backward_graph as rust_build_mse_backward_graph,
    cse_pass as rust_cse_pass,
    dce_pass as rust_dce_pass,
    emit_x86_64_avx2_kernel as rust_emit_x86_64_avx2_kernel,
    fusion_pass as rust_fusion_pass,
    general_fusion_pass as rust_general_fusion_pass,
    optimize_graph as rust_optimize_graph,
    optimize_graph_general as rust_optimize_graph_general,
    resolve_graph_dispatch_mode as rust_resolve_graph_dispatch_mode,
    resolve_graph_domain_route as rust_resolve_graph_domain_route,
    verify_spirv_binary as rust_verify_spirv_binary,
    AttentionMaskPredicate,
    CodegenRegistry,
    CodegenTarget,
    CompiledJitKernelInfo,
    CpuGraphBackend,
    CpuJitKernelCache,
    CudaGraphBackend,
    EmittedKernelArtifact,
    FusedMicroOp,
    FusedRegionIr,
    FusedRegionKind,
    FusionPolicy,
    GeneralFusionReport,
    GradGraphResult,
    GraphBackendCompiler,
    GraphBackendRegistry,
    GraphBuilder,
    GraphExecutor,
    GraphTracer,
    GuardKey7Layer,
    IrGraph,
    IrNode,
    IrOp,
    JitTier,
    LoopExecutionReport,
    LoopedGraphRunner,
    MemoryPlan,
    MemoryPlanner,
    NodeId,
    PassReport,
    PointsToAliasDb,
    RegionCodegenBackend,
    SlotSpec,
    StorageLoc,
    SymConstraint,
    SymEngine,
    SymExpr,
    SymVarId,
    SymbolicGuardCache,
    SymbolicJitExecutor,
    SynopModelContainer,
    TieredJitEngine,
    TileScheduleSpec,
    TracedTensor,
    ValueId,
    ValueLiveInterval,
    ValueMeta,
};

use super::ir::{
    GeneralFusionReportInfo,
    NativeIrGraph,
    PassReportInfo,
    graph_err,
    to_general_fusion_report_info,
    to_pass_report_info,
};

// ============================================================================
// Compiler Passes, Autodiff, AOT Container & Codegen Functions
// ============================================================================

/// Result handle for CSE/DCE graph passes returning transformed graph + edit count.
#[napi]
pub struct NativeGraphPassOutcome {
    graph: IrGraph,
    count: u32,
}

#[napi]
impl NativeGraphPassOutcome {
    #[napi]
    pub fn graph(&self) -> NativeIrGraph {
        NativeIrGraph {
            inner: self.graph.clone(),
        }
    }

    #[napi(getter)]
    pub fn count(&self) -> u32 {
        self.count
    }
}

#[napi]
pub fn graph_cse_pass(graph: &NativeIrGraph) -> NativeGraphPassOutcome {
    let mut g = graph.inner.clone();
    let n = rust_cse_pass(&mut g);
    NativeGraphPassOutcome {
        graph: g,
        count: n as u32,
    }
}

#[napi]
pub fn graph_dce_pass(graph: &NativeIrGraph) -> NativeGraphPassOutcome {
    let mut g = graph.inner.clone();
    let n = rust_dce_pass(&mut g);
    NativeGraphPassOutcome {
        graph: g,
        count: n as u32,
    }
}

/// Result handle for `graph_fusion_pass`.
#[napi]
pub struct NativeFusionPassOutcome {
    graph: IrGraph,
    fused_add_rmsnorm: u32,
    fused_bias_act: u32,
}

#[napi]
impl NativeFusionPassOutcome {
    #[napi]
    pub fn graph(&self) -> NativeIrGraph {
        NativeIrGraph {
            inner: self.graph.clone(),
        }
    }

    #[napi(getter)]
    pub fn fused_add_rmsnorm(&self) -> u32 {
        self.fused_add_rmsnorm
    }

    #[napi(getter)]
    pub fn fused_bias_act(&self) -> u32 {
        self.fused_bias_act
    }
}

#[napi]
pub fn graph_fusion_pass(graph: &NativeIrGraph) -> NativeFusionPassOutcome {
    let mut g = graph.inner.clone();
    let (a, b) = rust_fusion_pass(&mut g);
    NativeFusionPassOutcome {
        graph: g,
        fused_add_rmsnorm: a as u32,
        fused_bias_act: b as u32,
    }
}

/// Result handle for `graph_general_fusion_pass`.
#[napi]
pub struct NativeGeneralFusionOutcome {
    graph: IrGraph,
    report: GeneralFusionReport,
}

#[napi]
impl NativeGeneralFusionOutcome {
    #[napi]
    pub fn graph(&self) -> NativeIrGraph {
        NativeIrGraph {
            inner: self.graph.clone(),
        }
    }

    #[napi(getter)]
    pub fn report(&self) -> GeneralFusionReportInfo {
        to_general_fusion_report_info(&self.report)
    }
}

#[napi]
pub fn graph_general_fusion_pass(graph: &NativeIrGraph) -> NativeGeneralFusionOutcome {
    let mut g = graph.inner.clone();
    let report = rust_general_fusion_pass(&mut g, FusionPolicy::default());
    NativeGeneralFusionOutcome { graph: g, report }
}

/// Result handle for `graph_optimize` and `graph_optimize_general`.
#[napi]
pub struct NativeOptimizeOutcome {
    graph: IrGraph,
    report: PassReport,
}

#[napi]
impl NativeOptimizeOutcome {
    #[napi]
    pub fn graph(&self) -> NativeIrGraph {
        NativeIrGraph {
            inner: self.graph.clone(),
        }
    }

    #[napi(getter)]
    pub fn report(&self) -> PassReportInfo {
        to_pass_report_info(&self.report)
    }
}

#[napi]
pub fn graph_optimize(graph: &NativeIrGraph) -> NativeOptimizeOutcome {
    let mut g = graph.inner.clone();
    let report = rust_optimize_graph(&mut g);
    NativeOptimizeOutcome { graph: g, report }
}

#[napi]
pub fn graph_optimize_general(graph: &NativeIrGraph) -> NativeOptimizeOutcome {
    let mut g = graph.inner.clone();
    let report = rust_optimize_graph_general(&mut g, FusionPolicy::default());
    NativeOptimizeOutcome { graph: g, report }
}

#[napi]
pub fn graph_save_aot_container(graph: &NativeIrGraph) -> Result<Buffer> {
    graph.save_aot_bytes()
}

#[napi]
pub fn graph_load_aot_container(raw: Buffer) -> Result<NativeIrGraph> {
    NativeIrGraph::load_aot_bytes(raw)
}

#[napi]
pub fn graph_build_mse_backward(
    graph: &NativeIrGraph,
    pred_val: u32,
    target_val: u32,
    enable_checkpointing: Option<bool>,
) -> Result<NativeIrGraph> {
    let res: GradGraphResult = rust_build_mse_backward_graph(
        &graph.inner,
        ValueId(pred_val),
        ValueId(target_val),
        enable_checkpointing.unwrap_or(false),
    )
    .map_err(graph_err)?;
    Ok(NativeIrGraph { inner: res.graph })
}

#[napi]
pub fn graph_build_ce_backward(
    graph: &NativeIrGraph,
    logits_val: u32,
    targets_val: u32,
    enable_checkpointing: Option<bool>,
) -> Result<NativeIrGraph> {
    let res: GradGraphResult = rust_build_ce_backward_graph(
        &graph.inner,
        ValueId(logits_val),
        ValueId(targets_val),
        enable_checkpointing.unwrap_or(false),
    )
    .map_err(graph_err)?;
    Ok(NativeIrGraph { inner: res.graph })
}

#[napi]
pub fn graph_verify_spirv_binary(bytes: Buffer) -> Result<u32> {
    let words = rust_verify_spirv_binary(bytes.as_ref()).map_err(graph_err)?;
    Ok(words as u32)
}

#[napi(object)]
pub struct GraphDispatchResolution {
    pub dispatch_mode: String,
    pub domain_route: String,
}

#[napi]
pub fn graph_resolve_dispatch(device_kind: String) -> Result<GraphDispatchResolution> {
    let dk = match device_kind.to_ascii_lowercase().as_str() {
        "cpu" => synop_opschema::DeviceKind::CPU,
        "cuda" => synop_opschema::DeviceKind::CUDA,
        "metal" => synop_opschema::DeviceKind::METAL,
        "rocm" => synop_opschema::DeviceKind::ROCM,
        "vulkan" => synop_opschema::DeviceKind::VULKAN,
        "tpu" => synop_opschema::DeviceKind::TPU,
        "npu" => synop_opschema::DeviceKind::NPU,
        "webgpu" => synop_opschema::DeviceKind::WEBGPU,
        other => {
            return Err(Error::from_reason(format!(
                "unknown DeviceKind '{other}'"
            )))
        }
    };
    let mode = rust_resolve_graph_dispatch_mode(dk).map_err(graph_err)?;
    let route = rust_resolve_graph_domain_route(dk).map_err(graph_err)?;
    Ok(GraphDispatchResolution {
        dispatch_mode: format!("{mode:?}"),
        domain_route: format!("{route:?}"),
    })
}

#[napi]
pub fn graph_emit_x86_64_avx2_add_kernel(total_elems: Option<u32>) -> Result<Buffer> {
    let region = FusedRegionIr {
        kind: FusedRegionKind::Elementwise1D {
            total_elems: total_elems.unwrap_or(1024) as usize,
        },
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
    let bytes = rust_emit_x86_64_avx2_kernel(&region).map_err(graph_err)?;
    Ok(Buffer::from(bytes))
}

#[napi]
pub fn graph_list_codegen_targets() -> Vec<String> {
    [
        CodegenTarget::X86_64Avx2Wx,
        CodegenTarget::CudaC { sm_arch: 120 },
        CodegenTarget::CudaPtx { sm_arch: 120 },
        CodegenTarget::RocmHip,
        CodegenTarget::MetalMsl,
        CodegenTarget::WebGpuWgsl,
        CodegenTarget::VulkanSpirv,
        CodegenTarget::PortableC99,
    ]
    .iter()
    .map(|t| format!("{t:?}"))
    .collect()
}

#[napi]
pub fn graph_list_attention_mask_predicates() -> Vec<String> {
    [
        AttentionMaskPredicate::Causal,
        AttentionMaskPredicate::Bidirectional,
        AttentionMaskPredicate::SlidingWindow { window_size: 4096 },
        AttentionMaskPredicate::BlockDiffusion { block_size: 64 },
        AttentionMaskPredicate::HybridPrefixBidirectional {
            prefix_len: 128,
            block_len: 64,
        },
    ]
    .iter()
    .map(|p| format!("{p:?}"))
    .collect()
}

#[napi(object)]
pub struct AttentionMaskScheduleInfo {
    pub predicates: Vec<String>,
    pub default_block_threads: u32,
    pub default_vector_width: u32,
    pub default_unroll_factor: u32,
    pub default_tile_rows: u32,
    pub default_tile_cols: u32,
    pub default_use_shared_mem: bool,
}

#[napi]
pub fn graph_attention_mask_schedule_info() -> AttentionMaskScheduleInfo {
    let sched = TileScheduleSpec {
        block_threads: 256,
        vector_width: 8,
        unroll_factor: 4,
        tile_rows: 64,
        tile_cols: 64,
        use_shared_mem: true,
    };
    AttentionMaskScheduleInfo {
        predicates: graph_list_attention_mask_predicates(),
        default_block_threads: sched.block_threads,
        default_vector_width: sched.vector_width,
        default_unroll_factor: sched.unroll_factor,
        default_tile_rows: sched.tile_rows,
        default_tile_cols: sched.tile_cols,
        default_use_shared_mem: sched.use_shared_mem,
    }
}

// ============================================================================
// Full 59-Symbol Graph Compiler Capability Catalog
// ============================================================================

#[napi(object)]
pub struct GraphCompilerCatalog {
    pub exported_symbol_count: u32,
    pub host_supports_native_jit: bool,
    pub cached_cpu_jit_kernels: u32,
    pub cpu_backend_name: String,
    pub cuda_backend_name: String,
    pub cuda_supports_graph_capture: bool,
    pub codegen_targets: Vec<String>,
    pub attention_mask_predicates: Vec<String>,
    pub jit_tiers: Vec<String>,
}

/// Live graph compiler capability catalog with compile-time witness over all 59 `synop_graph` `pub use` symbols.
#[napi]
#[allow(clippy::type_complexity)]
pub fn graph_compiler_catalog() -> GraphCompilerCatalog {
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

    GraphCompilerCatalog {
        exported_symbol_count: 59,
        host_supports_native_jit: CpuJitKernelCache::host_supports_native_jit(),
        cached_cpu_jit_kernels: jit_cache.len() as u32,
        cpu_backend_name: cpu_name,
        cuda_backend_name: cuda_name,
        cuda_supports_graph_capture: cuda_capture,
        codegen_targets: graph_list_codegen_targets(),
        attention_mask_predicates: graph_list_attention_mask_predicates(),
        jit_tiers: vec![
            format!("{:?}", JitTier::Tier0Eager),
            format!("{:?}", JitTier::Tier1FusedJit),
            format!("{:?}", JitTier::Tier2SpecializedCached),
            format!("{:?}", JitTier::Tier3AotFrozen),
        ],
    }
}
