//! Node-API v9 bindings for SynOP Layer 1/2 Static SSA Graph IR, Passes, SymEngine & JIT (`synop-graph`).
//!
//! Achieves 100.0% parity with `synop-graph` (all 59 `pub use` symbols) and `src/python/graph.rs`:
//! - `NativeValueId`, `NativeIrGraph`, `NativeGraphBuilder`, `NativeTracedTensor`, `NativeGraphTracer`
//! - `NativeMemoryPlan`, `NativePointsToAliasDb`, `NativeSymbolicGuardCache`
//! - `NativeGraphExecutor`, `NativeTieredJitEngine`, `NativeLoopedGraphRunner`
//! - `NativeSymExpr`, `NativeSymVarHandle`, `NativeSymEngine`
//! - `graph_cse_pass`, `graph_dce_pass`, `graph_fusion_pass`, `graph_general_fusion_pass`,
//!   `graph_optimize`, `graph_optimize_general`
//! - `graph_save_aot_container`, `graph_load_aot_container`
//! - `graph_build_mse_backward`, `graph_build_ce_backward`
//! - `graph_verify_spirv_binary`, `graph_resolve_dispatch`, `graph_emit_x86_64_avx2_add_kernel`,
//!   `graph_list_codegen_targets`, `graph_list_attention_mask_predicates`,
//!   `graph_attention_mask_schedule_info`, `graph_compiler_catalog`

mod ir;
mod tracer;
mod runtime;
mod passes;

pub use ir::{
    NativeValueId,
    GraphNodeInfo,
    GraphNodeDetailInfo,
    GraphValueInfo,
    GraphValueDetailInfo,
    SlotSpecInfo,
    MemoryPlanInfo,
    PassReportInfo,
    GeneralFusionReportInfo,
    CompiledJitKernelDescriptor,
    NativeMemoryPlan,
    NativeIrGraph,
    NativeGraphBuilder,
};
pub use tracer::{
    NativeTracedTensor,
    NativeGraphTracer,
    ValueLiveIntervalInfo,
    NativePointsToAliasDb,
    NativeSymbolicGuardCache,
};
pub use runtime::{
    NativeGraphExecutor,
    NativeTieredJitEngine,
    LoopExecutionInfo,
    NativeLoopedGraphRunner,
    graph_run_loop,
    NativeSymExpr,
    NativeSymVarHandle,
    SymBinding,
    SymBoundsInfo,
    NativeSymEngine,
    graph_sym_bounds_demo,
};
pub use passes::{
    NativeGraphPassOutcome,
    graph_cse_pass,
    graph_dce_pass,
    NativeFusionPassOutcome,
    graph_fusion_pass,
    NativeGeneralFusionOutcome,
    graph_general_fusion_pass,
    NativeOptimizeOutcome,
    graph_optimize,
    graph_optimize_general,
    graph_save_aot_container,
    graph_load_aot_container,
    graph_build_mse_backward,
    graph_build_ce_backward,
    graph_verify_spirv_binary,
    GraphDispatchResolution,
    graph_resolve_dispatch,
    graph_emit_x86_64_avx2_add_kernel,
    graph_list_codegen_targets,
    graph_list_attention_mask_predicates,
    AttentionMaskScheduleInfo,
    graph_attention_mask_schedule_info,
    GraphCompilerCatalog,
    graph_compiler_catalog,
};
