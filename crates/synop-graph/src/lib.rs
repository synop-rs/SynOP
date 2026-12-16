//! # `synop-graph`
//!
//! SynOP v1.3 L2 Static SSA Graph IR, Dynamic Tracer, Reverse-Mode Graph Autodiff & Gradient
//! Checkpointing, Compiler Passes, Static Memory Planner & CUDA Graph Capture/Replay:
//! - [`ir`]: Dense Arena SSA IR (`IrGraph`, `GraphBuilder`, `IrOp`, checkpoint groups & remat epochs)
//! - [`tracer`]: Dynamic tracing frontend (`GraphTracer`, `TracedTensor`, `checkpoint` scopes)
//! - [`autodiff`]: Static reverse-mode graph autodiff + activation rematerialization pass
//! - [`passes`]: `dce_pass`, epoch-scoped `cse_pass`, `fusion_pass` (`FusedAddRmsNorm`, `FusedBiasAct`),
//!   and linear-scan best-fit [`MemoryPlanner`]
//! - [`fused_kernels`]: Zero-allocation CPU + CUDA NVRTC forward/fused/backward kernels
//! - [`executor`]: [`GraphExecutor`] with static slot buffers, in-place training hooks, and real
//!   `synop-hal::CudaGraphService` stream capture + `cuGraphLaunch` replay.

#![forbid(unsafe_code)]

pub mod alias_guard_aot;
pub mod autodiff;
pub mod backend_compiler;
pub mod codegen;
pub mod executor;
pub mod fused_kernels;
pub mod fusion;
pub mod ir;
pub mod passes;
pub mod sym_engine;
pub mod tiered_jit;
pub mod tracer;
pub mod x86_jit;

pub use alias_guard_aot::{
    GuardKey7Layer, PointsToAliasDb, SymbolicGuardCache, SynopModelContainer, ValueLiveInterval,
};
pub use autodiff::{GradGraphResult, build_ce_backward_graph, build_mse_backward_graph};
pub use backend_compiler::{
    CpuGraphBackend, CudaGraphBackend, GraphBackendCompiler, GraphBackendRegistry,
    resolve_graph_dispatch_mode, resolve_graph_domain_route,
};
pub use codegen::{
    AttentionMaskPredicate, CodegenRegistry, CodegenTarget, EmittedKernelArtifact,
    RegionCodegenBackend, TileScheduleSpec, verify_spirv_binary,
};
pub use executor::GraphExecutor;
pub use fusion::{
    FusedMicroOp, FusedRegionIr, FusedRegionKind, FusionPolicy, GeneralFusionReport,
    general_fusion_pass,
};
pub use ir::{GraphBuilder, IrGraph, IrNode, IrOp, NodeId, ValueId, ValueMeta};
pub use passes::{
    MemoryPlan, MemoryPlanner, PassReport, SlotSpec, StorageLoc, cse_pass, dce_pass, fusion_pass,
    optimize_graph, optimize_graph_general,
};
pub use sym_engine::{SymConstraint, SymEngine, SymExpr, SymVarId};
pub use tiered_jit::{
    JitTier, LoopExecutionReport, LoopedGraphRunner, SymbolicJitExecutor, TieredJitEngine,
};
pub use tracer::{GraphTracer, TracedTensor};
pub use x86_jit::{CompiledJitKernelInfo, CpuJitKernelCache, emit_x86_64_avx2_kernel};
