//! # `synop-graph`
//!
//! SynOP v1.3 L2 Static SSA Graph IR, Compiler Passes, Static Memory Planner & CUDA Graph Replay:
//! - [`ir`]: Dense Arena SSA IR (`IrGraph`, `GraphBuilder`, `IrOp`, `ValueId`, `NodeId`)
//! - [`passes`]: `dce_pass`, `cse_pass`, `fusion_pass` (`FusedAddRmsNorm`, `FusedBiasAct`),
//!   and linear-scan best-fit [`MemoryPlanner`]
//! - [`fused_kernels`]: Real single-pass CPU + CUDA NVRTC fused kernels with zero runtime allocations
//! - [`executor`]: [`GraphExecutor`] with pre-allocated static slot buffers and real
//!   `synop-hal::CudaGraphService` stream capture + `cuGraphLaunch` replay.

pub mod executor;
pub mod fused_kernels;
pub mod ir;
pub mod passes;

pub use executor::GraphExecutor;
pub use ir::{GraphBuilder, IrGraph, IrNode, IrOp, NodeId, ValueId, ValueMeta};
pub use passes::{
    MemoryPlan, MemoryPlanner, PassReport, SlotSpec, StorageLoc, cse_pass, dce_pass, fusion_pass,
    optimize_graph,
};
