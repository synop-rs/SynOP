//! Class 155 — `crates/synop-model/src/topology`:
//! Strict 3-Way Split Pillar #1 (Topology & Frozen Multi-Net DAG, 0B Weights/State/Training).
//!
//! Includes:
//! - [`NetRole`] (2B `NonZeroU16`), [`ModelArchFamily`] (1B), [`ModelRoleCapabilities`] (4B)
//! - [`ModelConfig`] (`#[repr(C)]`, **EXACT 64B**, `align(8)`, 0-pad)
//! - [`ParamPathId`] (4B), [`AliasGroupId`] (4B), [`PathGlobMatcher`] (0-regex), [`PathRegistry`]
//! - [`ModelGraphBuilder`] (Kahn DAG acyclicity proof) -> [`NetRegistry`] + [`ModelInstance`]
//! - Unified [`ModelError`] & [`ModelResult`]

mod graph;
mod registry;
mod types;

pub use graph::{ModelGraphBuilder, ModelInstance, ModelRuntime};
pub use registry::{
    ModelCard, NetRegistry, ParamDescriptor, PathGlobMatcher, PathRegistry, PortEdgeBinding,
    SubnetDescriptor, TopologyEdge,
};
pub use types::{
    AliasGroupId, ModelArchFamily, ModelConfig, ModelError, ModelResult, ModelRoleCapabilities,
    NetRole, ParamPathId,
};
pub(crate) use types::tensor_shape_i64;
