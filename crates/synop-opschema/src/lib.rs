//! # `synop-opschema`
//!
//! SynOP v1.3 L0 operator schema, 64B cache-line aligned `OpDescriptor`, ARM64 TBI/MTE-safe `SymDim`,
//! stack-backed zero-allocation `OpMeta` inference, 5-axis numerical safety policy, and all 14 core
//! operator domains (`010`–`027`).
//!
//! Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero `alloc`, zero external crates
//! (sole workspace dependency: `synop-dtype`).

#![no_std]
#![forbid(unsafe_code)]

pub mod descriptor;
pub mod handles;
pub mod meta;
pub mod ops;
pub mod policy;
pub mod table;

/// Packed `(major << 16) | (minor << 8) | patch` schema ABI version (`1.3.0`).
pub const SCHEMA_ABI_VERSION: u32 = 0x0001_0300;

pub use descriptor::{
    CoreOpSlot, CoreOpTableView, FeatureGateMask, OpCode, OpColdMeta, OpDescriptor, OpDomainTag,
    OpFlags, OpSchemaError,
};
pub use handles::{
    AliasGroupId, DeviceHandle, DeviceId, DeviceKind, PathId, RegionId, ShardingSpecId, SymDim,
    SymDimId,
};
pub use meta::{
    AdjointPolicy, ArgSpec, AttrValueSpec, ConcreteSymDimResolver, LayoutContract,
    MetaInferenceContext, OpMeta, ReturnSpec, SymDimResolver, TensorMetaSpec, TensorShapeSpec,
};
pub use policy::{
    CompileContext, CompileStance, DenormalMode, DeviceCapabilitiesSummary, ExecutionContext,
    ExecutionMode, FiveAxisNumericPolicy, PrecisionPolicy, SdpaBackendPref,
};
pub use table::{infer_core_op_meta, CORE_OP_SLOTS, CORE_OP_TABLE, TOTAL_DEFINED_CORE_OPS};
