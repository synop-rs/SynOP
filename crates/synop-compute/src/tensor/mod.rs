//! L1 `ComputeContext` & `DenseTensor`:
//! Device-agnostic tensor storage backed by `CachingAllocator` + `synop-opschema` `TensorMetaSpec`
//! with an open `TypeId`-keyed `ServiceMap` (zero vendor-locked struct fields) and unified multi-IR
//! compiled kernel cache.

mod context;
mod dense;
mod dense_host;

pub use context::{
    ComputeContext, ComputeError, ComputeResult, DeviceNumericStatus, FiniteGuardPolicy,
    HalErrorOrKernel, NumericStatusSnapshot, ServiceInitMap,
};
pub use dense::{DenseTensor, QuantizedTensorQ4_0};
