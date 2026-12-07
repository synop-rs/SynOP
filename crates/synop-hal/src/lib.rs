//! # `synop-hal`
//!
//! SynOP v1.3 L0 Hardware Abstraction Layer:
//! - [`pal`] (`037`/`040`): OS firewall, zero-dependency dynamic driver loader (`dlopen`/`dlsym`), fork epoch, ZIP-slip firewall.
//! - [`core`] (`051`–`052`): 24B zero-pad `HalEventToken`, 36B `LaunchGrid`, dyn-compatible `HardwareDevice`/`DeviceBuffer`/`ExecutionStream`/`CompiledKernel`.
//! - [`accel::cuda`] (`057`): Runtime-loaded CUDA Driver API (`libcuda.so.1` via `cuGetProcAddress_v2`) + `libnvrtc.so.12` compiler with 1-cycle TLS context cache and RFC 1857 teardown order.

pub mod accel;
pub mod core;
pub mod pal;

pub use accel::cuda::{
    CudaBuffer, CudaCompiledKernel, CudaDevice, CudaDriverApiVTable, CudaError, CudaEventSlot,
    CudaPrimaryContext, CudaStream, NvrtcCompiler,
};
pub use core::{
    AllocHint, CompiledKernel, CopyEndpoint, DeviceBufMut, DeviceBufRef, DeviceBuffer,
    DeviceCapabilitiesSummary, DeviceCapabilitiesTable, DeviceExtensionSet, DeviceHandle, DeviceId,
    DeviceKind, EventFlags, ExecutionContext, ExecutionStream, HalError, HalEventToken, HalResult,
    HardwareDevice, KernelArgs, KernelSpec, LaunchGrid, MemoryCopyKind, PartitionId, StreamGenId,
    StreamId, StreamKey, StreamLeaseKind, StreamPriority,
};
pub use pal::{
    DriverProbeResult, DriverProbeSpec, DynamicLib, ForkEpochStamp, HugePagePolicy,
    LibrarySearchPolicy, LoaderError, NumaNodeId, OsPal, PalError, PathNormalizer, RawLibHandle,
    RawSymbolPtr, SymbolResolver,
};
