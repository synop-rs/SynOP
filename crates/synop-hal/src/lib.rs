//! # `synop-hal`
//!
//! SynOP v1.3 L0 Hardware Abstraction Layer:
//! - [`pal`] (`037`/`040`): OS firewall, zero-dependency dynamic driver loader (`dlopen`/`dlsym`), fork epoch, ZIP-slip firewall.
//! - [`core`] (`051`–`052`): 24B zero-pad `HalEventToken`, 36B `LaunchGrid`, dyn-compatible `HardwareDevice`/`DeviceBuffer`/`ExecutionStream`/`CompiledKernel`.
//! - [`cpu`] (`043`/`048`–`049`): Runtime ISA probe, MXCSR `DenormalGuard`, explicit AVX2+FMA+F16C microkernels, BLIS 6×16 GEMM, fused Q4_0/MXFP4 dot, `CpuDevice`.
//! - [`accel::cuda`] (`057`–`058`): Runtime-loaded CUDA Driver API (`libcuda.so.1` via `cuGetProcAddress_v2`), `libnvrtc.so.12`, `libcublasLt.so.12` Tensor Core GEMM (`F32`/`TF32`/`F16`/`BF16`/`FP8`), CUDA Graph Capture, and fused GPU quantized GEMV kernels.

pub mod accel;
pub mod core;
pub mod cpu;
pub mod pal;

pub use accel::cuda::{
    CublasLtApiVTable, CudaBlasService, CudaBuffer, CudaCompiledKernel, CudaDevice,
    CudaDriverApiVTable, CudaError, CudaEventSlot, CudaGraphExec, CudaGraphService,
    CudaPrimaryContext, CudaQuantGemvEngine, CudaStream, NvrtcCompiler,
};
pub use core::{
    AllocHint, CompiledKernel, CopyEndpoint, DeviceBufMut, DeviceBufRef, DeviceBuffer,
    DeviceCapabilitiesSummary, DeviceCapabilitiesTable, DeviceExtensionSet, DeviceHandle, DeviceId,
    DeviceKind, EventFlags, ExecutionContext, ExecutionStream, HalError, HalEventToken, HalResult,
    HardwareDevice, KernelArgs, KernelSpec, LaunchGrid, MemoryCopyKind, PartitionId, StreamGenId,
    StreamId, StreamKey, StreamLeaseKind, StreamPriority,
};
pub use cpu::{
    Avx2FmaBackend, CpuBuffer, CpuDevice, CpuIsaLevel, CpuStream, DenormalGuard, DenormalMode,
    IsaCapabilityProbe, MaskedTailPolicy, ScalarIsaBackend, SimdKernelVTable,
};
pub use pal::{
    DriverProbeResult, DriverProbeSpec, DynamicLib, ForkEpochStamp, HugePagePolicy,
    LibrarySearchPolicy, LoaderError, NumaNodeId, OsPal, PalError, PathNormalizer, RawLibHandle,
    RawSymbolPtr, SymbolResolver,
};
