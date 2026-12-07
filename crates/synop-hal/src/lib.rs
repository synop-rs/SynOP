//! # `synop-hal`
//!
//! SynOP v1.3 L0 Hardware Abstraction Layer:
//! - [`pal`] (`037`/`040`): OS firewall, zero-dependency dynamic driver loader (`dlopen`/`dlsym`), fork epoch, ZIP-slip firewall.
//! - [`core`] (`051`–`052`): 24B zero-pad `HalEventToken`, 36B `LaunchGrid`, dyn-compatible `HardwareDevice`/`DeviceBuffer`/`ExecutionStream`/`CompiledKernel`.
//! - [`cpu`] (`043`/`044`/`047`/`048`–`049`): Runtime ISA probe, MXCSR `DenormalGuard`, explicit AVX2+FMA+F16C microkernels, persistent work-stealing pool, Linux THP NUMA slab allocator, multi-core BLIS 6×16 GEMM & quantized GEMV.
//! - [`accel`] (`057`–`061`): Runtime-loaded CUDA (`libcuda.so.1` + `libnvrtc.so.12` + `libcublasLt.so.12` + `libcufft.so.11` + VMM + Graph + GreenContext + GPU quantized GEMV), ROCm/HIP (`libamdhip64.so`), Metal (`Metal.framework`), Vulkan (`libvulkan.so.1`), and unified `enumerate_all_devices()`.

pub mod accel;
pub mod core;
pub mod cpu;
pub mod pal;

pub use accel::cuda::{
    CublasLtApiVTable, CudaBlasService, CudaBuffer, CudaCompiledKernel, CudaDevice,
    CudaDriverApiVTable, CudaError, CudaEventSlot, CudaFftService, CudaGraphExec,
    CudaGraphService, CudaGreenContextCarveout, CudaPrimaryContext, CudaQuantGemvEngine,
    CudaStream, CudaVmmService, CufftApiVTable, NvrtcCompiler, VmmPhysHandle, VmmVaRange,
};
pub use accel::enumerate_all_devices;
pub use accel::metal::{MetalApiVTable, MetalBuffer, MetalDevice, MetalStream};
pub use accel::rocm::{HipDriverApiVTable, RocmBuffer, RocmCompiledKernel, RocmDevice, RocmStream};
pub use accel::vulkan::{VulkanApiVTable, VulkanDevice, VulkanStream};
pub use core::{
    AllocHint, CompiledKernel, CopyEndpoint, DeviceBufMut, DeviceBufRef, DeviceBuffer,
    DeviceCapabilitiesSummary, DeviceCapabilitiesTable, DeviceExtensionSet, DeviceHandle, DeviceId,
    DeviceKind, EventFlags, ExecutionContext, ExecutionStream, HalError, HalEventToken, HalResult,
    HardwareDevice, KernelArgs, KernelSpec, LaunchGrid, MemoryCopyKind, PartitionId, StreamGenId,
    StreamId, StreamKey, StreamLeaseKind, StreamPriority,
};
pub use cpu::{
    blis_gemm_f32, Avx2FmaBackend, CpuBuffer, CpuDevice, CpuIsaLevel, CpuStream,
    CpuWorkStealingPool, DenormalGuard, DenormalMode, IsaCapabilityProbe, MaskedTailPolicy,
    NumaSlabAllocator, ScalarIsaBackend, SimdKernelVTable, SlabAllocation, SlabBacking,
    WorkStealingDeque, THP_THRESHOLD_BYTES,
};
pub use pal::{
    DriverProbeResult, DriverProbeSpec, DynamicLib, ForkEpochStamp, HugePagePolicy,
    LibrarySearchPolicy, LoaderError, NumaNodeId, OsPal, PalError, PathNormalizer, RawLibHandle,
    RawSymbolPtr, SymbolResolver,
};
