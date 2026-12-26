//! # `synop-hal`
//!
//! SynOP v1.3 L0 Hardware Abstraction Layer:
//! - [`pal`] (`037`/`040`): OS firewall, zero-dependency dynamic driver loader (`dlopen`/`dlsym`), fork epoch, ZIP-slip firewall.
//! - [`core`] (`051`–`052`): 24B zero-pad `HalEventToken`, 36B `LaunchGrid`, dyn-compatible `HardwareDevice`/`DeviceBuffer`/`ExecutionStream`/`CompiledKernel`.
//! - [`cpu`] (`043`/`044`/`047`/`048`–`049`): Runtime ISA probe, MXCSR `DenormalGuard`, explicit AVX2+FMA+F16C microkernels, persistent work-stealing pool, Linux THP NUMA slab allocator, multi-core BLIS 6×16 GEMM & quantized GEMV.
//! - [`accel`] (`057`–`063`): Runtime-loaded CUDA (`libcuda`/`libnvrtc`/`libcublasLt`/`libcufft`/VMM/Graph/GreenContext), AMD ROCm/HIP (`libamdhip64`/`libhiprtc`), Apple Metal (UMA + MSL/metallib + `MTLSharedEvent`), Vulkan 1.3 Compute (SPIR-V + storage buffers + `VkFence`), Google TPU / OpenXLA PJRT C API (`libtpu.so` / `PJRT_PLUGIN_PATH`), and OOT/NPU [`HalDeviceRegistry`].

pub mod accel;
pub mod core;
pub mod cpu;
pub mod pal;

pub use accel::cuda::{
    CublasLtApiVTable, CublasLtEpilogue, CublasLtScaleMode, CudaBlasService, CudaBuffer, CudaCompiledKernel,
    CudaDevice,
    CudaDriverApiVTable, CudaError, CudaEventSlot, CudaFftService, CudaGraphExec,
    CudaGraphService, CudaGreenContextCarveout, CudaPrimaryContext, CudaQuantGemvEngine,
    CudaStream, CudaVmmService, CufftApiVTable, NvrtcCompiler, VmmPhysHandle, VmmVaRange,
};
pub use accel::metal::{
    MetalApiVTable, MetalBuffer, MetalCompiledKernel, MetalDevice, MetalStream, MtlSize,
};
pub use accel::rocm::{
    HipDriverApiVTable, HiprtcCompiler, RocmBuffer, RocmCompiledKernel, RocmDevice, RocmStream,
};
pub use accel::tpu::{
    PjrtApiRaw, PjrtApiVTable, PjrtApiVersion, PjrtBufferDeleteArgs, PjrtBufferDestroyArgs,
    PjrtBufferOnDeviceSizeInBytesArgs, PjrtBufferToHostBufferArgs,
    PjrtClientAddressableDevicesArgs, PjrtClientBufferFromHostBufferArgs, PjrtClientCompileArgs,
    PjrtClientCreateArgs, PjrtClientDestroyArgs, PjrtClientPlatformNameArgs,
    PjrtDeviceDescriptionIdArgs, PjrtDeviceDescriptionKindArgs, PjrtDeviceDescriptionToStringArgs,
    PjrtDeviceGetDescriptionArgs, PjrtErrorDestroyArgs, PjrtErrorGetCodeArgs, PjrtErrorMessageArgs,
    PjrtEventAwaitArgs, PjrtEventDestroyArgs, PjrtEventErrorArgs, PjrtEventIsReadyArgs,
    PjrtExecuteOptions, PjrtLoadedExecutableDestroyArgs, PjrtLoadedExecutableExecuteArgs,
    PjrtPluginInitializeArgs, PjrtProgram, TpuBuffer, TpuCompiledExecutable, TpuDevice, TpuStream,
    PJRT_BUFFER_TYPE_BF16, PJRT_BUFFER_TYPE_F16, PJRT_BUFFER_TYPE_F32, PJRT_BUFFER_TYPE_U8,
    PJRT_HOST_BUFFER_SEMANTICS_IMMUTABLE_ONLY_DURING_CALL,
};
pub use accel::vulkan::{
    VulkanApiVTable, VulkanBuffer, VulkanCompiledKernel, VulkanDevice, VulkanStream,
};
pub use accel::{enumerate_all_devices, HalDeviceRegistry};
pub use core::{
    AllocHint, BlasEpilogueService, CapturedGraphExec, CompiledKernel, CopyEndpoint, DeviceAddr,
    DeviceBacking, DeviceBufMut, DeviceBufRef, DeviceBuffer, DeviceCapabilitiesSummary,
    DeviceCapabilitiesTable, DeviceExtensionSet, DeviceHandle, DeviceId, DeviceKind, EventFlags,
    ExecutionContext, ExecutionStream, FlashAttentionVersion, GemmEpilogue, GpuArchFamily,
    GpuArchProfile, GraphCaptureService, HalError, HalEventToken, HalResult, HardwareDevice,
    KernelArgs, KernelSpec, L2AccessPolicyWindow, L2AccessProperty, L2CacheCapabilities,
    LaunchGrid, MemoryCopyKind, NvrtcTargetResolution, NvrtcTargetResolver, PartitionId,
    StreamGenId, StreamId, StreamKey, StreamL2PinGuard, StreamLeaseKind, StreamPriority,
    SubBufferView,
};
pub use cpu::{
    blis_gemm_f32, Avx2FmaBackend, CpuBuffer, CpuCompiledKernel, CpuDevice, CpuIsaLevel,
    CpuJitEntryFn, CpuStream, CpuWorkStealingPool, DenormalGuard, DenormalMode,
    IsaCapabilityProbe, MaskedTailPolicy, NumaSlabAllocator, ScalarIsaBackend, SimdKernelVTable,
    SlabAllocation, SlabBacking, WorkStealingDeque, WxCodeBuffer, THP_THRESHOLD_BYTES,
};
pub use pal::{
    DriverProbeResult, DriverProbeSpec, DynamicLib, ForkEpochStamp, HugePagePolicy,
    LibrarySearchPolicy, LoaderError, NumaNodeId, OsMmapFile, OsPal, PalError, PathNormalizer,
    RawLibHandle, RawSymbolPtr, SymbolResolver,
};
