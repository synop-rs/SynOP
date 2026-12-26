//! HAL Core IDs, 24B zero-pad `HalEventToken`, capability tables, errors, and dyn-compatible device traits (`051`–`052`).

pub mod device;
pub mod types;

pub use device::{
    BlasEpilogueService, CapturedGraphExec, CompiledKernel, CopyEndpoint, DeviceBufMut,
    DeviceBufRef, DeviceBuffer, DeviceExtensionSet, ExecutionStream, GemmEpilogue,
    GraphCaptureService, HardwareDevice, KernelArgs, KernelSpec, LaunchGrid, MemoryCopyKind,
    StreamL2PinGuard, SubBufferView,
};
pub use types::{
    AllocHint, DeviceAddr, DeviceBacking, DeviceCapabilitiesSummary, DeviceCapabilitiesTable,
    DeviceHandle, DeviceId, DeviceKind, EventFlags, ExecutionContext, FlashAttentionVersion,
    GpuArchFamily, GpuArchProfile, HalError, HalEventToken, HalResult, L2AccessPolicyWindow,
    L2AccessProperty, L2CacheCapabilities, NvrtcTargetResolution, NvrtcTargetResolver, PartitionId,
    StreamGenId, StreamId, StreamKey, StreamLeaseKind, StreamPriority,
};
