//! HAL Core IDs, 24B zero-pad `HalEventToken`, capability tables, errors, and dyn-compatible device traits (`051`–`052`).

pub mod device;
pub mod types;

pub use device::{
    CompiledKernel, CopyEndpoint, DeviceBufMut, DeviceBufRef, DeviceBuffer, DeviceExtensionSet,
    ExecutionStream, HardwareDevice, KernelArgs, KernelSpec, LaunchGrid, MemoryCopyKind,
};
pub use types::{
    AllocHint, DeviceAddr, DeviceBacking, DeviceCapabilitiesSummary, DeviceCapabilitiesTable,
    DeviceHandle, DeviceId, DeviceKind, EventFlags, ExecutionContext, FlashAttentionVersion,
    GpuArchFamily, GpuArchProfile, HalError, HalEventToken, HalResult, NvrtcTargetResolution,
    NvrtcTargetResolver, PartitionId, StreamGenId, StreamId, StreamKey, StreamLeaseKind,
    StreamPriority,
};
