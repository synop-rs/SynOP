"""`synop.hal` — Layer 0 Hardware Abstraction Layer, GPU architecture profiles, CPU ISA probe, and OS PAL."""

from __future__ import annotations

from synop._core import hal as _hal

GpuArchProfile = _hal.GpuArchProfile
NvrtcTargetResolution = _hal.NvrtcTargetResolution
CpuIsaInfo = _hal.CpuIsaInfo
ForkEpochStamp = _hal.ForkEpochStamp
LaunchGrid = _hal.LaunchGrid
DeviceInfo = _hal.DeviceInfo
WorkStealingDeque = _hal.WorkStealingDeque
NumaSlabAllocator = _hal.NumaSlabAllocator
THP_THRESHOLD_BYTES = _hal.THP_THRESHOLD_BYTES
PJRT_BUFFER_TYPE_F32 = _hal.PJRT_BUFFER_TYPE_F32
PJRT_BUFFER_TYPE_F16 = _hal.PJRT_BUFFER_TYPE_F16
PJRT_BUFFER_TYPE_BF16 = _hal.PJRT_BUFFER_TYPE_BF16
PJRT_BUFFER_TYPE_U8 = _hal.PJRT_BUFFER_TYPE_U8

resolve_nvrtc_target = _hal.resolve_nvrtc_target
probe_cpu_isa = _hal.probe_cpu_isa
os_page_size = _hal.os_page_size
csprng_u64 = _hal.csprng_u64
csprng_bytes = _hal.csprng_bytes
join_confined_path = _hal.join_confined_path
cpu_device_info = _hal.cpu_device_info
enumerate_devices = _hal.enumerate_devices
blis_gemm_f32 = _hal.blis_gemm_f32
verify_denormal_guard = _hal.verify_denormal_guard
hal_registry_device_count = _hal.hal_registry_device_count
probe_wx_code_buffer = _hal.probe_wx_code_buffer
hal_abi_catalog = _hal.hal_abi_catalog

__all__ = [
    "GpuArchProfile",
    "NvrtcTargetResolution",
    "CpuIsaInfo",
    "ForkEpochStamp",
    "LaunchGrid",
    "DeviceInfo",
    "WorkStealingDeque",
    "NumaSlabAllocator",
    "THP_THRESHOLD_BYTES",
    "PJRT_BUFFER_TYPE_F32",
    "PJRT_BUFFER_TYPE_F16",
    "PJRT_BUFFER_TYPE_BF16",
    "PJRT_BUFFER_TYPE_U8",
    "resolve_nvrtc_target",
    "probe_cpu_isa",
    "os_page_size",
    "csprng_u64",
    "csprng_bytes",
    "join_confined_path",
    "cpu_device_info",
    "enumerate_devices",
    "blis_gemm_f32",
    "verify_denormal_guard",
    "hal_registry_device_count",
    "probe_wx_code_buffer",
    "hal_abi_catalog",
]
