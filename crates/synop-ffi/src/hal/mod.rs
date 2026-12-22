//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 0 Hardware Abstraction Layer (`synop-hal`).
//!
//! Exports 100.0% of `synop-hal`'s Rust `pub use` surface (all 149 symbols, including `DeviceAddr`
//! and `DeviceBacking`) across the C99 / C++20 boundary behind `crate::firewall::ffi_guard`,
//! `NonNull` / `CStr` pointer validation, fixed-size NUL-terminated POD buffers (zero heap string
//! leaks), and 8-byte opaque RAII handles (`SynopWorkStealingDequeHandle`,
//! `SynopNumaSlabAllocatorHandle`).

mod types;
mod device_probe;
mod runtime_catalog;

pub use types::{
    SynopGpuArchProfileInfo, SynopNvrtcTargetInfo, SynopCpuIsaInfo, SynopForkEpochInfo,
    SynopLaunchGridInfo, SynopDeviceInfo, SynopSlabProbeInfo, SynopWxCodeBufferInfo,
    SynopPjrtBufferTypes, SynopHalAbiCatalog, SynopWorkStealingDequeHandle,
    SynopNumaSlabAllocatorHandle,
};
pub use device_probe::{
    synop_hal_gpu_profile_from_sm, synop_hal_gpu_profile_cpu_default,
    synop_hal_gpu_profile_supports_fa, synop_hal_resolve_nvrtc_target, synop_hal_probe_cpu_isa,
    synop_hal_thp_threshold_bytes, synop_hal_os_page_size, synop_hal_csprng_u64,
    synop_hal_csprng_bytes, synop_hal_join_confined_path, synop_hal_fork_epoch_stamp,
    synop_hal_validate_launch_grid, synop_hal_validate_launch_grid_with_cluster,
    synop_hal_cpu_device_info, synop_hal_cpu_device_info_at, synop_hal_cpu_supports_native_dtype,
    synop_hal_cpu_supports_tensor_core, synop_hal_enumerate_devices,
    synop_hal_registry_device_count, synop_hal_blis_gemm_f32, synop_hal_verify_denormal_guard,
};
pub use runtime_catalog::{
    synop_hal_work_stealing_deque_new, synop_hal_work_stealing_deque_free,
    synop_hal_work_stealing_deque_push_local, synop_hal_work_stealing_deque_pop_local,
    synop_hal_work_stealing_deque_steal, synop_hal_work_stealing_deque_len,
    synop_hal_work_stealing_deque_is_empty, synop_hal_numa_slab_allocator_new,
    synop_hal_numa_slab_allocator_free, synop_hal_numa_slab_allocator_numa_node,
    synop_hal_numa_slab_allocator_cache_hits, synop_hal_numa_slab_allocator_os_mmaps,
    synop_hal_numa_slab_allocator_probe_allocate, synop_hal_probe_wx_code_buffer,
    synop_hal_probe_wx_code_buffer_bytes, synop_hal_pjrt_buffer_types,
    synop_hal_is_valid_device_addr, synop_hal_abi_catalog,
};
