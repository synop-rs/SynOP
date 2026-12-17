/* Pure ISO C99 ABI subheader for SynOP Layer 0 HAL (`synop-hal`, 149/149 `pub use` parity).
 * Included inside `synop_c.h` after `SynopStatus` and `synop_abi.h` (or standalone).
 * Passes `gcc -std=c99 -Wall -Wextra -Werror -pedantic` and
 * `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`. */
#ifndef SYNOP_C_HAL_H_
#define SYNOP_C_HAL_H_

#ifndef SYNOP_C_H_
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "synop_c.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque 8-byte RAII handles owned by Rust (`libsynop_ffi`). */
typedef struct SynopWorkStealingDequeHandle SynopWorkStealingDequeHandle;
typedef struct SynopNumaSlabAllocatorHandle SynopNumaSlabAllocatorHandle;

/* Fixed-layout POD structs matching `crates/synop-ffi/src/hal.rs` `#[repr(C)]` exact byte sizes. */

typedef struct SynopGpuArchProfileInfo {
    uint32_t sm_arch;
    uint32_t max_smem_per_sm_bytes;
    uint32_t tmem_bytes_per_sm;
    uint8_t supports_bf16;
    uint8_t supports_cp_async;
    uint8_t supports_tma;
    uint8_t supports_cta_clusters;
    uint8_t supports_wgmma;
    uint8_t supports_tcgen05_tmem;
    uint8_t supports_sm120_block_scaled_mma;
    uint8_t supports_fp8_tensorcore;
    uint8_t supports_nvfp4_hw;
    uint8_t supports_mxfp_hw;
    uint8_t requires_arch_a_suffix;
    uint8_t _pad0;
    char family[48];
    char preferred_fa[48];
} SynopGpuArchProfileInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopGpuArchProfileInfo) == 120, "SynopGpuArchProfileInfo size");

typedef struct SynopNvrtcTargetInfo {
    uint32_t requested_sm;
    uint32_t resolved_sm;
    uint8_t clamped_by_toolkit;
    uint8_t _pad0[3];
    char arch_flag[64];
    char effective_fa[48];
} SynopNvrtcTargetInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopNvrtcTargetInfo) == 124, "SynopNvrtcTargetInfo size");

typedef struct SynopCpuIsaInfo {
    uint32_t vector_width_bytes;
    uint8_t forced_by_env;
    uint8_t has_fma;
    uint8_t has_f16c;
    uint8_t _pad0;
    char detected_isa[32];
    char active_isa[32];
} SynopCpuIsaInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopCpuIsaInfo) == 72, "SynopCpuIsaInfo size");

typedef struct SynopForkEpochInfo {
    uint64_t generation;
    uint32_t pid;
    uint8_t is_valid_in_current_process;
    uint8_t _pad0[3];
} SynopForkEpochInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopForkEpochInfo) == 16, "SynopForkEpochInfo size");

typedef struct SynopLaunchGridInfo {
    uint64_t total_threads;
    uint32_t grid[3];
    uint32_t block[3];
    uint32_t shared_mem_bytes;
    uint8_t has_cluster;
    uint8_t has_total_threads;
    uint8_t _pad0[2];
} SynopLaunchGridInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopLaunchGridInfo) == 40, "SynopLaunchGridInfo size");

typedef struct SynopDeviceInfo {
    uint64_t total_memory_bytes;
    uint64_t vmm_granularity_bytes;
    uint32_t device_id;
    uint32_t compute_major;
    uint32_t compute_minor;
    uint32_t warp_size;
    uint32_t compute_unit_count;
    uint32_t shared_mem_per_block_bytes;
    uint32_t cache_line_bytes;
    uint32_t device_kind_code;
    SynopGpuArchProfileInfo arch_profile;
    char name[128];
    char kind[24];
} SynopDeviceInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopDeviceInfo) == 320, "SynopDeviceInfo size");

typedef struct SynopSlabProbeInfo {
    uint64_t byte_len;
    uint64_t cache_hits;
    uint64_t os_mmaps;
    char backing[64];
} SynopSlabProbeInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopSlabProbeInfo) == 88, "SynopSlabProbeInfo size");

typedef struct SynopWxCodeBufferInfo {
    uint32_t code_len;
    uint32_t mapped_len;
    uint8_t is_sealed_exec;
    uint8_t _pad0[3];
} SynopWxCodeBufferInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopWxCodeBufferInfo) == 12, "SynopWxCodeBufferInfo size");

typedef struct SynopPjrtBufferTypes {
    int32_t f32;
    int32_t f16;
    int32_t bf16;
    int32_t u8;
} SynopPjrtBufferTypes;
SYNOP_STATIC_ASSERT(sizeof(SynopPjrtBufferTypes) == 16, "SynopPjrtBufferTypes size");

typedef struct SynopHalAbiCatalog {
    int32_t pjrt_buffer_type_f32;
    int32_t pjrt_buffer_type_f16;
    int32_t pjrt_buffer_type_bf16;
    int32_t pjrt_buffer_type_u8;
    int32_t pjrt_host_semantics_immutable;
    uint32_t cuda_vtable_bytes;
    uint32_t cublaslt_vtable_bytes;
    uint32_t cufft_vtable_bytes;
    uint32_t hip_vtable_bytes;
    uint32_t metal_vtable_bytes;
    uint32_t vulkan_vtable_bytes;
    uint32_t pjrt_vtable_bytes;
    uint32_t simd_vtable_bytes;
    uint32_t pub_use_symbol_count;
} SynopHalAbiCatalog;
SYNOP_STATIC_ASSERT(sizeof(SynopHalAbiCatalog) == 56, "SynopHalAbiCatalog size");

/* 1. GPU Architecture Profile & NVRTC Target Resolver */
SynopStatus synop_hal_gpu_profile_from_sm(
    uint32_t major,
    uint32_t minor,
    SynopGpuArchProfileInfo* out
);
SynopStatus synop_hal_gpu_profile_cpu_default(SynopGpuArchProfileInfo* out);
SynopStatus synop_hal_gpu_profile_supports_fa(
    uint32_t major,
    uint32_t minor,
    const char* fa_ver_cstr,
    bool* out_bool
);
SynopStatus synop_hal_resolve_nvrtc_target(
    uint32_t major,
    uint32_t minor,
    int32_t toolkit_major,
    int32_t toolkit_minor,
    SynopNvrtcTargetInfo* out
);

/* 2. CPU ISA Capability Probe & OS PAL / CSPRNG / Path Firewall / Fork Epoch */
SynopStatus synop_hal_probe_cpu_isa(SynopCpuIsaInfo* out);
size_t synop_hal_thp_threshold_bytes(void);
size_t synop_hal_os_page_size(void);
SynopStatus synop_hal_csprng_u64(uint64_t* out);
SynopStatus synop_hal_csprng_bytes(uint8_t* out_buf, size_t len);
SynopStatus synop_hal_join_confined_path(
    const char* base_cstr,
    const char* rel_cstr,
    char* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_hal_fork_epoch_stamp(SynopForkEpochInfo* out);

/* 3. Launch Grid Validation */
SynopStatus synop_hal_validate_launch_grid(
    uint32_t gx,
    uint32_t gy,
    uint32_t gz,
    uint32_t bx,
    uint32_t by,
    uint32_t bz,
    uint32_t shared_mem,
    SynopLaunchGridInfo* out
);
SynopStatus synop_hal_validate_launch_grid_with_cluster(
    uint32_t gx,
    uint32_t gy,
    uint32_t gz,
    uint32_t bx,
    uint32_t by,
    uint32_t bz,
    uint16_t cx,
    uint16_t cy,
    uint16_t cz,
    uint32_t shared_mem,
    SynopLaunchGridInfo* out
);

/* 4. Device Enumeration, Capabilities & Registry */
SynopStatus synop_hal_cpu_device_info(SynopDeviceInfo* out);
SynopStatus synop_hal_cpu_device_info_at(uint32_t ordinal, SynopDeviceInfo* out);
SynopStatus synop_hal_cpu_supports_native_dtype(const char* dtype_cstr, bool* out_bool);
SynopStatus synop_hal_cpu_supports_tensor_core(const char* dtype_cstr, bool* out_bool);
SynopStatus synop_hal_enumerate_devices(
    SynopDeviceInfo* out_buf,
    size_t cap,
    size_t* out_count
);
uint32_t synop_hal_registry_device_count(void);

/* 5. BLIS GEMM F32 & MXCSR DenormalGuard */
SynopStatus synop_hal_blis_gemm_f32(
    size_t m,
    size_t n,
    size_t k,
    float alpha,
    const float* a,
    size_t a_len,
    const float* b,
    size_t b_len,
    float beta,
    float* c_out,
    size_t c_len
);
SynopStatus synop_hal_verify_denormal_guard(bool* out_ok);

/* 6. Opaque 8B RAII Work-Stealing Deque */
SynopStatus synop_hal_work_stealing_deque_new(
    size_t capacity,
    SynopWorkStealingDequeHandle** out_handle
);
void synop_hal_work_stealing_deque_free(SynopWorkStealingDequeHandle* handle);
SynopStatus synop_hal_work_stealing_deque_push_local(
    SynopWorkStealingDequeHandle* handle,
    uint64_t item
);
SynopStatus synop_hal_work_stealing_deque_pop_local(
    SynopWorkStealingDequeHandle* handle,
    uint64_t* out_item,
    bool* out_has_item
);
SynopStatus synop_hal_work_stealing_deque_steal(
    SynopWorkStealingDequeHandle* handle,
    uint64_t* out_item,
    bool* out_has_item
);
SynopStatus synop_hal_work_stealing_deque_len(
    const SynopWorkStealingDequeHandle* handle,
    size_t* out_len
);
SynopStatus synop_hal_work_stealing_deque_is_empty(
    const SynopWorkStealingDequeHandle* handle,
    bool* out_empty
);

/* 7. Opaque 8B RAII NUMA Slab Allocator */
SynopStatus synop_hal_numa_slab_allocator_new(
    uint16_t numa_node,
    SynopNumaSlabAllocatorHandle** out_handle
);
void synop_hal_numa_slab_allocator_free(SynopNumaSlabAllocatorHandle* handle);
SynopStatus synop_hal_numa_slab_allocator_numa_node(
    const SynopNumaSlabAllocatorHandle* handle,
    uint16_t* out_node
);
SynopStatus synop_hal_numa_slab_allocator_cache_hits(
    const SynopNumaSlabAllocatorHandle* handle,
    uint64_t* out_hits
);
SynopStatus synop_hal_numa_slab_allocator_os_mmaps(
    const SynopNumaSlabAllocatorHandle* handle,
    uint64_t* out_mmaps
);
SynopStatus synop_hal_numa_slab_allocator_probe_allocate(
    const SynopNumaSlabAllocatorHandle* handle,
    size_t bytes,
    const char* huge_policy_cstr,
    bool zero_init,
    SynopSlabProbeInfo* out_info
);

/* 8. W^X Code Buffer Probe, PJRT Buffer Types, DeviceAddr & Full 149-Symbol Catalog */
SynopStatus synop_hal_probe_wx_code_buffer(SynopWxCodeBufferInfo* out);
SynopStatus synop_hal_probe_wx_code_buffer_bytes(
    const uint8_t* code,
    size_t code_len,
    SynopWxCodeBufferInfo* out
);
SynopStatus synop_hal_pjrt_buffer_types(SynopPjrtBufferTypes* out);
bool synop_hal_is_valid_device_addr(uint64_t addr);
SynopStatus synop_hal_abi_catalog(SynopHalAbiCatalog* out);

#ifdef __cplusplus
}
#endif

#endif /* SYNOP_C_HAL_H_ */
