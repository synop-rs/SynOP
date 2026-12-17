#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "synop/expected.hpp"
#include "synop/synop_c.h"
#include "synop/synop_c_hal.h"

namespace synop::hal {

namespace detail {

[[nodiscard]] inline std::string_view fixed_cstr_view(
    const char* buf,
    size_t cap
) noexcept {
    if (buf == nullptr || cap == 0) {
        return {};
    }
    const void* nul = std::memchr(buf, '\0', cap);
    const size_t len = nul != nullptr
        ? static_cast<size_t>(static_cast<const char*>(nul) - buf)
        : cap;
    return std::string_view(buf, len);
}

template <size_t N>
[[nodiscard]] inline bool copy_sv_to_cstr(std::string_view sv, char (&dst)[N]) noexcept {
    if (sv.size() >= N) {
        return false;
    }
    if (!sv.empty()) {
        std::memcpy(dst, sv.data(), sv.size());
    }
    dst[sv.size()] = '\0';
    return true;
}

} // namespace detail

// ============================================================================
// Fixed-Buffer POD String-View Helpers
// ============================================================================

[[nodiscard]] inline std::string_view family_view(const SynopGpuArchProfileInfo& info) noexcept {
    return detail::fixed_cstr_view(info.family, sizeof(info.family));
}

[[nodiscard]] inline std::string_view preferred_fa_view(
    const SynopGpuArchProfileInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.preferred_fa, sizeof(info.preferred_fa));
}

[[nodiscard]] inline std::string_view arch_flag_view(const SynopNvrtcTargetInfo& info) noexcept {
    return detail::fixed_cstr_view(info.arch_flag, sizeof(info.arch_flag));
}

[[nodiscard]] inline std::string_view effective_fa_view(const SynopNvrtcTargetInfo& info) noexcept {
    return detail::fixed_cstr_view(info.effective_fa, sizeof(info.effective_fa));
}

[[nodiscard]] inline std::string_view detected_isa_view(const SynopCpuIsaInfo& info) noexcept {
    return detail::fixed_cstr_view(info.detected_isa, sizeof(info.detected_isa));
}

[[nodiscard]] inline std::string_view active_isa_view(const SynopCpuIsaInfo& info) noexcept {
    return detail::fixed_cstr_view(info.active_isa, sizeof(info.active_isa));
}

[[nodiscard]] inline std::string_view device_name_view(const SynopDeviceInfo& info) noexcept {
    return detail::fixed_cstr_view(info.name, sizeof(info.name));
}

[[nodiscard]] inline std::string_view device_kind_view(const SynopDeviceInfo& info) noexcept {
    return detail::fixed_cstr_view(info.kind, sizeof(info.kind));
}

[[nodiscard]] inline std::string_view slab_backing_view(const SynopSlabProbeInfo& info) noexcept {
    return detail::fixed_cstr_view(info.backing, sizeof(info.backing));
}

// ============================================================================
// 1. GPU Architecture Profile & NVRTC Target Resolver
// ============================================================================

[[nodiscard]] inline Expected<SynopGpuArchProfileInfo> gpu_profile_from_sm(
    uint32_t major,
    uint32_t minor
) noexcept {
    SynopGpuArchProfileInfo info{};
    const SynopStatus st = synop_hal_gpu_profile_from_sm(major, minor, &info);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return info;
}

[[nodiscard]] inline Expected<SynopGpuArchProfileInfo> gpu_profile_cpu_default() noexcept {
    SynopGpuArchProfileInfo info{};
    const SynopStatus st = synop_hal_gpu_profile_cpu_default(&info);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return info;
}

[[nodiscard]] inline Expected<bool> gpu_profile_supports_fa(
    uint32_t major,
    uint32_t minor,
    std::string_view fa_version
) noexcept {
    char fa_buf[128]{};
    if (!detail::copy_sv_to_cstr(fa_version, fa_buf)) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "fa_version exceeds 127 bytes");
    }
    bool supported = false;
    const SynopStatus st = synop_hal_gpu_profile_supports_fa(major, minor, fa_buf, &supported);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return supported;
}

[[nodiscard]] inline Expected<SynopNvrtcTargetInfo> resolve_nvrtc_target(
    uint32_t major,
    uint32_t minor,
    int32_t toolkit_major,
    int32_t toolkit_minor
) noexcept {
    SynopNvrtcTargetInfo info{};
    const SynopStatus st =
        synop_hal_resolve_nvrtc_target(major, minor, toolkit_major, toolkit_minor, &info);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return info;
}

// ============================================================================
// 2. CPU ISA Capability Probe & OS PAL / CSPRNG / Path Firewall / Fork Epoch
// ============================================================================

[[nodiscard]] inline Expected<SynopCpuIsaInfo> probe_cpu_isa() noexcept {
    SynopCpuIsaInfo info{};
    const SynopStatus st = synop_hal_probe_cpu_isa(&info);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return info;
}

[[nodiscard]] inline size_t thp_threshold_bytes() noexcept {
    return synop_hal_thp_threshold_bytes();
}

[[nodiscard]] inline size_t os_page_size() noexcept {
    return synop_hal_os_page_size();
}

[[nodiscard]] inline Expected<uint64_t> csprng_u64() noexcept {
    uint64_t out = 0;
    const SynopStatus st = synop_hal_csprng_u64(&out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<void> csprng_bytes(std::span<uint8_t> out) noexcept {
    const SynopStatus st = synop_hal_csprng_bytes(out.data(), out.size());
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return {};
}

[[nodiscard]] inline Expected<std::vector<uint8_t>> csprng_bytes(size_t len) {
    std::vector<uint8_t> buf(len, 0);
    if (len > 0) {
        const SynopStatus st = synop_hal_csprng_bytes(buf.data(), buf.size());
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
    }
    return buf;
}

[[nodiscard]] inline Expected<std::string> join_confined_path(
    std::string_view base_dir,
    std::string_view rel_path
) {
    std::string base_s(base_dir);
    std::string rel_s(rel_path);
    std::string out(512, '\0');
    size_t needed = 0;
    SynopStatus st =
        synop_hal_join_confined_path(base_s.c_str(), rel_s.c_str(), out.data(), out.size(), &needed);
    if (st == SYNOP_ERR_INVALID_ARG && needed + 1 > out.size()) {
        out.assign(needed + 1, '\0');
        st = synop_hal_join_confined_path(
            base_s.c_str(), rel_s.c_str(), out.data(), out.size(), &needed
        );
    }
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    out.resize(needed);
    return out;
}

[[nodiscard]] inline Expected<SynopForkEpochInfo> fork_epoch_stamp() noexcept {
    SynopForkEpochInfo info{};
    const SynopStatus st = synop_hal_fork_epoch_stamp(&info);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return info;
}

// ============================================================================
// 3. Launch Grid Validation
// ============================================================================

[[nodiscard]] inline Expected<SynopLaunchGridInfo> validate_launch_grid(
    uint32_t gx,
    uint32_t gy,
    uint32_t gz,
    uint32_t bx,
    uint32_t by,
    uint32_t bz,
    uint32_t shared_mem = 0
) noexcept {
    SynopLaunchGridInfo info{};
    const SynopStatus st =
        synop_hal_validate_launch_grid(gx, gy, gz, bx, by, bz, shared_mem, &info);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return info;
}

[[nodiscard]] inline Expected<SynopLaunchGridInfo> validate_launch_grid(
    std::array<uint32_t, 3> grid,
    std::array<uint32_t, 3> block,
    uint32_t shared_mem = 0
) noexcept {
    return validate_launch_grid(
        grid[0], grid[1], grid[2], block[0], block[1], block[2], shared_mem
    );
}

[[nodiscard]] inline Expected<SynopLaunchGridInfo> validate_launch_grid_with_cluster(
    std::array<uint32_t, 3> grid,
    std::array<uint32_t, 3> block,
    std::array<uint16_t, 3> cluster,
    uint32_t shared_mem = 0
) noexcept {
    SynopLaunchGridInfo info{};
    const SynopStatus st = synop_hal_validate_launch_grid_with_cluster(
        grid[0],
        grid[1],
        grid[2],
        block[0],
        block[1],
        block[2],
        cluster[0],
        cluster[1],
        cluster[2],
        shared_mem,
        &info
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return info;
}

// ============================================================================
// 4. Device Enumeration, Capabilities & Registry
// ============================================================================

[[nodiscard]] inline Expected<SynopDeviceInfo> cpu_device_info() noexcept {
    SynopDeviceInfo info{};
    const SynopStatus st = synop_hal_cpu_device_info(&info);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return info;
}

[[nodiscard]] inline Expected<SynopDeviceInfo> cpu_device_info(uint32_t ordinal) noexcept {
    SynopDeviceInfo info{};
    const SynopStatus st = synop_hal_cpu_device_info_at(ordinal, &info);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return info;
}

[[nodiscard]] inline Expected<bool> cpu_supports_native_dtype(std::string_view dtype) noexcept {
    char dt_buf[64]{};
    if (!detail::copy_sv_to_cstr(dtype, dt_buf)) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "dtype exceeds 63 bytes");
    }
    bool supported = false;
    const SynopStatus st = synop_hal_cpu_supports_native_dtype(dt_buf, &supported);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return supported;
}

[[nodiscard]] inline Expected<bool> cpu_supports_tensor_core(std::string_view dtype) noexcept {
    char dt_buf[64]{};
    if (!detail::copy_sv_to_cstr(dtype, dt_buf)) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "dtype exceeds 63 bytes");
    }
    bool supported = false;
    const SynopStatus st = synop_hal_cpu_supports_tensor_core(dt_buf, &supported);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return supported;
}

[[nodiscard]] inline Expected<std::vector<SynopDeviceInfo>> enumerate_devices() {
    size_t count = 0;
    SynopStatus st = synop_hal_enumerate_devices(nullptr, 0, &count);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    std::vector<SynopDeviceInfo> devs(count);
    if (count > 0) {
        size_t written = 0;
        st = synop_hal_enumerate_devices(devs.data(), devs.size(), &written);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        devs.resize(written);
    }
    return devs;
}

[[nodiscard]] inline uint32_t registry_device_count() noexcept {
    return synop_hal_registry_device_count();
}

// ============================================================================
// 5. BLIS GEMM F32 & MXCSR DenormalGuard
// ============================================================================

[[nodiscard]] inline Expected<void> blis_gemm_f32(
    size_t m,
    size_t n,
    size_t k,
    float alpha,
    std::span<const float> a,
    std::span<const float> b,
    float beta,
    std::span<float> c_out
) noexcept {
    const SynopStatus st = synop_hal_blis_gemm_f32(
        m,
        n,
        k,
        alpha,
        a.data(),
        a.size(),
        b.data(),
        b.size(),
        beta,
        c_out.data(),
        c_out.size()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return {};
}

[[nodiscard]] inline Expected<bool> verify_denormal_guard() noexcept {
    bool ok = false;
    const SynopStatus st = synop_hal_verify_denormal_guard(&ok);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return ok;
}

// ============================================================================
// 6. 8-Byte Move-Only RAII `WorkStealingDeque`
// ============================================================================

/// 8-byte move-only RAII wrapper around Rust's lock-free Chase-Lev `WorkStealingDeque<u64>`.
class WorkStealingDeque {
public:
    WorkStealingDeque() noexcept : handle_(nullptr) {}
    explicit WorkStealingDeque(SynopWorkStealingDequeHandle* raw) noexcept : handle_(raw) {}

    WorkStealingDeque(WorkStealingDeque&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    WorkStealingDeque& operator=(WorkStealingDeque&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    WorkStealingDeque(const WorkStealingDeque&) = delete;
    WorkStealingDeque& operator=(const WorkStealingDeque&) = delete;

    ~WorkStealingDeque() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_hal_work_stealing_deque_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopWorkStealingDequeHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopWorkStealingDequeHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<WorkStealingDeque> create(size_t capacity = 64) noexcept {
        SynopWorkStealingDequeHandle* raw = nullptr;
        const SynopStatus st = synop_hal_work_stealing_deque_new(capacity, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return WorkStealingDeque(raw);
    }

    [[nodiscard]] Expected<void> push_local(uint64_t item) noexcept {
        const SynopStatus st = synop_hal_work_stealing_deque_push_local(handle_, item);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<std::optional<uint64_t>> pop_local() noexcept {
        uint64_t item = 0;
        bool has_item = false;
        const SynopStatus st = synop_hal_work_stealing_deque_pop_local(handle_, &item, &has_item);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        if (!has_item) {
            return std::optional<uint64_t>{std::nullopt};
        }
        return std::optional<uint64_t>{item};
    }

    [[nodiscard]] Expected<std::optional<uint64_t>> steal() noexcept {
        uint64_t item = 0;
        bool has_item = false;
        const SynopStatus st = synop_hal_work_stealing_deque_steal(handle_, &item, &has_item);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        if (!has_item) {
            return std::optional<uint64_t>{std::nullopt};
        }
        return std::optional<uint64_t>{item};
    }

    [[nodiscard]] Expected<size_t> len() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_hal_work_stealing_deque_len(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<bool> is_empty() const noexcept {
        bool empty = true;
        const SynopStatus st = synop_hal_work_stealing_deque_is_empty(handle_, &empty);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return empty;
    }

private:
    SynopWorkStealingDequeHandle* handle_;
};

static_assert(
    sizeof(WorkStealingDeque) == sizeof(void*),
    "synop::hal::WorkStealingDeque must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 7. 8-Byte Move-Only RAII `NumaSlabAllocator`
// ============================================================================

/// 8-byte move-only RAII wrapper around Rust's NUMA-aware `NumaSlabAllocator`.
class NumaSlabAllocator {
public:
    NumaSlabAllocator() noexcept : handle_(nullptr) {}
    explicit NumaSlabAllocator(SynopNumaSlabAllocatorHandle* raw) noexcept : handle_(raw) {}

    NumaSlabAllocator(NumaSlabAllocator&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    NumaSlabAllocator& operator=(NumaSlabAllocator&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    NumaSlabAllocator(const NumaSlabAllocator&) = delete;
    NumaSlabAllocator& operator=(const NumaSlabAllocator&) = delete;

    ~NumaSlabAllocator() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_hal_numa_slab_allocator_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopNumaSlabAllocatorHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopNumaSlabAllocatorHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<NumaSlabAllocator> create(uint16_t numa_node = 0) noexcept {
        SynopNumaSlabAllocatorHandle* raw = nullptr;
        const SynopStatus st = synop_hal_numa_slab_allocator_new(numa_node, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return NumaSlabAllocator(raw);
    }

    [[nodiscard]] Expected<uint16_t> numa_node() const noexcept {
        uint16_t node = 0;
        const SynopStatus st = synop_hal_numa_slab_allocator_numa_node(handle_, &node);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return node;
    }

    [[nodiscard]] Expected<uint64_t> cache_hits() const noexcept {
        uint64_t hits = 0;
        const SynopStatus st = synop_hal_numa_slab_allocator_cache_hits(handle_, &hits);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return hits;
    }

    [[nodiscard]] Expected<uint64_t> os_mmaps() const noexcept {
        uint64_t mmaps = 0;
        const SynopStatus st = synop_hal_numa_slab_allocator_os_mmaps(handle_, &mmaps);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return mmaps;
    }

    [[nodiscard]] Expected<SynopSlabProbeInfo> probe_allocate(
        size_t bytes,
        std::string_view huge_policy = "default",
        bool zero_init = true
    ) const noexcept {
        char pol_buf[64]{};
        const char* pol_ptr = nullptr;
        if (!huge_policy.empty()) {
            if (!detail::copy_sv_to_cstr(huge_policy, pol_buf)) {
                return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "huge_policy exceeds 63 bytes");
            }
            pol_ptr = pol_buf;
        }
        SynopSlabProbeInfo info{};
        const SynopStatus st = synop_hal_numa_slab_allocator_probe_allocate(
            handle_, bytes, pol_ptr, zero_init, &info
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return info;
    }

private:
    SynopNumaSlabAllocatorHandle* handle_;
};

static_assert(
    sizeof(NumaSlabAllocator) == sizeof(void*),
    "synop::hal::NumaSlabAllocator must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 8. W^X Code Buffer Probe, PJRT Buffer Types, DeviceAddr & Full ABI Catalog
// ============================================================================

[[nodiscard]] inline Expected<SynopWxCodeBufferInfo> probe_wx_code_buffer() noexcept {
    SynopWxCodeBufferInfo info{};
    const SynopStatus st = synop_hal_probe_wx_code_buffer(&info);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return info;
}

[[nodiscard]] inline Expected<SynopWxCodeBufferInfo> probe_wx_code_buffer(
    std::span<const uint8_t> machine_code
) noexcept {
    SynopWxCodeBufferInfo info{};
    const SynopStatus st = synop_hal_probe_wx_code_buffer_bytes(
        machine_code.data(), machine_code.size(), &info
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return info;
}

[[nodiscard]] inline Expected<SynopPjrtBufferTypes> pjrt_buffer_types() noexcept {
    SynopPjrtBufferTypes out{};
    const SynopStatus st = synop_hal_pjrt_buffer_types(&out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline bool is_valid_device_addr(uint64_t addr) noexcept {
    return synop_hal_is_valid_device_addr(addr);
}

[[nodiscard]] inline Expected<SynopHalAbiCatalog> abi_catalog() noexcept {
    SynopHalAbiCatalog cat{};
    const SynopStatus st = synop_hal_abi_catalog(&cat);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return cat;
}

} // namespace synop::hal
