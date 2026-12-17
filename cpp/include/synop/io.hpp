#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "synop/expected.hpp"
#include "synop/synop_c.h"
#include "synop/synop_c_io.h"
#include "synop/tensor.hpp"

namespace synop::io {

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

[[nodiscard]] inline std::string_view tensor_name_view(
    const SynopGgufTensorInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.name, sizeof(info.name));
}

[[nodiscard]] inline std::string_view storage_format_view(
    const SynopGgufTensorInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.storage_format, sizeof(info.storage_format));
}

// ============================================================================
// 1. Safetensors v1 (`SafetensorsBundle` 8B RAII Handle & Serializer)
// ============================================================================

/// 8-byte move-only RAII wrapper around `SynopSafetensorsBundleHandle`.
class SafetensorsBundle {
public:
    SafetensorsBundle() noexcept : handle_(nullptr) {}
    explicit SafetensorsBundle(SynopSafetensorsBundleHandle* raw) noexcept : handle_(raw) {}

    SafetensorsBundle(SafetensorsBundle&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    SafetensorsBundle& operator=(SafetensorsBundle&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    SafetensorsBundle(const SafetensorsBundle&) = delete;
    SafetensorsBundle& operator=(const SafetensorsBundle&) = delete;

    ~SafetensorsBundle() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_io_bundle_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopSafetensorsBundleHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopSafetensorsBundleHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] Expected<size_t> len() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_io_bundle_len(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<std::string> key_at(size_t index) const {
        size_t key_len = 0;
        SynopStatus st = synop_io_bundle_key_at(handle_, index, nullptr, 0, &key_len);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        std::string out(key_len + 1, '\0');
        st = synop_io_bundle_key_at(handle_, index, out.data(), out.size(), &key_len);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.resize(key_len);
        return out;
    }

    [[nodiscard]] Expected<std::vector<std::string>> keys() const {
        auto n = len();
        if (!n) {
            return n.error();
        }
        std::vector<std::string> out;
        out.reserve(n.value());
        for (size_t i = 0; i < n.value(); ++i) {
            auto k = key_at(i);
            if (!k) {
                return k.error();
            }
            out.push_back(std::move(k.value()));
        }
        return out;
    }

    [[nodiscard]] Expected<Tensor> get_tensor(std::string_view name) const {
        std::string name_s(name);
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_io_bundle_get_tensor(handle_, name_s.c_str(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

private:
    SynopSafetensorsBundleHandle* handle_;
};

static_assert(
    sizeof(SafetensorsBundle) == sizeof(void*),
    "synop::io::SafetensorsBundle must be an 8-byte zero-overhead RAII handle"
);

[[nodiscard]] inline Expected<std::vector<uint8_t>> serialize_safetensors(
    std::span<const std::string_view> names,
    std::span<const Tensor* const> tensors,
    std::span<const std::pair<std::string_view, std::string_view>> metadata = {}
) {
    if (names.size() != tensors.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "names and tensors must have equal length");
    }
    std::vector<std::string> owned_names;
    owned_names.reserve(names.size());
    std::vector<const char*> name_ptrs;
    name_ptrs.reserve(names.size());
    for (std::string_view n : names) {
        owned_names.emplace_back(n);
        name_ptrs.push_back(owned_names.back().c_str());
    }
    std::vector<const SynopTensorHandle*> raw_tensors;
    raw_tensors.reserve(tensors.size());
    for (const Tensor* t : tensors) {
        raw_tensors.push_back(t != nullptr ? t->raw_handle() : nullptr);
    }
    std::vector<std::string> owned_mk;
    std::vector<std::string> owned_mv;
    std::vector<const char*> mk_ptrs;
    std::vector<const char*> mv_ptrs;
    owned_mk.reserve(metadata.size());
    owned_mv.reserve(metadata.size());
    mk_ptrs.reserve(metadata.size());
    mv_ptrs.reserve(metadata.size());
    for (const auto& [k, v] : metadata) {
        owned_mk.emplace_back(k);
        owned_mv.emplace_back(v);
        mk_ptrs.push_back(owned_mk.back().c_str());
        mv_ptrs.push_back(owned_mv.back().c_str());
    }
    size_t needed = 0;
    SynopStatus st = synop_io_serialize_safetensors(
        name_ptrs.data(),
        raw_tensors.data(),
        name_ptrs.size(),
        mk_ptrs.empty() ? nullptr : mk_ptrs.data(),
        mv_ptrs.empty() ? nullptr : mv_ptrs.data(),
        metadata.size(),
        nullptr,
        0,
        &needed
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    std::vector<uint8_t> bytes(needed, 0);
    if (needed > 0) {
        st = synop_io_serialize_safetensors(
            name_ptrs.data(),
            raw_tensors.data(),
            name_ptrs.size(),
            mk_ptrs.empty() ? nullptr : mk_ptrs.data(),
            mv_ptrs.empty() ? nullptr : mv_ptrs.data(),
            metadata.size(),
            bytes.data(),
            bytes.size(),
            &needed
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        bytes.resize(needed);
    }
    return bytes;
}

[[nodiscard]] inline Expected<SafetensorsBundle> deserialize_safetensors(
    std::span<const uint8_t> data
) noexcept {
    SynopSafetensorsBundleHandle* raw = nullptr;
    const SynopStatus st = synop_io_deserialize_safetensors(data.data(), data.size(), &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return SafetensorsBundle(raw);
}

[[nodiscard]] inline Expected<void> save_safetensors(
    std::string_view path,
    std::span<const std::string_view> names,
    std::span<const Tensor* const> tensors,
    std::span<const std::pair<std::string_view, std::string_view>> metadata = {}
) {
    if (names.size() != tensors.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "names and tensors must have equal length");
    }
    std::string path_s(path);
    std::vector<std::string> owned_names;
    owned_names.reserve(names.size());
    std::vector<const char*> name_ptrs;
    name_ptrs.reserve(names.size());
    for (std::string_view n : names) {
        owned_names.emplace_back(n);
        name_ptrs.push_back(owned_names.back().c_str());
    }
    std::vector<const SynopTensorHandle*> raw_tensors;
    raw_tensors.reserve(tensors.size());
    for (const Tensor* t : tensors) {
        raw_tensors.push_back(t != nullptr ? t->raw_handle() : nullptr);
    }
    std::vector<std::string> owned_mk;
    std::vector<std::string> owned_mv;
    std::vector<const char*> mk_ptrs;
    std::vector<const char*> mv_ptrs;
    owned_mk.reserve(metadata.size());
    owned_mv.reserve(metadata.size());
    mk_ptrs.reserve(metadata.size());
    mv_ptrs.reserve(metadata.size());
    for (const auto& [k, v] : metadata) {
        owned_mk.emplace_back(k);
        owned_mv.emplace_back(v);
        mk_ptrs.push_back(owned_mk.back().c_str());
        mv_ptrs.push_back(owned_mv.back().c_str());
    }
    const SynopStatus st = synop_io_save_safetensors(
        path_s.c_str(),
        name_ptrs.data(),
        raw_tensors.data(),
        name_ptrs.size(),
        mk_ptrs.empty() ? nullptr : mk_ptrs.data(),
        mv_ptrs.empty() ? nullptr : mv_ptrs.data(),
        metadata.size()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return {};
}

[[nodiscard]] inline Expected<SafetensorsBundle> load_safetensors(std::string_view path) {
    std::string path_s(path);
    SynopSafetensorsBundleHandle* raw = nullptr;
    const SynopStatus st = synop_io_load_safetensors(path_s.c_str(), &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return SafetensorsBundle(raw);
}

// ============================================================================
// 2. GGUF v3 (`GgufWriter` & `GgufFile` 8B RAII Handles + GGML Helpers)
// ============================================================================

[[nodiscard]] inline Expected<SynopGgmlConstants> ggml_constants() noexcept {
    SynopGgmlConstants out{};
    const SynopStatus st = synop_io_ggml_constants(&out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<std::optional<std::string>> ggml_type_to_storage_format(
    uint32_t ggml_type
) {
    size_t len = 0;
    bool found = false;
    SynopStatus st = synop_io_ggml_type_to_storage_format(ggml_type, nullptr, 0, &len, &found);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    if (!found) {
        return std::optional<std::string>{std::nullopt};
    }
    std::string out(len + 1, '\0');
    st = synop_io_ggml_type_to_storage_format(ggml_type, out.data(), out.size(), &len, &found);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    out.resize(len);
    return std::optional<std::string>{std::move(out)};
}

[[nodiscard]] inline Expected<std::optional<uint64_t>> ggml_tensor_byte_len(
    uint32_t ggml_type,
    uint64_t numel
) noexcept {
    uint64_t bytes = 0;
    bool found = false;
    const SynopStatus st = synop_io_ggml_tensor_byte_len(ggml_type, numel, &bytes, &found);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    if (!found) {
        return std::optional<uint64_t>{std::nullopt};
    }
    return std::optional<uint64_t>{bytes};
}

/// 8-byte move-only RAII wrapper around `SynopGgufWriterHandle`.
class GgufWriter {
public:
    GgufWriter() noexcept : handle_(nullptr) {}
    explicit GgufWriter(SynopGgufWriterHandle* raw) noexcept : handle_(raw) {}

    GgufWriter(GgufWriter&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    GgufWriter& operator=(GgufWriter&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    GgufWriter(const GgufWriter&) = delete;
    GgufWriter& operator=(const GgufWriter&) = delete;

    ~GgufWriter() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_io_gguf_writer_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopGgufWriterHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopGgufWriterHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<GgufWriter> create() noexcept {
        SynopGgufWriterHandle* raw = nullptr;
        const SynopStatus st = synop_io_gguf_writer_new(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return GgufWriter(raw);
    }

    [[nodiscard]] Expected<void> add_meta_str(std::string_view key, std::string_view val) {
        std::string k(key);
        std::string v(val);
        const SynopStatus st = synop_io_gguf_writer_add_meta_str(handle_, k.c_str(), v.c_str());
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> add_meta_u32(std::string_view key, uint32_t val) {
        std::string k(key);
        const SynopStatus st = synop_io_gguf_writer_add_meta_u32(handle_, k.c_str(), val);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> add_meta_f32(std::string_view key, float val) {
        std::string k(key);
        const SynopStatus st = synop_io_gguf_writer_add_meta_f32(handle_, k.c_str(), val);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> add_meta_bool(std::string_view key, bool val) {
        std::string k(key);
        const SynopStatus st = synop_io_gguf_writer_add_meta_bool(handle_, k.c_str(), val);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> add_dense_tensor(std::string_view name, const Tensor& tensor) {
        std::string n(name);
        const SynopStatus st =
            synop_io_gguf_writer_add_dense_tensor(handle_, n.c_str(), tensor.raw_handle());
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<std::vector<uint8_t>> finish_bytes() const {
        size_t needed = 0;
        SynopStatus st = synop_io_gguf_writer_finish_bytes(handle_, nullptr, 0, &needed);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        std::vector<uint8_t> bytes(needed, 0);
        if (needed > 0) {
            st = synop_io_gguf_writer_finish_bytes(handle_, bytes.data(), bytes.size(), &needed);
            if (st != SYNOP_OK) {
                return ErrorInfo::from_last_error(st);
            }
            bytes.resize(needed);
        }
        return bytes;
    }

    [[nodiscard]] Expected<void> save(std::string_view path) const {
        std::string p(path);
        const SynopStatus st = synop_io_gguf_writer_save(handle_, p.c_str());
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

private:
    SynopGgufWriterHandle* handle_;
};

static_assert(
    sizeof(GgufWriter) == sizeof(void*),
    "synop::io::GgufWriter must be an 8-byte zero-overhead RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopGgufFileHandle`.
class GgufFile {
public:
    GgufFile() noexcept : handle_(nullptr) {}
    explicit GgufFile(SynopGgufFileHandle* raw) noexcept : handle_(raw) {}

    GgufFile(GgufFile&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    GgufFile& operator=(GgufFile&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    ~GgufFile() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_io_gguf_file_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopGgufFileHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopGgufFileHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<GgufFile> parse(std::span<const uint8_t> data) noexcept {
        SynopGgufFileHandle* raw = nullptr;
        const SynopStatus st = synop_io_gguf_file_parse(data.data(), data.size(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return GgufFile(raw);
    }

    [[nodiscard]] static Expected<GgufFile> load(std::string_view path) {
        std::string p(path);
        SynopGgufFileHandle* raw = nullptr;
        const SynopStatus st = synop_io_gguf_file_load(p.c_str(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return GgufFile(raw);
    }

    [[nodiscard]] Expected<uint32_t> version() const noexcept {
        uint32_t v = 0;
        const SynopStatus st = synop_io_gguf_file_version(handle_, &v);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return v;
    }

    [[nodiscard]] Expected<size_t> data_section_offset() const noexcept {
        size_t off = 0;
        const SynopStatus st = synop_io_gguf_file_data_section_offset(handle_, &off);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return off;
    }

    [[nodiscard]] Expected<size_t> tensor_count() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_io_gguf_file_tensor_count(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<SynopGgufTensorInfo> tensor_info_at(size_t index) const noexcept {
        SynopGgufTensorInfo info{};
        const SynopStatus st = synop_io_gguf_file_tensor_info_at(handle_, index, &info);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return info;
    }

    [[nodiscard]] Expected<std::vector<uint8_t>> tensor_bytes(std::string_view name) const {
        std::string n(name);
        size_t needed = 0;
        SynopStatus st = synop_io_gguf_file_tensor_bytes(handle_, n.c_str(), nullptr, 0, &needed);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        std::vector<uint8_t> out(needed, 0);
        if (needed > 0) {
            st = synop_io_gguf_file_tensor_bytes(
                handle_, n.c_str(), out.data(), out.size(), &needed
            );
            if (st != SYNOP_OK) {
                return ErrorInfo::from_last_error(st);
            }
            out.resize(needed);
        }
        return out;
    }

private:
    SynopGgufFileHandle* handle_;
};

static_assert(
    sizeof(GgufFile) == sizeof(void*),
    "synop::io::GgufFile must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 3. Zero-Copy OS `MmapFile` (8B RAII Handle)
// ============================================================================

/// 8-byte move-only RAII wrapper around `SynopMmapFileHandle`.
class MmapFile {
public:
    MmapFile() noexcept : handle_(nullptr) {}
    explicit MmapFile(SynopMmapFileHandle* raw) noexcept : handle_(raw) {}

    MmapFile(MmapFile&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    MmapFile& operator=(MmapFile&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    MmapFile(const MmapFile&) = delete;
    MmapFile& operator=(const MmapFile&) = delete;

    ~MmapFile() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_io_mmap_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopMmapFileHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopMmapFileHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<MmapFile> open(std::string_view path) {
        std::string p(path);
        SynopMmapFileHandle* raw = nullptr;
        const SynopStatus st = synop_io_mmap_open(p.c_str(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return MmapFile(raw);
    }

    [[nodiscard]] Expected<size_t> len() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_io_mmap_len(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<bool> is_empty() const noexcept {
        bool empty = true;
        const SynopStatus st = synop_io_mmap_is_empty(handle_, &empty);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return empty;
    }

    [[nodiscard]] Expected<std::vector<uint8_t>> read_bytes(
        size_t offset = 0,
        size_t length = std::numeric_limits<size_t>::max()
    ) const {
        size_t needed = 0;
        SynopStatus st =
            synop_io_mmap_read_bytes(handle_, offset, length, nullptr, 0, &needed);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        std::vector<uint8_t> out(needed, 0);
        if (needed > 0) {
            st = synop_io_mmap_read_bytes(
                handle_, offset, length, out.data(), out.size(), &needed
            );
            if (st != SYNOP_OK) {
                return ErrorInfo::from_last_error(st);
            }
            out.resize(needed);
        }
        return out;
    }

private:
    SynopMmapFileHandle* handle_;
};

static_assert(
    sizeof(MmapFile) == sizeof(void*),
    "synop::io::MmapFile must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 4. Parallel DataLoader Samplers & 29-Symbol Format Catalog
// ============================================================================

[[nodiscard]] inline Expected<std::vector<uint32_t>> build_sample_indices(
    size_t dataset_len,
    std::string_view sampler = "sequential",
    uint64_t seed = 42,
    uint64_t epoch = 0,
    size_t world_size = 1,
    size_t rank = 0,
    bool shuffle = true,
    bool drop_last = false
) {
    char sampler_buf[64]{};
    const char* sampler_ptr = nullptr;
    if (!sampler.empty()) {
        if (!detail::copy_sv_to_cstr(sampler, sampler_buf)) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "sampler name exceeds 63 bytes");
        }
        sampler_ptr = sampler_buf;
    }
    size_t needed = 0;
    SynopStatus st = synop_io_build_sample_indices(
        dataset_len,
        sampler_ptr,
        seed,
        epoch,
        world_size,
        rank,
        shuffle,
        drop_last,
        nullptr,
        0,
        &needed
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    std::vector<uint32_t> out(needed, 0);
    if (needed > 0) {
        st = synop_io_build_sample_indices(
            dataset_len,
            sampler_ptr,
            seed,
            epoch,
            world_size,
            rank,
            shuffle,
            drop_last,
            out.data(),
            out.size(),
            &needed
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.resize(needed);
    }
    return out;
}

[[nodiscard]] inline Expected<std::vector<std::vector<uint32_t>>> parallel_batch_indices(
    size_t dataset_len,
    size_t batch_size = 32,
    size_t num_workers = 2,
    bool drop_last = false,
    std::string_view sampler = "sequential",
    uint64_t seed = 42,
    uint64_t epoch = 0
) {
    char sampler_buf[64]{};
    const char* sampler_ptr = nullptr;
    if (!sampler.empty()) {
        if (!detail::copy_sv_to_cstr(sampler, sampler_buf)) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "sampler name exceeds 63 bytes");
        }
        sampler_ptr = sampler_buf;
    }
    size_t flat_len = 0;
    size_t num_batches = 0;
    SynopStatus st = synop_io_parallel_batch_indices(
        dataset_len,
        batch_size,
        num_workers,
        drop_last,
        sampler_ptr,
        seed,
        epoch,
        nullptr,
        0,
        &flat_len,
        nullptr,
        0,
        &num_batches
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    std::vector<uint32_t> flat(flat_len, 0);
    std::vector<uint32_t> offsets(num_batches + 1, 0);
    if (num_batches > 0 || flat_len > 0) {
        st = synop_io_parallel_batch_indices(
            dataset_len,
            batch_size,
            num_workers,
            drop_last,
            sampler_ptr,
            seed,
            epoch,
            flat.empty() ? nullptr : flat.data(),
            flat.size(),
            &flat_len,
            offsets.data(),
            offsets.size(),
            &num_batches
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
    }
    std::vector<std::vector<uint32_t>> batches;
    batches.reserve(num_batches);
    for (size_t b = 0; b < num_batches; ++b) {
        const size_t start = static_cast<size_t>(offsets[b]);
        const size_t end = static_cast<size_t>(offsets[b + 1]);
        batches.emplace_back(flat.begin() + static_cast<std::ptrdiff_t>(start),
                             flat.begin() + static_cast<std::ptrdiff_t>(end));
    }
    return batches;
}

[[nodiscard]] inline Expected<SynopIoFormatCatalog> format_catalog() noexcept {
    SynopIoFormatCatalog cat{};
    const SynopStatus st = synop_io_format_catalog(&cat);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return cat;
}

} // namespace synop::io
