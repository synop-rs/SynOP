#pragma once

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
#include "synop/synop_c_dist.h"
#include "synop/tensor.hpp"

namespace synop::dist {

namespace detail {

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

/// Strongly-typed placement discriminant matching `SYNOP_PLACEMENT_*`.
enum class PlacementKind : uint32_t {
    Shard = SYNOP_PLACEMENT_SHARD,
    Replicate = SYNOP_PLACEMENT_REPLICATE,
    Partial = SYNOP_PLACEMENT_PARTIAL,
};

// ============================================================================
// 1. 8-Byte Move-Only RAII `DeviceMesh`
// ============================================================================

class DeviceMesh {
public:
    DeviceMesh() noexcept : handle_(nullptr) {}
    explicit DeviceMesh(SynopDeviceMeshHandle* raw) noexcept : handle_(raw) {}

    DeviceMesh(DeviceMesh&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    DeviceMesh& operator=(DeviceMesh&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    DeviceMesh(const DeviceMesh&) = delete;
    DeviceMesh& operator=(const DeviceMesh&) = delete;

    ~DeviceMesh() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_dist_device_mesh_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopDeviceMeshHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopDeviceMeshHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<DeviceMesh> create(
        std::span<const uint32_t> mesh_shape,
        std::span<const std::string_view> dim_names
    ) {
        if (mesh_shape.size() != dim_names.size()) {
            return ErrorInfo::make(
                SYNOP_ERR_INVALID_ARG,
                "DeviceMesh mesh_shape and dim_names length mismatch"
            );
        }
        std::vector<std::string> owned_names;
        owned_names.reserve(dim_names.size());
        std::vector<const char*> c_names;
        c_names.reserve(dim_names.size());
        for (std::string_view sv : dim_names) {
            owned_names.emplace_back(sv);
        }
        for (const std::string& s : owned_names) {
            c_names.push_back(s.c_str());
        }
        SynopDeviceMeshHandle* raw = nullptr;
        const SynopStatus st = synop_dist_device_mesh_new(
            mesh_shape.data(), c_names.data(), mesh_shape.size(), &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return DeviceMesh(raw);
    }

    [[nodiscard]] Expected<uint32_t> ndim() const noexcept {
        uint32_t n = 0;
        const SynopStatus st = synop_dist_device_mesh_ndim(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<uint32_t> world_size() const noexcept {
        uint32_t w = 0;
        const SynopStatus st = synop_dist_device_mesh_world_size(handle_, &w);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return w;
    }

    [[nodiscard]] Expected<uint32_t> dim_size(std::string_view dim_name) const noexcept {
        char buf[128]{};
        if (!detail::copy_sv_to_cstr(dim_name, buf)) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "dim_name exceeds 127 bytes");
        }
        uint32_t sz = 0;
        const SynopStatus st = synop_dist_device_mesh_dim_size(handle_, buf, &sz);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return sz;
    }

    [[nodiscard]] Expected<std::vector<uint32_t>> coord_of(uint32_t global_rank) const {
        size_t len = 0;
        SynopStatus st = synop_dist_device_mesh_coord_of(handle_, global_rank, nullptr, 0, &len);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        std::vector<uint32_t> coords(len, 0);
        st = synop_dist_device_mesh_coord_of(
            handle_, global_rank, coords.data(), coords.size(), &len
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        coords.resize(len);
        return coords;
    }

    [[nodiscard]] Expected<uint32_t> global_rank_at(
        std::span<const uint32_t> coords
    ) const noexcept {
        uint32_t rank = 0;
        const SynopStatus st =
            synop_dist_device_mesh_global_rank_at(handle_, coords.data(), coords.size(), &rank);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return rank;
    }

    [[nodiscard]] Expected<std::vector<std::vector<uint32_t>>> axis_group_ranks(
        std::string_view dim_name
    ) const {
        char buf[128]{};
        if (!detail::copy_sv_to_cstr(dim_name, buf)) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "dim_name exceeds 127 bytes");
        }
        size_t num_groups = 0;
        size_t group_size = 0;
        SynopStatus st = synop_dist_device_mesh_axis_group_ranks(
            handle_, buf, nullptr, 0, &num_groups, &group_size
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        std::vector<uint32_t> flat(num_groups * group_size, 0);
        if (!flat.empty()) {
            st = synop_dist_device_mesh_axis_group_ranks(
                handle_, buf, flat.data(), flat.size(), &num_groups, &group_size
            );
            if (st != SYNOP_OK) {
                return ErrorInfo::from_last_error(st);
            }
        }
        std::vector<std::vector<uint32_t>> groups;
        groups.reserve(num_groups);
        for (size_t g = 0; g < num_groups; ++g) {
            const size_t base = g * group_size;
            groups.emplace_back(flat.begin() + static_cast<std::ptrdiff_t>(base),
                                flat.begin() + static_cast<std::ptrdiff_t>(base + group_size));
        }
        return groups;
    }

private:
    SynopDeviceMeshHandle* handle_;
};

static_assert(
    sizeof(DeviceMesh) == sizeof(void*),
    "synop::dist::DeviceMesh must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 2. 8-Byte Move-Only RAII `Placement`
// ============================================================================

class Placement {
public:
    Placement() noexcept : handle_(nullptr) {}
    explicit Placement(SynopPlacementHandle* raw) noexcept : handle_(raw) {}

    Placement(Placement&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    Placement& operator=(Placement&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    Placement(const Placement&) = delete;
    Placement& operator=(const Placement&) = delete;

    ~Placement() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_dist_placement_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopPlacementHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopPlacementHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<Placement> shard(uint32_t dim) noexcept {
        SynopPlacementHandle* raw = nullptr;
        const SynopStatus st = synop_dist_placement_shard(dim, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Placement(raw);
    }

    [[nodiscard]] static Expected<Placement> replicate() noexcept {
        SynopPlacementHandle* raw = nullptr;
        const SynopStatus st = synop_dist_placement_replicate(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Placement(raw);
    }

    [[nodiscard]] static Expected<Placement> partial(std::string_view reduce_op = "sum") noexcept {
        char buf[32]{};
        const char* ptr = nullptr;
        if (!reduce_op.empty()) {
            if (!detail::copy_sv_to_cstr(reduce_op, buf)) {
                return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "reduce_op exceeds 31 bytes");
            }
            ptr = buf;
        }
        SynopPlacementHandle* raw = nullptr;
        const SynopStatus st = synop_dist_placement_partial(ptr, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Placement(raw);
    }

    [[nodiscard]] Expected<PlacementKind> kind() const noexcept {
        uint32_t k = 0;
        const SynopStatus st = synop_dist_placement_kind(handle_, &k);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return static_cast<PlacementKind>(k);
    }

    [[nodiscard]] Expected<std::optional<uint32_t>> shard_dim() const noexcept {
        uint32_t d = 0;
        bool is_shard = false;
        const SynopStatus st = synop_dist_placement_shard_dim(handle_, &d, &is_shard);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        if (!is_shard) {
            return std::optional<uint32_t>{std::nullopt};
        }
        return std::optional<uint32_t>{d};
    }

private:
    SynopPlacementHandle* handle_;
};

static_assert(
    sizeof(Placement) == sizeof(void*),
    "synop::dist::Placement must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 3. 8-Byte Move-Only RAII `DTensor`
// ============================================================================

class DTensor {
public:
    DTensor() noexcept : handle_(nullptr) {}
    explicit DTensor(SynopDTensorHandle* raw) noexcept : handle_(raw) {}

    DTensor(DTensor&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    DTensor& operator=(DTensor&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    DTensor(const DTensor&) = delete;
    DTensor& operator=(const DTensor&) = delete;

    ~DTensor() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_dist_dtensor_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopDTensorHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopDTensorHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<DTensor> distribute(
        const DeviceMesh& mesh,
        const Tensor& global_tensor,
        std::span<const Placement* const> placements
    ) {
        std::vector<const SynopPlacementHandle*> raw_ps;
        raw_ps.reserve(placements.size());
        for (const Placement* p : placements) {
            raw_ps.push_back(p != nullptr ? p->raw_handle() : nullptr);
        }
        SynopDTensorHandle* raw = nullptr;
        const SynopStatus st = synop_dist_distribute_dtensor(
            mesh.raw_handle(), global_tensor.raw_handle(), raw_ps.data(), raw_ps.size(), &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return DTensor(raw);
    }

    [[nodiscard]] Expected<uint64_t> local_bytes_per_rank() const noexcept {
        uint64_t bytes = 0;
        const SynopStatus st = synop_dist_dtensor_local_bytes_per_rank(handle_, &bytes);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return bytes;
    }

    [[nodiscard]] Expected<size_t> shard_count() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_dist_dtensor_shard_count(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<Tensor> local_shard_at(size_t rank_idx) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_dist_dtensor_local_shard_at(handle_, rank_idx, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

private:
    SynopDTensorHandle* handle_;
};

static_assert(
    sizeof(DTensor) == sizeof(void*),
    "synop::dist::DTensor must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 4. 8-Byte Move-Only RAII Tensor-Parallel Modules
// ============================================================================

class ColwiseParallelLinear {
public:
    ColwiseParallelLinear() noexcept : handle_(nullptr) {}
    explicit ColwiseParallelLinear(SynopColwiseParallelLinearHandle* raw) noexcept
        : handle_(raw) {}

    ColwiseParallelLinear(ColwiseParallelLinear&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    ColwiseParallelLinear& operator=(ColwiseParallelLinear&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    ColwiseParallelLinear(const ColwiseParallelLinear&) = delete;
    ColwiseParallelLinear& operator=(const ColwiseParallelLinear&) = delete;

    ~ColwiseParallelLinear() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_dist_colwise_linear_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopColwiseParallelLinearHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopColwiseParallelLinearHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<ColwiseParallelLinear> from_full_weight(
        const DeviceMesh& mesh,
        std::string_view tp_dim_name,
        std::span<const float> w_full,
        uint32_t out_features,
        uint32_t in_features,
        bool sequence_parallel_input = false
    ) noexcept {
        char dim_buf[128]{};
        if (!detail::copy_sv_to_cstr(tp_dim_name, dim_buf)) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "tp_dim_name exceeds 127 bytes");
        }
        SynopColwiseParallelLinearHandle* raw = nullptr;
        const SynopStatus st = synop_dist_colwise_linear_from_full_weight(
            mesh.raw_handle(),
            dim_buf,
            w_full.data(),
            w_full.size(),
            out_features,
            in_features,
            sequence_parallel_input,
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ColwiseParallelLinear(raw);
    }

    [[nodiscard]] Expected<uint32_t> out_features_local() const noexcept {
        uint32_t n = 0;
        const SynopStatus st = synop_dist_colwise_linear_out_features_local(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<std::vector<Tensor>> forward(
        std::span<const Tensor* const> inputs
    ) const {
        std::vector<const SynopTensorHandle*> raw_in;
        raw_in.reserve(inputs.size());
        for (const Tensor* t : inputs) {
            raw_in.push_back(t != nullptr ? t->raw_handle() : nullptr);
        }
        std::vector<SynopTensorHandle*> raw_out(inputs.size(), nullptr);
        const SynopStatus st = synop_dist_colwise_linear_forward(
            handle_, raw_in.data(), raw_in.size(), raw_out.data()
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        std::vector<Tensor> outs;
        outs.reserve(raw_out.size());
        for (SynopTensorHandle* h : raw_out) {
            outs.emplace_back(h);
        }
        return outs;
    }

private:
    SynopColwiseParallelLinearHandle* handle_;
};

static_assert(
    sizeof(ColwiseParallelLinear) == sizeof(void*),
    "synop::dist::ColwiseParallelLinear must be an 8-byte zero-overhead RAII handle"
);

class RowwiseParallelLinear {
public:
    RowwiseParallelLinear() noexcept : handle_(nullptr) {}
    explicit RowwiseParallelLinear(SynopRowwiseParallelLinearHandle* raw) noexcept
        : handle_(raw) {}

    RowwiseParallelLinear(RowwiseParallelLinear&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    RowwiseParallelLinear& operator=(RowwiseParallelLinear&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    RowwiseParallelLinear(const RowwiseParallelLinear&) = delete;
    RowwiseParallelLinear& operator=(const RowwiseParallelLinear&) = delete;

    ~RowwiseParallelLinear() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_dist_rowwise_linear_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopRowwiseParallelLinearHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopRowwiseParallelLinearHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<RowwiseParallelLinear> from_full_weight(
        const DeviceMesh& mesh,
        std::string_view tp_dim_name,
        std::span<const float> w_full,
        uint32_t out_features,
        uint32_t in_features,
        bool sequence_parallel_output = false
    ) noexcept {
        char dim_buf[128]{};
        if (!detail::copy_sv_to_cstr(tp_dim_name, dim_buf)) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "tp_dim_name exceeds 127 bytes");
        }
        SynopRowwiseParallelLinearHandle* raw = nullptr;
        const SynopStatus st = synop_dist_rowwise_linear_from_full_weight(
            mesh.raw_handle(),
            dim_buf,
            w_full.data(),
            w_full.size(),
            out_features,
            in_features,
            sequence_parallel_output,
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return RowwiseParallelLinear(raw);
    }

    [[nodiscard]] Expected<uint32_t> in_features_local() const noexcept {
        uint32_t n = 0;
        const SynopStatus st = synop_dist_rowwise_linear_in_features_local(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<std::vector<Tensor>> forward(
        std::span<const Tensor* const> sharded_inputs
    ) const {
        std::vector<const SynopTensorHandle*> raw_in;
        raw_in.reserve(sharded_inputs.size());
        for (const Tensor* t : sharded_inputs) {
            raw_in.push_back(t != nullptr ? t->raw_handle() : nullptr);
        }
        std::vector<SynopTensorHandle*> raw_out(sharded_inputs.size(), nullptr);
        const SynopStatus st = synop_dist_rowwise_linear_forward(
            handle_, raw_in.data(), raw_in.size(), raw_out.data()
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        std::vector<Tensor> outs;
        outs.reserve(raw_out.size());
        for (SynopTensorHandle* h : raw_out) {
            outs.emplace_back(h);
        }
        return outs;
    }

private:
    SynopRowwiseParallelLinearHandle* handle_;
};

static_assert(
    sizeof(RowwiseParallelLinear) == sizeof(void*),
    "synop::dist::RowwiseParallelLinear must be an 8-byte zero-overhead RAII handle"
);

class TensorParallelMlp {
public:
    TensorParallelMlp() noexcept : handle_(nullptr) {}
    explicit TensorParallelMlp(SynopTensorParallelMlpHandle* raw) noexcept : handle_(raw) {}

    TensorParallelMlp(TensorParallelMlp&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    TensorParallelMlp& operator=(TensorParallelMlp&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    TensorParallelMlp(const TensorParallelMlp&) = delete;
    TensorParallelMlp& operator=(const TensorParallelMlp&) = delete;

    ~TensorParallelMlp() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_dist_tp_mlp_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopTensorParallelMlpHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopTensorParallelMlpHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<TensorParallelMlp> from_full_weights(
        const DeviceMesh& mesh,
        std::string_view tp_dim_name,
        std::span<const float> w1_full,
        std::span<const float> w2_full,
        uint32_t hidden_dim,
        uint32_t ffn_dim,
        bool sequence_parallel = false
    ) noexcept {
        char dim_buf[128]{};
        if (!detail::copy_sv_to_cstr(tp_dim_name, dim_buf)) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "tp_dim_name exceeds 127 bytes");
        }
        SynopTensorParallelMlpHandle* raw = nullptr;
        const SynopStatus st = synop_dist_tp_mlp_from_full_weights(
            mesh.raw_handle(),
            dim_buf,
            w1_full.data(),
            w1_full.size(),
            w2_full.data(),
            w2_full.size(),
            hidden_dim,
            ffn_dim,
            sequence_parallel,
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TensorParallelMlp(raw);
    }

    [[nodiscard]] Expected<std::vector<Tensor>> forward(
        std::span<const Tensor* const> inputs
    ) const {
        std::vector<const SynopTensorHandle*> raw_in;
        raw_in.reserve(inputs.size());
        for (const Tensor* t : inputs) {
            raw_in.push_back(t != nullptr ? t->raw_handle() : nullptr);
        }
        std::vector<SynopTensorHandle*> raw_out(inputs.size(), nullptr);
        const SynopStatus st = synop_dist_tp_mlp_forward(
            handle_, raw_in.data(), raw_in.size(), raw_out.data()
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        std::vector<Tensor> outs;
        outs.reserve(raw_out.size());
        for (SynopTensorHandle* h : raw_out) {
            outs.emplace_back(h);
        }
        return outs;
    }

private:
    SynopTensorParallelMlpHandle* handle_;
};

static_assert(
    sizeof(TensorParallelMlp) == sizeof(void*),
    "synop::dist::TensorParallelMlp must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 5. 8-Byte Move-Only RAII FSDP2 / 2D HSDP
// ============================================================================

class FullyShardConfig {
public:
    FullyShardConfig() noexcept : handle_(nullptr) {}
    explicit FullyShardConfig(SynopFullyShardConfigHandle* raw) noexcept : handle_(raw) {}

    FullyShardConfig(FullyShardConfig&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    FullyShardConfig& operator=(FullyShardConfig&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    FullyShardConfig(const FullyShardConfig&) = delete;
    FullyShardConfig& operator=(const FullyShardConfig&) = delete;

    ~FullyShardConfig() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_dist_fully_shard_config_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopFullyShardConfigHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopFullyShardConfigHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<FullyShardConfig> create(
        bool reshard_after_forward = true,
        bool cpu_offload = false,
        bool coalesce_all_gather = true,
        bool coalesce_reduce_scatter = true,
        uint32_t prefetch_depth = 1
    ) noexcept {
        SynopFullyShardConfigHandle* raw = nullptr;
        const SynopStatus st = synop_dist_fully_shard_config_new(
            reshard_after_forward,
            cpu_offload,
            coalesce_all_gather,
            coalesce_reduce_scatter,
            prefetch_depth,
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return FullyShardConfig(raw);
    }

private:
    SynopFullyShardConfigHandle* handle_;
};

static_assert(
    sizeof(FullyShardConfig) == sizeof(void*),
    "synop::dist::FullyShardConfig must be an 8-byte zero-overhead RAII handle"
);

class FullyShardedModel {
public:
    FullyShardedModel() noexcept : handle_(nullptr) {}
    explicit FullyShardedModel(SynopFullyShardedModelHandle* raw) noexcept : handle_(raw) {}

    FullyShardedModel(FullyShardedModel&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    FullyShardedModel& operator=(FullyShardedModel&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    FullyShardedModel(const FullyShardedModel&) = delete;
    FullyShardedModel& operator=(const FullyShardedModel&) = delete;

    ~FullyShardedModel() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_dist_fully_sharded_model_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopFullyShardedModelHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopFullyShardedModelHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<FullyShardedModel> create(
        const DeviceMesh& mesh,
        const FullyShardConfig& root_cfg
    ) noexcept {
        SynopFullyShardedModelHandle* raw = nullptr;
        const SynopStatus st =
            synop_dist_fully_sharded_model_new(mesh.raw_handle(), root_cfg.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return FullyShardedModel(raw);
    }

    [[nodiscard]] Expected<void> shard_mlp_unit(
        std::string_view name,
        uint32_t hidden_dim,
        uint32_t ffn_dim,
        std::span<const float> w1_init,
        std::span<const float> w2_init,
        const FullyShardConfig& cfg
    ) noexcept {
        char name_buf[128]{};
        if (!detail::copy_sv_to_cstr(name, name_buf)) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "unit name exceeds 127 bytes");
        }
        const SynopStatus st = synop_dist_fully_sharded_model_shard_mlp_unit(
            handle_,
            name_buf,
            hidden_dim,
            ffn_dim,
            w1_init.data(),
            w1_init.size(),
            w2_init.data(),
            w2_init.size(),
            cfg.raw_handle()
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<uint32_t> num_units() const noexcept {
        uint32_t n = 0;
        const SynopStatus st = synop_dist_fully_sharded_model_num_units(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<bool> is_hsdp_2d() const noexcept {
        bool v = false;
        const SynopStatus st = synop_dist_fully_sharded_model_is_hsdp_2d(handle_, &v);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return v;
    }

private:
    SynopFullyShardedModelHandle* handle_;
};

static_assert(
    sizeof(FullyShardedModel) == sizeof(void*),
    "synop::dist::FullyShardedModel must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 6. 8-Byte Move-Only RAII `DdpGroup` & `MagiSparsePlan`
// ============================================================================

class DdpGroup {
public:
    DdpGroup() noexcept : handle_(nullptr) {}
    explicit DdpGroup(SynopDdpGroupHandle* raw) noexcept : handle_(raw) {}

    DdpGroup(DdpGroup&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    DdpGroup& operator=(DdpGroup&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    DdpGroup(const DdpGroup&) = delete;
    DdpGroup& operator=(const DdpGroup&) = delete;

    ~DdpGroup() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_dist_ddp_group_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopDdpGroupHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopDdpGroupHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<DdpGroup> create(uint32_t world_size) noexcept {
        SynopDdpGroupHandle* raw = nullptr;
        const SynopStatus st = synop_dist_ddp_group_new(world_size, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return DdpGroup(raw);
    }

    [[nodiscard]] Expected<std::vector<Tensor>> sync_gradients(
        std::span<const Tensor* const> per_rank_grads
    ) const {
        std::vector<const SynopTensorHandle*> raw_in;
        raw_in.reserve(per_rank_grads.size());
        for (const Tensor* t : per_rank_grads) {
            raw_in.push_back(t != nullptr ? t->raw_handle() : nullptr);
        }
        std::vector<SynopTensorHandle*> raw_out(per_rank_grads.size(), nullptr);
        const SynopStatus st = synop_dist_ddp_group_sync_gradients(
            handle_, raw_in.data(), raw_in.size(), raw_out.data()
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        std::vector<Tensor> outs;
        outs.reserve(raw_out.size());
        for (SynopTensorHandle* h : raw_out) {
            outs.emplace_back(h);
        }
        return outs;
    }

private:
    SynopDdpGroupHandle* handle_;
};

static_assert(
    sizeof(DdpGroup) == sizeof(void*),
    "synop::dist::DdpGroup must be an 8-byte zero-overhead RAII handle"
);

class MagiSparsePlan {
public:
    MagiSparsePlan() noexcept : handle_(nullptr) {}
    explicit MagiSparsePlan(SynopMagiSparsePlanHandle* raw) noexcept : handle_(raw) {}

    MagiSparsePlan(MagiSparsePlan&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    MagiSparsePlan& operator=(MagiSparsePlan&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    MagiSparsePlan(const MagiSparsePlan&) = delete;
    MagiSparsePlan& operator=(const MagiSparsePlan&) = delete;

    ~MagiSparsePlan() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_dist_magisparse_plan_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopMagiSparsePlanHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopMagiSparsePlanHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<MagiSparsePlan> plan(
        std::span<const uint32_t> doc_lengths,
        uint32_t chunk_size,
        uint32_t cp_size,
        std::string_view policy = "min_heap",
        uint32_t ranks_per_node = 1
    ) noexcept {
        char pol_buf[64]{};
        const char* pol_ptr = nullptr;
        if (!policy.empty()) {
            if (!detail::copy_sv_to_cstr(policy, pol_buf)) {
                return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "policy exceeds 63 bytes");
            }
            pol_ptr = pol_buf;
        }
        SynopMagiSparsePlanHandle* raw = nullptr;
        const SynopStatus st = synop_dist_plan_magisparse_cp(
            doc_lengths.data(),
            doc_lengths.size(),
            chunk_size,
            cp_size,
            pol_ptr,
            ranks_per_node,
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return MagiSparsePlan(raw);
    }

    [[nodiscard]] Expected<uint32_t> cp_size() const noexcept {
        uint32_t v = 0;
        const SynopStatus st = synop_dist_magisparse_plan_cp_size(handle_, &v);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return v;
    }

    [[nodiscard]] Expected<uint32_t> total_tokens() const noexcept {
        uint32_t v = 0;
        const SynopStatus st = synop_dist_magisparse_plan_total_tokens(handle_, &v);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return v;
    }

    [[nodiscard]] Expected<double> flop_imbalance_ratio() const noexcept {
        double r = 0.0;
        const SynopStatus st = synop_dist_magisparse_plan_flop_imbalance_ratio(handle_, &r);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return r;
    }

private:
    SynopMagiSparsePlanHandle* handle_;
};

static_assert(
    sizeof(MagiSparsePlan) == sizeof(void*),
    "synop::dist::MagiSparsePlan must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 7. Top-Level Free Functions & 53-Symbol Runtime Catalog
// ============================================================================

struct PipelineScheduleSummary {
    size_t action_count{0};
    size_t peak_in_flight{0};
};

[[nodiscard]] inline Expected<PipelineScheduleSummary> pipeline_1f1b_schedule_len(
    uint32_t num_stages,
    uint32_t num_microbatches,
    uint32_t stage_idx
) noexcept {
    PipelineScheduleSummary out{};
    const SynopStatus st = synop_dist_pipeline_1f1b_schedule_len(
        num_stages, num_microbatches, stage_idx, &out.action_count, &out.peak_in_flight
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<std::vector<Tensor>> fsdp_shard_all_gather(
    uint32_t world_size,
    std::span<const int64_t> full_dims,
    std::span<const float> init_data
) {
    std::vector<SynopTensorHandle*> raw_out(world_size, nullptr);
    const SynopStatus st = synop_dist_fsdp_shard_all_gather(
        world_size,
        full_dims.data(),
        full_dims.size(),
        init_data.data(),
        init_data.size(),
        raw_out.data(),
        raw_out.size()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    std::vector<Tensor> outs;
    outs.reserve(raw_out.size());
    for (SynopTensorHandle* h : raw_out) {
        outs.emplace_back(h);
    }
    return outs;
}

[[nodiscard]] inline bool nccl_available() noexcept {
    return synop_dist_nccl_available();
}

[[nodiscard]] inline int32_t nccl_split_nocolor() noexcept {
    return synop_dist_nccl_split_nocolor();
}

[[nodiscard]] inline Expected<SynopDistRuntimeCatalog> runtime_catalog() noexcept {
    SynopDistRuntimeCatalog cat{};
    const SynopStatus st = synop_dist_runtime_catalog(&cat);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return cat;
}

} // namespace synop::dist
