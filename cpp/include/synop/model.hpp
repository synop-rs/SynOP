#ifndef SYNOP_MODEL_HPP_
#define SYNOP_MODEL_HPP_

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
#include "synop/synop_c_model.h"
#include "synop/tensor.hpp"

namespace synop::model {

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

template <typename Fn>
[[nodiscard]] inline Expected<std::string> query_cstr(Fn&& fn) {
    size_t len = 0;
    SynopStatus st = fn(nullptr, 0, &len);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    std::string out(len + 1, '\0');
    st = fn(out.data(), out.size(), &len);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    out.resize(len);
    return out;
}

template <typename Fn>
[[nodiscard]] inline Expected<std::optional<std::string>> query_optional_cstr(Fn&& fn) {
    size_t len = 0;
    bool found = false;
    SynopStatus st = fn(nullptr, 0, &len, &found);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    if (!found) {
        return std::optional<std::string>{std::nullopt};
    }
    std::string out(len + 1, '\0');
    st = fn(out.data(), out.size(), &len, &found);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    out.resize(len);
    return std::optional<std::string>{std::move(out)};
}

} // namespace detail

// ============================================================================
// Fixed-Buffer POD String-View Helpers
// ============================================================================

[[nodiscard]] inline std::string_view model_type_view(
    const SynopModelHfConfigInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.model_type, sizeof(info.model_type));
}

[[nodiscard]] inline std::string_view model_id_view(
    const SynopModelCardInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.model_id, sizeof(info.model_id));
}

[[nodiscard]] inline std::string_view arch_family_view(
    const SynopModelCardInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.arch_family, sizeof(info.arch_family));
}

[[nodiscard]] inline std::string_view model_id_view(
    const SynopModelTopologyInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.model_id, sizeof(info.model_id));
}

[[nodiscard]] inline std::string_view forward_dtype_view(
    const SynopModelPrecisionScopeInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.forward_dtype, sizeof(info.forward_dtype));
}

[[nodiscard]] inline std::string_view backward_dtype_view(
    const SynopModelPrecisionScopeInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.backward_dtype, sizeof(info.backward_dtype));
}

[[nodiscard]] inline std::string_view accum_dtype_view(
    const SynopModelPrecisionScopeInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.accum_dtype, sizeof(info.accum_dtype));
}

[[nodiscard]] inline std::string_view weight_format_view(
    const SynopModelPrecisionPathInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.weight_format, sizeof(info.weight_format));
}

[[nodiscard]] inline std::string_view forward_dtype_view(
    const SynopModelPrecisionPathInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.forward_dtype, sizeof(info.forward_dtype));
}

[[nodiscard]] inline std::string_view accum_dtype_view(
    const SynopModelPrecisionPathInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.accum_dtype, sizeof(info.accum_dtype));
}

[[nodiscard]] inline std::string_view k_dtype_view(
    const SynopModelKvCachePrecisionInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.k_dtype, sizeof(info.k_dtype));
}

[[nodiscard]] inline std::string_view v_dtype_view(
    const SynopModelKvCachePrecisionInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.v_dtype, sizeof(info.v_dtype));
}

[[nodiscard]] inline std::string_view scale_dtype_view(
    const SynopModelKvCachePrecisionInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.scale_dtype, sizeof(info.scale_dtype));
}

[[nodiscard]] inline std::string_view encoder_role_view(
    const SynopModelModalitySpanHeaderInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.encoder_role, sizeof(info.encoder_role));
}

[[nodiscard]] inline std::string_view kind_view(
    const SynopModelModalitySpanHeaderInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.kind, sizeof(info.kind));
}

[[nodiscard]] inline std::string_view kind_view(
    const SynopModelEncoderProjectorBridgeInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.kind, sizeof(info.kind));
}

[[nodiscard]] inline std::string_view encoder_role_view(
    const SynopModelEncoderProjectorBridgeInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.encoder_role, sizeof(info.encoder_role));
}

[[nodiscard]] inline std::string_view projector_role_view(
    const SynopModelEncoderProjectorBridgeInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.projector_role, sizeof(info.projector_role));
}

[[nodiscard]] inline std::string_view target_role_view(
    const SynopModelEncoderProjectorBridgeInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.target_role, sizeof(info.target_role));
}

[[nodiscard]] inline std::string_view format_family_view(
    const SynopModelWeightSourceInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.format_family, sizeof(info.format_family));
}

// ============================================================================
// 1. HfConfig (8B Move-Only RAII Handle)
// ============================================================================

class HfConfig {
public:
    HfConfig() noexcept : handle_(nullptr) {}
    explicit HfConfig(SynopModelHfConfigHandle* raw) noexcept : handle_(raw) {}

    HfConfig(HfConfig&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    HfConfig& operator=(HfConfig&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    HfConfig(const HfConfig&) = delete;
    HfConfig& operator=(const HfConfig&) = delete;

    ~HfConfig() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_model_hf_config_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopModelHfConfigHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopModelHfConfigHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<HfConfig> from_json(std::string_view json) {
        std::string js(json);
        SynopModelHfConfigHandle* raw = nullptr;
        const SynopStatus st = synop_model_hf_config_from_json(js.c_str(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return HfConfig(raw);
    }

    [[nodiscard]] Expected<SynopModelHfConfigInfo> info() const noexcept {
        SynopModelHfConfigInfo out{};
        const SynopStatus st = synop_model_hf_config_info(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<std::string> architecture_at(size_t index) const {
        return detail::query_cstr([this, index](char* buf, size_t cap, size_t* len) {
            return synop_model_hf_config_architecture_at(handle_, index, buf, cap, len);
        });
    }

private:
    SynopModelHfConfigHandle* handle_;
};

static_assert(
    sizeof(HfConfig) == sizeof(void*),
    "synop::model::HfConfig must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 2. WeightBank, AdapterLayerWeights, AdapterBank, BoundModelRuntime (8B RAII)
// ============================================================================

class WeightBank {
public:
    WeightBank() noexcept : handle_(nullptr) {}
    explicit WeightBank(SynopModelWeightBankHandle* raw) noexcept : handle_(raw) {}

    WeightBank(WeightBank&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    WeightBank& operator=(WeightBank&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    WeightBank(const WeightBank&) = delete;
    WeightBank& operator=(const WeightBank&) = delete;

    ~WeightBank() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_model_weight_bank_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopModelWeightBankHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopModelWeightBankHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] Expected<uint64_t> epoch() const noexcept {
        uint64_t out = 0;
        const SynopStatus st = synop_model_weight_bank_epoch(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<uint64_t> total_physical_bytes() const noexcept {
        uint64_t out = 0;
        const SynopStatus st = synop_model_weight_bank_total_physical_bytes(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<bool> verify_complete() const noexcept {
        bool ok = false;
        const SynopStatus st = synop_model_weight_bank_verify_complete(handle_, &ok);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ok;
    }

private:
    SynopModelWeightBankHandle* handle_;
};

static_assert(
    sizeof(WeightBank) == sizeof(void*),
    "synop::model::WeightBank must be an 8-byte zero-overhead RAII handle"
);

class AdapterLayerWeights {
public:
    AdapterLayerWeights() noexcept : handle_(nullptr) {}
    explicit AdapterLayerWeights(SynopModelAdapterLayerWeightsHandle* raw) noexcept
        : handle_(raw) {}

    AdapterLayerWeights(AdapterLayerWeights&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    AdapterLayerWeights& operator=(AdapterLayerWeights&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    AdapterLayerWeights(const AdapterLayerWeights&) = delete;
    AdapterLayerWeights& operator=(const AdapterLayerWeights&) = delete;

    ~AdapterLayerWeights() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_model_adapter_layer_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopModelAdapterLayerWeightsHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopModelAdapterLayerWeightsHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<AdapterLayerWeights> lora(
        uint32_t path_index,
        const Tensor& lora_a,
        const Tensor& lora_b,
        uint16_t rank,
        float alpha = 16.0f
    ) noexcept {
        SynopModelAdapterLayerWeightsHandle* raw = nullptr;
        const SynopStatus st = synop_model_adapter_layer_lora(
            path_index, lora_a.raw_handle(), lora_b.raw_handle(), rank, alpha, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return AdapterLayerWeights(raw);
    }

    [[nodiscard]] static Expected<AdapterLayerWeights> steering(
        uint32_t path_index,
        const Tensor& vector,
        float alpha = 1.0f
    ) noexcept {
        SynopModelAdapterLayerWeightsHandle* raw = nullptr;
        const SynopStatus st =
            synop_model_adapter_layer_steering(path_index, vector.raw_handle(), alpha, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return AdapterLayerWeights(raw);
    }

    [[nodiscard]] Expected<Tensor> apply(const Tensor& base_weight) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_model_adapter_layer_apply(handle_, base_weight.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

private:
    SynopModelAdapterLayerWeightsHandle* handle_;
};

static_assert(
    sizeof(AdapterLayerWeights) == sizeof(void*),
    "synop::model::AdapterLayerWeights must be an 8-byte zero-overhead RAII handle"
);

class AdapterBank {
public:
    AdapterBank() noexcept : handle_(nullptr) {}
    explicit AdapterBank(SynopModelAdapterBankHandle* raw) noexcept : handle_(raw) {}

    AdapterBank(AdapterBank&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    AdapterBank& operator=(AdapterBank&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    AdapterBank(const AdapterBank&) = delete;
    AdapterBank& operator=(const AdapterBank&) = delete;

    ~AdapterBank() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_model_adapter_bank_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopModelAdapterBankHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopModelAdapterBankHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] Expected<uint32_t> adapter_count() const noexcept {
        uint32_t count = 0;
        const SynopStatus st = synop_model_adapter_bank_adapter_count(handle_, &count);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return count;
    }

    [[nodiscard]] Expected<uint64_t> register_adapter(
        uint32_t adapter_id,
        std::string_view name,
        std::string_view role,
        std::span<const AdapterLayerWeights* const> layers,
        std::string_view kind = "lora"
    ) const {
        std::string n(name);
        std::string r(role);
        std::string k(kind);
        std::vector<const SynopModelAdapterLayerWeightsHandle*> raw_layers;
        raw_layers.reserve(layers.size());
        for (const AdapterLayerWeights* layer : layers) {
            raw_layers.push_back(layer != nullptr ? layer->raw_handle() : nullptr);
        }
        uint64_t epoch = 0;
        const SynopStatus st = synop_model_adapter_bank_register_adapter(
            handle_,
            adapter_id,
            n.c_str(),
            r.c_str(),
            k.empty() ? nullptr : k.c_str(),
            raw_layers.empty() ? nullptr : raw_layers.data(),
            raw_layers.size(),
            &epoch
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return epoch;
    }

    [[nodiscard]] Expected<uint64_t> swap_active_adapter(
        std::optional<uint32_t> adapter_id
    ) const noexcept {
        uint64_t epoch = 0;
        const SynopStatus st = synop_model_adapter_bank_swap_active_adapter(
            handle_, adapter_id.has_value(), adapter_id.value_or(0u), &epoch
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return epoch;
    }

    [[nodiscard]] Expected<uint64_t> unload_adapter(uint32_t adapter_id) const noexcept {
        uint64_t epoch = 0;
        const SynopStatus st =
            synop_model_adapter_bank_unload_adapter(handle_, adapter_id, &epoch);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return epoch;
    }

private:
    SynopModelAdapterBankHandle* handle_;
};

static_assert(
    sizeof(AdapterBank) == sizeof(void*),
    "synop::model::AdapterBank must be an 8-byte zero-overhead RAII handle"
);

class BoundModelRuntime {
public:
    BoundModelRuntime() noexcept : handle_(nullptr) {}
    explicit BoundModelRuntime(SynopModelBoundRuntimeHandle* raw) noexcept : handle_(raw) {}

    BoundModelRuntime(BoundModelRuntime&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    BoundModelRuntime& operator=(BoundModelRuntime&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    BoundModelRuntime(const BoundModelRuntime&) = delete;
    BoundModelRuntime& operator=(const BoundModelRuntime&) = delete;

    ~BoundModelRuntime() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_model_bound_runtime_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopModelBoundRuntimeHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopModelBoundRuntimeHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] Expected<std::string> model_id() const {
        return detail::query_cstr([this](char* buf, size_t cap, size_t* len) {
            return synop_model_bound_runtime_model_id(handle_, buf, cap, len);
        });
    }

    [[nodiscard]] Expected<uint32_t> adapter_count() const noexcept {
        uint32_t count = 0;
        const SynopStatus st = synop_model_bound_runtime_adapter_count(handle_, &count);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return count;
    }

private:
    SynopModelBoundRuntimeHandle* handle_;
};

static_assert(
    sizeof(BoundModelRuntime) == sizeof(void*),
    "synop::model::BoundModelRuntime must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 3. PrecisionMapManager & ModelStateContainer (8B RAII)
// ============================================================================

class PrecisionMapManager {
public:
    PrecisionMapManager() noexcept : handle_(nullptr) {}
    explicit PrecisionMapManager(SynopModelPrecisionManagerHandle* raw) noexcept : handle_(raw) {}

    PrecisionMapManager(PrecisionMapManager&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    PrecisionMapManager& operator=(PrecisionMapManager&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    PrecisionMapManager(const PrecisionMapManager&) = delete;
    PrecisionMapManager& operator=(const PrecisionMapManager&) = delete;

    ~PrecisionMapManager() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_model_precision_manager_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopModelPrecisionManagerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopModelPrecisionManagerHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] Expected<uint64_t> guard_epoch() const noexcept {
        uint64_t epoch = 0;
        const SynopStatus st = synop_model_precision_manager_guard_epoch(handle_, &epoch);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return epoch;
    }

    [[nodiscard]] Expected<SynopModelPrecisionPathInfo> resolve_path(
        uint32_t path_index,
        std::string_view role = "backbone"
    ) const {
        std::string r(role);
        SynopModelPrecisionPathInfo out{};
        const SynopStatus st = synop_model_precision_manager_resolve_path(
            handle_, path_index, r.empty() ? nullptr : r.c_str(), &out
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

private:
    SynopModelPrecisionManagerHandle* handle_;
};

static_assert(
    sizeof(PrecisionMapManager) == sizeof(void*),
    "synop::model::PrecisionMapManager must be an 8-byte zero-overhead RAII handle"
);

class ModelStateContainer {
public:
    ModelStateContainer() noexcept : handle_(nullptr) {}
    explicit ModelStateContainer(SynopModelStateContainerHandle* raw) noexcept : handle_(raw) {}

    ModelStateContainer(ModelStateContainer&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    ModelStateContainer& operator=(ModelStateContainer&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    ModelStateContainer(const ModelStateContainer&) = delete;
    ModelStateContainer& operator=(const ModelStateContainer&) = delete;

    ~ModelStateContainer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_model_state_container_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopModelStateContainerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopModelStateContainerHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] Expected<SynopModelStateStampInfo> stamp() const noexcept {
        SynopModelStateStampInfo out{};
        const SynopStatus st = synop_model_state_container_stamp(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<uint64_t> advance_epoch(uint64_t expected_epoch) noexcept {
        uint64_t next = 0;
        const SynopStatus st =
            synop_model_state_container_advance_epoch(handle_, expected_epoch, &next);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return next;
    }

    [[nodiscard]] Expected<void> insert_spiking(
        std::string_view role,
        uint32_t slot_id,
        const Tensor& membrane_potential
    ) {
        std::string r(role);
        const SynopStatus st = synop_model_state_container_insert_spiking(
            handle_, r.c_str(), slot_id, membrane_potential.raw_handle()
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> insert_world_latent(
        std::string_view role,
        uint32_t slot_id,
        const Tensor& latent_z,
        uint64_t world_step = 0
    ) {
        std::string r(role);
        const SynopStatus st = synop_model_state_container_insert_world_latent(
            handle_, r.c_str(), slot_id, latent_z.raw_handle(), world_step
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> insert_control_window(
        std::string_view role,
        uint32_t slot_id,
        const Tensor& obs_window,
        const Tensor& action_chunk,
        uint32_t control_hz = 50,
        uint64_t tick = 0
    ) {
        std::string r(role);
        const SynopStatus st = synop_model_state_container_insert_control_window(
            handle_,
            r.c_str(),
            slot_id,
            obs_window.raw_handle(),
            action_chunk.raw_handle(),
            control_hz,
            tick
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> insert_denoising_trajectory(
        std::string_view role,
        uint32_t slot_id,
        const Tensor& noisy_latent,
        uint32_t total_steps = 10
    ) {
        std::string r(role);
        const SynopStatus st = synop_model_state_container_insert_denoising_trajectory(
            handle_, r.c_str(), slot_id, noisy_latent.raw_handle(), total_steps
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<uint32_t> insert_discrete_diffusion(
        std::string_view role,
        uint32_t slot_id,
        std::span<const uint32_t> prompt_tokens,
        size_t gen_len = 8,
        uint32_t mask_token_id = 0,
        uint32_t total_steps = 4
    ) {
        std::string r(role);
        uint32_t remaining = 0;
        const SynopStatus st = synop_model_state_container_insert_discrete_diffusion(
            handle_,
            r.c_str(),
            slot_id,
            prompt_tokens.data(),
            prompt_tokens.size(),
            gen_len,
            mask_token_id,
            total_steps,
            &remaining
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return remaining;
    }

    [[nodiscard]] Expected<void> insert_calibration_stats(
        std::string_view role,
        uint32_t slot_id,
        const Tensor& amax_tensor
    ) {
        std::string r(role);
        const SynopStatus st = synop_model_state_container_insert_calibration_stats(
            handle_, r.c_str(), slot_id, amax_tensor.raw_handle()
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<ModelStateContainer> fork_branch(bool deep = false) const noexcept {
        SynopModelStateContainerHandle* raw = nullptr;
        const SynopStatus st = synop_model_state_container_fork_branch(handle_, deep, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ModelStateContainer(raw);
    }

private:
    SynopModelStateContainerHandle* handle_;
};

static_assert(
    sizeof(ModelStateContainer) == sizeof(void*),
    "synop::model::ModelStateContainer must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 4. BuiltArchitecture & ArchitectureRegistry (8B RAII)
// ============================================================================

class BuiltArchitecture {
public:
    BuiltArchitecture() noexcept : handle_(nullptr) {}
    explicit BuiltArchitecture(SynopModelBuiltArchHandle* raw) noexcept : handle_(raw) {}

    BuiltArchitecture(BuiltArchitecture&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    BuiltArchitecture& operator=(BuiltArchitecture&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    BuiltArchitecture(const BuiltArchitecture&) = delete;
    BuiltArchitecture& operator=(const BuiltArchitecture&) = delete;

    ~BuiltArchitecture() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_model_built_arch_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopModelBuiltArchHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopModelBuiltArchHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] Expected<std::string> family_name() const {
        return detail::query_cstr([this](char* buf, size_t cap, size_t* len) {
            return synop_model_built_arch_family_name(handle_, buf, cap, len);
        });
    }

    [[nodiscard]] Expected<std::string> model_type() const {
        return detail::query_cstr([this](char* buf, size_t cap, size_t* len) {
            return synop_model_built_arch_model_type(handle_, buf, cap, len);
        });
    }

    [[nodiscard]] Expected<SynopModelCardInfo> card() const noexcept {
        SynopModelCardInfo out{};
        const SynopStatus st = synop_model_built_arch_card(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<SynopModelTopologyInfo> topology() const noexcept {
        SynopModelTopologyInfo out{};
        const SynopStatus st = synop_model_built_arch_topology(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<std::string> param_path_at(size_t index) const {
        return detail::query_cstr([this, index](char* buf, size_t cap, size_t* len) {
            return synop_model_built_arch_param_path_at(handle_, index, buf, cap, len);
        });
    }

    [[nodiscard]] Expected<std::string> canonical_param_path_at(size_t index) const {
        return detail::query_cstr([this, index](char* buf, size_t cap, size_t* len) {
            return synop_model_built_arch_canonical_param_path_at(handle_, index, buf, cap, len);
        });
    }

    [[nodiscard]] Expected<std::optional<std::string>> map_hf_key(std::string_view hf_key) const {
        std::string key(hf_key);
        return detail::query_optional_cstr(
            [this, &key](char* buf, size_t cap, size_t* len, bool* found) {
                return synop_model_built_arch_map_hf_key(
                    handle_, key.c_str(), buf, cap, len, found
                );
            }
        );
    }

    [[nodiscard]] Expected<Tensor> forward(
        const Tensor& input,
        std::string_view entry_role = "backbone"
    ) const {
        std::string role(entry_role);
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_model_built_arch_forward(
            handle_, input.raw_handle(), role.empty() ? nullptr : role.c_str(), &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    [[nodiscard]] Expected<PrecisionMapManager> precision_manager(
        std::string_view preset = "mixed_bf16"
    ) const {
        std::string p(preset);
        SynopModelPrecisionManagerHandle* raw = nullptr;
        const SynopStatus st = synop_model_built_arch_precision_manager(
            handle_, p.empty() ? nullptr : p.c_str(), &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return PrecisionMapManager(raw);
    }

    [[nodiscard]] Expected<WeightBank> create_weight_bank() const noexcept {
        SynopModelWeightBankHandle* raw = nullptr;
        const SynopStatus st = synop_model_built_arch_create_weight_bank(handle_, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return WeightBank(raw);
    }

    [[nodiscard]] Expected<AdapterBank> create_adapter_bank(
        const WeightBank& weight_bank,
        uint32_t max_resident = 64
    ) const noexcept {
        SynopModelAdapterBankHandle* raw = nullptr;
        const SynopStatus st = synop_model_built_arch_create_adapter_bank(
            handle_, weight_bank.raw_handle(), max_resident, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return AdapterBank(raw);
    }

    [[nodiscard]] Expected<BoundModelRuntime> create_bound_runtime(
        const AdapterBank& adapter_bank
    ) const noexcept {
        SynopModelBoundRuntimeHandle* raw = nullptr;
        const SynopStatus st = synop_model_built_arch_create_bound_runtime(
            handle_, adapter_bank.raw_handle(), &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return BoundModelRuntime(raw);
    }

    [[nodiscard]] Expected<ModelStateContainer> state_container() const noexcept {
        SynopModelStateContainerHandle* raw = nullptr;
        const SynopStatus st = synop_model_built_arch_state_container(handle_, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ModelStateContainer(raw);
    }

    [[nodiscard]] Expected<SynopModelWeightSourceInfo> inspect_weight_source(
        std::string_view format,
        std::span<const uint8_t> raw_bytes
    ) const {
        std::string fmt(format);
        SynopModelWeightSourceInfo out{};
        const SynopStatus st = synop_model_built_arch_inspect_weight_source(
            handle_, fmt.c_str(), raw_bytes.data(), raw_bytes.size(), &out
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

private:
    SynopModelBuiltArchHandle* handle_;
};

static_assert(
    sizeof(BuiltArchitecture) == sizeof(void*),
    "synop::model::BuiltArchitecture must be an 8-byte zero-overhead RAII handle"
);

class ArchitectureRegistry {
public:
    ArchitectureRegistry() noexcept : handle_(nullptr) {}
    explicit ArchitectureRegistry(SynopModelArchRegistryHandle* raw) noexcept : handle_(raw) {}

    ArchitectureRegistry(ArchitectureRegistry&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    ArchitectureRegistry& operator=(ArchitectureRegistry&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    ArchitectureRegistry(const ArchitectureRegistry&) = delete;
    ArchitectureRegistry& operator=(const ArchitectureRegistry&) = delete;

    ~ArchitectureRegistry() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_model_arch_registry_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopModelArchRegistryHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopModelArchRegistryHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<ArchitectureRegistry> with_builtins() noexcept {
        SynopModelArchRegistryHandle* raw = nullptr;
        const SynopStatus st = synop_model_arch_registry_with_builtins(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ArchitectureRegistry(raw);
    }

    [[nodiscard]] Expected<uint32_t> recipe_count() const noexcept {
        uint32_t count = 0;
        const SynopStatus st = synop_model_arch_registry_recipe_count(handle_, &count);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return count;
    }

    [[nodiscard]] Expected<bool> supports_model_type(std::string_view model_type) const {
        std::string mt(model_type);
        bool supported = false;
        const SynopStatus st =
            synop_model_arch_registry_supports_model_type(handle_, mt.c_str(), &supported);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return supported;
    }

    [[nodiscard]] Expected<BuiltArchitecture> build_from_json(
        std::string_view config_json,
        uint64_t seed = 42
    ) const {
        std::string js(config_json);
        SynopModelBuiltArchHandle* raw = nullptr;
        const SynopStatus st =
            synop_model_arch_registry_build_from_json(handle_, js.c_str(), seed, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return BuiltArchitecture(raw);
    }

    [[nodiscard]] Expected<BuiltArchitecture> build_from_config(
        const HfConfig& cfg,
        uint64_t seed = 42
    ) const noexcept {
        SynopModelBuiltArchHandle* raw = nullptr;
        const SynopStatus st =
            synop_model_arch_registry_build_from_config(handle_, cfg.raw_handle(), seed, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return BuiltArchitecture(raw);
    }

private:
    SynopModelArchRegistryHandle* handle_;
};

static_assert(
    sizeof(ArchitectureRegistry) == sizeof(void*),
    "synop::model::ArchitectureRegistry must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 5. Pure-Rust Multilingual Tokenizers (8B RAII)
// ============================================================================

class Tokenizer {
public:
    Tokenizer() noexcept : handle_(nullptr) {}
    explicit Tokenizer(SynopModelTokenizerHandle* raw) noexcept : handle_(raw) {}

    Tokenizer(Tokenizer&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    Tokenizer& operator=(Tokenizer&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    ~Tokenizer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_model_tokenizer_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopModelTokenizerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopModelTokenizerHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<Tokenizer> from_hf_json(std::string_view json) {
        std::string js(json);
        SynopModelTokenizerHandle* raw = nullptr;
        const SynopStatus st = synop_model_tokenizer_from_hf_json(js.c_str(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tokenizer(raw);
    }

    [[nodiscard]] static Expected<Tokenizer> byte_level_bpe(
        std::span<const std::pair<std::string_view, uint32_t>> vocab,
        std::span<const std::pair<std::string_view, std::string_view>> merges = {},
        std::span<const uint32_t> special_ids = {}
    ) {
        std::vector<std::string> owned_toks;
        std::vector<const char*> tok_ptrs;
        std::vector<uint32_t> ids;
        owned_toks.reserve(vocab.size());
        tok_ptrs.reserve(vocab.size());
        ids.reserve(vocab.size());
        for (const auto& [t, id] : vocab) {
            owned_toks.emplace_back(t);
            tok_ptrs.push_back(owned_toks.back().c_str());
            ids.push_back(id);
        }
        std::vector<std::string> owned_l;
        std::vector<std::string> owned_r;
        std::vector<const char*> l_ptrs;
        std::vector<const char*> r_ptrs;
        owned_l.reserve(merges.size());
        owned_r.reserve(merges.size());
        l_ptrs.reserve(merges.size());
        r_ptrs.reserve(merges.size());
        for (const auto& [l, r] : merges) {
            owned_l.emplace_back(l);
            owned_r.emplace_back(r);
            l_ptrs.push_back(owned_l.back().c_str());
            r_ptrs.push_back(owned_r.back().c_str());
        }
        SynopModelTokenizerHandle* raw = nullptr;
        const SynopStatus st = synop_model_tokenizer_byte_level_bpe_new(
            tok_ptrs.data(),
            ids.data(),
            tok_ptrs.size(),
            l_ptrs.empty() ? nullptr : l_ptrs.data(),
            r_ptrs.empty() ? nullptr : r_ptrs.data(),
            merges.size(),
            special_ids.empty() ? nullptr : special_ids.data(),
            special_ids.size(),
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tokenizer(raw);
    }

    [[nodiscard]] static Expected<Tokenizer> wordpiece(
        std::span<const std::pair<std::string_view, uint32_t>> vocab,
        std::string_view continuing_prefix = "##",
        std::span<const uint32_t> special_ids = {},
        bool lowercase = true
    ) {
        std::vector<std::string> owned_toks;
        std::vector<const char*> tok_ptrs;
        std::vector<uint32_t> ids;
        owned_toks.reserve(vocab.size());
        tok_ptrs.reserve(vocab.size());
        ids.reserve(vocab.size());
        for (const auto& [t, id] : vocab) {
            owned_toks.emplace_back(t);
            tok_ptrs.push_back(owned_toks.back().c_str());
            ids.push_back(id);
        }
        std::string prefix(continuing_prefix);
        SynopModelTokenizerHandle* raw = nullptr;
        const SynopStatus st = synop_model_tokenizer_wordpiece_new(
            tok_ptrs.data(),
            ids.data(),
            tok_ptrs.size(),
            prefix.c_str(),
            special_ids.empty() ? nullptr : special_ids.data(),
            special_ids.size(),
            lowercase,
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tokenizer(raw);
    }

    [[nodiscard]] static Expected<Tokenizer> unigram(
        std::span<const std::pair<std::string_view, double>> pieces,
        std::span<const uint32_t> special_ids = {},
        bool add_dummy_prefix = true
    ) {
        std::vector<std::string> owned_p;
        std::vector<const char*> p_ptrs;
        std::vector<double> scores;
        owned_p.reserve(pieces.size());
        p_ptrs.reserve(pieces.size());
        scores.reserve(pieces.size());
        for (const auto& [p, s] : pieces) {
            owned_p.emplace_back(p);
            p_ptrs.push_back(owned_p.back().c_str());
            scores.push_back(s);
        }
        SynopModelTokenizerHandle* raw = nullptr;
        const SynopStatus st = synop_model_tokenizer_unigram_new(
            p_ptrs.data(),
            scores.data(),
            p_ptrs.size(),
            special_ids.empty() ? nullptr : special_ids.data(),
            special_ids.size(),
            add_dummy_prefix,
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tokenizer(raw);
    }

    [[nodiscard]] Expected<std::string> algorithm_name() const {
        return detail::query_cstr([this](char* buf, size_t cap, size_t* len) {
            return synop_model_tokenizer_algorithm_name(handle_, buf, cap, len);
        });
    }

    [[nodiscard]] Expected<uint32_t> vocab_size() const noexcept {
        uint32_t sz = 0;
        const SynopStatus st = synop_model_tokenizer_vocab_size(handle_, &sz);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return sz;
    }

    [[nodiscard]] Expected<std::optional<uint32_t>> token_to_id(std::string_view token) const {
        std::string t(token);
        uint32_t id = 0;
        bool found = false;
        const SynopStatus st =
            synop_model_tokenizer_token_to_id(handle_, t.c_str(), &id, &found);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        if (!found) {
            return std::optional<uint32_t>{std::nullopt};
        }
        return std::optional<uint32_t>{id};
    }

    [[nodiscard]] Expected<std::optional<std::string>> id_to_token(uint32_t id) const {
        return detail::query_optional_cstr(
            [this, id](char* buf, size_t cap, size_t* len, bool* found) {
                return synop_model_tokenizer_id_to_token(handle_, id, buf, cap, len, found);
            }
        );
    }

    [[nodiscard]] Expected<bool> is_special_token(uint32_t id) const noexcept {
        bool is_spec = false;
        const SynopStatus st = synop_model_tokenizer_is_special_token(handle_, id, &is_spec);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return is_spec;
    }

    [[nodiscard]] Expected<std::vector<uint32_t>> encode(
        std::string_view text,
        bool add_special_tokens = true
    ) const {
        std::string t(text);
        size_t needed = 0;
        SynopStatus st = synop_model_tokenizer_encode(
            handle_, t.c_str(), add_special_tokens, nullptr, 0, &needed
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        std::vector<uint32_t> out(needed, 0);
        if (needed > 0) {
            st = synop_model_tokenizer_encode(
                handle_, t.c_str(), add_special_tokens, out.data(), out.size(), &needed
            );
            if (st != SYNOP_OK) {
                return ErrorInfo::from_last_error(st);
            }
            out.resize(needed);
        }
        return out;
    }

    [[nodiscard]] Expected<std::string> decode(
        std::span<const uint32_t> ids,
        bool skip_special_tokens = true
    ) const {
        return detail::query_cstr(
            [this, ids, skip_special_tokens](char* buf, size_t cap, size_t* len) {
                return synop_model_tokenizer_decode(
                    handle_, ids.data(), ids.size(), skip_special_tokens, buf, cap, len
                );
            }
        );
    }

private:
    SynopModelTokenizerHandle* handle_;
};

static_assert(
    sizeof(Tokenizer) == sizeof(void*),
    "synop::model::Tokenizer must be an 8-byte zero-overhead RAII handle"
);

class TokenizerRegistry {
public:
    TokenizerRegistry() noexcept : handle_(nullptr) {}
    explicit TokenizerRegistry(SynopModelTokenizerRegistryHandle* raw) noexcept : handle_(raw) {}

    TokenizerRegistry(TokenizerRegistry&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    TokenizerRegistry& operator=(TokenizerRegistry&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    TokenizerRegistry(const TokenizerRegistry&) = delete;
    TokenizerRegistry& operator=(const TokenizerRegistry&) = delete;

    ~TokenizerRegistry() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_model_tokenizer_registry_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopModelTokenizerRegistryHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopModelTokenizerRegistryHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<TokenizerRegistry> create() noexcept {
        SynopModelTokenizerRegistryHandle* raw = nullptr;
        const SynopStatus st = synop_model_tokenizer_registry_new(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TokenizerRegistry(raw);
    }

    [[nodiscard]] Expected<Tokenizer> load_hf_json(std::string_view json) const {
        std::string js(json);
        SynopModelTokenizerHandle* raw = nullptr;
        const SynopStatus st =
            synop_model_tokenizer_registry_load_hf_json(handle_, js.c_str(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tokenizer(raw);
    }

private:
    SynopModelTokenizerRegistryHandle* handle_;
};

static_assert(
    sizeof(TokenizerRegistry) == sizeof(void*),
    "synop::model::TokenizerRegistry must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 6. Modality Safety, Payloads, Codecs, Glob, Transforms, Mapper, Manifest & Builder
// ============================================================================

class ActionSafetyBounds {
public:
    ActionSafetyBounds() noexcept : handle_(nullptr) {}
    explicit ActionSafetyBounds(SynopModelActionSafetyBoundsHandle* raw) noexcept : handle_(raw) {}

    ActionSafetyBounds(ActionSafetyBounds&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    ActionSafetyBounds& operator=(ActionSafetyBounds&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    ActionSafetyBounds(const ActionSafetyBounds&) = delete;
    ActionSafetyBounds& operator=(const ActionSafetyBounds&) = delete;

    ~ActionSafetyBounds() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_model_action_safety_bounds_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopModelActionSafetyBoundsHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopModelActionSafetyBoundsHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<ActionSafetyBounds> create(
        std::span<const float> lower,
        std::span<const float> upper,
        std::optional<float> max_abs_delta = std::nullopt
    ) noexcept {
        if (lower.size() != upper.size()) {
            return ErrorInfo::make(
                SYNOP_ERR_INVALID_ARG, "lower and upper bounds must have equal length"
            );
        }
        SynopModelActionSafetyBoundsHandle* raw = nullptr;
        const SynopStatus st = synop_model_action_safety_bounds_new(
            lower.data(),
            upper.data(),
            lower.size(),
            max_abs_delta.has_value(),
            max_abs_delta.value_or(0.0f),
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ActionSafetyBounds(raw);
    }

    [[nodiscard]] Expected<Tensor> clamp(
        const Tensor& chunk,
        std::span<const float> prev_action = {}
    ) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_model_action_safety_bounds_clamp(
            handle_,
            chunk.raw_handle(),
            prev_action.empty() ? nullptr : prev_action.data(),
            prev_action.size(),
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

private:
    SynopModelActionSafetyBoundsHandle* handle_;
};

static_assert(
    sizeof(ActionSafetyBounds) == sizeof(void*),
    "synop::model::ActionSafetyBounds must be an 8-byte zero-overhead RAII handle"
);

class ModalityPayload {
public:
    ModalityPayload() noexcept : handle_(nullptr) {}
    explicit ModalityPayload(SynopModelModalityPayloadHandle* raw) noexcept : handle_(raw) {}

    ModalityPayload(ModalityPayload&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    ModalityPayload& operator=(ModalityPayload&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    ModalityPayload(const ModalityPayload&) = delete;
    ModalityPayload& operator=(const ModalityPayload&) = delete;

    ~ModalityPayload() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_model_modality_payload_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopModelModalityPayloadHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopModelModalityPayloadHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<ModalityPayload> create(
        std::string_view kind,
        const Tensor& primary
    ) {
        std::string k(kind);
        SynopModelModalityPayloadHandle* raw = nullptr;
        const SynopStatus st =
            synop_model_modality_payload_new(k.c_str(), primary.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ModalityPayload(raw);
    }

    [[nodiscard]] Expected<bool> validate() const noexcept {
        bool ok = false;
        const SynopStatus st = synop_model_modality_payload_validate(handle_, &ok);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ok;
    }

    [[nodiscard]] Expected<std::string> kind() const {
        return detail::query_cstr([this](char* buf, size_t cap, size_t* len) {
            return synop_model_modality_payload_kind(handle_, buf, cap, len);
        });
    }

private:
    SynopModelModalityPayloadHandle* handle_;
};

static_assert(
    sizeof(ModalityPayload) == sizeof(void*),
    "synop::model::ModalityPayload must be an 8-byte zero-overhead RAII handle"
);

class ModalityCodecRegistry {
public:
    ModalityCodecRegistry() noexcept : handle_(nullptr) {}
    explicit ModalityCodecRegistry(SynopModelModalityCodecRegistryHandle* raw) noexcept
        : handle_(raw) {}

    ModalityCodecRegistry(ModalityCodecRegistry&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    ModalityCodecRegistry& operator=(ModalityCodecRegistry&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    ModalityCodecRegistry(const ModalityCodecRegistry&) = delete;
    ModalityCodecRegistry& operator=(const ModalityCodecRegistry&) = delete;

    ~ModalityCodecRegistry() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_model_modality_codec_registry_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopModelModalityCodecRegistryHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopModelModalityCodecRegistryHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<ModalityCodecRegistry> create() noexcept {
        SynopModelModalityCodecRegistryHandle* raw = nullptr;
        const SynopStatus st = synop_model_modality_codec_registry_new(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ModalityCodecRegistry(raw);
    }

    [[nodiscard]] Expected<void> register_dense_f32_input(
        uint32_t id,
        std::string_view kind,
        uint32_t feature_dim
    ) const {
        std::string k(kind);
        const SynopStatus st = synop_model_modality_codec_registry_register_dense_f32_input(
            handle_, id, k.c_str(), feature_dim
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<bool> has_input_codec(std::string_view kind) const {
        std::string k(kind);
        bool has = false;
        const SynopStatus st =
            synop_model_modality_codec_registry_has_input_codec(handle_, k.c_str(), &has);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return has;
    }

private:
    SynopModelModalityCodecRegistryHandle* handle_;
};

static_assert(
    sizeof(ModalityCodecRegistry) == sizeof(void*),
    "synop::model::ModalityCodecRegistry must be an 8-byte zero-overhead RAII handle"
);

class PathGlobMatcher {
public:
    PathGlobMatcher() noexcept : handle_(nullptr) {}
    explicit PathGlobMatcher(SynopModelPathGlobMatcherHandle* raw) noexcept : handle_(raw) {}

    PathGlobMatcher(PathGlobMatcher&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    PathGlobMatcher& operator=(PathGlobMatcher&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    PathGlobMatcher(const PathGlobMatcher&) = delete;
    PathGlobMatcher& operator=(const PathGlobMatcher&) = delete;

    ~PathGlobMatcher() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_model_path_glob_matcher_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopModelPathGlobMatcherHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopModelPathGlobMatcherHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<PathGlobMatcher> compile(std::string_view pattern) {
        std::string p(pattern);
        SynopModelPathGlobMatcherHandle* raw = nullptr;
        const SynopStatus st = synop_model_path_glob_matcher_new(p.c_str(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return PathGlobMatcher(raw);
    }

    [[nodiscard]] Expected<std::string> pattern() const {
        return detail::query_cstr([this](char* buf, size_t cap, size_t* len) {
            return synop_model_path_glob_matcher_pattern(handle_, buf, cap, len);
        });
    }

    [[nodiscard]] Expected<bool> matches(std::string_view path) const {
        std::string p(path);
        bool matched = false;
        const SynopStatus st =
            synop_model_path_glob_matcher_matches(handle_, p.c_str(), &matched);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return matched;
    }

private:
    SynopModelPathGlobMatcherHandle* handle_;
};

static_assert(
    sizeof(PathGlobMatcher) == sizeof(void*),
    "synop::model::PathGlobMatcher must be an 8-byte zero-overhead RAII handle"
);

class ParamTransform {
public:
    ParamTransform() noexcept : handle_(nullptr) {}
    explicit ParamTransform(SynopModelParamTransformHandle* raw) noexcept : handle_(raw) {}

    ParamTransform(ParamTransform&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    ParamTransform& operator=(ParamTransform&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    ParamTransform(const ParamTransform&) = delete;
    ParamTransform& operator=(const ParamTransform&) = delete;

    ~ParamTransform() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_model_param_transform_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopModelParamTransformHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopModelParamTransformHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<ParamTransform> weight_norm(
        const Tensor& magnitude_g,
        int8_t dim = 0,
        float eps = 1e-12f
    ) noexcept {
        SynopModelParamTransformHandle* raw = nullptr;
        const SynopStatus st =
            synop_model_param_transform_weight_norm(magnitude_g.raw_handle(), dim, eps, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ParamTransform(raw);
    }

    [[nodiscard]] static Expected<ParamTransform> spectral_norm(
        const Tensor& u_vec,
        uint8_t power_iterations = 1,
        float eps = 1e-12f
    ) noexcept {
        SynopModelParamTransformHandle* raw = nullptr;
        const SynopStatus st = synop_model_param_transform_spectral_norm(
            u_vec.raw_handle(), power_iterations, eps, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ParamTransform(raw);
    }

    [[nodiscard]] static Expected<ParamTransform> semi_structured_2to4(
        const Tensor& mask_2_4,
        uint8_t inner_axis = 1
    ) noexcept {
        SynopModelParamTransformHandle* raw = nullptr;
        const SynopStatus st = synop_model_param_transform_semi_structured_2to4(
            mask_2_4.raw_handle(), inner_axis, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ParamTransform(raw);
    }

    [[nodiscard]] static Expected<ParamTransform> scale_shift(
        const Tensor& scale,
        const Tensor* shift = nullptr,
        int8_t axis = 0
    ) noexcept {
        SynopModelParamTransformHandle* raw = nullptr;
        const SynopStatus st = synop_model_param_transform_scale_shift(
            scale.raw_handle(), shift != nullptr ? shift->raw_handle() : nullptr, axis, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ParamTransform(raw);
    }

    [[nodiscard]] Expected<Tensor> apply(const Tensor& weight) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_model_param_transform_apply(handle_, weight.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

private:
    SynopModelParamTransformHandle* handle_;
};

static_assert(
    sizeof(ParamTransform) == sizeof(void*),
    "synop::model::ParamTransform must be an 8-byte zero-overhead RAII handle"
);

class WeightKeyMapper {
public:
    WeightKeyMapper() noexcept : handle_(nullptr) {}
    explicit WeightKeyMapper(SynopModelWeightKeyMapperHandle* raw) noexcept : handle_(raw) {}

    WeightKeyMapper(WeightKeyMapper&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    WeightKeyMapper& operator=(WeightKeyMapper&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    WeightKeyMapper(const WeightKeyMapper&) = delete;
    WeightKeyMapper& operator=(const WeightKeyMapper&) = delete;

    ~WeightKeyMapper() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_model_weight_key_mapper_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopModelWeightKeyMapperHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopModelWeightKeyMapperHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<WeightKeyMapper> create() noexcept {
        SynopModelWeightKeyMapperHandle* raw = nullptr;
        const SynopStatus st = synop_model_weight_key_mapper_new(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return WeightKeyMapper(raw);
    }

    [[nodiscard]] Expected<void> add_exact(std::string_view hf_key, std::string_view synop_key) {
        std::string hf(hf_key);
        std::string sy(synop_key);
        const SynopStatus st =
            synop_model_weight_key_mapper_add_exact(handle_, hf.c_str(), sy.c_str());
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> add_prefix(
        std::string_view hf_prefix,
        std::string_view synop_prefix
    ) {
        std::string hf(hf_prefix);
        std::string sy(synop_prefix);
        const SynopStatus st =
            synop_model_weight_key_mapper_add_prefix(handle_, hf.c_str(), sy.c_str());
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<uint32_t> rule_count() const noexcept {
        uint32_t count = 0;
        const SynopStatus st = synop_model_weight_key_mapper_rule_count(handle_, &count);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return count;
    }

    [[nodiscard]] Expected<std::optional<std::string>> map_hf_to_synop(
        std::string_view hf_key
    ) const {
        std::string k(hf_key);
        return detail::query_optional_cstr(
            [this, &k](char* buf, size_t cap, size_t* len, bool* found) {
                return synop_model_weight_key_mapper_map_hf_to_synop(
                    handle_, k.c_str(), buf, cap, len, found
                );
            }
        );
    }

    [[nodiscard]] Expected<std::optional<std::string>> map_synop_to_hf(
        std::string_view synop_key
    ) const {
        std::string k(synop_key);
        return detail::query_optional_cstr(
            [this, &k](char* buf, size_t cap, size_t* len, bool* found) {
                return synop_model_weight_key_mapper_map_synop_to_hf(
                    handle_, k.c_str(), buf, cap, len, found
                );
            }
        );
    }

private:
    SynopModelWeightKeyMapperHandle* handle_;
};

static_assert(
    sizeof(WeightKeyMapper) == sizeof(void*),
    "synop::model::WeightKeyMapper must be an 8-byte zero-overhead RAII handle"
);

class ShardedWeightManifest {
public:
    ShardedWeightManifest() noexcept : handle_(nullptr) {}
    explicit ShardedWeightManifest(SynopModelShardedManifestHandle* raw) noexcept : handle_(raw) {}

    ShardedWeightManifest(ShardedWeightManifest&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    ShardedWeightManifest& operator=(ShardedWeightManifest&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    ShardedWeightManifest(const ShardedWeightManifest&) = delete;
    ShardedWeightManifest& operator=(const ShardedWeightManifest&) = delete;

    ~ShardedWeightManifest() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_model_sharded_manifest_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopModelShardedManifestHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopModelShardedManifestHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<ShardedWeightManifest> create(
        std::string_view format_family,
        std::span<const std::string_view> shard_paths,
        std::span<const uint64_t> shard_byte_sizes,
        std::span<const std::array<uint8_t, 32>> shard_digests
    ) {
        if (shard_paths.size() != shard_byte_sizes.size() ||
            shard_paths.size() != shard_digests.size()) {
            return ErrorInfo::make(
                SYNOP_ERR_INVALID_ARG,
                "shard_paths, shard_byte_sizes, and shard_digests must have equal length"
            );
        }
        std::string fmt(format_family);
        std::vector<std::string> owned_paths;
        std::vector<const char*> path_ptrs;
        owned_paths.reserve(shard_paths.size());
        path_ptrs.reserve(shard_paths.size());
        for (std::string_view p : shard_paths) {
            owned_paths.emplace_back(p);
            path_ptrs.push_back(owned_paths.back().c_str());
        }
        std::vector<uint8_t> flat_digests;
        flat_digests.reserve(shard_digests.size() * 32);
        for (const auto& d : shard_digests) {
            flat_digests.insert(flat_digests.end(), d.begin(), d.end());
        }
        SynopModelShardedManifestHandle* raw = nullptr;
        const SynopStatus st = synop_model_sharded_manifest_new(
            fmt.c_str(),
            path_ptrs.data(),
            shard_byte_sizes.data(),
            flat_digests.data(),
            shard_paths.size(),
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ShardedWeightManifest(raw);
    }

    [[nodiscard]] Expected<uint32_t> shard_count() const noexcept {
        uint32_t count = 0;
        const SynopStatus st = synop_model_sharded_manifest_shard_count(handle_, &count);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return count;
    }

    [[nodiscard]] Expected<uint64_t> manifest_fingerprint() const noexcept {
        uint64_t fp = 0;
        const SynopStatus st = synop_model_sharded_manifest_fingerprint(handle_, &fp);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return fp;
    }

private:
    SynopModelShardedManifestHandle* handle_;
};

static_assert(
    sizeof(ShardedWeightManifest) == sizeof(void*),
    "synop::model::ShardedWeightManifest must be an 8-byte zero-overhead RAII handle"
);

class ModelGraphBuilder {
public:
    ModelGraphBuilder() noexcept : handle_(nullptr) {}
    explicit ModelGraphBuilder(SynopModelGraphBuilderHandle* raw) noexcept : handle_(raw) {}

    ModelGraphBuilder(ModelGraphBuilder&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    ModelGraphBuilder& operator=(ModelGraphBuilder&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    ModelGraphBuilder(const ModelGraphBuilder&) = delete;
    ModelGraphBuilder& operator=(const ModelGraphBuilder&) = delete;

    ~ModelGraphBuilder() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_model_graph_builder_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopModelGraphBuilderHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopModelGraphBuilderHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<ModelGraphBuilder> create(
        std::string_view model_id = "custom_dag",
        uint32_t hidden_size = 16
    ) {
        std::string mid(model_id);
        SynopModelGraphBuilderHandle* raw = nullptr;
        const SynopStatus st = synop_model_graph_builder_new(
            mid.empty() ? nullptr : mid.c_str(), hidden_size, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ModelGraphBuilder(raw);
    }

    [[nodiscard]] Expected<void> add_linear_subnet(
        std::string_view role,
        uint32_t in_features,
        uint32_t out_features,
        uint64_t seed = 42
    ) {
        std::string r(role);
        const SynopStatus st = synop_model_graph_builder_add_linear_subnet(
            handle_, r.c_str(), in_features, out_features, seed
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> connect_ports(
        std::string_view src_role,
        std::string_view src_port,
        std::string_view dst_role,
        std::string_view dst_port
    ) {
        std::string sr(src_role);
        std::string sp(src_port);
        std::string dr(dst_role);
        std::string dp(dst_port);
        const SynopStatus st = synop_model_graph_builder_connect_ports(
            handle_, sr.c_str(), sp.c_str(), dr.c_str(), dp.c_str()
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> pin_fp32_coord_path(std::string_view canonical_path) {
        std::string p(canonical_path);
        const SynopStatus st =
            synop_model_graph_builder_pin_fp32_coord_path(handle_, p.c_str());
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<SynopModelTopologyInfo> build_summary() noexcept {
        SynopModelTopologyInfo out{};
        const SynopStatus st = synop_model_graph_builder_build_summary(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

private:
    SynopModelGraphBuilderHandle* handle_;
};

static_assert(
    sizeof(ModelGraphBuilder) == sizeof(void*),
    "synop::model::ModelGraphBuilder must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 7. Stateless Free Functions & Full 138-Symbol Architecture Catalog
// ============================================================================

[[nodiscard]] inline Expected<SynopModelPrecisionScopeInfo> precision_scope_from_dtype(
    std::string_view forward_dtype
) {
    std::string dt(forward_dtype);
    SynopModelPrecisionScopeInfo out{};
    const SynopStatus st = synop_model_precision_scope_from_dtype(dt.c_str(), &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<std::vector<std::string>> all_quant_recipe_presets() {
    size_t count = 0;
    const SynopStatus st = synop_model_quant_recipe_preset_count(&count);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    std::vector<std::string> out;
    out.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        auto name = detail::query_cstr([i](char* buf, size_t cap, size_t* len) {
            return synop_model_quant_recipe_preset_at(i, buf, cap, len);
        });
        if (!name) {
            return name.error();
        }
        out.push_back(std::move(name.value()));
    }
    return out;
}

[[nodiscard]] inline Expected<SynopModelQatStePolicyInfo> qat_ste_policy_init(
    bool dual_axis = false,
    bool stochastic_bwd_rounding = false,
    bool clamp_grad_outside_range = true
) noexcept {
    SynopModelQatStePolicyInfo out{};
    const SynopStatus st = synop_model_qat_ste_policy_init(
        dual_axis, stochastic_bwd_rounding, clamp_grad_outside_range, &out
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<SynopModelKvCachePrecisionInfo> kv_cache_precision_spec_validate(
    std::string_view k_dtype,
    std::string_view v_dtype,
    std::string_view scale_dtype = "f32",
    std::string_view descale_granularity = "per_head",
    std::string_view k_scaling = "per_channel",
    std::string_view v_scaling = "per_channel",
    bool allow_fp8_qk_gemm = false,
    bool force_fp32_softmax_lse = true,
    uint16_t quant_group_size = 128
) {
    std::string kd(k_dtype);
    std::string vd(v_dtype);
    std::string sd(scale_dtype);
    std::string dg(descale_granularity);
    std::string ks(k_scaling);
    std::string vs(v_scaling);
    SynopModelKvCachePrecisionInfo out{};
    const SynopStatus st = synop_model_kv_cache_precision_spec_validate(
        kd.c_str(),
        vd.c_str(),
        sd.empty() ? nullptr : sd.c_str(),
        dg.empty() ? nullptr : dg.c_str(),
        ks.empty() ? nullptr : ks.c_str(),
        vs.empty() ? nullptr : vs.c_str(),
        allow_fp8_qk_gemm,
        force_fp32_softmax_lse,
        quant_group_size,
        &out
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<bool> modality_requires_fp32_coords(std::string_view kind) {
    std::string k(kind);
    bool required = false;
    const SynopStatus st = synop_model_modality_requires_fp32_coords(k.c_str(), &required);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return required;
}

[[nodiscard]] inline Expected<std::array<uint8_t, 32>> modality_hash(
    std::string_view kind,
    uint32_t codec_id,
    std::span<const int64_t> shape,
    std::string_view dtype_name,
    std::span<const uint8_t> raw_bytes
) {
    std::string k(kind);
    std::string dt(dtype_name);
    std::array<uint8_t, 32> digest{};
    const SynopStatus st = synop_model_modality_hash(
        k.c_str(),
        codec_id,
        shape.data(),
        shape.size(),
        dt.c_str(),
        raw_bytes.data(),
        raw_bytes.size(),
        digest.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return digest;
}

[[nodiscard]] inline Expected<std::array<uint8_t, 32>> blake2b_256(
    std::span<const uint8_t> data,
    const std::array<uint8_t, 16>* personalization = nullptr
) noexcept {
    std::array<uint8_t, 32> digest{};
    const SynopStatus st = synop_model_blake2b_256(
        data.data(),
        data.size(),
        personalization != nullptr ? personalization->data() : nullptr,
        digest.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return digest;
}

[[nodiscard]] inline Expected<SynopModelModalitySpanHeaderInfo> modality_span_header_init(
    uint32_t token_offset,
    uint32_t token_len,
    std::string_view encoder_role = "vision_encoder",
    std::string_view kind = "vision",
    uint8_t flags = 0
) {
    std::string er(encoder_role);
    std::string k(kind);
    SynopModelModalitySpanHeaderInfo out{};
    const SynopStatus st = synop_model_modality_span_header_init(
        token_offset,
        token_len,
        er.empty() ? nullptr : er.c_str(),
        k.empty() ? nullptr : k.c_str(),
        flags,
        &out
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<SynopModelEncoderProjectorBridgeInfo> encoder_projector_bridge_init(
    std::string_view kind,
    std::string_view encoder_role,
    std::string_view target_role,
    uint32_t output_dim,
    std::string_view projector_role = {},
    bool requires_fp32_coords = false
) {
    std::string k(kind);
    std::string er(encoder_role);
    std::string tr(target_role);
    std::string pr(projector_role);
    SynopModelEncoderProjectorBridgeInfo out{};
    const SynopStatus st = synop_model_encoder_projector_bridge_init(
        k.c_str(),
        er.c_str(),
        tr.c_str(),
        output_dim,
        pr.empty() ? nullptr : pr.c_str(),
        requires_fp32_coords,
        &out
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<std::string> gpt2_byte_to_unicode_at(uint8_t byte_val) {
    return detail::query_cstr([byte_val](char* buf, size_t cap, size_t* len) {
        return synop_model_gpt2_byte_to_unicode_at(byte_val, buf, cap, len);
    });
}

[[nodiscard]] inline Expected<std::string> parse_json_kind(std::string_view json) {
    std::string js(json);
    return detail::query_cstr([&js](char* buf, size_t cap, size_t* len) {
        return synop_model_parse_json_kind(js.c_str(), buf, cap, len);
    });
}

[[nodiscard]] inline Expected<size_t> builtin_recipe_count() noexcept {
    size_t count = 0;
    const SynopStatus st = synop_model_builtin_recipe_count(&count);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return count;
}

[[nodiscard]] inline Expected<std::string> builtin_recipe_family_at(size_t index) {
    return detail::query_cstr([index](char* buf, size_t cap, size_t* len) {
        return synop_model_builtin_recipe_family_at(index, buf, cap, len);
    });
}

struct RecipeSpec {
    std::string family_name;
    std::vector<std::string> supported_model_types;
};

[[nodiscard]] inline Expected<std::vector<RecipeSpec>> builtin_recipe_specs() {
    auto count = builtin_recipe_count();
    if (!count) {
        return count.error();
    }
    std::vector<RecipeSpec> specs;
    specs.reserve(count.value());
    for (size_t i = 0; i < count.value(); ++i) {
        auto fam = builtin_recipe_family_at(i);
        if (!fam) {
            return fam.error();
        }
        size_t mt_count = 0;
        const SynopStatus st = synop_model_builtin_recipe_model_type_count(i, &mt_count);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        std::vector<std::string> types;
        types.reserve(mt_count);
        for (size_t j = 0; j < mt_count; ++j) {
            auto mt = detail::query_cstr([i, j](char* buf, size_t cap, size_t* len) {
                return synop_model_builtin_recipe_model_type_at(i, j, buf, cap, len);
            });
            if (!mt) {
                return mt.error();
            }
            types.push_back(std::move(mt.value()));
        }
        specs.push_back(RecipeSpec{std::move(fam.value()), std::move(types)});
    }
    return specs;
}

[[nodiscard]] inline Expected<SynopModelArchitectureCatalog> architecture_catalog() noexcept {
    SynopModelArchitectureCatalog out{};
    const SynopStatus st = synop_model_architecture_catalog(&out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

} // namespace synop::model

#endif // SYNOP_MODEL_HPP_
