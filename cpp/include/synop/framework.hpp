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
#include "synop/synop_c_framework.h"

namespace synop::framework {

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

struct MetricArrays {
    std::vector<std::string> owned_keys;
    std::vector<const char*> key_ptrs;
    std::vector<double> vals;

    explicit MetricArrays(std::span<const std::pair<std::string_view, double>> metrics) {
        owned_keys.reserve(metrics.size());
        key_ptrs.reserve(metrics.size());
        vals.reserve(metrics.size());
        for (const auto& [k, v] : metrics) {
            owned_keys.emplace_back(k);
            key_ptrs.push_back(owned_keys.back().c_str());
            vals.push_back(v);
        }
    }
};

} // namespace detail

enum class CallbackAction : uint32_t {
    Continue = SYNOP_CALLBACK_ACTION_CONTINUE,
    StopTraining = SYNOP_CALLBACK_ACTION_STOP,
};

struct MetricPair {
    std::string key;
    double value{0.0};
};

struct StepHistoryEntry {
    size_t step{0};
    std::vector<MetricPair> metrics;
};

[[nodiscard]] inline std::string_view metric_key_view(const SynopMetricEntry& e) noexcept {
    return detail::fixed_cstr_view(e.key, sizeof(e.key));
}

[[nodiscard]] inline std::string_view checkpoint_tag_view(
    const SynopCheckpointMetaInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.tag, sizeof(info.tag));
}

// ============================================================================
// 1. TrainConfig (8B Move-Only RAII Handle)
// ============================================================================

class TrainConfig {
public:
    TrainConfig() noexcept : handle_(nullptr) {}
    explicit TrainConfig(SynopTrainConfigHandle* raw) noexcept : handle_(raw) {}

    TrainConfig(TrainConfig&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    TrainConfig& operator=(TrainConfig&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    TrainConfig(const TrainConfig&) = delete;
    TrainConfig& operator=(const TrainConfig&) = delete;

    ~TrainConfig() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_framework_train_config_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopTrainConfigHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopTrainConfigHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<SynopTrainConfigInfo> default_info() noexcept {
        SynopTrainConfigInfo info{};
        const SynopStatus st = synop_framework_train_config_default_info(&info);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return info;
    }

    [[nodiscard]] static Expected<TrainConfig> create_default() noexcept {
        SynopTrainConfigHandle* raw = nullptr;
        const SynopStatus st = synop_framework_train_config_new(nullptr, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrainConfig(raw);
    }

    [[nodiscard]] static Expected<TrainConfig> create(
        const SynopTrainConfigInfo& info
    ) noexcept {
        SynopTrainConfigHandle* raw = nullptr;
        const SynopStatus st = synop_framework_train_config_new(&info, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrainConfig(raw);
    }

    [[nodiscard]] Expected<SynopTrainConfigInfo> info() const noexcept {
        SynopTrainConfigInfo out{};
        const SynopStatus st = synop_framework_train_config_info(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<void> validate() const noexcept {
        const SynopStatus st = synop_framework_train_config_validate(handle_);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

private:
    SynopTrainConfigHandle* handle_;
};

static_assert(
    sizeof(TrainConfig) == sizeof(void*),
    "synop::framework::TrainConfig must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 2. GradAccumController (8B Move-Only RAII Handle) & L2 Gradient Clipping
// ============================================================================

class GradAccumController {
public:
    GradAccumController() noexcept : handle_(nullptr) {}
    explicit GradAccumController(SynopGradAccumHandle* raw) noexcept : handle_(raw) {}

    GradAccumController(GradAccumController&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    GradAccumController& operator=(GradAccumController&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    GradAccumController(const GradAccumController&) = delete;
    GradAccumController& operator=(const GradAccumController&) = delete;

    ~GradAccumController() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_framework_grad_accum_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopGradAccumHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopGradAccumHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<GradAccumController> create(size_t accum_steps) noexcept {
        SynopGradAccumHandle* raw = nullptr;
        const SynopStatus st = synop_framework_grad_accum_new(accum_steps, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return GradAccumController(raw);
    }

    [[nodiscard]] Expected<bool> record_micro_step() noexcept {
        bool should_step = false;
        const SynopStatus st =
            synop_framework_grad_accum_record_micro_step(handle_, &should_step);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return should_step;
    }

    [[nodiscard]] Expected<size_t> optimizer_step() const noexcept {
        size_t step = 0;
        const SynopStatus st = synop_framework_grad_accum_optimizer_step(handle_, &step);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return step;
    }

    [[nodiscard]] Expected<float> accum_scale() const noexcept {
        float scale = 0.0f;
        const SynopStatus st = synop_framework_grad_accum_scale(handle_, &scale);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return scale;
    }

private:
    SynopGradAccumHandle* handle_;
};

static_assert(
    sizeof(GradAccumController) == sizeof(void*),
    "synop::framework::GradAccumController must be an 8-byte zero-overhead RAII handle"
);

[[nodiscard]] inline Expected<double> clip_grad_norm_l2(
    std::span<float> grads,
    double max_norm
) noexcept {
    double pre_clip_norm = 0.0;
    const SynopStatus st = synop_framework_clip_grad_norm_l2(
        grads.data(), grads.size(), max_norm, &pre_clip_norm
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return pre_clip_norm;
}

// ============================================================================
// 3. MetricMap (8B Move-Only RAII Handle)
// ============================================================================

class MetricMap {
public:
    MetricMap() noexcept : handle_(nullptr) {}
    explicit MetricMap(SynopMetricMapHandle* raw) noexcept : handle_(raw) {}

    MetricMap(MetricMap&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    MetricMap& operator=(MetricMap&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    MetricMap(const MetricMap&) = delete;
    MetricMap& operator=(const MetricMap&) = delete;

    ~MetricMap() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_framework_metric_map_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopMetricMapHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopMetricMapHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<MetricMap> create() noexcept {
        SynopMetricMapHandle* raw = nullptr;
        const SynopStatus st = synop_framework_metric_map_new(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return MetricMap(raw);
    }

    [[nodiscard]] Expected<void> insert(std::string_view key, double value) {
        std::string k(key);
        const SynopStatus st = synop_framework_metric_map_insert(handle_, k.c_str(), value);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<std::optional<double>> get(std::string_view key) const {
        std::string k(key);
        double val = 0.0;
        bool found = false;
        const SynopStatus st =
            synop_framework_metric_map_get(handle_, k.c_str(), &val, &found);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        if (!found) {
            return std::optional<double>{std::nullopt};
        }
        return std::optional<double>{val};
    }

    [[nodiscard]] Expected<size_t> len() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_framework_metric_map_len(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<SynopMetricEntry> entry_at(size_t index) const noexcept {
        SynopMetricEntry e{};
        const SynopStatus st = synop_framework_metric_map_entry_at(handle_, index, &e);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return e;
    }

    [[nodiscard]] Expected<void> extend_with_prefix(
        std::string_view prefix,
        const MetricMap& other
    ) {
        std::string p(prefix);
        const SynopStatus st = synop_framework_metric_map_extend_with_prefix(
            handle_, p.c_str(), other.raw_handle()
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

private:
    SynopMetricMapHandle* handle_;
};

static_assert(
    sizeof(MetricMap) == sizeof(void*),
    "synop::framework::MetricMap must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 4. CheckpointSnapshot & InMemoryCheckpointStore (8B Move-Only RAII Handles)
// ============================================================================

class CheckpointSnapshot {
public:
    CheckpointSnapshot() noexcept : handle_(nullptr) {}
    explicit CheckpointSnapshot(SynopCheckpointSnapshotHandle* raw) noexcept : handle_(raw) {}

    CheckpointSnapshot(CheckpointSnapshot&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    CheckpointSnapshot& operator=(CheckpointSnapshot&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    CheckpointSnapshot(const CheckpointSnapshot&) = delete;
    CheckpointSnapshot& operator=(const CheckpointSnapshot&) = delete;

    ~CheckpointSnapshot() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_framework_checkpoint_snapshot_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopCheckpointSnapshotHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopCheckpointSnapshotHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] Expected<SynopCheckpointMetaInfo> meta() const noexcept {
        SynopCheckpointMetaInfo m{};
        const SynopStatus st = synop_framework_checkpoint_snapshot_meta(handle_, &m);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return m;
    }

    [[nodiscard]] Expected<std::string> param_name_at(size_t index) const {
        size_t len = 0;
        SynopStatus st =
            synop_framework_checkpoint_snapshot_param_name_at(handle_, index, nullptr, 0, &len);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        std::string out(len + 1, '\0');
        st = synop_framework_checkpoint_snapshot_param_name_at(
            handle_, index, out.data(), out.size(), &len
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.resize(len);
        return out;
    }

    [[nodiscard]] Expected<std::vector<float>> param_values_at(size_t index) const {
        size_t len = 0;
        SynopStatus st =
            synop_framework_checkpoint_snapshot_param_copy_at(handle_, index, nullptr, 0, &len);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        std::vector<float> out(len, 0.0f);
        if (len > 0) {
            st = synop_framework_checkpoint_snapshot_param_copy_at(
                handle_, index, out.data(), out.size(), &len
            );
            if (st != SYNOP_OK) {
                return ErrorInfo::from_last_error(st);
            }
            out.resize(len);
        }
        return out;
    }

    [[nodiscard]] Expected<SynopMetricEntry> metric_at(size_t index) const noexcept {
        SynopMetricEntry e{};
        const SynopStatus st =
            synop_framework_checkpoint_snapshot_metric_at(handle_, index, &e);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return e;
    }

private:
    SynopCheckpointSnapshotHandle* handle_;
};

static_assert(
    sizeof(CheckpointSnapshot) == sizeof(void*),
    "synop::framework::CheckpointSnapshot must be an 8-byte zero-overhead RAII handle"
);

class InMemoryCheckpointStore {
public:
    InMemoryCheckpointStore() noexcept : handle_(nullptr) {}
    explicit InMemoryCheckpointStore(SynopCheckpointStoreHandle* raw) noexcept : handle_(raw) {}

    InMemoryCheckpointStore(InMemoryCheckpointStore&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    InMemoryCheckpointStore& operator=(InMemoryCheckpointStore&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    InMemoryCheckpointStore(const InMemoryCheckpointStore&) = delete;
    InMemoryCheckpointStore& operator=(const InMemoryCheckpointStore&) = delete;

    ~InMemoryCheckpointStore() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_framework_checkpoint_store_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopCheckpointStoreHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopCheckpointStoreHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<InMemoryCheckpointStore> create() noexcept {
        SynopCheckpointStoreHandle* raw = nullptr;
        const SynopStatus st = synop_framework_checkpoint_store_new(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return InMemoryCheckpointStore(raw);
    }

    [[nodiscard]] Expected<std::string> save(
        std::string_view tag,
        size_t step,
        uint64_t weight_generation,
        std::span<const std::pair<std::string_view, std::span<const float>>> params,
        std::span<const std::pair<std::string_view, double>> metrics = {}
    ) const {
        std::string tag_s(tag);
        std::vector<std::string> owned_names;
        std::vector<const char*> name_ptrs;
        std::vector<const float*> val_ptrs;
        std::vector<size_t> val_lens;
        owned_names.reserve(params.size());
        name_ptrs.reserve(params.size());
        val_ptrs.reserve(params.size());
        val_lens.reserve(params.size());
        for (const auto& [name, vals] : params) {
            owned_names.emplace_back(name);
            name_ptrs.push_back(owned_names.back().c_str());
            val_ptrs.push_back(vals.data());
            val_lens.push_back(vals.size());
        }
        detail::MetricArrays ma(metrics);
        char saved_buf[256]{};
        size_t saved_len = 0;
        const SynopStatus st = synop_framework_checkpoint_store_save(
            handle_,
            tag_s.c_str(),
            step,
            weight_generation,
            name_ptrs.empty() ? nullptr : name_ptrs.data(),
            val_ptrs.empty() ? nullptr : val_ptrs.data(),
            val_lens.empty() ? nullptr : val_lens.data(),
            params.size(),
            ma.key_ptrs.empty() ? nullptr : ma.key_ptrs.data(),
            ma.vals.empty() ? nullptr : ma.vals.data(),
            metrics.size(),
            saved_buf,
            sizeof(saved_buf),
            &saved_len
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return std::string(saved_buf, saved_len);
    }

    [[nodiscard]] Expected<CheckpointSnapshot> load(std::string_view tag) const {
        std::string tag_s(tag);
        SynopCheckpointSnapshotHandle* raw = nullptr;
        const SynopStatus st =
            synop_framework_checkpoint_store_load(handle_, tag_s.c_str(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return CheckpointSnapshot(raw);
    }

    [[nodiscard]] Expected<std::vector<std::string>> list_tags() const {
        size_t count = 0;
        SynopStatus st = synop_framework_checkpoint_store_list_tags_count(handle_, &count);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        std::vector<std::string> out;
        out.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            size_t len = 0;
            st = synop_framework_checkpoint_store_list_tag_at(handle_, i, nullptr, 0, &len);
            if (st != SYNOP_OK) {
                return ErrorInfo::from_last_error(st);
            }
            std::string s(len + 1, '\0');
            st = synop_framework_checkpoint_store_list_tag_at(
                handle_, i, s.data(), s.size(), &len
            );
            if (st != SYNOP_OK) {
                return ErrorInfo::from_last_error(st);
            }
            s.resize(len);
            out.push_back(std::move(s));
        }
        return out;
    }

private:
    SynopCheckpointStoreHandle* handle_;
};

static_assert(
    sizeof(InMemoryCheckpointStore) == sizeof(void*),
    "synop::framework::InMemoryCheckpointStore must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 5. HistoryCallback & CallbackChain (8B Move-Only RAII Handles)
// ============================================================================

class HistoryCallback {
public:
    HistoryCallback() noexcept : handle_(nullptr) {}
    explicit HistoryCallback(SynopHistoryCallbackHandle* raw) noexcept : handle_(raw) {}

    HistoryCallback(HistoryCallback&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    HistoryCallback& operator=(HistoryCallback&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    HistoryCallback(const HistoryCallback&) = delete;
    HistoryCallback& operator=(const HistoryCallback&) = delete;

    ~HistoryCallback() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_framework_history_callback_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopHistoryCallbackHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopHistoryCallbackHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<HistoryCallback> create() noexcept {
        SynopHistoryCallbackHandle* raw = nullptr;
        const SynopStatus st = synop_framework_history_callback_new(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return HistoryCallback(raw);
    }

    [[nodiscard]] Expected<void> record_step(
        size_t step,
        double loss,
        std::span<const std::pair<std::string_view, double>> metrics = {}
    ) const {
        detail::MetricArrays ma(metrics);
        const SynopStatus st = synop_framework_history_callback_record_step(
            handle_,
            step,
            loss,
            ma.key_ptrs.empty() ? nullptr : ma.key_ptrs.data(),
            ma.vals.empty() ? nullptr : ma.vals.data(),
            metrics.size()
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<size_t> step_count() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_framework_history_callback_step_count(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<size_t> sync_count() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_framework_history_callback_sync_count(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<size_t> checkpoint_count() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_framework_history_callback_checkpoint_count(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<std::vector<StepHistoryEntry>> step_history() const {
        auto count = step_count();
        if (!count) {
            return count.error();
        }
        std::vector<StepHistoryEntry> out;
        out.reserve(count.value());
        for (size_t i = 0; i < count.value(); ++i) {
            size_t step = 0;
            size_t mcount = 0;
            SynopStatus st =
                synop_framework_history_callback_step_info_at(handle_, i, &step, &mcount);
            if (st != SYNOP_OK) {
                return ErrorInfo::from_last_error(st);
            }
            StepHistoryEntry entry{};
            entry.step = step;
            entry.metrics.reserve(mcount);
            for (size_t j = 0; j < mcount; ++j) {
                SynopMetricEntry me{};
                st = synop_framework_history_callback_step_metric_at(handle_, i, j, &me);
                if (st != SYNOP_OK) {
                    return ErrorInfo::from_last_error(st);
                }
                entry.metrics.push_back(
                    MetricPair{std::string(metric_key_view(me)), me.value}
                );
            }
            out.push_back(std::move(entry));
        }
        return out;
    }

private:
    SynopHistoryCallbackHandle* handle_;
};

static_assert(
    sizeof(HistoryCallback) == sizeof(void*),
    "synop::framework::HistoryCallback must be an 8-byte zero-overhead RAII handle"
);

class CallbackChain {
public:
    CallbackChain() noexcept : handle_(nullptr) {}
    explicit CallbackChain(SynopCallbackChainHandle* raw) noexcept : handle_(raw) {}

    CallbackChain(CallbackChain&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    CallbackChain& operator=(CallbackChain&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    CallbackChain(const CallbackChain&) = delete;
    CallbackChain& operator=(const CallbackChain&) = delete;

    ~CallbackChain() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_framework_callback_chain_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopCallbackChainHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopCallbackChainHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<CallbackChain> create() noexcept {
        SynopCallbackChainHandle* raw = nullptr;
        const SynopStatus st = synop_framework_callback_chain_new(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return CallbackChain(raw);
    }

    [[nodiscard]] Expected<void> push_history(const HistoryCallback& history) noexcept {
        const SynopStatus st =
            synop_framework_callback_chain_push_history(handle_, history.raw_handle());
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<bool> is_empty() const noexcept {
        bool empty = true;
        const SynopStatus st = synop_framework_callback_chain_is_empty(handle_, &empty);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return empty;
    }

    [[nodiscard]] Expected<CallbackAction> emit_step_end(
        size_t step,
        double loss,
        std::span<const std::pair<std::string_view, double>> metrics = {}
    ) const {
        detail::MetricArrays ma(metrics);
        uint32_t act = SYNOP_CALLBACK_ACTION_CONTINUE;
        const SynopStatus st = synop_framework_callback_chain_emit_step_end(
            handle_,
            step,
            loss,
            ma.key_ptrs.empty() ? nullptr : ma.key_ptrs.data(),
            ma.vals.empty() ? nullptr : ma.vals.data(),
            metrics.size(),
            &act
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return static_cast<CallbackAction>(act);
    }

    [[nodiscard]] Expected<CallbackAction> emit_weight_sync(
        size_t step,
        uint64_t generation
    ) const noexcept {
        uint32_t act = SYNOP_CALLBACK_ACTION_CONTINUE;
        const SynopStatus st =
            synop_framework_callback_chain_emit_weight_sync(handle_, step, generation, &act);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return static_cast<CallbackAction>(act);
    }

    [[nodiscard]] Expected<CallbackAction> emit_checkpoint_saved(
        size_t step,
        std::string_view tag
    ) const {
        std::string tag_s(tag);
        uint32_t act = SYNOP_CALLBACK_ACTION_CONTINUE;
        const SynopStatus st = synop_framework_callback_chain_emit_checkpoint_saved(
            handle_, step, tag_s.c_str(), &act
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return static_cast<CallbackAction>(act);
    }

private:
    SynopCallbackChainHandle* handle_;
};

static_assert(
    sizeof(CallbackChain) == sizeof(void*),
    "synop::framework::CallbackChain must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 6. StepSummary & TrainRunSummary (8B Move-Only RAII Handles)
// ============================================================================

class StepSummary {
public:
    StepSummary() noexcept : handle_(nullptr) {}
    explicit StepSummary(SynopStepSummaryHandle* raw) noexcept : handle_(raw) {}

    StepSummary(StepSummary&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    StepSummary& operator=(StepSummary&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    StepSummary(const StepSummary&) = delete;
    StepSummary& operator=(const StepSummary&) = delete;

    ~StepSummary() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_framework_step_summary_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopStepSummaryHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopStepSummaryHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<StepSummary> create(
        size_t step,
        double loss,
        double grad_norm = 0.0,
        uint64_t weight_generation = 0,
        std::span<const std::pair<std::string_view, double>> metrics = {}
    ) {
        detail::MetricArrays ma(metrics);
        SynopStepSummaryHandle* raw = nullptr;
        const SynopStatus st = synop_framework_step_summary_new(
            step,
            loss,
            grad_norm,
            weight_generation,
            ma.key_ptrs.empty() ? nullptr : ma.key_ptrs.data(),
            ma.vals.empty() ? nullptr : ma.vals.data(),
            metrics.size(),
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return StepSummary(raw);
    }

    [[nodiscard]] Expected<SynopStepSummaryInfo> info() const noexcept {
        SynopStepSummaryInfo out{};
        const SynopStatus st = synop_framework_step_summary_info(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<SynopMetricEntry> metric_at(size_t index) const noexcept {
        SynopMetricEntry e{};
        const SynopStatus st = synop_framework_step_summary_metric_at(handle_, index, &e);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return e;
    }

private:
    SynopStepSummaryHandle* handle_;
};

static_assert(
    sizeof(StepSummary) == sizeof(void*),
    "synop::framework::StepSummary must be an 8-byte zero-overhead RAII handle"
);

class TrainRunSummary {
public:
    TrainRunSummary() noexcept : handle_(nullptr) {}
    explicit TrainRunSummary(SynopTrainRunSummaryHandle* raw) noexcept : handle_(raw) {}

    TrainRunSummary(TrainRunSummary&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    TrainRunSummary& operator=(TrainRunSummary&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    TrainRunSummary(const TrainRunSummary&) = delete;
    TrainRunSummary& operator=(const TrainRunSummary&) = delete;

    ~TrainRunSummary() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_framework_train_run_summary_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopTrainRunSummaryHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopTrainRunSummaryHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<TrainRunSummary> create(
        size_t total_steps,
        bool stopped_early,
        double final_loss,
        uint64_t final_weight_generation = 0,
        std::span<const std::pair<std::string_view, double>> metrics = {}
    ) {
        detail::MetricArrays ma(metrics);
        SynopTrainRunSummaryHandle* raw = nullptr;
        const SynopStatus st = synop_framework_train_run_summary_new(
            total_steps,
            stopped_early,
            final_loss,
            final_weight_generation,
            ma.key_ptrs.empty() ? nullptr : ma.key_ptrs.data(),
            ma.vals.empty() ? nullptr : ma.vals.data(),
            metrics.size(),
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrainRunSummary(raw);
    }

    [[nodiscard]] Expected<SynopTrainRunSummaryInfo> info() const noexcept {
        SynopTrainRunSummaryInfo out{};
        const SynopStatus st = synop_framework_train_run_summary_info(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<SynopMetricEntry> metric_at(size_t index) const noexcept {
        SynopMetricEntry e{};
        const SynopStatus st = synop_framework_train_run_summary_metric_at(handle_, index, &e);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return e;
    }

private:
    SynopTrainRunSummaryHandle* handle_;
};

static_assert(
    sizeof(TrainRunSummary) == sizeof(void*),
    "synop::framework::TrainRunSummary must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 7. Runtime Catalog
// ============================================================================

[[nodiscard]] inline Expected<SynopFrameworkCatalog> runtime_catalog() noexcept {
    SynopFrameworkCatalog out{};
    const SynopStatus st = synop_framework_runtime_catalog(&out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

} // namespace synop::framework
