#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "synop/expected.hpp"
#include "synop/synop_c.h"
#include "synop/synop_c_graph.h"
#include "synop/tensor.hpp"

namespace synop::graph {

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
// Catalog String-View Helpers
// ============================================================================

[[nodiscard]] inline std::string_view cpu_backend_name_view(
    const SynopGraphCompilerCatalog& cat
) noexcept {
    return detail::fixed_cstr_view(cat.cpu_backend_name, sizeof(cat.cpu_backend_name));
}

[[nodiscard]] inline std::string_view cuda_backend_name_view(
    const SynopGraphCompilerCatalog& cat
) noexcept {
    return detail::fixed_cstr_view(cat.cuda_backend_name, sizeof(cat.cuda_backend_name));
}

struct FusionPassCounts {
    uint32_t fused_add_rmsnorm{0};
    uint32_t fused_bias_act{0};
};

// ============================================================================
// 1. 8-Byte Move-Only RAII `IrGraph`
// ============================================================================

class IrGraph {
public:
    IrGraph() noexcept : handle_(nullptr) {}
    explicit IrGraph(SynopIrGraphHandle* raw) noexcept : handle_(raw) {}

    IrGraph(IrGraph&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    IrGraph& operator=(IrGraph&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    IrGraph(const IrGraph&) = delete;
    IrGraph& operator=(const IrGraph&) = delete;

    ~IrGraph() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_ir_graph_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopIrGraphHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopIrGraphHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] Expected<uint32_t> num_nodes() const noexcept {
        uint32_t n = 0;
        const SynopStatus st = synop_ir_graph_num_nodes(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<uint32_t> num_values() const noexcept {
        uint32_t n = 0;
        const SynopStatus st = synop_ir_graph_num_values(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<uint32_t> live_compute_ops() const noexcept {
        uint32_t n = 0;
        const SynopStatus st = synop_ir_graph_live_compute_ops(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<bool> verify_alias_hazard_free() const noexcept {
        bool ok = false;
        const SynopStatus st = synop_ir_graph_verify_alias_hazard_free(handle_, &ok);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ok;
    }

    [[nodiscard]] Expected<SynopPassReport> optimize() noexcept {
        SynopPassReport rep{};
        const SynopStatus st = synop_ir_graph_optimize(handle_, &rep);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return rep;
    }

    [[nodiscard]] Expected<uint32_t> cse_pass() noexcept {
        uint32_t n = 0;
        const SynopStatus st = synop_ir_graph_cse_pass(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<uint32_t> dce_pass() noexcept {
        uint32_t n = 0;
        const SynopStatus st = synop_ir_graph_dce_pass(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<FusionPassCounts> fusion_pass() noexcept {
        FusionPassCounts out{};
        const SynopStatus st =
            synop_ir_graph_fusion_pass(handle_, &out.fused_add_rmsnorm, &out.fused_bias_act);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<SynopGeneralFusionReport> general_fusion_pass() noexcept {
        SynopGeneralFusionReport rep{};
        const SynopStatus st = synop_ir_graph_general_fusion_pass(handle_, &rep);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return rep;
    }

    [[nodiscard]] Expected<std::vector<uint8_t>> save_aot_bytes() const {
        size_t len = 0;
        SynopStatus st = synop_ir_graph_save_aot_bytes(handle_, nullptr, 0, &len);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        std::vector<uint8_t> buf(len, 0);
        if (len > 0) {
            st = synop_ir_graph_save_aot_bytes(handle_, buf.data(), buf.size(), &len);
            if (st != SYNOP_OK) {
                return ErrorInfo::from_last_error(st);
            }
            buf.resize(len);
        }
        return buf;
    }

    [[nodiscard]] static Expected<IrGraph> load_aot_bytes(
        std::span<const uint8_t> raw_bytes
    ) noexcept {
        SynopIrGraphHandle* raw = nullptr;
        const SynopStatus st =
            synop_ir_graph_load_aot_bytes(raw_bytes.data(), raw_bytes.size(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return IrGraph(raw);
    }

private:
    SynopIrGraphHandle* handle_;
};

static_assert(
    sizeof(IrGraph) == sizeof(void*),
    "synop::graph::IrGraph must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 2. 8-Byte Move-Only RAII `GraphBuilder`
// ============================================================================

class GraphBuilder {
public:
    GraphBuilder() noexcept : handle_(nullptr) {}
    explicit GraphBuilder(SynopGraphBuilderHandle* raw) noexcept : handle_(raw) {}

    GraphBuilder(GraphBuilder&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    GraphBuilder& operator=(GraphBuilder&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    GraphBuilder(const GraphBuilder&) = delete;
    GraphBuilder& operator=(const GraphBuilder&) = delete;

    ~GraphBuilder() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_graph_builder_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopGraphBuilderHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopGraphBuilderHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<GraphBuilder> create() noexcept {
        SynopGraphBuilderHandle* raw = nullptr;
        const SynopStatus st = synop_graph_builder_new(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return GraphBuilder(raw);
    }

    [[nodiscard]] Expected<uint32_t> input(
        std::span<const int64_t> dims,
        std::string_view dtype = "f32"
    ) noexcept {
        char dt_buf[64]{};
        const char* dt_ptr = nullptr;
        if (!dtype.empty()) {
            if (!detail::copy_sv_to_cstr(dtype, dt_buf)) {
                return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "dtype exceeds 63 bytes");
            }
            dt_ptr = dt_buf;
        }
        uint32_t vid = 0;
        const SynopStatus st =
            synop_graph_builder_input(handle_, dims.data(), dims.size(), dt_ptr, &vid);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return vid;
    }

    [[nodiscard]] Expected<uint32_t> param(
        std::string_view name,
        const Tensor& tensor
    ) noexcept {
        char name_buf[128]{};
        if (!detail::copy_sv_to_cstr(name, name_buf)) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "param name exceeds 127 bytes");
        }
        uint32_t vid = 0;
        const SynopStatus st =
            synop_graph_builder_param(handle_, name_buf, tensor.raw_handle(), &vid);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return vid;
    }

    [[nodiscard]] Expected<uint32_t> add(uint32_t a, uint32_t b) noexcept {
        uint32_t vid = 0;
        const SynopStatus st = synop_graph_builder_add(handle_, a, b, &vid);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return vid;
    }

    [[nodiscard]] Expected<uint32_t> sub(uint32_t a, uint32_t b) noexcept {
        uint32_t vid = 0;
        const SynopStatus st = synop_graph_builder_sub(handle_, a, b, &vid);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return vid;
    }

    [[nodiscard]] Expected<uint32_t> mul(uint32_t a, uint32_t b) noexcept {
        uint32_t vid = 0;
        const SynopStatus st = synop_graph_builder_mul(handle_, a, b, &vid);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return vid;
    }

    [[nodiscard]] Expected<uint32_t> scale(uint32_t x, float factor) noexcept {
        uint32_t vid = 0;
        const SynopStatus st = synop_graph_builder_scale(handle_, x, factor, &vid);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return vid;
    }

    [[nodiscard]] Expected<uint32_t> matmul(
        uint32_t a,
        uint32_t b,
        bool transpose_b = false
    ) noexcept {
        uint32_t vid = 0;
        const SynopStatus st = synop_graph_builder_matmul(handle_, a, b, transpose_b, &vid);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return vid;
    }

    [[nodiscard]] Expected<uint32_t> activation(
        uint32_t x,
        std::string_view kind = "silu"
    ) noexcept {
        char k_buf[32]{};
        const char* k_ptr = nullptr;
        if (!kind.empty()) {
            if (!detail::copy_sv_to_cstr(kind, k_buf)) {
                return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "activation kind exceeds 31 bytes");
            }
            k_ptr = k_buf;
        }
        uint32_t vid = 0;
        const SynopStatus st = synop_graph_builder_activation(handle_, x, k_ptr, &vid);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return vid;
    }

    [[nodiscard]] Expected<uint32_t> rmsnorm(
        uint32_t x,
        uint32_t weight,
        float eps = 1e-6f
    ) noexcept {
        uint32_t vid = 0;
        const SynopStatus st = synop_graph_builder_rmsnorm(handle_, x, weight, eps, &vid);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return vid;
    }

    [[nodiscard]] Expected<uint32_t> swiglu(uint32_t gate, uint32_t up) noexcept {
        uint32_t vid = 0;
        const SynopStatus st = synop_graph_builder_swiglu(handle_, gate, up, &vid);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return vid;
    }

    [[nodiscard]] Expected<void> set_outputs(std::span<const uint32_t> outputs) noexcept {
        const SynopStatus st =
            synop_graph_builder_set_outputs(handle_, outputs.data(), outputs.size());
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<IrGraph> build() noexcept {
        SynopIrGraphHandle* raw = nullptr;
        const SynopStatus st = synop_graph_builder_build(handle_, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return IrGraph(raw);
    }

private:
    SynopGraphBuilderHandle* handle_;
};

static_assert(
    sizeof(GraphBuilder) == sizeof(void*),
    "synop::graph::GraphBuilder must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 3. 8-Byte Move-Only RAII `GraphExecutor`
// ============================================================================

class GraphExecutor {
public:
    GraphExecutor() noexcept : handle_(nullptr) {}
    explicit GraphExecutor(SynopGraphExecutorHandle* raw) noexcept : handle_(raw) {}

    GraphExecutor(GraphExecutor&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    GraphExecutor& operator=(GraphExecutor&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    GraphExecutor(const GraphExecutor&) = delete;
    GraphExecutor& operator=(const GraphExecutor&) = delete;

    ~GraphExecutor() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_graph_executor_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopGraphExecutorHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopGraphExecutorHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<GraphExecutor> compile(
        const IrGraph& graph,
        bool optimize = true,
        bool jit = false
    ) noexcept {
        SynopGraphExecutorHandle* raw = nullptr;
        const SynopStatus st =
            synop_graph_executor_compile(graph.raw_handle(), optimize, jit, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return GraphExecutor(raw);
    }

    [[nodiscard]] Expected<uint32_t> live_kernel_count() const noexcept {
        uint32_t n = 0;
        const SynopStatus st = synop_graph_executor_live_kernel_count(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<uint32_t> jit_kernel_count() const noexcept {
        uint32_t n = 0;
        const SynopStatus st = synop_graph_executor_jit_kernel_count(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<void> set_input_f32(
        uint32_t slot,
        std::span<const float> data
    ) const noexcept {
        const SynopStatus st =
            synop_graph_executor_set_input_f32(handle_, slot, data.data(), data.size());
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> execute() const noexcept {
        const SynopStatus st = synop_graph_executor_execute(handle_);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<std::vector<float>> read_output_f32(uint32_t out_idx) const {
        size_t len = 0;
        SynopStatus st = synop_graph_executor_read_output_f32(handle_, out_idx, nullptr, 0, &len);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        std::vector<float> buf(len, 0.0f);
        if (len > 0) {
            st = synop_graph_executor_read_output_f32(
                handle_, out_idx, buf.data(), buf.size(), &len
            );
            if (st != SYNOP_OK) {
                return ErrorInfo::from_last_error(st);
            }
            buf.resize(len);
        }
        return buf;
    }

    [[nodiscard]] Expected<Tensor> output_tensor(uint32_t out_idx) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_graph_executor_output_tensor(handle_, out_idx, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

private:
    SynopGraphExecutorHandle* handle_;
};

static_assert(
    sizeof(GraphExecutor) == sizeof(void*),
    "synop::graph::GraphExecutor must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 4. 8-Byte Move-Only RAII `GraphTracer`
// ============================================================================

class GraphTracer {
public:
    GraphTracer() noexcept : handle_(nullptr) {}
    explicit GraphTracer(SynopGraphTracerHandle* raw) noexcept : handle_(raw) {}

    GraphTracer(GraphTracer&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    GraphTracer& operator=(GraphTracer&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    GraphTracer(const GraphTracer&) = delete;
    GraphTracer& operator=(const GraphTracer&) = delete;

    ~GraphTracer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_graph_tracer_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopGraphTracerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopGraphTracerHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<GraphTracer> create() noexcept {
        SynopGraphTracerHandle* raw = nullptr;
        const SynopStatus st = synop_graph_tracer_new(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return GraphTracer(raw);
    }

    [[nodiscard]] Expected<uint32_t> input(
        std::span<const int64_t> dims,
        std::string_view dtype = "f32"
    ) noexcept {
        char dt_buf[64]{};
        const char* dt_ptr = nullptr;
        if (!dtype.empty()) {
            if (!detail::copy_sv_to_cstr(dtype, dt_buf)) {
                return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "dtype exceeds 63 bytes");
            }
            dt_ptr = dt_buf;
        }
        uint32_t tid = 0;
        const SynopStatus st =
            synop_graph_tracer_input(handle_, dims.data(), dims.size(), dt_ptr, &tid);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return tid;
    }

    [[nodiscard]] Expected<uint32_t> add(uint32_t a, uint32_t b) noexcept {
        uint32_t tid = 0;
        const SynopStatus st = synop_graph_tracer_add(handle_, a, b, &tid);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return tid;
    }

    [[nodiscard]] Expected<uint32_t> sub(uint32_t a, uint32_t b) noexcept {
        uint32_t tid = 0;
        const SynopStatus st = synop_graph_tracer_sub(handle_, a, b, &tid);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return tid;
    }

    [[nodiscard]] Expected<uint32_t> mul(uint32_t a, uint32_t b) noexcept {
        uint32_t tid = 0;
        const SynopStatus st = synop_graph_tracer_mul(handle_, a, b, &tid);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return tid;
    }

    [[nodiscard]] Expected<uint32_t> scale(uint32_t x, float factor) noexcept {
        uint32_t tid = 0;
        const SynopStatus st = synop_graph_tracer_scale(handle_, x, factor, &tid);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return tid;
    }

    [[nodiscard]] Expected<uint32_t> relu(uint32_t x) noexcept {
        uint32_t tid = 0;
        const SynopStatus st = synop_graph_tracer_relu(handle_, x, &tid);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return tid;
    }

    [[nodiscard]] Expected<uint32_t> gelu(uint32_t x) noexcept {
        uint32_t tid = 0;
        const SynopStatus st = synop_graph_tracer_gelu(handle_, x, &tid);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return tid;
    }

    [[nodiscard]] Expected<uint32_t> silu(uint32_t x) noexcept {
        uint32_t tid = 0;
        const SynopStatus st = synop_graph_tracer_silu(handle_, x, &tid);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return tid;
    }

    [[nodiscard]] Expected<uint32_t> matmul(
        uint32_t a,
        uint32_t b,
        bool transpose_b = false
    ) noexcept {
        uint32_t tid = 0;
        const SynopStatus st = synop_graph_tracer_matmul(handle_, a, b, transpose_b, &tid);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return tid;
    }

    [[nodiscard]] Expected<uint32_t> swiglu(uint32_t gate, uint32_t up) noexcept {
        uint32_t tid = 0;
        const SynopStatus st = synop_graph_tracer_swiglu(handle_, gate, up, &tid);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return tid;
    }

    [[nodiscard]] Expected<IrGraph> finish(std::span<const uint32_t> outputs) noexcept {
        SynopIrGraphHandle* raw = nullptr;
        const SynopStatus st =
            synop_graph_tracer_finish(handle_, outputs.data(), outputs.size(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return IrGraph(raw);
    }

private:
    SynopGraphTracerHandle* handle_;
};

static_assert(
    sizeof(GraphTracer) == sizeof(void*),
    "synop::graph::GraphTracer must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 5. 8-Byte Move-Only RAII `MemoryPlan` & `PointsToAliasDb`
// ============================================================================

class MemoryPlan {
public:
    MemoryPlan() noexcept : handle_(nullptr) {}
    explicit MemoryPlan(SynopMemoryPlanHandle* raw) noexcept : handle_(raw) {}

    MemoryPlan(MemoryPlan&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    MemoryPlan& operator=(MemoryPlan&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    MemoryPlan(const MemoryPlan&) = delete;
    MemoryPlan& operator=(const MemoryPlan&) = delete;

    ~MemoryPlan() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_memory_plan_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopMemoryPlanHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopMemoryPlanHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<MemoryPlan> from_graph(const IrGraph& graph) noexcept {
        SynopMemoryPlanHandle* raw = nullptr;
        const SynopStatus st = synop_memory_plan_from_graph(graph.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return MemoryPlan(raw);
    }

    [[nodiscard]] Expected<uint32_t> slot_count() const noexcept {
        uint32_t n = 0;
        const SynopStatus st = synop_memory_plan_slot_count(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<uint64_t> naive_bytes() const noexcept {
        uint64_t b = 0;
        const SynopStatus st = synop_memory_plan_naive_bytes(handle_, &b);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return b;
    }

    [[nodiscard]] Expected<uint64_t> planned_bytes() const noexcept {
        uint64_t b = 0;
        const SynopStatus st = synop_memory_plan_planned_bytes(handle_, &b);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return b;
    }

private:
    SynopMemoryPlanHandle* handle_;
};

static_assert(
    sizeof(MemoryPlan) == sizeof(void*),
    "synop::graph::MemoryPlan must be an 8-byte zero-overhead RAII handle"
);

class PointsToAliasDb {
public:
    PointsToAliasDb() noexcept : handle_(nullptr) {}
    explicit PointsToAliasDb(SynopPointsToAliasDbHandle* raw) noexcept : handle_(raw) {}

    PointsToAliasDb(PointsToAliasDb&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    PointsToAliasDb& operator=(PointsToAliasDb&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    PointsToAliasDb(const PointsToAliasDb&) = delete;
    PointsToAliasDb& operator=(const PointsToAliasDb&) = delete;

    ~PointsToAliasDb() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_alias_db_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopPointsToAliasDbHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopPointsToAliasDbHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<PointsToAliasDb> analyze(
        const IrGraph& graph,
        const MemoryPlan& plan
    ) noexcept {
        SynopPointsToAliasDbHandle* raw = nullptr;
        const SynopStatus st =
            synop_alias_db_analyze(graph.raw_handle(), plan.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return PointsToAliasDb(raw);
    }

    [[nodiscard]] Expected<bool> verify_hazard_free() const noexcept {
        bool ok = false;
        const SynopStatus st = synop_alias_db_verify_hazard_free(handle_, &ok);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ok;
    }

    [[nodiscard]] Expected<uint32_t> hazard_count() const noexcept {
        uint32_t n = 0;
        const SynopStatus st = synop_alias_db_hazard_count(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

private:
    SynopPointsToAliasDbHandle* handle_;
};

static_assert(
    sizeof(PointsToAliasDb) == sizeof(void*),
    "synop::graph::PointsToAliasDb must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 6. 8-Byte Move-Only RAII `SymbolicGuardCache` & `TieredJitEngine`
// ============================================================================

class SymbolicGuardCache {
public:
    SymbolicGuardCache() noexcept : handle_(nullptr) {}
    explicit SymbolicGuardCache(SynopSymbolicGuardCacheHandle* raw) noexcept : handle_(raw) {}

    SymbolicGuardCache(SymbolicGuardCache&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    SymbolicGuardCache& operator=(SymbolicGuardCache&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    SymbolicGuardCache(const SymbolicGuardCache&) = delete;
    SymbolicGuardCache& operator=(const SymbolicGuardCache&) = delete;

    ~SymbolicGuardCache() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_guard_cache_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopSymbolicGuardCacheHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopSymbolicGuardCacheHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<SymbolicGuardCache> create() noexcept {
        SynopSymbolicGuardCacheHandle* raw = nullptr;
        const SynopStatus st = synop_guard_cache_new(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return SymbolicGuardCache(raw);
    }

    [[nodiscard]] Expected<uint64_t> hits() const noexcept {
        uint64_t v = 0;
        const SynopStatus st = synop_guard_cache_hits(handle_, &v);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return v;
    }

    [[nodiscard]] Expected<uint64_t> misses() const noexcept {
        uint64_t v = 0;
        const SynopStatus st = synop_guard_cache_misses(handle_, &v);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return v;
    }

    [[nodiscard]] Expected<uint32_t> len() const noexcept {
        uint32_t v = 0;
        const SynopStatus st = synop_guard_cache_len(handle_, &v);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return v;
    }

    [[nodiscard]] Expected<bool> is_empty() const noexcept {
        bool v = true;
        const SynopStatus st = synop_guard_cache_is_empty(handle_, &v);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return v;
    }

    [[nodiscard]] Expected<uint32_t> invalidate_precision_epoch(
        uint64_t old_epoch
    ) const noexcept {
        uint32_t evicted = 0;
        const SynopStatus st =
            synop_guard_cache_invalidate_precision_epoch(handle_, old_epoch, &evicted);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return evicted;
    }

private:
    SynopSymbolicGuardCacheHandle* handle_;
};

static_assert(
    sizeof(SymbolicGuardCache) == sizeof(void*),
    "synop::graph::SymbolicGuardCache must be an 8-byte zero-overhead RAII handle"
);

class TieredJitEngine {
public:
    TieredJitEngine() noexcept : handle_(nullptr) {}
    explicit TieredJitEngine(SynopTieredJitEngineHandle* raw) noexcept : handle_(raw) {}

    TieredJitEngine(TieredJitEngine&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    TieredJitEngine& operator=(TieredJitEngine&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    TieredJitEngine(const TieredJitEngine&) = delete;
    TieredJitEngine& operator=(const TieredJitEngine&) = delete;

    ~TieredJitEngine() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_tiered_jit_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopTieredJitEngineHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopTieredJitEngineHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<TieredJitEngine> create(
        const IrGraph& graph,
        uint64_t tier1_threshold = 2,
        uint64_t tier2_threshold = 8
    ) noexcept {
        SynopTieredJitEngineHandle* raw = nullptr;
        const SynopStatus st =
            synop_tiered_jit_new(graph.raw_handle(), tier1_threshold, tier2_threshold, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TieredJitEngine(raw);
    }

    [[nodiscard]] Expected<uint64_t> call_count() const noexcept {
        uint64_t v = 0;
        const SynopStatus st = synop_tiered_jit_call_count(handle_, &v);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return v;
    }

    [[nodiscard]] Expected<uint32_t> artifact_count() const noexcept {
        uint32_t v = 0;
        const SynopStatus st = synop_tiered_jit_artifact_count(handle_, &v);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return v;
    }

    [[nodiscard]] Expected<std::vector<float>> run_f32(
        std::span<const std::span<const float>> inputs,
        size_t expected_out_elems
    ) {
        std::vector<const float*> ptrs;
        std::vector<size_t> lens;
        ptrs.reserve(inputs.size());
        lens.reserve(inputs.size());
        for (const auto& s : inputs) {
            ptrs.push_back(s.data());
            lens.push_back(s.size());
        }
        std::vector<float> out(expected_out_elems, 0.0f);
        size_t written = 0;
        const SynopStatus st = synop_tiered_jit_run_f32(
            handle_,
            ptrs.data(),
            lens.data(),
            ptrs.size(),
            out.data(),
            out.size(),
            &written
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.resize(written);
        return out;
    }

private:
    SynopTieredJitEngineHandle* handle_;
};

static_assert(
    sizeof(TieredJitEngine) == sizeof(void*),
    "synop::graph::TieredJitEngine must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 7. 8-Byte Move-Only RAII `SymExpr` & `SymEngine`
// ============================================================================

class SymExpr {
public:
    SymExpr() noexcept : handle_(nullptr) {}
    explicit SymExpr(SynopSymExprHandle* raw) noexcept : handle_(raw) {}

    SymExpr(SymExpr&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    SymExpr& operator=(SymExpr&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    SymExpr(const SymExpr&) = delete;
    SymExpr& operator=(const SymExpr&) = delete;

    ~SymExpr() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_sym_expr_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopSymExprHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopSymExprHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<SymExpr> constant(int64_t value) noexcept {
        SynopSymExprHandle* raw = nullptr;
        const SynopStatus st = synop_sym_expr_constant(value, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return SymExpr(raw);
    }

    [[nodiscard]] Expected<SymExpr> add(const SymExpr& other) const noexcept {
        SynopSymExprHandle* raw = nullptr;
        const SynopStatus st = synop_sym_expr_add(handle_, other.handle_, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return SymExpr(raw);
    }

    [[nodiscard]] Expected<SymExpr> mul(const SymExpr& other) const noexcept {
        SynopSymExprHandle* raw = nullptr;
        const SynopStatus st = synop_sym_expr_mul(handle_, other.handle_, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return SymExpr(raw);
    }

private:
    SynopSymExprHandle* handle_;
};

static_assert(
    sizeof(SymExpr) == sizeof(void*),
    "synop::graph::SymExpr must be an 8-byte zero-overhead RAII handle"
);

struct SymVar {
    uint32_t id{0};
    SymExpr expr{};
};

class SymEngine {
public:
    SymEngine() noexcept : handle_(nullptr) {}
    explicit SymEngine(SynopSymEngineHandle* raw) noexcept : handle_(raw) {}

    SymEngine(SymEngine&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    SymEngine& operator=(SymEngine&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    SymEngine(const SymEngine&) = delete;
    SymEngine& operator=(const SymEngine&) = delete;

    ~SymEngine() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_sym_engine_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopSymEngineHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopSymEngineHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<SymEngine> create() noexcept {
        SynopSymEngineHandle* raw = nullptr;
        const SynopStatus st = synop_sym_engine_new(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return SymEngine(raw);
    }

    [[nodiscard]] Expected<SymVar> new_var(
        std::string_view name,
        int64_t min_val,
        int64_t max_val
    ) noexcept {
        char name_buf[128]{};
        if (!detail::copy_sv_to_cstr(name, name_buf)) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "sym var name exceeds 127 bytes");
        }
        uint32_t vid = 0;
        SynopSymExprHandle* raw_expr = nullptr;
        const SynopStatus st =
            synop_sym_engine_new_var(handle_, name_buf, min_val, max_val, &vid, &raw_expr);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return SymVar{vid, SymExpr(raw_expr)};
    }

    [[nodiscard]] Expected<void> add_ge_constraint(const SymExpr& expr, int64_t lb) noexcept {
        const SynopStatus st = synop_sym_engine_add_ge_constraint(handle_, expr.raw_handle(), lb);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<SynopSymBounds> bounds_of(const SymExpr& expr) const noexcept {
        SynopSymBounds bounds{};
        const SynopStatus st = synop_sym_engine_bounds_of(handle_, expr.raw_handle(), &bounds);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return bounds;
    }

    [[nodiscard]] Expected<int64_t> eval(
        const SymExpr& expr,
        std::span<const SynopSymBinding> bindings
    ) const noexcept {
        int64_t val = 0;
        const SynopStatus st = synop_sym_engine_eval(
            handle_, expr.raw_handle(), bindings.data(), bindings.size(), &val
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return val;
    }

private:
    SynopSymEngineHandle* handle_;
};

static_assert(
    sizeof(SymEngine) == sizeof(void*),
    "synop::graph::SymEngine must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 8. Top-Level Autodiff, Native AVX2 Codegen, SPIR-V & 59-Symbol Catalog
// ============================================================================

[[nodiscard]] inline Expected<IrGraph> build_mse_backward(
    const IrGraph& graph,
    uint32_t pred_val,
    uint32_t target_val,
    bool enable_checkpointing = false
) noexcept {
    SynopIrGraphHandle* raw = nullptr;
    const SynopStatus st = synop_graph_build_mse_backward(
        graph.raw_handle(), pred_val, target_val, enable_checkpointing, &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return IrGraph(raw);
}

[[nodiscard]] inline Expected<IrGraph> build_ce_backward(
    const IrGraph& graph,
    uint32_t logits_val,
    uint32_t targets_val,
    bool enable_checkpointing = false
) noexcept {
    SynopIrGraphHandle* raw = nullptr;
    const SynopStatus st = synop_graph_build_ce_backward(
        graph.raw_handle(), logits_val, targets_val, enable_checkpointing, &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return IrGraph(raw);
}

[[nodiscard]] inline Expected<std::vector<uint8_t>> emit_x86_64_avx2_add_kernel(
    uint32_t total_elems = 1024
) {
    size_t len = 0;
    SynopStatus st = synop_graph_emit_x86_64_avx2_add_kernel(total_elems, nullptr, 0, &len);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    std::vector<uint8_t> code(len, 0);
    if (len > 0) {
        st = synop_graph_emit_x86_64_avx2_add_kernel(total_elems, code.data(), code.size(), &len);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        code.resize(len);
    }
    return code;
}

[[nodiscard]] inline Expected<uint32_t> verify_spirv_binary(
    std::span<const uint8_t> bytes
) noexcept {
    uint32_t words = 0;
    const SynopStatus st = synop_graph_verify_spirv_binary(bytes.data(), bytes.size(), &words);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return words;
}

[[nodiscard]] inline Expected<SynopGraphCompilerCatalog> compiler_catalog() noexcept {
    SynopGraphCompilerCatalog cat{};
    const SynopStatus st = synop_graph_compiler_catalog(&cat);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return cat;
}

} // namespace synop::graph
