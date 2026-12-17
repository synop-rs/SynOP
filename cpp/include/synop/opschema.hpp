#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "synop/expected.hpp"
#include "synop/synop_c.h"
#include "synop/synop_c_foundation.h"

namespace synop::opschema {

[[nodiscard]] inline uint32_t total_defined_core_ops() noexcept {
    return synop_opschema_total_defined_core_ops();
}

[[nodiscard]] inline size_t list_count() noexcept { return synop_opschema_list_count(); }

[[nodiscard]] inline Expected<SynopOpDescriptorInfo> get_at(size_t idx) noexcept {
    SynopOpDescriptorInfo out{};
    const SynopStatus st = synop_opschema_get_at(idx, &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<std::vector<SynopOpDescriptorInfo>> list_ops() {
    const size_t n = synop_opschema_list_count();
    std::vector<SynopOpDescriptorInfo> out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        SynopOpDescriptorInfo item{};
        const SynopStatus st = synop_opschema_get_at(i, &item);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.push_back(item);
    }
    return out;
}

[[nodiscard]] inline Expected<SynopOpDescriptorInfo> get_op(uint32_t opcode) noexcept {
    SynopOpDescriptorInfo out{};
    const SynopStatus st = synop_opschema_get_op(opcode, &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<SynopOpDescriptorInfo> get_op_by_name(std::string_view name) {
    const std::string name_z(name);
    SynopOpDescriptorInfo out{};
    const SynopStatus st = synop_opschema_get_op_by_name(name_z.c_str(), &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<SynopOpNumericPolicyInfo> get_numeric_policy(
    uint32_t opcode
) noexcept {
    SynopOpNumericPolicyInfo out{};
    const SynopStatus st = synop_opschema_get_numeric_policy(opcode, &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<SynopOpDetailsInfo> get_op_details(uint32_t opcode) noexcept {
    SynopOpDetailsInfo out{};
    const SynopStatus st = synop_opschema_get_op_details(opcode, &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<std::vector<SynopInferredTensorMeta>> infer_core_op_meta(
    uint32_t opcode,
    std::span<const std::vector<int64_t>> input_shapes,
    std::span<const std::string_view> input_dtypes
) {
    if (input_shapes.size() != input_dtypes.size()) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "input_shapes and input_dtypes must have equal length"
        );
    }
    std::vector<size_t> ranks;
    ranks.reserve(input_shapes.size());
    std::vector<int64_t> dims_flat;
    for (const auto& shape : input_shapes) {
        ranks.push_back(shape.size());
        dims_flat.insert(dims_flat.end(), shape.begin(), shape.end());
    }
    std::vector<std::string> dtype_storage;
    dtype_storage.reserve(input_dtypes.size());
    std::vector<const char*> dtype_ptrs;
    dtype_ptrs.reserve(input_dtypes.size());
    for (std::string_view dt : input_dtypes) {
        dtype_storage.emplace_back(dt);
        dtype_ptrs.push_back(dtype_storage.back().c_str());
    }

    SynopInferredTensorMeta out_buf[4]{};
    size_t out_count = 0;
    const SynopStatus st = synop_opschema_infer_core_op_meta(
        opcode,
        input_shapes.size(),
        ranks.data(),
        dims_flat.data(),
        dims_flat.size(),
        dtype_ptrs.data(),
        out_buf,
        4u,
        &out_count
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return std::vector<SynopInferredTensorMeta>(out_buf, out_buf + out_count);
}

[[nodiscard]] inline Expected<SynopCompileContextCheck> check_compile_context(
    std::string_view stance = "default",
    std::string_view exec_mode = "eager",
    std::string_view sdpa_pref = "auto",
    bool flush_denormals = false,
    uint32_t frame_count = 0,
    uint32_t accum_count = 0
) {
    const std::string stance_z(stance);
    const std::string exec_mode_z(exec_mode);
    const std::string sdpa_pref_z(sdpa_pref);
    SynopCompileContextCheck out{};
    const SynopStatus st = synop_opschema_check_compile_context(
        stance_z.c_str(),
        exec_mode_z.c_str(),
        sdpa_pref_z.c_str(),
        flush_denormals,
        frame_count,
        accum_count,
        &out
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<SynopOpSchemaSlotCatalog> slot_catalog() noexcept {
    SynopOpSchemaSlotCatalog out{};
    const SynopStatus st = synop_opschema_slot_catalog(&out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

} // namespace synop::opschema
