#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "synop/audio.hpp"
#include "synop/autograd.hpp"
#include "synop/compute.hpp"
#include "synop/dist.hpp"
#include "synop/dtype.hpp"
#include "synop/expected.hpp"
#include "synop/framework.hpp"
#include "synop/graph.hpp"
#include "synop/hal.hpp"
#include "synop/inspect.hpp"
#include "synop/io.hpp"
#include "synop/linalg.hpp"
#include "synop/math_engines.hpp"
#include "synop/model.hpp"
#include "synop/nn.hpp"
#include "synop/opschema.hpp"
#include "synop/rl.hpp"
#include "synop/rl_trainers.hpp"
#include "synop/safety.hpp"
#include "synop/serve.hpp"
#include "synop/synop_c.h"
#include "synop/tensor.hpp"
#include "synop/three_d.hpp"
#include "synop/vision.hpp"

namespace synop {

[[nodiscard]] inline std::string_view version() noexcept {
    const char* v = synop_version_utf8();
    return v != nullptr ? std::string_view(v) : std::string_view{};
}

[[nodiscard]] inline uint32_t abi_version() noexcept { return synop_abi_version(); }

[[nodiscard]] inline uint32_t core_op_count() noexcept { return synop_core_op_count(); }

[[nodiscard]] inline Expected<std::vector<std::string>> target_backends() {
    const size_t n = synop_target_backends_count();
    std::vector<std::string> out;
    out.reserve(n);
    char buf[64]{};
    for (size_t i = 0; i < n; ++i) {
        size_t len = 0;
        const SynopStatus st = synop_target_backend_at(i, buf, sizeof(buf), &len);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.emplace_back(buf, len);
    }
    return out;
}

} // namespace synop

#include "synop/diagnostics.hpp"
#include "synop/translate.hpp"
