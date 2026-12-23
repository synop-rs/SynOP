#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "synop/expected.hpp"
#include "synop/synop_c_autograd.h"

namespace synop {

namespace algebra {

[[nodiscard]] inline Expected<uint64_t> prime_field_mul(uint64_t p, uint64_t a, uint64_t b) noexcept {
    uint64_t out = 0;
    const SynopStatus st = synop_algebra_prime_field_mul(p, a, b, &out);
    if (st != SYNOP_OK) return Expected<uint64_t>::err(Error::from_last(st));
    return Expected<uint64_t>::ok(out);
}

[[nodiscard]] inline Expected<uint64_t> prime_field_inv(uint64_t p, uint64_t a) noexcept {
    uint64_t out = 0;
    const SynopStatus st = synop_algebra_prime_field_inv(p, a, &out);
    if (st != SYNOP_OK) return Expected<uint64_t>::err(Error::from_last(st));
    return Expected<uint64_t>::ok(out);
}

[[nodiscard]] inline Expected<std::array<double, 9>> so3_exp_map(const std::array<double, 3>& omega) noexcept {
    std::array<double, 9> r{};
    const SynopStatus st = synop_algebra_so3_exp_map(omega.data(), r.data());
    if (st != SYNOP_OK) return Expected<std::array<double, 9>>::err(Error::from_last(st));
    return Expected<std::array<double, 9>>::ok(r);
}

[[nodiscard]] inline Expected<std::array<double, 3>> so3_log_map(const std::array<double, 9>& r) noexcept {
    std::array<double, 3> omega{};
    const SynopStatus st = synop_algebra_so3_log_map(r.data(), omega.data());
    if (st != SYNOP_OK) return Expected<std::array<double, 3>>::err(Error::from_last(st));
    return Expected<std::array<double, 3>>::ok(omega);
}

}  // namespace algebra

namespace geometry {

[[nodiscard]] inline Expected<std::vector<double>> metric_raise_index(
    size_t dim, std::span<const double> g, std::span<const double> v_cov) {
    std::vector<double> out(dim, 0.0);
    const SynopStatus st = synop_geometry_metric_raise_index(dim, g.data(), v_cov.data(), out.data());
    if (st != SYNOP_OK) return Expected<std::vector<double>>::err(Error::from_last(st));
    return Expected<std::vector<double>>::ok(std::move(out));
}

[[nodiscard]] inline Expected<std::vector<double>> wedge_product(
    std::span<const double> u, std::span<const double> v) {
    if (u.size() != v.size()) {
        return Expected<std::vector<double>>::err(Error{SYNOP_ERR_INVALID_ARG, "wedge_product: length mismatch"});
    }
    const size_t d = u.size();
    std::vector<double> out(d * d, 0.0);
    const SynopStatus st = synop_geometry_wedge_product(d, u.data(), v.data(), out.data());
    if (st != SYNOP_OK) return Expected<std::vector<double>>::err(Error::from_last(st));
    return Expected<std::vector<double>>::ok(std::move(out));
}

}  // namespace geometry

namespace analysis {

[[nodiscard]] inline Expected<std::vector<double>> birkhoff_riemannian_step(
    size_t n, size_t sinkhorn_iters, std::span<const double> x, std::span<const double> grad, double lr) {
    std::vector<double> out(n * n, 0.0);
    const SynopStatus st = synop_analysis_birkhoff_riemannian_step(
        n, sinkhorn_iters, x.data(), grad.data(), lr, out.data());
    if (st != SYNOP_OK) return Expected<std::vector<double>>::err(Error::from_last(st));
    return Expected<std::vector<double>>::ok(std::move(out));
}

[[nodiscard]] inline Expected<std::vector<double>> simplex_project(std::span<const double> x) {
    std::vector<double> out(x.size(), 0.0);
    const SynopStatus st = synop_analysis_simplex_project(x.size(), x.data(), out.data());
    if (st != SYNOP_OK) return Expected<std::vector<double>>::err(Error::from_last(st));
    return Expected<std::vector<double>>::ok(std::move(out));
}

}  // namespace analysis

}  // namespace synop
