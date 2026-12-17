#pragma once

#include <cstdint>
#include <span>

#include "synop/expected.hpp"
#include "synop/synop_c.h"

namespace synop {

/// 4-byte guaranteed finite f32 (`!NaN && !±Inf`), mirroring Rust `FiniteF32`.
class FiniteF32 {
public:
    static Expected<FiniteF32> try_new(float v) noexcept {
        float out = 0.0f;
        const SynopStatus st = synop_validate_finite_f32(v, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return FiniteF32(out);
    }

    [[nodiscard]] constexpr float get() const noexcept { return value_; }

private:
    explicit constexpr FiniteF32(float v) noexcept : value_(v) {}
    float value_;
};
static_assert(sizeof(FiniteF32) == 4, "FiniteF32 must be 4 bytes");

/// 8-byte guaranteed finite f64 (`!NaN && !±Inf`), mirroring Rust `FiniteF64`.
class FiniteF64 {
public:
    static Expected<FiniteF64> try_new(double v) noexcept {
        double out = 0.0;
        const SynopStatus st = synop_validate_finite_f64(v, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return FiniteF64(out);
    }

    [[nodiscard]] constexpr double get() const noexcept { return value_; }

private:
    explicit constexpr FiniteF64(double v) noexcept : value_(v) {}
    double value_;
};
static_assert(sizeof(FiniteF64) == 8, "FiniteF64 must be 8 bytes");

/// 4-byte guaranteed strictly-positive finite f32 (`v > 0 && finite`), mirroring Rust `PositiveF32`.
class PositiveF32 {
public:
    static Expected<PositiveF32> try_new(float v) noexcept {
        float out = 0.0f;
        const SynopStatus st = synop_validate_positive_f32(v, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return PositiveF32(out);
    }

    [[nodiscard]] constexpr float get() const noexcept { return value_; }

private:
    explicit constexpr PositiveF32(float v) noexcept : value_(v) {}
    float value_;
};
static_assert(sizeof(PositiveF32) == 4, "PositiveF32 must be 4 bytes");

/// 4-byte guaranteed non-negative finite f32 (`v >= 0 && finite`).
class NonNegativeF32 {
public:
    static Expected<NonNegativeF32> try_new(float v) noexcept {
        float out = 0.0f;
        const SynopStatus st = synop_validate_non_negative_f32(v, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return NonNegativeF32(out);
    }

    [[nodiscard]] constexpr float get() const noexcept { return value_; }

private:
    explicit constexpr NonNegativeF32(float v) noexcept : value_(v) {}
    float value_;
};
static_assert(sizeof(NonNegativeF32) == 4, "NonNegativeF32 must be 4 bytes");

/// 4-byte guaranteed unit-interval finite f32 (`0.0 <= v <= 1.0`).
class UnitIntervalF32 {
public:
    static Expected<UnitIntervalF32> try_new(float v) noexcept {
        float out = 0.0f;
        const SynopStatus st = synop_validate_unit_interval_f32(v, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return UnitIntervalF32(out);
    }

    [[nodiscard]] constexpr float get() const noexcept { return value_; }

private:
    explicit constexpr UnitIntervalF32(float v) noexcept : value_(v) {}
    float value_;
};
static_assert(sizeof(UnitIntervalF32) == 4, "UnitIntervalF32 must be 4 bytes");

/// 4-byte guaranteed finite log-probability (`v <= 0 && finite`).
class LogProbF32 {
public:
    static Expected<LogProbF32> try_new(float v) noexcept {
        float out = 0.0f;
        const SynopStatus st = synop_validate_log_prob_f32(v, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return LogProbF32(out);
    }

    [[nodiscard]] constexpr float get() const noexcept { return value_; }

private:
    explicit constexpr LogProbF32(float v) noexcept : value_(v) {}
    float value_;
};
static_assert(sizeof(LogProbF32) == 4, "LogProbF32 must be 4 bytes");

/// 8-byte guaranteed non-zero device address (NULL excluded by construction).
class DeviceAddr {
public:
    static Expected<DeviceAddr> try_new(uint64_t raw) noexcept {
        if (!synop_is_valid_device_addr(raw)) {
            return ErrorInfo::make(SYNOP_ERR_NULL_POINTER, "DeviceAddr cannot be 0 (NULL)");
        }
        return DeviceAddr(raw);
    }

    [[nodiscard]] constexpr uint64_t get() const noexcept { return addr_; }

private:
    explicit constexpr DeviceAddr(uint64_t raw) noexcept : addr_(raw) {}
    uint64_t addr_;
};
static_assert(sizeof(DeviceAddr) == 8, "DeviceAddr must be 8 bytes");

inline Expected<void> validate_f32_slice(std::span<const float> data) noexcept {
    size_t bad_idx = 0;
    const SynopStatus st = synop_validate_f32_slice(data.data(), data.size(), &bad_idx);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return {};
}

inline Expected<void> validate_f64_slice(std::span<const double> data) noexcept {
    size_t bad_idx = 0;
    const SynopStatus st = synop_validate_f64_slice(data.data(), data.size(), &bad_idx);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return {};
}

[[nodiscard]] inline SynopStatus last_error_code() noexcept {
    return synop_last_error_code();
}

inline void clear_last_error() noexcept {
    synop_clear_last_error();
}

inline Expected<SynopNumericStatusInfo> numeric_status_snapshot() noexcept {
    SynopNumericStatusInfo info{};
    const SynopStatus st = synop_numeric_status_snapshot(&info);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return info;
}

inline Expected<void> numeric_status_clear() noexcept {
    const SynopStatus st = synop_numeric_status_clear();
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return {};
}

} // namespace synop
