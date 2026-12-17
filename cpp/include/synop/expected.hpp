#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <string_view>
#include <type_traits>
#include <utility>

#include "synop/synop_c.h"

namespace synop {

/// 288-byte fixed-layout, noexcept error record (works identically under `-fno-exceptions -fno-rtti`).
struct ErrorInfo {
    SynopStatus code{SYNOP_OK};
    uint32_t len{0};
    char message[280]{};

    [[nodiscard]] bool ok() const noexcept { return code == SYNOP_OK; }
    [[nodiscard]] std::string_view message_view() const noexcept {
        return std::string_view(message, static_cast<size_t>(len));
    }

    static ErrorInfo from_last_error(SynopStatus status) noexcept {
        ErrorInfo info{};
        info.code = status;
        size_t n = 0;
        const char* raw = synop_last_error_utf8(&n);
        if (raw != nullptr && n > 0) {
            const size_t copy_n = n < 279 ? n : 279;
            std::memcpy(info.message, raw, copy_n);
            info.message[copy_n] = '\0';
            info.len = static_cast<uint32_t>(copy_n);
        }
        return info;
    }

    static ErrorInfo make(SynopStatus status, std::string_view msg) noexcept {
        ErrorInfo info{};
        info.code = status;
        const size_t copy_n = msg.size() < 279 ? msg.size() : 279;
        if (copy_n > 0) {
            std::memcpy(info.message, msg.data(), copy_n);
        }
        info.message[copy_n] = '\0';
        info.len = static_cast<uint32_t>(copy_n);
        return info;
    }
};
static_assert(sizeof(ErrorInfo) == 288, "synop::ErrorInfo must be exactly 288 bytes");

/// Zero-overhead `Expected<T>` compatible with BOTH standard C++20 and `-fno-exceptions -fno-rtti`.
template <typename T>
class [[nodiscard]] Expected {
public:
    Expected(T value) noexcept(std::is_nothrow_move_constructible_v<T>)
        : has_value_(true) {
        new (&storage_.value) T(std::move(value));
    }

    Expected(ErrorInfo err) noexcept : has_value_(false) {
        new (&storage_.error) ErrorInfo(err);
    }

    Expected(Expected&& other) noexcept(std::is_nothrow_move_constructible_v<T>)
        : has_value_(other.has_value_) {
        if (has_value_) {
            new (&storage_.value) T(std::move(other.storage_.value));
        } else {
            new (&storage_.error) ErrorInfo(other.storage_.error);
        }
    }

    Expected& operator=(Expected&& other) noexcept(std::is_nothrow_move_constructible_v<T>) {
        if (this != &other) {
            destroy();
            has_value_ = other.has_value_;
            if (has_value_) {
                new (&storage_.value) T(std::move(other.storage_.value));
            } else {
                new (&storage_.error) ErrorInfo(other.storage_.error);
            }
        }
        return *this;
    }

    Expected(const Expected&) = delete;
    Expected& operator=(const Expected&) = delete;

    ~Expected() noexcept { destroy(); }

    [[nodiscard]] bool has_value() const noexcept { return has_value_; }
    [[nodiscard]] explicit operator bool() const noexcept { return has_value_; }

    [[nodiscard]] T& value() & noexcept { return storage_.value; }
    [[nodiscard]] const T& value() const& noexcept { return storage_.value; }
    [[nodiscard]] T&& value() && noexcept { return std::move(storage_.value); }

    [[nodiscard]] const ErrorInfo& error() const noexcept { return storage_.error; }

private:
    void destroy() noexcept {
        if (has_value_) {
            storage_.value.~T();
        } else {
            storage_.error.~ErrorInfo();
        }
    }

    union Storage {
        T value;
        ErrorInfo error;
        Storage() noexcept {}
        ~Storage() noexcept {}
    } storage_;
    bool has_value_;
};

template <>
class [[nodiscard]] Expected<void> {
public:
    Expected() noexcept : error_{}, has_value_(true) {}
    Expected(ErrorInfo err) noexcept : error_(err), has_value_(false) {}

    [[nodiscard]] bool has_value() const noexcept { return has_value_; }
    [[nodiscard]] explicit operator bool() const noexcept { return has_value_; }
    [[nodiscard]] const ErrorInfo& error() const noexcept { return error_; }

private:
    ErrorInfo error_;
    bool has_value_;
};

} // namespace synop
