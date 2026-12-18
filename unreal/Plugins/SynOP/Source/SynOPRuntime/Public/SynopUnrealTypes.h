#pragma once

#if defined(__UNREAL__)
#include "CoreMinimal.h"
#endif

#ifndef THIRD_PARTY_INCLUDES_START
#define THIRD_PARTY_INCLUDES_START
#endif

#ifndef THIRD_PARTY_INCLUDES_END
#define THIRD_PARTY_INCLUDES_END
#endif

THIRD_PARTY_INCLUDES_START
#pragma push_macro("check")
#pragma push_macro("verify")
#pragma push_macro("ensure")
#pragma push_macro("checkf")
#pragma push_macro("TEXT")
#pragma push_macro("PI")
#pragma push_macro("TRUE")
#pragma push_macro("FALSE")
#pragma push_macro("ERROR")
#pragma push_macro("near")
#pragma push_macro("far")
#pragma push_macro("small")
#pragma push_macro("interface")
#pragma push_macro("min")
#pragma push_macro("max")
#undef check
#undef verify
#undef ensure
#undef checkf
#undef TEXT
#undef PI
#undef TRUE
#undef FALSE
#undef ERROR
#undef near
#undef far
#undef small
#undef interface
#undef min
#undef max

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "synop/synop.hpp"

#pragma pop_macro("max")
#pragma pop_macro("min")
#pragma pop_macro("interface")
#pragma pop_macro("small")
#pragma pop_macro("far")
#pragma pop_macro("near")
#pragma pop_macro("ERROR")
#pragma pop_macro("FALSE")
#pragma pop_macro("TRUE")
#pragma pop_macro("PI")
#pragma pop_macro("TEXT")
#pragma pop_macro("checkf")
#pragma pop_macro("ensure")
#pragma pop_macro("verify")
#pragma pop_macro("check")
THIRD_PARTY_INCLUDES_END

namespace synop::unreal {

/**
 * Constructs a proven-finite `synop::TypedTensor<synop::FiniteState>` from a UE5 `TArrayView<const float>`.
 * Rejects any `NaN` or `+/-Inf` across the Rust FFI boundary with `SYNOP_ERR_NON_FINITE`.
 */
[[nodiscard]] inline synop::Expected<synop::TypedTensor<synop::FiniteState>> FromTArrayViewFinite(
    const TArrayView<const float>& Data,
    std::span<const int64_t> Dims
) noexcept
{
    if (Data.Num() < 0)
    {
        return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "TArrayView length must be non-negative");
    }

    const size_t Count = static_cast<size_t>(Data.Num());
    const float* Ptr = (Count > 0) ? Data.GetData() : nullptr;
    if (Count > 0 && Ptr == nullptr)
    {
        return synop::ErrorInfo::make(SYNOP_ERR_NULL_POINTER, "TArrayView data pointer is null");
    }

    return synop::TypedTensor<synop::FiniteState>::from_f32_finite(
        std::span<const float>(Ptr, Count),
        Dims
    );
}

/**
 * Copies F32 elements from a `synop::Tensor` directly into a UE5 `TArray<float>` without an
 * intermediate heap buffer. Resizes `Out` to `Src.numel()`.
 */
[[nodiscard]] inline synop::Expected<void> CopyF32ToTArray(
    const synop::Tensor& Src,
    TArray<float>& Out
) noexcept
{
    if (!Src.valid())
    {
        return synop::ErrorInfo::make(SYNOP_ERR_NULL_POINTER, "source tensor handle is null");
    }

    const auto NumelRes = Src.numel();
    if (!NumelRes)
    {
        return NumelRes.error();
    }

    const size_t Count = NumelRes.value();
    const size_t MaxInt32 = static_cast<size_t>((std::numeric_limits<int32_t>::max)());
    if (Count > MaxInt32)
    {
        return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "tensor element count exceeds TArray int32 capacity");
    }

    Out.SetNumUninitialized(static_cast<int32_t>(Count));
    if (Count == 0)
    {
        return {};
    }

    const SynopStatus Status = synop_tensor_copy_f32(Src.raw_handle(), Out.GetData(), Count);
    if (Status != SYNOP_OK)
    {
        return synop::ErrorInfo::from_last_error(Status);
    }

    return {};
}

/**
 * Convenience overload for copying a `synop::TypedTensor<State>` directly into a UE5 `TArray<float>`.
 */
template <typename State>
[[nodiscard]] inline synop::Expected<void> CopyF32ToTArray(
    const synop::TypedTensor<State>& Src,
    TArray<float>& Out
) noexcept
{
    return CopyF32ToTArray(Src.as_tensor(), Out);
}

} // namespace synop::unreal
