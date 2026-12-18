#pragma once

#include "SynopUnrealTypes.h"

namespace synop::unreal {

/**
 * Converts UE5 `PF_B8G8R8A8` (`FColor { B, G, R, A }`) pixels into a proven-finite NCHW
 * `[1, 3, Height, Width]` RGB `TypedTensor<FiniteState>` normalized to `[0.0f, 1.0f]`.
 */
[[nodiscard]] inline synop::Expected<synop::TypedTensor<synop::FiniteState>> Bgra8PixelsToNchwF32(
    const TArrayView<const FColor>& Pixels,
    uint32_t Width,
    uint32_t Height
) noexcept
{
    if (Width == 0u || Height == 0u)
    {
        return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "image width and height must be > 0");
    }

    const uint64_t Plane64 = static_cast<uint64_t>(Width) * static_cast<uint64_t>(Height);
    const size_t MaxSize = (std::numeric_limits<size_t>::max)();
    if (Plane64 == 0u || Plane64 > static_cast<uint64_t>(MaxSize / 3u))
    {
        return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "image dimensions overflow buffer capacity");
    }

    if (Pixels.Num() < 0 || static_cast<uint64_t>(Pixels.Num()) < Plane64)
    {
        return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "pixel buffer smaller than Width * Height");
    }

    const FColor* Src = Pixels.GetData();
    if (Src == nullptr)
    {
        return synop::ErrorInfo::make(SYNOP_ERR_NULL_POINTER, "pixel buffer pointer is null");
    }

    const size_t Plane = static_cast<size_t>(Plane64);
    std::vector<float> Nchw(Plane * 3u, 0.0f);

    constexpr float kInv255 = 1.0f / 255.0f;
    float* DstR = Nchw.data();
    float* DstG = DstR + Plane;
    float* DstB = DstG + Plane;

    for (size_t Idx = 0; Idx < Plane; ++Idx)
    {
        const FColor Px = Src[Idx];
        DstR[Idx] = static_cast<float>(Px.R) * kInv255;
        DstG[Idx] = static_cast<float>(Px.G) * kInv255;
        DstB[Idx] = static_cast<float>(Px.B) * kInv255;
    }

    const std::array<int64_t, 4> Dims = {
        1,
        3,
        static_cast<int64_t>(Height),
        static_cast<int64_t>(Width),
    };
    return synop::TypedTensor<synop::FiniteState>::from_f32_finite(Nchw, Dims);
}

/**
 * Downmixes interleaved UE5 float PCM (e.g., from `ISubmixBufferListener` or `USoundWave`)
 * into a proven-finite 1D `[NumFrames]` mono `TypedTensor<FiniteState>`.
 * Rejects empty inputs, misaligned channel counts, and any `NaN`/`+/-Inf` samples.
 */
[[nodiscard]] inline synop::Expected<synop::TypedTensor<synop::FiniteState>> InterleavedPcmToMonoTensorF32(
    const TArrayView<const float>& InterleavedPcm,
    uint32_t NumChannels
) noexcept
{
    if (NumChannels == 0u)
    {
        return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "NumChannels must be > 0");
    }
    if (InterleavedPcm.Num() <= 0)
    {
        return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "InterleavedPcm must be non-empty");
    }

    const float* Src = InterleavedPcm.GetData();
    if (Src == nullptr)
    {
        return synop::ErrorInfo::make(SYNOP_ERR_NULL_POINTER, "InterleavedPcm data pointer is null");
    }

    const size_t TotalSamples = static_cast<size_t>(InterleavedPcm.Num());
    const size_t Channels = static_cast<size_t>(NumChannels);
    if ((TotalSamples % Channels) != 0u)
    {
        return synop::ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "InterleavedPcm sample count must be an exact multiple of NumChannels"
        );
    }

    const size_t NumFrames = TotalSamples / Channels;
    const std::array<int64_t, 1> Dims = {static_cast<int64_t>(NumFrames)};

    if (Channels == 1u)
    {
        return synop::TypedTensor<synop::FiniteState>::from_f32_finite(
            std::span<const float>(Src, NumFrames),
            Dims
        );
    }

    std::vector<float> Mono(NumFrames, 0.0f);
    const double InvChannels = 1.0 / static_cast<double>(Channels);

    for (size_t Frame = 0; Frame < NumFrames; ++Frame)
    {
        double Sum = 0.0;
        const size_t Base = Frame * Channels;
        for (size_t Ch = 0; Ch < Channels; ++Ch)
        {
            const float Sample = Src[Base + Ch];
            if (!std::isfinite(Sample))
            {
                return synop::ErrorInfo::make(
                    SYNOP_ERR_NON_FINITE,
                    "InterleavedPcm contains non-finite sample"
                );
            }
            Sum += static_cast<double>(Sample);
        }
        Mono[Frame] = static_cast<float>(Sum * InvChannels);
    }

    return synop::TypedTensor<synop::FiniteState>::from_f32_finite(Mono, Dims);
}

} // namespace synop::unreal
