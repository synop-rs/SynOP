#pragma once

#include "SynopUnrealTypes.h"

namespace synop::unreal {

namespace detail {

inline constexpr double kCentimetersToMeters = 0.01;
inline constexpr double kMetersToCentimeters = 100.0;
inline constexpr double kDegToRad = 3.14159265358979323846 / 180.0;

/**
 * Converts a UE5 LWC `FQuat` (X, Y, Z, W) into a row-major 3x3 rotation matrix `R_ue`
 * acting on column vectors (`v' = R_ue * v`). Normalizes the quaternion in double precision.
 */
[[nodiscard]] inline std::array<double, 9> QuatToMatrix3x3Double(const FQuat& Quat) noexcept
{
    double Qx = static_cast<double>(Quat.X);
    double Qy = static_cast<double>(Quat.Y);
    double Qz = static_cast<double>(Quat.Z);
    double Qw = static_cast<double>(Quat.W);

    const double NormSq = (Qx * Qx) + (Qy * Qy) + (Qz * Qz) + (Qw * Qw);
    if (!(NormSq > 0.0) || !std::isfinite(NormSq))
    {
        return {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    }

    const double InvNorm = 1.0 / std::sqrt(NormSq);
    Qx *= InvNorm;
    Qy *= InvNorm;
    Qz *= InvNorm;
    Qw *= InvNorm;

    const double XX = Qx * Qx;
    const double YY = Qy * Qy;
    const double ZZ = Qz * Qz;
    const double XY = Qx * Qy;
    const double XZ = Qx * Qz;
    const double YZ = Qy * Qz;
    const double WX = Qw * Qx;
    const double WY = Qw * Qy;
    const double WZ = Qw * Qz;

    return {
        1.0 - 2.0 * (YY + ZZ), 2.0 * (XY - WZ),       2.0 * (XZ + WY),
        2.0 * (XY + WZ),       1.0 - 2.0 * (XX + ZZ), 2.0 * (YZ - WX),
        2.0 * (XZ - WY),       2.0 * (YZ + WX),       1.0 - 2.0 * (XX + YY),
    };
}

/**
 * Similarity transform `R_cv = P * R_ue * P^T` where `P` maps UE5 Left-Handed Z-Up
 * (+X forward, +Y right, +Z up) into OpenCV/COLMAP Right-Handed Y-Down
 * (+X right, +Y down, +Z forward):
 *     P = [[ 0,  1,  0],
 *          [ 0,  0, -1],
 *          [ 1,  0,  0]]
 * Because `det(P) = -1` and `P * P^T = I`, `det(R_cv) = +1` and `R_cv` is guaranteed in SO(3).
 */
[[nodiscard]] inline std::array<double, 9> SimilarityUeToOpenCvDouble(
    const std::array<double, 9>& RUe
) noexcept
{
    const double R00 = RUe[0];
    const double R01 = RUe[1];
    const double R02 = RUe[2];
    const double R10 = RUe[3];
    const double R11 = RUe[4];
    const double R12 = RUe[5];
    const double R20 = RUe[6];
    const double R21 = RUe[7];
    const double R22 = RUe[8];

    return {
         R11, -R12,  R10,
        -R21,  R22, -R20,
         R01, -R02,  R00,
    };
}

/**
 * Extracts a canonical normalized unit quaternion `[qw, qx, qy, qz]` (`qw >= 0`)
 * from a row-major 3x3 SO(3) rotation matrix via Shepperd's method.
 */
[[nodiscard]] inline std::array<double, 4> Matrix3x3ToQuatWxyzDouble(
    const std::array<double, 9>& R
) noexcept
{
    const double R00 = R[0];
    const double R01 = R[1];
    const double R02 = R[2];
    const double R10 = R[3];
    const double R11 = R[4];
    const double R12 = R[5];
    const double R20 = R[6];
    const double R21 = R[7];
    const double R22 = R[8];

    double Qw = 1.0;
    double Qx = 0.0;
    double Qy = 0.0;
    double Qz = 0.0;

    const double Trace = R00 + R11 + R22;
    if (Trace > 0.0)
    {
        const double S = 2.0 * std::sqrt(Trace + 1.0);
        Qw = 0.25 * S;
        Qx = (R21 - R12) / S;
        Qy = (R02 - R20) / S;
        Qz = (R10 - R01) / S;
    }
    else if (R00 > R11 && R00 > R22)
    {
        const double S = 2.0 * std::sqrt(1.0 + R00 - R11 - R22);
        Qw = (R21 - R12) / S;
        Qx = 0.25 * S;
        Qy = (R01 + R10) / S;
        Qz = (R02 + R20) / S;
    }
    else if (R11 > R22)
    {
        const double S = 2.0 * std::sqrt(1.0 + R11 - R00 - R22);
        Qw = (R02 - R20) / S;
        Qx = (R01 + R10) / S;
        Qy = 0.25 * S;
        Qz = (R12 + R21) / S;
    }
    else
    {
        const double S = 2.0 * std::sqrt(1.0 + R22 - R00 - R11);
        Qw = (R10 - R01) / S;
        Qx = (R02 + R20) / S;
        Qy = (R12 + R21) / S;
        Qz = 0.25 * S;
    }

    const double NormSq = (Qw * Qw) + (Qx * Qx) + (Qy * Qy) + (Qz * Qz);
    if (NormSq > 0.0 && std::isfinite(NormSq))
    {
        const double InvNorm = 1.0 / std::sqrt(NormSq);
        Qw *= InvNorm;
        Qx *= InvNorm;
        Qy *= InvNorm;
        Qz *= InvNorm;
    }
    else
    {
        return {1.0, 0.0, 0.0, 0.0};
    }

    if (Qw < 0.0)
    {
        Qw = -Qw;
        Qx = -Qx;
        Qy = -Qy;
        Qz = -Qz;
    }

    return {Qw, Qx, Qy, Qz};
}

} // namespace detail

/**
 * Converts a UE5 Left-Handed Z-Up Centimeters LWC position (`FVector`, double) into
 * OpenCV/COLMAP Right-Handed Y-Down Meters (`float[3]`):
 *   `X_cv =  Y_ue / 100.0`
 *   `Y_cv = -Z_ue / 100.0`
 *   `Z_cv =  X_ue / 100.0`
 */
[[nodiscard]] inline std::array<float, 3> UePositionCmToOpenCvMeters(const FVector& PosCm) noexcept
{
    return {
        static_cast<float>(static_cast<double>(PosCm.Y) * detail::kCentimetersToMeters),
        static_cast<float>(-static_cast<double>(PosCm.Z) * detail::kCentimetersToMeters),
        static_cast<float>(static_cast<double>(PosCm.X) * detail::kCentimetersToMeters),
    };
}

/**
 * Converts an OpenCV/COLMAP Right-Handed Y-Down Meters position (`float[3]`) back into
 * a UE5 Left-Handed Z-Up Centimeters LWC position (`FVector`, double):
 *   `X_ue =  Z_cv * 100.0`
 *   `Y_ue =  X_cv * 100.0`
 *   `Z_ue = -Y_cv * 100.0`
 */
[[nodiscard]] inline FVector OpenCvMetersToUePositionCm(std::span<const float, 3> PosM) noexcept
{
    return FVector(
        static_cast<double>(PosM[2]) * detail::kMetersToCentimeters,
        static_cast<double>(PosM[0]) * detail::kMetersToCentimeters,
        -static_cast<double>(PosM[1]) * detail::kMetersToCentimeters
    );
}

/**
 * Builds a 72-byte `SynopCameraIntrinsics` from UE5 horizontal FOV (degrees), viewport dimensions,
 * and clipping planes in centimeters (`NearCm`, `FarCm` validated and converted to meters).
 */
[[nodiscard]] inline synop::Expected<SynopCameraIntrinsics> UeCameraToIntrinsics(
    float HorizontalFovDeg,
    uint32_t Width,
    uint32_t Height,
    float NearCm,
    float FarCm
) noexcept
{
    if (Width == 0u || Height == 0u)
    {
        return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "camera width and height must be > 0");
    }
    if (!std::isfinite(HorizontalFovDeg))
    {
        return synop::ErrorInfo::make(SYNOP_ERR_NON_FINITE, "HorizontalFovDeg must be finite");
    }
    if (HorizontalFovDeg <= 0.0f || HorizontalFovDeg >= 180.0f)
    {
        return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "HorizontalFovDeg must be in (0, 180)");
    }
    if (!std::isfinite(NearCm) || !std::isfinite(FarCm))
    {
        return synop::ErrorInfo::make(SYNOP_ERR_NON_FINITE, "camera clipping planes must be finite");
    }

    const double NearMeters = static_cast<double>(NearCm) * detail::kCentimetersToMeters;
    const double FarMeters = static_cast<double>(FarCm) * detail::kCentimetersToMeters;
    if (!(NearMeters > 0.0) || !(FarMeters > NearMeters))
    {
        return synop::ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "camera clipping planes must satisfy 0 < NearCm < FarCm"
        );
    }

    const double HalfFovRad = 0.5 * static_cast<double>(HorizontalFovDeg) * detail::kDegToRad;
    const double TanHalfFov = std::tan(HalfFovRad);
    if (!(TanHalfFov > 0.0) || !std::isfinite(TanHalfFov))
    {
        return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "invalid camera focal tangent");
    }

    const float FocalPx = static_cast<float>((0.5 * static_cast<double>(Width)) / TanHalfFov);
    if (!std::isfinite(FocalPx) || !(FocalPx > 0.0f))
    {
        return synop::ErrorInfo::make(SYNOP_ERR_NON_FINITE, "computed camera focal length is invalid");
    }

    return synop::three_d::camera_intrinsics_identity(Width, Height, FocalPx);
}

/**
 * Converts a UE5 LWC rotation `FQuat` into a row-major 3x3 OpenCV/COLMAP SO(3) rotation matrix
 * via the exact similarity transform `R_cv = P * R_ue * P^T`.
 */
[[nodiscard]] inline std::array<float, 9> UeRotationToOpenCvMatrix3x3(const FQuat& RotationUe) noexcept
{
    const std::array<double, 9> RUe = detail::QuatToMatrix3x3Double(RotationUe);
    const std::array<double, 9> RCv = detail::SimilarityUeToOpenCvDouble(RUe);
    return {
        static_cast<float>(RCv[0]), static_cast<float>(RCv[1]), static_cast<float>(RCv[2]),
        static_cast<float>(RCv[3]), static_cast<float>(RCv[4]), static_cast<float>(RCv[5]),
        static_cast<float>(RCv[6]), static_cast<float>(RCv[7]), static_cast<float>(RCv[8]),
    };
}

/**
 * Converts a UE5 LWC transform (`LocationCm`, `RotationUe`) into a 7-float OpenCV/COLMAP pose
 * `[tx, ty, tz, qw, qx, qy, qz]` using meters and the exact SO(3) similarity transform
 * `R_cv = P * R_ue * P^T`.
 */
[[nodiscard]] inline std::array<float, 7> UeTransformToOpenCvPose7(
    const FVector& LocationCm,
    const FQuat& RotationUe
) noexcept
{
    const std::array<float, 3> TransMeters = UePositionCmToOpenCvMeters(LocationCm);
    const std::array<double, 9> RUe = detail::QuatToMatrix3x3Double(RotationUe);
    const std::array<double, 9> RCv = detail::SimilarityUeToOpenCvDouble(RUe);
    const std::array<double, 4> QuatWxyz = detail::Matrix3x3ToQuatWxyzDouble(RCv);

    return {
        TransMeters[0],
        TransMeters[1],
        TransMeters[2],
        static_cast<float>(QuatWxyz[0]),
        static_cast<float>(QuatWxyz[1]),
        static_cast<float>(QuatWxyz[2]),
        static_cast<float>(QuatWxyz[3]),
    };
}

} // namespace synop::unreal
