/* Live Unreal Engine 5 (UE 5.3+) Native C++20 Adapter Test
 *
 * Compiles and executes ALL 4 UE5 plugin headers directly against live `libsynop_ffi.so`
 * under `-std=c++20 -fno-exceptions -fno-rtti -Wall -Wextra -Werror` with ALL 15 toxic
 * UE5 `CoreMinimal.h` + `Windows.h` macros defined BEFORE including any plugin header!
 */

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// ============================================================================
// 1. Pollute the translation unit with ALL 15 UE5 CoreMinimal.h + Windows.h macros
// ============================================================================
#define check(expr) do { if (!(expr)) { __builtin_trap(); } } while (0)
#define verify(expr) do { if (!(expr)) { __builtin_trap(); } } while (0)
#define ensure(expr) (!!(expr))
#define checkf(expr, ...) do { if (!(expr)) { __builtin_trap(); } } while (0)
#define TEXT(x) u"" x
#define PI (3.1415926535897932f)
#define TRUE 1
#define FALSE 0
#define ERROR 0
#define near
#define far
#define small char
#define interface struct
#define min(a, b) (((a) < (b)) ? (a) : (b))
#define max(a, b) (((a) > (b)) ? (a) : (b))

// ============================================================================
// 2. Test-only UE5 CoreMinimal.h shim types (UE 5.3+ LWC double precision)
//    Mirrors `csharp/tests/SynOP.UnityAdapterTests/UnityShims.cs`.
// ============================================================================
#define THIRD_PARTY_INCLUDES_START
#define THIRD_PARTY_INCLUDES_END

struct FVector
{
    double X{0.0};
    double Y{0.0};
    double Z{0.0};

    constexpr FVector() noexcept = default;
    constexpr FVector(double InX, double InY, double InZ) noexcept : X(InX), Y(InY), Z(InZ) {}
};

struct FQuat
{
    double X{0.0};
    double Y{0.0};
    double Z{0.0};
    double W{1.0};

    constexpr FQuat() noexcept = default;
    constexpr FQuat(double InX, double InY, double InZ, double InW) noexcept
        : X(InX), Y(InY), Z(InZ), W(InW) {}
};

struct FMatrix
{
    double M[4][4]{{1.0, 0.0, 0.0, 0.0},
                   {0.0, 1.0, 0.0, 0.0},
                   {0.0, 0.0, 1.0, 0.0},
                   {0.0, 0.0, 0.0, 1.0}};
};

// UE5 PF_B8G8R8A8 little-endian memory layout (`{ B, G, R, A }`)
struct FColor
{
    uint8_t B{0};
    uint8_t G{0};
    uint8_t R{0};
    uint8_t A{255};

    constexpr FColor() noexcept = default;
    constexpr FColor(uint8_t InR, uint8_t InG, uint8_t InB, uint8_t InA = 255) noexcept
        : B(InB), G(InG), R(InR), A(InA) {}
};
static_assert(sizeof(FColor) == 4, "UE5 FColor must be 4-byte BGRA8");

template <typename T>
class TArray
{
public:
    TArray() noexcept = default;

    explicit TArray(int32_t InitialCount) noexcept { SetNumUninitialized(InitialCount); }

    TArray(const T* Src, int32_t InCount) noexcept
    {
        if (InCount > 0 && Src != nullptr)
        {
            SetNumUninitialized(InCount);
            for (int32_t i = 0; i < InCount; ++i)
            {
                Data_[i] = Src[i];
            }
        }
    }

    ~TArray() noexcept { delete[] Data_; }

    TArray(const TArray&) = delete;
    TArray& operator=(const TArray&) = delete;

    TArray(TArray&& Other) noexcept
        : Data_(Other.Data_), Count_(Other.Count_), Capacity_(Other.Capacity_)
    {
        Other.Data_ = nullptr;
        Other.Count_ = 0;
        Other.Capacity_ = 0;
    }

    TArray& operator=(TArray&& Other) noexcept
    {
        if (this != &Other)
        {
            delete[] Data_;
            Data_ = Other.Data_;
            Count_ = Other.Count_;
            Capacity_ = Other.Capacity_;
            Other.Data_ = nullptr;
            Other.Count_ = 0;
            Other.Capacity_ = 0;
        }
        return *this;
    }

    void SetNumUninitialized(int32_t NewNum) noexcept
    {
        if (NewNum <= 0)
        {
            Count_ = 0;
            return;
        }
        if (NewNum > Capacity_)
        {
            T* NewBuf = new T[static_cast<size_t>(NewNum)];
            const int32_t CopyCount = (Count_ < NewNum) ? Count_ : NewNum;
            for (int32_t i = 0; i < CopyCount; ++i)
            {
                NewBuf[i] = Data_[i];
            }
            delete[] Data_;
            Data_ = NewBuf;
            Capacity_ = NewNum;
        }
        Count_ = NewNum;
    }

    [[nodiscard]] T* GetData() noexcept { return Data_; }
    [[nodiscard]] const T* GetData() const noexcept { return Data_; }
    [[nodiscard]] int32_t Num() const noexcept { return Count_; }
    [[nodiscard]] T& operator[](int32_t Idx) noexcept { return Data_[Idx]; }
    [[nodiscard]] const T& operator[](int32_t Idx) const noexcept { return Data_[Idx]; }

private:
    T* Data_{nullptr};
    int32_t Count_{0};
    int32_t Capacity_{0};
};

template <typename T>
class TArrayView
{
public:
    constexpr TArrayView() noexcept = default;
    constexpr TArrayView(T* InData, int32_t InNum) noexcept : Data_(InData), Count_(InNum) {}

    template <typename U>
    TArrayView(const TArray<U>& Arr) noexcept : Data_(Arr.GetData()), Count_(Arr.Num()) {}

    template <typename U>
    TArrayView(TArray<U>& Arr) noexcept : Data_(Arr.GetData()), Count_(Arr.Num()) {}

    [[nodiscard]] constexpr T* GetData() const noexcept { return Data_; }
    [[nodiscard]] constexpr int32_t Num() const noexcept { return Count_; }
    [[nodiscard]] constexpr T& operator[](int32_t Idx) const noexcept { return Data_[Idx]; }

private:
    T* Data_{nullptr};
    int32_t Count_{0};
};

// ============================================================================
// 3. Include ALL 4 ACTUAL UE5 plugin headers under full macro pollution
// ============================================================================
#include "SynopUnrealTypes.h"
#include "SynopUnrealSpatial.h"
#include "SynopUnrealMedia.h"
#include "SynopVecEnvBridge.h"

// Verify ALL 15 UE5/Windows macros were cleanly preserved (popped) after plugin headers!
#if !defined(check) || !defined(verify) || !defined(ensure) || !defined(checkf) || \
    !defined(TEXT) || !defined(PI) || !defined(TRUE) || !defined(FALSE) || \
    !defined(ERROR) || !defined(near) || !defined(far) || !defined(small) || \
    !defined(interface) || !defined(min) || !defined(max)
#error "Plugin headers failed to preserve UE5/Windows macro definitions!"
#endif

// ============================================================================
// 4. Test Assertions & Helpers (no exceptions, no RTTI)
// ============================================================================
#define REQUIRE(cond)                                                                      \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

#define REQUIRE_NEAR(a, b, tol)                                                            \
    do {                                                                                   \
        const double _a = static_cast<double>(a);                                          \
        const double _b = static_cast<double>(b);                                          \
        if (!std::isfinite(_a) || !std::isfinite(_b) || std::fabs(_a - _b) > (tol)) {      \
            std::fprintf(                                                                  \
                stderr, "FAIL %s:%d: |%g - %g| > %g\n", __FILE__, __LINE__, _a, _b, (tol)  \
            );                                                                             \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

namespace {

std::array<double, 3> RotateByQuatWxyz(
    const std::array<float, 4>& Qwxyz,
    const std::array<double, 3>& V
) noexcept
{
    const double W = static_cast<double>(Qwxyz[0]);
    const double X = static_cast<double>(Qwxyz[1]);
    const double Y = static_cast<double>(Qwxyz[2]);
    const double Z = static_cast<double>(Qwxyz[3]);

    // Hamilton product q * (0, v) * q^-1
    const double Tx = 2.0 * (Y * V[2] - Z * V[1]);
    const double Ty = 2.0 * (Z * V[0] - X * V[2]);
    const double Tz = 2.0 * (X * V[1] - Y * V[0]);

    return {
        V[0] + W * Tx + (Y * Tz - Z * Ty),
        V[1] + W * Ty + (Z * Tx - X * Tz),
        V[2] + W * Tz + (X * Ty - Y * Tx),
    };
}

// ============================================================================
// Test 1: SynopUnrealTypes — FromTArrayViewFinite + CopyF32ToTArray + NaN/Inf guard
// ============================================================================
void TestUnrealTypes()
{
    namespace ue = synop::unreal;

    const float RawValues[6] = {1.5f, -2.25f, 3.0f, 0.0f, 4.75f, -0.5f};
    const TArray<float> InputArr(RawValues, 6);
    const std::array<int64_t, 2> Dims = {2, 3};

    auto TensorRes = ue::FromTArrayViewFinite(TArrayView<const float>(InputArr), Dims);
    REQUIRE(TensorRes.has_value());
    REQUIRE(TensorRes.value().valid());

    TArray<float> RoundTrip;
    auto CopyRes = ue::CopyF32ToTArray(TensorRes.value().as_tensor(), RoundTrip);
    REQUIRE(CopyRes.has_value());
    REQUIRE(RoundTrip.Num() == 6);
    for (int32_t i = 0; i < 6; ++i)
    {
        REQUIRE_NEAR(RoundTrip[i], RawValues[i], 1e-6);
    }

    // NaN rejection via Rust finite ingress
    const float NanValues[4] = {1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f, 3.0f};
    const std::array<int64_t, 1> Dims4 = {4};
    auto NanRes = ue::FromTArrayViewFinite(TArrayView<const float>(NanValues, 4), Dims4);
    REQUIRE(!NanRes.has_value());
    REQUIRE(NanRes.error().code == SYNOP_ERR_NON_FINITE);

    // +Inf rejection via Rust finite ingress
    const float InfValues[4] = {1.0f, std::numeric_limits<float>::infinity(), 2.0f, 3.0f};
    auto InfRes = ue::FromTArrayViewFinite(TArrayView<const float>(InfValues, 4), Dims4);
    REQUIRE(!InfRes.has_value());
    REQUIRE(InfRes.error().code == SYNOP_ERR_NON_FINITE);

    std::printf("[PASS] UE5 SynopUnrealTypes (FromTArrayViewFinite + CopyF32ToTArray + NaN/Inf guard)\n");
}

// ============================================================================
// Test 2: SynopUnrealSpatial — LH Z-Up cm <-> OpenCV RH Y-Down m + LIVE 3DGS render
// ============================================================================
void TestUnrealSpatialAnd3dgs()
{
    namespace ue = synop::unreal;
    namespace d3 = synop::three_d;

    // 2a. Position conversion exact round-trip (UE cm -> OpenCV m -> UE cm)
    // UE: X=Forward(250cm), Y=Right(-125cm), Z=Up(400cm)
    // OpenCV: X_cv = Y_ue/100 = -1.25m, Y_cv = -Z_ue/100 = -4.0m, Z_cv = X_ue/100 = 2.5m
    const FVector UePos(250.0, -125.0, 400.0);
    const std::array<float, 3> CvPos = ue::UePositionCmToOpenCvMeters(UePos);
    REQUIRE_NEAR(CvPos[0], -1.25f, 1e-5);
    REQUIRE_NEAR(CvPos[1], -4.00f, 1e-5);
    REQUIRE_NEAR(CvPos[2],  2.50f, 1e-5);

    const FVector UeBack = ue::OpenCvMetersToUePositionCm(CvPos);
    REQUIRE_NEAR(UeBack.X, UePos.X, 1e-3);
    REQUIRE_NEAR(UeBack.Y, UePos.Y, 1e-3);
    REQUIRE_NEAR(UeBack.Z, UePos.Z, 1e-3);

    // 2b. Pose7 similarity transform verification:
    // Case 1: Identity
    const std::array<float, 7> PoseId = ue::UeTransformToOpenCvPose7(UePos, FQuat(0.0, 0.0, 0.0, 1.0));
    REQUIRE_NEAR(PoseId[0], -1.25f, 1e-5);
    REQUIRE_NEAR(PoseId[1], -4.00f, 1e-5);
    REQUIRE_NEAR(PoseId[2],  2.50f, 1e-5);
    REQUIRE_NEAR(PoseId[3],  1.00f, 1e-5);
    REQUIRE_NEAR(PoseId[4],  0.00f, 1e-5);
    REQUIRE_NEAR(PoseId[5],  0.00f, 1e-5);
    REQUIRE_NEAR(PoseId[6],  0.00f, 1e-5);

    // Case 2: +90 deg yaw about +Z_ue maps Forward (+X_ue) -> Right (+Y_ue).
    // In OpenCV, Forward (+Z_cv) must map to Right (+X_cv), i.e., +90 deg about +Y_cv!
    const double HalfAngle90 = 0.25 * 3.14159265358979323846;
    const FQuat Yaw90Ue(0.0, 0.0, std::sin(HalfAngle90), std::cos(HalfAngle90));
    const std::array<float, 7> PoseYaw = ue::UeTransformToOpenCvPose7(FVector(0.0, 0.0, 0.0), Yaw90Ue);
    const std::array<float, 4> QYawCv = {PoseYaw[3], PoseYaw[4], PoseYaw[5], PoseYaw[6]};
    const std::array<double, 3> ForwardRot = RotateByQuatWxyz(QYawCv, {0.0, 0.0, 1.0});
    REQUIRE_NEAR(ForwardRot[0], 1.0, 1e-5);
    REQUIRE_NEAR(ForwardRot[1], 0.0, 1e-5);
    REQUIRE_NEAR(ForwardRot[2], 0.0, 1e-5);

    // Case 3: Arbitrary 3D rotation invariance: R_cv * (P * v_ue) == P * (R_ue * v_ue)
    const double AxisNorm = std::sqrt(1.0 + 4.0 + 9.0);
    const double HalfTheta = 0.65;
    const double SinH = std::sin(HalfTheta);
    const FQuat ArbitraryUe(
        (1.0 / AxisNorm) * SinH,
        (-2.0 / AxisNorm) * SinH,
        (3.0 / AxisNorm) * SinH,
        std::cos(HalfTheta)
    );
    const std::array<float, 7> PoseArb = ue::UeTransformToOpenCvPose7(UePos, ArbitraryUe);
    const std::array<float, 4> QArbCv = {PoseArb[3], PoseArb[4], PoseArb[5], PoseArb[6]};
    const double QNorm = std::sqrt(
        static_cast<double>(QArbCv[0]) * QArbCv[0] +
        static_cast<double>(QArbCv[1]) * QArbCv[1] +
        static_cast<double>(QArbCv[2]) * QArbCv[2] +
        static_cast<double>(QArbCv[3]) * QArbCv[3]
    );
    REQUIRE_NEAR(QNorm, 1.0, 1e-5);

    const std::array<double, 3> TestVecUe = {0.7, -1.3, 2.1};
    const std::array<float, 4> QUeWxyz = {
        static_cast<float>(ArbitraryUe.W),
        static_cast<float>(ArbitraryUe.X),
        static_cast<float>(ArbitraryUe.Y),
        static_cast<float>(ArbitraryUe.Z),
    };
    const std::array<double, 3> RotUe = RotateByQuatWxyz(QUeWxyz, TestVecUe);
    // P * (R_ue * v_ue)
    const std::array<double, 3> ExpectedCv = {RotUe[1], -RotUe[2], RotUe[0]};
    // R_cv * (P * v_ue)
    const std::array<double, 3> TestVecCv = {TestVecUe[1], -TestVecUe[2], TestVecUe[0]};
    const std::array<double, 3> ActualCv = RotateByQuatWxyz(QArbCv, TestVecCv);
    REQUIRE_NEAR(ActualCv[0], ExpectedCv[0], 1e-4);
    REQUIRE_NEAR(ActualCv[1], ExpectedCv[1], 1e-4);
    REQUIRE_NEAR(ActualCv[2], ExpectedCv[2], 1e-4);

    // 2c. Camera intrinsics validation + LIVE GaussianSplat3dScene render
    auto BadFov = ue::UeCameraToIntrinsics(180.0f, 16u, 16u, 10.0f, 10000.0f);
    REQUIRE(!BadFov.has_value());
    auto BadClip = ue::UeCameraToIntrinsics(90.0f, 16u, 16u, 500.0f, 100.0f);
    REQUIRE(!BadClip.has_value());
    auto NanFov = ue::UeCameraToIntrinsics(std::numeric_limits<float>::quiet_NaN(), 16u, 16u, 10.0f, 1000.0f);
    REQUIRE(!NanFov.has_value() && NanFov.error().code == SYNOP_ERR_NON_FINITE);

    // 90 deg horizontal FOV at Width=16 -> fx = 16 / (2 * tan(45 deg)) = 8.0 px
    auto CamRes = ue::UeCameraToIntrinsics(90.0f, 16u, 12u, 10.0f, 10000.0f);
    REQUIRE(CamRes.has_value());
    REQUIRE(CamRes.value().width == 16u);
    REQUIRE(CamRes.value().height == 12u);
    REQUIRE_NEAR(CamRes.value().fx, 8.0f, 1e-4);
    REQUIRE_NEAR(CamRes.value().fy, 8.0f, 1e-4);
    REQUIRE_NEAR(CamRes.value().cx, 8.0f, 1e-4);
    REQUIRE_NEAR(CamRes.value().cy, 6.0f, 1e-4);

    auto SceneRes = d3::GaussianSplat3dScene::create(16u, 42u);
    REQUIRE(SceneRes.has_value());
    auto RenderRes = SceneRes.value().render_camera(CamRes.value(), {0.0f, 0.0f, 0.0f});
    REQUIRE(RenderRes.has_value());
    REQUIRE(RenderRes.value().image.numel().value() == 16u * 12u * 3u);
    REQUIRE(RenderRes.value().image.assert_finite().has_value());

    TArray<float> RenderedPixels;
    REQUIRE(ue::CopyF32ToTArray(RenderRes.value().image, RenderedPixels).has_value());
    REQUIRE(RenderedPixels.Num() == 16 * 12 * 3);

    std::printf("[PASS] UE5 SynopUnrealSpatial (LH Z-Up cm <-> OpenCV RH Y-Down m + live 3DGS render)\n");
}

// ============================================================================
// Test 3: SynopUnrealMedia — BGRA8 -> NCHW RGB + Interleaved PCM -> Mono + LIVE Log-Mel
// ============================================================================
void TestUnrealMediaAndAudio()
{
    namespace ue = synop::unreal;
    namespace aud = synop::audio;

    // 3a. PF_B8G8R8A8 FColor{B,G,R,A} -> NCHW [1, 3, H=2, W=2] RGB normalized planes
    TArray<FColor> Pixels(4);
    Pixels[0] = FColor(255,   0,   0, 255); // Red
    Pixels[1] = FColor(  0, 255,   0, 128); // Green
    Pixels[2] = FColor(  0,   0, 255,  64); // Blue
    Pixels[3] = FColor( 51, 102, 153, 255); // (0.2, 0.4, 0.6)

    // Verify FColor struct actually has B first in memory (PF_B8G8R8A8)
    const uint8_t* RawBytes = reinterpret_cast<const uint8_t*>(&Pixels[0]);
    REQUIRE(RawBytes[0] == 0 && RawBytes[1] == 0 && RawBytes[2] == 255 && RawBytes[3] == 255);

    auto ImgRes = ue::Bgra8PixelsToNchwF32(TArrayView<const FColor>(Pixels), 2u, 2u);
    REQUIRE(ImgRes.has_value());
    auto ShapeRes = ImgRes.value().as_tensor().shape();
    REQUIRE(ShapeRes.has_value() && ShapeRes.value().size() == 4u);
    REQUIRE(ShapeRes.value()[0] == 1 && ShapeRes.value()[1] == 3 &&
            ShapeRes.value()[2] == 2 && ShapeRes.value()[3] == 2);

    TArray<float> NchwOut;
    REQUIRE(ue::CopyF32ToTArray(ImgRes.value(), NchwOut).has_value());
    REQUIRE(NchwOut.Num() == 12);
    // R plane [0..3]
    REQUIRE_NEAR(NchwOut[0], 1.0f, 1e-5);
    REQUIRE_NEAR(NchwOut[1], 0.0f, 1e-5);
    REQUIRE_NEAR(NchwOut[2], 0.0f, 1e-5);
    REQUIRE_NEAR(NchwOut[3], 51.0f / 255.0f, 1e-5);
    // G plane [4..7]
    REQUIRE_NEAR(NchwOut[4], 0.0f, 1e-5);
    REQUIRE_NEAR(NchwOut[5], 1.0f, 1e-5);
    REQUIRE_NEAR(NchwOut[6], 0.0f, 1e-5);
    REQUIRE_NEAR(NchwOut[7], 102.0f / 255.0f, 1e-5);
    // B plane [8..11]
    REQUIRE_NEAR(NchwOut[8], 0.0f, 1e-5);
    REQUIRE_NEAR(NchwOut[9], 0.0f, 1e-5);
    REQUIRE_NEAR(NchwOut[10], 1.0f, 1e-5);
    REQUIRE_NEAR(NchwOut[11], 153.0f / 255.0f, 1e-5);

    // Undersized pixel buffer rejection
    auto TooSmall = ue::Bgra8PixelsToNchwF32(TArrayView<const FColor>(Pixels), 4u, 4u);
    REQUIRE(!TooSmall.has_value());

    // 3b. Interleaved stereo PCM -> Mono finite tensor + NaN rejection + LIVE log-mel spectrogram
    const int32_t NumFrames = 1600; // 0.1s at 16 kHz
    TArray<float> StereoPcm(NumFrames * 2);
    for (int32_t f = 0; f < NumFrames; ++f)
    {
        const float Tone = std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(f) / 16000.0f);
        StereoPcm[f * 2 + 0] = Tone + 0.25f;
        StereoPcm[f * 2 + 1] = Tone - 0.25f;
    }

    auto MonoRes = ue::InterleavedPcmToMonoTensorF32(TArrayView<const float>(StereoPcm), 2u);
    REQUIRE(MonoRes.has_value());
    REQUIRE(MonoRes.value().as_tensor().numel().value() == static_cast<size_t>(NumFrames));

    TArray<float> MonoSamples;
    REQUIRE(ue::CopyF32ToTArray(MonoRes.value(), MonoSamples).has_value());
    REQUIRE(MonoSamples.Num() == NumFrames);
    for (int32_t f = 0; f < 16; ++f)
    {
        const float Expected = std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(f) / 16000.0f);
        REQUIRE_NEAR(MonoSamples[f], Expected, 1e-5);
    }

    // Feed downmixed mono PCM directly into LIVE Rust `synop::audio::log_mel_spectrogram`
    auto MelRes = aud::log_mel_spectrogram(
        std::span<const float>(MonoSamples.GetData(), static_cast<size_t>(MonoSamples.Num())),
        16000.0,
        256u,
        128u,
        32u,
        1e-10f
    );
    REQUIRE(MelRes.has_value());
    REQUIRE(MelRes.value().numel().value() > 0u);
    REQUIRE(MelRes.value().assert_finite().has_value());

    // Reject NaN in stereo PCM
    StereoPcm[17] = std::numeric_limits<float>::quiet_NaN();
    auto BadPcm = ue::InterleavedPcmToMonoTensorF32(TArrayView<const float>(StereoPcm), 2u);
    REQUIRE(!BadPcm.has_value());
    REQUIRE(BadPcm.error().code == SYNOP_ERR_NON_FINITE);

    // Reject misaligned channel count
    const float Misaligned[3] = {0.1f, 0.2f, 0.3f};
    auto BadAlign = ue::InterleavedPcmToMonoTensorF32(TArrayView<const float>(Misaligned, 3), 2u);
    REQUIRE(!BadAlign.has_value());
    REQUIRE(BadAlign.error().code == SYNOP_ERR_INVALID_ARG);

    std::printf("[PASS] UE5 SynopUnrealMedia (BGRA8->NCHW RGB + Stereo PCM->Mono + live Log-Mel)\n");
}

// ============================================================================
// Test 4: SynopVecEnvComponent — FSynopVecEnvBridge + LIVE SyncVecEnv + LIVE EnvPpoTrainer
// ============================================================================
class FCartSimHandler final : public synop::unreal::ISynopVecEnvHandler
{
public:
    size_t ResetCalls{0u};
    size_t StepCalls{0u};

    synop::Expected<void> OnResetEnv(
        size_t EnvIndex,
        std::optional<uint64_t> Seed,
        std::span<float> OutObs
    ) noexcept override
    {
        ++ResetCalls;
        const float Base = 0.1f * static_cast<float>(EnvIndex + 1u) +
                           (Seed.has_value() ? static_cast<float>(Seed.value() % 7u) * 0.01f : 0.0f);
        for (size_t i = 0; i < OutObs.size(); ++i)
        {
            OutObs[i] = Base + 0.25f * static_cast<float>(i);
        }
        return {};
    }

    synop::Expected<synop::rl::EnvStepOutput> OnStepEnv(
        size_t EnvIndex,
        std::span<const float> Action,
        std::span<float> OutObs
    ) noexcept override
    {
        ++StepCalls;
        float ActionSum = 0.0f;
        for (float A : Action)
        {
            ActionSum += A;
        }
        for (size_t i = 0; i < OutObs.size(); ++i)
        {
            OutObs[i] = 0.5f * ActionSum + 0.1f * static_cast<float>(EnvIndex + i);
        }
        const float Reward = 1.0f - 0.1f * std::fabs(ActionSum);
        return synop::rl::EnvStepOutput{Reward, false, false};
    }
};

void TestUnrealVecEnvAndPpoTrainer()
{
    namespace ue = synop::unreal;
    namespace rl = synop::rl;

    FCartSimHandler Handler;
    {
        ue::FSynopVecEnvBridge Bridge;
        REQUIRE(!Bridge.IsInitialized());

        // Initialize LIVE Rust SyncVecEnv (2 envs, obs_dim=4, action_dim=2)
        auto InitRes = Bridge.Initialize(2u, 4u, 2u, &Handler);
        REQUIRE(InitRes.has_value());
        REQUIRE(Bridge.IsInitialized());
        REQUIRE(Bridge.NumEnvs() == 2u && Bridge.ObsDim() == 4u && Bridge.ActionDim() == 2u);

        // Test move stability (handler pointer remains valid after move!)
        ue::FSynopVecEnvBridge MovedBridge = std::move(Bridge);
        REQUIRE(!Bridge.IsInitialized());
        REQUIRE(MovedBridge.IsInitialized());

        // ResetAll directly into UE5 TArray<float>
        TArray<float> InitialObs;
        REQUIRE(MovedBridge.ResetAllToTArray(InitialObs, 42u).has_value());
        REQUIRE(InitialObs.Num() == 8);
        REQUIRE(Handler.ResetCalls == 2u);

        // StepAll from UE5 TArrayView<const float>
        const float ActionsRaw[4] = {0.25f, -0.10f, -0.50f, 0.75f};
        const TArray<float> ActionsArr(ActionsRaw, 4);
        auto StepRes = MovedBridge.StepAll(TArrayView<const float>(ActionsArr));
        REQUIRE(StepRes.has_value());
        REQUIRE(StepRes.value().obs_flat.size() == 8u);
        REQUIRE(StepRes.value().steps.size() == 2u);
        REQUIRE(Handler.StepCalls == 2u);
        REQUIRE_NEAR(StepRes.value().steps[0].reward, 1.0f - 0.1f * std::fabs(0.15f), 1e-5);
        REQUIRE_NEAR(StepRes.value().steps[1].reward, 1.0f - 0.1f * std::fabs(0.25f), 1e-5);

        // Deterministic Shutdown() + post-shutdown guard
        MovedBridge.Shutdown();
        REQUIRE(!MovedBridge.IsInitialized());
        auto AfterShutdown = MovedBridge.ResetAll();
        REQUIRE(!AfterShutdown.has_value());
    }

    // Drive LIVE Rust `synop::rl::EnvPpoTrainer` using the SAME UE5 `ISynopVecEnvHandler`
    auto PpoCfg = rl::default_env_ppo_config();
    PpoCfg.num_envs = 2u;
    PpoCfg.obs_dim = 4u;
    PpoCfg.action_dim = 2u;
    PpoCfg.rollout_steps = 4u;
    PpoCfg.ppo_epochs = 2u;

    uint64_t WeightGen = 0u;
    const size_t ResetsBeforePpo = Handler.ResetCalls;
    const size_t StepsBeforePpo = Handler.StepCalls;

    auto TrainerRes = rl::EnvPpoTrainer::create(
        PpoCfg,
        [](std::span<const float>, std::span<float> OutAct) noexcept -> synop::Expected<rl::ControlActResult> {
            for (float& A : OutAct)
            {
                A = 0.15f;
            }
            return rl::ControlActResult{-0.5f, 0.4f};
        },
        [](std::span<const float>) noexcept -> synop::Expected<float> {
            return 0.4f;
        },
        [](std::span<const float>, std::span<const float>) noexcept -> synop::Expected<rl::ControlEvalResult> {
            return rl::ControlEvalResult{-0.45f, 0.5f, 0.2f};
        },
        [&WeightGen](const rl::ControlUpdateInput&) noexcept -> synop::Expected<rl::ApplyStepResult> {
            ++WeightGen;
            return rl::ApplyStepResult{0.25, WeightGen};
        },
        [&Handler](size_t EnvIdx, std::optional<uint64_t> Seed, std::span<float> OutObs) noexcept -> synop::Expected<void> {
            return Handler.OnResetEnv(EnvIdx, Seed, OutObs);
        },
        [&Handler](size_t EnvIdx, std::span<const float> Act, std::span<float> OutObs) noexcept -> synop::Expected<rl::EnvStepOutput> {
            return Handler.OnStepEnv(EnvIdx, Act, OutObs);
        }
    );
    REQUIRE(TrainerRes.has_value() && TrainerRes.value().valid());

    auto StepSummary = TrainerRes.value().step();
    REQUIRE(StepSummary.has_value());
    REQUIRE(StepSummary.value().step == 1u);
    REQUIRE(std::isfinite(StepSummary.value().loss));
    REQUIRE(StepSummary.value().weight_generation >= 1u);
    REQUIRE(Handler.ResetCalls > ResetsBeforePpo);
    REQUIRE(Handler.StepCalls >= StepsBeforePpo + 8u);

    // Deterministic RAII teardown
    TrainerRes.value().reset();
    REQUIRE(!TrainerRes.value().valid());

    std::printf("[PASS] UE5 SynopVecEnvComponent (FSynopVecEnvBridge + live SyncVecEnv + live EnvPpoTrainer)\n");
}

} // namespace

int main()
{
    // Confirm the toxic macros remain active in caller scope
    check(TRUE == 1);
    verify(FALSE == 0);
    REQUIRE(ensure(min(2, 5) == 2 && max(2, 5) == 5));
    REQUIRE(PI > 3.14f);

    TestUnrealTypes();
    TestUnrealSpatialAnd3dgs();
    TestUnrealMediaAndAudio();
    TestUnrealVecEnvAndPpoTrainer();

    std::printf("[PASS] ALL UE5 native C++20 adapter tests passed under macro-polluted -fno-exceptions -fno-rtti!\n");
    return 0;
}
