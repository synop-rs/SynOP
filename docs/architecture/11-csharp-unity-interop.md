# 11. C# (.NET Standard 2.1 / .NET 8+) & Unity Interop Architecture

이 문서는 SynOP의 **Pure C99 ABI (`crates/synop-ffi` / `libsynop_ffi`, 1,680개 C99 심볼 · 17개 크레이트 100.0% `pub use` 패리티)** 위에 **C#(.NET) 및 Unity Engine(2022.3 LTS / Unity 6)** 을 1급 호스트 언어로 올리기 위한 아키텍처 설계 기준이다.

---

## 1. 핵심 설계 원칙 (Unity-First Constraints)

Unity 환경은 일반 .NET 서버 앱과 달리 **4가지 엄격한 제약**을 갖는다. SynOP C# 바인딩은 초기 설계부터 이를 1급 제약으로 고정한다.

1. **`.NET Standard 2.1` 코어 호환성 (Unity Mono & IL2CPP 공통 기반)**
   - 코어 어셈블리 `SynOP` (`csharp/src/SynOP/SynOP.csproj`)은 `<TargetFrameworks>netstandard2.1;net8.0</TargetFrameworks>`로 멀티 타기팅한다.
   - 공용 소스는 **C# 9.0 / `netstandard2.1` 문법**을 유지하여 Unity 2022.3 LTS(Mono / IL2CPP)와 Unity 6(6000.x)에서 소스/DLL 그대로 동작한다.
   - `net8.0` 타깃에서는 `#if NET7_0_OR_GREATER` 분기로 `[LibraryImport]` 소스 제너레이터·`[UnmanagedCallersOnly]` 경량 호출을 선택 활성화하고, `netstandard2.1`에서는 표준 `[DllImport]`로 동일 ABI에 연결한다.
2. **동적(`cdylib`) + 정적(`staticlib`) 이중 링크 지원**
   - `crates/synop-ffi`는 이미 `crate-type = ["cdylib", "staticlib", "rlib"]`로 빌드된다.
   - 데스크톱/서버/Android (`Windows x64`, `Linux x64/arm64`, `macOS arm64/x64`, `Android arm64`): `DllImport("synop_ffi")` → `Plugins/<Platform>/`의 `synop_ffi.dll` / `libsynop_ffi.so` / `libsynop_ffi.dylib`.
   - Unity **iOS / tvOS / visionOS / WebGL**: IL2CPP AOT 정적 링크 필수 → `#if (UNITY_IOS || UNITY_TVOS || UNITY_VISIONOS || UNITY_WEBGL) && !UNITY_EDITOR` 분기에서 `const string NativeLib = "__Internal";`로 `libsynop_ffi.a`와 직접 링크한다.
3. **IL2CPP AOT 안전 역방향 콜백 (Reverse P/Invoke)**
   - `synop-autograd`(JVP/L-BFGS/IFT/Neural ODE)와 `synop-framework::rl`(`CompositeReward`/`SyncVecEnv`/`GrpoTrainer`/`PpoTrainer`/`DpoTrainer`/`SftTrainer`/`OpdTrainer`/`RewardTrainer`)은 C99 함수 포인터 + `void* user_data` + `SynopRlDropFn`으로 설계되어 있다.
   - Unity IL2CPP AOT는 인스턴스 델리게이트나 클로저 캡처 람다를 네이티브 함수 포인터로 직접 마샬링할 수 없다.
   - 따라서 모든 C#→Rust 콜백은 **정적 트램펄린 메서드**(`[AOT.MonoPInvokeCallback(typeof(...))]` under `#if UNITY_5_3_OR_NEWER`, `[UnmanagedCallersOnly]` under `.NET 8+`)로 고정하고, 관리 객체/람다는 `GCHandle.Alloc(state)`로 생성한 `IntPtr userData`로 전달하며, `SynopRlDropFn` 정적 트램펄린이 `GCHandle.FromIntPtr(userData).Free()`를 호출해 누수 없이 해제한다.
4. **프레임 루프 Zero-GC Allocation (`Update` / `FixedUpdate` / 실시간 RL)**
   - 도메인 스칼라(`FiniteF32` 4B, `FiniteF64` 8B, `PositiveF32` 4B, `NonNegativeF32` 4B, `UnitIntervalF32` 4B, `LogProbF32` 4B, `DeviceAddr` 8B)는 모두 **`readonly struct`** 로 힙 할당 0B를 보장한다.
   - 텐서 입출력은 `ReadOnlySpan<float>` / `Span<float>` + `fixed` 포인터 핀닝으로 중간 `float[]` 복사를 제거한다.
   - 예외 오버헤드가 민감한 Unity 게임 루프·시뮬레이션 루프를 위해 C++20 `Expected<T>`에 대응하는 **무예외 `readonly struct SynopResult<T>`** 를 기본 반환형으로 제공하고, 에디터/스크립트 편의용 `.Unwrap()` (`SynopException`)을 선택 제공한다.

---

## 2. 디렉터리 및 패키지 구조

```text
SynOP/
├── crates/synop-ffi/                  # 기존 1,680 심볼 Pure C99 ABI (cdylib + staticlib, 재사용 100%)
├── generated/csharp/
│   └── SynopOpSchema.g.cs             # synop-xtask 5번째 언어 SSOT 코드젠 (63 Core Ops + ABI 상수)
├── csharp/
│   ├── SynOP.sln
│   ├── src/
│   │   ├── SynOP/                     # Core managed library (netstandard2.1;net8.0)
│   │   │   ├── Native/                # NativeMethods.{Core,Foundation,Hal,Compute,Dist,Graph,Tensor,Io,Autograd,Nn,Vision,Audio,ThreeD,Inspect,Model,Serve,Framework,Rl}.cs
│   │   │   ├── Safety/                # SynopResult<T>, SynopError, FiniteF32/F64, PositiveF32, DeviceAddr, TypedTensor<TState>
│   │   │   ├── Core/                  # Tensor (SafeHandle / IDisposable), NativeHandle base
│   │   │   ├── Compute/               # Compute ops, Generator, Fused optimizers, FlashAttn
│   │   │   ├── Autograd/              # Tape, 12 Optimizers, DualTensor/JVP/HVP (AOT static callbacks)
│   │   │   ├── Nn/                    # Linear, RmsNorm, LlamaForCausalLM, MoE, Diffusion, SNN, GNN
│   │   │   ├── Domains/               # Vision, Audio, ThreeD (3DGS/NeRF/PointNet++), Inspect
│   │   │   ├── ModelServe/            # Model (31 families, Tokenizers), Serve (PagedKV, Scheduler, ServingEngine)
│   │   │   └── FrameworkRl/           # TrainConfig, CallbackChain, Universal RL + IL2CPP-safe Trainer/SyncVecEnv bridges
│   │   └── SynOP.Unity/               # Unity-specific adapter source (compiled under UNITY_5_3_OR_NEWER)
│   │       ├── NativeArrayInterop.cs  # Unity.Collections.NativeArray<T> zero-copy Tensor bridge
│   │       ├── MediaInterop.cs        # Texture2D / RenderTexture <-> NCHW Tensor, AudioClip <-> PCM Tensor
│   │       ├── SpatialInterop.cs      # Vector3 / Quaternion / Matrix4x4 <-> 3DGS CameraIntrinsics & VLA ActionHead
│   │       └── SynopVecEnvBehaviour.cs# Unity FixedUpdate multi-agent SyncVecEnv / GRPO / PPO / SAC bridge
│   └── tests/
│       └── SynOP.Tests/               # xUnit / dotnet test (Stage 0-4, POD size asserts, live FFI + RL callbacks)
└── unity/
    └── Packages/
        └── com.synop.runtime/         # Unity Package Manager (UPM) 배포 루트
            ├── package.json
            ├── Runtime/
            │   ├── SynOP.Runtime.asmdef   (allowUnsafeCode: true)
            │   └── SynOP.Unity.asmdef     (references SynOP.Runtime + Unity.Collections)
            └── Plugins/
                ├── x86_64/            # synop_ffi.dll, libsynop_ffi.so
                ├── macOS/             # libsynop_ffi.dylib (universal arm64+x64)
                ├── Android/arm64-v8a/ # libsynop_ffi.so
                └── iOS/               # libsynop_ffi.a (__Internal staticlib)
```

---

## 3. Rust 안전 불변식의 C# / Unity 1:1 투영

| Rust (`synop-*`) | C++20 (`synop.hpp`) | C# / Unity (`SynOP`) | 크기 / 힙 할당 |
| :--- | :--- | :--- | :--- |
| `FiniteF32` / `PositiveF32` / `UnitIntervalF32` / `LogProbF32` | `class PositiveF32` (4B) | `readonly struct PositiveF32` | 4B / 0B GC |
| `DeviceAddr(NonZeroU64)` | `class DeviceAddr` (8B) | `readonly struct DeviceAddr` | 8B / 0B GC |
| `TypedTensor<Finite / MaskSafe / Unverified>` | `TypedTensor<FiniteState>` (8B) | `struct TypedTensor<TState> : IDisposable` (`IFiniteState` / `IMaskSafeState`) | 8B handle / 0B phantom |
| `Result<T, E>` | `Expected<T>` (`-fno-exceptions`) | `readonly struct SynopResult<T>` (+ `.Unwrap()`) | 스택 반환 / 무예외 |
| `Box<Synop*Handle>` | 8B Move-Only RAII | `sealed class` (`SafeHandleZeroOrMinusOneIsInvalid` 또는 `IDisposable` `IntPtr` + `GC.SuppressFinalize`) | 결정적 `using` 해제 |
| `DeviceNumericStatus` (4B AtomicU32) | `numeric_status_snapshot()` | `SynopSafety.GetNumericStatusSnapshot()` | 12B blittable struct |
| `#[repr(C)]` POD (`SYNOP_STATIC_ASSERT`) | `static_assert(sizeof == N)` | `[StructLayout(LayoutKind.Sequential)]` + `Unsafe.SizeOf<T>() == N` 단위 테스트 | 100% Blittable |

---

## 4. 단계별 구현 로드맵 (Stage 0 ~ Stage 4)

모든 단계는 추가 Rust 크레이트 없이 기존 **`libsynop_ffi` (1,680개 C99 심볼)** 를 그대로 바인딩하며, 로컬 `.NET 8 SDK` (`~/.dotnet`) 환경에서 `dotnet build` + `dotnet test` (실제 `libsynop_ffi.so` 로드)로 끝까지 검증한다.

- **Stage 0 — 스캐폴드 + SSOT C# 코드젠 + 코어 안전성·스모크**:
  - `crates/synop-xtask`에 `generated/csharp/SynopOpSchema.g.cs` 코드젠 추가 (`codegen --check` 통합)
  - `csharp/SynOP.sln`, `SynOP.csproj` (`netstandard2.1;net8.0`), `NativeLibrary` 로더 (`__Internal` iOS/WebGL 분기 포함), `SynopResult<T>`, 6종 도메인 스칼라, `Tensor`, `TypedTensor<TState>`, `PanicFirewall` TLS 에러 연동, xUnit 스모크 테스트 + `unity/Packages/com.synop.runtime/` UPM 매니페스트 스캐폴드
- **Stage 1 — Foundation & Layer 0 (`dtype`, `opschema`, `hal`)**:
  - `SynopDType`, `SynopOpSchema`, `SynopHal` (`GpuArchProfile`, `PhiloxRng`, `WorkStealingDeque`, `NumaSlabAllocator`) — 308/308 패리티
- **Stage 2 — Layer 1 & Layer 2 (`compute`, `dist`, `graph`, `tensor`, `io`)**:
  - `Compute` 125개 실호출 커널, `Dist`, `Graph`/`TieredJitEngine`, `Linalg`/`Sparse`, `Safetensors`/`GGUF` — 517/517 패리티
- **Stage 3 — Layer 3 (`autograd`, `nn`, `vision`, `audio`, `three_d`, `inspect`)**:
  - `Tape`, 12 옵티마이저, IL2CPP AOT 정적 트램펄린 기반 `JVP`/`L-BFGS`/`ODE`, `NN`, `Vision`, `Audio`, `ThreeD`(3DGS/NeRF/PointNet++), `Inspect` — 394/394 패리티
- **Stage 4 — Layer 4–6 (`model`, `serve`, `framework`, `rl`) + Unity 어댑터 (`SynOP.Unity`)**:
  - `Model`(31패밀리 + 토크나이저), `Serve`(PagedKV/Scheduler/ServingEngine), `Framework`, `RL`(전 손실·리플레이 버퍼 + IL2CPP AOT 콜백 기반 6종 트레이너 & `SyncVecEnv`) — 17/17 크레이트 1,496/1,496 + 141 RL = **100.0% 패리티**
  - Unity 전용 어댑터(`NativeArray<T>`, `Texture2D`, `AudioClip`, `Vector3`/`Quaternion`, `SynopVecEnvBehaviour`) 완성 및 전 언어 통합 회귀 검증

---

## 5. Unity 실기 검증 범위 및 제약 고지

- 리눅스 워크스테이션에서는 `.NET 8 SDK` (`dotnet test` — `netstandard2.1` 컴파일 + `net8.0` 런타임 실행)로 **1,680개 C99 P/Invoke 호출, `Unsafe.SizeOf` Blittable 레이아웃, GCHandle 정적 트램펄린 콜백, 0-GC Span 경로**를 실제 `libsynop_ffi.so`에 링크해 종단간 검증한다.
- 실제 Unity Editor(2022.3 LTS / Unity 6) Import 및 iOS/Android/WebGL IL2CPP AOT 실기 빌드는 Unity 설치 환경에서 별도 확인이 필요하다.
