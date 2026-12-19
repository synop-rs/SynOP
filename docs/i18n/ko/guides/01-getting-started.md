# 01 — 시작하기 및 다중 언어 빌드 매트릭스

순수 Rust 네이티브 기반의 다중 하드웨어(CPU, CUDA, ROCm, Metal, Vulkan, TPU/PJRT 및 커스텀 OOT/NPU) 딥러닝·추론 서빙·범용 강화학습 프레임워크 **SynOP**에 오신 것을 환영합니다.

이 매뉴얼은 워크스페이스 구성 방식부터 지원하는 모든 언어와 게임 엔진에서의 설치·빌드 방법, 6개 언어로 작성하는 첫 엔드투엔드 프로그램 실행, 그리고 자주 발생하는 환경 문제 해결까지 단계별로 안내합니다.

> **GPU 격리 규약**: 이 가이드에 나오는 모든 CPU 단위 테스트, 통합 테스트, 코드 생성 검증은 명령 앞에 `CUDA_VISIBLE_DEVICES=`를 붙여 활성 GPU 워크로드가 실행 중인 워크스테이션에서도 안전하게 수행할 수 있습니다.

---

## 1. 이 가이드의 대상과 SynOP의 구조

무할당 Rust 또는 C++20 커널을 작성하는 **시스템 엔지니어**, Python에서 PyTorch/HuggingFace 상호운용성으로 실험을 반복하는 **ML 연구자**, Node.js에서 진단을 실행하는 **풀스택 TypeScript 엔지니어**, 혹은 Unreal Engine 5, Unity, Android, iOS 내부에 추론을 탑재하는 **게임·모바일 개발자** 모두 정확히 동일한 Rust 실행 엔진과 상호작용합니다.

SynOP은 저장소 전체에 걸쳐 세 가지 구조적 원칙을 강제합니다.
1. **코어 스택의 외부 런타임 의존성 제로**: FP8/GGUF 양자화와 BLIS GEMM부터 오토그래드, 신경망 레이어, 서빙, 진단, 크로스 프레임워크 트랜스파일러까지 모든 기능이 22개의 모듈형 워크스페이스 크레이트 안에 구현되어 있습니다.
2. **단일 진실 공급원(SSOT) ABI 코드 생성**: `synop-opschema`가 표준 63개 코어 연산자와 스키마 상수를 정의하며, `synop-xtask`가 **6개 언어**(`generated/{include,python,ts,csharp,java,kotlin}`)용으로 동기화된 헤더와 바인딩을 결정론적으로 생성합니다.
3. **컴파일 타임 안전성 최우선**: 수치 유한성, 물리적 NULL 배제, FFI 패닉 방화벽은 모든 언어 바인딩이 공유하는 불변식입니다([02 — 안전성 및 수치 무결성 아키텍처](02-safety-and-numeric-integrity.md) 참고).

### 한눈에 보는 22개 워크스페이스 크레이트

| 레이어 | 크레이트 | 주요 역할 | 주로 다루는 시점 |
| :--- | :--- | :--- | :--- |
| **루트 파사드** | `synop` (`.`) | 모든 레이어를 재수출하는 통합 Rust 파사드 및 선택적 PyO3 Python 확장(`src/python/`) | Rust 앱에서 SynOP을 임포트하거나 `maturin`으로 Python 휠을 빌드할 때 |
| **기반(Foundation)** | `synop-dtype` | `#![no_std]` 포맷, SoftFloat, FP8(9종), BitPacked1, 17가지 양자화 방식, 도메인 스칼라(`FiniteF32`..`LogProbF32`), `PhiloxRng` | 양자화 코덱, dtype, 도메인 스칼라, 결정론적 RNG 로직을 추가할 때 |
| **기반(Foundation)** | `synop-opschema` | `#![no_std]` 64B `OpDescriptor`, 63개 코어 연산자 스키마, 심볼릭 형상 추론, 14개 도메인 연산자 명세 | `synop-xtask` 실행 전에 표준 연산자 시그니처를 추가·수정할 때 |
| **레이어 0 (HAL)** | `synop-hal` | OS PAL 동적 드라이버 로더(`dlopen`), `DeviceAddr`/`DeviceBacking`, AVX2+FMA CPU BLIS GEMM, 런타임 로드 CUDA/ROCm/Metal/Vulkan/TPU-PJRT 백엔드 | 새 하드웨어 포팅, SIMD/GPU 드라이버 튜닝, 디바이스 탐지 디버깅 시 |
| **레이어 1** | `synop-compute` | 캐싱 블록 할당기, `DenseTensor`, 0바이트 `TypedTensor<S>`, `DeviceNumericStatus` 래치, 융합 CPU/GPU 연산 커널 | 텐서 커널, FlashAttention, 타입스테이트 전이를 구현·최적화할 때 |
| **레이어 1.5** | `synop-dist` | 런타임 `libnccl.so.2` 로더, 교체 가능한 `CollectiveBackend` SPI, DDP, FSDP ZeRO-3 | 다중 GPU 콜렉티브 통신이나 샤딩 분산 학습을 구성할 때 |
| **레이어 2** | `synop-tensor` | 독립 행렬 수학, einsum, 스케일/그룹 BLAS, 정확·반복·무작위 선형대수(cuSOLVER + CPU), 희소 CSR/COO, 공간 kNN | 신경망 의존성 없이 수치 선형대수나 희소·공간 연산을 실행할 때 |
| **레이어 2** | `synop-graph` | 정적 SSA Graph IR, 컴파일러 패스(DCE/CSE/융합), 정적 메모리 플래너, CUDA Graph 캡처·리플레이 | 정적 실행 그래프를 컴파일하거나 커널 런치 오버헤드를 줄일 때 |
| **레이어 2** | `synop-io` | 무의존성 Safetensors v1 및 GGUF v3 체크포인트 리더·라이터 | HuggingFace `.safetensors` 또는 양자화 `.gguf` 가중치를 로드할 때 |
| **레이어 3a** | `synop-autograd` | 역방향 모드 Tape/VJP 엔진, 10개 융합 옵티마이저(`AdamW`, `Lion`, `Adafactor` 등), `VerifiedGrads<'a>`, `GradScaler` | 커스텀 역전파, 옵티마이저, 혼합 정밀도 학습 루프를 작성할 때 |
| **레이어 3a** | `synop-nn` | 코어 레이어(`Linear`, `RmsNorm`, `Embedding`, `Conv`), KV 캐시, `LlamaForCausalLM`, MoE, SSM, DiT, DLM, 투기적 드래프터 | 모델 아키텍처를 구성하거나 신경망 모듈을 학습할 때 |
| **레이어 3a** | `synop-vision` | `RoIAlign`, `GridSample`, NMS, GIoU, Swin 윈도우, Mixup/CutMix, ConvNeXt/Swin/ViT/MBConv/FPN 백본 | 컴퓨터 비전 전처리, 객체 탐지, 백본 모델을 다룰 때 |
| **레이어 3a** | `synop-audio` | STFT, Mel, MFCC, Griffin-Lim, SincResample, SpecAugment, Conformer/RNN-T/RVQ/FSQ 음성 모듈 | 오디오 DSP 프론트엔드나 음성·음향 모델링을 구현할 때 |
| **레이어 3a** | `synop-3d` | 3D Gaussian Splatting(EWA 투영 + 타일 래스터라이저), Instant-NGP HashGrid NeRF, PointNet++ 레이어 | 뉴럴 렌더링, 포인트 클라우드, 3D 공간 게임 엔진 통합 시 |
| **레이어 3b** | `synop-inspect` | 제로 오버헤드 `ActiveSessionRegistry`, `JacobianLens`, `GradientChecker`, `NormChecker`, `DiagnosticsSuite`, CKA, 양자화 SQNR 포렌식 | NaN/폭주 그래디언트 디버깅, VJP/JVP 수반 검증, 레이어 건전성 프로파일링 시 |
| **레이어 4** | `synop-model` | 동결 다중 네트워크 토폴로지, 제로 카피 `WeightBank`, CoW `StateBank`, 4도메인 `PrecisionMap`, `AdapterBank`, `ModalityRouter` | 다중 어댑터 모델, LoRA 뱅크, 혼합 정밀도 계획을 관리할 때 |
| **레이어 5** | `synop-serve` | 순수 추론 엔진: 연속 배칭, 페이징 KV 풀, 프리픽스 라딕스 캐시, 무상태 Philox 디코딩, 투기적 + 다중 LoRA SGMV | 학습 오버헤드 없이 저지연 LLM·멀티모달 서빙을 배포할 때 |
| **레이어 6** | `synop-framework` | 얇고 조합 가능한 학습·범용 RL 프레임워크(`GRPO`, `Dr.GRPO`, `RLOO`, `PPO`, `DPO`, `SimPO`, `OPD`, 디퓨전/플로우 RL, 제어 RL) | 사후 학습 RLVR, 증류, 제어 RL 루프를 실행할 때 |
| **상호운용 축** | `synop-translate` | Central Hub Canonical IR, `DialectVerifier`, `SourceRewriter`, 가중치·레이아웃 변환기, 다중 타깃 이미터(PyTorch/HF/JAX/SynOP), 동치성 오라클 | PyTorch/HuggingFace/JAX 모델을 SynOP으로 가져오거나 프레임워크 간 내보낼 때 |
| **FFI 브리지** | `synop-ffi` | 순수 C99 ABI(`libsynop_ffi`), 1032B `dlclose` 안전 TLS `PanicFirewall`, C++20/C#/Java/UE5/Unity/모바일 네이티브 타깃 | 새 Rust API를 C99, C++20, C#, Java, Kotlin, Swift, UE5, Unity에 노출할 때 |
| **Node 브리지** | `synop-node` | `@synop-rs/synop`을 지원하는 순수 C Node-API v9(`napi-rs`) 네이티브 애드온(`synop_node.node`) | 새 Rust API를 TypeScript 및 Node.js에 노출할 때 |
| **코드 생성 도구** | `synop-xtask` | `generated/`에 ABI 헤더와 연산자 테이블을 생성하는 결정론적 SSOT 코드 생성기 | `synop-opschema` 수정 후 6개 언어 스키마 아티팩트를 재생성·검증(`--check`)할 때 |

---

## 2. 사전 요구 사항 매트릭스

| 타깃 | 최소 툴체인 | 빌드 / 테스트 명령 | 패키징 아티팩트 |
| :--- | :--- | :--- | :--- |
| **Rust 코어** | Rust 1.75+ (2021 edition) | `cargo test` | 워크스페이스 크레이트(`synop` + 21개 크레이트) |
| **Python** | Python 3.10+ (3.11 검증 완료) | `uv` + `maturin` + `pytest` | PyPI wheel (`synop`) |
| **TypeScript / JS** | Node.js 20.0+ (ESM + TC39 `using`) | `cargo` + `node ./scripts/stage-native.mjs` + `npm test` | `@synop-rs/synop` (`synop_node.node` + `dist/`) |
| **C99 & C++20** | GCC 11+ / Clang 14+ / MSVC 2022, CMake 3.20+ | `cargo` + `cmake` + `ctest` | `libsynop_ffi.{so,dylib,dll,a}` + `cpp/include/synop/` |
| **Unreal Engine 5** | UE 5.3+ (C++20) | `./scripts/pack_unreal_plugin.sh` | `unreal/Plugins/SynOP/` |
| **C# / .NET / Unity** | .NET 8 SDK (`netstandard2.1` + `net8.0`), Unity 2022.3+ | `dotnet test csharp/SynOP.sln` + `./scripts/pack_unity_upm.sh` | `SynOP.dll` 및 UPM `unity/Packages/com.synop.runtime/` |
| **Java / KMP / 모바일** | JDK 23 (Panama FFM), Gradle 8.12+, Android NDK / Xcode | `gradle -p jvm check` + `pack_android_aar.sh` / `pack_ios_xcframework.sh` | Maven JARs, Android `jniLibs` AAR, iOS `SynOPFFI.xcframework` |

---

## 3. 단계별 설치 및 환경 구성

먼저 저장소를 클론하고 워크스페이스 루트로 이동합니다.

```bash
git clone https://github.com/synop-rs/SynOP.git
cd SynOP
```

### 3.1 Rust 코어 (전체 22개 워크스페이스 크레이트)

`rustc --version`이 `1.75.0` 이상인지 확인합니다(`rustup update stable`). CPU 빌드에는 시스템 C 라이브러리가 전혀 필요하지 않습니다.

```bash
# Verify TypedTensor typestate safety, Deep Diagnostics Suite, Transpiler, and SSOT codegen
CUDA_VISIBLE_DEVICES= cargo test -p synop-compute --lib typed_tensor
CUDA_VISIBLE_DEVICES= cargo test -p synop-inspect
CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-translate
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

### 3.2 Python (`uv` + `maturin` + 선택적 PyTorch/HF 동치성 환경)

SynOP은 빠르고 재현 가능한 Python 환경을 위해 `uv`를 사용하며, PyO3 네이티브 모듈(`synop._core`) 컴파일에 `maturin`을 사용합니다.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python maturin pytest
CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv      # Editable PyO3 build into .venv
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/   # Full zero-dep Python suite
```

**선택 사항 — 실시간 PyTorch + HuggingFace 수치 동치성 테스트**: `.venv`를 무의존성으로 유지하기 위해 `torch`와 `transformers`는 별도 환경에 두고 다음 명령으로 실행합니다.

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=python /path/to/torch-env/bin/python -m pytest -v tests/python/test_translate.py
```

### 3.3 TypeScript / Node.js (`@synop-rs/synop`, Node-API v9)

`node --version`이 `>=20.0.0`인지 확인합니다(`ts/package.json`의 네이티브 ESM, `node:test`, TC39 `using` / `Symbol.dispose` 지원에 필요합니다).

```bash
(cd ts && npm install)
CUDA_VISIBLE_DEVICES= cargo build -p synop-node
# Stage target/debug/libsynop_node.{so,dylib,dll} -> ts/synop_node.node and sync _opschema_generated.ts
node ts/scripts/stage-native.mjs
# (Release: cargo build -p synop-node --release && SYNOP_PROFILE=release node ts/scripts/stage-native.mjs)
(cd ts && CUDA_VISIBLE_DEVICES= npm test)
```

또는 `(cd ts && CUDA_VISIBLE_DEVICES= npm run build && npm test)`로 한 번에 빌드와 테스트를 실행할 수 있습니다.

### 3.4 C99 & C++20 (`libsynop_ffi`, `-fno-exceptions -fno-rtti`)

`cpp/include/synop/`의 모든 C++20 헤더는 표준 C++20과 엄격한 `-fno-exceptions -fno-rtti`(예외를 던지는 대신 `synop::Expected<T>` 반환) 두 모드에서 모두 테스트됩니다.

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
# Defaults SYNOP_FFI_LIB_DIR to target/debug; pass -DSYNOP_FFI_LIB_DIR=$PWD/target/release for release
CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build
CUDA_VISIBLE_DEVICES= cmake --build cpp/build -j
CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build --output-on-failure -V
```

사용자 CMake 프로젝트에서는 `SynOP::synop`에 링크하면 `cpp/include`, `generated/include`, `cxx_std_20`, `libsynop_ffi`가 자동으로 전파됩니다.

### 3.5 Unreal Engine 5.3+ 네이티브 플러그인

SynOP은 UE5 플러그인 디스크립터(`unreal/Plugins/SynOP/SynOP.uplugin`, UE `5.3.0+`, `Win64`·`Linux`·`Mac`·`Android`·`IOS` 지원)를 기본 제공합니다.

```bash
# Validates SynOP.uplugin, builds release synop-ffi, and stages headers + synop_abi.h + native lib
CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh   # Optional flags: --debug, --skip-rust
cp -r unreal/Plugins/SynOP /path/to/YourUEProject/Plugins/SynOP
```

이후 `.uproject`에서 `"SynOP"`을 활성화하고 `<YourGame>.Build.cs`의 `PublicDependencyModuleNames`에 `"SynOPRuntime"`을 추가한 뒤, 프로젝트 파일을 재생성하고 `#include "synop/synop.hpp"`를 포함하면 됩니다(Unreal의 기본 `-fno-exceptions -fno-rtti` 옵션에서 깔끔하게 컴파일됩니다).

### 3.6 C# / .NET / Unity (`netstandard2.1` + `net8.0` + UPM + IL2CPP)

`csharp/src/SynOP/SynOP.csproj`는 `netstandard2.1`(Unity Mono + IL2CPP)과 `net8.0`(데스크톱/서버 .NET)을 동시에 멀티 타깃합니다.

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln
CUDA_VISIBLE_DEVICES= ./scripts/pack_unity_upm.sh       # Optional flags: --debug, --skip-rust, --skip-dotnet
```

`pack_unity_upm.sh`는 `unity/Packages/com.synop.runtime/Runtime/` 내에 동일 디렉터리 `.asmdef` 충돌이나 빈 `.asmdef` 폴더가 없는지 검증한 뒤, `SynOP.dll`을 `Plugins/Managed/`로, `libsynop_ffi.*`를 `Plugins/<OS>/<Arch>/`로 스테이징합니다. Unity 2022.3+에서는 **Package Manager → Add package from disk... → `unity/Packages/com.synop.runtime/package.json`** 경로로 임포트합니다.

> **Unity IL2CPP AOT 참고 사항**: 모든 P/Invoke 구조체(`FiniteF32`, `DeviceAddr`, `SynopNumericStatusInfoNative`, `SynopGrpoLossResultNative`)는 C99와 일치하는 레이아웃 단언을 갖춘 엄격한 blittable 타입입니다. 핫패스 API는 `ReadOnlySpan<float>` / `Span<float>`(`stackalloc` 및 `NativeArray<T>`)을 받아 IL2CPP 환경에서 **제로 GC** 프레임 업데이트를 보장합니다.

### 3.7 Java 23 (Panama FFM) / Kotlin Multiplatform / Android AAR / iOS XCFramework

`jvm/` 디렉터리에는 `:synop-java`(JDK 23 Panama FFM — JNI 보일러플레이트 제로), `:synop-jni`(Android/레거시 JVM), `:synop-kmp`(Kotlin Multiplatform), `:synop-android`(`ANDROID_HOME` 또는 `ANDROID_SDK_ROOT` 설정 시 자동 활성화)가 포함되어 있습니다.

```bash
# Ensure JDK 23 is active (`java -version`); use GRADLE_OPTS if Gradle needs extra heap or no daemon
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= GRADLE_OPTS="-Xmx2g -Dorg.gradle.daemon=false" gradle -p jvm check

# Android AAR (requires ANDROID_NDK_HOME, `cargo install cargo-ndk`, and Android rustup targets)
ANDROID_NDK_HOME=/path/to/ndk ./scripts/pack_android_aar.sh   # Flags: --arm64-only, --api 28, --debug

# iOS XCFramework (macOS + Xcode + aarch64-apple-ios / aarch64-apple-ios-sim targets)
./scripts/pack_ios_xcframework.sh   # Outputs ios/build/SynOPFFI.xcframework
```

---

## 4. 첫 완전한 프로그램 (한 줄씩 살펴보기)

아래의 각 예제는 저장소 테스트 스위트에서 검증된 API를 사용하여 실제 엔드투엔드 SynOP 파이프라인을 구축합니다.

### 4.1 Rust — 컴파일 타임 안전 인과 어텐션 Softmax

```rust
use synop_compute::{
    apply_additive_mask, softmax_mask_safe, ComputeContext, ComputeResult, Finite, MaskSafe,
    TypedTensor,
};

fn main() -> ComputeResult<()> {
    // 1. Create a 2-thread CPU compute context (owns allocator + 4B DeviceNumericStatus latch).
    let ctx = ComputeContext::cpu(2)?;

    // 2. Construct proven-Finite attention scores [2, 2]; rejects NaN / ±Inf immediately.
    let scores = TypedTensor::<Finite>::from_f32_slice(&ctx, &[2, 2], &[1.0, 2.0, 0.5, 1.5])?;

    // 3. Build an upper-triangular causal mask [2, 2] with 0.0 on/below diagonal and -Inf above.
    let mask = TypedTensor::<MaskSafe>::causal_mask_f32(&ctx, 2)?;

    // 4. Add Finite + MaskSafe -> MaskSafe (compile-time state transition).
    let masked = apply_additive_mask(&ctx, &scores, &mask)?;

    // 5. Purify MaskSafe -> Finite via softmax (maps -Inf -> 0.0 safely).
    let probs: TypedTensor<Finite> = softmax_mask_safe(&ctx, &masked)?;

    // 6. Copy result back to host Vec<f32> and print.
    let values = probs.as_dense().to_f32_vec(&ctx)?;
    println!("shape={:?} probs={:?}", probs.shape(), values);
    Ok(())
}
// Expected output:
// shape=[2, 2] probs=[1.0, 0.0, 0.26894143, 0.7310586]
```

### 4.2 Python — 네이티브 RMSNorm + SiLU + 선형 투영

```python
import synop
import synop.compute as sc
import synop.nn as snn

# 1. Allocate a native Rust-backed FP32 tensor of shape [2, 4] on CPU.
x = synop.Tensor.from_list([1.0, -0.5, 0.25, 2.0, 0.1, -1.2, 0.8, 0.3], [2, 4])

# 2. Instantiate native Rust modules (deterministic Philox seed on Linear).
norm = snn.RmsNorm(4, eps=1e-5)
proj = snn.Linear(4, 2, bias=True, seed=42)

# 3. Run RMSNorm -> SiLU activation -> Linear projection entirely in Rust.
h = sc.activation(norm.forward(x), "silu")
out = proj.forward(h)

# 4. Inspect shape and host Python list.
print("shape:", out.shape)
print("values:", [round(v, 4) for v in out.tolist()])
# Expected output:
# shape: [2, 2]
# values: [<4 deterministic finite floats for seed=42>]
```

### 4.3 TypeScript — 결정론적 RAII (`using`) + 행렬 곱 + 노름 진단

```ts
import { NormChecker, Tensor } from "@synop-rs/synop";

// 1. Allocate native Rust tensors backed by TC39 Symbol.dispose (`using` frees deterministically).
using a = Tensor.fromFloat32Array(new Float32Array([1, 2, 3, 4]), [2, 2]);
using b = Tensor.fromFloat32Array([5, 6, 7, 8], [2, 2]);

// 2. Execute native Rust matrix multiplication: [[1,2],[3,4]] @ [[5,6],[7,8]].
using prod = a.matmul(b);
const values = prod.toFloat32Array();
console.log("matmul:", Array.from(values));

// 3. Compute spectral norm, stable rank, and FP8 E4M3 overflow headroom via synop-inspect.
const stats = NormChecker.computeTensorNorms(values, { rows: 2, cols: 2, powerIters: 40 });
console.log({
  l2Norm: Number(stats.l2Norm.toFixed(4)),
  spectralNorm: Number((stats.spectralNorm ?? 0).toFixed(4)),
  fp8HeadroomDb: Number(stats.fp8E4m3HeadroomDb.toFixed(2)),
  hasNonFinite: stats.hasNonFinite,
});
// Expected output:
// matmul: [ 19, 22, 43, 50 ]
// { l2Norm: 72.0694, spectralNorm: 72.0659, fp8HeadroomDb: 19.04, hasNonFinite: false }
```

### 4.4 C++20 (`-fno-exceptions -fno-rtti`) — 제로 오버헤드 `TypedTensor` 파이프라인

```cpp
#include <cstdio>
#include "synop/synop.hpp"

int main() {
    // 1. Stack-allocated shape and scores (zero heap allocations on input).
    const int64_t dims[2] = {2, 2};
    const float scores[4] = {1.0f, 2.0f, 0.5f, 1.5f};

    // 2. Construct compile-time TypedTensor<FiniteState> and causal TypedTensor<MaskSafeState>.
    auto fin  = synop::TypedTensor<synop::FiniteState>::from_f32_finite(scores, dims);
    auto mask = synop::TypedTensor<synop::MaskSafeState>::causal_mask_f32(2);
    if (!fin || !mask) {
        std::fprintf(stderr, "init failed: %s\n", (!fin ? fin.error() : mask.error()).message.c_str());
        return 1;
    }

    // 3. Apply additive mask (Finite + MaskSafe -> MaskSafe) and purify via softmax (-> Finite).
    auto masked = fin.value().apply_additive_mask(mask.value());
    if (!masked) return 1;
    auto probs = masked.value().softmax_mask_safe();
    if (!probs) return 1;

    // 4. Read back proven-finite probabilities; RAII destructors free all handles automatically.
    auto vec = probs.value().as_tensor().to_vec_f32();
    if (!vec) return 1;
    std::printf("probs = [%.4f, %.4f, %.4f, %.4f]\n",
                vec.value()[0], vec.value()[1], vec.value()[2], vec.value()[3]);
    return 0;
}
// Expected output:
// probs = [1.0000, 0.0000, 0.2689, 0.7311]
```

### 4.5 C# / .NET — 제로 GC `Span` 인과 Softmax

```csharp
using System;
using SynOP.Core;

// 1. Allocate input buffers on the stack (zero GC allocations — Unity IL2CPP friendly).
ReadOnlySpan<long> dims = stackalloc long[] { 2, 2 };
ReadOnlySpan<float> scores = stackalloc float[] { 1.0f, 2.0f, 0.5f, 1.5f };

// 2. Create compile-time-tagged FiniteState and MaskSafeState tensors with deterministic Dispose.
using TypedTensor<FiniteState> tFin = TypedTensorOps.FromF32Finite(scores, dims).Unwrap();
using TypedTensor<MaskSafeState> tMask = TypedTensorOps.CausalMaskF32(2).Unwrap();

// 3. Transition Finite + MaskSafe -> MaskSafe -> Finite via purifying softmax.
using TypedTensor<MaskSafeState> tMasked = tFin.ApplyAdditiveMask(tMask).Unwrap();
using TypedTensor<FiniteState> tProbs = tMasked.SoftmaxMaskSafe().Unwrap();

// 4. Copy proven-finite results into a stack buffer with zero heap allocation.
Span<float> outBuf = stackalloc float[4];
tProbs.AsTensor.CopyF32To(outBuf).Unwrap();
Console.WriteLine($"probs = [{outBuf[0]:F4}, {outBuf[1]:F4}, {outBuf[2]:F4}, {outBuf[3]:F4}]");
// Expected output:
// probs = [1.0000, 0.0000, 0.2689, 0.7311]
```

### 4.6 Java 23 (Panama FFM) — 제로 JNI 네이티브 `TypedTensor` 파이프라인

```java
import java.util.Arrays;
import rs.synop.SynopRuntime;
import rs.synop.core.TypedTensor;
import rs.synop.core.TypedTensor.FiniteState;
import rs.synop.core.TypedTensor.MaskSafeState;

public final class QuickStart {
    public static void main(String[] args) {
        System.out.println("SynOP " + SynopRuntime.version() + " ops=" + SynopRuntime.coreOpCount());
        long[] dims = {2L, 2L};
        float[] scores = {1.0f, 2.0f, 0.5f, 1.5f};

        // Try-with-resources deterministically frees Rust handles through Panama FFM.
        try (TypedTensor<FiniteState> tFin = TypedTensor.fromF32Finite(scores, dims).unwrap();
             TypedTensor<MaskSafeState> tMask = TypedTensor.causalMaskF32(2L).unwrap();
             TypedTensor<MaskSafeState> tMasked = TypedTensor.applyAdditiveMask(tFin, tMask).unwrap();
             TypedTensor<FiniteState> tProbs = TypedTensor.softmaxMaskSafe(tMasked).unwrap()) {

            float[] probs = tProbs.asTensor().toF32Array().unwrap();
            System.out.println("probs = " + Arrays.toString(probs));
        }
    }
}
// Expected output:
// SynOP 0.0.1 ops=63
// probs = [1.0, 0.0, 0.26894143, 0.7310586]
```

---

## 5. 워크스페이스 디렉터리 둘러보기

```text
SynOP/
├── Cargo.toml                         # 22-crate workspace manifest & root `synop` package
├── clippy.toml                        # Workspace-wide lint gates (bans NaN-unsafe partial_cmp)
├── src/                               # Root Rust facade + PyO3 Python bindings (`src/python/`)
├── crates/                            # 21 modular crates (Foundation, L0–L6, Translate, FFI, Node, xtask)
├── python/synop/                      # Pythonic wrapper package (`nn`, `compute`, `inspect`, `translate`, `rl`)
├── ts/                                # `@synop-rs/synop` TypeScript package (Node-API v9 + `scripts/stage-native.mjs`)
├── cpp/                               # Pure C99 headers + C++20 RAII headers + CMake/CTest suite
├── csharp/                            # `SynOP.sln` (`netstandard2.1` + `net8.0`) + xUnit tests
├── unity/Packages/com.synop.runtime/  # Unity UPM package (Mono + IL2CPP AOT)
├── unreal/Plugins/SynOP/              # Unreal Engine 5.3+ native plugin (`SynOP.uplugin`)
├── jvm/                               # `synop-java` (JDK 23 Panama FFM), `synop-jni`, `synop-kmp`, `synop-android`
├── ios/                               # `module.modulemap` & iOS XCFramework build output
├── generated/                         # SSOT 6-language schema artifacts (`include`, `python`, `ts`, `csharp`, `java`, `kotlin`)
├── scripts/                           # `pack_unreal_plugin.sh`, `pack_unity_upm.sh`, `pack_android_aar.sh`, `pack_ios_xcframework.sh`
├── tests/python/                      # Pytest suite (core, diagnostics, RL trainers, translate parity)
└── docs/guides/                       # Engineering manuals 01–08
```

---

## 6. CI 검증 체크리스트

풀 리퀘스트를 열거나 릴리스를 생성하기 전에 워크스페이스 루트에서 아래 명령들을 실행합니다.

- [ ] **Rust 코어 및 안전성**: `CUDA_VISIBLE_DEVICES= cargo test -p synop-dtype -p synop-hal -p synop-compute -p synop-autograd`
- [ ] **진단 및 트랜스파일러**: `CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-inspect -p synop-translate`
- [ ] **SSOT 6개 언어 코드 생성**: `CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check`
- [ ] **Python 스위트**: `CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv && CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/`
- [ ] **TypeScript 스위트**: `CUDA_VISIBLE_DEVICES= cargo build -p synop-node && node ts/scripts/stage-native.mjs && (cd ts && CUDA_VISIBLE_DEVICES= npm test)`
- [ ] **C99 & C++20 (`-fno-exceptions -fno-rtti`)**: `CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi && cmake -S cpp -B cpp/build && cmake --build cpp/build -j && ctest --test-dir cpp/build --output-on-failure`
- [ ] **C# / .NET**: `CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln`
- [ ] **Java 23 / KMP**: `CUDA_VISIBLE_DEVICES= gradle -p jvm check`

---

## 7. 자주 발생하는 설정 문제 해결

| 증상 | 추정 원인 | 해결 방법 |
| :--- | :--- | :--- |
| 테스트가 사용 중인 서버의 GPU 메모리를 의도치 않게 할당함 | `CUDA_VISIBLE_DEVICES`가 비워지지 않음 | 명령 앞에 `CUDA_VISIBLE_DEVICES=`를 붙여 CPU 전용 실행을 강제합니다. |
| `maturin develop`이 Python을 찾지 못하거나 시스템 `pip`를 사용함 | `--uv` 플래그 누락 또는 잘못된 가상환경 | `uv venv --python 3.11 .venv`로 `.venv`를 생성한 뒤 `.venv/bin/maturin develop --uv`를 실행합니다. |
| `ts/npm test`가 `Cannot find module '.../synop_node.node'` 오류로 실패함 | 네이티브 애드온을 빌드했으나 스테이징하지 않음 | `cargo build -p synop-node && node ts/scripts/stage-native.mjs`를 실행합니다(릴리스 빌드는 `SYNOP_PROFILE=release` 사용). |
| C++/C#/Java가 런타임에 `libsynop_ffi.so`를 로드하지 못함 | 공유 라이브러리가 미빌드 상태이거나 로더 경로에 없음 | `cargo build -p synop-ffi`를 실행하고, CTest 외부 커스텀 바이너리는 `LD_LIBRARY_PATH=$PWD/target/debug`(Linux) 또는 `DYLD_LIBRARY_PATH`(macOS)를 설정합니다. |
| `--release` 빌드 후 CMake가 `synop_ffi`를 찾지 못함 | `SYNOP_FFI_LIB_DIR` 기본값이 `target/debug`임 | `cmake -S cpp -B cpp/build -DSYNOP_FFI_LIB_DIR=$PWD/target/release`로 다시 구성합니다. |
| `gradle -p jvm check`에서 OOM, 잘못된 JDK 또는 Panama 오류 발생 | JDK 23 미만 활성화 또는 데몬 힙 부족 | `JAVA_HOME`을 JDK 23으로 지정하고 `GRADLE_OPTS="-Xmx2g -Dorg.gradle.daemon=false" gradle -p jvm check`로 실행합니다. |
| `synop-xtask -- codegen --check` 실패 | `synop-opschema` 변경 후 재생성 누락 | `cargo run -p synop-xtask -- codegen`을 실행하고 `generated/` 하위의 갱신된 파일을 커밋합니다. |
| `pack_android_aar.sh`가 즉시 종료됨 | `ANDROID_NDK_HOME` 또는 `cargo-ndk` 누락 | `ANDROID_NDK_HOME=/path/to/ndk`를 내보내고 `cargo install cargo-ndk` 설치 및 `rustup target add`로 `aarch64-linux-android` / `x86_64-linux-android`를 추가합니다. |

---

## 8. 다음 단계

- **SynOP의 5계층 컴파일 타임 안전성 보장 이해하기**: [02 — 안전성 및 수치 무결성 아키텍처](02-safety-and-numeric-integrity.md)
- **Compute, NN, Vision, Audio, 3D 스택 살펴보기**: [03 — 코어 스택: Compute, NN 및 도메인](03-core-stack-compute-nn-domains.md)
- **야코비안, 유한차분 그래디언트, 노름 건전성 검사하기**: [06 — 심층 진단 스위트](06-deep-diagnostics-suite.md)
- **SynOP을 통해 PyTorch / HuggingFace / JAX 모델 변환하기**: [07 — SynOP 센트럴 허브 트랜스파일러](07-synop-central-hub-transpiler.md)
- **C++/C#/Unity/UE5/Java/모바일 FFI 심화 학습하기**: [08 — 폴리글롯 상호운용성 및 게임 엔진](08-polyglot-interop-and-engines.md)
