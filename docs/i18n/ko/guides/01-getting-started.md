# 01 — 시작하기 및 다중 언어 빌드 매트릭스

:::tldr
- **목표** | Rust, Python, TypeScript, C99/C++20, UE5, C#/Unity, Java 23/KMP/모바일 전반에서 SynOP을 빌드, 검증, 실행합니다.
- **순서** | 아키텍처 및 단일 스키마(SSOT) 파이프라인 -> 저장소 클론 및 언어별 빌드 -> 첫 실행 프로그램(6개 언어) -> 상세 참조 표.
- **보장** | 단일 순수 Rust 22크레이트 엔진(`824`개 `.rs` 파일, 평균 `429.6`줄, `1,500`줄 초과 파일 `0`개), 6개 언어로 자동 생성되는 `63`개 핵심 연산, 공유 컴파일 타임 수치 안전성을 제공합니다.
:::

---

## 1. 아키텍처 및 SSOT 파이프라인

모든 언어 바인딩과 게임 엔진 플러그인은 동일한 22개 크레이트 Rust 실행 엔진을 호출합니다. `synop-opschema`가 표준 핵심 연산자 63개와 도메인 연산 명세 14개를 정의하며, `synop-xtask`가 6개 호스트 타깃용 동기화된 ABI 산출물을 생성합니다.

```mermaid
flowchart TD
    subgraph S1 ["1. 기반 및 SSOT 스키마 (#![no_std] · 2 크레이트)"]
        DTYPE["synop-dtype<br/>33 DType · 양자화 26종 · TurboQuant · PhiloxRng"]:::copper
        SCHEMA["synop-opschema<br/>64B OpDescriptor · 핵심 연산 63개"]:::copper
    end

    subgraph S2 ["2. HAL, 연산, 도메인 및 코드 생성 (13 크레이트)"]
        L02["L0–L2 HAL, 연산 및 IR<br/>hal · compute · dist · tensor · graph · io"]:::teal
        L3["L3a–L3b 학습, 도메인 및 진단<br/>autograd · nn · vision · audio · 3d · inspect"]:::teal
        XTASK["synop-xtask 코드 생성<br/>핵심 연산 63개 -&gt; generated/"]:::copper
    end

    subgraph S3 ["3. 서빙, RL, 허브, FFI 및 생성 ABI (7 크레이트)"]
        L46["L4–L6 모델, 서빙, RL 및 허브<br/>model · serve · framework · translate · synop"]:::teal
        FFI["네이티브 FFI 브리지<br/>PyO3 · synop-node · synop-ffi (C99)"]:::teal
        GEN["generated/ SSOT 산출물<br/>include · py · ts · csharp · java · kt"]:::copper
    end

    subgraph S4 ["4. 6개 호스트 언어 및 게임 / 모바일 엔진"]
        H1["Rust · Python · TypeScript<br/>Cargo · maturin · Node-API v9"]:::copper
        H2["C99 / C++20 · Unreal Engine 5<br/>-fno-exceptions · SynOP.uplugin"]:::copper
        H3["C#/Unity · Java 23 / KMP<br/>IL2CPP UPM · Panama · AAR/iOS"]:::copper
    end

    DTYPE --> L02
    SCHEMA --> L02
    SCHEMA --> L3
    SCHEMA --> XTASK
    L02 --> L46
    L3 --> L46
    L3 --> FFI
    XTASK --> GEN
    L46 --> H1
    FFI --> H1
    FFI --> H2
    GEN --> H2
    FFI --> H3
    GEN --> H3
```

:::cards
@card [ZERO-DEP CORE] 독립 구성 22크레이트 워크스페이스
FP8/GGUF 양자화, BLIS GEMM, 자동미분, 신경망 레이어, 서빙, 진단, 프레임워크 간 트랜스파일러가 외부 런타임 의존성 없이 동작합니다.

@card [SSOT CODEGEN] 단일 스키마, 6개 언어 생성
`synop-opschema`가 핵심 연산자 63개를 정의하며, `synop-xtask`가 `generated/{include,python,ts,csharp,java,kotlin}` 아래에 동기화된 헤더와 연산 테이블을 결정론적으로 생성합니다.

@card [SAFETY FIRST] 공유 컴파일 타임 불변성
수치 유한성(`TypedTensor<S>`), 물리 NULL 배제(`DeviceBacking`), FFI 패닉 방화벽이 모든 바인딩에 동일하게 적용됩니다. 자세한 내용은 [02 — 안전성 및 수치 무결성](02-safety-and-numeric-integrity.md)을 참조합니다.
:::

:::details 전체 22크레이트 워크스페이스 매트릭스
| 계층 | 크레이트 | 역할 | 수정 시점 |
| :--- | :--- | :--- | :--- |
| **루트 파사드** | `synop` (`.`) | 모든 계층을 재노출하는 통합 Rust 파사드 및 선택적 PyO3 Python 확장 (`src/python/`) | Rust 앱에서 SynOP을 가져오거나 `maturin`으로 Python 휠을 빌드할 때 |
| **기반 계층** | `synop-dtype` | `#![no_std]` 포맷, SoftFloat, FP8(9종), BitPacked1, 양자화 26종 + 온라인 **TurboQuant**(`RHT`+`Lloyd-Max`+`1비트 QJL`), 도메인 스칼라(`FiniteF32`..`LogProbF32`), `PhiloxRng` | 양자화 코덱, dtype, 도메인 스칼라, 결정론적 RNG 로직을 추가할 때 |
| **기반 계층** | `synop-opschema` | `#![no_std]` 64B `OpDescriptor`, 핵심 연산 스키마 63개, 심볼릭 형상 추론, 도메인 연산 명세 14개 | `synop-xtask` 실행 전 표준 연산자 시그니처를 추가·수정할 때 |
| **Layer 0 (HAL)** | `synop-hal` | OS PAL 동적 드라이버 로더(`dlopen`), `DeviceAddr`/`DeviceBacking`, AVX2+FMA CPU BLIS GEMM, 런타임 로드 CUDA/ROCm/Metal/Vulkan/TPU-PJRT 백엔드 | 새 하드웨어 이식, SIMD/GPU 드라이버 튜닝, 디바이스 탐색 디버깅 시 |
| **Layer 1** | `synop-compute` | 캐싱 블록 할당기, `DenseTensor`, 0바이트 `TypedTensor<S>`, `DeviceNumericStatus` 래치, 융합 CPU/GPU 커널 | 텐서 커널, FlashAttention, 타입상태 전이를 구현·최적화할 때 |
| **Layer 1.5** | `synop-dist` | 런타임 `libnccl.so.2` 로더, 교체 가능한 `CollectiveBackend` SPI, DDP, FSDP ZeRO-3 | 다중 GPU 집합 통신이나 샤딩 분산 학습을 구성할 때 |
| **Layer 2** | `synop-tensor` | 독립 행렬 연산, einsum, 스케일·그룹 BLAS, 정확·반복·랜덤화 선형대수(cuSOLVER + CPU), 희소 CSR/COO, 공간 kNN | 신경망 의존성 없이 수치 선형대수나 희소·공간 연산을 실행할 때 |
| **Layer 2** | `synop-graph` | 정적 SSA Graph IR, 컴파일러 패스(DCE/CSE/융합), 정적 메모리 플래너, CUDA Graph 캡처/재생 | 정적 실행 그래프를 컴파일하거나 커널 런치 오버헤드를 줄일 때 |
| **Layer 2** | `synop-io` | 무의존성 Safetensors v1 및 GGUF v3 체크포인트 리더/라이터 | HuggingFace `.safetensors` 또는 양자화 `.gguf` 가중치를 로드할 때 |
| **Layer 3a** | `synop-autograd` | 역방향 Tape/VJP·순방향 듀얼·IFT·Neural ODE 미분 4모드, 융합 옵티마이저 12종(`AdamW`, `Muon`, `Lbfgs`, `Lion`, `Adafactor` 등), `VerifiedGrads<'a>`, `GradScaler` | 커스텀 역전파, 옵티마이저, 혼합 정밀도 학습 루프를 작성할 때 |
| **Layer 3a** | `synop-nn` | 핵심 레이어(`Linear`, `RmsNorm`, `Embedding`, `Conv`), KV 캐시, `LlamaForCausalLM`, MoE, SSM, DiT, DLM, 투기적 드래프터 | 모델 아키텍처를 구성하거나 신경망 모듈을 학습할 때 |
| **Layer 3a** | `synop-vision` | `RoIAlign`, `GridSample`, NMS, GIoU, Swin 윈도우, Mixup/CutMix, ConvNeXt/Swin/ViT/MBConv/FPN 백본 | 컴퓨터 비전 전처리, 객체 탐지, 백본 모델 구축 시 |
| **Layer 3a** | `synop-audio` | STFT, Mel, MFCC, Griffin-Lim, SincResample, SpecAugment, Conformer/RNN-T/RVQ/FSQ 음성 모듈 | 오디오 DSP 프론트엔드나 음성·음향 모델링 시 |
| **Layer 3a** | `synop-3d` | 3D Gaussian Splatting(EWA 투영 + 타일 래스터라이저), Instant-NGP HashGrid NeRF, PointNet++ 레이어 | 뉴럴 렌더링, 포인트 클라우드, 3D 공간 게임 엔진 연동 시 |
| **Layer 3b** | `synop-inspect` | 제로 오버헤드 `ActiveSessionRegistry`, `JacobianLens`, `GradientChecker`, `NormChecker`, `DiagnosticsSuite`, CKA, 양자화 SQNR 포렌식 | NaN/폭발 그래디언트 디버깅, VJP/JVP 수반 검증, 레이어 건전성 프로파일링 시 |
| **Layer 4** | `synop-model` | 불변 다중 네트워크 토폴로지, 제로카피 `WeightBank`, CoW `StateBank`, 4도메인 `PrecisionMap`, `AdapterBank`, `ModalityRouter` | 다중 어댑터 모델, LoRA 뱅크, 혼합 정밀도 계획을 관리할 때 |
| **Layer 5** | `synop-serve` | 순수 추론 엔진: 연속 배칭, 페이징 KV 풀(9종 레이아웃: `FP8`/`INT4`/`MLA`/`TurboQuant3Bit`·`4Bit`), 프리픽스 기수 캐시, 무상태 Philox 디코딩, 투기적 + 다중 LoRA SGMV | 학습 오버헤드 없이 저지연 LLM/멀티모달 서빙을 배포할 때 |
| **Layer 6** | `synop-framework` | 조합형 학습 및 범용 RL 프레임워크(`GRPO`, `Dr.GRPO`, `RLOO`, `PPO`, `DPO`, `SimPO`, `OPD`, 확산/플로우 RL, 제어 RL) | 사후 학습 RLVR, 증류, 제어 RL 루프를 실행할 때 |
| **상호운용 축** | `synop-translate` | 중앙 허브 정규 IR, `DialectVerifier`, `SourceRewriter`, 가중치/레이아웃 변환기, 다중 타깃 이미터(PyTorch/HF/JAX/SynOP), 등가성 오라클 | PyTorch/HuggingFace/JAX 모델을 SynOP으로 가져오거나 프레임워크 간 내보낼 때 |
| **FFI 브리지** | `synop-ffi` | 순수 C99 ABI(`libsynop_ffi`), 1032B `dlclose` 안전 TLS `PanicFirewall`, C++20/C#/Java/UE5/Unity/모바일 네이티브 타깃 | 새 Rust API를 C99, C++20, C#, Java, Kotlin, Swift, UE5, Unity에 노출할 때 |
| **Node 브리지** | `synop-node` | `@synop-rs/synop`을 구동하는 순수 C Node-API v9(`napi-rs`) 네이티브 애드온(`synop_node.node`) | 새 Rust API를 TypeScript와 Node.js에 노출할 때 |
| **코드 생성 도구** | `synop-xtask` | `generated/`에 ABI 헤더와 연산 테이블을 생성하는 결정론적 SSOT 코드 생성기 | `synop-opschema` 수정 후 6개 언어 스키마 산출물을 재생성하거나 `--check`로 검증할 때 |
:::

---

## 2. 설치 및 빌드 절차

:::steps
#### 1. 워크스페이스 클론 및 GPU 격리 적용

저장소를 클론하고 워크스페이스 루트로 이동합니다. CPU 단위 테스트, 통합 테스트, 코드 생성 검증 명령에는 `CUDA_VISIBLE_DEVICES=` 접두어를 붙여 활성 GPU 작업과 격리합니다.

```bash
git clone https://github.com/synop-rs/SynOP.git
cd SynOP
```

#### 2. 호스트 언어 선택 및 빌드

대상 언어를 한 번 선택하면 3절의 실행 예제 탭과 자동으로 동기화됩니다.

:::tabs group=lang
@tab [rs] Rust
Rust 1.75+(2021 에디션)가 필요하며 CPU 빌드에는 외부 C 라이브러리가 필요 없습니다.

```bash
CUDA_VISIBLE_DEVICES= cargo test -p synop-compute --lib typed_tensor
CUDA_VISIBLE_DEVICES= cargo test -p synop-inspect
CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-translate
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

@tab [py] Python
`uv`로 Python 3.10+(3.11 검증) 격리 환경을 구성하고 `maturin`으로 PyO3 네이티브 모듈(`synop._core`)을 컴파일합니다.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python maturin pytest
CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv      # Editable PyO3 build into .venv
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/   # Full zero-dep Python suite
```

실제 PyTorch/HuggingFace 수치 등가성 검증을 위해 `torch`와 `transformers`는 별도 환경에 유지합니다.

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=python /path/to/torch-env/bin/python -m pytest -v tests/python/test_translate.py
```

@tab [ts] TypeScript
`@synop-rs/synop`(Node-API v9) 실행에는 Node.js 20.0+(네이티브 ESM, `node:test`, TC39 `using` / `Symbol.dispose`)이 필요합니다.

```bash
(cd ts && npm install)
CUDA_VISIBLE_DEVICES= cargo build -p synop-node
# Stage target/debug/libsynop_node.{so,dylib,dll} -> ts/synop_node.node and sync _opschema_generated.ts
node ts/scripts/stage-native.mjs
# Release: cargo build -p synop-node --release && SYNOP_PROFILE=release node ts/scripts/stage-native.mjs
(cd ts && CUDA_VISIBLE_DEVICES= npm test)
```

일괄 빌드 및 테스트 명령: `(cd ts && CUDA_VISIBLE_DEVICES= npm run build && npm test)`.

@tab [cpp] C++20
`cpp/include/synop/`의 모든 헤더는 표준 C++20과 엄격한 `-fno-exceptions -fno-rtti` 모드(`synop::Expected<T>` 반환) 양쪽에서 테스트를 통과합니다.

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
# Defaults SYNOP_FFI_LIB_DIR to target/debug; pass -DSYNOP_FFI_LIB_DIR=$PWD/target/release for release
CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build
CUDA_VISIBLE_DEVICES= cmake --build cpp/build -j
CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build --output-on-failure -V
```

외부 CMake 타깃은 `SynOP::synop`에 링크합니다(`cpp/include`, `generated/include`, `cxx_std_20`, `libsynop_ffi` 자동 노출).

@tab [ue5] Unreal Engine 5
`Win64`, `Linux`, `Mac`, `Android`, `IOS`를 지원하는 UE 5.3+ 네이티브 플러그인(`unreal/Plugins/SynOP/SynOP.uplugin`)을 제공합니다.

```bash
# Validates SynOP.uplugin, builds release synop-ffi, and stages headers + synop_abi.h + native lib
CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh   # Optional flags: --debug, --skip-rust
cp -r unreal/Plugins/SynOP /path/to/YourUEProject/Plugins/SynOP
```

`.uproject`에서 `"SynOP"`을 활성화하고 `<YourGame>.Build.cs`의 `PublicDependencyModuleNames`에 `"SynOPRuntime"`을 추가한 뒤 프로젝트 파일을 재생성하고 `#include "synop/synop.hpp"`를 포함합니다(Unreal 기본값 `-fno-exceptions -fno-rtti` 호환).

@tab [cs] C# / Unity
`csharp/src/SynOP/SynOP.csproj`는 `netstandard2.1`(Unity Mono + IL2CPP)과 `net8.0`을 동시 타깃으로 빌드합니다.

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln
CUDA_VISIBLE_DEVICES= ./scripts/pack_unity_upm.sh       # Optional flags: --debug, --skip-rust, --skip-dotnet
```

`pack_unity_upm.sh`는 `unity/Packages/com.synop.runtime/Runtime/` 내 `.asmdef` 충돌이나 빈 `.asmdef` 폴더가 없는지 검증한 뒤 `SynOP.dll`을 `Plugins/Managed/`에, `libsynop_ffi.*`를 `Plugins/<OS>/<Arch>/`에 배치합니다. Unity에서는 **Package Manager -> Add package from disk... -> `unity/Packages/com.synop.runtime/package.json`**으로 가져옵니다.

> **Unity IL2CPP AOT**: 모든 P/Invoke 구조체(`FiniteF32`, `DeviceAddr`, `SynopNumericStatusInfoNative`, `SynopGrpoLossResultNative`)는 C99 레이아웃과 일치하는 엄격한 blittable 타입입니다. 핫패스 API는 `ReadOnlySpan<float>` / `Span<float>`(`stackalloc` 및 `NativeArray<T>`)을 받아 GC 할당 없는 프레임 업데이트를 지원합니다.

@tab [java] Java 23 / KMP
`jvm/`은 `:synop-java`(JDK 23 Panama FFM — JNI 보일러플레이트 없음), `:synop-jni`, `:synop-kmp`, `:synop-android`(`ANDROID_HOME` 또는 `ANDROID_SDK_ROOT` 설정 시 자동 활성화) 모듈을 제공합니다.

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= GRADLE_OPTS="-Xmx2g -Dorg.gradle.daemon=false" gradle -p jvm check

# Android AAR (requires ANDROID_NDK_HOME, `cargo install cargo-ndk`, and Android rustup targets)
ANDROID_NDK_HOME=/path/to/ndk ./scripts/pack_android_aar.sh   # Flags: --arm64-only, --api 28, --debug

# iOS XCFramework (macOS + Xcode + aarch64-apple-ios / aarch64-apple-ios-sim targets)
./scripts/pack_ios_xcframework.sh   # Outputs ios/build/SynOPFFI.xcframework
```
:::

#### 3. CI 검증 게이트 실행

PR을 열거나 릴리스를 자르기 전에 해당하는 워크스페이스 검증 게이트를 실행합니다.

- [ ] **Rust 코어 및 안전성**: `CUDA_VISIBLE_DEVICES= cargo test -p synop-dtype -p synop-hal -p synop-compute -p synop-autograd`
- [ ] **진단 및 트랜스파일러**: `CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-inspect -p synop-translate`
- [ ] **SSOT 6개 언어 코드 생성**: `CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check`
- [ ] **Python 테스트 스위트**: `CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv && CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/`
- [ ] **TypeScript 테스트 스위트**: `CUDA_VISIBLE_DEVICES= cargo build -p synop-node && node ts/scripts/stage-native.mjs && (cd ts && CUDA_VISIBLE_DEVICES= npm test)`
- [ ] **C99 및 C++20 (`-fno-exceptions -fno-rtti`)**: `CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi && cmake -S cpp -B cpp/build && cmake --build cpp/build -j && ctest --test-dir cpp/build --output-on-failure`
- [ ] **C# / .NET**: `CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln`
- [ ] **Java 23 / KMP**: `CUDA_VISIBLE_DEVICES= gradle -p jvm check`
:::

---

## 3. 첫 실행 프로그램

아래 각 탭은 저장소 테스트 스위트로 검증된 엔드투엔드 파이프라인을 실행합니다.

:::tabs group=lang
@tab [rs] Rust
컴파일 타임에 검증되는 인과 어텐션 소프트맥스 파이프라인(`Finite` + `MaskSafe` -> `MaskSafe` -> `Finite`)입니다.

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

@tab [py] Python
네이티브 Rust RMSNorm + SiLU 활성화 + 결정론적 Philox 시드 Linear 투영 예제입니다.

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

@tab [ts] TypeScript
결정론적 TC39 `using` RAII, 네이티브 Rust 행렬 곱, `NormChecker` 진단을 조합한 예제입니다.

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

@tab [cpp] C++20
`-fno-exceptions -fno-rtti` 환경에서 경고 없이 컴파일되는 제로 오버헤드 `TypedTensor` 파이프라인입니다.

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

@tab [cs] C# / Unity
Unity IL2CPP AOT와 호환되는 제로 GC `stackalloc` `Span<float>` 인과 소프트맥스 예제입니다.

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

@tab [java] Java 23 / KMP
JDK 23 Panama FFM과 try-with-resources 결정론적 해제를 사용하는 무-JNI 네이티브 `TypedTensor` 파이프라인입니다.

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
:::

---

## 4. 상세 참조

:::details 사전 요구 사항 매트릭스
| 타깃 | 최소 툴체인 | 빌드 / 테스트 명령 | 패키징 산출물 |
| :--- | :--- | :--- | :--- |
| **Rust 코어** | Rust 1.75+ (2021 에디션) | `cargo test` | 워크스페이스 크레이트 (`synop` + 21개 크레이트) |
| **Python** | Python 3.10+ (3.11 검증) | `uv` + `maturin` + `pytest` | PyPI 휠 (`synop`) |
| **TypeScript / JS** | Node.js 20.0+ (ESM + TC39 `using`) | `cargo` + `node ./scripts/stage-native.mjs` + `npm test` | `@synop-rs/synop` (`synop_node.node` + `dist/`) |
| **C99 및 C++20** | GCC 11+ / Clang 14+ / MSVC 2022, CMake 3.20+ | `cargo` + `cmake` + `ctest` | `libsynop_ffi.{so,dylib,dll,a}` + `cpp/include/synop/` |
| **Unreal Engine 5** | UE 5.3+ (C++20) | `./scripts/pack_unreal_plugin.sh` | `unreal/Plugins/SynOP/` |
| **C# / .NET / Unity** | .NET 8 SDK (`netstandard2.1` + `net8.0`), Unity 2022.3+ | `dotnet test csharp/SynOP.sln` + `./scripts/pack_unity_upm.sh` | `SynOP.dll` 및 UPM `unity/Packages/com.synop.runtime/` |
| **Java / KMP / 모바일** | JDK 23 (Panama FFM), Gradle 8.12+, Android NDK / Xcode | `gradle -p jvm check` + `pack_android_aar.sh` / `pack_ios_xcframework.sh` | Maven JAR, Android `jniLibs` AAR, iOS `SynOPFFI.xcframework` |
:::

:::details 워크스페이스 디렉터리 구조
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
└── docs/guides/                       # Engineering manuals 01–09 (+ 14 concept primers in docs/concepts/)
```
:::

:::details 설치 문제 해결 매트릭스
| 증상 | 추정 원인 | 해결 방법 |
| :--- | :--- | :--- |
| 사용 중인 서버에서 테스트가 GPU 메모리를 점유함 | `CUDA_VISIBLE_DEVICES`가 비워지지 않음 | 명령 앞에 `CUDA_VISIBLE_DEVICES=`를 붙여 CPU 전용으로 실행합니다. |
| `maturin develop`가 Python을 못 찾거나 시스템 `pip`를 사용함 | `--uv` 플래그 누락 또는 잘못된 가상환경 | `uv venv --python 3.11 .venv` 생성 후 `.venv/bin/maturin develop --uv`를 실행합니다. |
| `ts/npm test`가 `Cannot find module '.../synop_node.node'`로 실패함 | 네이티브 애드온 빌드 후 스테이징 누락 | `cargo build -p synop-node && node ts/scripts/stage-native.mjs`를 실행합니다(릴리스는 `SYNOP_PROFILE=release`). |
| C++/C#/Java가 런타임에 `libsynop_ffi.so`를 로드하지 못함 | 공유 라이브러리 미빌드 또는 로더 경로 누락 | `cargo build -p synop-ffi` 실행 후 CTest 외부 바이너리에는 `LD_LIBRARY_PATH=$PWD/target/debug`(Linux) 또는 `DYLD_LIBRARY_PATH`(macOS)를 설정합니다. |
| `--release` 빌드 후 CMake가 `synop_ffi`를 찾지 못함 | `SYNOP_FFI_LIB_DIR` 기본값이 `target/debug`임 | `cmake -S cpp -B cpp/build -DSYNOP_FFI_LIB_DIR=$PWD/target/release`로 재구성합니다. |
| `gradle -p jvm check`에서 OOM, 잘못된 JDK, Panama 오류 발생 | JDK 23 미만 사용 또는 데몬 힙 부족 | `JAVA_HOME`을 JDK 23으로 지정하고 `GRADLE_OPTS="-Xmx2g -Dorg.gradle.daemon=false" gradle -p jvm check`를 실행합니다. |
| `synop-xtask -- codegen --check` 실패 | `synop-opschema` 변경 후 재생성 누락 | `cargo run -p synop-xtask -- codegen` 실행 후 `generated/` 변경 사항을 커밋합니다. |
| `pack_android_aar.sh`가 즉시 종료됨 | `ANDROID_NDK_HOME` 또는 `cargo-ndk` 누락 | `ANDROID_NDK_HOME=/path/to/ndk` 설정, `cargo install cargo-ndk` 설치, `rustup target add`로 `aarch64-linux-android` / `x86_64-linux-android`를 추가합니다. |
:::

### 먼저 읽기 좋은 핵심 개념 입문서 & 다음 단계

세부 구현으로 들어가기 전에 개념부터 보고 싶다면 **4트랙 14개 핵심 개념 페이지**(`../index.html`)에서 먼저 큰 그림을 잡을 수 있습니다.

- [OS PAL과 런타임 `dlopen`](../concepts/os-pal-and-dynamic-dlopen.html) · [텐서 상태 구분과 `NaN`/`Inf` 전이 차단](../concepts/compile-time-typestates-and-numeric-safety.html) · [다중 프로그래밍 언어 지원과 언어 간 ABI](../concepts/multi-language-abi.html)
- [02 — 안전성 및 수치 무결성](02-safety-and-numeric-integrity.md) — 5계층 컴파일 타임 NULL, NaN, Inf 차단 구조.
- [03 — 코어 스택: 연산, NN 및 도메인](03-core-stack-compute-nn-domains.md) — HAL, FlashAttention, 양자화(`TurboQuant` 포함), 자동미분, Vision, Audio, 3D.
- [04 — 모델과 추론 서빙](04-models-and-serving.md) — `PagedKvPool`, `PrefixRadixCache`, `TurboQuant` KV 압축, Multi-LoRA, 분리 서빙.
- [06 — 심층 진단 스위트](06-deep-diagnostics-suite.md) — 기울기 폭발·엔트로피·DType 충돌·기기/OS 폴백 및 JacobianLens.
- [07 — SynOP 중앙 허브 트랜스파일러](07-synop-central-hub-transpiler.md) — PyTorch, HuggingFace, JAX 양방향 변환.
- [08 — 다중 언어 상호운용 및 게임 엔진](08-polyglot-interop-and-engines.md) — C99/C++20, UE5, C#/Unity IL2CPP, Java 23, KMP, Android, iOS.
- [09 — HAL과 하드웨어 추상화 계층](09-what-is-hal-and-hardware-abstraction.md) — 런타임 드라이버 탐색과 백엔드 선택 구조.
