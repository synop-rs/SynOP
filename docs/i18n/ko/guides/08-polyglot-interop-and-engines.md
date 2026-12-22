# 08 — 다중 언어 네이티브 상호운용 및 게임 / 모바일 엔진

:::tldr
- **목표** | 단일 컴파일 네이티브 코어로 6개 호스트 언어와 4개 게임/모바일 엔진에서 SynOP의 순수 Rust 연산, 안전성, 진단, 20종 RL 트레이너, 트랜스파일러를 실행합니다.
- **순서** | 다중 프로그래밍 언어 지원 목표 이해 -> 언어 간 C99 ABI 방화벽 -> `synop-xtask` SSOT 코드 생성 루프 -> 대상 언어·엔진 연동 플레이북 -> 6게이트 다중 언어 CI 스위트 실행.
- **보장** | `Python.h` 0, V8 C++ 헤더 0, `msvcp140` 0, C99 심볼 **1,800개**, 크기 고정 POD **180개**, `dlclose` 안전 1032B TLS `PanicFirewall`을 제공합니다.
:::

> **먼저 알아둘 용어**: **ABI(Application Binary Interface)**는 서로 다른 프로그래밍 언어(Python, TS, C++, C#, Java)가 이미 컴파일된 Rust 라이브러리를 재작성 없이 같은 메모리 규칙으로 호출하기 위한 바이너리 약속입니다. **POD(Plain Old Data)**는 포인터나 숨은 객체 없이 크기가 고정된 단순 구조체입니다. *(쉬운 개념 입문서: [다중 프로그래밍 언어 지원과 언어 간 ABI](../concepts/multi-language-abi.html))*

## 1. 브리지 토폴로지 및 ABI 방화벽

단일 22크레이트 Rust 코어가 3개 네이티브 브리지(`PyO3 0.23`, `Node-API v9`, `cdylib`·`staticlib` 동시 빌드 `libsynop_ffi`)를 통해 지원되는 모든 데스크톱, 서버, 게임, 모바일 런타임으로 확장됩니다.

```mermaid
flowchart TD
    CORE["순수 Rust SynOP 코어<br/>22 크레이트 · 외부 의존성 0"]:::copper

    subgraph BRIDGES["네이티브 브리지 (Python.h / V8 헤더 0)"]
        PYB["PyO3 0.23<br/>Python 확장"]
        NAPIB["Node-API v9<br/>libsynop_node"]
        FFIB["libsynop_ffi (C99 ABI)<br/>1,759 심볼 · 179 POD"]:::safe
    end

    subgraph HOSTS["6개 호스트 언어"]
        PY["Python 3.10+<br/>33 DType · 무의존성"]
        TS["TypeScript / Node 20<br/>Float32Array · using"]
        CPP["C99 &amp; C++20<br/>-fno-exceptions -fno-rtti"]
        CS["C# / .NET 8<br/>netstandard2.1 · P/Invoke"]
        JVM["Java 23 &amp; Kotlin (KMP)<br/>Panama · JNI · cinterop"]
    end

    subgraph ENGINES["4개 게임 및 모바일 엔진"]
        UE5["Unreal Engine 5.3+<br/>SynOP.uplugin · UHT 분리"]
        UNITY["Unity 2022.3+ UPM<br/>Mono + IL2CPP __Internal"]
        ANDROID["Android ART AAR<br/>74 JNI 연산 · DirectBuf"]
        IOS["iOS XCFramework<br/>SynOPFFI.xcframework"]
    end

    CORE --> PYB
    CORE --> NAPIB
    CORE --> FFIB

    PYB --> PY
    NAPIB --> TS
    FFIB --> CPP
    FFIB --> CS
    FFIB --> JVM

    CPP --> UE5
    CS --> UNITY
    JVM --> ANDROID
    JVM --> IOS
```

`crates/synop-ffi`의 모든 C99 진입점은 게임 에디터, JVM, 모바일 샌드박스가 네이티브 경계에서 크래시하지 않도록 세 가지 ABI 계약을 강제합니다.

:::cards
@card [ZERO-PANIC] `PanicFirewall` (`firewall.rs`)
1,759개 C99 심볼 전체가 `ffi_guard(...)`(`std::panic::catch_unwind(AssertUnwindSafe(...))`) 내부에서 실행되며 모든 오류나 패닉을 고정 폭 `SynopStatus`(`uint32_t`: `0..6` 또는 `255`)로 변환합니다.

@card [DLCLOSE-SAFE] 1032B `!needs_drop` TLS `ErrorSlot`
오류 상세는 TLS 소멸자가 없는 `#[repr(C)]` `Copy` 구조체(`code: u32`, `len: u32`, `msg: [u8; 1024]`)에 저장되어 `dlclose`/`FreeLibrary` 기반 UE5 핫리로드와 Unity 에디터 도메인 리로드에서도 안전합니다.

@card [4-LAYER LOCK] 크기 고정 POD 179개
모든 `#[repr(C)]` POD는 Rust(`size_of`), C99/C++20(`SYNOP_STATIC_ASSERT`), C#(`Unsafe.SizeOf`), Java 23 Panama(`MemoryLayout.byteSize`) 4개 계층에서 동시에 컴파일·테스트 검증됩니다.
:::

---

## 2. FFI 호출 및 정리 순서

모든 C99 호출은 스레드 로컬 오류 슬롯을 초기화하고 `extern "C"` 반환 전에 패닉을 포착하며 쌍을 이루는 해제 함수(`synop_string_free` / `*_free`)로 결정론적으로 자원을 정리합니다.

```mermaid
sequenceDiagram
    autonumber
    participant Host as 호스트 런타임
    participant Firewall as PanicFirewall
    participant Core as Rust 코어
    participant TLS as ErrorSlot TLS

    Host->>Firewall: C99 심볼 호출 (libsynop_ffi)
    Firewall->>TLS: 1032B Copy 슬롯 초기화 (!needs_drop)
    Firewall->>Core: NonNull 검사 + catch_unwind
    Core-->>Firewall: Ok(결과) 또는 Err / 포착된 패닉
    Firewall->>TLS: 오류 시 SynopStatus + UTF-8 메시지 저장
    Firewall-->>Host: SynopStatus 반환 (0..6 또는 255)
    Host->>TLS: SYNOP_OK가 아니면 synop_last_error_utf8(&len)
    Host->>Firewall: synop_string_free / *_free (자원 해제)
```

### `synop-xtask` SSOT 코드 생성으로 새 연산자 추가

6개 호스트 언어 전체가 `synop-opschema::CORE_OP_TABLE`과 `SCHEMA_ABI_VERSION`에 고정됩니다. `generated/` 하위 파일은 직접 편집하지 않습니다.

:::steps
#### 1. `synop-opschema` 수정
`crates/synop-opschema/`(`CORE_OP_TABLE`)에 연산자를 한 번만 등록하고 와이어 레이아웃이 바뀌면 `SCHEMA_ABI_VERSION`을 올립니다.

#### 2. `synop-xtask codegen` 실행
6개 언어 스키마 산출물 전체를 원자적으로 재생성합니다.
- `generated/include/synop_abi.h` (C99, C++20, UE5, iOS `cinterop`)
- `generated/python/synop_opschema.py` (Python)
- `generated/ts/synop_opschema.ts` (TypeScript, `ts/src/_opschema_generated.ts`와 동기화)
- `generated/csharp/SynopOpSchema.g.cs` (C# / .NET / Unity UPM)
- `generated/java/SynopOpSchema.java` (Java 23 / Android JNI)
- `generated/kotlin/SynopOpSchema.kt` (Kotlin Multiplatform)

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen
```

#### 3. 엔진 패키지 스테이징 및 `--check` 검증
스테이징 바인딩(`node ts/scripts/stage-native.mjs`, `./scripts/pack_unreal_plugin.sh`, `./scripts/pack_unity_upm.sh`)을 동기화하고 CI 무드리프트 게이트를 실행합니다.

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

#### 4. 6개 언어 동등성 스위트 실행
Rust `synop-ffi`/`synop-translate`, CTest(`-pedantic` + `-fno-exceptions -fno-rtti`), Python `pytest`, Node 20 `npm test`, `dotnet test`, Gradle `:synop-java:test` + `:synop-kmp`를 실행합니다(전체 명령은 상세 참조 확인).
:::

---

## 3. 언어 및 엔진 통합 플레이북

대상 런타임 탭을 선택해 빌드 명령, 메모리·오류 생명주기, 실행 코드, 플랫폼 주의 사항을 확인합니다.

:::tabs group=lang
@tab [py] Python
**전송 계층**: `PyO3 0.23` + `maturin`(`src/python/`, `python/synop/`). 무거운 커널은 GIL을 해제(`py.allow_threads(...)`)하고, `Tensor.tolist()`는 **33개 SynOP DType 전체**를 지원하며, `.venv`는 외부 ML 의존성 없이 SynOP 100%를 실행합니다(`torch` + `transformers` 설치 시 라이브 `verify_pytorch_equivalence` 및 `verify_huggingface_live` 활성화).

```bash
CUDA_VISIBLE_DEVICES= uv run maturin develop --release
```

```python
import synop
from synop import translate as st

t = synop.Tensor.from_f32_finite([1.0, 2.0, 3.0, 4.0], [2, 2])
assert t.tolist() == [[1.0, 2.0], [3.0, 4.0]]  # Supports all 33 SynOP DTypes
dialects = st.supported_dialects()             # Zero external ML deps required
```

- **생명주기 및 오류**: `#[pyclass]`가 Rust 드롭을 Python 객체 소멸에 연결하며 Rust 오류는 `ValueError` / `RuntimeError`로 변환됩니다.
- **주의 사항**: `uv` 관리 `.venv`에 `pip install`을 섞지 않습니다. GPU 작업이 돌고 있을 때는 CPU 테스트에 `CUDA_VISIBLE_DEVICES=` 접두어를 붙입니다.

@tab [ts] TypeScript
**전송 계층**: 순수 C Node-API v9(`crates/synop-node`, `@synop-rs/synop`, V8 C++ 헤더 0). 제로카피 `Float32Array` 버퍼를 입출력하며 모든 핸들에 TC39 `using` / `[Symbol.dispose]()`를 구현합니다.

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-node --release
SYNOP_PROFILE=release node ts/scripts/stage-native.mjs
cd ts && npm run build && npm test
```

```ts
import { Tensor, compute, translate } from "@synop-rs/synop";

{
  using a = Tensor.fromF32Finite(new Float32Array([1, 2, 3, 4]), [2, 2]);
  using b = Tensor.fromF32Finite(new Float32Array([5, 6, 7, 8]), [2, 2]);
  using c = compute.matmul(a, b);
  console.log("matmul:", c.toFloat32Array());
} // Deterministic Rust drop on block exit — zero GC lag

const dialects = translate.SynopTranslateHub.supportedDialects();
```

- **생명주기 및 오류**: `stage-native.mjs`가 `target/<profile>/libsynop_node.{so,dylib,dll}`을 `ts/synop_node.node`로 복사하고 `generated/ts/synop_opschema.ts` -> `ts/src/_opschema_generated.ts`를 동기화합니다. `SynopStatus` 실패는 JS `Error`를 던지며 엄격한 `tsc --noEmit`을 통과합니다.
- **주의 사항**: 해제된 `using` 핸들을 참조하면 즉시 예외가 발생합니다. 릴리스 바이너리는 `SYNOP_PROFILE=release`를 지정합니다(기본값 `debug`).

@tab [cpp] C99 / C++20
**전송 계층**: 순수 C99 `libsynop_ffi` + 헤더 전용 C++20(`cpp/include/synop/`). `gcc -std=c99 -Wall -Wextra -Werror -pedantic`과 `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`를 모두 통과합니다.

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build && ctest --test-dir cpp/build --output-on-failure
```

```cmake
target_include_directories(my_app PRIVATE ${SYNOP_ROOT}/cpp/include ${SYNOP_ROOT}/generated/include)
target_link_libraries(my_app PRIVATE ${SYNOP_ROOT}/target/release/libsynop_ffi.so)
```

```cpp
#include "synop/tensor.hpp"

auto logits = synop::TypedTensor<synop::FiniteState>::from_f32_finite(raw_logits, dims);
auto mask   = synop::TypedTensor<synop::MaskSafeState>::causal_mask_f32(seq_len);
if (!logits || !mask) {
    std::fprintf(stderr, "SynOP error %u: %s\n", logits.error().code, logits.error().message);
}
```

- **생명주기 및 오류**: 8바이트 이동 전용 RAII 핸들(`synop::Tensor`, `synop::translate::OwnedCString`), 고정 288B `synop::ErrorInfo`를 담은 `synop::Expected<T>`, 0바이트 컴파일 타임 `TypedTensor<FiniteState | MaskSafeState | UnverifiedState>`(`sizeof == 8`)를 제공합니다.
- **주의 사항**: 네이티브 C 콜백은 `noexcept`로 표시하고 `SynopStatus` 코드를 반환합니다. C++ 예외를 `libsynop_ffi` 경계 너머로 unwind하지 않습니다.

@tab [ue5] Unreal Engine 5
**전송 계층**: `unreal/Plugins/SynOP/`(UE 5.3+, C++20 `-fno-exceptions -fno-rtti`). 4개 플러그인 헤더 전체가 침습적 Unreal/Windows 매크로 15종(`check`, `verify`, `ensure`, `checkf`, `TEXT`, `PI`, `TRUE`, `FALSE`, `ERROR`, `near`, `far`, `small`, `interface`, `min`, `max`)이 사전 정의된 `cpp/tests/ue5_adapter_test.cpp`를 통과합니다.

```bash
# Validates SynOP.uplugin, builds synop-ffi (release), stages headers + synop_abi.h + native libs
CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh
# Optional flags: --skip-rust | --debug
```

**명확한 UHT 분리**: `SynopVecEnvBridge.h`는 순수 C++20 `ISynopVecEnvHandler` / `FSynopVecEnvBridge`(게임 스레드 동기 실행, 숨겨진 스레드 0)를 제공하고 `SynopVecEnvComponent.h`는 이를 블루프린트 생성 가능한 `UCLASS()`로 감쌉니다.

```cpp
UCLASS(ClassGroup = (SynOP), meta = (BlueprintSpawnableComponent))
class UMyAgentEnvComponent : public USynopVecEnvComponent {
    GENERATED_BODY()
public:
    synop::Expected<void> OnResetEnv(size_t EnvIndex, std::optional<uint64_t> Seed, std::span<float> OutObs) noexcept override {
        std::fill(OutObs.begin(), OutObs.end(), 0.0f);
        return {};
    }
    synop::Expected<synop::rl::EnvStepOutput> OnStepEnv(size_t EnvIndex, std::span<const float> Action, std::span<float> OutObs) noexcept override {
        return synop::rl::EnvStepOutput{/*reward=*/1.0f, /*terminated=*/false, /*truncated=*/false};
    }
};
```

- **설치**: `Source/ThirdParty/SynOPFFI/{Include/synop,GeneratedInclude/synop_abi.h,Lib}`가 채워진 `unreal/Plugins/SynOP/`을 `<Project>/Plugins/SynOP/`에 복사하고 `.uproject`에서 `"SynOP"`을 활성화한 뒤 프로젝트 파일을 재생성합니다.
- **주의 사항**: `*.generated.h`는 항상 마지막 `#include`로 유지하며, PIE 종료 전 `EndPlay()`에서 `Bridge.Shutdown()`을 호출합니다.

@tab [cs] C# / Unity
**전송 계층**: `netstandard2.1`(C# 9.0, Unity 2021.3+ Mono 및 IL2CPP AOT)과 `net8.0`(`csharp/`, `unity/Packages/com.synop.runtime/`) 대상 P/Invoke입니다. `SynopNativeLib.LibName`은 `(UNITY_IOS || UNITY_TVOS || UNITY_VISIONOS || UNITY_WEBGL) && !UNITY_EDITOR`에서 `[DllImport("__Internal")]`(정적 `libsynop_ffi.a`)로, 그 외 환경에서는 `"synop_ffi"`로 자동 전환됩니다.

```bash
# Checks zero .asmdef collisions, builds synop-ffi + SynOP.dll, stages UPM package
CUDA_VISIBLE_DEVICES= ./scripts/pack_unity_upm.sh
# Optional flags: --skip-rust | --skip-dotnet | --debug
```

```csharp
using SynOP.Core;
using SynOP.Rl;
using SynOP.Safety;
using SynOP.Unity;
using Unity.Collections;

public sealed class CartPoleEnv : SynopVecEnvBehaviour {
    protected override SynopUnitResult OnResetEnv(int envIndex, ulong? seed, Span<float> obsOut) {
        obsOut.Clear();
        return SynopUnitResult.Ok();
    }
    protected override SynopResult<EnvStepOutput> OnStepEnv(int envIndex, ReadOnlySpan<float> action, Span<float> nextObsOut) {
        nextObsOut.Clear();
        return SynopResult<EnvStepOutput>.Ok(new EnvStepOutput(reward: 1.0f, terminated: false, truncated: false));
    }
}

// Zero-GC Unity NativeArray<float> round-trip (#if UNITY_5_3_OR_NEWER, Jobs/Burst friendly)
using var obsTensor = SynopUnityExtensions.FromNativeArrayFinite(nativeObs, stackalloc long[] { 1, 8 }).Unwrap();
obsTensor.CopyF32ToNativeArray(nativeOut);
```

- **설치 및 콜백**: Unity Package Manager(**Add package from disk...**)로 `unity/Packages/com.synop.runtime/package.json`을 추가합니다. 정적 `[AOT.MonoPInvokeCallback(typeof(...))]` 트램펄린이 `GCHandle`로 컨텍스트를 고정하고 `drop_fn`에서 해제합니다.
- **주의 사항**: IL2CPP에서는 인스턴스 람다를 네이티브 함수 포인터로 직접 넘길 수 없습니다. `SynOP.dll`과 `.asmdef` 충돌을 피하려면 Unity 스크립트를 `Runtime/Unity/`(`SynOP.Unity.asmdef`)에 유지합니다.

@tab [java] Java 23 FFM
**전송 계층**: JDK 23 Panama FFM(`jvm/synop-java`)이 C JNI 코드 없이 `java.lang.foreign.Linker`, `MethodHandle`, `MemorySegment`로 **1,759개** C99 심볼과 **179개** `StructLayout`을 직접 바인딩합니다.

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
cd jvm && ./gradlew :synop-java:test
```

```java
// 1. Live RL SyncVecEnv with Linker.upcallStub callbacks in owned Arena.ofShared()
try (SyncVecEnv env = SyncVecEnv.create(4, 8, 2, resetFn, stepFn).unwrap()) {
    VecEnvStepResult step = env.step(actions).unwrap();
    System.out.println("rewards=" + step.rewards().length);
}

// 2. Central Hub Transpiler (uses Arena.ofConfined() + synop_string_free in finally)
SynopResult<String> dialects = SynopTranslate.supportedDialectsJson();
if (!dialects.isOk()) {
    throw new IllegalStateException("SynOP FFI error: " + dialects.error().message());
}
```

- **생명주기**: `SyncVecEnv.close()`는 업콜 스텁이 살아 있는 동안 Rust가 `drop_fn`을 호출할 수 있도록 네이티브 Rust 핸들을 **먼저** 해제한 뒤 콜백 `Arena`를 닫습니다.
- **주의 사항**: JDK 23+에서는 `--enable-native-access=ALL-UNNAMED`를 전달하며, 소유 네이티브 핸들을 닫기 전에 공유 콜백 `Arena`를 먼저 닫지 않습니다.

@tab [android] Android AAR
**전송 계층**: Android ART Java 17(Panama FFM 미지원)용 경량 C99 JNI 브리지(`jvm/synop-jni`, `jvm/synop-android`, **74 / 74** JNI 동등성 메서드)입니다. 제로카피 `ByteBuffer.allocateDirect(...).order(ByteOrder.nativeOrder())`(`GetDirectBufferAddress`)와 `SyncVecEnv` 콜백용 `JavaVM` + `GlobalRef`를 사용합니다.

```bash
# Requires: ANDROID_NDK_HOME, rustup targets aarch64-linux-android + x86_64-linux-android, `cargo install cargo-ndk`
./scripts/pack_android_aar.sh          # Builds arm64-v8a + x86_64 (API 26) -> jvm/synop-android/src/main/jniLibs/
cd jvm && ./gradlew :synop-android:assembleRelease
```

```java
SynopEnvCallback cb = new SynopEnvCallback() {
    @Override public int onReset(int envIdx, boolean hasSeed, long seed, float[] outObs) {
        java.util.Arrays.fill(outObs, 0.0f);
        return SynopJniBridge.SYNOP_OK;
    }
    @Override public int onStep(int envIdx, float[] action, float[] outObs, float[] outRewardAndFlags) {
        outRewardAndFlags[OUT_REWARD_INDEX] = 1.0f;
        outRewardAndFlags[OUT_TERMINATED_INDEX] = 0.0f;
        outRewardAndFlags[OUT_TRUNCATED_INDEX] = 0.0f;
        return SynopJniBridge.SYNOP_OK;
    }
};
```

- **주의 사항**: 힙 기반 `ByteBuffer.allocate(...)`는 직접 주소 추출에 실패하므로 반드시 `allocateDirect(...)`를 사용합니다. 기기 테스트 반복 속도를 높이려면 `pack_android_aar.sh`에 `--arm64-only`를 전달하고 `Activity.onDestroy`에서 `SyncVecEnv`를 닫습니다.

@tab [kmp] KMP / iOS
**전송 계층**: `jvm/synop-kmp`의 `commonMain` `expect`/`actual`을 `jvmMain`(`:synop-java` Panama FFM), `androidMain`(`:synop-jni` + 순수 Kotlin `SynopTranslateKmp` 레이아웃/등가성 커널), `iosMain`(`libsynop_ffi.a` + 18개 ISO C99 헤더 `cpp/include/synop/synop_c*.h` 기반 Kotlin/Native `cinterop`)으로 구현합니다.

```bash
# Requires: macOS Xcode (`xcodebuild`), rustup targets aarch64-apple-ios & aarch64-apple-ios-sim
./scripts/pack_ios_xcframework.sh
# Outputs: ios/build/SynOPFFI.xcframework (device arm64 + simulator arm64 + ios/module.modulemap)
```

```kotlin
// Shared commonMain code — compiles identically for JVM, Android, and iOS
val receipt = SynopTranslateKmp.transpileHfConfig(configJson, targetDialect = "pytorch")
val transposed = SynopTranslateKmp.transpose2dF32(weights, rows = 32, cols = 16)
```

- **주의 사항**: `xcodebuild -create-xcframework`는 macOS에서만 실행됩니다(Linux CI는 `jvmMain`과 `androidMain`을 `kotlinc -Werror`로 컴파일). `iosMain` C 콜백에 전달하는 Kotlin 객체는 `kotlinx.cinterop.StableRef.create(obj)`로 감싸고 `drop_fn`에서 해제합니다.
:::

---

## 4. 상세 참조

:::details 전체 6개 언어 및 4개 엔진 동등성 매트릭스 (1,759 심볼, 179 POD)
| 언어 / 플랫폼 | 바인딩 크레이트 / 디렉터리 | ABI / 전송 계층 | 심볼 / POD | 라이브 RL 트레이너 | 진단 및 트랜스파일러 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Rust** | `synop` + 21개 크레이트 | 직접 Rust API | 네이티브 22크레이트 API | 20 / 20 | 전체 |
| **Python** | `src/python/` + `python/synop/` | `PyO3 0.23` + `maturin` | 18크레이트 전체 + `translate` | 20 / 20 | 전체 + Jupyter HTML + AST 리라이터 |
| **TypeScript / JS** | `crates/synop-node` + `ts/` | 순수 C Node-API v9 (`napi-rs`) | 18크레이트 전체 + `Symbol.dispose` | 20 / 20 | 전체 (Translate N-API 22연산) |
| **C99 및 C++20** | `crates/synop-ffi` + `cpp/` | 순수 C99 `libsynop_ffi` | **1,759 / 1,759** · **179 / 179** POD | 20 / 20 | 전체 (Translate C99 20연산) |
| **Unreal Engine 5.3+** | `unreal/Plugins/SynOP/` | C++20 `-fno-exceptions -fno-rtti` + UHT 분리 | **1,759 / 1,759** + `USynopVecEnvComponent` | 20 / 20 | 전체 |
| **C# / .NET / Unity** | `csharp/` + `unity/Packages/com.synop.runtime/` | P/Invoke (`netstandard2.1` + `net8.0`, IL2CPP `__Internal`) | **1,759 / 1,759** · **179 / 179** `Unsafe.SizeOf` | 20 / 20 | 전체 (`SynopTranslationHub`) |
| **Java 23 (데스크톱/서버)** | `jvm/synop-java` | JDK 23 Panama FFM (`MethodHandle` + `Linker.upcallStub`) | **1,759 / 1,759** · **179 / 179** `StructLayout` | 20 / 20 | 전체 (`SynopTranslate`) |
| **Android (Java 17 / Kotlin)** | `jvm/synop-jni` + `jvm/synop-android` | C99 JNI + `DirectByteBuffer` + `JavaVM` `GlobalRef` | **74 / 74** JNI 동등성 + AAR | `SyncVecEnv` 라이브 브리지 | 코어 + KMP 폴백 |
| **Kotlin Multiplatform 및 iOS** | `jvm/synop-kmp` + `ios/` | KMP `commonMain`/`jvmMain`/`androidMain`/`iosMain` + `cinterop` | 통합 KMP API + `SynOPFFI.xcframework` | 통합 KMP API | 전체 (`SynopTranslateKmp`) |
:::

:::details 4계층 POD 검증 및 메모리 소유권 계약
### `SynopStatus` 코드 및 오류 조회 심볼

스레드 로컬 조회 심볼: `SynopStatus synop_last_error_code(void)`, `const char* synop_last_error_utf8(size_t* out_len)`(해당 스레드에서 다음 오류가 발생하기 전까지 유효한 NUL 종료 UTF-8), `void synop_clear_last_error(void)`.

| `SynopStatus` 상수 | 코드 | 발생 조건 | 권장 호스트 조치 |
| :--- | :-: | :--- | :--- |
| `SYNOP_OK` | `0` | 호출 성공 | 출력 버퍼 및 핸들을 안전하게 읽기 |
| `SYNOP_ERR_NULL_POINTER` | `1` | 필수 포인터 또는 비어 있지 않은 슬라이스에 `NULL` 전달 | 호출 측 마샬링 및 버퍼 할당 수정 |
| `SYNOP_ERR_INVALID_ARG` | `2` | 잘못된 형상, 랭크, 방언 이름, 손상된 JSON | `synop_last_error_utf8`을 사용자에게 노출 |
| `SYNOP_ERR_NON_FINITE` | `3` | 유한 입력 또는 수식 경계에서 `NaN` 또는 `+/-Inf` 거부 | 상위 입력 점검 또는 `MaskSafe` 입력 사용 |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4` | 도메인 스칼라 위반 (`PositiveF32`, `UnitIntervalF32`, `LogProbF32`) | FFI 호출 전 하이퍼파라미터 클램핑·검증 |
| `SYNOP_ERR_COMPUTE` | `5` | 커널 또는 HAL 실행 오류 | `synop_numeric_status_snapshot` 및 오류 메시지 확인 |
| `SYNOP_ERR_RL` | `6` | RL 트레이너, 롤아웃 버퍼, 환경 콜백 실패 | 콜백 반환 코드 및 환경 차원 확인 |
| `SYNOP_ERR_PANIC` | `255` | `PanicFirewall` 경계에서 포착된 Rust 패닉 | 버그 리포트 기록; 호스트 프로세스 생존 유지 |

### 4계층 POD 크기 고정 (179개 구조체)

| 검증 계층 | 정확한 메커니즘 | 대표 고정 POD 크기 |
| :--- | :--- | :--- |
| **Rust (`crates/synop-ffi`)** | `const _: () = assert!(core::mem::size_of::<T>() == N);` | `SynopNumericStatusInfo` = `12B` · `ErrorSlot` = `1032B` |
| **C99 / C++20 (`cpp/include/synop/`)** | `SYNOP_STATIC_ASSERT(sizeof(T) == N, ...)` | `SynopHubCertSummary` = `32B` · `SynopGrpoLossResult` = `40B` |
| **C# / Unity (`csharp/SynOP.Tests/`)** | `Unsafe.SizeOf<T>()` 단언 (`netstandard2.1` + `net8.0`) | `SynopEquivalenceReport` = `48B` (179개 POD 전체) |
| **Java 23 Panama (`jvm/synop-java/`)** | `MemoryLayout.byteSize()` 단언 | 179개 `StructLayout` 전체 C99 헤더 대조 검증 |

### 소유권 규칙 및 최소 C99 예제

- **물리 NULL 거부**: 모든 포인터는 `NonNull::new`를 거치며 `NULL`은 `SYNOP_ERR_NULL_POINTER`를 반환합니다.
- **Rust 소유 UTF-8 문자열**: 모든 `char** out_*` 할당은 호스트 `free()`가 아니라 `synop_string_free(char* ptr)`로 해제합니다.
- **불투명 8바이트 핸들**: `SynopTensorHandle*`, `SynopSyncVecEnvHandle*`, 트레이너 핸들, 진단 모니터는 쌍을 이루는 `*_free`로 해제합니다(`NULL` 전달은 안전한 no-op).

```c
#include <stdio.h>
#include "synop/synop_c.h"
#include "synop/synop_c_translate.h"

int main(void) {
    char* dialects_json = NULL;
    SynopStatus st = synop_translate_supported_dialects_json(&dialects_json);
    if (st != SYNOP_OK) {
        size_t err_len = 0;
        const char* msg = synop_last_error_utf8(&err_len);
        fprintf(stderr, "SynOP error %u: %.*s\n", st, (int)err_len, msg);
        return 1;
    }
    printf("Dialects: %s\n", dialects_json);
    synop_string_free(dialects_json);
    return 0;
}
```
:::

:::details 전체 다중 언어 CI 검증 명령
릴리스를 자르거나 C99 심볼·POD를 변경하기 전에 6개 게이트를 로컬에서 모두 실행합니다(GPU 작업이 활성 상태이면 `CUDA_VISIBLE_DEVICES=`를 유지).

```bash
# 1. SSOT schema drift gate & Rust core + FFI crates
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-ffi -p synop-translate

# 2. C99 (-pedantic) & C++20 (-fno-exceptions -fno-rtti) + UE5 macro-pollution tests
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build
ctest --test-dir cpp/build --output-on-failure

# 3. Python (zero-dep .venv)
CUDA_VISIBLE_DEVICES= uv run pytest

# 4. TypeScript (Node-API v9 + strict tsc)
CUDA_VISIBLE_DEVICES= cargo build -p synop-node --release
SYNOP_PROFILE=release node ts/scripts/stage-native.mjs
(cd ts && npm run build && npm test)

# 5. C# / .NET / Unity (netstandard2.1 + net8.0 + Unsafe.SizeOf POD checks)
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln -c Release

# 6. Java 23 Panama FFM + Kotlin Multiplatform (jvmMain + androidMain -Werror)
(cd jvm && ./gradlew :synop-java:test :synop-kmp:jvmTest :synop-kmp:compileDebugKotlinAndroid)
```
:::
