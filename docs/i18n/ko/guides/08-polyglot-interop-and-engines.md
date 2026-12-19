# 08 — 폴리글롯 네이티브 상호운용성 및 게임·모바일 엔진

SynOP은 순수 Rust 기반의 연산, 수치 안전성, 진단, RL, 센트럴 허브 트랜스파일러 코어를 단 하나의 컴파일된 네이티브 엔진에서 **6개 호스트 언어**와 **4개 게임·모바일 배포 플랫폼**으로 노출합니다. **`Python.h` 제로**, **V8 C++ 헤더 제로**, **`msvcp140` 런타임 의존성 제로**, 그리고 **100% 심볼 및 POD 레이아웃 동등성**을 달성합니다.

이 매뉴얼은 SynOP의 심장부인 C99 ABI 방화벽을 살펴본 뒤, 지원하는 모든 언어와 엔진별 빌드, 메모리 수명주기, 오류 처리, 콜백, 패키징 및 문제 해결 절차를 단계별로 안내합니다.

---

## 1. 완전한 6개 언어 + 4개 엔진 동등성 매트릭스

| 언어 / 플랫폼 | 바인딩 크레이트 / 디렉터리 | ABI / 전송 계층 | 심볼 / POD | 라이브 RL 트레이너 | 진단 및 트랜스파일 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Rust** | `synop` + 21개 크레이트 | 직접 Rust API | 네이티브 22개 크레이트 API | 20 / 20 | 전체 지원 |
| **Python** | `src/python/` + `python/synop/` | `PyO3 0.23` + `maturin` | 전체 18개 크레이트 + `translate` | 20 / 20 | 전체 + Jupyter HTML + AST 재작성기 |
| **TypeScript / JS** | `crates/synop-node` + `ts/` | 순수 C Node-API v9 (`napi-rs`) | 전체 18개 크레이트 + `Symbol.dispose` | 20 / 20 | 전체 (Translate N-API 연산 22개) |
| **C99 & C++20** | `crates/synop-ffi` + `cpp/` | 순수 C99 `libsynop_ffi` | **1,759 / 1,759** · **179 / 179** POD | 20 / 20 | 전체 (Translate C99 연산 20개) |
| **Unreal Engine 5.3+** | `unreal/Plugins/SynOP/` | C++20 `-fno-exceptions -fno-rtti` + UHT 분리 | **1,759 / 1,759** + `USynopVecEnvComponent` | 20 / 20 | 전체 지원 |
| **C# / .NET / Unity** | `csharp/` + `unity/Packages/com.synop.runtime/` | P/Invoke (`netstandard2.1` + `net8.0`, IL2CPP `__Internal`) | **1,759 / 1,759** · **179 / 179** `Unsafe.SizeOf` | 20 / 20 | 전체 (`SynopTranslationHub`) |
| **Java 23 (데스크톱/서버)** | `jvm/synop-java` | JDK 23 Panama FFM (`MethodHandle` + `Linker.upcallStub`) | **1,759 / 1,759** · **179 / 179** `StructLayout` | 20 / 20 | 전체 (`SynopTranslate`) |
| **Android (Java 17 / Kotlin)** | `jvm/synop-jni` + `jvm/synop-android` | C99 JNI + `DirectByteBuffer` + `JavaVM` `GlobalRef` | **74 / 74** JNI 동등성 + AAR | `SyncVecEnv` 라이브 브리지 | 코어 + KMP 폴백 |
| **Kotlin Multiplatform 및 iOS** | `jvm/synop-kmp` + `ios/` | KMP `commonMain`/`jvmMain`/`androidMain`/`iosMain` + `cinterop` | 통합 KMP API + `SynOPFFI.xcframework` | 통합 KMP API | 전체 (`SynopTranslateKmp`) |

```mermaid
flowchart LR
    CORE["순수 Rust SynOP 코어 (22개 크레이트)"] --> PY["PyO3 0.23<br/>Python (.venv / torch)"]
    CORE --> NAPI["Node-API v9<br/>TypeScript (@synop-rs/synop)"]
    CORE --> FFI["순수 C99 ABI 방화벽<br/>libsynop_ffi (cdylib + staticlib)<br/>1,759 심볼 · 179 POD"]

    FFI --> CPP["C99 & C++20<br/>(-fno-exceptions -fno-rtti)"]
    CPP --> UE5["Unreal Engine 5.3+<br/>SynOP.uplugin"]
    FFI --> CS["C# / .NET 8 & netstandard2.1<br/>Unity UPM (Mono + IL2CPP)"]
    FFI --> JAVA["Java 23 Panama FFM<br/>(jvm/synop-java)"]
    FFI --> JNI["Android ART JNI + AAR<br/>(jvm/synop-jni / synop-android)"]
    FFI --> IOS["iOS XCFramework<br/>(cinterop + libsynop_ffi.a)"]
    JAVA & JNI & IOS --> KMP["Kotlin Multiplatform<br/>(jvm/synop-kmp commonMain)"]
```

---

## 2. 순수 C99 ABI 방화벽 심층 분석 (`crates/synop-ffi`)

`libsynop_ffi`(`cdylib`와 `staticlib`으로 동시 빌드됨)는 C99, C++20, Unreal Engine 5, C#/.NET, Unity IL2CPP, Java 23 Panama FFM, Android JNI, iOS `cinterop` 전체를 뒷받침하는 단일 네이티브 바이너리입니다. 타협 없는 세 가지 엔지니어링 보장이 게임 엔진, JVM 및 모바일 샌드박스 내부에서의 안전성을 담보합니다.

### 2.1 `PanicFirewall` 및 `dlclose` 안전 TLS 오류 슬롯 (`crates/synop-ffi/src/firewall.rs`)

Rust 패닉이 `extern "C"` 경계를 넘어 언와인딩되면 즉시 미정의 동작(UB)이 됩니다. 노출된 **1,759**개 C 심볼은 단 하나도 예외 없이 `ffi_guard(...)` 안에서 실행됩니다.

1. **초기화 및 포획**: 호출 스레드의 오류 슬롯을 비운 뒤 `std::panic::catch_unwind(AssertUnwindSafe(...))` 내부에서 FFI 본문을 실행합니다.
2. **고정 폭 `SynopStatus` (`uint32_t`)**: `Ok(())`, 도메인 오류, NULL 포인터, 비유한 부동소수점, 포획된 패닉을 결정론적 상태 코드로 매핑합니다.
   - `SYNOP_OK = 0` · `SYNOP_ERR_NULL_POINTER = 1` · `SYNOP_ERR_INVALID_ARG = 2` · `SYNOP_ERR_NON_FINITE = 3` · `SYNOP_ERR_OUT_OF_DOMAIN = 4` · `SYNOP_ERR_COMPUTE = 5` · `SYNOP_ERR_RL = 6` · `SYNOP_ERR_PANIC = 255`.
3. **1032바이트 `dlclose` 안전 `Copy` TLS 버퍼**: 오류 컨텍스트는 `#[repr(C)]` `Copy` 구조체(`!needs_drop`, 컴파일 타임 단언 `size_of::<ErrorSlot>() == 1032`: `code: u32`, `len: u32`, `msg: [u8; 1024]`)에 저장됩니다. 워커 스레드 종료 시 TLS 소멸자가 전혀 실행되지 않으므로, Unreal Editor 핫 리로드나 Unity Editor 도메인 리로드처럼 `dlclose`/`FreeLibrary`로 `libsynop_ffi.so`를 동적 언로드해도 세그폴트가 절대 발생하지 않습니다.
4. **C99 오류 조회 심볼**:
   - `SynopStatus synop_last_error_code(void)` — 현재 스레드의 마지막 상태 코드를 반환합니다.
   - `const char* synop_last_error_utf8(size_t* out_len)` — 해당 스레드에서 다음 FFI 오류가 발생하기 전까지 유효한 NUL 종단 UTF-8 진단 메시지 포인터를 반환합니다(고수준 바인딩은 이를 `.message` / `ErrorInfo`로 노출합니다).
   - `void synop_clear_last_error(void)` — 호출 스레드의 오류 슬롯을 비웁니다.

| `SynopStatus` 상수 | 코드 | 발생 조건 | 권장 호스트 조치 |
| :--- | :-: | :--- | :--- |
| `SYNOP_OK` | `0` | 호출 성공 | 출력 버퍼 / 핸들을 안전하게 읽기 |
| `SYNOP_ERR_NULL_POINTER` | `1` | 필수 포인터 또는 비어 있지 않은 슬라이스에 `NULL` 전달 | 호출자 마샬링 / 버퍼 할당 수정 |
| `SYNOP_ERR_INVALID_ARG` | `2` | 잘못된 형상, 랭크, 방언 이름 또는 손상된 JSON | `synop_last_error_utf8`을 사용자에게 표시 |
| `SYNOP_ERR_NON_FINITE` | `3` | 유한 입력 / 수학 경계에서 `NaN` 또는 `±Inf` 거부됨 | 상위 입력 점검 또는 `MaskSafe` 입력 사용 |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4` | 도메인 스칼라 위반 (`PositiveF32`, `UnitIntervalF32`, `LogProbF32`) | FFI 호출 전 하이퍼파라미터 클램핑/검증 |
| `SYNOP_ERR_COMPUTE` | `5` | 커널 또는 HAL 실행 오류 | `synop_numeric_status_snapshot` 및 오류 텍스트 점검 |
| `SYNOP_ERR_RL` | `6` | RL 트레이너, 롤아웃 버퍼 또는 환경 콜백 실패 | 콜백 반환 코드 및 환경 차원 점검 |
| `SYNOP_ERR_PANIC` | `255` | `PanicFirewall` 경계에서 Rust 패닉 포획됨 | 버그 리포트 기록; 호스트 프로세스는 안전하게 생존 |

### 2.2 4계층 POD 레이아웃 검증

**179**개의 `#[repr(C)]` POD 구조체 전체가 네 개 언어에서 동시에 크기가 잠겨 있으므로 필드나 정렬이 조금이라도 어긋나면 컴파일/테스트 시점에 즉시 실패합니다.

| 검증 계층 | 정확한 메커니즘 | 고정된 주요 POD 크기 예시 |
| :--- | :--- | :--- |
| **Rust (`crates/synop-ffi`)** | `const _: () = assert!(core::mem::size_of::<T>() == N);` | `SynopNumericStatusInfo` = `12B` · `ErrorSlot` = `1032B` |
| **C99 / C++20 (`cpp/include/synop/`)** | `SYNOP_STATIC_ASSERT(sizeof(T) == N, ...)` | `SynopHubCertSummary` = `32B` · `SynopGrpoLossResult` = `40B` |
| **C# / Unity (`csharp/SynOP.Tests/`)** | `Unsafe.SizeOf<T>()` 단언 (`netstandard2.1` + `net8.0`) | `SynopEquivalenceReport` = `48B` (179개 POD 전체) |
| **Java 23 Panama (`jvm/synop-java/`)** | `MemoryLayout.byteSize()` 단언 | C99 헤더 대비 179개 `StructLayout` 전체 검증 |

### 2.3 메모리 소유권 및 결정론적 해제 계약

- **물리적 NULL 거부**: 모든 포인터 파라미터는 역참조 전에 `NonNull::new`를 통과하며, `NULL`이면 깔끔하게 `SYNOP_ERR_NULL_POINTER`를 반환합니다.
- **Rust 소유 UTF-8 문자열**: Rust가 할당한 모든 `char** out_*` 문자열은 호스트 `free()`가 아니라 **반드시** `synop_string_free(char* ptr)`로 해제해야 합니다.
- **불투명 8바이트 핸들**: 모든 불투명 핸들(`SynopTensorHandle*`, `SynopSyncVecEnvHandle*`, 트레이너 핸들, 진단 모니터)은 짝을 이루는 `*_free` 함수로 해제합니다(`NULL` 전달 시 안전한 no-op).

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
    synop_string_free(dialects_json); /* Always release Rust heap strings via synop_string_free */
    return 0;
}
```

---

## 3. 언어 및 게임·모바일 엔진별 단계별 가이드

### 3.1 Python (`PyO3 0.23` + `maturin`)

- **빌드 및 설치**:
  ```bash
  CUDA_VISIBLE_DEVICES= uv run maturin develop --release
  ```
- **GIL 관리 및 33-DType 상호운용**: 연산 집약적인 Rust 진입점은 Python GIL을 해제(`py.allow_threads(...)`)하므로 멀티스레드 Python 워커가 멀티코어로 확장됩니다. `Tensor.tolist()`와 버퍼 입력은 엄격한 유한성 검증과 함께 **33종 SynOP DType 전체**(`F32`, `F64`, `F16`, `BF16`, `FP8`, 정수, 양자화 포맷)를 지원합니다.
- **무의존성 코어 vs 라이브 ML 통합**:
  - 무의존성 `.venv`는 `torch`나 `transformers` 없이도 **SynOP 기능 100%** — 코어 연산, 진단, 20개 RL 트레이너 전체, `synop.translate` 표준 허브, `HubOracle`, `SourceRewriter` — 를 모두 실행합니다.
  - `torch`와 `transformers`를 설치하면 라이브 `verify_pytorch_equivalence` 및 `verify_huggingface_live` 동치성 게이트가 활성화됩니다.
  ```python
  import synop
  from synop import translate as st

  t = synop.Tensor.from_f32_finite([1.0, 2.0, 3.0, 4.0], [2, 2])
  assert t.tolist() == [[1.0, 2.0], [3.0, 4.0]]  # Supports all 33 SynOP DTypes
  dialects = st.supported_dialects()             # Zero external ML deps required
  ```
- **메모리 및 오류 수명주기**: PyO3 `#[pyclass]` 래퍼는 네이티브 Rust `Arc`/박스 해제를 Python 객체 소멸에 연결하며, Rust 오류는 원시 세그폴트 없이 타입 지정 Python 예외(`ValueError`, `RuntimeError`)로 매핑됩니다.
- **자주 겪는 주의사항**:
  - `uv` 관리 환경에 `pip install`을 섞지 마십시오. 항상 `uv run maturin develop`을 사용합니다.
  - 같은 머신에서 GPU 학습 작업이 돌고 있을 때는 CPU 테스트 명령 앞에 `CUDA_VISIBLE_DEVICES=`를 붙입니다.

### 3.2 TypeScript / JavaScript (`@synop-rs/synop`, Node-API v9)

- **빌드 및 네이티브 스테이징**:
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-node --release
  SYNOP_PROFILE=release node ts/scripts/stage-native.mjs
  cd ts && npm run build && npm test
  ```
  `ts/scripts/stage-native.mjs`는 `target/<profile>/libsynop_node.{so,dylib,dll}`을 `ts/synop_node.node`로 복사하고 `generated/ts/synop_opschema.ts`를 `ts/src/_opschema_generated.ts`로 동기화합니다.
- **제로 카피 `Float32Array` 및 TC39 `using` / `Symbol.dispose`**: 수치 API는 Node-API v9 타입 배열 버퍼 위에서 `Float32Array`를 직접 입출력합니다(V8 C++ 헤더 결합 제로). 모든 네이티브 핸들(`Tensor`, 진단 모니터, RL 트레이너)은 결정론적 오프힙 해제를 위해 `[Symbol.dispose]()`를 구현합니다.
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
- **오류 처리 및 타이핑**: 모든 `SynopStatus` 실패는 Rust 진단 메시지를 담은 표준 JS `Error` 객체를 던지며, 패키지 전체가 엄격한 `tsc --noEmit`을 통과합니다.
- **자주 겪는 주의사항**:
  - 블록을 벗어난 뒤(또는 `.dispose()` 호출 후) `using` 핸들을 참조하지 마십시오. SynOP은 use-after-free를 방어하며 즉시 예외를 던집니다.
  - 릴리스 바이너리를 스테이징할 때는 `stage-native.mjs`에 `SYNOP_PROFILE=release`를 전달하십시오(기본값은 `debug`입니다).

### 3.3 C99 & C++20 (`cpp/include/synop/`)

- **빌드 및 CMake 통합**:
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
  cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
  cmake --build cpp/build && ctest --test-dir cpp/build --output-on-failure
  ```
  임의의 CMake 프로젝트 통합 방법:
  ```cmake
  target_include_directories(my_app PRIVATE ${SYNOP_ROOT}/cpp/include ${SYNOP_ROOT}/generated/include)
  target_link_libraries(my_app PRIVATE ${SYNOP_ROOT}/target/release/libsynop_ffi.so)
  ```
- **`-fno-exceptions -fno-rtti` RAII, `Expected<T>` 및 0바이트 `TypedTensor`**:
  - 모든 C99 헤더는 `gcc -std=c99 -Wall -Wextra -Werror -pedantic`을 통과하며, 모든 C++20 헤더는 `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`를 통과합니다.
  - 모든 핸들(`synop::Tensor`, `synop::translate::OwnedCString`)은 8바이트 이동 전용(move-only) RAII 래퍼입니다.
  - 실패 가능한 함수는 `synop::Expected<T>`(값 `T` 또는 `synop_last_error_utf8`로 채워진 고정 288바이트 `synop::ErrorInfo`)를 반환합니다.
  - `synop::TypedTensor<FiniteState | MaskSafeState | UnverifiedState>`는 **런타임 오버헤드 0바이트**(`sizeof(TypedTensor<S>) == 8`)로 컴파일 타임에 수치 안전성을 인코딩합니다.
  ```cpp
  #include "synop/tensor.hpp"

  auto logits = synop::TypedTensor<synop::FiniteState>::from_f32_finite(raw_logits, dims);
  auto mask   = synop::TypedTensor<synop::MaskSafeState>::causal_mask_f32(seq_len);
  if (!logits || !mask) {
      std::fprintf(stderr, "SynOP error %u: %s\n", logits.error().code, logits.error().message);
  }
  ```
- **자주 겪는 주의사항**: `libsynop_ffi`에 전달한 C 콜백 바깥으로 C++ 예외가 언와인딩되지 않도록 절대 금지하십시오. 콜백은 `noexcept`로 표시하고 `SynopStatus` 오류 코드를 반환해야 합니다.

### 3.4 Unreal Engine 5.3+ (`unreal/Plugins/SynOP/`)

- **매크로 위생(Macro Hygiene)**: Unreal의 `CoreMinimal.h`와 `Windows.h`는 악명 높은 침습적 매크로 15개(`check`, `verify`, `ensure`, `checkf`, `TEXT`, `PI`, `TRUE`, `FALSE`, `ERROR`, `near`, `far`, `small`, `interface`, `min`, `max`)를 정의합니다. `cpp/tests/ue5_adapter_test.cpp`는 이 15개 매크로 전부를 헤더 포함 전에 미리 정의한 상태에서 4개 UE5 플러그인 헤더 전체를 컴파일하고 실행 검증합니다.
- **깔끔한 UHT 분리 (`Source/SynOPRuntime/Public/`)**:
  - `SynopVecEnvBridge.h`: 순수 C++20 `synop::unreal::ISynopVecEnvHandler` 및 `FSynopVecEnvBridge`(Unreal Header Tool 없이 독립 컴파일 가능하며, 숨겨진 스레드 없이 게임/시뮬레이션 스레드에서 동기적으로 콜백을 실행합니다).
  - `SynopVecEnvComponent.h`: Blueprint/C++ 액터에 바로 부착 가능한 최상위 `UCLASS()` `USynopVecEnvComponent : public UActorComponent, public synop::unreal::ISynopVecEnvHandler`:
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
          // Step Unreal simulation on game thread and fill OutObs + reward/terminated/truncated
          return synop::rl::EnvStepOutput{/*reward=*/1.0f, /*terminated=*/false, /*truncated=*/false};
      }
  };
  ```
- **패키징 및 설치**:
  ```bash
  # Validates SynOP.uplugin, builds synop-ffi (release), stages C/C++20 headers + synop_abi.h + native libs
  CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh
  # Optional flags: --skip-rust (re-stage existing libs) | --debug (stage target/debug)
  ```
  이 스크립트는 `unreal/Plugins/SynOP/Source/ThirdParty/SynOPFFI/`(`Include/synop/`, `GeneratedInclude/synop_abi.h`, `Lib/`)를 채웁니다. `unreal/Plugins/SynOP/`을 `<YourUE5Project>/Plugins/SynOP/`에 복사하고 `.uproject`에서 `"SynOP"`을 활성화한 뒤 Visual Studio / Rider / Xcode 프로젝트 파일을 재생성합니다.
- **자주 겪는 주의사항**: UHT 헤더에서 `*.generated.h`를 항상 마지막 `#include`로 유지하고, PIE(Play-In-Editor) 종료 전에 `EndPlay()`가 `Bridge.Shutdown()`을 호출하도록 합니다.

### 3.5 C# / .NET (`netstandard2.1` + `net8.0`) 및 Unity UPM (`com.synop.runtime`)

- **이중 타깃 및 IL2CPP AOT 링크**:
  - `netstandard2.1`(C# 9.0, Unity 2021.3+ Mono 및 IL2CPP AOT)과 `.NET 8.0` 양쪽 모두에서 깔끔하게 컴파일됩니다.
  - `SynopNativeLib.LibName`은 `(UNITY_IOS || UNITY_TVOS || UNITY_VISIONOS || UNITY_WEBGL) && !UNITY_EDITOR` 환경에서 자동으로 `[DllImport("__Internal")]`을 선택해 `libsynop_ffi.a`를 IL2CPP 빌드에 정적 링크하며, 그 외 모든 환경에서는 `"synop_ffi"`를 사용합니다.
- **IL2CPP 안전 콜백 및 제로 GC `Span<float>` / `NativeArray<float>`**:
  - 모든 RL/진단 콜백은 `GCHandle` 컨텍스트 고정과 짝을 이룬 정적 `[AOT.MonoPInvokeCallback(typeof(...))]` 트램펄린을 통해 라우팅됩니다(런타임 JIT 방출 제로, `drop_fn` 내부에서 `GCHandle.Free()` 자동 실행).
  - 즉석 Unity RL 환경에는 `SynopVecEnvBehaviour`(`Runtime/Unity/SynopVecEnvBehaviour.cs`)를 상속하고, 제로 GC Burst/Jobs `NativeArray<float>` 전송에는 `SynopUnityExtensions`(`#if UNITY_5_3_OR_NEWER`)를 사용합니다.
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

  // Zero-GC Unity NativeArray<float> round-trip (Unity Jobs / Burst friendly)
  using var obsTensor = SynopUnityExtensions.FromNativeArrayFinite(nativeObs, stackalloc long[] { 1, 8 }).Unwrap();
  obsTensor.CopyF32ToNativeArray(nativeOut);
  ```
- **패키징 및 Unity 설치**:
  ```bash
  # Checks zero .asmdef same-directory collisions, builds synop-ffi + SynOP.dll, stages into UPM
  CUDA_VISIBLE_DEVICES= ./scripts/pack_unity_upm.sh
  # Optional flags: --skip-rust | --skip-dotnet | --debug
  ```
  Unity Package Manager에서 **Add package from disk…**를 클릭하고 `unity/Packages/com.synop.runtime/package.json`을 선택합니다.
- **자주 겪는 주의사항**: IL2CPP 아래에서는 인스턴스 람다를 네이티브 함수 포인터로 직접 전달하지 마십시오. 또한 `SynOP.dll`과의 `.asmdef` 충돌을 막기 위해 Unity 전용 스크립트는 `Runtime/Unity/`(`SynOP.Unity.asmdef` 포함) 안에 유지하십시오.

### 3.6 Java 23 Panama FFM (`jvm/synop-java`)

- **빌드 및 테스트**:
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
  cd jvm && ./gradlew :synop-java:test
  ```
- **제로 JNI 아키텍처 및 결정론적 수명주기**:
  - C JNI 보일러플레이트 없이 `java.lang.foreign.Linker`, `MethodHandle`, `MemorySegment`를 통해 **1,759**개 C99 심볼과 **179**개 `StructLayout` 전체를 직접 바인딩합니다.
  - 단기 호출은 `try (Arena arena = Arena.ofConfined())` 안에서 할당하고 `finally` 블록에서 `synop_string_free`로 Rust 힙 문자열을 해제합니다.
  - `SyncVecEnv`는 자체 소유 `Arena.ofShared()` 안에 `Linker.upcallStub` 콜백을 고정합니다. `close()` 시 **먼저 네이티브 Rust 핸들을 해제하여**(업콜 스텁이 아직 유효할 때 Rust가 `drop_fn`을 호출하도록) **그다음에** 콜백 `Arena`를 닫습니다.
  ```java
  // 1. Live RL SyncVecEnv with Linker.upcallStub callbacks
  try (SyncVecEnv env = SyncVecEnv.create(4, 8, 2, resetFn, stepFn).unwrap()) {
      VecEnvStepResult step = env.step(actions).unwrap();
      System.out.println("rewards=" + step.rewards().length);
  }

  // 2. Central Hub Transpiler (uses Arena.ofConfined() + synop_string_free internally)
  SynopResult<String> dialects = SynopTranslate.supportedDialectsJson();
  if (!dialects.isOk()) {
      throw new IllegalStateException("SynOP FFI error: " + dialects.error().message());
  }
  ```
- **자주 겪는 주의사항**: JDK 23+에서는 `--enable-native-access=ALL-UNNAMED`를 전달하고, 소유 네이티브 핸들을 닫기 전에 공유 콜백 `Arena`를 먼저 닫지 마십시오.

### 3.7 Android ART JNI 및 AAR (`jvm/synop-jni`, `jvm/synop-android`)

- **Android에서 JNI를 사용하는 이유**: Android ART는 Java 17을 타깃으로 하며 JDK 23 Panama FFM을 포함하지 않습니다. `jvm/synop-jni`는 간결한 C99 JNI 브리지(**74 / 74** 동등성 메서드)로 `libsynop_ffi.so`를 래핑합니다.
  - **제로 카피 `DirectByteBuffer`**: `ByteBuffer.allocateDirect(...).order(ByteOrder.nativeOrder())`(`GetDirectBufferAddress`)를 사용해 스텝당 배열 복사 없이 부동소수점을 교환합니다.
  - **라이브 `JavaVM` + `GlobalRef` `SyncVecEnv` 브리지**: `SynopJniBridge`는 `SynopEnvCallback`(`onReset`, `onStep`)에 JNI `GlobalRef`를 부착하고 네이티브 환경 핸들이 해제될 때 깔끔하게 반환합니다.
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
- **Android AAR 패키징**:
  ```bash
  # Prerequisites: ANDROID_NDK_HOME set, rustup targets aarch64-linux-android + x86_64-linux-android, `cargo install cargo-ndk`
  ./scripts/pack_android_aar.sh                 # Builds arm64-v8a + x86_64 (API 26) -> jvm/synop-android/src/main/jniLibs/
  cd jvm && ./gradlew :synop-android:assembleRelease
  ```
- **자주 겪는 주의사항**: 힙 기반 `ByteBuffer.allocate(...)`는 직접 주소 추출에 실패하므로 항상 `allocateDirect(...)`를 사용하십시오. 빠른 기기 빌드를 원하면 `pack_android_aar.sh`에 `--arm64-only`를 전달하고, `Activity.onDestroy`에서 `SyncVecEnv`를 반드시 닫으십시오.

### 3.8 Kotlin Multiplatform 및 iOS (`jvm/synop-kmp`, `ios/`)

- **`commonMain` `expect` / `actual` 아키텍처**:
  `jvm/synop-kmp/src/commonMain/kotlin/rs/synop/kmp/`가 단일 공유 Kotlin API(`SynopTranslateKmp`, 텐서, 진단, RL)를 선언하고 세 플랫폼 `actual`이 이를 구현합니다.
  - `jvmMain` → `:synop-java`(Java 23 Panama FFM)로 위임합니다.
  - `androidMain` → `:synop-jni` + `SynopTranslateKmp`용 순수 Kotlin 레이아웃·동치성 커널로 위임합니다.
  - `iosMain` → Kotlin/Native `cinterop`을 통해 `libsynop_ffi.a`와 18개 ISO C99 헤더 전체(`cpp/include/synop/synop_c*.h`)를 직접 바인딩합니다.
  ```kotlin
  // Shared commonMain code — compiles identically for JVM, Android, and iOS
  val receipt = SynopTranslateKmp.transpileHfConfig(configJson, targetDialect = "pytorch")
  val transposed = SynopTranslateKmp.transpose2dF32(weights, rows = 32, cols = 16)
  ```
- **`SynOPFFI.xcframework` 패키징 (macOS + Xcode 필수)**:
  ```bash
  # Prerequisites: macOS Xcode (`xcodebuild`), rustup targets aarch64-apple-ios & aarch64-apple-ios-sim
  ./scripts/pack_ios_xcframework.sh
  # Outputs: ios/build/SynOPFFI.xcframework (device arm64 + simulator arm64 + ios/module.modulemap)
  ```
- **자주 겪는 주의사항**: `xcodebuild -create-xcframework`는 macOS 전용입니다(Linux CI에서는 `kotlinc -Werror`로 `jvmMain`과 `androidMain`을 컴파일·검증합니다). `iosMain` C 콜백에 전달하는 Kotlin 객체는 `kotlinx.cinterop.StableRef.create(obj)`로 감싸고 `drop_fn`에서 해제하십시오.

---

## 4. SSOT 6개 언어 연산자 스키마 코드 생성 (`synop-xtask`)

6개 호스트 언어 모두 `crates/synop-xtask`를 통해 단일 진실 공급원인 `synop-opschema::CORE_OP_TABLE`과 `SCHEMA_ABI_VERSION`에 고정되어 있습니다. `generated/` 아래의 파일은 절대 수동 편집하지 마십시오.

### 새 연산자 추가 단계별 워크플로

1. **연산자를 한 번만 등록**: `crates/synop-opschema/`(`CORE_OP_TABLE`)에 등록하고, 와이어 레이아웃이 바뀌면 `SCHEMA_ABI_VERSION`을 올립니다.
2. **6개 언어 생성기 실행**:
   ```bash
   CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen
   ```
   이 명령은 6개 언어 스키마 아티팩트 전체를 원자적으로 재생성합니다.
   - `generated/include/synop_abi.h` — C99, C++20, Unreal Engine 5, iOS `cinterop`
   - `generated/python/synop_opschema.py` — Python
   - `generated/ts/synop_opschema.ts` — TypeScript (`stage-native.mjs`가 `ts/src/_opschema_generated.ts`로 동기화)
   - `generated/csharp/SynopOpSchema.g.cs` — C# / .NET / Unity UPM
   - `generated/java/SynopOpSchema.java` — Java 23 / Android JNI
   - `generated/kotlin/SynopOpSchema.kt` — Kotlin Multiplatform
3. **스테이징된 엔진 패키지 갱신**: 필요에 따라 `node ts/scripts/stage-native.mjs`, `./scripts/pack_unreal_plugin.sh`, `./scripts/pack_unity_upm.sh`를 실행합니다.
4. **드리프트 제로 검증 (CI 게이트)**:
   ```bash
   CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
   ```
   생성된 스키마 파일 중 하나라도 `CORE_OP_TABLE`과 달라지면 하위 언어 테스트 스위트가 실행되기 전에 `--check`가 즉시 0이 아닌 종료 코드로 실패합니다.

---

## 5. 엔드투엔드 폴리글롯 검증 체크리스트

릴리스를 생성하거나 C99 심볼·POD를 수정하기 전에는 로컬에서 전체 폴리글롯 검증 스위트를 실행합니다(GPU 런이 활성화된 경우 `CUDA_VISIBLE_DEVICES=`를 유지합니다).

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

모든 계층이 정확히 동일한 컴파일된 Rust 코어를 검증하므로, 여섯 개 게이트가 모두 통과하면 데스크톱, 서버, 웹, Unreal Engine 5, Unity, Android 및 iOS 전반에서 엔드투엔드 ABI, 레이아웃, 메모리 안전성 및 수치 동치성이 완전히 보장됩니다.
