# 08 — 다중 언어 네이티브 상호운용 및 게임 / 모바일 엔진

SynOP은 단일 컴파일 네이티브 코어를 통해 순수 Rust 엔진을 **6개 호스트 언어**와 **4개 게임/모바일 배포 플랫폼**에 노출합니다. **`Python.h` 없음**, **V8 C++ 헤더 없음**, **`msvcp140` 런타임 의존성 없음**, 그리고 **100% 심볼 및 POD 레이아웃 정합성**을 달성합니다.

---

## 1. 다중 언어 정합성 매트릭스

| 언어 / 플랫폼 | 바인딩 크레이트 / 디렉터리 | ABI / 전송 계층 | 심볼 / POD | 라이브 RL 트레이너 | 진단 및 트랜스파일 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Rust** | `synop` + 21개 크레이트 | 직접 Rust API | 네이티브 22개 크레이트 API | 20 / 20 | 전체 지원 |
| **Python** | `src/python/` + `python/synop/` | `PyO3 0.23` + `maturin` | 전체 18개 크레이트 + `translate` | 20 / 20 | 전체 지원 + Jupyter HTML + AST Rewriter |
| **TypeScript / JS** | `crates/synop-node` + `ts/` | 순수 C Node-API v9 (`napi-rs`) | 전체 18개 크레이트 + `Symbol.dispose` | 20 / 20 | 전체 지원 (Translate N-API 연산 22개) |
| **C99 & C++20** | `crates/synop-ffi` + `cpp/` | 순수 C99 `libsynop_ffi` | **1,759 / 1,759** · **179 / 179** POD | 20 / 20 | 전체 지원 (Translate C99 연산 20개) |
| **Unreal Engine 5.3+** | `unreal/Plugins/SynOP/` | C++20 `-fno-exceptions -fno-rtti` + UHT 분리 | **1,759 / 1,759** + `USynopVecEnvComponent` | 20 / 20 | 전체 지원 |
| **C# / .NET / Unity** | `csharp/` + `unity/Packages/com.synop.runtime/` | P/Invoke (`netstandard2.1` + `net8.0`, IL2CPP `__Internal`) | **1,759 / 1,759** · **179 / 179** `Unsafe.SizeOf` | 20 / 20 | 전체 지원 (`SynopTranslationHub`) |
| **Java 23 (데스크톱/서버)** | `jvm/synop-java` | JDK 23 Panama FFM (`MethodHandle` + `Linker.upcallStub`) | **1,759 / 1,759** · **179 / 179** `StructLayout` | 20 / 20 | 전체 지원 (`SynopTranslate`) |
| **Android (Java 17 / Kotlin)** | `jvm/synop-jni` + `jvm/synop-android` | C99 JNI + `DirectByteBuffer` + `JavaVM` `GlobalRef` | **74 / 74** JNI 정합 + AAR | `SyncVecEnv` 라이브 브리지 | 코어 + KMP 폴백 |
| **Kotlin Multiplatform & iOS** | `jvm/synop-kmp` + `ios/` | KMP `commonMain`/`jvmMain`/`androidMain`/`iosMain` + `cinterop` | 통합 KMP API + `SynOPFFI.xcframework` | 통합 KMP API | 전체 지원 (`SynopTranslateKmp`) |

---

## 2. 순수 C99 ABI 방화벽 (`crates/synop-ffi`)

`libsynop_ffi`(`cdylib` + `staticlib`)는 C, C++20, Unreal Engine 5, C#, Unity IL2CPP, Java 23 Panama FFM, Android JNI, iOS `cinterop` 전체를 뒷받침하는 단일 바이너리 기반입니다:

- **패닉 방화벽(Panic Firewall)**: 모든 `extern "C"` 진입점은 1032바이트 `Copy`, `dlclose` 안전한 스레드 로컬 오류 버퍼(`synop_last_error_code()`, `synop_last_error_message()`)로 뒷받침되는 `catch_unwind` 내부에서 실행됩니다. Rust 패닉이 FFI 경계를 넘어 언와인드되는 일은 결코 발생하지 않습니다.
- **정밀 POD 레이아웃 계약**: 전체 **179개**의 `#[repr(C)]` POD 구조체는 다음 4곳에서 동시에 크기가 검증됩니다:
  - Rust `const _: () = assert!(size_of::<T>() == ...)`
  - C99/C++20 `STATIC_ASSERT(sizeof(...))` (`cpp/include/synop/synop_c*.h`)
  - C# `Unsafe.SizeOf<T>()` (`csharp/SynOP.Tests/`)
  - Java 23 `MemoryLayout.byteSize()` (`jvm/synop-java/`)
- **무예외(Zero-Exception) C++20 RAII (`cpp/include/synop/`)**:
  - Unreal Engine 및 임베디드/게임 빌드에 필수적인 `-fno-exceptions -fno-rtti` 옵션으로 경고 없이 컴파일됩니다.
  - 모든 핸들은 `synop::Expected<T, Error>`를 반환하는 8바이트 이동 전용(move-only) RAII 래퍼입니다.
  - 컴파일 타임 0바이트 `synop::TypedTensor<FiniteState | MaskSafeState | UnverifiedState>`를 포함합니다.

---

## 3. 게임 엔진 통합

### Unreal Engine 5.3+ (`unreal/Plugins/SynOP/`)
- **매크로 안전 헤더 위생**: `cpp/tests/ue5_adapter_test.cpp`에서 시뮬레이션된 Unreal 매크로 오염(`check`, `verify`, `TEXT`, `PI`, `MIN`, `MAX`, `UE_LOG`) 환경 하에 검증되었습니다.
- **명확한 UHT 분리**:
  - `SynopVecEnvBridge.h`: 순수 C++20 브리지(Unreal Header Tool 외부에서 컴파일 가능)
  - `SynopVecEnvComponent.h`: Blueprint/C++ RL 환경을 위한 최상위 `UCLASS()` `USynopVecEnvComponent` ActorComponent
- **패키징**:
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
  ./scripts/pack_unreal_plugin.sh
  ```

### Unity (`unity/Packages/com.synop.runtime/`)
- **이중 타깃**: `netstandard2.1`(C# 9.0, Unity 2021.3+ Mono 및 IL2CPP AOT)과 `.NET 8.0`을 모두 지원합니다.
- **IL2CPP AOT 대응**:
  - iOS 및 WebGL은 `[DllImport("__Internal")]`을 통해 `libsynop_ffi.a`(`staticlib`)를 정적 링크합니다.
  - 모든 RL 및 진단 콜백은 정적 `[MonoPInvokeCallback]` 델리게이트와 `GCHandle` 컨텍스트 피닝을 사용합니다(런타임 JIT emit 0건).
  - `Runtime/Unity/` 아래에 제로 GC `Span<float>` / `NativeArray<float>` 어댑터를 제공합니다(`#define UNITY_5_3_OR_NEWER` 조건에서 검증 완료).
- **패키징**:
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
  ./scripts/pack_unity_upm.sh
  ```

---

## 4. JVM, Kotlin Multiplatform 및 모바일 통합

### Java 23 Panama FFM (`jvm/synop-java`)
- 데스크톱/서버 JVM에서 JNI 보일러플레이트를 완전히 제거했습니다. `java.lang.foreign.Linker`와 `MemorySegment`를 통해 전체 **1,759개** C99 심볼을 직접 바인딩하며, `Arena`(`AutoCloseable`)로 결정적 오프힙 수명을 관리하고 `Linker.upcallStub`으로 라이브 RL/진단 콜백을 연결합니다.

### Android ART JNI & AAR (`jvm/synop-jni`, `jvm/synop-android`)
- Panama FFM을 제공하지 않는 Java 17 / Android ART 환경을 위해 제로 카피 `DirectByteBuffer`와 라이브 `JavaVM` `GlobalRef` `SyncVecEnv` RL 콜백 브리지를 갖춘 경량 C99 JNI 심(shim, `74 / 74` 메서드)을 제공합니다.
- 패키징(Android NDK 필요): `./scripts/pack_android_aar.sh`

### Kotlin Multiplatform & iOS (`jvm/synop-kmp`, `ios/`)
- `jvmMain`(Panama FFM), `androidMain`(JNI), `iosMain`(`synop_c.h` + `libsynop_ffi.a` 대상 Kotlin/Native `cinterop`)으로 뒷받침되는 공통 `commonMain` Kotlin API를 제공합니다.
- 패키징(macOS Xcode 필요): `./scripts/pack_ios_xcframework.sh`

---

## 5. SSOT 연산자 스키마 코드 생성 (`synop-xtask`)

모든 6개 언어는 다음 명령을 통해 `synop-opschema::CORE_OP_TABLE`과 동기화 상태를 유지합니다:

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

생성된 아티팩트는 `generated/`(`python/`, `typescript/`, `cpp/`, `csharp/`, `java/`, `kotlin/`)에 위치합니다.
