# 12. Java 22+ (Panama FFM), Kotlin Multiplatform & Mobile (Android / iOS) Interop Architecture

이 문서는 SynOP의 **Pure C99 ABI (`crates/synop-ffi` / `libsynop_ffi`, 1,722개 C99 심볼 · 172개 Blittable POD · 20/20 라이브 RL 트레이너 · 17개 크레이트 100.0% `pub use` 패리티)** 위에 **Java 22+ (Desktop/Server)**, **Kotlin Multiplatform (JVM / Android / iOS)**, 그리고 **Android(ART) · iOS(XCFramework / Swift)** 를 1급 호스트 플랫폼으로 올리기 위한 아키텍처 설계 기준이다.

---

## 1. 플랫폼별 네이티브 브리지 분리 원칙 (No Fake Approximation)

JVM 데스크톱, Android ART, iOS는 네이티브 호출 메커니즘이 물리적으로 다르다. SynOP는 단일 `libsynop_ffi` 코어(1,722 C99 심볼)를 100% 재사용하되, 각 런타임이 실제로 지원하는 공식 네이티브 메커니즘을 분리 적용한다.

| 타깃 플랫폼 | 호스트 언어 | 실제 네이티브 메커니즘 | 네이티브 아티팩트 | 역방향 콜백 (Autograd · 20/20 RL) |
| :--- | :--- | :--- | :--- | :--- |
| **Desktop / Server JVM** (Linux/macOS/Windows) | Java 22+ / Kotlin JVM | **JDK 22+ Panama FFM** (`java.lang.foreign`: `Linker`, `SymbolLookup`, `Arena`, `MemorySegment`) | `libsynop_ffi.{so,dylib,dll}` (`cdylib`) | `Linker.upcallStub(MethodHandle, FunctionDescriptor, Arena)` + `Arena.ofConfined/Shared` 결정적 해제 |
| **Android (API 26+)** (`arm64-v8a`, `x86_64`) | Kotlin / Java (ART) | **JNI** (`crates/synop-jni` 또는 NDK C99 `synop_jni` → `libsynop_ffi` 직접 위임) — **ART는 Panama FFM 미지원** | `libsynop_ffi.so` + `libsynop_jni.so` (AAR `jniLibs/`) | `JavaVM::AttachCurrentThread` + `GlobalRef` 핸들 + `SynopRlDropFn`에서 `DeleteGlobalRef` 해제 |
| **iOS (15+)** (`iosArm64`, `iosSimulatorArm64`) | Kotlin/Native (KMP) · Swift | **Kotlin/Native `cinterop`** (18개 Pure C99 헤더 `cpp/include/synop/synop_c.h` 직접 임포트) + **Clang `module.modulemap` / `SynOP.xcframework`** | `libsynop_ffi.a` (`staticlib` → `SynOP.xcframework`) | `staticCFunction` 정적 C 트램펄린 + `StableRef.create(state).asCPointer()` + `SynopRlDropFn`에서 `StableRef.dispose()` |

### 핵심 설계 제약
1. **단일 Rust 코어 100% 재사용**:
   - Java Panama FFM과 iOS `cinterop`은 추가 Rust 크레이트 없이 기존 `libsynop_ffi` (1,722 C99 심볼)를 그대로 링크한다.
   - Android ART 전용 JNI 계층(`jni/synop_jni` — C99 또는 경량 Rust `cdylib`)은 연산 로직을 0줄도 중복하지 않고 `libsynop_ffi`의 1,722개 C99 심볼을 얇게 포워딩하며, 리눅스 JDK의 `jni.h`로 로컬 JVM에서도 **실제 JNI 경로를 종단간 테스트**할 수 있게 설계한다.
2. **Zero-Copy 메모리 경로**:
   - **JVM (Panama FFM)**: `MemorySegment.ofBuffer(directByteBuffer)` 및 off-heap `Arena`로 `float[]` 복사 없이 텐서·POD 구조체(`MemoryLayout.structLayout`)를 직접 전달한다.
   - **Android (JNI)**: `java.nio.ByteBuffer.allocateDirect(...)` → `GetDirectBufferAddress` 포인터를 `synop_tensor_from_f32_finite`에 직접 넘긴다.
   - **iOS (`cinterop`)**: `kotlinx.cinterop.usePinned` / `CPointer<FloatVar>`로 힙 복사 없이 네이티브 C99 포인터를 직접 전달한다.
3. **모바일 프레임·추론 루프 GC 압력 최소화**:
   - Kotlin `commonMain`의 도메인 스칼라(`FiniteF32`, `PositiveF32`, `NonNegativeF32`, `UnitIntervalF32`, `LogProbF32`, `DeviceAddr`)는 모두 **`@JvmInline value class`** 로 힙 박싱을 제거한다.
   - 예외 오버헤드가 민감한 모바일 실시간 추론·RL 루프를 위해 **`sealed interface SynopResult<out T>`** (Java에서는 `sealed interface SynopResult<T> permits Ok, Err`)를 기본 반환형으로 제공하고 `.unwrap()`을 선택 제공한다.
   - 모든 네이티브 핸들은 `AutoCloseable`을 구현해 Java `try-with-resources` 및 Kotlin `.use { ... }`로 결정적 해제를 강제한다(`finalize()` / `Cleaner` 의존 금지).

---

## 2. 디렉터리 및 모듈 구조

```text
SynOP/
├── crates/synop-ffi/                         # 기존 1,722 심볼 Pure C99 ABI (cdylib + staticlib, 100% 재사용)
├── cpp/include/synop/synop_c*.h              # 18개 Pure ISO C99 헤더 (iOS cinterop & Android NDK CMake 공용 입력)
├── generated/
│   ├── java/SynopOpSchema.java               # synop-xtask SSOT 코드젠 (Java 17/22+ & Android 호환, 63 Core Ops)
│   └── kotlin/SynopOpSchema.kt               # synop-xtask SSOT 코드젠 (KMP commonMain, 63 Core Ops)
├── jvm/                                      # Gradle 멀티모듈 루트 (Java 22+ & Kotlin Multiplatform)
│   ├── settings.gradle.kts
│   ├── build.gradle.kts
│   ├── synop-java/                           # 순수 Java 22+ Panama FFM 바인딩 (1,722 심볼 · 172 POD · 20/20 RL)
│   │   └── src/main/java/rs/synop/
│   │       ├── nativeabi/                    # Panama Linker / SymbolLookup / MemoryLayout PODs / UpcallStubs
│   │       ├── safety/                       # SynopResult<T>, SynopStatus, Domain Scalars, TypedTensor<S>
│   │       ├── core/                         # Tensor (AutoCloseable), DeviceNumericStatus
│   │       ├── foundation/ hal/ compute/ dist/ graph/ linalg/ io/
│   │       ├── autograd/ nn/ vision/ audio/ threed/ inspect/
│   │       └── model/ serve/ framework/ rl/  # 20/20 라이브 콜백 RL 트레이너 (Linker.upcallStub)
│   ├── synop-jni/                            # Android ART + 레거시 JVM용 경량 JNI 브리지 (libsynop_ffi 포워더)
│   │   ├── native/                           # C99 JNI 브리지 (CMakeLists.txt — 리눅스 JDK & Android NDK 공용 빌드)
│   │   └── src/main/java/rs/synop/jni/       # DirectByteBuffer Zero-Copy + GlobalRef Upcall 디스패처
│   ├── synop-kmp/                            # Kotlin Multiplatform (JVM + Android + iOS 단일 API)
│   │   └── src/
│   │       ├── commonMain/kotlin/rs/synop/   # @JvmInline value class 도메인 스칼라, SynopResult, Tensor, 20 RL DSL
│   │       ├── jvmMain/kotlin/rs/synop/      # expect/actual -> synop-java (Panama FFM)
│   │       ├── androidMain/kotlin/rs/synop/  # expect/actual -> synop-jni + Bitmap/AudioRecord/Camera2 어댑터
│   │       └── iosMain/kotlin/rs/synop/      # expect/actual -> cinterop(synop_c.h) + UIImage/AVAudio/ARKit 어댑터
│   └── synop-android/                        # Android Library (AAR) 패키징 모듈 (jniLibs/{arm64-v8a,x86_64})
├── ios/                                      # Apple / Swift / KMP iOS 네이티브 패키징 루트
│   ├── module.modulemap                      # Clang 모듈 SynOPFFI (cpp/include/synop/synop_c.h 노출)
│   └── Package.swift                         # Swift Package Manager (SynOP.xcframework + Swift 래퍼 타깃)
└── scripts/
    ├── pack_android_aar.sh                   # Android NDK 크로스 빌드(arm64-v8a/x86_64) + AAR jniLibs 스테이징
    └── pack_ios_xcframework.sh               # macOS/Xcode: iosArm64 + iosSimulatorArm64 staticlib -> SynOP.xcframework
```

---

## 3. Rust 안전 불변식의 Java / Kotlin / Android / iOS 1:1 투영

| Rust (`synop-*`) | Java 22+ (`rs.synop`) | Kotlin KMP (`commonMain`) | Android (JNI) / iOS (`cinterop`) |
| :--- | :--- | :--- | :--- |
| `FiniteF32` / `PositiveF32` / `LogProbF32` | `record FiniteF32(float value)` | `@JvmInline value class FiniteF32(val value: Float)` | JNI primitive `jfloat` / iOS unboxed `Float` |
| `DeviceAddr(NonZeroU64)` | `record DeviceAddr(long raw)` | `@JvmInline value class DeviceAddr(val raw: ULong)` | `jlong` (`!= 0`) / `ULong` (`!= 0u`) |
| `TypedTensor<Finite / MaskSafe>` | `final class TypedTensor<S extends NumericState>` | `class TypedTensor<S : NumericState>` | Phantom 타입 파라미터 (런타임 0B 오버헤드) |
| `Result<T, E>` | `sealed interface SynopResult<T> permits Ok, Err` | `sealed interface SynopResult<out T>` | 무예외 분기 (`when` / `switch` 패턴 매칭) |
| `Box<Synop*Handle>` | `AutoCloseable` (`MemorySegment` 8B) | `AutoCloseable` (`.use { ... }`) | JNI `long` 핸들 / iOS `COpaquePointer` |
| `#[repr(C)]` POD (172종) | `StructLayout` (`byteSize() == N` JUnit 단언) | KMP 공통 data/value DTO | JNI DirectBuffer / iOS `cValue<Synop*>` (`sizeOf<T>() == N`) |
| `SynopRl*Fn` + `drop_fn` | `Linker.upcallStub` + `Arena` | 람다 / 함수형 인터페이스 | Android `GlobalRef` + `AttachCurrentThread` / iOS `staticCFunction` + `StableRef` |

---

## 4. 모바일 전용 미디어 · 센서 · 공간 어댑터

- **Android (`androidMain`)**:
  - `BitmapInterop`: `android.graphics.Bitmap` (`ARGB_8888` / `RGBA_F16`) ↔ `TypedTensor<Finite>` (`NCHW` F32)
  - `AudioRecordInterop`: `ShortArray` / `FloatArray` PCM (`AudioRecord` / `AudioTrack`) ↔ Mono/Multi-channel `Tensor` + `STFT`/`LogMel`
  - `Camera2Interop`: `CameraCharacteristics` / `ARCore Pose` ↔ `synop-3d` `CameraIntrinsics` & 7D Pose
- **iOS (`iosMain` / Swift)**:
  - `UIImageInterop`: `UIImage` / `CVPixelBuffer` (`CoreVideo`) ↔ `TypedTensor<Finite>` (`NCHW` F32)
  - `AVAudioInterop`: `AVAudioPCMBuffer` (`floatChannelData`) ↔ Zero-Copy `Tensor`
  - `ARKitInterop`: `ARCamera` (`intrinsics` 3×3, `transform` 4×4) ↔ `synop-3d` `CameraIntrinsics` & `GaussianSplat3dScene`

---

## 5. 단계별 구현 및 검증 현황 (Stage 0 ~ Stage 4 완료)

모든 단계는 추가 핵심 연산 Rust 코드 없이 기존 **`libsynop_ffi` (1,722 심볼 · 172 POD · 20/20 RL 트레이너)** 를 바인딩하며, 리눅스 로컬 **JDK 23.0.2 (`~/.jdk`) + Gradle 8.12.1 (`~/.gradle-dist`)** 환경에서 `gradle -p jvm check` (실제 `libsynop_ffi.so` 로드, **186 / 186 JUnit 5 PASS**, 경고 0건)로 종단간 검증을 완료했다.

- **Stage 0 — 툴체인·SSOT 코드젠·스캐폴드 + 코어 안전성·스모크 (완료)**:
  - `synop-xtask`에 `generated/java/SynopOpSchema.java` 및 `generated/kotlin/SynopOpSchema.kt` 코드젠 추가 (`codegen --check` **6/6 OK**)
  - `jvm/` Gradle 멀티모듈 (`synop-java`, `synop-jni`, `synop-kmp`), `SynopNativeLib`, Panama FFM 코어 **50/50** 심볼, C99 JNI `DirectByteBuffer` 제로카피 브리지, KMP `@JvmInline value class` 도메인 스칼라 + `TypedTensor<S>`
- **Stage 1 — Foundation & Layer 0 (`dtype`, `opschema`, `hal`) (완료)**:
  - `NativeFoundation`(62/62, 15 POD) + `NativeHal`(39/39, 10 POD) + `synop-jni` + `synop-kmp`
- **Stage 2 — Layer 1 & Layer 2 (`compute`, `dist`, `graph`, `tensor`, `io`) (완료)**:
  - `NativeCompute`(125/125, 4 POD) + `NativeDist`(50/50, 1 POD) + `NativeGraph`(83/83, 5 POD) + `NativeTensor`(58/58, 6 POD) + `NativeIo`(36/36, 3 POD) + `synop-jni` + `synop-kmp`
- **Stage 3 — Layer 3 (`autograd`, `nn`, `vision`, `audio`, `three_d`, `inspect`) (완료)**:
  - `NativeAutograd`(186/186, 17 POD, `Linker.upcallStub` 5종) + `NativeNn`(304/304, 7 POD) + `NativeVision`(67/67, 2 POD) + `NativeAudio`(75/75, 2 POD) + `NativeThreeD`(36/36, 3 POD) + `NativeInspect`(76/76, 22 POD) + 모바일 Vision/Audio/3DGS JNI·KMP 어댑터
- **Stage 4 — Layer 4–6 (`model`, `serve`, `framework`, `rl`, `rl_trainers`) (완료)**:
  - `NativeModel`(124/124, 12 POD) + `NativeServe`(149/149, 23 POD) + `NativeFramework`(53/53, 6 POD) + `NativeRl`(107/107, 17 POD, 6종 트레이너) + `NativeRlTrainers`(42/42, 15 POD, 14종 트레이너 → **20/20 라이브 `Linker.upcallStub` RL 트레이너**)
  - 누적 **1,722/1,722 심볼 (100.0%, 미사용 0)** · **172/172 POD** · Android JNI **70/70** 메서드 · `synop-java` **137 PASS** + `synop-jni` **21 PASS** + `synop-kmp` **28 PASS** = **186 / 186 PASS**, `androidMain` `K2JVMCompiler -Werror -jvm-target 17` 통과

---

## 6. 검증 범위 및 플랫폼 제약 고지

- **리눅스 x86_64 워크스테이션에서 실증 가능**:
  - Java 22+ Panama FFM (`synop-java`) + Kotlin JVM (`synop-kmp:jvmTest`)의 **1,722/1,722 심볼, 172/172 `MemoryLayout` POD, 20/20 라이브 RL 트레이너 `Linker.upcallStub`** 종단간 실호출
  - Android JNI 브리지(`synop-jni`)의 C99/Rust JNI 레이어를 리눅스 JDK `jni.h`로 빌드해 **실제 JNI `DirectByteBuffer` · `GlobalRef` 업콜 경로** 종단간 실호출
  - Android NDK 설치 시 `aarch64-linux-android` / `x86_64-linux-android` 크로스 컴파일 및 AAR 패키징
- **외부 환경(macOS/실기기) 필요**:
  - iOS `aarch64-apple-ios` / `aarch64-apple-ios-sim` 정적 링크, `cinterop` 실링크, `xcodebuild -create-xcframework` 및 실기기 실행은 macOS + Xcode 환경이 필수다.
  - Android 에뮬레이터/실기기 ART(`arm64-v8a`) 기동 검증은 Android SDK/기기 환경에서 별도 확인이 필요하다.
