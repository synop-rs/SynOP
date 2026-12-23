# Android 통합 가이드

Android 앱에서 온디바이스 딥러닝 추론을 실행할 때는 APK 크기, UI 프레임 드롭, 난독화(R8)로 인한 네이티브 심볼 유실, 메모리 한도 4가지를 함께 통제해야 합니다. SynOP은 **`jvm/synop-android/`** 모듈로 AAR 패키징, JNI 브리지, ProGuard 유지 규칙을 한 번에 제공합니다.

---

## 1. 먼저 알아둘 핵심 용어

- **AAR (Android Archive)**: 안드로이드 라이브러리 배포 단위입니다. Kotlin/Java 바이트코드뿐 아니라 `jniLibs/` 아래 네이티브 `.so` 파일과 `consumer-rules.pro`를 함께 묶을 수 있습니다.
- **JNI (Java Native Interface)**: Android의 ART(Android Runtime)에서 Rust로 빌드한 C99 공유 라이브러리(`libsynop_ffi.so`)를 호출하는 표준 브리지입니다.
- **ABI (`arm64-v8a` / `x86_64`)**: CPU 명령어 집합 규격입니다. 실제 최신 안드로이드 스마트폰은 대부분 `arm64-v8a`이며, PC 에뮬레이터 테스트 시에만 `x86_64`를 추가합니다.
- **R8 / ProGuard 난독화**: 릴리스 빌드에서 클래스·메서드 이름을 짧게 바꾸는 최적화입니다. JNI가 이름으로 찾는 네이티브 브리지 클래스가 난독화되면 실행 시 `UnsatisfiedLinkError`가 발생합니다.

---

## 2. 모듈 구성 (`jvm/synop-android/`)

| 파일 | 역할 |
| :--- | :--- |
| `jvm/synop-android/build.gradle.kts` | Android 라이브러리 빌드 설정 및 `jniLibs` 패키징 |
| `jvm/synop-android/consumer-rules.pro` | R8/ProGuard가 JNI 브리지 심볼을 삭제·개명하지 않도록 자동 보존 |
| `jvm/synop-android/src/main/AndroidManifest.xml` | 라이브러리 매니페스트 선언 |

---

## 3. 빌드 및 앱 통합 절차

### 1단계: Android 타깃으로 `synop-ffi` 크로스 컴파일

```bash
rustup target add aarch64-linux-android
cargo build -p synop-ffi --release --target aarch64-linux-android
```

빌드된 `libsynop_ffi.so`를 `jvm/synop-android/src/main/jniLibs/arm64-v8a/`에 배치합니다.

### 2단계: 앱 모듈 `build.gradle.kts` 연결

```kotlin
dependencies {
    implementation(project(":synop-android"))
}
```

### 3단계: UI 스레드와 분리해 추론 실행 (Kotlin Coroutines)

```kotlin
class InferenceRepository(
    private val dispatcher: CoroutineDispatcher = Dispatchers.Default
) {
    suspend fun classify(inputFloats: FloatArray): Int = withContext(dispatcher) {
        // 1) 네이티브 C99/JNI 호출은 반드시 백그라운드 스레드에서 수행
        // 2) 실패 시 SynopStatus 코드와 synop_last_error_utf8 메시지로 원인 확인
        // 3) 추론 종료 후 네이티브 핸들 즉시 close()/free()
        runSynopInference(inputFloats)
    }
}
```

---

## 4. 자주 만나는 문제와 체크리스트

| 증상 | 주요 원인 | 해결 방법 |
| :--- | :--- | :--- |
| 릴리스 APK에서만 `UnsatisfiedLinkError` | R8 난독화가 JNI 메서드 이름을 변경함 | `consumer-rules.pro`가 앱 릴리스 빌드에 병합되는지 확인 |
| APK 용량이 지나치게 큼 | 불필요한 ABI(`armeabi-v7a`, `x86`)가 함께 포함됨 | `abiFilters += listOf("arm64-v8a")`로 실제 배포 ABI만 유지 |
| 앱이 백그라운드 전환 시 종료됨 | FP32 가중치·KV 캐시가 기기 RAM 상한 초과 | `GGUF`(`Q4_0`/`Q8_0`) 양자화와 `TurboQuant` KV 압축 적용, 백그라운드 시 캐시 해제 |
| 화면 버벅임(ANR) | `Main` 스레드에서 동기 추론 실행 | `Dispatchers.Default` 또는 전용 워커 스레드로 격리 |

---

## 관련 문서

- [Java 23 및 Kotlin Multiplatform 통합 가이드](java-and-kotlin.html)
- [메모리 관리와 OOM 대응 가이드](../../operations/memory-management-and-oom.html)
- [양자화 포맷 선택 기준](../../operations/quantization-selection-guide.html)
