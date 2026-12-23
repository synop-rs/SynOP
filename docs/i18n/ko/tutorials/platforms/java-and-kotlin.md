# Java 23 및 Kotlin Multiplatform 통합 가이드

JVM 백엔드 서비스와 Kotlin Multiplatform(KMP) 앱에서 Rust 네이티브 엔진을 부를 때, 전통적인 JNI는 C 글루 코드 작성과 데이터 복사 비용이 큽니다. SynOP은 Java 23의 **Panama Foreign Function & Memory (FFM)** API로 JNI 글루 없이 `synop-ffi`의 C99 심볼을 직접 호출하며, KMP 공용 모듈로 JVM·Android·iOS를 한 번에 묶습니다.

---

## 1. 먼저 알아둘 핵심 용어

- **Panama FFM (`java.lang.foreign`)**: Java 22/23에 정식 도입된 표준 네이티브 연동 API입니다. C 글루 코드 없이 `MethodHandle`과 `MemorySegment`로 C99 함수를 직접 호출합니다.
- **`Arena` (수명 스코프)**: 오프힙(off-heap) 네이티브 메모리의 할당과 해제를 `try (Arena arena = Arena.ofConfined())` 블록에 묶어, 블록 종료 시 결정론적으로 메모리를 반환하는 안전 장치입니다.
- **Kotlin Multiplatform (`commonMain`)**: 공통 비즈니스·추론 인터페이스를 한 번만 작성하고, 실제 네이티브 호출만 `jvmMain`(Panama FFM) · `androidMain`(JNI) · `iosMain`(cinterop)으로 위임하는 구조입니다.

---

## 2. 디렉터리 구조 (`jvm/`)

| 모듈 | 대상 및 방식 |
| :--- | :--- |
| `jvm/synop-java/` | Java 23 Panama FFM 바인딩 (`rs.synop.nativeabi.NativeTensor`, `NativeMathEngines` 등) |
| `jvm/synop-kmp/` | Kotlin Multiplatform 공용 인터페이스(`commonMain`) + 플랫폼별 구현 |
| `jvm/synop-android/` | Android AAR + JNI 브리지 + ProGuard 규칙 |

---

## 3. 빌드 및 실행 절차

### 1단계: `synop-ffi` 빌드

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
```

### 2단계: Java 23 실행 플래그 추가

Panama FFM 네이티브 호출을 허용하려면 JVM 옵션에 아래 플래그를 추가합니다.

```bash
java --enable-native-access=ALL-UNNAMED -Djava.library.path=target/release ...
```

### 3단계: `NativeMathEngines` 호출 예제 (Java 23 Panama FFM)

```java
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import rs.synop.nativeabi.NativeMathEngines;

public final class SynopFfmDemo {
    public static void main(String[] args) throws Throwable {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment omega = arena.allocateFrom(ValueLayout.JAVA_DOUBLE, 0.2, -0.3, 0.4);
            MemorySegment rot = arena.allocate(ValueLayout.JAVA_DOUBLE, 9);

            int status = (int) NativeMathEngines.SYNOP_ALGEBRA_SO3_EXP_MAP.invokeExact(omega, rot);
            if (status != 0) {
                throw new IllegalStateException("synop_algebra_so3_exp_map failed: status=" + status);
            }
            System.out.println("SO(3) rot[0] = " + rot.getAtIndex(ValueLayout.JAVA_DOUBLE, 0));
        }
    }
}
```

---

## 4. 주의 사항 및 체크리스트

- **스레드와 `Arena` 선택**: 단일 스레드 요청은 `Arena.ofConfined()`가 가장 빠르고 안전합니다. 여러 스레드가 공유해야 하는 읽기 전용 버퍼에만 `Arena.ofShared()`를 사용합니다.
- **스코프 탈출 금지**: `try (Arena ...)` 블록을 벗어나면 해당 `MemorySegment`는 즉시 해제됩니다. 네이티브 핸들이 참조하는 버퍼를 스코프 밖으로 넘기지 않습니다.
- **KMP 공용 경계 유지**: `commonMain`에는 플랫폼 종속 타입(`MemorySegment`, `ByteBuffer`)을 노출하지 않고 순수 Kotlin 배열·도메인 모델만 둡니다.

---

## 관련 문서

- [Android 통합 가이드](android.html)
- [iOS / macOS 통합 가이드](ios.html)
- [오류 코드와 문제 해결 사전](../../operations/error-codes-and-troubleshooting.html)
