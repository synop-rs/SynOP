# Java 23 및 Kotlin Multiplatform 통합 가이드

JVM 및 Kotlin 생태계에서는 **`jvm/`** 디렉터리 아래의 모듈로 SynOP을 연동합니다.

---

## 디렉터리 구조

- `jvm/synop-java/` — Java 23 **Panama Foreign Function & Memory (FFM)** API 기반 바인딩 (`rs.synop.*`, JNI 오버헤드 제거)
- `jvm/synop-kmp/` — Kotlin Multiplatform 공용 인터페이스(`commonMain`) + 플랫폼 구현(`jvmMain`, `androidMain`, `iosMain`)

---

## 빌드 및 연동 순서

1. 네이티브 라이브러리를 먼저 빌드합니다.

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
```

2. Java 23 프로젝트에서는 `jvm/synop-java`를 Gradle 의존성으로 추가하고, JVM 실행 옵션에 네이티브 접근 허용 플래그를 부여합니다.

```bash
--enable-native-access=ALL-UNNAMED
```

3. Kotlin Multiplatform 프로젝트에서는 비즈니스·추론 인터페이스를 `commonMain`에 두고, 실행 시점에 JVM(Panama FFM) / Android(JNI) / iOS(cinterop) 구현을 자동 선택합니다.

---

## 주의 사항

- Java Panama FFM의 `Arena` 스코프를 벗어나기 전에 네이티브 텐서·핸들 참조를 모두 닫아야(`try-with-resources`) 메모리 누수를 막을 수 있습니다.
