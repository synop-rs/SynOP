# Android 통합 가이드

Android 앱에서는 **`jvm/synop-android/`** 모듈(AAR + JNI 브리지 + ProGuard 소비자 규칙 `consumer-rules.pro`)을 통해 SynOP을 통합합니다.

---

## 구성 파일

- `jvm/synop-android/build.gradle.kts`
- `jvm/synop-android/consumer-rules.pro`
- `jvm/synop-android/src/main/AndroidManifest.xml`

---

## 모바일 배포 시 핵심 체크리스트

1. **ABI 타깃 선택**: APK 용량을 줄이려면 실제 기기 ABI(`arm64-v8a`, 개발 에뮬레이터용 `x86_64`)에 맞춰 `synop-ffi`를 크로스 컴파일해 `jniLibs/`에 포함합니다.
2. **ProGuard / R8 규칙 유지**: `consumer-rules.pro`가 네이티브 브리지 클래스·메서드 이름을 난독화하지 않도록 보호합니다.
3. **UI 스레드 분리**: 추론 호출은 Kotlin Coroutines `Dispatchers.Default` 또는 전용 워커 스레드에서 실행하고 결과만 `Main` 스레드에서 UI에 반영합니다.
4. **메모리·발열 관리**: FP32 대신 `Q4_0`/`Q8_0` 블록 양자화나 TurboQuant KV 압축을 우선 검토합니다.
