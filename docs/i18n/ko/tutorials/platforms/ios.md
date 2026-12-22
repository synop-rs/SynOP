# iOS 통합 가이드

iOS / macOS 앱에서는 **`ios/`** 의 Swift Package(`Package.swift`)와 `SynOPFFI.xcframework`로 SynOP을 통합합니다.

---

## 구성 파일

- `ios/Package.swift` — 지원 플랫폼: **iOS 15.0+**, **macOS 13.0+** (`binaryTarget`: `build/SynOPFFI.xcframework`)
- `ios/module.modulemap` — Swift / Clang 모듈 매핑
- `ios/synop_ffi.def` — Kotlin Multiplatform `iosMain` cinterop 정의

---

## Xcode / Swift Package 연동

1. `synop-ffi`를 iOS 디바이스(`aarch64-apple-ios`)와 시뮬레이터(`aarch64-apple-ios-sim`) 타깃으로 빌드해 `ios/build/SynOPFFI.xcframework`로 묶습니다.
2. Xcode에서 **File → Add Package Dependencies → Add Local...** 을 선택해 `ios/` 디렉터리를 추가합니다.
3. Swift 코드에서 `import SynOPFFI`로 C99 ABI 심볼을 직접 호출하고, 앱 생명주기(`deinit`)에서 생성한 핸들을 `synop_*_free`로 해제합니다.

---

## iOS 특유의 주의 사항

- **FP64 미지원**: Apple Metal 백엔드는 네이티브 `FP64`를 지원하지 않습니다. `DTypeCompatibilityResolver`로 `F32`/`F16`/`BF16` 사용 여부를 사전에 확인합니다.
- **메모리 한도**: iOS 앱은 기기 RAM 제한을 초과하면 즉시 종료되므로 `mmap` 기반 가중치 로딩과 양자화 포맷(`GGUF`/`TurboQuant`)을 권장합니다.
