# iOS / macOS 통합 가이드

Apple 생태계(iPhone · iPad · Mac)에서는 Xcode 프로젝트에 C99 정적/동적 라이브러리를 안전하게 묶고, Metal 백엔드의 정밀도 제약(`FP64` 미지원)과 iOS의 엄격한 앱 메모리 제한을 지키는 것이 핵심입니다. SynOP은 **`ios/`** 디렉터리에 Swift Package(`Package.swift`)와 `XCFramework` 구성을 제공합니다.

---

## 1. 먼저 알아둘 핵심 용어

- **XCFramework**: 실기기(`aarch64-apple-ios`)와 시뮬레이터(`aarch64-apple-ios-sim`), macOS(`aarch64-apple-darwin`)용 바이너리를 하나의 번들로 묶어 Xcode가 타깃에 맞는 아키텍처를 자동 선택하게 하는 Apple 표준 포맷입니다.
- **`module.modulemap`**: C99 헤더(`synop_c.h` 계열)를 Swift에서 `import SynOPFFI`로 바로 불러올 수 있게 연결하는 Clang 모듈 정의 파일입니다.
- **ARC와 수동 네이티브 해제**: Swift 객체는 ARC(자동 참조 카운팅)가 관리하지만, Rust가 할당한 불투명 핸들(`SynopTensorHandle*` 등)은 반드시 래퍼 클래스의 `deinit`에서 `synop_*_free`로 반납해야 누수가 생기지 않습니다.

---

## 2. 구성 파일 (`ios/`)

| 파일 | 역할 |
| :--- | :--- |
| `ios/Package.swift` | **iOS 15.0+**, **macOS 13.0+** Swift Package 정의 (`binaryTarget`: `build/SynOPFFI.xcframework`) |
| `ios/module.modulemap` | Swift / Clang 모듈 매핑 |
| `ios/synop_ffi.def` | Kotlin Multiplatform `iosMain` cinterop 정의 |

---

## 3. 빌드 및 Swift 통합 절차

### 1단계: Apple 타깃 빌드 및 `XCFramework` 생성

```bash
rustup target add aarch64-apple-ios aarch64-apple-ios-sim
cargo build -p synop-ffi --release --target aarch64-apple-ios
cargo build -p synop-ffi --release --target aarch64-apple-ios-sim
```

두 아티팩트를 `xcodebuild -create-xcframework`로 묶어 `ios/build/SynOPFFI.xcframework`에 배치합니다.

### 2단계: Xcode에 로컬 패키지 추가

1. Xcode 메뉴에서 **File → Add Package Dependencies → Add Local...** 을 선택합니다.
2. 리포지토리의 `ios/` 디렉터리를 지정하고 앱 타깃에 `SynOPFFI`를 링크합니다.

### 3단계: Swift에서 안전하게 호출 및 `deinit` 해제

```swift
import Foundation
import SynOPFFI

final class SynopSo3Helper {
    func rotate(omega: [Double]) throws -> [Double] {
        precondition(omega.count == 3)
        var rot = [Double](repeating: 0.0, count: 9)
        let status = omega.withUnsafeBufferPointer { wPtr in
            rot.withUnsafeMutableBufferPointer { rPtr in
                synop_algebra_so3_exp_map(wPtr.baseAddress, rPtr.baseAddress)
            }
        }
        guard status == 0 else {
            let msg = String(cString: synop_last_error_utf8())
            throw NSError(domain: "SynOP", code: Int(status), userInfo: [NSLocalizedDescriptionKey: msg])
        }
        return rot
    }
}
```

---

## 4. iOS / Apple Silicon 특유의 주의 사항

- **`FP64` 미지원 (Metal 제약)**: Apple GPU Metal 백엔드는 네이티브 `FP64`를 지원하지 않습니다. `DTypeCompatibilityResolver`가 `F32` / `F16` / `BF16`으로 안전하게 폴백하므로, 학습·추론 설정에서 `F64`를 강제하지 않습니다.
- **Jetsam 메모리 종료 방지**: iOS는 물리 RAM 한도를 넘기면 경고 없이 앱을 종료합니다. 가중치 로딩 시 `Safetensors` / `GGUF`(`Q4_0`)와 `mmap` 경로를 기본으로 사용합니다.
- **백그라운드 GPU 제출 금지**: 앱이 백그라운드로 내려가면 Metal 커맨드 버퍼 제출이 실패할 수 있으므로, `sceneDidEnterBackground` 시점에 진행 중인 추론 큐를 일시 중지합니다.

---

## 관련 문서

- [GPU · CUDA · 이종 백엔드 호환성](../../operations/gpu-and-cuda-compatibility.html)
- [메모리 관리와 OOM 대응 가이드](../../operations/memory-management-and-oom.html)
- [보안과 C99 ABI 경계 체크리스트](../../operations/security-and-abi-checklist.html)
