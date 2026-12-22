# Unreal Engine 5 통합 가이드

SynOP은 Unreal Engine `5.3.0+`용 런타임 플러그인을 **`unreal/Plugins/SynOP/`** 에 제공합니다.

---

## 1. 플러그인 구성

- `unreal/Plugins/SynOP/SynOP.uplugin` — 지원 플랫폼: `Win64`, `Linux`, `Mac`, `Android`, `IOS`
- `Source/SynOPRuntime/Public/`
  - `SynOPRuntimeModule.h` — 모듈 수명주기
  - `SynopUnrealTypes.h` — UE 타입 변환 공용 정의
  - `SynopUnrealMedia.h` — `BGRA8` 텍스처 / PCM 오디오 브리지
  - `SynopUnrealSpatial.h` — 3DGS / NeRF 공간 인터롭
  - `SynopVecEnvBridge.h` / `SynopVecEnvComponent.h` — 액터 기반 벡터화 RL 환경 컴포넌트
- `Source/ThirdParty/SynOPFFI/SynOPFFI.Build.cs` — `synop-ffi` 정적/동적 라이브러리 링크 규칙

---

## 2. 프로젝트에 적용하기

1. `cargo build -p synop-ffi --release`로 타깃 플랫폼용 네이티브 라이브러리를 빌드합니다.
2. `unreal/Plugins/SynOP/` 폴더를 UE 프로젝트의 `<Project>/Plugins/SynOP/`에 복사합니다.
3. `.uproject` 파일 또는 에디터 **Plugins** 메뉴에서 `SynOP`을 활성화하고 프로젝트를 재생성·컴파일합니다.

---

## 3. 게임 스레드 성능 유지 팁

- 렌더링·애니메이션 틱(`TickComponent`) 안에서 긴 추론을 동기 실행하지 말고, `AsyncTask` 또는 전용 워커 스레드에서 `synop-ffi` 호출을 수행한 뒤 결과만 게임 스레드로 되돌려줍니다.
- 언리얼 C++ 환경은 예외를 끄고 빌드하므로 `cpp/include/synop/expected.hpp` 기반의 `Expected<T>` 반환을 그대로 검사합니다.
