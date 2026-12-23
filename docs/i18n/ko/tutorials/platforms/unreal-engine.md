# Unreal Engine 5 통합 가이드

Unreal Engine 5 게임·시뮬레이션 프로젝트에 AI 추론과 강화학습(RL) 환경을 붙일 때는 **예외 미사용(`-fno-exceptions`) C++ 빌드 규약**과 **게임 스레드 60fps 프레임 예산**을 지켜야 합니다. SynOP은 **`unreal/Plugins/SynOP/`** 에 UE `5.3.0+`용 런타임 플러그인을 제공합니다.

---

## 1. 먼저 알아둘 핵심 용어

- **`-fno-exceptions -fno-rtti`**: 언리얼 엔진 C++ 코드는 성능을 위해 C++ 예외(`throw`/`try`)와 표준 RTTI를 끄고 컴파일합니다. SynOP의 C++20 헤더(`cpp/include/synop/expected.hpp`)는 예외 대신 `Expected<T>` 반환값으로 오류를 전달해 언리얼 빌드와 충돌하지 않습니다.
- **게임 스레드(Game Thread) vs 워커 스레드**: `TickComponent`는 매 프레임(60fps 기준 16.6ms) 안에 끝나야 합니다. 모델 추론을 게임 스레드에서 동기 실행하면 화면이 멈추므로 `AsyncTask`나 전용 워커 스레드로 분리해야 합니다.
- **벡터화 환경(`SynopVecEnvComponent`)**: 강화학습 에이전트 수십~수백 개를 언리얼 액터로 띄우고 관측·행동 버퍼를 한 번의 배치로 주고받는 컴포넌트입니다.

---

## 2. 플러그인 구조 (`unreal/Plugins/SynOP/`)

| 경로 | 역할 |
| :--- | :--- |
| `SynOP.uplugin` | UE `5.3.0+` 플러그인 매니페스트 (`Win64`, `Linux`, `Mac`, `Android`, `IOS`) |
| `Source/SynOPRuntime/Public/SynOPRuntimeModule.h` | 플러그인 모듈 초기화 및 종료 수명주기 |
| `Source/SynOPRuntime/Public/SynopUnrealTypes.h` | UE 타입(`FVector`, `FQuat`, `TArray`) ↔ SynOP 타입 변환 |
| `Source/SynOPRuntime/Public/SynopUnrealMedia.h` | `BGRA8` 텍스처 및 PCM 오디오 브리지 |
| `Source/SynOPRuntime/Public/SynopUnrealSpatial.h` | 3D Gaussian Splatting / NeRF 공간 인터롭 |
| `Source/SynOPRuntime/Public/SynopVecEnvBridge.h` · `SynopVecEnvComponent.h` | 액터 기반 벡터화 RL 환경 연동 |
| `Source/ThirdParty/SynOPFFI/SynOPFFI.Build.cs` | `synop-ffi` 정적/동적 라이브러리 링크 규칙 |

---

## 3. 프로젝트 적용 절차

### 1단계: 타깃 플랫폼용 `synop-ffi` 빌드

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
```

### 2단계: 플러그인 복사 및 활성화

1. `unreal/Plugins/SynOP/` 폴더를 UE 프로젝트의 `<Project>/Plugins/SynOP/`로 복사합니다.
2. 빌드된 `synop-ffi` 라이브러리를 `SynOPFFI.Build.cs`가 참조하는 타깃 플랫폼 바이너리 경로에 배치합니다.
3. `.uproject` 또는 에디터 **Edit → Plugins**에서 `SynOP`을 활성화하고 프로젝트 파일을 재생성·컴파일합니다.

### 3단계: 워커 스레드 비동기 추론 패턴 (C++)

```cpp
#include "Async/Async.h"
#include "synop/math_engines.hpp"

void UMyAgentComponent::RequestAsyncStep(const std::array<double, 3>& Omega) {
    TWeakObjectPtr<UMyAgentComponent> WeakThis(this);
    AsyncTask(ENamedThreads::AnyBackgroundThreadNormalTask, [WeakThis, Omega]() {
        auto Res = synop::algebra::so3_exp_map(Omega);
        AsyncTask(ENamedThreads::GameThread, [WeakThis, Res = std::move(Res)]() {
            if (!WeakThis.IsValid()) return;
            if (!Res.is_ok()) {
                UE_LOG(LogTemp, Error, TEXT("SynOP error code=%u"), Res.error().code);
                return;
            }
            // 게임 스레드에서 안전하게 회전 행렬(Res.value()) 반영
        });
    });
}
```

---

## 4. 패키징 및 성능 체크리스트

- **패키징 시 공유 라이브러리 누락 주의**: `SynOPFFI.Build.cs`의 `RuntimeDependencies`에 `.dll`/`.so`/`.dylib`가 등록되어 있어야 Shipping 패키징 결과물에 포함됩니다.
- **좌표계 변환**: Unreal은 왼손 좌표계(Z-up, cm 단위)이므로 3D 공간 연산(`SE3`, `SO3`, 3DGS)과 주고받을 때 축 부호와 단위(m ↔ cm)를 경계 한 곳에서 통일합니다.
- **실패 코드 로깅**: `Expected<T>`가 오류를 돌려줄 때는 `Res.error().code`와 `synop_last_error_utf8()`를 함께 남겨 원인 추적을 빠르게 합니다.

---

## 관련 문서

- [C++20 / C99 통합 가이드](cpp-and-c99.html)
- [Unity 통합 가이드](unity.html)
- [오류 코드와 문제 해결 사전](../../operations/error-codes-and-troubleshooting.html)
