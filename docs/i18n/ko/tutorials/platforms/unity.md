# Unity 통합 가이드 (게임 앱 적용)

Unity 프로젝트에는 **`unity/Packages/com.synop.runtime/`** (UPM 패키지, 최소 지원 Unity `2022.3`)를 바로 임포트해 **GC 할당 없는(`0B GC`) 추론·강화학습 런타임**을 붙입니다.

---

## 1. UPM 패키지 추가

1. 먼저 네이티브 FFI 라이브러리를 빌드합니다.

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
```

2. Unity 에디터에서 **Window → Package Manager → + → Add package from disk...** 를 열고 `unity/Packages/com.synop.runtime/package.json`을 선택합니다.

---

## 2. 패키지 안에 포함된 Unity 전용 브리지

| 파일 (`Runtime/Unity/`) | 역할 |
| :--- | :--- |
| `SynopUnityExtensions.cs` | `NativeArray<float>` ↔ `SynOP.Core.Tensor` 무복사/유한성 검증 변환 |
| `MediaInterop.cs` | `Texture2D` (RGBA32/Color32) → NCHW `[1, 3, H, W]` 텐서, `AudioClip` → 모노 PCM `[samples]` 텐서 |
| `SpatialInterop.cs` | Unity 좌표계 ↔ 3DGS/NeRF 공간 인터롭 |
| `SynopVecEnvBehaviour.cs` | Unity 씬 안의 에이전트를 벡터화 RL 환경으로 연결하는 `MonoBehaviour` |

---

## 3. 게임 프레임에서 `Texture2D` 추론 붙이기

매 프레임 `new float[]`를 만들면 GC 스터터가 발생하므로, `Awake()`에서 스크래치 버퍼를 **한 번만** 할당하고 `using`으로 `Tensor`를 즉시 해제합니다.

전체 예제는 **`examples/unity/SynopTextureClassifier.cs`** 에 있습니다.

```csharp
using System;
using UnityEngine;
using SynOP.Core;
using SynOP.Unity;

public class SynopTextureClassifier : MonoBehaviour
{
    [SerializeField] private Texture2D inputTexture;
    private float[] _scratch;

    private void Awake()
    {
        int pixels = inputTexture.width * inputTexture.height;
        _scratch = new float[pixels * 3];
    }

    public void RunFrameInference()
    {
        var tensorRes = MediaInterop.Texture2DToNchwF32(inputTexture, _scratch, flipVertical: true);
        if (!tensorRes.IsOk)
        {
            Debug.LogWarning($"SynOP input rejected: {tensorRes.Error.Message}");
            return;
        }
        using Tensor input = tensorRes.Value;
        // 이 위치에서 모델/레이어 추론을 수행하고 UI나 게임 로직으로 결과를 전달합니다.
    }
}
```

---

## 4. Unity 배포(IL2CPP / 모바일) 체크리스트

- `Texture2D`에서 `GetRawTextureData<Color32>()`를 쓰려면 텍스처 임포트 설정에서 **Read/Write Enabled**가 켜져 있어야 합니다.
- `SynOP.Core.Tensor` 등 모든 래퍼는 반드시 `using` 또는 `OnDestroy()`에서 `Dispose()`를 호출합니다.
- IL2CPP AOT 빌드 시 플랫폼별 네이티브 바이너리(`.dll`, `.so`, `.dylib`, `.xcframework`)를 `Plugins/<Platform>/`에 배치합니다.
- 무거운 추론을 매 프레임 메인 스레드에 올리지 말고, 일정 주기 실행 또는 백그라운드 워커 스레드 분리를 권장합니다.
