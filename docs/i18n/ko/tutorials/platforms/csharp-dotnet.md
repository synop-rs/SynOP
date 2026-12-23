# C# / .NET 통합 가이드

`csharp/src/SynOP/`는 **`netstandard2.1`** 을 타깃으로 작성되어 있어, **ASP.NET Core 웹 API · .NET 콘솔/백엔드 서비스 · Unity(Mono 및 IL2CPP)** 양쪽에서 동일한 C# 래퍼를 그대로 사용할 수 있습니다.

---

## 1. 먼저 알아둘 핵심 용어

- **`netstandard2.1`**: `.NET 6/7/8+`과 Unity `2022.3+`가 모두 지원하는 공통 API 규격입니다. 한 번 작성한 SynOP 래퍼를 서버와 게임 클라이언트가 공유할 수 있습니다.
- **P/Invoke (`[DllImport]`)**: 관리 코드(C#)에서 Rust가 내보낸 순수 C99 함수(`libsynop_ffi`)를 직접 호출하는 메커니즘입니다.
- **`Span<T>` / `ReadOnlySpan<T>`**: 힙에 새 배열을 복사하지 않고 기존 메모리 슬라이스를 그대로 가리키는 스택 전용 뷰입니다. 대량 텐서 데이터를 넘길 때 GC(가비지 컬렉션) 스파이크를 막아 줍니다.
- **`IDisposable` (`using var`)**: 네이티브 메모리는 .NET GC가 시점을 보장하지 못하므로, `using var`로 스코프 종료 즉시 `synop_*_free`를 호출해 누수를 차단합니다.

---

## 2. 모듈 구조 (`csharp/src/SynOP/`)

| 폴더 | 역할 |
| :--- | :--- |
| `Autograd/Autograd.cs` · `Autograd/MathEngines.cs` | 역전파 `Tape`, 옵티마이저, 대수(`SO3`)·기하(`MetricTensor`)·해석(`Birkhoff`/`Simplex`) P/Invoke |
| `Hal/Hal.cs` | 하드웨어 탐색 및 디바이스 프로필 |
| `Dist/Dist.cs` | 분산 메시, `DTensor`, DType 호환성 가드 |
| `Linalg/Linalg.cs` | 선형대수 · 희소/공간 연산 |
| `Io/Io.cs` | `Safetensors` / `GGUF` 무피클 파일 입출력 |
| `Model/Model.cs`, `Serve/Serve.cs` | 모델 구성 및 Paged KV 서빙 |
| `Inspect/Inspect.cs`, `Inspect/Diagnostics.cs` | 수치 이상 감지 및 진단 리포트 |
| `Rl/Rl.cs`, `Rl/RlTrainers.cs` | 강화학습 트레이너 |
| `Translate/SynopTranslate.cs` | 중앙 허브 트랜스파일러 |

---

## 3. 빌드 · 테스트 · 호출 예제

### 1단계: 네이티브 라이브러리 빌드 및 단위 테스트

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
dotnet test csharp/tests/SynOP.Tests/SynOP.Tests.csproj
```

### 2단계: C# 코드에서 `MathEngines` 호출 예제

```csharp
using System;
using SynOP.Autograd;

public static class Program
{
    public static void Main()
    {
        // SO(3) 리 군 지수 사상 (로드리게스 공식)
        double[] rot = MathEngines.So3ExpMap(new[] { 0.2, -0.3, 0.4 });
        Console.WriteLine($"SO(3) rot[0]={rot[0]:F6}");

        // Birkhoff 이중확률 다양체 위 리만 스텝 (mHC 제약 유지)
        double[] hRes = { 0.6, 0.4, 0.4, 0.6 };
        double[] grad = { 1.0, -1.0, -0.5, 0.5 };
        double[] nextH = MathEngines.BirkhoffRiemannianStep(2, 25, hRes, grad, 0.1);
        Console.WriteLine($"row0 sum = {nextH[0] + nextH[1]:F6}");
    }
}
```

---

## 4. 프로덕션 운영 체크리스트

- **네이티브 라이브러리 경로**: Linux는 `LD_LIBRARY_PATH`, macOS는 `DYLD_LIBRARY_PATH`, Windows는 실행 파일 옆(`synop_ffi.dll`)에 네이티브 바이너리를 배치합니다.
- **ASP.NET Core 동시 요청 처리**: 모델 가중치는 싱글턴으로 공유하고, 요청별 텐서·추론 버퍼는 `using var`로 스코프 격리합니다.
- **예외 대신 상태 코드 확인**: 저수준 P/Invoke 메서드는 `SynopStatus`(`0 = OK`)를 반환하므로, 실패 시 `synop_last_error_utf8`로 상세 원인을 기록합니다.

---

## 관련 문서

- [Unity 통합 가이드](unity.html)
- [오류 코드와 문제 해결 사전](../../operations/error-codes-and-troubleshooting.html)
- [보안과 C99 ABI 경계 체크리스트](../../operations/security-and-abi-checklist.html)
