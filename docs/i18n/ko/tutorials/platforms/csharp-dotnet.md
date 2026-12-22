# C# / .NET 통합 가이드

`csharp/src/SynOP/`는 `netstandard2.1`을 타깃으로 하여 Unity와 일반 `.NET` 콘솔·웹 API(ASP.NET Core) 양쪽에서 동일한 C# 래퍼를 제공합니다.

---

## 모듈 구조 (`csharp/src/SynOP/`)

| 폴더 | 역할 |
| :--- | :--- |
| `Hal/Hal.cs` | 하드웨어 탐색 및 디바이스 프로필 |
| `Dist/Dist.cs` | 분산 메시, `DTensor`, DType 호환성 가드 |
| `Linalg/Linalg.cs` | 선형대수 · 희소/공간 연산 |
| `Io/Io.cs` | `Safetensors` / `GGUF` 파일 입출력 |
| `Model/Model.cs`, `Serve/Serve.cs` | 모델 구성 및 서빙 |
| `Inspect/Inspect.cs`, `Inspect/Diagnostics.cs` | 수치 이상 감지 및 HTML/JSON 진단 |
| `Rl/Rl.cs`, `Rl/RlTrainers.cs` | 강화학습 트레이너 |
| `Translate/SynopTranslate.cs` | 중앙 허브 트랜스파일러 |

---

## 빌드 및 테스트

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
dotnet test csharp/tests/SynOP.Tests/SynOP.Tests.csproj
```

---

## 무복사 `Span<T>` 사용 원칙

- 대량 데이터를 주고받을 때는 배열을 매번 새로 복제하지 않고 `ReadOnlySpan<float>` / `Span<float>` 오버로드를 우선 사용합니다.
- 모든 네이티브 리소스 래퍼는 `IDisposable`을 구현하므로 `using var` 선언으로 즉시 해제합니다.
