# C# / .NET 통합 가이드

`csharp/src/SynOP/`는 **`netstandard2.1;net8.0`** 멀티 타깃으로 작성되어 있어, **ASP.NET Core 웹 API · .NET 8 콘솔/백엔드 서비스 · Unity(Mono 및 IL2CPP AOT)** 양쪽에서 동일한 C# 래퍼를 그대로 사용할 수 있습니다.

---

## 1. 무종속성 원칙 검증 항목

| 검증 항목 | 계약 및 확인 근거 |
| :--- | :--- |
| **NuGet 런타임 패키지** | **0개** (`csharp/src/SynOP/SynOP.csproj`에 `<PackageReference>` 없음) |
| **네이티브 연동** | 순수 C99 `libsynop_ffi` 직접 P/Invoke (`(UNITY_IOS \|\| UNITY_WEBGL) && !UNITY_EDITOR`에서는 `[DllImport("__Internal")]` 정적 링크 자동 전환) |
| **POD 크기 잠금** | `csharp/tests/SynOP.Tests`에서 `Unsafe.SizeOf<T>()`로 C99 POD 바이트 크기를 1:1 검증 |
| **엄격 컴파일** | `<Nullable>enable</Nullable>`, `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>`, C# 9.0 호환 |

---

## 2. 먼저 알아둘 핵심 용어

- **`netstandard2.1`**: `.NET 6/7/8+`과 Unity `2022.3+`가 모두 지원하는 공통 API 규격입니다. 한 번 작성한 SynOP 래퍼를 서버와 게임 클라이언트가 공유할 수 있습니다.
- **P/Invoke (`[DllImport]`)**: 관리 코드(C#)에서 Rust가 내보낸 순수 C99 함수(`libsynop_ffi`)를 직접 호출하는 메커니즘입니다.
- **`Span<T>` / `ReadOnlySpan<T>`**: 힙에 새 배열을 복사하지 않고 기존 메모리 슬라이스를 그대로 가리키는 스택 전용 뷰입니다. 대량 텐서 데이터를 넘길 때 GC(가비지 컬렉션) 스파이크를 막아 줍니다.
- **`IDisposable` (`using var`)**: 네이티브 메모리는 .NET GC가 시점을 보장하지 못하므로, `using var`로 스코프 종료 즉시 `synop_*_free`를 호출해 누수를 차단합니다.

---

## 3. 모듈 구조 (`csharp/src/SynOP/`) 및 최신 핵심 API 요약표

| 영역 | 폴더 · 클래스 | 주요 API |
| :--- | :--- | :--- |
| **텐서 · 수치 안전성** | `Core/Tensor.cs`, `Core/TypedTensor.cs`, `Safety/DomainScalars.cs` | `Tensor.FromF32`, `TypedTensorOps.FromF32Finite`, `TypedTensorOps.CausalMaskF32`, `TypedTensorOps.ApplyAdditiveMask`, `.SoftmaxMaskSafe()`, `SynopSafety` |
| **양자화 · FP8 · 하이브리드 루프** | `Compute/Compute.cs` (`SynopCompute`) | `QuantizeFp8E4M3`, `Fp8ScaledLinear`, `FusedResidualRmsNorm`, `FusedSiluMul`, `GgufPackQ4K`, `GgufLinear`, `GroupInt4Pack`, `GroupInt4Linear`, `GatedDeltaProductRecurrence`, `AdaLnRmsNorm`, `AdaptiveDeltaStateUpdate` |
| **NAVER DLoop · `PerLoop`/`LastLoop` KV** | `Nn/Nn.cs` (`NnUtils`), `Serve/Serve.cs` (`ServeRuntime`) | `NnUtils.DLoopStageConfidence` (`DLoopConfidenceMetric`), `ServeRuntime.RecurrentKvEffectiveSlots` (`RecurrentKvCacheMode.PerLoop \| LastLoop`) |
| **보정 의사결정 · 에스컬레이션** | `Serve/Serve.cs` (`ServeRuntime`) | `FitTemperatureNewton`, `ScoreDecisionCandidates`, `ComputeCalibrationMetrics`, `EvaluateEscalationGate` |
| **RLCD · 탄력적 깊이 증류 · RL** | `Rl/Rl.cs` (`RlOps`), `Rl/RlTrainers.cs` | `CalibratedDecisionLoss`, `RlcdReward`, `PpoClipLossMasked`, `CispoLossMasked`, `GspoLossMasked`, `DistillDepthStep`, 20개 IL2CPP AOT 라이브 트레이너 |
| **6대 멀티모달 · 루프 디퓨전 · ASR · 피지컬 AI (15심볼)** | `SynopCompute`, `NnUtils`, `RlOps` | `RadialSpatiotemporalAttn`, `Svg2SemanticBlockSparseAttn`, `SageSmoothQuantAttn`, `TdtTransducerForwardLoss`/`TdtGreedyDecode`, `FastDctActionEncode`/`Decode`, `RtcBlendPrefixInpaint`, `LatentCycleShiftFrames`, `MeanFlowStep`, `ShortcutScfmStep`, `GrpoGuardRegulatedRatio`, `NegativeWerReward`, `ReinFlowStepLoss`, `FqlStep` |
| **자동미분 · 수학 · 분산 · 입출력 · 진단** | `Autograd/`, `Hal/`, `Dist/`, `Linalg/`, `Io/`, `Model/`, `Inspect/` | `MathEngines.So3ExpMap`, `MathEngines.BirkhoffRiemannianStep`, `DeviceMesh`, `Safetensors`/`GGUF`, `Diagnostics` |
| **중앙 허브 트랜스파일러** | `Translate/SynopTranslate.cs` (`SynopTranslationHub`) | `SupportedDialectsJson`, `TranspileHfConfigJson`, `WeaveAllJson`, `TranslateSymbolThroughHubJson` |

---

## 4. 빌드 · 테스트 · 실행 예제

저장소의 실행 예제:
- .NET 8 콘솔 End-to-End 예제: [`examples/csharp/Program.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/csharp/Program.cs)
- Unity 무할당 `Texture2D` 추론 예제: [`examples/unity/SynopTextureClassifier.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopTextureClassifier.cs)

### 1단계: 네이티브 라이브러리 빌드 및 단위 테스트

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln -c Release

# .NET 8 퀵스타트 실행
LD_LIBRARY_PATH=$PWD/target/release CUDA_VISIBLE_DEVICES= dotnet run --project examples/csharp/SynopQuickstart.csproj -c Release
```

### 2단계: 복사·실행 가능한 End-to-End 예제 (C# / .NET 8)

```csharp
using System;
using SynOP.Autograd;
using SynOP.Compute;
using SynOP.Core;
using SynOP.Nn;
using SynOP.Rl;
using SynOP.Serve;
using SynOP.Translate;

public static class Program
{
    public static void Main()
    {
        // 1. 인과 마스크 수치 안전성: Finite + MaskSafe -> MaskSafe -> SoftmaxMaskSafe -> Finite
        using var fin = TypedTensorOps.FromF32Finite(
            stackalloc float[] { 1.0f, 2.0f, 0.5f, 1.5f },
            stackalloc long[] { 2, 2 }).Unwrap();
        using var mask = TypedTensorOps.CausalMaskF32(2).Unwrap();
        using var masked = TypedTensorOps.ApplyAdditiveMask(fin, mask).Unwrap();
        using var probs = masked.SoftmaxMaskSafe().Unwrap();

        // 2. Layer 1 FP8 E4M3 양자화 및 ScaledLinear
        float[] wData = new float[64];
        for (int i = 0; i < wData.Length; i++) wData[i] = ((i % 11) - 5) * 0.05f;
        float[] xData = new float[32];
        Array.Fill(xData, 0.25f);
        using var w = Tensor.FromF32(wData, stackalloc long[] { 2, 32 }).Unwrap();
        using var x = Tensor.FromF32(xData, stackalloc long[] { 1, 32 }).Unwrap();
        using var fp8 = SynopCompute.QuantizeFp8E4M3(w, perChannel: true).Unwrap();
        using var yFp8 = SynopCompute.Fp8ScaledLinear(x, fp8.WeightFp8, fp8.Scale).Unwrap();

        // 3. NAVER DLoop 신뢰도 & LastLoop KV 슬롯
        float dloopConf = NnUtils.DLoopStageConfidence(
            stackalloc float[] { 0.92f, 0.88f, 0.95f },
            DLoopConfidenceMetric.SumLogProb).Unwrap();
        nuint kvSlots = ServeRuntime.RecurrentKvEffectiveSlots(RecurrentKvCacheMode.LastLoop, 4).Unwrap();

        // 4. Layer 5 보정 의사결정 & 에스컬레이션 게이트
        double temp = ServeRuntime.FitTemperatureNewton(
            stackalloc double[] { 2.5, -0.5, -0.2, 2.0 },
            2, 2, stackalloc nuint[] { 0, 1 }, 64).Unwrap();
        var dec = ServeRuntime.ScoreDecisionCandidates(stackalloc double[] { 2.2, -0.3 }, temp).Unwrap();
        var gate = ServeRuntime.EvaluateEscalationGate(dec.Probabilities, 0.70, 0.15, 0.65).Unwrap();

        // 5. Layer 6 RLCD 손실·보상 & 탄력적 깊이 증류
        var rlcd = RlOps.CalibratedDecisionLoss(
            stackalloc double[] { 2.2, -0.3 }, 0, ProperScoringRule.Hybrid,
            stackalloc double[] { 1.9, -0.1 }, 0.05, temp).Unwrap();
        double reward = RlOps.RlcdReward(rlcd.Probabilities, 0, ProperScoringRule.Brier).Unwrap();
        var dd = RlOps.DistillDepthStep(
            stackalloc double[] { 0.6, 1.4, -0.2 },
            stackalloc double[] { 0.5, 1.9, -0.4 },
            studentDepth: 1, teacherDepth: 2, maxLoops: 4,
            targetToken: 1, ceWeight: 0.25).Unwrap();

        // 6. 리 군 SO(3) / Birkhoff 다양체 & 중앙 허브 규칙
        double[] rot = MathEngines.So3ExpMap(new[] { 0.2, -0.3, 0.4 });
        string hubRule = SynopTranslationHub.TranslateSymbolThroughHubJson(
            "pytorch", "F.silu", "jax_flax_linen").Unwrap();

        Console.WriteLine(
            $"dloop={dloopConf:F4} kvSlots={kvSlots} fastAccept={gate.FastAccepted} " +
            $"conf={dec.Summary.Confidence:F3} rlcd={rlcd.Summary.TotalLoss:F4} reward={reward:F4} " +
            $"ddAccept={dd.Summary.SelfSpecAcceptProb:F3} rot0={rot[0]:F4} hub={hubRule}");
    }
}
```

---

## 5. 프로덕션 운영 체크리스트

- **네이티브 라이브러리 경로**: Linux는 `LD_LIBRARY_PATH`, macOS는 `DYLD_LIBRARY_PATH`, Windows는 실행 파일 옆(`synop_ffi.dll`)에 네이티브 바이너리를 배치합니다.
- **ASP.NET Core 동시 요청 처리**: 모델 가중치는 싱글턴으로 공유하고, 요청별 텐서·추론 버퍼는 `using var`로 스코프 격리합니다.
- **Unity IL2CPP 콜백**: 인스턴스 람다를 네이티브 함수 포인터로 넘기지 말고 정적 `[AOT.MonoPInvokeCallback]` 트램폴린과 `GCHandle`을 사용합니다.
- **예외 대신 상태 코드 확인**: 저수준 P/Invoke 메서드는 `SynopStatus`(`0 = OK`)를 반환하므로, 실패 시 `synop_last_error_utf8`로 상세 원인을 기록합니다.

---

## 관련 문서

- [Unity 통합 가이드](unity.html)
- [08 — 다중 언어 네이티브 연동 및 게임·모바일 엔진](../../guides/08-polyglot-interop-and-engines.html)
- [멀티모달 · 루프 디퓨전 · Intern-S2-Mobius 및 피지컬 AI 핵심 개념](../../concepts/multimodal-looped-diffusion-and-physical-ai.html)
- [오류 코드와 문제 해결 사전](../../operations/error-codes-and-troubleshooting.html)
- [보안과 C99 ABI 경계 체크리스트](../../operations/security-and-abi-checklist.html)
