# Go 1.22+ (cgo) 통합 가이드

`github.com/synop-rs/SynOP/go` (`go/synop`)는 Go 1.22+ 표준 라이브러리와 `cgo`만으로 SynOP의 순수 ISO C99 ABI(`libsynop_ffi`, `cpp/include/synop/synop_c*.h` + `generated/include/synop_abi.h`)를 직접 호출하는 프로덕션 바인딩입니다. **220개 Go API 심볼**로 **116개 검증된 C99 FFI 심볼**을 감싸며 외부 Go 모듈 의존성이 전혀 없습니다.

---

## 1. 무종속성 원칙 검증 항목

| 검증 항목 | 계약 및 확인 근거 |
| :--- | :--- |
| **외부 Go 모듈** | **0개** (`go/go.mod`에 `module github.com/synop-rs/SynOP/go`와 `go 1.22`만 선언, `require` 블록 없음) |
| **네이티브 브리지** | 순수 ISO C99 헤더(`cpp/include/synop/synop_c*.h`) + `libsynop_ffi` 직접 링크 (중간 C++ 글루·외부 SDK 없음) |
| **패닉 격리** | 모든 C99 호출이 Rust `PanicFirewall`(`ffi_guard`) 안에서 실행되어 Go 런타임으로 unwinding되지 않음 |
| **메모리 소유권** | 모든 불투명 핸들이 `io.Closer` + `runtime.SetFinalizer` + `runtime.KeepAlive` 삼중 안전망 적용 |

---

## 2. 빌드 · 테스트 · 퀵스타트 실행

전제 조건: Rust 툴체인(`cargo`), Go 1.22+ (`CGO_ENABLED=1`), C99 컴파일러(`gcc` 또는 `clang`).

```bash
# 1. Rust C99 공유 라이브러리 빌드 (릴리스 권장)
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release

# 2. Go 전체 단위·ABI·동등성 테스트 실행
cd go && CUDA_VISIBLE_DEVICES= go test -v ./...

# 3. 퀵스타트 End-to-End 예제 실행
cd go && CUDA_VISIBLE_DEVICES= go run ./examples/quickstart
```

> 배포 바이너리를 리포 밖에서 실행할 때는 공유 라이브러리 경로를 지정합니다: Linux는 `LD_LIBRARY_PATH=$PWD/target/release`, macOS는 `DYLD_LIBRARY_PATH=$PWD/target/release`, Windows는 실행 파일 옆에 `synop_ffi.dll`을 배치합니다.

---

## 3. OS 스레드 고정 TLS 오류 모델 (`runtime.LockOSThread`)

Go의 고루틴은 스케줄러에 의해 언제든 다른 OS 스레드로 이동할 수 있는 M:N 모델입니다. 반면 `libsynop_ffi`의 `PanicFirewall`은 1032B `ErrorSlot`을 OS 스레드 로컬(TLS)에 기록합니다.

`go/synop/errors.go`의 `checkFFI`는 모든 C99 FFI 호출과 이어지는 `synop_last_error_utf8()` 조회를 하나의 `runtime.LockOSThread()` / `defer runtime.UnlockOSThread()` 구간에 고정해 스레드 전환으로 인한 오류 메시지 유실을 원천 차단합니다.

- 반환 오류는 구조화된 `*synop.Error` 타입(`Status`, `Message`)입니다.
- Go 표준 `errors.Is` 센티널 매칭을 지원합니다: `synop.ErrNullPointer`, `synop.ErrInvalidArg`, `synop.ErrNonFinite`, `synop.ErrOutOfDomain`, `synop.ErrCompute`, `synop.ErrRL`, `synop.ErrPanic`.

```go
if _, err := synop.NewFiniteTensorFromFloat32([]float32{float32(math.NaN())}, []int64{1}); errors.Is(err, synop.ErrNonFinite) {
    fmt.Println("비유한 입력 차단:", err)
}
```

---

## 4. `io.Closer` + `SetFinalizer` RAII 수명 관리

네이티브 Rust 메모리를 소유하는 모든 Go 핸들(`*synop.Tensor`, `*synop.FiniteTensor`, `*synop.MaskSafeTensor`, `*synop.DecodeGraphBucketRunner`)은 아래 3단계 수명 계약을 따릅니다.

1. **결정론적 해제 (`defer handle.Close()`)**: `io.Closer`를 구현하며 `Close()`는 멱등(idempotent)하고 `nil` 리시버에도 안전합니다. HTTP 요청 핸들러·루프 내부에서는 반드시 `defer handle.Close()`로 즉시 해제합니다.
2. **GC 안전망 (`runtime.SetFinalizer`)**: 호출자가 `Close()`를 누락하더라도 GC 수집 시 `synop_*_free`를 호출하고, 정상 `Close()` 시에는 파이널라이저를 즉시 해제합니다.
3. **FFI 호출 중 생존 보장 (`runtime.KeepAlive`)**: 모든 C99 호출이 끝날 때까지 Go 핸들이 조기 수집되지 않도록 `defer runtime.KeepAlive(...)`로 고정합니다.

---

## 5. 최신 핵심 API 요약표 (`package synop`, 116개 C99 FFI 심볼)

| 영역 | 주요 Go API (`go/synop/*.go`) | 비고 |
| :--- | :--- | :--- |
| **메타데이터 · 오류** (`cgo.go`, `errors.go`) | `Version`, `ABIVersion`, `CoreOpCount`, `TargetBackends`, `LastErrorCode`, `ClearLastError`, `*Error` | `runtime.LockOSThread` TLS 고정, `errors.Is` 센티널 |
| **텐서 · 수치 안전성** (`tensor.go`, `safety.go`) | `NewTensorFromFloat32/64/Int64`, `Zeros`, `Ones`, `Add`, `Sub`, `Mul`, `Matmul`, `Softmax`, `NewFiniteTensorFromFloat32`, `NewMaskSafeTensorFromFloat32`, `CausalMaskF32`, `ApplyAdditiveMask`, `SoftmaxMaskSafe`, `NumericStatus`, `ClipAndVerifyGrads` | `Finite` + `MaskSafe` -> `MaskSafe` -> `SoftmaxMaskSafe` -> `Finite` |
| **양자화 · FP8 · 융합 · 하이브리드 루프** (`compute.go`) | `QuantizeFp8E4M3`, `Fp8ScaledLinear`, `FusedResidualRmsNorm`, `FusedSiluMul`, `PackGgufQ4K`, `PackGgufQ80`, `GgufLinear`, `GgufDequantize`, `PackGroupInt4`, `GroupInt4Linear`, `GatedDeltaProductRecurrence`, `AdalnRmsnorm`, `AdaptiveDeltaStateUpdate` | FP8/GGUF/INT4 추론 + Householder GDP·AdaLN·Adaptive-Delta |
| **NAVER DLoop · `PerLoop`/`LastLoop` KV** (`serve.go`) | `DLoopStageConfidence` (`DLoopSumLogProb`, `DLoopMeanLogProb`, `DLoopProductProb`), `RecurrentKvEffectiveSlots` (`RecurrentKvPerLoop`, `RecurrentKvLastLoop`), `DecodeGraphBucketRunner` | 추측 신뢰도 게이팅 및 1-슬롯 `LastLoop` KV 정책 |
| **보정 의사결정 · 에스컬레이션** (`serve.go`) | `FitTemperatureNewton`, `ScoreDecisionCandidates`, `ComputeCalibrationMetrics`, `EvaluateEscalationGate` | Newton-Raphson 온도 보정, ECE/MCE/Brier/NLL, System-1/2 게이트 |
| **RLCD · 탄력적 깊이 증류 · RL** (`rl.go`) | `CalibratedDecisionLoss`, `RlcdReward`, `GrpoAdvantages`, `PpoClipLossMasked`, `CispoLossMasked`, `GspoLossMasked`, `DpoLoss`, `DepthDistillationStep`, `DepthDistillationConfig` (`DepthDistillLadder`/`DepthDistillTopTeacher`) | 56B `SynopDepthDistillationResult` · 80B `SynopRlCalibratedLossResult` |
| **6대 멀티모달 · 루프 디퓨전 · ASR · 피지컬 AI** (`multimodal_frontier.go`) | `RadialSpatiotemporalAttn`, `Svg2SemanticBlockSparseAttn`, `SageSmoothQuantAttn`, `TdtTransducerForwardLoss`, `TdtGreedyDecode`, `FastDctActionEncode`, `FastDctActionDecode`, `RtcBlendPrefixInpaint`, `LatentCycleShiftFrames`, `MeanFlowStep`, `ShortcutScfmStep`, `GrpoGuardRegulatedRatio`, `NegativeWerReward`, `ReinFlowStepLoss`, `FqlStep` | 15개 신규 C99 FFI 심볼 + 8종 POD 완전 래핑 (`runtime.LockOSThread()` TLS 고정) |
| **중앙 허브 트랜스파일러** (`translate.go`) | `SupportedDialectsJSON`, `SupportedHFFamiliesJSON`, `IngestHFConfig`, `PurifyAndVerify`, `TranspileIR`, `TranspileHFConfig`, `WeaveAll`, `BuildWeightPlan`, `Transpose2DF32`, `SplitFusedQKVF32`, `VerifyEquivalenceF32`, `CertifyModelHub`, `SymbolThroughHubJSON`, `KwargThroughHubJSON` | 20개 C99 심볼 100% 패리티 |

---

## 6. 복사·실행 가능한 End-to-End 예제

저장소의 실행 예제 파일은 [`go/examples/quickstart/main.go`](https://github.com/synop-rs/SynOP/blob/main/go/examples/quickstart/main.go)에 있습니다. 아래 코드는 수치 안전성, FP8 선형 계층, DLoop/`LastLoop` KV, 보정 의사결정, RLCD·탄력적 깊이 증류, 중앙 허브 규칙 조회를 한 번에 검증합니다.

```go
package main

import (
	"fmt"
	"log"

	"github.com/synop-rs/SynOP/go/synop"
)

func main() {
	// 1. 인과 마스크 수치 안전성: Finite + MaskSafe -> MaskSafe -> SoftmaxMaskSafe -> Finite
	scores, err := synop.NewFiniteTensorFromFloat32(
		[]float32{0.5, 1.2, -0.3, 0.1, 0.8, 0.4, -0.2, 0.3, 1.5},
		[]int64{3, 3},
	)
	if err != nil {
		log.Fatal(err)
	}
	defer scores.Close()

	mask, err := synop.CausalMaskF32(3)
	if err != nil {
		log.Fatal(err)
	}
	defer mask.Close()

	masked, err := synop.ApplyAdditiveMask(scores, mask)
	if err != nil {
		log.Fatal(err)
	}
	defer masked.Close()

	probs, err := masked.SoftmaxMaskSafe()
	if err != nil {
		log.Fatal(err)
	}
	defer probs.Close()

	// 2. Layer 1 FP8 E4M3 양자화 및 ScaledLinear
	wData := make([]float32, 2*32)
	xData := make([]float32, 1*32)
	for i := range wData {
		wData[i] = float32((i%11)-5) * 0.05
	}
	for i := range xData {
		xData[i] = float32((i%7)-3) * 0.1
	}
	w, err := synop.NewTensorFromFloat32(wData, []int64{2, 32})
	if err != nil {
		log.Fatal(err)
	}
	defer w.Close()
	x, err := synop.NewTensorFromFloat32(xData, []int64{1, 32})
	if err != nil {
		log.Fatal(err)
	}
	defer x.Close()

	wFp8, wScale, err := synop.QuantizeFp8E4M3(w, true)
	if err != nil {
		log.Fatal(err)
	}
	defer wFp8.Close()
	defer wScale.Close()

	yFp8, err := synop.Fp8ScaledLinear(x, wFp8, wScale, false, nil)
	if err != nil {
		log.Fatal(err)
	}
	defer yFp8.Close()
	yVals, _ := yFp8.ToFloat32()

	// 3. NAVER DLoop 신뢰도 & LastLoop KV 슬롯 정책
	dloopConf, err := synop.DLoopStageConfidence([]float32{0.92, 0.88, 0.95}, synop.DLoopSumLogProb)
	if err != nil {
		log.Fatal(err)
	}
	kvSlots, err := synop.RecurrentKvEffectiveSlots(synop.RecurrentKvLastLoop, 4)
	if err != nil {
		log.Fatal(err)
	}

	// 4. Layer 5 보정 의사결정 & System-1/2 에스컬레이션 게이트
	temp, err := synop.FitTemperatureNewton(
		[]float64{2.5, -0.5, -0.2, 2.0}, 2, 2, []int{0, 1}, 64,
	)
	if err != nil {
		log.Fatal(err)
	}
	decProbs, summary, err := synop.ScoreDecisionCandidates([]float64{2.2, -0.3}, temp, nil)
	if err != nil {
		log.Fatal(err)
	}
	gate, err := synop.EvaluateEscalationGate(decProbs, 0.70, 0.15, 0.65)
	if err != nil {
		log.Fatal(err)
	}

	// 5. Layer 6 RLCD 손실 & 탄력적 깊이 증류 (Elastic Depth Distillation)
	rlcdProbs, _, rlcdRes, err := synop.CalibratedDecisionLoss(
		[]float64{2.2, -0.3}, []float64{1.9, -0.1}, 0, synop.ScoringHybrid, 0.05, temp,
	)
	if err != nil {
		log.Fatal(err)
	}
	reward, err := synop.RlcdReward(rlcdProbs, 0, synop.ScoringBrier)
	if err != nil {
		log.Fatal(err)
	}
	_, ddRes, err := synop.DepthDistillationStep(
		[]float64{0.6, 1.4, -0.2}, []float64{0.5, 1.9, -0.4}, nil,
		1, 1, 2, 4, 1.0,
		synop.DepthDistillLadder, synop.DepthDistillForwardKL,
		1.0, 0.25, 0.0,
	)
	if err != nil {
		log.Fatal(err)
	}

	// 6. SynOP 중앙 허브 심볼 매핑
	ruleJSON, err := synop.SymbolThroughHubJSON("pytorch", "F.silu", "jax_flax_linen")
	if err != nil {
		log.Fatal(err)
	}

	fmt.Printf("fp8=%v dloop=%.4f kv_slots=%d fast_accept=%v conf=%.3f rlcd=%.4f reward=%.4f dd_accept=%.3f hub=%s\n",
		yVals, dloopConf, kvSlots, gate.FastAccepted, summary.Confidence,
		rlcdRes.TotalLoss, reward, ddRes.SelfSpecAcceptProb, ruleJSON)
}
```

---

## 관련 문서

- [C++20 및 C99 통합 가이드](cpp-and-c99.html)
- [08 — 다중 언어 네이티브 연동 및 게임·모바일 엔진](../../guides/08-polyglot-interop-and-engines.html)
- [보정 의사결정과 RLCD 핵심 개념](../../concepts/calibrated-decisions-and-rlcd.html)
- [루프 모델과 DLoop 가속 핵심 개념](../../concepts/looped-models-and-dloop-acceleration.html)
- [멀티모달 · 루프 디퓨전 · Intern-S2-Mobius 및 피지컬 AI 핵심 개념](../../concepts/multimodal-looped-diffusion-and-physical-ai.html)
- [오류 코드와 문제 해결 사전](../../operations/error-codes-and-troubleshooting.html)
- [보안과 C99 ABI 경계 체크리스트](../../operations/security-and-abi-checklist.html)
