# SynOP Go Binding (`github.com/synop-rs/SynOP/go`)

Production-grade, zero-dependency Go 1.22+ `cgo` bindings over SynOP's pure ISO C99 ABI (`libsynop_ffi`, **124 verified C99 FFI symbols**).

## Features

- **PanicFirewall & Thread-Safe Errors (`errors.go`)**: Every FFI call pins the goroutine OS thread across the call and thread-local `synop_last_error_utf8()` extraction, exposing structured `*synop.Error` values compatible with `errors.Is(err, synop.ErrNonFinite)`.
- **RAII Handles (`tensor.go`, `serve.go`)**: `Tensor` (F32/F64/I64/I32 ingress & readback), `FiniteTensor`, `MaskSafeTensor`, and `DecodeGraphBucketRunner` implement `io.Closer` with idempotent `Close()`, `runtime.SetFinalizer` safety nets, and `runtime.KeepAlive` guards across every C call.
- **Type-Guided Numerical Safety (`safety.go`)**: `FiniteTensor` (`!NaN && !±Inf`), `MaskSafeTensor` (`-Inf` allowed for attention masks), purifying `SoftmaxMaskSafe`, domain scalar validators, 4-byte `NumericStatus` latch inspection, and fused `ClipAndVerifyGrads`.
- **Layer 1 Quantized, FP8, Fused Decode & Dory 2.0 Hybrid-Loop Ops (`compute.go`)**: `QuantizeFp8E4M3`, `Fp8ScaledLinear`, `FusedResidualRmsNorm`, `FusedSiluMul`, `PackGgufQ4K`, `PackGgufQ80`, `GgufLinear`, `GgufDequantize`, `PackGroupInt4`, `GroupInt4Linear`, Householder `GatedDeltaProductRecurrence` (GDP), `AdalnRmsnorm`, and `AdaptiveDeltaStateUpdate`.
- **CuTe Swizzle, Composable EVT Matmul & SubCubic-LLM (`arXiv:2612.40290`, `subcubic_evt.go`)**: `CuteSwizzleOffset`, `EvtMatmul` (`EvtActivationKind`: `None`, `Relu`, `Gelu`, `Silu`, `SwiGluInterleaved`, optional bias/residual and IEEE BF16 rounding), `SubCubicSelectPlan` (`SubCubicConfig`, `DefaultSubCubicConfig`, `SubCubicPlanResult`, `SubCubicRecursionMode`, `SubCubicPrecisionMode`), `SubCubicMatmul`, `SubCubicMatmulSwigluFused`, and `SubCubicDyadicEvictionOrder`.
- **Layer 3/5 Calibrated Serving, Escalation, NAVER DLoop & Recurrent KV Policy (`serve.go`)**: `ScoreDecisionCandidates`, `ComputeCalibrationMetrics`, `FitTemperatureNewton`, `EvaluateEscalationGate`, `DecodeGraphBucketRunner`, NAVER DLoop confidence gating (`DLoopStageConfidence` with `DLoopSumLogProb`, `DLoopMeanLogProb`, `DLoopProductProb`), and Dory 2.0 recurrent KV-cache slot policy (`RecurrentKvEffectiveSlots` with `RecurrentKvPerLoop`, `RecurrentKvLastLoop`).
- **Layer 6 Universal RL, RLCD, Masked Surrogates & Elastic Depth Distillation (`rl.go`)**: `GrpoAdvantages`, `CalibratedDecisionLoss`, `RlcdReward`, `PpoClipLossMasked`, `CispoLossMasked`, `GspoLossMasked`, `DpoLoss`, and model-agnostic Elastic Depth Distillation (`DepthDistillationStep` & `DepthDistillationConfig` over `DepthDistillLadder` / `DepthDistillTopTeacher` and `ForwardKL` / `ReverseKL` / `JensenShannon` / `SkewKL`).
- **6-Domain Multimodal Frontier & Physical AI Primitives (`multimodal_frontier.go`)**:
  - **Video / Multimodal Sparse & Quantized Attention**: `RadialSpatiotemporalAttn`, `Svg2SemanticBlockSparseAttn`, `SageSmoothQuantAttn`.
  - **Speech Transducer (TDT)**: `TdtTransducerForwardLoss`, `TdtGreedyDecode`.
  - **Robotics / Action Chunking & Looped Diffusion**: `FastDctActionEncode`, `FastDctActionDecode`, `RtcBlendPrefixInpaint`, `LatentCycleShiftFrames`.
  - **Multimodal Distillation & Physical AI RL**: `MeanFlowStep`, `ShortcutScfmStep`, `GrpoGuardRegulatedRatio` (`GrpoGuardConfig`), `NegativeWerReward`, `ReinFlowStepLoss` (`ReinFlowConfig`, `KLKind`), and `FqlStep` (`FqlConfig`).
- **SynOP Central Hub Transpiler (`translate.go`)**: Full 20-symbol parity for HuggingFace config ingestion, DialectVerifier purification, 7-dialect `WeaveAll`, weight remap plans, layout conversions (2D, OIHW/HWIO, QKV, RoPE), numerical equivalence oracle, live hub certification, and `RewriteRegistry`.

## API & C99 FFI Symbol Surface (124 Symbols)

| File | Scope | Key Go APIs | C99 FFI Symbols |
| :--- | :--- | :--- | :---: |
| `cgo.go` | Metadata & ABI introspection | `Version`, `ABIVersion`, `CoreOpCount`, `TargetBackends` | 6 |
| `errors.go` | PanicFirewall error propagation | `Status`, `Error`, `LastErrorCode`, `ClearLastError` | 3 |
| `tensor.go` | RAII `Tensor` lifecycle & core ops | `NewTensorFromFloat32/64/Int64/Int32`, `ToFloat32/64/Int64/Int32`, `Zeros`, `Ones`, `Add`, `Sub`, `Mul`, `Matmul`, `Softmax` | 21 |
| `safety.go` | Type-guided numerical safety | `FiniteTensor`, `MaskSafeTensor`, `CausalMaskF32`, `NumericStatus`, `ClipAndVerifyGrads` | 21 |
| `compute.go` | Quantized/FP8/Fused Decode + Dory 2.0 | `QuantizeFp8E4M3`, `GgufLinear`, `GroupInt4Linear`, `GatedDeltaProductRecurrence`, `AdalnRmsnorm`, `AdaptiveDeltaStateUpdate` | 13 |
| `subcubic_evt.go` | CuTe Swizzle, EVT & SubCubic-LLM (`arXiv:2612.40290`) | `CuteSwizzleOffset`, `EvtMatmul`, `SubCubicSelectPlan`, `SubCubicMatmul`, `SubCubicMatmulSwigluFused`, `SubCubicDyadicEvictionOrder` | 6 |
| `serve.go` | Calibrated Serving, DLoop & LastLoop KV | `ScoreDecisionCandidates`, `EvaluateEscalationGate`, `DecodeGraphBucketRunner`, `DLoopStageConfidence`, `RecurrentKvEffectiveSlots` | 11 |
| `rl.go` | Universal RL, RLCD & Depth Distillation | `GrpoAdvantages`, `CalibratedDecisionLoss`, `Ppo/Cispo/GspoLossMasked`, `DpoLoss`, `DepthDistillationStep` | 8 |
| `multimodal_frontier.go` | 6-Domain Multimodal & Physical AI | `RadialSpatiotemporalAttn`, `Svg2SemanticBlockSparseAttn`, `SageSmoothQuantAttn`, `TdtTransducerForwardLoss`, `TdtGreedyDecode`, `FastDctActionEncode/Decode`, `RtcBlendPrefixInpaint`, `LatentCycleShiftFrames`, `MeanFlowStep`, `ShortcutScfmStep`, `GrpoGuardRegulatedRatio`, `NegativeWerReward`, `ReinFlowStepLoss`, `FqlStep` | 15 |
| `translate.go` | Central Hub Transpiler | `IngestHFConfig`, `TranspileIR`, `WeaveAll`, `PurifyAndVerify`, `CertifyModelHub`, `RewriteRegistry` | 20 |
| **Total** | **Zero external Go dependencies** | **All modules in `package synop`** | **124** |

## CuTe Swizzle, Composable EVT & SubCubic-LLM Example

```go
// Exact involutive CuTe SMEM Swizzle<3, 3, 3>
swz, err := synop.CuteSwizzleOffset(3, 3, 3, 64)

// Composable EVT Matmul: SiLU(0.75 * (A @ B) + 1.25 * residual + bias)
evtOut, err := synop.EvtMatmul(a, b, false, bias, residual, 0.75, 1.25, synop.EvtActSilu, false)
defer evtOut.Close()

// SubCubic-LLM plan selection, SW-Level 1 GEMM, fused SwiGLU & dyadic KV eviction order
cfg := synop.DefaultSubCubicConfig()
cfg.PrecisionMode = synop.SubCubicPrecisionFp8E4m3Bf16Out
cfg.EnablePermutation = true
plan, err := synop.SubCubicSelectPlan(2048, 2048, 2048, &cfg)

sw1Cfg := synop.DefaultSubCubicConfig()
sw1Cfg.RecursionMode = synop.SubCubicRecursionSw1
sw1Cfg.CubicCutoffMinDim = 2
scOut, err := synop.SubCubicMatmul(a, b, &sw1Cfg)
defer scOut.Close()
swigluOut, err := synop.SubCubicMatmulSwigluFused(x, wUp, wGate, &sw1Cfg)
defer swigluOut.Close()
evictOrder, err := synop.SubCubicDyadicEvictionOrder(8)
```

## Multimodal Frontier & Physical AI Example

```go
// Hierarchical O(N log N) radial spatiotemporal sparse attention
radOut, density, err := synop.RadialSpatiotemporalAttn(q, k, v, 4, 4, 2, true)
defer radOut.Close()

// FAST DCT action-chunk tokenization + Real-Time Chunking (RTC) prefix stitching
tokensI32, _, err := synop.FastDctActionEncode(actions, 100.0, false)
defer tokensI32.Close()
blended, err := synop.RtcBlendPrefixInpaint(prevChunk, proposedChunk, 6, 2, 2, 2, 2.0)

// MeanFlow distillation, GRPO-Guard ratio regulation, -WER reward & Flow Q-Learning
mfRes, err := synop.MeanFlowStep(uPred, vT, jvpDuDt, 0.25, 0.75, 1.0, 1e-2, nil)
guardRes, err := synop.GrpoGuardRegulatedRatio(logRatios, nil)
werReward, err := synop.NegativeWerReward([]string{"hello", "world"}, []string{"hello", "synop"})
fqlRes, err := synop.FqlStep(vPred, a0, a1, a1Step, aFlowSG, dQDa, 1.5, 1.0, false, 2.0, 1.8, nil)
```

## Installation

Install the unstable pre-release Go submodule tag (requires `libsynop_ffi` built from the workspace or installed on your library path):

```bash
go get github.com/synop-rs/SynOP/go@v0.1.0-alpha.1
```

## Prerequisites

- Rust toolchain (`cargo`) to build `libsynop_ffi`
- Go 1.22+ with CGO enabled (`CGO_ENABLED=1`) and a C99 compiler (`gcc` / `clang`)

## Build & Test

Build the Rust C99 shared library from the repository root, then run the Go test suite:

```bash
# Release build (recommended for production/benchmarks)
cargo build --release -p synop-ffi
cd go && go test -v ./...

# Or debug build (used in fast local iteration and CI)
cargo build -p synop-ffi
cd go && go test -v ./...
```

Run the quickstart example:

```bash
cd go && go run ./examples/quickstart
```
