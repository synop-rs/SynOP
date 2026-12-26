# SynOP Go Binding (`github.com/synop-rs/SynOP/go`)

Production-grade, zero-dependency Go 1.22+ `cgo` bindings over SynOP's pure ISO C99 ABI (`libsynop_ffi`).

## Features

- **PanicFirewall & Thread-Safe Errors (`errors.go`)**: Every FFI call pins the goroutine OS thread across the call and thread-local `synop_last_error_utf8()` extraction, exposing structured `*synop.Error` values compatible with `errors.Is(err, synop.ErrNonFinite)`.
- **RAII Handles (`tensor.go`, `serve.go`)**: `Tensor`, `FiniteTensor`, `MaskSafeTensor`, and `DecodeGraphBucketRunner` implement `io.Closer` with idempotent `Close()`, `runtime.SetFinalizer` safety nets, and `runtime.KeepAlive` guards across every C call.
- **Type-Guided Numerical Safety (`safety.go`)**: `FiniteTensor` (`!NaN && !±Inf`), `MaskSafeTensor` (`-Inf` allowed for attention masks), purifying `SoftmaxMaskSafe`, domain scalar validators, 4-byte `NumericStatus` latch inspection, and fused `ClipAndVerifyGrads`.
- **Layer 1 Quantized / FP8 / Fused Decode Ops (`compute.go`)**: `QuantizeFp8E4M3`, `Fp8ScaledLinear`, `FusedResidualRmsNorm`, `FusedSiluMul`, `PackGgufQ4K`, `PackGgufQ80`, `GgufLinear`, `GgufDequantize`, `PackGroupInt4`, and `GroupInt4Linear`.
- **Layer 5 Calibrated Serving & Escalation (`serve.go`)**: `ScoreDecisionCandidates`, `ComputeCalibrationMetrics`, `FitTemperatureNewton`, `EvaluateEscalationGate`, and `DecodeGraphBucketRunner`.
- **Layer 6 Universal RL, RLCD & Masked Surrogates (`rl.go`)**: `GrpoAdvantages`, `CalibratedDecisionLoss`, `RlcdReward`, `PpoClipLossMasked`, `CispoLossMasked`, `GspoLossMasked`, and `DpoLoss`.
- **SynOP Central Hub Transpiler (`translate.go`)**: Full 20-symbol parity for HuggingFace config ingestion, DialectVerifier purification, 7-dialect `WeaveAll`, weight remap plans, layout conversions (2D, OIHW/HWIO, QKV, RoPE), numerical equivalence oracle, live hub certification, and `RewriteRegistry`.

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
