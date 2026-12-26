# 13. Go 1.22+ (`cgo`) Interop Architecture

이 문서는 SynOP의 **Pure C99 ABI (`crates/synop-ffi` / `libsynop_ffi`, 1,842개 C99 심볼 · 185개 고정 레이아웃 POD)** 위에 **Go 1.22+ 서버·CLI·컨트롤 플레인 런타임**을 1급 호스트 언어로 올리기 위한 `cgo` 바인딩(`go/synop/`, 모듈 `github.com/synop-rs/SynOP/go`)의 아키텍처 명세서이다.

---

## 1. 핵심 설계 원칙 (Zero-Dep Go & Native Safety)

Go 런타임은 선점형 M:N 고루틴 스케줄러와 비압축(non-moving) 가비지 컬렉터를 사용한다. SynOP Go 바인딩은 외부 Go 모듈을 **0개**로 유지한 채 순수 ISO C99 헤더(`cpp/include/synop/synop_c.h`)와 `libsynop_ffi`를 직접 링크하며, Go 고유 런타임 특성을 반영한 4대 안전 불변식을 강제한다.

1. **외부 Go 모듈 0개 (`go.mod` Zero-Dependency)**:
   - `go/go.mod`는 오직 `module github.com/synop-rs/SynOP/go`와 `go 1.22`만 선언하며 서드파티 Go 패키지 의존성이 전혀 없다(`require` 0줄).
   - 단일 패키지 `package synop` (`go/synop/`)은 **187개 exported Go 심볼**로 **101개 검증된 C99 FFI 심볼**(메타데이터 · PanicFirewall · 텐서 · 수치 안전성 · L1 양자화/FP8/Dory 2.0 하이브리드 루프 · L3 NAVER DLoop · L5 보정 의사결정/에스컬레이션/`LastLoop` KV · L6 범용 RL/RLCD/Elastic Depth Distillation · Central Hub Transpiler)을 노출한다.
2. **단일 Rust 코어 100% 재사용**:
   - 추가 Rust 크레이트나 C++ 런타임(`libstdc++` / `msvcp140`) 없이 기존 `libsynop_ffi.{so,dylib,dll}`(`cdylib`)와 ISO C99 헤더(`cpp/include/synop/synop_c*.h`, `generated/include/synop_abi.h`)만 직접 링크한다.
   - 플랫폼별 `#cgo LDFLAGS`로 Linux/macOS는 `target/{release,debug}`에 `-Wl,-rpath`를 내장하고 Windows는 `-lsynop_ffi -lm`으로 링크한다.
3. **고루틴 OS 스레드 피닝 기반 TLS 오류 추출 (`runtime.LockOSThread`)**:
   - `libsynop_ffi`의 `PanicFirewall`은 1,032B `Copy` 스레드 로컬 슬롯(TLS)에 마지막 `SynopStatus`와 UTF-8 진단 메시지를 기록한다.
   - 고루틴이 C 호출 직후 다른 OS 스레드로 이주하면 `synop_last_error_utf8()`가 엉뚱한 스레드의 TLS를 읽을 위험이 있으므로, 모든 FFI 호출 래퍼 `checkFFI(...)`는 호출 시작부터 오류 문자열 추출 완료까지 `runtime.LockOSThread()` / `defer runtime.UnlockOSThread()`로 OS 스레드를 고정한다.
4. **결정적 RAII 해제 + GC 경합 봉쇄 (`io.Closer` · `SetFinalizer` · `KeepAlive`)**:
   - 모든 불투명 네이티브 핸들(`Tensor`, `FiniteTensor`, `MaskSafeTensor`, `DecodeGraphBucketRunner`)은 `io.Closer`를 구현해 관용적 `defer h.Close()`로 결정적 해제를 수행한다. `Close()`는 멱등(idempotent)하며 `nil` 리시버에서도 안전하다.
   - 호출자가 `Close()`를 누락한 경우의 안전망으로 `runtime.SetFinalizer`를 등록하고, `Close()` 시 즉시 `runtime.SetFinalizer(obj, nil)`로 해제한다.
   - 원시 C 포인터(`*C.SynopTensorHandle` 등)를 꺼내 `C.synop_*`에 전달하는 모든 메서드는 `defer runtime.KeepAlive(obj)`를 강제해 C 호출 도중 GC 파이널라이저가 네이티브 핸들을 조기 해제하는 UAF(Use-After-Free)를 원천 차단한다.

### Go 1.22+ `cgo` 계층 아키텍처

```mermaid
flowchart LR
    APP["Go 1.22+ Application<br/>Server · CLI · Control Plane"]:::copper
    WRAP["go/synop (Zero-Dep)<br/>187 Go Symbols · io.Closer<br/>SetFinalizer · KeepAlive"]:::teal
    CGO["cgo Bridge + TLS Guard<br/>runtime.LockOSThread()<br/>checkFFI -> *synop.Error"]:::teal
    HDR["Pure C99 Headers<br/>cpp/include/synop/synop_c.h<br/>generated/include/synop_abi.h"]:::slate
    LIB["libsynop_ffi.{so,dylib,dll}<br/>101 Verified C99 Symbols<br/>PanicFirewall (1032B TLS)"]:::copper
    CORE["Rust L0-L6 + Translate<br/>20 ZERO_EXT Core Crates<br/>CPU · CUDA · Metal · Vulkan"]:::safe

    APP -->|"defer Close()"| WRAP
    WRAP -->|"C.synop_*"| CGO
    CGO -->|"ISO C99 ABI"| HDR
    HDR -->|"dynamic link"| LIB
    LIB -->|"direct dispatch"| CORE
```

---

## 2. 디렉터리 구조 및 101개 C99 FFI 심볼 매핑

```text
SynOP/
├── crates/synop-ffi/                  # Pure C99 ABI (1,842 C99 심볼 · 185 POD, 100% 재사용)
├── cpp/include/synop/synop_c*.h       # Pure ISO C99 헤더군 (cgo `#include "synop/synop_c.h"` 직접 임포트)
├── generated/include/synop_abi.h      # synop-xtask SSOT 코드젠 ABI 헤더
├── go/
│   ├── go.mod                         # `module github.com/synop-rs/SynOP/go`, `go 1.22` (외부 모듈 0)
│   ├── README.md                      # 빌드·테스트·퀵스타트 안내
│   ├── synop/
│   │   ├── cgo.go                     # `#cgo` CFLAGS/LDFLAGS · 버전/ABI/백엔드 인트로스펙션 · 포인터 헬퍼
│   │   ├── errors.go                  # `Status`, `*Error`, 센티널 오류, `checkFFI`(`LockOSThread`)
│   │   ├── tensor.go                  # `Tensor` (`io.Closer`) 생성 · 복사 · 사칙연산 · `Matmul` · `Softmax`
│   │   ├── safety.go                  # `FiniteTensor` · `MaskSafeTensor` · 도메인 스칼라 · `NumericStatus` · `ClipAndVerifyGrads`
│   │   ├── compute.go                 # FP8 · GGUF · Group-INT4 · Fused Decode · GDP · AdaLN · Adaptive-Delta
│   │   ├── serve.go                   # 보정 의사결정 · Newton 온도 · 에스컬레이션 · DecodeBucket · DLoop · `LastLoop` KV
│   │   ├── rl.go                      # GRPO · RLCD · Masked PPO/CISPO/GSPO · DPO/SimPO · Elastic Depth Distillation
│   │   ├── translate.go               # Central Hub Transpiler 20종 전량 (HF Ingest · WeaveAll · WeightPlan · Certify)
│   │   └── synop_test.go              # 8개 종단간 라이브 `libsynop_ffi` 테스트 스위트 + POD 레이아웃 검증
│   └── examples/
│       └── quickstart/main.go         # CI 실실행 검증용 종단간 퀵스타트 예제
└── .github/workflows/ci-multi-os.yml  # `go-binding` 라이브 CI 게이트 (`ubuntu-latest` · `macos-latest`)
```

### 파일별 API 및 C99 FFI 심볼 커버리지 (187 Go 심볼 / 101 C99 심볼)

| 파일 (`go/synop/`) | 계층 / 도메인 | 핵심 Exported Go API | C99 FFI 심볼 수 |
| :--- | :--- | :--- | :---: |
| `cgo.go` | Foundation · 메타데이터 | `Version`, `ABIVersion`, `CoreOpCount`, `TargetBackendsCount`, `TargetBackendAt`, `TargetBackends` | 6 |
| `errors.go` | FFI `PanicFirewall` | `Status`, `Error`, `ErrNullPointer`..`ErrPanic`, `LastErrorCode`, `ClearLastError` | 3 |
| `tensor.go` | L2 `synop-tensor` | `Tensor` (`io.Closer`), `NewTensorFromFloat32/64/Int64`, `Zeros`, `Ones`, `Clone`, `Add`, `Sub`, `Mul`, `Matmul`, `Softmax` | 19 |
| `safety.go` | 전 계층 수치 안전성 | `FiniteTensor`, `MaskSafeTensor`, `VerifyFinite`, `CausalMaskF32`, `ApplyAdditiveMask`, `SoftmaxMaskSafe`, `Validate*`, `NumericStatus`, `ClipAndVerifyGrads` | 21 |
| `compute.go` | L1 `synop-compute` | `QuantizeFp8E4M3`, `Fp8ScaledLinear`, `FusedResidualRmsNorm`, `FusedSiluMul`, `PackGgufQ4K/Q80`, `GgufLinear`, `GroupInt4Linear`, `GatedDeltaProductRecurrence`, `AdalnRmsnorm`, `AdaptiveDeltaStateUpdate` | 13 |
| `serve.go` | L3 `DLoop` · L5 `synop-serve` | `ScoreDecisionCandidates`, `ComputeCalibrationMetrics`, `FitTemperatureNewton`, `EvaluateEscalationGate`, `DecodeGraphBucketRunner`, `DLoopStageConfidence`, `RecurrentKvEffectiveSlots` | 11 |
| `rl.go` | L6 `synop-framework` (RL · Distill) | `GrpoAdvantages`, `CalibratedDecisionLoss`, `RlcdReward`, `Ppo/Cispo/GspoLossMasked`, `DpoLoss`, `DepthDistillationConfig`, `DepthDistillationStep` | 8 |
| `translate.go` | Interop-1 `synop-translate` | `SupportedDialectsJSON`, `IngestHFConfig`, `PurifyAndVerify`, `TranspileIR`, `WeaveAll`, `BuildWeightPlan`, `Transpose*`, `SplitFusedQKVF32`, `Rope*`, `VerifyEquivalenceF32`, `CertifyModelHub`, `ListRewriteOpsJSON`, `SymbolThroughHubJSON`, `KwargThroughHubJSON` | 20 |
| **합계** | **L0–L6 + Central Hub** | **187 Exported Go Symbols (`package synop`, 외부 모듈 0)** | **101** |

---

## 3. 안전한 FFI 호출 · TLS 오류 추출 · 결정적 `defer Close()` 수명 주기

Go 호출자가 `go/synop` 함수를 호출할 때의 정확한 스레드 피닝, `PanicFirewall` 오류 복구, `runtime.KeepAlive` GC 방어, 그리고 `defer Close()` 결정적 해제 시퀀스는 아래와 같다.

```mermaid
sequenceDiagram
    autonumber
    participant G as Go Caller
    participant W as go/synop Wrapper
    participant RT as Go Runtime (OS Thread)
    participant FFI as libsynop_ffi (C99)

    G->>W: NewFiniteTensor(data, shape)
    W->>RT: runtime.LockOSThread()
    W->>FFI: synop_tensor_from_f32_finite(...)
    Note over FFI: PanicFirewall catches panic & NaN/Inf
    FFI-->>W: SynopStatus (OK / ERR_NON_FINITE)
    Note over W,FFI: On non-OK: read synop_last_error_utf8 on pinned OS thread
    W->>FFI: synop_last_error_utf8 [if err]
    FFI-->>W: UTF-8 msg -> *synop.Error
    W->>RT: runtime.UnlockOSThread()
    W->>RT: SetFinalizer(t, Close)
    W-->>G: *FiniteTensor or *synop.Error
    G->>W: AddFinite(other) + KeepAlive
    W->>FFI: synop_tensor_add_finite(ha, hb)
    FFI-->>W: SYNOP_OK + SynopTensorHandle
    W-->>G: *FiniteTensor (result)
    G->>W: defer fin.Close() [idempotent]
    W->>RT: Clear finalizer & nil t.ptr
    W->>FFI: synop_tensor_free(ptr)
    FFI-->>W: Native handle freed (0B leak)
```

### 문자열 및 힙 소유권 경계 규약
- **Go → C 입력 문자열** (`translate.go`의 JSON / 방언 이름 등): `C.CString(s)`로 C 힙에 복사하고 즉시 `defer C.free(unsafe.Pointer(cStr))`로 해제한다.
- **C → Go 소유권 이전 문자열** (`*C.char` 반환): `takeOwnedCString(ptr)`이 `C.GoString(ptr)`로 Go 문자열을 복제한 뒤 `defer C.synop_string_free(ptr)`로 Rust 할당자를 통해 정확히 해제한다(교차 할당자 `free` 금지).
- **C → Go 슬라이스 전달**: Go 슬라이스(`[]float32`, `[]float64`, `[]int64`, `[]uint64`, `[]uint32`)는 비어 있을 때 `nil` 포인터를, 비어 있지 않을 때 `&s[0]`의 연속 메모리 주소를 `f32Ptr`/`f64Ptr` 등 헬퍼로 전달한다. Go 포인터를 포함한 중첩 구조체를 C로 넘기지 않으므로 `cgo` 포인터 전달 규칙(`cgocheck=1/2`)을 100% 준수한다.

---

## 4. Rust 타입 수준 안전 불변식의 Go 1:1 투영

| Rust (`synop-*`) | Go 1.22+ (`go/synop`) | 런타임 / 컴파일 타임 보장 |
| :--- | :--- | :--- |
| `TypedTensor<Finite>` | `*FiniteTensor` (`io.Closer`) | 생성 시점(`synop_tensor_from_f32_finite`)에서 `NaN`/`±Inf` 차단; `AddFinite`는 `*FiniteTensor`만 수용 |
| `TypedTensor<MaskSafe>` | `*MaskSafeTensor` (`io.Closer`) | `-Inf` 어텐션 마스크 허용, `NaN`/`+Inf` 차단; `ApplyAdditiveMask(Finite, MaskSafe) -> MaskSafe`, `SoftmaxMaskSafe() -> Finite` 정화 전이 |
| `FiniteF32` / `PositiveF32` / `UnitIntervalF32` / `LogProbF32` | `ValidateFiniteF32` / `ValidatePositiveF32` / `ValidateUnitIntervalF32` / `ValidateLogProbF32` | C99 경계에서 `StatusNonFinite` · `StatusOutOfDomain` 즉시 거부 |
| `DeviceAddr(NonZeroU64)` | `IsValidDeviceAddr(uint64) bool` | `0` (`NULL`) 디바이스 주소 거부 |
| `DeviceNumericStatus` (4B 래치) | `NumericStatus() (NumericStatusInfo, error)` · `ResetNumericStatus()` | `RawBits`, `FirstOpTag`, `IsClean`, `HasNaN`, `HasPosInf`, `HasNegInf` 원자 스냅샷 조회 |
| `VerifiedGrads` | `ClipAndVerifyGrads([]*Tensor, maxNorm)` | 단일 패스 유한성 검증 + 전역 L2 노름 클리핑 |
| `Result<T, SynopError>` | `(T, error)` + `*synop.Error` (`Is(target) bool`) | `errors.Is(err, synop.ErrNonFinite)` 등 표준 `errors` 체인 매칭 |
| `Box<Synop*Handle>` | `Tensor`, `FiniteTensor`, `MaskSafeTensor`, `DecodeGraphBucketRunner` | `io.Closer` 결정적 `defer Close()` + `SetFinalizer` 안전망 + `KeepAlive` UAF 방지 |

---

## 5. ABI 레이아웃 안전 보장 및 고정 크기 POD 검증

`go/synop`은 `cpp/include/synop/synop_c.h`가 끌어오는 C99 `#[repr(C)]` 고정 레이아웃 POD 구조체를 `cgo`로 직접 임포트하며, C99/C++20 `static_assert`와 Go `unsafe.Sizeof(...)` 단언으로 ABI 불일치를 컴파일·테스트 시점에 차단한다.

| C99 POD 구조체 | 정확한 크기 / 정렬 | 선언 헤더 | Go 대응 구조체 및 레이아웃 검증 |
| :--- | :---: | :--- | :--- |
| `SynopNumericStatusInfo` | `12 B` (`align 4`) | `synop_c.h` | `NumericStatusInfo` (`SYNOP_STATIC_ASSERT(sizeof == 12)`) |
| `SynopServeDecodeBucketStats` | `24 B` (`align 8`) | `synop_c_serve.h` | `DecodeBucketStats` (`SYNOP_STATIC_ASSERT(sizeof == 24)`) |
| `SynopServeEscalationResult` | `32 B` (`align 8`) | `synop_c_serve.h` | `EscalationResult` (`SYNOP_STATIC_ASSERT(sizeof == 32)`) |
| `SynopServeDecisionSummary` | `48 B` (`align 8`) | `synop_c_serve.h` | `DecisionSummary` (`SYNOP_STATIC_ASSERT(sizeof == 48)`) |
| `SynopServeCalibrationMetrics` | `56 B` (`align 8`) | `synop_c_serve.h` | `CalibrationMetrics` (`SYNOP_STATIC_ASSERT(sizeof == 56)`) |
| `SynopRlPreferenceLossSummary` | `40 B` (`align 8`) | `synop_c_rl.h` | `PreferenceLossSummary` (`SYNOP_STATIC_ASSERT(sizeof == 40)`) |
| `SynopRlPolicyLossSummary` | `48 B` (`align 8`) | `synop_c_rl.h` | `PolicyLossSummary` (`SYNOP_STATIC_ASSERT(sizeof == 48)`) |
| `SynopDepthDistillationResult` | **`56 B`** (`align 8`) | `synop_c_rl.h` | `DepthDistillationResult` (`unsafe.Sizeof(C.SynopDepthDistillationResult{}) == 56` Go 라이브 테스트 단언 + C99/C++20 `static_assert`) |
| `SynopRlCalibratedLossResult` | **`80 B`** (`align 8`) | `synop_c_rl.h` | `CalibratedLossResult` (`SYNOP_STATIC_ASSERT(sizeof == 80)` + C++20 `alignof == 8` + `cgo` 헤더 직결) |
| `SynopEquivalenceReport` | `48 B` (`align 8`) | `synop_c_translate.h` | `EquivalenceReport` (`SYNOP_STATIC_ASSERT(sizeof == 48)`) |
| `SynopHubCertSummary` | `32 B` (`align 8`) | `synop_c_translate.h` | `HubCertSummary` (`SYNOP_STATIC_ASSERT(sizeof == 32)`) |

### `runtime.KeepAlive` GC 안전 불변식
Go 컴파일러는 메서드의 수신자 `t`나 인자 `other`가 마지막으로 참조된 시점 이후 즉시 도달 불가능(unreachable)으로 판정할 수 있다. 만약 `h := t.ptr`만 꺼낸 뒤 `C.synop_tensor_matmul(h, ...)`를 호출하면, C 함수가 실행되는 동안 GC가 `(*Tensor).Close` 파이널라이저를 실행해 `h`를 해제할 수 있다. 따라서 `go/synop`의 모든 핸들 소비 메서드(`tensor.go`, `safety.go`, `compute.go`, `serve.go`)는 포인터 추출 직후 예외 없이 `defer runtime.KeepAlive(...)`를 배치해 C 호출이 반환될 때까지 Go 래퍼의 생존을 보장한다.

---

## 6. 라이브 검증 및 멀티-OS CI 게이트

`.github/workflows/ci-multi-os.yml`의 **`go-binding`** 잡은 모든 푸시와 PR에서 **`ubuntu-latest`** 와 **`macos-latest`** 매트릭스로 실제 `libsynop_ffi`를 빌드하고 Go 테스트 스위트 및 퀵스타트 예제를 종단간 실행한다.

| 검증 항목 | 실행 대상 | 검증 내용 |
| :--- | :--- | :--- |
| **GitHub Actions `go-binding` 매트릭스** | `ubuntu-latest`, `macos-latest` (`Go 1.22`) | `cargo build -p synop-ffi` → `cd go && go test -v ./...` → `go run ./examples/quickstart` |
| **`TestMetadataAndABI`** | `go/synop/synop_test.go` | 버전 문자열, SSOT ABI 버전, 코어 연산 수, 타깃 백엔드 목록 조회 |
| **`TestTensorLifecycleAndCoreOps`** | `go/synop/synop_test.go` | `Tensor` 생성/복제/사칙연산/`Matmul`/`Softmax` · 멱등 `Close()` · 닫힌 핸들 `StatusNullPointer` 방어 |
| **`TestSafetyTypesAndNumericStatus`** | `go/synop/synop_test.go` | `FiniteTensor`/`MaskSafeTensor` 전이, `NaN`/`±Inf` 거부(`errors.Is(err, ErrNonFinite)`), 4B `NumericStatus`, `ClipAndVerifyGrads` |
| **`TestComputeQuantizedAndFusedDecode`** | `go/synop/synop_test.go` | FP8 E4M3/E5M2, GGUF `Q4_K`/`Q8_0`, Group-INT4, `FusedResidualRmsNorm`, `FusedSiluMul` |
| **`TestServeCalibratedDecisionAndDecodeBuckets`** | `go/synop/synop_test.go` | `ScoreDecisionCandidates`, `ComputeCalibrationMetrics`, `FitTemperatureNewton`, `EvaluateEscalationGate`, `DecodeGraphBucketRunner` |
| **`TestRLUniversalRLCDAndMaskedSurrogates`** | `go/synop/synop_test.go` | `GrpoAdvantages`, `CalibratedDecisionLoss` (`80 B` POD), `RlcdReward`, `Ppo/Cispo/GspoLossMasked`, `DpoLoss` |
| **`TestTranslateCentralHub`** | `go/synop/synop_test.go` | Central Hub Transpiler 20종 전량(HF Ingest · `WeaveAll` · `BuildWeightPlan` · 레이아웃 변환 · `CertifyModelHub` · `RewriteRegistry`) |
| **`TestDory2AndDLoopPrimitives`** | `go/synop/synop_test.go` | `GatedDeltaProductRecurrence`, `AdalnRmsnorm`, `AdaptiveDeltaStateUpdate`, `DLoopStageConfidence`, `RecurrentKvEffectiveSlots`, `DepthDistillationStep` + `sizeof(SynopDepthDistillationResult) == 56` |

### 플랫폼별 제약 및 배포 참고
- **Linux / macOS**: `CGO_ENABLED=1`과 C99 컴파일러(`gcc` 또는 `clang`)가 필요하며, `go test`는 `#cgo LDFLAGS`의 `-Wl,-rpath`로 `target/{release,debug}`를 자동 탐색한다. 독립 배포 바이너리는 `LD_LIBRARY_PATH`(Linux) 또는 `DYLD_LIBRARY_PATH`(macOS)에 `libsynop_ffi` 경로를 지정한다.
- **Windows**: `#cgo windows LDFLAGS: -lsynop_ffi -lm`을 선언하고 있으며, 현재 GitHub Actions `go-binding` 라이브 게이트는 `ubuntu-latest`와 `macos-latest`에서 실행된다(Windows MinGW/MSVC `cgo` 실행은 별도 환경 검증 대상).

---

**관련 문서**: [Architecture Index](README.md) · [11 — C# / Unity Interop](11-csharp-unity-interop.md) · [12 — Java / Kotlin / Mobile Interop](12-java-kotlin-mobile-interop.md) · [08 — Polyglot Interop & Engines](../guides/08-polyglot-interop-and-engines.md) · [Looped Models & DLoop Acceleration](../concepts/looped-models-and-dloop-acceleration.md) · [Calibrated Decisions & RLCD](../concepts/calibrated-decisions-and-rlcd.md)
