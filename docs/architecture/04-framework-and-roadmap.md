# 04. Framework Control Plane & Waterfall Implementation Roadmap (`synop-framework`)

> **Status**: Design Frozen (Baseline v1.0)
> **Diagrams**: [04-framework-control-plane.puml](diagrams/04-framework-control-plane.puml) · [04-e2e-precision-control-sequence.puml](diagrams/04-e2e-precision-control-sequence.puml)

## 1. Layer 6: `synop-framework` (폐루프 모델 제어 평면)

하나 이상의 `Model`, `ServingEngine`, `ProbeSession`, `Translator`를 **`Observe → Analyze → Decide → Act`** 폐루프 제어 사이클로 정밀 조율하는 최상위 추상화 계층이다.

### 1.1 핵심 구성요소
- **`ControlPlane` Runtime**: 모델 핸들·서빙 엔진·프로브 세션·정책 엔진을 등록하고 결정론적 감사 로그(`AuditLog`)와 함께 제어 틱을 실행한다.
- **`PrecisionHandle` & `ParamSelector`**: `"policy::blocks.18..31.mlp.*"` 같은 정형 경로 셀렉터로 하위 계층 경계를 위반하지 않고 정밀 제어 액션을 발행한다.
  - 학습/파라미터 축: `SetTrainable`, `SetLrScale`, `SetWeightDecay`, `SwapAdapter`
  - 그래디언트 축: `AttachGradMask`, `AttachGradProjectOut`, `SetGradClip`
  - 수치/양자화 축: `SetStorageFormat(BF16/FP8/GGUF/CustomFloat)`, `SetFp8AmaxWindow`
  - 표현/개입 축: `AttachSteering`, `AttachActivationClamp`, `AttachActivationPatch`
  - 서빙/하드웨어 자원 축: `RebalanceCpuPartition`, `SetServeBatchLimit`, `SetTelemetrySampleRate`
- **`PolicyEngine` & `GuardRules` (Forensics-in-the-Loop)**: L3b `InspectionReport`(파라미터/그래디언트 행렬 Effective Rank 붕괴, Gradient Conflict, Outlier 급증, 양자화 SQNR 하락)를 조건으로 자동 보정 액션을 발동한다.
- **`ControlTransaction` (원자적 커밋 & 롤백)**: 정밀도 승격·어댑터 전환·개입 주입 후 검증 마이크로-프로브에서 수치/품질 회귀가 감지되면 직전 검증 스냅샷(`StateBank`/`PrecisionMap`)으로 원자적 롤백한다.
- **표준 프리셋**: `TrainFramework`, `AlignFramework`(RL/RLVR/DPO + 서빙 롤아웃), `DistillFramework`, `InterpretFramework`, `ServeGovernanceFramework`.

---

## 2. 전 계층 교차 무결성 감사 결과 (Design Freeze Audit)

| 감사 항목 | 검증 범위 | 판정 및 보장 메커니즘 |
| :--- | :--- | :--- |
| 의존성 DAG 순환 0 | L0~L6, `dtype`, `translate`, `ffi` | **PASS** — `synop-dtype` 의존성 0; `synop-tensor` NN 비의존; `synop-translate` L1~L4 단방향; `synop-ffi` 최외곽 브리지 |
| 프로세서 독립성 & CPU 1급 병렬성 | L0 ↔ L1 ↔ L5 | **PASS** — 전역 풀 금지; `CpuDevice` 전용 Work-Stealing + `CorePartition` 격리 + NUMA First-Touch + BLIS + SIMD |
| 수치·블록 양자화 일관성 | `dtype` ↔ L0~L4 ↔ `translate` | **PASS** — `Dense` vs `BlockQuantized` 단일 SSOT; 비정렬 슬라이스 OOM 차단; GGUF Zero-Copy mmap + Fused Dequant-GEMM |
| JIT vs 내부 분석·개입 무충돌 | L3a ↔ L3b | **PASS** — `GuardKey`에 `ActiveProbeSignature` 포함(비활성 0% 오버헤드); SSA IR Probe Weaving & DCE 보존 |
| Functional Core vs State 정합성 | L1 ↔ L3a ↔ L4 | **PASS** — 그래프 내부 Immutable View + 자동 In-place 증명; 가변 상태 `StateSlot` 분리; Dual Autograd + QAT(STE) |
| OOM & 지연 격리 | L1 ↔ L3b ↔ L5 | **PASS** — `OnlineReduce` + `AsyncOffload(CorePartition::Inspect)` + Paged Block Pool + Eviction/Rematerialization |
| 다중 프레임워크·언어 안전성 | `translate` ↔ `ffi` ↔ Core | **PASS** — Canonical Hub-and-Spoke; `extern "C"` `catch_unwind` 방화벽 + DLPack/MemorySegment Zero-Copy + FlatBuffers/JSON Schema + Python No-GIL |

---

## 3. 워터폴 구현 마스터 로드맵 (Bottom-Up Phases)

| Phase | 대상 크레이트 | 핵심 구현 범위 | 완료 기준 (Exit Criteria) |
| :--- | :--- | :--- | :--- |
| **Phase 0** | `docs/architecture/` | Gate 0~4 확정 명세서(5종) + PlantUML `.puml` 원본(15종) 저장소 기록 | 문서·다이어그램 무결성 검증 및 Design Freeze 기준선 확립 |
| **Phase 1** | Workspace + `synop-dtype` + `synop-hal` | Cargo Workspace 전환, Pure Rust `SoftFloat`(f16/bf16/fp8/fp4/CustomFloat) & `QuantBlockSpec`(GGUF/MXFP), `HardwareDevice` + 1급 `CpuDevice`(격리 풀·CorePartition·Spin-Park·NUMA 64B·BLIS·SIMD) | `SoftFloat` 비트 정확도, 멀티스레드 GEMM 스케일링·코어 격리·64B 정렬 테스트 통과 |
| **Phase 2** | `synop-compute` + `synop-tensor` | `UnifiedProcessor`(MLX Lazy Graph·Fusion·Unified/Paged Pool·`DeviceMesh`·`ExecutableProgram`), 독립 `synop-tensor`(View·GEMM·Fused Dequant-GEMM·Exact/Randomized SVD `linalg`) | `cargo tree -p synop-tensor` NN 의존성 0 확인; Lazy vs Eager 동등성 & 대형 SVD 검증 |
| **Phase 3** | `synop-nn` + `synop-inspect` | `PathRegistry`, Dual Autograd(VJP+JVP+QAT/STE), SSA IR & 6단계 JIT(GuardKey+Probe Weaving), 4대 분석 도메인 + `AnalyzerPlugin` + `GradProjectOut` | Eager vs JIT 동등성(`atol=1e-5`); Zero-Cost Probe 확인; 실시간 파라미터/그래디언트 행렬 분석 및 개입 검증 |
| **Phase 4** | `synop-model` + `synop-serve` | `Model`(`NetRegistry`·`StateBank`·`AdapterBank`·`PrecisionMap`·`ModalityContract`), `ServingEngine`(Continuous Batching·Paged KV/Prefix Cache·Speculative·Live Telemetry) | 멀티-넷 조합, 핫스왑 LoRA, 배치 서빙 + Zero-Stall Telemetry 통합 테스트 통과 |
| **Phase 5** | `synop-translate` + `synop-ffi` | GGUF v3 Zero-Copy mmap, HF `safetensors`/`config.json`, DLPack v1.0, StableHLO/ATen/ONNX Translator, `EquivalenceVerifier`, Stable C-ABI(`synop.h`), FlatBuffers/JSON Schema, Python(PyO3 No-GIL)·C/C++·Java(Panama FFM) | PyTorch/HF/GGUF 실제 모델 로드 & 수치 동등성 통과; Python/C/Java 교차 언어 번역·호출 검증 |
| **Phase 6** | `synop-framework` + 가속기 드라이버 | `ControlPlane`·`PrecisionHandle`·`GuardRules`·`ControlTransaction`·5대 프리셋 + 물리 가속기 플러그인 순차 탑재(**CUDA** → Metal/Vulkan → TPU PJRT / NPU + `CollectiveDriver`) | End-to-End 폐루프 정밀 제어(포렌식 감지 → 승격/개입 → 롤백) + RTX A6000 Ada CUDA 실측 통과 |
