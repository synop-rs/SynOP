# 04. Framework Control Plane & Waterfall Implementation Roadmap (`synop-framework`)

> **Status**: Design Frozen (Baseline v1.1 — L6 Ownership of Training / RL / Checkpointing / Precision Control)
> **Diagrams**: [19-framework-control-and-transactions.puml](diagrams/03-component/puml/19-framework-control-and-transactions.puml) · [20-framework-workflow-plugins.puml](diagrams/03-component/puml/20-framework-workflow-plugins.puml) · [04-e2e-precision-control.puml](diagrams/05-sequence/puml/04-e2e-precision-control.puml)

## 1. Layer 6: `synop-framework` (상위 워크플로 · 체크포인트 수명주기 · 정밀 제어 평면)

L0~L5가 순수 하드웨어·연산·뉴럴넷·분석·모델·서빙에만 집중할 수 있도록, **학습, 강화학습(RL), 체크포인트 저장·버저닝·스냅샷·롤백, 분산 오케스트레이션, 포렌식 기반 정밀 제어 정책은 모두 L6 `synop-framework`에서만 추상화·운영**한다.

### 1.1 핵심 구성요소
- **`ControlPlane` Runtime**: 하나 이상의 `ModelHandle`, `ServingEngineHandle`, `ProbeSession`을 등록하고 **`Observe → Analyze → Decide → Act`** 폐루프 제어 사이클을 실행한다.
- **`CheckpointLifecycleManager` & `ControlTransaction` (L6 전속)**:
  - 체크포인트 저장·샤딩·버저닝·비동기 쓰기·검증된 스냅샷 보관은 오직 L6에서 정책으로 관리한다(하위 L4 `Model`은 가중치/상태 텐서 뷰만 노출).
  - 정밀 제어 액션(정밀도 승격, 어댑터 전환, 개입 주입, 옵티마이저 스텝) 후 수치/품질 회귀가 감지되면 직전 검증 스냅샷으로 원자적 롤백한다.
- **`PrecisionHandle` & `ParamSelector`**: `"backbone::blocks.18..31.mlp.*"` 같은 정형 경로 셀렉터로 하위 계층 경계를 위반하지 않고 정밀 제어 액션을 발행한다(`SetTrainable`, `SetLrScale`, `AttachGradMask`, `AttachGradProjectOut`, `SetStorageFormat`, `AttachSteering`, `SwapAdapter`, `RebalanceCpuPartition`).
- **`PolicyEngine` & `GuardRules`**: L3b `InspectionReport`(파라미터/그래디언트 행렬 Effective Rank 붕괴, Gradient Conflict, Outlier 급증, 양자화 SQNR 하락)를 조건으로 자동 보정 액션을 발동한다.
- **확장 가능한 상위 워크플로 플러그인 (`WorkflowPlugin`)**:
  - `SupervisedTrainWorkflow` (Pretrain / Fine-tuning / QAT / Mixed-Precision)
  - `DistillationWorkflow` (Teacher → Student 표현·스펙트럼 정렬)
  - `RlWorkflow` *(상위 선택 플러그인: 다중 `Model`과 `ServingEngine`을 조율하는 강화학습 추상화)*
  - `InterpretabilityWorkflow` (자동화된 파라미터·그래디언트·활성화 탐색 및 개입 실험)
  - `ServeGovernanceWorkflow` (라이브 서빙 + Multi-LoRA 라우팅 + 실시간 드리프트 가드)

---

## 2. 전 계층 교차 무결성 감사 결과 (v1.1 Audit)

| 감사 항목 | 검증 범위 | 판정 및 보장 메커니즘 |
| :--- | :--- | :--- |
| 의존성 DAG 순환 0 | L0~L6, `dtype`, `translate`, `ffi` | **PASS** — `synop-dtype` 의존성 0; `synop-tensor` NN 비의존; `synop-translate` L1~L4 단방향; `synop-ffi` 최외곽 컴파일러/ABI 브리지 |
| 상위 책임 오염 0 (RL/체크포인트 격리) | L0~L5 vs L6 | **PASS** — 학습 루프, RL, 체크포인트 저장·버저닝·롤백은 L0~L5에서 완전 제거되고 오직 L6 `synop-framework`에 귀속 |
| 컴파일러·바이너리 레벨 다중 언어 상호운용 | `nn/jit` ↔ `ffi` ↔ Python/C++/Java | **PASS** — JSON/FlatBuffers RPC 배제; AOT `.dll`/`.so`/`.dylib` + In-Memory JIT `extern "C"` 함수 포인터 + C-ABI IR Builder + `repr(C)` TensorDescriptor/DLPack/Panama `MemorySegment` |
| 프로세서 독립성 & CPU 1급 병렬성 | L0 ↔ L1 ↔ L5 | **PASS** — 전역 풀 금지; `CpuDevice` 전용 Work-Stealing + `CorePartition` 격리 + NUMA First-Touch + BLIS + SIMD |
| 수치·블록 양자화 일관성 | `dtype` ↔ L0~L4 ↔ `translate` | **PASS** — `Dense` vs `BlockQuantized` 단일 SSOT; 비정렬 슬라이스 OOM 차단; GGUF Zero-Copy mmap + Fused Dequant-GEMM |
| JIT vs 내부 분석·개입 무충돌 | L3a ↔ L3b | **PASS** — `GuardKey`에 `ActiveProbeSignature` 포함(비활성 0% 오버헤드); SSA IR Probe Weaving & DCE 보존 |

---

## 3. 워터폴 구현 마스터 로드맵 (Bottom-Up Phases)

| Phase | 대상 크레이트 | 핵심 구현 범위 |
| :--- | :--- | :--- |
| **Phase 0** | `docs/architecture/` | 확정 명세서 + UML 계층별 PlantUML/PNG(Architecture → Deployment → Component → Object → Sequence → Class) 완성 |
| **Phase 1** | Workspace + `synop-dtype` + `synop-hal` | Cargo Workspace 전환, Pure Rust `SoftFloat` & `QuantBlockSpec`, `HardwareDevice` + 1급 `CpuDevice`(격리 풀·CorePartition·Spin-Park·NUMA 64B·BLIS·SIMD) |
| **Phase 2** | `synop-compute` + `synop-tensor` | `UnifiedProcessor`(MLX Lazy Graph·Fusion·Unified/Paged Pool·`DeviceMesh`·`ExecutableProgram`), 독립 `synop-tensor`(GEMM·Fused Dequant-GEMM·Exact/Randomized SVD `linalg`) |
| **Phase 3** | `synop-nn` + `synop-inspect` | `PathRegistry`, Dual Autograd(VJP+JVP+QAT/STE), SSA IR & JIT/AOT 컴파일러(Probe Weaving), 4대 분석 도메인 + `AnalyzerPlugin` |
| **Phase 4** | `synop-model` + `synop-serve` | `Model`(`NetRegistry`·`StateBank`·`AdapterBank`·`PrecisionMap`), `ServingEngine`(Continuous Batching·Paged KV/Prefix Cache·Live Telemetry) |
| **Phase 5** | `synop-translate` + `synop-ffi` | GGUF v3 mmap, HF `safetensors`, StableHLO/ATen/ONNX IR 번역, DLPack v1.0, `libsynop.dll/.so/.dylib`, AOT/JIT `extern "C"` 심볼, C-ABI IR Builder, Python(PyO3 No-GIL)·C/C++·Java(Panama FFM) |
| **Phase 6** | `synop-framework` + 가속기 드라이버 | `ControlPlane`·`CheckpointLifecycleManager`·`ControlTransaction`·`WorkflowPlugin`(Train/RL/Distill/Interpret/ServeGov) + CUDA/Metal/Vulkan/TPU/NPU 드라이버 확장 |
