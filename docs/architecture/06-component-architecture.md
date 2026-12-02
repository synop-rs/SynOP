# 06. Component Architecture Specification (UML Component View)

> **Status**: Design Review Ready
> **UML 상위 설계 위치**: Deployment (완료) → **Component (현재)** → Object → Sequence → Class
> **Diagrams**:
> - [01-master-interfaces.puml](diagrams/03-component/puml/01-master-interfaces.puml) ([PNG](diagrams/03-component/rendered/01-master-interfaces.png))
> - [02-compute-storage-engine.puml](diagrams/03-component/puml/02-compute-storage-engine.puml) ([PNG](diagrams/03-component/rendered/02-compute-storage-engine.png))
> - [03-nn-jit-inspect-model.puml](diagrams/03-component/puml/03-nn-jit-inspect-model.puml) ([PNG](diagrams/03-component/rendered/03-nn-jit-inspect-model.png))
> - [04-serve-framework-interop.puml](diagrams/03-component/puml/04-serve-framework-interop.puml) ([PNG](diagrams/03-component/rendered/04-serve-framework-interop.png))

---

## 1. UML 컴포넌트 총괄 설계 원칙

배치도(`05-deployment-architecture.md`)가 물리 노드·메모리·코어 파티션·아티팩트 분포를 확정했다면, 컴포넌트 아키텍처는 **11개 Workspace 크레이트와 48개 내부 서브컴포넌트 사이의 Provided/Required 인터페이스 계약**을 명세합니다.

1. **인터페이스 전용 경계 (Program-to-Interface)**: 상위 컴포넌트는 하위 크레이트의 내부 구현체가 아니라 공식 제공 인터페이스(`I*`)에만 의존한다.
2. **제로 순환 DAG 강제**: 모든 `..>` (Required Interface) 간선은 하위 계층 방향만 향하며, `synop-ffi`가 최외곽 브리지로서 다중 언어 어댑터와 코어를 분리한다.
3. **추적성(Traceability)**: 본 문서의 각 서브컴포넌트와 인터페이스 이름은 다음 단계의 **Object Diagram(런타임 인스턴스 그래프)**, **Sequence Diagram(메시지 호출 흐름)**, **Class Diagram(Rust `trait`/`struct` 시그니처)**과 1:1 매핑된다.

---

## 2. 11대 공식 인터페이스 계약 총괄표 (`component-01`)

| 인터페이스 | 제공 컴포넌트 (Provider) | 주요 요구 컴포넌트 (Consumers) | 핵심 계약 책임 |
| :--- | :--- | :--- | :--- |
| `INumericSpec` | `synop-dtype` | L0~L4, `translate` | `SoftFloatEngine`(`f16`/`bf16`/`fp8`/`fp4`/`Float<E,M>`), `QuantBlockRegistry`(`GGUF`/`MXFP`/`NF4`/`AWQ`/`GPTQ`), 반올림/스케일 규약 |
| `IHalDevice` & `ICollective` | `synop-hal` | `synop-compute` | 독립 물리 프로세서 실행(1급 Parallel-CPU 격리 풀·CorePartition·BLIS·SIMD + GPU/TPU/NPU) 및 집합 통신 |
| `IUnifiedCompute` & `IPagedBlockAllocator` | `synop-compute` | `synop-tensor`, `synop-nn`, `synop-model`, `synop-serve`, `synop-translate` | MLX식 Lazy Graph 기록·융합·`eval()`, `ExecutableProgram`, `DeviceMesh`, Paged 메모리 블록 할당 |
| `ITensorApi` & `ILinalgApi` | `synop-tensor` | `synop-nn`, `synop-inspect`, `synop-translate`, `synop-ffi` | NN 비의존 독립 텐서 뷰, GEMM/Scaled/QuantMatMul, Exact & Randomized SVD / QR / Eigh / Rank |
| `INeuralJit`, `IProbeIrHook`, `IDiffOracle` | `synop-nn` | `synop-inspect`, `synop-model`, `synop-translate`, `synop-ffi` | `PathRegistry`, Dual Autograd(VJP/JVP/QAT-STE), SSA IR & Guard Cache, Zero-Cost Probe IR 슬롯 |
| `IProbeInspect` & `IQuantFeedback` | `synop-inspect` | `synop-model`, `synop-serve`, `synop-framework`, `synop-ffi` | 파라미터 행렬 형상, 그래디언트 동역학, 고차 기하, 양자화 민감도(SQNR), 개입(`Steer`/`GradProjectOut`), OOM-Safe `CapturePolicy` |
| `IModelRuntime` & `IInspectableModel` | `synop-model` | `synop-serve`, `synop-framework`, `synop-translate`, `synop-ffi` | 다중 뉴럴넷 `NetRegistry`, 런타임 `StateBank`, `AdapterBank`, `PrecisionMap`, `ModalityCodecs`, 순수 `WeightBufferBinder` (체크포인트/RL 제외) |
| `IServingEngine` | `synop-serve` | `synop-framework`, `synop-ffi` | 순수 추론 서빙: Continuous Batching, Chunked Prefill, Paged KV/Radix Prefix Cache, Speculative/Multi-LoRA, Live Telemetry |
| `IFrameworkControl` | `synop-framework` | `synop-ffi`, Host Apps | **학습 · RL 플러그인 · 체크포인트 수명주기 · 원자적 롤백 · `Observe → Analyze → Decide → Act` 제어 평면** |
| `IMlTranslator` | `synop-translate` | `synop-framework`, `synop-ffi` | PyTorch/TensorFlow/JAX(StableHLO)/HF/GGUF v3 mmap/ONNX 컴파일러 IR Hub-and-Spoke 번역, DLPack v1.0 |
| `ICompilerAbi` | `synop-ffi` | Python, C/C++, Java(JVM), Future | `catch_unwind` 방화벽, **AOT `.dll`/`.so`/`.dylib` + In-Memory JIT `extern "C"` FnPtr + C-ABI SSA IR Builder**, `repr(C)` TensorDesc/DLPack/Panama `MemorySegment` |

---

## 3. 영역별 내부 컴포넌트 분할 요약 (`component-02` ~ `component-04`)

- **Compute & Numeric Engine (`component-02`)**: `TensorViewEngine`/`ContractionEngine`/`StandaloneLinalg`가 `IUnifiedCompute`를 통해 `LazyGraphRecorder → FusionQuantPlanner → DeviceMeshRouter/UnifiedPagedMemoryPool`로 이어지고, 하단 `CpuDevice Subsystem`(`CpuTopologyDiscovery` · `IsolatedWorkStealingPool` · `AdaptiveCostDispatcher` · `BlisSimdMicroKernels` · `NumaAlignedAllocator`)과 GPU/TPU/NPU 드라이버로 독립 분기된다.
- **NN · JIT · Introspection · Model (`component-03`)**: `synop-nn`의 `ProbeIrWeaver`(`IProbeIrHook`)와 `DualAutogradTransform`(`IDiffOracle`)이 `synop-inspect`의 `ProbeSessionManager` 및 4대 분석기(`ParamMatrixGeometry`, `GradientDynamics`, `HigherOrderGeometry`, `ActivationQuantForensics`)와 정확히 결합하며, `ActivationQuantForensics`의 `IQuantFeedback`가 `synop-model::PrecisionMapManager`로 피드백된다.
- **Serving · Control Plane · Dual-Axis Interop (`component-04`)**: `synop-framework::ControlPlaneRuntime`이 `PolicyGuardEngine` → `ControlTransactionManager` → `PrecisionHandleDispatcher`를 통해 `synop-model`/`synop-serve`/`synop-inspect`를 원자적으로 제어하고, `synop-translate`와 `synop-ffi`가 각각 ML 생태계와 Python/C++/Java 호스트 언어를 코어 무오염 경계로 연결한다.

---

## 4. 다음 UML 상세 설계 단계 연결 (Traceability)

컴포넌트 총괄 디자인 확정 후 아래 3단계 UML 다이어그램으로 구현 직전 정밀도까지 내려갑니다:
1. **Object Diagram (런타임 객체 스냅샷)**: 실제 실행 시점의 메모리·핸들·`UnifiedProcessor`·`NetRegistry`·`ProbeSession`·`CorePartition` 인스턴스 상태 스냅샷
2. **Sequence Diagram (핵심 시나리오 동적 흐름)**: (a) MLX식 Lazy Eval & Parallel-CPU BLIS, (b) JIT + `GradTap`/`GradProjectOut` 실시간 그래디언트 분석·개입, (c) GGUF Zero-Copy 로드 → Paged KV 서빙 + Live Telemetry, (d) Java/Python FFI → ControlPlane 원자적 정밀도 승격·롤백
3. **Class Diagram (구현 직전 Rust `trait`/`struct`/`enum` 청사진)**: 크레이트별 정확한 타입 필드, 제네릭 바운드, 에러 타입, 메서드 시그니처 확정
