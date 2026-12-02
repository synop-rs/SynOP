# 06. Component Architecture Specification (21-View Detailed UML2 Component Suite)

> **Status**: Complete (Baseline v1.2 — Full 21-Diagram Crate-by-Crate Component Suite)
> **UML 설계 위치**: Architecture (4) → Deployment (13) → **Component (21, 완료)** → Object → Sequence → Class
> **Diagram Directory**: `diagrams/03-component/{puml,rendered}/`

---

## 1. UML2 컴포넌트 설계 원칙

배치도(`05-deployment-architecture.md`, 13종)가 물리 노드·NUMA·코어 파티션·OS PAL·가속기·아티팩트 배치를 확정했다면, 본 컴포넌트 아키텍처는 **11개 Workspace 크레이트의 Provided/Required 인터페이스 계약(`00`)과 각 크레이트 내부의 정밀 서브컴포넌트 분해(`01`~`20`)**를 구현 직전 해상도로 명세합니다.

1. **Program-to-Interface**: 모든 상위 컴포넌트는 하위 크레이트의 공식 제공 인터페이스(`I*`)에만 의존하며 단방향 DAG를 강제한다.
2. **계층 책임 순수성**: 학습·RL·체크포인트 수명주기·롤백은 오직 `19`~`20`(`synop-framework`)에만 존재하며 L0~L5에는 존재하지 않는다.
3. **컴파일러·바이너리 레벨 다중 언어 ABI**: `16`~`18`(`synop-translate` · `synop-ffi`)은 JSON RPC를 배제하고 컴파일러 IR, AOT `.dll`/`.so`/`.dylib`, In-Memory JIT `extern "C"` 함수 포인터, C-ABI SSA IR Builder, Zero-Copy 메모리 디스크립터로 직결한다.

---

## 2. 전체 21종 컴포넌트 다이어그램 카탈로그 (`00` ~ `20`)

| # | 크레이트 / 영역 | PlantUML | PNG | 핵심 내부 컴포넌트 및 계약 |
| :---: | :--- | :---: | :---: | :--- |
| **00** | **System Master** | [puml](diagrams/03-component/puml/00-master-interfaces.puml) | [png](diagrams/03-component/rendered/00-master-interfaces.png) | 전체 11개 크레이트 Provided/Required 공식 인터페이스 마스터 계약도 |
| **01** | `synop-dtype` | [puml](diagrams/03-component/puml/01-dtype-internals.puml) | [png](diagrams/03-component/rendered/01-dtype-internals.png) | 표준/임의 `Float<E,M>` SoftFloat, Rounding/E8M0, GGUF/MXFP/NF4/AWQ/GPTQ, `BlockAlignmentGuard` |
| **02** | `synop-hal::pal` & `cpu` | [puml](diagrams/03-component/puml/02-hal-pal-and-parallel-cpu.puml) | [png](diagrams/03-component/rendered/02-hal-pal-and-parallel-cpu.png) | 6대 OS 방화벽(`pal`) + 1급 Parallel-CPU(격리 풀·CorePartition·Spin-Park·BLIS/SIMD·Fused Dequant·NUMA 64B) |
| **03** | `synop-hal` Accel & Coll | [puml](diagrams/03-component/puml/03-hal-accelerators-and-collective.puml) | [png](diagrams/03-component/rendered/03-hal-accelerators-and-collective.png) | 런타임 동적 로딩 가속기 드라이버(CUDA/ROCm/Metal/Vulkan/TPU-PJRT/NPU) + 독립 Collective 플러그인 |
| **04** | `synop-compute::graph` | [puml](diagrams/03-component/puml/04-compute-lazy-graph-and-fusion.puml) | [png](diagrams/03-component/rendered/04-compute-lazy-graph-and-fusion.png) | MLX식 Lazy DAG, Eval 경계, Elementwise/Quant Fusion, In-Place 증명, `ExecutableProgramCache` |
| **05** | `synop-compute::memory/mesh` | [puml](diagrams/03-component/puml/05-compute-memory-and-devicemesh.puml) | [png](diagrams/03-component/rendered/05-compute-memory-and-devicemesh.png) | Unified/Paged 메모리 풀(UMA/Slab/Paged/Pinned/OOM Guard) + `DeviceMesh` SPMD 샤딩·Collective 삽입 |
| **06** | `synop-tensor` | [puml](diagrams/03-component/puml/06-tensor-standalone-linalg.puml) | [png](diagrams/03-component/rendered/06-tensor-standalone-linalg.png) | NN 의존성 0 독립 텐서 뷰, `QuantizedSlicePolicy`, Dense/Quant/Scaled GEMM, Exact & Randomized SVD `linalg` |
| **07** | `synop-nn::module` | [puml](diagrams/03-component/puml/07-nn-module-and-path-registry.puml) | [png](diagrams/03-component/rendered/07-nn-module-and-path-registry.png) | Define-by-Run 모듈 트리(`Linear`/`QuantLinear`/SDPA/SSM/MoE) & `PathRegistry`(`ParamPath`/`GradPath`/`NodePath`) |
| **08** | `synop-nn::autograd` | [puml](diagrams/03-component/puml/08-nn-dual-autograd-and-qat.puml) | [png](diagrams/03-component/rendered/08-nn-dual-autograd-and-qat.png) | Dynamic Tape + Graph Dual Autograd(VJP/JVP/`IDiffOracle`) + QAT(STE) + Rematerialization |
| **09** | `synop-nn::jit` | [puml](diagrams/03-component/puml/09-nn-ssa-ir-jit-aot-compiler.puml) | [png](diagrams/03-component/rendered/09-nn-ssa-ir-jit-aot-compiler.png) | Hybrid Define-by-Run 승격 & Direct IR · SSA IR · Zero-Cost Probe Weaving · In-Memory JIT FnPtr & AOT `.dll`/`.so` |
| **10** | `synop-inspect::session` | [puml](diagrams/03-component/puml/10-inspect-probe-session-and-capture.puml) | [png](diagrams/03-component/rendered/10-inspect-probe-session-and-capture.png) | Zero-Cost Probe Session, OOM-Safe 3단 캡처(`OnlineReduce`/`Sampled`/`AsyncOffload`), Forward/Grad 개입, 바이너리 리포트 |
| **11** | `synop-inspect::param_grad` | [puml](diagrams/03-component/puml/11-inspect-param-and-grad-analyzers.puml) | [png](diagrams/03-component/rendered/11-inspect-param-and-grad-analyzers.png) | 파라미터 행렬 형상/SVD/ESD/Delta 분석기 + 그래디언트 행렬 SVD/SNR/Conflict 분석기 |
| **12** | `synop-inspect::extended` | [puml](diagrams/03-component/puml/12-inspect-higher-order-quant-and-plugins.puml) | [png](diagrams/03-component/rendered/12-inspect-higher-order-quant-and-plugins.png) | 고차 미분 기하(Jacobian/Hessian/Fisher), 활성화/양자화 SQNR 포렌식, 사용자 정의 `AnalyzerPlugin` 호스트 |
| **13** | `synop-model` | [puml](diagrams/03-component/puml/13-model-composition-and-state.puml) | [png](diagrams/03-component/rendered/13-model-composition-and-state.png) | 순수 다중 뉴럴넷 `NetRegistry`, 런타임 `StateBank`, `AdapterBank`, `PrecisionMap`, `WeightBufferBinder`, `ModalityCodecs` |
| **14** | `synop-serve::core` | [puml](diagrams/03-component/puml/14-serve-scheduler-and-paged-kv.puml) | [png](diagrams/03-component/rendered/14-serve-scheduler-and-paged-kv.png) | Continuous Batching, Chunked Prefill, Paged KV & Prefix Radix Cache, Hybrid SSM, Philox Sampling |
| **15** | `synop-serve::execution` | [puml](diagrams/03-component/puml/15-serve-speculative-lora-telemetry.puml) | [png](diagrams/03-component/rendered/15-serve-speculative-lora-telemetry.png) | Multi-LoRA SGMV, Speculative Decode, Disaggregated KV RDMA, Zero-Stall Live Telemetry, Decoupled Transports |
| **16** | `synop-translate` | [puml](diagrams/03-component/puml/16-translate-ml-ir-and-weights.puml) | [png](diagrams/03-component/rendered/16-translate-ml-ir-and-weights.png) | StableHLO/ATen/ONNX 컴파일러 IR 허브, GGUF v3 Zero-Copy mmap, HF/PyTorch/TF/Orbax, DLPack v1.0, EquivalenceVerifier |
| **17** | `synop-ffi::core` | [puml](diagrams/03-component/puml/17-ffi-compiler-abi-and-jit-dll.puml) | [png](diagrams/03-component/rendered/17-ffi-compiler-abi-and-jit-dll.png) | `catch_unwind` 방화벽, 고정폭 `stdint.h` ABI, C-ABI SSA IR Builder, In-Memory JIT FnPtr & AOT `.dll`/`.so` Exporter, Arrow C Data |
| **18** | `synop-ffi::frontends` | [puml](diagrams/03-component/puml/18-ffi-host-language-frontends.puml) | [png](diagrams/03-component/rendered/18-ffi-host-language-frontends.png) | Python(PyO3 No-GIL + `@synop.jit` AST), Java(JDK 22+ Panama FFM `SymbolLookup` & `MemorySegment`), C/C++20 RAII |
| **19** | `synop-framework::control` | [puml](diagrams/03-component/puml/19-framework-control-and-transactions.puml) | [png](diagrams/03-component/rendered/19-framework-control-and-transactions.png) | L6 전속 `ControlPlaneRuntime`, `PolicyGuardEngine`, `PrecisionHandleDispatcher`, `CheckpointLifecycleManager`, `ControlTransaction` 롤백 |
| **20** | `synop-framework::workflows` | [puml](diagrams/03-component/puml/20-framework-workflow-plugins.puml) | [png](diagrams/03-component/rendered/20-framework-workflow-plugins.png) | `WorkflowPluginRegistry`, `DistributedStepOrchestrator`, Supervised Train / Distillation / Optional RL / Interpret / ServeGov 플러그인 |
