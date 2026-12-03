# SynOP Architecture Documentation (UML Layered Repository — v1.3)

이 디렉터리는 **SynOP v1.3** Pure Rust 멀티 하드웨어(Parallel-CPU · GPU · TPU · NPU) 딥러닝 프레임워크의 아키텍처 기준 명세서와 **UML 계층별 다이어그램 저장소**다.

> **Baseline v1.3**: 12 Workspace Crates (+ `synop` Facade) · 9대 시스템 불변식 (`INV-1`..`INV-9`) · 19대 동결 ADR (`ADR-001`..`ADR-019`) · 10대 CI 거버넌스 게이트 (`GATE-01`..`GATE-10`) · 22 Detailed Component Views (`00`, `01`, `01b`, `02`–`20`) · 13 Detailed Deployment Views (`01`–`13`) · 10 Detailed Object Views (`01`–`10`)

## Directory Layout (UML Layer Separation)

```text
docs/architecture/
├── README.md
├── 00-constitution.md               # 시스템 헌법 · 12-크레이트 의존성 DAG · 9대 불변식 · 19대 ADR · 10대 CI 게이트
├── 01-compute-core.md               # synop-dtype · synop-opschema · L0 hal · L1 compute · L2 tensor
├── 02-nn-jit-inspect.md             # L3a nn/JIT · L3b inspect
├── 03-model-serve-translate.md      # L4 model · L5 serve · translate (DLPack v1.3) · ffi (Pure C99 ABI · 4-Language: Py/Java/C++20/TS)
├── 04-framework-and-roadmap.md      # L6 framework · 교차 감사 · 구현 로드맵
├── 05-deployment-architecture.md    # UML Deployment View (13 Detailed Views: 01..13)
├── 06-component-architecture.md     # UML Component View (22 Detailed Views: 00, 01, 01b, 02..20)
├── 07-cross-platform-pal.md         # Windows · Linux · macOS 13행 OS 격리 계층 (synop-hal::pal)
├── 08-object-architecture.md        # UML Object View (10 Concrete Runtime Instance Snapshots: 01..10)
└── diagrams/
    ├── 01-architecture/{puml,rendered}/    # 최상위 시스템 아키텍처 개요 (4)
    ├── 02-deployment/{puml,rendered}/      # 정밀 UML 배치도 (13)
    ├── 03-component/{puml,rendered}/       # 정밀 UML2 컴포넌트도 (22: 00, 01, 01b, 02..20)
    ├── 04-object/{puml,rendered}/          # 정밀 UML 2.5 객체도 — 런타임 스냅샷 (10, 완료)
    ├── 05-sequence/{puml,rendered}/        # UML 시퀀스도 (4, 확장 예정)
    ├── 06-class/{puml,rendered}/           # UML 클래스도 (2, 확장 예정)
    └── 07-state-activity/{puml,rendered}/  # 상태 머신 & 액티비티도 (2)
```

---

## Full Layer Architecture Overview

![SynOP Full Layer Architecture](diagrams/01-architecture/rendered/01-full-layer-dag.png)

### Baseline v1.3 Key Structural Pillars
- **12-Crate Acyclic Workspace (+ `synop` Facade)**: Foundation #1 `synop-dtype` (의존성 0, `no_std`)와 Foundation #2 `synop-opschema` (`define_opset!` SSOT · 고정 비트 `OpFlags(u64)` · 5축 수치 안전 정책 · `const CORE_OP_TABLE` · 단일 AST 4-언어 코드젠 Python/Java/C-C++20/TypeScript · `ops-core` 경량 추론 프루닝, `no_std`) 위에 L0–L6 및 Interop-1/2를 단방향 DAG로 배치한다.
- **Pure C99 ABI & 4-Language Modern Interop**: `synop-ffi` 코어 `cdylib` (`libsynop`, ≤512 오디널, 무-`msvcp140`, `Python.h`·V8 C++ 헤더 0줄)은 `synop-framework`를 `<<optional feature: framework>>`로 격리하여 기본 코어 DSO 내 L6 심볼 0건을 보장하며, 단일 AST 4-언어 코드젠(`cargo xtask codegen --check` · `tsc --noEmit --strict`)으로 **Python** (`CPython 3.11–3.14t` PEP 703 No-GIL · **DLPack v1.3 + `DLPackExchangeAPI`**), **Java/Kotlin** (JDK 22+ Panama FFM · `synop-java.jar`), **C/C++20** (순수 C99 `synop.h` · 8B `-fno-rtti -fno-exceptions` `synop.hpp`), **TypeScript/JS** (네이티브 npm `@synop-rs/synop` Pure C Node-API v9 `napi-rs` `.node` Zero-Copy `ArrayBuffer`/`SharedArrayBuffer` + `Symbol.dispose` `using` RAII 및 선택적 브라우저/엣지 추론 전용 `@synop-rs/synop-web` `wasm32`+WebGPU)을 제공한다.
- **13-Row Cross-Platform PAL & Zero-OpenMP**: Windows · Linux · macOS 커널 차이를 `synop-hal::pal` 13행 매트릭스(`pal::ForkGuard` 포함)에 완전 격리하고, PAL 외부 `#[cfg(target_os)]` 0줄 및 외부 OpenMP/벤더 SDK/정적 NUMA 라이브러리 링크 0건을 CI 게이트로 강제한다.
- **Universal DL & Scientific AI Compute Primitives (`ADR-018` · `ADR-019`)**: 기존 12-크레이트·22-컴포넌트·9대 불변식 경계를 100% 보존한 채 **SNN**(`BitPacked1` · `SurrogateKind` · 순수 함수형 `SpikingNeuron`/`StateSlot` · add-only `spike_matmul` · `e-prop`/`OTTT` · Neuromorphic OOT), **GNN & 3D 공간**(`SparseLayout` · Degree-Aware `gSpMM`/`gSDDMM` 퓨전 · 3D Submanifold `implicit_sparse_gemm` · Equivariant `E(3)/SE(3)` `segmented_tp` · `SpatialIndexOps`), **Deformable CNN/Attention**(Zero-`im2col` `NHWC`/`NDHWC` `DCNv2–v4`/`MSDeformAttn` · `FP32_COORD_REQUIRED`), **Spectral/PDE**(`SpectralOps` FFT/FNO), **3-모드 `TemporalScanOps`**(순차 `fused_scan` + Binomial Revolve · `parallel_associative_scan` SSD/Gated DeltaNet/RWKV-7/TTT · Log-Semiring `dp_scan`), **공용 `ScanSortOps`/3DGS**(`radix_sort`/`topk`/`box_nms`/선택 `DiffTileRaster`), **음함수·연속시간 ODE·$k$-차 PINN 미분**(`ImplicitAndOdeAdjoint` + `DiffusionFlowWorkflow`) 및 **DLRM 3계층 Ragged 임베딩**(`FusedRaggedEmbedding`)까지 단일 아키텍처로 통합 커버한다.

---

## Diagram Index by UML Layer

### 01. Architecture Overviews (`diagrams/01-architecture/`) — 4 Views
- [01-full-layer-dag](diagrams/01-architecture/puml/01-full-layer-dag.puml) ([PNG](diagrams/01-architecture/rendered/01-full-layer-dag.png))
- [02-compute-and-quantization](diagrams/01-architecture/puml/02-compute-and-quantization.puml) ([PNG](diagrams/01-architecture/rendered/02-compute-and-quantization.png))
- [03-introspection-and-control](diagrams/01-architecture/puml/03-introspection-and-control.puml) ([PNG](diagrams/01-architecture/rendered/03-introspection-and-control.png))
- [04-dual-axis-translator](diagrams/01-architecture/puml/04-dual-axis-translator.puml) ([PNG](diagrams/01-architecture/rendered/04-dual-axis-translator.png))

### 02. Deployment Diagrams (`diagrams/02-deployment/`) — 13 Detailed Views
상세 명세: [05-deployment-architecture.md](05-deployment-architecture.md) · [07-cross-platform-pal.md](07-cross-platform-pal.md)
- [01-master-system-topology](diagrams/02-deployment/puml/01-master-system-topology.puml) ([PNG](diagrams/02-deployment/rendered/01-master-system-topology.png))
- [02-cpu-numa-core-partition](diagrams/02-deployment/puml/02-cpu-numa-core-partition.puml) ([PNG](diagrams/02-deployment/rendered/02-cpu-numa-core-partition.png))
- [03-multi-gpu-nvlink-node](diagrams/02-deployment/puml/03-multi-gpu-nvlink-node.puml) ([PNG](diagrams/02-deployment/rendered/03-multi-gpu-nvlink-node.png))
- [04-tpu-pod-pjrt-topology](diagrams/02-deployment/puml/04-tpu-pod-pjrt-topology.puml) ([PNG](diagrams/02-deployment/rendered/04-tpu-pod-pjrt-topology.png))
- [05-edge-uma-npu-gguf](diagrams/02-deployment/puml/05-edge-uma-npu-gguf.puml) ([PNG](diagrams/02-deployment/rendered/05-edge-uma-npu-gguf.png))
- [06-distributed-training-mesh](diagrams/02-deployment/puml/06-distributed-training-mesh.puml) ([PNG](diagrams/02-deployment/rendered/06-distributed-training-mesh.png))
- [07-framework-orchestration-and-checkpointing](diagrams/02-deployment/puml/07-framework-orchestration-and-checkpointing.puml) ([PNG](diagrams/02-deployment/rendered/07-framework-orchestration-and-checkpointing.png))
- [08-serving-disaggregated-prefill-decode](diagrams/02-deployment/puml/08-serving-disaggregated-prefill-decode.puml) ([PNG](diagrams/02-deployment/rendered/08-serving-disaggregated-prefill-decode.png))
- [09-forensics-introspection-pipeline](diagrams/02-deployment/puml/09-forensics-introspection-pipeline.puml) ([PNG](diagrams/02-deployment/rendered/09-forensics-introspection-pipeline.png))
- [10-multi-language-runtime-embedding](diagrams/02-deployment/puml/10-multi-language-runtime-embedding.puml) ([PNG](diagrams/02-deployment/rendered/10-multi-language-runtime-embedding.png)) — 4-언어 호스트 런타임 임베딩 (Python PEP 703 · JVM Panama FFM · C/C++20 · TypeScript Native N-API v9 `@synop-rs/synop` + 선택 Browser/Edge 추론 전용 `@synop-rs/synop-web` `wasm32`/WebGPU)
- [11-quantization-storage-io-pipeline](diagrams/02-deployment/puml/11-quantization-storage-io-pipeline.puml) ([PNG](diagrams/02-deployment/rendered/11-quantization-storage-io-pipeline.png))
- [12-cicd-registry-artifact-deployment](diagrams/02-deployment/puml/12-cicd-registry-artifact-deployment.puml) ([PNG](diagrams/02-deployment/rendered/12-cicd-registry-artifact-deployment.png)) — 3-OS 크로스-컴파일 · 4-언어 코드젠/`tsc --noEmit --strict`/`napi-rs` CI 게이트 · PyPI/Maven/Crates/**npm**(`@synop-rs/synop` 플랫폼 `.node` + 선택 `@synop-rs/synop-web` `wasm32`/WebGPU) 아티팩트 배포
- [13-cross-platform-os-pal-matrix](diagrams/02-deployment/puml/13-cross-platform-os-pal-matrix.puml) ([PNG](diagrams/02-deployment/rendered/13-cross-platform-os-pal-matrix.png))

### 03. Component Diagrams (`diagrams/03-component/`) — 22 Detailed Views (`00`, `01`, `01b`, `02` ~ `20`)
상세 명세: [06-component-architecture.md](06-component-architecture.md)
- [00-master-interfaces](diagrams/03-component/puml/00-master-interfaces.puml) ([PNG](diagrams/03-component/rendered/00-master-interfaces.png))
- [01-dtype-internals](diagrams/03-component/puml/01-dtype-internals.puml) ([PNG](diagrams/03-component/rendered/01-dtype-internals.png))
- [01b-opschema-internals](diagrams/03-component/puml/01b-opschema-internals.puml) ([PNG](diagrams/03-component/rendered/01b-opschema-internals.png)) — Foundation #2 `define_opset!` SSOT · `OpFlags(u64)` · 단일 AST 4-언어 코드젠 (Python · Java · C/C++20 · TypeScript `.d.ts`/`napi-rs`) · `ops-core` 경량 추론 프루닝
- [02-hal-pal-and-parallel-cpu](diagrams/03-component/puml/02-hal-pal-and-parallel-cpu.puml) ([PNG](diagrams/03-component/rendered/02-hal-pal-and-parallel-cpu.png))
- [03-hal-accelerators-and-collective](diagrams/03-component/puml/03-hal-accelerators-and-collective.puml) ([PNG](diagrams/03-component/rendered/03-hal-accelerators-and-collective.png))
- [04-compute-lazy-graph-and-fusion](diagrams/03-component/puml/04-compute-lazy-graph-and-fusion.puml) ([PNG](diagrams/03-component/rendered/04-compute-lazy-graph-and-fusion.png))
- [05-compute-memory-and-devicemesh](diagrams/03-component/puml/05-compute-memory-and-devicemesh.puml) ([PNG](diagrams/03-component/rendered/05-compute-memory-and-devicemesh.png))
- [06-tensor-standalone-linalg](diagrams/03-component/puml/06-tensor-standalone-linalg.puml) ([PNG](diagrams/03-component/rendered/06-tensor-standalone-linalg.png))
- [07-nn-module-and-path-registry](diagrams/03-component/puml/07-nn-module-and-path-registry.puml) ([PNG](diagrams/03-component/rendered/07-nn-module-and-path-registry.png))
- [08-nn-dual-autograd-and-qat](diagrams/03-component/puml/08-nn-dual-autograd-and-qat.puml) ([PNG](diagrams/03-component/rendered/08-nn-dual-autograd-and-qat.png))
- [09-nn-ssa-ir-jit-aot-compiler](diagrams/03-component/puml/09-nn-ssa-ir-jit-aot-compiler.puml) ([PNG](diagrams/03-component/rendered/09-nn-ssa-ir-jit-aot-compiler.png))
- [10-inspect-probe-session-and-capture](diagrams/03-component/puml/10-inspect-probe-session-and-capture.puml) ([PNG](diagrams/03-component/rendered/10-inspect-probe-session-and-capture.png))
- [11-inspect-param-and-grad-analyzers](diagrams/03-component/puml/11-inspect-param-and-grad-analyzers.puml) ([PNG](diagrams/03-component/rendered/11-inspect-param-and-grad-analyzers.png))
- [12-inspect-higher-order-quant-and-plugins](diagrams/03-component/puml/12-inspect-higher-order-quant-and-plugins.puml) ([PNG](diagrams/03-component/rendered/12-inspect-higher-order-quant-and-plugins.png))
- [13-model-composition-and-state](diagrams/03-component/puml/13-model-composition-and-state.puml) ([PNG](diagrams/03-component/rendered/13-model-composition-and-state.png))
- [14-serve-scheduler-and-paged-kv](diagrams/03-component/puml/14-serve-scheduler-and-paged-kv.puml) ([PNG](diagrams/03-component/rendered/14-serve-scheduler-and-paged-kv.png))
- [15-serve-speculative-lora-telemetry](diagrams/03-component/puml/15-serve-speculative-lora-telemetry.puml) ([PNG](diagrams/03-component/rendered/15-serve-speculative-lora-telemetry.png))
- [16-translate-ml-ir-and-weights](diagrams/03-component/puml/16-translate-ml-ir-and-weights.puml) ([PNG](diagrams/03-component/rendered/16-translate-ml-ir-and-weights.png))
- [17-ffi-compiler-abi-and-jit-dll](diagrams/03-component/puml/17-ffi-compiler-abi-and-jit-dll.puml) ([PNG](diagrams/03-component/rendered/17-ffi-compiler-abi-and-jit-dll.png)) — 순수 C99 골든 `synop.h` (≤512 오디널, 무-`Python.h`/V8 C++/L6 심볼) · O(1) `synop_ir_emit_op` · 256B `SynopTensorDesc` · 양방향 `ExternalDeleterLifecycleGuard` (Host/JVM/JS/C)
- [18-ffi-host-language-frontends](diagrams/03-component/puml/18-ffi-host-language-frontends.puml) ([PNG](diagrams/03-component/rendered/18-ffi-host-language-frontends.png)) — 4-언어 호스트 프런트엔드 (Python PyO3 · Java Panama FFM · C/C++20 `synop.hpp` · TypeScript `NapiNativeAddonBridge`/`ArrayBufferZeroCopyBridge`/`TsTypedIrBuilder` + 선택 `WasmWebGpuEdgeAdapter`)
- [19-framework-control-and-transactions](diagrams/03-component/puml/19-framework-control-and-transactions.puml) ([PNG](diagrams/03-component/rendered/19-framework-control-and-transactions.png))
- [20-framework-workflow-plugins](diagrams/03-component/puml/20-framework-workflow-plugins.puml) ([PNG](diagrams/03-component/rendered/20-framework-workflow-plugins.png))

### 04. Object Diagrams (`diagrams/04-object/`) — 10 Detailed Runtime Instance Snapshots (`01`–`10`)
상세 명세: [08-object-architecture.md](08-object-architecture.md) · [diagrams/04-object/README.md](diagrams/04-object/README.md)
- [01-quantized-tensor-and-memory-pool-snapshot](diagrams/04-object/puml/01-quantized-tensor-and-memory-pool-snapshot.puml) ([PNG](diagrams/04-object/rendered/01-quantized-tensor-and-memory-pool-snapshot.png)) — `t = 8812`: GGUF `Q4_K` `QuantLayoutDescriptor` · `112B` `TensorMeta` · `InlineShapeStrides` · O(1) 불변 `Arc` `cow_clone` · `VmmExpandableSegment` · `AutoStreamUseTracker` · HoL-Free `DeviceDeferredFreeQueue` (`HalEventToken`)
- [02-parallel-cpu-numa-and-pal-snapshot](diagrams/04-object/puml/02-parallel-cpu-numa-and-pal-snapshot.puml) ([PNG](diagrams/04-object/rendered/02-parallel-cpu-numa-and-pal-snapshot.png)) — `t = 402`: 32코어 2-NUMA 3-파티션(`Inference`/`Inspect`/`Io`) · 0B 힙 스택 `SyncBarrier` · First-Touch 2 MiB THP · 13-Row `synop-hal::pal` (`FutexWord`/`ForkGuard`/`DynamicLib`) 단일 OS 방화벽 · 무-OpenMP
- [03-lazy-ssa-graph-and-arena-ir-snapshot](diagrams/04-object/puml/03-lazy-ssa-graph-and-arena-ir-snapshot.puml) ([PNG](diagrams/04-object/rendered/03-lazy-ssa-graph-and-arena-ir-snapshot.png)) — `eval_gen = 512`: `EvalBoundaryTrigger` 1회 `CompileContext`(`sig = 0x0`) · Dense Arena `IrModule` · Pure Rust `SymEngine` · 보수적 `PointsToAliasDb` (`TooHard -> SafeCopy`) · 7계층 `GuardKey` → `ArcSwap<GuardProgram>` · `StaticBinaryLauncher<4>` / AOT `SynopModelContainer`
- [04-dual-autograd-split-vjp-and-remat-snapshot](diagrams/04-object/puml/04-dual-autograd-split-vjp-and-remat-snapshot.puml) ([PNG](diagrams/04-object/rendered/04-dual-autograd-split-vjp-and-remat-snapshot.png)) — `mb = 3`: 40B 버전리스 `DynamicReverseTape` · 3-`IrModuleId` `SplitVjpBundle` (`fwd`/`I`/`W`) · `NonSmoothDiffEngine` (`ATan`/`QAT`/`e-prop`) · Dinic+Hirschberg+`BinomialRevolve` · `StatelessPrngSplitter` · `12 → 08::RematCostProfile` 단방향 DIP
- [05-spmd-devicemesh-fsdp-and-linear-comm-snapshot](diagrams/04-object/puml/05-spmd-devicemesh-fsdp-and-linear-comm-snapshot.puml) ([PNG](diagrams/04-object/rendered/05-spmd-devicemesh-fsdp-and-linear-comm-snapshot.png)) — `mb = 3, comm_epoch = 3`: 8-GPU CuTe `DeviceMeshTopology` · 직교 `StridedShard`+`ShardOrder` · 선형 SSA `(TensorVal, AsyncToken)` · 고정 `ArenaSlotBinding` (`zero_resize = true`) · 3-레인 `StreamRole` 중첩 · `CollectiveHandle` 30s 리스 & `CollectiveFlightRecord` SWAR NaN
- [06-zero-cost-probe-and-forensics-snapshot](diagrams/04-object/puml/06-zero-cost-probe-and-forensics-snapshot.puml) ([PNG](diagrams/04-object/rendered/06-zero-cost-probe-and-forensics-snapshot.png)) — `t = step 1024`: `ActiveSessionRegistry` (`StepBoundaryMarker`, `l6_spy_hooks = 0`) · 락프리 `ThreadLocalSubqueue` · `PinnedStagingRing(K=3)` DMA 오프로드 · `GradTap(PreSync)` 1-bit MTA · N-Shadow `sqnr_db = 19.4` · SNN/GNN/Deformable 포렌식 · `08::RematCostProfile` DIP · Arrow SoA
- [07-disaggregated-serve-paged-kv-rdma-snapshot](diagrams/04-object/puml/07-disaggregated-serve-paged-kv-rdma-snapshot.puml) ([PNG](diagrams/04-object/rendered/07-disaggregated-serve-paged-kv-rdma-snapshot.png)) — `t = iter 512`: 부팅 1회 KV 슬랩 MR (`mr_id = 0x01`) · 양측 `PageLeaseGuard(DMA_READ | DMA_WRITE)` · 4-스팬 병합 `VerifiedRemoteSlabGrant(mTLS+HMAC)` · CQ/`eventfd = 19` 0.0 ms 입장 · `PeerIsolatedTransportAborted` · `PagedStatePool` 동시 스트리밍 SNN
- [08-l6-control-transaction-dcp-rollback-snapshot](diagrams/04-object/puml/08-l6-control-transaction-dcp-rollback-snapshot.puml) ([PNG](diagrams/04-object/rendered/08-l6-control-transaction-dcp-rollback-snapshot.png)) — `t = tx 409`: L6 전속(`<<optional feature: framework>>`) mTLS/UDS `ControlPlaneRuntime` · `PolicyGuardEngine` → `ControlTransaction` → `PathPrecisionEntry` 원자 승격 · Zero-Pickle `SynopCheckpointManifestHeader` CAS `CURRENT` · `ElasticRendezvousPlugin` · `02::pal::SharedMemIpc` 비자폭 `WorkerWatchdogPlugin`
- [09-four-language-ffi-and-edel-lifetime-snapshot](diagrams/04-object/puml/09-four-language-ffi-and-edel-lifetime-snapshot.puml) ([PNG](diagrams/04-object/rendered/09-four-language-ffi-and-edel-lifetime-snapshot.png)) — `t = dl_tx 8812`: 4-언어 프런트엔드(Python 3.13t No-GIL `DLPack v1.3` · Java JDK 22 Panama · TypeScript Node 22 N-API v9 `Symbol.dispose` · C++20 8B `-fno-rtti -fno-exceptions`) · 순수 C99 `libsynop` (≤512 심볼, L6 0건) · 256B `SynopTensorDesc` · 양방향 `SynopExternalDeleter` → `HalEventToken(8812)` GPU UAF 봉쇄
- [10-irregular-snn-gnn-deformable-runtime-snapshot](diagrams/04-object/puml/10-irregular-snn-gnn-deformable-runtime-snapshot.puml) ([PNG](diagrams/04-object/rendered/10-irregular-snn-gnn-deformable-runtime-snapshot.png)) — `IrModuleId(11)`: 단일 `UnifiedProcessor & SymEngine` 3-레인 공존 — SNN(`BitPacked1` 32× 절감 · 순수 `SpikingStateSlot` · `BinomialRevolve`) · GNN(`06::GraphTopology` 0B NN · Zero-edge-HBM `FusedGspmmOp` · L6 `GraphNeighborSampler`) · Deformable/FNO(Zero-`im2col` `NHWC` `FP32_COORD_REQUIRED` · 동적 `cuFFT` `rfft_nd`)

### 05. Sequence Diagrams (`diagrams/05-sequence/`) — 4 Views (Expansion Scheduled)
- [01-parallel-cpu-dispatch](diagrams/05-sequence/puml/01-parallel-cpu-dispatch.puml) ([PNG](diagrams/05-sequence/rendered/01-parallel-cpu-dispatch.png))
- [02-realtime-grad-param-inspection](diagrams/05-sequence/puml/02-realtime-grad-param-inspection.puml) ([PNG](diagrams/05-sequence/rendered/02-realtime-grad-param-inspection.png))
- [03-ml-framework-translation](diagrams/05-sequence/puml/03-ml-framework-translation.puml) ([PNG](diagrams/05-sequence/rendered/03-ml-framework-translation.png))
- [04-e2e-precision-control](diagrams/05-sequence/puml/04-e2e-precision-control.puml) ([PNG](diagrams/05-sequence/rendered/04-e2e-precision-control.png))

### 06. Class Diagrams (`diagrams/06-class/`) — 2 Views (Expansion Scheduled)
- [01-dtype-and-quantization](diagrams/06-class/puml/01-dtype-and-quantization.puml) ([PNG](diagrams/06-class/rendered/01-dtype-and-quantization.png))
- [02-inspect-platform-class](diagrams/06-class/puml/02-inspect-platform-class.puml) ([PNG](diagrams/06-class/rendered/02-inspect-platform-class.png))

### 07. State & Activity Diagrams (`diagrams/07-state-activity/`) — 2 Views
- [01-unified-processor-lifecycle](diagrams/07-state-activity/puml/01-unified-processor-lifecycle.puml) ([PNG](diagrams/07-state-activity/rendered/01-unified-processor-lifecycle.png))
- [02-jit-and-probe-weaving](diagrams/07-state-activity/puml/02-jit-and-probe-weaving.puml) ([PNG](diagrams/07-state-activity/rendered/02-jit-and-probe-weaving.png))
