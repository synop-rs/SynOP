# SynOP Architecture Documentation (UML Layered Repository — v1.3)

이 디렉터리는 **SynOP v1.3** Pure Rust 멀티 하드웨어(Parallel-CPU · GPU · TPU · NPU) 딥러닝 프레임워크의 아키텍처 기준 명세서와 **UML 계층별 다이어그램 저장소**다.

> **Baseline v1.3**: 12 Workspace Crates (+ `synop` Facade) · 9대 시스템 불변식 (`INV-1`..`INV-9`) · 19대 동결 ADR (`ADR-001`..`ADR-019`) · 10대 CI 거버넌스 게이트 (`GATE-01`..`GATE-10`) · 22 Detailed Component Views (`00`, `01`, `01b`, `02`–`20`) · 13 Detailed Deployment Views (`01`–`13`) · 64 Atomic Object Views (`01`–`64`, 100% Complete)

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
├── 08-object-architecture.md        # UML Object View (64 Atomic Runtime Instance Snapshots: 01..64, 100% Complete)
├── 09-sequence-architecture.md      # UML Sequence View (62 Atomic Interaction Protocols: 01..62, 4-Part Catalog Frozen)
└── diagrams/
    ├── 01-architecture/{puml,rendered}/    # 최상위 시스템 아키텍처 개요 (4)
    ├── 02-deployment/{puml,rendered}/      # 정밀 UML 배치도 (13)
    ├── 03-component/{puml,rendered}/       # 정밀 UML2 컴포넌트도 (22: 00, 01, 01b, 02..20)
    ├── 04-object/{puml,rendered}/          # 정밀 UML 2.5 원자 객체도 — 런타임 스냅샷 (64: 01–64, 100% 완료)
    ├── 05-sequence/{puml,rendered}/        # 정밀 UML 2.5 원자 시퀀스도 (62 계획 — 4-파트 카탈로그 동결, 기존 4종 승계 대기)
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

### 04. Object Diagrams (`diagrams/04-object/`) — 64 Atomic Runtime Instance Snapshots (`01`–`64`, 100% Complete)
상세 명세: [08-object-architecture.md](08-object-architecture.md) · [diagrams/04-object/README.md](diagrams/04-object/README.md)
- **Wave 1 — Foundation (`01`–`03`, Complete)**:
  - [01-tensor-meta-quant-layout-and-cow-clone](diagrams/04-object/puml/01-tensor-meta-quant-layout-and-cow-clone.puml) ([PNG](diagrams/04-object/rendered/01-tensor-meta-quant-layout-and-cow-clone.png)) — `t = mb0`: `112B` `TensorMeta` · `88B` `InlineShapeStrides(<=5D)` · GGUF `Q4_K` 논리 `(4096, 14336)` `QuantLayoutDescriptor` · `G1-Q1` `BlockAlignmentGuard` · `10-Attr` 순수 정수 `FloatSpec` · O(1) 불변 `Arc` `cow_clone`
  - [02-static-core-op-table-and-monoid-pruning](diagrams/04-object/puml/02-static-core-op-table-and-monoid-pruning.puml) ([PNG](diagrams/04-object/rendered/02-static-core-op-table-and-monoid-pruning.png)) — `t = boot + 0.02 ms`: `synop_runtime_init()` (`OnceLock`, `.init_array`/`#[ctor]` 0건) · `.rodata CORE_OP_TABLE` (64×64B, 0B heap) · `OrthogonalFeaturePruner` · 고정 비트 `OpFlags(u64)` · `FiveAxisNumericPolicy` · `32B Copy ExecutionContext` · 단일 AST 4언어 코드젠
  - [03-dynamic-oot-extension-arcswap-registry](diagrams/04-object/puml/03-dynamic-oot-extension-arcswap-registry.puml) ([PNG](diagrams/04-object/rendered/03-dynamic-oot-extension-arcswap-registry.png)) — `t = boot + 42.7 ms`: `02::pal::DynamicLib` `synop_plugin_init` · `OpCode(0x0000..0x7FFF)` 코어 불변(`OpNameCollision` 차단) · 콜드 `Mutex` + 핫패스 무잠금 `ArcSwap<ExtOpRegistry>` RCU 스왑 · `gen 1` 안전 회수
- **Wave 2 — L0 HAL Part 1 (`04`–`06`, Complete)**:
  - [04-parallel-cpu-numa-sync-barrier-and-thp](diagrams/04-object/puml/04-parallel-cpu-numa-sync-barrier-and-thp.puml) ([PNG](diagrams/04-object/rendered/04-parallel-cpu-numa-sync-barrier-and-thp.png)) — `t = gen 402`: 32코어 2-NUMA 3-파티션 · 무-OpenMP `wake_subset(16)` · 0B 힙 스택 `SyncBarrier(while remaining != 0)` · `DenormalGuard(64b)` · First-Touch 2 MiB THP
  - [05-pal-13-row-os-firewall-and-fork-guard](diagrams/04-object/puml/05-pal-13-row-os-firewall-and-fork-guard.puml) ([PNG](diagrams/04-object/rendered/05-pal-13-row-os-firewall-and-fork-guard.png)) — `t = fork_gen 2`: 11모듈 = 13행 OS 방화벽(`#[cfg(target_os)]` 0줄) · 64b `MappedFile` · `MAP_JIT` W^X RAII · `FORK_GENERATION (2 != 1)` 대칭 포크 보호
  - [06-heterogeneous-accelerators-and-versioned-driver-loader](diagrams/04-object/puml/06-heterogeneous-accelerators-and-versioned-driver-loader.puml) ([PNG](diagrams/04-object/rendered/06-heterogeneous-accelerators-and-versioned-driver-loader.png)) — `t = boot + 6.4 ms`: 4종 이기종 동시 공존(`Cpu`/`Cuda`/`Vulkan`/`Oot(Loihi2)`) · `cuGetProcAddress_v2` ABI 핀닝 & 우아 강등 · 구조화 `DeviceCapabilitiesTable` · `EventPool`↔24B `HalEventToken`
- **Wave 3 — L0 HAL Part 2 (`07`–`09`, Complete)**:
  - [07-cuda-graph-capture-va-isolation-and-2x-raii-rollback](diagrams/04-object/puml/07-cuda-graph-capture-va-isolation-and-2x-raii-rollback.puml) ([PNG](diagrams/04-object/rendered/07-cuda-graph-capture-va-isolation-and-2x-raii-rollback.png)) — `t = sess 17 fault`: `PrivatePool` 128 MiB VA 격리 · `(StreamId, StreamGenId)` ABA 방어 · 노드 14 예외 시 LIFO 2× RAII(`GraphPoolGuard`→`GraphCaptureGuard`) 롤백
  - [08-apple-uma-4tier-and-metal-3tier-metallib](diagrams/04-object/puml/08-apple-uma-4tier-and-metal-3tier-metallib.puml) ([PNG](diagrams/04-object/rendered/08-apple-uma-4tier-and-metal-3tier-metallib.png)) — `t = cb 16`: 3단 AOT Metallib(`41>40>basic`) · `commitAndContinue(16)`/`CB<=32` · `MTLSharedEvent`→24B `HalEventToken` · 4티어 UMA 0B 공유 물리 페이지
  - [09-vulkan-timeline-semaphore-and-tpu-npu-hal-token](diagrams/04-object/puml/09-vulkan-timeline-semaphore-and-tpu-npu-hal-token.puml) ([PNG](diagrams/04-object/rendered/09-vulkan-timeline-semaphore-and-tpu-npu-hal-token.png)) — `t = tl 2048`: Vulkan 1.2+ Timeline Semaphore · TPU `PJRT_Event` · NPU `ID3D12Fence`/ANE → 단일 24B `HalEventToken` 통합
- **Wave 4 — L1 Compute Memory Part 1 (`10`–`12`, Complete)**:
  - [10-vmm-pool-autostream-tracker-and-deferred-free-queue](diagrams/04-object/puml/10-vmm-pool-autostream-tracker-and-deferred-free-queue.puml) ([PNG](diagrams/04-object/rendered/10-vmm-pool-autostream-tracker-and-deferred-free-queue.png)) — `t = tl 8812`: 67-샤드 비재귀 VMM 풀 · `AutoStreamUseTracker` · 스트림별 HoL-Free `DeviceDeferredFreeQueue` (`HalEventToken`)
  - [11-nvlink-mnnvl-symmetric-slab-pool-and-multicast-setup](diagrams/04-object/puml/11-nvlink-mnnvl-symmetric-slab-pool-and-multicast-setup.puml) ([PNG](diagrams/04-object/rendered/11-nvlink-mnnvl-symmetric-slab-pool-and-multicast-setup.png)) — `t = comm_epoch 3`: `SymmetricSlabPool` (`128B [signal_pad|multimem|data]`, CSPRNG `alloc_id`) · `pal::HandleTransfer` 4단계 `MulticastSetup` · `SystemScope` 아토믹 · 락 밖 지연 해제
  - [12-oom-pressure-guard-out-of-lock-4stage-recovery](diagrams/04-object/puml/12-oom-pressure-guard-out-of-lock-4stage-recovery.puml) ([PNG](diagrams/04-object/rendered/12-oom-pressure-guard-out-of-lock-4stage-recovery.png)) — `t = retry 1`: 락 0개 진입 4단계 OOM 복구(`180→532 MiB`) · 순수 DMA `PinnedStagingRing(K=3)` · 락프리 `MemoryTraceRingBuffer`
- **Wave 5 — L1 Compute Geometry & Mesh Part 1 (`13`–`15`, Complete)**:
  - [13-geometry-normalizer-32bit-proof-and-int-divider](diagrams/04-object/puml/13-geometry-normalizer-32bit-proof-and-int-divider.puml) ([PNG](diagrams/04-object/rendered/13-geometry-normalizer-32bit-proof-and-int-divider.png)) — `t = pass 77`: `collapse_dims` `4D→2D` · `abs()` 32-bit 인덱싱 증명 · Granlund-Montgomery `IntDividerU32` · `SplitUntil32Bit`
  - [14-cute-devicemesh-strided-shard-and-linear-ssa-comm](diagrams/04-object/puml/14-cute-devicemesh-strided-shard-and-linear-ssa-comm.puml) ([PNG](diagrams/04-object/rendered/14-cute-devicemesh-strided-shard-and-linear-ssa-comm.png)) — `t = pass 18`: CuTe `DeviceMeshTopology` · 직교 `StridedShard`/`ShardOrder` · 1회 소비 선형 SSA `(%val_42, %tok_9)`
  - [15-fsdp-fixed-arena-slot-and-3lane-stream-role-overlap](diagrams/04-object/puml/15-fsdp-fixed-arena-slot-and-3lane-stream-role-overlap.puml) ([PNG](diagrams/04-object/rendered/15-fsdp-fixed-arena-slot-and-3lane-stream-role-overlap.png)) — `t = mb 3`: 고정 64 MiB `ArenaSlotBinding`(`zero_resize=true`) · 7-variant `StreamRole` 3-레인 중첩 · `reserve_comm_sms(4)` · Cap-K=2 HSDP 방어
- **Wave 6 — L1 Collective Tail & L2 Tensor (`16`–`18`, Complete — Compute Core Complete)**:
  - [16-collective-handle-lease-and-swar-nan-flight-ring](diagrams/04-object/puml/16-collective-handle-lease-and-swar-nan-flight-ring.puml) ([PNG](diagrams/04-object/rendered/16-collective-handle-lease-and-swar-nan-flight-ring.png)) — `t = epoch 3, seq 1088`: 무-`api_mutex_` `NcclCAbi` DI · 단일 `CollectiveHandle` 30s 리스 · 88B `CollectiveFlightRecord` 링 · 0.0 ms SWAR NaN
  - [17-l2-scaled-blas-v2-mxfp8-nvfp4-and-workspace-pool](diagrams/04-object/puml/17-l2-scaled-blas-v2-mxfp8-nvfp4-and-workspace-pool.puml) ([PNG](diagrams/04-object/rendered/17-l2-scaled-blas-v2-mxfp8-nvfp4-and-workspace-pool.png)) — `t = gemm 314`: L2 독립 `ScaledBlas v2` (NVFP4 2단계 `ScalingRecipe`) · `(dev, stream)`-바운드 `cublasLt` + 32 MiB 슬랩 + 정수 키 LRU
  - [18-l2-async-gpu-lapack-info-and-randomized-spectral-engine](diagrams/04-object/puml/18-l2-async-gpu-lapack-info-and-randomized-spectral-engine.puml) ([PNG](diagrams/04-object/rendered/18-l2-async-gpu-lapack-info-and-randomized-spectral-engine.png)) — `t = op 92`: 0.0 ms 디바이스 `info` · `+1 ULP` LAPACK 쿼리 가드 · 네이티브 L2 HMT `randomized_svd`(640 KiB) & `MatrixGeometryMetrics`
- **Wave 7 — L3a Compiler IR & GuardCache Part 1 (`19`–`21`, Complete)**:
  - [19-eval-boundary-trigger-compile-context-and-arena-ir](diagrams/04-object/puml/19-eval-boundary-trigger-compile-context-and-arena-ir.puml) ([PNG](diagrams/04-object/rendered/19-eval-boundary-trigger-compile-context-and-arena-ir.png)) — `t = eval_gen 512`: 1회 `CompileContext` 스냅샷(`sig=0x0`) · 56B Dense Arena 5-핸들 `IrModule` · 중첩 `RegionId` & `Op::MeshCoord`
  - [20-pure-rust-symengine-and-points-to-alias-db](diagrams/04-object/puml/20-pure-rust-symengine-and-points-to-alias-db.puml) ([PNG](diagrams/04-object/rendered/20-pure-rust-symengine-and-points-to-alias-db.png)) — `t = opt 12`: 무-SymPy `PureRustSymEngine` · 8B TBI 안전 `SymDim` · `u_k` 지배 검증 · Tarjan SCC + `TooHard -> SafeCopy`
  - [21-seven-layer-guard-key-arcswap-and-static-binary-launcher](diagrams/04-object/puml/21-seven-layer-guard-key-arcswap-and-static-binary-launcher.puml) ([PNG](diagrams/04-object/rendered/21-seven-layer-guard-key-arcswap-and-static-binary-launcher.png)) — `t = launch 512`: 7계층 `blake2b` `GuardKey` · 무상태 `ArcSwap` · 8랭크 `all_reduce(MIN)` · `StaticBinaryLauncher<4>`(I1/I2/I3)
- **Wave 8 — L3a Loop-IR & Dual Autograd Part 1 (`22`–`24`, Complete)**:
  - [22-loop-level-ir-schedule-ir-and-2d-strip-packing](diagrams/04-object/puml/22-loop-level-ir-schedule-ir-and-2d-strip-packing.puml) ([PNG](diagrams/04-object/rendered/22-loop-level-ir-schedule-ir-and-2d-strip-packing.png)) — `t = pass 29`: `Loop-Level IR` · Roofline `BackendCaps` · 단일 패스 `ScheduleIR` · 96 MiB `2D Strip-Packing`
  - [23-eager-40b-dynamic-reverse-tape-and-nonsmooth-diff](diagrams/04-object/puml/23-eager-40b-dynamic-reverse-tape-and-nonsmooth-diff.puml) ([PNG](diagrams/04-object/rendered/23-eager-40b-dynamic-reverse-tape-and-nonsmooth-diff.png)) — `t = bwd 84`: 40B 버전리스 `DynamicReverseTape` · `Arc==1` 리프 스틸링 · 락프리 `DualTensor` · `NonSmoothDiffEngine`
  - [24-graph-split-vjp-bundle-i-w-schedule](diagrams/04-object/puml/24-graph-split-vjp-bundle-i-w-schedule.puml) ([PNG](diagrams/04-object/rendered/24-graph-split-vjp-bundle-i-w-schedule.png)) — `t = mb 3`: 3-`IrModuleId` `SplitVjpBundle` (`F`/`I: dX`/`W: dW`) · `ActivationSlotMap` · 대수적 `Redistribute` Adjoint
- **Wave 9 — L3a Remat DIP & Frontier LLM Blocks (`25`–`27`, Complete — L3a `synop-nn` Complete)**:
  - [25-remat-planner-3tier-solver-and-dip-cost-profile](diagrams/04-object/puml/25-remat-planner-3tier-solver-and-dip-cost-profile.puml) ([PNG](diagrams/04-object/rendered/25-remat-planner-3tier-solver-and-dip-cost-profile.png)) — `t = plan 4`: `12→08::RematCostProfile` DIP · Dinic+Hirschberg+Revolve 3단 솔버 · `StatelessPrngSplitter` & 대칭 `QuantCodecPair`
  - [26-flex-attention-bcsr-block-mask-and-ln-aux-output](diagrams/04-object/puml/26-flex-attention-bcsr-block-mask-and-ln-aux-output.puml) ([PNG](diagrams/04-object/rendered/26-flex-attention-bcsr-block-mask-and-ln-aux-output.png)) — `t = attn 24`: 불변 `ForwardHints<'a>` · 1급 `RegionId` `score_mod`/`mask_mod` · BCSR `BlockMaskSpec` · 통합 $\ln$ `lse`
  - [27-moe-expert-parallelism-ragged-offsets-and-grouped-mm](diagrams/04-object/puml/27-moe-expert-parallelism-ragged-offsets-and-grouped-mm.puml) ([PNG](diagrams/04-object/rendered/27-moe-expert-parallelism-ragged-offsets-and-grouped-mm.png)) — `t = moe 24`: `MoeRouter` 16B 사전 검증 · `RaggedOffsets` · 선형 SSA `AllToAll` · 단일 런치 `ScaledGroupedMmOp`
- **Wave 10 — L3b Inspect Forensics Part 1 (`28`–`30`, Complete)**:
  - [28-active-session-registry-lockfree-subqueue-and-dma-offload](diagrams/04-object/puml/28-active-session-registry-lockfree-subqueue-and-dma-offload.puml) ([PNG](diagrams/04-object/rendered/28-active-session-registry-lockfree-subqueue-and-dma-offload.png)) — `t = step 1024`: `ActiveSessionRegistry`(`l6_spy=0`) · 512-ID `ThreadLocalSubqueue` · `Early HES` · `PinnedStagingRing(K=3)` DMA 오프로드
  - [29-grad-tap-mta-nshadow-sqnr-and-arrow-soa-chunk](diagrams/04-object/puml/29-grad-tap-mta-nshadow-sqnr-and-arrow-soa-chunk.puml) ([PNG](diagrams/04-object/rendered/29-grad-tap-mta-nshadow-sqnr-and-arrow-soa-chunk.png)) — `t = step 1024`: `GradTap(PreSync)` 1-bit MTA · `AllocTagRecord(BufferRole)` · O(1) N-Shadow SQNR · `Arrow-SoA` 청크
  - [30-matrix-free-higher-order-jvp-hvp-fisher-and-lanczos](diagrams/04-object/puml/30-matrix-free-higher-order-jvp-hvp-fisher-and-lanczos.puml) ([PNG](diagrams/04-object/rendered/30-matrix-free-higher-order-jvp-hvp-fisher-and-lanczos.png)) — `t = win 16`: 컴파일 SSA `linearize_jvp` · `hvp_fn` Lanczos/MP ESD · `chunk_vmap_vjp`→`I_PSTR` 인-HBM Fisher
- **Wave 11 — L3b Plugin Tail & L4 Model (`31`–`33`, Complete — Foundation + L0–L4 Complete)**:
  - [31-c-abi-analyzer-plugin-vtable-and-field-union](diagrams/04-object/puml/31-c-abi-analyzer-plugin-vtable-and-field-union.puml) ([PNG](diagrams/04-object/rendered/31-c-abi-analyzer-plugin-vtable-and-field-union.png)) — `t = attach 2`: 버전드 C-ABI `AnalyzerPluginVTable` · `_field_union` 1회 HBM 읽기 · 읽기 전용 `Arrow-SoA`
  - [32-l4-multinet-netregistry-alias-group-and-adapter-bank](diagrams/04-object/puml/32-l4-multinet-netregistry-alias-group-and-adapter-bank.puml) ([PNG](diagrams/04-object/rendered/32-l4-multinet-netregistry-alias-group-and-adapter-bank.png)) — `t = bind 1`: `NetRegistry` 3분리 · $O(1)$ `AliasGroupId` 타이잉 검증 · 직교 `AdapterBank` 핫스왑
  - [33-l4-4domain-precision-map-and-4kind-state-bank](diagrams/04-object/puml/33-l4-4domain-precision-map-and-4kind-state-bank.puml) ([PNG](diagrams/04-object/rendered/33-l4-4domain-precision-map-and-4kind-state-bank.png)) — `t = tx 12`: 4도메인 `PrecisionMapManager`(하드 미분 가드) · 4종 비학습 `StateBank`
- **Wave 12 — L5 Serve Part 1 (`34`–`36`, Complete)**:
  - [34-prefix-radix-cache-and-continuous-batch-chunked-prefill](diagrams/04-object/puml/34-prefix-radix-cache-and-continuous-batch-chunked-prefill.puml) ([PNG](diagrams/04-object/rendered/34-prefix-radix-cache-and-continuous-batch-chunked-prefill.png)) — `t = iter 512`: `PrefixRadixCache` Zero-Copy 공유 & `dma_pin_cnt` · `ChunkedPrefill`/`Decode` 2,048 예산 · GPU `PagedBlockMaskView`
  - [35-disaggregated-prefill-decode-paged-kv-rdma-transfer](diagrams/04-object/puml/35-disaggregated-prefill-decode-paged-kv-rdma-transfer.puml) ([PNG](diagrams/04-object/rendered/35-disaggregated-prefill-decode-paged-kv-rdma-transfer.png)) — `t = iter 512`: 1× 부트 MR · mTLS+HMAC Grant · 4-Span SG-WR · 양단 `PageLeaseGuard` · CQ `eventfd` 0.0 ms `SeqLayerReady`
  - [36-rdma-peer-abort-lease-recovery-and-paged-state-pool](diagrams/04-object/puml/36-rdma-peer-abort-lease-recovery-and-paged-state-pool.puml) ([PNG](diagrams/04-object/rendered/36-rdma-peer-abort-lease-recovery-and-paged-state-pool.png)) — `t = iter 519`: 피어 격리 `TransportAborted` 회수(0B 누수) · 이기종 무중단 `PagedStatePool`(KV/SSM/SNN)
- **Wave 13 — L5 Serve Part 2 (`37`–`39`, Complete — L5 `synop-serve` Complete)**:
  - [37-speculative-decode-draft-verify-and-page-lease-rewind](diagrams/04-object/puml/37-speculative-decode-draft-verify-and-page-lease-rewind.puml) ([PNG](diagrams/04-object/rendered/37-speculative-decode-draft-verify-and-page-lease-rewind.png)) — `t = iter 524`: K=5 Draft 1회 Target 검증 · `PageLeaseGuard` 활성 리와인드 차단→`HalEventToken` 안전 회수
  - [38-multi-lora-sgmv-heterogeneous-rank-batch-descriptor](diagrams/04-object/puml/38-multi-lora-sgmv-heterogeneous-rank-batch-descriptor.puml) ([PNG](diagrams/04-object/rendered/38-multi-lora-sgmv-heterogeneous-rank-batch-descriptor.png)) — `t = iter 524`: 이기종 랭크 `r={0,8,16,32}` Zero-Padding 단일 런치 `SGMV` · 무잠금 `ArcSwap` `AdapterBank`
  - [39-live-telemetry-sidecar-sampled-ring-and-drop-counter](diagrams/04-object/puml/39-live-telemetry-sidecar-sampled-ring-and-drop-counter.puml) ([PNG](diagrams/04-object/rendered/39-live-telemetry-sidecar-sampled-ring-and-drop-counter.png)) — `t = iter 524`: 1% 32B POD 링 · 무스톨 `DropCounter` · `CorePartition::Inspect` 격리 드레인 (`DKV → LTEL`)
- **Wave 14 — Interop-1 Translate & Interop-2 FFI Part 1 (`40`–`42`, Complete — Interop-1 `synop-translate` Complete)**:
  - [40-zero-pickle-pt2-zip-slip-and-gguf-v3-64b-mmap](diagrams/04-object/puml/40-zero-pickle-pt2-zip-slip-and-gguf-v3-64b-mmap.puml) ([PNG](diagrams/04-object/rendered/40-zero-pickle-pt2-zip-slip-and-gguf-v3-64b-mmap.png)) — `t = load 1`: Zero-Pickle `.pt2`(ZIP-Slip 방어) · 64b `pal::MappedFile` GGUF v3 Zero-Copy · `AliasGroupId(1)` 중복 제거
  - [41-ir-version-upgrader-dialect-verifier-and-equiv-verifier](diagrams/04-object/puml/41-ir-version-upgrader-dialect-verifier-and-equiv-verifier.puml) ([PNG](diagrams/04-object/rendered/41-ir-version-upgrader-dialect-verifier-and-equiv-verifier.png)) — `t = translate 7`: 단조 `IrVersionUpgrader`($v4 \to v6$) · `DialectVerifier` · `EquivalenceVerifier`(`layer_sqnr` + `0/1` 반례)
  - [42-c99-libsynop-256b-desc-cpp20-raii-and-edel-gpu-uaf-seal](diagrams/04-object/puml/42-c99-libsynop-256b-desc-cpp20-raii-and-edel-gpu-uaf-seal.puml) ([PNG](diagrams/04-object/rendered/42-c99-libsynop-256b-desc-cpp20-raii-and-edel-gpu-uaf-seal.png)) — `t = ffi_free 44`: Pure C99 `libsynop`(`256B` Desc) · C++20 `8B` RAII · `EDEL` `HalEventToken` GPU UAF 봉쇄
- **Wave 15 — Interop-2 FFI Part 2 (`43`–`45`, Complete)**:
  - [43-three-managed-languages-zero-copy-dlpack-panama-napi](diagrams/04-object/puml/43-three-managed-languages-zero-copy-dlpack-panama-napi.puml) ([PNG](diagrams/04-object/rendered/43-three-managed-languages-zero-copy-dlpack-panama-napi.png)) — `t = share 19`: Python `DLPack v1.3` · Java Panama `MemorySegment` · TS N-API v9 3대 언어 0B 복사 공유
  - [44-four-language-ffi-abnormal-lifetime-and-thread-race](diagrams/04-object/puml/44-four-language-ffi-abnormal-lifetime-and-thread-race.puml) ([PNG](diagrams/04-object/rendered/44-four-language-ffi-abnormal-lifetime-and-thread-race.png)) — `t = race_guard 8`: PEP 703 No-GIL · Panama 조기 `close()` · TS GC 스윕 → `17::EDEL` `HalEventToken` 봉쇄
  - [45-aot-synop-model-container-dual-weight-hotswap](diagrams/04-object/puml/45-aot-synop-model-container-dual-weight-hotswap.puml) ([PNG](diagrams/04-object/rendered/45-aot-synop-model-container-dual-weight-hotswap.png)) — `t = swap 3`: Standalone AOT `SynopModelContainer` `WritePriorityRwLock` `gen 2→3` 무중단 핫 스왑
- **Wave 16 — Interop-2 Tail & L6 Control Part 1 (`46`–`48`, Complete — Interop-2 `synop-ffi` Complete)**:
  - [46-panic-firewall-c-abi-error-trap-and-dlclose-safe-tls](diagrams/04-object/puml/46-panic-firewall-c-abi-error-trap-and-dlclose-safe-tls.puml) ([PNG](diagrams/04-object/rendered/46-panic-firewall-c-abi-error-trap-and-dlclose-safe-tls.png)) — `t = ffi_err 11`: 양방향 `catch_unwind` + NULL 방어 · `dlclose()` 안전 `Copy [u8; 1024]` TLS
  - [47-browser-edge-synop-web-wasm32-webgpu-no-std](diagrams/04-object/puml/47-browser-edge-synop-web-wasm32-webgpu-no-std.puml) ([PNG](diagrams/04-object/rendered/47-browser-edge-synop-web-wasm32-webgpu-no-std.png)) — `t = web_infer 1`: `@synop-rs/synop-web` `wasm32`/WebGPU · `no_std` 64연산 `ops-core` · 0 OS PAL / 0 L6
  - [48-l6-control-plane-policy-guard-and-atomic-transaction-rollback](diagrams/04-object/puml/48-l6-control-plane-policy-guard-and-atomic-transaction-rollback.puml) ([PNG](diagrams/04-object/rendered/48-l6-control-plane-policy-guard-and-atomic-transaction-rollback.png)) — `t = tx 12`: mTLS/UDS `ControlPlaneRuntime` · `ControlTransaction` 프리-스냅샷 원자 승격/롤백
- **Wave 17 — L6 Framework Part 2 (`49`–`51`, Complete)**:
  - [49-zero-pickle-sha256-checkpoint-manifest-and-cas-current](diagrams/04-object/puml/49-zero-pickle-sha256-checkpoint-manifest-and-cas-current.puml) ([PNG](diagrams/04-object/rendered/49-zero-pickle-sha256-checkpoint-manifest-and-cas-current.png)) — `t = ckpt v13`: Zero-Pickle `96B` SHA-256 `SynopCheckpointManifestHeader` · 단일 원자 CAS `CURRENT` · 리니지 GC
  - [50-distributed-step-orchestrator-step-action-and-overlap-fb](diagrams/04-object/puml/50-distributed-step-orchestrator-step-action-and-overlap-fb.puml) ([PNG](diagrams/04-object/rendered/50-distributed-step-orchestrator-step-action-and-overlap-fb.png)) — `t = pp_tick 14`: 정적 검증 `StepAction` · 2-스트림 실제 동시 `OverlapFB` · RAII `UnevenStepBarrier` · `OrderedSequencer`
  - [51-dynamic-loss-scaler-step-conditional-and-stateslot-adamw](diagrams/04-object/puml/51-dynamic-loss-scaler-step-conditional-and-stateslot-adamw.puml) ([PNG](diagrams/04-object/rendered/51-dynamic-loss-scaler-step-conditional-and-stateslot-adamw.png)) — `t = opt_step 40960`: 호스트 동기화 0회 `step_conditional` · `ParamPath` `StateSlot` AdamW
- **Wave 18 — L6 Framework Part 3 (`52`–`54`, Complete — Foundation + L0–L6 + Interop ALL Complete)**:
  - [52-optional-rl-workflow-plugin-rollout-and-atomic-weight-sync](diagrams/04-object/puml/52-optional-rl-workflow-plugin-rollout-and-atomic-weight-sync.puml) ([PNG](diagrams/04-object/rendered/52-optional-rl-workflow-plugin-rollout-and-atomic-weight-sync.png)) — `t = rl_iter 64`: `OptionalRlWorkflowPlugin` (L5 순수 롤아웃 → L6 `19::CKPTM` 원자 가중치 동기화, `INV-5`)
  - [53-cluster-fault-dstate-watchdog-and-reconfigure-nccl-quorum](diagrams/04-object/puml/53-cluster-fault-dstate-watchdog-and-reconfigure-nccl-quorum.puml) ([PNG](diagrams/04-object/rendered/53-cluster-fault-dstate-watchdog-and-reconfigure-nccl-quorum.png)) — `t = comm_epoch 3->4`: Linux D-state `WorkerWatchdog` → `ReconfigureNCCL` 쿼럼 복구 (`EpochHealthFsm` 재장전)
  - [54-dcp-two-stage-planning-and-8-to-6-sweepline-resharding](diagrams/04-object/puml/54-dcp-two-stage-planning-and-8-to-6-sweepline-resharding.puml) ([PNG](diagrams/04-object/rendered/54-dcp-two-stage-planning-and-8-to-6-sweepline-resharding.png)) — `t = load 8->6`: DCP 2단계 플래닝 · Sweep-Line `ReadItem` `8→6` 리샤딩 · `CorePartition::Io` 부분 `pread`
- **Wave 19 — `ADR-018`/`ADR-019` Single-Paradigm Deep Dives Part 1 (`55`–`57`, Complete)**:
  - [55-snn-bitpacked1-spiking-state-slot-surrogate-and-eprop](diagrams/04-object/puml/55-snn-bitpacked1-spiking-state-slot-surrogate-and-eprop.puml) ([PNG](diagrams/04-object/rendered/55-snn-bitpacked1-spiking-state-slot-surrogate-and-eprop.png)) — `t = snn_t 64`: SNN 32× `BitPacked1` · 순수 함수형 `SpikingStateSlot` · Add-Only `spike_matmul` · `e-prop`
  - [56-gnn-csr-csc-topology-neighbor-sampler-and-gspmm-sddmm](diagrams/04-object/puml/56-gnn-csr-csc-topology-neighbor-sampler-and-gspmm-sddmm.puml) ([PNG](diagrams/04-object/rendered/56-gnn-csr-csc-topology-neighbor-sampler-and-gspmm-sddmm.png)) — `t = gnn_mb 42`: GNN 이중 `CSR/CSC` · METIS `GraphNeighborSampler` · Zero-`[|E|,d]` `gSDDMM+gSpMM`
  - [57-deformable-dcnv4-fp32-coord-and-3d-sparse-voxel-grid](diagrams/04-object/puml/57-deformable-dcnv4-fp32-coord-and-3d-sparse-voxel-grid.puml) ([PNG](diagrams/04-object/rendered/57-deformable-dcnv4-fp32-coord-and-3d-sparse-voxel-grid.png)) — `t = vis_step 88`: `DCNv4` `NHWC` + `FP32_COORD_REQUIRED` · 3D `SparseVoxelGrid` `implicit_sparse_gemm`
- **Wave 20 — `ADR-018`/`ADR-019` Single-Paradigm Deep Dives Part 2 (`58`–`60`, Complete)**:
  - [58-spectral-fft-fno-plan-cache-and-complex-mode-truncation](diagrams/04-object/puml/58-spectral-fft-fno-plan-cache-and-complex-mode-truncation.puml) ([PNG](diagrams/04-object/rendered/58-spectral-fft-fno-plan-cache-and-complex-mode-truncation.png)) — `t = pde_step 32`: 동적 `cuFFT`/Stockham · `SpectralPlanCache` · FNO `32×32` 복소 절단 · 에르미트 수반
  - [59-equivariant-e3-se3-segmented-tensor-product-and-cg-table](diagrams/04-object/puml/59-equivariant-e3-se3-segmented-tensor-product-and-cg-table.puml) ([PNG](diagrams/04-object/rendered/59-equivariant-e3-se3-segmented-tensor-product-and-cg-table.png)) — `t = mol_step 16`: `E(3)/SE(3)` Zero-Pad Irreps · 희소 CG 테이블(41/729) · 보존력 이중 역전파
  - [60-temporal-scan-ops-3mode-ssd-deltanet-ttt-and-dp-scan](diagrams/04-object/puml/60-temporal-scan-ops-3mode-ssd-deltanet-ttt-and-dp-scan.puml) ([PNG](diagrams/04-object/rendered/60-temporal-scan-ops-3mode-ssd-deltanet-ttt-and-dp-scan.png)) — `t = L 8192`: `TemporalScanOps` 3-모드 (Revolve · SSD/DeltaNet/TTT · FP32 `dp_scan`)
- **Final Wave 21 — `ADR-018`/`ADR-019` Final 4 (`61`–`64`, Complete — 64/64 Atomic Object Suite 100% Complete)**:
  - [61-scan-sort-ops-and-3dgs-diff-tile-raster-binning](diagrams/04-object/puml/61-scan-sort-ops-and-3dgs-diff-tile-raster-binning.puml) ([PNG](diagrams/04-object/rendered/61-scan-sort-ops-and-3dgs-diff-tile-raster-binning.png)) — `t = gs_frame 120`: 공용 `ScanSortOps`(`radix_sort`/`box_nms`) · 3DGS 8,160타일 비닝 & $O(1)$ `DiffTileRaster` VJP
  - [62-implicit-ode-adjoint-deq-continuous-and-kth-pinn](diagrams/04-object/puml/62-implicit-ode-adjoint-deq-continuous-and-kth-pinn.puml) ([PNG](diagrams/04-object/rendered/62-implicit-ode-adjoint-deq-continuous-and-kth-pinn.png)) — `t = ode 1.0->0.0`: `ImplicitAndOdeAdjoint` (DEQ IFT · $O(1)$ Adjoint ODE · $k$-차 PINN)
  - [63-l6-diffusion-flow-workflow-cfg-and-async-ema](diagrams/04-object/puml/63-l6-diffusion-flow-workflow-cfg-and-async-ema.puml) ([PNG](diagrams/04-object/rendered/63-l6-diffusion-flow-workflow-cfg-and-async-ema.png)) — `t = diff_step 8192`: L6 `DiffusionFlowWorkflow` (Flow-Matching · CFG · `HalEventToken` 비동기 `EMA`)
  - [64-dlrm-fused-ragged-embedding-3tier-cache-and-alltoall](diagrams/04-object/puml/64-dlrm-fused-ragged-embedding-3tier-cache-and-alltoall.puml) ([PNG](diagrams/04-object/rendered/64-dlrm-fused-ragged-embedding-3tier-cache-and-alltoall.png)) — `t = rec_step 2048`: DLRM `FusedRaggedEmbedding` (3계층 1.2 TiB 캐시 · Table/Col/Row `AllToAll`)

### 05. Sequence Diagrams (`diagrams/05-sequence/`) — 62 Atomic Interaction Protocols (4-Part Catalog Frozen; 4 Baseline Views Pending Wave 1 Refactor)
상세 명세: [09-sequence-architecture.md](09-sequence-architecture.md) · [diagrams/05-sequence/README.md](diagrams/05-sequence/README.md)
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
