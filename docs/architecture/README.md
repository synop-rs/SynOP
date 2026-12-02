# SynOP Architecture Documentation (UML Layered Repository)

이 디렉터리는 **SynOP** Pure Rust 멀티 하드웨어(Parallel-CPU · GPU · TPU · NPU) 딥러닝 프레임워크의 아키텍처 명세서와 **UML 계층별 다이어그램 저장소**입니다.

## Directory Layout (UML Layer Separation)

```text
docs/architecture/
├── README.md
├── 00-constitution.md               # 시스템 헌법 · 의존성 DAG · 9대 불변식 · 7대 ADR
├── 01-compute-core.md               # synop-dtype · L0 hal · L1 compute · L2 tensor
├── 02-nn-jit-inspect.md             # L3a nn/JIT · L3b inspect
├── 03-model-serve-translate.md      # L4 model · L5 serve · translate · ffi
├── 04-framework-and-roadmap.md      # L6 framework · 교차 감사 · 구현 로드맵
├── 05-deployment-architecture.md    # UML Deployment View (13 Detailed Views)
├── 06-component-architecture.md     # UML Component View (21 Detailed Views: 00..20)
├── 07-cross-platform-pal.md         # Windows · Linux · macOS OS 격리 계층 (synop-hal::pal)
└── diagrams/
    ├── 01-architecture/{puml,rendered}/    # 최상위 시스템 아키텍처 개요 (4)
    ├── 02-deployment/{puml,rendered}/      # 정밀 UML 배치도 (13)
    ├── 03-component/{puml,rendered}/       # 정밀 UML2 컴포넌트도 (21)
    ├── 04-object/{puml,rendered}/          # UML 객체도 — 런타임 스냅샷 (다음 단계)
    ├── 05-sequence/{puml,rendered}/        # UML 시퀀스도 (4, 확장 예정)
    ├── 06-class/{puml,rendered}/           # UML 클래스도 (2, 확장 예정)
    └── 07-state-activity/{puml,rendered}/  # 상태 머신 & 액티비티도 (2)
```

---

## Full Layer Architecture Overview

![SynOP Full Layer Architecture](diagrams/01-architecture/rendered/01-full-layer-dag.png)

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
- [10-multi-language-runtime-embedding](diagrams/02-deployment/puml/10-multi-language-runtime-embedding.puml) ([PNG](diagrams/02-deployment/rendered/10-multi-language-runtime-embedding.png))
- [11-quantization-storage-io-pipeline](diagrams/02-deployment/puml/11-quantization-storage-io-pipeline.puml) ([PNG](diagrams/02-deployment/rendered/11-quantization-storage-io-pipeline.png))
- [12-cicd-registry-artifact-deployment](diagrams/02-deployment/puml/12-cicd-registry-artifact-deployment.puml) ([PNG](diagrams/02-deployment/rendered/12-cicd-registry-artifact-deployment.png))
- [13-cross-platform-os-pal-matrix](diagrams/02-deployment/puml/13-cross-platform-os-pal-matrix.puml) ([PNG](diagrams/02-deployment/rendered/13-cross-platform-os-pal-matrix.png))

### 03. Component Diagrams (`diagrams/03-component/`) — 21 Detailed Views (`00` ~ `20`)
상세 명세: [06-component-architecture.md](06-component-architecture.md)
- [00-master-interfaces](diagrams/03-component/puml/00-master-interfaces.puml) ([PNG](diagrams/03-component/rendered/00-master-interfaces.png))
- [01-dtype-internals](diagrams/03-component/puml/01-dtype-internals.puml) ([PNG](diagrams/03-component/rendered/01-dtype-internals.png))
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
- [17-ffi-compiler-abi-and-jit-dll](diagrams/03-component/puml/17-ffi-compiler-abi-and-jit-dll.puml) ([PNG](diagrams/03-component/rendered/17-ffi-compiler-abi-and-jit-dll.png))
- [18-ffi-host-language-frontends](diagrams/03-component/puml/18-ffi-host-language-frontends.puml) ([PNG](diagrams/03-component/rendered/18-ffi-host-language-frontends.png))
- [19-framework-control-and-transactions](diagrams/03-component/puml/19-framework-control-and-transactions.puml) ([PNG](diagrams/03-component/rendered/19-framework-control-and-transactions.png))
- [20-framework-workflow-plugins](diagrams/03-component/puml/20-framework-workflow-plugins.puml) ([PNG](diagrams/03-component/rendered/20-framework-workflow-plugins.png))

### 04. Object Diagrams (`diagrams/04-object/`) — Next Phase
- [README](diagrams/04-object/README.md)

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
