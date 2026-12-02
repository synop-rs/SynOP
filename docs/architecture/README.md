# SynOP Architecture Documentation (UML Layered Repository)

이 디렉터리는 **SynOP** Pure Rust 멀티 하드웨어(Parallel-CPU · GPU · TPU · NPU) 딥러닝 프레임워크의 아키텍처 명세서와 **UML 계층별 다이어그램 저장소**입니다.

## Directory Layout (UML Layer Separation)

```text
docs/architecture/
├── README.md
├── 00-constitution.md               # 시스템 헌법 · 의존성 DAG · 8대 불변식 · 6대 ADR
├── 01-compute-core.md               # synop-dtype · L0 hal · L1 compute · L2 tensor
├── 02-nn-jit-inspect.md             # L3a nn/JIT · L3b inspect
├── 03-model-serve-translate.md      # L4 model · L5 serve · translate · ffi
├── 04-framework-and-roadmap.md      # L6 framework · 교차 감사 · 구현 로드맵
├── 05-deployment-architecture.md    # UML Deployment View (12 Detailed Views)
├── 06-component-architecture.md     # UML Component View (Provided/Required Interfaces)
├── 07-cross-platform-pal.md         # Windows · Linux · macOS OS 격리 계층 (synop-hal::pal)
└── diagrams/
    ├── 01-architecture/{puml,rendered}/    # 최상위 시스템 아키텍처 개요 (4)
    ├── 02-deployment/{puml,rendered}/      # 정밀 UML 배치도 (13)
    ├── 03-component/{puml,rendered}/       # UML2 컴포넌트 & 인터페이스 계약도 (7)
    ├── 04-object/{puml,rendered}/          # UML 객체도 — 런타임 스냅샷 (예정)
    ├── 05-sequence/{puml,rendered}/        # UML 시퀀스도 (4, 확장 예정)
    ├── 06-class/{puml,rendered}/           # UML 클래스도 (2, 확장 예정)
    └── 07-state-activity/{puml,rendered}/  # 상태 머신 & 액티비티도 (2)
```

---

## Full Layer Architecture Overview

![SynOP Full Layer Architecture](diagrams/01-architecture/rendered/01-full-layer-dag.png)

## Diagram Index by UML Layer

### 01. Architecture Overviews (`diagrams/01-architecture/`) — 4 Views
- [01-full-layer-dag](diagrams/01-architecture/puml/01-full-layer-dag.puml) ([PNG](diagrams/01-architecture/rendered/01-full-layer-dag.png)) — 전체 계층 컴포넌트 및 단방향 의존성 DAG
- [02-compute-and-quantization](diagrams/01-architecture/puml/02-compute-and-quantization.puml) ([PNG](diagrams/01-architecture/rendered/02-compute-and-quantization.png)) — Compute Core + 수치/양자화 통합 개요
- [03-introspection-and-control](diagrams/01-architecture/puml/03-introspection-and-control.puml) ([PNG](diagrams/01-architecture/rendered/03-introspection-and-control.png)) — NN/JIT + 내부 분석 + Model/Serve/Framework 개요
- [04-dual-axis-translator](diagrams/01-architecture/puml/04-dual-axis-translator.puml) ([PNG](diagrams/01-architecture/rendered/04-dual-axis-translator.png)) — 2축 Translator(ML 생태계 + 다중 호스트 언어) 개요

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

### 03. Component Diagrams (`diagrams/03-component/`) — Zoned Detailed Suite
상세 명세: [06-component-architecture.md](06-component-architecture.md)
- **Master Overviews**:
  - [01-master-interfaces](diagrams/03-component/puml/01-master-interfaces.puml) ([PNG](diagrams/03-component/rendered/01-master-interfaces.png))
  - [02-compute-storage-engine](diagrams/03-component/puml/02-compute-storage-engine.puml) ([PNG](diagrams/03-component/rendered/02-compute-storage-engine.png))
  - [03-nn-jit-inspect-model](diagrams/03-component/puml/03-nn-jit-inspect-model.puml) ([PNG](diagrams/03-component/rendered/03-nn-jit-inspect-model.png))
  - [04-serve-framework-interop](diagrams/03-component/puml/04-serve-framework-interop.puml) ([PNG](diagrams/03-component/rendered/04-serve-framework-interop.png))
  - [05-model-and-serving](diagrams/03-component/puml/05-model-and-serving.puml) ([PNG](diagrams/03-component/rendered/05-model-and-serving.png))
  - [06-cross-language-ffi](diagrams/03-component/puml/06-cross-language-ffi.puml) ([PNG](diagrams/03-component/rendered/06-cross-language-ffi.png))
  - [07-framework-control-plane](diagrams/03-component/puml/07-framework-control-plane.puml) ([PNG](diagrams/03-component/rendered/07-framework-control-plane.png))
- **Zone 1 (`synop-dtype` + `synop-hal` PAL / Parallel-CPU / Accelerators & Collective)**:
  - [z1-01-dtype-internals](diagrams/03-component/puml/z1-01-dtype-internals.puml) ([PNG](diagrams/03-component/rendered/z1-01-dtype-internals.png))
  - [z1-02-hal-pal-and-parallel-cpu](diagrams/03-component/puml/z1-02-hal-pal-and-parallel-cpu.puml) ([PNG](diagrams/03-component/rendered/z1-02-hal-pal-and-parallel-cpu.png))
  - [z1-03-hal-accelerators-and-collective](diagrams/03-component/puml/z1-03-hal-accelerators-and-collective.puml) ([PNG](diagrams/03-component/rendered/z1-03-hal-accelerators-and-collective.png))

### 04. Object Diagrams (`diagrams/04-object/`) — Scheduled Next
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
