# 05. Deployment Architecture Specification (12-View Detailed UML Deployment Suite)

> **Status**: Design Review Ready (12 Detailed Physical & Runtime Deployment Views)
> **Diagram Directory**: `diagrams/02-deployment/{puml,rendered}/`

---

## 1. 정밀 배치 아키텍처 구성 (12 Views)

상위 아키텍처 개요도(4종) 대비 3배의 해상도로, 물리 하드웨어(CPU/NUMA · Multi-GPU · TPU Pod · Edge UMA/NPU), 분산 토폴로지(Training Mesh · Disaggregated RL · Prefill/Decode Serving), 전용 포렌식 파이프라인, 다중 언어 임베딩, 양자화 스토리지 I/O, CI/CD 배포까지 12개의 독립 UML 배치도로 완전 분해했습니다.

| # | 배치도 | PlantUML | PNG | 핵심 명세 범위 |
| :---: | :--- | :---: | :---: | :--- |
| **01** | **Master System Topology** | [puml](diagrams/02-deployment/puml/01-master-system-topology.puml) | [png](diagrams/02-deployment/rendered/01-master-system-topology.png) | 4-Tier 전체 마스터 배치도 (Compiler/DLL/JIT Multi-Lang Clients ↔ L6 Framework & L5 Serving ↔ GPU/TPU/Edge Compute ↔ Binary Storage) |
| **02** | **CPU · NUMA · CorePartition** | [puml](diagrams/02-deployment/puml/02-cpu-numa-core-partition.puml) | [png](diagrams/02-deployment/rendered/02-cpu-numa-core-partition.png) | Dual-Socket NUMA 0/1 DRAM(64B First-Touch), L1/L2/L3 캐시, `Inference` / `Inspect` / `IO_Serve` 물리 코어 격리, BLIS/SIMD, UPI 최소화 |
| **03** | **Multi-GPU NVLink & HBM Node** | [puml](diagrams/02-deployment/puml/03-multi-gpu-nvlink-node.puml) | [png](diagrams/02-deployment/rendered/03-multi-gpu-nvlink-node.png) | 단일 노드 다중 GPU, PCIe Gen5 Pinned DMA Ring, HBM 4분할(Weights/Paged KV/Workspace/OnlineReduce), Compute·Collective·Telemetry 3중 스트림 & DeferredFree |
| **04** | **Cloud TPU Pod (PJRT / ICI)** | [puml](diagrams/02-deployment/puml/04-tpu-pod-pjrt-topology.puml) | [png](diagrams/02-deployment/rendered/04-tpu-pod-pjrt-topology.png) | TPU Host VM + `synop-translate(StableHLO)` + `PJRT(libtpu)` + MXU/VPU + 2D/3D ICI Torus + Multi-Slice DCN + GCS |
| **05** | **Edge / Apple Silicon UMA / NPU** | [puml](diagrams/02-deployment/puml/05-edge-uma-npu-gguf.puml) | [png](diagrams/02-deployment/rendered/05-edge-uma-npu-gguf.png) | 통합 물리 메모리(UMA Zero-Copy), `GGUF v3 (Q4_K/Q6_K/Q8_0)` 사전 역양자화 없는 `mmap`, P-Core/E-Core + Metal/Vulkan GPU + NPU 하이브리드 배치 |
| **06** | **Distributed Training Mesh** | [puml](diagrams/02-deployment/puml/06-distributed-training-mesh.puml) | [png](diagrams/02-deployment/rendered/06-distributed-training-mesh.png) | L6 `TrainWorkflow`·`CheckpointLifecycleManager` 오케스트레이션 하의 순수 `DeviceMesh [DP × TP × PP]` 연산 노드 및 NVLink/RDMA Collective |
| **07** | **L6 Framework & Checkpoint Cluster** | [puml](diagrams/02-deployment/puml/07-framework-orchestration-and-checkpointing.puml) | [png](diagrams/02-deployment/rendered/07-framework-orchestration-and-checkpointing.png) | L6 `synop-framework` 전속 워크플로(Train/Distill/Optional RL/Interpret/ServeGov) · `CheckpointLifecycleManager` · `ControlTransaction` 롤백 클러스터 |
| **08** | **Disaggregated Prefill / Decode Serving** | [puml](diagrams/02-deployment/puml/08-serving-disaggregated-prefill-decode.puml) | [png](diagrams/02-deployment/rendered/08-serving-disaggregated-prefill-decode.png) | L7 Prefix-Sticky LB → Gateway → Compute-bound Prefill Pool ↔ RDMA KV Page Transfer ↔ Bandwidth-bound Decode Pool(Multi-LoRA + Speculative + Live Telemetry) |
| **09** | **Forensics & Introspection Pipeline** | [puml](diagrams/02-deployment/puml/09-forensics-introspection-pipeline.puml) | [png](diagrams/02-deployment/rendered/09-forensics-introspection-pipeline.png) | `OnlineReduce`(HBM) + `AsyncOffload`(Pinned Ring → `CorePartition::Inspect` / Forensics Cluster) → `repr(C)` / Arrow C Data Zero-Copy 바이너리 스트림 |
| **10** | **Compiler-Level Multi-Language Runtime** | [puml](diagrams/02-deployment/puml/10-multi-language-runtime-embedding.puml) | [png](diagrams/02-deployment/rendered/10-multi-language-runtime-embedding.png) | Python(PyO3 No-GIL + AST→IR + JIT FnPtr + DLPack) · JVM(Panama FFM `SymbolLookup`→DLL/JIT FnPtr + `MemorySegment`) · C/C++(AOT `.dll`/`.so` + `synop.hpp`) |
| **11** | **Pure Weight & Quantization Storage I/O** | [puml](diagrams/02-deployment/puml/11-quantization-storage-io-pipeline.puml) | [png](diagrams/02-deployment/rendered/11-quantization-storage-io-pipeline.png) | HF/S3/NVMe → Page Cache `mmap` / Direct-IO Ring → `synop-translate` + `synop-dtype` → `Dense` & `BlockQuantized` 순수 가중치 메모리 배치 |
| **12** | **CI/CD & Native Artifact Deployment** | [puml](diagrams/02-deployment/puml/12-cicd-registry-artifact-deployment.puml) | [png](diagrams/02-deployment/rendered/12-cicd-registry-artifact-deployment.png) | GitHub Actions(`rustc`/`maturin`/`cbindgen`/`jextract`) → `crates.io` · `PyPI` · `Maven`/`libsynop.dll-.so` · `OCI` → Rust/Python/JVM/C++/K8s 배포 |
| **13** | **Cross-Platform OS & PAL Matrix** | [puml](diagrams/02-deployment/puml/13-cross-platform-os-pal-matrix.puml) | [png](diagrams/02-deployment/rendered/13-cross-platform-os-pal-matrix.png) | **Linux · Windows · macOS** 커널/스레드/NUMA·QoS/mmap/JIT(W^X·MAP_JIT)/동적 드라이버 로딩 차이를 `synop-hal::pal` 단일 방화벽으로 완전 격리 |
