# 05. Deployment Architecture Specification (UML Deployment View)

> **Status**: Design Review Ready
> **Diagrams**:
> - [deployment-01-system-topology.puml](diagrams/deployment-01-system-topology.puml) ([PNG](diagrams/rendered/deployment-01-system-topology.png))
> - [deployment-02-single-node-hardware-partition.puml](diagrams/deployment-02-single-node-hardware-partition.puml) ([PNG](diagrams/rendered/deployment-02-single-node-hardware-partition.png))
> - [deployment-03-distributed-training-align.puml](diagrams/deployment-03-distributed-training-align.puml) ([PNG](diagrams/rendered/deployment-03-distributed-training-align.png))
> - [deployment-04-cross-language-artifact-packaging.puml](diagrams/deployment-04-cross-language-artifact-packaging.puml) ([PNG](diagrams/rendered/deployment-04-cross-language-artifact-packaging.png))

---

## 1. 배치 아키텍처 개요 (4-View Deployment Suite)

SynOP은 단일 노트북/엣지 장치부터 멀티-GPU 워크스테이션, 대규모 이종 클러스터(GPU/TPU/NPU), 다중 호스트 언어(Python/Java/C++) 런타임까지 동일한 계층 경계로 배치됩니다. 이를 다음 4개의 상호보완적 UML 배치 관점으로 명세합니다.

### View 1. 전체 4-Tier 시스템 마스터 토폴로지 (`deployment-01`)
- **Tier 1 (Multi-Language Host Clients)**: Python(`synop-rs.whl` PyO3 No-GIL + DLPack), JVM(`synop-java.jar` JDK 22+ Panama FFM + Off-Heap `MemorySegment`), Native C/C++(`synop.h`/`libsynop_ffi.so`) 호스트 환경.
- **Tier 2 (Gateway & Control Plane)**: `synop-serve` 게이트웨이(OpenAI HTTP/SSE, gRPC, `BatchScheduler`)와 `synop-framework` 제어 평면(`ControlPlane`, `PolicyEngine`, `ControlTransaction`).
- **Tier 3 (Heterogeneous Compute Cluster)**: 물리 프로세서 독립성을 유지하는 Multi-GPU 서버 노드, Cloud TPU Pod(PJRT/StableHLO), Edge/UMA/NPU 노드(Apple Silicon Metal/Vulkan/NPU + GGUF mmap) 및 Collective Interconnect(NVLink/RDMA/ICI).
- **Tier 4 (Artifact & Telemetry Storage)**: 가중치/모델 저장소(`safetensors`, `GGUF v3`, `SavedModel`, `Orbax`, `ONNX`)와 포렌식·감사 저장소(`InspectionReport` FlatBuffers, 스펙트럼/그래디언트 시계열, `AuditLog`).

### View 2. 단일 노드 내부 하드웨어 · NUMA · CorePartition 배치 (`deployment-02`)
- **CPU 코어 3분할 격리**:
  - `CorePartition::Inference`: 수치 커널 전용 물리 코어(BLIS 캐시 타일링 + AVX-512/AVX2/NEON, Hybrid Spin-Park `50µs`, SMT 제외).
  - `CorePartition::Inspect`: 파라미터·그래디언트 행렬 SVD/포렌식 전용 격리 물리 코어 — 메인 추론/학습 지연 간섭 0%.
  - `CorePartition::IO_Serve`: HTTP/gRPC/Tokenizer/Async Prefetch 전용 코어.
- **호스트 메모리 5영역 분리**: NUMA 로컬 64B 정렬 슬랩(First-Touch), Pinned DMA Staging Ring, OS Page Cache `mmap`(GGUF/safetensors Zero-Copy), 외부 언어 Zero-Copy Arena(DLPack / JVM `MemorySegment`).
- **가속기 HBM & 멀티 스트림**: Weights(Dense 또는 BlockQuantized) · Paged KV-Cache · Workspace · OnlineReduce Scratchpad를 통합 풀로 관리하고, Main Compute / Collective / Async Telemetry D2H 3개 스트림을 `EventHandle`로 동기화.

### View 3. 분산 학습 · RL/정렬 · Forensics-in-the-Loop 클러스터 (`deployment-03`)
- **Coordinator Node**: `AlignFramework` / `TrainFramework` + `PolicyEngine` + 원자적 `ControlTransaction` 관리자.
- **Rollout Pool (Nodes 1..R)**: `synop-serve` + FP8/BF16 Policy Replica + Paged KV + `LiveTelemetrySidecar`로 고속 롤아웃 생성.
- **Training Pool (Nodes R+1..N)**: `DeviceMesh [dp, tp, pp]` 위에서 Trainable Policy + Frozen/Quantized Reference + Reward Net 조율, `GradTap`/`GradProjectOut` 및 각 노드 `CorePartition::Inspect`로 비동기 파라미터·그래디언트 행렬 분석 스트리밍.
- **Fabric & Storage**: RDMA/InfiniBand/NVLink를 통한 그래디언트 집합 통신과 Rollout 가중치 비동기 동기화, Lustre/NVMe-oF/S3 체크포인트 및 롤백 스냅샷 저장.

### View 4. 바이너리 아티팩트 · 패키지 레지스트리 · 타깃 런타임 (`deployment-04`)
- 단일 CI/CD 파이프라인(`Cargo Workspace` + `synop_schema.fbs` + `cbindgen`/`maturin`/`flatc`/`jextract`)에서 4대 레지스트리 산출물을 일관되게 배포:
  - **crates.io**: `synop` 파사드 + 10개 계층별 독립 크레이트
  - **PyPI**: `synop-rs` 멀티 플랫폼 휠(`manylinux`, `macOS arm64`, `Windows x64`, `sdist`)
  - **Maven Central / Native Release**: `synop-java.jar` + `libsynop_ffi.so/.dylib/.dll` + `synop.h/.hpp`
  - **OCI Container Registry**: `synop-serve:cuda` / `cpu-avx512` / `rocm` / `tpu` 컨테이너 이미지
