# SynOP Architecture Documentation (Design Freeze Baseline)

이 디렉터리는 **SynOP** Pure Rust 멀티 하드웨어(Parallel-CPU · GPU · TPU · NPU) 딥러닝 프레임워크의 확정된 아키텍처 명세서와 PlantUML 다이어그램 원본(`.puml`) 및 렌더링 이미지(`.png`)를 관리합니다.

## Architecture Specification Index

| 문서 | 담당 계층 | 핵심 내용 |
| :--- | :--- | :--- |
| [00-constitution.md](00-constitution.md) | System-wide | 9계층 + Foundation 의존성 DAG, 금지 규칙 매트릭스, 8대 불변식, 6대 확정 ADR |
| [01-compute-core.md](01-compute-core.md) | `synop-dtype` · L0 `synop-hal` · L1 `synop-compute` · L2 `synop-tensor` | Pure Rust 부동소수점/블록 양자화(`GGUF`/`MXFP`), 1급 Parallel-CPU(격리 풀·CorePartition·NUMA·BLIS·SIMD), `UnifiedProcessor`(MLX식 Lazy Graph), 독립 행렬·`linalg` |
| [02-nn-jit-inspect.md](02-nn-jit-inspect.md) | L3a `synop-nn` · L3b `synop-inspect` | `PathRegistry`, Dual Autograd(VJP+JVP+QAT/STE), SSA IR & 6단계 JIT(Zero-Cost Probe Weaving), 범용 파라미터·그래디언트·활성화·양자화 분석 플랫폼 |
| [03-model-serve-translate.md](03-model-serve-translate.md) | L4 `synop-model` · L5 `synop-serve` · `synop-translate` · `synop-ffi` | 다중 뉴럴넷 `Model`, Continuous Batching & Paged KV `ServingEngine`, ML 생태계 번역(PyTorch/TF/JAX/HF/GGUF/ONNX), 다중 언어 ABI/Schema(Python/C/Java) |
| [04-framework-and-roadmap.md](04-framework-and-roadmap.md) | L6 `synop-framework` | 폐루프 `ControlPlane`(`Observe → Analyze → Decide → Act`), `PrecisionHandle`, `ControlTransaction` 롤백, 교차 무결성 감사, Phase 0~6 워터폴 구현 로드맵 |
| [05-deployment-architecture.md](05-deployment-architecture.md) | UML Deployment View | 4-Tier 시스템 토폴로지, 단일 노드 NUMA·CorePartition·HBM 배치, 분산 학습/정렬 클러스터, Rust/Python/C++/Java 배포 아티팩트 |

---

## Full Layer Architecture Overview

![SynOP Full Layer Architecture](diagrams/rendered/00-full-layer-dag.png)

## PlantUML Diagram Catalog (`diagrams/` & `diagrams/rendered/`)

| Gate | PlantUML Source | Rendered PNG | 다이어그램 주제 |
| :--- | :--- | :--- | :--- |
| **Gate 0** | [00-full-layer-dag.puml](diagrams/00-full-layer-dag.puml) | [PNG](diagrams/rendered/00-full-layer-dag.png) | 전체 계층 컴포넌트 및 단방향 의존성 DAG |
| **Gate 0** | [00-compute-and-quantization.puml](diagrams/00-compute-and-quantization.puml) | [PNG](diagrams/rendered/00-compute-and-quantization.png) | Compute Core + 수치/양자화 통합 개요 |
| **Gate 0** | [00-introspection-and-control.puml](diagrams/00-introspection-and-control.puml) | [PNG](diagrams/rendered/00-introspection-and-control.png) | NN/JIT + 내부 분석 + Model/Serve/Framework 개요 |
| **Gate 0** | [00-dual-axis-translator.puml](diagrams/00-dual-axis-translator.puml) | [PNG](diagrams/rendered/00-dual-axis-translator.png) | 2축 Translator(ML 프레임워크 + 다중 호스트 언어) 개요 |
| **Gate 1** | [01-dtype-and-quantization.puml](diagrams/01-dtype-and-quantization.puml) | [PNG](diagrams/rendered/01-dtype-and-quantization.png) | `synop-dtype` 커스텀 부동소수점 & 블록 양자화 클래스 모델 |
| **Gate 1** | [01-parallel-cpu-architecture.puml](diagrams/01-parallel-cpu-architecture.puml) | [PNG](diagrams/rendered/01-parallel-cpu-architecture.png) | `synop-hal::cpu` 격리 쓰레드 풀·Adaptive Dispatch·BLIS 시퀀스 |
| **Gate 1** | [01-unified-processor-lifecycle.puml](diagrams/01-unified-processor-lifecycle.puml) | [PNG](diagrams/rendered/01-unified-processor-lifecycle.png) | `UnifiedProcessor` MLX식 Lazy Graph 상태 머신 |
| **Gate 2** | [02-jit-and-probe-weaving.puml](diagrams/02-jit-and-probe-weaving.puml) | [PNG](diagrams/rendered/02-jit-and-probe-weaving.png) | 6단계 JIT 컴파일 & Zero-Cost Probe IR Weaving 파이프라인 |
| **Gate 2** | [02-inspect-platform-class.puml](diagrams/02-inspect-platform-class.puml) | [PNG](diagrams/rendered/02-inspect-platform-class.png) | `synop-inspect` 플러그인 및 4대 분석 도메인 클래스 모델 |
| **Gate 2** | [02-realtime-grad-param-inspection.puml](diagrams/02-realtime-grad-param-inspection.puml) | [PNG](diagrams/rendered/02-realtime-grad-param-inspection.png) | OOM-Safe 실시간 파라미터·그래디언트 행렬 분석 시퀀스 |
| **Gate 3** | [03-model-and-serving.puml](diagrams/03-model-and-serving.puml) | [PNG](diagrams/rendered/03-model-and-serving.png) | `synop-model` & `synop-serve` 내부 컴포넌트 아키텍처 |
| **Gate 3** | [03-ml-framework-translation.puml](diagrams/03-ml-framework-translation.puml) | [PNG](diagrams/rendered/03-ml-framework-translation.png) | PyTorch/TensorFlow/JAX/HF/GGUF 양방향 번역 시퀀스 |
| **Gate 3** | [03-cross-language-ffi.puml](diagrams/03-cross-language-ffi.puml) | [PNG](diagrams/rendered/03-cross-language-ffi.png) | `synop-ffi` Stable C-ABI · Canonical Schema · Python/C/Java 브리지 |
| **Gate 4** | [04-framework-control-plane.puml](diagrams/04-framework-control-plane.puml) | [PNG](diagrams/rendered/04-framework-control-plane.png) | `synop-framework` 폐루프 제어 평면 컴포넌트 아키텍처 |
| **Gate 4** | [04-e2e-precision-control-sequence.puml](diagrams/04-e2e-precision-control-sequence.puml) | [PNG](diagrams/rendered/04-e2e-precision-control-sequence.png) | 다중 언어 → 코어 → 포렌식 → 정밀 보정 End-to-End 시퀀스 |
| **Deployment** | [deployment-01-system-topology.puml](diagrams/deployment-01-system-topology.puml) | [PNG](diagrams/rendered/deployment-01-system-topology.png) | 전체 4-Tier 시스템 마스터 배치도 |
| **Deployment** | [deployment-02-single-node-hardware-partition.puml](diagrams/deployment-02-single-node-hardware-partition.puml) | [PNG](diagrams/rendered/deployment-02-single-node-hardware-partition.png) | 단일 노드 내부 NUMA · CorePartition · HBM · 멀티스트림 배치도 |
| **Deployment** | [deployment-03-distributed-training-align.puml](diagrams/deployment-03-distributed-training-align.puml) | [PNG](diagrams/rendered/deployment-03-distributed-training-align.png) | 분산 학습 · RL/정렬 · Forensics-in-the-Loop 클러스터 배치도 |
| **Deployment** | [deployment-04-cross-language-artifact-packaging.puml](diagrams/deployment-04-cross-language-artifact-packaging.puml) | [PNG](diagrams/rendered/deployment-04-cross-language-artifact-packaging.png) | Rust / Python / C++ / Java / OCI 배포 아티팩트 및 런타임 배치도 |
