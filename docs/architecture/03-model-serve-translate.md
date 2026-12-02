# 03. Model Governance, Serving Engine & Dual-Axis Translation (`synop-model` · `synop-serve` · `synop-translate` · `synop-ffi`)

> **Status**: Design Frozen (Baseline v1.0)
> **Diagrams**: [03-model-and-serving.puml](diagrams/03-model-and-serving.puml) · [03-ml-framework-translation.puml](diagrams/03-ml-framework-translation.puml) · [03-cross-language-ffi.puml](diagrams/03-cross-language-ffi.puml)

## 1. Layer 4: `synop-model` (다중 뉴럴넷 조직 & 운영 모델)

`NeuralNet`(순수 연산 그래프)과 `Model`(운영·상태·다중 넷 조직 엔티티)을 명확히 분리한다.

- **`NetRegistry`**: 하나 이상의 `NeuralNet`을 역할 키(`NetRole`)로 조직한다(LLM `embed+backbone+lm_head`, Speculative `draft+target`, VLM `vision+projector+llm`, RL `policy+ref+value`, Diffusion `text_enc+dit+vae`). 모든 파라미터는 `"{net_role}::{param_path}"`로 통합 주소화된다.
- **`StateBank`**: KV-Cache, SSM Recurrent State, FP8 `amax_history`, Running Stats 등 모든 영속 가변 상태를 명시적 `StateSlot`으로 관리한다(ADR-003).
- **`AdapterBank`**: 동결 Base Weight 복제 없이 LoRA/DoRA/Steering 슬롯을 런타임 핫스왑·배치 혼합 적용한다.
- **`PrecisionMap` & `QuantPlan`**: `ParamSelector` 기반 레이어별 `StorageFormat` 정책을 관리하며 L3b의 SQNR 포렌식 결과로 동적 갱신 가능하다.
- **`ModalityContract` & `CheckpointIO`**: 토크나이저/비전/오디오 전·후처리는 `InputCodec`/`OutputCodec` 플러그인으로 분리하고, 체크포인트는 Zero-Copy mmap 및 샤딩 매니페스트 계약을 따른다.

---

## 2. Layer 5: `synop-serve` (고성능 서빙 엔진)

`ServeModel`(`GenerativeModel`, `EmbeddingModel`, `MultimodalModel`, `ScoringModel`)을 구현한 모든 `Model`을 그대로 서빙 엔진으로 승격시킨다.

- **`EngineCore` & Transport 분리**: 코어 비동기 엔진과 OpenAI HTTP/SSE, gRPC, 인프로세스 Rust/FFI 호출 어댑터를 완전 분리한다.
- **`BatchScheduler`**: Chunked Prefill + Decode 인터리빙, Priority Queue, 메모리 압박 시 Swap-out/Recompute Preemption 정책.
- **`PagedStatePool`**: L1 `UnifiedProcessor`의 Paged Block Pool 위에서 Paged KV-Cache, Prefix Radix Tree 공유 캐시, 하이브리드 SSM 슬롯을 통합 관리한다.
- **`SpeculativeCoordinator` & Multi-Adapter**: `NetRegistry`의 `draft`+`target` 네이티브 연동 및 요청별 다중 LoRA 배치 디스패치.
- **`LiveTelemetrySidecar`**: 샘플링된 요청에 `CapturePolicy::AsyncOffload(CorePartition::Inspect)`로 비침습적 `ProbePlan`을 연결해 메인 추론 지연 없이 실시간 활성화 드리프트·Outlier를 모니터링한다.

---

## 3. Interop Axis 1: `synop-translate` (ML 생태계 Hub-and-Spoke 번역)

외부 프레임워크 간 $N^2$ 변환을 배제하고 **SynOP Canonical Hub (`SynopIR` + `ModelSpec` + `ParamStore` + `DLPack`)**를 중심으로 양방향 번역한다(Frozen Decision G3-Q3).

| 대상 생태계 | 가중치 / 체크포인트 | 그래프 / IR | 핵심 규칙 |
| :--- | :--- | :--- | :--- |
| **PyTorch** | `safetensors`, 무-pickle PyTorch zip reader, `state_dict` | `torch.export` (`ExportedProgram`/ATen) ↔ `SynopIR` | Stateful RNG → Stateless PRNG, SDPA mask 정규화 |
| **TensorFlow / Keras** | `SavedModel` variables, Checkpoint v2, `.h5` | `StableHLO` / GraphDef ↔ `SynopIR` | `NHWC ↔ NCHW`, Dense kernel 전치, `SAME` 패딩 전개 |
| **JAX / Flax / Orbax** | Orbax / PyTree 평탄화 ↔ `ParamPath` | **`StableHLO` ↔ `SynopIR`** (TPU PJRT 직결) | `cond`/`scan` 1:1 매핑, `NamedSharding` ↔ `DeviceMesh` |
| **HuggingFace** | 샤딩 `safetensors` mmap, `config.json`, `tokenizer.json` | `ArchTranslator` 블루프린트 자동 조립 | Fused QKV 분리/병합, RoPE 레이아웃 변환, tied weight |
| **GGUF (llama.cpp)** | **`GGUF v3` Zero-Copy mmap 파서/라이터** | GGUF 메타데이터 → `ModelSpec` + 내장 토크나이저 | **사전 역양자화 없이 `BlockQuantized`로 직접 매핑** |
| **ONNX** | External data / initializer | `ONNX Protobuf` ↔ `SynopIR` | QDQ 패턴 → SynOP Quantized Op 매칭 |
| **Runtime Tensor** | **DLPack v1.0** (`DLManagedTensorVersioned`) | Zero-Copy 텐서 교환 | 스트림 동기화 + 양자화 `(tensor, scale)` 쌍 |

모든 변환 경로는 `EquivalenceVerifier`로 원본 대비 `max_abs_err`, `rel_err`, `cosine_sim`, 레이어별 SQNR을 자동 교차 검증한다.

---

## 4. Interop Axis 2: `synop-ffi` (Python · C/C++ · Java 다중 언어 ABI & 스키마 번역)

타 언어가 SynOP의 구성요건(그래프, 모델 스펙, 양자화 플랜, 분석 플랜, 제어 정책)을 자기 언어 네이티브 객체로 번역·조립·호출할 수 있도록 3중 브리지를 제공한다(Frozen Decisions G3-Q1, G3-Q2).

1. **Panic Firewall & Stable C-ABI (`synop.h`)**: 모든 `extern "C"` 진입점에 `catch_unwind` 방화벽을 강제하고, `#[repr(C)]` Opaque Handle + 명시적 `retain`/`release` + 스레드 로컬 구조화 에러(`SynopStatus`)를 제공한다.
2. **Canonical Wire Schema (FlatBuffers + JSON)**: 단일 `.fbs` 스키마에서 Rust·Python·C++·Java 타입을 생성해 `IrGraph`, `ModelSpec`, `QuantPlan`, `ProbePlan`, `InspectionReport`, `ControlPolicy`를 무손실 양방향 번역한다. 대용량 텐서는 직렬화하지 않고 DLPack / Off-heap 포인터 + `ExternalBufferDeleter`로 Zero-Copy 전달한다.
3. **언어별 공식 어댑터**:
   - **Python (`synop-rs`)**: PyO3 + maturin 네이티브 바인딩 + `py.allow_threads` No-GIL 실행 + `__dlpack__`.
   - **C / C++**: `cbindgen` 생성 `synop.h` + RAII `synop.hpp`.
   - **Java / Kotlin (JVM)**: **JDK 22+ Project Panama FFM (`java.lang.foreign`)** 1급 타깃 + `MemorySegment` Off-Heap Zero-Copy + 선택적 구버전 JNI 래퍼.
