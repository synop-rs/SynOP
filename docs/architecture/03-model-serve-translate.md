# 03. Model Organization, Serving Engine & Compiler-Level Dual-Axis Interop (`synop-model` · `synop-serve` · `synop-translate` · `synop-ffi`)

> **Status**: Design Frozen (Baseline v1.1 — Strict Layer Purity & Compiler-Level ABI)
> **Diagrams**: [13-model-composition-and-state.puml](diagrams/03-component/puml/13-model-composition-and-state.puml) · [14-serve-scheduler-and-paged-kv.puml](diagrams/03-component/puml/14-serve-scheduler-and-paged-kv.puml) · [16-translate-ml-ir-and-weights.puml](diagrams/03-component/puml/16-translate-ml-ir-and-weights.puml) · [17-ffi-compiler-abi-and-jit-dll.puml](diagrams/03-component/puml/17-ffi-compiler-abi-and-jit-dll.puml) · [03-ml-framework-translation.puml](diagrams/05-sequence/puml/03-ml-framework-translation.puml)

## 1. Layer 4: `synop-model` (다중 뉴럴넷 조직 & 런타임 모델 단위)

`NeuralNet`(순수 연산 그래프)을 조직해 **운영·추론 가능한 `Model` 단위**로 캡슐화한다. **학습 루프, 강화학습(RL) 정책, 체크포인트 버저닝·저장·롤백 관리는 L4의 책임이 아니며 오직 L6 `synop-framework`에 귀속된다.**

- **`NetRegistry`**: 하나 이상의 `NeuralNet`을 역할 키(`NetRole`)로 조직한다(예: `embed` + `backbone` + `head`, `encoder` + `decoder`, `vision_enc` + `projector` + `lm`, `draft` + `target`). 모든 파라미터는 `"{net_role}::{param_path}"`로 통합 주소화된다.
- **`StateBank`**: KV-Cache, SSM Recurrent State, FP8 `amax_history`, Running Stats 등 런타임 실행 상태만 명시적 `StateSlot`으로 관리한다.
- **`AdapterBank`**: 동결 Base Weight 복제 없이 LoRA/DoRA/Steering 슬롯을 런타임 핫스왑·배치 혼합 적용한다.
- **`PrecisionMap` & `QuantPlan`**: `ParamSelector` 기반 레이어별 `StorageFormat` 정책을 관리한다.
- **`ModalityContract` & `WeightBinding`**: 토크나이저/비전/오디오 전·후처리 플러그인과, 외부/상위 계층이 공급하는 가중치 버퍼를 파라미터 경로에 바인딩하는 순수 메모리 바인딩 계약만 제공한다.

---

## 2. Layer 5: `synop-serve` (순수 추론 서빙 엔진)

`ServeModel`(`GenerativeModel`, `EmbeddingModel`, `MultimodalModel`, `ScoringModel`)을 구현한 모든 `Model`을 고성능 추론 서빙 엔진으로 승격시킨다.

- **`EngineCore` & Transport 분리**: 코어 비동기 추론 큐와 프로토콜 어댑터(HTTP/SSE, gRPC, 인프로세스 네이티브 DLL/FFI 호출)를 완전 분리한다.
- **`BatchScheduler`**: Chunked Prefill + Decode 인터리빙, Priority Queue, 메모리 압박 시 Swap-out/Recompute Preemption 정책.
- **`PagedStatePool`**: L1 `UnifiedProcessor`의 Paged Block Pool 위에서 Paged KV-Cache, Prefix Radix Tree 공유 캐시, 하이브리드 SSM 슬롯을 통합 관리한다.
- **`SpeculativeCoordinator` & Multi-Adapter**: `NetRegistry`의 `draft`+`target` 연동 및 요청별 다중 LoRA 배치 디스패치.
- **`LiveTelemetrySidecar`**: 샘플링된 요청에 `CapturePolicy::AsyncOffload(CorePartition::Inspect)`로 비침습적 `ProbePlan`을 연결해 메인 추론 지연 없이 실시간 활성화 드리프트·Outlier를 관측한다.

---

## 3. Interop Axis 1: `synop-translate` (컴파일러 IR 및 바이너리 모델 번역)

외부 ML 프레임워크와 **SynOP Canonical Compiler IR (`SynopIR`) · `ParamStore` · `DLPack`**을 허브로 양방향 번역한다.

| 대상 생태계 | 가중치 / 바이너리 포맷 | 컴파일러 IR 경로 | 핵심 변환 규칙 |
| :--- | :--- | :--- | :--- |
| **PyTorch** | `safetensors`, 무-pickle PyTorch zip reader, `state_dict` | `torch.export` (`ExportedProgram`/ATen Core IR) ↔ `SynopIR` | Stateful RNG → Stateless PRNG, SDPA mask 정규화 |
| **TensorFlow / Keras** | `SavedModel` variables, `.h5` | **`StableHLO`** / TF GraphDef ↔ `SynopIR` | `NHWC ↔ NCHW`, Dense kernel 전치, `SAME` 패딩 전개 |
| **JAX / Flax / Orbax** | Orbax / PyTree 평탄화 ↔ `ParamPath` | **`StableHLO` ↔ `SynopIR`** (TPU PJRT 직결) | `cond`/`scan` 1:1 매핑, `NamedSharding` ↔ `DeviceMesh` |
| **HuggingFace** | 샤딩 `safetensors` mmap, `config.json`, `tokenizer.json` | `ArchTranslator` 그래프 조립 | Fused QKV 분리/병합, RoPE 레이아웃 변환, tied weight |
| **GGUF (llama.cpp)** | **`GGUF v3` Zero-Copy mmap 파서/라이터** | GGUF 메타데이터 → `ModelSpec` + 내장 토크나이저 | **사전 역양자화 없이 `BlockQuantized`로 직접 매핑** |
| **ONNX** | External data / initializer | `ONNX IR` ↔ `SynopIR` | QDQ 패턴 → SynOP Quantized Op 매칭 |
| **Runtime Tensor** | **DLPack v1.0** (`DLManagedTensorVersioned`) | 프로세스 내 Zero-Copy 텐서 교환 | 스트림 동기화 + 양자화 `(tensor, scale)` 쌍 |

---

## 4. Interop Axis 2: `synop-ffi` (컴파일러·DLL·JIT 레벨 다중 언어 상호운용)

Python · C/C++ · Java가 JSON/문자열을 주고받으며 간접 통신하는 방식은 배제한다. 모든 호스트 언어는 **컴파일러 IR, 네이티브 공유 라이브러리(`.dll`/`.so`/`.dylib`), In-Memory JIT 네이티브 함수 포인터(`extern "C"`), 그리고 고정 바이너리 메모리 ABI**로 SynOP 코어와 직접 소통한다.

1. **AOT 네이티브 공유 라이브러리 & In-Memory JIT 심볼 노출**:
   - **AOT Compiler Output**: `synop-nn::jit`가 모델/그래프를 타깃 OS의 네이티브 공유 라이브러리(`model_compiled.dll` / `.so` / `.dylib`)와 `extern "C"` 심볼 테이블로 컴파일하면, C/C++·Java·Python이 SynOP 전체 런타임 없이도 해당 DLL/SO를 직접 링크·호출할 수 있다.
   - **In-Memory JIT Native Entrypoint**: 런타임에 JIT 컴파일된 `ExecutableProgram`은 호스트 언어에서 직접 호출 가능한 `extern "C" fn(*const SynopTensorDesc, usize, *mut SynopTensorDesc, usize) -> SynopStatus` 네이티브 함수 포인터를 노출한다.
2. **Compiler-Level Cross-Language IR Builder (`C-ABI IR Builder`)**:
   - 타 언어가 JSON 문서를 조립하는 대신, **LLVM C-API / MLIR C-API 스타일의 네이티브 C-ABI IR Builder(`synop_ir_module_new`, `synop_ir_emit_matmul`, `synop_ir_emit_cond`, `synop_ir_attach_probe`, `synop_ir_compile_jit`, `synop_ir_emit_shared_lib`)**를 직접 호출해 SynOP SSA IR을 구성·컴파일한다.
   - Python(`@synop.jit` AST/Bytecode 트레이서), Java(JDK Babylon Code Reflection / Panama FFM IR Builder), C++(Expression Template / Clang-LLVM IR 브리지)가 모두 동일한 SynOP 컴파일러 파이프라인으로 직결된다.
3. **Zero-Copy Binary Memory & Panic Firewall**:
   - 모든 `extern "C"` 경계에 `catch_unwind` 방화벽을 강제하고, `#[repr(C)]` Opaque Handle(`retain`/`release`)과 **`#[repr(C)] SynopTensorDesc` + DLPack v1.0 + `Arrow C Data Interface`**로 텐서·포렌식 스펙트럼 배열을 Zero-Copy 교환한다.
   - **Python**: PyO3 + maturin 네이티브 확장(`.so`/`.pyd`) + `py.allow_threads` No-GIL + DLPack.
   - **C / C++**: `libsynop.dll/.so/.dylib` + `cbindgen` 생성 `synop.h` + RAII `synop.hpp` + JIT 함수 포인터 직접 호출.
   - **Java / Kotlin (JVM)**: **JDK 22+ Project Panama FFM (`SymbolLookup` + `Linker.downcallHandle`)**으로 `libsynop.dll/.so` 및 AOT/JIT 컴파일된 네이티브 함수 포인터를 직접 바인딩하고 `MemorySegment`로 Off-Heap Zero-Copy 텐서 접근(구버전 JVM은 선택 JNI 래퍼).
