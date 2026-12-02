# 00. SynOP System Constitution & Layer Contracts

> **Status**: Design Frozen (Baseline v1.1 — Strict Layer Purity & Compiler-Level Cross-Language ABI)
> **Diagrams**: [01-full-layer-dag.puml](diagrams/01-architecture/puml/01-full-layer-dag.puml) · [02-compute-and-quantization.puml](diagrams/01-architecture/puml/02-compute-and-quantization.puml) · [03-introspection-and-control.puml](diagrams/01-architecture/puml/03-introspection-and-control.puml) · [04-dual-axis-translator.puml](diagrams/01-architecture/puml/04-dual-axis-translator.puml)

## 1. 시스템 비전 및 5대 아키텍처 기둥

1. **Pure Rust 수치 타입 & 양자화 기반 (`synop-dtype`)**: `f16`, `bf16`, `fp8 (E4M3FN / E5M2 / E4M3FNUZ)`, `fp4 (E2M1)`, 임의 비트폭 `Float<E, M>` 소프트웨어 부동소수점과 **`GGUF (Q4_0 / Q4_K / Q5_K / Q6_K / Q8_0 / IQ*)`, `MXFP8/4`, `NF4`, `AWQ`, `GPTQ`, `1.58-bit` 블록 양자화 스토리지**를 의존성 0인 최하단 기초 계층으로 확립한다.
2. **물리 프로세서 독립성 + 가상화 중간 처리 컴포넌트**: CPU(전용 격리 쓰레드 풀·코어 파티션·NUMA·BLIS 캐시 타일링·런타임 SIMD), GPU(CUDA/ROCm/Metal/Vulkan), TPU, NPU 등 모든 물리 프로세서는 상호 독립 드라이버로 존재하며, 그 위의 **`synop-compute::UnifiedProcessor`**가 MLX 스타일 지연 평가·통일/페이징 메모리·연산 융합(Fused Dequant-GEMM 포함)·분산 메쉬를 통합 처리한다.
3. **독립 행렬·선형대수 엔진 (`synop-tensor`)**: `synop-compute`가 생성한 실행 코드(`ExecutableProgram`)는 뉴럴넷 계층과 무관하게 독립적인 범용 행렬·텐서·선형대수 연산에 단독 사용된다.
4. **JIT와 범용 내부 구조·파라미터·그래디언트 분석 플랫폼의 공존 (`synop-nn` ↔ `synop-inspect`)**: 뉴럴넷 구성과 JIT 컴파일은 물론, 중간 파라미터 행렬 형상(스펙트럼/랭크/노름/분포), 그래디언트 행렬·동역학, 중간 활성화, 양자화 민감도(SQNR/Outlier), 고차 미분을 분석하는 모든 도구를 1급 플러그인으로 얹을 수 있는 Zero-Cost Probe IR을 지원한다.
5. **엄격한 상위 계층 분리 + 컴파일러 레벨 2축 번역 계층**:
   - `NeuralNet`(순수 그래프) → `Model`(다중 뉴럴넷 조직 & 런타임 상태) → `ServingEngine`(순수 추론 서빙) → **`Framework`(학습 · 강화학습 · 체크포인트 수명주기 · 롤백 · 실험/정밀 제어의 유일한 소유 계층)**로 책임을 엄격 분리한다.
   - ML 생태계(PyTorch · TensorFlow · JAX · HuggingFace · GGUF · ONNX)와 다중 호스트 언어(Python · C/C++ · Java) 상호운용은 JSON 직렬화가 아닌 **컴파일러 IR-to-IR 브리지 + 네이티브 DLL/SO/DYLIB AOT 아티팩트 + In-Memory JIT `extern "C"` 함수 포인터 + `repr(C)`/DLPack Zero-Copy ABI**로 구현한다.

---

## 2. 계층별 책임 및 금지 규칙 매트릭스

| 계층 | 크레이트 | 소유 책임 (Owns) | 금지 의존성 / 금지 책임 (Forbidden) |
| :--- | :--- | :--- | :--- |
| **Foundation** | `synop-dtype` | Pure Rust 부동소수점 엔진(`f16`, `bf16`, `fp8`, `fp4`, `Float<E, M>`), `StorageFormat`(`Dense` vs `BlockQuantized`: `GGUF`, `MXFP`, `NF4`, `AWQ`, `GPTQ`), 반올림/스케일링 규약 (`no_std`, 의존성 0) | 하드웨어 드라이버, Tensor, Graph, NN, Model, 파일 I/O |
| **L0** | `synop-hal` | 독립 물리 프로세서 드라이버(Parallel-CPU, CUDA, ROCm, Metal, Vulkan, TPU-PJRT, NPU), `CollectiveDriver`, 비동기 Stream/Event, 64B 정렬 메모리, CPU 격리 쓰레드 풀·코어 파티션·NUMA·SIMD | Lazy Graph, Tensor/Shape, Autograd, NN, Model, 학습/체크포인트, 외부 ABI |
| **L1** | `synop-compute` | 모든 프로세서 가상화 중간 컴포넌트(`UnifiedProcessor`), MLX식 Lazy Graph, Unified/Paged 메모리 풀 & Eviction, Fusion(Fused Dequant-GEMM 포함), `DeviceMesh`/`ShardingSpec`, `ExecutableProgram` | NN 레이어, Loss/Optimizer, Model, Serving, 체크포인트 관리, 외부 프레임워크 |
| **L2** | `synop-tensor` | `Tensor`, `Shape`/`Strides`/`StorageFormat`, 브로드캐스트, GEMM/Scaled-MatMul/Einsum, 독립 `linalg`(Exact/Randomized SVD, QR, Eigh, Cholesky, Norm) | Autograd Tape, `Module`, Loss, Model, Serving, Translator |
| **L3a** | `synop-nn` | Dual-Mode Autograd(VJP+JVP), QAT(STE) & FP8 Delayed Scaling, Activation Checkpointing, `ParamPath` 기반 `Module`, Canonical SSA IR & `JitCompiler`(In-Memory JIT + AOT 네이티브 코드젠), Probe Extension Slot | 구체적 분석 알고리즘, 체크포인트 저장, 서빙 스케줄러, 학습/RL 워크플로, 외부 포맷 |
| **L3b** | `synop-inspect` | 파라미터 행렬 형상/스펙트럼 분석, 그래디언트 행렬·동역학 분석, 활성화·고차 미분 프로브, 양자화 민감도 포렌식, 개입(`Tap`/`Patch`/`Steer`/`GradProjectOut`), `AnalyzerPlugin` API | L0 물리 드라이버 직접 접근, 서빙 프로토콜, 학습/RL 정책, 체크포인트 관리 |
| **L4** | `synop-model` | 다중 `NeuralNet` 조직(`NetRegistry`), 런타임 실행 상태(`StateBank`: KV/Recurrent/Amax), `AdapterBank`, `PrecisionMap`/`QuantPlan`, `ModalityContract`, 순수 가중치 텐서 바이트 뷰 바인딩 | **학습 루프, 강화학습(RL) 정책, 체크포인트 버저닝·저장소·롤백 관리**, HTTP/Batching |
| **L5** | `synop-serve` | 순수 추론 서빙 엔진: Continuous Batching, Chunked Prefill, Paged KV/Prefix Cache, Speculative/Multi-LoRA 실행, Live Introspection Telemetry Sidecar | **학습/RL 루프, 체크포인트 관리**, 외부 프레임워크 IR 파싱 |
| **L6** | `synop-framework` | **모든 상위 워크플로와 수명주기의 유일한 소유 계층**: 학습(Supervised/SSL/Distillation), 강화학습(RL 플러그인), **체크포인트 저장·버저닝·스냅샷·원자적 롤백**, 분산 오케스트레이션, `Observe → Analyze → Decide → Act` 정밀 제어 평면 | 저수준 커널 구현, 물리 메모리 직접 조작, 타 언어 FFI 세부 |
| **Interop-1** | `synop-translate` | **컴파일러 IR 및 바이너리 모델 번역**: PyTorch(`FX`/`ATen`), TensorFlow(`SavedModel`/`StableHLO`), JAX(`jaxpr`/`StableHLO`), HuggingFace(`safetensors`/`config`), GGUF v3 Zero-Copy mmap, ONNX ↔ SynOP Canonical IR / ParamStore + DLPack | 코어(L0~L4)의 `synop-translate` 역참조 |
| **Interop-2** | `synop-ffi` | **컴파일러·바이너리 레벨 다중 언어 ABI**: `libsynop.dll/.so/.dylib`, AOT 컴파일 모델 공유 라이브러리, In-Memory JIT `extern "C"` 함수 포인터, C-ABI SSA IR Builder, `repr(C)` TensorDescriptor / DLPack / Panama `MemorySegment` (Python PyO3 · C/C++ · Java Panama FFM/JNI) | **JSON/문자열 기반 런타임 RPC 통신**, 코어 불변식 우회, 패닉 경계 누출 |

---

## 3. 8대 시스템 불변식 (Core Invariants)

- **INV-1 (물리 프로세서 독립성 & CPU 1급 병렬성)**: 각 물리 프로세서 드라이버는 상호 의존성 0이며, CPU는 전용 격리 Work-Stealing 풀·`CorePartition`·NUMA·BLIS 캐시 타일링·런타임 SIMD를 갖춘 1급 병렬처리장치다.
- **INV-2 (범용 프로세서 가상화 중간 컴포넌트)**: 상위 계층은 오직 L1 `UnifiedProcessor`만 호출하며, MLX 스타일 Lazy Graph → Fusion → `eval()` 경계로 실행된다.
- **INV-3 (실행 코드의 독립 행렬 연산 재사용성)**: L1 `ExecutableProgram`은 뉴럴넷 없이 L2 `synop-tensor`의 독립 행렬·선형대수 연산에 그대로 사용된다.
- **INV-4 (Zero-Cost 범용 내부 분석 계층)**: 파라미터 행렬 형상/스펙트럼, 그래디언트 동역학, 활성화, 양자화 민감도 분석은 모두 L3b 플러그인 계약으로 얹히며 비활성 시 오버헤드 0, 활성 시 JIT IR 내부에서 동작한다.
- **INV-5 (엄격한 상위 계층 분리)**: `NeuralNet`(연산) · `Model`(다중 넷 조직 & 런타임 상태) · `Serve`(추론 서빙)에는 학습·RL·체크포인트 저장/롤백 개념을 두지 않는다. **학습·강화학습·체크포인트 수명주기·롤백·정밀 제어는 오직 L6 `synop-framework`에 귀속된다.**
- **INV-6 (코어 무오염 컴파일러 레벨 2축 번역)**:
  1. ML 생태계 번역(`synop-translate`)은 SynOP Canonical Compiler IR 중심 Hub-and-Spoke로 동작한다.
  2. 다중 언어 상호운용(`synop-ffi`)은 JSON 직렬화가 아닌 **DLL/SO/DYLIB 네이티브 바이너리 · In-Memory JIT `extern "C"` 함수 포인터 · C-ABI IR Builder · Zero-Copy 메모리 디스크립터**로 Python · C/C++ · Java와 컴파일러/ABI 레벨에서 직접 소통한다.
- **INV-7 (기능적 코어 + 명시적 상태 슬롯 + 재현성)**: 연산 그래프는 순수 함수형(Immutable View)이며, 런타임 가변 상태는 `StateSlot`으로 분리하고 난수는 Stateless Counter-Based PRNG를 사용한다.
- **INV-8 (수치·블록 양자화의 1급 스토리지 불변식)**: `StorageFormat`은 `Dense(ScalarDType)`와 `BlockQuantized(QuantBlockSpec)`를 명시 구분하며, `synop-dtype`가 소프트웨어 비트-정확 에뮬레이션과 하드웨어 네이티브 가속의 단일 진실 원천(SSOT)이다.
- **INV-9 (크로스-플랫폼 OS 격리 불변식 — Windows · Linux · macOS)**: OS 커널 시스템 콜(`futex`/`WaitOnAddress`, NUMA/Affinity/QoS, `mmap`/`MapViewOfFile`, `MAP_JIT` W^X, `dlopen`/`LoadLibraryExW`)은 오직 `synop-hal::pal` 내부에만 존재한다. PAL 외부의 모든 상위 계층은 `#[cfg(target_os)]` 분기 0줄을 유지하며, 가속기 드라이버는 실행 시 동적 로딩하고, FFI ABI는 고정폭 정수(`stdint.h`)만 사용해 LP64/LLP64 불일치를 원천 차단한다.

---

## 4. 확정 아키텍처 결정 기록 (Frozen ADRs)

- **ADR-001 (분산 범위)**: L1 `UnifiedProcessor`는 처음부터 `DeviceMesh` + `ShardingSpec` + `CollectiveOp`을 1급 모델로 포함한다.
- **ADR-002 (난수 모델)**: 코어 기본 난수로 JAX/TF 호환 Stateless Counter-Based PRNG(Philox/Threefry)를 채택한다.
- **ADR-003 (변이 시맨틱)**: 연산 그래프는 순수 함수형(Immutable View) + 버퍼 플래너 자동 In-place 증명 방식을 취하고, 런타임 가변 상태만 명시적 `StateSlot`으로 분리한다.
- **ADR-004 (컴파일러·바이너리 레벨 다중 언어 ABI)**: JSON/문자열 기반 런타임 번역 계층을 배제하고, **AOT 네이티브 공유 라이브러리(`.dll`/`.so`/`.dylib`) + In-Memory JIT `extern "C"` 호출 심볼 + C-ABI SSA IR Builder + `repr(C)` TensorDescriptor / DLPack / Panama `MemorySegment` Zero-Copy**를 공식 다중 언어 계약으로 채택한다.
- **ADR-005 (수치·양자화 Foundation)**: 의존성 0인 `synop-dtype`에 `f16`/`bf16`/`fp8`/`fp4`/일반화 `Float<E, M>` 및 블록 양자화(`GGUF`/`MXFP`/`NF4`/`AWQ`/`GPTQ`) 스펙을 단일 진실 원천으로 통합한다.
- **ADR-006 (학습·RL·체크포인트의 L6 전속화)**: 학습 루프, 강화학습(RL), 체크포인트 저장·버저닝·스냅샷·롤백은 L0~L5 어디에도 배치하지 않고 오직 L6 `synop-framework` 계층에서만 추상화·실행한다.
- **ADR-007 (3대 OS 이식성 PAL & 동적 드라이버 로딩)**: Windows · Linux · macOS 커널 차이는 `synop-hal::pal` 단일 모듈에 격리한다(`FutexWord`, `PinPolicy`, `MappedFile`, `JitCodeBuffer(W^X/MAP_JIT)`, `DynamicLib`, `SharedMemIpc`). 상세 명세는 [07-cross-platform-pal.md](07-cross-platform-pal.md)를 따른다.
