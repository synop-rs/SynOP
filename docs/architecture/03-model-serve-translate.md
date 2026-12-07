# 03. Model Organization, Serving Engine & Compiler-Level Dual-Axis Interop (`synop-model` · `synop-serve` · `synop-translate` · `synop-ffi`)

> **Status**: Design Frozen (Baseline v1.3 — Strict Layer Purity, DLPack v1.3 & Pure C99 Compiler-Level ABI)
> **Diagrams**: [10-class-architecture.md](10-class-architecture.md) (Part 9 `155`–`169` & Part 10 `187`–`206` **100% Complete**: Full L4 `synop-model` 6장·53타입 · Full L5 `synop-serve` 9장·75타입 · Full Interop-1 `synop-translate` 6장·54타입 · Full Interop-2 `synop-ffi` Core 5장·46타입 · 4-Language & WASM32/WebGPU Bindings 9장·70타입 완결) · [13-model-composition-and-state.puml](diagrams/03-component/puml/13-model-composition-and-state.puml) · [14-serve-scheduler-and-paged-kv.puml](diagrams/03-component/puml/14-serve-scheduler-and-paged-kv.puml) · [15-serve-speculative-lora-telemetry.puml](diagrams/03-component/puml/15-serve-speculative-lora-telemetry.puml) · [16-translate-ml-ir-and-weights.puml](diagrams/03-component/puml/16-translate-ml-ir-and-weights.puml) · [17-ffi-compiler-abi-and-jit-dll.puml](diagrams/03-component/puml/17-ffi-compiler-abi-and-jit-dll.puml) · [18-ffi-host-language-frontends.puml](diagrams/03-component/puml/18-ffi-host-language-frontends.puml) · [04-dual-axis-translator.puml](diagrams/01-architecture/puml/04-dual-axis-translator.puml) · [09-sequence-architecture.md](09-sequence-architecture.md) (Part C `32`–`45`)

## 1. Layer 4: `synop-model` (다중 뉴럴넷 조직 & 런타임 모델 단위 — Component `13`)

`NeuralNet`(순수 연산 그래프)을 조직해 **운영·추론 가능한 `Model` 단위**로 캡슐화하며, 토폴로지(`NetRegistry`) ↔ 외부 가중치 버퍼(`WeightBufferBinder`) ↔ 런타임 상태(`StateBank`)를 엄격히 3분리한다. **학습 루프, 옵티마이저, `DynamicLossScaler`, 강화학습(RL) 정책, 체크포인트 저장·버저닝·롤백(`CheckpointLifecycleManager`), QAT/Pruning 스케줄은 L4의 책임이 아니며 오직 L6 `synop-framework`(`19`·`20`)에 전속 귀속된다(`INV-5` · `ADR-006`).**

- **`NetRegistry`**: 하나 이상의 `NeuralNet`을 역할 키(`NetRole`: `embed` + `backbone` + `head`, `encoder` + `decoder`, `vision_enc` + `projector` + `lm`, `draft` + `target`)로 조직하며, 모든 파라미터를 `"{net_role}::{param_path}"`로 통합 주소화한다.
- **`WeightBufferBinder` (`IWeightBufferView`)**: 외부/상위 계층이 공급하는 가중치 버퍼를 `07::ParamDescriptorTable`의 **`AliasGroupId`**로 $O(1)$ 타이잉 정합 검증(불일치 시 즉시 에러)하고 해시/트라이 기반 **$O(K)$ 일괄 Zero-Copy 바인딩**한다. L6 `19::CheckpointLifecycleManager` 및 `16::synop-translate`용 불변 읽기 전용 `ParamPath` 순회 뷰만 노출하며, 인플레이스 `_parameters` 스왑·`state_dict`/`get_extra_state` 직렬화 훅·포인터 `id()` 키 계약을 금지한다.
- **`StateBank`**: KV-Cache 참조(`14::PagedBlockMaskView` 직결), SSM 순환 상태, **`StateBank::SpikingStateSlot`**(SNN 막전위 $V_t$ · 시냅스 전류 $I_t$ 스트리밍 상태, `ADR-018`), FP8 `AmaxHistory`, 온라인 블록 스케일, `RunningStats` 등 비학습 런타임 실행 상태만 명시적 `StateSlot`(ADR-003)으로 격리 관리한다.
- **`PrecisionMapManager` (4대 도메인 `PathPrecisionEntry` SSOT)**: `{net_role}::{param_path}` Glob/Range 규칙으로 **가중치(`StorageFormat`) · 활성화(`PrecisionScope`) · KV-Cache/Quantized SDPA(`KvCachePrecisionSpec`) · 어댑터(`adapter_dtype`)** 4대 도메인을 단일 `PathPrecisionEntry` SSOT로 통합 관리한다. `NetRole`별 스코프를 완전 격리하고(`draft`+`target`·멀티모달 서브넷 간 간섭 0), `07::PathRegistry`가 분리한 Deformable **`offset_proj` 경로에 FP32/BF16 정밀도 핀닝**(`01b` `FP32_COORD_REQUIRED` 정합)을 적용하며, `qat_ste == None` 추론 전용 포맷의 `requires_grad` 진입 시 **컴파일 타임 하드 에러**를 발생시키고, `12::IQuantFeedback` 원자 갱신 시 `09::INeuralJit` `GuardKey` 재컴파일을 트리거한다.
- **`AdapterBank` & 선언적 `ParamTransform` · `ModalityContract`**: 동결 베이스 `StorageFormat`과 직교하는 불변 `(base_view, transforms: SmallVec<[ParamTransform; 2]>, adapter_slot)` 바인딩으로 선언적 `ParamTransform`(`WeightNorm`/`SpectralNorm`) 및 LoRA/DoRA/Steering 슬롯을 INT4/MXFP4/GGUF 위에서 무손실·무잠금 핫스왑한다(동적 `__class__` 변이·코어 Pruning 금지). `ModalityContract`는 토크나이저/비전/오디오 전·후처리 플러그인 경계만 제공한다.

---

## 2. Layer 5: `synop-serve` (순수 추론 서빙 엔진 — Components `14` · `15`)

`ServeModel`(`GenerativeModel`, `EmbeddingModel`, `MultimodalModel`, `ScoringModel`)을 구현한 모든 `Model`을 고성능 추론 서빙 엔진으로 승격시킨다. L5는 순수 추론 계층이며 학습·체크포인트·가중치 동기화 로직을 포함하지 않는다(`INV-5`).

- **`EngineCoreQueue` & Transport 분리 (`14` · `15`)**: 코어 비동기 추론 큐(`EngineCoreQueue`, `IServingCore`)와 프로토콜 어댑터(`HttpSseTransportAdapter`, `GrpcStreamingAdapter`, `InProcessNativeServePort`)를 완전 분리하며, `14`→`15` 제공 포트는 정준 **`I_SC_KVC`**(`IServingCore & IKvCacheControl`)로 단일화한다.
- **`ContinuousBatchScheduler` & CQ/`eventfd` 즉시 입장 (`14`)**: Chunked Prefill + Decode 인터리빙, 우선순위 큐, `PreemptionCoordinator` Evict/Swap 정책을 수행하며, 원격 KV 도착 시 **CQ/`eventfd`/`io_uring` 기반 `SeqLayerReady(req_id, layer_idx, dma_fence: HalEventToken)`** 비동기 완료 알림으로 0 ms 폴링 지연 디코드 입장을 집행한다(1 ms 슬립 폴링·이벤트 루프 `synchronize()` 금지).
- **`PagedKvBlockTable` · `PrefixRadixCache` · `PagedStatePool` / `HybridSsmStatePool` (`14`)**:
  - L1 `05::PagedBlockPool` 위에서 Paged KV-Cache, Prefix Radix 공유 캐시, 및 Hybrid SSM 순환 슬롯과 통합된 **`PagedStatePool` 스트리밍 SNN 슬롯**(`13::StateBank::SpikingStateSlot` 직결, `ADR-018`)을 단일 페이징 풀로 관리한다.
  - **온라인 GNN 서브그래프 & 계층형 DLRM 임베딩 서빙 (`ADR-018` · `ADR-019`)**: `05` UVA/Pinned/RDMA Graph Feature Store 및 HBM↔Host↔NVMe 3계층 Ragged 임베딩 캐시(`07::FusedRaggedEmbedding`)와 직결해 저지연 온라인 GNN 서브그래프 서빙 및 대용량 RecSys/DLRM 추론을 실행한다.
  - **부팅 1회 `PagedBlockPool` KV 슬랩 RDMA MR 사전 등록**(`pre_register_kv_slab_mr`, 요청당 MR 등록 0건)과 디바이스 상주 **`PagedBlockMaskView`**(`page_table_dev_ptr`, `kv_lens_dev_ptr`, `page_size`, `max_logical_pages`)를 산출해 `07::AttentionAndSdpaBlock` FlexAttention에 직결한다(호스트 `.item()` 동기화·밀집 마스크 폭발 0).
  - 통합 참조-카운트 **`PageLeaseGuard(DmaRead | DmaWrite)`**로 RDMA 전송 진행 중 페이지의 조기 축출(`PreemptionCoordinator`)·회수(`PrefixRadixCache`)·리와인드(`SpeculativeDecodeCoordinator`)를 정적 차단한다.
- **`DisaggregatedKvTransferPort` (`15`, `03::IRdmaTransportBackend`)**:
  - L0 선택적 역량 서브트레잇 **`03::IRdmaTransportBackend`**(`I_RDMA`)에 직결한다.
  - ① 피어 연결 1회 **`cache_peer_endpoint(&VerifiedRemoteSlabGrant)`**(mTLS + HMAC 서명 검증으로 피어 신원·허용 슬랩 오프셋 강제), ② `(src_pages, dst_pages, layer_range)` **인접 물리 페이지 ID 병합 → 단일 `submit_batch` 스캐터-개더 WR**, ③ 양측 `PageLeaseGuard` 봉인 + `SeqLayerReady` 통지, ④ L0 QP ERR 리셋·WQE 플러시 후 **`HalError::TransportAborted(PeerHandle)` 피어-격리 복구**(영향 요청 집합만 `EngineCoreQueue`에서 원자 취소/재스케줄링 + 리스 즉시 해방, 생존 테넌트 무중단, 프로세스 강제 종료 금지)를 강제한다.
- **`SpeculativeDecodeCoordinator` · `MultiLoraBatchDispatcher` · `LiveTelemetrySidecar` (`15`)**:
  - `SpeculativeDecodeCoordinator`는 `PageLeaseGuard` 인식 원자 리와인드를 강제하고, `MultiLoraBatchDispatcher`는 SGMV 기반 다중 LoRA 배치를 실행한다.
  - `LiveTelemetrySidecar`는 `CapturePolicy::AsyncOffload(CorePartition::Inspect)`로 메인 디코드 TTFT/TPOT 스톨 없이 활성화 드리프트·Outlier 및 **`DisaggregatedKvTransferPort`의 레이어별 KV 대역폭(GB/s)·페이지 병합률·CQ 도착 지연(µs)**을 샘플링한다.

---

## 3. Interop Axis 1: `synop-translate` (컴파일러 IR · Zero-Pickle 가중치 · DLPack v1.3 — Component `16`)

외부 ML 프레임워크와 **SynOP Canonical SSA IR (`09::IrModule`) · `13::IWeightBufferView` · `DLPack v1.3`**을 허브로 양방향 번역하며, 코어 크레이트(L0–L4)는 `synop-translate`를 역참조하지 않는다(`INV-6`). Foundation `synop-opschema`(`IOpSchemaSpec`)를 소비하며 전 경로에 아래 공통 검증·업그레이드 관문을 강제한다.

- **`IrVersionUpgrader`**: 순수 Rust 단조 구간 `[min_ver, max_ver]` $v \to v+1$ 인플레이스 IR 업그레이드 체인(`const IR_UPGRADE_CHAIN` 컴파일 타임 오름차순/연속성 단언, 추론 런타임 바이트코드 VM·DOM 전체 복사 0건).
- **`DialectVerifier`**: 외부 IR 번역 직후 함수형 순수성, `StorageFormat`, 상태/상수 리프팅, Stateless PRNG 키 리프팅을 Rust exhaustive `match`로 강제 검증한다.
- **`CrossFrameworkEquivalenceVerifier`**: 동적 차원 **`dim ∈ {0, 1, 2, N}` 0/1 특수화 반례 스위트**를 내장해 번역 등가성과 업그레이드 회귀를 자동 검증한다.

| 대상 생태계 | 가중치 / 바이너리 포맷 | 컴파일러 IR 경로 | 핵심 변환 및 보안 규칙 |
| :--- | :--- | :--- | :--- |
| **PyTorch** | `safetensors`, **Zero-Pickle `.pt2` 원시 바이트 `mmap` + `as_strided` 리더**(5대 Pickle 폴백 기본 거부) | `torch.export` (`ExportedProgram` / ATen `core` 193 op) ↔ `SynopIR` | **`ExportGraphSignature` 6-`InputKind` / 8-`OutputKind` 1:1 사상**, FX `higher_order.{cond,while_loop,scan}` → `09::RegionId`/`BlockArg`, `unbacked_bindings` → `09::SymEngine`, OS 무관 `/` **ZIP-Slip 방어**, `(device_id, storage_id, dtype)` 타이드 중복 제거, Stateful RNG → Stateless PRNG, `dim∈{0,1,2,N}` 검증 |
| **TensorFlow / Keras** | `SavedModel` variables, `.h5` | **`StableHLO`** / TF GraphDef ↔ `SynopIR` | `NHWC ↔ NCHW`, Dense kernel 전치, `SAME` 패딩 전개, `DialectVerifier` 검증 |
| **JAX / Flax / Orbax** | Orbax / PyTree 평탄화 ↔ `ParamPath` | **`StableHLO` ↔ `SynopIR`** (TPU PJRT 직결) | `cond`/`scan` → `RegionId` 1:1 매핑, `NamedSharding` ↔ `DeviceMesh`/`ShardingSpec` |
| **HuggingFace** | 샤딩 `safetensors` 64-bit `pal::MappedFile` mmap, `config.json`, `tokenizer.json` | `ArchTranslator` 그래프 조립 | **`checked_add`/`checked_sub`** 바이트 범위 방어, `is_param`/`is_buffer`/`tied_alias` 역할 검증, Fused QKV 분리/병합, RoPE 변환, **Zero-JIT · Zero-Pickle C/C++ 순수 바이너리 가중치 I/O** |
| **GGUF (llama.cpp)** | **`GGUF v3` Zero-Copy 64-bit mmap 파서/라이터** (`checked_add`/`checked_sub` 방어) | GGUF 메타데이터 → `ModelSpec` + 내장 토크나이저 | **사전 역양자화 없이 `BlockQuantized`로 직접 매핑** |
| **ONNX** | External data / initializer | `ONNX IR` ↔ `SynopIR` | QDQ 패턴 → SynOP Quantized Op 매칭 + `DialectVerifier` 검증 |
| **도메인 프레임워크 (PyG · DGL · SpikingJelly · DCNv4 · FNO)** | `safetensors` / `.pt2` 원시 바이트 | FX/도메인 OP 패턴 → SynOP 네이티브 프리미티브 하강 | PyG/DGL 메시지 패싱 → `SparseGraphOps`(`gSDDMM`+`gSpMM` 퓨전), SpikingJelly `self.v`/스파이크 → `EventDrivenOps` + 순수 함수형 `StateSlot` 리프팅, `DCNv4`/`MSDeformAttn` → `DeformableOps`(`FP32_COORD_REQUIRED`), FNO/SFNO → `SpectralOps` + `DialectVerifier` 검증 (`ADR-018` · `ADR-019`) |
| **Runtime Tensor (`DlPackV13TensorBridge`)** | **DLPack v1.3 (`MAJOR=1, MINOR=3`, `DLManagedTensorVersioned`) + 5-슬롯 `DLPackExchangeAPI`** (`Const` `&[u8]` CoW 보존) + 0-힙 `to_dlpack_non_owning` | 프로세스 내 Zero-Copy 텐서 교환 | 전 백엔드 통일 `(base_data_ptr, byte_offset)`, exhaustive `SynopDeviceKind ↔ DLDeviceType`, 다중 가속기 `current_work_stream`, 엄격 `version.major == 1`(불일치 시 `src->deleter(src)` 호출) & 양방향 `flags`(`READ_ONLY`/`IS_SUBBYTE_TYPE_PADDED`/`IS_COPIED`), 표준 FP8(8종)/FP6(2종)/FP4(`code=17, bits=4, lanes=1`) vs 명시적 **`DlPackQuantPair`** 분리 |

---

## 4. Interop Axis 2: `synop-ffi` (순수 C99 안정 ABI · 양방향 Async 수명 관리 · 4-언어 프런트엔드 — Components `17` · `18`)

JSON/문자열 RPC를 전면 배제하고, 내부 12개 워크스페이스 크레이트는 정적 `rlib` 모놀리스로 링크해 내부 DLL 경계를 0개로 유지하며 외부 바이너리 경계를 단일 `cdylib`(`libsynop.{dll,so,dylib}`)로 집중한다. 기본 코어 `libsynop` DSO는 **`Python.h` · V8 C++ 헤더 0줄**, **무-`msvcp140.dll` (`ucrt` + Win32 SRWLOCK)**, **L6 심볼 0건**을 CI 강제하며, L6 연결(`C_FFI ..> I_FW`)은 **`<<optional feature: framework>> (0 L6 symbols in core libsynop)`**로 엄격 격리한다(`CA-09`).

1. **AOT 네이티브 공유 라이브러리 · Standalone `SynopModelContainer` · 무-`.init_array` 정적 레지스트리 (`17`)**:
   - **Standalone AOT 컨테이너 C-ABI**: `synop_model_create_with_external_weights`(평탄 `SynopWeightBinding[]`, `validate_full_update=true`, `run`/`set_stream_affinity`/`swap_weights`, Borrow 규약) + 정적 **`SynopExtOpTable`** + 64-bit `pal::MappedFile`(무-`libtorch` · 무-`OSSProxyExecutor` · 무-`system()`).
   - **In-Memory JIT Native Entrypoint**: 런타임 JIT `ExecutableProgram`이 `extern "C" fn(*const SynopTensorDesc, usize, *mut SynopTensorDesc, usize) -> SynopStatus` 네이티브 함수 포인터를 직접 노출한다.
   - **결정론적 초기화 & 플러그인**: `const CORE_OP_TABLE`을 `synop_runtime_init()`(`OnceLock`)이 명시 참조(whole-archive·`.init_array` 0건)하고, 외부 확장은 `synop_plugin_init(const SynopHostApiVTable*)` → Lock-Free `ArcSwap<ExtOpRegistry>`로 RAII 등록한다.
2. **O(1) C-ABI SSA IR Builder & 단일 AST 4-언어 무드리프트 코드젠 (`17` · `18`)**:
   - 연산자 수 증가와 무관하게 ABI 심볼 표면을 $O(1)$ 동결하는 단일 엔트리포인트 **`synop_ir_emit_op(module, SynopOpCode, inputs, attrs, out_vals)`**(`17::ICAbiIrBuilder`)와 `synop_ir_module_new` · `synop_ir_attach_probe` · `synop_ir_compile_jit` · `synop_ir_emit_shared_lib`을 제공한다.
   - Foundation `IOpSchemaSpec` 단일 Rust proc-macro AST에서 **`cargo xtask codegen --check`** 1-pass로 **4-언어 바인딩** — Python(`.pyi`/PyO3/`NamedTuple`), Java(Panama `FunctionDescriptor`/`record`), C/C++20(`synop.h`/`synop.hpp`/`enum class`), **TypeScript(`.d.ts`/`napi-rs` 바인딩/discriminated unions, `tsc --noEmit --strict` 검증)** — 을 원자적 동시 생성한다.
   - Python(`@synop.jit` **`PythonAstControlFlowRewriter`** — 표준 `inspect`/`ast` 제어흐름 리라이팅 + `TracerTensor` Fail-Fast, CPython PEP 523 바이트코드 훅·648종 그래프 브레이크·TorchScript 방언 전면 배제), Java(JDK Babylon `@Reflect`/Fluent Builder), C++20(Zero-Alloc Expression Templates), **TypeScript(`TsTypedIrBuilder` 컴파일 타임 정적 타입 `Tensor<DType, Shape>` + 선택적 빌드타임 TS AST/SWC 트랜스포머)**가 동일 `17::ICAbiIrBuilder` 파이프라인으로 수렴한다.
3. **순수 C99 골든 `synop.h` · 고정폭 바이너리 계약 · 양방향 `ExternalDeleterLifecycleGuard` (Host/JVM/JS/C — `17`)**:
   - **골든 헤더 & Export 게이트**: Git 체크인 `include/synop.h`에 **`clang -std=c99 -Wall -Werror -pedantic -fsyntax-only`** & `clang++ -std=c++20` 비링크 CI 게이트, AST `#[synop_abi(since = "X.Y.Z")]` 3규칙 린터, **≤ 512 PE 오디널 상한** + 3-OS 화이트리스트 Export Map(`--version-script`/`-exported_symbols_list`/`/DEF:`), 64-bit **`synop_abi_version()`** / **`synop_abi_handshake()`**(`[MAJ:8][MIN:8][PATCH:8][FEATURE_BITS:40]`), 컴파일 타임 `#[repr(u32)]` 안정 태그를 강제한다.
   - **양방향 `PanicFirewall` & 단일 `Arc<T>` 핸들**: 호스트→SynOP 역콜백 포함 100% 양방향 `catch_unwind`, 전 `*mut` 출력 포인터 무조건 NULL 방어(`SYNOP_ERR_NULL_PTR`), `dlclose()`/`FreeLibrary()` 안전 자명 소멸 `Copy` **`[u8; 1024]` `#[thread_local]` 에러 슬롯**(`synop_last_error_utf8()`), 단일 `Arc<T>` null-safe 비투척 `retain`/`release`를 강제한다.
   - **고정폭 바이너리 메모리 계약**: **256B(4×64B) `#[repr(C)] SynopTensorDesc`**(`struct_size=256`, 전 `StorageFormat` 공통 바이트 `storage_offset`, `storage_format_tag`, `stream_handle`, `quant_meta_ptr`, `reserved: [u64; 7]`, `const_assert!`) + **24B 무손실 `#[repr(C)] SynopScalar`**(`Bool`..`C128`) + **DLPack v1.3 (`DLPackExchangeAPI`)** + `Arrow C Data Interface`.
   - **양방향 Async GPU Deleter 봉쇄 (`17::ExternalDeleterLifecycleGuard`, Host/JVM/JS/C)**: 고정 `#[repr(C)] SynopExternalDeleter`로 Python(`PyBuffer`) · JVM(`JVM_ARENA_PINNED`) · JS(`JS_BUFFER_PINNED` `napi_ref`) · C/C++20 전 경로에 대해 L1 `05::ExternalBufferRegistry` 내부 풀 동등 `record_stream` + Export 원자적 `sync_event + record_stream` + `Arc` count==0 시 `used_streams` 전체 **`HalEventToken`** 기록 후 L0 `DeferredFreeQueue` 완료 시점에만 `free_fn(ctx)` 실행 + 임포트 실패 시 `src->deleter(src)` RAII 자동 회수 + `NEEDS_HOST_RUNTIME_ALIVE` (`Py_IsInitialized()` / JS `env_alive` 종료 가드) + Export 시 `PINNED_IMMUTABLE` 래치를 강제한다.
4. **4대 호스트 언어 프런트엔드 규약 (`18`)**:
   - **Python (`CPython 3.11–3.14t`)**: PyO3 + `maturin` **PEP 703 `#[pymodule(gil_used = false)]`** · 유한 싱글톤 불멸화 · `py.allow_threads()` 가드/실행/해제 대칭 보호 · 명시적 `__enter__`/`__exit__` 전용 **`ThreadId` 검증 RAII** · Fail-Fast **`PythonAstControlFlowRewriter`** · `DLPackExchangeAPI` 최우선 + PEP 3118 `PyBuffer` `17::ExternalDeleterLifecycleGuard` 소유 잠금 + `PINNED_IMMUTABLE` 래치 + `@synop.jit` 호환 `ReadOnlyTensorView`(PEP 523/`__cuda_array_interface__`/강제 `import numpy` 금지).
   - **Java / Kotlin (JVM)**: **JDK 22+ Project Panama FFM**(`SymbolLookup` + `Linker.downcallHandle`, `synop-java.jar`)으로 순수 C99 `synop.h` 및 AOT/JIT 함수 포인터를 직접 바인딩하고, **`Arena.close()` ↔ `17::ExternalDeleterLifecycleGuard`(`JVM_ARENA_PINNED` `HalEventToken` 핀닝)** 직결로 GPU 커널 진행 중 조기 `Arena.close()` UAF를 원천 차단한다(구버전 JVM은 선택 JNI 래퍼).
   - **C / C++20**: 순수 C99 `synop.h` + 크로스-컴파일러 `_MSVC_LANG`/`__cplusplus` 가드 + **8B 이동 전용 `-fno-rtti -fno-exceptions` `synop.hpp`**(로컬 `defined()`, `noexcept` 소멸자, Designated Initializers, `#[repr(u32)]` `enum class`, Zero-Alloc Expression Templates, `SynopModelContainer` 직호출). **LibTorch식 C++ `nn::Module`/`optim`/`DataLoader` 이중 미러 및 `torch/python.h` 이중 래핑은 영구 금지**한다(데이터 파이프라인 `OrderedSequencer`는 L6 `20`으로 전속 귀속).
   - **TypeScript / JS (1급 네이티브 런타임 `@synop-rs/synop` + 선택 브라우저/엣지 추론 타깃 `@synop-rs/synop-web`)**:
     - **주 네이티브 런타임 (`@synop-rs/synop` — Node.js 20+ / Bun / Deno / Electron)**:
       - **`NapiNativeAddonBridge`**: 순수 C Node-API v9 (`napi-rs`) `.node` 애드온으로 V8 C++ 헤더 · `node-gyp` · `msvcp140.dll` · 코어 DSO 내 L6 심볼을 **0건**으로 유지한다. 연산 실행·컴파일·해제는 `02::IsolatedWorkStealingPool` + `ThreadsafeFunction` `Promise`로 오프로드해 JS 이벤트 루프 블로킹을 0으로 보장한다.
       - **`ArrayBufferZeroCopyBridge`**: `Float32Array` · `Float16Array` · `BigInt64Array` · `Uint8Array` · `ArrayBuffer` · `SharedArrayBuffer` ↔ `17::SynopTensorDesc`(256B `#[repr(C)]`) + `napi_create_external_arraybuffer` + Apache Arrow JS 간 Zero-Copy 상호운용을 제공한다. JS 버퍼 임포트 시 `17::ExternalDeleterLifecycleGuard` 내부에서 `napi_ref`로 핀닝(**`JS_BUFFER_PINNED`**)하여 `HalEventToken` 완료 전 `ArrayBuffer.transfer()`/GC 비동기 GPU UAF를 원천 차단하고 `env_alive` 종료 가드를 적용하며, SynOP→JS 익스포트 시 **`PINNED_IMMUTABLE`**을 래치한다.
       - **`TsTypedIrBuilder`**: 컴파일 타임 정적 타입 `Tensor<DType, Shape>` SSA IR 빌더로 `17::ICAbiIrBuilder`(`O(1) synop_ir_emit_op`) + Standalone AOT `SynopModelContainer` / In-Memory JIT `extern "C"` FnPtr에 직결한다. 수명 해제는 TC39 명시적 **`[Symbol.dispose]()` / `[Symbol.asyncDispose]()` (`using` 키워드, TypeScript 5.2+)** 결정론적 RAII를 강제하며, 선택적 빌드타임 TS AST/SWC 트랜스포머를 지원한다.
     - **선택 브라우저 / 엣지 경량 추론 타깃 (`@synop-rs/synop-web`)**:
       - **`WasmWebGpuEdgeAdapter`**(`wasm32-unknown-unknown` + WebGPU/WGSL + WASM SIMD128 / 선택 COOP·COEP `SharedArrayBuffer`): `no_std` Foundation `synop-dtype` + 모노이드 피처 프루닝 `synop-opschema` (`ops-core`) + WebGPU 백엔드만으로 빌드되는 **순수 추론 전용 경량 프로파일**이다. L6 학습/체크포인팅 **0건**, 네이티브 OS PAL 시스템 콜 **0건**(`INV-9` 3-OS PAL 순수성 보존), 브라우저 샌드박스 내 `.dll`/`.so` 로딩 **0건**을 강제한다.
     - **TypeScript 영구 금지 규약**: V8 C++ ABI 헤더 직접 링크, `node-gyp` 빌드 의존, V8 `FinalizationRegistry` GC 타이밍에 의존한 디바이스/텐서 해제, 런타임 `eval()` · `Proxy` 몽키패칭 · JSON RPC, 및 `@synop-rs/synop-web` 내 L6 학습·네이티브 OS PAL 시스콜·`.dll`/`.so` 로딩을 영구 금지한다.
