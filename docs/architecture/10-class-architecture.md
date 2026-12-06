# 10. Class Architecture Specification (10-Part · 206-View Implementation-Ready Rust/C99/4-Language Type Blueprint)

> **Status**: **141 / 206 Complete (Parts 1–7 `001`–`141` 100% Complete & Visually Verified · Full Compute Core + Full L3a `synop-nn` 100% Complete · Next: Part 8 `142`–`154`)**
> **UML 위치**: Architecture (4) → Deployment (13) → Component (22) → Object (64, 100% Complete) → Sequence (62, 100% Complete) → **Class (206 Atomic Source-Module Views — Parts 1–7 `001`–`141` Complete)** → State/Activity (2)
> **Diagram Directory**: `diagrams/06-class/{puml,rendered}/`

---

## 1. UML 2.5 구현 수준 원자 클래스 다이어그램 설계 규율

객체 아키텍처([08-object-architecture.md](08-object-architecture.md), 64종)가 동결 시점의 인스턴스 메모리 레이아웃을, 시퀀스 아키텍처([09-sequence-architecture.md](09-sequence-architecture.md), 62종)가 시간축 상호작용 프로토콜을 확정했다면, 본 클래스 아키텍처 명세는 **실제 Rust 워크스페이스(`crates/*` 12개 + `synop-opschema-macros` + `synop` 퍼사드 + `bindings/*` 5개 + `xtask/`)로 1:1 직결되는 모든 `trait` · `struct` · `enum` · `Error` · `#[repr(C)]` C99 ABI · 4-언어 바인딩 타입**을 총 **10개 파트 · 206종 · 1,875개 구체 타입**으로 완결한다.

1. **1장 = 1개 구체 소스 모듈 (6~11개 구체 타입 엄수)**: 거대한 서브시스템(예: 7개 독립 하드웨어 드라이버, 14개 연산 도메인, 전 NN 레이어군, 7개 타깃 백엔드 코드젠 이미터, 4개 호스트 언어 바인딩)을 한 장에 압축하지 않고, 모든 `crates/*/src/*.rs` · `bindings/*` · `xtask/src/*` 모듈 단위로 1:1 분해한다.
2. **초저속 클래스-바이-클래스 검토 규율**: 소규모 배치(2~3장, 약 20~30개 구체 타입)마다 다이어그램 작성에 앞서 모든 클래스의 **정확한 Rust/C99/호스트 언어 시그니처(필드·비트폭·`#[repr]`·제네릭·수명·트레잇 바운드·메서드·에러 변형)**를 먼저 검토·확정한 뒤 `.puml` 작성, Kroki PNG 렌더링(`< 4096px`), 직접 시각 검수를 수행한다.
3. **다국어 UML 스테레오타입 및 렌더링 규율**:
   - **Rust**: `<<rust, trait>>`, `<<rust, struct>>`, `<<rust, value, no_std>>`, `<<rust, enum>>`, `<<rust, error>>`, `<<rust, const>>`
   - **C99 Binary ABI (`synop.h`)**: `<<c99, repr(C), 256B>>`, `<<c99, repr(C), 24B>>`, `<<c99, typedef u32>>`, `<<c99, opaque handle>>`, `<<c99, vtable>>`
   - **4-언어 호스트 & WASM**: `<<python, pyclass>>`/`<<python, nogil>>`, `<<java, panama ffm>>`/`<<java, AutoCloseable>>`, `<<cpp20, move-only, 8B>>`, `<<ts, napi-rs>>`/`<<ts, Disposable>>`, `<<wasm32, no_std>>`
   - **필수 PlantUML 지시어**: `set separator none`, `skinparam shadowing false`, `skinparam roundcorner 6`, `skinparam classAttributeIconSize 0`, `skinparam defaultFontName "DejaVu Sans"`, `legend bottom`, 출력 PNG `< 4096px`.

---

## 2. Gate 0 — 전역 컴파일·ABI·DAG 동결 규칙 (구현 전 사전 봉쇄)

### 2.1 바이트 레이아웃 & `rustc` 컴파일 보장 규칙 (6건)
1. **`StorageFormat(8B)` + `InlineShapeStrides(88B)` → `TensorMeta(120B <= 128B)` (`GATE-07`, `INV-3`)**:
   - `StorageFormat`은 5-variant(`Dense(ScalarDType)` · `BlockQuantized(QuantScheme)` · `PackedSubByte(CompactFloatSpec)` · `BitPacked1` · `CustomFloat(CompactFloatSpec)`)로 4B 무손실 비트패킹(`4+6+12+4+6=32b`)하여 **`size_of::<StorageFormat>() == 8, align == 4`**을 엄수한다 (`ScalarDType`은 `U16` 포함 25종 `1B` NonZero-niche enum, `SynopDTypeTag::F8E4M3FN == 32`; `QuantBlockSpec`은 `const fn QuantScheme::block_spec()` 조회).
   - `InlineShapeStrides`는 Rust `enum` 패딩(96B)을 피하기 위해 `#[repr(C)]` `rank: u8 + _pad: [u8; 7] + ManuallyDrop union (80B)` = **정확 88B**로 고정한다.
   - `TensorMeta`는 `InlineShapeStrides(88B) + storage_offset(8B) + StorageFormat(8B) + Option<Box<QuantLayoutDescriptor>>(8B) + Option<ShardingSpecId>(4B) + LayoutFlags(1B, bit4=CONJUGATE, bit5=NEGATED) + _reserved(3B)` = **정확 120B <= 128B**. L2 `Tensor`에는 `PathId` 필드 **0B**를 강제한다.
2. **`HalEventToken` / `SynopEventToken` 정확 24B 무패딩 (`CA-01`, `CA-05`)**:
   - `StreamId(pub u32)`(4B; ABA 방어는 64b `StreamGenId(u64)` 유지) 및 필드 순서 `{ device: DeviceHandle(8B), stream_id: StreamId(4B), pool_slot: u32(4B), timeline_value: u64(8B) }` = **정확 24B (0 패딩)**. `DeviceKind(pub u32)`은 투명 newtype(`CPU..NPU`, `OOT_BASE=0x8000_0000`)으로 C99 `SynopDeviceKind`와 1:1 정합한다.
3. **순수 C99 `typedef uint32_t` 이식성 & 핵심 `#[repr(C)]` 고정 바이트**:
   - `include/synop.h`는 컴파일러 의존적 raw `enum`을 배제하고 `typedef uint32_t` + `#define` 상수만 방출한다 (`enum class : uint32_t`는 `synop.hpp` 전용).
   - `const_assert!` 고정 크기: `OpDescriptor(64B align(64))` + `OpColdMeta` + `CORE_OP_SLOT`, `ExecutionContext(32B)`, `CollectiveFlightRecord(88B, peer_rank_valid: u8)`, `SynopTensorDesc(256B align(8), ndim>8 EXT_DIMS)`, `SynopQuantBlockMeta(64B)`, `SynopScalar(24B, SynopDTypeTag(u32))`, `ErrorSlot(1032B Copy, _pad: [u8; 2])`, `SynopExternalDeleter(32B, is_alive_fn)`, `AnalyzerPluginVTable(56B, plugin_ctx + drop_plugin)`, `SynopCheckpointManifestHeader(96B)`.
4. **GGUF `packed` `E0793` 회피 & `HardwareDevice` Dyn-Compatibility (`0 E0191`)**:
   - GGUF 블록(`Q4_0`=18B 등)은 unaligned 참조를 금지하고 `from_le_bytes` / `read_unaligned` 접근자만 제공한다.
   - `HardwareDevice`는 연관 타입 대신 `Box<dyn DeviceBuffer>` · `Arc<dyn ExecutionStream>` · `Box<dyn CompiledKernel>`(`+ Any`)을 반환해 `RwLock<Vec<Arc<dyn HardwareDevice>>>`가 컴파일 오류 없이 공존한다.
5. **순수 `no_std` 경계 (`synop-dtype`, `synop-opschema`, `bindings/synop-web`)**:
   - `synop-opschema`는 `#![no_std]`(유일한 의존: `synop-dtype`)를 엄수하여 `TensorShapeSpec([SymDim; 8])` · `MetaInferenceContext` · `pin_core_op_table()`만 소유한다. 런타임 `OnceLock<RuntimeInitStamp>` · `ArcSwap<ExtOpRegistry>`는 L1 `synop-compute::op_registry`가 소유한다.
   - `@synop-rs/synop-web`(`wasm32`)은 `bindings/synop-web` 독립 패키징 크레이트로 분리해 `0/13` OS PAL 및 `0` L6 심볼을 보장한다.
6. **무-`#[cfg(target_os)]` 캐시라인 정렬**: `PalMemoryBackend::OsCacheLineAlign` 연관 타입으로 `pal/memory.rs` 내 `#[cfg(target_os)]` 0줄을 유지하며 Apple Silicon 128B / x86 64B `CacheLinePadded<T>`를 달성한다.

### 2.2 크로스-크레이트 비순환 DAG · 단방향 DIP · `02::pal` 확장 규칙 (6건)
1. **단방향 DIP 트레이트 6종 (`GATE-01` 순환 0건)**: `05::OomRecoveryHook` (L1→L3a/L5), `06::LinearOperator` (L2↔L3a/L3b 행렬 비생성 브리지), `07::ParamOverlayResolver` (L3a←L4 `AdapterBank`/`ParamTransform`), `08::RematCostProfile` (`CA-06`) + `08::TapeObserverSlot` + `09::ProbeExtensionSlot` (L3a←L3b), `19::IQuorumCoordinator` + `19::ICoPersistableState` (L6 `workflows`→`control`), `03::StreamMemOrderBackend` (L0 `coll::rdma`↔`accel::*` 격리).
2. **정준 소유권 확정**: `StreamKey`/`StreamGenId`/`PerStreamDeferredQueue<T>`는 L0 `synop-hal`; `SpikingStateSlot`/`SsmRecurrentState`/`Fp8AmaxHistory`/`PagedBlockMaskView`는 L3a `synop-nn`; `PageLeaseGuard`/`SeqLayerReady`는 L5 `synop-serve::core::kv`; `StepBoundaryMarker(StepPhaseTag)`는 L3b `synop-inspect::session`; `FieldBitmask`/`ProbePlan`은 `synop-inspect::session`; `AotModelRuntime`은 L3a `09::jit::aot_runtime`, C99 `SynopModelContainer` 파사드는 `17::synop-ffi`.
3. **L0 `02::pal` 4종 실전 OS 추상화 편입 (`GATE-02`)**: `pal::ProcessInspector` (`/proc/<pid>/stat` `rfind(')')`), `pal::PalAsyncWaitHandle` (`eventfd`/Win Event/`kqueue`), `pal::LocalSecureIpc` (`0600` UDS/Named Pipe DACL), `pal::AtomicFs` (원자 rename + `dir_fsync` / `MoveFileExW` / `F_FULLFSYNC`).
4. **핵심 동시성·하드웨어·FFI 안전 가드레일**:
   - `SyncBarrier` `wake_phase_done` 핸드셰이크(스택 팝 전 `futex_wake` 완료), `ForkGuard`의 `IsolatedWorkStealingPool` 검증 및 락프리 `pthread_atfork`, 워커별 `sigaltstack`.
   - 드라이버 `Arc<*ApiVTable>` 마지막 필드 배치(`Drop` 순서 `DynamicLib` UAF 방지), `CudaPrimaryContext`/`HipDeviceContext` 1-사이클 TLS 캐시, 67-샤드 `segment_id % 67` 버디 병합(ABBA 제거), 4-슬롯 락프리 `AutoStreamUseTracker`.
   - `SplitVjpBundle` `SymExportManifest`, 2-비트 `CrossRankGuardConsensus`, Hopper TMA 이중 엔트리(`tma_entry`/`non_tma_fallback`), `SplitVjpSlabLease`, `SubQueueThreadCache` Epoch 드레인, CUPTI `< v27` `RecycleDiscardScratch`, `PrefixRadixCache` `RadixEdgeKey(tokens, adapter, mm_hash)`, CPython `Py_IsFinalizing()` MPSC 큐, Panama `PinnedArenaHandle`, Electron V8 Memory Cage 폴백.
5. **단일 AST 무-이중파서 4-언어 코드젠**: `synop-opschema-macros`가 `#[cfg(feature = "schema-export")] SCHEMA_AST_RECORDS`를 방출하고 `xtask`가 인메모리 소비하여 C99/C++20/Python/Java/TypeScript를 동시 생성한다.
6. **`StateSlot` 명칭 분리**: L4 `ModelStateSlot`(4종 비학습) vs L6 `OptimizerStateSlot` · `AsyncEmaStateSlot`(학습·EMA 전용, `INV-5`).

---

## 3. 10-파트 206종 원자 클래스 마스터 카탈로그 (`001`–`206`)

### 파트별 진행 현황 요약

| Part | 크레이트 / 영역 | 번호 범위 | 총 장수 | 총 타입 | 상태 |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **Part 1** | Foundation (`synop-dtype` · `synop-opschema` · `macros` · `xtask`) | `001`–`036` | 36 | 305 | ✅ `36/36` 완료 (100%) |
| **Part 2** | L0 HAL Part 1 (`synop-hal::{pal, cpu}`) | `037`–`050` | 14 | 131 | ✅ `14/14` 완료 (100%) |
| **Part 3** | L0 HAL Part 2 (`synop-hal::{core, sync, registry, accel, coll}`) | `051`–`071` | 21 | 200 | ✅ `21/21` 완료 (100%) |
| **Part 4** | L1 Compute (`synop-compute::{op_registry, graph, memory, mesh}`) | `072`–`091` | 20 | 192 | ✅ `20/20` 완료 (100%) |
| **Part 5** | L2 Tensor (`synop-tensor`) | `092`–`105` | 14 | 129 | ✅ `14/14` 완료 (100%) |
| **Part 6** | L3a NN Modules & State (`synop-nn::{state, module}`) | `106`–`121` | 16 | 166 | ✅ `16/16` 완료 (100%) |
| **Part 7** | L3a Autograd & JIT/AOT (`synop-nn::{autograd, jit}`) | `122`–`141` | 20 | 188 | ✅ `20/20` 완료 (100%) |
| **Part 8** | L3b Inspect (`synop-inspect::{session, param_grad, ext}`) | `142`–`154` | 13 | 120 | 다음 예정 |
| **Part 9** | L4 Model · L5 Serve · L6 Framework · `synop` Facade | `155`–`186` | 32 | 273 | 대기 |
| **Part 10** | Interop-1 `synop-translate` · Interop-2 `synop-ffi` & 4-Lang/WASM | `187`–`206` | 20 | 171 | 대기 |
| **합계** | **12 Core Crates + Macros + Facade + 5 Bindings + `xtask`** | **`001`–`206`** | **206** | **1,875** | **`141/206` 완료 (Parts 1–7 100%)** |

### Part 1 — Foundation & 4-Language Codegen (`001`–`036`, 36장 · 305타입 — ✅ 100% Complete)

| # | 다이어그램 슬러그 | 소스 모듈 경로 | 타입 | 상태 |
| :---: | :--- | :--- | :---: | :---: |
| **001** | [`001-dtype-storage-format-and-abi-tags`](diagrams/06-class/puml/001-dtype-storage-format-and-abi-tags.puml) ([PNG](diagrams/06-class/rendered/001-dtype-storage-format-and-abi-tags.png)) | `crates/synop-dtype/src/format.rs` | 9 | ✅ 완료 |
| **002** | [`002-dtype-softfloat-engine-and-philox`](diagrams/06-class/puml/002-dtype-softfloat-engine-and-philox.puml) ([PNG](diagrams/06-class/rendered/002-dtype-softfloat-engine-and-philox.png)) | `crates/synop-dtype/src/softfloat.rs` | 10 | ✅ 완료 |
| **003** | [`003-dtype-standard-floats-and-complex`](diagrams/06-class/puml/003-dtype-standard-floats-and-complex.puml) ([PNG](diagrams/06-class/rendered/003-dtype-standard-floats-and-complex.png)) | `crates/synop-dtype/src/scalar.rs` | 8 | ✅ 완료 |
| **004** | [`004-dtype-fp8-nine-variant-wrappers`](diagrams/06-class/puml/004-dtype-fp8-nine-variant-wrappers.puml) ([PNG](diagrams/06-class/rendered/004-dtype-fp8-nine-variant-wrappers.png)) | `crates/synop-dtype/src/fp8.rs` | 10 | ✅ 완료 |
| **005** | [`005-dtype-bitpacked1-and-surrogate`](diagrams/06-class/puml/005-dtype-bitpacked1-and-surrogate.puml) ([PNG](diagrams/06-class/rendered/005-dtype-bitpacked1-and-surrogate.png)) | `crates/synop-dtype/src/bitpacked.rs` | 7 | ✅ 완료 |
| **006** | [`006-dtype-quant-spec-alignment-and-amax`](diagrams/06-class/puml/006-dtype-quant-spec-alignment-and-amax.puml) ([PNG](diagrams/06-class/rendered/006-dtype-quant-spec-alignment-and-amax.png)) | `crates/synop-dtype/src/quant/spec.rs` | 10 | ✅ 완료 |
| **007** | [`007-dtype-gguf-block-codecs`](diagrams/06-class/puml/007-dtype-gguf-block-codecs.puml) ([PNG](diagrams/06-class/rendered/007-dtype-gguf-block-codecs.png)) | `crates/synop-dtype/src/quant/gguf.rs` | 10 | ✅ 완료 |
| **008** | [`008-dtype-ocp-mx-nvfp4-and-subbyte-codecs`](diagrams/06-class/puml/008-dtype-ocp-mx-nvfp4-and-subbyte-codecs.puml) ([PNG](diagrams/06-class/rendered/008-dtype-ocp-mx-nvfp4-and-subbyte-codecs.png)) | `crates/synop-dtype/src/quant/microscaling.rs` | 9 | ✅ 완료 |
| **009** | [`009-dtype-weight-only-and-codec-pair`](diagrams/06-class/puml/009-dtype-weight-only-and-codec-pair.puml) ([PNG](diagrams/06-class/rendered/009-dtype-weight-only-and-codec-pair.png)) | `crates/synop-dtype/src/quant/weight_only.rs` | 8 | ✅ 완료 |
| **010** | [`010-opschema-descriptor-flags-and-core-slot`](diagrams/06-class/puml/010-opschema-descriptor-flags-and-core-slot.puml) ([PNG](diagrams/06-class/rendered/010-opschema-descriptor-flags-and-core-slot.png)) | `crates/synop-opschema/src/descriptor.rs` | 9 | ✅ 완료 |
| **011** | [`011-opschema-canonical-handles-and-symdim`](diagrams/06-class/puml/011-opschema-canonical-handles-and-symdim.puml) ([PNG](diagrams/06-class/rendered/011-opschema-canonical-handles-and-symdim.png)) | `crates/synop-opschema/src/handles.rs` | 9 | ✅ 완료 |
| **012** | [`012-opschema-opmeta-layout-and-specs`](diagrams/06-class/puml/012-opschema-opmeta-layout-and-specs.puml) ([PNG](diagrams/06-class/rendered/012-opschema-opmeta-layout-and-specs.png)) | `crates/synop-opschema/src/meta.rs` | 10 | ✅ 완료 |
| **013** | [`013-opschema-five-axis-policy-and-exec-ctx`](diagrams/06-class/puml/013-opschema-five-axis-policy-and-exec-ctx.puml) ([PNG](diagrams/06-class/rendered/013-opschema-five-axis-policy-and-exec-ctx.png)) | `crates/synop-opschema/src/policy.rs` | 9 | ✅ 완료 |
| **014** | [`014-opschema-ops-eltwise`](diagrams/06-class/puml/014-opschema-ops-eltwise.puml) ([PNG](diagrams/06-class/rendered/014-opschema-ops-eltwise.png)) | `crates/synop-opschema/src/ops/eltwise.rs` | 9 | ✅ 완료 |
| **015** | [`015-opschema-ops-reduce`](diagrams/06-class/puml/015-opschema-ops-reduce.puml) ([PNG](diagrams/06-class/rendered/015-opschema-ops-reduce.png)) | `crates/synop-opschema/src/ops/reduce.rs` | 8 | ✅ 완료 |
| **016** | [`016-opschema-ops-linalg`](diagrams/06-class/puml/016-opschema-ops-linalg.puml) ([PNG](diagrams/06-class/rendered/016-opschema-ops-linalg.png)) | `crates/synop-opschema/src/ops/linalg.rs` | 9 | ✅ 완료 |
| **017** | [`017-opschema-ops-quant`](diagrams/06-class/puml/017-opschema-ops-quant.puml) ([PNG](diagrams/06-class/rendered/017-opschema-ops-quant.png)) | `crates/synop-opschema/src/ops/quant.rs` | 8 | ✅ 완료 |
| **018** | [`018-opschema-ops-control-and-comm`](diagrams/06-class/puml/018-opschema-ops-control-and-comm.puml) ([PNG](diagrams/06-class/rendered/018-opschema-ops-control-and-comm.png)) | `crates/synop-opschema/src/ops/control.rs` | 10 | ✅ 완료 |
| **019** | [`019-opschema-ops-view`](diagrams/06-class/puml/019-opschema-ops-view.puml) ([PNG](diagrams/06-class/rendered/019-opschema-ops-view.png)) | `crates/synop-opschema/src/ops/view.rs` | 8 | ✅ 완료 |
| **020** | [`020-opschema-ops-sparse-graph`](diagrams/06-class/puml/020-opschema-ops-sparse-graph.puml) ([PNG](diagrams/06-class/rendered/020-opschema-ops-sparse-graph.png)) | `crates/synop-opschema/src/ops/sparse_graph.rs` | 11 | ✅ 완료 |
| **021** | [`021-opschema-ops-spatial-index`](diagrams/06-class/puml/021-opschema-ops-spatial-index.puml) ([PNG](diagrams/06-class/rendered/021-opschema-ops-spatial-index.png)) | `crates/synop-opschema/src/ops/spatial_index.rs` | 7 | ✅ 완료 |
| **022** | [`022-opschema-ops-deformable`](diagrams/06-class/puml/022-opschema-ops-deformable.puml) ([PNG](diagrams/06-class/rendered/022-opschema-ops-deformable.png)) | `crates/synop-opschema/src/ops/deformable.rs` | 8 | ✅ 완료 |
| **023** | [`023-opschema-ops-event-driven`](diagrams/06-class/puml/023-opschema-ops-event-driven.puml) ([PNG](diagrams/06-class/rendered/023-opschema-ops-event-driven.png)) | `crates/synop-opschema/src/ops/event_driven.rs` | 7 | ✅ 완료 |
| **024** | [`024-opschema-ops-spectral`](diagrams/06-class/puml/024-opschema-ops-spectral.puml) ([PNG](diagrams/06-class/rendered/024-opschema-ops-spectral.png)) | `crates/synop-opschema/src/ops/spectral.rs` | 8 | ✅ 완료 |
| **025** | [`025-opschema-ops-temporal-scan`](diagrams/06-class/puml/025-opschema-ops-temporal-scan.puml) ([PNG](diagrams/06-class/rendered/025-opschema-ops-temporal-scan.png)) | `crates/synop-opschema/src/ops/temporal_scan.rs` | 8 | ✅ 완료 |
| **026** | [`026-opschema-ops-scan-sort`](diagrams/06-class/puml/026-opschema-ops-scan-sort.puml) ([PNG](diagrams/06-class/rendered/026-opschema-ops-scan-sort.png)) | `crates/synop-opschema/src/ops/scan_sort.rs` | 8 | ✅ 완료 |
| **027** | [`027-opschema-ops-ragged-embed`](diagrams/06-class/puml/027-opschema-ops-ragged-embed.puml) ([PNG](diagrams/06-class/rendered/027-opschema-ops-ragged-embed.png)) | `crates/synop-opschema/src/ops/ragged_embed.rs` | 7 | ✅ 완료 |
| **028** | [`028-opschema-macros-ast`](diagrams/06-class/puml/028-opschema-macros-ast.puml) ([PNG](diagrams/06-class/rendered/028-opschema-macros-ast.png)) | `crates/synop-opschema-macros/src/ast.rs` | 9 | ✅ 완료 |
| **029** | [`029-opschema-macros-validator`](diagrams/06-class/puml/029-opschema-macros-validator.puml) ([PNG](diagrams/06-class/rendered/029-opschema-macros-validator.png)) | `crates/synop-opschema-macros/src/validate.rs` | 8 | ✅ 완료 |
| **030** | [`030-opschema-macros-emitter`](diagrams/06-class/puml/030-opschema-macros-emitter.puml) ([PNG](diagrams/06-class/rendered/030-opschema-macros-emitter.png)) | `crates/synop-opschema-macros/src/emit.rs` | 8 | ✅ 완료 |
| **031** | [`031-xtask-codegen-runner`](diagrams/06-class/puml/031-xtask-codegen-runner.puml) ([PNG](diagrams/06-class/rendered/031-xtask-codegen-runner.png)) | `xtask/src/codegen/runner.rs` | 8 | ✅ 완료 |
| **032** | [`032-xtask-codegen-c99-and-abi-linter`](diagrams/06-class/puml/032-xtask-codegen-c99-and-abi-linter.puml) ([PNG](diagrams/06-class/rendered/032-xtask-codegen-c99-and-abi-linter.png)) | `xtask/src/codegen/c99.rs` | 8 | ✅ 완료 |
| **033** | [`033-xtask-codegen-cpp20`](diagrams/06-class/puml/033-xtask-codegen-cpp20.puml) ([PNG](diagrams/06-class/rendered/033-xtask-codegen-cpp20.png)) | `xtask/src/codegen/cpp20.rs` | 7 | ✅ 완료 |
| **034** | [`034-xtask-codegen-python`](diagrams/06-class/puml/034-xtask-codegen-python.puml) ([PNG](diagrams/06-class/rendered/034-xtask-codegen-python.png)) | `xtask/src/codegen/python.rs` | 8 | ✅ 완료 |
| **035** | [`035-xtask-codegen-java-panama`](diagrams/06-class/puml/035-xtask-codegen-java-panama.puml) ([PNG](diagrams/06-class/rendered/035-xtask-codegen-java-panama.png)) | `xtask/src/codegen/java.rs` | 7 | ✅ 완료 |
| **036** | [`036-xtask-codegen-typescript-napi-web`](diagrams/06-class/puml/036-xtask-codegen-typescript-napi-web.puml) ([PNG](diagrams/06-class/rendered/036-xtask-codegen-typescript-napi-web.png)) | `xtask/src/codegen/typescript.rs` | 8 | ✅ 완료 |

### Part 2 — L0 HAL Part 1: 3-OS PAL & Parallel CPU (`037`–`050`, 14장 · 131타입 — ✅ 100% Complete)

| # | 다이어그램 슬러그 | 소스 모듈 경로 | 타입 | 상태 |
| :---: | :--- | :--- | :---: | :---: |
| **037** | [`037-pal-backend-firewall-and-os-impls`](diagrams/06-class/puml/037-pal-backend-firewall-and-os-impls.puml) ([PNG](diagrams/06-class/rendered/037-pal-backend-firewall-and-os-impls.png)) | `crates/synop-hal/src/pal/{backend,linux,windows,macos}.rs` | 11 | ✅ 완료 |
| **038** | [`038-pal-sync-topology-pinning-and-env`](diagrams/06-class/puml/038-pal-sync-topology-pinning-and-env.puml) ([PNG](diagrams/06-class/rendered/038-pal-sync-topology-pinning-and-env.png)) | `crates/synop-hal/src/pal/sync_topo.rs` | 10 | ✅ 완료 |
| **039** | [`039-pal-memory-thp-mmap-and-jit-wx`](diagrams/06-class/puml/039-pal-memory-thp-mmap-and-jit-wx.puml) ([PNG](diagrams/06-class/rendered/039-pal-memory-thp-mmap-and-jit-wx.png)) | `crates/synop-hal/src/pal/memory.rs` | 10 | ✅ 완료 |
| **040** | [`040-pal-dynamic-loader-probe-and-path`](diagrams/06-class/puml/040-pal-dynamic-loader-probe-and-path.puml) ([PNG](diagrams/06-class/rendered/040-pal-dynamic-loader-probe-and-path.png)) | `crates/synop-hal/src/pal/loader.rs` | 8 | ✅ 완료 |
| **041** | [`041-pal-ipc-handle-transfer-and-async-wait`](diagrams/06-class/puml/041-pal-ipc-handle-transfer-and-async-wait.puml) ([PNG](diagrams/06-class/rendered/041-pal-ipc-handle-transfer-and-async-wait.png)) | `crates/synop-hal/src/pal/ipc.rs` | 10 | ✅ 완료 |
| **042** | [`042-pal-csprng-clock-crash-process-fork`](diagrams/06-class/puml/042-pal-csprng-clock-crash-process-fork.puml) ([PNG](diagrams/06-class/rendered/042-pal-csprng-clock-crash-process-fork.png)) | `crates/synop-hal/src/pal/system.rs` | 10 | ✅ 완료 |
| **043** | [`043-cpu-driver-topology-and-core-partitions`](diagrams/06-class/puml/043-cpu-driver-topology-and-core-partitions.puml) ([PNG](diagrams/06-class/rendered/043-cpu-driver-topology-and-core-partitions.png)) | `crates/synop-hal/src/cpu/driver.rs` | 9 | ✅ 완료 |
| **044** | [`044-cpu-isolated-work-stealing-pool-and-deque`](diagrams/06-class/puml/044-cpu-isolated-work-stealing-pool-and-deque.puml) ([PNG](diagrams/06-class/rendered/044-cpu-isolated-work-stealing-pool-and-deque.png)) | `crates/synop-hal/src/cpu/pool.rs` | 9 | ✅ 완료 |
| **045** | [`045-cpu-cost-dispatcher-sync-barrier-and-waiter`](diagrams/06-class/puml/045-cpu-cost-dispatcher-sync-barrier-and-waiter.puml) ([PNG](diagrams/06-class/rendered/045-cpu-cost-dispatcher-sync-barrier-and-waiter.png)) | `crates/synop-hal/src/cpu/dispatch.rs` | 8 | ✅ 완료 |
| **046** | [`046-cpu-async-stream-queue-and-compiled-kernel`](diagrams/06-class/puml/046-cpu-async-stream-queue-and-compiled-kernel.puml) ([PNG](diagrams/06-class/rendered/046-cpu-async-stream-queue-and-compiled-kernel.png)) | `crates/synop-hal/src/cpu/stream.rs` | 8 | ✅ 완료 |
| **047** | [`047-cpu-numa-slab-allocator-and-first-touch`](diagrams/06-class/puml/047-cpu-numa-slab-allocator-and-first-touch.puml) ([PNG](diagrams/06-class/rendered/047-cpu-numa-slab-allocator-and-first-touch.png)) | `crates/synop-hal/src/cpu/numa_alloc.rs` | 7 | ✅ 완료 |
| **048** | [`048-cpu-simd-dispatch-denormal-and-isa-backends`](diagrams/06-class/puml/048-cpu-simd-dispatch-denormal-and-isa-backends.puml) ([PNG](diagrams/06-class/rendered/048-cpu-simd-dispatch-denormal-and-isa-backends.png)) | `crates/synop-hal/src/cpu/simd.rs` | 11 | ✅ 완료 |
| **049** | [`049-cpu-blis-gemm-2d-attention-and-fused-dequant`](diagrams/06-class/puml/049-cpu-blis-gemm-2d-attention-and-fused-dequant.puml) ([PNG](diagrams/06-class/rendered/049-cpu-blis-gemm-2d-attention-and-fused-dequant.png)) | `crates/synop-hal/src/cpu/blis.rs` | 11 | ✅ 완료 |
| **050** | [`050-cpu-domain-kernels-fft-spike-spmm-deform-sort`](diagrams/06-class/puml/050-cpu-domain-kernels-fft-spike-spmm-deform-sort.puml) ([PNG](diagrams/06-class/rendered/050-cpu-domain-kernels-fft-spike-spmm-deform-sort.png)) | `crates/synop-hal/src/cpu/kernels.rs` | 9 | ✅ 완료 |

### Part 3 — L0 HAL Part 2: Core, 7 Independent Drivers & Collective (`051`–`071`, 21장 · 200타입 — ✅ 100% Complete)

| # | 다이어그램 슬러그 | 소스 모듈 경로 | 타입 | 상태 |
| :---: | :--- | :--- | :---: | :---: |
| **051** | [`051-hal-core-ids-caps-error`](diagrams/06-class/puml/051-hal-core-ids-caps-error.puml) ([PNG](diagrams/06-class/rendered/051-hal-core-ids-caps-error.png)) | `crates/synop-hal/src/core/types.rs` | 10 | ✅ 완료 |
| **052** | [`052-hal-core-device-traits`](diagrams/06-class/puml/052-hal-core-device-traits.puml) ([PNG](diagrams/06-class/rendered/052-hal-core-device-traits.png)) | `crates/synop-hal/src/core/device.rs` | 10 | ✅ 완료 |
| **053** | [`053-hal-sync-event-pool-and-deferred-queue`](diagrams/06-class/puml/053-hal-sync-event-pool-and-deferred-queue.puml) ([PNG](diagrams/06-class/rendered/053-hal-sync-event-pool-and-deferred-queue.png)) | `crates/synop-hal/src/sync/mod.rs` | 9 | ✅ 완료 |
| **054** | [`054-hal-registry-probe-and-versioned-loader`](diagrams/06-class/puml/054-hal-registry-probe-and-versioned-loader.puml) ([PNG](diagrams/06-class/rendered/054-hal-registry-probe-and-versioned-loader.png)) | `crates/synop-hal/src/registry/probe.rs` | 8 | ✅ 완료 |
| **055** | [`055-hal-registry-vmm-graph-uma-capabilities`](diagrams/06-class/puml/055-hal-registry-vmm-graph-uma-capabilities.puml) ([PNG](diagrams/06-class/rendered/055-hal-registry-vmm-graph-uma-capabilities.png)) | `crates/synop-hal/src/registry/capabilities.rs` | 11 | ✅ 완료 |
| **056** | [`056-hal-registry-blas-fft-domain-services`](diagrams/06-class/puml/056-hal-registry-blas-fft-domain-services.puml) ([PNG](diagrams/06-class/rendered/056-hal-registry-blas-fft-domain-services.png)) | `crates/synop-hal/src/registry/services.rs` | 9 | ✅ 완료 |
| **057** | [`057-hal-accel-cuda-driver-and-vtable`](diagrams/06-class/puml/057-hal-accel-cuda-driver-and-vtable.puml) ([PNG](diagrams/06-class/rendered/057-hal-accel-cuda-driver-and-vtable.png)) | `crates/synop-hal/src/accel/cuda/driver.rs` | 8 | ✅ 완료 |
| **058** | [`058-hal-accel-cuda-vmm-graph-blas-fft-services`](diagrams/06-class/puml/058-hal-accel-cuda-vmm-graph-blas-fft-services.puml) ([PNG](diagrams/06-class/rendered/058-hal-accel-cuda-vmm-graph-blas-fft-services.png)) | `crates/synop-hal/src/accel/cuda/services.rs` | 11 | ✅ 완료 |
| **059** | [`059-hal-accel-rocm-hip-driver`](diagrams/06-class/puml/059-hal-accel-rocm-hip-driver.puml) ([PNG](diagrams/06-class/rendered/059-hal-accel-rocm-hip-driver.png)) | `crates/synop-hal/src/accel/rocm/mod.rs` | 11 | ✅ 완료 |
| **060** | [`060-hal-accel-metal-uma-driver`](diagrams/06-class/puml/060-hal-accel-metal-uma-driver.puml) ([PNG](diagrams/06-class/rendered/060-hal-accel-metal-uma-driver.png)) | `crates/synop-hal/src/accel/metal/mod.rs` | 10 | ✅ 완료 |
| **061** | [`061-hal-accel-vulkan-portable-driver`](diagrams/06-class/puml/061-hal-accel-vulkan-portable-driver.puml) ([PNG](diagrams/06-class/rendered/061-hal-accel-vulkan-portable-driver.png)) | `crates/synop-hal/src/accel/vulkan/mod.rs` | 11 | ✅ 완료 |
| **062** | [`062-hal-accel-tpu-pjrt-driver`](diagrams/06-class/puml/062-hal-accel-tpu-pjrt-driver.puml) ([PNG](diagrams/06-class/rendered/062-hal-accel-tpu-pjrt-driver.png)) | `crates/synop-hal/src/accel/tpu/mod.rs` | 8 | ✅ 완료 |
| **063** | [`063-hal-accel-npu-directml-ane-driver`](diagrams/06-class/puml/063-hal-accel-npu-directml-ane-driver.puml) ([PNG](diagrams/06-class/rendered/063-hal-accel-npu-directml-ane-driver.png)) | `crates/synop-hal/src/accel/npu/mod.rs` | 9 | ✅ 완료 |
| **064** | [`064-hal-accel-oot-neuromorphic-driver`](diagrams/06-class/puml/064-hal-accel-oot-neuromorphic-driver.puml) ([PNG](diagrams/06-class/rendered/064-hal-accel-oot-neuromorphic-driver.png)) | `crates/synop-hal/src/accel/oot/mod.rs` | 9 | ✅ 완료 |
| **065** | [`065-hal-coll-core-driver-and-reconfigure`](diagrams/06-class/puml/065-hal-coll-core-driver-and-reconfigure.puml) ([PNG](diagrams/06-class/rendered/065-hal-coll-core-driver-and-reconfigure.png)) | `crates/synop-hal/src/coll/driver.rs` | 9 | ✅ 완료 |
| **066** | [`066-hal-coll-handle-lease-flight-ring-swar`](diagrams/06-class/puml/066-hal-coll-handle-lease-flight-ring-swar.puml) ([PNG](diagrams/06-class/rendered/066-hal-coll-handle-lease-flight-ring-swar.png)) | `crates/synop-hal/src/coll/flight.rs` | 9 | ✅ 완료 |
| **067** | [`067-hal-coll-nccl-rccl-plugin`](diagrams/06-class/puml/067-hal-coll-nccl-rccl-plugin.puml) ([PNG](diagrams/06-class/rendered/067-hal-coll-nccl-rccl-plugin.png)) | `crates/synop-hal/src/coll/nccl.rs` | 9 | ✅ 완료 |
| **068** | [`068-hal-coll-pjrt-ici-and-gloo-plugins`](diagrams/06-class/puml/068-hal-coll-pjrt-ici-and-gloo-plugins.puml) ([PNG](diagrams/06-class/rendered/068-hal-coll-pjrt-ici-and-gloo-plugins.png)) | `crates/synop-hal/src/coll/pjrt_gloo.rs` | 9 | ✅ 완료 |
| **069** | [`069-hal-coll-symmetric-memory-and-multicast`](diagrams/06-class/puml/069-hal-coll-symmetric-memory-and-multicast.puml) ([PNG](diagrams/06-class/rendered/069-hal-coll-symmetric-memory-and-multicast.png)) | `crates/synop-hal/src/coll/symmetric.rs` | 10 | ✅ 완료 |
| **070** | [`070-hal-coll-rdma-transport-and-arm64-bridge`](diagrams/06-class/puml/070-hal-coll-rdma-transport-and-arm64-bridge.puml) ([PNG](diagrams/06-class/rendered/070-hal-coll-rdma-transport-and-arm64-bridge.png)) | `crates/synop-hal/src/coll/rdma.rs` | 11 | ✅ 완료 |
| **071** | [`071-hal-coll-rendezvous-store-rustls`](diagrams/06-class/puml/071-hal-coll-rendezvous-store-rustls.puml) ([PNG](diagrams/06-class/rendered/071-hal-coll-rendezvous-store-rustls.png)) | `crates/synop-hal/src/coll/rendezvous.rs` | 9 | ✅ 완료 |

### Part 4 — L1 `synop-compute` (`072`–`091`, 20장 · 192타입 — ✅ 100% Complete)

| # | 다이어그램 슬러그 | 소스 모듈 경로 | 타입 | 상태 |
| :---: | :--- | :--- | :---: | :---: |
| **072** | [`072-compute-op-registry-and-dispatcher`](diagrams/06-class/puml/072-compute-op-registry-and-dispatcher.puml) ([PNG](diagrams/06-class/rendered/072-compute-op-registry-and-dispatcher.png)) | `crates/synop-compute/src/op_registry.rs` | 9 | ✅ 완료 |
| **073** | [`073-compute-graph-processor-and-lazy-dag`](diagrams/06-class/puml/073-compute-graph-processor-and-lazy-dag.puml) ([PNG](diagrams/06-class/rendered/073-compute-graph-processor-and-lazy-dag.png)) | `crates/synop-compute/src/graph/dag.rs` | 11 | ✅ 완료 |
| **074** | [`074-compute-graph-stateless-prng`](diagrams/06-class/puml/074-compute-graph-stateless-prng.puml) ([PNG](diagrams/06-class/rendered/074-compute-graph-stateless-prng.png)) | `crates/synop-compute/src/graph/prng.rs` | 9 | ✅ 완료 |
| **075** | [`075-compute-graph-irregular-and-ragged-layouts`](diagrams/06-class/puml/075-compute-graph-irregular-and-ragged-layouts.puml) ([PNG](diagrams/06-class/rendered/075-compute-graph-irregular-and-ragged-layouts.png)) | `crates/synop-compute/src/graph/sparse_layout.rs` | 10 | ✅ 완료 |
| **076** | [`076-compute-graph-slicing-and-geometry-normalizer`](diagrams/06-class/puml/076-compute-graph-slicing-and-geometry-normalizer.puml) ([PNG](diagrams/06-class/rendered/076-compute-graph-slicing-and-geometry-normalizer.png)) | `crates/synop-compute/src/graph/geometry.rs` | 9 | ✅ 완료 |
| **077** | [`077-compute-graph-fusion-passes-and-cost-model`](diagrams/06-class/puml/077-compute-graph-fusion-passes-and-cost-model.puml) ([PNG](diagrams/06-class/rendered/077-compute-graph-fusion-passes-and-cost-model.png)) | `crates/synop-compute/src/graph/fusion.rs` | 11 | ✅ 완료 |
| **078** | [`078-compute-graph-inplace-prover-and-strip-packing`](diagrams/06-class/puml/078-compute-graph-inplace-prover-and-strip-packing.puml) ([PNG](diagrams/06-class/rendered/078-compute-graph-inplace-prover-and-strip-packing.png)) | `crates/synop-compute/src/graph/inplace_planner.rs` | 10 | ✅ 완료 |
| **079** | [`079-compute-graph-32bit-indexing-and-launch-abi`](diagrams/06-class/puml/079-compute-graph-32bit-indexing-and-launch-abi.puml) ([PNG](diagrams/06-class/rendered/079-compute-graph-32bit-indexing-and-launch-abi.png)) | `crates/synop-compute/src/graph/indexing_abi.rs` | 8 | ✅ 완료 |
| **080** | [`080-compute-graph-schedule-emitter-and-program-cache`](diagrams/06-class/puml/080-compute-graph-schedule-emitter-and-program-cache.puml) ([PNG](diagrams/06-class/rendered/080-compute-graph-schedule-emitter-and-program-cache.png)) | `crates/synop-compute/src/graph/program_cache.rs` | 9 | ✅ 완료 |
| **081** | [`081-compute-memory-buffer-ownership-and-autostream`](diagrams/06-class/puml/081-compute-memory-buffer-ownership-and-autostream.puml) ([PNG](diagrams/06-class/rendered/081-compute-memory-buffer-ownership-and-autostream.png)) | `crates/synop-compute/src/memory/buffer_table.rs` | 11 | ✅ 완료 |
| **082** | [`082-compute-memory-discrete-slab-and-vmm-backing`](diagrams/06-class/puml/082-compute-memory-discrete-slab-and-vmm-backing.puml) ([PNG](diagrams/06-class/rendered/082-compute-memory-discrete-slab-and-vmm-backing.png)) | `crates/synop-compute/src/memory/slab_vmm.rs` | 9 | ✅ 완료 |
| **083** | [`083-compute-memory-uma-and-paged-block-pools`](diagrams/06-class/puml/083-compute-memory-uma-and-paged-block-pools.puml) ([PNG](diagrams/06-class/rendered/083-compute-memory-uma-and-paged-block-pools.png)) | `crates/synop-compute/src/memory/uma_paged.rs` | 9 | ✅ 완료 |
| **084** | [`084-compute-memory-graph-private-pool`](diagrams/06-class/puml/084-compute-memory-graph-private-pool.puml) ([PNG](diagrams/06-class/rendered/084-compute-memory-graph-private-pool.png)) | `crates/synop-compute/src/memory/graph_pool.rs` | 8 | ✅ 완료 |
| **085** | [`085-compute-memory-symmetric-slab-pool`](diagrams/06-class/puml/085-compute-memory-symmetric-slab-pool.puml) ([PNG](diagrams/06-class/rendered/085-compute-memory-symmetric-slab-pool.png)) | `crates/synop-compute/src/memory/symmetric_pool.rs` | 8 | ✅ 완료 |
| **086** | [`086-compute-memory-deferred-free-oom-and-telemetry`](diagrams/06-class/puml/086-compute-memory-deferred-free-oom-and-telemetry.puml) ([PNG](diagrams/06-class/rendered/086-compute-memory-deferred-free-oom-and-telemetry.png)) | `crates/synop-compute/src/memory/oom_telemetry.rs` | 11 | ✅ 완료 |
| **087** | [`087-compute-memory-pinned-staging-and-tiered-stores`](diagrams/06-class/puml/087-compute-memory-pinned-staging-and-tiered-stores.puml) ([PNG](diagrams/06-class/rendered/087-compute-memory-pinned-staging-and-tiered-stores.png)) | `crates/synop-compute/src/memory/staging_stores.rs` | 10 | ✅ 완료 |
| **088** | [`088-compute-mesh-cute-topology-and-comm-registry`](diagrams/06-class/puml/088-compute-mesh-cute-topology-and-comm-registry.puml) ([PNG](diagrams/06-class/rendered/088-compute-mesh-cute-topology-and-comm-registry.png)) | `crates/synop-compute/src/mesh/topology.rs` | 10 | ✅ 완료 |
| **089** | [`089-compute-mesh-sharding-propagator-and-redistribute`](diagrams/06-class/puml/089-compute-mesh-sharding-propagator-and-redistribute.puml) ([PNG](diagrams/06-class/rendered/089-compute-mesh-sharding-propagator-and-redistribute.png)) | `crates/synop-compute/src/mesh/sharding.rs` | 11 | ✅ 완료 |
| **090** | [`090-compute-mesh-linear-ssa-collectives-and-hybrid-emb`](diagrams/06-class/puml/090-compute-mesh-linear-ssa-collectives-and-hybrid-emb.puml) ([PNG](diagrams/06-class/rendered/090-compute-mesh-linear-ssa-collectives-and-hybrid-emb.png)) | `crates/synop-compute/src/mesh/collective_ssa.rs` | 9 | ✅ 완료 |
| **091** | [`091-compute-mesh-fsdp-arena-and-multistream-dispatcher`](diagrams/06-class/puml/091-compute-mesh-fsdp-arena-and-multistream-dispatcher.puml) ([PNG](diagrams/06-class/rendered/091-compute-mesh-fsdp-arena-and-multistream-dispatcher.png)) | `crates/synop-compute/src/mesh/stream_arena.rs` | 10 | ✅ 완료 |

### Part 5 — L2 `synop-tensor` (`092`–`105`, 14장 · 129타입 — ✅ 100% Complete)

| # | 다이어그램 슬러그 | 소스 모듈 경로 | 타입 | 상태 |
| :---: | :--- | :--- | :---: | :---: |
| **092** | [`092-tensor-core-handle-and-meta`](diagrams/06-class/puml/092-tensor-core-handle-and-meta.puml) ([PNG](diagrams/06-class/rendered/092-tensor-core-handle-and-meta.png)) | `crates/synop-tensor/src/core.rs` | 10 | ✅ 완료 |
| **093** | [`093-tensor-exec-eval-transfer-sharding`](diagrams/06-class/puml/093-tensor-exec-eval-transfer-sharding.puml) ([PNG](diagrams/06-class/rendered/093-tensor-exec-eval-transfer-sharding.png)) | `crates/synop-tensor/src/exec.rs` | 8 | ✅ 완료 |
| **094** | [`094-tensor-factories-rng-and-host-import`](diagrams/06-class/puml/094-tensor-factories-rng-and-host-import.puml) ([PNG](diagrams/06-class/rendered/094-tensor-factories-rng-and-host-import.png)) | `crates/synop-tensor/src/factories.rs` | 10 | ✅ 완료 |
| **095** | [`095-tensor-view-broadcast-and-layout`](diagrams/06-class/puml/095-tensor-view-broadcast-and-layout.puml) ([PNG](diagrams/06-class/rendered/095-tensor-view-broadcast-and-layout.png)) | `crates/synop-tensor/src/view.rs` | 8 | ✅ 완료 |
| **096** | [`096-tensor-indexing-gather-scatter-split`](diagrams/06-class/puml/096-tensor-indexing-gather-scatter-split.puml) ([PNG](diagrams/06-class/rendered/096-tensor-indexing-gather-scatter-split.png)) | `crates/synop-tensor/src/indexing.rs` | 8 | ✅ 완료 |
| **097** | [`097-tensor-ops-elementwise-and-quantize`](diagrams/06-class/puml/097-tensor-ops-elementwise-and-quantize.puml) ([PNG](diagrams/06-class/rendered/097-tensor-ops-elementwise-and-quantize.png)) | `crates/synop-tensor/src/ops/elementwise.rs` | 9 | ✅ 완료 |
| **098** | [`098-tensor-ops-reduction-and-scansort`](diagrams/06-class/puml/098-tensor-ops-reduction-and-scansort.puml) ([PNG](diagrams/06-class/rendered/098-tensor-ops-reduction-and-scansort.png)) | `crates/synop-tensor/src/ops/reduce_scan.rs` | 10 | ✅ 완료 |
| **099** | [`099-tensor-blas-dense-and-einsum`](diagrams/06-class/puml/099-tensor-blas-dense-and-einsum.puml) ([PNG](diagrams/06-class/rendered/099-tensor-blas-dense-and-einsum.png)) | `crates/synop-tensor/src/blas/dense.rs` | 8 | ✅ 완료 |
| **100** | [`100-tensor-blas-scaled-v2-and-grouped-mm`](diagrams/06-class/puml/100-tensor-blas-scaled-v2-and-grouped-mm.puml) ([PNG](diagrams/06-class/rendered/100-tensor-blas-scaled-v2-and-grouped-mm.png)) | `crates/synop-tensor/src/blas/scaled.rs` | 8 | ✅ 완료 |
| **101** | [`101-tensor-linalg-exact-and-iterative`](diagrams/06-class/puml/101-tensor-linalg-exact-and-iterative.puml) ([PNG](diagrams/06-class/rendered/101-tensor-linalg-exact-and-iterative.png)) | `crates/synop-tensor/src/linalg/exact.rs` | 11 | ✅ 완료 |
| **102** | [`102-tensor-linalg-randomized-spectral`](diagrams/06-class/puml/102-tensor-linalg-randomized-spectral.puml) ([PNG](diagrams/06-class/rendered/102-tensor-linalg-randomized-spectral.png)) | `crates/synop-tensor/src/linalg/spectral.rs` | 10 | ✅ 완료 |
| **103** | [`103-tensor-sparse-graph-and-spatial`](diagrams/06-class/puml/103-tensor-sparse-graph-and-spatial.puml) ([PNG](diagrams/06-class/rendered/103-tensor-sparse-graph-and-spatial.png)) | `crates/synop-tensor/src/sparse.rs` | 10 | ✅ 완료 |
| **104** | [`104-tensor-equivariant-e3-se3`](diagrams/06-class/puml/104-tensor-equivariant-e3-se3.puml) ([PNG](diagrams/06-class/rendered/104-tensor-equivariant-e3-se3.png)) | `crates/synop-tensor/src/equivariant.rs` | 10 | ✅ 완료 |
| **105** | [`105-tensor-spectral-fft-and-plan-cache`](diagrams/06-class/puml/105-tensor-spectral-fft-and-plan-cache.puml) ([PNG](diagrams/06-class/rendered/105-tensor-spectral-fft-and-plan-cache.png)) | `crates/synop-tensor/src/spectral.rs` | 9 | ✅ 완료 |

### Part 6 — L3a `synop-nn::{state, module}` (`106`–`121`, 16장 · 166타입 — ✅ 100% Complete)

| # | 다이어그램 슬러그 | 소스 모듈 경로 | 타입 | 상태 |
| :---: | :--- | :--- | :---: | :---: |
| **106** | [`106-nn-module-core`](diagrams/06-class/puml/106-nn-module-core.puml) ([PNG](diagrams/06-class/rendered/106-nn-module-core.png)) | `crates/synop-nn/src/module/core.rs` | 10 | ✅ 완료 |
| **107** | [`107-nn-path-registry`](diagrams/06-class/puml/107-nn-path-registry.puml) ([PNG](diagrams/06-class/rendered/107-nn-path-registry.png)) | `crates/synop-nn/src/module/path_registry.rs` | 11 | ✅ 완료 |
| **108** | [`108-nn-hints-and-init`](diagrams/06-class/puml/108-nn-hints-and-init.puml) ([PNG](diagrams/06-class/rendered/108-nn-hints-and-init.png)) | `crates/synop-nn/src/module/hints_and_init.rs` | 11 | ✅ 완료 |
| **109** | [`109-nn-state-slots`](diagrams/06-class/puml/109-nn-state-slots.puml) ([PNG](diagrams/06-class/rendered/109-nn-state-slots.png)) | `crates/synop-nn/src/state/slots.rs` | 11 | ✅ 완료 |
| **110** | [`110-nn-linear-and-embed`](diagrams/06-class/puml/110-nn-linear-and-embed.puml) ([PNG](diagrams/06-class/rendered/110-nn-linear-and-embed.png)) | `crates/synop-nn/src/module/linear_and_embed.rs` | 11 | ✅ 완료 |
| **111** | [`111-nn-norm`](diagrams/06-class/puml/111-nn-norm.puml) ([PNG](diagrams/06-class/rendered/111-nn-norm.png)) | `crates/synop-nn/src/module/norm.rs` | 9 | ✅ 완료 |
| **112** | [`112-nn-activation-and-dropout`](diagrams/06-class/puml/112-nn-activation-and-dropout.puml) ([PNG](diagrams/06-class/rendered/112-nn-activation-and-dropout.png)) | `crates/synop-nn/src/module/activation_and_dropout.rs` | 11 | ✅ 완료 |
| **113** | [`113-nn-conv-and-pool`](diagrams/06-class/puml/113-nn-conv-and-pool.puml) ([PNG](diagrams/06-class/rendered/113-nn-conv-and-pool.png)) | `crates/synop-nn/src/module/conv_and_pool.rs` | 11 | ✅ 완료 |
| **114** | [`114-nn-attention`](diagrams/06-class/puml/114-nn-attention.puml) ([PNG](diagrams/06-class/rendered/114-nn-attention.png)) | `crates/synop-nn/src/module/attention.rs` | 11 | ✅ 완료 |
| **115** | [`115-nn-moe`](diagrams/06-class/puml/115-nn-moe.puml) ([PNG](diagrams/06-class/rendered/115-nn-moe.png)) | `crates/synop-nn/src/module/moe.rs` | 10 | ✅ 완료 |
| **116** | [`116-nn-ssm-and-rnn`](diagrams/06-class/puml/116-nn-ssm-and-rnn.puml) ([PNG](diagrams/06-class/rendered/116-nn-ssm-and-rnn.png)) | `crates/synop-nn/src/module/ssm_and_rnn.rs` | 10 | ✅ 완료 |
| **117** | [`117-nn-snn`](diagrams/06-class/puml/117-nn-snn.puml) ([PNG](diagrams/06-class/rendered/117-nn-snn.png)) | `crates/synop-nn/src/module/snn.rs` | 10 | ✅ 완료 |
| **118** | [`118-nn-gnn-and-3d`](diagrams/06-class/puml/118-nn-gnn-and-3d.puml) ([PNG](diagrams/06-class/rendered/118-nn-gnn-and-3d.png)) | `crates/synop-nn/src/module/gnn_and_3d.rs` | 11 | ✅ 완료 |
| **119** | [`119-nn-deform-equivariant-spectral`](diagrams/06-class/puml/119-nn-deform-equivariant-spectral.puml) ([PNG](diagrams/06-class/rendered/119-nn-deform-equivariant-spectral.png)) | `crates/synop-nn/src/module/deform_equivariant_spectral.rs` | 11 | ✅ 완료 |
| **120** | [`120-nn-losses-probabilistic`](diagrams/06-class/puml/120-nn-losses-probabilistic.puml) ([PNG](diagrams/06-class/rendered/120-nn-losses-probabilistic.png)) | `crates/synop-nn/src/module/losses/probabilistic.rs` | 9 | ✅ 완료 |
| **121** | [`121-nn-losses-metric-and-seq`](diagrams/06-class/puml/121-nn-losses-metric-and-seq.puml) ([PNG](diagrams/06-class/rendered/121-nn-losses-metric-and-seq.png)) | `crates/synop-nn/src/module/losses/metric_and_seq.rs` | 9 | ✅ 완료 |

### Part 7 — L3a `synop-nn::{autograd, jit}` (`122`–`141`, 20장 · 188타입 — ✅ 100% Complete, Full L3a `synop-nn` 100% 완결)

| # | 다이어그램 슬러그 | 소스 모듈 경로 | 타입 | 상태 |
| :---: | :--- | :--- | :---: | :---: |
| **122** | [`122-autograd-engine-guards-and-observer-dip`](diagrams/06-class/puml/122-autograd-engine-guards-and-observer-dip.puml) ([PNG](diagrams/06-class/rendered/122-autograd-engine-guards-and-observer-dip.png)) | `crates/synop-nn/src/autograd/engine.rs` | 8 | ✅ 완료 |
| **123** | [`123-autograd-40b-arena-tape-pruning-and-drop`](diagrams/06-class/puml/123-autograd-40b-arena-tape-pruning-and-drop.puml) ([PNG](diagrams/06-class/rendered/123-autograd-40b-arena-tape-pruning-and-drop.png)) | `crates/synop-nn/src/autograd/tape.rs` | 9 | ✅ 완료 |
| **124** | [`124-autograd-saved-tensors-leaf-steal-and-custom-fn`](diagrams/06-class/puml/124-autograd-saved-tensors-leaf-steal-and-custom-fn.puml) ([PNG](diagrams/06-class/rendered/124-autograd-saved-tensors-leaf-steal-and-custom-fn.png)) | `crates/synop-nn/src/autograd/saved_and_leaf.rs` | 9 | ✅ 완료 |
| **125** | [`125-autograd-forward-dual-oracle-and-higher-order`](diagrams/06-class/puml/125-autograd-forward-dual-oracle-and-higher-order.puml) ([PNG](diagrams/06-class/rendered/125-autograd-forward-dual-oracle-and-higher-order.png)) | `crates/synop-nn/src/autograd/forward_dual.rs` | 9 | ✅ 완료 |
| **126** | [`126-autograd-shared-primitive-adjoint-core`](diagrams/06-class/puml/126-autograd-shared-primitive-adjoint-core.puml) ([PNG](diagrams/06-class/rendered/126-autograd-shared-primitive-adjoint-core.png)) | `crates/synop-nn/src/autograd/adjoints.rs` | 10 | ✅ 완료 |
| **127** | [`127-autograd-graph-ad-and-split-vjp-bundle`](diagrams/06-class/puml/127-autograd-graph-ad-and-split-vjp-bundle.puml) ([PNG](diagrams/06-class/rendered/127-autograd-graph-ad-and-split-vjp-bundle.png)) | `crates/synop-nn/src/autograd/graph_ad.rs` | 9 | ✅ 완료 |
| **128** | [`128-autograd-nonsmooth-qat-surrogate-and-eligibility`](diagrams/06-class/puml/128-autograd-nonsmooth-qat-surrogate-and-eligibility.puml) ([PNG](diagrams/06-class/rendered/128-autograd-nonsmooth-qat-surrogate-and-eligibility.png)) | `crates/synop-nn/src/autograd/nonsmooth_and_bio.rs` | 8 | ✅ 완료 |
| **129** | [`129-autograd-implicit-ift-ode-and-kth-pinn`](diagrams/06-class/puml/129-autograd-implicit-ift-ode-and-kth-pinn.puml) ([PNG](diagrams/06-class/rendered/129-autograd-implicit-ift-ode-and-kth-pinn.png)) | `crates/synop-nn/src/autograd/implicit_and_ode.rs` | 9 | ✅ 완료 |
| **130** | [`130-autograd-3tier-remat-solver-and-dip-cost-profile`](diagrams/06-class/puml/130-autograd-3tier-remat-solver-and-dip-cost-profile.puml) ([PNG](diagrams/06-class/rendered/130-autograd-3tier-remat-solver-and-dip-cost-profile.png)) | `crates/synop-nn/src/autograd/remat.rs` | 10 | ✅ 완료 |
| **131** | [`131-jit-dense-arena-ssa-ir-and-3mode-scan`](diagrams/06-class/puml/131-jit-dense-arena-ssa-ir-and-3mode-scan.puml) ([PNG](diagrams/06-class/rendered/131-jit-dense-arena-ssa-ir-and-3mode-scan.png)) | `crates/synop-nn/src/jit/ir.rs` | 11 | ✅ 완료 |
| **132** | [`132-jit-hybrid-capture-importer-and-eval-trigger`](diagrams/06-class/puml/132-jit-hybrid-capture-importer-and-eval-trigger.puml) ([PNG](diagrams/06-class/rendered/132-jit-hybrid-capture-importer-and-eval-trigger.png)) | `crates/synop-nn/src/jit/capture.rs` | 9 | ✅ 완료 |
| **133** | [`133-jit-pure-rust-sym-engine-and-unbacked-dom`](diagrams/06-class/puml/133-jit-pure-rust-sym-engine-and-unbacked-dom.puml) ([PNG](diagrams/06-class/rendered/133-jit-pure-rust-sym-engine-and-unbacked-dom.png)) | `crates/synop-nn/src/jit/sym_engine.rs` | 11 | ✅ 완료 |
| **134** | [`134-jit-points-to-alias-db-scc-and-waw`](diagrams/06-class/puml/134-jit-points-to-alias-db-scc-and-waw.puml) ([PNG](diagrams/06-class/rendered/134-jit-points-to-alias-db-scc-and-waw.png)) | `crates/synop-nn/src/jit/alias_db.rs` | 8 | ✅ 완료 |
| **135** | [`135-jit-target-independent-opt-pass-pipeline`](diagrams/06-class/puml/135-jit-target-independent-opt-pass-pipeline.puml) ([PNG](diagrams/06-class/rendered/135-jit-target-independent-opt-pass-pipeline.png)) | `crates/synop-nn/src/jit/passes.rs` | 9 | ✅ 완료 |
| **136** | [`136-jit-7layer-guard-cache-arcswap-and-consensus`](diagrams/06-class/puml/136-jit-7layer-guard-cache-arcswap-and-consensus.puml) ([PNG](diagrams/06-class/rendered/136-jit-7layer-guard-cache-arcswap-and-consensus.png)) | `crates/synop-nn/src/jit/guard_cache.rs` | 10 | ✅ 완료 |
| **137** | [`137-jit-loop-ir-layout-freeze-roofline-and-schedule`](diagrams/06-class/puml/137-jit-loop-ir-layout-freeze-roofline-and-schedule.puml) ([PNG](diagrams/06-class/rendered/137-jit-loop-ir-layout-freeze-roofline-and-schedule.png)) | `crates/synop-nn/src/jit/loop_schedule.rs` | 10 | ✅ 완료 |
| **138** | [`138-jit-target-backend-codegen-emitters`](diagrams/06-class/puml/138-jit-target-backend-codegen-emitters.puml) ([PNG](diagrams/06-class/rendered/138-jit-target-backend-codegen-emitters.png)) | `crates/synop-nn/src/jit/codegen.rs` | 11 | ✅ 완료 |
| **139** | [`139-jit-static-binary-launcher-and-inmemory-jit`](diagrams/06-class/puml/139-jit-static-binary-launcher-and-inmemory-jit.puml) ([PNG](diagrams/06-class/rendered/139-jit-static-binary-launcher-and-inmemory-jit.png)) | `crates/synop-nn/src/jit/launcher_and_jit.rs` | 9 | ✅ 완료 |
| **140** | [`140-jit-standalone-aot-emitter-and-model-runtime`](diagrams/06-class/puml/140-jit-standalone-aot-emitter-and-model-runtime.puml) ([PNG](diagrams/06-class/rendered/140-jit-standalone-aot-emitter-and-model-runtime.png)) | `crates/synop-nn/src/jit/aot_runtime.rs` | 10 | ✅ 완료 |
| **141** | [`141-jit-zero-cost-probe-extension-slot-and-weaver`](diagrams/06-class/puml/141-jit-zero-cost-probe-extension-slot-and-weaver.puml) ([PNG](diagrams/06-class/rendered/141-jit-zero-cost-probe-extension-slot-and-weaver.png)) | `crates/synop-nn/src/jit/probe_weaving.rs` | 9 | ✅ 완료 |

### Part 8 — L3b `synop-inspect` (`142`–`154`, 13장)

| # | 다이어그램 슬러그 | 소스 모듈 경로 | 타입 | 상태 |
| :---: | :--- | :--- | :---: | :---: |
| **142** | `142-inspect-session-registry` | `crates/synop-inspect/src/session/registry.rs` | 11 | 예정 |
| **143** | `143-inspect-session-plan-and-interventions` | `crates/synop-inspect/src/session/plan_and_interventions.rs` | 11 | 예정 |
| **144** | `144-inspect-session-fsm-and-online` | `crates/synop-inspect/src/session/fsm_and_online.rs` | 8 | 예정 |
| **145** | `145-inspect-session-async-offload` | `crates/synop-inspect/src/session/async_offload.rs` | 7 | 예정 |
| **146** | `146-inspect-session-hw-telemetry` | `crates/synop-inspect/src/session/hw_telemetry.rs` | 10 | 예정 |
| **147** | `147-inspect-session-unwind` | `crates/synop-inspect/src/session/unwind.rs` | 7 | 예정 |
| **148** | `148-inspect-session-reports` | `crates/synop-inspect/src/session/reports.rs` | 8 | 예정 |
| **149** | `149-inspect-param-geometry` | `crates/synop-inspect/src/param_grad/param_geometry.rs` | 10 | 예정 |
| **150** | `150-inspect-grad-dynamics` | `crates/synop-inspect/src/param_grad/grad_dynamics.rs` | 11 | 예정 |
| **151** | `151-inspect-ext-higher-order` | `crates/synop-inspect/src/ext/higher_order.rs` | 9 | 예정 |
| **152** | `152-inspect-ext-activation-and-quant` | `crates/synop-inspect/src/ext/activation_and_quant.rs` | 10 | 예정 |
| **153** | `153-inspect-ext-domain-forensics` | `crates/synop-inspect/src/ext/domain_forensics.rs` | 8 | 예정 |
| **154** | `154-inspect-ext-plugins` | `crates/synop-inspect/src/ext/plugins.rs` | 10 | 예정 |

### Part 9 — L4 `synop-model` · L5 `synop-serve` · L6 `synop-framework` · `synop` Facade (`155`–`186`, 32장)

| # | 다이어그램 슬러그 | 소스 모듈 경로 | 타입 | 상태 |
| :---: | :--- | :--- | :---: | :---: |
| **155** | `155-model-topology` | `crates/synop-model/src/topology.rs` | 11 | 예정 |
| **156** | `156-model-weights` | `crates/synop-model/src/weights.rs` | 7 | 예정 |
| **157** | `157-model-state` | `crates/synop-model/src/state.rs` | 9 | 예정 |
| **158** | `158-model-precision` | `crates/synop-model/src/precision.rs` | 8 | 예정 |
| **159** | `159-model-adapter` | `crates/synop-model/src/adapter.rs` | 8 | 예정 |
| **160** | `160-model-modality` | `crates/synop-model/src/modality.rs` | 10 | 예정 |
| **161** | `161-serve-core-sched` | `crates/synop-serve/src/core/sched.rs` | 11 | 예정 |
| **162** | `162-serve-core-kv` | `crates/synop-serve/src/core/kv.rs` | 10 | 예정 |
| **163** | `163-serve-core-prefix-radix` | `crates/synop-serve/src/core/prefix_radix.rs` | 6 | 예정 |
| **164** | `164-serve-core-state-and-online` | `crates/synop-serve/src/core/state_and_online.rs` | 7 | 예정 |
| **165** | `165-serve-core-decode` | `crates/synop-serve/src/core/decode.rs` | 9 | 예정 |
| **166** | `166-serve-exec-disagg` | `crates/synop-serve/src/exec/disagg.rs` | 11 | 예정 |
| **167** | `167-serve-exec-spec-and-lora` | `crates/synop-serve/src/exec/spec_and_lora.rs` | 7 | 예정 |
| **168** | `168-serve-exec-telemetry` | `crates/synop-serve/src/exec/telemetry.rs` | 6 | 예정 |
| **169** | `169-serve-exec-gov-and-transport` | `crates/synop-serve/src/exec/gov_and_transport.rs` | 8 | 예정 |
| **170** | `170-fw-control-plane` | `crates/synop-framework/src/control/plane.rs` | 8 | 예정 |
| **171** | `171-fw-control-actions` | `crates/synop-framework/src/control/actions.rs` | 7 | 예정 |
| **172** | `172-fw-control-policy-guards` | `crates/synop-framework/src/control/policy_guards.rs` | 10 | 예정 |
| **173** | `173-fw-control-tx-and-audit` | `crates/synop-framework/src/control/tx_and_audit.rs` | 9 | 예정 |
| **174** | `174-fw-control-ckpt-core` | `crates/synop-framework/src/control/ckpt_core.rs` | 11 | 예정 |
| **175** | `175-fw-control-ckpt-reshard` | `crates/synop-framework/src/control/ckpt_reshard.rs` | 7 | 예정 |
| **176** | `176-fw-workflows-orch` | `crates/synop-framework/src/workflows/orch.rs` | 9 | 예정 |
| **177** | `177-fw-workflows-opt-core` | `crates/synop-framework/src/workflows/opt_core.rs` | 9 | 예정 |
| **178** | `178-fw-workflows-opt-impls` | `crates/synop-framework/src/workflows/opt_impls.rs` | 7 | 예정 |
| **179** | `179-fw-workflows-lr-sched` | `crates/synop-framework/src/workflows/lr_sched.rs` | 8 | 예정 |
| **180** | `180-fw-workflows-data` | `crates/synop-framework/src/workflows/data.rs` | 11 | 예정 |
| **181** | `181-fw-workflows-train-and-gov` | `crates/synop-framework/src/workflows/train_and_gov.rs` | 10 | 예정 |
| **182** | `182-fw-workflows-rl` | `crates/synop-framework/src/workflows/rl.rs` | 7 | 예정 |
| **183** | `183-fw-workflows-bio-and-diff` | `crates/synop-framework/src/workflows/bio_and_diff.rs` | 8 | 예정 |
| **184** | `184-fw-workflows-elastic` | `crates/synop-framework/src/workflows/elastic.rs` | 8 | 예정 |
| **185** | `185-synop-facade-runtime` | `crates/synop/src/runtime.rs` | 7 | 예정 |
| **186** | `186-synop-feature-lattice` | `crates/synop/src/features.rs` | 7 | 예정 |

### Part 10 — Interop-1 `synop-translate` & Interop-2 `synop-ffi` + 4-Language Bindings (`187`–`206`, 20장)

| # | 다이어그램 슬러그 | 소스 모듈 경로 | 타입 | 상태 |
| :---: | :--- | :--- | :---: | :---: |
| **187** | `187-translate-dialect-core` | `crates/synop-translate/src/dialect/core.rs` | 8 | 예정 |
| **188** | `188-translate-dialect-torch-hlo-onnx` | `crates/synop-translate/src/dialect/{torch_aten_fx,stablehlo,onnx}.rs` | 9 | 예정 |
| **189** | `189-translate-dialect-domains` | `crates/synop-translate/src/dialect/domains/*.rs` | 8 | 예정 |
| **190** | `190-translate-upgrade-and-verify` | `crates/synop-translate/src/{upgrade,verify}.rs` | 9 | 예정 |
| **191** | `191-translate-weights` | `crates/synop-translate/src/weights/*.rs` | 10 | 예정 |
| **192** | `192-translate-dlpack` | `crates/synop-translate/src/dlpack/*.rs` | 10 | 예정 |
| **193** | `193-ffi-core-abi-types` | `crates/synop-ffi/src/abi_types.rs` | 11 | 예정 |
| **194** | `194-ffi-core-firewall-handles` | `crates/synop-ffi/src/{firewall,handles,export_audit}.rs` | 9 | 예정 |
| **195** | `195-ffi-core-edel` | `crates/synop-ffi/src/{edel,arrow_bridge}.rs` | 9 | 예정 |
| **196** | `196-ffi-core-ir-and-plugins` | `crates/synop-ffi/src/{ir_builder,jit_export,plugin_registry,framework_ext}.rs` | 9 | 예정 |
| **197** | `197-ffi-core-aot-facade` | `crates/synop-ffi/src/aot_facade.rs` | 8 | 예정 |
| **198** | `198-binding-py-core-pep703` | `bindings/synop-py/src/{lib,singletons,tensor,context_guard,error}.rs` | 9 | 예정 |
| **199** | `199-binding-py-jit-zerocopy` | `bindings/synop-py/{src/{tracer,dlpack_port,buffer_pin,arrow_port}.rs,python/synop/jit/ast_rewriter.py}` | 8 | 예정 |
| **200** | `200-binding-java-ffm-linker` | `bindings/synop-java/src/main/java/io/synop/ffm/*.java` | 8 | 예정 |
| **201** | `201-binding-java-memory-reflection` | `bindings/synop-java/src/main/java/io/synop/{memory,model,ir,jni}/*.java` | 8 | 예정 |
| **202** | `202-binding-cpp-c99-and-raii` | `bindings/synop-cpp/include/{synop.h,synop.hpp}` | 8 | 예정 |
| **203** | `203-binding-cpp-expr-invoker-llvm` | `bindings/synop-cpp/include/synop/{expr,invoker,llvm_bridge}.hpp` | 7 | 예정 |
| **204** | `204-binding-node-napi-memory` | `bindings/synop-node/src/*.rs` | 7 | 예정 |
| **205** | `205-binding-node-ts-builder` | `bindings/synop-node/{ts/*.ts,swc-plugin/*.rs}` | 7 | 예정 |
| **206** | `206-binding-web-wasm-webgpu` | `bindings/synop-web/{src/*.rs,ts/*.ts}` | 8 | 예정 |

---

## 4. 기존 레거시 2종 → 206종 원자 클래스 승계 맵

| 기존 레거시 파일 (`diagrams/06-class/puml/`) | 승계·분해 대상 (`06-class` 신규 번호) |
| :--- | :--- |
| `01-dtype-and-quantization.puml` *(✅ 승계 완료·제거됨)* | **Part 1 `001`–`009`** (`synop-dtype` 9종 · 81타입: 8B 5-variant `StorageFormat`, 25종 `ScalarDType`, 9종 FP8+SWAR, 32× `BitPacked1`+`SurrogateEvaluator`, 17종 `QuantScheme`+`BlockAlignmentGuard`, 무-`E0793` GGUF/OCP MX/NVFP4/Weight-Only 코덱)로 정식 교체 완료 |
| [02-inspect-platform-class.puml](diagrams/06-class/puml/02-inspect-platform-class.puml) | **Part 8 `142`–`154`** (`synop-inspect` 13종: Rust `AnalyzerPlugin` vs 56B `#[repr(C)] AnalyzerPluginVTable` 분리, `ActiveProbeSignature`, `GradSyncStage`, per-`PathId` `08::RematCostProfile`, `AllocTagRecord`)로 승격 교체 예정 |

---

## 5. 완료된 원자 클래스 엔지니어링 상세 (§5.1 ~)

### §5.1 Part 1 — Foundation & 4-Language Codegen (`001`–`036`, 36장 · 305타입 — ✅ 100% Complete)
- **`crates/synop-dtype` (`001`–`009`, 9장 · 81타입, `#![no_std]`, 외부 의존성 0, `libm` 0)**:
  - **8B `StorageFormat`(5-variant)**(`Dense(ScalarDType)` · `BlockQuantized(QuantScheme)` · `PackedSubByte(CompactFloatSpec)` · `BitPacked1` · `CustomFloat(CompactFloatSpec)`), 25종 `ScalarDType`(`U16` 포함, `0=INVALID`, `F8E4M3FN=32`), 32-bit 무손실 `CompactFloatSpec`(`4+6+12+4+6=32b`), 10속성 순수 정수 `FloatSpec` & `GenericSoftFloatEngine`(`qNaN=0x7FC0_0000`, `round_to_odd`), `Philox4x32_10`, `ScalarCodec`↔`ComplexScalar`(Zero-Copy `align(4)`/`align(8)`), 9종 FP8(`swar_has_nan_u64` + FNUZ `0x00`/`0x80` `Neg` 가드 + `E8M0FNU` `TiesAway`), 32× `BitPacked1` + 0-`libm` `SurrogateEvaluator`, 17종 `QuantScheme` + 4-variant `ScaleStorageMode` + `G1-Q1 BlockAlignmentGuard`, 무-`E0793` `[u8; N]` GGUF 7종, OCP MX/NVFP4/`PackedSubByte`, Fallible `QuantCodecPair` + `Nf4`/`Awq`/`Gptq`/`BitNet158`(`0x55` zero)를 완결하였다.
- **`crates/synop-opschema` (`010`–`027`, 18장 · 153타입, `#![no_std]`, 유일 의존 `synop-dtype`)**:
  - 정확 `64B align(64)` `OpDescriptor`, 14×256 16진수 `OpCode(u32)` 대역(`0x0001..=0x0DFF`, `OOT_BASE=0x8000`), `CoreOpTableView::pin_core_op_table()`, ARM64 TBI/MTE 안전 8B `SymDim`, `NonZeroU32` 핸들(`ShardingSpecId`/`PathId`/`AliasGroupId`) 및 공용 `RegionId`, `OpMeta`/`SymDimResolver` DIP, 피연산자별 `fp32_coord_operand_mask: u16`을 내장한 12B `FiveAxisNumericPolicy`, Rust↔C99 1:1 32B `ExecutionContext`(`scope_id`+`max_workspace_mib`), 88B `DeviceCapabilitiesSummary`, 6개 핵심 SSA 도메인(`014`–`019`)과 8개 `ADR-018`/`ADR-019` 도메인(`020`–`027`, `DegreeDispatchHint` 정식 enum, `[Option<NonZeroU32>; 4]`, non-`repr(C)` `Option<T>` 속성)을 완결하였다.
- **`crates/synop-opschema-macros` & `xtask/src/codegen/` (`028`–`036`, 9장 · 71타입)**:
  - 무상태 증분 안전 `define_opset!` 파서·검증기(`OpCodeRangePolicy`·`FlagCoherenceRule`·`SsaPurityRule`·`AbiStabilityRule`)·이미터(`E0084` 안전 `OpCodeEnumEmitter` + 전수 `SCHEMA_AST_RECORDS`)와 단일 AST 4-언어 + WASM 코드젠(`include/synop.{h,hpp}`, LP64+LLP64 이중 `clang -std=c99 -pedantic`, 무-raw-C99-`enum`, `≤512` 3-OS Export Map, `-fno-rtti -fno-exceptions` 8B C++20, PEP 703 `gil_used=false` Python, JDK 22 Panama FFM, Node-API v9 `napi-rs` + `ops-core` 전용 `@synop-rs/synop-web`)을 완결하였다.

### §5.2 Part 2 — L0 HAL Part 1: 3-OS PAL & 1st-Class Parallel CPU (`037`–`050`, 14장 · 131타입 — ✅ 100% Complete)
- **`crates/synop-hal/src/pal/` (`037`–`042`, 6장 · 59타입, `GATE-02` 외부 `#[cfg(target_os)]` 0줄)**:
  - 단일 OS 셀렉터 `pub type OsPal = LinuxPal | WindowsPal | MacOsPal` 아래 6개 서브-트레이트(`PalSyncBackend`[+`ThreadMeta`] · `PalTopologyBackend` · `PalMemoryBackend` · `PalLoaderBackend` · `PalIpcBackend` · `PalSystemBackend`[+`AtomicFs`])와 24B `Copy` `PalError`를 고정하였다.
  - `CacheLinePadded<T>`는 `[<OsPal as PalMemoryBackend>::OsCacheLineAlign; 0]` 제로-길이 배열로 0-`#[cfg]` Apple Silicon 128B / Linux·Windows 64B 정렬과 `const fn new`를 동시 달성하며, `CACHE_LINE_BYTES` 재수출 및 `AlignedMemoryBlock.tail_pad_bytes`(64B SIMD 가드) 단일 소유, 엄격 1-shot W^X `JitWxRegion`(32B) + `!Send+!Sync` `JitWriteGuard`(24B), 136B `Copy` 1,024코어 `AffinityMask`, `OnceLock` 불변 `PalEnvReader`, TOCTOU 차단 `DriverProbeResult`, ZIP-Slip/UNC/symlink 방어 `PathNormalizer`, macOS bit-63 Mach 포트 태깅 8B `OsHandle` · `LocalSecureIpc` · Windows 64-핸들 `AsyncWaitSet`, `CCRandomGenerateBytes` `Csprng` · 락프리 `ForkGuard` · `rfind(')')` `ProcessInspector` · 64 KiB `SigAltStack` · 명시적 full/data `AtomicFs`를 완결하였다.
- **`crates/synop-hal/src/cpu/` (`043`–`050`, 8장 · 72타입, `GATE-03` OpenMP/전역 `rayon`/정적 `libnuma`/FFTW/MKL/CUB/Thrust 0건)**:
  - Dyn-compatible `CpuDevice`(`HardwareDevice` 0 `E0191`) + 3-파티션 `CorePartition::{Inference, Inspect, Io}` + `Option<AffinityMask>`(`< 3`-코어 QoS 폴백) + Drop-Safe `CpuBuffer`(`PerStreamDeferredQueue<DeferredCpuBuf>` 연계)를 고정하였다.
  - `IsolatedWorkStealingPool` + 64B SBO `PoolTask`(락 외부 `run`/`drop`) + Miri/TSan 무경합 `[AtomicU64; 8]` 에폭 `ChaseLevRing` + 3-상태 `SyncBarrier`(`Active→Waking→Released` + Dekker `SeqCst` + `wake_phase_done` + `Drop::wait()`) + 50μs 어댑티브 `WorkerParker` + 1-워커 파티션 데드락 방지 콜드패스 continuation 내장 `CpuEventTimeline` + Vyukov MPSC `CpuStreamQueue`를 완결하였다.
  - 32-클래스 `NumaSlabPool` · 2 MiB THP 병렬 `FirstTouchInitializer` · `WorkerScratchArena`/`ArenaLease<'a>`, 다운그레이드 전용 `IsaCapabilityProbe` · 전체 64-bit `FPCR`/`MXCSR` `DenormalGuard` · `&'static SimdKernelVTable` · 안정 Rust `asm!` `VlaSveRvvBackend`, 5-루프 `BlisGemmEngine` · L2 `B_pack` 온더플라이 `FusedDequantPacker`(0B `O(K·N)` 중간 버퍼) · 128B `OnlineSoftmaxTileState` 2D `CpuTiledAttention2D`(0 `O(S²)`), 그리고 7개 1급 도메인 커널(`CpuStockhamFftEngine` · `CpuSpikeMatMulKernel` · `CpuGraphSpmmKernel` · `CpuDeformableKernel` · `CpuScanSortKernel` · `CpuTemporalScanKernel` · `CpuRaggedEmbedKernel`)을 완결하였다.

### §5.3 Part 3 — L0 HAL Part 2: Core, Sync, Registry, 7 Independent Drivers & Collective (`051`–`071`, 21장 · 200타입 — ✅ 100% Complete, L0 `synop-hal` 100% 완결)
- **`crates/synop-hal/src/{core, sync, registry}/` (`051`–`056`, 6장 · 57타입, `0 E0191`, `0 #[cfg(target_os)]`)**:
  - 정확 `24B` 0-패딩 `HalEventToken`(`slot_gen|slot_idx`) · `24B` `StreamKey` · `DeviceCapabilitiesTable`(88B `DeviceCapabilitiesSummary` 내장) · `HalError`(`TransportAborted{peer_id:u32}`), 4종 dyn-compatible 코어 트레이트(`HardwareDevice`[13 코어 + 10 선택 `*Capability`/`StreamMemOrderBackend` 훅, `DeviceExtensionSet` 10비트 동기화] · `DeviceBuffer`/`DeviceBufRef`/`DeviceBufMut` · `ExecutionStream` · `CompiledKernel`), 이중 ABA 방어 `EventPool<S>`(`Arc<Slot>` 콜백 네이티브 지원) · 락 밖 회수 `PerStreamDeferredQueue<T>` · 32B 락프리 `AutoStreamUseSlot`을 완결하였다.
  - `DeviceRegistry`(`OnceLock` 이기종 동시 공존) · `VersionedDriverLoader`(RFC 1857 최후 필드) · `VmmCapability`(VMM + P2P + 5종 선택 멀티캐스트 훅) · `GraphCaptureCapability` + 컴파일 타임 `rustc` LIFO 2× RAII 롤백(`GraphCaptureGuard<'dev>` → `GraphPoolGuard<'cap>` 클로저 DIP) · `UmaZeroCopyCapability`(4-티어) 및 6종 도메인 서비스 트레이트(`BlasCapability` · `FftCapability` · `SdpaCapability` · `SparseGraphCapability` · `ScanSortCapability` · `DomainKernelCapability`)를 완결하였다.
- **`crates/synop-hal/src/accel/` (`057`–`064`, 8장 · 77타입, `GATE-02`/`GATE-03` 무정적 벤더 SDK 링크)**:
  - **CUDA (`057`–`058`)**: `cuGetProcAddress_v2` ABI 핀닝 + `_lib` LAST, 1-사이클 TLS `(ctx, fork_epoch)` `CudaPrimaryContext`, Hopper `tma_entry`/`non_tma_fallback` 이중 엔트리, `CudaVmmService`(MNNVL 64B + 멀티캐스트), `CudaGraphService`(`GraphExecInstance`), `(dev,stream)` 바운드 32 MiB 슬랩 + 정수 LRU `CublasLtHandlePool`/`CudaBlasService`(`ScaledBlas v2` NVFP4/MXFP8), 동적 `CufftApiVTable`/`CudaFftService`, `CudaGreenContextCarveout`을 완결하였다.
  - **ROCm (`059`) & Metal (`060`)**: 1-사이클 TLS `HipDeviceContext`(CDNA3 FNUZ/CDNA4 OCP), `RocmVmmService`/`RocmGraphService`/`RocmBlasService`, 그리고 `build.rs` `OUT_DIR` 스텁 기반 0-`#[cfg]` `MetalFrameworkBridge` · `commitAndContinue(16)`/`CB<=32` `MetalCommandQueue` · 순수 Rust `Arc` SSOT `MetalBuffer`(`raw_mtl_buffer` 선행 해제) · 3단 AOT `Metallib3TierCache` · `MetalMpsGraphService`를 완결하였다.
  - **Vulkan (`061`) · TPU (`062`) · NPU (`063`) · OOT Neuromorphic (`064`)**: 1:1 `VkInstance` + Vulkan 1.2+ `VulkanTimelineSemaphore`(0 `vkDeviceWaitIdle`), `PjrtCApiVTable` + `EventPool<Arc<PjrtEventSlot>>`(`catch_unwind` + `PalAsyncWaitHandle` 0 폴링), DirectML/Apple ANE/인라인 OpenVINO 동적 `NpuDevice`, 그리고 `ExplicitAbsPathOnly` 엄격 검증 160B `OotPluginAbiHeader` · 184B+8B `OotPluginApiVTable` · 16B `NeuromorphicEventPacket`(`BitPackedWord` CTZ 브리지)을 완결하였다.
- **`crates/synop-hal/src/coll/` (`065`–`071`, 7장 · 66타입, `0 api_mutex_`, `0 OpenSSL`, 단방향 DIP)**:
  - `CollectiveDriver`(구체 `Option<&SymmetricMemoryService>`/`Option<&RdmaTransport>` 직접 노출, `018::ReduceCommOp`) · 선형 `CollectiveAsyncToken`, 정확 `88B align(8)` `CollectiveFlightRecord`(`peer_rank_valid: u8`, `11×AtomicU64` Miri/TSan 시클락 링) · 60b FFI 핀 `CollectiveHandleLease` · 0.0ms `SwarNanScanner`, 0-`api_mutex_` `NcclCollectiveDriver`(`blocking=false`, ~5ns `RwLock<Arc>` 스왑) · `PjrtIciDriver` · 순수 Rust `GlooCollectiveDriver`(`SingleRankNoop` 0-소켓 패스트패스)를 완결하였다.
  - 64B `SymmetricRegionLayout`(`data_offset>=128`) · 128B `SystemScopeSignalPad` · 4단계 `MulticastSetupStage` `SymmetricMemoryService`, `051→070→052→057/059` 비순환 `StreamMemOrderBackend` 5메서드 DIP · 96B `RdmaAccessGrant`(와이어 `ttl_ns` → 수신 시 로컬 단조 `expiry_ns` NTP 스큐 면역) · `TransportAborted` 0B 리스 회수 · `RdmaCompletionChannel::drop` `ibv_ack_cq_events` 선행 플러시, 그리고 순수 Rust `rustls` TLS 1.3 mTLS · 키 제로화 · O(1) CAS `TcpRustlsRendezvousStore`를 완결하였다.

### §5.4 Part 4 — L1 `synop-compute` (`072`–`091`, 20장 · 192타입 — ✅ 100% Complete, L1 `synop-compute` 100% 완결)
- **`crates/synop-compute/src/{op_registry, graph}/` (`072`–`080`, 9장 · 86타입, `GATE-01/02/03`, 0 `.init_array`, 0 TLS 핫패스)**:
  - `op_registry.rs`(`072`): 명시 `synop_runtime_init()`(`OnceLock<RuntimeInitStamp(32B)>`), Tier-1 `.rodata CoreOpTableView`(0 락) + Tier-2 `ArcSwap<ExtOpRegistry>` RCU, `ExplicitAbsPathOnly` `OotOpPluginEntry`(`_lib` 최후 필드 RFC 1857) 및 `056::ServiceFallbackReason` 하드 정책 위반 차단을 고정하였다.
  - `graph/{dag, prng, sparse_layout}`(`073`–`075`): 정준 `GraphNodeId`/`GraphEdgeId`(4B) · `128B align(64)` `GraphNode`(인라인 32B `ExecutionContext`) · `LazyDagArena` · `GraphProcessor`(단일 `CompileContext<'_>` 스냅샷), `ADR-002` 무상태 Philox(`PrngKeyHandle(24B)` · 32× `BitPacked1`/시드-온리 `DropoutMaskPlan(56B)` · `PrngEpochGuard`), 그리고 7종 `#[repr(C)]` 비정형/Ragged 레이아웃(`192B CsrCscDualView` · `128B DegreeBucketPartition` · `128B BlockSparseMaskBcsr` · `160B SparseVoxelHashTable` · `96B RaggedLayoutMeta` Q3 16B 정렬 · `128B HaloExchangeIndex` · `EventStreamAer`)을 완결하였다.
  - `graph/{geometry, fusion, inplace_planner, indexing_abi, program_cache}`(`076`–`080`): G1-Q1 `BlockAlignmentGuard` `SliceAlgebra` + `DimCollapsePass`(`NC11` 보존), `OpFlags`·`DeviceCapabilitiesSummary(88B)` 분석 루프라인 `FusionPassPipeline`(GNN `gSDDMM+gSpMM` 0-`[|E|,d]` · Deformable 0-`im2col` · `FP32_COORD_REQUIRED`), 10-게이트 `InplaceProver`(`TooHard → SafeCopy`) + 2D `StripPackingAllocator`(`WorkspacePlan`), `u128 abs()` 32비트 증명 + `12B IntDividerU32` + `SplitUntil32Bit` + `128B align(16) KernelLaunchAbiHeader`(Vulkan 푸시 상수 직납) + `256B align(16)` 무-union `StridedArgDescriptor`, 그리고 `48B ProgramCacheKey` · `CompiledSchedule`(별칭 `ExecutableProgram`, `065::CollectiveGroupId(8B)` 선형 SSA 1:1 검증) · 샤드 LRU `ProgramCache`(`086::OomRecoveryHook` prio 16)를 완결하였다.
- **`crates/synop-compute/src/memory/` (`081`–`087`, 7장 · 66타입, 순수 리프 `086`, 0 `recursive_mutex`)**:
  - `oom_telemetry.rs`(`086`, 리프 SSOT): 동결 `CA-03` 9-variant `BufferRole(1B)` 정식 소유 · 2인자 `OomRecoveryHook` DIP(`GATE-01` 0 역참조) · 0-락 진입 4계층 비순환 락 DAG `OomPressureGuard` · 전 풀 공용 단일 `DeferredFreeDispatcher`(HoL-free + `PendingHostFrees`) · `48B MemoryTraceEvent` Vyukov 락프리 MPSC 링 · `96B MemoryTelemetrySnapshot` · `8B AllocTagId`를 고정하였다.
  - `buffer_table.rs`(`081`) · `slab_vmm.rs`(`082`) · `uma_paged.rs`(`083`): `BufferId(8B NonZeroU64)` · `128B` 4-슬롯 락프리 `AutoStreamUseTracker`(`≤4` 스트림 0-락 `Arc::try_unwrap` Drop) · EDEL `ExternalBufferBridge` · 단일 `48B StreamRouteOverride` 테이블, `67`-샤드 `segment_id % 67` ABBA-Free `DiscreteSlabVmmPool`(별칭 `DiscreteSlabBuddyPool`, 3단계 락 외부 VMM 트림), 4-티어 `UmaPoolManager`(별칭 `UmaZeroCopyAllocator`) 및 단일 64비트 원자 `ref:24|dma_pin:24|gen:12|flags:4` 무-UAF `PagedBlockFreeStack`·`PagedBlockPool`(부팅 1회 RDMA MR)을 완결하였다.
  - `graph_pool.rs`(`084`) · `symmetric_pool.rs`(`085`) · `staging_stores.rs`(`087`): `081::BufferTable` 단일 라우트 + `055::GraphCaptureGuard`/`GraphPoolGuard<'cap>` 컴파일 타임 LIFO 2× RAII 0B-누수 롤백 `GraphPrivatePoolManager`, OOM 완전 면제(`use_on_oom=false`, `no_split=true`) + 16-채널 `SignalChannelAllocator` `SymmetricSlabPool`, 그리고 `INV-5` 순수 DMA `K=3` `PinnedStagingRing`(`FutexWord` 유휴 0%) + 노드 로컬 3계층 `HostTieredStore`(HBM↔Host↔64b NVMe `MappedFile`, `OomRecoveryHook` prio 64)를 완결하였다.
- **`crates/synop-compute/src/mesh/` (`088`–`091`, 4장 · 40타입, `CA-08` · `AffineExactlyOnce` · `Cap-K=2`)**:
  - `152B` 무-힙 전단사 `CuteLayout`(비연속 슬라이싱 닫힘) + 단일 축 원자 재구성 `CommRegistry`(`088`), 직교 `Placement::StridedShard(SymDim)` + `20B ShardOrder` + 무상태 Dijkstra `ShardingPropagator`(Case 8/10/11 무음 오염 차단) + L6 읽기 전용 `LocalShapeProjection`(`ChunkBounds`) (`089`), 정적·동적 $\text{use\_count}\equiv 1$ `LinearTokenTracker` + `CollectiveSsaRuntime` + `027` 3계층 `HybridEmbeddingShardingPlan`/`AllToAllSplitSpec`(Q3 16B 정렬) (`090`), 그리고 동결 `CA-08` 7-variant `StreamRole` + `PartitionId` 상위 플래그 SM Carveout 전달 + `64B` `zero_resize=true` `ArenaSlotBinding` + `PrefetchCreditGate(Cap-K=2)` 핑퐁 `FsdpFixedArena` + 동일 스트림 이벤트 소거 `MultiStreamDispatcher`(`091`)를 완결하였다.

### §5.5 Part 5 — L2 `synop-tensor` (`092`–`105`, 14장 · 129타입 — ✅ 100% Complete, Compute Core 100% 완결)
- **`crates/synop-tensor/src/{core, exec, factories, view}.rs` (`092`–`095`, 4장 · 36타입, `GATE-01/07`, `INV-3`, `synop-compute::hal` 재수출로 3-직접의존 엄수)**:
  - `core.rs`(`092`, 리프 SSOT): `LayoutFlags(1B, bit4=CONJUGATE, bit5=NEGATED)` · `80B union ShapeStridesStorage` · 정확 `88B #[repr(C)] InlineShapeStrides` · 정확 `120B <= 128B #[repr(C)] TensorMeta`(L3a Autograd/`PathId`/`PyObjectSlot`/`SymDim` **0B**) · 박싱 `QuantLayoutDescriptor`(논리 `(M, K)` + `Option<TensorStorageRef>` 스케일) · `OnceLock<BufferHandle>` 지연 실체화 `TensorInner` · `8B cow_clone` `Tensor` 및 평탄 `TensorError`(`093`–`105` 로컬 `From`)를 고정하였다.
  - `exec.rs`(`093`) · `factories.rs`(`094`) · `view.rs`(`095`): `TensorExecutor` · `64B EvalReceipt` · `TransferTicket` · 순수 Rust `24B Copy CastPolicy`(비-`repr(C)` `002::RoundingMode` 정합) · `ShardedTensorView` · 0-TLS `!Send+!Sync ExecutionContextGuard`, 25-dtype `HostScalarElement` · 0-전역상태 `StatelessRngFactory` · `EDEL`+64b `MappedFile` `ZeroCopyHostImporter`, 그리고 0-복사 `ViewEngine` · `G1-Q1 BlockAlignmentGuard` `QuantViewGuard` · `ContiguousGuard`(`NC11` · SDPA `0→i64::MAX` · GQA 무복사)를 완결하였다.
- **`crates/synop-tensor/src/{indexing, ops/elementwise, ops/reduce_scan}.rs` (`096`–`098`, 3장 · 27타입, 0 무음 호스트 동기화, 0 CUB/Thrust)**:
  - `indexing.rs`(`096`): `IndexSpec` · `DataDepIndexResult`(`073::DataDepShapeGuard` + `EvalBarrierReason::DataDepShape` 강제) · `TensorIndexingOps` · 3DGS `DeviceResidentTileBins`를 고정하였다.
  - `ops/elementwise.rs`(`097`) · `ops/reduce_scan.rs`(`098`): `ElementwiseOps` · `BitPackedOps`(`005` tail_mask 패딩 0-클리어) · `QuantizeOps`(`009::QuantCodecPair` 대칭 스케일) · `ActivationOps`, `128B ReducePlan` · 온라인 FP32 `ReduceScanOps` · 순수 Rust 0-CUB `ScanSortOps`/`ScanSortResult` · 0-NN 3-모드 `TemporalScanOps`를 완결하였다.
- **`crates/synop-tensor/src/{blas/dense, blas/scaled, linalg/exact}.rs` (`099`–`101`, 3장 · 27타입, Gate 0 DIP #1 `LinearOperator`, 0 정적 벤더 솔버 링크)**:
  - `blas/dense.rs`(`099`) · `blas/scaled.rs`(`100`): `DenseBlasOps`(`056::BlasCapability`) · `u128` 포화 DP `EinsumPathOptimizer` · `40B EinsumContractionStep`, 그리고 `017::ScalingType` 재수출 · 무음 FP32 역양자화 하드 차단 `ScaledBlasEngine` · Q3 16B 정렬 위트니스 `GroupedMm16BPreValidator`를 고정하였다.
  - `linalg/exact.rs`(`101`): Gate 0 §2.2 #1 `0 E0191` 행렬 비생성 DIP **`LinearOperator`**(`shape() -> (usize, usize)`, `matvec`/`rmatvec -> Result<Tensor, TensorError>`, 2D 기본 `matmat`/`rmatmat` 위임) · 0-스톨 디바이스 `I32` `AsyncLinalgInfo` · `>= 2^24` 포함 `+1 ULP` `LapackWorkspaceQuery(32B)` · `LinalgWorkspaceSlab`(`086::OomRecoveryHook` **prio 24**) · 동적 `cusolverDn`/`rocsolver` `ExactDecompositionEngine`(`_solver_libs` 최후 필드 RFC 1857) · `LinalgError`를 완결하였다.
- **`crates/synop-tensor/src/{linalg/spectral, sparse, equivariant, spectral}.rs` (`102`–`105`, 4장 · 39타입, `G1-Q3` 독립 L2 과학계산·그래프·등변·스펙트럴)**:
  - `linalg/spectral.rs`(`102`): `G1-Q3` 0-`synop-nn` `RandomizedSpectralEngine`(HMT SVD · Hutch++ · Lanczos/MP ESD) · `MatrixGeometryMetrics` · `SpectralSketchOp`를 고정하였다.
  - `sparse.rs`(`103`) · `equivariant.rs`(`104`) · `spectral.rs`(`105`): 0B 중복 이중 CSR/CSC `GraphTopology` · `SparseMatMulOps`(0-`[|E|,d]` `gSDDMM+gSpMM`) · `SparseVoxelGrid`/`VoxelRulebook` · `FP32_COORD_REQUIRED` `SpatialIndexOps`, `2B Irrep`(`Parity: i8`) · `.rodata` `41/729` `SparseCgTable` · 1차+2차 보존력 이중 역전파 `SegmentedTensorProduct` · FP32 `SphericalHarmonicsEngine`/`SphericalHarmonicsSpec`, 그리고 `48B FftPlanKey` · `SpectralPlanCache`(`086::OomRecoveryHook` **prio 32**, 통합 L1+L2 우선순위 사다리 `16→24→32→64`) · 하드 `F32↔C64`/`F64↔C128` `SpectralFftEngine` · `FnoSpectralTruncator` · `WirtingerGradSpec`를 완결하였다.

### §5.6 Part 6 — L3a `synop-nn::{state, module}` (`106`–`121`, 16장 · 166타입 — ✅ 100% Complete)
- **`crates/synop-nn/src/{module/{core, path_registry, hints_and_init}, state/slots}.rs` (`106`–`109`, 4장 · 43타입, 4종 `0 E0191` 트레이트, `GATE-01/02`, `INV-5`)**:
  - `module/core.rs`(`106`): 연관 타입 0개 구조 트레이트 **`Module`** + 단일 텐서 순전파 **`UnaryModule: Module`** 분리(`0 E0191` 동적 디스패치 · `Sequential`/`ResidualBlock`의 `Box<dyn UnaryModule>` 완결) · Gate 0 §2.2 #1 단방향 DIP **`ParamOverlayResolver`**(`resolve_param` ← L4 `AdapterBank`/`ParamTransform`) · `48B Parameter`(1회 CAS `bound_path_id`, 0B 훅 컨테이너, R6 STE·FP32 좌표 핀 가드) · 전 23개 상위 L1/L2 에러 `From` 통합 비순환 `NnError`를 고정하였다.
  - `module/path_registry.rs`(`107`) · `hints_and_init.rs`(`108`) · `state/slots.rs`(`109`): `011::PathId` 상위 2비트 4대역 분할(`0b00=NodePathId(ROOT=1)` · `0b01=ParamPathId` · `0b10=GradPathId` O(1) 비트 스왑 · `0b11=StateSlotId`) · 2단계 불변 `PathRegistry` · 무-정규식 `PathGlobMatcher` · O(1) `AliasGroupTable` · `120B ParamDescriptor`/`128B RuntimeBufferSlotDecl` 물리 격리, 정확 `128B Copy ForwardHints<'a>`(`ExecMode`+`013::ExecutionMode` 동시 수용, 0 TLS `autocast`, 0 전역 `sdpa_kernel`, `20B PrecisionScope` · `12B SdpaPolicy`) · `074` 도메인 분리 `StatelessParamInitializer`, 그리고 8-variant `StateSlotKind`(`AuxBuffer` 포함) · 순수 외부 `SpikingStateSlot`/`SsmRecurrentState`/`Fp8AmaxHistory`/`RunningNormStats`/`RopeCacheSlot` · 안전한 `Tensor` 보유 `PagedBlockMaskView`(0 `.item()` 동기화) · CoW `StateSlotMap`을 완결하였다.
- **`crates/synop-nn/src/module/{linear_and_embed, norm, activation_and_dropout, conv_and_pool}.rs` (`110`–`113`, 4장 · 42타입, 0 양자화 클래스 복제, 순수 함수형 상태)**:
  - `linear_and_embed.rs`(`110`): `HardwareSwizzleLayout` 은닉 `LogicalBlockQuantSpec` + 단일 `StorageFormat`-파라미터화 `Linear`(`resolve_effective_weight`/`forward_chunk` 공유) · 단일 패스 `DualAxisQuantizeOp` · `109::RopeLayout` `RotaryEmbedding` · `027`/`090` DLRM 3계층 `FusedRaggedEmbedding`을 고정하였다.
  - `norm.rs`(`111`) · `activation_and_dropout.rs`(`112`) · `conv_and_pool.rs`(`113`): `20B NormConfig` · 순수 함수형 `015::BatchNormPure`+Chan Welford `BatchNorm`/`SyncBatchNorm`(명시 `CollectiveGroupId`) · `QkNorm` · DiT `AdaLayerNormZero`, `014::ActivationAttrs` 1:1 `Activation`/`GatedMlp` · FP32 온라인 `Softmax`/`LogSoftmax` · 무상태 Philox `074::DropoutMaskPlan` 32× `BitPacked1`/시드-온리 드롭아웃 4종, 그리고 `72B ConvConfigNd` · `019::PadMode` 무중복 별칭 · SSM 연동 `Conv1d::forward_causal_stateful` · I64 argmax 풀링 · `0B UnfoldFoldOps`를 완결하였다.
- **`crates/synop-nn/src/module/{attention, moe, ssm_and_rnn, snn}.rs` (`114`–`117`, 4장 · 41타입, FlexAttention · Q3 MoE · 3-모드 SSM/RNN · 순수 함수형 SNN)**:
  - `attention.rs`(`114`) · `moe.rs`(`115`): `64B AttentionConfig`(MHA/GQA/MQA/DeepSeek MLA) · 1급 `011::RegionId` `FlexAttentionMod`(0 클로저 리플렉션) · `075` BCSR+Q전치+결정론적 `dq_write_order` `BlockMaskSpec` · 통합 자연로그(`ln`) F32 LSE `AttentionAuxOutput` · 0 L5 의존 `KvCacheInputView`, 그리고 `098::ScanSortOps` 0-CUB `DroplessTokenPermuter` · `090::AllToAllSplitSpec` 선형 SSA EP `TokenDispatcher` · `100::GroupedMm16BPreValidator` Q3 16B 사전 검증 `GroupedExpertFfn` · 순수 값 `MoeAuxLossTerms`를 완결하였다.
  - `ssm_and_rnn.rs`(`116`) · `snn.rs`(`117`): `48B SsmBlockConfig` · `0 E0191 SequenceRecurrence` · Mode 2 `128×64` `Mamba2SsdBlock`/`GatedDeltaNetBlock`/`Rwkv7Block`/`TttLayer` + Mode 1 Revolve `Lstm`/`Gru`/`RnnCell` + `BidirectionalWrapper<M>`, 그리고 `0 E0191 SpikingNeuron` · 순수 `&SpikingStateSlot`(0 `self.v`) · `023::SpikeResetMode` 무중복 재수출 `ResetMechanism` · Add-Only CTZ `SpikeLinear`/`SpikeConv2d` · `025` Revolve+Part 7 `128` `e-prop`/`OTTT` 훅 `SpikingSequenceUnroller<N>` · `20B RateLatencyEncoder`를 완결하였다.
- **`crates/synop-nn/src/module/{gnn_and_3d, deform_equivariant_spectral, losses/probabilistic, losses/metric_and_seq}.rs` (`118`–`121`, 4장 · 40타입, GNN/3D · 변형/등변/스펙트럴 · 전 손실군)**:
  - `gnn_and_3d.rs`(`118`) · `deform_equivariant_spectral.rs`(`119`): `0 E0191 MessagePassing`(0B `[|E|,d]` `gSDDMM+gSpMM` 퓨전) · `HeteroConv` 그룹화 SGMV · `103::VoxelRulebook` `implicit_sparse_gemm` · `FP32_COORD_REQUIRED` `PointNetSetAbstraction`, 그리고 `32B DeformConfig` Zero-`im2col` `DeformConv2d/3d`·`MsDeformAttn`(`offset_proj` `fp32_coord_pinned=true` 경로 분리) · `104` 41/729 `.rodata` CG 보존력 이중 역전파 `Equivariant*` 4종 · `16B SpectralFilterConfig` `F32↔C64`/`F64↔C128` `SpectralConvNd` · `HyenaLongConv`를 완결하였다.
  - `losses/{probabilistic, metric_and_seq}.rs`(`120`–`121`): 단일 소유 O(`B_chunk*V`) `ChunkedLinearCrossEntropy`(`110::Linear::{resolve_effective_weight, forward_chunk}` 공유, 0 `[B*S,V]` HBM) · `109::AuxBuffer` 비학습 가중치 격리 · 8종 `#[repr(C)] Copy` 손실(8B–32B, 0 암묵 패딩) · 선형 SSA `090::AllGather` `InfoNceContrastiveLoss` · 순수 Rust FP32 필수 `098::TemporalScanOps::dp_scan` `CtcLoss`/`RnnTLoss`(0 cuDNN/warp-transducer)를 완결하였다.

### §5.7 Part 7 — L3a `synop-nn::{autograd, jit}` (`122`–`141`, 20장 · 188타입 — ✅ 100% Complete, Full L3a `synop-nn` 100% 완결)
- **`crates/synop-nn/src/autograd/` (`122`–`130`, 9장 · 81타입, 4종 `0 E0191` 트레이트, `GATE-01/03`, `INV-4/5`)**:
  - `engine.rs`(`122`) · `tape.rs`(`123`) · `saved_and_leaf.rs`(`124`) · `forward_dual.rs`(`125`): `AutogradEngine` · 단조 TLS `GradMode(1B)` + `!Send+!Sync` RAII 가드 3종 · Gate 0 DIP #1 `0 E0191 TapeObserverSlot`(`active_probe_sig==0` 1-사이클 0.0% 바이패스) · 양방향 `From<NnError>` `AutogradError`, Hero **40B `TapeNode`**(0B `mutex_`/훅/버전) · 16B `TapeEdge`(4/CL) · O(1) `TopoPruner`(B5) · 2-패스 `ExecInfoTwoPass` · B6 무누수 재진입 · 힙 스택 `NonRecursiveTapeDropper`, 무버전 `16B SavedTensorPolicy` · 1회 소비 `SavedSlot::take()` 즉시 HBM 해제 · 0B HBM `112B SavedMetaHoist` · `8B LeafStealGuard`(`Arc==1`) · `0 E0191 CustomFunction` · `336B ScatterSliceAdjointSpec`, 그리고 락프리 불변 `DualTensor` · `12B ForwardDualGuard` · 1-패스 `DualViewMetaCheck` · `0 E0191 DiffOracle` · `HvpLinearOperator`(`impl 101::LinearOperator`) · `40B ChunkedVmapConfig` · `HigherOrderComposer`(구체 `Arc<131::SsaIrStore>`)를 고정하였다.
  - `adjoints.rs`(`126`) · `graph_ad.rs`(`127`) · `nonsmooth_and_bio.rs`(`128`) · `implicit_and_ode.rs`(`129`) · `remat.rs`(`130`): Eager/Graph 공용 `PrimitiveAdjointRegistry`/`0 E0191 PrimitiveAdjointRule` · `48B AdjointContext` · 대수적 `Redistribute`(`AG↔RS`/`AR↔Id`/`A2A↔A2A`) · 결정론적 CSC/Deform/SDPA, 3-`IrModuleId` `SplitVjpBundle`(`F`/`I: dX`/`W: dW`) + Gate 0 `SymExportManifest`(`verify_runtime_pairs`) + `SplitVjpSlabLease`(`F..W` GPU 펜스) + 0-템플릿 SSA `VmapBatchDimPass`, 통합 `NonSmoothDiffEngine`(QAT STE + 0-동기화 `Fp8AmaxHistory` · 0-`libm` SNN `SurrogateEvaluator` · $O(1)$ `LocalEligibilityTrace` `e-prop`/`OTTT`/`SLTT` · `48B NonSmoothGradReceipt`), `ImplicitDiffOp`(`impl 101::LinearOperator` GMRES/BiCGSTAB) + $O(1)$ 연속/Revolve `AdjointOdeOp` + 0-브레이크 $k$-차 `PinnDifferentialOps` + `64B ImplicitSolveDiagnostics`(하드 `F32|F64`), 그리고 `CA-06` DIP `RematCostProfile` 정본 소유 · `48B RematNodeCostEntry` · `8B RematAction` · 3단 Pure Rust 솔버(`FlatDinicMinCutSolver` `edge^1` · 무버그 `HirschbergKnapsackSolver` `C - best_split` · `BinomialRevolveScheduler`) · `PipelineActivationLiveness`(5-스칼라 FSDP2/HBM 예산 내장) · `086::OomRecoveryHook(prio=128)`을 완결하였다.
- **`crates/synop-nn/src/jit/` (`131`–`141`, 11장 · 107타입, 3종 `0 E0191` 트레이트, 완전 비순환 DAG `131→{133,141}→{132,134}→{135,137}→138→136→{139,140}`)**:
  - `ir.rs`(`131`) · `capture.rs`(`132`) · `sym_engine.rs`(`133`) · `alias_db.rs`(`134`): 구체 `&self RwLock` `SsaIrStore` · `56B IrNode` · `128B IrValueDesc` · `56B IrBlock`(Euler-tour O(1) 지배) · 3-모드 `ScanRegionSpec` · `IrModule` 도메인 중립 구조 연산 4종(`0` `141` 의존), `20B CapturePolicy`(8/64 한도) · 단일 TLS `TraceCaptureContext` · `!Send+!Sync ScopeMutationGuard`(64b `scope_id`) · `DirectIrImporter` · 64B `CompileContext` 1-shot `EvalBoundaryTrigger`, 0-SymPy 인스턴스 `PureRustSymEngine`(`impl 012::SymDimResolver`, 1급 `(N_b, E_b, H_l, W_l)` `DimPolicy`, `i128 AffineGcdSolver`, `UnbackedDominanceChecker` + `40B RuntimeAssertSpec`, `32B SymGuardExpr`), 그리고 반복 `TarjanSccSolver` · `24B WawHazardRecord` · `8B InplaceSafetyDecision`(`078::InplaceRejectReason` 직접 재수출 `TooHard→SafeCopy`) `PointsToAliasDb`를 고정하였다.
  - `passes.rs`(`135`) · `guard_cache.rs`(`136`) · `loop_schedule.rs`(`137`) · `codegen.rs`(`138`): `0 E0191 IrPass` + `013::CompileStance` 비순환 `PassContext` + `16B PassOutcome` + 5-패스 `OptPassPipeline`, `32B` BLAKE2b-256 7-Layer `GuardKey`(`141::ActiveProbeSignature` Layer 4) · `32B GuardInstruction` · 0B 힙 스택 `264B EvalScratch` · `ArcSwap` 락프리 `SymbolicGuardCache`(`086::OomRecoveryHook prio=40`, 통합 6단 사다리 `16→24→32→40→64→128`) · 2-bit `Min` `CrossRankGuardConsensus`, 인덱스-본체 분리 `LoopNestIr`(필수 `dim==0`) · `FlexibleLayoutResolver` · 비순환 `128B BackendCaps`(`target_arch_canonical[12]`) · `RooflineLoopCostModel` · `ScheduleIr`(`8-var ScheduleOp` + `40B StripPackSlotBinding`), 그리고 `12B TargetArchSpec`(`to_offline_backend_caps`) · `CodegenArtifact`(`FMT_WEBGPU_WGSL=11`) · `0 E0191 TargetCodegenBackend` · `044` 병렬 `CodegenDispatchRegistry` + 7-타깃 무정적-SDK 이미터(CPU/CUDA/ROCm/Metal/Vulkan/TPU/WebGPU)를 완결하였다.
  - `launcher_and_jit.rs`(`139`) · `aot_runtime.rs`(`140`) · `probe_weaving.rs`(`141`): `128B align(128) TmaDescriptor128` · `16B LaunchArgSlot` · RFC 1857 `KernelBinaryLease` · 스택 `[u64; K]` `StaticBinaryLauncher` · `044` `ParallelCompileScheduler` · `InMemoryJitCompiler`/`CompiledSplitVjpHandle`, Gate 0 §2.2 #2 정본 `AotModelRuntime`(RFC 1857 `_lib` 최후 필드 Drop · `128B` 이중 SHA-256 `AotSidecarManifest` · 3-상태 `ModelPoolSlotState` · 실패 동기화 `ModelPoolLease` · `WritePriorityRwLock<DualWeightBank>` 0.0ms 핫스왑 · 100% `SplitVjpBundle` AOT 패리티), 그리고 `8B ActiveProbeSignature`(`0==0.0%` 바이패스) · Gate 0 DIP #1 `0 E0191 ProbeExtensionSlot` · `24B ProbeAnchorTag`(`PROBE_TRANSPARENT`) · 단일 패스 `ProbeIrWeaver`/`ProbeStripper` · `WeaveReport::SKIPPED_ZERO_OVERHEAD`를 완결하였다.
