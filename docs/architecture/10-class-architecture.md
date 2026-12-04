# 10. Class Architecture Specification (10-Part · 206-View Implementation-Ready Rust/C99/4-Language Type Blueprint)

> **Status**: **3 / 206 Complete (`001`–`003` Done & Visually Verified · Part 1 Batch 2 `004`–`006` In Deep Review; Gate 0 Frozen)**
> **UML 위치**: Architecture (4) → Deployment (13) → Component (22) → Object (64, 100% Complete) → Sequence (62, 100% Complete) → **Class (206 Atomic Source-Module Views — `001`–`003` Complete)** → State/Activity (2)
> **Diagram Directory**: `diagrams/06-class/{puml,rendered}/`

---

## 1. UML 2.5 구현 수준 원자 클래스 다이어그램 설계 규율

객체 아키텍처([08-object-architecture.md](08-object-architecture.md), 64종)가 동결 시점의 인스턴스 메모리 레이아웃을, 시퀀스 아키텍처([09-sequence-architecture.md](09-sequence-architecture.md), 62종)가 시간축 상호작용 프로토콜을 확정했다면, 본 클래스 아키텍처 명세는 **실제 Rust 워크스페이스(`crates/*` 12개 + `synop-opschema-macros` + `synop` 퍼사드 + `bindings/*` 5개 + `xtask/`)로 1:1 직결되는 모든 `trait` · `struct` · `enum` · `Error` · `#[repr(C)]` C99 ABI · 4-언어 바인딩 타입**을 총 **10개 파트 · 206종 · 1,870개 구체 타입**으로 완결한다.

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
| **Part 1** | Foundation (`synop-dtype` · `synop-opschema` · `macros` · `xtask`) | `001`–`036` | 36 | 303 | `3/36` 완료 (`001`–`003`) · Batch 2 (`004`–`006`) 검토 중 |
| **Part 2** | L0 HAL Part 1 (`synop-hal::{pal, cpu}`) | `037`–`050` | 14 | 131 | 대기 |
| **Part 3** | L0 HAL Part 2 (`synop-hal::{core, sync, registry, accel, coll}`) | `051`–`071` | 21 | 198 | 대기 |
| **Part 4** | L1 Compute (`synop-compute::{op_registry, graph, memory, mesh}`) | `072`–`091` | 20 | 191 | 대기 |
| **Part 5** | L2 Tensor (`synop-tensor`) | `092`–`105` | 14 | 129 | 대기 |
| **Part 6** | L3a NN Modules & State (`synop-nn::{state, module}`) | `106`–`121` | 16 | 166 | 대기 |
| **Part 7** | L3a Autograd & JIT/AOT (`synop-nn::{autograd, jit}`) | `122`–`141` | 20 | 188 | 대기 |
| **Part 8** | L3b Inspect (`synop-inspect::{session, param_grad, ext}`) | `142`–`154` | 13 | 120 | 대기 |
| **Part 9** | L4 Model · L5 Serve · L6 Framework · `synop` Facade | `155`–`186` | 32 | 273 | 대기 |
| **Part 10** | Interop-1 `synop-translate` · Interop-2 `synop-ffi` & 4-Lang/WASM | `187`–`206` | 20 | 171 | 대기 |
| **합계** | **12 Core Crates + Macros + Facade + 5 Bindings + `xtask`** | **`001`–`206`** | **206** | **1,870** | **Catalog Frozen** |

### Part 1 — Foundation & 4-Language Codegen (`001`–`036`, 36장)

| # | 다이어그램 슬러그 | 소스 모듈 경로 | 타입 | 상태 |
| :---: | :--- | :--- | :---: | :---: |
| **001** | [`001-dtype-storage-format-and-abi-tags`](diagrams/06-class/puml/001-dtype-storage-format-and-abi-tags.puml) ([PNG](diagrams/06-class/rendered/001-dtype-storage-format-and-abi-tags.png)) | `crates/synop-dtype/src/format.rs` | 9 | ✅ 완료 |
| **002** | [`002-dtype-softfloat-engine-and-philox`](diagrams/06-class/puml/002-dtype-softfloat-engine-and-philox.puml) ([PNG](diagrams/06-class/rendered/002-dtype-softfloat-engine-and-philox.png)) | `crates/synop-dtype/src/softfloat.rs` | 10 | ✅ 완료 |
| **003** | [`003-dtype-standard-floats-and-complex`](diagrams/06-class/puml/003-dtype-standard-floats-and-complex.puml) ([PNG](diagrams/06-class/rendered/003-dtype-standard-floats-and-complex.png)) | `crates/synop-dtype/src/scalar.rs` | 8 | ✅ 완료 |
| **004** | `004-dtype-fp8-nine-variant-wrappers` | `crates/synop-dtype/src/fp8.rs` | 10 | 🔍 검토 중 |
| **005** | `005-dtype-bitpacked1-and-surrogate` | `crates/synop-dtype/src/bitpacked.rs` | 7 | 🔍 검토 중 |
| **006** | `006-dtype-quant-spec-alignment-and-amax` | `crates/synop-dtype/src/quant/spec.rs` | 10 | 🔍 검토 중 |
| **007** | `007-dtype-gguf-block-codecs` | `crates/synop-dtype/src/quant/gguf.rs` | 10 | 예정 |
| **008** | `008-dtype-ocp-mx-nvfp4-and-subbyte-codecs` | `crates/synop-dtype/src/quant/microscaling.rs` | 9 | 예정 |
| **009** | `009-dtype-weight-only-and-codec-pair` | `crates/synop-dtype/src/quant/weight_only.rs` | 8 | 예정 |
| **010** | `010-opschema-descriptor-flags-and-core-slot` | `crates/synop-opschema/src/descriptor.rs` | 9 | 예정 |
| **011** | `011-opschema-canonical-handles-and-symdim` | `crates/synop-opschema/src/handles.rs` | 8 | 예정 |
| **012** | `012-opschema-opmeta-layout-and-specs` | `crates/synop-opschema/src/meta.rs` | 10 | 예정 |
| **013** | `013-opschema-five-axis-policy-and-exec-ctx` | `crates/synop-opschema/src/policy.rs` | 9 | 예정 |
| **014** | `014-opschema-ops-eltwise` | `crates/synop-opschema/src/ops/eltwise.rs` | 9 | 예정 |
| **015** | `015-opschema-ops-reduce` | `crates/synop-opschema/src/ops/reduce.rs` | 8 | 예정 |
| **016** | `016-opschema-ops-linalg` | `crates/synop-opschema/src/ops/linalg.rs` | 9 | 예정 |
| **017** | `017-opschema-ops-quant` | `crates/synop-opschema/src/ops/quant.rs` | 8 | 예정 |
| **018** | `018-opschema-ops-control-and-comm` | `crates/synop-opschema/src/ops/control.rs` | 10 | 예정 |
| **019** | `019-opschema-ops-view` | `crates/synop-opschema/src/ops/view.rs` | 8 | 예정 |
| **020** | `020-opschema-ops-sparse-graph` | `crates/synop-opschema/src/ops/sparse_graph.rs` | 10 | 예정 |
| **021** | `021-opschema-ops-spatial-index` | `crates/synop-opschema/src/ops/spatial_index.rs` | 7 | 예정 |
| **022** | `022-opschema-ops-deformable` | `crates/synop-opschema/src/ops/deformable.rs` | 8 | 예정 |
| **023** | `023-opschema-ops-event-driven` | `crates/synop-opschema/src/ops/event_driven.rs` | 7 | 예정 |
| **024** | `024-opschema-ops-spectral` | `crates/synop-opschema/src/ops/spectral.rs` | 8 | 예정 |
| **025** | `025-opschema-ops-temporal-scan` | `crates/synop-opschema/src/ops/temporal_scan.rs` | 8 | 예정 |
| **026** | `026-opschema-ops-scan-sort` | `crates/synop-opschema/src/ops/scan_sort.rs` | 8 | 예정 |
| **027** | `027-opschema-ops-ragged-embed` | `crates/synop-opschema/src/ops/ragged_embed.rs` | 7 | 예정 |
| **028** | `028-opschema-macros-ast` | `crates/synop-opschema-macros/src/ast.rs` | 9 | 예정 |
| **029** | `029-opschema-macros-validator` | `crates/synop-opschema-macros/src/validate.rs` | 8 | 예정 |
| **030** | `030-opschema-macros-emitter` | `crates/synop-opschema-macros/src/emit.rs` | 8 | 예정 |
| **031** | `031-xtask-codegen-runner` | `xtask/src/codegen/runner.rs` | 8 | 예정 |
| **032** | `032-xtask-codegen-c99-and-abi-linter` | `xtask/src/codegen/c99.rs` | 8 | 예정 |
| **033** | `033-xtask-codegen-cpp20` | `xtask/src/codegen/cpp20.rs` | 7 | 예정 |
| **034** | `034-xtask-codegen-python` | `xtask/src/codegen/python.rs` | 8 | 예정 |
| **035** | `035-xtask-codegen-java-panama` | `xtask/src/codegen/java.rs` | 7 | 예정 |
| **036** | `036-xtask-codegen-typescript-napi-web` | `xtask/src/codegen/typescript.rs` | 8 | 예정 |

### Part 2 — L0 HAL Part 1: 3-OS PAL & Parallel CPU (`037`–`050`, 14장)

| # | 다이어그램 슬러그 | 소스 모듈 경로 | 타입 | 상태 |
| :---: | :--- | :--- | :---: | :---: |
| **037** | `037-pal-backend-firewall-and-os-impls` | `crates/synop-hal/src/pal/{backend,linux,windows,macos}.rs` | 11 | 예정 |
| **038** | `038-pal-sync-topology-pinning-and-env` | `crates/synop-hal/src/pal/sync_topo.rs` | 10 | 예정 |
| **039** | `039-pal-memory-thp-mmap-and-jit-wx` | `crates/synop-hal/src/pal/memory.rs` | 10 | 예정 |
| **040** | `040-pal-dynamic-loader-probe-and-path` | `crates/synop-hal/src/pal/loader.rs` | 8 | 예정 |
| **041** | `041-pal-ipc-handle-transfer-and-async-wait` | `crates/synop-hal/src/pal/ipc.rs` | 10 | 예정 |
| **042** | `042-pal-csprng-clock-crash-process-fork` | `crates/synop-hal/src/pal/system.rs` | 10 | 예정 |
| **043** | `043-cpu-driver-topology-and-core-partitions` | `crates/synop-hal/src/cpu/driver.rs` | 9 | 예정 |
| **044** | `044-cpu-isolated-work-stealing-pool-and-deque` | `crates/synop-hal/src/cpu/pool.rs` | 9 | 예정 |
| **045** | `045-cpu-cost-dispatcher-sync-barrier-and-waiter` | `crates/synop-hal/src/cpu/dispatch.rs` | 8 | 예정 |
| **046** | `046-cpu-async-stream-queue-and-compiled-kernel` | `crates/synop-hal/src/cpu/stream.rs` | 8 | 예정 |
| **047** | `047-cpu-numa-slab-allocator-and-first-touch` | `crates/synop-hal/src/cpu/numa_alloc.rs` | 7 | 예정 |
| **048** | `048-cpu-simd-dispatch-denormal-and-isa-backends` | `crates/synop-hal/src/cpu/simd.rs` | 11 | 예정 |
| **049** | `049-cpu-blis-gemm-2d-attention-and-fused-dequant` | `crates/synop-hal/src/cpu/blis.rs` | 11 | 예정 |
| **050** | `050-cpu-domain-kernels-fft-spike-spmm-deform-sort` | `crates/synop-hal/src/cpu/kernels.rs` | 9 | 예정 |

### Part 3 — L0 HAL Part 2: Core, 7 Independent Drivers & Collective (`051`–`071`, 21장)

| # | 다이어그램 슬러그 | 소스 모듈 경로 | 타입 | 상태 |
| :---: | :--- | :--- | :---: | :---: |
| **051** | `051-hal-core-ids-caps-error` | `crates/synop-hal/src/core/types.rs` | 10 | 예정 |
| **052** | `052-hal-core-device-traits` | `crates/synop-hal/src/core/device.rs` | 10 | 예정 |
| **053** | `053-hal-sync-event-pool-and-deferred-queue` | `crates/synop-hal/src/sync/mod.rs` | 9 | 예정 |
| **054** | `054-hal-registry-probe-and-versioned-loader` | `crates/synop-hal/src/registry/probe.rs` | 8 | 예정 |
| **055** | `055-hal-registry-vmm-graph-uma-capabilities` | `crates/synop-hal/src/registry/capabilities.rs` | 11 | 예정 |
| **056** | `056-hal-registry-blas-fft-domain-services` | `crates/synop-hal/src/registry/services.rs` | 9 | 예정 |
| **057** | `057-hal-accel-cuda-driver-and-vtable` | `crates/synop-hal/src/accel/cuda/driver.rs` | 8 | 예정 |
| **058** | `058-hal-accel-cuda-vmm-graph-blas-fft-services` | `crates/synop-hal/src/accel/cuda/services.rs` | 11 | 예정 |
| **059** | `059-hal-accel-rocm-hip-driver` | `crates/synop-hal/src/accel/rocm/mod.rs` | 11 | 예정 |
| **060** | `060-hal-accel-metal-uma-driver` | `crates/synop-hal/src/accel/metal/mod.rs` | 10 | 예정 |
| **061** | `061-hal-accel-vulkan-portable-driver` | `crates/synop-hal/src/accel/vulkan/mod.rs` | 11 | 예정 |
| **062** | `062-hal-accel-tpu-pjrt-driver` | `crates/synop-hal/src/accel/tpu/mod.rs` | 8 | 예정 |
| **063** | `063-hal-accel-npu-directml-ane-driver` | `crates/synop-hal/src/accel/npu/mod.rs` | 9 | 예정 |
| **064** | `064-hal-accel-oot-neuromorphic-driver` | `crates/synop-hal/src/accel/oot/mod.rs` | 9 | 예정 |
| **065** | `065-hal-coll-core-driver-and-reconfigure` | `crates/synop-hal/src/coll/driver.rs` | 9 | 예정 |
| **066** | `066-hal-coll-handle-lease-flight-ring-swar` | `crates/synop-hal/src/coll/flight.rs` | 9 | 예정 |
| **067** | `067-hal-coll-nccl-rccl-plugin` | `crates/synop-hal/src/coll/nccl.rs` | 9 | 예정 |
| **068** | `068-hal-coll-pjrt-ici-and-gloo-plugins` | `crates/synop-hal/src/coll/pjrt_gloo.rs` | 9 | 예정 |
| **069** | `069-hal-coll-symmetric-memory-and-multicast` | `crates/synop-hal/src/coll/symmetric.rs` | 10 | 예정 |
| **070** | `070-hal-coll-rdma-transport-and-arm64-bridge` | `crates/synop-hal/src/coll/rdma.rs` | 11 | 예정 |
| **071** | `071-hal-coll-rendezvous-store-rustls` | `crates/synop-hal/src/coll/rendezvous.rs` | 9 | 예정 |

### Part 4 — L1 `synop-compute` (`072`–`091`, 20장)

| # | 다이어그램 슬러그 | 소스 모듈 경로 | 타입 | 상태 |
| :---: | :--- | :--- | :---: | :---: |
| **072** | `072-compute-op-registry-and-dispatcher` | `crates/synop-compute/src/op_registry.rs` | 9 | 예정 |
| **073** | `073-compute-graph-processor-and-lazy-dag` | `crates/synop-compute/src/graph/dag.rs` | 11 | 예정 |
| **074** | `074-compute-graph-stateless-prng` | `crates/synop-compute/src/graph/prng.rs` | 9 | 예정 |
| **075** | `075-compute-graph-irregular-and-ragged-layouts` | `crates/synop-compute/src/graph/sparse_layout.rs` | 10 | 예정 |
| **076** | `076-compute-graph-slicing-and-geometry-normalizer` | `crates/synop-compute/src/graph/geometry.rs` | 9 | 예정 |
| **077** | `077-compute-graph-fusion-passes-and-cost-model` | `crates/synop-compute/src/graph/fusion.rs` | 11 | 예정 |
| **078** | `078-compute-graph-inplace-prover-and-strip-packing` | `crates/synop-compute/src/graph/inplace_planner.rs` | 10 | 예정 |
| **079** | `079-compute-graph-32bit-indexing-and-launch-abi` | `crates/synop-compute/src/graph/indexing_abi.rs` | 8 | 예정 |
| **080** | `080-compute-graph-schedule-emitter-and-program-cache` | `crates/synop-compute/src/graph/program_cache.rs` | 9 | 예정 |
| **081** | `081-compute-memory-buffer-ownership-and-autostream` | `crates/synop-compute/src/memory/buffer_table.rs` | 11 | 예정 |
| **082** | `082-compute-memory-discrete-slab-and-vmm-backing` | `crates/synop-compute/src/memory/slab_vmm.rs` | 9 | 예정 |
| **083** | `083-compute-memory-uma-and-paged-block-pools` | `crates/synop-compute/src/memory/uma_paged.rs` | 9 | 예정 |
| **084** | `084-compute-memory-graph-private-pool` | `crates/synop-compute/src/memory/graph_pool.rs` | 8 | 예정 |
| **085** | `085-compute-memory-symmetric-slab-pool` | `crates/synop-compute/src/memory/symmetric_pool.rs` | 8 | 예정 |
| **086** | `086-compute-memory-deferred-free-oom-and-telemetry` | `crates/synop-compute/src/memory/oom_telemetry.rs` | 10 | 예정 |
| **087** | `087-compute-memory-pinned-staging-and-tiered-stores` | `crates/synop-compute/src/memory/staging_stores.rs` | 10 | 예정 |
| **088** | `088-compute-mesh-cute-topology-and-comm-registry` | `crates/synop-compute/src/mesh/topology.rs` | 10 | 예정 |
| **089** | `089-compute-mesh-sharding-propagator-and-redistribute` | `crates/synop-compute/src/mesh/sharding.rs` | 11 | 예정 |
| **090** | `090-compute-mesh-linear-ssa-collectives-and-hybrid-emb` | `crates/synop-compute/src/mesh/collective_ssa.rs` | 9 | 예정 |
| **091** | `091-compute-mesh-fsdp-arena-and-multistream-dispatcher` | `crates/synop-compute/src/mesh/stream_arena.rs` | 10 | 예정 |

### Part 5 — L2 `synop-tensor` (`092`–`105`, 14장)

| # | 다이어그램 슬러그 | 소스 모듈 경로 | 타입 | 상태 |
| :---: | :--- | :--- | :---: | :---: |
| **092** | `092-tensor-core-handle-and-meta` | `crates/synop-tensor/src/core.rs` | 10 | 예정 |
| **093** | `093-tensor-exec-eval-transfer-sharding` | `crates/synop-tensor/src/exec.rs` | 8 | 예정 |
| **094** | `094-tensor-factories-rng-and-host-import` | `crates/synop-tensor/src/factories.rs` | 10 | 예정 |
| **095** | `095-tensor-view-broadcast-and-layout` | `crates/synop-tensor/src/view.rs` | 8 | 예정 |
| **096** | `096-tensor-indexing-gather-scatter-split` | `crates/synop-tensor/src/indexing.rs` | 8 | 예정 |
| **097** | `097-tensor-ops-elementwise-and-quantize` | `crates/synop-tensor/src/ops/elementwise.rs` | 9 | 예정 |
| **098** | `098-tensor-ops-reduction-and-scansort` | `crates/synop-tensor/src/ops/reduce_scan.rs` | 10 | 예정 |
| **099** | `099-tensor-blas-dense-and-einsum` | `crates/synop-tensor/src/blas/dense.rs` | 8 | 예정 |
| **100** | `100-tensor-blas-scaled-v2-and-grouped-mm` | `crates/synop-tensor/src/blas/scaled.rs` | 8 | 예정 |
| **101** | `101-tensor-linalg-exact-and-iterative` | `crates/synop-tensor/src/linalg/exact.rs` | 11 | 예정 |
| **102** | `102-tensor-linalg-randomized-spectral` | `crates/synop-tensor/src/linalg/spectral.rs` | 10 | 예정 |
| **103** | `103-tensor-sparse-graph-and-spatial` | `crates/synop-tensor/src/sparse.rs` | 10 | 예정 |
| **104** | `104-tensor-equivariant-e3-se3` | `crates/synop-tensor/src/equivariant.rs` | 10 | 예정 |
| **105** | `105-tensor-spectral-fft-and-plan-cache` | `crates/synop-tensor/src/spectral.rs` | 9 | 예정 |

### Part 6 — L3a `synop-nn::{state, module}` (`106`–`121`, 16장)

| # | 다이어그램 슬러그 | 소스 모듈 경로 | 타입 | 상태 |
| :---: | :--- | :--- | :---: | :---: |
| **106** | `106-nn-module-core` | `crates/synop-nn/src/module/core.rs` | 9 | 예정 |
| **107** | `107-nn-path-registry` | `crates/synop-nn/src/module/path_registry.rs` | 11 | 예정 |
| **108** | `108-nn-hints-and-init` | `crates/synop-nn/src/module/hints_and_init.rs` | 11 | 예정 |
| **109** | `109-nn-state-slots` | `crates/synop-nn/src/state/slots.rs` | 11 | 예정 |
| **110** | `110-nn-linear-and-embed` | `crates/synop-nn/src/module/linear_and_embed.rs` | 11 | 예정 |
| **111** | `111-nn-norm` | `crates/synop-nn/src/module/norm.rs` | 9 | 예정 |
| **112** | `112-nn-activation-and-dropout` | `crates/synop-nn/src/module/activation_and_dropout.rs` | 11 | 예정 |
| **113** | `113-nn-conv-and-pool` | `crates/synop-nn/src/module/conv_and_pool.rs` | 11 | 예정 |
| **114** | `114-nn-attention` | `crates/synop-nn/src/module/attention.rs` | 11 | 예정 |
| **115** | `115-nn-moe` | `crates/synop-nn/src/module/moe.rs` | 10 | 예정 |
| **116** | `116-nn-ssm-and-rnn` | `crates/synop-nn/src/module/ssm_and_rnn.rs` | 10 | 예정 |
| **117** | `117-nn-snn` | `crates/synop-nn/src/module/snn.rs` | 10 | 예정 |
| **118** | `118-nn-gnn-and-3d` | `crates/synop-nn/src/module/gnn_and_3d.rs` | 11 | 예정 |
| **119** | `119-nn-deform-equivariant-spectral` | `crates/synop-nn/src/module/deform_equivariant_spectral.rs` | 11 | 예정 |
| **120** | `120-nn-losses-probabilistic` | `crates/synop-nn/src/module/losses/probabilistic.rs` | 9 | 예정 |
| **121** | `121-nn-losses-metric-and-seq` | `crates/synop-nn/src/module/losses/metric_and_seq.rs` | 9 | 예정 |

### Part 7 — L3a `synop-nn::{autograd, jit}` (`122`–`141`, 20장)

| # | 다이어그램 슬러그 | 소스 모듈 경로 | 타입 | 상태 |
| :---: | :--- | :--- | :---: | :---: |
| **122** | `122-autograd-engine-guards-and-observer-dip` | `crates/synop-nn/src/autograd/engine.rs` | 8 | 예정 |
| **123** | `123-autograd-40b-arena-tape-pruning-and-drop` | `crates/synop-nn/src/autograd/tape.rs` | 9 | 예정 |
| **124** | `124-autograd-saved-tensors-leaf-steal-and-custom-fn` | `crates/synop-nn/src/autograd/saved_and_leaf.rs` | 9 | 예정 |
| **125** | `125-autograd-forward-dual-oracle-and-higher-order` | `crates/synop-nn/src/autograd/forward_dual.rs` | 9 | 예정 |
| **126** | `126-autograd-shared-primitive-adjoint-core` | `crates/synop-nn/src/autograd/adjoints.rs` | 10 | 예정 |
| **127** | `127-autograd-graph-ad-and-split-vjp-bundle` | `crates/synop-nn/src/autograd/graph_ad.rs` | 9 | 예정 |
| **128** | `128-autograd-nonsmooth-qat-surrogate-and-eligibility` | `crates/synop-nn/src/autograd/nonsmooth_and_bio.rs` | 8 | 예정 |
| **129** | `129-autograd-implicit-ift-ode-and-kth-pinn` | `crates/synop-nn/src/autograd/implicit_and_ode.rs` | 9 | 예정 |
| **130** | `130-autograd-3tier-remat-solver-and-dip-cost-profile` | `crates/synop-nn/src/autograd/remat.rs` | 10 | 예정 |
| **131** | `131-jit-dense-arena-ssa-ir-and-3mode-scan` | `crates/synop-nn/src/jit/ir.rs` | 11 | 예정 |
| **132** | `132-jit-hybrid-capture-importer-and-eval-trigger` | `crates/synop-nn/src/jit/capture.rs` | 9 | 예정 |
| **133** | `133-jit-pure-rust-sym-engine-and-unbacked-dom` | `crates/synop-nn/src/jit/sym_engine.rs` | 11 | 예정 |
| **134** | `134-jit-points-to-alias-db-scc-and-waw` | `crates/synop-nn/src/jit/alias_db.rs` | 8 | 예정 |
| **135** | `135-jit-target-independent-opt-pass-pipeline` | `crates/synop-nn/src/jit/passes.rs` | 9 | 예정 |
| **136** | `136-jit-7layer-guard-cache-arcswap-and-consensus` | `crates/synop-nn/src/jit/guard_cache.rs` | 10 | 예정 |
| **137** | `137-jit-loop-ir-layout-freeze-roofline-and-schedule` | `crates/synop-nn/src/jit/loop_schedule.rs` | 10 | 예정 |
| **138** | `138-jit-target-backend-codegen-emitters` | `crates/synop-nn/src/jit/codegen.rs` | 11 | 예정 |
| **139** | `139-jit-static-binary-launcher-and-inmemory-jit` | `crates/synop-nn/src/jit/launcher_and_jit.rs` | 9 | 예정 |
| **140** | `140-jit-standalone-aot-emitter-and-model-runtime` | `crates/synop-nn/src/jit/aot_runtime.rs` | 10 | 예정 |
| **141** | `141-jit-zero-cost-probe-extension-slot-and-weaver` | `crates/synop-nn/src/jit/probe_weaving.rs` | 9 | 예정 |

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
| [01-dtype-and-quantization.puml](diagrams/06-class/puml/01-dtype-and-quantization.puml) | **Part 1 `001`–`009`** (`synop-dtype` 9종: `CompactFloatSpec` 8B `StorageFormat`, `BitPacked1` 1급화, 9종 FP8, GGUF/MXFP/NVFP4/WeightOnly 코덱 분리, `BlockAlignmentGuard`)로 승격 교체 예정 |
| [02-inspect-platform-class.puml](diagrams/06-class/puml/02-inspect-platform-class.puml) | **Part 8 `142`–`154`** (`synop-inspect` 13종: Rust `AnalyzerPlugin` vs 56B `#[repr(C)] AnalyzerPluginVTable` 분리, `ActiveProbeSignature`, `GradSyncStage`, per-`PathId` `08::RematCostProfile`, `AllocTagRecord`)로 승격 교체 예정 |

---

## 5. 완료된 원자 클래스 엔지니어링 상세 (§5.1 ~)

*(초저속 소배치 사전 검토 및 승인 완료 순서대로 `§5.1`부터 누적 기록한다. 현재 Part 1 Batch 1 `001`–`003` 코드 수준 시그니처 검토 진행 중.)*
