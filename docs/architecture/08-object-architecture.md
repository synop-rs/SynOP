# 08. Object Architecture Specification (64-View Atomic Runtime Instance Suite)

> **Status**: Waves 1–3 Complete (`01`–`09` Foundation & L0 HAL Complete / 64 Atomic Views Planned across 12 Crates, 4 Host Languages & 19 ADRs)
> **UML 위치**: Architecture (4) → Deployment (13) → Component (22) → **Object (64 Atomic Views — Waves 1–3: `01`–`09` 완료)** → Sequence (4) → Class (2) → State/Activity (2)
> **Diagram Directory**: `diagrams/04-object/{puml,rendered}/`

---

## 1. UML 2.5 원자 객체 스냅샷 설계 원칙

배치도([05-deployment-architecture.md](05-deployment-architecture.md), 13종)가 물리 노드·NUMA·가속기·13-Row PAL 배치를 확정하고, 컴포넌트도([06-component-architecture.md](06-component-architecture.md), 22종)가 12개 워크스페이스 크레이트(+ `synop` Facade)의 정적 인터페이스 청사진과 단방향 DAG를 정의했다면, 본 객체 아키텍처 명세는 **1장 = 1개 동결 런타임 시나리오(정상 경로 · 경계 조건 · 실패/롤백 순간)** 원칙으로 총 **64종의 원자 UML 2.5 객체 다이어그램**을 계층 순서대로 완결하여 하위 시퀀스·클래스·Rust 구현 단계로 누락 없이 내려보낸다.

1. **1장 = 1개 동결 시나리오 원자화 (Zero Multi-Subsystem Cramming)**: 서로 다른 계층·서브시스템·실패 모드를 한 장에 묶지 않고, 각 장이 단일 런타임 메커니즘(바이트 크기·정렬, `Arc` strong/weak 카운트, 락 획득 순서, Atomic 메모리 오더링, 비동기 펜스, 에러/롤백 불변식)을 끝까지 증명한다.
2. **구체 동결 시점(`t`) 메모리·오프셋 고정 (Zero Abstract Placeholders)**: 모든 객체는 `instanceName : ConcreteType` 정식 UML 2.5 표기법을 사용하며, `size_bytes`, `align`, `strong_ref`/`weak_ref`, `va_ptr`, 고정 비트 `OpFlags(u64)` 16진수 값, `Ordering::Acquire`/`Release` 등 실제 구현과 1:1 대조 가능한 구체 수치를 기록한다.
3. **v1.3 정준 심볼 100% 정렬 (`CA-01`..`CA-11` · `ADR-001`..`ADR-019`)**: 전 64종은 `HalEventToken`(24B), `InlineShapeStrides`, 9-variant `BufferRole`, `ForwardHints`, `DeviceHandle { kind: DeviceKind, id: DeviceId }`, `08::RematCostProfile`, `IrModuleId`/`RegionId`/`BlockId`/`NodeId`/`ValueId`, 7-variant `StreamRole`, `PinnedStagingRing`, `PythonAstControlFlowRewriter`, `DLPack v1.3`, `<<optional feature: framework>>` 규약을 100% 준수한다.
4. **소규모 웨이브 검증 규율**: 매 웨이브(2~3장)마다 Kroki PNG 렌더링(`< 4096px`), 시각 검수, 문서 동기화, 전수 위생·링크 게이트(0건)를 통과한 뒤 다음 웨이브로 진행한다.

---

## 2. 전체 64종 원자 객체 다이어그램 마스터 카탈로그 (`01`–`64`)

### 2.1 Completed Atomic Views — Waves 1–3 (`01`–`09`, Complete: Foundation + L0 HAL)

| # | 원자 런타임 스냅샷 뷰 | PlantUML | PNG | 동결 시점 (`t`) | 대상 크레이트 | 증명되는 핵심 ADR · 불변식 |
| :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| **01** | **TensorMeta (<=128B), GGUF Q4_K QuantLayoutDescriptor, BlockAlignmentGuard & O(1) Arc cow_clone** | [puml](diagrams/04-object/puml/01-tensor-meta-quant-layout-and-cow-clone.puml) | [png](diagrams/04-object/rendered/01-tensor-meta-quant-layout-and-cow-clone.png) | `t = mb0` | `01::dtype` · `05::memory` · `06::tensor` | `INV-3` · `INV-8` · `ADR-005` · `ADR-017` · `G1-Q1` · `CA-02` · `CA-03` |
| **02** | **Static CORE_OP_TABLE Bootstrap, Fixed OpFlags(u64) & Monoid Feature Pruning** | [puml](diagrams/04-object/puml/02-static-core-op-table-and-monoid-pruning.puml) | [png](diagrams/04-object/rendered/02-static-core-op-table-and-monoid-pruning.png) | `t = boot + 0.02 ms` | `01::dtype` · `01b::opschema` | `INV-7` · `ADR-008` · `ADR-018` · `GATE-01` |
| **03** | **Dynamic OOT Extension Registration (`synop_plugin_init` → `ArcSwap<ExtOpRegistry>` RCU & Collision Guard)** | [puml](diagrams/04-object/puml/03-dynamic-oot-extension-arcswap-registry.puml) | [png](diagrams/04-object/rendered/03-dynamic-oot-extension-arcswap-registry.png) | `t = boot + 42.7 ms` | `01b::opschema` · `02::pal` · `17::ffi` | `INV-5` · `INV-9` · `ADR-008` · `ADR-018` · `GATE-04` |
| **04** | **Parallel CPU 32-Core 2-NUMA 3-Partition, 0B-Heap Stack SyncBarrier & First-Touch 2 MiB THP** | [puml](diagrams/04-object/puml/04-parallel-cpu-numa-sync-barrier-and-thp.puml) | [png](diagrams/04-object/rendered/04-parallel-cpu-numa-sync-barrier-and-thp.png) | `t = gen 402` | `02::hal::cpu` | `INV-1` · `ADR-016` · `ADR-017` · `GATE-03` · `R-02-1` |
| **05** | **13-Row `synop-hal::pal` OS Firewall & Post-Fork Symmetric Guard** | [puml](diagrams/04-object/puml/05-pal-13-row-os-firewall-and-fork-guard.puml) | [png](diagrams/04-object/rendered/05-pal-13-row-os-firewall-and-fork-guard.png) | `t = fork_gen 2` | `02::hal::pal` | `INV-9` · `ADR-016` · `GATE-02` · `GATE-03` · `GATE-06` |
| **06** | **6-Backend Heterogeneous Coexistence, VersionedDriverLoader & Structured DeviceCapabilitiesTable** | [puml](diagrams/04-object/puml/06-heterogeneous-accelerators-and-versioned-driver-loader.puml) | [png](diagrams/04-object/rendered/06-heterogeneous-accelerators-and-versioned-driver-loader.png) | `t = boot + 6.4 ms` | `02::pal` · `03::hal::registry` | `ADR-009` · `ADR-017` · `ADR-018` · `CA-01` · `CA-05` · `GATE-03` |
| **07** | **CUDA/HIP Graph Capture, `GraphPrivatePoolManager` VA Isolation & 2× RAII Failure Rollback** | [puml](diagrams/04-object/puml/07-cuda-graph-capture-va-isolation-and-2x-raii-rollback.puml) | [png](diagrams/04-object/rendered/07-cuda-graph-capture-va-isolation-and-2x-raii-rollback.png) | `t = sess 17 fault` | `03::hal::gcap` · `05::memory` | `ADR-009` · `R-05-2` |
| **08** | **Apple Silicon 4-Tier `UmaZeroCopyAllocator` & Metal 3-Tier Metallib / `commitAndContinue(16)`** | [puml](diagrams/04-object/puml/08-apple-uma-4tier-and-metal-3tier-metallib.puml) | [png](diagrams/04-object/rendered/08-apple-uma-4tier-and-metal-3tier-metallib.png) | `t = cb 16` | `03::hal::metal` · `05::memory` | `ADR-009` · `ADR-016` · `GATE-03` · `R-03-2` |
| **09** | **Vulkan 1.2+ Timeline Semaphore & TPU/NPU (`PJRT`/`DirectML`) Unified 24B `HalEventToken` Sync** | [puml](diagrams/04-object/puml/09-vulkan-timeline-semaphore-and-tpu-npu-hal-token.puml) | [png](diagrams/04-object/rendered/09-vulkan-timeline-semaphore-and-tpu-npu-hal-token.png) | `t = tl 2048` | `03::hal::{vk,tpu,npu}` | `ADR-009` · `ADR-017` · `CA-01` · `CA-05` · `GATE-03` |

### 2.2 Waves 4–21 — Layer-Ordered Atomic Roadmap (`10`–`64`, Scheduled)

| 계층 그룹 | 번호 범위 | 장수 | 포함되는 원자 런타임 시나리오 |
| :--- | :---: | :---: | :--- |
| **L1 Compute (`04`–`05`)** | `10`–`16` | 7 | `10` VMM 풀·`AutoStreamUseTracker`·HoL-Free `DeviceDeferredFreeQueue` · `11` NVLink/MNNVL `SymmetricSlabPool` & `MulticastSetup` · `12` `OomPressureGuard` 락 바깥 4단계 OOM 복구 · `13` `MultiOperandGeometryNormalizer` & `IntDivider<u32>` · `14` CuTe `DeviceMesh` & 선형 SSA · `15` FSDP 고정 `ArenaSlotBinding` & 3-레인 `StreamRole` · `16` `CollectiveHandle` 30s 리스 & SWAR NaN |
| **L2 Tensor (`06`)** | `17`–`18` | 2 | `17` `ScaledBlas v2` (MXFP8/NVFP4) · `18` 비동기 GPU LAPACK/SVD & `RandomizedSpectralEngine` |
| **L3a NN / Compiler (`07`–`09`)** | `19`–`27` | 9 | `19` `EvalBoundaryTrigger` & Dense Arena `IrModule` · `20` `PureRustSymEngine` & `PointsToAliasDb` (`TooHard -> SafeCopy`) · `21` 7계층 `GuardKey` & `StaticBinaryLauncher<4>` · `22` `Loop-Level IR` & `2D Strip-Packing` · `23` Eager 40B `DynamicReverseTape` & `NonSmoothDiffEngine` · `24` 3-`IrModuleId` `SplitVjpBundle` · `25` `RematPlanner` & `12 → 08::RematCostProfile` DIP · `26` `FlexAttention` `BCSR` & `PagedBlockMaskView` · `27` `MoE` Expert Parallelism |
| **L3b Inspect (`10`–`12`)** | `28`–`31` | 4 | `28` `ActiveSessionRegistry`·락프리 큐·`PinnedStagingRing` DMA · `29` `GradTap` 1-bit MTA·N-Shadow SQNR·`Arrow-SoA` · `30` Matrix-Free 고차 기하(JVP/HVP/Fisher/Lanczos) · `31` C-ABI `AnalyzerPluginVTable` |
| **L4 Model (`13`)** | `32`–`33` | 2 | `32` `NetRegistry`·`AliasGroupId`·`AdapterBank` · `33` 4도메인 `PrecisionMapManager` & 4종 `StateBank` |
| **L5 Serve (`14`–`15`)** | `34`–`39` | 6 | `34` `PrefixRadixCache` & `ChunkedPrefill`/`Decode` · `35` Disaggregated Prefill→Decode RDMA KV 전송 · `36` `PeerIsolatedTransportAborted` 장애 회수 & `PagedStatePool` · `37` `SpeculativeDecode` Rewind 차단(`PageLeaseGuard`) · `38` `Multi-LoRA SGMV` · `39` `LiveTelemetrySidecar` |
| **Interop-1/2 (`16`–`18`)** | `40`–`47` | 8 | `40` Zero-Pickle `.pt2` & GGUF v3 mmap · `41` `IrVersionUpgrader` & `EquivalenceVerifier` · `42` C99 `libsynop`·C++20 RAII·`EDEL` GPU UAF 봉쇄 · `43` Python/Java/TS 3대 관리 언어 Zero-Copy 공유 · `44` 4언어 비정상 수명·교차 스레드 경합 경계 · `45` AOT `SynopModelContainer` 이중 가중치 핫 스왑 · `46` `PanicFirewall` C-ABI 에러 트랩 · `47` 브라우저 `@synop-rs/synop-web` (`wasm32`/WebGPU) |
| **L6 Framework (`19`–`20`)** | `48`–`54` | 7 | `48` `ControlTransaction` 원자 승격 & 프리-스냅샷 롤백 · `49` SHA-256 `SynopCheckpointManifestHeader` CAS `CURRENT` · `50` `DistributedStepOrchestrator` `StepAction` & `OverlapFB` · `51` `DynamicLossScaler` & `StateSlot` AdamW · `52` `OptionalRlWorkflowPlugin` · `53` 클러스터 장애 감지 & `ReconfigureNCCL` 쿼럼 복구 · `54` 분산 체크포인트 2단계 플래닝 & `8→6` Sweep-Line 리샤딩 |
| **`ADR-018` / `ADR-019` (`55`–`64`)** | `55`–`64` | 10 | `55` SNN · `56` GNN · `57` Deformable CNN/Attention & 3D `SparseVoxelGrid` · `58` Spectral FFT/FNO · `59` Equivariant `E(3)/SE(3)` · `60` `TemporalScanOps` (SSD/DeltaNet/TTT/CTC) · `61` `ScanSortOps` & 3DGS `DiffTileRaster` · `62` `ImplicitAndOdeAdjoint` (DEQ/ODE/PINN) · `63` `DiffusionFlowWorkflow` · `64` DLRM `FusedRaggedEmbedding` |

---

## 3. 완료된 원자 뷰 엔지니어링 상세 (§3.1 ~ §3.9)

### 3.1 TensorMeta (<=128B), GGUF Q4_K QuantLayoutDescriptor, BlockAlignmentGuard & O(1) Arc cow_clone (`01`, `t = mb0`)
- **다이어그램**: [01-tensor-meta-quant-layout-and-cow-clone.puml](diagrams/04-object/puml/01-tensor-meta-quant-layout-and-cow-clone.puml) ([PNG](diagrams/04-object/rendered/01-tensor-meta-quant-layout-and-cow-clone.png))
- **바이트 레이아웃 & 서브바이트 격리**: `w_down : Tensor`(`128B`, `align = 8`, `autograd_meta_bytes = 0`, `pyobject_slot_bytes = 0`)는 `112B <= 128B` 인라인 `meta_w : TensorMeta`, 힙 할당 `0B`인 `88B` `shape_w : InlineShapeStrides`(`<=5D` 인라인, `>5D` `Box<[i64]>`) 및 논리 형상 `(4096, 14336)`을 물리 `K/2` 변조 없이 보존하는 `qlay_w : QuantLayoutDescriptor`(`GgufQ4K`, `256` 원소/`144B` × `229_376` 블록 = `33_030_144B`)를 소유한다. 서브바이트 `FP4_E2M1FN`은 바이트 주소 지정 `Dense(ScalarDType)`에서 영구 격리되어 10속성 순수 정수 `fspec_fp4 : FloatSpec`(`no_std`, `mxcsr_dep = 0`, `canonical_qnan_f32 = 0x7FC0_0000`)과 대칭 `codec_mx : QuantCodecPair`(`RoundingMode::RoundToOdd`)로만 표현된다.
- **뷰 경계 가드 & 불변 CoW**: `align_guard : BlockAlignmentGuard`(`G1-Q1`)는 블록 경계 정렬 슬라이스(`[0..2048, 0..14336]`)만 Zero-Copy로 허가하고 비정렬 슬라이스(`128 % 256 != 0`)를 즉시 `Err(UnalignedBlockSlice)`로 거부하여 암묵적 역양자화 OOM을 봉쇄한다. `act_h`와 `act_h_clone`(`cow_clone`)은 `Dense(F8E4M3FN)`(`SynopDTypeTag(32)`) 버퍼 `buf_act : UnifiedBuffer`(`strong_ref = 2`, `56 MiB`)를 O(1) `Arc` 공유하며, `strong == 2` 상태에서 제자리 쓰기를 금지(`AllocNewOutput`)한다.

### 3.2 Static CORE_OP_TABLE Bootstrap, Fixed OpFlags(u64) & Monoid Feature Pruning (`02`, `t = boot + 0.02 ms`)
- **다이어그램**: [02-static-core-op-table-and-monoid-pruning.puml](diagrams/04-object/puml/02-static-core-op-table-and-monoid-pruning.puml) ([PNG](diagrams/04-object/rendered/02-static-core-op-table-and-monoid-pruning.png))
- **무-`.init_array` 부트스트랩 & 모노이드 프루닝**: `init_gate : OnceLock<RuntimeInitStamp>`(`synop_runtime_init()`, `AtomicU8::Release`, `ctor_init_array_entries = 0`, `whole_archive_required = false`)가 `.rodata` 정적 테이블 `core_tbl : CORE_OP_TABLE`(`0x0048_1000`, `64`개 × `64B` = `4,096B`, 힙 할당 `0B`)을 명시 참조하여 ThinLTO `--gc-sections` 환경에서도 정적 생성자·whole-archive 링커 핵 없이 초기화된다. `prune_cfg : OrthogonalFeaturePruner`는 Edge AOT 프로파일에서 112개 정의 연산 중 48개를 컴파일 타임 제거해 64개만 남긴다.
- **고정 비트 `OpFlags(u64)` · 5축 수치 정책 · 32B `ExecutionContext`**: `op_19("quant_matmul", 0x0000_0201)`, `op_47("deform_sample_aggregate", 0x0001_C001)`, `op_53("heaviside_surrogate", 0x0000_1003)`가 재할당 금지 비트 위치로 O(1) 판정을 제공한다. 특히 `op_47`의 `FP32_COORD_REQUIRED(1<<15)`는 `npol_deform : FiveAxisNumericPolicy`와 불변 `32B Copy` `exec_ctx : ExecutionContext`(`tls_global_reads = 0`, `probe_mask = 0`)를 통해 특징 저정밀도(BF16/FP8) 하에서도 샘플링 좌표의 양자화를 차단하며, `ast_stamp : CAbiAndBindingsAstFeed`가 단일 `define_opset!` AST 기반 C99/Python/Java/C++20/TypeScript 4언어 드리프트 0을 보증한다.

### 3.3 Dynamic OOT Extension Registration (`synop_plugin_init` → `ArcSwap<ExtOpRegistry>` RCU & Collision Guard) (`03`, `t = boot + 42.7 ms`)
- **다이어그램**: [03-dynamic-oot-extension-arcswap-registry.puml](diagrams/04-object/puml/03-dynamic-oot-extension-arcswap-registry.puml) ([PNG](diagrams/04-object/rendered/03-dynamic-oot-extension-arcswap-registry.png))
- **명시적 OOT 로딩 & 코어 네임스페이스 불변성**: `plugin_lib : 02::pal::DynamicLib`(`$ORIGIN/plugins/libloihi2_oot.so`, `LibSearchPolicy::SidecarBundle`, `l6_symbols_linked = 0`)가 `synop_plugin_init`을 호출해 `spec_ok : SynopExtOpSpec`(`96B`, `"loihi2::async_spike_route"`, `ExtOpCode(0x8001)`, `OpFlags(0x0000_3801)`)을 등록한다. 반면 예약된 코어 영역(`0x0000..0x7FFF`)을 침범하려는 `spec_dup("core::quant_matmul")`은 `CORE_OP_TABLE[19]` 충돌 검사에서 `ArcSwap::store` 이전에 `Err(SynopStatus::OpNameCollision)`으로 즉시 거부된다.
- **콜드 라이터 직렬화 & 핫패스 무잠금 RCU**: `write_gate : Mutex<ExtRegistryWriter>`는 콜드 플러그인 등록 시에만 스레드를 직렬화해 `reg_gen1`을 복제·확장한 불변 `reg_gen2`(`strong_ref = 2`)를 생성하고 `rcu_root : ArcSwap<ExtOpRegistry>`에 `Ordering::Release`로 원자 게시한다. 스왑 이전에 진입한 `reader_a`(`tid = 4108`, `Ordering::Acquire`, `mutex_waits = 0`)는 `reg_gen1`(`strong_ref = 1`)을 중단 없이 읽은 뒤 `Guard` 드롭 시 자동 회수하며, 신규 `reader_b`(`tid = 4111`)는 즉시 `reg_gen2`에서 `ExtOpCode(0x8001)`을 무잠금 해석한다.

### 3.4 Parallel CPU 32-Core 2-NUMA 3-Partition, 0B-Heap Stack SyncBarrier & First-Touch 2 MiB THP (`04`, `t = gen 402`)
- **다이어그램**: [04-parallel-cpu-numa-sync-barrier-and-thp.puml](diagrams/04-object/puml/04-parallel-cpu-numa-sync-barrier-and-thp.puml) ([PNG](diagrams/04-object/rendered/04-parallel-cpu-numa-sync-barrier-and-thp.png))
- **3-파티션 격리 & 선택 기상(`wake_subset`)**: `topo : CpuTopologyModel`(32 물리 코어 `smt_excluded = true`, 2 NUMA 노드, write-once `AtomicPtr -> AVX512_BF16`, 정적 NUMA 링크 0건)이 `part_mgr : CorePartitionManager`로 `Inference(0..23)` · `Inspect(24..27)` · `Io(28..31)` 배타 파티션을 구성한다. `cost_disp : AdaptiveCostDispatcher`는 48.2 GFLOP Q4_K GEMM에 `wake_subset(16)`만 기상해 8개 유휴 코어를 `HybridSpinParkWaiter`에서 0.0% CPU로 파킹 유지한다(외부 OpenMP/Rayon 0건).
- **스택 `SyncBarrier` & First-Touch THP**: `barrier_0 : SyncBarrier`는 힙 할당 `0B`·`128B` 정렬 스택 프레임에서 `while remaining.load(Acquire) != 0` 루프로 가짜 기상(spurious wakeup) UAF를 원천 차단한다. 각 워커는 `DenormalGuard`(x86 MXCSR / AArch64 전체 64b `FPCR`+`FZ16`) RAII 하에 노드 0 First-Touch `slab_n0 : NumaSlabAllocator`(2 MiB `MADV_HUGEPAGE` + 64B 테일 패딩)와 `CpuStreamQueue`(`HalEventToken(tl=402)`)로 1급 비동기 `IHardwareDevice` 계약을 완결한다.

### 3.5 13-Row `synop-hal::pal` OS Firewall & Post-Fork Symmetric Guard (`05`, `t = fork_gen 2`)
- **다이어그램**: [05-pal-13-row-os-firewall-and-fork-guard.puml](diagrams/04-object/puml/05-pal-13-row-os-firewall-and-fork-guard.puml) ([PNG](diagrams/04-object/rendered/05-pal-13-row-os-firewall-and-fork-guard.png))
- **단일 OS 격리 벽 (`INV-9` · `GATE-02`/`03`/`06`)**: `pal_contract : PalFirewallAudit`가 `synop-hal/src/pal/{linux,windows,macos}.rs` 외부의 `#[cfg(target_os)]` · `windows_sys` · `libc` 참조 0건과 100% `CARGO_CFG_TARGET_*` 크로스-컴파일을 보증한다. 11개 PAL 모듈(`FutexWord`, `PinPolicy`, `MappedFile` 18.1 GiB 64b `LARGE_INTEGER`+UTF-16, `JitCodeBuffer` Apple `MAP_JIT` W^X RAII, `DynamicLib` `SystemDriver`/`SidecarBundle`, `HandleTransfer` `pidfd`/NT/MNNVL, `CoreOsServices` Rows 9–12, `ForkGuard` Row 13)이 13행 OS 매트릭스와 1:1 정합한다.
- **대칭 포크 세대 보호 (Row 13)**: `fork(2)` 직후 `pthread_atfork` 훅이 `FORK_GENERATION`을 `1 → 2`로 증가시키면, 자식 프로세스(`pid = 19422`)의 `cuda_ctx_child : CudaContextHandle`(`captured_fork_gen = 1`)는 커널 제출 전 `2 != 1` 불일치를 감지해 즉시 `Err(HalError::ForkedChildContextInvalid)`로 차단함으로써 CUDA/ROCm/Metal/Vulkan/NPU 전 백엔드의 포크 데드락을 방지한다.

### 3.6 6-Backend Heterogeneous Coexistence, VersionedDriverLoader & Structured DeviceCapabilitiesTable (`06`, `t = boot + 6.4 ms`)
- **다이어그램**: [06-heterogeneous-accelerators-and-versioned-driver-loader.puml](diagrams/04-object/puml/06-heterogeneous-accelerators-and-versioned-driver-loader.puml) ([PNG](diagrams/04-object/rendered/06-heterogeneous-accelerators-and-versioned-driver-loader.png))
- **이기종 동시 공존 & 우아 강등**: `probe_reg : AcceleratorProbeRegistry`(`RwLock<Vec<Arc<dyn HardwareDevice>>>`)가 `Cpu:0`, `Cuda:0`, `Vulkan:0`, Neuromorphic OOT `Oot(Loihi2):0` 4개 드라이버를 교차 의존성 0으로 동시 보유한다. `cuda_loader : VersionedDriverLoader`는 `cuGetProcAddress_v2`로 최소 ABI(`12000/12030/12080`)를 핀닝하고 선택 `12090` 심볼은 `Option<FnPtr>::None`으로 우아 폴백하며, 부재한 `rocm_loader("libamdhip64.so")`는 패닉 없이 `device_count = 0`으로 강등한다.
- **구조화 역량 테이블 & 원시 이벤트 은닉**: `caps_cuda0 : DeviceCapabilitiesTable`은 64비트 비트마스크 포화 없이 구조화 필드로 `sm_90a`·Tensor Core·SDPA·VMM 2 MiB 단위를 노출하며, `ev_pool0 : EventPool`(`64B` 정렬, `256` 슬롯)은 원시 `CUevent` 핸들을 비공개 은닉하고 24B `Copy` `HalEventToken` 및 즉시 sticky-error 클리어 계약만 상위에 제공한다.

### 3.7 CUDA/HIP Graph Capture, `GraphPrivatePoolManager` VA Isolation & 2× RAII Failure Rollback (`07`, `t = sess 17 fault`)
- **다이어그램**: [07-cuda-graph-capture-va-isolation-and-2x-raii-rollback.puml](diagrams/04-object/puml/07-cuda-graph-capture-va-isolation-and-2x-raii-rollback.puml) ([PNG](diagrams/04-object/rendered/07-cuda-graph-capture-va-isolation-and-2x-raii-rollback.png))
- **LIFO 2중 RAII 롤백**: `cap_sess : CaptureSession(17)`(`StreamKey(Cuda:0, s=4, gen=9)` ABA 방어)이 노드 14에서 `Err(HalError::IllegalSyncDuringCapture)`를 만나면, 내부 `pool_guard : GraphPoolGuard`(Drop #1)가 `ckpt_pre : PoolCheckpointState`로 `priv_pool`의 48 MiB(3블록)를 원상 복구하고 스트림 할당 경로를 `PoolKind::Regular`로 되돌린 뒤, 외부 `cap_guard : GraphCaptureGuard`(Drop #2)가 `cuStreamEndCapture`·부분 `CUgraph` 폐기·sticky-error 클리어를 완료한다.
- **VA 격리 & 리플레이 규약**: `priv_pool`(`[0x7F90_0000_0000..+128 MiB]`)은 정규 풀 `reg_pool`(`0x7F00_4000_0000`)과 VA 겹침이 0B이므로 캡처 실패가 정규 풀을 오염시키지 않는다. 전역 `overrideStaleCaptureStream` 패치를 금지하며, 성공한 캡처는 `ZeroCloneCallerOutputReplay` 및 `StatelessPrngSplitter`(조건 분기 RNG 무제약)로 리플레이된다.

### 3.8 Apple Silicon 4-Tier `UmaZeroCopyAllocator` & Metal 3-Tier Metallib / `commitAndContinue(16)` (`08`, `t = cb 16`)
- **다이어그램**: [08-apple-uma-4tier-and-metal-3tier-metallib.puml](diagrams/04-object/puml/08-apple-uma-4tier-and-metal-3tier-metallib.puml) ([PNG](diagrams/04-object/rendered/08-apple-uma-4tier-and-metal-3tier-metallib.png))
- **3단 AOT Metallib & 유계 커맨드 비행**: `dev_mtl0 : MetalUmaDeviceDriver`(`-weak_framework`, `include_bytes!` MSL, Apple Silicon `128B` 캐시라인, `align(16)` 셰이더 ABI)가 `lib_stack : MetallibShadowStack`(`metal_41 > 40 > basic`, 4/4 기능 게이트 통과)으로 런타임 JIT 스톨 0건을 달성한다. `mtl_stream0 : MetalCommandStream`은 16개 연산마다 `commitAndContinue(16)`을 발행하고 비행 중 CB를 `14/32` 이하로 제어하며(`COMMIT_AND_WAIT` 금지, 2 GiB 블릿 청킹, `@autoreleasepool`), `MTLSharedEvent`를 24B `HalEventToken(tl=512)`으로 투영한다.
- **4티어 UMA 공유 페이지 & Rust `Arc` SSOT**: `uma_alloc : UmaZeroCopyAllocator`(`<=8 MiB / <=32 MiB / <=1 GiB / >1 GiB 2 MiB align`, 32버킷, Low 80 GiB / High 104 GiB → `OomPressureGuard`) 위의 `uma_buf : UnifiedBuffer`는 `MTLStorageModeShared`로 CPU/GPU가 동일 물리 주소 `0x0001_4000_0000`을 0B 복사 공유하며, ObjC `[buffer retainCount] > 1` 핵 없이 Rust `Arc`가 소유권 SSOT를 유지한다.

### 3.9 Vulkan 1.2+ Timeline Semaphore & TPU/NPU (`PJRT`/`DirectML`) Unified 24B `HalEventToken` Sync (`09`, `t = tl 2048`)
- **다이어그램**: [09-vulkan-timeline-semaphore-and-tpu-npu-hal-token.puml](diagrams/04-object/puml/09-vulkan-timeline-semaphore-and-tpu-npu-hal-token.puml) ([PNG](diagrams/04-object/rendered/09-vulkan-timeline-semaphore-and-tpu-npu-hal-token.png))
- **단일 24B 동기화 화폐 수렴**: `dev_vk0 : VulkanPortableDriver`(`VkSemaphore(TIMELINE u64)`, 128B Push Constant, 4-프레임 링 풀, SSBO/BDA, `VK_KHR_cooperative_matrix`), `dev_tpu0 : TpuPjrtDriver`(`libtpu.so` PJRT C-API, `PJRT_Event`), `dev_npu0 : NpuDeviceDriver`(`DirectML.dll`/ANE, `ID3D12Fence`)가 모두 `02::pal::DynamicLib`으로 로딩되며, 각자의 원시 동기화 객체를 내부 `EventPool`에 은닉한 채 동일한 24B `Copy` `HalEventToken(tl = 2048)`으로 `StreamAndEventSync`에 수렴한다.
- **전면 드레인·폴링 금지**: `vkQueueWaitIdle`과 100 µs 폴링 루프를 영구 금지하고, 비차단 `vkGetSemaphoreCounterValue() >= 2048` 및 이벤트 콜백 기반 `query_event()`(+ 즉시 sticky-error 클리어)로 HoL-Free `DeviceDeferredFreeQueue`를 구동한다.
