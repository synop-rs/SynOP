# 04. Object Diagrams (64-View Atomic Runtime Instance Suite — v1.3)

> **Status**: Wave 1 Complete (`01`–`03` Foundation / 64 Atomic Views Planned)
> **상세 명세**: [08-object-architecture.md](../../08-object-architecture.md)

각 다이어그램은 **1장 = 1개 동결 런타임 시나리오(정상 경로 · 경계 조건 · 실패/롤백 상태)** 원칙에 따라 Foundation(`01`–`03`) → L0(`04`–`09`) → L1(`10`–`16`) → L2(`17`–`18`) → L3a(`19`–`27`) → L3b(`28`–`31`) → L4(`32`–`33`) → L5(`34`–`39`) → Interop(`40`–`47`) → L6(`48`–`54`) → `ADR-018`/`ADR-019` 단일 패러다임(`55`–`64`) 순으로 바이트 크기·정렬·참조 카운트·락 순서·Atomic 메모리 오더링·비동기 펜스를 구체 인스턴스로 증명한다.

## Completed Atomic Views (`01`–`03` — Wave 1: Foundation)

| # | 계층 | 원자 런타임 스냅샷 | PlantUML | PNG | 동결 시점 (`t`) | 핵심 증명 불변식 |
| :---: | :--- | :--- | :---: | :---: | :--- | :--- |
| **01** | Foundation `01` · L2 `06` | **TensorMeta (<=128B), GGUF Q4_K QuantLayoutDescriptor, BlockAlignmentGuard & O(1) Arc cow_clone** | [puml](puml/01-tensor-meta-quant-layout-and-cow-clone.puml) | [png](rendered/01-tensor-meta-quant-layout-and-cow-clone.png) | `t = mb0` | `112B TensorMeta`, `88B InlineShapeStrides(<=5D)`, `Q4_K` 논리 `(4096, 14336)`, `G1-Q1 BlockAlignmentGuard`, `10-Attr` 순수 정수 `FloatSpec`, `O(1) Arc cow_clone` (`ADR-005`/`017`/`CA-02`/`03`) |
| **02** | Foundation `01b` | **Static CORE_OP_TABLE Bootstrap, Fixed OpFlags(u64) & Monoid Feature Pruning** | [puml](puml/02-static-core-op-table-and-monoid-pruning.puml) | [png](rendered/02-static-core-op-table-and-monoid-pruning.png) | `t = boot + 0.02 ms` | `synop_runtime_init()` (`OnceLock`), `.init_array`/`#[ctor]` 0건, `.rodata` `CORE_OP_TABLE`(64×64B, 0B heap), 고정 비트 `OpFlags(u64)`, `FiveAxisNumericPolicy`, `32B Copy ExecutionContext`, 단일 AST 4언어 코드젠 (`ADR-008`/`018`/`GATE-01`) |
| **03** | Foundation `01b` · Interop `17` | **Dynamic OOT Extension Registration (`synop_plugin_init` → `ArcSwap<ExtOpRegistry>` RCU & Collision Guard)** | [puml](puml/03-dynamic-oot-extension-arcswap-registry.puml) | [png](rendered/03-dynamic-oot-extension-arcswap-registry.png) | `t = boot + 42.7 ms` | `02::pal::DynamicLib` (`$ORIGIN`/`SidecarBundle`), `OpCode(0x0000..0x7FFF)` 코어 불변(`OpNameCollision` 사전 차단), 콜드 `Mutex` + 핫패스 무잠금 `ArcSwap::load(Acquire)`, `gen 1` 안전 회수 (`ADR-008`/`018`/`GATE-04`) |

## Scheduled Atomic Waves (`04`–`64` — Waves 2–21)

- **L0 HAL (`04`–`09`)**: `04` Parallel CPU 2-NUMA·스택 `SyncBarrier`·2 MiB THP · `05` 13-Row `02::pal` OS 방화벽 · `06` 6대 이기종 가속기 공존 · `07` CUDA/HIP Graph 캡처 예외 2× RAII 롤백 · `08` Apple UMA 4계층 & Metal 3계층 · `09` Vulkan Timeline Semaphore & TPU/NPU `HalEventToken`
- **L1 Compute (`10`–`16`)**: `10` VMM 풀·`AutoStreamUseTracker`·HoL-Free `DeviceDeferredFreeQueue` · `11` NVLink/MNNVL `SymmetricSlabPool` & MulticastSetup · `12` `OomPressureGuard` 락 바깥 4단계 OOM 복구 · `13` `MultiOperandGeometryNormalizer` & `IntDivider<u32>` · `14` CuTe `DeviceMesh` & 선형 SSA · `15` FSDP 고정 `ArenaSlotBinding` & 3-레인 `StreamRole` · `16` `CollectiveHandle` 30s 리스 & SWAR NaN
- **L2 Tensor (`17`–`18`)**: `17` `ScaledBlas v2` (MXFP8/NVFP4) · `18` 비동기 GPU LAPACK/SVD & `RandomizedSpectralEngine`
- **L3a NN / Autograd / Compiler (`19`–`27`)**: `19` `EvalBoundaryTrigger` & Dense Arena `IrModule` · `20` `PureRustSymEngine` & `PointsToAliasDb` (`TooHard -> SafeCopy`) · `21` 7계층 `GuardKey` & `StaticBinaryLauncher<4>` · `22` `Loop-Level IR` & `2D Strip-Packing` · `23` Eager 40B `DynamicReverseTape` & `NonSmoothDiffEngine` · `24` 3-`IrModuleId` `SplitVjpBundle` · `25` `RematPlanner` & `12 → 08::RematCostProfile` DIP · `26` `FlexAttention` `BCSR` & `PagedBlockMaskView` · `27` `MoE` Expert Parallelism
- **L3b Inspect (`28`–`31`)**: `28` `ActiveSessionRegistry`·락프리 큐·`PinnedStagingRing` DMA · `29` `GradTap` 1-bit MTA·N-Shadow SQNR·`Arrow-SoA` · `30` Matrix-Free 고차 기하(JVP/HVP/Fisher/Lanczos) · `31` C-ABI `AnalyzerPluginVTable`
- **L4 Model (`32`–`33`)**: `32` `NetRegistry`·`AliasGroupId`·`AdapterBank` · `33` 4도메인 `PrecisionMapManager` & 4종 `StateBank`
- **L5 Serve (`34`–`39`)**: `34` `PrefixRadixCache` & `ChunkedPrefill`/`Decode` · `35` Disaggregated Prefill→Decode RDMA KV 전송 · `36` `PeerIsolatedTransportAborted` 장애 회수 & `PagedStatePool` · `37` `SpeculativeDecode` Rewind 차단(`PageLeaseGuard`) · `38` `Multi-LoRA SGMV` · `39` `LiveTelemetrySidecar`
- **Interop-1 Translate & Interop-2 FFI (`40`–`47`)**: `40` Zero-Pickle `.pt2` & GGUF v3 mmap · `41` `IrVersionUpgrader` & `EquivalenceVerifier` · `42` C99 `libsynop`·C++20 RAII·`EDEL` GPU UAF 봉쇄 · `43` Python/Java/TS 3대 관리 언어 Zero-Copy 공유 · `44` 4언어 비정상 수명·교차 스레드 경합 경계 · `45` AOT `SynopModelContainer` 이중 가중치 핫 스왑 · `46` `PanicFirewall` C-ABI 에러 트랩 · `47` 브라우저 `@synop-rs/synop-web` (`wasm32`/WebGPU)
- **L6 Framework (`48`–`54`)**: `48` `ControlTransaction` 원자 승격 & 프리-스냅샷 롤백 · `49` SHA-256 `SynopCheckpointManifestHeader` CAS `CURRENT` · `50` `DistributedStepOrchestrator` `StepAction` & `OverlapFB` · `51` `DynamicLossScaler` & `StateSlot` AdamW · `52` `OptionalRlWorkflowPlugin` · `53` 클러스터 장애 감지 & `ReconfigureNCCL` 쿼럼 복구 · `54` 분산 체크포인트 2단계 플래닝 & `8→6` Sweep-Line 리샤딩
- **`ADR-018` / `ADR-019` 단일 패러다임 심층 (`55`–`64`)**: `55` SNN · `56` GNN · `57` Deformable CNN/Attention & 3D `SparseVoxelGrid` · `58` Spectral FFT/FNO · `59` Equivariant `E(3)/SE(3)` · `60` `TemporalScanOps` (SSD/DeltaNet/TTT/CTC) · `61` `ScanSortOps` & 3DGS `DiffTileRaster` · `62` `ImplicitAndOdeAdjoint` (DEQ/ODE/PINN) · `63` `DiffusionFlowWorkflow` · `64` DLRM `FusedRaggedEmbedding`
