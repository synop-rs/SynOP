# 09. Sequence Architecture Specification (71-View Atomic Interaction Protocol Suite)

> **Status**: **100% Complete (`01`–`71` / 71 Atomic Sequence Views — Parts A–E All Complete; 4 Legacy Views Decomposed)**
> **UML 위치**: Architecture (6+1) → Deployment (16) → Component (28) → Object (73 Atomic Views, 100% Complete) → **Sequence (71 Atomic Views — 100% Complete)** → Class (219, 100% Complete)
> **Diagram Directory**: `diagrams/05-sequence/{puml,rendered}/`

---

## 1. UML 2.5 원자 시퀀스 다이어그램 설계 규율

객체 아키텍처([08-object-architecture.md](08-object-architecture.md), 64종)가 동결 시점 `t`에서의 바이트 레이아웃·정렬·참조 카운트·불변식을 증명했다면, 본 시퀀스 아키텍처 명세는 **시간축(`t0 -> t1 -> t2 ...`)을 따라 흐르는 메시지 호출 · 락 획득/해제 순서 · `HalEventToken` 비동기 핸드셰이크 · `par` 다중 스트림 중첩 · `alt` 실패/롤백/경계 차단 프로토콜**을 **1장 = 1개 원자 프로토콜** 원칙으로 총 **62종**에 걸쳐 완결한다.

1. **1장 = 1개 원자 프로토콜 (Zero Mega-Sequence Cramming)**: 기존 거친 시퀀스 4종(`01`–`04`)을 포함해 서로 다른 계층·실패 모드를 한 장에 혼재시키지 않고, 모든 `04-object/` 64종을 100% 추적 가능하게 4개 도메인 파트(Part A–D) · 62종으로 원자 분해한다.
2. **정식 UML 2.5 상호작용 프레임 규율**:
   - **`autonumber`**: 모든 메시지에 순차 번호를 부여해 실행 순서를 1:1 추적 가능하게 한다.
   - **`par` / `else`**: 다중 스트림(`StreamRole`), NUMA 워커, 3대 관리 언어 동시 공유 등 실제 병렬 실행 구간을 명시한다.
   - **`alt` / `else`**: 정상 경로와 경계 거부(`BlockAlignmentGuard`, `OpNameCollision`, `ZipSlip`, `R6` 하드 에러, `dma_pin_cnt == 1` 차단)·장애 롤백(`2× LIFO RAII`, `TransportAborted`, `ControlTransaction` 롤백, `ReconfigureNCCL`)을 동일 다이어그램 내 명시 분기로 증명한다.
   - **`critical`**: `HostLock → DeviceLock → FreeQueue`, 67-샤드 락 해제 후 OOM 진입, `WritePriorityRwLock` 등 락 순서·데드락 방어 불변식을 명시한다.
   - **`set separator none` & `< 4096px` 렌더링 규율**: 전 62종이 Kroki PNG(`< 4096px`, 최대 `2880×1506`), 직접 시각 검수, 문서 동기화, 전수 위생·링크·패리티 게이트(0건)를 통과했다.
3. **v1.3 정준 심볼 100% 정렬 (`CA-01`..`CA-11` · `ADR-001`..`ADR-019`)**: 전 62종은 `HalEventToken`(24B `Copy`), `InlineShapeStrides`, 9-variant `BufferRole`, `ForwardHints`, `DeviceHandle { kind: DeviceKind, id: DeviceId }`, `08::RematCostProfile`, `IrModuleId`/`RegionId`/`BlockId`/`NodeId`/`ValueId`, 7-variant `StreamRole`, `PinnedStagingRing`, `PythonAstControlFlowRewriter`, `DLPack v1.3`, `I_SC_KVC`, `I_PSTR`, `<<optional feature: framework>>` 규약을 100% 준수한다.

---

## 2. 5-파트 분할 마스터 카탈로그 (`01`–`71`, 73-Object 100% 추적 매핑)

### Part A — Compute Core (`01`–`16`, 16종 · `04-object` `01`–`18` 대응 · Complete ✅)

| # | 계층 | 원자 시퀀스 프로토콜 | 대응 `04-object` | 핵심 동적 검증 (`par` / `alt` / `critical`) | 상태 |
| :---: | :--- | :--- | :---: | :--- | :---: |
| **01** | Foundation `01b` | **Static `CORE_OP_TABLE` 부트스트랩(`OnceLock`) & `synop_plugin_init()` `ArcSwap` RCU 등록** ([puml](diagrams/05-sequence/puml/01-static-core-op-table-bootstrap-and-arcswap-oot-registration.puml) · [png](diagrams/05-sequence/rendered/01-static-core-op-table-bootstrap-and-arcswap-oot-registration.png)) | `02`, `03` | `OnceLock` 1회 초기화 → `alt` `OpCode(0..0x7FFF)` 충돌 거부 vs `ArcSwap` RCU 교체·`gen 1` 회수 | ✅ |
| **02** | Foundation `01` | **`TensorMeta` 뷰 슬라이싱(`BlockAlignmentGuard`) & `O(1)` `Arc` CoW 쓰기 분기** ([puml](diagrams/05-sequence/puml/02-tensor-meta-block-alignment-guard-and-arc-cow-write-fork.puml) · [png](diagrams/05-sequence/rendered/02-tensor-meta-block-alignment-guard-and-arc-cow-write-fork.png)) | `01` | 정렬 Zero-Copy vs `alt` 비정렬 `Err(UnalignedBlockSlice)` 거부; `strong==2` CoW 신규 할당 | ✅ |
| **03** | L0 `02::cpu` | **Parallel CPU 32-Core 2-NUMA 디스패치 (`wake_subset`, 스택 `SyncBarrier`, `DenormalGuard`, THP)** ([puml](diagrams/05-sequence/puml/03-parallel-cpu-numa-sync-barrier-dispatch.puml) · [png](diagrams/05-sequence/rendered/03-parallel-cpu-numa-sync-barrier-dispatch.png)) | `04` | `CorePartition` 기상 → `DenormalGuard` RAII → `par` First-Touch 2 MiB THP → 0B 스택 `SyncBarrier` | ✅ |
| **04** | L0 `02`–`03` | **`13-Row PAL` 동적 드라이버 로딩(`cuGetProcAddress_v2`) & Post-Fork `FORK_GENERATION` 가드** ([puml](diagrams/05-sequence/puml/04-pal-dynamic-driver-loader-and-post-fork-guard.puml) · [png](diagrams/05-sequence/rendered/04-pal-dynamic-driver-loader-and-post-fork-guard.png)) | `05`, `06` | 부재 드라이버 우아 강등(`device_count=0`) → `fork()` 후 `FORK_GENERATION` 불일치 전 가속기 차단 | ✅ |
| **05** | L0 `03::gcap` | **CUDA/HIP Graph 캡처, `PrivatePool` VA 격리 & 노드 14 실패 시 2× LIFO RAII 롤백** ([puml](diagrams/05-sequence/puml/05-cuda-graph-capture-va-isolation-and-2x-raii-rollback.puml) · [png](diagrams/05-sequence/rendered/05-cuda-graph-capture-va-isolation-and-2x-raii-rollback.png)) | `07` | 정상 캡처→리플레이 vs `alt` 노드 14 실패 시 `GraphPoolGuard`→`GraphCaptureGuard` LIFO 롤백 | ✅ |
| **06** | L0 `03::metal` | **Apple Silicon 3단 AOT Metallib 선택, `commitAndContinue(16)` & 4티어 UMA Zero-Copy** ([puml](diagrams/05-sequence/puml/06-apple-silicon-metal-3tier-metallib-and-uma-zerocopy.puml) · [png](diagrams/05-sequence/rendered/06-apple-silicon-metal-3tier-metallib-and-uma-zerocopy.png)) | `08` | `-weak_framework` 로딩 → `CB<=32` 커밋 → `MTLSharedEvent`→`HalEventToken` → `Arc` 공유 해제 | ✅ |
| **07** | L0 `03::vk/tpu/npu` | **이기종 가속기 통합 24B `HalEventToken` 무-폴링 동기화 (Vulkan · TPU PJRT · NPU Fence)** ([puml](diagrams/05-sequence/puml/07-heterogeneous-hal-event-token-vulkan-tpu-npu-sync.puml) · [png](diagrams/05-sequence/rendered/07-heterogeneous-hal-event-token-vulkan-tpu-npu-sync.png)) | `09` | `par` `VkSemaphore(TIMELINE)` / `PJRT_Event` / `ID3D12Fence` → 공통 24B `HalEventToken` 대기 | ✅ |
| **08** | L1 `05::mem` | **VMM 확장 할당, `AutoStreamUseTracker` 교차 스트림 기록 & HoL-Free `DeviceDeferredFreeQueue` 회수** ([puml](diagrams/05-sequence/puml/08-vmm-expandable-alloc-autostream-and-deferred-free.puml) · [png](diagrams/05-sequence/rendered/08-vmm-expandable-alloc-autostream-and-deferred-free.png)) | `10` | 67-샤드 비재귀 락 할당 → 교차 스트림 추적(`limbo_bytes`) → 스트림별 `HalEventToken` HoL-Free 회수 | ✅ |
| **09** | L1 `05::symm` | **NVLink/MNNVL `SymmetricSlabPool` 4단계 `MulticastSetup` (`pal::HandleTransfer`) & 락 밖 지연 해제** ([puml](diagrams/05-sequence/puml/09-nvlink-mnnvl-symmetric-slab-multicast-setup.puml) · [png](diagrams/05-sequence/rendered/09-nvlink-mnnvl-symmetric-slab-multicast-setup.png)) | `11` | CSPRNG `alloc_id` → 4단계 핸들 교환/멀티캐스트 매핑 → `SystemScope` `signal_pad` → 락 밖 해제 | ✅ |
| **10** | L1 `05::oom` | **`OomPressureGuard` 락 0개 진입 4단계 OOM 복구 시퀀스** ([puml](diagrams/05-sequence/puml/10-oom-pressure-guard-out-of-lock-4stage-recovery.puml) · [png](diagrams/05-sequence/rendered/10-oom-pressure-guard-out-of-lock-4stage-recovery.png)) | `12` | 할당 실패 → `critical` 67-샤드 락 0개 해제 → Stage 1(DFQ) → Stage 2(VMM) 조기 충족 시 Stage 3/4 스킵 | ✅ |
| **11** | L1 `04::geom` | **`MultiOperandGeometryNormalizer` (`collapse_dims` → 32-Bit 증명 → `SplitUntil32Bit`) & `IntDividerU32`** ([puml](diagrams/05-sequence/puml/11-geometry-normalizer-32bit-proof-and-split-fallback.puml) · [png](diagrams/05-sequence/rendered/11-geometry-normalizer-32bit-proof-and-split-fallback.png)) | `13` | `4D→2D` 병합 → `abs()` 32b 증명 → `alt` 초과 시 4분할 재귀 → `IntDividerU32` 런치 | ✅ |
| **12** | L1 `05::mesh` | **CuTe `DeviceMesh` 무상태 Dijkstra `Redistribute` & 선형 SSA `(TensorVal, AsyncToken)` 1회 소비** ([puml](diagrams/05-sequence/puml/12-cute-devicemesh-dijkstra-redistribute-and-linear-ssa.puml) · [png](diagrams/05-sequence/rendered/12-cute-devicemesh-dijkstra-redistribute-and-linear-ssa.png)) | `14` | `ShardingSpecId` 전파 → PQ+Dijkstra 최적 경로 → `comm.start` → 컴퓨트 중첩 → `comm.wait(%tok)` | ✅ |
| **13** | L1 `05::fsdp` | **FSDP 고정 `ArenaSlotBinding` 3-레인 `StreamRole` 중첩 (`AllGather` ∥ `Compute` ∥ `ReduceScatter`)** ([puml](diagrams/05-sequence/puml/13-fsdp-fixed-arena-slot-3lane-stream-overlap.puml) · [png](diagrams/05-sequence/rendered/13-fsdp-fixed-arena-slot-3lane-stream-overlap.png)) | `15` | `par` 3-레인 스트림 + 정적 64 MiB `slot_23/24` 교대 → Same-Stream Elision & Cap-K=2 HSDP 방어 | ✅ |
| **14** | L0 `03::coll` | **`CollectiveHandle` `NcclCAbi` 비차단 디스패치, 30s `TimeoutLease`, 88B Flight Ring & SWAR NaN 검사** ([puml](diagrams/05-sequence/puml/14-collective-handle-timeout-lease-flight-ring-and-swar-nan.puml) · [png](diagrams/05-sequence/rendered/14-collective-handle-timeout-lease-flight-ring-and-swar-nan.png)) | `16` | 무-`api_mutex_` 발행 → GPU `start_event` 30s 리스 → 88B 링 기록 → `0.0 ms` SWAR NaN 검사 | ✅ |
| **15** | L2 `06::blas` | **L2 독립 `ScaledBlas v2` (NVFP4 2단계 `ScalingRecipe` & `(dev, stream)`-바운드 `cublasLt` 풀)** ([puml](diagrams/05-sequence/puml/15-l2-scaled-blas-v2-nvfp4-and-cublaslt-workspace-pool.puml) · [png](diagrams/05-sequence/rendered/15-l2-scaled-blas-v2-nvfp4-and-cublaslt-workspace-pool.png)) | `17` | 2단계 스케일 검증 → 정수 키 LRU → 32 MiB 재사용 슬랩 바인딩 → Tensor-Core GEMM | ✅ |
| **16** | L2 `06::linalg` | **L2 비동기 GPU LAPACK/SVD (`+1 ULP` 쿼리, 0-스톨 `info`) & HMT `RandomizedSpectralEngine`** ([puml](diagrams/05-sequence/puml/16-l2-async-gpu-lapack-info-and-hmt-randomized-svd.puml) · [png](diagrams/05-sequence/rendered/16-l2-async-gpu-lapack-info-and-hmt-randomized-svd.png)) | `18` | `f32::next_up()` `+1 ULP` 워크스페이스 → 디바이스 `info` 무스톨 반환 → 640 KiB HMT `randomized_svd` | ✅ |

### Part B — Compiler, Autograd, Inspect & Model (`17`–`31`, 15종 · `04-object` `19`–`33` 대응 · Complete ✅)

| # | 계층 | 원자 시퀀스 프로토콜 | 대응 `04-object` | 핵심 동적 검증 (`par` / `alt` / `critical`) | 상태 |
| :---: | :--- | :--- | :---: | :--- | :---: |
| **17** | L1 `04` · L3a `09` | **`EvalBoundaryTrigger` 1회 `CompileContext` 스냅샷 & Dense Arena `IrModule` 구축** ([puml](diagrams/05-sequence/puml/17-eval-boundary-trigger-compile-context-and-arena-ir.puml) · [png](diagrams/05-sequence/rendered/17-eval-boundary-trigger-compile-context-and-arena-ir.png)) | `19` | `eval()` 1회 TLS 스냅샷(`alt` `sig=0x0` 0.0% 바이패스) → `56B` Dense Arena SSA + `RegionId`/`MeshCoord` | ✅ |
| **18** | L3a `09::sym/alias` | **`PureRustSymEngine` `u_k` 지배 검증(선행 `RuntimeAssert`) & 보수적 `PointsToAliasDb` (`TooHard → SafeCopy`)** ([puml](diagrams/05-sequence/puml/18-symengine-uk-dominance-and-points-to-alias-safecopy.puml) · [png](diagrams/05-sequence/rendered/18-symengine-uk-dominance-and-points-to-alias-safecopy.png)) | `20` | 8B `SymDim` 전파 → `u_k` 지배 검증 → Tarjan SCC/WAW → `alt` 인플레이스 vs `TooHard → SafeCopy` | ✅ |
| **19** | L3a `09::guard/jit` | **7-Layer `GuardKey`, 무잠금 `ArcSwap` 히트/미스, 8랭크 `all_reduce(MIN)` 합의 & `StaticBinaryLauncher<4>`** ([puml](diagrams/05-sequence/puml/19-seven-layer-guard-key-arcswap-consensus-and-launcher.puml) · [png](diagrams/05-sequence/rendered/19-seven-layer-guard-key-arcswap-consensus-and-launcher.png)) | `21` | 32B `blake2b` 키 → `alt` `ArcSwap` 히트 vs 미스 재컴파일 & 8랭크 합의 → 스택 `[u64;4]` 런치 | ✅ |
| **20** | L3a `09` · L1 `04` | **`Loop-Level IR` 양방향 레이아웃 동결, Roofline `BackendCaps` 가드레일, `ScheduleIR` & `2D Strip-Packing`** ([puml](diagrams/05-sequence/puml/20-loop-ir-layout-freeze-roofline-and-2d-strip-packing.puml) · [png](diagrams/05-sequence/rendered/20-loop-ir-layout-freeze-roofline-and-2d-strip-packing.png)) | `22` | `IndexExprArena` ↔ `LoopSsaBlock` → `FlexibleLayout` 동결(I4) → Roofline 가드 → `O(log N)` 96 MiB 슬랩 | ✅ |
| **21** | L3a `08::eager` | **Eager 40B `DynamicReverseTape` 역전파(`Arc==1` 스틸링 / 비재귀 `Drop`), `DualTensor` & `NonSmoothDiffEngine`** ([puml](diagrams/05-sequence/puml/21-eager-40b-reverse-tape-stealing-and-nonsmooth-diff.puml) · [png](diagrams/05-sequence/rendered/21-eager-40b-reverse-tape-stealing-and-nonsmooth-diff.png)) | `23` | 40B `TapeNode` → `topo_depth` 가지치기 → `SavedSlot::take()` & 리프 스틸링 → 비재귀 `Drop` + STE/Surrogate | ✅ |
| **22** | L3a `08::vjp` | **Graph-Mode 3-`IrModuleId` `SplitVjpBundle` (`F` / `I: dX` / `W: dW`) 분할 실행 & 대수적 `Redistribute` Adjoint** ([puml](diagrams/05-sequence/puml/22-graph-split-vjp-bundle-i-w-and-redistribute-adjoint.puml) · [png](diagrams/05-sequence/rendered/22-graph-split-vjp-bundle-i-w-and-redistribute-adjoint.png)) | `24` | `F`(`ActivationSlotMap`) → `I: dX` 즉시 전송 → `par` 버블 `W: dW` 지연 실행 + 대수적 `Redistribute` 수반 | ✅ |
| **23** | L3a `08` · L3b `12` *(DIP)* | **`12→08::RematCostProfile` 단방향 DIP 주입 & 3단 `RematPlanner` (Dinic + Hirschberg + Revolve) 재계산** ([puml](diagrams/05-sequence/puml/23-remat-planner-3tier-solver-and-dip-cost-profile.puml) · [png](diagrams/05-sequence/rendered/23-remat-planner-3tier-solver-and-dip-cost-profile.png)) | `25` | `12` 비용 행렬 단방향 주입 → 3단 솔버 선택 → `StatelessPrngSplitter` 비트 재현 재계산 + `QuantCodecPair` | ✅ |
| **24** | L3a `07` · `09` | **`FlexAttention` 불변 `ForwardHints<'a>`, 1급 `RegionId` `score_mod`/`mask_mod`, BCSR & 통합 $\ln$ `AuxOutput`** ([puml](diagrams/05-sequence/puml/24-flex-attention-bcsr-region-mods-and-ln-aux-output.puml) · [png](diagrams/05-sequence/rendered/24-flex-attention-bcsr-region-mods-and-ln-aux-output.png)) | `26` | `ForwardHints` + `RegionId(4,5)` 하강 → `32×32` BCSR + `PagedBlockMaskView` → 통합 $\ln$ `lse` 반환 | ✅ |
| **25** | L3a `07` · L1 `05` · L2 `06` | **`MoE` EP (`MoeRouter` 16B 사전 검증 → 선형 SSA `AllToAll` → 단일 런치 `scaled_grouped_mm` → 대칭 `A2A`)** ([puml](diagrams/05-sequence/puml/25-moe-ep-16b-prevalidation-alltoall-and-grouped-mm.puml) · [png](diagrams/05-sequence/rendered/25-moe-ep-16b-prevalidation-alltoall-and-grouped-mm.png)) | `27` | `radix_sort` → 16B 정렬 검증(`Q3`) → 선형 SSA `AllToAll` → `ScaledGroupedMmOp` → 역방향 `A2A` | ✅ |
| **26** | L3b `10::session` | **`ActiveSessionRegistry` 0.0% 바이패스, 512-ID `ThreadLocalSubqueue`, 3단 락 순서 & `PinnedStagingRing(K=3)` DMA** ([puml](diagrams/05-sequence/puml/26-active-session-registry-lockfree-subqueue-and-dma-offload.puml) · [png](diagrams/05-sequence/rendered/26-active-session-registry-lockfree-subqueue-and-dma-offload.png)) | `28` | `alt` `active_mask==0` 스킵 vs `EventBlock` → `critical` `Host→Device→FreeQueue` → `DmaOffload` | ✅ |
| **27** | L3b `11`–`12` | **`GradTap(PreSync)` 1-Bit MTA (`ReduceOp::Max`), `AllocTagRecord`, 단일 패스 N-Shadow SQNR & `Arrow-SoA`** ([puml](diagrams/05-sequence/puml/27-grad-tap-mta-alloc-tag-nshadow-sqnr-and-arrow-soa.puml) · [png](diagrams/05-sequence/rendered/27-grad-tap-mta-alloc-tag-nshadow-sqnr-and-arrow-soa.png)) | `29` | 단일 런치 MTA(`ReduceOp::Max {0,1}`) → `BufferRole` 태그 → FP32 N-Shadow SQNR(`F6`) → Zero-Copy `Arrow-SoA` | ✅ |
| **28** | L3b `12` · L3a `08` | **행렬 비생성 2차 미분 기하 (`linearize_jvp`, `hvp_fn` Lanczos ESD & `chunk_vmap_vjp`→`I_PSTR` 인-HBM Fisher)** ([puml](diagrams/05-sequence/puml/28-matrix-free-higher-order-jvp-hvp-lanczos-and-fisher.puml) · [png](diagrams/05-sequence/rendered/28-matrix-free-higher-order-jvp-hvp-lanczos-and-fisher.png)) | `30` | `IDiffOracle` 프라이멀 재사용 → `hvp_fn` + L2 `RandomizedSpectralEngine` Lanczos → `I_PSTR` 인-HBM Fisher | ✅ |
| **29** | L3b `12` · `10` | **제3자 버전드 C-ABI `AnalyzerPluginVTable` 부착, `_field_union` 1회 HBM 병합 & 읽기 전용 `Arrow-SoA` 팬아웃** ([puml](diagrams/05-sequence/puml/29-c-abi-analyzer-plugin-vtable-field-union-and-fanout.puml) · [png](diagrams/05-sequence/rendered/29-c-abi-analyzer-plugin-vtable-field-union-and-fanout.png)) | `31` | `abi_version=13` 검증 → `_field_union(0x0007)` 1회 HBM 읽기 → 불변 `*const Arrow-SoA` 팬아웃 | ✅ |
| **30** | L4 `13::model` | **L4 `NetRegistry` 3분리, $O(K)$ `WeightBufferBinder`, $O(1)$ `AliasGroupId` 검증 & `AdapterBank` `ArcSwap` 핫스왑** ([puml](diagrams/05-sequence/puml/30-l4-net-registry-3way-split-alias-group-and-adapter-swap.puml) · [png](diagrams/05-sequence/rendered/30-l4-net-registry-3way-split-alias-group-and-adapter-swap.png)) | `32` | 64b `MappedFile` $O(K)$ 바인딩 → `alt` `AliasGroupId` VA 불일치 거부 vs 통과 → `ArcSwap` 무잠금 LoRA | ✅ |
| **31** | L4 `13::pmap/state` | **L4 4도메인 `PrecisionMapManager` (`NetRole` 격리, `R6` 하드 미분 차단) & 4종 비학습 `StateBank` 수명주기** ([puml](diagrams/05-sequence/puml/31-l4-4domain-precision-map-hard-grad-guard-and-state-bank.puml) · [png](diagrams/05-sequence/rendered/31-l4-4domain-precision-map-hard-grad-guard-and-state-bank.png)) | `33` | `NetRole`별 4도메인 조회 → `alt` `qat_ste==None && requires_grad` 하드 에러(`R6`) vs 4종 `StateBank` 갱신 | ✅ |

### Part C — Serving & 4-Language Interop (`32`–`45`, 14종 · `04-object` `34`–`47` 대응 · Complete ✅)

| # | 계층 | 원자 시퀀스 프로토콜 | 대응 `04-object` | 핵심 동적 검증 (`par` / `alt` / `critical`) | 상태 |
| :---: | :--- | :--- | :---: | :--- | :---: |
| **32** | L5 `14::serve` | **`PrefixRadixCache` Zero-Copy 접두 공유(`dma_pin_cnt`), `ChunkedPrefill`/`Decode` 혼재 & GPU `PagedBlockMaskView`** ([puml](diagrams/05-sequence/puml/32-prefix-radix-cache-chunked-prefill-and-paged-mask-view.puml) · [png](diagrams/05-sequence/rendered/32-prefix-radix-cache-chunked-prefill-and-paged-mask-view.png)) | `34` | Radix 히트 → `alt` `dma_pin_cnt==1` 퇴거 차단 vs LRU 퇴거 → `1,536+512=2,048` 예산 & Philox 샘플링 | ✅ |
| **33** | L5 `14`/`15` · L0 `03` | **Disaggregated Prefill→Decode Paged KV RDMA 전송 (1× 부트 MR, mTLS+HMAC, 4-Span Batch, 양단 리스 & CQ `eventfd`)** ([puml](diagrams/05-sequence/puml/33-disaggregated-prefill-decode-paged-kv-rdma-transfer.puml) · [png](diagrams/05-sequence/rendered/33-disaggregated-prefill-decode-paged-kv-rdma-transfer.png)) | `35` | 1× MR + mTLS/HMAC Grant → 양단 `PageLeaseGuard` → 4 SG-WR `submit_batch` → ARM64 Release + CQ `eventfd` | ✅ |
| **34** | L5 `14`/`15` | **RDMA 피어 격리 `TransportAborted` 장애 회수 & 이기종 `PagedStatePool` (KV/SSM/SNN) 무중단 지속** ([puml](diagrams/05-sequence/puml/34-rdma-peer-abort-lease-recovery-and-paged-state-pool.puml) · [png](diagrams/05-sequence/rendered/34-rdma-peer-abort-lease-recovery-and-paged-state-pool.png)) | `36` | Node 3 `IBV_QPS_ERR` → L0 QP 리셋(`0 os._exit(1)`) → `[914,919]` 취소·리스 `Drop` ∥ 생존 KV/SSM/SNN 무중단 | ✅ |
| **35** | L5 `15`/`14` · L4 `13` | **`SpeculativeDecodeCoordinator` K=5 Draft → 1× Target 검증 & 활성 `PageLeaseGuard` 리와인드 차단** ([puml](diagrams/05-sequence/puml/35-speculative-decode-verify-and-page-lease-rewind-block.puml) · [png](diagrams/05-sequence/rendered/35-speculative-decode-verify-and-page-lease-rewind-block.png)) | `37` | `Draft(1B)` K=5 → `Target(70B)` 1× 검증 → `alt` `dma_pin_cnt==1` `HalEventToken` 지연 해제 vs 즉시 `+512 KiB` 반환 | ✅ |
| **36** | L5 `15::mlora` · L4 `13` | **`Multi-LoRA SGMV` 이기종 랭크 `r={0,8,16,32}` Zero-Padding 그룹화 & 단일 런치 융합 실행** ([puml](diagrams/05-sequence/puml/36-multi-lora-sgmv-heterogeneous-rank-single-launch.puml) · [png](diagrams/05-sequence/rendered/36-multi-lora-sgmv-heterogeneous-rank-single-launch.png)) | `38` | `AdapterBank` `ArcSwap` → `radix_sort` 4세그먼트(0 패딩) → Q4_K 베이스 GEMM + 1회 `FusedSgmv` 누적 | ✅ |
| **37** | L5 `15::ltel` · L3b `10` | **`LiveTelemetrySidecar` 1%/이상치 `try_push`, 유한 링 포화 `DropCounter` & `CorePartition::Inspect` 격리 드레인** ([puml](diagrams/05-sequence/puml/37-live-telemetry-sidecar-sampled-ring-and-drop-counter.puml) · [png](diagrams/05-sequence/rendered/37-live-telemetry-sidecar-sampled-ring-and-drop-counter.png)) | `39` | 32B POD `try_push` → `alt` 정상 적재 vs 4,096 포화 `DropNewest` + `DropCounter` → `Inspect` 드레인 + 이상치 프로브 | ✅ |
| **38** | Interop-1 `16` · L0 `02` | **Zero-Pickle `.pt2` (ZIP-Slip & 5대 Pickle 거부) & 64-bit `pal::MappedFile` GGUF v3 Zero-Copy 바인딩** ([puml](diagrams/05-sequence/puml/38-zero-pickle-pt2-zip-slip-and-gguf-v3-64b-mmap.puml) · [png](diagrams/05-sequence/rendered/38-zero-pickle-pt2-zip-slip-and-gguf-v3-64b-mmap.png)) | `40` | `alt` `../../` ZIP-Slip·Pickle 거부 vs 64b `MappedFile` + `checked_add` → `(dev, storage_id, dtype)` 중복 제거 | ✅ |
| **39** | Interop-1 `16` · L3a `09` | **`TorchAtenFxDialectBridge` → 단조 `IrVersionUpgrader`($v4 \to v6$) → `DialectVerifier` → `EquivalenceVerifier`** ([puml](diagrams/05-sequence/puml/39-ir-version-upgrader-dialect-verifier-and-equiv-verifier.puml) · [png](diagrams/05-sequence/rendered/39-ir-version-upgrader-dialect-verifier-and-equiv-verifier.png)) | `41` | 스트리밍 파싱 → `const IR_UPGRADE_CHAIN` In-Place → `DialectVerifier` → `layer_sqnr` & `dim∈{0,1,2,128}` 반례 | ✅ |
| **40** | Interop-2 `17`/`18` · L1 `05` | **Pure C99 `libsynop` (`256B Desc`) · C++20 `8B` `noexcept` RAII 소멸 & `EDEL` `HalEventToken` GPU UAF 봉쇄** ([puml](diagrams/05-sequence/puml/40-c99-libsynop-cpp20-raii-and-edel-gpu-uaf-seal.puml) · [png](diagrams/05-sequence/rendered/40-c99-libsynop-cpp20-raii-and-edel-gpu-uaf-seal.png)) | `42` | `synop_abi_handshake` → `dtor ~TensorHandle() noexcept` → `Arc 1→0` `EDEL` `record_stream` → `DFQ` Stream 3 후 해제 | ✅ |
| **41** | Interop-2 `18`/`17` · L1 `05` | **Python `DLPack v1.3` · Java Panama `MemorySegment` · TypeScript N-API v9 3대 관리 언어 Zero-Copy 공유** ([puml](diagrams/05-sequence/puml/41-three-managed-languages-zero-copy-dlpack-panama-napi.puml) · [png](diagrams/05-sequence/rendered/41-three-managed-languages-zero-copy-dlpack-panama-napi.png)) | `43` | 단일 64 MiB `UnifiedBuffer` → `PINNED_IMMUTABLE` → `par` Py Exchange-API / JVM Panama / TS External `ArrayBuffer` | ✅ |
| **42** | Interop-2 `18`/`17` | **4언어 FFI 비정상 수명·교차 스레드 경합 시퀀스 (PEP 703 No-GIL / Panama 조기 `Arena.close()` / TS GC 스윕)** ([puml](diagrams/05-sequence/puml/42-four-language-ffi-abnormal-lifetime-and-thread-race.puml) · [png](diagrams/05-sequence/rendered/42-four-language-ffi-abnormal-lifetime-and-thread-race.png)) | `44` | GPU Stream 2 중 `par` Py `ThreadId`/`Py_IsInitialized()` / JVM `JVM_ARENA_PINNED` / TS `napi_ref` → `HalEventToken` 후 해제 | ✅ |
| **43** | Interop-2 `17::aot` · L1 `05` | **Standalone AOT `SynopModelContainer` 이중 가중치 핫 스왑 (`WritePriorityRwLock` `gen 2→3` & `InFlight` 드레인)** ([puml](diagrams/05-sequence/puml/43-aot-synop-model-container-dual-weight-hotswap.puml) · [png](diagrams/05-sequence/rendered/43-aot-synop-model-container-dual-weight-hotswap.png)) | `45` | `291/291` 검증 → `WritePriorityRwLock` 슬롯 플립 → `par` 신규 `gen 3` 실행 ∥ 진행 중 `gen 2` `HalEventToken` 후 언맵 | ✅ |
| **44** | Interop-2 `17::pfw` | **`PanicFirewall` C-ABI 양방향 `catch_unwind` · `*mut` NULL 차단 · `dlclose()` 안전 `Copy` TLS & `synop_last_error_utf8()`** ([puml](diagrams/05-sequence/puml/44-panic-firewall-c-abi-error-trap-and-dlclose-safe-tls.puml) · [png](diagrams/05-sequence/rendered/44-panic-firewall-c-abi-error-trap-and-dlclose-safe-tls.png)) | `46` | `alt` NULL / 패닉 / 역콜백 오류 → 양방향 `catch_unwind` → `Copy [u8; 1024]` TLS 갱신 → `SynopStatus` & 안전 언로드 | ✅ |
| **45** | Interop-2 `18::wasm` · `01/01b` | **브라우저/엣지 `@synop-rs/synop-web` (`wasm32` `no_std` 64연산 `ops-core` → WebGPU/WGSL → `[Symbol.dispose]()` 해제)** ([puml](diagrams/05-sequence/puml/45-browser-edge-synop-web-wasm32-webgpu-no-std.puml) · [png](diagrams/05-sequence/rendered/45-browser-edge-synop-web-wasm32-webgpu-no-std.png)) | `47` | `no_std` 검증 → WGSL 실행(0 PAL / 0 L6) → TC39 `using` 탈출 `[Symbol.dispose]()` → `gpuBuffer.destroy()` | ✅ |

### Part D — L6 Framework & `ADR-018`/`ADR-019` Paradigms (`46`–`62`, 17종 · `04-object` `48`–`64` 대응 · Complete ✅)

| # | 계층 | 원자 시퀀스 프로토콜 | 대응 `04-object` | 핵심 동적 검증 (`par` / `alt` / `critical`) | 상태 |
| :---: | :--- | :--- | :---: | :--- | :---: |
| **46** | L6 `19` · L1 `05` | **L6 `ControlPlaneRuntime` (mTLS/UDS) · `PolicyGuardEngine` → `ControlTransaction` 프리-스냅샷, 프로브 & 승격/롤백** ([puml](diagrams/05-sequence/puml/46-l6-control-plane-policy-guard-and-atomic-tx-rollback.puml) · [png](diagrams/05-sequence/rendered/46-l6-control-plane-policy-guard-and-atomic-tx-rollback.png)) | `48` | mTLS/UDS 관측 → `PinnedStagingRing` 사전 스냅샷 → `PHDSP` 적용 → 마이크로 프로브 → `alt` 승격 `v13` vs 즉시 롤백 `v12` | ✅ |
| **47** | L6 `19` · L1 `05` · L0 `02` | **Zero-Pickle `96B` SHA-256 `SynopCheckpointManifestHeader`, `CorePartition::Io` 무-GIL 업로더 & 원자 CAS `CURRENT`** ([puml](diagrams/05-sequence/puml/47-zero-pickle-sha256-checkpoint-manifest-and-cas-current.puml) · [png](diagrams/05-sequence/rendered/47-zero-pickle-sha256-checkpoint-manifest-and-cas-current.png)) | `49` | `HalEventToken` D2H → 불변 `ckpt_v00013` 샤드 + `96B` SHA-256 `fsync` → 단일 `rename(CURRENT)` + 리니지 GC | ✅ |
| **48** | L6 `20` · L3a `08` · L1 `05` | **`DistributedStepOrchestrator` 정적 `StepAction`, 2-스트림 동시 `OverlapFB(F ∥ I)`, 버블 `W`, RAII Join & `OrderedSequencer`** ([puml](diagrams/05-sequence/puml/48-distributed-step-orchestrator-step-action-and-overlap-fb.puml) · [png](diagrams/05-sequence/rendered/48-distributed-step-orchestrator-step-action-and-overlap-fb.png)) | `50` | Kahn/Rank-Parity 정적 검증 → `par` `Forward(s=0)` ∥ `BwdInput(s=1)` → 버블 `W` → RAII `UnevenStepBarrier` & `StepBoundaryMarker` | ✅ |
| **49** | L6 `20` · L3b `11` | **L6 비동기 `DynamicLossScaler` (`non_finite_flag` GPU 직결 `step_conditional`) & `ParamPath` `StateSlot` AdamW** ([puml](diagrams/05-sequence/puml/49-dynamic-loss-scaler-step-conditional-and-stateslot-adamw.puml) · [png](diagrams/05-sequence/rendered/49-dynamic-loss-scaler-step-conditional-and-stateslot-adamw.png)) | `51` | L3b `ReduceOp::Max {0,1}` GPU 직결 → `alt` `*skip_flag!=0` 인-커널 스킵+백오프 vs `*skip_flag==0` AdamW 갱신(0 호스트 스톨) | ✅ |
| **50** | L6 `20`/`19` · L5 `14`/`15` | **`OptionalRlWorkflowPlugin` GRPO 폐루프 (L5 순수 롤아웃 → L6 업데이트 → `19::CKPTM` 동기화 → `15::I_GOV` 컷오버)** ([puml](diagrams/05-sequence/puml/50-optional-rl-workflow-plugin-rollout-and-atomic-weight-sync.puml) · [png](diagrams/05-sequence/rendered/50-optional-rl-workflow-plugin-rollout-and-atomic-weight-sync.png)) | `52` | L5 순수 추론 4,096 궤적 → L6 GRPO 갱신 → `19::CKPTM Gen 64` 커밋 → `15::I_GOV` `WritePriorityRwLock` 컷오버(`INV-5`) | ✅ |
| **51** | L6 `20`/`19` · L0 `02`/`03` | **클러스터 장애 감지 (Linux D-state `WorkerWatchdog`) → `ElasticRendezvous` $O(1)$ CAS → `ReconfigureNCCL` (`epoch 3→4`)** ([puml](diagrams/05-sequence/puml/51-cluster-fault-dstate-watchdog-and-reconfigure-nccl-quorum.puml) · [png](diagrams/05-sequence/rendered/51-cluster-fault-dstate-watchdog-and-reconfigure-nccl-quorum.png)) | `53` | `SharedMemIpc` D-state 감지 → Rank 7 단독 종료(`0` 자폭) → $O(1)$ CAS 라운드 4 → UUID `compareSet` `shrink+grow` → `v13` 복원 | ✅ |
| **52** | L6 `19` · `16` · L1 `05` | **분산 체크포인트 2단계 플래닝, Sweep-Line `ReadItem` `8→6` 리샤딩 & `CorePartition::Io` 부분 `pread` H2D 복원** ([puml](diagrams/05-sequence/puml/52-dcp-two-stage-planning-and-8-to-6-sweepline-resharding.puml) · [png](diagrams/05-sequence/rendered/52-dcp-two-stage-planning-and-8-to-6-sweepline-resharding.png)) | `54` | L1 `local_hypercube_slice` + $O(K)$ 소유권 → Sweep-Line `8→6`(11.18 MB) → 부분 `pread` → `HalEventToken` H2D 복원 | ✅ |
| **53** | `ADR-018` SNN | **SNN 순수 함수형 `SpikingStateSlot` → 32× `BitPacked1` → Add-Only `spike_matmul` → Surrogate / 온라인 `e-prop` & 항상성** ([puml](diagrams/05-sequence/puml/53-snn-bitpacked1-spiking-state-slot-surrogate-and-eprop.puml) · [png](diagrams/05-sequence/rendered/53-snn-bitpacked1-spiking-state-slot-surrogate-and-eprop.png)) | `55` | `SpikingStateSlot` 갱신 → 64 KiB `BitPacked1` → Add-Only `spike_matmul` → `alt` Surrogate BPTT vs $O(1)$ `e-prop` + 항상성 가드 | ✅ |
| **54** | `ADR-018` GNN | **GNN METIS/Halo `GraphNeighborSampler` → UVA/RDMA 피처 → 불변 `CSR/CSC` `gSDDMM+gSpMM` → 차수 인식 워프 로드밸런싱** ([puml](diagrams/05-sequence/puml/54-gnn-csr-csc-topology-neighbor-sampler-and-gspmm-sddmm.puml) · [png](diagrams/05-sequence/rendered/54-gnn-csr-csc-topology-neighbor-sampler-and-gspmm-sddmm.png)) | `56` | METIS/Halo 샘플링 → UVA/RDMA 32 MiB 페치 → `CSR` 융합 순전파(0 `[|E|,d]`) → `CSC` 원자리스 역전파 + 과평활 가드 | ✅ |
| **55** | `ADR-018` Vision/3D | **Deformable `DCNv4` (`FP32_COORD_REQUIRED` + Zero-`im2col` `NHWC`) & 3D `SparseVoxel3D` 27-오프셋 `implicit_sparse_gemm`** ([puml](diagrams/05-sequence/puml/55-deformable-dcnv4-fp32-coord-and-3d-sparse-voxel-grid.puml) · [png](diagrams/05-sequence/rendered/55-deformable-dcnv4-fp32-coord-and-3d-sparse-voxel-grid.png)) | `57` | `par` `offset_proj` FP32 핀닝 + `NHWC` 융합 + 단일 패스 역전파/OOB 가드 ∥ 0.19% 점유 `SparseVoxel3D` 27-오프셋 Rulebook 실행 | ✅ |
| **56** | `ADR-018/019` Spectral | **Spectral FFT/FNO (`pal::DynamicLib` `cuFFT`/Stockham → `SpectralPlanCache` → `rfft_nd` → `32×32` 절단 → `irfft_nd` 수반)** ([puml](diagrams/05-sequence/puml/56-spectral-fft-fno-plan-cache-and-complex-mode-truncation.puml) · [png](diagrams/05-sequence/rendered/56-spectral-fft-fno-plan-cache-and-complex-mode-truncation.png)) | `58` | 동적 `cuFFT`/Stockham 로딩 → LRU 32 MiB 슬랩 히트 → `rfft_nd` → 32.25× 복소 절단 → `irfft_nd` 해석 에르미트 VJP | ✅ |
| **57** | `ADR-018` Equivariant | **Equivariant `E(3)/SE(3)` (240채널 Irreps + FP32 $Y_l^m$ → 41/729 희소 CG `segmented_tp` → 보존력 이중 역전파)** ([puml](diagrams/05-sequence/puml/57-equivariant-e3-se3-segmented-tensor-product-and-cg-table.puml) · [png](diagrams/05-sequence/rendered/57-equivariant-e3-se3-segmented-tensor-product-and-cg-table.png)) | `59` | 240채널 Zero-Pad + FP32 $Y_l^m$ → 상수 캐시 41/729 희소 CG `segmented_tp+gSpMM` → 이중 역전파 $F_i=-\partial E/\partial r_i$ | ✅ |
| **58** | `ADR-019` Scan | **`TemporalScanOps` 3-모드 디스패치 (Mode 1 Revolve 순차 · Mode 2 `128×64` SSD/DeltaNet/TTT · Mode 3 FP32 `dp_scan`)** ([puml](diagrams/05-sequence/puml/58-temporal-scan-ops-3mode-ssd-deltanet-ttt-and-dp-scan.puml) · [png](diagrams/05-sequence/rendered/58-temporal-scan-ops-3mode-ssd-deltanet-ttt-and-dp-scan.png)) | `60` | 단일 `09::RegionId(Scan)` → `alt` Mode 1 Binomial Revolve / Mode 2 Tensor-Core SSD+Blelloch / Mode 3 FP32 `dp_scan` → `PagedStatePool` | ✅ |
| **59** | `ADR-019` Sort/3DGS | **공용 `ScanSortOps` (`radix_sort`/`exclusive_scan`/`box_nms`) & 선택 3DGS `DiffTileRaster` 6.4M-키 비닝 → 역순 $O(1)$ VJP** ([puml](diagrams/05-sequence/puml/59-scan-sort-ops-and-3dgs-diff-tile-raster-binning.puml) · [png](diagrams/05-sequence/rendered/59-scan-sort-ops-and-3dgs-diff-tile-raster-binning.png)) | `61` | 6.4M `u64` 키 비닝(8,160타일) → `DiffTileRaster` 순전파(조기 종료 $T_i<10^{-4}$) → 역순 $O(1)$ FP32 VJP ∥ `box_nms` 재사용 | ✅ |
| **60** | `ADR-019` SciAI | **`ImplicitAndOdeAdjoint` 3-모드 (Anderson DEQ IFT `GMRES` · $O(1)$ 역방향 Adjoint ODE · 무-브레이크 $k$-차 PINN)** ([puml](diagrams/05-sequence/puml/60-implicit-ode-adjoint-deq-continuous-and-kth-pinn.puml) · [png](diagrams/05-sequence/rendered/60-implicit-ode-adjoint-deq-continuous-and-kth-pinn.png)) | `62` | `08::IDiffOracle` → `alt` Anderson DEQ + `06::GMRES` / RK45 + 역방향 Adjoint ODE / 컴파일 `JVP(VJP)` $k$-차 PINN | ✅ |
| **61** | `ADR-019` GenAI | **L6 `DiffusionFlowWorkflow` (Rectified Flow-Matching + CFG → `step_conditional` → `HalEventToken` 비동기 `EMA` → ODE 샘플링)** ([puml](diagrams/05-sequence/puml/61-l6-diffusion-flow-workflow-cfg-and-async-ema.puml) · [png](diagrams/05-sequence/rendered/61-l6-diffusion-flow-workflow-cfg-and-async-ema.png)) | `63` | `Philox` 노이즈+CFG → `step_conditional` → `par` 다음 배치 컴퓨트 ∥ Stream 1 비동기 `EMA` → `NFE=28` ODE + `19::CKPTM` 저장 | ✅ |
| **62** | `ADR-019` DLRM | **DLRM `FusedRaggedEmbedding` (3계층 HBM↔Host↔NVMe 캐시 → Zero-Unpooled 융합 갱신 → Table/Col/Row `AllToAll` 중첩)** ([puml](diagrams/05-sequence/puml/62-dlrm-fused-ragged-embedding-3tier-cache-and-alltoall.puml) · [png](diagrams/05-sequence/rendered/62-dlrm-fused-ragged-embedding-3tier-cache-and-alltoall.png)) | `64` | 393k 래그드 조회 → `alt` HBM(94.2%) / Host(5.3%) / NVMe(0.5%) → 융합 풀링+갱신 → `par` 선형 SSA `AllToAll` ∥ 하단 MLP | ✅ |

### Part E — v2.0 Looped Models, Multimodal 6-Domain, Physical AI & SubCubic-LLM Protocols (`63`–`71`, 9종 · `04-object` `65`–`73` 대응 · Complete ✅)

| # | 계층 | 원자 시퀀스 프로토콜 | 대응 `04-object` | 핵심 동적 검증 (`par` / `alt` / `critical`) | 상태 |
| :---: | :--- | :--- | :---: | :--- | :---: |
| **63** | L0 · L3 · L5 | **CUDA L2 영속성 피닝 & `Dory 2.0` / `DLoop` 신뢰도 게이트 자가 추측 디코딩** ([puml](diagrams/05-sequence/puml/63-cuda-l2-pinning-and-dory2-dloop-self-speculative-decode.puml) · [png](diagrams/05-sequence/rendered/63-cuda-l2-pinning-and-dory2-dloop-self-speculative-decode.png)) | `65`, `70` | `critical` `StreamL2PinGuard` RAII 피닝 → `alt` 신뢰도 게이트 통과 vs 거절 `rewind_layer_sequence` | ✅ |
| **64** | L5 `synop-serve` | **Continuous Depth Batching (`CDB`), ACT/Engram 압축 & Parallel `LoopFold` 대각 웨이브프론트** ([puml](diagrams/05-sequence/puml/64-continuous-depth-batching-and-parallel-loop-folding.puml) · [png](diagrams/05-sequence/rendered/64-continuous-depth-batching-and-parallel-loop-folding.png)) | `70` | `alt` ACT/Engram 조기 정지 슬롯 압축 → `LoopFold` 대각선 웨이브프론트 배치 실행 | ✅ |
| **65** | L3 `synop-nn` | **`Intern-S2-Mobius` 지식-추론 분리 (`SharedMemoryFfnPool` & 간접 역방향 잔차)** ([puml](diagrams/05-sequence/puml/65-intern-s2-mobius-shared-memory-ffn-and-indirect-backward-residual.puml) · [png](diagrams/05-sequence/rendered/65-intern-s2-mobius-shared-memory-ffn-and-indirect-backward-residual.png)) | `67` | $M$ 어텐션 리즈너 → 전역 `SharedMemoryFfnPool` 공유 조회 → `MobiusBackwardResidual` 간접 결합 | ✅ |
| **66** | L3 · L5 | **`Looped-DiT` Dual-Loop Carry, Seamless Cycle Shift & L5 `TeaCache`/`TaylorSeer` 스텝 스킵** ([puml](diagrams/05-sequence/puml/66-looped-dit-dual-loop-carry-and-taylorseer-teacache-skip.puml) · [png](diagrams/05-sequence/rendered/66-looped-dit-dual-loop-carry-and-taylorseer-teacache-skip.png)) | `68` | `DualLoopStateCarry` + `LatentCycleShiftSchedule` → `alt` `TeaCache`/`TaylorSeer` 외삽 스킵 vs 풀 스텝 | ✅ |
| **67** | L3 · L5 | **`InternVL3.5 ViR` 적응 라우팅, `InternVideo 2.5/3 HiCo` 압축 & `DvD` 비동기 비전-프리필** ([puml](diagrams/05-sequence/puml/67-internvl35-vir-dvd-prefill-and-internvideo-hico-compression.puml) · [png](diagrams/05-sequence/rendered/67-internvl35-vir-dvd-prefill-and-internvideo-hico-compression.png)) | `69`, `71` | `ViR` 패치 해상도 라우팅 + `HiCo` 시공간 압축 → `alt` `DvD` 비동기 비전 인코드 티켓 프리필 중첩 | ✅ |
| **68** | L1 · L3 · L5 | **통합 스트리밍/오프라인 ASR (라이브 모드 전환, `Moonshine v2 Ergodic`, `Parakeet-TDT` & `Moshi` CoW 바지인)** ([puml](diagrams/05-sequence/puml/68-streaming-tdt-ergodic-asr-mode-switch-and-cow-barge-in.puml) · [png](diagrams/05-sequence/rendered/68-streaming-tdt-ergodic-asr-mode-switch-and-cow-barge-in.png)) | `66`, `69`, `71` | `critical` $O(W)$ 에르고딕 링 갱신 → `TDT` 듀레이션 스킵 → `alt` 사용자 바지인 감지 시 CoW 즉시 롤백 | ✅ |
| **69** | L1 · L5 · L6 | **비디오 생성 & 월드모델 (`FramePack` $O(1)$ KV, `Radial`/`SVG2`/`Sage` 어텐션, `Self-Forcing` & `CausVid`)** ([puml](diagrams/05-sequence/puml/69-video-radial-svg2-framepack-rolling-kv-and-causvid-rollout.puml) · [png](diagrams/05-sequence/rendered/69-video-radial-svg2-framepack-rolling-kv-and-causvid-rollout.png)) | `66`, `71`, `72` | `FramePack` $O(1)$ 롤링 압축 → `alt` `Radial`/`SVG2`/`Sage` 어텐션 분기 → `Self-Forcing`/`CausVid` 증류 | ✅ |
| **70** | L1 · L3 · L5 · L6 | **피지컬 AI 200Hz 듀얼 시스템 RTC 접두 인페인팅, `FAST` 코덱 & L6 `FQL`/`ReinFlow` 갱신** ([puml](diagrams/05-sequence/puml/70-async-dual-system-200hz-rtc-prefix-inpaint-and-fql-reinflow-update.puml) · [png](diagrams/05-sequence/rendered/70-async-dual-system-200hz-rtc-prefix-inpaint-and-fql-reinflow-update.png)) | `66`, `71`, `72` | `par` 저속 S2 VLM 계획 ∥ 200Hz S1 RTC 접두 인페인팅 → `alt` `NaN`/한계 초과 E-Stop vs 안전 액추에이션 + `FQL`/`ReinFlow` | ✅ |
| **71** | L1 · L1.5 · L5 | **SubCubic-LLM (`arXiv:2612.40290`): $\mathcal{K}_1 + 6\times\mathcal{K}_4$ SwiGLU 퓨전, TP 타일 인터리빙 & 4-상태 KV↔$I^W$ 이진 퇴거** ([puml](diagrams/05-sequence/puml/71-subcubic-k1-k4-swiglu-tile-interleave-and-dyadic-eviction.puml) · [png](diagrams/05-sequence/rendered/71-subcubic-k1-k4-swiglu-tile-interleave-and-dyadic-eviction.png)) | `73` | `alt` Dyadic 퇴거·Prefill 스트리밍 vs Decode Cubic Cut-Off → $\mathcal{K}_1+6\times\mathcal{K}_4$ SwiGLU → `par` 타일 인터리빙(`<=1` 유휴) ∥ TP `AllReduce` | ✅ |

---

## 3. 기존 레거시 4종 → 62종 원자 시퀀스 승계 맵

| 기존 레거시 파일 (`diagrams/05-sequence/puml/`) | 승계·원자 분해 대상 (`05-sequence` 신규 번호) |
| :--- | :--- |
| `01-parallel-cpu-dispatch.puml` | **`03`** (L0 Parallel CPU 32-Core 2-NUMA, `wake_subset`, 스택 `SyncBarrier`, `DenormalGuard`, THP)로 정밀 승격 |
| `02-realtime-grad-param-inspection.puml` | **`26`** (세션·락프리 서브큐·DMA 오프로드) + **`27`** (MTA·`AllocTagRecord`·N-Shadow SQNR·`Arrow-SoA`)로 2분할 |
| `03-ml-framework-translation.puml` | **`38`** (`.pt2` ZIP-Slip & GGUF 64b mmap) + **`39`** (`IrVersionUpgrader`·`DialectVerifier`·`0/1` 반례) + **`41`** (`DLPack v1.3` 3언어 공유)로 3분할 |
| `04-e2e-precision-control.puml` | **`46`** (`ControlPlaneRuntime`·`ControlTransaction` 프리-스냅샷·승격/롤백) + **`47`** (CAS `CURRENT`) + **`40`–`45`** (4언어 FFI)로 원자 분해 |

---

## 4. 완료된 원자 시퀀스 엔지니어링 상세 (§4.1 ~ §4.62)

### Part A — Compute Core (§4.1 ~ §4.16)

#### 4.1 Static `CORE_OP_TABLE` 부트스트랩(`OnceLock`) & `synop_plugin_init()` `ArcSwap` RCU 등록 (`01`)
- **다이어그램**: [01-static-core-op-table-bootstrap-and-arcswap-oot-registration.puml](diagrams/05-sequence/puml/01-static-core-op-table-bootstrap-and-arcswap-oot-registration.puml) ([PNG](diagrams/05-sequence/rendered/01-static-core-op-table-bootstrap-and-arcswap-oot-registration.png))
- **무-`.init_array` 부트스트랩 & 콜드-핫 락 분리**: `synop_runtime_init()`(`OnceLock`)이 `.rodata CORE_OP_TABLE`(64×64B, 0B heap)을 명시 참조해 ThinLTO `--gc-sections`에서 whole-archive 핵 없이 고정한다. 동적 OOT 플러그인은 콜드 `ExtOpRegistrationMutex` 내부에서 `OpCode(0..0x7FFF)` 충돌 시 즉시 `Err(OpNameCollision)`으로 거부되고, 정상 OOT 연산(`0x8001`)은 `ArcSwap::swap(Release)`로 게시되며 핫패스 리더들은 무잠금 `Acquire`로 `gen 1` 안전 회수와 동시 실행된다.

#### 4.2 `TensorMeta` 뷰 슬라이싱(`BlockAlignmentGuard`) & `O(1)` `Arc` CoW 쓰기 분기 (`02`)
- **다이어그램**: [02-tensor-meta-block-alignment-guard-and-arc-cow-write-fork.puml](diagrams/05-sequence/puml/02-tensor-meta-block-alignment-guard-and-arc-cow-write-fork.puml) ([PNG](diagrams/05-sequence/rendered/02-tensor-meta-block-alignment-guard-and-arc-cow-write-fork.png))
- **블록 경계 보호 & 순수 함수형 CoW**: `01::BlockAlignmentGuard(G1-Q1)`가 비정렬 `Q4_K` 슬라이스(`128 % 256 != 0`)를 즉시 `Err(UnalignedBlockSlice)`로 차단해 암묵적 역양자화 OOM을 봉쇄한다. `cow_clone()`은 `O(1)` `Arc::clone`으로 56 MiB 버퍼를 공유하며, 쓰기 요청 시 `strong_ref == 2`이면 `BufferRole::Activation` 신규 버퍼를 분기 할당하고 `strong_ref == 1`일 때만 제자리 재사용한다.

#### 4.3 Parallel CPU 32-Core 2-NUMA 디스패치 (`wake_subset`, 스택 `SyncBarrier`, `DenormalGuard`, THP) (`03`)
- **다이어그램**: [03-parallel-cpu-numa-sync-barrier-dispatch.puml](diagrams/05-sequence/puml/03-parallel-cpu-numa-sync-barrier-dispatch.puml) ([PNG](diagrams/05-sequence/rendered/03-parallel-cpu-numa-sync-barrier-dispatch.png))
- **무-OpenMP 파티션 격리 & Spurious-Wakeup 안전 조인**: 호출자 스택에 0B 힙 `SyncBarrier(remaining=16)`를 배치하고 `CorePartition::Infer` 워커만 `wake_subset`으로 기상(`Inspect`/`Io` 코어 완전 격리)한다. NUMA-0/1 워커는 병렬(`par`)로 `DenormalGuard` RAII 진입 → 로컬 2 MiB THP First-Touch → VLA SIMD 실행 후 `fetch_sub(AcqRel)`을 수행하며, 호출자는 `while remaining.load(Acquire) != 0` 루프로 Spurious Wakeup을 안전하게 차단한다.

#### 4.4 `13-Row PAL` 동적 드라이버 로딩(`cuGetProcAddress_v2`) & Post-Fork `FORK_GENERATION` 가드 (`04`)
- **다이어그램**: [04-pal-dynamic-driver-loader-and-post-fork-guard.puml](diagrams/05-sequence/puml/04-pal-dynamic-driver-loader-and-post-fork-guard.puml) ([PNG](diagrams/05-sequence/rendered/04-pal-dynamic-driver-loader-and-post-fork-guard.png))
- **무-정적 SDK 링크 & 대칭 Post-Fork 트랩**: 3-OS 커널 차이를 `02::pal` 13행 방화벽에 종결하고 `cuGetProcAddress_v2`로 `12000/12030/12080` ABI를 핀닝하며 부재 `libamdhip64.so`는 `device_count = 0`으로 우아 강등한다. `Cpu:0/Cuda:0/Vulkan:0/Oot(Loihi2):0`가 `RwLock<Vec<Arc<dyn HardwareDevice>>>`에 공존하며, `fork(2)` 시 대칭 `pthread_atfork`가 `FORK_GENERATION(1 -> 2)`을 증가시켜 자식 프로세스의 구 컨텍스트 호출을 즉시 `Err(HalError::ForkedChildContextInvalid)`로 차단한다.

#### 4.5 CUDA/HIP Graph 캡처, `PrivatePool` VA 격리 & 노드 14 실패 시 2× LIFO RAII 롤백 (`05`)
- **다이어그램**: [05-cuda-graph-capture-va-isolation-and-2x-raii-rollback.puml](diagrams/05-sequence/puml/05-cuda-graph-capture-va-isolation-and-2x-raii-rollback.puml) ([PNG](diagrams/05-sequence/rendered/05-cuda-graph-capture-va-isolation-and-2x-raii-rollback.png))
- **VA 완전 격리 & 결정론적 2× LIFO RAII 롤백**: 캡처 진입 시 128 MiB `PrivatePool`을 4 GiB `Regular` 풀과 0B VA 겹침으로 격리하고 `StreamKey(s=4, gen=9)`로 ABA 재사용을 봉쇄한다. 노드 14 오류 발생 시 `GraphPoolGuard`가 먼저 해제되어 `PoolCheckpointState` 기준으로 48 MiB를 되감고 라우팅을 복원한 뒤, `GraphCaptureGuard`가 부분 `CUgraph`를 폐기하고 sticky error를 소거한다.

#### 4.6 Apple Silicon 3단 AOT Metallib 선택, `commitAndContinue(16)` & 4티어 UMA Zero-Copy (`06`)
- **다이어그램**: [06-apple-silicon-metal-3tier-metallib-and-uma-zerocopy.puml](diagrams/05-sequence/puml/06-apple-silicon-metal-3tier-metallib-and-uma-zerocopy.puml) ([PNG](diagrams/05-sequence/rendered/06-apple-silicon-metal-3tier-metallib-and-uma-zerocopy.png))
- **무-JIT 3단 AOT Metallib & Rust `Arc` UMA SSOT**: `-weak_framework Metal` 초기화 후 `metal_41 > 40 > basic` 3단 AOT 셰이더를 선택하고 `commitAndContinue(16)`·`inflight_cbs <= 32`·`@autoreleasepool`으로 `COMMIT_AND_WAIT` 스톨을 금지한다. 4티어 UMA는 `MTLStorageModeShared` 물리 페이지(`128B` L2 정렬)를 0B 복사로 공유하되 Rust `Arc`가 단일 수명 SSOT를 유지하고 `MTLSharedEvent`를 24B `HalEventToken`으로 투영한다.

#### 4.7 이기종 가속기 통합 24B `HalEventToken` 무-폴링 동기화 (Vulkan · TPU PJRT · NPU Fence) (`07`)
- **다이어그램**: [07-heterogeneous-hal-event-token-vulkan-tpu-npu-sync.puml](diagrams/05-sequence/puml/07-heterogeneous-hal-event-token-vulkan-tpu-npu-sync.puml) ([PNG](diagrams/05-sequence/rendered/07-heterogeneous-hal-event-token-vulkan-tpu-npu-sync.png))
- **단일 24B 동기화 화폐 & 무-폴링 종료**: Vulkan `VkSemaphore(TIMELINE u64)`, TPU `PJRT_Event`, NPU `ID3D12Fence`/ANE를 디바이스별 `EventPool` 내부에 은닉하고 상위 계층에는 단일 24B `Copy HalEventToken`만 노출한다. `vkQueueWaitIdle`과 `100us` 바쁜 폴링을 금지하며 비차단 카운터 조회·콜백 완료와 `DeterministicDrain` 종료를 보장한다.

#### 4.8 VMM 확장 할당, `AutoStreamUseTracker` 교차 스트림 기록 & HoL-Free `DeviceDeferredFreeQueue` 회수 (`08`)
- **다이어그램**: [08-vmm-expandable-alloc-autostream-and-deferred-free.puml](diagrams/05-sequence/puml/08-vmm-expandable-alloc-autostream-and-deferred-free.puml) ([PNG](diagrams/05-sequence/rendered/08-vmm-expandable-alloc-autostream-and-deferred-free.png))
- **67-샤드 비재귀 VMM & 스트림별 HoL-Free 회수**: 0B 스택 검색 키와 `max_split_size = 512 MiB` Sliver Guard로 20 MiB VMM 확장 청크를 할당(`std::recursive_mutex` 금지)하고, `SmallVec<[StreamKey; 4]>` 기반 `AutoStreamUseTracker`가 수동 `recordStream` 누락 버그를 원천 차단한다. `DeviceDeferredFreeQueue`는 할당기 락 밖에서 스트림별로 분리 회수해 `dfq_s2`의 32 MiB 대기가 `dfq_s0`의 즉시 회수를 막지 않는다.

#### 4.9 NVLink/MNNVL `SymmetricSlabPool` 4단계 `MulticastSetup` (`pal::HandleTransfer`) & 락 밖 지연 해제 (`09`)
- **다이어그램**: [09-nvlink-mnnvl-symmetric-slab-multicast-setup.puml](diagrams/05-sequence/puml/09-nvlink-mnnvl-symmetric-slab-multicast-setup.puml) ([PNG](diagrams/05-sequence/rendered/09-nvlink-mnnvl-symmetric-slab-multicast-setup.png))
- **인증 4단계 멀티캐스트 & 락 밖 지연 언바인드**: `pal::Csprng` 64b `alloc_id`로 OOM 면제(`use_on_oom=false`) `SymmetricSlabPool`을 할당하고 선두 128B `SignalPad`와 페이로드(+128B)를 물리 분리한다. `CUmemFabricHandle`/`pidfd` 교환은 `02::pal::HandleTransfer`로만 수행(`/tmp/symm_mem` 금지)하며, `cuMulticastUnbind`/해제는 `HalEventToken(tl=9102)` 신호 후 할당기 락 밖에서 실행한다.

#### 4.10 `OomPressureGuard` 락 0개 진입 4단계 OOM 복구 시퀀스 (`10`)
- **다이어그램**: [10-oom-pressure-guard-out-of-lock-4stage-recovery.puml](diagrams/05-sequence/puml/10-oom-pressure-guard-out-of-lock-4stage-recovery.puml) ([PNG](diagrams/05-sequence/rendered/10-oom-pressure-guard-out-of-lock-4stage-recovery.png))
- **무잠금 4단계 OOM 에스컬레이션 & 조기 종료**: 512 MiB 할당 미스 시 모든 67-샤드 락을 해제(`shard_locks_held = 0`)한 뒤 `OomPressureGuard`에 진입해 락 내부 콜백 데드락을 원천 차단한다. Stage 1(DFQ +96 MiB)과 Stage 2(VMM 트림 +256 MiB)만으로 가용 HBM이 `180 -> 532 MiB`로 충족되면 Stage 3/4를 건너뛰며 `SymmetricSlabPool`은 면제 상태를 유지한다.

#### 4.11 `MultiOperandGeometryNormalizer` (`collapse_dims` → 32-Bit 증명 → `SplitUntil32Bit`) & `IntDividerU32` (`11`)
- **다이어그램**: [11-geometry-normalizer-32bit-proof-and-split-fallback.puml](diagrams/05-sequence/puml/11-geometry-normalizer-32bit-proof-and-split-fallback.puml) ([PNG](diagrams/05-sequence/rendered/11-geometry-normalizer-32bit-proof-and-split-fallback.png))
- **부호-스트라이드 32-Bit 증명 & 64-Bit 커널 절벽 제거**: `collapse_dims`가 4D `[8,16,32,128]`을 2D `[128,4_096]`으로 병합하고 스칼라를 0B HBM으로 리프팅한다. `1 + sum((sz-1)*abs(st_bytes)) <= i32::MAX`로 음수 스트라이드 오버플로를 차단해 3사이클 `12B IntDividerU32`를 활성화하고, 4.29B 원소 초과 입력은 `SplitUntil32Bit`으로 4개 32-bit 서브 런치로 재귀 분할한다.

#### 4.12 CuTe `DeviceMesh` 무상태 Dijkstra `Redistribute` & 선형 SSA `(TensorVal, AsyncToken)` 1회 소비 (`12`)
- **다이어그램**: [12-cute-devicemesh-dijkstra-redistribute-and-linear-ssa.puml](diagrams/05-sequence/puml/12-cute-devicemesh-dijkstra-redistribute-and-linear-ssa.puml) ([PNG](diagrams/05-sequence/rendered/12-cute-devicemesh-dijkstra-redistribute-and-linear-ssa.png))
- **선형 SSA `AffineExactlyOnce` & 무스톨 통신 중첩**: `mesh_2x4`가 CuTe `FlatLayout[4,1]`로 좌표를 매핑하고 무상태 Dijkstra로 28 MiB `AllGather`를 계획한다. 동적 `AsyncCollectiveTensor` 대신 컴파일 타임 선형 쌍 `(%val_42, %tok_9)`을 발행해 미대기·중복 대기를 컴파일 에러로 차단하고, `NodeId(402..407)` 컴퓨트를 NVLink `AllGather`와 병렬 중첩한다.

#### 4.13 FSDP 고정 `ArenaSlotBinding` 3-레인 `StreamRole` 중첩 (`AllGather` ∥ `Compute` ∥ `ReduceScatter`) (`13`)
- **다이어그램**: [13-fsdp-fixed-arena-slot-3lane-stream-overlap.puml](diagrams/05-sequence/puml/13-fsdp-fixed-arena-slot-3lane-stream-overlap.puml) ([PNG](diagrams/05-sequence/rendered/13-fsdp-fixed-arena-slot-3lane-stream-overlap.png))
- **무-리사이즈 정적 아레나 & 3-레인 하드웨어 중첩**: 컴파일 타임 고정 64 MiB `slot_23/24`(`zero_resize=true`)로 `storage.resize_` 단편화를 제거하고 `Compute`·`CommAllGather`(`reserve_comm_sms(4)`)·`CommReduceScatter`(`SingleLaunchBucket`) 3개 레인을 동시 중첩한다. 동일 스트림 대기는 생략하고 교차 스트림 핸드오프 및 Cap-K=2 HSDP 에일리어싱 방어는 24B `HalEventToken(tl=9404)`으로 엄격히 게이팅한다.

#### 4.14 `CollectiveHandle` `NcclCAbi` 비차단 디스패치, 30s `TimeoutLease`, 88B Flight Ring & SWAR NaN 검사 (`14`)
- **다이어그램**: [14-collective-handle-timeout-lease-flight-ring-and-swar-nan.puml](diagrams/05-sequence/puml/14-collective-handle-timeout-lease-flight-ring-and-swar-nan.puml) ([PNG](diagrams/05-sequence/rendered/14-collective-handle-timeout-lease-flight-ring-and-swar-nan.png))
- **락프리 집합 발행 & GPU-기준 30초 리스**: `trait NcclCAbi`가 공유 `api_mutex_` 직렬화를 제거하고 단일 `CollectiveHandle`로 3중 `Work/Future` 객체를 대체한다. `TimeoutLease`는 호스트 큐잉 오탐을 막기 위해 GPU `start_event`(`HalEventToken tl=9405`) 시점부터 30초를 기산하며, `2_048×88B repr(C)` 플라이트 링과 0.0 ms 16B SWAR NaN 스캔을 병행한다.

#### 4.15 L2 독립 `ScaledBlas v2` (NVFP4 2단계 `ScalingRecipe` & `(dev, stream)`-바운드 `cublasLt` 풀) (`15`)
- **다이어그램**: [15-l2-scaled-blas-v2-nvfp4-and-cublaslt-workspace-pool.puml](diagrams/05-sequence/puml/15-l2-scaled-blas-v2-nvfp4-and-cublaslt-workspace-pool.puml) ([PNG](diagrams/05-sequence/rendered/15-l2-scaled-blas-v2-nvfp4-and-cublaslt-workspace-pool.png))
- **명시적 2단계 스케일링 & 0B 워크스페이스 할당**: L2 `synop-tensor`는 Autograd/NN 의존성 0B(`GATE-01`) 상태로 NVFP4 2단계(`BlockWise1x16 + TensorWise`) `ScalingRecipe`와 F32 누적을 검증해 암묵적 역양자화와 `K/2` 형상 핵을 차단한다. `(DeviceHandle, StreamId)`-바운드 슬롯이 `u64 PackedIntKey` $O(1)$ LRU와 고정 32 MiB 슬랩으로 무경합 Tensor-Core GEMM을 실행한다.

#### 4.16 L2 비동기 GPU LAPACK/SVD (`+1 ULP` 쿼리, 0-스톨 `info`) & HMT `RandomizedSpectralEngine` (`16`)
- **다이어그램**: [16-l2-async-gpu-lapack-info-and-hmt-randomized-svd.puml](diagrams/05-sequence/puml/16-l2-async-gpu-lapack-info-and-hmt-randomized-svd.puml) ([PNG](diagrams/05-sequence/rendered/16-l2-async-gpu-lapack-info-and-hmt-randomized-svd.png))
- **무스톨 디바이스 `info` & 네이티브 L2 HMT SVD**: `f32::next_up()` `+1 ULP` 가드로 `> 2^24` LAPACK 워크스페이스 쿼리 절삭 과소 할당을 차단하고 `dev_info([16] I32)`를 GPU에 잔류시켜 MAGMA 왕복 스톨을 0.0 ms로 제거한다. 병행 경로인 HMT `randomized_svd`는 640 KiB 스케치로 풀 SVD(224 MiB)를 대체하며 L3b 포렌식과 SciAI에 비순환 재사용된다.

---

### Part B — Compiler, Autograd, Inspect & Model (§4.17 ~ §4.31)

#### 4.17 `EvalBoundaryTrigger` 1회 `CompileContext` 스냅샷 & Dense Arena `IrModule` 구축 (`17`)
- **다이어그램**: [17-eval-boundary-trigger-compile-context-and-arena-ir.puml](diagrams/05-sequence/puml/17-eval-boundary-trigger-compile-context-and-arena-ir.puml) ([PNG](diagrams/05-sequence/rendered/17-eval-boundary-trigger-compile-context-and-arena-ir.png))
- **1회 TLS 스냅샷 & 56B Dense Arena SSA**: `EvalBoundaryTrigger`가 `ExecutionContext(32B)`와 `ActiveProbeSignature(0x0)`를 1회 동결해 하위 패스의 TLS 읽기를 0회로 없애고 미부착 프로브 오버헤드를 0.0%로 차단한다. `IrModuleId(7)`은 56B `OpNode`를 연속 아레나에 5-핸들(`IrModuleId/RegionId/BlockId/NodeId/ValueId`)과 1급 `RegionId`/`Op::MeshCoord`로 구축한다.

#### 4.18 `PureRustSymEngine` `u_k` 지배 검증(선행 `RuntimeAssert`) & 보수적 `PointsToAliasDb` (`TooHard → SafeCopy`) (`18`)
- **다이어그램**: [18-symengine-uk-dominance-and-points-to-alias-safecopy.puml](diagrams/05-sequence/puml/18-symengine-uk-dominance-and-points-to-alias-safecopy.puml) ([PNG](diagrams/05-sequence/rendered/18-symengine-uk-dominance-and-points-to-alias-safecopy.png))
- **반-시간여행 `u_k` 지배 & 건전한 보수적 에일리어싱**: 무-SymPy `PureRustSymEngine`이 ARM64 TBI 안전 8B `SymDim`을 전파하며 미확정 `u0`에 대해 SSA 지배(`use.topo > def.topo`)와 선행 `RuntimeAssert(1 <= u0 <= 8_192)`를 강제한다. `PointsToAliasDb`는 Tarjan SCC·명시적 WAW 검증으로 `Disjoint && !ProbeAnchored`일 때만 인플레이스를 허용하고 `TooHard`는 무조건 `SafeCopy`로 라우팅한다.

#### 4.19 7-Layer `GuardKey`, 무잠금 `ArcSwap` 히트/미스, 8랭크 `all_reduce(MIN)` 합의 & `StaticBinaryLauncher<4>` (`19`)
- **다이어그램**: [19-seven-layer-guard-key-arcswap-consensus-and-launcher.puml](diagrams/05-sequence/puml/19-seven-layer-guard-key-arcswap-consensus-and-launcher.puml) ([PNG](diagrams/05-sequence/rendered/19-seven-layer-guard-key-arcswap-consensus-and-launcher.png))
- **무상태 가드 평가 & 8랭크 드리프트 행 방어**: 32B `blake2b_256` 7계층 `GuardKey`와 무잠금 `ArcSwap::load(Acquire)`로 GIL 락 및 포인터 `ID_MATCH` UAF를 제거한다. 단일 랭크라도 캐시 미스 시 `all_reduce(ReduceOp::Min)` 2단계 합의로 8랭크 만장일치 재컴파일을 보장하며, `StaticBinaryLauncher<4>`가 `grid > 0`(I1)·스택 `[u64;4]`(I2)·128B TMA 정렬(I3/I9)을 강제한다.

#### 4.20 `Loop-Level IR` 양방향 레이아웃 동결, Roofline `BackendCaps` 가드레일, `ScheduleIR` & `2D Strip-Packing` (`20`)
- **다이어그램**: [20-loop-ir-layout-freeze-roofline-and-2d-strip-packing.puml](diagrams/05-sequence/puml/20-loop-ir-layout-freeze-roofline-and-2d-strip-packing.puml) ([PNG](diagrams/05-sequence/rendered/20-loop-ir-layout-freeze-roofline-and-2d-strip-packing.png))
- **Roofline 가드레일 & 0-할당 96 MiB 2D Strip-Packing**: `IndexExprArena`와 `LoopSsaBlock`이 `patch.object` 없이 레이아웃을 양방향 동결(I4)하고, `RooflineBackendCaps`가 228 KiB 공유메모리·레지스터 한계 초과 시 `ConservativeFallback`으로 강등한 뒤 단일 패스 `HostScheduleIR`(I8)을 방출한다. $O(\log N)$ 에일리어스-확장 피크 추정(90 MiB)이 96 MiB 단일 VA 슬랩 2D Strip-Packing(`b2`가 `b0` 오프셋 `0x0` 재사용)을 완성한다.

#### 4.21 Eager 40B `DynamicReverseTape` 역전파(`Arc==1` 스틸링 / 비재귀 `Drop`), `DualTensor` & `NonSmoothDiffEngine` (`21`)
- **다이어그램**: [21-eager-40b-reverse-tape-stealing-and-nonsmooth-diff.puml](diagrams/05-sequence/puml/21-eager-40b-reverse-tape-stealing-and-nonsmooth-diff.puml) ([PNG](diagrams/05-sequence/rendered/21-eager-40b-reverse-tape-stealing-and-nonsmooth-diff.png))
- **40B 버전리스 테이프 & 통합 비매끄러운 미분**: 40B `TapeNode` 아레나(뮤텍스·버전카운터 0B)가 `topo_depth` 가지치기(B5), `SavedSlot::take()` 즉시 해제, `Arc==1` 리프 스틸링 및 힙 스택 비재귀 `Drop`으로 스택 오버플로를 제거한다. 병행으로 락프리 중첩 `DualTensor`와 QAT STE·`ATan` Surrogate·`e-prop`을 통합하는 `NonSmoothDiffEngine`을 실행한다.

#### 4.22 Graph-Mode 3-`IrModuleId` `SplitVjpBundle` (`F` / `I: dX` / `W: dW`) 분할 실행 & 대수적 `Redistribute` Adjoint (`22`)
- **다이어그램**: [22-graph-split-vjp-bundle-i-w-and-redistribute-adjoint.puml](diagrams/05-sequence/puml/22-graph-split-vjp-bundle-i-w-and-redistribute-adjoint.puml) ([PNG](diagrams/05-sequence/rendered/22-graph-split-vjp-bundle-i-w-and-redistribute-adjoint.png))
- **1급 3-`IrModuleId` 분할 & 버블 제로 중첩**: SSA IR 단계에서 `F(12)`·`I: dX(13)`·`W: dW(14)`를 1급 모듈로 분할해 JIT/AOT 100% 등가성을 확보한다. 임계 경로 `[I]`가 정확한 대수적 `Redistribute` 수반(`AG<->RS`, `AR<->Id`, `A2A<->A2A`)으로 `dX`를 Stage 0에 즉시 전송하고, `[W]`는 파이프라인 버블 슬롯에서 완료된 뒤 `F..W` 수명 구간의 64 MiB 활성화를 해제한다.

#### 4.23 `12→08::RematCostProfile` 단방향 DIP 주입 & 3단 `RematPlanner` (Dinic + Hirschberg + Revolve) 재계산 (`23`)
- **다이어그램**: [23-remat-planner-3tier-solver-and-dip-cost-profile.puml](diagrams/05-sequence/puml/23-remat-planner-3tier-solver-and-dip-cost-profile.puml) ([PNG](diagrams/05-sequence/rendered/23-remat-planner-3tier-solver-and-dip-cost-profile.png))
- **단방향 DIP(`CA-06`) & 3단 순수 Rust 솔버**: L3a `08`이 정의한 `08::RematCostProfile`을 L3b `12`가 단방향 주입(`Option<&08::RematCostProfile>`)해 순환 의존 0건(`GATE-01`)을 유지한다. 외부 `pulp`/CBC 없이 플랫 `Dinic`(`edge^1`)·버그 수정 `Hirschberg`(`right_cap = C - best_split`)·`Revolve`($O(\log T)$) 솔버를 선택하고, `Philox4x32_10`과 대칭 `QuantCodecPair`로 비트-정확 재계산을 수행한다.

#### 4.24 `FlexAttention` 불변 `ForwardHints<'a>`, 1급 `RegionId` `score_mod`/`mask_mod`, BCSR & 통합 $\ln$ `AuxOutput` (`24`)
- **다이어그램**: [24-flex-attention-bcsr-region-mods-and-ln-aux-output.puml](diagrams/05-sequence/puml/24-flex-attention-bcsr-region-mods-and-ln-aux-output.puml) ([PNG](diagrams/05-sequence/rendered/24-flex-attention-bcsr-region-mods-and-ln-aux-output.png))
- **1급 `RegionId` & 통합 자연로그($\ln$) 규약**: 불변 `ForwardHints<'a>`(`CA-04`) 하에 `score_mod`(`RegionId(4)`)와 `mask_mod`(`RegionId(5)`)를 클로저 리플렉션 없이 SSA 영역으로 하강시킨다. 32×32 BCSR 희소 분류(496 full + 32 partial + 496 skipped)와 0.0 ms D2H `PagedBlockMaskView`를 거쳐 전 백엔드가 통합 자연로그($\ln$) `lse`(4 MiB F32)를 반환한다.

#### 4.25 `MoE` EP (`MoeRouter` 16B 사전 검증 → 선형 SSA `AllToAll` → 단일 런치 `scaled_grouped_mm` → 대칭 `A2A`) (`25`)
- **다이어그램**: [25-moe-ep-16b-prevalidation-alltoall-and-grouped-mm.puml](diagrams/05-sequence/puml/25-moe-ep-16b-prevalidation-alltoall-and-grouped-mm.puml) ([PNG](diagrams/05-sequence/rendered/25-moe-ep-16b-prevalidation-alltoall-and-grouped-mm.png))
- **16B 사전 정렬 검증(`Q3`) & 단일 런치 그룹 GEMM**: `ScanSortOps` 라딕스 퍼뮤테이션 후 `GroupedMm16BPreValidator`가 8개 로컬 전문가의 `offset[e] % 16 == 0`을 런치 전 검증해 `scaled_grouped_mm` 묵시적 UB를 차단한다. 1회 소비 선형 SSA `AllToAll(AsyncTokenId(22))`로 64 MiB 토큰을 라우팅하고 단일 런치 `MXFP8` `ScaledGroupedMmOp`와 대칭 `A2A <-> A2A` 결합으로 완결한다.

#### 4.26 `ActiveSessionRegistry` 0.0% 바이패스, 512-ID `ThreadLocalSubqueue`, 3단 락 순서 & `PinnedStagingRing(K=3)` DMA (`26`)
- **다이어그램**: [26-active-session-registry-lockfree-subqueue-and-dma-offload.puml](diagrams/05-sequence/puml/26-active-session-registry-lockfree-subqueue-and-dma-offload.puml) ([PNG](diagrams/05-sequence/rendered/26-active-session-registry-lockfree-subqueue-and-dma-offload.png))
- **0.0% 미부착 바이패스 & 3단 락 순서 강제**: `ActiveSessionRegistry`는 L6의 단방향 `StepBoundaryMarker`만 수신하며 `active_mask == 0`이면 0.0% 비용으로 즉시 우회한다. 활성 세션은 512-ID `ThreadLocalSubqueue`와 영속 `Early HES`(0 `cuptiFinalize`)에서 `HostLock -> DeviceLock -> FreeQueue` 순서와 `P7a` Drop-on-Full을 강제하고, 단조 `TransferTicketId(88)`로 `PinnedStagingRing(K=3)`을 통해 `CorePartition::Inspect`로 무스톨 오프로드한다.

#### 4.27 `GradTap(PreSync)` 1-Bit MTA (`ReduceOp::Max`), `AllocTagRecord`, 단일 패스 N-Shadow SQNR & `Arrow-SoA` (`27`)
- **다이어그램**: [27-grad-tap-mta-alloc-tag-nshadow-sqnr-and-arrow-soa.puml](diagrams/05-sequence/puml/27-grad-tap-mta-alloc-tag-nshadow-sqnr-and-arrow-soa.puml) ([PNG](diagrams/05-sequence/rendered/27-grad-tap-mta-alloc-tag-nshadow-sqnr-and-arrow-soa.png))
- **순수 읽기 전용 MTA & 단일 패스 O(1) SQNR**: `GradTap(PreSync)`이 DDP 순서 역전을 막고 단일 런치 MTA 커널이 `ThreadLocalBoolOr`(G5)와 분산 `ReduceOp::Max {0,1}`(G1)으로 L6 스케일러 변경 없이 비유한 플래그를 산출한다. IR 위빙 FP32 N-Shadow SQNR은 `eps`/0-채널 가드(`F6`)로 `deepcopy`와 $O(M\cdot N)$ 재컴파일을 제거하며 `AllocTagRecord(BufferRole::Grad)`와 함께 Zero-Copy `Arrow-SoA`로 직렬화한다.

#### 4.28 행렬 비생성 2차 미분 기하 (`linearize_jvp`, `hvp_fn` Lanczos ESD & `chunk_vmap_vjp`→`I_PSTR` 인-HBM Fisher) (`28`)
- **다이어그램**: [28-matrix-free-higher-order-jvp-hvp-lanczos-and-fisher.puml](diagrams/05-sequence/puml/28-matrix-free-higher-order-jvp-hvp-lanczos-and-fisher.puml) ([PNG](diagrams/05-sequence/rendered/28-matrix-free-higher-order-jvp-hvp-lanczos-and-fisher.png))
- **진정한 행렬 비생성 SSA 2차 미분**: `08::IDiffOracle::linearize_jvp`가 20회 Jacobian Lanczos 반복 동안 프라이멀을 1회만 평가하고(0B $N\times N$ 행렬), 컴파일 `hvp_fn [JVP(VJP)]`가 L2 `06::RandomizedSpectralEngine`을 비순환 재사용해 Marchenko-Pastur ESD 및 `Hutch++` 트레이스를 계산한다. `chunk_vmap_vjp(chunk=16)`은 `.grad_sample` 잔류 없이 `10::OnlineReduceDispatcher(I_PSTR)`로 인-HBM Diag/K-FAC Fisher를 직접 축약한다.

#### 4.29 제3자 버전드 C-ABI `AnalyzerPluginVTable` 부착, `_field_union` 1회 HBM 병합 & 읽기 전용 `Arrow-SoA` 팬아웃 (`29`)
- **다이어그램**: [29-c-abi-analyzer-plugin-vtable-field-union-and-fanout.puml](diagrams/05-sequence/puml/29-c-abi-analyzer-plugin-vtable-field-union-and-fanout.puml) ([PNG](diagrams/05-sequence/rendered/29-c-abi-analyzer-plugin-vtable-field-union-and-fanout.png))
- **버전드 C-ABI VTable & 1회 HBM 읽기 병합**: `AnalyzerPluginVTable(abi_version=13, struct_size=32)`이 하드코딩된 9-arm `std::variant`와 취약한 `ctypes` 미러를 대체한다. `CompositeProbeDeduplicator`가 Rust·C-ABI 플러그인 요구 필드를 `0x0003 | 0x0006 -> 0x0007`로 병합해 단 1회 HBM 읽기·IR 위빙 후 불변 `*const Arrow-SoA` 슬라이스만 팬아웃(`INV-5`)한다.

#### 4.30 L4 `NetRegistry` 3분리, $O(K)$ `WeightBufferBinder`, $O(1)$ `AliasGroupId` 검증 & `AdapterBank` `ArcSwap` 핫스왑 (`30`)
- **다이어그램**: [30-l4-net-registry-3way-split-alias-group-and-adapter-swap.puml](diagrams/05-sequence/puml/30-l4-net-registry-3way-split-alias-group-and-adapter-swap.puml) ([PNG](diagrams/05-sequence/rendered/30-l4-net-registry-3way-split-alias-group-and-adapter-swap.png))
- **3분리 토폴로지 & $O(1)$ 가중치 타이잉 증명**: `NetRegistry`가 학습·체크포인트 상태를 배제한 채 토폴로지만 관리하고 `WeightBufferBinder`가 64b `pal::MappedFile`을 `ParamPathId` 기준 $O(K)$로 바인딩한다. `AliasGroupVerifier`가 `AliasGroupId(1)`의 베이스 VA·오프셋 불일치를 즉시 `Err(AliasGroupMismatch)`로 차단하며, `AdapterBank`는 동결 `GgufQ4K` 위에 `ArcSwap`과 선언적 `ParamTransform`으로 무잠금 핫스왑을 수행한다.

#### 4.31 L4 4도메인 `PrecisionMapManager` (`NetRole` 격리, `R6` 하드 미분 차단) & 4종 비학습 `StateBank` 수명주기 (`31`)
- **다이어그램**: [31-l4-4domain-precision-map-hard-grad-guard-and-state-bank.puml](diagrams/05-sequence/puml/31-l4-4domain-precision-map-hard-grad-guard-and-state-bank.puml) ([PNG](diagrams/05-sequence/rendered/31-l4-4domain-precision-map-hard-grad-guard-and-state-bank.png))
- **`R6` 컴파일 타임 하드 가드 & 4종 비학습 상태 분리**: `PrecisionMapManager`는 Weights·Activations·KV/SDPA·Adapters 4도메인을 `NetRole`별로 격리하고 `12::IQuantFeedback` 반영 시 `09::GuardKey`를 원자 무효화한다. `GgufQ4K`에서 `qat_ste == None && requires_grad == true`를 요청하면 묵시적 미분 단절 대신 즉시 `CompileTimeHardError(R6)`를 발생시키며, `StateBank`는 KV·SSM·SNN·FP8 `AmaxHistory` 4종만 보유하고 옵티마이저/EMA는 L6에 격리(`INV-5`)한다.

---

### Part C — Serving & 4-Language Interop (§4.32 ~ §4.45)

#### 4.32 `PrefixRadixCache` Zero-Copy 접두 공유(`dma_pin_cnt`), `ChunkedPrefill`/`Decode` 혼재 & GPU `PagedBlockMaskView` (`32`)
- **다이어그램**: [32-prefix-radix-cache-chunked-prefill-and-paged-mask-view.puml](diagrams/05-sequence/puml/32-prefix-radix-cache-chunked-prefill-and-paged-mask-view.puml) ([PNG](diagrams/05-sequence/rendered/32-prefix-radix-cache-chunked-prefill-and-paged-mask-view.png))
- **DMA 핀 봉쇄 & 100% 토큰 예산 혼재**: `radix_sys`가 3개 요청에 64 KV 페이지를 Zero-Copy 공유하며 `dma_pin_cnt == 1` 페이지는 퇴거를 봉쇄하고 유휴 `radix_idle(ref=0, pin=0)`만 LRU 회수한다. `ContinuousBatchScheduler`는 `ChunkedPrefill(1,536)` + `Decode(512)` = `2,048` 토큰을 단일 이터레이션으로 채우고 GPU 상주 `PagedBlockMaskView`와 `Philox4x32_10`으로 `.item()` 스톨 없이 실행한다.

#### 4.33 Disaggregated Prefill→Decode Paged KV RDMA 전송 (1× 부트 MR, mTLS+HMAC, 4-Span Batch, 양단 리스 & CQ `eventfd`) (`33`)
- **다이어그램**: [33-disaggregated-prefill-decode-paged-kv-rdma-transfer.puml](diagrams/05-sequence/puml/33-disaggregated-prefill-decode-paged-kv-rdma-transfer.puml) ([PNG](diagrams/05-sequence/rendered/33-disaggregated-prefill-decode-paged-kv-rdma-transfer.png))
- **1× 부트 MR & 0.0 ms CQ `eventfd` 입소**: 부팅 시 1회 등록한 `mr_id=0x01`과 mTLS+32B HMAC 검증 `rkey=0x9A20`으로 32 GiB KV 슬랩 범위를 강제한다. `par` 양단 `PageLeaseGuard`(`DMA_READ`/`DMA_WRITE`)로 퇴거·리와인드를 봉쇄한 채 64페이지(32 MiB)를 4개 SG-WR 단일 `submit_batch`로 전송하고, ARM64 Release 브리지와 `cq_eventfd(19)`가 0.0 ms 폴링으로 `14::I_SC_KVC`에 `SeqLayerReady(HalEventToken)`를 전달한다.

#### 4.34 RDMA 피어 격리 `TransportAborted` 장애 회수 & 이기종 `PagedStatePool` (KV/SSM/SNN) 무중단 지속 (`34`)
- **다이어그램**: [34-rdma-peer-abort-lease-recovery-and-paged-state-pool.puml](diagrams/05-sequence/puml/34-rdma-peer-abort-lease-recovery-and-paged-state-pool.puml) ([PNG](diagrams/05-sequence/rendered/34-rdma-peer-abort-lease-recovery-and-paged-state-pool.png))
- **폭발 반경 0 피어 격리 & 이기종 상태 풀**: Node 3의 `IBV_QPS_ERR` 발생 시 프로세스 자폭(`os._exit(1)`) 없이 해당 피어의 QP만 리셋하고 영향 요청 `[914, 919]`만 취소해 `PageLeaseGuard` 해제와 함께 128페이지를 0B 누수로 회수한다. 생존 요청 `[901(KV), 905(Mamba-2/SSD H_t), 902(SNN BitPacked1)]`은 단일 `PagedStatePool` 위에서 0.0 ms 스톨로 무중단 지속된다.

#### 4.35 `SpeculativeDecodeCoordinator` K=5 Draft → 1× Target 검증 & 활성 `PageLeaseGuard` 리와인드 차단 (`35`)
- **다이어그램**: [35-speculative-decode-verify-and-page-lease-rewind-block.puml](diagrams/05-sequence/puml/35-speculative-decode-verify-and-page-lease-rewind-block.puml) ([PNG](diagrams/05-sequence/rendered/35-speculative-decode-verify-and-page-lease-rewind-block.png))
- **단일 패스 검증 & 리스 인식 원자 리와인드**: `Draft(1B, F8E4M3FN)`가 제안한 K=5 토큰을 `Target(70B, Q4_K)` 1회 패스로 검증해 3개 수락 + 1개 보너스 토큰을 확정한다. 거부된 토큰의 KV 리와인드 시 `logical_kv_len=1,028`은 즉시 갱신하되 `dma_pin_cnt==1`인 `PhysicalPageId(225)`는 `HalEventToken(tl=6,201)` 이후 회수하고, 비고정 `PhysicalPageId(310)`은 `+512 KiB`를 즉시 풀에 반환한다.

#### 4.36 `Multi-LoRA SGMV` 이기종 랭크 `r={0,8,16,32}` Zero-Padding 그룹화 & 단일 런치 융합 실행 (`36`)
- **다이어그램**: [36-multi-lora-sgmv-heterogeneous-rank-single-launch.puml](diagrams/05-sequence/puml/36-multi-lora-sgmv-heterogeneous-rank-single-launch.puml) ([PNG](diagrams/05-sequence/rendered/36-multi-lora-sgmv-heterogeneous-rank-single-launch.png))
- **Zero-Padding 이기종 랭크 & 단일 런치 SGMV**: `13::AdapterBank` `ArcSwap` 스냅샷 획득 후 `01b::ScanSortOps` `radix_sort`로 `r={0,8,16,32}` 4세그먼트(`512+640+512+384=2,048` 토큰)를 패딩 FLOP 0으로 정렬한다. 공유 동결 `Q4_K` 베이스 GEMM 뒤 단 1회 `FusedSgmvShrinkExpandKernel`로 활성 세그먼트만 누적(Seg 0 스킵)한다.

#### 4.37 `LiveTelemetrySidecar` 1%/이상치 `try_push`, 유한 링 포화 `DropCounter` & `CorePartition::Inspect` 격리 드레인 (`37`)
- **다이어그램**: [37-live-telemetry-sidecar-sampled-ring-and-drop-counter.puml](diagrams/05-sequence/puml/37-live-telemetry-sidecar-sampled-ring-and-drop-counter.puml) ([PNG](diagrams/05-sequence/rendered/37-live-telemetry-sidecar-sampled-ring-and-drop-counter.png))
- **무스톨 텔레메트리 방화벽 & 격리 파티션 드레인**: `15::DKV -> 15::LTEL` 단방향 경로로 1% Philox 샘플 또는 이상치 요청만 32B POD `try_push`(0.0 us 디코드 스톨, 0B 힙 할당)한다. 버스트로 4,096슬롯(128 KiB)이 포화되면 차단 대신 `DropNewest`와 `TelemetryDropCounter` 증가로 방어하며, `CorePartition::Inspect(Cores 24..27)`에서만 드레인하고 `10::IProbeInspect`를 해당 요청으로만 한정 부착한다.

#### 4.38 Zero-Pickle `.pt2` (ZIP-Slip & 5대 Pickle 거부) & 64-bit `pal::MappedFile` GGUF v3 Zero-Copy 바인딩 (`38`)
- **다이어그램**: [38-zero-pickle-pt2-zip-slip-and-gguf-v3-64b-mmap.puml](diagrams/05-sequence/puml/38-zero-pickle-pt2-zip-slip-and-gguf-v3-64b-mmap.puml) ([PNG](diagrams/05-sequence/rendered/38-zero-pickle-pt2-zip-slip-and-gguf-v3-64b-mmap.png))
- **Zero-Pickle 보안 게이트 & 64-Bit PAL `mmap`**: `.pt2` 로더가 5/5 Pickle 폴백·`../../` ZIP-Slip 경로 순회·심볼릭 링크를 OS 중립 `'/'` 파서로 거부(`R2`)한다. 42.8 GiB GGUF v3 파일은 64-bit `02::pal::MappedFile`(`LARGE_INTEGER`+UTF-16)과 `checked_add`/`checked_sub` 경계 검증(`R8`)으로 매핑하고, `(dev, storage_id, dtype)` 중복 제거로 `AliasGroupId(1)` 및 `Q4_K` 0B 역양자화 바인딩을 보존한다.

#### 4.39 `TorchAtenFxDialectBridge` → 단조 `IrVersionUpgrader`($v4 \to v6$) → `DialectVerifier` → `EquivalenceVerifier` (`39`)
- **다이어그램**: [39-ir-version-upgrader-dialect-verifier-and-equiv-verifier.puml](diagrams/05-sequence/puml/39-ir-version-upgrader-dialect-verifier-and-equiv-verifier.puml) ([PNG](diagrams/05-sequence/rendered/39-ir-version-upgrader-dialect-verifier-and-equiv-verifier.png))
- **단조 업그레이더 & 0/1 동적 특수화 반례 게이트**: 스트리밍 ATen/FX 파싱 후 컴파일 타임 `const IR_UPGRADE_CHAIN`이 바이트코드 VM·전체 DOM 복사 없이 `v4 -> v5 -> v6` In-Place 승격을 강제한다. `DialectVerifier`가 함수형 순수성·`StorageFormat`·무상태 Philox를 전수 검증한 뒤, `CrossFrameworkEquivalenceVerifier`가 `dim in {0, 1, 2, 128}` 반례 세트로 `layer_sqnr >= 40 dB`를 증명한다.

#### 4.40 Pure C99 `libsynop` (`256B Desc`) · C++20 `8B` `noexcept` RAII 소멸 & `EDEL` `HalEventToken` GPU UAF 봉쇄 (`40`)
- **다이어그램**: [40-c99-libsynop-cpp20-raii-and-edel-gpu-uaf-seal.puml](diagrams/05-sequence/puml/40-c99-libsynop-cpp20-raii-and-edel-gpu-uaf-seal.puml) ([PNG](diagrams/05-sequence/rendered/40-c99-libsynop-cpp20-raii-and-edel-gpu-uaf-seal.png))
- **1급 외부 `record_stream` & 0 ns GPU UAF 봉쇄**: Pure C99 `libsynop`(<=512 심볼, 256B `SynopTensorDesc`, 0 `Python.h`/`msvcp140`/L6)과 8B 이동 전용 `noexcept` C++20 `synop::TensorHandle`이 `EDEL`에 외부 버퍼를 1급 등록한다. `Arc 1->0` 소멸 시 `EDEL`이 모든 `used_streams`의 24B `HalEventToken(tl=9_104)`을 캡처해 `05::DeviceDeferredFreeQueue`로 위임함으로써 Stream 3 완료 전 `free_fn(ctx)` 호출(GPU UAF)을 0 ns로 봉쇄한다.

#### 4.41 Python `DLPack v1.3` · Java Panama `MemorySegment` · TypeScript N-API v9 3대 관리 언어 Zero-Copy 공유 (`41`)
- **다이어그램**: [41-three-managed-languages-zero-copy-dlpack-panama-napi.puml](diagrams/05-sequence/puml/41-three-managed-languages-zero-copy-dlpack-panama-napi.puml) ([PNG](diagrams/05-sequence/rendered/41-three-managed-languages-zero-copy-dlpack-panama-napi.png))
- **단일 64 MiB 버퍼 3언어 0B 공유 & 불변성 래치**: 단일 `UnifiedBuffer(64 MiB)`에 `PINNED_IMMUTABLE`을 래치한 뒤 `par` 병렬로 Python(`DLPack v1.3 Exchange-API`), Java(JDK 22+ Panama `MemorySegment`), TypeScript(Node-API v9 External `ArrayBuffer`) 뷰를 256B `SynopTensorDesc`를 통해 0B 복사로 내보낸다. L2 `TensorHandle` 내 언어 슬롯은 0B이며 파괴적 `set_()` UAF 차단과 FP4 `lanes=1` 규율을 강제한다.

#### 4.42 4언어 FFI 비정상 수명·교차 스레드 경합 시퀀스 (PEP 703 No-GIL / Panama 조기 `Arena.close()` / TS GC 스윕) (`42`)
- **다이어그램**: [42-four-language-ffi-abnormal-lifetime-and-thread-race.puml](diagrams/05-sequence/puml/42-four-language-ffi-abnormal-lifetime-and-thread-race.puml) ([PNG](diagrams/05-sequence/rendered/42-four-language-ffi-abnormal-lifetime-and-thread-race.png))
- **비정상 호스트 종료·스윕의 통합 펜스 봉쇄**: GPU Stream 2(`tl=7_420`) 실행 중 `par`로 발생하는 ① PEP 703 교차 스레드 `__exit__` 불일치·인터프리터 종료(`Py_IsInitialized()`), ② Java 조기 `Arena.close()`(`JVM_ARENA_PINNED`), ③ V8/JSC GC 래퍼 스윕(`napi_ref` `JS_BUFFER_PINNED`)을 `17::EDEL`이 통합 방어한다. `HalEventToken` 완료 후 `critical` 블록에서 생존 런타임만 안전하게 해제(`uaf_deadlock_count = 0`)한다.

#### 4.43 Standalone AOT `SynopModelContainer` 이중 가중치 핫 스왑 (`WritePriorityRwLock` `gen 2→3` & `InFlight` 드레인) (`43`)
- **다이어그램**: [43-aot-synop-model-container-dual-weight-hotswap.puml](diagrams/05-sequence/puml/43-aot-synop-model-container-dual-weight-hotswap.puml) ([PNG](diagrams/05-sequence/rendered/43-aot-synop-model-container-dual-weight-hotswap.png))
- **무-기아 `WritePriorityRwLock` & 0.0 ms 무중단 핫 스왑**: `libtorch`/`system()`/L6 심볼 0건의 Standalone AOT `SynopModelContainer`가 `291/291` 바인딩 전체 검증을 통과한 뒤에만 `WritePriorityRwLock`으로 `gen 2 -> 3` 슬롯을 원자 전환한다. 신규 요청은 즉시 `gen 3`으로 라우팅되고, 진행 중 `gen 2`는 `HalEventToken(tl=5_880)` 신호 뒤 `05::DeviceDeferredFreeQueue`에서 안전하게 언맵된다.

#### 4.44 `PanicFirewall` C-ABI 양방향 `catch_unwind` · `*mut` NULL 차단 · `dlclose()` 안전 `Copy` TLS & `synop_last_error_utf8()` (`44`)
- **다이어그램**: [44-panic-firewall-c-abi-error-trap-and-dlclose-safe-tls.puml](diagrams/05-sequence/puml/44-panic-firewall-c-abi-error-trap-and-dlclose-safe-tls.puml) ([PNG](diagrams/05-sequence/rendered/44-panic-firewall-c-abi-error-trap-and-dlclose-safe-tls.png))
- **양방향 패닉 방화벽 & `dlclose()` 안전 `Copy` TLS**: 모든 정방향 `extern "C"` 진입점과 역콜백이 `catch_unwind` 및 무조건 `(*mut)` NULL 검사 안에서 실행되어 C-ABI 스택 언와인드 UB를 0건으로 차단한다. 스레드 로컬 `ErrorSlot`은 `needs_drop = false`인 `1_032B Copy [u8; 1024]`로 구현해 `__cxa_thread_atexit` 크래시 없는 `dlclose()`/`FreeLibrary()`를 보장한다.

#### 4.45 브라우저/엣지 `@synop-rs/synop-web` (`wasm32` `no_std` 64연산 `ops-core` → WebGPU/WGSL → `[Symbol.dispose]()` 해제) (`45`)
- **다이어그램**: [45-browser-edge-synop-web-wasm32-webgpu-no-std.puml](diagrams/05-sequence/puml/45-browser-edge-synop-web-wasm32-webgpu-no-std.puml) ([PNG](diagrams/05-sequence/rendered/45-browser-edge-synop-web-wasm32-webgpu-no-std.png))
- **순수 `no_std` 샌드박스 추론 & 확정적 VRAM 해제**: `@synop-rs/synop-web`은 `synop-dtype` + 프루닝된 `ops-core(64 ops)`만 `wasm32-unknown-unknown`으로 컴파일해 OS PAL 0/13·학습/Autograd/L6 심볼 0건을 증명한다. WebGPU/WGSL(또는 WASM SIMD128 폴백) 실행 후 `FinalizationRegistry` GC에 의존하지 않고 TC39 `using` / `[Symbol.dispose]()` 스코프 탈출 시 즉시 `gpuBuffer.destroy()`를 호출한다.

---

### Part D — L6 Framework & `ADR-018`/`ADR-019` Paradigms (§4.46 ~ §4.62)

#### 4.46 L6 `ControlPlaneRuntime` (mTLS/UDS) · `PolicyGuardEngine` → `ControlTransaction` 프리-스냅샷, 프로브 & 승격/롤백 (`46`)
- **다이어그램**: [46-l6-control-plane-policy-guard-and-atomic-tx-rollback.puml](diagrams/05-sequence/puml/46-l6-control-plane-policy-guard-and-atomic-tx-rollback.puml) ([PNG](diagrams/05-sequence/rendered/46-l6-control-plane-policy-guard-and-atomic-tx-rollback.png))
- **하드닝 제어평면 & 폐루프 원자 트랜잭션**: mTLS / mode-0600 UDS 바이너리 RPC(평문 HTTP·`popen(py-spy)` 0건)로 관측한 뒤 `19::PHDSP`가 `13::PathPrecisionEntry`를 변이하기 전 `HalEventToken`-펜스 `PinnedStagingRing` 사전 스냅샷을 캡처한다. L3b `repr(C)` 마이크로 프로브 실패 시 L4 가중치 + L6 `StateSlot` + `LossScaleState`를 `v12`로 즉시 롤백하고, 통과 시 불변 `v13` 승격 후 Arrow/Parquet `DeterministicAuditLogger`에 기록한다.

#### 4.47 Zero-Pickle `96B` SHA-256 `SynopCheckpointManifestHeader`, `CorePartition::Io` 무-GIL 업로더 & 원자 CAS `CURRENT` (`47`)
- **다이어그램**: [47-zero-pickle-sha256-checkpoint-manifest-and-cas-current.puml](diagrams/05-sequence/puml/47-zero-pickle-sha256-checkpoint-manifest-and-cas-current.puml) ([PNG](diagrams/05-sequence/rendered/47-zero-pickle-sha256-checkpoint-manifest-and-cas-current.png))
- **Zero-Pickle 불변 버전 & 단일 `rename` CAS**: `HalEventToken`-펜스 `PinnedStagingRing(K=3)`을 통해 `02::CorePartition::Io`로 무-GIL 비동기 D2H 스테이징을 수행한다. L4 가중치 + L6 `ParamPath StateSlot` + `LossScaleState`를 불변 `ckpt_v00013/*.safetensors`와 96B `repr(C)` SHA-256 매니페스트로 `fsync`한 뒤 단일 원자 `rename(CURRENT) + dir_fsync()`로 커밋하고 리니지 DAG·마일스톤 보호 GC를 수행한다.

#### 4.48 `DistributedStepOrchestrator` 정적 `StepAction`, 2-스트림 동시 `OverlapFB(F ∥ I)`, 버블 `W`, RAII Join & `OrderedSequencer` (`48`)
- **다이어그램**: [48-distributed-step-orchestrator-step-action-and-overlap-fb.puml](diagrams/05-sequence/puml/48-distributed-step-orchestrator-step-action-and-overlap-fb.puml) ([PNG](diagrams/05-sequence/rendered/48-distributed-step-orchestrator-step-action-and-overlap-fb.png))
- **무-프로브 정적 검증 & 진정한 2-스트림 `OverlapFB`**: L1 Mesh + L3a SSA 메타데이터로 Kahn DAG·Send/Recv 1:1·랭크 패리티를 실행 전 정적 검증(라이브 프로브 0회, `all_reduce(MIN)` 1회 합의)한다. `Forward(mb=5, s=0)`와 `BwdInput(I, mb=3, s=1)`을 진정 병렬 중첩하고 버블 슬롯에서 `BwdWeight(W, mb=2)`를 고정 64 MiB `ArenaSlotBinding` 위로 실행하며, RAII `UnevenStepBarrier`로 고아 `all_reduce` 행을 제거한다.

#### 4.49 L6 비동기 `DynamicLossScaler` (`non_finite_flag` GPU 직결 `step_conditional`) & `ParamPath` `StateSlot` AdamW (`49`)
- **다이어그램**: [49-dynamic-loss-scaler-step-conditional-and-stateslot-adamw.puml](diagrams/05-sequence/puml/49-dynamic-loss-scaler-step-conditional-and-stateslot-adamw.puml) ([PNG](diagrams/05-sequence/rendered/49-dynamic-loss-scaler-step-conditional-and-stateslot-adamw.png))
- **호스트 동기화 0회 조건부 스텝 & `ParamPath StateSlot`**: L3b `11::non_finite_flag`(`ReduceOp::Max {0,1}`)를 GPU `step_conditional` 커널에 직결해 `*skip_flag != 0`이면 가중치·`step += 1`을 인-커널 스킵+백오프하고 `*skip_flag == 0`이면 AdamW를 갱신(0.0 ms 호스트 스톨)한다. `m_fp32/v_fp32/step`은 `id(param)` ABA 대신 정준 `ParamPath` + `ShardingSpec(Shard(0))`로 키잉되어 `N -> M` 리샤딩과 원자 동시 영속화를 보장한다.

#### 4.50 `OptionalRlWorkflowPlugin` GRPO 폐루프 (L5 순수 롤아웃 → L6 업데이트 → `19::CKPTM` 동기화 → `15::I_GOV` 컷오버) (`50`)
- **다이어그램**: [50-optional-rl-workflow-plugin-rollout-and-atomic-weight-sync.puml](diagrams/05-sequence/puml/50-optional-rl-workflow-plugin-rollout-and-atomic-weight-sync.puml) ([PNG](diagrams/05-sequence/rendered/50-optional-rl-workflow-plugin-rollout-and-atomic-weight-sync.png))
- **엄격한 `INV-5` 계층 순수성 & 무-혼합 원자 컷오버**: L5 `synop-serve`는 0B RL·옵티마이저 코드로 4,096 궤적 순수 추론만 수행하고 `20::WF_RL`이 L6에서 GRPO 갱신·`13::NetRegistry` 조합·가중치 동기화를 전담한다. `Gen 64`를 `19::CKPTM` 96B SHA-256 CAS로 커밋·RDMA 전송 후 검증 프로브 통과 시에만 `15::I_GOV`가 `WritePriorityRwLock`으로 컷오버(`stale_mix_count = 0`)하며 `Gen 63`은 `HalEventToken(tl=22_400)`으로 드레인한다.

#### 4.51 클러스터 장애 감지 (Linux D-state `WorkerWatchdog`) → `ElasticRendezvous` $O(1)$ CAS → `ReconfigureNCCL` (`epoch 3→4`) (`51`)
- **다이어그램**: [51-cluster-fault-dstate-watchdog-and-reconfigure-nccl-quorum.puml](diagrams/05-sequence/puml/51-cluster-fault-dstate-watchdog-and-reconfigure-nccl-quorum.puml) ([PNG](diagrams/05-sequence/rendered/51-cluster-fault-dstate-watchdog-and-reconfigure-nccl-quorum.png))
- **비자폭 D-state 격리 & 4단계 쿼럼 재구성**: `WorkerWatchdogPlugin`이 `02::pal::SharedMemIpc`(0 `os.mkfifo`)로 Rank 7의 `/proc/48192/stat == 'D'`를 감지해 Rank 7만 단독 종료(에이전트 자폭 0건)하고 `03::CollectiveFlightRecord`를 `19::ALOG`에 기록한다. `ElasticRendezvousPlugin`이 서버 TTL·부트스트랩 무효화·`rounds/epoch_4` $O(1)$ CAS로 Spare Node 8을 편입하면, `19::TXM`이 UUID `compareSet` + L0 `shrink+grow`로 `comm_epoch 3->4` 전환 후 `EpochHealthFsm` 재장전 및 `ckpt_v00013` 자동 복원을 완결한다.

#### 4.52 분산 체크포인트 2단계 플래닝, Sweep-Line `ReadItem` `8→6` 리샤딩 & `CorePartition::Io` 부분 `pread` H2D 복원 (`52`)
- **다이어그램**: [52-dcp-two-stage-planning-and-8-to-6-sweepline-resharding.puml](diagrams/05-sequence/puml/52-dcp-two-stage-planning-and-8-to-6-sweepline-resharding.puml) ([PNG](diagrams/05-sequence/rendered/52-dcp-two-stage-planning-and-8-to-6-sweepline-resharding.png))
- **읽기 증폭 0 `8→6` Sweep-Line 리샤딩**: Stage 1이 96B SHA-256 매니페스트 검증 후 L1 `local_hypercube_slice`로 $O(K)$ 소유권 중복 제거를 완료(CPU Gloo·Pickle 0건)한다. Stage 2 Sweep-Line이 `8->6` 최소 교차 구간(`8,388,608B + 2,793,472B = 11,182,080B`)을 $O((S+L)\log(S+L) + \text{overlaps})$로 산출해 `CorePartition::Io`가 미사용 683행을 건너뛴 부분 `pread`로 `PinnedStagingRing` + `HalEventToken(tl=15_100)` H2D 복원을 수행한다.

#### 4.53 SNN 순수 함수형 `SpikingStateSlot` → 32× `BitPacked1` → Add-Only `spike_matmul` → Surrogate / 온라인 `e-prop` & 항상성 (`53`)
- **다이어그램**: [53-snn-bitpacked1-spiking-state-slot-surrogate-and-eprop.puml](diagrams/05-sequence/puml/53-snn-bitpacked1-spiking-state-slot-surrogate-and-eprop.puml) ([PNG](diagrams/05-sequence/rendered/53-snn-bitpacked1-spiking-state-slot-surrogate-and-eprop.png))
- **32× `BitPacked1` & 이중 가소성 분기**: `SpikingNeuron(ALIF)`이 `v_mem/i_syn/adapt_a`를 순수 함수형 `13::StateBank`에만 보관(가변 `self.v` 버그 0건)하고 스파이크를 64 KiB `u64` 워드로 32× 압축한다. `01b::spike_matmul(ADD_ONLY_ACCUM)`이 `u64` CTZ로 95.8% 영 스파이크를 건너뛰며, `ATan` Surrogate BPTT(`Revolve O(log T)`)와 $O(1)$ 메모리 온라인 `e-prop`(`20::WF_BIO`)으로 분기하고 `19::PolicyGuardEngine` 항상성 가드로 발화율을 제어한다.

#### 4.54 GNN METIS/Halo `GraphNeighborSampler` → UVA/RDMA 피처 → 불변 `CSR/CSC` `gSDDMM+gSpMM` → 차수 인식 워프 로드밸런싱 (`54`)
- **다이어그램**: [54-gnn-csr-csc-topology-neighbor-sampler-and-gspmm-sddmm.puml](diagrams/05-sequence/puml/54-gnn-csr-csc-topology-neighbor-sampler-and-gspmm-sddmm.puml) ([PNG](diagrams/05-sequence/rendered/54-gnn-csr-csc-topology-neighbor-sampler-and-gspmm-sddmm.png))
- **Zero-`[|E|,d]` 융합 & 원자리스 `CSC` 역전파**: L6 전담 `20::GraphNeighborSampler`(METIS 8-Way+Halo)가 47.7 GiB 계층 `05::GraphFeatureStore`에서 32 MiB 서브그래프 피처를 UVA/RDMA로 수집한다. 불변 이중 `06::GraphTopology(CSR/CSC)` 위에서 단일 런치 `gSDDMM+gSpMM`이 층당 256 MiB `[524_288, 256]` 엣지 버퍼를 제거하고, 허브(`deg>=1_024` Split-K)·꼬리(`deg<32`) 분리와 원자리스 `CSC` 역전파 및 Dirichlet 에너지 과평활 가드를 결합한다.

#### 4.55 Deformable `DCNv4` (`FP32_COORD_REQUIRED` + Zero-`im2col` `NHWC`) & 3D `SparseVoxel3D` 27-오프셋 `implicit_sparse_gemm` (`55`)
- **다이어그램**: [55-deformable-dcnv4-fp32-coord-and-3d-sparse-voxel-grid.puml](diagrams/05-sequence/puml/55-deformable-dcnv4-fp32-coord-and-3d-sparse-voxel-grid.puml) ([PNG](diagrams/05-sequence/rendered/55-deformable-dcnv4-fp32-coord-and-3d-sparse-voxel-grid.png))
- **FP32 좌표 핀닝 & 0.19% 점유 3D Submanifold Conv**: `13::PrecisionMapManager`가 `offset_proj`에 `FP32_COORD_REQUIRED`를 강제해 저정밀 좌표 표류를 차단하고 `NHWC` 융합으로 288 MiB `im2col` 스크래치를 제거하며 단일 패스 `(dX, dOffset, dMask)` 역전파와 0.4% OOB 포렌식 가드를 수행한다. 병렬 경로에서 `SparseVoxel3D`는 16.0 GiB 밀집 HBM을 0B로 대체한 GPU 플랫 해시 27-오프셋 Rulebook으로 128k 활성 복셀만 무팽창 실행한다.

#### 4.56 Spectral FFT/FNO (`pal::DynamicLib` `cuFFT`/Stockham → `SpectralPlanCache` → `rfft_nd` → `32×32` 절단 → `irfft_nd` 수반) (`56`)
- **다이어그램**: [56-spectral-fft-fno-plan-cache-and-complex-mode-truncation.puml](diagrams/05-sequence/puml/56-spectral-fft-fno-plan-cache-and-complex-mode-truncation.puml) ([PNG](diagrams/05-sequence/rendered/56-spectral-fft-fno-plan-cache-and-complex-mode-truncation.png))
- **동적 FFT 로딩(`GATE-03`) & 해석 에르미트 수반**: `02::pal::DynamicLib`가 `libcufft`/`libhipfft`를 동적 로딩(정적 SDK·GPL FFTW 0건)하고 CPU `StockhamSimdFft`·Metal/Vulkan 폴백을 제공한다. 정수 키 LRU `SpectralPlanCache`가 32 MiB 슬랩을 0.0 ms로 재사용하며, `FP32_COORD_REQUIRED` 위상 보호 하에 `256×129 -> 32×32`(32.25× 압축, 4 MiB C64) 모드 절단과 `1/N` 정규화 해석 에르미트 VJP를 수행한다.

#### 4.57 Equivariant `E(3)/SE(3)` (240채널 Irreps + FP32 $Y_l^m$ → 41/729 희소 CG `segmented_tp` → 보존력 이중 역전파) (`57`)
- **다이어그램**: [57-equivariant-e3-se3-segmented-tensor-product-and-cg-table.puml](diagrams/05-sequence/puml/57-equivariant-e3-se3-segmented-tensor-product-and-cg-table.puml) ([PNG](diagrams/05-sequence/rendered/57-equivariant-e3-se3-segmented-tensor-product-and-cg-table.png))
- **94.4% 희소 CG 축약 & 보존력 이중 역전파**: `"64x0e + 32x1o + 16x2e"` 240채널을 0B 패딩으로 패킹하고 `FP32_COORD_REQUIRED`로 `r_ij`·구면조화함수 $Y_l^m$의 회전 오차를 차단한다. `.rodata`/상수 캐시의 41/729 희소 Clebsch-Gordan 테이블로 `segmented_tp + 04::gSpMM`을 융합해 364.5 MiB `[|E|, 9, 9, 9]` 스크래치를 제거하고, 해석적 `08::VJP` 이중 역전파로 $F_i = -\partial E / \partial r_i$ 등변 오차 $< 10^{-6}$을 보장한다.

#### 4.58 `TemporalScanOps` 3-모드 디스패치 (Mode 1 Revolve 순차 · Mode 2 `128×64` SSD/DeltaNet/TTT · Mode 3 FP32 `dp_scan`) (`58`)
- **다이어그램**: [58-temporal-scan-ops-3mode-ssd-deltanet-ttt-and-dp-scan.puml](diagrams/05-sequence/puml/58-temporal-scan-ops-3mode-ssd-deltanet-ttt-and-dp-scan.puml) ([PNG](diagrams/05-sequence/rendered/58-temporal-scan-ops-3mode-ssd-deltanet-ttt-and-dp-scan.png))
- **단일 `RegionId(Scan)` 3-모드 하강 & 학습↔서빙 연속성**: Python 루프 언롤링 없이 단일 `09::RegionId(Scan)`을 ① Mode 1 Binomial Revolve(L=8,192에서 13개 체크포인트, 630× HBM 절감), ② Mode 2 청크 `128×64` Tensor-Core SSD/DeltaNet/TTT + 7스텝 Blelloch, ③ Mode 3 FP32 로그-세미링 `dp_scan`으로 분기 하강한다. 학습은 `08::SplitVjpBundle`, 서빙은 `14::PagedStatePool` $O(1)$ 재귀 디코드로 무손실 연결된다.

#### 4.59 공용 `ScanSortOps` (`radix_sort`/`exclusive_scan`/`box_nms`) & 선택 3DGS `DiffTileRaster` 6.4M-키 비닝 → 역순 $O(1)$ VJP (`59`)
- **다이어그램**: [59-scan-sort-ops-and-3dgs-diff-tile-raster-binning.puml](diagrams/05-sequence/puml/59-scan-sort-ops-and-3dgs-diff-tile-raster-binning.puml) ([PNG](diagrams/05-sequence/rendered/59-scan-sort-ops-and-3dgs-diff-tile-raster-binning.png))
- **무-CUB 공용 프리미티브 & $O(1)$ 메모리 3DGS VJP**: 순수 Rust/HAL `ScanSortOps`(`radix_sort`/`exclusive_scan`/`unique_consecutive`/`topk`/`box_nms`)가 MoE·Multi-LoRA·Detection·3DGS를 CUB/Thrust 의존성 없이 통합 지원한다. 6.4M `u64` 키를 102.4 MiB 재사용 슬랩에서 0-동기화로 8,160 타일에 비닝한 뒤, 선택 `DiffTileRaster`가 $T_i < 10^{-4}$ 조기 종료 순전파와 픽셀별 테이프 0B의 역순 $O(1)$ FP32 VJP를 수행한다.

#### 4.60 `ImplicitAndOdeAdjoint` 3-모드 (Anderson DEQ IFT `GMRES` · $O(1)$ 역방향 Adjoint ODE · 무-브레이크 $k$-차 PINN) (`60`)
- **다이어그램**: [60-implicit-ode-adjoint-deq-continuous-and-kth-pinn.puml](diagrams/05-sequence/puml/60-implicit-ode-adjoint-deq-continuous-and-kth-pinn.puml) ([PNG](diagrams/05-sequence/rendered/60-implicit-ode-adjoint-deq-continuous-and-kth-pinn.png))
- **$O(1)$ 궤적 메모리 & 무-그래프-브레이크 $k$-차 PINN**: `08::IDiffOracle`이 ① Anderson DEQ IFT(L2 `06::GMRES` VJP, K=32, 궤적 테이프 0B), ② 연속시간 역방향 Adjoint ODE(`t: 1.0 -> 0.0`, 64 RK45 스텝, $O(1)$ HBM), ③ 단일 `09::IrModule` 내부 컴파일 `JVP(VJP)`·중첩 `vmap(jvp)` $k$-차 PINN(FP32/FP64 PDE 잔차)을 단방향 DAG 준수 하에 통합 실행한다.

#### 4.61 L6 `DiffusionFlowWorkflow` (Rectified Flow-Matching + CFG → `step_conditional` → `HalEventToken` 비동기 `EMA` → ODE 샘플링) (`61`)
- **다이어그램**: [61-l6-diffusion-flow-workflow-cfg-and-async-ema.puml](diagrams/05-sequence/puml/61-l6-diffusion-flow-workflow-cfg-and-async-ema.puml) ([PNG](diagrams/05-sequence/rendered/61-l6-diffusion-flow-workflow-cfg-and-async-ema.png))
- **L6 전담 생성·EMA 상태(`INV-5`) & 무스톨 Stream 1 중첩**: Flow-Matching 스케줄·무상태 `Philox4x32_10` 10% CFG 드롭아웃·`theta_ema`를 L6에만 격리(L4 `StateBank`/L5 내 0B)한다. `step_conditional`이 `HalEventToken(tl=18_240)`을 발행해 Stream 1 비동기 `EMA` 갱신(`skip_flag` 존중)을 다음 배치 컴퓨트와 병렬 중첩하고, `08::ImplicitAndOdeAdjoint`(NFE=28, 1× 2B CFG `w=7.5`) 샘플링과 `19::CKPTM` CAS 동시 영속화로 완결한다.

#### 4.62 DLRM `FusedRaggedEmbedding` (3계층 HBM↔Host↔NVMe 캐시 → Zero-Unpooled 융합 갱신 → Table/Col/Row `AllToAll` 중첩) (`62`)
- **다이어그램**: [62-dlrm-fused-ragged-embedding-3tier-cache-and-alltoall.puml](diagrams/05-sequence/puml/62-dlrm-fused-ragged-embedding-3tier-cache-and-alltoall.puml) ([PNG](diagrams/05-sequence/rendered/62-dlrm-fused-ragged-embedding-3tier-cache-and-alltoall.png))
- **1.2 TiB 3계층 Zipfian 캐시 & Zero-Unpooled 융합 갱신**: 393k 래그드 인덱스를 `01b::ScanSortOps`로 중복 제거한 뒤 Tier 1 HBM(94.2%, 48 GiB/GPU)·Tier 2 Host/UVA(5.3%, `PinnedStagingRing`)·Tier 3 NVMe(0.5%, `CorePartition::Io`)로 분기 해결한다. 96 MiB 미풀링 `[393_216, 128]` 스크래치 없이 단일 런치로 Gather+Pool 및 희소 행별 Adagrad/Adam 갱신을 융합하며, 선형 SSA `AllToAll(%emb_dp, %tok_64)`를 하단 Dense MLP와 0.0 ms 스톨로 중첩한다.
