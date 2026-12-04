# 09. Sequence Architecture Specification (62-View Atomic Interaction Protocol Suite)

> **Status**: **Wave 1 Complete (`01`–`03` / 62 Atomic Sequence Views — Part A Foundation & L0 CPU Started; 4 Legacy Views Decomposed)**
> **UML 위치**: Architecture (4) → Deployment (13) → Component (22) → Object (64 Atomic Views, 100% Complete) → **Sequence (62 Atomic Views — Wave 1: `01`–`03` 완료)** → Class (2) → State/Activity (2)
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
   - **`set separator none` & `< 4096px` 렌더링 규율**: 매 웨이브(3장 단위, 최종 Wave 21은 2장)마다 Kroki PNG(`< 4096px`), 직접 시각 검수, 문서 동기화, 전수 위생·링크·패리티 게이트(0건)를 통과한 뒤 다음 웨이브로 진행한다.
3. **v1.3 정준 심볼 100% 정렬 (`CA-01`..`CA-11` · `ADR-001`..`ADR-019`)**: 전 62종은 `HalEventToken`(24B `Copy`), `InlineShapeStrides`, 9-variant `BufferRole`, `ForwardHints`, `DeviceHandle { kind: DeviceKind, id: DeviceId }`, `08::RematCostProfile`, `IrModuleId`/`RegionId`/`BlockId`/`NodeId`/`ValueId`, 7-variant `StreamRole`, `PinnedStagingRing`, `PythonAstControlFlowRewriter`, `DLPack v1.3`, `I_SC_KVC`, `I_PSTR`, `<<optional feature: framework>>` 규약을 100% 준수한다.

---

## 2. 4-파트 분할 마스터 카탈로그 (`01`–`62`, 64-Object 100% 추적 매핑)

### Part A — Compute Core (`01`–`16`, 16종 · `04-object` `01`–`18` 대응 · Waves 1–6)

| # | 계층 | 원자 시퀀스 프로토콜 | 대응 `04-object` | 핵심 동적 검증 (`par` / `alt` / `critical`) | Wave |
| :---: | :--- | :--- | :---: | :--- | :---: |
| **01** | Foundation `01b` | **Static `CORE_OP_TABLE` 부트스트랩(`OnceLock`) & `synop_plugin_init()` `ArcSwap` RCU 등록** ([puml](diagrams/05-sequence/puml/01-static-core-op-table-bootstrap-and-arcswap-oot-registration.puml) · [png](diagrams/05-sequence/rendered/01-static-core-op-table-bootstrap-and-arcswap-oot-registration.png)) | `02`, `03` | `OnceLock` 1회 초기화 → `alt` `OpCode(0..0x7FFF)` 충돌 거부 vs `ArcSwap` RCU 교체·`gen 1` 회수 | W1 ✅ |
| **02** | Foundation `01` | **`TensorMeta` 뷰 슬라이싱(`BlockAlignmentGuard`) & `O(1)` `Arc` CoW 쓰기 분기** ([puml](diagrams/05-sequence/puml/02-tensor-meta-block-alignment-guard-and-arc-cow-write-fork.puml) · [png](diagrams/05-sequence/rendered/02-tensor-meta-block-alignment-guard-and-arc-cow-write-fork.png)) | `01` | 정렬 Zero-Copy vs `alt` 비정렬 `Err(UnalignedBlockSlice)` 거부; `strong==2` CoW 신규 할당 | W1 ✅ |
| **03** | L0 `02::cpu` | **Parallel CPU 32-Core 2-NUMA 디스패치 (`wake_subset`, 스택 `SyncBarrier`, `DenormalGuard`, THP)** ([puml](diagrams/05-sequence/puml/03-parallel-cpu-numa-sync-barrier-dispatch.puml) · [png](diagrams/05-sequence/rendered/03-parallel-cpu-numa-sync-barrier-dispatch.png)) | `04` | `CorePartition` 기상 → `DenormalGuard` RAII → `par` First-Touch 2 MiB THP → 0B 스택 `SyncBarrier` | W1 ✅ |
| **04** | L0 `02`–`03` | **`13-Row PAL` 동적 드라이버 로딩(`cuGetProcAddress_v2`) & Post-Fork `FORK_GENERATION` 가드** | `05`, `06` | 부재 드라이버 우아 강등(`device_count=0`) → `fork()` 후 `FORK_GENERATION` 불일치 전 가속기 차단 | W2 |
| **05** | L0 `03::gcap` | **CUDA/HIP Graph 캡처, `PrivatePool` VA 격리 & 노드 14 실패 시 2× LIFO RAII 롤백** | `07` | 정상 캡처→리플레이 vs `alt` 노드 14 실패 시 `GraphPoolGuard`→`GraphCaptureGuard` LIFO 롤백 | W2 |
| **06** | L0 `03::metal` | **Apple Silicon 3단 AOT Metallib 선택, `commitAndContinue(16)` & 4티어 UMA Zero-Copy** | `08` | `-weak_framework` 로딩 → `CB<=32` 커밋 → `MTLSharedEvent`→`HalEventToken` → `Arc` 공유 해제 | W2 |
| **07** | L0 `03::vk/tpu/npu` | **이기종 가속기 통합 24B `HalEventToken` 무-폴링 동기화 (Vulkan · TPU PJRT · NPU Fence)** | `09` | `par` `VkSemaphore(TIMELINE)` / `PJRT_Event` / `ID3D12Fence` → 공통 24B `HalEventToken` 대기 | W3 |
| **08** | L1 `05::mem` | **VMM 확장 할당, `AutoStreamUseTracker` 교차 스트림 기록 & HoL-Free `DeviceDeferredFreeQueue` 회수** | `10` | 67-샤드 비재귀 락 할당 → 교차 스트림 추적(`limbo_bytes`) → 스트림별 `HalEventToken` HoL-Free 회수 | W3 |
| **09** | L1 `05::symm` | **NVLink/MNNVL `SymmetricSlabPool` 4단계 `MulticastSetup` (`pal::HandleTransfer`) & 락 밖 지연 해제** | `11` | CSPRNG `alloc_id` → 4단계 핸들 교환/멀티캐스트 매핑 → `SystemScope` `signal_pad` → 락 밖 해제 | W3 |
| **10** | L1 `05::oom` | **`OomPressureGuard` 락 0개 진입 4단계 OOM 복구 시퀀스** | `12` | 할당 실패 → `critical` 67-샤드 락 0개 해제 → Stage 1(DFQ) → Stage 2(VMM) 조기 충족 시 Stage 3/4 스킵 | W4 |
| **11** | L1 `04::geom` | **`MultiOperandGeometryNormalizer` (`collapse_dims` → 32-Bit 증명 → `SplitUntil32Bit`) & `IntDividerU32`** | `13` | `4D→2D` 병합 → `abs()` 32b 증명 → `alt` 초과 시 4분할 재귀 → `IntDividerU32` 런치 | W4 |
| **12** | L1 `05::mesh` | **CuTe `DeviceMesh` 무상태 Dijkstra `Redistribute` & 선형 SSA `(TensorVal, AsyncToken)` 1회 소비** | `14` | `ShardingSpecId` 전파 → PQ+Dijkstra 최적 경로 → `comm.start` → 컴퓨트 중첩 → `comm.wait(%tok)` | W4 |
| **13** | L1 `05::fsdp` | **FSDP 고정 `ArenaSlotBinding` 3-레인 `StreamRole` 중첩 (`AllGather` ∥ `Compute` ∥ `ReduceScatter`)** | `15` | `par` 3-레인 스트림 + 정적 64 MiB `slot_23/24` 교대 → Same-Stream Elision & Cap-K=2 HSDP 방어 | W5 |
| **14** | L0 `03::coll` | **`CollectiveHandle` `NcclCAbi` 비차단 디스패치, 30s `TimeoutLease`, 88B Flight Ring & SWAR NaN 검사** | `16` | 무-`api_mutex_` 발행 → GPU `start_event` 30s 리스 → 88B 링 기록 → `0.0 ms` SWAR NaN 검사 | W5 |
| **15** | L2 `06::blas` | **L2 독립 `ScaledBlas v2` (NVFP4 2단계 `ScalingRecipe` & `(dev, stream)`-바운드 `cublasLt` 풀)** | `17` | 2단계 스케일 검증 → 정수 키 LRU → 32 MiB 재사용 슬랩 바인딩 → Tensor-Core GEMM | W5 |
| **16** | L2 `06::linalg` | **L2 비동기 GPU LAPACK/SVD (`+1 ULP` 쿼리, 0-스톨 `info`) & HMT `RandomizedSpectralEngine`** | `18` | `f32::next_up()` `+1 ULP` 워크스페이스 → 디바이스 `info` 무스톨 반환 → 640 KiB HMT `randomized_svd` | W6 |

### Part B — Compiler, Autograd, Inspect & Model (`17`–`31`, 15종 · `04-object` `19`–`33` 대응 · Waves 6–11)

| # | 계층 | 원자 시퀀스 프로토콜 | 대응 `04-object` | 핵심 동적 검증 (`par` / `alt` / `critical`) | Wave |
| :---: | :--- | :--- | :---: | :--- | :---: |
| **17** | L1 `04` · L3a `09` | **`EvalBoundaryTrigger` 1회 `CompileContext` 스냅샷 & Dense Arena `IrModule` 구축** | `19` | `eval()` 1회 TLS 스냅샷(`alt` `sig=0x0` 0.0% 바이패스) → `56B` Dense Arena SSA + `RegionId`/`MeshCoord` | W6 |
| **18** | L3a `09::sym/alias` | **`PureRustSymEngine` `u_k` 지배 검증(선행 `RuntimeAssert`) & 보수적 `PointsToAliasDb` (`TooHard → SafeCopy`)** | `20` | 8B `SymDim` 전파 → `u_k` 지배 검증 → Tarjan SCC/WAW → `alt` 인플레이스 vs `TooHard → SafeCopy` | W6 |
| **19** | L3a `09::guard/jit` | **7-Layer `GuardKey`, 무잠금 `ArcSwap` 히트/미스, 8랭크 `all_reduce(MIN)` 합의 & `StaticBinaryLauncher<4>`** | `21` | 32B `blake2b` 키 → `alt` `ArcSwap` 히트 vs 미스 재컴파일 & 8랭크 합의 → 스택 `[u64;4]` 런치 | W7 |
| **20** | L3a `09` · L1 `04` | **`Loop-Level IR` 양방향 레이아웃 동결, Roofline `BackendCaps` 가드레일, `ScheduleIR` & `2D Strip-Packing`** | `22` | `IndexExprArena` ↔ `LoopSsaBlock` → `FlexibleLayout` 동결(I4) → Roofline 가드 → `O(log N)` 96 MiB 슬랩 | W7 |
| **21** | L3a `08::eager` | **Eager 40B `DynamicReverseTape` 역전파(`Arc==1` 스틸링 / 비재귀 `Drop`), `DualTensor` & `NonSmoothDiffEngine`** | `23` | 40B `TapeNode` → `topo_depth` 가지치기 → `SavedSlot::take()` & 리프 스틸링 → 비재귀 `Drop` + STE/Surrogate | W7 |
| **22** | L3a `08::vjp` | **Graph-Mode 3-`IrModuleId` `SplitVjpBundle` (`F` / `I: dX` / `W: dW`) 분할 실행 & 대수적 `Redistribute` Adjoint** | `24` | `F`(`ActivationSlotMap`) → `I: dX` 즉시 전송 → `par` 버블 `W: dW` 지연 실행 + 대수적 `Redistribute` 수반 | W8 |
| **23** | L3a `08` · L3b `12` *(DIP)* | **`12→08::RematCostProfile` 단방향 DIP 주입 & 3단 `RematPlanner` (Dinic + Hirschberg + Revolve) 재계산** | `25` | `12` 비용 행렬 단방향 주입 → 3단 솔버 선택 → `StatelessPrngSplitter` 비트 재현 재계산 + `QuantCodecPair` | W8 |
| **24** | L3a `07` · `09` | **`FlexAttention` 불변 `ForwardHints<'a>`, 1급 `RegionId` `score_mod`/`mask_mod`, BCSR & 통합 $\ln$ `AuxOutput`** | `26` | `ForwardHints` + `RegionId(4,5)` 하강 → `32×32` BCSR + `PagedBlockMaskView` → 통합 $\ln$ `lse` 반환 | W8 |
| **25** | L3a `07` · L1 `05` · L2 `06` | **`MoE` EP (`MoeRouter` 16B 사전 검증 → 선형 SSA `AllToAll` → 단일 런치 `scaled_grouped_mm` → 대칭 `A2A`)** | `27` | `radix_sort` → 16B 정렬 검증(`Q3`) → 선형 SSA `AllToAll` → `ScaledGroupedMmOp` → 역방향 `A2A` | W9 |
| **26** | L3b `10::session` | **`ActiveSessionRegistry` 0.0% 바이패스, 512-ID `ThreadLocalSubqueue`, 3단 락 순서 & `PinnedStagingRing(K=3)` DMA** | `28` | `alt` `active_mask==0` 스킵 vs `EventBlock` → `critical` `Host→Device→FreeQueue` → `DmaOffload` | W9 |
| **27** | L3b `11`–`12` | **`GradTap(PreSync)` 1-Bit MTA (`ReduceOp::Max`), `AllocTagRecord`, 단일 패스 N-Shadow SQNR & `Arrow-SoA`** | `29` | 단일 런치 MTA(`ReduceOp::Max {0,1}`) → `BufferRole` 태그 → FP32 N-Shadow SQNR(`F6`) → Zero-Copy `Arrow-SoA` | W9 |
| **28** | L3b `12` · L3a `08` | **행렬 비생성 2차 미분 기하 (`linearize_jvp`, `hvp_fn` Lanczos ESD & `chunk_vmap_vjp`→`I_PSTR` 인-HBM Fisher)** | `30` | `IDiffOracle` 프라이멀 재사용 → `hvp_fn` + L2 `RandomizedSpectralEngine` Lanczos → `I_PSTR` 인-HBM Fisher | W10 |
| **29** | L3b `12` · `10` | **제3자 버전드 C-ABI `AnalyzerPluginVTable` 부착, `_field_union` 1회 HBM 병합 & 읽기 전용 `Arrow-SoA` 팬아웃** | `31` | `abi_version=13` 검증 → `_field_union(0x0007)` 1회 HBM 읽기 → 불변 `*const Arrow-SoA` 팬아웃 | W10 |
| **30** | L4 `13::model` | **L4 `NetRegistry` 3분리, $O(K)$ `WeightBufferBinder`, $O(1)$ `AliasGroupId` 검증 & `AdapterBank` `ArcSwap` 핫스왑** | `32` | 64b `MappedFile` $O(K)$ 바인딩 → `alt` `AliasGroupId` VA 불일치 거부 vs 통과 → `ArcSwap` 무잠금 LoRA | W10 |
| **31** | L4 `13::pmap/state` | **L4 4도메인 `PrecisionMapManager` (`NetRole` 격리, `R6` 하드 미분 차단) & 4종 비학습 `StateBank` 수명주기** | `33` | `NetRole`별 4도메인 조회 → `alt` `qat_ste==None && requires_grad` 하드 에러(`R6`) vs 4종 `StateBank` 갱신 | W11 |

### Part C — Serving & 4-Language Interop (`32`–`45`, 14종 · `04-object` `34`–`47` 대응 · Waves 11–15)

| # | 계층 | 원자 시퀀스 프로토콜 | 대응 `04-object` | 핵심 동적 검증 (`par` / `alt` / `critical`) | Wave |
| :---: | :--- | :--- | :---: | :--- | :---: |
| **32** | L5 `14::serve` | **`PrefixRadixCache` Zero-Copy 접두 공유(`dma_pin_cnt`), `ChunkedPrefill`/`Decode` 혼재 & GPU `PagedBlockMaskView`** | `34` | Radix 히트 → `alt` `dma_pin_cnt==1` 퇴거 차단 vs LRU 퇴거 → `1,536+512=2,048` 예산 & Philox 샘플링 | W11 |
| **33** | L5 `14`/`15` · L0 `03` | **Disaggregated Prefill→Decode Paged KV RDMA 전송 (1× 부트 MR, mTLS+HMAC, 4-Span Batch, 양단 리스 & CQ `eventfd`)** | `35` | 1× MR + mTLS/HMAC Grant → 양단 `PageLeaseGuard` → 4 SG-WR `submit_batch` → ARM64 Release + CQ `eventfd` | W11 |
| **34** | L5 `14`/`15` | **RDMA 피어 격리 `TransportAborted` 장애 회수 & 이기종 `PagedStatePool` (KV/SSM/SNN) 무중단 지속** | `36` | Node 3 `IBV_QPS_ERR` → L0 QP 리셋(`0 os._exit(1)`) → `[914,919]` 취소·리스 `Drop` ∥ 생존 KV/SSM/SNN 무중단 | W12 |
| **35** | L5 `15`/`14` · L4 `13` | **`SpeculativeDecodeCoordinator` K=5 Draft → 1× Target 검증 & 활성 `PageLeaseGuard` 리와인드 차단** | `37` | `Draft(1B)` K=5 → `Target(70B)` 1× 검증 → `alt` `dma_pin_cnt==1` `HalEventToken` 지연 해제 vs 즉시 `+512 KiB` 반환 | W12 |
| **36** | L5 `15::mlora` · L4 `13` | **`Multi-LoRA SGMV` 이기종 랭크 `r={0,8,16,32}` Zero-Padding 그룹화 & 단일 런치 융합 실행** | `38` | `AdapterBank` `ArcSwap` → `radix_sort` 4세그먼트(0 패딩) → Q4_K 베이스 GEMM + 1회 `FusedSgmv` 누적 | W12 |
| **37** | L5 `15::ltel` · L3b `10` | **`LiveTelemetrySidecar` 1%/이상치 `try_push`, 유한 링 포화 `DropCounter` & `CorePartition::Inspect` 격리 드레인** | `39` | 32B POD `try_push` → `alt` 정상 적재 vs 4,096 포화 `DropNewest` + `DropCounter` → `Inspect` 드레인 + 이상치 프로브 | W13 |
| **38** | Interop-1 `16` · L0 `02` | **Zero-Pickle `.pt2` (ZIP-Slip & 5대 Pickle 거부) & 64-bit `pal::MappedFile` GGUF v3 Zero-Copy 바인딩** | `40` | `alt` `../../` ZIP-Slip·Pickle 거부 vs 64b `MappedFile` + `checked_add` → `(dev, storage_id, dtype)` 중복 제거 | W13 |
| **39** | Interop-1 `16` · L3a `09` | **`TorchAtenFxDialectBridge` → 단조 `IrVersionUpgrader`($v4 \to v6$) → `DialectVerifier` → `EquivalenceVerifier`** | `41` | 스트리밍 파싱 → `const IR_UPGRADE_CHAIN` In-Place → `DialectVerifier` → `layer_sqnr` & `dim∈{0,1,2,128}` 반례 | W13 |
| **40** | Interop-2 `17`/`18` · L1 `05` | **Pure C99 `libsynop` (`256B Desc`) · C++20 `8B` `noexcept` RAII 소멸 & `EDEL` `HalEventToken` GPU UAF 봉쇄** | `42` | `synop_abi_handshake` → `~TensorHandle() noexcept` → `Arc 1→0` `EDEL` `record_stream` → `DFQ` Stream 3 후 해제 | W14 |
| **41** | Interop-2 `18`/`17` · L1 `05` | **Python `DLPack v1.3` · Java Panama `MemorySegment` · TypeScript N-API v9 3대 관리 언어 Zero-Copy 공유** | `43` | 단일 64 MiB `UnifiedBuffer` → `PINNED_IMMUTABLE` → `par` Py Exchange-API / JVM Panama / TS External `ArrayBuffer` | W14 |
| **42** | Interop-2 `18`/`17` | **4언어 FFI 비정상 수명·교차 스레드 경합 시퀀스 (PEP 703 No-GIL / Panama 조기 `Arena.close()` / TS GC 스윕)** | `44` | GPU Stream 2 중 `par` Py `ThreadId`/`Py_IsInitialized()` / JVM `JVM_ARENA_PINNED` / TS `napi_ref` → `HalEventToken` 후 해제 | W14 |
| **43** | Interop-2 `17::aot` · L1 `05` | **Standalone AOT `SynopModelContainer` 이중 가중치 핫 스왑 (`WritePriorityRwLock` `gen 2→3` & `InFlight` 드레인)** | `45` | `291/291` 검증 → `WritePriorityRwLock` 슬롯 플립 → `par` 신규 `gen 3` 실행 ∥ 진행 중 `gen 2` `HalEventToken` 후 언맵 | W15 |
| **44** | Interop-2 `17::pfw` | **`PanicFirewall` C-ABI 양방향 `catch_unwind` · `*mut` NULL 차단 · `dlclose()` 안전 `Copy` TLS & `synop_last_error_utf8()`** | `46` | `alt` NULL / 패닉 / 역콜백 오류 → 양방향 `catch_unwind` → `Copy [u8; 1024]` TLS 갱신 → `SynopStatus` & 안전 언로드 | W15 |
| **45** | Interop-2 `18::wasm` · `01/01b` | **브라우저/엣지 `@synop-rs/synop-web` (`wasm32` `no_std` 64연산 `ops-core` → WebGPU/WGSL → `[Symbol.dispose]()` 해제)** | `47` | `no_std` 검증 → WGSL 실행(0 PAL / 0 L6) → TC39 `using` 탈출 `[Symbol.dispose]()` → `gpuBuffer.destroy()` | W15 |

### Part D — L6 Framework & `ADR-018`/`ADR-019` Paradigms (`46`–`62`, 17종 · `04-object` `48`–`64` 대응 · Waves 16–21)

| # | 계층 | 원자 시퀀스 프로토콜 | 대응 `04-object` | 핵심 동적 검증 (`par` / `alt` / `critical`) | Wave |
| :---: | :--- | :--- | :---: | :--- | :---: |
| **46** | L6 `19` · L1 `05` | **L6 `ControlPlaneRuntime` (mTLS/UDS) · `PolicyGuardEngine` → `ControlTransaction` 프리-스냅샷, 프로브 & 승격/롤백** | `48` | mTLS/UDS 관측 → `PinnedStagingRing` 사전 스냅샷 → `PHDSP` 적용 → 마이크로 프로브 → `alt` 승격 `v13` vs 즉시 롤백 `v12` | W16 |
| **47** | L6 `19` · L1 `05` · L0 `02` | **Zero-Pickle `96B` SHA-256 `SynopCheckpointManifestHeader`, `CorePartition::Io` 무-GIL 업로더 & 원자 CAS `CURRENT`** | `49` | `HalEventToken` D2H → 불변 `ckpt_v00013` 샤드 + `96B` SHA-256 `fsync` → 단일 `rename(CURRENT)` + 리니지 GC | W16 |
| **48** | L6 `20` · L3a `08` · L1 `05` | **`DistributedStepOrchestrator` 정적 `StepAction`, 2-스트림 동시 `OverlapFB(F ∥ I)`, 버블 `W`, RAII Join & `OrderedSequencer`** | `50` | Kahn/Rank-Parity 정적 검증 → `par` `Forward(s=0)` ∥ `BwdInput(s=1)` → 버블 `W` → RAII `UnevenStepBarrier` & `StepBoundaryMarker` | W16 |
| **49** | L6 `20` · L3b `11` | **L6 비동기 `DynamicLossScaler` (`non_finite_flag` GPU 직결 `step_conditional`) & `ParamPath` `StateSlot` AdamW** | `51` | L3b `ReduceOp::Max {0,1}` GPU 직결 → `alt` `*skip_flag!=0` 인-커널 스킵+백오프 vs `*skip_flag==0` AdamW 갱신(0 호스트 스톨) | W17 |
| **50** | L6 `20`/`19` · L5 `14`/`15` | **`OptionalRlWorkflowPlugin` GRPO 폐루프 (L5 순수 롤아웃 → L6 업데이트 → `19::CKPTM` 동기화 → `15::I_GOV` 컷오버)** | `52` | L5 순수 추론 4,096 궤적 → L6 GRPO 갱신 → `19::CKPTM v64` 커밋 → `15::I_GOV` `WritePriorityRwLock` 컷오버(`INV-5`) | W17 |
| **51** | L6 `20`/`19` · L0 `02`/`03` | **클러스터 장애 감지 (Linux D-state `WorkerWatchdog`) → `ElasticRendezvous` $O(1)$ CAS → `ReconfigureNCCL` (`epoch 3→4`)** | `53` | `SharedMemIpc` D-state 감지 → Rank 7 단독 종료(`0` 자폭) → $O(1)$ CAS 라운드 4 → UUID `compareSet` `shrink+grow` → `v13` 복원 | W17 |
| **52** | L6 `19` · `16` · L1 `05` | **분산 체크포인트 2단계 플래닝, Sweep-Line `ReadItem` `8→6` 리샤딩 & `CorePartition::Io` 부분 `pread` H2D 복원** | `54` | L1 `local_hypercube_slice` + $O(K)$ 소유권 → Sweep-Line `8→6`(11.18 MB) → 부분 `pread` → `HalEventToken` H2D 복원 | W18 |
| **53** | `ADR-018` SNN | **SNN 순수 함수형 `SpikingStateSlot` → 32× `BitPacked1` → Add-Only `spike_matmul` → Surrogate / 온라인 `e-prop` & 항상성** | `55` | `SpikingStateSlot` 갱신 → 64 KiB `BitPacked1` → Add-Only `spike_matmul` → `alt` Surrogate BPTT vs $O(1)$ `e-prop` + 항상성 가드 | W18 |
| **54** | `ADR-018` GNN | **GNN METIS/Halo `GraphNeighborSampler` → UVA/RDMA 피처 → 불변 `CSR/CSC` `gSDDMM+gSpMM` → 차수 인식 워프 로드밸런싱** | `56` | METIS/Halo 샘플링 → UVA/RDMA 32 MiB 페치 → `CSR` 융합 순전파(0 `[|E|,d]`) → `CSC` 원자리스 역전파 + 과평활 가드 | W18 |
| **55** | `ADR-018` Vision/3D | **Deformable `DCNv4` (`FP32_COORD_REQUIRED` + Zero-`im2col` `NHWC`) & 3D `SparseVoxel3D` 27-오프셋 `implicit_sparse_gemm`** | `57` | `par` `offset_proj` FP32 핀닝 + `NHWC` 융합 + 단일 패스 역전파/OOB 가드 ∥ 0.19% 점유 `SparseVoxel3D` 27-오프셋 Rulebook 실행 | W19 |
| **56** | `ADR-018/019` Spectral | **Spectral FFT/FNO (`pal::DynamicLib` `cuFFT`/Stockham → `SpectralPlanCache` → `rfft_nd` → `32×32` 절단 → `irfft_nd` 수반)** | `58` | 동적 `cuFFT`/Stockham 로딩 → LRU 32 MiB 슬랩 히트 → `rfft_nd` → 32.25× 복소 절단 → `irfft_nd` 해석 에르미트 VJP | W19 |
| **57** | `ADR-018` Equivariant | **Equivariant `E(3)/SE(3)` (240채널 Irreps + FP32 $Y_l^m$ → 41/729 희소 CG `segmented_tp` → 보존력 이중 역전파)** | `59` | 240채널 Zero-Pad + FP32 $Y_l^m$ → 상수 캐시 41/729 희소 CG `segmented_tp+gSpMM` → 이중 역전파 $F_i=-\partial E/\partial r_i$ | W19 |
| **58** | `ADR-019` Scan | **`TemporalScanOps` 3-모드 디스패치 (Mode 1 Revolve 순차 · Mode 2 `128×64` SSD/DeltaNet/TTT · Mode 3 FP32 `dp_scan`)** | `60` | 단일 `09::RegionId(Scan)` → `alt` Mode 1 Binomial Revolve / Mode 2 Tensor-Core SSD+Blelloch / Mode 3 FP32 `dp_scan` → `PagedStatePool` | W20 |
| **59** | `ADR-019` Sort/3DGS | **공용 `ScanSortOps` (`radix_sort`/`exclusive_scan`/`box_nms`) & 선택 3DGS `DiffTileRaster` 6.4M-키 비닝 → 역순 $O(1)$ VJP** | `61` | 6.4M `u64` 키 비닝(8,160타일) → `DiffTileRaster` 순전파(조기 종료 $T_i<10^{-4}$) → 역순 $O(1)$ FP32 VJP ∥ `box_nms` 재사용 | W20 |
| **60** | `ADR-019` SciAI | **`ImplicitAndOdeAdjoint` 3-모드 (Anderson DEQ IFT `GMRES` · $O(1)$ 역방향 Adjoint ODE · 무-브레이크 $k$-차 PINN)** | `62` | `08::IDiffOracle` → `alt` Anderson DEQ + `06::GMRES` / RK45 + 역방향 Adjoint ODE / 컴파일 `JVP(VJP)` $k$-차 PINN | W20 |
| **61** | `ADR-019` GenAI | **L6 `DiffusionFlowWorkflow` (Rectified Flow-Matching + CFG → `step_conditional` → `HalEventToken` 비동기 `EMA` → ODE 샘플링)** | `63` | `Philox` 노이즈+CFG → `step_conditional` → `par` 다음 배치 컴퓨트 ∥ Stream 1 비동기 `EMA` → `NFE=28` ODE + `19::CKPTM` 저장 | W21 |
| **62** | `ADR-019` DLRM | **DLRM `FusedRaggedEmbedding` (3계층 HBM↔Host↔NVMe 캐시 → Zero-Unpooled 융합 갱신 → Table/Col/Row `AllToAll` 중첩)** | `64` | 393k 래그드 조회 → `alt` HBM(94.2%) / Host(5.3%) / NVMe(0.5%) → 융합 풀링+갱신 → `par` 선형 SSA `AllToAll` ∥ 하단 MLP | W21 |

---

## 3. 기존 레거시 4종 → 62종 원자 시퀀스 승계 맵

| 기존 레거시 파일 (`diagrams/05-sequence/puml/`) | 승계·원자 분해 대상 (`05-sequence` 신규 번호) |
| :--- | :--- |
| `01-parallel-cpu-dispatch.puml` | **`03`** (L0 Parallel CPU 32-Core 2-NUMA, `wake_subset`, 스택 `SyncBarrier`, `DenormalGuard`, THP)로 정밀 승격 |
| `02-realtime-grad-param-inspection.puml` | **`26`** (세션·락프리 서브큐·DMA 오프로드) + **`27`** (MTA·`AllocTagRecord`·N-Shadow SQNR·`Arrow-SoA`)로 2분할 |
| `03-ml-framework-translation.puml` | **`38`** (`.pt2` ZIP-Slip & GGUF 64b mmap) + **`39`** (`IrVersionUpgrader`·`DialectVerifier`·`0/1` 반례) + **`41`** (`DLPack v1.3` 3언어 공유)로 3분할 |
| `04-e2e-precision-control.puml` | **`46`** (`ControlPlaneRuntime`·`ControlTransaction` 프리-스냅샷·승격/롤백) + **`47`** (CAS `CURRENT`) + **`40`–`45`** (4언어 FFI)로 원자 분해 |

---

## 4. 완료된 원자 시퀀스 엔지니어링 상세 (§4.1 ~ §4.3)

### 4.1 Static `CORE_OP_TABLE` 부트스트랩(`OnceLock`) & `synop_plugin_init()` `ArcSwap` RCU 등록 (`01`)
- **다이어그램**: [01-static-core-op-table-bootstrap-and-arcswap-oot-registration.puml](diagrams/05-sequence/puml/01-static-core-op-table-bootstrap-and-arcswap-oot-registration.puml) ([PNG](diagrams/05-sequence/rendered/01-static-core-op-table-bootstrap-and-arcswap-oot-registration.png))
- **무-`.init_array` 부트스트랩 & 콜드-핫 락 분리**: `synop_runtime_init()`(`OnceLock`)이 `.rodata CORE_OP_TABLE`(64×64B, 0B heap)을 명시 참조해 ThinLTO `--gc-sections`에서 whole-archive 핵 없이 고정한다. 동적 OOT 플러그인은 콜드 `ExtOpRegistrationMutex` 내부에서 `OpCode(0..0x7FFF)` 충돌 시 즉시 `Err(OpNameCollision)`으로 거부되고, 정상 OOT 연산(`0x8001`)은 `ArcSwap::swap(Release)`로 게시되며 핫패스 리더들은 무잠금 `Acquire`로 `gen 1` 안전 회수와 동시 실행된다.

### 4.2 `TensorMeta` 뷰 슬라이싱(`BlockAlignmentGuard`) & `O(1)` `Arc` CoW 쓰기 분기 (`02`)
- **다이어그램**: [02-tensor-meta-block-alignment-guard-and-arc-cow-write-fork.puml](diagrams/05-sequence/puml/02-tensor-meta-block-alignment-guard-and-arc-cow-write-fork.puml) ([PNG](diagrams/05-sequence/rendered/02-tensor-meta-block-alignment-guard-and-arc-cow-write-fork.png))
- **블록 경계 보호 & 순수 함수형 CoW**: `01::BlockAlignmentGuard(G1-Q1)`가 비정렬 `Q4_K` 슬라이스(`128 % 256 != 0`)를 즉시 `Err(UnalignedBlockSlice)`로 차단해 암묵적 역양자화 OOM을 봉쇄한다. `cow_clone()`은 `O(1)` `Arc::clone`으로 56 MiB 버퍼를 공유하며, 쓰기 요청 시 `strong_ref == 2`이면 `BufferRole::Activation` 신규 버퍼를 분기 할당하고 `strong_ref == 1`일 때만 제자리 재사용한다.

### 4.3 Parallel CPU 32-Core 2-NUMA 디스패치 (`wake_subset`, 스택 `SyncBarrier`, `DenormalGuard`, THP) (`03`)
- **다이어그램**: [03-parallel-cpu-numa-sync-barrier-dispatch.puml](diagrams/05-sequence/puml/03-parallel-cpu-numa-sync-barrier-dispatch.puml) ([PNG](diagrams/05-sequence/rendered/03-parallel-cpu-numa-sync-barrier-dispatch.png))
- **무-OpenMP 파티션 격리 & Spurious-Wakeup 안전 조인**: 호출자 스택에 0B 힙 `SyncBarrier(remaining=16)`를 배치하고 `CorePartition::Infer` 워커만 `wake_subset`으로 기상(`Inspect`/`Io` 코어 완전 격리)한다. NUMA-0/1 워커는 병렬(`par`)로 `DenormalGuard` RAII 진입 → 로컬 2 MiB THP First-Touch → VLA SIMD 실행 후 `fetch_sub(AcqRel)`을 수행하며, 호출자는 `while remaining.load(Acquire) != 0` 루프로 Spurious Wakeup을 안전하게 차단한다.
