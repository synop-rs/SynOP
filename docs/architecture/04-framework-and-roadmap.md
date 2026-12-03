# 04. Framework Control Plane & Waterfall Implementation Roadmap (`synop-framework`)

> **Status**: Design Frozen (Baseline v1.3 — L6 Sole Ownership of Zero-Pickle Checkpointing, Multi-Dim StepAction, Elastic/Watchdog & Precision Control)
> **Diagrams**: [19-framework-control-and-transactions.puml](diagrams/03-component/puml/19-framework-control-and-transactions.puml) · [20-framework-workflow-plugins.puml](diagrams/03-component/puml/20-framework-workflow-plugins.puml) · [07-framework-orchestration-and-checkpointing.puml](diagrams/02-deployment/puml/07-framework-orchestration-and-checkpointing.puml) · [04-e2e-precision-control.puml](diagrams/05-sequence/puml/04-e2e-precision-control.puml)

## 1. Layer 6: `synop-framework` (상위 워크플로 · Zero-Pickle 체크포인트 · 정밀 제어 평면)

L0~L5가 순수 하드웨어·연산·뉴럴넷·분석·모델·서빙에만 집중할 수 있도록, **학습, 강화학습(RL), `DynamicLossScaler`, 체크포인트 저장·버저닝·N→M 리샤딩·스냅샷·롤백, 탄력 랑데부·워치독, 데이터 파이프라인(`OrderedSequencer`), 분산 오케스트레이션, 포렌식 기반 정밀 제어 정책은 모두 L6 `synop-framework`(`19`·`20`)에서만 추상화·운영**한다(`INV-5` · `ADR-006`). L6의 하위 의존성은 단방향 하향 포트(`I_SRV`, `I_MOD`, `I_INSP`, `I_TR`, `08::SplitVjpBundle`, `05::PinnedStagingRing`/`IDeviceMeshScheduler`, `03::ICollectiveDriver` 링 스냅샷/`reconfigure`, `02::CorePartition::Io`/`IPalSharedMemIpc`)로만 한정되며 L0–L5와 코어 `libsynop` DSO에는 L6 심볼을 0건 유지한다.

### 1.1 제어 평면 · Zero-GIL Rust DCP · 폐루프 트랜잭션 (`19`)

- **`ControlPlaneRuntime` (mTLS / UDS 바이너리 제어 평면 & 세대 재장전 FSM)**:
  - 하나 이상의 `ModelHandle`, `ServingEngineHandle`, `ProbeSession`을 등록하고 **`Observe → Analyze → Decide → Act`** 폐루프 제어 사이클을 실행한다.
  - 평문 무인증 HTTP `WorkerServer` · `popen("py-spy")` · `shared_lock` 비-const 변이를 전면 금지하고, **mTLS 또는 모드 `0600` UDS 바이너리 RPC**로 L0 `03::CollectiveFlightRecord` 링과 L3b `#[repr(C)]`/Arrow 리포트를 수집한다.
  - 덤프와 헬스 상태 영구 고착을 차단하기 위해 **세대 재장전 `(comm_epoch, HealthState)` FSM**을 유지하며, 장애 시 경쟁 패배 스레드 블록 대기 규율과 유한 타임아웃 무-스택 폴백을 갖춘 **1-Shot `AbortHook`**을 실행한다.
- **`CheckpointLifecycleManager` (L6 전속 Zero-GIL Rust DCP & Zero-Pickle 원자 CAS)**:
  - **DCP 2단계 분산 플래닝 & 스위프라인 `ReadItem` N→M 하이퍼큐브 리샤딩**: `05::IDeviceMeshScheduler::local_hypercube_slice`로 $O((S+L)\log(S+L)+\text{overlaps})$ 교차 `ReadItem`을 산출하고, 복원 시 `16::SafetensorsAndMultiFormatIO`의 헤더 오프셋 기반 부분 `pread`/mmap 슬라이스로 읽기 증폭을 소거한다. `DeviceMeshTopology` 좌표 기반 결정론적 $O(K)$ 소유권 할당과 `chunk.nbytes()`/`StorageFormat` 가중치를 사용한다.
  - **Zero-GIL Pure Rust 비동기 업로더 (L1 `PinnedStagingRing` 직결)**: `02::CorePartition::Io` 격리 코어에서 L1 `05::PinnedStagingRing`($K \ge 2$ 슬롯: 컴퓨트 스트림 `HalEventToken` 기록 → DMA 스트림 `wait_event` → 비동기 D2H → 업로드 완료 `release_slot()` 백프레셔)을 직접 소비해 `io_uring`/`pwrite`/클라우드 멀티파트를 수행한다(CPU Gloo 강제 및 영구 사망 자식 프로세스 차단).
  - **Zero-Pickle 불변 버전 디렉터리 + SHA-256 `SynopCheckpointManifestHeader` + 원자 CAS `CURRENT` + 리니지 GC**: 제자리 절단(`overwrite=True`)과 Pickle(`.metadata`/`weights_only=False` RCE)을 영구 금지한다. 불변 `ckpt_v{ver}/shard_{r:05}.safetensors` + **`#[repr(C)] SynopCheckpointManifestHeader`**(SHA-256 · `version_id` · `parent_version_id` · `control_tx_id` · `ShardingSpec`)를 `fsync` 완결한 뒤 단일 원자 `rename`(`CURRENT -> v{ver}`) + 부모 디렉터리 `fsync`로 커밋한다. 최근 $K$ + 이정표 + 활성 리니지 DAG 보호 GC를 집행하며, L4 `IWeightBufferView` + L6 `ParamPath`-키 옵티마이저 `StateSlot` + L6 `LossScaleState`를 단일 버전으로 원자 공존 영속화한다.
- **`ControlTransactionManager` (폐루프 롤백 & UUID `Reconfigure`)**:
  - **`BeginTx → Pre-Action Snapshot (L1 PinnedStagingRing) → Apply PrecisionAction / Reconfigure → Verification Micro-Probe (L3b #[repr(C)] SQNR/EffectiveRank/Loss-NaN) → Atomic Commit (불변 버전 승격) | Instant Rollback (L4 가중치 + L6 StateSlot/LossScaleState 즉시 복원)`** 폐루프를 원자 상태 머신으로 집행한다.
  - 클러스터 토폴로지 변경 시 **세대 UUID `compareSet` 쿼럼 `Reconfigure` 4단계 트랜잭션**(UUID 선점 → 쿼럼 합의 → L0 `ICollectiveDriver::shrink + grow/reconfigure` → 새 `comm_epoch` 전파, 실패 시 직전 검증 버전 롤백)을 오케스트레이션한다.
- **`PrecisionHandleDispatcher` · `PolicyGuardEngine` · `DeterministicAuditLogger`**:
  - **`PrecisionHandleDispatcher`**: `"backbone::blocks.18..31.mlp.*"` 경로 셀렉터로 `SetTrainable`, `SetLrScale`, `SetStorageFormat`(→ `13::PrecisionMapManager::PathPrecisionEntry` 원자 갱신 + `INeuralJit` 재컴파일), `SwapAdapter`(→ `13::AdapterBank` 직교 `ParamTransform`), `AttachGradMask`/`AttachGradProjectOut`/`AttachSteering`(→ `10::ProbeSpec` IR 위빙), `RebalanceCpuPartition`(→ `02::CorePartitionManager`) 액션을 발행한다.
  - **`PolicyGuardEngine`**: L3b `InspectionReport`(파라미터/그래디언트 행렬 Effective Rank 붕괴, Gradient Conflict, Outlier 급증, 양자화 SQNR 하락)를 조건으로 자동 보정 규칙을 집행한다.
  - **`DeterministicAuditLogger`**: L0 `CollectiveFlightRecord`(`peer_rank_valid` + `peer_rank` rank-0 안전)와 트랜잭션 결정 이력을 **Arrow/Parquet**에 불변 기록해 결정론적 `GroupUid` 기반 오프라인 데드락 분석기를 제공한다.

### 1.2 통합 분산 오케스트레이터 · 워크플로 & 탄력 운영 플러그인 (`20`)

- **`DistributedStepOrchestrator` (`DORCH`)**:
  - **통합 선언형 `StepAction` IR + 실행 전 정적 검증기**: GPipe/1F1B/Interleaved/ZeroBubble/ZBV/DualPipeV를 단일 `StepAction`(`Forward`/`BwdInput`/`BwdWeight`/`OverlapFB`/`Unshard`/`Reshard`/`ReduceGrad`/`WaitReduceGrad`/`P2p`/`CheckpointBoundary`) IR로 통합하고 Kahn DAG 사이클 · 송수신 매칭 · rank-parity · `max_outstanding_sends` · `max_active_stages` 정적 검증을 통과시킨다.
  - **`08::SplitVjpBundle` (`I`/`W`) & 복수 스트림 실제 동시 `OverlapFB`**: L1 `DeviceMeshTopology` + L3a SSA IR 정적 메타만으로(동적 실실행 프로브 0회) `05::MultiStreamEventDispatcher` 복수 스트림에 실제 동시 `OverlapFB`를 스케줄하고, 서브모듈 단위 `Unshard`/`Reshard`를 `05` 고정 `ArenaSlotBinding`에서 관리한다. 방향별 서로소 물리 에지 P2P 매칭, `isend` 완료 이벤트 기반 활성화 조기 해제, 1회 `all_reduce(MIN)` 실행 모드 합의를 표준화한다.
  - **비동기 그래디언트 압축 & RAII `UnevenStepBarrier`**: PowerSGD/FP16/BF16 압축을 동기 `.wait()`/`synchronize()` 및 `0/0=NaN` 없이 비동기 커널+에러피드백 버퍼로 하강하고, 불균등 마이크로배치는 `Drop` 시 자동 복원되는 **RAII `UnevenStepBarrier`**로 보호한다.
  - **`StateSlot` 샤드 옵티마이저 · L6 전속 비동기 `DynamicLossScaler` · 단방향 `StepBoundaryMarker`**: 옵티마이저 상태를 `ParamPath` 키 + `05` `ShardingSpec` 분산 `StateSlot`으로 통합해 `19::CheckpointLifecycleManager` N→M 리샤딩에 직결한다. 불변 `LossScaleConfig`로 L3b `11`의 읽기 전용 `non_finite_flag`(`ReduceOp::Max`, `{0, 1}`)을 `skip_flag` 인자로 소비해 **`step_conditional(inv_scale, skip_flag)`**(커널 내 `*skip_flag != 0` & 조건부 `step += 1` 융합, 호스트 동기화 0회)을 실행하며, 스텝 경계는 L6→L3b 단방향 **`StepBoundaryMarker`**로만 푸시한다.
- **확장 가능한 상위 워크플로 플러그인 (`WorkflowPluginRegistry`)**:
  - **`SupervisedTrainWorkflow`**: Pretrain / Fine-tuning / Mixed-Precision + L6 전속 **QAT 옵저버·점진적 Pruning 스케줄링** + `max_jobs >= 1` 역압력 무충돌 $O(1)$ 링 버퍼 **`OrderedSequencer`** & 불변 검증 **`FullDataLoaderOptions`** 데이터 파이프라인(Interop `18` C++ 프런트엔드에서 L6 전속 귀속).
  - **`DistillationWorkflow`**: Teacher → Student 표현·스펙트럼 정렬.
  - **`OptionalRlWorkflowPlugin`**: 다중 `Model`과 L5 `14`/`15` 배치 RDMA 분리 서빙 롤아웃 + `19::CheckpointLifecycleManager` 원자 가중치 동기화를 조합하는 선택 플러그인.
  - **`InterpretabilityWorkflow`**: `12` 단일 패스 N-Shadow SQNR 및 `08::IDiffOracle::linearize_jvp`/`chunk_vmap_vjp` 기반 자동화 탐색·개입 실험.
  - **`ServeGovernanceWorkflow`**: `15::LiveTelemetrySidecar` 신호 기반 라이브 서빙 Multi-LoRA 라우팅·정밀도 거버넌스.
- **신규 표준 탄력·감독 운영 플러그인**:
  - **`ElasticRendezvousPlugin`**: 서버 측 단조 리스 TTL(etcd v3 gRPC Lease / Raft / 경량 Rust TCP 코디네이터), 노드별 하트비트 키(`nodes/{id}/lease`) + 라운드 스냅샷(`rounds/{epoch}`) 분리 $O(1)$ 펜싱 CAS, 매 라운드 `epoch` 부트스트랩 주소 무조건 무효화, `_natural_sort_key` 결정론 랭크 할당 및 7-상태 `WorkerState` FSM.
  - **`WorkerWatchdogPlugin`**: `02::pal::SharedMemIpc` 3-OS 공용 단조 `Instant` 링(L6 내 OS 시스콜 0줄, INV-9), Linux `/proc/<pid>/stat` D-state 감지, 구조화 `ProcessFailure`/`TerminatedBySupervisor` 태깅, **에이전트 비자폭 원칙**(행 워커만 격리 종료 후 생존 에이전트가 `19::CheckpointLifecycleManager` 직전 검증 버전으로 롤백·리랑데부·재시작).
- **영구 금지 스택 (`[REJECT]`)**: Legacy `torch.distributed.rpc` · `RRef` · `DistEngine` 스택, `ZeroRedundancyOptimizer`($O(W)$ 피클 브로드캐스트), 평문 `WorkerServer` + `popen("py-spy")`, `FileTimerServer` 에이전트 `SIGKILL` 자폭, EOL etcd v2, 및 L0–L5로의 학습·체크포인트 역침투를 영구 금지한다.

---

## 2. 전 계층 교차 무결성 감사 결과 (v1.3 Audit — `GATE-01`..`GATE-10`)

| 감사 항목 | 검증 범위 | 판정 및 보장 메커니즘 |
| :--- | :--- | :--- |
| **12-크레이트 Foundation `synop-opschema` DAG & 코어 DSO L6 0-심볼** | Foundation (`01`/`01b`), L0–L6, `translate`, `ffi` | **PASS (`GATE-01`, `GATE-04`)** — `synop-dtype` 의존성 0, `synop-opschema`는 `synop-dtype`만 참조, `synop-tensor` NN 비의존, `C_FFI ..> I_FW` `<<optional feature: framework>> (0 L6 symbols in core libsynop)` 격리 |
| **상위 책임 오염 0 (L6 전속 경계)** | L0–L5 · `17`–`18` vs L6 (`19`–`20`) | **PASS (`INV-5`, `GATE-01`, `GATE-04`)** — 학습 루프, RL, `DynamicLossScaler`, 옵티마이저, 체크포인트 수명주기·롤백, 탄력 랑데부·워치독, QAT/Pruning 스케줄, `OrderedSequencer`는 오직 L6에만 귀속 |
| **순수 C99 ABI · DLPack v1.3 · 양방향 `ExternalDeleterLifecycleGuard`** | `16`–`18` ↔ Python/C++20/JVM | **PASS (`INV-6`, `GATE-04`, `GATE-05`, `GATE-10`)** — `clang -std=c99 -pedantic` 골든 `synop.h`(≤512 PE 오디널), O(1) `synop_ir_emit_op`, 256B `SynopTensorDesc`, 24B `SynopScalar`, DLPack v1.3(`DLPackExchangeAPI` + `DlPackQuantPair`), 양방향 `HalEventToken` `EDEL`, PEP 703/8B `synop.hpp`/Panama `Arena` 핀닝 |
| **프로세서 독립성 & CPU 1급 병렬성** | L0 (`02`–`03`) ↔ L1 (`04`–`05`) | **PASS (`INV-1`, `GATE-03`)** — 이종 멀티 가속기 동시 공존, `CpuDevice` 전용 풀 + `SyncBarrier`/`wake_subset(k)`/`DenormalGuard`/2 MiB THP/128B Apple/SVE·RVV VLA/2D CPU 어텐션, 벤더 SDK·외부 OpenMP 정적 링크 0건 |
| **수치·블록 양자화 SSOT 일관성** | `01`/`01b` ↔ L0–L4 ↔ `16` | **PASS (`INV-8`, `GATE-07`)** — 10속성 순수 정수 `FloatSpec` · `RoundToOdd`/`TiesAway` · 정규 `qNaN(0x7FC0_0000)` · `fp4`/`fp6` `BlockQuantized` 전용 · 5축 정책 SSOT · 대칭 `QuantCodecPair` · `QuantLayoutDescriptor` 논리 `(M,K)` 보존 |
| **JIT vs 내부 분석·개입 무충돌** | L3a (`07`–`09`) ↔ L3b (`10`–`12`) | **PASS (`INV-4`, `GATE-10`)** — `ActiveProbeSignature == 0` 0.0% 바이패스, `PROBE_TRANSPARENT` IR 위빙, `08::RematCostProfile` DIP 순환 0, 단방향 `StepBoundaryMarker` 푸시 전용 |
| **Zero-Pickle · mTLS/UDS · ZIP-Slip 보안 경계** | `16` · `19` · `20` | **PASS (`GATE-09`)** — `.pt2`/체크포인트 Pickle 기본 거부, OS 무관 `/` ZIP-Slip 정규화, `checked_add`/`checked_sub` 슬라이싱, SHA-256 `SynopCheckpointManifestHeader` 원자 CAS `CURRENT`, mTLS/모드 `0600` UDS 제어 평면 |
| **분산 SPMD & 배치 RDMA 수명주기 무결성** | `03` · `05` · `14`–`15` | **PASS (`ADR-012`)** — CuTe `MeshLayout`, 직교 `Placement`+`ShardOrder`, 선형 SSA `(TensorVal, AsyncToken)`, 고정 `ArenaSlotBinding`, 7-역할 `StreamRole`, 부팅 1회 KV 슬랩 MR + `PageLeaseGuard` + `03::IRdmaTransportBackend` `submit_batch` + 피어-격리 `TransportAborted` |
| **AD & 컴파일러 정밀성** | `04` · `08` · `09` · `16` | **PASS (`INV-7`, `GATE-08`)** — 32–48B `DynamicReverseTape`, `SplitVjpBundle` JIT/AOT 동형, Dinic + 무결함 Hirschberg Knapsack($\sum w_i \le C$), Dense Arena `IrModule` + SCC/WAW `PointsToAliasDb`, Pure Rust `SymEngine` `0/1` 반례 스위트 |
| **13-Row OS PAL 격리 & 무-`msvcp140` 패키징 순수성** | `02::pal` · `17` · `12`/`13` 배치도 | **PASS (`INV-9`, `GATE-02`, `GATE-03`, `GATE-06`)** — 13-Row PAL(`+ForkGuard`), PAL 외부 `#[cfg(target_os)]` 0줄, `LoadLibraryExW(SYSTEM32/DLL_LOAD_DIR)`, 무-`msvcp140` `ucrt`/SRWLOCK `cdylib`, `CARGO_CFG_TARGET_*`, `.init_array`/whole-archive 0건 |

---

## 3. 워터폴 구현 마스터 로드맵 (Bottom-Up Phases — Target v1.3)

| Phase | 대상 크레이트 | 핵심 v1.3 구현 범위 |
| :--- | :--- | :--- |
| **Phase 0** | `docs/architecture/` | v1.3 확정 헌법(`9대 불변식 · 17대 ADR`) + 12-크레이트 UML 계층별 PlantUML/PNG(Architecture 4 → Deployment 13 → Component 22 → Object → Sequence → Class) 및 `GATE-01`..`10` CI 스캐폴드 완성 |
| **Phase 1** | Workspace(12 Crates) + `synop-dtype` + **`synop-opschema`** + `synop-hal` | `FloatSpec` 10속성/`RoundToOdd`/`TiesAway`/정규 qNaN/`fp4` `BlockQuantized` 전용 · `define_opset!`/`OpFlags(u64)`/5축 정책 SSOT/`const CORE_OP_TABLE` · **13-Row PAL**(`+Csprng`/`Clock`/`EnvSnapshot`/`CrashDiag`/`HandleTransfer`/`ForkGuard`) · `IHardwareDevice`+선택 역량 서브트레잇(`IVmm`/`IGraphCapture`/`IUma`/`ISymmMem`/`IRdma`/`IRendezvous`) · 1급 `CpuDevice`(`SyncBarrier`/`wake_subset(k)`/`DenormalGuard`/2 MiB THP/128B Apple/SVE·RVV VLA/2D CPU 어텐션, 무-OpenMP) |
| **Phase 2** | `synop-compute` + `synop-tensor` | `MultiOperandGeometryNormalizer`/32b `IntDivider`/`TooHard→SafeCopy`/2D Strip-Packing · `VmmExpandableBacking`/`AutoStreamUseTracker`/`GraphPrivatePoolManager`/`SymmetricSlabPool`/$K\ge 2$ `PinnedStagingRing` · CuTe `MeshLayout`/직교 `Placement`+`ShardOrder`/선형 SSA `(TensorVal, AsyncToken)`/고정 `ArenaSlotBinding`/7-역할 `StreamRole` · 독립 `synop-tensor`(`InlineShapeStrides`(≤5D)/`LayoutFlags(u8)`/`TensorMeta <= 128B`/`QuantLayoutDescriptor`/`ScaledBlas v2`/병렬·비동기 `linalg`/네이티브 `RandomizedSpectralEngine`) |
| **Phase 3** | `synop-nn` + `synop-inspect` | 불변 `PathRegistry`(`AliasGroupId`)/`BlockMaskSpec`+SSA `RegionId`/`ForwardHints` · 32–48B `DynamicReverseTape`/`SplitVjpBundle`(`I`/`W`)/Dinic+무결함 Hirschberg Knapsack+`08::RematCostProfile` DIP/`IDiffOracle`(`linearize_jvp`/`chunk_vmap_vjp`) · Dense Arena `IrModule`/`PointsToAliasDb`/Pure Rust `SymEngine`/무상태 `Arc<GuardProgram>`/7계층 `GuardKey`/`StaticBinaryLauncher<K>`/Standalone `SynopModelContainer` · `ActiveSessionRegistry`/`EventAndHwTelemetryCollector`(청크 TLS/Early HES/`CuspyBuffers`/RCU DWARF)/`IProbeSessionStream`(`I_PSTR`)/`GradTap(PreSync\|PostSync)`/MTA `ReduceOp::Max`/단일 패스 N-Shadow SQNR/버전드 `AnalyzerPluginVTable` |
| **Phase 4** | `synop-model` + `synop-serve` | `NetRegistry`/`WeightBufferBinder`(`AliasGroupId` $O(1)$+$O(K)$)/`StateBank` 3분리 · 4도메인 `PrecisionMapManager`(`PathPrecisionEntry`) · 선언적 `ParamTransform`+직교 `AdapterBank` · `ContinuousBatchScheduler`(CQ/`eventfd` `SeqLayerReady` 0 ms 입장) · `PagedKvBlockTable`(부팅 1회 슬랩 MR/`PageLeaseGuard`/`PagedBlockMaskView`) · `DisaggregatedKvTransferPort`(`03::IRdmaTransportBackend` `submit_batch` + mTLS/HMAC `VerifiedRemoteSlabGrant` + 피어-격리 `TransportAborted`) · `SpeculativeDecodeCoordinator` · `LiveTelemetrySidecar` |
| **Phase 5** | `synop-translate` + `synop-ffi` | `DialectVerifier` · 순수 Rust `IrVersionUpgrader` · `ExportGraphSignature` 6/8 & HOP→`RegionId` · Zero-Pickle `.pt2`/ZIP-Slip/`checked_add`/GGUF v3 64-bit mmap · **DLPack v1.3 (`DLPackExchangeAPI` + `DlPackQuantPair`)** · 순수 C99 골든 `synop.h`(≤512 오디널, 무-`msvcp140` `cdylib`, `Python.h` 0줄, 코어 DSO L6 0-심볼) · O(1) `synop_ir_emit_op` · 256B `SynopTensorDesc`/24B `SynopScalar` · 양방향 `ExternalDeleterLifecycleGuard`(`HalEventToken`) · `cargo xtask codegen --check` · Python(PEP 703 `gil_used=false` + `PythonAstControlFlowRewriter` + `PyBuffer`/`PINNED_IMMUTABLE`)/C++20(8B `-fno-rtti -fno-exceptions` `synop.hpp`)/Java(Panama FFM `Arena` 핀닝) |
| **Phase 6** | `synop-framework` + 동적 가속기 드라이버 | mTLS/UDS `ControlPlaneRuntime`(`(comm_epoch, HealthState)` FSM) · Zero-GIL Rust DCP(`PinnedStagingRing` + `ReadItem` N→M + SHA-256 `SynopCheckpointManifestHeader` 원자 CAS + 리니지 GC) · 폐루프 `ControlTransactionManager`(UUID `Reconfigure` + 롤백) · `DistributedStepOrchestrator`(`StepAction` + `SplitVjpBundle` `OverlapFB` + `DynamicLossScaler`/`step_conditional` + `OrderedSequencer`) · `ElasticRendezvousPlugin` & `WorkerWatchdogPlugin` · `pal::DynamicLib` 런타임 가속기/집단통신 드라이버(CUDA/ROCm/Metal 4.x/Vulkan 1.2+/TPU-PJRT/NPU/NCCL/NIXL) 확장 |
