# 02. Neural Network, JIT & General Introspection Platform (`synop-nn` · `synop-inspect`)

> **Status**: Design Frozen (Baseline v1.3 — Dense Arena Region SSA, Dual-Mode Autograd & Zero-Stall Introspection)
> **Component Diagrams**: [00-master-interfaces.puml](diagrams/03-component/puml/00-master-interfaces.puml) · [07-nn-module-and-path-registry.puml](diagrams/03-component/puml/07-nn-module-and-path-registry.puml) · [08-nn-dual-autograd-and-qat.puml](diagrams/03-component/puml/08-nn-dual-autograd-and-qat.puml) · [09-nn-ssa-ir-jit-aot-compiler.puml](diagrams/03-component/puml/09-nn-ssa-ir-jit-aot-compiler.puml) · [10-inspect-probe-session-and-capture.puml](diagrams/03-component/puml/10-inspect-probe-session-and-capture.puml) · [11-inspect-param-and-grad-analyzers.puml](diagrams/03-component/puml/11-inspect-param-and-grad-analyzers.puml) · [12-inspect-higher-order-quant-and-plugins.puml](diagrams/03-component/puml/12-inspect-higher-order-quant-and-plugins.puml)
> **Behavioral & Class Diagrams**: [10-class-architecture.md](10-class-architecture.md) (Parts 6–7 `106`–`141` Complete: **Full L3a `synop-nn` 36/36장 · 354타입 100% 완결** · Next: Part 8 `142`–`154` L3b `synop-inspect`) · [02-jit-and-probe-weaving.puml](diagrams/07-state-activity/puml/02-jit-and-probe-weaving.puml) · [02-inspect-platform-class.puml](diagrams/06-class/puml/02-inspect-platform-class.puml) · [09-sequence-architecture.md](09-sequence-architecture.md) (Part B `17`–`29`)

L3a(`synop-nn`)와 L3b(`synop-inspect`)는 Foundation `synop-opschema`(`IOpSchemaSpec`)·`synop-dtype`와 L1/L2(`synop-compute`·`synop-tensor`)를 단방향 소비한다. `synop-inspect` → `synop-nn` 단방향 Cargo DAG를 강제하며(`08::RematCostProfile` DIP로 역의존 0건), L3a/L3b 내부에는 학습 루프·옵티마이저·`DynamicLossScaler`·체크포인트/롤백 로직을 0줄 유지하고(`INV-5`), PAL 외부 `#[cfg(target_os)]` 분기 0줄(`INV-9`)을 준수한다.

---

## 1. Layer 3a: `synop-nn` (Path-Addressed Modules · Dual Autograd · SSA IR & JIT/AOT Compiler)

### 1.1 불변 정형 경로 주소 체계 (`PathRegistry`), 통합 모듈 & `ForwardHints` (`07`)

- **2단계 빌드 동결 `PathRegistry` & `AliasGroupId`**:
  - 모든 파라미터·그래디언트·중간 연산 출력은 불변 정형 경로(`ParamPath`: `"blocks.12.attn.q_proj.weight"`, `GradPath`: `"grad::blocks.12.attn.q_proj.weight"`, `NodePath`: `"blocks.12.attn.sdpa.out"`)와 강타입 불변 인덱스 **`PathId(u32)`**(`ParamPathId` / `GradPathId` / `NodePathId`)로 인덱싱된다.
  - 1단계에서 `04`/`09` 공용 `OpMeta::infer_meta`로 `SymDim` 형상을 추론하고, 2단계에서 `PathRegistry`와 `ParamDescriptorTable`을 1회 불변 동결한다(가변 딕셔너리 다중 보유 및 런타임 `__class__` 변이 금지).
  - `ParamDescriptor`는 `path_id`, 정적 가중치 타이잉 **`AliasGroupId: Option<u32>`**($O(1)$ 에일리어스 그래프 동결), `shape: InlineShapeStrides`, `storage_format: StorageFormat`, `master_dtype`, `trainable`, `sharding: ShardingSpecId`를 보유한다.
  - 비학습 런타임 상태(`RoPE`, `AmaxHistory`, `RunningStats`)는 `RuntimeBufferSlotDecl`로 물리 분리해 옵저버·캘리브레이션 버퍼의 가중치 직렬화 오염을 원천 차단한다.
- **통합 연산 프리미티브 (`LinearAndQuantLinear` · FlexAttention · MoE · 범용 도메인 모듈 `ADR-018`/`ADR-019`)**:
  - **`LinearAndQuantLinear`**: `StorageFormat`으로 파라미터화된 단일 구현체로 다중 양자화 모듈 복제를 소거한다. NN 계층에는 타입 캡슐화된 논리 뷰 **`LogicalBlockQuantSpec`**만 노출하고 물리 스위즐(`HardwareSwizzleLayout`)은 `04`/HAL 내부에서 자동 유도한다.
  - **청크 융합 `LinearCrossEntropy` & `DualAxisQuantizeOp`**: $O(B_{\text{chunk}}\cdot V)$ 메모리로 동작하는 청크 융합 `LinearCrossEntropy`(스크래치 재사용·네이티브 `vmap`·`CheckpointBoundary` 직결)와 단일 HBM 패스로 순전파 K-축·역전파 M-축을 동시 산출하는 `DualAxisQuantizeOp`을 1급 제공한다.
  - **`MoeRouterAndExperts`**: `RaggedOffsets(int32)` 기반 `grouped_mm`/`scaled_grouped_mm` 1급 프리미티브와 **호스트/메타 단계 선제 16B 그룹 정렬 검증**(CUDA 디바이스 어설션 컨텍스트 파괴 차단) 및 통합 EP `(Flat|ExpertMajor)` 라우팅 IR 경계를 제공한다.
  - **FlexAttention (`AttentionAndSdpaBlock`)**: 1급 블록 희소 **`BlockMaskSpec`**(Partial/Full KV·Q 분리, 역전파 Q-전치, 결정론적 `dq_write_order`) + **`score_mod`/`mask_mod: Option<RegionId>`** 1급 중첩 SSA Region(클로저 리플렉션 0) + 전 백엔드 단일 자연로그($\ln$) **`AttentionAuxRequest`/`AuxOutput`**(`lse`/`max_scores`) + 디바이스 상주 **`PagedBlockMaskView`**(호스트 `.item()` 동기화 및 밀집 마스크 폭발 0) + `03` 선언형 `KernelCapabilitySpec`을 통합한다.
  - **순수 함수형 `SpikingNeuron` (`LIF` / `ALIF` / `PLIF`)**: 막전위 $V_t$와 시냅스 전류 $I_t$를 `StateSlot`에만 명시 보관해 `self.v` 가변 멤버 변이 및 `reset_net()` 상태 누락 버그를 원천 차단하며, `BitPacked1` 스파이크 출력과 `01::SurrogateKind` 비매끄러운 미분을 직결한다.
  - **선언적 `MessagePassing` / `HeteroConv` & 3D/등변 공간 모듈**: `04::SparseLayout`(`CSR`/`CSC`) 기반 자동 `gSDDMM`+`gSpMM` 융합 및 관계별 그룹화 SGMV를 제공하고, 3D Submanifold SparseConv(`implicit_sparse_gemm`)와 `E(3)/SE(3)` `SegmentedTensorProduct`를 1급 레이어로 노출한다.
  - **`DeformConv2d`/`3d` (`DCNv2–v4`) & `MSDeformAttn` (2D/3D)**: `deform_sample_aggregate` 기반 Zero-`im2col` `NHWC`/`NDHWC` 모듈을 제공하며, `PathRegistry`가 **`offset_proj` · `mask_proj` · `value_proj`**를 독립 경로로 분리 등록해 혼합 정밀도 시 `FP32_COORD_REQUIRED` 연속 좌표 핀닝을 보장한다.
  - **`SpectralConv` (FNO/SFNO · Audio · Hyena) & `FusedRaggedEmbedding` (RecSys/DLRM)**: `06::synop-tensor::fft`(`c64`/`c128`) 기반 주파수 영역 `SpectralConv`와, `04::RaggedLayout` + `05` HBM↔Host↔NVMe 3계층 임베딩 캐시 + Table/Col/Row `AllToAll`에 직결되는 `FusedRaggedEmbedding`(`embedding_bag` + 희소 행 단위 갱신)을 제공한다.
- **불변 값 페이로드 `ForwardHints<'a>` & 5축 수치 안전 정책 SSOT**:
  - `ForwardHints<'a>`는 `node_path_prefix`, `exec_mode`, **`PrecisionScope`**, **`SdpaPolicy`**, **`NodePath` 선언적 `ShardingPlan`**, `checkpoint_boundary`를 순수 불변 값 타입으로 배관한다(TLS `autocast`, 전역 `sdpa_kernel` 스위치, `ParallelStyle` 런타임 훅, 동적 `FSDP<Orig>` 믹스인 전면 금지).
  - 정밀도 승격·강등 규칙은 Foundation `synop-opschema`의 **백엔드 독립 5축 수치 안전 정책 SSOT**(`LowerPrecision` · `ForceFp32` · `AccumulateFp32` · `PromoteWidest` · `DisallowUnsafe`)를 단일 소비한다.

### 1.2 Dual-Mode Autograd, `SplitVjpBundle` & 3단 재계산 (`08`)

- **32–48B 아레나 `DynamicReverseTape` & 버전리스 `SavedTensorPolicy`**:
  - Eager 역전파는 **32–48B 컴팩트 아레나 `TapeNode`**(노드당 내장 `mutex_` 40B·훅 컨테이너 128B 제거)를 사용하며, **`topo_depth: u32` $O(1)$ 가지치기**(도달 불가 타깃 `Option<NodeId>::None` 사전 분리) · **2-패스 `exec_info` 부분 미분** · **무누수 스코프 재진입** · **비재귀 힙 스택 `Drop`** · 소유권 유일성(`Arc::strong_count == 1` / SSA `Move`) Zero-Copy 리프 스틸링 · `disallow_implicit_grad_accumulation` 계약을 강제한다.
  - 가변 뷰 인플레이스 리베이스와 버전 카운터를 제거하고 **버전리스 `NodeId` 참조 · `SymShape`/`StorageFormat` 경량 메타 호이스팅 · `needs_input_grad` 조건부 저장/DCE · `SavedSlot::take()` 1회 소비 · `StateSlot` 분리 · `scatter_slice` 순수 미분 · Option 2(`CastOp`/`QuantOp` 이후 저정밀도 저장)**로 완결한다.
- **Forward-Mode (`JVP`) · 고차 미분 · `IDiffOracle`**:
  - 스코프드 락프리 불변 **`DualTensor`**(`SmallVec<[(DiffLevelId, Tensor); 2]>`, 임의 중첩 **`DiffLevelId(u32)`**)과 Eager/Graph 공용 무상태 `PrimitiveAdjointRegistry`(`AdjointPolicy::{ElementwiseWirtinger, LinearSelf, Custom}` 자동 JVP + 대수적 **`Redistribute` 고차 VJP** `AG↔RS` / `AR↔Id` / `A2A↔A2A`)를 공유한다.
  - **`IDiffOracle`** 제공 포트는 정준 Forward-over-Reverse **`hvp_fn` (`JVP(VJP(f))`)**, 프라이멀 1회 평가 1-Pass SSA 분할 **`linearize_jvp`**, SSA **`VmapBatchDimPass`** 및 `04::StatelessPrngSplitter` `RngKey` 비트 결정성 기반 **`chunk_vmap_vjp`**(11·12 공용)를 제공한다.
- **1급 SSA Split-Backward (`SplitVjpBundle`)**:
  - `VjpGraphTransformer::split_vjp_ir()`은 순전파와 역전파를 **`SplitVjpBundle { fwd_augmented_ir, bwd_input_ir [I: dX], bwd_weight_ir [W: dW], liveness_slots }`** 1급 SSA `IrModuleId` 묶음으로 분할해 ZeroBubble/DualPipeV가 JIT/AOT와 100% 동형 실행되도록 보장한다.
- **비매끄러운 미분 · 온라인 적격성 트레이스 · 희소/변형 수반 · 음함수/ODE/PINN 미분 (`08`, `ADR-018` · `ADR-019`)**:
  - **통합 `NonSmoothDiffEngine` (QAT STE + SNN Surrogate VJP/JVP)**: 기존 `QatSteDifferentiator`(`FakeQuantOp`/`ScaledFp8Op`/`DualAxisQuantizeOp`, FP8 `amax_history`는 `StateSlot` 관리)와 SNN `heaviside_surrogate`(`SurrogateKind`: `ATan`/`FastSigmoid`/`SuperSpike`/`Triangular`/`SteIdentity`/`SteClipped`)의 VJP/JVP를 단일 비매끄러운 미분 엔진으로 통합한다.
  - **`LocalEligibilityTrace` (`e-prop` / `OTTT` / `SLTT`)**: `IDiffOracle`을 통해 컴파일된 $O(1)$-메모리 순전파 적격성 트레이스를 산출해 장시계열 SNN 온라인 학습(`20::BioPlasticityWorkflow`)을 지원한다.
  - **결정론적 희소·변형 수반 미분**: `06::GraphTopology` 불변 `CSR<->CSC` 이중 뷰 기반 결정론적 `gSpMM`/`gSDDMM` 수반, 및 `FiveAxisNumericPolicy` `FP32_COORD_REQUIRED`를 준수하는 **단일 패스 FP32-좌표 Deformable `(dX, dOffset, dMask)` 역전파 + JVP**를 1급 구현한다.
  - **`ImplicitAndOdeAdjoint` (IFT/DEQ · Adjoint ODE · $k$-차 PINN)**: 고정점 음함수 정리(`IFT`/`DEQ` via Anderson/Broyden/CG), $O(1)$-메모리 연속 역시간 수반 ODE(`Neural ODE`/`Flow Matching`), 임의 $k$-차 중첩 `HigherOrderComposer`(`PINN` Laplacian/Biharmonic)를 1급 제공한다.
- **3단 `RematerializationPlanner` + Binomial Revolve `Scan` 재계산 (`08::RematCostProfile` DIP)**:
  - 3단 통합 재계산 솔버: ① 플랫 배열 **Dinic Min-Cut**(`edge ^ 1`, sink 최근접 컷, 집합통신/훅 `MUST_SAVE`, 정규화 `NodePath` 해시 크로스-랭크 합의), ② 선형 공간 **무결함 Hirschberg 0-1 Knapsack**(`right_capacity = C - best_split`, $\sum w_i \le C$ 불변식) + `PipelineActivationLiveness`(`F`~`W`) 및 FSDP2 피크(`05::UnifiedBufferTable`) 통합 Pure Rust DP/MILP(외부 `pulp`/CBC 배제) + 순차 `fused_scan`(SNN/RNN) 전용 **$O(\log T)$ Binomial Revolve `Scan` 재계산**(`08::REMAT`), ③ `04::StatelessPrngSplitter` `(key, counter)` 네이티브 재계산 + `01::QuantCodecPair(encode, decode)` 대칭 저비트 활성화 압축(FP32 스케일).
  - **DIP 순환 차단 (`CA-06`)**: 순수 값 타입 **`08::RematCostProfile`**을 `08::synop-nn::autograd`가 소유하고 `IAutogradEngine::plan_remat(..., Option<&RematCostProfile>)`로 주입받는다. `12::IQuantFeedback::build_remat_cost_profile()`가 단방향(`12 → 08`)으로만 공급하며 `08`의 `12` 역의존은 0건이다.

### 1.3 Dense Arena 중첩 영역 SSA IR & JIT/AOT 컴파일러 (`09`)

- **Dense Arena `IrModule` · `PointsToAliasDb` · `ISsaIrStore` (`I_IR`)**:
  - `CanonicalSsaIrStore`는 Provided 포트 **`ISsaIrStore` (`I_IR`)**를 노출하며, ≤64B/노드 Dense Arena **`IrModule`**(정준 핸들 **`IrModuleId` · `RegionId` · `BlockId` · `NodeId` · `ValueId`**, 1:N 다중 출력, $O(1)$ 희소 `topo_position` 지배 질의, 불변 `ir_schema_version: u32`, `OpFlags(u64)`·`PROBE_TRANSPARENT` 1급 보관, 1급 CooR `Op::MeshCoord -> SymDim`)을 소유한다.
  - 구조적 제어 흐름(`StructuredControlFlowOps`: `Cond`, `While`, `Scan`, `score_mod`/`mask_mod`)을 1급 중첩 `RegionId`로 표현하며, 특히 `Scan`은 **3-모드 `TemporalScanOps`**(`ADR-019`) — ① 순차 `fused_scan`(SNN/RNN + `08::REMAT` Binomial Revolve $O(\log T)$ 재계산), ② `parallel_associative_scan` / Chunkwise `SSD`(Mamba-2 · Gated DeltaNet · RWKV-7 · **TTT**), ③ Log-Semiring `dp_scan`(`CTC` · `RNN-T` 음성 손실) — 으로 일반화한다. `DynamicTracerCapture`와 `DirectIrImporter` 모두 단일 스레드 로컬 불변 컨텍스트 + 스코프 변이 격리 증명으로 수렴한다.
  - `TargetIndependentOptPasses`는 **Tarjan SCC 고정점 `PointsToAliasDb`**(루프 운반 에일리어싱 수렴 + 명시적 **WAW** 검사) · 순수 Rust 분해/패턴 패스 · `03::DeviceCapabilitiesTable` 파라미터화 루프라인 **`BackendCaps`** 비용 모델 · 중립 Host **`ScheduleIR`**(`Alloc`/`Free`/`Reuse`/`Launch`/`EventRecord`/`EventWait`) 단일 패스를 집행한다.
- **인스턴스 스코프 Pure Rust `SymEngine` & Loop-Level IR**:
  - SymPy를 완전 배제한 인스턴스 스코프 **Pure Rust `SymEngine`**(8B 태그드 `SymDim(i64)` = 인라인 `i64` \| `SymExprId(u32)`, 해시-콘싱 아레나, 아핀/GCD 솔버, `IntRange`/`BoolRange`, unbacked `u_k` 반-시간여행 SSA 지배 불변식, 범위 선행 `RuntimeAssert`, 3종 술어 `guard_or_true`/`guard_or_false`/`statically_known_true`, 명시적 `DimPolicy`)이 심볼릭 형상을 전담한다. 특히 GNN 미니배치 정점·간선 수 **`(N_b, E_b)`** 및 멀티스케일 변형 피라미드 공간 해상도 **`(H_l, W_l)`**을 1급 심볼릭 치수로 추적해 재컴파일 폭발을 방지한다.
  - 하향 계층에 인덱스-본체 분리 Loop-Level IR(`IndexExprArena` ↔ `LoopSsaBlock`)과 양방향 `FlexibleLayout` 동결을 적용한다.
- **무상태 `Arc<GuardProgram>` & 7계층 `GuardKey` & Zero-Cost Probe Guarantee**:
  - `SymbolicGuardCache`는 무상태 불변 **`Arc<GuardProgram>`** 평탄 결정 트리 + 호출 스택 **`EvalScratch`** + **`ArcSwap`** 무잠금/Zero-Alloc/Zero-GIL 조회 + 세션 스코프 **`CompileStance`** + 단일 `KernelConstraintPred`를 채택한다.
  - **7계층 결정론적 `blake2b-256` `GuardKey`**: `(1) IrSchemaAndBody`, `(2) InputMetaAndLayout(BufferId overlap)`, `(3) MeshLayout+ShardingSpecId`, `(4) ActiveProbeSignature`, `(5) PrecisionScope+SdpaPolicy+CompileStance`, `(6) Remat+QuantCodecPair`, `(7) TargetArchSpec+BackendCaps` 및 분산 **2단계 크로스-랭크 `all_reduce(MIN)` 만장일치 합의**를 강제한다.
  - `ActiveProbeSignature == 0 (EMPTY)`일 때 `ProbeIrWeaver`를 완전 스킵하고 단일 비트마스크로 **0.0% 프로브 오버헤드**를 보장한다.
- **이중 코드 산출: `StaticBinaryLauncher<K>` & Standalone `SynopModelContainer`**:
  - 공용 **`StaticBinaryLauncher<K>`**(CUBIN/HSACO/SPIR-V/MSL)는 호출 스택 `[u64; MAX_ARGS]` 인자 패킹, 축별 `dim == 0` 가드, `#[repr(C, align(128))]` TMA 정렬, RAII `CUmodule`/W^X 회수 및 `02::IsolatedWorkStealingPool` 단일 프로세스 병렬 컴파일을 강제한다.
  - **In-Memory JIT**: 런타임 `ExecutableProgram` 및 `extern "C"` 네이티브 함수 포인터를 즉시 컴파일·캐싱한다.
  - **1-Stage Standalone AOT `SynopModelContainer`**: GPU-less `TargetArchSpec` 대수, SHA-256 사이드카 매니페스트, 3-상태 `ModelPool`(`Available`/`Held`/`InFlight { event: HalEventToken, stream_gen }`), 쓰기 우선 `RwLock` 이중 가중치 핫스왑, 실패 리스 동기화, Zero-Clone 출력을 갖춘 독립 네이티브 공유 라이브러리(`.dll`/`.so`/`.dylib`)를 방출한다(거대 호스트 런타임 링크 0건, **`SplitVjpBundle` JIT/AOT 100% 동형 지원**).

---

## 2. Layer 3b: `synop-inspect` (Zero-Stall 범용 내부 분석 플랫폼)

중간 파라미터 행렬의 형상/스펙트럼, 그래디언트 행렬과 동역학, 활성화, 고차 미분, 양자화 민감도를 분석·개입하는 모든 도구를 버전드 C-ABI 및 Rust `AnalyzerPlugin` 계약으로 수용하는 개방형 계층이다.

### 2.1 4대 핵심 분석 도메인 & 도메인 특화 포렌식 (`10` · `11` · `12`)

1. **파라미터 행렬 기하학 & 정적 메모리 포렌식 (`11`: `ParamMatrixSpectralAnalyzer` · `ParamDistributionAnalyzer` · `ParamSnapshotDeltaAnalyzer`)**:
   - L2 `ILinalgApi`의 Exact/Randomized SVD를 재사용해 특이값 스펙트럼, Effective/Stable Rank, Condition Number, 행/열 노름 분포, 직교성 오차($\|W^T W - I\|$), 희소성, Heavy-Tail ESD/Marchenko-Pastur 이탈도, 스냅샷 간 $\Delta W$ 랭크·서브스페이스 회전각을 산출한다.
   - **1급 `(PathId, BufferRole)` 정적 할당 태깅 & 값-기반 `(AllocationId, Generation)` 세대 토큰**으로 유한 링 메모리·페이지 단편화·카테고리별 피크/수명 타임라인을 귀속한다(통합 9-variant `BufferRole`: `Param` · `ShardedParam` · `UnshardedSlot` · `Grad` · `Activation` · `StateSlot` · `CommStaging` · `OptState` · `Temp`).
2. **그래디언트 행렬 & 동역학 (`11`: `GradMatrixSpectralAnalyzer` · `GradScaleAndSnrAnalyzer` · `GradConflictAnalyzer`)**:
   - **`GradTap { path, stage: PreSync | PostSync }`**: 리프 `GradPath` SSA 싱크에서 로컬(`PreSync`)과 `05` AllReduce/ReduceScatter 직후(`PostSync`)를 엄격 분리해 순서 역전을 차단하며, `10::OnlineReduceDispatcher` HBM 인-플레이스 퓨전 축약 직후 원시 $\nabla_W L$을 즉시 해제한다.
   - **컴파일 타임 `BarrierReduce` SSA 조인**(동적 테이프: `GraphTaskId`별 락프리 원자 카운터)으로 다중 레이어/손실 그래디언트 충돌 행렬을 산출하고, `08::IDiffOracle::chunk_vmap_vjp`로 원시 텐서 잔류 없는 샘플별 SNR/스펙트럼을 계산한다.
   - **전 정밀도(`f16`/`bf16`/`fp8`/`fp32`/`f64`) 다중 텐서 단일 런치(MTA) 융합 비유한/노름 커널**: 1-bit `NaN`/`Inf` 비트마스크 + 스텝 말미 1회 비동기 D2H + `PathRegistry` 정적 기원 귀속 + **CPU 스레드 로컬 불리언 OR** + **분산 `ReduceOp::Max` (`{0, 1}` 불변식)**을 수행한다. 산출물 `MtaGradScanOutput::non_finite_flag`는 **100% 순수 읽기 전용 진단 출력**이며, L6 `20::DistributedStepOrchestrator`의 `DynamicLossScaler`만 이를 소비한다(`INV-5`).
3. **고차 미분 기하 (`12`: `JacobianSpectrumProbe` · `HessianSharpnessProbe` · `FisherApproximationProbe`)**:
   - `08::IDiffOracle` 컴파일드 SSA 기반 행렬-프리(Matrix-Free) 2차 미분을 수행한다: `linearize_jvp` 1회 프라이멀 재사용 교대 Power Iter/Block Lanczos(Jacobian 스펙트럼), 퓨전 `hvp_fn(v)` Lanczos Top-$k$(Hessian Sharpness), **`chunk_vmap_vjp` → `10::IProbeSessionStream` (`I_PSTR`)** 즉시 인-HBM 대각/K-FAC 온라인 축약(원시 샘플별 그래디언트 잔류 0B).
4. **활성화 & 양자화 포렌식 · 플러그인 호스트 (`12`: `ActivationDistributionProbe` · `RepresentationSimilarityProbe` · `QuantSensitivityForensics` · `AnalyzerPluginTraitHost` · `CompositeProbeDeduplicator`)**:
   - 모듈·가중치 저장소와 완전 분리된 **온-디바이스 단일 패스 Welford(Mean/Var/Kurtosis) · GPU 히스토그램/KL/근사 분위수 · 0-채널 가드 이상치 · 입출력 채널 이퀄라이제이션** 커널을 실행한다.
   - **단일 패스 IR 위빙 오차 전파 차단 N-Shadow 계층별 SQNR**(FP32 누적 + $\varepsilon$-가드, $O(1)$ 메모리, 잔차·SwiGLU·MoE 전수 지원)을 측정하고 기계 소비 가능 **`IQuantFeedback`**으로 L4 `13::PrecisionMapManager` 혼합 정밀도 권고안과 L3a **`08::RematCostProfile`**(단방향 DIP 파레토 비용 행렬)을 동시 공급한다.
   - `CompositeProbeDeduplicator`는 **`_field_union`** 단일 구독 필드 합집합 멀티플렉싱으로 동일 `NodePath`의 다중 플러그인 요청을 1회 HBM 읽기·1회 IR 위빙으로 팬아웃하며, `AnalyzerPluginTraitHost`는 `abi_version` 헤더 포함 **버전드 `#[repr(C)] AnalyzerPluginVTable`**만 개방한다(L3b의 L6 옵티마이저/스케일러 스파이 금지).
5. **SNN · GNN · Deformable 도메인 포렌식 (`10`–`12`, `ADR-018`)**:
   - **SNN 포렌식**: 발화율 희소성(firing-rate sparsity), 사멸/과활성 뉴런 비율(dead/hyperactive neuron ratio), 막전위 포화도(membrane saturation), 발화 간격(ISI) 분포를 `I_PSTR` 온라인 축약으로 계측한다.
   - **GNN 포렌식**: Dirichlet Energy 기반 Over-Smoothing 지수, `08::IDiffOracle` 노드-대-노드 Jacobian 기반 Over-Squashing 지수, 고차수 허브 그래디언트 지배도(hub grad dominance)를 산출한다.
   - **Deformable 포렌식**: 화면 외(OOB) 샘플링 비율, 오프셋 붕괴 엔트로피(offset collapse entropy), `08::IDiffOracle` 유효 수용장(ERF) 공간 Jacobian 맵을 산출하며, 위 3종 도메인 포렌식 지표는 L6 `19::PolicyGuardEngine`의 자동 보정 트리거 입력으로 공급된다.

### 2.2 세션 관리, 개입, 하드웨어 텔레메트리 & OOM-Safe 바이너리 캡처 (`10`)

- **`ActiveSessionRegistry` · `IProbeSessionStream` (`I_PSTR`) · 단방향 `StepBoundaryMarker`**:
  - 단일 원자 글로벌+TLS 통합 **`ActiveSessionRegistry`**와 **`ActiveProbeSignature(u64)`**로 JIT/AOT 동형 IR 위빙(`PROBE_TRANSPARENT` 보존, `nn.Module`/Autograd `Node` 훅 컨테이너 0B) 및 동적 테이프 완전 조립 직후 1회 `node_creation_hook`을 집행한다.
  - `10`은 정식 제공 포트 **`IProbeSessionStream` (`I_PSTR`)**을 노출해 `11`·`12`의 온라인 축약·오프로드·이벤트 수집·`_field_union` 플랜 병합을 단일 계약으로 결합하며, L6→L3b 경계 통지는 단방향 **`StepBoundaryMarker`** 푸시만 허용한다(`INV-5`).
- **1급 개입 (`InterventionSpec`) & 6-상태 `SampledWindowGate` FSM**:
  - `Patch`, `Steer`, `Clamp`, `GradMask`, `GradProjectOut` 개입은 `ProbePlanCompiler`가 SSA IR 노드로 직조해 컴파일/Eager 동일 시맨틱과 `vmap`/고차 미분 합성을 보장한다.
  - `SampledWindowGate`는 `Wait → Warmup → Record → RecordAndSave` + `DeviceStopped`(장치 장애 흡수) + `PendingFinalize`(지연 완료) **6-상태 스케줄 FSM**으로 동작한다.
- **이중 비동기 수집 경로 분리 (`AsyncOffloadRingBridge` vs `EventAndHwTelemetryCollector`)**:
  - **`AsyncOffloadRingBridge` (`OFFL`)**: GPU↔Host 텐서 DMA 오프로드 전담 — 전용 DMA 스트림 + 컴퓨트 스트림 사전 할당 + 2-노드(`offload`/`reload`+`wait`) 파이프라이닝 + 단조 64-bit **`TransferTicketId(u64)`** + RAII `StreamGuard` + 고정 바이트 상한 Pinned Ring(`Drop-on-Full Zero-Stall`) + 학습용 **$K$-in-flight HBM/PCIe 슬라이딩 윈도**.
  - **`EventAndHwTelemetryCollector` (`EVT_COL`)**: ① 유한 예산(`Drop-on-Full` + `dropped_count`) **락-프리 청크 TLS `ThreadLocalSubqueue`**(`AppendOnlyList` + 512-ID **`EventBlock`** 배치 예약 + 16B 세대 검증 `SubQueueThreadCache`), ② **GIL-Free 영속 하드웨어 구독(Early HES)**(최소 diff 비트마스크 토글, 실행 중 `cuptiFinalize` 0회) + 유한 LIFO **`CuspyBuffers`** 풀 + 비강제 `SYNCHRONIZATION` 워터마크 + **`HostLock → DeviceLock → FreeQueue`** 단방향 락 순서, ③ 선택적 비동기 **RCU `ArcSwap<UnwindTable>` DWARF 언와인더**(값 복사 `Unwinder`·`MAX_FRAMES`·경계 검증 FDE·인프로세스 `FastSymbolizer` on `CorePartition::Inspect`).
- **네이티브 바이너리 결과 계약 (`NativeBinaryReportAssembler`)**:
  - JSON 직렬화·6단 후처리 복사·Pickle 없이 **SoA 컬럼형 직송** + **`#[repr(C)] SynopCaptureChunkHeader`** + `#[repr(C)]` / `Arrow C Data Interface` / `TensorDescriptor` Zero-Copy 뷰 및 선택적 64-bit 청킹 스트리밍 Perfetto(`.pftrace.gz`, `InternedData`)를 Rust·C/C++·Java·Python에 노출한다.
