# 네이티브 CUTLASS 3.x 엔진(CuTe + PVT/EVT) 및 SubCubic-LLM (`arXiv:2612.40290`)

:::tldr
- **목적** | 외부 서드파티 크레이트 없이 순수 Rust로 구축한 CUTLASS 3.x 선형대수 엔진(`CuteLayout` + `SwizzleAtom` + `TiledMmaAtom` + `MainloopSchedule` + 조립형 PVT/EVT 방문자 트리 + NVRTC CUDA PTX)과, 이를 기반으로 L1 연산·L1.5 텐서 병렬·L5 순수 추론 서빙을 관통하는 **SubCubic-LLM**(`arXiv:2612.40290`) Strassen–Winograd 실행 스택을 설명합니다.
- **4대 알고리즘·시스템 기둥** | (1) 정확한 8-입력합 / 7-부분곱 / 7-출력합 Strassen–Winograd 대수(Level 1 이론 FLOP 비율 $7/8 = 0.875$, Level 2 $49/64 = 0.765625$)와 이상치 균형 BF16/FP8/FP4 순열 및 BF16 출력 보존; (2) $\mathcal{K}_1 + 6\times\mathcal{K}_4$ EVT 커널 퓨전 및 열-인터리브(column-interleaved) SwiGLU; (3) `SwOutputDependencyGraph` 인접 타일 인터리빙(최대 유휴 웨이브 $2 \to \le 1$) 및 중첩 TP `AllReduce`(`SubCubicCommQueue`); (4) `PrecomputedWeightInputSums`($I^W$), 4-상태 `SubCubicKvIwState` KV↔$I^W$ FSM, 이진 분할(Dyadic) 퇴거 순서, 루프라인 Decode Cubic Cut-Off 및 루프 모델 가중치 재사용 상각.
- **엄격한 경계 및 7-언어 패리티** | 코어 크레이트 `ZERO_EXT`(외부 Rust 크레이트 0개), L1.5/L5/공개 Rust API `#![forbid(unsafe_code)]`, `synop-serve` 내 Layer 6 임포트 0건(`INV-5`), 그리고 **6개 순수 C99 FFI 심볼**과 **2개 고정 레이아웃 POD**(`SynopSubCubicConfig` 40B, `SynopSubCubicPlanResult` 32B)를 통해 **7개 호스트 언어** 전면 네이티브 패리티를 제공합니다.
:::

---

## 1. 전 계층 아키텍처 (`L1` → `L1.5` → `L5` → 외부 `SynOP-Serve`)

SynOP은 CUTLASS 3.x 레이아웃·에필로그 대수와 SubCubic-LLM 실행 스택을 3개의 비순환 코어 크레이트와 순수 C99 ABI 경계에 배치하며, 모델 특화 서빙 루프는 `INV-5` 규약에 따라 외부 `SynOP-Serve`에 완전 분리합니다.

```mermaid
flowchart TD
    subgraph L1["L1 synop-compute (네이티브 CUTLASS 3.x 엔진 및 SubCubic 대수)"]
        CUTE["cute.rs: CuteLayout | SwizzleAtom | TiledMmaAtom | MainloopSchedule | quadrant_views_2x2"]:::teal
        EVT["evt.rs: PrologueVisitor (PVT) | EpilogueNode (EVT) | EvtPlan | evt_matmul"]:::teal
        SW["subcubic.rs: SubCubicPlan | SubCubicPermutationPlan | PrecomputedWeightInputSums | subcubic_matmul | subcubic_matmul_swiglu_fused"]:::copper
        CU["kernels/shaders/subcubic_sw.cu: K1 입력합 | W 입력합 | K4 출력합+SwiGLU | EVT 타일 GEMM (NVRTC PTX)"]:::slate
        CUTE --> EVT
        EVT --> SW
        SW --> CU
    end

    subgraph L15["L1.5 synop-dist (TP 통신-연산 중첩)"]
        DEP["SwOutputDependencyGraph: 7개 부분곱 M0..M6 -> 4개 사분면 C00..C11"]:::teal
        INTL["SubCubicTileInterleaver: 인접 타일 웨이브 인터리빙 (최대 유휴 웨이브 <= 1)"]:::teal
        COMMQ["SubCubicCommQueue & subcubic_tp_allreduce_overlapped: CommWarpDescriptor -> NcclCollectiveBackend"]:::copper
        DEP --> INTL
        INTL --> COMMQ
    end

    subgraph L5["L5 synop-serve (순수 추론 KV <-> Iw 공동 관리, INV-5 무학습)"]
        FSM["SubCubicWeightKvController: 4-상태 SubCubicKvIwState FSM + PagedKvPool 연동"]:::copper
        DYAD["dyadic_eviction_order: BFS 중점 계층 그룹 퇴거 및 역-이진 복원"]:::teal
        ROOF["SubCubicRooflineParams: Ada / H100 / B200 리지 포인트 & Decode Cubic Cut-Off"]:::slate
        DYAD --> FSM
        ROOF --> FSM
    end

    subgraph ABI["Interop (synop-ffi, 순수 C99 심볼 6개, 고정 레이아웃 POD 2개)"]
        FFI["synop_cute_swizzle_offset | synop_evt_matmul | synop_subcubic_select_plan | synop_subcubic_matmul | synop_subcubic_matmul_swiglu_fused | synop_subcubic_dyadic_eviction_order"]:::safe
    end

    subgraph EXT["외부 SynOP-Serve (INV-5 단방향 경계)"]
        SERVE["외부 LLM / Looped / Mobius 엔진 (L1/L1.5/L5 공개 API 전용 소비)"]:::warn
    end

    SW --> DEP
    SW --> FSM
    COMMQ --> FFI
    FSM --> FFI
    FSM -.->|"INV-5 공개 API 전용"| SERVE
```

---

## 2. 네이티브 CUTLASS 3.x 3대 기둥 엔진 (`cute.rs`, `evt.rs`, `subcubic_sw.cu`)

**NVIDIA CUTLASS 3.x**(CuTe 레이아웃 대수 및 Chen et al., ASPLOS '24 Epilogue Visitor Tree)에서 영감을 받아, SynOP은 임기응변식 스트라이드 계산과 하드코딩된 GEMM 후처리를 `crates/synop-compute/src/` 내 세 개의 직교 프리미티브로 통합하였습니다.

### 2.1 CuTe 레이아웃 대수, 뱅크 충돌 없는 스위즐 및 집단 메인루프 (`cute.rs`)

- **`CuteLayout`**: 계층적 텐서 매핑을 `(shape, stride)` 쌍으로 표현하고 `coord_to_offset`, `linear_to_coord`, `linear_to_offset`, `coalesce`(연속 모드 병합), `complement`(직교 보완 레이아웃 생성), `composition`($A \circ B$), `logical_divide`(계층적 타일링)를 제공합니다.
- **`quadrant_views_2x2` 및 `CuteQuadrantSlice` (`QuadrantId::{Q00, Q01, Q10, Q11}`)**: 임의의 밀집 행렬 `[rows, cols]`에 대해 제로-카피 $2\times 2$ 사분면 논리 뷰를 구성하며, 홀수 차원 패딩 필요 여부(`needs_padding()`)를 물리 복사 없이 추적합니다.
- **`SwizzleAtom(B, M, S)`**: 공유 메모리(SMEM) 뱅크 충돌을 제거하는 정확한 비트-XOR 스위즐을 계산합니다.
  $$\mathrm{Swizzle}(B, M, S)(x) = x \oplus \left(\left(\frac{x}{2^{M+S}} \bmod 2^B\right) \cdot 2^M\right)$$
  $S \ge B$ 제약을 검증하여 정확한 **대합(involution)**($\mathrm{Swizzle}(\mathrm{Swizzle}(x)) = x$)을 보장하므로, 역테이블 없이 쓰기와 읽기가 대칭적으로 상쇄됩니다. 기본 프리셋으로 `smem_bank_conflict_free_f16()`(`<3,3,3>`), `smem_bank_conflict_free_fp8()`(`<3,4,3>`), `smem_bank_conflict_free_f32()`(`<3,2,3>`)를 제공합니다.
- **`TiledMmaAtom` 및 `MainloopSchedule`**: Layer 0 `GpuArchProfile`을 하드웨어 세대별 Tensor Core MMA 원자와 집단 메인루프 파이프라인에 매핑합니다.

| 타깃 아키텍처 | `TiledMmaAtom` (`tile_mnk`) | `MainloopSchedule` |
| :--- | :--- | :--- |
| **Ampere (`SM80`)** | `Sm80Mma16x8x16F16` `(16, 8, 16)` | `MultiStageCpAsync { stages }` |
| **Ada Lovelace (`SM89`)** | `Sm89Fp8Mma16x8x32` `(16, 8, 32)` | `MultiStageCpAsync { stages }` |
| **Hopper (`SM90`)** | `Sm90Wgmma64x128x16` `(64, 128, 16)` | `WarpSpecializedTmaWgmma { producer_warps, consumer_warps, comm_warps }` |
| **Blackwell DC (`SM100`)** | `Sm100Tcgen05Mma128x256` `(128, 256, 32)` | `Tcgen05Tmem { comm_warps }` |
| **Blackwell WS (`SM120`)** | `Sm120BlockScaledFp4Mma` `(16, 8, 64)` | `BlockScaledMma { comm_warps }` |
| **Parallel CPU** | `CpuAvx2Fma8x8` `(8, 8, 1)` | `CpuTiled { tile_m, tile_n, tile_k }` |

### 2.2 조립형 PVT / EVT 방문자 트리 (`evt.rs`)

`evt.rs`는 깊이 상한(`MAX_EVT_DEPTH = 32`)을 검증하는 방문자 DAG를 통해 입력 전처리(Prologue Visitor Tree)와 누산기 후처리(Epilogue Visitor Tree)를 단일 GEMM 패스에 융합하며, 제거된 중간 HBM 왕복 횟수를 `EvtPlan::eliminated_hbm_roundtrips()`로 정량화합니다.

- **`PrologueVisitor` (PVT)**: `Identity`, `RowColPermute { row_perm, col_perm }`, `ScaleAndBias { scale, bias }`, `DequantFp8E4m3ToBf16 { scale }`, `SubCubicInputSumPrep { linear_weights: [i8; 4] }`.
- **`EpilogueNode` (EVT)**: `AccumLoad`, `AuxLoad { slot }`, `RowBiasBroadcast { slot }`, `ScalarConst(f32)`, `Add`, `Sub`, `Mul`, `LinearComb { alpha, beta, left, right }`, `Relu`, `Gelu`, `Silu`, `SwiGluInterleaved`, `QuantizeFp8E4m3 { inv_scale, inner }`, `RoundBf16`.
- **`EvtPlan` 및 `evt_matmul`**: 트리 깊이, 보조 슬롯 범위, `SwiGluInterleaved`의 짝수 열 불변식을 사전 검증하고, 인라인 CUDA 식(`emit_cuda_epilogue_expr`)을 생성하며 CPU와 CUDA NVRTC(`synop_evt_tiled_gemm_f32`) 간 동일한 수치 결과를 산출합니다.

### 2.3 NVRTC CUDA PTX 셰이더 스위트 (`kernels/shaders/subcubic_sw.cu`)

정적 벤더 SDK 링크 없이(`GATE-03`) `kernels/subcubic_cuda.rs`가 런타임 NVRTC로 컴파일하는 4종의 `extern "C" __global__` 커널을 제공합니다.
1. `synop_subcubic_k1_input_sums_f32`: 단일 패스 입력 사분면 + Winograd $S_0 \dots S_3$ + 선택적 행/K 순열 + BF16/FP8/FP4 양자화.
2. `synop_subcubic_w_input_sums_f32`: `PrecomputedWeightInputSums`를 위한 단일 패스 가중치 사분면 + $T_0 \dots T_3$ 사전 계산.
3. `synop_subcubic_k4_output_combine_evt_f32`: 7개 Winograd 출력합 $U_1 \dots U_7 \to C_{00} \dots C_{11}$과 CuTe `SwizzleAtom` SMEM 스테이징, ReLU/GeLU/SiLU, BF16 반올림, 레지스터 수준 `SwiGluInterleaved` 퓨전.
4. `synop_evt_tiled_gemm_f32`: `16×16` `Swizzle<2,2,2>` SMEM 타일 GEMM + 바이어스/잔차/활성화 + 워프 셔플(`__shfl_xor_sync`) `SwiGluInterleaved` + BF16/FP8 출력 양자화.

---

## 3. SubCubic-LLM 4대 기둥 (`arXiv:2612.40290`)

### 3.1 기둥 1: 정확한 Strassen–Winograd 대수 및 저정밀 오차 제어 (`subcubic.rs`)

표준 삼차 GEMM($A \in \mathbb{R}^{M \times K}$, $B \in \mathbb{R}^{K \times N}$)은 절반 크기 부분 행렬곱 8회를 필요로 합니다. `quadrant_views_2x2`로 $A, B, C$를 $2\times 2$ 분할하면 **Winograd 15-덧셈 변형**(Winograd 1971; Strassen 1969 기반)은 **8회 입력합, 7회 부분 GEMM, 7회 출력합**으로 정확한 $C = AB$를 계산합니다.

$$
\begin{aligned}
S_0 &= A_{10} + A_{11}, & S_1 &= S_0 - A_{00}, & S_2 &= A_{00} - A_{10}, & S_3 &= A_{01} - S_1 \\
T_0 &= B_{01} - B_{00}, & T_1 &= B_{11} - T_0, & T_2 &= B_{11} - B_{01}, & T_3 &= B_{10} - T_1
\end{aligned}
$$

$$
\begin{aligned}
M_0 &= A_{00} B_{00}, & M_1 &= A_{01} B_{10}, & M_2 &= S_0 T_0, & M_3 &= S_1 T_1, \\
M_4 &= S_2 T_2, & M_5 &= S_3 B_{11}, & M_6 &= A_{11} T_3
\end{aligned}
$$

$$
\begin{aligned}
U_1 &= M_0 + M_3, & U_2 &= U_1 + M_4, & U_3 &= U_1 + M_2, \\
C_{00} &= M_0 + M_1, & C_{01} &= U_3 + M_5, & C_{10} &= U_2 + M_6, & C_{11} &= U_2 + M_2
\end{aligned}
$$

- **이론 FLOP 절감**: 1단계 재귀(`SubCubicRecursion::SwLevel1`, 부분 GEMM 7회)는 이론 곱셈-덧셈 FLOP을 $7/8 = 0.875$배(12.5% 절감)로, 2단계 재귀(`SubCubicRecursion::SwLevel2`, 부분 GEMM 49회)는 $(7/8)^2 = 49/64 = 0.765625$배(23.4375% 절감)로 낮춥니다.
- **이상치 균형 순열 (`SubCubicPermutationPlan`)**: LLM 활성화의 거대 이상치(outlier) 채널이 동일 사분면 차분($S_i, T_i$)에 편중되면 BF16/FP8/FP4에서 동적 범위가 팽창해 수치 오차가 급증합니다. `SubCubicPermutationPlan::build_balanced`는 행·$K$·열별 에너지($\max |x| + \mathrm{RMS}$)를 측정하여 고에너지 인덱스를 대향 사분면에 균형 페어링함으로써 대수적 항등식 $C = P_r^\top (P_r A P_k^\top)(P_k B P_c^\top) P_c$를 유지하면서 저정밀 오차를 억제합니다.
- **BF16 출력 보존 (`SubCubicPrecisionMode`)**: `Fp8E4m3Bf16Out`과 `Fp4E2m1Bf16Out`(`preserves_bf16_output() == true`)은 입력합만 저비트 양자화해 부분 GEMM을 가속하고, 7개 출력합 재결합($U_1 \dots U_7 \to C_{ij}$)은 FP32 누산 후 **BF16**으로 반올림하여 이중 양자화 붕괴를 차단합니다.

### 3.2 기둥 2: $\mathcal{K}_1 + 6\times\mathcal{K}_4$ 커널 퓨전 및 열-인터리브 SwiGLU (`subcubic.rs` + `evt.rs`)

입력합 8회 + 부분 GEMM 7회 + 출력합 7회를 22개 개별 커널로 실행하면 HBM 대역폭이 포화됩니다. SubCubic-LLM은 SW-Level 1에서 **`1 × K1 + 6 × K4`**(SW-Level 2에서는 **`8 × K1 + 48 × K4`**)로 스케줄을 압축하며, `SubCubicPlan::{k1_count, k4_count}`로 정확한 커널 수를 보고합니다.
- **$\mathcal{K}_1$ (입력합 퓨전)**: 단일 패스로 $A_{00}, A_{01}, A_{11}$과 $S_0 \dots S_3$를 동시 생성합니다(추론 시 $T_0 \dots T_3$는 `PrecomputedWeightInputSums`에서 재사용).
- **$6 \times \mathcal{K}_4$ (EVT 출력합 퓨전)**: Winograd 출력 가감산을 `EpilogueNode` 누산기 에필로그에 직접 융합하여 중간 $M_i$ HBM 쓰기를 제거합니다.
- **열-인터리브 SwiGLU (`pack_swiglu_interleaved_weights` + `subcubic_matmul_swiglu_fused`)**: $W_{\text{up}}, W_{\text{gate}} \in \mathbb{R}^{K \times D_{\text{ff}}}$를 인접 열 쌍 `[2j, 2j+1]`이 `(up_j, gate_j)`를 이루는 단일 행렬 $W_{\text{interleaved}} \in \mathbb{R}^{K \times 2D_{\text{ff}}}$로 패킹하고, 쌍 보존 순열(`build_balanced_swiglu_pairs`)과 `SwiGluInterleaved` EVT 에필로그(CUDA 워프 셔플 `__shfl_xor_sync`)로 `[M, 2*D_ff]` 중간 텐서 없이 $\mathrm{SiLU}(\text{gate}_j) \cdot \text{up}_j$를 직접 출력합니다.

### 3.3 기둥 3: 출력 의존성 그래프, 타일 인터리빙 및 TP `AllReduce` 중첩 (`synop-dist::subcubic_comm`)

텐서 병렬(TP)에서 7개 부분곱 $M_0 \dots M_6$가 모두 끝날 때까지 기다린 뒤 `AllReduce`를 시작하면 통신이 연산 뒤에 직렬화됩니다. `crates/synop-dist/src/subcubic_comm.rs`는 사분면별 정확한 완료 의존성을 추적합니다.

| 출력 사분면 | 필수 부분곱 (`SwOutputDependencyGraph`) | 조기 방출 시점 |
| :--- | :--- | :--- |
| **`C00`** | `{M0, M1}` | 부분곱 2개 완료 즉시 방출 |
| **`C01`** | `{M0, M2, M3, M5}` | `M5` 완료 즉시 방출 |
| **`C11`** | `{M0, M2, M3, M4}` | `M4` 완료 즉시 방출 |
| **`C10`** | `{M0, M2, M3, M4, M6}` | `M6` 완료 즉시 방출 |

- **`SubCubicTileInterleaver`**: 단순 단일 타일 스케줄(`build_naive_schedule`)은 사분면 방출 사이에 최대 **2 웨이브의 연속 통신 유휴 구간**을 발생시킵니다. `build_interleaved_schedule`는 인접 두 타일 `(t-1, t)`을 `(t-1, M1)->C00, (t, M0), (t-1, M5)->C01, (t, M3), (t-1, M4)->C11, (t, M2), (t-1, M6)->C10` 7-웨이브 케이던스로 교차 실행하여 최대 유휴 간격을 **`<= 1` 웨이브**로 축소하면서도 동시 활성 타일을 최대 2개로 제한합니다(`TileInterleaveStats`).
- **`SubCubicCommQueue` 및 `subcubic_tp_allreduce_overlapped`**: 완료된 사분면을 유한 `CommWarpDescriptor` 큐에 적재하고 `NcclCollectiveBackend`로 사분면 단위 비동기 `AllReduce`를 중첩 발행하며, `CommOverlapTelemetry`로 중첩률을 계측합니다.

### 3.4 기둥 4: 가중치 입력합 캐싱, 4-상태 KV↔$I^W$ FSM, 이진 퇴거 및 Decode Cut-Off (`synop-serve::exec::subcubic_kv`)

고정 추론 가중치에서는 `PrecomputedWeightInputSums`($I^W = \{B_{00}, B_{10}, B_{11}, T_0, T_1, T_2, T_3\}$)를 사전 계산해 런타임 가중치 덧셈을 제거할 수 있지만, 동적 서빙 환경에서는 GPU HBM을 KV 캐시 페이지($K_t$, `PagedKvPool`)와 $I^W$ 계층 그룹($T_G$ 계층 묶음)이 탄력적으로 공유해야 합니다. `SubCubicWeightKvController`는 히스테리시스와 엄격한 바이트 보존 법칙을 지키는 **4-상태 동적 메모리 FSM**을 구현합니다(`#![forbid(unsafe_code)]`, Layer 6 임포트 0건).

```mermaid
stateDiagram-v2
    direction LR
    state "LowKtFullIw (전체 Iw GPU 상주 | GPU-Cached SubCubic 실행)" as LowKtFullIw
    state "HighKtFullIw (KV >= 고수위 임계치 | Dyadic 순서로 Tg 그룹 퇴거)" as HighKtFullIw
    state "LargeKtPartialIw (일부 Iw CPU 오프로드 | Prefill 스트리밍 vs Decode Cubic Cut-Off)" as LargeKtPartialIw
    state "FreeKtPartialIw (KV <= 저수위 임계치 | 역-Dyadic 순서로 Iw 복원)" as FreeKtPartialIw

    [*] --> LowKtFullIw : 초기화 (전체 Iw GPU 상주)
    LowKtFullIw --> HighKtFullIw : KV 점유율 >= high_kv_watermark_ratio
    HighKtFullIw --> LargeKtPartialIw : 다음 Dyadic 그룹을 CPU RAM으로 퇴거
    LargeKtPartialIw --> LargeKtPartialIw : KV 압박 지속 시 다음 Dyadic 그룹 추가 퇴거
    LargeKtPartialIw --> FreeKtPartialIw : 요청 종료 후 KV <= low_kv_restore_ratio
    FreeKtPartialIw --> LargeKtPartialIw : 복원 완료 전 KV 재상승
    FreeKtPartialIw --> LowKtFullIw : 퇴거된 Iw 전체 복원 완료 (역-Dyadic)
```

- **이진 분할 퇴거 순서 (`dyadic_eviction_order`)**: 연속된 계층 앞부분을 순차 퇴거하면 PCIe 전송 스톨이 연속 발생합니다. BFS 이진 중점 분할 순서는 퇴거 계층을 모델 깊이 전반에 최대로 분산시켜 GPU 상주 계층 연산과 PCIe H2D 스트리밍을 중첩합니다. `num_groups = 8` 예시:
  $$\mathrm{dyadic\_eviction\_order}(8) = [4,\; 2,\; 6,\; 1,\; 3,\; 5,\; 7,\; 0]$$
  KV 압박이 `low_kv_restore_ratio` 이하로 내려가면 정확히 **역-Dyadic 순서**로 복원합니다.
- **루프라인 Decode Cubic Cut-Off (`SubCubicRooflineParams`)**: 내장 하드웨어 프로파일(`rtx_a6000_ada()`, `h100_pcie_gen5()`, `blackwell_b200()`)로 계층별 PCIe 스트리밍 지연 $T_{\text{stream}}(I^W)$와 Strassen–Winograd 연산 시간 $T_{\text{compute}}(\text{S-W})$를 비교합니다. 연산 집약적 **Prefill**에서는 $T_{\text{stream}} \le T_{\text{compute}}$일 때 `SubCubicExecutionChoice::SubCubicCpuStreamed`를 선택하고, 지연 민감 **Decode**에서 $T_{\text{stream}}(I^W) > T_{\text{compute}}(\text{S-W})$이거나 `min(m, n, k) < min_subcubic_dim`이면 즉시 `SubCubicExecutionChoice::CubicFallback`으로 전환합니다.
- **루프 모델 및 `Intern-S2-Mobius` 가중치 재사용 상각**: 가중치 공유 루프 백본(`LoopedTransformerBlock`, `SharedMemoryFfnPool`, 외부 `Dory 2.0` / `Intern-S2-Mobius`)에서는 동일한 `PrecomputedWeightInputSums`를 $K$회 반복 패스에 재사용하므로 $I^W$ 메모리 비용이 $1/K$로 상각되며, L0 CUDA L2 피닝(`StreamL2PinGuard`) 및 L5 `RecurrentKvCacheMode::LastLoop`와 자연스럽게 결합됩니다.

---

## 4. 7-언어 네이티브 API 매트릭스 (`6`개 순수 C99 심볼 + `2`개 고정 레이아웃 POD)

7개 호스트 언어 모두 단일 Rust 코어를 공유(수학 중복 0건, NumPy 0건, 외부 런타임 의존성 0건)하며 두 고정 레이아웃 POD(`SynopSubCubicConfig` **40B** `align(8)`, `SynopSubCubicPlanResult` **32B** `align(8)`)의 크기를 컴파일/테스트 타임에 잠급니다.

| 기능 | C99 ABI (`libsynop_ffi`) | Rust (`synop_compute` / `synop_serve`) | Python (`synop`, 무-NumPy) | TypeScript (`@synop-rs/synop`) | C++20 (`synop::*`) | C# / .NET 8 / Unity | Java 23 Panama FFM | Go 1.22+ (`go/synop`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CuTe 스위즐** | `synop_cute_swizzle_offset` | `SwizzleAtom::apply` | `compute.cute_swizzle_offset` | `compute.cuteSwizzleOffset` | `compute::cute_swizzle_offset` | `Compute.CuteSwizzleOffset` | `Compute.cuteSwizzleOffset` | `synop.CuteSwizzleOffset` |
| **조립형 EVT GEMM** | `synop_evt_matmul` | `evt_matmul` | `compute.evt_matmul` | `compute.evtMatmul` | `compute::evt_matmul` | `Compute.EvtMatmul` | `Compute.evtMatmul` | `synop.EvtMatmul` |
| **SubCubic 계획 선택** | `synop_subcubic_select_plan` | `SubCubicPlan::select` | `compute.subcubic_select_plan` | `compute.subcubicSelectPlan` | `compute::subcubic_select_plan` | `Compute.SubCubicSelectPlan` | `Compute.subCubicSelectPlan` | `synop.SubCubicSelectPlan` |
| **SubCubic S–W GEMM** | `synop_subcubic_matmul` | `subcubic_matmul` | `compute.subcubic_matmul` | `compute.subcubicMatmul` | `compute::subcubic_matmul` | `Compute.SubCubicMatmul` | `Compute.subCubicMatmul` | `synop.SubCubicMatmul` |
| **융합 SwiGLU S–W** | `synop_subcubic_matmul_swiglu_fused` | `subcubic_matmul_swiglu_fused` | `compute.subcubic_matmul_swiglu_fused` | `compute.subcubicMatmulSwigluFused` | `compute::subcubic_matmul_swiglu_fused` | `Compute.SubCubicMatmulSwiGluFused` | `Compute.subCubicMatmulSwiGluFused` | `synop.SubCubicMatmulSwigluFused` |
| **Dyadic 퇴거 순서** | `synop_subcubic_dyadic_eviction_order` | `dyadic_eviction_order` | `serve.subcubic_dyadic_eviction_order` | `serve.subcubicDyadicEvictionOrder` | `serve::subcubic_dyadic_eviction_order` | `Serve.SubCubicDyadicEvictionOrder` | `Serve.subCubicDyadicEvictionOrder` | `synop.SubCubicDyadicEvictionOrder` |

### 실행 가능한 무-NumPy Python 예제

[`examples/python/cutlass_evt_subcubic_quickstart.py`](https://github.com/synop-rs/SynOP/blob/main/examples/python/cutlass_evt_subcubic_quickstart.py)에서 `sys.modules["numpy"] = None` 환경으로 CuTe 스위즐 대합, EVT 바이어스·잔차·SiLU 융합 GEMM, SW-Level 1/2 정합성, BF16/FP8 이상치 균형 순열, 열-인터리브 융합 SwiGLU, `dyadic_eviction_order(8)`/`(16)`을 즉시 실행 검증할 수 있습니다.

---

## 5. 검증 완료 참고문헌 및 연계 문서

1. **Volker Strassen (1969)**, *"Gaussian Elimination is not Optimal"*, *Numerische Mathematik*, 13(4):354–356.
2. **Shmuel Winograd (1971)**, *"On Multiplication of 2×2 Matrices"*, *Linear Algebra and its Applications*, 4(4):381–388.
3. **Zhaodong Chen, Andrew Kerr, Richard Cai, Jack Kosaian, Haicheng Wu, Yufei Ding & Yuan Xie (2024)**, *"EVT: Accelerating Deep Learning Training with Epilogue Visitor Tree"*, *ASPLOS '24*, Vol. 3, DOI `10.1145/3620666.3651369` 및 **NVIDIA CUTLASS 3.x CuTe 공식 아키텍처 문서**.
4. **Abhinav Jangda (2026)**, **SubCuber**: *"Compiling Strassen-like Matrix Multiplication Algorithms to Fast CUDA Kernels"*, *PACMPL / PLDI 2026*.
5. **Abhinav Jangda (2026)**, **SubCubic-LLM**: *"Faster Inference and Training of Large Language Models using Strassen-like Matrix Multiplication Algorithms"*, `arXiv:2612.40290`.

**연계 문서**:
- [논문 백과 제6권: 코어 수치, 양자화, CUTLASS 3.x CuTe/EVT 및 SubCubic-LLM](papers-numerics-quant-distributed-and-domains.md)
- [연구 논문-구현 객체 레퍼런스 백과 — 마스터 카탈로그](papers-research-catalog.md)
- [루프 모델 및 DLoop 가속 아키텍처](looped-models-and-dloop-acceleration.md)
- [정식 UML 아키텍처 저장소 (Component 26 · Object 73 · Sequence 71 · Class 219)](../../../architecture/README.md)
