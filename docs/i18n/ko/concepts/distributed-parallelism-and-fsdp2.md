# 분산 병렬화와 `DeviceMesh` · `FSDP2`

:::tldr
- **해결하는 문제** | 단일 GPU `VRAM`을 초과하는 초대형 모델·초장문 컨텍스트·희소 MoE를 학습·추론할 때 발생하는 메모리 한계와, 병렬화 전략(`DP`/`FSDP`/`TP`/`CP`/`EP`/`PP`)마다 통신 그룹·텐서 분할 코드가 뒤엉키는 복잡성.
- **통합 설계** | `synop-dist`는 N차원 프로세스 격자 **`DeviceMesh`**와 분산 배치 명세 **`DTensor`**(`Shard`·`Replicate`·`Partial`) 위에 **FSDP2/HSDP**, **Tensor/Sequence Parallel**, **Ring & Ulysses Context Parallel**(0-D2H), **MoE Expert Parallel**, **1F1B Pipeline Parallel**, **MagiSparse CP**를 축 단위로 직교 조합합니다.
- **런타임 · 언어 지원** | `libnccl.so.2`를 벤더 SDK 링크 없이 런타임 `dlopen`으로 로드(`NcclCollectiveBackend`)하고 CPU/테스트 환경은 `InProcessCollectiveBackend`로 자동 폴백하며, **6개 개발용 언어(Rust·Python·TypeScript·C99/C++20·C#/Unity·Java 23)** 전체에서 동일 API로 제어합니다.
:::

---

## 1. 먼저 알아둘 핵심 용어

- **집합 통신 (Collective Communication)**: 여러 GPU(랭크) 사이에서 텐서를 교환·합산하는 기본 통신 연산입니다.
  - **`AllReduce`**: 모든 랭크의 텐서를 합(또는 평균)한 결과를 모든 랭크가 동일하게 받습니다(`DDP`, `Rowwise TP`).
  - **`AllGather`**: 각 랭크가 가진 조각(shard)을 모아 전체 텐서를 복원합니다(`FSDP2` 순전파 직전, `SP` 입력 복원).
  - **`ReduceScatter`**: 모든 랭크의 텐서를 합산하면서 동시에 랭크별 조각으로 나눠 가집니다(`FSDP2` 역전파 그레디언트 분할).
  - **`AllToAll`**: 각 랭크가 서로 다른 데이터를 각 목적지 랭크로 1:1 교차 전송합니다(`Ulysses CP`, `MoE EP`).
  - **`Send / Recv (P2P)`**: 인접 랭크끼리 점대점(Point-to-Point)으로 활성화나 KV 블록을 넘깁니다(`Ring Attention CP`, `1F1B Pipeline`).
- **`DeviceMesh`와 `DTensor`**:
  - **`DeviceMesh`**: GPU 집합을 `(dp, tp)` 또는 `(dp_replicate, dp_shard, cp, tp)` 같은 **N차원 격자**로 조직하고, 각 축(`axis`)별로 독립된 통신 그룹(`MeshAxisGroup`)을 생성합니다.
  - **`DTensor`**: 전역 텐서가 `DeviceMesh` 각 축에서 어떻게 배치되었는지 **`Placement::Shard(dim)`**, **`Placement::Replicate`**, **`Placement::Partial`**로 선언하고, `redistribute()`로 배치 전환 통신을 자동 생성합니다.
- **5가지 병렬화 축 (`5D Parallelism`)**:
  - **`DP` / `FSDP2` / `HSDP`**: 데이터를 분할하되, **`FSDP2`**(ZeRO-3)는 파라미터·그레디언트·옵티마이저 상태까지 랭크 수 $N$만큼 쪼개 보관하고 계산 직전에만 `AllGather`합니다. **`HSDP`**는 노드 내부는 샤딩(`dp_shard`), 노드 간은 복제(`dp_replicate`)하는 2D 하이브리드입니다.
  - **`TP` (Tensor Parallel) & `SP` (Sequence Parallel)**: 행렬 곱의 출력 열(`Colwise`)·입력 행(`Rowwise`)을 GPU 간 분할하고, LayerNorm·Dropout 구간의 활성화를 시퀀스 축으로 쪼개 중복 메모리를 제거합니다.
  - **`CP` (Context Parallel)**: 초장문 시퀀스를 GPU 간 분할해 어텐션을 수행합니다. **`RingAttentionCp`**는 KV 블록을 링으로 회전시키며 `LSE`로 병합하고, **`UlyssesAllToAllCp`**는 `AllToAll`로 시퀀스 분할을 헤드 분할로 뒤집어 지역 FlashAttention을 수행합니다.
  - **`EP` (Expert Parallel)**: MoE 모델의 전문가(Expert)들을 GPU별로 분산 배치하고 `AllToAll`로 토큰을 해당 전문가 GPU로 보냅니다.
  - **`PP` (Pipeline Parallel, `1F1B`)**: 모델 레이어를 스테이지별로 나누고, `1 Forward – 1 Backward` 스케줄로 메모리 내 동시 체류 마이크로배치 수를 스테이지 수 $P$ 이하로 제한합니다.

---

## 2. 발생하는 문제와 SynOP의 N차원 분산 설계

병렬화 전략을 개별적으로 구현하면 2가지 병목이 발생합니다.
1. **조합 폭발**: `FSDP2`와 `TP`, `Ring CP`, `MoE EP`를 동시에 켤 때 각 모듈이 수동으로 `world_rank`와 NCCL 커뮤니케이터를 나누면 버그가 속출합니다.
2. **호스트 경유 스톨**: 분산 통신 전후의 텐서 패킹·언패킹이나 어텐션 병합을 CPU 호스트로 끌어내리면(`.to_f32_vec`), GPU 간 NVLink 대역폭과 연산-통신 중첩이 무력화됩니다.

SynOP `synop-dist`는 모든 병렬화 프리미티브가 **`DeviceMesh`의 특정 축 이름(`"dp_shard"`, `"tp"`, `"cp"`, `"ep"`, `"pp"`)**만 참조하도록 설계하고, `RingAttentionCp`·`UlyssesAllToAllCp`·`FSDP2` 디바이스 경로를 **0-D2H 디바이스 상주 연산(`sdpa`·`cascade_merge_lse`·`permute_nd`)**으로 실행합니다.

| 병렬화 축 | SynOP 핵심 타입 (`synop-dist`) | 주 통신 연산 | 메모리 절감 / 효과 |
| :--- | :--- | :--- | :--- |
| **격자 · 분산 텐서** | `DeviceMesh`, `DTensor`, `Placement` | `redistribute()` | N차원 축 자동 그룹화 및 `Shard`/`Replicate`/`Partial` 자동 전환 |
| **데이터 · 샤딩 (`dp`)** | `DdpGroup`, `FullyShardedModel` (`fully_shard`, `FSDP2`/`HSDP`) | `AllGather` + `ReduceScatter` | 파라미터·그레디언트·옵티마이저 상태 $1/N_{\text{shard}}$; `ReshardAfterForward`·`CpuOffloadPolicy` 지원 |
| **텐서 · 시퀀스 (`tp`)** | `ColwiseParallelLinear`, `RowwiseParallelLinear`, `TensorParallelMlp` | `AllReduce` 또는 `AllGather`/`ReduceScatter` (SP) | 단일 레이어 가중치·활성화 분할 |
| **컨텍스트 (`cp`)** | `RingAttentionCp`, `UlyssesAllToAllCp`, `MagiSparseCpEngine` | `send_recv_ring` 또는 `AllToAll` | **0-D2H 디바이스 상주**(`sdpa` + `cascade_merge_lse` + `permute_nd`); 인과 마스킹 시 미래 KV 블록 연산 생략 |
| **전문가 (`ep`)** | `MoEAllToAllDispatcher`, `LatentMoEAllToAllDispatcher` | `AllToAll` (Dispatch + Combine) | 전문가 가중치 분산 + 잠재 압축 EP(`LatentMoE`)로 통신량 최대 4배 절감 |
| **파이프라인 (`pp`)** | `PipelineSchedule1F1B` (`Warmup → Steady 1F1B → Cooldown`) | P2P 스테이지 핸드오프 | 동시 체류 활성화 수 $\le P$ 상한 보장 |

---

## 3. 핵심 구조

:::cards
@card [N차원 격자 · `DTensor`] `mesh.rs` · `dtensor.rs`
`DeviceMesh`가 `(dp_replicate, dp_shard, cp, tp)` 등 임의 차원의 프로세스 격자와 축별 서브그룹을 생성하고, `DTensor`가 불균등 샤딩(uneven sharding)을 포함한 모든 `Placement` 전환을 검증·실행합니다.

@card [FSDP2 · HSDP 엔진] `fsdp2.rs`
PyTorch 2.x `fully_shard` 모델과 동등한 `FullyShardedModel`을 제공합니다. 혼합 정밀도(`MixedPrecisionPolicy`), 순전파 후 재샤딩 정책(`ReshardAfterForwardPolicy`), `CommStreamPool` 비동기 통신 중첩, 그레디언트 버킷 코얼레싱, `no_sync` 누적, 선택적 `CpuOffloadPolicy`를 지원합니다.

@card [디바이스 상주 CP · TP · EP · PP] `parallel.rs` · `magisparse.rs`
`RingAttentionCp`(링 KV 회전 + `sdpa` + `cascade_merge_lse`), `UlyssesAllToAllCp`(rank-5 `permute_nd` + `AllToAll` + `sdpa`), `Colwise/RowwiseParallelLinear`, `MoEAllToAllDispatcher`/`LatentMoEAllToAllDispatcher`, `PipelineSchedule1F1B`, `MagiSparseCpEngine`을 조합형으로 제공합니다.

@card [동적 NCCL · 제로 SDK 백엔드] `nccl_sys.rs` · `backend.rs`
컴파일 시 NCCL 헤더·정적 링크 없이 실행 시 `libnccl.so.2`를 `dlopen`해 `NcclApiVTable`을 채웁니다. 멀티 GPU가 없는 로컬·CI 환경에서는 동일한 `CollectiveBackend` 인터페이스의 `InProcessCollectiveBackend`로 비트 단위 정합성을 검증할 수 있습니다.
:::

```mermaid
flowchart TD
    subgraph MESH["1. N차원 격자 및 텐서 명세"]
        DM["DeviceMesh<br/>(dp_replicate × dp_shard × cp × tp × ep × pp)"]:::copper
        DT["DTensor (Placement: Shard · Replicate · Partial)"]:::copper
    end

    subgraph STRAT["2. 조합형 분산 병렬화 모듈 (synop-dist)"]
        FSDP["FSDP2 / HSDP (fully_shard)<br/>AllGather · ReduceScatter · Prefetch"]:::teal
        TP["Tensor / Sequence Parallel<br/>Colwise · Rowwise · SP"]:::teal
        CP["Context Parallel (0 D2H)<br/>RingAttentionCp · UlyssesAllToAllCp · MagiSparse"]:::teal
        EP["Expert & Pipeline Parallel<br/>MoEAllToAll · LatentMoE · 1F1B PP"]:::teal
    end

    subgraph BACK["3. 동적 집합 통신 백엔드 (Zero-SDK)"]
        NCCL["NcclCollectiveBackend<br/>런타임 dlopen(libnccl.so.2) + CommStreamPool"]:::copper
        INP["InProcessCollectiveBackend<br/>단일 노드 CPU/로컬 패리티 검증"]:::copper
    end

    DM --> DT --> FSDP & TP & CP & EP
    FSDP & TP & CP & EP --> NCCL & INP
```

---

## 4. 기존 방식과 차이

:::compare
@col bad 수동 통신 그룹 관리 + 정적 NCCL 빌드 의존
- `DDP`/`FSDP`/`TP`/`CP`를 조합할 때마다 랭크 계산과 프로세스 그룹 분리를 모델 코드에 직접 흩뿌려야 합니다.
- 빌드 머신에 CUDA·NCCL SDK가 설치되어 있지 않으면 크로스 컴파일이나 CPU-only 테스트 바이너리 빌드가 깨집니다.
- 분산 래퍼 내부에서 텐서를 CPU로 내려 패킹·어텐션을 돌리면 멀티 GPU 확장 효율이 급락합니다.

@col good SynOP `DeviceMesh` + 0-D2H 조합형 병렬화 + 동적 NCCL
- 모든 병렬화 모듈이 `DeviceMesh` 축 이름(`"dp_shard"`, `"tp"`, `"cp"`, `"ep"`, `"pp"`)으로 직교 조합됩니다.
- `libnccl.so.2`를 런타임 `dlopen`으로 탐색해 **벤더 SDK 0개 단일 바이너리** 원칙을 유지하며, CPU 로컬 환경에서도 동일한 `InProcessCollectiveBackend`로 전 전략의 수치 패리티를 검증합니다.
- `RingAttentionCp`·`UlyssesAllToAllCp`·`FSDP2`(디바이스 경로)가 `sdpa`·`cascade_merge_lse`·`permute_nd`로 **호스트 왕복 없이** 디바이스 상주 실행됩니다.
:::

---

## 5. 실행 흐름과 6개 개발용 언어 연동

:::steps
#### 1. `DeviceMesh` 생성 및 축 이름 지정
사용 가능한 GPU 집합(또는 로컬 테스트 랭크)에 대해 예: `mesh_shape = [2, 2]`, `dim_names = ["dp_shard", "cp"]` 형태로 `DeviceMesh`를 초기화합니다.

#### 2. `DTensor` 배치 또는 `fully_shard` / 병렬 모듈 부착
데이터 샤딩에는 `FullyShardedModel`(`fully_shard`)을, 대형 선형층에는 `ColwiseParallelLinear`/`RowwiseParallelLinear`를, 초장문 시퀀스에는 `RingAttentionCp` 또는 `UlyssesAllToAllCp`를, MoE에는 `MoEAllToAllDispatcher`/`LatentMoEAllToAllDispatcher`를 해당 축 이름으로 연결합니다.

#### 3. 비동기 스트림 중첩 및 스텝 실행
`CommStreamPool`을 통해 다음 유닛의 `AllGather`와 현재 유닛의 연산을 중첩하고, 역전파 후 `ReduceScatter`된 그레디언트 샤드로 옵티마이저를 갱신합니다. 필요 시 `no_sync`로 여러 마이크로배치를 누적한 뒤 마지막 스텝에서만 동기화합니다.

#### 4. 6개 개발용 언어 동일 ABI 제어
`synop-dist`의 `DeviceMesh`, `DTensor`, `FullyShardedModel`(FSDP2/HSDP), `MagiSparseDispatchPlan`, `ZigZagRingAttentionCp`, `ZeroBubblePpSchedule`, `DualPipeSchedule`, `AutoShardingPropagator` 등은 C99 ABI(`synop_c_dist.h`)를 통해 **Rust · Python(`synop.dist`) · TypeScript(`synop-node`) · C99/C++20(`synop/dist.hpp`) · C#/Unity(`SynOP.Dist`) · Java 23(`rs.synop.dist`)** 6개 개발용 언어 모두에서 동일하게 호출할 수 있습니다.
:::

---

## 6. LLM 너머의 도메인 전용 병렬화와 자동 샤딩

언어모델 중심의 5D(DP/TP/PP/CP/EP) 외에 멀티모달 생성·비전·단백질 접힘·대규모 서빙·자동 분산까지 `synop-dist`에서 함께 제공합니다.

- **차세대 LLM 학습·서빙 (`llm_parallel.rs`, `spmd.rs`)**:
  - **`ZigZagRingAttentionCp` & `HybridUlyssesRingCp` (0 D2H)**: 인과 마스크 FLOP 불균형을 `1.0x`로 맞추는 대칭 `(i, 2P-1-i)` ZigZag 링과, 노드 내 `Ulysses`(NVLink) × 노드 간 `Ring`(IB)을 결합한 2D Hybrid CP(USP)를 제공합니다.
  - **`Interleaved1F1BSchedule` · `ZeroBubblePpSchedule` (`ZB-H1/H2`) · `DualPipeSchedule`**: Backward를 입력 미분(`B`)과 가중치 미분(`W`)으로 분리해 파이프라인 버블을 채우거나 양방향 파이프라인에서 F&B를 중첩합니다.
  - **`AsyncTensorParallelLinear` (0 D2H)**: 출력 타일 단위로 `CommStreamPool`의 `all_reduce_async`와 GEMM을 중첩합니다.
  - **`PdDisaggregationCoordinator` & `DpAttnEpFfnRouter`**: 서빙 시 Prefill/Decode 랭크 풀 분리(Paged KV 이관)와 Attention-DP + MoE-EP 하이브리드 라우팅을 지원합니다.
  - **`SpmdEnv` & `TcpStore` + AMD `librccl.so`**: `torchrun`/SLURM 환경 변수 파싱, 순수 Rust TCP 키-값 랑데부(`barrier`, 128B `NcclUniqueId` 교환), NVIDIA `libnccl.so.2` 및 AMD `librccl.so` 동적 로드를 지원합니다.
- **비-LLM 도메인 전용 병렬화 (`domain_parallel.rs`, 전부 0 D2H)**:
  - **확산·비디오·오디오 생성**: `CfgParallelExecutor`(조건부/비조건부 2-랭크 병렬 실행), `DistriFusionPatchCache`(이전 디노이징 스텝 캐시 재사용 + 백그라운드 `all_gather_async` 중첩).
  - **비전·3D 비디오 VAE·과학 PDE**: `SpatialHaloExchange`(공간 타일 경계 `halo_width` 슬라이스만 P2P 링 교환, 전역 경계 0-패딩).
  - **단백질 접힘 (`[B, L, L, C]` Pair)**: `DynamicAxialParallelPair`(행 샤딩 ↔ 열 샤딩 `AllToAll` 전환으로 $O(L^2)$ 메모리 $1/P$ 절감).
  - **멀티모달·RLVR**: `ModalityMeshPlanner`(모달리티별 비대칭 서브메시 분할) 및 `RolloutLearnerResharder`(학습자 ↔ 롤아웃 워커 간 `DTensor::redistribute` 직접 재샤딩).
- **그래프 자동 샤딩 전파 (`auto_parallel.rs`)**: `AutoShardingPropagator`와 `InterconnectCostModel`(NVLink vs IB 대역폭·지연 모델)이 SSA 그래프 노드(`MatMul`, `Elementwise`, `Softmax`, `LayerNorm`, `Attention`, `ConvSpatial`)의 `Placement`를 자동 전파하고 최소 통신 지점에만 `AllGather`/`AllReduce`/`ReduceScatter`/`AllToAll`/`HaloExchange`를 삽입합니다.

---

## 7. 현재 제약과 주의점

- **`PipelineSchedule1F1B::execute_1f1b` 반환 경로**: `RingAttentionCp`, `ZigZagRingAttentionCp`, `HybridUlyssesRingCp`, `UlyssesAllToAllCp`, `MoEAllToAllDispatcher`, `AsyncTensorParallelLinear`, `FSDP2` 디바이스 경로, `CfgParallelExecutor`, `DistriFusionPatchCache`, `SpatialHaloExchange`, `DynamicAxialParallelPair`는 모두 0-D2H 디바이스 상주 실행을 지원합니다. 다만 `PipelineSchedule1F1B::execute_1f1b`의 호스트 `Vec<Vec<Vec<f32>>>` 반환 경로와 `FSDP2`의 `CpuOffloadPolicy::PinnedHost` 경로는 의도적으로 호스트 메모리를 경유합니다.
- **멀티 GPU NCCL/RCCL 실기 검증 조건**: `InProcessCollectiveBackend` 기반 4-랭크 정합성 테스트(21개 스위트)는 CPU 환경에서도 검증되지만, 실제 `NcclCollectiveBackend` NVLink/PCIe·멀티노드 통신 검증은 물리 GPU 2장 이상 및 호스트 `libnccl.so.2`(또는 `librccl.so`)가 필요합니다.

---

:::details 구현 명세 (전략별 통신량 · 메모리 복잡도 · `FSDP2` 수명 주기)
**1. 분산 병렬화 전략별 메모리·통신 특성** (파라미터 수 $\Psi$, 시퀀스 길이 $S$, 은닉 차원 $D$, 배치 $B$, 축 크기 $N$):

| 전략 | 파라미터 메모리 | 활성화/KV 메모리 | 레이어·스텝당 주 통신량 |
| :--- | :--- | :--- | :--- |
| **`DDP`** | $\Psi$ (복제) | $O(B/N)$ | 스텝당 `AllReduce`: $2\Psi$ |
| **`FSDP2` (ZeRO-3)** | $\Psi / N$ | $O(B/N)$ | 스텝당 `AllGather` + `ReduceScatter`: $3\Psi$ (재샤딩 시) |
| **`TP` + `SP` / `AsyncTP`** | $\Psi / N$ | $O(S/N)$ | 레이어당 `AllGather` + `ReduceScatter`: $4 B S D$ (`AsyncTP`는 타일 중첩) |
| **`ZigZagRing` / `2D Hybrid CP`** | — | KV $O(S/N)$ | 1.0x 인과 부하 균형 / 노드 내 `Ulysses` × 노드 간 `Ring` |
| **`MoE EP` (0 D2H)** | 전문가 $\Psi_E / N$ | Top-$k$ 토큰 | Dispatch + Combine `AllToAll`: $2 k B S D$ (`LatentMoE`는 $r/D$배 절감) |
| **`ZeroBubble` / `DualPipe PP`** | $\Psi / P$ | 체류 $\le P$ 마이크로배치 | `B`/`W` 분리 또는 양방향 중첩으로 파이프라인 버블 최소화 |
| **`CFG` / `DistriFusion` / `Halo` / `DAP`** | 도메인별 상이 | $1/N$ 타일·Pair | 경계 `halo` 슬라이스 또는 1회 `AllToAll`/`AllGather` |

**2. `FSDP2` (`FullyShardedModel`) 1스텝 수명 주기**:
1. **Prefetch `AllGather`**: `CommStreamPool`에서 다음 샤드 유닛 파라미터 복원 (FP32 마스터 → `MixedPrecisionPolicy` 연산 dtype 캐스트).
2. **Forward**: 복원된 가중치로 유닛 순전파 수행; `ReshardAfterForwardPolicy::Always`이면 직후 해제해 VRAM 즉시 회수.
3. **Backward + `ReduceScatter`**: 역전파 직전 필요 시 재-`AllGather` → 로컬 그레디언트 계산 → `ReduceScatter`로 각 랭크가 자기 담당 샤드의 그레디언트만 수령.
4. **Sharded Optimizer Step**: `ShardStorage::Device`는 GPU 상주 `adamw_step` 실행, `ShardStorage::HostOffload`는 CPU 호스트 샤드에서 FP32 마스터 업데이트.
:::
