# 루프 아키텍처, NAVER DLoop 추측 디코딩 및 하드웨어 인지 TPS 가속

:::tldr
- **해결하는 문제** | 가중치 공유 루프(순환 깊이, recurrent-depth) 트랜스포머는 파라미터 수를 늘리지 않고 추론 깊이를 확장하지만, 단순 $K$-루프 디코딩은 HBM 가중치 대역폭을 $K\times$ 배 증폭시키고 어텐션 KV VRAM을 $O(K)$로 키우며, 잦은 타깃 모델 검증으로 추측 디코딩을 정체시킵니다.
- **통합 스택** | Layer 0(`synop-hal`)은 CUDA L2 영속 피닝(`L2CacheCapabilities`, `L2AccessPolicyWindow`, `StreamL2PinGuard`)을 제공합니다. Layer 1(`synop-compute`)은 CPU + CUDA NVRTC 하이브리드 루프 커널(`gated_deltaproduct_recurrence`, `adaln_rmsnorm`, `adaptive_delta_state_update`)을 공급합니다. Layer 3(`synop-nn`)은 NAVER AI Lab **DLoop**(`arXiv:2610.07659`, ICLR 2027) 추가 파라미터 0개 신뢰도 게이트 루프 추측 드래프팅(`DLoopSpeculativeDrafter<D>`)을 구현합니다. Layer 5(`synop-serve`)는 `RecurrentKvCacheMode::{PerLoop, LastLoop}`, 레이어별 KV 되감기, 그리고 하드웨어 인지 루프 스케줄링 엔진(`LoopedL2ResidencyPlanner`, `CrossLoopBatchScheduler`, `ContinuousDepthBatcher`, `LoopFoldPlanner`, `LoopCacheCycleBatcher`, `LoopedTpsRooflineEstimator`)을 제공합니다. Layer 6(`synop-framework::distill`)은 `DepthDistillationTrainer`(24번째 라이브 트레이너, 엄격한 비-RL 모듈)를 제공합니다.
- **플랫폼 분리 및 동등성** | 코어 `SynOP`은 100% 모델 비종속성(`INV-5`)을 유지합니다. 외부 `SynOP-Serve`는 이 프리미티브들 위에 NVIDIA Nemotron Dory 2.0(`dory2` / `Dory2ForCausalLM`)을 호스팅하며, 7개 호스트 언어(**Rust · Python 제로-NumPy · TypeScript Node-API v9 · C99/C++20 · C#/.NET 8 · Java 23 Panama FFM · Go 1.22+ cgo**) 전체가 검증된 동등성을 제공합니다.
:::

---

## 1. 루프 트랜스포머의 대역폭 병목

가중치 공유 코어 블록을 토큰당 $K$회 반복 실행하면 파라미터 크기를 유지한 채 순환 연산 깊이를 늘릴 수 있습니다. 그러나 단순 단일 시퀀스 디코딩에서 $K$회 루프를 실행하면 출력 토큰당 코어 가중치 텐서 $W$를 HBM에서 $K$번 읽고($K \cdot |W|$ bytes/token), 순환 어텐션 블록마다 $K$개의 독립 KV 캐시 레이어를 할당하며, 모든 드래프트 버스트마다 추측 드래프터가 전체 $K$-루프 타깃 모델과 동기화해야 하는 병목이 발생합니다.

SynOP은 엄격한 비순환(acyclic) 크레이트 경계를 유지하면서 각 병목을 정확한 아키텍처 계층에서 해소합니다.

```mermaid
flowchart LR
    L0["L0 synop-hal (CUDA L2 피닝)"]:::copper
    L1["L1 synop-compute (GDP · AdaLN · Delta)"]:::teal
    L3["L3 synop-nn (DLoop 드래프터 · 손실)"]:::teal
    L5["L5 synop-serve (LastLoop · CDB · Fold)"]:::copper
    L6["L6 synop-framework (DepthDistillation)"]:::slate

    L0 --> L1 --> L3 --> L5
    L3 --> L6
    L5 --> L6
```

:::compare
@col a 단순 K-루프 자기회귀 실행
- 토큰당 코어 가중치를 HBM에서 $K$회 스트리밍합니다($T$개 토큰에 $T \cdot K$ 패스).
- 순환 반복마다 $O(K)$개의 분리된 KV 캐시 레이어를 할당합니다(`PerLoop` 전용).
- 조기 정지(halted)된 토큰은 가장 느린 시퀀스가 $K_{\max}$ 루프를 마칠 때까지 워프/배치 버블을 유발합니다.
- 표준 추측 드래프팅은 매 단일 드래프트 스테이지 직후 전체 타깃 검증을 발생시킵니다.

@col b 하드웨어 인지 루프 가속 + DLoop
- **L2 영속성 + 폴딩**: 소형 코어 또는 1~2레이어 마이크로 루프를 GPU L2 SRAM에 고정(`StreamL2PinGuard`)하고, 대각선 `(t, k)` 웨이브를 접어(`LoopFoldPlanner`) $T \cdot K$ 패스를 $T + K - 1$ 패스로 단축합니다.
- **$O(1)$ 순환 KV (`LastLoop`)**: `ComposableKvCache::rewind_layer_sequence`를 통해 순환 레이어당 단일 KV 슬롯을 재사용합니다.
- **루프 스텝 리필 및 압축**: `ContinuousDepthBatcher`와 `DynamicHaltingCompactor`가 ACT/Engram 조기 종료 슬롯을 압축하고 `loop = 0`에서 즉시 채워 넣습니다.
- **신뢰도 게이트 DLoop**: `DLoopSpeculativeDrafter<D>`가 단일 합동 타깃 검증 전에 자기 은닉 상태 $\tilde{h}$로 연속 미검증 스테이지를 체이닝합니다.
:::

---

## 2. Layer 0 실제 CUDA L2 영속 피닝 (`synop-hal`)

가중치 공유 순환 레이어는 루프 $2, \dots, K$에서 동일한 파라미터 버퍼를 재사용합니다. Layer 0(`crates/synop-hal/src/core/{types,device}.rs`, `crates/synop-hal/src/accel/cuda/driver/backend.rs`)은 동적 `libcuda` 디스패치를 통해 CUDA 11+ 드라이버 API에 직접 연결되는 하드웨어 비종속 L2 캐시 영속성 프리미티브를 제공합니다.

- **기능 탐색 (`L2CacheCapabilities`)**: CUDA 디바이스별로 `CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE`(`108`)와 `CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE`를 조회하여 `l2_cache_bytes`, `max_persisting_l2_bytes`, `max_access_policy_window_bytes`, `supports_l2_pinning`을 보고합니다. 미지원 백엔드(CPU, Metal, Ampere 이전 GPU)는 `supports_l2_pinning = false`인 `L2CacheCapabilities::unsupported_with_l2(...)`를 안전하게 반환합니다.
- **검증된 스트림 윈도우 (`L2AccessPolicyWindow` & `L2AccessProperty`)**: `CUaccessPolicyWindow` 및 `CUaccessProperty`(`Normal = 0`, `Streaming = 1`, `Persisting = 2`)에 직접 매핑됩니다. `L2AccessPolicyWindow::persisting(base_ptr, num_bytes, hit_ratio)`는 `hit_prop = Persisting`, `miss_prop = Streaming`을 설정하며 `num_bytes > 0`일 때 `base_ptr == 0`(`HalError::NullPointer`)과 `[0.0, 1.0]` 범위를 벗어난 비유한 `hit_ratio`를 거부합니다.
- **컨텍스트 및 스트림 드라이버 연산 (`HardwareDevice`)**:
  - `set_persisting_l2_cache_size(bytes)`는 `bytes`를 `max_persisting_l2_bytes`로 클램프한 뒤 `cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, clamped)`를 호출합니다.
  - `reset_persisting_l2_cache()`는 `cuCtxResetPersistingL2Cache()`를 호출합니다.
  - `set_stream_l2_access_window(stream, window)` / `clear_stream_l2_access_window(stream)`은 `cuStreamSetAttribute(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW)`를 호출합니다.
- **RAII 스코프 가드 (`StreamL2PinGuard<'a>`)**: `StreamL2PinGuard::pin(device, stream, window)`는 영속 L2 윈도우를 `stream`에 바인딩하고 `Drop` 또는 명시적 `release()` 시 자동으로 해제(`num_bytes = 0`, `Normal`)합니다.

---

## 3. Layer 1 하이브리드 순환 및 루프 조건화 프리미티브 (`synop-compute`)

Layer 1(`crates/synop-compute/src/hybrid_ops.rs`)은 동일한 CPU 및 융합 CUDA NVRTC 실행 경로와 C99 FFI 동등성(`synop_c_compute.h`)을 갖춘 세 가지 조밀 `F32` 모델 비종속 연산 프리미티브를 제공합니다.

### 3.1 일반화 하우스홀더 Gated DeltaProduct (`gated_deltaproduct_recurrence`)

랭크-1 Gated DeltaNet을 프리필($S \ge 1$) 및 $O(1)$ 디코딩($S = 1$)을 위한 토큰당 $n_h \ge 1$회 순차 랭크-1 하우스홀더 마이크로 스텝으로 확장하며, Grouped-Value Attention(`H_v % H_k == 0`, `hk = hv / (H_v / H_k)`)을 지원하고 `state: [B, H_v, D_k, D_v]`를 인플레이스로 갱신합니다.

- **입력**: `q: [B, S, H_k, D_k]`, `k: [B, S, n_h, H_k, D_k]`, `v: [B, S, n_h, H_v, D_v]`, `a: [B, S, H_v]`, `b: [B, S, n_h, H_v]`, `a_log: [H_v]`, `dt_bias: [H_v]`, `allow_neg_eigval: bool`, `&mut state: [B, H_v, D_k, D_v]`.
- **토큰별 순환 갱신** ($t = 0 \dots S-1$):

$$g_t = -\exp(a_{\log}) \cdot \operatorname{softplus}(a_t + b_{\Delta t}), \qquad S \leftarrow \exp(g_t)\, S$$

각 하우스홀더 스텝 $j = 0 \dots n_h - 1$에 대해 다음을 수행합니다.

$$\hat{k}_{t,j} = \frac{k_{t,j}}{\sqrt{\|k_{t,j}\|_2^2 + \varepsilon}}, \qquad \beta_{t,j} = \sigma(b_{t,j}) \cdot \begin{cases} 2.0 & \text{if } \texttt{allow\_neg\_eigval} \\ 1.0 & \text{otherwise} \end{cases}$$

$$S \leftarrow S + \hat{k}_{t,j}\!\left(\beta_{t,j}\left(v_{t,j} - S^\top \hat{k}_{t,j}\right)\right)^\top, \qquad y_t = S^\top\!\left(\frac{q_t}{\sqrt{\|q_t\|_2^2 + \varepsilon}\,\sqrt{D_k}}\right)$$

`allow_neg_eigval = true`이면 $\beta_{t,j} \in (0, 2)$가 되어 전이 연산자 $I - \beta_{t,j}\hat{k}_{t,j}\hat{k}_{t,j}^\top$의 음수 고윳값을 허용하며($\beta_{t,j} \to 2$에서 하우스홀더 반사), 토큰당 랭크-$n_h$ 직교 상태 갱신을 달성합니다.

### 3.2 적응형 레이어정규화 RMSNorm (`adaln_rmsnorm`)

루프별 또는 토큰별 조건화 벡터(`x: [..., D]`, `weight: [D]`, 브로드캐스트 가능한 `scale`, `shift`, 유한 `eps >= 0`)를 이용해 RMSNorm 출력을 변조합니다.

$$y = \left(\frac{x}{\sqrt{\operatorname{mean}(x^2) + \varepsilon}} \odot w\right) \odot (1 + \text{scale}) + \text{shift}$$

### 3.3 적응형-델타 루프 경계 상태 갱신 (`adaptive_delta_state_update`)

루프 경계(loop seam) 전반에서 순환 상태를 보간합니다(`state`, `proposal: [..., D]`, `gate_logits: [..., 1 | D]`, `base_alpha_raw: [1 | D]`).

$$\text{out} = \text{state} + \sigma(\text{gate\_logits}) \cdot \operatorname{softplus}(\text{base\_alpha\_raw}) \cdot (\text{proposal} - \text{state})$$

여기서 수치적으로 안정화된 $\operatorname{softplus}(u)$($u > 20$이면 $u$, $u < -20$이면 $e^u$, 그 외 $\ln(1 + e^u)$)를 사용합니다.

---

## 4. Layer 3 추측 드래프팅: NAVER AI Lab DLoop (`arXiv:2610.07659`, ICLR 2027)

`crates/synop-nn/src/speculative_draft.rs`는 **DLoop: Looped Speculative Decoding**을 추가 파라미터 0개의 고차 래퍼 `DLoopSpeculativeDrafter<D: SpeculativeDrafter>`로 구현하여 `MtpModuleChain`, `DFlashBlockDiffusionDrafter`, `DSparkConfidenceDrafter` 또는 임의의 커스텀 `SpeculativeDrafter` 위에 직접 합성할 수 있도록 합니다.

### 4.1 미검증 자기 은닉 상태 전달(Carry-Over) 및 신뢰도 게이팅

모든 `DraftProposal`은 `final_hidden: Option<DenseTensor>`($\tilde{h} \in \mathbb{R}^{B \times D}$) — 스테이지 $s$에서 제안된 마지막 토큰에 대한 드래프터 자체의 미검증 최종 은닉 상태 — 를 함께 전달합니다. `DLoopSpeculativeDrafter::propose_looped_draft` 내부 동작은 다음과 같습니다.

1. 내부 드래프터의 스테이지 $s$를 실행하고 출력을 `remaining = max_total_draft_tokens - total_tokens`로 제한합니다.
2. 각 배치 항목을 `dloop_stage_confidence(&probs[..take_k], config.metric)`로 채점하고 배치 최솟값 $c_s = \min_b c_{s,b}$로 배치를 안전하게 동기화합니다.
3. 드래프트된 토큰, 확률, 신뢰도, 선택적 로짓을 누적하고 `DLoopStageRecord { stage_index, tokens_proposed, confidence_score, continued_loop }`를 기록합니다.
4. `stage_idx + 1 < max_draft_loops`, `total_tokens < max_total_draft_tokens`, `final_hidden` 존재, 그리고 $c_s \ge \tau$(`config.confidence_threshold`, 기본값 `-0.5`)가 모두 충족되면 검증된 `DraftContext.target_layer_contexts`를 유지한 채 `cur_ctx.last_hidden = self_hidden`과 `cur_ctx.anchor_tokens = last_drafted_tokens`를 갱신하여 **타깃 모델 호출 0회**로 스테이지 $s + 1$로 진입합니다.
5. `stages_executed`, `saved_target_verifies = stages_executed.saturating_sub(1)`, `stopped_by_confidence_gate`를 보고하는 `DLoopLoopedProposal`을 반환합니다.

| `DLoopConfidenceMetric` 변형 | 수식 ($\varepsilon = 10^{-7}$, `f64` 합산) | 기본 임계치 해석 | C99 태그 (`synop_c_nn.h`) |
| :--- | :--- | :--- | :---: |
| **`SumLogProb`** *(기본값)* | $c_s = \sum_{i=1}^{K_s} \ln(\max(q_i, \varepsilon)) \le 0$ | $\tau = -0.5 \iff \prod_i q_i \ge e^{-0.5} \approx 0.6065$ | `SYNOP_NN_DLOOP_SUM_LOG_PROB` (`0`) |
| **`MeanLogProb`** | $c_s = \frac{1}{K_s}\sum_{i=1}^{K_s} \ln(\max(q_i, \varepsilon)) \le 0$ | 길이 불변 토큰당 로그 확률 하한 | `SYNOP_NN_DLOOP_MEAN_LOG_PROB` (`1`) |
| **`ProductProb`** | $c_s = \prod_{i=1}^{K_s} \operatorname{clamp}(q_i, 0, 1) \in [0, 1]$ | 스테이지 결합 수용 확률 하한 | `SYNOP_NN_DLOOP_PRODUCT_PROB` (`2`) |

### 4.2 추가 파라미터 없는 루프 인지 학습 (`compute_dloop_loop_aware_loss`)

검증된 타깃 은닉 상태만으로 학습된 표준 드래프터는 스테이지 $s \ge 1$에서 자기 생성 은닉 상태 $\tilde{h}$에 조건화될 때 분포 이동(distribution shift)을 겪습니다. `DLoopSpeculativeDrafter::run_loop_aware_training_rollout`은 추론 신뢰도 게이트를 우회하여 `num_stages`개의 미검증 체인 스테이지를 실행하고 `compute_dloop_loop_aware_loss(ctx, stage_logits, stage_targets, stage_weights)`에 위임합니다.

$$\mathcal{L}_{\text{DLoop}} = \frac{\sum_{s=0}^{S-1} w_s \, \mathcal{L}_{\text{CE}}^{(s)}}{\sum_{s=0}^{S-1} w_s}$$

추가 학습 파라미터 0개로 `DLoopLoopAwareLossReport`(`per_stage_ce_loss`, `weighted_total_loss`, `per_stage_mean_confidence`, `stages_trained`)를 반환합니다.

---

## 5. Layer 5 루프 KV 할당 및 하드웨어 인지 TPS 가속 (`synop-serve`)

### 5.1 이중 순환 KV 모드 (`RecurrentKvCacheMode`) 및 레이어별 되감기

`crates/synop-serve/src/exec/composable_kv/{spec,cache}.rs`는 순환 KV 할당 정책을 어텐션 레이아웃(`Flash`, `Paged`, `AttentionSink`, `PagedAttentionSink`, `CascadePrefixPaged`) 및 압축 코덱(`F32`, `INT8`, `FP8`, `TurboQuant 2/3/4-bit`)으로부터 깔끔하게 분리합니다.

- **`RecurrentKvCacheMode::PerLoop`** (`effective_loop_slots(K) = max(K, 1)`): 순환 루프 반복마다 독립된 KV 레이어 슬롯을 1개씩 할당합니다($O(K)$ 어텐션 KV VRAM).
- **`RecurrentKvCacheMode::LastLoop`** (`effective_loop_slots(K) = 1`): 모든 $K$회 패스에 걸쳐 순환 어텐션 레이어당 단일 KV 레이어 슬롯을 공유합니다(`max_loops`와 무관한 $O(1)$ 어텐션 KV VRAM). 중간 반복에서는 호출자가 `ComposableKvCache::rewind_layer_sequence(&ctx, seq_id, layer_idx, new_len)`를 호출하여 비순환 레이어와 `seen_len`을 건드리지 않고 오직 `layer_idx`의 활성 토큰 항목만 되감고 덮어씁니다.

### 5.2 루프 추측 전략 (`SpecDraftStrategy`)

`crates/synop-serve/src/exec/spec_and_lora.rs`는 `SpecDraftStrategy`(내장 10종 전략)에 두 가지 루프 변형을 확장합니다.

- **`SpecDraftStrategy::SelfLoopDraft { draft_loops, target_loops, max_draft_tokens }`**: 단일 체크포인트 자기 추측 디코딩(`loop_draft`)으로, 저렴한 `draft_loops`에서 드래프트하고 `target_loops`에서 병렬 검증합니다(`1 <= draft_loops < target_loops`).
- **`SpecDraftStrategy::DLoopConfidenceGated { max_draft_loops, max_total_draft_tokens, log_prob_threshold_milli }`**: 부호 있는 밀리내트(millinats, `-500` millinats $= -0.5$ nats `SumLogProb`)를 사용하는 신뢰도 게이트 다중 스테이지 DLoop 드래프팅입니다.

#### `loop_draft` × NAVER `DLoop` 신뢰도 게이트 추측 검증 프로토콜

```mermaid
sequenceDiagram
    autonumber
    participant SCH as 서빙 스케줄러
    participant DRF as DLoop 드래프터 (k=1)
    participant KV as KV 및 GDP 상태
    participant TGT as 타깃 검증 (k=4)

    SCH->>KV: 드래프트 전 KV 길이 및 GDP 스냅샷
    SCH->>DRF: 스테이지 1 드래프트 (검증된 h, k=1)
    DRF-->>SCH: 토큰 t_1..t_a + probs + h_tilde
    Note over SCH,DRF: 게이트 통과: sum ln(q_i) >= tau (-0.5 nats) -> 루프 계속
    SCH->>DRF: 스테이지 2..M (h_tilde 전달, k=1)
    DRF-->>SCH: 체인 토큰 + h_tilde_M
    Note over SCH,DRF: sum ln(q_i) < tau 또는 M 도달 시 중단 (M-1회 검증 절감)
    SCH->>KV: 드래프트 KV 되감기 및 GDP 복원
    SCH->>TGT: 단일 배치 검증 (t_1..t_N, k=4)
    TGT-->>SCH: 검증 로짓 및 수용 접두사 L
    SCH->>KV: 수용된 L개 토큰 + 보너스 토큰 커밋
    Note over SCH,TGT: 전체 k=4 디코딩과 비트 단위 무손실 동등 출력
```

### 5.3 하드웨어 인지 루프 가속 엔진 (`synop-serve::exec::cross_loop`)

`crates/synop-serve/src/exec/cross_loop.rs`(`#![forbid(unsafe_code)]`)는 일곱 개의 협력 가속 축에 걸쳐 L2 상주 계획, 동적 정지 압축, 루프 스텝 리필, 대각선 웨이브프론트 폴딩, 사이클 정렬 KV 배칭, 그리고 닫힌 형태 루프라인 추정을 통합합니다.

```mermaid
flowchart TD
    subgraph MEM["축 1-2: L2 캐시 상주 및 피닝"]
        L2CAP["1. L0 CUDA L2 피닝 (StreamL2PinGuard)"]:::copper
        L2PLN["2. LoopedL2ResidencyPlanner (Whole/Micro)"]:::teal
    end

    subgraph BATCH["축 3-5: 폴딩 · CDB · 압축"]
        CDB["3. ContinuousDepthBatcher (k=0 리필)"]:::teal
        FOLD["4. LoopFoldPlanner (대각선 t+k=d)"]:::teal
        HALT["5. DynamicHaltingCompactor (ACT/Engram)"]:::teal
    end

    subgraph SPEC["축 6-7: 사이클 KV 및 루프 추측"]
        LCYC["6. LoopCacheCycleBatcher (Last/PerLoop)"]:::teal
        DLOOP["7. loop_draft x DLoop (k=1 체인 검증)"]:::copper
    end

    ROOF["LoopedTpsRooflineEstimator (HBM·TPS 추정)"]:::safe

    L2CAP --> L2PLN
    L2PLN -->|"피닝 / HBM 계획"| CDB
    L2PLN -->|"MicroLoop / 폴딩"| FOLD
    CDB --> HALT
    FOLD --> HALT
    HALT -->|"사이클 정렬 배치"| LCYC
    HALT -->|"드래프트 폭 (4/6/8)"| DLOOP
    LCYC --> ROOF
    DLOOP --> ROOF
```

#### GPU L2 상주 프로파일 및 `LoopedL2ResidencyPlanner`

| `GpuL2HardwareProfile` 프리셋 | 전체 L2 | 최대 영속 L2 | 안전 예산 ($\min(\text{persisting}, 0.9 \cdot \text{L2})$) | HBM 대역폭 | L2 대역폭 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`h100_sxm()`** (NVIDIA H100 SXM) | `50 MiB` | `38 MiB` | `38 MiB` | `3,350 GB/s` | `12,000 GB/s` |
| **`rtx_4090()`** (NVIDIA RTX 4090) | `72 MiB` | `54 MiB` | `54 MiB` | `1,008 GB/s` | `4,800 GB/s` |
| **`rtx_5090()`** (NVIDIA RTX 5090) | `96 MiB` | `72 MiB` | `72 MiB` | `1,792 GB/s` | `6,500 GB/s` |
| **`rtx_a6000_ada()`** (RTX 6000 Ada) | `96 MiB` | `72 MiB` | `72 MiB` | `960 GB/s` | `5,000 GB/s` |
| **`blackwell_b200()`** (Blackwell B200) | `126 MiB` | `96 MiB` | `96 MiB` | `8,000 GB/s` | `24,000 GB/s` |

커스텀 또는 런타임 프로브 GPU에는 `GpuL2HardwareProfile::from_hal_capabilities(&caps, hbm_gbps, l2_gbps)`를 사용합니다. `(hw, LoopedWorkingSetSpec)`가 주어지면 `LoopedL2ResidencyPlanner::plan`은 다음 전략 중 하나를 선택합니다.

1. `LoopedExecutionStrategy::L2PinnedWholeBlock`: 전체 양자화 코어 + 활성 전문가가 `safe_persisting_l2_budget()` 안에 들어가므로 루프 $2 \dots K$가 모두 L2 SRAM에서 적중합니다.
2. `LoopedExecutionStrategy::L2PinnedMicroLoop`: `supports_micro_loop == true`일 때 1~2레이어 마이크로 루프 청크를 L2에 고정합니다.
3. `LoopedExecutionStrategy::HbmBoundCrossLoopAndSelfSpec`: 작업 집합이 L2를 초과할 때 `draft_loops = 1`과 `l2_overflow_ratio`에 기반한 `recommended_verify_tokens`(`4`, `6`, 또는 `8`)를 권고합니다.

`LoopedL2Plan::try_pin_buffer(&ctx, buffer)`를 호출하면 피닝 계획을 곧바로 활성 Layer 0 `Option<StreamL2PinGuard>`로 변환합니다.

#### 스케줄링 · 압축 · 폴딩 · 루프라인 구성 요소

- **`DynamicHaltingCompactor` & `CrossLoopBatchScheduler`**: 서로 다른 루프 인덱스에 머물러 있는 활성 토큰들을 하나의 공유 가중치 GEMM 웨이브(`CrossLoopWave`)로 병합하고 `HaltDecision::{Continue, HaltedByAct, HaltedByBudget, SkippedByEngram}`를 평가합니다. 고신뢰 Engram N-gram 조회(`engram_confidence >= engram_skip_threshold`)는 루프 진입 직전에 즉시 `target_loops = min_loops`로 상한을 고정합니다.
- **`ContinuousDepthBatcher` (CDB)**: 생존 토큰이 동일 GEMM 웨이브 내에서 `loop + 1`로 진행하는 동안 비워진 실행 슬롯을 **루프 스텝 입도**로 `waiting_queue`에서 `loop = 0`으로 즉시 리필(`step_cdb_wave` → `CdbStepReport`, `CdbStats`)하여 반복 단위 파이프라인 버블을 제거합니다.
- **`LoopFoldPlanner`**: $t + k = d$를 만족하는 인과 대각선 웨이브프론트 `(token_idx = t, loop_idx = k)`를 스케줄링하며(선택적 `max_fold_width`), 인과 토큰 순서 $(t - 1, k) < (t, k)$와 루프 순서 $(t, k - 1) < (t, k)$를 모두 보존하면서 배치 크기 1에서도 순차 HBM 가중치 패스를 $T \cdot K$에서 $T + K - 1$로 감축합니다.
- **`LoopCacheCycleBatcher`**: 대기 중인 `LoopCacheTokenRole::{Draft, Verify}` 토큰을 `nearest_matching_cycle(loop_idx, cycle_period) = loop_idx % cycle_period`(또는 `from_recurrent_kv_mode(mode, max_loops)`를 통해 `LastLoop`은 `cycle_period = 1`, `PerLoop`은 `K`)로 정렬하여 단일 HBM 가중치 읽기를 공유하는 공동 실행 `LoopCacheAlignedBatch` 패스로 묶습니다.
- **`LoopedTpsRooflineEstimator`**: L2 피닝, 크로스 루프 배칭, 자기 추측, 잠재 CoT 토큰 절감 전반에 걸쳐 `naive_hbm_bytes_per_tok`, `optimized_hbm_bytes_per_tok`, `hbm_traffic_speedup`, `estimated_decode_tps`, `time_to_solution_speedup`을 계산하는 닫힌 형태 하드웨어 루프라인 추정기(`estimate(&LoopedRooflineInput)` → `LoopedRooflineReport`)입니다.

---

## 6. Layer 6 탄성 깊이 증류 (`synop-framework::distill::depth_distillation`)

탄성 깊이 증류(Elastic Depth Distillation)는 비-RL 증류를 `rl::trainers`에 섞지 않고 Layer 6의 엄격한 **비-RL** `distill::` 모듈(`crates/synop-framework/src/distill/depth_distillation.rs`) 내부에 위치하며, `synop-framework`의 **24번째 라이브 트레이너** 역할을 수행합니다.

### 6.1 스케줄 (`DepthDistillationMode`) 및 설정 (`DepthDistillationConfig`)

`depth_ladder_schedule(max_loops, mode)`는 $K_{\max} \ge 2$에 대해 표준 `(student_depth, teacher_depth)` 쌍을 생성합니다.

- **`DepthDistillationMode::Ladder`** *(기본값)*: 각 얕은 깊이가 바로 인접한 더 깊은 이웃으로부터 증류되도록 $k \in \{1, \dots, K_{\max} - 1\}$에 대해 `(k, k + 1)` 쌍을 구성하고, 깊이 $K_{\max}$는 선택적 고정 기준 앵커(`anchor_kl_weight`, 기본값 `0.05`)로 정규화합니다.
- **`DepthDistillationMode::TopTeacher`**: 모든 얕은 깊이 $k \in \{1, \dots, K_{\max} - 1\}$에 대해 `(k, K_max)` 쌍을 구성합니다.

기본 `DepthDistillationConfig`: `max_loops = 4`, `temperature = 1.0`, `mode = Ladder`, `divergence = OpdDivergenceKind::ForwardKl`(`ReverseKl`, `GeneralizedJsd { beta }`, `SkewKl { alpha }` 추가 지원), `kl_weight = 1.0`, `ce_weight = 0.0`, `anchor_kl_weight = 0.05`.

### 6.2 정확한 `f64` 목적함수, 기울기 및 `loop_draft` 수용 지표

학생 로짓 $z_S$, 고정 교사 로짓 $z_T$, 선택적 고정 앵커 로짓 $z_A$, 선택적 정답 토큰 $y$, 그리고 온도 $T > 0$에 대해 `depth_distillation_step`은 정확한 `f64` 손실과 해석적 기울기 $\partial \mathcal{L}_{\text{total}} / \partial z_S$를 계산합니다.

$$\mathcal{L}_{\text{total}} = w_{\text{kl}} \cdot T^2 \, D\!\left(p_T^{(T)},\, p_S^{(T)}\right) + w_{\text{ce}} \left(-\ln p_S^{(1)}(y)\right) + w_{\text{anc}} \, \mathrm{KL}\!\left(p_A^{(1)} \,\|\, p_S^{(1)}\right)$$

손실 및 `d_student_logits`와 함께 모든 `DepthDistillationStepOutput`은 `loop_draft`의 정확한 이론적 1토큰 자기 추측 수용 확률을 보고합니다.

$$p_{\text{accept}} = \sum_{v} \min\!\left(p_T^{(1)}(v),\, p_S^{(1)}(v)\right) = 1 - \frac{1}{2}\sum_{v}\left|p_T^{(1)}(v) - p_S^{(1)}(v)\right| \in [0, 1]$$

`DepthDistillationTrainer::step_multi_depth`는 교사 깊이에 stop-gradient를 적용한 채 전체 $K_{\max} - 1$개 쌍을 평가하고 깊이 $K_{\max}$에 앵커/CE 정규화를 적용하여 `DepthDistillationBatchReport`(`per_depth_grads`, `mean_self_spec_accept_prob`, `top1_match_rate`, `depth_distill/*` 메트릭)를 반환하며, 누적 `per_depth_mean_kl()` 및 `per_depth_mean_accept_prob()` 통계를 갱신합니다.

---

## 7. 외부 `SynOP-Serve` 플랫폼: NVIDIA Nemotron Dory 2.0 (`dory2`)

SynOP의 `INV-5` 아키텍처 경계에 따라 모델 특화 서빙 엔진은 `SynOP/crates/` 외부의 독립 **`SynOP-Serve`**(`synop-llm-serve`)에 배치되어 상단의 모델 비종속 프리미티브들을 소비합니다.

```mermaid
flowchart LR
    IN["14개 입력 레이어 (H=3072 · I=12288)"]:::slate
    COND["Dory2LoopConditioner (k=1..K, AdaLN)"]:::copper

    subgraph CORE["24개 공유 순환 코어 (x K 루프)"]
        GDP["Gated DeltaProduct (Conv1d -> GDP n_h=3)"]:::teal
        GQA["FullAttention (NoPE GQA, Hq=24 · Hkv=8)"]:::teal
        MLP["Squared-ReLU MLP (AdaLN 변조)"]:::teal
    end

    UPD["Adaptive-Delta 갱신 (K=4 또는 ACT)"]:::copper
    KV["RecurrentKvCacheMode (PerLoop/LastLoop)"]:::safe
    OUT["14개 출력 레이어 (Vocab=131,072)"]:::slate

    IN --> COND
    COND -->|"AdaLN-RMSNorm"| GDP
    COND -->|"AdaLN-RMSNorm"| GQA
    COND -->|"AdaLN-RMSNorm"| MLP
    GDP --> UPD
    GQA --> UPD
    MLP --> UPD
    GQA <-->|"rewind_layer_seq"| KV
    UPD -->|"loop == K"| OUT
```

- **아키텍처 (`dory2` / `Dory2ForCausalLM`, 4B 공식 레이아웃)**: 평면 레이어 인덱스를 공유하는 3개의 순차 구간 — **14개 입력 레이어**, **24개 공유 순환 레이어**(`n_recurrent_loops = 4`, `adaln_rmsnorm` + `adaptive_delta_state_update` 위의 `Dory2LoopConditioner`, `Dory2AdaLn`, `Dory2LoopSeam`, `Dory2StateUpdate`로 조건화), 그리고 **14개 출력 레이어**(`vocab = 131,072`, `H = 3072`, `I = 12,288`, `cond_dim = 256`)로 구성됩니다.
- **하이브리드 레이어 조합 (`Dory2LayerKind`)**:
  - `LinearAttention`: Gated DeltaProduct(GDP) 선형 RNN(`causal_conv1d_silu` 커널 4 → $n_h = 3$, `allow_neg_eigval = true`, `H_k = 8`, `H_v = 96`, `D_k = 64`, `D_v = 32`의 `gated_deltaproduct_recurrence` → `rmsnorm_gated`).
  - `FullAttention`: 모든 `ComposableKvCache` 모드 및 코덱 위에서 실행되는 Grouped-Query Attention(NoPE 기본, 선택적 RoPE, `H_q = 24`, `H_kv = 8`, `D = 128`).
  - `Mlp`: 독립형 Squared-ReLU MLP(`down_proj(relu(up_proj(x))^2)`).
- **서빙 가속**: `RecurrentKvCacheMode::PerLoop`과 `RecurrentKvCacheMode::LastLoop`(중간 순환 KV를 `ComposableKvCache::rewind_layer_sequence`로 되감고 스텝 이전 GDP 스냅샷을 복원하여 최종 루프만 커밋)을 모두 지원하며, 단일 체크포인트 `loop_draft` × NAVER `DLoop` 비트 단위 무손실 자기 추측 디코딩과 CDB / LoopFold / L2 피닝 스케줄링을 제공합니다.

---

## 8. 종단간 실행 흐름 및 7개 언어 동등성

```mermaid
sequenceDiagram
    autonumber
    participant HAL as L0 synop-hal
    participant CMP as L1 synop-compute
    participant NN as L3 DLoop 드래프터
    participant SRV as L5 synop-serve
    participant DST as L6 DepthDistill

    HAL->>CMP: StreamL2PinGuard로 순환 코어 가중치 L2 고정
    SRV->>CMP: CDB / LoopFold 웨이브 -> GDP + AdaLN + Adaptive-Delta
    CMP-->>NN: 은닉 상태 및 DraftProposal.final_hidden 전달
    NN->>NN: dloop_stage_confidence >= tau -> 스테이지 s+1 체이닝
    NN-->>SRV: DLoopLoopedProposal -> 타깃 검증 및 LastLoop 되감기
    SRV-->>DST: 다중 깊이 로짓 (깊이 1..K_max)
    DST-->>HAL: d_student_logits 및 self_spec_accept_prob 산출
```

| 언어 | L1 하이브리드 루프 연산 (`GDP` / `AdaLN` / `Adaptive-Delta`) | L3/L5 `DLoop` 및 순환 KV 정책 | L6 탄성 깊이 증류 |
| :--- | :--- | :--- | :--- |
| **Rust** | `synop_compute::{gated_deltaproduct_recurrence, adaln_rmsnorm, adaptive_delta_state_update}` | `synop_nn::{DLoopSpeculativeDrafter, dloop_stage_confidence, compute_dloop_loop_aware_loss}`, `synop_serve::{RecurrentKvCacheMode, LoopedL2ResidencyPlanner, ContinuousDepthBatcher, LoopFoldPlanner, LoopCacheCycleBatcher, LoopedTpsRooflineEstimator}` | `synop_framework::distill::{DepthDistillationTrainer, DepthDistillationConfig, DepthDistillationMode, depth_distillation_step, depth_ladder_schedule}` |
| **Python** *(제로-NumPy)* | `synop.compute.{gated_deltaproduct_recurrence, adaln_rmsnorm, adaptive_delta_state_update}` | `synop.nn.dloop_stage_confidence`, `synop.serve.recurrent_kv_effective_slots` | `synop.distill.depth_distillation_step` |
| **TypeScript** *(Node-API v9)* | `compute.{gatedDeltaProductRecurrence, adalnRmsnorm, adaptiveDeltaStateUpdate}` | `nn.dloopStageConfidence`, `serve.recurrentKvEffectiveSlots` | `framework.depthDistillationStep` |
| **C99** (`synop_c_*.h`) | `synop_compute_gated_deltaproduct_recurrence`, `synop_compute_adaln_rmsnorm`, `synop_compute_adaptive_delta_state_update` | `synop_nn_dloop_stage_confidence`, `synop_serve_recurrent_kv_effective_slots` | `synop_distill_depth_step` (`SynopDepthDistillationResult`) |
| **C++20** (`synop/*.hpp`) | `synop::compute::{gated_deltaproduct_recurrence, adaln_rmsnorm, adaptive_delta_state_update}` | `synop::nn::dloop_stage_confidence`, `synop::serve::recurrent_kv_effective_slots` | `synop::rl::depth_distillation_step` |
| **C# / .NET 8** | `Compute.{GatedDeltaProductRecurrence, AdaLnRmsNorm, AdaptiveDeltaStateUpdate}` | `Nn.DLoopStageConfidence`, `Serve.RecurrentKvEffectiveSlots` | `Rl.DistillDepthStep` |
| **Java 23** *(Panama FFM)* | `Compute.{gatedDeltaProductRecurrence, adalnRmsnorm, adaptiveDeltaStateUpdate}` | `Nn.dloopStageConfidence`, `Serve.recurrentKvEffectiveSlots` | `Rl.distillDepthStep` |
| **Go 1.22+** *(cgo, 101개 C99 심볼)* | `synop.{GatedDeltaProductRecurrence, AdalnRmsnorm, AdaptiveDeltaStateUpdate}` | `synop.DLoopStageConfidence`, `synop.RecurrentKvEffectiveSlots` | `synop.DepthDistillationStep` |

:::details C99 ABI 고정 레이아웃 POD, 함수 및 열거형 태그 상수
| 심볼 / 상수 | 정확한 크기 / 값 | 헤더 | 의미 |
| :--- | :---: | :--- | :--- |
| `SynopDepthDistillationResult` | `56 B` (`align 8`) | `synop_c_rl.h` | `kl_loss`, `ce_loss`, `anchor_kl_loss`, `total_loss`, `self_spec_accept_prob`, `student_depth`, `teacher_depth`, `teacher_student_top1_match`, `_pad[7]` |
| `SYNOP_NN_DLOOP_*` | `0..2` (`SUM_LOG_PROB`, `MEAN_LOG_PROB`, `PRODUCT_PROB`) | `synop_c_nn.h` | `synop_nn_dloop_stage_confidence`용 `uint32_t` 메트릭 태그 |
| `SYNOP_SERVE_RECURRENT_KV_*` | `0..1` (`PER_LOOP`, `LAST_LOOP`) | `synop_c_serve.h` | `synop_serve_recurrent_kv_effective_slots`용 `uint32_t` 모드 태그 |
| `SYNOP_DISTILL_MODE_*` | `0..1` (`LADDER`, `TOP_TEACHER`) | `synop_c_rl.h` | `synop_distill_depth_step`용 `uint32_t` 깊이 페어링 모드 |
| `SYNOP_DISTILL_DIV_*` | `0..3` (`FORWARD_KL`, `REVERSE_KL`, `JENSEN_SHANNON`, `SKEW_KL`) | `synop_c_rl.h` | `synop_distill_depth_step`용 `uint32_t` 발산(divergence) 태그 |
| `synop_compute_gated_deltaproduct_recurrence` | C99 함수 | `synop_c_compute.h` | 하우스홀더 GDP 순환 커널(`allow_neg_eigval` 플래그 + 인플레이스 `state_inout`) |
| `synop_compute_adaln_rmsnorm` | C99 함수 | `synop_c_compute.h` | 브로드캐스트 가능한 `scale` / `shift`를 적용하는 AdaLN 변조 RMSNorm |
| `synop_compute_adaptive_delta_state_update` | C99 함수 | `synop_c_compute.h` | 게이트 기반 적응형-델타 루프 경계 상태 보간 |
| `synop_nn_dloop_stage_confidence` | C99 함수 | `synop_c_nn.h` | 정확한 `f64` 누적 DLoop 스테이지 신뢰도 점수 |
| `synop_serve_recurrent_kv_effective_slots` | C99 함수 | `synop_c_serve.h` | `PerLoop`(`max_loops`) vs `LastLoop`(`1`) KV 슬롯 수 산출 |
| `synop_distill_depth_step` | C99 함수 | `synop_c_rl.h` | 단일 `(student_depth, teacher_depth)` 증류 손실, `d_student_logits` 및 `self_spec_accept_prob` 계산 |
:::

---

## 9. 핵심 참고 논문 및 구현 객체 매핑

루프 트랜스포머, 순환 깊이 추론, DLoop 추측 디코딩, 그리고 깊이 증류의 상세한 이론 분석은 [논문 레퍼런스 백과사전: 루프 모델 · Mobius · 추측 디코딩](papers-looped-models-mobius-and-speculative.html) 및 [논문 레퍼런스 백과사전: RL · 정렬 · 증류 · RLCD](papers-rl-alignment-distillation-and-rlcd.html)에서 확인할 수 있습니다.

| SynOP 구현 객체 / 함수 | 계층 | 핵심 원천 논문 | 출처 / arXiv |
| :--- | :---: | :--- | :--- |
| `depth_distillation_step` ($T^2$ 온도 스케일 소프트 타깃 증류) | L6 | Hinton, Vinyals & Dean (2015), *Distilling the Knowledge in a Neural Network* | `arXiv:1503.02531` |
| `DynamicHaltingCompactor`, `HaltDecision::HaltedByAct` | L5 | Graves (2016), *Adaptive Computation Time for Recurrent Neural Networks* | `arXiv:1603.08983` |
| 가중치 공유 깊이 순환 블록 및 토큰별 적응 정지 기반 | L3/L5 | Dehghani, Gouws, Vinyals, Uszkoreit & Kaiser (2019), *Universal Transformers* | ICLR 2019 · `arXiv:1807.03819` |
| `SpecDraftStrategy::SelfLoopDraft`, `p_accept` 무손실 추측 검증 | L5/L6 | Leviathan, Kalman & Matias (2023), *Fast Inference from Transformers via Speculative Decoding* | ICML 2023 Oral · `arXiv:2211.17192` |
| 잠재 공간 순환 깊이 테스트 타임 연산 스케일링 (Huginn) | L5 | Geiping, Goldstein et al. (2025), *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* | `arXiv:2502.05171` |
| `gated_deltaproduct_recurrence` (랭크-$n_h$ 일반화 하우스홀더 전이) | L1 | Siems, Carstensen, Zela, Hutter, Pontil & Grazzi (2025), *DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products* | NeurIPS 2025 · `arXiv:2502.10297` |
| `ContinuousDepthBatcher`, `step_cdb_wave`, `CdbStepReport` | L5 | Schwethelm et al. (2026), *Depth-adaptive Inference of Looped Language Models via Continuous Depth Batching* | `arXiv:2608.09444` |
| `DLoopSpeculativeDrafter<D>`, `dloop_stage_confidence`, `compute_dloop_loop_aware_loss`, `DLoopConfidenceGated` | L3/L5 | Gu, Heo, Jun, Kang, Lee, Yun & Han / NAVER AI Lab (2026), *DLoop: Looped Speculative Decoding* | ICLR 2027 · `arXiv:2610.07659` |
| `adaln_rmsnorm`, `adaptive_delta_state_update`, `RecurrentKvCacheMode::LastLoop`, `DepthDistillationTrainer`, 외부 `Dory2ForCausalLM` | L1/L5/L6 | Ladhak et al. / NVIDIA Nemotron Labs (2026), *One Model to Loop Them All: Elastic Latent Recurrence for Language Models* | `arXiv:2610.12582` |
| `LoopFoldPlanner` (인과 대각선 $t + k = d$ 웨이브프론트 폴딩) | L5 | Song et al. (2026), *LoopFold: Parallelizing Recurrent Depth in Looped Transformers* | `arXiv:2610.35556` |
| `LoopCacheCycleBatcher`, `LoopCacheTokenRole`, `LoopCacheAlignedBatch` | L5 | Fu, Huang, Qiu, Wei, Tang, Wang & Li (2026), *LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers* | `arXiv:2611.24301` |

---

**관련 가이드**: [03 — 코어 스택: HAL, Compute, NN & 도메인](../guides/03-core-stack-compute-nn-domains.html) · [04 — 모델 및 고처리량 서빙](../guides/04-models-and-serving.html) · [05 — 범용 RL 및 사후 학습](../guides/05-universal-rl-and-post-training.html) · [08 — 다중 언어 네이티브 연동 및 게임·모바일 엔진](../guides/08-polyglot-interop-and-engines.html) · [보정된 System-1 의사결정과 RLCD](calibrated-decisions-and-rlcd.html) · [논문 레퍼런스 백과사전: 루프 모델 · Mobius · 추측 디코딩](papers-looped-models-mobius-and-speculative.html)
