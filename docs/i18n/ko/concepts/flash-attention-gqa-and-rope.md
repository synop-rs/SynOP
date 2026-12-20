# FlashAttention, GQA, RoPE란 무엇인가?

:::tldr
- **목표** | `synop-compute`와 `synop-translate`에서 FlashAttention 온라인 소프트맥스 타일링, GQA/MQA KV 헤드 공유, interleaved 대 split-half RoPE 레이아웃을 이해합니다.
- **파이프라인** | `Q/K/V` -> `rope` (또는 `rope_interleaved_to_half_f32`) -> `FlashAttnTileConfig` / `paged_attention_splitk` -> 정확한 LSE 병합
- **보장** | $O(N^2)$ 대신 $O(N)$ HBM 메모리, `SdpaFallback`부터 `Fa4BlackwellTcgen05Tmem`까지 하드웨어 맞춤 타일 스케줄, 조용한 RoPE 레이아웃 불일치 차단.
:::

---

## 1. 현대 트랜스포머 어텐션의 세 기둥

표준 어텐션은 느린 고대역폭 메모리(HBM)에 전체 $S \times S$ 점수 행렬을 구체화합니다. 시퀀스가 길어질수록 연산량보다 메모리 대역폭이 실행 시간을 지배합니다.

SynOP은 메모리 대역폭을 줄이고 가중치 호환성을 지키기 위해 세 가지 기법을 결합합니다. **FlashAttention 온라인 소프트맥스 타일링**, **그룹 쿼리 어텐션(GQA/MQA)**, **회전 위치 임베딩(RoPE)**입니다.

:::cards
@card [타일링] FlashAttention (`flash_attn_port.rs`)
빠른 SRAM/공유 메모리 안에서 $Q$를 `br`로, $K, V$를 `bc`로 타일링해 $S \times S$ 행렬이 HBM에 내려가지 않게 합니다. `FlashAttnTileConfig`로 세대별 스케줄(`Fa1Tiled`, `Fa2WarpMma`, `Fa2Sm120BlockScaled`, `Fa3HopperWgmmaTma`, `Fa4BlackwellTcgen05Tmem`)을 선택합니다.

@card [서빙] GQA · PagedAttention (`serving_attn.rs`)
적은 수의 KV 헤드($H_{kv}$)를 여러 쿼리 헤드($H_q$, `h_q % h_kv == 0`)가 공유합니다. `paged_attention_splitk`는 비연속 KV 페이지 위에서 정확한 FP32 온라인 소프트맥스와 LSE(log-sum-exp) 리덕션으로 Split-K FlashDecoding을 수행합니다.

@card [가변 길이] Varlen · Cascade (`serving_attn.rs`)
`flash_attn_varlen`은 `cu_seqlens_q`/`cu_seqlens_k`로 패딩 없이 가변 길이 시퀀스를 묶어 처리합니다. `cascade_merge_lse`는 2단계 LSE 연산으로 공유 프리픽스와 서픽스 블록을 오차 없이 병합합니다.

@card [위치] RoPE · 레이아웃 변환
`synop-compute::ops::rope`는 `[B, H, S, D]`(`D` 짝수) 위에서 NeoX split-half 회전을 계산합니다. `synop-translate`는 Meta 체크포인트 변환용 `rope_interleaved_to_half_f32`와 `rope_half_to_interleaved_f32`를 제공합니다.
:::

```mermaid
flowchart TD
    subgraph IN["어텐션 입력"]
        QKV["Q [B, H_q, S, D], K/V [B, H_kv, S, D]<br/>GQA 그룹 g = H_q / H_kv"]:::copper
        PERM["가중치 로더 (synop-translate)<br/>rope_interleaved_to_half_f32()"]:::copper
    end

    subgraph ATTN["synop-compute 어텐션 경로"]
        ROPE["rope() — NeoX Split-Half<br/>theta, pos_offset, [B, H, S, D]"]:::teal
        TILE["FlashAttnTileConfig::for_profile()<br/>BR x BC SRAM 타일 + 온라인 소프트맥스"]:::teal
        PAGED["paged_attention_splitk()<br/>F32 / INT8 / FP8_E4M3FN KV 페이지"]:::teal
    end

    subgraph OUT["정확한 출력 및 리덕션"]
        LSE["타일별 (m, l, O) 및 LSE 병합<br/>O = sum(alpha_i * O_i)"]
    end

    PERM --> ROPE
    QKV --> ROPE
    ROPE --> TILE --> LSE
    ROPE --> PAGED --> LSE
```

---

## 2. FlashAttention: 온라인 소프트맥스 타일링

단순 스케일드 닷프로덕트 어텐션은 점수 행을 두 번 훑어야 합니다. 최댓값 $m$을 찾는 패스와 $\exp(s_j - m)$으로 정규화하는 패스입니다.

FlashAttention은 키/값 타일 $(K_t, V_t)$를 스트리밍하며 두 패스를 한 번으로 합칩니다. 스케일된 로짓 $S_t = Q_i K_t^\top / \sqrt{d}$마다 누적 최댓값 $m$, 정규화 상수 $\ell$, 비정규화 출력 $\tilde{O}$를 갱신합니다:

$$
m_{\text{new}} = \max(m, \max(S_t)), \qquad
\ell_{\text{new}} = e^{m - m_{\text{new}}}\,\ell + \sum \exp(S_t - m_{\text{new}})
$$

$$
\tilde{O}_{\text{new}} = e^{m - m_{\text{new}}}\,\tilde{O} + \exp(S_t - m_{\text{new}})\,V_t, \qquad
O = \tilde{O} / \ell
$$

행마다 스칼라 $\mathrm{LSE} = m + \ln \ell$을 저장하면 파티션 간 결합 법칙이 성립합니다. `serving_attn.rs`의 `paged_attention_splitk`와 `cascade_merge_lse`가 바로 이 불변식을 그대로 사용합니다.

:::compare
@col bad 단순 구체화 어텐션 + MHA
- 전체 `[B, H, S, S]` 어텐션 행렬을 HBM에 써서 $O(S^2)$ 메모리를 소비합니다.
- 모든 쿼리 헤드마다 KV 캐시를 복제($H_{kv} = H_q$)해 디코드 시 VRAM을 소진합니다.
- 혼합 길이 프롬프트를 배치 최장 길이에 맞춰 패딩하므로 FLOPs를 낭비합니다.
- Meta interleaved와 HF split-half RoPE가 섞여도 오류 없이 로짓만 조용히 망가집니다.

@col good SynOP FlashAttention + GQA + 정확한 RoPE
- 온라인 소프트맥스로 `br x bc` 타일을 SRAM에 스트리밍해 HBM 사용량을 $O(S)$로 유지합니다.
- GQA/MQA에서 `h_q % h_kv == 0`을 강제해 KV 캐시 트래픽을 $H_q / H_{kv}\times$ 줄입니다.
- `cu_seqlens_q`/`cu_seqlens_k`로 가변 길이를 패킹하고 즉석 `Int8PerToken` / `Fp8E4M3PerToken` 역양자화를 지원합니다.
- 명시적인 `rope_interleaved_to_half_f32` / `rope_half_to_interleaved_f32` 변환기로 레이아웃 일치를 보장합니다.
:::

---

## 3. 그룹 쿼리 어텐션(GQA/MQA)과 RoPE 레이아웃

**그룹 쿼리 어텐션(GQA)**은 각 KV 헤드 $h_{kv}$를 $g = H_q / H_{kv}$개의 쿼리 헤드 그룹에 연결합니다. $g = 1$이면 멀티 헤드 어텐션(MHA), $H_{kv} = 1$이면 멀티 쿼리 어텐션(MQA)입니다.

**회전 위치 임베딩(RoPE)**은 각 헤드 벡터의 좌표 쌍을 위치 의존 각도로 회전시켜 내적이 상대 거리 $p - q$를 인코딩하게 만듭니다:

$$
\theta_i = \text{base}^{-2i / D}, \qquad
\begin{pmatrix} x'_a \\ x'_b \end{pmatrix} =
\begin{pmatrix} \cos(p\theta_i) & -\sin(p\theta_i) \\ \sin(p\theta_i) & \cos(p\theta_i) \end{pmatrix}
\begin{pmatrix} x_a \\ x_b \end{pmatrix}
$$

좌표 쌍 인덱스 $(a, b)$는 프레임워크마다 다르므로 규약이 어긋나면 정확도가 조용히 무너집니다:
- **Meta interleaved**: 인접 원소 $(2i,\; 2i+1)$, 즉 $(\mathrm{re}_0, \mathrm{im}_0, \mathrm{re}_1, \mathrm{im}_1, \dots)$를 짝짓습니다.
- **HuggingFace / NeoX split-half**: $(i,\; i + D/2)$를 짝짓는 방식이며 `synop-compute::ops::rope`의 기본 레이아웃입니다.

:::steps
#### 1. 하드웨어 맞춤 어텐션 세대 선택
`FlashAttnTileConfig::for_profile`이 `GpuArchProfile`을 검사해 `Fa4BlackwellTcgen05Tmem`(SM100), `Fa3HopperWgmmaTma`(SM90), `Fa2Sm120BlockScaled`(SM120), `Fa2WarpMma`(SM80+), 또는 `Fa1Tiled` / `SdpaFallback`을 선택합니다.

#### 2. 로드 시점에 RoPE Q/K 가중치 검증 또는 치환
Meta interleaved 순서의 체크포인트는 NeoX split-half `rope()`로 들어가기 전에 `rope_interleaved_to_half_f32`(`synop-translate`, `synop-ffi`, `synop-node` 제공)로 치환합니다.

#### 3. 쿼리 헤드를 공유 KV 페이지에 매핑
디코드 단계에서 `paged_attention_splitk`는 `block_tables`와 `context_lens`를 통해 물리 KV 블록을 읽으며 `1 <= head_dim <= 256`과 `h_q % h_kv == 0`을 강제합니다.

#### 4. 정확한 LSE로 스플릿과 공유 프리픽스 병합
`num_splits > 1`이거나 프롬프트가 프리픽스 캐시를 공유할 때, 온라인 LSE 리덕션이 근사 오차 없이 부분 출력을 결합합니다.
:::

---

## 4. 타일 스케줄 및 서빙 레퍼런스

:::details `FlashAttnTileConfig` 세대별 매트릭스 (`flash_attn_port.rs`)
| 변형 | 타일 (`br x bc`) | 워프 / 스테이지 | 핵심 하드웨어 기능 | 엔트리 심볼 |
| :--- | :--- | :--- | :--- | :--- |
| `Fa4BlackwellTcgen05Tmem` | `128 x 128` | `8` / `4` | `TMA`, `tcgen05` TMEM, FP8/NVFP4 KV | `synop_fa4_blackwell_sm100_fwd` |
| `Fa3HopperWgmmaTma` | `128 x 64` | `8` / `3` | `TMA`, Hopper `wgmma`, FP8 KV | `synop_fa3_hopper_async_fwd` |
| `Fa2Sm120BlockScaled` | `64 x 64` | `4` / `2` | `TMA`, 블록 스케일 MMA, FP8/NVFP4 KV | `synop_fa2_sm120_blockscaled_fwd` |
| `Fa2WarpMma` | `64 x 64` (SM80) / `64 x 32` | `4` / `2` | `cp.async`, 워프 MMA, 선택적 FP8 KV | `synop_fa2_warp_mma_smem_fwd` |
| `Fa1Tiled` | `32 x 32` | `4` / `1` | 공유 메모리 타일링 | `synop_fa1_tiled_smem_fwd` |
| `SdpaFallback` | `16 x 16` | `1` / `1` | 범용 폴백 | `synop_fa1_tiled_smem_fwd` |
:::
