# 시퀀스 믹싱과 어텐션 아키텍처

:::tldr
- **해결하는 문제** | `S × S` 소프트맥스 어텐션의 `HBM` 메모리·KV 캐시 병목, `RoPE` 레이아웃 불일치, 그리고 시퀀스 믹서를 LLM 자기회귀 Softmax 어텐션 하나로만 고정하는 아키텍처 한계.
- **통합 설계** | SynOP은 **`SequenceMixer` SPI** 아래 **Softmax 어텐션(`UniversalAttention`) · `O(1)` 상태 선형 어텐션(`LinearAttention` 8종) · 상태 공간 모델(`SsmBlock`)**을 동등한 피어로 통합하고, **비전·멀티모달·3D 기하 어텐션(`spatial_attn.rs` · `multimodal_gen.rs` · `bio_attn.rs`)**을 조합형 블록으로 확장합니다.
- **런타임 · 언어 지원** | Softmax 경로는 타일링 온라인 소프트맥스로 `HBM` 메모리 $O(S^2) \to O(S)$ 및 `GQA`/`MLA` KV 절감; 선형 어텐션·`SSM` 경로는 추론 상태 메모리 $O(1)$ 고정; 코어 시퀀스 믹서(`UniversalAttention` · `LinearAttention` · `HybridSequenceBlock` · `SsmBlock`)와 도메인 어텐션·멀티모달 생성 10종(`SwinWindowAttention` · `AxialAttention` · `MMDiTBlock` · `AudioVisualSyncBlock` · `CausalConv3d` · `ConvTranspose1d` · `SnakeActivation` · `TriangleAttention` · `TriangleMultiplicativeUpdate` · `InvariantPointAttention`) 모두 **6개 개발용 언어(Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23/Kotlin)**에서 동일 ABI로 실행됩니다.
:::

---

## 1. 먼저 알아둘 핵심 용어

- **시퀀스 믹서 (Sequence Mixer)**: 토큰·패치·프레임·원자 등 입력 요소들 사이에 정보를 교환하는 층의 통칭입니다. 전통적인 Softmax 어텐션뿐 아니라 **선형 어텐션(Linear Attention)**, **상태 공간 모델(`SSM`)**, **공간·기하 어텐션**이 모두 이 범주에 속합니다.
- **`HBM` vs `SRAM`과 온라인 소프트맥스 (`LSE`)**: GPU의 큰 외부 메모리(**`HBM`**, 수십 GB, 상대적으로 느림)와 칩 내부 고속 메모리(**`SRAM`**, 수십~수백 KB, 수십 배 빠름)의 속도 격차가 Softmax 어텐션의 핵심 병목입니다. 점수 행 전체를 `HBM`에 쓰지 않고 `br × bc` 타일 단위로 `SRAM`에 올리며 최댓값 `m`과 합계 `l`을 누적 보정하는 기법이 **온라인 소프트맥스(`FlashAttention`)**이며, 행별 요약값 **`LSE = m + ln(l)`**을 유지하면 분할·링·프리픽스 병합 결과를 오차 없이 합칠 수 있습니다.
- **`MHA` / `GQA` / `MQA` / `MLA`**:
  - **`MHA` / `GQA` / `MQA`**: `Q` 헤드가 `K/V` 헤드를 1:1(`MHA`), 그룹 단위(`GQA`, $g = H_q / H_{kv}$), 또는 전체 단일 공유(`MQA`)하는 투영 방식입니다.
  - **`MLA` (Multi-Head Latent Attention)**: `DeepSeek-V2/V3/R1`처럼 `Q`와 `KV`를 저랭크 잠재 공간으로 압축해 저장·복원해 KV 캐시 메모리를 크게 줄입니다.
- **선형 어텐션 (Linear Attention)과 델타 규칙 (`DeltaNet` / `GDN` / `KDA` / `Mamba-2 SSD`)**: Softmax를 제거하고 고정 크기 행렬 상태 $S_t \in \mathbb{R}^{D_k \times D_v}$를 순환 갱신해 **시간 복잡도 $O(T)$, 추론 메모리 $O(1)$**을 달성하는 시퀀스 믹서입니다. 단순 가산형(`StandardLinear`·`RetNet`·`GLA`·`Mamba-2 SSD`)과, 기존 기억을 지우고 덮어쓰는 **Householder 델타 규칙**(`DeltaNet`·`GDN`·`GDN-2`·`KDA`)으로 나뉩니다.
- **상태 공간 모델 (`SSM`, State Space Model)**: 제어 이론의 연속·이산 상태 방정식 $h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t$, $y_t = C_t h_t$로 긴 시퀀스를 고정 크기 상태 벡터에 압축해 선형 시간으로 처리하는 모델입니다(`Mamba` / `Mamba-2`).
- **`RoPE` / `M-RoPE` / `ALiBi` / `RelativeBias2D`**:
  - **`RoPE`**: 헤드 벡터를 둘씩 짝지어 위치 각도로 회전시킵니다. **Meta `interleaved`**는 `(2i, 2i+1)`, **HF/NeoX `split-half`**는 `(i, i + D/2)`를 짝짓습니다.
  - **`M-RoPE` (`MultiAxisRope`)**: `head_dim`을 `(t, h, w)` 세 축으로 나눠 비디오·멀티모달 좌표를 회전시킵니다.
  - **`ALiBi`**는 거리에 비례하는 음의 선형 편향을, **`RelativeBias2D`**는 2D 윈도우 내 상대 좌표 `(Δy, Δx)`에 대응하는 학습 가능 바이어스 테이블을 점수에 더합니다.
- **도메인 특화 어텐션 (비전 · 멀티모달 생성 · 3D 기하)**:
  - **Swin Window / Axial / Deformable (`MSDeformAttn`)**: 2D/3D 격자의 $O((HW)^2)$ 비용을 국소 윈도우 분할(`W-MSA`/`SW-MSA`), 축 분해(행·열·시간), 또는 학습 가능 다중 스케일 좌표 샘플링으로 줄입니다.
  - **`MMDiT` & 오디오-비디오 동기화**: 이미지·비디오·오디오 스트림과 조건 스트림이 독립된 `AdaLN-Zero`·`QKV`·`QK-RMSNorm`을 유지하면서 시퀀스를 결합해 공동 양방향 어텐션을 수행합니다(`SD3`/`Flux`/`Veo`).
  - **`IPA` (Invariant Point Attention) & Triangle Attention**: 단백질 접힘(`AlphaFold2/3`·`RFdiffusion`)에서 각 잔기의 3D 강체 프레임 $T_i = (R_i, t_i)$ 위 3D 포인트 거리와 2D 쌍(Pair) 삼각 일관성을 결합해 **`SE(3)`-불변** 어텐션을 계산합니다.

---

## 2. 일반화된 시퀀스 믹싱 · 어텐션 설계 공간: 6가지 직교 축

LLM의 `Causal + GQA + 1D RoPE + FlashAttention`은 **시퀀스 믹싱 설계 공간의 한 조합**일 뿐입니다. SynOP은 언어·하이브리드 장기 문맥(`Qwen3-Next`/`Kimi-Linear`/`Jamba`), 비전(`Swin`/`ViT`/`Deformable DETR`), 멀티모달 생성(`SD3`/`Flux`/`Sora`/`Veo`/`Conformer`), 단백질 접힘(`AlphaFold2/3`)을 하나의 체계에 담기 위해 아래 **6개 직교 축**으로 설계를 분리합니다.

| 설계 축 | 대표 기법 | SynOP 구현 및 실행 경로 |
| :--- | :--- | :--- |
| **1. 시퀀스 믹서 계열 (`SequenceMixer` SPI)** | **Softmax Attention**, **Linear Attention (8종)**, **SSM (`Mamba`)**, **하이브리드 스택** | **구현 완료 (0 D2H)** — `UniversalAttention`, `LinearAttention`(`StandardLinear`/`RetNet`/`GLA`/`Mamba2Ssd`/`DeltaNet`/`GDN`/`GDN-2`/`KDA`), `SsmBlock`(`ssm_scan`), `HybridSequenceBlock` (`linear_attn.rs` · `specialized.rs`) |
| **2. 연결 위상 (Topology / Mask)** | Causal, Bidirectional, Sliding-Window, Cross-Attention, Block-Diffusion, Hybrid Prefix | **구현 완료 (0 D2H)** — `AttentionMaskMode` `6`종 (`universal_attn.rs`, 디바이스 상주 `sdpa`/`block_diffusion_attn_fwd`/`general_sdpa`) |
| **3. 위치 인코딩** | None, 1D RoPE, **3D M-RoPE**, **ALiBi**, **2D 상대 위치 바이어스** | **구현 완료 (0 D2H)** — `PositionEncodingKind` `5`종 (`universal_attn.rs`, `apply_multiaxis_rope`·`RelativeBias2D` 포함 전체 디바이스 상주) |
| **4. 투영 · 상태 압축** | MHA, GQA, MQA, **MLA** (저랭크 잠재 KV), **$O(1)$ 순환 상태** | **구현 완료 (0 D2H)** — `StandardGqa`, `MultiHeadLatent` + `absorbed_mla_paged_attention`, `LinearAttention` / `SsmBlock` `init_state → final_state` |
| **5. 비전 · 멀티모달 · 3D 기하** | **Swin**, **Axial (2D/3D)**, **MSDeformAttn**, **MMDiT**, **Audio-Visual Sync**, **AlphaFold `IPA` / Triangle** | **구현 완료** — `spatial_attn.rs`, `multimodal_gen.rs`, `bio_attn.rs` (`Axial`·`MMDiT`·`AVSync`·`TriangleMult`·`TriangleAttn`·`Conformer`·`Swin` 0 D2H 디바이스 상주; `IPA`·`ConvTranspose3d` 멀티코어 스레드풀 병렬화) |
| **6. 하드웨어 타일링 · 분산 실행** | `FlashAttention` 타일링, `Varlen`, `PagedAttention`, `Cascade LSE`, **Ring / Ulysses CP** | **구현 완료 (0 D2H)** — `FlashAttnTileConfig`, `flash_attn_varlen`, `paged_attention_splitk`, `cascade_merge_lse`, `ExternalFlashAttnPort`, `RingAttentionCp`·`UlyssesAllToAllCp` (`synop-dist/src/parallel.rs`) |

---

## 3. 핵심 구조

:::cards
@card [동등 클래스 SPI] `SequenceMixer` · `HybridSequenceBlock` (`linear_attn.rs`)
`SoftmaxAttention`(`UniversalAttention`), `LinearAttention`(8종 변형 + Layer-1 `linear_attention_recurrence` CPU/CUDA 커널), `StateSpaceModel`(`SsmBlock` + `ssm_scan` CPU/CUDA 커널)을 단일 `Arc<dyn SequenceMixer>`로 추상화해 `3:1 GDN:GQA`·`3:1 KDA:MLA`·`Jamba` 같은 하이브리드 백본을 코드 수정 없이 조합합니다.

@card [범용 Softmax 어텐션] `UniversalAttention` (`universal_attn.rs`)
`AttentionMaskMode` `6`종 × `PositionEncodingKind` `5`종 × `AttentionProjectionKind` `2`종을 **0 D2H 디바이스 상주 경로**로 실행하며, QK-RMSNorm·로짓 soft-capping·`RelativeBias2D` 테이블을 통합 지원합니다.

@card [멀티모달 · 공간 · 3D 기하] `spatial_attn.rs` · `multimodal_gen.rs` · `bio_attn.rs`
비전(`SwinWindowAttention`·`AxialAttention`·`MSDeformAttn`), 이미지·비디오·오디오 생성(`MMDiTBlock`·`AudioVisualSyncBlock`·`CausalConv3d`·`ConvTranspose1d/3d`·`PatchEmbed3d`·`SnakeActivation`), 단백질 접힘(`InvariantPointAttention`·`TriangleAttention`·`TriangleMultiplicativeUpdate`·`fape_loss`)을 제공합니다.

@card [타일링 · 서빙 · 분산 CP] `flash_attn_port.rs` · `serving_attn.rs` · `synop-dist`
`FlashAttnTileConfig`·`ExternalFlashAttnPort`로 세대별 `br × bc` 타일과 외부 커널을 연결하고, `flash_attn_varlen`·`paged_attention_splitk`·`cascade_merge_lse` 및 디바이스 상주 `RingAttentionCp`·`UlyssesAllToAllCp`로 초장문 시퀀스를 분산 처리합니다.
:::

```mermaid
flowchart TD
    subgraph SPI["SequenceMixer 동등 계층 (Arc<dyn SequenceMixer>)"]
        SOFT["SoftmaxAttention<br/>UniversalAttention (6 마스크 × 5 위치 × 2 투영)"]:::copper
        LIN["LinearAttention (O(1) 상태, 8종)<br/>Standard · RetNet · GLA · Mamba2SSD · DeltaNet · GDN · GDN2 · KDA"]:::copper
        SSM["StateSpaceModel (O(1) 상태)<br/>SsmBlock (ssm_scan CPU/CUDA)"]:::copper
    end

    subgraph DOMAIN["도메인 특화 어텐션 · 생성 블록"]
        SPAT["비전·공간 (spatial_attn.rs)<br/>SwinWindow · Axial(2D/3D) · MSDeformAttn"]:::teal
        MM["멀티모달 생성 (multimodal_gen.rs)<br/>MMDiT · AudioVisualSync · CausalConv3d · PatchEmbed3d"]:::teal
        BIO["3D 기하·단백질 (bio_attn.rs)<br/>IPA (SE(3) 불변) · TriangleMult · TriangleAttn"]:::teal
    end

    subgraph EXEC["실행 · 타일링 · 분산 병렬화 (Layer 1 & synop-dist)"]
        L1["sdpa / block_diffusion_attn / linear_attention_recurrence / ssm_scan"]:::teal
        DIST["RingAttentionCp · UlyssesAllToAllCp · cascade_merge_lse"]:::teal
        SERV["flash_attn_varlen · paged_attention_splitk · ExternalFlashAttnPort"]:::teal
    end

    SOFT & LIN & SSM --> L1
    SPAT & MM & BIO --> L1
    L1 --> DIST & SERV
```

---

## 4. 기존 방식과 차이

:::compare
@col bad Softmax LLM 단일 가정 + 도메인별 엔진 파편화
- `[B, H, S, S]` 어텐션 행렬을 `HBM`에 구체화해 메모리가 $O(S^2)$로 폭발하고, 장문 컨텍스트에서 KV 캐시가 선형 증가합니다.
- Softmax 어텐션, 선형 어텐션(`DeltaNet`/`GDN`), `SSM`(`Mamba`)의 인터페이스가 달라 하이브리드 아키텍처 구성 시 추론·캐시 경로를 매번 새로 짜야 합니다.
- 비전(`Swin`/`Axial`/`Deformable`), 멀티모달(`MMDiT`), 단백질(`IPA`/`Triangle`)마다 별도 어텐션 스택이 분리됩니다.
- Meta `interleaved`와 HF `split-half` `RoPE`가 섞여도 오류 없이 정확도만 망가집니다.

@col good SynOP `SequenceMixer` 통합 + 6축 조합형 설계
- Softmax(`UniversalAttention`), `O(1)` 선형 어텐션(`LinearAttention` 8종), `SSM`(`SsmBlock`)을 단일 `SequenceMixer` SPI와 `HybridSequenceBlock`으로 교체·혼합합니다.
- Softmax 경로는 `br × bc` 타일링과 `LSE` 병합(`cascade_merge_lse`, `RingAttentionCp`)으로 `HBM` $O(S)$를 유지하고, 선형/`SSM` 경로는 `O(1)` 상태 텐서로 긴 문맥을 처리합니다.
- 비전·멀티모달·3D 기하 모듈이 동일한 Layer-1 `sdpa`/`matmul`/`permute_nd` 디바이스 상주 연산을 공유합니다.
- `rope_interleaved_to_half_f32` / `rope_half_to_interleaved_f32` 변환기로 `RoPE` 레이아웃 불일치를 차단합니다.
:::

---

## 5. 실행 흐름

:::steps
#### 1. 작업 특성에 맞는 시퀀스 믹서·도메인 블록 선택
정확한 전역 검색이 필요하면 `UniversalAttention`(Softmax), 초장문 $O(1)$ 메모리가 필요하면 `LinearAttention`(`GDN`/`KDA`/`Mamba2Ssd`) 또는 `SsmBlock`, 둘의 장점을 결합하려면 `HybridSequenceBlock`(예: `3:1` 선형:Softmax 비율)을 선택합니다. 비전·생성·단백질 도메인은 `SwinWindowAttention`, `AxialAttention`, `MMDiTBlock`, `AudioVisualSyncBlock`, `InvariantPointAttention`, `TriangleAttention`을 연결합니다.

#### 2. 위치 인코딩과 체크포인트 `RoPE` 레이아웃 정렬
1D 시퀀스는 `Rope`, 비디오·멀티모달은 `MultiAxisRope`(`3D M-RoPE`), 2D 윈도우는 `RelativeBias2D`, 거리 기반 외삽은 `Alibi`를 지정합니다. Meta `interleaved` 가중치는 NeoX `split-half` 커널에 넣기 전에 `rope_interleaved_to_half_f32`(`synop-translate`)로 정렬합니다.

#### 3. Layer-1 디바이스 커널 및 하드웨어 타일 스케줄 디스패치
Softmax 경로는 `FlashAttnTileConfig::for_profile`이 `GpuArchProfile`에 따라 `Fa4BlackwellTcgen05Tmem`부터 `SdpaFallback`까지 선택하고, 선형 어텐션·`SSM` 경로는 `linear_attention_recurrence` / `ssm_scan` CPU·CUDA 커널로 직행합니다.

#### 4. 서빙 패킹 및 멀티 GPU Context Parallel 병합
가변 길이 배치·프리필은 `flash_attn_varlen`, 자기회귀 디코드는 `paged_attention_splitk` + `cascade_merge_lse`로 실행합니다. 단일 GPU 메모리를 넘는 초장문 시퀀스는 `synop-dist`의 디바이스 상주 `RingAttentionCp`(링 KV 회전 + `cascade_merge_lse`) 또는 `UlyssesAllToAllCp`(`AllToAll` 시퀀스↔헤드 전치)로 분할 실행합니다.

#### 5. 6개 개발용 언어(Host Languages)별 동일 ABI 호출
코어 시퀀스 믹서는 C99 ABI(`synop_c_nn.h`)를 경계로 Rust · Python(PyO3) · TypeScript(Node-API) · C99/C++20 · C#/Unity · Java 23(Panama FFM)에서 동일한 `variant` 문자열(`"standard"`, `"retnet"`, `"gla"`, `"mamba2_ssd"`, `"deltanet"`, `"gdn"`, `"gdn2"`, `"kda"`)과 불투명 핸들로 호출합니다.

| 개발용 언어 | Softmax (`GQA`/`MLA`) · 선형(`O(1)` 8종) · `SSM` | 공간 · 멀티모달 생성 · 3D 기하 어텐션 10종 |
| :--- | :--- | :--- |
| **Rust** (`synop-nn`) | `UniversalAttention`, `LinearAttention`, `HybridSequenceBlock`, `SsmBlock` | `SwinWindowAttention`, `AxialAttention`, `MMDiTBlock`, `AudioVisualSyncBlock`, `CausalConv3d`, `ConvTranspose1d`, `SnakeActivation`, `TriangleAttention`, `TriangleMultiplicativeUpdate`, `InvariantPointAttention` |
| **Python** (`synop.nn`) | `UniversalAttention`, `LinearAttention`, `HybridSequenceBlock`, `SsmBlock` | `SwinWindowAttention`, `AxialAttention`, `MMDiTBlock`, `AudioVisualSyncBlock`, `CausalConv3d`, `ConvTranspose1d`, `SnakeActivation`, `TriangleAttention`, `TriangleMultiplicativeUpdate`, `InvariantPointAttention` |
| **TypeScript** (`synop-node`) | `NativeUniversalAttention`, `NativeLinearAttention`, `NativeHybridSequenceBlock`, `NativeSsmBlock` | `NativeSwinWindowAttention`, `NativeAxialAttention`, `NativeMmDiTBlock`, `NativeAudioVisualSyncBlock`, `NativeCausalConv3D`, `NativeConvTranspose1D`, `NativeSnakeActivation`, `NativeTriangleAttention`, `NativeTriangleMultiplicativeUpdate`, `NativeInvariantPointAttention` |
| **C99** (`synop_c_nn.h`) | `synop_nn_universal_attn_*`, `synop_nn_linear_attn_*`, `synop_nn_hybrid_block_*`, `synop_nn_unary_ssm_block` | `synop_nn_swin_window_attn_*`, `synop_nn_axial_attn_*`, `synop_nn_mmdit_block_*`, `synop_nn_audiovisual_sync_*`, `synop_nn_causal_conv3d_*`, `synop_nn_conv_transpose1d_*`, `synop_nn_snake_activation_*`, `synop_nn_triangle_attn_*`, `synop_nn_triangle_mult_*`, `synop_nn_ipa_*` |
| **C++20** (`synop/nn.hpp`) | `synop::nn::UniversalAttention`, `LinearAttention`, `HybridSequenceBlock`, `UnaryModule::ssm_block` | `synop::nn::SwinWindowAttention`, `AxialAttention`, `MMDiTBlock`, `AudioVisualSyncBlock`, `CausalConv3d`, `ConvTranspose1d`, `SnakeActivation`, `TriangleAttention`, `TriangleMultiplicativeUpdate`, `InvariantPointAttention` |
| **C# / Unity** (`SynOP.Nn`) | `UniversalAttention`, `LinearAttention`, `HybridSequenceBlock`, `UnaryModule` | `SwinWindowAttention`, `AxialAttention`, `MMDiTBlock`, `AudioVisualSyncBlock`, `CausalConv3d`, `ConvTranspose1d`, `SnakeActivation`, `TriangleAttention`, `TriangleMultiplicativeUpdate`, `InvariantPointAttention` |
| **Java 23 / Kotlin** (`rs.synop.nn`) | `AttentionModules.UniversalAttention`, `LinearAttention`, `HybridBlock` | `AttentionModules.SwinWindowAttention`, `AxialAttention`, `MMDiTBlock`, `AudioVisualSyncBlock`, `CausalConv3d`, `ConvTranspose1d`, `SnakeActivation`, `TriangleAttention`, `TriangleMultiplicativeUpdate`, `InvariantPointAttention` |
:::

---

## 6. 현재 제약과 주의점

- **전용 CUDA 커널 미분리 모듈**: `UniversalAttention`, `LinearAttention`, `SsmBlock`, `MMDiTBlock`, `AudioVisualSyncBlock`, `AxialAttention`, `TriangleMultiplicativeUpdate`, `TriangleAttention`, `RingAttentionCp`, `UlyssesAllToAllCp`는 모두 0-D2H 디바이스 상주 경로(CUDA + 멀티코어 CPU)로 동작합니다. 반면 `MultiScaleDeformableAttention`(`MSDeformAttn`), `InvariantPointAttention`(`IPA`), `ConvTranspose3d`는 현재 멀티코어 CPU 스레드풀 또는 호스트 코어 경로를 사용하며 전용 fused CUDA 커널은 아직 분리 구현되지 않았습니다.
- **호스트 언어 FFI 미노출 잔여 항목**: 위 10종 모듈은 6개 개발용 언어 모두에 FFI가 노출·검증되었습니다. 반면 `MultiScaleDeformableAttention`(`MSDeformAttn`), `ConvTranspose3d`, `PatchEmbed3d`/`Unpatchify3d`, `fape_loss`는 현재 Rust `synop-nn` 전용이며 타 언어 FFI 래퍼는 아직 추가되지 않았습니다.
- **단독 `rope()` 연산은 1D `split-half` 기준**: 3D `(t, h, w)` 좌표 회전이 필요할 때는 `synop-compute::ops::rope` 대신 `UniversalAttention`의 `PositionEncodingKind::MultiAxisRope` 경로를 사용합니다.

---

:::details 구현 명세 (수식 · `LinearAttention` / `SSM` 점화식 · `FlashAttnTileConfig` 세대별 타일 표)
**1. 온라인 소프트맥스 갱신식** ($\mathrm{LSE} = m + \ln \ell$):

$$
m_{\text{new}} = \max(m, \max(S_t)), \qquad
\ell_{\text{new}} = e^{m - m_{\text{new}}}\,\ell + \sum \exp(S_t - m_{\text{new}})
$$

$$
\tilde{O}_{\text{new}} = e^{m - m_{\text{new}}}\,\tilde{O} + \exp(S_t - m_{\text{new}})\,V_t, \qquad
O = \tilde{O} / \ell
$$

**2. `O(1)` 상태 선형 어텐션 · 델타 규칙 (`linear_attn.rs`) 및 `SSM` (`specialized.rs`) 점화식**:

- 가산형 감쇠 (`RetNet` / `GLA` / `Mamba-2 SSD`):

$$
S_t = \operatorname{diag}(\alpha_t)\, S_{t-1} + \beta_t\, k_t v_t^\top, \qquad o_t = q_t^\top S_t
$$

- Householder 델타 규칙 (`DeltaNet` / `GDN` / `GDN-2` / `KDA`):

$$
S_t = \operatorname{diag}(\alpha_t)\, S_{t-1}\,(I - \beta_t k_t k_t^\top) + \beta_t\, k_t v_t^\top, \qquad o_t = q_t^\top S_t
$$

- 선택적 상태 공간 모델 (`SsmBlock` / `ssm_scan`):

$$
h_t = \bar{A}_t \odot h_{t-1} + \bar{B}_t \odot x_t, \qquad y_t = C_t^\top h_t
$$

**3. `RoPE` 회전식** ($\theta_i = \text{base}^{-2i / D}$):

$$
\begin{pmatrix} x'_a \\ x'_b \end{pmatrix} =
\begin{pmatrix} \cos(p\theta_i) & -\sin(p\theta_i) \\ \sin(p\theta_i) & \cos(p\theta_i) \end{pmatrix}
\begin{pmatrix} x_a \\ x_b \end{pmatrix}
$$

**4. `FlashAttnTileConfig` 매트릭스 (`flash_attn_port.rs`)**:

| 변형 | 타일 (`br × bc`) | 워프 / 스테이지 | 핵심 하드웨어 기능 | 엔트리 심볼 |
| :--- | :--- | :--- | :--- | :--- |
| `Fa4BlackwellTcgen05Tmem` | `128 × 128` | `8` / `4` | `TMA`, `tcgen05` TMEM, FP8/NVFP4 KV | `synop_fa4_blackwell_sm100_fwd` |
| `Fa3HopperWgmmaTma` | `128 × 64` | `8` / `3` | `TMA`, Hopper `wgmma`, FP8 KV | `synop_fa3_hopper_async_fwd` |
| `Fa2Sm120BlockScaled` | `64 × 64` | `4` / `2` | `TMA`, 블록 스케일 MMA, FP8/NVFP4 KV | `synop_fa2_sm120_blockscaled_fwd` |
| `Fa2WarpMma` | `64 × 64` (SM80) / `64 × 32` | `4` / `2` | `cp.async`, 워프 MMA, 선택적 FP8 KV | `synop_fa2_warp_mma_smem_fwd` |
| `Fa1Tiled` | `32 × 32` | `4` / `1` | 공유 메모리 타일링 | `synop_fa1_tiled_smem_fwd` |
| `SdpaFallback` | `16 × 16` | `1` / `1` | 범용 폴백 | `synop_fa1_tiled_smem_fwd` |
:::
