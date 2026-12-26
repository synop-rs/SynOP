# 멀티모달, 루프 디퓨전, Intern-S2-Mobius, 스트리밍 ASR, 비디오·월드 모델 및 피지컬 AI 아키텍처

:::tldr
- **6대 도메인 통합 아키텍처** | SynOP은 **이미지 디퓨전 및 플로우 매칭**, **루프 디퓨전**, **Shanghai AI Lab Intern 시리즈 및 `Intern-S2-Mobius`**, **스트리밍 ASR 및 전이중(Full-Duplex) 음성**, **비디오 생성 및 월드 모델**, 그리고 **피지컬 AI / 로보틱스 VLA 및 WAM**을 단일한 엄격·모델 비종속 계층 기반(`L0 HAL` -> `L1 synop-compute` -> `L3 synop-nn / synop-vision / synop-audio` -> `L5 synop-serve` -> `L6 synop-framework` -> 외부 `SynOP-Serve`) 위로 통합합니다.
- **엄격한 분류 체계 및 격리** | Layer 5의 순수 추론 런타임은 `INV-5`(학습 루프 0개, 옵티마이저 0개, 모델 패밀리 분기 0개)를 철저히 보존합니다. Layer 6은 `distill::`(비-RL 증류/직접 보상 트레이너 11종), `rl::`(온라인/오프라인 RL 트레이너 15종), `alignment::`(오프라인 선호 정렬 트레이너 4종), `supervised::`(SFT 트레이너 1종)를 엄격히 분리하여 총 **31개 라이브 트레이너**를 운영합니다.
- **7개 언어 다국어 동등성** | **15개 신규 C99 FFI 심볼**(누적 `1,857`개)과 **8개 고정 레이아웃 POD**(누적 `193`개)가 외부 런타임 의존성 0개의 연산, 루프 디퓨전, RTC 인페인팅, 증류, 로보틱스 RL 프리미티브를 **Rust, Python(제로-NumPy), TypeScript(Node-API v9), C99/C++20, C#/.NET 8, Java 23(Panama FFM), Go 1.22+(cgo)** 전체에 제공합니다.
:::

---

## 1. 6대 도메인 전반의 엄격한 6계층 소유권 지도

SynOP은 모달리티별 파이프라인을 중복 구현하는 대신 6대 프론티어 도메인을 모두 정확한 비순환 아키텍처 계층이 소유하는 직교·모델 비종속 프리미티브로 분해합니다. 구체적인 모델 체크포인트와 서빙 카탈로그(예: `intern_s2_mobius`, `internvl3_5`, `internvideo3`, `internvla_n1`, `looped_dit`, `loop_mdm`, `parakeet_tdt`, `moonshine_v2`, `wan2_2_moe`, `pi0_5_fast_rtc`, `helix`)는 `INV-5` 원칙에 따라 코어 크레이트 바깥의 독립 **`SynOP-Serve`**에 엄격히 격리됩니다.

```mermaid
flowchart TD
    subgraph L0["Layer 0: synop-hal (ZERO_EXT)"]
        H0["StreamL2PinGuard (공유 FFN·루프 L2 피닝)"]:::copper
    end

    subgraph L1["Layer 1: synop-compute (CPU + CUDA)"]
        C1["radial_spatiotemporal & svg2_sparse_attn"]:::teal
        C2["sage_smooth_quant_attn (평활화 INT8)"]:::teal
        C3["tdt_transducer_loss & tdt_greedy_decode"]:::teal
        C4["fast_dct_action_encode / decode (DCT-II)"]:::teal
    end

    subgraph L3["Layer 3: synop-nn / vision / audio"]
        N1["디퓨전·루프 (FlowMap·LoopedDiT·TaylorSeer)"]:::teal
        N2["Intern-S2-Mobius (SharedFFN·ViR·HiCo)"]:::teal
        N3["음성·피지컬 AI (TDT·Ergodic·RTC·Vjepa3d)"]:::teal
    end

    subgraph L5["Layer 5: synop-serve (순수 추론, INV-5)"]
        S1["디퓨전·비전 (StepCache · DvD 파이프라인)"]:::copper
        S2["비디오·오디오 (RollingKV · FramePack · ASR)"]:::copper
        S3["피지컬 AI 제어 (AsyncDualSystem · Safety)"]:::copper
    end

    subgraph L6["Layer 6: synop-framework (31개 트레이너)"]
        F1["distill:: 11종 (MeanFlow·SCFM·CausVid·Depth)"]:::slate
        F2["rl:: 15종 (FlowGRPO·Guard·Cascade·ReinFlow)"]:::slate
        F3["alignment:: 4종 & supervised:: 1종 (DPO·SFT)"]:::slate
    end

    subgraph EXT["외부: SynOP-Serve (모델 카탈로그)"]
        E1["이미지·비디오 (FLUX·LoopedDiT·Wan2.2)"]:::warn
        E2["Intern·음성·VLA (Mobius·Parakeet·pi0.5)"]:::warn
    end

    H0 --> C1
    H0 --> N2
    C1 --> N1
    C2 --> N1
    C3 --> N3
    C4 --> N3
    N1 --> S1
    N2 --> S1
    N3 --> S2
    N3 --> S3
    N1 --> F1
    N2 --> F2
    N3 --> F2
    F3 --> F2
    S1 --> E1
    S2 --> E2
    S3 --> E2
    F1 -.->|"WeightHotSwap (단방향)"| E1
    F2 -.->|"WeightHotSwap (단방향)"| E2
```

---

## 2. 도메인별 기술 아키텍처

### 2.1 도메인 1 — 이미지 디퓨전 및 플로우 매칭

SynOP은 플로우 맵 조건화, 추론 특징 외삽(forecasting), 양자화 어텐션, 소수 스텝 플로우 증류(`distill::`), 그리고 분산 규제 온라인 RL(`rl::`)을 Layer 1, 3, 5, 6에 걸쳐 명확히 분리합니다.

- **채널 평활화 양자화 어텐션 (L1 `synop-compute::sage_smooth_quant_attn`)**: 블록 단위 INT8 양자화(`block_size`, 기본값 `16`) 이전에 키의 채널별 평균 $\bar{K}_c$를 차감하고 $Q K^\top$ 내적을 깔끔하게 재스케일링하여, $\pm 500$ 수준의 채널 이상치(outlier) 하에서도 소프트맥스 평행이동 불변성을 보존하며 동일한 CPU 및 CUDA NVRTC 경로를 유지합니다.
- **통합 플로우 맵 조건화 및 외삽 (L3 `synop-nn`)**:
  - `TransportFormulation`은 `RectifiedFlow`, `MeanFlow { r_t_ratio }`, `ShortcutFlow { step_size_d }`, `DiffusionForcing { per_frame_t }`, `FlowSdeExploration { sigma_scale }`을 단일 열거형으로 통합합니다.
  - `FlowMapConditioner`는 주 타임스텝 $t$와 보조 구간 종점 $r$(MeanFlow) 또는 스텝 크기 $d$(Shortcut/SCFM) 쌍을 정현파 푸리에 임베딩과 검증된 조건화 채널로 인코딩합니다.
  - `TaylorSeerForecaster`는 `FeatureCacheForecaster`를 구현하여, 전체 DiT 평가 사이의 디노이징 스텝 은닉 활성화를 유한차분 $k$차 테일러 다항식으로 외삽합니다.
- **스텝 스킵 캐싱 런타임 (L5 `synop-serve::DiffusionStepCacheRuntime`)**: `INV-5` 하에서 `DiffusionCachePolicy`(TeaCache 상대-L1 임베딩 드리프트 게이팅 + TaylorSeer 유한차분 외삽)와 락프리 `DiffusionCacheTelemetry`를 결합합니다.
- **1-스텝 및 소수 스텝 속도장 증류 (L6 `synop-framework::distill`)**:
  - **`MeanFlowTrainer` (`mean_flow_step`, `MeanFlowConfig`)**: MeanFlow JVP 항등식을 통해 구간 $[r, t]$ 위의 평균 속도 $u_\theta(z_t, r, t)$를 학습합니다.
    $$u_{\text{target}} = \operatorname{sg}\!\left(v_t - (t - r)\,\frac{d}{dt} u_\theta\right), \qquad \mathcal{L}_{\text{MF}} = \frac{\|u_\theta - u_{\text{target}}\|_2^2}{\big(\|u_\theta - u_{\text{target}}\|_2^2 + c\big)^{p}}$$
    선택적 `jvp_clip_norm` 안정화와 정확한 해석적 기울기 `d_u_pred`를 함께 제공합니다.
  - **`ShortcutScfmTrainer` (`shortcut_scfm_step`, `ShortcutScfmConfig`)**: 2배 스텝 크기 $2d$에 대해 2-스텝 자기 일관성 $s_{\text{target}} = \frac{1}{2}(s_1 + s_2)$(`sc_weight = 1.0`)을 강제하며, 선택적으로 기본 플로우 매칭(`fm_weight = 0.25`)과 누적 궤적 일관성(`cumulative_weight = 0.1`)으로 앵커링합니다.
- **분산 규제 플로우 RL (L6 `synop-framework::rl::GrpoGuardConfig`)**: `grpo_guard_regulated_ratio`를 통해 `FlowGrpoTrainer`를 확장하여, 비대칭 클리핑(`eps_low = 0.2`, `eps_high = 0.28`) 이전에 타임스텝별 그룹 간 로그 비율 분산을 `target_std`(`0.2`)로 정규화함으로써 고노이즈 타임스텝 비율 산포로 인한 보상 해킹을 차단합니다.

### 2.2 도메인 2 — 루프 디퓨전 (`Looped-DiT` · `LoopMDM` · `dLoop` · Latent Cycle Shift)

루프 디퓨전은 외부 디노이징 타임스텝 $t$와 내부 깊이 루프 $k$라는 두 개의 직교 축에 걸쳐 공유 코어를 반복 실행합니다. SynOP은 이를 Layer 0 L2 피닝 및 Layer 5 `CrossLoop` / `CDB` / `LoopFold` 런타임과 직접 통합합니다.

- **`LoopedDiTBlock` (`synop-nn`)**: `zero_init_adaln`, 루프 인덱스 기반 AdaLN 조건화(`adaln_rmsnorm`), 루프 간 특징 붕괴를 방지하는 자기 변조 어텐션(self-modulating attention), 그리고 중간 루프 심층 지도(deep supervision) 훅(`forward_looped`, `forward_looped_with_overlay`)을 갖추어 디노이징 스텝당 가중치 공유 DiT 코어를 $K$회 실행합니다.
- **`DualLoopStateCarry` (`synop-nn`)**: 마스크 및 연속 루프 디퓨전(`LoopMDM`, `dLoop`, *Don't Restart the Loop*)을 위한 이중 축 순환 상태 영속화를 구현합니다. 루프 경계에서 잠재 상태를 초기화하지 않고 외부 디노이징 스텝 $t \to t - 1$ 간 **수평 전달(horizontal carry)**과 내부 깊이 반복 $k \to k + 1$ 간 **수직 전달(vertical carry)**을 모두 유지합니다.
- **`LatentCycleShiftSchedule` & `latent_cycle_shift_frames` (`synop-nn`)**: 디노이징 스텝 전반에 걸쳐 4D `[B, F, S, D]` 비디오 잠재 토큰 텐서에 결정론적 시간 순환 시프트(`shift_offset = step_idx * stride % num_frames`)와 정확한 역 시프트를 적용하여 추가 학습 파라미터 0개로 매끄러운 루핑 비디오를 생성합니다.
- **블록 내 인과 루프 추측**: `DFlashBlockDiffusionDrafter`와 `DLoopSpeculativeDrafter<D>`를 합성하여 신뢰도 게이트 다중 스테이지 병렬 드래프팅을 수행합니다([루프 모델 및 DLoop 가속 아키텍처](looped-models-and-dloop-acceleration.html) 참고).

### 2.3 도메인 3 — Shanghai AI Lab Intern 시리즈 및 `Intern-S2-Mobius`

SynOP은 `Intern-S2-Mobius`(`Mobius-v0`)의 지식·추론 분리 아키텍처, `InternVL3.5`의 동적 비전 라우팅·분리 배포·Cascade RL, 그리고 `InternVideo`의 계층적 비디오 압축 등 Intern 생태계의 모델 비종속 빌딩 블록을 Layer 0, 3, 5, 6에 걸쳐 구현합니다.

- **지식·추론 분리 (`Intern-S2-Mobius` / `Mobius-v0`, L3 `synop-nn` + L0/L5 L2 피닝)**:
  - **`SharedMemoryFfnPool`**: 레이어별 정적 FFN을 중복 배치하는 대신 순환 추론 스텝 전반에서 반복 질의하는 중앙 전역 공유 FFN 메모리 뱅크입니다. Layer 0 `StreamL2PinGuard` 및 Layer 5 `LoopedL2ResidencyPlanner`와 직접 결합되어 활성 공유 FFN 가중치 슬랩을 GPU L2 캐시에 고정합니다.
  - **`MobiusBackwardResidual`**: 깊은 추론 패스가 얕은 레이어 표현을 참조하고 얕은 레이어가 전역 공유 컨텍스트에 접근할 수 있도록 하는 간접 역방향 잔차 연결입니다.
  - **`MobiusDecoupledBlock` & `MobiusAttentionReasoner`**: 은닉 상태를 운반하는 다수의 경량 셀프 어텐션 추론기(reasoner)들이 `SharedMemoryFfnPool`을 반복 질의하도록 조율하여 구조화된 `MobiusReasoningOutput`을 반환합니다.
- **동적 시각 토큰 라우팅 및 비디오 압축 (L3 `synop-vision`)**:
  - **`VisualResolutionRouter` (ViR, `InternVL3.5`)**: 패치별 시각 복잡도를 채점하여 단순 패치는 압축된 토큰 예산으로, 복잡한 패치는 고해상도 스트림으로 라우팅합니다(`VisualRoutingOutput`).
  - **`HierarchicalVideoCompressor` (HiCo, `InternVideo 2.5 / 3`)**: 장시간 비디오 특징 시퀀스를 시간 키프레임 기준으로 계층 압축(`new_with_keyframe_stride`)하고 `HiCoCompressionStats`를 보고합니다.
- **분리형 비전-언어 배포 (L5 `synop-serve::DecoupledVisionPrefillPipeline`, DvD)**: 비동기 비전 인코딩(`VisionEncodeTicket`)을 LLM 텍스트 프리필/디코드 큐로부터 분리하고 락프리 `DvDTelemetry`를 제공하여, SynOP의 분리 서빙 모델을 멀티모달 입력으로 깔끔하게 확장합니다.
- **Cascade RL (`InternVL3.5`, L6 `synop-framework::rl::CascadeRlOrchestrator`)**: 통합 `CascadeKlHandoff` KL 예산(`total_kl_budget = 1.0`, `offline_kl_budget_fraction = 0.4`, `CascadeTransitionPolicy::{MinSteps, TargetMargin, Either, Both}`) 하에서 **1단계 오프라인 선호 정렬(`alignment::` MPO/DPO)**을 **2단계 온라인 RL(`rl::` GRPO)**로 직렬 핸드오프하여 모듈 경계를 흐리지 않고 `alignment::`와 `rl::`을 연결합니다.

### 2.4 도메인 4 — 음성 인식(ASR) 및 전이중(Full-Duplex) 스트리밍 오디오

SynOP은 지속시간 인지 트랜스듀서, 유계 메모리 스트리밍 인코더, 전이중 지연 코덱 스트림, 오프라인-스트리밍 일관성 증류, 그리고 WER 기반 음성 RL을 하나로 통합합니다.

- **토큰-지속시간 트랜스듀서 (L1 `synop-compute` + L3 `synop-audio`)**:
  - `tdt_transducer_forward_loss`: 임의의 정수 프레임 스킵 집합(예: `durations = [0, 1, 2, 4]`) 위에서 토큰 로짓 `[B, T, U+1, V]`과 지속시간 스킵 로짓 `[B, T, U+1, D]`을 합동 채점하는 정확한 로그 반환(log-semiring) 순방향-역방향 격자 손실로, CPU 및 CUDA NVRTC에서 중복 음향 프레임을 네이티브로 건너뜁니다.
  - `tdt_greedy_decode`: 유계 제로-지속시간 방출 안전장치(`max_symbols_per_step`)를 갖추어 `(tokens, timestamps, frames_skipped)`를 반환하는 결정론적 프레임 스킵 그리디 디코더입니다.
  - `TdtTransducerHead` (`synop-audio`): 스트리밍 발화를 지원하는 상태 유지 합동 인코더-예측기-지속시간 헤드입니다(`greedy_decode_with_pred_state`).
- **유계 메모리 스트리밍 및 전이중 코덱 (L3 `synop-audio` + L5 `synop-serve`)**:
  - `ErgodicSlidingWindowEncoder` (`Moonshine v2` 패턴): $O(T^2)$ 전체 발화 인코더 어텐션을 슬라이딩 윈도우 1D-RoPE 셀프 어텐션과 유계 `ErgodicEncoderState`로 대체하여 상수 메모리 스트리밍 청크(`forward_streaming_chunk`)를 달성합니다.
  - `DelayedStreamsCodecAdapter` (`Moshi` / `Kyutai STT` 패턴): 다중 코드북 음향 프레임을 설정 가능한 `text_delay_frames` 및 `acoustic_delay`만큼 시프트된 텍스트 토큰과 정렬합니다(`AlignedDuplexStreams`, `pack_joint_frame_tokens`).
  - `UnifiedAsrStreamController` & `AsrStreamSession` (`synop-serve`): 단일 체크포인트를 `AsrExecutionMode` 오프라인 모드와 스트리밍 청크 모드 사이에서 매끄럽게 전환하며, `AsrVadState`, `TdtEmittedToken` 스트리밍 방출, 그리고 CoW 끼어들기(barge-in) 롤백을 관리합니다.
- **스트리밍 증류 및 음성 RL (L6 `synop-framework`)**:
  - `distill::OfflineStreamingConsistencyTrainer` (`AsrConsistencyConfig`, 기본값 `streaming_chunk_ms = 160.0`, `temperature = 2.0`, `ForwardKl`): 전체 컨텍스트 오프라인 음향-텍스트 분포를 저지연 인과 스트리밍 청크로 증류합니다(`asr_consistency_frame_step`, `asr_consistency_sequence_step`).
  - `rl::negative_wer_reward`: `AudioLmGrpoTrainer`를 위해 정확한 동적 계획법 레벤슈타인 단어 편집 거리를 계산하여 $-\text{WER} \in (-\infty, 0.0]$을 반환합니다.

### 2.5 도메인 5 — 비디오 생성 및 대화형 월드 모델

장시간 비디오 생성과 대화형 월드 시뮬레이션은 준이차(sub-quadratic) 시공간 어텐션, 상수 예산 롤링 컨텍스트 압축, 그리고 노출 편향(exposure bias)이 없는 인과 증류를 요구합니다.

- **준이차 시공간 어텐션 (L1 `synop-compute`)**:
  - `radial_spatiotemporal_attn` (`Radial Attention` 패턴): `(frames, spatial_tokens, base_band_width)` 위에서 정적 계층 $O(n \log n)$ 시공간 에너지 감쇠 밴드 마스크를 적용하고 선택적 `causal_temporal` 강제(미래 프레임 누출 엄격 차단)를 지원하며 `(output, active_density)`를 반환합니다.
  - `svg2_semantic_block_sparse_attn` (`Sparse VideoGen 2` 패턴): 결정론적 $k$-평균 군집화(`num_clusters`, `kmeans_iters`)로 토큰을 재배열하여 의미적으로 가장 관련성 높은 상위 $K$개 키/밸류 클러스터(`top_k_clusters`)에만 엄격히 어텐션을 수행하고 `(output, active_density)`를 반환합니다(`top_k_clusters == num_clusters`일 때 조밀 SDPA와 완전히 일치).
- **상수 예산 롤링 비디오 KV 및 프레임 패킹 (L5 `synop-serve`)**:
  - `FramePackContextCompressor` (`FramePackConfig`): 비디오 길이와 무관하게 전체 컨텍스트 토큰 수가 $O(1)$으로 유지되도록 기하학적 중요도 피라미드(`tokens_at_level`)를 따라 과거 비디오 프레임을 압축합니다(`pack_middle_frames`).
  - `RollingVideoKvCache`: 프레임별 노이즈 레벨(`update_frame_noise` 기반 `Diffusion Forcing`)을 추적하고 `VideoFrameSlot` 윈도우를 관리하며, 대화형 롤백을 위한 원자적 `rewind_to_frame(frame_idx)`와 `RollingVideoContextStats`를 제공합니다.
- **인과 월드 모델 증류 (L6 `synop-framework::distill::CausVidWorldDistillTrainer`)**: 점수 매칭(`score_matching_weight = 1.0`), DMD 분포 매칭(`dmd_weight = 0.5`, `normalize_dmd = true`), 그리고 시간 `frame_weight_decay`를 결합한 `ActionGuidanceScores`(`action_guidance_weight = 0.25`)를 통합하여 양방향 비디오 DiT를 인과 행동 조건부 월드 모델로 증류합니다(`causvid_world_distill_step`).

### 2.6 도메인 6 — 피지컬 AI, 로보틱스 VLA 및 월드 액션 모델(WAM)

실시간 로봇 제어는 느린 멀티모달 의미 계획(System 2 VLM, 7~9 Hz)과 고주파 연속 모터 실행(System 1 플로우/디퓨전 정책, 50~200 Hz)을 연결하는 동시에 결정론적 행동 안전 한계를 강제해야 합니다.

- **고주파 연속 행동 코덱 (L1 `synop-compute::fast_dct_action_encode` / `decode`)**: $\pi_0$-FAST 직교 정규 DCT-II 행동 토크나이저를 구현합니다. 연속 `[..., horizon, action_dim]` 모터 청크를 스케일 양자화된 `I32` 스펙트럼 토큰으로 변환(`fast_dct_action_encode(actions, scale)`)하고 역 DCT-III를 통해 매끄러운 연속 모터 궤적으로 복원합니다(`fast_dct_action_decode(tokens, scale)`).
- **실시간 청킹(RTC) 접두사 인페인팅 (L3 `synop-nn::RtcChunkStitcher` & `rtc_blend_prefix_inpaint`)**: 추론 지연 `delay_steps` 동안 이미 커밋된 길이 `committed_prefix_len`의 행동 접두사를 동결한 뒤, 지수 소프트 마스크(`soft_mask_decay`)로 남은 지평선에 걸쳐 새로 제안된 청크를 매끄럽게 블렌딩하여 청크 경계의 급격한 저크(jerk) 불연속성을 제거합니다.
- **3D-RoPE 잠재 월드 예측기 (L3 `synop-vision::Vjepa3dPredictorBlock`)**: 연속 행동에 조건화된 미래 3D 시공간 잠재 표현을 예측(`forward_predict`, `rollout_latent_plan`)하고 이미지 목표 MPC 궤적을 채점합니다(`mpc_goal_l1_energy`).
- **비동기 듀얼 시스템 제어 런타임 (L5 `synop-serve::AsyncDualSystemCoordinator`)**: 느린 System 2 잠재 계획 발행(`System2LatentPlan`, 만료 기한 검사)과 고주파 System 1 RTC 접두사 인페인팅(`RtcChunkConfig`), 그리고 `GATE-07` `F32` CoW 안전 경계(`ActionSafetySpec`: 관절 한계 + 연속 변화율 클램핑 + NaN 비상 정지)를 조율하여 `GR00T N1`, `Helix`, `SmolVLA`, `InternVLA-N1 (DualVLN)`, `pi0.5 + RTC`를 단일 `INV-5` 런타임으로 통합합니다.
- **온라인 및 오프라인 플로우 정책 RL (L6 `synop-framework::rl`)**:
  - **`ReinFlowTrainer` (`reinflow_step_loss`, `ReinFlowConfig`)**: 플로우 디노이징 궤적을 따라 학습 가능한 유계 가우시안 탐색 노이즈($\log\sigma \in [\text{min\_log\_sigma}, \text{max\_log\_sigma}]$)를 주입하고 클립된 PPO/GRPO 대리 손실, 엔트로피 보너스, K3 KL 정규화, 그리고 정확한 해석적 `(d_mu, d_log_sigma)` 기울기를 계산합니다.
  - **`FlowQlearningTrainer` (FQL, `fql_step`, `FlowQlearningConfig`)**: 3항 갱신을 통해 다중 스텝 플로우 ODE를 거치는 불안정한 시간 역전파(BPTT)를 제거합니다.
    $$\mathcal{L}_{\text{BC}} = \frac{1}{D}\|v_\theta - (a_1 - a_0)\|_2^2, \quad \mathcal{L}_Q = \big(Q_\phi - (r + \gamma(1-d)Q_{\text{targ}})\big)^2, \quad \mathcal{L}_{\pi_1} = -Q(s, a_{1\text{step}}) + \frac{\alpha}{D}\|a_{1\text{step}} - \operatorname{sg}(a_{\text{flow}})\|_2^2$$
    ODE 언롤링 0회로 정확한 `d_v_pred`, `d_q_pred`, `d_a_1step`을 반환합니다.

---

## 3. 비동기 듀얼 시스템 S2 VLM <-> S1 200 Hz RTC 실행 프로토콜

아래 시퀀스 다이어그램은 Layer 5 `AsyncDualSystemCoordinator`, Layer 3 `RtcChunkStitcher`, Layer 1 `fast_dct_action_decode`, 그리고 `ActionSafetySpec`이 논블로킹 7~9 Hz VLM 잠재 계획과 결정론적 200 Hz 모터 틱을 조율하는 절차를 보여 줍니다.

```mermaid
sequenceDiagram
    autonumber
    participant Cam as 센서 & 고유수용 상태
    participant S2 as System 2 VLM (7-9 Hz)
    participant Coord as AsyncDualSystemCoordinator
    participant S1 as System 1 정책 (200 Hz)
    participant RTC as RtcChunkStitcher + 안전경계
    participant Motor as 로봇 액추에이터

    Cam->>S2: RGB-D 프레임 + 작업 프롬프트
    S2-->>Coord: System2LatentPlan 발행 (epoch e, 유효 기한 예산)
    Note over Coord,S1: S1은 S2를 대기하지 않고 200 Hz로 비동기 실행
    Cam->>S1: 틱 t의 고유수용성(proprioceptive) 상태
    Coord->>S1: 최신 비중복·미만료 System2LatentPlan 읽기 (CoW 스냅샷)
    S1-->>RTC: 제안 행동 청크 (또는 fast_dct_action_decode)
    RTC->>RTC: 커밋 접두사 동결 (지연 d) + 소프트 마스크 인페인팅 블렌딩
    RTC->>RTC: ActionSafetySpec 클램프 (관절 한계 + 최대 변화율 + 유한성 가드)
    RTC-->>Motor: 안전한 5 ms 모터 명령 + DualSystemTelemetry
    Note over Coord,Motor: S2 계획이 max_stale_ms 초과 또는 NaN 발생 시 유계 홀드/비상정지
```

---

## 4. 전체 15개 다국어 API 레퍼런스 및 8개 고정 레이아웃 C99 POD

모든 신규 교차 도메인 프리미티브는 `crates/synop-ffi`(`libsynop_ffi`, 총 **1,857**개 C99 심볼, **193**개 크기 고정 POD)를 통해 7개 호스트 언어 전체에 외부 런타임 의존성 0개로 내보내집니다.

### 4.1 15개 내보내기 다국어 심볼 (7개 호스트 언어 전체)

| # | 도메인 / 계층 | Rust & Python (`synop.*`) | TypeScript (`@synop-rs/synop`) | C99 ABI (`synop_c_*.h`) & C++20 | C# / .NET 8 (`SynOP.*`) | Java 23 Panama FFM (`rs.synop.*`) | Go 1.22+ cgo (`synop.*`) |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 비디오 / L1 | `radial_spatiotemporal_attn` | `compute.radialSpatiotemporalAttn` | `synop_radial_spatiotemporal_attn` | `SynopCompute.RadialSpatiotemporalAttn` | `Compute.radialSpatiotemporalAttn` | `synop.RadialSpatiotemporalAttn` |
| 2 | 비디오 / L1 | `svg2_semantic_block_sparse_attn` | `compute.svg2SemanticBlockSparseAttn` | `synop_svg2_semantic_block_sparse_attn` | `SynopCompute.Svg2SemanticBlockSparseAttn` | `Compute.svg2SemanticBlockSparseAttn` | `synop.Svg2SemanticBlockSparseAttn` |
| 3 | 디퓨전 / L1 | `sage_smooth_quant_attn` | `compute.sageSmoothQuantAttn` | `synop_sage_smooth_quant_attn` | `SynopCompute.SageSmoothQuantAttn` | `Compute.sageSmoothQuantAttn` | `synop.SageSmoothQuantAttn` |
| 4 | ASR / L1 | `tdt_transducer_forward_loss` | `compute.tdtTransducerForwardLoss` | `synop_tdt_transducer_forward_loss` | `SynopCompute.TdtTransducerForwardLoss` | `Compute.tdtTransducerForwardLoss` | `synop.TdtTransducerForwardLoss` |
| 5 | ASR / L1 | `tdt_greedy_decode` | `compute.tdtGreedyDecode` | `synop_tdt_greedy_decode` | `SynopCompute.TdtGreedyDecode` | `Compute.tdtGreedyDecode` | `synop.TdtGreedyDecode` |
| 6 | 로보틱스 / L1 | `fast_dct_action_encode` | `compute.fastDctActionEncode` | `synop_fast_dct_action_encode` | `SynopCompute.FastDctActionEncode` | `Compute.fastDctActionEncode` | `synop.FastDctActionEncode` |
| 7 | 로보틱스 / L1 | `fast_dct_action_decode` | `compute.fastDctActionDecode` | `synop_fast_dct_action_decode` | `SynopCompute.FastDctActionDecode` | `Compute.fastDctActionDecode` | `synop.FastDctActionDecode` |
| 8 | 로보틱스 / L3 | `rtc_blend_prefix_inpaint` | `nn.rtcBlendPrefixInpaint` | `synop_rtc_blend_prefix_inpaint` | `NnUtils.RtcBlendPrefixInpaint` | `Nn.rtcBlendPrefixInpaint` | `synop.RtcBlendPrefixInpaint` |
| 9 | 루프 비디오 / L3 | `latent_cycle_shift_frames` | `nn.latentCycleShiftFrames` | `synop_latent_cycle_shift_frames` | `NnUtils.LatentCycleShiftFrames` | `Nn.latentCycleShiftFrames` | `synop.LatentCycleShiftFrames` |
| 10 | 증류 / L6 | `mean_flow_step` | `framework.meanFlowStep` | `synop_mean_flow_step` | `RlOps.MeanFlowStep` | `Rl.meanFlowStep` | `synop.MeanFlowStep` |
| 11 | 증류 / L6 | `shortcut_scfm_step` | `framework.shortcutScfmStep` | `synop_shortcut_scfm_step` | `RlOps.ShortcutScfmStep` | `Rl.shortcutScfmStep` | `synop.ShortcutScfmStep` |
| 12 | 디퓨전 RL / L6 | `grpo_guard_regulated_ratio` | `rl.grpoGuardRegulatedRatio` | `synop_grpo_guard_regulated_ratio` | `RlOps.GrpoGuardRegulatedRatio` | `Rl.grpoGuardRegulatedRatio` | `synop.GrpoGuardRegulatedRatio` |
| 13 | 오디오 RL / L6 | `negative_wer_reward` | `rl.negativeWerReward` | `synop_negative_wer_reward` | `RlOps.NegativeWerReward` | `Rl.negativeWerReward` | `synop.NegativeWerReward` |
| 14 | 로보틱스 RL / L6 | `reinflow_step_loss` | `rl.reinflowStepLoss` | `synop_reinflow_step_loss` | `RlOps.ReinFlowStepLoss` | `Rl.reinFlowStepLoss` | `synop.ReinFlowStepLoss` |
| 15 | 로보틱스 RL / L6 | `fql_step` | `rl.fqlStep` | `synop_fql_step` | `RlOps.FqlStep` | `Rl.fqlStep` | `synop.FqlStep` |

### 4.2 8개 신규 고정 레이아웃 C99 ABI POD (`synop_c_rl.h`)

| POD 구조체 | 고정 크기 | 핵심 필드 |
| :--- | :---: | :--- |
| `SynopMeanFlowResult` | `64 B` | `r`, `t`, `interval_span`, `adaptive_weight`, `mse_loss`, `loss`, `effective_potential_loss`, `one_step_nfe_residual` |
| `SynopShortcutScfmResult` | `48 B` | `t`, `step_size_d`, `sc_loss`, `fm_loss`, `cumulative_loss`, `total_loss` |
| `SynopGrpoGuardConfig` | `40 B` | `target_std`, `variance_eps`, `eps_low`, `eps_high`, `center_log_ratios`, `always_normalize`, `_pad0[6]` |
| `SynopGrpoGuardResult` | `32 B` | `raw_mean`, `raw_std`, `normalization_scale`, `clip_fraction` |
| `SynopReinFlowConfig` | `56 B` | `clip_low`, `clip_high`, `entropy_coef`, `kl_beta`, `min_log_sigma`, `max_log_sigma`, `kl_kind`, `use_dr_grpo`, `_pad0[3]` |
| `SynopReinFlowResult` | `64 B` | `total_log_prob`, `importance_ratio`, `policy_loss`, `entropy`, `kl_loss`, `approx_kl`, `total_loss`, `clipped`, `_pad0[7]` |
| `SynopFqlConfig` | `40 B` | `gamma`, `alpha_distill`, `bc_weight`, `critic_weight`, `actor_weight` |
| `SynopFqlResult` | `64 B` | `bc_loss`, `td_target`, `td_error`, `critic_loss`, `distill_mse`, `actor_loss`, `total_loss`, `d_q_pred` |

---

## 5. 7개 호스트 언어 다국어 사용 예제

:::tabs group=lang
@tab [rs] Rust
```rust
use synop_compute::{
    fast_dct_action_decode, fast_dct_action_encode, radial_spatiotemporal_attn,
    sage_smooth_quant_attn, svg2_semantic_block_sparse_attn, tdt_greedy_decode,
    tdt_transducer_forward_loss, ComputeContext, DenseTensor,
};
use synop_framework::{
    fql_step, grpo_guard_regulated_ratio, mean_flow_step, negative_wer_reward,
    reinflow_step_loss, shortcut_scfm_step, FlowQlearningConfig, FqlStepInput,
    GrpoGuardConfig, MeanFlowConfig, ReinFlowConfig, ReinFlowTrajectoryInput,
    ShortcutScfmConfig,
};
use synop_nn::{LatentCycleShiftSchedule, RtcChunkStitcher};

let ctx = ComputeContext::cpu(4)?;
// Video sparse attention + Sage smooth-quant attention
let (rad_out, rad_density) = radial_spatiotemporal_attn(&ctx, &q, &k, &v, 4, 8, 4, true)?;
let (svg_out, svg_density) = svg2_semantic_block_sparse_attn(&ctx, &q, &k, &v, 4, 2, 4, false)?;
let _sage_out = sage_smooth_quant_attn(&ctx, &q, &k, &v, 8, false)?;

// ASR TDT loss + greedy decode + -WER reward
let _tdt_loss = tdt_transducer_forward_loss(&ctx, &tok_logits, &dur_logits, &[&[1, 2]], &[4], &[0, 1, 2], 0)?;
let (_toks, _ts, _skipped) = tdt_greedy_decode(&ctx, &frame_tok, &frame_dur, &[0, 1, 2], 0, 4)?;
let _wer_r = negative_wer_reward(&["pick", "red", "cube"], &["pick", "blue", "cube"]);

// FAST DCT action codec + RTC prefix inpainting + Latent Cycle Shift
let (toks_i32, _coeffs) = fast_dct_action_encode(&ctx, &actions, 10.0)?;
let _recon = fast_dct_action_decode(&ctx, &toks_i32, 10.0)?;
let _blended = RtcChunkStitcher::new(4, 2, 1, 1, 2.0)?.blend_prefix_inpaint(&prev_chunk, &prop_chunk)?;
let _shifted = LatentCycleShiftSchedule::new(4, 1)?.shift_frames(&ctx, &vid_latent, 1)?;

// L6 Distill (MeanFlow, Shortcut/SCFM) & RL (GRPO-Guard, ReinFlow, FQL)
let _mf = mean_flow_step(&[0.5, -0.2], &[0.6, -0.1], &[0.1, 0.05], 0.2, 0.8, &MeanFlowConfig::default())?;
let _sc = shortcut_scfm_step(&[0.4, 0.2], &[0.5, 0.1], &[0.3, 0.3], 0.25, 0.25, None, None, &ShortcutScfmConfig::default())?;
let _gg = grpo_guard_regulated_ratio(&[-0.6, -0.1, 0.2, 0.7], &GrpoGuardConfig::default())?;
let _rf = reinflow_step_loss(&ReinFlowTrajectoryInput { mu: &[&[0.1, -0.2]], log_sigma: &[&[-1.0, -1.0]], next_actions: &[&[0.12, -0.18]], old_log_prob: -0.5, advantage: 1.0, ref_log_prob: Some(-0.55) }, &ReinFlowConfig::default())?;
let _fq = fql_step(&FqlStepInput { v_pred: &[0.4, -0.3], a0_noise: &[0.1, 0.2], a1_data: &[0.5, -0.1], q_pred: 1.1, reward: 0.8, done: false, next_target_q: 0.9, a_1step: &[0.45, -0.12], a_flow_sg: &[0.48, -0.1], q_1step: 1.25, d_q_da: &[0.2, -0.1] }, &FlowQlearningConfig::default())?;
let _ = (rad_out, rad_density, svg_out, svg_density);
```

@tab [py] Python (Zero-NumPy)
```python
import synop
from synop import compute, distill, nn, rl

# Video sparse & Sage smooth-quant attention (0 NumPy)
rad_out, rad_density = compute.radial_spatiotemporal_attn(q, k, v, frames=4, spatial_tokens=8, base_band_width=4, causal_temporal=True)
svg_out, svg_density = compute.svg2_semantic_block_sparse_attn(q, k, v, num_clusters=4, top_k_clusters=2, kmeans_iters=4, causal=False)
sage_out = compute.sage_smooth_quant_attn(q, k, v, block_size=8, causal=False)

# Streaming ASR TDT loss + greedy decode + -WER reward
tdt_loss = compute.tdt_transducer_forward_loss(tok_logits, dur_logits, targets=[[1, 2]], input_lengths=[4], durations=[0, 1, 2], blank_id=0)
tokens, timestamps, skipped = compute.tdt_greedy_decode(frame_tok, frame_dur, durations=[0, 1, 2], blank_id=0, max_symbols_per_step=4)
wer_r = rl.negative_wer_reward("pick red cube", "pick blue cube")

# FAST DCT action codec, RTC prefix inpainting & Looped Video Latent Cycle Shift
tok_i32, coeffs_f32 = compute.fast_dct_action_encode(actions, scale=10.0)
recon_actions = compute.fast_dct_action_decode(tok_i32, scale=10.0)
blended = nn.rtc_blend_prefix_inpaint(prev_chunk, proposed_chunk, horizon=4, action_dim=2, committed_prefix_len=1, delay_steps=1, soft_mask_decay=2.0)
shifted = nn.latent_cycle_shift_frames(video_latent, shift_offset=1, inverse=False)

# L6 Distillation (distill::) & Online/Offline RL (rl::)
mf = distill.mean_flow_step([0.5, -0.2], [0.6, -0.1], [0.1, 0.05], r=0.2, t=0.8)
sc = distill.shortcut_scfm_step([0.4, 0.2], [0.5, 0.1], [0.3, 0.3], t=0.25, step_size_d=0.25)
gg = rl.grpo_guard_regulated_ratio([-0.6, -0.1, 0.2, 0.7])
rf = rl.reinflow_step_loss([[0.1, -0.2]], [[-1.0, -1.0]], [[0.12, -0.18]], old_log_prob=-0.5, advantage=1.0, ref_log_prob=-0.55)
fq = rl.fql_step([0.4, -0.3], [0.1, 0.2], [0.5, -0.1], 1.1, 0.8, False, 0.9, [0.45, -0.12], [0.48, -0.1], 1.25, [0.2, -0.1])
```

실행 가능한 전체 제로-NumPy 스크립트: [`examples/python/multimodal_6domains_quickstart.py`](https://github.com/synop-rs/SynOP/blob/main/examples/python/multimodal_6domains_quickstart.py).

@tab [ts] TypeScript (Node-API v9)
```ts
import { Tensor, compute, framework, nn, rl } from "@synop-rs/synop";

// Video sparse attention + Sage smooth-quant attention + FAST DCT codec
const rad = compute.radialSpatiotemporalAttn(q, k, v, 4, 8, 4, true);
const svg = compute.svg2SemanticBlockSparseAttn(q, k, v, 4, 2, 4, false);
using sageOut = compute.sageSmoothQuantAttn(q, k, v, 8, false);
const tdtLoss = compute.tdtTransducerForwardLoss(tokLogits, durLogits, [[1, 2]], [4], [0, 1, 2], 0);
const tdtDec = compute.tdtGreedyDecode(frameTok, frameDur, [0, 1, 2], 0, 4);
const dct = compute.fastDctActionEncode(actions, 10.0);
using recon = compute.fastDctActionDecode(dct.tokens, 10.0);

// Looped video cycle shift + RTC prefix inpainting
using shifted = nn.latentCycleShiftFrames(videoLatent, 1, false);
const blended = nn.rtcBlendPrefixInpaint(prevChunk, proposedChunk, 4, 2, 1, 1, 2.0);

// L6 Distill & RL
const mf = framework.meanFlowStep([0.5, -0.2], [0.6, -0.1], [0.1, 0.05], 0.2, 0.8);
const sc = framework.shortcutScfmStep([0.4, 0.2], [0.5, 0.1], [0.3, 0.3], 0.25, 0.25);
const gg = rl.grpoGuardRegulatedRatio([-0.6, -0.1, 0.2, 0.7]);
const werR = rl.negativeWerReward(["pick", "red", "cube"], ["pick", "blue", "cube"]);
const rf = rl.reinflowStepLoss([[0.1, -0.2]], [[-1.0, -1.0]], [[0.12, -0.18]], -0.5, 1.0, { refLogProb: -0.55 });
const fq = rl.fqlStep({ vPred: [0.4, -0.3], a0Noise: [0.1, 0.2], a1Data: [0.5, -0.1], qPred: 1.1, reward: 0.8, done: false, nextTargetQ: 0.9, a1Step: [0.45, -0.12], aFlowSg: [0.48, -0.1], q1Step: 1.25, dQDa: [0.2, -0.1] });
rad.out[Symbol.dispose](); svg.out[Symbol.dispose](); dct.tokens[Symbol.dispose](); dct.coeffs[Symbol.dispose]();
```

@tab [cpp] C99 / C++20
```cpp
#include "synop/synop.hpp"

// L1 Compute: Radial, SVG2, Sage, TDT, FAST DCT (-fno-exceptions -fno-rtti)
auto rad = synop::compute::radial_spatiotemporal_attn(q, k, v, 4, 8, 4, true);
auto svg = synop::compute::svg2_semantic_block_sparse_attn(q, k, v, 4, 2, 4, false);
auto sage = synop::compute::sage_smooth_quant_attn(q, k, v, 8, false);
auto tdt_l = synop::compute::tdt_transducer_forward_loss(tok_l, dur_l, targets_flat, tgt_lens, in_lens, durs, 0);
auto tdt_d = synop::compute::tdt_greedy_decode(frame_tok, frame_dur, durs, 0, 4);
auto enc = synop::compute::fast_dct_action_encode(actions, 10.0f);
auto dec = synop::compute::fast_dct_action_decode(enc.value().tokens_i32, 10.0f);

// L3 NN: RTC prefix inpainting + Latent Cycle Shift
auto blended = synop::nn::rtc_blend_prefix_inpaint(prev_chunk, prop_chunk, 4, 2, 1, 1, 2.0f);
auto shifted = synop::nn::latent_cycle_shift_frames(video_latent, 1, false);

// L6 Distill & RL: MeanFlow, Shortcut/SCFM, GRPO-Guard, -WER, ReinFlow, FQL
auto mf = synop::rl::mean_flow_step(u_pred, v_t, jvp, 0.2, 0.8);
auto sc = synop::rl::shortcut_scfm_step(s_2d, s_1, s_2, 0.25, 0.25);
auto gg = synop::rl::grpo_guard_regulated_ratio(group_log_ratios);
auto wer = synop::rl::negative_wer_reward(ref_words, hyp_words);
auto rf = synop::rl::reinflow_step_loss(mu_flat, log_sig_flat, next_act_flat, 1, 2, -0.5, 1.0, -0.55);
auto fq = synop::rl::fql_step(v_pred, a0, a1, a_1step, a_flow_sg, d_q_da, 1.1, 0.8, false, 0.9, 1.25);
```

@tab [cs] C# / .NET 8
```csharp
using SynOP.Compute;
using SynOP.Nn;
using SynOP.Rl;

// L1 Compute: Radial, SVG2, Sage, TDT, FAST DCT (0 NuGet runtime deps)
using var rad = SynopCompute.RadialSpatiotemporalAttn(q, k, v, 4, 8, 4, causalTemporal: true).Unwrap();
using var svg = SynopCompute.Svg2SemanticBlockSparseAttn(q, k, v, 4, 2, 4, causal: false).Unwrap();
using var sage = SynopCompute.SageSmoothQuantAttn(q, k, v, 8, causal: false).Unwrap();
float tdtLoss = SynopCompute.TdtTransducerForwardLoss(tokLogits, durLogits, targetsFlat, tgtLens, inLens, durations, 0).Unwrap();
var tdtDec = SynopCompute.TdtGreedyDecode(frameTok, frameDur, durations, 0, 4).Unwrap();
using var dct = SynopCompute.FastDctActionEncode(actions, scale: 10.0f).Unwrap();
using var recon = SynopCompute.FastDctActionDecode(dct.TokensI32, scale: 10.0f).Unwrap();

// L3 NN: RTC prefix inpainting + Looped Video Latent Cycle Shift
float[] blended = NnUtils.RtcBlendPrefixInpaint(prevChunk, propChunk, 4, 2, 1, 1, 2.0f).Unwrap();
using var shifted = NnUtils.LatentCycleShiftFrames(videoLatent, shiftOffset: 1, inverse: false).Unwrap();

// L6 Distill & RL: MeanFlow, Shortcut/SCFM, GRPO-Guard, -WER, ReinFlow, FQL
var mf = RlOps.MeanFlowStep(uPred, vT, jvp, r: 0.2, t: 0.8).Unwrap();
var sc = RlOps.ShortcutScfmStep(s2d, s1, s2, t: 0.25, stepSizeD: 0.25).Unwrap();
var gg = RlOps.GrpoGuardRegulatedRatio(groupLogRatios).Unwrap();
double wer = RlOps.NegativeWerReward(new[] { "pick", "red", "cube" }, new[] { "pick", "blue", "cube" }).Unwrap();
var rf = RlOps.ReinFlowStepLoss(muFlat, logSigFlat, nextActFlat, 1, 2, -0.5, 1.0, refLogProb: -0.55).Unwrap();
var fq = RlOps.FqlStep(vPred, a0, a1, a1Step, aFlowSg, dQDa, 1.1, 0.8, false, 0.9, 1.25).Unwrap();
```

@tab [java] Java 23 (Panama FFM)
```java
import java.util.List;
import rs.synop.compute.Compute;
import rs.synop.nn.Nn;
import rs.synop.rl.Rl;

// L1 Compute + L3 NN (0 runtime JARs, AutoCloseable RAII)
try (var rad = Compute.radialSpatiotemporalAttn(q, k, v, 4, 8, 4, true).unwrap();
     var svg = Compute.svg2SemanticBlockSparseAttn(q, k, v, 4, 2, 4, false).unwrap();
     var sage = Compute.sageSmoothQuantAttn(q, k, v, 8, false).unwrap();
     var dct = Compute.fastDctActionEncode(actions, 10.0f, true).unwrap();
     var recon = Compute.fastDctActionDecode(dct.tokens(), 10.0f).unwrap();
     var shifted = Nn.latentCycleShiftFrames(videoLatent, 1, false).unwrap()) {
    float tdtLoss = Compute.tdtTransducerForwardLoss(tokLogits, durLogits, targetsFlat, tgtLens, inLens, durations, 0).unwrap();
    var tdtDec = Compute.tdtGreedyDecode(frameTok, frameDur, durations, 0, 4).unwrap();
    float[] blended = Nn.rtcBlendPrefixInpaint(prevChunk, propChunk, 4, 2, 1, 1, 2.0f).unwrap();

    // L6 Distill & RL
    var mf = Rl.meanFlowStep(uPred, vT, jvp, 0.2, 0.8, 1.0, 1e-3, null, true).unwrap();
    var sc = Rl.shortcutScfmStep(s2d, s1, s2, 0.25, 0.25, null, null, null, 1.0, 0.25, 0.1, true).unwrap();
    var gg = Rl.grpoGuardRegulatedRatio(groupLogRatios, null, true).unwrap();
    double wer = Rl.negativeWerReward(List.of("pick", "red", "cube"), List.of("pick", "blue", "cube")).unwrap();
    var rf = Rl.reinFlowStepLoss(muFlat, logSigFlat, nextActFlat, 1, 2, -0.5, 1.0, -0.55, null, true).unwrap();
    var fq = Rl.fqlStep(vPred, a0, a1, a1Step, aFlowSg, dQDa, 1.1, 0.8, false, 0.9, 1.25, null, true).unwrap();
}
```

@tab [go] Go 1.22+ (cgo)
```go
import "github.com/synop-rs/SynOP/go/synop"

// L1 Compute + L3 NN (0 external Go modules, io.Closer RAII + LockOSThread TLS)
radOut, radDensity, err := synop.RadialSpatiotemporalAttn(q, k, v, 4, 8, 4, true)
defer radOut.Close()
svgOut, svgDensity, err := synop.Svg2SemanticBlockSparseAttn(q, k, v, 4, 2, 4, false)
defer svgOut.Close()
sageOut, err := synop.SageSmoothQuantAttn(q, k, v, 8, false)
defer sageOut.Close()
tdtLoss, err := synop.TdtTransducerForwardLoss(tokLogits, durLogits, targets, inLens, durations, 0)
tdtDec, err := synop.TdtGreedyDecode(frameTok, frameDur, durations, 0, 4)
tokI32, coeffsF32, err := synop.FastDctActionEncode(actions, 10.0, true)
defer tokI32.Close(); defer coeffsF32.Close()
recon, err := synop.FastDctActionDecode(tokI32, 10.0)
defer recon.Close()
blended, err := synop.RtcBlendPrefixInpaint(prevChunk, propChunk, 4, 2, 1, 1, 2.0)
shifted, err := synop.LatentCycleShiftFrames(videoLatent, 1, false)
defer shifted.Close()

// L6 Distill & RL
mf, err := synop.MeanFlowStep(uPred, vT, jvp, 0.2, 0.8, 1.0, 1e-3, nil)
sc, err := synop.ShortcutScfmStep(s2d, s1, s2, 0.25, 0.25, nil, nil, nil, 1.0, 0.25, 0.1)
gg, err := synop.GrpoGuardRegulatedRatio(groupLogRatios, nil)
wer, err := synop.NegativeWerReward([]string{"pick", "red", "cube"}, []string{"pick", "blue", "cube"})
refLp := -0.55
rf, err := synop.ReinFlowStepLoss(muFlat, logSigFlat, nextActFlat, 1, 2, -0.5, 1.0, &refLp, nil)
fq, err := synop.FqlStep(vPred, a0, a1, a1Step, aFlowSg, dQDa, 1.1, 0.8, false, 0.9, 1.25, nil)
```
:::

---

## 6. 핵심 참고 논문 및 구현 객체 매핑

6대 프론티어 도메인에 속한 모든 핵심 알고리즘의 심층 이론·수식 및 벤치마크 레퍼런스는 아래 4권의 논문 레퍼런스 백과사전에서 확인할 수 있습니다.

- [논문 레퍼런스 백과사전: 디퓨전 · 플로우 · 비디오 · 월드 모델](papers-diffusion-flow-video-and-world-models.html)
- [논문 레퍼런스 백과사전: 음성 · 오디오 · 피지컬 AI VLA](papers-speech-audio-and-physical-ai-vla.html)
- [논문 레퍼런스 백과사전: 루프 모델 · Mobius · 추측 디코딩](papers-looped-models-mobius-and-speculative.html)
- [논문 레퍼런스 백과사전: RL · 정렬 · 증류 · RLCD](papers-rl-alignment-distillation-and-rlcd.html)

| 도메인 | SynOP 구현 객체 / 함수 | 핵심 원천 논문 | 출처 / arXiv | 백과사전 권 |
| :--- | :--- | :--- | :--- | :--- |
| **이미지 디퓨전** | `TransportFormulation::RectifiedFlow`, `ConditionedDiTBlock` | Liu et al. (2023), *Rectified Flow*; Peebles & Xie (2023), *DiT* | `arXiv:2209.03003` · `arXiv:2212.09748` | [디퓨전·비디오](papers-diffusion-flow-video-and-world-models.html) |
| **이미지 디퓨전** | `sage_smooth_quant_attn` | Zhang et al. (2025), *SageAttention: Accurate 8-Bit Attention* | ICLR 2025 · `arXiv:2410.02367` | [디퓨전·비디오](papers-diffusion-flow-video-and-world-models.html) |
| **이미지 디퓨전** | `ShortcutScfmTrainer`, `shortcut_scfm_step`, `MeanFlowTrainer`, `mean_flow_step` | Frans et al. (2025), *Shortcut Models*; Geng et al. (2025), *MeanFlow* | ICLR 2025 · `arXiv:2410.12557` · NeurIPS 2025 · `arXiv:2505.13447` | [디퓨전·비디오](papers-diffusion-flow-video-and-world-models.html) |
| **이미지 디퓨전** | `DiffusionStepCacheRuntime` (TeaCache), `TaylorSeerForecaster` | Liu et al. (2024), *TeaCache*; Liu et al. (2025), *TaylorSeers* | `arXiv:2411.19108` · ICCV 2025 · `arXiv:2503.06923` | [디퓨전·비디오](papers-diffusion-flow-video-and-world-models.html) |
| **디퓨전 RL** | `FlowGrpoTrainer`, `GrpoGuardConfig`, `grpo_guard_regulated_ratio` | Liu et al. (2025), *Flow-GRPO*; Wang et al. (2025), *GRPO-Guard* | NeurIPS 2025 · `arXiv:2505.05470` · `arXiv:2510.22319` | [RL·증류·RLCD](papers-rl-alignment-distillation-and-rlcd.html) |
| **루프 디퓨전** | `LoopedDiTBlock`, `DualLoopStateCarry` | Lee et al. (2026), *LoopMDM*; Chng et al. (2026), *Looped-DiT*; Angelis et al. (2026), *Don't Restart the Loop* | `arXiv:2605.26106` · `arXiv:2609.40305` · `arXiv:2612.24815` | [루프·Mobius](papers-looped-models-mobius-and-speculative.html) |
| **Intern 시리즈** | `HierarchicalVideoCompressor` (HiCo), `VisualResolutionRouter` (ViR), `DecoupledVisionPrefillPipeline` (DvD), `CascadeRlOrchestrator` | Wang et al. (2025), *InternVideo2.5*; InternVL Team (2025), *InternVL3.5* | `arXiv:2501.12386` · `arXiv:2508.18265` | [루프·Mobius](papers-looped-models-mobius-and-speculative.html) |
| **Intern-S2-Mobius** | `SharedMemoryFfnPool`, `MobiusBackwardResidual`, `MobiusDecoupledBlock`, `MobiusAttentionReasoner` | Intern-S2-Mobius Team / Shanghai AI Lab (2026), *Intern-S2-Mobius: Foundation Model with Decoupled Knowledge and Reasoning* | `arXiv:2608.14290` | [루프·Mobius](papers-looped-models-mobius-and-speculative.html) |
| **스트리밍 ASR** | `tdt_transducer_forward_loss`, `tdt_greedy_decode`, `TdtTransducerHead` | Xu et al. / NVIDIA (2023), *Efficient Sequence Transduction by Jointly Predicting Tokens and Durations (TDT)* | ICML 2023 · `arXiv:2304.06795` | [음성·피지컬 AI](papers-speech-audio-and-physical-ai-vla.html) |
| **전이중 음성** | `DelayedStreamsCodecAdapter`, `ErgodicSlidingWindowEncoder` | Défossez et al. / Kyutai (2024), *Moshi*; Kudlur et al. (2026), *Moonshine v2* | `arXiv:2410.00037` · `arXiv:2602.12241` | [음성·피지컬 AI](papers-speech-audio-and-physical-ai-vla.html) |
| **비디오·월드 모델** | `DiffusionForcing`, `CausVidWorldDistillTrainer`, `FramePackContextCompressor`, `SelfForcingVideoTrainer`, `RollingVideoKvCache` | Chen et al. (2024), *Diffusion Forcing*; Yin et al. (2025), *CausVid*; Zhang et al. (2025), *FramePack*; Huang et al. (2025), *Self Forcing* | `arXiv:2407.01392` · `arXiv:2412.07772` · `arXiv:2504.12626` · `arXiv:2506.08009` | [디퓨전·비디오](papers-diffusion-flow-video-and-world-models.html) |
| **비디오 희소 어텐션** | `svg2_semantic_block_sparse_attn`, `radial_spatiotemporal_attn` | Yang et al. (2025), *Sparse VideoGen2*; Li et al. (2025), *Radial Attention* | NeurIPS 2025 · `arXiv:2505.18875` · `arXiv:2506.19852` | [디퓨전·비디오](papers-diffusion-flow-video-and-world-models.html) |
| **피지컬 AI VLA** | `fast_dct_action_encode` / `decode`, `RtcChunkStitcher`, `AsyncDualSystemCoordinator`, `Vjepa3dPredictorBlock` | Pertsch et al. (2025), *FAST*; NVIDIA (2025), *GR00T N1*; Black et al. (2025), *RTC*; Assran et al. (2025), *V-JEPA 2* | `arXiv:2501.09747` · `arXiv:2503.14734` · `arXiv:2506.07339` · `arXiv:2506.09985` | [음성·피지컬 AI](papers-speech-audio-and-physical-ai-vla.html) |
| **로보틱스 플로우 RL** | `FlowQlearningTrainer` (`fql_step`), `ReinFlowTrainer` (`reinflow_step_loss`) | Park, Li & Levine (2025), *Flow Q-Learning*; Zhang et al. (2025), *ReinFlow* | ICML 2025 · `arXiv:2502.02538` · NeurIPS 2025 · `arXiv:2505.22094` | [음성·피지컬 AI](papers-speech-audio-and-physical-ai-vla.html) |

---

**관련 가이드**: [04 — 모델 및 고처리량 서빙](../guides/04-models-and-serving.html) · [05 — 범용 RL 및 사후 학습](../guides/05-universal-rl-and-post-training.html) · [08 — 다중 언어 네이티브 연동 및 게임·모바일 엔진](../guides/08-polyglot-interop-and-engines.html) · [루프 모델 및 DLoop 가속 아키텍처](looped-models-and-dloop-acceleration.html) · [보정된 System-1 의사결정과 RLCD](calibrated-decisions-and-rlcd.html)
