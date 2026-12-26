# 연구 논문 레퍼런스 백과사전 — 제3권: 이미지 디퓨전, 플로우 매칭, 비디오 생성, 비전/3D 및 인터랙티브 월드 모델

:::tldr
- **범위 및 근거 검증** | 제3권은 **이미지 디퓨전 및 플로우 매칭**, **소수 스텝 플로우/일관성 증류 및 스텝 캐싱**, **디퓨전 선호 정렬 및 온라인 RL**, **시공간 비디오 디퓨전 및 희소/양자화 어텐션**, **자기회귀 인과 비디오 및 컨텍스트 패킹**, **멀티모달 비전-언어 효율화**, **인터랙티브 월드 모델**, 그리고 **비전 백본 및 3D 뉴럴 렌더링** 분야의 **피어리뷰 및 arXiv 연구 논문 65편**을 SynOP 계층 1, 3, 5, 6 및 외부 `SynOP-Serve`에 실제로 검증된 Rust `struct`, `enum`, `trait`, `fn` 구현체에 직접 매핑합니다.
- **엄격한 계층 격리 (`INV-5`)** | 수학적 연산 커널은 Layer 1(`synop-compute`), 미분 가능 아키텍처 프리미티브는 Layer 3(`synop-nn`, `synop-vision`, `synop-3d`), 학습 의존성 0개의 순수 추론 런타임은 Layer 5(`synop-serve`), 엄격히 분류된 트레이너(`distill::`, `alignment::`, `rl::`)는 Layer 6(`synop-framework`), 구체 모델 서빙 카탈로그는 독립 `SynOP-Serve`에 배치됩니다.
- **객체 단위 정밀 기술** | 구현된 모든 심볼은 정확한 크레이트·모듈 경로, 원문 식별자, 설정 불변식, 수학적 정식화, 그리고 학습(Training) 대 서빙(Serving) 생명주기 역할과 함께 하나씩 기술됩니다.
:::

---

## 아키텍처 지도: 연구 논문에서 SynOP L1 / L3 / L5 / L6 / Serving 객체로

```mermaid
flowchart TD
    subgraph PAPERS["연구 문헌 기반 (65편 검증)"]
        P1["Flow Matching / Rectified Flow / DDPM / DDIM / EDM / DPM-Solver++"]
        P2["MeanFlow / Shortcut / SCFM / sCM (TrigFlow) / DMD & DMD2"]
        P3["TeaCache / TaylorSeer / Radial Attn / SVG2 / SageAttention2"]
        P4["ReFL / DRaFT / Diffusion-DPO / DDPO / Flow-GRPO / DanceGRPO / GRPO-Guard"]
        P5["DiT / SD3 MMDiT / Wan 2.1-2.2 / Mobius Shift / Diffusion Forcing / CausVid / Self-Forcing / FramePack"]
        P6["InternVL3.5 (ViR, DvD, Cascade RL) / InternVideo2.5 (HiCo)"]
        P7["V-JEPA 2-AC / DreamerV3 / Cosmos / DIAMOND / Genie / IRIS"]
        P8["ResNet / ViT / Swin / ConvNeXt / Deformable DETR / FPN / SENet / 3DGS / NeRF / Instant-NGP / PointNet++"]
    end

    subgraph L1["Layer 1: synop-compute (CPU + CUDA NVRTC 커널)"]
        C1["radial_spatiotemporal_attn / svg2_semantic_block_sparse_attn / sage_smooth_quant_attn"]
        C2["roi_align_2d / grid_sample_2d / giou_loss_boxes / nms_2d / window_partition_2d"]
        C3["gaussian_3d_project_splats / gaussian_splat_rasterize_fwd / hash_grid_encode_fwd / nerf_volume_render_fwd"]
    end

    subgraph L3["Layer 3: synop-nn / synop-vision / synop-3d (미분 가능 모듈)"]
        N1["NoiseFlowScheduler / TransportFormulation / FlowMapConditioner / SinusoidalTimestepEmbed / cfg_combine"]
        N2["ConditionedDiTBlock / MMDiTBlock / LoopedDiTBlock / DualLoopStateCarry / LatentCycleShiftSchedule"]
        N3["CausalConv3d / ConvTranspose3d / PatchEmbed3d / Unpatchify3d / TaylorSeerForecaster"]
        N4["VisualResolutionRouter / HierarchicalVideoCompressor / Vjepa3dPredictorBlock / ActionConditionedDynamics"]
        N5["ResidualBlock / VitVisionBlock / SwinTransformerBlock / ConvNeXtBlock / MultiScaleDeformableAttention / FeaturePyramidNetwork"]
        N6["GaussianSplat3dScene / InstantNgpNerfModel / PointNet2SetAbstraction"]
    end

    subgraph L5["Layer 5: synop-serve (순수 추론 런타임, INV-5)"]
        S1["DiffusionStepCacheRuntime (TeaCache + TaylorSeer)"]
        S2["RollingVideoKvCache / FramePackContextCompressor"]
        S3["DecoupledVisionPrefillPipeline (DvD)"]
    end

    subgraph L6["Layer 6: synop-framework (증류, 정렬 및 RL 트레이너)"]
        F1["distill:: MeanFlowTrainer / ShortcutScfmTrainer / ScmTrainer / DmdTrainer / CausVidWorldDistillTrainer / SelfForcingVideoTrainer / ReflTrainer"]
        F2["alignment:: DiffusionDpoTrainer / diffusion_dpo_loss"]
        F3["rl:: FlowGrpoTrainer (GrpoGuardConfig) / VideoGrpoTrainer / CascadeRlOrchestrator / DreamerTrainer"]
    end

    subgraph SERVE["외부: SynOP-Serve (모델 서빙 카탈로그)"]
        E1["UniversalImageGenEngine (MMDiT / DiT / UNet / LoopedDiT + DPM-Solver++ 2M)"]
        E2["UniversalVideoGenEngine (Wan 2.1-2.2 MoE / FramePack / CausVid / Self-Forcing + CausalVideoVae3d)"]
        E3["UniversalMllmEngine (ViR + HiCo + DvD + 20종 MLLM 카탈로그)"]
        E4["UniversalWorldModelEngine (DiffusionForcing / AutoregressiveToken / LatentDynamics + MPC/CEM)"]
    end

    P1 --> N1
    P1 --> E1
    P2 --> F1
    P3 --> C1
    P3 --> N3
    P3 --> S1
    P4 --> F1
    P4 --> F2
    P4 --> F3
    P5 --> N2
    P5 --> N3
    P5 --> S2
    P5 --> F1
    P5 --> E2
    P6 --> N4
    P6 --> S3
    P6 --> F3
    P6 --> E3
    P7 --> N4
    P7 --> F3
    P7 --> E4
    P8 --> C2
    P8 --> C3
    P8 --> N5
    P8 --> N6
    C1 --> E2
    N1 --> E1
    N2 --> E1
    N2 --> E2
    N3 --> E2
    N4 --> E3
    N4 --> E4
    S1 --> E1
    S1 --> E2
    S2 --> E2
    S2 --> E4
    S3 --> E3
```

---

## 1. 연속 시간 플로우 매칭, 정류 플로우 및 디퓨전 솔버

### 1.1 핵심 연구 논문

1. **DDPM** — Jonathan Ho, Ajay Jain, Pieter Abbeel (UC Berkeley), *"Denoising Diffusion Probabilistic Models"*, NeurIPS 2020, [`arXiv:2006.11239`](https://arxiv.org/abs/2006.11239).
   - **핵심 통찰 및 수학**: 데이터 생성을 이산 시간 가우시안 마르코프 노이즈 주입 체인 $q(x_t \mid x_0) = \mathcal{N}\!\big(\sqrt{\bar{\alpha}_t}\,x_0, (1 - \bar{\alpha}_t) I\big)$ ($\bar{\alpha}_t = \prod_{s=1}^t (1 - \beta_s)$)의 역과정으로 모델링합니다. 단순화된 $\epsilon$-예측 MSE $\mathbb{E}_{t, x_0, \epsilon}\!\left[\|\epsilon - \epsilon_\theta(x_t, t)\|_2^2\right]$로 학습하며, 역과정 사후 분산으로 $\tilde{\beta}_t = \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t}\beta_t$ (`FixedSmall`) 또는 $\beta_t$ (`FixedLarge`)를 선택합니다.
2. **Improved DDPM** — Alex Nichol, Prafulla Dhariwal (OpenAI), *"Improved Denoising Diffusion Probabilistic Models"*, ICML 2021, [`arXiv:2102.09672`](https://arxiv.org/abs/2102.09672).
   - **핵심 통찰 및 수학**: $t \to T$ 부근에서 신호를 지나치게 급격히 파괴하는 선형 $\beta_t$ 스케줄을 코사인 누적 알파 스케줄로 대체합니다:
     $$\bar{\alpha}_t = \frac{f(t)}{f(0)}, \qquad f(t) = \cos^2\!\left(\frac{t/T + s}{1 + s}\cdot\frac{\pi}{2}\right).$$
3. **DDIM** — Jiaming Song, Chenlin Meng, Stefano Ermon (Stanford), *"Denoising Diffusion Implicit Models"*, ICLR 2021, [`arXiv:2010.02502`](https://arxiv.org/abs/2010.02502).
   - **핵심 통찰 및 수학**: 동일한 주변 분포 $q(x_t \mid x_0)$를 공유하는 비마르코프 추론 궤적으로 DDPM을 일반화하여 부분 시퀀스 스텝 건너뛰기를 허용합니다:
     $$x_{t_{\text{next}}} = \sqrt{\bar{\alpha}_{t_{\text{next}}}}\,\hat{x}_0(x_t, \epsilon_\theta) + \sqrt{1 - \bar{\alpha}_{t_{\text{next}}} - \sigma_t^2}\,\epsilon_\theta(x_t, t) + \sigma_t z, \qquad \sigma_t = \eta \sqrt{\frac{1 - \bar{\alpha}_{t_{\text{next}}}}{1 - \bar{\alpha}_t}\left(1 - \frac{\bar{\alpha}_t}{\bar{\alpha}_{t_{\text{next}}}}\right)},$$
     여기서 $\eta = 0$이면 결정론적 확률 흐름(probability-flow) ODE 샘플러가 됩니다.
4. **Classifier-Free Diffusion Guidance (CFG)** — Jonathan Ho, Tim Salimans (Google Research), *"Classifier-Free Diffusion Guidance"*, NeurIPS 2021 Workshop / 2022, [`arXiv:2207.12598`](https://arxiv.org/abs/2207.12598).
   - **핵심 통찰 및 수학**: 조건부 및 널(null) 조건부 스코어/속도 추정기를 공동 학습한 뒤, 보조 분류기 없이 조건부 스코어 방향으로 외삽합니다:
     $$\tilde{f}_\theta(x_t, c) = f_\theta(x_t, \varnothing) + w\big(f_\theta(x_t, c) - f_\theta(x_t, \varnothing)\big).$$
5. **EDM** — Tero Karras, Miika Aittala, Timo Aila, Samuli Laine (NVIDIA), *"Elucidating the Design Space of Diffusion-Based Generative Models"*, NeurIPS 2022, [`arXiv:2206.00364`](https://arxiv.org/abs/2206.00364).
   - **핵심 통찰 및 수학**: 프리컨디셔닝, 노이즈 스케줄, ODE/SDE 적분을 분리하고, 결정론적 적분 스텝 직전에 노이즈 레벨을 $\hat{\sigma}_i = \sigma_i(1 + \gamma_i)$ ($\gamma_i = \min(S_{\text{churn}} / N, \sqrt{2} - 1)$)로 일시 상향하는 제어된 확률적 천(churn; `S_churn`, `S_tmin`, `S_tmax`, `S_noise`)을 도입합니다.
6. **DPM-Solver & DPM-Solver++** — Cheng Lu, Yuhao Zhou, Fan Bao, Jianfei Chen, Chongxuan Li, Jun Zhu (Tsinghua), *"DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps"*, NeurIPS 2022, [`arXiv:2206.00927`](https://arxiv.org/abs/2206.00927); *"DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models"*, 2022, [`arXiv:2211.01095`](https://arxiv.org/abs/2211.01095).
   - **핵심 통찰 및 수학**: 가이드 샘플링의 수치 안정성을 위해 데이터 예측 $D_\theta(x_t, t) \approx \hat{x}_0$를 사용하여 디퓨전 확률 흐름 ODE를 로그-SNR 공간 $\lambda_t = \ln(\alpha_t / \sigma_t)$에서 정식화합니다. $h_i = \lambda_{t_{\text{next}}} - \lambda_{t}$, $r_i = h_{i-1} / h_i$에 대한 2차 다단계 업데이트(DPM-Solver++ 2M)는 다음과 같습니다:
     $$D_{\text{eff}} = \left(1 + \frac{1}{2 r_i}\right) D_i - \frac{1}{2 r_i} D_{i-1}, \qquad x_{t_{\text{next}}} = \frac{\sigma_{t_{\text{next}}}}{\sigma_t} x_t + \alpha_{t_{\text{next}}}\big(1 - e^{-h_i}\big) D_{\text{eff}}.$$
7. **Input Perturbation** — Mang Ning, Enver Sangineto, Angelo Porrello, Simone Calderara, Rita Cucchiara (Utrecht / Modena), *"Input Perturbation Reduces Exposure Bias in Diffusion Models"*, ICML 2023, [`arXiv:2301.11706`](https://arxiv.org/abs/2301.11706).
   - **핵심 통찰 및 수학**: 순방향 노이즈 입력 $x_t$에만 섭동 노이즈 $\epsilon_{\text{in}} = \epsilon + \gamma \xi$ ($\xi \sim \mathcal{N}(0, I)$)를 주입하고 회귀 타깃으로는 섭동되지 않은 깨끗한 $\epsilon$을 유지함으로써 학습-추론 간 노출 편향(exposure bias)을 완화합니다.
8. **Flow Matching** — Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, Matt Le (Meta FAIR / Weizmann), *"Flow Matching for Generative Modeling"*, ICLR 2023, [`arXiv:2210.02747`](https://arxiv.org/abs/2210.02747).
   - **핵심 통찰 및 수학**: 조건부 가우시안 확률 경로 $p_t(x \mid x_1)$를 생성하는 조건부 벡터장 $u_t(x \mid x_1)$에 신경망 속도장 $v_\theta(x_t, t)$를 회귀시켜 시뮬레이션 없이(simulation-free) 연속 정규화 플로우를 학습하며, 다루기 어려운 주변 플로우 매칭과 기댓값 그래디언트가 동일함을 증명합니다. 최적 수송(OT) 선형 변위 경로에서는 반직선(ray)을 따라 속도가 상수로 유지됩니다.
9. **Rectified Flow** — Xingchao Liu, Chengyue Gong, Qiang Liu (UT Austin), *"Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow"*, ICLR 2023, [`arXiv:2209.03003`](https://arxiv.org/abs/2209.03003).
   - **핵심 통찰 및 수학**: 노이즈 $\epsilon \sim \mathcal{N}(0, I)$와 데이터 $x_0$를 직선 궤적 $x_t = (1 - t) x_0 + t \epsilon$, 목표 속도 $v = \epsilon - x_0$, 정확한 오일러 ODE 스텝 $x_{t_{\text{next}}} = x_t + (t_{\text{next}} - t) v_\theta(x_t, t)$로 결합합니다. 재귀적 리플로우(reflow)는 볼록 수송 비용을 증가시키지 않으면서 궤적을 직선화합니다.

### 1.2 구현된 SynOP 객체

- **`NoiseScheduleKind`** (`enum`, `synop-nn` :: `synop_nn::diffusion_flow::scheduler::NoiseScheduleKind`, `synop_nn::diffusion_flow::NoiseScheduleKind`로 재수출)
  - **배리언트 및 불변식**:
    - `DdpmLinear { num_train_steps: usize, beta_start: f32, beta_end: f32 }` (`num_train_steps >= 2`, `0 < beta_start < beta_end < 1`)
    - `DdpmCosine { num_train_steps: usize, s: f32 }` (`num_train_steps >= 2`, `s >= 0.0`, $\bar{\alpha}_t \in [10^{-5}, 0.9999]$ 클램핑)
    - `Ddim { num_train_steps: usize, beta_start: f32, beta_end: f32, eta: f32 }` (`eta`를 `[0.0, 1.0]`으로 클램핑)
    - `RectifiedFlow { shift: f32 }` (`shift > 0.0`; `shift > 1.0`이면 SD3/Flux/Wan 해상도 시간 시프트 $t' = \frac{s \cdot t}{1 + (s - 1) t}$ 적용)
  - **생명주기**: L3/L6 순방향 노이즈 주입(학습)과 L3/`SynOP-Serve` 역방향 ODE/SDE 적분(서빙)에서 공용으로 사용됩니다.
- **`PredictionType`** (`enum`, `synop-nn` :: `synop_nn::diffusion_flow::PredictionType`)
  - **배리언트**: `Epsilon`(기본 노이즈 예측), `Sample`(깨끗한 $x_0$ 직접 예측), `VPrediction`($v = \sqrt{\bar{\alpha}_t}\epsilon - \sqrt{1 - \bar{\alpha}_t} x_0$).
  - **생명주기**: `NoiseFlowScheduler::step_ex`와 `UniversalImageGenEngine`(`SchedulerRuntime`) 내부에서 백본 출력을 $(\hat{x}_0, \hat{\epsilon})$로 변환하는 방식을 제어합니다.
- **`VarianceType`** (`enum`, `synop-nn` :: `synop_nn::diffusion_flow::VarianceType`)
  - **배리언트**: `FixedSmall`($\tilde{\beta}_t = \frac{1 - \bar{\alpha}_{t_{\text{next}}}}{1 - \bar{\alpha}_t}(1 - \bar{\alpha}_t/\bar{\alpha}_{t_{\text{next}}})$) 및 `FixedLarge`($\beta_{\text{step}} = 1 - \bar{\alpha}_t/\bar{\alpha}_{t_{\text{next}}}$).
  - **생명주기**: 확률적 DDPM/DDIM 스텝의 서빙 사후 분산을 선택합니다.
- **`NoiseInjectionConfig`** (`struct`, `synop-nn` :: `synop_nn::diffusion_flow::NoiseInjectionConfig`)
  - **필드 및 불변식**: `noise_offset: f32`(입력 노이즈와 타깃 양쪽에 추가되는 채널 브로드캐스트 `[B, C, 1, ...]` 오프셋), `input_perturbation: f32`(타깃 노이즈는 유지하고 입력 노이즈에만 추가되는 Ning et al. 섭동).
  - **생명주기**: `NoiseFlowScheduler::prepare_training_noise`를 통한 학습 전용 노이즈 증강입니다.
- **`FlowChurnConfig`** (`struct`, `synop-nn` :: `synop_nn::diffusion_flow::FlowChurnConfig`)
  - **필드 및 기본값**: `s_churn: f32`(`0.0`), `s_tmin: f32`(`0.0`), `s_tmax: f32`(`f32::INFINITY`), `s_noise: f32`(`1.0`). `s_churn > 0`이고 $t \in [s_{\text{tmin}}, s_{\text{tmax}}]$일 때 오일러 적분 직전 Karras EDM 천 $\gamma = \min(s_{\text{churn}} / N, \sqrt{2} - 1)$을 적용합니다.
  - **생명주기**: `NoiseFlowScheduler::step_ex` 내부에서 `RectifiedFlow`의 서빙 확률적 천을 수행합니다.
- **`DiffusionStepOptions`** (`struct`, `synop-nn` :: `synop_nn::diffusion_flow::DiffusionStepOptions`)
  - **필드**: `prediction_type: PredictionType`, `variance_type: VarianceType`, `clip_sample: Option<f32>`, `dynamic_thresholding_ratio: Option<f32>`($\hat{x}_0$에 대한 Imagen 분위수 동적 임계화), `flow_churn: FlowChurnConfig`, `num_inference_steps: usize`(기본값 `50`).
  - **생명주기**: `NoiseFlowScheduler::step_ex`에 전달되는 서빙 파라미터 묶음입니다.
- **`NoiseFlowScheduler`** (`struct`, `synop-nn` :: `synop_nn::diffusion_flow::NoiseFlowScheduler`)
  - **필드 및 메서드**: `kind: NoiseScheduleKind`와 사전 계산된 `alpha_cumprod: Vec<f32>`를 보유합니다. `RngDomain::DIFFUSION_INIT` 및 `RngDomain::DIFFUSION_STEP`으로 도메인 분리된 결정론적 L0/L1 `Philox4x32` 노이즈 생성(`sample_gaussian`, `sample_gaussian_with_key`), `sample_logit_normal_timesteps`($t = \sigma(\mu + s \cdot \mathcal{N}(0, 1))$), `timesteps(num_inference_steps)`(길이 `N + 1`의 내림차순 `[1.0 -> 0.0]`), `alpha_bar`, `add_noise`, `add_noise_batch`, `prepare_training_noise`, `get_velocity`, `step`, `step_ex`, `sinusoidal_timestep_embedding`을 제공합니다.
  - **생명주기**: 학습(노이즈 준비, 로짓-정규 샘플링, 속도 타깃, 순방향 노이즈 주입) 및 서빙(이미지, 비디오, 월드 모델, VLA 액션 헤드 전반의 결정론적 역방향 ODE/SDE 스텝)을 모두 담당합니다.
- **`integrate_schedule_curve`** (`fn`, `synop-nn` :: `synop_nn::diffusion_flow::integrate_schedule_curve`)
  - **시그니처 및 불변식**: `panels.max(1)` 구간에 걸쳐 복합 4점 Gauss-Legendre 구적법(`synop_math::calculus::QuadratureRule::GaussLegendre4`)으로 $[t_0, t_1]$ 위 스케줄 가중 함수 $f(t)$를 적분합니다.
  - **생명주기**: 학습 및 스케줄러 구성 시 스케줄 보정과 ELBO/SNR 가중치 분석에 사용됩니다.
- **`SinusoidalTimestepEmbed`** (`struct`, `synop-nn` :: `synop_nn::multimodal_gen::SinusoidalTimestepEmbed`)
  - **필드 및 불변식**: `freq_dim: usize`(`> 0`인 짝수), `d_out: usize`(`> 0`), `max_period: f32`(`10_000.0`), `fc1: Linear`, `fc2: Linear`. `Module`을 구현하며 `[B]` 스칼라 타임스텝을 푸리에 코사인/사인 주파수와 `Linear -> SiLU -> Linear`를 통해 `[B, d_out]`으로 매핑합니다.
  - **생명주기**: DiT, MMDiT, UNet 백본의 학습 및 서빙 타임스텝 조건화 모듈입니다.
- **`cfg_combine`** (`fn`, `synop-nn` :: `synop_nn::multimodal_gen::cfg_combine`)
  - **의미 및 불변식**: 디바이스 상주 Classifier-Free Guidance `out = uncond + guidance_scale * (cond - uncond)`를 수행하며 `uncond`와 `cond`의 랭크 및 형상 일치를 검증합니다.
  - **생명주기**: 이미지 및 비디오 생성 엔진 내부의 서빙 추론 가이던스입니다.
- **`multi_cfg_combine`** (`fn`, `synop-nn` :: `synop_nn::multimodal_gen::multi_cfg_combine`)
  - **의미 및 불변식**: 임의의 슬라이스 `&[(&DenseTensor, f32)]`(예: 텍스트 + 이미지 + 오디오 가이던스)에 대해 호스트 왕복 없이 다중 조건 일반화 `out = uncond + sum_k scale_k * (cond_k - uncond)`를 계산합니다.
  - **생명주기**: 멀티모달 디퓨전 파이프라인의 서빙 추론 가이던스입니다.
- **`TransportFormulation`** (`enum`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::TransportFormulation`)
  - **배리언트 및 검증 불변식** (`validate`, `validate_conditioning_pair`):
    - `RectifiedFlow`: $t \in [0, 1]$ 요구.
    - `MeanFlow { r_t_ratio: f32 }`: 유한한 `r_t_ratio` $\in [0, 1]$ 및 배치별 $0 \le r \le t \le 1$ 요구.
    - `ShortcutFlow { step_size_d: f32 }`: 유한한 `step_size_d > 0` 및 배치별 $t \in [0, 1]$, $d > 0$ 요구.
    - `DiffusionForcing { per_frame_t: Vec<f32> }`: 비어 있지 않고 모든 원소가 `[0, 1]`에 속하는 `per_frame_t` 요구.
    - `FlowSdeExploration { sigma_scale: f32 }`: 유한한 `sigma_scale >= 0` 요구.
  - **생명주기**: L3 `FlowMapConditioner`, L6 플로우 증류/RL 트레이너, `SynOP-Serve` `ImageGenRequest::with_transport_formulation`을 연결하는 통합 조건화 계약입니다.
- **`FlowMapConditioner`** (`struct`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::FlowMapConditioner`)
  - **필드 및 불변식**: `freq_dim: usize`(`> 0`인 짝수), `cond_dim: usize`(`> 0`), `max_period: f32`(`10_000.0`), `fc1: Linear`(`2 * freq_dim -> cond_dim`), `fc2: Linear`(`cond_dim -> cond_dim`). `Module` 및 `ParamOverlay`(`forward_with_overlay`)를 구현하며, `derive_secondary_channel`로 주 타임스텝 `t`를 각 `TransportFormulation`에 맞는 보조 채널 기본값으로 변환합니다.
  - **생명주기**: Rectified Flow, MeanFlow, Shortcut/SCFM, Diffusion Forcing, Flow-SDE 백본의 학습 및 서빙 이중 스칼라 `(t, r_or_d)` 조건화입니다.
- **`ImageGenSchedulerKind`** (`enum`, `SynOP-Serve` :: `modalities::image_gen::ImageGenSchedulerKind`)
  - **배리언트**: `RectifiedFlowEuler`, `Ddim`, `DpmSolver2`(`SchedulerRuntime` 내부에서 스텝 간 `prev_d0`와 `prev_lambda`를 보존하고 `RectifiedFlow`, `Epsilon`, `Sample`, `VPrediction`의 $D_i = \hat{x}_0$ 변환을 지원하는 로그-SNR 공간 2차 다단계 DPM-Solver++ 2M).
  - **생명주기**: 외부 `SynOP-Serve` `UniversalImageGenEngine`의 서빙 스케줄러 선택기입니다.
- **`shift_flow_timestep`** (`fn`, `SynOP-Serve` :: `modalities::video_gen::shift_flow_timestep`)
  - **수식**: $t \in (0, 1)$에 대해 정확한 SD3/Wan2.1/HunyuanVideo/LTX-Video 시프트 정류 플로우 워프 $t_{\text{shifted}} = \frac{\text{shift}\cdot t}{1 + (\text{shift} - 1)t}$를 적용하고 경계를 $[0, 1]$로 클램핑합니다.
  - **생명주기**: `UniversalVideoGenEngine`의 서빙 타임스텝 스케줄 워핑입니다.

---

## 2. 소수 스텝 플로우/일관성 증류 및 학습 없는 스텝 캐싱

### 2.1 핵심 연구 논문

10. **MeanFlow** — Zhengyang Geng, Mingyang Deng, Xingjian Bai, J. Zico Kolter, Kaiming He (CMU / MIT), *"Mean Flows for One-step Generative Modeling"*, NeurIPS 2025 (Oral), [`arXiv:2505.13447`](https://arxiv.org/abs/2505.13447).
    - **핵심 통찰 및 수학**: 순간 속도 $v_t$ 대신 구간 $[r, t]$의 평균 속도 $u_\theta(z_t, r, t) = \frac{1}{t - r}\int_r^t v(z_\tau, \tau)\,d\tau$를 모델링합니다. $(t - r) u(z_t, r, t) = \int_r^t v(z_\tau, \tau)\,d\tau$를 $t$에 대해 미분하면 야코비안-벡터 곱(JVP) 탄젠트 $\frac{d}{dt} u_\theta$를 포함하는 **MeanFlow 항등식**이 도출됩니다:
      $$u_{\text{tgt}} = \operatorname{sg}\!\left(v_t - (t - r)\,\frac{d}{dt} u_\theta\right), \qquad w = \operatorname{sg}\!\left(\frac{1}{(\|u_\theta - u_{\text{tgt}}\|_2^2 + c)^p}\right), \qquad \mathcal{L}_{\text{MF}} = w \cdot \frac{1}{D}\|u_\theta - u_{\text{tgt}}\|_2^2.$$
      다단계 증류 없이도 $u_\theta(z_1, 0, 1)$ 평가만으로 직접 1-NFE 생성기를 얻습니다.
11. **Shortcut Models** — Kevin Frans, Danijar Hafner, Sergey Levine, Pieter Abbeel (UC Berkeley), *"One Step Diffusion via Shortcut Models"*, ICLR 2025 (Oral), [`arXiv:2410.12557`](https://arxiv.org/abs/2410.12557).
    - **핵심 통찰 및 수학**: 속도 네트워크 $s_\theta(x_t, t, d)$를 타임스텝 $t$와 스텝 크기 $d \in \{2^{-k}\}$ 양쪽에 조건화하고, 기본 플로우 매칭($d = 0$)과 2-스텝 자기일관성을 공동 최소화합니다:
      $$x_{t+d} = x_t + d\,s_1, \quad s_{\text{tgt}} = \operatorname{sg}\!\left(\tfrac{1}{2}\big(s_\theta(x_t, t, d) + s_\theta(x_{t+d}, t + d, d)\big)\right), \quad \mathcal{L}_{\text{sc}} = \frac{1}{D}\|s_\theta(x_t, t, 2d) - s_{\text{tgt}}\|_2^2.$$
12. **SCFM** — Xu Cai, Yang Wu, Qianli Chen, Haoran Wu, Lichuan Xiang, Hongkai Wen, *"Shortcutting Pre-trained Flow Matching Diffusion Models is Almost Free Lunch"*, NeurIPS 2025, [`arXiv:2510.17858`](https://arxiv.org/abs/2510.17858).
    - **핵심 통찰 및 수학**: 구간 $2d$에 걸친 다중 서브스텝 속도 평균 $s_{\text{cum}} = \frac{1}{M}\sum_{m=1}^M s^{(m)}$에 대해 누적 변위 일관성을 강제하여 사전학습 플로우 매칭 모델의 후학습 증류로 속도 공간 쇼트커팅을 확장합니다:
      $$\mathcal{L}_{\text{cum}} = \frac{4 d^2}{D}\|s_{2d} - s_{\text{cum}}\|_2^2.$$
13. **sCM & TrigFlow** — Cheng Lu, Yang Song (OpenAI), *"Simplifying, Stabilizing and Scaling Continuous-Time Consistency Models"*, ICLR 2025 (Oral), [`arXiv:2410.11081`](https://arxiv.org/abs/2410.11081).
    - **핵심 통찰 및 수학**: 디퓨전과 플로우 매개화를 **TrigFlow** 초구면 $x_t = \cos\!\left(\frac{\pi}{2}t\right) x_0 + \sin\!\left(\frac{\pi}{2}t\right)\epsilon$ 위로 통합하고, Pseudo-Huber 손실 $\sqrt{\|d\|^2 + c^2} - c$와 선형 탄젠트 워밍업으로 연속 시간 일관성 학습 $G_\theta(x_t, c, t) \approx \operatorname{sg}(G_\theta(x_{t - \Delta t}, c, t - \Delta t))$을 안정화합니다.
14. **DMD** — Tianwei Yin, Michaël Gharbi, Richard Zhang, Eli Shechtman, Frédo Durand, William T. Freeman, Taesung Park (MIT / Adobe), *"One-step Diffusion with Distribution Matching Distillation"*, CVPR 2024, [`arXiv:2311.18828`](https://arxiv.org/abs/2311.18828).
    - **핵심 통찰 및 수학**: 재노이즈 주입된 가짜 분포와 실제 분포 간의 근사 KL 발산을 최소화하여 다단계 교사를 1-스텝 생성기 $x_{\text{fake}} = G_\theta(z, c)$로 증류합니다. 그 그래디언트는 온라인 가짜 스코어 네트워크와 동결된 실제 교사 스코어의 정규화된 차이로 귀결되며, ODE 회귀 앵커로 안정화됩니다:
      $$\nabla_{x_{\text{fake}}}\mathcal{L}_{\text{DMD}} = \frac{s_{\text{fake}}(x_t, c, t) - s_{\text{real}}(x_t, c, t)}{\operatorname{mean}(|x_{\text{fake}} - s_{\text{real}}|)}.$$
15. **DMD2** — Tianwei Yin, Michaël Gharbi, Taesung Park, Richard Zhang, Eli Shechtman, Frédo Durand, William T. Freeman (MIT / Adobe), *"Improved Distribution Matching Distillation for Fast Image Synthesis"*, NeurIPS 2024 (Oral), [`arXiv:2405.14867`](https://arxiv.org/abs/2405.14867).
    - **핵심 통찰 및 수학**: 생성기 스텝당 온라인 가짜 스코어 크리틱을 $K$회 갱신하는 **이중 시간척도 갱신 규칙(TTUR)**과 실제 대 가짜 노이즈 잠재 표현에 대한 비포화 GAN 판별기 손실을 결합하여 DMD의 고비용 쌍 ODE 회귀 데이터셋을 제거합니다:
      $$\mathcal{L}_D = -\log\sigma(D(x_{\text{real},t})) - \log\sigma(-D(x_{\text{fake},t})), \qquad \mathcal{L}_G^{\text{GAN}} = -\log\sigma(D(x_{\text{fake},t})).$$
16. **TeaCache** — Feng Liu, Shiwei Zhang, Xiaofeng Wang, Yujie Wei, Haonan Qiu, Yuzhong Zhao et al. (CAS / Alibaba / Fudan / NTU), *"Timestep Embedding Tells: It's Time to Cache for Video Diffusion Model"*, CVPR 2025, [`arXiv:2411.19108`](https://arxiv.org/abs/2411.19108).
    - **핵심 통찰 및 수학**: 저비용 변조 타임스텝 임베딩의 상대 L1 변화량 $\delta_t$와 고비용 DiT 블록 출력 변화량 사이의 강한 상관관계를 활용합니다. 적합된 3차 다항식 $p(\delta_t) = |c_0 + c_1 \delta_t + c_2 \delta_t^2 + c_3 \delta_t^3|$으로 건너뛴 스텝의 누적 드리프트 $\sum p(\delta_t)$를 추적하다가 임계값 $\tau_{\text{L1}}$에 도달할 때만 전체 DiT를 재계산합니다.
17. **TaylorSeer** — Jiacheng Liu, Chang Zou, Yuanhuiyi Lyu, Junjie Chen, Linfeng Zhang (SJTU / SDU / UESTC / HKUST-GZ), *"From Reusing to Forecasting: Accelerating Diffusion Models with TaylorSeers"*, ICCV 2025, [`arXiv:2503.06923`](https://arxiv.org/abs/2503.06923).
    - **핵심 통찰 및 수학**: 단순 특징 재사용을 대체하여 최근 정확한 특징 스냅샷 $\{F(t_i)\}$에 대해 (균일·비균일 타임스텝 격자를 모두 처리하는) 정확한 뉴턴 후향 차분(Newton backward divided differences) 기반 $k$차($k \in \{1, 2, 3\}$) 테일러 외삽을 수행합니다:
      $$\hat{F}(t_{\text{target}}) = \sum_{m=0}^{n-1} F[t_K, t_{K-1}, \dots, t_{K-m}] \prod_{j=0}^{m-1} (t_{\text{target}} - t_{K-j}).$$

### 2.2 구현된 SynOP 객체

- **`MeanFlowConfig`** (`struct`, `synop-framework` :: `synop_framework::distill::mean_flow::MeanFlowConfig`)
  - **필드 및 불변식**: `adaptive_p: f64`(`>= 0.0`, 기본값 `1.0`; `0.0` = 비가중 MSE, `0.5` = Pseudo-Huber 그래디언트 스케일링, `1.0` = 로그-코시 스케일링), `adaptive_c: f64`(`> 0.0`, 기본값 `1e-3`), `jvp_clip_norm: Option<f64>`(설정 시 `> 0.0`). `validate()`로 검증됩니다.
  - **생명주기**: 1-NFE MeanFlow 증류를 위한 L6 학습 설정입니다.
- **`MeanFlowStepOutput`** (`struct`, `synop-framework` :: `synop_framework::distill::mean_flow::MeanFlowStepOutput`)
  - **필드**: `r`, `t`, `interval_span`($t - r$), `u_target`, `adaptive_weight`, `mse_loss`, `loss`, `effective_potential_loss`(비제약 그래디언트가 `d_u_pred`와 정확히 일치하는 매끄러운 원시함수 $\Phi_p$), `one_step_nfe_residual`($\sqrt{\text{mse\_loss}}$), `d_u_pred`, `metrics: MetricMap`.
  - **생명주기**: L6 학습 스텝 진단 및 그래디언트 페이로드입니다.
- **`mean_flow_step`** (`fn`, `synop-framework` :: `synop_framework::distill::mean_flow::mean_flow_step`)
  - **불변식**: 동일 길이의 유한 슬라이스 `(u_pred, v_t, jvp_du_dt)` 및 $0 \le r \le t \le 1$을 강제하고, 스톱-그래디언트 JVP 탄젠트에 선택적 L2 클리핑을 적용하며, `d_u_pred[i] = w * (2/D) * (u_pred[i] - u_target[i])`와 매끄러운 원시함수 포텐셜 $\Phi_p$($p = 1$일 때 `ln_1p(sq_err_sum / c) / D`)를 함께 계산합니다.
  - **생명주기**: L6 순수 함수형 학습 손실/그래디언트 커널입니다.
- **`mean_flow_fixed_weight_surrogate`** (`fn`, `synop-framework` :: `synop_framework::distill::mean_flow::mean_flow_fixed_weight_surrogate`)
  - **의미**: 명시적 스톱-그래디언트 검증을 위해 `fixed_weight * (1 / D) * ||u_pred - u_target||_2^2`를 평가합니다.
  - **생명주기**: L6 학습 검증 유틸리티입니다.
- **`MeanFlowTrainer`** (`struct`, `synop-framework` :: `synop_framework::distill::mean_flow::MeanFlowTrainer`)
  - **필드 및 메서드**: `MeanFlowConfig`, `CallbackChain`, 누적 `total_steps`, `mean_loss`, `one_step_nfe_residual`, `last_loss`, `last_one_step_nfe_residual`을 보유하는 상태 유지 트레이너입니다. `step_mean_flow`가 `mean_flow_step`을 실행하고 `TrainEvent::StepEnd`를 발행하며 누적 텔레메트리를 원자적으로 갱신합니다.
  - **생명주기**: L6 학습(`distill::`) 비-RL 플로우 증류기입니다.
- **`ShortcutScfmConfig`** (`struct`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::ShortcutScfmConfig`)
  - **필드 및 불변식**: `sc_weight: f64`(`>= 0.0`, 기본값 `1.0`), `fm_weight: f64`(`>= 0.0`, 기본값 `0.25`), `cumulative_weight: f64`(`>= 0.0`, 기본값 `0.1`).
  - **생명주기**: Shortcut Models와 SCFM을 결합하는 L6 학습 설정입니다.
- **`ShortcutScfmStepOutput`** (`struct`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::ShortcutScfmStepOutput`)
  - **필드**: `t`, `step_size_d`, `s_target`($\frac{1}{2}(s_1 + s_2)$), `sc_loss`, `fm_loss`, `cumulative_loss`, `total_loss`, `d_s_2d`, `d_s_base: Option<Vec<f64>>`, `metrics: MetricMap`.
  - **생명주기**: L6 학습 그래디언트 및 메트릭 페이로드입니다.
- **`shortcut_midpoint_state`** (`fn`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::shortcut_midpoint_state`)
  - **불변식**: 동일 길이의 유한 슬라이스와 $d \in (0, 1]$에 대해 오일러 중간점 $x_{t+d} = x_t + d\,s_1$을 계산합니다.
  - **생명주기**: L6 학습 궤적 부트스트래핑 도우미입니다.
- **`cumulative_velocity_from_steps`** (`fn`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::cumulative_velocity_from_steps`)
  - **불변식**: $[t, t + 2d]$ 구간의 $M \ge 1$개 등간격 서브스텝 속도를 평균해 $s_{\text{cum}} = \frac{1}{M}\sum_m s^{(m)}$을 생성합니다.
  - **생명주기**: L6 학습 SCFM 누적 타깃 생성기입니다.
- **`shortcut_step_sizes`** (`fn`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::shortcut_step_sizes`)
  - **불변식**: `max_pow2 in 1..=30`에 대해 이진(dyadic) 스텝 크기 $[2^{-\text{max\_pow2}}, \dots, 1/2]$를 반환합니다.
  - **생명주기**: L6 학습 및 서빙 이진 스텝 스케줄 생성기입니다.
- **`shortcut_scfm_step`** (`fn`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::shortcut_scfm_step`)
  - **불변식**: $t \in [0, 1)$, $d > 0$, $t + 2d \le 1 + 10^{-9}$를 강제하고, 자기일관성과 선택적 $4 d^2$-스케일 SCFM 누적 일관성을 합산한 정확한 해석적 그래디언트 `d_s_2d` 및 선택적 플로우 매칭 앵커 그래디언트 `d_s_base`를 반환합니다.
  - **생명주기**: L6 학습 순수 함수형 커널입니다.
- **`ShortcutScfmTrainer`** (`struct`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::ShortcutScfmTrainer`)
  - **메서드**: `new`, `with_callback`, `step_shortcut`, `reset_telemetry` 및 누적 평균 접근자(`mean_total_loss`, `mean_sc_loss`, `mean_fm_loss`, `mean_cumulative_loss`).
  - **생명주기**: L6 학습(`distill::`) 상태 유지 트레이너입니다.
- **`ScmBatchItem` & `ScmConfig`** (`struct`s, `synop-framework` :: `synop_framework::distill::scm::{ScmBatchItem, ScmConfig}`)
  - **필드**: `ScmBatchItem`은 `clean_sample`, `noise`, `conditioning`, `t_high`, `t_low`를 담고, `ScmConfig`는 `train: TrainConfig`, `huber_c: f64`(`0.05`), `tangent_warmup_steps: usize`(`10`)를 설정합니다.
  - **생명주기**: sCM/TrigFlow 증류를 위한 L6 학습 배치 및 설정입니다.
- **`ScmTrainer<G: GeneratorBackend>`** (`struct`, `synop-framework` :: `synop_framework::distill::scm::ScmTrainer`)
  - **동작 메커니즘**: TrigFlow 구면 상태 $x_t = \cos(\frac{\pi}{2}t) x_0 + \sin(\frac{\pi}{2}t)\epsilon$ (`trigflow_state`)을 구성하고, `t_low <= 1e-4`이면 정확한 깨끗한 경계 타깃을, 그렇지 않으면 스톱-그래디언트 생성기 자기예측을 타깃으로 강제한 뒤 선형 워밍업 $\min(1, (\text{step} + 1) / \text{tangent\_warmup\_steps})$으로 손실을 스케일링하고 `GeneratorBackend`를 통해 클리핑된 파라미터 스텝을 적용합니다.
  - **생명주기**: L6 학습(`distill::`) 연속 시간 일관성 증류기입니다.
- **`scm_consistency_loss`** (`fn`, `synop-framework` :: `synop_framework::distill::losses::scm_consistency_loss`)
  - **수식 및 불변식**: $c = \max(\text{huber\_c}, 10^{-5})$에 대한 가중 Pseudo-Huber 손실 $\frac{w}{D}\sum_i (\sqrt{d_i^2 + c^2} - c)$와 정확한 해석적 그래디언트 $\frac{w}{D}\frac{d_i}{\sqrt{d_i^2 + c^2}}$를 계산합니다.
  - **생명주기**: `ScmTrainer`가 호출하는 L6 학습 커널입니다.
- **`DmdBatchItem` & `DmdConfig`** (`struct`s, `synop-framework` :: `synop_framework::distill::dmd::{DmdBatchItem, DmdConfig}`)
  - **필드**: `DmdBatchItem`은 `noise`, `conditioning`, `diffusion_noise`, `timestep`, 선택적 `real_sample`(DMD2 GAN 헤드용), 선택적 `ode_anchor`(DMD 회귀 앵커용)를 보유합니다. `DmdConfig`는 `train: TrainConfig`, `fake_score_lr: f64`(`1e-4`, 유한 `> 0`), `fake_score_steps_per_gen_step: usize`(기본값 `2`, TTUR 크리틱 비율), `normalize_dmd_grad: bool`(`true`), `gan_weight: f64`(`0.0`), `regression_anchor_weight: f64`(`0.0`)를 설정합니다.
  - **생명주기**: DMD/DMD2용 L6 학습 배치 및 하이퍼파라미터 명세입니다.
- **`DmdTrainer<G: GeneratorBackend, S: ScoreCriticBackend>`** (`struct`, `synop-framework` :: `synop_framework::distill::dmd::DmdTrainer`)
  - **동작 메커니즘**: 4단계 `train_step`을 실행합니다: (1) 1-스텝 생성 $x_{\text{fake}} = G_\theta(z, c, 1.0)$ 및 $[10^{-4}, 1 - 10^{-4}]$로 클램핑된 $t$에 대한 Rectified-Flow 재노이즈 $x_t = (1 - t) x_{\text{fake}} + t\epsilon$; (2) `fake_score_steps_per_gen_step`회 반복하는 TTUR 온라인 가짜 스코어 크리틱 갱신; (3) 재노이즈된 실제 대 가짜 샘플에 대한 선택적 DMD2 GAN 크리틱 갱신; (4) 정규화된 DMD 스코어 매칭 생성기 그래디언트와 선택적 ODE 회귀 앵커 결합, 클리핑된 스텝 적용 및 선택적 `WeightSyncPort` 발행.
  - **생명주기**: 서빙으로의 단방향 `WeightSyncPort` 핸드오프를 지원하는 L6 학습(`distill::`) 트레이너입니다.
- **`dmd_score_matching_grad`**, **`fake_score_denoising_loss`**, **`dmd2_gan_critic_loss`**, **`dmd2_gan_generator_loss`**, **`dmd_regression_anchor_loss`** (`fn`s, `synop-framework` :: `synop_framework::distill::losses`)
  - **수식**:
    - `dmd_score_matching_grad`: `normalize == true`일 때 $\text{norm} = \max(\operatorname{mean}|x_{\text{fake}} - s_{\text{real}}|, 10^{-4})$로 $g_i = \frac{w_t}{D\cdot\text{norm}}(s_{\text{fake},i} - s_{\text{real},i})$.
    - `fake_score_denoising_loss`: `weight * mean((pred - target)^2)`.
    - `dmd2_gan_critic_loss`: $\operatorname{mean}(-\log\sigma(r) - \log\sigma(-f))$; `dmd2_gan_generator_loss`: $\operatorname{mean}(-\log\sigma(f))$.
    - `dmd_regression_anchor_loss`: $\frac{w}{2D}\|x_{\text{fake}} - x_{\text{anchor}}\|_2^2$ 및 정확한 그래디언트 $\frac{w}{D}(x_{\text{fake}} - x_{\text{anchor}})$.
  - **생명주기**: `DmdTrainer`와 `SelfForcingVideoTrainer`가 공유하는 L6 학습 해석적 손실/그래디언트 프리미티브입니다.
- **`FeatureCacheForecaster`** (`trait`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::FeatureCacheForecaster`)
  - **계약**: Dyn 호환(`Send + Sync`, `const _: Option<&dyn FeatureCacheForecaster> = None`으로 컴파일 타임 검증) L3 인터페이스로 `name`, `order`, `len`, `is_empty`, `reset`, `observe(&mut self, t: f32, feature: DenseTensor)`, `forecast(&self, ctx: &ComputeContext, target_t: f32) -> ComputeResult<DenseTensor>`를 제공합니다.
  - **생명주기**: DiT 및 Looped-DiT 디노이징 루프를 위한 L3 서빙 추론 가속 SPI입니다.
- **`TaylorSeerForecaster`** (`struct`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::TaylorSeerForecaster`)
  - **필드 및 불변식**: `order: usize`(`1..=3`), 최대 `order + 1`개의 서로 엄격히 구분되는 타임스텝(`1e-9` 이내 좌표 중복 제거)을 유지하는 슬라이딩 `history: Vec<(f32, DenseTensor)>`, `expected_shape` 가드. `newton_weights(target_t)`가 단위 기저 벡터 위 `f64` 뉴턴 차분 테이블을 호너(Horner) 평가로 풀며, `forecast`는 캐시된 `DenseTensor`들 위에서 100% 디바이스 상주 가중 텐서 합을 실행합니다.
  - **생명주기**: 학습 불필요(zero-training) L3 서빙 특징 외삽 프리미티브입니다.
- **`DiffusionCachePolicy`**, **`DiffusionCacheTelemetry`**, & **`DiffusionStepCacheRuntime`** (`enum`, `struct`, `struct`, `synop-serve` :: `synop_serve::exec::multimodal_runtime`)
  - **배리언트 및 불변식**:
    - `DiffusionCachePolicy::TeaCache { l1_drift_threshold: f32, rescale_poly: [f32; 4] }`: $|{\text{timestep\_embed\_delta\_l1}}|$에 대해 호너법으로 $|c_0 + x(c_1 + x(c_2 + x c_3))|$를 평가하고 `>= l1_drift_threshold`에 도달할 때까지 드리프트를 누적하며, 건너뛴 스텝에서는 직전 캐시 특징을 반환합니다.
    - `DiffusionCachePolicy::TaylorSeer { order: usize, compute_interval: usize, max_extrapolation_steps: usize }`: `order in 1..=3` 및 `compute_interval >= 1`을 요구하며, `order + 1`개의 정확한 스냅샷을 워밍업한 뒤 단조 증가 `step_idx`와 `max_extrapolation_steps`를 강제하고 `predict_or_get_features` 내부에서 정확한 인플레이스 `f64` 뉴턴 후향 차분을 계산합니다.
    - `DiffusionCacheTelemetry`는 `total_steps`, `computed_steps`, `skipped_steps`, `speedup_factor = total_steps / computed_steps`를 보고합니다.
  - **생명주기**: `UniversalImageGenEngine`과 `UniversalVideoGenEngine`이 직접 소비하는 L5 순수 서빙 런타임(`INV-5`: 학습 임포트 0개)입니다.

---

## 3. 직접 미분 가능 보상, 선호 정렬 및 온라인 디퓨전/플로우 RL

### 3.1 핵심 연구 논문

18. **ImageReward & ReFL** — Jiazheng Xu, Xiao Liu, Yuchen Wu, Yuxuan Tong, Qinkai Li, Ming Ding, Jie Tang, Yuxiao Dong (Tsinghua / Zhipu), *"ImageReward: Learning and Evaluating Human Preferences for Text-to-Image Generation"*, NeurIPS 2023, [`arXiv:2304.05977`](https://arxiv.org/abs/2304.05977).
    - **핵심 통찰 및 수학**: 범용 인간 선호 보상 모델(`ImageReward`)을 학습하고, 사전학습 모델로부터의 드리프트를 정규화하면서 후반 스텝 디노이즈 예측 $\hat{x}_0$를 통해 미분 가능 보상 그래디언트를 직접 역전파하는 **Reward Feedback Learning(ReFL)**을 제안합니다.
19. **DRaFT** — Kevin Clark, Paul Vicol, Kevin Swersky, David J. Fleet (Google DeepMind), *"Directly Fine-Tuning Diffusion Models on Differentiable Rewards"*, ICLR 2024, [`arXiv:2309.17400`](https://arxiv.org/abs/2309.17400).
    - **핵심 통찰 및 수학**: 미분 가능 보상을 통한 전체 궤적 역전파가 메모리 측면에서 감당 불가함을 보이고, 그래디언트 흐름을 마지막 $K$개 디노이징 스텝(`trunc_backprop_steps`)으로 엄격히 절단하는 **DRaFT-$K$**를 제안합니다.
20. **Diffusion-DPO** — Bram Wallace, Meihua Dang, Rafael Rafailov, Linqi Zhou, Aaron Lou, Senthil Purushwalkam, Stefano Ermon, Caiming Xiong, Shafiq Joty, Nikhil Naik (Salesforce AI / Stanford), *"Diffusion Model Alignment Using Direct Preference Optimization"*, CVPR 2024, [`arXiv:2311.12908`](https://arxiv.org/abs/2311.12908).
    - **핵심 통찰 및 수학**: 다루기 어려운 궤적 로그 우도비를 동결된 레퍼런스 모델 대비 선호(`w`)·비선호(`l`) 궤적의 ELBO 디노이징 MSE 차이로 치환하여 DPO를 디퓨전/플로우 모델에 적용합니다:
      $$m = -\frac{\beta}{2}\Big[\big(\text{MSE}_\theta(w) - \text{MSE}_{\text{ref}}(w)\big) - \big(\text{MSE}_\theta(l) - \text{MSE}_{\text{ref}}(l)\big)\Big], \qquad \mathcal{L}_{\text{Diff-DPO}} = -\log\sigma(m).$$
21. **DDPO** — Kevin Black, Michael Janner, Yilun Du, Ilya Kostrikov, Sergey Levine (UC Berkeley / MIT), *"Training Diffusion Models with Reinforcement Learning"*, ICLR 2024, [`arXiv:2305.13301`](https://arxiv.org/abs/2305.13301).
    - **핵심 통찰 및 수학**: 다단계 역방향 디노이징을 유한 지평 마르코프 결정 과정(MDP)으로 정식화하여 각 확률적 전이 스텝이 정확한 가우시안 전이 로그 확률 $\log p_\theta(x_{t-1} \mid x_t, c)$을 제공하도록 함으로써, 임의의 비미분 블랙박스 보상에 대한 PPO-클립 정책 경사 갱신을 가능하게 합니다.
22. **Flow-GRPO** — Jie Liu, Gongye Liu, Jiajun Liang, Yangguang Li, Jiaheng Liu, Xintao Wang, Pengfei Wan, Di Zhang, Wanli Ouyang, *"Flow-GRPO: Training Flow Matching Models via Online RL"*, 2025, [`arXiv:2505.05470`](https://arxiv.org/abs/2505.05470).
    - **핵심 통찰 및 수학**: 결정론적 Rectified Flow ODE를 주변 분포가 동일한 Flow-SDE로 변환해 확률적 스텝별 전이 로그 확률을 노출하고, 이를 프롬프트 그룹별 롤아웃에서 계산되는 크리틱 없는 Group Relative Policy Optimization(GRPO) 어드밴티지와 결합합니다.
23. **DanceGRPO** — Zeyue Xue, Jie Wu, Yu Gao et al. (ByteDance Seed / HKU), *"DanceGRPO: Unleashing GRPO on Visual Generation"*, 2025, [`arXiv:2505.07818`](https://arxiv.org/abs/2505.07818).
    - **핵심 통찰 및 수학**: 그룹 내 공유 초기 노이즈와 시공간 궤적 전반의 가중 타임스텝/청크 대리 손실 집계를 사용하여 디퓨전 및 정류 플로우 시각 생성(T2I, T2V, I2V) 전반에 GRPO를 통합합니다.
24. **GRPO-Guard** — Jing Wang, Jiajun Liang, Jie Liu, Henglin Liu, Gongye Liu, Jun Zheng, Wanyuan Pang, Ao Ma, Zhenyu Xie, Xintao Wang, Meng Wang, Pengfei Wan, Xiaodan Liang, *"GRPO-Guard: Mitigating Implicit Over-Optimization in Flow Matching via Regulated Clipping"*, 2025, [`arXiv:2510.22319`](https://arxiv.org/abs/2510.22319).
    - **핵심 통찰 및 수학**: Flow-GRPO/DanceGRPO의 보상 해킹 원인을 고노이즈 타임스텝에서의 그룹 간 로그 비율 분산 폭발($\sigma_t \gg \sigma_{\text{target}}$)로 진단합니다. 비대칭 클리핑 $\operatorname{clip}(\exp(\Delta_i / s_t), 1 - \epsilon_{\text{low}}, 1 + \epsilon_{\text{high}})$ 이전에 타임스텝별 그룹 간 로그 비율 $\Delta_i = \log \pi_\theta - \log \pi_{\text{old}}$를 $s_t = \max\!\big(1, \sqrt{\operatorname{Var}(\Delta) + \epsilon} / \sigma_{\text{target}}\big)$로 정규화하고, 비클리핑 그래디언트를 $1 / s_t$로 스케일링합니다.

### 3.2 구현된 SynOP 객체

- **`DifferentiableReward`** (`trait`, `synop-framework` :: `synop_framework::distill::refl::DifferentiableReward`)
  - **계약**: ImageReward, HPSv2, PickScore, VideoAlign 등 미분 가능 보상 평가기를 위한 개방형 `Send + Sync` SPI(`score_and_grad(&self, traj: &DenoisingTrajectory, pred: &[f32]) -> FrameworkResult<(f32, Vec<f32>)>`).
  - **생명주기**: L6 학습 SPI(`distill::`)입니다.
- **`ReflConfig` & `ReflTrainer<P: PolicyBackend>`** (`struct`s, `synop-framework` :: `synop_framework::distill::refl`)
  - **필드 및 메커니즘**: `ReflConfig`는 `train: TrainConfig`, `reward_scale: f64`(`1.0`), `anchor_weight: f64`(`0.1`), `trunc_backprop_steps: usize`(`1`, DRaFT-$K$)를 설정합니다. `ReflTrainer::train_step`은 `PolicyBackend`에 질의하고 `DifferentiableReward::score_and_grad`를 평가한 뒤 앵커 MSE 그래디언트와 `-reward_scale * d_rew_d_pred`를 결합하고 유한성을 검증해 클리핑된 정책 스텝을 적용합니다.
  - **생명주기**: L6 학습(`distill::`; 정책 경사 탐색이 아닌 해석적 보상 그래디언트를 사용하므로 온라인 `rl::`과 엄격히 분리됨)입니다.
- **`refl_direct_reward_loss`** (`fn`, `synop-framework` :: `synop_framework::distill::losses::refl_direct_reward_loss`)
  - **수식**: $-\text{reward\_scale}\cdot r + \text{anchor\_weight}\cdot \frac{1}{D}\|p - p_{\text{ref}}\|_2^2$를 계산하고 정확한 앵커 그래디언트 $\frac{2\cdot\text{anchor\_weight}}{D}(p_i - p_{\text{ref},i})$를 반환합니다.
  - **생명주기**: L6 학습 손실 프리미티브입니다.
- **`DiffusionDpoConfig` & `DiffusionDpoTrainer<P: PolicyBackend>`** (`struct`s, `synop-framework` :: `synop_framework::alignment::diffusion_dpo`)
  - **필드 및 메커니즘**: `DiffusionDpoConfig`는 `train: TrainConfig`와 `beta: f64`(기본값 `100.0`, 유한 `> 0`; 원시 디퓨전 MSE에는 통상 `500..5000`, 정규화 플로우 속도에는 `1..10`)를 보유합니다. `DiffusionDpoTrainer::train_step`은 `PreferencePair<DenoisingTrajectory>`를 선택/거절 샘플로 짝지어 `diffusion_dpo_loss`를 호출하고 `diffusion_dpo/{loss,margin,accuracy}`를 기록하며 `PolicyBackend`를 갱신합니다.
  - **생명주기**: 이미지(`T = 1`) 및 비디오(`T > 1`) 궤적 모두를 위한 L6 학습(`alignment::`) 오프라인 쌍별 선호 트레이너입니다.
- **`diffusion_dpo_loss`** (`fn`, `synop-framework` :: `synop_framework::alignment::losses::diffusion_dpo_loss`)
  - **수식**: $m = -0.5\beta\big((\text{MSE}_w - \text{MSE}_{\text{ref},w}) - (\text{MSE}_l - \text{MSE}_{\text{ref},l})\big)$, $\mathcal{L} = -\log\sigma(m)$ 및 예측 속도/노이즈 벡터에 대한 정확한 해석적 그래디언트 `grad_w`, `grad_l`을 계산합니다.
  - **생명주기**: L6 학습 선호 손실 커널입니다.
- **`ddpo_flow_grpo_loss`** (`fn`, `synop-framework` :: `synop_framework::rl::losses::diffusion_control::ddpo_flow_grpo_loss`)
  - **수식 및 불변식**: 비대칭 경계 `[1 - clip_low, 1 + clip_high]`을 갖는 정규화된 스텝별 가중 클립 PPO/GRPO 대리 손실, 정확한 로그 확률 그래디언트(클리핑 시 `0.0`, 그 외 `-wt * ratio * adv`), 그리고 `KlEstimator::{K1, K2, K3}` 기반 선택적 레퍼런스 KL 페널티를 계산합니다.
  - **생명주기**: `FlowGrpoTrainer`와 `VideoGrpoTrainer`가 공유하는 L6 학습(`rl::`) 핵심 손실입니다.
- **`GrpoGuardConfig`**, **`GrpoGuardRatioOutput`**, & **`grpo_guard_regulated_ratio`** (`struct`, `struct`, `fn`, `synop-framework` :: `synop_framework::rl::trainers::diffusion::flow_grpo`)
  - **필드 및 불변식**: `target_std: f64`(`0.2`, `> 0`), `variance_eps: f64`(`1e-8`, `> 0`), `eps_low: f64`(`0.2`, `(0, 1)`), `eps_high: f64`(`0.28`, `> 0`), `center_log_ratios: bool`(`false`), `always_normalize: bool`(`false` = $\sigma_t > \text{target\_std}$일 때만 감쇠). `grpo_guard_regulated_ratio`는 그룹 간 평균/표준편차, 제수 `normalization_scale`, 클램핑된 규제 로그 비율(`[-20, 20]`), `unclipped_ratios`, `[1 - eps_low, 1 + eps_high]` 범위의 `regulated_ratios`, 그리고 `clip_fraction`을 계산합니다.
  - **생명주기**: 디퓨전/플로우 보상 해킹을 방지하는 L6 학습(`rl::`) 분산 규제 가드입니다.
- **`FlowGrpoConfig` & `FlowGrpoTrainer<P: PolicyBackend>`** (`struct`s, `synop-framework` :: `synop_framework::rl::trainers::diffusion::flow_grpo`)
  - **필드 및 메커니즘**: `group_size`(`4`), `ppo_epochs`(`1`), `clip_low`/`clip_high`(`0.1`), `kl_beta`(`0.02`), `kl_estimator`(`K3`), `advantage_kind: GrpoAdvantageKind`(`StandardGrpo`, `DrGrpo`, `Rloo`), `video_early_step_boost: f32`(`1.0`)를 설정합니다. 옵트인 `with_grpo_guard(GrpoGuardConfig)`는 모든 `(group_id, t)` 슬라이스를 `grpo_guard_regulated_ratio`와 `guarded_flow_grpo_sample_loss`(비클리핑 그래디언트를 `1 / scale_t`로 스케일링)로 라우팅하고 `flow_grpo/grpo_guard_mean_scale` 및 선택적 `WeightSyncPort` 스냅샷을 발행합니다.
  - **생명주기**: 5D `[B, T, C, H, W]` 궤적에 대한 L6 학습(`rl::`) 통합 DDPO / Flow-GRPO / DanceGRPO / GRPO-Guard 트레이너입니다.
- **`VideoGrpoConfig` & `VideoGrpoTrainer<P: PolicyBackend>`** (`struct`s, `synop-framework` :: `synop_framework::rl::trainers::video::video_grpo`)
  - **필드 및 메커니즘**: `SamplePayload::Video`(`VideoTrajectory`) 위에서 네이티브로 동작하며 `temporal_smoothness_penalty: f64`(`0.1`), `flicker_penalty: f64`(`0.2`), `early_chunk_weight: f32`(인과 청크 전반부에 적용되는 `1.25` 배수)를 제공합니다. 그룹 어드밴티지 정규화(`StandardGrpo` / `DrGrpo` / `Rloo`)와 `ddpo_flow_grpo_loss` 이전에 원시 다축 보상에서 `video_temporal_consistency_loss`를 차감합니다.
  - **생명주기**: 선택적 `WeightSyncPort`를 지원하는 L6 학습(`rl::`) 비디오 네이티브 RL 트레이너입니다.
- **`video_temporal_consistency_loss`** (`fn`, `synop-framework` :: `synop_framework::distill::losses::video_temporal_consistency_loss`)
  - **수식**: `frame_latents: &[Vec<f32>]`에 대해 $w_1 \cdot \operatorname{mean}_t \frac{1}{D}\|z_{t+1} - z_t\|_2^2 + w_2 \cdot \operatorname{mean}_t \frac{1}{D}\|z_{t+1} - 2 z_t + z_{t-1}\|_2^2$(1차 모션 점프 + 2차 플리커 방지 가속도 페널티)를 계산합니다.
  - **생명주기**: `VideoGrpoTrainer`와 `SelfForcingVideoTrainer`가 공유하는 L6 학습 정규화 항입니다.

---

## 4. 이미지·비디오 디퓨전 백본, 루프 디퓨전 및 시공간 어텐션

### 4.1 핵심 연구 논문

25. **DiT** — William Peebles, Saining Xie (UC Berkeley / NYU), *"Scalable Diffusion Models with Transformers"*, ICCV 2023, [`arXiv:2212.09748`](https://arxiv.org/abs/2212.09748).
    - **핵심 통찰 및 수학**: U-Net 합성곱 백본을 **AdaLN-Zero**로 조건화된 등방성 패치화 비전 트랜스포머로 대체합니다. 영(zero) 초기화된 투영이 $\operatorname{SiLU}(c) \mapsto (\beta_1, \gamma_1, \alpha_1, \beta_2, \gamma_2, \alpha_2) \in \mathbb{R}^{6D}$를 생성해 LayerNorm을 $\operatorname{LN}(x) \odot (1 + \gamma) + \beta$로, 잔차 분기를 $x + \alpha \odot f(\cdot)$로 변조하여 정확한 항등 초기화(`y == x`)를 보장합니다.
26. **Stable Diffusion 3 (MMDiT)** — Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Müller et al. (Stability AI), *"Scaling Rectified Flow Transformers for High-Resolution Image Synthesis"*, ICML 2024, [`arXiv:2403.03206`](https://arxiv.org/abs/2403.03206).
    - **핵심 통찰 및 수학**: 시각 잠재 토큰 $A \in \mathbb{R}^{B \times S_a \times D}$와 텍스트 토큰 $B \in \mathbb{R}^{B \times S_b \times D}$에 대해 별도의 가중치(AdaLN-Zero, QKV 투영, QK-RMSNorm, 출력 투영, FFN)를 유지하면서도 시퀀스 축($S_a + S_b$)을 따라 $Q, K, V$를 연결해 공동 양방향 어텐션을 수행하는 **Multimodal Diffusion Transformer(MMDiT)** 이중 스트림 블록을 도입하고, 로짓-정규 Rectified Flow 타임스텝 샘플링 및 해상도 의존 시프트 스케줄을 결합합니다.
27. **Wan 2.1 / Wan 2.2 MoE-DiT** — Wan Team (Alibaba Group), *"Wan: Open and Advanced Large-Scale Video Generative Models"*, 2025, [`arXiv:2503.20314`](https://arxiv.org/abs/2503.20314).
    - **핵심 통찰 및 수학**: (미래 누출 0 및 스트리밍 타일 디코드를 위한 엄격한 좌측 시간 패딩을 갖춘) 시간 인과 3D Video VAE와 3D 분해 $(t, h, w)$ RoPE 및 시프트 Rectified Flow(`shift = 5.0`)를 사용하는 3D 튜브렛 패치화 Flow DiT를 결합합니다. Wan 2.2는 고노이즈 대 저노이즈 전문가를 특화하는 이중 경계 Mixture-of-Experts 디노이징(`boundary = 0.875`)으로 아키텍처를 확장합니다.
28. **Mobius (Latent Cycle Shift)** — Xiuli Bi, Jianfei Yuan, Bo Liu, Yong Zhang, Xiaodong Cun, Chi-Man Pun, Bin Xiao, *"Mobius: Text to Seamless Looping Video Generation via Latent Shift"*, 2025, [`arXiv:2502.20307`](https://arxiv.org/abs/2502.20307).
    - **핵심 통찰 및 수학**: 재학습 없이 비디오 디퓨전의 시작/끝 루프 이음새를 제거하기 위해 각 디노이징 스텝 직전 비디오 잠재 텐서에 순환 프레임 축 시프트 $f \mapsto (f + s_k) \bmod F$를 적용하고 속도 예측 직후 정확히 역(inverse) 언시프트합니다.
29. **Radial Attention** — Muyang Li, Haocheng Xi, Song Han, Yujun Lin, Xingyang Li (MIT), *"Radial Attention: $\mathcal{O}(n\log n)$ Sparse Attention with Energy Decay for Long Video Generation"*, 2025, [`arXiv:2506.19852`](https://arxiv.org/abs/2506.19852).
    - **핵심 통찰 및 수학**: 시간 거리 $\Delta t = |t_q - t_k|$에 따른 시공간 에너지 감쇠를 활용해 허용 공간 어텐션 대역폭을 로그적으로 감쇠시킴으로써($\operatorname{band}(\Delta t) = \max\!\big(1, \lfloor W_{\text{base}} / 2^{\lfloor\log_2(\Delta t + 1)\rfloor}\rfloor\big)$) 어텐션 복잡도를 $O(N^2)$에서 $O(N \log N)$으로 줄입니다.
30. **Sparse VideoGen2 (SVG2)** — Shuo Yang, Haocheng Xi, Yilong Zhao, Muyang Li, Jintao Zhang et al. (UC Berkeley / MIT / Stanford / Tsinghua), *"Sparse VideoGen2: Accelerate Video Generation with Sparse Attention via Semantic-Aware Permutation"*, 2025, [`arXiv:2505.18875`](https://arxiv.org/abs/2505.18875).
    - **핵심 통찰 및 수학**: 키 토큰을 $k$-means로 클러스터링해 의미적으로 연관된 토큰을 연속 블록으로 치환하고, 쿼리를 클러스터 중심과 채점해 상위 $k$개 의미 클러스터를 선택한 뒤 밀집화된 블록-희소 어텐션을 계산하고 출력을 원래 토큰 순서로 되돌립니다.
31. **SageAttention2** — Jintao Zhang, Haofeng Huang, Pengle Zhang, Jia Wei, Jun Zhu, Jianfei Chen (Tsinghua), *"SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization"*, ICML 2025, [`arXiv:2411.10958`](https://arxiv.org/abs/2411.10958).
    - **핵심 통찰 및 수학**: 소프트맥스 평행이동 불변성 $\operatorname{softmax}(q (K - \bar{k})^\top) = \operatorname{softmax}(q K^\top)$을 이용해 저비트 블록 양자화 이전에 채널별 키 평균 $\bar{K}_c = \operatorname{mean}_t K_{t,c}$를 차감함으로써 어텐션 로짓의 극심한 채널 이상치 양자화 오차를 제거합니다.

### 4.2 구현된 SynOP 객체

- **`ConditionedDiTConfig` & `ConditionedDiTBlock`** (`struct`s, `synop-nn` :: `synop_nn::diffusion_flow::dit`)
  - **필드 및 불변식**: `d_model`, `d_cond`, `n_heads`, `n_kv_heads`, `d_ff`, `cross_attn_kv_dim: Option<usize>`, `qk_norm`, `use_swiglu`, `mask_mode`, `pos_encoding`, `norm_eps`. `ada_ln_proj`는 생성 시 엄격히 영(zero) 초기화되어 블록이 정확한 항등 함수(`y == x`)로 시작합니다. `Module`과 `PortModule`(`PORT_HIDDEN`/`PORT_LATENT`/`PORT_INPUT` + `PORT_COND`/`PORT_TIMESTEP` + 선택적 `PORT_ENCODER_KV`/`PORT_MASK`/`PORT_POSITION_IDS`)을 구현하며 완전한 `ParamOverlay`(LoRA/양자화) 전파를 지원합니다.
  - **생명주기**: L3 학습 및 서빙 핵심 DiT 구성 블록입니다.
- **`MMDiTConfig` & `MMDiTBlock`** (`struct`s, `synop-nn` :: `synop_nn::multimodal_gen::mmdit`)
  - **필드 및 불변식**: 이중 스트림 A(`ada_a`, `qkv_a`, 헤드 차원별 선택적 `q_norm_a`/`k_norm_a`, `proj_a`, SwiGLU `mlp_{gate,up,down}_a`)와 B(`*_b`) 모두 AdaLN-Zero로 초기화됩니다. `forward`는 $S_a + S_b$에 걸쳐 100% 디바이스 상주 `cat_dim`, 네이티브 L1 `sdpa`, `slice_dim` 분할 복원을 실행합니다. `d_model % n_heads == 0`을 요구합니다.
  - **생명주기**: SD3, FLUX, AuraFlow, 오디오-비디오 DiT를 위한 L3 학습 및 서빙 이중 스트림 멀티모달 DiT 블록입니다.
- **`CausalConv3d`** (`struct`, `synop-nn` :: `synop_nn::multimodal_gen::video3d::CausalConv3d`)
  - **필드 및 불변식**: `kernel_t`와 `spatial_padding: [usize; 2]`를 포함한 `Conv3d` 래퍼입니다. `conv3d` 직전 디바이스 상주 `cat_dim`으로 시간 축 `dim = 2`의 좌측(과거)에만 `kernel_t - 1`개의 영 프레임을 붙여 5D `[N, C, T, H, W]` 텐서에서 미래 프레임 누출 0을 보장합니다.
  - **생명주기**: L3 학습 및 서빙 인과 3D 비디오 VAE 인코더/디코더 계층입니다.
- **`ConvTranspose3d`** (`struct`, `synop-nn` :: `synop_nn::multimodal_gen::video3d::ConvTranspose3d`)
  - **필드 및 불변식**: `weight: [C_in, C_out, kD, kH, kW]`, 선택적 `bias`, `stride`, `padding`, `output_padding: [usize; 3]`. 워크 스틸링 CPU 병렬성으로 `[N, C_in, D, H, W]` 위 체적 전치 합성곱을 계산합니다.
  - **생명주기**: L3 학습 및 서빙 3D Video VAE 디코더 및 체적 업샘플링 계층입니다.
- **`PatchEmbed3d` & `Unpatchify3d`** (`struct`s, `synop-nn` :: `synop_nn::multimodal_gen::video3d`)
  - **필드 및 불변식**: `patch_size: [pt, ph, pw]`와 선형 `proj`. `PatchEmbed3d::forward`는 디바이스 상주 랭크-8 `reshape` + `permute_nd(&[0, 2, 4, 6, 1, 3, 5, 7])`로 `[B, C, T, H, W]`를 `(tokens: [B, gt*gh*gw, D], coords: Vec<[usize; 3]>)`로 변환해 3D M-RoPE용 `(t, h, w)` 격자 인덱스를 방출합니다. `Unpatchify3d::forward`는 정확한 역 랭크-8 `permute_nd(&[0, 4, 1, 5, 2, 6, 3, 7])`로 5D 비디오 잠재 표현을 복원합니다.
  - **생명주기**: L3 학습 및 서빙 비디오 DiT 입출력 튜브렛 코덱입니다.
- **`AudioVisualSyncBlock`**, **`ConvTranspose1d`**, & **`SnakeActivation`** (`struct`s, `synop-nn` :: `synop_nn::multimodal_gen::audio_av`)
  - **필드 및 불변식**: `AudioVisualSyncBlock`은 가우시안 상대 시간 정렬 사전 $-\frac{(t_q - t_k)^2}{2\sigma^2}$ (`temporal_sigma.max(1e-3)`)이 편향된 양방향 잔차 교차 어텐션으로 비디오 `[B, T_v, D]`와 오디오 `[B, T_a, D]`를 동기화합니다. `ConvTranspose1d`는 `conv_transpose2d(H=1)`를 통해 디바이스 상주 1D 전치 합성곱을 구현하며, `SnakeActivation`은 채널별 학습 가능 `alpha`로 $x + \frac{1}{\alpha}\sin^2(\alpha x)$를 계산합니다.
  - **생명주기**: `multimodal_gen`에 함께 배치된 L3 학습 및 서빙 오디오-비주얼 동기화 및 뉴럴 보코더 프리미티브입니다.
- **`LoopedDiTConfig` & `LoopedDiTBlock`** (`struct`s, `synop-nn` :: `synop_nn::looped_diffusion_mobius`)
  - **필드 및 불변식**: `tanh`-경계 잔차 게이트(`gate_msa`, `gate_mlp`)를 갖춘 융합 L1 `adaln_rmsnorm`, 루프 간 특징 붕괴를 방지하는 **자기변조 어텐션(Self-Modulating Attention)**(`sigmoid(self_mod_gate(h_mod1)) * attn_raw`), `zero_init_adaln`, SwiGLU/GELU FFN을 결합한 공유 가중치 순환 DiT 블록입니다. `forward_looped` / `forward_looped_with_overlay`는 `collect_deep_supervision == true`일 때 $K$개 중간 루프 은닉 상태를 모두 수집합니다.
  - **생명주기**: L3 학습($K$개 가중치 공유 루프 전반의 심층 지도) 및 서빙(파라미터 효율적 반복 정제) 모듈입니다.
- **`DualLoopStateCarry`** (`struct`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::DualLoopStateCarry`)
  - **필드 및 불변식**: `cur_norm`, `horiz_norm`, `vert_norm`(`RmsNorm`)과 `horiz_gate_proj`, `vert_gate_proj`(`Linear(2D -> D)`)를 유지합니다. `carry_step`은 수평 디노이징 스텝 축 $t$와 수직 깊이 루프 축 $k$ 각각에 독립적으로 볼록 시그모이드 보간 $\text{acc} + \sigma(W[\operatorname{norm}(\text{acc}); \operatorname{norm}(\text{prev})])\odot(\text{prev} - \text{acc})$을 적용해 정확한 고정점 보존과 엄격한 볼록 껍질(convex-hull) 유계성을 보장합니다.
  - **생명주기**: 이중 반복 마스크드 및 연속 루프 디퓨전을 위한 L3 학습 및 서빙 상태 전달 브리지입니다.
- **`LatentCycleShiftSchedule`** (`struct`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::LatentCycleShiftSchedule`)
  - **필드 및 불변식**: `num_frames: usize`(`> 0`), `stride: usize`. `step_shift_offset`은 오버플로 안전 `u128` 산술로 `(step_idx * stride) % num_frames`를 계산하며, `shift_frames` / `unshift_frames`는 4D `[B, F, S, D]` 잠재 표현에 L1 `roll(ctx, x, ±k, 1)`을 호출해 비트 단위 동일 왕복 가역성 `unshift(shift(x, k), k) == x`를 보장합니다.
  - **생명주기**: `VideoGenRequest::cycle_shift_stride`가 설정될 때 `UniversalVideoGenEngine`이 호출하는 L3 서빙(파라미터 0개·학습 불필요 추론) 프리미티브입니다.
- **`SharedMemoryFfnPool`**, **`MobiusBackwardResidual`**, **`MobiusAttentionReasoner`**, **`MobiusDecoupledConfig`**, **`MobiusReasoningOutput`**, & **`MobiusDecoupledBlock`** (`struct`s, `synop-nn` :: `synop_nn::looped_diffusion_mobius`)
  - **필드 및 불변식**: 루프 디퓨전 프리미티브와 함께 배치된 지식-추론 분리 아키텍처입니다. `SharedMemoryFfnPool`은 블록 간 파라미터 복제 0으로 `moe_topk_permute_fwd` / `moe_unpermute_combine_fwd`를 통해 라우팅되는 단일 `Arc`-공유 가능 `SwiGluExpertBank`(`num_experts`, `1 <= top_k <= num_experts`)를 보유합니다. `MobiusBackwardResidual`은 얕은 앵커 + 회전 심층 캐리어 뱅크(`capacity >= 1`, `capacity >= 2`일 때 슬롯 `0` 고정)를 유지하며 내용 주소 소프트 어텐션과 게이트 역방향 잔차 융합 $h + \sigma(W_g[h; c_{\text{mix}}])\odot W_p(c_{\text{mix}})$을 수행합니다. `MobiusDecoupledBlock`은 `num_loops >= 1` 사이클에 걸쳐 단일 `SharedMemoryFfnPool`을 조회하는 `M = num_reasoners`개의 독립 `MobiusAttentionReasoner` 스테이지를 실행하고 `MobiusReasoningOutput`을 반환합니다.
  - **생명주기**: L0 CUDA L2 피닝과 결합되는 L3 학습 및 서빙 추론-메모리 분리 프리미티브입니다.
- **`radial_spatiotemporal_attn`** (`fn`, `synop-compute` :: `synop_compute::multimodal_frontier_ops::radial_spatiotemporal_attn`)
  - **시그니처 및 불변식**: 밀집 F32 `[B, H, N, D]` `Q`와 `[B, H_kv, N, D]` `K, V`(`H % H_kv == 0`, `frames * spatial_tokens == N`)에 대해 `NativeCuda`, `NativeCpu`, `HostBridged`로 디스패치합니다. $\operatorname{band}(\Delta t) = \max(1, \text{base\_band\_width} \gg \lfloor\log_2(\Delta t + 1)\rfloor)$ 및 선택적 `causal_temporal` 마스킹을 적용해 `(out, active_density)`를 반환합니다.
  - **생명주기**: 장편 비디오 DiT 자기 어텐션용 L1 연산 커널(학습 및 서빙)입니다.
- **`svg2_semantic_block_sparse_attn`** (`fn`, `synop-compute` :: `synop_compute::multimodal_frontier_ops::svg2_semantic_block_sparse_attn`)
  - **시그니처 및 불변식**: `1 <= top_k_clusters <= num_clusters <= N`을 검증하고, 결정론적 스트라이드 초기화 Lloyd $k$-means(`kmeans_iters`)를 실행해 `K`/`V`를 클러스터 블록으로 치환하며, 각 쿼리를 `top_k_clusters`와 자기 소속 클러스터로 라우팅(엄격히 양수인 소프트맥스 질량 보장)한 뒤 출력을 원래 순서로 되돌립니다. `top_k_clusters == num_clusters`일 때 정확한 밀집 SDPA와 일치합니다.
  - **생명주기**: 서빙 및 장문맥 학습용 L1 연산 커널입니다.
- **`sage_smooth_quant_attn`** (`fn`, `synop-compute` :: `synop_compute::multimodal_frontier_ops::sage_smooth_quant_attn`)
  - **시그니처 및 불변식**: `block_size >= 1`과 `H % H_kv == 0`을 검증하고, 채널별 키 평균 $\bar{K}_c$를 차감한 뒤 `Q`와 $K_{\text{smooth}}$를 `block_size` 블록 단위로 대칭 INT8(`[-127, 127]`) 양자화하여 CPU 및 CUDA NVRTC에서 FP32 값 누적을 갖춘 안정화 온라인 소프트맥스를 계산합니다.
  - **생명주기**: 고처리량 서빙용 L1 양자화 어텐션 커널입니다.
- **`ImageGenArchFamily`**, **`ImageGenCatalogEntry`**, **`ImageGenConfig`**, **`ImageGenRequest`**, **`ImageGenTelemetry`**, **`ImageGenOutput`**, **`ImageVae2d`**, & **`UniversalImageGenEngine`** (`enum` + `struct`s, `SynOP-Serve` :: `modalities::image_gen`; 카탈로그 도우미 `supported_image_gen_models`, `normalize_image_gen_model_type`, `lookup_image_gen_model`, `rgb_tensor_to_ppm_bytes` 포함)
  - **아키텍처 커버리지**: 4개 `ImageGenArchFamily` 배리언트에 걸쳐 11종 모델을 카탈로그화합니다: `MmDiTFlow`(`flux`, `sd3`, `auraflow`, `qwen_image`), `CrossAttnDiT`(`dit`, `pixart`, `lumina`, `hunyuan_dit`), `LatentUNet`(`sdxl`, `sd15`), `LoopedDiTFlow`(`looped_dit`, L3 `LoopedDiTBlock` + `FlowMapConditioner`에 직접 연결). AutoencoderKL 호환 `ImageVae2d`, Diffusers + FLUX BFL/ComfyUI 방언 정규화(`from_hf_dir`, `from_hf_dir_with_lora`), `with_transport_formulation`, `with_step_cache_policy`(`DiffusionStepCacheRuntime`), `forward_looped_deep_supervision`을 포함합니다.
  - **생명주기**: 외부 `SynOP-Serve` 순수 추론 엔진(`INV-5`에 따라 코어 크레이트 외부에 엄격 격리)입니다.
- **`VideoGenArchFamily`**, **`VideoGenCatalogEntry`**, **`VideoGenConfig`**, **`VideoAttentionBackend`**, **`VideoGenRequest`**, **`I2vConditioning`**, **`VideoGenTelemetry`**, **`VideoGenOutput`**, **`CausalVideoVae3d`**, **`UniversalVideoGenEngine`**, & **`RollingVideoStreamSession`** (`enum`s + `struct`s, `SynOP-Serve` :: `modalities::video_gen`; `supported_video_gen_models`, `normalize_video_gen_model_type`, `lookup_video_gen_model` 포함)
  - **아키텍처 커버리지**: 3개 `VideoGenArchFamily` 배리언트에 걸쳐 13종 비디오 아키텍처를 카탈로그화합니다: `SpatioTemporalFlowDiT`(`wan`, `wan2_2`, `wan2_2_moe`, `framepack`, `causvid`, `self_forcing`, `hunyuan_video`, `ltx_video`, `mochi`, `cosmos_predict`), `ExpertAdaptiveVideoDiT`(`cogvideox`, `opensora`), `ImageToVideoUNet3D`(`svd`). 선택 가능한 `VideoAttentionBackend::{DenseFlash, RadialSpatiotemporal, Svg2SemanticSparse, SageSmoothInt8}`, 스트리밍 시간 타일링(`temporal_tile_frames`)을 갖춘 `CausalVideoVae3d`, `DiffusionStepCacheRuntime` 기반 TeaCache/TaylorSeer, Mobius `cycle_shift_stride`, 그리고 L5 `RollingVideoKvCache` 기반 `RollingVideoStreamSession`을 제공합니다.
  - **생명주기**: 외부 `SynOP-Serve` 순수 추론 엔진(`generate_video`, `generate_i2v`, `generate_streaming_rolling_video`)입니다.

---

## 5. 자기회귀 인과 비디오 생성 및 장기 지평 컨텍스트 패킹

### 5.1 핵심 연구 논문

32. **Diffusion Forcing** — Boyuan Chen, Diego Marti Monsó, Yilun Du, Max Simchowitz, Russ Tedrake, Vincent Sitzmann (MIT), *"Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion"*, NeurIPS 2024, [`arXiv:2407.01392`](https://arxiv.org/abs/2407.01392).
    - **핵심 통찰 및 수학**: 시퀀스 $x_{1:T}$의 모든 프레임 $f$에 독립적인 연속 노이즈 레벨 $t_f \in [0, 1]$을 부여하여 다음 토큰 자기회귀 예측과 전체 시퀀스 디퓨전을 통합합니다. 추론 시 과거 컨텍스트 프레임은 낮은 노이즈 $t_{\text{ctx}}$에 고정된 채 새로 생성되는 프레임(들)만 $t = 1 \to 0$으로 디노이징되어 가변 지평 롤아웃과 인과적 안정화를 지원합니다.
33. **CausVid** — Tianwei Yin, Qiang Zhang, Richard Zhang, William T. Freeman, Frédo Durand, Eli Shechtman, Xun Huang (MIT / Adobe), *"From Slow Bidirectional to Fast Autoregressive Video Diffusion Models"*, CVPR 2025, [`arXiv:2412.07772`](https://arxiv.org/abs/2412.07772).
    - **핵심 통찰 및 수학**: 프레임별 인과 학생 스코어를 양방향 교사 스코어(및 선택적 온라인 DMD 가짜 스코어 크리틱 시프트)와 매칭함으로써 느린 양방향 비디오 디퓨전 교사를 KV 캐싱이 가능한 빠른 소수 스텝 인과 자기회귀 학생으로 증류합니다.
34. **Vid2World** — Siqiao Huang et al., *"Vid2World: Crafting Video Diffusion Models to Interactive World Models"*, 2025, [`arXiv:2505.14357`](https://arxiv.org/abs/2505.14357).
    - **핵심 통찰 및 수학**: 인과화와 **인과 액션 가이던스(causal action guidance)**를 통해 학생의 액션 유도 스코어 변화량 $(s_{\text{student}} - s_{\text{student},\varnothing})$을 스케일된 교사 액션 변화량 $\gamma_a (s_{\text{teacher}} - s_{\text{teacher},\varnothing})$에 맞춤으로써 사전학습 비인과 비디오 디퓨전 모델을 액션 조건부 인터랙티브 월드 모델로 전환합니다.
35. **Self-Forcing** — Xun Huang, Zhengqi Li, Guande He, Mingyuan Zhou, Eli Shechtman (Adobe / UT Austin), *"Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion"*, NeurIPS 2025, [`arXiv:2506.08009`](https://arxiv.org/abs/2506.08009).
    - **핵심 통찰 및 수학**: 학습 중 정답 교사-강제(teacher-forced) 프레임 대신 **학생 자신이 직전에 생성한 청크**에 조건화하여 인과 청크를 롤아웃하고, 자기 롤아웃 궤적 전체에 통합 DMD 분포 매칭과 청크 간 이음새 연속성 정규화를 적용하여 자기회귀 비디오 디퓨전의 학습-추론 노출 편향을 제거합니다.
36. **FramePack** — Lvmin Zhang, Shengqu Cai, Muyang Li, Gordon Wetzstein, Maneesh Agrawala (Stanford), *"Packing Input Frame Context in Next-Frame Prediction Models for Video Generation"*, 2025, [`arXiv:2504.12626`](https://arxiv.org/abs/2504.12626).
    - **핵심 통찰 및 수학**: 앵커 싱크 프레임과 최신 최근 윈도우는 $1\times$ 해상도로 보존하고, 더 오래된 중간 이력 프레임은 기하급수적 다중 스트라이드 풀링 계층($s \in [2, 4, 8, \dots]$)으로 점진 압축하여 전체 활성 토큰이 고정 메모리 예산을 결코 초과하지 않도록 비디오 길이와 무관한 $O(1)$ 트랜스포머 컨텍스트 길이를 보장합니다.

### 5.2 구현된 SynOP 객체

- **`FramePackConfig`** (`struct`, `synop-serve` :: `synop_serve::exec::multimodal_runtime::FramePackConfig`)
  - **필드 및 불변식**: `num_sink_frames`, `recent_window_frames`, `compression_strides: Vec<usize>`(모든 원소 `>= 2`), `max_total_context_tokens`(`> 0`), `tokens_per_frame`(`> 0`). `validate()`는 오버플로 검사된 충족 가능성 `max_total_context_tokens >= (num_sink_frames + recent_window_frames).max(1) * tokens_per_frame`을 강제하며, `tokens_at_level(level)`은 `level >= 1`에 대해 `tokens_per_frame.div_ceil(stride).max(1)`을 계산합니다.
  - **생명주기**: L5 순수 서빙 설정(`INV-5`)입니다.
- **`VideoFrameSlot` & `RollingVideoContextStats`** (`struct`s, `synop-serve` :: `synop_serve::exec::multimodal_runtime`)
  - **필드**: `VideoFrameSlot`은 `frame_idx`, Diffusion Forcing 프레임별 `noise_level_t`($\ge 0$), `compression_level`(`0` = 1x 비압축, `1..=L` = 풀링 계층), `token_count`, 풀링된 `features: Vec<f32>`를 추적합니다. `RollingVideoContextStats`는 `total_frames_seen`, `active_frames_stored`, `active_context_tokens`, `compression_ratio`, `mean_active_noise_t`를 보고합니다.
  - **생명주기**: L5 서빙 프레임별 KV 슬롯 및 컨텍스트 텔레메트리입니다.
- **`FramePackContextCompressor`** (`struct`, `synop-serve` :: `synop_serve::exec::multimodal_runtime::FramePackContextCompressor`)
  - **메서드 및 메커니즘**: `compress_frame`은 스트라이드 `compression_strides[level - 1]`으로 `[tokens_per_frame, feat_dim]` 행(또는 연속 특징 청크)에 걸쳐 결정론적 `f64` 누적 평균 풀링을 수행합니다. `pack_middle_frames`는 최신 프레임부터 오래된 프레임 순으로 잔여 중간 토큰 예산을 세밀-거친 풀링 계층에 배분한 뒤 시간 순서를 복원합니다.
  - **생명주기**: L5 서빙 계층적 비디오 KV 압축기입니다.
- **`RollingVideoKvCache`** (`struct`, `synop-serve` :: `synop_serve::exec::multimodal_runtime::RollingVideoKvCache`)
  - **메서드 및 불변식**: 고정 `sink_history`, `non_sink_history`, 유계 시간순 `active_slots`를 유지합니다. `push_frame`은 엄격히 증가하는 `frame_idx`, 유한한 `noise_level_t >= 0`, 그리고 $10{,}000$ 프레임 이후에도 `max_total_context_tokens`로 상계가 고정된 $O(1)$ 재구성 비용을 강제합니다. `update_frame_noise`는 기존 프레임이 디노이징됨에 따라 Diffusion Forcing 노이즈 레벨 $t_f$를 제자리에서 갱신합니다. `rewind_to_frame(frame_idx)`는 정확한 인터랙티브 월드 모델 분기 및 롤백을 위해 이력을 `frame_idx`까지 원자적으로 절단합니다.
  - **생명주기**: `UniversalVideoGenEngine`(`RollingVideoStreamSession`)과 `UniversalWorldModelEngine` 양쪽에 내장되는 L5 순수 서빙 런타임입니다.
- **`CausVidConfig`**, **`ActionGuidanceScores`**, **`CausVidStepOutput`**, **`causvid_world_distill_step`**, & **`CausVidWorldDistillTrainer`** (`struct`s + `fn`, `synop-framework` :: `synop_framework::distill::causvid`)
  - **필드 및 수식**: `CausVidConfig`는 `score_matching_weight`(`1.0`), `dmd_weight`(`0.5`), `normalize_dmd`(`true`), `action_guidance_weight`(`0.25`), `action_guidance_scale`(`1.0`), 기하 `frame_weight_decay`(`1.0`, 엄격히 `> 0`)를 보유합니다. `causvid_world_distill_step`은 프레임별 정규화 가중치 $w_f$, 선택적 DMD 시프트 $s_{\text{eff}} = s_{\text{teacher}} - \lambda_{\text{dmd}}(s_{\text{fake}} - s_{\text{teacher}}) / \text{norm}_f$, 선택적 Vid2World 액션-가이던스 일관성 손실 $\frac{1}{D}\|(s_{\text{stud}} - s_{\text{stud},\varnothing}) - \gamma_a(s_{\text{teach}} - s_{\text{teach},\varnothing})\|_2^2$, 그리고 정확한 해석적 그래디언트 `d_student_score`와 `d_student_uncond_score`를 계산합니다. `CausVidWorldDistillTrainer::step_world_distill`은 콜백과 함께 누적 프레임 및 평균 손실을 추적합니다.
  - **생명주기**: 양방향-대-인과 비디오 및 인터랙티브 월드 모델용 L6 학습(`distill::`) 증류기입니다.
- **`SelfForcingVideoItem`**, **`SelfForcingConfig`**, & **`SelfForcingVideoTrainer<G: GeneratorBackend, S: ScoreCriticBackend>`** (`struct`s, `synop-framework` :: `synop_framework::distill::self_forcing`)
  - **필드 및 메커니즘**: `SelfForcingVideoItem`은 청크별 `chunk_noises`, `chunk_diff_noises`, 독립 Diffusion Forcing `chunk_timesteps`, 공유 `prompt_conditioning`을 제공합니다. `SelfForcingConfig`는 `boundary_continuity_weight`(`0.1`)와 선택적 `grad_horizon_chunks`(장기 지평용 후미 $H$개 청크로 그래디언트 절단)를 추가합니다. `SelfForcingVideoTrainer::train_step`은 학생 자신의 이전 생성 청크 $k - 1$에 조건화해 청크 $k$를 자기회귀적으로 롤아웃하고, 자기 롤아웃 청크 위에서 온라인 가짜 스코어 크리틱을 갱신한 뒤, 인과 DMD 스코어 매칭 그래디언트와 청크 경계 이음새 연속성 그래디언트 $\frac{2 w_b}{D}(c_k - c_{k-1})$를 계산하며, `grad_horizon_chunks` 바깥 초기 청크를 마스킹해 `GeneratorBackend`를 갱신하고 선택적 `WeightSyncPort`를 트리거합니다.
  - **생명주기**: L6 학습(`distill::`) 인과 자기회귀 비디오 증류기입니다.

---

## 6. 멀티모달 비전-언어 효율화: InternVL3.5 및 InternVideo2.5/3

### 6.1 핵심 연구 논문

37. **InternVL3.5** — Weiyun Wang, Zhangwei Gao, Lixin Gu, Hengjun Pu, Long Cui et al. (Shanghai AI Lab / OpenGVLab), *"InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency"*, 2025, [`arXiv:2508.18265`](https://arxiv.org/abs/2508.18265).
    - **핵심 통찰 및 수학**: 세 가지 직교 효율화·추론 기둥을 도입합니다:
      1. **시각 해상도 라우터(ViR, Visual Resolution Router)**: 2D ViT 패치 격자를 $s \times s$ 공간 그룹(기본 $2 \times 2$)으로 분할하고 학습된 선형 게이트와 국소 공간 분산을 결합해 패치 복잡도를 채점한 뒤, 상위 $\rho$(`high_res_ratio`) 복잡 그룹은 전체 $1\times$ 해상도($s^2$ 토큰)로 유지하고 평탄한 배경 그룹은 평균 풀링된 1개 토큰으로 병합합니다.
      2. **분리형 비전-언어 배포(DvD, Decoupled Vision-Language Deployment)**: 콘텐츠 해시 중복 제거(`modality_hash`)와 토큰 예산 배치 패킹을 사용해 비동기 ViT 인코딩을 LLM 프리필/디코드 큐에서 분리함으로써 헤드-오브-라인(head-of-line) 병목을 방지합니다.
      3. **Cascade RL**: 공유 누적 KL 예산과 보정된 KL 페널티 핸드오프 하에서 **1단계 오프라인 선호 최적화**(DPO/MPO)를 **2단계 온라인 그룹 상대 RL**(GRPO)로 순차 연결합니다.
38. **InternVideo2.5** — Yi Wang, Xinhao Li, Ziang Yan, Yinan He, Jiashuo Yu et al. (Shanghai AI Lab / OpenGVLab), *"InternVideo2.5: Empowering Video MLLMs with Long and Rich Context Modeling"*, 2025, [`arXiv:2501.12386`](https://arxiv.org/abs/2501.12386).
    - **핵심 통찰 및 수학**: 장문맥 비디오 MLLM을 위한 **계층적 토큰 압축(HiCo, Hierarchical Token Compression)**을 도입하여 주기적 키프레임은 세밀한 공간 입도(`keyframe_spatial_stride`)로 유지하고 키프레임 사이 세그먼트는 시간(`temporal_stride`)·공간(`spatial_stride`) 양축으로 풀링한 뒤, RMSNorm 잔차 투영 전에 각 계층에 학습된 티어 임베딩을 태그합니다.

### 6.2 구현된 SynOP 객체

- **`VisualRoutingOutput` & `VisualResolutionRouter`** (`struct`s, `synop-vision` :: `synop_vision::multimodal_routers`)
  - **필드 및 불변식**: `d_model`(`> 0`), `merge_stride`(`>= 2`, 기본값 `2`), `high_res_ratio`(`in [0.0, 1.0]`), `variance_weight`(`>= 0.0`, 기본값 `1.0`), `router_gate: Linear(d_model -> 1)`. `forward_route`는 밀집 F32 4D `[B, H, W, D]` 패치 격자(비나눗셈 경계는 에지 복제)를 받아 그룹별 `f64` 평균과 공간 분산을 계산하고 각 그룹을 `gate_logits[g] + variance_weight * group_vars[g]`로 채점한 뒤, (그룹 인덱스 동점 처리로) 상위 `k_high` 그룹을 결정론적으로 선택하여 공간 순서의 `[B, S_routed, D]`와 `VisualRoutingOutput { tokens, group_high_res_flags, raw_token_count, routed_token_count, compression_ratio }`를 반환합니다. `Module`을 구현합니다.
  - **생명주기**: L3 학습(학습 가능 `router_gate`) 및 서빙(`UniversalMllmEngine::encode_image_with_vir`에 배선)입니다.
- **`HiCoCompressionStats` & `HierarchicalVideoCompressor`** (`struct`s, `synop-vision` :: `synop_vision::multimodal_routers`)
  - **필드 및 불변식**: `d_model`, `temporal_keyframe_stride`, `keyframe_spatial_stride`(기본값 `1`), `temporal_stride`, `spatial_stride`(모두 `>= 1`), 학습 가능 `keyframe_tier_emb` 및 `context_tier_emb`(`[d_model]`), `out_norm: RmsNorm`, `out_proj: Linear`. `forward_compress`는 5D `[B, T, H, W, D]` 비디오 격자를 키프레임(`t % temporal_keyframe_stride == 0`) 및 컨텍스트-빈 세그먼트별로 시간순 처리하고 `f64` 시공간 평균 풀링 + 티어 임베딩 + 잔차 `out_proj(out_norm(x))`를 적용해 `(DenseTensor [B, S_compressed, D], HiCoCompressionStats)`를 반환합니다. `Module`을 구현합니다.
  - **생명주기**: L3 학습 및 서빙(`UniversalMllmEngine::encode_video_with_hico`에 배선)입니다.
- **`VisionEncodeTicket`**, **`DvDTelemetry`**, & **`DecoupledVisionPrefillPipeline`** (`struct`s, `synop-serve` :: `synop_serve::exec::multimodal_runtime`)
  - **필드 및 불변식**: `VisionEncodeTicket`은 `req_id`, `modality_hash`, `raw_patch_count`(`> 0`), `routed_token_count`(`> 0`), `resolution_compression_ratio`, 유한 비공백 `embeddings`를 캡슐화합니다. `DecoupledVisionPrefillPipeline`은 `modality_hash`로 인덱싱된 유계 FIFO 축출 `vision_cache`(`DEFAULT_CACHE_CAPACITY = 1024`)와 비동기 `ready_queue`를 유지합니다. `submit_cached_for_request`는 캐시 히트 시 ViT 실행을 완전히 우회하고, `submit_vision_encoded`는 고유 인코딩을 중복 제거·캐싱하며, `pop_ready_for_prefill(max_tokens_budget)`은 예산 초과 선두 티켓을 지연시켜 헤드-오브-라인 블로킹을 막으면서 FIFO 순서로 적합 티켓을 패킹하고, `telemetry()`는 `DvDTelemetry`를 반환합니다.
  - **생명주기**: L5 순수 서빙 런타임(`INV-5`)입니다.
- **`CascadeRlStage`**, **`CascadeTransitionPolicy`**, **`CascadeRlConfig`**, **`CascadeKlHandoff`**, **`CascadeOfflineStepOutput`**, **`CascadeOnlineStepOutput`**, **`CascadeRlTelemetry`**, & **`CascadeRlOrchestrator`** (`enum`s + `struct`s, `synop-framework` :: `synop_framework::rl::trainers::llm::cascade_rl`)
  - **필드 및 불변식**: `CascadeRlStage::{OfflinePreference, OnlineGrpo}`, `CascadeTransitionPolicy::{Either, Both}`. `CascadeRlConfig`는 `dpo_beta > 0`, `min_offline_steps >= 1`, `total_kl_budget > 0`(`1.0`), `offline_kl_budget_fraction in (0, 1)`(`0.4`), `0 <= online_kl_beta_initial <= online_kl_beta_max`(`0.04..0.5`), `clip_low in (0, 1)`(`0.2`), `clip_high > 0`(`0.28`), `kl_estimator: KlEstimator`(`K3`), `use_dr_grpo`를 강제합니다. `step_offline_preference`는 `alignment::losses::dpo_loss`를 호출해 1단계 KL 지출을 추적하고 스텝·마진 또는 오프라인 KL 상한 조건 충족 시 `initial_online_kl_beta`를 보정한 `CascadeKlHandoff` 영수증을 발급합니다. `step_online_grpo`는 잔여 예산이 할당된 온라인 예산의 50% 미만으로 내려가면 KL 베타를 적응 강화하면서 `rl::losses::grpo_loss_masked`를 실행합니다.
  - **생명주기**: `alignment::`와 `rl::`을 깔끔히 잇는 L6 학습(`rl::`) 다단계 선호-대-RL 오케스트레이터입니다.
- **`MllmArchFamily`**, **`VisionTowerKind`**, **`MmProjectorKind`**, **`AudioTowerKind`**, **`MllmCatalogEntry`**, **`MllmConfig`**, **`VisionTower`**, **`MmProjector`**, **`AudioTower`**, **`VirEncodedVisionOutput`**, **`HiCoEncodedVideoOutput`**, **`DvdSubmissionReceipt`**, **`DvdPrefillResult`**, & **`UniversalMllmEngine`** (`enum`s + `struct`s, `SynOP-Serve` :: `modalities::mllm`; `compute_image_modality_hash`, `merge_multimodal_embeddings`, `build_multimodal_radix_key` 포함)
  - **아키텍처 커버리지**: `DynamicRotaryVlm`(`qwen2_vl`, `qwen2_5_vl`, `qwen3_vl`, `qwen3_5`, `pixtral`, `kimi_vl`), `SigLipVlm`(`paligemma`, `gemma3_mm`, `idefics3`, `smolvlm`, `llava_next`, `minicpm_v`), `ClipVlm`(`llava`, `internvl`, `internvl3_5`, `internvideo3`, `molmo`), `OmniMultimodal`(`phi4_multimodal`, `qwen2_5_omni`, `qwen3_omni`)에 걸쳐 20종 HuggingFace MLLM 아키텍처를 서빙합니다. `internvl3_5` / `internvideo3`에 대해 L3 `VisualResolutionRouter`와 `HierarchicalVideoCompressor`를 자동 초기화하고, RFC 7693 BLAKE2b-256 `ModalityHash` 다이제스트를 L5 `DecoupledVisionPrefillPipeline`(`submit_image_dvd`, `submit_video_dvd`, `run_dvd_prefill_batch`) 및 `UniversalLlmEngine` 위의 프리픽스 캐시 `RadixEdgeKey` 병합에 연결합니다.
  - **생명주기**: 외부 `SynOP-Serve` 순수 추론 엔진입니다.

---

## 7. 인터랙티브 월드 모델 및 표현 공간 역학

### 7.1 핵심 연구 논문

39. **V-JEPA 2 / V-JEPA 2-AC** — Mido Assran, Adrien Bardes, David Fan, Quentin Garrido, Russell Howes et al. (Meta FAIR), *"V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning"*, 2025, [`arXiv:2506.09985`](https://arxiv.org/abs/2506.09985).
    - **핵심 통찰 및 수학**: 픽셀 공간 복원을 피하고 표현 공간에서 대규모 비디오로 Joint-Embedding Predictive Architecture를 사전학습한 뒤, 미래 잠재 상태 $\hat{z}_{t+1:t+H} = P_\phi(z_t, a_{t:t+H-1})$를 예측하는 액션 조건부 3D-RoPE 시공간 예측기(**V-JEPA 2-AC**)를 후학습합니다. 후보 개루프 액션 시퀀스를 종단 잠재 L1 에너지로 채점하여 제로샷 목표 조건부 모델 예측 제어(MPC)를 가능하게 합니다:
      $$E(a_{0:H-1}) = \frac{1}{N}\big\|\hat{z}_{t+H}(a_{0:H-1}) - z_{\text{goal}}\big\|_1.$$
40. **DreamerV3** — Danijar Hafner, Jurgis Pasukonis, Jimmy Ba, Timothy Lillicrap (Google DeepMind / University of Toronto), *"Mastering Diverse Domains through World Models"*, Nature 2025, [`arXiv:2301.04104`](https://arxiv.org/abs/2301.04104).
    - **핵심 통찰 및 수학**: 결정론적 순환 상태, unimix 범주형 확률 잠재 변수(영 확률 붕괴를 막는 1% 균일 혼합 하한), free-bits 균형 KL 역학 손실 $\max(b_{\text{free}}, \operatorname{KL}(q \| p))$, symlog 보상/가치 예측기를 갖춘 Recurrent State-Space Model(RSSM)을 학습합니다. 지평 $H$에 걸친 $\lambda$-리턴으로 순수 잠재 상상(imagination) 공간에서 액터-크리틱을 학습합니다:
      $$R_t^\lambda = r_t + \gamma c_t \Big((1 - \lambda) V_{t+1} + \lambda R_{t+1}^\lambda\Big).$$
41. **Cosmos World Foundation Model** — Niket Agarwal, Arslan Ali et al. (NVIDIA), *"Cosmos World Foundation Model Platform for Physical AI"*, 2025, [`arXiv:2501.03575`](https://arxiv.org/abs/2501.03575).
    - **핵심 통찰 및 수학**: 인과 3D 시각 토크나이저와 에고/로봇 액션 및 프롬프트에 조건화된 Diffusion-Forcing / Rectified-Flow 시공간 DiT를 결합해 피지컬 AI 미래 세계 시뮬레이션을 수행합니다.
42. **DIAMOND** — Eloi Alonso, Adam Jelley, Vincent Micheli, Anssi Kanervisto, Amos Storkey, Tim Pearce, François Fleuret (University of Geneva / Edinburgh / Microsoft), *"Diffusion for World Modeling: Visual Details Matter in Atari"*, NeurIPS 2024, [`arXiv:2405.12399`](https://arxiv.org/abs/2405.12399).
    - **핵심 통찰 및 수학**: 과거 관측과 액션에 조건화된 연속 디퓨전 월드 모델이 장기 지평 인터랙티브 게임플레이 및 RL 정책 학습에 핵심적인 미세 시각 디테일을 보존함을 입증합니다.
43. **Genie** — Jake Bruce, Michael Dennis, Ashley Edwards, Jack Parker-Holder, Yuge Shi et al. (Google DeepMind), *"Genie: Generative Interactive Environments"*, ICML 2024, [`arXiv:2402.15391`](https://arxiv.org/abs/2402.15391).
    - **핵심 통찰 및 수학**: 시공간 이산 비디오 토크나이저(VQ/FSQ), 프레임 간 전이를 이산 잠재 액션으로 양자화하는 비지도 Latent Action Model(LAM), 그리고 인터랙티브 플레이 가능 롤아웃을 생성하는 자기회귀 역학 트랜스포머를 결합합니다.
44. **IRIS** — Vincent Micheli, Eloi Alonso, François Fleuret (University of Geneva), *"Transformers are Sample-Efficient World Models"*, ICLR 2023, [`arXiv:2209.00588`](https://arxiv.org/abs/2209.00588).
    - **핵심 통찰 및 수학**: 각 프레임을 VQ-VAE로 인코딩하고 인과 트랜스포머로 후속 프레임 토큰, 보상, 에피소드 종료 여부를 예측함으로써 인터랙티브 환경을 자기회귀 이산 토큰 시퀀스로 모델링합니다.

### 7.2 구현된 SynOP 객체

- **`ActionConditionedDynamicsConfig` & `ActionConditionedDynamics`** (`struct`s, `synop-nn` :: `synop_nn::world_physical`)
  - **필드 및 불변식**: `d_latent`, `d_action`, `d_cond`, `n_heads`, `d_ff`(모두 `> 0`), `with_reward_head: bool`, `norm_eps`. 연속 액션(`[B, d_action]` 또는 지평 풀링 `[B, H, d_action]`)을 `action_in -> SiLU -> action_out`으로 인코딩하고 선택적 `extra_cond`/`timestep`과 융합하여 AdaLN-Zero `ConditionedDiTBlock`으로 3D `[B, S, d_latent]` 잠재 토큰을 변조하며, 선택적으로 평균 풀링 `reward_head`로 스칼라 보상을 예측합니다. `Module`, `PortModule`(`PORT_LATENT`, `PORT_ACTION` -> `PORT_LATENT`, `PORT_OUTPUT`, 선택적 `PORT_REWARD`), `ParamOverlay`를 구현합니다.
  - **생명주기**: L3 학습 및 서빙 모델 비종속 잠재 월드 전이 블록입니다.
- **`ActionHeadMode`**, **`ActionSafetyConfig`**, & **`ContinuousActionHead`** (`enum`, `struct`, `struct`, `synop-nn` :: `synop_nn::world_physical`)
  - **필드 및 불변식**: `ActionHeadMode::{DirectRegression, FlowVelocity}`. `ActionSafetyConfig`는 `GATE-07` FP32/FP64 정밀도(FP16/BF16/INT8 액추에이터 출력 거부), `enforce_finite`(`NaN`/`Inf` 거부), `prev_proprio`(`PORT_PROPRIO`) 및 지평 스텝 $h = 0 \dots H - 1$에 걸친 선택적 자유도별 `max_delta_per_step` 변화율 클램핑, 그리고 `enforce_on_chunk`를 통한 하드 `[min_bounds, max_bounds]` 작업공간 클램핑을 강제합니다. `ContinuousActionHead::denoise_action_chunk`는 최종 안전 클램핑 직전 `NoiseFlowScheduler`를 통해 결정론적 L0 `Philox4x32` Rectified Flow / Diffusion 적분을 실행합니다. `Module`과 `PortModule`을 구현합니다.
  - **생명주기**: 월드 모델과 VLA 정책을 잇는 L3 학습 및 서빙 연속 제어 헤드입니다.
- **`Vjepa3dPredictorBlock`** (`struct`, `synop-vision` :: `synop_vision::multimodal_routers::Vjepa3dPredictorBlock`)
  - **필드 및 불변식**: `d_model`, `action_dim`, `num_heads`, `d_ff`(`d_model % num_heads == 0`, 3D-RoPE용 짝수 `head_dim`), `rope_theta`(`10_000.0`, `> 0`), `causal: bool`(`true`), `action_proj -> SiLU -> action_gate` 브로드캐스트 조건화, Pre-RMSNorm + Q/K/V/O + L1 `partial_mrope` 3D $(T, H, W)$ RoPE + `sdpa` + SwiGLU FFN. `forward_predict`, `forward_predict_at_step`, `forward_predict_with_overlay`, 다단계 자기회귀 `rollout_latent_plan`(`[B, H_plan, action_dim] -> Vec<DenseTensor>`), 그리고 `goal_latent`까지의 정확한 평균 L1 잠재 거리를 계산하는 `mpc_goal_l1_energy`를 제공합니다. `Module`과 `PortModule`을 구현합니다.
  - **생명주기**: `UniversalWorldModelEngine`에 내장되는 L3 학습 및 서빙 표현 공간 예측기입니다.
- **`DreamerConfig` & `DreamerTrainer<W: WorldModelBackend, E: Env, B: ReplayBuffer>`** (`struct`s, `synop-framework` :: `synop_framework::rl::trainers::world::dreamer`)
  - **필드 및 메커니즘**: `DreamerConfig`는 `train: TrainConfig`, `world_model_lr`(`3e-4`), `batch_size`(`16`), `learning_starts`(`16`), `imagination_horizon`(`8`), `gamma`(`0.99`), `lambda`(`0.95`)를 설정합니다. `DreamerTrainer::train_step`은 (1) 실제 `Env` 전이를 `ReplayBuffer`에 수집하고, (2) `replay.len() >= learning_starts.max(batch_size)` 도달 시 월드 모델 역학/복원/보상/지속 헤드를 갱신하며, (3) `world.imagine_rollouts`로 잠재 궤적을 상상하고, (4) `dreamer_lambda_returns` 및 어드밴티지 `r - v`를 계산한 뒤, (5) `dreamer/{total_loss,world_model_loss,dynamics_kl,actor_loss,critic_loss,real_step_reward,env_steps}`를 로깅하며 순수 상상 공간에서 액터-크리틱을 갱신합니다.
  - **생명주기**: L6 학습(`rl::`) 모델 기반 월드-모델 RL 트레이너입니다.
- **`dreamer_lambda_returns` & `world_dynamics_kl_loss`** (`fn`s, `synop-framework` :: `synop_framework::rl::losses::multimodal_world`)
  - **수식 및 불변식**: `dreamer_lambda_returns`는 완전한 유한성 검증과 함께 `f64`로 후향 점화식 $R_t^\lambda = r_t + \gamma \cdot \operatorname{clamp}(c_t, 0, 1)\cdot ((1 - \lambda) V_{t+1} + \lambda R_{t+1}^\lambda)$을 계산합니다. `world_dynamics_kl_loss`는 free-bits 하한 범주형 KL $\max(\text{free\_bits}, \sum_i e^{\ell_{\text{post},i}}(\ell_{\text{post},i} - \ell_{\text{prior},i}))$을 평가합니다.
  - **생명주기**: DreamerV3/Dyna 월드 모델용 L6 학습 손실/리턴 프리미티브입니다.
- **`WorldModelArchFamily`**, **`WorldModelCatalogEntry`**, **`WorldModelConfig`**, & **`UniversalWorldModelEngine`** (`enum` + `struct`s, `SynOP-Serve` :: `modalities::world_model`; `supported_world_models`, `lookup_world_model_entry` 포함)
  - **아키텍처 커버리지**: 3개 `WorldModelArchFamily` 배리언트에 걸쳐 11종 World Action Model 아키텍처를 서빙합니다:
    1. `DiffusionForcingWorld`(`cosmos_world`, `diamond`, `oasis`, `gaia`, `framepack`, `causvid`, `self_forcing`): `ComposableKvCache` + 선택적 L5 `RollingVideoKvCache` 기반.
    2. `AutoregressiveTokenWorld`(`genie2`, `iris`): L1 `fsq_quantize` / `rvq_quantize` 코드북과 정확한 `fork_sequence` 트리 분기 결합.
    3. `LatentDynamicsPredictor`(`vjepa2_ac`, `dreamerv3`): $O(1)$ `RecurrentStatePool`(`causal_conv1d_silu` + `gated_deltanet_recurrence`) 및 선택적 L3 `Vjepa3dPredictorBlock` 기반.
  - **런타임 기능**: 모든 `step_world`에서 L4 `ActionSafetyBounds`를 강제하고, 세션별 `WorldLatentSlot`을 추적하며, $O(1)$/D2D Copy-on-Write `fork_world_session`, `snapshot_world_session`, `restore_world_session`, `rewind_world_rolling_kv`, `vjepa3d_zero_shot_goal_mpc`, 그리고 누수 없는 트리/MPC 플래너(`plan_best_action_sequence`, `plan_best_flat_action_chunks`, `plan_cem_action_sequence`)를 제공합니다.
  - **생명주기**: 외부 `SynOP-Serve` 인터랙티브 시뮬레이션 및 플래닝 엔진입니다.

---

## 8. 비전 백본, 공간 연산, 데이터 증강 및 3D 뉴럴 렌더링

### 8.1 핵심 연구 논문

45. **ResNet** — Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun (Microsoft Research), *"Deep Residual Learning for Image Recognition"*, CVPR 2016, [`arXiv:1512.03385`](https://arxiv.org/abs/1512.03385).
    - **핵심 통찰 및 수학**: 심층 계층을 항등 스킵 연결 $y = x + \mathcal{F}(x)$을 갖는 잔차 매핑 $\mathcal{F}(x) = \mathcal{H}(x) - x$ 학습으로 재정식화하여 임의로 깊은 스택에서의 최적화 저하를 제거합니다.
46. **ViT** — Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai et al. (Google Research), *"An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"*, ICLR 2021, [`arXiv:2010.11929`](https://arxiv.org/abs/2010.11929).
    - **핵심 통찰 및 수학**: 이미지 $[N, C, H, W]$를 스트라이드 합성곱으로 비중첩 $P \times P$ 패치 $[N, (H/P)(W/P), D]$ 토큰 시퀀스로 분할해 Pre-Norm Multi-Head Self-Attention과 GELU MLP로 처리합니다.
47. **CaiT / LayerScale** — Hugo Touvron, Matthieu Cord, Alexandre Sablayrolles, Gabriel Synnaeve, Hervé Jégou (Meta FAIR / Sorbonne), *"Going deeper with Image Transformers"*, ICCV 2021, [`arXiv:2103.17239`](https://arxiv.org/abs/2103.17239).
    - **핵심 통찰 및 수학**: 각 잔차 분기 출력에 작은 상수(예: $10^{-6}$)로 초기화된 채널별 학습 가능 대각 벡터 $\gamma \in \mathbb{R}^C$를 곱해 심층 비전 트랜스포머와 합성곱 신경망을 안정화합니다.
48. **Swin Transformer** — Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, Zheng Zhang, Stephen Lin, Baining Guo (Microsoft Research Asia), *"Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"*, ICCV 2021, [`arXiv:2103.14030`](https://arxiv.org/abs/2103.14030).
    - **핵심 통찰 및 수학**: 학습 가능 2D 상대 위치 편향 테이블 $B \in \mathbb{R}^{(2M-1)^2 \times H}$을 갖는 국소 $M \times M$ 비중첩 윈도우(`W-MSA`)로 자기 어텐션을 제한하고 순환 시프트 윈도우(`SW-MSA`)와 번갈아 배치해 이미지 픽셀 수에 선형인 복잡도로 교차 윈도우 상호작용을 달성합니다.
49. **ConvNeXt** — Zhuang Liu, Hanzi Mao, Chao-Yuan Wu, Christoph Feichtenhofer, Trevor Darrell, Saining Xie (FAIR / UC Berkeley), *"A ConvNet for the 2020s"*, CVPR 2022, [`arXiv:2201.03545`](https://arxiv.org/abs/2201.03545).
    - **핵심 통찰 및 수학**: 대커널($7 \times 7$) 깊이별(depthwise) 합성곱, 채널-라스트 `LayerNorm`, $4\times$ 역병목 점별 `Linear -> GELU -> Linear`, `LayerScale` 잔차 게이팅으로 잔차 합성곱 신경망을 현대화합니다.
50. **Deformable DETR** — Xizhou Zhu, Weijie Su, Lewei Lu, Bin Li, Xiaogang Wang, Jifeng Dai (SenseTime / USTC / CUHK), *"Deformable DETR: Deformable Transformers for End-to-End Object Detection"*, ICLR 2021, [`arXiv:2010.04159`](https://arxiv.org/abs/2010.04159).
    - **핵심 통찰 및 수학**: 이차 복잡도의 밀집 어텐션을 이중선형 격자 보간으로 $L$개 다중 스케일 특징 맵 위의 기준점 $p_q$ 주변 $P$개 학습 샘플링 오프셋에만 집중하는 **다중 스케일 변형 가능 어텐션(`MSDeformAttn`)**으로 대체합니다:
      $$\operatorname{MSDeformAttn}(z_q, \hat{p}_q, \{x^l\}_{l=1}^L) = \sum_{m=1}^{M} W_m \left[\sum_{l=1}^{L}\sum_{k=1}^{P} A_{mlqk} \cdot W'_m x^l\!\big(\phi_l(\hat{p}_q) + \Delta p_{mlqk}\big)\right].$$
51. **FPN** — Tsung-Yi Lin, Piotr Dollár, Ross Girshick, Kaiming He, Bharath Hariharan, Serge Belongie (FAIR / Cornell), *"Feature Pyramid Networks for Object Detection"*, CVPR 2017, [`arXiv:1612.03144`](https://arxiv.org/abs/1612.03144).
    - **핵심 통찰 및 수학**: $1 \times 1$ 측면 채널 투영, 하향식 $2\times$ 이중선형 업샘플링 덧셈, $3 \times 3$ 안티앨리어싱 평활화 합성곱을 통해 의미적으로 강력한 다중 스케일 피라미드 $\{P_2, P_3, \dots\}$를 구성합니다.
52. **SENet** — Jie Hu, Li Shen, Samuel Albanie, Gang Sun, Enhua Wu (Momenta / Oxford), *"Squeeze-and-Excitation Networks"*, CVPR 2018, [`arXiv:1709.01507`](https://arxiv.org/abs/1709.01507).
    - **핵심 통찰 및 수학**: 공간 전역 평균 풀링(`squeeze`)과 병목 게이팅 $\sigma(W_2\,\text{act}(W_1\,\operatorname{GAP}(x)))$(`excitation`)을 통해 채널 응답을 재보정합니다.
53. **EfficientNet** — Mingxing Tan, Quoc V. Le (Google Brain), *"EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks"*, ICML 2019, [`arXiv:1905.11946`](https://arxiv.org/abs/1905.11946).
    - **핵심 통찰 및 수학**: Mobile Inverted Bottleneck(`MBConv`) 블록(`1x1 expand -> depthwise conv -> Squeeze-and-Excitation -> 1x1 project`, `stride == 1 && C_in == C_out`일 때 조건부 잔차 스킵)을 적층합니다.
54. **Spatial Transformer Networks / Mask R-CNN / GIoU** — Max Jaderberg, Karen Simonyan, Andrew Zisserman, Koray Kavukcuoglu (DeepMind), *"Spatial Transformer Networks"*, NeurIPS 2015, [`arXiv:1506.02025`](https://arxiv.org/abs/1506.02025); Kaiming He, Georgia Gkioxari, Piotr Dollár, Ross Girshick (FAIR), *"Mask R-CNN"*, ICCV 2017, [`arXiv:1703.06870`](https://arxiv.org/abs/1703.06870)(`RoIAlign`); Hamid Rezatofighi, Nathan Tsoi, JunYoung Gwak, Amir Sadeghian, Ian Reid, Silvio Savarese, *"Generalized Intersection over Union: A Metric and A Loss for Bounding Box Regression"*, CVPR 2019, [`arXiv:1902.09630`](https://arxiv.org/abs/1902.09630).
    - **핵심 통찰 및 수학**: 미분 가능 이중선형 공간 샘플링(`grid_sample_2d`), 양자화 오차 없는 이중선형 RoI 풀링(`roi_align_2d`), 그리고 비중첩 경계 상자에서도 그래디언트를 보존하는 $\mathcal{L}_{\text{GIoU}} = 1 - \left(\text{IoU} - \frac{|C \setminus (A \cup B)|}{|C|}\right)$를 정립합니다.
55. **Mixup / CutMix / Random Erasing** — Hongyi Zhang, Moustapha Cisse, Yann N. Dauphin, David Lopez-Paz (FAIR), *"mixup: Beyond Empirical Risk Minimization"*, ICLR 2018, [`arXiv:1710.09412`](https://arxiv.org/abs/1710.09412); Sangdoo Yun, Dongyoon Han, Seong Joon Oh, Sanghyuk Chun, Junsuk Choe, Youngjoon Yoo (Clova AI), *"CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features"*, ICCV 2019, [`arXiv:1905.04899`](https://arxiv.org/abs/1905.04899); Zhun Zhong, Liang Zheng, Guoliang Kang, Shaozi Li, Yi Yang, *"Random Erasing Data Augmentation"*, AAAI 2020, [`arXiv:1708.04896`](https://arxiv.org/abs/1708.04896).
    - **핵심 통찰 및 수학**: 볼록 이미지-레이블 보간($\tilde{x} = \lambda x_i + (1 - \lambda) x_j$), 면적 비례 레이블 혼합을 수반한 직사각형 공간 패치 치환, 무작위 가림(occlusion) 마스킹으로 비전 분류기를 정규화합니다.
56. **3D Gaussian Splatting (3DGS)** — Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, George Drettakis (Inria / MPII), *"3D Gaussian Splatting for Real-Time Radiance Field Rendering"*, SIGGRAPH 2023 (ACM TOG), [`arXiv:2308.04079`](https://arxiv.org/abs/2308.04079).
    - **핵심 통찰 및 수학**: 장면을 비등방성 3D 가우시안 $(\mu_i, \Sigma_i = R_i S_i S_i^\top R_i^\top, c_i, \alpha_i)$로 표현하고, EWA 스플래팅 $\Sigma_{2\text{D}} = J W \Sigma_{3\text{D}} W^\top J^\top + 0.3 I$으로 공분산을 2D에 투영한 뒤, 앞-뒤 깊이 정렬 후 $C = \sum_i c_i \alpha'_i \prod_{j < i}(1 - \alpha'_j)$로 알파 합성하며, 그래디언트 기반 복제 및 저불투명도 가지치기로 장면 토폴로지를 적응 최적화합니다.
57. **NeRF** — Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik, Jonathan T. Barron, Ravi Ramamoorthi, Ren Ng (UC Berkeley / Google / UCSD), *"NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis"*, ECCV 2020, [`arXiv:2003.08934`](https://arxiv.org/abs/2003.08934).
    - **핵심 통찰 및 수학**: 연속 3D 좌표를 체적 밀도 $\sigma \ge 0$와 색상 $c \in [0, 1]^3$으로 매핑하고 이산 방출-흡수 체적 구적법으로 카메라 광선을 렌더링합니다:
      $$T_i = \exp\!\left(-\sum_{j < i} \sigma_j \delta_j\right), \qquad \alpha_i = 1 - \exp(-\sigma_i \delta_i), \qquad \hat{C} = \sum_i T_i \alpha_i c_i + T_{\text{end}} c_{\text{bg}}.$$
58. **Instant-NGP** — Thomas Müller, Alex Evans, Christoph Schied, Alexander Keller (NVIDIA), *"Instant Neural Graphics Primitives with a Multiresolution Hash Encoding"*, SIGGRAPH 2022 (ACM TOG), [`arXiv:2201.05989`](https://arxiv.org/abs/2201.05989).
    - **핵심 통찰 및 수학**: 심층 위치 인코딩 MLP를 XOR 소수 해싱 $h(x, y, z) = (x \oplus y\pi_2 \oplus z\pi_3) \bmod T$과 기하급수적 격자 해상도 $N_l = \lfloor N_{\min} b^l \rfloor$ 전반의 삼중선형 보간을 사용하는 $L$-계층 다중 해상도 공간 해시 테이블(`[L, T, F]`)로 대체해 소형 2층 밀도/RGB MLP에 입력합니다.
59. **PointNet & PointNet++** — Charles R. Qi, Hao Su, Kaichun Mo, Leonidas J. Guibas (Stanford), *"PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation"*, CVPR 2017, [`arXiv:1612.00593`](https://arxiv.org/abs/1612.00593); Charles R. Qi, Li Yi, Hao Su, Leonidas J. Guibas, *"PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space"*, NeurIPS 2017, [`arXiv:1706.02413`](https://arxiv.org/abs/1706.02413).
    - **핵심 통찰 및 수학**: 공유 점별 MLP와 대칭 최대 풀링(`PointNet`)으로 순열 불변 점군 학습을 달성하고, **최원점 샘플링(FPS, Farthest Point Sampling)**, 거리 공간 **볼 쿼리(Ball Query)** 국소 그룹화, 상대 좌표 인코딩 $[p_j - p_c \| f_j]$, 공유 MLP, 중심점별 최대 풀링을 결합한 Set Abstraction 계층으로 계층적 학습(`PointNet++`)을 확장합니다.

### 8.2 구현된 SynOP 객체

- **`ResidualBlock`** (`struct`, `synop-nn` :: `synop_nn::module::ResidualBlock`)
  - **필드 및 메커니즘**: 임의의 박싱된 `Box<dyn UnaryModule>`(`inner`)을 감싸 `forward_train`(자동미분 `Tape::add`), `forward_infer`, `forward_infer_with_overlay` 전반에서 `x + inner(x)`를 계산하며 완전한 `Module` 파라미터 및 리만 도메인 전달을 지원합니다.
  - **생명주기**: L3 학습 및 서빙 범용 ResNet 스킵 래퍼입니다.
- **`PatchEmbed2d` & `VitVisionBlock`** (`struct`s, `synop-vision` :: `synop_vision::blocks::transformer`)
  - **필드 및 메커니즘**: `PatchEmbed2d`는 스트라이드 `Conv2d(k=P, s=P)`와 디바이스 상주 `permute_nd(&[0, 2, 3, 1])`로 `[N, (H/P)(W/P), embed_dim]`을 생성합니다. `VitVisionBlock`은 `Module`, `PortModule`, 라이브 `ParamOverlay`(`forward_tokens_with_overlay`)를 갖춘 Pre-LayerNorm ViT / DINOv2 / EVA-02 어텐션(`sdpa`, `LayerScale2d` `ls1`/`ls2`, GELU MLP)을 구현합니다.
  - **생명주기**: L3 학습 및 서빙 Vision Transformer 프리미티브입니다.
- **`LayerScale2d`** (`struct`, `synop-vision` :: `synop_vision::blocks::conv::LayerScale2d`)
  - **필드 및 메커니즘**: `init_value`(예: `1e-6`)로 초기화된 학습 가능 `[channels]` `gamma`를 보유하며 NCHW(`forward_nchw`)와 토큰-라스트(`forward_last_dim`) 브로드캐스트 스케일링을 모두 지원합니다. `Module`을 구현합니다.
  - **생명주기**: ViT 및 ConvNeXt용 L3 학습 및 서빙 잔차 안정화 프리미티브입니다.
- **`SwinTransformerBlock`** (`struct`, `synop-vision` :: `synop_vision::blocks::transformer::SwinTransformerBlock`)
  - **필드 및 불변식**: `dim % num_heads == 0`, `window_size`, `shift_size`, `norm1`/`norm2`, `qkv`, `proj`, 학습 가능 `rel_pos_bias_table: [(2*Ws - 1)^2, num_heads]`, GELU MLP(`fc1`, `fc2`). `forward_nhwc`는 100% 디바이스 상주 `cyclic_shift_2d_tensor`, `window_partition_2d_tensor`, `index_select` 상대 편향 어텐션, `window_reverse_2d_tensor`, 역 순환 시프트를 실행합니다. `Module`과 `PortModule`을 구현합니다.
  - **생명주기**: L3 학습 및 서빙 계층적 윈도우 비전 트랜스포머 블록입니다.
- **`SwinWindowAttention`**, **`AxialAttentionConfig`**, & **`AxialAttention`** (`struct`s, `synop-nn` :: `synop_nn::spatial_attn`)
  - **필드 및 메커니즘**: `SwinWindowAttention`은 `UniversalAttention`(`PositionEncodingKind::RelativeBias2D`)을 L1 `cyclic_shift_2d_tensor` 및 `window_partition_2d_tensor` / `window_reverse_2d_tensor`와 조합합니다. `AxialAttention`은 `UniversalAttention` 인스턴스 위 디바이스 상주 `permute_nd`로 2D `[B, H, W, C]` 어텐션을 $O(HW(H + W))$ (`forward_2d`)로, 3D `[B, T, H, W, C]` 어텐션을 $O(THW(T + H + W))$ (`forward_3d`, 선택적 `causal_time`)로 분해합니다.
  - **생명주기**: L3 학습 및 서빙 공간/시공간 어텐션 모듈입니다.
- **`ConvNeXtBlock`** (`struct`, `synop-vision` :: `synop_vision::blocks::conv::ConvNeXtBlock`)
  - **필드 및 메커니즘**: 깊이별 `Conv2d`(`groups = channels`, 예: $7 \times 7$), 채널-라스트 `LayerNorm`, 역병목 `pwconv1 -> GELU -> pwconv2`, 디바이스 상주 `permute_nd` 기반 `LayerScale2d` 잔차 덧셈을 수행합니다. `ParamOverlay`와 함께 4D NCHW(`forward_nchw_with_overlay`) 및 `PortModule`을 통한 재형성 2D 토큰 격자를 모두 지원합니다.
  - **생명주기**: L3 학습 및 서빙 ConvNeXt 백본 블록입니다.
- **`MSDeformAttnConfig`**, **`MultiScaleDeformableAttention`**, **`ms_deform_attn_core_f32`**, & **`ms_deform_attn_core_bwd_f32`** (`struct`s + `fn`s, `synop-nn` :: `synop_nn::spatial_attn`)
  - **필드 및 불변식**: `d_model % n_heads == 0`, `n_levels`, `n_points > 0`; 학습 가능 `value_proj`, `sampling_offsets`(`d_model -> H*L*P*2`), `attention_weights`(`d_model -> H*L*P`, `L*P`에 걸쳐 소프트맥스 정규화), `output_proj`. `ms_deform_attn_core_f32`는 영-패딩 이중선형 샘플링(`align_corners = false`: `ix = loc_x * W - 0.5`)을 수행하며, `ms_deform_attn_core_bwd_f32`는 정확한 해석적 그래디언트 `(d_value, d_sampling_locations, d_attention_weights)`를 제공합니다.
  - **생명주기**: L3 학습(해석적 순전파/역전파) 및 서빙 다중 스케일 변형 가능 어텐션입니다.
- **`FeaturePyramidNetwork`** (`struct`, `synop-vision` :: `synop_vision::blocks::conv::FeaturePyramidNetwork`)
  - **필드 및 메커니즘**: 피라미드 레벨별 `lateral_convs`($1 \times 1$) 및 `output_convs`($3 \times 3$); `forward_pyramid_with_overlay`는 L1 `interpolate_2d(Bilinear, false)` + `add`로 거친-세밀 융합을 수행합니다. `Module`과 `PortModule`(`c2, c3, ... -> p2, p3, ...`)을 구현합니다.
  - **생명주기**: L3 학습 및 서빙 다중 스케일 탐지/분할 넥(neck)입니다.
- **`SqueezeExcite2d` & `MbConvBlock`** (`struct`s, `synop-vision` :: `synop_vision::blocks::conv`)
  - **필드 및 메커니즘**: `SqueezeExcite2d`는 `mean_dim` GAP -> `fc_reduce -> SiLU -> fc_expand -> Sigmoid` 채널 게이팅을 계산합니다. `MbConvBlock`은 `Module`, `PortModule`, `ParamOverlay`를 지원하며 `stride == 1 && in_channels == out_channels`일 때 잔차 스킵과 함께 `conv_expand (1x1) -> SiLU -> conv_dw (groups=mid) -> SiLU -> SqueezeExcite2d -> conv_project (1x1)`을 실행합니다.
  - **생명주기**: L3 학습 및 서빙 EfficientNet / MobileNetV3 블록입니다.
- **공간 비전 연산(Spatial Vision Ops)** (`fn`s + `enum`, `synop-vision::ops`가 `synop_compute::domains::vision` 및 `synop_compute::vision_ext_ops`를 재수출):
  - `roi_align_2d`: 정확한 Mask R-CNN 이중선형 `RoIAlign`(`aligned` 반픽셀 시프트, CPU 병렬 + CUDA NVRTC `synop_roi_align_2d_f32`).
  - `grid_sample_2d` & `GridPaddingMode`: 경계 패딩을 설정할 수 있는 미분 가능 공간 트랜스포머 이중선형 샘플링.
  - `box_iou_matrix` / `box_iou_matrix_tensor`, `nms_2d`, `giou_loss_boxes`: 객체 탐지 쌍별 IoU, 탐욕적 비최대 억제(NMS), Generalized IoU 회귀 손실.
  - `window_partition_2d` / `window_partition_2d_tensor`, `window_reverse_2d` / `window_reverse_2d_tensor`, `cyclic_shift_2d` / `cyclic_shift_2d_tensor`: Swin 윈도우 분할 및 2D 순환 롤 커널.
  - `interpolate_2d` / `interpolate_2d_bwd` & `pad_2d` / `pad_2d_bwd`: 해석적 역전파를 포함한 교체 가능 `NativeCpu` / `NativeCuda` / `HostBridged` 2D 공간 리샘플링 및 패딩.
  - **생명주기**: 학습 및 서빙 비전 모델이 공유하는 L1 연산 커널입니다.
- **`PadMode`**, **`VisionTransformOp`**, **`VisionPipeline`**, & **`VisionTransforms`** (`enum`s + `struct`s, `synop-vision` :: `synop_vision::transforms`)
  - **배리언트 및 메서드**: 결정론적 Philox 서브시드(`PhiloxKey::from_seed_domain(_, RngDomain::DROPOUT)`)를 갖춘 조합 가능 `torchvision.transforms.v2` / `timm` 증강 파이프라인입니다. `horizontal_flip_nchw`, `vertical_flip_nchw`, `random_horizontal_flip_nchw`, `random_vertical_flip_nchw`, `pad_nchw`(`PadMode::{Constant, Reflect, Edge}`, L1 `pad_2d` 기반 제로카피 고속 경로), `center_crop_nchw`, `random_crop_nchw`, `random_resized_crop_nchw`(이중선형), `color_jitter_nchw`(BT.601 루마 대비 + 정확한 RGB $\leftrightarrow$ HSV 색상 이동), `random_erasing_nchw`, `normalize_image_nchw`, `mixup_cutmix_batch`(`(mixed_images, mixed_soft_labels, effective_lambda)` 반환)을 제공합니다.
  - **생명주기**: 학습 데이터 증강 및 서빙 전처리입니다.
- **`CameraIntrinsics`**, **`ProjectedSplatSet`**, **`gaussian_3d_project_splats`**, **`gaussian_splat_rasterize_fwd`**, **`gaussian_splat_rasterize_bwd` / `gaussian_splat_rasterize_bwd_tensor`**, & **`GaussianSplat3dScene`** (`struct`s + `fn`s, `synop-3d` :: `synop_3d::{ops, gs3d}`, 커널 위치 `synop_compute::domains::rendering`)
  - **필드 및 불변식**: `GaussianSplat3dScene`은 학습 가능 `means3d: [N, 3]`, `log_scales: [N, 3]`, `quats_wxyz: [N, 4]`, `sh_dc: [N, 3]`, `opacity_logits: [N]`을 저장합니다. `gaussian_3d_project_splats`는 EWA 원근 투영 $\Sigma_{2\text{D}} = J W \Sigma_{3\text{D}} W^\top J^\top + 0.3 I$, SH-0 색상 `sh_dc * 0.2820948 + 0.5`, IEEE-754 전순서 앞-뒤 깊이 정렬(`f32::total_cmp`, `tz <= 0.1` 또는 `det <= 1e-8` 컬링; 엄격 오류 반환 변형 `try_gaussian_3d_project_splats`는 `NaN`/`Inf` 거부)을 계산합니다. `render_camera`는 `gaussian_splat_rasterize_fwd`를 호출하고, `backward_raster`는 해석적 그래디언트 `(d_means2d, d_conics, d_colors, d_opacities)`를 노출하며, `densify_and_prune`은 `grad_threshold`를 초과하는 스플랫을 복제(`log_scales`를 `-0.2` 축소)하면서 $\sigma(\text{opacity}) < \text{min\_opacity}$인 스플랫을 가지치기합니다. `ParamOverlay`와 함께 `Module` 및 `PortModule`을 구현합니다.
  - **생명주기**: L1 커널 + L3 미분 가능 3D 장면 최적화(학습) 및 실시간 뷰 렌더링(서빙)입니다.
- **`HashGridConfig`**, **`hash_grid_encode_fwd`**, **`hash_grid_encode_bwd`**, **`nerf_volume_render_fwd` / `nerf_volume_render_fwd_tensor`**, **`nerf_volume_render_bwd` / `nerf_volume_render_bwd_tensor`**, & **`InstantNgpNerfModel`** (`struct`s + `fn`s, `synop-3d` :: `synop_3d::{ops, nerf}`, 커널 위치 `synop_compute::domains::rendering`)
  - **필드 및 불변식**: `HashGridConfig`는 `num_levels`(`8`), `table_size`(`4096`), `feat_dim`(`2`), `base_resolution`(`8`), `per_level_scale`(`1.5`)을 정의하며 `level_resolutions()`가 $\lfloor N_0 s^l \rfloor$을 계산합니다. `hash_grid_encode_fwd`와 `hash_grid_encode_bwd`는 소수 XOR 해싱(`2_654_435_761`, `805_459_861`)으로 CUDA NVRTC(`atomicAdd` 스캐터-덧셈) 또는 락-프리 레벨별 CPU 스레드에서 실행됩니다. `InstantNgpNerfModel`은 `hash_table: [L, T, F]`를 `mlp_fc1 -> ReLU -> mlp_out`과 결합해 `softplus` 밀도 $\sigma$와 `sigmoid` RGB(`query_points_with_overlay`), 체적 광선 구적(`render_rays`), 해석적 역전파 훅(`backward_hash_grid`, `backward_volume_render`)을 제공합니다. `Module`과 `PortModule`을 구현합니다.
  - **생명주기**: L1 커널 + L3 미분 가능 NeRF 학습 및 신규 시점 서빙입니다.
- **`PointNet2SetAbstraction`** (`struct`, `synop-3d` :: `synop_3d::pointnet::PointNet2SetAbstraction`) & **`ball_query_gpu` / `scatter_sum_gpu`** (`fn`s, `synop-3d::ops`)
  - **필드 및 메커니즘**: `num_centroids`, `radius`, `max_samples`, `coord_dim`, `in_feat_dim`, `out_dim`, `mlp_1: Linear(coord_dim + in_feat_dim -> hidden_dim)`, `mlp_2: Linear(hidden_dim -> out_dim)`. `forward_infer`는 결정론적 `synop_tensor::farthest_point_sampling`, `synop_tensor::ball_query` 그룹화(빈 슬롯은 중심점으로 기본 설정), 상대 좌표 차감 `p_j - p_c`, `mlp_1 -> ReLU -> mlp_2`, 대칭 중심점별 최대 풀링을 실행하여 `(centroid_coords, pooled_features, centroid_indices)`를 반환합니다. `Module`을 구현합니다.
  - **생명주기**: L3 학습 및 서빙 3D 점군 인코더 계층입니다.

---

## 마스터 논문-객체 교차 참조 매트릭스

| 도메인 | 검증된 논문 (arXiv ID) | 주요 SynOP 크레이트 및 모듈 경로 | 핵심 검증 객체 |
| :--- | :--- | :--- | :--- |
| **1. 플로우 및 디퓨전 솔버** | DDPM (`2006.11239`), iDDPM (`2102.09672`), DDIM (`2010.02502`), CFG (`2207.12598`), EDM (`2206.00364`), DPM-Solver (`2206.00927`), DPM-Solver++ (`2211.01095`), Input Perturb (`2301.11706`), Flow Matching (`2210.02747`), Rectified Flow (`2209.03003`) | `synop_nn::{diffusion_flow, multimodal_gen, looped_diffusion_mobius}`, `SynOP-Serve::modalities::{image_gen, video_gen}` | `NoiseFlowScheduler`, `NoiseScheduleKind`, `PredictionType`, `VarianceType`, `NoiseInjectionConfig`, `FlowChurnConfig`, `DiffusionStepOptions`, `integrate_schedule_curve`, `SinusoidalTimestepEmbed`, `cfg_combine`, `multi_cfg_combine`, `TransportFormulation`, `FlowMapConditioner`, `ImageGenSchedulerKind`, `shift_flow_timestep` |
| **2. 증류 및 스텝 캐싱** | MeanFlow (`2505.13447`), Shortcut (`2410.12557`), SCFM (`2510.17858`), sCM (`2410.11081`), DMD (`2311.18828`), DMD2 (`2405.14867`), TeaCache (`2411.19108`), TaylorSeer (`2503.06923`) | `synop_framework::distill::{mean_flow, shortcut_scfm, scm, dmd, losses}`, `synop_nn::looped_diffusion_mobius`, `synop_serve::exec::multimodal_runtime` | `MeanFlowTrainer`, `mean_flow_step`, `ShortcutScfmTrainer`, `shortcut_scfm_step`, `ScmTrainer`, `scm_consistency_loss`, `DmdTrainer`, `dmd_score_matching_grad`, `dmd2_gan_critic_loss`, `FeatureCacheForecaster`, `TaylorSeerForecaster`, `DiffusionCachePolicy`, `DiffusionStepCacheRuntime` |
| **3. 보상, 정렬 및 플로우 RL** | ReFL (`2304.05977`), DRaFT (`2309.17400`), Diffusion-DPO (`2311.12908`), DDPO (`2305.13301`), Flow-GRPO (`2505.05470`), DanceGRPO (`2505.07818`), GRPO-Guard (`2510.22319`) | `synop_framework::{distill::refl, alignment::diffusion_dpo, rl::trainers::{diffusion::flow_grpo, video::video_grpo}}` | `DifferentiableReward`, `ReflTrainer`, `refl_direct_reward_loss`, `DiffusionDpoTrainer`, `diffusion_dpo_loss`, `ddpo_flow_grpo_loss`, `FlowGrpoTrainer`, `GrpoGuardConfig`, `grpo_guard_regulated_ratio`, `VideoGrpoTrainer`, `video_temporal_consistency_loss` |
| **4. 백본, 루프 및 비디오 어텐션** | DiT (`2212.09748`), SD3 MMDiT (`2403.03206`), Wan 2.1/2.2 (`2503.20314`), Mobius Shift (`2502.20307`), Radial Attn (`2506.19852`), SVG2 (`2505.18875`), SageAttention2 (`2411.10958`) | `synop_compute::multimodal_frontier_ops`, `synop_nn::{diffusion_flow, multimodal_gen, looped_diffusion_mobius}`, `SynOP-Serve::modalities::{image_gen, video_gen}` | `ConditionedDiTBlock`, `MMDiTBlock`, `CausalConv3d`, `ConvTranspose3d`, `PatchEmbed3d`, `Unpatchify3d`, `AudioVisualSyncBlock`, `LoopedDiTBlock`, `DualLoopStateCarry`, `LatentCycleShiftSchedule`, `SharedMemoryFfnPool`, `MobiusBackwardResidual`, `MobiusDecoupledBlock`, `radial_spatiotemporal_attn`, `svg2_semantic_block_sparse_attn`, `sage_smooth_quant_attn`, `UniversalImageGenEngine`, `UniversalVideoGenEngine` |
| **5. 인과 비디오 및 컨텍스트 패킹** | Diffusion Forcing (`2407.01392`), CausVid (`2412.07772`), Vid2World (`2505.14357`), Self-Forcing (`2506.08009`), FramePack (`2504.12626`) | `synop_serve::exec::multimodal_runtime`, `synop_framework::distill::{causvid, self_forcing}` | `FramePackConfig`, `VideoFrameSlot`, `FramePackContextCompressor`, `RollingVideoKvCache`, `CausVidWorldDistillTrainer`, `causvid_world_distill_step`, `SelfForcingVideoTrainer` |
| **6. InternVL3.5 및 InternVideo** | InternVL3.5 (`2508.18265`), InternVideo2.5 (`2501.12386`) | `synop_vision::multimodal_routers`, `synop_serve::exec::multimodal_runtime`, `synop_framework::rl::trainers::llm::cascade_rl`, `SynOP-Serve::modalities::mllm` | `VisualResolutionRouter`, `HierarchicalVideoCompressor`, `VisionEncodeTicket`, `DecoupledVisionPrefillPipeline`, `CascadeRlOrchestrator`, `CascadeKlHandoff`, `UniversalMllmEngine`, `VisionTower`, `MmProjector`, `AudioTower` |
| **7. 인터랙티브 월드 모델** | V-JEPA 2 (`2506.09985`), DreamerV3 (`2301.04104`), Cosmos (`2501.03575`), DIAMOND (`2405.12399`), Genie (`2402.15391`), IRIS (`2209.00588`) | `synop_nn::world_physical`, `synop_vision::multimodal_routers`, `synop_framework::rl::trainers::world::dreamer`, `SynOP-Serve::modalities::world_model` | `ActionConditionedDynamics`, `ContinuousActionHead`, `ActionSafetyConfig`, `Vjepa3dPredictorBlock`, `DreamerTrainer`, `dreamer_lambda_returns`, `world_dynamics_kl_loss`, `UniversalWorldModelEngine` |
| **8. 비전 백본 및 3D 렌더링** | ResNet (`1512.03385`), ViT (`2010.11929`), CaiT (`2103.17239`), Swin (`2103.14030`), ConvNeXt (`2201.03545`), Deformable DETR (`2010.04159`), FPN (`1612.03144`), SENet (`1709.01507`), EfficientNet (`1905.11946`), STN (`1506.02025`), Mask R-CNN (`1703.06870`), GIoU (`1902.09630`), Mixup (`1710.09412`), CutMix (`1905.04899`), Random Erasing (`1708.04896`), 3DGS (`2308.04079`), NeRF (`2003.08934`), Instant-NGP (`2201.05989`), PointNet (`1612.00593`), PointNet++ (`1706.02413`) | `synop_nn::{module, spatial_attn}`, `synop_vision::{blocks, ops, transforms}`, `synop_3d::{gs3d, nerf, pointnet, ops}` | `ResidualBlock`, `PatchEmbed2d`, `VitVisionBlock`, `LayerScale2d`, `SwinTransformerBlock`, `SwinWindowAttention`, `AxialAttention`, `ConvNeXtBlock`, `MultiScaleDeformableAttention`, `FeaturePyramidNetwork`, `SqueezeExcite2d`, `MbConvBlock`, `roi_align_2d`, `grid_sample_2d`, `giou_loss_boxes`, `VisionPipeline`, `VisionTransforms`, `GaussianSplat3dScene`, `InstantNgpNerfModel`, `PointNet2SetAbstraction` |
