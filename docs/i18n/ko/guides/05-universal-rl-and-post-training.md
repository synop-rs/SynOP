# 05 — 범용 강화학습 및 사후 학습 (`synop-framework::rl`)

레이어 6(`synop-framework::rl`)은 **LLM 사후 학습 및 RLVR, 온-폴리시 및 분포 매칭 증류, 이미지/비디오 디퓨전 및 플로우 RL, 비디오 네이티브 자기회귀 RL, 다중 코드북 오디오-LM RL, 고전 제어/로보틱스 RL, 모델 기반 월드 모델 RL**을 **7개 트레이너 계열과 20개의 라이브 콜백 브리지 트레이너**로 통합하며, **6개 언어 전체**(Rust, Python, TypeScript, C99/C++20/UE5, C#/Unity IL2CPP, Java 23 Panama FFM / Android JNI)에서 100% 동등하게 동작합니다.

---

## 1. 아키텍처 개요: 분리된 SPI 콜백이 어디서나 작동하는 이유

대부분의 RL 프레임워크는 손실 수학을 단일 모델 런타임, 롤아웃 엔진, 또는 시뮬레이터에 강하게 결합합니다. 텍스트 LLM에서 정류 플로우(rectified-flow) 비디오 모델, 다중 코드북 음성 코덱, 혹은 Unity/UE5 물리 루프로 옮겨가는 순간 전체 학습 스택을 처음부터 다시 작성해야 합니다.

SynOP은 레이어 6을 좁은 **서비스 제공자 인터페이스(`crates/synop-framework/src/rl/spi.rs`)** 경계로 깔끔하게 분리합니다.

```mermaid
flowchart LR
    subgraph Host["호스트 런타임 (Rust / Python / TS / C++ / C# / Java)"]
        RB["RolloutBackend / Env / VecEnv"]
        PB["PolicyBackend / GeneratorBackend / WorldModelBackend"]
        RF["RewardFn / CompositeReward / DifferentiableReward"]
        RP["ReferencePolicy / TeacherPolicy / ScoreCriticBackend"]
        WS["WeightSyncPort"]
    end

    subgraph Core["SynOP 레이어 6 Rust 코어 (NumericFirewall + 손실 커널)"]
        ADV["어드밴티지 추정기<br/>GRPO / Dr.GRPO / RLOO / GAE / Lambda-Returns"]
        LOSS["순수 함수형 손실 커널<br/>Clipped Surrogate / DPO 계열 / OPD / DMD2 / sCM / SAC / DDQN"]
        CB["CallbackChain<br/>DiagnosticsCallback / CheckpointPort"]
    end

    RB -->|"RolloutSample / EnvStep"| Core
    RF -->|"RewardOutcome"| ADV
    PB -->|"log_probs / values / latents"| LOSS
    RP -->|"ref_log_probs / teacher / real_score"| LOSS
    LOSS -->|"검증된 그래디언트 신호"| PB
    PB -->|"snapshot_params"| WS
    Core --> CB
```

모든 트레이너는 **오케스트레이션, 어드밴티지 정규화, 수치 가드레일(`NumericFirewall`), KL/선호도/증류 수학, 메트릭 집계, 수명주기 콜백**을 직접 책임지고, 모델별 순전파·역전파와 환경 스텝 진행은 교체 가능한 트레이트에 위임합니다.

| SPI 트레이트 | 책임 | 대표적인 프로덕션 구현 |
| :--- | :--- | :--- |
| `PolicyBackend` | `compute_log_probs`, `compute_values`, `apply_step`, `weight_generation`, `snapshot_params` | SynOP 네이티브 모델, PyTorch/FSDP 브리지, LoRA 어댑터 |
| `RolloutBackend` | `generate(prompts, group_size) -> Vec<RolloutSample>` | `synop-serve`, 원격 vLLM/SGLang 클러스터, 디퓨전/플로우 샘플러 |
| `RewardFn` / `CompositeReward` | `score(samples) -> Vec<RewardOutcome>` (가중 합성 및 세부 내역 포함) | 수학/코드 검증기, 신경망 RM, CLIP/PickScore, ASR WER, 원격 RPC |
| `ReferencePolicy` / `TeacherPolicy` | 동결된 `ref_log_probs` 또는 `teacher_log_probs` (`CachedRefPolicy` 지원) | 기본 가중치, LoRA 비활성화 순전파, 대형 교사 서버 |
| `WeightSyncPort` | `sync_weights(generation, params) -> WeightSyncReceipt` | `synop-serve::WeightHotSwapCoordinator`, NCCL 브로드캐스트, HTTP/gRPC |
| `GeneratorBackend` / `ScoreCriticBackend` | 소수 스텝 잠재 생성기 + 동결 실제 스코어 및 온라인 가짜 스코어 크리틱 | DMD2, sCM, Self-Forcing용 DiT / UNet / 인과 비디오 DiT |
| `DifferentiableReward` | 잠재/픽셀 공간에서 스칼라 보상 **및** $\nabla_x R(x)$ 직접 반환 | 미분 가능 심미성, PickScore 또는 물리 보상 헤드(ReFL) |
| `Env` / `VecEnv` / `SyncVecEnv` | 에피소드 종료/절단 시 자동 리셋을 포함한 `reset` / `step` | Gymnasium, MuJoCo, IsaacLab, Unity ML-Agents, UE5, Android JNI |
| `ControlActorCritic` / `SacAgentBackend` / `DqnAgentBackend` / `WorldModelBackend` | 특화된 액터-크리틱, Q-네트워크, RSSM 상상 백엔드 | 연속/이산 로보틱스 정책 및 잠재 월드 모델 |

모든 손실 커널이 검증된 `f32`/`f64` 로그 확률, 잠재 텐서, 스칼라 신호 위에서 동작하므로 **정책이 PyTorch, C++20/UE5, Unity IL2CPP, Node.js, Java 23 중 어디에 있든 정확히 동일한 Rust 수치 엔진이 동일하게 실행됩니다**.

---

## 2. 전체 워크스루: 7개 계열 및 20개 라이브 트레이너 전체

모든 트레이너는 공통 `TrainConfig`(`learning_rate`, `max_grad_norm`, `weight_sync_every`, `seed`)를 포함하며 `CallbackChain`에 `TrainEvent::StepEnd`를 방출합니다.

### 한눈에 보는 카탈로그 (전체 20개 트레이너)

| # | 계열 | 트레이너 | 설정 구조체 | 기본 메트릭 접두사 |
| :-: | :--- | :--- | :--- | :--- |
| 1 | LLM / RLVR | `GrpoTrainer` | `GrpoConfig` | `grpo/*` (`loss`, `reward_mean`, `kl`, `clip_fraction`) |
| 2 | LLM / RLVR | `PpoTrainer` | `PpoConfig` | `ppo/*` (`loss`, `policy_loss`, `value_loss`, `approx_kl`) |
| 3 | LLM / RLVR | `DpoTrainer` | `DpoConfig` | `dpo/*`, `orpo/*`, `kto/*` (`loss`, `margin`, `accuracy`) |
| 4 | LLM / RLVR | `SftTrainer` | `SftConfig` | `sft/*` (`loss`, `perplexity`) |
| 5 | LLM / RLVR | `RewardTrainer` | `RewardConfig` | `rm/*` (`loss`, `accuracy`, `margin`) |
| 6 | 증류 (Distillation) | `OpdTrainer` | `OpdConfig` | `opd/*` (`loss`, `distill_loss`, `mean_log_ratio`) |
| 7 | 증류 (Distillation) | `DmdTrainer` | `DmdConfig` | `dmd/*` (`loss`, `fake_score_loss`, `gan_loss`) |
| 8 | 증류 (Distillation) | `ScmTrainer` | `ScmConfig` | `scm/*` (`loss`, `warmup_scale`) |
| 9 | 디퓨전 / 플로우 | `FlowGrpoTrainer` | `FlowGrpoConfig` | `flow_grpo/*` (`loss`, `reward_mean`, `kl`, `clip_fraction`) |
| 10 | 디퓨전 / 플로우 | `DiffusionDpoTrainer` | `DiffusionDpoConfig` | `diffusion_dpo/*` (`loss`, `margin`, `accuracy`) |
| 11 | 디퓨전 / 플로우 | `ReflTrainer` | `ReflConfig` | `refl/*` (`loss`, `reward_mean`, `anchor_loss`) |
| 12 | 비디오 네이티브 | `VideoGrpoTrainer` | `VideoGrpoConfig` | `video_grpo/*` (`loss`, `reward_mean`, `temporal_penalty`) |
| 13 | 비디오 네이티브 | `SelfForcingVideoTrainer` | `SelfForcingConfig` | `self_forcing/*` (`loss`, `fake_score_loss`, `continuity_loss`) |
| 14 | 오디오-LM | `AudioLmGrpoTrainer` | `AudioLmGrpoConfig` | `audio_grpo/*` (`loss`, `reward_mean`, `alignment_penalty`) |
| 15 | 오디오-LM | `AudioLmDpoTrainer` | `AudioLmDpoConfig` | `audio_dpo/*` (`loss`, `margin`, `accuracy`) |
| 16 | 오디오-LM | `AudioLmOpdTrainer` | `AudioLmOpdConfig` | `audio_opd/*` (`loss`, `distill_loss`, `acoustic_anchor_kl`) |
| 17 | 제어 / 로보틱스 | `EnvPpoTrainer` | `EnvPpoConfig` | `env_ppo/*` (`loss`, `policy_loss`, `value_loss`, `entropy`) |
| 18 | 제어 / 로보틱스 | `SacTrainer` | `SacConfig` | `sac/*` (`critic_loss`, `actor_loss`, `alpha`, `alpha_loss`) |
| 19 | 제어 / 로보틱스 | `DqnTrainer` | `DqnConfig` | `dqn/*` (`loss`, `epsilon`, `mean_q`) |
| 20 | 월드 모델 | `DreamerTrainer` | `DreamerConfig` | `dreamer/*` (`total_loss`, `world_model_loss`, `dynamics_kl`, `actor_loss`, `critic_loss`) |

### 계열 A — LLM 및 멀티모달 사후 학습 / RLVR (`rl::trainers::llm` — 5개 트레이너)

#### 1. `GrpoTrainer` — GRPO, Dr.GRPO, DAPO 및 RLOO
그룹 상대 검증 가능 보상 강화학습(RLVR)은 프롬프트 $x$당 $K = \text{group\_size}$개의 롤아웃 $\{y_1, \dots, y_K\}$를 채점하고 `GrpoAdvantageKind`로 그룹 내 어드밴티지를 계산함으로써 메모리 집약적인 크리틱 네트워크를 완전히 제거합니다.

- **`StandardGrpo` (기본값)**: $A_i = \frac{r_i - \mu_g}{\sigma_g + \epsilon}$ ($\epsilon = 10^{-6}$). 프롬프트별 보상 스케일을 정규화하여 보상 크기에 무관한 학습을 수행합니다.
- **`DrGrpo`**: $A_i = r_i - \mu_g$ (`GrpoGroupNormalizer::dr_grpo()`). 쉬운·어려운 극단 프롬프트에 과도한 가중치를 주는 $1/\sigma_g$ 난이도 편향을 제거하고 긴 추론 체인의 길이 편향을 억제합니다.
- **`Rloo`**: $A_i = r_i - \frac{1}{K - 1}\sum_{j \neq i} r_j = \frac{K}{K - 1}(r_i - \mu_g)$ (`RlooEstimator`). 단일 샘플 베이스라인보다 분산이 낮은 비편향 leave-one-out REINFORCE 베이스라인입니다.
- **DAPO 레시피**: 비대칭 **Clip-Higher**(`clip_low = 0.2`, `clip_high = 0.28`)를 구성하고, KL을 비활성화하거나 줄이며(`kl_beta = 0.0`), `RolloutBackend`에서 분산이 0인 그룹($\sigma_g \approx 0$)을 필터링(동적 샘플링)하여 희귀 탐색 토큰이 조기 클리핑 없이 성장하도록 합니다.

Schulman KL(`KlEstimator::K1`, `K2`, 또는 비음수 저분산 `K3` $= e^{\log\pi_{\text{ref}} - \log\pi_\theta} - (\log\pi_{\text{ref}} - \log\pi_\theta) - 1$)이 결합된 토큰별 클립 대리 손실은 다음과 같습니다.

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{N}\sum_{t=1}^{N} \min\!\left(\rho_t A_t,\; \mathrm{clip}(\rho_t, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}) A_t\right) + \beta_{\text{KL}}\, \widehat{D}_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$$

여기서 $\rho_t = \exp(\mathrm{clamp}(\log\pi_\theta(a_t) - \log\pi_{\text{old}}(a_t), -20, 20))$입니다.

- **기본값 (`GrpoConfig`)**: `group_size=4`, `ppo_epochs=1`, `clip_low=0.2`, `clip_high=0.2`, `kl_beta=0.04`, `kl_estimator=KlEstimator::K3`, `advantage_kind=StandardGrpo`.
- **튜닝 팁**: 검증 가능한 수학/코드 태스크에서는 `group_size=8..16`으로 시작합니다. 추론 길이가 급격히 줄어들거나 조기 정체되면 `DrGrpo` + `clip_high=0.28` + `kl_beta=0.0..0.01`로 전환합니다.

#### 2. `PpoTrainer` — GAE 기반 토큰 수준 액터-크리틱 PPO
학습된 가치 헤드(`PolicyBackend::compute_values`)와 `GaeEstimator`($\delta_t = r_t + \gamma V(s_{t+1})(1 - d_t) - V(s_t)$, $A_t^{\text{GAE}} = \sum_{l \ge 0}(\gamma\lambda)^l \delta_{t+l}$)를 사용하여 조밀한 토큰 수준 신용 할당을 제공합니다.

- **기본값 (`PpoConfig`)**: `ppo_epochs=2`, `gamma=1.0`, `gae_lambda=0.95`, `clip_range=0.2`, `vf_coef=0.5`, `entropy_coef=0.01`, `kl_coef=0.05`, `kl_estimator=K3`.
- **튜닝 팁**: 에피소드형 LLM 응답에는 `gamma=1.0`을 사용합니다. 보상 스케일이 급격히 변하면 정책 학습률을 올리기 전에 10–20스텝 동안 크리틱(`vf_coef=0.5..1.0`)을 먼저 워밍업합니다.

#### 3. `DpoTrainer` — 통합 선호도 최적화 (DPO, IPO, cDPO, SimPO, KTO, ORPO)
단일 트레이너가 `PreferenceAlgorithm`과 `DpoLossKind`를 통해 여섯 가지 선호도 목적함수를 모두 구동합니다.

| 알고리즘 | 설정 변형 | 수학적 목적함수 | 참조 모델 필요? |
| :--- | :--- | :--- | :--- |
| **DPO** | `PreferenceAlgorithm::Dpo(DpoLossKind::Sigmoid)` | $-\log \sigma(\beta (\Delta_\theta - \Delta_{\text{ref}}))$ (단, $\Delta = \log\pi(y^+) - \log\pi(y^-)$) | 예 |
| **IPO** | `PreferenceAlgorithm::Dpo(DpoLossKind::Ipo)` | $\big((\Delta_\theta - \Delta_{\text{ref}}) - \frac{1}{2\beta}\big)^2$ (결정론적 쌍의 과적합 방지) | 예 |
| **cDPO** | `PreferenceAlgorithm::Dpo(DpoLossKind::Cdpo { label_smoothing })` | $(1-\varepsilon)(-\log\sigma(\beta h)) + \varepsilon(-\log\sigma(-\beta h))$ (잡음 라벨 대응) | 예 |
| **SimPO** | `PreferenceAlgorithm::Dpo(DpoLossKind::SimPo { gamma })` | $-\log\sigma\big(\beta(\frac{1}{|y^+|}\log\pi(y^+) - \frac{1}{|y^-|}\log\pi(y^-)) - \gamma\big)$ | **아니요** |
| **KTO** | `PreferenceAlgorithm::Kto { desirable_weight, undesirable_weight }` | **비쌍(unpaired)** 이진 피드백용 Kahneman-Tversky 전망 이론 손실(`step_kto`) | 예 |
| **ORPO** | `PreferenceAlgorithm::Orpo { lambda }` | $\mathcal{L}_{\text{SFT}}(y^+) - \lambda \log\sigma\big(\log\frac{\text{odds}_\theta(y^+)}{\text{odds}_\theta(y^-)}\big)$ | **아니요** |

- **기본값 (`DpoConfig`)**: `beta=0.1`, `algorithm=Dpo(Sigmoid)`, `length_normalize=false` (SimPO 및 ORPO에서는 `length_normalize=true` 설정).
- **튜닝 팁**: 잡음이 있는 인간 선호도 라벨에는 `IPO`나 `cDPO(0.1)`를 권장합니다. GPU 메모리에 참조 모델을 올릴 수 없다면 `SimPO`(`beta=2.0..2.5`, `gamma=0.5..1.5`, `length_normalize=true`)를 사용합니다.

#### 4. `SftTrainer` 및 5. `RewardTrainer`
- **`SftTrainer`**: `loss_mask=false`로 프롬프트 그래디언트를 0으로 마스킹하는 프롬프트 마스크 교차 엔트로피(`sft_masked_ce_loss`, `SftConfig { completion_only: true }`)를 계산하며 `sft/loss`와 `sft/perplexity`를 기록합니다.
- **`RewardTrainer`**: `RewardConfig { margin: 0.0 }` 기반 쌍별 Bradley-Terry 마진 순위 손실(`bradley_terry_reward_loss`), $\mathcal{L}_{\text{RM}} = -\log\sigma(r(y^+) - r(y^-) - m)$을 최적화하며 `rm/loss`와 `rm/accuracy`를 기록합니다.

---

### 계열 B — 온-폴리시 및 분포 매칭 증류 (`rl::trainers::distill` — 3개 트레이너)

#### 6. `OpdTrainer` — 온-폴리시 증류 (OPD / GKD / 하이브리드 OPD+RLVR)
표준 오프라인 증류는 학습·추론 분포 불일치(노출 편향, exposure bias)에 시달립니다. `OpdTrainer`는 **학생 모델에서 직접 롤아웃을 생성**하고 동결된 `TeacherPolicy`로 그 정확한 궤적을 채점한 뒤, 전체 어휘 로짓을 RPC로 전송하지 않고 샘플링된 스칼라 로그 확률만으로 토큰 수준 발산(`OpdDivergenceKind`)을 최소화합니다.

- **`ReverseKl` (기본값)**: 모드 추구(mode-seeking) K3 추정기 $e^{\ell_t - \ell_s} - (\ell_t - \ell_s) - 1$로, 학생 용량이 교사보다 작을 때 이상적입니다.
- **`ForwardKl`**: 모드 포괄(mode-covering) 중요도 가중 대리 손실 $\frac{1}{2} w_{\text{is}}(\ell_s - \ell_t)^2$ ($w_{\text{is}} = \mathrm{clamp}(e^{\ell_t - \ell_s}, 0.1, 10)$).
- **`GeneralizedJsd { beta }`**: 모드 포괄과 모드 추구를 혼합하는 대칭 혼합 발산 $D_{\text{JSD}_\beta}(\pi_t \,\|\, \pi_s)$.
- **`SkewKl { alpha }`**: $\pi_t \ll \pi_s$일 때 안정적인 그래디언트를 위해 혼합 분포 $\alpha \pi_s + (1-\alpha)\pi_t$에 대한 편향 역 KL을 계산합니다.
- **하이브리드 OPD + RLVR**: `with_reward_fn`을 부착하고 `rl_weight > 0.0`을 설정하면 클립 PPO 대리 손실 내부에서 토큰별 하이브리드 어드밴티지 $A_t = w_{\text{rl}} A_{\text{RL}} + w_{\text{opd}}(\ell_t - \ell_s)$를 구성합니다.
- **기본값 (`OpdConfig`)**: `group_size=2`, `divergence=ReverseKl`, `distill_weight=1.0`, `rl_weight=0.0`, `clip_range=0.2`.

#### 7. `DmdTrainer` — 분포 매칭 증류 (DMD / DMD2)
재노이징된 학생 분포 $p_{\text{fake},t}$를 실제 교사 분포 $p_{\text{real},t}$에 매칭하여 다단계 디퓨전 또는 플로우 교사 모델을 **1스텝 또는 4스텝 생성기**로 증류합니다.

$$\nabla_\theta \mathcal{L}_{\text{DMD}} = \mathbb{E}_{z, t}\!\left[\frac{s_{\text{fake}}(x_t, t) - s_{\text{real}}(x_t, t)}{\mathrm{mean}(|x_{\text{fake}} - s_{\text{real}}|)}\, \frac{\partial x_{\text{fake}}}{\partial \theta}\right]$$

`DmdTrainer`는 **이중 시간 척도 루프**를 실행합니다. 생성기 업데이트 1회당 온라인 `ScoreCriticBackend`(가짜 스코어 네트워크)를 `fake_score_steps_per_gen_step`회 업데이트하여 크리틱 지연을 방지합니다.
- **기본값 (`DmdConfig`)**: `fake_score_lr=1e-4`, `fake_score_steps_per_gen_step=2`(순수 DMD2에서는 `3..5` 사용), `normalize_dmd_grad=true`, `gan_weight=0.0`(DMD2 GAN 판별기 헤드 사용 시 `real_sample`과 함께 `> 0` 설정), `regression_anchor_weight=0.0`(원본 DMD에서는 `ode_anchor`와 함께 활성화).

#### 8. `ScmTrainer` — 연속 시간 일관성 모델 (`sCM` / TrigFlow)
$\theta = \frac{\pi}{2} t$인 **TrigFlow 구면 보간** $x_t = \cos(\theta) x_0 + \sin(\theta)\epsilon$을 사용하여 노이즈 상태를 1–2스텝 만에 깨끗한 잠재 표현으로 매핑하며, 선형 탄젠트 워밍업으로 스케일링된 Pseudo-Huber 손실 $\sqrt{\|\Delta\|_2^2 + c^2} - c$ 하에서 자기 일관성 $G_\theta(x_{t_{\text{hi}}}, c, t_{\text{hi}}) \approx \mathrm{sg}(G_\theta(x_{t_{\text{lo}}}, c, t_{\text{lo}}))$(및 $t_{\text{lo}} \le 10^{-4}$일 때 정확한 경계 $x_0$)을 강제합니다.
- **기본값 (`ScmConfig`)**: `huber_c=0.05`, `tangent_warmup_steps=10`.

---

### 계열 C — 이미지 및 비디오 디퓨전 / 플로우 RL (`rl::trainers::diffusion` — 3개 트레이너)

#### 9. `FlowGrpoTrainer` — Flow-GRPO, DDPO 및 DanceGRPO
역방향 SDE/ODE 디노이징 궤적을 5D `[B, T, C, H, W]` 잠재 텐서(`T == 1` 이미지, `T > 1` 비디오) 위의 MDP로 취급합니다. 각 디노이징 전이 $x_{t_k} \to x_{t_{k-1}}$은 해석적 가우시안 SDE 로그 확률 $\log p_\theta(x_{t_{k-1}} \mid x_{t_k}, c)$를 기여하며, 그룹 상대 어드밴티지(`StandardGrpo`, `DrGrpo` 또는 `Rloo`)와 스텝별 클립 대리 손실 + K3 KL(`ddpo_flow_grpo_loss`)로 학습합니다.
- **기본값 (`FlowGrpoConfig`)**: `group_size=4`, `ppo_epochs=1`, `clip_low=0.1`, `clip_high=0.1`, `kl_beta=0.02`, `kl_estimator=K3`, `video_early_step_boost=1.0`(전역 움직임이 형성되는 초기 디노이징 스텝을 강조하려면 비디오 궤적에서 `1.2..1.5`로 상향).

#### 10. `DiffusionDpoTrainer` — Diffusion-DPO / Flow-DPO
동결된 참조 모델 대비 디노이징 MSE/속도 오차 마진으로 승리/패배 생성 쌍을 직접 최적화합니다: $\mathcal{L} = -\log\sigma\big(-\beta [(\|e_\theta^+\|^2 - \|e_{\text{ref}}^+\|^2) - (\|e_\theta^-\|^2 - \|e_{\text{ref}}^-\|^2)]\big)$.
- **기본값 (`DiffusionDpoConfig`)**: `beta=100.0` (원시 픽셀/잠재 디퓨전 MSE에서는 `500..5000`, 단위 정규화 정류 플로우 속도 타깃에서는 `1.0..10.0`으로 튜닝).

#### 11. `ReflTrainer` — ReFL 및 DRaFT-K 미분 가능 보상 역전파
보상 모델이 미분 가능한 경우(예: PickScore, HPSv2, 미분 가능 물리), `ReflTrainer`는 분산이 큰 정책 그래디언트 추정기를 건너뛰고 마지막 `trunc_backprop_steps`개 디노이징 스텝(`DRaFT-K`)을 통해 $-\text{reward\_scale} \cdot \nabla_x R(x_0)$를 직접 역전파하며, 사전학습 속도 예측에 대한 앵커 MSE 항(`anchor_weight`)으로 안정화합니다.
- **기본값 (`ReflConfig`)**: `reward_scale=1.0`, `anchor_weight=0.1`, `trunc_backprop_steps=1`.

---

### 계열 D — 비디오 네이티브 RL 및 자기회귀 비디오 증류 (`rl::trainers::video` — 2개 트레이너)

#### 12. `VideoGrpoTrainer` — 시공간 인과 청크 GRPO
외부 심미성/정렬 보상에 내장 물리적 시간 정규화(`video_temporal_consistency_loss`)를 결합하여 장시간 인과 비디오 생성기로 그룹 상대 RL을 확장합니다.

$$r_{\text{eff}} = r_{\text{raw}} - w_{\text{smooth}} \frac{1}{T-1}\sum_t \|f_{t+1} - f_t\|_2^2 - w_{\text{flicker}} \frac{1}{T-2}\sum_t \|f_{t+2} - 2 f_{t+1} + f_t\|_2^2$$

또한 초기 인과 청크의 그래디언트에 `early_chunk_weight`를 곱하여 장면 레이아웃과 전역 궤적이 먼저 안정적으로 고정되도록 합니다.
- **기본값 (`VideoGrpoConfig`)**: `group_size=4`, `ppo_epochs=1`, `clip_low=0.1`, `clip_high=0.1`, `kl_beta=0.02`, `temporal_smoothness_penalty=0.1`, `flicker_penalty=0.2`, `early_chunk_weight=1.25`.

#### 13. `SelfForcingVideoTrainer` — CausVid / Self-Forcing 증류
스트리밍 자기회귀 비디오 모델의 교사 강제(teacher-forcing) 노출 편향을 제거합니다. 청크 $k$는 정답 프레임이 아니라 **학생 자신이 KV 캐시에 생성해 둔 이전 청크들에 조건부로** 디노이징되며, 청크별 독립 Diffusion Forcing 타임스텝(`SelfForcingVideoItem`), 동결 양방향 교사 대비 DMD2 스코어 매칭, 청크 경계 이음매 연속성 정규화(`boundary_continuity_weight`), 그리고 분 단위 장편 비디오를 위한 선택적 그래디언트 지평 절단(`grad_horizon_chunks`)을 결합합니다.
- **기본값 (`SelfForcingConfig`)**: `fake_score_lr=1e-4`, `fake_score_steps_per_gen_step=2`, `normalize_dmd_grad=true`, `boundary_continuity_weight=0.1`, `grad_horizon_chunks=None`.

---

### 계열 E — 오디오 언어 모델 / 음성 코덱-LM RL (`rl::trainers::audio_lm` — 3개 트레이너)

전이중(Full-duplex) Speech-to-Speech / Codec-LM은 인터리빙된 **텍스트 전사 채널**과 **$Q$개의 계층적 잔차 벡터 양자화(RVQ) 음향 코드북**(코드북 0의 거친 의미 토큰 → 코드북 $1 \dots Q-1$의 미세 음색/운율)을 함께 방출합니다.

#### 14. `AudioLmGrpoTrainer` — 다중 코드북 RVQ GRPO
검증 가능한 음성 보상(ASR WER, 화자 코사인 유사도, MOS)과 텍스트 토큰당 음향 프레임 비율이 `[min_frames_per_tok, max_frames_per_tok]` 범위를 벗어날 때 페널티를 주는 전이중 발화 속도 정렬 페널티(`audio_text_alignment_loss`)를 결합해 코드북 가중 클립 정책 그래디언트(`rvq_multi_codebook_grpo_loss`)를 계산합니다.
- **기본값 (`AudioLmGrpoConfig`)**: `group_size=4`, `clip_low=0.2`, `clip_high=0.2`, `kl_beta=0.04`, `text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `alignment_penalty_weight=0.05`, `min_frames_per_tok=1.0`, `max_frames_per_tok=8.0`.

#### 15. `AudioLmDpoTrainer` — 다중 코드북 RVQ DPO
긴 발화가 선호도 마진을 왜곡하지 않도록 길이 정규화를 기본 활성화한 상태에서 계층적 텍스트 + RVQ 코드북 로그 확률 전체에 `DpoLossKind`(`Sigmoid`, `Ipo`, `Cdpo`, `SimPo`)를 적용합니다.
- **기본값 (`AudioLmDpoConfig`)**: `beta=0.1`, `loss_kind=Sigmoid`, `text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `length_normalize=true`.

#### 16. `AudioLmOpdTrainer` — Speech-to-Speech 및 크로스 모달 오디오 OPD
두 가지 `AudioLmOpdMode` 설정을 지원합니다.
- **`SpeechToSpeech` (기본값)**: 전체 오디오-LM 교사가 텍스트 + RVQ 로그 확률을 제공합니다.
- **`TextTeacherToAudioStudent`**: 크로스 모달 증류입니다! 강력한 **텍스트 전용 LLM 교사**가 학생의 전사 채널을 지도하는 동안, 동결된 음향 `ReferencePolicy`가 학생의 RVQ 코드북을 고정(`acoustic_anchor_weight=0.2`)하여 추론 능력이 향상되는 동안 음성 품질이 결코 저하되지 않도록 보장합니다.
- **기본값 (`AudioLmOpdConfig`)**: `group_size=2`, `mode=SpeechToSpeech`, `divergence=ReverseKl`, `text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `acoustic_anchor_weight=0.2`.

---

### 계열 F — 고전 제어 및 로보틱스 RL (`rl::trainers::control` — 3개 트레이너)

#### 17. `EnvPpoTrainer` — 벡터화 온-폴리시 제어 PPO
자동 에피소드 리셋을 지원하는 `num_envs`개의 병렬 인스턴스(`SyncVecEnv`)를 `rollout_steps`만큼 진행하고, GAE($\gamma, \lambda$)를 계산한 뒤 `ControlActorCritic`을 통해 `ppo_epochs`회 클립 정책 + 가치 + 엔트로피 업데이트를 실행합니다.
- **기본값 (`EnvPpoConfig`)**: `rollout_steps=32`, `ppo_epochs=4`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, `vf_coef=0.5`, `entropy_coef=0.01`.

#### 18. `SacTrainer` — Soft Actor-Critic (연속 제어)
트윈 Q-크리틱($y = r + \gamma(1-d)(\min(Q'_1, Q'_2) - \alpha \log\pi(a'|s'))$), 소프트 Polyak 타깃 업데이트($\theta' \leftarrow \tau\theta + (1-\tau)\theta'$), 균등 또는 우선순위 경험 리플레이(`ReplayBuffer`), 그리고 $J(\alpha) = \mathbb{E}[-\alpha(\log\pi(a|s) + \mathcal{H}_{\text{target}})]$를 최소화하는 자동 엔트로피 온도 튜닝을 갖춘 오프-폴리시 최대 엔트로피 RL입니다.
- **기본값 (`SacConfig`)**: `gamma=0.99`, `tau=0.005`, `batch_size=32`, `learning_starts=32`, `initial_alpha=0.2`, `auto_alpha=true`, `target_entropy=-1.0`(경험 법칙: $-\dim(\mathcal{A})$), `alpha_lr=3e-4`.

#### 19. `DqnTrainer` — Double-DQN (이산 제어)
행동 선택($a^* = \arg\max_a Q_\theta(s', a)$)과 가치 평가($Q_{\theta'}(s', a^*)$)를 분리하여 Q-값 과대추정을 제거하며, 선형 $\epsilon$-탐욕 어닐링과 주기적 또는 Polyak 타깃 동기화를 결합해 Huber 손실(`double_dqn_huber_loss`)을 최적화합니다.
- **기본값 (`DqnConfig`)**: `gamma=0.99`, `batch_size=32`, `learning_starts=32`, `target_update_every=10`, `target_tau=1.0`, `huber_delta=1.0`, `eps_start=1.0`, `eps_end=0.05`, `eps_decay_steps=500`.

---

### 계열 G — 모델 기반 월드 모델 RL (`rl::trainers::world` — 1개 트레이너)

#### 20. `DreamerTrainer` — DreamerV3 / Dyna 잠재 상상(Latent Imagination)
실제 `Env` 전이로부터 컴팩트한 잠재 동역학 월드 모델(RSSM)을 학습한 뒤(자유 비트 $\max(b_{\text{free}}, D_{\text{KL}}(q \,\|\, p))$가 포함된 `world_dynamics_kl_loss` + 복원·보상·지속 헤드), `dreamer_lambda_returns`를 사용하여 길이 `imagination_horizon`의 **순수 상상 잠재 롤아웃 내부에서만** 액터-크리틱을 학습합니다.

$$R_t^\lambda = r_t + \gamma c_t \Big((1-\lambda) V_{t+1} + \lambda R_{t+1}^\lambda\Big)$$

SynOP 내장의 스케일 불변 `symlog(x) = \mathrm{sign}(x)\ln(|x| + 1)` 및 `symexp(x) = \mathrm{sign}(x)(\exp(|x|) - 1)` 투-핫(two-hot) 가치 헤드와 결합하면 $10^{-3}$부터 $10^{6}$까지 폭넓은 보상 스케일에서도 단일 하이퍼파라미터 프리셋으로 동작합니다.
- **기본값 (`DreamerConfig`)**: `world_model_lr=3e-4`, `batch_size=16`, `learning_starts=16`, `imagination_horizon=8`, `gamma=0.99`, `lambda=0.95`.

---

## 3. 의사결정 매트릭스: 어떤 트레이너를 선택해야 할까요?

| 시나리오 / 모달리티 | 권장 트레이너 | 주요 이유 및 우선 튜닝 항목 |
| :--- | :--- | :--- |
| 검증 가능한 통과/실패 보상이 있는 LLM 수학·코드·도구 사용 | `GrpoTrainer` (`DrGrpo` + Clip-Higher) | 크리틱 불필요, 메모리 효율적; `group_size=8..16`, `clip_high=0.28`, `kl_beta=0.0..0.01` 설정 |
| 학습된 신경망 보상 모델과 조밀한 신용 할당이 필요한 LLM RLHF | `PpoTrainer` | 가치 헤드 + GAE가 연속 RM 점수의 분산을 감소; `gamma=1.0`, `kl_coef=0.05` |
| 오프라인 인간 선호도 쌍 (고메모리 vs 저메모리) | `DpoTrainer` (`IPO` / `SimPO`) | `IPO`는 잡음 쌍 과적합에 강함; `SimPO`(`length_normalize=true`)는 참조 모델 제거 |
| 프로덕션 환경의 비쌍 좋아요/싫어요 로그 | `DpoTrainer` (`Kto`, `step_kto`) | 동일 프롬프트에 대한 `(chosen, rejected)` 쌍이 불필요 |
| 70B 추론 교사를 7B 학생으로 증류 | `OpdTrainer` (`ReverseKl` 또는 `JSD`) | 온-폴리시 학생 롤아웃으로 노출 편향 방지; 하이브리드 OPD+RLVR은 `rl_weight > 0` 추가 |
| 50스텝 DiT/플로우 모델을 1–4스텝으로 압축 | `DmdTrainer` 또는 `ScmTrainer` | `DmdTrainer`(DMD2)는 가장 선명한 1–4스텝 품질; `ScmTrainer`는 가짜 스코어 크리틱 불필요 |
| 미분 불가능한 보상으로 이미지/비디오 플로우 모델 정렬 | `FlowGrpoTrainer` / `VideoGrpoTrainer` | 그룹 SDE 로그 확률 RL; 깜빡임·시간적 매끄러움이 중요하면 `VideoGrpoTrainer` 선택 |
| 미분 가능한 심미성/물리 보상으로 디퓨전 정렬 | `ReflTrainer` | 직접 $\nabla_x R(x)$ 역전파로 정책 그래디언트 대비 5–10배 빠른 수렴 (`trunc_backprop_steps=1..4`) |
| 드리프트 없는 실시간 스트리밍 인과 비디오 생성 | `SelfForcingVideoTrainer` | 학생이 자신의 KV 캐시 청크 위에서 학습; 장편 비디오는 `grad_horizon_chunks` 설정 |
| WER/화자 보상이 있거나 텍스트-LLM 증류가 필요한 음성 코덱-LM | `AudioLmGrpoTrainer` / `AudioLmOpdTrainer` | `codebook_weights` 및 `TextTeacherToAudioStudent`로 음향 RVQ 충실도 보존 |
| 고속 병렬 물리 시뮬레이션 (Gymnasium, IsaacLab, Unity, UE5) | `EnvPpoTrainer` (온-폴리시) / `SacTrainer` (샘플 효율) | `EnvPpoTrainer`는 1000+ 환경으로 확장; 비용이 큰 연속 로보틱스는 `SacTrainer`가 유리 |
| 극한의 샘플 효율성이 필요한 실세계/저속 시뮬레이션 로보틱스 | `DreamerTrainer` | 잠재 월드 모델을 학습하고 상상 공간에서 액터-크리틱 학습 (`imagination_horizon=8..15`) |

---

## 4. 라이브 폴리글롯 콜백 브리지 아키텍처 (6개 언어 전체)

20개 트레이너는 모두 호스트 언어로 작성된 콜백에 의해 구동되는 **실제 Rust 학습 스텝**을 실행합니다. 각 브리지는 엄격한 메모리 안전성, 수명 고정, 경계 간 오류 변환을 강제합니다.

1. **Rust (네이티브)**: 제로 오버헤드 `Arc<dyn Trait>`(`Send + Sync`). 트레이트는 `synop-framework::rl::spi`에 직접 정의되어 있습니다.
2. **Python (`PyO3` — `src/python/rl_trainers.rs`)**: 호스트 콜러블을 Rust SPI 어댑터 내부에 `Py<PyAny>`로 저장합니다. 각 콜백 호출은 `Python::with_gil`로 GIL을 획득하고 Python 메서드/람다를 호출하며 출력 형상을 검증하고, 발생한 `PyErr`(`ValueError`, `TypeError`, `RuntimeError`)를 `FrameworkError::ExternalServiceError`로 변환했다가 반환 시 원래 Python 예외 클래스로 복원합니다.
3. **TypeScript (Node-API v9 — `crates/synop-node/src/rl_trainers.rs`)**: `owner_thread: ThreadId`가 기록된 `napi_create_reference` 기반 `JsCallback`으로 `JsFunction` 핸들을 래핑합니다. 모든 트레이너 `step()`은 라이브 `napi_env`를 스레드 로컬 스토리지에 바인딩하는 RAII `EnvScope`에 진입해 JS 예외를 깔끔하게 보관하며, `using trainer = new GrpoTrainer(...)`(`Symbol.dispose`)를 통한 결정론적 자원 해제를 지원합니다.
4. **C99 / C++20 / UE5 (`crates/synop-ffi/src/rl_trainers.rs`, `cpp/include/synop/rl_trainers.hpp`)**: `void* user_data`와 선택적 `SynopRlDropFn` 소멸자가 쌍을 이루는 타입 지정 `extern "C"` 함수 포인터를 노출합니다. 모든 FFI 진입점은 `PanicFirewall`로 감싸져 C ABI 경계 언와인딩이 전혀 발생하지 않으며, C++20 헤더는 `synop::Expected<T>`를 반환해 Unreal Engine 5처럼 `-fno-exceptions`로 컴파일되는 엔진도 C++ 예외 없이 오류를 처리합니다.
5. **C# / Unity IL2CPP (`csharp/src/SynOP/Rl/Rl.cs`, `RlTrainers.cs`)**: IL2CPP AOT는 인스턴스 클로저에 대한 런타임 JIT 델리게이트 마샬링을 금지하므로, SynOP은 `IntPtr userData`로 전달되는 `GCHandle.Alloc(bundle)`을 할당하고 `[UnmanagedFunctionPointer(CallingConvention.Cdecl)]`과 `[AOT.MonoPInvokeCallback(typeof(...))]`가 부착된 `static` 메서드로 모든 네이티브 콜백을 라우팅한 뒤, 네이티브 `Drop` 트램펄린에서 `GCHandle`을 결정론적으로 해제합니다.
6. **Java 23 Panama FFM 및 Android JNI (`jvm/synop-java`, `jvm/synop-jni/native/synop_jni.c`)**:
   - **데스크톱/서버 Java 23**: 트레이너 소유의 `Arena.ofShared()` 내부에서 `Linker.nativeLinker().upcallStub(...)`으로 네이티브 업콜 함수 포인터를 할당하며, `AutoCloseable.close()`에서 `synop_rl_*_trainer_free`가 완료된 *이후에만* 아레나를 닫습니다.
   - **Android JNI (`SyncVecEnv`)**: `JavaVM*`을 캐싱하고 Kotlin/Java `SynopEnvCallback` 객체를 `(*env)->NewGlobalRef(env, callback)`로 고정하며, 모든 `onReset`/`onStep` 업콜 직후 `(*env)->ExceptionCheck(env)`를 확인하고 `rlSyncVecEnvFree`에서 `DeleteGlobalRef`를 호출합니다.

### 구체적인 다중 언어 콜백 예제

#### Python (`synop.rl.GrpoTrainer`)
```python
from synop import rl

class MyPolicy:
    def __init__(self) -> None:
        self.bias, self.gen = -0.3, 0
    def compute_log_probs(self, samples):
        return [[self.bias - 0.05 * ((t % 5) + 1) for t in s["response_ids"]] for s in samples]
    def apply_step(self, samples, grad_signals, learning_rate, max_grad_norm=None):
        flat = [g for row in grad_signals for g in row]
        gn = sum(g * g for g in flat) ** 0.5
        self.bias -= learning_rate * (sum(flat) / max(len(flat), 1))
        self.gen += 1
        return gn
    def weight_generation(self) -> int: return self.gen
    def snapshot_params(self): return {"bias": [self.bias]}

policy = MyPolicy()
trainer = rl.GrpoTrainer(
    policy, rollout_backend,
    reward_fn=lambda samples: [1.0 if sum(s["response_ids"]) % 2 == 0 else 0.0 for s in samples],
    use_cached_ref=True, group_size=4, clip_low=0.2, clip_high=0.28, kl_beta=0.01,
    advantage_kind="dr_grpo", learning_rate=1e-4,
)
summary = trainer.step([{"prompt_id": 1, "token_ids": [1, 2, 3]}])
print(summary["step"], summary["metrics"]["grpo/reward_mean"])
```

#### TypeScript (Node-API v9 + `using` 명시적 자원 관리)
```ts
import { GrpoTrainer } from "@synop/core";

let theta = -0.8;
using trainer = new GrpoTrainer(
  {
    generate: (prompt, idx) => ({
      promptIds: prompt.tokenIds ?? [1, 2],
      responseIds: [10 + idx, 11 + idx, 12 + idx],
      oldLogProbs: [theta, theta - 0.02, theta - 0.04],
      refLogProbs: [-0.9, -0.85, -0.8],
    }),
    score: (sample) => (sample.responseIds[0] ?? 10) * 0.25,
    computeLogProbs: (sample) => sample.responseIds.map((_, i) => theta - 0.02 * i),
    applyStep: (_samples, grads, lr) => {
      const gn = Math.hypot(...grads.flatMap((g) => Array.from(g)));
      theta -= lr * gn * 0.1;
      return gn;
    },
  },
  { groupSize: 4, ppoEpochs: 2, klBeta: 0.04, klKind: "k3", useCachedRef: true },
);
const s1 = trainer.step([{ promptId: 1, tokenIds: [1, 2, 3] }]);
```

#### C++20 (`-fno-exceptions` + `void* user_data` 트램펄린)
```cpp
#include "synop/rl_trainers.hpp"

auto cfg = synop::rl::default_env_ppo_config();
cfg.num_envs = 4; cfg.obs_dim = 8; cfg.action_dim = 2; cfg.rollout_steps = 32;
// EnvPpoTrainer binds C++ lambdas via static noexcept trampolines + void* user_data,
// returning synop::Expected<EnvPpoTrainer> with zero C++ exceptions across the C99 ABI.
```

#### C# / Unity IL2CPP (`[MonoPInvokeCallback]` + `GCHandle`)
```csharp
// Inside SynOP.Rl: managed callbacks are pinned via GCHandle and dispatched through AOT-safe static stubs.
[AOT.MonoPInvokeCallback(typeof(SynopRlRewardSampleFn))]
private static SynopStatus RewardTrampoline(
    ref SynopRlSampleViewNative sample, IntPtr userData, out float outScore)
{
    var cb = (Func<RlSampleView, float>)GCHandle.FromIntPtr(userData).Target!;
    outScore = cb(RlSampleView.FromNative(ref sample));
    return SynopStatus.Ok;
}
```

#### Java 23 Panama FFM (`Arena.ofShared` + `Linker.upcallStub`) 및 Android JNI (`SyncVecEnv`)
```java
// Java 23 Panama FFM: GrpoTrainer pins all Linker.upcallStub pointers in an Arena.ofShared()
// freed deterministically after synop_rl_grpo_trainer_free inside try-with-resources.
try (GrpoTrainer trainer = GrpoTrainer.create(
        cfg, policyLogProbsFn, policyApplyStepFn, rolloutFn, rewardFn, refLogProbsFn, null).unwrap()) {
    RlStepSummary s = trainer.step(List.of(new RolloutPrompt(1L, new int[]{1, 2, 3}))).unwrap();
}

// Android JNI: JavaVM caches a NewGlobalRef(callback) for zero-overhead vectorized stepping.
long[] outHandle = new long[1];
int st = SynopJniBridge.rlSyncVecEnvCreate(numEnvs, obsDim, actionDim, envCallback, outHandle);
```

---

## 5. RL 수치 안정성 및 디버깅 플레이북

RL은 지도 학습보다 훨씬 자주 조용히 실패합니다. 단 하나의 양수 로그 확률, 클리핑되지 않은 중요도 비율, 또는 분산이 0인 GRPO 그룹만으로도 손실이 `NaN`에 도달하기 전에 10,000 GPU-시간의 학습이 망가질 수 있습니다. SynOP은 **3계층 방어**를 강제합니다.

1. **도메인 타입 입력 및 `NumericFirewall`**:
   - 경계에서 `LogProbF32::try_new(v)`(`v <= 0.0 && v.is_finite()`)로 정책 로그 확률을 검증합니다. 양수 로그 확률은 깨진 log-softmax나 정밀도 오버플로를 즉시 알려줍니다.
   - 모든 손실 커널은 입력, 출력, `MetricMap` 스칼라에 `ensure_finite_f32`/`ensure_finite_f64`를 실행하고 지수 연산 전에 중요도 샘플링 로그 비율을 `[-20.0, 20.0]`으로 클램핑합니다.
2. **추가 패스 제로 `VerifiedGrads` 아핀 토큰**:
   - 옵티마이저 스텝 전에 `VerifiedGrads::clip_and_verify(&ctx, &mut grads, max_norm)`(단일 융합 패스로 `NaN`/`Inf` 검사 + 전역 $L_2$ 노름 계산 + 클리핑 수행)을 호출합니다. 오직 유효한 `VerifiedGrads` 증거 토큰만 `Optimizer::step_verified`에 전달할 수 있으므로, 미검증 파라미터 오염은 컴파일 타임에 표현 자체가 불가능합니다.
3. **실시간 `DiagnosticsCallback`**:
   - 임의의 레이어 6 트레이너에 `DiagnosticsCallback::new(DiagnosticsCallbackConfig { every_n_steps: 1, spike_z_threshold: 4.5, stop_on_critical: true, ..Default::default() })`를 부착합니다. `loss`와 `grad_norm`에 대해 4차 `OnlineWelfordState`를 유지하며 비유한 메트릭을 즉시 탐지하고, 최신 체크포인트가 오염되기 전에 선택적으로 학습을 중단(`CallbackAction::StopTraining`)할 수 있습니다.

#### 3계층 안전망 통합 예제 (Rust)
```rust
use std::sync::Arc;
use synop_autograd::{Optimizer, VerifiedGrads};
use synop_dtype::{LogProbF32, PositiveF32};
use synop_framework::{
    DiagnosticsCallback, DiagnosticsCallbackConfig,
    rl::{CompositeReward, GrpoAdvantageKind, GrpoConfig, GrpoTrainer, KlEstimator},
};

// 1. Guard policy log-probs at the model boundary (rejects positive or NaN/Inf log-probs).
let lp = LogProbF32::try_new(-0.42)?;
let _raw: f32 = lp.get();

// 2. Inside your PolicyBackend::apply_step, issue a compile-time VerifiedGrads witness:
let max_norm = PositiveF32::try_new(1.0)?;
let verified = VerifiedGrads::clip_and_verify(&ctx, &mut grads, max_norm)?;
optimizer.step_verified(&mut params, verified)?;

// 3. Compose verifiable + style rewards and wire DiagnosticsCallback onto GrpoTrainer:
let mut reward = CompositeReward::new();
reward.add(1.0, accuracy_verifier)?.add(0.1, format_verifier)?;

let diag_cb = DiagnosticsCallback::new(DiagnosticsCallbackConfig {
    model_name: "qwen_math_grpo".into(),
    every_n_steps: 1,
    max_history: 256,
    spike_z_threshold: 4.5,
    stop_on_critical: true,
});

let mut trainer = GrpoTrainer::new(
    GrpoConfig {
        group_size: 8,
        clip_low: 0.2,
        clip_high: 0.28, // DAPO Clip-Higher
        kl_beta: 0.01,
        kl_estimator: KlEstimator::K3,
        advantage_kind: GrpoAdvantageKind::DrGrpo,
        ..GrpoConfig::default()
    },
    policy,
    rollout_backend,
    Arc::new(reward),
)?
.with_ref_policy(ref_policy)
.with_weight_sync(weight_sync_port)
.with_callback(diag_cb.clone());

// Export live HTML / JSON telemetry after any step:
if let Some(html) = diag_cb.export_latest_html() {
    std::fs::write("grpo_diagnostics.html", html)?;
}
```

### 흔한 RL 실패 양상 및 즉각적인 처방

| 실패 양상 | 징후 메트릭 | 근본 원인 | SynOP에서의 구체적 해결책 |
| :--- | :--- | :--- | :--- |
| **보상 해킹 (Reward Hacking)** | `reward_mean`은 치솟는데 평가 정확도는 붕괴, `approx_kl > 0.2` | 정책이 프록시 보상의 허점을 악용하거나 기본 모델에서 너무 멀리 이탈 | `KlEstimator::K3`로 `kl_beta` 상향(`0.02 -> 0.08`), `CompositeReward`로 검증 가능 규칙 + RM 결합, 샘플 감사 |
| **KL 폭발** | `kl_loss` 지수적 급등, `clip_fraction > 0.3`, `grad_norm` Welford z-score `> 4.5` | 학습률 과다, 오래된 롤아웃(`weight_sync_every` 과다), 또는 오프-폴리시 `ppo_epochs` 과다 | LR 3배 감소, `ppo_epochs`를 `1`로 축소, 매 스텝 가중치 동기화(`weight_sync_every=1`), `stop_on_critical=true` 활성화 |
| **분산 0 GRPO 그룹** | `grpo/loss ≈ 0`, `grad_norm ≈ 0`, `reward_mean`이 `0.0` 또는 `1.0`에 고착 | 프롬프트 그룹 내 $K$개 롤아웃이 모두 동일 점수를 받아 모든 토큰의 $A_i = 0$ | `group_size` 확대(`4 -> 16`), 롤아웃 온도 상향(`0.7 -> 1.0`), 퇴화 그룹을 재샘플링하는 DAPO 동적 샘플링 구현 |
| **엔트로피 붕괴** | `entropy_bonus`가 `0`으로 추락, 생성 결과가 반복 템플릿으로 고정 | `clip_high`가 저확률 탐색 토큰을 억제하거나 공격적인 `ppo_epochs`에서 `entropy_coef = 0` | DAPO Clip-Higher(`clip_low=0.2, clip_high=0.28`) 활성화, `DrGrpo` 전환, `entropy_coef=0.01`(PPO/EnvPPO) 또는 `auto_alpha=true`(SAC) 적용 |
| **길이 / 난이도 편향** | 오답에서 응답이 `max_tokens`까지 부풀거나 극단적으로 짧아짐 | 표준 GRPO의 $1/\sigma_g$가 극단 그룹에 과가중, 비정규화 DPO가 긴/짧은 시퀀스 편향 | `GrpoAdvantageKind::StandardGrpo -> DrGrpo` 전환, `DpoConfig` / `AudioLmDpoConfig`에서 `length_normalize=true` 설정 |
| **크리틱 / 가짜 스코어 지연** | `ppo/value_loss` 상승, `dmd/loss` 진동 또는 흐릿한 생성 아티팩트 | 가치 헤드 또는 DMD2 가짜 스코어 크리틱이 빠르게 변하는 정책/생성기를 따라가지 못함 | `DmdConfig`/`SelfForcingConfig`에서 `fake_score_steps_per_gen_step`(`2 -> 4`)과 `fake_score_lr` 상향, `PpoConfig`에서 `vf_coef` 상향 |

세부 FFI ABI 레이아웃, 게임 엔진 스레딩, 모바일 패키징은 [08 — 폴리글롯 상호운용성 및 게임·모바일 엔진](08-polyglot-interop-and-engines.md)을 참고하십시오. 레이어별 심층 야코비안, 그래디언트, 노름 포렌식은 [06 — 심층 진단 스위트](06-deep-diagnostics-suite.md)로 이어서 살펴보십시오.
