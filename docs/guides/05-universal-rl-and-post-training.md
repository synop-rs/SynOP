# 05 — Universal RL & Post-Training (`synop-framework::rl`)

Layer 6 (`synop-framework::rl`) unifies **LLM post-training & RLVR, on-policy & distribution-matching distillation, image/video diffusion & flow RL, video-native autoregressive RL, multi-codebook audio-LM RL, classic control/robotics RL, and model-based world-model RL** into **7 trainer families and 20 live, callback-bridged trainers** with 100% parity across all **6 languages** (Rust, Python, TypeScript, C99/C++20/UE5, C#/Unity IL2CPP, and Java 23 Panama FFM / Android JNI).

---

## 1. Architectural Overview: Why Decoupled SPI Callbacks Work Everywhere

Most RL frameworks tightly couple their loss math to a single model runtime, rollout engine, or simulator. The moment you move from text LLMs to rectified-flow video models, multi-codebook speech codecs, or a Unity/UE5 physics loop, you end up rewriting the entire training stack.

SynOP splits Layer 6 cleanly across a narrow **Service Provider Interface (`crates/synop-framework/src/rl/spi.rs`)**:

```mermaid
flowchart LR
    subgraph Host["Host Runtime (Rust / Python / TS / C++ / C# / Java)"]
        RB["RolloutBackend / Env / VecEnv"]
        PB["PolicyBackend / GeneratorBackend / WorldModelBackend"]
        RF["RewardFn / CompositeReward / DifferentiableReward"]
        RP["ReferencePolicy / TeacherPolicy / ScoreCriticBackend"]
        WS["WeightSyncPort"]
    end

    subgraph Core["SynOP Layer 6 Rust Core (NumericFirewall + Loss Kernels)"]
        ADV["Advantage Estimators<br/>GRPO / Dr.GRPO / RLOO / GAE / Lambda-Returns"]
        LOSS["Pure-Functional Loss Kernels<br/>Clipped Surrogate / DPO-Family / OPD / DMD2 / sCM / SAC / DDQN"]
        CB["CallbackChain<br/>DiagnosticsCallback / CheckpointPort"]
    end

    RB -->|"RolloutSample / EnvStep"| Core
    RF -->|"RewardOutcome"| ADV
    PB -->|"log_probs / values / latents"| LOSS
    RP -->|"ref_log_probs / teacher / real_score"| LOSS
    LOSS -->|"Verified grad signals"| PB
    PB -->|"snapshot_params"| WS
    Core --> CB
```

Every trainer owns the **orchestration, advantage normalization, numerical guardrails (`NumericFirewall`), KL/preference/distillation mathematics, metric aggregation, and lifecycle callbacks**, while delegating model-specific forward/backward and environment stepping to pluggable traits:

| SPI Trait | Responsibility | Typical Production Implementation |
| :--- | :--- | :--- |
| `PolicyBackend` | `compute_log_probs`, `compute_values`, `apply_step`, `weight_generation`, `snapshot_params` | SynOP native model, PyTorch/FSDP bridge, LoRA adapter |
| `RolloutBackend` | `generate(prompts, group_size) -> Vec<RolloutSample>` | `synop-serve`, remote vLLM/SGLang cluster, diffusion/flow sampler |
| `RewardFn` / `CompositeReward` | `score(samples) -> Vec<RewardOutcome>` (weighted composition + breakdowns) | Math/code verifiers, neural RMs, CLIP/PickScore, ASR WER, remote RPC |
| `ReferencePolicy` / `TeacherPolicy` | Frozen `ref_log_probs` or `teacher_log_probs` (`CachedRefPolicy` supported) | Base weights, LoRA-disabled forward pass, larger teacher server |
| `WeightSyncPort` | `sync_weights(generation, params) -> WeightSyncReceipt` | `synop-serve::WeightHotSwapCoordinator`, NCCL broadcast, HTTP/gRPC |
| `GeneratorBackend` / `ScoreCriticBackend` | Few-step latent generator + frozen real score & online fake score critic | DiT / UNet / Causal video DiT for DMD2, sCM, Self-Forcing |
| `DifferentiableReward` | Returns scalar reward **and** $\nabla_x R(x)$ directly in latent/pixel space | Differentiable aesthetic, PickScore, or physics reward heads (ReFL) |
| `Env` / `VecEnv` / `SyncVecEnv` | `reset` / `step` with auto-reset on episode termination/truncation | Gymnasium, MuJoCo, IsaacLab, Unity ML-Agents, UE5, Android JNI |
| `ControlActorCritic` / `SacAgentBackend` / `DqnAgentBackend` / `WorldModelBackend` | Specialized actor-critic, Q-network, and RSSM imagination backends | Continuous/discrete robotics policies & latent world models |

Because every loss kernel operates on verified `f32`/`f64` log-probabilities, latents, and scalar signals, **the exact same Rust numerical engine runs identically whether your policy lives in PyTorch, C++20/UE5, Unity IL2CPP, Node.js, or Java 23**.

---

## 2. Complete Walkthrough: All 7 Families & All 20 Live Trainers

Every trainer wraps a shared `TrainConfig` (`learning_rate`, `max_grad_norm`, `weight_sync_every`, `seed`) and emits `TrainEvent::StepEnd` to its `CallbackChain`.

### Quick-Scan Catalog (All 20 Trainers)

| # | Family | Trainer | Config Struct | Primary Metric Prefix |
| :-: | :--- | :--- | :--- | :--- |
| 1 | LLM / RLVR | `GrpoTrainer` | `GrpoConfig` | `grpo/*` (`loss`, `reward_mean`, `kl`, `clip_fraction`) |
| 2 | LLM / RLVR | `PpoTrainer` | `PpoConfig` | `ppo/*` (`loss`, `policy_loss`, `value_loss`, `approx_kl`) |
| 3 | LLM / RLVR | `DpoTrainer` | `DpoConfig` | `dpo/*`, `orpo/*`, `kto/*` (`loss`, `margin`, `accuracy`) |
| 4 | LLM / RLVR | `SftTrainer` | `SftConfig` | `sft/*` (`loss`, `perplexity`) |
| 5 | LLM / RLVR | `RewardTrainer` | `RewardConfig` | `rm/*` (`loss`, `accuracy`, `margin`) |
| 6 | Distillation | `OpdTrainer` | `OpdConfig` | `opd/*` (`loss`, `distill_loss`, `mean_log_ratio`) |
| 7 | Distillation | `DmdTrainer` | `DmdConfig` | `dmd/*` (`loss`, `fake_score_loss`, `gan_loss`) |
| 8 | Distillation | `ScmTrainer` | `ScmConfig` | `scm/*` (`loss`, `warmup_scale`) |
| 9 | Diffusion / Flow | `FlowGrpoTrainer` | `FlowGrpoConfig` | `flow_grpo/*` (`loss`, `reward_mean`, `kl`, `clip_fraction`) |
| 10 | Diffusion / Flow | `DiffusionDpoTrainer` | `DiffusionDpoConfig` | `diffusion_dpo/*` (`loss`, `margin`, `accuracy`) |
| 11 | Diffusion / Flow | `ReflTrainer` | `ReflConfig` | `refl/*` (`loss`, `reward_mean`, `anchor_loss`) |
| 12 | Video-Native | `VideoGrpoTrainer` | `VideoGrpoConfig` | `video_grpo/*` (`loss`, `reward_mean`, `temporal_penalty`) |
| 13 | Video-Native | `SelfForcingVideoTrainer` | `SelfForcingConfig` | `self_forcing/*` (`loss`, `fake_score_loss`, `continuity_loss`) |
| 14 | Audio-LM | `AudioLmGrpoTrainer` | `AudioLmGrpoConfig` | `audio_grpo/*` (`loss`, `reward_mean`, `alignment_penalty`) |
| 15 | Audio-LM | `AudioLmDpoTrainer` | `AudioLmDpoConfig` | `audio_dpo/*` (`loss`, `margin`, `accuracy`) |
| 16 | Audio-LM | `AudioLmOpdTrainer` | `AudioLmOpdConfig` | `audio_opd/*` (`loss`, `distill_loss`, `acoustic_anchor_kl`) |
| 17 | Control / Robotics | `EnvPpoTrainer` | `EnvPpoConfig` | `env_ppo/*` (`loss`, `policy_loss`, `value_loss`, `entropy`) |
| 18 | Control / Robotics | `SacTrainer` | `SacConfig` | `sac/*` (`critic_loss`, `actor_loss`, `alpha`, `alpha_loss`) |
| 19 | Control / Robotics | `DqnTrainer` | `DqnConfig` | `dqn/*` (`loss`, `epsilon`, `mean_q`) |
| 20 | World Model | `DreamerTrainer` | `DreamerConfig` | `dreamer/*` (`total_loss`, `world_model_loss`, `dynamics_kl`, `actor_loss`, `critic_loss`) |

### Family A — LLM & Multimodal Post-Training / RLVR (`rl::trainers::llm` — 5 Trainers)

#### 1. `GrpoTrainer` — GRPO, Dr.GRPO, DAPO & RLOO
Group-relative verifiable-reward RL eliminates the memory-heavy critic network by scoring $K = \text{group\_size}$ rollouts $\{y_1, \dots, y_K\}$ per prompt $x$ and computing within-group advantages via `GrpoAdvantageKind`:

- **`StandardGrpo` (default)**: $A_i = \frac{r_i - \mu_g}{\sigma_g + \epsilon}$ with $\epsilon = 10^{-6}$. Normalizes reward scale per prompt, making training invariant to reward magnitude.
- **`DrGrpo`**: $A_i = r_i - \mu_g$ (`GrpoGroupNormalizer::dr_grpo()`). Removes the $1/\sigma_g$ difficulty bias that overweights easy/hard outlier prompts and suppresses length bias on long reasoning chains.
- **`Rloo`**: $A_i = r_i - \frac{1}{K - 1}\sum_{j \neq i} r_j = \frac{K}{K - 1}(r_i - \mu_g)$ (`RlooEstimator`). Unbiased leave-one-out REINFORCE baseline with lower variance than single-sample baselines.
- **DAPO recipe**: Configure asymmetric **Clip-Higher** (`clip_low = 0.2`, `clip_high = 0.28`), disable or reduce KL (`kl_beta = 0.0`), and filter zero-variance groups ($\sigma_g \approx 0$) in your `RolloutBackend` (dynamic sampling) so rare exploratory tokens can grow without prematurely clipping.

The per-token clipped surrogate with Schulman KL (`KlEstimator::K1`, `K2`, or non-negative low-variance `K3` $= e^{\log\pi_{\text{ref}} - \log\pi_\theta} - (\log\pi_{\text{ref}} - \log\pi_\theta) - 1$) is:

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{N}\sum_{t=1}^{N} \min\!\left(\rho_t A_t,\; \mathrm{clip}(\rho_t, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}) A_t\right) + \beta_{\text{KL}}\, \widehat{D}_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$$

where $\rho_t = \exp(\mathrm{clamp}(\log\pi_\theta(a_t) - \log\pi_{\text{old}}(a_t), -20, 20))$.

- **Defaults (`GrpoConfig`)**: `group_size=4`, `ppo_epochs=1`, `clip_low=0.2`, `clip_high=0.2`, `kl_beta=0.04`, `kl_estimator=KlEstimator::K3`, `advantage_kind=StandardGrpo`.
- **Tuning tips**: Start with `group_size=8..16` for verifiable math/code tasks; switch to `DrGrpo` + `clip_high=0.28` + `kl_beta=0.0..0.01` if reasoning traces collapse in length or plateau early.

#### 2. `PpoTrainer` — Token-Level Actor-Critic PPO with GAE
Uses a learned value head (`PolicyBackend::compute_values`) and `GaeEstimator` ($\delta_t = r_t + \gamma V(s_{t+1})(1 - d_t) - V(s_t)$, $A_t^{\text{GAE}} = \sum_{l \ge 0}(\gamma\lambda)^l \delta_{t+l}$) to provide dense token-level credit assignment.

- **Defaults (`PpoConfig`)**: `ppo_epochs=2`, `gamma=1.0`, `gae_lambda=0.95`, `clip_range=0.2`, `vf_coef=0.5`, `entropy_coef=0.01`, `kl_coef=0.05`, `kl_estimator=K3`.
- **Tuning tips**: Use `gamma=1.0` for episodic LLM responses; warm up the critic (`vf_coef=0.5..1.0`) for 10–20 steps before raising policy LR if reward scale shifts sharply.

#### 3. `DpoTrainer` — Unified Preference Optimization (DPO, IPO, cDPO, SimPO, KTO, ORPO)
One trainer drives six preference objectives via `PreferenceAlgorithm` and `DpoLossKind`:

| Algorithm | Config Variant | Mathematical Objective | Reference Model? |
| :--- | :--- | :--- | :--- |
| **DPO** | `PreferenceAlgorithm::Dpo(DpoLossKind::Sigmoid)` | $-\log \sigma(\beta (\Delta_\theta - \Delta_{\text{ref}}))$ where $\Delta = \log\pi(y^+) - \log\pi(y^-)$ | Yes |
| **IPO** | `PreferenceAlgorithm::Dpo(DpoLossKind::Ipo)` | $\big((\Delta_\theta - \Delta_{\text{ref}}) - \frac{1}{2\beta}\big)^2$ (prevents overfitting deterministic pairs) | Yes |
| **cDPO** | `PreferenceAlgorithm::Dpo(DpoLossKind::Cdpo { label_smoothing })` | $(1-\varepsilon)(-\log\sigma(\beta h)) + \varepsilon(-\log\sigma(-\beta h))$ (noisy labels) | Yes |
| **SimPO** | `PreferenceAlgorithm::Dpo(DpoLossKind::SimPo { gamma })` | $-\log\sigma\big(\beta(\frac{1}{|y^+|}\log\pi(y^+) - \frac{1}{|y^-|}\log\pi(y^-)) - \gamma\big)$ | **No** |
| **KTO** | `PreferenceAlgorithm::Kto { desirable_weight, undesirable_weight }` | Kahneman-Tversky prospect-theory loss on **unpaired** binary feedback (`step_kto`) | Yes |
| **ORPO** | `PreferenceAlgorithm::Orpo { lambda }` | $\mathcal{L}_{\text{SFT}}(y^+) - \lambda \log\sigma\big(\log\frac{\text{odds}_\theta(y^+)}{\text{odds}_\theta(y^-)}\big)$ | **No** |

- **Defaults (`DpoConfig`)**: `beta=0.1`, `algorithm=Dpo(Sigmoid)`, `length_normalize=false` (set `length_normalize=true` for SimPO & ORPO).
- **Tuning tips**: Prefer `IPO` or `cDPO(0.1)` on noisy human preference labels; use `SimPO` (`beta=2.0..2.5`, `gamma=0.5..1.5`, `length_normalize=true`) when GPU memory cannot hold a reference model.

#### 4. `SftTrainer` & 5. `RewardTrainer`
- **`SftTrainer`**: Prompt-masked cross-entropy (`sft_masked_ce_loss`) where `loss_mask=false` zeroes prompt gradients (`SftConfig { completion_only: true }`). Logs `sft/loss` and `sft/perplexity`.
- **`RewardTrainer`**: Pairwise Bradley-Terry margin ranking loss (`bradley_terry_reward_loss`), $\mathcal{L}_{\text{RM}} = -\log\sigma(r(y^+) - r(y^-) - m)$ with `RewardConfig { margin: 0.0 }`. Logs `rm/loss` and `rm/accuracy`.

---

### Family B — On-Policy & Distribution-Matching Distillation (`rl::trainers::distill` — 3 Trainers)

#### 6. `OpdTrainer` — On-Policy Distillation (OPD / GKD / Hybrid OPD+RLVR)
Standard offline distillation suffers from train/inference distribution mismatch (exposure bias). `OpdTrainer` generates rollouts **from the student**, scores those exact trajectories with a frozen `TeacherPolicy`, and minimizes token-level divergence (`OpdDivergenceKind`) using scalar sampled log-probs (zero full-vocabulary logits across RPC):

- **`ReverseKl` (default)**: Mode-seeking K3 estimator $e^{\ell_t - \ell_s} - (\ell_t - \ell_s) - 1$, ideal when the student has smaller capacity than the teacher.
- **`ForwardKl`**: Mode-covering importance-weighted surrogate $\frac{1}{2} w_{\text{is}}(\ell_s - \ell_t)^2$ with $w_{\text{is}} = \mathrm{clamp}(e^{\ell_t - \ell_s}, 0.1, 10)$.
- **`GeneralizedJsd { beta }`**: Symmetric mixture divergence $D_{\text{JSD}_\beta}(\pi_t \,\|\, \pi_s)$ blending mode-covering and mode-seeking.
- **`SkewKl { alpha }`**: Skewed reverse KL against mixture $\alpha \pi_s + (1-\alpha)\pi_t$ for stable gradients when $\pi_t \ll \pi_s$.
- **Hybrid OPD + RLVR**: Attach `with_reward_fn` and set `rl_weight > 0.0` to form per-token hybrid advantages $A_t = w_{\text{rl}} A_{\text{RL}} + w_{\text{opd}}(\ell_t - \ell_s)$ inside a clipped PPO surrogate!
- **Defaults (`OpdConfig`)**: `group_size=2`, `divergence=ReverseKl`, `distill_weight=1.0`, `rl_weight=0.0`, `clip_range=0.2`.

#### 7. `DmdTrainer` — Distribution Matching Distillation (DMD / DMD2)
Distills multi-step diffusion or flow teachers into **1-step or 4-step generators** by matching the re-noised student distribution $p_{\text{fake},t}$ to the real teacher distribution $p_{\text{real},t}$:

$$\nabla_\theta \mathcal{L}_{\text{DMD}} = \mathbb{E}_{z, t}\!\left[\frac{s_{\text{fake}}(x_t, t) - s_{\text{real}}(x_t, t)}{\mathrm{mean}(|x_{\text{fake}} - s_{\text{real}}|)}\, \frac{\partial x_{\text{fake}}}{\partial \theta}\right]$$

`DmdTrainer` runs a **two-time-scale loop**: it updates the online `ScoreCriticBackend` (fake score network) `fake_score_steps_per_gen_step` times per generator update, preventing critic lag.
- **Defaults (`DmdConfig`)**: `fake_score_lr=1e-4`, `fake_score_steps_per_gen_step=2` (use `3..5` for pure DMD2), `normalize_dmd_grad=true`, `gan_weight=0.0` (enable `> 0` with `real_sample` for DMD2 GAN discriminator head), `regression_anchor_weight=0.0` (enable with `ode_anchor` for original DMD).

#### 8. `ScmTrainer` — Continuous-Time Consistency Models (`sCM` / TrigFlow)
Maps noisy states directly to clean latents in 1–2 steps using **TrigFlow spherical interpolation** $x_t = \cos(\theta) x_0 + \sin(\theta)\epsilon$ where $\theta = \frac{\pi}{2} t$, enforcing self-consistency $G_\theta(x_{t_{\text{hi}}}, c, t_{\text{hi}}) \approx \mathrm{sg}(G_\theta(x_{t_{\text{lo}}}, c, t_{\text{lo}}))$ (and exact boundary $x_0$ when $t_{\text{lo}} \le 10^{-4}$) under a Pseudo-Huber loss $\sqrt{\|\Delta\|_2^2 + c^2} - c$ scaled by linear tangent warmup.
- **Defaults (`ScmConfig`)**: `huber_c=0.05`, `tangent_warmup_steps=10`.

---

### Family C — Image & Video Diffusion / Flow RL (`rl::trainers::diffusion` — 3 Trainers)

#### 9. `FlowGrpoTrainer` — Flow-GRPO, DDPO & DanceGRPO
Treats reverse SDE/ODE denoising trajectories as an MDP over 5D `[B, T, C, H, W]` latent tensors (`T == 1` image, `T > 1` video). Each denoising transition $x_{t_k} \to x_{t_{k-1}}$ contributes an analytical Gaussian SDE log-probability $\log p_\theta(x_{t_{k-1}} \mid x_{t_k}, c)$, trained with group-relative advantages (`StandardGrpo`, `DrGrpo`, or `Rloo`) and per-step clipped surrogate + K3 KL (`ddpo_flow_grpo_loss`).
- **Defaults (`FlowGrpoConfig`)**: `group_size=4`, `ppo_epochs=1`, `clip_low=0.1`, `clip_high=0.1`, `kl_beta=0.02`, `kl_estimator=K3`, `video_early_step_boost=1.0` (raise to `1.2..1.5` on video trajectories to emphasize early denoising steps where global motion forms).

#### 10. `DiffusionDpoTrainer` — Diffusion-DPO / Flow-DPO
Optimizes paired winning/losing generations directly via denoising MSE/velocity-error margin relative to a frozen reference model: $\mathcal{L} = -\log\sigma\big(-\beta [(\|e_\theta^+\|^2 - \|e_{\text{ref}}^+\|^2) - (\|e_\theta^-\|^2 - \|e_{\text{ref}}^-\|^2)]\big)$.
- **Defaults (`DiffusionDpoConfig`)**: `beta=100.0` (tune `500..5000` for raw pixel/latent diffusion MSE; `1.0..10.0` for unit-normalized rectified-flow velocity targets).

#### 11. `ReflTrainer` — ReFL & DRaFT-K Differentiable Reward Backprop
When your reward model is differentiable (e.g., PickScore, HPSv2, differentiable physics), `ReflTrainer` skips high-variance policy-gradient estimators and backpropagates $-\text{reward\_scale} \cdot \nabla_x R(x_0)$ directly through the last `trunc_backprop_steps` denoising steps (`DRaFT-K`), stabilized by an anchor MSE term (`anchor_weight`) against pretrained velocity predictions.
- **Defaults (`ReflConfig`)**: `reward_scale=1.0`, `anchor_weight=0.1`, `trunc_backprop_steps=1`.

---

### Family D — Video-Native RL & Autoregressive Video Distillation (`rl::trainers::video` — 2 Trainers)

#### 12. `VideoGrpoTrainer` — Spatio-Temporal Causal Chunk GRPO
Extends group-relative RL to long-horizon causal video generators by combining external aesthetic/alignment rewards with built-in physical temporal regularization (`video_temporal_consistency_loss`):

$$r_{\text{eff}} = r_{\text{raw}} - w_{\text{smooth}} \frac{1}{T-1}\sum_t \|f_{t+1} - f_t\|_2^2 - w_{\text{flicker}} \frac{1}{T-2}\sum_t \|f_{t+2} - 2 f_{t+1} + f_t\|_2^2$$

and multiplying gradients on early causal chunks by `early_chunk_weight` so scene layout and global trajectory lock in first.
- **Defaults (`VideoGrpoConfig`)**: `group_size=4`, `ppo_epochs=1`, `clip_low=0.1`, `clip_high=0.1`, `kl_beta=0.02`, `temporal_smoothness_penalty=0.1`, `flicker_penalty=0.2`, `early_chunk_weight=1.25`.

#### 13. `SelfForcingVideoTrainer` — CausVid / Self-Forcing Distillation
Eliminates teacher-forcing exposure bias in streaming autoregressive video models: chunk $k$ is denoised **conditioned on the student's own KV-cached previously generated chunks** (not ground-truth frames!), using independent Diffusion Forcing per-chunk timesteps (`SelfForcingVideoItem`), DMD2 score matching against the frozen bidirectional teacher, cross-chunk seam continuity regularization (`boundary_continuity_weight`), and optional gradient horizon truncation (`grad_horizon_chunks`) for minute-long videos.
- **Defaults (`SelfForcingConfig`)**: `fake_score_lr=1e-4`, `fake_score_steps_per_gen_step=2`, `normalize_dmd_grad=true`, `boundary_continuity_weight=0.1`, `grad_horizon_chunks=None`.

---

### Family E — Audio Language Model / Speech Codec-LM RL (`rl::trainers::audio_lm` — 3 Trainers)

Full-duplex Speech-to-Speech / Codec-LMs emit an interleaved **text transcript channel** plus **$Q$ hierarchical Residual Vector Quantization (RVQ) acoustic codebooks** (coarse semantic tokens in codebook 0 → fine timbre/prosody in codebooks $1 \dots Q-1$).

#### 14. `AudioLmGrpoTrainer` — Multi-Codebook RVQ GRPO
Computes codebook-weighted clipped policy gradients (`rvq_multi_codebook_grpo_loss`) with verifiable speech rewards (ASR WER, speaker cosine similarity, MOS) plus a duplex speech-rate alignment penalty (`audio_text_alignment_loss`) that penalizes acoustic-frames-per-text-token drifting outside `[min_frames_per_tok, max_frames_per_tok]`.
- **Defaults (`AudioLmGrpoConfig`)**: `group_size=4`, `clip_low=0.2`, `clip_high=0.2`, `kl_beta=0.04`, `text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `alignment_penalty_weight=0.05`, `min_frames_per_tok=1.0`, `max_frames_per_tok=8.0`.

#### 15. `AudioLmDpoTrainer` — Multi-Codebook RVQ DPO
Applies `DpoLossKind` (`Sigmoid`, `Ipo`, `Cdpo`, `SimPo`) across hierarchical text + RVQ codebook log-probs with length normalization enabled by default so longer utterances do not distort preference margins.
- **Defaults (`AudioLmDpoConfig`)**: `beta=0.1`, `loss_kind=Sigmoid`, `text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `length_normalize=true`.

#### 16. `AudioLmOpdTrainer` — Speech-to-Speech & Cross-Modal Audio OPD
Supports two `AudioLmOpdMode` settings:
- **`SpeechToSpeech` (default)**: Full audio-LM teacher provides text + RVQ log-probs.
- **`TextTeacherToAudioStudent`**: Cross-modal distillation! A strong **text-only LLM teacher** supervises the student's transcript channel while a frozen acoustic `ReferencePolicy` anchors the student's RVQ codebooks (`acoustic_anchor_weight=0.2`) so voice quality never degrades while reasoning improves.
- **Defaults (`AudioLmOpdConfig`)**: `group_size=2`, `mode=SpeechToSpeech`, `divergence=ReverseKl`, `text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `acoustic_anchor_weight=0.2`.

---

### Family F — Classic Control & Robotics RL (`rl::trainers::control` — 3 Trainers)

#### 17. `EnvPpoTrainer` — Vectorized On-Policy Control PPO
Steps a `SyncVecEnv` for `rollout_steps` across `num_envs` parallel instances with automatic episode reset, computes GAE($\gamma, \lambda$), and runs `ppo_epochs` clipped policy + value + entropy updates via `ControlActorCritic`.
- **Defaults (`EnvPpoConfig`)**: `rollout_steps=32`, `ppo_epochs=4`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, `vf_coef=0.5`, `entropy_coef=0.01`.

#### 18. `SacTrainer` — Soft Actor-Critic (Continuous Control)
Off-policy maximum-entropy RL with twin Q-critics ($y = r + \gamma(1-d)(\min(Q'_1, Q'_2) - \alpha \log\pi(a'|s'))$), soft Polyak target updates ($\theta' \leftarrow \tau\theta + (1-\tau)\theta'$), uniform or Prioritized Experience Replay (`ReplayBuffer`), and automatic entropy temperature tuning minimizing $J(\alpha) = \mathbb{E}[-\alpha(\log\pi(a|s) + \mathcal{H}_{\text{target}})]$.
- **Defaults (`SacConfig`)**: `gamma=0.99`, `tau=0.005`, `batch_size=32`, `learning_starts=32`, `initial_alpha=0.2`, `auto_alpha=true`, `target_entropy=-1.0` (rule of thumb: $-\dim(\mathcal{A})$), `alpha_lr=3e-4`.

#### 19. `DqnTrainer` — Double-DQN (Discrete Control)
Decouples action selection ($a^* = \arg\max_a Q_\theta(s', a)$) from value evaluation ($Q_{\theta'}(s', a^*)$) to eliminate Q-value overestimation, optimizing Huber loss (`double_dqn_huber_loss`) with linear $\epsilon$-greedy annealing and periodic or Polyak target sync.
- **Defaults (`DqnConfig`)**: `gamma=0.99`, `batch_size=32`, `learning_starts=32`, `target_update_every=10`, `target_tau=1.0`, `huber_delta=1.0`, `eps_start=1.0`, `eps_end=0.05`, `eps_decay_steps=500`.

---

### Family G — Model-Based World-Model RL (`rl::trainers::world` — 1 Trainer)

#### 20. `DreamerTrainer` — DreamerV3 / Dyna Latent Imagination
Learns a compact latent dynamics world model (RSSM) from real `Env` transitions (`world_dynamics_kl_loss` with free-bits $\max(b_{\text{free}}, D_{\text{KL}}(q \,\|\, p))$, plus reconstruction, reward, and continue heads), then trains an actor-critic **purely inside imagined latent rollouts** of length `imagination_horizon` using `dreamer_lambda_returns`:

$$R_t^\lambda = r_t + \gamma c_t \Big((1-\lambda) V_{t+1} + \lambda R_{t+1}^\lambda\Big)$$

Pair with SynOP's built-in scale-invariant `symlog(x) = \mathrm{sign}(x)\ln(|x| + 1)` and `symexp(x) = \mathrm{sign}(x)(\exp(|x|) - 1)` two-hot value heads so a single hyperparameter preset works across rewards spanning $10^{-3}$ to $10^{6}$.
- **Defaults (`DreamerConfig`)**: `world_model_lr=3e-4`, `batch_size=16`, `learning_starts=16`, `imagination_horizon=8`, `gamma=0.99`, `lambda=0.95`.

---

## 3. Decision Matrix: Which Trainer Should I Pick?

| Scenario / Modality | Recommended Trainer | Primary Reason & First Knobs to Tune |
| :--- | :--- | :--- |
| LLM math / code / tool-use with verifiable pass/fail rewards | `GrpoTrainer` (`DrGrpo` + Clip-Higher) | Critic-free, memory-efficient; set `group_size=8..16`, `clip_high=0.28`, `kl_beta=0.0..0.01` |
| LLM RLHF with learned neural Reward Model & dense credit | `PpoTrainer` | Value head + GAE reduces variance on continuous RM scores; `gamma=1.0`, `kl_coef=0.05` |
| Offline human preference pairs (high memory vs low memory) | `DpoTrainer` (`IPO` / `SimPO`) | `IPO` resists overfitting noisy pairs; `SimPO` (`length_normalize=true`) drops the ref model |
| Unpaired thumbs-up / thumbs-down production logs | `DpoTrainer` (`Kto`, `step_kto`) | Needs no paired `(chosen, rejected)` completions for the same prompt |
| Distilling a 70B reasoning teacher into a 7B student | `OpdTrainer` (`ReverseKl` or `JSD`) | On-policy student rollouts prevent exposure bias; add `rl_weight > 0` for hybrid OPD+RLVR |
| Compressing a 50-step DiT/Flow model into 1–4 steps | `DmdTrainer` or `ScmTrainer` | `DmdTrainer` (DMD2) gives sharpest 1-4 step fidelity; `ScmTrainer` needs no fake-score critic |
| Aligning an image/video flow model with non-differentiable rewards | `FlowGrpoTrainer` / `VideoGrpoTrainer` | Group SDE log-prob RL; use `VideoGrpoTrainer` when flicker/temporal smoothness matters |
| Aligning diffusion with a differentiable aesthetic/physics reward | `ReflTrainer` | Direct $\nabla_x R(x)$ backprop converges 5–10× faster than policy gradient (`trunc_backprop_steps=1..4`) |
| Streaming real-time causal video generation without drift | `SelfForcingVideoTrainer` | Student trains on its own KV-cached chunks; set `grad_horizon_chunks` for long videos |
| Speech Codec-LM with WER/speaker rewards or text-LLM distillation | `AudioLmGrpoTrainer` / `AudioLmOpdTrainer` | Preserves acoustic RVQ fidelity via `codebook_weights` & `TextTeacherToAudioStudent` |
| Fast parallel physics simulation (Gymnasium, IsaacLab, Unity, UE5) | `EnvPpoTrainer` (on-policy) / `SacTrainer` (sample-efficient) | `EnvPpoTrainer` scales to 1000+ envs; `SacTrainer` wins on expensive continuous robotics |
| Real-world / slow-sim robotics needing maximal sample efficiency | `DreamerTrainer` | Learns latent world model and trains actor-critic in imagination (`imagination_horizon=8..15`) |

---

## 4. Live Polyglot Callback Bridge Architecture (All 6 Languages)

All 20 trainers execute **real Rust training steps** driven by callbacks written in the host language. Each bridge enforces strict memory safety, lifetime pinning, and cross-boundary error translation:

1. **Rust (Native)**: Zero-overhead `Arc<dyn Trait>` (`Send + Sync`). Traits live directly in `synop-framework::rl::spi`.
2. **Python (`PyO3` — `src/python/rl_trainers.rs`)**: Stores host callables as `Py<PyAny>` inside Rust SPI adapters. Each callback invocation acquires the GIL via `Python::with_gil`, invokes the Python method/lambda, validates output shapes, and converts any `PyErr` (`ValueError`, `TypeError`, `RuntimeError`) into `FrameworkError::ExternalServiceError` and back into the original Python exception class on return.
3. **TypeScript (Node-API v9 — `crates/synop-node/src/rl_trainers.rs`)**: Wraps `JsFunction` handles in `JsCallback` backed by `napi_create_reference` with a recorded `owner_thread: ThreadId`. Every trainer `step()` enters a RAII `EnvScope` binding the live `napi_env` to thread-local storage, stashes JS exceptions cleanly, and supports deterministic resource cleanup via `using trainer = new GrpoTrainer(...)` (`Symbol.dispose`).
4. **C99 / C++20 / UE5 (`crates/synop-ffi/src/rl_trainers.rs`, `cpp/include/synop/rl_trainers.hpp`)**: Exposes typed `extern "C"` function pointers paired with `void* user_data` and an optional `SynopRlDropFn` destructor. Every FFI entry is wrapped in `PanicFirewall` (zero unwinding across C ABI), and C++20 headers return `synop::Expected<T>` so engines compiled with `-fno-exceptions` (like Unreal Engine 5) handle errors without C++ exceptions.
5. **C# / Unity IL2CPP (`csharp/src/SynOP/Rl/Rl.cs`, `RlTrainers.cs`)**: Because IL2CPP AOT forbids runtime JIT delegate marshaling for instance closures, SynOP allocates a `GCHandle.Alloc(bundle)` passed as `IntPtr userData` and routes every native callback through `static` methods decorated with `[UnmanagedFunctionPointer(CallingConvention.Cdecl)]` and `[AOT.MonoPInvokeCallback(typeof(...))]`, freeing the `GCHandle` deterministically in the native `Drop` trampoline.
6. **Java 23 Panama FFM & Android JNI (`jvm/synop-java`, `jvm/synop-jni/native/synop_jni.c`)**:
   - **Desktop/Server Java 23**: Allocates native upcall function pointers via `Linker.nativeLinker().upcallStub(...)` inside a trainer-owned `Arena.ofShared()`, closing the arena only *after* `synop_rl_*_trainer_free` finishes in `AutoCloseable.close()`.
   - **Android JNI (`SyncVecEnv`)**: Caches the `JavaVM*` and pins the Kotlin/Java `SynopEnvCallback` object with `(*env)->NewGlobalRef(env, callback)`, checking `(*env)->ExceptionCheck(env)` after every `onReset`/`onStep` upcall and calling `DeleteGlobalRef` on `rlSyncVecEnvFree`.

### Concrete Multi-Language Callback Examples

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

#### TypeScript (Node-API v9 + `using` Explicit Resource Management)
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

#### C++20 (`-fno-exceptions` + `void* user_data` Trampoline)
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

#### Java 23 Panama FFM (`Arena.ofShared` + `Linker.upcallStub`) & Android JNI (`SyncVecEnv`)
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

## 5. RL Numerical Stability & Debugging Playbook

RL fails silently far more often than supervised learning: a single positive log-prob, an unclipped importance ratio, or a zero-variance GRPO group can destroy a 10,000-GPU-hour run before loss even hits `NaN`. SynOP enforces a **three-layer defense**:

1. **Domain-Typed Inputs & `NumericFirewall`**:
   - Validate policy log-probabilities at the boundary with `LogProbF32::try_new(v)` (`v <= 0.0 && v.is_finite()`). A positive log-prob immediately signals a broken log-softmax or precision overflow.
   - Every loss kernel runs `ensure_finite_f32`/`ensure_finite_f64` on inputs, outputs, and `MetricMap` scalars, and clamps importance-sampling log-ratios to `[-20.0, 20.0]` before exponentiation.
2. **Zero-Extra-Pass `VerifiedGrads` Affine Token**:
   - Before stepping your optimizer, call `VerifiedGrads::clip_and_verify(&ctx, &mut grads, max_norm)` (single fused pass checking `NaN`/`Inf` + computing global $L_2$ norm + clipping). Only a live `VerifiedGrads` witness can be passed to `Optimizer::step_verified`, making unverified parameter corruption unrepresentable at compile time.
3. **Real-Time `DiagnosticsCallback`**:
   - Attach `DiagnosticsCallback::new(DiagnosticsCallbackConfig { every_n_steps: 1, spike_z_threshold: 4.5, stop_on_critical: true, ..Default::default() })` to any Layer 6 trainer. It maintains 4th-order `OnlineWelfordState` over `loss` and `grad_norm`, detects non-finite metrics instantly, and can optionally halt training (`CallbackAction::StopTraining`) before corrupting your latest checkpoint.

#### Putting the Three-Layer Safety Net Together (Rust)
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

### Common RL Failure Modes & Immediate Remedies

| Failure Mode | Tell-Tale Metrics | Root Cause | Concrete Fix in SynOP |
| :--- | :--- | :--- | :--- |
| **Reward Hacking** | `reward_mean` rockets upward while eval accuracy collapses; `approx_kl > 0.2` | Policy exploits loopholes in proxy reward or drifts far from base model | Raise `kl_beta` (`0.02 -> 0.08`) with `KlEstimator::K3`; combine verifiable rules + RM via `CompositeReward`; audit samples |
| **KL Explosion** | `kl_loss` spikes exponentially; `clip_fraction > 0.3`; `grad_norm` Welford z-score `> 4.5` | Learning rate too high, stale rollouts (`weight_sync_every` too large), or off-policy `ppo_epochs` too high | Lower LR by 3×, reduce `ppo_epochs` to `1`, sync weights every step (`weight_sync_every=1`), enable `stop_on_critical=true` |
| **Zero-Variance GRPO Groups** | `grpo/loss ≈ 0`, `grad_norm ≈ 0`, `reward_mean` stuck at `0.0` or `1.0` | All $K$ rollouts in a prompt group scored identically, yielding $A_i = 0$ for every token | Increase `group_size` (`4 -> 16`), raise rollout temperature (`0.7 -> 1.0`), implement DAPO dynamic sampling to resample degenerate groups |
| **Entropy Collapse** | `entropy_bonus` drops toward `0`; generations become repetitive templates | `clip_high` suppresses low-probability exploratory tokens, or `entropy_coef = 0` with aggressive `ppo_epochs` | Enable DAPO Clip-Higher (`clip_low=0.2, clip_high=0.28`), switch to `DrGrpo`, add `entropy_coef=0.01` (PPO/EnvPPO) or `auto_alpha=true` (SAC) |
| **Length / Difficulty Bias** | Responses balloon to `max_tokens` on wrong answers or shrink to terse stubs | Standard GRPO $1/\sigma_g$ upweights extreme groups; unnormalized DPO favors longer/shorter sequences | Switch `GrpoAdvantageKind::StandardGrpo -> DrGrpo`; set `length_normalize=true` in `DpoConfig` / `AudioLmDpoConfig` |
| **Critic / Fake-Score Lag** | `ppo/value_loss` climbs; `dmd/loss` oscillates or produces blurry artifacts | Value head or DMD2 fake-score critic cannot track fast-moving policy/generator | Increase `fake_score_steps_per_gen_step` (`2 -> 4`) and `fake_score_lr` in `DmdConfig`/`SelfForcingConfig`; raise `vf_coef` in `PpoConfig` |

For detailed FFI ABI layouts, game-engine threading, and mobile packaging, see [08 — Polyglot Interop & Game/Mobile Engines](08-polyglot-interop-and-engines.md). For deep layer-wise Jacobian, gradient, and norm forensics, continue to [06 — Deep Diagnostics Suite](06-deep-diagnostics-suite.md).
