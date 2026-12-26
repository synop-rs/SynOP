# Research Paper to Implementation Encyclopedia — Volume 5: Universal RL (All 31 Live Trainers), Preference Alignment, Knowledge/Depth Distillation & Calibrated System-1 Decisions (RLCD)

:::tldr
- **Strict 4-Way Layer-6 Taxonomy (`synop-framework`)** | All **31 live trainers** are partitioned into four mutually exclusive modules with zero overlap: `supervised::` (**1** trainer), `alignment::` (**4** trainers), `distill::` (**11** trainers), and `rl::` (**15** trainers), supported by shared `rl::space`, `rl::spi`, `rl::advantage`, `rl::losses`, and `runtime::` primitives.
- **Closed-Loop Calibrated System-1 Decisions (`synop-serve` + `synop-framework`)** | Layer 5 (`exec::decision`) performs zero-extra-step prefix-free `CandidateSuffixTrie` scoring, damped Newton-Raphson `TemperatureScaler` calibration, and `EscalationPolicy` gating with zero training imports; Layer 6 (`rl::calibrated_decision`) trains decision policies directly using strictly proper scoring rules, smooth listwise margins, frozen reference KL anchoring, and exact trie-edge backpropagation.
- **Grounded Verification** | Every trainer, advantage estimator, loss kernel, SPI trait, runtime weight-sync bridge, Layer 5 decision primitive, and C99 FFI symbol (`crates/synop-ffi/src/{rl,rl_trainers,serve/decision}`) is mapped one-by-one to its verified primary research literature (**66 verified references**).
:::

---

## 1. Strict 4-Way Layer-6 Taxonomy & System-1 Calibrated Decision Architecture

Post-training pipelines frequently conflate four mathematically distinct learning paradigms under a single undifferentiated "RL" namespace: maximum-likelihood imitation (`SFT`), static offline preference optimization (`DPO`/`IPO`/`SimPO`/`ORPO`/`KTO`/`RM`), teacher/velocity/direct-reward matching (`OPD`/`Depth`/`DMD`/`sCM`/`MeanFlow`/`Shortcut`/`Self-Forcing`/`CausVid`/`ReFL`), and genuine environment/rollout-interactive Reinforcement Learning (`PPO`/`GRPO`/`Agentic`/`Cascade`/`Flow-GRPO`/`Video-GRPO`/`AudioLM-GRPO`/`DQN`/`SAC`/`MAPPO`/`Dreamer`/`Robotics-Chunk-PPO`/`ReinFlow`/`FQL`).

`synop-framework` enforces a strict, compile-time 4-way module boundary (`#![forbid(unsafe_code)]`) alongside a strictly decoupled Layer 5 inference runtime (`synop-serve::exec::decision`) that imports zero Layer 6 training code:

```mermaid
flowchart TD
    FOUND["Layer-6 Shared Foundations: rl::space (Payloads) | rl::spi (Traits & Replay) | runtime:: (Reshard, HotSwap, LoRA-Disable Ref, UnifiedHub)"]

    SUP["supervised:: (1 Live Trainer) | Pure MLE Completion-Masked CE: SftTrainer"]
    ALIGN["alignment:: (4 Live Trainers) | Static Offline Preferences & RM: DpoTrainer | RewardTrainer | DiffusionDpoTrainer | AudioLmDpoTrainer"]
    DIST["distill:: (11 Live Trainers) | Distribution, Velocity, Depth & Direct-Reward Matching: OpdTrainer | DepthDistillationTrainer | DmdTrainer | ScmTrainer | MeanFlowTrainer | ShortcutScfmTrainer | AudioLmOpdTrainer | OfflineStreamingConsistencyTrainer | SelfForcingVideoTrainer | CausVidWorldDistillTrainer | ReflTrainer"]
    RL["rl:: (15 Live Trainers) | Pure RL (PG, Cascade, Off-Policy, MARL, World, Diffusion/Audio/Robotics): PpoTrainer | GrpoTrainer | AgenticGrpoTrainer | CascadeRlOrchestrator | FlowGrpoTrainer | VideoGrpoTrainer | AudioLmGrpoTrainer | EnvPpoTrainer | SacTrainer | DqnTrainer | MappoTrainer | DreamerTrainer | RoboticsChunkPpoTrainer | ReinFlowTrainer | FlowQlearningTrainer"]

    FOUND --> SUP
    FOUND --> ALIGN
    FOUND --> DIST
    FOUND --> RL

    TRIE["Layer 5: CandidateSuffixTrie (Prefix-Free Arena Trie)"]
    PRIM["Layer 5: DecisionPrimitive (Binary | Choice | OrdinalScore)"]
    TEMP["Layer 5: TemperatureScaler (Newton-Raphson on u = ln T) & CalibrationMetrics"]
    GATE["Layer 5: EscalationPolicy & DecisionGateTelemetry (Atomic Audit)"]
    S1["FastAccept (System-1 Zero-Extra-Step Verdict)"]
    S2["EscalateSystem2 (Full Deliberation / CoT)"]
    RLCD["Layer 6: rl::calibrated_decision (RLCD Proper Scoring + Trie Backprop)"]
    SYNC["runtime::HotSwapWeightSync & UnifiedHubWeightSync (Atomic Cutover)"]

    TRIE --> PRIM --> TEMP --> GATE
    GATE -->|"All Bounds Pass"| S1
    GATE -->|"Any Bound Violated"| S2
    S1 -->|"Logged Outcomes & Verifier Feedback"| RLCD
    S2 -->|"Ground-Truth / Soft Teacher Targets"| RLCD
    RLCD -->|"Calibrated Policy Update"| SYNC
    RL -->|"Online Policy Update"| SYNC
    SYNC -->|"Updated WeightBank / AdapterSlot"| TRIE
```

### Why Each of the Four Modules Is Mutually Exclusive

| Layer-6 Module | Live Trainer Count | Learning Signal & Stochastic Structure | Explicit Boundary Rule |
| :--- | :---: | :--- | :--- |
| **`supervised::`** | **1** | Ground-truth target token sequences; pure completion-masked maximum likelihood estimation (MLE). | Zero rewards, zero preference pairs, zero teacher distributions, zero importance ratios. |
| **`alignment::`** | **4** | Static offline preference pairs $(y_w \succ y_l)$ or unpaired binary desirability flags $(y, \pm)$ plus pairwise reward models. | Closed-form implicit rewards or Bradley-Terry likelihoods; zero online rollout exploration or TD value bootstrapping. |
| **`distill::`** | **11** | Dense teacher logits/log-probs, score-critic vector fields, ODE velocity self-consistency, or directly differentiated reward functions. | Minimizes explicit divergence or velocity/reward objectives directly via analytical gradients; no REINFORCE/PPO likelihood-ratio estimation or MDP value critics. |
| **`rl::`** | **15** | Scalar rewards from verifiers, reward models, or interactive environments; policy-gradient importance ratios, group baselines, Bellman TD backups, or latent world-model imagination. | Pure reinforcement learning only (including `CascadeRlOrchestrator`, whose Stage 1 invokes `alignment::losses::dpo_loss` solely as a KL-budgeted warm-start handoff into Stage 2 online GRPO). |

---

## 2. Universal Spaces, Payloads, SPIs & Shared Runtime Infrastructure

### 2.1 Domain-Polymorphic Spaces & Payloads (`crates/synop-framework/src/rl/space.rs`)

Rather than duplicating trainer infrastructure per modality, `synop_framework::rl::space` defines one strongly typed payload hierarchy covering text LLMs, multi-turn tool agents, 5D image/video latents, multi-codebook RVQ speech LMs, classic control, CTDE multi-agent control, robotics action chunks, and latent world models:

| Rust Object | Role & Domain Semantics | Key Fields / Helper Methods |
| :--- | :--- | :--- |
| `ActionSpace` | Unified validated action-space descriptor across discrete, continuous, token, and latent domains. | `Discrete(usize)`, `Box { low, high }`, `TokenSequence { vocab_size, max_len }`, `LatentTensor { shape: [usize; 5] }`; `validate()`, `dim()`. |
| `ObservationSpace` | Unified observation-space descriptor supporting vector, vision, video, token, and multimodal dict inputs. | `Vector(usize)`, `Image([C, H, W])`, `Video([T, C, H, W])`, `Tokens { max_len }`, `Hybrid(Vec<String>)`; `flat_dim()`. |
| `Action` | Concrete sampled policy action passed to `Env` / `VecEnv` / `MultiAgentEnv`. | `Discrete(usize)`, `Continuous(Vec<f32>)`, `Tokens(Vec<u32>)`; typed accessors `as_discrete`, `as_continuous`, `as_tokens`. |
| `RolloutPrompt` | Conditioning input passed to `RolloutBackend::generate`. | `prompt_id`, `text`, `token_ids`, `conditioning` (e.g., CLIP/T5/UMT5 embeddings), `ground_truth` (for RLVR verifiers), `metadata`; `from_tokens`, `from_conditioning`. |
| `TokenRollout` | Single-turn LLM / multimodal token trajectory for PPO, GRPO, DPO, OPD, SFT, and RM. | `prompt_ids`, `response_ids`, `old_log_probs`, `ref_log_probs`, `values`, `finish_reason`. |
| `AgenticTrajectory` | Multi-turn tool-use and multi-agent role-graph trajectory with explicit loss masking and staleness tracking. | `loss_mask: Vec<u8>` (`1` = trainable agent token, `0` = masked `<tool_response>`), `turn_boundaries`, `turn_rewards`, `agent_roles`, `policy_generation`; `active_token_count()`, `masked_token_count()`, `turn_spans()`, `num_turns()`. |
| `DenoisingTrajectory` | 5D `[B, T, C, H, W]` image (`T = 1`) or video (`T > 1`) diffusion/flow trajectory. | `latent_shape`, `timesteps`, `step_log_probs`, `step_ref_log_probs`, `step_weights`, `pred_velocity_or_eps`, `ref_velocity_or_eps`, `target_velocity_or_eps`, `final_sample`, `prompt_embedding`; `is_video()`, `num_frames()`, `num_steps()`. |
| `VideoTrajectory` | Video-native Diffusion Forcing / causal chunk trajectory with per-frame timesteps and latent flicker telemetry. | `latent_shape`, `per_frame_timesteps`, `chunk_boundaries`, `chunk_log_probs`, `chunk_ref_log_probs`, `frame_latents: Vec<Vec<f32>>`, `motion_magnitudes`, `conditioning`, `fps`; `num_frames()`, `num_chunks()`. |
| `AlignmentSpan` | Duplex text-to-audio temporal alignment interval `[text_start, text_end) <-> [audio_frame_start, audio_frame_end)`. | Copy struct used by `audio_text_alignment_loss` and `AudioLmGrpoTrainer`. |
| `AudioLmRollout` | Joint text + multi-layer RVQ speech codec trajectory (`codebook 0` semantic, `1..Q-1` fine acoustic). | `text_ids`, `text_old_log_probs`, `text_ref_log_probs`, `codebook_tokens`, `codebook_old_log_probs`, `codebook_ref_log_probs`, `alignment_spans`, `sample_rate_hz`, `frame_rate_hz`, `transcript`, `speaker_embedding`; `flatten_old_log_probs()`, `flatten_ref_log_probs()`, `duration_sec()`. |
| `EnvTransition` | Standard single-agent MDP transition $(s, a, r, s', \text{term}, \text{trunc}, \log \pi, V)$. | `done() -> self.terminated \|\| self.truncated`. |
| `MultiAgentStep` / `MultiAgentTransition` | Synchronous CTDE multi-agent step and per-agent transition carrying both local `obs` and centralized `global_state`. | `obs_per_agent`, `global_state`, `rewards_per_agent`, `team_reward`, `terminated_per_agent`, `truncated`; `all_done()`, `any_done()`. |
| `ActionChunkTransition` | Receding-horizon robotics/VLA action-chunk transition (`[horizon * action_dim]`) with safety & imagination flags. | `action_chunk`, `horizon`, `action_dim`, `ref_log_prob`, `safety_violations`, `is_imagined`. |
| `WorldImaginationRollout` | Latent rollout imagined inside a World Model (Dreamer / Dyna). | `latent_states`, `actions`, `predicted_rewards`, `predicted_continues`, `values`, `log_probs`. |
| `SamplePayload` & `RolloutSample` | Domain-polymorphic envelope carrying `sample_id`, shared `group_id`, `payload`, and `metadata`. | 8 payload variants (`Tokens`, `Agentic`, `Denoising`, `Video`, `AudioLm`, `Control`, `ActionChunk`, `WorldImagination`) with typed constructors and `as_*` accessors. |
| `PreferencePair<T>` / `KtoSample<T>` / `SftSample` | Non-RL training batch units shared with `alignment::` and `supervised::`. | `PreferencePair { prompt_id, chosen, rejected }`, `KtoSample { prompt_id, sample, desirable }`, `SftSample { input_ids, target_ids, loss_mask }`. |

### 2.2 Open Service Provider Interfaces & Replay Buffers (`crates/synop-framework/src/rl/spi.rs`)

All trainers program exclusively against object-safe SPI traits (`Send + Sync` where shared across workers), enabling external simulators, remote vLLM/SGLang rollout engines, verifier servers, and custom FFI callbacks to plug in without coupling to SynOP internals:

- **Reward & Rollout SPIs**:
  - `RewardOutcome` (`score: f32`, `breakdown: BTreeMap<String, f32>`), `RewardFn` (`name`, `score`), `CompositeReward` (weighted sum with automatic non-finite guard and dotted metric breakdown), `FnReward<F>` (closure adapter).
  - `RolloutBackend` (`generate(prompts, group_size)`), `ReferencePolicy` (`ref_log_probs(samples)`), `TeacherPolicy` (`teacher_log_probs(samples)`), `PolicyBackend` (`compute_log_probs`, `compute_values`, `apply_step`, `weight_generation`, `snapshot_params`).
  - `WeightSyncReceipt` (`generation`, `synced_tensors`, `backend_tag`) & `WeightSyncPort` (`sync_weights`).
- **Generative Distillation SPIs**:
  - `GeneratorBackend` (`generate(noise, conditioning, timestep)`, `apply_generator_step`, `weight_generation`, `snapshot_params`) for 1-step/few-step student generators (`DmdTrainer`, `ScmTrainer`, `SelfForcingVideoTrainer`).
  - `ScoreCriticBackend` (`predict_real_score`, `predict_fake_score`, `update_fake_score`, optional DMD2 `gan_logit` and `update_gan_critic`).
- **Control, MARL, World-Model & Robotics SPIs**:
  - `EnvStep`, `Env`, `VecEnv`, `SyncVecEnv` (lifts `Vec<Box<dyn Env>>` into `VecEnv` with deterministic auto-reset while preserving terminal `step.obs` for exact bootstrapping).
  - `WorldModelUpdateStats` (`dynamics_kl`, `recon_loss`, `reward_loss`, `continue_loss`, `grad_norm`) & `WorldModelBackend` (`update_world_model`, `imagine_rollouts`, `update_actor_critic_imagined`, `act_real`).
  - `MultiAgentEnv` (`reset_multi`, `step_multi`) & `MultiAgentActorCritic` (`act`, `central_value`, `evaluate`, `update_batch`, default `update_agent`).
  - `ActionChunkEnv` (`action_bounds`, `max_action_delta`, `reset_chunk`, `step_chunk`), `ActionChunkPolicy` (`act_chunk`, `value`, `evaluate_chunk`, `update_chunk_policy`), `ChunkWorldImaginer` (`imagine_chunk_transitions`).
- **Off-Policy Replay Buffers (Schaul et al., ICLR 2016, `arXiv:1511.05952`)**:
  - `ReplayBatch` (`indices`, `transitions`, `weights`), `ReplayBuffer` trait (`capacity`, `len`, `push`, `sample`, `update_priorities`).
  - `UniformReplayBuffer`: fixed-capacity ring buffer driven by deterministic Layer-0 `synop_dtype::PhiloxRng` (`RngDomain::DATA_SHUFFLE`).
  - `PrioritizedReplayBuffer`: stratified proportional Prioritized Experience Replay (PER) with priority $p_i = (|\delta_i| + \epsilon)^\alpha$ ($\epsilon = 10^{-5}$), sampling probability $P(i) = p_i / \sum_k p_k$, and normalized importance-sampling bias correction weights:
    $$w_i = \frac{(N \cdot P(i))^{-\beta}}{\max_{j \in \mathcal{B}} (N \cdot P(j))^{-\beta}}, \qquad \alpha, \beta \in [0, 1]$$
    Supports annealing via `set_beta(beta)`.
  - **C99 FFI Exposure (`crates/synop-ffi/src/rl/{replay,adapters}.rs`)**: `synop_rl_uniform_replay_{new,free,capacity,len,push,sample}`, `synop_rl_prioritized_replay_{new,free,capacity,len,push,sample,update_priorities,set_beta}`, `synop_rl_replay_batch_{len,item_info,copy_obs,copy_next_obs,copy_action,free}`, `synop_rl_composite_reward_{new,free,len,add_fn,score_tokens}`, `synop_rl_sync_vec_env_{new,free,num_envs,obs_dim,action_dim,reset_all,step_all}`.

### 2.3 Shared Runtime Weight-Sync, Zero-Copy Reference & Layer 4+5 Bridges (`crates/synop-framework/src/runtime/`)

**Paper Grounding — LoRA Base-Weight Sharing**:
- **Hu et al. (Microsoft, ICLR 2022)** — *LoRA: Low-Rank Adaptation of Large Language Models* (`arXiv:2106.09685`). Because LoRA freezes the base weight matrix $W_0$ and learns additive low-rank updates $\Delta W = B A$, evaluating the frozen reference policy $\pi_{\text{ref}}$ simply disables the active adapter overlay—requiring **0 bytes** of duplicated base-model memory.

| Rust Object | Source File | Mechanism & Role | FFI Exposure |
| :--- | :--- | :--- | :--- |
| `WeightSyncResharder` | `runtime/reshard.rs` | Connects Layer 6 directly to Layer 4 `synop_dist::RolloutLearnerResharder::reshard_learner_to_rollout`, transitioning FSDP/TP sharded learner `DTensor`s into rollout placements (e.g., `Shard(0) -> Replicate`) with zero host copies. | Rust-native (`synop-dist` bridge) |
| `NoOpWeightSync` | `runtime/adapters.rs` | Zero-overhead `WeightSyncPort` for single-process or offline loops returning `backend_tag: "noop"`. | `synop_rl_noop_weight_sync_{new,free,sync}` |
| `CachedRefPolicy` | `runtime/adapters.rs` | `ReferencePolicy` reading pre-computed `ref_log_probs` directly from every `SamplePayload` variant (falling back to behavior log-probs when absent), eliminating redundant reference forward passes. | `synop_rl_cached_ref_policy_{new,free,insert_token_sample,len,lookup}` |
| `LoraDisableRef<F>` | `runtime/adapters.rs` | 0-byte base-copy `ReferencePolicy` backed by `synop_model::AdapterBank::base_weights()`, scoring rollouts against the immutable base `WeightBank` with LoRA/DoRA/Steering disabled. | Rust-native (`synop-model` adapter) |
| `LocalServeRollout` | `runtime/adapters.rs` | Bridges `synop_serve::ServingEngine::generate_rollout_batch` to `RolloutBackend`, mapping `TokenStreamFrame` log-probs and stop flags directly into `TokenRollout` samples. | Rust-native (`synop-serve` adapter) |
| `HotSwapWeightSync` | `runtime/adapters.rs` | Atomic `WeightSyncPort` updating canonical tensors via `WeightBank::cow_replace`, publishing via `WeightHotSwapCoordinator::push_weight_cutover`, and committing with automatic rollback on failure (`backend_tag: "synop_serve_hot_swap"`). | Rust-native (`synop-serve` adapter) |
| `UnifiedHubRolloutBackend` | `runtime/l45_bridge.rs` | `RolloutBackend` backed by Layer 5 `UnifiedRuntimeHub`: performs optional $O(1)$ CoW `StateBank` `fork_branch`/`discard_branch` per sample, auto-resolves `role_tag` to active `AdapterSlot`, and emits `AgenticTrajectory` tagged with `policy_epoch`. | Rust-native (L4+5 hub bridge) |
| `UnifiedHubRefPolicy` | `runtime/l45_bridge.rs` | `ReferencePolicy` invoking `UnifiedRuntimeHub` with `policy_slot: None`, `role_tag: None`, and `metadata["mode"] = "score_ref"` for 0-byte frozen base-weight scoring across all 8 `SamplePayload` variants. | Rust-native (L4+5 hub bridge) |
| `UnifiedHubWeightSync<F>` | `runtime/l45_bridge.rs` | `WeightSyncPort` atomically publishing trained `AdapterSlot` parameters into Layer 4 `AdapterBank` and Layer 5 `WeightHotSwapCoordinator` via `UnifiedRuntimeHub::hot_swap_role_policy`. | Rust-native (L4+5 hub bridge) |
| `SynopPolicyWeightBus` | `runtime/l45_bridge.rs` | Thread-safe (`RwLock`) generation-stamped in-process `WeightSyncPort` rejecting stale generations (`generation < current`) and validating tensor finiteness for multi-worker/MARL sync. | Rust-native (in-process bus) |

---

## 3. Shared RL Mathematical Kernels: Advantages, KL Estimators & Loss Functions

### 3.1 Advantage & Return Estimators (`crates/synop-framework/src/rl/advantage.rs`)

**Verified Papers**:
- **Schulman et al. (UC Berkeley, ICLR 2016)** — *High-Dimensional Continuous Control Using Generalized Advantage Estimation* (`arXiv:1506.02438`)
- **Shao et al. (DeepSeek-AI, 2024)** — *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (`arXiv:2402.03300`)
- **Ahmadian et al. (Cohere For AI, ACL 2024)** — *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs* (`arXiv:2402.14740`)
- **Liu et al. (Sea AI Lab / NUS, 2025)** — *Understanding R1-Zero-Like Training: A Critical Perspective* (`arXiv:2503.20783`, Dr. GRPO)

| Rust Object | Mathematical Definition | Design Role & FFI Exposure |
| :--- | :--- | :--- |
| `GrpoGroupNormalizer` (`standard()`, `dr_grpo()`) | For each prompt group $g$ with rewards $\{r_i\}_{i \in g}$: **Standard GRPO** (`scale_by_std = true`) computes $\hat{A}_i = \dfrac{r_i - \bar{r}_g}{\sigma_g + \epsilon}$ ($\epsilon = 10^{-6}$); **Dr. GRPO** (`scale_by_std = false`) computes $\hat{A}_i = r_i - \bar{r}_g$. | Critic-free relative advantage for LLM, diffusion, video, and audio GRPO. Dr. GRPO removes standard-deviation difficulty bias and prevents incorrect-response length inflation. FFI: `synop_rl_grpo_advantages`, `synop_rl_grpo_normalizer_{new,compute,free}`. |
| `RlooEstimator` | For group size $K \ge 2$ (and $0$ when $K = 1$): $\hat{A}_i = r_i - \dfrac{1}{K - 1} \sum_{j \in g,\, j \neq i} r_j = \dfrac{K}{K - 1}(r_i - \bar{r}_g)$ | Unbiased leave-one-out REINFORCE baseline avoiding self-inclusion bias in small groups. FFI: `synop_rl_rloo_advantages`, `synop_rl_rloo_estimator_{new,compute,free}`. |
| `GaeEstimator` & `GaeOutput` | TD residual $\delta_t = r_t + \gamma (1 - d_t) V(s_{t+1}) - V(s_t)$, backward recursion $\hat{A}_t = \delta_t + \gamma \lambda (1 - d_t) \hat{A}_{t+1}$, value target $R_t = \hat{A}_t + V(s_t)$ (optional batch normalization $(\hat{A}_t - \mu)/(\sigma + 10^{-8})$). | Bias-variance controlled advantage and return target for `PpoTrainer`, `EnvPpoTrainer`, `MappoTrainer`, and `RoboticsChunkPpoTrainer`. FFI: `synop_rl_gae_advantages`, `synop_rl_gae_estimator_{new,compute,free}`. |
| `monte_carlo_returns` | $G_t = r_t + \gamma (1 - d_t) G_{t+1}$ | Exact discounted episode returns for offline evaluation and REINFORCE baselines. FFI: `synop_rl_monte_carlo_returns`. |
| `n_step_td_targets` | $G_t^{(n)} = \sum_{k=0}^{m-1} \gamma^k r_{t+k} + \mathbf{1}_{\text{non-term}}\, \gamma^m V(s_{t+m})$ where $m = \min(n, T - t)$ or early termination step. | Multi-step bootstrapped TD targets for off-policy value critics (DQN/Rainbow/SAC). FFI: `synop_rl_n_step_td_targets`. |

### 3.2 KL Estimators & Masked On-Policy Surrogates (`crates/synop-framework/src/rl/losses/policy.rs`)

**Verified Papers**:
- **Schulman et al. (OpenAI, 2017)** — *Proximal Policy Optimization Algorithms* (`arXiv:1707.06347`)
- **Schulman (2020)** — *Approximating KL Divergence* (`http://joschu.net/blog/kl-approx.html`)
- **Shao et al. (2024)** (`arXiv:2402.03300`) & **DeepSeek-AI (2025)** — *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning* (`arXiv:2501.12948`)
- **Yu et al. (ByteDance Seed / Tsinghua AIR, 2025)** — *DAPO: An Open-Source LLM Reinforcement Learning System at Scale* (`arXiv:2503.14476`)
- **MiniMax (2025)** — *MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention* (`arXiv:2506.13585`, CISPO)
- **Zheng et al. (Qwen Team, Alibaba, 2025)** — *Group Sequence Policy Optimization* (`arXiv:2507.18071`, GSPO)

#### `KlEstimator` (`K1`, `K2`, `K3`) & `kl_divergence`
Let $\Delta = \log \pi_{\text{ref}} - \log \pi_\theta$ (with exponential clamped to $[-20, 20]$ for finite-arithmetic safety):

| Variant | Estimator Formula $\widehat{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$ | Analytical Gradient $\frac{\partial \widehat{\mathrm{KL}}}{\partial \log \pi_\theta}$ | Statistical Properties |
| :--- | :--- | :--- | :--- |
| `KlEstimator::K1` | $-\Delta = \log \pi_\theta - \log \pi_{\text{ref}}$ | $1$ | Unbiased, high variance, can be negative per sample. |
| `KlEstimator::K2` | $\frac{1}{2} \Delta^2 = \frac{1}{2}(\log \pi_\theta - \log \pi_{\text{ref}})^2$ | $\log \pi_\theta - \log \pi_{\text{ref}}$ | Biased, non-negative, low-variance quadratic penalty near $\pi_\theta \approx \pi_{\text{ref}}$. |
| `KlEstimator::K3` *(default)* | $e^{\Delta} - \Delta - 1 = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1$ | $1 - e^{\Delta}$ | Unbiased, strictly non-negative ($\ge 0$), low variance via control variate. |

#### Masked Policy Surrogate Family (`SurrogateObjective`, `PolicyLossOutput`)
Let $\mathcal{M} = \{t : \text{mask}_t \neq 0\}$ be the active token set ($|\mathcal{M}|$ active tokens; masked tokens with $\text{mask}_t = 0$ receive exact `0.0` loss and exact `0.0` gradient), with asymmetric clip bounds $[1 - \epsilon_{\text{low}},\, 1 + \epsilon_{\text{high}}]$ (DAPO Clip-Higher uses $\epsilon_{\text{low}} = 0.2, \epsilon_{\text{high}} = 0.28$ to prevent entropy collapse):

1. **`ppo_clip_loss_masked` / `ppo_clip_loss` / `grpo_loss_masked` / `grpo_loss` (`SurrogateObjective::PpoClip`)**:
   With per-token ratio $\rho_t = \exp(\operatorname{clamp}(\log \pi_\theta(a_t) - \log \pi_{\text{old}}(a_t), -20, 20))$ and $\tilde{\rho}_t = \operatorname{clip}(\rho_t, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})$:
   $$\mathcal{L}_{\text{PPO}} = \frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \Bigl[ -\min(\rho_t \hat{A}_t,\, \tilde{\rho}_t \hat{A}_t) + \beta_{\text{kl}} \widehat{\mathrm{KL}}_t - c_{\text{ent}} (-\log \pi_\theta(a_t)) \Bigr]$$
   Analytical gradient w.r.t. $\log \pi_\theta(a_t)$ ($t \in \mathcal{M}$): zero policy gradient when clipped ($\tilde{\rho}_t \hat{A}_t < \rho_t \hat{A}_t$), else $-\rho_t \hat{A}_t / |\mathcal{M}|$, plus entropy term $+c_{\text{ent}}/|\mathcal{M}|$ and KL derivative $\frac{\beta_{\text{kl}}}{|\mathcal{M}|}\frac{\partial \widehat{\mathrm{KL}}_t}{\partial \log \pi_\theta}$. (`grpo_loss_masked` specializes `ppo_clip_loss_masked` with `entropy_coef = 0.0`.)
2. **`cispo_loss_masked` (`SurrogateObjective::Cispo`, MiniMax-M1)**:
   Clips only the detached importance-sampling weight so clipped tokens preserve non-vanishing gradient (critical for rare reflection/branching tokens in long CoT):
   $$\mathcal{L}_{\text{CISPO}} = \frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \Bigl[ -\operatorname{sg}(\tilde{\rho}_t)\, \hat{A}_t \log \pi_\theta(a_t) + \beta_{\text{kl}} \widehat{\mathrm{KL}}_t \Bigr], \qquad \frac{\partial \mathcal{L}_{\text{CISPO}}}{\partial \log \pi_\theta(a_t)} = \frac{1}{|\mathcal{M}|}\Bigl(-\tilde{\rho}_t \hat{A}_t + \beta_{\text{kl}} \frac{\partial \widehat{\mathrm{KL}}_t}{\partial \log \pi_\theta}\Bigr)$$
3. **`gspo_loss_masked` (`SurrogateObjective::Gspo`, Qwen GSPO)**:
   Replaces noisy token-level importance ratios with the length-normalized geometric sequence importance ratio $s$ over active tokens, eliminating variance accumulation in MoE and long-horizon RL:
   $$\bar{\ell} = \frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} (\log \pi_\theta(a_t) - \log \pi_{\text{old}}(a_t)), \qquad s = e^{\operatorname{clamp}(\bar{\ell}, -20, 20)}, \qquad \hat{A}_{\text{seq}} = \frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \hat{A}_t$$
   $$\mathcal{L}_{\text{GSPO}} = -\min\!\bigl(s \hat{A}_{\text{seq}},\, \operatorname{clip}(s, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})\hat{A}_{\text{seq}}\bigr) + \frac{\beta_{\text{kl}}}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \widehat{\mathrm{KL}}_t$$
   Every active token receives exact uniform sequence policy gradient $-s \hat{A}_{\text{seq}} / |\mathcal{M}|$ when unclipped (else `0.0`) plus its per-token KL derivative.
4. **`surrogate_policy_loss_masked`**: Unified dispatcher selecting `PpoClip`, `Cispo`, or `Gspo` and supporting optional Monte-Carlo entropy bonus across all three objectives.
5. **FFI Exposure**: `synop_rl_kl_divergence`, `synop_rl_ppo_clip_loss`, `synop_rl_grpo_loss`, `synop_rl_grpo_loss_ex`, `synop_rl_ppo_clip_loss_masked`, `synop_rl_cispo_loss_masked`, `synop_rl_gspo_loss_masked`.

### 3.3 Diffusion, Control, Offline, Audio & World-Model RL Loss Kernels (`crates/synop-framework/src/rl/losses/{diffusion_control,multimodal_world}.rs`)

**Verified Papers**: DDPO (`arXiv:2305.13301`), Flow-GRPO (`arXiv:2505.05470`), DanceGRPO (`arXiv:2505.07818`), Double DQN (`arXiv:1509.06461`), SAC (`arXiv:1801.01290`, `arXiv:1812.05905`), TD3 (`arXiv:1802.09477`), CQL (`arXiv:2006.04779`), IQL (`arXiv:2110.06169`), DreamerV3 (`arXiv:2301.04104`).

| Kernel Function | Exact Mathematical Objective & Output | Primary Paper & FFI Symbol |
| :--- | :--- | :--- |
| `ddpo_flow_grpo_loss` | Weighted per-denoising-step clipped surrogate $\sum_t \tilde{w}_t [-\min(\rho_t \hat{A}, \tilde{\rho}_t \hat{A}) + \beta_{\text{kl}} \widehat{\mathrm{KL}}_t]$ with normalized step weights $\tilde{w}_t = w_t / \sum_\tau w_\tau$ and exact `log_prob_grads`. | Black et al. (2024); Liu et al. (2025); Xue et al. (2025). FFI: `synop_rl_ddpo_flow_grpo_loss`. |
| `rvq_multi_codebook_grpo_loss` | Weighted sum of `grpo_loss` over text channel (`text_weight`) and RVQ audio codebooks $q \in \{0,\dots,Q-1\}$ (`codebook_weights`), returning flattened `[text..., cb0..., cb1...]` gradients normalized by total active weight. | Shao et al. (2024); RVQ speech codec LM RL. FFI: `synop_rl_rvq_multi_codebook_grpo_loss`. |
| `double_dqn_huber_loss` | IS-weighted Huber (smooth-$L_1$) Bellman error $\frac{1}{N} \sum_i w_i H_\delta(Q(s_i, a_i) - y_i)$ with threshold $\delta$, returning `(loss, td_errors)` for PER priority updates. | van Hasselt et al. (AAAI 2016, `1509.06461`). FFI: `synop_rl_double_dqn_huber_loss`. |
| `sac_critic_loss` | IS-weighted Bellman MSE $\frac{1}{2N}\sum_i w_i (Q(s_i, a_i) - y_i)^2$, returning `(loss, td_errors)`. | Haarnoja et al. (ICML 2018, `1801.01290`). FFI: `synop_rl_sac_critic_loss`. |
| `sac_actor_loss` | Maximum-entropy policy objective $\frac{1}{N}\sum_i \bigl(\alpha \log \pi(a_i \mid s_i) - \min(Q_1, Q_2)\bigr)$. | Haarnoja et al. (ICML 2018, `1801.01290`). FFI: `synop_rl_sac_actor_loss`. |
| `sac_alpha_loss` | Dual temperature loss $\mathcal{L}(\log \alpha) = -\log \alpha \cdot \frac{1}{N}\sum_i (\log \pi_i + \bar{\mathcal{H}})$ with exact analytical gradient $-\frac{1}{N}\sum_i (\log \pi_i + \bar{\mathcal{H}})$. | Haarnoja et al. (2018, `1812.05905`). FFI: `synop_rl_sac_alpha_loss`. |
| `td3_actor_loss` | Deterministic policy gradient surrogate $-\frac{1}{N} \sum_i Q_1(s_i, \mu_\theta(s_i))$. | Fujimoto, van Hoof & Meger (ICML 2018, `1802.09477`). FFI: `synop_rl_td3_actor_loss`. |
| `cql_conservative_penalty` | Offline OOD value lower-bound regularizer $\alpha_{\text{CQL}} \cdot \frac{1}{N} \sum_i \bigl(\operatorname{logsumexp}_a Q(s_i, a) - Q(s_i, a_i^{\text{data}})\bigr)$. | Kumar et al. (NeurIPS 2020, `2006.04779`). FFI: `synop_rl_cql_conservative_penalty`. |
| `iql_expectile_loss` | In-sample asymmetric expectile regression $\frac{1}{N}\sum_i |\tau - \mathbf{1}(Q_i - V_i < 0)| (Q_i - V_i)^2$ ($\tau \in (0, 1)$), avoiding OOD action queries. | Kostrikov, Nair & Levine (ICLR 2022, `2110.06169`). FFI: `synop_rl_iql_expectile_loss`. |
| `dreamer_lambda_returns` | Imagined $\lambda$-returns $R_t^\lambda = \hat{r}_t + \gamma \hat{c}_t \bigl((1-\lambda) V_{t+1} + \lambda R_{t+1}^\lambda\bigr)$ with continuation probabilities $\hat{c}_t \in [0, 1]$. | Hafner et al. (DreamerV3, `2301.04104`). FFI: `synop_rl_dreamer_lambda_returns`. |
| `world_dynamics_kl_loss` | Free-bits balanced latent dynamics KL $\max\!\bigl(\text{free\_bits},\, \sum_k p_{\text{post},k}(\log p_{\text{post},k} - \log p_{\text{prior},k})\bigr)$. | Hafner et al. (DreamerV3, `2301.04104`). FFI: `synop_rl_world_dynamics_kl_loss`. |

*(Note: DreamerV3's `symlog` / `symexp` transforms live in `synop_math` and are exposed via `synop_rl_symlog` and `synop_rl_symexp` in C99 FFI.)*

---

## 4. Module I: `supervised::` — Supervised Fine-Tuning (1 Live Trainer)

### Trainer 1 — `SftTrainer` (`crates/synop-framework/src/supervised/{sft,losses}.rs`)

- **Paper Citation**: **Ouyang et al. (OpenAI, NeurIPS 2022)** — *Training language models to follow instructions with human feedback* (`arXiv:2203.02155`, Stage 1 Supervised Fine-Tuning).
- **Mathematical Objective & Exact Gradient**:
  Given per-token target log-probabilities $\ell_t = \log \pi_\theta(y_t \mid x, y_{<t})$ and a boolean completion mask $m_t \in \{0, 1\}$ with active count $M = \sum_t m_t > 0$:
  $$\mathcal{L}_{\text{SFT}} = -\frac{1}{M} \sum_{t} m_t \log \pi_\theta(y_t \mid x, y_{<t}), \qquad \frac{\partial \mathcal{L}_{\text{SFT}}}{\partial \ell_t} = \begin{cases} -1/M & \text{if } m_t = 1 \\ 0 & \text{if } m_t = 0 \end{cases}$$
- **Object-by-Object Breakdown**:
  - `sft_masked_ce_loss`: Computes exact completion-masked negative log-likelihood and per-token gradients with `ensure_finite_f32` / `ensure_finite_f64` guards, rejecting empty active masks.
  - `SftConfig`: Wraps `TrainConfig` plus `completion_only: bool` (defaults to `true` so prompt tokens receive zero loss).
  - `SftTrainer<P: PolicyBackend>`: Wraps any `PolicyBackend`, lifecycle `CallbackChain`, and optional `CheckpointPort`. `train_step(&[SftSample])` emits `sft/loss`, `sft/perplexity` ($\exp(\min(\mathcal{L}, 20))$), `sft/active_tokens`, and `train/grad_norm`; `train_batches` drives full multi-step runs with early-stop callback handling.
- **Why `supervised::`**: Pure teacher-forced maximum likelihood with zero preference pairs, zero teacher probability distributions, and zero RL reward/advantage machinery.
- **FFI Exposure**: `synop_rl_sft_masked_ce_loss`, `synop_rl_sft_trainer_{new,step,free}` (`SynopSftTrainerHandle`, `SynopRlSftConfig`).

---

## 5. Module II: `alignment::` — Offline Preference Alignment & Reward Modeling (4 Live Trainers)

### Shared Alignment Loss Kernels (`crates/synop-framework/src/alignment/losses.rs`)

All five static preference and reward-modeling kernels operate in `f64` via `synop_math::{sigmoid_f64, log_sigmoid_f64}` and return analytical gradients with strict finite guards:

1. **`dpo_loss` (`DpoLossKind`, `PreferenceLossOutput`)**:
   Let $h_i = (\log \pi_\theta(y_w) - \log \pi_{\text{ref}}(y_w)) - (\log \pi_\theta(y_l) - \log \pi_{\text{ref}}(y_l))$:
   - **`DpoLossKind::Sigmoid`** (**Rafailov et al., NeurIPS 2023**, `arXiv:2305.18290`): $\mathcal{L} = -\log \sigma(\beta h_i)$, $\frac{\partial \mathcal{L}}{\partial \log \pi_w} = -\beta (1 - \sigma(\beta h_i))/N$.
   - **`DpoLossKind::Cdpo { label_smoothing }`** (**Mitchell, 2023**, `https://ericmitchell.ai/cdpo.pdf`): Conservative DPO under label noise $\epsilon \in [0, 0.49]$: $\mathcal{L} = -(1-\epsilon)\log \sigma(\beta h_i) - \epsilon \log \sigma(-\beta h_i)$, gradient $\beta(\sigma(\beta h_i) - (1-\epsilon))/N$ (vanishes cleanly at target noise ceiling).
   - **`DpoLossKind::Ipo`** (**Azar et al., AISTATS 2024**, `arXiv:2310.12036`): Identity Preference Optimization squared margin loss $\mathcal{L} = \bigl(h_i - \frac{1}{2\beta}\bigr)^2$, gradient $2(h_i - \frac{1}{2\beta})/N$ (prevents deterministic-preference overfitting).
   - **`DpoLossKind::SimPo { gamma }`** (**Meng, Xia & Chen, NeurIPS 2024**, `arXiv:2405.14734`): Reference-free length-normalized margin $\tilde{h}_i = \beta(\bar{\ell}_w - \bar{\ell}_l) - \gamma$, $\mathcal{L} = -\log \sigma(\tilde{h}_i)$ (`ref` log-probs ignored).
2. **`orpo_loss`** (**Hong, Lee & Thorne, EMNLP 2024**, `arXiv:2403.07691`):
   Monolithic reference-free SFT + log-odds ratio over average log-probabilities $\bar{\ell}_w, \bar{\ell}_l < 0$:
   $$\operatorname{log\_odds}(\bar{\ell}) = \bar{\ell} - \log(1 - e^{\bar{\ell}}), \qquad \mathcal{L}_{\text{ORPO}} = -\bar{\ell}_w - \lambda \log \sigma\bigl(\operatorname{log\_odds}(\bar{\ell}_w) - \operatorname{log\_odds}(\bar{\ell}_l)\bigr)$$
   Computes exact chain-rule derivatives using $\frac{d\,\operatorname{log\_odds}(\bar{\ell})}{d\bar{\ell}} = \frac{1}{1 - e^{\bar{\ell}}}$.
3. **`kto_loss`** (**Ethayarajh et al., ICML 2024**, `arXiv:2402.01306`):
   Prospect-theoretic optimization over unpaired binary desirability labels $y_i \in \{\text{desirable}, \text{undesirable}\}$ using batch KL reference point $z_0 = \max\!\bigl(0,\, \frac{1}{N}\sum_j (\log \pi_\theta(x_j) - \log \pi_{\text{ref}}(x_j))\bigr)$:
   $$\mathcal{L}_{\text{KTO}} = \frac{1}{N}\sum_{i=1}^N w_i \bigl(1 - \sigma(s_i \beta (\Delta_i - z_0))\bigr), \qquad (w_i, s_i) = \begin{cases} (\lambda_D, +1) & \text{desirable} \\ (\lambda_U, -1) & \text{undesirable} \end{cases}$$
4. **`bradley_terry_reward_loss`** (**Bradley & Terry, Biometrika 1952**, `DOI: 10.1093/biomet/39.3-4.324`; **Ouyang et al., NeurIPS 2022**, `arXiv:2203.02155`):
   $$\mathcal{L}_{\text{BT}} = -\frac{1}{N} \sum_{i=1}^N \log \sigma(r_w^{(i)} - r_l^{(i)} - m), \qquad \frac{\partial \mathcal{L}_{\text{BT}}}{\partial r_w^{(i)}} = -\frac{1 - \sigma(r_w^{(i)} - r_l^{(i)} - m)}{N}$$
5. **`diffusion_dpo_loss`** (**Wallace et al., CVPR 2024**, `arXiv:2311.12908`):
   ELBO-derived velocity/noise MSE preference margin over flattened latent predictions:
   $$m = -\frac{\beta}{2}\Bigl[(\operatorname{MSE}(\hat{v}_w, v_w^*) - \operatorname{MSE}(\hat{v}_w^{\text{ref}}, v_w^*)) - (\operatorname{MSE}(\hat{v}_l, v_l^*) - \operatorname{MSE}(\hat{v}_l^{\text{ref}}, v_l^*))\Bigr], \qquad \mathcal{L} = -\log \sigma(m)$$
   Returns exact elementwise gradients `(grad_w, grad_l)` w.r.t. $\hat{v}_w$ and $\hat{v}_l$.

### Trainer 2 — `DpoTrainer` (`crates/synop-framework/src/alignment/dpo.rs`)

- **Paper Citations**: DPO (`arXiv:2305.18290`), IPO (`arXiv:2310.12036`), cDPO (`ericmitchell.ai/cdpo.pdf`), SimPO (`arXiv:2405.14734`), ORPO (`arXiv:2403.07691`), KTO (`arXiv:2402.01306`).
- **Object-by-Object Breakdown**:
  - `PreferenceAlgorithm`: Unified enum dispatching `Dpo(DpoLossKind)`, `Orpo { lambda }`, and `Kto { desirable_weight, undesirable_weight }`.
  - `DpoConfig`: `train`, `beta` (default `0.1`), `algorithm`, `length_normalize` (automatically forced `true` for SimPO & ORPO so average log-probabilities match their theoretical derivations).
  - `DpoTrainer<P: PolicyBackend>`: Provides `train_step(&[PreferencePair<TokenRollout>])` for paired algorithms and `train_kto_step(&[KtoSample<TokenRollout>])` for unpaired KTO batches, broadcasting sequence-level gradients evenly across tokens (scaled by `1/L` when length-normalized) and emitting `dpo/{loss,accuracy,margin,chosen_reward,rejected_reward}` or `kto/loss`.
- **Why `alignment::`**: Static offline preference dataset optimization without online rollout exploration or value bootstrapping.
- **FFI Exposure**: `synop_rl_dpo_loss`, `synop_rl_kto_loss`, `synop_rl_orpo_loss`, `synop_rl_dpo_trainer_{new,step,kto_step,free}` (`SynopDpoTrainerHandle`, `SynopRlDpoConfig`).

### Trainer 3 — `RewardTrainer` (`crates/synop-framework/src/alignment/reward.rs`)

- **Paper Citations**: Bradley & Terry (1952, `DOI: 10.1093/biomet/39.3-4.324`); InstructGPT RM (Ouyang et al., NeurIPS 2022, `arXiv:2203.02155`).
- **Object-by-Object Breakdown**:
  - `RewardConfig`: `train`, optional ranking margin `margin: f64` (default `0.0`).
  - `RewardTrainer<P: PolicyBackend>`: Scores `(chosen, rejected)` pairs using the terminal value from `compute_values` (falling back to mean `compute_log_probs` if no scalar value head is attached), applies `bradley_terry_reward_loss`, and logs `rm/{loss,accuracy,margin,chosen_mean,rejected_mean}`.
- **Why `alignment::`**: Trains the static preference scorer consumed by downstream RL trainers, rather than performing policy-gradient RL itself.
- **FFI Exposure**: `synop_rl_bradley_terry_reward_loss`, `synop_rl_reward_trainer_{new,step,free}` (`SynopRewardTrainerHandle`, `SynopRlRewardConfig`).

### Trainer 4 — `DiffusionDpoTrainer` (`crates/synop-framework/src/alignment/diffusion_dpo.rs`)

- **Paper Citation**: **Wallace et al. (Salesforce AI / Stanford, CVPR 2024)** — *Diffusion Model Alignment Using Direct Preference Optimization* (`arXiv:2311.12908`).
- **Object-by-Object Breakdown**:
  - `DiffusionDpoConfig`: `train`, `beta` (default `100.0`; typically `500..5000` for unnormalized DDPM noise MSE, `1..10` for normalized flow velocity).
  - `DiffusionDpoTrainer<P: PolicyBackend>`: Evaluates `PreferencePair<DenoisingTrajectory>` for both image (`T = 1`) and video (`T > 1`) latents via `diffusion_dpo_loss`, logging `diffusion_dpo/{loss,margin,accuracy}`.
- **Why `alignment::`**: Offline denoising preference alignment over paired winning/losing trajectories with zero SDE policy-gradient exploration.
- **FFI Exposure**: `synop_rl_diffusion_dpo_loss`, `synop_rl_diffusion_dpo_trainer_{new,step,free}` (`SynopDiffusionDpoTrainerHandle`, `SynopRlDiffusionDpoConfig`).

### Trainer 5 — `AudioLmDpoTrainer` (`crates/synop-framework/src/alignment/audio_dpo.rs`)

- **Paper Citation**: **Zhang et al. (Fudan University, NeurIPS 2024)** — *SpeechAlign: Aligning Speech Generation to Human Preferences* (`arXiv:2404.05600`).
- **Object-by-Object Breakdown**:
  - `AudioLmDpoConfig`: `train`, `beta`, `loss_kind: DpoLossKind`, `text_weight`, `codebook_weights` (default `[1.0, 0.5, 0.25, 0.25]` prioritizing semantic codebook 0 over fine acoustic layers), `length_normalize`.
  - `AudioLmDpoTrainer<P: PolicyBackend>`: Unflattens joint text + multi-codebook RVQ log-probabilities (`AudioLmRollout`), reduces each stream into a weighted scalar score with exact per-element chain-rule factors, applies `dpo_loss`, and pushes back exact per-codebook gradients.
- **Why `alignment::`**: Static preference optimization over paired codec/speech rollouts.
- **FFI Exposure**: `synop_rl_audio_lm_dpo_trainer_{new,step,free}` (`SynopAudioLmDpoTrainerHandle`, `SynopRlAudioLmDpoConfig`).

---

## 6. Module III: `distill::` — Knowledge, Depth, Diffusion/Flow, Video/World, Audio & Direct-Reward Distillation (11 Live Trainers)

### Shared Distillation Loss Kernels (`crates/synop-framework/src/distill/losses.rs`)

| Kernel / Type | Mathematical Objective & Analytical Gradient | Primary Paper & FFI Symbol |
| :--- | :--- | :--- |
| `OpdDivergenceKind` & `OpdLossOutput` | 4 divergence families: `ForwardKl`, `ReverseKl`, `GeneralizedJsd { beta }`, `SkewKl { alpha }`. | Agarwal et al. (2024); Gu et al. (2024); Ko et al. (2024). |
| `opd_divergence_loss` | RPC-friendly scalar sampled log-prob divergence (no full-vocab logits needed): K3 reverse KL $e^{\ell_t - \ell_s} - (\ell_t - \ell_s) - 1$, importance-weighted forward KL surrogate, log-space mixture JSD, and skewed reverse KL. | Same as above. FFI: `synop_rl_opd_divergence_loss`, `synop_rl_opd_divergence_loss_ex`. |
| `opd_hybrid_advantage` | Dense+sparse hybrid token advantage $A_t = w_{\text{rl}} A_{\text{rl}} + w_{\text{opd}} \operatorname{clamp}(\log \pi_T(a_t) - \log \pi_S(a_t), -10, 10)$. | Hybrid GKD / RLVR supervision. FFI: `synop_rl_opd_hybrid_advantage`. |
| `dmd_score_matching_grad` | Normalized DMD score difference $g = w_t (s_{\text{fake}} - s_{\text{real}}) / (D \cdot \max(\operatorname{mean}|x_{\text{fake}} - s_{\text{real}}|, 10^{-4}))$ with proxy loss $\frac{1}{2D}\|s_{\text{fake}} - s_{\text{real}}\|_2^2$. | Yin et al. (CVPR 2024 `2311.18828`; NeurIPS 2024 `2405.14867`). FFI: `synop_rl_dmd_score_matching_grad`. |
| `fake_score_denoising_loss` | Weighted MSE $w \cdot \frac{1}{D}\|s_{\text{fake}} - x_{\text{target}}\|_2^2$ updating the online fake score critic. | DMD / DMD2. FFI: `synop_rl_fake_score_denoising_loss`. |
| `dmd2_gan_critic_loss` / `dmd2_gan_generator_loss` | Non-saturating GAN losses: $\mathcal{L}_D = \operatorname{mean}(-\log\sigma(d_{\text{real}}) - \log\sigma(-d_{\text{fake}}))$, $\mathcal{L}_G = \operatorname{mean}(-\log\sigma(d_{\text{fake}}))$. | DMD2 (`2405.14867`). FFI: `synop_rl_dmd2_gan_critic_loss`, `synop_rl_dmd2_gan_generator_loss`. |
| `dmd_regression_anchor_loss` | Paired teacher ODE anchor $\frac{w}{2D}\|x_{\text{fake}} - x_{\text{anchor}}\|_2^2$ with gradient $w(x_{\text{fake}} - x_{\text{anchor}})/D$. | DMD (`2311.18828`). FFI: `synop_rl_dmd_regression_anchor_loss`. |
| `scm_consistency_loss` | Pseudo-Huber consistency loss $\frac{w}{D}\sum_i \bigl(\sqrt{(y_i - \hat{y}_i)^2 + c^2} - c\bigr)$ with gradient $\frac{w}{D}\frac{y_i - \hat{y}_i}{\sqrt{(y_i - \hat{y}_i)^2 + c^2}}$. | Lu & Song (ICLR 2025 `2410.11081`). FFI: `synop_rl_scm_consistency_loss`. |
| `refl_direct_reward_loss` | $-w_r R(\hat{x}) + \frac{w_a}{D}\|\hat{x} - \hat{x}_{\text{anchor}}\|_2^2$ returning anchor MSE gradients combined with $-w_r \nabla_{\hat{x}} R$. | Xu et al. (2023 `2304.05977`); Clark et al. (2024 `2309.17400`). FFI: `synop_rl_refl_direct_reward_loss`. |
| `video_temporal_consistency_loss` | $w_1 \operatorname{mean}\|z_{t+1} - z_t\|_2^2 + w_2 \operatorname{mean}\|z_{t+1} - 2 z_t + z_{t-1}\|_2^2$ (1st-order motion smoothness + 2nd-order anti-flicker). | Video distillation & RL shaping. FFI: `synop_rl_video_temporal_consistency_loss`. |
| `audio_text_alignment_loss` | Quadratic penalty on duplex alignment spans whose frames-per-token ratio drifts outside $[\rho_{\min}, \rho_{\max}]$. | Duplex Speech LM alignment. FFI: `synop_rl_audio_text_alignment_loss`. |

### Trainer 6 — `OpdTrainer` (`crates/synop-framework/src/distill/opd.rs`)

- **Paper Citations**: **Agarwal et al. (Google DeepMind, ICLR 2024)** — *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* (`arXiv:2306.13649`, GKD); **Gu et al. (ICLR 2024)** — *MiniLLM* (`arXiv:2306.08543`); **Ko et al. (ICML 2024)** — *DistiLLM* (`arXiv:2402.03898`).
- **Mathematical Objective**: Generates on-policy student trajectories via `RolloutBackend`, scores them under frozen `TeacherPolicy`, minimizes $w_{\text{distill}} D(\pi_S, \pi_T)$ (`opd_divergence_loss`), and optionally blends hybrid OPD + RLVR via `opd_hybrid_advantage` and clipped `grpo_loss` when `rl_weight > 0`.
- **Objects**: `OpdConfig`, `OpdTrainer<P: PolicyBackend>` (with optional `RewardFn`, `WeightSyncPort`, `Callback`).
- **Why `distill::`**: Core learning signal is teacher-student distribution divergence on self-generated rollouts.
- **FFI Exposure**: `synop_rl_opd_trainer_{new,step,free}` (`SynopOpdTrainerHandle`, `SynopRlOpdConfig`).

### Trainer 7 — `DepthDistillationTrainer` (`crates/synop-framework/src/distill/depth_distillation.rs`)

- **Paper Citations**: **Hinton, Vinyals & Dean (2015)** — *Distilling the Knowledge in a Neural Network* (`arXiv:1503.02531`); **Elhoushi et al. (Meta FAIR, ACL 2024)** — *LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding* (`arXiv:2404.16710`); **Geiping et al. (2025)** — *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* (`arXiv:2502.05171`); **Leviathan, Kalman & Matias (Google Research, ICML 2023)** — *Fast Inference from Transformers via Speculative Decoding* (`arXiv:2211.17192`).
- **Mathematical Objective & Exact Analytical Gradients**:
  For student logits $z_S$ at loop depth $k$, frozen teacher logits $z_T$ at depth $k'$ ($k+1$ in `Ladder`, $K_{\max}$ in `TopTeacher`), optional frozen anchor logits $z_A$, optional ground-truth token $y$, and temperature $T > 0$:
  $$\mathcal{L} = w_{\text{kl}}\, T^2 D\!\left(p_T^{(T)},\, p_S^{(T)}\right) + w_{\text{ce}}\left(-\log p_S^{(1)}(y)\right) + w_{\text{anc}}\,\mathrm{KL}\!\left(p_A^{(1)} \,\|\, p_S^{(1)}\right)$$
  Full-vocabulary exact analytical gradients are computed in `f64` for all four `OpdDivergenceKind` variants (`ForwardKl`: $T(p_S^{(T)} - p_T^{(T)})$; `ReverseKl`: $T p_S^{(T)} [(\log p_S^{(T)} - \log p_T^{(T)}) - \mathrm{KL}]$; exact `GeneralizedJsd` and `SkewKl` softmax-Jacobian derivatives). Simultaneously computes the exact theoretical 1-token self-speculative acceptance probability for `loop_draft` (Leviathan et al., 2023):
  $$\alpha_{\text{accept}} = \sum_{v \in V} \min\!\left(p_T^{(1)}(v),\, p_S^{(1)}(v)\right) = 1 - \frac{1}{2}\sum_{v \in V} \left|p_T^{(1)}(v) - p_S^{(1)}(v)\right| \in [0, 1]$$
- **Objects**: `DepthDistillationMode` (`Ladder`, `TopTeacher`), `DepthDistillationConfig`, `DepthDistillationStepOutput`, `DepthDistillationBatchReport`, `depth_ladder_schedule`, `depth_distillation_step`, `DepthDistillationTrainer` (`step_multi_depth`, running `per_depth_mean_kl` and `per_depth_mean_accept_prob`).
- **Why `distill::`**: Pure intra-model depth-to-depth knowledge distillation with stop-gradient on deeper teacher loops.
- **FFI Exposure**: `synop_distill_depth_step` (`SynopDepthDistillationResult`, `SYNOP_DISTILL_MODE_*`, `SYNOP_DISTILL_DIV_*`).

### Trainer 8 — `DmdTrainer` (`crates/synop-framework/src/distill/dmd.rs`)

- **Paper Citations**: **Yin et al. (MIT / Adobe, CVPR 2024)** — *One-step Diffusion with Distribution Matching Distillation* (`arXiv:2311.18828`); **Yin et al. (NeurIPS 2024)** — *Improved Distribution Matching Distillation for Fast Image Synthesis* (`arXiv:2405.14867`, DMD2); **Liu, Gong & Liu (ICLR 2023)** — *Rectified Flow* (`arXiv:2209.03003`).
- **Mathematical Objective**: Implements the two-time-scale DMD2 loop: (1) generates $x_{\text{fake}} = G_\theta(z, c, 1)$ and re-noises via rectified-flow interpolation $x_t = (1-t)x_{\text{fake}} + t\epsilon$; (2) runs `fake_score_steps_per_gen_step` online `ScoreCriticBackend` denoising updates (`fake_score_denoising_loss`); (3) runs optional DMD2 GAN discriminator updates (`dmd2_gan_critic_loss`/`dmd2_gan_generator_loss`) when `real_sample` is provided; (4) updates `GeneratorBackend` with `dmd_score_matching_grad` plus optional `dmd_regression_anchor_loss`.
- **Objects**: `DmdBatchItem`, `DmdConfig`, `DmdTrainer<G: GeneratorBackend, S: ScoreCriticBackend>`.
- **Why `distill::`**: Distills multi-step pretrained diffusion teachers into 1-step/few-step generators by matching marginal score functions.
- **FFI Exposure**: `synop_rl_dmd_trainer_{new,step,free}` (`SynopDmdTrainerHandle`, `SynopRlDmdConfig`) plus all 5 DMD/DMD2 loss kernels.

### Trainer 9 — `ScmTrainer` (`crates/synop-framework/src/distill/scm.rs`)

- **Paper Citation**: **Lu & Song (OpenAI, ICLR 2025)** — *Simplifying, Stabilizing and Scaling Continuous-Time Consistency Models* (`arXiv:2410.11081`, sCM / TrigFlow).
- **Mathematical Objective**: Maps clean latent $x_0$ and noise $\epsilon$ along the TrigFlow spherical trajectory $x_t = \cos(\frac{\pi}{2} t)\,x_0 + \sin(\frac{\pi}{2} t)\,\epsilon$, enforcing self-consistency $G_\theta(x_{t_{\text{hi}}}, c, t_{\text{hi}}) \approx \operatorname{sg}(G_\theta(x_{t_{\text{lo}}}, c, t_{\text{lo}}))$ (exact $x_0$ boundary at $t_{\text{lo}} \le 10^{-4}$) via Pseudo-Huber `scm_consistency_loss` scaled by linear tangent warmup $\min(1, (\text{step}+1)/\text{tangent\_warmup\_steps})$.
- **Objects**: `ScmBatchItem`, `ScmConfig`, `ScmTrainer<G: GeneratorBackend>`.
- **Why `distill::`**: Continuous-time consistency distillation for 1-to-2 step sampling without rewards or MDP value functions.
- **FFI Exposure**: `synop_rl_scm_consistency_loss`, `synop_rl_scm_trainer_{new,step,free}` (`SynopScmTrainerHandle`, `SynopRlScmConfig`).

### Trainer 10 — `MeanFlowTrainer` (`crates/synop-framework/src/distill/mean_flow.rs`)

- **Paper Citation**: **Geng et al. (CMU / MIT, NeurIPS 2025)** — *Mean Flows for One-step Generative Modeling* (`arXiv:2505.13447`).
- **Mathematical Objective & Exact Analytical Potential**:
  Over any interval $[r, t] \subseteq [0, 1]$, constructs the stop-gradient average-velocity target (with optional JVP $L_2$-norm clipping):
  $$u_{\text{tgt}} = \operatorname{sg}\!\left(v_t - (t - r)\,\mathrm{JVP}\!\left(\frac{du}{dt}\right)\right), \qquad w = \operatorname{sg}\!\left(\frac{1}{(\|u_{\text{pred}} - u_{\text{tgt}}\|_2^2 + c)^p}\right)$$
  $$\mathcal{L} = w \cdot \frac{1}{D}\|u_{\text{pred}} - u_{\text{tgt}}\|_2^2, \qquad \frac{\partial \Phi_p}{\partial u_{\text{pred}, i}} = w \cdot \frac{2}{D}(u_{\text{pred}, i} - u_{\text{tgt}, i})$$
  Also computes the exact antiderivative smooth potential `effective_potential_loss` ($\frac{1}{D}\ln(1 + \|e\|_2^2/c)$ at $p = 1$, or $\frac{1}{D}\frac{(\|e\|_2^2 + c)^{1-p} - c^{1-p}}{1-p}$ for $p \neq 1$) and `one_step_nfe_residual` ($\sqrt{\operatorname{MSE}}$).
- **Objects**: `MeanFlowConfig`, `MeanFlowStepOutput`, `mean_flow_step`, `mean_flow_fixed_weight_surrogate`, `MeanFlowTrainer` (`step_mean_flow`).
- **Why `distill::`**: Direct 1-NFE flow-field average-velocity identity distillation.
- **FFI Exposure**: `synop_mean_flow_step` (`SynopMeanFlowResult`).

### Trainer 11 — `ShortcutScfmTrainer` (`crates/synop-framework/src/distill/shortcut_scfm.rs`)

- **Paper Citations**: **Frans et al. (UC Berkeley, ICLR 2025)** — *One Step Diffusion via Shortcut Models* (`arXiv:2410.12557`); **Yang et al. (2024)** — *Consistency Flow Matching: Defining Straight Flows with Velocity Consistency* (`arXiv:2407.02398`); **Lipman et al. (Meta AI, ICLR 2023)** — *Flow Matching for Generative Modeling* (`arXiv:2210.02747`).
- **Mathematical Objective**:
  Computes Euler midpoint $x_{t+d} = x_t + d\, s_1$ (`shortcut_midpoint_state`), dyadic step sizes $\{2^{-K}, \dots, 2^{-1}\}$ (`shortcut_step_sizes`), stop-gradient self-consistency target $s_{\text{tgt}} = \frac{1}{2}(s_1 + s_2)$, and combines three exact analytical MSE terms:
  $$\mathcal{L} = \frac{w_{\text{sc}}}{D}\|s_{2d} - s_{\text{tgt}}\|_2^2 + \frac{w_{\text{fm}}}{D}\|s_{\text{base}} - v_{\text{true}}\|_2^2 + \frac{4 d^2 w_{\text{cum}}}{D}\|s_{2d} - s_{\text{cum}}\|_2^2$$
  returning exact analytical gradients `d_s_2d` and optional `d_s_base`.
- **Objects**: `ShortcutScfmConfig`, `ShortcutScfmStepOutput`, `shortcut_midpoint_state`, `cumulative_velocity_from_steps`, `shortcut_step_sizes`, `shortcut_scfm_step`, `ShortcutScfmTrainer` (`step_shortcut`).
- **Why `distill::`**: Pure step-size-conditioned velocity self-consistency distillation.
- **FFI Exposure**: `synop_shortcut_scfm_step` (`SynopShortcutScfmResult`).

### Trainer 12 — `AudioLmOpdTrainer` (`crates/synop-framework/src/distill/audio_opd.rs`)

- **Paper Citations**: GKD (`arXiv:2306.13649`), MiniLLM (`arXiv:2306.08543`).
- **Mathematical Objective**: Unflattens `AudioLmRollout` into text + $Q$ RVQ codebook streams and supports two regimes (`AudioLmOpdMode`):
  - `SpeechToSpeech`: Applies weighted `opd_divergence_loss` across both text and all $Q$ RVQ codebooks against a full Audio LM teacher.
  - `TextTeacherToAudioStudent`: Cross-modal OPD where a text-only LLM teacher supervises the text/semantic stream (`text_weight`) while an acoustic `ReferencePolicy` anchors RVQ codebooks via reverse-KL (`acoustic_anchor_weight`) to preserve voice naturalness and speaker identity.
- **Objects**: `AudioLmOpdMode`, `AudioLmOpdConfig`, `AudioLmOpdTrainer<P: PolicyBackend>`.
- **Why `distill::`**: On-policy cross-modal/speech knowledge distillation driven by teacher log-probabilities.
- **FFI Exposure**: `synop_rl_audio_lm_opd_trainer_{new,step,free}` (`SynopAudioLmOpdTrainerHandle`, `SynopRlAudioLmOpdConfig`).

### Trainer 13 — `OfflineStreamingConsistencyTrainer` (`crates/synop-framework/src/distill/asr_consistency.rs`)

- **Paper Citation**: **Yu et al. (Google, ICLR 2021)** — *Dual-mode ASR: Unify and Improve Streaming ASR with Full-context Modeling* (`arXiv:2010.06030`).
- **Mathematical Objective**:
  Distills full-context offline ASR teacher frame logits $z_{T,f}$ into low-latency chunked streaming student logits $z_{S,f}$ over active frames $f \in \mathcal{F}_{\text{act}}$:
  $$\mathcal{L} = w_{\text{distill}} \frac{T^2}{|\mathcal{F}_{\text{act}}|} \sum_{f \in \mathcal{F}_{\text{act}}} D\!\left(p_{T,f}^{(T)},\, p_{S,f}^{(T)}\right) + w_{\text{ce}} \frac{1}{|\mathcal{F}_{\text{lbl}}|} \sum_{f \in \mathcal{F}_{\text{lbl}}} \bigl(-\log p_{S,f}^{(1)}(y_f)\bigr)$$
  Computes exact per-frame analytical gradients `d_student_logits[frame][vocab]`, overall `top1_agreement`, and optional CTC `non_blank_top1_agreement` (excluding `blank_token_id`).
- **Objects**: `AsrConsistencyConfig`, `AsrConsistencyStepOutput`, `asr_consistency_sequence_step`, `asr_consistency_frame_step`, `OfflineStreamingConsistencyTrainer` (`step_sequence`, `step_frame`).
- **Why `distill::`**: In-place offline-to-streaming acoustic distillation with zero RL exploration.
- **FFI Exposure**: Rust-native in `synop-framework::distill` (reuses `OpdDivergenceKind`).

### Trainer 14 — `SelfForcingVideoTrainer` (`crates/synop-framework/src/distill/self_forcing.rs`)

- **Paper Citations**: **Huang et al. (Adobe Research / UT Austin, NeurIPS 2025)** — *Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion* (`arXiv:2506.08009`); **Chen et al. (MIT, NeurIPS 2024)** — *Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion* (`arXiv:2407.01392`).
- **Mathematical Objective**: Eliminates autoregressive exposure bias by rolling out $K$ causal chunks conditioned on the student's **own previously generated chunks** (`build_causal_cond`), running online fake-score critic denoising on self-rolled chunks, applying causal `dmd_score_matching_grad` with optional trailing-chunk gradient truncation (`grad_horizon_chunks`), and adding cross-chunk seam continuity gradients $2 w_{\text{seam}} (x_k - x_{k-1})/D$ alongside `video_temporal_consistency_loss`.
- **Objects**: `SelfForcingVideoItem`, `SelfForcingConfig`, `SelfForcingVideoTrainer<G: GeneratorBackend, S: ScoreCriticBackend>`.
- **Why `distill::`**: Causal score-matching distillation over self-rolled video trajectories.
- **FFI Exposure**: `synop_rl_self_forcing_video_trainer_{new,step,free}` (`SynopSelfForcingVideoTrainerHandle`, `SynopRlSelfForcingConfig`).

### Trainer 15 — `CausVidWorldDistillTrainer` (`crates/synop-framework/src/distill/causvid.rs`)

- **Paper Citations**: **Yin et al. (MIT / Adobe, CVPR 2025)** — *From Slow Bidirectional to Fast Autoregressive Video Diffusion Models* (`arXiv:2412.07772`, CausVid); **Huang et al. (2025)** — *Vid2World: Crafting Video Diffusion Models to Interactive World Models* (`arXiv:2505.14357`).
- **Mathematical Objective**:
  Distills a bidirectional teacher into a causal action-conditioned world model across $T$ frames with normalized weights $w_f$ (explicit or geometric `frame_weight_decay^f`):
  - **Score / DMD distillation**: effective target $s_{\text{eff}, f} = s_{\text{teach}, f} - w_{\text{dmd}}\frac{s_{\text{fake}, f} - s_{\text{teach}, f}}{\text{norm}_f}$, loss $\ell_{\text{sm}}(f) = \frac{1}{D}\|s_{\text{stud}, f} - s_{\text{eff}, f}\|_2^2$.
  - **Action-guidance consistency** (`ActionGuidanceScores`): aligns student action delta to scaled teacher action delta:
    $$\ell_{\text{act}}(f) = \frac{1}{D}\left\|(s_{\text{stud}, f} - s_{\text{stud,uncond}, f}) - \gamma_a (s_{\text{teach}, f} - s_{\text{teach,uncond}, f})\right\|_2^2$$
  Returns exact analytical gradients `d_student_score` and `d_student_uncond_score`.
- **Objects**: `CausVidConfig`, `ActionGuidanceScores<'a>`, `CausVidStepOutput`, `causvid_world_distill_step`, `CausVidWorldDistillTrainer` (`step_world_distill`).
- **Why `distill::`**: Bidirectional-to-causal score matching and CFG/action-guidance distillation.
- **FFI Exposure**: Rust-native in `synop-framework::distill`.

### Trainer 16 — `ReflTrainer` (`crates/synop-framework/src/distill/refl.rs`)

- **Paper Citations**: **Xu et al. (Tsinghua / Zhipu AI, NeurIPS 2023)** — *ImageReward: Learning and Evaluating Human Preferences for Text-to-Image Generation* (`arXiv:2304.05977`, ReFL); **Clark et al. (Google DeepMind, ICLR 2024)** — *Directly Fine-Tuning Diffusion Models on Differentiable Rewards* (`arXiv:2309.17400`, DRaFT).
- **Mathematical Objective**: Backpropagates analytical reward gradients directly through the last `trunc_backprop_steps` (DRaFT-$K$) via `DifferentiableReward::score_and_grad`, combining $-w_r \nabla_{\hat{v}} R$ with pretrained velocity/noise anchor MSE gradients from `refl_direct_reward_loss`.
- **Objects**: `DifferentiableReward` trait, `ReflConfig`, `ReflTrainer<P: PolicyBackend>`.
- **Why `distill::`**: Uses direct analytical differentiation through a differentiable reward model + anchor regression rather than stochastic RL policy gradients or importance sampling.
- **FFI Exposure**: `synop_rl_refl_direct_reward_loss`, `synop_rl_refl_trainer_{new,step,free}` (`SynopReflTrainerHandle`, `SynopRlReflConfig`).

---

## 7. Module IV: `rl::` — Pure Reinforcement Learning (15 Live Trainers across 8 Domains)

### 7.1 LLM On-Policy Policy Gradients, Agentic RLVR & Cascade RL (4 Trainers)

#### Trainer 17 — `PpoTrainer` (`crates/synop-framework/src/rl/trainers/llm/ppo.rs`)
- **Paper Citations**: PPO (Schulman et al., 2017, `arXiv:1707.06347`); GAE (Schulman et al., ICLR 2016, `arXiv:1506.02438`); InstructGPT RLHF (Ouyang et al., NeurIPS 2022, `arXiv:2203.02155`).
- **Mathematical Objective**: Shapes per-token rewards $r_t = -\beta_{\text{kl}} \widehat{\mathrm{KL}}_t + \mathbf{1}_{t=T-1} R_{\text{seq}}$, computes normalized per-sequence `GaeEstimator` advantages and value targets $R_t$, and executes `ppo_epochs` iterations minimizing $\mathcal{L}_{\text{PPO}} + c_{\text{vf}} \cdot \frac{1}{2T}\sum_t (V_\theta(s_t) - R_t)^2$.
- **Objects**: `PpoConfig`, `PpoTrainer<P: PolicyBackend>` (with optional `ReferencePolicy`, `WeightSyncPort`, `Callback`).
- **Why `rl::`**: Canonical on-policy actor-critic RLHF with online rollouts, critic value regression, and GAE.
- **FFI Exposure**: `synop_rl_ppo_trainer_{new,step,free}` (`SynopPpoTrainerHandle`, `SynopRlPpoConfig`).

#### Trainer 18 — `GrpoTrainer` (`crates/synop-framework/src/rl/trainers/llm/grpo.rs`)
- **Paper Citations**: DeepSeekMath (`arXiv:2402.03300`), DeepSeek-R1 (`arXiv:2501.12948`), Dr. GRPO (`arXiv:2503.20783`), DAPO (`arXiv:2503.14476`), RLOO (`arXiv:2402.14740`), CISPO / MiniMax-M1 (`arXiv:2506.13585`), GSPO (`arXiv:2507.18071`).
- **Mathematical Objective**: Generates `group_size` rollouts per prompt, optionally drops zero-variance groups (`drop_zero_std_groups` when $\sigma_g < 10^{-6}$, DAPO dynamic sampling), computes group-relative advantages (`GrpoAdvantageKind::{StandardGrpo, DrGrpo, Rloo}`), and runs `ppo_epochs` masked surrogate steps via `surrogate_policy_loss_masked` (`PpoClip`, `Cispo`, or `Gspo`). Supports `Tokens`, `Agentic`, `Denoising`, `Video`, and `AudioLm` payloads uniformly.
- **Objects**: `GrpoAdvantageKind`, `GrpoConfig`, `GrpoTrainer<P: PolicyBackend>` (`train_step`, `train_prompt_batches`, optional `CheckpointPort` & `WeightSyncPort`).
- **Why `rl::`**: Critic-free online group-relative RLVR policy optimization.
- **FFI Exposure**: `synop_rl_grpo_trainer_{new,step,free}` (`SynopGrpoTrainerHandle`, `SynopRlGrpoConfig`) plus `synop_rl_grpo_loss`, `synop_rl_grpo_loss_ex`, `synop_rl_cispo_loss_masked`, `synop_rl_gspo_loss_masked`.

#### Trainer 19 — `AgenticGrpoTrainer` (`crates/synop-framework/src/rl/trainers/llm/agentic_grpo.rs`)
- **Paper Citations**: **Jin et al. (UIUC et al., 2025)** — *Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning* (`arXiv:2503.09516`); **Feng et al. (ByteDance Seed, 2025)** — *ReTool: Reinforcement Learning for Strategic Tool Use in LLMs* (`arXiv:2504.11536`); DAPO (`arXiv:2503.14476`); CISPO (`arXiv:2506.13585`); GSPO (`arXiv:2507.18071`).
- **Mathematical Objective**: Extends GRPO for multi-turn tool-use and multi-agent role graphs (`AgenticTrajectory`):
  1. **Staleness / Policy-Lag Guard**: Filters trajectories whose generation lag $\text{gen}_{\text{policy}} - \text{gen}_{\text{traj}} > \text{max\_policy\_lag}$.
  2. **Strict Environment Token Masking**: Enforces exact `0.0` loss and gradient on `<tool_response>` tokens (`loss_mask[t] == 0`).
  3. **Hierarchical Process + Outcome Credit Assignment**: Computes backward-discounted per-turn process returns $G_k^{\text{turn}} = r_k^{\text{turn}} + \gamma_{\text{turn}} G_{k+1}^{\text{turn}}$ across `turn_spans()` and assigns each active token in turn $k$ the blended advantage $\hat{A}_{k,t} = \hat{A}_{\text{outcome}} + w_{\text{turn}} G_k^{\text{turn}}$, optimized with DAPO Clip-Higher (`clip_low = 0.2, clip_high = 0.28`) and selectable `SurrogateObjective`.
- **Objects**: `AgenticGrpoConfig`, `AgenticGrpoTrainer<P: PolicyBackend>` (`train_step`, `train_prompt_batches`), logging `agentic/{active_token_fraction,masked_tokens,active_groups,dropped_zero_std_groups,dropped_stale_samples,mean_turns,max_policy_lag,unique_roles}`.
- **Why `rl::`**: Multi-turn environment-interactive agentic RLVR with off-policy lag guards and process-reward credit assignment.
- **FFI Exposure**: Rust-native stateful orchestrator in `synop-framework::rl`; underlying masked surrogate kernels (`synop_rl_ppo_clip_loss_masked`, `synop_rl_cispo_loss_masked`, `synop_rl_gspo_loss_masked`) are exposed in C99 FFI.

#### Trainer 20 — `CascadeRlOrchestrator` (`crates/synop-framework/src/rl/trainers/llm/cascade_rl.rs`)
- **Paper Citation**: **Wang et al. (Shanghai AI Laboratory, 2025)** — *InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency* (`arXiv:2508.18265`, Cascade RL).
- **Mathematical Objective**: Orchestrates a coarse-to-fine two-stage RL pipeline under a single cumulative KL budget $B_{\text{total}}$:
  1. **Stage 1 (`CascadeRlStage::OfflinePreference`)**: Calls `alignment::losses::dpo_loss` while accounting per-step KL expenditure via `kl_divergence`.
  2. **Explicit KL Budget Handoff (`CascadeKlHandoff`)**: Triggered by `CascadeTransitionPolicy::{Either, Both}` over `min_offline_steps`, `target_margin`, `max_offline_steps`, or Stage 1 KL cap $B_{\text{total}} \cdot f_{\text{off}}$ (or manually via `force_transition_to_online`). Transfers $B_{\text{on}} = \max(0, B_{\text{total}} - \mathrm{KL}_{\text{off}})$ and tightens initial Stage 2 penalty $\beta_{\text{on}} = \min\!\bigl(\beta_{\max},\, \beta_{\text{init}} \cdot \frac{B_{\text{on,nom}}}{\max(B_{\text{on}}, 10^{-6})}\bigr)$ whenever Stage 1 overspends.
  3. **Stage 2 (`CascadeRlStage::OnlineGrpo`)**: Executes `grpo_loss_masked` (standard or Dr. GRPO) with dynamic $\beta_{\text{on}}$ tightening once remaining budget falls below $0.5 B_{\text{on}}$.
- **Objects**: `CascadeRlStage`, `CascadeTransitionPolicy`, `CascadeRlConfig`, `CascadeKlHandoff`, `CascadeOfflineStepOutput`, `CascadeOnlineStepOutput`, `CascadeRlTelemetry`, `CascadeRlOrchestrator` (`step_offline_preference`, `force_transition_to_online`, `step_online_grpo`, `telemetry`).
- **Why `rl::`**: Governs an end-to-end online RL curriculum whose KL-budgeted state machine drives Stage 2 online GRPO.
- **FFI Exposure**: Rust-native orchestrator over FFI-exposed `synop_rl_dpo_loss` and `synop_rl_grpo_loss_ex`.

---

### 7.2 Image & Video Diffusion / Flow RL (2 Trainers)

#### Trainer 21 — `FlowGrpoTrainer` & GRPO-Guard (`crates/synop-framework/src/rl/trainers/diffusion/flow_grpo.rs`)
- **Paper Citations**: **Black et al. (UC Berkeley, ICLR 2024)** — *Training Diffusion Models with Reinforcement Learning* (`arXiv:2305.13301`, DDPO); **Liu et al. (NeurIPS 2025)** — *Flow-GRPO: Training Flow Matching Models via Online RL* (`arXiv:2505.05470`); **Xue et al. (2025)** — *DanceGRPO: Unleashing GRPO on Visual Generation* (`arXiv:2505.07818`); **Wang et al. (2025)** — *GRPO-Guard: Mitigating Implicit Over-Optimization in Flow Matching via Regulated Clipping* (`arXiv:2510.22319`).
- **Mathematical Objective**: Optimizes 5D `[B, T, C, H, W]` `DenoisingTrajectory` rollouts via `ddpo_flow_grpo_loss` with optional early-to-mid video step boosting (`video_early_step_boost`). When `GrpoGuardConfig` is attached (`with_grpo_guard`), computes per-group per-timestep cross-group log-ratio variance $\sigma_t = \sqrt{\operatorname{Var}_g(\delta_t) + \epsilon_v}$, regulates scale $s_t = \max(1, \sigma_t / \sigma_{\text{target}})$ (or always $s_t = \sigma_t / \sigma_{\text{target}}$ when `always_normalize = true`), forms regulated ratios $\tilde{r}_i = \operatorname{clip}(\exp(\delta_i / s_t), 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})$, and applies exact chain-rule gradient scaling $-w_t r_i \hat{A}_i / s_t$ to prevent implicit reward over-optimization across high-variance noise steps.
- **Objects**: `GrpoGuardConfig`, `GrpoGuardRatioOutput`, `grpo_guard_regulated_ratio`, `FlowGrpoConfig`, `FlowGrpoTrainer<P: PolicyBackend>`.
- **Why `rl::`**: Online SDE policy-gradient RL over multi-step denoising MDPs.
- **FFI Exposure**: `synop_grpo_guard_regulated_ratio` (`SynopGrpoGuardConfig`, `SynopGrpoGuardResult`), `synop_rl_ddpo_flow_grpo_loss`, `synop_rl_flow_grpo_trainer_{new,step,free}` (`SynopFlowGrpoTrainerHandle`, `SynopRlFlowGrpoConfig`).

#### Trainer 22 — `VideoGrpoTrainer` (`crates/synop-framework/src/rl/trainers/video/video_grpo.rs`)
- **Paper Citations**: DanceGRPO (`arXiv:2505.07818`), Diffusion Forcing (`arXiv:2407.01392`).
- **Mathematical Objective**: Evaluates `VideoTrajectory` chunks with shaped reward $r_{\text{shaped}} = r_{\text{raw}} - \mathcal{L}_{\text{temp}}(\text{frame\_latents}; w_{\text{smooth}}, w_{\text{flicker}})$ (`video_temporal_consistency_loss`), normalizes group advantages (`StandardGrpo`/`DrGrpo`/`Rloo`), and updates chunk log-probabilities via `ddpo_flow_grpo_loss` with `early_chunk_weight` emphasizing early layout/motion chunks.
- **Objects**: `VideoGrpoConfig`, `VideoGrpoTrainer<P: PolicyBackend>`.
- **Why `rl::`**: Online group-relative RL with spatio-temporal reward shaping over video generation trajectories.
- **FFI Exposure**: `synop_rl_video_grpo_trainer_{new,step,free}` (`SynopVideoGrpoTrainerHandle`, `SynopRlVideoGrpoConfig`).

---

### 7.3 Audio Language Model RL (1 Trainer)

#### Trainer 23 — `AudioLmGrpoTrainer` (`crates/synop-framework/src/rl/trainers/audio_lm/audio_grpo.rs`)
- **Paper Citations**: DeepSeekMath (`arXiv:2402.03300`), SpeechAlign (`arXiv:2404.05600`).
- **Mathematical Objective**: Shapes multi-axis speech rewards with duplex speech-rate penalty $r = r_{\text{raw}} - w_{\text{align}} \mathcal{L}_{\text{align}}(\text{alignment\_spans})$, computes group advantages, and applies `rvq_multi_codebook_grpo_loss` with distinct `text_weight` and per-codebook `codebook_weights`. Also ships `negative_wer_reward(reference_words, hypothesis_words)`, computing exact Levenshtein word edit distance $-\mathrm{edit\_dist}(R, H) / \max(|R|, 1) \in (-\infty, 0]$ for verifiable ASR/TTS RLVR.
- **Objects**: `AudioLmGrpoConfig`, `negative_wer_reward`, `AudioLmGrpoTrainer<P: PolicyBackend>`.
- **Why `rl::`**: Online group-relative policy optimization over joint text + multi-codebook RVQ action streams.
- **FFI Exposure**: `synop_negative_wer_reward`, `synop_rl_rvq_multi_codebook_grpo_loss`, `synop_rl_audio_text_alignment_loss`, `synop_rl_audio_lm_grpo_trainer_{new,step,free}` (`SynopAudioLmGrpoTrainerHandle`, `SynopRlAudioLmGrpoConfig`).

---

### 7.4 General On/Off-Policy Control RL (3 Trainers)

#### Trainer 24 — `EnvPpoTrainer` (`crates/synop-framework/src/rl/trainers/control/env_ppo.rs`)
- **Paper Citations**: PPO (`arXiv:1707.06347`), GAE (`arXiv:1506.02438`).
- **Mathematical Objective**: Collects `rollout_steps * num_envs` transitions from a vectorized `VecEnv`, bootstraps non-terminal tail values $V(s_T)$ for exact per-environment `GaeEstimator` advantages and returns, and runs `ppo_epochs` clipped surrogate + critic MSE updates via `ControlActorCritic`.
- **Objects**: `ActorCriticAction`, `ActorCriticEval`, `ControlActorCritic` trait, `EnvPpoConfig`, `EnvPpoTrainer<A: ControlActorCritic, E: VecEnv>`.
- **Why `rl::`**: Classic vectorized on-policy actor-critic environment RL.
- **FFI Exposure**: `synop_rl_env_ppo_trainer_{new,step,free}` (`SynopEnvPpoTrainerHandle`, `SynopRlEnvPpoConfig`).

#### Trainer 25 — `SacTrainer` (`crates/synop-framework/src/rl/trainers/control/sac.rs`)
- **Paper Citations**: **Haarnoja et al. (UC Berkeley, ICML 2018)** — *Soft Actor-Critic* (`arXiv:1801.01290`); **Haarnoja et al. (2018)** — *Soft Actor-Critic Algorithms and Applications* (`arXiv:1812.05905`); **Fujimoto et al. (ICML 2018)** — twin clipped Q (`arXiv:1802.09477`); **Schaul et al. (ICLR 2016)** — PER (`arXiv:1511.05952`).
- **Mathematical Objective**: Maximum-entropy off-policy continuous control with clipped twin target critics $y = r + \gamma (1 - d) \bigl(\min(Q_{\bar{1}}, Q_{\bar{2}})(s', a') - \alpha \log \pi(a' \mid s')\bigr)$, `sac_critic_loss` with PER priority updates, `sac_actor_loss`, automatic dual temperature update on $\log \alpha \in [-10, 4]$ (`sac_alpha_loss`), and Polyak target updates $\bar{\theta} \leftarrow \tau \theta + (1 - \tau)\bar{\theta}$.
- **Objects**: `SacActorSample`, `SacAgentBackend` trait, `SacConfig`, `SacTrainer<A: SacAgentBackend, E: Env, B: ReplayBuffer>`.
- **Why `rl::`**: Off-policy maximum-entropy actor-critic control with replay memory.
- **FFI Exposure**: `synop_rl_sac_{critic,actor,alpha}_loss`, `synop_rl_sac_trainer_{new,step,free}` (`SynopSacTrainerHandle`, `SynopRlSacConfig`).

#### Trainer 26 — `DqnTrainer` (`crates/synop-framework/src/rl/trainers/control/dqn.rs`)
- **Paper Citations**: **van Hasselt, Guez & Silver (DeepMind, AAAI 2016)** — *Deep Reinforcement Learning with Double Q-learning* (`arXiv:1509.06461`); **Schaul et al. (ICLR 2016)** — PER (`arXiv:1511.05952`).
- **Mathematical Objective**: Linearly annealed $\epsilon$-greedy exploration with Double-DQN target decoupling (online argmax selection evaluated by target network):
  $$y = r + \gamma (1 - d)\, Q_{\text{target}}\!\left(s',\, \arg\max_{a'} Q_{\text{online}}(s', a')\right)$$
  Minimizes IS-weighted `double_dqn_huber_loss`, updates PER priorities from TD errors, and synchronizes targets every `target_update_every` gradient steps (`target_tau == 1.0` hard copy or Polyak soft update).
- **Objects**: `DqnAgentBackend` trait, `DqnConfig`, `DqnTrainer<A: DqnAgentBackend, E: Env, B: ReplayBuffer>`.
- **Why `rl::`**: Off-policy discrete value-based TD control.
- **FFI Exposure**: `synop_rl_double_dqn_huber_loss`, `synop_rl_dqn_trainer_{new,step,free}` (`SynopDqnTrainerHandle`, `SynopRlDqnConfig`).

---

### 7.5 Multi-Agent CTDE RL (1 Trainer)

#### Trainer 27 — `MappoTrainer` (`crates/synop-framework/src/rl/trainers/multi_agent/mappo.rs`)
- **Paper Citation**: **Yu et al. (Tsinghua / UC Berkeley, NeurIPS 2022)** — *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games* (`arXiv:2103.01955`).
- **Mathematical Objective**: Implements Centralized Training, Decentralized Execution (CTDE): each agent $i$ selects actions from local observation $o_i$ alone, while its critic estimates $V_i(s_{\text{global}})$ when `use_centralized_critic = true` (MAPPO) or $V_i(o_i)$ when `false` (IPPO). Supports cooperative/mixed-motive reward blending $r_i^{\text{blend}} = w r_i + (1 - w) r_{\text{team}}$, per-agent GAE with centralized value bootstrapping, `ppo_clip_loss_masked`, and optional `WeightSyncPort` publication.
- **Objects**: `MappoConfig`, `MappoTrainer<A: MultiAgentActorCritic, E: MultiAgentEnv>`.
- **Why `rl::`**: On-policy multi-agent actor-critic RL over simultaneous multi-agent environments.
- **FFI Exposure**: Rust-native trainer in `synop-framework::rl` built over FFI-exposed `ppo_clip_loss_masked` and `GaeEstimator`.

---

### 7.6 Model-Based World Model RL (1 Trainer)

#### Trainer 28 — `DreamerTrainer` (`crates/synop-framework/src/rl/trainers/world/dreamer.rs`)
- **Paper Citations**: **Hafner et al. (Google DeepMind, 2023 / Nature 2025)** — *Mastering Diverse Domains through World Models* (`arXiv:2301.04104`, DreamerV3); **Sutton (ACM SIGART Bulletin, 1991)** — *Dyna* (`DOI: 10.1145/122344.122377`).
- **Mathematical Objective**: Alternates (1) real environment collection via `WorldModelBackend::act_real`, (2) latent dynamics + reconstruction + reward + continuation world-model training on replay batches (`WorldModelUpdateStats` with free-bits `world_dynamics_kl_loss`), (3) latent imagination rollouts of length `imagination_horizon`, and (4) actor-critic updates inside imagination using `dreamer_lambda_returns` and advantages $\hat{A}_t = R_t^\lambda - V(z_t)$.
- **Objects**: `DreamerConfig`, `DreamerTrainer<W: WorldModelBackend, E: Env, B: ReplayBuffer>`.
- **Why `rl::`**: Model-based RL optimizing actor-critic behavior inside learned latent world-model imagination.
- **FFI Exposure**: `synop_rl_dreamer_lambda_returns`, `synop_rl_world_dynamics_kl_loss`, `synop_rl_symlog`, `synop_rl_symexp`, `synop_rl_dreamer_trainer_{new,step,free}` (`SynopDreamerTrainerHandle`, `SynopRlDreamerConfig`).

---

### 7.7 Robotics & VLA Action-Chunk / Flow RL (3 Trainers)

#### Trainer 29 — `RoboticsChunkPpoTrainer` (`crates/synop-framework/src/rl/trainers/robotics/chunk_ppo.rs`)
- **Paper Citations**: **Zhao et al. (Stanford / UC Berkeley, RSS 2023)** — *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (`arXiv:2304.13705`, ACT Action Chunking); PPO (`arXiv:1707.06347`); Dyna (`DOI: 10.1145/122344.122377`).
- **Mathematical Objective**: Executes receding-horizon `[horizon * action_dim]` action-chunk rollouts with deterministic physical safety projection (`clamp_action_chunk_safe`: enforces joint bounds $[l_d, h_d]$ and consecutive slew-rate limit $|a_{t,d} - a_{t-1,d}| \le \Delta_{\max}$, re-evaluating exact executed log-prob when clamped and shaping reward $r_{\text{shaped}} = r - c_{\text{safe}} \cdot N_{\text{viol}}$). Anchors policy updates to a pretrained VLA/BC reference policy via `kl_beta`, and optionally mixes Dyna / World-Action-Model synthetic chunks (`ChunkWorldImaginer`) with segmented GAE and gradient weight $w_{\text{imag}} / (1 + w_{\text{imag}})$.
- **Objects**: `clamp_action_chunk_safe`, `RoboticsChunkPpoConfig`, `RoboticsChunkPpoTrainer<P: ActionChunkPolicy, E: ActionChunkEnv>`.
- **Why `rl::`**: On-policy receding-horizon robotics PPO with safety constraints and Dyna imagination mixing.
- **FFI Exposure**: Rust-native trainer in `synop-framework::rl` built over FFI-exposed `ppo_clip_loss_masked` and `GaeEstimator`.

#### Trainer 30 — `ReinFlowTrainer` (`crates/synop-framework/src/rl/trainers/robotics/reinflow.rs`)
- **Paper Citation**: **Zhang et al. (NeurIPS 2025)** — *ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning* (`arXiv:2505.22094`).
- **Mathematical Objective & Exact Analytical Gradients**:
  Converts a $K$-step deterministic Flow Matching ODE policy into a discrete-time Gaussian SDE by injecting learnable step noise $\sigma_{k,d} = \exp(\log \sigma_{k,d})$ (bounded to `min_log_sigma..=max_log_sigma`):
  $$\log \pi_\theta(\tau) = \sum_{k=0}^{K-1} \left[-\frac{1}{2}\sum_{d=0}^{D-1} \left(\frac{(a_{k+1,d} - \mu_{k,d})^2}{\sigma_{k,d}^2} + 2\log\sigma_{k,d} + \ln(2\pi)\right)\right]$$
  $$H(\pi_\theta) = \sum_{k=0}^{K-1}\sum_{d=0}^{D-1} \left(\log\sigma_{k,d} + \frac{1 + \ln(2\pi)}{2}\right), \qquad \mathcal{L} = -\min(r\hat{A}, \tilde{r}\hat{A}) - c_{\text{ent}} H(\pi_\theta) + \beta_{\text{kl}} \widehat{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$$
  Computes exact analytical gradients w.r.t. both flow means and exploration noise:
  $$\frac{\partial \mathcal{L}}{\partial \mu_{k,d}} = \frac{\partial \mathcal{L}}{\partial \log \pi_\theta} \cdot \frac{a_{k+1,d} - \mu_{k,d}}{\sigma_{k,d}^2}, \qquad \frac{\partial \mathcal{L}}{\partial \log \sigma_{k,d}} = \frac{\partial \mathcal{L}}{\partial \log \pi_\theta}\left(\frac{(a_{k+1,d} - \mu_{k,d})^2}{\sigma_{k,d}^2} - 1\right) - c_{\text{ent}}$$
- **Objects**: `ReinFlowConfig`, `ReinFlowStepOutput`, `ReinFlowTrajectoryInput<'a>`, `ReinFlowGroupReport`, `reinflow_gaussian_log_prob`, `reinflow_step_loss`, `ReinFlowTrainer` (`step_trajectory` for PPO, `step_group` for group-relative GRPO / Dr. GRPO).
- **Why `rl::`**: Online SDE policy-gradient RL directly fine-tuning multi-step flow-matching robotics/VLA policies.
- **FFI Exposure**: `synop_reinflow_step_loss` (`SynopReinFlowConfig`, `SynopReinFlowResult`).

#### Trainer 31 — `FlowQlearningTrainer` (`crates/synop-framework/src/rl/trainers/robotics/flow_qlearning.rs`)
- **Paper Citations**: **Park, Li & Levine (UC Berkeley, ICML 2025)** — *Flow Q-Learning* (`arXiv:2502.02538`, FQL); **Liu, Gong & Liu (ICLR 2023)** — *Rectified Flow* (`arXiv:2209.03003`).
- **Mathematical Objective (Zero-BPTT 3-Term Update)**:
  Eliminates unstable backpropagation through multi-step flow ODEs via three simultaneous terms:
  1. **Multi-step Flow BC loss** (using `flow_bc_interpolant` $a_t = (1-t)a_0 + t a_1$): $\mathcal{L}_{\text{bc}} = \frac{1}{D}\|v_\theta - (a_1 - a_0)\|_2^2$, gradient $\frac{2 w_{\text{bc}}}{D}(v_\theta - (a_1 - a_0))$.
  2. **Bellman TD critic loss**: $y = r + \gamma(1-d)Q_{\bar{\psi}}(s', a')$, $\mathcal{L}_q = (Q_\psi - y)^2$, gradient $2 w_q (Q_\psi - y)$.
  3. **One-step distilled actor loss (zero ODE backprop)**:
     $$\mathcal{L}_{\pi_1} = -Q_\psi(s, a_{\text{1step}}) + \frac{\alpha_{\text{distill}}}{D}\|a_{\text{1step}} - \operatorname{sg}(a_{\text{flow}})\|_2^2, \qquad \frac{\partial \mathcal{L}_{\text{tot}}}{\partial a_{\text{1step}, i}} = w_a\!\left(-\frac{\partial Q_\psi}{\partial a_i} + \frac{2\alpha_{\text{distill}}}{D}(a_{\text{1step}, i} - a_{\text{flow}, i})\right)$$
- **Objects**: `FlowQlearningConfig`, `FqlStepInput<'a>`, `FqlStepOutput`, `FqlBatchReport`, `flow_bc_interpolant`, `fql_step`, `FlowQlearningTrainer` (`step_fql`, `step_fql_batch`).
- **Why `rl::`**: Off-policy / offline-to-online Q-learning actor-critic optimizing expressive flow policies via Bellman backups.
- **FFI Exposure**: `synop_fql_step` (`SynopFqlConfig`, `SynopFqlResult`).

---

## 8. Calibrated System-1 Decisions (`synop-serve::exec::decision`) & Layer 6 RLCD (`synop-framework::rl::calibrated_decision`)

**Verified Papers**:
- **Gneiting & Raftery (Journal of the American Statistical Association, 2007)** — *Strictly Proper Scoring Rules, Prediction, and Estimation* (`DOI: 10.1198/016214506000001437`)
- **Guo, Pleiss, Sun & Weinberger (Cornell, ICML 2017)** — *On Calibration of Modern Neural Networks* (`arXiv:1706.04599`)
- **Geifman & El-Yaniv (Technion, NeurIPS 2017)** — *Selective Classification for Deep Neural Networks* (`arXiv:1705.08500`)

### 8.1 Layer 5 Pure Inference Runtime (`crates/synop-serve/src/exec/decision.rs`)

Layer 5 eliminates the autoregressive verbalization tax by compiling bounded candidate sets into a prefix-free trie, scoring candidates in $O(1)$ zero extra decode steps (single-token fast path) or once per shared prefix edge (multi-token path), calibrating probabilities via damped Newton-Raphson temperature scaling, and enforcing selective-classification abstention gates before invoking System-2 deliberation. Layer 5 imports zero Layer 6 modules.

| Rust Object | Mathematical / Algorithmic Mechanism | Role & FFI Exposure |
| :--- | :--- | :--- |
| `TrieNode`, `CandidateScoreVector`, `CandidateSuffixTrie` | Arena-allocated prefix-free trie (`nodes[0]` = root, parent index always `<` child index). `from_candidates` rejects overlaps; `from_candidates_with_eos` appends `eos_token_id` to strict prefixes in $O(\sum_k |c_k|)$. Single-token fast path (`score_single_token_logits`) computes exact `f64` $\ell_k = z_{t_k} - \operatorname{logsumexp}_{v \in V}(z_v)$; multi-token path (`score_trie_log_probs`) queries `node_log_probs(parent, tok)` at most once per trie edge and sums $\ell_k = \sum_{e \in \text{path}(k)} \log P(e)$. Outputs `probabilities`, `confidence` ($\max_k p_k$), `margin` ($p_{(1)} - p_{(2)}$), `entropy` ($-\sum_k p_k \ln p_k$), and `normalized_entropy` ($H / \ln K \in [0, 1]$). | Zero-verbalization-tax exact candidate scoring. FFI: `synop_serve_score_decision_candidates`. |
| `DecisionPrimitive`, `BinaryDecision`, `ChoiceDecision`, `OrdinalScoreDecision`, `DecisionOutput`, `evaluate_from_candidate_log_scores` | Strongly typed schemas: `Binary` (`verdict = p_pos >= p_neg`), `Choice` ($K \ge 2$), and `OrdinalScore` ($K \ge 2$ finite rubric levels $\ell_k$ computing exact $\mathbb{E}[L] = \sum_k \ell_k p_k$, $\operatorname{Var}(L) = \sum_k p_k(\ell_k - \mathbb{E}[L])^2$, $\sigma_L = \sqrt{\operatorname{Var}(L)}$). | Typed decision verdicts & uncertainty statistics. FFI: `synop_serve_score_decision_candidates` (`SynopServeDecisionSummary`). |
| `CalibrationMetrics` & `compute_calibration_metrics` | Equal-width confidence histogram bins $B_b = [b/M, (b+1)/M)$ (Guo et al., 2017): $\mathrm{ECE} = \sum_b \frac{|B_b|}{N}|\operatorname{acc}(B_b) - \operatorname{conf}(B_b)|$, $\mathrm{MCE} = \max_{b:|B_b|>0}|\operatorname{acc}(B_b) - \operatorname{conf}(B_b)|$, multi-class $\mathrm{Brier} = \frac{1}{N}\sum_{i,k}(p_{i,k} - \mathbf{1}[k=y_i])^2$, and $\mathrm{NLL}$. | Held-out calibration diagnostics. FFI: `synop_serve_compute_calibration_metrics` (`SynopServeCalibrationMetrics`). |
| `TemperatureScaler` (`new`, `fit_from_logits`, `apply`, `apply_batch`) | Optimizes $T = e^u$ ($\beta = e^{-u}$, $u \in [-10, 10]$) minimizing batch NLL via damped Newton-Raphson with exact analytical derivatives: $g(u) = \frac{1}{N}\sum_i \beta(z_{i,y_i} - \mathbb{E}_{p_i}[Z_i])$, Fisher curvature $F(u) = \frac{\beta^2}{N}\sum_i \operatorname{Var}_{p_i}(Z_i)$, exact Hessian $H(u) = F(u) - g(u)$, positive-definite safeguard ($\kappa = H$ if $H > 10^{-8}$ else $\max(F, 10^{-6})$), step clamp $[-4, 4]$, and Armijo backtracking line search ($c_1 = 10^{-4}$). | Post-hoc calibration preserving argmax accuracy (Guo et al., 2017). FFI: `synop_serve_fit_temperature_newton`. |
| `EscalationReason`, `EscalationDecision`, `EscalationPolicy` | Selective-classification abstention gate (Geifman & El-Yaniv, 2017) checking 4 orthogonal bounds: `min_confidence` (`0.70`), `min_margin` (`0.15`), `max_normalized_entropy` (`0.65`), and optional `max_ordinal_std`. Emits `FastAccept` iff zero bounds are violated, else `EscalateSystem2 { reasons }`. | System-1 $\to$ System-2 routing policy. FFI: `synop_serve_evaluate_escalation_gate` (`SynopServeEscalationResult`, `SYNOP_SERVE_ESCALATE_*`). |
| `DecisionGateTelemetry`, `DecisionGateTelemetrySnapshot`, `DecisionEvalReport`, `DecisionRuntime` | Lock-free `AtomicU64` audit counters (`total_decisions`, `fast_accepted`, `escalated`, `fast_accept_rate`, `escalation_rate`) composed with `TemperatureScaler` and `EscalationPolicy` behind `evaluate_single_token`, `evaluate_trie`, and `evaluate_log_scores`. | Production audit/telemetry & unified Layer 5 decision facade. |

### 8.2 Layer 6 RLCD Proper Scoring & Tree-Factorized Backpropagation (`crates/synop-framework/src/rl/calibrated_decision.rs`)

While post-hoc temperature scaling adjusts only a single scalar $T$, **RLCD (Reinforcement Learning for Calibrated Decisions)** trains the policy weights directly under strictly proper scoring rules (Gneiting & Raftery, 2007) so that expected loss is uniquely minimized if and only if predicted probabilities $p_\theta = \operatorname{softmax}(s/\tau)$ match the true conditional outcome distribution $q^*$:

1. **`ProperScoringRule` (`LogScore`, `BrierScore`, `SphericalScore`, `CalibratedHybrid`)**:
   Over scaled logits $u = s / \tau$, probabilities $p = \operatorname{softmax}(u)$, and hard or soft simplex target $q \in \Delta^{K-1}$ (`DecisionTarget::{Hard, Soft}`):
   - **`LogScore`**: $\mathcal{L}_{\log} = -\sum_k q_k \log p_k$, analytical gradient $\frac{\partial \mathcal{L}}{\partial u_i} = p_i - q_i$.
   - **`BrierScore`**: $\mathcal{L}_{\text{Brier}} = \sum_k (p_k - q_k)^2$, exact softmax-Jacobian gradient $\frac{\partial \mathcal{L}}{\partial u_i} = p_i \bigl(2(p_i - q_i) - \sum_j 2 p_j (p_j - q_j)\bigr)$.
   - **`SphericalScore`**: $\mathcal{L}_{\text{sph}} = 1 - \frac{\langle q, p \rangle}{\|p\|_2}$, exact gradient via $\frac{\partial \mathcal{L}}{\partial p_i} = -\frac{q_i - \alpha (p_i / \|p\|_2)}{\|p\|_2}$ ($\alpha = \langle q, p\rangle / \|p\|_2$) composed with the softmax Jacobian.
   - **`CalibratedHybrid`**: Non-negative weighted combination of all three proper rules plus the $C^\infty$-smooth listwise margin loss (`TreeListwiseMarginLoss`).
2. **`TreeListwiseMarginLoss`**:
   Defines smooth maximum competitor logit $M_{-y} = \operatorname{logsumexp}_{k \neq y}(u_k)$ and evaluates $\mathcal{L}_{\text{margin}}(u, y) = \operatorname{softplus}(m + M_{-y} - u_y)$ (and expected margin $\sum_y q_y \mathcal{L}_{\text{margin}}(u, y)$ for soft targets), yielding exact gradients $-\sigma(\text{viol})$ on target $y$ and $+\sigma(\text{viol}) \operatorname{softmax}_{k \neq y}(u_k)$ on competitors.
3. **Frozen Reference KL Anchor (`CalibratedDecisionObjective`)**:
   Adds $\beta_{\text{kl}}\,\mathrm{KL}(p_\theta \,\|\, p_{\text{ref}})$ where $p_{\text{ref}} = \operatorname{softmax}(r / \tau)$ (identically `0.0` whenever $s = r + c \mathbf{1}$), with exact gradient $\beta_{\text{kl}} p_i \bigl((\log p_i - \log p_{\text{ref}, i}) - \mathrm{KL}\bigr) / \tau$.
4. **Tree-Factorized Trie-Edge Backpropagation (`calibrated_decision_loss`, `tree_factorized_calibrated_loss`, `tree_factorized_calibrated_soft_loss`, `tree_path_calibrated_step`, `CalibratedDecisionLossOutput`, `CalibratedDecisionStepOutput`)**:
   Because candidate path log-scores are additive ($s_k = \sum_{e \in \text{path}(k)} z_e$), `tree_path_calibrated_step` backpropagates exact per-edge gradients $g_e = \sum_{k:\, e \in \text{path}(k)} \frac{\partial \mathcal{L}}{\partial s_k}$. By shift-invariance of softmax ($\sum_k \frac{\partial \mathcal{L}}{\partial s_k} = 0$), **every shared root prefix edge automatically receives exact `0.0` gradient**.
5. **Bounded Strictly Proper Online RLCD Rewards & Batch Calibration Evaluation (`rlcd_reward_from_outcome`, `evaluate_calibrated_batch`, `evaluate_calibrated_soft_batch`, `BatchCalibrationStats`)**:
   Maps categorical probabilities $p$ and observed outcome $y$ to bounded strictly proper rewards in $[0, 1]$ (`LogScore`: $1 + \frac{\ln\max(p_y, 10^{-12})}{-\ln(10^{-12})}$; `BrierScore`: $1 - \frac{1}{2}\|p - e_y\|_2^2$; `SphericalScore`: $p_y / \|p\|_2$; `CalibratedHybrid`: convex combination of proper terms only, explicitly omitting the margin term to preserve strict propriety!).
6. **FFI Exposure (`crates/synop-ffi/src/rl/calibrated_masked.rs`)**: `synop_rl_calibrated_decision_loss` (`SynopRlCalibratedLossResult`, `SYNOP_RL_SCORING_*`), `synop_rl_rlcd_reward`.

---

## 9. Master 31-Trainer Reference Matrix & Verified Bibliography

### 9.1 All 31 Live Trainers — Taxonomy, Papers & FFI Parity Matrix

| # | Live Trainer | Module | Source File | Primary Paper(s) | FFI Exposure (`synop-ffi`) |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `SftTrainer` | `supervised::` | `supervised/sft.rs` | Ouyang et al. (2022) | RAII Handle (`synop_rl_sft_trainer_*`) + `synop_rl_sft_masked_ce_loss` |
| 2 | `DpoTrainer` | `alignment::` | `alignment/dpo.rs` | Rafailov (2023); Azar (2024); Mitchell (2023); Meng (2024); Hong (2024); Ethayarajh (2024) | RAII Handle (`synop_rl_dpo_trainer_{new,step,kto_step,free}`) + `dpo/kto/orpo` losses |
| 3 | `RewardTrainer` | `alignment::` | `alignment/reward.rs` | Bradley & Terry (1952); Ouyang et al. (2022) | RAII Handle (`synop_rl_reward_trainer_*`) + `synop_rl_bradley_terry_reward_loss` |
| 4 | `DiffusionDpoTrainer` | `alignment::` | `alignment/diffusion_dpo.rs` | Wallace et al. (CVPR 2024) | RAII Handle (`synop_rl_diffusion_dpo_trainer_*`) + `synop_rl_diffusion_dpo_loss` |
| 5 | `AudioLmDpoTrainer` | `alignment::` | `alignment/audio_dpo.rs` | Zhang et al. (NeurIPS 2024, SpeechAlign) | RAII Handle (`synop_rl_audio_lm_dpo_trainer_*`) |
| 6 | `OpdTrainer` | `distill::` | `distill/opd.rs` | Agarwal (2024, GKD); Gu (2024, MiniLLM); Ko (2024, DistiLLM) | RAII Handle (`synop_rl_opd_trainer_*`) + `opd_divergence_loss(_ex)` + `opd_hybrid_advantage` |
| 7 | `DepthDistillationTrainer` | `distill::` | `distill/depth_distillation.rs` | Hinton (2015); Elhoushi (2024, LayerSkip); Geiping (2025); Leviathan (2023) | Stateless C99 Kernel (`synop_distill_depth_step`) |
| 8 | `DmdTrainer` | `distill::` | `distill/dmd.rs` | Yin et al. (CVPR 2024, DMD; NeurIPS 2024, DMD2) | RAII Handle (`synop_rl_dmd_trainer_*`) + 5 DMD/DMD2 loss kernels |
| 9 | `ScmTrainer` | `distill::` | `distill/scm.rs` | Lu & Song (ICLR 2025, sCM / TrigFlow) | RAII Handle (`synop_rl_scm_trainer_*`) + `synop_rl_scm_consistency_loss` |
| 10 | `MeanFlowTrainer` | `distill::` | `distill/mean_flow.rs` | Geng et al. (NeurIPS 2025, MeanFlow) | Stateless C99 Kernel (`synop_mean_flow_step`) |
| 11 | `ShortcutScfmTrainer` | `distill::` | `distill/shortcut_scfm.rs` | Frans et al. (ICLR 2025, Shortcut); Yang et al. (2024, CFM) | Stateless C99 Kernel (`synop_shortcut_scfm_step`) |
| 12 | `AudioLmOpdTrainer` | `distill::` | `distill/audio_opd.rs` | Agarwal et al. (2024); Gu et al. (2024) | RAII Handle (`synop_rl_audio_lm_opd_trainer_*`) |
| 13 | `OfflineStreamingConsistencyTrainer` | `distill::` | `distill/asr_consistency.rs` | Yu et al. (ICLR 2021, Dual-mode ASR) | Rust-native (`synop-framework::distill`) |
| 14 | `SelfForcingVideoTrainer` | `distill::` | `distill/self_forcing.rs` | Huang et al. (NeurIPS 2025, Self Forcing); Chen et al. (2024) | RAII Handle (`synop_rl_self_forcing_video_trainer_*`) |
| 15 | `CausVidWorldDistillTrainer` | `distill::` | `distill/causvid.rs` | Yin et al. (CVPR 2025, CausVid); Huang et al. (2025, Vid2World) | Rust-native (`synop-framework::distill`) |
| 16 | `ReflTrainer` | `distill::` | `distill/refl.rs` | Xu et al. (2023, ReFL); Clark et al. (2024, DRaFT) | RAII Handle (`synop_rl_refl_trainer_*`) + `synop_rl_refl_direct_reward_loss` |
| 17 | `PpoTrainer` | `rl::` | `rl/trainers/llm/ppo.rs` | Schulman et al. (2016 GAE; 2017 PPO); Ouyang (2022) | RAII Handle (`synop_rl_ppo_trainer_*`) + `synop_rl_ppo_clip_loss` |
| 18 | `GrpoTrainer` | `rl::` | `rl/trainers/llm/grpo.rs` | Shao (2024); DeepSeek-R1 (2025); Liu (2025); Yu (2025); MiniMax (2025); Zheng (2025); Ahmadian (2024) | RAII Handle (`synop_rl_grpo_trainer_*`) + `grpo/cispo/gspo` kernels |
| 19 | `AgenticGrpoTrainer` | `rl::` | `rl/trainers/llm/agentic_grpo.rs` | Jin (2025, Search-R1); Feng (2025, ReTool); Yu (2025); MiniMax (2025); Zheng (2025) | Rust-native over FFI masked kernels (`ppo/cispo/gspo_loss_masked`) |
| 20 | `CascadeRlOrchestrator` | `rl::` | `rl/trainers/llm/cascade_rl.rs` | Wang et al. (2025, InternVL3.5 Cascade RL) | Rust-native over FFI `dpo_loss` + `grpo_loss_ex` |
| 21 | `FlowGrpoTrainer` | `rl::` | `rl/trainers/diffusion/flow_grpo.rs` | Black (2024, DDPO); Liu (2025, Flow-GRPO); Xue (2025, DanceGRPO); Wang (2025, GRPO-Guard) | RAII Handle (`synop_rl_flow_grpo_trainer_*`) + `synop_grpo_guard_regulated_ratio` |
| 22 | `VideoGrpoTrainer` | `rl::` | `rl/trainers/video/video_grpo.rs` | Xue et al. (2025, DanceGRPO); Chen et al. (2024) | RAII Handle (`synop_rl_video_grpo_trainer_*`) |
| 23 | `AudioLmGrpoTrainer` | `rl::` | `rl/trainers/audio_lm/audio_grpo.rs` | Shao et al. (2024); Zhang et al. (2024) | RAII Handle (`synop_rl_audio_lm_grpo_trainer_*`) + `synop_negative_wer_reward` |
| 24 | `EnvPpoTrainer` | `rl::` | `rl/trainers/control/env_ppo.rs` | Schulman et al. (2016 GAE; 2017 PPO) | RAII Handle (`synop_rl_env_ppo_trainer_*`) |
| 25 | `SacTrainer` | `rl::` | `rl/trainers/control/sac.rs` | Haarnoja et al. (ICML 2018; 2018 auto-alpha); Fujimoto (2018); Schaul (2016) | RAII Handle (`synop_rl_sac_trainer_*`) + `sac_{critic,actor,alpha}_loss` |
| 26 | `DqnTrainer` | `rl::` | `rl/trainers/control/dqn.rs` | van Hasselt et al. (AAAI 2016); Schaul et al. (ICLR 2016) | RAII Handle (`synop_rl_dqn_trainer_*`) + `synop_rl_double_dqn_huber_loss` |
| 27 | `MappoTrainer` | `rl::` | `rl/trainers/multi_agent/mappo.rs` | Yu et al. (NeurIPS 2022, MAPPO) | Rust-native over FFI `ppo_clip_loss_masked` + `gae_advantages` |
| 28 | `DreamerTrainer` | `rl::` | `rl/trainers/world/dreamer.rs` | Hafner et al. (2023/2025, DreamerV3); Sutton (1991, Dyna) | RAII Handle (`synop_rl_dreamer_trainer_*`) + `dreamer_lambda_returns` + `world_dynamics_kl_loss` |
| 29 | `RoboticsChunkPpoTrainer` | `rl::` | `rl/trainers/robotics/chunk_ppo.rs` | Zhao et al. (RSS 2023, ACT); Schulman (2017); Sutton (1991) | Rust-native over FFI `ppo_clip_loss_masked` + `gae_advantages` |
| 30 | `ReinFlowTrainer` | `rl::` | `rl/trainers/robotics/reinflow.rs` | Zhang et al. (NeurIPS 2025, ReinFlow) | Stateless C99 Kernel (`synop_reinflow_step_loss`) |
| 31 | `FlowQlearningTrainer` | `rl::` | `rl/trainers/robotics/flow_qlearning.rs` | Park, Li & Levine (ICML 2025, FQL); Liu et al. (2023) | Stateless C99 Kernel (`synop_fql_step`) |

### 9.2 Complete Verified Research Bibliography (66 Primary References)

1. **Schulman, J., Moritz, P., Levine, S., Jordan, M. I., & Abbeel, P.** (ICLR 2016). *High-Dimensional Continuous Control Using Generalized Advantage Estimation*. `arXiv:1506.02438`.
2. **Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O.** (2017). *Proximal Policy Optimization Algorithms*. `arXiv:1707.06347`.
3. **Schulman, J.** (2020). *Approximating KL Divergence*. `http://joschu.net/blog/kl-approx.html`.
4. **Ahmadian, A., et al.** (ACL 2024). *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs*. `arXiv:2402.14740`.
5. **Shao, Z., et al.** (DeepSeek-AI, 2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. `arXiv:2402.03300`.
6. **DeepSeek-AI** (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. `arXiv:2501.12948`.
7. **Liu, Z., et al.** (Sea AI Lab / NUS, 2025). *Understanding R1-Zero-Like Training: A Critical Perspective* (Dr. GRPO). `arXiv:2503.20783`.
8. **Yu, Q., et al.** (ByteDance Seed / Tsinghua AIR, 2025). *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*. `arXiv:2503.14476`.
9. **Zheng, C., et al.** (Qwen Team, Alibaba, 2025). *Group Sequence Policy Optimization* (GSPO). `arXiv:2507.18071`.
10. **MiniMax** (2025). *MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention* (CISPO). `arXiv:2506.13585`.
11. **Wang, W., et al.** (Shanghai AI Laboratory, 2025). *InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency* (Cascade RL). `arXiv:2508.18265`.
12. **Jin, B., et al.** (UIUC et al., 2025). *Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning*. `arXiv:2503.09516`.
13. **Feng, J., et al.** (ByteDance Seed, 2025). *ReTool: Reinforcement Learning for Strategic Tool Use in LLMs*. `arXiv:2504.11536`.
14. **Bradley, R. A., & Terry, M. E.** (Biometrika, 1952). *Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons*. `DOI: 10.1093/biomet/39.3-4.324`.
15. **Ouyang, L., et al.** (OpenAI, NeurIPS 2022). *Training language models to follow instructions with human feedback* (InstructGPT). `arXiv:2203.02155`.
16. **Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C.** (NeurIPS 2023). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. `arXiv:2305.18290`.
17. **Azar, M. G., Guo, Z. D., Piot, B., Munos, R., Rowland, M., Valko, M., & Calandriello, D.** (Google DeepMind, AISTATS 2024). *A General Theoretical Paradigm to Understand Learning from Human Preferences* (IPO). `arXiv:2310.12036`.
18. **Mitchell, E.** (2023). *A Note on DPO with Noisy Preferences & Relationship to IPO* (cDPO). `https://ericmitchell.ai/cdpo.pdf`.
19. **Meng, Y., Xia, M., & Chen, D.** (Princeton / UVA, NeurIPS 2024). *SimPO: Simple Preference Optimization with a Reference-Free Reward*. `arXiv:2405.14734`.
20. **Hong, J., Lee, N., & Thorne, J.** (KAIST, EMNLP 2024). *ORPO: Monolithic Preference Optimization without Reference Model*. `arXiv:2403.07691`.
21. **Ethayarajh, K., Xu, W., Muennighoff, N., Jurafsky, D., & Kiela, D.** (ICML 2024). *KTO: Model Alignment as Prospect Theoretic Optimization*. `arXiv:2402.01306`.
22. **Wallace, B., et al.** (Salesforce AI / Stanford, CVPR 2024). *Diffusion Model Alignment Using Direct Preference Optimization*. `arXiv:2311.12908`.
23. **Zhang, D., et al.** (Fudan University, NeurIPS 2024). *SpeechAlign: Aligning Speech Generation to Human Preferences*. `arXiv:2404.05600`.
24. **Hinton, G., Vinyals, O., & Dean, J.** (2015). *Distilling the Knowledge in a Neural Network*. `arXiv:1503.02531`.
25. **Gu, Y., Dong, L., Wei, F., & Huang, M.** (ICLR 2024). *MiniLLM: Knowledge Distillation of Large Language Models*. `arXiv:2306.08543`.
26. **Agarwal, R., et al.** (Google DeepMind, ICLR 2024). *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* (GKD). `arXiv:2306.13649`.
27. **Ko, J., Kim, S., Chen, T., & Yun, S.-Y.** (KAIST / Microsoft, ICML 2024). *DistiLLM: Towards Streamlined Distillation for Large Language Models* (Skew KL). `arXiv:2402.03898`.
28. **Elhoushi, M., et al.** (Meta FAIR, ACL 2024). *LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding*. `arXiv:2404.16710`.
29. **Geiping, J., et al.** (2025). *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*. `arXiv:2502.05171`.
30. **Leviathan, Y., Kalman, M., & Matias, Y.** (Google Research, ICML 2023). *Fast Inference from Transformers via Speculative Decoding*. `arXiv:2211.17192`.
31. **Yin, T., et al.** (MIT / Adobe, CVPR 2024). *One-step Diffusion with Distribution Matching Distillation* (DMD). `arXiv:2311.18828`.
32. **Yin, T., et al.** (MIT / Adobe, NeurIPS 2024). *Improved Distribution Matching Distillation for Fast Image Synthesis* (DMD2). `arXiv:2405.14867`.
33. **Lu, C., & Song, Y.** (OpenAI, ICLR 2025). *Simplifying, Stabilizing and Scaling Continuous-Time Consistency Models* (sCM / TrigFlow). `arXiv:2410.11081`.
34. **Geng, Z., et al.** (CMU / MIT, NeurIPS 2025). *Mean Flows for One-step Generative Modeling*. `arXiv:2505.13447`.
35. **Frans, K., Hafner, D., Levine, S., & Abbeel, P.** (UC Berkeley, ICLR 2025). *One Step Diffusion via Shortcut Models*. `arXiv:2410.12557`.
36. **Yang, L., et al.** (2024). *Consistency Flow Matching: Defining Straight Flows with Velocity Consistency*. `arXiv:2407.02398`.
37. **Liu, X., Gong, C., & Liu, Q.** (UT Austin, ICLR 2023). *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*. `arXiv:2209.03003`.
38. **Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M.** (Meta AI, ICLR 2023). *Flow Matching for Generative Modeling*. `arXiv:2210.02747`.
39. **Yu, J., et al.** (Google, ICLR 2021). *Dual-mode ASR: Unify and Improve Streaming ASR with Full-context Modeling*. `arXiv:2010.06030`.
40. **Chen, B., et al.** (MIT, NeurIPS 2024). *Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion*. `arXiv:2407.01392`.
41. **Huang, X., Li, Z., He, G., Zhou, M., & Shechtman, E.** (Adobe Research / UT Austin, NeurIPS 2025). *Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion*. `arXiv:2506.08009`.
42. **Yin, T., et al.** (MIT / Adobe, CVPR 2025). *From Slow Bidirectional to Fast Autoregressive Video Diffusion Models* (CausVid). `arXiv:2412.07772`.
43. **Huang, S., et al.** (2025). *Vid2World: Crafting Video Diffusion Models to Interactive World Models*. `arXiv:2505.14357`.
44. **Xu, J., et al.** (Tsinghua / Zhipu AI, NeurIPS 2023). *ImageReward: Learning and Evaluating Human Preferences for Text-to-Image Generation* (ReFL). `arXiv:2304.05977`.
45. **Clark, K., Vicol, P., Swersky, K., & Fleet, D. J.** (Google DeepMind, ICLR 2024). *Directly Fine-Tuning Diffusion Models on Differentiable Rewards* (DRaFT). `arXiv:2309.17400`.
46. **van Hasselt, H., Guez, A., & Silver, D.** (DeepMind, AAAI 2016). *Deep Reinforcement Learning with Double Q-learning*. `arXiv:1509.06461`.
47. **Schaul, T., Quan, J., Antonoglou, I., & Silver, D.** (DeepMind, ICLR 2016). *Prioritized Experience Replay*. `arXiv:1511.05952`.
48. **Haarnoja, T., Zhou, A., Abbeel, P., & Levine, S.** (UC Berkeley, ICML 2018). *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor*. `arXiv:1801.01290`.
49. **Haarnoja, T., et al.** (UC Berkeley, 2018). *Soft Actor-Critic Algorithms and Applications*. `arXiv:1812.05905`.
50. **Fujimoto, S., van Hoof, H., & Meger, D.** (McGill / UvA, ICML 2018). *Addressing Function Approximation Error in Actor-Critic Methods* (TD3). `arXiv:1802.09477`.
51. **Kumar, A., Zhou, A., Tucker, G., & Levine, S.** (UC Berkeley, NeurIPS 2020). *Conservative Q-Learning for Offline Reinforcement Learning*. `arXiv:2006.04779`.
52. **Kostrikov, I., Nair, A., & Levine, S.** (UC Berkeley, ICLR 2022). *Offline Reinforcement Learning with Implicit Q-Learning*. `arXiv:2110.06169`.
53. **Yu, C., et al.** (Tsinghua / UC Berkeley, NeurIPS 2022). *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games* (MAPPO). `arXiv:2103.01955`.
54. **Sutton, R. S.** (ACM SIGART Bulletin, 1991). *Dyna, an integrated architecture for learning, planning, and reacting*. `DOI: 10.1145/122344.122377`.
55. **Hafner, D., Pasukonis, J., Ba, J., & Lillicrap, T.** (Google DeepMind, 2023 / Nature 2025). *Mastering Diverse Domains through World Models* (DreamerV3). `arXiv:2301.04104`.
56. **Black, K., Janner, M., Du, Y., Kostrikov, I., & Levine, S.** (UC Berkeley, ICLR 2024). *Training Diffusion Models with Reinforcement Learning* (DDPO). `arXiv:2305.13301`.
57. **Liu, J., et al.** (NeurIPS 2025). *Flow-GRPO: Training Flow Matching Models via Online RL*. `arXiv:2505.05470`.
58. **Xue, Z., et al.** (2025). *DanceGRPO: Unleashing GRPO on Visual Generation*. `arXiv:2505.07818`.
59. **Wang, J., et al.** (2025). *GRPO-Guard: Mitigating Implicit Over-Optimization in Flow Matching via Regulated Clipping*. `arXiv:2510.22319`.
60. **Zhao, T. Z., Kumar, V., Levine, S., & Finn, C.** (Stanford / UC Berkeley, RSS 2023). *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT). `arXiv:2304.13705`.
61. **Zhang, T., et al.** (NeurIPS 2025). *ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning*. `arXiv:2505.22094`.
62. **Park, S., Li, Q., & Levine, S.** (UC Berkeley, ICML 2025). *Flow Q-Learning* (FQL). `arXiv:2502.02538`.
63. **Gneiting, T., & Raftery, A. E.** (JASA, 2007). *Strictly Proper Scoring Rules, Prediction, and Estimation*. `DOI: 10.1198/016214506000001437`.
64. **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q.** (Cornell, ICML 2017). *On Calibration of Modern Neural Networks*. `arXiv:1706.04599`.
65. **Geifman, Y., & El-Yaniv, R.** (Technion, NeurIPS 2017). *Selective Classification for Deep Neural Networks*. `arXiv:1705.08500`.
66. **Hu, E. J., et al.** (Microsoft, ICLR 2022). *LoRA: Low-Rank Adaptation of Large Language Models*. `arXiv:2106.09685`.
