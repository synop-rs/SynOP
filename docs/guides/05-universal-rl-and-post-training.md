# 05 — Universal RL & Post-Training (`synop-framework::rl`)

:::tldr
- **Goal** | Run all **31 live post-training & RL trainers** (**15 RL** + **11 Distill/Direct-Reward** + **4 Offline Alignment** + **1 Supervised SFT**) across RLVR, Cascade RL, agentic, multi-agent, robotics (`ReinFlow`, `FQL`), calibrated decisions (RLCD), elastic-depth/flow/ASR/world distillation (`MeanFlow`, `Shortcut/SCFM`, `OfflineStreamingConsistency`, `CausVid`), diffusion/video/audio, and control on one Rust numeric core across 7 host languages.
- **Order** | Implement SPI callbacks -> Sample rollouts & score rewards -> Compute advantages & KL guard -> Apply `VerifiedGrads` update & sync weights.
- **Guarantee** | Strict module separation (`rl::` vs `distill::` vs `alignment::` vs `supervised::`), `LogProbF32` boundary checks, `[-20, 20]` log-ratio clamping, `NumericFirewall`, exact zero gradients on masked tokens, and compile-time `VerifiedGrads` witnesses across every trainer.
:::

## 1. Unified RL & Post-Training Architecture (Strict 4-Module Taxonomy)

Layer 6 (`synop-framework`) enforces a strict four-module boundary across its **31 live trainers** so pure reinforcement learning is never conflated with supervised fine-tuning, offline preference alignment, or distillation:

- **`rl::trainers` (15 Pure RL Trainers)**: Online/offline policy-gradient, value-based, and cascaded RL (`GrpoTrainer`, `AgenticGrpoTrainer`, `PpoTrainer`, `CascadeRlOrchestrator`, `FlowGrpoTrainer` [+ `GrpoGuardConfig`], `VideoGrpoTrainer`, `AudioLmGrpoTrainer` [+ `negative_wer_reward`], `EnvPpoTrainer`, `SacTrainer`, `DqnTrainer`, `MappoTrainer`, `RoboticsChunkPpoTrainer`, `ReinFlowTrainer`, `FlowQlearningTrainer`, `DreamerTrainer`).
- **`distill::` (11 Non-RL Distillation & Direct-Reward Trainers)**: On-policy, depth, score, flow-map, streaming-ASR, and causal-world distillation plus direct differentiable reward backprop (`OpdTrainer`, `DepthDistillationTrainer`, `DmdTrainer`, `ScmTrainer`, `MeanFlowTrainer`, `ShortcutScfmTrainer`, `AudioLmOpdTrainer`, `OfflineStreamingConsistencyTrainer`, `SelfForcingVideoTrainer`, `CausVidWorldDistillTrainer`, `ReflTrainer`).
- **`alignment::` (4 Offline Preference & Reward Modeling Trainers)**: Static preference optimization without online rollout loops (`DpoTrainer` [Sigmoid/IPO/cDPO/SimPO/KTO/ORPO], `RewardTrainer`, `DiffusionDpoTrainer`, `AudioLmDpoTrainer`).
- **`supervised::` (1 Supervised Fine-Tuning Trainer)**: Completion-masked cross-entropy (`SftTrainer`).

All trainers decouple numerical kernels from model runtimes and simulators through a narrow Service Provider Interface (`crates/synop-framework/src/rl/spi.rs`). Trainers own advantage normalization, loss math, `NumericFirewall`, and `CallbackChain`; host code in Rust, Python, TypeScript, C++20/UE5, C#/Unity, Java 23, or Go supplies rollouts, rewards, policy forward/backward, and weight sync.

```mermaid
flowchart TD
    subgraph Rollout["1. Rollout & Verifier (7 Host Languages)"]
        RB["RolloutBackend / Env<br/>Prompt groups &amp; VecEnv steps"]
        RF["RewardFn / CompositeReward<br/>Verifiers &amp; DifferentiableReward"]
        PB["PolicyBackend / Generator<br/>log_probs, values, latents"]
        RP["ReferencePolicy / Teacher<br/>Frozen ref &amp; ScoreCriticBackend"]
    end

    subgraph Guard["2. Advantage & KL Guard (Rust Core)"]
        FW["NumericFirewall<br/>LogProbF32 &amp; [-20, 20] clamp"]
        ADV["Advantage Estimators<br/>GRPO / Dr.GRPO / RLOO / GAE / Lambda"]
        LOSS["Pure Loss Kernels<br/>Surrogate / DPO / OPD / DMD2 / SAC"]
    end

    subgraph Update["3. Verified Update & Telemetry"]
        VG["VerifiedGrads::clip_and_verify<br/>Single-pass NaN/Inf + L2 clip"]
        OPT["Optimizer::step_verified<br/>WeightSyncPort hot-swap"]
        CB["DiagnosticsCallback<br/>Welford spikes &amp; HTML/JSON"]
    end

    RB & PB -->|"RolloutSample / log_probs"| FW
    RF -->|"RewardOutcome"| ADV
    RP -->|"ref / teacher / real_score"| LOSS
    FW --> ADV --> LOSS
    LOSS -->|"Verified grad signals"| VG --> OPT
    LOSS -->|"TrainEvent::StepEnd"| CB
```

:::cards
@card [RLVR] Reasoning, Policy Gradients & Cascade RL (`rl::`)
`GrpoTrainer` (GRPO, Dr.GRPO, DAPO, RLOO), `AgenticGrpoTrainer`, `PpoTrainer`, `CascadeRlOrchestrator` (Stage 1 offline `alignment::` MPO/DPO -> Stage 2 online `rl::` GRPO under unified `CascadeKlHandoff`), `SftTrainer` (`supervised::`), and `RewardTrainer` (`alignment::`).

@card [OFFLINE] Preference Optimization (`alignment::`)
`DpoTrainer` drives 6 objectives (`Sigmoid` DPO, `Ipo`, `Cdpo`, `SimPo`, `Kto`, `Orpo`) alongside `DiffusionDpoTrainer` and `AudioLmDpoTrainer`. Pick `SimPO` or `ORPO` when GPU memory cannot hold a frozen reference model.

@card [DISTILL] Flow-Map, Depth, ASR, World & Score Distillation (`distill::`)
`OpdTrainer`, `DepthDistillationTrainer` (`Ladder`/`TopTeacher`), `DmdTrainer` (DMD2), `ScmTrainer` (`sCM`/TrigFlow), `MeanFlowTrainer` (1-NFE average velocity JVP), `ShortcutScfmTrainer` (2-step self-consistency), `OfflineStreamingConsistencyTrainer` (offline -> 160 ms streaming ASR), `SelfForcingVideoTrainer`, `CausVidWorldDistillTrainer` (causal action-guided world distillation), `AudioLmOpdTrainer`, and `ReflTrainer`.

@card [MULTIMODAL RL] Diffusion, Video & Speech (`rl::`)
`FlowGrpoTrainer` (with `GrpoGuardConfig` per-timestep log-ratio variance normalization), `VideoGrpoTrainer` (temporal smoothness + flicker penalties), and `AudioLmGrpoTrainer` (hierarchical RVQ codebooks + exact Levenshtein `negative_wer_reward`).

@card [PHYSICAL AI] Robotics Flow RL & World Control (`rl::`)
`RoboticsChunkPpoTrainer` (`ActionSafetyBounds` + Dyna WAM), `ReinFlowTrainer` (learnable Gaussian SDE exploration on flow policies), `FlowQlearningTrainer` (FQL: 1-step distilled actor + Q-critic with zero ODE BPTT), `MappoTrainer`, `EnvPpoTrainer`, `SacTrainer`, `DqnTrainer`, and `DreamerTrainer`.
:::

## 2. RLVR Post-Training Step Order

One `GrpoTrainer::step` executes rollout generation, host reward scoring, Rust advantage/KL computation, and verified parameter updates in strict order.

```mermaid
sequenceDiagram
    autonumber
    participant Policy as PolicyBackend
    participant Sampler as RolloutBackend
    participant Reward as RewardCallback
    participant Core as Advantage & KL Core
    participant Grads as VerifiedGrads
    participant Opt as Optimizer & Sync

    Policy->>Sampler: generate(prompts, group_size=K)
    Sampler-->>Core: RolloutSample[K] (old_log_probs, token_ids)
    Sampler->>Reward: score(samples) via polyglot SPI
    Reward-->>Core: RewardOutcome[K]
    Policy->>Core: compute_log_probs + ref_log_probs
    Core->>Grads: clipped surrogate + K3 KL grad_signals
    Grads->>Opt: clip_and_verify -> step_verified
    Opt-->>Sampler: WeightSyncPort::sync_weights(gen)
```

:::steps
#### 1. Sample a rollout group
`RolloutBackend::generate(prompts, group_size)` emits $K$ trajectories (`RolloutSample`) per prompt with behavior-policy `old_log_probs` and optional cached `ref_log_probs`. For DAPO dynamic sampling, filter and resample zero-variance groups ($\sigma_g \approx 0$) inside the rollout backend.

#### 2. Score via polyglot reward callback
`RewardFn` or weighted `CompositeReward` scores every trajectory using math/code verifiers, neural RMs, CLIP/PickScore, or ASR WER across Rust, Python, TypeScript, C++20, C#, Java, or Go, returning `RewardOutcome` scalars and per-component breakdowns.

#### 3. Compute normalized advantages and KL guard
`NumericFirewall` validates `LogProbF32` ($v \le 0.0$ and finite) and clamps log-ratios to `[-20.0, 20.0]` before exponentiation. Group advantages (`StandardGrpo`, `DrGrpo`, or `Rloo`) combine with asymmetric clipping (`clip_low`, `clip_high`) and Schulman `KlEstimator::K3`.

#### 4. Apply verified gradient step and sync weights
Inside `PolicyBackend::apply_step`, `VerifiedGrads::clip_and_verify` checks `NaN`/`Inf` and clips global $L_2$ norm in one pass, issuing a compile-time witness for `Optimizer::step_verified`. Every `weight_sync_every` steps, `snapshot_params` pushes updated weights to `WeightSyncPort`.
:::

## 3. Algorithm Comparisons & Core Objectives

:::compare
@col a GRPO / Dr.GRPO / RLOO (Online RLVR)
- Generates fresh on-policy groups ($K = 4\text{–}16$) per prompt; eliminates the critic network.
- Supports DAPO **Clip-Higher** (`clip_low=0.2`, `clip_high=0.28`), `kl_beta=0.0..0.04`, and `KlEstimator::K3`.
- Use `DrGrpo` to remove $1/\sigma_g$ difficulty bias and length bias on long reasoning chains.

@col b DPO / SimPO / ORPO (Offline Preference)
- Trains directly on static `(chosen, rejected)` pairs or unpaired `KTO` binary logs (`step_kto`); needs no rollout engine.
- `IPO` and `cDPO` resist overfitting on noisy human preference labels.
- `SimPO` (`beta=2.0..2.5`, `gamma=0.5..1.5`, `length_normalize=true`) and `ORPO` require no reference model.
:::

### GRPO / Dr.GRPO / RLOO Clipped Surrogate

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{N}\sum_{t=1}^{N} \min\!\left(\rho_t A_t,\; \mathrm{clip}(\rho_t, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}) A_t\right) + \beta_{\text{KL}}\, \widehat{D}_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$$

where $\rho_t = \exp(\mathrm{clamp}(\log\pi_\theta(a_t) - \log\pi_{\text{old}}(a_t), -20, 20))$ and non-negative Schulman `KlEstimator::K3` is $e^{\log\pi_{\text{ref}} - \log\pi_\theta} - (\log\pi_{\text{ref}} - \log\pi_\theta) - 1$.

- **`StandardGrpo` (default)**: $A_i = \frac{r_i - \mu_g}{\sigma_g + \epsilon}$ ($\epsilon = 10^{-6}$), scale-invariant per prompt.
- **`DrGrpo`** (`GrpoGroupNormalizer::dr_grpo()`): $A_i = r_i - \mu_g$, removes $1/\sigma_g$ outlier weighting and length bias.
- **`Rloo`** (`RlooEstimator`): $A_i = r_i - \frac{1}{K - 1}\sum_{j \neq i} r_j = \frac{K}{K - 1}(r_i - \mu_g)$, unbiased leave-one-out baseline.

### DPO & Reference-Free SimPO

$$\mathcal{L}_{\text{DPO}}(\theta) = -\log\sigma\!\big(\beta(\Delta_\theta - \Delta_{\text{ref}})\big), \qquad \Delta = \log\pi(y^+) - \log\pi(y^-)$$

$$\mathcal{L}_{\text{SimPO}}(\theta) = -\log\sigma\!\left(\beta\!\left(\frac{1}{|y^+|}\log\pi_\theta(y^+) - \frac{1}{|y^-|}\log\pi_\theta(y^-)\right) - \gamma\right)$$

### On-Policy Distillation (`OpdTrainer` / Hybrid OPD+RLVR)

`OpdTrainer` generates rollouts from the student and queries a frozen `TeacherPolicy` for scalar sampled log-probs $\ell_t$ (zero full-vocabulary logits across RPC). Default `ReverseKl` uses K3 $e^{\ell_t - \ell_s} - (\ell_t - \ell_s) - 1$; attaching `with_reward_fn` with `rl_weight > 0.0` forms hybrid per-token advantages inside a clipped PPO surrogate:

$$A_t = w_{\text{rl}} A_{\text{RL}} + w_{\text{opd}}(\ell_t - \ell_s)$$

### Masked On-Policy Surrogates (`ppo_clip_loss_masked`, `cispo_loss_masked`, `gspo_loss_masked`)

In multi-turn tool use and agentic trajectories, tokens produced by external tools or environments (`loss_mask[t] == 0`) must contribute exact `0.0` loss and exact `0.0` gradient. `synop-framework::rl::losses::policy` (and C99 `synop_c_rl.h`) provides three masked objectives behind the unified `surrogate_policy_loss_masked(SurrogateObjective, ...)` dispatcher:

- **`ppo_clip_loss_masked`**: Token-level clipped surrogate averaged strictly over active tokens $M = \{t : \text{mask}_t \ne 0\}$, zeroing gradients on clipped and masked positions.
- **`cispo_loss_masked` (CISPO)**: Clips only the detached importance-sampling weight so clipped active tokens retain non-vanishing gradient $-\operatorname{clip}(r_t, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}) A_t / |M|$:
  $$\mathcal{L}_{\text{CISPO}} = -\frac{1}{|M|}\sum_{t \in M} \operatorname{sg}\!\big(\operatorname{clip}(r_t, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})\big)\, A_t \log \pi_\theta(a_t) + \beta_{\text{KL}} \widehat{D}_{\text{KL}}$$
- **`gspo_loss_masked` (GSPO)**: Sequence-level length-normalized geometric importance ratio over active tokens:
  $$s = \exp\!\left(\operatorname{clamp}\!\left(\frac{1}{|M|}\sum_{t \in M} (\log\pi_{\theta,t} - \log\pi_{\text{old},t}),\, -20,\, 20\right)\right), \qquad \mathcal{L}_{\text{GSPO}} = -\min\!\big(s \bar{A},\, \operatorname{clip}(s, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}) \bar{A}\big) + \beta_{\text{KL}} \widehat{D}_{\text{KL}}$$

### Agentic, Multi-Agent & Robotics Action-Chunk Trainers

- **`AgenticGrpoTrainer` (`AgenticGrpoConfig`)**: Multi-turn tool-use and multi-agent role-graph RLVR combining `<tool_response>` masking (`loss_mask`), selectable `SurrogateObjective::{PpoClip, Cispo, Gspo}`, DAPO `drop_zero_std_groups=true` + Clip-Higher (`0.2 / 0.28`), per-turn discounted process rewards (`turn_gamma=0.99`, `turn_reward_weight=1.0`), and async staleness guard (`max_policy_lag`).
- **CTDE `MappoTrainer` (`MappoConfig`)**: Multi-Agent PPO toggling between CTDE MAPPO (`use_centralized_critic=true`, centralized critic $V_i(s_{\text{global}})$ with decentralized actors $\pi_i(a_i \mid o_i)$) and IPPO (`use_centralized_critic=false`, local critics $V_i(o_i)$), cooperative/individual reward blending $w r_i + (1 - w) r_{\text{team}}$ (`individual_reward_weight=0.5`), and per-agent GAE.
- **`RoboticsChunkPpoTrainer` (`RoboticsChunkPpoConfig`)**: Receding-horizon `[horizon * action_dim]` VLA action-chunk PPO enforcing Layer 4 `ActionSafetyBounds`-aligned joint limits `[low, high]` and consecutive slew-rate limits `max_action_delta` via `clamp_action_chunk_safe` (`safety_penalty_coef=0.1`), pretrained BC/VLA reference KL anchoring (`kl_beta=0.05`, `KlEstimator::K3`), and optional Dyna World-Action-Model (`ChunkWorldImaginer`) synthetic imagination mixing (`imagination_horizon`, `imagined_loss_weight=0.5`).

### Calibrated Decision RL (`RLCD`: `ProperScoringRule`, `tree_path_calibrated_step`, `rlcd_reward_from_outcome`)

`synop-framework::rl::calibrated_decision` trains non-autoregressive System-1 decision policies over temperature-scaled candidate probabilities $p = \operatorname{softmax}(s / \tau)$ using strictly proper scoring rules (`ProperScoringRule::{LogScore, BrierScore, SphericalScore, CalibratedHybrid}` + smooth `TreeListwiseMarginLoss`), optional frozen reference $\mathrm{KL}(p_\theta \| p_{\text{ref}})$ anchoring (`CalibratedDecisionObjective`), hard or soft simplex targets (`DecisionTarget::{Hard, Soft}`), exact trie-edge backpropagation (`tree_path_calibrated_step`, where shared root prefixes receive exact `0.0` gradient), and strictly proper bounded rewards in $[0, 1]$ (`rlcd_reward_from_outcome`) for RLVR rollout trainers. For complete derivations and 7-language call signatures, see [Calibrated System-1 Decisions & RLCD](../concepts/calibrated-decisions-and-rlcd.md).

### Elastic Depth Distillation (`synop-framework::distill::depth_distillation` — Non-RL)

Strictly organized under `distill::` (non-RL), `DepthDistillationTrainer` aligns shallower recurrent loops $k \in \{1, \dots, K_{\max}-1\}$ with deeper loops using either `DepthDistillationMode::Ladder` ($k \leftarrow k + 1$, default) or `DepthDistillationMode::TopTeacher` ($k \leftarrow K_{\max}$) generated by `depth_ladder_schedule(max_loops, mode)`. `depth_distillation_step` evaluates Hinton $T^2$-scaled `OpdDivergenceKind` losses (`ForwardKl`, `ReverseKl`, `GeneralizedJsd`, `SkewKl`), optional unscaled ground-truth CE (`ce_weight`), and optional frozen anchor Forward-KL (`anchor_kl_weight`, default `0.05`) with exact analytical `f64` gradients (`d_student_logits`), while reporting the exact theoretical 1-token `loop_draft` self-speculative acceptance probability $\sum_v \min(p_T(v), p_S(v))$. See [Looped Models & DLoop Acceleration](../concepts/looped-models-and-dloop-acceleration.md) for equations and 7-language bindings.

### 6-Domain Multimodal & Physical AI Post-Training Extensions (`distill::` & `rl::`)

Seven additional live trainers extend Layer 6 across flow distillation, streaming ASR, causal world models, cascaded alignment->RL, and continuous-action robotics while preserving strict `distill::` vs `rl::` separation:

- **`distill::MeanFlowTrainer` & `distill::ShortcutScfmTrainer`**: Few-step / 1-NFE flow-map velocity distillation (`mean_flow_step` via JVP average-velocity identity with adaptive weighting $1 / (\|\Delta\|^2 + c)^p$; `shortcut_scfm_step` enforcing $s_\theta(x_t, t, 2d) = \frac{1}{2}(s_1 + s_2)$ with optional base flow-matching and cumulative trajectory anchors).
- **`distill::OfflineStreamingConsistencyTrainer` & `distill::CausVidWorldDistillTrainer`**: `OfflineStreamingConsistencyTrainer` distills full-context offline acoustic encoders into low-latency causal streaming ASR chunks (`streaming_chunk_ms = 160.0`, `temperature = 2.0`, `ForwardKl`); `CausVidWorldDistillTrainer` combines score matching, normalized DMD, and `ActionGuidanceScores` to convert bidirectional video DiTs into causal interactive world models.
- **`rl::CascadeRlOrchestrator`**: Executes Stage 1 offline preference alignment (`alignment::` MPO/DPO) followed by Stage 2 online RL (`rl::` GRPO) under a shared `CascadeKlHandoff` KL budget (`total_kl_budget = 1.0`, `offline_kl_budget_fraction = 0.4`, `CascadeTransitionPolicy`).
- **`rl::GrpoGuardConfig` & `rl::negative_wer_reward`**: `grpo_guard_regulated_ratio` normalizes cross-group log-ratio variance per diffusion timestep (`target_std = 0.2`) before asymmetric clipping (`eps_low = 0.2`, `eps_high = 0.28`) to prevent reward hacking in `FlowGrpoTrainer`; `negative_wer_reward` computes exact Levenshtein $-\text{WER} \in (-\infty, 0.0]$ for `AudioLmGrpoTrainer`.
- **`rl::ReinFlowTrainer` & `rl::FlowQlearningTrainer` (FQL)**: `ReinFlowTrainer` (`reinflow_step_loss`) injects learnable bounded Gaussian SDE exploration into flow policies with exact `(d_mu, d_log_sigma)` policy-gradient updates; `FlowQlearningTrainer` (`fql_step`) pairs multi-step Flow BC, Bellman TD critic updates, and a 1-step distilled actor (`alpha_distill = 10.0`) with **zero ODE backpropagation-through-time**.

For complete derivations, architecture diagrams, and 7-language call signatures, see [Multimodal, Looped Diffusion, Intern-S2-Mobius & Physical AI](../concepts/multimodal-looped-diffusion-and-physical-ai.md).

## 4. Runnable Examples (All 7 Languages)

Every binding executes the same Rust training step while enforcing host memory safety and error translation (`PyO3` GIL + `PyErr`, Node-API v9 `EnvScope` + `using`, C99 `PanicFirewall` + C++20 `Expected<T>`, Unity IL2CPP `GCHandle` + `[AOT.MonoPInvokeCallback]`, Java 23 `Arena.ofShared()` + `Linker.upcallStub`, and Android JNI `NewGlobalRef`).

:::tabs group=lang
@tab [rs] Rust
```rust
use std::sync::Arc;
use synop_math::{Optimizer, VerifiedGrads};
use synop_dtype::{LogProbF32, PositiveF32};
use synop_framework::{
    DiagnosticsCallback, DiagnosticsCallbackConfig,
    rl::{CompositeReward, GrpoAdvantageKind, GrpoConfig, GrpoTrainer, KlEstimator},
};

// 1. Validate policy log-probs at the boundary (rejects > 0.0 or NaN/Inf).
let lp = LogProbF32::try_new(-0.42)?;
let _raw: f32 = lp.get();

// 2. Inside PolicyBackend::apply_step, issue a compile-time VerifiedGrads witness:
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

if let Some(html) = diag_cb.export_latest_html() {
    std::fs::write("grpo_diagnostics.html", html)?;
}
```

@tab [py] Python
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

@tab [ts] TypeScript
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

@tab [cpp] C++20
```cpp
#include "synop/rl_trainers.hpp"

auto cfg = synop::rl::default_env_ppo_config();
cfg.num_envs = 4; cfg.obs_dim = 8; cfg.action_dim = 2; cfg.rollout_steps = 32;
// EnvPpoTrainer binds C++ lambdas via static noexcept trampolines + void* user_data
// and an optional SynopRlDropFn destructor, returning synop::Expected<EnvPpoTrainer>
// so -fno-exceptions engines (UE5) handle errors without C++ exceptions across C99 ABI.
```

@tab [cs] C# / Unity
```csharp
// Managed callbacks are pinned via GCHandle and dispatched through IL2CPP AOT-safe static stubs;
// the native Drop trampoline frees the GCHandle deterministically on disposal.
[AOT.MonoPInvokeCallback(typeof(SynopRlRewardSampleFn))]
private static SynopStatus RewardTrampoline(
    ref SynopRlSampleViewNative sample, IntPtr userData, out float outScore)
{
    var cb = (Func<RlSampleView, float>)GCHandle.FromIntPtr(userData).Target!;
    outScore = cb(RlSampleView.FromNative(ref sample));
    return SynopStatus.Ok;
}
```

@tab [java] Java 23 / Android
```java
// Java 23 Panama FFM: pins Linker.upcallStub pointers in Arena.ofShared(),
// closed only after synop_rl_grpo_trainer_free finishes in try-with-resources.
try (GrpoTrainer trainer = GrpoTrainer.create(
        cfg, policyLogProbsFn, policyApplyStepFn, rolloutFn, rewardFn, refLogProbsFn, null).unwrap()) {
    RlStepSummary s = trainer.step(List.of(new RolloutPrompt(1L, new int[]{1, 2, 3}))).unwrap();
}

// Android JNI: caches JavaVM* + NewGlobalRef(callback), checking ExceptionCheck after every upcall.
long[] outHandle = new long[1];
int st = SynopJniBridge.rlSyncVecEnvCreate(numEnvs, obsDim, actionDim, envCallback, outHandle);
```

@tab [go] Go (cgo)
```go
// Go cgo calls libsynop_ffi directly for RLCD proper scoring and masked agentic surrogates.
probs, dLogits, res, err := synop.CalibratedDecisionLoss(
	[]float64{2.1, -0.4, 0.3}, // candidateLogits
	[]float64{1.8, -0.2, 0.1}, // refLogits (or nil)
	0,                         // targetClass
	synop.ScoringHybrid,
	0.05, // klCoef
	1.0,  // temperature
)
if err != nil {
	log.Fatal(err)
}
reward, err := synop.RlcdReward(probs, 0, synop.ScoringBrier)
_, _ = dLogits, res
```
:::

## 5. Deep Reference

:::details Complete 31 Live Post-Training & RL Trainers Matrix (15 RL · 11 Distill · 4 Alignment · 1 Supervised)
Every trainer wraps `TrainConfig` (`learning_rate`, `max_grad_norm`, `weight_sync_every`, `seed`) or a dedicated validated config struct and emits `TrainEvent::StepEnd` to `CallbackChain`. Pure RL trainers live under `synop_framework::rl::trainers` (15); peer distillation/direct-reward (11), offline alignment (4), and supervised SFT (1) trainers live strictly under `distill`, `alignment`, and `supervised`.

| # | Module / Family | Trainer | Config Struct | Key Defaults & Modes | Metric Prefix |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `rl::llm` | `GrpoTrainer` | `GrpoConfig` | `group_size=4`, `ppo_epochs=1`, `clip_low=0.2`, `clip_high=0.2`, `kl_beta=0.04`, `kl_estimator=K3`, `StandardGrpo`/`DrGrpo`/`Rloo` | `grpo/*` (`loss`, `reward_mean`, `kl`, `clip_fraction`) |
| 2 | `rl::llm` | `AgenticGrpoTrainer` | `AgenticGrpoConfig` | `<tool_response>` masking, `SurrogateObjective::{PpoClip,Cispo,Gspo}`, DAPO `drop_zero_std_groups=true`, `clip_high=0.28`, `turn_gamma=0.99`, `max_policy_lag` | `agentic_grpo/*` (`loss`, `reward_mean`, `kl`, `clip_fraction`) |
| 3 | `rl::llm` | `PpoTrainer` | `PpoConfig` | `GaeEstimator`: `ppo_epochs=2`, `gamma=1.0`, `gae_lambda=0.95`, `clip_range=0.2`, `vf_coef=0.5`, `entropy_coef=0.01`, `kl_coef=0.05` | `ppo/*` (`loss`, `policy_loss`, `value_loss`, `approx_kl`) |
| 4 | `alignment::` | `DpoTrainer` | `DpoConfig` | `beta=0.1`, `length_normalize=false`; 6 variants: `Sigmoid`, `Ipo`, `Cdpo`, `SimPo`, `Kto` (`step_kto`), `Orpo` | `dpo/*`, `orpo/*`, `kto/*` (`loss`, `margin`, `accuracy`) |
| 5 | `supervised::` | `SftTrainer` | `SftConfig` | `completion_only=true` (`sft_masked_ce_loss`, `loss_mask=false` zeroes prompt grads) | `sft/*` (`loss`, `perplexity`) |
| 6 | `alignment::` | `RewardTrainer` | `RewardConfig` | `margin=0.0`, Bradley-Terry $-\log\sigma(r(y^+) - r(y^-) - m)$ | `rm/*` (`loss`, `accuracy`, `margin`) |
| 7 | `distill::` | `OpdTrainer` | `OpdConfig` | `group_size=2`, `distill_weight=1.0`, `rl_weight=0.0`, `clip_range=0.2`; `ReverseKl`, `ForwardKl`, `GeneralizedJsd{beta}`, `SkewKl{alpha}` | `opd/*` (`loss`, `distill_loss`, `mean_log_ratio`) |
| 8 | `distill::` | `DmdTrainer` | `DmdConfig` | `fake_score_lr=1e-4`, `fake_score_steps_per_gen_step=2`, `normalize_dmd_grad=true`, `gan_weight=0.0`, `regression_anchor_weight=0.0` | `dmd/*` (`loss`, `fake_score_loss`, `gan_loss`) |
| 9 | `distill::` | `ScmTrainer` | `ScmConfig` | TrigFlow $x_t = \cos(\frac{\pi}{2}t)x_0 + \sin(\frac{\pi}{2}t)\epsilon$, Pseudo-Huber `huber_c=0.05`, `tangent_warmup_steps=10` | `scm/*` (`loss`, `warmup_scale`) |
| 10 | `rl::diffusion` | `FlowGrpoTrainer` | `FlowGrpoConfig` (+ `GrpoGuardConfig`) | 5D `[B,T,C,H,W]` SDE log-probs (`ddpo_flow_grpo_loss`): `group_size=4`, `clip_low=0.1`, `clip_high=0.1`, `kl_beta=0.02`, `video_early_step_boost=1.0`; optional `grpo_guard_regulated_ratio` (`target_std=0.2`, `eps_low=0.2`, `eps_high=0.28`) | `flow_grpo/*` (`loss`, `reward_mean`, `kl`, `clip_fraction`) |
| 11 | `alignment::` | `DiffusionDpoTrainer` | `DiffusionDpoConfig` | Denoising error margin vs. ref; `beta=100.0` (`500..5000` pixel/latent MSE; `1..10` velocity targets) | `diffusion_dpo/*` (`loss`, `margin`, `accuracy`) |
| 12 | `distill::` | `ReflTrainer` | `ReflConfig` | Direct $-\text{reward\_scale}\cdot\nabla_x R(x_0)$ via `DRaFT-K`: `reward_scale=1.0`, `anchor_weight=0.1`, `trunc_backprop_steps=1` | `refl/*` (`loss`, `reward_mean`, `anchor_loss`) |
| 13 | `rl::video` | `VideoGrpoTrainer` | `VideoGrpoConfig` | `group_size=4`, `clip_low=0.1`, `clip_high=0.1`, `kl_beta=0.02`, `temporal_smoothness_penalty=0.1`, `flicker_penalty=0.2`, `early_chunk_weight=1.25` | `video_grpo/*` (`loss`, `reward_mean`, `temporal_penalty`) |
| 14 | `distill::` | `SelfForcingVideoTrainer` | `SelfForcingConfig` | Student KV-cached chunks (`SelfForcingVideoItem`) + DMD2: `fake_score_lr=1e-4`, `fake_score_steps_per_gen_step=2`, `boundary_continuity_weight=0.1`, `grad_horizon_chunks=None` | `self_forcing/*` (`loss`, `fake_score_loss`, `continuity_loss`) |
| 15 | `rl::audio_lm` | `AudioLmGrpoTrainer` | `AudioLmGrpoConfig` | `rvq_multi_codebook_grpo_loss` + `audio_text_alignment_loss` + `negative_wer_reward`: `text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `alignment_penalty_weight=0.05` | `audio_grpo/*` (`loss`, `reward_mean`, `alignment_penalty`) |
| 16 | `alignment::` | `AudioLmDpoTrainer` | `AudioLmDpoConfig` | `beta=0.1`, `loss_kind=Sigmoid`/`Ipo`/`Cdpo`/`SimPo`, `text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `length_normalize=true` | `audio_dpo/*` (`loss`, `margin`, `accuracy`) |
| 17 | `distill::` | `AudioLmOpdTrainer` | `AudioLmOpdConfig` | `group_size=2`, `mode=SpeechToSpeech` or `TextTeacherToAudioStudent`, `divergence=ReverseKl`, `acoustic_anchor_weight=0.2` | `audio_opd/*` (`loss`, `distill_loss`, `acoustic_anchor_kl`) |
| 18 | `rl::control` | `EnvPpoTrainer` | `EnvPpoConfig` | `SyncVecEnv` + `ControlActorCritic`: `rollout_steps=32`, `ppo_epochs=4`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, `vf_coef=0.5`, `entropy_coef=0.01` | `env_ppo/*` (`loss`, `policy_loss`, `value_loss`, `entropy`) |
| 19 | `rl::control` | `SacTrainer` | `SacConfig` | Twin-Q + Polyak + `ReplayBuffer`: `gamma=0.99`, `tau=0.005`, `batch_size=32`, `learning_starts=32`, `initial_alpha=0.2`, `auto_alpha=true`, `target_entropy=-1.0`, `alpha_lr=3e-4` | `sac/*` (`critic_loss`, `actor_loss`, `alpha`, `alpha_loss`) |
| 20 | `rl::control` | `DqnTrainer` | `DqnConfig` | Double-DQN (`double_dqn_huber_loss`): `gamma=0.99`, `batch_size=32`, `learning_starts=32`, `target_update_every=10`, `target_tau=1.0`, `huber_delta=1.0`, `eps=1.0->0.05` over `500` steps | `dqn/*` (`loss`, `epsilon`, `mean_q`) |
| 21 | `rl::multi_agent` | `MappoTrainer` | `MappoConfig` | CTDE MAPPO (`use_centralized_critic=true`) / IPPO, `individual_reward_weight=0.5`, `rollout_steps=32`, `ppo_epochs=4`, `gamma=0.99`, `gae_lambda=0.95` | `mappo/*` (`loss`, `policy_loss`, `value_loss`, `reward_mean`) |
| 22 | `rl::robotics` | `RoboticsChunkPpoTrainer` | `RoboticsChunkPpoConfig` | Receding-horizon action chunks + `clamp_action_chunk_safe` (`safety_penalty_coef=0.1`), BC KL anchor (`kl_beta=0.05`), Dyna WAM `ChunkWorldImaginer` (`imagination_horizon`) | `robotics_ppo/*` (`loss`, `kl`, `safety_violations`, `reward_mean`) |
| 23 | `rl::world` | `DreamerTrainer` | `DreamerConfig` | RSSM (`world_dynamics_kl_loss` free-bits) + `dreamer_lambda_returns` + `symlog`/`symexp`: `world_model_lr=3e-4`, `batch_size=16`, `learning_starts=16`, `imagination_horizon=8`, `gamma=0.99`, `lambda=0.95` | `dreamer/*` (`total_loss`, `world_model_loss`, `dynamics_kl`, `actor_loss`, `critic_loss`) |
| 24 | `distill::` | `DepthDistillationTrainer` | `DepthDistillationConfig` | `max_loops=4`, `temperature=1.0`, `DepthDistillationMode::{Ladder,TopTeacher}`, `OpdDivergenceKind::{ForwardKl,ReverseKl,GeneralizedJsd,SkewKl}`, `kl_weight=1.0`, `ce_weight=0.0`, `anchor_kl_weight=0.05` | `depth_distill/*` (`total_loss`, `mean_pair_loss`, `anchor_kl_loss`, `mean_accept_prob`, `top1_match_rate`) |
| 25 | `distill::` | `MeanFlowTrainer` | `MeanFlowConfig` | 1-NFE average velocity JVP (`mean_flow_step`): `adaptive_p=1.0`, `adaptive_c=1e-3`, optional `jvp_clip_norm` | `mean_flow/*` (`loss`, `mse_loss`, `adaptive_weight`, `one_step_nfe_residual`) |
| 26 | `distill::` | `ShortcutScfmTrainer` | `ShortcutScfmConfig` | 2-step velocity self-consistency (`shortcut_scfm_step`): `sc_weight=1.0`, `fm_weight=0.25`, `cumulative_weight=0.1` | `shortcut_scfm/*` (`total_loss`, `sc_loss`, `fm_loss`, `cumulative_loss`) |
| 27 | `distill::` | `OfflineStreamingConsistencyTrainer` | `AsrConsistencyConfig` | Offline teacher -> causal streaming ASR consistency: `temperature=2.0`, `divergence=ForwardKl`, `distill_weight=1.0`, `ce_weight=0.5`, `streaming_chunk_ms=160.0` | `asr_consistency/*` (`total_loss`, `distill_loss`, `ce_loss`) |
| 28 | `distill::` | `CausVidWorldDistillTrainer` | `CausVidConfig` | Causal action-conditioned world distillation: `score_matching_weight=1.0`, `dmd_weight=0.5`, `normalize_dmd=true`, `action_guidance_weight=0.25`, `action_guidance_scale=1.0`, `frame_weight_decay=1.0` | `causvid/*` (`total_loss`, `score_matching_loss`, `dmd_loss`, `action_guidance_loss`) |
| 29 | `rl::llm` | `CascadeRlOrchestrator` | `CascadeRlConfig` | Serialized Stage 1 offline MPO/DPO (`dpo_beta=0.1`, `min_offline_steps=4`) -> Stage 2 online GRPO (`clip_low=0.2`, `clip_high=0.28`, `total_kl_budget=1.0`, `offline_kl_budget_fraction=0.4`) | `cascade_rl/*` (`stage`, `offline_loss`, `online_loss`, `kl_budget_used`) |
| 30 | `rl::robotics` | `ReinFlowTrainer` | `ReinFlowConfig` | Flow-SDE learnable Gaussian noise exploration (`reinflow_step_loss`): `clip_low=0.2`, `clip_high=0.2`, `entropy_coef=0.01`, `kl_beta=0.02`, `kl_estimator=K3`, `min_log_sigma=-10.0`, `max_log_sigma=2.0` | `reinflow/*` (`total_loss`, `policy_loss`, `entropy`, `kl_loss`, `approx_kl`) |
| 31 | `rl::robotics` | `FlowQlearningTrainer` | `FlowQlearningConfig` | Zero-ODE-BPTT 3-term FQL (`fql_step`): Flow BC + Bellman TD critic + 1-step distilled actor (`gamma=0.99`, `alpha_distill=10.0`, `bc_weight=1.0`, `critic_weight=1.0`, `actor_weight=1.0`) | `fql/*` (`total_loss`, `bc_loss`, `critic_loss`, `actor_loss`, `distill_mse`) |

#### `DpoTrainer` Six Preference Objectives (`PreferenceAlgorithm` / `DpoLossKind`)

| Algorithm | Config Variant | Mathematical Objective | Ref Model? |
| :--- | :--- | :--- | :--- |
| **DPO** | `Dpo(DpoLossKind::Sigmoid)` | $-\log\sigma(\beta(\Delta_\theta - \Delta_{\text{ref}}))$ | Yes |
| **IPO** | `Dpo(DpoLossKind::Ipo)` | $((\Delta_\theta - \Delta_{\text{ref}}) - \frac{1}{2\beta})^2$ | Yes |
| **cDPO** | `Dpo(DpoLossKind::Cdpo { label_smoothing })` | $(1-\varepsilon)(-\log\sigma(\beta h)) + \varepsilon(-\log\sigma(-\beta h))$ | Yes |
| **SimPO** | `Dpo(DpoLossKind::SimPo { gamma })` | $-\log\sigma(\beta(\frac{1}{\lvert y^+ \rvert}\log\pi(y^+) - \frac{1}{\lvert y^- \rvert}\log\pi(y^-)) - \gamma)$ | **No** |
| **KTO** | `Kto { desirable_weight, undesirable_weight }` | Prospect-theory loss on unpaired binary feedback (`step_kto`) | Yes |
| **ORPO** | `Orpo { lambda }` | $\mathcal{L}_{\text{SFT}}(y^+) - \lambda\log\sigma(\log(\text{odds}_\theta(y^+) / \text{odds}_\theta(y^-)))$ | **No** |

#### Modality-Specific Core Equations

- **DMD / DMD2 Score Matching (`DmdTrainer`)**:
  $$\nabla_\theta \mathcal{L}_{\text{DMD}} = \mathbb{E}_{z, t}\!\left[\frac{s_{\text{fake}}(x_t, t) - s_{\text{real}}(x_t, t)}{\mathrm{mean}(|x_{\text{fake}} - s_{\text{real}}|)}\, \frac{\partial x_{\text{fake}}}{\partial \theta}\right]$$
- **Diffusion-DPO (`DiffusionDpoTrainer`)**:
  $$\mathcal{L} = -\log\sigma\!\big(-\beta [(\|e_\theta^+\|^2 - \|e_{\text{ref}}^+\|^2) - (\|e_\theta^-\|^2 - \|e_{\text{ref}}^-\|^2)]\big)$$
- **Video Temporal Consistency (`VideoGrpoTrainer`)**:
  $$r_{\text{eff}} = r_{\text{raw}} - w_{\text{smooth}} \frac{1}{T-1}\sum_t \|f_{t+1} - f_t\|_2^2 - w_{\text{flicker}} \frac{1}{T-2}\sum_t \|f_{t+2} - 2 f_{t+1} + f_t\|_2^2$$
- **DreamerV3 Imagination $\lambda$-Returns (`DreamerTrainer`)**:
  $$R_t^\lambda = r_t + \gamma c_t \Big((1-\lambda) V_{t+1} + \lambda R_{t+1}^\lambda\Big), \qquad \mathrm{symlog}(x) = \mathrm{sign}(x)\ln(|x| + 1)$$

#### SPI Trait Contract (`crates/synop-framework/src/rl/spi.rs`)

| SPI Trait | Core Methods | Production Implementations |
| :--- | :--- | :--- |
| `PolicyBackend` | `compute_log_probs`, `compute_values`, `apply_step`, `weight_generation`, `snapshot_params` | SynOP native model, PyTorch/FSDP bridge, LoRA adapter |
| `RolloutBackend` | `generate(prompts, group_size) -> Vec<RolloutSample>` | `synop-serve`, remote vLLM/SGLang cluster, diffusion/flow sampler |
| `RewardFn` / `CompositeReward` | `score(samples) -> Vec<RewardOutcome>` | Math/code verifiers, neural RMs, CLIP/PickScore, ASR WER, RPC |
| `ReferencePolicy` / `TeacherPolicy` | Frozen `ref_log_probs` or `teacher_log_probs` (`CachedRefPolicy`) | Base weights, LoRA-disabled pass, larger teacher server |
| `WeightSyncPort` | `sync_weights(generation, params) -> WeightSyncReceipt` | `synop-serve::WeightHotSwapCoordinator`, NCCL broadcast, HTTP/gRPC |
| `GeneratorBackend` / `ScoreCriticBackend` | Few-step latent generator + frozen real score & online fake score critic | DiT / UNet / causal video DiT for DMD2, sCM, Self-Forcing |
| `DifferentiableReward` | Scalar reward + $\nabla_x R(x)$ in latent/pixel space | Differentiable aesthetic, PickScore, or physics heads (`ReflTrainer`) |
| `Env` / `VecEnv` / `SyncVecEnv` | `reset` / `step` with auto-reset on termination/truncation | Gymnasium, MuJoCo, IsaacLab, Unity ML-Agents, UE5, Android JNI |
| `ControlActorCritic` / `SacAgentBackend` / `DqnAgentBackend` / `WorldModelBackend` | Actor-critic, twin-Q, Q-network, and RSSM imagination backends | Continuous/discrete robotics policies & latent world models |

#### Scenario-to-Trainer Decision Matrix

| Scenario / Modality | Trainer | First Knobs to Tune |
| :--- | :--- | :--- |
| LLM math / code / tool-use with verifiable rewards | `GrpoTrainer` (`DrGrpo` + Clip-Higher) | `group_size=8..16`, `clip_high=0.28`, `kl_beta=0.0..0.01` |
| LLM RLHF with learned neural RM & dense credit | `PpoTrainer` | `gamma=1.0`, `kl_coef=0.05`, warm up critic (`vf_coef=0.5..1.0`) |
| Offline preference pairs (noisy vs. low VRAM) | `DpoTrainer` (`IPO` / `SimPO`) | `IPO` for noisy pairs; `SimPO` (`length_normalize=true`) drops ref |
| Unpaired thumbs-up / thumbs-down logs | `DpoTrainer` (`Kto`, `step_kto`) | Adjust `desirable_weight` / `undesirable_weight` |
| Distilling a 70B teacher into a 7B student | `OpdTrainer` (`ReverseKl` / `GeneralizedJsd`) | Add `rl_weight > 0` for hybrid OPD+RLVR |
| Aligning shallow loops of a looped transformer for `loop_draft` / elastic exit | `DepthDistillationTrainer` (`Ladder` / `TopTeacher`) | Tune `temperature`, `divergence`, and `anchor_kl_weight` (`0.05`); monitor `depth_distill/mean_accept_prob` |
| Compressing 50-step DiT/Flow into 1–4 steps | `MeanFlowTrainer`, `ShortcutScfmTrainer`, `DmdTrainer`, or `ScmTrainer` | `MeanFlowTrainer` for 1-NFE JVP flow maps; `ShortcutScfmTrainer` for self-consistent step doubling; `DmdTrainer` for adversarial sharpness |
| Image/video flow RL with non-differentiable rewards | `FlowGrpoTrainer` (+ `GrpoGuardConfig`) / `VideoGrpoTrainer` | Enable `grpo_guard_regulated_ratio` (`target_std=0.2`); `video_early_step_boost=1.2..1.5`; tune `flicker_penalty` |
| Offline preference -> online RLVR cascade (InternVL3.5) | `CascadeRlOrchestrator` | Budget KL across stages (`total_kl_budget=1.0`, `offline_kl_budget_fraction=0.4`, `CascadeTransitionPolicy`) |
| Diffusion with differentiable aesthetic/physics reward | `ReflTrainer` | `trunc_backprop_steps=1..4`, `anchor_weight=0.1` |
| Streaming causal video / action-guided world models | `SelfForcingVideoTrainer` / `CausVidWorldDistillTrainer` | Set `grad_horizon_chunks` or tune `action_guidance_weight` + `frame_weight_decay` |
| Speech Codec-LM RL, WER optimization, or streaming ASR distillation | `AudioLmGrpoTrainer` (+ `negative_wer_reward`), `AudioLmOpdTrainer`, `OfflineStreamingConsistencyTrainer` | Tune `codebook_weights`, `streaming_chunk_ms=160.0`, and `temperature=2.0` |
| Flow-policy robotics RL (online SDE vs. zero-BPTT offline/online) | `ReinFlowTrainer` / `FlowQlearningTrainer` (FQL) | `ReinFlowTrainer` (`min_log_sigma=-10`, `entropy_coef=0.01`); `FlowQlearningTrainer` (`alpha_distill=10.0`, zero ODE BPTT) |
| Fast parallel physics vs. expensive continuous robotics | `EnvPpoTrainer` / `SacTrainer` / `DreamerTrainer` | `EnvPpoTrainer` for 1000+ envs; `SacTrainer` (`target_entropy=-dim(A)`); `DreamerTrainer` (`imagination_horizon=8..15`) |
:::

:::details Stability Guards & Troubleshooting
#### Three-Layer Numerical Defense
1. **Domain-Typed Inputs & `NumericFirewall`**: `LogProbF32::try_new(v)` rejects positive or non-finite log-probs at entry. Every loss kernel checks `ensure_finite_f32`/`ensure_finite_f64` on inputs, outputs, and `MetricMap` scalars and clamps log-ratios to `[-20.0, 20.0]`.
2. **Compile-Time `VerifiedGrads` Witness**: `VerifiedGrads::clip_and_verify(&ctx, &mut grads, max_norm)` verifies finiteness and clips global $L_2$ norm in one pass; `Optimizer::step_verified` accepts no unverified gradient buffer.
3. **Real-Time `DiagnosticsCallback`**: Tracks 4th-order `OnlineWelfordState` over `loss` and `grad_norm`, flags non-finite metrics immediately, and halts cleanly (`CallbackAction::StopTraining`) when `stop_on_critical=true`.

#### Polyglot Callback Bridge Architecture
- **Rust**: Zero-overhead `Arc<dyn Trait>` (`Send + Sync`) in `synop-framework::rl::spi`.
- **Python (`src/python/rl_trainers.rs`)**: `Py<PyAny>` adapters acquire GIL via `Python::with_gil`, validate shapes, and round-trip `PyErr` through `FrameworkError::ExternalServiceError`.
- **TypeScript (`crates/synop-node/src/rl_trainers.rs`)**: `napi_create_reference` + `owner_thread: ThreadId` + RAII `EnvScope` + `Symbol.dispose` (`using`).
- **C99 / C++20 (`crates/synop-ffi/src/rl_trainers.rs`, `cpp/include/synop/rl_trainers.hpp`)**: `extern "C"` function pointers + `void* user_data` + `SynopRlDropFn`, wrapped in `PanicFirewall` and returning `synop::Expected<T>`.
- **C# / Unity IL2CPP (`csharp/src/SynOP/Rl/RlTrainers.cs`)**: `GCHandle.Alloc` pinned into `IntPtr userData`, dispatched via `static` `[AOT.MonoPInvokeCallback]` stubs and freed in the native `Drop` trampoline.
- **Java 23 Panama FFM & Android JNI (`jvm/synop-java`, `jvm/synop-jni/native/synop_jni.c`)**: `Linker.upcallStub` inside `Arena.ofShared()` (closed post-free), or `JavaVM*` + `NewGlobalRef` + `ExceptionCheck` + `DeleteGlobalRef`.

#### Failure Modes & Concrete Fixes

| Failure Mode | Tell-Tale Metrics | Root Cause | Concrete Fix in SynOP |
| :--- | :--- | :--- | :--- |
| **Reward Hacking** | `reward_mean` rockets while eval collapses; `approx_kl > 0.2` | Policy exploits proxy reward loopholes | Raise `kl_beta` (`0.02 -> 0.08`) with `KlEstimator::K3`; combine verifiable rules + RM in `CompositeReward` |
| **KL Explosion** | `kl_loss` spikes; `clip_fraction > 0.3`; `grad_norm` z-score `> 4.5` | LR too high, stale rollouts, or too many `ppo_epochs` | Cut LR 3×, set `ppo_epochs=1`, `weight_sync_every=1`, `stop_on_critical=true` |
| **Zero-Variance Groups** | `grpo/loss ≈ 0`, `grad_norm ≈ 0`, `reward_mean` stuck at `0` or `1` | All $K$ rollouts score identically ($A_i = 0$) | Raise `group_size` (`4 -> 16`), raise temperature (`0.7 -> 1.0`), resample degenerate groups (DAPO) |
| **Entropy Collapse** | `entropy_bonus -> 0`; repetitive template outputs | `clip_high` suppresses low-prob tokens or `entropy_coef=0` | Set DAPO Clip-Higher (`clip_low=0.2`, `clip_high=0.28`), switch to `DrGrpo`, enable `entropy_coef=0.01` / `auto_alpha=true` |
| **Length / Difficulty Bias** | Wrong answers hit `max_tokens` or shrink to stubs | Standard GRPO $1/\sigma_g$ upweights extreme groups; unnormalized DPO | Switch `StandardGrpo -> DrGrpo`; set `length_normalize=true` in `DpoConfig` / `AudioLmDpoConfig` |
| **Critic / Fake-Score Lag** | `ppo/value_loss` climbs; `dmd/loss` oscillates or blurs | Critic lags behind fast-moving policy/generator | Raise `fake_score_steps_per_gen_step` (`2 -> 4`) and `fake_score_lr` in `DmdConfig`/`SelfForcingConfig`; raise `vf_coef` |
:::

For C99 ABI layouts, UE5/Unity threading, and mobile packaging, see [08 — Polyglot Interop & Game/Mobile Engines](08-polyglot-interop-and-engines.md). For layer-wise Jacobian, gradient, and norm forensics, continue to [06 — Deep Diagnostics Suite](06-deep-diagnostics-suite.md).
