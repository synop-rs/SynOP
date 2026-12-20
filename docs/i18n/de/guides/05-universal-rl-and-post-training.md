# 05 — Universal RL & Post-Training (`synop-framework::rl`)

:::tldr
- **Ziel** | Alle 20 Live-Trainer für RL, Präferenzoptimierung, Destillation, Diffusion/Video/Audio und Regelung auf einem Rust-Numerikkern in 6 Sprachen ausführen.
- **Reihenfolge** | SPI-Callbacks implementieren -> Rollouts samplen & Rewards bewerten -> Advantages & KL-Guard berechnen -> `VerifiedGrads`-Update anwenden & Gewichte synchronisieren.
- **Garantie** | `LogProbF32`-Grenzprüfungen, `[-20, 20]`-Log-Ratio-Clamping, `NumericFirewall` und Compile-Time-`VerifiedGrads`-Nachweise in jedem Trainer.
:::

## 1. Einheitliche RL-Architektur

Schicht 6 (`synop-framework::rl`) entkoppelt numerische RL-Kernel über ein schmales Service Provider Interface (`crates/synop-framework/src/rl/spi.rs`) von Modell-Laufzeiten und Simulatoren. Die Trainer kapseln Advantage-Normalisierung, Loss-Mathematik, `NumericFirewall` und `CallbackChain`; Host-Code in Rust, Python, TypeScript, C++20/UE5, C#/Unity oder Java 23 liefert Rollouts, Rewards, Policy-Forward/Backward und Gewichtssynchronisation.

```mermaid
flowchart TD
    subgraph Rollout["1. Rollout & Verifier (6 Host-Sprachen)"]
        RB["RolloutBackend / Env<br/>Prompt-Gruppen &amp; VecEnv-Schritte"]
        RF["RewardFn / CompositeReward<br/>Verifier &amp; DifferentiableReward"]
        PB["PolicyBackend / Generator<br/>log_probs, Values, Latents"]
        RP["ReferencePolicy / Teacher<br/>Eingefrorene Ref &amp; ScoreCriticBackend"]
    end

    subgraph Guard["2. Advantage- & KL-Guard (Rust-Kern)"]
        FW["NumericFirewall<br/>LogProbF32 &amp; [-20, 20]-Clamp"]
        ADV["Advantage-Schätzer<br/>GRPO / Dr.GRPO / RLOO / GAE / Lambda"]
        LOSS["Reine Loss-Kernel<br/>Surrogate / DPO / OPD / DMD2 / SAC"]
    end

    subgraph Update["3. Verifiziertes Update & Telemetrie"]
        VG["VerifiedGrads::clip_and_verify<br/>Ein-Pass NaN/Inf + L2-Clip"]
        OPT["Optimizer::step_verified<br/>WeightSyncPort Hot-Swap"]
        CB["DiagnosticsCallback<br/>Welford-Spikes &amp; HTML/JSON"]
    end

    RB & PB -->|"RolloutSample / log_probs"| FW
    RF -->|"RewardOutcome"| ADV
    RP -->|"ref / teacher / real_score"| LOSS
    FW --> ADV --> LOSS
    LOSS -->|"Verifizierte Grad-Signale"| VG --> OPT
    LOSS -->|"TrainEvent::StepEnd"| CB
```

:::cards
@card [RLVR] Reasoning & Policy Gradients
`GrpoTrainer` (GRPO, Dr.GRPO, DAPO, RLOO), `PpoTrainer` (GAE Actor-Critic), `SftTrainer` und `RewardTrainer`. Wählen Sie `GrpoTrainer` für verifizierbare Mathe-/Code-/Tool-Rewards ohne Critic-Netz.

@card [OFFLINE] Präferenzoptimierung
`DpoTrainer` unterstützt 6 Zielfunktionen: `Sigmoid`-DPO, `Ipo`, `Cdpo`, `SimPo`, `Kto` (ungepaart) und `Orpo`. Wählen Sie `SimPO` oder `ORPO`, wenn der GPU-Speicher kein eingefrorenes Referenzmodell fasst.

@card [DISTILL] On-Policy- & Score-Destillation
`OpdTrainer` (OPD / GKD / Hybrid OPD+RLVR), `DmdTrainer` (DMD / DMD2) und `ScmTrainer` (`sCM` / TrigFlow). Beseitigt Exposure Bias und komprimiert 50-Schritt-Generatoren auf 1–4 Schritte.

@card [MULTIMODAL] Diffusion, Video & Audio-LM
`FlowGrpoTrainer`, `DiffusionDpoTrainer`, `ReflTrainer`, `VideoGrpoTrainer`, `SelfForcingVideoTrainer`, `AudioLmGrpoTrainer`, `AudioLmDpoTrainer` und `AudioLmOpdTrainer`. Unterstützt 5D-`[B, T, C, H, W]`-Latents, KV-gecachte kausale Chunks und hierarchische RVQ-Codebücher.

@card [CONTROL] Robotik & Weltmodelle
`EnvPpoTrainer` (`SyncVecEnv`), `SacTrainer` (Twin-Q + Auto-$\alpha$), `DqnTrainer` (Double-DQN + Huber) und `DreamerTrainer` (latente RSSM-Imagination mit `symlog`/`symexp`-Value-Heads).
:::

## 2. Ablauf eines RLVR-Post-Training-Schritts

Ein einzelner `GrpoTrainer::step` durchläuft Rollout-Erzeugung, Host-Reward-Bewertung, Rust-Advantage-/KL-Berechnung und verifiziertes Parameter-Update in fester Reihenfolge.

```mermaid
sequenceDiagram
    autonumber
    participant Policy as PolicyBackend
    participant Sampler as RolloutBackend
    participant Reward as RewardCallback
    participant Core as Advantage- & KL-Kern
    participant Grads as VerifiedGrads
    participant Opt as Optimierer & Sync

    Policy->>Sampler: generate(prompts, group_size=K)
    Sampler-->>Core: RolloutSample[K] (old_log_probs, token_ids)
    Sampler->>Reward: score(samples) via 6-Sprachen-SPI
    Reward-->>Core: RewardOutcome[K]
    Policy->>Core: compute_log_probs + ref_log_probs
    Core->>Grads: gecliptes Surrogate + K3-KL grad_signals
    Grads->>Opt: clip_and_verify -> step_verified
    Opt-->>Sampler: WeightSyncPort::sync_weights(gen)
```

:::steps
#### 1. Rollout-Gruppe samplen
`RolloutBackend::generate(prompts, group_size)` erzeugt $K$ Trajektorien (`RolloutSample`) pro Prompt samt Behavior-Policy-`old_log_probs` und optional gecachten `ref_log_probs`. Für dynamisches DAPO-Sampling filtern und resamplen Sie Null-Varianz-Gruppen ($\sigma_g \approx 0$) direkt im Rollout-Backend.

#### 2. Über 6-Sprachen-Reward-Callback bewerten
`RewardFn` oder gewichtetes `CompositeReward` bewertet jede Trajektorie mit Mathe-/Code-Verifiern, neuronalen RMs, CLIP/PickScore oder ASR-WER aus Rust, Python, TypeScript, C++20, C# oder Java und liefert `RewardOutcome`-Skalare plus Einzelkomponenten.

#### 3. Normalisierte Advantages & KL-Guard berechnen
`NumericFirewall` validiert `LogProbF32` ($v \le 0.0$ und endlich) und klemmt Log-Ratios vor der Exponentiation auf `[-20.0, 20.0]`. Gruppen-Advantages (`StandardGrpo`, `DrGrpo` oder `Rloo`) werden mit asymmetrischem Clipping (`clip_low`, `clip_high`) und Schulmans `KlEstimator::K3` kombiniert.

#### 4. Verifizierten Gradientenschritt anwenden & Gewichte synchronisieren
In `PolicyBackend::apply_step` prüft `VerifiedGrads::clip_and_verify` auf `NaN`/`Inf` und clippt die globale $L_2$-Norm in einem Pass; das erzeugte Compile-Time-Token schaltet `Optimizer::step_verified` frei. Alle `weight_sync_every` Schritte schiebt `snapshot_params` neue Gewichte über `WeightSyncPort`.
:::

## 3. Algorithmenvergleich & Kern-Zielfunktionen

:::compare
@col a GRPO / Dr.GRPO / RLOO (Online-RLVR)
- Erzeugt frische On-Policy-Gruppen ($K = 4\text{–}16$) pro Prompt; benötigt kein Critic-Netzwerk.
- Unterstützt DAPO **Clip-Higher** (`clip_low=0.2`, `clip_high=0.28`), `kl_beta=0.0..0.04` und `KlEstimator::K3`.
- Nutzen Sie `DrGrpo`, um $1/\sigma_g$-Schwierigkeits- und Längenbias in langen Reasoning-Ketten zu entfernen.

@col b DPO / SimPO / ORPO (Offline-Präferenz)
- Trainiert direkt auf statischen `(chosen, rejected)`-Paaren oder ungepaarten binären `KTO`-Logs (`step_kto`); ohne Rollout-Engine.
- `IPO` und `cDPO` widerstehen Overfitting bei verrauschten menschlichen Präferenzlabels.
- `SimPO` (`beta=2.0..2.5`, `gamma=0.5..1.5`, `length_normalize=true`) und `ORPO` benötigen kein Referenzmodell.
:::

### Gecliptes Surrogate für GRPO / Dr.GRPO / RLOO

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{N}\sum_{t=1}^{N} \min\!\left(\rho_t A_t,\; \mathrm{clip}(\rho_t, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}) A_t\right) + \beta_{\text{KL}}\, \widehat{D}_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$$

mit $\rho_t = \exp(\mathrm{clamp}(\log\pi_\theta(a_t) - \log\pi_{\text{old}}(a_t), -20, 20))$ und dem nicht-negativen Schulman-`KlEstimator::K3` $e^{\log\pi_{\text{ref}} - \log\pi_\theta} - (\log\pi_{\text{ref}} - \log\pi_\theta) - 1$.

- **`StandardGrpo` (Standard)**: $A_i = \frac{r_i - \mu_g}{\sigma_g + \epsilon}$ ($\epsilon = 10^{-6}$), skaleninvariant pro Prompt.
- **`DrGrpo`** (`GrpoGroupNormalizer::dr_grpo()`): $A_i = r_i - \mu_g$, entfernt $1/\sigma_g$-Ausreißergewichtung und Längenbias.
- **`Rloo`** (`RlooEstimator`): $A_i = r_i - \frac{1}{K - 1}\sum_{j \neq i} r_j = \frac{K}{K - 1}(r_i - \mu_g)$, unverzerrte Leave-One-Out-Baseline.

### DPO & referenzfreies SimPO

$$\mathcal{L}_{\text{DPO}}(\theta) = -\log\sigma\!\big(\beta(\Delta_\theta - \Delta_{\text{ref}})\big), \qquad \Delta = \log\pi(y^+) - \log\pi(y^-)$$

$$\mathcal{L}_{\text{SimPO}}(\theta) = -\log\sigma\!\left(\beta\!\left(\frac{1}{|y^+|}\log\pi_\theta(y^+) - \frac{1}{|y^-|}\log\pi_\theta(y^-)\right) - \gamma\right)$$

### On-Policy-Destillation (`OpdTrainer` / Hybrid OPD+RLVR)

`OpdTrainer` erzeugt Rollouts vom Student und fragt eine eingefrorene `TeacherPolicy` nach skalaren gesampelten Log-Probs $\ell_t$ ab (keine Vollvokabular-Logits über RPC). Standard-`ReverseKl` nutzt K3 $e^{\ell_t - \ell_s} - (\ell_t - \ell_s) - 1$; das Anhängen von `with_reward_fn` mit `rl_weight > 0.0` bildet hybride Token-Advantages im geclipten PPO-Surrogate:

$$A_t = w_{\text{rl}} A_{\text{RL}} + w_{\text{opd}}(\ell_t - \ell_s)$$

## 4. Lauffähige Beispiele (alle 6 Sprachen)

Jede Bindung führt denselben Rust-Trainingsschritt aus und erzwingt Host-Speichersicherheit sowie Fehlerübersetzung (`PyO3`-GIL + `PyErr`, Node-API-v9-`EnvScope` + `using`, C99-`PanicFirewall` + C++20-`Expected<T>`, Unity-IL2CPP-`GCHandle` + `[AOT.MonoPInvokeCallback]`, Java-23-`Arena.ofShared()` + `Linker.upcallStub` und Android-JNI-`NewGlobalRef`).

:::tabs group=lang
@tab [rs] Rust
```rust
use std::sync::Arc;
use synop_autograd::{Optimizer, VerifiedGrads};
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
:::

## 5. Detailreferenz

:::details Vollständige Matrix der 20 Live-RL-Trainer (7 Modalitätsfamilien)
Jeder Trainer kapselt `TrainConfig` (`learning_rate`, `max_grad_norm`, `weight_sync_every`, `seed`) und sendet `TrainEvent::StepEnd` an die `CallbackChain`.

| # | Familie | Trainer | Config-Struct | Zentrale Defaults & Modi | Metrik-Präfix |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | LLM / RLVR | `GrpoTrainer` | `GrpoConfig` | `group_size=4`, `ppo_epochs=1`, `clip_low=0.2`, `clip_high=0.2`, `kl_beta=0.04`, `kl_estimator=K3`, `StandardGrpo`/`DrGrpo`/`Rloo` | `grpo/*` (`loss`, `reward_mean`, `kl`, `clip_fraction`) |
| 2 | LLM / RLVR | `PpoTrainer` | `PpoConfig` | `GaeEstimator`: `ppo_epochs=2`, `gamma=1.0`, `gae_lambda=0.95`, `clip_range=0.2`, `vf_coef=0.5`, `entropy_coef=0.01`, `kl_coef=0.05` | `ppo/*` (`loss`, `policy_loss`, `value_loss`, `approx_kl`) |
| 3 | LLM / RLVR | `DpoTrainer` | `DpoConfig` | `beta=0.1`, `length_normalize=false`; 6 Varianten: `Sigmoid`, `Ipo`, `Cdpo`, `SimPo`, `Kto` (`step_kto`), `Orpo` | `dpo/*`, `orpo/*`, `kto/*` (`loss`, `margin`, `accuracy`) |
| 4 | LLM / RLVR | `SftTrainer` | `SftConfig` | `completion_only=true` (`sft_masked_ce_loss`, `loss_mask=false` nullt Prompt-Gradienten) | `sft/*` (`loss`, `perplexity`) |
| 5 | LLM / RLVR | `RewardTrainer` | `RewardConfig` | `margin=0.0`, Bradley-Terry $-\log\sigma(r(y^+) - r(y^-) - m)$ | `rm/*` (`loss`, `accuracy`, `margin`) |
| 6 | Destillation | `OpdTrainer` | `OpdConfig` | `group_size=2`, `distill_weight=1.0`, `rl_weight=0.0`, `clip_range=0.2`; `ReverseKl`, `ForwardKl`, `GeneralizedJsd{beta}`, `SkewKl{alpha}` | `opd/*` (`loss`, `distill_loss`, `mean_log_ratio`) |
| 7 | Destillation | `DmdTrainer` | `DmdConfig` | `fake_score_lr=1e-4`, `fake_score_steps_per_gen_step=2`, `normalize_dmd_grad=true`, `gan_weight=0.0`, `regression_anchor_weight=0.0` | `dmd/*` (`loss`, `fake_score_loss`, `gan_loss`) |
| 8 | Destillation | `ScmTrainer` | `ScmConfig` | TrigFlow $x_t = \cos(\frac{\pi}{2}t)x_0 + \sin(\frac{\pi}{2}t)\epsilon$, Pseudo-Huber `huber_c=0.05`, `tangent_warmup_steps=10` | `scm/*` (`loss`, `warmup_scale`) |
| 9 | Diffusion / Flow | `FlowGrpoTrainer` | `FlowGrpoConfig` | 5D-`[B,T,C,H,W]`-SDE-Log-Probs (`ddpo_flow_grpo_loss`): `group_size=4`, `clip_low=0.1`, `clip_high=0.1`, `kl_beta=0.02`, `video_early_step_boost=1.0` | `flow_grpo/*` (`loss`, `reward_mean`, `kl`, `clip_fraction`) |
| 10 | Diffusion / Flow | `DiffusionDpoTrainer` | `DiffusionDpoConfig` | Denoising-Fehlermarge vs. Ref; `beta=100.0` (`500..5000` Pixel-/Latent-MSE; `1..10` Velocity-Ziele) | `diffusion_dpo/*` (`loss`, `margin`, `accuracy`) |
| 11 | Diffusion / Flow | `ReflTrainer` | `ReflConfig` | Direktes $-\text{reward\_scale}\cdot\nabla_x R(x_0)$ per `DRaFT-K`: `reward_scale=1.0`, `anchor_weight=0.1`, `trunc_backprop_steps=1` | `refl/*` (`loss`, `reward_mean`, `anchor_loss`) |
| 12 | Video-nativ | `VideoGrpoTrainer` | `VideoGrpoConfig` | `group_size=4`, `clip_low=0.1`, `clip_high=0.1`, `kl_beta=0.02`, `temporal_smoothness_penalty=0.1`, `flicker_penalty=0.2`, `early_chunk_weight=1.25` | `video_grpo/*` (`loss`, `reward_mean`, `temporal_penalty`) |
| 13 | Video-nativ | `SelfForcingVideoTrainer` | `SelfForcingConfig` | KV-gecachte Student-Chunks (`SelfForcingVideoItem`) + DMD2: `fake_score_lr=1e-4`, `fake_score_steps_per_gen_step=2`, `boundary_continuity_weight=0.1`, `grad_horizon_chunks=None` | `self_forcing/*` (`loss`, `fake_score_loss`, `continuity_loss`) |
| 14 | Audio-LM | `AudioLmGrpoTrainer` | `AudioLmGrpoConfig` | `rvq_multi_codebook_grpo_loss` + `audio_text_alignment_loss`: `text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `alignment_penalty_weight=0.05`, `[1.0, 8.0]` Frames/Tok | `audio_grpo/*` (`loss`, `reward_mean`, `alignment_penalty`) |
| 15 | Audio-LM | `AudioLmDpoTrainer` | `AudioLmDpoConfig` | `beta=0.1`, `loss_kind=Sigmoid`/`Ipo`/`Cdpo`/`SimPo`, `text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `length_normalize=true` | `audio_dpo/*` (`loss`, `margin`, `accuracy`) |
| 16 | Audio-LM | `AudioLmOpdTrainer` | `AudioLmOpdConfig` | `group_size=2`, `mode=SpeechToSpeech` oder `TextTeacherToAudioStudent`, `divergence=ReverseKl`, `acoustic_anchor_weight=0.2` | `audio_opd/*` (`loss`, `distill_loss`, `acoustic_anchor_kl`) |
| 17 | Control / Robotik | `EnvPpoTrainer` | `EnvPpoConfig` | `SyncVecEnv` + `ControlActorCritic`: `rollout_steps=32`, `ppo_epochs=4`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, `vf_coef=0.5`, `entropy_coef=0.01` | `env_ppo/*` (`loss`, `policy_loss`, `value_loss`, `entropy`) |
| 18 | Control / Robotik | `SacTrainer` | `SacConfig` | Twin-Q + Polyak + `ReplayBuffer`: `gamma=0.99`, `tau=0.005`, `batch_size=32`, `learning_starts=32`, `initial_alpha=0.2`, `auto_alpha=true`, `target_entropy=-1.0`, `alpha_lr=3e-4` | `sac/*` (`critic_loss`, `actor_loss`, `alpha`, `alpha_loss`) |
| 19 | Control / Robotik | `DqnTrainer` | `DqnConfig` | Double-DQN (`double_dqn_huber_loss`): `gamma=0.99`, `batch_size=32`, `learning_starts=32`, `target_update_every=10`, `target_tau=1.0`, `huber_delta=1.0`, `eps=1.0->0.05` über `500` Schritte | `dqn/*` (`loss`, `epsilon`, `mean_q`) |
| 20 | Weltmodell | `DreamerTrainer` | `DreamerConfig` | RSSM (`world_dynamics_kl_loss` Free-Bits) + `dreamer_lambda_returns` + `symlog`/`symexp`: `world_model_lr=3e-4`, `batch_size=16`, `learning_starts=16`, `imagination_horizon=8`, `gamma=0.99`, `lambda=0.95` | `dreamer/*` (`total_loss`, `world_model_loss`, `dynamics_kl`, `actor_loss`, `critic_loss`) |

#### Sechs Präferenz-Zielfunktionen in `DpoTrainer` (`PreferenceAlgorithm` / `DpoLossKind`)

| Algorithmus | Config-Variante | Mathematische Zielfunktion | Ref-Modell? |
| :--- | :--- | :--- | :--- |
| **DPO** | `Dpo(DpoLossKind::Sigmoid)` | $-\log\sigma(\beta(\Delta_\theta - \Delta_{\text{ref}}))$ | Ja |
| **IPO** | `Dpo(DpoLossKind::Ipo)` | $((\Delta_\theta - \Delta_{\text{ref}}) - \frac{1}{2\beta})^2$ | Ja |
| **cDPO** | `Dpo(DpoLossKind::Cdpo { label_smoothing })` | $(1-\varepsilon)(-\log\sigma(\beta h)) + \varepsilon(-\log\sigma(-\beta h))$ | Ja |
| **SimPO** | `Dpo(DpoLossKind::SimPo { gamma })` | $-\log\sigma(\beta(\frac{1}{\lvert y^+ \rvert}\log\pi(y^+) - \frac{1}{\lvert y^- \rvert}\log\pi(y^-)) - \gamma)$ | **Nein** |
| **KTO** | `Kto { desirable_weight, undesirable_weight }` | Prospect-Theory-Loss auf ungepaartem Binärfeedback (`step_kto`) | Ja |
| **ORPO** | `Orpo { lambda }` | $\mathcal{L}_{\text{SFT}}(y^+) - \lambda\log\sigma(\log(\text{odds}_\theta(y^+) / \text{odds}_\theta(y^-)))$ | **Nein** |

#### Modalitätsspezifische Kerngleichungen

- **DMD / DMD2 Score Matching (`DmdTrainer`)**:
  $$\nabla_\theta \mathcal{L}_{\text{DMD}} = \mathbb{E}_{z, t}\!\left[\frac{s_{\text{fake}}(x_t, t) - s_{\text{real}}(x_t, t)}{\mathrm{mean}(|x_{\text{fake}} - s_{\text{real}}|)}\, \frac{\partial x_{\text{fake}}}{\partial \theta}\right]$$
- **Diffusion-DPO (`DiffusionDpoTrainer`)**:
  $$\mathcal{L} = -\log\sigma\!\big(-\beta [(\|e_\theta^+\|^2 - \|e_{\text{ref}}^+\|^2) - (\|e_\theta^-\|^2 - \|e_{\text{ref}}^-\|^2)]\big)$$
- **Zeitliche Video-Konsistenz (`VideoGrpoTrainer`)**:
  $$r_{\text{eff}} = r_{\text{raw}} - w_{\text{smooth}} \frac{1}{T-1}\sum_t \|f_{t+1} - f_t\|_2^2 - w_{\text{flicker}} \frac{1}{T-2}\sum_t \|f_{t+2} - 2 f_{t+1} + f_t\|_2^2$$
- **DreamerV3-Imaginations-$\lambda$-Returns (`DreamerTrainer`)**:
  $$R_t^\lambda = r_t + \gamma c_t \Big((1-\lambda) V_{t+1} + \lambda R_{t+1}^\lambda\Big), \qquad \mathrm{symlog}(x) = \mathrm{sign}(x)\ln(|x| + 1)$$

#### SPI-Trait-Vertrag (`crates/synop-framework/src/rl/spi.rs`)

| SPI-Trait | Kernmethoden | Produktive Implementierungen |
| :--- | :--- | :--- |
| `PolicyBackend` | `compute_log_probs`, `compute_values`, `apply_step`, `weight_generation`, `snapshot_params` | Natives SynOP-Modell, PyTorch/FSDP-Brücke, LoRA-Adapter |
| `RolloutBackend` | `generate(prompts, group_size) -> Vec<RolloutSample>` | `synop-serve`, Remote-vLLM/SGLang-Cluster, Diffusions-/Flow-Sampler |
| `RewardFn` / `CompositeReward` | `score(samples) -> Vec<RewardOutcome>` | Mathe-/Code-Verifier, neuronale RMs, CLIP/PickScore, ASR-WER, RPC |
| `ReferencePolicy` / `TeacherPolicy` | Eingefrorene `ref_log_probs` oder `teacher_log_probs` (`CachedRefPolicy`) | Basisgewichte, Pass ohne LoRA, größerer Teacher-Server |
| `WeightSyncPort` | `sync_weights(generation, params) -> WeightSyncReceipt` | `synop-serve::WeightHotSwapCoordinator`, NCCL-Broadcast, HTTP/gRPC |
| `GeneratorBackend` / `ScoreCriticBackend` | Wenig-Schritt-Latent-Generator + eingefrorener Real-Score- & Online-Fake-Score-Critic | DiT / UNet / kausales Video-DiT für DMD2, sCM, Self-Forcing |
| `DifferentiableReward` | Skalarer Reward + $\nabla_x R(x)$ im Latent-/Pixelraum | Differenzierbare Ästhetik-, PickScore- oder Physik-Heads (`ReflTrainer`) |
| `Env` / `VecEnv` / `SyncVecEnv` | `reset` / `step` mit Auto-Reset bei Termination/Truncation | Gymnasium, MuJoCo, IsaacLab, Unity ML-Agents, UE5, Android JNI |
| `ControlActorCritic` / `SacAgentBackend` / `DqnAgentBackend` / `WorldModelBackend` | Actor-Critic-, Twin-Q-, Q-Netzwerk- und RSSM-Imaginations-Backends | Kontinuierliche/diskrete Robotik-Policies & latente Weltmodelle |

#### Entscheidungsmatrix: Szenario -> Trainer

| Szenario / Modalität | Trainer | Erste Tuning-Parameter |
| :--- | :--- | :--- |
| LLM Mathe / Code / Tool-Use mit verifizierbaren Rewards | `GrpoTrainer` (`DrGrpo` + Clip-Higher) | `group_size=8..16`, `clip_high=0.28`, `kl_beta=0.0..0.01` |
| LLM RLHF mit trainiertem neuronalem RM & dichtem Credit | `PpoTrainer` | `gamma=1.0`, `kl_coef=0.05`, Critic aufwärmen (`vf_coef=0.5..1.0`) |
| Offline-Präferenzpaare (verrauscht vs. wenig VRAM) | `DpoTrainer` (`IPO` / `SimPO`) | `IPO` bei Rauschen; `SimPO` (`length_normalize=true`) spart Ref |
| Ungepaarte Daumen-hoch-/Daumen-runter-Logs | `DpoTrainer` (`Kto`, `step_kto`) | `desirable_weight` / `undesirable_weight` abstimmen |
| 70B-Teacher in 7B-Student destillieren | `OpdTrainer` (`ReverseKl` / `GeneralizedJsd`) | `rl_weight > 0` für hybrides OPD+RLVR ergänzen |
| 50-Schritt-DiT/Flow auf 1–4 Schritte komprimieren | `DmdTrainer` oder `ScmTrainer` | `DmdTrainer` (`fake_score_steps_per_gen_step=3..5`) für schärfste 1–4-Schritt-Qualität |
| Bild-/Video-Flow-RL mit nicht-differenzierbaren Rewards | `FlowGrpoTrainer` / `VideoGrpoTrainer` | `video_early_step_boost=1.2..1.5`; `flicker_penalty` anpassen |
| Diffusion mit differenzierbarem Ästhetik-/Physik-Reward | `ReflTrainer` | `trunc_backprop_steps=1..4`, `anchor_weight=0.1` |
| Kausales Streaming-Video ohne Exposure-Bias-Drift | `SelfForcingVideoTrainer` | `grad_horizon_chunks` für minutenlange Videos setzen |
| Sprach-Codec-LM-RL oder crossmodale Text-Destillation | `AudioLmGrpoTrainer` / `AudioLmOpdTrainer` | `codebook_weights` & `TextTeacherToAudioStudent` (`acoustic_anchor_weight=0.2`) tunen |
| Schnelle Parallelphysik vs. teure kontinuierliche Robotik | `EnvPpoTrainer` / `SacTrainer` / `DreamerTrainer` | `EnvPpoTrainer` für 1000+ Envs; `SacTrainer` (`target_entropy=-dim(A)`); `DreamerTrainer` (`imagination_horizon=8..15`) |
:::

:::details Stabilitäts-Guards & Fehlerbehebung
#### Dreischichtige numerische Absicherung
1. **Domänentypisierte Eingaben & `NumericFirewall`**: `LogProbF32::try_new(v)` weist positive oder nicht-endliche Log-Probs am Eingang ab. Jeder Loss-Kernel prüft `ensure_finite_f32`/`ensure_finite_f64` auf Eingaben, Ausgaben und `MetricMap`-Skalaren und klemmt Log-Ratios auf `[-20.0, 20.0]`.
2. **Compile-Time-`VerifiedGrads`-Nachweis**: `VerifiedGrads::clip_and_verify(&ctx, &mut grads, max_norm)` prüft Endlichkeit und clippt die globale $L_2$-Norm in einem Pass; `Optimizer::step_verified` akzeptiert keinen ungeprüften Gradientenpuffer.
3. **Echtzeit-`DiagnosticsCallback`**: Verfolgt `OnlineWelfordState` 4. Ordnung über `loss` und `grad_norm`, meldet nicht-endliche Metriken sofort und stoppt sauber (`CallbackAction::StopTraining`), wenn `stop_on_critical=true`.

#### Polyglotte Callback-Brückenarchitektur
- **Rust**: Zero-Overhead-`Arc<dyn Trait>` (`Send + Sync`) in `synop-framework::rl::spi`.
- **Python (`src/python/rl_trainers.rs`)**: `Py<PyAny>`-Adapter erwerben den GIL via `Python::with_gil`, prüfen Shapes und reichen `PyErr` über `FrameworkError::ExternalServiceError` zurück.
- **TypeScript (`crates/synop-node/src/rl_trainers.rs`)**: `napi_create_reference` + `owner_thread: ThreadId` + RAII-`EnvScope` + `Symbol.dispose` (`using`).
- **C99 / C++20 (`crates/synop-ffi/src/rl_trainers.rs`, `cpp/include/synop/rl_trainers.hpp`)**: `extern "C"`-Funktionszeiger + `void* user_data` + `SynopRlDropFn`, geschützt durch `PanicFirewall`, Rückgabe als `synop::Expected<T>`.
- **C# / Unity IL2CPP (`csharp/src/SynOP/Rl/RlTrainers.cs`)**: `GCHandle.Alloc` als `IntPtr userData` gepinnt, Aufruf über statische `[AOT.MonoPInvokeCallback]`-Stubs und Freigabe im nativen `Drop`-Trampolin.
- **Java 23 Panama FFM & Android JNI (`jvm/synop-java`, `jvm/synop-jni/native/synop_jni.c`)**: `Linker.upcallStub` in `Arena.ofShared()` (erst nach Free geschlossen) bzw. `JavaVM*` + `NewGlobalRef` + `ExceptionCheck` + `DeleteGlobalRef`.

#### Fehlermuster & konkrete Lösungen

| Fehlermuster | Typische Metriken | Ursache | Konkreter Fix in SynOP |
| :--- | :--- | :--- | :--- |
| **Reward Hacking** | `reward_mean` schießt hoch, Eval bricht ein; `approx_kl > 0.2` | Policy nutzt Lücken im Proxy-Reward aus | `kl_beta` erhöhen (`0.02 -> 0.08`) mit `KlEstimator::K3`; verifizierbare Regeln + RM in `CompositeReward` kombinieren |
| **KL-Explosion** | `kl_loss` springt; `clip_fraction > 0.3`; `grad_norm`-Z-Score `> 4.5` | LR zu hoch, veraltete Rollouts oder zu viele `ppo_epochs` | LR dritteln, `ppo_epochs=1`, `weight_sync_every=1`, `stop_on_critical=true` setzen |
| **Null-Varianz-Gruppen** | `grpo/loss ≈ 0`, `grad_norm ≈ 0`, `reward_mean` klebt bei `0` oder `1` | Alle $K$ Rollouts erhalten identischen Score ($A_i = 0$) | `group_size` anheben (`4 -> 16`), Temperatur erhöhen (`0.7 -> 1.0`), entartete Gruppen resamplen (DAPO) |
| **Entropie-Kollaps** | `entropy_bonus -> 0`; repetitive Schablonenantworten | `clip_high` unterdrückt seltene Tokens oder `entropy_coef=0` | DAPO Clip-Higher (`clip_low=0.2`, `clip_high=0.28`), Wechsel auf `DrGrpo`, `entropy_coef=0.01` / `auto_alpha=true` aktivieren |
| **Längen- / Schwierigkeitsbias** | Falsche Antworten treffen `max_tokens` oder schrumpfen zu Stummeln | Standard-GRPO-$1/\sigma_g$ gewichtet Extremgruppen über; unnormalisiertes DPO | `StandardGrpo -> DrGrpo`; `length_normalize=true` in `DpoConfig` / `AudioLmDpoConfig` aktivieren |
| **Critic- / Fake-Score-Verzug** | `ppo/value_loss` steigt; `dmd/loss` oszilliert oder verschwimmt | Critic hinkt schneller Policy/Generator hinterher | `fake_score_steps_per_gen_step` (`2 -> 4`) und `fake_score_lr` in `DmdConfig`/`SelfForcingConfig` erhöhen; `vf_coef` anheben |
:::

Für C99-ABI-Layouts, UE5/Unity-Threading und Mobile-Paketierung siehe [08 — Polyglot-Interop & Game-/Mobile-Engines](08-polyglot-interop-and-engines.md). Für schichtweise Jacobi-, Gradienten- und Norm-Forensik lesen Sie [06 — Deep Diagnostics Suite](06-deep-diagnostics-suite.md).
