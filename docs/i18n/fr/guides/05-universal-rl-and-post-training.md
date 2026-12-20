# 05 — RL universel & post-entraînement (`synop-framework::rl`)

:::tldr
- **Objectif** | Exécuter les 20 entraîneurs RL, préférences, distillation, diffusion/vidéo/audio et contrôle sur un unique cœur numérique Rust dans 6 langages.
- **Ordre** | Implémenter les callbacks SPI -> Échantillonner les rollouts & noter les récompenses -> Calculer avantages & garde KL -> Appliquer `VerifiedGrads` & synchroniser les poids.
- **Garantie** | Contrôles de frontière `LogProbF32`, écrêtage log-ratio `[-20, 20]`, `NumericFirewall` et témoins `VerifiedGrads` à la compilation sur chaque entraîneur.
:::

## 1. Architecture RL unifiée

La couche 6 (`synop-framework::rl`) découple les noyaux numériques RL des runtimes de modèles et des simulateurs via une Service Provider Interface étroite (`crates/synop-framework/src/rl/spi.rs`). Les entraîneurs portent la normalisation des avantages, les calculs de perte, `NumericFirewall` et `CallbackChain` ; le code hôte en Rust, Python, TypeScript, C++20/UE5, C#/Unity ou Java 23 fournit rollouts, récompenses, forward/backward de politique et synchronisation des poids.

```mermaid
flowchart TD
    subgraph Rollout["1. Rollout & Vérificateur (6 langages hôtes)"]
        RB["RolloutBackend / Env<br/>Groupes prompts &amp; pas VecEnv"]
        RF["RewardFn / CompositeReward<br/>Vérificateurs &amp; DifferentiableReward"]
        PB["PolicyBackend / Generator<br/>log_probs, valeurs, latents"]
        RP["ReferencePolicy / Teacher<br/>Réf figée &amp; ScoreCriticBackend"]
    end

    subgraph Guard["2. Avantage & Garde KL (Cœur Rust)"]
        FW["NumericFirewall<br/>LogProbF32 &amp; clamp [-20, 20]"]
        ADV["Estimateurs d'avantage<br/>GRPO / Dr.GRPO / RLOO / GAE / Lambda"]
        LOSS["Noyaux de perte purs<br/>Surrogate / DPO / OPD / DMD2 / SAC"]
    end

    subgraph Update["3. Mise à jour vérifiée & Télémétrie"]
        VG["VerifiedGrads::clip_and_verify<br/>NaN/Inf + clip L2 en 1 passe"]
        OPT["Optimizer::step_verified<br/>Hot-swap WeightSyncPort"]
        CB["DiagnosticsCallback<br/>Pics Welford &amp; HTML/JSON"]
    end

    RB & PB -->|"RolloutSample / log_probs"| FW
    RF -->|"RewardOutcome"| ADV
    RP -->|"ref / teacher / real_score"| LOSS
    FW --> ADV --> LOSS
    LOSS -->|"Signaux grad vérifiés"| VG --> OPT
    LOSS -->|"TrainEvent::StepEnd"| CB
```

:::cards
@card [RLVR] Raisonnement & gradients de politique
`GrpoTrainer` (GRPO, Dr.GRPO, DAPO, RLOO), `PpoTrainer` (acteur-critique GAE), `SftTrainer` et `RewardTrainer`. Choisissez `GrpoTrainer` pour des récompenses vérifiables (maths/code/outils) sans réseau critique.

@card [HORS LIGNE] Optimisation de préférences
`DpoTrainer` pilote 6 objectifs : DPO `Sigmoid`, `Ipo`, `Cdpo`, `SimPo`, `Kto` (non apparié) et `Orpo`. Choisissez `SimPO` ou `ORPO` lorsque la VRAM GPU ne peut pas contenir de modèle de référence figé.

@card [DISTILL] Distillation en politique & par score
`OpdTrainer` (OPD / GKD / hybride OPD+RLVR), `DmdTrainer` (DMD / DMD2) et `ScmTrainer` (`sCM` / TrigFlow). Supprime le biais d'exposition et compresse des générateurs 50 étapes en 1–4 étapes.

@card [MULTIMODAL] Diffusion, vidéo & Audio-LM
`FlowGrpoTrainer`, `DiffusionDpoTrainer`, `ReflTrainer`, `VideoGrpoTrainer`, `SelfForcingVideoTrainer`, `AudioLmGrpoTrainer`, `AudioLmDpoTrainer` et `AudioLmOpdTrainer`. Gère latents 5D `[B, T, C, H, W]`, blocs causaux à cache KV et codebooks RVQ hiérarchiques.

@card [CONTRÔLE] Robotique & modèles du monde
`EnvPpoTrainer` (`SyncVecEnv`), `SacTrainer` (double-Q + $\alpha$ auto), `DqnTrainer` (Double-DQN + Huber) et `DreamerTrainer` (imagination latente RSSM avec têtes de valeur `symlog`/`symexp`).
:::

## 2. Ordre d'exécution d'une étape RLVR

Un appel `GrpoTrainer::step` exécute dans un ordre strict la génération de rollouts, la notation hôte des récompenses, le calcul Rust des avantages/KL et la mise à jour vérifiée des paramètres.

```mermaid
sequenceDiagram
    autonumber
    participant Policy as PolicyBackend
    participant Sampler as RolloutBackend
    participant Reward as RewardCallback
    participant Core as Cœur Avantage & KL
    participant Grads as VerifiedGrads
    participant Opt as Optimiseur & Sync

    Policy->>Sampler: generate(prompts, group_size=K)
    Sampler-->>Core: RolloutSample[K] (old_log_probs, token_ids)
    Sampler->>Reward: score(samples) via SPI 6 langages
    Reward-->>Core: RewardOutcome[K]
    Policy->>Core: compute_log_probs + ref_log_probs
    Core->>Grads: surrogate écrêté + grad_signals KL K3
    Grads->>Opt: clip_and_verify -> step_verified
    Opt-->>Sampler: WeightSyncPort::sync_weights(gen)
```

:::steps
#### 1. Échantillonner un groupe de rollouts
`RolloutBackend::generate(prompts, group_size)` produit $K$ trajectoires (`RolloutSample`) par prompt avec `old_log_probs` de la politique comportementale et `ref_log_probs` optionnellement en cache. Pour l'échantillonnage dynamique DAPO, filtrez et rééchantillonnez les groupes de variance nulle ($\sigma_g \approx 0$) dans le backend de rollout.

#### 2. Noter via un callback de récompense en 6 langages
`RewardFn` ou `CompositeReward` pondéré évalue chaque trajectoire par vérificateurs maths/code, RM neuronaux, CLIP/PickScore ou WER ASR depuis Rust, Python, TypeScript, C++20, C# ou Java, renvoyant des scalaires `RewardOutcome` et leur détail par composante.

#### 3. Calculer les avantages normalisés et la garde KL
`NumericFirewall` valide `LogProbF32` ($v \le 0.0$ et fini) et écrête les log-ratios dans `[-20.0, 20.0]` avant exponentiation. Les avantages de groupe (`StandardGrpo`, `DrGrpo` ou `Rloo`) s'associent à l'écrêtage asymétrique (`clip_low`, `clip_high`) et à `KlEstimator::K3` de Schulman.

#### 4. Appliquer le pas de gradient vérifié et synchroniser les poids
Dans `PolicyBackend::apply_step`, `VerifiedGrads::clip_and_verify` vérifie l'absence de `NaN`/`Inf` et écrête la norme $L_2$ globale en une seule passe, délivrant un témoin à la compilation pour `Optimizer::step_verified`. Tous les `weight_sync_every` pas, `snapshot_params` pousse les nouveaux poids vers `WeightSyncPort`.
:::

## 3. Comparaison d'algorithmes & objectifs clés

:::compare
@col a GRPO / Dr.GRPO / RLOO (RLVR en ligne)
- Génère des groupes en politique frais ($K = 4\text{–}16$) par prompt ; supprime le réseau critique.
- Supporte DAPO **Clip-Higher** (`clip_low=0.2`, `clip_high=0.28`), `kl_beta=0.0..0.04` et `KlEstimator::K3`.
- Utilisez `DrGrpo` pour éliminer le biais de difficulté $1/\sigma_g$ et le biais de longueur sur les longues chaînes de raisonnement.

@col b DPO / SimPO / ORPO (Préférences hors ligne)
- Entraîne directement sur paires statiques `(chosen, rejected)` ou journaux binaires non appariés `KTO` (`step_kto`) ; aucun moteur de rollout requis.
- `IPO` et `cDPO` résistent au surapprentissage sur des annotations humaines bruitées.
- `SimPO` (`beta=2.0..2.5`, `gamma=0.5..1.5`, `length_normalize=true`) et `ORPO` ne nécessitent aucun modèle de référence.
:::

### Objectif substitut écrêté GRPO / Dr.GRPO / RLOO

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{N}\sum_{t=1}^{N} \min\!\left(\rho_t A_t,\; \mathrm{clip}(\rho_t, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}) A_t\right) + \beta_{\text{KL}}\, \widehat{D}_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$$

où $\rho_t = \exp(\mathrm{clamp}(\log\pi_\theta(a_t) - \log\pi_{\text{old}}(a_t), -20, 20))$ et l'estimateur non négatif `KlEstimator::K3` de Schulman vaut $e^{\log\pi_{\text{ref}} - \log\pi_\theta} - (\log\pi_{\text{ref}} - \log\pi_\theta) - 1$.

- **`StandardGrpo` (par défaut)** : $A_i = \frac{r_i - \mu_g}{\sigma_g + \epsilon}$ ($\epsilon = 10^{-6}$), invariant d'échelle par prompt.
- **`DrGrpo`** (`GrpoGroupNormalizer::dr_grpo()`) : $A_i = r_i - \mu_g$, supprime la surpondération $1/\sigma_g$ et le biais de longueur.
- **`Rloo`** (`RlooEstimator`) : $A_i = r_i - \frac{1}{K - 1}\sum_{j \neq i} r_j = \frac{K}{K - 1}(r_i - \mu_g)$, baseline leave-one-out sans biais.

### DPO & SimPO sans modèle de référence

$$\mathcal{L}_{\text{DPO}}(\theta) = -\log\sigma\!\big(\beta(\Delta_\theta - \Delta_{\text{ref}})\big), \qquad \Delta = \log\pi(y^+) - \log\pi(y^-)$$

$$\mathcal{L}_{\text{SimPO}}(\theta) = -\log\sigma\!\left(\beta\!\left(\frac{1}{|y^+|}\log\pi_\theta(y^+) - \frac{1}{|y^-|}\log\pi_\theta(y^-)\right) - \gamma\right)$$

### Distillation en politique (`OpdTrainer` / Hybride OPD+RLVR)

`OpdTrainer` génère les rollouts depuis l'étudiant et interroge un `TeacherPolicy` figé pour obtenir les log-probs scalaires échantillonnées $\ell_t$ (zéro transfert de logits sur tout le vocabulaire via RPC). `ReverseKl` par défaut utilise K3 $e^{\ell_t - \ell_s} - (\ell_t - \ell_s) - 1$ ; attacher `with_reward_fn` avec `rl_weight > 0.0` forme des avantages hybrides par jeton dans un objectif PPO écrêté :

$$A_t = w_{\text{rl}} A_{\text{RL}} + w_{\text{opd}}(\ell_t - \ell_s)$$

## 4. Exemples exécutables (6 langages)

Chaque binding exécute la même étape d'entraînement Rust tout en garantissant la sûreté mémoire hôte et la traduction d'erreurs (GIL `PyO3` + `PyErr`, `EnvScope` Node-API v9 + `using`, `PanicFirewall` C99 + `Expected<T>` C++20, `GCHandle` Unity IL2CPP + `[AOT.MonoPInvokeCallback]`, `Arena.ofShared()` Java 23 + `Linker.upcallStub`, et `NewGlobalRef` JNI Android).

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

## 5. Référence approfondie

:::details Matrice complète des 20 entraîneurs RL actifs (7 familles de modalités)
Chaque entraîneur encapsule `TrainConfig` (`learning_rate`, `max_grad_norm`, `weight_sync_every`, `seed`) et émet `TrainEvent::StepEnd` vers `CallbackChain`.

| # | Famille | Entraîneur | Structure Config | Valeurs par défaut & modes clés | Préfixe métriques |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | LLM / RLVR | `GrpoTrainer` | `GrpoConfig` | `group_size=4`, `ppo_epochs=1`, `clip_low=0.2`, `clip_high=0.2`, `kl_beta=0.04`, `kl_estimator=K3`, `StandardGrpo`/`DrGrpo`/`Rloo` | `grpo/*` (`loss`, `reward_mean`, `kl`, `clip_fraction`) |
| 2 | LLM / RLVR | `PpoTrainer` | `PpoConfig` | `GaeEstimator` : `ppo_epochs=2`, `gamma=1.0`, `gae_lambda=0.95`, `clip_range=0.2`, `vf_coef=0.5`, `entropy_coef=0.01`, `kl_coef=0.05` | `ppo/*` (`loss`, `policy_loss`, `value_loss`, `approx_kl`) |
| 3 | LLM / RLVR | `DpoTrainer` | `DpoConfig` | `beta=0.1`, `length_normalize=false` ; 6 variantes : `Sigmoid`, `Ipo`, `Cdpo`, `SimPo`, `Kto` (`step_kto`), `Orpo` | `dpo/*`, `orpo/*`, `kto/*` (`loss`, `margin`, `accuracy`) |
| 4 | LLM / RLVR | `SftTrainer` | `SftConfig` | `completion_only=true` (`sft_masked_ce_loss`, `loss_mask=false` annule les gradients du prompt) | `sft/*` (`loss`, `perplexity`) |
| 5 | LLM / RLVR | `RewardTrainer` | `RewardConfig` | `margin=0.0`, Bradley-Terry $-\log\sigma(r(y^+) - r(y^-) - m)$ | `rm/*` (`loss`, `accuracy`, `margin`) |
| 6 | Distillation | `OpdTrainer` | `OpdConfig` | `group_size=2`, `distill_weight=1.0`, `rl_weight=0.0`, `clip_range=0.2` ; `ReverseKl`, `ForwardKl`, `GeneralizedJsd{beta}`, `SkewKl{alpha}` | `opd/*` (`loss`, `distill_loss`, `mean_log_ratio`) |
| 7 | Distillation | `DmdTrainer` | `DmdConfig` | `fake_score_lr=1e-4`, `fake_score_steps_per_gen_step=2`, `normalize_dmd_grad=true`, `gan_weight=0.0`, `regression_anchor_weight=0.0` | `dmd/*` (`loss`, `fake_score_loss`, `gan_loss`) |
| 8 | Distillation | `ScmTrainer` | `ScmConfig` | TrigFlow $x_t = \cos(\frac{\pi}{2}t)x_0 + \sin(\frac{\pi}{2}t)\epsilon$, Pseudo-Huber `huber_c=0.05`, `tangent_warmup_steps=10` | `scm/*` (`loss`, `warmup_scale`) |
| 9 | Diffusion / Flux | `FlowGrpoTrainer` | `FlowGrpoConfig` | Log-probs SDE 5D `[B,T,C,H,W]` (`ddpo_flow_grpo_loss`) : `group_size=4`, `clip_low=0.1`, `clip_high=0.1`, `kl_beta=0.02`, `video_early_step_boost=1.0` | `flow_grpo/*` (`loss`, `reward_mean`, `kl`, `clip_fraction`) |
| 10 | Diffusion / Flux | `DiffusionDpoTrainer` | `DiffusionDpoConfig` | Marge d'erreur de débruitage vs réf ; `beta=100.0` (`500..5000` MSE pixel/latent ; `1..10` cibles vitesse) | `diffusion_dpo/*` (`loss`, `margin`, `accuracy`) |
| 11 | Diffusion / Flux | `ReflTrainer` | `ReflConfig` | Direct $-\text{reward\_scale}\cdot\nabla_x R(x_0)$ via `DRaFT-K` : `reward_scale=1.0`, `anchor_weight=0.1`, `trunc_backprop_steps=1` | `refl/*` (`loss`, `reward_mean`, `anchor_loss`) |
| 12 | Vidéo natif | `VideoGrpoTrainer` | `VideoGrpoConfig` | `group_size=4`, `clip_low=0.1`, `clip_high=0.1`, `kl_beta=0.02`, `temporal_smoothness_penalty=0.1`, `flicker_penalty=0.2`, `early_chunk_weight=1.25` | `video_grpo/*` (`loss`, `reward_mean`, `temporal_penalty`) |
| 13 | Vidéo natif | `SelfForcingVideoTrainer` | `SelfForcingConfig` | Blocs causaux étudiant en cache KV (`SelfForcingVideoItem`) + DMD2 : `fake_score_lr=1e-4`, `fake_score_steps_per_gen_step=2`, `boundary_continuity_weight=0.1`, `grad_horizon_chunks=None` | `self_forcing/*` (`loss`, `fake_score_loss`, `continuity_loss`) |
| 14 | Audio-LM | `AudioLmGrpoTrainer` | `AudioLmGrpoConfig` | `rvq_multi_codebook_grpo_loss` + `audio_text_alignment_loss` : `text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `alignment_penalty_weight=0.05`, `[1.0, 8.0]` trames/jeton | `audio_grpo/*` (`loss`, `reward_mean`, `alignment_penalty`) |
| 15 | Audio-LM | `AudioLmDpoTrainer` | `AudioLmDpoConfig` | `beta=0.1`, `loss_kind=Sigmoid`/`Ipo`/`Cdpo`/`SimPo`, `text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `length_normalize=true` | `audio_dpo/*` (`loss`, `margin`, `accuracy`) |
| 16 | Audio-LM | `AudioLmOpdTrainer` | `AudioLmOpdConfig` | `group_size=2`, `mode=SpeechToSpeech` ou `TextTeacherToAudioStudent`, `divergence=ReverseKl`, `acoustic_anchor_weight=0.2` | `audio_opd/*` (`loss`, `distill_loss`, `acoustic_anchor_kl`) |
| 17 | Contrôle / Robotique | `EnvPpoTrainer` | `EnvPpoConfig` | `SyncVecEnv` + `ControlActorCritic` : `rollout_steps=32`, `ppo_epochs=4`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, `vf_coef=0.5`, `entropy_coef=0.01` | `env_ppo/*` (`loss`, `policy_loss`, `value_loss`, `entropy`) |
| 18 | Contrôle / Robotique | `SacTrainer` | `SacConfig` | Double-Q + Polyak + `ReplayBuffer` : `gamma=0.99`, `tau=0.005`, `batch_size=32`, `learning_starts=32`, `initial_alpha=0.2`, `auto_alpha=true`, `target_entropy=-1.0`, `alpha_lr=3e-4` | `sac/*` (`critic_loss`, `actor_loss`, `alpha`, `alpha_loss`) |
| 19 | Contrôle / Robotique | `DqnTrainer` | `DqnConfig` | Double-DQN (`double_dqn_huber_loss`) : `gamma=0.99`, `batch_size=32`, `learning_starts=32`, `target_update_every=10`, `target_tau=1.0`, `huber_delta=1.0`, `eps=1.0->0.05` sur `500` pas | `dqn/*` (`loss`, `epsilon`, `mean_q`) |
| 20 | Modèle du monde | `DreamerTrainer` | `DreamerConfig` | RSSM (`world_dynamics_kl_loss` free-bits) + `dreamer_lambda_returns` + `symlog`/`symexp` : `world_model_lr=3e-4`, `batch_size=16`, `learning_starts=16`, `imagination_horizon=8`, `gamma=0.99`, `lambda=0.95` | `dreamer/*` (`total_loss`, `world_model_loss`, `dynamics_kl`, `actor_loss`, `critic_loss`) |

#### Six objectifs de préférence de `DpoTrainer` (`PreferenceAlgorithm` / `DpoLossKind`)

| Algorithme | Variante Config | Objectif mathématique | Modèle réf ? |
| :--- | :--- | :--- | :--- |
| **DPO** | `Dpo(DpoLossKind::Sigmoid)` | $-\log\sigma(\beta(\Delta_\theta - \Delta_{\text{ref}}))$ | Oui |
| **IPO** | `Dpo(DpoLossKind::Ipo)` | $((\Delta_\theta - \Delta_{\text{ref}}) - \frac{1}{2\beta})^2$ | Oui |
| **cDPO** | `Dpo(DpoLossKind::Cdpo { label_smoothing })` | $(1-\varepsilon)(-\log\sigma(\beta h)) + \varepsilon(-\log\sigma(-\beta h))$ | Oui |
| **SimPO** | `Dpo(DpoLossKind::SimPo { gamma })` | $-\log\sigma(\beta(\frac{1}{\lvert y^+ \rvert}\log\pi(y^+) - \frac{1}{\lvert y^- \rvert}\log\pi(y^-)) - \gamma)$ | **Non** |
| **KTO** | `Kto { desirable_weight, undesirable_weight }` | Perte issue de la théorie des perspectives sur retours binaires non appariés (`step_kto`) | Oui |
| **ORPO** | `Orpo { lambda }` | $\mathcal{L}_{\text{SFT}}(y^+) - \lambda\log\sigma(\log(\text{odds}_\theta(y^+) / \text{odds}_\theta(y^-)))$ | **Non** |

#### Équations clés par modalité

- **Score Matching DMD / DMD2 (`DmdTrainer`)** :
  $$\nabla_\theta \mathcal{L}_{\text{DMD}} = \mathbb{E}_{z, t}\!\left[\frac{s_{\text{fake}}(x_t, t) - s_{\text{real}}(x_t, t)}{\mathrm{mean}(|x_{\text{fake}} - s_{\text{real}}|)}\, \frac{\partial x_{\text{fake}}}{\partial \theta}\right]$$
- **Diffusion-DPO (`DiffusionDpoTrainer`)** :
  $$\mathcal{L} = -\log\sigma\!\big(-\beta [(\|e_\theta^+\|^2 - \|e_{\text{ref}}^+\|^2) - (\|e_\theta^-\|^2 - \|e_{\text{ref}}^-\|^2)]\big)$$
- **Cohérence temporelle vidéo (`VideoGrpoTrainer`)** :
  $$r_{\text{eff}} = r_{\text{raw}} - w_{\text{smooth}} \frac{1}{T-1}\sum_t \|f_{t+1} - f_t\|_2^2 - w_{\text{flicker}} \frac{1}{T-2}\sum_t \|f_{t+2} - 2 f_{t+1} + f_t\|_2^2$$
- **Retours $\lambda$ en imagination DreamerV3 (`DreamerTrainer`)** :
  $$R_t^\lambda = r_t + \gamma c_t \Big((1-\lambda) V_{t+1} + \lambda R_{t+1}^\lambda\Big), \qquad \mathrm{symlog}(x) = \mathrm{sign}(x)\ln(|x| + 1)$$

#### Contrat des traits SPI (`crates/synop-framework/src/rl/spi.rs`)

| Trait SPI | Méthodes principales | Implémentations de production |
| :--- | :--- | :--- |
| `PolicyBackend` | `compute_log_probs`, `compute_values`, `apply_step`, `weight_generation`, `snapshot_params` | Modèle natif SynOP, pont PyTorch/FSDP, adaptateur LoRA |
| `RolloutBackend` | `generate(prompts, group_size) -> Vec<RolloutSample>` | `synop-serve`, cluster vLLM/SGLang distant, échantillonneur diffusion/flux |
| `RewardFn` / `CompositeReward` | `score(samples) -> Vec<RewardOutcome>` | Vérificateurs maths/code, RM neuronaux, CLIP/PickScore, WER ASR, RPC |
| `ReferencePolicy` / `TeacherPolicy` | `ref_log_probs` ou `teacher_log_probs` figés (`CachedRefPolicy`) | Poids de base, passe LoRA désactivé, serveur enseignant plus grand |
| `WeightSyncPort` | `sync_weights(generation, params) -> WeightSyncReceipt` | `synop-serve::WeightHotSwapCoordinator`, diffusion NCCL, HTTP/gRPC |
| `GeneratorBackend` / `ScoreCriticBackend` | Générateur latent en quelques étapes + critique de score réel figé & faux en ligne | DiT / UNet / DiT vidéo causal pour DMD2, sCM, Self-Forcing |
| `DifferentiableReward` | Récompense scalaire + $\nabla_x R(x)$ dans l'espace latent/pixel | Têtes différentiables esthétiques, PickScore ou physiques (`ReflTrainer`) |
| `Env` / `VecEnv` / `SyncVecEnv` | `reset` / `step` avec réinitialisation auto sur fin/troncature | Gymnasium, MuJoCo, IsaacLab, Unity ML-Agents, UE5, Android JNI |
| `ControlActorCritic` / `SacAgentBackend` / `DqnAgentBackend` / `WorldModelBackend` | Backends acteur-critique, double-Q, réseau Q et imagination RSSM | Politiques robotiques continues/discrètes & modèles du monde latents |

#### Matrice de décision scénario -> entraîneur

| Scénario / modalité | Entraîneur | Premiers leviers à régler |
| :--- | :--- | :--- |
| Maths / code / outils LLM avec récompenses vérifiables | `GrpoTrainer` (`DrGrpo` + Clip-Higher) | `group_size=8..16`, `clip_high=0.28`, `kl_beta=0.0..0.01` |
| RLHF LLM avec RM neuronal appris & crédit dense | `PpoTrainer` | `gamma=1.0`, `kl_coef=0.05`, préchauffer le critique (`vf_coef=0.5..1.0`) |
| Paires de préférences hors ligne (bruitées vs faible VRAM) | `DpoTrainer` (`IPO` / `SimPO`) | `IPO` si paires bruitées ; `SimPO` (`length_normalize=true`) supprime la réf |
| Journaux pouce haut / pouce bas non appariés | `DpoTrainer` (`Kto`, `step_kto`) | Ajuster `desirable_weight` / `undesirable_weight` |
| Distiller un enseignant 70B vers un étudiant 7B | `OpdTrainer` (`ReverseKl` / `GeneralizedJsd`) | Ajouter `rl_weight > 0` pour l'hybride OPD+RLVR |
| Compresser DiT/Flux 50 étapes en 1–4 étapes | `DmdTrainer` ou `ScmTrainer` | `DmdTrainer` (`fake_score_steps_per_gen_step=3..5`) pour une netteté 1–4 étapes maximale |
| RL flux image/vidéo à récompenses non différentiables | `FlowGrpoTrainer` / `VideoGrpoTrainer` | `video_early_step_boost=1.2..1.5` ; régler `flicker_penalty` |
| Diffusion avec récompense esthétique/physique différentiable | `ReflTrainer` | `trunc_backprop_steps=1..4`, `anchor_weight=0.1` |
| Vidéo causale en streaming sans dérive d'exposition | `SelfForcingVideoTrainer` | Régler `grad_horizon_chunks` pour des vidéos d'une minute |
| RL Speech Codec-LM ou distillation texte intermodale | `AudioLmGrpoTrainer` / `AudioLmOpdTrainer` | Régler `codebook_weights` & `TextTeacherToAudioStudent` (`acoustic_anchor_weight=0.2`) |
| Physique parallèle rapide vs robotique continue coûteuse | `EnvPpoTrainer` / `SacTrainer` / `DreamerTrainer` | `EnvPpoTrainer` pour 1000+ envs ; `SacTrainer` (`target_entropy=-dim(A)`) ; `DreamerTrainer` (`imagination_horizon=8..15`) |
:::

:::details Gardes de stabilité & dépannage
#### Défense numérique en trois couches
1. **Entrées typées par domaine & `NumericFirewall`** : `LogProbF32::try_new(v)` rejette les log-probs positives ou non finies dès l'entrée. Chaque noyau de perte vérifie `ensure_finite_f32`/`ensure_finite_f64` sur les entrées, sorties et scalaires `MetricMap`, et écrête les log-ratios dans `[-20.0, 20.0]`.
2. **Témoin `VerifiedGrads` à la compilation** : `VerifiedGrads::clip_and_verify(&ctx, &mut grads, max_norm)` vérifie la finitude et écrête la norme $L_2$ globale en une seule passe ; `Optimizer::step_verified` refuse tout tampon de gradients non vérifié.
3. **`DiagnosticsCallback` temps réel** : Suit `OnlineWelfordState` d'ordre 4 sur `loss` et `grad_norm`, signale immédiatement les métriques non finies et arrête proprement (`CallbackAction::StopTraining`) lorsque `stop_on_critical=true`.

#### Architecture du pont de callbacks polyglotte
- **Rust** : `Arc<dyn Trait>` (`Send + Sync`) sans surcoût dans `synop-framework::rl::spi`.
- **Python (`src/python/rl_trainers.rs`)** : Les adaptateurs `Py<PyAny>` acquièrent le GIL via `Python::with_gil`, valident les formes et convertissent `PyErr` via `FrameworkError::ExternalServiceError`.
- **TypeScript (`crates/synop-node/src/rl_trainers.rs`)** : `napi_create_reference` + `owner_thread: ThreadId` + `EnvScope` RAII + `Symbol.dispose` (`using`).
- **C99 / C++20 (`crates/synop-ffi/src/rl_trainers.rs`, `cpp/include/synop/rl_trainers.hpp`)** : Pointeurs de fonction `extern "C"` + `void* user_data` + `SynopRlDropFn`, protégés par `PanicFirewall` et retournant `synop::Expected<T>`.
- **C# / Unity IL2CPP (`csharp/src/SynOP/Rl/RlTrainers.cs`)** : `GCHandle.Alloc` épinglé en `IntPtr userData`, appelé via des stubs `static` `[AOT.MonoPInvokeCallback]` et libéré dans le trampoline natif `Drop`.
- **Java 23 Panama FFM & Android JNI (`jvm/synop-java`, `jvm/synop-jni/native/synop_jni.c`)** : `Linker.upcallStub` dans `Arena.ofShared()` (fermée après `free`), ou `JavaVM*` + `NewGlobalRef` + `ExceptionCheck` + `DeleteGlobalRef`.

#### Modes de panne & correctifs concrets

| Mode de panne | Métriques révélatrices | Cause racine | Correctif concret dans SynOP |
| :--- | :--- | :--- | :--- |
| **Reward hacking** | `reward_mean` grimpe mais l'éval s'effondre ; `approx_kl > 0.2` | La politique exploite des failles de la récompense proxy | Monter `kl_beta` (`0.02 -> 0.08`) avec `KlEstimator::K3` ; combiner règles vérifiables + RM dans `CompositeReward` |
| **Explosion KL** | Pics de `kl_loss` ; `clip_fraction > 0.3` ; z-score `grad_norm` `> 4.5` | LR trop élevé, rollouts périmés ou trop de `ppo_epochs` | Diviser LR par 3, fixer `ppo_epochs=1`, `weight_sync_every=1`, `stop_on_critical=true` |
| **Groupes à variance nulle** | `grpo/loss ≈ 0`, `grad_norm ≈ 0`, `reward_mean` figé à `0` ou `1` | Les $K$ rollouts obtiennent le même score ($A_i = 0$) | Augmenter `group_size` (`4 -> 16`), monter la température (`0.7 -> 1.0`), rééchantillonner les groupes dégénérés (DAPO) |
| **Effondrement d'entropie** | `entropy_bonus -> 0` ; sorties répétitives figées | `clip_high` étouffe les jetons peu probables ou `entropy_coef=0` | Activer DAPO Clip-Higher (`clip_low=0.2`, `clip_high=0.28`), passer en `DrGrpo`, activer `entropy_coef=0.01` / `auto_alpha=true` |
| **Biais longueur / difficulté** | Les mauvaises réponses saturent `max_tokens` ou raccourcissent | Le $1/\sigma_g$ du GRPO standard surpondère les groupes extrêmes ; DPO non normalisé | Passer de `StandardGrpo -> DrGrpo` ; activer `length_normalize=true` dans `DpoConfig` / `AudioLmDpoConfig` |
| **Retard critique / fake-score** | `ppo/value_loss` grimpe ; `dmd/loss` oscille ou floute | Le critique reste en retard sur la politique/générateur | Augmenter `fake_score_steps_per_gen_step` (`2 -> 4`) et `fake_score_lr` dans `DmdConfig`/`SelfForcingConfig` ; monter `vf_coef` |
:::

Pour les layouts ABI C99, le threading UE5/Unity et le packaging mobile, consultez [08 — Interop polyglotte & moteurs de jeu](08-polyglot-interop-and-engines.md). Pour l'analyse couche par couche des jacobiens, gradients et normes, poursuivez avec [06 — Suite de diagnostics approfondis](06-deep-diagnostics-suite.md).
