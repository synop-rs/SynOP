# 05 — RL universal y post-entrenamiento (`synop-framework::rl`)

:::tldr
- **Objetivo** | Ejecutar los 20 entrenadores en vivo de RL, preferencias, destilación, difusión/vídeo/audio y control sobre un único núcleo numérico en Rust en 6 lenguajes.
- **Orden** | Implementar callbacks SPI -> Muestrear rollouts y puntuar recompensas -> Calcular ventajas y guarda KL -> Aplicar actualización `VerifiedGrads` y sincronizar pesos.
- **Garantía** | Validaciones `LogProbF32` en frontera, acotación de log-cocientes en `[-20, 20]`, `NumericFirewall` y testigos `VerifiedGrads` en tiempo de compilación en cada entrenador.
:::

## 1. Arquitectura RL unificada

La Capa 6 (`synop-framework::rl`) desacopla los kernels numéricos de RL de los runtimes de modelos y simuladores mediante una interfaz SPI estrecha (`crates/synop-framework/src/rl/spi.rs`). Los entrenadores gestionan normalización de ventajas, matemáticas de pérdida, `NumericFirewall` y `CallbackChain`; el código anfitrión en Rust, Python, TypeScript, C++20/UE5, C#/Unity o Java 23 aporta rollouts, recompensas, forward/backward de política y sincronización de pesos.

```mermaid
flowchart TD
    subgraph Rollout["1. Rollout y verificador (6 lenguajes anfitrión)"]
        RB["RolloutBackend / Env<br/>Grupos de prompt y pasos VecEnv"]
        RF["RewardFn / CompositeReward<br/>Verificadores y DifferentiableReward"]
        PB["PolicyBackend / Generator<br/>log_probs, valores, latentes"]
        RP["ReferencePolicy / Teacher<br/>Ref congelada y ScoreCriticBackend"]
    end

    subgraph Guard["2. Ventaja y guarda KL (Núcleo Rust)"]
        FW["NumericFirewall<br/>LogProbF32 y acotación [-20, 20]"]
        ADV["Estimadores de ventaja<br/>GRPO / Dr.GRPO / RLOO / GAE / Lambda"]
        LOSS["Kernels puros de pérdida<br/>Surrogate / DPO / OPD / DMD2 / SAC"]
    end

    subgraph Update["3. Actualización verificada y telemetría"]
        VG["VerifiedGrads::clip_and_verify<br/>NaN/Inf + recorte L2 en 1 pasada"]
        OPT["Optimizer::step_verified<br/>Intercambio en caliente WeightSyncPort"]
        CB["DiagnosticsCallback<br/>Picos Welford y HTML/JSON"]
    end

    RB & PB -->|"RolloutSample / log_probs"| FW
    RF -->|"RewardOutcome"| ADV
    RP -->|"ref / teacher / real_score"| LOSS
    FW --> ADV --> LOSS
    LOSS -->|"Señales de gradiente verificadas"| VG --> OPT
    LOSS -->|"TrainEvent::StepEnd"| CB
```

:::cards
@card [RLVR] Razonamiento y gradientes de política
`GrpoTrainer` (GRPO, Dr.GRPO, DAPO, RLOO), `PpoTrainer` (actor-crítico GAE), `SftTrainer` y `RewardTrainer`. Elija `GrpoTrainer` para recompensas verificables de matemáticas/código/herramientas sin red crítica.

@card [OFFLINE] Optimización por preferencias
`DpoTrainer` soporta 6 objetivos: DPO `Sigmoid`, `Ipo`, `Cdpo`, `SimPo`, `Kto` (no pareado) y `Orpo`. Elija `SimPO` u `ORPO` cuando la VRAM no permita alojar un modelo de referencia congelado.

@card [DESTILACIÓN] Destilación on-policy y por score
`OpdTrainer` (OPD / GKD / híbrido OPD+RLVR), `DmdTrainer` (DMD / DMD2) y `ScmTrainer` (`sCM` / TrigFlow). Elimina el sesgo de exposición y comprime generadores de 50 pasos en 1–4 pasos.

@card [MULTIMODAL] Difusión, vídeo y Audio-LM
`FlowGrpoTrainer`, `DiffusionDpoTrainer`, `ReflTrainer`, `VideoGrpoTrainer`, `SelfForcingVideoTrainer`, `AudioLmGrpoTrainer`, `AudioLmDpoTrainer` y `AudioLmOpdTrainer`. Admite latentes 5D `[B, T, C, H, W]`, fragmentos causales con caché KV y codebooks RVQ jerárquicos.

@card [CONTROL] Robótica y modelos de mundo
`EnvPpoTrainer` (`SyncVecEnv`), `SacTrainer` (twin-Q + auto-$\alpha$), `DqnTrainer` (Double-DQN + Huber) y `DreamerTrainer` (imaginación latente RSSM con cabezas de valor `symlog`/`symexp`).
:::

## 2. Orden de paso de post-entrenamiento RLVR

Un paso de `GrpoTrainer::step` ejecuta generación de rollouts, puntuación de recompensas en el host, cálculo de ventajas/KL en Rust y actualización verificada de parámetros en orden estricto.

```mermaid
sequenceDiagram
    autonumber
    participant Policy as PolicyBackend
    participant Sampler as RolloutBackend
    participant Reward as RewardCallback
    participant Core as Núcleo Ventaja y KL
    participant Grads as VerifiedGrads
    participant Opt as Optimizador y Sync

    Policy->>Sampler: generate(prompts, group_size=K)
    Sampler-->>Core: RolloutSample[K] (old_log_probs, token_ids)
    Sampler->>Reward: score(samples) vía SPI de 6 lenguajes
    Reward-->>Core: RewardOutcome[K]
    Policy->>Core: compute_log_probs + ref_log_probs
    Core->>Grads: surrogate recortado + grad_signals KL K3
    Grads->>Opt: clip_and_verify -> step_verified
    Opt-->>Sampler: WeightSyncPort::sync_weights(gen)
```

:::steps
#### 1. Muestrear un grupo de rollouts
`RolloutBackend::generate(prompts, group_size)` emite $K$ trayectorias (`RolloutSample`) por prompt con `old_log_probs` de la política de comportamiento y `ref_log_probs` opcionales en caché. Para muestreo dinámico DAPO, filtre y remuestree grupos de varianza cero ($\sigma_g \approx 0$) dentro del backend de rollout.

#### 2. Puntuar mediante callback de recompensa en 6 lenguajes
`RewardFn` o `CompositeReward` ponderado puntúa cada trayectoria con verificadores de matemáticas/código, RMs neuronales, CLIP/PickScore o WER de ASR en Rust, Python, TypeScript, C++20, C# o Java, devolviendo escalares `RewardOutcome` y desgloses por componente.

#### 3. Calcular ventajas normalizadas y guarda KL
`NumericFirewall` valida `LogProbF32` ($v \le 0.0$ y finito) y acota log-cocientes en `[-20.0, 20.0]` antes de exponenciar. Las ventajas de grupo (`StandardGrpo`, `DrGrpo` o `Rloo`) se combinan con recorte asimétrico (`clip_low`, `clip_high`) y el estimador `KlEstimator::K3` de Schulman.

#### 4. Aplicar paso de gradiente verificado y sincronizar pesos
Dentro de `PolicyBackend::apply_step`, `VerifiedGrads::clip_and_verify` comprueba `NaN`/`Inf` y recorta la norma global $L_2$ en una sola pasada, emitiendo un testigo de compilación para `Optimizer::step_verified`. Cada `weight_sync_every` pasos, `snapshot_params` envía los pesos actualizados a `WeightSyncPort`.
:::

## 3. Comparación de algoritmos y objetivos centrales

:::compare
@col a GRPO / Dr.GRPO / RLOO (RLVR en línea)
- Genera grupos on-policy frescos ($K = 4\text{–}16$) por prompt; elimina la red crítica.
- Soporta **Clip-Higher** de DAPO (`clip_low=0.2`, `clip_high=0.28`), `kl_beta=0.0..0.04` y `KlEstimator::K3`.
- Use `DrGrpo` para eliminar el sesgo de dificultad $1/\sigma_g$ y el sesgo de longitud en cadenas largas de razonamiento.

@col b DPO / SimPO / ORPO (Preferencias offline)
- Entrena directamente sobre pares estáticos `(chosen, rejected)` o registros binarios no pareados `KTO` (`step_kto`); no necesita motor de rollouts.
- `IPO` y `cDPO` resisten el sobreajuste ante etiquetas humanas ruidosas.
- `SimPO` (`beta=2.0..2.5`, `gamma=0.5..1.5`, `length_normalize=true`) y `ORPO` no requieren modelo de referencia.
:::

### Sustituto recortado GRPO / Dr.GRPO / RLOO

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{N}\sum_{t=1}^{N} \min\!\left(\rho_t A_t,\; \mathrm{clip}(\rho_t, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}) A_t\right) + \beta_{\text{KL}}\, \widehat{D}_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$$

donde $\rho_t = \exp(\mathrm{clamp}(\log\pi_\theta(a_t) - \log\pi_{\text{old}}(a_t), -20, 20))$ y el estimador no negativo `KlEstimator::K3` de Schulman es $e^{\log\pi_{\text{ref}} - \log\pi_\theta} - (\log\pi_{\text{ref}} - \log\pi_\theta) - 1$.

- **`StandardGrpo` (por defecto)**: $A_i = \frac{r_i - \mu_g}{\sigma_g + \epsilon}$ ($\epsilon = 10^{-6}$), invariante a escala por prompt.
- **`DrGrpo`** (`GrpoGroupNormalizer::dr_grpo()`): $A_i = r_i - \mu_g$, elimina la ponderación atípica $1/\sigma_g$ y el sesgo de longitud.
- **`Rloo`** (`RlooEstimator`): $A_i = r_i - \frac{1}{K - 1}\sum_{j \neq i} r_j = \frac{K}{K - 1}(r_i - \mu_g)$, línea base insesgada leave-one-out.

### DPO y SimPO sin modelo de referencia

$$\mathcal{L}_{\text{DPO}}(\theta) = -\log\sigma\!\big(\beta(\Delta_\theta - \Delta_{\text{ref}})\big), \qquad \Delta = \log\pi(y^+) - \log\pi(y^-)$$

$$\mathcal{L}_{\text{SimPO}}(\theta) = -\log\sigma\!\left(\beta\!\left(\frac{1}{|y^+|}\log\pi_\theta(y^+) - \frac{1}{|y^-|}\log\pi_\theta(y^-)\right) - \gamma\right)$$

### Destilación on-policy (`OpdTrainer` / híbrido OPD+RLVR)

`OpdTrainer` genera rollouts desde el estudiante y consulta un `TeacherPolicy` congelado para obtener log-probabilidades escalares muestreadas $\ell_t$ (sin transferir logits del vocabulario completo por RPC). `ReverseKl` por defecto usa K3 $e^{\ell_t - \ell_s} - (\ell_t - \ell_s) - 1$; adjuntar `with_reward_fn` con `rl_weight > 0.0` forma ventajas híbridas por token dentro de un sustituto PPO recortado:

$$A_t = w_{\text{rl}} A_{\text{RL}} + w_{\text{opd}}(\ell_t - \ell_s)$$

## 4. Ejemplos ejecutables (en los 6 lenguajes)

Cada binding ejecuta el mismo paso de entrenamiento en Rust garantizando seguridad de memoria y traducción de errores del host (`PyO3` GIL + `PyErr`, Node-API v9 `EnvScope` + `using`, C99 `PanicFirewall` + C++20 `Expected<T>`, Unity IL2CPP `GCHandle` + `[AOT.MonoPInvokeCallback]`, Java 23 `Arena.ofShared()` + `Linker.upcallStub` y Android JNI `NewGlobalRef`).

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

## 5. Referencia técnica

:::details Matriz completa de 20 entrenadores RL en vivo (7 familias de modalidad)
Cada entrenador envuelve `TrainConfig` (`learning_rate`, `max_grad_norm`, `weight_sync_every`, `seed`) y emite `TrainEvent::StepEnd` hacia `CallbackChain`.

| # | Familia | Entrenador | Estructura Config | Valores por defecto y modos clave | Prefijo de métricas |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | LLM / RLVR | `GrpoTrainer` | `GrpoConfig` | `group_size=4`, `ppo_epochs=1`, `clip_low=0.2`, `clip_high=0.2`, `kl_beta=0.04`, `kl_estimator=K3`, `StandardGrpo`/`DrGrpo`/`Rloo` | `grpo/*` (`loss`, `reward_mean`, `kl`, `clip_fraction`) |
| 2 | LLM / RLVR | `PpoTrainer` | `PpoConfig` | `GaeEstimator`: `ppo_epochs=2`, `gamma=1.0`, `gae_lambda=0.95`, `clip_range=0.2`, `vf_coef=0.5`, `entropy_coef=0.01`, `kl_coef=0.05` | `ppo/*` (`loss`, `policy_loss`, `value_loss`, `approx_kl`) |
| 3 | LLM / RLVR | `DpoTrainer` | `DpoConfig` | `beta=0.1`, `length_normalize=false`; 6 variantes: `Sigmoid`, `Ipo`, `Cdpo`, `SimPo`, `Kto` (`step_kto`), `Orpo` | `dpo/*`, `orpo/*`, `kto/*` (`loss`, `margin`, `accuracy`) |
| 4 | LLM / RLVR | `SftTrainer` | `SftConfig` | `completion_only=true` (`sft_masked_ce_loss`, `loss_mask=false` anula gradientes del prompt) | `sft/*` (`loss`, `perplexity`) |
| 5 | LLM / RLVR | `RewardTrainer` | `RewardConfig` | `margin=0.0`, Bradley-Terry $-\log\sigma(r(y^+) - r(y^-) - m)$ | `rm/*` (`loss`, `accuracy`, `margin`) |
| 6 | Destilación | `OpdTrainer` | `OpdConfig` | `group_size=2`, `distill_weight=1.0`, `rl_weight=0.0`, `clip_range=0.2`; `ReverseKl`, `ForwardKl`, `GeneralizedJsd{beta}`, `SkewKl{alpha}` | `opd/*` (`loss`, `distill_loss`, `mean_log_ratio`) |
| 7 | Destilación | `DmdTrainer` | `DmdConfig` | `fake_score_lr=1e-4`, `fake_score_steps_per_gen_step=2`, `normalize_dmd_grad=true`, `gan_weight=0.0`, `regression_anchor_weight=0.0` | `dmd/*` (`loss`, `fake_score_loss`, `gan_loss`) |
| 8 | Destilación | `ScmTrainer` | `ScmConfig` | TrigFlow $x_t = \cos(\frac{\pi}{2}t)x_0 + \sin(\frac{\pi}{2}t)\epsilon$, Pseudo-Huber `huber_c=0.05`, `tangent_warmup_steps=10` | `scm/*` (`loss`, `warmup_scale`) |
| 9 | Difusión / Flujo | `FlowGrpoTrainer` | `FlowGrpoConfig` | Log-probs SDE 5D `[B,T,C,H,W]` (`ddpo_flow_grpo_loss`): `group_size=4`, `clip_low=0.1`, `clip_high=0.1`, `kl_beta=0.02`, `video_early_step_boost=1.0` | `flow_grpo/*` (`loss`, `reward_mean`, `kl`, `clip_fraction`) |
| 10 | Difusión / Flujo | `DiffusionDpoTrainer` | `DiffusionDpoConfig` | Margen de error de denoising vs. ref; `beta=100.0` (`500..5000` MSE píxel/latente; `1..10` objetivos de velocidad) | `diffusion_dpo/*` (`loss`, `margin`, `accuracy`) |
| 11 | Difusión / Flujo | `ReflTrainer` | `ReflConfig` | Directo $-\text{reward\_scale}\cdot\nabla_x R(x_0)$ vía `DRaFT-K`: `reward_scale=1.0`, `anchor_weight=0.1`, `trunc_backprop_steps=1` | `refl/*` (`loss`, `reward_mean`, `anchor_loss`) |
| 12 | Vídeo nativo | `VideoGrpoTrainer` | `VideoGrpoConfig` | `group_size=4`, `clip_low=0.1`, `clip_high=0.1`, `kl_beta=0.02`, `temporal_smoothness_penalty=0.1`, `flicker_penalty=0.2`, `early_chunk_weight=1.25` | `video_grpo/*` (`loss`, `reward_mean`, `temporal_penalty`) |
| 13 | Vídeo nativo | `SelfForcingVideoTrainer` | `SelfForcingConfig` | Fragmentos estudiante con caché KV (`SelfForcingVideoItem`) + DMD2: `fake_score_lr=1e-4`, `fake_score_steps_per_gen_step=2`, `boundary_continuity_weight=0.1`, `grad_horizon_chunks=None` | `self_forcing/*` (`loss`, `fake_score_loss`, `continuity_loss`) |
| 14 | Audio-LM | `AudioLmGrpoTrainer` | `AudioLmGrpoConfig` | `rvq_multi_codebook_grpo_loss` + `audio_text_alignment_loss`: `text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `alignment_penalty_weight=0.05`, `[1.0, 8.0]` cuadros/tok | `audio_grpo/*` (`loss`, `reward_mean`, `alignment_penalty`) |
| 15 | Audio-LM | `AudioLmDpoTrainer` | `AudioLmDpoConfig` | `beta=0.1`, `loss_kind=Sigmoid`/`Ipo`/`Cdpo`/`SimPo`, `text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `length_normalize=true` | `audio_dpo/*` (`loss`, `margin`, `accuracy`) |
| 16 | Audio-LM | `AudioLmOpdTrainer` | `AudioLmOpdConfig` | `group_size=2`, `mode=SpeechToSpeech` o `TextTeacherToAudioStudent`, `divergence=ReverseKl`, `acoustic_anchor_weight=0.2` | `audio_opd/*` (`loss`, `distill_loss`, `acoustic_anchor_kl`) |
| 17 | Control / Robótica | `EnvPpoTrainer` | `EnvPpoConfig` | `SyncVecEnv` + `ControlActorCritic`: `rollout_steps=32`, `ppo_epochs=4`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, `vf_coef=0.5`, `entropy_coef=0.01` | `env_ppo/*` (`loss`, `policy_loss`, `value_loss`, `entropy`) |
| 18 | Control / Robótica | `SacTrainer` | `SacConfig` | Twin-Q + Polyak + `ReplayBuffer`: `gamma=0.99`, `tau=0.005`, `batch_size=32`, `learning_starts=32`, `initial_alpha=0.2`, `auto_alpha=true`, `target_entropy=-1.0`, `alpha_lr=3e-4` | `sac/*` (`critic_loss`, `actor_loss`, `alpha`, `alpha_loss`) |
| 19 | Control / Robótica | `DqnTrainer` | `DqnConfig` | Double-DQN (`double_dqn_huber_loss`): `gamma=0.99`, `batch_size=32`, `learning_starts=32`, `target_update_every=10`, `target_tau=1.0`, `huber_delta=1.0`, `eps=1.0->0.05` en `500` pasos | `dqn/*` (`loss`, `epsilon`, `mean_q`) |
| 20 | Modelo de mundo | `DreamerTrainer` | `DreamerConfig` | RSSM (`world_dynamics_kl_loss` free-bits) + `dreamer_lambda_returns` + `symlog`/`symexp`: `world_model_lr=3e-4`, `batch_size=16`, `learning_starts=16`, `imagination_horizon=8`, `gamma=0.99`, `lambda=0.95` | `dreamer/*` (`total_loss`, `world_model_loss`, `dynamics_kl`, `actor_loss`, `critic_loss`) |

#### Seis objetivos de preferencia de `DpoTrainer` (`PreferenceAlgorithm` / `DpoLossKind`)

| Algoritmo | Variante de configuración | Objetivo matemático | ¿Modelo ref? |
| :--- | :--- | :--- | :--- |
| **DPO** | `Dpo(DpoLossKind::Sigmoid)` | $-\log\sigma(\beta(\Delta_\theta - \Delta_{\text{ref}}))$ | Sí |
| **IPO** | `Dpo(DpoLossKind::Ipo)` | $((\Delta_\theta - \Delta_{\text{ref}}) - \frac{1}{2\beta})^2$ | Sí |
| **cDPO** | `Dpo(DpoLossKind::Cdpo { label_smoothing })` | $(1-\varepsilon)(-\log\sigma(\beta h)) + \varepsilon(-\log\sigma(-\beta h))$ | Sí |
| **SimPO** | `Dpo(DpoLossKind::SimPo { gamma })` | $-\log\sigma(\beta(\frac{1}{\lvert y^+ \rvert}\log\pi(y^+) - \frac{1}{\lvert y^- \rvert}\log\pi(y^-)) - \gamma)$ | **No** |
| **KTO** | `Kto { desirable_weight, undesirable_weight }` | Pérdida de teoría prospectiva sobre feedback binario no pareado (`step_kto`) | Sí |
| **ORPO** | `Orpo { lambda }` | $\mathcal{L}_{\text{SFT}}(y^+) - \lambda\log\sigma(\log(\text{odds}_\theta(y^+) / \text{odds}_\theta(y^-)))$ | **No** |

#### Ecuaciones centrales específicas por modalidad

- **Emparejamiento de score DMD / DMD2 (`DmdTrainer`)**:
  $$\nabla_\theta \mathcal{L}_{\text{DMD}} = \mathbb{E}_{z, t}\!\left[\frac{s_{\text{fake}}(x_t, t) - s_{\text{real}}(x_t, t)}{\mathrm{mean}(|x_{\text{fake}} - s_{\text{real}}|)}\, \frac{\partial x_{\text{fake}}}{\partial \theta}\right]$$
- **Diffusion-DPO (`DiffusionDpoTrainer`)**:
  $$\mathcal{L} = -\log\sigma\!\big(-\beta [(\|e_\theta^+\|^2 - \|e_{\text{ref}}^+\|^2) - (\|e_\theta^-\|^2 - \|e_{\text{ref}}^-\|^2)]\big)$$
- **Consistencia temporal de vídeo (`VideoGrpoTrainer`)**:
  $$r_{\text{eff}} = r_{\text{raw}} - w_{\text{smooth}} \frac{1}{T-1}\sum_t \|f_{t+1} - f_t\|_2^2 - w_{\text{flicker}} \frac{1}{T-2}\sum_t \|f_{t+2} - 2 f_{t+1} + f_t\|_2^2$$
- **Retornos $\lambda$ de imaginación DreamerV3 (`DreamerTrainer`)**:
  $$R_t^\lambda = r_t + \gamma c_t \Big((1-\lambda) V_{t+1} + \lambda R_{t+1}^\lambda\Big), \qquad \mathrm{symlog}(x) = \mathrm{sign}(x)\ln(|x| + 1)$$

#### Contrato de traits SPI (`crates/synop-framework/src/rl/spi.rs`)

| Trait SPI | Métodos principales | Implementaciones en producción |
| :--- | :--- | :--- |
| `PolicyBackend` | `compute_log_probs`, `compute_values`, `apply_step`, `weight_generation`, `snapshot_params` | Modelo nativo SynOP, puente PyTorch/FSDP, adaptador LoRA |
| `RolloutBackend` | `generate(prompts, group_size) -> Vec<RolloutSample>` | `synop-serve`, clúster remoto vLLM/SGLang, muestreador de difusión/flujo |
| `RewardFn` / `CompositeReward` | `score(samples) -> Vec<RewardOutcome>` | Verificadores de matemáticas/código, RMs neuronales, CLIP/PickScore, WER ASR, RPC |
| `ReferencePolicy` / `TeacherPolicy` | `ref_log_probs` o `teacher_log_probs` congelados (`CachedRefPolicy`) | Pesos base, pasada con LoRA desactivado, servidor maestro mayor |
| `WeightSyncPort` | `sync_weights(generation, params) -> WeightSyncReceipt` | `synop-serve::WeightHotSwapCoordinator`, broadcast NCCL, HTTP/gRPC |
| `GeneratorBackend` / `ScoreCriticBackend` | Generador latente en pocos pasos + score real congelado y crítico fake en línea | DiT / UNet / DiT causal de vídeo para DMD2, sCM, Self-Forcing |
| `DifferentiableReward` | Recompensa escalar + $\nabla_x R(x)$ en espacio latente/píxel | Cabezas diferenciables de estética, PickScore o física (`ReflTrainer`) |
| `Env` / `VecEnv` / `SyncVecEnv` | `reset` / `step` con reinicio automático al terminar o truncar | Gymnasium, MuJoCo, IsaacLab, Unity ML-Agents, UE5, Android JNI |
| `ControlActorCritic` / `SacAgentBackend` / `DqnAgentBackend` / `WorldModelBackend` | Backends actor-crítico, twin-Q, Q-network e imaginación RSSM | Políticas robóticas continuas/discretas y modelos latentes de mundo |

#### Matriz de decisión de escenario a entrenador

| Escenario / Modalidad | Entrenador | Primeros parámetros a ajustar |
| :--- | :--- | :--- |
| LLM matemáticas / código / uso de herramientas con recompensas verificables | `GrpoTrainer` (`DrGrpo` + Clip-Higher) | `group_size=8..16`, `clip_high=0.28`, `kl_beta=0.0..0.01` |
| RLHF de LLM con RM neuronal entrenado y crédito denso | `PpoTrainer` | `gamma=1.0`, `kl_coef=0.05`, calentar crítico (`vf_coef=0.5..1.0`) |
| Pares de preferencias offline (ruidosos vs. poca VRAM) | `DpoTrainer` (`IPO` / `SimPO`) | `IPO` para pares ruidosos; `SimPO` (`length_normalize=true`) elimina ref |
| Registros no pareados pulgar arriba / pulgar abajo | `DpoTrainer` (`Kto`, `step_kto`) | Ajustar `desirable_weight` / `undesirable_weight` |
| Destilar un maestro 70B en un estudiante 7B | `OpdTrainer` (`ReverseKl` / `GeneralizedJsd`) | Añadir `rl_weight > 0` para híbrido OPD+RLVR |
| Comprimir DiT/Flow de 50 pasos a 1–4 pasos | `DmdTrainer` o `ScmTrainer` | `DmdTrainer` (`fake_score_steps_per_gen_step=3..5`) para máxima fidelidad en 1–4 pasos |
| RL de flujo en imagen/vídeo con recompensas no diferenciables | `FlowGrpoTrainer` / `VideoGrpoTrainer` | `video_early_step_boost=1.2..1.5`; ajustar `flicker_penalty` |
| Difusión con recompensa diferenciable estética/física | `ReflTrainer` | `trunc_backprop_steps=1..4`, `anchor_weight=0.1` |
| Vídeo causal en streaming sin deriva por sesgo de exposición | `SelfForcingVideoTrainer` | Configurar `grad_horizon_chunks` para vídeos de un minuto |
| RL de Codec-LM de voz o destilación texto a audio | `AudioLmGrpoTrainer` / `AudioLmOpdTrainer` | Ajustar `codebook_weights` y `TextTeacherToAudioStudent` (`acoustic_anchor_weight=0.2`) |
| Física paralela rápida vs. robótica continua costosa | `EnvPpoTrainer` / `SacTrainer` / `DreamerTrainer` | `EnvPpoTrainer` para 1000+ entornos; `SacTrainer` (`target_entropy=-dim(A)`); `DreamerTrainer` (`imagination_horizon=8..15`) |
:::

:::details Guardas de estabilidad y resolución de problemas
#### Defensa numérica en tres capas
1. **Entradas tipadas por dominio y `NumericFirewall`**: `LogProbF32::try_new(v)` rechaza log-probabilidades positivas o no finitas en la entrada. Cada kernel de pérdida verifica `ensure_finite_f32`/`ensure_finite_f64` en entradas, salidas y escalares `MetricMap` y acota log-cocientes en `[-20.0, 20.0]`.
2. **Testigo `VerifiedGrads` en compilación**: `VerifiedGrads::clip_and_verify(&ctx, &mut grads, max_norm)` verifica finitud y recorta la norma global $L_2$ en una pasada; `Optimizer::step_verified` no acepta ningún búfer de gradientes sin validar.
3. **`DiagnosticsCallback` en tiempo real**: Rastrea `OnlineWelfordState` de 4.º orden sobre `loss` y `grad_norm`, marca métricas no finitas al instante y detiene limpiamente (`CallbackAction::StopTraining`) cuando `stop_on_critical=true`.

#### Arquitectura del puente de callbacks políglota
- **Rust**: `Arc<dyn Trait>` (`Send + Sync`) de sobrecarga cero en `synop-framework::rl::spi`.
- **Python (`src/python/rl_trainers.rs`)**: Adaptadores `Py<PyAny>` adquieren el GIL vía `Python::with_gil`, validan formas y propagan `PyErr` a través de `FrameworkError::ExternalServiceError`.
- **TypeScript (`crates/synop-node/src/rl_trainers.rs`)**: `napi_create_reference` + `owner_thread: ThreadId` + `EnvScope` RAII + `Symbol.dispose` (`using`).
- **C99 / C++20 (`crates/synop-ffi/src/rl_trainers.rs`, `cpp/include/synop/rl_trainers.hpp`)**: Punteros a función `extern "C"` + `void* user_data` + `SynopRlDropFn`, envueltos en `PanicFirewall` y devolviendo `synop::Expected<T>`.
- **C# / Unity IL2CPP (`csharp/src/SynOP/Rl/RlTrainers.cs`)**: `GCHandle.Alloc` fijado en `IntPtr userData`, despachado por stubs `static` `[AOT.MonoPInvokeCallback]` y liberado en el trampolín nativo `Drop`.
- **Java 23 Panama FFM y Android JNI (`jvm/synop-java`, `jvm/synop-jni/native/synop_jni.c`)**: `Linker.upcallStub` dentro de `Arena.ofShared()` (cerrado tras liberar), o `JavaVM*` + `NewGlobalRef` + `ExceptionCheck` + `DeleteGlobalRef`.

#### Modos de fallo y soluciones concretas

| Modo de fallo | Métricas indicadoras | Causa raíz | Solución concreta en SynOP |
| :--- | :--- | :--- | :--- |
| **Reward Hacking** | `reward_mean` se dispara mientras eval colapsa; `approx_kl > 0.2` | La política explota brechas de la recompensa sustituta | Subir `kl_beta` (`0.02 -> 0.08`) con `KlEstimator::K3`; combinar reglas verificables + RM en `CompositeReward` |
| **Explosión de KL** | Picos en `kl_loss`; `clip_fraction > 0.3`; z-score de `grad_norm` `> 4.5` | LR demasiado alto, rollouts obsoletos o demasiadas `ppo_epochs` | Dividir LR entre 3, fijar `ppo_epochs=1`, `weight_sync_every=1`, `stop_on_critical=true` |
| **Grupos de varianza cero** | `grpo/loss ≈ 0`, `grad_norm ≈ 0`, `reward_mean` atascado en `0` o `1` | Todos los $K$ rollouts obtienen la misma puntuación ($A_i = 0$) | Subir `group_size` (`4 -> 16`), subir temperatura (`0.7 -> 1.0`), remuestrear grupos degenerados (DAPO) |
| **Colapso de entropía** | `entropy_bonus -> 0`; respuestas repetitivas de plantilla | `clip_high` suprime tokens de baja prob o `entropy_coef=0` | Activar DAPO Clip-Higher (`clip_low=0.2`, `clip_high=0.28`), cambiar a `DrGrpo`, activar `entropy_coef=0.01` / `auto_alpha=true` |
| **Sesgo de longitud / dificultad** | Respuestas erróneas alcanzan `max_tokens` o se encogen a fragmentos | GRPO estándar $1/\sigma_g$ sobrepondera extremos; DPO sin normalizar | Cambiar `StandardGrpo -> DrGrpo`; activar `length_normalize=true` en `DpoConfig` / `AudioLmDpoConfig` |
| **Retraso del crítico / fake-score** | `ppo/value_loss` sube; `dmd/loss` oscila o difumina | El crítico queda rezagado respecto a la política/generador | Aumentar `fake_score_steps_per_gen_step` (`2 -> 4`) y `fake_score_lr` en `DmdConfig`/`SelfForcingConfig`; subir `vf_coef` |
:::

Para layouts ABI C99, hilos en UE5/Unity y empaquetado móvil, consulte [08 — Interoperabilidad políglota y motores de juegos/móvil](08-polyglot-interop-and-engines.md). Para análisis forense por capa de jacobianos, gradientes y normas, continúe con [06 — Suite de diagnósticos profundos](06-deep-diagnostics-suite.md).
