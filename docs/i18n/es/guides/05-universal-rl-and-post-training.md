# 05 — RL universal y postentrenamiento (`synop-framework::rl`)

La Capa 6 (`synop-framework::rl`) unifica el **postentrenamiento de LLM y RLVR, la destilación on-policy y por ajuste de distribuciones, el RL de difusión y flujo de imagen/vídeo, el RL autorregresivo nativo de vídeo, el RL de Audio-LM multicódigo, el RL clásico de control/robótica y el RL basado en modelos de mundo** en **7 familias de entrenadores y 20 entrenadores activos conectados mediante callbacks** con 100% de paridad en los **6 lenguajes** (Rust, Python, TypeScript, C99/C++20/UE5, C#/Unity IL2CPP y Java 23 Panama FFM / Android JNI).

---

## 1. Visión general de la arquitectura: por qué los callbacks SPI desacoplados funcionan en todas partes

La mayoría de los frameworks de RL acoplan estrechamente la matemática de las pérdidas a un único runtime de modelos, motor de rollouts o simulador. En cuanto pasas de LLMs de texto a modelos de vídeo de rectified-flow, códecs de voz multicódigo o un bucle físico de Unity/UE5, acabas reescribiendo toda la pila de entrenamiento.

SynOP divide limpiamente la Capa 6 mediante una **interfaz de proveedor de servicios (SPI) estrecha (`crates/synop-framework/src/rl/spi.rs`)**:

```mermaid
flowchart LR
    subgraph Host["Runtime anfitrión (Rust / Python / TS / C++ / C# / Java)"]
        RB["RolloutBackend / Env / VecEnv"]
        PB["PolicyBackend / GeneratorBackend / WorldModelBackend"]
        RF["RewardFn / CompositeReward / DifferentiableReward"]
        RP["ReferencePolicy / TeacherPolicy / ScoreCriticBackend"]
        WS["WeightSyncPort"]
    end

    subgraph Core["Núcleo Rust Capa 6 de SynOP (NumericFirewall + kernels de pérdida)"]
        ADV["Estimadores de ventaja<br/>GRPO / Dr.GRPO / RLOO / GAE / Lambda-Returns"]
        LOSS["Kernels de pérdida puramente funcionales<br/>Subrogada recortada / Familia DPO / OPD / DMD2 / sCM / SAC / DDQN"]
        CB["CallbackChain<br/>DiagnosticsCallback / CheckpointPort"]
    end

    RB -->|"RolloutSample / EnvStep"| Core
    RF -->|"RewardOutcome"| ADV
    PB -->|"log_probs / values / latents"| LOSS
    RP -->|"ref_log_probs / teacher / real_score"| LOSS
    LOSS -->|"Señales de gradiente verificadas"| PB
    PB -->|"snapshot_params"| WS
    Core --> CB
```

Cada entrenador es dueño de la **orquestación, la normalización de ventajas, los límites de seguridad numérica (`NumericFirewall`), la matemática de KL/preferencias/destilación, la agregación de métricas y los callbacks de ciclo de vida**, delegando el forward/backward específico del modelo y el avance del entorno en traits conectables:

| Trait SPI | Responsabilidad | Implementación típica en producción |
| :--- | :--- | :--- |
| `PolicyBackend` | `compute_log_probs`, `compute_values`, `apply_step`, `weight_generation`, `snapshot_params` | Modelo nativo de SynOP, puente PyTorch/FSDP, adaptador LoRA |
| `RolloutBackend` | `generate(prompts, group_size) -> Vec<RolloutSample>` | `synop-serve`, clúster remoto vLLM/SGLang, muestreador de difusión/flujo |
| `RewardFn` / `CompositeReward` | `score(samples) -> Vec<RewardOutcome>` (composición ponderada + desgloses) | Verificadores matemáticos/de código, RM neuronales, CLIP/PickScore, WER de ASR, RPC remoto |
| `ReferencePolicy` / `TeacherPolicy` | `ref_log_probs` o `teacher_log_probs` congelados (`CachedRefPolicy` soportado) | Pesos base, pase forward con LoRA desactivado, servidor maestro más grande |
| `WeightSyncPort` | `sync_weights(generation, params) -> WeightSyncReceipt` | `synop-serve::WeightHotSwapCoordinator`, difusión NCCL, HTTP/gRPC |
| `GeneratorBackend` / `ScoreCriticBackend` | Generador latente de pocos pasos + crítico de puntuación real congelado y falsa en línea | DiT / UNet / DiT causal de vídeo para DMD2, sCM y Self-Forcing |
| `DifferentiableReward` | Devuelve la recompensa escalar **y** $\nabla_x R(x)$ directamente en espacio latente/píxel | Cabezas diferenciables estéticas, PickScore o físicas (ReFL) |
| `Env` / `VecEnv` / `SyncVecEnv` | `reset` / `step` con reinicio automático al terminar o truncarse el episodio | Gymnasium, MuJoCo, IsaacLab, Unity ML-Agents, UE5, Android JNI |
| `ControlActorCritic` / `SacAgentBackend` / `DqnAgentBackend` / `WorldModelBackend` | Backends especializados actor-crítico, red Q e imaginación RSSM | Políticas robóticas continuas/discretas y modelos de mundo latentes |

Dado que cada kernel de pérdida opera sobre log-probabilidades `f32`/`f64`, latentes y señales escalares verificadas, **exactamente el mismo motor numérico en Rust se ejecuta de forma idéntica tanto si tu política vive en PyTorch, C++20/UE5, Unity IL2CPP, Node.js o Java 23**.

---

## 2. Recorrido completo: las 7 familias y los 20 entrenadores activos

Cada entrenador envuelve una configuración compartida `TrainConfig` (`learning_rate`, `max_grad_norm`, `weight_sync_every`, `seed`) y emite `TrainEvent::StepEnd` hacia su `CallbackChain`.

### Catálogo de consulta rápida (los 20 entrenadores)

| # | Familia | Entrenador | Estructura de config | Prefijo principal de métricas |
| :-: | :--- | :--- | :--- | :--- |
| 1 | LLM / RLVR | `GrpoTrainer` | `GrpoConfig` | `grpo/*` (`loss`, `reward_mean`, `kl`, `clip_fraction`) |
| 2 | LLM / RLVR | `PpoTrainer` | `PpoConfig` | `ppo/*` (`loss`, `policy_loss`, `value_loss`, `approx_kl`) |
| 3 | LLM / RLVR | `DpoTrainer` | `DpoConfig` | `dpo/*`, `orpo/*`, `kto/*` (`loss`, `margin`, `accuracy`) |
| 4 | LLM / RLVR | `SftTrainer` | `SftConfig` | `sft/*` (`loss`, `perplexity`) |
| 5 | LLM / RLVR | `RewardTrainer` | `RewardConfig` | `rm/*` (`loss`, `accuracy`, `margin`) |
| 6 | Destilación | `OpdTrainer` | `OpdConfig` | `opd/*` (`loss`, `distill_loss`, `mean_log_ratio`) |
| 7 | Destilación | `DmdTrainer` | `DmdConfig` | `dmd/*` (`loss`, `fake_score_loss`, `gan_loss`) |
| 8 | Destilación | `ScmTrainer` | `ScmConfig` | `scm/*` (`loss`, `warmup_scale`) |
| 9 | Difusión / Flujo | `FlowGrpoTrainer` | `FlowGrpoConfig` | `flow_grpo/*` (`loss`, `reward_mean`, `kl`, `clip_fraction`) |
| 10 | Difusión / Flujo | `DiffusionDpoTrainer` | `DiffusionDpoConfig` | `diffusion_dpo/*` (`loss`, `margin`, `accuracy`) |
| 11 | Difusión / Flujo | `ReflTrainer` | `ReflConfig` | `refl/*` (`loss`, `reward_mean`, `anchor_loss`) |
| 12 | Nativo de vídeo | `VideoGrpoTrainer` | `VideoGrpoConfig` | `video_grpo/*` (`loss`, `reward_mean`, `temporal_penalty`) |
| 13 | Nativo de vídeo | `SelfForcingVideoTrainer` | `SelfForcingConfig` | `self_forcing/*` (`loss`, `fake_score_loss`, `continuity_loss`) |
| 14 | Audio-LM | `AudioLmGrpoTrainer` | `AudioLmGrpoConfig` | `audio_grpo/*` (`loss`, `reward_mean`, `alignment_penalty`) |
| 15 | Audio-LM | `AudioLmDpoTrainer` | `AudioLmDpoConfig` | `audio_dpo/*` (`loss`, `margin`, `accuracy`) |
| 16 | Audio-LM | `AudioLmOpdTrainer` | `AudioLmOpdConfig` | `audio_opd/*` (`loss`, `distill_loss`, `acoustic_anchor_kl`) |
| 17 | Control / Robótica | `EnvPpoTrainer` | `EnvPpoConfig` | `env_ppo/*` (`loss`, `policy_loss`, `value_loss`, `entropy`) |
| 18 | Control / Robótica | `SacTrainer` | `SacConfig` | `sac/*` (`critic_loss`, `actor_loss`, `alpha`, `alpha_loss`) |
| 19 | Control / Robótica | `DqnTrainer` | `DqnConfig` | `dqn/*` (`loss`, `epsilon`, `mean_q`) |
| 20 | Modelo de mundo | `DreamerTrainer` | `DreamerConfig` | `dreamer/*` (`total_loss`, `world_model_loss`, `dynamics_kl`, `actor_loss`, `critic_loss`) |

### Familia A — Postentrenamiento de LLM y multimodal / RLVR (`rl::trainers::llm` — 5 entrenadores)

#### 1. `GrpoTrainer` — GRPO, Dr.GRPO, DAPO y RLOO
El RL de recompensas verificables relativo al grupo elimina la costosa red crítica evaluando $K = \text{group\_size}$ rollouts $\{y_1, \dots, y_K\}$ por prompt $x$ y calculando ventajas intragrupo mediante `GrpoAdvantageKind`:

- **`StandardGrpo` (predeterminado)**: $A_i = \frac{r_i - \mu_g}{\sigma_g + \epsilon}$ con $\epsilon = 10^{-6}$. Normaliza la escala de recompensa por prompt, haciendo que el entrenamiento sea invariante a la magnitud de la recompensa.
- **`DrGrpo`**: $A_i = r_i - \mu_g$ (`GrpoGroupNormalizer::dr_grpo()`). Elimina el sesgo de dificultad $1/\sigma_g$ que sobrepondera prompts atípicos demasiado fáciles o difíciles y suprime el sesgo de longitud en cadenas largas de razonamiento.
- **`Rloo`**: $A_i = r_i - \frac{1}{K - 1}\sum_{j \neq i} r_j = \frac{K}{K - 1}(r_i - \mu_g)$ (`RlooEstimator`). Línea base REINFORCE leave-one-out insesgada con menor varianza que las líneas base de una sola muestra.
- **Receta DAPO**: Configura **Clip-Higher** asimétrico (`clip_low = 0.2`, `clip_high = 0.28`), desactiva o reduce KL (`kl_beta = 0.0`) y filtra los grupos de varianza cero ($\sigma_g \approx 0$) en tu `RolloutBackend` (muestreo dinámico) para que los tokens exploratorios poco frecuentes puedan crecer sin recortarse prematuramente.

La pérdida subrogada recortada por token con KL de Schulman (`KlEstimator::K1`, `K2` o el estimador no negativo de baja varianza `K3` $= e^{\log\pi_{\text{ref}} - \log\pi_\theta} - (\log\pi_{\text{ref}} - \log\pi_\theta) - 1$) es:

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{N}\sum_{t=1}^{N} \min\!\left(\rho_t A_t,\; \mathrm{clip}(\rho_t, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}) A_t\right) + \beta_{\text{KL}}\, \widehat{D}_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$$

donde $\rho_t = \exp(\mathrm{clamp}(\log\pi_\theta(a_t) - \log\pi_{\text{old}}(a_t), -20, 20))$.

- **Valores predeterminados (`GrpoConfig`)**: `group_size=4`, `ppo_epochs=1`, `clip_low=0.2`, `clip_high=0.2`, `kl_beta=0.04`, `kl_estimator=KlEstimator::K3`, `advantage_kind=StandardGrpo`.
- **Consejos de ajuste**: Empieza con `group_size=8..16` para tareas verificables de matemática o programación; cambia a `DrGrpo` + `clip_high=0.28` + `kl_beta=0.0..0.01` si las trazas de razonamiento colapsan en longitud o se estancan pronto.

#### 2. `PpoTrainer` — PPO actor-crítico a nivel de token con GAE
Utiliza una cabeza de valor entrenada (`PolicyBackend::compute_values`) y `GaeEstimator` ($\delta_t = r_t + \gamma V(s_{t+1})(1 - d_t) - V(s_t)$, $A_t^{\text{GAE}} = \sum_{l \ge 0}(\gamma\lambda)^l \delta_{t+l}$) para proporcionar asignación de crédito densa a nivel de token.

- **Valores predeterminados (`PpoConfig`)**: `ppo_epochs=2`, `gamma=1.0`, `gae_lambda=0.95`, `clip_range=0.2`, `vf_coef=0.5`, `entropy_coef=0.01`, `kl_coef=0.05`, `kl_estimator=K3`.
- **Consejos de ajuste**: Usa `gamma=1.0` para respuestas episódicas de LLM; calienta el crítico (`vf_coef=0.5..1.0`) durante 10–20 pasos antes de subir la tasa de aprendizaje de la política si la escala de recompensa cambia bruscamente.

#### 3. `DpoTrainer` — Optimización unificada de preferencias (DPO, IPO, cDPO, SimPO, KTO, ORPO)
Un único entrenador gestiona seis objetivos de preferencia mediante `PreferenceAlgorithm` y `DpoLossKind`:

| Algoritmo | Variante de configuración | Objetivo matemático | ¿Modelo de referencia? |
| :--- | :--- | :--- | :--- |
| **DPO** | `PreferenceAlgorithm::Dpo(DpoLossKind::Sigmoid)` | $-\log \sigma(\beta (\Delta_\theta - \Delta_{\text{ref}}))$ donde $\Delta = \log\pi(y^+) - \log\pi(y^-)$ | Sí |
| **IPO** | `PreferenceAlgorithm::Dpo(DpoLossKind::Ipo)` | $\big((\Delta_\theta - \Delta_{\text{ref}}) - \frac{1}{2\beta}\big)^2$ (evita sobreajuste en pares deterministas) | Sí |
| **cDPO** | `PreferenceAlgorithm::Dpo(DpoLossKind::Cdpo { label_smoothing })` | $(1-\varepsilon)(-\log\sigma(\beta h)) + \varepsilon(-\log\sigma(-\beta h))$ (etiquetas ruidosas) | Sí |
| **SimPO** | `PreferenceAlgorithm::Dpo(DpoLossKind::SimPo { gamma })` | $-\log\sigma\big(\beta(\frac{1}{|y^+|}\log\pi(y^+) - \frac{1}{|y^-|}\log\pi(y^-)) - \gamma\big)$ | **No** |
| **KTO** | `PreferenceAlgorithm::Kto { desirable_weight, undesirable_weight }` | Pérdida de teoría prospectiva de Kahneman-Tversky sobre retroalimentación binaria **no emparejada** (`step_kto`) | Sí |
| **ORPO** | `PreferenceAlgorithm::Orpo { lambda }` | $\mathcal{L}_{\text{SFT}}(y^+) - \lambda \log\sigma\big(\log\frac{\text{odds}_\theta(y^+)}{\text{odds}_\theta(y^-)}\big)$ | **No** |

- **Valores predeterminados (`DpoConfig`)**: `beta=0.1`, `algorithm=Dpo(Sigmoid)`, `length_normalize=false` (activa `length_normalize=true` para SimPO y ORPO).
- **Consejos de ajuste**: Prefiere `IPO` o `cDPO(0.1)` en etiquetas humanas de preferencia ruidosas; utiliza `SimPO` (`beta=2.0..2.5`, `gamma=0.5..1.5`, `length_normalize=true`) cuando la memoria de GPU no permite mantener un modelo de referencia.

#### 4. `SftTrainer` y 5. `RewardTrainer`
- **`SftTrainer`**: Entropía cruzada con enmascaramiento de prompt (`sft_masked_ce_loss`) donde `loss_mask=false` anula los gradientes del prompt (`SftConfig { completion_only: true }`). Registra `sft/loss` y `sft/perplexity`.
- **`RewardTrainer`**: Pérdida de clasificación de margen Bradley-Terry por pares (`bradley_terry_reward_loss`), $\mathcal{L}_{\text{RM}} = -\log\sigma(r(y^+) - r(y^-) - m)$ con `RewardConfig { margin: 0.0 }`. Registra `rm/loss` y `rm/accuracy`.

---

### Familia B — Destilación on-policy y por ajuste de distribuciones (`rl::trainers::distill` — 3 entrenadores)

#### 6. `OpdTrainer` — Destilación on-policy (OPD / GKD / híbrido OPD+RLVR)
La destilación offline estándar sufre discordancia de distribución entre entrenamiento e inferencia (sesgo de exposición). `OpdTrainer` genera rollouts **desde el estudiante**, puntúa exactamente esas trayectorias con un `TeacherPolicy` congelado y minimiza la divergencia a nivel de token (`OpdDivergenceKind`) usando log-probabilidades escalares muestreadas (sin enviar logits de vocabulario completo por RPC):

- **`ReverseKl` (predeterminado)**: Estimador K3 buscador de modos $e^{\ell_t - \ell_s} - (\ell_t - \ell_s) - 1$, ideal cuando el estudiante tiene menor capacidad que el maestro.
- **`ForwardKl`**: Subrogada cubridora de modos ponderada por importancia $\frac{1}{2} w_{\text{is}}(\ell_s - \ell_t)^2$ con $w_{\text{is}} = \mathrm{clamp}(e^{\ell_t - \ell_s}, 0.1, 10)$.
- **`GeneralizedJsd { beta }`**: Divergencia de mezcla simétrica $D_{\text{JSD}_\beta}(\pi_t \,\|\, \pi_s)$ que combina cobertura y búsqueda de modos.
- **`SkewKl { alpha }`**: KL inversa sesgada frente a la mezcla $\alpha \pi_s + (1-\alpha)\pi_t$ para gradientes estables cuando $\pi_t \ll \pi_s$.
- **Híbrido OPD + RLVR**: Adjunta `with_reward_fn` y establece `rl_weight > 0.0` para formar ventajas híbridas por token $A_t = w_{\text{rl}} A_{\text{RL}} + w_{\text{opd}}(\ell_t - \ell_s)$ dentro de una subrogada PPO recortada.
- **Valores predeterminados (`OpdConfig`)**: `group_size=2`, `divergence=ReverseKl`, `distill_weight=1.0`, `rl_weight=0.0`, `clip_range=0.2`.

#### 7. `DmdTrainer` — Destilación por ajuste de distribuciones (DMD / DMD2)
Destila maestros de difusión o flujo multipaso en **generadores de 1 o 4 pasos** haciendo coincidir la distribución del estudiante re-ruidada $p_{\text{fake},t}$ con la distribución real del maestro $p_{\text{real},t}$:

$$\nabla_\theta \mathcal{L}_{\text{DMD}} = \mathbb{E}_{z, t}\!\left[\frac{s_{\text{fake}}(x_t, t) - s_{\text{real}}(x_t, t)}{\mathrm{mean}(|x_{\text{fake}} - s_{\text{real}}|)}\, \frac{\partial x_{\text{fake}}}{\partial \theta}\right]$$

`DmdTrainer` ejecuta un **bucle de doble escala temporal**: actualiza el `ScoreCriticBackend` en línea (red de puntuación falsa) `fake_score_steps_per_gen_step` veces por cada actualización del generador, evitando el retraso del crítico.
- **Valores predeterminados (`DmdConfig`)**: `fake_score_lr=1e-4`, `fake_score_steps_per_gen_step=2` (usa `3..5` para DMD2 puro), `normalize_dmd_grad=true`, `gan_weight=0.0` (activa `> 0` con `real_sample` para la cabeza discriminadora GAN de DMD2), `regression_anchor_weight=0.0` (activa con `ode_anchor` para DMD original).

#### 8. `ScmTrainer` — Modelos de consistencia en tiempo continuo (`sCM` / TrigFlow)
Mapea estados ruidosos directamente a latentes limpios en 1–2 pasos usando **interpolación esférica TrigFlow** $x_t = \cos(\theta) x_0 + \sin(\theta)\epsilon$ donde $\theta = \frac{\pi}{2} t$, imponiendo autoconsistencia $G_\theta(x_{t_{\text{hi}}}, c, t_{\text{hi}}) \approx \mathrm{sg}(G_\theta(x_{t_{\text{lo}}}, c, t_{\text{lo}}))$ (y la frontera exacta $x_0$ cuando $t_{\text{lo}} \le 10^{-4}$) bajo una pérdida Pseudo-Huber $\sqrt{\|\Delta\|_2^2 + c^2} - c$ escalada por calentamiento lineal de tangente.
- **Valores predeterminados (`ScmConfig`)**: `huber_c=0.05`, `tangent_warmup_steps=10`.

---

### Familia C — RL de difusión y flujo para imagen y vídeo (`rl::trainers::diffusion` — 3 entrenadores)

#### 9. `FlowGrpoTrainer` — Flow-GRPO, DDPO y DanceGRPO
Trata las trayectorias inversas de eliminación de ruido SDE/ODE como un MDP sobre tensores latentes 5D `[B, T, C, H, W]` (`T == 1` imagen, `T > 1` vídeo). Cada transición de eliminación de ruido $x_{t_k} \to x_{t_{k-1}}$ aporta una log-probabilidad analítica gaussiana SDE $\log p_\theta(x_{t_{k-1}} \mid x_{t_k}, c)$, entrenada con ventajas relativas al grupo (`StandardGrpo`, `DrGrpo` o `Rloo`) y subrogada recortada por paso + KL K3 (`ddpo_flow_grpo_loss`).
- **Valores predeterminados (`FlowGrpoConfig`)**: `group_size=4`, `ppo_epochs=1`, `clip_low=0.1`, `clip_high=0.1`, `kl_beta=0.02`, `kl_estimator=K3`, `video_early_step_boost=1.0` (súbelo a `1.2..1.5` en trayectorias de vídeo para enfatizar los primeros pasos de denoising donde se forma el movimiento global).

#### 10. `DiffusionDpoTrainer` — Diffusion-DPO / Flow-DPO
Optimiza pares de generaciones ganadoras y perdedoras directamente mediante el margen de error MSE/velocidad de denoising respecto a un modelo de referencia congelado: $\mathcal{L} = -\log\sigma\big(-\beta [(\|e_\theta^+\|^2 - \|e_{\text{ref}}^+\|^2) - (\|e_\theta^-\|^2 - \|e_{\text{ref}}^-\|^2)]\big)$.
- **Valores predeterminados (`DiffusionDpoConfig`)**: `beta=100.0` (ajusta a `500..5000` para MSE de difusión en píxeles/latentes brutos; `1.0..10.0` para objetivos de velocidad rectified-flow normalizados a unidad).

#### 11. `ReflTrainer` — Retropropagación diferenciable de recompensas ReFL y DRaFT-K
Cuando tu modelo de recompensa es diferenciable (p. ej., PickScore, HPSv2, física diferenciable), `ReflTrainer` evita estimadores de gradiente de política de alta varianza y retropropaga $-\text{reward\_scale} \cdot \nabla_x R(x_0)$ directamente a través de los últimos `trunc_backprop_steps` pasos de denoising (`DRaFT-K`), estabilizado mediante un término ancla MSE (`anchor_weight`) frente a las predicciones de velocidad preentrenadas.
- **Valores predeterminados (`ReflConfig`)**: `reward_scale=1.0`, `anchor_weight=0.1`, `trunc_backprop_steps=1`.

---

### Familia D — RL nativo de vídeo y destilación autorregresiva de vídeo (`rl::trainers::video` — 2 entrenadores)

#### 12. `VideoGrpoTrainer` — GRPO de bloques causales espacio-temporales
Extiende el RL relativo al grupo a generadores causales de vídeo de horizonte largo combinando recompensas externas estéticas/de alineamiento con regularización temporal física integrada (`video_temporal_consistency_loss`):

$$r_{\text{eff}} = r_{\text{raw}} - w_{\text{smooth}} \frac{1}{T-1}\sum_t \|f_{t+1} - f_t\|_2^2 - w_{\text{flicker}} \frac{1}{T-2}\sum_t \|f_{t+2} - 2 f_{t+1} + f_t\|_2^2$$

y multiplicando los gradientes en los primeros bloques causales por `early_chunk_weight` para que la composición de la escena y la trayectoria global queden fijadas primero.
- **Valores predeterminados (`VideoGrpoConfig`)**: `group_size=4`, `ppo_epochs=1`, `clip_low=0.1`, `clip_high=0.1`, `kl_beta=0.02`, `temporal_smoothness_penalty=0.1`, `flicker_penalty=0.2`, `early_chunk_weight=1.25`.

#### 13. `SelfForcingVideoTrainer` — Destilación CausVid / Self-Forcing
Elimina el sesgo de exposición del teacher-forcing en modelos de vídeo autorregresivos en streaming: el bloque $k$ se limpia de ruido **condicionado a los bloques previamente generados por el propio estudiante en la caché KV** (¡no a fotogramas reales!), usando pasos temporales independientes Diffusion Forcing por bloque (`SelfForcingVideoItem`), ajuste de puntuación DMD2 contra el maestro bidireccional congelado, regularización de continuidad en las uniones entre bloques (`boundary_continuity_weight`) y truncamiento opcional del horizonte de gradiente (`grad_horizon_chunks`) para vídeos de varios minutos.
- **Valores predeterminados (`SelfForcingConfig`)**: `fake_score_lr=1e-4`, `fake_score_steps_per_gen_step=2`, `normalize_dmd_grad=true`, `boundary_continuity_weight=0.1`, `grad_horizon_chunks=None`.

---

### Familia E — RL para modelos de lenguaje de audio / Speech Codec-LM (`rl::trainers::audio_lm` — 3 entrenadores)

Los modelos Speech-to-Speech / Codec-LM full-duplex emiten un **canal intercalado de transcripción de texto** más **$Q$ libros de códigos acústicos jerárquicos de Cuantización Vectorial Residual (RVQ)** (tokens semánticos gruesos en el libro de códigos 0 → timbre/prosodia finos en los libros de códigos $1 \dots Q-1$).

#### 14. `AudioLmGrpoTrainer` — GRPO RVQ multicódigo
Calcula gradientes de política recortados ponderados por libro de códigos (`rvq_multi_codebook_grpo_loss`) con recompensas verificables de voz (WER de ASR, similitud coseno de hablante, MOS) más una penalización de alineamiento de velocidad del habla dúplex (`audio_text_alignment_loss`) que penaliza los fotogramas acústicos por token de texto cuando se salen de `[min_frames_per_tok, max_frames_per_tok]`.
- **Valores predeterminados (`AudioLmGrpoConfig`)**: `group_size=4`, `clip_low=0.2`, `clip_high=0.2`, `kl_beta=0.04`, `text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `alignment_penalty_weight=0.05`, `min_frames_per_tok=1.0`, `max_frames_per_tok=8.0`.

#### 15. `AudioLmDpoTrainer` — DPO RVQ multicódigo
Aplica `DpoLossKind` (`Sigmoid`, `Ipo`, `Cdpo`, `SimPo`) a lo largo de las log-probabilidades jerárquicas de texto + libros de códigos RVQ con normalización por longitud habilitada por defecto para que las locuciones más largas no distorsionen los márgenes de preferencia.
- **Valores predeterminados (`AudioLmDpoConfig`)**: `beta=0.1`, `loss_kind=Sigmoid`, `text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `length_normalize=true`.

#### 16. `AudioLmOpdTrainer` — OPD de audio Speech-to-Speech y multimodal cruzado
Admite dos configuraciones de `AudioLmOpdMode`:
- **`SpeechToSpeech` (predeterminado)**: Un maestro completo Audio-LM proporciona log-probabilidades de texto + RVQ.
- **`TextTeacherToAudioStudent`**: ¡Destilación multimodal cruzada! Un potente **maestro LLM solo de texto** supervisa el canal de transcripción del estudiante mientras una `ReferencePolicy` acústica congelada ancla los libros de códigos RVQ del estudiante (`acoustic_anchor_weight=0.2`) para que la calidad de la voz nunca se degrade mientras mejora el razonamiento.
- **Valores predeterminados (`AudioLmOpdConfig`)**: `group_size=2`, `mode=SpeechToSpeech`, `divergence=ReverseKl`, `text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `acoustic_anchor_weight=0.2`.

---

### Familia F — RL clásico de control y robótica (`rl::trainers::control` — 3 entrenadores)

#### 17. `EnvPpoTrainer` — PPO de control on-policy vectorizado
Avanza un `SyncVecEnv` durante `rollout_steps` a través de `num_envs` instancias paralelas con reinicio automático de episodios, calcula GAE($\gamma, \lambda$) y ejecuta `ppo_epochs` actualizaciones recortadas de política + valor + entropía mediante `ControlActorCritic`.
- **Valores predeterminados (`EnvPpoConfig`)**: `rollout_steps=32`, `ppo_epochs=4`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, `vf_coef=0.5`, `entropy_coef=0.01`.

#### 18. `SacTrainer` — Soft Actor-Critic (control continuo)
RL off-policy de máxima entropía con críticos Q gemelos ($y = r + \gamma(1-d)(\min(Q'_1, Q'_2) - \alpha \log\pi(a'|s'))$), actualizaciones suaves de destino de Polyak ($\theta' \leftarrow \tau\theta + (1-\tau)\theta'$), repetición de experiencias uniforme o priorizada (`ReplayBuffer`) y ajuste automático de temperatura de entropía minimizando $J(\alpha) = \mathbb{E}[-\alpha(\log\pi(a|s) + \mathcal{H}_{\text{target}})]$.
- **Valores predeterminados (`SacConfig`)**: `gamma=0.99`, `tau=0.005`, `batch_size=32`, `learning_starts=32`, `initial_alpha=0.2`, `auto_alpha=true`, `target_entropy=-1.0` (regla práctica: $-\dim(\mathcal{A})$), `alpha_lr=3e-4`.

#### 19. `DqnTrainer` — Double-DQN (control discreto)
Desacopla la selección de acción ($a^* = \arg\max_a Q_\theta(s', a)$) de la evaluación del valor ($Q_{\theta'}(s', a^*)$) para eliminar la sobreestimación de valores Q, optimizando la pérdida Huber (`double_dqn_huber_loss`) con recocido lineal $\epsilon$-greedy y sincronización periódica o de Polyak del objetivo.
- **Valores predeterminados (`DqnConfig`)**: `gamma=0.99`, `batch_size=32`, `learning_starts=32`, `target_update_every=10`, `target_tau=1.0`, `huber_delta=1.0`, `eps_start=1.0`, `eps_end=0.05`, `eps_decay_steps=500`.

---

### Familia G — RL basado en modelos de mundo (`rl::trainers::world` — 1 entrenador)

#### 20. `DreamerTrainer` — Imaginación latente DreamerV3 / Dyna
Aprende un modelo de mundo de dinámica latente compacto (RSSM) a partir de transiciones reales de `Env` (`world_dynamics_kl_loss` con free-bits $\max(b_{\text{free}}, D_{\text{KL}}(q \,\|\, p))$, más cabezas de reconstrucción, recompensa y continuación), y luego entrena un actor-crítico **puramente dentro de rollouts latentes imaginados** de longitud `imagination_horizon` usando `dreamer_lambda_returns`:

$$R_t^\lambda = r_t + \gamma c_t \Big((1-\lambda) V_{t+1} + \lambda R_{t+1}^\lambda\Big)$$

Combínalo con las cabezas de valor two-hot invariantes a la escala integradas en SynOP `symlog(x) = \mathrm{sign}(x)\ln(|x| + 1)` y `symexp(x) = \mathrm{sign}(x)(\exp(|x|) - 1)` para que un único perfil de hiperparámetros funcione con recompensas entre $10^{-3}$ y $10^{6}$.
- **Valores predeterminados (`DreamerConfig`)**: `world_model_lr=3e-4`, `batch_size=16`, `learning_starts=16`, `imagination_horizon=8`, `gamma=0.99`, `lambda=0.95`.

---

## 3. Matriz de decisión: ¿qué entrenador debo elegir?

| Escenario / Modalidad | Entrenador recomendado | Razón principal y primeros parámetros a ajustar |
| :--- | :--- | :--- |
| LLM de matemática / código / uso de herramientas con recompensas verificables pasa/falla | `GrpoTrainer` (`DrGrpo` + Clip-Higher) | Sin crítico y eficiente en memoria; fija `group_size=8..16`, `clip_high=0.28`, `kl_beta=0.0..0.01` |
| RLHF de LLM con modelo de recompensa neuronal entrenado y crédito denso | `PpoTrainer` | Cabeza de valor + GAE reducen varianza en puntuaciones RM continuas; `gamma=1.0`, `kl_coef=0.05` |
| Pares offline de preferencia humana (alta memoria frente a baja memoria) | `DpoTrainer` (`IPO` / `SimPO`) | `IPO` resiste el sobreajuste con pares ruidosos; `SimPO` (`length_normalize=true`) prescinde del modelo ref |
| Registros de producción no emparejados de pulgar arriba / abajo | `DpoTrainer` (`Kto`, `step_kto`) | No necesita completados emparejados `(chosen, rejected)` para el mismo prompt |
| Destilación de un maestro de razonamiento 70B a un estudiante 7B | `OpdTrainer` (`ReverseKl` o `JSD`) | Los rollouts on-policy del estudiante evitan el sesgo de exposición; añade `rl_weight > 0` para híbrido OPD+RLVR |
| Comprimir un modelo DiT/Flow de 50 pasos a 1–4 pasos | `DmdTrainer` o `ScmTrainer` | `DmdTrainer` (DMD2) ofrece máxima nitidez en 1–4 pasos; `ScmTrainer` no requiere crítico de puntuación falsa |
| Alinear un modelo de flujo imagen/vídeo con recompensas no diferenciables | `FlowGrpoTrainer` / `VideoGrpoTrainer` | RL de log-prob SDE por grupo; usa `VideoGrpoTrainer` cuando importa el parpadeo o la suavidad temporal |
| Alinear difusión con una recompensa diferenciable estética/física | `ReflTrainer` | La retropropagación directa $\nabla_x R(x)$ converge 5–10× más rápido que policy gradient (`trunc_backprop_steps=1..4`) |
| Generación causal de vídeo en tiempo real en streaming sin deriva | `SelfForcingVideoTrainer` | El estudiante entrena sobre sus propios bloques en caché KV; fija `grad_horizon_chunks` para vídeos largos |
| Speech Codec-LM con recompensas WER/hablante o destilación desde LLM de texto | `AudioLmGrpoTrainer` / `AudioLmOpdTrainer` | Preserva fidelidad acústica RVQ mediante `codebook_weights` y `TextTeacherToAudioStudent` |
| Simulación física paralela rápida (Gymnasium, IsaacLab, Unity, UE5) | `EnvPpoTrainer` (on-policy) / `SacTrainer` (eficiente en muestras) | `EnvPpoTrainer` escala a 1000+ entornos; `SacTrainer` destaca en robótica continua costosa |
| Robótica del mundo real o simulador lento que exige máxima eficiencia de muestras | `DreamerTrainer` | Aprende modelo de mundo latente y entrena actor-crítico en imaginación (`imagination_horizon=8..15`) |

---

## 4. Arquitectura de puente de callbacks políglota en vivo (los 6 lenguajes)

Los 20 entrenadores ejecutan **pasos reales de entrenamiento en Rust** impulsados por callbacks escritos en el lenguaje anfitrión. Cada puente impone estricta seguridad de memoria, fijación de tiempos de vida y traducción de errores entre fronteras:

1. **Rust (nativo)**: `Arc<dyn Trait>` (`Send + Sync`) sin sobrecarga. Los traits residen directamente en `synop-framework::rl::spi`.
2. **Python (`PyO3` — `src/python/rl_trainers.rs`)**: Almacena invocables del anfitrión como `Py<PyAny>` dentro de adaptadores SPI en Rust. Cada invocación de callback adquiere el GIL mediante `Python::with_gil`, invoca el método/lambda de Python, valida las formas de salida y convierte cualquier `PyErr` (`ValueError`, `TypeError`, `RuntimeError`) en `FrameworkError::ExternalServiceError` y de vuelta a la clase de excepción original de Python al retornar.
3. **TypeScript (Node-API v9 — `crates/synop-node/src/rl_trainers.rs`)**: Envuelve handles `JsFunction` en `JsCallback` respaldados por `napi_create_reference` con un `owner_thread: ThreadId` registrado. Cada `step()` del entrenador entra en un `EnvScope` RAII que vincula el `napi_env` activo al almacenamiento local del hilo, resguarda limpiamente excepciones JS y admite liberación determinista mediante `using trainer = new GrpoTrainer(...)` (`Symbol.dispose`).
4. **C99 / C++20 / UE5 (`crates/synop-ffi/src/rl_trainers.rs`, `cpp/include/synop/rl_trainers.hpp`)**: Expone punteros a función `extern "C"` tipados emparejados con `void* user_data` y un destructor opcional `SynopRlDropFn`. Cada entrada FFI está envuelta en `PanicFirewall` (cero desenrollado sobre la ABI C), y las cabeceras C++20 devuelven `synop::Expected<T>` para que motores compilados con `-fno-exceptions` (como Unreal Engine 5) gestionen errores sin excepciones C++.
5. **C# / Unity IL2CPP (`csharp/src/SynOP/Rl/Rl.cs`, `RlTrainers.cs`)**: Como IL2CPP AOT prohíbe el marshaling JIT en tiempo de ejecución de delegados de instancia con cierres, SynOP asigna un `GCHandle.Alloc(bundle)` pasado como `IntPtr userData` y enruta cada callback nativo a través de métodos `static` decorados con `[UnmanagedFunctionPointer(CallingConvention.Cdecl)]` y `[AOT.MonoPInvokeCallback(typeof(...))]`, liberando el `GCHandle` de manera determinista en el trampolín nativo `Drop`.
6. **Java 23 Panama FFM y Android JNI (`jvm/synop-java`, `jvm/synop-jni/native/synop_jni.c`)**:
   - **Java 23 escritorio/servidor**: Asigna punteros a funciones de llamada ascendente (upcall) nativas mediante `Linker.nativeLinker().upcallStub(...)` dentro de un `Arena.ofShared()` propiedad del entrenador, cerrando el arena solo *después* de que `synop_rl_*_trainer_free` finalice en `AutoCloseable.close()`.
   - **Android JNI (`SyncVecEnv`)**: Almacena en caché el `JavaVM*` y fija el objeto Kotlin/Java `SynopEnvCallback` con `(*env)->NewGlobalRef(env, callback)`, verificando `(*env)->ExceptionCheck(env)` tras cada upcall `onReset`/`onStep` e invocando `DeleteGlobalRef` en `rlSyncVecEnvFree`.

### Ejemplos concretos de callbacks en múltiples lenguajes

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

#### TypeScript (Node-API v9 + gestión explícita de recursos `using`)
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

#### C++20 (`-fno-exceptions` + trampolín `void* user_data`)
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

#### Java 23 Panama FFM (`Arena.ofShared` + `Linker.upcallStub`) y Android JNI (`SyncVecEnv`)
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

## 5. Manual de estabilidad numérica y depuración en RL

El RL falla silenciosamente con mucha más frecuencia que el aprendizaje supervisado: una única log-probabilidad positiva, una razón de importancia sin recortar o un grupo GRPO de varianza cero pueden arruinar una ejecución de 10,000 horas-GPU antes de que la pérdida llegue siquiera a `NaN`. SynOP impone una **defensa de tres capas**:

1. **Entradas tipadas por dominio y `NumericFirewall`**:
   - Valida las log-probabilidades de la política en la frontera con `LogProbF32::try_new(v)` (`v <= 0.0 && v.is_finite()`). Una log-probabilidad positiva señala de inmediato un log-softmax roto o un desbordamiento de precisión.
   - Cada kernel de pérdida ejecuta `ensure_finite_f32`/`ensure_finite_f64` sobre entradas, salidas y escalares de `MetricMap`, y recorta las log-razones de muestreo por importancia a `[-20.0, 20.0]` antes de exponenciar.
2. **Token afín `VerifiedGrads` sin pasada extra**:
   - Antes de avanzar el optimizador, llama a `VerifiedGrads::clip_and_verify(&ctx, &mut grads, max_norm)` (una única pasada fusionada que verifica `NaN`/`Inf` + calcula la norma $L_2$ global + recorta). Solo un testigo activo `VerifiedGrads` puede pasarse a `Optimizer::step_verified`, haciendo irrepresentable en tiempo de compilación la corrupción de parámetros sin verificar.
3. **`DiagnosticsCallback` en tiempo real**:
   - Adjunta `DiagnosticsCallback::new(DiagnosticsCallbackConfig { every_n_steps: 1, spike_z_threshold: 4.5, stop_on_critical: true, ..Default::default() })` a cualquier entrenador de Capa 6. Mantiene un `OnlineWelfordState` de 4.º orden sobre `loss` y `grad_norm`, detecta métricas no finitas al instante y opcionalmente detiene el entrenamiento (`CallbackAction::StopTraining`) antes de corromper tu último checkpoint.

#### Uniendo la red de seguridad de tres capas (Rust)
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

### Modos de fallo comunes en RL y soluciones inmediatas

| Modo de fallo | Métricas reveladoras | Causa raíz | Solución concreta en SynOP |
| :--- | :--- | :--- | :--- |
| **Reward Hacking** | `reward_mean` se dispara mientras la precisión de evaluación colapsa; `approx_kl > 0.2` | La política explota lagunas en la recompensa sustituta o se aleja demasiado del modelo base | Aumenta `kl_beta` (`0.02 -> 0.08`) con `KlEstimator::K3`; combina reglas verificables + RM mediante `CompositeReward`; audita muestras |
| **Explosión de KL** | `kl_loss` crece exponencialmente; `clip_fraction > 0.3`; z-score Welford de `grad_norm` `> 4.5` | Tasa de aprendizaje demasiado alta, rollouts obsoletos (`weight_sync_every` muy grande) o `ppo_epochs` off-policy excesivo | Reduce LR 3×, baja `ppo_epochs` a `1`, sincroniza pesos en cada paso (`weight_sync_every=1`), activa `stop_on_critical=true` |
| **Grupos GRPO de varianza cero** | `grpo/loss ≈ 0`, `grad_norm ≈ 0`, `reward_mean` atascado en `0.0` o `1.0` | Los $K$ rollouts de un grupo obtuvieron idéntica puntuación, produciendo $A_i = 0$ en cada token | Aumenta `group_size` (`4 -> 16`), sube la temperatura de rollout (`0.7 -> 1.0`), implementa muestreo dinámico DAPO para remuestrear grupos degenerados |
| **Colapso de entropía** | `entropy_bonus` cae hacia `0`; las generaciones se vuelven plantillas repetitivas | `clip_high` suprime tokens exploratorios poco probables, o `entropy_coef = 0` con `ppo_epochs` agresivo | Activa DAPO Clip-Higher (`clip_low=0.2, clip_high=0.28`), cambia a `DrGrpo`, añade `entropy_coef=0.01` (PPO/EnvPPO) o `auto_alpha=true` (SAC) |
| **Sesgo de longitud / dificultad** | Las respuestas se inflan hasta `max_tokens` en respuestas incorrectas o se encogen a fragmentos mínimos | El factor $1/\sigma_g$ de GRPO estándar sobrepondera grupos extremos; DPO sin normalizar favorece secuencias más largas o cortas | Cambia `GrpoAdvantageKind::StandardGrpo -> DrGrpo`; activa `length_normalize=true` en `DpoConfig` / `AudioLmDpoConfig` |
| **Retraso del crítico / puntuación falsa** | `ppo/value_loss` sube; `dmd/loss` oscila o produce artefactos borrosos | La cabeza de valor o el crítico de puntuación falsa DMD2 no logra seguir a una política/generador rápido | Aumenta `fake_score_steps_per_gen_step` (`2 -> 4`) y `fake_score_lr` en `DmdConfig`/`SelfForcingConfig`; eleva `vf_coef` en `PpoConfig` |

Para disposiciones detalladas de ABI FFI, gestión de hilos en motores de videojuegos y empaquetado móvil, consulta [08 — Interoperabilidad políglota y motores de videojuegos](08-polyglot-interop-and-engines.md). Para análisis forense profundo por capa de jacobianos, gradientes y normas, continúa con [06 — Suite de diagnóstico profundo](06-deep-diagnostics-suite.md).
