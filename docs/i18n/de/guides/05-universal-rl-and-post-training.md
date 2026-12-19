# 05 — Universelles RL & Post-Training (`synop-framework::rl`)

Schicht 6 (`synop-framework::rl`) vereint **LLM-Post-Training & RLVR, On-Policy- & Distribution-Matching-Destillation, Bild-/Video-Diffusions- & Flow-RL, videonatives autoregressives RL, Multi-Codebook-Audio-LM-RL, klassisches Control-/Robotik-RL sowie modellbasiertes World-Model-RL** in **7 Trainer-Familien und 20 produktiven, callback-gekoppelten Trainern** mit 100 % Parität über alle **6 Sprachen** (Rust, Python, TypeScript, C99/C++20/UE5, C#/Unity IL2CPP sowie Java 23 Panama FFM / Android JNI).

---

## 1. Architekturüberblick: Warum entkoppelte SPI-Callbacks überall funktionieren

Die meisten RL-Frameworks koppeln ihre Loss-Mathematik fest an eine einzelne Modell-Runtime, Rollout-Engine oder einen Simulator. Sobald man von Text-LLMs zu Rectified-Flow-Videomodellen, Multi-Codebook-Sprachcodecs oder einer Unity-/UE5-Physikschleife wechselt, muss man am Ende den gesamten Trainings-Stack neu schreiben.

SynOP trennt Schicht 6 sauber über ein schlankes **Service Provider Interface (`crates/synop-framework/src/rl/spi.rs`)**:

```mermaid
flowchart LR
    subgraph Host["Host-Runtime (Rust / Python / TS / C++ / C# / Java)"]
        RB["RolloutBackend / Env / VecEnv"]
        PB["PolicyBackend / GeneratorBackend / WorldModelBackend"]
        RF["RewardFn / CompositeReward / DifferentiableReward"]
        RP["ReferencePolicy / TeacherPolicy / ScoreCriticBackend"]
        WS["WeightSyncPort"]
    end

    subgraph Core["SynOP Schicht-6-Rust-Kern (NumericFirewall + Loss-Kernel)"]
        ADV["Advantage-Schätzer<br/>GRPO / Dr.GRPO / RLOO / GAE / Lambda-Returns"]
        LOSS["Rein funktionale Loss-Kernel<br/>Clipped Surrogate / DPO-Familie / OPD / DMD2 / sCM / SAC / DDQN"]
        CB["CallbackChain<br/>DiagnosticsCallback / CheckpointPort"]
    end

    RB -->|"RolloutSample / EnvStep"| Core
    RF -->|"RewardOutcome"| ADV
    PB -->|"log_probs / values / latents"| LOSS
    RP -->|"ref_log_probs / teacher / real_score"| LOSS
    LOSS -->|"Verifizierte Grad-Signale"| PB
    PB -->|"snapshot_params"| WS
    Core --> CB
```

Jeder Trainer verantwortet **Orchestrierung, Advantage-Normalisierung, numerische Leitplanken (`NumericFirewall`), KL-/Präferenz-/Destillationsmathematik, Metrikaggregation und Lebenszyklus-Callbacks**, während modellspezifische Vorwärts-/Rückwärtspässe sowie Umgebungs-Schritte an austauschbare Traits delegiert werden:

| SPI-Trait | Zuständigkeit | Typische Produktionsimplementierung |
| :--- | :--- | :--- |
| `PolicyBackend` | `compute_log_probs`, `compute_values`, `apply_step`, `weight_generation`, `snapshot_params` | Natives SynOP-Modell, PyTorch-/FSDP-Brücke, LoRA-Adapter |
| `RolloutBackend` | `generate(prompts, group_size) -> Vec<RolloutSample>` | `synop-serve`, entfernter vLLM-/SGLang-Cluster, Diffusions-/Flow-Sampler |
| `RewardFn` / `CompositeReward` | `score(samples) -> Vec<RewardOutcome>` (gewichtete Komposition + Aufschlüsselungen) | Mathe-/Code-Verifier, neuronale RMs, CLIP/PickScore, ASR-WER, Remote-RPC |
| `ReferencePolicy` / `TeacherPolicy` | Eingefrorene `ref_log_probs` oder `teacher_log_probs` (`CachedRefPolicy` unterstützt) | Basisgewichte, Vorwärtspass ohne LoRA, größerer Teacher-Server |
| `WeightSyncPort` | `sync_weights(generation, params) -> WeightSyncReceipt` | `synop-serve::WeightHotSwapCoordinator`, NCCL-Broadcast, HTTP/gRPC |
| `GeneratorBackend` / `ScoreCriticBackend` | Few-Step-Latent-Generator + eingefrorener Real-Score & Online-Fake-Score-Critic | DiT / UNet / kausales Video-DiT für DMD2, sCM, Self-Forcing |
| `DifferentiableReward` | Liefert skalaren Reward **und** $\nabla_x R(x)$ direkt im Latent-/Pixelraum | Differenzierbare Ästhetik-, PickScore- oder Physik-Reward-Heads (ReFL) |
| `Env` / `VecEnv` / `SyncVecEnv` | `reset` / `step` mit automatischem Reset bei Episodenende/-abbruch | Gymnasium, MuJoCo, IsaacLab, Unity ML-Agents, UE5, Android JNI |
| `ControlActorCritic` / `SacAgentBackend` / `DqnAgentBackend` / `WorldModelBackend` | Spezialisierte Actor-Critic-, Q-Netzwerk- und RSSM-Imaginations-Backends | Kontinuierliche/diskrete Robotik-Policies & latente Weltmodelle |

Da jeder Loss-Kernel auf verifizierten `f32`/`f64`-Log-Wahrscheinlichkeiten, Latents und skalaren Signalen arbeitet, **läuft exakt dieselbe numerische Rust-Engine identisch — unabhängig davon, ob Ihre Policy in PyTorch, C++20/UE5, Unity IL2CPP, Node.js oder Java 23 lebt**.

---

## 2. Vollständiger Durchgang: Alle 7 Familien & alle 20 Live-Trainer

Jeder Trainer umschließt eine gemeinsame `TrainConfig` (`learning_rate`, `max_grad_norm`, `weight_sync_every`, `seed`) und sendet `TrainEvent::StepEnd` an seine `CallbackChain`.

### Schnellübersicht (Alle 20 Trainer)

| # | Familie | Trainer | Config-Struct | Primäres Metrik-Präfix |
| :-: | :--- | :--- | :--- | :--- |
| 1 | LLM / RLVR | `GrpoTrainer` | `GrpoConfig` | `grpo/*` (`loss`, `reward_mean`, `kl`, `clip_fraction`) |
| 2 | LLM / RLVR | `PpoTrainer` | `PpoConfig` | `ppo/*` (`loss`, `policy_loss`, `value_loss`, `approx_kl`) |
| 3 | LLM / RLVR | `DpoTrainer` | `DpoConfig` | `dpo/*`, `orpo/*`, `kto/*` (`loss`, `margin`, `accuracy`) |
| 4 | LLM / RLVR | `SftTrainer` | `SftConfig` | `sft/*` (`loss`, `perplexity`) |
| 5 | LLM / RLVR | `RewardTrainer` | `RewardConfig` | `rm/*` (`loss`, `accuracy`, `margin`) |
| 6 | Destillation | `OpdTrainer` | `OpdConfig` | `opd/*` (`loss`, `distill_loss`, `mean_log_ratio`) |
| 7 | Destillation | `DmdTrainer` | `DmdConfig` | `dmd/*` (`loss`, `fake_score_loss`, `gan_loss`) |
| 8 | Destillation | `ScmTrainer` | `ScmConfig` | `scm/*` (`loss`, `warmup_scale`) |
| 9 | Diffusion / Flow | `FlowGrpoTrainer` | `FlowGrpoConfig` | `flow_grpo/*` (`loss`, `reward_mean`, `kl`, `clip_fraction`) |
| 10 | Diffusion / Flow | `DiffusionDpoTrainer` | `DiffusionDpoConfig` | `diffusion_dpo/*` (`loss`, `margin`, `accuracy`) |
| 11 | Diffusion / Flow | `ReflTrainer` | `ReflConfig` | `refl/*` (`loss`, `reward_mean`, `anchor_loss`) |
| 12 | Video-Native | `VideoGrpoTrainer` | `VideoGrpoConfig` | `video_grpo/*` (`loss`, `reward_mean`, `temporal_penalty`) |
| 13 | Video-Native | `SelfForcingVideoTrainer` | `SelfForcingConfig` | `self_forcing/*` (`loss`, `fake_score_loss`, `continuity_loss`) |
| 14 | Audio-LM | `AudioLmGrpoTrainer` | `AudioLmGrpoConfig` | `audio_grpo/*` (`loss`, `reward_mean`, `alignment_penalty`) |
| 15 | Audio-LM | `AudioLmDpoTrainer` | `AudioLmDpoConfig` | `audio_dpo/*` (`loss`, `margin`, `accuracy`) |
| 16 | Audio-LM | `AudioLmOpdTrainer` | `AudioLmOpdConfig` | `audio_opd/*` (`loss`, `distill_loss`, `acoustic_anchor_kl`) |
| 17 | Control / Robotik | `EnvPpoTrainer` | `EnvPpoConfig` | `env_ppo/*` (`loss`, `policy_loss`, `value_loss`, `entropy`) |
| 18 | Control / Robotik | `SacTrainer` | `SacConfig` | `sac/*` (`critic_loss`, `actor_loss`, `alpha`, `alpha_loss`) |
| 19 | Control / Robotik | `DqnTrainer` | `DqnConfig` | `dqn/*` (`loss`, `epsilon`, `mean_q`) |
| 20 | World Model | `DreamerTrainer` | `DreamerConfig` | `dreamer/*` (`total_loss`, `world_model_loss`, `dynamics_kl`, `actor_loss`, `critic_loss`) |

### Familie A — LLM- & multimodales Post-Training / RLVR (`rl::trainers::llm` — 5 Trainer)

#### 1. `GrpoTrainer` — GRPO, Dr.GRPO, DAPO & RLOO
Gruppenrelatives RL mit verifizierbaren Rewards verzichtet auf das speicherintensive Critic-Netzwerk, indem es $K = \text{group\_size}$ Rollouts $\{y_1, \dots, y_K\}$ pro Prompt $x$ bewertet und gruppeninterne Advantages über `GrpoAdvantageKind` berechnet:

- **`StandardGrpo` (Standard)**: $A_i = \frac{r_i - \mu_g}{\sigma_g + \epsilon}$ mit $\epsilon = 10^{-6}$. Normalisiert die Reward-Skala pro Prompt und macht das Training invariant gegenüber der Reward-Größenordnung.
- **`DrGrpo`**: $A_i = r_i - \mu_g$ (`GrpoGroupNormalizer::dr_grpo()`). Entfernt den $1/\sigma_g$-Schwierigkeitsbias, der extrem leichte/schwere Ausreißer-Prompts übergewichtet, und unterdrückt Längenbias bei langen Reasoning-Ketten.
- **`Rloo`**: $A_i = r_i - \frac{1}{K - 1}\sum_{j \neq i} r_j = \frac{K}{K - 1}(r_i - \mu_g)$ (`RlooEstimator`). Erwartungstreue Leave-One-Out-REINFORCE-Baseline mit geringerer Varianz als Einzel-Sample-Baselines.
- **DAPO-Rezept**: Konfigurieren Sie asymmetrisches **Clip-Higher** (`clip_low = 0.2`, `clip_high = 0.28`), deaktivieren oder senken Sie KL (`kl_beta = 0.0`) und filtern Sie Gruppen mit Varianz null ($\sigma_g \approx 0$) in Ihrem `RolloutBackend` (Dynamic Sampling), damit seltene explorative Tokens wachsen können, ohne vorzeitig abgeschnitten zu werden.

Das tokenweise geclippte Surrogat mit Schulman-KL (`KlEstimator::K1`, `K2` oder nicht-negatives varianzarmes `K3` $= e^{\log\pi_{\text{ref}} - \log\pi_\theta} - (\log\pi_{\text{ref}} - \log\pi_\theta) - 1$) lautet:

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{N}\sum_{t=1}^{N} \min\!\left(\rho_t A_t,\; \mathrm{clip}(\rho_t, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}) A_t\right) + \beta_{\text{KL}}\, \widehat{D}_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$$

mit $\rho_t = \exp(\mathrm{clamp}(\log\pi_\theta(a_t) - \log\pi_{\text{old}}(a_t), -20, 20))$.

- **Standardwerte (`GrpoConfig`)**: `group_size=4`, `ppo_epochs=1`, `clip_low=0.2`, `clip_high=0.2`, `kl_beta=0.04`, `kl_estimator=KlEstimator::K3`, `advantage_kind=StandardGrpo`.
- **Tuning-Tipps**: Beginnen Sie mit `group_size=8..16` für verifizierbare Mathe-/Code-Aufgaben; wechseln Sie zu `DrGrpo` + `clip_high=0.28` + `kl_beta=0.0..0.01`, falls Reasoning-Traces in der Länge kollabieren oder früh stagnieren.

#### 2. `PpoTrainer` — Token-Level Actor-Critic PPO mit GAE
Nutzt einen gelernten Value-Head (`PolicyBackend::compute_values`) und `GaeEstimator` ($\delta_t = r_t + \gamma V(s_{t+1})(1 - d_t) - V(s_t)$, $A_t^{\text{GAE}} = \sum_{l \ge 0}(\gamma\lambda)^l \delta_{t+l}$) für dichte tokenweise Kreditzuweisung.

- **Standardwerte (`PpoConfig`)**: `ppo_epochs=2`, `gamma=1.0`, `gae_lambda=0.95`, `clip_range=0.2`, `vf_coef=0.5`, `entropy_coef=0.01`, `kl_coef=0.05`, `kl_estimator=K3`.
- **Tuning-Tipps**: Nutzen Sie `gamma=1.0` für episodische LLM-Antworten; wärmen Sie den Critic (`vf_coef=0.5..1.0`) 10–20 Schritte auf, bevor Sie die Policy-Lernrate erhöhen, falls die Reward-Skala stark springt.

#### 3. `DpoTrainer` — Einheitliche Präferenzoptimierung (DPO, IPO, cDPO, SimPO, KTO, ORPO)
Ein einziger Trainer steuert sechs Präferenz-Zielfunktionen über `PreferenceAlgorithm` und `DpoLossKind`:

| Algorithmus | Config-Variante | Mathematische Zielfunktion | Referenzmodell? |
| :--- | :--- | :--- | :--- |
| **DPO** | `PreferenceAlgorithm::Dpo(DpoLossKind::Sigmoid)` | $-\log \sigma(\beta (\Delta_\theta - \Delta_{\text{ref}}))$ mit $\Delta = \log\pi(y^+) - \log\pi(y^-)$ | Ja |
| **IPO** | `PreferenceAlgorithm::Dpo(DpoLossKind::Ipo)` | $\big((\Delta_\theta - \Delta_{\text{ref}}) - \frac{1}{2\beta}\big)^2$ (verhindert Overfitting deterministischer Paare) | Ja |
| **cDPO** | `PreferenceAlgorithm::Dpo(DpoLossKind::Cdpo { label_smoothing })` | $(1-\varepsilon)(-\log\sigma(\beta h)) + \varepsilon(-\log\sigma(-\beta h))$ (verrauschte Labels) | Ja |
| **SimPO** | `PreferenceAlgorithm::Dpo(DpoLossKind::SimPo { gamma })` | $-\log\sigma\big(\beta(\frac{1}{|y^+|}\log\pi(y^+) - \frac{1}{|y^-|}\log\pi(y^-)) - \gamma\big)$ | **Nein** |
| **KTO** | `PreferenceAlgorithm::Kto { desirable_weight, undesirable_weight }` | Kahneman-Tversky-Prospect-Theory-Loss auf **ungepaartem** binärem Feedback (`step_kto`) | Ja |
| **ORPO** | `PreferenceAlgorithm::Orpo { lambda }` | $\mathcal{L}_{\text{SFT}}(y^+) - \lambda \log\sigma\big(\log\frac{\text{odds}_\theta(y^+)}{\text{odds}_\theta(y^-)}\big)$ | **Nein** |

- **Standardwerte (`DpoConfig`)**: `beta=0.1`, `algorithm=Dpo(Sigmoid)`, `length_normalize=false` (für SimPO & ORPO `length_normalize=true` setzen).
- **Tuning-Tipps**: Bevorzugen Sie `IPO` oder `cDPO(0.1)` bei verrauschten menschlichen Präferenzlabels; nutzen Sie `SimPO` (`beta=2.0..2.5`, `gamma=0.5..1.5`, `length_normalize=true`), wenn der GPU-Speicher kein Referenzmodell fasst.

#### 4. `SftTrainer` & 5. `RewardTrainer`
- **`SftTrainer`**: Prompt-maskierte Kreuzentropie (`sft_masked_ce_loss`), bei der `loss_mask=false` Prompt-Gradienten ausnullt (`SftConfig { completion_only: true }`). Protokolliert `sft/loss` und `sft/perplexity`.
- **`RewardTrainer`**: Paarweiser Bradley-Terry-Margin-Ranking-Loss (`bradley_terry_reward_loss`), $\mathcal{L}_{\text{RM}} = -\log\sigma(r(y^+) - r(y^-) - m)$ mit `RewardConfig { margin: 0.0 }`. Protokolliert `rm/loss` und `rm/accuracy`.

---

### Familie B — On-Policy- & Distribution-Matching-Destillation (`rl::trainers::distill` — 3 Trainer)

#### 6. `OpdTrainer` — On-Policy-Destillation (OPD / GKD / Hybrid OPD+RLVR)
Klassische Offline-Destillation leidet unter einer Verteilungsabweichung zwischen Training und Inferenz (Exposure Bias). `OpdTrainer` erzeugt Rollouts **aus dem Schüler**, bewertet exakt diese Trajektorien mit einer eingefrorenen `TeacherPolicy` und minimiert die tokenweise Divergenz (`OpdDivergenceKind`) allein über skalare gesampelte Log-Probs (keine vollständigen Vokabular-Logits über RPC):

- **`ReverseKl` (Standard)**: Modensuchender K3-Schätzer $e^{\ell_t - \ell_s} - (\ell_t - \ell_s) - 1$, ideal wenn der Schüler geringere Kapazität als der Lehrer besitzt.
- **`ForwardKl`**: Modenabdeckendes Importance-gewichtetes Surrogat $\frac{1}{2} w_{\text{is}}(\ell_s - \ell_t)^2$ mit $w_{\text{is}} = \mathrm{clamp}(e^{\ell_t - \ell_s}, 0.1, 10)$.
- **`GeneralizedJsd { beta }`**: Symmetrische Mischdivergenz $D_{\text{JSD}_\beta}(\pi_t \,\|\, \pi_s)$ zwischen modenabdeckend und modensuchend.
- **`SkewKl { alpha }`**: Verschobene Reverse-KL gegen die Mischung $\alpha \pi_s + (1-\alpha)\pi_t$ für stabile Gradienten bei $\pi_t \ll \pi_s$.
- **Hybrid OPD + RLVR**: Binden Sie `with_reward_fn` ein und setzen Sie `rl_weight > 0.0`, um tokenweise hybride Advantages $A_t = w_{\text{rl}} A_{\text{RL}} + w_{\text{opd}}(\ell_t - \ell_s)$ in einem geclippten PPO-Surrogat zu bilden!
- **Standardwerte (`OpdConfig`)**: `group_size=2`, `divergence=ReverseKl`, `distill_weight=1.0`, `rl_weight=0.0`, `clip_range=0.2`.

#### 7. `DmdTrainer` — Distribution Matching Distillation (DMD / DMD2)
Destilliert mehrstufige Diffusions- oder Flow-Lehrer in **1-Schritt- oder 4-Schritt-Generatoren**, indem die erneut verrauschte Schülerverteilung $p_{\text{fake},t}$ an die reale Lehrerverteilung $p_{\text{real},t}$ angeglichen wird:

$$\nabla_\theta \mathcal{L}_{\text{DMD}} = \mathbb{E}_{z, t}\!\left[\frac{s_{\text{fake}}(x_t, t) - s_{\text{real}}(x_t, t)}{\mathrm{mean}(|x_{\text{fake}} - s_{\text{real}}|)}\, \frac{\partial x_{\text{fake}}}{\partial \theta}\right]$$

`DmdTrainer` fährt eine **Zwei-Zeitskalen-Schleife**: Er aktualisiert das Online-`ScoreCriticBackend` (Fake-Score-Netzwerk) `fake_score_steps_per_gen_step`-mal pro Generator-Update und verhindert so Critic-Nachlauf.
- **Standardwerte (`DmdConfig`)**: `fake_score_lr=1e-4`, `fake_score_steps_per_gen_step=2` (`3..5` für reines DMD2), `normalize_dmd_grad=true`, `gan_weight=0.0` (`> 0` mit `real_sample` für DMD2-GAN-Diskriminator-Head aktivieren), `regression_anchor_weight=0.0` (mit `ode_anchor` für Original-DMD aktivieren).

#### 8. `ScmTrainer` — Zeitkontinuierliche Konsistenzmodelle (`sCM` / TrigFlow)
Bildet verrauschte Zustände in 1–2 Schritten direkt auf saubere Latents ab — mittels **sphärischer TrigFlow-Interpolation** $x_t = \cos(\theta) x_0 + \sin(\theta)\epsilon$ mit $\theta = \frac{\pi}{2} t$ — und erzwingt Selbstkonsistenz $G_\theta(x_{t_{\text{hi}}}, c, t_{\text{hi}}) \approx \mathrm{sg}(G_\theta(x_{t_{\text{lo}}}, c, t_{\text{lo}}))$ (sowie exakte Randbedingung $x_0$ bei $t_{\text{lo}} \le 10^{-4}$) unter einem Pseudo-Huber-Loss $\sqrt{\|\Delta\|_2^2 + c^2} - c$, skaliert über lineares Tangenten-Warmup.
- **Standardwerte (`ScmConfig`)**: `huber_c=0.05`, `tangent_warmup_steps=10`.

---

### Familie C — Bild- & Video-Diffusions- / Flow-RL (`rl::trainers::diffusion` — 3 Trainer)

#### 9. `FlowGrpoTrainer` — Flow-GRPO, DDPO & DanceGRPO
Behandelt Reverse-SDE-/ODE-Denoising-Trajektorien als MDP über 5D-`[B, T, C, H, W]`-Latent-Tensoren (`T == 1` Bild, `T > 1` Video). Jeder Denoising-Übergang $x_{t_k} \to x_{t_{k-1}}$ liefert eine analytische Gaußsche SDE-Log-Wahrscheinlichkeit $\log p_\theta(x_{t_{k-1}} \mid x_{t_k}, c)$, trainiert mit gruppenrelativen Advantages (`StandardGrpo`, `DrGrpo` oder `Rloo`) sowie schrittweisem geclipptem Surrogat + K3-KL (`ddpo_flow_grpo_loss`).
- **Standardwerte (`FlowGrpoConfig`)**: `group_size=4`, `ppo_epochs=1`, `clip_low=0.1`, `clip_high=0.1`, `kl_beta=0.02`, `kl_estimator=K3`, `video_early_step_boost=1.0` (bei Videotrajektorien auf `1.2..1.5` anheben, um frühe Denoising-Schritte stärker zu gewichten, in denen globale Bewegung entsteht).

#### 10. `DiffusionDpoTrainer` — Diffusion-DPO / Flow-DPO
Optimiert gepaarte Gewinner-/Verlierer-Generierungen direkt über die Denoising-MSE-/Geschwindigkeitsfehler-Marge relativ zu einem eingefrorenen Referenzmodell: $\mathcal{L} = -\log\sigma\big(-\beta [(\|e_\theta^+\|^2 - \|e_{\text{ref}}^+\|^2) - (\|e_\theta^-\|^2 - \|e_{\text{ref}}^-\|^2)]\big)$.
- **Standardwerte (`DiffusionDpoConfig`)**: `beta=100.0` (`500..5000` für rohes Pixel-/Latent-Diffusions-MSE; `1.0..10.0` für einheitsnormierte Rectified-Flow-Geschwindigkeitsziele).

#### 11. `ReflTrainer` — ReFL & DRaFT-K Differenzierbare Reward-Backpropagation
Ist Ihr Reward-Modell differenzierbar (z. B. PickScore, HPSv2, differenzierbare Physik), überspringt `ReflTrainer` varianzreiche Policy-Gradient-Schätzer und propagiert $-\text{reward\_scale} \cdot \nabla_x R(x_0)$ direkt durch die letzten `trunc_backprop_steps` Denoising-Schritte (`DRaFT-K`) zurück, stabilisiert durch einen Anker-MSE-Term (`anchor_weight`) gegen vorab trainierte Geschwindigkeitsvorhersagen.
- **Standardwerte (`ReflConfig`)**: `reward_scale=1.0`, `anchor_weight=0.1`, `trunc_backprop_steps=1`.

---

### Familie D — Videonatives RL & autoregressive Videodestillation (`rl::trainers::video` — 2 Trainer)

#### 12. `VideoGrpoTrainer` — Raumzeitliches kausales Chunk-GRPO
Erweitert gruppenrelatives RL auf kausale Videogeneratoren mit langem Horizont, indem externe Ästhetik-/Alignment-Rewards mit integrierter physikalischer Zeitregularisierung (`video_temporal_consistency_loss`) kombiniert werden:

$$r_{\text{eff}} = r_{\text{raw}} - w_{\text{smooth}} \frac{1}{T-1}\sum_t \|f_{t+1} - f_t\|_2^2 - w_{\text{flicker}} \frac{1}{T-2}\sum_t \|f_{t+2} - 2 f_{t+1} + f_t\|_2^2$$

und Gradienten früher kausaler Chunks mit `early_chunk_weight` multipliziert werden, sodass Szenenlayout und globale Trajektorie zuerst einrasten.
- **Standardwerte (`VideoGrpoConfig`)**: `group_size=4`, `ppo_epochs=1`, `clip_low=0.1`, `clip_high=0.1`, `kl_beta=0.02`, `temporal_smoothness_penalty=0.1`, `flicker_penalty=0.2`, `early_chunk_weight=1.25`.

#### 13. `SelfForcingVideoTrainer` — CausVid / Self-Forcing-Destillation
Eliminiert Teacher-Forcing-Exposure-Bias in streamenden autoregressiven Videomodellen: Chunk $k$ wird **konditioniert auf die eigenen KV-gecachten zuvor generierten Chunks des Schülers** entrauscht (nicht auf Ground-Truth-Frames!), mit unabhängigen Diffusion-Forcing-Zeitschritten pro Chunk (`SelfForcingVideoItem`), DMD2-Score-Matching gegen den eingefrorenen bidirektionalen Lehrer, Übergangsnaht-Regularisierung zwischen Chunks (`boundary_continuity_weight`) und optionaler Gradientenhorizont-Verkürzung (`grad_horizon_chunks`) für minutenlange Videos.
- **Standardwerte (`SelfForcingConfig`)**: `fake_score_lr=1e-4`, `fake_score_steps_per_gen_step=2`, `normalize_dmd_grad=true`, `boundary_continuity_weight=0.1`, `grad_horizon_chunks=None`.

---

### Familie E — Audio-Sprachmodell / Speech-Codec-LM-RL (`rl::trainers::audio_lm` — 3 Trainer)

Vollduplex-Speech-to-Speech- / Codec-LMs erzeugen einen verschachtelten **Text-Transkriptkanal** plus **$Q$ hierarchische Residual-Vector-Quantization-(RVQ)-Akustik-Codebücher** (grobe semantische Tokens in Codebuch 0 → feines Timbre/Prosodie in den Codebüchern $1 \dots Q-1$).

#### 14. `AudioLmGrpoTrainer` — Multi-Codebook-RVQ-GRPO
Berechnet codebuchgewichtete geclippte Policy-Gradienten (`rvq_multi_codebook_grpo_loss`) mit verifizierbaren Sprach-Rewards (ASR-WER, Sprecher-Kosinusähnlichkeit, MOS) sowie einer Duplex-Sprechraten-Ausrichtungsstrafe (`audio_text_alignment_loss`), die Akustik-Frames pro Text-Token bestraft, sobald sie außerhalb von `[min_frames_per_tok, max_frames_per_tok]` driften.
- **Standardwerte (`AudioLmGrpoConfig`)**: `group_size=4`, `clip_low=0.2`, `clip_high=0.2`, `kl_beta=0.04`, `text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `alignment_penalty_weight=0.05`, `min_frames_per_tok=1.0`, `max_frames_per_tok=8.0`.

#### 15. `AudioLmDpoTrainer` — Multi-Codebook-RVQ-DPO
Wendet `DpoLossKind` (`Sigmoid`, `Ipo`, `Cdpo`, `SimPo`) über hierarchische Text- + RVQ-Codebuch-Log-Probs an — mit standardmäßig aktivierter Längennormalisierung, damit längere Äußerungen die Präferenzmargen nicht verzerren.
- **Standardwerte (`AudioLmDpoConfig`)**: `beta=0.1`, `loss_kind=Sigmoid`, `text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `length_normalize=true`.

#### 16. `AudioLmOpdTrainer` — Speech-to-Speech- & Cross-Modal-Audio-OPD
Unterstützt zwei `AudioLmOpdMode`-Einstellungen:
- **`SpeechToSpeech` (Standard)**: Vollständiger Audio-LM-Lehrer liefert Text- + RVQ-Log-Probs.
- **`TextTeacherToAudioStudent`**: Cross-modale Destillation! Ein starker **reiner Text-LLM-Lehrer** überwacht den Transkriptkanal des Schülers, während eine eingefrorene akustische `ReferencePolicy` die RVQ-Codebücher des Schülers verankert (`acoustic_anchor_weight=0.2`), sodass die Stimmqualität niemals nachlässt, während das Reasoning besser wird.
- **Standardwerte (`AudioLmOpdConfig`)**: `group_size=2`, `mode=SpeechToSpeech`, `divergence=ReverseKl`, `text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `acoustic_anchor_weight=0.2`.

---

### Familie F — Klassische Regelung & Robotik-RL (`rl::trainers::control` — 3 Trainer)

#### 17. `EnvPpoTrainer` — Vektorisiertes On-Policy-Control-PPO
Schreitet eine `SyncVecEnv` über `rollout_steps` auf `num_envs` parallelen Instanzen mit automatischem Episoden-Reset ab, berechnet GAE($\gamma, \lambda$) und führt `ppo_epochs` geclippte Policy- + Value- + Entropie-Updates über `ControlActorCritic` aus.
- **Standardwerte (`EnvPpoConfig`)**: `rollout_steps=32`, `ppo_epochs=4`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, `vf_coef=0.5`, `entropy_coef=0.01`.

#### 18. `SacTrainer` — Soft Actor-Critic (kontinuierliche Regelung)
Off-Policy-Maximum-Entropy-RL mit Zwillings-Q-Critics ($y = r + \gamma(1-d)(\min(Q'_1, Q'_2) - \alpha \log\pi(a'|s'))$), weichen Polyak-Target-Updates ($\theta' \leftarrow \tau\theta + (1-\tau)\theta'$), gleichverteiltem oder Prioritized Experience Replay (`ReplayBuffer`) sowie automatischer Entropietemperatur-Anpassung durch Minimierung von $J(\alpha) = \mathbb{E}[-\alpha(\log\pi(a|s) + \mathcal{H}_{\text{target}})]$.
- **Standardwerte (`SacConfig`)**: `gamma=0.99`, `tau=0.005`, `batch_size=32`, `learning_starts=32`, `initial_alpha=0.2`, `auto_alpha=true`, `target_entropy=-1.0` (Faustregel: $-\dim(\mathcal{A})$), `alpha_lr=3e-4`.

#### 19. `DqnTrainer` — Double-DQN (diskrete Regelung)
Entkoppelt Aktionsauswahl ($a^* = \arg\max_a Q_\theta(s', a)$) von der Wertbewertung ($Q_{\theta'}(s', a^*)$), um Q-Wert-Überschätzung zu eliminieren, und optimiert den Huber-Loss (`double_dqn_huber_loss`) mit linearem $\epsilon$-Greedy-Annealing sowie periodischem oder Polyak-Target-Sync.
- **Standardwerte (`DqnConfig`)**: `gamma=0.99`, `batch_size=32`, `learning_starts=32`, `target_update_every=10`, `target_tau=1.0`, `huber_delta=1.0`, `eps_start=1.0`, `eps_end=0.05`, `eps_decay_steps=500`.

---

### Familie G — Modellbasiertes World-Model-RL (`rl::trainers::world` — 1 Trainer)

#### 20. `DreamerTrainer` — DreamerV3 / Dyna Latente Imagination
Lernt ein kompaktes latentes Dynamik-Weltmodell (RSSM) aus realen `Env`-Übergängen (`world_dynamics_kl_loss` mit Free-Bits $\max(b_{\text{free}}, D_{\text{KL}}(q \,\|\, p))$ plus Rekonstruktions-, Reward- und Continue-Heads) und trainiert anschließend einen Actor-Critic **rein innerhalb imaginierter latenter Rollouts** der Länge `imagination_horizon` mittels `dreamer_lambda_returns`:

$$R_t^\lambda = r_t + \gamma c_t \Big((1-\lambda) V_{t+1} + \lambda R_{t+1}^\lambda\Big)$$

Kombinieren Sie dies mit SynOPs eingebauten skaleninvarianten Two-Hot-Value-Heads `symlog(x) = \mathrm{sign}(x)\ln(|x| + 1)` und `symexp(x) = \mathrm{sign}(x)(\exp(|x|) - 1)`, sodass ein einziges Hyperparameter-Preset über Rewards von $10^{-3}$ bis $10^{6}$ hinweg funktioniert.
- **Standardwerte (`DreamerConfig`)**: `world_model_lr=3e-4`, `batch_size=16`, `learning_starts=16`, `imagination_horizon=8`, `gamma=0.99`, `lambda=0.95`.

---

## 3. Entscheidungsmatrix: Welchen Trainer sollte ich wählen?

| Szenario / Modalität | Empfohlener Trainer | Hauptgrund & erste Stellschrauben |
| :--- | :--- | :--- |
| LLM-Mathe / Code / Tool-Use mit verifizierbaren Pass/Fail-Rewards | `GrpoTrainer` (`DrGrpo` + Clip-Higher) | Critic-frei, speichereffizient; `group_size=8..16`, `clip_high=0.28`, `kl_beta=0.0..0.01` setzen |
| LLM-RLHF mit gelerntem neuronalen Reward-Modell & dichtem Credit | `PpoTrainer` | Value-Head + GAE senken Varianz bei kontinuierlichen RM-Scores; `gamma=1.0`, `kl_coef=0.05` |
| Offline-Präferenzpaare von Menschen (viel vs. wenig Speicher) | `DpoTrainer` (`IPO` / `SimPO`) | `IPO` widersteht Overfitting bei verrauschten Paaren; `SimPO` (`length_normalize=true`) spart das Referenzmodell |
| Ungepaarte Daumen-hoch-/Daumen-runter-Produktionslogs | `DpoTrainer` (`Kto`, `step_kto`) | Benötigt keine gepaarten `(chosen, rejected)`-Antworten zum selben Prompt |
| Destillation eines 70B-Reasoning-Lehrers in einen 7B-Schüler | `OpdTrainer` (`ReverseKl` oder `JSD`) | On-Policy-Schüler-Rollouts vermeiden Exposure Bias; `rl_weight > 0` für hybrides OPD+RLVR |
| Kompression eines 50-Schritt-DiT-/Flow-Modells auf 1–4 Schritte | `DmdTrainer` oder `ScmTrainer` | `DmdTrainer` (DMD2) liefert höchste 1–4-Schritt-Schärfe; `ScmTrainer` braucht keinen Fake-Score-Critic |
| Ausrichtung eines Bild-/Video-Flow-Modells auf nicht-differenzierbare Rewards | `FlowGrpoTrainer` / `VideoGrpoTrainer` | Gruppen-SDE-Log-Prob-RL; `VideoGrpoTrainer` nutzen, wenn Flimmern/zeitliche Glätte zählen |
| Ausrichtung von Diffusion mit differenzierbarem Ästhetik-/Physik-Reward | `ReflTrainer` | Direkte $\nabla_x R(x)$-Backprop konvergiert 5–10× schneller als Policy Gradient (`trunc_backprop_steps=1..4`) |
| Streamende kausale Echtzeit-Videogenerierung ohne Drift | `SelfForcingVideoTrainer` | Schüler trainiert auf eigenen KV-gecachten Chunks; `grad_horizon_chunks` für lange Videos setzen |
| Speech-Codec-LM mit WER-/Sprecher-Rewards oder Text-LLM-Destillation | `AudioLmGrpoTrainer` / `AudioLmOpdTrainer` | Bewahrt akustische RVQ-Treue über `codebook_weights` & `TextTeacherToAudioStudent` |
| Schnelle parallele Physiksimulation (Gymnasium, IsaacLab, Unity, UE5) | `EnvPpoTrainer` (On-Policy) / `SacTrainer` (sample-effizient) | `EnvPpoTrainer` skaliert auf 1000+ Envs; `SacTrainer` gewinnt bei teurer kontinuierlicher Robotik |
| Reale / langsam simulierte Robotik mit maximaler Sample-Effizienz | `DreamerTrainer` | Lernt latentes Weltmodell und trainiert Actor-Critic in Imagination (`imagination_horizon=8..15`) |

---

## 4. Architektur der Live-Polyglot-Callback-Brücke (Alle 6 Sprachen)

Alle 20 Trainer führen **echte Rust-Trainingsschritte** aus, gesteuert durch Callbacks in der Host-Sprache. Jede Brücke erzwingt strikte Speichersicherheit, Lebensdauer-Pinning und grenzüberschreitende Fehlerübersetzung:

1. **Rust (Nativ)**: Zero-Overhead-`Arc<dyn Trait>` (`Send + Sync`). Die Traits leben direkt in `synop-framework::rl::spi`.
2. **Python (`PyO3` — `src/python/rl_trainers.rs`)**: Speichert Host-Callables als `Py<PyAny>` in Rust-SPI-Adaptern. Jeder Callback-Aufruf erwirbt den GIL via `Python::with_gil`, ruft die Python-Methode/Lambda auf, validiert Ausgabe-Shapes und übersetzt jedes `PyErr` (`ValueError`, `TypeError`, `RuntimeError`) in `FrameworkError::ExternalServiceError` sowie bei Rückkehr zurück in die ursprüngliche Python-Exception-Klasse.
3. **TypeScript (Node-API v9 — `crates/synop-node/src/rl_trainers.rs`)**: Kapselt `JsFunction`-Handles in `JsCallback` auf Basis von `napi_create_reference` mit vermerktem `owner_thread: ThreadId`. Jeder `step()`-Aufruf betritt einen RAII-`EnvScope`, bindet die aktive `napi_env` an Thread-Local-Storage, fängt JS-Exceptions sauber ab und unterstützt deterministische Ressourcenfreigabe via `using trainer = new GrpoTrainer(...)` (`Symbol.dispose`).
4. **C99 / C++20 / UE5 (`crates/synop-ffi/src/rl_trainers.rs`, `cpp/include/synop/rl_trainers.hpp`)**: Stellt typisierte `extern "C"`-Funktionszeiger gepaart mit `void* user_data` und einem optionalen `SynopRlDropFn`-Destruktor bereit. Jeder FFI-Einstieg liegt in der `PanicFirewall` (kein Unwinding über C-ABI), und die C++20-Header liefern `synop::Expected<T>`, sodass mit `-fno-exceptions` kompilierte Engines (wie Unreal Engine 5) Fehler ohne C++-Exceptions behandeln.
5. **C# / Unity IL2CPP (`csharp/src/SynOP/Rl/Rl.cs`, `RlTrainers.cs`)**: Da IL2CPP AOT Laufzeit-JIT-Delegate-Marshaling für Instanz-Closures verbietet, allokiert SynOP ein `GCHandle.Alloc(bundle)`, übergibt es als `IntPtr userData` und leitet jeden nativen Callback über `static`-Methoden mit `[UnmanagedFunctionPointer(CallingConvention.Cdecl)]` und `[AOT.MonoPInvokeCallback(typeof(...))]` weiter; das `GCHandle` wird im nativen `Drop`-Trampolin deterministisch freigegeben.
6. **Java 23 Panama FFM & Android JNI (`jvm/synop-java`, `jvm/synop-jni/native/synop_jni.c`)**:
   - **Desktop/Server Java 23**: Allokiert native Upcall-Funktionszeiger über `Linker.nativeLinker().upcallStub(...)` innerhalb einer trainer-eigenen `Arena.ofShared()` und schließt diese Arena erst *nachdem* `synop_rl_*_trainer_free` in `AutoCloseable.close()` abgeschlossen wurde.
   - **Android JNI (`SyncVecEnv`)**: Cacht `JavaVM*` und pinnt das Kotlin-/Java-`SynopEnvCallback`-Objekt mit `(*env)->NewGlobalRef(env, callback)`, prüft nach jedem `onReset`/`onStep`-Upcall `(*env)->ExceptionCheck(env)` und ruft bei `rlSyncVecEnvFree` `DeleteGlobalRef` auf.

### Konkrete mehrsprachige Callback-Beispiele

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

#### TypeScript (Node-API v9 + `using` Explizites Ressourcenmanagement)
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

#### C++20 (`-fno-exceptions` + `void* user_data`-Trampolin)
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

## 5. Playbook für numerische Stabilität & Debugging im RL

RL versagt weit häufiger stillschweigend als überwachtes Lernen: Eine einzige positive Log-Wahrscheinlichkeit, ein ungeclipptes Importance Ratio oder eine GRPO-Gruppe mit Varianz null kann einen 10.000-GPU-Stunden-Lauf ruinieren, noch bevor der Loss überhaupt `NaN` erreicht. SynOP erzwingt eine **dreischichtige Verteidigung**:

1. **Domänentypisierte Eingaben & `NumericFirewall`**:
   - Validieren Sie Policy-Log-Wahrscheinlichkeiten an der Grenze mit `LogProbF32::try_new(v)` (`v <= 0.0 && v.is_finite()`). Eine positive Log-Prob signalisiert sofort ein defektes Log-Softmax oder einen Präzisionsüberlauf.
   - Jeder Loss-Kernel führt `ensure_finite_f32`/`ensure_finite_f64` auf Eingaben, Ausgaben und `MetricMap`-Skalaren aus und klemmt Importance-Sampling-Log-Ratios vor der Exponentiation auf `[-20.0, 20.0]`.
2. **Affines Zero-Extra-Pass-Token `VerifiedGrads`**:
   - Rufen Sie vor jedem Optimizer-Schritt `VerifiedGrads::clip_and_verify(&ctx, &mut grads, max_norm)` auf (ein einziger fusionierter Pass, der `NaN`/`Inf` prüft + globale $L_2$-Norm berechnet + clippt). Nur ein gültiges `VerifiedGrads`-Token lässt sich an `Optimizer::step_verified` übergeben — ungeprüfte Parameterkorruption ist zur Kompilierzeit nicht darstellbar.
3. **Echtzeit-`DiagnosticsCallback`**:
   - Hängen Sie `DiagnosticsCallback::new(DiagnosticsCallbackConfig { every_n_steps: 1, spike_z_threshold: 4.5, stop_on_critical: true, ..Default::default() })` an jeden Schicht-6-Trainer. Er pflegt einen 4.-Ordnung-`OnlineWelfordState` über `loss` und `grad_norm`, erkennt nicht-endliche Metriken sofort und kann das Training optional stoppen (`CallbackAction::StopTraining`), bevor Ihr jüngster Checkpoint beschädigt wird.

#### Das dreischichtige Sicherheitsnetz zusammengesetzt (Rust)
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

### Häufige RL-Fehlermuster & sofortige Gegenmaßnahmen

| Fehlermuster | Typische Metriken | Ursache | Konkrete Lösung in SynOP |
| :--- | :--- | :--- | :--- |
| **Reward Hacking** | `reward_mean` schießt nach oben, während Eval-Genauigkeit einbricht; `approx_kl > 0.2` | Policy nutzt Lücken im Proxy-Reward aus oder driftet weit vom Basismodell weg | `kl_beta` anheben (`0.02 -> 0.08`) mit `KlEstimator::K3`; verifizierbare Regeln + RM über `CompositeReward` kombinieren; Samples auditieren |
| **KL-Explosion** | `kl_loss` steigt exponentiell; `clip_fraction > 0.3`; `grad_norm`-Welford-z-Score `> 4.5` | Lernrate zu hoch, veraltete Rollouts (`weight_sync_every` zu groß) oder Off-Policy-`ppo_epochs` zu hoch | LR um Faktor 3 senken, `ppo_epochs` auf `1` reduzieren, Gewichte jeden Schritt synchronisieren (`weight_sync_every=1`), `stop_on_critical=true` aktivieren |
| **Zero-Variance-GRPO-Gruppen** | `grpo/loss ≈ 0`, `grad_norm ≈ 0`, `reward_mean` klebt bei `0.0` oder `1.0` | Alle $K$ Rollouts einer Prompt-Gruppe erhielten identische Scores, sodass $A_i = 0$ für jedes Token | `group_size` erhöhen (`4 -> 16`), Rollout-Temperatur anheben (`0.7 -> 1.0`), DAPO Dynamic Sampling zum Neu-Sampeln degenerierter Gruppen implementieren |
| **Entropie-Kollaps** | `entropy_bonus` fällt Richtung `0`; Generierungen werden zu repetitiven Schablonen | `clip_high` unterdrückt explorative Tokens geringer Wahrscheinlichkeit, oder `entropy_coef = 0` bei aggressiven `ppo_epochs` | DAPO Clip-Higher aktivieren (`clip_low=0.2, clip_high=0.28`), auf `DrGrpo` wechseln, `entropy_coef=0.01` (PPO/EnvPPO) oder `auto_alpha=true` (SAC) ergänzen |
| **Längen- / Schwierigkeitsbias** | Antworten blähen sich bei falschen Lösungen auf `max_tokens` auf oder schrumpfen zu knappen Stummeln | Standard-GRPO-$1/\sigma_g$ gewichtet Extremgruppen hoch; unnormalisiertes DPO bevorzugt längere/kürzere Sequenzen | Von `GrpoAdvantageKind::StandardGrpo` auf `DrGrpo` wechseln; `length_normalize=true` in `DpoConfig` / `AudioLmDpoConfig` setzen |
| **Critic- / Fake-Score-Nachlauf** | `ppo/value_loss` klettert; `dmd/loss` oszilliert oder erzeugt unscharfe Artefakte | Value-Head oder DMD2-Fake-Score-Critic können der sich schnell ändernden Policy/Generator nicht folgen | `fake_score_steps_per_gen_step` (`2 -> 4`) und `fake_score_lr` in `DmdConfig`/`SelfForcingConfig` erhöhen; `vf_coef` in `PpoConfig` anheben |

Für detaillierte FFI-ABI-Layouts, Game-Engine-Threading und Mobile-Paketierung siehe [08 — Polyglot-Interop & Game-/Mobile-Engines](08-polyglot-interop-and-engines.md). Für tiefe schichtweise Jacobi-, Gradienten- und Norm-Forensik fahren Sie mit [06 — Deep Diagnostics Suite](06-deep-diagnostics-suite.md) fort.
