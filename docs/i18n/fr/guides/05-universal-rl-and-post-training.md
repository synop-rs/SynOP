# 05 — RL universel et post-entraînement (`synop-framework::rl`)

La couche 6 (`synop-framework::rl`) unifie **le post-entraînement LLM et RLVR, la distillation on-policy et par appariement de distributions, le RL diffusion et flux image/vidéo, le RL autorégressif natif vidéo, le RL Audio-LM multi-dictionnaires, le RL de contrôle/robotique classique et le RL basé sur des modèles du monde** en **7 familles d'entraîneurs et 20 entraîneurs actifs reliés par callbacks** avec une parité de 100 % sur les **6 langages** (Rust, Python, TypeScript, C99/C++20/UE5, C#/Unity IL2CPP et Java 23 Panama FFM / Android JNI).

---

## 1. Vue d'ensemble architecturale : pourquoi des callbacks SPI découplés fonctionnent partout

La plupart des frameworks RL couplent étroitement leurs équations de perte à un unique moteur d'exécution de modèle, moteur de rollout ou simulateur. Dès que vous passez des LLM texte aux modèles vidéo rectified-flow, aux codecs vocaux multi-dictionnaires ou à une boucle physique Unity/UE5, vous finissez par réécrire toute la pile d'entraînement.

SynOP découpe proprement la couche 6 autour d'une **interface fournisseur de services (SPI) étroite (`crates/synop-framework/src/rl/spi.rs`)** :

```mermaid
flowchart LR
    subgraph Host["Runtime hôte (Rust / Python / TS / C++ / C# / Java)"]
        RB["RolloutBackend / Env / VecEnv"]
        PB["PolicyBackend / GeneratorBackend / WorldModelBackend"]
        RF["RewardFn / CompositeReward / DifferentiableReward"]
        RP["ReferencePolicy / TeacherPolicy / ScoreCriticBackend"]
        WS["WeightSyncPort"]
    end

    subgraph Core["Cœur Rust SynOP Couche 6 (NumericFirewall + Noyaux de perte)"]
        ADV["Estimateurs d'avantages<br/>GRPO / Dr.GRPO / RLOO / GAE / Lambda-Returns"]
        LOSS["Noyaux de perte purement fonctionnels<br/>Clipped Surrogate / Famille DPO / OPD / DMD2 / sCM / SAC / DDQN"]
        CB["CallbackChain<br/>DiagnosticsCallback / CheckpointPort"]
    end

    RB -->|"RolloutSample / EnvStep"| Core
    RF -->|"RewardOutcome"| ADV
    PB -->|"log_probs / values / latents"| LOSS
    RP -->|"ref_log_probs / teacher / real_score"| LOSS
    LOSS -->|"Signaux de grad vérifiés"| PB
    PB -->|"snapshot_params"| WS
    Core --> CB
```

Chaque entraîneur détient **l'orchestration, la normalisation des avantages, les garde-fous numériques (`NumericFirewall`), les mathématiques KL/préférence/distillation, l'agrégation de métriques et les callbacks de cycle de vie**, tout en déléguant les passes avant/arrière spécifiques au modèle et le pas d'environnement à des traits enfichables :

| Trait SPI | Responsabilité | Implémentation typique en production |
| :--- | :--- | :--- |
| `PolicyBackend` | `compute_log_probs`, `compute_values`, `apply_step`, `weight_generation`, `snapshot_params` | Modèle natif SynOP, pont PyTorch/FSDP, adaptateur LoRA |
| `RolloutBackend` | `generate(prompts, group_size) -> Vec<RolloutSample>` | `synop-serve`, cluster vLLM/SGLang distant, échantillonneur diffusion/flux |
| `RewardFn` / `CompositeReward` | `score(samples) -> Vec<RewardOutcome>` (composition pondérée + décompositions) | Vérificateurs maths/code, RM neuronaux, CLIP/PickScore, WER ASR, RPC distant |
| `ReferencePolicy` / `TeacherPolicy` | `ref_log_probs` ou `teacher_log_probs` figés (`CachedRefPolicy` pris en charge) | Poids de base, passe avant LoRA désactivé, serveur enseignant plus grand |
| `WeightSyncPort` | `sync_weights(generation, params) -> WeightSyncReceipt` | `synop-serve::WeightHotSwapCoordinator`, diffusion NCCL, HTTP/gRPC |
| `GeneratorBackend` / `ScoreCriticBackend` | Générateur latent en quelques pas + score réel figé et critique de score factice en ligne | DiT / UNet / DiT vidéo causal pour DMD2, sCM, Self-Forcing |
| `DifferentiableReward` | Renvoie la récompense scalaire **et** $\nabla_x R(x)$ directement en espace latent/pixel | Têtes de récompense esthétiques, PickScore ou physiques différentiables (ReFL) |
| `Env` / `VecEnv` / `SyncVecEnv` | `reset` / `step` avec réinitialisation automatique en fin/troncature d'épisode | Gymnasium, MuJoCo, IsaacLab, Unity ML-Agents, UE5, Android JNI |
| `ControlActorCritic` / `SacAgentBackend` / `DqnAgentBackend` / `WorldModelBackend` | Backends spécialisés acteur-critique, réseau Q et imagination RSSM | Politiques robotiques continues/discrètes et modèles du monde latents |

Parce que chaque noyau de perte opère sur des log-probabilités, latents et signaux scalaires `f32`/`f64` vérifiés, **exactement le même moteur numérique Rust s'exécute à l'identique que votre politique réside dans PyTorch, C++20/UE5, Unity IL2CPP, Node.js ou Java 23**.

---

## 2. Visite complète : les 7 familles et les 20 entraîneurs actifs

Chaque entraîneur encapsule une `TrainConfig` partagée (`learning_rate`, `max_grad_norm`, `weight_sync_every`, `seed`) et émet `TrainEvent::StepEnd` vers sa `CallbackChain`.

### Catalogue rapide (les 20 entraîneurs)

| # | Famille | Entraîneur | Structure Config | Préfixe métrique principal |
| :-: | :--- | :--- | :--- | :--- |
| 1 | LLM / RLVR | `GrpoTrainer` | `GrpoConfig` | `grpo/*` (`loss`, `reward_mean`, `kl`, `clip_fraction`) |
| 2 | LLM / RLVR | `PpoTrainer` | `PpoConfig` | `ppo/*` (`loss`, `policy_loss`, `value_loss`, `approx_kl`) |
| 3 | LLM / RLVR | `DpoTrainer` | `DpoConfig` | `dpo/*`, `orpo/*`, `kto/*` (`loss`, `margin`, `accuracy`) |
| 4 | LLM / RLVR | `SftTrainer` | `SftConfig` | `sft/*` (`loss`, `perplexity`) |
| 5 | LLM / RLVR | `RewardTrainer` | `RewardConfig` | `rm/*` (`loss`, `accuracy`, `margin`) |
| 6 | Distillation | `OpdTrainer` | `OpdConfig` | `opd/*` (`loss`, `distill_loss`, `mean_log_ratio`) |
| 7 | Distillation | `DmdTrainer` | `DmdConfig` | `dmd/*` (`loss`, `fake_score_loss`, `gan_loss`) |
| 8 | Distillation | `ScmTrainer` | `ScmConfig` | `scm/*` (`loss`, `warmup_scale`) |
| 9 | Diffusion / Flux | `FlowGrpoTrainer` | `FlowGrpoConfig` | `flow_grpo/*` (`loss`, `reward_mean`, `kl`, `clip_fraction`) |
| 10 | Diffusion / Flux | `DiffusionDpoTrainer` | `DiffusionDpoConfig` | `diffusion_dpo/*` (`loss`, `margin`, `accuracy`) |
| 11 | Diffusion / Flux | `ReflTrainer` | `ReflConfig` | `refl/*` (`loss`, `reward_mean`, `anchor_loss`) |
| 12 | Vidéo native | `VideoGrpoTrainer` | `VideoGrpoConfig` | `video_grpo/*` (`loss`, `reward_mean`, `temporal_penalty`) |
| 13 | Vidéo native | `SelfForcingVideoTrainer` | `SelfForcingConfig` | `self_forcing/*` (`loss`, `fake_score_loss`, `continuity_loss`) |
| 14 | Audio-LM | `AudioLmGrpoTrainer` | `AudioLmGrpoConfig` | `audio_grpo/*` (`loss`, `reward_mean`, `alignment_penalty`) |
| 15 | Audio-LM | `AudioLmDpoTrainer` | `AudioLmDpoConfig` | `audio_dpo/*` (`loss`, `margin`, `accuracy`) |
| 16 | Audio-LM | `AudioLmOpdTrainer` | `AudioLmOpdConfig` | `audio_opd/*` (`loss`, `distill_loss`, `acoustic_anchor_kl`) |
| 17 | Contrôle / Robotique | `EnvPpoTrainer` | `EnvPpoConfig` | `env_ppo/*` (`loss`, `policy_loss`, `value_loss`, `entropy`) |
| 18 | Contrôle / Robotique | `SacTrainer` | `SacConfig` | `sac/*` (`critic_loss`, `actor_loss`, `alpha`, `alpha_loss`) |
| 19 | Contrôle / Robotique | `DqnTrainer` | `DqnConfig` | `dqn/*` (`loss`, `epsilon`, `mean_q`) |
| 20 | Modèle du monde | `DreamerTrainer` | `DreamerConfig` | `dreamer/*` (`total_loss`, `world_model_loss`, `dynamics_kl`, `actor_loss`, `critic_loss`) |

### Famille A — Post-entraînement LLM et multimodal / RLVR (`rl::trainers::llm` — 5 entraîneurs)

#### 1. `GrpoTrainer` — GRPO, Dr.GRPO, DAPO et RLOO
Le RL à récompenses vérifiables relatif au groupe élimine le réseau critique gourmand en mémoire en notant $K = \text{group\_size}$ rollouts $\{y_1, \dots, y_K\}$ par prompt $x$ et en calculant les avantages intra-groupe via `GrpoAdvantageKind` :

- **`StandardGrpo` (par défaut)** : $A_i = \frac{r_i - \mu_g}{\sigma_g + \epsilon}$ avec $\epsilon = 10^{-6}$. Normalise l'échelle de récompense par prompt, rendant l'entraînement invariant à l'amplitude des récompenses.
- **`DrGrpo`** : $A_i = r_i - \mu_g$ (`GrpoGroupNormalizer::dr_grpo()`). Supprime le biais de difficulté $1/\sigma_g$ qui surpondère les prompts extrêmes faciles/difficiles et élimine le biais de longueur sur les longues chaînes de raisonnement.
- **`Rloo`** : $A_i = r_i - \frac{1}{K - 1}\sum_{j \neq i} r_j = \frac{K}{K - 1}(r_i - \mu_g)$ (`RlooEstimator`). Baseline REINFORCE leave-one-out sans biais présentant une variance inférieure aux baselines sur un seul échantillon.
- **Recette DAPO** : Configurez un **Clip-Higher** asymétrique (`clip_low = 0.2`, `clip_high = 0.28`), désactivez ou réduisez la KL (`kl_beta = 0.0`) et filtrez les groupes à variance nulle ($\sigma_g \approx 0$) dans votre `RolloutBackend` (échantillonnage dynamique) afin que les tokens exploratoires rares puissent croître sans écrêtage prématuré.

Le substitut écrêté par token avec KL de Schulman (`KlEstimator::K1`, `K2`, ou `K3` non négatif à faible variance $= e^{\log\pi_{\text{ref}} - \log\pi_\theta} - (\log\pi_{\text{ref}} - \log\pi_\theta) - 1$) est :

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{N}\sum_{t=1}^{N} \min\!\left(\rho_t A_t,\; \mathrm{clip}(\rho_t, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}) A_t\right) + \beta_{\text{KL}}\, \widehat{D}_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$$

où $\rho_t = \exp(\mathrm{clamp}(\log\pi_\theta(a_t) - \log\pi_{\text{old}}(a_t), -20, 20))$.

- **Valeurs par défaut (`GrpoConfig`)** : `group_size=4`, `ppo_epochs=1`, `clip_low=0.2`, `clip_high=0.2`, `kl_beta=0.04`, `kl_estimator=KlEstimator::K3`, `advantage_kind=StandardGrpo`.
- **Conseils de réglage** : Commencez avec `group_size=8..16` pour les tâches vérifiables de maths/code ; passez à `DrGrpo` + `clip_high=0.28` + `kl_beta=0.0..0.01` si les traces de raisonnement s'effondrent en longueur ou stagnent prématurément.

#### 2. `PpoTrainer` — PPO acteur-critique au niveau token avec GAE
Utilise une tête de valeur apprise (`PolicyBackend::compute_values`) et `GaeEstimator` ($\delta_t = r_t + \gamma V(s_{t+1})(1 - d_t) - V(s_t)$, $A_t^{\text{GAE}} = \sum_{l \ge 0}(\gamma\lambda)^l \delta_{t+l}$) pour fournir une attribution de crédit dense au niveau token.

- **Valeurs par défaut (`PpoConfig`)** : `ppo_epochs=2`, `gamma=1.0`, `gae_lambda=0.95`, `clip_range=0.2`, `vf_coef=0.5`, `entropy_coef=0.01`, `kl_coef=0.05`, `kl_estimator=K3`.
- **Conseils de réglage** : Utilisez `gamma=1.0` pour des réponses LLM épisodiques ; préchauffez le critique (`vf_coef=0.5..1.0`) pendant 10–20 pas avant d'augmenter le LR de la politique si l'échelle des récompenses varie brusquement.

#### 3. `DpoTrainer` — Optimisation de préférences unifiée (DPO, IPO, cDPO, SimPO, KTO, ORPO)
Un unique entraîneur pilote six objectifs de préférences via `PreferenceAlgorithm` et `DpoLossKind` :

| Algorithme | Variante Config | Objectif mathématique | Modèle de référence ? |
| :--- | :--- | :--- | :--- |
| **DPO** | `PreferenceAlgorithm::Dpo(DpoLossKind::Sigmoid)` | $-\log \sigma(\beta (\Delta_\theta - \Delta_{\text{ref}}))$ où $\Delta = \log\pi(y^+) - \log\pi(y^-)$ | Oui |
| **IPO** | `PreferenceAlgorithm::Dpo(DpoLossKind::Ipo)` | $\big((\Delta_\theta - \Delta_{\text{ref}}) - \frac{1}{2\beta}\big)^2$ (empêche le surapprentissage sur paires déterministes) | Oui |
| **cDPO** | `PreferenceAlgorithm::Dpo(DpoLossKind::Cdpo { label_smoothing })` | $(1-\varepsilon)(-\log\sigma(\beta h)) + \varepsilon(-\log\sigma(-\beta h))$ (étiquettes bruitées) | Oui |
| **SimPO** | `PreferenceAlgorithm::Dpo(DpoLossKind::SimPo { gamma })` | $-\log\sigma\big(\beta(\frac{1}{|y^+|}\log\pi(y^+) - \frac{1}{|y^-|}\log\pi(y^-)) - \gamma\big)$ | **Non** |
| **KTO** | `PreferenceAlgorithm::Kto { desirable_weight, undesirable_weight }` | Perte de théorie des perspectives de Kahneman-Tversky sur retours binaires **non appariés** (`step_kto`) | Oui |
| **ORPO** | `PreferenceAlgorithm::Orpo { lambda }` | $\mathcal{L}_{\text{SFT}}(y^+) - \lambda \log\sigma\big(\log\frac{\text{odds}_\theta(y^+)}{\text{odds}_\theta(y^-)}\big)$ | **Non** |

- **Valeurs par défaut (`DpoConfig`)** : `beta=0.1`, `algorithm=Dpo(Sigmoid)`, `length_normalize=false` (activez `length_normalize=true` pour SimPO et ORPO).
- **Conseils de réglage** : Préférez `IPO` ou `cDPO(0.1)` sur des étiquettes humaines bruitées ; utilisez `SimPO` (`beta=2.0..2.5`, `gamma=0.5..1.5`, `length_normalize=true`) lorsque la mémoire GPU ne peut pas contenir de modèle de référence.

#### 4. `SftTrainer` et 5. `RewardTrainer`
- **`SftTrainer`** : Entropie croisée masquée sur le prompt (`sft_masked_ce_loss`) où `loss_mask=false` annule les gradients du prompt (`SftConfig { completion_only: true }`). Enregistre `sft/loss` et `sft/perplexity`.
- **`RewardTrainer`** : Perte de classement par marge de Bradley-Terry par paires (`bradley_terry_reward_loss`), $\mathcal{L}_{\text{RM}} = -\log\sigma(r(y^+) - r(y^-) - m)$ avec `RewardConfig { margin: 0.0 }`. Enregistre `rm/loss` et `rm/accuracy`.

---

### Famille B — Distillation on-policy et par appariement de distributions (`rl::trainers::distill` — 3 entraîneurs)

#### 6. `OpdTrainer` — Distillation On-Policy (OPD / GKD / Hybride OPD+RLVR)
La distillation hors ligne standard souffre d'un décalage de distribution entre entraînement et inférence (biais d'exposition). `OpdTrainer` génère des rollouts **depuis l'étudiant**, évalue exactement ces trajectoires avec une `TeacherPolicy` figée et minimise la divergence au niveau token (`OpdDivergenceKind`) à l'aide des log-probs scalaires échantillonnées (zéro transfert de logits sur tout le vocabulaire en RPC) :

- **`ReverseKl` (par défaut)** : Estimateur K3 chercheur de modes $e^{\ell_t - \ell_s} - (\ell_t - \ell_s) - 1$, idéal lorsque l'étudiant a une capacité moindre que l'enseignant.
- **`ForwardKl`** : Substitut pondéré par importance couvrant les modes $\frac{1}{2} w_{\text{is}}(\ell_s - \ell_t)^2$ avec $w_{\text{is}} = \mathrm{clamp}(e^{\ell_t - \ell_s}, 0.1, 10)$.
- **`GeneralizedJsd { beta }`** : Divergence de mélange symétrique $D_{\text{JSD}_\beta}(\pi_t \,\|\, \pi_s)$ combinant couverture et recherche de modes.
- **`SkewKl { alpha }`** : KL inverse biaisée par rapport au mélange $\alpha \pi_s + (1-\alpha)\pi_t$ pour des gradients stables quand $\pi_t \ll \pi_s$.
- **Hybride OPD + RLVR** : Attachez `with_reward_fn` et définissez `rl_weight > 0.0` pour former des avantages hybrides par token $A_t = w_{\text{rl}} A_{\text{RL}} + w_{\text{opd}}(\ell_t - \ell_s)$ dans un substitut PPO écrêté !
- **Valeurs par défaut (`OpdConfig`)** : `group_size=2`, `divergence=ReverseKl`, `distill_weight=1.0`, `rl_weight=0.0`, `clip_range=0.2`.

#### 7. `DmdTrainer` — Distribution Matching Distillation (DMD / DMD2)
Distille des enseignants diffusion ou flux multi-étapes en **générateurs à 1 ou 4 pas** en appariant la distribution étudiante re-bruitée $p_{\text{fake},t}$ à la distribution réelle de l'enseignant $p_{\text{real},t}$ :

$$\nabla_\theta \mathcal{L}_{\text{DMD}} = \mathbb{E}_{z, t}\!\left[\frac{s_{\text{fake}}(x_t, t) - s_{\text{real}}(x_t, t)}{\mathrm{mean}(|x_{\text{fake}} - s_{\text{real}}|)}\, \frac{\partial x_{\text{fake}}}{\partial \theta}\right]$$

`DmdTrainer` exécute une **boucle à deux échelles de temps** : il met à jour le `ScoreCriticBackend` en ligne (réseau de score factice) `fake_score_steps_per_gen_step` fois par mise à jour du générateur, évitant tout retard du critique.
- **Valeurs par défaut (`DmdConfig`)** : `fake_score_lr=1e-4`, `fake_score_steps_per_gen_step=2` (utilisez `3..5` pour DMD2 pur), `normalize_dmd_grad=true`, `gan_weight=0.0` (activez `> 0` avec `real_sample` pour la tête discriminateur GAN de DMD2), `regression_anchor_weight=0.0` (activez avec `ode_anchor` pour le DMD original).

#### 8. `ScmTrainer` — Modèles de cohérence en temps continu (`sCM` / TrigFlow)
Projette directement les états bruités sur des latents propres en 1–2 pas via une **interpolation sphérique TrigFlow** $x_t = \cos(\theta) x_0 + \sin(\theta)\epsilon$ où $\theta = \frac{\pi}{2} t$, imposant l'auto-cohérence $G_\theta(x_{t_{\text{hi}}}, c, t_{\text{hi}}) \approx \mathrm{sg}(G_\theta(x_{t_{\text{lo}}}, c, t_{\text{lo}}))$ (et la condition au bord exacte $x_0$ quand $t_{\text{lo}} \le 10^{-4}$) sous une perte Pseudo-Huber $\sqrt{\|\Delta\|_2^2 + c^2} - c$ pondérée par un préchauffage linéaire de la tangente.
- **Valeurs par défaut (`ScmConfig`)** : `huber_c=0.05`, `tangent_warmup_steps=10`.

---

### Famille C — RL Diffusion et Flux image et vidéo (`rl::trainers::diffusion` — 3 entraîneurs)

#### 9. `FlowGrpoTrainer` — Flow-GRPO, DDPO et DanceGRPO
Traite les trajectoires inverses de débruitage SDE/ODE comme un MDP sur tenseurs latents 5D `[B, T, C, H, W]` (`T == 1` image, `T > 1` vidéo). Chaque transition de débruitage $x_{t_k} \to x_{t_{k-1}}$ contribue une log-probabilité SDE gaussienne analytique $\log p_\theta(x_{t_{k-1}} \mid x_{t_k}, c)$, entraînée avec des avantages relatifs au groupe (`StandardGrpo`, `DrGrpo` ou `Rloo`) et un substitut écrêté par pas + KL K3 (`ddpo_flow_grpo_loss`).
- **Valeurs par défaut (`FlowGrpoConfig`)** : `group_size=4`, `ppo_epochs=1`, `clip_low=0.1`, `clip_high=0.1`, `kl_beta=0.02`, `kl_estimator=K3`, `video_early_step_boost=1.0` (montez à `1.2..1.5` sur les trajectoires vidéo pour accentuer les premiers pas de débruitage où se forme le mouvement global).

#### 10. `DiffusionDpoTrainer` — Diffusion-DPO / Flow-DPO
Optimise directement des paires de générations gagnantes/perdantes via la marge d'erreur MSE de débruitage ou d'erreur de vitesse relativement à un modèle de référence figé : $\mathcal{L} = -\log\sigma\big(-\beta [(\|e_\theta^+\|^2 - \|e_{\text{ref}}^+\|^2) - (\|e_\theta^-\|^2 - \|e_{\text{ref}}^-\|^2)]\big)$.
- **Valeurs par défaut (`DiffusionDpoConfig`)** : `beta=100.0` (réglez `500..5000` pour une MSE de diffusion brute pixel/latent ; `1.0..10.0` pour des cibles de vitesse rectified-flow normalisées à l'unité).

#### 11. `ReflTrainer` — Rétropropagation de récompense différentiable ReFL et DRaFT-K
Lorsque votre modèle de récompense est différentiable (par ex. PickScore, HPSv2, physique différentiable), `ReflTrainer` contourne les estimateurs de gradient de politique à forte variance et rétropropage directement $-\text{reward\_scale} \cdot \nabla_x R(x_0)$ à travers les `trunc_backprop_steps` derniers pas de débruitage (`DRaFT-K`), stabilisé par un terme d'ancrage MSE (`anchor_weight`) par rapport aux prédictions de vitesse pré-entraînées.
- **Valeurs par défaut (`ReflConfig`)** : `reward_scale=1.0`, `anchor_weight=0.1`, `trunc_backprop_steps=1`.

---

### Famille D — RL natif vidéo et distillation vidéo autorégressive (`rl::trainers::video` — 2 entraîneurs)

#### 12. `VideoGrpoTrainer` — GRPO par tronçons causaux spatio-temporels
Étend le RL relatif au groupe aux générateurs vidéo causaux à long horizon en combinant des récompenses externes esthétiques/d'alignement avec une régularisation temporelle physique intégrée (`video_temporal_consistency_loss`) :

$$r_{\text{eff}} = r_{\text{raw}} - w_{\text{smooth}} \frac{1}{T-1}\sum_t \|f_{t+1} - f_t\|_2^2 - w_{\text{flicker}} \frac{1}{T-2}\sum_t \|f_{t+2} - 2 f_{t+1} + f_t\|_2^2$$

et en multipliant les gradients des premiers tronçons causaux par `early_chunk_weight` afin que la composition de la scène et la trajectoire globale se stabilisent en premier.
- **Valeurs par défaut (`VideoGrpoConfig`)** : `group_size=4`, `ppo_epochs=1`, `clip_low=0.1`, `clip_high=0.1`, `kl_beta=0.02`, `temporal_smoothness_penalty=0.1`, `flicker_penalty=0.2`, `early_chunk_weight=1.25`.

#### 13. `SelfForcingVideoTrainer` — Distillation CausVid / Self-Forcing
Élimine le biais d'exposition du teacher-forcing dans les modèles vidéo autorégressifs en streaming : le tronçon $k$ est débruité **conditionnellement aux propres tronçons précédemment générés par l'étudiant et stockés en cache KV** (et non aux images vérité terrain !), en utilisant des pas de temps indépendants par tronçon Diffusion Forcing (`SelfForcingVideoItem`), un appariement de score DMD2 contre l'enseignant bidirectionnel figé, une régularisation de continuité aux coutures inter-tronçons (`boundary_continuity_weight`) et une troncature optionnelle de l'horizon de gradient (`grad_horizon_chunks`) pour les vidéos longues d'une minute.
- **Valeurs par défaut (`SelfForcingConfig`)** : `fake_score_lr=1e-4`, `fake_score_steps_per_gen_step=2`, `normalize_dmd_grad=true`, `boundary_continuity_weight=0.1`, `grad_horizon_chunks=None`.

---

### Famille E — RL pour modèles de langage audio / Speech Codec-LM (`rl::trainers::audio_lm` — 3 entraîneurs)

Les modèles Speech-to-Speech / Codec-LM en duplex intégral émettent un **canal de transcription textuelle** entrelacé avec **$Q$ dictionnaires acoustiques hiérarchiques de quantification vectorielle résiduelle (RVQ)** (tokens sémantiques grossiers dans le dictionnaire 0 → timbre/prosodie fins dans les dictionnaires $1 \dots Q-1$).

#### 14. `AudioLmGrpoTrainer` — GRPO RVQ multi-dictionnaires
Calcule des gradients de politique écrêtés pondérés par dictionnaire (`rvq_multi_codebook_grpo_loss`) avec des récompenses vocales vérifiables (WER ASR, similarité cosinus locuteur, MOS) ainsi qu'une pénalité d'alignement du débit de parole duplex (`audio_text_alignment_loss`) sanctionnant un ratio trames acoustiques / token texte sortant de `[min_frames_per_tok, max_frames_per_tok]`.
- **Valeurs par défaut (`AudioLmGrpoConfig`)** : `group_size=4`, `clip_low=0.2`, `clip_high=0.2`, `kl_beta=0.04`, `text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `alignment_penalty_weight=0.05`, `min_frames_per_tok=1.0`, `max_frames_per_tok=8.0`.

#### 15. `AudioLmDpoTrainer` — DPO RVQ multi-dictionnaires
Applique `DpoLossKind` (`Sigmoid`, `Ipo`, `Cdpo`, `SimPo`) sur les log-probs hiérarchiques texte + dictionnaires RVQ avec normalisation par la longueur activée par défaut afin que les énoncés plus longs ne faussent pas les marges de préférence.
- **Valeurs par défaut (`AudioLmDpoConfig`)** : `beta=0.1`, `loss_kind=Sigmoid`, `text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `length_normalize=true`.

#### 16. `AudioLmOpdTrainer` — OPD Speech-to-Speech et audio transmodal
Prend en charge deux réglages `AudioLmOpdMode` :
- **`SpeechToSpeech` (par défaut)** : Un enseignant audio-LM complet fournit les log-probs texte + RVQ.
- **`TextTeacherToAudioStudent`** : Distillation transmodale ! Un puissant **enseignant LLM uniquement texte** supervise le canal de transcription de l'étudiant tandis qu'une `ReferencePolicy` acoustique figée ancre les dictionnaires RVQ de l'étudiant (`acoustic_anchor_weight=0.2`) afin que la qualité vocale ne se dégrade jamais pendant que le raisonnement progresse.
- **Valeurs par défaut (`AudioLmOpdConfig`)** : `group_size=2`, `mode=SpeechToSpeech`, `divergence=ReverseKl`, `text_weight=1.0`, `codebook_weights=[1.0, 0.5, 0.25, 0.25]`, `acoustic_anchor_weight=0.2`.

---

### Famille F — RL de contrôle classique et robotique (`rl::trainers::control` — 3 entraîneurs)

#### 17. `EnvPpoTrainer` — PPO de contrôle on-policy vectorisé
Fait avancer un `SyncVecEnv` pendant `rollout_steps` sur `num_envs` instances parallèles avec réinitialisation automatique d'épisode, calcule GAE($\gamma, \lambda$) et exécute `ppo_epochs` mises à jour écrêtées de politique + valeur + entropie via `ControlActorCritic`.
- **Valeurs par défaut (`EnvPpoConfig`)** : `rollout_steps=32`, `ppo_epochs=4`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, `vf_coef=0.5`, `entropy_coef=0.01`.

#### 18. `SacTrainer` — Soft Actor-Critic (contrôle continu)
RL off-policy à entropie maximale avec critiques Q jumeaux ($y = r + \gamma(1-d)(\min(Q'_1, Q'_2) - \alpha \log\pi(a'|s'))$), mises à jour cibles douces de Polyak ($\theta' \leftarrow \tau\theta + (1-\tau)\theta'$), rejeu d'expérience uniforme ou priorisé (`ReplayBuffer`) et réglage automatique de la température d'entropie minimisant $J(\alpha) = \mathbb{E}[-\alpha(\log\pi(a|s) + \mathcal{H}_{\text{target}})]$.
- **Valeurs par défaut (`SacConfig`)** : `gamma=0.99`, `tau=0.005`, `batch_size=32`, `learning_starts=32`, `initial_alpha=0.2`, `auto_alpha=true`, `target_entropy=-1.0` (règle empirique : $-\dim(\mathcal{A})$), `alpha_lr=3e-4`.

#### 19. `DqnTrainer` — Double-DQN (contrôle discret)
Découple la sélection d'action ($a^* = \arg\max_a Q_\theta(s', a)$) de l'évaluation de valeur ($Q_{\theta'}(s', a^*)$) pour éliminer la surestimation des valeurs Q, en optimisant la perte de Huber (`double_dqn_huber_loss`) avec recuit linéaire $\epsilon$-glouton et synchronisation cible périodique ou Polyak.
- **Valeurs par défaut (`DqnConfig`)** : `gamma=0.99`, `batch_size=32`, `learning_starts=32`, `target_update_every=10`, `target_tau=1.0`, `huber_delta=1.0`, `eps_start=1.0`, `eps_end=0.05`, `eps_decay_steps=500`.

---

### Famille G — RL basé sur des modèles du monde (`rl::trainers::world` — 1 entraîneur)

#### 20. `DreamerTrainer` — Imagination latente DreamerV3 / Dyna
Apprend un modèle du monde de dynamique latente compact (RSSM) à partir de transitions réelles `Env` (`world_dynamics_kl_loss` avec free-bits $\max(b_{\text{free}}, D_{\text{KL}}(q \,\|\, p))$, plus têtes de reconstruction, récompense et continuation), puis entraîne un acteur-critique **exclusivement dans des rollouts latents imaginés** de longueur `imagination_horizon` à l'aide de `dreamer_lambda_returns` :

$$R_t^\lambda = r_t + \gamma c_t \Big((1-\lambda) V_{t+1} + \lambda R_{t+1}^\lambda\Big)$$

Associez-le aux têtes de valeur two-hot invariantes d'échelle intégrées à SynOP `symlog(x) = \mathrm{sign}(x)\ln(|x| + 1)` et `symexp(x) = \mathrm{sign}(x)(\exp(|x|) - 1)` afin qu'un seul jeu d'hyperparamètres fonctionne sur des récompenses allant de $10^{-3}$ à $10^{6}$.
- **Valeurs par défaut (`DreamerConfig`)** : `world_model_lr=3e-4`, `batch_size=16`, `learning_starts=16`, `imagination_horizon=8`, `gamma=0.99`, `lambda=0.95`.

---

## 3. Matrice de décision : quel entraîneur choisir ?

| Scénario / Modalité | Entraîneur recommandé | Raison principale et premiers leviers à régler |
| :--- | :--- | :--- |
| LLM maths / code / usage d'outils à récompenses vérifiables réussite/échec | `GrpoTrainer` (`DrGrpo` + Clip-Higher) | Sans critique, économe en mémoire ; réglez `group_size=8..16`, `clip_high=0.28`, `kl_beta=0.0..0.01` |
| LLM RLHF avec modèle de récompense neuronal appris et crédit dense | `PpoTrainer` | Tête de valeur + GAE réduisent la variance sur des scores RM continus ; `gamma=1.0`, `kl_coef=0.05` |
| Paires de préférences humaines hors ligne (haute mémoire vs basse mémoire) | `DpoTrainer` (`IPO` / `SimPO`) | `IPO` résiste au surapprentissage sur paires bruitées ; `SimPO` (`length_normalize=true`) supprime le modèle de référence |
| Journaux de production pouce haut / pouce bas non appariés | `DpoTrainer` (`Kto`, `step_kto`) | Ne nécessite aucune complétion appariée `(chosen, rejected)` pour un même prompt |
| Distiller un enseignant de raisonnement 70B vers un étudiant 7B | `OpdTrainer` (`ReverseKl` ou `JSD`) | Les rollouts on-policy de l'étudiant évitent le biais d'exposition ; ajoutez `rl_weight > 0` pour un hybride OPD+RLVR |
| Compresser un modèle DiT/Flux 50 pas en 1–4 pas | `DmdTrainer` ou `ScmTrainer` | `DmdTrainer` (DMD2) offre la fidélité la plus nette en 1–4 pas ; `ScmTrainer` ne nécessite aucun critique de score factice |
| Aligner un modèle de flux image/vidéo avec des récompenses non différentiables | `FlowGrpoTrainer` / `VideoGrpoTrainer` | RL par log-prob SDE de groupe ; utilisez `VideoGrpoTrainer` lorsque scintillement/fluidité temporelle comptent |
| Aligner la diffusion avec une récompense esthétique/physique différentiable | `ReflTrainer` | La rétropropagation directe $\nabla_x R(x)$ converge 5–10× plus vite que le gradient de politique (`trunc_backprop_steps=1..4`) |
| Génération vidéo causale temps réel en streaming sans dérive | `SelfForcingVideoTrainer` | L'étudiant s'entraîne sur ses propres tronçons en cache KV ; définissez `grad_horizon_chunks` pour les vidéos longues |
| Speech Codec-LM avec récompenses WER/locuteur ou distillation LLM texte | `AudioLmGrpoTrainer` / `AudioLmOpdTrainer` | Préserve la fidélité acoustique RVQ via `codebook_weights` et `TextTeacherToAudioStudent` |
| Simulation physique parallèle rapide (Gymnasium, IsaacLab, Unity, UE5) | `EnvPpoTrainer` (on-policy) / `SacTrainer` (efficace en échantillons) | `EnvPpoTrainer` passe à l'échelle à 1000+ envs ; `SacTrainer` domine en robotique continue coûteuse |
| Robotique réelle / simulation lente exigeant une efficacité d'échantillons maximale | `DreamerTrainer` | Apprend un modèle du monde latent et entraîne l'acteur-critique en imagination (`imagination_horizon=8..15`) |

---

## 4. Architecture du pont de callbacks polyglotte en direct (les 6 langages)

Les 20 entraîneurs exécutent de **véritables pas d'entraînement Rust** pilotés par des callbacks écrits dans le langage hôte. Chaque pont garantit une sûreté mémoire stricte, un épinglage de durée de vie et une traduction d'erreurs transfrontalière :

1. **Rust (natif)** : `Arc<dyn Trait>` (`Send + Sync`) sans surcoût. Les traits résident directement dans `synop-framework::rl::spi`.
2. **Python (`PyO3` — `src/python/rl_trainers.rs`)** : Stocke les objets appelables hôtes sous forme de `Py<PyAny>` dans les adaptateurs SPI Rust. Chaque invocation de callback acquiert le GIL via `Python::with_gil`, appelle la méthode/lambda Python, valide les formes de sortie et convertit toute `PyErr` (`ValueError`, `TypeError`, `RuntimeError`) en `FrameworkError::ExternalServiceError` puis de nouveau vers la classe d'exception Python d'origine au retour.
3. **TypeScript (Node-API v9 — `crates/synop-node/src/rl_trainers.rs`)** : Encapsule les handles `JsFunction` dans `JsCallback` adossé à `napi_create_reference` avec un `owner_thread: ThreadId` enregistré. Chaque `step()` d'entraîneur entre dans un `EnvScope` RAII liant le `napi_env` actif au stockage local au thread, met proprement en réserve les exceptions JS et prend en charge le nettoyage déterministe des ressources via `using trainer = new GrpoTrainer(...)` (`Symbol.dispose`).
4. **C99 / C++20 / UE5 (`crates/synop-ffi/src/rl_trainers.rs`, `cpp/include/synop/rl_trainers.hpp`)** : Expose des pointeurs de fonction `extern "C"` typés associés à `void* user_data` et un destructeur optionnel `SynopRlDropFn`. Chaque entrée FFI est protégée par `PanicFirewall` (zéro déroulement à travers l'ABI C), et les en-têtes C++20 renvoient `synop::Expected<T>` afin que les moteurs compilés avec `-fno-exceptions` (comme Unreal Engine 5) gèrent les erreurs sans exceptions C++.
5. **C# / Unity IL2CPP (`csharp/src/SynOP/Rl/Rl.cs`, `RlTrainers.cs`)** : Comme l'AOT IL2CPP interdit le marshaling JIT à l'exécution de délégués pour les fermetures d'instance, SynOP alloue un `GCHandle.Alloc(bundle)` passé comme `IntPtr userData` et achemine chaque callback natif par des méthodes `static` décorées de `[UnmanagedFunctionPointer(CallingConvention.Cdecl)]` et `[AOT.MonoPInvokeCallback(typeof(...))]`, libérant le `GCHandle` de façon déterministe dans le trampoline natif `Drop`.
6. **Java 23 Panama FFM et Android JNI (`jvm/synop-java`, `jvm/synop-jni/native/synop_jni.c`)** :
   - **Java 23 bureau/serveur** : Alloue des pointeurs de fonction upcall natifs via `Linker.nativeLinker().upcallStub(...)` dans une `Arena.ofShared()` détenue par l'entraîneur, ne fermant l'arène qu'*après* la fin de `synop_rl_*_trainer_free` dans `AutoCloseable.close()`.
   - **Android JNI (`SyncVecEnv`)** : Met en cache le `JavaVM*` et épingle l'objet Kotlin/Java `SynopEnvCallback` avec `(*env)->NewGlobalRef(env, callback)`, en vérifiant `(*env)->ExceptionCheck(env)` après chaque upcall `onReset`/`onStep` et en appelant `DeleteGlobalRef` dans `rlSyncVecEnvFree`.

### Exemples concrets de callbacks multi-langages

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

#### TypeScript (Node-API v9 + gestion explicite des ressources `using`)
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

#### C++20 (`-fno-exceptions` + trampoline `void* user_data`)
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

#### Java 23 Panama FFM (`Arena.ofShared` + `Linker.upcallStub`) et Android JNI (`SyncVecEnv`)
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

## 5. Guide de stabilité numérique et de débogage RL

Le RL échoue en silence bien plus souvent que l'apprentissage supervisé : une seule log-prob positive, un ratio d'importance non écrêté ou un groupe GRPO à variance nulle peut ruiner un entraînement de 10 000 heures GPU avant même que la perte n'atteigne `NaN`. SynOP impose une **défense en trois couches** :

1. **Entrées typées par domaine et `NumericFirewall`** :
   - Validez les log-probabilités de politique à la frontière avec `LogProbF32::try_new(v)` (`v <= 0.0 && v.is_finite()`). Une log-prob positive signale immédiatement un log-softmax défectueux ou un débordement de précision.
   - Chaque noyau de perte exécute `ensure_finite_f32`/`ensure_finite_f64` sur les entrées, sorties et scalaires `MetricMap`, et borne les log-ratios d'échantillonnage par importance dans `[-20.0, 20.0]` avant exponentiation.
2. **Jeton affine `VerifiedGrads` sans passe supplémentaire** :
   - Avant d'avancer votre optimiseur, appelez `VerifiedGrads::clip_and_verify(&ctx, &mut grads, max_norm)` (une seule passe fusionnée vérifiant `NaN`/`Inf` + calculant la norme globale $L_2$ + écrêtant). Seul un témoin `VerifiedGrads` actif peut être transmis à `Optimizer::step_verified`, rendant la corruption non vérifiée des paramètres irreprésentable à la compilation.
3. **`DiagnosticsCallback` en temps réel** :
   - Attachez `DiagnosticsCallback::new(DiagnosticsCallbackConfig { every_n_steps: 1, spike_z_threshold: 4.5, stop_on_critical: true, ..Default::default() })` à n'importe quel entraîneur de couche 6. Il maintient un état `OnlineWelfordState` d'ordre 4 sur `loss` et `grad_norm`, détecte instantanément les métriques non finies et peut facultativement interrompre l'entraînement (`CallbackAction::StopTraining`) avant de corrompre votre dernier checkpoint.

#### Assembler le filet de sécurité en trois couches (Rust)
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

### Modes de défaillance RL courants et remèdes immédiats

| Mode de défaillance | Métriques révélatrices | Cause racine | Solution concrète dans SynOP |
| :--- | :--- | :--- | :--- |
| **Reward Hacking** | `reward_mean` s'envole tandis que la précision d'évaluation s'effondre ; `approx_kl > 0.2` | La politique exploite des failles de la récompense substitut ou dérive loin du modèle de base | Augmentez `kl_beta` (`0.02 -> 0.08`) avec `KlEstimator::K3` ; combinez règles vérifiables + RM via `CompositeReward` ; auditez les échantillons |
| **Explosion KL** | `kl_loss` grimpe exponentiellement ; `clip_fraction > 0.3` ; z-score Welford de `grad_norm` `> 4.5` | Taux d'apprentissage trop élevé, rollouts obsolètes (`weight_sync_every` trop grand) ou `ppo_epochs` off-policy trop nombreux | Divisez le LR par 3, réduisez `ppo_epochs` à `1`, synchronisez les poids à chaque pas (`weight_sync_every=1`), activez `stop_on_critical=true` |
| **Groupes GRPO à variance nulle** | `grpo/loss ≈ 0`, `grad_norm ≈ 0`, `reward_mean` bloqué à `0.0` ou `1.0` | Tous les $K$ rollouts d'un groupe de prompt reçoivent un score identique, produisant $A_i = 0$ pour chaque token | Augmentez `group_size` (`4 -> 16`), élevez la température de rollout (`0.7 -> 1.0`), implémentez l'échantillonnage dynamique DAPO pour rééchantillonner les groupes dégénérés |
| **Effondrement d'entropie** | `entropy_bonus` chute vers `0` ; les générations deviennent des modèles répétitifs | `clip_high` écrase les tokens exploratoires peu probables, ou `entropy_coef = 0` avec `ppo_epochs` agressifs | Activez DAPO Clip-Higher (`clip_low=0.2, clip_high=0.28`), passez à `DrGrpo`, ajoutez `entropy_coef=0.01` (PPO/EnvPPO) ou `auto_alpha=true` (SAC) |
| **Biais de longueur / difficulté** | Les réponses gonflent jusqu'à `max_tokens` sur de mauvaises réponses ou se réduisent à des bribes lapidaires | Le facteur $1/\sigma_g$ du GRPO standard surpondère les groupes extrêmes ; le DPO non normalisé favorise les séquences plus longues/courtes | Passez de `GrpoAdvantageKind::StandardGrpo -> DrGrpo` ; activez `length_normalize=true` dans `DpoConfig` / `AudioLmDpoConfig` |
| **Retard du critique / score factice** | `ppo/value_loss` grimpe ; `dmd/loss` oscille ou produit des artefacts flous | La tête de valeur ou le critique de score factice DMD2 ne suit pas la politique/générateur qui évolue vite | Augmentez `fake_score_steps_per_gen_step` (`2 -> 4`) et `fake_score_lr` dans `DmdConfig`/`SelfForcingConfig` ; augmentez `vf_coef` dans `PpoConfig` |

Pour les dispositions ABI FFI détaillées, le threading des moteurs de jeu et l'empaquetage mobile, consultez [08 — Interopérabilité polyglotte et moteurs de jeu/mobile](08-polyglot-interop-and-engines.md). Pour l'analyse forensique couche par couche des jacobiens, gradients et normes, poursuivez avec [06 — Suite de diagnostics avancés](06-deep-diagnostics-suite.md).
