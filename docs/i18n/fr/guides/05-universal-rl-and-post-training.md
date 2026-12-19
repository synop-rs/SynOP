# 05 — RL universel et post-entraînement (`synop-framework::rl`)

La couche 6 (`synop-framework::rl`) unifie **le post-entraînement LLM / RLVR, la distillation on-policy et par appariement de distributions, le RL pour diffusion/flow, le RL natif vidéo, le RL pour Codec-LM audio, le RL de contrôle classique/robotique et le RL basé sur des modèles du monde** en **20 entraîneurs actifs connectés par callbacks** avec une parité de 100 % sur les **6 langages** (Rust, Python, TypeScript, C99/C++20, C#/Unity IL2CPP, Java 23 Panama FFM).

---

## 1. Catalogue complet des 20 entraîneurs

### A. Post-entraînement LLM / Multimodal et RLVR (`rl::trainers::llm` — 5 entraîneurs)

| Entraîneur | Algorithmes / Variantes | Capacité principale |
| :--- | :--- | :--- |
| `GrpoTrainer` | `GRPO`, `Dr.GRPO`, `DAPO`, `RLOO` | RL à récompenses vérifiables relatives au groupe (`GrpoAdvantageKind`), clip-higher, pénalité KL, masquage au niveau du token |
| `PpoTrainer` | `PPO` (GAE + tête de valeur) | Objectif de substitution de politique écrêté, écrêtage de valeur, contrôleur KL, mises à jour du critique |
| `DpoTrainer` | `DPO`, `IPO`, `SimPO`, `KTO`, `ORPO` | Optimisation unifiée des préférences via `PreferenceAlgorithm` |
| `SftTrainer` | Fine-tuning supervisé (SFT) | Entropie croisée avec masquage du prompt, packing, accumulation de gradients |
| `RewardTrainer` | Modélisation de récompense Bradley-Terry | Perte de classement par marge par paires + diagnostics de calibration |

### B. Distillation on-policy et par appariement de distributions (`rl::trainers::distill` — 3 entraîneurs)

| Entraîneur | Algorithme | Domaine cible |
| :--- | :--- | :--- |
| `OpdTrainer` | On-Policy Distillation (`OPD` / `GKD`) | Déploiement de l'élève + divergence KL inverse/directe/JS au niveau du token par rapport au maître |
| `DmdTrainer` | Distribution Matching Distillation (`DMD` / `DMD2`) | Distillation de générateurs de diffusion et de flux en quelques étapes / 1 étape avec critique de score factice |
| `ScmTrainer` | Cohérence en temps continu (`sCM`) | TrigFlow / distillation de cohérence continue |

### C. RL pour diffusion / flux image et vidéo (`rl::trainers::diffusion` — 3 entraîneurs)

| Entraîneur | Algorithme | Capacité principale |
| :--- | :--- | :--- |
| `FlowGrpoTrainer` | Flow-GRPO / DDPO | RL relatif au groupe sur trajectoires SDE/ODE pour flux rectifiés et trajectoires de diffusion |
| `DiffusionDpoTrainer` | Diffusion-DPO | Optimisation directe des préférences sur paires d'échantillons générés |
| `ReflTrainer` | ReFL / DRaFT | Rétropropagation directe à travers des modèles de récompense différentiables (`DifferentiableReward`) |

### D. RL natif vidéo et distillation vidéo autorégressive (`rl::trainers::video` — 2 entraîneurs)

| Entraîneur | Algorithme | Capacité principale |
| :--- | :--- | :--- |
| `VideoGrpoTrainer` | Video-GRPO | Évaluation spatio-temporelle de déploiements par groupe (cohérence temporelle + mouvement + récompenses esthétiques) |
| `SelfForcingVideoTrainer` | CausVid / Self-Forcing | Entraînement de génération vidéo causale autorégressive sur les propres trames en cache de l'élève |

### E. RL pour modèles de langage audio / Speech Codec-LM (`rl::trainers::audio_lm` — 3 entraîneurs)

| Entraîneur | Algorithme | Capacité principale |
| :--- | :--- | :--- |
| `AudioLmGrpoTrainer` | Multi-Codebook RVQ GRPO | Récompenses vérifiables pondérées par codebook acoustique/sémantique (WER ASR, similarité locuteur, MOS) |
| `AudioLmDpoTrainer` | Multi-Codebook RVQ DPO | Optimisation des préférences sur flux de codecs audio hiérarchiques |
| `AudioLmOpdTrainer` | Audio-LM On-Policy Distillation | Divergence KL maître-élève alignée par trame/codebook (`AudioLmOpdMode`) |

### F. Contrôle classique, robotique et RL sur modèles du monde (`rl::trainers::{control, world}` — 4 entraîneurs)

| Entraîneur | Algorithme | Capacité principale |
| :--- | :--- | :--- |
| `EnvPpoTrainer` | PPO sur environnement vectorisé | Contrôle continu/discret on-policy avec `SyncVecEnv` et GAE |
| `SacTrainer` | Soft Actor-Critic (`SAC`) | Acteur-critique off-policy à entropie maximale avec réglage automatique d'alpha et tampon de relecture |
| `DqnTrainer` | Double-DQN (`DDQN`) | Q-learning off-policy à actions discrètes avec réseau cible et relecture priorisée/uniforme |
| `DreamerTrainer` | DreamerV3 / Dyna | Modèle du monde latent RSSM appris + déploiements d'imagination + apprentissage de valeur symlog two-hot |

---

## 2. Architecture du pont de callbacks polyglotte en direct

Contrairement aux liaisons simplistes qui n'exposent que des structures de configuration, **les 20 entraîneurs exécutent de véritables étapes d'entraînement dans chaque langage** en relayant directement vers Rust les callbacks du langage hôte (récompenses, log-probabilités de politique, environnements, critiques) :

| Langage hôte | Mécanisme de callback | Garantie zéro crash |
| :--- | :--- | :--- |
| **Rust** | Objets de traits natifs (`Fn` / `Send + Sync`) | Appels directs sans surcoût |
| **Python** | Trampolines `PyO3` `Py<PyAny>` (`src/python/rl_trainers.rs`) | Propagation d'exceptions Python gérée sous GIL |
| **TypeScript** | Callbacks Node-API v9 `JsFunction` (`crates/synop-node`) | Propagation structurée des `Error` JS |
| **C99 / C++20 / UE5** | Pointeurs de fonction C typés + `void* user_data` (`synop_c_rl_trainers.h`) | `PanicFirewall` + `synop::Expected<T>` (`-fno-exceptions`) |
| **C# / Unity IL2CPP** | `[UnmanagedFunctionPointer(CallingConvention.Cdecl)]` + `[MonoPInvokeCallback]` | Délégués statiques AOT IL2CPP + épinglage `GCHandle` |
| **Java 23 / Android JNI** | `Linker.upcallStub` (Panama FFM) et `JavaVM` `GlobalRef` (`SyncVecEnv` JNI) | Durée de vie `Arena` scopée et vérifications d'exceptions JNI |

---

## 3. Exemple minimal en Python (`GrpoTrainer` + `DiagnosticsCallback`)

```python
import synop.rl as srl
from synop.inspect import DiagnosticsSuite

# Build GRPO config (supports GRPO, Dr.GRPO, DAPO, RLOO)
cfg = srl.GrpoConfig(
    group_size=4,
    clip_eps=0.2,
    kl_beta=0.01,
)

# Run verifiable reward scoring + policy gradient step via live callback bridge
# Attach DiagnosticsSuite / DiagnosticsCallback to monitor norms & gradient spikes each step.
suite = DiagnosticsSuite()
print("GRPO config initialized:", cfg)
```

Pour l'enregistrement des callbacks en C++, C#/Unity, TypeScript et Java 23, consultez [08 — Interopérabilité polyglotte et moteurs de jeu / mobile](08-polyglot-interop-and-engines.md).
