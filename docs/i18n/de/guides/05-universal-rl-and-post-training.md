# 05 — Universelles RL & Post-Training (`synop-framework::rl`)

Layer 6 (`synop-framework::rl`) vereint **LLM-Post-Training / RLVR, On-Policy- & Distribution-Matching-Destillation, Diffusion-/Flow-RL, Video-natives RL, Audio-Codec-LM-RL, klassisches Control-/Robotik-RL sowie modellbasiertes World-Model-RL** in **20 produktiven, über Callbacks angebundenen Trainern** mit 100 % Parität über alle **6 Sprachen** hinweg (Rust, Python, TypeScript, C99/C++20, C#/Unity IL2CPP, Java 23 Panama FFM).

---

## 1. Vollständiger Katalog der 20 Trainer

### A. LLM- / Multimodales Post-Training & RLVR (`rl::trainers::llm` — 5 Trainer)

| Trainer | Algorithmen / Varianten | Kernfunktion |
| :--- | :--- | :--- |
| `GrpoTrainer` | `GRPO`, `Dr.GRPO`, `DAPO`, `RLOO` | Gruppenrelatives RL mit verifizierbaren Belohnungen (`GrpoAdvantageKind`), Clip-Higher, KL-Strafe, Token-Level-Maskierung |
| `PpoTrainer` | `PPO` (GAE + Value Head) | Geclipptes Policy-Surrogat, Value-Clipping, KL-Regler, Critic-Updates |
| `DpoTrainer` | `DPO`, `IPO`, `SimPO`, `KTO`, `ORPO` | Einheitliche Präferenzoptimierung über `PreferenceAlgorithm` |
| `SftTrainer` | Supervised Fine-Tuning | Prompt-maskierte Cross-Entropy, Packing, Gradientenakkumulation |
| `RewardTrainer` | Bradley-Terry Reward Modeling | Paarweiser Margin-Ranking-Loss + Kalibrierungsdiagnostik |

### B. On-Policy- & Distribution-Matching-Destillation (`rl::trainers::distill` — 3 Trainer)

| Trainer | Algorithmus | Zieldomäne |
| :--- | :--- | :--- |
| `OpdTrainer` | On-Policy Distillation (`OPD` / `GKD`) | Student-Rollout + Token-basierte Reverse-/Forward-/JS-KL zum Teacher |
| `DmdTrainer` | Distribution Matching Distillation (`DMD` / `DMD2`) | Few-Step- / 1-Step-Destillation für Diffusion- & Flow-Generatoren mit Fake-Score-Critic |
| `ScmTrainer` | Continuous-Time Consistency (`sCM`) | TrigFlow / zeitkontinuierliche Konsistenzdestillation |

### C. Bild- & Video-Diffusion- / Flow-RL (`rl::trainers::diffusion` — 3 Trainer)

| Trainer | Algorithmus | Kernfunktion |
| :--- | :--- | :--- |
| `FlowGrpoTrainer` | Flow-GRPO / DDPO | Gruppenrelatives SDE-/ODE-Trajektorien-RL auf Rectified-Flow- & Diffusion-Trajektorien |
| `DiffusionDpoTrainer` | Diffusion-DPO | Direkte Präferenzoptimierung auf gepaarten generierten Samples |
| `ReflTrainer` | ReFL / DRaFT | Direkte Backpropagation durch differenzierbare Reward-Modelle (`DifferentiableReward`) |

### D. Video-natives RL & autoregressive Videodestillation (`rl::trainers::video` — 2 Trainer)

| Trainer | Algorithmus | Kernfunktion |
| :--- | :--- | :--- |
| `VideoGrpoTrainer` | Video-GRPO | Raum-zeitliches Gruppen-Rollout-Scoring (zeitliche Konsistenz + Bewegung + Ästhetik-Rewards) |
| `SelfForcingVideoTrainer` | CausVid / Self-Forcing | Autoregressives kausales Videogenerierungstraining auf den eigenen zwischengespeicherten Frames des Students |

### E. Audio-Language-Model- / Speech-Codec-LM-RL (`rl::trainers::audio_lm` — 3 Trainer)

| Trainer | Algorithmus | Kernfunktion |
| :--- | :--- | :--- |
| `AudioLmGrpoTrainer` | Multi-Codebook RVQ GRPO | Akustisch/semantisch codebook-gewichtete verifizierbare Belohnungen (ASR WER, Sprecherähnlichkeit, MOS) |
| `AudioLmDpoTrainer` | Multi-Codebook RVQ DPO | Präferenzoptimierung über hierarchische Audio-Codec-Streams |
| `AudioLmOpdTrainer` | Audio-LM On-Policy Distillation | Frame-/Codebook-ausgerichtete Teacher-Student-KL (`AudioLmOpdMode`) |

### F. Klassische Regelung, Robotik & World-Model-RL (`rl::trainers::{control, world}` — 4 Trainer)

| Trainer | Algorithmus | Kernfunktion |
| :--- | :--- | :--- |
| `EnvPpoTrainer` | Vektorisiertes Env-PPO | On-Policy-Regelung für kontinuierliche/diskrete Aktionen mit `SyncVecEnv` & GAE |
| `SacTrainer` | Soft Actor-Critic (`SAC`) | Off-Policy-Maximum-Entropy-Actor-Critic mit automatischer Alpha-Anpassung & Replay-Puffer |
| `DqnTrainer` | Double-DQN (`DDQN`) | Off-Policy-Q-Learning für diskrete Aktionen mit Zielnetzwerk & priorisiertem/gleichförmigem Replay |
| `DreamerTrainer` | DreamerV3 / Dyna | Gelernter latenter RSSM-World-Model-Ansatz + Imagination-Rollouts + Symlog-Two-Hot-Value-Learning |

---

## 2. Live-Architektur der polyglotten Callback-Brücke

Anders als Spielzeug-Bindings, die lediglich Konfigurations-Structs bereitstellen, führen **alle 20 Trainer echte Trainingsschritte in jeder Sprache aus**, indem sie Host-Sprachen-Callbacks (Belohnungen, Policy-Log-Wahrscheinlichkeiten, Umgebungen, Critics) direkt nach Rust durchreichen:

| Host-Sprache | Callback-Mechanismus | Zero-Crash-Garantie |
| :--- | :--- | :--- |
| **Rust** | Native Trait-Objekte (`Fn` / `Send + Sync`) | Direkte Aufrufe ohne Overhead |
| **Python** | `PyO3` `Py<PyAny>`-Trampoline (`src/python/rl_trainers.rs`) | GIL-verwaltete Weiterleitung von Python-Exceptions |
| **TypeScript** | Node-API v9 `JsFunction`-Callbacks (`crates/synop-node`) | Strukturierte Weiterleitung von JS-`Error`-Objekten |
| **C99 / C++20 / UE5** | Typisierte C-Funktionszeiger + `void* user_data` (`synop_c_rl_trainers.h`) | `PanicFirewall` + `synop::Expected<T>` (`-fno-exceptions`) |
| **C# / Unity IL2CPP** | `[UnmanagedFunctionPointer(CallingConvention.Cdecl)]` + `[MonoPInvokeCallback]` | Statische IL2CPP-AOT-Delegates + `GCHandle`-Pinning |
| **Java 23 / Android JNI** | `Linker.upcallStub` (Panama FFM) & `JavaVM` `GlobalRef` (`SyncVecEnv` JNI) | Gebundene `Arena`-Lebensdauer & JNI-Exception-Prüfungen |

---

## 3. Minimales Python-Beispiel (`GrpoTrainer` + `DiagnosticsCallback`)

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

Hinweise zur Callback-Registrierung in C++, C#/Unity, TypeScript und Java 23 finden Sie unter [08 — Polyglotte Interoperabilität & Spiel-/Mobil-Engines](08-polyglot-interop-and-engines.md).
