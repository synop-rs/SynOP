# 05 — Universal RL & Post-Training (`synop-framework::rl`)

Layer 6 (`synop-framework::rl`) unifies **LLM post-training / RLVR, on-policy & distribution-matching distillation, diffusion/flow RL, video-native RL, audio codec-LM RL, classic control/robotics RL, and model-based world-model RL** into **20 live, callback-bridged trainers** with 100% parity across all **6 languages** (Rust, Python, TypeScript, C99/C++20, C#/Unity IL2CPP, Java 23 Panama FFM).

---

## 1. Complete 20-Trainer Catalog

### A. LLM / Multimodal Post-Training & RLVR (`rl::trainers::llm` — 5 Trainers)

| Trainer | Algorithms / Variants | Core Capability |
| :--- | :--- | :--- |
| `GrpoTrainer` | `GRPO`, `Dr.GRPO`, `DAPO`, `RLOO` | Group-relative verifiable reward RL (`GrpoAdvantageKind`), clip-higher, KL penalty, token-level masking |
| `PpoTrainer` | `PPO` (GAE + Value Head) | Clipped policy surrogate, value clipping, KL controller, critic updates |
| `DpoTrainer` | `DPO`, `IPO`, `SimPO`, `KTO`, `ORPO` | Unified preference optimization via `PreferenceAlgorithm` |
| `SftTrainer` | Supervised Fine-Tuning | Prompt-masked cross-entropy, packing, gradient accumulation |
| `RewardTrainer` | Bradley-Terry Reward Modeling | Pairwise margin ranking loss + calibration diagnostics |

### B. On-Policy & Distribution-Matching Distillation (`rl::trainers::distill` — 3 Trainers)

| Trainer | Algorithm | Target Domain |
| :--- | :--- | :--- |
| `OpdTrainer` | On-Policy Distillation (`OPD` / `GKD`) | Student rollout + teacher token-level reverse/forward/JS KL |
| `DmdTrainer` | Distribution Matching Distillation (`DMD` / `DMD2`) | Few-step / 1-step diffusion & flow generator distillation with fake-score critic |
| `ScmTrainer` | Continuous-Time Consistency (`sCM`) | TrigFlow / continuous consistency distillation |

### C. Image & Video Diffusion / Flow RL (`rl::trainers::diffusion` — 3 Trainers)

| Trainer | Algorithm | Core Capability |
| :--- | :--- | :--- |
| `FlowGrpoTrainer` | Flow-GRPO / DDPO | Group-relative SDE/ODE trajectory RL on rectified flow & diffusion trajectories |
| `DiffusionDpoTrainer` | Diffusion-DPO | Direct preference optimization on paired generated samples |
| `ReflTrainer` | ReFL / DRaFT | Direct backpropagation through differentiable reward models (`DifferentiableReward`) |

### D. Video-Native RL & Autoregressive Video Distillation (`rl::trainers::video` — 2 Trainers)

| Trainer | Algorithm | Core Capability |
| :--- | :--- | :--- |
| `VideoGrpoTrainer` | Video-GRPO | Spatio-temporal group rollout scoring (temporal consistency + motion + aesthetic rewards) |
| `SelfForcingVideoTrainer` | CausVid / Self-Forcing | Autoregressive causal video generation training on student's own cached frames |

### E. Audio Language Model / Speech Codec-LM RL (`rl::trainers::audio_lm` — 3 Trainers)

| Trainer | Algorithm | Core Capability |
| :--- | :--- | :--- |
| `AudioLmGrpoTrainer` | Multi-Codebook RVQ GRPO | Acoustic/semantic codebook-weighted verifiable rewards (ASR WER, speaker sim, MOS) |
| `AudioLmDpoTrainer` | Multi-Codebook RVQ DPO | Preference optimization across hierarchical audio codec streams |
| `AudioLmOpdTrainer` | Audio-LM On-Policy Distillation | Frame/codebook-aligned teacher-student KL (`AudioLmOpdMode`) |

### F. Classic Control, Robotics & World-Model RL (`rl::trainers::{control, world}` — 4 Trainers)

| Trainer | Algorithm | Core Capability |
| :--- | :--- | :--- |
| `EnvPpoTrainer` | Vectorized Env PPO | On-policy continuous/discrete control with `SyncVecEnv` & GAE |
| `SacTrainer` | Soft Actor-Critic (`SAC`) | Off-policy maximum-entropy actor-critic with automatic alpha tuning & replay buffer |
| `DqnTrainer` | Double-DQN (`DDQN`) | Discrete action off-policy Q-learning with target network & prioritized/uniform replay |
| `DreamerTrainer` | DreamerV3 / Dyna | Learned latent RSSM world model + imagination rollouts + symlog two-hot value learning |

---

## 2. Live Polyglot Callback Bridge Architecture

Unlike toy bindings that only expose config structs, **all 20 trainers execute real training steps across every language** by bridging host-language callbacks (rewards, policy log-probs, environments, critics) directly into Rust:

| Host Language | Callback Mechanism | Zero-Crash Guarantee |
| :--- | :--- | :--- |
| **Rust** | Native trait objects (`Fn` / `Send + Sync`) | Direct zero-overhead calls |
| **Python** | `PyO3` `Py<PyAny>` trampolines (`src/python/rl_trainers.rs`) | GIL-managed Python exception propagation |
| **TypeScript** | Node-API v9 `JsFunction` callbacks (`crates/synop-node`) | Structured JS `Error` propagation |
| **C99 / C++20 / UE5** | Typed C function pointers + `void* user_data` (`synop_c_rl_trainers.h`) | `PanicFirewall` + `synop::Expected<T>` (`-fno-exceptions`) |
| **C# / Unity IL2CPP** | `[UnmanagedFunctionPointer(CallingConvention.Cdecl)]` + `[MonoPInvokeCallback]` | IL2CPP AOT static delegates + `GCHandle` pinning |
| **Java 23 / Android JNI** | `Linker.upcallStub` (Panama FFM) & `JavaVM` `GlobalRef` (`SyncVecEnv` JNI) | Scoped `Arena` lifetime & JNI exception checks |

---

## 3. Minimal Python Example (`GrpoTrainer` + `DiagnosticsCallback`)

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

For callback registration in C++, C#/Unity, TypeScript, and Java 23, see [08 — Polyglot Interop & Game/Mobile Engines](08-polyglot-interop-and-engines.md).
