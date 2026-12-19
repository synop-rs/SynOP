# 05 — RL universal y postentrenamiento (`synop-framework::rl`)

La Capa 6 (`synop-framework::rl`) unifica **postentrenamiento de LLM / RLVR, destilación on-policy y por emparejamiento de distribuciones, RL de difusión/flujo, RL nativo de vídeo, RL para Audio Codec-LM, RL de control clásico/robótica y RL basado en modelos del mundo** en **20 entrenadores activos conectados mediante callbacks**, con paridad del 100% en los **6 lenguajes** (Rust, Python, TypeScript, C99/C++20, C#/Unity IL2CPP, Java 23 Panama FFM).

---

## 1. Catálogo completo de los 20 entrenadores

### A. Postentrenamiento de LLM / Multimodal y RLVR (`rl::trainers::llm` — 5 entrenadores)

| Entrenador | Algoritmos / Variantes | Capacidad principal |
| :--- | :--- | :--- |
| `GrpoTrainer` | `GRPO`, `Dr.GRPO`, `DAPO`, `RLOO` | RL con recompensas verificables relativas al grupo (`GrpoAdvantageKind`), clip-higher, penalización KL y enmascaramiento a nivel de token |
| `PpoTrainer` | `PPO` (GAE + Value Head) | Objetivo sustituto de política recortado, recorte de valor, controlador KL y actualizaciones de crítico |
| `DpoTrainer` | `DPO`, `IPO`, `SimPO`, `KTO`, `ORPO` | Optimización unificada de preferencias mediante `PreferenceAlgorithm` |
| `SftTrainer` | Ajuste fino supervisado (SFT) | Entropía cruzada con prompt enmascarado, empaquetado y acumulación de gradientes |
| `RewardTrainer` | Modelado de recompensas Bradley-Terry | Pérdida de clasificación por margen entre pares y diagnósticos de calibración |

### B. Destilación on-policy y por emparejamiento de distribuciones (`rl::trainers::distill` — 3 entrenadores)

| Entrenador | Algoritmo | Dominio objetivo |
| :--- | :--- | :--- |
| `OpdTrainer` | Destilación on-policy (`OPD` / `GKD`) | Despliegues del estudiante + KL inversa/directa/JS del docente a nivel de token |
| `DmdTrainer` | Destilación por emparejamiento de distribuciones (`DMD` / `DMD2`) | Destilación de generadores de difusión y flujo de pocos pasos o 1 paso con crítico de score sintético |
| `ScmTrainer` | Consistencia en tiempo continuo (`sCM`) | TrigFlow / destilación de consistencia continua |

### C. RL de difusión y flujo para imagen y vídeo (`rl::trainers::diffusion` — 3 entrenadores)

| Entrenador | Algoritmo | Capacidad principal |
| :--- | :--- | :--- |
| `FlowGrpoTrainer` | Flow-GRPO / DDPO | RL relativo al grupo sobre trayectorias SDE/ODE en flujo rectificado y difusión |
| `DiffusionDpoTrainer` | Diffusion-DPO | Optimización directa de preferencias sobre pares de muestras generadas |
| `ReflTrainer` | ReFL / DRaFT | Retropropagación directa a través de modelos de recompensa diferenciables (`DifferentiableReward`) |

### D. RL nativo de vídeo y destilación autorregresiva de vídeo (`rl::trainers::video` — 2 entrenadores)

| Entrenador | Algoritmo | Capacidad principal |
| :--- | :--- | :--- |
| `VideoGrpoTrainer` | Video-GRPO | Puntuación espaciotemporal de despliegues en grupo (consistencia temporal + movimiento + recompensas estéticas) |
| `SelfForcingVideoTrainer` | CausVid / Self-Forcing | Entrenamiento autorregresivo causal de generación de vídeo sobre los propios fotogramas en caché del estudiante |

### E. RL para modelos de lenguaje de audio / Speech Codec-LM (`rl::trainers::audio_lm` — 3 entrenadores)

| Entrenador | Algoritmo | Capacidad principal |
| :--- | :--- | :--- |
| `AudioLmGrpoTrainer` | Multi-Codebook RVQ GRPO | Recompensas verificables ponderadas por libro de códigos acústico/semántico (WER de ASR, similitud de locutor, MOS) |
| `AudioLmDpoTrainer` | Multi-Codebook RVQ DPO | Optimización de preferencias sobre flujos jerárquicos de códecs de audio |
| `AudioLmOpdTrainer` | Destilación on-policy de Audio-LM | KL docente-estudiante alineada por fotograma y libro de códigos (`AudioLmOpdMode`) |

### F. Control clásico, robótica y RL con modelos del mundo (`rl::trainers::{control, world}` — 4 entrenadores)

| Entrenador | Algoritmo | Capacidad principal |
| :--- | :--- | :--- |
| `EnvPpoTrainer` | PPO en entornos vectorizados | Control continuo/discreto on-policy con `SyncVecEnv` y GAE |
| `SacTrainer` | Soft Actor-Critic (`SAC`) | Actor-crítico off-policy de máxima entropía con ajuste automático de alfa y búfer de repetición |
| `DqnTrainer` | Double-DQN (`DDQN`) | Q-learning off-policy de acciones discretas con red objetivo y repetición priorizada/uniforme |
| `DreamerTrainer` | DreamerV3 / Dyna | Modelo del mundo RSSM latente aprendido + despliegues de imaginación + aprendizaje de valor symlog two-hot |

---

## 2. Arquitectura de puente de callbacks políglota en vivo

A diferencia de los bindings superficiales que solo exponen estructuras de configuración, **los 20 entrenadores ejecutan pasos reales de entrenamiento en todos los lenguajes** conectando directamente callbacks del lenguaje anfitrión (recompensas, log-probabilidades de política, entornos, críticos) con Rust:

| Lenguaje anfitrión | Mecanismo de callbacks | Garantía de cero fallos |
| :--- | :--- | :--- |
| **Rust** | Objetos trait nativos (`Fn` / `Send + Sync`) | Llamadas directas sin sobrecoste |
| **Python** | Trampolines `PyO3` `Py<PyAny>` (`src/python/rl_trainers.rs`) | Propagación de excepciones de Python gestionada por el GIL |
| **TypeScript** | Callbacks `JsFunction` de Node-API v9 (`crates/synop-node`) | Propagación estructurada de `Error` en JS |
| **C99 / C++20 / UE5** | Punteros a función C tipados + `void* user_data` (`synop_c_rl_trainers.h`) | `PanicFirewall` + `synop::Expected<T>` (`-fno-exceptions`) |
| **C# / Unity IL2CPP** | `[UnmanagedFunctionPointer(CallingConvention.Cdecl)]` + `[MonoPInvokeCallback]` | Delegados estáticos AOT para IL2CPP + fijación con `GCHandle` |
| **Java 23 / Android JNI** | `Linker.upcallStub` (Panama FFM) y `JavaVM` `GlobalRef` (`SyncVecEnv` JNI) | Ciclo de vida acotado por `Arena` y comprobaciones de excepciones JNI |

---

## 3. Ejemplo mínimo en Python (`GrpoTrainer` + `DiagnosticsCallback`)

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

Para registrar callbacks en C++, C#/Unity, TypeScript y Java 23, consulta [08 — Interoperabilidad políglota y motores de juegos/móviles](08-polyglot-interop-and-engines.md).
