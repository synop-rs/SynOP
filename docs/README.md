# SynOP Documentation Portal

Welcome to the official documentation for **SynOP** — a pure-Rust, multi-hardware (**CPU / GPU / TPU / NPU**) deep learning, inference serving, universal reinforcement learning, deep diagnostics, and cross-framework central-hub transpilation framework.

SynOP is organized as a **22-crate acyclic Rust workspace** built around three engineering guarantees:

1. **Compile-Time & Runtime Elimination of NULL / NaN / Inf Bugs**: `#![forbid(unsafe_code)]` across pure-Rust core crates, zero production `.unwrap()`, `DeviceAddr(NonZeroU64)`, domain numeric newtypes (`FiniteF32`, `PositiveF32`, `LogProbF32`), zero-byte phantom typestate `TypedTensor<Finite | MaskSafe | Unverified>`, and affine `VerifiedGrads<'a>`.
2. **SynOP Central Hub Cross-Framework Interoperability (`synop-translate`)**: Hub-and-Spoke architecture (`N -> SynOP Canonical Hub -> N`) bridging PyTorch, HuggingFace `transformers` (20 `config.json` families), JAX (`flax.linen`, `flax.nnx`, pure JAX), and SynOP Rust/Python — with both **Canonical IR + Live Oracle Certification** for static models and **Surgical AST Source Rewriting** for dynamic control-flow code (`if`/`for`/`while`/KV-cache/MoE).
3. **Polyglot Native Parity Across 7 Host Languages**: A single pure-Rust engine exposed across **7 host languages** (**Rust, Python, TypeScript, C99/C++20, C#, Java/Kotlin, Go**) and **4 deployment targets** (**Unreal Engine 5.3+**, **Unity Mono/IL2CPP UPM**, **Android JNI/AAR**, **iOS `cinterop` XCFramework**) with **1,863** C99 FFI symbols, **195** fixed-layout PODs, **31** live post-training & RL trainers (15 RL + 11 Distill/Direct-Reward + 4 Offline Alignment + 1 Supervised SFT), **122** Go cgo verified C99 FFI symbols (incl. `subcubic_evt.go`), and **`synop-translate`** Hub parity.

---

## Documentation Map

### Interactive Website, Offline Handbook & AI-Readable Documents

Regenerate all developer site pages and zero-drift AI artifacts directly from source via `python3 scripts/build_docs.py --verify`:

| Artifact | Audience | Description |
| :--- | :--- | :--- |
| [docs/site/index.html](site/index.html) | Developers (Web) | Interactive Docs Website (dark/light mode, `Ctrl/Cmd+K` search, 7-language quickstarts, 1,863-symbol C99 FFI / API Explorer, auto-deployed to GitHub Pages) |
| [SynOP-Handbook.html](dist/SynOP-Handbook.html) | Developers (Offline / PDF) | Self-contained single-file reference handbook ready for offline reading or browser Print → PDF |
| [llms.txt](../llms.txt) | AI Agents (`llmstxt.org`) | Concise top-level AI agent entry index |
| [llms-full.txt](../llms-full.txt) | LLMs (Full Context) | Complete single-file LLM context combining all 10 guides, concept guides, 22 crates, 31 trainers & 58 Hub rewrite rules |
| [synop-api-catalog.json](dist/synop-api-catalog.json) | AI / Tooling (JSON) | Zero-drift machine-readable catalog extracted directly from source (22 crates, 63 core ops, 1,863 C99 FFI symbols, 195 PODs, 31 trainers, 58 rewrite ops) |
| [synop-rag-chunks.jsonl](dist/synop-rag-chunks.jsonl) | RAG / Vector DBs | Section-level pre-chunked JSONL documentation with stable URLs & token estimates |

### Developer Guides (`docs/guides/`) & Core Concepts (`docs/concepts/`)

| Guide | Scope | Key Modules & Crates |
| :--- | :--- | :--- |
| [01 — Getting Started & Build Matrix](guides/01-getting-started.md) | Toolchains, quickstart examples, build/test/packaging commands across all 7 host languages & engines | All 22 crates, `maturin`, `npm`, `CMake`, `dotnet`, `Gradle`, `go` |
| [02 — Safety & Numeric Integrity](guides/02-safety-and-numeric-integrity.md) | Physical NULL exclusion, NaN/Inf type-level prevention, `TypedTensor<S>`, `DeviceNumericStatus`, `VerifiedGrads` | `synop-dtype`, `synop-hal`, `synop-compute`, `synop-nn` |
| [03 — Core Stack: HAL, Compute, NN & Domains](guides/03-core-stack-compute-nn-domains.md) | 13-row OS PAL, CUDA L2 persistence pinning, FlashAttention 1–4, GGUF/Group-INT4/FP8 linear, GDP/AdaLN/Adaptive-Delta loop ops, NAVER DLoop drafter, Distributed Mesh/FSDP2, Tiered JIT, Autograd, NN, SNN, GNN, Vision, Audio, 3D | `synop-hal`, `synop-compute`, `synop-dist`, `synop-graph`, `synop-tensor`, `synop-io`, `synop-math`, `synop-nn`, `synop-vision`, `synop-audio`, `synop-3d` |
| [04 — Models & High-Throughput Serving](guides/04-models-and-serving.md) | 31+ built-in model families, Dynamic Block-Sparse Paged KV, Prefix Radix Cache, Multi-LoRA, `UnifiedRuntimeHub`, `CapturedGraphExec` buckets, `SKV1` TCP KV transfer, Calibrated Decision Runtime, Looped KV/TPS Acceleration & Multimodal Streaming/Video/ASR/RTC Runtimes | `synop-model`, `synop-serve`, `synop-io` |
| [05 — Universal RL & Post-Training](guides/05-universal-rl-and-post-training.md) | All 31 live post-training & RL trainers (15 RL + 11 Distill/Direct-Reward + 4 Alignment + 1 SFT: RLVR, CascadeRL, GRPO-Guard, MeanFlow, Shortcut/SCFM, ASR Consistency, CausVid, ReinFlow, FQL, RLCD & Depth Distillation) & masked surrogates | `synop-framework` |
| [06 — Deep Diagnostics Suite](guides/06-deep-diagnostics-suite.md) | `JacobianLens` (exact Jacobi SVD + Hutchinson/Rayleigh-Ritz), 4-mode `GradientChecker` (incl. Richardson 4th & $O(1)$ Adjoint), `NormChecker`, `DiagnosticsSuite` (JSON/Markdown/SVG-HTML/Jupyter) | `synop-inspect` |
| [07 — SynOP Central Hub Transpiler & Source Rewriter](guides/07-synop-central-hub-transpiler.md) | Hub-and-Spoke `SynopCanonicalModel`, `DialectVerifier`, 20 HF families, `WeightTranslator`, `HubOracle`, 7-target `CodeEmitter`, Hybrid `RewriteRegistry` & Surgical AST `SourceRewriter` | `synop-translate`, `python/synop/translate/` |
| [08 — Polyglot Interop & Game/Mobile Engines](guides/08-polyglot-interop-and-engines.md) | Rust, Python (`PyO3`), TypeScript (`N-API v9`), C99/C++20, Unreal Engine 5.3+, C#/Unity UPM IL2CPP, Java 23 Panama FFM, Kotlin Multiplatform, Go (`cgo`), Android AAR, iOS XCFramework | `synop-ffi`, `synop-node`, `src/python/`, `cpp/`, `csharp/`, `unity/`, `unreal/`, `jvm/`, `go/`, `ios/` |
| [09 — What Is HAL? Hardware Abstraction Layer](guides/09-what-is-hal-and-hardware-abstraction.md) | Runtime `dlopen` OS PAL, zero-NULL `DeviceBacking`, CPU/CUDA/ROCm/Metal/Vulkan/TPU & OOT NPU | `synop-hal` |
| [10 — Model I/O (GGUF & Safetensors), HF Accelerate & Benchmarks](guides/10-model-io-hf-acceleration-and-benchmarks.md) | Primary **GGUF** & **Safetensors** I/O (subordinate `.pt`/`.pth`/`.bin`/`.h5` import), `synop.accelerate`, hardware-agnostic `accel()`, 470+ PyTorch APIs, CPU thread control & 7-Gen NVIDIA HW benchmarks | `synop-io`, `python/synop/hf_loader.py`, `python/synop/accelerate.py`, `python/synop/ops/` |
| [Concept — Native CUTLASS 3.x Engine (CuTe + PVT/EVT) & SubCubic-LLM (`arXiv:2612.40290`)](concepts/cutlass-cute-evt-and-subcubic-llm.md) | Pure-Rust `CuteLayout`/`SwizzleAtom`/`TiledMmaAtom`/`MainloopSchedule`, composable PVT/EVT (`PrologueVisitor`, `EpilogueNode`, `EvtPlan`, `evt_matmul`), NVRTC `subcubic_sw.cu`, Strassen–Winograd $\mathcal{K}_1+6\times\mathcal{K}_4$ & SwiGLU fusion, TP `SubCubicCommQueue` overlap, and 4-state `SubCubicWeightKvController` dyadic eviction | `synop-compute`, `synop-dist`, `synop-serve`, `synop-ffi` |
| [Concept — Calibrated System-1 Decisions & RLCD](concepts/calibrated-decisions-and-rlcd.md) | `CandidateSuffixTrie`, `DecisionPrimitive` (`Binary`/`Choice`/`OrdinalScore`), `ECE`/`MCE`/`Brier`/`NLL`, Newton-Raphson `TemperatureScaler`, `EscalationPolicy`, `ProperScoringRule`, `tree_path_calibrated_step` | `synop-serve::exec::decision`, `synop-framework::rl::calibrated_decision` |
| [Concept — Looped Models & DLoop Acceleration](concepts/looped-models-and-dloop-acceleration.md) | CUDA L2 Pinning (`StreamL2PinGuard`), `gated_deltaproduct_recurrence` / `adaln_rmsnorm` / `adaptive_delta_state_update`, NAVER DLoop (`DLoopSpeculativeDrafter<D>`), `RecurrentKvCacheMode::{PerLoop, LastLoop}`, CDB / LoopFold / LoopCache, `DepthDistillationTrainer` & Dory 2.0 | `synop-hal`, `synop-compute`, `synop-nn`, `synop-serve::exec::cross_loop`, `synop-framework::distill` |
| [Concept — Multimodal, Looped Diffusion, Intern-S2-Mobius & Physical AI](concepts/multimodal-looped-diffusion-and-physical-ai.md) | 6-domain framework: Diffusion (`MeanFlow`, `Shortcut/SCFM`, `GRPO-Guard`, `TaylorSeer`, `Sage`), Looped Diffusion (`LoopedDiTBlock`, `DualLoopStateCarry`, `LatentCycleShift`), `Intern-S2-Mobius` (`SharedMemoryFfnPool`, `ViR`/`HiCo`/`DvD`/`CascadeRL`), Streaming ASR (`TDT`, `Ergodic`, `DelayedStreams`, `-WER`), Video/World (`Radial`, `SVG2`, `FramePack`, `CausVid`), Physical AI (`FAST DCT`, `RTC`, `AsyncDualSystemCoordinator`, `V-JEPA 2`, `ReinFlow`, `FQL`) | `synop-hal`, `synop-compute`, `synop-nn`, `synop-vision`, `synop-audio`, `synop-serve`, `synop-framework` |

### Research Paper-to-Object Encyclopedia (`316` Unique Papers · `365` Volume Citations · `2,092` Live Rust Symbols)

| Volume | Scope & Verified Research Coverage | Primary Crates & Boundaries |
| :--- | :--- | :--- |
| [**Master Catalog — Research Paper & Implementation Object Encyclopedia**](concepts/papers-research-catalog.md) ([KO](i18n/ko/concepts/papers-research-catalog.md)) | Clickable 6-volume directory, Layer-by-Layer (`Foundation` → `L0`–`L6` → `Interop 7 Languages` → External `SynOP-Serve`) quick lookup matrix & vertical genealogy map (**316 unique verified papers**, **2,092 live Rust symbols**) | All 22 SynOP crates + 7 languages + external `SynOP-Serve` |
| [Vol. 1 — Attention, Sequence Mixing, Long-Context KV Compression & Sparse/Quantized Compute](concepts/papers-attention-kv-and-sequence-mixing.md) ([KO](i18n/ko/concepts/papers-attention-kv-and-sequence-mixing.md)) | **66** verified papers → **250+** cataloged objects: FlashAttention 1–4, MLA/GQA/RoPE/YaRN, NSA/DSA/Sage/Radial/SVG2, Paged/Radix/StreamingLLM/SnapKV/Quest/TurboQuant/QJL, Mamba 1–2/DeltaNet/GDN/DeltaProduct/RWKV-7/TTT/Titans, mHC/Raon-mHC/Engram/H-Net, MoE & `SE(3)` IPA | `synop-compute`, `synop-nn`, `synop-serve`, `SynOP-Serve` |
| [Vol. 2 — Looped Transformers, Intern-S2-Mobius, Dory 2.0, Discrete Diffusion LMs & Self-Speculative Serving](concepts/papers-looped-models-mobius-and-speculative.md) ([KO](i18n/ko/concepts/papers-looped-models-mobius-and-speculative.md)) | **35** verified papers & hardware specs → **116** verbatim objects: CUDA L2 pinning, ACT/Huginn/Ouro/Dory 2.0, Householder DeltaProduct, AdaLN-RMSNorm, `Intern-S2-Mobius`, Looped-DiT, MDLM/LLaDA/BD3-LM/TiDAR, Medusa/EAGLE 1–3/DFlash/DSpark/NAVER DLoop, CDB/LoopFold/LoopCache & Elastic Depth Distillation | `synop-hal`, `synop-compute`, `synop-nn`, `synop-serve`, `synop-framework::distill`, `SynOP-Serve` |
| [Vol. 3 — Image Diffusion, Flow Matching, Video Generation, Vision/3D & Interactive World Models](concepts/papers-diffusion-flow-video-and-world-models.md) ([KO](i18n/ko/concepts/papers-diffusion-flow-video-and-world-models.md)) | **65** verified papers: Flow Matching, MeanFlow/SCFM/sCM/DMD2, TeaCache/TaylorSeer, ReFL/Diffusion-DPO/Flow-GRPO/GRPO-Guard, DiT/MMDiT/Wan/Radial/SVG2, Diffusion Forcing/CausVid/Self-Forcing/FramePack, InternVL3.5 (ViR/DvD/Cascade RL), InternVideo2.5/3 (HiCo), V-JEPA 2-AC/DreamerV3 & 3DGS/Instant-NGP | `synop-compute`, `synop-nn`, `synop-vision`, `synop-3d`, `synop-serve`, `synop-framework`, `SynOP-Serve` |
| [Vol. 4 — Speech Recognition (ASR), Streaming Duplex Audio & Physical AI / Robotics VLA & WAM](concepts/papers-speech-audio-and-physical-ai-vla.md) ([KO](i18n/ko/concepts/papers-speech-audio-and-physical-ai-vla.md)) | **59** verified papers: GLA/FGLA, CTC/RNN-T/Conformer/Parakeet-TDT, Moonshine v2 Ergodic & Offline-Streaming Consistency, RVQ/FSQ/Moshi Delayed Streams & CoW Barge-In, $\pi_0/\pi_{0.5}$/Helix/FAST DCT/RTC/200 Hz Dual-System VLA, V-JEPA 2 WAM, ReinFlow & Flow Q-Learning (FQL) | `synop-compute`, `synop-audio`, `synop-nn`, `synop-serve`, `synop-framework`, `synop-ffi`, `SynOP-Serve` |
| [Vol. 5 — Universal RL (All 31 Live Trainers), Preference Alignment, Knowledge/Depth Distillation & RLCD](concepts/papers-rl-alignment-distillation-and-rlcd.md) ([KO](i18n/ko/concepts/papers-rl-alignment-distillation-and-rlcd.md)) | **66** verified references across all **31** live Layer-6 trainers (`supervised::` 1 + `alignment::` 4 + `distill::` 11 + `rl::` 15), GAE/GRPO/DAPO/CISPO/GSPO/Schulman KL kernels, and closed-loop Layer 5–6 Calibrated Decisions & RLCD | `synop-serve::exec::decision`, `synop-framework`, `synop-ffi` |
| [Vol. 6 — Core Numerics, Low-Bit Quantization, CUTLASS 3.x CuTe/EVT, SubCubic-LLM, Autograd/JIT, Optimizers, FSDP2, Scientific/GNN/SNN & Diagnostics](concepts/papers-numerics-quant-distributed-and-domains.md) ([KO](i18n/ko/concepts/papers-numerics-quant-distributed-and-domains.md)) | **74** verified papers → **488+** substrate objects: IEEE-754 SoftFloat, 26 quant codecs, native CUTLASS 3.x CuTe/EVT & SubCubic-LLM (`arXiv:2612.40290`), Philox4x32, Riemannian manifolds/linalg, dual AD & SSA JIT, 13 optimizers (Muon/AdamW/Lion/L-BFGS), FSDP2/HSDP, GNN/SNN/FNO/PINN, `JacobianLens`/CKA/SQNR & Hub Transpiler | `synop-dtype`, `synop-compute`, `synop-math`, `synop-tensor`, `synop-graph`, `synop-dist`, `synop-nn`, `synop-serve`, `synop-inspect`, `synop-io`, `synop-translate` |

### Per-Language Manuals & Runnable Examples (All 7 Zero-Dependency Host Languages)

| Language | Zero-Dep Guarantee | Runnable Example(s) | Platform Manual (KO / EN) | Architecture Spec |
| :--- | :--- | :--- | :--- | :--- |
| **Rust 1.85+** | 20 core/FFI/xtask crates `ZERO_EXT` | [examples/looped_quant_decision_dloop.rs](../examples/looped_quant_decision_dloop.rs) · [examples/mnist_train.rs](../examples/mnist_train.rs) | [Rust (KO)](i18n/ko/tutorials/platforms/rust.md) · [08 Interop (EN)](guides/08-polyglot-interop-and-engines.md) | [00-constitution.md](architecture/00-constitution.md) |
| **Python 3.11+** | 0 NumPy / 0 PyTorch / 0 SciPy | [examples/python/cutlass_evt_subcubic_quickstart.py](../examples/python/cutlass_evt_subcubic_quickstart.py) · [examples/python/multimodal_6domains_quickstart.py](../examples/python/multimodal_6domains_quickstart.py) · [examples/python/05_quant_decision_looped_dloop.py](../examples/python/05_quant_decision_looped_dloop.py) | [Python (KO)](i18n/ko/tutorials/platforms/python.md) · [08 Interop (EN)](guides/08-polyglot-interop-and-engines.md) | [06-component-architecture.md](architecture/06-component-architecture.md) |
| **TypeScript / Node 20+** | 0 runtime npm deps (`Node-API v9`) | [examples/typescript/looped_decision_dloop.ts](../examples/typescript/looped_decision_dloop.ts) · [examples/typescript/minimal_inference.ts](../examples/typescript/minimal_inference.ts) | [TypeScript (KO)](i18n/ko/tutorials/platforms/typescript-node.md) · [08 Interop (EN)](guides/08-polyglot-interop-and-engines.md) | [05-deployment-architecture.md](architecture/05-deployment-architecture.md) |
| **C99 & C++20 / UE5** | 0 external C/C++ libs (`-fno-exceptions`) | [examples/cpp/c99_quickstart.c](../examples/cpp/c99_quickstart.c) · [examples/cpp/cpp20_quant_decision_dloop.cpp](../examples/cpp/cpp20_quant_decision_dloop.cpp) | [C++20 / C99 (KO)](i18n/ko/tutorials/platforms/cpp-and-c99.md) · [08 Interop (EN)](guides/08-polyglot-interop-and-engines.md) | [03-model-serve-translate.md](architecture/03-model-serve-translate.md) |
| **C# / .NET 8 / Unity** | 0 NuGet runtime packages (`netstandard2.1`) | [examples/csharp/Program.cs](../examples/csharp/Program.cs) · [examples/unity/SynopTextureClassifier.cs](../examples/unity/SynopTextureClassifier.cs) | [C# / .NET (KO)](i18n/ko/tutorials/platforms/csharp-dotnet.md) · [08 Interop (EN)](guides/08-polyglot-interop-and-engines.md) | [11-csharp-unity-interop.md](architecture/11-csharp-unity-interop.md) |
| **Java 23 / Kotlin (KMP)** | 0 runtime JARs (Panama FFM) | [examples/java/SynopQuickstart.java](../examples/java/SynopQuickstart.java) | [Java 23 / Kotlin (KO)](i18n/ko/tutorials/platforms/java-and-kotlin.md) · [08 Interop (EN)](guides/08-polyglot-interop-and-engines.md) | [12-java-kotlin-mobile-interop.md](architecture/12-java-kotlin-mobile-interop.md) |
| **Go 1.22+ (cgo)** | 0 external Go modules (`go.mod`) | [go/examples/quickstart/main.go](../go/examples/quickstart/main.go) | [Go 1.22+ (KO)](i18n/ko/tutorials/platforms/go.md) · [08 Interop (EN)](guides/08-polyglot-interop-and-engines.md) | [13-go-cgo-interop.md](architecture/13-go-cgo-interop.md) |

### Architecture & UML Reference (`docs/architecture/`)

For formal system invariants (`INV-1`..`INV-9`), Architecture Decision Records (`ADR-001`..`ADR-019`), CI governance gates (`GATE-01`..`GATE-10`), and **413 PlantUML sources / 414 rendered PNG diagrams** across Architecture (`6+1`), Deployment (`16`), Component (`28`), Object (`73`), Sequence (`71`), and Class (`219` views · `2,012` concrete types):

- [Architecture Documentation Index](architecture/README.md)
- [00 — System Constitution & ADRs](architecture/00-constitution.md)
- [05 — Deployment Architecture (16 Views)](architecture/05-deployment-architecture.md)
- [06 — Component Architecture (28 Views)](architecture/06-component-architecture.md)
- [07 — Cross-Platform OS PAL (13-Row Matrix)](architecture/07-cross-platform-pal.md)
- [08 — Object Architecture (73 Atomic Views)](architecture/08-object-architecture.md)
- [09 — Sequence Architecture (71 Atomic Views)](architecture/09-sequence-architecture.md)
- [10 — Class Architecture (219 Atomic Views · 2,012 Types)](architecture/10-class-architecture.md)
- [11 — C# / Unity IL2CPP Interop Blueprint](architecture/11-csharp-unity-interop.md)
- [12 — Java / Kotlin / Android / iOS Interop Blueprint](architecture/12-java-kotlin-mobile-interop.md)
- [13 — Go 1.22+ cgo Interop Blueprint](architecture/13-go-cgo-interop.md)

---

## 22-Crate Workspace Dependency DAG

```mermaid
flowchart TD
    subgraph Foundation["Foundation (no_std, 0 external crates)"]
        DT["synop-dtype"]
        OS["synop-opschema"]
        XT["synop-xtask (6-lang codegen)"]
        OS --> DT
    end

    subgraph L0["Layer 0 — Hardware & OS Abstraction"]
        HAL["synop-hal (13-row PAL, CPU/GPU/TPU/NPU)"]
        HAL --> DT
    end

    subgraph L1["Layer 1 & 1.5 — Compute, Distributed & Graph JIT"]
        CMP["synop-compute"]
        DIST["synop-dist"]
        GRP["synop-graph"]
        CMP --> HAL
        CMP --> OS
        DIST --> CMP
        GRP --> CMP
    end

    subgraph L2["Layer 2 — Standalone Tensor & Zero-Pickle IO"]
        TEN["synop-tensor"]
        IO["synop-io"]
        TEN --> CMP
        IO --> CMP
    end

    subgraph L3["Layer 3 — Autograd, NN, Domains & Deep Diagnostics"]
        AG["synop-math"]
        NN["synop-nn"]
        VIS["synop-vision"]
        AUD["synop-audio"]
        TD["synop-3d"]
        INS["synop-inspect (Deep Diagnostics)"]
        AG --> CMP
        NN --> AG
        NN --> IO
        VIS --> NN
        AUD --> NN
        TD --> NN
        INS --> CMP
    end

    subgraph L456["Layers 4–6 — Models, Serving & Universal RL"]
        MOD["synop-model"]
        SRV["synop-serve"]
        FW["synop-framework (31 Live Trainers: 15 RL + 11 Distill + 4 Align + 1 SFT)"]
        MOD --> NN
        SRV --> MOD
        FW --> NN
        FW --> INS
    end

    subgraph Interop["Interop Axes 1 & 2"]
        TR["synop-translate (Central Hub Transpiler)"]
        FFI["synop-ffi (1,863 C99 Symbols, 195 PODs)"]
        NODE["synop-node (Node-API v9)"]
        FAC["synop (Root Facade + PyO3)"]
        TR --> MOD
        TR --> INS
        FFI --> FW
        NODE --> FW
        FAC --> TR
        FAC --> FW
    end
```

---

## Recommended Reading Paths

- **New to SynOP?** Start with [01 — Getting Started](guides/01-getting-started.md) → [02 — Safety & Numeric Integrity](guides/02-safety-and-numeric-integrity.md).
- **Migrating models between PyTorch, HuggingFace, JAX/Flax, and SynOP?** Read [07 — SynOP Central Hub Transpiler & Source Rewriter](guides/07-synop-central-hub-transpiler.md).
- **Debugging gradients, Jacobians, or training stability?** Read [06 — Deep Diagnostics Suite](guides/06-deep-diagnostics-suite.md).
- **Training RL / RLVR / Diffusion / Video / Audio-LM / Physical AI / Robotics policies?** Read [05 — Universal RL & Post-Training](guides/05-universal-rl-and-post-training.md).
- **Building System-1 calibrated classifiers, escalators, or RLCD trainers?** Read [Calibrated System-1 Decisions & RLCD](concepts/calibrated-decisions-and-rlcd.md).
- **Accelerating looped transformers, Dory 2.0, NAVER DLoop speculation, or Elastic Depth Distillation?** Read [Looped Models & DLoop Acceleration](concepts/looped-models-and-dloop-acceleration.md).
- **Building Multimodal, Looped Diffusion, Intern-S2-Mobius, Streaming ASR, Video/World Models, or 200 Hz Physical AI VLA systems?** Read [Multimodal, Looped Diffusion, Intern-S2-Mobius & Physical AI](concepts/multimodal-looped-diffusion-and-physical-ai.md).
- **Accelerating GEMMs & TP communication with native CuTe/EVT & Strassen–Winograd SubCubic-LLM?** Read [Native CUTLASS 3.x Engine (CuTe + PVT/EVT) & SubCubic-LLM](concepts/cutlass-cute-evt-and-subcubic-llm.md).
- **Tracing primary ML/AI research papers directly to verified Rust structs, kernels & trainers?** Start with the [**6-Volume Research Paper-to-Object Encyclopedia (316 Unique Papers · 2,092 Live Symbols)**](concepts/papers-research-catalog.md).
- **Embedding SynOP in C++, Unreal Engine 5, Unity, Android, iOS, Go, or TypeScript?** Read [08 — Polyglot Interop & Game/Mobile Engines](guides/08-polyglot-interop-and-engines.md).
