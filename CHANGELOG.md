# Changelog

All notable changes to **SynOP** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and SynOP adheres to Semantic Versioning (with pre-release tags for initial unstable polyglot distributions).

## [0.1.0] — Unstable / Alpha (2026-12-26)

Initial public unstable/alpha release of **SynOP**: a pure Rust-native, multi-hardware deep learning, universal reinforcement learning, and cross-framework interoperability platform.

> **Versioning note:** Rust crates (`crates.io`), Python wheels (`synop-rs` on PyPI), and the C99/C++20 CMake SDK publish as `0.1.0`. Pre-release polyglot bindings on npm (`@synop-rs/synop`), NuGet (`SynOP`), Maven (`rs.synop:synop-java`), and Go (`github.com/synop-rs/SynOP/go`) publish under `0.1.0-alpha.1` (tag `go/v0.1.0-alpha.1` for the Go submodule).

### Architecture — 22-Crate Rust Workspace
- **Foundation & Hardware Abstraction**: `synop-dtype`, `synop-opschema`, `synop-hal`, `synop-xtask`.
- **Compute, Distributed & Graph IR**: `synop-compute`, `synop-dist`, `synop-tensor`, `synop-graph`, `synop-math`, `synop-io`.
- **Neural Layers & Modalities**: `synop-nn`, `synop-vision`, `synop-audio`, `synop-3d`, `synop-inspect`.
- **Models, Serving, Frameworks & Transpiler**: `synop-model`, `synop-serve`, `synop-framework`, `synop-translate`.
- **Unified Facade & Native FFI**: `synop` (root crate + PyO3), `synop-ffi` (ISO C99 ABI), `synop-node` (Node-API v9).

### Native Kernels — CUTLASS 3.x & SubCubic-LLM (`arXiv:2612.40290`)
- **CUTLASS 3.x CuTe + PVT/EVT**: Involutive CuTe shared-memory `Swizzle<B, M, S>` offset primitives and composable Epilogue Visitor Tree (`EvtMatmul`) supporting `None`, `ReLU`, `GELU`, `SiLU`, and `SwiGLU` interleaved activations with optional bias, residual scaling, and IEEE BF16 rounding.
- **SubCubic-LLM (`arXiv:2612.40290`)**: Plan selector (`SubCubicSelectPlan`) with Strassen-Winograd recursion (`SW-1` / `SW-2`), FP8 E4M3 / BF16 precision modes, permutation toggles, `SubCubicMatmul`, fused `SubCubicMatmulSwigluFused`, and `SubCubicDyadicEvictionOrder` for dyadic KV-cache eviction.
- **Quantized & Fused Decode Ops**: FP8 E4M3 quantization/scaled linear, GGUF `Q4_K` / `Q8_0` pack/dequantize/linear, group INT4 linear, fused residual RMSNorm, and fused SiLU-mul.

### 6-Domain Multimodal, Looped Reasoning & Physical AI Frameworkization
- **Video & Multimodal Sparse/Quantized Attention**: Hierarchical $O(N \log N)$ Radial Spatiotemporal Attention, SVG2 semantic block-sparse attention, and SageAttention SmoothQuant.
- **Speech Transducer (TDT)**: Token-and-Duration Transducer forward loss and greedy decoding.
- **Robotics, Action Chunking & Looped Diffusion**: FAST DCT action-chunk encode/decode, Real-Time Chunking (RTC) prefix inpainting/blending, and Latent Cycle Shift frame scheduling.
- **Hybrid-Loop & Looped Reasoning**: Dory 2.0 Householder Gated Delta Product (`GDP`) recurrence, AdaLN-RMSNorm, Adaptive Delta State updates, recurrent KV-cache `LastLoop` / `PerLoop` slot policies, NAVER DLoop confidence gating (`SumLogProb`, `MeanLogProb`, `ProductProb`), and model-agnostic Elastic Depth Distillation (`Ladder` / `TopTeacher` across Forward KL, Reverse KL, Jensen-Shannon, and Skew KL).
- **Multimodal Distillation & Physical AI RL**: MeanFlow one-step distillation, Shortcut SCFM, GRPO-Guard regulated importance ratios, negative WER (`-WER`) reward, ReinFlow step loss, and Flow Q-Learning (`FQL`).

### Training & Universal RL — 31 Live Trainers
- **31 verified live trainers** spanning supervised pretraining, SFT, LoRA/QLoRA, multimodal/video/audio/3D training, calibrated decision/escalation training, Elastic Depth Distillation, MeanFlow/Shortcut distillation, and universal RLVR/alignment (`GRPO`, `GRPO-Guard`, `PPO`, `CISPO`, `GSPO`, `DPO`, `RLCD`, `ReinFlow`, `FQL`).
- **Type-Guided Numerical Safety**: `FiniteTensor`, `MaskSafeTensor`, purifying `SoftmaxMaskSafe`, 4-byte `NumericStatus` latch inspection, and fused `ClipAndVerifyGrads`.

### C99 ABI & 7-Language Polyglot Parity
- **ISO C99 FFI Surface**: **1,863 C99 FFI symbols** and **195 POD structs** with thread-safe `PanicFirewall` error propagation.
- **7 First-Class Host Languages**:
  1. **Rust** (`synop` + 21 workspace crates)
  2. **Python 3.11–3.13** (`synop-rs`, PyO3 + maturin)
  3. **TypeScript / Node.js 20+** (`@synop-rs/synop`, Node-API v9)
  4. **C# / .NET 8 + Unity** (`SynOP`, `netstandard2.1` / IL2CPP AOT + `net8.0` P/Invoke)
  5. **Java 23+** (`rs.synop:synop-java`, zero-JNI Panama FFM)
  6. **C99 / C++20 + Unreal Engine 5.3+** (`synop_cpp` CMake SDK, strict `-fno-exceptions -fno-rtti` support)
  7. **Go 1.22+** (`github.com/synop-rs/SynOP/go`, zero-dependency `cgo`)
- **Central Hub Transpiler (`synop-translate`)**: HuggingFace config ingestion, `DialectVerifier` purification, 7-dialect `WeaveAll`, weight remap plans, layout conversions, numerical equivalence oracle, and live hub certification.

### Documentation & Architecture Knowledge Base
- **316-paper encyclopedia** covering kernel, architecture, serving, multimodal, and RL foundations.
- **413 PlantUML architecture diagrams** documenting all 22 crates, dataflows, and FFI boundaries.

### License
- Released under the **MIT + NO CLAUDE License (`MITNC-1.0`)** — see [`LICENSE`](LICENSE).
