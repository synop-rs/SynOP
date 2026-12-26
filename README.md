<p align="center">
  <img src="https://raw.githubusercontent.com/synop-rs/SynOP/main/SynOP_logo.png" alt="SynOP — Rust-Native Multi-Hardware Neural Framework" width="280" />
</p>

<h1 align="center">SynOP</h1>

<p align="center">
  <strong>Pure Rust-Native Multi-Hardware (CPU / GPU / TPU / NPU) Deep Learning, Serving, Universal RL &amp; Cross-Framework Central Hub</strong>
</p>

<p align="center">
  <a href="https://crates.io/crates/synop"><img src="https://img.shields.io/crates/v/synop.svg" alt="Crates.io" /></a>
  <a href="https://pypi.org/project/synop-rs/"><img src="https://img.shields.io/pypi/v/synop-rs.svg" alt="PyPI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MITNC--1.0%20(MIT%20%2B%20No%20Claude)-blue.svg" alt="License: MITNC-1.0 (MIT + No Claude)" /></a>
  <img src="https://img.shields.io/badge/rust-1.75%2B-orange.svg" alt="Rust 1.75+" />
  <img src="https://img.shields.io/badge/C%2B%2B-20%20(-fno--exceptions)-00599C" alt="C++20 -fno-exceptions" />
  <img src="https://img.shields.io/badge/TypeScript-Node--API%20v9-3178C6" alt="TypeScript Node-API v9" />
  <img src="https://img.shields.io/badge/C%23%20%2F%20Unity-netstandard2.1%20%2B%20IL2CPP-512BD4" alt="C# / Unity netstandard2.1 + IL2CPP" />
  <img src="https://img.shields.io/badge/Java%20%2F%20Kotlin-Panama%20FFM%20%2B%20Android%20%2B%20iOS-7F52FF" alt="Java / Kotlin / Android / iOS Verified" />
  <img src="https://img.shields.io/badge/Go-1.22%2B%20cgo-00ADD8" alt="Go 1.22+ cgo" />
</p>

---

**SynOP** is a pure-Rust multi-hardware deep learning, inference serving, universal reinforcement learning, calibrated System-1 decision, deep diagnostics, and cross-framework central-hub transpilation framework engineered around **compile-time elimination of NULL, NaN, and Inf bugs**, **zero-dependency OS/accelerator abstraction**, and **polyglot native parity** across **7 host languages** (**Rust, Python, TypeScript, C99/C++20, C#/Unity, Java 23/Kotlin, Go**) plus **Unreal Engine 5, Android, and iOS**.

> **Developer Docs Site & AI Documents**:
> - **Interactive Docs Portal**: `python3 scripts/build_docs.py --verify` → open [docs/site/index.html](docs/site/index.html) (with `Ctrl+K` search, 7-language tabs, and interactive 1,863-symbol C99 FFI / API Explorer; auto-deployed via [.github/workflows/docs.yml](.github/workflows/docs.yml))
> - **Offline Single-File Handbook (PDF-Ready)**: [docs/dist/SynOP-Handbook.html](docs/dist/SynOP-Handbook.html)
> - **AI-Readable Standard Files**: [llms.txt](llms.txt) · [llms-full.txt](llms-full.txt) · [synop-api-catalog.json](docs/dist/synop-api-catalog.json) · [synop-rag-chunks.jsonl](./docs/dist/synop-rag-chunks.jsonl)
> - **Markdown Manual, Concept Guides & 6-Volume Research Encyclopedia**: [docs/README.md](docs/README.md) · [**Research Paper-to-Object Encyclopedia (316 Unique Papers · 6 Volumes · 2,092 Live Symbols)**](docs/concepts/papers-research-catalog.md) · [Native CUTLASS 3.x (CuTe + EVT) & SubCubic-LLM](docs/concepts/cutlass-cute-evt-and-subcubic-llm.md) · [Calibrated Decisions & RLCD](docs/concepts/calibrated-decisions-and-rlcd.md) · [Looped Models & DLoop Acceleration](docs/concepts/looped-models-and-dloop-acceleration.md) · [Multimodal, Looped Diffusion, Intern-S2-Mobius & Physical AI](docs/concepts/multimodal-looped-diffusion-and-physical-ai.md)

---

## Core Design Pillars

- **Rust Type-Level Safety Architecture (NULL / NaN / Inf Elimination)**:
  - `#![forbid(unsafe_code)]` enforced across pure-Rust core crates; zero production `.unwrap()` across all core crates.
  - Physical NULL exclusion via `DeviceAddr(NonZeroU64)` and `DeviceBacking::{Empty, Allocated}` (`HalError::NullPointer`).
  - Domain scalar newtypes (`FiniteF32`, `FiniteF64`, `PositiveF32`, `NonNegativeF32`, `UnitIntervalF32`, `LogProbF32`) and `clippy.toml` ban on NaN-unsafe `partial_cmp`.
  - Lock-free 4-byte `DeviceNumericStatus` latch, zero-extra-pass affine `VerifiedGrads<'a>` + `Optimizer::step_verified`, and zero-byte `PhantomData` `TypedTensor<Finite | MaskSafe | Unverified>` typestate.
- **Layered 22-Crate Acyclic Workspace**:
  - **Foundation (`no_std`)**: `synop-dtype` (33 `ScalarDType`s including 9× FP8 & F128/C256, 26 block quant schemes, Philox4x32 PRNG), `synop-opschema` (63 SSOT core ops, `synop-xtask` 6-language codegen).
  - **Layer 0 (`synop-hal`)**: 13-row cross-platform OS PAL, Parallel-CPU SIMD/W^X JIT, GPU profiles (`SM70..SM121`: Hopper `wgmma`, Blackwell DC `tcgen05+TMEM`, Blackwell WS `SM120`), real CUDA L2 persistence pinning (`L2CacheCapabilities`, `L2AccessPolicyWindow`, `StreamL2PinGuard`), CUDA/ROCm/Metal/Vulkan/TPU/NPU/OOT.
  - **Layer 1 & 1.5 (`synop-compute`, `synop-dist`, `synop-graph`)**: Native CUTLASS 3.x engine (`CuteLayout`, `SwizzleAtom`, `TiledMmaAtom`, `MainloopSchedule`, composable `PrologueVisitor`/`EpilogueNode`/`EvtPlan`/`evt_matmul`, NVRTC `subcubic_sw.cu`) & **SubCubic-LLM** (`arXiv:2612.40290`: Strassen–Winograd $\mathcal{K}_1 + 6\times\mathcal{K}_4$, outlier-balanced BF16/FP8/FP4 permutation, `PrecomputedWeightInputSums`, `subcubic_matmul_swiglu_fused`, L1.5 `SwOutputDependencyGraph`/`SubCubicTileInterleaver`/`SubCubicCommQueue` TP `AllReduce` overlap), FlashAttention 1–4, native FP8 (`cuBLASLt` TC + `uint4` Vec16 GEMV) / NVFP4 / MXFP4 / NF4 / GGUF (`Q4_0`/`Q8_0`/`Q4_K`/`Q6_K`, `TILE_M=8` prefill) / AutoAWQ-GPTQ `Group-INT4` linear + fused decode micro-ops (`fused_residual_rmsnorm`, `fused_silu_mul`) + hybrid-loop primitives (`gated_deltaproduct_recurrence`, `adaln_rmsnorm`, `adaptive_delta_state_update`) + 6-domain multimodal/physical-AI kernels (`radial_spatiotemporal_attn`, `svg2_semantic_block_sparse_attn`, `sage_smooth_quant_attn`, `tdt_transducer_forward_loss`/`tdt_greedy_decode`, `fast_dct_action_encode`/`decode`), Tiered JIT (`SYNPAOT3`), N-D `DeviceMesh`, `DTensor`, FSDP2/HSDP, TP/SP, CP (`MagiSparse`), PP-1F1B.
  - **Layer 2 (`synop-tensor`, `synop-io`)**: Batched linear algebra (Cholesky/SVD/Eigh/Solve/expm/Newton-Schulz), CSR/CSC/COO/BSR sparse & spatial ops, zero-pickle Safetensors/GGUF v3 mmap & parallel DataLoader.
  - **Layer 3 (`synop-math`, `synop-nn`, `synop-vision`, `synop-audio`, `synop-3d`, `synop-inspect`)**: Pure-Rust Mathematical Computing & Optimization Core (`synop-math`: `algebra/` finite fields·`SO3`/`SE3`·Cholesky/LU/QR/Eigen, `geometry/` Metric/Hodge/4-index Riemann·Sectional curvature·`PoincareBall`·`StiefelManifold`, `analysis/` Domain/Norms/4th-order PDE ops/Adaptive Simpson, `probability/` `Categorical`/`Normal`/`Dirichlet`·batched `ProbabilityEngine`, `math_hierarchy/` 5-branch `MathSpace`/`MathEngine`/`MathBridge`, `math_domain/` `MathTensor<S>`·`AnalyticScope`·`MathDomainController`, mechanically verified by **41 Lean 4 v4.33.1 theorems with `0 sorry`** in `verification/math_domains/`), Reverse Tape + Forward Dual/JVP/HVP + Implicit IFT + Neural ODE Adjoint, 12 optimizers (`AdamW`/`Muon`/`L-BFGS`/`Lion`/etc.), MLA/GQA/LinearAttn/MoE/mHC-Raon/Engram/H-Net/Diffusion/Looped Diffusion (`FlowMapConditioner`, `LoopedDiTBlock`, `DualLoopStateCarry`, `LatentCycleShiftSchedule`, `TaylorSeerForecaster`, `RtcChunkStitcher`) + `Intern-S2-Mobius` decoupled reasoning (`SharedMemoryFfnPool`, `MobiusBackwardResidual`, `MobiusDecoupledBlock`) + Speculative Drafters (incl. NAVER AI Lab **DLoop** `DLoopSpeculativeDrafter<D>` & `compute_dloop_loop_aware_loss`), SNN full-stack (`LIF`/`PLIF`/`ALIF`/`AELIF`/`Izhikevich`/Spikformer/E-Prop/STDP), GNN, Vision (`VisualResolutionRouter` ViR, `HierarchicalVideoCompressor` HiCo, `Vjepa3dPredictorBlock`), Audio (`STFT`/`LogMel`/`MFCC`/`Conformer`/`RNN-T`/`TdtTransducerHead`/`ErgodicSlidingWindowEncoder`/`DelayedStreamsCodecAdapter`/`RVQ`/`FSQ`), 3DGS/Instant-NGP HashGrid NeRF/PointNet++, and **Deep Diagnostics Suite** (`JacobianLens` exact Jacobi SVD + matrix-free Hutchinson/Rayleigh-Ritz dynamical isometry, 4-mode `GradientChecker` incl. Richardson 4th & $O(1)$ VJP-JVP Adjoint, `NormChecker` multi-norm/spectral/FP8-BF16 headroom/Welford spike alerts, zero-dep JSON/Markdown/SVG-HTML `DiagnosticsSuite` & `DiagnosticsCallback`).
  - **Layers 4–6 (`synop-model`, `synop-serve`, `synop-framework`)**: 31+ built-in model families, CoW runtime state, multilingual BPE/WordPiece/Unigram tokenizers, Continuous Batching + Dynamic Block-Sparse Paged KV (`BlockSparseConfig`, `PagedBlockBounds`) + Prefix Radix Cache + Multi-LoRA + `UnifiedRuntimeHub` + `CapturedGraphExec` `DecodeGraphBucketRunner` + zero-dep `SKV1` TCP KV transfer (`TcpKvTransferBackend`/`Server`) + **SubCubic-LLM KV↔$I^W$ Dynamic Memory Controller** (`SubCubicWeightKvController` 4-state `SubCubicKvIwState` FSM, `dyadic_eviction_order`, `SubCubicRooflineParams` Decode Cubic Cut-Off) + **Layer 5 Calibrated Decision Runtime** (`CandidateSuffixTrie`, `DecisionPrimitive`, `TemperatureScaler`, `EscalationPolicy`) + **Looped KV & Hardware-Aware TPS Acceleration** (`RecurrentKvCacheMode::{PerLoop, LastLoop}`, `ComposableKvCache::rewind_layer_sequence`, `SpecDraftStrategy::{SelfLoopDraft, DLoopConfidenceGated}`, `LoopedL2ResidencyPlanner`, `CrossLoopBatchScheduler`, `DynamicHaltingCompactor`, `ContinuousDepthBatcher`, `LoopFoldPlanner`, `LoopCacheCycleBatcher`, `LoopedTpsRooflineEstimator`) + **Multimodal Streaming & Physical AI Runtimes** (`RollingVideoKvCache`, `FramePackContextCompressor`, `DiffusionStepCacheRuntime`, `DecoupledVisionPrefillPipeline`, `UnifiedAsrStreamController`, `AsyncDualSystemCoordinator` S2 VLM ↔ S1 200Hz RTC; consumed by external `SynOP-Serve`), and **31 live post-training & universal RL trainers** (**15 RL** + **11 Distill/Direct-Reward** + **4 Offline Alignment** + **1 Supervised SFT**: `GRPO`/`AgenticGRPO`/`CascadeRlOrchestrator`/`Dr.GRPO`/`DAPO`/`RLOO`/`PPO`/`MAPPO`/`RoboticsChunkPPO`/`ReinFlow`/`FlowQlearning (FQL)`/`DPO`/`IPO`/`SimPO`/`KTO`/`ORPO`/`SFT`/`RM`, `OPD`/`DepthDistillation`/`DMD2`/`sCM`/`MeanFlow`/`ShortcutSCFM`/`OfflineStreamingConsistency`/`SelfForcing`/`CausVid`/`ReFL`, `FlowGRPO (+ GrpoGuardConfig)`/`DiffusionDPO`, `VideoGRPO`, `AudioLm GRPO (+ negative_wer_reward)/DPO/OPD`, `EnvPPO`/`SAC`/`DDQN`/`Dreamer`) + masked surrogates (`PPO`/`CISPO`/`GSPO`) & **RLCD** (`ProperScoringRule`, `tree_path_calibrated_step`, `rlcd_reward_from_outcome`).
  - **Interop Axis 1 (`synop-translate`)**: **SynOP Central Hub Cross-Framework Transpiler & Hybrid Surgical Source Rewriter** (`#![forbid(unsafe_code)]`, 0 external crates) — Hub-and-Spoke `N -> SynOP Hub -> N` bridging `PyTorch`, `HuggingFace transformers` (20 `config.json` families), `JAX / Flax Linen`, `JAX / Flax NNX`, `Pure JAX`, `SynOP Python`, and `SynOP Rust`:
    - **Canonical IR Mode**: `SynopCanonicalModel` + `DialectVerifier` (in-place→SSA, stateful RNG→`PhiloxRng`, `MaskSafe`) + `WeightTranslator` (`OutIn↔InOut`, `OIHW↔HWIO`, QKV, RoPE) + `HubOracle` (`NormChecker` + `GradientChecker`) + 7-target `CodeEmitter`.
    - **Hybrid Surgical Source Rewrite Mode (`mode="auto" | "rewrite"`)**: Preserves dynamic host control flow (`if`, `for`, `while`, `ModuleList`, KV-cache, MoE routing, multi-tuple returns) while routing every layer, op, kwarg, in-place purification, and RNG lift through Rust's 58-op `RewriteRegistry` SSOT — emitting runnable target code, unified `diff`, weight remap script, and JAX JIT warnings.

---

## Polyglot Native Interop (`1,863` C99 FFI Symbols · `195` Fixed-Layout PODs · `31` Live Post-Training & RL Trainers · `7` Host Languages)

| Language / Platform | Binding Layer | Key Characteristics | Verification Status |
| :--- | :--- | :--- | :--- |
| **Rust** | `synop` facade + 21 crates | Zero-cost native core, `#![forbid(unsafe_code)]` core safety, Native CUTLASS 3.x (CuTe/EVT) & SubCubic-LLM, **31** live RL/post-training trainers (15 RL + 11 Distill + 4 Align + 1 SFT), 6-domain Multimodal/Looped-Diffusion/Intern-S2-Mobius/ASR/Video/Physical-AI stack, CUDA L2 Pinning, GDP/DLoop/Looped Serving, Calibrated Decisions & RLCD, `synop-translate` hub | Verified (`synop-translate`, `synop-ffi`, CPU + CUDA SM70–SM120) |
| **Python** | `PyO3` + `maturin` (`src/python/`, `python/synop/`) | Zero-NumPy native package, exhaustive 33-DType `tolist()`, CuTe/EVT/SubCubic-LLM (6 ops) + all 15 6-domain Multimodal/Physical-AI ops + GDP/AdaLN/DLoop/LastLoop KV/Depth Distillation, **20** live callback RL trainers + masked surrogates / Calibrated Decisions / RLCD, Deep Diagnostics + Jupyter `_repr_html_()`, **Central Hub Transpiler & Hybrid AST Source Rewriter** | Zero-dep `.venv` `pytest` + live `torch` / `transformers` equivalence |
| **TypeScript / JS** | `@synop-rs/synop` (`crates/synop-node`, `ts/`) | Pure C Node-API v9 (`napi-rs`), `Float32Array`, TC39 `Symbol.dispose`, CuTe/EVT/SubCubic-LLM (6 ops) + all 15 6-domain Multimodal/Physical-AI ops + GDP/AdaLN/DLoop/LastLoop KV/Depth Distillation, **20** live RL trainers + Decision / RLCD / masked surrogates, Deep Diagnostics, **`synop-translate` Hub (22 N-API symbols)** | Node 20 `npm test` (`tsc --noEmit` strict) |
| **C99 & C++20 / UE5** | `libsynop_ffi` (`crates/synop-ffi`, `cpp/`, `unreal/Plugins/SynOP/`) | **1,863** Pure C99 symbols + C++20 RAII wrappers, `-fno-exceptions -fno-rtti`, 0B `TypedTensor<S>`, CuTe/EVT/SubCubic-LLM (6 ops) + all 15 6-domain Multimodal/Physical-AI ops + GDP/AdaLN/DLoop/LastLoop KV/Depth Distillation, **20** live RL trainers + Decision / RLCD / masked surrogates, **195** `STATIC_ASSERT` PODs, Deep Diagnostics, **`synop-translate` Hub**, UE 5.3+ plugin | CTest (GCC `-pedantic` + `-fno-exceptions -fno-rtti` & UE5 adapter tests) |
| **C# / Unity** | `SynOP.NET` (`csharp/`) + `com.synop.runtime` (`unity/`) | `netstandard2.1` (C# 9.0) + `.NET 8.0`, P/Invoke & managed wrappers, `Unsafe.SizeOf` **195** POD locks, CuTe/EVT/SubCubic-LLM (6 ops) + all 15 6-domain Multimodal/Physical-AI ops + GDP/AdaLN/DLoop/LastLoop KV/Depth Distillation, **20** live IL2CPP AOT RL trainers, Deep Diagnostics, **`synop-translate` Hub**, iOS/WebGL `__Internal` `staticlib` | xUnit (`core` + `UNITY_5_3_OR_NEWER` adapter tests) |
| **Java / Kotlin / Android / iOS** | Panama FFM (`jvm/synop-java`) + Android ART JNI & AAR (`jvm/synop-jni`, `jvm/synop-android`) + KMP (`jvm/synop-kmp`) + iOS `cinterop` (`ios/`) | JDK 23 Panama FFM (`StructLayout` **195** POD locks, CuTe/EVT/SubCubic-LLM (6 ops) + all 15 6-domain Multimodal/Physical-AI ops + GDP/AdaLN/DLoop/LastLoop KV/Depth Distillation, **20** `Linker.upcallStub` RL trainers, Deep Diagnostics, **`synop-translate` Hub**), Android ART Java 17 C99 JNI (**74 / 74** methods + `DirectByteBuffer` + `JavaVM` `GlobalRef` `SyncVecEnv`), KMP `commonMain`/`jvmMain`/`androidMain`/`iosMain` | Gradle JUnit 5 (`synop-java` + `synop-jni` + `synop-kmp`; `androidMain` `kotlinc -Werror`) |
| **Go (cgo)** | `github.com/synop-rs/SynOP/go` (`go/synop`) | Go 1.22+ `cgo` over `libsynop_ffi`, **122** verified C99 FFI symbols incl. `subcubic_evt.go` (CuTe/EVT/SubCubic-LLM 6 ops), idiomatic `defer Close()` RAII, `FiniteTensor` / `MaskSafeTensor`, Quantized/FP8 + GDP/AdaLN/Adaptive-Delta + all 15 6-domain Multimodal/Physical-AI ops, DLoop & LastLoop KV, Calibrated Decisions, RLCD, Depth Distillation, masked surrogates, and `synop-translate` Hub | `cargo build -p synop-ffi && (cd go && go test -v ./...)` |

---

## Quick Start

### Rust

```bash
CUDA_VISIBLE_DEVICES= cargo test -p synop-compute --lib typed_tensor
CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-translate
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

### Python (`PyO3` + `maturin`) & Central Hub Transpiler

```bash
CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/
```

```python
from synop import translate as st

# Static models -> Canonical IR + Hub Certification; Dynamic control flow -> Surgical AST Rewriter
receipt = st.transpile_code(
    pytorch_or_flax_source,
    target="jax_flax_nnx",   # or "synop_rust", "synop_python", "pytorch", "huggingface", "jax_flax_linen", "jax_pure"
    mode="auto",
)
print(receipt.code)
print(receipt.weight_remap_script)

# Or weave ONE central source (or HuggingFace config.json) into ALL 7 targets at once
woven = st.weave_all_targets(llama_config_json, is_hf_config=True)
```

### TypeScript (`@synop-rs/synop`, Node-API v9)

```bash
cd ts && CUDA_VISIBLE_DEVICES= npm test
```

### C99 & C++20 / Unreal Engine 5 (`libsynop_ffi` + CMake/CTest + `unreal/Plugins/SynOP/`)

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build
CUDA_VISIBLE_DEVICES= cmake --build cpp/build -j
CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build --output-on-failure -V
./scripts/pack_unreal_plugin.sh
```

```cpp
#include "synop/synop.hpp"

int main() {
    const int64_t dims[2] = {2, 2};
    const float scores[4] = {1.0f, 2.0f, 0.5f, 1.5f};

    // Zero-byte phantom typestate: Finite + MaskSafe -> MaskSafe -> softmax -> Finite
    auto fin  = synop::TypedTensor<synop::FiniteState>::from_f32_finite(scores, dims);
    auto mask = synop::TypedTensor<synop::MaskSafeState>::causal_mask_f32(2);
    if (!fin || !mask) return 1;

    auto masked = fin.value().apply_additive_mask(mask.value());
    auto probs  = masked.value().softmax_mask_safe();
    return probs.has_value() ? 0 : 1;
}
```

### C# / Unity (`netstandard2.1` + `.NET 8.0` + UPM `com.synop.runtime`)

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln
./scripts/pack_unity_upm.sh
```

### Java 23 (Panama FFM) / Kotlin Multiplatform / Android JNI / iOS

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= gradle -p jvm check
./scripts/pack_android_aar.sh
./scripts/pack_ios_xcframework.sh
```

### Go (`github.com/synop-rs/SynOP/go`, cgo on `libsynop_ffi`)

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
cd go && CUDA_VISIBLE_DEVICES= go test -v ./...
```

```go
package main

import (
	"fmt"
	"log"

	"github.com/synop-rs/SynOP/go/synop"
)

func main() {
	fin, err := synop.NewFiniteTensorFromFloat32([]float32{1, 2, 0.5, 1.5}, []int64{2, 2})
	if err != nil {
		log.Fatal(err)
	}
	defer fin.Close()

	mask, err := synop.CausalMaskF32(2)
	if err != nil {
		log.Fatal(err)
	}
	defer mask.Close()

	masked, err := synop.ApplyAdditiveMask(fin, mask)
	if err != nil {
		log.Fatal(err)
	}
	defer masked.Close()

	probs, err := masked.SoftmaxMaskSafe()
	if err != nil {
		log.Fatal(err)
	}
	defer probs.Close()

	vals, _ := probs.ToFloat32()
	fmt.Println("probs:", vals)
}
```

---

## Live Verified GPU Benchmarks (`SM 7.0 → SM 12.0` & Composable Serving Matrix)

SynOP verifies **7 consecutive NVIDIA GPU generations** plus continuous 3-OS CI (`Linux`, `Windows`, `macOS ARM64`). Model-specific serving engines live **outside** the core library (e.g., standalone `SynOP-Serve`), consuming decoupled `ComposableKvCache` (`Flash` / `Paged` / `AttentionSink` / `PagedAttentionSink` / `CascadePrefixPaged` × `F32` / `INT8` / `FP8_E4M3` / `TurboQuant 2/3/4-bit ± QJL`). Full reports: [benchmarks/results/hw/README.md](benchmarks/results/hw/README.md) · [serving_composable_matrix.md](benchmarks/results/hw/serving_composable_matrix.md).

| Architecture / Hardware | SM | 117-Row GPU (`>=1.0× PT`) | VRAM (`<=PT`) | Peak GEMM / UltraSpeed Decode | Composable Serving Highlight |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Ada Lovelace** (`2× RTX 4090 24GB`) | `8.9` | **`39/39 (100%)`** | `36/39` | **`136.8 TFLOPS` BF16** · **`1,691 tok/s` AR / `2,393 tok/s` DFlash** | `Fa2WarpMma` Split-KV · `CudaGraph 3.04×` |
| **Blackwell WS** (`2× RTX 5060 Ti 16GB`) | `12.0` | `37/39 (94.9%)` | **`38/39 (97.4%)`** | **`331.2 TFLOPS` NVFP4** · **`808 tok/s` AR** | External `SynOP-Serve` `Qwen3.5-4B` (`L=2048`): **`paged_sink+tq3_qjl` `36.5 tok/s` (`3.04×` vs `f32`)**, **`sink+tq3_qjl` `2.09 MiB` (`30.79×`)** |
| **Hopper** (`2× H100 80GB HBM3`) | `9.0` | **`38/39`** | `36/39` | **`1.48 PFLOPS` FP8** · `688 tok/s` AR | `25/25` 2-GPU SPMD |
| **Blackwell DC** (`2× B200 183GB HBM3e`) | `10.0` | `34/39` | **`37/39`** | **`4.78 PFLOPS` NVFP4** · **`3.06 PFLOPS` FP8** · **`2,385 tok/s` DFlash** | FA4 `tcgen05+TMEM` |
| **Ampere / Turing / Volta** (`A100` / `T4` / `V100`) | `8.0/7.5/7.0` | `34/39` · `27/39` · `111/111 OK` | `36/39` · `33/39` · — | `ddp2 2.09×` (A100) · `282 tok/s` (T4) · NVRTC FA1 (V100) | Verified live 2-GPU suites |

---

## Documentation

### Developer Manual ([docs/README.md](docs/README.md))

- [01 — Getting Started & Multi-Language Build Matrix](docs/guides/01-getting-started.md)
- [02 — Safety & Numeric Integrity (NULL / NaN / Inf Elimination)](docs/guides/02-safety-and-numeric-integrity.md)
- [03 — Core Stack: HAL, Compute, Distributed, JIT, Autograd, NN & Domains](docs/guides/03-core-stack-compute-nn-domains.md)
- [04 — Models & High-Throughput Serving](docs/guides/04-models-and-serving.md)
- [05 — Universal RL & Post-Training (31 Live Trainers, CascadeRL, MeanFlow, SCFM, ReinFlow, FQL & RLCD)](docs/guides/05-universal-rl-and-post-training.md)
- [06 — Deep Diagnostics Suite (JacobianLens, GradientChecker, NormChecker, DiagnosticsSuite)](docs/guides/06-deep-diagnostics-suite.md)
- [07 — SynOP Central Hub Transpiler & Surgical Source Rewriter](docs/guides/07-synop-central-hub-transpiler.md)
- [08 — Polyglot Native Interop & Game / Mobile Engines (7 Languages)](docs/guides/08-polyglot-interop-and-engines.md)
- [Concept — Native CUTLASS 3.x Engine (CuTe + PVT/EVT) & SubCubic-LLM (`arXiv:2612.40290`)](docs/concepts/cutlass-cute-evt-and-subcubic-llm.md)
- [Concept — Calibrated System-1 Decisions & RLCD](docs/concepts/calibrated-decisions-and-rlcd.md)
- [Concept — Looped Models & DLoop Acceleration](docs/concepts/looped-models-and-dloop-acceleration.md)
- [Concept — Multimodal, Looped Diffusion, Intern-S2-Mobius & Physical AI](docs/concepts/multimodal-looped-diffusion-and-physical-ai.md)

### 6-Volume Research Paper-to-Object Encyclopedia (`316` Unique Papers · `365` Volume Citations · `2,092` Verified Live Rust Symbols)

- [**Master Catalog — Research Paper & Implementation Object Encyclopedia**](docs/concepts/papers-research-catalog.md) ([한국어 마스터 카탈로그](docs/i18n/ko/concepts/papers-research-catalog.md))
  - [Vol. 1 — Attention, Sequence Mixing, Long-Context KV Compression & Sparse/Quantized Compute](docs/concepts/papers-attention-kv-and-sequence-mixing.md) (`66` papers)
  - [Vol. 2 — Looped Transformers, Intern-S2-Mobius, Dory 2.0, Discrete Diffusion LMs & Self-Speculative Serving](docs/concepts/papers-looped-models-mobius-and-speculative.md) (`35` papers & specs)
  - [Vol. 3 — Image Diffusion, Flow Matching, Video Generation, Vision/3D & Interactive World Models](docs/concepts/papers-diffusion-flow-video-and-world-models.md) (`65` papers)
  - [Vol. 4 — Speech Recognition (ASR), Streaming Duplex Audio & Physical AI / Robotics VLA & WAM](docs/concepts/papers-speech-audio-and-physical-ai-vla.md) (`59` papers)
  - [Vol. 5 — Universal RL (All 31 Live Trainers), Preference Alignment, Knowledge/Depth Distillation & RLCD](docs/concepts/papers-rl-alignment-distillation-and-rlcd.md) (`66` papers)
  - [Vol. 6 — Core Numerics, Low-Bit Quantization, CUTLASS 3.x CuTe/EVT, SubCubic-LLM, Autograd/JIT, Optimizers, Distributed FSDP2, Scientific/GNN/SNN & Diagnostics](docs/concepts/papers-numerics-quant-distributed-and-domains.md) (`74` papers)

### Per-Language Manuals & Runnable Examples (All 7 Zero-Dependency Host Languages)

| Language | Zero-Dep Guarantee | Runnable Example(s) | Platform Manual (KO / EN) | Architecture Spec |
| :--- | :--- | :--- | :--- | :--- |
| **Rust 1.85+** | 20 core/FFI/xtask crates `ZERO_EXT` | [examples/looped_quant_decision_dloop.rs](examples/looped_quant_decision_dloop.rs) · [examples/mnist_train.rs](examples/mnist_train.rs) | [Rust (KO)](docs/i18n/ko/tutorials/platforms/rust.md) · [08 Interop (EN)](docs/guides/08-polyglot-interop-and-engines.md) | [00-constitution.md](docs/architecture/00-constitution.md) |
| **Python 3.11+** | 0 NumPy / 0 PyTorch / 0 SciPy | [examples/python/cutlass_evt_subcubic_quickstart.py](examples/python/cutlass_evt_subcubic_quickstart.py) · [examples/python/multimodal_6domains_quickstart.py](examples/python/multimodal_6domains_quickstart.py) · [examples/python/05_quant_decision_looped_dloop.py](examples/python/05_quant_decision_looped_dloop.py) | [Python (KO)](docs/i18n/ko/tutorials/platforms/python.md) · [08 Interop (EN)](docs/guides/08-polyglot-interop-and-engines.md) | [06-component-architecture.md](docs/architecture/06-component-architecture.md) |
| **TypeScript / Node 20+** | 0 runtime npm deps (`Node-API v9`) | [examples/typescript/looped_decision_dloop.ts](examples/typescript/looped_decision_dloop.ts) · [examples/typescript/minimal_inference.ts](examples/typescript/minimal_inference.ts) | [TypeScript (KO)](docs/i18n/ko/tutorials/platforms/typescript-node.md) · [08 Interop (EN)](docs/guides/08-polyglot-interop-and-engines.md) | [05-deployment-architecture.md](docs/architecture/05-deployment-architecture.md) |
| **C99 & C++20 / UE5** | 0 external C/C++ libs (`-fno-exceptions`) | [examples/cpp/c99_quickstart.c](examples/cpp/c99_quickstart.c) · [examples/cpp/cpp20_quant_decision_dloop.cpp](examples/cpp/cpp20_quant_decision_dloop.cpp) | [C++20 / C99 (KO)](docs/i18n/ko/tutorials/platforms/cpp-and-c99.md) · [08 Interop (EN)](docs/guides/08-polyglot-interop-and-engines.md) | [03-model-serve-translate.md](docs/architecture/03-model-serve-translate.md) |
| **C# / .NET 8 / Unity** | 0 NuGet runtime packages (`netstandard2.1`) | [examples/csharp/Program.cs](examples/csharp/Program.cs) · [examples/unity/SynopTextureClassifier.cs](examples/unity/SynopTextureClassifier.cs) | [C# / .NET (KO)](docs/i18n/ko/tutorials/platforms/csharp-dotnet.md) · [08 Interop (EN)](docs/guides/08-polyglot-interop-and-engines.md) | [11-csharp-unity-interop.md](docs/architecture/11-csharp-unity-interop.md) |
| **Java 23 / Kotlin (KMP)** | 0 runtime JARs (Panama FFM) | [examples/java/SynopQuickstart.java](examples/java/SynopQuickstart.java) | [Java 23 / Kotlin (KO)](docs/i18n/ko/tutorials/platforms/java-and-kotlin.md) · [08 Interop (EN)](docs/guides/08-polyglot-interop-and-engines.md) | [12-java-kotlin-mobile-interop.md](docs/architecture/12-java-kotlin-mobile-interop.md) |
| **Go 1.22+ (cgo)** | 0 external Go modules (`go.mod`) | [go/examples/quickstart/main.go](go/examples/quickstart/main.go) | [Go 1.22+ (KO)](docs/i18n/ko/tutorials/platforms/go.md) · [08 Interop (EN)](docs/guides/08-polyglot-interop-and-engines.md) | [13-go-cgo-interop.md](docs/architecture/13-go-cgo-interop.md) |

### Formal UML Architecture Specs ([docs/architecture/README.md](docs/architecture/README.md) — `413` `.puml` / `414` Rendered PNG Diagrams)

- [00-constitution.md](docs/architecture/00-constitution.md) — Core invariants (`INV-1`..`INV-9`), ADRs (`ADR-001`..`ADR-019`), and CI gates (`GATE-01`..`GATE-10`)
- [03-model-serve-translate.md](docs/architecture/03-model-serve-translate.md) — L4/L5 serving and FFI ABI
- [05-deployment-architecture.md](docs/architecture/05-deployment-architecture.md) — Multi-hardware, Looped L2, 200Hz Robotics & Streaming ASR deployment topologies (16 views)
- [06-component-architecture.md](docs/architecture/06-component-architecture.md) — Component boundaries across all 22 crates, native CUTLASS 3.x / SubCubic-LLM, 6 multimodal domains, 31 trainers & 7-language FFI (28 views)
- [07-cross-platform-pal.md](docs/architecture/07-cross-platform-pal.md) — 13-row OS PAL firewall
- [08-object-architecture.md](docs/architecture/08-object-architecture.md) — Atomic runtime instance snapshots (73 views)
- [09-sequence-architecture.md](docs/architecture/09-sequence-architecture.md) — Atomic interaction protocols (71 views)
- [10-class-architecture.md](docs/architecture/10-class-architecture.md) — Implementation-ready atomic source-module class blueprints (219 views · 2,012 concrete types)
- [11-csharp-unity-interop.md](docs/architecture/11-csharp-unity-interop.md) — C# & Unity IL2CPP / UPM blueprint
- [12-java-kotlin-mobile-interop.md](docs/architecture/12-java-kotlin-mobile-interop.md) — Java 23 Panama FFM, KMP, Android AAR & iOS `cinterop` blueprint
- [13-go-cgo-interop.md](docs/architecture/13-go-cgo-interop.md) — Go 1.22+ cgo binding, TLS error pinning & `io.Closer` RAII blueprint

## License

SynOP is licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`)** — see [LICENSE](LICENSE).
