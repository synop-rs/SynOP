<p align="center">
  <img src="https://raw.githubusercontent.com/synop-rs/SynOP/main/SynOP_logo.png" alt="SynOP — Rust-Native Multi-Hardware Neural Framework" width="280" />
</p>

<h1 align="center">SynOP</h1>

<p align="center">
  <strong>Pure Rust-Native Multi-Hardware (CPU / GPU / TPU / NPU) Deep Learning & Universal RL Framework</strong>
</p>

<p align="center">
  <a href="https://crates.io/crates/synop"><img src="https://img.shields.io/crates/v/synop.svg" alt="Crates.io" /></a>
  <a href="https://pypi.org/project/synop-rs/"><img src="https://img.shields.io/pypi/v/synop-rs.svg" alt="PyPI" /></a>
  <a href="LICENSE-MIT"><img src="https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg" alt="License: MIT OR Apache-2.0" /></a>
  <img src="https://img.shields.io/badge/rust-1.75%2B-orange.svg" alt="Rust 1.75+" />
  <img src="https://img.shields.io/badge/C%2B%2B-20%20(-fno--exceptions)-00599C" alt="C++20 -fno-exceptions" />
  <img src="https://img.shields.io/badge/TypeScript-Node--API%20v9-3178C6" alt="TypeScript Node-API v9" />
  <img src="https://img.shields.io/badge/C%23%20%2F%20Unity-netstandard2.1%20%2B%20IL2CPP-512BD4" alt="C# / Unity netstandard2.1 + IL2CPP" />
  <img src="https://img.shields.io/badge/Java%20%2F%20Kotlin-Panama%20FFM%20%2B%20Android%20%2B%20iOS-7F52FF" alt="Java / Kotlin / Android / iOS Verified" />
</p>

---

**SynOP** is a pure-Rust multi-hardware deep learning, inference serving, and universal reinforcement learning framework engineered around **compile-time elimination of NULL, NaN, and Inf bugs**, **zero-dependency OS/accelerator abstraction**, and **100% 17-crate polyglot parity** across Rust, Python, TypeScript, C99/C++20, and C# / Unity.

## Core Design Pillars

- **Rust Type-Level Safety Architecture (NULL / NaN / Inf Elimination)**:
  - `#![forbid(unsafe_code)]` enforced across pure-Rust core crates and compute CPU/domain/RNG/optimizer modules; zero production `.unwrap()` across all 17 core crates.
  - Physical NULL exclusion via `DeviceAddr(NonZeroU64)` and `DeviceBacking::{Empty, Allocated}` (`HalError::NullPointer`).
  - Domain scalar newtypes (`FiniteF32`, `FiniteF64`, `PositiveF32`, `NonNegativeF32`, `UnitIntervalF32`, `LogProbF32`) and `clippy.toml` ban on NaN-unsafe `partial_cmp`.
  - Lock-free 4-byte `DeviceNumericStatus` latch, zero-extra-pass affine `VerifiedGrads<'a>` + `Optimizer::step_verified`, and zero-byte `PhantomData` `TypedTensor<Finite / MaskSafe / Unverified>` typestate.
- **Layered 21-Crate Acyclic Workspace**:
  - **Foundation (`no_std`)**: `synop-dtype` (33 `ScalarDType`s including 9× FP8 & F128/C256, 26 block quant schemes, Philox4x32 PRNG), `synop-opschema` (63 SSOT core ops, `synop-xtask` multi-language codegen).
  - **Layer 0 (`synop-hal`)**: 13-row cross-platform OS PAL, Parallel-CPU SIMD/W^X JIT, GPU profiles (`SM70..SM121`: Hopper `wgmma`, Blackwell DC `tcgen05+TMEM`, Blackwell WS `SM120`), CUDA/ROCm/Metal/Vulkan/TPU/NPU/OOT.
  - **Layer 1 & 1.5 (`synop-compute`, `synop-dist`, `synop-graph`)**: FlashAttention 1–4, native FP8/NVFP4/MXFP4/NF4/Q4_0 GEMM, Tiered JIT (`SYNPAOT3`), N-D `DeviceMesh`, `DTensor`, FSDP2/HSDP, TP/SP, CP (`MagiSparse`), PP-1F1B.
  - **Layer 2 (`synop-tensor`, `synop-io`)**: Batched linear algebra (Cholesky/SVD/Eigh/Solve/expm/Newton-Schulz), CSR/CSC/COO/BSR sparse & spatial ops, zero-pickle Safetensors/GGUF v3 mmap & parallel DataLoader.
  - **Layer 3 (`synop-autograd`, `synop-nn`, `synop-vision`, `synop-audio`, `synop-3d`, `synop-inspect`)**: Reverse Tape + Forward Dual/JVP/HVP + Implicit IFT + Neural ODE Adjoint, 12 optimizers (`AdamW`/`Muon`/`L-BFGS`/`Lion`/etc.), MLA/GQA/LinearAttn/MoE/mHC-Raon/Engram/H-Net/Diffusion/Speculative Drafters, SNN full-stack (`LIF`/`PLIF`/`ALIF`/`AELIF`/`Izhikevich`/Spikformer/E-Prop/STDP), GNN, Vision, Audio (`STFT`/`LogMel`/`MFCC`/`Conformer`/`RNN-T`/`RVQ`/`FSQ`), 3DGS/Instant-NGP HashGrid NeRF/PointNet++, and **Deep Diagnostics Suite** (`JacobianLens` exact Jacobi SVD + matrix-free Hutchinson/Subspace dynamical isometry, 4-mode `GradientChecker` incl. Richardson 4th & $O(1)$ VJP-JVP Adjoint, `NormChecker` multi-norm/spectral/update-to-weight/Welford spike alerts, zero-dep JSON/Markdown/SVG-HTML `DiagnosticsSuite` & `DiagnosticsCallback`).
  - **Layer 4–6 (`synop-model`, `synop-serve`, `synop-framework`)**: 31+ built-in model families, CoW runtime state, multilingual BPE/WordPiece/Unigram tokenizers, Continuous Batching + Paged KV + Prefix Radix Cache + Multi-LoRA + 6-paradigm serving pipelines, and universal RL (`GRPO`/`Dr.GRPO`/`DAPO`/`RLOO`/`PPO`/`DPO`/`IPO`/`SimPO`/`KTO`/`ORPO`/`SFT`/`RM`/`OPD`/`DMD2`/`sCM`/Diffusion-Flow-Video-Audio RL/`SAC`/`TD3`/`DDQN`/`CQL`/`IQL`/`Dreamer`).

## Polyglot Native Interop (100% 17-Crate `1,496 / 1,496` Parity)

| Language | Binding Layer | Key Characteristics | Verification Status |
| :--- | :--- | :--- | :--- |
| **Rust** | `synop` facade + 17 core crates | Zero-cost native core, `#![forbid(unsafe_code)]` core safety | Verified (CPU + CUDA SM90/SM120) |
| **Python** | `PyO3` + `maturin` (`src/python/`) | Exhaustive 33-DType `tolist()`, full 17-crate parity, **20 / 20** live RL trainers, Deep Diagnostics + Jupyter `_repr_html_()` | **89 / 89 pytest PASS** |
| **TypeScript / JS** | `@synop-rs/synop` (`crates/synop-node`, `ts/`) | Pure C Node-API v9 (`napi-rs`), `Float32Array`, TC39 `Symbol.dispose`, **20 / 20** live RL trainers, Deep Diagnostics | **72 / 72 Node 20 tests PASS** |
| **C99 & C++20 / UE5** | `libsynop_ffi` (`crates/synop-ffi`, `cpp/`, `unreal/Plugins/SynOP/`) | **1,738** Pure C99 symbols == **1,738** C++20 RAII wrappers, `-fno-exceptions -fno-rtti`, 0B `TypedTensor<S>`, **20 / 20** live RL trainers, **177** `STATIC_ASSERT` PODs, Deep Diagnostics, UE 5.3+ plugin | **12 / 12 CTest PASS** (GCC 11.4, incl. UE5 macro-polluted adapter test) |
| **C# / Unity** | `SynOP.NET` (`csharp/`) + `com.synop.runtime` (`unity/`) | `netstandard2.1` (C# 9.0) + `.NET 8.0`, **1,738 / 1,738** P/Invoke & managed wrappers, **177 / 177** `Unsafe.SizeOf` PODs, **20 / 20** live IL2CPP AOT RL trainers, Deep Diagnostics, iOS/WebGL `__Internal` `staticlib` | **37 / 37 xUnit PASS** (31 core + 6 `UNITY_5_3_OR_NEWER` adapter tests) |
| **Java / Kotlin / Android / iOS** | Panama FFM (`jvm/synop-java`) + Android ART JNI & AAR (`jvm/synop-jni`, `jvm/synop-android`) + KMP (`jvm/synop-kmp`) + iOS `cinterop` (`ios/`) | JDK 23 Panama FFM (**1,738 / 1,738** symbols, **177 / 177** `StructLayout` PODs, **20 / 20** `Linker.upcallStub` RL trainers, Deep Diagnostics), Android ART Java 17 C99 JNI (**74 / 74** methods + `DirectByteBuffer` + `JavaVM` `GlobalRef` `SyncVecEnv`), KMP `commonMain`/`jvmMain`/`androidMain`/`iosMain` | **198 / 198 Gradle JUnit 5 PASS** (145 Java + 22 JNI + 31 KMP; `androidMain` `kotlinc -Werror` PASS) |

## Quick Start

### Rust

```bash
CUDA_VISIBLE_DEVICES= cargo test -p synop-compute --lib typed_tensor
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

### Python (`PyO3` + `maturin`)

```bash
.venv/bin/maturin develop
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/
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
# Stage C99/C++20 headers + libsynop_ffi.* into unreal/Plugins/SynOP/Source/ThirdParty/SynOPFFI/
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
# Stage SynOP.dll + native libsynop_ffi.* into unity/Packages/com.synop.runtime/Plugins/
./scripts/pack_unity_upm.sh
```

### Java 23 (Panama FFM) / Kotlin Multiplatform / Android JNI / iOS

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= gradle -p jvm check
# Mobile packaging (requires Android NDK / macOS Xcode respectively)
./scripts/pack_android_aar.sh
./scripts/pack_ios_xcframework.sh
```

## Architecture Documentation

Detailed UML specifications and PlantUML diagrams live in [docs/architecture/README.md](docs/architecture/README.md):

- [00-constitution.md](docs/architecture/00-constitution.md) — Core invariants, ADRs, and CI gates
- [03-model-serve-translate.md](docs/architecture/03-model-serve-translate.md) — L4/L5 serving and FFI ABI
- [05-deployment-architecture.md](docs/architecture/05-deployment-architecture.md) — Multi-hardware & multi-language deployment topologies
- [06-component-architecture.md](docs/architecture/06-component-architecture.md) — Component boundaries (`synop-ffi::core` & language frontends)
- [11-csharp-unity-interop.md](docs/architecture/11-csharp-unity-interop.md) — C# (.NET Standard 2.1 / .NET 8+) & Unity (Mono / IL2CPP / UPM) design blueprint
- [12-java-kotlin-mobile-interop.md](docs/architecture/12-java-kotlin-mobile-interop.md) — Java 22+ (Panama FFM), Kotlin Multiplatform, Android (JNI/AAR) & iOS (`cinterop` / `XCFramework`) architecture blueprint

## License

SynOP is dual-licensed under either of:

- **MIT License** ([LICENSE-MIT](LICENSE-MIT))
- **Apache License, Version 2.0** ([LICENSE-APACHE](LICENSE-APACHE))
