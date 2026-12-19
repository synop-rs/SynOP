# 01 — Getting Started & Multi-Language Build Matrix

Welcome to **SynOP** — a pure Rust-native, multi-hardware (CPU, CUDA, ROCm, Metal, Vulkan, TPU/PJRT, and custom OOT/NPU) deep learning, inference serving, and universal reinforcement learning framework.

This manual walks you step by step through how the workspace is organized, how to install and build SynOP in every supported language and game engine, how to write and run your first end-to-end program in six languages, and how to troubleshoot common environment snags.

> **GPU Isolation Convention**: Every CPU unit test, integration test, and codegen check in this guide can run safely on a workstation with active GPU workloads by prefixing commands with `CUDA_VISIBLE_DEVICES=`.

---

## 1. Who This Guide Is For & How SynOP Is Structured

Whether you are a **systems engineer** writing zero-allocation Rust or C++20 kernels, an **ML researcher** iterating in Python with PyTorch/HuggingFace interoperability, a **full-stack TypeScript engineer** running diagnostics in Node.js, or a **game/mobile developer** shipping inference inside Unreal Engine 5, Unity, Android, or iOS — you interact with the exact same Rust execution engine.

SynOP enforces three structural rules across the entire repository:
1. **Zero external runtime dependencies in the core stack**: Everything from FP8/GGUF quantization and BLIS GEMM to autograd, neural layers, serving, diagnostics, and the cross-framework transpiler lives inside 22 modular workspace crates.
2. **Single Source of Truth (SSOT) ABI codegen**: `synop-opschema` defines the canonical 63 core operators and schema constants; `synop-xtask` deterministically generates synchronized headers and bindings for **6 languages** (`generated/{include,python,ts,csharp,java,kotlin}`).
3. **Compile-time safety first**: Numeric finiteness, physical NULL exclusion, and FFI panic firewalls are shared invariants across every language binding (see [02 — Safety & Numeric Integrity](02-safety-and-numeric-integrity.md)).

### The 22 Workspace Crates at a Glance

| Layer | Crate | What It Does | When You Touch It |
| :--- | :--- | :--- | :--- |
| **Root Facade** | `synop` (`.`) | Unified Rust facade re-exporting all layers plus optional PyO3 Python extension (`src/python/`) | Importing SynOP in Rust apps or building the Python wheel via `maturin` |
| **Foundation** | `synop-dtype` | `#![no_std]` formats, SoftFloat, FP8 (9 types), BitPacked1, 17 quantization schemes, domain scalars (`FiniteF32`..`LogProbF32`), and `PhiloxRng` | Adding quantization codecs, dtypes, domain scalars, or deterministic RNG logic |
| **Foundation** | `synop-opschema` | `#![no_std]` 64B `OpDescriptor`, 63 core op schemas, symbolic shape inference, and 14 domain op specs | Adding or modifying canonical operator signatures before running `synop-xtask` |
| **Layer 0 (HAL)** | `synop-hal` | OS PAL dynamic driver loader (`dlopen`), `DeviceAddr`/`DeviceBacking`, AVX2+FMA CPU BLIS GEMM, and runtime-loaded CUDA/ROCm/Metal/Vulkan/TPU-PJRT backends | Porting to new hardware, tuning SIMD/GPU drivers, or debugging device discovery |
| **Layer 1** | `synop-compute` | Caching block allocator, `DenseTensor`, zero-byte `TypedTensor<S>`, `DeviceNumericStatus` latch, and fused CPU/GPU compute kernels | Implementing or optimizing tensor kernels, FlashAttention, or typestate transitions |
| **Layer 1.5** | `synop-dist` | Runtime `libnccl.so.2` loader, pluggable `CollectiveBackend` SPI, DDP, and FSDP ZeRO-3 | Configuring multi-GPU collectives or sharded distributed training |
| **Layer 2** | `synop-tensor` | Standalone matrix math, einsum, scaled/grouped BLAS, exact/iterative/randomized linear algebra (cuSOLVER + CPU), sparse CSR/COO, and spatial kNN | Running numerical linear algebra or sparse/spatial ops without neural-net deps |
| **Layer 2** | `synop-graph` | Static SSA Graph IR, compiler passes (DCE/CSE/fusion), static memory planner, and CUDA Graph capture/replay | Compiling static execution graphs or reducing kernel launch overhead |
| **Layer 2** | `synop-io` | Zero-dependency Safetensors v1 and GGUF v3 checkpoint readers/writers | Loading HuggingFace `.safetensors` or quantized `.gguf` weights |
| **Layer 3a** | `synop-autograd` | Reverse-mode Tape/VJP engine, 10 fused optimizers (`AdamW`, `Lion`, `Adafactor`, etc.), `VerifiedGrads<'a>`, and `GradScaler` | Writing custom backward passes, optimizers, or mixed-precision training loops |
| **Layer 3a** | `synop-nn` | Core layers (`Linear`, `RmsNorm`, `Embedding`, `Conv`), KV-cache, `LlamaForCausalLM`, MoE, SSM, DiT, DLM, and speculative drafters | Building model architectures or training neural network modules |
| **Layer 3a** | `synop-vision` | `RoIAlign`, `GridSample`, NMS, GIoU, Swin windows, Mixup/CutMix, and ConvNeXt/Swin/ViT/MBConv/FPN backbones | Computer vision preprocessing, detection, or backbone models |
| **Layer 3a** | `synop-audio` | STFT, Mel, MFCC, Griffin-Lim, SincResample, SpecAugment, and Conformer/RNN-T/RVQ/FSQ speech modules | Audio DSP frontends or speech/acoustic modeling |
| **Layer 3a** | `synop-3d` | 3D Gaussian Splatting (EWA projection + tile rasterizer), Instant-NGP HashGrid NeRF, and PointNet++ layers | Neural rendering, point clouds, or 3D spatial game-engine integration |
| **Layer 3b** | `synop-inspect` | Zero-overhead `ActiveSessionRegistry`, `JacobianLens`, `GradientChecker`, `NormChecker`, `DiagnosticsSuite`, CKA, and quantization SQNR forensics | Debugging NaN/exploding gradients, checking VJP/JVP adjoints, or profiling layer health |
| **Layer 4** | `synop-model` | Frozen multi-net topology, zero-copy `WeightBank`, CoW `StateBank`, 4-domain `PrecisionMap`, `AdapterBank`, and `ModalityRouter` | Managing multi-adapter models, LoRA banks, or mixed-precision plans |
| **Layer 5** | `synop-serve` | Pure inference engine: continuous batching, paged KV pool, prefix radix cache, stateless Philox decode, speculative + multi-LoRA SGMV | Deploying low-latency LLM/multimodal serving without training overhead |
| **Layer 6** | `synop-framework` | Thin composable training & universal RL framework (`GRPO`, `Dr.GRPO`, `RLOO`, `PPO`, `DPO`, `SimPO`, `OPD`, diffusion/flow RL, control RL) | Running post-training RLVR, distillation, or control RL loops |
| **Interop Axis** | `synop-translate` | Central Hub Canonical IR, `DialectVerifier`, `SourceRewriter`, weight/layout translator, multi-target emitters (PyTorch/HF/JAX/SynOP), and equivalence oracle | Importing PyTorch/HuggingFace/JAX models into SynOP or exporting across frameworks |
| **FFI Bridge** | `synop-ffi` | Pure C99 ABI (`libsynop_ffi`), 1032B `dlclose`-safe TLS `PanicFirewall`, and C++20/C#/Java/UE5/Unity/mobile native target | Exposing new Rust APIs to C99, C++20, C#, Java, Kotlin, Swift, UE5, or Unity |
| **Node Bridge** | `synop-node` | Pure C Node-API v9 (`napi-rs`) native addon (`synop_node.node`) backing `@synop-rs/synop` | Exposing new Rust APIs to TypeScript and Node.js |
| **Codegen Tool** | `synop-xtask` | Deterministic SSOT code generator emitting ABI headers and op tables into `generated/` | Regenerating or verifying (`--check`) 6-language schema artifacts after editing `synop-opschema` |

---

## 2. Prerequisites Matrix

| Target | Minimum Toolchain | Build / Test Command | Packaged Artifact |
| :--- | :--- | :--- | :--- |
| **Rust Core** | Rust 1.75+ (2021 edition) | `cargo test` | Workspace crates (`synop` + 21 crates) |
| **Python** | Python 3.10+ (tested 3.11) | `uv` + `maturin` + `pytest` | PyPI wheel (`synop`) |
| **TypeScript / JS** | Node.js 20.0+ (ESM + TC39 `using`) | `cargo` + `node ./scripts/stage-native.mjs` + `npm test` | `@synop-rs/synop` (`synop_node.node` + `dist/`) |
| **C99 & C++20** | GCC 11+ / Clang 14+ / MSVC 2022, CMake 3.20+ | `cargo` + `cmake` + `ctest` | `libsynop_ffi.{so,dylib,dll,a}` + `cpp/include/synop/` |
| **Unreal Engine 5** | UE 5.3+ (C++20) | `./scripts/pack_unreal_plugin.sh` | `unreal/Plugins/SynOP/` |
| **C# / .NET / Unity** | .NET 8 SDK (`netstandard2.1` + `net8.0`), Unity 2022.3+ | `dotnet test csharp/SynOP.sln` + `./scripts/pack_unity_upm.sh` | `SynOP.dll` & UPM `unity/Packages/com.synop.runtime/` |
| **Java / KMP / Mobile** | JDK 23 (Panama FFM), Gradle 8.12+, Android NDK / Xcode | `gradle -p jvm check` + `pack_android_aar.sh` / `pack_ios_xcframework.sh` | Maven JARs, Android `jniLibs` AAR, iOS `SynOPFFI.xcframework` |

---

## 3. Step-by-Step Installation & Environment Setup

Clone the repository and enter the workspace root first:

```bash
git clone https://github.com/synop-rs/SynOP.git
cd SynOP
```

### 3.1 Rust Core (All 22 Workspace Crates)

Ensure `rustc --version` reports `1.75.0` or newer (`rustup update stable`). No system C libraries are required for CPU builds:

```bash
# Verify TypedTensor typestate safety, Deep Diagnostics Suite, Transpiler, and SSOT codegen
CUDA_VISIBLE_DEVICES= cargo test -p synop-compute --lib typed_tensor
CUDA_VISIBLE_DEVICES= cargo test -p synop-inspect
CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-translate
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

### 3.2 Python (`uv` + `maturin` + Optional PyTorch/HF Equivalence Env)

SynOP uses `uv` for fast, reproducible Python environments and `maturin` to compile the PyO3 native module (`synop._core`):

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python maturin pytest
CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv      # Editable PyO3 build into .venv
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/   # Full zero-dep Python suite
```

**Optional Live PyTorch + HuggingFace Numerical Equivalence**: Keep `torch` and `transformers` in a separate environment so `.venv` stays zero-dependency, then run:

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=python /path/to/torch-env/bin/python -m pytest -v tests/python/test_translate.py
```

### 3.3 TypeScript / Node.js (`@synop-rs/synop`, Node-API v9)

Verify `node --version` is `>=20.0.0` (required by `ts/package.json` for native ESM, `node:test`, and TC39 `using` / `Symbol.dispose`):

```bash
(cd ts && npm install)
CUDA_VISIBLE_DEVICES= cargo build -p synop-node
# Stage target/debug/libsynop_node.{so,dylib,dll} -> ts/synop_node.node and sync _opschema_generated.ts
node ts/scripts/stage-native.mjs
# (Release: cargo build -p synop-node --release && SYNOP_PROFILE=release node ts/scripts/stage-native.mjs)
(cd ts && CUDA_VISIBLE_DEVICES= npm test)
```

Or run `(cd ts && CUDA_VISIBLE_DEVICES= npm run build && npm test)` in one shot.

### 3.4 C99 & C++20 (`libsynop_ffi`, `-fno-exceptions -fno-rtti`)

Every C++20 header in `cpp/include/synop/` is tested under **both** standard C++20 and strict `-fno-exceptions -fno-rtti` (returning `synop::Expected<T>` instead of throwing):

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
# Defaults SYNOP_FFI_LIB_DIR to target/debug; pass -DSYNOP_FFI_LIB_DIR=$PWD/target/release for release
CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build
CUDA_VISIBLE_DEVICES= cmake --build cpp/build -j
CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build --output-on-failure -V
```

In your own CMake project, link against `SynOP::synop` (exports `cpp/include`, `generated/include`, `cxx_std_20`, and `libsynop_ffi`).

### 3.5 Unreal Engine 5.3+ Native Plugin

SynOP ships a UE5 plugin descriptor (`unreal/Plugins/SynOP/SynOP.uplugin`, UE `5.3.0+`, supporting `Win64`, `Linux`, `Mac`, `Android`, and `IOS`):

```bash
# Validates SynOP.uplugin, builds release synop-ffi, and stages headers + synop_abi.h + native lib
CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh   # Optional flags: --debug, --skip-rust
cp -r unreal/Plugins/SynOP /path/to/YourUEProject/Plugins/SynOP
```

Then enable `"SynOP"` in your `.uproject`, add `"SynOPRuntime"` to `PublicDependencyModuleNames` in `<YourGame>.Build.cs`, regenerate project files, and `#include "synop/synop.hpp"` (compiles cleanly with Unreal's `-fno-exceptions -fno-rtti` defaults).

### 3.6 C# / .NET / Unity (`netstandard2.1` + `net8.0` + UPM + IL2CPP)

`csharp/src/SynOP/SynOP.csproj` multi-targets `netstandard2.1` (Unity Mono + IL2CPP) and `net8.0` (desktop/server .NET):

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln
CUDA_VISIBLE_DEVICES= ./scripts/pack_unity_upm.sh       # Optional flags: --debug, --skip-rust, --skip-dotnet
```

`pack_unity_upm.sh` verifies zero `.asmdef` same-directory collisions or empty `.asmdef` folders in `unity/Packages/com.synop.runtime/Runtime/`, then stages `SynOP.dll` into `Plugins/Managed/` and `libsynop_ffi.*` into `Plugins/<OS>/<Arch>/`. Import into Unity 2022.3+ via **Package Manager → Add package from disk... → `unity/Packages/com.synop.runtime/package.json`**.

> **Unity IL2CPP AOT Notes**: All P/Invoke structs (`FiniteF32`, `DeviceAddr`, `SynopNumericStatusInfoNative`, `SynopGrpoLossResultNative`) are strictly blittable with layout assertions matching C99. Hot-path APIs accept `ReadOnlySpan<float>` / `Span<float>` (`stackalloc` and `NativeArray<T>`) for **zero-GC** frame updates under IL2CPP.

### 3.7 Java 23 (Panama FFM) / Kotlin Multiplatform / Android AAR / iOS XCFramework

`jvm/` contains `:synop-java` (JDK 23 Panama FFM — zero JNI boilerplate), `:synop-jni` (Android/legacy JVM), `:synop-kmp` (Kotlin Multiplatform), and `:synop-android` (auto-enabled when `ANDROID_HOME` or `ANDROID_SDK_ROOT` is set):

```bash
# Ensure JDK 23 is active (`java -version`); use GRADLE_OPTS if Gradle needs extra heap or no daemon
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= GRADLE_OPTS="-Xmx2g -Dorg.gradle.daemon=false" gradle -p jvm check

# Android AAR (requires ANDROID_NDK_HOME, `cargo install cargo-ndk`, and Android rustup targets)
ANDROID_NDK_HOME=/path/to/ndk ./scripts/pack_android_aar.sh   # Flags: --arm64-only, --api 28, --debug

# iOS XCFramework (macOS + Xcode + aarch64-apple-ios / aarch64-apple-ios-sim targets)
./scripts/pack_ios_xcframework.sh   # Outputs ios/build/SynOPFFI.xcframework
```

---

## 4. First Complete Programs (Line-by-Line Walkthroughs)

Each example below builds a real, end-to-end SynOP pipeline using verified APIs from the repository test suites.

### 4.1 Rust — Compile-Time-Safe Causal Attention Softmax

```rust
use synop_compute::{
    apply_additive_mask, softmax_mask_safe, ComputeContext, ComputeResult, Finite, MaskSafe,
    TypedTensor,
};

fn main() -> ComputeResult<()> {
    // 1. Create a 2-thread CPU compute context (owns allocator + 4B DeviceNumericStatus latch).
    let ctx = ComputeContext::cpu(2)?;

    // 2. Construct proven-Finite attention scores [2, 2]; rejects NaN / ±Inf immediately.
    let scores = TypedTensor::<Finite>::from_f32_slice(&ctx, &[2, 2], &[1.0, 2.0, 0.5, 1.5])?;

    // 3. Build an upper-triangular causal mask [2, 2] with 0.0 on/below diagonal and -Inf above.
    let mask = TypedTensor::<MaskSafe>::causal_mask_f32(&ctx, 2)?;

    // 4. Add Finite + MaskSafe -> MaskSafe (compile-time state transition).
    let masked = apply_additive_mask(&ctx, &scores, &mask)?;

    // 5. Purify MaskSafe -> Finite via softmax (maps -Inf -> 0.0 safely).
    let probs: TypedTensor<Finite> = softmax_mask_safe(&ctx, &masked)?;

    // 6. Copy result back to host Vec<f32> and print.
    let values = probs.as_dense().to_f32_vec(&ctx)?;
    println!("shape={:?} probs={:?}", probs.shape(), values);
    Ok(())
}
// Expected output:
// shape=[2, 2] probs=[1.0, 0.0, 0.26894143, 0.7310586]
```

### 4.2 Python — Native RMSNorm + SiLU + Linear Projection

```python
import synop
import synop.compute as sc
import synop.nn as snn

# 1. Allocate a native Rust-backed FP32 tensor of shape [2, 4] on CPU.
x = synop.Tensor.from_list([1.0, -0.5, 0.25, 2.0, 0.1, -1.2, 0.8, 0.3], [2, 4])

# 2. Instantiate native Rust modules (deterministic Philox seed on Linear).
norm = snn.RmsNorm(4, eps=1e-5)
proj = snn.Linear(4, 2, bias=True, seed=42)

# 3. Run RMSNorm -> SiLU activation -> Linear projection entirely in Rust.
h = sc.activation(norm.forward(x), "silu")
out = proj.forward(h)

# 4. Inspect shape and host Python list.
print("shape:", out.shape)
print("values:", [round(v, 4) for v in out.tolist()])
# Expected output:
# shape: [2, 2]
# values: [<4 deterministic finite floats for seed=42>]
```

### 4.3 TypeScript — Deterministic RAII (`using`) + MatMul + Norm Diagnostics

```ts
import { NormChecker, Tensor } from "@synop-rs/synop";

// 1. Allocate native Rust tensors backed by TC39 Symbol.dispose (`using` frees deterministically).
using a = Tensor.fromFloat32Array(new Float32Array([1, 2, 3, 4]), [2, 2]);
using b = Tensor.fromFloat32Array([5, 6, 7, 8], [2, 2]);

// 2. Execute native Rust matrix multiplication: [[1,2],[3,4]] @ [[5,6],[7,8]].
using prod = a.matmul(b);
const values = prod.toFloat32Array();
console.log("matmul:", Array.from(values));

// 3. Compute spectral norm, stable rank, and FP8 E4M3 overflow headroom via synop-inspect.
const stats = NormChecker.computeTensorNorms(values, { rows: 2, cols: 2, powerIters: 40 });
console.log({
  l2Norm: Number(stats.l2Norm.toFixed(4)),
  spectralNorm: Number((stats.spectralNorm ?? 0).toFixed(4)),
  fp8HeadroomDb: Number(stats.fp8E4m3HeadroomDb.toFixed(2)),
  hasNonFinite: stats.hasNonFinite,
});
// Expected output:
// matmul: [ 19, 22, 43, 50 ]
// { l2Norm: 72.0694, spectralNorm: 72.0659, fp8HeadroomDb: 19.04, hasNonFinite: false }
```

### 4.4 C++20 (`-fno-exceptions -fno-rtti`) — Zero-Overhead `TypedTensor` Pipeline

```cpp
#include <cstdio>
#include "synop/synop.hpp"

int main() {
    // 1. Stack-allocated shape and scores (zero heap allocations on input).
    const int64_t dims[2] = {2, 2};
    const float scores[4] = {1.0f, 2.0f, 0.5f, 1.5f};

    // 2. Construct compile-time TypedTensor<FiniteState> and causal TypedTensor<MaskSafeState>.
    auto fin  = synop::TypedTensor<synop::FiniteState>::from_f32_finite(scores, dims);
    auto mask = synop::TypedTensor<synop::MaskSafeState>::causal_mask_f32(2);
    if (!fin || !mask) {
        std::fprintf(stderr, "init failed: %s\n", (!fin ? fin.error() : mask.error()).message.c_str());
        return 1;
    }

    // 3. Apply additive mask (Finite + MaskSafe -> MaskSafe) and purify via softmax (-> Finite).
    auto masked = fin.value().apply_additive_mask(mask.value());
    if (!masked) return 1;
    auto probs = masked.value().softmax_mask_safe();
    if (!probs) return 1;

    // 4. Read back proven-finite probabilities; RAII destructors free all handles automatically.
    auto vec = probs.value().as_tensor().to_vec_f32();
    if (!vec) return 1;
    std::printf("probs = [%.4f, %.4f, %.4f, %.4f]\n",
                vec.value()[0], vec.value()[1], vec.value()[2], vec.value()[3]);
    return 0;
}
// Expected output:
// probs = [1.0000, 0.0000, 0.2689, 0.7311]
```

### 4.5 C# / .NET — Zero-GC `Span` Causal Softmax

```csharp
using System;
using SynOP.Core;

// 1. Allocate input buffers on the stack (zero GC allocations — Unity IL2CPP friendly).
ReadOnlySpan<long> dims = stackalloc long[] { 2, 2 };
ReadOnlySpan<float> scores = stackalloc float[] { 1.0f, 2.0f, 0.5f, 1.5f };

// 2. Create compile-time-tagged FiniteState and MaskSafeState tensors with deterministic Dispose.
using TypedTensor<FiniteState> tFin = TypedTensorOps.FromF32Finite(scores, dims).Unwrap();
using TypedTensor<MaskSafeState> tMask = TypedTensorOps.CausalMaskF32(2).Unwrap();

// 3. Transition Finite + MaskSafe -> MaskSafe -> Finite via purifying softmax.
using TypedTensor<MaskSafeState> tMasked = tFin.ApplyAdditiveMask(tMask).Unwrap();
using TypedTensor<FiniteState> tProbs = tMasked.SoftmaxMaskSafe().Unwrap();

// 4. Copy proven-finite results into a stack buffer with zero heap allocation.
Span<float> outBuf = stackalloc float[4];
tProbs.AsTensor.CopyF32To(outBuf).Unwrap();
Console.WriteLine($"probs = [{outBuf[0]:F4}, {outBuf[1]:F4}, {outBuf[2]:F4}, {outBuf[3]:F4}]");
// Expected output:
// probs = [1.0000, 0.0000, 0.2689, 0.7311]
```

### 4.6 Java 23 (Panama FFM) — Zero-JNI Native `TypedTensor` Pipeline

```java
import java.util.Arrays;
import rs.synop.SynopRuntime;
import rs.synop.core.TypedTensor;
import rs.synop.core.TypedTensor.FiniteState;
import rs.synop.core.TypedTensor.MaskSafeState;

public final class QuickStart {
    public static void main(String[] args) {
        System.out.println("SynOP " + SynopRuntime.version() + " ops=" + SynopRuntime.coreOpCount());
        long[] dims = {2L, 2L};
        float[] scores = {1.0f, 2.0f, 0.5f, 1.5f};

        // Try-with-resources deterministically frees Rust handles through Panama FFM.
        try (TypedTensor<FiniteState> tFin = TypedTensor.fromF32Finite(scores, dims).unwrap();
             TypedTensor<MaskSafeState> tMask = TypedTensor.causalMaskF32(2L).unwrap();
             TypedTensor<MaskSafeState> tMasked = TypedTensor.applyAdditiveMask(tFin, tMask).unwrap();
             TypedTensor<FiniteState> tProbs = TypedTensor.softmaxMaskSafe(tMasked).unwrap()) {

            float[] probs = tProbs.asTensor().toF32Array().unwrap();
            System.out.println("probs = " + Arrays.toString(probs));
        }
    }
}
// Expected output:
// SynOP 0.0.1 ops=63
// probs = [1.0, 0.0, 0.26894143, 0.7310586]
```

---

## 5. Workspace Directory Tour

```text
SynOP/
├── Cargo.toml                         # 22-crate workspace manifest & root `synop` package
├── clippy.toml                        # Workspace-wide lint gates (bans NaN-unsafe partial_cmp)
├── src/                               # Root Rust facade + PyO3 Python bindings (`src/python/`)
├── crates/                            # 21 modular crates (Foundation, L0–L6, Translate, FFI, Node, xtask)
├── python/synop/                      # Pythonic wrapper package (`nn`, `compute`, `inspect`, `translate`, `rl`)
├── ts/                                # `@synop-rs/synop` TypeScript package (Node-API v9 + `scripts/stage-native.mjs`)
├── cpp/                               # Pure C99 headers + C++20 RAII headers + CMake/CTest suite
├── csharp/                            # `SynOP.sln` (`netstandard2.1` + `net8.0`) + xUnit tests
├── unity/Packages/com.synop.runtime/  # Unity UPM package (Mono + IL2CPP AOT)
├── unreal/Plugins/SynOP/              # Unreal Engine 5.3+ native plugin (`SynOP.uplugin`)
├── jvm/                               # `synop-java` (JDK 23 Panama FFM), `synop-jni`, `synop-kmp`, `synop-android`
├── ios/                               # `module.modulemap` & iOS XCFramework build output
├── generated/                         # SSOT 6-language schema artifacts (`include`, `python`, `ts`, `csharp`, `java`, `kotlin`)
├── scripts/                           # `pack_unreal_plugin.sh`, `pack_unity_upm.sh`, `pack_android_aar.sh`, `pack_ios_xcframework.sh`
├── tests/python/                      # Pytest suite (core, diagnostics, RL trainers, translate parity)
└── docs/guides/                       # Engineering manuals 01–08
```

---

## 6. CI Verification Checklist

Run these commands from the workspace root before opening a pull request or cutting a release:

- [ ] **Rust Core & Safety**: `CUDA_VISIBLE_DEVICES= cargo test -p synop-dtype -p synop-hal -p synop-compute -p synop-autograd`
- [ ] **Diagnostics & Transpiler**: `CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-inspect -p synop-translate`
- [ ] **SSOT 6-Language Codegen**: `CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check`
- [ ] **Python Suite**: `CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv && CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/`
- [ ] **TypeScript Suite**: `CUDA_VISIBLE_DEVICES= cargo build -p synop-node && node ts/scripts/stage-native.mjs && (cd ts && CUDA_VISIBLE_DEVICES= npm test)`
- [ ] **C99 & C++20 (`-fno-exceptions -fno-rtti`)**: `CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi && cmake -S cpp -B cpp/build && cmake --build cpp/build -j && ctest --test-dir cpp/build --output-on-failure`
- [ ] **C# / .NET**: `CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln`
- [ ] **Java 23 / KMP**: `CUDA_VISIBLE_DEVICES= gradle -p jvm check`

---

## 7. Common Setup Troubleshooting

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| Tests accidentally allocate GPU memory on a busy server | `CUDA_VISIBLE_DEVICES` not cleared | Prefix commands with `CUDA_VISIBLE_DEVICES=` to force CPU-only execution. |
| `maturin develop` fails to find Python or uses system `pip` | Missing `--uv` flag or wrong venv | Run `.venv/bin/maturin develop --uv` after creating `.venv` via `uv venv --python 3.11 .venv`. |
| `ts/npm test` fails with `Cannot find module '.../synop_node.node'` | Native addon built but not staged | Run `cargo build -p synop-node && node ts/scripts/stage-native.mjs` (use `SYNOP_PROFILE=release` for release builds). |
| C++/C#/Java cannot load `libsynop_ffi.so` at runtime | Shared library not built or not on loader path | Run `cargo build -p synop-ffi`; for custom binaries outside CTest, set `LD_LIBRARY_PATH=$PWD/target/debug` (Linux) or `DYLD_LIBRARY_PATH` (macOS). |
| CMake cannot find `synop_ffi` after `--release` build | `SYNOP_FFI_LIB_DIR` defaults to `target/debug` | Reconfigure with `cmake -S cpp -B cpp/build -DSYNOP_FFI_LIB_DIR=$PWD/target/release`. |
| `gradle -p jvm check` hits OOM, wrong JDK, or Panama error | JDK < 23 active or tight daemon heap | Point `JAVA_HOME` to JDK 23 and run `GRADLE_OPTS="-Xmx2g -Dorg.gradle.daemon=false" gradle -p jvm check`. |
| `synop-xtask -- codegen --check` fails | `synop-opschema` changed without regenerating | Run `cargo run -p synop-xtask -- codegen` and commit the updated files under `generated/`. |
| `pack_android_aar.sh` exits immediately | Missing `ANDROID_NDK_HOME` or `cargo-ndk` | Export `ANDROID_NDK_HOME=/path/to/ndk`, install `cargo install cargo-ndk`, and add `aarch64-linux-android` / `x86_64-linux-android` via `rustup target add`. |

---

## 8. Next Steps

- **Understand SynOP's 5-layer compile-time safety guarantees**: [02 — Safety & Numeric Integrity](02-safety-and-numeric-integrity.md)
- **Explore Compute, NN, Vision, Audio, and 3D stacks**: [03 — Core Stack: Compute, NN & Domains](03-core-stack-compute-nn-domains.md)
- **Inspect Jacobians, finite-difference gradients, and norm health**: [06 — Deep Diagnostics Suite](06-deep-diagnostics-suite.md)
- **Translate PyTorch / HuggingFace / JAX models through SynOP**: [07 — SynOP Central Hub Transpiler](07-synop-central-hub-transpiler.md)
- **Dive deeper into C++/C#/Unity/UE5/Java/Mobile FFI**: [08 — Polyglot Interop & Game Engines](08-polyglot-interop-and-engines.md)
