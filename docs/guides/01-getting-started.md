# 01 — Getting Started & Multi-Language Build Matrix

:::tldr
- **Goal** | Build, verify, and run SynOP across **7 host languages** (Rust, Python, TypeScript, C99/C++20, C#/Unity, Java 23/KMP, Go) plus UE5, Android, and iOS.
- **Order** | Architecture & SSOT pipeline -> Clone & host-language build -> First runnable program -> Deep reference tables.
- **Guarantee** | One pure-Rust 22-crate engine, 63 SSOT core ops generated for 6 schema targets (consumed directly by Go via cgo), and shared compile-time numeric safety.
:::

---

## 1. Architecture & SSOT Pipeline

Every language binding and game-engine plugin calls the same 22-crate Rust execution engine. `synop-opschema` defines the canonical 63 core operators and 14 domain op specs, `synop-xtask` emits synchronized ABI artifacts under `generated/`, and `libsynop_ffi` exposes the C99 ABI to C++, C#, Java/KMP, and Go (`cgo`).

```mermaid
flowchart TD
    subgraph S1 ["1. Foundation & SSOT Schema (#![no_std] · 2 Crates)"]
        DTYPE["synop-dtype<br/>FP8 · 26 Quant · Scalars · PhiloxRng"]:::copper
        SCHEMA["synop-opschema<br/>64B OpDescriptor · 63 Core Ops"]:::copper
    end

    subgraph S2 ["2. HAL, Compute, Domains & Codegen (13 Crates)"]
        L02["L0–L2 HAL, Compute & IR<br/>hal · compute · dist · tensor · graph · io"]:::teal
        L3["L3a–L3b Train, Domains & Inspect<br/>autograd · nn · vision · audio · 3d · inspect"]:::teal
        XTASK["synop-xtask Codegen<br/>63 Core Ops -&gt; generated/"]:::copper
    end

    subgraph S3 ["3. Serving, RL, Hub, FFI & Generated ABI (7 Crates)"]
        L46["L4–L6 Model, Serve, RL & Hub<br/>model · serve · framework · translate · synop"]:::teal
        FFI["Native FFI Bridges<br/>PyO3 · synop-node · synop-ffi (C99)"]:::teal
        GEN["generated/ SSOT Artifacts<br/>include · py · ts · csharp · java · kt"]:::copper
    end

    subgraph S4 ["4. Seven Host Languages & Game / Mobile Engines"]
        H1["Rust · Python · TypeScript<br/>Cargo · maturin · Node-API v9"]:::copper
        H2["C99 / C++20 · UE5 · Go (cgo)<br/>-fno-exceptions · libsynop_ffi"]:::copper
        H3["C#/Unity · Java 23 / KMP<br/>IL2CPP UPM · Panama · AAR/iOS"]:::copper
    end

    DTYPE --> L02
    SCHEMA --> L02
    SCHEMA --> L3
    SCHEMA --> XTASK
    L02 --> L46
    L3 --> L46
    L3 --> FFI
    XTASK --> GEN
    L46 --> H1
    FFI --> H1
    FFI --> H2
    GEN --> H2
    FFI --> H3
    GEN --> H3
```

:::cards
@card [ZERO-DEP CORE] 22 Self-Contained Workspace Crates
FP8/GGUF quantization, BLIS GEMM, autograd, neural layers, serving, diagnostics, and the cross-framework transpiler ship with zero external runtime dependencies.

@card [SSOT CODEGEN] One Schema, Seven Host Languages
`synop-opschema` defines 63 core operators; `synop-xtask` deterministically generates synchronized headers and op tables under `generated/{include,python,ts,csharp,java,kotlin}`, while Go (`go/synop`) compiles directly against `generated/include/synop_abi.h` and `cpp/include/synop/synop_c*.h` via cgo.

@card [SAFETY FIRST] Shared Compile-Time Invariants
Numeric finiteness (`TypedTensor<S>`), physical NULL exclusion (`DeviceBacking`), and FFI panic firewalls hold identically across every binding — see [02 — Safety & Numeric Integrity](02-safety-and-numeric-integrity.md).
:::

:::details Complete 22-Crate Workspace Matrix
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
| **Layer 3a** | `synop-math` | Reverse-mode Tape/VJP engine, 10 fused optimizers (`AdamW`, `Lion`, `Adafactor`, etc.), `VerifiedGrads<'a>`, and `GradScaler` | Writing custom backward passes, optimizers, or mixed-precision training loops |
| **Layer 3a** | `synop-nn` | Core layers (`Linear`, `RmsNorm`, `Embedding`, `Conv`), KV-cache, `LlamaForCausalLM`, MoE, SSM, DiT, DLM, and speculative drafters | Building model architectures or training neural network modules |
| **Layer 3a** | `synop-vision` | `RoIAlign`, `GridSample`, NMS, GIoU, Swin windows, Mixup/CutMix, and ConvNeXt/Swin/ViT/MBConv/FPN backbones | Computer vision preprocessing, detection, or backbone models |
| **Layer 3a** | `synop-audio` | STFT, Mel, MFCC, Griffin-Lim, SincResample, SpecAugment, and Conformer/RNN-T/RVQ/FSQ speech modules | Audio DSP frontends or speech/acoustic modeling |
| **Layer 3a** | `synop-3d` | 3D Gaussian Splatting (EWA projection + tile rasterizer), Instant-NGP HashGrid NeRF, and PointNet++ layers | Neural rendering, point clouds, or 3D spatial game-engine integration |
| **Layer 3b** | `synop-inspect` | Zero-overhead `ActiveSessionRegistry`, `JacobianLens`, `GradientChecker`, `NormChecker`, `DiagnosticsSuite`, CKA, and quantization SQNR forensics | Debugging NaN/exploding gradients, checking VJP/JVP adjoints, or profiling layer health |
| **Layer 4** | `synop-model` | Frozen multi-net topology, zero-copy `WeightBank`, CoW `StateBank`, 4-domain `PrecisionMap`, `AdapterBank`, and `ModalityRouter` | Managing multi-adapter models, LoRA banks, or mixed-precision plans |
| **Layer 5** | `synop-serve` | Pure inference engine: continuous batching, paged KV pool, prefix radix cache, stateless Philox decode, speculative + multi-LoRA SGMV | Deploying low-latency LLM/multimodal serving without training overhead |
| **Layer 6** | `synop-framework` | Thin composable training, distillation & universal RL framework (31 live trainers: 15 RL + 11 Distill/Direct-Reward + 4 Alignment + 1 SFT incl. `GRPO`, `AgenticGrpo`, `CascadeRlOrchestrator`, `PPO`, `MAPPO`, `RoboticsChunkPpo`, `ReinFlow`, `FlowQlearning`, `DPO`/`SimPO`/`ORPO`, `OPD`, `DepthDistillation`, `MeanFlow`, `ShortcutScfm`, `OfflineStreamingConsistency`, `CausVidWorldDistill`, `DMD2`/`sCM`, diffusion/video/audio & control RL) | Running post-training RLVR, Cascade RL, flow distillation, RLCD, elastic depth distillation, or robotics RL loops |
| **Interop Axis** | `synop-translate` | Central Hub Canonical IR, `DialectVerifier`, `SourceRewriter`, weight/layout translator, multi-target emitters (PyTorch/HF/JAX/SynOP), and equivalence oracle | Importing PyTorch/HuggingFace/JAX models into SynOP or exporting across frameworks |
| **FFI Bridge** | `synop-ffi` | Pure C99 ABI (`libsynop_ffi`), 1032B `dlclose`-safe TLS `PanicFirewall`, and C++20/C#/Java/UE5/Unity/mobile native target | Exposing new Rust APIs to C99, C++20, C#, Java, Kotlin, Swift, UE5, or Unity |
| **Node Bridge** | `synop-node` | Pure C Node-API v9 (`napi-rs`) native addon (`synop_node.node`) backing `@synop-rs/synop` | Exposing new Rust APIs to TypeScript and Node.js |
| **Codegen Tool** | `synop-xtask` | Deterministic SSOT code generator emitting ABI headers and op tables into `generated/` | Regenerating or verifying (`--check`) 6-language schema artifacts after editing `synop-opschema` |
:::

---

## 2. Setup Procedure

:::steps
#### 1. Clone the Workspace & Apply GPU Isolation

Clone the repository and enter the workspace root. Prefix CPU unit tests, integration tests, and codegen checks with `CUDA_VISIBLE_DEVICES=` to isolate them from active GPU workloads.

```bash
git clone https://github.com/synop-rs/SynOP.git
cd SynOP
```

#### 2. Select Your Host Language & Build

Click your target language once; this selection synchronizes with the runnable programs in Section 3.

:::tabs group=lang
@tab [rs] Rust
Requires Rust 1.75+ (2021 edition) with zero external C libraries for CPU builds.

```bash
CUDA_VISIBLE_DEVICES= cargo test -p synop-compute --lib typed_tensor
CUDA_VISIBLE_DEVICES= cargo test -p synop-inspect
CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-translate
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

@tab [py] Python
Uses `uv` for isolated Python 3.10+ (tested 3.11) environments and `maturin` to compile the PyO3 native module (`synop._core`).

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python maturin pytest
CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv      # Editable PyO3 build into .venv
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/   # Full zero-dep Python suite
```

Keep `torch` and `transformers` in a separate environment for live PyTorch/HuggingFace numerical equivalence checks:

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=python /path/to/torch-env/bin/python -m pytest -v tests/python/test_translate.py
```

@tab [ts] TypeScript
Requires Node.js 20.0+ (native ESM, `node:test`, and TC39 `using` / `Symbol.dispose`) for `@synop-rs/synop` (Node-API v9).

```bash
(cd ts && npm install)
CUDA_VISIBLE_DEVICES= cargo build -p synop-node
# Stage target/debug/libsynop_node.{so,dylib,dll} -> ts/synop_node.node and sync _opschema_generated.ts
node ts/scripts/stage-native.mjs
# Release: cargo build -p synop-node --release && SYNOP_PROFILE=release node ts/scripts/stage-native.mjs
(cd ts && CUDA_VISIBLE_DEVICES= npm test)
```

One-shot build and test: `(cd ts && CUDA_VISIBLE_DEVICES= npm run build && npm test)`.

@tab [cpp] C++20
All headers in `cpp/include/synop/` pass tests under both standard C++20 and strict `-fno-exceptions -fno-rtti` (returning `synop::Expected<T>`).

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
# Defaults SYNOP_FFI_LIB_DIR to target/debug; pass -DSYNOP_FFI_LIB_DIR=$PWD/target/release for release
CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build
CUDA_VISIBLE_DEVICES= cmake --build cpp/build -j
CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build --output-on-failure -V
```

Link external CMake targets against `SynOP::synop` (exports `cpp/include`, `generated/include`, `cxx_std_20`, and `libsynop_ffi`).

@tab [ue5] Unreal Engine 5
Ships a UE 5.3+ native plugin (`unreal/Plugins/SynOP/SynOP.uplugin`) targeting `Win64`, `Linux`, `Mac`, `Android`, and `IOS`.

```bash
# Validates SynOP.uplugin, builds release synop-ffi, and stages headers + synop_abi.h + native lib
CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh   # Optional flags: --debug, --skip-rust
cp -r unreal/Plugins/SynOP /path/to/YourUEProject/Plugins/SynOP
```

Enable `"SynOP"` in `.uproject`, add `"SynOPRuntime"` to `PublicDependencyModuleNames` in `<YourGame>.Build.cs`, regenerate project files, and `#include "synop/synop.hpp"` (compatible with Unreal's `-fno-exceptions -fno-rtti` defaults).

@tab [cs] C# / Unity
`csharp/src/SynOP/SynOP.csproj` multi-targets `netstandard2.1` (Unity Mono + IL2CPP) and `net8.0`.

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln
CUDA_VISIBLE_DEVICES= ./scripts/pack_unity_upm.sh       # Optional flags: --debug, --skip-rust, --skip-dotnet
```

`pack_unity_upm.sh` verifies zero `.asmdef` collisions or empty `.asmdef` folders in `unity/Packages/com.synop.runtime/Runtime/`, then stages `SynOP.dll` into `Plugins/Managed/` and `libsynop_ffi.*` into `Plugins/<OS>/<Arch>/`. Import via **Package Manager -> Add package from disk... -> `unity/Packages/com.synop.runtime/package.json`**.

> **Unity IL2CPP AOT**: All P/Invoke structs (`FiniteF32`, `DeviceAddr`, `SynopNumericStatusInfoNative`, `SynopGrpoLossResultNative`) are strictly blittable matching C99 layout. Hot-path APIs accept `ReadOnlySpan<float>` / `Span<float>` (`stackalloc` and `NativeArray<T>`) for zero-GC frame updates.

@tab [java] Java 23 / KMP
`jvm/` provides `:synop-java` (JDK 23 Panama FFM — zero JNI boilerplate), `:synop-jni`, `:synop-kmp`, and `:synop-android` (auto-enabled when `ANDROID_HOME` or `ANDROID_SDK_ROOT` is set).

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= GRADLE_OPTS="-Xmx2g -Dorg.gradle.daemon=false" gradle -p jvm check

# Android AAR (requires ANDROID_NDK_HOME, `cargo install cargo-ndk`, and Android rustup targets)
ANDROID_NDK_HOME=/path/to/ndk ./scripts/pack_android_aar.sh   # Flags: --arm64-only, --api 28, --debug

# iOS XCFramework (macOS + Xcode + aarch64-apple-ios / aarch64-apple-ios-sim targets)
./scripts/pack_ios_xcframework.sh   # Outputs ios/build/SynOPFFI.xcframework
```

@tab [go] Go (cgo)
`go/` (`github.com/synop-rs/SynOP/go`, package `go/synop`) exposes 187 Go API symbols covering 101 verified C99 FFI symbols over `libsynop_ffi` and `cpp/include/synop/synop_c*.h` via standard Go 1.22+ `cgo` (`CGO_ENABLED=1`).

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
cd go && CUDA_VISIBLE_DEVICES= go test -v ./...
```

For standalone Go binaries outside `go test`, point the runtime linker at `target/debug` (or `target/release`) via `LD_LIBRARY_PATH=$PWD/target/debug` (Linux) or `DYLD_LIBRARY_PATH=$PWD/target/debug` (macOS).
:::

#### 3. Run CI Verification Gates

Execute the relevant workspace gates before opening a pull request or cutting a release.

- [ ] **Rust Core & Safety**: `CUDA_VISIBLE_DEVICES= cargo test -p synop-dtype -p synop-hal -p synop-compute -p synop-math`
- [ ] **Diagnostics & Transpiler**: `CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-inspect -p synop-translate`
- [ ] **SSOT 6-Target Codegen**: `CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check`
- [ ] **Python Suite**: `CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv && CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/`
- [ ] **TypeScript Suite**: `CUDA_VISIBLE_DEVICES= cargo build -p synop-node && node ts/scripts/stage-native.mjs && (cd ts && CUDA_VISIBLE_DEVICES= npm test)`
- [ ] **C99 & C++20 (`-fno-exceptions -fno-rtti`)**: `CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi && cmake -S cpp -B cpp/build && cmake --build cpp/build -j && ctest --test-dir cpp/build --output-on-failure`
- [ ] **C# / .NET**: `CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln`
- [ ] **Java 23 / KMP**: `CUDA_VISIBLE_DEVICES= gradle -p jvm check`
- [ ] **Go (cgo)**: `CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi && (cd go && CUDA_VISIBLE_DEVICES= go test -v ./...)`
:::

---

## 3. First Runnable Program

Each tab below runs an end-to-end pipeline verified against the repository test suites.

:::tabs group=lang
@tab [rs] Rust
Compile-time-safe causal attention softmax (`Finite` + `MaskSafe` -> `MaskSafe` -> `Finite`).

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

@tab [py] Python
Native Rust RMSNorm + SiLU activation + deterministic Philox-seeded Linear projection.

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

@tab [ts] TypeScript
Deterministic TC39 `using` RAII, native Rust matrix multiplication, and `NormChecker` diagnostics.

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

@tab [cpp] C++20
Zero-overhead `TypedTensor` pipeline compiling cleanly under `-fno-exceptions -fno-rtti`.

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

@tab [cs] C# / Unity
Zero-GC `stackalloc` `Span<float>` causal softmax compatible with Unity IL2CPP AOT.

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

@tab [java] Java 23 / KMP
Zero-JNI native `TypedTensor` pipeline over JDK 23 Panama FFM with deterministic try-with-resources cleanup.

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

@tab [go] Go (cgo)
Idiomatic Go RAII (`defer t.Close()`) with compile-time `FiniteTensor` / `MaskSafeTensor` safety transitions over `libsynop_ffi`.

```go
package main

import (
	"fmt"
	"log"

	"github.com/synop-rs/SynOP/go/synop"
)

func main() {
	// 1. Allocate proven-Finite attention scores [2, 2] and causal MaskSafe mask [2, 2].
	fin, err := synop.NewFiniteTensorFromFloat32([]float32{1.0, 2.0, 0.5, 1.5}, []int64{2, 2})
	if err != nil {
		log.Fatal(err)
	}
	defer fin.Close()

	mask, err := synop.CausalMaskF32(2)
	if err != nil {
		log.Fatal(err)
	}
	defer mask.Close()

	// 2. Transition FiniteTensor + MaskSafeTensor -> MaskSafeTensor -> FiniteTensor via softmax.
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

	vals, err := probs.ToFloat32()
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("probs = %v\n", vals)
}
// Expected output:
// probs = [1 0 0.26894143 0.7310586]
```
:::

---

## 4. Deep Reference

:::details Prerequisites Matrix
| Target | Minimum Toolchain | Build / Test Command | Packaged Artifact |
| :--- | :--- | :--- | :--- |
| **Rust Core** | Rust 1.75+ (2021 edition) | `cargo test` | Workspace crates (`synop` + 21 crates) |
| **Python** | Python 3.10+ (tested 3.11) | `uv` + `maturin` + `pytest` | PyPI wheel (`synop`) |
| **TypeScript / JS** | Node.js 20.0+ (ESM + TC39 `using`) | `cargo` + `node ./scripts/stage-native.mjs` + `npm test` | `@synop-rs/synop` (`synop_node.node` + `dist/`) |
| **C99 & C++20** | GCC 11+ / Clang 14+ / MSVC 2022, CMake 3.20+ | `cargo` + `cmake` + `ctest` | `libsynop_ffi.{so,dylib,dll,a}` + `cpp/include/synop/` |
| **Unreal Engine 5** | UE 5.3+ (C++20) | `./scripts/pack_unreal_plugin.sh` | `unreal/Plugins/SynOP/` |
| **C# / .NET / Unity** | .NET 8 SDK (`netstandard2.1` + `net8.0`), Unity 2022.3+ | `dotnet test csharp/SynOP.sln` + `./scripts/pack_unity_upm.sh` | `SynOP.dll` & UPM `unity/Packages/com.synop.runtime/` |
| **Java / KMP / Mobile** | JDK 23 (Panama FFM), Gradle 8.12+, Android NDK / Xcode | `gradle -p jvm check` + `pack_android_aar.sh` / `pack_ios_xcframework.sh` | Maven JARs, Android `jniLibs` AAR, iOS `SynOPFFI.xcframework` |
| **Go (cgo)** | Go 1.22+ (`CGO_ENABLED=1`) + GCC / Clang | `cargo build -p synop-ffi && (cd go && go test -v ./...)` | Go module `github.com/synop-rs/SynOP/go` (`go/synop`) |
:::

:::details Workspace Directory Layout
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
├── go/                                # Go module (`github.com/synop-rs/SynOP/go`, `go/synop` cgo bindings on `libsynop_ffi`)
├── ios/                               # `module.modulemap` & iOS XCFramework build output
├── generated/                         # SSOT 6-target schema artifacts (`include`, `python`, `ts`, `csharp`, `java`, `kotlin`)
├── scripts/                           # `pack_unreal_plugin.sh`, `pack_unity_upm.sh`, `pack_android_aar.sh`, `pack_ios_xcframework.sh`
├── tests/python/                      # Pytest suite (core, diagnostics, RL trainers, translate parity)
└── docs/guides/                       # Engineering manuals 01–10 & `docs/concepts/`
```
:::

:::details Setup Troubleshooting Matrix
| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| Tests accidentally allocate GPU memory on a busy server | `CUDA_VISIBLE_DEVICES` not cleared | Prefix commands with `CUDA_VISIBLE_DEVICES=` to force CPU-only execution. |
| `maturin develop` fails to find Python or uses system `pip` | Missing `--uv` flag or wrong venv | Run `.venv/bin/maturin develop --uv` after creating `.venv` via `uv venv --python 3.11 .venv`. |
| `ts/npm test` fails with `Cannot find module '.../synop_node.node'` | Native addon built but not staged | Run `cargo build -p synop-node && node ts/scripts/stage-native.mjs` (use `SYNOP_PROFILE=release` for release builds). |
| C++/C#/Java/Go cannot load `libsynop_ffi.so` at runtime | Shared library not built or not on loader path | Run `cargo build -p synop-ffi`; for custom binaries outside CTest, set `LD_LIBRARY_PATH=$PWD/target/debug` (Linux) or `DYLD_LIBRARY_PATH` (macOS). |
| `cd go && go test ./...` fails with `cgo: C compiler not found` or disabled cgo | `CGO_ENABLED=0` or missing C toolchain | Export `CGO_ENABLED=1` and install GCC or Clang before running `go test -v ./...`. |
| CMake cannot find `synop_ffi` after `--release` build | `SYNOP_FFI_LIB_DIR` defaults to `target/debug` | Reconfigure with `cmake -S cpp -B cpp/build -DSYNOP_FFI_LIB_DIR=$PWD/target/release`. |
| `gradle -p jvm check` hits OOM, wrong JDK, or Panama error | JDK < 23 active or tight daemon heap | Point `JAVA_HOME` to JDK 23 and run `GRADLE_OPTS="-Xmx2g -Dorg.gradle.daemon=false" gradle -p jvm check`. |
| `synop-xtask -- codegen --check` fails | `synop-opschema` changed without regenerating | Run `cargo run -p synop-xtask -- codegen` and commit the updated files under `generated/`. |
| `pack_android_aar.sh` exits immediately | Missing `ANDROID_NDK_HOME` or `cargo-ndk` | Export `ANDROID_NDK_HOME=/path/to/ndk`, install `cargo install cargo-ndk`, and add `aarch64-linux-android` / `x86_64-linux-android` via `rustup target add`. |
:::

### Next Steps

- [02 — Safety & Numeric Integrity](02-safety-and-numeric-integrity.md) — 5-layer compile-time NULL, NaN, and Inf elimination.
- [03 — Core Stack: Compute, NN & Domains](03-core-stack-compute-nn-domains.md) — HAL (incl. CUDA L2 pinning), FlashAttention, quantization, GDP/AdaLN loop ops, autograd, Vision, Audio, and 3D.
- [04 — Models & High-Throughput Serving](04-models-and-serving.md) — 31+ model recipes, Composable KV, Looped KV/TPS acceleration, and speculative decoding.
- [05 — Universal RL & Post-Training](05-universal-rl-and-post-training.md) — 31 live RL, alignment, RLCD, flow/ASR/video distillation, robotics RL, and Elastic Depth Distillation trainers.
- [06 — Deep Diagnostics Suite](06-deep-diagnostics-suite.md) — Jacobian SVD, finite-difference gradient checks, and norm forensics.
- [07 — SynOP Central Hub Transpiler](07-synop-central-hub-transpiler.md) — PyTorch, HuggingFace, and JAX bidirectional translation.
- [08 — Polyglot Interop & Game Engines](08-polyglot-interop-and-engines.md) — C99/C++20, UE5, C#/Unity IL2CPP, Java 23, KMP, Go cgo, Android, and iOS.
- [Concept — Calibrated System-1 Decisions & RLCD](../concepts/calibrated-decisions-and-rlcd.md) · [Concept — Looped Models & DLoop Acceleration](../concepts/looped-models-and-dloop-acceleration.md) · [Concept — Multimodal, Looped Diffusion, Intern-S2-Mobius & Physical AI](../concepts/multimodal-looped-diffusion-and-physical-ai.md)
