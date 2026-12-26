# 08 — Polyglot Native Interop & Game / Mobile Engines

:::tldr
- **Goal** | Run SynOP's pure-Rust compute, native CUTLASS 3.x (CuTe + PVT/EVT) & SubCubic-LLM (`arXiv:2612.40290`), safety, diagnostics, **31 live post-training/RL trainers**, 6-domain multimodal/looped-diffusion/ASR/video/physical-AI primitives, calibrated decisions, looped-model/DLoop primitives, and transpiler across **7 host languages** (**Rust, Python, TypeScript, C99/C++20, C#/Unity, Java 23/Kotlin, Go**) and 4 game/mobile engines from one zero-dependency native core.
- **Order** | Understand the 7-language zero-dependency ABI firewall -> verify the zero-dependency matrix -> follow the `synop-xtask` SSOT codegen loop -> integrate your language or engine playbook -> run the 7-gate polyglot CI suite.
- **Guarantee** | 20 `ZERO_EXT` core crates, 0 NumPy, 0 runtime npm packages, 0 external C/C++ libs, 0 NuGet packages, 0 runtime JARs, 0 external Go modules, **1,863** C99 symbols, **195** size-locked PODs, and a `dlclose`-safe 1032B TLS `PanicFirewall`.
:::

## 1. 7-Language Zero-Dependency Polyglot ABI Topology

One 22-crate Rust workspace (**20 core/FFI/xtask crates with `ZERO_EXT`**) fans out natively or through three thin bridges (`PyO3 0.23`, `Node-API v9`, and `libsynop_ffi` built as both `cdylib` and `staticlib`) to every supported desktop, server, game, and mobile runtime.

```mermaid
flowchart LR
    CORE["Pure-Rust SynOP Core<br/>20 ZERO_EXT Crates (22 Total)<br/>#![forbid(unsafe_code)]"]:::copper

    subgraph BRIDGES["Native Bridges (Zero Python.h / V8 / External SDK)"]
        DIRECT["Direct Rust Crate API<br/>0 External Crates"]:::safe
        PYB["PyO3 0.23 + maturin<br/>0 NumPy / 0 Torch"]
        NAPIB["Pure C Node-API v9<br/>0 Runtime npm Deps"]
        FFIB["libsynop_ffi (C99 ABI)<br/>1,863 Symbols · 195 PODs<br/>PanicFirewall 1032B TLS"]:::safe
    end

    subgraph HOSTS["7 Zero-Dependency Host Languages"]
        RS["Rust 1.85+<br/>TypedTensor · VerifiedGrads"]
        PY["Python 3.11+<br/>33 DTypes · Zero-Dep"]
        TS["TypeScript / Node 20+<br/>Float32Array · using"]
        CPP["C99 &amp; C++20<br/>-pedantic · -fno-exceptions"]
        CS["C# / .NET 8<br/>netstandard2.1 · 0 NuGet"]
        JVM["Java 23 &amp; Kotlin (KMP)<br/>Panama FFM · 0 JARs"]
        GO["Go 1.22+ (cgo)<br/>io.Closer · 0 Go Mods"]
    end

    subgraph ENGINES["4 Game &amp; Mobile Engines"]
        UE5["Unreal Engine 5.3+<br/>SynOP.uplugin"]
        UNITY["Unity 2022.3+ UPM<br/>Mono + IL2CPP __Internal"]
        ANDROID["Android ART AAR<br/>74 JNI Ops · DirectBuf"]
        IOS["iOS XCFramework<br/>SynOPFFI.xcframework"]
    end

    CORE --> DIRECT
    CORE --> PYB
    CORE --> NAPIB
    CORE --> FFIB

    DIRECT --> RS
    PYB --> PY
    NAPIB --> TS
    FFIB --> CPP
    FFIB --> CS
    FFIB --> JVM
    FFIB --> GO

    CPP --> UE5
    CS --> UNITY
    JVM --> ANDROID
    JVM --> IOS
```

Every C99 entry point in `crates/synop-ffi` enforces three hard ABI contracts so game editors, JVMs, Go servers, and mobile sandboxes never crash across the native boundary.

:::cards
@card [ZERO-PANIC] `PanicFirewall` (`firewall.rs`)
All 1,863 C99 symbols execute inside `ffi_guard(...)` (`std::panic::catch_unwind(AssertUnwindSafe(...))`), mapping every failure or panic to fixed-width `SynopStatus` (`uint32_t`: `0..6` or `255`).

@card [DLCLOSE-SAFE] 1032B `!needs_drop` TLS `ErrorSlot`
Error details live in a `#[repr(C)]` `Copy` struct (`code: u32`, `len: u32`, `msg: [u8; 1024]`) with no TLS destructor—safe for UE5 hot-reload and Unity Editor domain reload via `dlclose`/`FreeLibrary`.

@card [4-LAYER LOCK] 195 Size-Verified PODs
Every `#[repr(C)]` POD (including `SynopSubCubicConfig` 40B and `SynopSubCubicPlanResult` 32B) is compile/test-asserted simultaneously in Rust (`size_of`), C99/C++20 (`SYNOP_STATIC_ASSERT`), C# (`Unsafe.SizeOf`), Java 23 Panama (`MemoryLayout.byteSize`), and Go (`unsafe.Sizeof`) via `cpp/include/synop/synop_c*.h`.
:::

### Zero-Dependency Verification Matrix Across All 7 Host Languages

Every host binding is verified directly from its build manifest to require **zero third-party runtime libraries**:

| Host Language | Manifest / Source of Truth | External Runtime Dependencies | Native Transport & Safety Contract | Runnable Example |
| :--- | :--- | :---: | :--- | :--- |
| **Rust 1.85+** | `Cargo.toml` + `crates/*/Cargo.toml` | **0 (`ZERO_EXT` across 20 core/FFI/xtask crates)** | Direct Rust API (`pyo3` optional only under `--features python`) | [`examples/looped_quant_decision_dloop.rs`](https://github.com/synop-rs/SynOP/blob/main/examples/looped_quant_decision_dloop.rs) |
| **Python 3.11+** | `pyproject.toml` | **0 (0 NumPy · 0 PyTorch · 0 SciPy)** | `PyO3 0.23` + `maturin`; 33-DType `tolist()` to built-in `list` | [`cutlass_evt_subcubic_quickstart.py`](https://github.com/synop-rs/SynOP/blob/main/examples/python/cutlass_evt_subcubic_quickstart.py) · [`multimodal_6domains_quickstart.py`](https://github.com/synop-rs/SynOP/blob/main/examples/python/multimodal_6domains_quickstart.py) · [`05_quant_decision_looped_dloop.py`](https://github.com/synop-rs/SynOP/blob/main/examples/python/05_quant_decision_looped_dloop.py) |
| **TypeScript / Node 20+** | `ts/package.json` | **0 runtime `dependencies`** | Pure C Node-API v9 (`synop_node.node`), TC39 `using`, zero V8 headers | [`examples/typescript/looped_decision_dloop.ts`](https://github.com/synop-rs/SynOP/blob/main/examples/typescript/looped_decision_dloop.ts) |
| **C99 & C++20** | `cpp/CMakeLists.txt` | **0 external C/C++ libs** (`libsynop_ffi` + `-lm` only) | Pure ISO C99 (`-pedantic`) + header-only C++20 (`-fno-exceptions -fno-rtti`) | [`examples/cpp/c99_quickstart.c`](https://github.com/synop-rs/SynOP/blob/main/examples/cpp/c99_quickstart.c) · [`cpp20_quant_decision_dloop.cpp`](https://github.com/synop-rs/SynOP/blob/main/examples/cpp/cpp20_quant_decision_dloop.cpp) |
| **C# / .NET 8 / Unity** | `csharp/src/SynOP/SynOP.csproj` | **0 NuGet packages** | `netstandard2.1;net8.0` P/Invoke, `Span<T>`, `IDisposable`, IL2CPP `__Internal` | [`examples/csharp/Program.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/csharp/Program.cs) |
| **Java 23 / Kotlin** | `jvm/synop-java/build.gradle.kts` | **0 runtime JARs** (JUnit 5 test-only) | Built-in JDK 23 `java.lang.foreign` Panama FFM (`Arena`, `MethodHandle`), 0 JNI C glue | [`examples/java/SynopQuickstart.java`](https://github.com/synop-rs/SynOP/blob/main/examples/java/SynopQuickstart.java) |
| **Go 1.22+ (cgo)** | `go/go.mod` | **0 external Go modules** | Standard `cgo` over `libsynop_ffi`, `runtime.LockOSThread` TLS, `io.Closer` RAII | [`go/examples/quickstart/main.go`](https://github.com/synop-rs/SynOP/blob/main/go/examples/quickstart/main.go) |

---

## 2. FFI Call & Cleanup Sequence

Every C99 call clears thread-local error state, traps panics before returning across `extern "C"`, and relies on deterministic paired frees (`synop_string_free` / `*_free`).

```mermaid
sequenceDiagram
    autonumber
    participant Host as Host Runtime
    participant Firewall as PanicFirewall
    participant Core as Rust Core
    participant TLS as ErrorSlot TLS

    Host->>Firewall: Call C99 symbol (libsynop_ffi)
    Firewall->>TLS: Clear 1032B Copy slot (!needs_drop)
    Firewall->>Core: NonNull check + catch_unwind
    Core-->>Firewall: Ok(result) or Err / trapped panic
    Firewall->>TLS: On error: store SynopStatus + UTF-8 msg
    Firewall-->>Host: Return SynopStatus (0..6 or 255)
    Host->>TLS: synop_last_error_utf8(&len) if != SYNOP_OK
    Host->>Firewall: synop_string_free / *_free (cleanup)
```

### Adding a New Operator via `synop-xtask` SSOT Codegen

All 7 host languages stay locked to `synop-opschema::CORE_OP_TABLE` and `SCHEMA_ABI_VERSION` (Go consumes `generated/include/synop_abi.h` directly via cgo). Never hand-edit files under `generated/`.

:::steps
#### 1. Edit `synop-opschema`
Register the operator once in `crates/synop-opschema/` (`CORE_OP_TABLE`) and bump `SCHEMA_ABI_VERSION` if the wire layout changes.

#### 2. Run `synop-xtask codegen`
Atomically regenerate all 6 generated schema artifacts:
- `generated/include/synop_abi.h` (C99, C++20, Go cgo, UE5, iOS `cinterop`)
- `generated/python/synop_opschema.py` (Python)
- `generated/ts/synop_opschema.ts` (TypeScript, synced to `ts/src/_opschema_generated.ts`)
- `generated/csharp/SynopOpSchema.g.cs` (C# / .NET / Unity UPM)
- `generated/java/SynopOpSchema.java` (Java 23 / Android JNI)
- `generated/kotlin/SynopOpSchema.kt` (Kotlin Multiplatform)

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen
```

#### 3. Stage Engine Packages & Verify `--check`
Sync staged bindings (`node ts/scripts/stage-native.mjs`, `./scripts/pack_unreal_plugin.sh`, `./scripts/pack_unity_upm.sh`) and run the CI zero-drift gate:

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

#### 4. Run the 7-Language Parity Suite
Execute Rust `synop-ffi`/`synop-translate`, CTest (`-pedantic` + `-fno-exceptions -fno-rtti`), Python `pytest`, Node 20 `npm test`, `dotnet test`, Gradle `:synop-java:test` + `:synop-kmp`, and Go `go test -v ./...` (commands in Deep Reference).
:::

---

## 3. Language & Engine Integration Playbooks

Select your target runtime below for build commands, memory/error lifecycles, verified copy-paste code, runnable example files, and platform gotchas.

:::tabs group=lang
@tab [rs] Rust
**Transport**: Direct zero-cost Rust workspace (`20 ZERO_EXT` core/FFI/xtask crates; `#![forbid(unsafe_code)]` across pure-Rust core crates).
**Runnable Examples**: [`examples/looped_quant_decision_dloop.rs`](https://github.com/synop-rs/SynOP/blob/main/examples/looped_quant_decision_dloop.rs) · [`examples/mnist_train.rs`](https://github.com/synop-rs/SynOP/blob/main/examples/mnist_train.rs)

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop --example looped_quant_decision_dloop
CUDA_VISIBLE_DEVICES= cargo run -p synop --example mnist_train
```

```rust
use synop_compute::{
    apply_additive_mask, fp8_scaled_linear, quantize_weight_to_fp8_e4m3, softmax_mask_safe,
    ComputeContext, DenseTensor, Finite, MaskSafe, TypedTensor,
};
use synop_framework::{
    depth_distillation_step, DepthDistillationConfig, DepthDistillationMode,
};
use synop_nn::{dloop_stage_confidence, DLoopConfidenceMetric};
use synop_serve::RecurrentKvCacheMode;

let ctx = ComputeContext::cpu(4)?;
let scores = TypedTensor::<Finite>::from_f32_slice(&ctx, &[2, 2], &[1.0, 2.0, 0.5, 1.5])?;
let mask = TypedTensor::<MaskSafe>::causal_mask_f32(&ctx, 2)?;
let probs = softmax_mask_safe(&ctx, &apply_additive_mask(&ctx, &scores, &mask)?)?;

let w = DenseTensor::from_f32_slice(&ctx, &[2, 32], &[0.1; 64])?;
let x = DenseTensor::from_f32_slice(&ctx, &[1, 32], &[0.25; 32])?;
let (w_fp8, w_scale) = quantize_weight_to_fp8_e4m3(&ctx, &w, true)?;
let _y = fp8_scaled_linear(&ctx, &x, &w_fp8, &w_scale, false, None)?;
let conf = dloop_stage_confidence(&[0.92, 0.88, 0.95], DLoopConfidenceMetric::SumLogProb)?;
let slots = RecurrentKvCacheMode::LastLoop.effective_loop_slots(4);
let dd = depth_distillation_step(
    &[0.6, 1.4, -0.2], &[0.5, 1.9, -0.4], None, Some(1), 1, 2,
    &DepthDistillationConfig::default().with_max_loops(4).with_mode(DepthDistillationMode::Ladder),
)?;
println!("shape={:?} dloop={conf:.4} kv_slots={slots} accept={:.3}",
    probs.as_dense().dims(), dd.self_spec_accept_prob);
```

- **Lifecycle & Safety**: Compile-time `TypedTensor<Finite | MaskSafe | Unverified>`, affine `VerifiedGrads::clip_and_verify`, and `DTypeCompatibilityResolver` for heterogeneous multi-GPU meshes.

@tab [py] Python
**Transport**: `PyO3 0.23` + `maturin` (`src/python/`, `python/synop/`). Heavy kernels release the GIL (`py.allow_threads(...)`), `Tensor.tolist()` supports all **33 SynOP DTypes**, and `.venv` runs 100% of SynOP with **0 NumPy / 0 PyTorch / 0 SciPy** (installing `torch` + `transformers` enables optional live `verify_pytorch_equivalence` and `verify_huggingface_live`).
**Runnable Examples**: [`examples/python/05_quant_decision_looped_dloop.py`](https://github.com/synop-rs/SynOP/blob/main/examples/python/05_quant_decision_looped_dloop.py) · [`examples/python/01_mnist_basics.py`](https://github.com/synop-rs/SynOP/blob/main/examples/python/01_mnist_basics.py)

```bash
CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv --features python
CUDA_VISIBLE_DEVICES= .venv/bin/python examples/python/05_quant_decision_looped_dloop.py
```

```python
import synop
from synop import compute, distill, nn, rl, serve, translate

x = synop.Tensor.from_list([0.25] * 32, [1, 32])
w = synop.Tensor.from_list([((i % 11) - 5) * 0.05 for i in range(64)], [2, 32])
compute.assert_finite(x, "input_x")
w_fp8, w_scale = compute.quantize_fp8_e4m3(w, per_channel=True)
y = compute.fp8_scaled_linear(x, w_fp8, w_scale, is_e5m2=False)

conf = nn.dloop_stage_confidence([0.92, 0.88, 0.95], metric="sum_log_prob")
slots = serve.recurrent_kv_effective_slots("last_loop", 4)
dec = serve.score_decision_candidates([2.2, -0.3], temperature=1.0)
gate = serve.evaluate_escalation_gate(dec["probabilities"], 0.70, 0.15, 0.65)
dd = distill.depth_distillation_step([0.6, 1.4, -0.2], [0.5, 1.9, -0.4], student_depth=1, teacher_depth=2)
dialects = translate.supported_dialects()  # Zero external ML deps required
print(y.tolist(), conf, slots, gate["fast_accepted"], dd["self_spec_accept_prob"], len(dialects))
```

- **Lifecycle & Errors**: `#[pyclass]` ties Rust drops to Python object finalization; Rust errors map to `ValueError` / `RuntimeError`.
- **Gotchas**: Never mix `pip install` into a `uv`-managed `.venv`; prefix CPU tests with `CUDA_VISIBLE_DEVICES=` when GPU runs are active.

@tab [ts] TypeScript
**Transport**: Pure C Node-API v9 (`crates/synop-node`, `@synop-rs/synop`, **0 runtime npm dependencies**, zero V8 C++ headers). Accepts and returns zero-copy `Float32Array` buffers and implements TC39 `using` / `[Symbol.dispose]()` on all handles.
**Runnable Examples**: [`examples/typescript/looped_decision_dloop.ts`](https://github.com/synop-rs/SynOP/blob/main/examples/typescript/looped_decision_dloop.ts) · [`examples/typescript/minimal_inference.ts`](https://github.com/synop-rs/SynOP/blob/main/examples/typescript/minimal_inference.ts)

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-node --release
SYNOP_PROFILE=release node ts/scripts/stage-native.mjs
cd ts && npm run build && npm test
```

```ts
import { SynopTranslateHub, Tensor, compute, framework, nn, rl, serve } from "@synop-rs/synop";

{
  using scores = Tensor.fromFloat32Array(new Float32Array([1, 2, 0.5, 1.5]), [2, 2]);
  compute.assertFinite(scores);
  using mask = compute.causalMaskF32(2);
  using masked = scores.add(mask);
  using probs = compute.softmaxMaskSafe(masked);

  const dloop = nn.dloopStageConfidence([0.92, 0.88, 0.95], "sum_log_prob");
  const slots = serve.recurrentKvEffectiveSlots("last_loop", 4);
  const dec = serve.scoreDecisionCandidates([2.2, -0.3], 1.0);
  const gate = serve.evaluateEscalationGate(dec.probabilities, 0.70, 0.15, 0.65);
  const rlcd = rl.calibratedDecisionLoss([2.2, -0.3], 0, { rule: "hybrid" });
  const dd = framework.depthDistillationStep([0.6, 1.4, -0.2], [0.5, 1.9, -0.4], {
    studentDepth: 1,
    teacherDepth: 2,
    maxLoops: 4,
  });
  console.log("probs:", probs.toFloat32Array(), dloop, slots, gate.fastAccepted, rlcd.totalLoss, dd.selfSpecAcceptProb);
} // Deterministic Rust drop on block exit — zero GC lag

const dialects = SynopTranslateHub.supportedDialects();
```

- **Lifecycle & Errors**: `stage-native.mjs` copies `target/<profile>/libsynop_node.{so,dylib,dll}` to `ts/synop_node.node` and syncs `generated/ts/synop_opschema.ts` -> `ts/src/_opschema_generated.ts`. `SynopStatus` failures throw JS `Error`; package passes strict `tsc --noEmit`.
- **Gotchas**: Referencing a disposed `using` handle throws immediately; set `SYNOP_PROFILE=release` for release binaries (defaults to `debug`).

@tab [cpp] C99 / C++20
**Transport**: Pure ISO C99 `libsynop_ffi` + header-only C++20 (`cpp/include/synop/`, **0 external C/C++ libs**). Passes `gcc -std=c99 -Wall -Wextra -Werror -pedantic` and `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`.
**Runnable Examples**: [`examples/cpp/c99_quickstart.c`](https://github.com/synop-rs/SynOP/blob/main/examples/cpp/c99_quickstart.c) · [`examples/cpp/cpp20_quant_decision_dloop.cpp`](https://github.com/synop-rs/SynOP/blob/main/examples/cpp/cpp20_quant_decision_dloop.cpp)

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DSYNOP_FFI_LIB_DIR=$PWD/target/release
cmake --build cpp/build && ctest --test-dir cpp/build --output-on-failure
```

```cmake
target_include_directories(my_app PRIVATE ${SYNOP_ROOT}/cpp/include ${SYNOP_ROOT}/generated/include)
target_link_libraries(my_app PRIVATE ${SYNOP_ROOT}/target/release/libsynop_ffi.so m)
```

```cpp
#include <array>
#include <cstdio>
#include "synop/synop.hpp"

const std::array<int64_t, 2> dims{2, 2};
const std::array<float, 4> raw_logits{1.0f, 2.0f, 0.5f, 1.5f};
auto logits = synop::TypedTensor<synop::FiniteState>::from_f32_finite(raw_logits, dims);
auto mask   = synop::TypedTensor<synop::MaskSafeState>::causal_mask_f32(2);
auto dloop  = synop::nn::dloop_stage_confidence(std::array<float, 3>{0.92f, 0.88f, 0.95f});
auto slots  = synop::serve::recurrent_kv_effective_slots(synop::serve::RecurrentKvCacheMode::LastLoop, 4);
if (!logits || !mask || !dloop || !slots) {
    std::fprintf(stderr, "SynOP error %u: %s\n", logits.error().code, logits.error().message);
}
```

- **Lifecycle & Errors**: 8-byte move-only RAII handles (`synop::Tensor`, `synop::translate::OwnedCString`), `synop::Expected<T>` carrying a fixed 288B `synop::ErrorInfo`, and zero-byte compile-time `TypedTensor<FiniteState | MaskSafeState | UnverifiedState>` (`sizeof == 8`).
- **Gotchas**: Mark native C callbacks `noexcept` and return a `SynopStatus` code—never unwind C++ exceptions across `libsynop_ffi`.

@tab [ue5] Unreal Engine 5
**Transport**: `unreal/Plugins/SynOP/` (UE 5.3+, C++20 `-fno-exceptions -fno-rtti`). All 4 plugin headers pass `cpp/tests/ue5_adapter_test.cpp` with all 15 invasive Unreal/Windows macros pre-defined (`check`, `verify`, `ensure`, `checkf`, `TEXT`, `PI`, `TRUE`, `FALSE`, `ERROR`, `near`, `far`, `small`, `interface`, `min`, `max`).

```bash
# Validates SynOP.uplugin, builds synop-ffi (release), stages headers + synop_abi.h + native libs
CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh
# Optional flags: --skip-rust | --debug
```

**Clean UHT Split**: `SynopVecEnvBridge.h` provides pure C++20 `ISynopVecEnvHandler` / `FSynopVecEnvBridge` (synchronous on the game thread, zero hidden threads); `SynopVecEnvComponent.h` wraps it in a Blueprint-spawnable `UCLASS()`.

```cpp
UCLASS(ClassGroup = (SynOP), meta = (BlueprintSpawnableComponent))
class UMyAgentEnvComponent : public USynopVecEnvComponent {
    GENERATED_BODY()
public:
    synop::Expected<void> OnResetEnv(size_t EnvIndex, std::optional<uint64_t> Seed, std::span<float> OutObs) noexcept override {
        std::fill(OutObs.begin(), OutObs.end(), 0.0f);
        return {};
    }
    synop::Expected<synop::rl::EnvStepOutput> OnStepEnv(size_t EnvIndex, std::span<const float> Action, std::span<float> OutObs) noexcept override {
        return synop::rl::EnvStepOutput{/*reward=*/1.0f, /*terminated=*/false, /*truncated=*/false};
    }
};
```

- **Install**: Copy `unreal/Plugins/SynOP/` (populated under `Source/ThirdParty/SynOPFFI/{Include/synop,GeneratedInclude/synop_abi.h,Lib}`) into `<Project>/Plugins/SynOP/`, enable `"SynOP"` in `.uproject`, and regenerate project files.
- **Gotchas**: Keep `*.generated.h` as the final `#include`; call `Bridge.Shutdown()` in `EndPlay()` before PIE teardown.

@tab [cs] C# / Unity
**Transport**: P/Invoke targeting `netstandard2.1` (C# 9.0, Unity 2021.3+ Mono & IL2CPP AOT) and `net8.0` (`csharp/`, `unity/Packages/com.synop.runtime/`, **0 NuGet runtime packages**). `SynopNativeLib.LibName` switches to `[DllImport("__Internal")]` under `(UNITY_IOS || UNITY_TVOS || UNITY_VISIONOS || UNITY_WEBGL) && !UNITY_EDITOR` (static `libsynop_ffi.a`) and `"synop_ffi"` elsewhere.
**Runnable Examples**: [`examples/csharp/Program.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/csharp/Program.cs) · [`examples/unity/SynopTextureClassifier.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopTextureClassifier.cs)

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln -c Release
LD_LIBRARY_PATH=$PWD/target/release CUDA_VISIBLE_DEVICES= dotnet run --project examples/csharp/SynopQuickstart.csproj -c Release
# Unity UPM package staging (optional flags: --skip-rust | --skip-dotnet | --debug)
CUDA_VISIBLE_DEVICES= ./scripts/pack_unity_upm.sh
```

```csharp
using System;
using SynOP.Core;
using SynOP.Nn;
using SynOP.Rl;
using SynOP.Serve;
using SynOP.Translate;

using var fin = TypedTensorOps.FromF32Finite(
    stackalloc float[] { 1.0f, 2.0f, 0.5f, 1.5f }, stackalloc long[] { 2, 2 }).Unwrap();
using var mask = TypedTensorOps.CausalMaskF32(2).Unwrap();
using var masked = TypedTensorOps.ApplyAdditiveMask(fin, mask).Unwrap();
using var probs = masked.SoftmaxMaskSafe().Unwrap();

float dloop = NnUtils.DLoopStageConfidence(stackalloc float[] { 0.92f, 0.88f, 0.95f }).Unwrap();
nuint slots = ServeRuntime.RecurrentKvEffectiveSlots(RecurrentKvCacheMode.LastLoop, 4).Unwrap();
var dec = ServeRuntime.ScoreDecisionCandidates(stackalloc double[] { 2.2, -0.3 }, 1.0).Unwrap();
var gate = ServeRuntime.EvaluateEscalationGate(dec.Probabilities, 0.70, 0.15, 0.65).Unwrap();
var dd = RlOps.DistillDepthStep(
    stackalloc double[] { 0.6, 1.4, -0.2 }, stackalloc double[] { 0.5, 1.9, -0.4 },
    studentDepth: 1, teacherDepth: 2, maxLoops: 4).Unwrap();
string hub = SynopTranslationHub.TranslateSymbolThroughHubJson("pytorch", "F.silu", "jax_flax_linen").Unwrap();
Console.WriteLine($"dloop={dloop:F4} slots={slots} fastAccept={gate.FastAccepted} ddAccept={dd.Summary.SelfSpecAcceptProb:F3} hub={hub}");
```

- **Install & Callbacks**: Add `unity/Packages/com.synop.runtime/package.json` via Unity Package Manager (**Add package from disk...**). Static `[AOT.MonoPInvokeCallback(typeof(...))]` trampolines pin context via `GCHandle` (freed in `drop_fn`). For Unity `NativeArray<float>` zero-GC round-trips, use `SynopUnityExtensions.FromNativeArrayFinite`.
- **Gotchas**: Never pass instance lambdas as native function pointers under IL2CPP; keep Unity scripts in `Runtime/Unity/` (`SynOP.Unity.asmdef`) to avoid `.asmdef` collisions with `SynOP.dll`.

@tab [java] Java 23 FFM
**Transport**: JDK 23 Panama FFM (`jvm/synop-java`, **0 runtime JAR dependencies**) binding C99 symbols and `StructLayout`s directly via `java.lang.foreign.Linker`, `MethodHandle`, and `MemorySegment`—zero C JNI code.
**Runnable Example**: [`examples/java/SynopQuickstart.java`](https://github.com/synop-rs/SynOP/blob/main/examples/java/SynopQuickstart.java)

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
cd jvm && CUDA_VISIBLE_DEVICES= ./gradlew :synop-java:test
```

```java
import rs.synop.core.TypedTensor;
import rs.synop.nn.Nn;
import rs.synop.nn.NnEnums.DLoopConfidenceMetric;
import rs.synop.rl.Rl;
import rs.synop.rl.RlEnums.DepthDistillationDivergence;
import rs.synop.rl.RlEnums.DepthDistillationMode;
import rs.synop.serve.RecurrentKvCacheMode;
import rs.synop.serve.Serve;
import rs.synop.translate.SynopTranslate;

try (var fin = TypedTensor.fromF32Finite(new float[]{1.0f, 2.0f, 0.5f, 1.5f}, new long[]{2, 2}).unwrap();
     var mask = TypedTensor.causalMaskF32(2).unwrap();
     var masked = TypedTensor.applyAdditiveMask(fin, mask).unwrap();
     var probs = TypedTensor.softmaxMaskSafe(masked).unwrap()) {
    float dloop = Nn.dloopStageConfidence(new float[]{0.92f, 0.88f, 0.95f}, DLoopConfidenceMetric.SUM_LOG_PROB).unwrap();
    long slots = Serve.recurrentKvEffectiveSlots(RecurrentKvCacheMode.LAST_LOOP, 4).unwrap();
    var dec = Serve.scoreDecisionCandidates(new double[]{2.2, -0.3}, 1.0, null).unwrap();
    var gate = Serve.evaluateEscalationGate(dec.probabilities(), 0.70, 0.15, 0.65).unwrap();
    var dd = Rl.distillDepthStep(
            new double[]{0.6, 1.4, -0.2}, new double[]{0.5, 1.9, -0.4}, null,
            1L, 1, 2, 4, 1.0, DepthDistillationMode.LADDER, DepthDistillationDivergence.FORWARD_KL,
            1.0, 0.25, 0.0).unwrap();
    String dialects = SynopTranslate.supportedDialectsJson().unwrap();
    System.out.printf("dloop=%.4f slots=%d fast=%b dd=%.3f dialects=%s%n",
            dloop, slots, gate.fastAccepted(), dd.result().selfSpecAcceptProb(), dialects);
}
```

- **Lifecycle**: `SyncVecEnv.close()` frees the native Rust handle **first** (so Rust invokes `drop_fn` while upcall stubs stay alive), then closes the callback `Arena`.
- **Gotchas**: Pass `--enable-native-access=ALL-UNNAMED` on JDK 23+; never close a shared callback `Arena` before closing its owning native handle.

@tab [android] Android AAR
**Transport**: Compact C99 JNI bridge (`jvm/synop-jni`, `jvm/synop-android`, **74 / 74** JNI parity methods) for Android ART Java 17 (no Panama FFM). Uses zero-copy `ByteBuffer.allocateDirect(...).order(ByteOrder.nativeOrder())` (`GetDirectBufferAddress`) and `JavaVM` + `GlobalRef` for `SyncVecEnv` callbacks.

```bash
# Requires: ANDROID_NDK_HOME, rustup targets aarch64-linux-android + x86_64-linux-android, `cargo install cargo-ndk`
./scripts/pack_android_aar.sh          # Builds arm64-v8a + x86_64 (API 26) -> jvm/synop-android/src/main/jniLibs/
cd jvm && ./gradlew :synop-android:assembleRelease
```

```java
SynopEnvCallback cb = new SynopEnvCallback() {
    @Override public int onReset(int envIdx, boolean hasSeed, long seed, float[] outObs) {
        java.util.Arrays.fill(outObs, 0.0f);
        return SynopJniBridge.SYNOP_OK;
    }
    @Override public int onStep(int envIdx, float[] action, float[] outObs, float[] outRewardAndFlags) {
        outRewardAndFlags[OUT_REWARD_INDEX] = 1.0f;
        outRewardAndFlags[OUT_TERMINATED_INDEX] = 0.0f;
        outRewardAndFlags[OUT_TRUNCATED_INDEX] = 0.0f;
        return SynopJniBridge.SYNOP_OK;
    }
};
```

- **Gotchas**: Heap-backed `ByteBuffer.allocate(...)` fails direct-address extraction—always use `allocateDirect(...)`; pass `--arm64-only` to `pack_android_aar.sh` for faster device iteration, and close `SyncVecEnv` in `Activity.onDestroy`.

@tab [kmp] KMP / iOS
**Transport**: `jvm/synop-kmp` `commonMain` `expect`/`actual` backed by `jvmMain` (`:synop-java` Panama FFM), `androidMain` (`:synop-jni` + pure-Kotlin `SynopTranslateKmp` layout/equivalence kernels), and `iosMain` (`libsynop_ffi.a` + all 18 ISO C99 headers `cpp/include/synop/synop_c*.h` via Kotlin/Native `cinterop`).

```bash
# Requires: macOS Xcode (`xcodebuild`), rustup targets aarch64-apple-ios & aarch64-apple-ios-sim
./scripts/pack_ios_xcframework.sh
# Outputs: ios/build/SynOPFFI.xcframework (device arm64 + simulator arm64 + ios/module.modulemap)
```

```kotlin
// Shared commonMain code — compiles identically for JVM, Android, and iOS
val receipt = SynopTranslateKmp.transpileHfConfig(configJson, targetDialect = "pytorch")
val transposed = SynopTranslateKmp.transpose2dF32(weights, rows = 32, cols = 16)
```

- **Gotchas**: `xcodebuild -create-xcframework` runs on macOS only (Linux CI compiles `jvmMain` and `androidMain` with `kotlinc -Werror`); wrap Kotlin objects passed into `iosMain` C callbacks with `kotlinx.cinterop.StableRef.create(obj)` and dispose in `drop_fn`.

@tab [go] Go (cgo)
**Transport**: Standard Go 1.22+ `cgo` module `github.com/synop-rs/SynOP/go` (`go/synop`, **0 external Go modules**) linking directly against `libsynop_ffi` and the pure C99 headers in `cpp/include/synop/synop_c*.h` + `generated/include/synop_abi.h`.
**Runnable Example**: [`go/examples/quickstart/main.go`](https://github.com/synop-rs/SynOP/blob/main/go/examples/quickstart/main.go) · **Architecture Spec**: [13 — Go 1.22+ cgo Interop Blueprint](../architecture/13-go-cgo-interop.md)

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
cd go && CUDA_VISIBLE_DEVICES= go test -v ./...
cd go && CUDA_VISIBLE_DEVICES= go run ./examples/quickstart
```

```go
package main

import (
	"fmt"
	"log"

	"github.com/synop-rs/SynOP/go/synop"
)

func main() {
	// 1. Idiomatic RAII (`defer Close()`) + compile-time FiniteTensor / MaskSafeTensor typestate.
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

	// 2. NAVER DLoop confidence + Dory 2.0 LastLoop KV slot policy.
	dloopConf, err := synop.DLoopStageConfidence([]float32{0.92, 0.88, 0.95}, synop.DLoopSumLogProb)
	if err != nil {
		log.Fatal(err)
	}
	kvSlots, err := synop.RecurrentKvEffectiveSlots(synop.RecurrentKvLastLoop, 4)
	if err != nil {
		log.Fatal(err)
	}

	// 3. Layer 5 Calibrated Decision Scoring, Newton Temperature Calibration & Escalation Gate.
	temp, err := synop.FitTemperatureNewton(
		[]float64{2.5, -0.5, -0.2, 2.0}, 2, 2, []int{0, 1}, 64,
	)
	if err != nil {
		log.Fatal(err)
	}
	candProbs, summary, err := synop.ScoreDecisionCandidates([]float64{2.2, -0.3}, temp, nil)
	if err != nil {
		log.Fatal(err)
	}
	gate, err := synop.EvaluateEscalationGate(candProbs, 0.70, 0.15, 0.65)
	if err != nil {
		log.Fatal(err)
	}

	// 4. Layer 6 RLCD Proper Scoring Loss, Bounded Reward & Elastic Depth Distillation.
	rlcdProbs, _, rlcd, err := synop.CalibratedDecisionLoss(
		[]float64{2.2, -0.3}, []float64{1.9, -0.1}, 0, synop.ScoringHybrid, 0.05, temp,
	)
	if err != nil {
		log.Fatal(err)
	}
	reward, err := synop.RlcdReward(rlcdProbs, 0, synop.ScoringBrier)
	if err != nil {
		log.Fatal(err)
	}
	_, ddRes, err := synop.DepthDistillationStep(
		[]float64{0.6, 1.4, -0.2}, []float64{0.5, 1.9, -0.4}, nil,
		1, 1, 2, 4, 1.0, synop.DepthDistillLadder, synop.DepthDistillForwardKL, 1.0, 0.25, 0.0,
	)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("dloop=%.4f kv_slots=%d fast_accept=%v conf=%.3f rlcd=%.4f reward=%.4f dd_accept=%.3f\n",
		dloopConf, kvSlots, gate.FastAccepted, summary.Confidence, rlcd.TotalLoss, reward, ddRes.SelfSpecAcceptProb)
}
```

- **Lifecycle & Errors**: Every opaque native handle (`Tensor`, `FiniteTensor`, `MaskSafeTensor`, `DecodeGraphBucketRunner`) implements `io.Closer` (`Close() error`, idempotent and nil-safe) plus `runtime.SetFinalizer` / `runtime.KeepAlive` guards for deterministic `defer t.Close()` cleanup. Non-`SYNOP_OK` statuses pin the goroutine (`runtime.LockOSThread()`) across the FFI call and thread-local `synop_last_error_utf8` read, returning `*synop.Error` compatible with `errors.Is(err, synop.ErrNonFinite)`.
- **Gotchas**: Requires `CGO_ENABLED=1` and a C99 compiler; for release binaries outside `go test`, export `LD_LIBRARY_PATH=$PWD/target/release` (Linux) or `DYLD_LIBRARY_PATH=$PWD/target/release` (macOS).
:::

---

## 4. Related Architecture Blueprints & Concept Guides

- [11 — C# / Unity IL2CPP Interop Blueprint](../architecture/11-csharp-unity-interop.md)
- [12 — Java / Kotlin / Android / iOS Interop Blueprint](../architecture/12-java-kotlin-mobile-interop.md)
- [13 — Go 1.22+ cgo Interop Blueprint](../architecture/13-go-cgo-interop.md)
- [Concept — Calibrated System-1 Decisions & RLCD](../concepts/calibrated-decisions-and-rlcd.md)
- [Concept — Looped Models & DLoop Acceleration](../concepts/looped-models-and-dloop-acceleration.md)
- [Concept — Multimodal, Looped Diffusion, Intern-S2-Mobius & Physical AI](../concepts/multimodal-looped-diffusion-and-physical-ai.md)

### 6-Domain Multimodal, Looped Diffusion & Physical AI Polyglot Surface (15 Symbols · 8 Fixed-Layout PODs · 7-Language Parity)

All 15 cross-domain primitives are exposed in `libsynop_ffi` (`synop_c_compute.h`, `synop_c_nn.h`, `synop_c_rl.h`) with **100% native wrapper parity across all 7 host languages** (Rust, Python zero-NumPy, TypeScript Node-API v9, C99/C++20, C#/.NET 8, Java 23 Panama FFM, and Go 1.22+ cgo):

| Domain | Canonical Symbols (`synop_*` C99 ABI) | 7-Language Wrapper Modules |
| :--- | :--- | :--- |
| **Video & Diffusion Attn (L1)** | `radial_spatiotemporal_attn`, `svg2_semantic_block_sparse_attn`, `sage_smooth_quant_attn` | `synop_compute` · `synop.compute` · `compute.*` · `synop::compute` · `SynopCompute` · `Compute` · `synop.*` |
| **Streaming ASR TDT (L1)** | `tdt_transducer_forward_loss`, `tdt_greedy_decode` | `synop_compute` · `synop.compute` · `compute.*` · `synop::compute` · `SynopCompute` · `Compute` · `synop.*` |
| **Robotics FAST DCT Codec (L1)** | `fast_dct_action_encode`, `fast_dct_action_decode` | `synop_compute` · `synop.compute` · `compute.*` · `synop::compute` · `SynopCompute` · `Compute` · `synop.*` |
| **RTC & Looped Video (L3)** | `rtc_blend_prefix_inpaint`, `latent_cycle_shift_frames` | `synop_nn` · `synop.nn` · `nn.*` · `synop::nn` · `NnUtils` · `Nn` · `synop.*` |
| **Flow Distillation (L6 `distill::`)** | `mean_flow_step` (`SynopMeanFlowResult` 64B), `shortcut_scfm_step` (`SynopShortcutScfmResult` 48B) | `synop_framework::distill` · `synop.distill` · `framework.*` · `synop::rl` · `RlOps` · `Rl` · `synop.*` |
| **Multimodal & Robotics RL (L6 `rl::`)** | `grpo_guard_regulated_ratio` (`40B`/`32B`), `negative_wer_reward`, `reinflow_step_loss` (`56B`/`64B`), `fql_step` (`40B`/`64B`) | `synop_framework::rl` · `synop.rl` · `rl.*` · `synop::rl` · `RlOps` · `Rl` · `synop.*` |

---

## 5. Deep Reference

:::details Complete 7-Language & 4-Engine Parity Matrix (1,857 Symbols, 193 PODs)
| Language / Platform | Binding Crate / Directory | ABI / Transport | Symbols / PODs | Live Post-Training / RL | Diagnostics & Translate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Rust** | `synop` + 21 crates | Direct Rust API | Native 22-crate API (20 `ZERO_EXT`) | 31 / 31 (15 RL + 11 Distill + 4 Align + 1 SFT) | Full |
| **Python** | `src/python/` + `python/synop/` | `PyO3 0.23` + `maturin` | Zero-NumPy 18-crate + all 15 6-domain ops + GDP/AdaLN/DLoop/LastLoop/DepthDistill + Decision/RLCD | 20 callback trainers + 6-domain Distill/RL + masked/RLCD/DepthDistill ops | Full + Jupyter HTML + AST Rewriter |
| **TypeScript / JS** | `crates/synop-node` + `ts/` | Pure C Node-API v9 (`napi-rs`) | Full 18-crate + `Symbol.dispose` + all 15 6-domain ops + GDP/AdaLN/DLoop/LastLoop/DepthDistill + Decision/RLCD | 20 callback trainers + 6-domain Distill/RL + masked/RLCD/DepthDistill ops | Full (22 Translate N-API ops) |
| **C99 & C++20** | `crates/synop-ffi` + `cpp/` | Pure C99 `libsynop_ffi` | **1,857 / 1,857** · **193 / 193** PODs | 20 C99 callback trainers + 6-domain Distill/RL + masked/RLCD/DepthDistill ops | Full (20 Translate C99 ops) |
| **Unreal Engine 5.3+** | `unreal/Plugins/SynOP/` | C++20 `-fno-exceptions -fno-rtti` + UHT split | **1,857 / 1,857** + `USynopVecEnvComponent` | 20 C99 callback trainers + 6-domain Distill/RL + masked/RLCD/DepthDistill ops | Full |
| **C# / .NET / Unity** | `csharp/` + `unity/Packages/com.synop.runtime/` | P/Invoke (`netstandard2.1` + `net8.0`, IL2CPP `__Internal`) | C99 P/Invoke (`1,857` ABI) + `Unsafe.SizeOf` POD locks + all 15 6-domain ops + GDP/DLoop/LastLoop/DepthDistill | 20 IL2CPP callback trainers + 6-domain Distill/RL ops | Full (`SynopTranslationHub`) |
| **Java 23 (Desktop/Server)** | `jvm/synop-java` | JDK 23 Panama FFM (`MethodHandle` + `Linker.upcallStub`) | Panama FFM (`1,857` ABI) + `StructLayout` POD locks + all 15 6-domain ops + GDP/DLoop/LastLoop/DepthDistill | 20 `upcallStub` trainers + 6-domain Distill/RL ops | Full (`SynopTranslate`) |
| **Go (Server / CLI)** | `go/` (`github.com/synop-rs/SynOP/go`, `go/synop`) | Go 1.22+ `cgo` over `libsynop_ffi` + `synop_c*.h` | **220** Go API symbols covering **116** verified C99 FFI symbols (`defer Close()`, Safety, Quant/FP8/GDP/AdaLN, all 15 6-domain ops, DLoop, LastLoop KV, Decision) | 6-domain Distill/RL + Masked surrogates + RLCD + Elastic Depth Distillation | Full 20-op `synop-translate` Hub |
| **Android (Java 17 / Kotlin)** | `jvm/synop-jni` + `jvm/synop-android` | C99 JNI + `DirectByteBuffer` + `JavaVM` `GlobalRef` | **74 / 74** JNI parity + AAR | `SyncVecEnv` live bridge | Core + KMP Fallback |
| **Kotlin Multiplatform & iOS** | `jvm/synop-kmp` + `ios/` | KMP `commonMain`/`jvmMain`/`androidMain`/`iosMain` + `cinterop` | Unified KMP API + `SynOPFFI.xcframework` | Unified KMP API | Full (`SynopTranslateKmp`) |
:::

:::details 4-Layer POD Verification & Memory Ownership Contract
### `SynopStatus` Codes & Error Inspection Symbols

Thread-local inspection symbols: `SynopStatus synop_last_error_code(void)`, `const char* synop_last_error_utf8(size_t* out_len)` (NUL-terminated UTF-8 valid until the next error on that thread), and `void synop_clear_last_error(void)`.

| `SynopStatus` Constant | Code | Trigger Condition | Recommended Host Action |
| :--- | :-: | :--- | :--- |
| `SYNOP_OK` | `0` | Call succeeded | Read output buffers / handles safely |
| `SYNOP_ERR_NULL_POINTER` | `1` | `NULL` passed to a required pointer or non-empty slice | Fix caller marshaling / buffer allocation |
| `SYNOP_ERR_INVALID_ARG` | `2` | Bad shape, rank, dialect name, or malformed JSON | Surface `synop_last_error_utf8` to user |
| `SYNOP_ERR_NON_FINITE` | `3` | `NaN` or `+/-Inf` rejected at finite ingress / math boundary | Inspect upstream inputs or use `MaskSafe` ingress |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4` | Domain scalar violation (`PositiveF32`, `UnitIntervalF32`, `LogProbF32`) | Clamp/validate hyperparameter before FFI call |
| `SYNOP_ERR_COMPUTE` | `5` | Kernel or HAL execution error | Inspect `synop_numeric_status_snapshot` & error text |
| `SYNOP_ERR_RL` | `6` | RL trainer, rollout buffer, or env callback failure | Check callback return code & env dimensions |
| `SYNOP_ERR_PANIC` | `255` | Rust panic trapped at the `PanicFirewall` boundary | Log bug report; host process stays alive |

### 4-Layer POD Size Locks (193 Structs)

| Verification Layer | Exact Mechanism | Sample Locked POD Sizes |
| :--- | :--- | :--- |
| **Rust (`crates/synop-ffi`)** | `const _: () = assert!(core::mem::size_of::<T>() == N);` | `SynopNumericStatusInfo` = `12B` · `ErrorSlot` = `1032B` |
| **C99 / C++20 (`cpp/include/synop/`)** | `SYNOP_STATIC_ASSERT(sizeof(T) == N, ...)` | `SynopServeCalibrationMetrics` = `56B` · `SynopDepthDistillationResult` = `56B` · `SynopMeanFlowResult` = `64B` · `SynopShortcutScfmResult` = `48B` · `SynopGrpoGuardConfig` = `40B` · `SynopGrpoGuardResult` = `32B` · `SynopReinFlowConfig` = `56B` · `SynopReinFlowResult` = `64B` · `SynopFqlConfig` = `40B` · `SynopFqlResult` = `64B` |
| **C# / Unity (`csharp/tests/SynOP.Tests/`)** | `Unsafe.SizeOf<T>()` assertions (`netstandard2.1` + `net8.0`) | `SynopEquivalenceReport` = `48B` (1:1 C99 ABI lock) |
| **Java 23 Panama (`jvm/synop-java/`)** | `MemoryLayout.byteSize()` assertions | `StructLayout` sizes verified against C99 headers |

### Ownership Rules & Minimal C99 Example

- **Physical NULL rejection**: Every pointer passes through `NonNull::new`; `NULL` returns `SYNOP_ERR_NULL_POINTER`.
- **Rust-owned UTF-8 strings**: Free every `char** out_*` allocation with `synop_string_free(char* ptr)`—never host `free()`.
- **Opaque 8-byte handles**: Free `SynopTensorHandle*`, `SynopSyncVecEnvHandle*`, trainer handles, and diagnostics monitors via paired `*_free` (`NULL` is a safe no-op).

```c
#include <stdio.h>
#include "synop/synop_c.h"
#include "synop/synop_c_translate.h"

int main(void) {
    char* dialects_json = NULL;
    SynopStatus st = synop_translate_supported_dialects_json(&dialects_json);
    if (st != SYNOP_OK) {
        size_t err_len = 0;
        const char* msg = synop_last_error_utf8(&err_len);
        fprintf(stderr, "SynOP error %u: %.*s\n", st, (int)err_len, msg);
        return 1;
    }
    printf("Dialects: %s\n", dialects_json);
    synop_string_free(dialects_json);
    return 0;
}
```
:::

:::details Full Polyglot CI Verification Commands
Run all 7 gates locally before cutting a release or changing any C99 symbol/POD (keep `CUDA_VISIBLE_DEVICES=` set whenever GPU runs are active):

```bash
# 1. SSOT schema drift gate & Rust core + FFI crates
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-ffi -p synop-translate

# 2. C99 (-pedantic) & C++20 (-fno-exceptions -fno-rtti) + UE5 macro-pollution tests
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DSYNOP_FFI_LIB_DIR=$PWD/target/release && cmake --build cpp/build
ctest --test-dir cpp/build --output-on-failure

# 3. Python (zero-dep .venv)
CUDA_VISIBLE_DEVICES= uv run pytest

# 4. TypeScript (Node-API v9 + strict tsc)
CUDA_VISIBLE_DEVICES= cargo build -p synop-node --release
SYNOP_PROFILE=release node ts/scripts/stage-native.mjs
(cd ts && npm run build && npm test)

# 5. C# / .NET / Unity (netstandard2.1 + net8.0 + Unsafe.SizeOf POD checks)
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln -c Release

# 6. Java 23 Panama FFM + Kotlin Multiplatform (jvmMain + androidMain -Werror)
(cd jvm && ./gradlew :synop-java:test :synop-kmp:jvmTest :synop-kmp:compileDebugKotlinAndroid)

# 7. Go (cgo on libsynop_ffi)
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi && (cd go && CUDA_VISIBLE_DEVICES= go test -v ./...)
```
:::
