# 01 — Erste Schritte & Multi-Language-Build-Matrix

Willkommen bei **SynOP** — einem rein Rust-nativen, hardwareübergreifenden Deep-Learning-, Inferenz-Serving- und universellen Reinforcement-Learning-Framework für CPU, CUDA, ROCm, Metal, Vulkan, TPU/PJRT sowie benutzerdefinierte OOT/NPU-Ziele.

Dieses Handbuch führt Sie Schritt für Schritt durch die Struktur des Workspace, die Installation und den Build von SynOP in jeder unterstützten Sprache und Game-Engine, Ihre ersten vollständigen End-to-End-Programme in sechs Sprachen sowie die Behebung typischer Einrichtungsprobleme.

> **Konvention zur GPU-Isolation**: Jeder CPU-Unit-Test, Integrationstest und jede Codegen-Prüfung in diesem Leitfaden lässt sich sicher auf einer Workstation mit aktiven GPU-Workloads ausführen, indem Befehlen `CUDA_VISIBLE_DEVICES=` vorangestellt wird.

---

## 1. Für wen dieser Leitfaden gedacht ist & wie SynOP aufgebaut ist

Ganz gleich, ob Sie als **Systementwickler** allokationsfreie Rust- oder C++20-Kernel schreiben, als **ML-Forscher** in Python mit PyTorch-/HuggingFace-Interoperabilität iterieren, als **Full-Stack-TypeScript-Entwickler** Diagnosen in Node.js ausführen oder als **Game-/Mobile-Entwickler** Inferenz in Unreal Engine 5, Unity, Android oder iOS ausliefern — Sie interagieren stets mit exakt derselben Rust-Ausführungsengine.

SynOP erzwingt im gesamten Repository drei strukturelle Grundregeln:
1. **Keine externen Laufzeitabhängigkeiten im Core-Stack**: Alles — von FP8-/GGUF-Quantisierung und BLIS-GEMM über Autograd, neuronale Schichten, Serving und Diagnostik bis hin zum frameworkübergreifenden Transpiler — lebt in 22 modularen Workspace-Crates.
2. **Single Source of Truth (SSOT) ABI-Codegen**: `synop-opschema` definiert die kanonischen 63 Kernoperatoren und Schemakonstanten; `synop-xtask` erzeugt deterministisch synchronisierte Header und Bindings für **6 Sprachen** (`generated/{include,python,ts,csharp,java,kotlin}`).
3. **Kompilierzeit-Sicherheit an erster Stelle**: Numerische Endlichkeit, physischer NULL-Ausschluss und FFI-Panic-Firewalls sind gemeinsame Invarianten über sämtliche Sprachbindungen hinweg (siehe [02 — Sicherheit & Numerische Integrität](02-safety-and-numeric-integrity.md)).

### Die 22 Workspace-Crates auf einen Blick

| Schicht | Crate | Aufgabe | Wann Sie es anfassen |
| :--- | :--- | :--- | :--- |
| **Root-Fassade** | `synop` (`.`) | Einheitliche Rust-Fassade mit Re-Export aller Schichten plus optionaler PyO3-Python-Erweiterung (`src/python/`) | Import von SynOP in Rust-Anwendungen oder Bau des Python-Wheels über `maturin` |
| **Fundament** | `synop-dtype` | `#![no_std]`-Formate, SoftFloat, FP8 (9 Typen), BitPacked1, 17 Quantisierungsschemata, Domänenskalare (`FiniteF32`..`LogProbF32`) und `PhiloxRng` | Hinzufügen von Quantisierungs-Codecs, Dtypes, Domänenskalaren oder deterministischer RNG-Logik |
| **Fundament** | `synop-opschema` | `#![no_std]` 64B `OpDescriptor`, 63 Kernoperator-Schemata, symbolische Shape-Inferenz und 14 Domänen-Op-Spezifikationen | Hinzufügen oder Ändern kanonischer Operatorsignaturen vor dem Ausführen von `synop-xtask` |
| **Schicht 0 (HAL)** | `synop-hal` | Dynamischer OS-PAL-Treiberloader (`dlopen`), `DeviceAddr`/`DeviceBacking`, AVX2+FMA CPU-BLIS-GEMM sowie zur Laufzeit geladene CUDA-/ROCm-/Metal-/Vulkan-/TPU-PJRT-Backends | Portierung auf neue Hardware, Tuning von SIMD-/GPU-Treibern oder Debugging der Geräteerkennung |
| **Schicht 1** | `synop-compute` | Caching-Blockallokator, `DenseTensor`, Zero-Byte-`TypedTensor<S>`, `DeviceNumericStatus`-Latch und fusionierte CPU-/GPU-Compute-Kernel | Implementieren oder Optimieren von Tensor-Kerneln, FlashAttention oder Typestate-Übergängen |
| **Schicht 1.5** | `synop-dist` | Dynamischer `libnccl.so.2`-Loader, steckbares `CollectiveBackend`-SPI, DDP und FSDP ZeRO-3 | Konfigurieren von Multi-GPU-Kollektiven oder gesplittetem verteiltem Training |
| **Schicht 2** | `synop-tensor` | Eigenständige Matrixmathematik, Einsum, skaliertes/gruppiertes BLAS, exakte/iterative/randomisierte lineare Algebra (cuSOLVER + CPU), Sparse CSR/COO und räumliches kNN | Ausführen numerischer linearer Algebra oder Sparse-/Spatial-Operationen ohne NN-Abhängigkeiten |
| **Schicht 2** | `synop-graph` | Statische SSA-Graph-IR, Compiler-Pässe (DCE/CSE/Fusion), statischer Speicherplaner und CUDA-Graph-Aufzeichnung/-Wiedergabe | Kompilieren statischer Ausführungsgraphen oder Reduzieren von Kernel-Launch-Overhead |
| **Schicht 2** | `synop-io` | Abhängigkeitsfreie Safetensors-v1- und GGUF-v3-Checkpoint-Reader/-Writer | Laden von HuggingFace-`.safetensors`- oder quantisierten `.gguf`-Gewichten |
| **Schicht 3a** | `synop-autograd` | Reverse-Mode-Tape/VJP-Engine, 10 fusionierte Optimizer (`AdamW`, `Lion`, `Adafactor` usw.), `VerifiedGrads<'a>` und `GradScaler` | Schreiben eigener Backward-Pässe, Optimizer oder Mixed-Precision-Trainingsschleifen |
| **Schicht 3a** | `synop-nn` | Kernschichten (`Linear`, `RmsNorm`, `Embedding`, `Conv`), KV-Cache, `LlamaForCausalLM`, MoE, SSM, DiT, DLM und spekulative Drafter | Aufbau von Modellarchitekturen oder Training neuronaler Netzwerkmodule |
| **Schicht 3a** | `synop-vision` | `RoIAlign`, `GridSample`, NMS, GIoU, Swin-Fenster, Mixup/CutMix sowie ConvNeXt-/Swin-/ViT-/MBConv-/FPN-Backbones | Computer-Vision-Vorverarbeitung, Objekterkennung oder Backbone-Modelle |
| **Schicht 3a** | `synop-audio` | STFT, Mel, MFCC, Griffin-Lim, SincResample, SpecAugment sowie Conformer-/RNN-T-/RVQ-/FSQ-Sprachmodule | Audio-DSP-Frontends oder Sprach-/Akustikmodellierung |
| **Schicht 3a** | `synop-3d` | 3D Gaussian Splatting (EWA-Projektion + Tile-Rasterizer), Instant-NGP-HashGrid-NeRF und PointNet++-Schichten | Neural Rendering, Punktwolken oder 3D-Spatial-Integration in Game-Engines |
| **Schicht 3b** | `synop-inspect` | Zero-Overhead-`ActiveSessionRegistry`, `JacobianLens`, `GradientChecker`, `NormChecker`, `DiagnosticsSuite`, CKA und Quantisierungs-SQNR-Forensik | Debugging von NaN/explodierenden Gradienten, Prüfen von VJP-/JVP-Adjungierten oder Profiling der Schichtgesundheit |
| **Schicht 4** | `synop-model` | Eingefrorene Multi-Net-Topologie, Zero-Copy-`WeightBank`, CoW-`StateBank`, 4-Domänen-`PrecisionMap`, `AdapterBank` und `ModalityRouter` | Verwalten von Multi-Adapter-Modellen, LoRA-Banken oder Mixed-Precision-Plänen |
| **Schicht 5** | `synop-serve` | Reine Inferenz-Engine: Continuous Batching, Paged-KV-Pool, Prefix-Radix-Cache, zustandsloses Philox-Decoding, spekulatives Decoding + Multi-LoRA-SGMV | Auslieferung latenzarmer LLM-/Multimodal-Inferenz ohne Trainings-Overhead |
| **Schicht 6** | `synop-framework` | Schlankes, komponierbares Trainings- & universelles RL-Framework (`GRPO`, `Dr.GRPO`, `RLOO`, `PPO`, `DPO`, `SimPO`, `OPD`, Diffusion-/Flow-RL, Control-RL) | Ausführen von Post-Training-RLVR-, Destillations- oder Control-RL-Schleifen |
| **Interop-Achse** | `synop-translate` | Central-Hub-Canonical-IR, `DialectVerifier`, `SourceRewriter`, Gewichts-/Layout-Übersetzer, Multi-Target-Emitter (PyTorch/HF/JAX/SynOP) und Äquivalenz-Orakel | Importieren von PyTorch-/HuggingFace-/JAX-Modellen nach SynOP oder Export über Frameworks hinweg |
| **FFI-Brücke** | `synop-ffi` | Reine C99-ABI (`libsynop_ffi`), 1032B `dlclose`-sichere TLS-`PanicFirewall` und natives Ziel für C++20/C#/Java/UE5/Unity/Mobile | Bereitstellen neuer Rust-APIs für C99, C++20, C#, Java, Kotlin, Swift, UE5 oder Unity |
| **Node-Brücke** | `synop-node` | Reines C-Node-API-v9-Addon (`napi-rs`, `synop_node.node`) als Unterbau für `@synop-rs/synop` | Bereitstellen neuer Rust-APIs für TypeScript und Node.js |
| **Codegen-Tool** | `synop-xtask` | Deterministischer SSOT-Codegenerator zur Ausgabe von ABI-Headern und Op-Tabellen unter `generated/` | Neu-Generieren oder Prüfen (`--check`) der 6-Sprachen-Schema-Artefakte nach Änderungen an `synop-opschema` |

---

## 2. Voraussetzungen-Matrix

| Zielplattform | Minimale Toolchain | Build- / Test-Befehl | Paketiertes Artefakt |
| :--- | :--- | :--- | :--- |
| **Rust Core** | Rust 1.75+ (2021 Edition) | `cargo test` | Workspace-Crates (`synop` + 21 Crates) |
| **Python** | Python 3.10+ (getestet 3.11) | `uv` + `maturin` + `pytest` | PyPI-Wheel (`synop`) |
| **TypeScript / JS** | Node.js 20.0+ (ESM + TC39 `using`) | `cargo` + `node ./scripts/stage-native.mjs` + `npm test` | `@synop-rs/synop` (`synop_node.node` + `dist/`) |
| **C99 & C++20** | GCC 11+ / Clang 14+ / MSVC 2022, CMake 3.20+ | `cargo` + `cmake` + `ctest` | `libsynop_ffi.{so,dylib,dll,a}` + `cpp/include/synop/` |
| **Unreal Engine 5** | UE 5.3+ (C++20) | `./scripts/pack_unreal_plugin.sh` | `unreal/Plugins/SynOP/` |
| **C# / .NET / Unity** | .NET 8 SDK (`netstandard2.1` + `net8.0`), Unity 2022.3+ | `dotnet test csharp/SynOP.sln` + `./scripts/pack_unity_upm.sh` | `SynOP.dll` & UPM `unity/Packages/com.synop.runtime/` |
| **Java / KMP / Mobile** | JDK 23 (Panama FFM), Gradle 8.12+, Android NDK / Xcode | `gradle -p jvm check` + `pack_android_aar.sh` / `pack_ios_xcframework.sh` | Maven-JARs, Android-`jniLibs`-AAR, iOS `SynOPFFI.xcframework` |

---

## 3. Schritt-für-Schritt-Installation & Umgebungseinrichtung

Klonen Sie zunächst das Repository und wechseln Sie in das Workspace-Wurzelverzeichnis:

```bash
git clone https://github.com/synop-rs/SynOP.git
cd SynOP
```

### 3.1 Rust Core (Alle 22 Workspace-Crates)

Stellen Sie sicher, dass `rustc --version` mindestens `1.75.0` meldet (`rustup update stable`). Für CPU-Builds sind keine System-C-Bibliotheken erforderlich:

```bash
# Verify TypedTensor typestate safety, Deep Diagnostics Suite, Transpiler, and SSOT codegen
CUDA_VISIBLE_DEVICES= cargo test -p synop-compute --lib typed_tensor
CUDA_VISIBLE_DEVICES= cargo test -p synop-inspect
CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-translate
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

### 3.2 Python (`uv` + `maturin` + optionale PyTorch/HF-Äquivalenzumgebung)

SynOP nutzt `uv` für schnelle, reproduzierbare Python-Umgebungen und `maturin` zur Kompilierung des nativen PyO3-Moduls (`synop._core`):

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python maturin pytest
CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv      # Editable PyO3 build into .venv
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/   # Full zero-dep Python suite
```

**Optionale Live-Äquivalenztests mit PyTorch + HuggingFace**: Halten Sie `torch` und `transformers` in einer separaten Umgebung, damit `.venv` frei von Abhängigkeiten bleibt, und führen Sie dann aus:

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=python /path/to/torch-env/bin/python -m pytest -v tests/python/test_translate.py
```

### 3.3 TypeScript / Node.js (`@synop-rs/synop`, Node-API v9)

Prüfen Sie, ob `node --version` mindestens `>=20.0.0` ergibt (von `ts/package.json` für natives ESM, `node:test` sowie TC39 `using` / `Symbol.dispose` vorausgesetzt):

```bash
(cd ts && npm install)
CUDA_VISIBLE_DEVICES= cargo build -p synop-node
# Stage target/debug/libsynop_node.{so,dylib,dll} -> ts/synop_node.node and sync _opschema_generated.ts
node ts/scripts/stage-native.mjs
# (Release: cargo build -p synop-node --release && SYNOP_PROFILE=release node ts/scripts/stage-native.mjs)
(cd ts && CUDA_VISIBLE_DEVICES= npm test)
```

Alternativ führen Sie `(cd ts && CUDA_VISIBLE_DEVICES= npm run build && npm test)` in einem Schritt aus.

### 3.4 C99 & C++20 (`libsynop_ffi`, `-fno-exceptions -fno-rtti`)

Jeder C++20-Header in `cpp/include/synop/` wird unter **beiden** Konfigurationen getestet: Standard-C++20 sowie striktes `-fno-exceptions -fno-rtti` (mit Rückgabe von `synop::Expected<T>` statt Ausnahmen):

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
# Defaults SYNOP_FFI_LIB_DIR to target/debug; pass -DSYNOP_FFI_LIB_DIR=$PWD/target/release for release
CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build
CUDA_VISIBLE_DEVICES= cmake --build cpp/build -j
CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build --output-on-failure -V
```

Linken Sie in Ihrem eigenen CMake-Projekt gegen `SynOP::synop` (exportiert `cpp/include`, `generated/include`, `cxx_std_20` und `libsynop_ffi`).

### 3.5 Natives Plugin für Unreal Engine 5.3+

SynOP liefert einen UE5-Plugin-Deskriptor (`unreal/Plugins/SynOP/SynOP.uplugin`, UE `5.3.0+`, mit Unterstützung für `Win64`, `Linux`, `Mac`, `Android` und `IOS`):

```bash
# Validates SynOP.uplugin, builds release synop-ffi, and stages headers + synop_abi.h + native lib
CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh   # Optional flags: --debug, --skip-rust
cp -r unreal/Plugins/SynOP /path/to/YourUEProject/Plugins/SynOP
```

Aktivieren Sie anschließend `"SynOP"` in Ihrer `.uproject`, fügen Sie `"SynOPRuntime"` zu `PublicDependencyModuleNames` in `<YourGame>.Build.cs` hinzu, generieren Sie die Projektdateien neu und binden Sie `#include "synop/synop.hpp"` ein (kompiliert sauber mit Unreals Standard-Flags `-fno-exceptions -fno-rtti`).

### 3.6 C# / .NET / Unity (`netstandard2.1` + `net8.0` + UPM + IL2CPP)

`csharp/src/SynOP/SynOP.csproj` zielt gleichzeitig auf `netstandard2.1` (Unity Mono + IL2CPP) und `net8.0` (Desktop-/Server-.NET):

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln
CUDA_VISIBLE_DEVICES= ./scripts/pack_unity_upm.sh       # Optional flags: --debug, --skip-rust, --skip-dotnet
```

`pack_unity_upm.sh` stellt sicher, dass keine `.asmdef`-Kollisionen im selben Verzeichnis und keine leeren `.asmdef`-Ordner in `unity/Packages/com.synop.runtime/Runtime/` existieren, und legt anschließend `SynOP.dll` unter `Plugins/Managed/` sowie `libsynop_ffi.*` unter `Plugins/<OS>/<Arch>/` ab. Importieren Sie das Paket in Unity 2022.3+ über **Package Manager → Add package from disk... → `unity/Packages/com.synop.runtime/package.json`**.

> **Hinweise zu Unity IL2CPP AOT**: Alle P/Invoke-Structs (`FiniteF32`, `DeviceAddr`, `SynopNumericStatusInfoNative`, `SynopGrpoLossResultNative`) sind strikt blittable und besitzen Layout-Assertions passend zu C99. Hot-Path-APIs akzeptieren `ReadOnlySpan<float>` / `Span<float>` (`stackalloc` und `NativeArray<T>`) für **Zero-GC**-Frame-Updates unter IL2CPP.

### 3.7 Java 23 (Panama FFM) / Kotlin Multiplatform / Android AAR / iOS XCFramework

`jvm/` enthält `:synop-java` (JDK 23 Panama FFM — ohne JNI-Boilerplate), `:synop-jni` (Android/Legacy-JVM), `:synop-kmp` (Kotlin Multiplatform) und `:synop-android` (automatisch aktiv, sobald `ANDROID_HOME` oder `ANDROID_SDK_ROOT` gesetzt ist):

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

## 4. Erste vollständige Programme (Zeile-für-Zeile-Durchgang)

Jedes der folgenden Beispiele erstellt eine echte End-to-End-SynOP-Pipeline mit verifizierten APIs aus den Testsuiten des Repositorys.

### 4.1 Rust — Kompilierzeit-sicheres kausales Attention-Softmax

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

### 4.2 Python — Natives RMSNorm + SiLU + lineare Projektion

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

### 4.3 TypeScript — Deterministisches RAII (`using`) + MatMul + Norm-Diagnostik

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

### 4.4 C++20 (`-fno-exceptions -fno-rtti`) — Zero-Overhead-`TypedTensor`-Pipeline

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

### 4.5 C# / .NET — Zero-GC-`Span`-Causal-Softmax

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

### 4.6 Java 23 (Panama FFM) — Zero-JNI-native `TypedTensor`-Pipeline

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

## 5. Rundgang durch das Workspace-Verzeichnis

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

## 6. CI-Verifikations-Checkliste

Führen Sie diese Befehle aus dem Workspace-Wurzelverzeichnis aus, bevor Sie einen Pull Request öffnen oder ein Release erstellen:

- [ ] **Rust Core & Sicherheit**: `CUDA_VISIBLE_DEVICES= cargo test -p synop-dtype -p synop-hal -p synop-compute -p synop-autograd`
- [ ] **Diagnostik & Transpiler**: `CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-inspect -p synop-translate`
- [ ] **SSOT 6-Sprachen-Codegen**: `CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check`
- [ ] **Python-Suite**: `CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv && CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/`
- [ ] **TypeScript-Suite**: `CUDA_VISIBLE_DEVICES= cargo build -p synop-node && node ts/scripts/stage-native.mjs && (cd ts && CUDA_VISIBLE_DEVICES= npm test)`
- [ ] **C99 & C++20 (`-fno-exceptions -fno-rtti`)**: `CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi && cmake -S cpp -B cpp/build && cmake --build cpp/build -j && ctest --test-dir cpp/build --output-on-failure`
- [ ] **C# / .NET**: `CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln`
- [ ] **Java 23 / KMP**: `CUDA_VISIBLE_DEVICES= gradle -p jvm check`

---

## 7. Fehlerbehebung bei häufigen Einrichtungsproblemen

| Symptom | Wahrscheinliche Ursache | Lösung |
| :--- | :--- | :--- |
| Tests belegen versehentlich GPU-Speicher auf einem ausgelasteten Server | `CUDA_VISIBLE_DEVICES` nicht geleert | Stellen Sie Befehlen `CUDA_VISIBLE_DEVICES=` voran, um reine CPU-Ausführung zu erzwingen. |
| `maturin develop` findet Python nicht oder nutzt System-`pip` | Fehlendes `--uv`-Flag oder falsches Venv | Führen Sie `.venv/bin/maturin develop --uv` aus, nachdem `.venv` via `uv venv --python 3.11 .venv` erstellt wurde. |
| `ts/npm test` scheitert mit `Cannot find module '.../synop_node.node'` | Natives Addon gebaut, aber nicht gestaged | Führen Sie `cargo build -p synop-node && node ts/scripts/stage-native.mjs` aus (für Release-Builds mit `SYNOP_PROFILE=release`). |
| C++/C#/Java können `libsynop_ffi.so` zur Laufzeit nicht laden | Shared Library nicht gebaut oder nicht im Suchpfad des Loaders | Führen Sie `cargo build -p synop-ffi` aus; setzen Sie für eigene Binaries außerhalb von CTest `LD_LIBRARY_PATH=$PWD/target/debug` (Linux) oder `DYLD_LIBRARY_PATH` (macOS). |
| CMake findet `synop_ffi` nach einem `--release`-Build nicht | `SYNOP_FFI_LIB_DIR` zeigt standardmäßig auf `target/debug` | Konfigurieren Sie neu mit `cmake -S cpp -B cpp/build -DSYNOP_FFI_LIB_DIR=$PWD/target/release`. |
| `gradle -p jvm check` läuft in OOM, falsches JDK oder Panama-Fehler | JDK < 23 aktiv oder zu knapper Daemon-Heap | Richten Sie `JAVA_HOME` auf JDK 23 aus und starten Sie `GRADLE_OPTS="-Xmx2g -Dorg.gradle.daemon=false" gradle -p jvm check`. |
| `synop-xtask -- codegen --check` schlägt fehl | `synop-opschema` wurde geändert, ohne neu zu generieren | Führen Sie `cargo run -p synop-xtask -- codegen` aus und committen Sie die aktualisierten Dateien unter `generated/`. |
| `pack_android_aar.sh` bricht sofort ab | Fehlendes `ANDROID_NDK_HOME` oder `cargo-ndk` | Exportieren Sie `ANDROID_NDK_HOME=/path/to/ndk`, installieren Sie `cargo install cargo-ndk` und fügen Sie `aarch64-linux-android` / `x86_64-linux-android` per `rustup target add` hinzu. |

---

## 8. Nächste Schritte

- **Die 5-Schichten-Kompilierzeit-Sicherheitsgarantien von SynOP verstehen**: [02 — Sicherheit & Numerische Integrität](02-safety-and-numeric-integrity.md)
- **Compute-, NN-, Vision-, Audio- und 3D-Stacks erkunden**: [03 — Core-Stack: Compute, NN & Domänen](03-core-stack-compute-nn-domains.md)
- **Jacobi-Matrizen, Finite-Differenzen-Gradienten und Norm-Gesundheit prüfen**: [06 — Deep Diagnostics Suite](06-deep-diagnostics-suite.md)
- **PyTorch- / HuggingFace- / JAX-Modelle über SynOP übersetzen**: [07 — SynOP Central Hub Transpiler](07-synop-central-hub-transpiler.md)
- **Tiefer einsteigen in C++/C#/Unity/UE5/Java/Mobile-FFI**: [08 — Polyglot-Interop & Game-Engines](08-polyglot-interop-and-engines.md)
