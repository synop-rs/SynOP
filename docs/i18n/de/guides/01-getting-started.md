# 01 — Einstieg & Multi-Language-Build-Matrix

:::tldr
- **Ziel** | SynOP für Rust, Python, TypeScript, C99/C++20, UE5, C#/Unity sowie Java 23/KMP/Mobile bauen, prüfen und ausführen.
- **Reihenfolge** | Architektur & SSOT-Pipeline -> Klonen & Host-Sprachen-Build -> Erstes lauffähiges Programm -> Referenztabellen.
- **Garantie** | Eine reine Rust-Engine aus 22 Crates, 63 SSOT-Kernoperatoren für 6 Sprachen und gemeinsame Compile-Time-Numeriksicherheit.
:::

---

## 1. Architektur & SSOT-Pipeline

Jede Sprachbindung und jedes Game-Engine-Plugin ruft dieselbe 22-Crate-Ausführungsengine in Rust auf. `synop-opschema` definiert die kanonischen 63 Kernoperatoren sowie 14 Domänen-Op-Spezifikationen, und `synop-xtask` erzeugt synchronisierte ABI-Artefakte für alle sechs Zielsprachen.

```mermaid
flowchart TD
    subgraph S1 ["1. Fundament & SSOT-Schema (#![no_std] · 2 Crates)"]
        DTYPE["synop-dtype<br/>FP8 · 17 Quant · Skalare · PhiloxRng"]:::copper
        SCHEMA["synop-opschema<br/>64B OpDescriptor · 63 Kern-Ops"]:::copper
    end

    subgraph S2 ["2. HAL, Compute, Domänen & Codegen (13 Crates)"]
        L02["L0–L2 HAL, Compute & IR<br/>hal · compute · dist · tensor · graph · io"]:::teal
        L3["L3a–L3b Training, Domänen & Inspect<br/>autograd · nn · vision · audio · 3d · inspect"]:::teal
        XTASK["synop-xtask Codegen<br/>63 Kern-Ops -&gt; generated/"]:::copper
    end

    subgraph S3 ["3. Serving, RL, Hub, FFI & Generierte ABI (7 Crates)"]
        L46["L4–L6 Modell, Serve, RL & Hub<br/>model · serve · framework · translate · synop"]:::teal
        FFI["Native FFI-Brücken<br/>PyO3 · synop-node · synop-ffi (C99)"]:::teal
        GEN["generated/ SSOT-Artefakte<br/>include · py · ts · csharp · java · kt"]:::copper
    end

    subgraph S4 ["4. Sechs Host-Sprachen & Game- / Mobile-Engines"]
        H1["Rust · Python · TypeScript<br/>Cargo · maturin · Node-API v9"]:::copper
        H2["C99 / C++20 · Unreal Engine 5<br/>-fno-exceptions · SynOP.uplugin"]:::copper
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
@card [ZERO-DEP CORE] 22 eigenständige Workspace-Crates
FP8-/GGUF-Quantisierung, BLIS-GEMM, Autograd, neuronale Schichten, Serving, Diagnostik und der Framework-übergreifende Transpiler laufen ohne externe Laufzeitabhängigkeiten.

@card [SSOT CODEGEN] Ein Schema, sechs Sprachen
`synop-opschema` definiert 63 Kernoperatoren; `synop-xtask` generiert deterministisch synchronisierte Header und Op-Tabellen unter `generated/{include,python,ts,csharp,java,kotlin}`.

@card [SAFETY FIRST] Gemeinsame Compile-Time-Invarianten
Numerische Endlichkeit (`TypedTensor<S>`), physischer NULL-Ausschluss (`DeviceBacking`) und FFI-Panic-Firewalls gelten identisch in jeder Bindung — siehe [02 — Sicherheit & numerische Integrität](02-safety-and-numeric-integrity.md).
:::

:::details Vollständige 22-Crate-Workspace-Matrix
| Schicht | Crate | Funktion | Wann relevant |
| :--- | :--- | :--- | :--- |
| **Root-Fassade** | `synop` (`.`) | Einheitliche Rust-Fassade für alle Schichten plus optionale PyO3-Python-Erweiterung (`src/python/`) | Import von SynOP in Rust-Apps oder Bau des Python-Wheels mit `maturin` |
| **Fundament** | `synop-dtype` | `#![no_std]`-Formate, SoftFloat, FP8 (9 Typen), BitPacked1, 17 Quantisierungsschemata, Domänenskalare (`FiniteF32`..`LogProbF32`) und `PhiloxRng` | Neue Quantisierungs-Codecs, Dtypes, Domänenskalare oder deterministische RNG-Logik |
| **Fundament** | `synop-opschema` | `#![no_std]` 64B `OpDescriptor`, 63 Kern-Op-Schemata, symbolische Shape-Inferenz und 14 Domänen-Op-Spezifikationen | Kanonische Operator-Signaturen ergänzen oder ändern vor `synop-xtask` |
| **Schicht 0 (HAL)** | `synop-hal` | OS-PAL dynamischer Treiberlader (`dlopen`), `DeviceAddr`/`DeviceBacking`, AVX2+FMA-CPU-BLIS-GEMM sowie dynamisch geladene CUDA/ROCm/Metal/Vulkan/TPU-PJRT-Backends | Portierung auf neue Hardware, SIMD-/GPU-Tuning oder Device-Discovery-Debugging |
| **Schicht 1** | `synop-compute` | Caching-Block-Allokator, `DenseTensor`, Zero-Byte-`TypedTensor<S>`, `DeviceNumericStatus`-Latch und fusionierte CPU/GPU-Compute-Kernel | Implementierung/Optimierung von Tensor-Kerneln, FlashAttention oder Typestate-Übergängen |
| **Schicht 1.5** | `synop-dist` | Dynamischer `libnccl.so.2`-Lader, steckbares `CollectiveBackend`-SPI, DDP und FSDP ZeRO-3 | Multi-GPU-Collectives oder geshardetes verteiltes Training |
| **Schicht 2** | `synop-tensor` | Eigenständige Matrixmathematik, Einsum, skaliertes/gruppiertes BLAS, exakte/iterative/randomisierte lineare Algebra (cuSOLVER + CPU), Sparse CSR/COO und räumliches kNN | Numerische lineare Algebra oder Sparse-/Spatial-Ops ohne NN-Abhängigkeiten |
| **Schicht 2** | `synop-graph` | Statische SSA-Graph-IR, Compiler-Pässe (DCE/CSE/Fusion), statischer Speicherplaner und CUDA-Graph-Capture/Replay | Kompilieren statischer Ausführungsgraphen oder Senken von Kernel-Launch-Overhead |
| **Schicht 2** | `synop-io` | Abhängigkeitsfreie Safetensors-v1- und GGUF-v3-Checkpoint-Reader/-Writer | Laden von HuggingFace-`.safetensors`- oder quantisierten `.gguf`-Gewichten |
| **Schicht 3a** | `synop-autograd` | Reverse-Mode-Tape/VJP-Engine, 10 fusionierte Optimierer (`AdamW`, `Lion`, `Adafactor` usw.), `VerifiedGrads<'a>` und `GradScaler` | Eigene Backward-Pässe, Optimierer oder Mixed-Precision-Trainingsschleifen |
| **Schicht 3a** | `synop-nn` | Kernschichten (`Linear`, `RmsNorm`, `Embedding`, `Conv`), KV-Cache, `LlamaForCausalLM`, MoE, SSM, DiT, DLM und spekulative Drafter | Aufbau von Modellarchitekturen oder Training neuronaler Module |
| **Schicht 3a** | `synop-vision` | `RoIAlign`, `GridSample`, NMS, GIoU, Swin-Fenster, Mixup/CutMix sowie ConvNeXt-/Swin-/ViT-/MBConv-/FPN-Backbones | Computer-Vision-Vorverarbeitung, Objekterkennung oder Backbone-Modelle |
| **Schicht 3a** | `synop-audio` | STFT, Mel, MFCC, Griffin-Lim, SincResample, SpecAugment sowie Conformer-/RNN-T-/RVQ-/FSQ-Sprachmodule | Audio-DSP-Frontends oder Sprach-/Akustikmodelle |
| **Schicht 3a** | `synop-3d` | 3D Gaussian Splatting (EWA-Projektion + Tile-Rasterizer), Instant-NGP-HashGrid-NeRF und PointNet++-Schichten | Neural Rendering, Punktwolken oder 3D-Game-Engine-Integration |
| **Schicht 3b** | `synop-inspect` | Zero-Overhead-`ActiveSessionRegistry`, `JacobianLens`, `GradientChecker`, `NormChecker`, `DiagnosticsSuite`, CKA und Quantisierungs-SQNR-Forensik | Debuggen von NaN-/explodierenden Gradienten, VJP/JVP-Prüfung oder Layer-Profiling |
| **Schicht 4** | `synop-model` | Eingefrorene Multi-Net-Topologie, Zero-Copy-`WeightBank`, CoW-`StateBank`, 4-Domänen-`PrecisionMap`, `AdapterBank` und `ModalityRouter` | Verwaltung von Multi-Adapter-Modellen, LoRA-Bänken oder Mixed-Precision-Plänen |
| **Schicht 5** | `synop-serve` | Reine Inferenz-Engine: Continuous Batching, Paged-KV-Pool, Prefix-Radix-Cache, zustandsloses Philox-Decoding, spekulatives + Multi-LoRA-SGMV | Latenzarmes LLM-/Multimodal-Serving ohne Trainings-Overhead |
| **Schicht 6** | `synop-framework` | Schlankes, komponierbares Trainings- & Universal-RL-Framework (`GRPO`, `Dr.GRPO`, `RLOO`, `PPO`, `DPO`, `SimPO`, `OPD`, Diffusion-/Flow-RL, Control-RL) | Post-Training-RLVR, Destillation oder Control-RL-Schleifen |
| **Interop-Achse** | `synop-translate` | Central-Hub Canonical IR, `DialectVerifier`, `SourceRewriter`, Gewichts-/Layout-Übersetzer, Multi-Target-Emitter (PyTorch/HF/JAX/SynOP) und Äquivalenz-Orakel | Import von PyTorch-/HuggingFace-/JAX-Modellen nach SynOP oder Export zwischen Frameworks |
| **FFI-Brücke** | `synop-ffi` | Reine C99-ABI (`libsynop_ffi`), 1032B `dlclose`-sichere TLS-`PanicFirewall` und natives Ziel für C++20/C#/Java/UE5/Unity/Mobile | Neue Rust-APIs für C99, C++20, C#, Java, Kotlin, Swift, UE5 oder Unity bereitstellen |
| **Node-Brücke** | `synop-node` | Reines C-Node-API-v9-Addon (`napi-rs`, `synop_node.node`) hinter `@synop-rs/synop` | Neue Rust-APIs für TypeScript und Node.js bereitstellen |
| **Codegen-Tool** | `synop-xtask` | Deterministischer SSOT-Codegenerator für ABI-Header und Op-Tabellen unter `generated/` | 6-Sprachen-Schema-Artefakte nach Änderungen an `synop-opschema` neu erzeugen oder prüfen (`--check`) |
:::

---

## 2. Einrichtung

:::steps
#### 1. Workspace klonen & GPU-Isolation setzen

Klonen Sie das Repository und wechseln Sie in das Workspace-Stammverzeichnis. Setzen Sie vor CPU-Unit-Tests, Integrationstests und Codegen-Prüfungen stets `CUDA_VISIBLE_DEVICES=`, um laufende GPU-Workloads nicht zu stören.

```bash
git clone https://github.com/synop-rs/SynOP.git
cd SynOP
```

#### 2. Host-Sprache wählen & bauen

Wählen Sie Ihre Zielsprache einmal aus; die Auswahl synchronisiert sich automatisch mit den ausführbaren Programmen in Abschnitt 3.

:::tabs group=lang
@tab [rs] Rust
Benötigt Rust 1.75+ (Edition 2021) ohne externe C-Bibliotheken für CPU-Builds.

```bash
CUDA_VISIBLE_DEVICES= cargo test -p synop-compute --lib typed_tensor
CUDA_VISIBLE_DEVICES= cargo test -p synop-inspect
CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-translate
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

@tab [py] Python
Nutzt `uv` für isolierte Python-3.10+-Umgebungen (getestet mit 3.11) und `maturin` zum Bau des PyO3-Nativmoduls (`synop._core`).

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python maturin pytest
CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv      # Editable PyO3 build into .venv
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/   # Full zero-dep Python suite
```

Halten Sie `torch` und `transformers` in einer getrennten Umgebung für numerische Live-Äquivalenzprüfungen gegen PyTorch/HuggingFace:

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=python /path/to/torch-env/bin/python -m pytest -v tests/python/test_translate.py
```

@tab [ts] TypeScript
Benötigt Node.js 20.0+ (natives ESM, `node:test` sowie TC39 `using` / `Symbol.dispose`) für `@synop-rs/synop` (Node-API v9).

```bash
(cd ts && npm install)
CUDA_VISIBLE_DEVICES= cargo build -p synop-node
# Stage target/debug/libsynop_node.{so,dylib,dll} -> ts/synop_node.node and sync _opschema_generated.ts
node ts/scripts/stage-native.mjs
# Release: cargo build -p synop-node --release && SYNOP_PROFILE=release node ts/scripts/stage-native.mjs
(cd ts && CUDA_VISIBLE_DEVICES= npm test)
```

Kompakter Build- und Testaufruf: `(cd ts && CUDA_VISIBLE_DEVICES= npm run build && npm test)`.

@tab [cpp] C++20
Alle Header in `cpp/include/synop/` bestehen die Tests sowohl unter regulärem C++20 als auch unter striktem `-fno-exceptions -fno-rtti` (Rückgabe über `synop::Expected<T>`).

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
# Defaults SYNOP_FFI_LIB_DIR to target/debug; pass -DSYNOP_FFI_LIB_DIR=$PWD/target/release for release
CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build
CUDA_VISIBLE_DEVICES= cmake --build cpp/build -j
CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build --output-on-failure -V
```

Verlinken Sie externe CMake-Targets gegen `SynOP::synop` (exportiert `cpp/include`, `generated/include`, `cxx_std_20` und `libsynop_ffi`).

@tab [ue5] Unreal Engine 5
Liefert ein natives UE-5.3+-Plugin (`unreal/Plugins/SynOP/SynOP.uplugin`) für `Win64`, `Linux`, `Mac`, `Android` und `IOS`.

```bash
# Validates SynOP.uplugin, builds release synop-ffi, and stages headers + synop_abi.h + native lib
CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh   # Optional flags: --debug, --skip-rust
cp -r unreal/Plugins/SynOP /path/to/YourUEProject/Plugins/SynOP
```

Aktivieren Sie `"SynOP"` in der `.uproject`, tragen Sie `"SynOPRuntime"` in `PublicDependencyModuleNames` Ihrer `<YourGame>.Build.cs` ein, erzeugen Sie die Projektdateien neu und nutzen Sie `#include "synop/synop.hpp"` (kompatibel mit Unreals `-fno-exceptions -fno-rtti`-Standard).

@tab [cs] C# / Unity
`csharp/src/SynOP/SynOP.csproj` zielt gleichzeitig auf `netstandard2.1` (Unity Mono + IL2CPP) und `net8.0`.

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln
CUDA_VISIBLE_DEVICES= ./scripts/pack_unity_upm.sh       # Optional flags: --debug, --skip-rust, --skip-dotnet
```

`pack_unity_upm.sh` prüft auf `.asmdef`-Kollisionen und leere `.asmdef`-Ordner in `unity/Packages/com.synop.runtime/Runtime/` und platziert danach `SynOP.dll` unter `Plugins/Managed/` sowie `libsynop_ffi.*` unter `Plugins/<OS>/<Arch>/`. Import über **Package Manager -> Add package from disk... -> `unity/Packages/com.synop.runtime/package.json`**.

> **Unity IL2CPP AOT**: Alle P/Invoke-Structs (`FiniteF32`, `DeviceAddr`, `SynopNumericStatusInfoNative`, `SynopGrpoLossResultNative`) sind strikt blittable im C99-Layout. Hot-Path-APIs akzeptieren `ReadOnlySpan<float>` / `Span<float>` (`stackalloc` und `NativeArray<T>`) für GC-freie Frame-Updates.

@tab [java] Java 23 / KMP
`jvm/` stellt `:synop-java` (JDK 23 Panama FFM — ohne JNI-Boilerplate), `:synop-jni`, `:synop-kmp` und `:synop-android` (automatisch aktiv, sobald `ANDROID_HOME` oder `ANDROID_SDK_ROOT` gesetzt ist) bereit.

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= GRADLE_OPTS="-Xmx2g -Dorg.gradle.daemon=false" gradle -p jvm check

# Android AAR (requires ANDROID_NDK_HOME, `cargo install cargo-ndk`, and Android rustup targets)
ANDROID_NDK_HOME=/path/to/ndk ./scripts/pack_android_aar.sh   # Flags: --arm64-only, --api 28, --debug

# iOS XCFramework (macOS + Xcode + aarch64-apple-ios / aarch64-apple-ios-sim targets)
./scripts/pack_ios_xcframework.sh   # Outputs ios/build/SynOPFFI.xcframework
```
:::

#### 3. CI-Prüfgates ausführen

Führen Sie die passenden Workspace-Gates aus, bevor Sie einen Pull Request öffnen oder ein Release erstellen.

- [ ] **Rust Core & Sicherheit**: `CUDA_VISIBLE_DEVICES= cargo test -p synop-dtype -p synop-hal -p synop-compute -p synop-autograd`
- [ ] **Diagnostik & Transpiler**: `CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-inspect -p synop-translate`
- [ ] **SSOT-6-Sprachen-Codegen**: `CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check`
- [ ] **Python-Suite**: `CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv && CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/`
- [ ] **TypeScript-Suite**: `CUDA_VISIBLE_DEVICES= cargo build -p synop-node && node ts/scripts/stage-native.mjs && (cd ts && CUDA_VISIBLE_DEVICES= npm test)`
- [ ] **C99 & C++20 (`-fno-exceptions -fno-rtti`)**: `CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi && cmake -S cpp -B cpp/build && cmake --build cpp/build -j && ctest --test-dir cpp/build --output-on-failure`
- [ ] **C# / .NET**: `CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln`
- [ ] **Java 23 / KMP**: `CUDA_VISIBLE_DEVICES= gradle -p jvm check`
:::

---

## 3. Erstes lauffähiges Programm

Jeder Tab führt eine vollständige End-to-End-Pipeline aus, die gegen die Test-Suiten des Repositories verifiziert ist.

:::tabs group=lang
@tab [rs] Rust
Compile-Time-sicherer kausaler Attention-Softmax (`Finite` + `MaskSafe` -> `MaskSafe` -> `Finite`).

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
Native Rust-RMSNorm + SiLU-Aktivierung + deterministische Philox-geseedete Linear-Projektion.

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
Deterministisches TC39-`using`-RAII, native Rust-Matrixmultiplikation und `NormChecker`-Diagnostik.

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
Zero-Overhead-`TypedTensor`-Pipeline, die sauber unter `-fno-exceptions -fno-rtti` kompiliert.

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
GC-freier `stackalloc`-`Span<float>`-Kausal-Softmax kompatibel mit Unity IL2CPP AOT.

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
Native `TypedTensor`-Pipeline ohne JNI über JDK 23 Panama FFM mit deterministischem try-with-resources.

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
:::

---

## 4. Detailreferenz

:::details Voraussetzungs-Matrix
| Ziel | Mindest-Toolchain | Build- / Testbefehl | Paketiertes Artefakt |
| :--- | :--- | :--- | :--- |
| **Rust Core** | Rust 1.75+ (Edition 2021) | `cargo test` | Workspace-Crates (`synop` + 21 Crates) |
| **Python** | Python 3.10+ (getestet 3.11) | `uv` + `maturin` + `pytest` | PyPI-Wheel (`synop`) |
| **TypeScript / JS** | Node.js 20.0+ (ESM + TC39 `using`) | `cargo` + `node ./scripts/stage-native.mjs` + `npm test` | `@synop-rs/synop` (`synop_node.node` + `dist/`) |
| **C99 & C++20** | GCC 11+ / Clang 14+ / MSVC 2022, CMake 3.20+ | `cargo` + `cmake` + `ctest` | `libsynop_ffi.{so,dylib,dll,a}` + `cpp/include/synop/` |
| **Unreal Engine 5** | UE 5.3+ (C++20) | `./scripts/pack_unreal_plugin.sh` | `unreal/Plugins/SynOP/` |
| **C# / .NET / Unity** | .NET 8 SDK (`netstandard2.1` + `net8.0`), Unity 2022.3+ | `dotnet test csharp/SynOP.sln` + `./scripts/pack_unity_upm.sh` | `SynOP.dll` & UPM `unity/Packages/com.synop.runtime/` |
| **Java / KMP / Mobile** | JDK 23 (Panama FFM), Gradle 8.12+, Android NDK / Xcode | `gradle -p jvm check` + `pack_android_aar.sh` / `pack_ios_xcframework.sh` | Maven-JARs, Android-`jniLibs`-AAR, iOS `SynOPFFI.xcframework` |
:::

:::details Workspace-Verzeichnisstruktur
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
:::

:::details Fehlerbehebung beim Setup
| Symptom | Wahrscheinliche Ursache | Lösung |
| :--- | :--- | :--- |
| Tests belegen versehentlich GPU-Speicher auf einem ausgelasteten Server | `CUDA_VISIBLE_DEVICES` nicht geleert | Befehle mit `CUDA_VISIBLE_DEVICES=` starten, um reine CPU-Ausführung zu erzwingen. |
| `maturin develop` findet Python nicht oder nutzt System-`pip` | Fehlendes `--uv`-Flag oder falsches venv | `.venv/bin/maturin develop --uv` nach `uv venv --python 3.11 .venv` ausführen. |
| `ts/npm test` scheitert mit `Cannot find module '.../synop_node.node'` | Natives Addon gebaut, aber nicht gestaged | `cargo build -p synop-node && node ts/scripts/stage-native.mjs` ausführen (für Release `SYNOP_PROFILE=release`). |
| C++/C#/Java finden `libsynop_ffi.so` zur Laufzeit nicht | Shared Library nicht gebaut oder nicht im Loader-Pfad | `cargo build -p synop-ffi` ausführen; für eigene Binaries außerhalb von CTest `LD_LIBRARY_PATH=$PWD/target/debug` (Linux) bzw. `DYLD_LIBRARY_PATH` (macOS) setzen. |
| CMake findet `synop_ffi` nach `--release`-Build nicht | `SYNOP_FFI_LIB_DIR` zeigt standardmäßig auf `target/debug` | Neu konfigurieren mit `cmake -S cpp -B cpp/build -DSYNOP_FFI_LIB_DIR=$PWD/target/release`. |
| `gradle -p jvm check` meldet OOM, falsches JDK oder Panama-Fehler | JDK < 23 aktiv oder knapper Daemon-Heap | `JAVA_HOME` auf JDK 23 setzen und `GRADLE_OPTS="-Xmx2g -Dorg.gradle.daemon=false" gradle -p jvm check` starten. |
| `synop-xtask -- codegen --check` schlägt fehl | `synop-opschema` geändert ohne Neugenerierung | `cargo run -p synop-xtask -- codegen` ausführen und aktualisierte Dateien unter `generated/` committen. |
| `pack_android_aar.sh` bricht sofort ab | `ANDROID_NDK_HOME` oder `cargo-ndk` fehlt | `ANDROID_NDK_HOME=/path/to/ndk` exportieren, `cargo install cargo-ndk` ausführen und `aarch64-linux-android` / `x86_64-linux-android` per `rustup target add` installieren. |
:::

### Nächste Schritte

- [02 — Sicherheit & numerische Integrität](02-safety-and-numeric-integrity.md) — 5-Schichten-Compile-Time-Schutz gegen NULL, NaN und Inf.
- [03 — Kern-Stack: Compute, NN & Domänen](03-core-stack-compute-nn-domains.md) — HAL, FlashAttention, Quantisierung, Autograd, Vision, Audio und 3D.
- [06 — Deep Diagnostics Suite](06-deep-diagnostics-suite.md) — Jacobi-SVD, Finite-Differenzen-Gradientenprüfung und Norm-Forensik.
- [07 — SynOP Central Hub Transpiler](07-synop-central-hub-transpiler.md) — Bidirektionale Übersetzung für PyTorch, HuggingFace und JAX.
- [08 — Polyglot-Interop & Game-Engines](08-polyglot-interop-and-engines.md) — C99/C++20, UE5, C#/Unity IL2CPP, Java 23, KMP, Android und iOS.
