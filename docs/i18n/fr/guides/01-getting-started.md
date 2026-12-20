# 01 — Démarrage rapide & matrice de compilation multilingue

:::tldr
- **Objectif** | Compiler, vérifier et exécuter SynOP en Rust, Python, TypeScript, C99/C++20, UE5, C#/Unity et Java 23/KMP/Mobile.
- **Ordre** | Architecture & pipeline SSOT -> Clonage & compilation par langage hôte -> Premier programme exécutable -> Tables de référence.
- **Garantie** | Un seul moteur pure-Rust de 22 crates, 63 opérateurs centraux SSOT générés pour 6 langages et sûreté numérique partagée à la compilation.
:::

---

## 1. Architecture & pipeline SSOT

Chaque binding de langage et plugin de moteur de jeu appelle le même moteur d'exécution Rust de 22 crates. `synop-opschema` définit les 63 opérateurs centraux canoniques et 14 spécifications d'opérateurs de domaine, et `synop-xtask` émet des artefacts ABI synchronisés pour les six cibles hôtes.

```mermaid
flowchart TD
    subgraph S1 ["1. Fondation & schéma SSOT (#![no_std] · 2 crates)"]
        DTYPE["synop-dtype<br/>FP8 · 17 Quant · Scalaires · PhiloxRng"]:::copper
        SCHEMA["synop-opschema<br/>OpDescriptor 64 o · 63 ops centraux"]:::copper
    end

    subgraph S2 ["2. HAL, Calcul, Domaines & Codegen (13 crates)"]
        L02["L0–L2 HAL, Calcul & IR<br/>hal · compute · dist · tensor · graph · io"]:::teal
        L3["L3a–L3b Entraînement, Domaines & Inspect<br/>autograd · nn · vision · audio · 3d · inspect"]:::teal
        XTASK["synop-xtask Codegen<br/>63 ops centraux -&gt; generated/"]:::copper
    end

    subgraph S3 ["3. Inférence, RL, Hub, FFI & ABI générée (7 crates)"]
        L46["L4–L6 Modèle, Serve, RL & Hub<br/>model · serve · framework · translate · synop"]:::teal
        FFI["Ponts FFI natifs<br/>PyO3 · synop-node · synop-ffi (C99)"]:::teal
        GEN["Artefacts SSOT generated/<br/>include · py · ts · csharp · java · kt"]:::copper
    end

    subgraph S4 ["4. Six langages hôtes & moteurs jeu / mobile"]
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
@card [CŒUR ZÉRO-DEP] 22 crates autonomes dans le workspace
La quantification FP8/GGUF, BLIS GEMM, l'autograd, les couches neuronales, le serving, les diagnostics et le transpileur inter-frameworks s'exécutent sans aucune dépendance externe au runtime.

@card [CODEGEN SSOT] Un schéma, six langages
`synop-opschema` définit 63 opérateurs centraux ; `synop-xtask` génère de façon déterministe des en-têtes et tables d'opérateurs synchronisés sous `generated/{include,python,ts,csharp,java,kotlin}`.

@card [SÛRETÉ D'ABORD] Invariants partagés à la compilation
La finitude numérique (`TypedTensor<S>`), l'exclusion physique du NULL (`DeviceBacking`) et le pare-feu de paniques FFI s'appliquent à l'identique sur chaque binding — voir [02 — Sûreté & intégrité numérique](02-safety-and-numeric-integrity.md).
:::

:::details Matrice complète des 22 crates du workspace
| Couche | Crate | Rôle | Quand y toucher |
| :--- | :--- | :--- | :--- |
| **Façade racine** | `synop` (`.`) | Façade Rust unifiée réexportant toutes les couches et l'extension Python PyO3 optionnelle (`src/python/`) | Importer SynOP dans une app Rust ou compiler la wheel Python via `maturin` |
| **Fondation** | `synop-dtype` | Formats `#![no_std]`, SoftFloat, FP8 (9 types), BitPacked1, 17 schémas de quantification, scalaires de domaine (`FiniteF32`..`LogProbF32`) et `PhiloxRng` | Ajouter des codecs de quantification, types numériques, scalaires de domaine ou PRNG déterministe |
| **Fondation** | `synop-opschema` | `OpDescriptor` `#![no_std]` de 64 o, 63 schémas d'opérateurs centraux, inférence symbolique de formes et 14 specs de domaine | Ajouter ou modifier des signatures canoniques avant de lancer `synop-xtask` |
| **Couche 0 (HAL)** | `synop-hal` | Chargeur dynamique de pilotes OS PAL (`dlopen`), `DeviceAddr`/`DeviceBacking`, BLIS GEMM CPU AVX2+FMA et backends chargés au runtime CUDA/ROCm/Metal/Vulkan/TPU-PJRT | Porter sur un nouveau matériel, régler les pilotes SIMD/GPU ou déboguer la détection matériel |
| **Couche 1** | `synop-compute` | Allocateur à blocs avec cache, `DenseTensor`, `TypedTensor<S>` à 0 octet, verrou `DeviceNumericStatus` et noyaux CPU/GPU fusionnés | Implémenter ou optimiser des noyaux tenseurs, FlashAttention ou transitions typestate |
| **Couche 1.5** | `synop-dist` | Chargeur runtime `libnccl.so.2`, SPI `CollectiveBackend` enfichable, DDP et FSDP ZeRO-3 | Configurer les collectives multi-GPU ou l'entraînement distribué partitionné |
| **Couche 2** | `synop-tensor` | Calcul matriciel autonome, einsum, BLAS mis à l'échelle/groupé, algèbre linéaire exacte/itérative/aléatoire (cuSOLVER + CPU), matrices creuses CSR/COO et kNN spatial | Exécuter de l'algèbre linéaire numérique ou des ops creuses/spatiales sans dépendance NN |
| **Couche 2** | `synop-graph` | IR de graphe SSA statique, passes de compilation (DCE/CSE/fusion), planificateur mémoire statique et capture/rejeu CUDA Graph | Compiler des graphes d'exécution statiques ou réduire le surcoût de lancement noyau |
| **Couche 2** | `synop-io` | Lecteurs/écrivains Safetensors v1 et GGUF v3 sans dépendance | Charger des poids HuggingFace `.safetensors` ou quantifiés `.gguf` |
| **Couche 3a** | `synop-autograd` | Moteur Tape/VJP en mode inverse, 10 optimiseurs fusionnés (`AdamW`, `Lion`, `Adafactor`, etc.), `VerifiedGrads<'a>` et `GradScaler` | Écrire des passes backward personnalisées, optimiseurs ou boucles en précision mixte |
| **Couche 3a** | `synop-nn` | Couches de base (`Linear`, `RmsNorm`, `Embedding`, `Conv`), cache KV, `LlamaForCausalLM`, MoE, SSM, DiT, DLM et drafters spéculatifs | Construire des architectures de modèles ou entraîner des modules neuronaux |
| **Couche 3a** | `synop-vision` | `RoIAlign`, `GridSample`, NMS, GIoU, fenêtres Swin, Mixup/CutMix et backbones ConvNeXt/Swin/ViT/MBConv/FPN | Prétraitement vision par ordinateur, détection ou modèles backbone |
| **Couche 3a** | `synop-audio` | STFT, Mel, MFCC, Griffin-Lim, SincResample, SpecAugment et modules parole Conformer/RNN-T/RVQ/FSQ | Frontends DSP audio ou modélisation vocale/acoustique |
| **Couche 3a** | `synop-3d` | 3D Gaussian Splatting (projection EWA + rastériseur par tuiles), Instant-NGP HashGrid NeRF et couches PointNet++ | Rendu neuronal, nuages de points ou intégration spatiale 3D en moteur de jeu |
| **Couche 3b** | `synop-inspect` | `ActiveSessionRegistry` sans surcoût, `JacobianLens`, `GradientChecker`, `NormChecker`, `DiagnosticsSuite`, CKA et analyse SQNR de quantification | Déboguer des NaN/explosions de gradients, vérifier les adjoints VJP/JVP ou profiler les couches |
| **Couche 4** | `synop-model` | Topologie multi-réseaux figée, `WeightBank` zéro-copie, `StateBank` CoW, `PrecisionMap` 4 domaines, `AdapterBank` et `ModalityRouter` | Gérer des modèles multi-adaptateurs, banques LoRA ou plans de précision mixte |
| **Couche 5** | `synop-serve` | Moteur d'inférence pur : batching continu, pool KV paginé, cache radix de préfixes, décodage Philox sans état, spéculatif + SGMV multi-LoRA | Déployer du serving LLM/multimodal basse latence sans surcoût d'entraînement |
| **Couche 6** | `synop-framework` | Framework fin et composable d'entraînement & RL universel (`GRPO`, `Dr.GRPO`, `RLOO`, `PPO`, `DPO`, `SimPO`, `OPD`, RL diffusion/flux, RL contrôle) | Exécuter des boucles de post-entraînement RLVR, distillation ou RL de contrôle |
| **Axe Interop** | `synop-translate` | IR canonique Central Hub, `DialectVerifier`, `SourceRewriter`, traducteur poids/layout, émetteurs multi-cibles (PyTorch/HF/JAX/SynOP) et oracle d'équivalence | Importer des modèles PyTorch/HuggingFace/JAX vers SynOP ou exporter entre frameworks |
| **Pont FFI** | `synop-ffi` | ABI C99 pure (`libsynop_ffi`), `PanicFirewall` TLS 1032 o sûr sous `dlclose` et cible native C++20/C#/Java/UE5/Unity/mobile | Exposer de nouvelles API Rust à C99, C++20, C#, Java, Kotlin, Swift, UE5 ou Unity |
| **Pont Node** | `synop-node` | Addon natif C Node-API v9 (`napi-rs`) (`synop_node.node`) alimentant `@synop-rs/synop` | Exposer de nouvelles API Rust à TypeScript et Node.js |
| **Outil Codegen** | `synop-xtask` | Générateur de code SSOT déterministe émettant en-têtes ABI et tables d'opérateurs dans `generated/` | Régénérer ou vérifier (`--check`) les artefacts de schéma 6 langages après édition de `synop-opschema` |
:::

---

## 2. Procédure d'installation

:::steps
#### 1. Cloner le workspace et isoler le GPU

Clonez le dépôt et placez-vous à la racine du workspace. Préfixez les tests unitaires CPU, tests d'intégration et vérifications codegen avec `CUDA_VISIBLE_DEVICES=` pour les isoler des charges GPU actives.

```bash
git clone https://github.com/synop-rs/SynOP.git
cd SynOP
```

#### 2. Sélectionner votre langage hôte et compiler

Cliquez une fois sur votre langage cible ; ce choix reste synchronisé avec les programmes exécutables de la section 3.

:::tabs group=lang
@tab [rs] Rust
Nécessite Rust 1.75+ (édition 2021) sans aucune bibliothèque C externe pour les compilations CPU.

```bash
CUDA_VISIBLE_DEVICES= cargo test -p synop-compute --lib typed_tensor
CUDA_VISIBLE_DEVICES= cargo test -p synop-inspect
CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-translate
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

@tab [py] Python
Utilise `uv` pour isoler Python 3.10+ (testé en 3.11) et `maturin` pour compiler le module natif PyO3 (`synop._core`).

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python maturin pytest
CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv      # Editable PyO3 build into .venv
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/   # Full zero-dep Python suite
```

Conservez `torch` et `transformers` dans un environnement distinct pour les tests d'équivalence numérique en direct contre PyTorch/HuggingFace :

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=python /path/to/torch-env/bin/python -m pytest -v tests/python/test_translate.py
```

@tab [ts] TypeScript
Nécessite Node.js 20.0+ (ESM natif, `node:test` et TC39 `using` / `Symbol.dispose`) pour `@synop-rs/synop` (Node-API v9).

```bash
(cd ts && npm install)
CUDA_VISIBLE_DEVICES= cargo build -p synop-node
# Stage target/debug/libsynop_node.{so,dylib,dll} -> ts/synop_node.node and sync _opschema_generated.ts
node ts/scripts/stage-native.mjs
# Release: cargo build -p synop-node --release && SYNOP_PROFILE=release node ts/scripts/stage-native.mjs
(cd ts && CUDA_VISIBLE_DEVICES= npm test)
```

Compilation et test en une commande : `(cd ts && CUDA_VISIBLE_DEVICES= npm run build && npm test)`.

@tab [cpp] C++20
Tous les en-têtes dans `cpp/include/synop/` passent les tests en C++20 standard ainsi qu'en mode strict `-fno-exceptions -fno-rtti` (avec retour `synop::Expected<T>`).

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
# Defaults SYNOP_FFI_LIB_DIR to target/debug; pass -DSYNOP_FFI_LIB_DIR=$PWD/target/release for release
CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build
CUDA_VISIBLE_DEVICES= cmake --build cpp/build -j
CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build --output-on-failure -V
```

Liez vos cibles CMake externes à `SynOP::synop` (exporte `cpp/include`, `generated/include`, `cxx_std_20` et `libsynop_ffi`).

@tab [ue5] Unreal Engine 5
Fournit un plugin natif UE 5.3+ (`unreal/Plugins/SynOP/SynOP.uplugin`) ciblant `Win64`, `Linux`, `Mac`, `Android` et `IOS`.

```bash
# Validates SynOP.uplugin, builds release synop-ffi, and stages headers + synop_abi.h + native lib
CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh   # Optional flags: --debug, --skip-rust
cp -r unreal/Plugins/SynOP /path/to/YourUEProject/Plugins/SynOP
```

Activez `"SynOP"` dans `.uproject`, ajoutez `"SynOPRuntime"` à `PublicDependencyModuleNames` dans `<YourGame>.Build.cs`, régénérez les fichiers projet puis incluez `#include "synop/synop.hpp"` (compatible avec `-fno-exceptions -fno-rtti` d'Unreal).

@tab [cs] C# / Unity
`csharp/src/SynOP/SynOP.csproj` cible simultanément `netstandard2.1` (Unity Mono + IL2CPP) et `net8.0`.

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln
CUDA_VISIBLE_DEVICES= ./scripts/pack_unity_upm.sh       # Optional flags: --debug, --skip-rust, --skip-dotnet
```

`pack_unity_upm.sh` vérifie l'absence de collision `.asmdef` ou de dossier `.asmdef` vide dans `unity/Packages/com.synop.runtime/Runtime/`, puis déploie `SynOP.dll` dans `Plugins/Managed/` et `libsynop_ffi.*` dans `Plugins/<OS>/<Arch>/`. Importez via **Package Manager -> Add package from disk... -> `unity/Packages/com.synop.runtime/package.json`**.

> **Unity IL2CPP AOT** : Toutes les structures P/Invoke (`FiniteF32`, `DeviceAddr`, `SynopNumericStatusInfoNative`, `SynopGrpoLossResultNative`) sont strictement blittables et alignées sur le layout C99. Les API de chemin critique acceptent `ReadOnlySpan<float>` / `Span<float>` (`stackalloc` et `NativeArray<T>`) pour des mises à jour par frame sans allocation GC.

@tab [java] Java 23 / KMP
`jvm/` fournit `:synop-java` (JDK 23 Panama FFM — zéro code JNI), `:synop-jni`, `:synop-kmp` et `:synop-android` (activé automatiquement si `ANDROID_HOME` ou `ANDROID_SDK_ROOT` est défini).

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= GRADLE_OPTS="-Xmx2g -Dorg.gradle.daemon=false" gradle -p jvm check

# Android AAR (requires ANDROID_NDK_HOME, `cargo install cargo-ndk`, and Android rustup targets)
ANDROID_NDK_HOME=/path/to/ndk ./scripts/pack_android_aar.sh   # Flags: --arm64-only, --api 28, --debug

# iOS XCFramework (macOS + Xcode + aarch64-apple-ios / aarch64-apple-ios-sim targets)
./scripts/pack_ios_xcframework.sh   # Outputs ios/build/SynOPFFI.xcframework
```
:::

#### 3. Exécuter les portes de vérification CI

Lancez les vérifications pertinentes du workspace avant d'ouvrir une pull request ou de publier une version.

- [ ] **Cœur Rust & Sûreté** : `CUDA_VISIBLE_DEVICES= cargo test -p synop-dtype -p synop-hal -p synop-compute -p synop-autograd`
- [ ] **Diagnostics & Transpileur** : `CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-inspect -p synop-translate`
- [ ] **Codegen SSOT 6 langages** : `CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check`
- [ ] **Suite Python** : `CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv && CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/`
- [ ] **Suite TypeScript** : `CUDA_VISIBLE_DEVICES= cargo build -p synop-node && node ts/scripts/stage-native.mjs && (cd ts && CUDA_VISIBLE_DEVICES= npm test)`
- [ ] **C99 & C++20 (`-fno-exceptions -fno-rtti`)** : `CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi && cmake -S cpp -B cpp/build && cmake --build cpp/build -j && ctest --test-dir cpp/build --output-on-failure`
- [ ] **C# / .NET** : `CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln`
- [ ] **Java 23 / KMP** : `CUDA_VISIBLE_DEVICES= gradle -p jvm check`
:::

---

## 3. Premier programme exécutable

Chaque onglet ci-dessous exécute un pipeline complet validé par les suites de tests du dépôt.

:::tabs group=lang
@tab [rs] Rust
Softmax d'attention causale sûr à la compilation (`Finite` + `MaskSafe` -> `MaskSafe` -> `Finite`).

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
RMSNorm Rust natif + activation SiLU + projection Linear déterministe amorcée par Philox.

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
RAII déterministe TC39 `using`, multiplication matricielle Rust native et diagnostics `NormChecker`.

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
Pipeline `TypedTensor` sans surcoût compilant proprement sous `-fno-exceptions -fno-rtti`.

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
Softmax causal zéro-GC sur `stackalloc` `Span<float>` compatible Unity IL2CPP AOT.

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
Pipeline `TypedTensor` natif zéro-JNI via JDK 23 Panama FFM avec libération déterministe try-with-resources.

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

## 4. Référence approfondie

:::details Matrice des prérequis
| Cible | Chaîne d'outils minimale | Commande compilation / test | Artefact packagé |
| :--- | :--- | :--- | :--- |
| **Cœur Rust** | Rust 1.75+ (édition 2021) | `cargo test` | Crates du workspace (`synop` + 21 crates) |
| **Python** | Python 3.10+ (testé en 3.11) | `uv` + `maturin` + `pytest` | Wheel PyPI (`synop`) |
| **TypeScript / JS** | Node.js 20.0+ (ESM + TC39 `using`) | `cargo` + `node ./scripts/stage-native.mjs` + `npm test` | `@synop-rs/synop` (`synop_node.node` + `dist/`) |
| **C99 & C++20** | GCC 11+ / Clang 14+ / MSVC 2022, CMake 3.20+ | `cargo` + `cmake` + `ctest` | `libsynop_ffi.{so,dylib,dll,a}` + `cpp/include/synop/` |
| **Unreal Engine 5** | UE 5.3+ (C++20) | `./scripts/pack_unreal_plugin.sh` | `unreal/Plugins/SynOP/` |
| **C# / .NET / Unity** | SDK .NET 8 (`netstandard2.1` + `net8.0`), Unity 2022.3+ | `dotnet test csharp/SynOP.sln` + `./scripts/pack_unity_upm.sh` | `SynOP.dll` & UPM `unity/Packages/com.synop.runtime/` |
| **Java / KMP / Mobile** | JDK 23 (Panama FFM), Gradle 8.12+, Android NDK / Xcode | `gradle -p jvm check` + `pack_android_aar.sh` / `pack_ios_xcframework.sh` | JAR Maven, AAR Android `jniLibs`, iOS `SynOPFFI.xcframework` |
:::

:::details Arborescence du workspace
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

:::details Matrice de dépannage d'installation
| Symptôme | Cause probable | Correctif |
| :--- | :--- | :--- |
| Les tests allouent par erreur de la mémoire GPU sur un serveur chargé | `CUDA_VISIBLE_DEVICES` non vidé | Préfixez les commandes par `CUDA_VISIBLE_DEVICES=` pour forcer l'exécution CPU seule. |
| `maturin develop` ne trouve pas Python ou invoque le `pip` système | Drapeau `--uv` manquant ou mauvais venv | Exécutez `.venv/bin/maturin develop --uv` après avoir créé `.venv` avec `uv venv --python 3.11 .venv`. |
| `ts/npm test` échoue sur `Cannot find module '.../synop_node.node'` | Addon natif compilé mais non déployé | Exécutez `cargo build -p synop-node && node ts/scripts/stage-native.mjs` (`SYNOP_PROFILE=release` en release). |
| C++/C#/Java ne charge pas `libsynop_ffi.so` au runtime | Bibliothèque partagée non compilée ou hors chemin chargeur | Exécutez `cargo build -p synop-ffi` ; hors CTest, définissez `LD_LIBRARY_PATH=$PWD/target/debug` (Linux) ou `DYLD_LIBRARY_PATH` (macOS). |
| CMake ne trouve pas `synop_ffi` après une build `--release` | `SYNOP_FFI_LIB_DIR` pointe par défaut sur `target/debug` | Reconfigurez avec `cmake -S cpp -B cpp/build -DSYNOP_FFI_LIB_DIR=$PWD/target/release`. |
| `gradle -p jvm check` rencontre un OOM, mauvais JDK ou erreur Panama | JDK < 23 actif ou tas daemon trop petit | Pointez `JAVA_HOME` sur JDK 23 et lancez `GRADLE_OPTS="-Xmx2g -Dorg.gradle.daemon=false" gradle -p jvm check`. |
| `synop-xtask -- codegen --check` échoue | `synop-opschema` modifié sans régénération | Lancez `cargo run -p synop-xtask -- codegen` et commitez les fichiers mis à jour dans `generated/`. |
| `pack_android_aar.sh` quitte immédiatement | `ANDROID_NDK_HOME` ou `cargo-ndk` absent | Exportez `ANDROID_NDK_HOME=/path/to/ndk`, installez `cargo install cargo-ndk` et ajoutez `aarch64-linux-android` / `x86_64-linux-android` via `rustup target add`. |
:::

### Étapes suivantes

- [02 — Sûreté & intégrité numérique](02-safety-and-numeric-integrity.md) — Élimination en 5 couches des NULL, NaN et Inf à la compilation.
- [03 — Pile centrale : Calcul, NN & Domaines](03-core-stack-compute-nn-domains.md) — HAL, FlashAttention, quantification, autograd, Vision, Audio et 3D.
- [06 — Suite de diagnostics approfondis](06-deep-diagnostics-suite.md) — SVD jacobienne, vérification de gradients par différences finies et analyse des normes.
- [07 — Transpileur Central Hub SynOP](07-synop-central-hub-transpiler.md) — Traduction bidirectionnelle PyTorch, HuggingFace et JAX.
- [08 — Interop polyglotte & moteurs de jeu](08-polyglot-interop-and-engines.md) — C99/C++20, UE5, C#/Unity IL2CPP, Java 23, KMP, Android et iOS.
