# 01 — Démarrage rapide et matrice de compilation multi-langages

Bienvenue dans **SynOP** — un framework de deep learning, de service d'inférence et d'apprentissage par renforcement universel, natif en Rust pur et multi-matériel (CPU, CUDA, ROCm, Metal, Vulkan, TPU/PJRT et OOT/NPU personnalisés).

Ce manuel vous guide étape par étape dans l'organisation du workspace, l'installation et la compilation de SynOP dans chaque langage et moteur de jeu pris en charge, l'écriture et l'exécution de votre premier programme de bout en bout dans six langages, ainsi que le dépannage des problèmes d'environnement les plus courants.

> **Convention d'isolation GPU** : Chaque test unitaire CPU, test d'intégration et vérification de génération de code de ce guide peut être exécuté en toute sécurité sur un poste de travail exécutant des charges GPU actives en préfixant les commandes par `CUDA_VISIBLE_DEVICES=`.

---

## 1. À qui s'adresse ce guide et comment SynOP est structuré

Que vous soyez un **ingénieur systèmes** écrivant des noyaux Rust ou C++20 sans allocation, un **chercheur ML** itérant en Python avec une interopérabilité PyTorch/HuggingFace, un **ingénieur TypeScript full-stack** exécutant des diagnostics dans Node.js, ou un **développeur de jeux/mobile** déployant l'inférence dans Unreal Engine 5, Unity, Android ou iOS — vous interagissez exactement avec le même moteur d'exécution Rust.

SynOP impose trois règles structurelles à travers l'ensemble du dépôt :
1. **Zéro dépendance d'exécution externe dans la pile cœur** : Tout, de la quantification FP8/GGUF et du GEMM BLIS à l'autograd, aux couches neuronales, au service d'inférence, aux diagnostics et au transpileur inter-frameworks, réside dans 22 crates modulaires du workspace.
2. **Génération de code ABI à Source Unique de Vérité (SSOT)** : `synop-opschema` définit les 63 opérateurs cœur canoniques et les constantes de schéma ; `synop-xtask` génère de manière déterministe des en-têtes et des liaisons synchronisés pour **6 langages** (`generated/{include,python,ts,csharp,java,kotlin}`).
3. **Sûreté à la compilation avant tout** : La finitude numérique, l'exclusion physique de NULL et les pare-feux anti-panique FFI sont des invariants partagés par chaque liaison de langage (voir [02 — Sûreté et intégrité numérique](02-safety-and-numeric-integrity.md)).

### Aperçu des 22 crates du workspace

| Couche | Crate | Rôle | Quand y toucher |
| :--- | :--- | :--- | :--- |
| **Façade racine** | `synop` (`.`) | Façade Rust unifiée réexportant toutes les couches ainsi que l'extension Python PyO3 optionnelle (`src/python/`) | Importer SynOP dans des applications Rust ou compiler le wheel Python via `maturin` |
| **Fondation** | `synop-dtype` | Formats `#![no_std]`, SoftFloat, FP8 (9 types), BitPacked1, 17 schémas de quantification, scalaires de domaine (`FiniteF32`..`LogProbF32`) et `PhiloxRng` | Ajouter des codecs de quantification, des dtypes, des scalaires de domaine ou une logique RNG déterministe |
| **Fondation** | `synop-opschema` | `#![no_std]` `OpDescriptor` de 64B, 63 schémas d'opérateurs cœur, inférence de formes symboliques et 14 spécifications d'opérateurs de domaine | Ajouter ou modifier des signatures d'opérateurs canoniques avant d'exécuter `synop-xtask` |
| **Couche 0 (HAL)** | `synop-hal` | Chargeur dynamique de pilotes OS PAL (`dlopen`), `DeviceAddr`/`DeviceBacking`, GEMM BLIS CPU AVX2+FMA et backends CUDA/ROCm/Metal/Vulkan/TPU-PJRT chargés à l'exécution | Porter sur un nouveau matériel, régler les pilotes SIMD/GPU ou déboguer la découverte de périphériques |
| **Couche 1** | `synop-compute` | Allocateur de blocs avec cache, `DenseTensor`, `TypedTensor<S>` à zéro octet, verrou `DeviceNumericStatus` et noyaux de calcul CPU/GPU fusionnés | Implémenter ou optimiser des noyaux tensoriels, FlashAttention ou des transitions d'états typés |
| **Couche 1.5** | `synop-dist` | Chargeur runtime `libnccl.so.2`, SPI `CollectiveBackend` enfichable, DDP et FSDP ZeRO-3 | Configurer des collectives multi-GPU ou un entraînement distribué partitionné |
| **Couche 2** | `synop-tensor` | Mathématiques matricielles autonomes, einsum, BLAS mis à l'échelle/groupé, algèbre linéaire exacte/itérative/randomisée (cuSOLVER + CPU), matrices creuses CSR/COO et kNN spatial | Exécuter de l'algèbre linéaire numérique ou des opérations creuses/spatiales sans dépendances de réseaux neuronaux |
| **Couche 2** | `synop-graph` | IR de graphe SSA statique, passes de compilation (DCE/CSE/fusion), planificateur mémoire statique et capture/rejeu CUDA Graph | Compiler des graphes d'exécution statiques ou réduire le surcoût de lancement de noyaux |
| **Couche 2** | `synop-io` | Lecteurs/écrivains de checkpoints Safetensors v1 et GGUF v3 sans dépendance | Charger des poids HuggingFace `.safetensors` ou quantifiés `.gguf` |
| **Couche 3a** | `synop-autograd` | Moteur Tape/VJP en mode inverse, 10 optimiseurs fusionnés (`AdamW`, `Lion`, `Adafactor`, etc.), `VerifiedGrads<'a>` et `GradScaler` | Écrire des passes arrière personnalisées, des optimiseurs ou des boucles d'entraînement en précision mixte |
| **Couche 3a** | `synop-nn` | Couches cœur (`Linear`, `RmsNorm`, `Embedding`, `Conv`), cache KV, `LlamaForCausalLM`, MoE, SSM, DiT, DLM et brouillons spéculatifs | Construire des architectures de modèles ou entraîner des modules de réseaux neuronaux |
| **Couche 3a** | `synop-vision` | `RoIAlign`, `GridSample`, NMS, GIoU, fenêtres Swin, Mixup/CutMix et backbones ConvNeXt/Swin/ViT/MBConv/FPN | Prétraitement de vision par ordinateur, détection ou modèles backbone |
| **Couche 3a** | `synop-audio` | STFT, Mel, MFCC, Griffin-Lim, SincResample, SpecAugment et modules parole Conformer/RNN-T/RVQ/FSQ | Frontaux DSP audio ou modélisation acoustique/vocale |
| **Couche 3a** | `synop-3d` | 3D Gaussian Splatting (projection EWA + rastériseur par tuiles), Instant-NGP HashGrid NeRF et couches PointNet++ | Rendu neuronal, nuages de points ou intégration spatiale 3D pour moteurs de jeu |
| **Couche 3b** | `synop-inspect` | `ActiveSessionRegistry` sans surcoût, `JacobianLens`, `GradientChecker`, `NormChecker`, `DiagnosticsSuite`, CKA et analyse forensique SQNR de quantification | Déboguer des NaN/gradients explosifs, vérifier les adjoints VJP/JVP ou profiler la santé des couches |
| **Couche 4** | `synop-model` | Topologie multi-réseaux figée, `WeightBank` zéro-copie, `StateBank` CoW, `PrecisionMap` à 4 domaines, `AdapterBank` et `ModalityRouter` | Gérer des modèles multi-adaptateurs, des banques LoRA ou des plans de précision mixte |
| **Couche 5** | `synop-serve` | Moteur d'inférence pur : batching continu, pool KV paginé, cache préfixe radix, décodage Philox sans état, spéculatif + SGMV multi-LoRA | Déployer un service LLM/multimodal à faible latence sans surcoût d'entraînement |
| **Couche 6** | `synop-framework` | Framework léger et composable d'entraînement et de RL universel (`GRPO`, `Dr.GRPO`, `RLOO`, `PPO`, `DPO`, `SimPO`, `OPD`, RL diffusion/flux, RL contrôle) | Exécuter des boucles de post-entraînement RLVR, de distillation ou de RL de contrôle |
| **Axe d'interopérabilité** | `synop-translate` | IR canonique Central Hub, `DialectVerifier`, `SourceRewriter`, traducteur de poids/disposition, émetteurs multi-cibles (PyTorch/HF/JAX/SynOP) et oracle d'équivalence | Importer des modèles PyTorch/HuggingFace/JAX dans SynOP ou exporter entre frameworks |
| **Pont FFI** | `synop-ffi` | ABI C99 pur (`libsynop_ffi`), `PanicFirewall` TLS de 1032B sûr pour `dlclose` et cible native C++20/C#/Java/UE5/Unity/mobile | Exposer de nouvelles API Rust vers C99, C++20, C#, Java, Kotlin, Swift, UE5 ou Unity |
| **Pont Node** | `synop-node` | Addon natif Node-API v9 en C pur (`napi-rs`) (`synop_node.node`) sous-tendant `@synop-rs/synop` | Exposer de nouvelles API Rust vers TypeScript et Node.js |
| **Outil de codegen** | `synop-xtask` | Générateur de code SSOT déterministe émettant les en-têtes ABI et tables d'opérateurs dans `generated/` | Régénérer ou vérifier (`--check`) les artefacts de schéma pour 6 langages après modification de `synop-opschema` |

---

## 2. Matrice des prérequis

| Cible | Chaîne d'outils minimale | Commande de compilation / test | Artefact empaqueté |
| :--- | :--- | :--- | :--- |
| **Cœur Rust** | Rust 1.75+ (édition 2021) | `cargo test` | Crates du workspace (`synop` + 21 crates) |
| **Python** | Python 3.10+ (testé 3.11) | `uv` + `maturin` + `pytest` | Wheel PyPI (`synop`) |
| **TypeScript / JS** | Node.js 20.0+ (ESM + TC39 `using`) | `cargo` + `node ./scripts/stage-native.mjs` + `npm test` | `@synop-rs/synop` (`synop_node.node` + `dist/`) |
| **C99 & C++20** | GCC 11+ / Clang 14+ / MSVC 2022, CMake 3.20+ | `cargo` + `cmake` + `ctest` | `libsynop_ffi.{so,dylib,dll,a}` + `cpp/include/synop/` |
| **Unreal Engine 5** | UE 5.3+ (C++20) | `./scripts/pack_unreal_plugin.sh` | `unreal/Plugins/SynOP/` |
| **C# / .NET / Unity** | SDK .NET 8 (`netstandard2.1` + `net8.0`), Unity 2022.3+ | `dotnet test csharp/SynOP.sln` + `./scripts/pack_unity_upm.sh` | `SynOP.dll` & UPM `unity/Packages/com.synop.runtime/` |
| **Java / KMP / Mobile** | JDK 23 (Panama FFM), Gradle 8.12+, Android NDK / Xcode | `gradle -p jvm check` + `pack_android_aar.sh` / `pack_ios_xcframework.sh` | JARs Maven, AAR Android `jniLibs`, iOS `SynOPFFI.xcframework` |

---

## 3. Installation et configuration d'environnement étape par étape

Clonez d'abord le dépôt et entrez à la racine du workspace :

```bash
git clone https://github.com/synop-rs/SynOP.git
cd SynOP
```

### 3.1 Cœur Rust (les 22 crates du workspace)

Assurez-vous que `rustc --version` affiche `1.75.0` ou plus récent (`rustup update stable`). Aucune bibliothèque C système n'est requise pour les compilations CPU :

```bash
# Verify TypedTensor typestate safety, Deep Diagnostics Suite, Transpiler, and SSOT codegen
CUDA_VISIBLE_DEVICES= cargo test -p synop-compute --lib typed_tensor
CUDA_VISIBLE_DEVICES= cargo test -p synop-inspect
CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-translate
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

### 3.2 Python (`uv` + `maturin` + environnement d'équivalence PyTorch/HF optionnel)

SynOP utilise `uv` pour des environnements Python rapides et reproductibles ainsi que `maturin` pour compiler le module natif PyO3 (`synop._core`) :

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python maturin pytest
CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv      # Editable PyO3 build into .venv
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/   # Full zero-dep Python suite
```

**Équivalence numérique PyTorch + HuggingFace en direct (optionnelle)** : Conservez `torch` et `transformers` dans un environnement séparé afin que `.venv` reste sans dépendance, puis exécutez :

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=python /path/to/torch-env/bin/python -m pytest -v tests/python/test_translate.py
```

### 3.3 TypeScript / Node.js (`@synop-rs/synop`, Node-API v9)

Vérifiez que `node --version` est `>=20.0.0` (requis par `ts/package.json` pour ESM natif, `node:test` et TC39 `using` / `Symbol.dispose`) :

```bash
(cd ts && npm install)
CUDA_VISIBLE_DEVICES= cargo build -p synop-node
# Stage target/debug/libsynop_node.{so,dylib,dll} -> ts/synop_node.node and sync _opschema_generated.ts
node ts/scripts/stage-native.mjs
# (Release: cargo build -p synop-node --release && SYNOP_PROFILE=release node ts/scripts/stage-native.mjs)
(cd ts && CUDA_VISIBLE_DEVICES= npm test)
```

Vous pouvez aussi exécuter `(cd ts && CUDA_VISIBLE_DEVICES= npm run build && npm test)` en une seule commande.

### 3.4 C99 et C++20 (`libsynop_ffi`, `-fno-exceptions -fno-rtti`)

Chaque en-tête C++20 dans `cpp/include/synop/` est testé **à la fois** en C++20 standard et sous le mode strict `-fno-exceptions -fno-rtti` (en renvoyant `synop::Expected<T>` au lieu de lever des exceptions) :

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
# Defaults SYNOP_FFI_LIB_DIR to target/debug; pass -DSYNOP_FFI_LIB_DIR=$PWD/target/release for release
CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build
CUDA_VISIBLE_DEVICES= cmake --build cpp/build -j
CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build --output-on-failure -V
```

Dans votre propre projet CMake, liez contre `SynOP::synop` (qui exporte `cpp/include`, `generated/include`, `cxx_std_20` et `libsynop_ffi`).

### 3.5 Plugin natif Unreal Engine 5.3+

SynOP fournit un descripteur de plugin UE5 (`unreal/Plugins/SynOP/SynOP.uplugin`, UE `5.3.0+`, prenant en charge `Win64`, `Linux`, `Mac`, `Android` et `IOS`) :

```bash
# Validates SynOP.uplugin, builds release synop-ffi, and stages headers + synop_abi.h + native lib
CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh   # Optional flags: --debug, --skip-rust
cp -r unreal/Plugins/SynOP /path/to/YourUEProject/Plugins/SynOP
```

Activez ensuite `"SynOP"` dans votre `.uproject`, ajoutez `"SynOPRuntime"` à `PublicDependencyModuleNames` dans `<YourGame>.Build.cs`, régénérez les fichiers de projet et incluez `#include "synop/synop.hpp"` (compile proprement avec les paramètres par défaut `-fno-exceptions -fno-rtti` d'Unreal).

### 3.6 C# / .NET / Unity (`netstandard2.1` + `net8.0` + UPM + IL2CPP)

`csharp/src/SynOP/SynOP.csproj` cible simultanément `netstandard2.1` (Unity Mono + IL2CPP) et `net8.0` (.NET bureau/serveur) :

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln
CUDA_VISIBLE_DEVICES= ./scripts/pack_unity_upm.sh       # Optional flags: --debug, --skip-rust, --skip-dotnet
```

`pack_unity_upm.sh` vérifie l'absence totale de collisions `.asmdef` dans un même répertoire ou de dossiers `.asmdef` vides dans `unity/Packages/com.synop.runtime/Runtime/`, puis place `SynOP.dll` dans `Plugins/Managed/` et `libsynop_ffi.*` dans `Plugins/<OS>/<Arch>/`. Importez dans Unity 2022.3+ via **Package Manager → Add package from disk... → `unity/Packages/com.synop.runtime/package.json`**.

> **Notes Unity IL2CPP AOT** : Toutes les structures P/Invoke (`FiniteF32`, `DeviceAddr`, `SynopNumericStatusInfoNative`, `SynopGrpoLossResultNative`) sont strictement blittables avec des assertions de disposition correspondant au C99. Les API des chemins chauds acceptent `ReadOnlySpan<float>` / `Span<float>` (`stackalloc` et `NativeArray<T>`) pour des mises à jour d'images **sans GC** sous IL2CPP.

### 3.7 Java 23 (Panama FFM) / Kotlin Multiplatform / Android AAR / iOS XCFramework

`jvm/` contient `:synop-java` (JDK 23 Panama FFM — zéro code répétitif JNI), `:synop-jni` (Android/JVM historique), `:synop-kmp` (Kotlin Multiplatform) et `:synop-android` (activé automatiquement lorsque `ANDROID_HOME` ou `ANDROID_SDK_ROOT` est défini) :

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

## 4. Premiers programmes complets (visites guidées ligne par ligne)

Chaque exemple ci-dessous construit un véritable pipeline SynOP de bout en bout en utilisant des API vérifiées issues des suites de tests du dépôt.

### 4.1 Rust — Softmax d'attention causale sûr à la compilation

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

### 4.2 Python — RMSNorm + SiLU + Projection Linéaire natifs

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

### 4.3 TypeScript — RAII déterministe (`using`) + MatMul + Diagnostics de normes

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

### 4.4 C++20 (`-fno-exceptions -fno-rtti`) — Pipeline `TypedTensor` sans surcoût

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

### 4.5 C# / .NET — Softmax causale `Span` sans GC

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

### 4.6 Java 23 (Panama FFM) — Pipeline natif `TypedTensor` sans JNI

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

## 5. Visite de l'arborescence du workspace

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

## 6. Liste de contrôle de vérification CI

Exécutez ces commandes depuis la racine du workspace avant d'ouvrir une pull request ou de publier une version :

- [ ] **Cœur Rust et Sûreté** : `CUDA_VISIBLE_DEVICES= cargo test -p synop-dtype -p synop-hal -p synop-compute -p synop-autograd`
- [ ] **Diagnostics et Transpileur** : `CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-inspect -p synop-translate`
- [ ] **Génération de code SSOT 6 langages** : `CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check`
- [ ] **Suite Python** : `CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv && CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/`
- [ ] **Suite TypeScript** : `CUDA_VISIBLE_DEVICES= cargo build -p synop-node && node ts/scripts/stage-native.mjs && (cd ts && CUDA_VISIBLE_DEVICES= npm test)`
- [ ] **C99 & C++20 (`-fno-exceptions -fno-rtti`)** : `CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi && cmake -S cpp -B cpp/build && cmake --build cpp/build -j && ctest --test-dir cpp/build --output-on-failure`
- [ ] **C# / .NET** : `CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln`
- [ ] **Java 23 / KMP** : `CUDA_VISIBLE_DEVICES= gradle -p jvm check`

---

## 7. Dépannage courant de l'installation

| Symptôme | Cause probable | Solution |
| :--- | :--- | :--- |
| Les tests allouent accidentellement de la mémoire GPU sur un serveur chargé | `CUDA_VISIBLE_DEVICES` non vidé | Préfixez les commandes par `CUDA_VISIBLE_DEVICES=` pour forcer une exécution uniquement sur CPU. |
| `maturin develop` ne trouve pas Python ou utilise le `pip` système | Indicateur `--uv` manquant ou mauvais venv | Exécutez `.venv/bin/maturin develop --uv` après avoir créé `.venv` via `uv venv --python 3.11 .venv`. |
| `ts/npm test` échoue avec `Cannot find module '.../synop_node.node'` | Addon natif compilé mais non déployé | Exécutez `cargo build -p synop-node && node ts/scripts/stage-native.mjs` (utilisez `SYNOP_PROFILE=release` pour les compilations release). |
| C++/C#/Java ne peuvent pas charger `libsynop_ffi.so` à l'exécution | Bibliothèque partagée non compilée ou absente du chemin du chargeur | Exécutez `cargo build -p synop-ffi` ; pour des binaires personnalisés hors CTest, définissez `LD_LIBRARY_PATH=$PWD/target/debug` (Linux) ou `DYLD_LIBRARY_PATH` (macOS). |
| CMake ne trouve pas `synop_ffi` après une compilation `--release` | `SYNOP_FFI_LIB_DIR` pointe par défaut sur `target/debug` | Reconfigurez avec `cmake -S cpp -B cpp/build -DSYNOP_FFI_LIB_DIR=$PWD/target/release`. |
| `gradle -p jvm check` rencontre un OOM, un mauvais JDK ou une erreur Panama | JDK < 23 actif ou tas daemon trop petit | Faites pointer `JAVA_HOME` vers JDK 23 et exécutez `GRADLE_OPTS="-Xmx2g -Dorg.gradle.daemon=false" gradle -p jvm check`. |
| `synop-xtask -- codegen --check` échoue | `synop-opschema` a été modifié sans régénération | Exécutez `cargo run -p synop-xtask -- codegen` et validez les fichiers mis à jour sous `generated/`. |
| `pack_android_aar.sh` se termine immédiatement | `ANDROID_NDK_HOME` ou `cargo-ndk` manquant | Exportez `ANDROID_NDK_HOME=/path/to/ndk`, installez `cargo install cargo-ndk` et ajoutez `aarch64-linux-android` / `x86_64-linux-android` via `rustup target add`. |

---

## 8. Étapes suivantes

- **Comprendre les garanties de sûreté à la compilation en 5 couches de SynOP** : [02 — Sûreté et intégrité numérique](02-safety-and-numeric-integrity.md)
- **Explorer les piles Compute, NN, Vision, Audio et 3D** : [03 — Pile cœur : Compute, NN et Domaines](03-core-stack-compute-nn-domains.md)
- **Inspecter les jacobiens, les gradients par différences finies et la santé des normes** : [06 — Suite de diagnostics avancés](06-deep-diagnostics-suite.md)
- **Traduire des modèles PyTorch / HuggingFace / JAX via SynOP** : [07 — Transpileur central Hub SynOP](07-synop-central-hub-transpiler.md)
- **Approfondir la FFI C++/C#/Unity/UE5/Java/Mobile** : [08 — Interopérabilité polyglotte et moteurs de jeu](08-polyglot-interop-and-engines.md)
