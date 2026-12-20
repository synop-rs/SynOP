# 09 — Qu'est-ce que le HAL ? Architecture de la couche d'abstraction matérielle

:::tldr
- **Objectif** | Comprendre ce qu'est une couche d'abstraction matérielle (HAL), pourquoi les frameworks de deep learning échouent sans elle, et comment `synop-hal` exécute un binaire unique sur CPU, CUDA, ROCm, Metal, Vulkan, TPU et NPU personnalisés.
- **Ordre** | `OS PAL (dlopen)` -> `Probe ISA / GPU` -> `DeviceBacking (non-null)` -> `ExecutionStream` -> `Kernel Launch`
- **Garantie** | Zéro liaison à la compilation avec des SDK fournisseurs, élimination physique de `NULL` (`DeviceAddr(NonZeroU64)`), et découverte de pilotes au runtime sûre vis-à-vis de `fork()`.
:::

---

## 1. Qu'est-ce que le HAL (Hardware Abstraction Layer) ?

Une **couche d'abstraction matérielle (HAL)** est la fine frontière de couche 0 située entre votre code d'apprentissage automatique et le silicium physique (CPU, GPU NVIDIA, GPU AMD, Apple Silicon, GPU Vulkan, Google TPU et NPU personnalisés).

Sans HAL, chaque opération tensorielle (`matmul`, `softmax`, `rmsnorm`) devrait coder en dur des appels C spécifiques au fournisseur (`cuLaunchKernel`, `hipModuleLaunchKernel`, `MTLComputeCommandEncoder`). Avec `synop-hal`, les couches supérieures (`synop-compute`, `synop-nn`, `synop-serve`, `synop-framework`) communiquent avec quatre traits stables — `HardwareDevice`, `DeviceBuffer`, `ExecutionStream` et `CompiledKernel` — tandis que le HAL gère en dessous la découverte des pilotes, les adresses mémoire et le dispatch.

:::cards
@card [LAYER 0A] `synop_hal::pal` (Pare-feu OS)
Charge les bibliothèques partagées (`libcuda.so.1`, `libamdhip64.so`, `libvulkan.so.1`, `libtpu.so`) via `dlopen`/`dlsym` à l'exécution. Applique également `ForkEpochStamp`, le CSPRNG de l'OS et `PathNormalizer` protégé contre le ZIP-slip.

@card [LAYER 0B] `synop_hal::core` (Contrat Zéro-NULL)
Définit `DeviceAddr(NonZeroU64)`, `DeviceBacking::{Empty, Allocated}`, `HalEventToken` sur 24 o, `LaunchGrid` sur 36 o, `GpuArchProfile` et les 4 traits périphériques dyn-compatibles.

@card [LAYER 0C] `synop_hal::cpu` (Moteur SIMD & BLIS)
Sonde l'ISA CPU au runtime (AVX2+FMA+F16C / NEON), configure le `DenormalGuard` MXCSR, gère `NumaSlabAllocator` avec Linux THP et exécute `blis_gemm_f32` multi-cœur 6x16 ainsi que le GEMV quantifié.

@card [LAYER 0D] `synop_hal::accel` (6 Backends + OOT/NPU)
CUDA, ROCm/HIP, Apple Metal, Vulkan 1.3 Compute et Google TPU/PJRT chargés au runtime, plus `HalDeviceRegistry` pour les plugins NPU hors arbre (OOT).
:::

```mermaid
flowchart TD
    subgraph APP["Pile SynOP supérieure (agnostique du matériel)"]
        UP["synop-compute / synop-nn / synop-serve / synop-framework<br/>Appelle HardwareDevice, DeviceBuffer, ExecutionStream"]:::copper
    end

    subgraph HAL_CORE["Couche 0 — synop-hal Core & OS PAL"]
        CORE["synop_hal::core<br/>DeviceAddr(NonZeroU64) + DeviceBacking + LaunchGrid 36 o"]:::teal
        PAL["synop_hal::pal<br/>dlopen / dlsym + ForkEpochStamp + PathNormalizer"]:::teal
    end

    subgraph SILICON["Backends matériels chargés au runtime (zéro SDK à la compilation)"]
        CPU["Moteur CPU<br/>AVX2+FMA / BLIS 6x16 / THP"]
        CUDA["NVIDIA CUDA<br/>libcuda / NVRTC / cuBLASLt"]
        ROCM["AMD ROCm / HIP<br/>libamdhip64 / hiprtc"]
        MTL["Apple Metal<br/>UMA / MSL / MTLSharedEvent"]
        VK["Vulkan 1.3<br/>SPIR-V / VkFence"]
        TPU["TPU & OOT NPU<br/>PJRT C API / HalDeviceRegistry"]
    end

    UP --> CORE --> PAL
    PAL --> CPU & CUDA & ROCM & MTL & VK & TPU
```

---

## 2. Pourquoi un HAL `dlopen` au runtime surpasse la liaison SDK à la compilation

Les frameworks traditionnels lient `libcudart.so` ou `libamdhip64.so` à la compilation. Cela oblige les utilisateurs à télécharger des toolkits fournisseurs de 4 Go rien que pour compiler, et provoque des plantages immédiats de l'éditeur de liens dynamique (`libcuda.so not found`) lorsque le binaire s'exécute sur un ordinateur portable sans GPU ou sur un nœud CI.

:::compare
@col bad Liaison SDK traditionnelle à la compilation
- Exige l'installation du NVIDIA CUDA Toolkit ou du SDK ROCm sur chaque machine de build.
- Nécessite des builds wheel/binaires séparés pour CPU-only, CUDA 12.1, CUDA 12.8 et ROCm.
- Un pilote manquant fait planter le démarrage du processus avant même l'exécution de `main()`.
- Les pointeurs périphériques bruts `uint64_t` autorisent des déréférencements NULL `0x0` dans les noyaux GPU.

@col good PAL `dlopen` au runtime de SynOP (`synop-hal`)
- Un unique binaire en Rust pur se compile sur n'importe quelle machine sans aucun SDK fournisseur installé.
- `OsPal` sonde les pilotes au runtime ; les GPU absents basculent proprement vers le CPU AVX2/NEON.
- `ForkEpochStamp` détecte `fork()` dans les processus travailleurs et invalide les contextes GPU obsolètes.
- `DeviceBacking::from_raw` rejette `(ptr == 0, len > 0)` avec `Err(HalError::NullPointer)`.
:::

---

## 3. Séquence de découverte matérielle, d'allocation et de lancement

Chaque backend suit la même séquence d'exécution en cinq étapes, de la découverte du pilote jusqu'à la fin du noyau.

```mermaid
sequenceDiagram
    autonumber
    participant App as Appelant / synop-compute
    participant Pal as synop_hal::pal (OsPal)
    participant Core as synop_hal::core
    participant Dev as Backend (CPU / CUDA / Metal / TPU)

    App->>Pal: DynamicLib::open(DriverProbeSpec)
    Pal-->>App: SymbolResolver ou CpuFallback propre
    App->>Dev: enumerate_all_devices() / probe_cpu_isa()
    Dev-->>App: DeviceCapabilitiesSummary + GpuArchProfile
    App->>Core: DeviceBacking::from_raw(ptr, byte_len, op)
    Note over Core,Dev: Rejette (ptr == 0 && byte_len > 0) avant lancement
    Core->>Dev: stream.launch(CompiledKernel, LaunchGrid, KernelArgs)
    Dev-->>App: HalEventToken 24 o (barrière d'achèvement asynchrone)
```

:::steps
#### 1. Sonder le matériel et les pilotes au runtime (`pal` + `accel`)
`enumerate_all_devices()` enregistre toujours le périphérique CPU en premier, puis demande à `OsPal` de sonder les bibliothèques d'accélérateurs optionnelles (`libcuda.so.1`, `libamdhip64.so`, `Metal.framework`, `libvulkan.so.1`, `libtpu.so` / `PJRT_PLUGIN_PATH`).

#### 2. Interroger l'ISA et le profil d'architecture GPU
Utilisez `IsaCapabilityProbe` sur CPU (AVX2, FMA, F16C, AVX-512, NEON) et `GpuArchProfile::from_sm(major, minor)` sur les GPU NVIDIA pour sélectionner la version FlashAttention (`FA1`..`FA4`), la prise en charge FP8 Tensor Core et les cibles de compilation `NvrtcTargetResolver`.

#### 3. Encapsuler chaque tampon dans `DeviceBacking` (porte Zéro-NULL)
Les tenseurs de zéro octet construisent `DeviceBacking::Empty` (sans aucun champ d'adresse). Les allocations non vides encapsulent un `NonZeroU64` dans `DeviceAddr` associé à une taille en octets `NonZeroUsize`.

#### 4. Configurer `DenormalGuard` (CPU) ou `ExecutionStream` (GPU/TPU)
Sur CPU, `DenormalGuard` active les bits MXCSR FTZ/DAZ via RAII pour éliminer les ralentissements 100x des flottants dénormalisés, puis restaure le registre matériel au `drop`. Sur les accélérateurs, les opérations sont mises en file dans des handles `ExecutionStream` typés et étiquetés par `StreamGenId`.

#### 5. Lancer les noyaux et synchroniser avec `HalEventToken` 24 o
Chaque lancement de noyau transmet une `LaunchGrid` à disposition fixe de 36 octets (`grid[3]`, `block[3]`, `shared_mem_bytes`, `flags`) et renvoie ou enregistre un `HalEventToken` de 24 octets sans padding pour les dépendances inter-flux.
:::

---

## 4. Sonder le HAL dans les 6 langages

Chaque langage hôte expose les mêmes primitives runtime de découverte HAL, de sondage ISA CPU, de profil SM GPU et de `blis_gemm_f32`.

:::tabs group=lang
@tab [rs] Rust
```rust
use synop_hal::{
    enumerate_all_devices, DeviceBacking, GpuArchProfile, IsaCapabilityProbe,
    NvrtcTargetResolver,
};

let isa = IsaCapabilityProbe::probe();
let devices = enumerate_all_devices();
let sm89 = GpuArchProfile::from_sm(8, 9); // RTX 4090 / RTX 6000 Ada
let nvrtc = NvrtcTargetResolver::resolve(8, 9, 12, 8);
let empty = DeviceBacking::from_raw(0, 0, "demo")?;
assert!(DeviceBacking::from_raw(0, 4096, "demo").is_err()); // HalError::NullPointer
println!("ISA={:?} devices={} fa={:?} nvrtc={}", isa.level, devices.len(), sm89.max_fa, nvrtc.arch_flag);
```

@tab [py] Python
```python
from synop import hal as sh

isa = sh.probe_cpu_isa()
devices = sh.enumerate_devices()
ada = sh.GpuArchProfile.from_sm(8, 9)
nvrtc = sh.resolve_nvrtc_target(8, 9, 12, 8)
print("CPU ISA:", isa, "Devices:", len(devices), "Ada FA:", ada, "NVRTC:", nvrtc)
print("DenormalGuard OK:", sh.verify_denormal_guard())
```

@tab [ts] TypeScript
```ts
import { hal } from "@synop-rs/synop";

const isa = hal.probeCpuIsa();
const ada = hal.gpuProfileFromSm(8, 9);
const fa2Ok = hal.gpuProfileSupportsFa(8, 9, "fa2");
const nvrtc = hal.resolveNvrtcTarget(8, 9, 12, 8);
console.log({ isa, ada, fa2Ok, nvrtc, thpBytes: hal.THP_THRESHOLD_BYTES });
```

@tab [cpp] C++20
```cpp
#include <cstdio>
#include "synop/hal.hpp"

int main() {
    auto isa = synop::hal::probe_cpu_isa();
    auto ada = synop::hal::gpu_profile_from_sm(8, 9);
    auto page = synop::hal::os_page_size();
    std::printf("page=%zu has_avx2=%d\n", page, isa.value().has_avx2 ? 1 : 0);
    return 0;
}
```

@tab [cs] C# / Unity
```csharp
using SynOP.Hal;

var isa = HalRuntime.ProbeCpuIsa();
var ada = HalRuntime.GpuProfileFromSm(8, 9);
ulong pageSize = HalRuntime.OsPageSize();
Console.WriteLine($"Page={pageSize}, AVX2={isa.HasAvx2}");
```

@tab [java] Java 23 / KMP
```java
import rs.synop.hal.HalRuntime;

var isa = HalRuntime.probeCpuIsa().unwrap();
var ada = HalRuntime.gpuProfileFromSm(8, 9).unwrap();
long page = HalRuntime.osPageSize();
System.out.println("Page=" + page + " AVX2=" + isa.hasAvx2());
```
:::

---

## 5. Référence approfondie & matrice des backends

:::details Backends matériels pris en charge et matrice des pilotes au runtime
| Backend | Bibliothèque runtime chargée par `OsPal` | Pile d'exécution et de compilation | Cas d'usage principal |
| :--- | :--- | :--- | :--- |
| **CPU** | Aucune (toujours disponible) | AVX2+FMA+F16C / NEON explicites, `blis_gemm_f32` 6x16, `CpuWorkStealingPool`, `NumaSlabAllocator` Linux THP, `DenormalGuard` MXCSR | Repli universel, tests CI, inférence CPU embarquée et moteurs de jeu |
| **NVIDIA CUDA** | `libcuda.so.1`, `libnvrtc.so`, `libcublasLt.so`, `libcufft.so` | Driver API, NVRTC JIT, cuBLASLt, VMM (`CudaVmmService`), CUDA Graphs (`CudaGraphService`), Green Contexts | Entraînement LLM à haut débit, service FP8/BF16, FlashAttention |
| **AMD ROCm / HIP** | `libamdhip64.so`, `libhiprtc.so` | Vtable pilote HIP + `HiprtcCompiler` | Entraînement et service sur GPU AMD Instinct MI250/MI300 |
| **Apple Metal** | `Metal.framework` (macOS / iOS) | Architecture mémoire unifiée (UMA), MSL/metallib, `MTLSharedEvent` | Ordinateurs portables Mac Apple Silicon et inférence locale iOS |
| **Vulkan 1.3** | `libvulkan.so.1` / `vulkan-1.dll` | Shaders de calcul SPIR-V, storage buffers, `VkFence` | Calcul GPU desktop/Android multi-fournisseurs sans CUDA/Metal |
| **Google TPU / OpenXLA** | `libtpu.so` ou `$PJRT_PLUGIN_PATH` | Vtable complète de l'API C PJRT (`PjrtApiVTable`, `TpuDevice`, `TpuCompiledExecutable`) | Pods Cloud TPU et accélérateurs compatibles OpenXLA PJRT |
| **Custom OOT / NPU** | Plugin utilisateur via `HalDeviceRegistry` | Implémente `HardwareDevice`, `DeviceBuffer`, `ExecutionStream`, `CompiledKernel` | NPU propriétaires, ASIC IA, DSP embarqués personnalisés |
:::

:::details Types à disposition fixe du cœur HAL et garde-fous de sécurité
| Symbole | Taille / Invariant | Rôle |
| :--- | :--- | :--- |
| `DeviceAddr` | `8 B` (`#[repr(transparent)] NonZeroU64`) | Adresse périphérique physiquement non nulle ; `checked_add` rejette le débordement `u64` |
| `DeviceBacking` | Enum (`Empty` / `Allocated { addr, len }`) | Sépare structurellement les vues de 0 octet des tampons alloués non nuls |
| `HalEventToken` | `24 B` (zéro padding) | Jeton de synchronisation inter-flux sûr à travers le FFI C99 |
| `LaunchGrid` | `36 B` (disposition fixe) | Dimensions 3D grille/bloc, octets de mémoire partagée et drapeaux de lancement |
| `ForkEpochStamp` | PID de processus + compteur d'époque | Détecte `fork()` dans les travailleurs Python/Unix afin d'éviter la corruption des handles de pilote GPU |
| `PathNormalizer` | Prison de chemin lexicale stricte | Bloque la traversée de répertoires `..` et les attaques ZIP-slip lors du chargement de plugins/modèles |
| `DenormalGuard` | Garde RAII du registre MXCSR | Active FTZ/DAZ pendant l'exécution des noyaux CPU et restaure l'état matériel au `drop` |
| `THP_THRESHOLD_BYTES` | `2 MiB` (`2_097_152 B`) | Seuil d'alignement pour les Linux Transparent Huge Pages dans `NumaSlabAllocator` |
:::

:::details Commandes de vérification et de dépannage HAL
```bash
# Exécuter tous les tests unitaires synop-hal en toute sécurité sans toucher aux GPU actifs
CUDA_VISIBLE_DEVICES= cargo test -p synop-hal

# Vérifier les preuves d'ABI HAL C99/C++20 et de disposition POD
CUDA_VISIBLE_DEVICES= cargo test -p synop-ffi hal
```

| Symptôme | Cause racine | Correction |
| :--- | :--- | :--- |
| `enumerate_all_devices()` ne renvoie que le CPU sur une machine GPU | `CUDA_VISIBLE_DEVICES=` est défini à vide, ou `libcuda.so.1` n'est pas dans `LD_LIBRARY_PATH` | Désactiver `CUDA_VISIBLE_DEVICES` pour les exécutions GPU et vérifier `ldconfig -p \| grep libcuda` |
| `HalError::NullPointer` lors du lancement d'un noyau | `byte_len > 0` non vide associé à un pointeur brut `0` | Construire les tranches vides avec `byte_len == 0` (`DeviceBacking::Empty`) |
| Erreur de handle CUDA obsolète après `fork` dans Python `multiprocessing` | Le processus enfant a hérité du contexte primaire CUDA du parent | Utiliser la méthode de démarrage `spawn` ou vérifier `ForkEpochStamp::is_forked()` avant de réinitialiser |
:::
