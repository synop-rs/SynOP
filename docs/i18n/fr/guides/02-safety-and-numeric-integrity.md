# 02 — Architecture de sûreté et d'intégrité numérique

Les frameworks de deep learning souffrent couramment de bogues silencieux en production : pointeurs périphériques nuls après un OOM ou une allocation de taille nulle, propagation silencieuse de `NaN`/`Inf` à travers les masques d'attention causaux ou les passes arrière en précision mixte, et mutation non déterministe d'un PRNG global.

SynOP traite **l'élimination des valeurs NULL, NaN et Inf comme un invariant de premier ordre du système de types**, et non comme une vérification a posteriori.

---

## 1. Le modèle de défense en cinq couches

```mermaid
flowchart LR
    L1["1. Frontière de crate<br/>#![forbid(unsafe_code)]<br/>0 .unwrap() en production"]
    L2["2. Exclusion physique de NULL<br/>DeviceAddr(NonZeroU64)<br/>DeviceBacking::{Empty, Allocated}"]
    L3["3. Newtypes scalaires de domaine<br/>FiniteF32 / PositiveF32<br/>LogProbF32 / UnitIntervalF32"]
    L4["4. Typestate zéro octet<br/>TypedTensor&lt;Finite&gt;<br/>TypedTensor&lt;MaskSafe&gt;<br/>TypedTensor&lt;Unverified&gt;"]
    L5["5. Verrou zéro passe supplémentaire<br/>DeviceNumericStatus 4 o<br/>VerifiedGrads&lt;'a&gt; affine"]

    L1 --> L2 --> L3 --> L4 --> L5
```

---

## 2. Confinement de `unsafe` par crate et zéro `.unwrap()`

- **Crates cœur en Rust pur** (`synop-dtype`, `synop-opschema`, `synop-dist`, `synop-graph`, `synop-tensor`, `synop-autograd`, `synop-nn`, `synop-vision`, `synop-audio`, `synop-3d`, `synop-inspect`, `synop-model`, `synop-serve`, `synop-framework`, `synop-translate`) imposent `#![forbid(unsafe_code)]` à la racine du crate.
- **Isolation du code `unsafe`** : le mot-clé `unsafe` existe strictement dans les modules frontières OS/matériel (`synop-hal::pal`, chargeurs dynamiques de pilotes matériels et points d'entrée ABI FFI dans `synop-ffi` / `synop-node`), audités par rapport à des invariants explicites.
- **Zéro `.unwrap()` en production** : le code de production renvoie des erreurs typées (`ComputeError`, `HalError`, `InspectError`, `TranslateError`, etc.) plutôt que de paniquer.
- **Interdiction des comparaisons sensibles à NaN** : `clippy.toml` proscrit `partial_cmp` au profit d'un ordre total (`f32::total_cmp` / `f64::total_cmp`), afin qu'un `NaN` ne corrompe jamais silencieusement un tri, un `argmax` ou un routage top-$k$.

---

## 3. Exclusion physique de NULL (`synop-hal`)

Les tenseurs de taille nulle et les tampons non alloués constituent une source fréquente de déréférencements de pointeurs nuls dans les pilotes GPU et aux frontières FFI C.

SynOP sépare structurellement le stockage sous-jacent dans `synop-hal` :

- `DeviceAddr(NonZeroU64)` : un pointeur périphérique alloué est garanti non nul au niveau du type. Appeler `DeviceAddr::new(0)` renvoie `Err(HalError::NullPointer)`.
- `DeviceBacking` :
  - `DeviceBacking::Empty` — vue ou tenseur de taille nulle ; impossible à déréférencer comme adresse périphérique.
  - `DeviceBacking::Allocated { addr: DeviceAddr, bytes: usize, ... }` — allocation physiquement non nulle.
- À travers les liaisons FFI C99/C++20/C#/Java (`synop-ffi`), chaque handle opaque traverse un pare-feu de vérification de nullité et un `PanicFirewall` local au thread (`catch_unwind` + code d'erreur + `synop_last_error_message()`), garantissant qu'aucun panic Rust ne se propage jamais au-delà d'une frontière ABI.

---

## 4. Newtypes numériques de domaine (`synop-dtype`)

Les hyperparamètres, probabilités, pondérations de perte et taux d'apprentissage sont validés une seule fois à la construction grâce à des newtypes sans surcoût :

| Type | Invariant | Usage typique |
| :--- | :--- | :--- |
| `FiniteF32` / `FiniteF64` | `v.is_finite()` (rejette `NaN`, `+Inf`, `-Inf`) | Pertes, récompenses, écrêtage de gradients, températures |
| `PositiveF32` / `PositiveF64` | `v.is_finite() && v > 0.0` | `eps`, taux d'apprentissage, planchers de variance, RoPE `theta` |
| `NonNegativeF32` | `v.is_finite() && v >= 0.0` | Décroissance de poids, normes L1/L2, pénalités KL |
| `UnitIntervalF32` | `0.0 <= v <= 1.0` | Taux de dropout, décroissance EMA, $\epsilon$ d'écrêtage PPO |
| `LogProbF32` | `v.is_finite() && v <= 0.0` | Log-probabilités de tokens en RLVR (`GRPO`, `PPO`, `DPO`) |

---

## 5. Typestate fantôme zéro octet : `TypedTensor<S>` (`synop-compute`)

Les masques d'attention causaux contiennent légitimement $-\infty$ (`-inf`) avant `softmax`. Traiter tous les tenseurs de manière uniforme comme « finis » interdit soit le masquage causal standard, soit la vérification NaN/Inf.

SynOP résout ce dilemme par un **typestate `PhantomData` zéro octet** (`size_of::<TypedTensor<S>>() == size_of::<DenseTensor>()`) :

- `TypedTensor<Unverified>` : tenseur fraîchement chargé ou importé de l'extérieur ; doit être vérifié avant d'entrer dans des pipelines de calcul sûrs.
- `TypedTensor<Finite>` : prouvé exempt de `NaN` et de `±Inf`.
- `TypedTensor<MaskSafe>` : prouvé exempt de `NaN` et de `+Inf`, autorisant `-Inf` exclusivement pour les masques d'attention additifs.

### Transitions d'états (imposées à la compilation)

```
DenseTensor / Unverified
   ├── verify_finite() ──────────▶ TypedTensor<Finite>
   └── causal_mask_f32() ────────▶ TypedTensor<MaskSafe>

TypedTensor<Finite> + TypedTensor<MaskSafe>
   └── apply_additive_mask() ────▶ TypedTensor<MaskSafe>
           └── softmax_mask_safe() ──▶ TypedTensor<Finite>   (purifies -inf -> 0.0!)
```

Ce typestate exact est préservé non seulement en Rust (`synop_compute::TypedTensor<S>`), mais également en **C++20** (`synop::TypedTensor<synop::FiniteState>` / `MaskSafeState` / `UnverifiedState`, sans aucun surcoût à l'exécution) et en **C#** (`TypedTensor<FiniteState>`).

---

## 6. Verrou numérique zéro passe supplémentaire et jeton affine `VerifiedGrads<'a>`

Vérifier chaque tenseur de gradient dans un noyau séparé gaspille de la bande passante mémoire sur les grands modèles. SynOP adopte une conception en deux parties sans passe supplémentaire :

1. **Verrou `DeviceNumericStatus` 4 octets sans verrouillage (lock-free)** : les noyaux de calcul et les passes arrière activent atomiquement des indicateurs binaires (`HAS_NAN`, `HAS_INF`, `HAS_SUBNORMAL`) tout en écrivant les sorties lors de la même passe mémoire.
2. **Jeton affine `VerifiedGrads<'a>`** :
   - `verify_grads(...)` inspecte le verrou et les tampons de gradients, et ne produit un jeton de capacité à usage unique `VerifiedGrads<'a>` que lorsque chaque gradient est fini.
   - `Optimizer::step_verified(&mut self, verified: VerifiedGrads<'_>)` **consomme** le jeton par valeur, garantissant à la compilation qu'une étape d'optimisation ne peut jamais appliquer de gradients corrompus par `NaN`/`Inf` aux paramètres du modèle.

---

## 7. PRNG déterministe à clé (`PhiloxRng`)

Un état global mutable de PRNG compromet la reproductibilité lors d'exécutions multi-GPU, multithread ou multi-frameworks.

- `synop-dtype::PhiloxRng` implémente le générateur basé sur compteur **Philox-4x32-10** avec séparation explicite des domaines (`RngDomain::WEIGHT_INIT`, `RngDomain::DROPOUT`, `RngDomain::SAMPLING`, `RngDomain::EXPLORATION`).
- Lorsque `synop-translate` ingère un modèle PyTorch utilisant `torch.randn(...)` avec état implicite, `DialectVerifier` (mode canonique) et `SourceRewriter` (mode réécriture hybride) le transforment automatiquement en flux explicites à clé `PhiloxRng` / `jax.random.split`.
