# 02 — Architecture de sûreté et d'intégrité numérique

Les frameworks de deep learning échouent couramment **en silence** en production. Contrairement aux serveurs web qui renvoient une erreur HTTP 500 lors d'un bogue, un bogue numérique dans un réseau neuronal produit silencieusement des tenseurs d'apparence plausible jusqu'à ce qu'un entraînement de trois jours s'effondre en `NaN` ou qu'un worker d'inférence de moteur de jeu provoque une erreur de segmentation chez un client.

SynOP traite **l'élimination de NULL, NaN, Inf et du non-déterminisme comme des invariants de premier ordre du système de types**, appliqués depuis la couche scalaire `#![no_std]` jusqu'aux liaisons C++20, C# et Java 23.

---

## 1. Pourquoi les frameworks de deep learning échouent en silence en production

Avant d'examiner le système de types de SynOP, considérons cinq modes de défaillance concrets qui surviennent chaque semaine dans les frameworks traditionnels :

1. **Pointeurs de périphérique NULL / zéro octet après un OOM ou des vues vides** : Une tranche de longueur nulle (`shape = [0, 768]`) ou une allocation GPU échouée renvoie l'adresse `0x0`. Les noyaux C/CUDA en aval la déréférencent sans vérification, provoquant une erreur de segmentation du pilote ou un comportement indéfini à travers la FFI.
2. **Fuite de `-Inf` d'attention causale dans les gradients ou couches linéaires** : Les masques causaux triangulaires supérieurs utilisent légitimement `-Inf` avant `softmax`. Si un tenseur de logits masqué atteint accidentellement une couche de projection ou une somme résiduelle — ou si une ligne entièrement remplie de padding contient uniquement des valeurs `-Inf` (`exp(-Inf) / 0.0 = 0.0 / 0.0 = NaN`) — `NaN` infecte silencieusement toute la passe arrière.
3. **Empoisonnement des moments d'optimiseur par `NaN`** : Un seul dépassement FP16 produit un gradient `NaN`. Si `optimizer.step()` s'exécute sans vérifier la finitude, les tampons des premier et second moments d'AdamW (`m`, `v`) restent verrouillés en permanence sur `NaN`, détruisant le checkpoint même si le lot suivant est sain.
4. **Dérive d'état RNG global mutable (`torch.manual_seed`)** : L'état RNG global mute dès que *n'importe quel* sous-système tire des nombres aléatoires. Ajouter une sonde de journalisation, réordonner des workers asynchrones ou partitionner entre rangs décale chaque masque de dropout et échantillon de token ultérieur, brisant la reproductibilité au bit près.
5. **Tri silencieux face à `NaN` et aliasing en place** : La comparaison flottante IEEE-754 standard (`partial_cmp`) renvoie `None` pour `NaN`, corrompant silencieusement `sort_by`, `argmax` et le routage d'experts MoE top-$k$. Parallèlement, un aliasing en place non vérifié dans les graphes dynamiques écrase des activations encore nécessaires aux passes arrière.

---

## 2. Le modèle de défense en cinq couches

SynOP stoppe chacun de ces modes de défaillance à la frontière la plus précoce possible grâce à cinq couches empilées (complétées par un déterminisme PRNG à clé transversal) :

```mermaid
flowchart LR
    L1["1. Frontière de crate<br/>#![forbid(unsafe_code)]<br/>0 .unwrap() en production"]
    L2["2. Exclusion physique de NULL<br/>DeviceAddr(NonZeroU64)<br/>DeviceBacking::{Empty, Allocated}"]
    L3["3. Newtypes scalaires de domaine<br/>FiniteF32 / PositiveF32<br/>LogProbF32 / UnitIntervalF32"]
    L4["4. Typestate à zéro octet<br/>TypedTensor&lt;Finite&gt;<br/>TypedTensor&lt;MaskSafe&gt;<br/>TypedTensor&lt;Unverified&gt;"]
    L5["5. Verrou sans passe supplémentaire<br/>DeviceNumericStatus 4B<br/>VerifiedGrads&lt;'a&gt; affine"]

    L1 --> L2 --> L3 --> L4 --> L5
```

Chaque couche est conçue pour **zéro taxe d'exécution sur le chemin chaud** : les marqueurs fantômes occupent `0` octet, les scalaires de domaine sont des valeurs `#[repr(transparent)]` de 4 ou 8 octets, et le verrou de faute numérique est un unique `AtomicU32` de 4 octets inspecté une fois par pas d'optimiseur.

---

## 3. Couche 1 — `#![forbid(unsafe_code)]`, frontières auditées, zéro `.unwrap()` et `clippy.toml`

### 3.1 `#![forbid(unsafe_code)]` à la racine des crates et carte des frontières `unsafe` auditées

Douze crates cœur en Rust pur imposent `#![forbid(unsafe_code)]` à la racine du crate :
`synop-dtype`, `synop-opschema`, `synop-graph`, `synop-autograd`, `synop-nn`, `synop-vision`, `synop-audio`, `synop-3d`, `synop-inspect`, `synop-model`, `synop-framework` et `synop-translate`. De plus, les modules de sûreté de calcul à l'intérieur de `synop-compute` (`typed_tensor.rs`, `rng.rs`, `optim_ops.rs`, `kernels/` et `domains/`) imposent également `#![forbid(unsafe_code)]`.

`unsafe` est isolé strictement aux frontières matériel/OS/ABI auditées :

| Crate / Module frontière | Pourquoi `unsafe` existe | Invariant audité |
| :--- | :--- | :--- |
| `synop-hal::pal` | Chargement dynamique de pilotes `dlopen` / `dlsym`, requêtes mémoire OS | Pointeurs de symboles vérifiés non nuls ; gardes d'époque de fork |
| `synop-hal::cpu` | Intrinsèques AVX2+FMA+F16C explicites, slab THP Linux, `DenormalGuard` MXCSR | Sonde ISA à l'exécution avant dispatch ; tranches vérifiées aux bornes |
| `synop-hal::accel` | API C CUDA Driver/NVRTC/cuBLASLt, ROCm/HIP, Metal, Vulkan, TPU PJRT | Chaque pointeur de périphérique encapsulé dans `DeviceAddr`/`DeviceBacking` |
| `synop-ffi` | Points d'entrée `extern "C"` pour C99/C++20/C#/Java/UE5/Unity | Chaque point d'entrée encapsulé dans `ffi_guard` (`PanicFirewall`) + `NonNull` |
| `synop-node` / `src/python` | Liaisons FFI Node-API v9 (`napi-rs`) et PyO3 | Handles vérifiés ; paniques Rust converties en exceptions JS/Python |
| `synop-dist` / `synop-io` / `synop-serve` | `libnccl.so.2` runtime, E/S de checkpoints mmap, primitives de pool bas niveau | Validation des bornes + vérifications magiques/d'alignement d'en-tête avant accès |

### 3.2 Zéro `.unwrap()` en production et interdiction de `partial_cmp` dans `clippy.toml`

Les chemins de code en production n'utilisent jamais `.unwrap()` ni `.expect()` ; ils renvoient des erreurs typées (`ComputeError`, `HalError`, `NonFiniteError`, `DomainScalarError`, `InspectError`, `TranslateError`).

En outre, `clippy.toml` à la racine du dépôt interdit `core::cmp::PartialOrd::partial_cmp` sur l'ensemble du workspace :

```toml
# clippy.toml
disallowed-methods = [
    { path = "core::cmp::PartialOrd::partial_cmp", reason = "Use FiniteF32/FiniteF64::cmp or validate finiteness + f32/f64::total_cmp to prevent silent NaN ordering corruption" },
]
```

**À ÉVITER — Rejeté par Clippy (casse silencieusement le routage top-$k$ si `NaN` apparaît) :**

```rust
// FAILS clippy (`disallowed_methods`): partial_cmp returns None on NaN,
// turning unwrap_or(Ordering::Equal) into arbitrary order corruption!
scores.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
```

**RECOMMANDÉ — Compile proprement avec un ordre total sain :**

```rust
use synop_dtype::FiniteF32;

// Option A: Validate once into FiniteF32, which implements Ord + Eq + Hash soundly.
let mut finite_scores: Vec<FiniteF32> = raw
    .iter()
    .map(|&v| FiniteF32::try_new(v))
    .collect::<Result<_, _>>()?;
finite_scores.sort_by(|a, b| b.cmp(a));

// Option B: After validating finiteness with validate_slice_f32(&scores)?, use f32::total_cmp.
scores.sort_by(|a, b| b.total_cmp(a));
```

---

## 4. Couche 2 — Exclusion physique de NULL (`synop-hal`) et `PanicFirewall` FFI (`synop-ffi`)

### 4.1 `DeviceAddr(NonZeroU64)` et `DeviceBacking::{Empty, Allocated}`

Dans `synop-hal::core::types`, un pointeur de périphérique ne peut jamais valoir silencieusement `0` :

- `DeviceAddr(core::num::NonZeroU64)` : `#[repr(transparent)]`, 8 octets. `DeviceAddr::new(0)` renvoie `None` ; `checked_add(offset)` rejette le bouclage u64.
- `DeviceBacking` : Sépare structurellement les vues à zéro octet des allocations actives :
  - `DeviceBacking::Empty` — tenseur de zéro octet ; ne contient **aucun champ d'adresse du tout**.
  - `DeviceBacking::Allocated { addr: DeviceAddr, len: NonZeroUsize }` — pointeur physiquement non nul associé à une longueur en octets garantie non nulle.
- `DeviceBacking::from_raw(raw_ptr, byte_len, op)` renvoie `Ok(DeviceBacking::Empty)` lorsque `byte_len == 0`, `Ok(DeviceBacking::Allocated { .. })` lorsque les deux sont non nuls, et **`Err(HalError::NullPointer { op })`** si `byte_len > 0 && raw_ptr == 0`.

**À ÉVITER — Un pointeur brut + une longueur permet le déréférencement NULL sur un tampon non vide :**

```rust
fn launch_kernel(raw_ptr: u64, byte_len: usize) {
    // Nothing prevents raw_ptr == 0 while byte_len == 4096!
    cuda_launch_raw(raw_ptr, byte_len); // Segfault or silent driver corruption
}
```

**RECOMMANDÉ — Structurellement impossible de passer NULL à un lancement de noyau :**

```rust
use synop_hal::{DeviceBacking, HalResult};

fn prepare_kernel_arg(raw_ptr: u64, byte_len: usize) -> HalResult<()> {
    // Rejects (raw_ptr == 0, byte_len > 0) immediately with Err(HalError::NullPointer).
    let backing = DeviceBacking::from_raw(raw_ptr, byte_len, "prepare_kernel_arg")?;

    // Must explicitly handle Empty vs Allocated; require_allocated() returns (DeviceAddr, NonZeroUsize).
    let (addr, len) = backing.require_allocated("prepare_kernel_arg")?;
    let non_zero_ptr: u64 = addr.get(); // Type-guaranteed != 0
    let non_zero_len: usize = len.get();
    let _ = (non_zero_ptr, non_zero_len);
    Ok(())
}
```

### 4.2 `PanicFirewall` FFI et `ErrorSlot` TLS de 1032 octets sûr pour `dlclose`

Dérouler une panique Rust à travers `extern "C"` constitue immédiatement un comportement indéfini (UB). Pire encore, stocker une `String` allouée sur le tas dans un `thread_local!` au sein d'un `.so`/`.dll` chargé dynamiquement peut provoquer un plantage lorsque Unity, UE5 ou la JVM décharge la bibliothèque via `dlclose` / `FreeLibrary` alors que des destructeurs TLS restent enregistrés.

`synop-ffi` résout les deux problèmes dans `crates/synop-ffi/src/firewall.rs` :
1. **`ffi_guard`** : Chaque point d'entrée `extern "C"` s'exécute dans `std::panic::catch_unwind(AssertUnwindSafe(f))`, traduisant `Ok(())` en `SYNOP_OK (0)`, les erreurs typées en codes `SynopStatus` de largeur fixe (`SYNOP_ERR_NULL_POINTER = 1`, `SYNOP_ERR_INVALID_ARG = 2`, `SYNOP_ERR_NON_FINITE = 3`, `SYNOP_ERR_OUT_OF_DOMAIN = 4`, `SYNOP_ERR_COMPUTE = 5`, `SYNOP_ERR_RL = 6`) et toute panique inattendue en `SYNOP_ERR_PANIC (255)`.
2. **`ErrorSlot` TLS `Copy` (`!needs_drop`) de 1032 octets** :
   ```rust
   #[repr(C)]
   #[derive(Clone, Copy)]
   pub struct ErrorSlot {
       pub code: SynopStatus, // 4 bytes
       pub len: u32,          // 4 bytes
       pub msg: [u8; 1024],   // 1024 bytes (NUL-terminated UTF-8)
   }
   // Compile-time proof: size_of::<ErrorSlot>() == 1032 && !needs_drop::<ErrorSlot>()
   ```
   Puisque `ErrorSlot` ne fait aucune allocation sur le tas et satisfait `!needs_drop`, il ne requiert **zéro destructeur TLS** et est entièrement sûr vis-à-vis de `dlclose`/`FreeLibrary`.
3. **API de diagnostic C99** : Les appelants inspectent les erreurs sur le thread courant via `synop_last_error_code()`, `synop_last_error_utf8(&out_len)` et `synop_clear_last_error()` (encapsulés en `synop::last_error_code()` en C++20, `SynopSafety.LastErrorCode()` en C# et `SynopRuntime.lastErrorCode()` en Java 23).

---

## 5. Couche 3 — Newtypes scalaires de domaine (`synop-dtype`)

Passer des hyperparamètres `f32` bruts ouvre la porte aux divisions par zéro (`eps = 0.0`), aux températures négatives, aux taux de dropout hors plage (`p = 1.5`) et aux log-probabilités positives corrompues (`log_p = +0.2`, ce qui signifie $p > 1$).

`synop-dtype::finite` définit six newtypes `#[repr(transparent)]` sans surcoût, validés une seule fois à la construction via `try_new(...)` :

| Newtype | Taille | Invariant | Assistants / Constantes | Classe de bogues évitée |
| :--- | :---: | :--- | :--- | :--- |
| `FiniteF32` | 4B | `!is_nan() && !is_infinite()` (`-0.0` → `+0.0`) | `ZERO`, `ONE`, `checked_add/sub/mul/div`, `Ord`/`Eq`/`Hash` | `NaN`/`Inf` silencieux dans récompenses, pertes, clips ; désaccords de hachage `-0.0` |
| `FiniteF64` | 8B | `!is_nan() && !is_infinite()` (`-0.0` → `+0.0`) | `ZERO`, `ONE`, `checked_add/sub/mul/div`, `Ord`/`Eq`/`Hash` | Corruption haute précision de pertes/avantages/métriques |
| `PositiveF32` | 4B | `v.is_finite() && v > 0.0` | `EPS_1E5`, `EPS_1E8`, `ONE`, `as_finite()` | Division par zéro dans `eps` de RMSNorm/Adam, `temperature` d'échantillonnage, `max_norm` |
| `NonNegativeF32` | 4B | `v.is_finite() && v >= 0.0` | `ZERO`, `ONE`, `as_finite()` | Taux d'apprentissage, weight decay ou poids de pénalité KL négatifs |
| `UnitIntervalF32` | 4B | `0.0 <= v <= 1.0` | `ZERO`, `ONE`, `complement()` (`1.0 - v`) | `p` de dropout invalide, `beta1`/`beta2` d'Adam, `top_p`, `lambda` GAE |
| `LogProbF32` | 4B | `v.is_finite() && v <= 0.0` | `ZERO`, `as_finite()` | Log-probs positives (`p > 1`) ou `-Inf` faisant échouer les ratios d'importance GRPO/PPO/DPO |

**À ÉVITER — Les `f32` bruts laissent `eps = 0.0` ou des log-probs positives atteindre les noyaux mathématiques :**

```rust
// Nothing stops a caller from passing eps = 0.0 or log_prob = +0.5!
let bad_eps = 0.0_f32;
let bad_logp = 0.5_f32; // mathematically impossible: exp(0.5) = 1.65 > 1.0
```

**RECOMMANDÉ — Invariants de domaine appliqués à la frontière sans aucun coût d'exécution en aval :**

```rust
use synop_dtype::{DomainScalarError, LogProbF32, PositiveF32, UnitIntervalF32};

fn configure_rl_step(eps: f32, dropout: f32, token_lp: f32) -> Result<(), DomainScalarError> {
    let eps = PositiveF32::try_new(eps)?;           // rejects 0.0, -1e-5, NaN, +Inf
    let drop_p = UnitIntervalF32::try_new(dropout)?; // rejects < 0.0 or > 1.0
    let keep_p = drop_p.complement();                // guaranteed still in [0.0, 1.0]
    let logp = LogProbF32::try_new(token_lp)?;       // rejects > 0.0, -Inf, NaN

    let _ = (eps.get(), keep_p.get(), logp.get());
    Ok(())
}
```

Les six types disposent de miroirs exacts de 4B/8B en C++20 (`synop/safety.hpp`), C# (`SynOP.Safety`) et Java 23 (`rs.synop.safety.DomainScalars`).

---

## 6. Couche 4 — Typestate fantôme à zéro octet : `TypedTensor<S>` (`synop-compute`)

Une règle naïve « interdire tous les infinis partout » casserait l'attention Transformer standard, car les masques causaux ajoutent intentionnellement `-Inf` aux positions futures afin que `exp(-Inf) == 0.0` dans `softmax`.

SynOP résout cela proprement grâce à un **typestate `PhantomData` scellé de 0 octet** dans `crates/synop-compute/src/typed_tensor.rs` :

```rust
#[repr(transparent)]
pub struct TypedTensor<M: NumericState = Finite> {
    inner: DenseTensor,
    _marker: PhantomData<M>,
}
// Enforced at compile time via `const _`:
// size_of::<TypedTensor<Finite>>()     == size_of::<DenseTensor>()
// size_of::<TypedTensor<MaskSafe>>()   == size_of::<DenseTensor>()
// size_of::<TypedTensor<Unverified>>() == size_of::<DenseTensor>()
```

### 6.1 Table exacte des transitions d'états

| État source | Opération | État cible | Ce que cela prouve / effectue |
| :--- | :--- | :--- | :--- |
| `DenseTensor` | `TypedTensor::<Unverified>::from_raw(t)` | `TypedTensor<Unverified>` | Encapsule une entrée FFI/disque non validée (zéro copie) |
| `TypedTensor<Unverified>` | `.verify_finite(&ctx, op)` | `TypedTensor<Finite>` | Rejette `NaN`, `+Inf` et `-Inf` |
| `TypedTensor<Unverified>` | `.verify_mask_safe(&ctx, op)` | `TypedTensor<MaskSafe>` | Rejette `NaN` et `+Inf` ; autorise `-Inf` |
| `TypedTensor<Finite>` | `.into_mask_safe()` | `TypedTensor<MaskSafe>` | Élargissement sans coût (`Finite ⊂ MaskSafe`) |
| `TypedTensor<Finite>` + `Finite` | `add_finite(&ctx, &a, &b)` | `TypedTensor<Finite>` | Rejette le débordement vers `±Inf` |
| — | `TypedTensor::<MaskSafe>::causal_mask_f32(&ctx, seq)` | `TypedTensor<MaskSafe>` | Masque triangulaire supérieur `0.0` / `-Inf` |
| `Finite` + `MaskSafe` | `apply_additive_mask(&ctx, &scores, &mask)` | `TypedTensor<MaskSafe>` | Ajoute un masque causal/de padding ; rejette `NaN` / `+Inf` |
| `TypedTensor<MaskSafe>` | `softmax_mask_safe(&ctx, &logits)` | `TypedTensor<Finite>` | **Purifie** `-Inf -> 0.0` (même les lignes tout-`-Inf` deviennent `0.0`, jamais `NaN`) |
| `TypedTensor<MaskSafe>` | `log_softmax_mask_safe(&ctx, &logits)` | `TypedTensor<MaskSafe>` | Conserve les entrées masquées `-Inf` en `-Inf` ; rejette `NaN` / `+Inf` |

### 6.2 Visite guidée Rust : À ÉVITER (erreur de compilation) vs RECOMMANDÉ (compile proprement)

**À ÉVITER — Ne compile PAS (`MaskSafe` ou `Unverified` ne peuvent pas s'infiltrer dans `add_finite`) :**

```rust
use synop_compute::{add_finite, apply_additive_mask, ComputeContext, Finite, MaskSafe, TypedTensor};

fn broken_attention(ctx: &ComputeContext) {
    let scores = TypedTensor::<Finite>::from_f32_slice(ctx, &[2, 2], &[1.0, 2.0, 0.5, 1.5]).unwrap();
    let mask = TypedTensor::<MaskSafe>::causal_mask_f32(ctx, 2).unwrap();
    let masked: TypedTensor<MaskSafe> = apply_additive_mask(ctx, &scores, &mask).unwrap();

    // COMPILE ERROR [E0308]: expected `&TypedTensor<Finite>`, found `&TypedTensor<MaskSafe>`!
    // The compiler physically blocks `-Inf` masked logits from entering a finite residual add.
    let _leaked = add_finite(ctx, &masked, &scores);
}
```

**RECOMMANDÉ — Purifier `MaskSafe -> Finite` d'abord via `softmax_mask_safe` :**

```rust
use synop_compute::{
    add_finite, apply_additive_mask, softmax_mask_safe, ComputeContext, ComputeResult, Finite,
    MaskSafe, TypedTensor,
};

fn safe_attention(ctx: &ComputeContext) -> ComputeResult<TypedTensor<Finite>> {
    let scores = TypedTensor::<Finite>::from_f32_slice(ctx, &[2, 2], &[1.0, 2.0, 0.5, 1.5])?;
    let mask = TypedTensor::<MaskSafe>::causal_mask_f32(ctx, 2)?;
    let masked: TypedTensor<MaskSafe> = apply_additive_mask(ctx, &scores, &mask)?;

    // Purifying transition: MaskSafe -> Finite (`-Inf` becomes exact `0.0`).
    let probs: TypedTensor<Finite> = softmax_mask_safe(ctx, &masked)?;
    let residual = TypedTensor::<Finite>::zeros_f32(ctx, &[2, 2])?;

    // Compiles cleanly because `probs` is proven `Finite`!
    add_finite(ctx, &probs, &residual)
}
```

### 6.3 Visite guidée C++20 (`cpp/include/synop/tensor.hpp`, `requires` C++20)

C++20 impose exactement le même typestate avec un `static_assert(sizeof(TypedTensor<State>) == sizeof(void*))` de 8 octets et les concepts C++20 (`requires std::is_same_v<State, ...>`) :

```cpp
#include "synop/synop.hpp"

void cpp_typestate_demo() {
    const int64_t dims[2] = {2, 2};
    const float scores[4] = {1.0f, 2.0f, 0.5f, 1.5f};

    auto fin  = synop::TypedTensor<synop::FiniteState>::from_f32_finite(scores, dims);
    auto mask = synop::TypedTensor<synop::MaskSafeState>::causal_mask_f32(2);
    if (!fin || !mask) return;

    auto masked = fin.value().apply_additive_mask(mask.value()); // TypedTensor<MaskSafeState>
    if (!masked) return;

    // BAD — COMPILE ERROR: `add_finite` requires `std::is_same_v<State, FiniteState>`!
    // auto bad = masked.value().add_finite(fin.value());

    // GOOD — `softmax_mask_safe()` requires `MaskSafeState` and returns `TypedTensor<FiniteState>`.
    auto probs = masked.value().softmax_mask_safe();
    if (probs) {
        auto combined = probs.value().add_finite(fin.value()); // Compiles cleanly!
        (void)combined;
    }
}
```

C# reflète exactement cette API à la compilation via `TypedTensor<FiniteState>`, `TypedTensor<MaskSafeState>`, `TypedTensor<UnverifiedState>` et les méthodes d'extension de `TypedTensorOps` (`AddFinite`, `ApplyAdditiveMask`, `SoftmaxMaskSafe`, `LogSoftmaxMaskSafe`).

---

## 7. Couche 5 — Verrou sans blocage `DeviceNumericStatus` de 4 octets et `VerifiedGrads<'a>` affine

### 7.1 Pourquoi des noyaux de vérification NaN séparés pénalisent la bande passante

Sur un modèle de 7B–70B paramètres, lancer un noyau de réduction `is_finite` séparé après chaque opérateur double le trafic HBM et impose de fréquents arrêts de synchronisation CPU–GPU. SynOP élimine les deux grâce à un **verrou sans blocage de 4 octets** (`synop_compute::DeviceNumericStatus`, adossé à un seul `AtomicU32` sur CPU ou un drapeau `atomicOr` de 4 octets sur GPU) :

| Bits | Masque | Constante | Signification |
| :--- | :--- | :--- | :--- |
| Bit 31 | `0x8000_0000` | `FLAG_NAN` | Au moins un `NaN` a été observé depuis le dernier effacement |
| Bit 30 | `0x4000_0000` | `FLAG_POS_INF` | Au moins un `+Inf` a été observé depuis le dernier effacement |
| Bit 29 | `0x2000_0000` | `FLAG_NEG_INF` | Au moins un `-Inf` a été observé depuis le dernier effacement |
| Bits 0..=28 | `0x1FFF_FFFF` | `OP_TAG_MASK` | Premier `op_tag` / `OpCode` fautif (préservé lors des fautes suivantes) |

Les noyaux consignent les fautes par une seule écriture atomique relâchée (zéro synchronisation hôte/périphérique). À la frontière du pas d'optimiseur, `ctx.numeric_status().check_and_clear()` lit et efface atomiquement les 32 bits en une seule opération.

### 7.2 `VerifiedGrads<'a>` affine à usage unique et `Optimizer::step_verified`

Dans `crates/synop-autograd/src/optim.rs`, `VerifiedGrads<'a>` est un **jeton de capacité affine non-`Copy`, non-`Clone`** à champs privés :
- Il ne peut être construit que par `VerifiedGrads::verify(ctx, &grads)`, `VerifiedGrads::clip_and_verify(ctx, &mut grads, max_norm)` (qui calcule la norme L2 globale et la finitude en une **seule passe mémoire fusionnée**), ou `GradScaler::try_unscale_and_verify(ctx, &mut grads)`.
- Comme il emprunte `&'a [DenseTensor]`, le borrow checker de Rust interdit toute mutation des gradients entre la vérification et le pas d'optimiseur.
- `Optimizer::step_verified(&mut self, params, grads: VerifiedGrads<'_>)` **consomme `VerifiedGrads` par valeur**, rendant impossibles à compiler aussi bien les mises à jour non vérifiées que les doubles pas accidentels.

**À ÉVITER — Ne compile PAS (impossible de forger le jeton ou de faire un double pas) :**

```rust
// 1. COMPILE ERROR: private fields prevent constructing VerifiedGrads directly!
// let forged = VerifiedGrads { grads: &grads, total_norm: FiniteF32::ONE };

// 2. COMPILE ERROR [E0382]: use of moved value `verified` (prevents accidental double-step)!
let verified = VerifiedGrads::clip_and_verify(&ctx, &mut grads, PositiveF32::ONE)?;
opt.step_verified(&mut params, verified)?;
opt.step_verified(&mut params, verified)?; // <-- rejected by Rust borrow checker!
```

**RECOMMANDÉ — Pas AMP transactionnel + reprise propre sur NaN avec `GradScaler` et `synop-inspect` :**

```rust
use synop_autograd::{GradScaler, Optimizer};
use synop_compute::{ComputeContext, ComputeResult, DenseTensor};
use synop_inspect::NormChecker;

fn train_step_amp<O: Optimizer>(
    ctx: &ComputeContext,
    scaler: &mut GradScaler,
    opt: &mut O,
    params: &mut [&mut DenseTensor],
    grads: &mut [DenseTensor],
    step: usize,
) -> ComputeResult<bool> {
    // Unscales by 1/scale, checks DeviceNumericStatus + gradient finiteness.
    // On NaN/Inf: backs off `scaler.scale`, clears latch, increments `skipped_steps`, returns Ok(None).
    match scaler.try_unscale_and_verify(ctx, grads)? {
        Some(verified) => {
            // Consumes the affine VerifiedGrads token; weights only mutate when 100% proven finite.
            opt.step_verified(params, verified)?;
            Ok(true)
        }
        None => {
            // Clean recovery: weights and optimizer moments were NEVER touched.
            let checker = NormChecker::default();
            for (idx, g) in grads.iter().enumerate() {
                if let Ok(slice) = g.as_host_f32() {
                    let m = checker.compute_tensor_norms(slice, None);
                    if m.nan_count > 0 || m.pos_inf_count > 0 || m.neg_inf_count > 0 {
                        eprintln!(
                            "[step {step}] skipped update: grad[{idx}] had {} NaN, {} +Inf, {} -Inf; new loss scale={}",
                            m.nan_count, m.pos_inf_count, m.neg_inf_count, scaler.scale
                        );
                    }
                }
            }
            Ok(false)
        }
    }
}
```
(Pour les handles `synop_tensor::Tensor` de la couche 2, `synop_inspect::scan_non_finite(ctx, &tensor)` fournit également une analyse directe en lecture seule `(nan_count, inf_count)`.)

---

## 8. PRNG déterministe à clé (`PhiloxRng` + `RngDomain`)

Un RNG global mutable (`torch.manual_seed`) couple entre eux des sous-systèmes indépendants : modifier un taux de dropout ou journaliser une sonde aléatoire altère silencieusement l'initialisation des poids et le mélange des données en aval.

`synop-dtype::rng` implémente **Philox-4x32-10** basé sur compteur (`Philox4x32`, `PhiloxKey`, `PhiloxRng`) avec quatre garanties mathématiques :
1. **Séparation explicite par `RngDomain`** : Des étiquettes 64 bits distinctes repliées via 10 tours de mélange Philox (`PhiloxKey::from_seed_domain`) garantissent zéro collision de flux de clés entre sous-systèmes même avec la même graine utilisateur :
   `WEIGHT_INIT`, `DROPOUT`, `DIFFUSION_INIT`, `DIFFUSION_STEP`, `DIFFUSION_TIMESTEP`, `DLM_CORRUPT`, `DLM_SAMPLE`, `DLM_REMASK`, `TOKEN_SAMPLE`, `SPEC_VERIFY`, `DATA_SHUFFLE`, `SKETCH_LINALG` et `TELEMETRY`.
2. **Dérivation cryptographique d'enfants (`fork`)** : `rng.fork(rank_id)` ou `rng.fork(layer_idx)` dérive de manière déterministe des flux non corrélés sur n'importe quel nombre de GPU ou de threads.
3. **Zéro biais modulo** : `next_bounded_u32` / `next_bounded_u64` et `shuffle` emploient la méthode exacte de rejet par multiplication haute de Lemire.
4. **Aucun plantage `ln(0)` et pleine précision 53 bits** : `next_open01_f64()` projette strictement sur `(0.0, 1.0)` (sûr pour les gaussiennes de Box-Muller et Gumbel-Max `-ln(-ln(u))`), évitant le biais de quantification catégorielle 24 bits sur les grands vocabulaires.

```rust
use synop_dtype::{PhiloxRng, RngDomain};

let mut init_rng = PhiloxRng::from_seed(2026, RngDomain::WEIGHT_INIT);
let mut drop_rng = PhiloxRng::from_seed(2026, RngDomain::DROPOUT);

// Independent per-layer child stream: unaffected by how many draws happen in other layers.
let mut layer3_drop = drop_rng.fork(3);
let u = layer3_drop.next_open01_f64(); // strictly in (0.0, 1.0)
let mut indices = [0usize, 1, 2, 3, 4];
init_rng.shuffle(&mut indices);       // unbiased Fisher-Yates shuffle
let _ = (u, indices);
```

Lorsque `synop-translate` ingère un modèle PyTorch contenant des appels `torch.randn(...)` à état implicite, `DialectVerifier` (mode canonique) comme `SourceRewriter` (mode de réécriture hybride) élèvent automatiquement ces appels en flux explicites à clé `PhiloxRng` / `jax.random.split`.

---

## 9. Aide-mémoire des invariants de sûreté

| Couche | Mécanisme | Application | Surcoût chemin chaud | Crate principal |
| :--- | :--- | :--- | :--- | :--- |
| **L1** | `#![forbid(unsafe_code)]`, zéro `.unwrap()`, interdiction `partial_cmp` dans `clippy.toml` | À la compilation | `0` | Les 12 crates cœur Rust pur |
| **L2** | `DeviceAddr(NonZeroU64)` + `DeviceBacking::{Empty, Allocated}` | À la compilation + frontière | `0` octet supplémentaire (niche `NonZero`) | `synop-hal` |
| **L2 (FFI)** | `PanicFirewall` (`ffi_guard`) + `ErrorSlot` TLS `Copy` 1032B | Frontière runtime | 1 effacement de cellule TLS par appel FFI | `synop-ffi` |
| **L3** | `FiniteF32`, `FiniteF64`, `PositiveF32`, `NonNegativeF32`, `UnitIntervalF32`, `LogProbF32` | Construction + compilation | `0` (`#[repr(transparent)]`, 4B/8B) | `synop-dtype` |
| **L4** | `TypedTensor<Unverified \| Finite \| MaskSafe>` (`PhantomData`) | Compilation + entrée | `0` octet (`size_of == DenseTensor`) | `synop-compute`, `cpp`, `csharp`, `jvm` |
| **L5** | `DeviceNumericStatus` 4B + `VerifiedGrads<'a>` affine + `step_verified` | Passe fusionnée unique + compilation | `0` passe mémoire supplémentaire | `synop-compute`, `synop-autograd` |
| **PRNG** | `PhiloxRng` + `RngDomain` + `fork()` + rejet de Lemire | Construction + clé explicite | Cache de bloc 4 mots (4× moins de tours) | `synop-dtype` |

---

## 10. FAQ et dépannage

- **`TypedTensor<S>` ajoute-t-il un surcoût mémoire ou temps d'exécution ?**
  Non. `TypedTensor<S>` est `#[repr(transparent)]` avec un marqueur `PhantomData<S>` de 0 octet (des assertions `const _` prouvent une taille identique à `DenseTensor` en Rust, et `static_assert(sizeof == sizeof(void*))` prouve 8 octets en C++20). La validation ne s'exécute qu'aux entrées externes ou aux frontières de changement d'état.
- **Pourquoi `softmax_mask_safe` réussit-il sur une ligne tout-`-Inf` au lieu de renvoyer `NaN` ?**
  Dans les lots à longueur variable avec padding, une ligne requête entièrement remplie de padding peut voir chaque clé masquée à `-Inf`. Le calcul standard `exp(x - max)` évalue `exp(-Inf - (-Inf)) = exp(NaN) = NaN`. `softmax_mask_safe` projette explicitement les lignes tout-`-Inf` sur des probabilités exactes `0.0` afin que l'invariant `TypedTensor<Finite>` retourné reste toujours vérifié.
- **Clippy a rejeté mon appel `.partial_cmp()` — que dois-je écrire à la place ?**
  Validez d'abord la finitude (`FiniteF32::try_new` ou `validate_slice_f32`), puis utilisez `FiniteF32::cmp` ou `f32::total_cmp` / `f64::total_cmp`.
- **Comment diagnostiquer `SYNOP_ERR_NON_FINITE` (code `3`) depuis C++20, C# ou Java ?**
  Inspectez le message de diagnostic local au thread (`err.message` dans `synop::Expected` / `SynopResult` / `synop_last_error_utf8`) et interrogez `numeric_status_snapshot()` (`has_nan`, `has_pos_inf`, `has_neg_inf`, `first_op_tag`) avant d'effacer avec `numeric_status_clear()`.
- **Quand utiliser `VerifiedGrads::clip_and_verify` par rapport à `GradScaler::try_unscale_and_verify` ?**
  Utilisez `VerifiedGrads::clip_and_verify` pour l'entraînement FP32/BF16 lorsque vous souhaitez un écrêtage L2 de gradients et une vérification de finitude fusionnés en une seule passe. Utilisez `GradScaler::try_unscale_and_verify` pour l'entraînement AMP FP16 afin que la mise à l'échelle inverse dynamique de la perte, la détection de débordement, le recul automatique et le saut de pas se produisent atomiquement avant d'emprunter `&mut params`.
