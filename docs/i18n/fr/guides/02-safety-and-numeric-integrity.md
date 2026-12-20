# 02 — Architecture de sûreté & d'intégrité numérique

:::tldr
- **Objectif** | Éliminer les pointeurs GPU NULL, la propagation silencieuse de NaN/Inf, la corruption des moments d'optimiseur et la dérive globale de PRNG sur les 6 langages.
- **Ordre** | Pipeline en 5 couches -> Typestate & séquence d'étape -> Comparaisons non sûr vs SynOP -> PanicFirewall FFI & PhiloxRng -> Référence approfondie.
- **Garantie** | Zéro taxe runtime sur le chemin critique : typestates fantômes de `0` octet, scalaires `#[repr(transparent)]` de 4 o/8 o et un unique verrou de faute `AtomicU32` de 4 o.
:::

---

## 1. Le pipeline de défense en 5 couches

SynOP intercepte les fautes numériques et mémoire dès la compilation ou la frontière d'entrée grâce à cinq couches empilées complétées par un PRNG déterministe à clé.

```mermaid
flowchart TD
    L1["1. Frontière de crate<br/>#![forbid(unsafe_code)] · clippy.toml"]:::copper
    L2["2. NULL physique & FFI<br/>DeviceBacking · PanicFirewall 1032 o"]:::teal
    L3["3. Newtypes scalaires de domaine<br/>FiniteF32 · PositiveF32 · LogProbF32"]:::teal
    L4["4. Typestate 0 octet<br/>TypedTensor&lt;Unverified · MaskSafe · Finite&gt;"]:::teal
    L5["5. Verrou de faute & jeton affine<br/>DeviceNumericStatus 4 o · VerifiedGrads&lt;'a&gt;"]:::copper

    L1 --> L2 --> L3 --> L4 --> L5
```

| Mode de panne en production | Cause racine dans les frameworks classiques | Couche de défense SynOP | Crate(s) principal(aux) |
| :--- | :--- | :--- | :--- |
| **Déréférencement NULL / 0 octet** | Un OOM ou une vue vide (`[0, 768]`) passe `0x0` aux noyaux C/CUDA | **L2** : `DeviceAddr(NonZeroU64)` + `DeviceBacking::{Empty, Allocated}` | `synop-hal` |
| **Fuite `-Inf` causale / NaN tout-`-Inf`** | Des logits masqués entrent dans une couche linéaire ou `exp(-Inf)/0 = NaN` | **L4** : `TypedTensor<MaskSafe>` purifié via `softmax_mask_safe` -> `Finite` | `synop-compute`, `cpp`, `csharp`, `jvm` |
| **Moments d'optimiseur empoisonnés** | Un `optimizer.step()` non vérifié verrouille `(m, v)` d'AdamW sur `NaN` | **L5** : `DeviceNumericStatus` 4 o + `VerifiedGrads<'a>` affine + `GradScaler` | `synop-compute`, `synop-autograd` |
| **Dérive du RNG global mutable** | `torch.manual_seed` couple dropout, journalisation et partitionnement de rang | **PRNG** : `PhiloxRng` + 13 tags `RngDomain` + `fork()` cryptographique | `synop-dtype`, `synop-translate` |
| **Tri NaN silencieux & paniques `.unwrap()`** | `partial_cmp` renvoie `None` sur `NaN`, corrompant le routage top-$k$ | **L1** : `#![forbid(unsafe_code)]`, zéro `.unwrap()`, ban `partial_cmp` dans `clippy.toml` | 12 crates centraux + `clippy.toml` |

---

## 2. Typestate à la compilation & ordre d'exécution

### Transitions typestate (`TypedTensor<S>`)

`TypedTensor<S>` (`crates/synop-compute/src/typed_tensor.rs`) est `#[repr(transparent)]` sur `DenseTensor` avec un marqueur `PhantomData<S>` de `0` octet (`size_of::<TypedTensor<S>>() == size_of::<DenseTensor>()` en Rust ; `8` octets en C++20).

```mermaid
stateDiagram-v2
    direction LR
    state "TypedTensor&lt;Unverified&gt;<br/>Entrée brute FFI / disque" as Unverified
    state "TypedTensor&lt;MaskSafe&gt;<br/>-Inf autorisé ; sans NaN/+Inf" as MaskSafe
    state "NonFiniteError<br/>NaN ou Inf rejeté" as NonFiniteError
    state "TypedTensor&lt;Finite&gt;<br/>Valeurs 100% finies" as Finite

    [*] --> Unverified : from_raw()
    Unverified --> MaskSafe : verify_mask_safe()
    Unverified --> NonFiniteError : NaN / Inf
    Unverified --> Finite : verify_finite()
    MaskSafe --> Finite : softmax_mask_safe()
```

### Ordre d'exécution d'une étape d'entraînement

Les noyaux consignent les fautes numériques via une seule écriture atomique relâchée de 4 octets (`DeviceNumericStatus`) sans synchronisation hôte par opérateur. `VerifiedGrads<'a>` lit et réinitialise le verrou une seule fois à la frontière de l'optimiseur avant toute mutation des poids.

```mermaid
sequenceDiagram
    autonumber
    participant Host as Hôte
    participant Kern as Autograd / Noyau
    participant Latch as DeviceNumericStatus (4 o)
    participant Grads as VerifiedGrads&lt;'a&gt;
    participant Opt as Optimiseur

    Host->>Kern: passes forward &amp; backward
    Kern->>Latch: atomicOr(flags | op_tag) si NaN/Inf
    Host->>Grads: clip_and_verify() / try_unscale_and_verify()
    Grads->>Latch: check_and_clear() (swap atomique)
    Latch-->>Grads: propre (0) ou masque de faute + 1er op_tag
    Note over Grads,Opt: En cas de faute : GradScaler réduit l'échelle, vide le verrou, renvoie None (poids intacts)
    Grads->>Opt: step_verified(params, verified) [consomme le jeton]
    Opt-->>Host: poids mis à jour avec gradients prouvés finis
```

### Cycle de vie de sûreté en cinq étapes

:::steps
#### 1. Appliquer les frontières de crate et l'ordre total

Douze crates pure-Rust (`synop-dtype`, `synop-opschema`, `synop-graph`, `synop-autograd`, `synop-nn`, `synop-vision`, `synop-audio`, `synop-3d`, `synop-inspect`, `synop-model`, `synop-framework`, `synop-translate`) ainsi que les modules de sûreté de `synop-compute` (`typed_tensor.rs`, `rng.rs`, `optim_ops.rs`, `kernels/`, `domains/`) imposent `#![forbid(unsafe_code)]`. Le code de production renvoie des erreurs typées (`ComputeError`, `HalError`, `NonFiniteError`, `DomainScalarError`, `InspectError`, `TranslateError`) sans aucun `.unwrap()`, et `clippy.toml` interdit `core::cmp::PartialOrd::partial_cmp`.

#### 2. Envelopper la mémoire matériel dans `DeviceBacking`

`synop-hal::core::types` définit `DeviceAddr(NonZeroU64)` sur 8 octets (avec `checked_add` protégé contre le dépassement) et `DeviceBacking::{Empty, Allocated { addr: DeviceAddr, len: NonZeroUsize }}`. `DeviceBacking::from_raw(raw_ptr, byte_len, op)` distingue les vues vides (`byte_len == 0`) des allocations actives et rejette `byte_len > 0 && raw_ptr == 0` avec `Err(HalError::NullPointer { op })`.

#### 3. Valider les hyperparamètres en scalaires de domaine

Construisez les scalaires `#[repr(transparent)]` une seule fois à la frontière d'API via `try_new(...)` ; C++20 (`synop/safety.hpp`), C# (`SynOP.Safety`) et Java 23 (`rs.synop.safety.DomainScalars`) exposent des layouts 4 o/8 o identiques.

```rust
use synop_dtype::{DomainScalarError, LogProbF32, PositiveF32, UnitIntervalF32};

fn configure_rl_step(eps: f32, dropout: f32, token_lp: f32) -> Result<(), DomainScalarError> {
    let eps = PositiveF32::try_new(eps)?;            // rejects <= 0.0, NaN, +Inf
    let drop_p = UnitIntervalF32::try_new(dropout)?; // rejects < 0.0 or > 1.0
    let keep_p = drop_p.complement();                // guaranteed in [0.0, 1.0]
    let logp = LogProbF32::try_new(token_lp)?;       // rejects > 0.0, -Inf, NaN
    let _ = (eps.get(), keep_p.get(), logp.get());
    Ok(())
}
```

#### 4. Propager les transitions d'état `TypedTensor<S>`

Chaque transition est vérifiée à la compilation en Rust, en C++20 (`requires std::is_same_v<State, ...>`) et en C# (méthodes d'extension `TypedTensorOps`).

| État source | Opération | État cible | Garantie |
| :--- | :--- | :--- | :--- |
| `DenseTensor` | `TypedTensor::<Unverified>::from_raw(t)` | `Unverified` | Enveloppe d'entrée zéro-copie |
| `Unverified` | `.verify_finite(&ctx, op)` | `Finite` | Rejette `NaN`, `+Inf`, `-Inf` |
| `Unverified` | `.verify_mask_safe(&ctx, op)` | `MaskSafe` | Rejette `NaN`, `+Inf` ; autorise `-Inf` |
| `Finite` | `.into_mask_safe()` | `MaskSafe` | Élargissement gratuit (`Finite ⊂ MaskSafe`) |
| `Finite` + `Finite` | `add_finite(&ctx, &a, &b)` | `Finite` | Rejette le débordement vers `±Inf` |
| — | `TypedTensor::<MaskSafe>::causal_mask_f32(&ctx, seq)` | `MaskSafe` | Masque triangulaire supérieur `0.0` / `-Inf` |
| `Finite` + `MaskSafe` | `apply_additive_mask(&ctx, &scores, &mask)` | `MaskSafe` | Rejette `NaN` / `+Inf` |
| `MaskSafe` | `softmax_mask_safe(&ctx, &logits)` | `Finite` | Purifie `-Inf -> 0.0` (lignes tout-`-Inf` -> `0.0`, jamais `NaN`) |
| `MaskSafe` | `log_softmax_mask_safe(&ctx, &logits)` | `MaskSafe` | Préserve `-Inf` ; rejette `NaN` / `+Inf` |

#### 5. Valider les mises à jour via `DeviceNumericStatus` & `VerifiedGrads<'a>`

`DeviceNumericStatus` compacte les drapeaux de faute dans un `AtomicU32` de 4 octets (ou `atomicOr` GPU) : bit 31 (`0x8000_0000`, `FLAG_NAN`), bit 30 (`0x4000_0000`, `FLAG_POS_INF`), bit 29 (`0x2000_0000`, `FLAG_NEG_INF`) et bits 0..=28 (`0x1FFF_FFFF`, `OP_TAG_MASK` conservant le premier `OpCode` fautif). Construisez le jeton affine (non-`Copy`, non-`Clone`) via `VerifiedGrads::verify`, `VerifiedGrads::clip_and_verify` (une passe fusionnée norme L2 + finitude) ou `GradScaler::try_unscale_and_verify` (AMP).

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
    // Unscales by 1/scale and checks DeviceNumericStatus + gradient finiteness.
    match scaler.try_unscale_and_verify(ctx, grads)? {
        Some(verified) => {
            opt.step_verified(params, verified)?; // Consumes affine token; weights mutate only when finite
            Ok(true)
        }
        None => {
            // Weights and optimizer moments were never touched; diagnose offending tensors.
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

Pour les poignées `synop_tensor::Tensor` de couche 2, `synop_inspect::scan_non_finite(ctx, &tensor)` fournit un balayage en lecture seule `(nan_count, inf_count)`.
:::

---

## 3. Motifs non sûrs vs garanties SynOP

### 1. Ordre de tri & interdiction `partial_cmp` dans `clippy.toml`

:::compare
@col bad `partial_cmp` silencieux sur NaN (bloqué par Clippy)
```rust
// FAILS clippy (`disallowed_methods`):
// partial_cmp returns None on NaN, turning
// unwrap_or(Ordering::Equal) into top-k corruption.
scores.sort_by(|a, b| {
    b.partial_cmp(a)
        .unwrap_or(std::cmp::Ordering::Equal)
});
```

@col good Ordre total via `FiniteF32` ou `total_cmp`
```rust
use synop_dtype::FiniteF32;

// Option A: Validate once into Ord + Eq + Hash FiniteF32.
let mut finite: Vec<FiniteF32> = raw
    .iter()
    .map(|&v| FiniteF32::try_new(v))
    .collect::<Result<_, _>>()?;
finite.sort_by(|a, b| b.cmp(a));

// Option B: After validate_slice_f32(&scores)?, sort totally.
scores.sort_by(|a, b| b.total_cmp(a));
```
:::

### 2. Pointeurs matériel bruts vs `DeviceBacking`

:::compare
@col bad Pointeur `u64` + longueur non vérifiés
```rust
fn launch_kernel(raw_ptr: u64, byte_len: usize) {
    // Nothing prevents raw_ptr == 0 with byte_len == 4096.
    // Dereferences NULL inside GPU/C kernel.
    cuda_launch_raw(raw_ptr, byte_len);
}
```

@col good `DeviceBacking::from_raw` + `NonZeroU64`
```rust
use synop_hal::{DeviceBacking, HalResult};

fn prepare_kernel_arg(raw_ptr: u64, byte_len: usize) -> HalResult<()> {
    // Rejects (0, >0) immediately with HalError::NullPointer.
    let backing = DeviceBacking::from_raw(raw_ptr, byte_len, "prepare_kernel_arg")?;
    let (addr, len) = backing.require_allocated("prepare_kernel_arg")?;
    let (_non_zero_ptr, _non_zero_len) = (addr.get(), len.get());
    Ok(())
}
```
:::

### 3. Mises à jour non vérifiées & masques fuyants vs Typestate + jeton affine

:::compare
@col bad `MaskSafe` fuyant ou double pas d'optimiseur
```rust
// 1. COMPILE ERROR [E0308]: MaskSafe cannot enter add_finite!
let masked = apply_additive_mask(&ctx, &scores, &mask)?;
let _leaked = add_finite(&ctx, &masked, &scores);

// 2. COMPILE ERROR: private fields block forging VerifiedGrads;
//    [E0382] blocks double-stepping after move!
let verified = VerifiedGrads::clip_and_verify(&ctx, &mut grads, PositiveF32::ONE)?;
opt.step_verified(&mut params, verified)?;
opt.step_verified(&mut params, verified)?; // rejected!
```

@col good `softmax_mask_safe` purifiant + `step_verified` à usage unique
```rust
// 1. Purify MaskSafe -> Finite (`-Inf` becomes exact `0.0`).
let masked: TypedTensor<MaskSafe> = apply_additive_mask(&ctx, &scores, &mask)?;
let probs: TypedTensor<Finite> = softmax_mask_safe(&ctx, &masked)?;
let residual = TypedTensor::<Finite>::zeros_f32(&ctx, &[2, 2])?;
let _out: TypedTensor<Finite> = add_finite(&ctx, &probs, &residual)?;

// 2. Borrow-checked, single-use affine optimizer update.
let verified = VerifiedGrads::clip_and_verify(&ctx, &mut grads, PositiveF32::ONE)?;
opt.step_verified(&mut params, verified)?;
```
:::

:::details Équivalent C++20 (`cpp/include/synop/tensor.hpp`, concepts `requires`)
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

    // COMPILE ERROR: `add_finite` requires `std::is_same_v<State, FiniteState>`
    // auto bad = masked.value().add_finite(fin.value());

    // Compiles: `softmax_mask_safe()` requires `MaskSafeState` -> returns `TypedTensor<FiniteState>`
    auto probs = masked.value().softmax_mask_safe();
    if (probs) {
        auto combined = probs.value().add_finite(fin.value());
        (void)combined;
    }
}
```
:::

---

## 4. PanicFirewall FFI & déterminisme par clé

Dérouler une panique Rust à travers `extern "C"` constitue un comportement indéfini (UB), et les chaînes TLS allouées sur le tas plantent lorsque Unity, UE5 ou la JVM appellent `dlclose`/`FreeLibrary`. Par ailleurs, un RNG global mutable casse la reproductibilité bit à bit entre workers.

:::cards
@card [PARE-FEU] `ffi_guard` (`synop-ffi`)
Enveloppe chaque point d'entrée `extern "C"` dans `catch_unwind(AssertUnwindSafe(f))`, convertissant les erreurs typées en `SynopStatus` (`0..6`) et toute panique inattendue en `SYNOP_ERR_PANIC (255)`.

@card [TLS] `ErrorSlot` 1032 o `!needs_drop`
Tampon fixe `#[repr(C)]` `Copy` sans allocation tas ni destructeur TLS, consulté via `synop_last_error_code()`, `synop_last_error_utf8(&out_len)` et `synop_clear_last_error()`.

@card [PRNG] Philox-4x32-10 + `RngDomain`
13 domaines explicites 64 bits (`PhiloxKey::from_seed_domain`), `fork(id)` cryptographique, rejet de Lemire (`next_bounded_u32/u64`, `shuffle`) et `next_open01_f64()` 53 bits dans `(0.0, 1.0)`.

@card [TRANSLATE] Remontée automatique du RNG
`synop-translate` (`DialectVerifier` et `SourceRewriter`) transforme automatiquement les appels à état `torch.randn(...)` en flux à clé `PhiloxRng` / `jax.random.split`.
:::

:::compare
@col a `ErrorSlot` TLS de 1032 octets sûr sous `dlclose` (`crates/synop-ffi/src/firewall.rs`)
```rust
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ErrorSlot {
    pub code: SynopStatus, // 4 bytes
    pub len: u32,          // 4 bytes
    pub msg: [u8; 1024],   // 1024 bytes (NUL-terminated UTF-8)
}
// Compile-time proof:
// size_of::<ErrorSlot>() == 1032 && !needs_drop::<ErrorSlot>()
```

@col b `PhiloxRng` séparé par domaine & `fork` enfant (`synop-dtype::rng`)
```rust
use synop_dtype::{PhiloxRng, RngDomain};

let mut init_rng = PhiloxRng::from_seed(2026, RngDomain::WEIGHT_INIT);
let mut drop_rng = PhiloxRng::from_seed(2026, RngDomain::DROPOUT);

// Independent per-layer stream: unaffected by draws in other layers.
let mut layer3_drop = drop_rng.fork(3);
let u = layer3_drop.next_open01_f64(); // strictly in (0.0, 1.0)
let mut indices = [0usize, 1, 2, 3, 4];
init_rng.shuffle(&mut indices);       // unbiased Lemire Fisher-Yates
```
:::

---

## 5. Référence approfondie

:::details Frontières unsafe auditées & matrice des invariants de sûreté
### Frontières `unsafe` auditées

| Crate / module frontière | Raison de l'`unsafe` | Invariant audité |
| :--- | :--- | :--- |
| `synop-hal::pal` | Chargement dynamique de pilotes `dlopen` / `dlsym`, requêtes mémoire OS | Pointeurs de symboles vérifiés non nuls ; gardes d'époque `fork` |
| `synop-hal::cpu` | Intrinsèques explicites AVX2+FMA+F16C, slab THP Linux, `DenormalGuard` MXCSR | Sonde ISA au runtime avant dispatch ; tranches bornées |
| `synop-hal::accel` | API C CUDA Driver/NVRTC/cuBLASLt, ROCm/HIP, Metal, Vulkan, TPU PJRT | Chaque pointeur matériel encapsulé dans `DeviceAddr`/`DeviceBacking` |
| `synop-ffi` | Points d'entrée `extern "C"` pour C99/C++20/C#/Java/UE5/Unity | Chaque point d'entrée protégé par `ffi_guard` (`PanicFirewall`) + `NonNull` |
| `synop-node` / `src/python` | Bindings FFI Node-API v9 (`napi-rs`) et PyO3 | Poignées vérifiées ; paniques Rust converties en exceptions JS/Python |
| `synop-dist` / `synop-io` / `synop-serve` | `libnccl.so.2` au runtime, I/O checkpoint mmap, primitives de pool bas niveau | Validation des bornes + vérification magic/alignement d'en-tête avant accès |

### Synthèse des invariants de sûreté

| Couche | Mécanisme | Application | Surcoût chemin critique | Crate principal |
| :--- | :--- | :--- | :--- | :--- |
| **L1** | `#![forbid(unsafe_code)]`, zéro `.unwrap()`, ban `partial_cmp` dans `clippy.toml` | Compilation | `0` | 12 crates pure-Rust |
| **L2** | `DeviceAddr(NonZeroU64)` + `DeviceBacking::{Empty, Allocated}` | Compilation + frontière | `0` octet supplémentaire (niche `NonZero`) | `synop-hal` |
| **L2 (FFI)** | `PanicFirewall` (`ffi_guard`) + `ErrorSlot` TLS `Copy` de 1032 o | Frontière runtime | 1 RAZ de cellule TLS par appel FFI | `synop-ffi` |
| **L3** | `FiniteF32`, `FiniteF64`, `PositiveF32`, `NonNegativeF32`, `UnitIntervalF32`, `LogProbF32` | Construction + compilation | `0` (`#[repr(transparent)]`, 4 o/8 o) | `synop-dtype` |
| **L4** | `TypedTensor<Unverified / MaskSafe / Finite>` (`PhantomData`) | Compilation + entrée | `0` octet (`size_of == DenseTensor`) | `synop-compute`, `cpp`, `csharp`, `jvm` |
| **L5** | `DeviceNumericStatus` 4 o + `VerifiedGrads<'a>` affine + `step_verified` | Passe fusionnée unique + compilation | `0` passe mémoire supplémentaire | `synop-compute`, `synop-autograd` |
| **PRNG** | `PhiloxRng` + `RngDomain` + `fork()` + rejet de Lemire | Construction + clé explicite | Cache bloc 4 mots (4x moins de rondes) | `synop-dtype` |
:::

:::details Newtypes scalaires de domaine, codes C99 & règles limites
### Newtypes scalaires de domaine (`synop-dtype::finite`)

| Newtype | Taille | Invariant | Helpers / Constantes | Classe de bug prévenue |
| :--- | :---: | :--- | :--- | :--- |
| `FiniteF32` | 4 o | `!is_nan() && !is_infinite()` (`-0.0` -> `+0.0`) | `ZERO`, `ONE`, `checked_add/sub/mul/div`, `Ord`/`Eq`/`Hash` | `NaN`/`Inf` silencieux dans récompenses, pertes, clips ; collisions de hachage `-0.0` |
| `FiniteF64` | 8 o | `!is_nan() && !is_infinite()` (`-0.0` -> `+0.0`) | `ZERO`, `ONE`, `checked_add/sub/mul/div`, `Ord`/`Eq`/`Hash` | Corruption haute précision des pertes/avantages/métriques |
| `PositiveF32` | 4 o | `v.is_finite() && v > 0.0` | `EPS_1E5`, `EPS_1E8`, `ONE`, `as_finite()` | Division par zéro dans `eps` RMSNorm/Adam, `temperature`, `max_norm` |
| `NonNegativeF32` | 4 o | `v.is_finite() && v >= 0.0` | `ZERO`, `ONE`, `as_finite()` | Taux d'apprentissage, décroissance de poids ou pénalité KL négatifs |
| `UnitIntervalF32` | 4 o | `0.0 <= v <= 1.0` | `ZERO`, `ONE`, `complement()` (`1.0 - v`) | `p` dropout, `beta1`/`beta2` Adam, `top_p`, `lambda` GAE invalides |
| `LogProbF32` | 4 o | `v.is_finite() && v <= 0.0` | `ZERO`, `as_finite()` | Log-probs positives ($p > 1$) ou `-Inf` cassant les ratios GRPO/PPO/DPO |

### Codes C99 `SynopStatus` & tags `RngDomain`

| Constante | Code | Wrappers de diagnostic |
| :--- | :---: | :--- |
| `SYNOP_OK` | `0` | Succès |
| `SYNOP_ERR_NULL_POINTER` | `1` | C99 : `synop_last_error_code()` / `synop_last_error_utf8(&out_len)` / `synop_clear_last_error()` |
| `SYNOP_ERR_INVALID_ARG` | `2` | C++20 : `synop::last_error_code()`, `err.message` dans `synop::Expected<T>` |
| `SYNOP_ERR_NON_FINITE` | `3` | Interroger `numeric_status_snapshot()` (`has_nan`, `has_pos_inf`, `has_neg_inf`, `first_op_tag`) puis `numeric_status_clear()` |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4` | C# : `SynopSafety.LastErrorCode()`, `SynopResult` |
| `SYNOP_ERR_COMPUTE` | `5` | Java 23 : `SynopRuntime.lastErrorCode()` |
| `SYNOP_ERR_RL` | `6` | Erreur du pont d'entraîneur RL |
| `SYNOP_ERR_PANIC` | `255` | Panique Rust interceptée par `ffi_guard` |

Les 13 tags `RngDomain` : `WEIGHT_INIT`, `DROPOUT`, `DIFFUSION_INIT`, `DIFFUSION_STEP`, `DIFFUSION_TIMESTEP`, `DLM_CORRUPT`, `DLM_SAMPLE`, `DLM_REMASK`, `TOKEN_SAMPLE`, `SPEC_VERIFY`, `DATA_SHUFFLE`, `SKETCH_LINALG`, `TELEMETRY`.

### Cas limites clés

- **Lignes entièrement à `-Inf` dans `softmax_mask_safe`** : Un `exp(x - max)` classique calcule `exp(-Inf - (-Inf)) = NaN` sur une ligne de requête totalement paddée. `softmax_mask_safe` projette ces lignes sur exactement `0.0`, préservant `TypedTensor<Finite>`.
- **`clip_and_verify` vs `GradScaler::try_unscale_and_verify`** : Utilisez `VerifiedGrads::clip_and_verify` en FP32/BF16 pour fusionner écrêtage L2 et vérification en une seule passe ; utilisez `GradScaler::try_unscale_and_verify` en AMP FP16 pour la dénormalisation dynamique, le repli en cas d'overflow et le saut atomique d'étape.
:::

:::details Commandes de vérification
```bash
# 1. Core safety layers: Domain scalars, DeviceBacking, TypedTensor<S>, DeviceNumericStatus, VerifiedGrads
CUDA_VISIBLE_DEVICES= cargo test -p synop-dtype -p synop-hal -p synop-compute -p synop-autograd

# 2. Enforce workspace clippy.toml ban on partial_cmp
CUDA_VISIBLE_DEVICES= cargo clippy -p synop-dtype -p synop-compute -p synop-autograd -- -D warnings

# 3. FFI PanicFirewall, C++20 (-fno-exceptions -fno-rtti) TypedTensor, C#, and Java 23 parity
CUDA_VISIBLE_DEVICES= cargo test -p synop-ffi
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi && cmake -S cpp -B cpp/build && cmake --build cpp/build -j && ctest --test-dir cpp/build --output-on-failure
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln
CUDA_VISIBLE_DEVICES= GRADLE_OPTS="-Xmx2g -Dorg.gradle.daemon=false" gradle -p jvm check
```
:::
