# Que sont les typestates à la compilation et la sûreté numérique ?

:::tldr
- **Objectif** | Comprendre comment des typestates Rust de zéro octet, un verrou atomique de 4 octets et des jetons de gradient affines bloquent la corruption silencieuse par `NaN`/`Inf`.
- **États** | `Unverified` -> `MaskSafe` (`-Inf` autorisé) -> `Finite` (ni `NaN`, ni `±Inf`) -> `VerifiedGrads<'a>`
- **Coût** | Surcoût mémoire à l'exécution de `0 B` pour `PhantomData<M>` ; verrou unique `AtomicU32` sans blocage entre les frontières de pas.
:::

---

## 1. Qu'est-ce qu'un typestate Rust ?

Un **typestate** encode directement l'invariant d'exécution d'une valeur dans son paramètre de type à la compilation. Dans `synop-compute`, `TypedTensor<M>` enveloppe `DenseTensor` aux côtés de `PhantomData<M>` avec `#[repr(transparent)]`.

Une assertion `const` à la compilation prouve `size_of::<TypedTensor<M>>() == size_of::<DenseTensor>()` pour les trois états. Le système de types rejette les appels invalides à la compilation sans allouer le moindre octet supplémentaire.

:::cards
@card [STATE] `Unverified` (Entrée)
Enveloppe les tenseurs bruts provenant de la FFI, des checkpoints disque ou d'appelants externes via `TypedTensor::from_raw`. Ne peut pas entrer dans les kernels exigeant des valeurs finies avant promotion.

@card [STATE] `MaskSafe` (Sans `NaN` / `+Inf`)
Rejette `NaN` et `+Inf`, tout en autorisant `-Inf` pour les masques d'attention causaux et de padding. Construit directement avec `causal_mask_f32` ou `verify_mask_safe`.

@card [STATE] `Finite` (Strictement fini)
Prouvé exempt de `NaN`, `+Inf` et `-Inf` pour les poids, activations, pertes et tenseurs RL. S'élargit en `MaskSafe` à coût nul via `into_mask_safe`.

@card [LATCH] `DeviceNumericStatus` (`4 B`)
Un unique `AtomicU32` suivant `FLAG_NAN` (bit 31), `FLAG_POS_INF` (bit 30), `FLAG_NEG_INF` (bit 29) et le premier `op_tag` (bits 0..=28). Évite les blocages hôte/périphérique par kernel.
:::

```mermaid
stateDiagram-v2
    [*] --> Unverified: from_raw(DenseTensor)
    Unverified --> Finite: verify_finite() [rejette NaN, +Inf, -Inf]
    Unverified --> MaskSafe: verify_mask_safe() [rejette NaN, +Inf]
    Finite --> MaskSafe: into_mask_safe() [élargissement à coût nul]
    Finite --> Finite: add_finite() [vérification débordement]
    MaskSafe --> MaskSafe: apply_additive_mask() / log_softmax_mask_safe()
    MaskSafe --> Finite: softmax_mask_safe() [purifie les lignes -Inf]
```

---

## 2. Pourquoi les `f32` et `void*` bruts provoquent une corruption ML silencieuse

Dans les API tensorielles standard, un masque causal contenant `-Inf`, un tenseur de poids valide et un gradient `NaN` corrompu partagent tous le même type à l'exécution. Une seule vérification oubliée propage `NaN` dans les tampons de momentum de l'optimiseur et gâche des heures d'entraînement.

Vérifier chaque tenseur via une synchronisation hôte bloquante après chaque opération détruit le débit. SynOP sépare les contrats à la compilation de la vérification à l'exécution afin que les contrôles n'aient lieu qu'aux frontières de confiance et lors des validations de pas.

:::compare
@col bad API tensorielles brutes `f32` / non typées
- Les poids, les masques contenant `-Inf` et les tampons FFI non validés partagent un seul type.
- Une vérification de masque ou de NaN oubliée échoue silencieusement jusqu'à ce que la perte affiche `nan` des milliers de pas plus tard.
- `step(params, grads)` de l'optimiseur accepte des gradients empoisonnés sans résistance du compilateur.
- Appeler `cudaDeviceSynchronize()` à chaque opération pour inspecter les valeurs bloque les pipelines GPU.

@col good Typestates SynOP + `DeviceNumericStatus` + `VerifiedGrads`
- Le trait scellé `NumericState` empêche les tenseurs `Unverified` d'entrer dans `add_finite` à la compilation.
- `softmax_mask_safe` consomme `MaskSafe` (y compris des lignes entièrement à `-Inf`) et produit des probabilités `Finite` prouvées.
- Les kernels critiques enregistrent les fautes dans un verrou `AtomicU32` de 4 octets sans bloquer le pipeline.
- `Optimizer::step_verified` exige un jeton `VerifiedGrads<'a>` à champs privés impossible à falsifier.
:::

---

## 3. Flux complet de sûreté numérique

Le verrou `DeviceNumericStatus` de 4 octets coopère avec `VerifiedGrads<'a>` et `GradScaler::try_unscale_and_verify` à chaque pas d'optimisation. Comme `VerifiedGrads<'a>` détient `&'a [DenseTensor]`, le borrow checker de Rust interdit de muter les gradients tant que le jeton vit.

```mermaid
sequenceDiagram
    autonumber
    participant Kernel as Kernel de calcul / FFI
    participant Latch as DeviceNumericStatus (AtomicU32 4B)
    participant Scaler as GradScaler / VerifiedGrads
    participant Opt as Optimizer::step_verified

    Kernel->>Latch: record(op_tag, kind) sur NaN / +Inf / -Inf
    Note over Kernel,Latch: Un CAS lock-free préserve le premier op_tag et combine les bits de faute par OR
    Scaler->>Latch: check_and_clear()
    alt Verrou sale ou gradient non fini détecté
        Latch-->>Scaler: Err(NonFinite)
        Scaler-->>Opt: Ok(None) — échelle réduite, paramètres intacts
    else Tous les gradients finis et verrou propre
        Scaler->>Scaler: Norme L2 + contrôle de finitude en une passe fusionnée (+ clip optionnel)
        Scaler-->>Opt: Ok(VerifiedGrads&lt;'a&gt;) [champs privés]
        Opt->>Opt: Mute les poids en toute sécurité avec les gradients vérifiés
    end
```

:::steps
#### 1. Marquer les entrées externes comme `Unverified`
Enveloppez les tenseurs non fiables issus de la FFI, du disque ou des tampons utilisateur dans `TypedTensor::<Unverified>::from_raw`. Les appels directs à `add_finite` ou `apply_additive_mask` ne compilent pas.

#### 2. Promouvoir à la frontière d'entrée
Appelez `verify_finite` pour les poids et activations, ou `verify_mask_safe` lorsque des masques `-Inf` sont attendus. Toute valeur rejetée enregistre le bit de faute dans `ctx.numeric_status()`.

#### 3. Purifier les logits masqués via `softmax_mask_safe`
`apply_additive_mask` retourne `TypedTensor<MaskSafe>`, et `log_softmax_mask_safe` préserve `MaskSafe`. Passer des logits masqués à `softmax_mask_safe` convertit les lignes entièrement masquées à `-Inf` en probabilités finies `0.0` et retourne `TypedTensor<Finite>`.

#### 4. Valider les poids uniquement avec `VerifiedGrads<'a>`
Appelez `VerifiedGrads::verify`, `VerifiedGrads::clip_and_verify` ou `GradScaler::try_unscale_and_verify`. Chacun lit les gradients en une unique passe fusionnée pour la norme L2 et la finitude, efface `DeviceNumericStatus` et remet le jeton affine à `Optimizer::step_verified`.
:::

---

## 4. Référence de disposition binaire et des contrats

:::details Disposition binaire de `DeviceNumericStatus` et preuves typestate
| Symbole | Disposition / Signature | Garantie |
| :--- | :--- | :--- |
| `TypedTensor<M>` | `#[repr(transparent)]` + `PhantomData<M>` | Surcoût `0 B` ; égalité `size_of` à la compilation avec `DenseTensor`. |
| `FLAG_NAN` | Bit 31 (`1u32 << 31`) | Positionné dès qu'un kernel observe `NaN`. |
| `FLAG_POS_INF` | Bit 30 (`1u32 << 30`) | Positionné dès qu'un kernel observe `+Inf`. |
| `FLAG_NEG_INF` | Bit 29 (`1u32 << 29`) | Positionné dès qu'un kernel observe `-Inf`. |
| `OP_TAG_MASK` | Bits 0..=28 (`0x1FFF_FFFF`) | Préserve le premier `op_tag` fautif non nul malgré les écritures concurrentes. |
| `VerifiedGrads<'a>` | `grads: &'a [DenseTensor]`, `total_norm: FiniteF32` | Champs privés empêchant la falsification ; l'emprunt immuable bloque la mutation concurrente des gradients. |
| `GradScaler::try_unscale_and_verify` | `Result<Option<VerifiedGrads<'a>>>` | En cas de débordement, réduit `scale`, incrémente `skipped_steps`, efface le verrou et retourne `Ok(None)`. |
:::
