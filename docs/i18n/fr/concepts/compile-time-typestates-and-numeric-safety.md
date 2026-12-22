# États de tenseurs typés à la compilation et blocage de propagation `NaN`/`Inf`

:::tldr
- **Problème résolu** | La propagation de valeurs non définies (`NaN`) ou infinies (`Inf`) vers les poids et les moments `AdamW` (`m`, `v`), compromettant définitivement l'entraînement.
- **Chemin d'exécution** | Entrée non vérifiée (`Unverified`) -> sûre pour masque (`MaskSafe`) / strictement finie (`Finite`) -> drapeau de défaut sur 4 octets -> gradients vérifiés (`VerifiedGrads`) -> `step_verified`
- **Coût d'exécution** | Surcoût mémoire des états : `0 B` ; au lieu d'arrêter le GPU à chaque opération, la vérification n'est effectuée qu'une seule fois à la frontière du pas d'optimisation.
:::

---

## 1. Terminologie essentielle à connaître

Voici la définition exacte des notions techniques abordées dans ce document et la raison de leur apparition.

- **`NaN` (Not a Number, valeur indéterminée)** : résultat en virgule flottante mathématiquement indéfini, tel que `0 / 0`, `√(-1)` ou `Inf - Inf`. Une fois apparu, toute addition ou multiplication avec un nombre valide continue de produire `NaN`.
- **`Inf` (`+Inf` / `-Inf`, infini)** : dépassement positif au-delà de la valeur maximale représentable en `f32` (environ `3.4 × 10^38`, donnant `+Inf`), ou divergence négative telle que `log(0)` (`-Inf`). Dans l'attention, `-Inf` est volontairement injecté dans les masques pour dissimuler les tokens futurs.
- **`FFI` (Foreign Function Interface, interface de fonctions étrangères)** : frontière permettant à d'autres langages comme Python, C++, C# ou Java d'appeler directement les fonctions du moteur SynOP écrit en Rust. Comme des règles de typage distinctes s'y croisent, des tableaux non vérifiés ou des valeurs invalides risquent d'y pénétrer facilement.
- **Synchronisation hôte-périphérique** : opération où le CPU (hôte) interrompt son exécution pour attendre la fin des calculs du GPU (périphérique) afin de lire le résultat. L'exécuter après chaque opération casse constamment le pipeline GPU et effondre la vitesse d'entraînement.
- **Moments d'optimiseur (`m`, `v`)** : tampons dans lesquels un optimiseur tel qu'`AdamW` accumule la moyenne (`m`) et la moyenne quadratique (`v`) des gradients passés. Dès qu'un `NaN` y pénètre, toutes les mises à jour ultérieures des poids restent figées à `NaN`.

---

## 2. Le problème et l'approche de SynOP

Si un seul `NaN` ou `Inf` apparaît lors de la rétropropagation ou de l'attention et atteint directement l'optimiseur, il contamine définitivement les tampons `m`, `v` ainsi que l'ensemble des poids du modèle. À l'inverse, synchroniser l'hôte et le périphérique à chaque opération pour inspecter tous les éléments détruit le débit d'entraînement.

Les unités de calcul CPU et GPU conformes à la norme IEEE-754 (standard international de représentation et de calcul des nombres réels) ne peuvent pas empêcher physiquement la **création** de `NaN`/`Inf` lors d'un `0 / 0` ou d'un débordement. SynOP établit donc trois barrières pour empêcher leur **propagation** vers les poids :

1. **Distinction des états à la frontière d'entrée** : séparation par le système de types entre les valeurs provenant de sources externes, `FFI` ou checkpoints et les valeurs déjà vérifiées.
2. **Enregistrement d'un drapeau de défaut de 4 octets en cours de pas** : au lieu d'interrompre chaque opération, seules l'apparition d'un défaut et l'étiquette de la première opération fautive sont accumulées.
3. **Vérification en passe unique juste avant la mise à jour des poids** : le calcul de la norme L2 (racine de la somme des carrés des gradients) et la vérification de finitude sont fusionnés en un seul parcours ; en cas d'échec, le pas est annulé sans modifier les poids.

---

## 3. Les trois états d'un tenseur et le drapeau de défaut

Deux tableaux `f32` identiques n'autorisent pas nécessairement les mêmes valeurs selon leur usage. SynOP gère cette distinction via trois états vérifiés à la compilation et un drapeau de 4 octets.

:::cards
@card [État 1] `Unverified` (entrée non vérifiée)
Tenseur provenant tout juste d'une frontière `FFI`, d'un checkpoint sur disque ou d'un appelant externe. Il ne peut être passé à une opération réservée aux valeurs finies avant d'avoir été promu en `Finite` ou `MaskSafe` par une fonction de validation.

@card [État 2] `MaskSafe` (`NaN` et `+Inf` interdits, `-Inf` autorisé)
Tenseur pouvant légitimement contenir `-Inf`, comme un masque causal ou de padding. `NaN` et `+Inf` sont bloqués ; lors du passage dans `softmax_mask_safe`, même une ligne entièrement composée de `-Inf` est assainie en probabilités `0.0` (évitant `0 / 0 = NaN`) et retournée en `Finite`.

@card [État 3] `Finite` (`NaN`, `+Inf` et `-Inf` tous interdits)
Tenseur dont tous les éléments ont été vérifiés finis (poids, activations, pertes, récompenses RL). Il peut être passé sans copie à toute fonction attendant un `MaskSafe`.

@card [Drapeau de défaut] `DeviceNumericStatus` (`4 B`)
Drapeau de 4 octets qui enregistre sans synchronisation hôte-périphérique le type de défaut (`NaN`, `+Inf`, `-Inf`) et le numéro de la première opération fautive (`op_tag`). Il est lu puis remis à `0` une seule fois à la frontière du pas.
:::

```mermaid
stateDiagram-v2
    [*] --> Unverified: FFI · Checkpoint · Entrée externe
    Unverified --> Finite: verify_finite() (rejette NaN et ±Inf)
    Unverified --> MaskSafe: verify_mask_safe() (rejette NaN et +Inf)
    Finite --> MaskSafe: into_mask_safe() (coût nul)
    Finite --> Finite: add_finite() (contrôle de débordement)
    MaskSafe --> MaskSafe: apply_additive_mask() / log_softmax_mask_safe()
    MaskSafe --> Finite: softmax_mask_safe() (assainit une ligne tout -Inf en 0.0)
```

---

## 4. Comparaison avec l'approche classique

:::compare
@col bad API de tenseurs générique (type unique `f32`)
- Les poids, les masques d'attention contenant `-Inf` et les tampons `FFI` non vérifiés partagent exactement le même type.
- Un seul contrôle de masque ou de `NaN` oublié ne se manifeste que des milliers de pas plus tard sous forme de `loss=nan`.
- `optimizer.step(params, grads)` accepte des gradients corrompus et pollue définitivement `m` et `v` dans `AdamW`.
- Activer une synchronisation à chaque opération comme `detect_anomaly(True)` pour diagnostiquer bloque le pipeline GPU.

@col good États typés SynOP + drapeau de défaut + `VerifiedGrads`
- Passer un tenseur `Unverified` à une opération exigeant des valeurs finies échoue dès la compilation.
- `softmax_mask_safe` assainit des logits `MaskSafe` contenant des lignes entières à `-Inf` en probabilités finies `0.0` (`Finite`).
- Pendant le pas, seuls le type de défaut et l'étiquette initiale sont inscrits sur 4 octets, sans aucune synchronisation.
- `Optimizer::step_verified` ne peut être appelé sans jeton `VerifiedGrads<'a>` validé.
:::

---

## 5. Déroulement réel d'un pas d'entraînement

En entraînement en précision mixte, `GradScaler` multiplie la perte par `scale` avant la rétropropagation pour éviter le sous-dépassement des gradients (écrasement vers `0` sous la limite du `f16`), puis les divise par `scale` avant la mise à jour. Si cette étape produit un `Inf` dépassant les bornes `f16`/`f32`, il faut réduire `scale` (backoff) et ignorer ce pas.

Dans SynOP, `VerifiedGrads::verify`, `clip_and_verify` et `GradScaler::try_unscale_and_verify` regroupent cette vérification et le calcul de la norme L2 en une seule passe. Si une anomalie est détectée, le pas entier est annulé avant toute modification des poids (`params`).

```mermaid
sequenceDiagram
    autonumber
    participant Op as Noyau de calcul / Frontière FFI
    participant Flag as DeviceNumericStatus (4 B)
    participant Gate as GradScaler / VerifiedGrads
    participant Opt as Optimizer::step_verified

    Op->>Flag: Inscription des bits de défaut et de la première étiquette si NaN / +Inf / -Inf
    Note over Op,Flag: Mise à jour du drapeau uniquement, sans synchronisation hôte-périphérique
    Gate->>Flag: check_and_clear()
    alt Drapeau pollué ou gradient non fini détecté
        Flag-->>Gate: Err(NonFinite)
        Gate-->>Opt: Ok(None) — backoff de scale, poids et (m, v) inchangés
    else Tous les gradients sont finis et le drapeau est sain
        Gate->>Gate: Norme L2 en passe unique + vérification de finitude (+ clipping optionnel)
        Gate-->>Opt: Délivre VerifiedGrads&lt;'a&gt; (emprunt immuable anti-altération)
        Opt->>Opt: Mise à jour des poids avec les gradients vérifiés
    end
```

:::steps
#### 1. Encapsuler les entrées externes et `FFI` dans `Unverified`
Les tenseurs lus depuis un checkpoint sur disque ou via `FFI` sont encapsulés avec `TypedTensor::<Unverified>::from_raw`. Dans cet état, les opérations strictement finies comme `add_finite` ne compilent pas.

#### 2. Promouvoir en `Finite` ou `MaskSafe` à la frontière d'entrée
Les poids et activations passent par `verify_finite`, et les masques d'attention par `verify_mask_safe`. Toute valeur rejetée inscrit immédiatement son bit de défaut dans `ctx.numeric_status()`.

#### 3. Assainir les logits masqués via `softmax_mask_safe`
Un tenseur ayant reçu un masque additif reste dans l'état `MaskSafe`. Son passage dans `softmax_mask_safe` convertit toute ligne entièrement à `-Inf` en probabilités finies `0.0` et renvoie un tenseur `Finite`.

#### 4. Mettre à jour les poids uniquement après délivrance de `VerifiedGrads<'a>`
`verify`, `clip_and_verify` ou `GradScaler::try_unscale_and_verify` valident conjointement la norme L2 et la finitude avant de remettre le jeton à `step_verified`. Tant que ce jeton existe, toute modification des gradients est interdite par le compilateur.
:::

---

## 6. Limites actuelles et points d'attention

- **Ne bloque pas la génération interne dans les unités IEEE-754** : des divisions `0 / 0` ou des débordements peuvent toujours apparaître à l'intérieur d'un noyau ; SynOP bloque la **frontière de propagation** vers les poids et l'état de l'optimiseur.
- **Voie de compatibilité `Optimizer::step()` conservée** : en plus de `step_verified()`, le trait définit toujours `step()` qui accepte un `&[&DenseTensor]` non vérifié.
- **Câblage GPU du drapeau de 4 octets en cours** : la disposition binaire de `DeviceNumericStatus` est conçue pour `atomicOr` sur GPU, mais la mise à jour directe depuis l'ensemble des noyaux GPU n'est pas encore généralisée. À la place, le chemin non-hôte de `VerifiedGrads` détecte `NaN`/`Inf` via `l2_norm_sq_f32` (somme des carrés, ce qui confond `-Inf` avec `+Inf` et rapporte l'indice du tenseur plutôt que celui de l'élément).
- **Portée de la validation d'entrée** : le balayage élément par élément de `verify_finite` / `verify_mask_safe` s'applique actuellement aux tenseurs accessibles côté hôte via `as_host_f32()`.
- **Alertes terminal et diagnostic anticipé** : définissez `SYNOP_WARN_NON_FINITE=1` pour afficher immédiatement les alertes de défaut ou de pas ignorés dans le terminal. Pour repérer des pics excessifs ou un effondrement d'entropie sur les logits avant l'apparition d'un `NaN`, utilisez `synop-inspect::analyze_logit_entropy`.

---

:::details Spécification d'implémentation (types Rust · disposition binaire · contrats)
| Symbole | Disposition / Signature | Garantie |
| :--- | :--- | :--- |
| `TypedTensor<M>` | `#[repr(transparent)]` + `PhantomData<M>` (`0 B`) | Assertion `const` vérifiant `size_of::<TypedTensor<M>>() == size_of::<DenseTensor>()`. |
| `DeviceNumericStatus` | `AtomicU32` (`4 B`) | Accumulation OR des bits de défaut via CAS sans verrou tout en préservant le premier `op_tag`. |
| `FLAG_NAN` | Bit 31 (`1u32 << 31`) | Activé lorsqu'un `NaN` est observé. |
| `FLAG_POS_INF` | Bit 30 (`1u32 << 30`) | Activé lorsqu'un `+Inf` est observé. |
| `FLAG_NEG_INF` | Bit 29 (`1u32 << 29`) | Activé lorsqu'un `-Inf` est observé. |
| `OP_TAG_MASK` | Bits 0..=28 (`0x1FFF_FFFF`) | Conserve l'étiquette non nulle de la première opération fautive. |
| `VerifiedGrads<'a>` | `grads: &'a [DenseTensor]`, `total_norm: FiniteF32` | Champs privés impossibles à forger ; emprunt immuable empêchant la mutation des gradients tant que le jeton vit. |
| `GradScaler::try_unscale_and_verify` | `Result<Option<VerifiedGrads<'a>>>` | En cas de valeur non finie ou de débordement : backoff de `scale`, incrément de `skipped_steps`, réinitialisation du verrou et retour de `Ok(None)`. |
| `SYNOP_WARN_NON_FINITE=1` | Variable d'environnement | Écrit `[SYNOP CRITICAL]` / `[SYNOP WARN]` sur `stderr` uniquement lors des branches de défaut/rejet (surcoût nul sur les pas normaux). |
:::
