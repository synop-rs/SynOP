# Que sont la quantification par blocs et le déterminisme Philox ?

:::tldr
- **Objectif** | Comprendre les formats de quantification par blocs de SynOP (FP8, K-quants GGUF, NF4, MXFP4) et le déterminisme de `PhiloxRng` basé sur compteur.
- **Idée clé** | Partager une échelle par bloc pour réduire les poids à 2–8 bits, et remplacer l'état RNG global par un calcul pur `(key, counter)`.
- **Garantie** | Vérifications NaN SWAR sur 8 voies sans branchement pour FP8, échantillonnage borné sans biais de Lemire, et 13 flux `RngDomain` isolés.
:::

---

## 1. Qu'est-ce que la quantification par blocs ?

La **quantification par blocs** regroupe `N` flottants consécutifs (tels que 32, 64 ou 256) et stocke une seule échelle partagée par bloc au lieu d'un exposant FP32 complet par poids. Cela réduit la bande passante mémoire tout en préservant la dynamique locale.

`synop-dtype` implémente quatre grandes familles en Rust `#![no_std]` avec des tailles de blocs exactes vérifiées à la compilation. Chaque wrapper FP8 est vérifié à `1 byte`, et chaque codec expose des chemins d'encodage/décodage déterministes.

:::cards
@card [1 BYTE] Famille FP8 (9 wrappers)
`F8E4M3FN`, `F8E5M2`, `F8E3M4`, `F8E4M3`, `F8E4M3FNUZ`, `F8E5M2FNUZ`, `F8E4M3B11FNUZ`, `F8E8M0FNU` et `F8E5M3FNU`. Inclut des vérifications `swar_has_nan_u64` sans branchement sur 8 voies.

@card [GGUF] K-quants et blocs historiques
Dispositions fixes en octets : `Q4_0` (18B/32), `Q8_0` (34B/32), `IQ4_NL` (18B/32), `Q4_K` (144B/256), `Q5_K` (176B/256), `Q6_K` (210B/256) et `IQ2_XXS` (66B/256).

@card [QLORA] Double quantification NF4
`Nf4DoubleQuantCodec` (8B) utilise `block_size: 64`, `dq_group_size: 256` et `msb_first_nibbles: true`. Associe des indices de 4 bits via la table `NF4_LUT` à 16 entrées dans `[-1.0, +1.0]`.

@card [OCP] Microscaling MXFP4 (`0 B` ZST)
`Mxfp4Codec` compacte 32 éléments `FP4_E2M1FN` dans 16 octets de données plus une échelle partagée puissance de deux `F8E8M0FNU` (`2^-127..=2^127`, `0xFF` = `NaN`).
:::

---

## 2. Qu'est-ce que `Philox4x32-10` et pourquoi le RNG global échoue ?

Un **PRNG basé sur compteur** calcule des bits aléatoires comme une fonction mathématique sans état de `(key, counter)`. `Philox4x32` exécute 10 tours de mélange multiply-high avec des constantes fixes (`M0 = 0xD251_1F53`, `M1 = 0xCD9E_8D57`, `W0 = 0x9E37_79B9`, `W1 = 0xBB67_AE85`).

À l'inverse, `torch.manual_seed` global fait muter un unique curseur partagé entre chaque kernel et chaque couche. L'ordonnancement des threads, le découpage des batches ou l'ajout d'un seul tirage de journalisation décalent silencieusement tous les nombres aléatoires suivants.

:::compare
@col bad Graine globale avec état (`torch.manual_seed`)
- Un générateur mutable unique partagé par le dropout, le mélange des données, la diffusion et l'échantillonnage de tokens.
- Ajouter un unique tirage de télémétrie ou modifier le nombre de workers altère tous les tenseurs ultérieurs.
- `% bound` introduit un biais modulo sur les tailles de vocabulaire ou de dataset qui ne sont pas des puissances de deux.
- Les tirages uniformes `f32` sur 24 bits quantifient les petites probabilités et risquent `ln(0)` dans Gumbel-Max.

@col good `PhiloxRng` SynOP + 13 balises `RngDomain`
- Une clé pure `#[repr(C)] PhiloxKey` de 16 octets + compteur `u64` produit des sorties identiques quel que soit le périphérique ou l'ordre des threads.
- `PhiloxKey::from_seed_domain` intègre l'une des 13 balises uniques `RngDomain` sur 64 bits via un `fold_in` en 10 tours.
- Le rejet multiply-high de Lemire (`sample_bounded_u32` / `u64`) élimine totalement le biais modulo.
- Un `f64` sur 53 bits dans l'intervalle strictement ouvert (`sample_open01_f64`) élimine le biais 24 bits et empêche `ln(0)`.
:::

```mermaid
flowchart TD
    subgraph SEED["Graine racine &amp; séparation de domaines"]
        ROOT["Graine utilisateur (u64)"]:::copper
        DOM["13 balises 64 bits RngDomain<br/>WEIGHT_INIT .. TELEMETRY"]:::teal
        FOLD["PhiloxKey::from_seed_domain_stream()<br/>10 tours fold_in(domain).fold_in(stream_id)"]:::teal
    end

    subgraph ENGINE["Moteur à compteur Philox4x32-10"]
        BLK["PhiloxRng (cache de bloc de 4 mots)<br/>4x moins d'appels de chiffrement que l'indexation sans état"]:::teal
        OUT1["f64 53 bits ouvert (0, 1)<br/>Box-Muller / Gumbel-Max"]
        OUT2["Bornes par rejet de Lemire<br/>u32/u64 sans biais + mélange Fisher-Yates"]
        OUT3["Rademacher {-1.0, +1.0}<br/>Arrondi stochastique (PhiloxKey)"]
    end

    ROOT --> FOLD
    DOM --> FOLD
    FOLD --> BLK
    BLK --> OUT1 & OUT2 & OUT3
```

---

## 3. Étapes de mise en cache, de fork et d'échantillonnage sans biais

:::steps
#### 1. Dériver une `PhiloxKey` séparée par domaine
Appelez `PhiloxRng::from_seed(seed, RngDomain::DLM_SAMPLE)` ou `PhiloxKey::from_seed_domain_stream(seed, domain, stream_id)`. Des paires `(seed, counter)` identiques dans différents sous-systèmes ne partagent jamais de flux de clés.

#### 2. Dériver des flux enfants indépendants avec `fork(sub_tag)`
`PhiloxRng::fork` applique un `fold_in(sub_tag)` complet en 10 tours pour dériver un générateur enfant décorrélé. Les workers par couche ou par rang reproduisent des flux identiques au bit près quel que soit l'ordre de lancement.

#### 3. Amortir les évaluations de chiffrement avec le cache de bloc de 4 mots
`PhiloxRng` met en tampon chaque bloc de sortie `[u32; 4]` (`block_idx`, `buf`, `lane`) et le recharge tous les quatre tirages `u32`. Cela réduit d'un facteur 4x les évaluations `Philox4x32` par rapport à une indexation sans état par élément.

#### 4. Tirer des uniformes, bornes ou mélanges exacts
Utilisez `next_open01_f64()` pour les transformations `ln(u)`, `next_bounded_u64(bound)` pour l'indexation sans biais et `shuffle(slice)` pour des permutations de Fisher-Yates in-place sans biais.
:::

---

## 4. Tables de référence : quantification et les 13 balises `RngDomain`

:::details Dispositions des blocs de quantification et précision effective
| Format / Structure | Éléments par bloc | Octets compactés | Bits / Poids (approx.) | Détail clé |
| :--- | :---: | :---: | :---: | :--- |
| FP8 (`F8E4M3FN` .. `F8E5M3FNU`) | 1 | `1 B` | 8.00 | 9 wrappers ; `DECODE_LUT[256]` ; vérification NaN SWAR 8 voies |
| `GgufQ8_0Block` | 32 | `34 B` | 8.50 | 32×`i8` + échelle 2B |
| `GgufQ4_0Block` / `GgufIq4NlBlock` | 32 | `18 B` | 4.50 | 16B nibbles compactés + échelle 2B |
| `GgufQ4KBlock` | 256 | `144 B` | 4.50 | Super-bloc K-quant avec échelles de sous-blocs compactées |
| `GgufQ5KBlock` | 256 | `176 B` | 5.50 | Super-bloc K-quant 5 bits |
| `GgufQ6KBlock` | 256 | `210 B` | 6.56 | Super-bloc K-quant 6 bits |
| `GgufIq2XxsBlock` | 256 | `66 B` | 2.06 | Bloc ultra-basse précision quantifié par importance |
| `Mxfp4Codec` (`0 B` ZST) | 32 | `16 B` + `1 B` scale | 4.25 | Données `FP4_E2M1FN` + échelle partagée pow2 `F8E8M0FNU` |
| `Nf4DoubleQuantCodec` (`8 B`) | 64 (`dq=256`) | `32 B` nibbles + échelle dq | ~4.13 | `NF4_LUT` 16 entrées dans `[-1.0, +1.0]`, nibbles MSB en premier |
:::

:::details Les 13 balises canoniques de séparation 64 bits `RngDomain`
| Constante | Balise hexadécimale | Sous-système isolé |
| :--- | :--- | :--- |
| `WEIGHT_INIT` | `0x5749_4E49_5400_0001` | Initialisation des paramètres |
| `DROPOUT` | `0x4452_4F50_4F55_5402` | Masques de dropout |
| `DIFFUSION_INIT` | `0x4449_4646_494E_4903` | Bruit latent initial de diffusion |
| `DIFFUSION_STEP` | `0x4449_4646_5354_4504` | Injection de bruit aux étapes de débruitage |
| `DIFFUSION_TIMESTEP` | `0x4449_4646_5449_4D05` | Échantillonnage des pas de temps d'entraînement |
| `DLM_CORRUPT` | `0x444C_4D43_4F52_5206` | Masquage / corruption de tokens Diffusion LM |
| `DLM_SAMPLE` | `0x444C_4D53_414D_5007` | Échantillonnage inverse Diffusion LM |
| `DLM_REMASK` | `0x444C_4D52_454D_4108` | Remasquage par confiance Diffusion LM |
| `TOKEN_SAMPLE` | `0x544F_4B53_414D_5009` | Échantillonnage autorégressif de tokens |
| `SPEC_VERIFY` | `0x5350_4543_5645_520A` | Vérification de décodage spéculatif |
| `DATA_SHUFFLE` | `0x4441_5441_5348_550B` | Mélange Fisher-Yates des datasets / batches |
| `SKETCH_LINALG` | `0x534B_4554_4348_4C0C` | Esquisse d'algèbre linéaire aléatoire |
| `TELEMETRY` | `0x5445_4C45_4D45_540D` | Télémétrie d'échantillonnage / diagnostics |
:::
