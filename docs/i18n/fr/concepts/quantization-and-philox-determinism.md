# Quantification par blocs et aléatoire déterministe `Philox`

:::tldr
- **Problème résolu** | Le coût excessif en mémoire et bande passante des poids et vecteurs KV `f32`, le gaspillage d'échelle par bloc dû aux valeurs aberrantes (*outliers*), ainsi que les échecs de reproductibilité, biais de modulo et erreurs `ln(0)` causés par un état aléatoire global partagé.
- **Chemin d'exécution** | Quantification par blocs à disposition fixe (`FP8` / `GGUF` / `NF4` / `MXFP4` / `NVFP4`) + **TurboQuant** en ligne par rotation orthogonale `Philox` (`RHT` + `Lloyd-Max` + `QJL 1 bit`) + `Philox4x32-10` sans état `(key, counter)` · isolation en `13` domaines `RngDomain`
- **Coût d'exécution** | Un cache de bloc de `4` mots divise par 4 le nombre d'appels `Philox` ; compression de `2.06` à `8.50` bits par poids et compression KV en ligne `TurboQuant` 3–4 bits (jusqu'à `4,7×` par rapport au FP16).
:::

---

## 1. Terminologie essentielle à connaître

Voici la définition précise des termes de quantification et de génération aléatoire utilisés dans ce document.

- **Quantification par blocs (Block Quantization)** : technique de compression regroupant `N` réels contigus (par ex. `32`, `64`, `256`) en un bloc et stockant une **échelle partagée (facteur multiplicatif) unique** par bloc au lieu de bits d'exposant pour chaque élément. Elle réduit fortement l'empreinte mémoire et la bande passante tout en préservant les écarts relatifs internes au bloc.
- **Quartet (Nibble) et LUT (Lookup Table)** : un **nibble** correspond à `4 bits`, soit la moitié d'un octet (`8 bits`, ce qui permet de compacter 2 valeurs par octet). Une **LUT** est une table précalculée de valeurs réelles fréquentes ; les poids ne stockent alors qu'un court indice pointant vers cette table.
- **`FP8` / `GGUF` / `NF4` / `MXFP4` / `NVFP4`** :
  - **`FP8`** : format flottant sur `1 octet (8 bits)` (`E4M3` privilégie la précision avec 4 bits d'exposant et 3 de mantisse ; `E5M2` privilégie la dynamique).
  - **`GGUF` K-quant** : formats compressés regroupant poids et échelles dans des blocs d'octets fixes de `32` ou `256` éléments (`Q4_0`, `Q8_0`, `Q4_K`–`Q6_K`, `IQ2_XXS`).
  - **`NF4` (NormalFloat 4-bit)** : méthode `QLoRA` utilisant une `LUT` de `16` valeurs calibrée sur une loi normale et compressant une seconde fois les facteurs d'échelle eux-mêmes (double quantification).
  - **`MXFP4`** : norme de micro-scaling `OCP` associant `32` flottants de `4 bits` à `1 octet` d'échelle partagée puissance de `2` (`F8E8M0FNU`).
  - **`NVFP4`** : format `4 bits` à double échelle conçu pour l'architecture NVIDIA Blackwell (`QuantScheme::Nvfp4E2M1`). Chaque groupe de `16` éléments `FP4 E2M1` (`8 B`) possède une échelle de bloc `F8E4M3FN` (`1 B`), complétée par une échelle globale `f32` par tenseur (bloc moitié moins grand que `MXFP4` pour mieux absorber les valeurs aberrantes, avec garde de bloc nul renvoyant `0.0` au lieu de `NaN` lorsque `s_eff == 0.0`).
- **TurboQuant (`TurboQuant_mse` · `TurboQuant_prod`)** : méthode de **quantification en ligne de vecteurs et de cache KV indépendante des données (*data-oblivious*)**, proposée par Google Research. Sans calibration préalable et avec 0 octet de métadonnées min/max par bloc, elle : (1) génère des signes déterministes via `Philox4x32` pour appliquer une **rotation orthogonale aléatoire de Walsh-Hadamard rapide (RHT/FWHT)** en $O(d \log d)$, répartissant uniformément sur toutes les coordonnées l'énergie des valeurs aberrantes concentrées sur quelques axes ; (2) compresse les coordonnées selon des **centroïdes scalaires Lloyd-Max (`2`/`3`/`4` bits)** optimaux au sens de la théorie de l'information pour une loi normale $\mathcal{N}(0, 1)$ (`TurboQuant_mse`). Pour les opérations où le biais est critique, comme le produit scalaire d'attention ($\langle q, k \rangle$), elle ajoute (3) une **esquisse de signe QJL (*Quantized Johnson-Lindenstrauss*) sur 1 bit** appliquée au résidu MSE sur `(b-1)` bits $r = x - \hat{x}_{\text{mse}}$, formant ainsi un **estimateur sans biais du produit scalaire** (`TurboQuant_prod`).
- **`PRNG` (Pseudo-Random Number Generator, générateur de nombres pseudo-aléatoires)** : algorithme produisant par formule déterministe une suite d'apparence aléatoire à partir d'une graine initiale.
- **RNG à état global vs RNG à compteur** : un **RNG à état global** (comme `torch.manual_seed`) partage un curseur interne unique dans tout le processus : un seul tirage supplémentaire modifie toute la suite ultérieure. Un **RNG à compteur** (`Philox4x32-10`) est une fonction pure prenant `(key, counter)` sans curseur interne ; la même coordonnée produit toujours la même valeur, indépendamment de l'ordre d'appel ou des threads.
- **Biais de modulo (Modulo Bias)** : distorsion obtenue lorsqu'on ramène un entier aléatoire dans une plage `bound` via un simple modulo (`r % bound`) alors que `bound` ne divise pas `2^32` ou `2^64` : les premiers restes apparaissent alors plus souvent que les derniers.
- **Intervalle ouvert `(0, 1)` et `ln(0)`** : intervalle excluant `0` et `1`. L'échantillonnage Gumbel-Max et la transformée de Box-Muller calculent `ln(u)` ; obtenir `u == 0.0` provoquerait un `-Inf`.

---

## 2. Le problème et l'approche de SynOP

Lorsque des modèles de dizaines ou centaines de milliards de paramètres sont stockés en `f32` (`4 octets` par élément), la vitesse d'inférence est limitée davantage par la **bande passante de lecture des poids** que par la capacité brute ou le calcul. Par ailleurs, partager un générateur aléatoire global couple le dropout, le mélange des données, le bruit de diffusion et l'échantillonnage de tokens : ajouter un unique tirage pour la journalisation altère l'ensemble de l'expérience.

SynOP résout ces deux problèmes dans `synop-dtype` selon deux principes :

1. **Quantification par blocs à disposition fixe + quantification en ligne par rotation orthogonale (TurboQuant)** : les formats de stockage de poids `FP8`, `GGUF`, `NF4`, `MXFP4` et `NVFP4` reposent sur des tailles de blocs figées à la compilation (avec détection de `NaN` sur `FP8` sur 8 voies par `SWAR`), tandis que les vecteurs KV et d'embedding en temps réel sont compressés avec 0 octet de métadonnées min/max par bloc grâce à **TurboQuant** en `#![no_std]` (`synop-dtype/src/turboquant.rs`), combinant rotation orthogonale `Philox4x32`, Lloyd-Max et QJL 1 bit.
2. **Aléatoire à compteur isolé par domaine** : au lieu d'une graine globale unique, l'association d'une `PhiloxKey` de `16 octets`, d'un compteur `u64` et de `13` étiquettes `RngDomain` distinctes élimine toute interférence entre sous-systèmes. Les signes de rotation orthogonale et la matrice de projection QJL de TurboQuant reposent directement sur ce `Philox4x32`, garantissant une reproductibilité bit à bit entre périphériques et langages.

---

## 3. Architecture principale

:::cards
@card [Famille FP8] 9 wrappers de `1 B`
Fournit `F8E4M3FN`, `F8E5M2`, `F8E3M4`, `F8E4M3`, `F8E4M3FNUZ`, `F8E5M2FNUZ`, `F8E4M3B11FNUZ`, `F8E8M0FNU` et `F8E5M3FNU`, avec `DECODE_LUT[256]` et détection sans branchement sur 8 voies via `swar_has_nan_u64`.

@card [GGUF] K-quant et blocs de base
Blocs à taille fixe en octets : `Q4_0` (`18 B/32`), `Q8_0` (`34 B/32`), `IQ4_NL` (`18 B/32`), `Q4_K` (`144 B/256`), `Q5_K` (`176 B/256`), `Q6_K` (`210 B/256`) et `IQ2_XXS` (`66 B/256`).

@card [NF4 · MXFP4 · NVFP4] Codecs 4 bits spécialisés
`Nf4DoubleQuantCodec` (`8 B`) utilise `block_size: 64`, `dq_group_size: 256` et une `NF4_LUT` de `16` entrées. `Mxfp4Codec` (`0 B`) compacte `32` valeurs `FP4_E2M1FN` (`16 B`) + `F8E8M0FNU` (`1 B`), et `Nvfp4TwoLevelCodec` (`0 B`) compacte `16` valeurs `FP4 E2M1` (`8 B`) + `F8E4M3FN` (`1 B`) + une échelle globale `f32`.

@card [TurboQuant] Rotation orthogonale + Lloyd-Max + QJL 1 bit
`synop-dtype/src/turboquant.rs` (`#![no_std]`, `#![forbid(unsafe_code)]`, sans `libm`). Combine une rotation rapide de Walsh-Hadamard en 2 tours via `Philox4x32` (`rht_forward_inplace`), des dictionnaires Lloyd-Max optimaux en `2`/`3`/`4` bits (`TurboQuant_mse`) et un produit scalaire sans biais par résidu QJL 1 bit (`TurboQuant_prod`), avec parité complète sur 6 langages (`Rust` · `Python` · `TypeScript` · `C99/C++20` · `C#` · `Java 23`).

@card [Aléatoire déterministe] `PhiloxRng` · `13` `RngDomain`
Calcule et met en cache des blocs de 4 mots via `Philox4x32-10` à partir de `(key, counter)`. Élimine le biais de modulo via le rejet de Lemire et prévient `ln(0)` grâce aux flottants `f64` `53` bits sur `(0, 1)`.
:::

```mermaid
flowchart TD
    subgraph SEED["Graine racine et séparation des domaines"]
        ROOT["Graine utilisateur (u64)"]:::copper
        DOM["13 étiquettes RngDomain 64 bits<br/>Init · Dropout · Shuffle · Échantillonnage · Diagnostics"]:::teal
        FOLD["PhiloxKey::from_seed_domain_stream()<br/>Séparation domaine/flux via fold_in (10 tours)"]:::teal
    end

    subgraph ENGINE["Moteur à compteur Philox4x32-10"]
        BLK["PhiloxRng (cache de bloc de 4 mots)<br/>Appels divisés par 4"]:::teal
        OUT1["f64 53 bits sur intervalle ouvert (0, 1)<br/>Anti ln(0) (Box-Muller / Gumbel-Max)"]
        OUT2["Échantillonnage borné par rejet de Lemire<br/>u32/u64 sans biais de modulo · Fisher-Yates"]
        OUT3["Rademacher {-1.0, +1.0}<br/>Arrondi stochastique · TurboQuant RHT/QJL"]
    end

    ROOT --> FOLD
    DOM --> FOLD
    FOLD --> BLK
    BLK --> OUT1 & OUT2 & OUT3
```

---

## 4. Comparaison avec l'approche classique

:::compare
@col bad Aléatoire à état global (`torch.manual_seed`)
- Le dropout, le mélange des données, le bruit de diffusion et l'échantillonnage de tokens partagent un unique curseur mutable.
- L'ajout d'un seul tirage de télémétrie ou un changement du nombre de workers modifie tous les tenseurs suivants.
- `r % bound` introduit un biais de modulo dès que la taille du vocabulaire ou du jeu de données n'est pas une puissance de 2.
- Des nombres `f32` de `24` bits écrasent les faibles probabilités et laissent subsister le risque de `ln(0)` dans Gumbel-Max.

@col good `PhiloxRng` de SynOP + `13` étiquettes `RngDomain`
- L'association `PhiloxKey` (`16 B`) + compteur `u64` produit exactement le même résultat quel que soit le périphérique ou l'ordonnancement des threads.
- Les `13` étiquettes `RngDomain` 64 bits isolent les sous-systèmes par `fold_in` sur 10 tours.
- L'échantillonnage par rejet multiplication-bits-de-poids-fort de Lemire (`sample_bounded_u32` / `u64`) supprime le biais de modulo.
- Le tirage `f64` `53` bits strictement ouvert (`sample_open01_f64`) évite à la fois la perte de précision et `ln(0)`.
:::

---

## 5. Dérivation et tirage des nombres aléatoires

:::steps
#### 1. Générer une `PhiloxKey` isolée par domaine
Utilisez `PhiloxRng::from_seed(seed, RngDomain::DLM_SAMPLE)` ou `PhiloxKey::from_seed_domain_stream(seed, domain, stream_id)`. Même si deux sous-systèmes utilisent le même couple `(seed, counter)`, leurs suites ne se chevauchent jamais.

#### 2. Dériver des flux enfants indépendants avec `fork(sub_tag)`
`PhiloxRng::fork` applique `fold_in(sub_tag)` sur 10 tours pour créer un générateur enfant décorrélé. Chaque couche ou rang distribué reproduit ainsi une suite identique bit à bit, indépendamment de l'ordre d'exécution.

#### 3. Réduire le coût de calcul grâce au cache de 4 mots
`PhiloxRng` conserve en interne un bloc `[u32; 4]` afin de n'exécuter les tours cryptographiques qu'une fois tous les 4 tirages `u32`.

#### 4. Appeler la fonction de distribution adaptée
Utilisez `next_open01_f64()` pour toute transformation `ln(u)`, `next_bounded_u64(bound)` pour un choix d'indice sans biais, et `shuffle(slice)` pour une permutation en place.
:::

---

## 6. Limites actuelles et points d'attention

- **La quantification par blocs est une compression avec perte** : réduire du `f32` vers `2`–`8` bits introduit inévitablement des erreurs d'arrondi ; pour les couches sensibles, il est prudent de vérifier la tolérance via `synop-inspect::QuantSensitivityForensics` (mesure SQNR).
- **Compatibilité entre variantes FP8** : les variantes `FNUZ` (AMD CDNA/MI300, etc.) et `FN` (NVIDIA Ada/Hopper, etc.) diffèrent par l'encodage binaire de `NaN` et le biais d'exposant ; sélectionnez le wrapper adapté au matériel cible.
- **Portée d'exécution matérielle de `NVFP4`** : `Nvfp4TwoLevelCodec` et le chemin CPU/générique de `quant_matmul` sont validés par tests unitaires, mais le chemin d'accélération réelle TensorCore de `cuda_nvfp4_tensorcore_gemm_raw` requiert un GPU Blackwell (SM100/SM120).
- **Contrainte de dimension de TurboQuant et variance QJL** : la transformée rapide de Walsh-Hadamard (`FWHT`) exige une dimension vectorielle `d` qui soit une puissance de 2 (`32`, `64`, `128`, `256`, etc.) et renvoie `TurboQuantError::DimNotPowerOfTwo` dans le cas contraire. De plus, bien que la correction QJL 1 bit de `TurboQuant_prod` soit sans biais en espérance (`bias ≈ 0`), un échantillon issu d'une graine unique présente une variance en $O(\|q\|_2 \|r\|_2 / \sqrt{d})$ ; pour les têtes d'attention exigeant une précision élevée, le mode `4` bits (`3 b MSE + 1 b QJL`) est recommandé.

---

:::details Spécification d'implémentation (disposition des blocs · constantes `Philox` · 13 étiquettes `RngDomain`)
Constantes `Philox4x32-10` : `M0 = 0xD251_1F53`, `M1 = 0xCD9E_8D57`, `W0 = 0x9E37_79B9`, `W1 = 0xBB67_AE85`. `SWAR` (`SIMD Within A Register`) : technique consistant à loger `8` valeurs `FP8` dans un entier `64` bits afin d'y tester `NaN` simultanément sans branchement (`swar_has_nan_u64`).

| Format / Structure | Éléments par bloc | Octets compactés | Bits par poids (env.) | Caractéristiques clés |
| :--- | :---: | :---: | :---: | :--- |
| FP8 (`F8E4M3FN` .. `F8E5M3FNU`) | `1` | `1 B` | `8.00` | `9` wrappers ; `DECODE_LUT[256]` ; test `NaN` SWAR sur 8 voies |
| `GgufQ8_0Block` | `32` | `34 B` | `8.50` | `32 × i8` + échelle `2 B` |
| `GgufQ4_0Block` / `GgufIq4NlBlock` | `32` | `18 B` | `4.50` | Nibbles compactés `16 B` + échelle `2 B` |
| `GgufQ4KBlock` | `256` | `144 B` | `4.50` | Super-bloc K-quant avec échelles de sous-blocs |
| `GgufQ5KBlock` | `256` | `176 B` | `5.50` | Super-bloc K-quant 5 bits |
| `GgufQ6KBlock` | `256` | `210 B` | `6.56` | Super-bloc K-quant 6 bits |
| `GgufIq2XxsBlock` | `256` | `66 B` | `2.06` | Bloc de quantification ultra-basse précision par importance |
| `Mxfp4Codec` (`0 B` ZST) | `32` | `16 B` + échelle `1 B` | `4.25` | `FP4_E2M1FN` + `F8E8M0FNU` partagé (`2^-127..=2^127`, `0xFF`=`NaN`) |
| `Nvfp4TwoLevelCodec` (`0 B` ZST) | `16` | `8 B` + `1 B` + `f32` global | `~4.50` (+`4 B` globaux) | `FP4 E2M1` + échelle de bloc `F8E4M3FN` + échelle globale `f32` ; garde bloc nul ; point d'entrée GEMM GPU fusionné (`cuda_nvfp4_tensorcore_gemm_raw`) |
| `Nf4DoubleQuantCodec` (`8 B`) | `64` (`dq=256`) | `32 B` nibbles + échelles dq | `~4.13` | `NF4_LUT` à `16` entrées sur `[-1.0, +1.0]`, nibbles MSB en premier |
| `TurboQuantCodec` (`MSE` 2/3/4 b) | `d` (`2^k`, ex. `128`) | `d·b/8` + norme `4 B` | `2.25` / `3.25` / `4.25` | Rotation orthogonale FWHT 2 tours via `Philox4x32` + centroïdes Lloyd-Max $\mathcal{N}(0,1)$, 0 octet de métadonnées min/max par bloc |
| `TurboQuantCodec` (`Prod` 3/4 b) | `d` (`2^k`, ex. `128`) | `d·(b-1)/8` + `d/8` QJL + `8 B` | `3.50` / `4.50` | MSE `(b-1)` bits + esquisse de signe résiduel QJL 1 bit sans biais ; estimation $\widehat{\langle q, k\rangle}$ ; parité FFI/bindings sur 6 langages |

| Constante `RngDomain` | Étiquette hexadécimale | Sous-système isolé |
| :--- | :--- | :--- |
| `WEIGHT_INIT` | `0x5749_4E49_5400_0001` | Initialisation des paramètres |
| `DROPOUT` | `0x4452_4F50_4F55_5402` | Masques de dropout |
| `DIFFUSION_INIT` | `0x4449_4646_494E_4903` | Bruit latent initial en diffusion |
| `DIFFUSION_STEP` | `0x4449_4646_5354_4504` | Injection de bruit par pas de débruitage |
| `DIFFUSION_TIMESTEP` | `0x4449_4646_5449_4D05` | Échantillonnage des pas de temps d'entraînement |
| `DLM_CORRUPT` | `0x444C_4D43_4F52_5206` | Masquage / corruption de tokens Diffusion LM |
| `DLM_SAMPLE` | `0x444C_4D53_414D_5007` | Échantillonnage inverse Diffusion LM |
| `DLM_REMASK` | `0x444C_4D52_454D_4108` | Remasquage par confiance Diffusion LM |
| `TOKEN_SAMPLE` | `0x544F_4B53_414D_5009` | Échantillonnage de tokens autorégressifs |
| `SPEC_VERIFY` | `0x5350_4543_5645_520A` | Vérification de décodage spéculatif |
| `DATA_SHUFFLE` | `0x4441_5441_5348_550B` | Mélange Fisher-Yates des jeux de données et lots |
| `SKETCH_LINALG` | `0x534B_4554_4348_4C0C` | Esquisses (sketching) d'algèbre linéaire stochastique |
| `TELEMETRY` | `0x5445_4C45_4D45_540D` | Télémétrie d'échantillonnage et de diagnostic |
:::
