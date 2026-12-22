# Points de contrôle zéro-pickle : Safetensors v1 et GGUF v3

:::tldr
- **Problème résolu** | Les points de contrôle PyTorch `.pt`/`.bin` embarquent du bytecode de la machine virtuelle Python `pickle` : charger simplement les poids ouvre une faille d'exécution de code arbitraire (RCE). De plus, copier des dizaines de Go de poids dans le tas mémoire fait exploser le temps de chargement et la consommation de RAM.
- **Architecture unifiée** | `synop-io` implémente les parseurs et rédacteurs **Safetensors v1** et **GGUF v3** en Rust pur, sans dépendance externe ni interpréteur de script. Après un mappage POSIX `mmap` en lecture seule (`PROT_READ | MAP_PRIVATE`), il vérifie strictement les bornes d'en-tête, l'alignement et les décalages.
- **Support runtime et langages** | 0 opcode de désérialisation exécutable, exposition de tranches zéro-copie `&[u8]` (`GgufFile::tensor_bytes`), séparation claire entre validation de format et sûreté numérique runtime (`DeviceNumericStatus`), et parité sur 6 langages : **Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23**.
:::

---

## 1. Terminologie essentielle

- **Attaque par désérialisation `pickle` (Arbitrary Code Execution)** : `pickle` n'est pas un simple format de données mais une machine virtuelle à pile. Lorsque `torch.load()` lit un fichier `.pt`/`.bin` non fiable, des instructions comme `REDUCE` ou `GLOBAL` peuvent exécuter du code arbitraire (p. ex. des commandes shell) avant même le chargement du modèle.
- **Mappage mémoire (`mmap`)** : au lieu de copier l'intégralité d'un fichier dans le tas via `read()`, `mmap` associe le fichier à l'espace d'adressage virtuel de l'OS afin de lire les pages à la demande. Les drapeaux `PROT_READ | MAP_PRIVATE` empêchent toute modification accidentelle entre processus et partagent directement le cache de pages de l'OS.
- **Tranche zéro-copie (`&[u8]`)** : vue en octets retournée après simple vérification du décalage et de la longueur dans la zone mappée, ce qui évite toute copie tampon superflue et minimise la latence de chargement des modèles multi-gigaoctets.
- **Alignement mémoire (`Alignment`, p. ex. 32 octets)** : règle plaçant le début de chaque tenseur sur un multiple d'octets donné (`32` par défaut pour GGUF) afin de permettre des lectures efficaces via SIMD (`AVX2`/`NEON`) et DMA GPU.
- **Super-bloc de quantification (Super-block)** : disposition binaire de taille fixe regroupant `256` éléments avec leurs facteurs d'échelle et zéros dans les formats GGUF `Q4_K`, `Q5_K`, `Q6_K` et `IQ2_XXS`.

---

## 2. Problèmes rencontrés et approche de SynOP

Les chargeurs de poids échouent généralement sur 3 points critiques en production :

1. **Risque de sécurité des points de contrôle communautaires** : les fichiers `.pt`/`.bin` téléchargés depuis Hugging Face ou d'autres dépôts peuvent dissimuler une charge utile `pickle` malveillante ; les options partielles telles que `weights_only=True` restent fragiles face aux anciennes versions ou classes personnalisées.
2. **Corruption mémoire via en-têtes binaires malveillants ou tronqués** : fichiers tronqués, dépassements `u64`, décalages inversés (`start > end`), chaînes UTF-8 invalides ou tranches dont la taille n'est pas un multiple du `dtype` (p. ex. un `F32` de 5 octets) provoquent plantages de parseur ou réinterprétations binaires erronées.
3. **Confusion entre chargement et validation numérique** : si un parseur remplace silencieusement `NaN`/`Inf` par `0`, il masque une anomalie du modèle source ou une dégradation liée à la quantification et rend le débogage impossible.

SynOP résout ces problèmes par une couche d'analyse déclarative dans `synop-io` :
- **Élimination totale de l'exécution de code** : seuls Safetensors v1 et GGUF v3, composés d'en-têtes (nom, forme, dtype, décalages) et d'octets numériques bruts, sont analysés nativement.
- **Validation stricte des bornes sans dépendance** : sans aucune crate JSON externe, le parseur récursif descendant `JsonCursor` (`safetensors.rs`) et le lecteur binaire (`gguf.rs`) contrôlent chaque longueur, décalage, alignement et étiquette, retournant immédiatement `IoError::InvalidFormat` en cas de violation.
- **Séparation nette des responsabilités** : `synop-io` préserve les bits bruts et garantit la seule intégrité du format ; la vérification explicite `is_finite()` revient au pipeline `synop-translate`, et la détection `NaN`/`Inf` à l'exécution revient au verrou de 4 octets `DeviceNumericStatus` dans `synop-compute`.

---

## 3. Architecture principale

:::cards
- **`MmapFile` (`synop-io/src/mmap.rs`)** | Mappage POSIX en lecture seule `mmap(PROT_READ, MAP_PRIVATE)` sans crate externe (repli par lecture de fichier sur plateformes non-Unix). Expose des points de contrôle multi-Go sans copie sur le tas
- **Safetensors v1 (`safetensors.rs`)** | Analyse et sérialisation de `header_len` LE de 8 o + JSON UTF-8 (`JsonCursor`) + charge utile brute (`serialize_safetensors_with_metadata`, `load_safetensors`). Contrôle des multiples `F32` `% 4` et `BF16`/`F16` `% 2`
- **GGUF v3 (`gguf.rs`)** | Analyse (`GgufFile`) et génération (`GgufWriter`) avec mot magique `b"GGUF"`, versions `2`/`3`, étiquettes KV `0`~`12`, `general.alignment` (`32 o` par défaut) et tenseurs quantifiés (`Q4_0`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ2_XXS`)
- **Frontière de sûreté numérique** | `synop-io` conserve les bits bruts → `synop-translate` contrôle `is_finite()` à la conversion → `DeviceNumericStatus` (`AtomicU32` de 4 o) verrouille tout `NaN`/`Inf` à l'exécution
:::

```mermaid
flowchart TD
    ST["Safetensors v1 (.safetensors) : longueur 8 o + JSON + charge utile"]:::copper
    GG["GGUF v3 (.gguf) : magique GGUF + KV + table de tenseurs + alignement 32 o"]:::copper
    MM["MmapFile::open() (PROT_READ | MAP_PRIVATE)"]:::teal
    SC["deserialize_safetensors() : JsonCursor + contrôle bornes et alignement"]:::teal
    GC["GgufFile::parse() : magique/version + general.alignment(32 o)"]:::teal
    DT["Chargement DenseTensor (vue de tranche zéro-copie)"]:::copper
    TR["synop-translate : contrôle is_finite() sur config et poids"]:::slate
    LAT["DeviceNumericStatus (4 o) : verrou NaN/Inf à l'exécution"]:::slate

    ST --> MM
    GG --> MM
    MM --> SC
    MM --> GC
    SC --> DT
    GC --> DT
    DT --> TR
    DT --> LAT
```

---

## 4. Différences par rapport à l'approche classique

:::compare
- **Python `pickle` / `torch.load`** | Embarque une VM bytecode capable d'exécuter du code arbitraire au chargement (`REDUCE`, `GLOBAL`). Nécessite un runtime Python ainsi qu'une reconstruction opaque d'objets, exposant fortement les chargements communautaires aux incidents de sécurité.
- **`synop-io` en Rust pur (Safetensors v1 · GGUF v3)** | 0 opcode exécutable et 0 dépendance externe. Au-dessus du mappage lecture seule `MmapFile`, fichiers tronqués, erreurs UTF-8, dépassements, décalages inversés et tranches non alignées sont immédiatement rejetés avec `IoError::InvalidFormat`.
:::

---

## 5. Flux d'exécution et correspondance sur 6 langages

:::steps
1. **Mappage en lecture seule** : `load_safetensors()` ou `MmapFile::open()` ouvre le fichier et l'attache au cache de pages de l'OS via `PROT_READ | MAP_PRIVATE`.
2. **Validation d'en-tête Safetensors v1** : vérification de la taille minimale (`>= 8` octets), de `8 + header_len <= bytes.len()` et de la validité UTF-8 du JSON, puis contrôle pour chaque tenseur de `dtype`, `shape`, `data_offsets` (`off.len() == 2`, `off[0] <= off[1]`, `end <= payload.len()`) et de l'alignement en octets.
3. **Validation d'en-tête et d'alignement GGUF v3** : vérification du magique `b"GGUF"`, de la version (`2` ou `3`), des étiquettes de métadonnées (`0`~`12`), de `numel` via `saturating_mul` et du décalage arrondi à `general.alignment` (`32 o` par défaut, `data_section_offset <= raw.len()`), puis retour d'une tranche zéro-copie via `tensor_bytes()`.
4. **Mapping de précision/quantification et transfert au runtime** : `ggml_type_to_storage_format()` identifie le stockage `Dense` (`F32`/`F16`/`BF16`) ou quantifié (`Q4_0`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ2_XXS`), envoie les données vers le périphérique et délègue la vérification de finitude aux couches de traduction et d'exécution.
5. **Appels équivalents dans 6 langages** : analyse, sérialisation et chargement parallèle (`ParallelDataLoader`) sont exposés via l'ABI C99 (`synop_c_io.h`) en **Rust · Python (`synop.io`) · TypeScript (`synop-node`) · C99/C++20 (`synop/io.hpp`) · C#/Unity (`SynOP.Io`) · Java 23 (`rs.synop.io`)**.
:::

---

## 6. Limites actuelles et points d'attention

- **Périmètre de formats pris en charge** : le parseur zéro-pickle de `synop-io` cible exclusivement les formats officiels Safetensors v1 et GGUF v2/v3. Les fichiers PyTorch historiques `.pt`/`.bin` (`pickle`) ne sont pas lus directement et doivent être convertis en Safetensors sûr via le pipeline `synop-translate`.
- **Repli `mmap` hors Unix** : sur les systèmes Unix, le mappage natif `PROT_READ | MAP_PRIVATE` est utilisé ; sur les cibles non-Unix, la lecture bascule sur un tampon de fichier standard consommant du tas mémoire proportionnellement à la taille du point de contrôle.
- **Traitement des `F16` bruts** : les tenseurs `F32` et `BF16` de Safetensors v1 suivent le chemin de transfert natif, tandis que `F16` peut passer selon la plateforme par un décodage `F16::from_bits().to_f32()`.

---

:::details Spécification d'implémentation (spécifications binaires Safetensors v1 et GGUF v3)

| Format | Champ / Type | Constante / Règle de validation | Traitement SynOP |
| :--- | :--- | :--- | :--- |
| Safetensors v1 | Préfixe d'en-tête | `u64` LE `8 o` | Rejet immédiat si `< 8 o` ou `8 + header_len > bytes.len()` |
| Safetensors v1 | Corps d'en-tête | Objet JSON UTF-8 | Analyse `JsonCursor` zéro dépendance (`"__metadata__"` ignoré) |
| Safetensors v1 | Entrée de tenseur | `dtype`, `shape`, `data_offsets` | `off.len() == 2`, `off[0] <= off[1]`, `end <= payload.len()` |
| Safetensors v1 | `F32` / `BF16` / `F16` | Longueur `% 4 == 0` / `% 2 == 0` | `IoError::InvalidFormat` en cas de multiple invalide |
| GGUF v3 | Magique / Version | `b"GGUF"`, version `2` ou `3` | `IoError::InvalidFormat` en cas d'écart |
| GGUF v3 | Alignement | `general.alignment` (`32 o` par défaut) | `data_section_offset = r.pos.div_ceil(alignment) * alignment` |
| GGUF v3 | `GGML_TYPE_F32` / `F16` / `BF16` | Étiquettes `0`, `1`, `30` | Mappé vers `StorageFormat::Dense` |
| GGUF v3 | `GGML_TYPE_Q4_0` / `Q8_0` | Étiquettes `2`, `8` (`32` éléments/bloc) | `18 o`/bloc (`Q4_0`), `34 o`/bloc (`Q8_0`) |
| GGUF v3 | `GGML_TYPE_Q4_K` / `Q5_K` / `Q6_K` | Étiquettes `12`, `13`, `14` (`256` éléments/bloc) | `144 o` / `176 o` / `210 o` par super-bloc |
| GGUF v3 | `GGML_TYPE_IQ2_XXS` | Étiquette `16` (`256` éléments/bloc) | `66 o` par super-bloc, `QuantScheme::GgufIq2Xxs` |
:::
