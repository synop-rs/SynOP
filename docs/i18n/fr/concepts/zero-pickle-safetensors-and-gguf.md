# Checkpoints sans Pickle : Safetensors v1 et GGUF v3

:::tldr
- **Objectif** | Comprendre pourquoi `pickle`/`torch.load` de Python exécute du code arbitraire au chargement et comment `synop-io` analyse les en-têtes Safetensors v1 et GGUF v3 en Rust pur avec des contrôles stricts de bornes et d'alignement.
- **Pipeline** | `MmapFile::open` (`MAP_PRIVATE | PROT_READ`) -> vérification longueur en-tête / magic / version -> validation bornes &amp; alignement -> slice sans copie ou envoi `DenseTensor`
- **Garantie** | Zéro dépendance externe dans `synop-io`, zéro opcode de désérialisation exécutable, analyse `mmap` en lecture seule et séparation explicite entre contrôles de bornes de format et contrôles de finitude numérique.
:::

---

## 1. Pourquoi `pickle` et `torch.load` sont une faille de sécurité

Les checkpoints PyTorch standard `.pt`/`.bin` sérialisent les objets Python à l'aide de la machine virtuelle `pickle`. Charger un fichier non fiable exécute du bytecode Python arbitraire via des opcodes comme `REDUCE` et `GLOBAL` avant même qu'un seul tenseur de poids n'atteigne le modèle.

Les formats sûrs séparent les métadonnées statiques des octets numériques bruts. `synop-io` implémente les spécifications officielles **Safetensors v1** et **GGUF v3** directement en Rust pur avec zéro crate externe et zéro interpréteur de script.

:::cards
@card [MMAP] `MmapFile` (`synop-io/src/mmap.rs`)
Ouvre les fichiers de checkpoint en lecture seule via POSIX `mmap(PROT_READ, MAP_PRIVATE)` sans aucune crate externe. Expose un slice immuable `&[u8]` directement depuis le cache de pages de l'OS sans dupliquer des gigaoctets de poids sur le tas.

@card [SAFETENSORS] `safetensors.rs` (v1)
Lit un `header_len` little-endian de 8 octets, valide l'UTF-8 et les bornes, puis analyse l'en-tête JSON avec un `JsonCursor` à descente récursive minimal. Vérifie l'ordre des offsets et la divisibilité de la taille en octets du dtype (`% 4` pour `F32`, `% 2` pour `BF16`/`F16`).

@card [GGUF] `gguf.rs` (v3)
Analyse le magic GGUF de `llama.cpp` (`b"GGUF"`), les versions `2`–`3`, les métadonnées KV typées, les descripteurs de tenseurs et `general.alignment` (par défaut `GGUF_DEFAULT_ALIGNMENT = 32`). Retourne des vues `&[u8]` sans copie via `GgufFile::tensor_bytes()`.

@card [NUMERICS] Frontière de finitude
`synop-io` valide strictement les bornes du format binaire, l'UTF-8 et l'alignement tout en préservant les bits tensoriels bruts. La validation explicite `is_finite()` s'exécute dans les vérifications de config/poids de `synop-translate`, et la détection `NaN`/`Inf` à l'exécution s'enclenche dans `DeviceNumericStatus` (`synop-compute`).
:::

```mermaid
flowchart TD
    subgraph FILE["Fichier checkpoint sur disque"]
        ST["Safetensors v1 (.safetensors)<br/>longueur u64 LE 8B + JSON UTF-8 + charge brute"]:::copper
        GG["GGUF v3 (.gguf)<br/>'GGUF' + ver + KVs + table tenseurs + blob aligné"]:::copper
    end

    subgraph IO["Parseur Rust pur synop-io (0 dépendance externe)"]
        MM["MmapFile::open()<br/>PROT_READ | MAP_PRIVATE"]:::teal
        SC["deserialize_safetensors()<br/>JsonCursor + bornes + contrôles % 4 / % 2"]:::teal
        GC["GgufFile::parse()<br/>magic/ver + general.alignment (32B) + bornes"]:::teal
    end

    subgraph VER["Exécution en aval &amp; sûreté numérique"]
        DT["Envoi DenseTensor<br/>(F32 / BF16 / F16 -&gt; F32)"]
        TR["Vérification synop-translate<br/>is_finite() sur config &amp; poids"]
        LAT["DeviceNumericStatus (AtomicU32 4B)<br/>Verrou NaN / +Inf / -Inf à l'exécution"]
    end

    ST --> MM
    GG --> MM
    MM --> SC --> DT
    MM --> GC -->|"slice sans copie tensor_bytes()"| DT
    DT --> TR
    DT --> LAT
```

---

## 2. Comparaison de la sûreté des formats

Un chargeur de checkpoints doit traiter chaque octet sur disque comme une entrée non fiable. Rejeter des offsets malformés ou des balises inconnues vaut toujours mieux que d'exécuter des fonctions constructrices cachées.

:::compare
@col bad Python `pickle` / `torch.load`
- Embarque une VM bytecode à pile (`REDUCE`, `GLOBAL`) qui exécute du code arbitraire au chargement.
- Exige le runtime Python et la reconstruction d'objets avant de pouvoir inspecter les octets tensoriels.
- Encourage les copies complètes de fichiers sur le tas et des graphes d'objets imbriqués opaques.
- Dangereux pour charger des checkpoints communautaires sans bac à sable externe.

@col good Safetensors v1 &amp; GGUF v3 en Rust pur (`synop-io`)
- Les en-têtes binaires déclaratifs ne contiennent que des noms, formes, dtypes et offsets d'octets — zéro exécution de code.
- Rejette les fichiers tronqués, l'UTF-8 invalide, les débordements d'analyse `u64`, les offsets inversés ou hors bornes et les slices de dtype mal alignés.
- Mappe les fichiers en lecture seule via `MmapFile` (`MAP_PRIVATE | PROT_READ`) avec zéro dépendance externe.
- Impose `general.alignment` (`32` octets par défaut) et des lectures vérifiées en bornes `raw.get(start..end)` dans `GgufFile`.
:::

---

## 3. Règles exactes de validation dans `synop-io`

Les deux parseurs échouent immédiatement avec `IoError::InvalidFormat` avant de retourner le moindre handle tensoriel.

:::steps
#### 1. Mapper le fichier en lecture seule sans duplication sur le tas
`load_safetensors()` ouvre le checkpoint via `MmapFile::open()`, mappant les pages avec `PROT_READ | MAP_PRIVATE` sous Unix (avec un chemin de lecture de repli sur les cibles non-Unix).

#### 2. Vérifier l'en-tête Safetensors v1, le schéma JSON et la divisibilité en octets
`deserialize_safetensors()` rejette les fichiers de moins de `8` octets, vérifie `8 + header_len <= bytes.len()`, valide l'UTF-8 et analyse les entrées avec `JsonCursor` (en ignorant `"__metadata__"`). Chaque tenseur doit fournir `dtype`, `shape` et `data_offsets` avec `off.len() == 2`, `off[0] <= off[1]` et `end <= payload.len()`.

#### 3. Vérifier le magic, la version, les balises de métadonnées et l'alignement GGUF v3
`GgufFile::parse()` vérifie le magic de 4 octets `b"GGUF"` et restreint les versions à `2` ou `3`. Il valide chaque balise de valeur de métadonnée (`0`–`12`), calcule `numel` via `saturating_mul`, arrondit `data_section_offset` au supérieur à `general.alignment` (par défaut `32`), et confirme `data_section_offset <= raw.len()`.

#### 4. Appliquer les contrôles de finitude numérique à la bonne couche
`synop-io` ne réécrit pas silencieusement les octets `NaN` ou `Inf` dans les blobs de poids bruts. Les pipelines de configuration et de traduction exécutent des contrôles `is_finite()` explicites dans `synop-translate`, tandis que l'exécution surveille les anomalies via le verrou `DeviceNumericStatus` de 4 octets dans `synop-compute`.
:::

---

## 4. Disposition binaire et matrice des dtypes pris en charge

:::details Spécifications Safetensors v1 &amp; GGUF v3 (`safetensors.rs` &amp; `gguf.rs`)
| Format | Champ / Type | Constante / Règle | Traitement SynOP |
| :--- | :--- | :--- | :--- |
| Safetensors v1 | Préfixe d'en-tête | `8` octets LE `u64` | Rejette `< 8` octets ou `8 + header_len > bytes.len()`. |
| Safetensors v1 | Corps d'en-tête | Objet JSON UTF-8 | Analysé par `JsonCursor` sans dépendance ; ignore `"__metadata__"`. |
| Safetensors v1 | Entrée tenseur | `dtype`, `shape`, `data_offsets` | Vérifie `off.len() == 2`, `off[0] <= off[1]`, `end <= payload.len()`. |
| Safetensors v1 | `F32` / `BF16` / `F16` | Taille octets `% 4 == 0` / `% 2 == 0` | Envoie `F32` &amp; `BF16` nativement ; décode `F16` en `F32` via `F16::from_bits().to_f32()`. |
| GGUF v3 | Magic / Version | `b"GGUF"`, version `2` ou `3` | Échoue immédiatement avec `IoError::InvalidFormat` en cas d'écart. |
| GGUF v3 | Alignement | `general.alignment` (`32`B par défaut) | `data_section_offset = r.pos.div_ceil(alignment) * alignment`. |
| GGUF v3 | `GGML_TYPE_F32` / `F16` / `BF16` | Balises `0`, `1`, `30` | Mappé vers `StorageFormat::Dense` (`F32`, `F16`, `BF16`). |
| GGUF v3 | `GGML_TYPE_Q4_0` / `Q8_0` | Balises `2`, `8` (`32` élem/bloc) | `18` octets/bloc (`Q4_0`), `34` octets/bloc (`Q8_0`). |
| GGUF v3 | `GGML_TYPE_Q4_K` / `Q5_K` / `Q6_K` | Balises `12`, `13`, `14` (`256` élem/bloc) | `144` / `176` / `210` octets par super-bloc. |
| GGUF v3 | `GGML_TYPE_IQ2_XXS` | Balise `16` (`256` élem/bloc) | `66` octets par super-bloc ; mappé vers `QuantScheme::GgufIq2Xxs`. |
:::
