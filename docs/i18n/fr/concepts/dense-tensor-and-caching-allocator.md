# `DenseTensor` et l'allocateur à cache (`CachingAllocator`)

:::tldr
- **Problème résolu** | Le surcoût de synchronisation pilote et de défauts de page lié aux appels répétés à `malloc`/`cuMemAlloc` à chaque pas, ainsi que les copies mémoire inutiles lors des changements de forme de tenseurs.
- **Chemin d'exécution** | `DenseTensor::allocate` -> recherche dans un seau puissance de `2` -> `PooledBuffer` (restitution automatique `RAII`) -> vue sans copie via `Arc` lors de `reshape`
- **Coût d'exécution** | Taille minimale et alignement de seau : `256 B` ; plafond par seau : `256` tampons ; `reshape`/`clone` effectuent `0` allocation et `0` copie d'octets.
:::

---

## 1. Terminologie essentielle à connaître

Voici la définition précise des notions mémoire et tenseurs utilisées dans ce document.

- **Allocateur mémoire (Allocator)** : couche qui demande de la mémoire au système d'exploitation (`malloc`/`mmap`) ou au pilote GPU (`cuMemAlloc`) puis la restitue après usage. Enchaîner directement allocations et libérations sur GPU sérialise le flux de commandes et fait chuter le débit.
- **Mutualisation par seaux (Bucket Pooling)** : technique consistant à arrondir chaque taille demandée vers la classe de taille supérieure (dans SynOP, une puissance de `2` d'au moins `256 B` : `256`, `512`, `1024`, ...) pour stocker et réutiliser les tampons dans une liste par taille.
- **Fragmentation mémoire (Fragmentation)** : situation où la somme totale de mémoire libre est suffisante mais découpée en blocs hétérogènes, empêchant de trouver un espace contigu assez grand pour un tenseur volumineux.
- **Défaut de page (Page Fault) et `TLB`** : un **défaut de page** est le temps d'arrêt subi lorsqu'un programme écrit pour la première fois dans une adresse virtuelle nouvellement allouée et que l'OS y associe la mémoire physique. Le **`TLB` (Translation Lookaside Buffer)** est le cache matériel CPU des traductions d'adresses virtuelles vers physiques ; allouer et libérer de nouveaux tampons en permanence dégrade son taux de succès.
- **Alignement mémoire (Alignment)** : règle imposant que l'adresse de départ d'un tampon soit un multiple de `256` octets. Les transferts DMA GPU et les noyaux SIMD/TensorCore atteignent leur bande passante maximale lorsque cet alignement est respecté.
- **Foulée (Stride) et vue sans copie (Zero-Copy View)** : le **stride** est un tableau indiquant de combien de cases avancer en mémoire pour passer à l'élément suivant selon chaque dimension. Une **vue sans copie** est un tenseur qui pointe vers le même tampon physique en recalculant uniquement sa forme (`shape`) et ses strides, sans dupliquer les données.
- **`RAII` et comptage de références (`Arc`)** : le **`RAII`** libère automatiquement une ressource à la fin de vie de l'objet (`Drop`). **`Arc` (Atomic Reference Counted)** permet à plusieurs tenseurs de partager le même tampon physique en comptant de façon sûre entre threads le nombre d'utilisateurs ; le tampon n'est restitué que lorsque le dernier utilisateur disparaît.

---

## 2. Le problème et l'approche de SynOP

Chaque pas d'entraînement ou d'inférence crée et détruit des dizaines de tenseurs d'activation temporaires. Si chacun déclenche un appel direct au système d'exploitation ou au pilote GPU, le coût de gestion mémoire (défauts de page, invalidations `TLB`, synchronisations pilote, fragmentation) peut dépasser le temps d'exécution des noyaux eux-mêmes.

Dans `synop-compute`, SynOP sépare quatre responsabilités : la propriété du périphérique (`ComputeContext`), la mutualisation mémoire (`CachingAllocator`), l'enveloppe de recyclage automatique (`PooledBuffer`) et les métadonnées du tenseur (`DenseTensor`).

1. **Suppression des appels pilote après échauffement** : les tampons libérés sont immédiatement extraits et réutilisés depuis la liste libre du seau puissance de `2`.
2. **Plafond mémoire et libération explicite** : le nombre de tampons inactifs est limité à `256` par seau, et `empty_cache()` permet de les restituer au pilote si nécessaire.
3. **Élimination des copies lors du remodelage** : la séparation entre le tampon physique (`Arc<PooledBuffer>`) et les métadonnées logiques (`shape`, `strides`) supprime toute copie d'octets lors de `reshape()` et `clone()`.

---

## 3. Architecture principale

:::cards
@card [Contexte] `ComputeContext`
Possède le handle de périphérique, le flux d'exécution dédié (`ExecutionStream`), le `CachingAllocator`, le cache des noyaux compilés et le drapeau de défaut `4 B` (`DeviceNumericStatus`). Les services propres aux fournisseurs sont isolés dans une table indexée par `TypeId` afin que le cœur tenseur ne dépende d'aucun SDK spécifique.

@card [Pool mémoire] `CachingAllocator`
Gère des listes libres par puissance de `2` au-dessus de tout `Arc<dyn HardwareDevice>`. Des compteurs atomiques suivent `cache_hits`, `cache_misses`, `live_bytes` et `cached_bytes`.

@card [Enveloppe de restitution] `PooledBuffer`
Conserve conjointement le `DeviceBuffer` réel, la taille demandée `logical_len` et la taille arrondie `bucket_len`. Lors de `Drop`, au lieu d'appeler l'API de libération du pilote, il replace le tampon dans le seau correspondant à `bucket_len`.

@card [Tenseur] `DenseTensor`
Associe les informations de forme, un tableau fixe `strides: [i64; 8]`, le type scalaire (`ScalarDType`) et le format de stockage (`StorageFormat`) à `storage: Arc<PooledBuffer>`. Il peut également conserver un tampon optionnel `quant_scales` pour les formats quantifiés (`NVFP4`, `MXFP4`, `NF4`, `AWQ`, etc.).
:::

```mermaid
flowchart TD
    subgraph API["Couche tenseurs et opérations (synop-compute)"]
        CTX["ComputeContext<br/>Flux · Cache de noyaux · Table de services"]:::copper
        TENS["DenseTensor<br/>shape · strides[8] · Arc&lt;PooledBuffer&gt;"]:::copper
        VIEW["DenseTensor::reshape()<br/>Vue sans copie (tampon partagé)"]:::copper
    end

    subgraph POOL["Allocateur de blocs à cache (allocator.rs)"]
        BUCKET["Calcul de taille de seau<br/>Puissance de 2 suivante >= max(bytes, 256)"]:::teal
        FREELIST["Liste libre free_buckets<br/>Plafond de 256 par seau"]:::teal
        PB["PooledBuffer (RAII)<br/>logical_len / bucket_len · Recyclé au Drop"]:::teal
    end

    subgraph HAL["Frontière matérielle synop-hal"]
        DEV["Arc&lt;dyn HardwareDevice&gt;<br/>CPU · CUDA · ROCm · Metal · Vulkan · TPU"]
        STAT["DeviceNumericStatus<br/>Drapeau de défaut 4 B NaN / +Inf / -Inf"]
    end

    CTX --> TENS
    TENS --> VIEW
    TENS --> BUCKET --> FREELIST
    FREELIST -->|"Succès (réutilisation)"| PB
    FREELIST -->|"Échec (nouvelle allocation)"| DEV --> PB
    PB -->|"Recyclage auto au Drop"| FREELIST
    CTX --> STAT
```

---

## 4. Comparaison avec l'approche classique

:::compare
@col bad Appels directs `malloc` / `cuMemAlloc` à chaque pas
- Chaque tenseur d'activation temporaire déclenche un défaut de page ou une synchronisation du pilote GPU.
- Des tailles hétérogènes provoquent une fragmentation mémoire sur les exécutions longues.
- Un tampon est rendu au pilote dès sa libération, puis redemandé à l'identique au pas suivant.
- Dépendre directement de l'API mémoire d'un fournisseur complique le portage vers d'autres backends matériels.

@col good `CachingAllocator` + `PooledBuffer` de SynOP
- Arrondit chaque requête via `bytes.max(256).next_power_of_two()` et garantit un alignement `align.max(256)`.
- Réutilise en O(1) les blocs libérés depuis la table de hachage et trace les succès/échecs via des compteurs atomiques.
- Limite chaque seau à `256` tampons et permet de rendre la mémoire inactive au pilote via `empty_cache()`.
- Fonctionne de manière identique sur CPU, CUDA, ROCm, Metal, Vulkan et TPU grâce à l'interface commune `DeviceBuffer`.
:::

---

## 5. Cycle de vie d'un tampon et flux de vue sans copie

Lorsque `DenseTensor::allocate` demande une taille en octets, `CachingAllocator` calcule `bucket_size` et ne prend le verrou que pour extraire un bloc de ce seau. Si le seau est vide, une allocation unique est demandée au périphérique ; le `PooledBuffer` retourné n'expose à l'appelant que la longueur réellement demandée (`logical_len`).

```mermaid
sequenceDiagram
    autonumber
    participant Op as Noyau / Couche
    participant Tensor as DenseTensor
    participant Alloc as CachingAllocator
    participant Pool as free_buckets[bucket]
    participant Dev as HardwareDevice

    Op->>Tensor: DenseTensor::allocate(ctx, dims, dtype)
    Tensor->>Alloc: allocate(byte_len, 256)
    Alloc->>Pool: pop(bucket_size)
    alt Échec de cache (échauffement initial)
        Pool-->>Alloc: None
        Alloc->>Dev: allocate(bucket, eff_align, device_local)
        Dev-->>Alloc: Box&lt;dyn DeviceBuffer&gt;
    else Succès de cache (régime permanent)
        Pool-->>Alloc: Some(Box&lt;dyn DeviceBuffer&gt;)
    end
    Alloc-->>Tensor: Arc&lt;PooledBuffer&gt; (live_bytes += bucket)
    Op->>Tensor: t.reshape(new_dims)
    Tensor-->>Op: Nouveau DenseTensor partageant l'Arc (0 allocation · 0 copie)
    Note over Op,Pool: À la destruction du dernier Arc&lt;PooledBuffer&gt; :
    Op->>Alloc: PooledBuffer::drop() -> recycle(bucket_len, buf)
    Alloc->>Pool: push si taille < 256 (sinon restitution au pilote)
```

:::steps
#### 1. Vérification de dépassement sur les dimensions et la taille en octets
`TensorShapeSpec::from_concrete(dims)` rejette toute forme invalide, et des multiplications contrôlées bloquent tout dépassement lors du calcul du nombre d'éléments (`numel`) et de la taille en octets.

#### 2. Calcul du seau puissance de `2` et de l'alignement `256 B`
Toute requête est arrondie à la puissance de `2` supérieure d'au moins `256 B`, avec un alignement d'adresse de départ garanti à `align.max(256)`.

#### 3. Partage du stockage lors des vues sans copie et clonages
`reshape()` vérifie que `numel` reste identique, calcule uniquement les nouveaux strides contigus et partage `Arc::clone(&self.storage)` ainsi que `quant_scales` sans aucune allocation ni copie.

#### 4. Recyclage automatique à la suppression de la dernière référence
Lorsque le compteur `Arc` atteint `0`, `PooledBuffer::drop()` replace le bloc dans le seau correspondant à `bucket_len`.
:::

---

## 6. Limites actuelles et points d'attention

- **Fragmentation interne (Internal Fragmentation)** : comme la taille demandée est arrondie à la puissance de `2` supérieure, une requête de `1.1 MB` occupe par exemple un seau de `2 MB` (surcoût strictement inférieur à un facteur 2).
- **Moment de restitution de la mémoire inactive** : jusqu'à `256` tampons par seau restent conservés dans le pool après libération. Pour céder immédiatement la VRAM à un autre processus, appelez explicitement `empty_cache()`.
- **Nombre maximal de dimensions** : le tableau `strides` de taille fixe dans `DenseTensor` étant `[i64; 8]`, un tenseur peut exprimer jusqu'à `8` dimensions.

---

:::details Spécification d'implémentation (`CachingAllocator` · `PooledBuffer` · `ComputeContext` · `DenseTensor`)
| Symbole | Emplacement | Règle clé / Champ |
| :--- | :--- | :--- |
| `MIN_BUCKET_BYTES` | `allocator.rs` | Taille minimale de classe de seau et référence d'alignement (`256` octets). |
| `MAX_CACHED_PER_BUCKET` | `allocator.rs` | Plafond de tampons inactifs conservés par classe de taille (`256`). |
| `CachingAllocator::empty_cache()` | `allocator.rs` | Vide `free_buckets`, remet `cached_bytes` à `0` et restitue la mémoire au pilote. |
| `PooledBuffer` | `allocator.rs` | Expose `logical_len` à l'appelant et recycle selon `bucket_len` lors du `Drop`. |
| `ComputeContext::init_services` | `tensor.rs` | `HashMap` immuable indexée par `TypeId` pour un accès sans verrou aux services fournisseur/OOT. |
| `ComputeContext::kernel_cache` | `tensor.rs` | `RwLock<HashMap<(&'static str, u8), Arc<dyn CompiledKernel>>>` pour NVRTC, HIPRTC, MSL et SPIR-V. |
| `DeviceNumericStatus` | `tensor.rs` | Drapeau de défaut `AtomicU32` de `4 B` (bit 31 `NaN`, bit 30 `+Inf`, bit 29 `-Inf`, bits 0..28 `op_tag`). |
| `DenseTensor::reshape()` | `tensor.rs` | Vérifie `numel == self.numel` puis renvoie une vue sans copie partageant `Arc<PooledBuffer>`. |
| `DenseTensor::quant_scales` | `tensor.rs` | Tampon d'échelles séparé pour la quantification par blocs (`Option<Arc<PooledBuffer>>`). |
:::
