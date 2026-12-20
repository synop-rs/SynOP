# Que sont `DenseTensor` et l'allocateur à cache ?

:::tldr
- **Objectif** | Comprendre comment `ComputeContext`, `DenseTensor`, `CachingAllocator` et `PooledBuffer` éliminent les blocages d'allocation par pas tout en permettant des vues sans copie.
- **Pipeline** | `DenseTensor::allocate` -> `CachingAllocator::allocate` -> `PooledBuffer` (seau puissance de deux) -> `Drop::drop` -> `recycle`
- **Garantie** | Seau minimal et alignement de 256 octets, cache de listes libres borné (`MAX_CACHED_PER_BUCKET = 256`), réutilisation RAII sur tout `Arc<dyn HardwareDevice>`, et verrouillage `DeviceNumericStatus` sans blocage.
:::

---

## 1. La pile mémoire cœur dans `synop-compute`

Chaque pas d'entraînement ou d'inférence crée et détruit des dizaines de tenseurs d'activation éphémères. Appeler l'OS (`mmap`/`malloc`) ou le pilote GPU (`cuMemAlloc`/`cuMemFree`) pour chaque tenseur transforme la gestion mémoire en goulot d'étranglement dominant.

SynOP sépare la propriété du périphérique, le pooling de blocs et les métadonnées tensorielles en quatre types coopérants. Ensemble, ils maintiennent les boucles critiques exemptes d'allocations au niveau du pilote sur les backends CPU, CUDA, ROCm, Metal, Vulkan et TPU.

:::cards
@card [CONTEXT] `ComputeContext`
Détient le handle de périphérique, le flux dédié `ExecutionStream`, `CachingAllocator`, le `kernel_cache` multi-IR et le verrou `DeviceNumericStatus` lock-free. Stocke les services fournisseurs dans une `ServiceInitMap` ouverte indexée par `TypeId`, sans aucun champ de structure verrouillé à un fournisseur.

@card [POOL] `CachingAllocator`
Maintient des listes libres par classe de taille puissance de deux (`HashMap<usize, Vec<Box<dyn DeviceBuffer>>>`) sur tout `Arc<dyn HardwareDevice>`. Suit `cache_hits`, `cache_misses`, `live_bytes` et `cached_bytes` à l'aide d'atomiques relaxed.

@card [RAII] `PooledBuffer`
Enveloppe un `Box<dyn DeviceBuffer>` alloué avec sa `logical_len`, sa `bucket_len` arrondie et `Arc<CachingAllocator>`. Lors du `Drop`, il rend le bloc physique à la liste libre au lieu d'appeler l'API de libération du pilote.

@card [TENSOR] `DenseTensor`
Associe `TensorMetaSpec`, `strides: [i64; 8]` sur 8 voies, `ScalarDType` et `StorageFormat` à `storage: Arc<PooledBuffer>`. Prend en charge des tampons optionnels `quant_scales` résidents sur périphérique pour les formats quantifiés par bloc tels que `NVFP4`, `MXFP4`, `NF4` et `AWQ`.
:::

```mermaid
flowchart TD
    subgraph API["Couche tenseurs et ops (synop-compute)"]
        CTX["ComputeContext<br/>stream + kernel_cache + ServiceInitMap"]:::copper
        TENS["DenseTensor<br/>meta + strides[8] + Arc&lt;PooledBuffer&gt;"]:::copper
        VIEW["DenseTensor::reshape()<br/>Arc::clone(&amp;storage) sans copie"]:::copper
    end

    subgraph POOL["Allocateur de blocs à cache L1 (allocator.rs)"]
        BUCKET["bucket_size(bytes)<br/>bytes.max(256).next_power_of_two()"]:::teal
        FREELIST["free_buckets HashMap&lt;usize, Vec&lt;Box&lt;dyn DeviceBuffer&gt;&gt;&gt;<br/>Plafond : 256 blocs par seau"]:::teal
        PB["PooledBuffer (RAII)<br/>logical_len + bucket_len + recyclage au Drop"]:::teal
    end

    subgraph HAL["Frontière périphérique synop-hal"]
        DEV["Arc&lt;dyn HardwareDevice&gt;<br/>CPU / CUDA / ROCm / Metal / Vulkan / TPU"]
        STAT["DeviceNumericStatus<br/>Verrou AtomicU32 4B NaN / +Inf / -Inf"]
    end

    CTX --> TENS
    TENS --> VIEW
    TENS --> BUCKET --> FREELIST
    FREELIST -->|"Succès cache"| PB
    FREELIST -->|"Défaut cache"| DEV --> PB
    PB -->|"Drop::drop"| FREELIST
    CTX --> STAT
```

---

## 2. Pourquoi `malloc` et `cudaMalloc` par pas tuent le débit

Les allocateurs des pilotes sont conçus pour des requêtes peu fréquentes et à gros grain. Sur GPU, `cuMemAlloc` et `cuMemFree` sérialisent souvent les flux de commandes ou déclenchent des mises à jour des tables de pages en mode noyau.

Même sur CPU, allouer des tampons de plusieurs mégaoctets à chaque pas provoque des défauts de page et de la saturation TLB. Un pool à cache en puissance de deux paie ce coût pilote une seule fois pendant l'échauffement et sert les pas suivants via un simple dépilement de seau.

:::compare
@col bad `malloc` / `cuMemAlloc` direct à chaque pas
- Déclenche des défauts de page OS ou des synchronisations pilote GPU sur chaque tenseur d'activation temporaire.
- Les formes de tenseurs variables fragmentent la mémoire périphérique en trous inutilisables au fil des longs runs.
- La libération d'un tenseur rend immédiatement la VRAM au pilote, forçant une réallocation au pas suivant.
- Le codage en dur d'allocateurs fournisseurs lie le code tensoriel à un unique SDK GPU.

@col good `CachingAllocator` + `PooledBuffer` SynOP
- Arrondit chaque requête avec `bytes.max(256).next_power_of_two()` et impose `align.max(256)`.
- Réutilise les blocs libérés en temps O(1) via un dépilement hash-map avec des compteurs atomiques hit/miss relaxed.
- Plafonne la rétention à `MAX_CACHED_PER_BUCKET = 256` ; `empty_cache()` libère la VRAM à la demande.
- Fonctionne de manière identique sur tout `Arc<dyn HardwareDevice>` via le trait `DeviceBuffer`.
:::

---

## 3. Cycle de vie : succès, défaut, vue sans copie et recyclage

Lorsque `DenseTensor::allocate` demande `bytes`, `CachingAllocator` calcule la taille de seau cible et verrouille `free_buckets` uniquement le temps de dépiler un bloc. Si le seau est vide, il appelle `device.allocate(bucket, eff_align, AllocHint::device_local())` une seule fois.

`PooledBuffer` expose uniquement `logical_len` aux appelants via `byte_len()`, `as_host_slice()` et `as_host_slice_mut()`. Parallèlement, `bucket_len` reste enregistré afin que `recycle()` rende le bloc exactement à la classe de taille d'où il provient.

```mermaid
sequenceDiagram
    autonumber
    participant Op as Kernel / Op de couche
    participant Tensor as DenseTensor
    participant Alloc as CachingAllocator
    participant Pool as free_buckets[bucket]
    participant Dev as HardwareDevice

    Op->>Tensor: DenseTensor::allocate(ctx, dims, dtype)
    Tensor->>Alloc: allocate(byte_len, 256)
    Alloc->>Pool: pop(bytes.max(256).next_power_of_two())
    alt Défaut cache (échauffement)
        Pool-->>Alloc: None
        Alloc->>Dev: allocate(bucket, eff_align, device_local)
        Dev-->>Alloc: Box&lt;dyn DeviceBuffer&gt;
    else Succès cache (régime permanent)
        Pool-->>Alloc: Some(Box&lt;dyn DeviceBuffer&gt;)
    end
    Alloc-->>Tensor: Arc&lt;PooledBuffer&gt; (live_bytes += bucket)
    Op->>Tensor: t.reshape(new_dims)
    Tensor-->>Op: Nouveau DenseTensor partageant Arc&lt;PooledBuffer&gt; (0 alloc)
    Note over Op,Pool: Lorsque le dernier Arc&lt;PooledBuffer&gt; est libéré :
    Op->>Alloc: PooledBuffer::drop() -&gt; recycle(bucket_len, buf)
    Alloc->>Pool: push(buf) si len &lt; 256 (sinon libération vers le pilote)
```

---

## 4. Strides, vues sans copie et disposition mémoire

La forme logique et le tampon physique d'un tenseur sont découplés. `DenseTensor` stocke `meta: TensorMetaSpec` et un tableau à taille fixe `strides: [i64; 8]` à côté de son stockage compté par références `storage: Arc<PooledBuffer>`.

Appeler `reshape(&self, new_dims)` vérifie que le nombre d'éléments correspond à `self.numel` et calcule de nouveaux strides contigus. Il retourne un nouveau `DenseTensor` détenant `Arc::clone(&self.storage)` et clonant tout handle `quant_scales`, sans aucune allocation périphérique ni aucune copie d'octets.

:::steps
#### 1. Valider les dimensions et la taille en octets
`TensorShapeSpec::from_concrete(dims)` rejette les formes invalides, et une multiplication vérifiée protège contre le débordement de `numel` et `byte_len`.

#### 2. Calculer le seau puissance de deux et l'alignement effectif
`CachingAllocator::bucket_size` associe toute requête à au moins `256` octets et arrondit au supérieur via `next_power_of_two()`, avec `eff_align = align.max(256)`.

#### 3. Partager le stockage pour les vues et clones sans copie
`DenseTensor::clone()` et `DenseTensor::reshape()` incrémentent tous deux le compteur de références de `Arc<PooledBuffer>` au lieu de dupliquer la mémoire périphérique.

#### 4. Récupérer de façon déterministe via RAII et les verrous de pas
La destruction de la dernière vue recycle automatiquement le bloc sans bloquer l'exécution. Séparément, `DeviceNumericStatus` enregistre `NaN`/`+Inf`/`-Inf` dans un unique verrou `AtomicU32` de 4 octets inspecté une fois par pas via `check_and_clear`.
:::

---

## 5. Constantes clés et référence des types

:::details Matrice `CachingAllocator`, `PooledBuffer`, `ComputeContext` et `DenseTensor`
| Symbole | Emplacement | Règle / Champ clé |
| :--- | :--- | :--- |
| `MIN_BUCKET_BYTES` | `allocator.rs` | Classe de taille minimale de `256` octets pour toutes les allocations poolées. |
| `MAX_CACHED_PER_BUCKET` | `allocator.rs` | Maximum de `256` tampons inactifs conservés par seau puissance de deux. |
| `CachingAllocator::empty_cache()` | `allocator.rs` | Vide `free_buckets` et réinitialise `cached_bytes` à `0`, rendant la mémoire au pilote. |
| `PooledBuffer` | `allocator.rs` | Implémente `DeviceBuffer` ; expose `logical_len` tout en recyclant `bucket_len` au `Drop`. |
| `ComputeContext::init_services` | `tensor.rs` | `HashMap` immuable indexée par `TypeId` pour des services fournisseurs/OOT sans verrou sur le chemin critique. |
| `ComputeContext::kernel_cache` | `tensor.rs` | `RwLock<HashMap<(&'static str, u8), Arc<dyn CompiledKernel>>>` pour NVRTC, HIPRTC, MSL, SPIR-V. |
| `DeviceNumericStatus` | `tensor.rs` | Verrou `AtomicU32` de 4 octets : bit 31 `NaN`, bit 30 `+Inf`, bit 29 `-Inf`, bits 0..28 `op_tag`. |
| `DenseTensor::reshape()` | `tensor.rs` | Vue sans copie validant `numel == self.numel` et partageant `Arc<PooledBuffer>`. |
| `DenseTensor::quant_scales` | `tensor.rs` | `Option<Arc<PooledBuffer>>` optionnel contenant les échelles séparées pour les formats quantifiés par bloc. |
:::
