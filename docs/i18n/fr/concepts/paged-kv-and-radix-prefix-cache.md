# `PagedKvPool` et `PrefixRadixCache`

:::tldr
- **Objectif** | Comprendre pourquoi la pré-allocation KV contiguë gaspille 60–80 % de la VRAM et comment SynOP associe `PagedKvPool` à `PrefixRadixCache` pour partager les prompts système en toute sécurité entre requêtes concurrentes.
- **Pipeline** | `AdmissionRequest` -> `PrefixRadixCache::match_prefix_and_fork` -> `PagedKvBlockTable` (bail CoW O(1)) -> `PagedKvPool` -> `evict_lru_pages` (priorité OOM `8`)
- **Garantie** | Inférence pure (`synop-serve`, INV-5), `RadixEdgeKey` à 4-tuple sans collision, verrouillage RAII DMA-pin (`PageLeaseGuard` / `RadixEvictionGuard`), et reçus POD à disposition fixe (`16B`/`32B`/`48B`/`64B`).
:::

---

## 1. Mémoire KV paginée par blocs et préfixes partagés

Le serving autorégressif stocke les vecteurs clés et valeurs passés de chaque séquence active. Réserver un seul tampon contigu dimensionné pour `max_seq_len` force l'allocateur à laisser la majeure partie de la VRAM vide ou piégée par la fragmentation externe.

Dans `synop-serve`, SynOP sépare le stockage KV physique de l'ordre logique des séquences. `PagedKvPool` gère des blocs physiques de taille fixe, et `PrefixRadixCache` indexe les blocs de prompt réutilisables afin que des requêtes concurrentes partagent des prompts système identiques sans copier la mémoire.

:::cards
@card [POOL] `PagedKvPool` (`core/kv.rs`)
Gère de vrais blocs CPU/GPU à nombre fixe de tokens adossés à `DenseTensor`, identifiés par `PagedBlockId` sur 4 octets. Prend en charge `KvQuantKind` (`UnquantizedDense`, `Fp8E4M3Fn`, `Fp8E5M2`, `Fp8E4M3Fnuz`, `Int4SymmetricGroup`, `Int4AsymmetricGroup`, `MlaCompressedLatent`) et la priorité `48` dans l'échelle OOM.

@card [TABLE] `PagedKvBlockTable` &amp; `KvPageEntry`
Associe les pages logiques de tokens de chaque séquence aux blocs physiques via des enregistrements `#[repr(C)]` `KvPageEntry` de exactement 16 octets. Prend en charge `cow_fork()` sans copie et le retour arrière spéculatif via `truncate_to_tokens()`, retournant un `KvRewindReceipt` de 32 octets.

@card [RADIX] `PrefixRadixCache` (`core/prefix_radix.rs`)
Indexe les blocs de pages KV validés dans un arbre radix pour la réutilisation de préfixes inter-requêtes et le fork de bail CoW en O(1)/page. S'exécute à la priorité `8` de l'échelle de récupération OOM (récupéré avant la priorité `48` de `PagedKvPool`).

@card [ISOLATION] `RadixEdgeKey` &amp; gardes
Indexe chaque arête sur un 4-tuple : `(page_tokens, adapter_slot_id, mm_hash, quant_fingerprint)`. Bloque l'éviction des pages DMA en cours à l'aide de `PageLeaseGuard` et du garde RAII `RadixEvictionGuard`, tout en exposant un instantané `PrefixCacheMetrics` de 64 octets.
:::

```mermaid
flowchart TD
    subgraph REQ["Requêtes concurrentes (même prompt système)"]
        R1["Requête A<br/>adaptateur 0 + Système + Utilisateur A"]:::copper
        R2["Requête B<br/>adaptateur 0 + Système + Utilisateur B"]:::copper
        R3["Requête C<br/>adaptateur 7 (LoRA) + Système + Utilisateur C"]:::copper
    end

    subgraph RADIX["PrefixRadixCache (priorité OOM 8)"]
        KEY["RadixEdgeKey 4-tuple<br/>tokens + adapter_slot_id + ModalityHash 32B + quant_fingerprint"]:::teal
        ROOT["Nœud de préfixe partagé<br/>adaptateur 0 + blocs système"]:::teal
        ISO["Nœud isolé<br/>adaptateur 7 + blocs système"]:::teal
        MET["PrefixCacheMetrics (POD 64B)<br/>tokens hit/miss + évictions + blocs dma_pin"]:::teal
    end

    subgraph POOL["PagedKvPool (priorité OOM 48)"]
        B0["Bloc physique #12<br/>ref_count = 2 (partagé)"]
        B1["Bloc physique #19<br/>Queue privée (Req A)"]
        B2["Bloc physique #24<br/>Queue privée (Req B)"]
        B3["Bloc physique #31<br/>Bloc LoRA isolé (Req C)"]
    end

    R1 --> KEY
    R2 --> KEY
    R3 --> KEY
    KEY -->|"succès adaptateur 0"| ROOT
    KEY -->|"adaptateur 7 isolé"| ISO
    ROOT --> B0
    R1 --> B1
    R2 --> B2
    ISO --> B3
    RADIX --> MET
```

---

## 2. Pourquoi la pré-allocation contiguë gaspille 60–80 % de la VRAM

Les moteurs de serving statiques dimensionnent dès le départ le tampon de chaque requête à la longueur de contexte maximale du modèle (par exemple 4K ou 32K tokens). Le trafic réel mélange requêtes courtes, tours moyens et longs prompts occasionnels, si bien que la plupart des emplacements réservés restent vides jusqu'à la fin de la requête.

Même lorsqu'un allocateur dynamique demande les tailles exactes à l'arrivée, les temps de complétion variables creusent des trous non contigus dans la VRAM. Ces interstices ne peuvent pas servir de nouvelle séquence longue, entraînant un gaspillage combiné interne et externe de 60–80 %.

:::compare
@col bad Pré-allocation contiguë par séquence
- Réserve `max_seq_len` octets par requête même si la génération s'arrête après 128 tokens.
- Subit 60–80 % de gaspillage VRAM dû aux réservations de queue inutilisées et à la fragmentation variable.
- Recalcule séparément des prompts système identiques pour chaque requête utilisateur concurrente.
- Risque une corruption inter-locataires ou inter-précisions si les caches de préfixes ne hachent que les IDs de tokens.

@col good `PagedKvPool` + `PrefixRadixCache`
- Alloue paresseusement les pages physiques `PagedBlockId` à mesure que les tokens s'accumulent, éliminant la fragmentation externe.
- Partage les prompts système entre requêtes via des baux CoW `match_prefix_and_fork()` en O(1)/page.
- Isole les arêtes avec le 4-tuple `RadixEdgeKey` (`tokens`, `adapter_slot_id`, `ModalityHash` 32B, `quant_fingerprint`).
- Respecte `dma_pin_count` lors de l'éviction et marque les retours arrière épinglés comme différés via `FLAG_DEFERRED_REWIND`.
:::

---

## 3. Cycle de vie : succès de préfixe, fork CoW, validation et éviction sûre pour le DMA

Lorsqu'une requête arrive, `PrefixRadixCache::match_prefix_and_fork()` parcourt l'arbre radix une page complète de tokens à la fois. Chaque arête correspondante incrémente les compteurs de références et retourne un `PagedBlockLease` sans copier d'octets KV.

Si une requête entrante porte un `adapter_slot_id` LoRA différent, un `ModalityHash` multimodal différent ou un `KvBlockQuantDesc::quant_fingerprint()` différent, la correspondance s'arrête à la frontière. Cela garantit zéro empoisonnement KV inter-LoRA, inter-modalités ou inter-précisions.

```mermaid
sequenceDiagram
    autonumber
    participant Sched as ContinuousBatchScheduler
    participant Radix as PrefixRadixCache
    participant Table as PagedKvBlockTable
    participant Pool as PagedKvPool

    Sched->>Radix: match_prefix_and_fork(tokens, adapter_id, mm_hash, quant)
    alt Succès de préfixe (même 4-tuple RadixEdgeKey)
        Radix-->>Sched: PrefixMatchResult (matched_leases + node_id)
        Sched->>Table: attach_prefix_leases(matched_leases)
    else Défaut cache (nouvelle page de suffixe)
        Sched->>Pool: alloc_block() -&gt; PagedBlockLease
        Pool-->>Table: append_private_leases(new_leases)
    end
    Note over Radix,Pool: Après validation d'une page complète par prefill/decode :
    Sched->>Radix: insert_committed_prefix(page_key, lease)
    Radix->>Pool: mark_prefix_cached(block_id, true)
    Note over Radix,Pool: Sous pression mémoire (priorité OOM 8 en premier) :
    Pool-->>Radix: try_reclaim_oom_bytes(target_bytes)
    Radix->>Pool: can_evict_prefix_block(block_id)?
    alt active_seq_refs == 0 et dma_pin_count == 0
        Radix->>Pool: Libération de PagedBlockLease (rend le bloc au pool libre)
    else Épinglé par DMA
        Radix-->>Radix: eviction_blocked_by_dma_pin_total += 1
    end
```

---

## 4. Garanties opérationnelles et ordre d'éviction

:::steps
#### 1. Valider la disposition de quantification avant mise en cache
`KvBlockQuantDesc::dense_f32` impose un `page_size_tokens` puissance de deux ainsi que des nombres de têtes, dimensions de tête et couches non nuls. Son `quant_fingerprint()` sur 32 bits alimente directement `RadixEdgeKey`.

#### 2. Partager les blocs de préfixe en lecture seule avec des baux CoW
`PagedKvBlockTable::attach_prefix_leases()` enregistre `KvPageEntry::FLAG_SHARED_PREFIX` sur les entrées partagées. Appeler `cow_fork()` clone les baux pour les séquences qui divergent sans dupliquer les pages VRAM.

#### 3. Protéger les transferts DMA actifs contre l'éviction
`PagedBlockLease::acquire_dma_pin()` incrémente `dma_pin_count` pendant la durée d'un swap hôte ou d'un transfert désagrégé. `evict_lru_pages()` ignore tout nœud scellé par `RadixEvictionGuard` ou dont `dma_pin_count` est non nul.

#### 4. Récupérer le cache de préfixes avant de toucher aux pools actifs
Sous pression OOM, `PrefixRadixCache` (`OOM_PRIORITY = 8`) évince d'abord les pages feuilles LRU inactives. Les allocations actives de `PagedKvPool` (`OOM_PRIORITY = 48`) ne sont sollicitées qu'une fois la récupération des préfixes terminée.
:::

---

## 5. Référence des POD à disposition fixe et des constantes

:::details Matrice du pool KV et du cache de préfixes `synop-serve`
| Symbole | Taille / Valeur | Rôle / Garantie de disposition |
| :--- | :--- | :--- |
| `PagedBlockId` | `4` octets | Identifiant physique de page `u32` `#[repr(transparent)]` dans `PagedKvPool`. |
| `PageLeaseKind` / `KvQuantKind` | `1` octet chacun | Discriminants `#[repr(u8)]` de direction DMA et de précision KV. |
| `KvPageEntry` | `16` octets | Entrée de table de pages `#[repr(C)]` (`block_id`, `alloc_gen`, `filled_tokens`, `flags`, `swap_slot_id`). |
| `KvRewindReceipt` | `32` octets | Reçu de retour arrière spéculatif `#[repr(C)]` distinguant les pages épinglées immédiates vs différées. |
| `KvBlockQuantDesc` | `48` octets | Descripteur `#[repr(C)]` de disposition et quantification produisant `quant_fingerprint()`. |
| `SeqLayerReady` | `64` octets | Notification POD C99 pure `#[repr(C)]` remise à `ContinuousBatchScheduler`. |
| `PrefixCacheMetrics` | `64` octets (`align 8`) | Instantané `#[repr(C)]` sûr vis-à-vis des verrous : recherches, tokens hit/miss, évictions et blocs DMA-pin. |
| `PrefixRadixCache::OOM_PRIORITY` | `8` | Premier niveau d'éviction dans l'échelle de récupération OOM à 8 niveaux. |
| `PagedKvPool::OOM_PRIORITY` | `48` | Niveau de récupération ultérieur protégé tant que les pages de préfixe inactives n'ont pas été récupérées. |
:::
