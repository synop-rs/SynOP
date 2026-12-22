# `PagedKvPool` et `PrefixRadixCache`

:::tldr
- **Problème résolu** | Lorsqu'un serveur d'inférence LLM ou multimodal préalloue un cache KV contigu de longueur maximale par requête, 60 à 80 % de la VRAM est gaspillée en réservations inutilisées et fragmentation externe. S'y ajoutent le recalcul redondant des prompts système, la contamination de cache entre LoRA/modalités/quantifications et les plantages par éviction de pages en cours de DMA.
- **Architecture unifiée** | `synop-serve` sépare le pool de blocs physiques (`PagedKvPool`, priorité OOM `48`) de la table de pages logiques (`PagedKvBlockTable`, `KvPageEntry` de 16 o) et associe `PrefixRadixCache` (priorité OOM `8`) à clé d'isolation quadruple (`RadixEdgeKey`) ainsi qu'à un pool d'états récurrents hybrides (`PagedStatePool`) afin de garantir le partage CoW zéro-copie et l'éviction sûre vis-à-vis du DMA.
- **Support runtime et langages** | Frontière strictement dédiée à l'inférence (`synop-serve`), 9 dispositions KV (`FP8` / `INT4` / `MLA` / **TurboQuant 3 et 4 bits par rotation orthogonale + QJL**), retour arrière pour décodage spéculatif (`KvRewindReceipt`), transfert Prefill-Decode découplé (`DisaggregatedKvTransferPort`) et parité sur 6 langages : **Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23**.
:::

---

## 1. Terminologie essentielle

- **Cache KV (Key-Value Cache)** : tampon stocké en mémoire GPU conservant les vecteurs Key et Value d'attention des jetons précédents pour éviter de les recalculer durant le décodage autorégressif. Sur longs contextes et grands lots, le cache KV occupe souvent davantage de VRAM que les poids du modèle.
- **Fragmentation interne / externe** : réserver pour chaque requête un tampon contigu de taille `max_seq_len` génère de l'espace inutilisé à l'intérieur des blocs courts (**fragmentation interne**) et des trous non contigus créés par les fins de requêtes décalées (**fragmentation externe**), déclenchant un OOM bien avant la saturation réelle.
- **Mémoire KV paginée (façon PagedAttention)** : sur le modèle de la mémoire virtuelle d'un OS, l'ordre logique des jetons est projeté de façon non contiguë sur des **blocs physiques** de taille fixe (`PagedBlockId`). Comme les blocs ne sont alloués qu'à mesure que la séquence s'allonge, la fragmentation externe disparaît.
- **Cache de préfixes par arbre radix (`PrefixRadixCache`)** : structure indexant en arbre les préfixes partagés entre requêtes (prompt système, documents RAG communs) afin de réutiliser les KV sans copie en incrémentant simplement leur compteur de références (**bail Copy-on-Write**).
- **Épinglage DMA (`dma_pin_count`)** : compteur empêchant un bloc physique d'être évincé (LRU) ou recyclé lors d'un rollback tant que le matériel le lit directement pendant un transfert Prefill-Decode découplé (RDMA/NVLink) ou un déchargement hôte.
- **État récurrent hybride (`PagedStatePool`)** : les modèles Mamba/SSM et à attention linéaire maintiennent un état caché de taille fixe au lieu d'un KV par jeton. Le décodage spéculatif et les embranchements (*beam*/*tree*) exigent eux aussi un mécanisme de cliché/fork CoW pour cet état récurrent.

---

## 2. Problèmes rencontrés et approche de SynOP

En production, la gestion du cache KV échoue typiquement sur 4 fronts :

1. **60 à 80 % de VRAM perdue par préallocation contiguë** : bloquer un tampon de 32K jetons pour une requête n'en générant que 128 réduit drastiquement la taille de lot concurrente.
2. **Prefill redondant sur les prompts système identiques** : des centaines d'utilisateurs partageant les mêmes consignes ou schémas d'outils déclenchent à chaque fois un calcul complet du préfixe, dégradant le TTFT (*Time To First Token*).
3. **Contamination croisée des caches ne hachant que les IDs de jetons** : deux requêtes ayant exactement les mêmes jetons texte mais différant par leur adaptateur LoRA, leur entrée image/audio (`ModalityHash`) ou leur format de quantification KV (`FP8`/`INT4`/`MLA`/`TurboQuant3Bit`/`TurboQuant4Bit`) produisent des sorties totalement différentes. Réutiliser leur cache entraîne une **corruption silencieuse des réponses**.
4. **Use-After-Free pendant les transferts asynchrones ou rollbacks** : libérer un bloc sans vérifier son épinglage alors qu'un worker Prefill transfère la page par DMA vers un worker Decode, ou que le décodage spéculatif rejette des jetons brouillons (`truncate_to_tokens`), entraîne lectures invalides et plantages.

SynOP élimine ces risques grâce à 4 mécanismes dans `synop-serve` :
- **Séparation logique / physique** : une table d'entrées `KvPageEntry` de 16 octets combinée à `PagedKvPool` alloue paresseusement des pages de taille fixe.
- **Isolation par 4-uplet `RadixEdgeKey`** : dès que l'un des éléments `(page_tokens, adapter_slot_id, ModalityHash 32 o, quant_fingerprint)` diffère, la correspondance de préfixe est interrompue.
- **Hiérarchie de récupération OOM à deux niveaux** : sous pression mémoire, `PrefixRadixCache` inactif (`OOM_PRIORITY = 8`) est récupéré en premier ; `PagedKvPool` actif (`OOM_PRIORITY = 48`) est protégé jusqu'au dernier moment.
- **Épinglage DMA RAII + rollback différé** : `RadixEvictionGuard` et `dma_pin_count` verrouillent les blocs en transfert ; si un rollback survient sur une page épinglée, celle-ci n'est pas libérée immédiatement mais marquée `FLAG_DEFERRED_REWIND` pour être récupérée dès la fin du transfert.

---

## 3. Architecture principale

:::cards
- **`PagedKvPool` (`core/kv.rs`)** | Pool de pages physiques fondé sur `PagedBlockId` (4 o, `OOM_PRIORITY = 48`). Gère 9 dispositions KV (`UnquantizedDense`, `FP8(E4M3/E5M2/FNUZ)`, `INT4(Sym/Asym)`, `MlaCompressedLatent`, **`TurboQuant3Bit` · `TurboQuant4Bit`**), `dma_pin_count` et `ref_count`
- **`PagedKvBlockTable` et `KvPageEntry`** | Entrée logique→physique `#[repr(C)]` de 16 o. Prend en charge `cow_fork()` zéro-copie et `truncate_to_tokens()` pour le décodage spéculatif (retourne un reçu `KvRewindReceipt` de 32 o)
- **`PrefixRadixCache` (`core/prefix_radix.rs`)** | Arbre de préfixes partagés fondé sur le 4-uplet `RadixEdgeKey` (`OOM_PRIORITY = 8`). Fork de bail CoW en $O(1)$ par page, `RadixEvictionGuard` et snapshot `PrefixCacheMetrics` de 64 o
- **Couches d'extension serving (`state_and_online.rs`, `disagg.rs`, `offload_kv.rs`)** | `PagedStatePool` pour SSM hybrides, `DisaggregatedKvTransferPort` pour Prefill-Decode découplé, `OffloadedSparseKvPrefetcher` pour préchargement hôte et `MultiLoraBatchDispatcher`
:::

```mermaid
flowchart TD
    R1["Requête A (adapter 0, même prompt système)"]:::copper
    R2["Requête B (adapter 0, même prompt système)"]:::copper
    R3["Requête C (adapter 7 LoRA, même texte)"]:::copper
    KEY["4-uplet RadixEdgeKey : tokens + adapter_id + mm_hash + quant_fp"]:::teal
    ROOT["Nœud partagé (adapter 0)"]:::teal
    ISO["Nœud isolé (adapter 7)"]:::slate
    B0["Bloc physique #12 (ref_count = 2 partagé)"]:::copper
    B1["Bloc physique #19 (dédié Requête A)"]:::slate
    B2["Bloc physique #24 (dédié Requête B)"]:::slate
    B3["Bloc physique #31 (isolé LoRA Requête C)"]:::slate

    R1 --> KEY
    R2 --> KEY
    R3 --> KEY
    KEY --> ROOT
    KEY --> ISO
    ROOT --> B0
    R1 --> B1
    R2 --> B2
    ISO --> B3
```

---

## 4. Différences par rapport à l'approche classique

:::compare
- **Préallocation contiguë / hachage simple des jetons** | Réserver `max_seq_len` par requête gaspille 60 à 80 % de VRAM. Les prompts système sont recalculés à chaque requête et comparer uniquement les IDs de jetons expose à un mélange de KV entre adaptateurs LoRA, modalités ou précisions différentes.
- **`PagedKvPool` + `PrefixRadixCache`** | Alloue uniquement le nombre de blocs fixes réellement nécessaires, éliminant la fragmentation externe. Le 4-uplet `RadixEdgeKey` isole strictement locataires, modalités et quantification, tandis que `dma_pin_count` et les priorités OOM (`8` vs `48`) garantissent une éviction et un rollback sûrs.
:::

---

## 5. Flux d'exécution et correspondance sur 6 langages

:::steps
1. **Validation de la quantification et empreinte** : `KvBlockQuantDesc` (48 o) vérifie que `page_size_tokens` est une puissance de 2 et calcule l'empreinte `quant_fingerprint()` de 32 bits. La sélection de `KvBlockQuantDesc::turboquant_3bit()` ou `turboquant_4bit()` vérifie également la contrainte de puissance de 2 sur `head_dim` et attribue une empreinte dédiée — avec 0 octet de métadonnées min/max par bloc (`13 824 o` / `17 920 o` par page pour `16×8×128`, soit une compression de `~4,74×` / `~3,66×` par rapport au FP16) — garantissant une isolation stricte vis-à-vis des pages de préfixes FP16/FP8 existantes.
2. **Recherche de préfixe et fork zéro-copie** : `PrefixRadixCache::match_prefix_and_fork()` descend l'arbre avec le 4-uplet `RadixEdgeKey` et attache les pages correspondantes avec `FLAG_SHARED_PREFIX` en incrémentant uniquement le compteur de références de `PagedBlockLease` sans copier le KV.
3. **Allocation et validation des nouvelles pages** : seul le suffixe manquant reçoit de nouveaux blocs via `PagedKvPool::alloc_block()` ; dès qu'une page est pleine, `insert_committed_prefix()` la publie dans l'arbre radix.
4. **Rollback, transfert découplé et éviction OOM** : en cas de rejet spéculatif, `truncate_to_tokens()` récupère immédiatement (ou en différé après désépinglage) les blocs de queue. En mode Prefill-Decode découplé, `DisaggregatedKvTransferPort` maintient `dma_pin_count` élevé pendant le transfert ; sous pression OOM, `PrefixRadixCache` (`OOM_PRIORITY = 8`) évince d'abord les pages feuilles inactives ayant un épinglage nul.
5. **Appels équivalents dans 6 langages** : `PagedKvPool`, `PrefixRadixCache`, `PagedKvBlockTable`, `KvBlockQuantDesc` et `ContinuousBatchScheduler` sont pilotables à l'identique via l'ABI C99 (`synop_c_serve.h`) en **Rust · Python (`synop.serve`) · TypeScript (`synop-node`) · C99/C++20 (`synop/serve.hpp`) · C#/Unity (`SynOP.Serve`) · Java 23 (`rs.synop.serve`)**.
:::

```mermaid
sequenceDiagram
    autonumber
    participant Sched as ContinuousBatchScheduler
    participant Radix as PrefixRadixCache
    participant Table as PagedKvBlockTable
    participant Pool as PagedKvPool

    Sched->>Radix: match_prefix_and_fork(tokens, adapter_id, mm_hash, quant_fp)
    alt Succès de préfixe (même 4-uplet RadixEdgeKey)
        Radix-->>Sched: PrefixMatchResult (matched_leases + node_id)
        Sched->>Table: attach_prefix_leases(matched_leases)
    else Défaut de cache (nouveau suffixe)
        Sched->>Pool: alloc_block()
        Pool-->>Table: append_private_leases(new_leases)
    end
    Sched->>Radix: insert_committed_prefix(page_key, lease)
    Radix->>Pool: mark_prefix_cached(block_id, true)
    Pool-->>Radix: try_reclaim_oom_bytes(target_bytes) [priorité OOM 8]
    alt active_seq_refs == 0 and dma_pin_count == 0
        Radix->>Pool: Libération de PagedBlockLease (retour au pool libre)
    else Épinglage DMA actif
        Radix-->>Radix: eviction_blocked_by_dma_pin_total += 1
    end
```

---

## 6. Limites actuelles et points d'attention

- **Alignement sur la frontière de page** : `PrefixRadixCache` ne publie et partage que des **pages complètes de taille fixe (`page_size_tokens`)**. Les derniers jetons incomplets en fin de séquence ne sont pas partagés et restent dans le bloc privé de chaque requête.
- **Backend de transfert découplé** : l'implémentation par défaut `InProcessKvTransferBackend` dans `exec/disagg.rs` est destinée à valider les transferts inter-pools sur une même machine ou un même processus. Un déploiement multi-nœud réel sur RDMA ou NVLink-over-IB doit brancher une implémentation dédiée du trait `KvTransferBackend`.
- **Latence de déchargement hôte** : si des pages déchargées sur l'hôte CPU via `OffloadedSparseKvPrefetcher` ne sont pas rapatriées en avance par `schedule_lookahead_prefetch()`, la latence de transfert PCIe sera directement exposée à l'étape d'attention suivante.

---

:::details Spécification d'implémentation (POD à disposition fixe, constantes et types clés)

| Symbole | Taille / Valeur | Rôle et garanties de disposition mémoire |
| :--- | :--- | :--- |
| `PagedBlockId` | `4 o` | Identifiant de page physique `#[repr(transparent)]` `u32` dans `PagedKvPool` |
| `PageLeaseKind` / `KvQuantKind` | `1 o` chacun | Discriminants `#[repr(u8)]` de direction DMA et des 9 formats `KvQuantKind` (`Dense`, 3 `FP8`, 2 `INT4`, `MLA`, `TurboQuant3Bit`, `TurboQuant4Bit`) |
| `KvPageEntry` | `16 o` | Entrée de table de pages `#[repr(C)]` (`block_id`, `alloc_gen`, `filled_tokens`, `flags`, `swap_slot_id`) |
| `KvRewindReceipt` | `32 o` | Reçu de rollback spéculatif suivant les pages récupérées immédiatement ou en `FLAG_DEFERRED_REWIND` |
| `KvBlockQuantDesc` | `48 o` | Descripteur `#[repr(C)]` de disposition et quantification calculant `quant_fingerprint()` (incluant les constructeurs `turboquant_3bit` / `turboquant_4bit`) |
| `SeqLayerReady` | `64 o` | Notification POD C99 pure `#[repr(C)]` transmise à `ContinuousBatchScheduler` |
| `PrefixCacheMetrics` | `64 o` (`align 8`) | Instantané des requêtes, jetons trouvés/manqués, évictions et blocages par épinglage DMA |
| `PrefixRadixCache::OOM_PRIORITY` | `8` | Récupère prioritairement les pages de préfixes inactives dans l'échelle de reprise OOM |
| `PagedKvPool::OOM_PRIORITY` | `48` | Protège les blocs des séquences actives tant que les préfixes n'ont pas été récupérés |
| `PagedStatePool` | — | Gestion des clichés, rollbacks et forks CoW d'états récurrents SSM / attention linéaire hybrides |
:::
