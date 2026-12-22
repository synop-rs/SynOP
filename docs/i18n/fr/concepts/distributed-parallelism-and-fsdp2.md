# Parallélisme distribué, DeviceMesh et FSDP2

:::tldr
- **Objectif** | Composer de manière orthogonale l'entraînement distribué N-D et l'inférence à long contexte (`FSDP2`/`HSDP`, `TP`/`SP`, parallélisme de contexte `Ring` et `Ulysses`, parallélisme d'experts `MoE`, pipeline `1F1B`, `MagiSparse` CP) sur une abstraction unique `DeviceMesh` + `DTensor`.
- **Pipeline** | `DeviceMesh` -> `DTensor` (`Shard` / `Replicate` / `Partial`) -> `FullyShardedModel` (`fully_shard`) / `RingAttentionCp` / `UlyssesAllToAllCp` / `MoEAllToAllDispatcher` / `PipelineSchedule1F1B` -> `NcclCollectiveBackend` (`dlopen("libnccl.so.2")` dynamique) ou `InProcessCollectiveBackend`
- **Garantie** | Zéro dépendance SDK NCCL à la compilation, chemins résidents sur périphérique à 0 D2H pour `RingAttentionCp`, `UlyssesAllToAllCp` et le stockage périphérique `FSDP2`, ainsi qu'une parité complète sur 6 langages de programmation (`Rust`, `Python`, `TypeScript`, `C99/C++20`, `C#/Unity`, `Java 23`).
:::

---

## 1. Terminologie clé

- **Communication collective** : primitives de synchronisation multi-rangs — `AllReduce` (réduction globale), `AllGather` (rassemblement des fragments en tenseur complet), `ReduceScatter` (réduction et partitionnement), `AllToAll` (transposition tous-à-tous) et `Send/Recv` point à point.
- **`DeviceMesh` et `DTensor`** : `DeviceMesh` organise les GPU en une grille N-D (par ex. `[dp_replicate, dp_shard, cp, tp]`) avec des groupes de communicateurs par axe (`MeshAxisGroup`). `DTensor` suit le `Placement` par axe (`Shard(dim)`, `Replicate`, `Partial`) et automatise `redistribute()`.
- **Parallélisme 5D** :
  - **`FSDP2` / `HSDP`** : partitionne les paramètres, gradients et états d'optimiseur par $1/N_{\text{shard}}$ (`fully_shard`), en les rassemblant juste à temps pour le calcul.
  - **`TP` / `SP`** : découpe les couches linéaires par colonnes/lignes (`ColwiseParallelLinear`, `RowwiseParallelLinear`) et partitionne les activations de normalisation/dropout le long de la séquence.
  - **`CP` (Context Parallel)** : découpe les longues séquences entre GPU via `RingAttentionCp` (rotation en anneau KV + `sdpa` + `cascade_merge_lse`) ou `UlyssesAllToAllCp` (transposition séquence↔têtes par `AllToAll` + `sdpa`).
  - **`EP` (Expert Parallel)** et **`1F1B PP`** : distribue les experts MoE via `AllToAll` (`MoEAllToAllDispatcher`, `LatentMoEAllToAllDispatcher`) et borne les micro-lots en vol dans le pipeline à $\le P$ (`PipelineSchedule1F1B`).

---

## 2. Architecture et exécution

```mermaid
flowchart TD
    DM["DeviceMesh (groupes d'axes N-D)"]:::copper --> DT["DTensor (Shard / Replicate / Partial)"]:::copper
    DT --> FSDP["FSDP2 / HSDP (fully_shard)"]:::teal
    DT --> TP["TP / SP (Colwise · Rowwise)"]:::teal
    DT --> CP["CP (0 D2H) : RingAttentionCp · UlyssesAllToAllCp · MagiSparse"]:::teal
    DT --> EP["EP & PP : MoEAllToAll · LatentMoE · 1F1B"]:::teal
    FSDP & TP & CP & EP --> BACK["NcclCollectiveBackend (dlopen) / InProcessCollectiveBackend"]:::copper
```

## 3. Contraintes actuelles

- `RingAttentionCp`, `UlyssesAllToAllCp`, le stockage périphérique `FSDP2` et `TP` s'exécutent à 0 D2H sur périphérique ; l'empaquetage des paquets de `MoEAllToAllDispatcher` et l'accumulation de gradients de `PipelineSchedule1F1B` passent encore par des tampons hôtes.
- La validation NCCL multi-GPU réelle requiert $\ge 2$ GPU CUDA physiques et `libnccl.so.2` sur l'hôte ; les tests de parité CPU mono-machine s'exécutent sur `InProcessCollectiveBackend`.
