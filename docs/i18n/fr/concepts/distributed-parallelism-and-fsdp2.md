# Parallélisme distribué avec `DeviceMesh` et `FSDP2`

:::tldr
- **Problème résolu** | Les limites de `VRAM` lors de l'entraînement et de l'inférence de modèles géants, contextes très longs ou MoE clairsemés dépassant un seul GPU, ainsi que la complexité d'entrelacer groupes de communication et partitionnement de tenseurs entre `DP`, `FSDP`, `TP`, `CP`, `EP` et `PP`.
- **Conception unifiée** | `synop-dist` combine orthogonalement par axe **FSDP2/HSDP**, **Tensor/Sequence Parallel**, **Ring & Ulysses Context Parallel** (0-D2H), **MoE Expert Parallel**, **1F1B Pipeline Parallel** et **MagiSparse CP** au-dessus de la grille N-dimensionnelle **`DeviceMesh`** et de la spécification **`DTensor`** (`Shard`·`Replicate`·`Partial`).
- **Exécution · Langages supportés** | Charge `libnccl.so.2` dynamiquement via `dlopen` sans liaison SDK propriétaire (`NcclCollectiveBackend`), bascule automatiquement sur `InProcessCollectiveBackend` en CPU/test, et s'expose sous une API identique dans **6 langages hôtes (Rust·Python·TypeScript·C99/C++20·C#/Unity·Java 23)**.
:::

---

## 1. Terminologie essentielle à connaître

- **Communication collective (Collective Communication)** : opérations de base échangeant et réduisant des tenseurs entre plusieurs GPU (rangs).
  - **`AllReduce`** : somme (ou moyenne) les tenseurs de tous les rangs et distribue le même résultat à chacun (`DDP`, `Rowwise TP`).
  - **`AllGather`** : rassemble les fragments (shards) détenus par chaque rang pour reconstruire le tenseur complet (juste avant le forward `FSDP2`, restauration d'entrée `SP`).
  - **`ReduceScatter`** : somme les tenseurs tout en distribuant à chaque rang sa fraction respective (partitionnement des gradients en backward `FSDP2`).
  - **`AllToAll`** : chaque rang envoie un segment distinct à chaque rang destination en échange 1:1 (`Ulysses CP`, `MoE EP`).
  - **`Send / Recv (P2P)`** : transfert point à point d'activations ou de blocs KV entre rangs voisins (`Ring Attention CP`, pipeline `1F1B`).
- **`DeviceMesh` et `DTensor`** :
  - **`DeviceMesh`** : organise les GPU en une **grille N-dimensionnelle** telle que `(dp, tp)` ou `(dp_replicate, dp_shard, cp, tp)` et crée un groupe de communication indépendant (`MeshAxisGroup`) pour chaque axe.
  - **`DTensor`** : déclare le placement d'un tenseur global sur chaque axe du `DeviceMesh` via **`Placement::Shard(dim)`**, **`Placement::Replicate`** ou **`Placement::Partial`**, puis génère automatiquement les communications de conversion via `redistribute()`.
- **Les 5 axes de parallélisme (`5D Parallelism`)** :
  - **`DP` / `FSDP2` / `HSDP`** : parallélisme de données où **`FSDP2`** (ZeRO-3) partitionne paramètres, gradients et états d'optimiseur par $N$ et ne fait un `AllGather` que juste avant le calcul. **`HSDP`** est un hybride 2D shardant à l'intérieur du nœud (`dp_shard`) et répliquant entre nœuds (`dp_replicate`).
  - **`TP` (Tensor Parallel) & `SP` (Sequence Parallel)** : découpe les colonnes de sortie (`Colwise`) ou lignes d'entrée (`Rowwise`) des produits matriciels entre GPU, et partitionne les activations sur l'axe de séquence dans LayerNorm/Dropout afin d'éliminer la mémoire dupliquée.
  - **`CP` (Context Parallel)** : découpe les très longues séquences entre GPU pour l'attention. **`RingAttentionCp`** fait tourner les blocs KV en anneau en fusionnant par `LSE`, tandis que **`UlyssesAllToAllCp`** convertit le découpage de séquence en découpage de têtes via `AllToAll` pour appeler un FlashAttention local.
  - **`EP` (Expert Parallel)** : répartit les experts d'un modèle MoE entre GPU et achemine les tokens vers le bon GPU via `AllToAll`.
  - **`PP` (Pipeline Parallel, `1F1B`)** : répartit les couches par étages et suit l'ordonnancement `1 Forward – 1 Backward` pour borner le nombre de micro-lots simultanément présents en mémoire à $P$ (nombre d'étages).

---

## 2. Le problème et la conception distribuée N-dimensionnelle de SynOP

Implémenter chaque stratégie séparément entraîne deux goulots majeurs :
1. **Explosion combinatoire** : manipuler manuellement `world_rank` et les communicateurs NCCL dès qu'on associe `FSDP2`, `TP`, `Ring CP` et `MoE EP` multiplie les bugs.
2. **Blocs d'attente côté hôte** : rapatrier les tenseurs sur CPU (`.to_f32_vec`) avant/après la communication ou lors de la fusion d'attention neutralise la bande passante NVLink et le recouvrement calcul-communication.

Dans `synop-dist`, chaque primitive ne référence que des **noms d'axes du `DeviceMesh` (`"dp_shard"`, `"tp"`, `"cp"`, `"ep"`, `"pp"`)**, et les chemins périphérique de `RingAttentionCp`, `UlyssesAllToAllCp` et `FSDP2` s'exécutent en **0-D2H sur périphérique (`sdpa`·`cascade_merge_lse`·`permute_nd`)**.

| Axe de parallélisme | Types clés SynOP (`synop-dist`) | Communication principale | Gain mémoire / Effet |
| :--- | :--- | :--- | :--- |
| **Grille · Tenseur distribué** | `DeviceMesh`, `DTensor`, `Placement` | `redistribute()` | Regroupement automatique par axe N-D et conversion `Shard`/`Replicate`/`Partial` |
| **Données · Sharding (`dp`)** | `DdpGroup`, `FullyShardedModel` (`fully_shard`, `FSDP2`/`HSDP`) | `AllGather` + `ReduceScatter` | Paramètres/gradients/optimiseur divisés par $N_{\text{shard}}$ ; support de `ReshardAfterForward` et `CpuOffloadPolicy` |
| **Tenseurs · Séquence (`tp`)** | `ColwiseParallelLinear`, `RowwiseParallelLinear`, `TensorParallelMlp` | `AllReduce` ou `AllGather`/`ReduceScatter` (SP) | Partitionnement des poids et activations d'une même couche |
| **Contexte (`cp`)** | `RingAttentionCp`, `UlyssesAllToAllCp`, `MagiSparseCpEngine` | `send_recv_ring` ou `AllToAll` | **0-D2H sur périphérique** (`sdpa` + `cascade_merge_lse` + `permute_nd`) ; ignore les blocs KV futurs sous masque causal |
| **Experts (`ep`)** | `MoEAllToAllDispatcher`, `LatentMoEAllToAllDispatcher` | `AllToAll` (Dispatch + Combine) | Distribution des poids experts + compression latente (`LatentMoE`) réduisant le trafic jusqu'à 4× |
| **Pipeline (`pp`)** | `PipelineSchedule1F1B` (`Warmup → Steady 1F1B → Cooldown`) | Passation P2P entre étages | Garantit un nombre d'activations actives $\le P$ |

---

## 3. Architecture principale

:::cards
@card [Grille N-D · `DTensor`] `mesh.rs` · `dtensor.rs`
`DeviceMesh` crée des grilles de dimension arbitraire telles que `(dp_replicate, dp_shard, cp, tp)` et leurs sous-groupes par axe ; `DTensor` valide et exécute toutes les transitions `Placement`, y compris le sharding inégal (uneven sharding).

@card [Moteur FSDP2 · HSDP] `fsdp2.rs`
Fournit `FullyShardedModel`, équivalent au modèle `fully_shard` de PyTorch 2.x. Supporte la précision mixte (`MixedPrecisionPolicy`), la politique de re-sharding après forward (`ReshardAfterForwardPolicy`), le recouvrement asynchrone via `CommStreamPool`, la coalescence de seaux de gradients, l'accumulation `no_sync` et `CpuOffloadPolicy` optionnel.

@card [CP · TP · EP · PP sur périphérique] `parallel.rs` · `magisparse.rs`
Assemble de manière composable `RingAttentionCp` (rotation KV en anneau + `sdpa` + `cascade_merge_lse`), `UlyssesAllToAllCp` (`permute_nd` rang-5 + `AllToAll` + `sdpa`), `Colwise/RowwiseParallelLinear`, `MoEAllToAllDispatcher`/`LatentMoEAllToAllDispatcher`, `PipelineSchedule1F1B` et `MagiSparseCpEngine`.

@card [NCCL dynamique · Backend zéro SDK] `nccl_sys.rs` · `backend.rs`
Charge `libnccl.so.2` via `dlopen` à l'exécution pour remplir `NcclApiVTable`, sans en-têtes ni liaison statique NCCL à la compilation. En environnement local ou CI sans multi-GPU, `InProcessCollectiveBackend` offre la même interface `CollectiveBackend` pour valider la parité bit à bit.
:::

```mermaid
flowchart TD
    subgraph MESH["1. Grille N-dimensionnelle et spécification des tenseurs"]
        DM["DeviceMesh<br/>(dp_replicate × dp_shard × cp × tp × ep × pp)"]:::copper
        DT["DTensor (Placement : Shard · Replicate · Partial)"]:::copper
    end

    subgraph STRAT["2. Modules de parallélisme composables (synop-dist)"]
        FSDP["FSDP2 / HSDP (fully_shard)<br/>AllGather · ReduceScatter · Prefetch"]:::teal
        TP["Tensor / Sequence Parallel<br/>Colwise · Rowwise · SP"]:::teal
        CP["Context Parallel (0 D2H)<br/>RingAttentionCp · UlyssesAllToAllCp · MagiSparse"]:::teal
        EP["Expert & Pipeline Parallel<br/>MoEAllToAll · LatentMoE · 1F1B PP"]:::teal
    end

    subgraph BACK["3. Backend de communication collective dynamique (zéro SDK)"]
        NCCL["NcclCollectiveBackend<br/>dlopen(libnccl.so.2) + CommStreamPool"]:::copper
        INP["InProcessCollectiveBackend<br/>Validation de parité locale / CPU mono-nœud"]:::copper
    end

    DM --> DT --> FSDP & TP & CP & EP
    FSDP & TP & CP & EP --> NCCL & INP
```

---

## 4. Comparaison avec l'approche classique

:::compare
@col bad Gestion manuelle des groupes de communication + dépendance statique NCCL
- Chaque combinaison de `DDP`/`FSDP`/`TP`/`CP` oblige à disperser les calculs de rangs et créations de groupes dans le code du modèle.
- L'absence des SDK CUDA/NCCL sur la machine de build casse la compilation croisée et les binaires de test CPU-only.
- Rapatrier les tenseurs sur CPU dans les wrappers distribués fait chuter l'efficacité de mise à l'échelle multi-GPU.

@col good `DeviceMesh` SynOP + parallélisme composable 0-D2H + NCCL dynamique
- Tous les modules se combinent orthogonalement via les noms d'axes du `DeviceMesh` (`"dp_shard"`, `"tp"`, `"cp"`, `"ep"`, `"pp"`).
- La résolution de `libnccl.so.2` via `dlopen` maintient le principe d'**un binaire unique sans SDK propriétaire**, tout en validant numériquement chaque stratégie sur CPU avec `InProcessCollectiveBackend`.
- `RingAttentionCp`, `UlyssesAllToAllCp` et le chemin périphérique de `FSDP2` s'exécutent via `sdpa`, `cascade_merge_lse` et `permute_nd` **sans aller-retour hôte**.
:::

---

## 5. Flux d'exécution et interopérabilité 6 langages

:::steps
#### 1. Créer le `DeviceMesh` et nommer les axes
Initialisez `DeviceMesh` sur l'ensemble des GPU disponibles (ou rangs de test locaux), par exemple avec `mesh_shape = [2, 2]` et `dim_names = ["dp_shard", "cp"]`.

#### 2. Attacher `DTensor`, `fully_shard` ou les modules parallèles
Associez aux noms d'axes correspondants `FullyShardedModel` (`fully_shard`) pour le sharding de données, `ColwiseParallelLinear`/`RowwiseParallelLinear` pour les grandes couches linéaires, `RingAttentionCp` ou `UlyssesAllToAllCp` pour les séquences longues, et `MoEAllToAllDispatcher`/`LatentMoEAllToAllDispatcher` pour les MoE.

#### 3. Recouvrir les communications sur flux asynchrone et exécuter le pas
Utilisez `CommStreamPool` pour superposer le `AllGather` de l'unité suivante au calcul en cours, puis mettez à jour l'optimiseur avec le shard de gradient issu de `ReduceScatter`. Si besoin, `no_sync` accumule plusieurs micro-lots avant une synchronisation finale.

#### 4. Pilotage sous ABI identique dans 6 langages hôtes
`DeviceMesh`, `DTensor`, `FullyShardedModel` (FSDP2/HSDP), `MagiSparseDispatchPlan`, `ZigZagRingAttentionCp`, `ZeroBubblePpSchedule`, `DualPipeSchedule` et `AutoShardingPropagator` sont tous accessibles via l'ABI C99 (`synop_c_dist.h`) dans les 6 langages hôtes : **Rust · Python (`synop.dist`) · TypeScript (`synop-node`) · C99/C++20 (`synop/dist.hpp`) · C#/Unity (`SynOP.Dist`) · Java 23 (`rs.synop.dist`)**.
:::

---

## 6. Parallélisme spécialisé au-delà des LLM et sharding automatique

Outre le 5D classique orienté LLM (DP/TP/PP/CP/EP), `synop-dist` couvre la génération multimodale, la vision, le repliement protéique, le serving à grande échelle et la distribution automatique.

- **Entraînement et serving LLM nouvelle génération (`llm_parallel.rs`, `spmd.rs`)** :
  - **`ZigZagRingAttentionCp` & `HybridUlyssesRingCp` (0 D2H)** : propose l'anneau symétrique ZigZag `(i, 2P-1-i)` équilibrant à `1.0x` la charge FLOP sous masque causal, ainsi qu'un CP hybride 2D (USP) combinant `Ulysses` intra-nœud (NVLink) et `Ring` inter-nœud (IB).
  - **`Interleaved1F1BSchedule` · `ZeroBubblePpSchedule` (`ZB-H1/H2`) · `DualPipeSchedule`** : sépare la rétropropagation en dérivée d'entrée (`B`) et dérivée de poids (`W`) pour combler les bulles du pipeline ou chevauche F et B en bidirectionnel.
  - **`AsyncTensorParallelLinear` (0 D2H)** : recouvre le GEMM et `all_reduce_async` sur `CommStreamPool` par tuiles de sortie.
  - **`PdDisaggregationCoordinator` & `DpAttnEpFfnRouter`** : assure la séparation des pools Prefill/Decode en serving (transfert de KV paginé) et le routage hybride Attention-DP + MoE-EP.
  - **`SpmdEnv` & `TcpStore` + AMD `librccl.so`** : analyse les variables d'environnement `torchrun`/SLURM, fournit un rendez-vous clé-valeur TCP en Rust pur (`barrier`, échange `NcclUniqueId` de 128 B) et charge dynamiquement NVIDIA `libnccl.so.2` ainsi qu'AMD `librccl.so`.
- **Parallélisme spécifique aux domaines non-LLM (`domain_parallel.rs`, entièrement 0 D2H)** :
  - **Diffusion · Vidéo · Audio** : `CfgParallelExecutor` (exécution parallèle 2 rangs conditionné/non conditionné), `DistriFusionPatchCache` (réutilisation du cache du pas précédent + recouvrement `all_gather_async` en arrière-plan).
  - **Vision · VAE vidéo 3D · EDP scientifiques** : `SpatialHaloExchange` (échange en anneau P2P des seules tranches de bordure `halo_width` entre tuiles spatiales, padding à 0 sur les bords globaux).
  - **Repliement protéique (Pair `[B, L, L, C]`)** : `DynamicAxialParallelPair` (bascule shard ligne ↔ shard colonne par `AllToAll`, divisant par $1/P$ la mémoire $O(L^2)$).
  - **Multimodal · RLVR** : `ModalityMeshPlanner` (découpage en sous-grilles asymétriques par modalité) et `RolloutLearnerResharder` (re-sharding direct via `DTensor::redistribute` entre apprenant et workers de rollout).
- **Propagation automatique du sharding sur graphe (`auto_parallel.rs`)** : `AutoShardingPropagator` et `InterconnectCostModel` (modèle de bande passante/latence NVLink vs IB) propagent automatiquement les `Placement` sur les nœuds SSA (`MatMul`, `Elementwise`, `Softmax`, `LayerNorm`, `Attention`, `ConvSpatial`) et n'insèrent `AllGather`/`AllReduce`/`ReduceScatter`/`AllToAll`/`HaloExchange` qu'aux points de coût minimal.

---

## 7. Limites actuelles et points d'attention

- **Chemin de retour de `PipelineSchedule1F1B::execute_1f1b`** : `RingAttentionCp`, `ZigZagRingAttentionCp`, `HybridUlyssesRingCp`, `UlyssesAllToAllCp`, `MoEAllToAllDispatcher`, `AsyncTensorParallelLinear`, le chemin périphérique de `FSDP2`, `CfgParallelExecutor`, `DistriFusionPatchCache`, `SpatialHaloExchange` et `DynamicAxialParallelPair` prennent tous en charge l'exécution 0-D2H sur périphérique. Seuls le retour hôte `Vec<Vec<Vec<f32>>>` de `PipelineSchedule1F1B::execute_1f1b` et le mode `CpuOffloadPolicy::PinnedHost` de `FSDP2` transitent intentionnellement par la mémoire hôte.
- **Conditions de validation matérielle NCCL/RCCL multi-GPU** : les tests de cohérence à 4 rangs sur `InProcessCollectiveBackend` (21 suites) s'exécutent et se valident sur CPU, mais la validation réelle de `NcclCollectiveBackend` sur NVLink/PCIe ou multi-nœud requiert au moins 2 GPU physiques et la présence de `libnccl.so.2` (ou `librccl.so`) sur l'hôte.

---

:::details Spécification d'implémentation (volume de communication · complexité mémoire · cycle de vie `FSDP2`)
**1. Caractéristiques mémoire et communication par stratégie** (nombre de paramètres $\Psi$, longueur de séquence $S$, dimension cachée $D$, lot $B$, taille d'axe $N$) :

| Stratégie | Mémoire des paramètres | Mémoire activations / KV | Volume de communication principal par couche ou pas |
| :--- | :--- | :--- | :--- |
| **`DDP`** | $\Psi$ (répliqué) | $O(B/N)$ | `AllReduce` par pas : $2\Psi$ |
| **`FSDP2` (ZeRO-3)** | $\Psi / N$ | $O(B/N)$ | `AllGather` + `ReduceScatter` par pas : $3\Psi$ (avec re-sharding) |
| **`TP` + `SP` / `AsyncTP`** | $\Psi / N$ | $O(S/N)$ | `AllGather` + `ReduceScatter` par couche : $4 B S D$ (`AsyncTP` recouvre par tuiles) |
| **`ZigZagRing` / `2D Hybrid CP`** | — | KV $O(S/N)$ | Équilibrage causal 1.0x / `Ulysses` intra-nœud × `Ring` inter-nœud |
| **`MoE EP` (0 D2H)** | Experts $\Psi_E / N$ | Tokens Top-$k$ | `AllToAll` Dispatch + Combine : $2 k B S D$ (`LatentMoE` réduit d'un facteur $r/D$) |
| **`ZeroBubble` / `DualPipe PP`** | $\Psi / P$ | Micro-lots actifs $\le P$ | Minimise les bulles par séparation `B`/`W` ou recouvrement bidirectionnel |
| **`CFG` / `DistriFusion` / `Halo` / `DAP`** | Variable selon le domaine | Tuiles / Pair $1/N$ | Tranches de bordure `halo` ou 1× `AllToAll`/`AllGather` |

**2. Cycle de vie d'un pas `FSDP2` (`FullyShardedModel`)** :
1. **Prefetch `AllGather`** : reconstruit les paramètres de la prochaine unité shardée via `CommStreamPool` (cast du maître FP32 vers le dtype de calcul de `MixedPrecisionPolicy`).
2. **Forward** : exécute le forward de l'unité avec les poids restaurés ; si `ReshardAfterForwardPolicy::Always`, libère aussitôt pour récupérer la VRAM.
3. **Backward + `ReduceScatter`** : relance un `AllGather` juste avant le backward si nécessaire → calcule les gradients locaux → chaque rang ne conserve que son shard de gradient via `ReduceScatter`.
4. **Sharded Optimizer Step** : exécute `adamw_step` sur GPU pour `ShardStorage::Device`, ou met à jour le maître FP32 sur hôte pour `ShardStorage::HostOffload`.
:::
