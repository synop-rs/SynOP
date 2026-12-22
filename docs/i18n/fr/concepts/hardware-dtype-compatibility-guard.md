# Garde de compatibilité DType matériel · CUDA · NCCL et négociation de cluster hétérogène

:::tldr
- **Problème résolu** | Pour un même code de modèle, la prise en charge de `BF16`, `FP8`, `NVFP4` et `FP64` varie selon la génération de GPU (Volta, Ampere, Ada, Hopper, Blackwell, ROCm, Metal), la version du toolkit CUDA, la version de NCCL et la composition hétérogène du cluster, ce qui provoque `CUDA_ERROR_INVALID_PTX`, `ncclInvalidArgument` ou une corruption numérique silencieuse.
- **Architecture unifiée** | Au-dessus de `GpuArchProfile` + `RuntimeSystemProfile` (architecture SM, versions CUDA et NCCL) dans la HAL, `DTypeCompatibilityResolver` valide séparément le DType de calcul (`resolved_compute`) et le DType de transport collectif (`resolved_collective_wire`) ; sur un cluster hétérogène, `negotiate_cluster_dtype()` calcule le plus grand DType commun à tous les rangs ainsi que le rang goulot d'étranglement.
- **Support runtime et politiques** | Deux politiques sont sélectionnables : `DTypeFallbackPolicy::AutoFallback` (repli sûr + recommandation de `GradScaler` et rapport de diagnostic) et `StrictError` (blocage immédiat avant tout appel de noyau ou de NCCL). L'exécution de bout en bout en `BF16`/`FP16` est prise en charge dans `tensor_core_cpu.rs` et `synop-dist`.
:::

---

## 1. Terminologie essentielle

- **Capacité de calcul SM (`sm_XY`)** : identifiant de génération du jeu d'instructions matériel (ISA) d'un GPU NVIDIA. Par exemple : Volta (V100) est `sm_70`, Turing (T4/RTX 20) est `sm_75`, Ampere (A100/RTX 30) est `sm_80`/`sm_86`, Ada Lovelace (RTX 40/6000 Ada) est `sm_89`, Hopper (H100/H200) est `sm_90`, Blackwell datacenter (B100/B200) est `sm_100` et Blackwell station de travail (RTX 5090/DGX Spark) est `sm_120`.
- **DType de calcul (`Compute DType`) vs DType de transport collectif (`Collective Wire DType`)** : le DType de calcul est le type de données utilisé par les noyaux de multiplication matricielle et d'attention sur les Tensor Cores ; le DType de transport collectif est celui transféré sur NVLink/InfiniBand par `AllReduce`, `AllGather` et `ReduceScatter`. Même si un GPU prend en charge le calcul `FP8`, un NCCL trop ancien sur l'hôte empêche d'utiliser `FP8` sur le bus collectif.
- **`GradScaler` (mise à l'échelle dynamique de la perte)** : le format `FP16` possède un exposant de 5 bits (plage $6.1 \times 10^{-5} \sim 6.55 \times 10^4$), ce qui expose les petits gradients au sous-dépassement vers 0. Lors d'un repli de `BF16` (exposant de 8 bits, même plage que `FP32`) vers `FP16`, il faut activer un `GradScaler` qui multiplie la perte par une grande constante avant la rétropropagation puis ramène l'échelle avant le pas de l'optimiseur afin d'éviter la divergence.
- **Cluster hétérogène (Heterogeneous Cluster)** : configuration d'entraînement distribué réunissant au sein d'un même job des nœuds dotés de générations de GPU différentes (p. ex. H100 + A100, Ada + Volta) ou de versions CUDA/NCCL différentes. Un contrôle local par rang peut réussir individuellement tout en provoquant une panne immédiate au premier collectif à cause d'une incohérence de DType entre rangs.

---

## 2. Problèmes rencontrés et approche de SynOP

En environnement multi-GPU et multi-cluster réel, les collisions de DType surviennent principalement selon 5 scénarios :

1. **Exécution `BF16` sur Volta/Turing ou anciens Apple Silicon** : `sm_70`/`sm_75` et Apple M1/M2 ne disposent pas d'instructions matérielles `BF16` natives, ce qui déclenche `CUDA_ERROR_INVALID_PTX` au lancement du noyau ou bascule vers une émulation logicielle lente.
2. **Demande `FP8` sur Ampere/CDNA2** : `sm_80` (A100) et AMD MI250 (`gfx90a`) ne possèdent pas de Tensor Cores `FP8`.
3. **Matériel compatible mais toolkit trop ancien** : même sur Ada (`sm_89`) ou Hopper (`sm_90`), CUDA `< 11.8` ne peut pas compiler le PTX `FP8` ; même sur Blackwell (`sm_100`/`sm_120`), CUDA `< 12.8` ne peut pas exécuter les instructions MMA `NVFP4` avec facteurs d'échelle par bloc.
4. **Calcul `FP8` pris en charge mais `NCCL < 2.24`** : NCCL prend en charge nativement les collectifs `ncclFloat8e4m3`/`ncclFloat8e5m2` à partir de la version `2.24`. Passer des tenseurs `FP8` bruts à une version antérieure arrête l'entraînement avec `ncclInvalidArgument`.
5. **Incohérence de rangs sur cluster hétérogène** : si le rang 0 (H100) reste en `FP8` pendant que le rang 1 (A100) se replie localement en `BF16`, les tailles d'octets d'`AllGather`/`AllReduce` divergent et provoquent un blocage (`deadlock`) ou une corruption mémoire.

SynOP bloque ces défaillances grâce à une **garde préalable en 3 étapes** exécutée avant le lancement des noyaux :
1. La couche HAL (`crates/synop-hal/src/core/types.rs`) identifie précisément les capacités matérielles SM/ROCm/Metal/CPU via `GpuArchProfile`.
2. `RuntimeSystemProfile` associe à `GpuArchProfile` la version effective du toolkit (`toolkit_version`, CUDA/ROCm) et celle de NCCL (`nccl_version`, via `NcclApiVTable::version_tuple()`).
3. `DTypeCompatibilityResolver` (`crates/synop-dist/src/dtype_compat.rs`) évalue **séparément le DType de calcul et le DType de transport collectif** pour un rang unique (`resolve_rank`, `resolve_nvfp4`) ou l'ensemble du cluster (`negotiate_cluster_dtype`), puis applique la politique `AutoFallback` ou `StrictError`.

---

## 3. Architecture principale

:::cards
- **RuntimeSystemProfile** | Encapsule `GpuArchProfile` (SM, ROCm, Metal, CPU), `toolkit_version` (CUDA/ROCm) et `nccl_version` dans une empreinte système immuable
- **Résolution séparée calcul / collectif (`resolve_rank`)** | Vérifie indépendamment `resolved_compute` et `resolved_collective_wire` afin de conserver le calcul en `FP8` et le transport en `BF16` lorsque `NCCL < 2.24`
- **Négociation de cluster hétérogène (`negotiate_cluster_dtype`)** | Parcourt les profils de tous les rangs pour déterminer le plus grand DType commun et retourner `bottleneck_rank` ainsi que `DTypeConflictReason` dans un rapport de diagnostic
- **Noyaux de réorganisation agnostiques au DType** | `permute_nd`, `slice_dim`, `cat_dim` et `index_select` dans `tensor_core_cpu.rs` ainsi que les tampons de communication de `synop-dist` s'appuient dynamiquement sur `elem_bytes` et `input.dtype()` pour garantir la traversée native de `BF16`/`FP16`
:::

```mermaid
flowchart TD
    REQ["DType demandé (BF16 / FP8 / NVFP4 / FP64)"]:::copper
    PROF["RuntimeSystemProfile (GpuArchProfile + CUDA + NCCL)"]:::copper
    COMP{"Calcul pris en charge par matériel + toolkit ?"}:::teal
    WIRE{"Transport pris en charge par NCCL / collectifs ?"}:::teal
    POL1{"Politique de repli"}:::slate
    FB1["Repli sûr (BF16→F16+GradScaler / FP8→BF16 / F64→F32)"]:::teal
    ERR["Erreur immédiate avant exécution de noyau"]:::slate
    OK["Validé (resolved_compute == resolved_wire)"]:::copper
    SPLIT["Validé en mode séparé (calcul FP8 / transport BF16)"]:::copper
    CLUST["Cluster hétérogène : negotiate_cluster_dtype (plus grand commun + bottleneck_rank)"]:::copper

    REQ --> PROF
    PROF --> COMP
    COMP -- "Oui" --> WIRE
    COMP -- "Non" --> POL1
    POL1 -- "AutoFallback" --> FB1
    POL1 -- "StrictError" --> ERR
    WIRE -- "Oui" --> OK
    WIRE -- "NCCL < 2.24" --> SPLIT
    FB1 --> CLUST
    OK --> CLUST
    SPLIT --> CLUST
```

---

## 4. Différences par rapport à l'approche classique

:::compare
- **Frameworks classiques (échec implicite)** | Après avoir spécifié `dtype=torch.float8_e4m3fn` ou `bfloat16`, l'erreur n'apparaît que tardivement lors du lancement du noyau ou de l'appel NCCL (`CUDA_ERROR_INVALID_PTX`, `ncclInvalidArgument`). Sur cluster hétérogène, un repli local indépendant par rang risque de bloquer définitivement la communication.
- **SynOP `DTypeCompatibilityResolver`** | Croise `GpuArchProfile × CUDA × NCCL` avant toute exécution de noyau ou de collectif afin de figer séparément les DTypes de calcul et de transport. Lors d'un repli `BF16→F16`, le rapport structuré expose `recommend_grad_scaler=true` et le `bottleneck_rank`.
:::

---

## 5. Flux d'exécution

:::steps
1. **Collecte du profil système par rang** : chaque rang construit son `RuntimeSystemProfile` à partir de `DeviceCapabilitiesSummary`, de la version du toolkit CUDA/ROCm et du tuple de version retourné par `NcclApiVTable::probe_and_load()`.
2. **Résolution locale ou négociation globale** : sur un nœud unique, appelez `DTypeCompatibilityResolver::resolve_rank(&profile, requested, policy)` ; sur un environnement multi-GPU ou multi-nœud hétérogène, rassemblez les profils via `TcpStore` puis appelez `negotiate_cluster_dtype(&profiles, requested, policy)`.
3. **Application de la politique et activation de `GradScaler`** : sous `StrictError`, toute incompatibilité interrompt l'exécution avant le début de l'entraînement. Sous `AutoFallback`, configurez la précision de calcul du modèle avec `report.resolved_compute`, celle des tampons collectifs `FSDP2`/`Ring`/`AllToAll` avec `report.resolved_collective_wire`, et activez la mise à l'échelle de perte si `report.recommend_grad_scaler == true`.
4. **Guides conceptuels associés** : la structure binaire des formats quantifiés (FP8, NVFP4, Q4_0) est détaillée dans [Quantification et déterminisme Philox](quantization-and-philox-determinism.html), et l'architecture de communication distribuée 5D/domaine protégée par cette garde est décrite dans [Parallélisme distribué, DeviceMesh et FSDP2](distributed-parallelism-and-fsdp2.html).
:::

---

## 6. Limites actuelles et points d'attention

- **Couverture sur matériel hétérogène physique** : les 9 générations/scénarios hétérogènes de `DTypeCompatibilityResolver` ainsi que l'exécution distribuée `BF16`/`FP16` de bout en bout sont validés par des tests sur `InProcessCollectiveBackend` CPU et matrice de profils (`crates/synop-dist/tests/dtype_compat_and_bf16_suite.rs`). Une validation NCCL supplémentaire sur nœud hétérogène physique (p. ex. H100 + A100 co-installés) reste recommandée sur le matériel cible.
- **Exécution `BF16`/`FP16` des noyaux CPU** : les noyaux de réorganisation mémoire de `synop-compute` (`permute_nd`, `slice_dim`, `cat_dim`, `index_select`) copient nativement toutes les largeurs d'octets, tandis que `sdpa` et `cascade_merge_lse` accumulent en interne en `F32` sur CPU avant de reconvertir vers le `dtype` d'origine. Certains noyaux CPU spécialisés (`universal_cpu.rs`, `specialized_cpu.rs`, `optim_cpu.rs`) restent réservés à `F32` et nécessitent une exécution GPU ou un `cast` explicite.

---

:::details Spécification d'implémentation (matrice de compatibilité DType par matériel, toolkit et NCCL)

| Architecture / Backend | `FP16` | `BF16` | `FP8 (E4M3/E5M2)` | `NVFP4` | `FP64` | Repli par défaut et code de diagnostic |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **NVIDIA Volta (`sm_70`) / Turing (`sm_75`)** | Oui | Non | Non | Non | Oui | `BF16 → F16` (`HardwareLacksBf16`, `recommend_grad_scaler=true`) |
| **NVIDIA Ampere (`sm_80` / `sm_86`)** | Oui | Oui | Non | Non | Oui | `FP8 → BF16` (`HardwareLacksFp8`) |
| **NVIDIA Ada (`sm_89`) / Hopper (`sm_90`)** | Oui | Oui | Oui (`CUDA ≥ 11.8`) | Non | Oui | `CUDA < 11.8` : `CudaVersionTooOldForFp8` / `NCCL < 2.24` : transport `BF16` (`NcclVersionTooOldForFp8`) |
| **NVIDIA Blackwell (`sm_100` / `sm_120`)** | Oui | Oui | Oui (`CUDA ≥ 11.8`) | Oui (`CUDA ≥ 12.8`) | Oui | `CUDA < 12.8` : `NVFP4 → F8E4M3` (`CudaVersionTooOldForNvfp4`) |
| **AMD ROCm CDNA2 (`MI250`) / CDNA3 (`MI300X`)** | Oui | Oui | CDNA3 uniquement | Non | Oui | CDNA2 `FP8 → BF16` (`HardwareLacksFp8`) |
| **Apple Metal (M1/M2 vs M3/M4)** | Oui | M3+ uniquement | Non | Non | Non | `F64 → F32` (`HardwareLacksFp64`), M1/M2 `BF16 → F16` |
| **CPU SIMD (`x86_64` / `aarch64`)** | Pont | Pont | Non | Non | Oui | `FP8/NVFP4 → F32` (pont d'accumulation `F32` interne) |
:::
