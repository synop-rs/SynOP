# 03 — Pile cœur : HAL, Compute, Distribué, JIT, Autograd, NN et Domaines

Ce manuel vous fait parcourir de bas en haut la **Fondation jusqu'à la Couche 3** du workspace SynOP — le cœur numérique, matériel, compilateur, réseaux neuronaux et IA scientifique en Rust pur. Chaque crate de `synop-dtype` jusqu'à `synop-3d` compile avec **zéro dépendance d'exécution externe** et impose `#![forbid(unsafe_code)]` partout au-dessus de la frontière matérielle.

---

## 1. Pourquoi une pile en couches strictement acyclique ?

La plupart des frameworks ML finissent par former un graphe de dépendances enchevêtré où les optimiseurs importent des hooks distribués, les modèles appellent des API CUDA brutes et la sérialisation embarque Python pickle. SynOP impose un **graphe orienté strictement acyclique (DAG)** sur six niveaux de bas en haut :

```
Foundation (no_std, 0 crates):  synop-dtype  ──▶  synop-opschema (+ synop-xtask codegen)
                                      │
Layer 0 (Hardware & OS PAL):     synop-hal  (CPU SIMD, CUDA, ROCm, Metal, Vulkan, TPU, OOT)
                                      │
Layer 1 (Kernels & Allocator):   synop-compute  (CachingAllocator, DenseTensor, Fused Ops)
                                      │
Layer 1.5 (Scale & Compile):     synop-dist (Mesh/DTensor/FSDP2)   │   synop-graph (SSA JIT/AOT)
                                      │                                       │
Layer 2 (Math & Safe IO):        synop-tensor (Linalg/Sparse)      │   synop-io (Safetensors/GGUF)
                                      │
Layer 3 (Differentiation & NN):  synop-autograd ──▶ synop-nn ──▶ synop-vision / synop-audio / synop-3d
```

Trois invariants d'ingénierie portent immédiatement leurs fruits grâce à cette règle :

1. **Zéro recompilation circulaire et CI rapide** : Modifier un bloc Transformer dans `synop-nn` ne recompile jamais `synop-hal` ni `synop-compute`.
2. **Portabilité embarquée et `#![no_std]`** : `synop-dtype` et `synop-opschema` s'exécutent sur microcontrôleurs bare-metal, WebAssembly et moteurs de jeu sans allocateur de tas ni `libm`.
3. **Frontières de sûreté à la compilation** : Le code matériel `unsafe` est confiné dans `synop-hal` et les ponts de lancement de noyaux bas niveau, tandis que les types numériques, les bandes autograd, les optimiseurs et les couches sont en Rust 100 % sûr.

---

## 2. Fondation (`synop-dtype` et `synop-opschema`)

### 2.1 `synop-dtype` : 33 `ScalarDType` et `StorageFormat`

`synop-dtype` sépare la **représentation logique des éléments** de l'**empaquetage physique des tampons**. Chaque tenseur porte une énumération `StorageFormat` de 8 octets (`Dense(ScalarDType)`, `BlockQuantized(QuantScheme)`, `PackedSubByte(CompactFloatSpec)`, `BitPacked1`, `CustomFloat` ou `CustomQuant(CustomQuantId)` pour les formats hors arbre dans `0x8000..=0xFFFF`).

#### Les 33 `ScalarDType` adressables à l'octet (énumération 1 octet à niche NonZero)

| Groupe | Variantes concrètes | Largeur (octets) | Cas d'usage principal |
| :--- | :--- | :---: | :--- |
| **Flottants standard et étendus** | `F16`, `BF16`, `TF32`, `F32`, `F64`, `F128` | 2, 2, 4, 4, 8, 16 | `BF16` pour les activations/poids LLM ; `F32` pour les poids maîtres, accumulations et coordonnées 3D (`GATE-07`) ; `F64`/`F128` pour les EDO raides et EDP scientifiques. |
| **Nombres complexes** | `C32`, `C64`, `C128`, `C256` | 4, 8, 16, 32 | Convolutions spectrales (`SpectralConv1d`/`2d`), frontaux audio FFT/STFT et opérateurs neuronaux de Fourier (`Fno2dBlock`). |
| **9 formats FP8** | `F8E4M3FN`, `F8E5M2`, `F8E4M3FNUZ`, `F8E5M2FNUZ`, `F8E8M0FNU`, `F8E5M3FNU`, `F8E3M4`, `F8E4M3`, `F8E4M3B11FNUZ` | 1 | Tensor Cores FP8 Hopper/Blackwell/MI300, mise à l'échelle delayed-amax et exposants de bloc OCP Microscaling. |
| **Booléen et entiers** | `Bool`, `U8`, `I8`, `U16`, `I16`, `U32`, `I32`, `U64`, `I64`, `U128`, `I128` | 1–16 | Masques, identifiants de tokens, indices creux CSR/COO, compteurs Philox et charges quantifiées. |
| **Entiers quantifiés affines** | `QInt8`, `QUInt8`, `QInt32` | 1, 1, 4 | Inférence INT8 classique par tenseur/par canal et accumulation intermédiaire INT32. |
| **Sous-octet et empaquetés** *(via `StorageFormat`)* | `PackedSubByte(FP4_E2M1FN)` (`fp4_e2m1_x2`), `BlockQuantized(Mxfp4E2M1 / Nvfp4E2M1)`, `BitPacked1` | 0.5B / 1 bit | Poids NVFP4/MXFP4 Blackwell (2 éléments/octet) et trains d'impulsions SNN `BitPackedWord` empaquetés sur mots de 64 bits (8 octets pour 64 spikes). |

#### Choisir le bon format FP8 en pratique

- **`F8E4M3FN`** (4 bits d'exposant, 3 bits de mantisse, max `448.0`, pas d'Inf) : **Choix par défaut pour les activations et poids en passe avant** sur NVIDIA Hopper/Blackwell — une précision de mantisse supérieure préserve la perplexité du modèle.
- **`F8E5M2`** (5 bits d'exposant, 2 bits de mantisse, max `57344.0`, Inf/NaN IEEE) : **Choix par défaut pour les gradients en passe arrière** (`dY`, `dX`), où la plage dynamique couvre de nombreux ordres de grandeur et où le sous-dépassement nuit davantage à la convergence qu'1 bit de mantisse.
- **`F8E8M0FNU`** (8 bits d'exposant non signés, 0 bit de mantisse, échelle pure en puissance de deux `2^(e-127)`) : **Exposant de bloc partagé** pour OCP Microscaling (`MXFP4`, `MXFP6`, `MXFP8`) — multiplier par `E8M0` se réduit matériellement à une simple addition d'exposant par décalage.
- **`F8E4M3FNUZ` / `F8E5M2FNUZ` / `F8E4M3B11FNUZ`** : Variantes sans zéro négatif requises par les unités FP8 AMD CDNA3 (MI300) et Graphcore/Gaudi (`Fp8Codec` fournit des vérifications NaN SWAR sans branchement sur 8 voies pour les 9 formats).

#### Les 26 schémas de quantification par blocs (`QuantScheme`) et calcul mémoire

SynOP fournit **26 `QuantScheme` de premier ordre** organisés en trois familles, chacune adossée à une `QuantBlockSpec` à la compilation et à un `BlockAlignmentGuard` (afin que les tranches non alignées échouent immédiatement au lieu de lire au-delà des limites de blocs) :

| Famille | Schémas (`QuantScheme`) | Géométrie de bloc (`élems → octets`) | Bits effectifs/poids | RAM 7B params | RAM 70B params |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **GGUF en ligne** (13) | `GgufQ4_0`, `GgufQ4_1`, `GgufQ8_0`, `GgufQ4_K`, `GgufQ5_K`, `GgufQ6_K`, `GgufQ2_K`, `GgufQ3_K`, `GgufIq1S`, `GgufIq2Xxs`, `GgufIq3Xxs`, `GgufIq4Nl`, `GgufIq4Xs` | `Q4_0`: 32 → 18B (échelle `F16`)<br>`Q4_K`: 256 → 144B (`F16`+6b)<br>`Q6_K`: 256 → 210B<br>`Q8_0`: 32 → 34B (échelle `F16`) | `Q4_0`: 4.50 bpw<br>`Q4_K`: 4.50 bpw<br>`Q6_K`: 6.56 bpw<br>`Q8_0`: 8.50 bpw | 3.94 GB<br>3.94 GB<br>5.74 GB<br>7.44 GB | 39.4 GB<br>39.4 GB<br>57.4 GB<br>74.4 GB |
| **OCP MX & NVFP4** (6) | `Mxfp4E2M1`, `Nvfp4E2M1`, `Mxfp6E2M3`, `Mxfp6E3M2`, `Mxfp8E4M3`, `Mxfp8E5M2` | `MXFP4`: 32 → 16B + 1B `E8M0`<br>`NVFP4`: 16 → 8B + 1B `E4M3FN` + échelle tenseur `F32` | `MXFP4`: 4.25 bpw<br>`NVFP4`: 4.50 bpw<br>`MXFP6`: 6.25 bpw | 3.72 GB<br>3.94 GB<br>5.47 GB | 37.2 GB<br>39.4 GB<br>54.7 GB |
| **Poids seuls & Ternaire** (7) | `Nf4`, `AwqInt4`, `GptqInt4`, `BitNet158`, `BnbFp4`, `HqqInt4`, `HqqInt2` | `NF4`: 64 → 32B (échelle 2 niveaux)<br>`AWQ`/`GPTQ`: 128 → 64B + `F16`<br>`BitNet158`: 128 → 32B (ternaire) | `NF4`: ~4.13 bpw<br>`AWQ/GPTQ`: ~4.25 bpw<br>`BitNet158`: ~2.25 bpw | 3.61 GB<br>3.72 GB<br>1.97 GB | 36.1 GB<br>37.2 GB<br>19.7 GB |

> **Formule** : `Total Bytes = (NumParams / block_elements) * (data_block_bytes + per_block_scale_bytes)`. L'appel `StorageFormat::BlockQuantized(scheme).checked_byte_size(numel)` effectue un dimensionnement vérifié contre les débordements et aligné, à coût d'exécution nul.

`synop-dtype` fournit également **`PhiloxRng` / `Philox4x32`** déterministes basés sur compteur (flux identiques entre threads CPU et warps GPU) ainsi que des newtypes de domaine à coût nul (**`FiniteF32`**, **`FiniteF64`**, **`PositiveF32`**, **`NonNegativeF32`**, **`UnitIntervalF32`**, **`LogProbF32`**) qui rejettent `NaN`/`Inf` aux frontières API.

### 2.2 `synop-opschema` et génération de code SSOT 6 langages

`synop-opschema` fige les **63 opérateurs cœur** répartis sur 14 domaines par bandes hexadécimales dans une table `.rodata` alignée sur ligne de cache de 64 octets (`CORE_OP_TABLE`), accompagnée d'une table de recherche O(1) de 7 KiB (`CORE_OP_SLOTS`) avec **zéro allocation sur le tas et zéro coût de démarrage `.init_array`**. Chaque `OpDescriptor` déclare :
- Des **`OpFlags(u64)`** à bits fixes (`PURE`, `POINTWISE`, `FP32_COORD_REQUIRED`, etc.), vérifiés à la compilation pour ne contenir aucun bit inconnu.
- Une **`FiveAxisNumericPolicy`** (dtype d'accumulation, posture de précision, mode dénormal, préférence de backend SDPA et épinglage FP32 des coordonnées).
- Une fonction **`infer_meta_fn`** sur pile d'inférence de forme/dtype/disposition utilisant `SymDim` sûr pour ARM64 TBI/MTE.

Parce que `CORE_OP_TABLE` est la Source Unique de Vérité (SSOT), **`synop-xtask codegen`** génère des tables d'opérateurs, opcodes et masques de bits synchronisés pour **6 langages** (Rust, Python, TypeScript, C99/C++20, C#, Java/Kotlin) sous `generated/`. Vérifiez l'absence totale de dérive avant chaque PR :

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

---

## 3. Couche 0 — Abstraction matériel et OS (`synop-hal`)

`synop-hal` unifie chaque CPU, GPU, TPU et accélérateur personnalisé derrière une surface de traits homogène (`HardwareDevice`, `DeviceBuffer`, `ExecutionStream`, `CompiledKernel`) avec **zéro liaison au SDK constructeur à la compilation** — tous les pilotes (`libcuda.so`, `libamdhip64.so`, `libtpu.so`, Metal, Vulkan) sont sondés dynamiquement à l'exécution via `DynamicLib`.

### 3.1 La PAL OS multiplateforme en 13 lignes (`synop-hal::pal`)

SynOP applique un pare-feu strict : **zéro attribut `#[cfg(target_os)]` n'existe en dehors de `synop-hal::pal`**. Chaque différence de système d'exploitation entre Linux, Windows et macOS est regroupée dans une couche d'abstraction de plateforme en 13 lignes (`OsPal`) afin que les couches supérieures demeurent 100 % agnostiques de l'OS :

| Ligne PAL | Abstraction | Garanties Linux / macOS / Windows |
| :--- | :--- | :--- |
| **1–2. Mémoire virtuelle & `mmap`** | `OsPal::vm_reserve` / `mmap_readonly` | Réservation/validation alignée sur page et mappage de fichiers en lecture seule zéro-copie pour les poids Safetensors/GGUF. |
| **3. Pages immenses / THP** | `HugePagePolicy`, `THP_THRESHOLD_BYTES` | Conseille les pages immenses transparentes (`MADV_HUGEPAGE` / grandes pages) pour réduire les défauts TLB sur les tampons de plusieurs Go. |
| **4. Pages JIT W^X** | `WxCodeBuffer` | Alloue en `RW`, écrit le code machine, vide le cache d'instructions (I-cache), puis bascule en `RX` — jamais simultanément inscriptible et exécutable (requis par macOS Apple Silicon et Linux durci). |
| **5. Affinité de thread & NUMA** | `NumaNodeId`, `NumaSlabAllocator` | Épingle les threads workers et les slabs sur les sockets NUMA locaux afin d'éviter les attentes inter-sockets QPI/UPI. |
| **6. Chargeur dynamique de pilotes** | `DynamicLib`, `DriverProbeSpec`, `LibrarySearchPolicy` | `dlopen`/`LoadLibraryW` à l'exécution avec chemins de recherche assainis — zéro liaison CUDA/ROCm/TPU à la compilation. |
| **7. Résolution de symboles** | `SymbolResolver`, `RawSymbolPtr` | Chargement sûr de vtables pour `libcuda`, `libcublasLt`, `libnccl`, `libamdhip64` et `libtpu`. |
| **8. Sûreté face au `fork`** | `ForkEpochStamp` (`ForkGuard`) | Enregistre le PID du processus + la génération de fork ; détecte `fork()` POSIX afin que les processus enfants échouent rapidement au lieu de corrompre des contextes GPU ou mutex hérités. |
| **9. Horloges monotones** | `monotonic_now_ns` | Horloge monotone multiplateforme à la nanoseconde pour le suivi SLA et le profilage. |
| **10. Transfert de handles IPC** | Primitives IPC `OsPal` | Transmet les handles mémoire CUDA/Vulkan/SHM entre processus workers pour le service désagrégé et les collectives multi-GPU. |
| **11. Sécurité des chemins** | `PathNormalizer` | Rejette la traversée `..`, les évasions par liens symboliques et les surcharges absolues (pare-feu anti-ZIP-slip pour checkpoints partitionnés). |
| **12–13. Sondes matériel & env** | `IsaCapabilityProbe`, gardes env `OsPal` | Détection sûre des capacités CPUID / sysctl et inspection thread-safe des variables d'environnement. |

### 3.2 Backend CPU parallèle (zéro OpenMP)

Plutôt que de lier `libgomp` ou `libiomp5` (notoirement sujets aux blocages lors d'un `fork()` ou aux conflits avec les wheels Python), `synop-hal::cpu` implémente :
- **`CpuWorkStealingPool`** : Pool de threads persistant sans verrou basé sur des files Chase-Lev `WorkStealingDeque` avec zéro dépendance d'exécution OpenMP.
- **`IsaCapabilityProbe` et `SimdKernelVTable`** : Détection des fonctionnalités CPU à l'exécution distribuant des micronoyaux explicites **AVX2+FMA+F16C**, **AVX-512**, **ARM NEON** ou **Scalar**, ainsi qu'un **BLIS 6×16 `blis_gemm_f32`** multicœur et GEMV quantifié.
- **`DenormalGuard`** : Garde RAII MXCSR FTZ/DAZ évitant les ralentissements de 100× dus aux flottants dénormalisés lors des longs entraînements.
- **`NumaSlabAllocator`** : Allocateur slab épinglé NUMA avec promotion transparente en grandes pages au-delà de `THP_THRESHOLD_BYTES`.

### 3.3 Profils d'accélérateurs et `HalEventToken` unifié de 24 octets

| Backend | Couverture matérielle | Capacités clés dans `synop-hal::accel` |
| :--- | :--- | :--- |
| **NVIDIA CUDA** | `SM70`..`SM121` (Volta, Ampere, Ada, Hopper, Blackwell DC `SM100`, Blackwell Workstation `SM120`) | `libcuda`/`libnvrtc`/`libcublasLt`/`libcufft` à l'exécution ; profils Hopper **`wgmma`** et Blackwell **`tcgen05` + TMEM** (`GpuArchProfile`) ; **`CudaGraphService`** avec isolation VA par pool privé (empêche l'aliasing d'allocateur durant la capture) ; mémoire virtuelle **`CudaVmmService`** et partitionnement SM **`CudaGreenContextCarveout`**. |
| **AMD ROCm / HIP** | CDNA2/3 (MI250/MI300), RDNA3/4 | Compilation JIT dynamique `libamdhip64` + `libhiprtc` (`HiprtcCompiler`), support natif FP8 FNUZ. |
| **Apple Metal** | Apple Silicon M1/M2/M3/M4 | Tampons partagés hôte/GPU **UMA 4 niveaux zéro-copie**, cache Metallib AOT 3 niveaux, synchronisation `MTLSharedEvent`. |
| **Vulkan 1.3 Compute** | GPU bureau multi-constructeurs, Android, embarqué | Shaders de calcul SPIR-V, tampons de stockage, **`VkFence` et sémaphores chronologiques (Timeline Semaphores)** pour des files asynchrones fines. |
| **Google TPU (`PJRT`)** | Cloud TPU v4/v5e/v5p/v6e | API C OpenXLA **PJRT** directe (`libtpu.so` / `PJRT_PLUGIN_PATH`) — compile et exécute nativement les tampons `PjrtProgram`. |
| **Edge NPU & OOT** | NPU personnalisés, puces neuromorphiques | Le **`HalDeviceRegistry`** ouvert (`DeviceKind::OOT_BASE`) permet aux constructeurs externes d'enregistrer des périphériques sans modifier le cœur de SynOP. |

La synchronisation inter-périphériques utilise **`HalEventToken`** — un **POD exact de 24 octets sans bourrage** transportant `(device, stream_id, stream_gen, event_id, flags)` afin qu'un flux CUDA, une file Metal et un worker CPU puissent se transférer la propriété d'un tampon en toute sécurité sans mutex.

---

## 4. Couche 1 et Couche 1.5 — Compute, Distribué et JIT de graphe

### 4.1 `synop-compute` : Attention, GEMM quantifié et balayages temporels

`ComputeContext` regroupe un `ExecutionStream`, un **`CachingAllocator`** en puissances de deux agnostique du périphérique (renvoyant des `PooledBuffer` RAII), des handles `CudaBlasService` mis en cache et un cache de noyaux NVRTC.

#### Catalogue des noyaux d'attention

| Point d'entrée noyau | Idéal pour | Mécanique |
| :--- | :--- | :--- |
| `flash_attn_dispatch` | Entraînement standard et pré-remplissage | Sélectionne automatiquement FA1/FA2 tuilé, FA3 Hopper `wgmma` (`flash_attn_fa3_hopper_wgmma_bf16`) ou FA4 Blackwell `tcgen05` (`flash_attn_fa4_blackwell_tcgen05_bf16`) via `resolve_flash_attention_version`. |
| `flash_attn_varlen` | Lots irréguliers empaquetés | Attention de longueur variable sans padding via décalages cumulés `cu_seqlens`. |
| `paged_attention_splitk` | Décodage à long contexte | Découpe les longues séquences KV entre blocs de threads sur des pages physiques non contiguës, éliminant la fragmentation KV. |
| `absorbed_mla_paged_attention` | MLA DeepSeek V2/V3/V4 | Absorbe `W_UK`/`W_UV` dans les projections Q/O et applique l'attention directement sur les pages latentes compressées `c_KV` (4–16× moins de mémoire KV). |
| `block_diffusion_attn_fwd` | LLaDA / TiDAR / DFlash | Prend en charge les masques préfixe-causal + bloc-bidirectionnel (`BlockDiffMaskTag`) en une seule passe. |
| `msa2_shared_kv_sparse_attn_fwd` | Contexte creux ultra-long | Sélection de blocs top-k en deux étapes (`msa2_exp_free_block_score_topk`) sur pages KV compressées partagées. |
| `cascade_merge_lse` | Cache de préfixe et Ring CP | Fusion exacte par log-sum-exp (`LSE`) des sorties d'attention entre préfixe partagé + suffixe unique ou tronçons distribués. |

#### GEMM quantifié et primitives cœur
- Chemins Tensor Core natifs : `cuda_fp8_tensorcore_gemm_raw`, `cuda_nvfp4_tensorcore_gemm_raw`, `quant_matmul` (l'ensemble des 26 `QuantScheme`) et `quantized_linear_q4_0`.
- Suite complète d'opérations élément par élément, diffusion (broadcast), normalisation et activations : `rmsnorm`, `layernorm`, `groupnorm`, `rope`, `partial_rope_fwd`, `swiglu`, `geglu`, `softmax`, `log_softmax`, `sum_dim`, `mean_dim`, `argmax_dim`, `cat_dim`, `stack_dim`, `permute_nd`, `where_select`.

#### Balayages temporels et de séquences
1. **Balayage fusionné séquentiel (`ssm_scan` / `ssm_scan_bwd`)** : Prend en charge le checkpointing d'activations Binomial Revolve (mémoire `O(log T)` pour les séquences ultra-longues).
2. **`parallel_associative_scan` efficace en travail** : Motorise les modèles de séquences en temps linéaire — **Mamba-2 SSD**, **Gated DeltaNet**, **RWKV-7**, `linear_attention_recurrence` et l'entraînement en temps de test **`ttt_linear_inner_step`**.
3. **`log_semiring_dp_scan`** : Programmation dynamique en espace logarithmique numériquement stable pour les pertes d'alignement CTC, RNN-T et CRF.

### 4.2 `synop-dist` : `DeviceMesh`, `DTensor` et parallélisme N-D composable

`synop-dist` charge `libnccl.so.2` dynamiquement à l'exécution (`NcclCollectiveBackend`, accompagné d'un `InProcessCollectiveBackend` pour des tests déterministes sur un seul hôte) et expose un **`DeviceMesh` N-D** de style PyTorch 2.x (`init_device_mesh`, `submesh`, `flatten`) ainsi que **`DTensor`** (`Placement::Shard(dim)`, `Placement::Replicate`, `Placement::Partial`).

#### Quelle stratégie de parallélisme utiliser ?

| Stratégie | Primitive SynOP | Quoi partitionner ? | Schéma de communication | Quand la choisir |
| :--- | :--- | :--- | :--- | :--- |
| **FSDP2 (1D)** | `fully_shard` / `FullyShardedModel` | Poids, gradients et états d'optimiseur sur tous les GPU | AllGather (fwd) + ReduceScatter (bwd), recouvrement sur 3 voies | Point de départ par défaut pour les modèles 7B–70B sur 1–8 nœuds lorsqu'une couche tient sur 1 GPU. |
| **HSDP (2D)** | `fully_shard` sur maillage 2D `("replicate", "shard")` | Partitionne en intra-nœud, réplique en inter-nœuds | AllGather/RS rapide sur NVLink + AllReduce inter-nœuds périodique | Clusters multi-nœuds où l'InfiniBand/Ethernet inter-nœuds est plus lent que NVLink intra-nœud. |
| **Tensor Parallel (TP)** | `ColwiseParallelLinear`, `RowwiseParallelLinear`, `TensorParallelMlp` | Dimension cachée de chaque multiplication matricielle | 2× AllReduce par couche Transformer (bande passante élevée) | Lorsqu'une seule couche ou le cache KV dépasse 1 GPU, ou que le service basse latence exige de découper le décodage entre GPU NVLink. |
| **Sequence Parallel (SP)** | Composé avec TP sur norm/dropout | Dimension séquence hors matmuls TP | Remplace AllReduce TP par ReduceScatter + AllGather | Toujours associer au TP pendant l'entraînement pour éliminer la mémoire d'activations répliquées. |
| **Context Parallel (CP)** | `RingAttentionCp`, `UlyssesAllToAllCp`, `MagiSparseCpEngine` | Dimension séquence à travers l'attention | Ring KV P2P ou AllToAll têtes-vers-séquence (ou fragments creux écrêtés) | Entraînement à long contexte (`32k–1M+` tokens) où les activations explosent même avec FlashAttention. |
| **Expert Parallel (EP)** | `MoEAllToAllDispatcher`, `LatentMoEAllToAllDispatcher` | Experts MoE entre rangs | Dispatch/combine de tokens par AllToAll | Modèles MoE creux (DeepSeek V3/V4, Mixtral, Qwen3-MoE) avec 64–256 experts. |
| **Pipeline Parallel (PP)** | `PipelineSchedule1F1B` | Couches (étages) entre nœuds | Envoi/réception point à point d'activations/gradients | Modèles 100B+ sur de nombreux nœuds ; faible bande passante inter-nœuds ; associer au micro-batching pour réduire la bulle de pipeline. |

Toutes les collectives attachent un **tampon circulaire enregistreur de vol (flight recorder)** (pour l'analyse immédiate des blocages) ainsi que des **vérifications NaN SWAR** sur les charges utiles afin qu'un seul rang corrompu n'empoisonne jamais silencieusement un all-reduce.

#### Exemple rapide de partitionnement `DeviceMesh` + `DTensor` (Python)

```python
import synop
from synop import dist

# Create a 2-rank in-process mesh (swap for NCCL across GPUs with identical API)
mesh = dist.DeviceMesh.in_process([2], ["tp"])
global_w = synop.Tensor.from_list([float(i) for i in range(16)], [4, 4])

# Shard row-wise across the "tp" axis -> each rank owns a [2, 4] local shard
sharded = dist.distribute_tensor(mesh, global_w, [dist.Placement.shard(0)])
assert sharded.global_shape == [4, 4]
assert [s.shape for s in sharded.local_shards()] == [[2, 4], [2, 4]]
```

### 4.3 `synop-graph` : IR SSA, fusion et cache binaire `SYNPAOT3`

`synop-graph` transforme les traces dynamiques (`GraphTracer`) en un **IR SSA alloué en arène (`IrGraph`)** et exécute un pipeline d'optimisation déterministe en 4 étapes :

1. **Nettoyage (`dce_pass` et `cse_pass` borné par époque)** : Supprime les nœuds morts et déduplique les sous-expressions pures sans jamais fusionner à travers les époques de checkpointing d'activations.
2. **Fusion d'opérateurs (`fusion_pass` et `general_fusion_pass`)** : Regroupe les chaînes limitées par la bande passante mémoire (`FusedAddRmsNorm`, `FusedBiasAct` et DAG de micro-opérations généraux `FusedRegionIr`) en un seul lancement de noyau, conservant les activations intermédiaires dans les registres/SRAM.
3. **Planification mémoire statique (`MemoryPlanner` + `PointsToAliasDb`)** : Assigne chaque `ValueId` SSA à un `StorageLoc::Slot(i)` physique recyclé par allocation best-fit à balayage linéaire, puis prouve **zéro aléa de chevauchement WAW/WAR** (`PointsToAliasDb::verify_hazard_free()`).
4. **Exécution hiérarchisée et cache `SYNPAOT3` (`TieredJitEngine`)** :
   - **Niveau 0 / Niveau 1** : Exécution eager interprétée et rejeu SSA tracé avec gardes de forme/dtype/périphérique `GuardKey7Layer` (`SymbolicGuardCache`).
   - **Niveau 2 (JIT compilé)** : Émet des noyaux CUDA NVRTC fusionnés + capture/rejeu `CudaGraphService` (`GraphExecutor`), ou du code machine JIT natif x86_64 AVX2 W^X (`emit_x86_64_avx2_kernel`).
   - **Niveau 3 (`JitTier::Tier3AotFrozen`)** : Exporte/charge des bundles binaires auto-vérifiants **`SYNPAOT3`** (magique `SYNPAOT3` + somme de contrôle + `IrGraph` sérialisé + artefacts cibles précompilés) afin que les processus de production démarrent avec **zéro latence de préchauffage JIT**.

---

## 5. Couche 2 — Mathématiques tensorielles autonomes et E/S sans Pickle

### 5.1 `synop-tensor` : Algèbre linéaire par lots et formats creux

`synop-tensor` se place proprement sous autograd et NN afin que les solveurs scientifiques et pipelines de données puissent utiliser l'algèbre linéaire dense/creuse sans embarquer de code d'entraînement :
- **BLAS dense et Einsum** : `einsum` (`EinsumSpec`), `scaled_mm` FP8/MX et `grouped_mm` MoE.
- **Algèbre linéaire par lots** (`ExactDecompositionEngine`, `KrylovIterativeSolver`, `RandomizedSpectralEngine` sur CPU et `cuSOLVER`) : **Cholesky**, **SVD**, **`eigh`** symétrique, **LU / QR / `solve` triangulaire**, exponentielle matricielle (**`expm`**) et **orthogonalisation de Newton-Schulz en 5 étapes** (`muon_newton_schulz_5` sous-tendant l'optimiseur `Muon`).

#### Guide de sélection des formats creux

| Format | Structure | Meilleure charge de travail | Opérations clés |
| :--- | :--- | :--- | :--- |
| **CSR** | `CsrMatrix` | SpMV/SpMM par lignes, passage de messages GNN, recherche de sous-graphe en ligne | `SpMM`, `scatter_reduce`, `scatter_softmax` (CPU et GPU) |
| **CSC** | `CscMatrix` | Résolutions creuses orientées colonnes et vues transposées de graphes CSR | Collecte par colonne, facteurs LU/Cholesky creux |
| **COO** | `CooMatrix` | Construction incrémentale de graphes et ingestion de listes d'arêtes | Tri/coalescence rapide vers CSR/CSC, `SDDMM` |
| **BSR** | `BsrMatrix` | Attention creuse par blocs et élagage structuré Tensor Core 2:4 / 16×16 | `SpMM` et `SDDMM` tuilés par blocs |

`synop-tensor::sparse_spatial` fournit également des primitives d'indexation spatiale (**`knn_search`**, **`ball_query`**, **`radius_search`**, **`farthest_point_sampling`**) utilisées directement par `synop-3d` et les GNN géométriques.

### 5.2 `synop-io` : Checkpoints sans Pickle et DataLoader sans blocage

**Pourquoi Pickle est strictement interdit** : Les fichiers PyTorch `.pt`/`.pth` exécutent du bytecode Python arbitraire via `pickle.loads()` lors de la désérialisation — un vecteur critique de RCE dans la chaîne logistique et un obstacle rédhibitoire pour les runtimes Rust/C++/mobiles. `synop-io` prend en charge **uniquement des formats purement binaires à en-tête vérifié** adossés à **`MmapFile`** zéro-copie :
- **Safetensors v1** (`load_safetensors`, `save_safetensors`, `serialize_safetensors_with_metadata`) : Analyse d'en-tête vérifiée aux bornes, validation exacte des décalages d'octets et contrôles optionnels de finitude.
- **GGUF v3** (`GgufFile`, `GgufWriter`) : Lecteur/écrivain natif prenant en charge `F32`, `F16`, `BF16`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` et `IQ2_XXS` directement depuis mmap sans copies intermédiaires de déquantification.
- **DataLoader sans blocage (`ParallelDataLoader` / `BatchPrefetchIter`)** : Mélange déterministe par époque (`SamplerKind`), file de préchargement bornée sans verrou et sémantique de libération propre ne bloquant jamais les threads workers lors d'une sortie anticipée ou d'un `Ctrl-C`.

---

## 6. Couche 3 — Autograd, optimiseurs, blocs neuronaux et domaines scientifiques

### 6.1 `synop-autograd` : Choisir parmi les 4 modes de différenciation

| Mode | Point d'entrée API | Profil de coût | Quand le choisir |
| :--- | :--- | :--- | :--- |
| **1. Bande en mode inverse** | `Tape`, `TrackedTensor`, `GradStore` | Passe arrière en `O(1)` pour une perte scalaire par rapport à `N` paramètres | Deep learning standard (`N ≫ 1` entrées, 1 perte scalaire) ; à associer au checkpointing d'activations `synop-graph` pour les réseaux profonds. |
| **2. Dual en mode direct / JVP / HVP** | `DualTensor`, `ForwardDualGuard`, `jvp`, `HvpLinearOperator`, `kth_directional_derivative` | `O(1)` par direction d'entrée ; `H·v` du second ordre exact sans former la hessienne `N×N` | Peu d'entrées / nombreuses sorties, produits Hessienne-Vecteur exacts pour Newton-CG/gradients naturels et dérivées directionnelles d'ordre `k`. |
| **3. Théorème des fonctions implicites (IFT)** | `ImplicitIftSolver` | Mémoire `O(1)` indépendante du nombre d'itérations du solveur direct | Deep Equilibrium Models (DEQ), couches convexes/QP différentiables et solveurs physiques à point fixe (`f(x*, θ) = 0`). |
| **4. Adjoint EDO neuronale en temps continu** | `NeuralOdeAdjoint`, `pinn_pde_derivatives` | Mémoire `O(1)` sur un temps continu `[t0, t1]` | Flux normalisants continus, trajectoires de flow-matching, séries temporelles irrégulières et réseaux neuronaux informés par la physique (PINN). |

### 6.2 Les 12 optimiseurs intégrés (avec sûreté `VerifiedGrads`)

Chaque optimiseur implémente `Optimizer` et prend en charge **`step_verified(VerifiedGrads<'_>)`**, qui refuse de corrompre les paramètres si le moindre gradient contient `NaN` ou `Inf` (complété par `GradScaler`, `GradAccumulator`, `clip_grad_norm_` et 9 planificateurs de taux d'apprentissage dont `CosineWarmupScheduler` et `OneCycleLR`).

| Optimiseur | Mémoire / Param | Mécanisme clé | Meilleur cas d'usage |
| :--- | :---: | :--- | :--- |
| **`Sgd`** | 1× (moment) | Moment Heavy-ball / Nesterov | CNN de vision (ResNet/ConvNeXt), baselines de politiques RL, généralisation fine. |
| **`Adam`** | 2× (`m`, `v`) | 1er et 2e moments adaptatifs (L2 couplé) | Petits modèles, prototypage rapide, critiques RL. |
| **`AdamW`** | 2× (`m`, `v`) | Weight decay découplé | **Choix par défaut universel** pour Transformers, embeddings, biais et normalisations. |
| **`Muon`** | 1× (moment) | Orthogonalisation spectrale Newton-Schulz en 5 étapes (`muon_newton_schulz_5`) | **Matrices de poids cachées 2D** en pré-entraînement LLM/ViT (convergence plus rapide et moins de mémoire qu'AdamW ; à coupler avec AdamW sur les normes/embeddings 1D). |
| **`Lion`** | 1× (`m`) | Mise à jour par signe du moment | Entraînement vision/diffusion à grands lots ; réduit de moitié la RAM d'état de l'optimiseur. |
| **`Lbfgs`** | Historique `2m` | Courbure quasi-Newton à mémoire limitée | PINN, couches physiques implicites, ajustement scientifique à faible nombre de paramètres. |
| **`Adafactor`** | Factorisé `O(√N)` | Second moment factorisé par lignes/colonnes | Fine-tuning LLM sous très forte contrainte mémoire sur GPU unique. |
| **`RMSprop`** | 1× (`v`) | Moyenne mobile exponentielle des gradients au carré | RNN, têtes de valeur RL en ligne non stationnaires. |
| **`Adagrad`** | 1× (`v`) | Mise à l'échelle cumulée des gradients au carré | Embeddings creux et tables de recommandation. |
| **`Adadelta`** | 2× | Mises à jour cohérentes en unités par fenêtre glissante | Modèles de séquences historiques sans taux d'apprentissage explicite. |
| **`RAdam`** | 2× (`m`, `v`) | Premiers pas à variance rectifiée | Entraînements Transformer sans warmup où le réglage de la courbe coûte cher. |
| **`NAdam`** | 2× (`m`, `v`) | Anticipation de Nesterov combinée à Adam | Convergence accélérée sur tâches tabulaires/NLP lisses. |

#### Pas d'entraînement concret — Python (`synop.autograd` + `synop.nn`)

```python
import synop
from synop import autograd, nn

x = synop.Tensor.from_list([1.0, 2.0, -1.0, 0.5, 0.25, -0.5], [2, 3])
target = synop.Tensor.from_list([2.0, -1.0, 0.5, 1.5], [2, 2])
layer = nn.Linear(3, 2, bias=True, seed=123)
w, b = layer.weight, layer.bias

opt = autograd.AdamW([w, b], lr=0.05, weight_decay=0.01)
sched = autograd.CosineWarmupScheduler(base_lr=0.05, min_lr=0.005, warmup_steps=2, total_steps=10)

for step in range(10):
    opt.set_lr(sched.lr_at(step))
    layer.set_weight(w); layer.set_bias(b)
    tape = autograd.Tape()
    tx = tape.leaf(x, requires_grad=False)
    ty, leaves = layer.forward_train(tape, tx)
    loss, loss_id = tape.mse_loss(ty, target)
    grads = tape.backward_from_loss(loss_id)
    _, clipped = autograd.clip_grad_norm([grads.get(leaves[0]), grads.get(leaves[1])], max_norm=1.0)
    w, b = opt.step([w, b], clipped)
```

#### Pas d'entraînement concret — Rust (`synop_autograd` + `synop_nn`)

```rust
use synop_autograd::{AdamW, AdamWConfig, Optimizer, Tape, VerifiedGrads};
use synop_compute::ComputeContext;
use synop_nn::Linear;

fn train_step(ctx: &ComputeContext, layer: &mut Linear, opt: &mut AdamW, x: &DenseTensor, y: &DenseTensor) {
    let mut tape = Tape::new();
    let tx = tape.leaf(x.clone(), false);
    let (pred, param_leaves) = layer.forward_train(ctx, &mut tape, &tx).unwrap();
    let (_loss, loss_id) = tape.mse_loss(ctx, &pred, y).unwrap();
    let grads = tape.backward_from_loss(ctx, loss_id).unwrap();
    let raw_grads: Vec<_> = param_leaves.iter().map(|id| grads.get(*id).unwrap().clone()).collect();
    // VerifiedGrads guarantees zero NaN/Inf gradients ever reach parameter memory
    let verified = VerifiedGrads::try_from_slice(&raw_grads).expect("non-finite gradient!");
    opt.step_verified(ctx, layer.params_mut(), verified).unwrap();
}
```

### 6.3 Blocs de pointe `synop-nn`, SNN, GNN et crates de domaines multimodaux

#### Blocs modernes de séquences, MoE et autoroutes résiduelles (`synop-nn`)
- **Cœur et Attention** : `Linear`, `QuantizedLinearQ4_0`, `Embedding`, `RmsNorm`, `LayerNorm`, `GroupNorm`, `MultiHeadAttention` (MHA/GQA/MQA), `UniversalAttention` (MHA/GQA/MQA/MLA + RoPE/ALiBi/Partial-RoPE), `SparseAttentionBlock` (avec `AvgPoolCompressor`, `SoftmaxPoolCompressor`, `FpsL2KMeansCompressor`), `LinearAttention`, `SsmBlock`, `TttLinearBlock`, `LlamaBlock`, `LoopedTransformerBlock`, `ConditionedDiTBlock` et `KvCache`.
- **Mixture-of-Experts** : `MoeLayer` et `UniversalMoeBlock` prenant en charge `SharedExpertBranch`, `SwiGluExpertBank`, **`AuxLossFreeBiasState`** de style DeepSeek (équilibre les charges d'experts sans perte auxiliaire déformant les gradients) et `LatentBottleneckProjector`.
- **Autoroutes résiduelles sur variété** : `StandardResidual`, `GatedResidualConnection`, `AttentionResidualConnection`, `HyperConnection` et **`ManifoldHyperConnection`** adossé à **`RaonHelmertRadialProjector`** (projection fermée sur le polytope de Birkhoff doublement stochastique en O(1) avec zéro itération de Sinkhorn) ou `SinkhornKnoppProjector`.
- **Mémoire de pointe et spéculation** : **`EngramMemoryBlock`** (mémoire LUT N-gram multi-têtes), **`HNetBlock`** (découpage dynamique irrégulier via `DynamicChunkRouter`) et brouillons spéculatifs (**`DSparkConfidenceDrafter`**, **`DFlashBlockDiffusionDrafter`**, **`MtpDepthHead` / `MtpModuleChain`**).

#### Réseaux neuronaux à impulsions (SNN) de bout en bout (`synop-nn::snn`)
SynOP traite le calcul neuromorphique événementiel comme un citoyen de premier ordre plutôt qu'un ajout tardif :
- **Dynamique neuronale** :
  - **`LifNeuron`** (Leaky Integrate-and-Fire) et **`PlifNeuron`** (décroissance membranaire `beta` apprenable par canal).
  - **`AlifNeuron`** (seuil de décharge adaptatif) et **`AelifNeuron` / `AelifSpikingBlock`** (LIF exponentiel adaptatif avec `aelif_step`/`aelif_step_bwd` CPU/CUDA fusionné).
  - **`IzhikevichNeuron`** (dynamique biophysique de décharges en bouffées à 2 variables).
- **Inférence sans multiplication et plasticité locale** :
  - **`BitPackedSpikeLinear`** : Empaquette les impulsions binaires en `BitPackedWord` de 64 bits (`StorageFormat::BitPacked1`) et exécute `bitpacked_spike_matmul` uniquement par additions — en sautant les bits inactifs via `ActiveBitIter` sans aucune multiplication flottante.
  - **`SpikformerBlock`** : Attention Transformer pilotée par impulsions sans exponentiation softmax.
  - **`EpropLinear`** (entraînement en ligne par traces d'éligibilité en mémoire `O(1)` sans rétropropagation dans le temps) et **`StdpSynapse`** (plasticité biologique locale dépendante de la chronologie des impulsions).

```python
import synop
from synop import nn

# Step a Parametric LIF neuron with fast-sigmoid surrogate gradients & soft reset
plif = nn.PlifNeuron(4, init_beta=0.8, threshold=1.0, surrogate="fast_sigmoid", reset_mode="soft")
current_in = synop.Tensor.from_list([1.5, 0.2, 2.0, 0.0], [1, 4])
v_mem = synop.Tensor.zeros([1, 4])
spikes, v_next, _ = plif.step(current_in, v_mem)
assert spikes.tolist() == [1.0, 0.0, 1.0, 0.0]
```

#### Réseaux neuronaux sur graphes (GNN) et couches scientifiques E(3)/SE(3)
- **Zoo de passage de messages (`synop-nn::gnn`)** : **`GcnConv`**, **`GatV2Conv`**, **`GraphSageConv`**, **`GinConv`**, **`MpnnEdgeConv`**, **`RGcnConv`** (graphes relationnels multi-arêtes), **`GlobalGraphPool`** et **`GraphTransformerGpsBlock`** opérant sur des `GraphBatch` adossés à CSR.
- **Opérateurs EDP équivariants et spectraux (`synop-nn::specialized`, `scientific`)** :
  - **`EquivariantTpLayer`** : Construit des produits tensoriels équivariants aux rotations et translations E(3)/SE(3) via `spherical_harmonics_l012` et `e3_cg_tp` (contractions de Clebsch-Gordan) pour la dynamique moléculaire et le repliement des protéines.
  - **`Fno2dBlock` / `SpectralConv1d` / `SpectralConv2d`** : Opérateurs neuronaux de Fourier à valeurs complexes (`C64`) pour les écoulements fluides de Navier-Stokes et les EDP climatiques.

#### Crates de domaines multimodaux (`synop-vision`, `synop-audio`, `synop-3d`)
- **`synop-vision`** (équivalent `torchvision` + `timm`) : `VisionTransforms` / `VisionPipeline` (recadrage, retournement, jitter, normalisation, Mixup/CutMix), `roi_align_2d`, `nms_2d`, `box_iou_matrix`, `giou_loss_boxes`, `grid_sample_2d`, Swin `window_partition_2d`/`window_reverse_2d`, ainsi que `PatchEmbed2d`, `VitVisionBlock`, `ConvNeXtBlock`, `SwinTransformerBlock`, `MbConvBlock`, `SqueezeExcite2d`, `FeaturePyramidNetwork` et `DeformConv2d` (`DCNv2–v4`).
- **`synop-audio`** (équivalent `torchaudio`) : DSP en Rust pur (`stft`/`istft`, `LogMelFrontend` Slaney/HTK, `MfccFrontend` + Δ/ΔΔ, `GriffinLimVocoder`, `SincResampler` de Kaiser, `MuLawCodec`, `SpecAugmentTransform`, `rnnt_loss_fwd_bwd`) ainsi que des blocs vocaux neuronaux (**`ConformerBlock`**, **`RnntTransducerModel`**, **`ResidualVectorQuantizer` (RVQ)** et **`FsqQuantizer` (FSQ)**).
- **`synop-3d`** (3D et rendu neuronal) : **3D Gaussian Splatting** différentiable (`GaussianSplat3dScene`, projection de splat EWA + rastériseur par tuiles fwd/bwd), NeRF **`HashGrid`** multi-résolution **Instant-NGP** (`InstantNgpNerfModel`, `nerf_volume_render_fwd`/`bwd`), **`PointNet2SetAbstraction`** (adossé à `ball_query` et `farthest_point_sampling`) et **`VoxelRulebook` / `SubmanifoldSparseConv3d`** pour la perception LiDAR creuse (toutes les coordonnées spatiales strictement épinglées en FP32 sous `GATE-07`).

---

## 7. Liste de vérification rapide (Fondation → Couche 3)

Exécutez ces commandes isolées sur CPU dès que vous modifiez les dtypes cœur, les noyaux, l'autograd ou les crates de domaine :

```bash
# 1. Verify SSOT 6-language OpSchema codegen & no_std dtype invariants
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
CUDA_VISIBLE_DEVICES= cargo test -p synop-dtype -p synop-opschema

# 2. Verify HAL PAL, compute kernels, graph JIT/SYNPAOT3, and autograd/NN
CUDA_VISIBLE_DEVICES= cargo test -p synop-hal -p synop-compute -p synop-graph -p synop-autograd -p synop-nn

# 3. Verify Python E2E parity for Layers 0–3
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/test_foundation.py tests/python/test_hal.py \
  tests/python/test_layer1.py tests/python/test_layer2.py tests/python/test_layer3.py
```

---

**Suite** : Poursuivez avec [04 — Modèles et service à haut débit](04-models-and-serving.md) pour assembler ces blocs de Couche 3 en 31+ architectures complètes de modèles et les servir avec batching continu, caches KV paginés, arbres radix de préfixes et décodage spéculatif.
