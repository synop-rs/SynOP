# 03 — Pile cœur : HAL, Compute, Distribué, JIT, Autograd, NN et Domaines

Ce guide documente la **couche Fondation jusqu'à la couche 3** du workspace SynOP — le cœur purement Rust pour le calcul numérique, l'abstraction matérielle, la compilation, les réseaux de neurones et l'IA scientifique.

---

## 1. Fondation (`no_std`, zéro crate externe)

### `synop-dtype`
- **33 `ScalarDType`** : `F64`, `F32`, `F16`, `BF16`, `F128`, `C64`, `C128`, `C256`, **9 formats FP8** (`E4M3FN`, `E4M3FNUZ`, `E5M2`, `E5M2FNUZ`, `E4M3B11FNUZ`, `E8M0`, etc.), `FP4`/`MXFP4`/`NVFP4`, entiers signés/non signés (`I8`..`I64`, `U8`..`U64`), `Bool` et `BitPacked1` (impulsions 1 bit pour SNN).
- **26 schémas de quantification par blocs** : GGUF `Q4_0`, `Q4_1`, `Q4_K`, `Q5_0`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ2`/`IQ3`/`IQ4`, `NF4`, `MXFP4`, `NVFP4`, facteurs d'échelle par blocs `FP8`, ainsi que `QuantLayoutDescriptor` avec vérification d'alignement.
- **`PhiloxRng` basé sur compteur** et **newtypes numériques de domaine** (`FiniteF32`, `PositiveF32`, `LogProbF32`).

### `synop-opschema` & `synop-xtask`
- **63 opérateurs cœur (Core Ops)** épinglés en `.rodata` (`CORE_OP_TABLE`) sans aucune allocation sur le tas, dotés de drapeaux à bits fixes `OpFlags(u64)` et d'une politique de sûreté numérique à 5 axes.
- **`synop-xtask codegen`** : génère des liaisons synchronisées de schémas d'opérateurs pour **6 langages** (Rust, Python, TypeScript, C99/C++20, C#, Java, Kotlin) dans `generated/`. Vérifiez la parité à tout moment via `cargo run -p synop-xtask -- codegen --check`.

---

## 2. Couche 0 — Abstraction matériel et OS (`synop-hal`)

- **PAL OS multiplateforme à 13 lignes (`synop-hal::pal`)** : isole les différences Linux, Windows et macOS (mémoire virtuelle, `mmap`, mémoire JIT W^X, affinité de threads/NUMA, chargement dynamique de bibliothèques, transfert de handles IPC, `ForkGuard`) derrière une unique couche d'abstraction plateforme avec zéro `#[cfg(target_os)]` en dehors de la PAL.
- **Backend CPU parallèle** : pool de threads conscient de la topologie NUMA sans OpenMP, barrières sans verrouillage (lock-free), dispatch SIMD (AVX2/AVX-512/NEON) et prise en charge de l'exécution JIT W^X.
- **Profils d'accélérateurs** :
  - **NVIDIA CUDA (`SM70`..`SM121`)** : Volta/Ampere, Hopper `wgmma`, Blackwell Datacenter (`tcgen05` + TMEM), Blackwell Workstation (`SM120`), capture de CUDA Graph avec isolation VA par pool privé.
  - **AMD ROCm**, **Apple Metal** (UMA 4 niveaux zéro copie + Metallib AOT 3 niveaux), **Vulkan** (Timeline Semaphores), **Google TPU** (`PJRT`), **Edge NPU** et **périphériques neuromorphiques/personnalisés hors arbre (OOT)**.
- Un jeton unifié `HalEventToken` de 24 octets synchronise la complétion entre accélérateurs hétérogènes.

---

## 3. Couches 1 et 1.5 — Compute, Distribué et Graph JIT

### `synop-compute`
- **Noyaux d'attention** : dispatch FlashAttention 1–4, FlashAttention à longueur variable, Paged Attention Split-K, Absorbed MLA Paged Attention, Block Diffusion Attention, Sparse MSA-2 Attention et Cascade LSE Merge.
- **GEMM quantifiés et basse précision** : noyaux de multiplication matricielle natifs `FP8`, `NVFP4`, `MXFP4`, `NF4` et `Q4_0` aux côtés des matmul `f32`/`bf16`/`f16` et des noyaux unaires/binaires/broadcast/réduction (`sum_dim`, `mean_dim`, `argmax_dim`, `cat_dim`, `stack_dim`, `permute_nd`, `where_select`, `softmax`, `log_softmax`, `rmsnorm`, `layernorm`, `groupnorm`, `rope`, `swiglu`, `geglu`).
- **Scans temporels et séquentiels** : scan séquentiel fusionné (avec checkpointing Binomial Revolve), `parallel_associative_scan` (Mamba SSD / Gated DeltaNet / RWKV-7 / TTT) et scan DP en semi-anneau logarithmique (Log-Semiring).
- **Noyaux scientifiques et de domaine** : FFT 1D/2D (`SpectralOps`), Conv2d déformable (`DCNv2–v4`), noyaux de neurones impulsionnels (`LIF`/`PLIF`/`ALIF`/`AELIF`/`Izhikevich`), `bitpacked_spike_matmul` uniquement par additions en `BitPacked1`, agrégation creuse GNN, harmoniques sphériques E(3)/SE(3) et produits tensoriels de Clebsch-Gordan (`e3_cg_tp`), ainsi que rendu volumique 3D et opérations sur nuages de points.

### `synop-dist`
- **`DeviceMesh` N-D et `DTensor`** : spécifications de partitionnement (sharding) par pas ou orthogonales (`Shard`, `Replicate`, `Partial`).
- **Stratégies de parallélisme** : FSDP2 / HSDP (emplacements d'arène fixes, recouvrement sur 3 voies de flux), Tensor Parallelism (TP), Sequence Parallelism (SP), Context Parallelism (CP / `MagiSparse`) et Pipeline Parallelism (PP-1F1B).
- **Santé des collectives** : tampon circulaire d'enregistreur de vol (flight recorder) et vérifications NaN SWAR sur les charges utiles collectives.

### `synop-graph`
- **SSA IR et compilateur de fusion** : fusion d'opérateurs, élimination du code mort, planification mémoire et mise en cache binaire JIT par paliers / AOT (format `SYNPAOT3`).

---

## 4. Couche 2 — Tenseur autonome et E/S zéro Pickle

### `synop-tensor`
- **Algèbre linéaire par lots** : Cholesky, SVD, décomposition spectrale symétrique (`eigh`), résolution triangulaire et linéaire (`solve`), exponentielle matricielle (`expm`) et orthogonalisation de Newton-Schulz (moteur de l'optimiseur `Muon`).
- **Tenseurs creux** : formats `CSR`, `CSC`, `COO` et `BSR` avec GEMM creux-dense (`SpMM`) et multiplication matricielle dense-dense échantillonnée (`SDDMM`).

### `synop-io`
- **Formats de modèles zéro Pickle** : lecteurs/écrivains mappés en mémoire **Safetensors** et **GGUF v3** avec vérifications strictes des bornes et de la finitude — zéro risque d'exécution de code arbitraire.
- **DataLoader parallèle** : pipeline de préchargement sans verrouillage (`BatchPrefetchIter`) avec mélange déterministe par époque et sémantique de libération exempte d'interblocage.

---

## 5. Couche 3 — Autograd, Réseaux de neurones et Domaines multimodaux

### `synop-autograd`
- **4 modes de différentiation** :
  1. **Ruban en mode inverse (Reverse-Mode Tape)** (rétropropagation standard avec checkpointing)
  2. **Nombres duaux en mode direct / JVP** et **produits Hessien-vecteur (HVP)**
  3. **Différentiation de point fixe par le théorème des fonctions implicites (IFT)**
  4. **Adjoint d'EDO neuronale en temps continu (Neural ODE)** et dérivées PINN d'ordre $k$

### `synop-nn`
- **12 optimiseurs** : `SGD` (momentum/Nesterov), `Adam`, `AdamW`, `Muon` (orthogonalisation spectrale de Newton-Schulz), `Lion`, `L-BFGS`, `Adagrad`, `Adadelta`, `RMSprop`, `RAdam`, `NAdam`, `Adafactor` — tous compatibles avec `step_verified(VerifiedGrads<'_>)`.
- **Blocs de séquences et Transformers modernes** : `Linear`, `QuantizedLinearQ4_0`, `Embedding`, `RmsNorm`, `LayerNorm`, `GroupNorm`, `Conv1d/2d/3d`, `DeformConv2d`, `MultiHeadAttention` (MHA/GQA/MQA), `UniversalAttention`, `LinearAttention`, `SsmBlock` (Mamba), `TttLinearBlock`, `LlamaBlock`, `LoopedTransformerBlock`, `MoeLayer` / `UniversalMoeBlock` (avec `AuxLossFreeBiasState`), `HyperConnection` / `ManifoldHyperConnection` (`mHC-Raon`), `EngramMemoryBlock`, `HNetBlock`, `ConditionedDiTBlock`, `KvCache`.
- **Ébaucheurs de décodage spéculatif (Speculative Decoding Drafters)** : `DSparkConfidenceDrafter`, `DFlashBlockDiffusionDrafter`, `MtpDepthHead`, `MtpModuleChain`.
- **Pile complète de réseaux de neurones impulsionnels (SNN)** : `LifNeuron`, `PlifNeuron`, `AlifNeuron`, `AelifNeuron`, `AelifSpikingBlock`, `IzhikevichNeuron`, `SpikformerBlock`, `BitPackedSpikeLinear`, `EpropLinear`, `StdpSynapse`.
- **Réseaux de neurones sur graphes (GNN) et couches équivariantes** : `GcnConv`, `GatV2Conv`, `GraphSageConv`, `GinConv`, `MpnnEdgeConv`, `RGcnConv`, `GraphTransformerGpsBlock`, `EquivariantTpLayer`, `Fno2dBlock` (opérateur neuronal de Fourier).

### Crates de domaines (`synop-vision`, `synop-audio`, `synop-3d`)
- **`synop-vision`** : transformations d'images, RoI Align, NMS, PatchEmbed, briques de vision ViT/ConvNeXt/UNet/DiT, attention déformable multi-échelle.
- **`synop-audio`** : `STFT` / `iSTFT`, `LogMelSpectrogram`, `MFCC`, `Conformer`, perte de transducteur `RNN-T`, quantification vectorielle résiduelle (`RVQ`), quantification scalaire finie (`FSQ`), frontaux Whisper/Codec-LM.
- **`synop-3d`** : rastériseur par tuiles 3D Gaussian Splatting (`3DGS`), NeRF `HashGrid` multi-résolution Instant-NGP, `PointNet++`, Ball Query, échantillonnage par points les plus éloignés (`FPS`) et convolutions 3D creuses sur sous-variété `VoxelRulebook`.
