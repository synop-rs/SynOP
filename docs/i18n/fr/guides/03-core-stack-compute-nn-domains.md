# 03 — Pile centrale : HAL, Calcul, Autograd, NN & Domaines

:::tldr
- **Objectif** | Maîtriser le cœur numérique pure-Rust de SynOP, de `synop-dtype` à la PAL matériel, aux noyaux de calcul, au partitionnement distribué, au JIT SSA, à l'autograd et aux crates de domaine.
- **Ordre** | DAG acyclique : Fondation (`synop-dtype`, `synop-opschema`) → Couche 0 (`synop-hal`) → Couche 1/1.5 (`synop-compute`, `synop-dist`, `synop-graph`) → Couche 2 (`synop-tensor`, `synop-io`) → Couche 3 (`synop-autograd`, `synop-nn`, `vision`/`audio`/`3d`).
- **Garantie** | Zéro crate runtime externe, `#![forbid(unsafe_code)]` au-dessus des frontières matériel et aucune recompilation circulaire.
:::

---

## 1. Pile d'exécution centrale

SynOP impose un DAG de crates strictement acyclique, des types scalaires `#![no_std]` bare-metal jusqu'aux couches neuronales multimodales. L'`unsafe` matériel reste confiné dans `synop-hal` et les ponts noyaux bas niveau, de sorte que modifier une couche dans `synop-nn` ne recompile jamais les étages inférieurs.

```mermaid
flowchart TD
    subgraph FND["Fondation &amp; PAL matériel"]
        DTYPE["synop-dtype<br/>33 DTypes &amp; 26 Quant"]
        SCHEMA["synop-opschema<br/>63 ops centraux SSOT"]
        HAL["synop-hal<br/>PAL 13 lignes &amp; 6 backends"]
        DTYPE --> HAL
        SCHEMA --> HAL
    end

    subgraph COMP_AUTO["Calcul, Échelle &amp; Autograd"]
        COMP["synop-compute<br/>Allocateur, FlashAttn, Scans"]
        DIST["synop-dist &amp; synop-graph<br/>DTensor/FSDP2 &amp; JIT SSA"]
        TIO["synop-tensor &amp; synop-io<br/>Algèbre/Creux &amp; IO Mmap"]
        AUTO["synop-autograd<br/>4 modes diff &amp; 12 optims"]
        COMP --> TIO
        COMP --> AUTO
        DIST --> AUTO
        TIO --> AUTO
    end

    subgraph NN_DOM["NN &amp; Domaines"]
        NN["synop-nn<br/>LLM, MoE, SNN &amp; GNN"]
        VIS["synop-vision<br/>ViT, Swin, RoIAlign"]
        AUD["synop-audio<br/>STFT, Conformer, RVQ"]
        D3["synop-3d<br/>3DGS, HashGrid NeRF"]
        NN --> VIS
        NN --> AUD
        NN --> D3
    end

    HAL --> COMP
    HAL --> DIST
    AUTO --> NN
```

:::cards
@card [DTYPE] Stockage logique vs physique
`synop-dtype` sépare les éléments logiques (33 `ScalarDType`) du compactage `StorageFormat` sur 8 octets (`Dense`, `BlockQuantized`, `PackedSubByte`, `BitPacked1`, `CustomFloat`, `CustomQuant`). Intègre `PhiloxRng`/`Philox4x32` déterministes et les newtypes anti-`NaN` (`FiniteF32`..`LogProbF32`).

@card [SSOT] 63 ops centraux & codegen 6 langages
`synop-opschema` fige 63 opérateurs répartis sur 14 domaines hexadécimaux dans `CORE_OP_TABLE` alignée 64 o en `.rodata` + `CORE_OP_SLOTS` $O(1)$ de 7 Kio avec `OpFlags(u64)`, `FiveAxisNumericPolicy` et `SymDim` sûr sur ARM64. `synop-xtask codegen` synchronise Rust, Python, TS, C99/C++20, C# et Java/Kotlin.

@card [PAL] Pare-feu OS 13 lignes & zéro OpenMP
Aucun `#[cfg(target_os)]` n'existe hors de `synop-hal::pal`. Chargement dynamique de pilotes (`DynamicLib`), pages JIT W^X (`WxCodeBuffer`), `ForkGuard`, `CpuWorkStealingPool` sans verrou (sans `libgomp`/`libiomp5`), `DenormalGuard` et `HalEventToken` 24 o isolent chaque OS et accélérateur.

@card [NOYAUX] FlashAttn 1–4, Quant & Scans
`ComputeContext` associe un `ExecutionStream` à un `CachingAllocator` en puissances de deux (`PooledBuffer`), FlashAttention 1–4 auto-dispatchée (`wgmma`/`tcgen05`), attention paginée MLA absorbée, matmuls quantifiés 26 schémas et scans associatifs/SSM en temps linéaire.
:::

---

## 2. Flux d'une étape forward-backward

Chaque étape d'entraînement traverse `DenseTensor`, les noyaux sur pool, le `Tape` en mode inverse et `VerifiedGrads` afin qu'aucun gradient `NaN` ou `Inf` ne corrompe jamais les moments d'optimiseur.

```mermaid
sequenceDiagram
    autonumber
    participant User as Code utilisateur
    participant Tensor as DenseTensor
    participant Alloc as Allocateur / Noyau
    participant Tape as AutogradTape
    participant VGrads as VerifiedGrads
    participant Opt as Optimiseur

    User->>Tensor: Construire entrées &amp; feuilles
    User->>Tape: tape.leaf(x) &amp; forward_train()
    Tape->>Alloc: Lancer noyau fusionné (PooledBuffer)
    Alloc-->>Tape: Tenseur sortie + contexte VJP
    User->>Tape: mse_loss() &amp; backward_from_loss()
    Tape-->>VGrads: GradStore vers try_from_slice()
    Note over VGrads: Bloque tout NaN / Inf avant mise à jour
    VGrads->>Opt: step_verified(params_mut, verified)
    Opt-->>User: Paramètres mis à jour
```

:::steps
#### 1. Allouer les tenseurs et enregistrer les feuilles
Construisez les tampons `DenseTensor` via le `CachingAllocator` en puissances de deux indépendant du matériel (`PooledBuffer` RAII) et attachez entrées/paramètres sur un `Tape` neuf via `tape.leaf(...)`.

#### 2. Exécuter les noyaux forward et enregistrer le graphe VJP
Appelez `layer.forward_train(...)` pour dispatcher les noyaux fusionnés de `synop-compute` (`flash_attn_dispatch`, `rmsnorm`, `rope`, `swiglu`, `ssm_scan`) tout en enregistrant des fermetures backward légères sur `Tape`.

#### 3. Calculer la perte et différencier
Évaluez l'objectif scalaire (`tape.mse_loss`) et appelez `tape.backward_from_loss(loss_id)` pour remplir `GradStore`. Écrêtez les normes avec `clip_grad_norm_` ou mettez à l'échelle les pertes en précision mixte via `GradScaler` et `GradAccumulator`.

#### 4. Filtrer par `VerifiedGrads` et faire avancer l'optimiseur
Encapsulez les gradients bruts dans `VerifiedGrads::try_from_slice(&raw_grads)` puis appelez `opt.step_verified(...)` (avec l'un des 12 optimiseurs et 9 ordonnanceurs de LR tels que `CosineWarmupScheduler` ou `OneCycleLR`).
:::

:::tabs group=lang
@tab [py] Python (synop.autograd + synop.nn)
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

@tab [rs] Rust (synop_autograd + synop_nn)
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
:::

---

## 3. Compromis Eager vs graphe compilé & précision

Choisissez le `Tape` eager pour le contrôle de flux dynamique et le débogage, ou abaissez les traces chaudes dans `synop-graph` pour obtenir des noyaux fusionnés, une planification mémoire statique sans aléa et des bundles AOT sans chauffe.

:::compare
@col a Tape eager (`synop-autograd`)
- **Exécution** : Dispatch direct `Tier 0` via `ComputeContext` ; gère branchements dynamiques, lots irréguliers et routage H-Net sans défaut de garde.
- **4 modes de différenciation** : Inverse `Tape`/`TrackedTensor`, Direct `DualTensor`/`jvp`/`HvpLinearOperator`/`kth_directional_derivative`, Implicite `ImplicitIftSolver` (mémoire $O(1)$ pour DEQ/QP) et `NeuralOdeAdjoint`/`pinn_pde_derivatives`.
- **Maîtrise mémoire** : S'associe au checkpointing d'activations Binomial Revolve (mémoire $O(\log T)$ sur les longs scans séquentiels).

@col b Graphe SSA statique (`synop-graph`)
- **Pipeline en 4 étapes** : `GraphTracer` → `IrGraph` SSA sur arène → `dce_pass` & `cse_pass` bornée par époque → `fusion_pass`/`general_fusion_pass` (`FusedAddRmsNorm`, `FusedBiasAct`, `FusedRegionIr`) → `MemoryPlanner` (`StorageLoc::Slot(i)` + `PointsToAliasDb::verify_hazard_free()` prouvant zéro chevauchement WAW/WAR).
- **JIT multi-niveaux (`TieredJitEngine`)** : Tier 1 rejeu tracé (`GuardKey7Layer` / `SymbolicGuardCache`) ; Tier 2 NVRTC + `CudaGraphService` (`GraphExecutor`) ou JIT W^X x86_64 AVX2 (`emit_x86_64_avx2_kernel`).
- **AOT sans chauffe** : Tier 3 (`JitTier::Tier3AotFrozen`) exporte/charge des bundles binaires `SYNPAOT3` vérifiés par somme de contrôle.
:::

### Choisir la précision FP8 & quantifiée par blocs

| Format FP8 | Bits (E/M) & plage | Rôle par défaut | Note matériel / codec |
| :--- | :--- | :--- | :--- |
| **`F8E4M3FN`** | 4E / 3M, max `448.0`, sans Inf | Activations & poids forward | Défaut sur NVIDIA Hopper/Blackwell ; la mantisse étendue préserve la perplexité. |
| **`F8E5M2`** | 5E / 2M, max `57344.0`, Inf/NaN IEEE | Gradients backward (`dY`, `dX`) | Large plage dynamique évitant l'underflow de gradient en entraînement. |
| **`F8E8M0FNU`** | 8E / 0M, échelle pure $2^{e-127}$ | Exposant de bloc partagé (`MXFP4`/`6`/`8`) | Addition d'exposant par décalage pur sur matériel OCP Microscaling. |
| **`F8E4M3FNUZ` / `F8E5M2FNUZ` / `F8E4M3B11FNUZ`** | Variantes sans zéro négatif | AMD CDNA3 (MI300), Graphcore/Gaudi | `Fp8Codec` fournit des vérifications NaN SWAR 8 voies sans branchement pour les 9 formats FP8. |

Le dimensionnement des tampons quantifiés par blocs est protégé contre les débordements et vérifié en alignement à coût runtime nul via `StorageFormat::BlockQuantized(scheme).checked_byte_size(numel)` (appuyé sur `QuantBlockSpec` et `BlockAlignmentGuard`) :

$$
\text{Total Bytes} = \frac{N_{\text{params}}}{\text{block\_elements}} \times \left(\text{data\_block\_bytes} + \text{per\_block\_scale\_bytes}\right)
$$

---

## 4. Modules de domaine (`synop-nn`, `vision`, `audio`, `3d`)

Changez d'onglet pour parcourir les briques neuronales de couche 3 couvrant séquences/LLM/SNN/GNN, vision par ordinateur, DSP audio et rendu neuronal 3D.

:::tabs group=domain
@tab [nn] NN central, LLM, SNN & GNN
- **Attention & séquences** : `Linear`, `QuantizedLinearQ4_0`, `Embedding`, `RmsNorm`, `LayerNorm`, `GroupNorm`, `MultiHeadAttention` (MHA/GQA/MQA), `UniversalAttention` (MHA/GQA/MQA/MLA + RoPE/ALiBi/Partial-RoPE), `SparseAttentionBlock` (`AvgPoolCompressor`, `SoftmaxPoolCompressor`, `FpsL2KMeansCompressor`), `LinearAttention`, `SsmBlock`, `TttLinearBlock`, `LlamaBlock`, `LoopedTransformerBlock`, `ConditionedDiTBlock`, `KvCache`.
- **MoE & autoroutes variétales** : `MoeLayer`, `UniversalMoeBlock` (`SharedExpertBranch`, `SwiGluExpertBank`, `AuxLossFreeBiasState` façon DeepSeek, `LatentBottleneckProjector`) ; `StandardResidual`, `GatedResidualConnection`, `AttentionResidualConnection`, `HyperConnection`, `ManifoldHyperConnection` (`RaonHelmertRadialProjector` $O(1)$ ou `SinkhornKnoppProjector`).
- **Mémoire & spéculation** : `EngramMemoryBlock` (LUT N-gram multi-têtes), `HNetBlock` (`DynamicChunkRouter`), `DSparkConfidenceDrafter`, `DFlashBlockDiffusionDrafter`, `MtpDepthHead` / `MtpModuleChain`.
- **Réseaux à impulsions (`synop-nn::snn`)** : `LifNeuron`, `PlifNeuron`, `AlifNeuron`, `AelifNeuron`/`AelifSpikingBlock` (`aelif_step`/`aelif_step_bwd` fusionnés), `IzhikevichNeuron`, `BitPackedSpikeLinear` sans multiplication (`BitPackedWord` + `ActiveBitIter` + `bitpacked_spike_matmul`), `SpikformerBlock`, `EpropLinear` en mémoire $O(1)$ et `StdpSynapse` local.
- **GNN & scientifique (`synop-nn::gnn`, `specialized`, `scientific`)** : `GcnConv`, `GatV2Conv`, `GraphSageConv`, `GinConv`, `MpnnEdgeConv`, `RGcnConv`, `GlobalGraphPool`, `GraphTransformerGpsBlock` (sur `GraphBatch` CSR) ; `EquivariantTpLayer` E(3)/SE(3) (`spherical_harmonics_l012` + `e3_cg_tp`) ; `Fno2dBlock` / `SpectralConv1d` / `SpectralConv2d` complexes `C64`.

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

@tab [vision] Vision (synop-vision)
Équivalent pure-Rust de `torchvision` + `timm` sans aucune dépendance externe de traitement d'image.

| Catégorie | Primitives & blocs |
| :--- | :--- |
| **Pipelines d'augmentation** | `VisionTransforms`, `VisionPipeline` (recadrage, retournement, jitter couleur, normalisation, Mixup, CutMix) |
| **Détection & ops spatiales** | `roi_align_2d`, `nms_2d`, `box_iou_matrix`, `giou_loss_boxes`, `grid_sample_2d`, `window_partition_2d` / `window_reverse_2d` Swin |
| **Blocs backbone & neck** | `PatchEmbed2d`, `VitVisionBlock`, `ConvNeXtBlock`, `SwinTransformerBlock`, `MbConvBlock`, `SqueezeExcite2d`, `FeaturePyramidNetwork`, `DeformConv2d` (`DCNv2–v4`) |

@tab [audio] DSP Audio (synop-audio)
Équivalent pure-Rust de `torchaudio` réunissant traitement du signal frontal, parole neuronale et codecs audio.

| Catégorie | Primitives & blocs |
| :--- | :--- |
| **DSP spectral & forme d'onde** | `stft` / `istft`, `LogMelFrontend` Slaney & HTK, `MfccFrontend` (+ $\Delta$/$\Delta\Delta$), `GriffinLimVocoder`, `SincResampler` Kaiser, `MuLawCodec`, `SpecAugmentTransform` |
| **Alignement & modèles parole** | `rnnt_loss_fwd_bwd` (appuyé sur `log_semiring_dp_scan`), `ConformerBlock`, `RnntTransducerModel` |
| **Codecs audio neuronaux** | `ResidualVectorQuantizer` (RVQ), `FsqQuantizer` (FSQ) |

@tab [3d] 3D / 3DGS / NeRF (synop-3d)
Rendu neuronal différentiable, nuages de points et convolutions LiDAR creuses avec toutes les coordonnées spatiales strictement épinglées en `F32` sous `GATE-07`.

| Domaine | Structures & noyaux clés |
| :--- | :--- |
| **3D Gaussian Splatting** | `GaussianSplat3dScene`, projection EWA différentiable + rastériseur par tuiles (fwd/bwd) |
| **Instant-NGP NeRF** | `InstantNgpNerfModel`, `HashGrid` multi-résolution, `nerf_volume_render_fwd` / `nerf_volume_render_bwd` |
| **Nuages de points** | `PointNet2SetAbstraction` appuyé sur `synop-tensor::sparse_spatial` (`ball_query`, `farthest_point_sampling`, `knn_search`, `radius_search`) |
| **Voxels 3D creux** | `VoxelRulebook`, `SubmanifoldSparseConv3d` pour la perception LiDAR |
:::

---

## 5. Référence approfondie

:::details 26 formats de quantification, 33 ScalarDTypes & table FP8
### 33 `ScalarDType` adressables à l'octet (enum 1 octet à niche NonZero)

| Groupe | Variantes concrètes | Largeur (octets) | Usage principal |
| :--- | :--- | :---: | :--- |
| **Flottants standard & étendus** | `F16`, `BF16`, `TF32`, `F32`, `F64`, `F128` | 2, 2, 4, 4, 8, 16 | Poids/activations LLM `BF16` ; poids maîtres, accumulateurs & coords 3D `GATE-07` en `F32` ; EDO/EDP raides en `F64`/`F128`. |
| **Nombres complexes** | `C32`, `C64`, `C128`, `C256` | 4, 8, 16, 32 | `SpectralConv1d`/`2d`, frontends FFT/STFT audio, `Fno2dBlock`. |
| **9× formats FP8** | `F8E4M3FN`, `F8E5M2`, `F8E4M3FNUZ`, `F8E5M2FNUZ`, `F8E8M0FNU`, `F8E5M3FNU`, `F8E3M4`, `F8E4M3`, `F8E4M3B11FNUZ` | 1 | Tensor Cores FP8 Hopper/Blackwell/MI300, scaling delayed-amax, exposants de bloc OCP MX. |
| **Booléen & entiers** | `Bool`, `U8`, `I8`, `U16`, `I16`, `U32`, `I32`, `U64`, `I64`, `U128`, `I128` | 1–16 | Masques, IDs de jetons, indices CSR/COO, compteurs Philox, charges quantifiées. |
| **Entiers quantifiés affines** | `QInt8`, `QUInt8`, `QInt32` | 1, 1, 4 | Inférence INT8 par tenseur/canal et accumulation INT32. |
| **Sous-octet & compacté** *(via `StorageFormat`)* | `PackedSubByte(FP4_E2M1FN)` (`fp4_e2m1_x2`), `BlockQuantized(Mxfp4E2M1 / Nvfp4E2M1)`, `BitPacked1`, `CustomQuant(CustomQuantId)` (`0x8000..=0xFFFF`) | 0,5 o / 1 bit | Blackwell NVFP4/MXFP4 (2 élém./octet), trains d'impulsions SNN `BitPackedWord` 64 bits (8 o / 64 impulsions) et formats hors-arbre. |

### 26 `QuantScheme` natifs & empreintes mémoire

| Famille | Schémas (`QuantScheme`) | Géométrie de bloc (`élém. → octets`) | bpw effectif | RAM 7B | RAM 70B |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **GGUF inline (13)** | `GgufQ4_0`, `GgufQ4_1`, `GgufQ8_0`, `GgufQ4_K`, `GgufQ5_K`, `GgufQ6_K`, `GgufQ2_K`, `GgufQ3_K`, `GgufIq1S`, `GgufIq2Xxs`, `GgufIq3Xxs`, `GgufIq4Nl`, `GgufIq4Xs` | `Q4_0`: 32 → 18 o (échelle `F16`)<br>`Q4_K`: 256 → 144 o (`F16`+6b)<br>`Q6_K`: 256 → 210 o<br>`Q8_0`: 32 → 34 o (échelle `F16`) | `Q4_0`: 4,50<br>`Q4_K`: 4,50<br>`Q6_K`: 6,56<br>`Q8_0`: 8,50 | 3,94 Go<br>3,94 Go<br>5,74 Go<br>7,44 Go | 39,4 Go<br>39,4 Go<br>57,4 Go<br>74,4 Go |
| **OCP MX & NVFP4 (6)** | `Mxfp4E2M1`, `Nvfp4E2M1`, `Mxfp6E2M3`, `Mxfp6E3M2`, `Mxfp8E4M3`, `Mxfp8E5M2` | `MXFP4`: 32 → 16 o + 1 o `E8M0`<br>`NVFP4`: 16 → 8 o + 1 o `E4M3FN` + échelle `F32` | `MXFP4`: 4,25<br>`NVFP4`: 4,50<br>`MXFP6`: 6,25 | 3,72 Go<br>3,94 Go<br>5,47 Go | 37,2 Go<br>39,4 Go<br>54,7 Go |
| **Poids seuls & ternaire (7)** | `Nf4`, `AwqInt4`, `GptqInt4`, `BitNet158`, `BnbFp4`, `HqqInt4`, `HqqInt2` | `NF4`: 64 → 32 o (échelle 2 niveaux)<br>`AWQ`/`GPTQ`: 128 → 64 o + `F16`<br>`BitNet158`: 128 → 32 o (ternaire) | `NF4`: ~4,13<br>`AWQ/GPTQ`: ~4,25<br>`BitNet158`: ~2,25 | 3,61 Go<br>3,72 Go<br>1,97 Go | 36,1 Go<br>37,2 Go<br>19,7 Go |
:::

:::details 12 optimiseurs fusionnés, 4 modes autograd & distribué (`synop-dist`)
### 4 modes de différenciation (`synop-autograd`)

| Mode | Point d'entrée API | Profil de coût | Quand le choisir |
| :--- | :--- | :--- | :--- |
| **1. Tape en mode inverse** | `Tape`, `TrackedTensor`, `GradStore` | Passe backward $O(1)$ pour une perte scalaire sur $N$ paramètres | Apprentissage profond standard ($N \gg 1$ entrées, 1 perte scalaire) ; à coupler au checkpointing `synop-graph`. |
| **2. Mode direct Dual / JVP / HVP** | `DualTensor`, `ForwardDualGuard`, `jvp`, `HvpLinearOperator`, `kth_directional_derivative` | $O(1)$ par direction d'entrée ; $H \cdot v$ exact sans hessienne $N \times N$ | Peu d'entrées / beaucoup de sorties, Newton-CG/gradients naturels, dérivées directionnelles d'ordre $k$. |
| **3. Théorème des fonctions implicites (IFT)** | `ImplicitIftSolver` | Mémoire $O(1)$ indépendante du nombre d'itérations forward | DEQ, couches convexes/QP différentiables, solveurs physiques à point fixe ($f(x^*, \theta) = 0$). |
| **4. Adjoint Neural ODE continu** | `NeuralOdeAdjoint`, `pinn_pde_derivatives` | Mémoire $O(1)$ sur un intervalle continu $[t_0, t_1]$ | Flux normalisants continus, trajectoires flow-matching, séries irrégulières, PINN. |

### Les 12 optimiseurs intégrés (avec `step_verified(VerifiedGrads<'_>)`)

| Optimiseur | État / param | Mécanisme clé | Cas d'usage idéal |
| :--- | :---: | :--- | :--- |
| **`Sgd`** | 1× (momentum) | Momentum heavy-ball / Nesterov | CNN vision (ResNet/ConvNeXt), baselines de politique RL. |
| **`Adam`** | 2× (`m`, `v`) | 1er et 2e moments adaptatifs (L2 couplé) | Petits modèles, prototypage rapide, critiques RL. |
| **`AdamW`** | 2× (`m`, `v`) | Décroissance de poids découplée | Défaut universel pour Transformers, embeddings, biais, normes. |
| **`Muon`** | 1× (momentum) | Orthogonalisation Newton-Schulz en 5 étapes (`muon_newton_schulz_5`) | Matrices cachées 2D en pré-entraînement LLM/ViT (avec `AdamW` sur les params 1D). |
| **`Lion`** | 1× (`m`) | Mise à jour momentum par signe | Vision/diffusion grands lots ; divise par deux la RAM d'optimiseur. |
| **`Lbfgs`** | Historique $2m$ | Courbure quasi-Newton à mémoire limitée | PINN, couches physiques implicites, petits ajustements scientifiques. |
| **`Adafactor`** | Factorisé $O(\sqrt{N})$ | Seconds moments factorisés lignes/colonnes | Fine-tuning LLM mono-GPU sous contrainte mémoire. |
| **`RMSprop`** | 1× (`v`) | EMA des gradients au carré | RNN, têtes de valeur RL en ligne non stationnaires. |
| **`Adagrad`** | 1× (`v`) | Mise à l'échelle par cumul des gradients au carré | Embeddings creux et tables de recommandation. |
| **`Adadelta`** | 2× | Mises à jour à fenêtre glissante cohérentes en unité | Modèles de séquence historiques sans LR. |
| **`RAdam`** | 2× (`m`, `v`) | Rectification de variance sur les premières étapes | Entraînements Transformer sans warmup. |
| **`NAdam`** | 2× (`m`, `v`) | Anticipation Nesterov + Adam | Convergence régulière tabulaire/NLP. |

### Parallélisme N-D composable (`synop-dist`)

`synop-dist` charge dynamiquement `libnccl.so.2` (`NcclCollectiveBackend`, plus `InProcessCollectiveBackend` pour les tests déterministes) et expose `DeviceMesh` (`init_device_mesh`, `submesh`, `flatten`) ainsi que `DTensor` (`Placement::Shard(dim)`, `Replicate`, `Partial`). Chaque collective embarque un tampon circulaire boîte noire et des vérifications NaN SWAR sur les charges utiles.

| Stratégie | Primitive SynOP | Élément partitionné | Schéma comm | Quand la choisir |
| :--- | :--- | :--- | :--- | :--- |
| **FSDP2 (1D)** | `fully_shard` / `FullyShardedModel` | Poids, gradients, états optimiseur | AllGather + ReduceScatter recouverts sur 3 voies | Défaut 7B–70B lorsqu'une couche tient sur 1 GPU. |
| **HSDP (2D)** | `fully_shard` sur `("replicate", "shard")` | Partitionne intra-nœud, réplique inter-nœuds | AG/RS NVLink + AllReduce inter-nœuds périodique | Clusters multi-nœuds avec IB/Ethernet plus lent que NVLink. |
| **Tensor Parallel (TP)** | `ColwiseParallelLinear`, `RowwiseParallelLinear`, `TensorParallelMlp` | Dimension cachée des matmuls | 2× AllReduce par couche | Couche/KV dépassant 1 GPU ou décodage basse latence NVLink. |
| **Sequence Parallel (SP)** | Composé avec TP sur norm/dropout | Dimension séquence hors matmuls TP | ReduceScatter + AllGather | Toujours coupler à TP en entraînement pour réduire les activations répliquées. |
| **Context Parallel (CP)** | `RingAttentionCp`, `UlyssesAllToAllCp`, `MagiSparseCpEngine` | Dimension séquence sur l'attention | KV P2P en anneau / AllToAll tête-vers-seq / clips creux | Entraînement contexte long (`32k–1M+` jetons). |
| **Expert Parallel (EP)** | `MoEAllToAllDispatcher`, `LatentMoEAllToAllDispatcher` | Experts MoE entre rangs | Dispatch/combine AllToAll de jetons | MoE creux (DeepSeek V3/V4, Mixtral, Qwen3-MoE, 64–256 experts). |
| **Pipeline Parallel (PP)** | `PipelineSchedule1F1B` | Couches entre nœuds | Envoi/réception P2P activations/gradients | Modèles 100B+ sur nombreux nœuds avec micro-batching. |

```python
import synop
from synop import dist

# 2-rank in-process mesh (swap for NCCL across GPUs with identical API)
mesh = dist.DeviceMesh.in_process([2], ["tp"])
global_w = synop.Tensor.from_list([float(i) for i in range(16)], [4, 4])

# Shard row-wise across "tp" -> each rank owns a [2, 4] local shard
sharded = dist.distribute_tensor(mesh, global_w, [dist.Placement.shard(0)])
assert sharded.global_shape == [4, 4]
assert [s.shape for s in sharded.local_shards()] == [[2, 4], [2, 4]]
```
:::

:::details Noyaux d'attention, scans, algèbre linéaire, creux & I/O (`synop-compute`, `synop-tensor`, `synop-io`)
### Catalogue des noyaux d'attention (`synop-compute`)

| Point d'entrée noyau | Cas idéal | Mécanique |
| :--- | :--- | :--- |
| `flash_attn_dispatch` | Entraînement & prefill | Sélectionne auto FA1/FA2 tuilé, FA3 Hopper `wgmma` (`flash_attn_fa3_hopper_wgmma_bf16`) ou FA4 Blackwell `tcgen05` (`flash_attn_fa4_blackwell_tcgen05_bf16`) via `resolve_flash_attention_version`. |
| `flash_attn_varlen` | Lots irréguliers compactés | Attention à longueur variable sans padding via offsets cumulés `cu_seqlens`. |
| `paged_attention_splitk` | Décodage contexte long | Découpe les longues séquences KV entre threadblocks sur des pages physiques non contiguës. |
| `absorbed_mla_paged_attention` | MLA DeepSeek V2/V3/V4 | Absorbe $W_{UK}$/$W_{UV}$ dans Q/O et opère directement sur les pages latentes compressées $c_{KV}$ (4–16× moins de RAM KV). |
| `block_diffusion_attn_fwd` | LLaDA / TiDAR / DFlash | Masques préfixe causal + bloc bidirectionnel en une passe (`BlockDiffMaskTag`). |
| `msa2_shared_kv_sparse_attn_fwd` | Contexte creux ultra-long | Sélection top-$k$ par blocs en deux étapes (`msa2_exp_free_block_score_topk`) sur pages KV compressées partagées. |
| `cascade_merge_lse` | Cache de préfixes & Ring CP | Fusion exacte log-sum-exp (`LSE`) entre préfixe partagé + suffixe ou tranches distribuées. |

- **GEMM quantifié & primitives cœur** : `cuda_fp8_tensorcore_gemm_raw`, `cuda_nvfp4_tensorcore_gemm_raw`, `quant_matmul` (les 26 `QuantScheme`), `quantized_linear_q4_0`, `rmsnorm`, `layernorm`, `groupnorm`, `rope`, `partial_rope_fwd`, `swiglu`, `geglu`, `softmax`, `log_softmax`, `sum_dim`, `mean_dim`, `argmax_dim`, `cat_dim`, `stack_dim`, `permute_nd`, `where_select`.
- **Scans temporels & de séquence** : `ssm_scan`/`ssm_scan_bwd` séquentiels fusionnés (checkpointing Binomial Revolve $O(\log T)$), `parallel_associative_scan` efficace en travail (Mamba-2 SSD, Gated DeltaNet, RWKV-7, `linear_attention_recurrence`, `ttt_linear_inner_step`) et `log_semiring_dp_scan` (CTC, RNN-T, CRF).

### Algèbre linéaire & formats creux (`synop-tensor`)

- **BLAS dense & solveurs** : `einsum` (`EinsumSpec`), `scaled_mm` FP8/MX, `grouped_mm` MoE, `ExactDecompositionEngine` par lots, `KrylovIterativeSolver` et `RandomizedSpectralEngine` (CPU & `cuSOLVER` : Cholesky, SVD, `eigh`, `solve` LU/QR/triangulaire, `expm`, `muon_newton_schulz_5`).
- **Indexation spatiale (`synop-tensor::sparse_spatial`)** : `knn_search`, `ball_query`, `radius_search`, `farthest_point_sampling`.

| Format | Structure | Charge idéale | Opérations clés |
| :--- | :--- | :--- | :--- |
| **CSR** | `CsrMatrix` | SpMV/SpMM par lignes, passage de messages GNN | `SpMM`, `scatter_reduce`, `scatter_softmax` (CPU & GPU) |
| **CSC** | `CscMatrix` | Résolutions creuses par colonnes & transposées CSR | Collecte par colonne, facteurs LU/Cholesky creux |
| **COO** | `CooMatrix` | Construction incrémentale de graphes & ingestion d'arêtes | Tri/fusion rapide vers CSR/CSC, `SDDMM` |
| **BSR** | `BsrMatrix` | Attention creuse par blocs & élagage 2:4 / 16×16 | `SpMM` & `SDDMM` tuilés par blocs |

### Checkpoints sans Pickle & DataLoader (`synop-io`)

Pickle (`.pt`/`.pth`) exécute du bytecode Python arbitraire au chargement et reste banni. `synop-io` ne lit que des formats binaires bornés sur `MmapFile` zéro-copie :
- **Safetensors v1** (`load_safetensors`, `save_safetensors`, `serialize_safetensors_with_metadata`) : Validation exacte des offsets d'octets et contrôles de finitude optionnels.
- **GGUF v3** (`GgufFile`, `GgufWriter`) : Accès mmap direct pour `F32`, `F16`, `BF16`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` et `IQ2_XXS` sans copie préalable de déquantification.
- **DataLoader sans interblocage** (`ParallelDataLoader` / `BatchPrefetchIter`) : Mélange déterministe par époque (`SamplerKind`), file de préchargement bornée sans verrou et arrêt propre sur sortie anticipée ou `Ctrl-C`.
:::

:::details PAL OS 13 lignes & 6 backends accélérateurs (`synop-hal`)
### PAL OS multiplateforme en 13 lignes (`synop-hal::pal`)

| Ligne PAL | Abstraction | Garanties Linux / macOS / Windows |
| :--- | :--- | :--- |
| **1–2. VM & `mmap`** | `OsPal::vm_reserve` / `mmap_readonly` | Réservation/validation alignée sur page et mappage poids lecture seule zéro-copie. |
| **3. Huge Pages / THP** | `HugePagePolicy`, `THP_THRESHOLD_BYTES` | Conseille THP (`MADV_HUGEPAGE` / grandes pages) pour réduire les défauts TLB. |
| **4. Pages JIT W^X** | `WxCodeBuffer` | Alloue `RW`, écrit le code, vide l'I-cache, bascule en `RX` (jamais `RWX`). |
| **5. Affinité & NUMA** | `NumaNodeId`, `NumaSlabAllocator` | Épingle threads workers et slabs sur les sockets NUMA locaux. |
| **6. Chargeur pilotes** | `DynamicLib`, `DriverProbeSpec`, `LibrarySearchPolicy` | `dlopen`/`LoadLibraryW` au runtime avec chemins assainis ; zéro liaison constructeur à la compilation. |
| **7. Résolveur symboles** | `SymbolResolver`, `RawSymbolPtr` | Chargement typé des vtables `libcuda`, `libcublasLt`, `libnccl`, `libamdhip64`, `libtpu`. |
| **8. Sûreté `fork`** | `ForkEpochStamp` (`ForkGuard`) | Suit PID + génération de fork pour échouer immédiatement après un `fork()` POSIX. |
| **9. Horloges monotones** | `monotonic_now_ns` | Horloge monotone à la nanoseconde pour suivi SLA et profilage. |
| **10. Poignées IPC** | Primitives IPC `OsPal` | Transfert inter-processus de poignées CUDA/Vulkan/SHM pour serving désagrégé & collectives. |
| **11. Sécurité chemins** | `PathNormalizer` | Bloque traversées `..`, évasions de liens symboliques et écrasements absolus (pare-feu ZIP-slip). |
| **12–13. Sondes** | `IsaCapabilityProbe`, gardes env `OsPal` | Détection CPUID/sysctl sûre et lecture d'environnement thread-safe. |

### Profils CPU parallèle & accélérateurs (`synop-hal::cpu`, `synop-hal::accel`)

- **CPU parallèle (zéro OpenMP)** : `CpuWorkStealingPool` (`WorkStealingDeque` Chase-Lev), `IsaCapabilityProbe` + `SimdKernelVTable` (AVX2+FMA+F16C, AVX-512, ARM NEON, Scalar, BLIS 6×16 `blis_gemm_f32`), `DenormalGuard` MXCSR RAII et `NumaSlabAllocator`.
- **Synchro inter-matériels** : `HalEventToken` POD 24 octets sans padding `(device, stream_id, stream_gen, event_id, flags)` transférant les tampons entre flux CUDA, Metal et CPU sans mutex.

| Backend | Couverture matériel | Capacités clés |
| :--- | :--- | :--- |
| **NVIDIA CUDA** | `SM70`..`SM121` (Volta → Blackwell DC `SM100` / WS `SM120`) | `libcuda`/`libnvrtc`/`libcublasLt`/`libcufft` au runtime ; Hopper `wgmma` & Blackwell `tcgen05`+TMEM (`GpuArchProfile`) ; `CudaGraphService` sur pool privé ; `CudaVmmService` ; `CudaGreenContextCarveout`. |
| **AMD ROCm / HIP** | CDNA2/3 (MI250/MI300), RDNA3/4 | `libamdhip64` + `libhiprtc` dynamiques (`HiprtcCompiler`), FP8 FNUZ natif. |
| **Apple Metal** | Apple Silicon M1/M2/M3/M4 | Tampons hôte/GPU zéro-copie UMA 4 niveaux, cache Metallib AOT 3 niveaux, `MTLSharedEvent`. |
| **Vulkan 1.3** | GPU desktop, Android, embarqués | Shaders compute SPIR-V, tampons de stockage, `VkFence` & Timeline Semaphores. |
| **Google TPU (`PJRT`)** | Cloud TPU v4/v5e/v5p/v6e | API C OpenXLA PJRT directe (`libtpu.so` / `PJRT_PLUGIN_PATH`, `PjrtProgram`). |
| **Edge NPU & OOT** | NPU dédiés, puces neuromorphiques | `HalDeviceRegistry` ouvert (`DeviceKind::OOT_BASE`) pour matériels hors-arbre. |
:::

:::details Liste de vérification rapide (Fondation → Couche 3)
Exécutez ces commandes isolées sur CPU après toute modification des dtypes, noyaux, autograd ou crates de domaine :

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
:::

---

**Suite** : Poursuivez avec [04 — Modèles & inférence haut débit](04-models-and-serving.md) pour assembler les blocs de couche 3 en plus de 31 architectures et déployer batching continu, cache KV paginé, arbres radix de préfixes et décodage spéculatif.
