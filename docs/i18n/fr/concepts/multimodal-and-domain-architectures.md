# Génération multimodale et architecture d'extension par domaine

:::tldr
- **Problème résolu** | La fragmentation imposant de maintenir des frameworks, extensions C++ et pipelines de compilation distincts pour la génération image/vidéo/audio, le rendu neuronal 3D (`3DGS`/`NeRF`), le repliement protéique (géométrie `SE(3)`) et les graphes (`GNN`).
- **Conception unifiée** | Au-dessus du même cœur `DenseTensor` · `CachingAllocator` · `PortModule` · `ParamOverlay` (LoRA/quantification), SynOP empile de façon modulaire **vision (`synop-vision`), audio (`synop-audio`), génération multimodale (`multimodal_gen.rs`·`diffusion_flow.rs`), rendu/voxels 3D (`synop-3d`), géométrie 3D/protéines (`bio_attn.rs`·`EquivariantTpLayer`) et graphes/sciences (`gnn.rs`·`scientific.rs`)**.
- **Exécution · Langages supportés** | Toutes les crates de domaine respectent `#![forbid(unsafe_code)]` et zéro dépendance C++ externe ; les modules clés de génération et de géométrie (`MMDiTBlock`·`AudioVisualSyncBlock`·`CausalConv3d`·`ConvTranspose1d`·`SnakeActivation`·`TriangleAttention`·`TriangleMultiplicativeUpdate`·`InvariantPointAttention`) sont appelables immédiatement dans **6 langages hôtes (Rust·Python·TypeScript·C99/C++20·C#/Unity·Java 23)**.
:::

---

## 1. Terminologie essentielle à connaître

- **Génération multimodale (`Diffusion` / `Rectified Flow` / `MMDiT`)** : paradigme reconstituant progressivement des représentations latentes image, vidéo ou audio à partir de bruit gaussien. **`Rectified Flow`** interpole linéairement entre bruit et données ($x_t = (1-t)x_0 + t\epsilon$) pour produire une haute qualité en peu d'étapes, tandis que **`MMDiT`** (`SD3`·`Flux`·`Veo`) applique des modulations `AdaLN-Zero` et des projections `QKV` séparées au flux média et au flux de conditionnement avant une attention bidirectionnelle conjointe.
- **Guidage sans classifieur (`CFG`, Classifier-Free Guidance)** : amplifie l'écart entre la prédiction non conditionnée (`uncond`) et la prédiction conditionnée (`cond`) d'un facteur $w$ ($\hat{\epsilon} = \epsilon_\varnothing + w(\epsilon_c - \epsilon_\varnothing)$) afin de renforcer l'alignement avec l'invite, l'audio ou l'image.
- **Convolution 3D causale (`CausalConv3d`) et activation périodique (`SnakeActivation`)** :
  - **`CausalConv3d`** : dans les VAE vidéo 3D (`Wan-VAE`·`CogVideoX`·`Sora`), applique un padding `(kT - 1)` uniquement du côté passé (gauche) de l'axe temporel `T` pour empêcher la trame `t` de consulter les trames futures `> t`.
  - **`SnakeActivation`** : activation périodique $x + \frac{1}{\alpha}\sin^2(\alpha x)$ permettant aux vocodeurs audio/musique (`BigVGAN`·`DAC`) de reconstruire de manière stable les signaux harmoniques haute fréquence.
- **Représentations 3D différentiables (`3D Gaussian Splatting` & `HashGrid NeRF`)** :
  - **`3DGS` (3D Gaussian Splatting)** : représente une scène par des dizaines de milliers à plusieurs millions d'ellipsoïdes gaussiens 3D (position, covariance, opacité, harmoniques sphériques), les projette en 2D par **projection EWA (Elliptical Weighted Average)** puis les rastérise de façon différentiable par mélange alpha d'avant en arrière.
  - **`HashGrid NeRF` (Instant-NGP)** : interroge les sommets de grilles multi-résolutions pour un point 3D $(x,y,z)$ via un hachage spatial (`(x·p1 ^ y·p2 ^ z·p3) mod T`), effectue une interpolation trilinéaire puis reconstruit couleur et densité via un petit MLP et une intégration volumique.
- **Équivariance / invariance `SE(3)` et repère rigide (`Rigid3D`)** : **`SE(3)`** désigne le groupe des rotations et translations de l'espace 3D. Dans la prédiction moléculaire et protéique (`AlphaFold2/3`·`NequIP`·`MACE`), une rotation/translation globale doit laisser inchangées les prédictions scalaires (**invariance**) et faire tourner à l'identique les prédictions vectorielles (**équivariance**).
- **Passage de messages (`GNN`) et opérateur neuronal de Fourier (`FNO2D`)** :
  - **`GNN`** : met à jour chaque nœud d'un graphe irrégulier en agrégeant les caractéristiques de ses voisins et arêtes (`index_select` → `scatter_add_dim`) (`GATv2`·`GraphSAGE`·`GIN`·`MPNN`·`R-GCN`).
  - **`FNO2D`** : effectue des convolutions dans l'espace fréquentiel par FFT 2D afin d'apprendre des champs physiques continus (EDP) indépendamment de la résolution.

---

## 2. Le problème et la stratégie d'unification de SynOP

Les pipelines de deep learning en production ne se limitent pas aux LLM textuels. Combiner génération multimodale (vidéo + audio + image), reconstruction 3D (intégration Unity/UE5), biologie structurale ou recommandation par graphes oblige habituellement à compiler **des extensions C++/CUDA distinctes par domaine** (`diff-gaussian-rasterization`, `tiny-cuda-nn`, `PyG`, `torchaudio`, `OpenFold`), fragmentant allocateur mémoire, bande d'autograd, adaptateurs LoRA et ABI de déploiement.

SynOP fige **trois contrats centraux (`DenseTensor` + `PortModule` + `ParamOverlay`)** et place tous les domaines non-LLM au-dessus des mêmes primitives Layer-1, du même pool mémoire et de la même frontière d'autograd.

| Domaine | Crate · Module SynOP | Primitives clés | Chemin d'exécution (CPU / CUDA) |
| :--- | :--- | :--- | :--- |
| **Génération image · vidéo** | `synop-nn` (`diffusion_flow.rs`, `multimodal_gen.rs`) | `NoiseFlowScheduler` (DDPM/DDIM/Rectified Flow), `ConditionedDiTBlock`, `MMDiTBlock`, `CausalConv3d`, `PatchEmbed3d`/`Unpatchify3d`, `ConvTranspose3d`, `cfg_combine`/`multi_cfg_combine` | **`MMDiT`·`CausalConv3d`·`PatchEmbed3d`·`CFG` 0-D2H sur périphérique** ; `ConvTranspose3d` sur pool de threads multicœur |
| **Audio · Parole · Synchro AV** | `synop-audio` + `multimodal_gen.rs` | `ConformerBlock`, `RnntTransducerModel`, `ResidualVectorQuantizer` (RVQ), `FsqQuantizer`, `ConvTranspose1d`, `SnakeActivation`, `AudioVisualSyncBlock`, `STFT`/`LogMel`/`MFCC` | **`Conformer`·`RNN-T Joint`·`ConvTranspose1d`·`Snake`·`AVSync` 0-D2H sur périphérique** ; `RVQ`/`FSQ` parallélisés multicœur |
| **Backbones vision** | `synop-vision` (`blocks.rs`, `ops.rs`) + `spatial_attn.rs` | `ConvNeXtBlock`, `SwinTransformerBlock`, `SwinWindowAttention`, `AxialAttention`, `VitVisionBlock`, `MbConvBlock`, `FPN`, `DeformConv2d`, `MSDeformAttn`, `RoIAlign`, `NMS` | **Tout `synop-vision/blocks.rs` 0-D2H sur périphérique** ; rétropropagation analytique intégrée pour `MSDeformAttn` |
| **3D · Rendu différentiable** | `synop-3d` (`gs3d.rs`, `nerf.rs`, `pointnet.rs`) + `specialized.rs` | `GaussianSplat3dScene` (projection EWA + composition alpha), `InstantNgpNerfModel` (`HashGrid` multi-résolution), `PointNet2SetAbstraction`, `Conv3d`, `SubmanifoldSparseConv3d` (`VoxelRulebook`) | `domains/rendering.rs` + noyaux CPU/CUDA `Conv3d` & `SparseConv3d` + rétropropagation analytique |
| **Protéines · Géométrie `SE(3)`** | `synop-nn` (`bio_attn.rs`, `specialized.rs`) | `Rigid3D`, `InvariantPointAttention` (`IPA`), `TriangleMultiplicativeUpdate`, `TriangleAttention`, `fape_loss`, `EquivariantTpLayer` ($Y_{lm}$ $l=0,1,2$ + produit tensoriel Clebsch-Gordan) | **`TriangleMult`·`TriangleAttn`·`EquivariantTpLayer` 0-D2H sur périphérique** ; `IPA` parallélisé multicœur et invariance `SE(3)` vérifiée |
| **Graphes · SciML · SNN** | `synop-nn` (`gnn.rs`, `scientific.rs`, `snn.rs`) | `GatV2Conv`, `GraphSageConv`, `GinConv`, `MpnnEdgeConv`, `RGcnConv`, `GraphTransformerGpsBlock`, `Fno2dBlock`, `TttLinearBlock`, `AelifSpikingBlock`, `SpikformerBlock` | **`GIN`·`MPNN`·`R-GCN`·`GraphSAGE(Sum/Mean)` 0-D2H sur périphérique** ; noyau FFT 2D pour `FNO2D` |

---

## 3. Architecture principale

:::cards
@card [Pile de génération multimodale] `diffusion_flow.rs` · `multimodal_gen.rs`
Assemble `NoiseFlowScheduler` (bruit déterministe Philox4x32 + DDPM/DDIM/Rectified Flow) avec `MMDiTBlock`, `AudioVisualSyncBlock`, `CausalConv3d`, `PatchEmbed3d`, `ConvTranspose1d` et `SnakeActivation` pour construire des modèles génératifs image/vidéo/audio dans un unique framework.

@card [3D différentiable et rendu] `synop-3d` · `domains/rendering.rs`
Exécute `GaussianSplat3dScene` (projection EWA, tri en profondeur, mélange alpha par tuiles, densification/élagage adaptatifs) et `InstantNgpNerfModel` (`HashGrid` multi-résolution + intégration volumique) en Rust `#![forbid(unsafe_code)]` + noyaux CUDA sans extension C++, prêt à être embarqué dans Unity, UE5 ou mobile.

@card [Protéines et géométrie `SE(3)`] `bio_attn.rs` · `EquivariantTpLayer`
Supporte la modélisation moléculaire et protéique 3D via `InvariantPointAttention` (`IPA`) et `fape_loss` basés sur `Rigid3D`, `TriangleMultiplicativeUpdate` / `TriangleAttention` en GEMM par lots, et `EquivariantTpLayer` (harmoniques sphériques + Clebsch-Gordan, CPU/CUDA/Autograd).

@card [Contrats d'extension communs] `PortModule` · `TensorPacket` · `ParamOverlay`
Tous les blocs de domaine partagent le même pool mémoire `DenseTensor`, les ports nommés `TensorPacket` et l'injection non intrusive `ParamOverlay` (LoRA/quantification), évitant toute couche d'adaptation entre modalités.
:::

```mermaid
flowchart TD
    subgraph CORE["Contrats centraux communs (Layer 0~3)"]
        DT["DenseTensor + CachingAllocator + Philox4x32"]:::copper
        PM["PortModule (TensorPacket) + ParamOverlay (LoRA/Quant)"]:::copper
        L1["Noyaux parallèles Layer-1 : sdpa · matmul · conv1d/2d/3d · permute_nd · scatter_add_dim"]:::copper
    end

    subgraph GEN["Génération multimodale (image · vidéo · audio)"]
        MM["MMDiTBlock · ConditionedDiTBlock · NoiseFlowScheduler"]:::teal
        VID["CausalConv3d · PatchEmbed3d · AudioVisualSyncBlock"]:::teal
        AUD["Conformer · RNN-T · RVQ/FSQ · ConvTranspose1d · Snake"]:::teal
    end

    subgraph PHYS["3D · Géométrie · Graphes · Sciences"]
        R3D["synop-3d : 3DGS (EWA) · HashGrid NeRF · SparseConv3d"]:::teal
        BIO["bio_attn.rs : IPA (SE(3)) · Triangle · EquivariantTp"]:::teal
        GNN["gnn.rs · scientific.rs : GATv2/GIN/R-GCN · FNO2D · TTT"]:::teal
    end

    DT & PM & L1 --> MM & VID & AUD
    DT & PM & L1 --> R3D & BIO & GNN
```

---

## 4. Comparaison avec l'approche classique

:::compare
@col bad Écosystème fragmenté d'extensions C++/CUDA par domaine
- Chaque brique (DiT vidéo `diffusers`, audio `torchaudio`, 3DGS `diff-gaussian-rasterization`, NeRF `tiny-cuda-nn`, GNN `PyG`, protéines `OpenFold`) exige sa propre compilation et version d'extension C++/CUDA.
- Les formats de tenseurs, pools mémoire et RNG divergent d'un framework à l'autre, entraînant surcoûts de copie et perte de reproductibilité en multimodal.
- Embarquer directement des modèles 3DGS, audio ou vidéo dans un moteur de jeu (Unity/UE5) ou un environnement JVM/C# reste difficile.

@col good Cœur unique SynOP + extensions de domaine modulaires
- Vision, audio, génération vidéo, rendu 3D (`3DGS`/`NeRF`), géométrie protéique `SE(3)` et GNN partagent **un unique triplet `DenseTensor` + `CachingAllocator` + `Philox4x32`**.
- Compilation et distribution en Rust pur avec noyaux GPU chargés dynamiquement via `dlopen`, sans build SDK C++ externe.
- Le même pare-feu ABI C99 expose directement ces modules non seulement à Python, mais aussi à **C++20, C#/Unity, Java 23 et TypeScript**.
:::

---

## 5. Flux d'exécution et interopérabilité 6 langages

:::steps
#### 1. Construire les encodeurs et la patchification par modalité
Les images passent par `PatchEmbed2d` / `ConvNeXtBlock`, les vidéos par `CausalConv3d` + `PatchEmbed3d` (émettant simultanément les coordonnées `3D M-RoPE`), l'audio par `LogMelFrontend` / `ConformerBlock` / `RVQ`·`FSQ`, et la 3D/moléculaire par `HashGrid` / `SubmanifoldSparseConv3d` / `Rigid3D`, convergeant vers l'espace commun `DenseTensor`.

#### 2. Exécuter le backbone conjoint et le scheduler génératif
La génération image/vidéo/audio associe `NoiseFlowScheduler` (Rectified Flow/DDIM), `MMDiTBlock`, `AudioVisualSyncBlock` et `cfg_combine` ; la prédiction de structure protéique associe `TriangleMultiplicativeUpdate`, `TriangleAttention` et `InvariantPointAttention`.

#### 3. Décoder et effectuer le rendu ou la synthèse différentiable
Les latents vidéo passent par `Unpatchify3d` + `ConvTranspose3d`, l'audio par `ConvTranspose1d` + `SnakeActivation`, et les scènes 3D par `GaussianSplat3dScene::render_camera` (3DGS) ou `InstantNgpNerfModel` (HashGrid NeRF).

#### 4. Appeler les mêmes modules depuis 6 langages hôtes
Les 10 modules `MMDiTBlock`, `AudioVisualSyncBlock`, `CausalConv3d`, `ConvTranspose1d`, `SnakeActivation`, `SwinWindowAttention`, `AxialAttention`, `TriangleAttention`, `TriangleMultiplicativeUpdate` et `InvariantPointAttention` sont exposés et validés sur les 6 langages hôtes : **Rust · Python (`synop.nn`) · TypeScript (`synop-node`) · C99 (`synop_c_nn.h`) · C++20 (`synop/nn.hpp`) · C#/Unity (`SynOP.Nn`) · Java 23 (`rs.synop.nn.AttentionModules`)**.
:::

---

## 6. Limites actuelles et points d'attention

- **Frontières hôte sur 3DGS, NeRF et certains utilitaires** : `synop-compute::domains::rendering` implémente les noyaux CUDA pour la rastérisation 3DGS, l'encodage HashGrid et le rendu volumique, mais certaines étapes des wrappers supérieurs (`synop-3d/src/gs3d.rs`, `pointnet.rs`), notamment le prétraitement caméra et `densify_and_prune`, transitent par le CPU hôte.
- **Éléments sans noyau CUDA dédié isolé** : `MMDiTBlock`, `AudioVisualSyncBlock`, `CausalConv3d`, `ConvTranspose1d`, `SnakeActivation`, `ConformerBlock`, `RNN-T Joint`, `TriangleMult/Attn` et `GIN`/`MPNN`/`R-GCN` fonctionnent en 0-D2H sur périphérique (CUDA + CPU multicœur). En revanche, `ConvTranspose3d`, `InvariantPointAttention` (`IPA`), `MSDeformAttn` et `RVQ`/`FSQ` tournent actuellement sur pool de threads CPU multicœur sans noyau CUDA fusionné séparé.
- **Couverture FFI partielle sur certains utilitaires 3D/génératifs** : `ConvTranspose3d`, `PatchEmbed3d`/`Unpatchify3d`, `MSDeformAttn` et `fape_loss` sont actuellement réservés à Rust `synop-nn` et n'ont pas encore de wrapper FFI dans les autres langages.

---

:::details Spécification d'implémentation (formules : Rectified Flow · Snake · SE(3) IPA/FAPE · 3DGS EWA · HashGrid)
**1. Rectified Flow et CFG multi-condition (`diffusion_flow.rs` · `multimodal_gen.rs`)** :

$$
x_t = (1 - t)\,x_0 + t\,\epsilon, \qquad v_\theta(x_t, t) \approx \epsilon - x_0
$$

$$
\hat{v} = v_\varnothing + \sum_{k} w_k\,(v_{c_k} - v_\varnothing)
$$

**2. Activation Snake pour vocodeur audio (`multimodal_gen.rs`)** :

$$
\operatorname{Snake}_\alpha(x) = x + \frac{1}{\alpha}\sin^2(\alpha x)
$$

**3. Perte FAPE invariante `SE(3)` pour le repliement protéique (`bio_attn.rs`)** :

$$
\mathcal{L}_{\text{FAPE}} = \frac{1}{N M} \sum_{i=1}^{N}\sum_{j=1}^{M}
\frac{\min\!\left(\left\| T_{\text{pred}, i}^{-1}(x_{\text{pred}, j}) - T_{\text{true}, i}^{-1}(x_{\text{true}, j}) \right\|_2,\; d_{\text{clamp}}\right)}{Z}
$$

**4. Projection EWA et composition alpha 3D Gaussian Splatting (`synop-3d` · `domains/rendering.rs`)** :

$$
\Sigma_{3D} = R\, S\, S^\top R^\top, \qquad
\Sigma_{2D} = J\, W\, \Sigma_{3D}\, W^\top J^\top + \epsilon I
$$

$$
C = \sum_{i=1}^{K} c_i\,\alpha_i \prod_{j=1}^{i-1}(1 - \alpha_j), \qquad
T_i = \prod_{j=1}^{i-1}(1 - \alpha_j)
$$

**5. Hachage spatial multi-résolution Instant-NGP (`HashGrid`, `domains/rendering.rs`)** :

$$
h(x, y, z) = \bigl((x \cdot \pi_1) \oplus (y \cdot \pi_2) \oplus (z \cdot \pi_3)\bigr) \bmod T,
\qquad \pi_1 = 1,\; \pi_2 = 2{,}654{,}435{,}761,\; \pi_3 = 805{,}459{,}861
$$
:::
