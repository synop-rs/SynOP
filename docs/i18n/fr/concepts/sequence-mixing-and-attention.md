# Mélange de séquences et architectures d'attention

:::tldr
- **Problème résolu** | Le goulot d'étranglement mémoire `HBM` et cache KV de l'attention Softmax `S × S`, les incohérences de disposition `RoPE`, et la limite architecturale consistant à figer le mélangeur de séquence sur la seule attention Softmax autorégressive des LLM.
- **Conception unifiée** | Sous la **SPI `SequenceMixer`**, SynOP unifie sur un pied d'égalité **l'attention Softmax (`UniversalAttention`), l'attention linéaire à état `O(1)` (`LinearAttention`, 8 variantes) et les modèles à espace d'états (`SsmBlock`)**, et les étend par des blocs composables d'**attention vision, multimodale et géométrique 3D (`spatial_attn.rs` · `multimodal_gen.rs` · `bio_attn.rs`)**.
- **Exécution · Langages supportés** | Le chemin Softmax ramène la mémoire `HBM` de $O(S^2)$ à $O(S)$ par pavage en ligne avec réduction KV `GQA`/`MLA` ; les chemins linéaires et `SSM` maintiennent un état d'inférence fixe $O(1)$ ; les mélangeurs centraux (`UniversalAttention` · `LinearAttention` · `HybridSequenceBlock` · `SsmBlock`) et les 10 modules spécialisés (`SwinWindowAttention` · `AxialAttention` · `MMDiTBlock` · `AudioVisualSyncBlock` · `CausalConv3d` · `ConvTranspose1d` · `SnakeActivation` · `TriangleAttention` · `TriangleMultiplicativeUpdate` · `InvariantPointAttention`) s'exécutent sous le même ABI dans **6 langages hôtes (Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23/Kotlin)**.
:::

---

## 1. Terminologie essentielle à connaître

- **Mélangeur de séquence (Sequence Mixer)** : terme générique désignant toute couche qui échange de l'information entre éléments d'entrée (tokens, patches, trames, atomes). Cela inclut non seulement l'attention Softmax classique, mais aussi **l'attention linéaire**, les **modèles à espace d'états (`SSM`)** et **l'attention spatiale/géométrique**.
- **`HBM` vs `SRAM` et Softmax en ligne (`LSE`)** : l'écart de vitesse entre la grande mémoire externe du GPU (**`HBM`**, dizaines de Go, plus lente) et la mémoire rapide interne à la puce (**`SRAM`**, dizaines à centaines de Ko, des dizaines de fois plus rapide) est le principal goulot de l'attention Softmax. Le **Softmax en ligne (`FlashAttention`)** évite d'écrire toute la matrice des scores en `HBM` en chargeant des tuiles `br × bc` en `SRAM` tout en corrigeant dynamiquement le maximum `m` et la somme `l` ; conserver le résumé par ligne **`LSE = m + ln(l)`** permet ensuite de fusionner sans erreur des résultats partitionnés, en anneau ou par préfixe.
- **`MHA` / `GQA` / `MQA` / `MLA`** :
  - **`MHA` / `GQA` / `MQA`** : schémas de projection où les têtes `Q` partagent les têtes `K/V` en 1:1 (`MHA`), par groupes (`GQA`, $g = H_q / H_{kv}$), ou sur une unique tête globale (`MQA`).
  - **`MLA` (Multi-Head Latent Attention)** : compresse `Q` et `KV` dans un espace latent de bas rang (comme `DeepSeek-V2/V3/R1`) afin de réduire fortement la mémoire du cache KV.
- **Attention linéaire et règle Delta (`DeltaNet` / `GDN` / `KDA` / `Mamba-2 SSD`)** : mélangeurs supprimant le Softmax pour mettre à jour de façon récurrente une matrice d'état de taille fixe $S_t \in \mathbb{R}^{D_k \times D_v}$, atteignant une **complexité temporelle $O(T)$ et mémoire d'inférence $O(1)$**. Ils se divisent en variantes additives (`StandardLinear`·`RetNet`·`GLA`·`Mamba-2 SSD`) et variantes à **règle Delta de Householder** effaçant et réécrivant la mémoire existante (`DeltaNet`·`GDN`·`GDN-2`·`KDA`).
- **Modèle à espace d'états (`SSM`, State Space Model)** : modèle issu de l'automatique compressant de longues séquences dans un vecteur d'état de taille fixe en temps linéaire via $h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t$, $y_t = C_t h_t$ (`Mamba` / `Mamba-2`).
- **`RoPE` / `M-RoPE` / `ALiBi` / `RelativeBias2D`** :
  - **`RoPE`** : fait pivoter les composantes des têtes par paires selon un angle de position. La variante **Meta `interleaved`** associe `(2i, 2i+1)`, tandis que **HF/NeoX `split-half`** associe `(i, i + D/2)`.
  - **`M-RoPE` (`MultiAxisRope`)** : découpe `head_dim` selon trois axes `(t, h, w)` pour encoder les coordonnées vidéo et multimodales.
  - **`ALiBi`** ajoute un biais linéaire négatif proportionnel à la distance, et **`RelativeBias2D`** ajoute une table de biais apprenable indexée par la position relative `(Δy, Δx)` dans une fenêtre 2D.
- **Attentions spécialisées (vision · génération multimodale · géométrie 3D)** :
  - **Swin Window / Axial / Deformable (`MSDeformAttn`)** : ramènent le coût $O((HW)^2)$ des grilles 2D/3D à des coûts réduits via découpage en fenêtres locales (`W-MSA`/`SW-MSA`), factorisation par axes (ligne, colonne, temps) ou échantillonnage multi-échelle à coordonnées apprenables.
  - **`MMDiT` et synchronisation audio-vidéo** : les flux image/vidéo/audio et condition conservent chacun leurs propres modulations `AdaLN-Zero`, projections `QKV` et `QK-RMSNorm`, puis concatènent leurs séquences pour une attention bidirectionnelle conjointe (`SD3`/`Flux`/`Veo`).
  - **`IPA` (Invariant Point Attention) & Triangle Attention** : pour le repliement protéique (`AlphaFold2/3`·`RFdiffusion`), combinent les distances de points 3D exprimées dans le repère rigide de chaque résidu $T_i = (R_i, t_i)$ avec la cohérence triangulaire des représentations de paires 2D pour obtenir une attention **invariante sous `SE(3)`**.

---

## 2. Espace de conception généralisé : 6 axes orthogonaux

La combinaison `Causal + GQA + 1D RoPE + FlashAttention` des LLM n'est **qu'un point particulier** de cet espace. Pour réunir contexte long hybride (`Qwen3-Next`/`Kimi-Linear`/`Jamba`), vision (`Swin`/`ViT`/`Deformable DETR`), génération multimodale (`SD3`/`Flux`/`Sora`/`Veo`/`Conformer`) et biologie structurale (`AlphaFold2/3`), SynOP factorise l'architecture selon **6 axes orthogonaux**.

| Axe de conception | Techniques représentatives | Implémentation et chemin d'exécution SynOP |
| :--- | :--- | :--- |
| **1. Famille de mélangeur (SPI `SequenceMixer`)** | **Attention Softmax**, **Attention linéaire (8 variantes)**, **SSM (`Mamba`)**, **Piles hybrides** | **Implémenté (0 D2H)** — `UniversalAttention`, `LinearAttention` (`StandardLinear`/`RetNet`/`GLA`/`Mamba2Ssd`/`DeltaNet`/`GDN`/`GDN-2`/`KDA`), `SsmBlock` (`ssm_scan`), `HybridSequenceBlock` (`linear_attn.rs` · `specialized.rs`) |
| **2. Topologie / Masque** | Causal, bidirectionnel, fenêtre glissante, cross-attention, block-diffusion, préfixe hybride | **Implémenté (0 D2H)** — `6` variantes `AttentionMaskMode` (`universal_attn.rs`, résidant sur périphérique : `sdpa`/`block_diffusion_attn_fwd`/`general_sdpa`) |
| **3. Encodage de position** | Aucun, RoPE 1D, **M-RoPE 3D**, **ALiBi**, **biais relatif 2D** | **Implémenté (0 D2H)** — `5` variantes `PositionEncodingKind` (`universal_attn.rs`, tout sur périphérique dont `apply_multiaxis_rope` et `RelativeBias2D`) |
| **4. Projection · Compression d'état** | MHA, GQA, MQA, **MLA** (KV latent de bas rang), **état récurrent $O(1)$** | **Implémenté (0 D2H)** — `StandardGqa`, `MultiHeadLatent` + `absorbed_mla_paged_attention`, `LinearAttention` / `SsmBlock` (`init_state → final_state`) |
| **5. Vision · Multimodal · Géométrie 3D** | **Swin**, **Axial (2D/3D)**, **MSDeformAttn**, **MMDiT**, **Audio-Visual Sync**, **AlphaFold `IPA` / Triangle** | **Implémenté** — `spatial_attn.rs`, `multimodal_gen.rs`, `bio_attn.rs` (`Axial`·`MMDiT`·`AVSync`·`TriangleMult`·`TriangleAttn`·`Conformer`·`Swin` en 0 D2H sur périphérique ; `IPA`·`ConvTranspose3d` parallélisés sur pool de threads CPU) |
| **6. Pavage matériel · Exécution distribuée** | Pavage `FlashAttention`, `Varlen`, `PagedAttention`, `Cascade LSE`, **CP Ring / Ulysses** | **Implémenté (0 D2H)** — `FlashAttnTileConfig`, `flash_attn_varlen`, `paged_attention_splitk`, `cascade_merge_lse`, `ExternalFlashAttnPort`, `RingAttentionCp`·`UlyssesAllToAllCp` (`synop-dist/src/parallel.rs`) |

---

## 3. Architecture principale

:::cards
@card [SPI unifiée] `SequenceMixer` · `HybridSequenceBlock` (`linear_attn.rs`)
Abstrait `SoftmaxAttention` (`UniversalAttention`), `LinearAttention` (8 variantes + noyau Layer-1 `linear_attention_recurrence` CPU/CUDA) et `StateSpaceModel` (`SsmBlock` + noyau `ssm_scan` CPU/CUDA) derrière un seul `Arc<dyn SequenceMixer>`, permettant d'assembler des backbones hybrides tels que `3:1 GDN:GQA`, `3:1 KDA:MLA` ou `Jamba` sans modifier le code du moteur.

@card [Attention Softmax universelle] `UniversalAttention` (`universal_attn.rs`)
Exécute en **0 D2H sur périphérique** les `6` modes `AttentionMaskMode` × `5` encodages `PositionEncodingKind` × `2` modes `AttentionProjectionKind`, avec support intégré de QK-RMSNorm, du soft-capping de logits et de la table `RelativeBias2D`.

@card [Multimodal · Spatial · Géométrie 3D] `spatial_attn.rs` · `multimodal_gen.rs` · `bio_attn.rs`
Regroupe la vision (`SwinWindowAttention`·`AxialAttention`·`MSDeformAttn`), la génération image/vidéo/audio (`MMDiTBlock`·`AudioVisualSyncBlock`·`CausalConv3d`·`ConvTranspose1d/3d`·`PatchEmbed3d`·`SnakeActivation`) et le repliement protéique (`InvariantPointAttention`·`TriangleAttention`·`TriangleMultiplicativeUpdate`·`fape_loss`).

@card [Pavage · Serving · CP distribué] `flash_attn_port.rs` · `serving_attn.rs` · `synop-dist`
Relie les tuiles `br × bc` par génération GPU et les noyaux externes via `FlashAttnTileConfig` et `ExternalFlashAttnPort`, et assure le traitement de très longs contextes avec `flash_attn_varlen`, `paged_attention_splitk`, `cascade_merge_lse`, ainsi que `RingAttentionCp` et `UlyssesAllToAllCp` résidant sur périphérique.
:::

```mermaid
flowchart TD
    subgraph SPI["Couche unifiée SequenceMixer (Arc<dyn SequenceMixer>)"]
        SOFT["SoftmaxAttention<br/>UniversalAttention (6 masques × 5 positions × 2 projections)"]:::copper
        LIN["LinearAttention (état O(1), 8 variantes)<br/>Standard · RetNet · GLA · Mamba2SSD · DeltaNet · GDN · GDN2 · KDA"]:::copper
        SSM["StateSpaceModel (état O(1))<br/>SsmBlock (ssm_scan CPU/CUDA)"]:::copper
    end

    subgraph DOMAIN["Blocs spécialisés par domaine et génération"]
        SPAT["Vision / Spatial (spatial_attn.rs)<br/>SwinWindow · Axial(2D/3D) · MSDeformAttn"]:::teal
        MM["Génération multimodale (multimodal_gen.rs)<br/>MMDiT · AudioVisualSync · CausalConv3d · PatchEmbed3d"]:::teal
        BIO["Géométrie 3D / Protéines (bio_attn.rs)<br/>IPA (invariant SE(3)) · TriangleMult · TriangleAttn"]:::teal
    end

    subgraph EXEC["Exécution · Pavage · Parallélisme distribué (Layer 1 & synop-dist)"]
        L1["sdpa / block_diffusion_attn / linear_attention_recurrence / ssm_scan"]:::teal
        DIST["RingAttentionCp · UlyssesAllToAllCp · cascade_merge_lse"]:::teal
        SERV["flash_attn_varlen · paged_attention_splitk · ExternalFlashAttnPort"]:::teal
    end

    SOFT & LIN & SSM --> L1
    SPAT & MM & BIO --> L1
    L1 --> DIST & SERV
```

---

## 4. Comparaison avec l'approche classique

:::compare
@col bad Hypothèse Softmax LLM unique + moteurs fragmentés par domaine
- Matérialise la matrice `[B, H, S, S]` en `HBM`, faisant exploser la mémoire en $O(S^2)$ et croître linéairement le cache KV.
- Les interfaces incompatibles entre Softmax, attention linéaire (`DeltaNet`/`GDN`) et `SSM` (`Mamba`) obligent à réécrire l'inférence et le cache pour chaque modèle hybride.
- Vision (`Swin`/`Axial`/`Deformable`), multimodal (`MMDiT`) et protéines (`IPA`/`Triangle`) nécessitent chacun une pile d'attention séparée.
- Mélanger les dispositions `RoPE` Meta `interleaved` et HF `split-half` dégrade silencieusement la précision sans lever d'erreur.

@col good Unification `SequenceMixer` + conception composable en 6 axes
- Interchange et combine Softmax (`UniversalAttention`), attention linéaire `O(1)` (`LinearAttention`, 8 variantes) et `SSM` (`SsmBlock`) via `SequenceMixer` et `HybridSequenceBlock`.
- Maintient le `HBM` en $O(S)$ côté Softmax par pavage `br × bc` et fusion `LSE` (`cascade_merge_lse`, `RingAttentionCp`), et un état fixe `O(1)` côté linéaire/`SSM`.
- Les modules vision, multimodaux et géométriques 3D partagent les mêmes primitives Layer-1 résidant sur périphérique (`sdpa`/`matmul`/`permute_nd`).
- Les convertisseurs `rope_interleaved_to_half_f32` et `rope_half_to_interleaved_f32` éliminent les erreurs de disposition `RoPE`.
:::

---

## 5. Flux d'exécution

:::steps
#### 1. Sélectionner le mélangeur de séquence ou le bloc de domaine
Choisissez `UniversalAttention` (Softmax) pour une recherche globale exacte, `LinearAttention` (`GDN`/`KDA`/`Mamba2Ssd`) ou `SsmBlock` pour un état mémoire $O(1)$ sur très long contexte, ou `HybridSequenceBlock` (ex. ratio `3:1` linéaire:Softmax) pour combiner les deux. Pour la vision, la génération ou les protéines, branchez `SwinWindowAttention`, `AxialAttention`, `MMDiTBlock`, `AudioVisualSyncBlock`, `InvariantPointAttention` ou `TriangleAttention`.

#### 2. Aligner l'encodage positionnel et la disposition `RoPE` du checkpoint
Configurez `Rope` en 1D, `MultiAxisRope` (`3D M-RoPE`) pour la vidéo/multimodal, `RelativeBias2D` pour les fenêtres 2D ou `Alibi` pour l'extrapolation par distance. Convertissez les poids Meta `interleaved` via `rope_interleaved_to_half_f32` (`synop-translate`) avant de les soumettre à un noyau NeoX `split-half`.

#### 3. Dispatcher le noyau Layer-1 et la grille de pavage matérielle
Pour Softmax, `FlashAttnTileConfig::for_profile` sélectionne l'ordonnancement adapté à `GpuArchProfile`, de `Fa4BlackwellTcgen05Tmem` jusqu'à `SdpaFallback` ; pour l'attention linéaire et `SSM`, l'exécution passe directement aux noyaux CPU/CUDA `linear_attention_recurrence` et `ssm_scan`.

#### 4. Regrouper les requêtes de serving et fusionner le Context Parallel multi-GPU
Le prefill et les lots de longueur variable utilisent `flash_attn_varlen`, le décodage autorégressif utilise `paged_attention_splitk` + `cascade_merge_lse`. Les séquences dépassant la mémoire d'un GPU sont réparties par `RingAttentionCp` (rotation KV en anneau + `cascade_merge_lse`) ou `UlyssesAllToAllCp` (transposition séquence↔tête via `AllToAll`) résidant sur périphérique.

#### 5. Appel sous ABI identique depuis les 6 langages hôtes
À travers la frontière C99 (`synop_c_nn.h`), Rust, Python (PyO3), TypeScript (Node-API), C99/C++20, C#/Unity et Java 23 (Panama FFM) manipulent des handles opaques et les mêmes chaînes `variant` (`"standard"`, `"retnet"`, `"gla"`, `"mamba2_ssd"`, `"deltanet"`, `"gdn"`, `"gdn2"`, `"kda"`).

| Langage hôte | Softmax (`GQA`/`MLA`) · Linéaire (`O(1)`, 8 variantes) · `SSM` | 10 modules d'attention spatiale, multimodale et géométrique 3D |
| :--- | :--- | :--- |
| **Rust** (`synop-nn`) | `UniversalAttention`, `LinearAttention`, `HybridSequenceBlock`, `SsmBlock` | `SwinWindowAttention`, `AxialAttention`, `MMDiTBlock`, `AudioVisualSyncBlock`, `CausalConv3d`, `ConvTranspose1d`, `SnakeActivation`, `TriangleAttention`, `TriangleMultiplicativeUpdate`, `InvariantPointAttention` |
| **Python** (`synop.nn`) | `UniversalAttention`, `LinearAttention`, `HybridSequenceBlock`, `SsmBlock` | `SwinWindowAttention`, `AxialAttention`, `MMDiTBlock`, `AudioVisualSyncBlock`, `CausalConv3d`, `ConvTranspose1d`, `SnakeActivation`, `TriangleAttention`, `TriangleMultiplicativeUpdate`, `InvariantPointAttention` |
| **TypeScript** (`synop-node`) | `NativeUniversalAttention`, `NativeLinearAttention`, `NativeHybridSequenceBlock`, `NativeSsmBlock` | `NativeSwinWindowAttention`, `NativeAxialAttention`, `NativeMmDiTBlock`, `NativeAudioVisualSyncBlock`, `NativeCausalConv3D`, `NativeConvTranspose1D`, `NativeSnakeActivation`, `NativeTriangleAttention`, `NativeTriangleMultiplicativeUpdate`, `NativeInvariantPointAttention` |
| **C99** (`synop_c_nn.h`) | `synop_nn_universal_attn_*`, `synop_nn_linear_attn_*`, `synop_nn_hybrid_block_*`, `synop_nn_unary_ssm_block` | `synop_nn_swin_window_attn_*`, `synop_nn_axial_attn_*`, `synop_nn_mmdit_block_*`, `synop_nn_audiovisual_sync_*`, `synop_nn_causal_conv3d_*`, `synop_nn_conv_transpose1d_*`, `synop_nn_snake_activation_*`, `synop_nn_triangle_attn_*`, `synop_nn_triangle_mult_*`, `synop_nn_ipa_*` |
| **C++20** (`synop/nn.hpp`) | `synop::nn::UniversalAttention`, `LinearAttention`, `HybridSequenceBlock`, `UnaryModule::ssm_block` | `synop::nn::SwinWindowAttention`, `AxialAttention`, `MMDiTBlock`, `AudioVisualSyncBlock`, `CausalConv3d`, `ConvTranspose1d`, `SnakeActivation`, `TriangleAttention`, `TriangleMultiplicativeUpdate`, `InvariantPointAttention` |
| **C# / Unity** (`SynOP.Nn`) | `UniversalAttention`, `LinearAttention`, `HybridSequenceBlock`, `UnaryModule` | `SwinWindowAttention`, `AxialAttention`, `MMDiTBlock`, `AudioVisualSyncBlock`, `CausalConv3d`, `ConvTranspose1d`, `SnakeActivation`, `TriangleAttention`, `TriangleMultiplicativeUpdate`, `InvariantPointAttention` |
| **Java 23 / Kotlin** (`rs.synop.nn`) | `AttentionModules.UniversalAttention`, `LinearAttention`, `HybridBlock` | `AttentionModules.SwinWindowAttention`, `AxialAttention`, `MMDiTBlock`, `AudioVisualSyncBlock`, `CausalConv3d`, `ConvTranspose1d`, `SnakeActivation`, `TriangleAttention`, `TriangleMultiplicativeUpdate`, `InvariantPointAttention` |
:::

---

## 6. Limites actuelles et points d'attention

- **Modules sans noyau CUDA dédié isolé** : `UniversalAttention`, `LinearAttention`, `SsmBlock`, `MMDiTBlock`, `AudioVisualSyncBlock`, `AxialAttention`, `TriangleMultiplicativeUpdate`, `TriangleAttention`, `RingAttentionCp` et `UlyssesAllToAllCp` s'exécutent tous sur périphérique sans D2H (CUDA + CPU multicœur). En revanche, `MultiScaleDeformableAttention` (`MSDeformAttn`), `InvariantPointAttention` (`IPA`) et `ConvTranspose3d` s'appuient actuellement sur un pool de threads CPU multicœur ou le chemin hôte, sans noyau CUDA fusionné séparé.
- **Éléments restant non exposés via FFI** : les 10 modules listés ci-dessus sont exposés et validés dans les 6 langages hôtes. En revanche, `MultiScaleDeformableAttention` (`MSDeformAttn`), `ConvTranspose3d`, `PatchEmbed3d`/`Unpatchify3d` et `fape_loss` sont pour l'instant limités à Rust `synop-nn`.
- **L'opérateur autonome `rope()` suppose une disposition 1D `split-half`** : pour appliquer une rotation de coordonnées 3D `(t, h, w)`, utilisez `PositionEncodingKind::MultiAxisRope` dans `UniversalAttention` plutôt que `synop-compute::ops::rope`.

---

:::details Spécification d'implémentation (formules · récurrences `LinearAttention` / `SSM` · table des tuiles `FlashAttnTileConfig`)
**1. Mise à jour Softmax en ligne** ($\mathrm{LSE} = m + \ln \ell$) :

$$
m_{\text{new}} = \max(m, \max(S_t)), \qquad
\ell_{\text{new}} = e^{m - m_{\text{new}}}\,\ell + \sum \exp(S_t - m_{\text{new}})
$$

$$
\tilde{O}_{\text{new}} = e^{m - m_{\text{new}}}\,\tilde{O} + \exp(S_t - m_{\text{new}})\,V_t, \qquad
O = \tilde{O} / \ell
$$

**2. Récurrences d'attention linéaire à état `O(1)` / règle Delta (`linear_attn.rs`) et `SSM` (`specialized.rs`)** :

- Décroissance additive (`RetNet` / `GLA` / `Mamba-2 SSD`) :

$$
S_t = \operatorname{diag}(\alpha_t)\, S_{t-1} + \beta_t\, k_t v_t^\top, \qquad o_t = q_t^\top S_t
$$

- Règle Delta de Householder (`DeltaNet` / `GDN` / `GDN-2` / `KDA`) :

$$
S_t = \operatorname{diag}(\alpha_t)\, S_{t-1}\,(I - \beta_t k_t k_t^\top) + \beta_t\, k_t v_t^\top, \qquad o_t = q_t^\top S_t
$$

- Modèle sélectif à espace d'états (`SsmBlock` / `ssm_scan`) :

$$
h_t = \bar{A}_t \odot h_{t-1} + \bar{B}_t \odot x_t, \qquad y_t = C_t^\top h_t
$$

**3. Formule de rotation `RoPE`** ($\theta_i = \text{base}^{-2i / D}$) :

$$
\begin{pmatrix} x'_a \\ x'_b \end{pmatrix} =
\begin{pmatrix} \cos(p\theta_i) & -\sin(p\theta_i) \\ \sin(p\theta_i) & \cos(p\theta_i) \end{pmatrix}
\begin{pmatrix} x_a \\ x_b \end{pmatrix}
$$

**4. Matrice `FlashAttnTileConfig` (`flash_attn_port.rs`)** :

| Variante | Tuile (`br × bc`) | Warps / Étages | Fonctionnalités matérielles clés | Symbole d'entrée |
| :--- | :--- | :--- | :--- | :--- |
| `Fa4BlackwellTcgen05Tmem` | `128 × 128` | `8` / `4` | `TMA`, `tcgen05` TMEM, KV FP8/NVFP4 | `synop_fa4_blackwell_sm100_fwd` |
| `Fa3HopperWgmmaTma` | `128 × 64` | `8` / `3` | `TMA`, Hopper `wgmma`, KV FP8 | `synop_fa3_hopper_async_fwd` |
| `Fa2Sm120BlockScaled` | `64 × 64` | `4` / `2` | `TMA`, MMA à échelle de bloc, KV FP8/NVFP4 | `synop_fa2_sm120_blockscaled_fwd` |
| `Fa2WarpMma` | `64 × 64` (SM80) / `64 × 32` | `4` / `2` | `cp.async`, warp MMA, KV FP8 optionnel | `synop_fa2_warp_mma_smem_fwd` |
| `Fa1Tiled` | `32 × 32` | `4` / `1` | Pavage en mémoire partagée | `synop_fa1_tiled_smem_fwd` |
| `SdpaFallback` | `16 × 16` | `1` / `1` | Repli générique | `synop_fa1_tiled_smem_fwd` |
:::
