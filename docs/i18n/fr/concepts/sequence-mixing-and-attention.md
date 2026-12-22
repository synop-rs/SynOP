# Architectures de mélange séquentiel et d'attention

:::tldr
- **Objectif** | Unifier Softmax/FlashAttention (`UniversalAttention`), l'attention linéaire à état $O(1)$ (`LinearAttention` : `StandardLinear`/`RetNet`/`GLA`/`Mamba2Ssd`/`DeltaNet`/`GDN`/`GDN-2`/`KDA`), les modèles d'espace d'état (`SsmBlock`) et l'attention vision/multimodale/3D (`Swin`/`Axial`/`MSDeformAttn`/`MMDiT`/`AudioVisualSync`/`IPA`/`Triangle`) sous le SPI `SequenceMixer`.
- **Pipeline** | `SequenceMixer` (`UniversalAttention` · `LinearAttention` · `SsmBlock` · `HybridSequenceBlock`) -> `rope`/`MultiAxisRope`/`RelativeBias2D` -> `FlashAttnTileConfig` / `linear_attention_recurrence` / `ssm_scan` / `RingAttentionCp` / `UlyssesAllToAllCp`
- **Garantie** | Mémoire HBM en $O(S)$ pour Softmax par tuiles, état récurrent $O(1)$ pour l'attention linéaire et SSM, exécution résidente sur périphérique sans D2H sur les chemins centraux, et zéro incompatibilité silencieuse de disposition RoPE.
:::

---

## 1. Trois piliers de l'attention Transformer moderne

L'attention standard matérialise l'intégralité de la matrice de scores $S \times S$ dans la mémoire lente à haute bande passante (HBM). Aux longues longueurs de séquence, c'est le trafic mémoire — et non le calcul en virgule flottante — qui domine le temps d'exécution.

SynOP associe trois techniques pour réduire la bande passante mémoire et conserver des poids portables : le **tuilage online-softmax FlashAttention**, l'**attention à requêtes groupées (GQA/MQA)** et les **plongements positionnels rotatifs (RoPE)**.

:::cards
@card [TILING] FlashAttention (`flash_attn_port.rs`)
Découpe $Q$ par `br` et $K,V$ par `bc` dans la SRAM / mémoire partagée rapide afin que la matrice $S \times S$ n'atteigne jamais la HBM. Sélectionne des ordonnancements spécifiques à chaque génération via `FlashAttnTileConfig` (`Fa1Tiled`, `Fa2WarpMma`, `Fa2Sm120BlockScaled`, `Fa3HopperWgmmaTma`, `Fa4BlackwellTcgen05Tmem`).

@card [SERVING] GQA & PagedAttention (`serving_attn.rs`)
Partage un nombre réduit de têtes KV ($H_{kv}$) entre plusieurs têtes de requête ($H_q$ avec `h_q % h_kv == 0`). `paged_attention_splitk` ajoute le FlashDecoding Split-K avec réduction FP32 exacte online-softmax et log-sum-exp (LSE) sur des pages KV non contiguës.

@card [RAGGED] Varlen & Cascade (`serving_attn.rs`)
`flash_attn_varlen` compacte des séquences de longueur variable sans padding à l'aide de `cu_seqlens_q`/`cu_seqlens_k`. `cascade_merge_lse` fusionne exactement les blocs de préfixe partagé et de suffixe via une mathématique LSE en deux étapes.

@card [POSITION] RoPE & traduction de disposition
`synop-compute::ops::rope` calcule les rotations NeoX split-half sur `[B, H, S, D]` (`D` pair). `synop-translate` fournit `rope_interleaved_to_half_f32` et `rope_half_to_interleaved_f32` pour permuter proprement les checkpoints Meta.
:::

```mermaid
flowchart TD
    subgraph IN["Entrées d'attention"]
        QKV["Q [B, H_q, S, D], K/V [B, H_kv, S, D]<br/>Groupe GQA g = H_q / H_kv"]:::copper
        PERM["Chargeur de poids (synop-translate)<br/>rope_interleaved_to_half_f32()"]:::copper
    end

    subgraph ATTN["Chemin d'attention synop-compute"]
        ROPE["rope() — NeoX Split-Half<br/>theta, pos_offset, [B, H, S, D]"]:::teal
        TILE["FlashAttnTileConfig::for_profile()<br/>Tuiles SRAM BR x BC + softmax en ligne"]:::teal
        PAGED["paged_attention_splitk()<br/>Pages KV F32 / INT8 / FP8_E4M3FN"]:::teal
    end

    subgraph OUT["Sortie exacte &amp; réduction"]
        LSE["(m, l, O) par tuile &amp; fusion LSE<br/>O = sum(alpha_i * O_i)"]
    end

    PERM --> ROPE
    QKV --> ROPE
    ROPE --> TILE --> LSE
    ROPE --> PAGED --> LSE
```

---

## 2. FlashAttention : découpage en tuiles Online Softmax

L'attention par produit scalaire mis à l'échelle naïve exige deux passes sur la ligne de scores : une pour trouver le maximum $m$ et une pour normaliser $\exp(s_j - m)$. FlashAttention fusionne les deux en une unique passe en flux sur les tuiles clés/valeurs $(K_t, V_t)$.

Pour chaque tuile de logits mis à l'échelle $S_t = Q_i K_t^\top / \sqrt{d}$, le kernel maintient un maximum courant $m$, un normalisateur $\ell$ et un accumulateur de sortie non normalisé $\tilde{O}$ :

$$
m_{\text{new}} = \max(m, \max(S_t)), \qquad
\ell_{\text{new}} = e^{m - m_{\text{new}}}\,\ell + \sum \exp(S_t - m_{\text{new}})
$$

$$
\tilde{O}_{\text{new}} = e^{m - m_{\text{new}}}\,\tilde{O} + \exp(S_t - m_{\text{new}})\,V_t, \qquad
O = \tilde{O} / \ell
$$

Stocker le scalaire $\mathrm{LSE} = m + \ln \ell$ par ligne rend l'attention associative entre partitions. Ce même invariant exact alimente `paged_attention_splitk` et `cascade_merge_lse` dans `serving_attn.rs`.

:::compare
@col bad Attention matérialisée naïve + MHA
- Écrit l'intégralité de la matrice d'attention `[B, H, S, S]` en HBM, consommant $O(S^2)$ en mémoire.
- Duplique les caches KV complets pour chaque tête de requête ($H_{kv} = H_q$), épuisant la VRAM pendant le décodage.
- Complète (pad) les prompts de longueurs mixtes jusqu'à la séquence la plus longue du batch, gaspillant des FLOPs.
- Mélange silencieusement RoPE entrelacé Meta et split-half HF, brouillant les logits sans plantage.

@col good FlashAttention + GQA + RoPE exact dans SynOP
- Diffuse des tuiles `br x bc` à travers la SRAM avec softmax en ligne, gardant l'empreinte HBM en $O(S)$.
- Impose `h_q % h_kv == 0` pour le partage KV GQA/MQA, réduisant le trafic cache KV d'un facteur $H_q / H_{kv}\times$.
- Compacte les batches irréguliers via `cu_seqlens_q`/`cu_seqlens_k` et supporte la déquantification KV à la volée `Int8PerToken` / `Fp8E4M3PerToken`.
- Les convertisseurs explicites `rope_interleaved_to_half_f32` / `rope_half_to_interleaved_f32` garantissent la parité de disposition.
:::

---

## 3. Attention à requêtes groupées (GQA/MQA) et dispositions RoPE

L'**attention à requêtes groupées (GQA)** associe chaque tête KV $h_{kv}$ à un groupe contigu de $g = H_q / H_{kv}$ têtes de requête. Poser $g = 1$ retrouve la Multi-Head Attention (MHA) ; poser $H_{kv} = 1$ retrouve la Multi-Query Attention (MQA).

Les **plongements positionnels rotatifs (RoPE)** font tourner des paires de coordonnées dans chaque vecteur de tête selon des angles dépendant de la position, de sorte que les produits scalaires encodent la distance relative $p - q$ :

$$
\theta_i = \text{base}^{-2i / D}, \qquad
\begin{pmatrix} x'_a \\ x'_b \end{pmatrix} =
\begin{pmatrix} \cos(p\theta_i) & -\sin(p\theta_i) \\ \sin(p\theta_i) & \cos(p\theta_i) \end{pmatrix}
\begin{pmatrix} x_a \\ x_b \end{pmatrix}
$$

Les indices de paire $(a, b)$ diffèrent selon les frameworks — charger des poids sous la mauvaise convention détruit silencieusement la précision :
- **Meta entrelacé (interleaved)** : associe les éléments adjacents $(2i,\; 2i+1)$, c'est-à-dire $(\mathrm{re}_0, \mathrm{im}_0, \mathrm{re}_1, \mathrm{im}_1, \dots)$.
- **HuggingFace / NeoX split-half** : associe $(i,\; i + D/2)$, ce qui correspond à la disposition native de `synop-compute::ops::rope`.

:::steps
#### 1. Choisir la génération d'attention optimisée pour le matériel
`FlashAttnTileConfig::for_profile` inspecte `GpuArchProfile` et dispatche `Fa4BlackwellTcgen05Tmem` (SM100), `Fa3HopperWgmmaTma` (SM90), `Fa2Sm120BlockScaled` (SM120), `Fa2WarpMma` (SM80+), ou `Fa1Tiled` / `SdpaFallback`.

#### 2. Vérifier ou permuter les poids RoPE Q/K au chargement
Les checkpoints exportés dans l'ordre entrelacé Meta exécutent `rope_interleaved_to_half_f32` (disponible dans `synop-translate`, `synop-ffi` et `synop-node`) avant d'entrer dans `rope()` en NeoX split-half.

#### 3. Associer les têtes de requête aux pages KV partagées
Au décodage, `paged_attention_splitk` lit les blocs KV physiques compressés via `block_tables` et `context_lens`, en imposant `1 <= head_dim <= 256` et `h_q % h_kv == 0`.

#### 4. Fusionner les splits ou préfixes partagés avec un LSE exact
Lorsque `num_splits > 1` ou qu'un prompt partage un cache de préfixe, la réduction LSE en ligne combine les sorties partielles sans aucune erreur d'approximation.
:::

---

## 4. Référence d'ordonnancement de tuiles et de serving

:::details Matrice de génération `FlashAttnTileConfig` (`flash_attn_port.rs`)
| Variante | Tuile (`br x bc`) | Warps / Étages | Fonctionnalités matérielles clés | Symbole d'entrée |
| :--- | :--- | :--- | :--- | :--- |
| `Fa4BlackwellTcgen05Tmem` | `128 x 128` | `8` / `4` | `TMA`, `tcgen05` TMEM, KV FP8/NVFP4 | `synop_fa4_blackwell_sm100_fwd` |
| `Fa3HopperWgmmaTma` | `128 x 64` | `8` / `3` | `TMA`, Hopper `wgmma`, KV FP8 | `synop_fa3_hopper_async_fwd` |
| `Fa2Sm120BlockScaled` | `64 x 64` | `4` / `2` | `TMA`, MMA block-scaled, KV FP8/NVFP4 | `synop_fa2_sm120_blockscaled_fwd` |
| `Fa2WarpMma` | `64 x 64` (SM80) / `64 x 32` | `4` / `2` | `cp.async`, warp MMA, KV FP8 optionnel | `synop_fa2_warp_mma_smem_fwd` |
| `Fa1Tiled` | `32 x 32` | `4` / `1` | Tuilage en mémoire partagée | `synop_fa1_tiled_smem_fwd` |
| `SdpaFallback` | `16 x 16` | `1` / `1` | Repli universel | `synop_fa1_tiled_smem_fwd` |
:::
