# Génération multimodale et architectures d'extension par domaine

:::tldr
- **Objectif** | Voir comment SynOP unifie la vision (`synop-vision`), l'audio (`synop-audio`), la génération image/vidéo/audio (`MMDiTBlock`, `CausalConv3d`, `AudioVisualSyncBlock`, `ConvTranspose1d`, `SnakeActivation`), le rendu 3D différentiable (`3DGS`, `HashGrid NeRF`), la géométrie `SE(3)` protéique (`IPA`, `TriangleAttention`) et les GNN sur un noyau unique `DenseTensor` + `PortModule` + `ParamOverlay`.
- **Pipeline** | Encodeurs de modalité -> Backbones (`MMDiTBlock` / `NoiseFlowScheduler` / `IPA` / `GNN`) -> Décodeurs et moteurs de rendu différentiables (`3DGS` / `HashGrid NeRF`)
- **Garantie** | `#![forbid(unsafe_code)]`, zéro SDK C++ externe, chemins 0-D2H résidents sur périphérique et parité sur 6 langages de programmation.
:::

---

## 1. Deux modèles complémentaires de rendu neuronal

Les scènes 3D neuronales arbitrent entre représentation d'entraînement, coût de requête et empreinte de déploiement à l'exécution. `synop-3d` fournit les deux paradigmes phares côte à côte sans aucune dépendance externe et avec `#![forbid(unsafe_code)]`.

Le **3D Gaussian Splatting (3DGS)** stocke un nuage explicite de gaussiennes 3D anisotropes projetées en ellipses 2D puis composées d'avant en arrière. Le **NeRF Instant-NGP** stocke un champ de radiance implicite dans une table de hachage spatiale multi-résolution compacte, décodée par un MLP à 2 couches.

:::cards
@card [3DGS] `GaussianSplat3dScene` (`gs3d.rs`)
Détient les paramètres apprenables `means3d [N, 3]`, `log_scales [N, 3]`, `quats_wxyz [N, 4]`, `sh_dc [N, 3]` et `opacity_logits [N]`. Implémente `render_camera`, `backward_raster` et le contrôle adaptatif de densité via `densify_and_prune`.

@card [EWA + RASTER] Projection & composition alpha (`rendering.rs`)
`gaussian_3d_project_splats` projette la covariance 3D par linéarisation affine EWA et trie les profondeurs avec `f32::total_cmp` IEEE-754. `gaussian_splat_rasterize_fwd`/`bwd` exécute le blending alpha d'avant en arrière sur CUDA NVRTC (`synop_gaussian_splat_rasterize_fwd_f32`) ou en blocs de lignes parallèles sur CPU.

@card [HASHGRID] `HashGridConfig` (`rendering.rs`)
Projette les coordonnées 3D de $[0, 1]^3$ sur `num_levels` (par défaut `8`) grilles géométriques dans une table `[L, T, F]` (par défaut `table_size = 4096`, `feat_dim = 2`). Effectue une interpolation trilinéaire des coins avec hachage déterministe par XOR de nombres premiers.

@card [NERF] `InstantNgpNerfModel` (`nerf.rs`)
Associe `hash_table [L, T, F]` à `mlp_fc1` (ReLU) et `mlp_out` (`[sigma_raw, r, g, b]`). Utilise la densité softplus, le RGB sigmoïde et la quadrature émission-absorption différentiable (`nerf_volume_render_fwd_tensor` / `nerf_volume_render_bwd`).
:::

```mermaid
flowchart TD
    subgraph GS["3D Gaussian Splatting (gs3d.rs)"]
        GPARAM["means3d, log_scales, quats_wxyz<br/>sh_dc, opacity_logits"]:::copper
        EWA["gaussian_3d_project_splats()<br/>EWA Sigma_2D = J W Sigma_3D W^T J^T + 0.3 I"]:::teal
        RAST["gaussian_splat_rasterize_fwd/bwd()<br/>Alpha avant-arrière + arrêt anticipé T &lt; 1e-4"]:::teal
    end

    subgraph NGP["NeRF HashGrid Instant-NGP (nerf.rs)"]
        COORDS["Coordonnées d'échantillons de rayon [N, 3] dans [0, 1]^3"]:::copper
        HASH["hash_grid_encode_fwd/bwd()<br/>Trilinéaire multi-rés + ngp_spatial_hash"]:::teal
        MLP["mlp_fc1 (ReLU) -&gt; mlp_out<br/>softplus(sigma), sigmoid(RGB)"]:::teal
        VOL["nerf_volume_render_fwd/bwd()<br/>Quadrature émission-absorption"]:::teal
    end

    subgraph OUT["Sortie partagée en Rust pur"]
        IMG["Image RGB, profondeur, transmittance<br/>Zéro crate externe (#![forbid(unsafe_code)])"]
    end

    GPARAM --> EWA --> RAST --> IMG
    COORDS --> HASH --> MLP --> VOL --> IMG
```

---

## 2. Les mathématiques clés : projection EWA, blending alpha et hachage spatial

En 3DGS, le splatting **Elliptical Weighted Average (EWA)** projette chaque covariance 3D $\Sigma_{3D}$ via la rotation de vue $W$ et la jacobienne perspective $J$, en ajoutant un filtre passe-bas `0.3 I` pour éviter l'aliasing sous-pixel :

$$
\Sigma_{2D} = J W \Sigma_{3D} W^\top J^\top + 0.3 I
$$

Pendant la rastérisation d'avant en arrière, chaque splat évalue son exposant conique 2D $p = -\frac{1}{2}(a\,\Delta x^2 + 2b\,\Delta x\Delta y + c\,\Delta y^2)$, ignore les splats hors de $[-20, 0]$ ou tels que $\alpha < 1/255$, borne $\alpha \le 0.99$, et s'arrête dès que la transmittance résiduelle passe sous $10^{-4}$ :

$$
C = \sum_i T_i \alpha_i c_i + T_{\text{rem}} c_{\text{bg}}, \qquad
T_{i+1} = T_i (1 - \alpha_i)
$$

Dans Instant-NGP, chaque niveau $l$ calcule la résolution $N_l = \lfloor N_{\text{base}} \cdot b^l \rfloor$, hache les huit coins du cube $(x, y, z)$ dans une table plate de taille $T$, et interpole trilinéairement leurs vecteurs de caractéristiques :

$$
h(x, y, z) = (x \oplus 2654435761\,y \oplus 805459861\,z) \bmod T
$$

:::compare
@col bad Python lourd + extensions C++/CUDA personnalisées
- Entraîne PyTorch, `nvcc`, `ninja` et des chaînes de build de wheels spécifiques à chaque plateforme rien que pour afficher une image.
- Plante ou refuse de compiler sur Unity, Unreal Engine 5, iOS, Android ou les cibles Web dépourvues de Python.
- Des bases de code d'entraînement et de moteur séparées créent une dérive numérique entre les checkpoints et la sortie à l'exécution.
- Des profondeurs `NaN` non vérifiées lors du tri peuvent provoquer une panique ou corrompre l'ordre des splats.

@col good `synop-3d` en Rust pur (zéro crate externe)
- Compile sous `#![forbid(unsafe_code)]` en utilisant uniquement les crates du workspace (`synop-dtype`..`synop-nn`).
- S'intègre directement via `synop-ffi` / C-ABI dans Unity, UE5, les jeux desktop et les applications mobiles sans Python.
- Exécute les mêmes opérations analytiques forward/backward sur les threads CPU ou CUDA NVRTC (`AUDIO_VISION_3D_CUDA_SRC`).
- Trie les splats avec `f32::total_cmp` IEEE-754 et expose `try_gaussian_3d_project_splats` faillible.
:::

---

## 3. Pourquoi le Rust pur s'intègre dans Unity, UE5 et mobile

Les moteurs de jeu et les applications mobiles livrent des plugins C/C++ natifs soumis à des règles strictes de taille binaire, de sûreté et de compilation croisée. Embarquer un interpréteur Python ou un immense pipeline de build CUDA fournisseur casse le packaging mobile et ajoute des gigaoctets au runtime.

Parce que `synop-3d` n'a aucune crate externe et aucun bloc `unsafe`, il se compile proprement en une petite bibliothèque native aux côtés de `synop-ffi`. Les mêmes poids de scène (`GaussianSplat3dScene` ou `InstantNgpNerfModel`) tournent de manière déterministe sur les CPU de développement, les appareils mobiles et les stations CUDA.

:::steps
#### 1. Choisir 3DGS pour des scènes temps réel explicites ou HashGrid NeRF pour des champs compacts
Utilisez `GaussianSplat3dScene` lorsque vous souhaitez des primitives de type points éditables avec contrôle adaptatif de densité `densify_and_prune`. Utilisez `InstantNgpNerfModel` pour une table de hachage de taille fixe `[L, T, F]` associée à un petit MLP à 2 couches interrogé en tout point 3D.

#### 2. Exécuter la projection et le rendu via `ComputeContext`
Sur des contextes CUDA, `gaussian_splat_rasterize_fwd`, `hash_grid_encode_fwd` et `nerf_volume_render_fwd_tensor` compilent et lancent des kernels NVRTC issus de `AUDIO_VISION_3D_CUDA_SRC`. Sur des contextes CPU, ils exécutent des boucles parallèles par blocs sans changer le code appelant.

#### 3. Noter le modèle d'exécution exact du rastériseur
Dans le kernel `synop-compute::domains::rendering` actuel, `synop_gaussian_splat_rasterize_fwd_f32` lance une grille 1D parallèle par pixel `(height * width).div_ceil(256)` sur la liste de splats triés en profondeur (pas encore une passe binée par tuiles 2D en mémoire partagée), ce qui garde le kernel concis et portable pour les scènes petites à moyennes.

#### 4. Entraîner ou affiner avec des passes backward analytiques
Appelez directement `backward_raster`, `backward_hash_grid` et `backward_volume_render` pour obtenir les gradients exacts par rapport aux paramètres de splat, entrées de la table de hachage, densités et couleurs.
:::

---

## 4. Référence des modules et configurations

:::details API publique `synop-3d` et valeurs par défaut `HashGridConfig`
| Symbole | Module | Rôle / Défaut |
| :--- | :--- | :--- |
| `GaussianSplat3dScene` | `synop-3d::gs3d` | Détient `means3d`, `log_scales`, `quats_wxyz`, `sh_dc`, `opacity_logits` ; implémente `Module` & `PortModule`. |
| `CameraIntrinsics` | `synop-3d::ops` | Modèle sténopé : `width`, `height`, `fx`, `fy`, `cx`, `cy`, `view_r: [f32; 9]`, `view_t: [f32; 3]`. |
| `ProjectedSplatSet` | `synop-3d::ops` | `indices`, `means2d`, `conics`, `colors`, `opacities`, `depths` triés en profondeur. |
| `try_gaussian_3d_project_splats` | `synop-compute` | Projection faillible rejetant les entrées et profondeurs `NaN`/`Inf` avec `Err(ComputeError::InvalidArgument)`. |
| `InstantNgpNerfModel` | `synop-3d::nerf` | Combine `hash_table [L, T, F]`, `mlp_fc1` (ReLU) et `mlp_out` (4 sorties). |
| `HashGridConfig::default()` | `synop-3d::ops` | `num_levels: 8`, `table_size: 4096`, `feat_dim: 2`, `base_resolution: 8`, `per_level_scale: 1.5`. |
| `ngp_spatial_hash` | `domains/rendering.rs` | Hachage XOR premier : `(x ^ y.wrapping_mul(2_654_435_761) ^ z.wrapping_mul(805_459_861)) % table_size`. |
| `PointNet2SetAbstraction` | `synop-3d::pointnet` | Couche d'abstraction d'ensemble de nuages de points 3D associée à `ball_query_gpu` et `scatter_sum_gpu`. |
:::
