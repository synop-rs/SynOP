# Multimodale Generierung & Domänen-Erweiterungsarchitekturen

:::tldr
- **Ziel** | Verstehen, wie SynOP Vision (`synop-vision`), Audio (`synop-audio`), Bild-/Video-/Audio-Generierung (`MMDiTBlock`, `CausalConv3d`, `AudioVisualSyncBlock`, `ConvTranspose1d`, `SnakeActivation`), differenzierbares 3D-Rendering (`3DGS`, `HashGrid NeRF`), Protein-`SE(3)`-Geometrie (`IPA`, `TriangleAttention`) und GNNs auf einem einzigen `DenseTensor`- + `PortModule`- + `ParamOverlay`-Kern vereint.
- **Pipeline** | Modalitäts-Encoder -> Backbones (`MMDiTBlock` / `NoiseFlowScheduler` / `IPA` / `GNN`) -> Decoder & differenzierbare Renderer (`3DGS` / `HashGrid NeRF`)
- **Garantie** | `#![forbid(unsafe_code)]`, keine externen C++-SDKs, geräteresidente 0-D2H-Pfade und Parität über 6 Programmiersprachen.
:::

---

## 1. Zwei komplementäre neuronale Rendering-Modelle

Neuronale 3D-Szenen balancieren Trainingsrepräsentation, Abfragekosten und Deployment-Fußabdruck gegeneinander aus. `synop-3d` liefert beide Leitparadigmen nebeneinander — ohne externe Abhängigkeiten und unter `#![forbid(unsafe_code)]`.

**3D Gaussian Splatting (3DGS)** speichert eine explizite Wolke anisotroper 3D-Gaußglocken, die in 2D-Ellipsen projiziert und von vorn nach hinten zusammengesetzt werden. **Instant-NGP NeRF** speichert ein implizites Strahlenfeld in einer kompakten räumlichen Multi-Resolution-Hash-Tabelle, die durch ein 2-Schichten-MLP decodiert wird.

:::cards
@card [3DGS] `GaussianSplat3dScene` (`gs3d.rs`)
Hält lernbare `means3d [N, 3]`, `log_scales [N, 3]`, `quats_wxyz [N, 4]`, `sh_dc [N, 3]` und `opacity_logits [N]`. Implementiert `render_camera`, `backward_raster` und adaptive Dichtesteuerung über `densify_and_prune`.

@card [EWA + RASTER] Projektion & Alpha-Compositing (`rendering.rs`)
`gaussian_3d_project_splats` projiziert die 3D-Kovarianz per affiner EWA-Linearisierung und sortiert Tiefen über IEEE-754-`f32::total_cmp`. `gaussian_splat_rasterize_fwd`/`bwd` führt Front-to-Back-Alpha-Blending auf CUDA NVRTC (`synop_gaussian_splat_rasterize_fwd_f32`) oder parallelen CPU-Zeilenblöcken aus.

@card [HASHGRID] `HashGridConfig` (`rendering.rs`)
Bildet 3D-Koordinaten in $[0, 1]^3$ über `num_levels` (Standard `8`) geometrische Gitter auf eine Tabelle `[L, T, F]` (Standard `table_size = 4096`, `feat_dim = 2`) ab. Führt trilineare Eckpunkt-Interpolation mit deterministischem Primzahl-XOR-Hashing aus.

@card [NERF] `InstantNgpNerfModel` (`nerf.rs`)
Kombiniert `hash_table [L, T, F]` mit `mlp_fc1` (ReLU) und `mlp_out` (`[sigma_raw, r, g, b]`). Nutzt Softplus-Dichte, Sigmoid-RGB und differenzierbare Emissions-Absorptions-Quadratur (`nerf_volume_render_fwd_tensor` / `nerf_volume_render_bwd`).
:::

```mermaid
flowchart TD
    subgraph GS["3D Gaussian Splatting (gs3d.rs)"]
        GPARAM["means3d, log_scales, quats_wxyz<br/>sh_dc, opacity_logits"]:::copper
        EWA["gaussian_3d_project_splats()<br/>EWA Sigma_2D = J W Sigma_3D W^T J^T + 0.3 I"]:::teal
        RAST["gaussian_splat_rasterize_fwd/bwd()<br/>Front-to-Back-Alpha + T &lt; 1e-4 Frühstopp"]:::teal
    end

    subgraph NGP["Instant-NGP HashGrid-NeRF (nerf.rs)"]
        COORDS["Strahl-Sample-Koordinaten [N, 3] in [0, 1]^3"]:::copper
        HASH["hash_grid_encode_fwd/bwd()<br/>Multi-Res trilinear + ngp_spatial_hash"]:::teal
        MLP["mlp_fc1 (ReLU) -&gt; mlp_out<br/>softplus(sigma), sigmoid(RGB)"]:::teal
        VOL["nerf_volume_render_fwd/bwd()<br/>Emissions-Absorptions-Quadratur"]:::teal
    end

    subgraph OUT["Gemeinsame Pure-Rust-Ausgabe"]
        IMG["RGB-Bild, Tiefe, Transmittanz<br/>Null externe Crates (#![forbid(unsafe_code)])"]
    end

    GPARAM --> EWA --> RAST --> IMG
    COORDS --> HASH --> MLP --> VOL --> IMG
```

---

## 2. Die Kernmathematik: EWA-Projektion, Alpha-Blending und räumliches Hashing

In 3DGS projiziert **Elliptical Weighted Average (EWA)**-Splatting jede 3D-Kovarianz $\Sigma_{3D}$ über die Ansichtsrotation $W$ und die perspektivische Jacobi-Matrix $J$ und addiert einen `0.3 I`-Tiefpassfilter gegen Subpixel-Aliasing:

$$
\Sigma_{2D} = J W \Sigma_{3D} W^\top J^\top + 0.3 I
$$

Während der Front-to-Back-Rasterisierung wertet jeder Splat seinen 2D-Kegelschnitt-Exponenten $p = -\frac{1}{2}(a\,\Delta x^2 + 2b\,\Delta x\Delta y + c\,\Delta y^2)$ aus, überspringt Splats außerhalb von $[-20, 0]$ oder mit $\alpha < 1/255$, begrenzt $\alpha \le 0.99$ und bricht frühzeitig ab, sobald die Resttransmittanz unter $10^{-4}$ fällt:

$$
C = \sum_i T_i \alpha_i c_i + T_{\text{rem}} c_{\text{bg}}, \qquad
T_{i+1} = T_i (1 - \alpha_i)
$$

In Instant-NGP berechnet jede Ebene $l$ die Auflösung $N_l = \lfloor N_{\text{base}} \cdot b^l \rfloor$, hasht die acht Würfelecken $(x, y, z)$ in eine flache Tabelle der Größe $T$ und interpoliert ihre Merkmalsvektoren trilinear:

$$
h(x, y, z) = (x \oplus 2654435761\,y \oplus 805459861\,z) \bmod T
$$

:::compare
@col bad Schweres Python + eigene C++/CUDA-Erweiterungen
- Zieht PyTorch, `nvcc`, `ninja` und plattformspezifische Wheel-Toolchains an, nur um ein Bild zu rendern.
- Stürzt auf Unity, Unreal Engine 5, iOS, Android oder Web-Zielen ohne Python ab oder verweigert den Build.
- Getrennte Trainings- und Engine-Codebasen verursachen numerische Abweichungen zwischen Checkpoints und Laufzeitausgabe.
- Ungeprüfte `NaN`-Tiefen beim Sortieren können Panics auslösen oder die Splat-Reihenfolge beschädigen.

@col good Reines Rust `synop-3d` (null externe Crates)
- Kompiliert unter `#![forbid(unsafe_code)]` ausschließlich mit Workspace-Crates (`synop-dtype`..`synop-nn`).
- Bettet sich über `synop-ffi` / C-ABI direkt in Unity, UE5, Desktop-Spiele und mobile Apps ohne Python ein.
- Führt dieselben analytischen Forward-/Backward-Ops auf CPU-Threads oder CUDA NVRTC (`AUDIO_VISION_3D_CUDA_SRC`) aus.
- Sortiert Splats mit IEEE-754-`f32::total_cmp` und bietet fehlertolerantes `try_gaussian_3d_project_splats`.
:::

---

## 3. Warum reines Rust sich in Unity, UE5 und Mobilgeräte einbettet

Spiel-Engines und mobile Apps liefern native C/C++-Plugins mit strengen Vorgaben zu Binärgröße, Sicherheit und Cross-Compilation aus. Ein eingebetteter Python-Interpreter oder eine riesige CUDA-Build-Pipeline sprengt das mobile Packaging und fügt Gigabyte an Laufzeitgewicht hinzu.

Da `synop-3d` weder externe Crates noch `unsafe`-Blöcke enthält, kompiliert es neben `synop-ffi` sauber zu einer kompakten nativen Bibliothek. Dieselben Szenengewichte (`GaussianSplat3dScene` oder `InstantNgpNerfModel`) laufen deterministisch auf Entwickler-CPUs, Mobilgeräten und CUDA-Workstations.

:::steps
#### 1. 3DGS für explizite Echtzeitszenen oder HashGrid-NeRF für kompakte Felder wählen
Nutzen Sie `GaussianSplat3dScene` für editierbare punktartige Primitive mit adaptiver Dichtesteuerung per `densify_and_prune`. Nutzen Sie `InstantNgpNerfModel` für eine festgroße Hash-Tabelle `[L, T, F]` samt winzigem 2-Schichten-MLP für beliebige 3D-Abfragepunkte.

#### 2. Projektion und Rendering über `ComputeContext` ausführen
Auf CUDA-Kontexten kompilieren und starten `gaussian_splat_rasterize_fwd`, `hash_grid_encode_fwd` und `nerf_volume_render_fwd_tensor` NVRTC-Kernel aus `AUDIO_VISION_3D_CUDA_SRC`. Auf CPU-Kontexten laufen parallele Chunk-Schleifen ohne Änderung am Aufrufercode.

#### 3. Exaktes Ausführungsmodell des Rasterizers beachten
Im aktuellen Kernel `synop-compute::domains::rendering` startet `synop_gaussian_splat_rasterize_fwd_f32` ein 1D-pixelparalleles Grid `(height * width).div_ceil(256)` über die tiefensortierte Splat-Liste (noch kein Shared-Memory-2D-Tile-Binning-Pass), was den Kernel kompakt und auf kleinen bis mittleren Szenen portabel hält.

#### 4. Mit analytischen Backward-Durchläufen trainieren oder feinabstimmen
Rufen Sie `backward_raster`, `backward_hash_grid` und `backward_volume_render` direkt auf, um exakte Gradienten für Splat-Parameter, Hash-Tabelleneinträge, Dichten und Farben zu erhalten.
:::

---

## 4. Modul- & Konfigurationsreferenz

:::details Öffentliche API von `synop-3d` und Standardwerte von `HashGridConfig`
| Symbol | Modul | Rolle / Standardwert |
| :--- | :--- | :--- |
| `GaussianSplat3dScene` | `synop-3d::gs3d` | Hält `means3d`, `log_scales`, `quats_wxyz`, `sh_dc`, `opacity_logits`; implementiert `Module` & `PortModule`. |
| `CameraIntrinsics` | `synop-3d::ops` | Lochkameramodell: `width`, `height`, `fx`, `fy`, `cx`, `cy`, `view_r: [f32; 9]`, `view_t: [f32; 3]`. |
| `ProjectedSplatSet` | `synop-3d::ops` | Tiefensortierte `indices`, `means2d`, `conics`, `colors`, `opacities`, `depths`. |
| `try_gaussian_3d_project_splats` | `synop-compute` | Fehlertolerante Projektion; weist `NaN`/`Inf`-Eingaben und -Tiefen mit `Err(ComputeError::InvalidArgument)` ab. |
| `InstantNgpNerfModel` | `synop-3d::nerf` | Kombiniert `hash_table [L, T, F]`, `mlp_fc1` (ReLU) und `mlp_out` (4 Ausgaben). |
| `HashGridConfig::default()` | `synop-3d::ops` | `num_levels: 8`, `table_size: 4096`, `feat_dim: 2`, `base_resolution: 8`, `per_level_scale: 1.5`. |
| `ngp_spatial_hash` | `domains/rendering.rs` | Primzahl-XOR-Hash: `(x ^ y.wrapping_mul(2_654_435_761) ^ z.wrapping_mul(805_459_861)) % table_size`. |
| `PointNet2SetAbstraction` | `synop-3d::pointnet` | 3D-Punktwolken-Set-Abstraction-Schicht gepaart mit `ball_query_gpu` und `scatter_sum_gpu`. |
:::
