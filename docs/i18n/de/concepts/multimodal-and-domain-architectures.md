# Multimodale Generierung und Domänenerweiterungs-Architektur

:::tldr
- **Gelöstes Problem** | Fragmentierung, weil Bild-/Video-/Audiogenerierung, differenzierbares 3D-Rendering (`3DGS`/`NeRF`), Proteinfaltung (`SE(3)`-Geometrie) und Graphen (`GNN`) jeweils eigene Frameworks, C++-Extensions und Build-Pipelines erfordern.
- **Integriertes Design** | Auf demselben Kern aus `DenseTensor`, `CachingAllocator`, `PortModule` und `ParamOverlay` (LoRA/Quantisierung) setzt SynOP modular **Vision (`synop-vision`) · Audio (`synop-audio`) · multimodale Generierung (`multimodal_gen.rs`·`diffusion_flow.rs`) · 3D-Rendering/Voxel (`synop-3d`) · 3D-Geometrie/Proteine (`bio_attn.rs`·`EquivariantTpLayer`) · Graphen/Wissenschaft (`gnn.rs`·`scientific.rs`)** auf.
- **Laufzeit · Sprachunterstützung** | Alle Domänen-Crates wahren `#![forbid(unsafe_code)]` und `0` externe C++-Abhängigkeiten; die zentralen Generierungs- und Geometriemodule (`MMDiTBlock`·`AudioVisualSyncBlock`·`CausalConv3d`·`ConvTranspose1d`·`SnakeActivation`·`TriangleAttention`·`TriangleMultiplicativeUpdate`·`InvariantPointAttention`) sind direkt aus **6 Host-Sprachen (Rust·Python·TypeScript·C99/C++20·C#/Unity·Java 23)** aufrufbar.
:::

---

## 1. Wichtige Grundbegriffe vorab

- **Multimodale Generierung (`Diffusion` / `Rectified Flow` / `MMDiT`)**: Ein Generierungsparadigma, das latente Bild-, Video- oder Audiorepräsentationen schrittweise aus Gauß-Rauschen rekonstruiert. **`Rectified Flow`** interpoliert geradlinig zwischen Rauschen und Daten ($x_t = (1-t)x_0 + t\epsilon$) für hohe Qualität in wenigen Schritten; **`MMDiT`** (`SD3`·`Flux`·`Veo`) nutzt für Medien- und Text-/Bedingungs-Streams getrennte `AdaLN-Zero`-Modulationen und `QKV`-Projektionen mit gemeinsamer bidirektionaler Attention.
- **Classifier-Free Guidance (`CFG`)**: Verstärkt die Differenz zwischen bedingter (`cond`) und unbedingter Vorhersage (`uncond`) um den Faktor $w$ ($\hat{\epsilon} = \epsilon_\varnothing + w(\epsilon_c - \epsilon_\varnothing)$), um die Treue zu Prompt, Audio oder Bildbedingung zu steigern.
- **Zeitkausale 3D-Faltung (`CausalConv3d`) und periodische Aktivierung (`SnakeActivation`)**:
  - **`CausalConv3d`**: Polstert in 3D-Video-VAEs (`Wan-VAE`·`CogVideoX`·`Sora`) die Zeitachse `T` ausschließlich in die Vergangenheit (links) mit `(kT - 1)`, sodass Ausgabeframe `t` niemals auf zukünftige Frames `> t` zugreift.
  - **`SnakeActivation`**: Eine periodische Aktivierung der Form $x + \frac{1}{\alpha}\sin^2(\alpha x)$, die in Sprach- und Musik-Vocodern (`BigVGAN`·`DAC`) hochfrequente periodische Signalanteile stabil rekonstruiert.
- **Differenzierbare 3D-Repräsentationen (`3D Gaussian Splatting` & `HashGrid NeRF`)**:
  - **`3DGS` (3D Gaussian Splatting)**: Beschreibt Szenen als zehntausende bis millionen 3D-Gauß-Ellipsoide (Position, Kovarianz, Opazität, Kugelflächenfunktionen für Farbe), projiziert sie per **EWA-Projektion (Elliptical Weighted Average)** in 2D und rastert sie differenzierbar per Front-to-Back-Alpha-Blending.
  - **`HashGrid NeRF` (Instant-NGP)**: Schlägt 3D-Koordinaten $(x,y,z)$ an den Gitterecken mehrerer Auflösungen per Raum-Hash (`(x·p1 ^ y·p2 ^ z·p3) mod T`) nach, interpoliert trilinear und rekonstruiert Farbe und Dichte über ein kompaktes MLP samt Volumenintegration.
- **`SE(3)`-Äquivarianz / -Invarianz und starrer Frame (`Rigid3D`)**: Die Gruppe der Rotationen und Translationen im 3D-Raum heißt **`SE(3)`**. In Molekül- und Proteinstrukturmodellen (`AlphaFold2/3`·`NequIP`·`MACE`) müssen skalare Vorhersagen unter globaler Drehung/Verschiebung gleich bleiben (**invariant**) und Vektorvorhersagen identisch mitrotieren (**äquivariant**).
- **Message Passing (`GNN`) und Fourier Neural Operator (`FNO2D`)**:
  - **`GNN`**: Sammelt auf unregelmäßigen Graphen Nachbarknoten- und Kantenmerkmale (`index_select` → `scatter_add_dim`), um Knotenrepräsentationen zu aktualisieren (`GATv2`·`GraphSAGE`·`GIN`·`MPNN`·`R-GCN`).
  - **`FNO2D`**: Führt Faltungen über 2D-FFT im Frequenzraum aus, um kontinuierliche physikalische Felder wie PDEs auflösungsunabhängig zu lernen.

---

## 2. Das Problem und SynOPs Domänenintegration

Reale Deep-Learning-Pipelines enden selten bei einem reinen Text-LLM. Sobald multimodale Generierung (Video+Audio+Bild), 3D-Szenenrekonstruktion (Unity/UE5-Einbettung), Strukturbiologie/Molekülsimulation und Graphenempfehlungen zusammenkommen, zwingt das klassische Ökosystem zu **separaten C++/CUDA-Extensions pro Domäne (diff-gaussian-rasterization, tiny-cuda-nn, PyG, torchaudio, OpenFold)** — mit voneinander isolierten Allokatoren, Autograd-Tapes, LoRA-Adaptern und Deployment-ABIs.

SynOP hält stattdessen die **3 Kernverträge (`DenseTensor` + `PortModule` + `ParamOverlay`)** konstant und setzt sämtliche Nicht-LLM-Domänen auf dieselben Layer-1-Operatoren, denselben Speicherpool und dieselbe Autograd-Grenze auf.

| Domäne | SynOP-Crate · Modul | Zentrale Primitiven | Ausführungspfad (CPU / CUDA) |
| :--- | :--- | :--- | :--- |
| **Bild · Video-Generierung** | `synop-nn` (`diffusion_flow.rs`, `multimodal_gen.rs`) | `NoiseFlowScheduler` (DDPM/DDIM/Rectified Flow), `ConditionedDiTBlock`, `MMDiTBlock`, `CausalConv3d`, `PatchEmbed3d`/`Unpatchify3d`, `ConvTranspose3d`, `cfg_combine`/`multi_cfg_combine` | **`MMDiT`·`CausalConv3d`·`PatchEmbed3d`·`CFG` 0-D2H Device-resident**; `ConvTranspose3d` per Multi-Core-Threadpool |
| **Audio · Sprache · AV-Sync** | `synop-audio` + `multimodal_gen.rs` | `ConformerBlock`, `RnntTransducerModel`, `ResidualVectorQuantizer` (RVQ), `FsqQuantizer`, `ConvTranspose1d`, `SnakeActivation`, `AudioVisualSyncBlock`, `STFT`/`LogMel`/`MFCC` | **`Conformer`·`RNN-T Joint`·`ConvTranspose1d`·`Snake`·`AVSync` 0-D2H Device-resident**; `RVQ`/`FSQ` per Multi-Core-Parallelisierung |
| **Vision-Backbones** | `synop-vision` (`blocks.rs`, `ops.rs`) + `spatial_attn.rs` | `ConvNeXtBlock`, `SwinTransformerBlock`, `SwinWindowAttention`, `AxialAttention`, `VitVisionBlock`, `MbConvBlock`, `FPN`, `DeformConv2d`, `MSDeformAttn`, `RoIAlign`, `NMS` | **`synop-vision/blocks.rs` komplett 0-D2H Device-resident**; `MSDeformAttn` mit analytischem Backward |
| **3D · Differenzierbares Rendering** | `synop-3d` (`gs3d.rs`, `nerf.rs`, `pointnet.rs`) + `specialized.rs` | `GaussianSplat3dScene` (EWA-Projektion + Alpha-Compositing), `InstantNgpNerfModel` (Multi-Scale-`HashGrid`), `PointNet2SetAbstraction`, `Conv3d`, `SubmanifoldSparseConv3d` (`VoxelRulebook`) | `domains/rendering.rs` + `Conv3d` + `SparseConv3d` CPU-/CUDA-Kernel + analytisches Backward |
| **Proteinfaltung · `SE(3)`-Geometrie** | `synop-nn` (`bio_attn.rs`, `specialized.rs`) | `Rigid3D`, `InvariantPointAttention` (`IPA`), `TriangleMultiplicativeUpdate`, `TriangleAttention`, `fape_loss`, `EquivariantTpLayer` ($Y_{lm}$ $l=0,1,2$ + Clebsch-Gordan-TP) | **`TriangleMult`·`TriangleAttn`·`EquivariantTpLayer` 0-D2H Device-resident**; `IPA` per Multi-Core-Parallelisierung und `SE(3)`-Invarianzprüfung |
| **Graphen · SciML · SNN** | `synop-nn` (`gnn.rs`, `scientific.rs`, `snn.rs`) | `GatV2Conv`, `GraphSageConv`, `GinConv`, `MpnnEdgeConv`, `RGcnConv`, `GraphTransformerGpsBlock`, `Fno2dBlock`, `TttLinearBlock`, `AelifSpikingBlock`, `SpikformerBlock` | **`GIN`·`MPNN`·`R-GCN`·`GraphSAGE(Sum/Mean)` 0-D2H Device-resident**; `FNO2D` mit 2D-FFT-Kernel |

---

## 3. Kernarchitektur

:::cards
@card [Multimodaler Generierungs-Stack] `diffusion_flow.rs` · `multimodal_gen.rs`
Kombiniert `NoiseFlowScheduler` (deterministisches Philox4x32-Rauschen + DDPM/DDIM/Rectified Flow) mit `MMDiTBlock`, `AudioVisualSyncBlock`, `CausalConv3d`, `PatchEmbed3d`, `ConvTranspose1d` und `SnakeActivation` für Bild-, Video- und Audiogenerierung innerhalb eines einzigen Frameworks.

@card [Differenzierbares 3D · Rendering] `synop-3d` · `domains/rendering.rs`
Führt `GaussianSplat3dScene` (EWA-Projektion, Tiefensortierung, Tile-Alpha-Blending, adaptive Verdichtung/Ausdünnung) sowie `InstantNgpNerfModel` (Multi-Scale-`HashGrid` + Volumenintegration) ohne externe C++-Extensions in `#![forbid(unsafe_code)]`-Rust + CUDA-Kerneln aus — direkt einbettbar in Unity, UE5 und mobile Ziele.

@card [Protein- & `SE(3)`-Geometrie-Stack] `bio_attn.rs` · `EquivariantTpLayer`
Unterstützt 3D-Molekül- und Proteinmodelle über `InvariantPointAttention` (`IPA`) auf `Rigid3D`-Frames und `fape_loss`, batched-GEMM-basierte `TriangleMultiplicativeUpdate`/`TriangleAttention` sowie `EquivariantTpLayer` mit Kugelflächenfunktionen und Clebsch-Gordan-Produkt (CPU/CUDA/Autograd).

@card [Gemeinsamer Erweiterungsvertrag] `PortModule` · `TensorPacket` · `ParamOverlay`
Alle Domänenblöcke teilen den `DenseTensor`-Speicherpool, namensbasierte `TensorPacket`-Ports und nicht-invasive `ParamOverlay`-Injektion (LoRA/Quantisierung), sodass multimodale Kopplungen ohne zusätzliche Adapterschicht auskommen.
:::

```mermaid
flowchart TD
    subgraph CORE["Gemeinsame Kernverträge (Layer 0~3)"]
        DT["DenseTensor + CachingAllocator + Philox4x32"]:::copper
        PM["PortModule (TensorPacket) + ParamOverlay (LoRA/Quant)"]:::copper
        L1["Parallele Layer-1-Kernel: sdpa · matmul · conv1d/2d/3d · permute_nd · scatter_add_dim"]:::copper
    end

    subgraph GEN["Multimodale Generierung (Bild · Video · Audio)"]
        MM["MMDiTBlock · ConditionedDiTBlock · NoiseFlowScheduler"]:::teal
        VID["CausalConv3d · PatchEmbed3d · AudioVisualSyncBlock"]:::teal
        AUD["Conformer · RNN-T · RVQ/FSQ · ConvTranspose1d · Snake"]:::teal
    end

    subgraph PHYS["3D · Geometrie · Graphen · Wissenschaft"]
        R3D["synop-3d: 3DGS (EWA) · HashGrid NeRF · SparseConv3d"]:::teal
        BIO["bio_attn.rs: IPA (SE(3)) · Triangle · EquivariantTp"]:::teal
        GNN["gnn.rs · scientific.rs: GATv2/GIN/R-GCN · FNO2D · TTT"]:::teal
    end

    DT & PM & L1 --> MM & VID & AUD
    DT & PM & L1 --> R3D & BIO & GNN
```

---

## 4. Unterschied zu herkömmlichen Ansätzen

:::compare
@col bad Fragmentierte domänenspezifische C++/CUDA-Extensions
- Für Video-DiT (`diffusers`), Audio (`torchaudio`), 3DGS (`diff-gaussian-rasterization`), NeRF (`tiny-cuda-nn`), GNN (`PyG`) und Proteine (`OpenFold`) müssen jeweils eigene C++/CUDA-Extensions gebaut und versioniert werden.
- Abweichende Tensorformate, Speicherpools und Zufallsgeneratoren erzeugen Kopier-Overhead und zerstören die Reproduzierbarkeit bei multimodalen Pipelines.
- Das direkte Einbetten von 3DGS-, Audio- oder Videomodellen in Game-Engines (Unity/UE5) oder JVM-/C#-Umgebungen ist äußerst aufwändig.

@col good SynOP: ein Kern + modulare Domänenerweiterungen
- Vision, Audio, Videogenerierung, 3D-Rendering (`3DGS`/`NeRF`), Protein-`SE(3)` und GNN teilen **denselben `DenseTensor` + `CachingAllocator` + `Philox4x32`**.
- Kompilation und Auslieferung erfolgen in reinem Rust plus GPU-Kernel-Laden via Laufzeit-`dlopen` ohne externe C++-SDK-Builds.
- Über dieselbe C99-ABI-Firewall laufen die identischen Generierungs- und Domänenmodule nicht nur in Python, sondern auch in **C++20, C#/Unity, Java 23 und TypeScript**.
:::

---

## 5. Ausführungsablauf und Integration in 6 Host-Sprachen

:::steps
#### 1. Modalitätsspezifische Encoder und Patchifizierung zusammenstellen
Bilder nutzen `PatchEmbed2d` / `ConvNeXtBlock`, Videos `CausalConv3d` + `PatchEmbed3d` (inklusive Ausgabe von `3D M-RoPE`-Koordinaten), Audio `LogMelFrontend` / `ConformerBlock` / `RVQ`·`FSQ`, und 3D-/Moleküldaten `HashGrid` / `SubmanifoldSparseConv3d` / `Rigid3D` zur Projektion in den gemeinsamen `DenseTensor`-Raum.

#### 2. Backbones verbinden und Generierungs-Schedule ausführen
Bild-, Video- und Audiogenerierung laufen über `NoiseFlowScheduler` (Rectified Flow/DDIM) + `MMDiTBlock` + `AudioVisualSyncBlock` + `cfg_combine`; Proteinstrukturvorhersagen über `TriangleMultiplicativeUpdate` + `TriangleAttention` + `InvariantPointAttention`.

#### 3. Decoder und differenzierbares Rendering/Synthese
Latente Videotensoren werden mit `Unpatchify3d` + `ConvTranspose3d`, latente Audiosequenzen mit `ConvTranspose1d` + `SnakeActivation` und 3D-Szenen mit `GaussianSplat3dScene::render_camera` (3DGS) bzw. `InstantNgpNerfModel` (HashGrid NeRF) in die finale Ausgabe überführt.

#### 4. Identische Module aus 6 Host-Sprachen aufrufen
Die 10 Module `MMDiTBlock`, `AudioVisualSyncBlock`, `CausalConv3d`, `ConvTranspose1d`, `SnakeActivation`, `SwinWindowAttention`, `AxialAttention`, `TriangleAttention`, `TriangleMultiplicativeUpdate` und `InvariantPointAttention` sind in allen 6 Host-Sprachen verfügbar und geprüft: **Rust · Python (`synop.nn`) · TypeScript (`synop-node`) · C99 (`synop_c_nn.h`) · C++20 (`synop/nn.hpp`) · C#/Unity (`SynOP.Nn`) · Java 23 (`rs.synop.nn.AttentionModules`)**.
:::

---

## 6. Aktuelle Einschränkungen und Hinweise

- **Host-Grenze bei 3DGS, NeRF und einzelnen Hilfsoperationen**: `synop-compute::domains::rendering` stellt CUDA-Kernel für 3DGS-Rasterung, HashGrid-Encoding und Volumenrendering bereit; Teile der Vorverarbeitung in den höheren Wrappern (`synop-3d/src/gs3d.rs`, `pointnet.rs`) wie Kameravorbereitung oder `densify_and_prune` laufen jedoch über den Host-CPU-Pfad.
- **Module ohne ausgekoppelte dedizierte CUDA-Kernel**: `MMDiTBlock`, `AudioVisualSyncBlock`, `CausalConv3d`, `ConvTranspose1d`, `SnakeActivation`, `ConformerBlock`, `RNN-T Joint`, `TriangleMult/Attn` sowie `GIN`/`MPNN`/`R-GCN` arbeiten im 0-D2H Device-residenten Pfad (CUDA + Multi-Core-CPU). `ConvTranspose3d`, `InvariantPointAttention` (`IPA`), `MSDeformAttn` und `RVQ`/`FSQ` laufen derzeit auf dem Multi-Core-CPU-Threadpool; eigene fused CUDA-Kernel sind noch nicht getrennt implementiert.
- **FFI-Abdeckung einzelner 3D-/Generierungshelfer**: `ConvTranspose3d`, `PatchEmbed3d`/`Unpatchify3d`, `MSDeformAttn` und `fape_loss` stehen aktuell nur in Rust (`synop-nn`) zur Verfügung; Wrapper für weitere Host-Sprachen fehlen noch.

---

:::details Implementierungsspezifikation (Kernformeln: Rectified Flow · Snake · SE(3) IPA/FAPE · 3DGS EWA · HashGrid)
**1. Rectified Flow & Multi-Condition-CFG (`diffusion_flow.rs` · `multimodal_gen.rs`)**:

$$
x_t = (1 - t)\,x_0 + t\,\epsilon, \qquad v_\theta(x_t, t) \approx \epsilon - x_0
$$

$$
\hat{v} = v_\varnothing + \sum_{k} w_k\,(v_{c_k} - v_\varnothing)
$$

**2. Snake-Aktivierung für Audio-Vocoder (`multimodal_gen.rs`)**:

$$
\operatorname{Snake}_\alpha(x) = x + \frac{1}{\alpha}\sin^2(\alpha x)
$$

**3. `SE(3)`-invarianter FAPE-Verlust für Proteinfaltung (`bio_attn.rs`)**:

$$
\mathcal{L}_{\text{FAPE}} = \frac{1}{N M} \sum_{i=1}^{N}\sum_{j=1}^{M}
\frac{\min\!\left(\left\| T_{\text{pred}, i}^{-1}(x_{\text{pred}, j}) - T_{\text{true}, i}^{-1}(x_{\text{true}, j}) \right\|_2,\; d_{\text{clamp}}\right)}{Z}
$$

**4. 3D Gaussian Splatting EWA-Projektion und Alpha-Compositing (`synop-3d` · `domains/rendering.rs`)**:

$$
\Sigma_{3D} = R\, S\, S^\top R^\top, \qquad
\Sigma_{2D} = J\, W\, \Sigma_{3D}\, W^\top J^\top + \epsilon I
$$

$$
C = \sum_{i=1}^{K} c_i\,\alpha_i \prod_{j=1}^{i-1}(1 - \alpha_j), \qquad
T_i = \prod_{j=1}^{i-1}(1 - \alpha_j)
$$

**5. Instant-NGP Multi-Scale-Raum-Hash (`HashGrid`, `domains/rendering.rs`)**:

$$
h(x, y, z) = \bigl((x \cdot \pi_1) \oplus (y \cdot \pi_2) \oplus (z \cdot \pi_3)\bigr) \bmod T,
\qquad \pi_1 = 1,\; \pi_2 = 2{,}654{,}435{,}761,\; \pi_3 = 805{,}459{,}861
$$
:::
