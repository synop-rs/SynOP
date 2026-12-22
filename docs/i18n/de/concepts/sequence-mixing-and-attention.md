# Sequenz-Mixing und Attention-Architektur

:::tldr
- **Gelöstes Problem** | Der `HBM`-Speicher- und KV-Cache-Engpass der `S × S`-Softmax-Attention, `RoPE`-Layout-Diskrepanzen sowie die architekturelle Fixierung von Sequenz-Mixern auf autoregressive LLM-Softmax-Attention.
- **Integriertes Design** | Unter dem **`SequenceMixer`-SPI** vereint SynOP **Softmax-Attention (`UniversalAttention`) · lineare `O(1)`-Zustands-Attention (`LinearAttention`, 8 Varianten) · Zustandsraummodelle (`SsmBlock`)** als gleichwertige Bausteine und ergänzt **Vision-, Multimodale- und 3D-Geometrie-Attention (`spatial_attn.rs` · `multimodal_gen.rs` · `bio_attn.rs`)** als komposierbare Blöcke.
- **Laufzeit · Sprachunterstützung** | Der Softmax-Pfad senkt den `HBM`-Bedarf per getiltem Online-Softmax von $O(S^2) \to O(S)$ und spart KV-Speicher über `GQA`/`MLA`; lineare Attention und `SSM` halten den Inferenz-Zustand konstant auf $O(1)$. Sowohl die Kern-Mixer (`UniversalAttention` · `LinearAttention` · `HybridSequenceBlock` · `SsmBlock`) als auch 10 Domänen- und multimodale Generierungsblöcke (`SwinWindowAttention` · `AxialAttention` · `MMDiTBlock` · `AudioVisualSyncBlock` · `CausalConv3d` · `ConvTranspose1d` · `SnakeActivation` · `TriangleAttention` · `TriangleMultiplicativeUpdate` · `InvariantPointAttention`) laufen über dieselbe ABI in **6 Host-Sprachen (Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23/Kotlin)**.
:::

---

## 1. Wichtige Grundbegriffe vorab

- **Sequenz-Mixer (Sequence Mixer)**: Oberbegriff für Schichten, die Informationen zwischen Token, Patches, Frames oder Atomen austauschen. Dazu gehören neben klassischer Softmax-Attention auch **lineare Attention**, **Zustandsraummodelle (`SSM`)** sowie **räumliche und geometrische Attention**.
- **`HBM` vs. `SRAM` und Online-Softmax (`LSE`)**: Der Geschwindigkeitsunterschied zwischen großem, relativ langsamem **`HBM`** (zweistellige GB) und kleinem, sehr schnellem On-Chip-**`SRAM`** (zwei- bis dreistellige KB) ist der Hauptengpass der Softmax-Attention. **Online-Softmax (`FlashAttention`)** vermeidet das Ausschreiben der gesamten Score-Matrix in `HBM`, indem es `br × bc`-Tiles in `SRAM` lädt und Maximum `m` sowie Normierungssumme `l` inkrementell korrigiert. Mit dem Zeilenwert **`LSE = m + ln(l)`** lassen sich Split-, Ring- und Prefix-Teilergebnisse verlustfrei zusammenführen.
- **`MHA` / `GQA` / `MQA` / `MLA`**:
  - **`MHA` / `GQA` / `MQA`**: Projektionsarten, bei denen `Q`-Heads `K/V`-Heads 1:1 (`MHA`), gruppenweise (`GQA`, $g = H_q / H_{kv}$) oder alle gemeinsam (`MQA`) nutzen.
  - **`MLA` (Multi-Head Latent Attention)**: Wie in `DeepSeek-V2/V3/R1` werden `Q` und `KV` in einen niedrigdimensionalen latenten Raum komprimiert und bei Bedarf rekonstruiert, was den KV-Cache erheblich verkleinert.
- **Lineare Attention und Delta-Regel (`DeltaNet` / `GDN` / `KDA` / `Mamba-2 SSD`)**: Sequenz-Mixer ohne Softmax, die einen festen Matrixzustand $S_t \in \mathbb{R}^{D_k \times D_v}$ rekurrent aktualisieren und so **Zeitkomplexität $O(T)$ sowie Inferenzspeicher $O(1)$** erreichen. Sie gliedern sich in additive Varianten (`StandardLinear`·`RetNet`·`GLA`·`Mamba-2 SSD`) und die **Householder-Delta-Regel** (`DeltaNet`·`GDN`·`GDN-2`·`KDA`), die alte Inhalte gezielt löscht und überschreibt.
- **Zustandsraummodell (`SSM`, State Space Model)**: Verarbeitet lange Sequenzen in linearer Zeit über die Zustandsgleichungen $h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t$, $y_t = C_t h_t$ in einem Zustandsvektor fester Größe (`Mamba` / `Mamba-2`).
- **`RoPE` / `M-RoPE` / `ALiBi` / `RelativeBias2D`**:
  - **`RoPE`**: Rotiert Paarungen im Head-Vektor positionsabhängig. **Meta `interleaved`** paart `(2i, 2i+1)`, **HF/NeoX `split-half`** paart `(i, i + D/2)`.
  - **`M-RoPE` (`MultiAxisRope`)**: Teilt `head_dim` auf die drei Achsen `(t, h, w)` für Video- und Multimodalkoordinaten auf.
  - **`ALiBi`** addiert einen distanzproportionalen negativen Bias, **`RelativeBias2D`** eine lernbare Bias-Tabelle für relative 2D-Koordinaten `(Δy, Δx)` innerhalb eines Fensters.
- **Domänenspezifische Attention (Vision · Multimodale Generierung · 3D-Geometrie)**:
  - **Swin Window / Axial / Deformable (`MSDeformAttn`)**: Reduziert die $O((HW)^2)$-Kosten auf 2D/3D-Gittern durch lokale Fenster (`W-MSA`/`SW-MSA`), Achsenzerlegung (Zeile, Spalte, Zeit) oder lernbares Multi-Scale-Sampling.
  - **`MMDiT` & Audio-Video-Synchronisierung**: Bild-/Video-/Audio-Stream und Bedingungs-Stream behalten eigene `AdaLN-Zero`-, `QKV`- und `QK-RMSNorm`-Parameter und führen über die verketteten Sequenzen gemeinsame bidirektionale Attention aus (`SD3`/`Flux`/`Veo`).
  - **`IPA` (Invariant Point Attention) & Triangle Attention**: Kombiniert bei der Proteinfaltung (`AlphaFold2/3`·`RFdiffusion`) 3D-Punktabstände im starren Frame $T_i = (R_i, t_i)$ jedes Residuums mit Dreieckskonsistenz im 2D-Pair-Tensor für **`SE(3)`-invariante** Attention.

---

## 2. Verallgemeinerter Designraum für Sequenz-Mixing & Attention: 6 orthogonale Achsen

Die klassische LLM-Kombination `Causal + GQA + 1D RoPE + FlashAttention` ist nur **ein Punkt** im Designraum. Um Sprach- und Hybrid-Langkontextmodelle (`Qwen3-Next`/`Kimi-Linear`/`Jamba`), Vision (`Swin`/`ViT`/`Deformable DETR`), multimodale Generierung (`SD3`/`Flux`/`Sora`/`Veo`/`Conformer`) und Proteinfaltung (`AlphaFold2/3`) einheitlich abzubilden, zerlegt SynOP den Raum in **6 orthogonale Achsen**.

| Designachse | Typische Verfahren | SynOP-Implementierung und Ausführungspfad |
| :--- | :--- | :--- |
| **1. Sequenz-Mixer-Familie (`SequenceMixer`-SPI)** | **Softmax Attention**, **Lineare Attention (8 Varianten)**, **SSM (`Mamba`)**, **Hybrid-Stacks** | **Implementiert (0 D2H)** — `UniversalAttention`, `LinearAttention` (`StandardLinear`/`RetNet`/`GLA`/`Mamba2Ssd`/`DeltaNet`/`GDN`/`GDN-2`/`KDA`), `SsmBlock` (`ssm_scan`), `HybridSequenceBlock` (`linear_attn.rs` · `specialized.rs`) |
| **2. Verbindungstopologie (Maske)** | Causal, Bidirectional, Sliding-Window, Cross-Attention, Block-Diffusion, Hybrid Prefix | **Implementiert (0 D2H)** — `6` `AttentionMaskMode`-Varianten (`universal_attn.rs`, Device-resident `sdpa`/`block_diffusion_attn_fwd`/`general_sdpa`) |
| **3. Positionskodierung** | None, 1D RoPE, **3D M-RoPE**, **ALiBi**, **2D-Relativ-Bias** | **Implementiert (0 D2H)** — `5` `PositionEncodingKind`-Varianten (`universal_attn.rs`, vollständig Device-resident inkl. `apply_multiaxis_rope` · `RelativeBias2D`) |
| **4. Projektion · Zustandskompression** | MHA, GQA, MQA, **MLA** (Low-Rank-Latent-KV), **rekurrenter $O(1)$-Zustand** | **Implementiert (0 D2H)** — `StandardGqa`, `MultiHeadLatent` + `absorbed_mla_paged_attention`, `LinearAttention` / `SsmBlock` `init_state → final_state` |
| **5. Vision · Multimodal · 3D-Geometrie** | **Swin**, **Axial (2D/3D)**, **MSDeformAttn**, **MMDiT**, **Audio-Visual Sync**, **AlphaFold `IPA` / Triangle** | **Implementiert** — `spatial_attn.rs`, `multimodal_gen.rs`, `bio_attn.rs` (`Axial`·`MMDiT`·`AVSync`·`TriangleMult`·`TriangleAttn`·`Conformer`·`Swin` 0 D2H Device-resident; `IPA`·`ConvTranspose3d` per Multi-Core-Threadpool parallelisiert) |
| **6. Hardware-Tiling · Verteilte Ausführung** | `FlashAttention`-Tiling, `Varlen`, `PagedAttention`, `Cascade LSE`, **Ring / Ulysses CP** | **Implementiert (0 D2H)** — `FlashAttnTileConfig`, `flash_attn_varlen`, `paged_attention_splitk`, `cascade_merge_lse`, `ExternalFlashAttnPort`, `RingAttentionCp`·`UlyssesAllToAllCp` (`synop-dist/src/parallel.rs`) |

---

## 3. Kernarchitektur

:::cards
@card [Gleichrangiges SPI] `SequenceMixer` · `HybridSequenceBlock` (`linear_attn.rs`)
Abstrahiert `SoftmaxAttention` (`UniversalAttention`), `LinearAttention` (8 Varianten + Layer-1-CPU/CUDA-Kernel `linear_attention_recurrence`) und `StateSpaceModel` (`SsmBlock` + CPU/CUDA-Kernel `ssm_scan`) hinter einem einzigen `Arc<dyn SequenceMixer>`, sodass Hybrid-Backbones wie `3:1 GDN:GQA`, `3:1 KDA:MLA` oder `Jamba` ohne Codeänderungen kombiniert werden können.

@card [Universelle Softmax-Attention] `UniversalAttention` (`universal_attn.rs`)
Führt `6` `AttentionMaskMode` × `5` `PositionEncodingKind` × `2` `AttentionProjectionKind` **0-D2H Device-resident** aus und integriert QK-RMSNorm, Logit-Soft-Capping sowie die `RelativeBias2D`-Tabelle.

@card [Multimodal · Raum · 3D-Geometrie] `spatial_attn.rs` · `multimodal_gen.rs` · `bio_attn.rs`
Bietet Vision (`SwinWindowAttention`·`AxialAttention`·`MSDeformAttn`), Bild-/Video-/Audio-Generierung (`MMDiTBlock`·`AudioVisualSyncBlock`·`CausalConv3d`·`ConvTranspose1d/3d`·`PatchEmbed3d`·`SnakeActivation`) und Proteinfaltung (`InvariantPointAttention`·`TriangleAttention`·`TriangleMultiplicativeUpdate`·`fape_loss`).

@card [Tiling · Serving · Verteiltes CP] `flash_attn_port.rs` · `serving_attn.rs` · `synop-dist`
Bindet über `FlashAttnTileConfig` und `ExternalFlashAttnPort` generationsspezifische `br × bc`-Tiles sowie externe Kernel an und verarbeitet ultralange Sequenzen verteilt mit `flash_attn_varlen`, `paged_attention_splitk`, `cascade_merge_lse`, `RingAttentionCp` und `UlyssesAllToAllCp`.
:::

```mermaid
flowchart TD
    subgraph SPI["Gleichrangige SequenceMixer-Schicht (Arc<dyn SequenceMixer>)"]
        SOFT["SoftmaxAttention<br/>UniversalAttention (6 Masken × 5 Positionen × 2 Projektionen)"]:::copper
        LIN["LinearAttention (O(1)-Zustand, 8 Varianten)<br/>Standard · RetNet · GLA · Mamba2SSD · DeltaNet · GDN · GDN2 · KDA"]:::copper
        SSM["StateSpaceModel (O(1)-Zustand)<br/>SsmBlock (ssm_scan CPU/CUDA)"]:::copper
    end

    subgraph DOMAIN["Domänenspezifische Attention- und Generierungsblöcke"]
        SPAT["Vision / Raum (spatial_attn.rs)<br/>SwinWindow · Axial(2D/3D) · MSDeformAttn"]:::teal
        MM["Multimodale Generierung (multimodal_gen.rs)<br/>MMDiT · AudioVisualSync · CausalConv3d · PatchEmbed3d"]:::teal
        BIO["3D-Geometrie / Protein (bio_attn.rs)<br/>IPA (SE(3)-invariant) · TriangleMult · TriangleAttn"]:::teal
    end

    subgraph EXEC["Ausführung · Tiling · Verteilte Parallelisierung (Layer 1 & synop-dist)"]
        L1["sdpa / block_diffusion_attn / linear_attention_recurrence / ssm_scan"]:::teal
        DIST["RingAttentionCp · UlyssesAllToAllCp · cascade_merge_lse"]:::teal
        SERV["flash_attn_varlen · paged_attention_splitk · ExternalFlashAttnPort"]:::teal
    end

    SOFT & LIN & SSM --> L1
    SPAT & MM & BIO --> L1
    L1 --> DIST & SERV
```

---

## 4. Unterschied zu herkömmlichen Ansätzen

:::compare
@col bad Softmax-LLM-Annahme + fragmentierte Domänen-Engines
- Die Materialisierung der `[B, H, S, S]`-Attention-Matrix in `HBM` lässt den Speicherbedarf mit $O(S^2)$ explodieren; der KV-Cache wächst linear mit der Kontextlänge.
- Unterschiedliche Schnittstellen für Softmax-, lineare Attention (`DeltaNet`/`GDN`) und `SSM` (`Mamba`) erzwingen für Hybrid-Architekturen immer neue Inferenz- und Cache-Pfade.
- Vision (`Swin`/`Axial`/`Deformable`), Multimodal (`MMDiT`) und Proteine (`IPA`/`Triangle`) werden in getrennten Attention-Stacks gepflegt.
- Vermischte Meta-`interleaved`- und HF-`split-half`-`RoPE`-Layouts zerstören still die Genauigkeit ohne Fehlermeldung.

@col good SynOP `SequenceMixer`-Integration + kombinierbares 6-Achsen-Design
- Softmax (`UniversalAttention`), `O(1)`-lineare Attention (`LinearAttention`, 8 Varianten) und `SSM` (`SsmBlock`) sind über das gemeinsame `SequenceMixer`-SPI und `HybridSequenceBlock` frei austauschbar und mischbar.
- Der Softmax-Pfad bleibt dank `br × bc`-Tiling und `LSE`-Merging (`cascade_merge_lse`, `RingAttentionCp`) bei $O(S)$ in `HBM`, während lineare Attention und `SSM` lange Kontexte in einem `O(1)`-Zustand halten.
- Vision-, Multimodale- und 3D-Geometrie-Module teilen dieselben Device-residenten Layer-1-Operatoren (`sdpa`/`matmul`/`permute_nd`).
- Die Konverter `rope_interleaved_to_half_f32` / `rope_half_to_interleaved_f32` verhindern `RoPE`-Layout-Verwechslungen.
:::

---

## 5. Ausführungsablauf

:::steps
#### 1. Passenden Sequenz-Mixer oder Domänenblock wählen
Für exakten globalen Zugriff dient `UniversalAttention` (Softmax), für ultralange Sequenzen mit $O(1)$-Speicher `LinearAttention` (`GDN`/`KDA`/`Mamba2Ssd`) oder `SsmBlock`, und für die Kombination beider Welten `HybridSequenceBlock` (z. B. im Verhältnis `3:1` linear:Softmax). Für Vision, Generierung und Proteine werden `SwinWindowAttention`, `AxialAttention`, `MMDiTBlock`, `AudioVisualSyncBlock`, `InvariantPointAttention` oder `TriangleAttention` eingebunden.

#### 2. Positionskodierung und Checkpoint-`RoPE`-Layout angleichen
1D-Sequenzen verwenden `Rope`, Video-/Multimodalmodelle `MultiAxisRope` (`3D M-RoPE`), 2D-Fenster `RelativeBias2D` und distanzbasierte Extrapolation `Alibi`. Meta-`interleaved`-Gewichte werden vor der Übergabe an NeoX-`split-half`-Kernel per `rope_interleaved_to_half_f32` (`synop-translate`) konvertiert.

#### 3. Layer-1-Device-Kernel und Hardware-Tile-Schedule dispatchen
Im Softmax-Pfad wählt `FlashAttnTileConfig::for_profile` anhand von `GpuArchProfile` den Schedule zwischen `Fa4BlackwellTcgen05Tmem` und `SdpaFallback`; lineare Attention und `SSM` gehen direkt auf die CPU-/CUDA-Kernel `linear_attention_recurrence` bzw. `ssm_scan`.

#### 4. Serving-Packing und Multi-GPU-Context-Parallel-Merging
Batches variabler Länge und Prefill laufen über `flash_attn_varlen`, autoregressives Decoding über `paged_attention_splitk` + `cascade_merge_lse`. Übersteigt die Sequenz den Speicher einer einzelnen GPU, verteilt `synop-dist` die Berechnung Device-resident über `RingAttentionCp` (Ring-KV-Rotation + `cascade_merge_lse`) oder `UlyssesAllToAllCp` (`AllToAll`-Transposition Sequenz↔Head).

#### 5. Identischer ABI-Aufruf aus 6 Host-Sprachen
Die Kern-Mixer werden über die C99-ABI (`synop_c_nn.h`) in Rust, Python (PyO3), TypeScript (Node-API), C99/C++20, C#/Unity und Java 23 (Panama FFM) mit identischen `variant`-Strings (`"standard"`, `"retnet"`, `"gla"`, `"mamba2_ssd"`, `"deltanet"`, `"gdn"`, `"gdn2"`, `"kda"`) und opaken Handles aufgerufen.

| Host-Sprache | Softmax (`GQA`/`MLA`) · Linear (`O(1)`, 8 Varianten) · `SSM` | 10 Raum-, Multimodale- und 3D-Geometrie-Attention-Blöcke |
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

## 6. Aktuelle Einschränkungen und Hinweise

- **Module ohne eigenen dedizierten CUDA-Kernel**: `UniversalAttention`, `LinearAttention`, `SsmBlock`, `MMDiTBlock`, `AudioVisualSyncBlock`, `AxialAttention`, `TriangleMultiplicativeUpdate`, `TriangleAttention`, `RingAttentionCp` und `UlyssesAllToAllCp` laufen vollständig im 0-D2H Device-residenten Pfad (CUDA + Multi-Core-CPU). `MultiScaleDeformableAttention` (`MSDeformAttn`), `InvariantPointAttention` (`IPA`) und `ConvTranspose3d` nutzen derzeit den Multi-Core-CPU-Threadpool bzw. Host-Core-Pfad; eigene fused CUDA-Kernel sind noch nicht ausgekoppelt.
- **Verbleibende Module ohne FFI in anderen Host-Sprachen**: Die 10 oben aufgeführten Module sind in allen 6 Host-Sprachen per FFI verfügbar und verifiziert. `MultiScaleDeformableAttention` (`MSDeformAttn`), `ConvTranspose3d`, `PatchEmbed3d`/`Unpatchify3d` und `fape_loss` stehen aktuell nur in Rust (`synop-nn`) bereit.
- **Eigenständiges `rope()` ist auf 1D `split-half` festgelegt**: Für 3D-Rotationen entlang `(t, h, w)` muss statt `synop-compute::ops::rope` der Pfad `PositionEncodingKind::MultiAxisRope` in `UniversalAttention` verwendet werden.

---

:::details Implementierungsspezifikation (Formeln · `LinearAttention`-/ `SSM`-Rekurrenz · `FlashAttnTileConfig`-Matrix)
**1. Online-Softmax-Aktualisierung** ($\mathrm{LSE} = m + \ln \ell$):

$$
m_{\text{new}} = \max(m, \max(S_t)), \qquad
\ell_{\text{new}} = e^{m - m_{\text{new}}}\,\ell + \sum \exp(S_t - m_{\text{new}})
$$

$$
\tilde{O}_{\text{new}} = e^{m - m_{\text{new}}}\,\tilde{O} + \exp(S_t - m_{\text{new}})\,V_t, \qquad
O = \tilde{O} / \ell
$$

**2. Rekurrenzgleichungen für lineare `O(1)`-Attention (`linear_attn.rs`) und `SSM` (`specialized.rs`)**:

- Additiver Zerfall (`RetNet` / `GLA` / `Mamba-2 SSD`):

$$
S_t = \operatorname{diag}(\alpha_t)\, S_{t-1} + \beta_t\, k_t v_t^\top, \qquad o_t = q_t^\top S_t
$$

- Householder-Delta-Regel (`DeltaNet` / `GDN` / `GDN-2` / `KDA`):

$$
S_t = \operatorname{diag}(\alpha_t)\, S_{t-1}\,(I - \beta_t k_t k_t^\top) + \beta_t\, k_t v_t^\top, \qquad o_t = q_t^\top S_t
$$

- Selektives Zustandsraummodell (`SsmBlock` / `ssm_scan`):

$$
h_t = \bar{A}_t \odot h_{t-1} + \bar{B}_t \odot x_t, \qquad y_t = C_t^\top h_t
$$

**3. `RoPE`-Rotation** ($\theta_i = \text{base}^{-2i / D}$):

$$
\begin{pmatrix} x'_a \\ x'_b \end{pmatrix} =
\begin{pmatrix} \cos(p\theta_i) & -\sin(p\theta_i) \\ \sin(p\theta_i) & \cos(p\theta_i) \end{pmatrix}
\begin{pmatrix} x_a \\ x_b \end{pmatrix}
$$

**4. `FlashAttnTileConfig`-Matrix (`flash_attn_port.rs`)**:

| Variante | Tile (`br × bc`) | Warps / Stages | Zentrale Hardwarefunktion | Einstiegssymbol |
| :--- | :--- | :--- | :--- | :--- |
| `Fa4BlackwellTcgen05Tmem` | `128 × 128` | `8` / `4` | `TMA`, `tcgen05` TMEM, FP8/NVFP4 KV | `synop_fa4_blackwell_sm100_fwd` |
| `Fa3HopperWgmmaTma` | `128 × 64` | `8` / `3` | `TMA`, Hopper `wgmma`, FP8 KV | `synop_fa3_hopper_async_fwd` |
| `Fa2Sm120BlockScaled` | `64 × 64` | `4` / `2` | `TMA`, Block-Scaled MMA, FP8/NVFP4 KV | `synop_fa2_sm120_blockscaled_fwd` |
| `Fa2WarpMma` | `64 × 64` (SM80) / `64 × 32` | `4` / `2` | `cp.async`, Warp MMA, optionales FP8 KV | `synop_fa2_warp_mma_smem_fwd` |
| `Fa1Tiled` | `32 × 32` | `4` / `1` | Shared-Memory-Tiling | `synop_fa1_tiled_smem_fwd` |
| `SdpaFallback` | `16 × 16` | `1` / `1` | Allgemeiner Fallback | `synop_fa1_tiled_smem_fwd` |
:::
