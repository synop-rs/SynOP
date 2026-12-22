# Sequenz-Mixing- und Attention-Architekturen

:::tldr
- **Ziel** | Softmax/FlashAttention (`UniversalAttention`), $O(1)$-State Linear Attention (`LinearAttention`: `StandardLinear`/`RetNet`/`GLA`/`Mamba2Ssd`/`DeltaNet`/`GDN`/`GDN-2`/`KDA`), State-Space-Modelle (`SsmBlock`) sowie Vision-/Multimodal-/3D-Attention (`Swin`/`Axial`/`MSDeformAttn`/`MMDiT`/`AudioVisualSync`/`IPA`/`Triangle`) unter dem einheitlichen `SequenceMixer`-SPI zusammenführen.
- **Pipeline** | `SequenceMixer` (`UniversalAttention` · `LinearAttention` · `SsmBlock` · `HybridSequenceBlock`) -> `rope`/`MultiAxisRope`/`RelativeBias2D` -> `FlashAttnTileConfig` / `linear_attention_recurrence` / `ssm_scan` / `RingAttentionCp` / `UlyssesAllToAllCp`
- **Garantie** | $O(S)$ HBM-Speicher für Softmax durch Online-Softmax-Tiling, $O(1)$-Rekurrenzzustand für Linear Attention & SSM, geräteresidente 0-D2H-Ausführung auf den Kernpfaden und null stille RoPE-Layout-Abweichungen.
:::

---

## 1. Drei Säulen moderner Transformer-Attention

Standard-Attention materialisiert die vollständige $S \times S$-Score-Matrix im langsamen High-Bandwidth Memory (HBM). Bei langen Sequenzen dominiert der Speicherverkehr — nicht die Gleitkommarechnung — die Laufzeit.

SynOP kombiniert drei Techniken, um Speicherbandbreite zu senken und Gewichte portabel zu halten: **FlashAttention Online-Softmax-Tiling**, **Grouped-Query Attention (GQA/MQA)** und **Rotary Positional Embeddings (RoPE)**.

:::cards
@card [TILING] FlashAttention (`flash_attn_port.rs`)
Kachelt $Q$ nach `br` und $K,V$ nach `bc` im schnellen SRAM/Shared Memory, sodass die $S \times S$-Matrix nie den HBM erreicht. Wählt generationsspezifische Zeitpläne über `FlashAttnTileConfig` (`Fa1Tiled`, `Fa2WarpMma`, `Fa2Sm120BlockScaled`, `Fa3HopperWgmmaTma`, `Fa4BlackwellTcgen05Tmem`).

@card [SERVING] GQA & PagedAttention (`serving_attn.rs`)
Teilt weniger KV-Heads ($H_{kv}$) über mehrere Query-Heads ($H_q$ mit `h_q % h_kv == 0`). `paged_attention_splitk` ergänzt Split-K-FlashDecoding mit exakter FP32-Online-Softmax- und Log-Sum-Exp-(LSE)-Reduktion über nicht zusammenhängende KV-Seiten.

@card [RAGGED] Varlen & Cascade (`serving_attn.rs`)
`flash_attn_varlen` packt Sequenzen variabler Länge ohne Padding über `cu_seqlens_q`/`cu_seqlens_k`. `cascade_merge_lse` führt geteilte Präfix- und Suffix-Blöcke über zweistufige LSE-Mathematik exakt zusammen.

@card [POSITION] RoPE & Layout-Übersetzung
`synop-compute::ops::rope` berechnet NeoX-Split-Half-Rotationen auf `[B, H, S, D]` (`D` gerade). `synop-translate` stellt `rope_interleaved_to_half_f32` und `rope_half_to_interleaved_f32` bereit, um Meta-Checkpoints sauber zu permutieren.
:::

```mermaid
flowchart TD
    subgraph IN["Attention-Eingaben"]
        QKV["Q [B, H_q, S, D], K/V [B, H_kv, S, D]<br/>GQA-Gruppe g = H_q / H_kv"]:::copper
        PERM["Gewichtslader (synop-translate)<br/>rope_interleaved_to_half_f32()"]:::copper
    end

    subgraph ATTN["synop-compute Attention-Pfad"]
        ROPE["rope() — NeoX Split-Half<br/>theta, pos_offset, [B, H, S, D]"]:::teal
        TILE["FlashAttnTileConfig::for_profile()<br/>BR x BC SRAM-Kacheln + Online-Softmax"]:::teal
        PAGED["paged_attention_splitk()<br/>F32 / INT8 / FP8_E4M3FN KV-Seiten"]:::teal
    end

    subgraph OUT["Exakte Ausgabe &amp; Reduktion"]
        LSE["Pro Kachel (m, l, O) &amp; LSE-Merge<br/>O = sum(alpha_i * O_i)"]
    end

    PERM --> ROPE
    QKV --> ROPE
    ROPE --> TILE --> LSE
    ROPE --> PAGED --> LSE
```

---

## 2. FlashAttention: Online-Softmax-Tiling

Naive skalierte Dot-Product-Attention benötigt zwei Durchläufe über die Score-Zeile: einen für das Zeilenmaximum $m$ und einen zum Normieren von $\exp(s_j - m)$. FlashAttention verschmilzt beide zu einem einzigen Streaming-Durchlauf über Key-/Value-Kacheln $(K_t, V_t)$.

Für jede Kachel mit skalierten Logits $S_t = Q_i K_t^\top / \sqrt{d}$ führt der Kernel ein laufendes Maximum $m$, den Normierungsfaktor $\ell$ und den unnormierten Ausgabe-Akkumulator $\tilde{O}$ mit:

$$
m_{\text{new}} = \max(m, \max(S_t)), \qquad
\ell_{\text{new}} = e^{m - m_{\text{new}}}\,\ell + \sum \exp(S_t - m_{\text{new}})
$$

$$
\tilde{O}_{\text{new}} = e^{m - m_{\text{new}}}\,\tilde{O} + \exp(S_t - m_{\text{new}})\,V_t, \qquad
O = \tilde{O} / \ell
$$

Das Speichern des Skalars $\mathrm{LSE} = m + \ln \ell$ pro Zeile macht Attention über Partitionen hinweg assoziativ. Genau dieselbe Invariante trägt `paged_attention_splitk` und `cascade_merge_lse` in `serving_attn.rs`.

:::compare
@col bad Naive materialisierte Attention + MHA
- Schreibt die vollständige `[B, H, S, S]`-Attention-Matrix in den HBM und verbraucht $O(S^2)$ Speicher.
- Dupliziert volle KV-Caches für jeden Query-Head ($H_{kv} = H_q$) und erschöpft VRAM beim Decode.
- Polstert gemischte Prompt-Längen auf die längste Sequenz im Batch auf und verschwendet FLOPs.
- Vermischt verschachteltes Meta-RoPE und HF-Split-Half-RoPE stillschweigend, was Logits ohne Absturz unbrauchbar macht.

@col good FlashAttention + GQA + exaktes RoPE in SynOP
- Streamt `br x bc`-Kacheln mit Online-Softmax durch SRAM und hält den HBM-Bedarf bei $O(S)$.
- Erzwingt `h_q % h_kv == 0` für GQA/MQA-KV-Sharing und senkt den KV-Cache-Verkehr um den Faktor $H_q / H_{kv}$.
- Packt unregelmäßige Batches über `cu_seqlens_q`/`cu_seqlens_k` und unterstützt direktes Dequantisieren von `Int8PerToken` / `Fp8E4M3PerToken`.
- Explizite Konverter `rope_interleaved_to_half_f32` / `rope_half_to_interleaved_f32` garantieren Layout-Parität.
:::

---

## 3. Grouped-Query Attention (GQA/MQA) und RoPE-Layouts

**Grouped-Query Attention** bildet jeden KV-Head $h_{kv}$ auf eine zusammenhängende Gruppe aus $g = H_q / H_{kv}$ Query-Heads ab. Mit $g = 1$ ergibt sich Multi-Head Attention (MHA); mit $H_{kv} = 1$ Multi-Query Attention (MQA).

**Rotary Positional Embeddings (RoPE)** drehen Koordinatenpaare in jedem Head-Vektor um positionsabhängige Winkel, sodass Skalarprodukte den relativen Abstand $p - q$ codieren:

$$
\theta_i = \text{base}^{-2i / D}, \qquad
\begin{pmatrix} x'_a \\ x'_b \end{pmatrix} =
\begin{pmatrix} \cos(p\theta_i) & -\sin(p\theta_i) \\ \sin(p\theta_i) & \cos(p\theta_i) \end{pmatrix}
\begin{pmatrix} x_a \\ x_b \end{pmatrix}
$$

Die Paarindizes $(a, b)$ unterscheiden sich zwischen Frameworks — das Laden von Gewichten unter der falschen Konvention zerstört die Genauigkeit lautlos:
- **Meta verschachtelt (interleaved)**: paart benachbarte Elemente $(2i,\; 2i+1)$, also $(\mathrm{re}_0, \mathrm{im}_0, \mathrm{re}_1, \mathrm{im}_1, \dots)$.
- **HuggingFace / NeoX Split-Half**: paart $(i,\; i + D/2)$; das ist das native Layout von `synop-compute::ops::rope`.

:::steps
#### 1. Hardwareoptimierte Attention-Generation wählen
`FlashAttnTileConfig::for_profile` prüft `GpuArchProfile` und wählt `Fa4BlackwellTcgen05Tmem` (SM100), `Fa3HopperWgmmaTma` (SM90), `Fa2Sm120BlockScaled` (SM120), `Fa2WarpMma` (SM80+) oder `Fa1Tiled` / `SdpaFallback`.

#### 2. RoPE-Q/K-Gewichte beim Laden prüfen oder permutieren
Checkpoints im verschachtelten Meta-Format durchlaufen `rope_interleaved_to_half_f32` (verfügbar in `synop-translate`, `synop-ffi` und `synop-node`), bevor sie an NeoX-Split-Half-`rope()` übergeben werden.

#### 3. Query-Heads auf geteilte KV-Seiten abbilden
Im Decode liest `paged_attention_splitk` komprimierte physische KV-Blöcke über `block_tables` und `context_lens` und erzwingt `1 <= head_dim <= 256` sowie `h_q % h_kv == 0`.

#### 4. Splits oder geteilte Präfixe mit exaktem LSE zusammenführen
Bei `num_splits > 1` oder gemeinsamem Präfix-Cache kombiniert die Online-LSE-Reduktion Teilausgaben ohne jeden Approximationsfehler.
:::

---

## 4. Kachel-Zeitplan und Serving-Referenz

:::details Generationsmatrix von `FlashAttnTileConfig` (`flash_attn_port.rs`)
| Variante | Kachel (`br x bc`) | Warps / Stufen | Zentrale Hardware-Merkmale | Einsprungsymbol |
| :--- | :--- | :--- | :--- | :--- |
| `Fa4BlackwellTcgen05Tmem` | `128 x 128` | `8` / `4` | `TMA`, `tcgen05` TMEM, FP8/NVFP4 KV | `synop_fa4_blackwell_sm100_fwd` |
| `Fa3HopperWgmmaTma` | `128 x 64` | `8` / `3` | `TMA`, Hopper `wgmma`, FP8 KV | `synop_fa3_hopper_async_fwd` |
| `Fa2Sm120BlockScaled` | `64 x 64` | `4` / `2` | `TMA`, blockskalierte MMA, FP8/NVFP4 KV | `synop_fa2_sm120_blockscaled_fwd` |
| `Fa2WarpMma` | `64 x 64` (SM80) / `64 x 32` | `4` / `2` | `cp.async`, Warp-MMA, optionales FP8 KV | `synop_fa2_warp_mma_smem_fwd` |
| `Fa1Tiled` | `32 x 32` | `4` / `1` | Shared-Memory-Tiling | `synop_fa1_tiled_smem_fwd` |
| `SdpaFallback` | `16 x 16` | `1` / `1` | Universeller Fallback | `synop_fa1_tiled_smem_fwd` |
:::
