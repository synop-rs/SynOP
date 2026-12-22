# Arquitecturas de mezcla secuencial y atención

:::tldr
- **Objetivo** | Unificar Softmax/FlashAttention (`UniversalAttention`), atención lineal con estado $O(1)$ (`LinearAttention`: `StandardLinear`/`RetNet`/`GLA`/`Mamba2Ssd`/`DeltaNet`/`GDN`/`GDN-2`/`KDA`), modelos de espacio de estados (`SsmBlock`) y atención visual/multimodal/3D (`Swin`/`Axial`/`MSDeformAttn`/`MMDiT`/`AudioVisualSync`/`IPA`/`Triangle`) bajo la SPI `SequenceMixer`.
- **Pipeline** | `SequenceMixer` (`UniversalAttention` · `LinearAttention` · `SsmBlock` · `HybridSequenceBlock`) -> `rope`/`MultiAxisRope`/`RelativeBias2D` -> `FlashAttnTileConfig` / `linear_attention_recurrence` / `ssm_scan` / `RingAttentionCp` / `UlyssesAllToAllCp`
- **Garantía** | Memoria HBM $O(S)$ para Softmax mediante mosaicos en línea, estado recurrente $O(1)$ para atención lineal y SSM, ejecución residente en dispositivo sin D2H en las rutas principales y cero desajustes silenciosos de RoPE.
:::

---

## 1. Tres pilares de la atención moderna en Transformers

La atención estándar materializa la matriz completa de puntuaciones $S \times S$ en la memoria lenta de alto ancho de banda (HBM). En secuencias largas, el tráfico de memoria —y no la aritmética en coma flotante— domina el tiempo de ejecución.

SynOP combina tres técnicas para reducir el ancho de banda de memoria y mantener la portabilidad de los pesos: **mosaico con softmax en línea de FlashAttention**, **Grouped-Query Attention (GQA/MQA)** y **Rotary Positional Embeddings (RoPE)**.

:::cards
@card [TILING] FlashAttention (`flash_attn_port.rs`)
Divide $Q$ por `br` y $K,V$ por `bc` dentro de SRAM/memoria compartida rápida para que la matriz $S \times S$ nunca toque la HBM. Selecciona planificaciones específicas por generación mediante `FlashAttnTileConfig` (`Fa1Tiled`, `Fa2WarpMma`, `Fa2Sm120BlockScaled`, `Fa3HopperWgmmaTma`, `Fa4BlackwellTcgen05Tmem`).

@card [SERVING] GQA & PagedAttention (`serving_attn.rs`)
Comparte menos cabezas KV ($H_{kv}$) entre múltiples cabezas de consulta ($H_q$ con `h_q % h_kv == 0`). `paged_attention_splitk` añade Split-K FlashDecoding con softmax en línea FP32 exacta y reducción *log-sum-exp* (LSE) sobre páginas KV no contiguas.

@card [RAGGED] Varlen & Cascade (`serving_attn.rs`)
`flash_attn_varlen` empaqueta secuencias de longitud variable sin relleno usando `cu_seqlens_q`/`cu_seqlens_k`. `cascade_merge_lse` fusiona bloques de prefijo compartido y sufijo de manera exacta mediante matemática LSE de dos etapas.

@card [POSITION] RoPE y traducción de disposición
`synop-compute::ops::rope` calcula rotaciones NeoX *half-split* sobre `[B, H, S, D]` (`D` par). `synop-translate` ofrece `rope_interleaved_to_half_f32` y `rope_half_to_interleaved_f32` para permutar limpiamente checkpoints de Meta.
:::

```mermaid
flowchart TD
    subgraph IN["Entradas de atención"]
        QKV["Q [B, H_q, S, D], K/V [B, H_kv, S, D]<br/>Grupo GQA g = H_q / H_kv"]:::copper
        PERM["Cargador de pesos (synop-translate)<br/>rope_interleaved_to_half_f32()"]:::copper
    end

    subgraph ATTN["Ruta de atención synop-compute"]
        ROPE["rope() — NeoX Split-Half<br/>theta, pos_offset, [B, H, S, D]"]:::teal
        TILE["FlashAttnTileConfig::for_profile()<br/>Mosaicos SRAM BR x BC + softmax en línea"]:::teal
        PAGED["paged_attention_splitk()<br/>Páginas KV F32 / INT8 / FP8_E4M3FN"]:::teal
    end

    subgraph OUT["Salida exacta y reducción"]
        LSE["Por mosaico (m, l, O) y fusión LSE<br/>O = sum(alpha_i * O_i)"]
    end

    PERM --> ROPE
    QKV --> ROPE
    ROPE --> TILE --> LSE
    ROPE --> PAGED --> LSE
```

---

## 2. FlashAttention: mosaico con softmax en línea

La atención de producto escalar escalado ingenua requiere dos pasadas sobre la fila de puntuaciones: una para hallar el máximo de la fila $m$ y otra para normalizar $\exp(s_j - m)$. FlashAttention fusiona ambas en una sola pasada continua sobre mosaicos de clave/valor $(K_t, V_t)$.

Para cada mosaico con logits escalados $S_t = Q_i K_t^\top / \sqrt{d}$, el kernel mantiene un máximo acumulado $m$, un normalizador $\ell$ y un acumulador de salida sin normalizar $\tilde{O}$:

$$
m_{\text{new}} = \max(m, \max(S_t)), \qquad
\ell_{\text{new}} = e^{m - m_{\text{new}}}\,\ell + \sum \exp(S_t - m_{\text{new}})
$$

$$
\tilde{O}_{\text{new}} = e^{m - m_{\text{new}}}\,\tilde{O} + \exp(S_t - m_{\text{new}})\,V_t, \qquad
O = \tilde{O} / \ell
$$

Almacenar el escalar $\mathrm{LSE} = m + \ln \ell$ por fila hace que la atención sea asociativa entre particiones. Esa misma invariante exacta impulsa `paged_attention_splitk` y `cascade_merge_lse` en `serving_attn.rs`.

:::compare
@col bad Atención ingenua materializada + MHA
- Escribe la matriz completa de atención `[B, H, S, S]` en HBM, consumiendo memoria $O(S^2)$.
- Duplica cachés KV completas para cada cabeza de consulta ($H_{kv} = H_q$), agotando la VRAM durante la decodificación.
- Rellena prompts de longitudes mixtas hasta la secuencia más larga del lote, desperdiciando FLOPs.
- Mezcla silenciosamente RoPE intercalado de Meta y *split-half* de HF, alterando los logits sin fallar.

@col good FlashAttention + GQA + RoPE exacto en SynOP
- Transmite mosaicos `br x bc` a través de SRAM con softmax en línea, manteniendo el consumo de HBM en $O(S)$.
- Impone `h_q % h_kv == 0` para compartir KV en GQA/MQA, reduciendo el tráfico de caché KV en $H_q / H_{kv}\times$.
- Empaqueta lotes irregulares mediante `cu_seqlens_q`/`cu_seqlens_k` y soporta descuantización KV `Int8PerToken` / `Fp8E4M3PerToken` al vuelo.
- Los convertidores explícitos `rope_interleaved_to_half_f32` / `rope_half_to_interleaved_f32` garantizan paridad de disposición.
:::

---

## 3. Grouped-Query Attention (GQA/MQA) y disposiciones de RoPE

**Grouped-Query Attention** asigna cada cabeza KV $h_{kv}$ a un grupo contiguo de $g = H_q / H_{kv}$ cabezas de consulta. Fijar $g = 1$ recupera Multi-Head Attention (MHA); fijar $H_{kv} = 1$ recupera Multi-Query Attention (MQA).

**Rotary Positional Embeddings (RoPE)** rotan pares de coordenadas en cada vector de cabeza según ángulos dependientes de la posición para que los productos escalares codifiquen la distancia relativa $p - q$:

$$
\theta_i = \text{base}^{-2i / D}, \qquad
\begin{pmatrix} x'_a \\ x'_b \end{pmatrix} =
\begin{pmatrix} \cos(p\theta_i) & -\sin(p\theta_i) \\ \sin(p\theta_i) & \cos(p\theta_i) \end{pmatrix}
\begin{pmatrix} x_a \\ x_b \end{pmatrix}
$$

Los índices de par $(a, b)$ difieren entre frameworks; cargar pesos bajo la convención equivocada destruye la precisión en silencio:
- **Intercalado de Meta**: empareja elementos adyacentes $(2i,\; 2i+1)$, es decir, $(\mathrm{re}_0, \mathrm{im}_0, \mathrm{re}_1, \mathrm{im}_1, \dots)$.
- **HuggingFace / NeoX *split-half***: empareja $(i,\; i + D/2)$, que es la disposición nativa de `synop-compute::ops::rope`.

:::steps
#### 1. Elegir la generación de atención ajustada al hardware
`FlashAttnTileConfig::for_profile` inspecciona `GpuArchProfile` y despacha `Fa4BlackwellTcgen05Tmem` (SM100), `Fa3HopperWgmmaTma` (SM90), `Fa2Sm120BlockScaled` (SM120), `Fa2WarpMma` (SM80+) o `Fa1Tiled` / `SdpaFallback`.

#### 2. Verificar o permutar pesos Q/K de RoPE al cargar
Los checkpoints exportados en orden intercalado de Meta ejecutan `rope_interleaved_to_half_f32` (disponible en `synop-translate`, `synop-ffi` y `synop-node`) antes de entrar en `rope()` NeoX *split-half*.

#### 3. Mapear cabezas de consulta sobre páginas KV compartidas
Durante la decodificación, `paged_attention_splitk` lee bloques KV físicos comprimidos mediante `block_tables` y `context_lens`, imponiendo `1 <= head_dim <= 256` y `h_q % h_kv == 0`.

#### 4. Fusionar divisiones o prefijos compartidos con LSE exacto
Cuando `num_splits > 1` o un prompt comparte una caché de prefijos, la reducción LSE en línea combina salidas parciales con cero error de aproximación.
:::

---

## 4. Referencia de planificaciones de mosaico y servicio

:::details Matriz de generaciones `FlashAttnTileConfig` (`flash_attn_port.rs`)
| Variante | Mosaico (`br x bc`) | Warps / Etapas | Características clave de hardware | Símbolo de entrada |
| :--- | :--- | :--- | :--- | :--- |
| `Fa4BlackwellTcgen05Tmem` | `128 x 128` | `8` / `4` | `TMA`, `tcgen05` TMEM, FP8/NVFP4 KV | `synop_fa4_blackwell_sm100_fwd` |
| `Fa3HopperWgmmaTma` | `128 x 64` | `8` / `3` | `TMA`, Hopper `wgmma`, FP8 KV | `synop_fa3_hopper_async_fwd` |
| `Fa2Sm120BlockScaled` | `64 x 64` | `4` / `2` | `TMA`, MMA escalado por bloque, FP8/NVFP4 KV | `synop_fa2_sm120_blockscaled_fwd` |
| `Fa2WarpMma` | `64 x 64` (SM80) / `64 x 32` | `4` / `2` | `cp.async`, warp MMA, FP8 KV opcional | `synop_fa2_warp_mma_smem_fwd` |
| `Fa1Tiled` | `32 x 32` | `4` / `1` | Mosaico en memoria compartida | `synop_fa1_tiled_smem_fwd` |
| `SdpaFallback` | `16 x 16` | `1` / `1` | Respaldo universal | `synop_fa1_tiled_smem_fwd` |
:::
