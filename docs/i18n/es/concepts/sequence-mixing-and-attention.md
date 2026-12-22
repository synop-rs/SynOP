# Mezcla de secuencias y arquitecturas de atención

:::tldr
- **Problema que resuelve** | El cuello de botella de memoria `HBM` y caché KV de la atención Softmax `S × S`, el desajuste de disposición de `RoPE` y la rigidez de fijar el mezclador de secuencias únicamente a la atención Softmax autorregresiva de LLM.
- **Diseño unificado** | Bajo el **SPI `SequenceMixer`**, SynOP integra como pares equivalentes la **atención Softmax (`UniversalAttention`), la atención lineal de estado `O(1)` (`LinearAttention`, 8 variantes) y los modelos de espacio de estados (`SsmBlock`)**, y los extiende con bloques componibles de **visión, multimodal y geometría 3D (`spatial_attn.rs` · `multimodal_gen.rs` · `bio_attn.rs`)**.
- **Ejecución y lenguajes** | La ruta Softmax reduce `HBM` de $O(S^2) \to O(S)$ mediante Softmax en línea por mosaicos (*tiling*) y ahorra KV con `GQA`/`MLA`; las rutas lineales y `SSM` fijan la memoria de estado de inferencia en $O(1)$. Tanto los mezcladores centrales (`UniversalAttention` · `LinearAttention` · `HybridSequenceBlock` · `SsmBlock`) como los 10 bloques de dominio y generación multimodal (`SwinWindowAttention` · `AxialAttention` · `MMDiTBlock` · `AudioVisualSyncBlock` · `CausalConv3d` · `ConvTranspose1d` · `SnakeActivation` · `TriangleAttention` · `TriangleMultiplicativeUpdate` · `InvariantPointAttention`) se ejecutan con la misma ABI en **6 lenguajes de desarrollo (Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23/Kotlin)**.
:::

---

## 1. Términos clave que conviene conocer

- **Mezclador de secuencias (*Sequence Mixer*)**: nombre genérico para la capa que intercambia información entre tokens, parches, fotogramas o átomos. Abarca no solo la atención Softmax tradicional, sino también la **atención lineal**, los **modelos de espacio de estados (`SSM`)** y la **atención espacial o geométrica**.
- **`HBM` vs. `SRAM` y Softmax en línea (`LSE`)**: la brecha de velocidad entre la gran memoria externa de la GPU (**`HBM`**, decenas de GB, relativamente lenta) y la memoria ultrarrápida interna del chip (**`SRAM`**, decenas a cientos de KB, órdenes de magnitud más rápida) es el principal cuello de botella de Softmax. Evitar escribir toda la matriz de puntuaciones en `HBM` cargando mosaicos `br × bc` en `SRAM` mientras se corrigen el máximo `m` y la suma `l` se llama **Softmax en línea (`FlashAttention`)**; conservar el resumen por fila **`LSE = m + ln(l)`** permite combinar resultados divididos, en anillo o por prefijos sin pérdida de exactitud.
- **`MHA` / `GQA` / `MQA` / `MLA`**:
  - **`MHA` / `GQA` / `MQA`**: esquemas de proyección donde las cabezas `Q` comparten cabezas `K/V` en relación 1:1 (`MHA`), por grupos (`GQA`, $g = H_q / H_{kv}$) o en una sola cabeza compartida (`MQA`).
  - **`MLA` (Multi-Head Latent Attention)**: como en `DeepSeek-V2/V3/R1`, comprime y reconstruye `Q` y `KV` en un espacio latente de bajo rango para reducir drásticamente la caché KV.
- **Atención lineal y regla delta (`DeltaNet` / `GDN` / `KDA` / `Mamba-2 SSD`)**: mezcladores que eliminan Softmax y actualizan recurrentemente un estado matricial de tamaño fijo $S_t \in \mathbb{R}^{D_k \times D_v}$, logrando **complejidad temporal $O(T)$ y memoria de inferencia $O(1)$**. Se dividen en formas aditivas (`StandardLinear` · `RetNet` · `GLA` · `Mamba-2 SSD`) y **regla delta de Householder**, que borra y sobrescribe recuerdos previos (`DeltaNet` · `GDN` · `GDN-2` · `KDA`).
- **Modelo de espacio de estados (`SSM`, State Space Model)**: familia derivada de teoría de control ($h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t$, $y_t = C_t h_t$) que comprime secuencias largas en un vector de estado de tamaño fijo en tiempo lineal (`Mamba` / `Mamba-2`).
- **`RoPE` / `M-RoPE` / `ALiBi` / `RelativeBias2D`**:
  - **`RoPE`**: rota pares de elementos de cada cabeza según la posición. **`interleaved` de Meta** empareja `(2i, 2i+1)`, mientras que **`split-half` de HF/NeoX** empareja `(i, i + D/2)`.
  - **`M-RoPE` (`MultiAxisRope`)**: reparte `head_dim` entre tres ejes `(t, h, w)` para rotar coordenadas de vídeo y multimodalidad.
  - **`ALiBi`** suma un sesgo lineal negativo proporcional a la distancia y **`RelativeBias2D`** suma una tabla entrenable indexada por coordenadas relativas `(Δy, Δx)` dentro de ventanas 2D.
- **Atención especializada por dominio (visión · generación multimodal · geometría 3D)**:
  - **Swin Window / Axial / Deformable (`MSDeformAttn`)**: reduce el coste $O((HW)^2)$ en rejillas 2D/3D dividiendo en ventanas locales (`W-MSA`/`SW-MSA`), factorizando por ejes (fila/columna/tiempo) o muestreando coordenadas multiescala entrenables.
  - **`MMDiT` y sincronización audio-vídeo**: los flujos de imagen/vídeo/audio y el flujo de condición mantienen modulaciones `AdaLN-Zero`, proyecciones `QKV` y `QK-RMSNorm` independientes, pero concatenan sus secuencias para atención bidireccional conjunta (`SD3`/`Flux`/`Veo`).
  - **`IPA` (Invariant Point Attention) y atención triangular**: en plegamiento de proteínas (`AlphaFold2/3` · `RFdiffusion`), combinan distancias de puntos 3D sobre marcos rígidos $T_i = (R_i, t_i)$ y consistencia triangular 2D de pares para lograr atención **`SE(3)`-invariante**.

---

## 2. Espacio de diseño generalizado: 6 ejes ortogonales

La combinación `Causal + GQA + RoPE 1D + FlashAttention` propia de LLM es solo **un punto** dentro del espacio de diseño de mezcla de secuencias. Para unificar lenguaje e híbridos de contexto largo (`Qwen3-Next`/`Kimi-Linear`/`Jamba`), visión (`Swin`/`ViT`/`Deformable DETR`), generación multimodal (`SD3`/`Flux`/`Sora`/`Veo`/`Conformer`) y proteínas (`AlphaFold2/3`), SynOP separa el diseño en **6 ejes ortogonales**:

| Eje de diseño | Técnicas representativas | Implementación y ruta en SynOP |
| :--- | :--- | :--- |
| **1. Familia de mezclador (`SequenceMixer` SPI)** | **Softmax Attention**, **Linear Attention (8)**, **SSM (`Mamba`)**, **pilas híbridas** | **Completado (0 D2H)** — `UniversalAttention`, `LinearAttention` (`StandardLinear`/`RetNet`/`GLA`/`Mamba2Ssd`/`DeltaNet`/`GDN`/`GDN-2`/`KDA`), `SsmBlock` (`ssm_scan`), `HybridSequenceBlock` (`linear_attn.rs` · `specialized.rs`) |
| **2. Topología / máscara** | Causal, Bidirectional, Sliding-Window, Cross-Attention, Block-Diffusion, Hybrid Prefix | **Completado (0 D2H)** — `6` variantes de `AttentionMaskMode` (`universal_attn.rs`, residentes en dispositivo: `sdpa`/`block_diffusion_attn_fwd`/`general_sdpa`) |
| **3. Codificación posicional** | None, 1D RoPE, **3D M-RoPE**, **ALiBi**, **sesgo relativo 2D** | **Completado (0 D2H)** — `5` variantes de `PositionEncodingKind` (`universal_attn.rs`, todo residente en dispositivo incluyendo `apply_multiaxis_rope` y `RelativeBias2D`) |
| **4. Proyección y compresión de estado** | MHA, GQA, MQA, **MLA** (KV latente de bajo rango), **estado recurrente $O(1)$** | **Completado (0 D2H)** — `StandardGqa`, `MultiHeadLatent` + `absorbed_mla_paged_attention`, `init_state → final_state` de `LinearAttention` / `SsmBlock` |
| **5. Visión · multimodal · geometría 3D** | **Swin**, **Axial (2D/3D)**, **MSDeformAttn**, **MMDiT**, **Audio-Visual Sync**, **AlphaFold `IPA` / Triangle** | **Completado** — `spatial_attn.rs`, `multimodal_gen.rs`, `bio_attn.rs` (`Axial`·`MMDiT`·`AVSync`·`TriangleMult`·`TriangleAttn`·`Conformer`·`Swin` en 0 D2H; `IPA` y `ConvTranspose3d` paralelizados en pool de hilos multinúcleo) |
| **6. Mosaicos hardware · ejecución distribuida** | Mosaicos `FlashAttention`, `Varlen`, `PagedAttention`, `Cascade LSE`, **Ring / Ulysses CP** | **Completado (0 D2H)** — `FlashAttnTileConfig`, `flash_attn_varlen`, `paged_attention_splitk`, `cascade_merge_lse`, `ExternalFlashAttnPort`, `RingAttentionCp` · `UlyssesAllToAllCp` (`synop-dist/src/parallel.rs`) |

---

## 3. Arquitectura principal

:::cards
@card [SPI de primera clase] `SequenceMixer` · `HybridSequenceBlock` (`linear_attn.rs`)
Abstrae `SoftmaxAttention` (`UniversalAttention`), `LinearAttention` (8 variantes + kernel Capa 1 `linear_attention_recurrence` en CPU/CUDA) y `StateSpaceModel` (`SsmBlock` + kernel `ssm_scan` en CPU/CUDA) bajo un único `Arc<dyn SequenceMixer>`, permitiendo componer backbones híbridos como `3:1 GDN:GQA`, `3:1 KDA:MLA` o `Jamba` sin modificar el código.

@card [Atención Softmax universal] `UniversalAttention` (`universal_attn.rs`)
Ejecuta `6` `AttentionMaskMode` × `5` `PositionEncodingKind` × `2` `AttentionProjectionKind` en **ruta residente en dispositivo 0 D2H**, integrando QK-RMSNorm, *soft-capping* de logits y tabla `RelativeBias2D`.

@card [Multimodal · espacial · geometría 3D] `spatial_attn.rs` · `multimodal_gen.rs` · `bio_attn.rs`
Incluye visión (`SwinWindowAttention` · `AxialAttention` · `MSDeformAttn`), generación de imagen/vídeo/audio (`MMDiTBlock` · `AudioVisualSyncBlock` · `CausalConv3d` · `ConvTranspose1d/3d` · `PatchEmbed3d` · `SnakeActivation`) y plegamiento de proteínas (`InvariantPointAttention` · `TriangleAttention` · `TriangleMultiplicativeUpdate` · `fape_loss`).

@card [Mosaicos · serving · CP distribuido] `flash_attn_port.rs` · `serving_attn.rs` · `synop-dist`
Conecta mosaicos `br × bc` por generación y kernels externos mediante `FlashAttnTileConfig` · `ExternalFlashAttnPort`, y escala secuencias ultralargas con `flash_attn_varlen`, `paged_attention_splitk`, `cascade_merge_lse` y `RingAttentionCp` · `UlyssesAllToAllCp` residentes en dispositivo.
:::

```mermaid
flowchart TD
    subgraph SPI["Capa homogénea SequenceMixer (Arc<dyn SequenceMixer>)"]
        SOFT["SoftmaxAttention<br/>UniversalAttention (6 máscaras × 5 pos × 2 proy)"]:::copper
        LIN["LinearAttention (estado O(1), 8 variantes)<br/>Standard · RetNet · GLA · Mamba2SSD · DeltaNet · GDN · GDN2 · KDA"]:::copper
        SSM["StateSpaceModel (estado O(1))<br/>SsmBlock (ssm_scan CPU/CUDA)"]:::copper
    end

    subgraph DOMAIN["Atención especializada · bloques generativos"]
        SPAT["Visión y espacio (spatial_attn.rs)<br/>SwinWindow · Axial(2D/3D) · MSDeformAttn"]:::teal
        MM["Generación multimodal (multimodal_gen.rs)<br/>MMDiT · AudioVisualSync · CausalConv3d · PatchEmbed3d"]:::teal
        BIO["Geometría 3D y proteínas (bio_attn.rs)<br/>IPA (SE(3) invariante) · TriangleMult · TriangleAttn"]:::teal
    end

    subgraph EXEC["Ejecución · mosaicos · paralelismo distribuido (Capa 1 y synop-dist)"]
        L1["sdpa / block_diffusion_attn / linear_attention_recurrence / ssm_scan"]:::teal
        DIST["RingAttentionCp · UlyssesAllToAllCp · cascade_merge_lse"]:::teal
        SERV["flash_attn_varlen · paged_attention_splitk · ExternalFlashAttnPort"]:::teal
    end

    SOFT & LIN & SSM --> L1
    SPAT & MM & BIO --> L1
    L1 --> DIST & SERV
```

---

## 4. Diferencia frente al enfoque tradicional

:::compare
@col bad Supuesto único Softmax LLM + fragmentación por dominio
- Materializa la matriz `[B, H, S, S]` en `HBM`, disparando la memoria a $O(S^2)$ y haciendo crecer linealmente la caché KV.
- Las interfaces dispares entre Softmax, atención lineal (`DeltaNet`/`GDN`) y `SSM` (`Mamba`) obligan a reescribir inferencia y caché en cada modelo híbrido.
- Visión (`Swin`/`Axial`/`Deformable`), multimodalidad (`MMDiT`) y proteínas (`IPA`/`Triangle`) mantienen pilas de atención separadas.
- Mezclar `RoPE` `interleaved` de Meta y `split-half` de HF degrada silenciosamente la precisión sin lanzar errores.

@col good Unificación `SequenceMixer` + diseño componible de 6 ejes
- Intercambia y mezcla Softmax (`UniversalAttention`), atención lineal `O(1)` (`LinearAttention`, 8 variantes) y `SSM` (`SsmBlock`) bajo el mismo SPI `SequenceMixer` y `HybridSequenceBlock`.
- Softmax mantiene `HBM` en $O(S)$ gracias a mosaicos `br × bc` y fusión `LSE` (`cascade_merge_lse`, `RingAttentionCp`), mientras que lineal/`SSM` procesan contexto largo con estado `O(1)`.
- Los bloques de visión, multimodalidad y geometría 3D comparten las mismas primitivas Capa 1 residentes en dispositivo (`sdpa`/`matmul`/`permute_nd`).
- Los conversores `rope_interleaved_to_half_f32` / `rope_half_to_interleaved_f32` eliminan los fallos de disposición de `RoPE`.
:::

---

## 5. Flujo de ejecución

:::steps
#### 1. Elegir el mezclador y los bloques de dominio según la tarea
Use `UniversalAttention` (Softmax) para recuperación global exacta, `LinearAttention` (`GDN`/`KDA`/`Mamba2Ssd`) o `SsmBlock` para memoria $O(1)$ en contexto ultralargo, o `HybridSequenceBlock` (p. ej. proporción `3:1` lineal:Softmax) para combinar ambos. En visión, generación o proteínas, conecte `SwinWindowAttention`, `AxialAttention`, `MMDiTBlock`, `AudioVisualSyncBlock`, `InvariantPointAttention` o `TriangleAttention`.

#### 2. Alinear codificación posicional y disposición de `RoPE` del checkpoint
Seleccione `Rope` para secuencias 1D, `MultiAxisRope` (`3D M-RoPE`) para vídeo/multimodal, `RelativeBias2D` para ventanas 2D o `Alibi` para extrapolación por distancia. Convierta pesos `interleaved` de Meta con `rope_interleaved_to_half_f32` (`synop-translate`) antes de entrar a kernels `split-half` de NeoX.

#### 3. Despacho de kernels de Capa 1 y programación de mosaicos hardware
En la ruta Softmax, `FlashAttnTileConfig::for_profile` selecciona desde `Fa4BlackwellTcgen05Tmem` hasta `SdpaFallback` según `GpuArchProfile`; en atención lineal y `SSM`, ejecuta directamente `linear_attention_recurrence` / `ssm_scan` en CPU o CUDA.

#### 4. Empaquetado de *serving* y fusión Context Parallel multi-GPU
Los lotes de longitud variable y *prefill* usan `flash_attn_varlen`, y la decodificación autorregresiva usa `paged_attention_splitk` + `cascade_merge_lse`. Si la secuencia supera la memoria de una GPU, `synop-dist` divide el trabajo con `RingAttentionCp` (rotación de KV en anillo + `cascade_merge_lse`) o `UlyssesAllToAllCp` (transposición `AllToAll` secuencia↔cabeza) residentes en dispositivo.

#### 5. Invocación con la misma ABI desde 6 lenguajes de desarrollo
Tras la frontera ABI C99 (`synop_c_nn.h`), Rust, Python (PyO3), TypeScript (Node-API), C99/C++20, C#/Unity y Java 23 (Panama FFM) invocan los módulos con las mismas cadenas `variant` (`"standard"`, `"retnet"`, `"gla"`, `"mamba2_ssd"`, `"deltanet"`, `"gdn"`, `"gdn2"`, `"kda"`) y handles opacos.

| Lenguaje de desarrollo | Softmax (`GQA`/`MLA`) · Lineal (`O(1)`, 8 variantes) · `SSM` | 10 bloques espaciales · generación multimodal · geometría 3D |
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

## 6. Limitaciones y precauciones actuales

- **Módulos sin kernel CUDA fusionado independiente**: `UniversalAttention`, `LinearAttention`, `SsmBlock`, `MMDiTBlock`, `AudioVisualSyncBlock`, `AxialAttention`, `TriangleMultiplicativeUpdate`, `TriangleAttention`, `RingAttentionCp` y `UlyssesAllToAllCp` operan en ruta residente en dispositivo 0-D2H (CUDA + CPU multinúcleo). En cambio, `MultiScaleDeformableAttention` (`MSDeformAttn`), `InvariantPointAttention` (`IPA`) y `ConvTranspose3d` usan actualmente un pool de hilos CPU multinúcleo o ruta core de host y aún no tienen un kernel CUDA fusionado separado.
- **Elementos pendientes en FFI para lenguajes host**: los 10 módulos listados arriba están expuestos y verificados en los 6 lenguajes. En cambio, `MultiScaleDeformableAttention` (`MSDeformAttn`), `ConvTranspose3d`, `PatchEmbed3d`/`Unpatchify3d` y `fape_loss` son actualmente exclusivos de Rust (`synop-nn`).
- **La operación independiente `rope()` asume 1D `split-half`**: cuando necesite rotación de coordenadas 3D `(t, h, w)`, use `PositionEncodingKind::MultiAxisRope` en `UniversalAttention` en lugar de `synop-compute::ops::rope`.

---

:::details Especificación de implementación (ecuaciones · recurrencias `LinearAttention` / `SSM` · tabla `FlashAttnTileConfig`)
**1. Actualización de Softmax en línea** ($\mathrm{LSE} = m + \ln \ell$):

$$
m_{\text{new}} = \max(m, \max(S_t)), \qquad
\ell_{\text{new}} = e^{m - m_{\text{new}}}\,\ell + \sum \exp(S_t - m_{\text{new}})
$$

$$
\tilde{O}_{\text{new}} = e^{m - m_{\text{new}}}\,\tilde{O} + \exp(S_t - m_{\text{new}})\,V_t, \qquad
O = \tilde{O} / \ell
$$

**2. Recurrencias de atención lineal `O(1)` y regla delta (`linear_attn.rs`) y `SSM` (`specialized.rs`)**:

- Decaimiento aditivo (`RetNet` / `GLA` / `Mamba-2 SSD`):

$$
S_t = \operatorname{diag}(\alpha_t)\, S_{t-1} + \beta_t\, k_t v_t^\top, \qquad o_t = q_t^\top S_t
$$

- Regla delta de Householder (`DeltaNet` / `GDN` / `GDN-2` / `KDA`):

$$
S_t = \operatorname{diag}(\alpha_t)\, S_{t-1}\,(I - \beta_t k_t k_t^\top) + \beta_t\, k_t v_t^\top, \qquad o_t = q_t^\top S_t
$$

- Modelo selectivo de espacio de estados (`SsmBlock` / `ssm_scan`):

$$
h_t = \bar{A}_t \odot h_{t-1} + \bar{B}_t \odot x_t, \qquad y_t = C_t^\top h_t
$$

**3. Ecuación de rotación `RoPE`** ($\theta_i = \text{base}^{-2i / D}$):

$$
\begin{pmatrix} x'_a \\ x'_b \end{pmatrix} =
\begin{pmatrix} \cos(p\theta_i) & -\sin(p\theta_i) \\ \sin(p\theta_i) & \cos(p\theta_i) \end{pmatrix}
\begin{pmatrix} x_a \\ x_b \end{pmatrix}
$$

**4. Matriz `FlashAttnTileConfig` (`flash_attn_port.rs`)**:

| Variante | Mosaico (`br × bc`) | Warps / etapas | Capacidad hardware clave | Símbolo de entrada |
| :--- | :--- | :--- | :--- | :--- |
| `Fa4BlackwellTcgen05Tmem` | `128 × 128` | `8` / `4` | `TMA`, `tcgen05` TMEM, KV FP8/NVFP4 | `synop_fa4_blackwell_sm100_fwd` |
| `Fa3HopperWgmmaTma` | `128 × 64` | `8` / `3` | `TMA`, `wgmma` de Hopper, KV FP8 | `synop_fa3_hopper_async_fwd` |
| `Fa2Sm120BlockScaled` | `64 × 64` | `4` / `2` | `TMA`, MMA con escala de bloque, KV FP8/NVFP4 | `synop_fa2_sm120_blockscaled_fwd` |
| `Fa2WarpMma` | `64 × 64` (SM80) / `64 × 32` | `4` / `2` | `cp.async`, warp MMA, KV FP8 opcional | `synop_fa2_warp_mma_smem_fwd` |
| `Fa1Tiled` | `32 × 32` | `4` / `1` | Mosaicos en memoria compartida | `synop_fa1_tiled_smem_fwd` |
| `SdpaFallback` | `16 × 16` | `1` / `1` | *Fallback* genérico | `synop_fa1_tiled_smem_fwd` |
:::
