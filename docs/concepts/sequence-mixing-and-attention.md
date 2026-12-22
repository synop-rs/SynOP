# Sequence Mixing and Attention Architectures

:::tldr
- **Problem Solved** | `S × S` softmax attention's `HBM` and KV-cache bottlenecks, `RoPE` layout mismatches, and locking sequence mixing solely to autoregressive LLM softmax attention.
- **Unified Design** | Under the **`SequenceMixer` SPI**, SynOP treats **Softmax Attention (`UniversalAttention`), `O(1)`-state Linear Attention (`LinearAttention`, 8 variants), and State Space Models (`SsmBlock`)** as equal peers, and extends them with composable **vision, multimodal, and 3D geometric attention (`spatial_attn.rs` · `multimodal_gen.rs` · `bio_attn.rs`)**.
- **Runtime & Language Support** | The softmax path uses tiled online softmax to reduce `HBM` memory $O(S^2) \to O(S)$ and `GQA`/`MLA` for KV savings; linear attention and `SSM` hold inference state at fixed $O(1)$; core sequence mixers (`UniversalAttention` · `LinearAttention` · `HybridSequenceBlock` · `SsmBlock`) and 10 domain attention/multimodal blocks (`SwinWindowAttention` · `AxialAttention` · `MMDiTBlock` · `AudioVisualSyncBlock` · `CausalConv3d` · `ConvTranspose1d` · `SnakeActivation` · `TriangleAttention` · `TriangleMultiplicativeUpdate` · `InvariantPointAttention`) all run over one ABI in **6 host languages (Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23/Kotlin)**.
:::

---

## 1. Core Terms to Know First

- **Sequence Mixer**: Any layer that exchanges information across input tokens, patches, frames, or atoms. Beyond classic softmax attention, this umbrella includes **Linear Attention**, **State Space Models (`SSM`)**, and **spatial/geometric attention**.
- **`HBM` vs. `SRAM` and Online Softmax (`LSE`)**: The speed gap between a GPU's large, slower off-chip memory (**`HBM`**, tens of GB) and its tiny, fast on-chip memory (**`SRAM`**, tens to hundreds of KB) is the main bottleneck of softmax attention. **Online softmax (`FlashAttention`)** avoids writing the full score matrix to `HBM` by stepping `br × bc` tiles through `SRAM` while maintaining running max `m` and normalizer `l`; keeping the per-row summary **`LSE = m + ln(l)`** lets split, ring, and prefix-merged outputs combine without error.
- **`MHA` / `GQA` / `MQA` / `MLA`**:
  - **`MHA` / `GQA` / `MQA`**: Projection layouts where `Q` heads share `K/V` heads 1:1 (`MHA`), by group (`GQA`, $g = H_q / H_{kv}$), or all onto one single `K/V` head (`MQA`).
  - **`MLA` (Multi-Head Latent Attention)**: Compresses `Q` and `KV` into a low-rank latent space before storage and reconstruction (as in `DeepSeek-V2/V3/R1`), slashing KV-cache memory.
- **Linear Attention and the Delta Rule (`DeltaNet` / `GDN` / `KDA` / `Mamba-2 SSD`)**: Sequence mixers that remove softmax and recurrently update a fixed-size matrix state $S_t \in \mathbb{R}^{D_k \times D_v}$ for **$O(T)$ time and $O(1)$ inference memory**. They split into additive-decay variants (`StandardLinear`, `RetNet`, `GLA`, `Mamba-2 SSD`) and **Householder delta-rule** variants (`DeltaNet`, `GDN`, `GDN-2`, `KDA`) that erase and overwrite stored memories.
- **State Space Model (`SSM`)**: Models long sequences in linear time by compressing history into a fixed-size state vector via continuous/discrete state equations $h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t$, $y_t = C_t h_t$ (`Mamba` / `Mamba-2`).
- **`RoPE` / `M-RoPE` / `ALiBi` / `RelativeBias2D`**:
  - **`RoPE`**: Pairs elements of each head vector and rotates them by position angle. **Meta `interleaved`** pairs `(2i, 2i+1)`, while **HF/NeoX `split-half`** pairs `(i, i + D/2)`.
  - **`M-RoPE` (`MultiAxisRope`)**: Splits `head_dim` across `(t, h, w)` axes to encode video and multimodal coordinates.
  - **`ALiBi`** adds a negative distance-proportional linear bias to scores; **`RelativeBias2D`** adds a learnable bias table indexed by 2D window relative offset `(Δy, Δx)`.
- **Domain-Specialized Attention (Vision · Multimodal Generation · 3D Geometry)**:
  - **Swin Window / Axial / Deformable (`MSDeformAttn`)**: Reduces 2D/3D grid $O((HW)^2)$ cost via local windows (`W-MSA`/`SW-MSA`), axis factorization (row/col/time), or learnable multi-scale coordinate sampling.
  - **`MMDiT` & Audio-Visual Sync**: Keeps independent `AdaLN-Zero`, `QKV`, and `QK-RMSNorm` projections for media and conditioning streams while concatenating sequences for joint bidirectional attention (`SD3`/`Flux`/`Veo`).
  - **`IPA` (Invariant Point Attention) & Triangle Attention**: In protein folding (`AlphaFold2/3`, `RFdiffusion`), combines 3D point distances on per-residue rigid frames $T_i = (R_i, t_i)$ with 2D pair triangular consistency to compute **`SE(3)`-invariant** attention.

---

## 2. Generalized Sequence Mixing & Attention Design Space: Six Orthogonal Axes

LLM-style `Causal + GQA + 1D RoPE + FlashAttention` is **just one point** in the sequence-mixing design space. SynOP decomposes design across **six orthogonal axes** to cover long-context hybrid LLMs (`Qwen3-Next`/`Kimi-Linear`/`Jamba`), vision (`Swin`/`ViT`/`Deformable DETR`), multimodal generation (`SD3`/`Flux`/`Sora`/`Veo`/`Conformer`), and protein folding (`AlphaFold2/3`).

| Design Axis | Representative Methods | SynOP Implementation & Execution Path |
| :--- | :--- | :--- |
| **1. Sequence Mixer Family (`SequenceMixer` SPI)** | **Softmax Attention**, **Linear Attention (8 variants)**, **SSM (`Mamba`)**, **Hybrid Stacks** | **Implemented (0 D2H)** — `UniversalAttention`, `LinearAttention` (`StandardLinear`/`RetNet`/`GLA`/`Mamba2Ssd`/`DeltaNet`/`GDN`/`GDN-2`/`KDA`), `SsmBlock` (`ssm_scan`), `HybridSequenceBlock` (`linear_attn.rs` · `specialized.rs`) |
| **2. Connectivity Topology / Mask** | Causal, Bidirectional, Sliding-Window, Cross-Attention, Block-Diffusion, Hybrid Prefix | **Implemented (0 D2H)** — `6` `AttentionMaskMode` variants (`universal_attn.rs`, device-resident `sdpa`/`block_diffusion_attn_fwd`/`general_sdpa`) |
| **3. Position Encoding** | None, 1D RoPE, **3D M-RoPE**, **ALiBi**, **2D Relative Position Bias** | **Implemented (0 D2H)** — `5` `PositionEncodingKind` variants (`universal_attn.rs`, all device-resident including `apply_multiaxis_rope` and `RelativeBias2D`) |
| **4. Projection & State Compression** | MHA, GQA, MQA, **MLA** (low-rank latent KV), **$O(1)$ recurrent state** | **Implemented (0 D2H)** — `StandardGqa`, `MultiHeadLatent` + `absorbed_mla_paged_attention`, `LinearAttention` / `SsmBlock` `init_state → final_state` |
| **5. Vision · Multimodal · 3D Geometry** | **Swin**, **Axial (2D/3D)**, **MSDeformAttn**, **MMDiT**, **Audio-Visual Sync**, **AlphaFold `IPA` / Triangle** | **Implemented** — `spatial_attn.rs`, `multimodal_gen.rs`, `bio_attn.rs` (`Axial`·`MMDiT`·`AVSync`·`TriangleMult`·`TriangleAttn`·`Conformer`·`Swin` 0-D2H device-resident; `IPA`·`ConvTranspose3d` multi-core thread-pool parallel) |
| **6. Hardware Tiling & Distributed Execution** | `FlashAttention` tiling, `Varlen`, `PagedAttention`, `Cascade LSE`, **Ring / Ulysses CP** | **Implemented (0 D2H)** — `FlashAttnTileConfig`, `flash_attn_varlen`, `paged_attention_splitk`, `cascade_merge_lse`, `ExternalFlashAttnPort`, `RingAttentionCp`·`UlyssesAllToAllCp` (`synop-dist/src/parallel.rs`) |

---

## 3. Core Architecture

:::cards
@card [Equal-Class SPI] `SequenceMixer` · `HybridSequenceBlock` (`linear_attn.rs`)
Abstracts `SoftmaxAttention` (`UniversalAttention`), `LinearAttention` (8 variants + Layer-1 `linear_attention_recurrence` CPU/CUDA kernel), and `StateSpaceModel` (`SsmBlock` + `ssm_scan` CPU/CUDA kernel) behind a single `Arc<dyn SequenceMixer>`, allowing hybrid backbones like `3:1 GDN:GQA`, `3:1 KDA:MLA`, or `Jamba` to be composed without modifying engine code.

@card [Universal Softmax Attention] `UniversalAttention` (`universal_attn.rs`)
Executes `6` `AttentionMaskMode` × `5` `PositionEncodingKind` × `2` `AttentionProjectionKind` combinations on a **0-D2H device-resident path**, integrating QK-RMSNorm, logit soft-capping, and `RelativeBias2D` tables.

@card [Multimodal · Spatial · 3D Geometry] `spatial_attn.rs` · `multimodal_gen.rs` · `bio_attn.rs`
Provides vision (`SwinWindowAttention`, `AxialAttention`, `MSDeformAttn`), image/video/audio generation (`MMDiTBlock`, `AudioVisualSyncBlock`, `CausalConv3d`, `ConvTranspose1d/3d`, `PatchEmbed3d`, `SnakeActivation`), and protein folding (`InvariantPointAttention`, `TriangleAttention`, `TriangleMultiplicativeUpdate`, `fape_loss`).

@card [Tiling · Serving · Distributed CP] `flash_attn_port.rs` · `serving_attn.rs` · `synop-dist`
Connects per-generation `br × bc` tiles and external kernels via `FlashAttnTileConfig` and `ExternalFlashAttnPort`, and scales ultra-long contexts via `flash_attn_varlen`, `paged_attention_splitk`, `cascade_merge_lse`, and device-resident `RingAttentionCp` / `UlyssesAllToAllCp`.
:::

```mermaid
flowchart TD
    subgraph SPI["SequenceMixer Equal-Class Layer (Arc&lt;dyn SequenceMixer&gt;)"]
        SOFT["SoftmaxAttention<br/>UniversalAttention (6 masks × 5 pos × 2 proj)"]:::copper
        LIN["LinearAttention (O(1) state, 8 variants)<br/>Standard · RetNet · GLA · Mamba2SSD · DeltaNet · GDN · GDN2 · KDA"]:::copper
        SSM["StateSpaceModel (O(1) state)<br/>SsmBlock (ssm_scan CPU/CUDA)"]:::copper
    end

    subgraph DOMAIN["Domain-Specialized Attention & Generation Blocks"]
        SPAT["Vision & Spatial (spatial_attn.rs)<br/>SwinWindow · Axial(2D/3D) · MSDeformAttn"]:::teal
        MM["Multimodal Generation (multimodal_gen.rs)<br/>MMDiT · AudioVisualSync · CausalConv3d · PatchEmbed3d"]:::teal
        BIO["3D Geometry & Protein (bio_attn.rs)<br/>IPA (SE(3) invariant) · TriangleMult · TriangleAttn"]:::teal
    end

    subgraph EXEC["Execution · Tiling · Distributed Parallelism (Layer 1 & synop-dist)"]
        L1["sdpa / block_diffusion_attn / linear_attention_recurrence / ssm_scan"]:::teal
        DIST["RingAttentionCp · UlyssesAllToAllCp · cascade_merge_lse"]:::teal
        SERV["flash_attn_varlen · paged_attention_splitk · ExternalFlashAttnPort"]:::teal
    end

    SOFT & LIN & SSM --> L1
    SPAT & MM & BIO --> L1
    L1 --> DIST & SERV
```

---

## 4. Comparison with Traditional Approaches

:::compare
@col bad Softmax-Only LLM Assumption + Fragmented Domain Stacks
- Materializes `[B, H, S, S]` attention matrices in `HBM`, exploding memory as $O(S^2)$ and growing KV cache linearly with context length.
- Softmax attention, linear attention (`DeltaNet`/`GDN`), and `SSM` (`Mamba`) expose incompatible interfaces, forcing bespoke inference and cache paths for every hybrid architecture.
- Vision (`Swin`/`Axial`/`Deformable`), multimodal (`MMDiT`), and protein (`IPA`/`Triangle`) models each live in separate attention stacks.
- Mixing Meta `interleaved` and HF `split-half` `RoPE` silently ruins accuracy with no error.

@col good SynOP Unified `SequenceMixer` + 6-Axis Composable Design
- Swaps and mixes Softmax (`UniversalAttention`), `O(1)` Linear Attention (`LinearAttention`, 8 variants), and `SSM` (`SsmBlock`) through one `SequenceMixer` SPI and `HybridSequenceBlock`.
- Softmax keeps `HBM` at $O(S)$ via `br × bc` tiling and `LSE` merging (`cascade_merge_lse`, `RingAttentionCp`), while linear/`SSM` paths hold fixed `O(1)` state tensors.
- Vision, multimodal, and 3D geometric modules share the same Layer-1 device-resident `sdpa`, `matmul`, and `permute_nd` ops.
- `rope_interleaved_to_half_f32` and `rope_half_to_interleaved_f32` converters prevent `RoPE` layout mismatches.
:::

---

## 5. Execution Flow

:::steps
#### 1. Pick the Sequence Mixer or Domain Block for the Task
Choose `UniversalAttention` (Softmax) for exact global retrieval, `LinearAttention` (`GDN`/`KDA`/`Mamba2Ssd`) or `SsmBlock` for ultra-long $O(1)$-memory contexts, or `HybridSequenceBlock` (e.g., `3:1` linear:softmax) to combine both. For vision, generation, and protein tasks, plug in `SwinWindowAttention`, `AxialAttention`, `MMDiTBlock`, `AudioVisualSyncBlock`, `InvariantPointAttention`, or `TriangleAttention`.

#### 2. Align Position Encoding and Checkpoint `RoPE` Layout
Select `Rope` for 1D sequences, `MultiAxisRope` (`3D M-RoPE`) for video/multimodal, `RelativeBias2D` for 2D windows, or `Alibi` for distance-based extrapolation. Convert Meta `interleaved` weights with `rope_interleaved_to_half_f32` (`synop-translate`) before feeding NeoX `split-half` kernels.

#### 3. Dispatch Layer-1 Device Kernels and Hardware Tile Schedules
Softmax dispatches through `FlashAttnTileConfig::for_profile`, selecting from `Fa4BlackwellTcgen05Tmem` down to `SdpaFallback` based on `GpuArchProfile`. Linear attention and `SSM` go straight to the `linear_attention_recurrence` and `ssm_scan` CPU/CUDA kernels.

#### 4. Serving Packing and Multi-GPU Context Parallel Merging
Run variable-length batches and prefills with `flash_attn_varlen`, and autoregressive decode with `paged_attention_splitk` + `cascade_merge_lse`. When sequences exceed one GPU's memory, partition them via device-resident `RingAttentionCp` (ring KV rotation + `cascade_merge_lse`) or `UlyssesAllToAllCp` (`AllToAll` sequence-to-head transpose) in `synop-dist`.

#### 5. Identical ABI Across All 6 Host Languages
Core sequence mixers cross the C99 ABI (`synop_c_nn.h`) with identical `variant` strings (`"standard"`, `"retnet"`, `"gla"`, `"mamba2_ssd"`, `"deltanet"`, `"gdn"`, `"gdn2"`, `"kda"`) and opaque handles across Rust, Python (PyO3), TypeScript (Node-API), C99/C++20, C#/Unity, and Java 23 (Panama FFM).

| Host Language | Softmax (`GQA`/`MLA`) · Linear (`O(1)`, 8 variants) · `SSM` | 10 Spatial · Multimodal Generation · 3D Geometric Blocks |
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

## 6. Current Limitations and Caveats

- **Modules without dedicated CUDA kernels yet**: `UniversalAttention`, `LinearAttention`, `SsmBlock`, `MMDiTBlock`, `AudioVisualSyncBlock`, `AxialAttention`, `TriangleMultiplicativeUpdate`, `TriangleAttention`, `RingAttentionCp`, and `UlyssesAllToAllCp` all run on 0-D2H device-resident paths (CUDA + multi-core CPU). By contrast, `MultiScaleDeformableAttention` (`MSDeformAttn`), `InvariantPointAttention` (`IPA`), and `ConvTranspose3d` currently use multi-core CPU thread-pool or host-core paths and do not yet have dedicated fused CUDA kernels.
- **Remaining host-language FFI gaps**: The 10 modules listed above are exposed and verified in all 6 host languages. `MultiScaleDeformableAttention` (`MSDeformAttn`), `ConvTranspose3d`, `PatchEmbed3d`/`Unpatchify3d`, and `fape_loss` are currently Rust `synop-nn` only.
- **Standalone `rope()` assumes 1D `split-half`**: For 3D `(t, h, w)` coordinate rotations, use `UniversalAttention` with `PositionEncodingKind::MultiAxisRope` instead of `synop-compute::ops::rope`.

---

:::details Implementation Reference (Equations · `LinearAttention` / `SSM` Recurrences · `FlashAttnTileConfig` Generation Tile Table)
**1. Online Softmax Update** ($\mathrm{LSE} = m + \ln \ell$):

$$
m_{\text{new}} = \max(m, \max(S_t)), \qquad
\ell_{\text{new}} = e^{m - m_{\text{new}}}\,\ell + \sum \exp(S_t - m_{\text{new}})
$$

$$
\tilde{O}_{\text{new}} = e^{m - m_{\text{new}}}\,\tilde{O} + \exp(S_t - m_{\text{new}})\,V_t, \qquad
O = \tilde{O} / \ell
$$

**2. `O(1)`-State Linear Attention / Delta Rule (`linear_attn.rs`) and `SSM` (`specialized.rs`) Recurrences**:

- Additive decay (`RetNet` / `GLA` / `Mamba-2 SSD`):

$$
S_t = \operatorname{diag}(\alpha_t)\, S_{t-1} + \beta_t\, k_t v_t^\top, \qquad o_t = q_t^\top S_t
$$

- Householder delta rule (`DeltaNet` / `GDN` / `GDN-2` / `KDA`):

$$
S_t = \operatorname{diag}(\alpha_t)\, S_{t-1}\,(I - \beta_t k_t k_t^\top) + \beta_t\, k_t v_t^\top, \qquad o_t = q_t^\top S_t
$$

- Selective State Space Model (`SsmBlock` / `ssm_scan`):

$$
h_t = \bar{A}_t \odot h_{t-1} + \bar{B}_t \odot x_t, \qquad y_t = C_t^\top h_t
$$

**3. `RoPE` Rotation** ($\theta_i = \text{base}^{-2i / D}$):

$$
\begin{pmatrix} x'_a \\ x'_b \end{pmatrix} =
\begin{pmatrix} \cos(p\theta_i) & -\sin(p\theta_i) \\ \sin(p\theta_i) & \cos(p\theta_i) \end{pmatrix}
\begin{pmatrix} x_a \\ x_b \end{pmatrix}
$$

**4. `FlashAttnTileConfig` Matrix (`flash_attn_port.rs`)**:

| Variant | Tile (`br × bc`) | Warps / Stages | Key Hardware Features | Entry Symbol |
| :--- | :--- | :--- | :--- | :--- |
| `Fa4BlackwellTcgen05Tmem` | `128 × 128` | `8` / `4` | `TMA`, `tcgen05` TMEM, FP8/NVFP4 KV | `synop_fa4_blackwell_sm100_fwd` |
| `Fa3HopperWgmmaTma` | `128 × 64` | `8` / `3` | `TMA`, Hopper `wgmma`, FP8 KV | `synop_fa3_hopper_async_fwd` |
| `Fa2Sm120BlockScaled` | `64 × 64` | `4` / `2` | `TMA`, block-scaled MMA, FP8/NVFP4 KV | `synop_fa2_sm120_blockscaled_fwd` |
| `Fa2WarpMma` | `64 × 64` (SM80) / `64 × 32` | `4` / `2` | `cp.async`, warp MMA, optional FP8 KV | `synop_fa2_warp_mma_smem_fwd` |
| `Fa1Tiled` | `32 × 32` | `4` / `1` | Shared-memory tiling | `synop_fa1_tiled_smem_fwd` |
| `SdpaFallback` | `16 × 16` | `1` / `1` | Generic fallback | `synop_fa1_tiled_smem_fwd` |
:::
