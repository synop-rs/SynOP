# Sequence Mixing & Attention Architectures

:::tldr
- **Goal** | Unify Softmax/FlashAttention (`UniversalAttention`), $O(1)$-state Linear Attention (`LinearAttention`: `StandardLinear`/`RetNet`/`GLA`/`Mamba2Ssd`/`DeltaNet`/`GDN`/`GDN-2`/`KDA`), State Space Models (`SsmBlock`), and vision/multimodal/3D geometric attention (`Swin`/`Axial`/`MSDeformAttn`/`MMDiT`/`AudioVisualSync`/`IPA`/`Triangle`) under a single `SequenceMixer` architecture.
- **Pipeline** | `SequenceMixer` SPI (`UniversalAttention` · `LinearAttention` · `SsmBlock` · `HybridSequenceBlock`) -> `rope`/`MultiAxisRope`/`RelativeBias2D` -> `FlashAttnTileConfig` / `linear_attention_recurrence` / `ssm_scan` / `RingAttentionCp` / `UlyssesAllToAllCp`
- **Guarantee** | $O(S)$ HBM memory for Softmax attention via online-softmax tiling, $O(1)$ recurrent state for Linear Attention & SSM, 0-D2H device-resident execution across core attention/multimodal/CP paths, and zero silent RoPE layout mismatches.
:::

---

## 1. Three Pillars of Modern Transformer Attention

Standard attention materializes the full $S \times S$ score matrix in slow high-bandwidth memory (HBM). At long sequence lengths, memory traffic—not floating-point math—dominates runtime.

SynOP pairs three techniques to cut memory bandwidth and keep weights portable: **FlashAttention online-softmax tiling**, **Grouped-Query Attention (GQA/MQA)**, and **Rotary Positional Embeddings (RoPE)**.

:::cards
@card [TILING] FlashAttention (`flash_attn_port.rs`)
Tiles $Q$ by `br` and $K,V$ by `bc` inside fast SRAM/shared memory so the $S \times S$ matrix never hits HBM. Selects generation-specific schedules via `FlashAttnTileConfig` (`Fa1Tiled`, `Fa2WarpMma`, `Fa2Sm120BlockScaled`, `Fa3HopperWgmmaTma`, `Fa4BlackwellTcgen05Tmem`).

@card [SERVING] GQA & PagedAttention (`serving_attn.rs`)
Shares fewer KV heads ($H_{kv}$) across multiple query heads ($H_q$ with `h_q % h_kv == 0`). `paged_attention_splitk` adds Split-K FlashDecoding with exact FP32 online-softmax and log-sum-exp (LSE) reduction over non-contiguous KV pages.

@card [RAGGED] Varlen & Cascade (`serving_attn.rs`)
`flash_attn_varlen` packs variable-length sequences without padding using `cu_seqlens_q`/`cu_seqlens_k`. `cascade_merge_lse` merges shared-prefix and suffix blocks exactly via two-stage LSE math.

@card [POSITION] RoPE & Layout Translation
`synop-compute::ops::rope` computes NeoX half-split rotations on `[B, H, S, D]` (`D` even). `synop-translate` provides `rope_interleaved_to_half_f32` and `rope_half_to_interleaved_f32` to permute Meta checkpoints cleanly.
:::

```mermaid
flowchart TD
    subgraph IN["Attention Inputs"]
        QKV["Q [B, H_q, S, D], K/V [B, H_kv, S, D]<br/>GQA group g = H_q / H_kv"]:::copper
        PERM["Weight Loader (synop-translate)<br/>rope_interleaved_to_half_f32()"]:::copper
    end

    subgraph ATTN["synop-compute Attention Path"]
        ROPE["rope() — NeoX Split-Half<br/>theta, pos_offset, [B, H, S, D]"]:::teal
        TILE["FlashAttnTileConfig::for_profile()<br/>BR x BC SRAM tiles + online softmax"]:::teal
        PAGED["paged_attention_splitk()<br/>F32 / INT8 / FP8_E4M3FN KV pages"]:::teal
    end

    subgraph OUT["Exact Output &amp; Reduction"]
        LSE["Per-Tile (m, l, O) &amp; LSE Merge<br/>O = sum(alpha_i * O_i)"]
    end

    PERM --> ROPE
    QKV --> ROPE
    ROPE --> TILE --> LSE
    ROPE --> PAGED --> LSE
```

---

## 2. FlashAttention: Online Softmax Tiling

Naive scaled dot-product attention requires two passes over the score row: one to find the row maximum $m$ and one to normalize $\exp(s_j - m)$. FlashAttention fuses both into a single streaming pass over key/value tiles $(K_t, V_t)$.

For each tile with scaled logits $S_t = Q_i K_t^\top / \sqrt{d}$, the kernel maintains a running maximum $m$, normalizer $\ell$, and unnormalized output accumulator $\tilde{O}$:

$$
m_{\text{new}} = \max(m, \max(S_t)), \qquad
\ell_{\text{new}} = e^{m - m_{\text{new}}}\,\ell + \sum \exp(S_t - m_{\text{new}})
$$

$$
\tilde{O}_{\text{new}} = e^{m - m_{\text{new}}}\,\tilde{O} + \exp(S_t - m_{\text{new}})\,V_t, \qquad
O = \tilde{O} / \ell
$$

Storing the scalar $\mathrm{LSE} = m + \ln \ell$ per row makes attention associative across partitions. That exact same invariant powers `paged_attention_splitk` and `cascade_merge_lse` in `serving_attn.rs`.

:::compare
@col bad Naive Materialized Attention + MHA
- Writes the full `[B, H, S, S]` attention matrix to HBM, consuming $O(S^2)$ memory.
- Duplicates full KV caches for every query head ($H_{kv} = H_q$), exhausting VRAM during decode.
- Pads mixed-length prompts to the longest sequence in the batch, wasting FLOPs.
- Mixes Meta interleaved and HF split-half RoPE silently, scrambling logits without crashing.

@col good FlashAttention + GQA + Exact RoPE in SynOP
- Streams `br x bc` tiles through SRAM with online softmax, keeping HBM footprint $O(S)$.
- Enforces `h_q % h_kv == 0` for GQA/MQA KV sharing, cutting KV-cache traffic by $H_q / H_{kv}\times$.
- Packs ragged batches via `cu_seqlens_q`/`cu_seqlens_k` and supports on-the-fly `Int8PerToken` / `Fp8E4M3PerToken` KV dequantization.
- Explicit `rope_interleaved_to_half_f32` / `rope_half_to_interleaved_f32` converters guarantee layout parity.
:::

---

## 3. Grouped-Query Attention (GQA/MQA) and RoPE Layouts

**Grouped-Query Attention** maps each KV head $h_{kv}$ to a contiguous group of $g = H_q / H_{kv}$ query heads. Setting $g = 1$ recovers Multi-Head Attention (MHA); setting $H_{kv} = 1$ recovers Multi-Query Attention (MQA).

**Rotary Positional Embeddings (RoPE)** rotate pairs of coordinates in each head vector by position-dependent angles so dot products encode relative distance $p - q$:

$$
\theta_i = \text{base}^{-2i / D}, \qquad
\begin{pmatrix} x'_a \\ x'_b \end{pmatrix} =
\begin{pmatrix} \cos(p\theta_i) & -\sin(p\theta_i) \\ \sin(p\theta_i) & \cos(p\theta_i) \end{pmatrix}
\begin{pmatrix} x_a \\ x_b \end{pmatrix}
$$

The pair indices $(a, b)$ differ across frameworks—loading weights under the wrong convention silently destroys accuracy:
- **Meta interleaved**: pairs adjacent elements $(2i,\; 2i+1)$, i.e. $(\mathrm{re}_0, \mathrm{im}_0, \mathrm{re}_1, \mathrm{im}_1, \dots)$.
- **HuggingFace / NeoX split-half**: pairs $(i,\; i + D/2)$, which is the native layout of `synop-compute::ops::rope`.

:::steps
#### 1. Pick the hardware-tuned attention generation
`FlashAttnTileConfig::for_profile` inspects `GpuArchProfile` and dispatches `Fa4BlackwellTcgen05Tmem` (SM100), `Fa3HopperWgmmaTma` (SM90), `Fa2Sm120BlockScaled` (SM120), `Fa2WarpMma` (SM80+), or `Fa1Tiled` / `SdpaFallback`.

#### 2. Verify or permute RoPE Q/K weights at load time
Checkpoints exported in Meta interleaved order run `rope_interleaved_to_half_f32` (available in `synop-translate`, `synop-ffi`, and `synop-node`) before entering NeoX split-half `rope()`.

#### 3. Map query heads onto shared KV pages
In decode, `paged_attention_splitk` reads compressed physical KV blocks via `block_tables` and `context_lens`, enforcing `1 <= head_dim <= 256` and `h_q % h_kv == 0`.

#### 4. Merge splits or shared prefixes with exact LSE
When `num_splits > 1` or a prompt shares a prefix cache, online LSE reduction combines partial outputs with zero approximation error.
:::

---

## 4. Tile Schedule and Serving Reference

:::details `FlashAttnTileConfig` Generation Matrix (`flash_attn_port.rs`)
| Variant | Tile (`br x bc`) | Warps / Stages | Key Hardware Features | Entry Symbol |
| :--- | :--- | :--- | :--- | :--- |
| `Fa4BlackwellTcgen05Tmem` | `128 x 128` | `8` / `4` | `TMA`, `tcgen05` TMEM, FP8/NVFP4 KV | `synop_fa4_blackwell_sm100_fwd` |
| `Fa3HopperWgmmaTma` | `128 x 64` | `8` / `3` | `TMA`, Hopper `wgmma`, FP8 KV | `synop_fa3_hopper_async_fwd` |
| `Fa2Sm120BlockScaled` | `64 x 64` | `4` / `2` | `TMA`, block-scaled MMA, FP8/NVFP4 KV | `synop_fa2_sm120_blockscaled_fwd` |
| `Fa2WarpMma` | `64 x 64` (SM80) / `64 x 32` | `4` / `2` | `cp.async`, warp MMA, optional FP8 KV | `synop_fa2_warp_mma_smem_fwd` |
| `Fa1Tiled` | `32 x 32` | `4` / `1` | Shared-memory tiling | `synop_fa1_tiled_smem_fwd` |
| `SdpaFallback` | `16 x 16` | `1` / `1` | Universal fallback | `synop_fa1_tiled_smem_fwd` |
:::
