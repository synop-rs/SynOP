# 序列混合与注意力架构

:::tldr
- **目标** | 通过统一的 `SequenceMixer` SPI 融合 Softmax/FlashAttention（`UniversalAttention`）、$O(1)$ 状态线性注意力（`LinearAttention`：`StandardLinear`/`RetNet`/`GLA`/`Mamba2Ssd`/`DeltaNet`/`GDN`/`GDN-2`/`KDA`）、状态空间模型（`SsmBlock`）以及视觉/多模态/3D 几何注意力（`Swin`/`Axial`/`MSDeformAttn`/`MMDiT`/`AudioVisualSync`/`IPA`/`Triangle`）。
- **路径** | `SequenceMixer`（`UniversalAttention` · `LinearAttention` · `SsmBlock` · `HybridSequenceBlock`）-> `rope`/`MultiAxisRope`/`RelativeBias2D` -> `FlashAttnTileConfig` / `linear_attention_recurrence` / `ssm_scan` / `RingAttentionCp` / `UlyssesAllToAllCp`
- **保证** | Softmax 路径通过在线分块将 HBM 显存降至 $O(S)$，线性注意力与 SSM 维持 $O(1)$ 递推状态，核心路径实现零 D2H 设备驻留执行，并杜绝静默 RoPE 布局错配。
:::

---

## 1. 现代 Transformer 注意力机制的三大支柱

标准注意力会在低速高带宽显存（HBM）中物化完整的 $S \times S$ 分数矩阵。在长序列下，主导耗时的是显存带宽流量而非浮点算力。

SynOP 将三项技术结合以削减显存带宽并保持权重可移植性：**FlashAttention 在线 Softmax 分块**、**分组查询注意力（GQA/MQA）** 与 **旋转位置编码（RoPE）**。

:::cards
@card [分块] FlashAttention（`flash_attn_port.rs`）
在高速 SRAM/共享内存中将 $Q$ 按 `br` 分块、将 $K,V$ 按 `bc` 分块，使 $S \times S$ 矩阵永不落入 HBM。通过 `FlashAttnTileConfig` 选择对应代际的调度策略（`Fa1Tiled`、`Fa2WarpMma`、`Fa2Sm120BlockScaled`、`Fa3HopperWgmmaTma`、`Fa4BlackwellTcgen05Tmem`）。

@card [服务] GQA 与 PagedAttention（`serving_attn.rs`）
让多个查询头（$H_q$，满足 `h_q % h_kv == 0`）共享更少的 KV 头（$H_{kv}$）。`paged_attention_splitk` 在非连续 KV 分页上引入带精确 FP32 在线 Softmax 与对数求和指数（LSE）归约的 Split-K FlashDecoding。

@card [变长] Varlen 与级联（`serving_attn.rs`）
`flash_attn_varlen` 使用 `cu_seqlens_q`/`cu_seqlens_k` 无填充打包变长序列。`cascade_merge_lse` 通过两阶段 LSE 数学运算精确合并共享前缀与后缀块。

@card [位置] RoPE 与布局转换
`synop-compute::ops::rope` 在 `[B, H, S, D]`（`D` 为偶数）上计算 NeoX 分半旋转。`synop-translate` 提供 `rope_interleaved_to_half_f32` 与 `rope_half_to_interleaved_f32` 以干净地置换 Meta 检查点。
:::

```mermaid
flowchart TD
    subgraph IN["注意力输入"]
        QKV["Q [B, H_q, S, D], K/V [B, H_kv, S, D]<br/>GQA 分组 g = H_q / H_kv"]:::copper
        PERM["权重加载器（synop-translate）<br/>rope_interleaved_to_half_f32()"]:::copper
    end

    subgraph ATTN["synop-compute 注意力路径"]
        ROPE["rope() — NeoX 分半布局<br/>theta, pos_offset, [B, H, S, D]"]:::teal
        TILE["FlashAttnTileConfig::for_profile()<br/>BR x BC SRAM 分块 + 在线 Softmax"]:::teal
        PAGED["paged_attention_splitk()<br/>F32 / INT8 / FP8_E4M3FN KV 分页"]:::teal
    end

    subgraph OUT["精确输出与归约"]
        LSE["逐分块 (m, l, O) 与 LSE 合并<br/>O = sum(alpha_i * O_i)"]
    end

    PERM --> ROPE
    QKV --> ROPE
    ROPE --> TILE --> LSE
    ROPE --> PAGED --> LSE
```

---

## 2. FlashAttention：在线 Softmax 分块

朴素的缩放点积注意力需要对分数行遍历两次：一次求行最大值 $m$，一次归一化 $\exp(s_j - m)$。FlashAttention 将两者融合为针对键值分块 $(K_t, V_t)$ 的单趟流式遍历。

对于每个带缩放 logits $S_t = Q_i K_t^\top / \sqrt{d}$ 的分块，内核维护动态最大值 $m$、归一化因子 $\ell$ 与未归一化输出累加器 $\tilde{O}$：

$$
m_{\text{new}} = \max(m, \max(S_t)), \qquad
\ell_{\text{new}} = e^{m - m_{\text{new}}}\,\ell + \sum \exp(S_t - m_{\text{new}})
$$

$$
\tilde{O}_{\text{new}} = e^{m - m_{\text{new}}}\,\tilde{O} + \exp(S_t - m_{\text{new}})\,V_t, \qquad
O = \tilde{O} / \ell
$$

为每行保存标量 $\mathrm{LSE} = m + \ln \ell$ 可使注意力跨分区满足结合律。同一不变量同时支撑着 `serving_attn.rs` 中的 `paged_attention_splitk` 与 `cascade_merge_lse`。

:::compare
@col bad 朴素物化注意力 + MHA
- 将完整 `[B, H, S, S]` 注意力矩阵写入 HBM，占用 $O(S^2)$ 显存。
- 为每个查询头复制完整 KV 缓存（$H_{kv} = H_q$），在解码阶段迅速耗尽显存。
- 将混合长度的提示词填充到批内最长序列，浪费 FLOPs。
- 静默混用 Meta 交错与 HF 分半 RoPE，在不崩溃的情况下彻底打乱 logits。

@col good SynOP FlashAttention + GQA + 精确 RoPE
- 以在线 Softmax 在 SRAM 中流式处理 `br x bc` 分块，使 HBM 占用保持在 $O(S)$。
- 为 GQA/MQA KV 共享强制执行 `h_q % h_kv == 0`，将 KV 缓存流量削减 $H_q / H_{kv}\times$。
- 通过 `cu_seqlens_q`/`cu_seqlens_k` 打包不规则批次，并支持即时 `Int8PerToken` / `Fp8E4M3PerToken` KV 反量化。
- 显式 `rope_interleaved_to_half_f32` / `rope_half_to_interleaved_f32` 转换器确保布局完全一致。
:::

---

## 3. 分组查询注意力（GQA/MQA）与 RoPE 布局

**分组查询注意力**将每个 KV 头 $h_{kv}$ 映射到连续的 $g = H_q / H_{kv}$ 个查询头。取 $g = 1$ 时退化为多头注意力（MHA）；取 $H_{kv} = 1$ 时退化为多查询注意力（MQA）。

**旋转位置编码（RoPE）**按与位置相关的角度旋转每个头向量中的坐标对，使点积直接编码相对距离 $p - q$：

$$
\theta_i = \text{base}^{-2i / D}, \qquad
\begin{pmatrix} x'_a \\ x'_b \end{pmatrix} =
\begin{pmatrix} \cos(p\theta_i) & -\sin(p\theta_i) \\ \sin(p\theta_i) & \cos(p\theta_i) \end{pmatrix}
\begin{pmatrix} x_a \\ x_b \end{pmatrix}
$$

不同框架间的配对索引 $(a, b)$ 存在差异——以错误约定加载权重会静默摧毁精度：
- **Meta 交错布局（interleaved）**：相邻元素配对 $(2i,\; 2i+1)$，即 $(\mathrm{re}_0, \mathrm{im}_0, \mathrm{re}_1, \mathrm{im}_1, \dots)$。
- **HuggingFace / NeoX 分半布局（split-half）**：前后半区配对 $(i,\; i + D/2)$，这也是 `synop-compute::ops::rope` 的原生布局。

:::steps
#### 1. 选择匹配硬件代际的注意力配置
`FlashAttnTileConfig::for_profile` 检查 `GpuArchProfile`，并派发 `Fa4BlackwellTcgen05Tmem`（SM100）、`Fa3HopperWgmmaTma`（SM90）、`Fa2Sm120BlockScaled`（SM120）、`Fa2WarpMma`（SM80+）或 `Fa1Tiled` / `SdpaFallback`。

#### 2. 在加载时校验或置换 RoPE Q/K 权重
以 Meta 交错顺序导出的检查点在进入 NeoX 分半布局的 `rope()` 前，需先运行 `rope_interleaved_to_half_f32`（在 `synop-translate`、`synop-ffi` 与 `synop-node` 中均可用）。

#### 3. 将查询头映射到共享 KV 分页
在解码阶段，`paged_attention_splitk` 通过 `block_tables` 与 `context_lens` 读取压缩后的物理 KV 块，并强制满足 `1 <= head_dim <= 256` 与 `h_q % h_kv == 0`。

#### 4. 使用精确 LSE 合并分片或共享前缀
当 `num_splits > 1` 或提示词命中前缀缓存时，在线 LSE 归约以零近似误差合并各部分输出。
:::

---

## 4. 分块调度与服务参考

:::details `FlashAttnTileConfig` 代际矩阵（`flash_attn_port.rs`）
| 变体 | 分块（`br x bc`） | Warp / 级数 | 关键硬件特性 | 入口符号 |
| :--- | :--- | :--- | :--- | :--- |
| `Fa4BlackwellTcgen05Tmem` | `128 x 128` | `8` / `4` | `TMA`、`tcgen05` TMEM、FP8/NVFP4 KV | `synop_fa4_blackwell_sm100_fwd` |
| `Fa3HopperWgmmaTma` | `128 x 64` | `8` / `3` | `TMA`、Hopper `wgmma`、FP8 KV | `synop_fa3_hopper_async_fwd` |
| `Fa2Sm120BlockScaled` | `64 x 64` | `4` / `2` | `TMA`、分块缩放 MMA、FP8/NVFP4 KV | `synop_fa2_sm120_blockscaled_fwd` |
| `Fa2WarpMma` | `64 x 64`（SM80）/ `64 x 32` | `4` / `2` | `cp.async`、warp MMA、可选 FP8 KV | `synop_fa2_warp_mma_smem_fwd` |
| `Fa1Tiled` | `32 x 32` | `4` / `1` | 共享内存分块 | `synop_fa1_tiled_smem_fwd` |
| `SdpaFallback` | `16 x 16` | `1` / `1` | 通用回退实现 | `synop_fa1_tiled_smem_fwd` |
:::
