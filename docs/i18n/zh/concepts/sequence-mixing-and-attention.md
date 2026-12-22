# 序列混合与注意力架构

:::tldr
- **解决的问题** | `S × S` Softmax 注意力的 `HBM` 显存与 KV 缓存瓶颈、`RoPE` 布局不一致，以及将序列混合器固定为单一 LLM 自回归 Softmax 注意力的架构局限。
- **统一设计** | SynOP 在 **`SequenceMixer` SPI** 下将 **Softmax 注意力（`UniversalAttention`）· `O(1)` 状态线性注意力（`LinearAttention` 8 种）· 状态空间模型（`SsmBlock`）** 整合为平级组件，并以组合块形式扩展 **视觉、多模态与 3D 几何注意力（`spatial_attn.rs` · `multimodal_gen.rs` · `bio_attn.rs`）**。
- **运行时 · 语言支持** | Softmax 路径通过分块在线 Softmax 将 `HBM` 显存从 $O(S^2) \to O(S)$ 并借 `GQA`/`MLA` 节省 KV；线性注意力与 `SSM` 路径将推理状态显存固定为 $O(1)$；核心序列混合器（`UniversalAttention` · `LinearAttention` · `HybridSequenceBlock` · `SsmBlock`）及 10 种领域注意力与多模态生成模块（`SwinWindowAttention` · `AxialAttention` · `MMDiTBlock` · `AudioVisualSyncBlock` · `CausalConv3d` · `ConvTranspose1d` · `SnakeActivation` · `TriangleAttention` · `TriangleMultiplicativeUpdate` · `InvariantPointAttention`）均在 **6 种开发语言（Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23/Kotlin）** 中以相同 ABI 运行。
:::

---

## 1. 需先了解的核心术语

- **序列混合器（Sequence Mixer）**：在 token、图像块（patch）、视频帧、原子等输入元素之间交换信息的网络层统称。除了传统 Softmax 注意力，**线性注意力（Linear Attention）**、**状态空间模型（`SSM`）** 以及 **空间/几何注意力** 都属于这一范畴。
- **`HBM` vs `SRAM` 与在线 Softmax（`LSE`）**：GPU 外部大容量显存（**`HBM`**，数十 GB，相对较慢）与片上高速存储（**`SRAM`**，数十至数百 KB，快数十倍）之间的速度鸿沟，是 Softmax 注意力的核心瓶颈。不将整行分数写回 `HBM`，而是按 `br × bc` 分块载入 `SRAM` 并在线修正最大值 `m` 与求和项 `l` 的方法称为 **在线 Softmax（`FlashAttention`）**；维护每行摘要值 **`LSE = m + ln(l)`** 即可无误差合并分块、环形或前缀注意力结果。
- **`MHA` / `GQA` / `MQA` / `MLA`**：
  - **`MHA` / `GQA` / `MQA`**：指 `Q` 头以 1:1（`MHA`）、分组（`GQA`，$g = H_q / H_{kv}$）或全局单头共享（`MQA`）方式对应 `K/V` 头的投影方式。
  - **`MLA`（Multi-Head Latent Attention，多头潜变量注意力）**：如 `DeepSeek-V2/V3/R1`，将 `Q` 和 `KV` 压缩到低秩潜空间存储与还原，大幅降低 KV 缓存显存。
- **线性注意力（Linear Attention）与 Delta 规则（`DeltaNet` / `GDN` / `KDA` / `Mamba-2 SSD`）**：移除 Softmax，循环更新固定大小矩阵状态 $S_t \in \mathbb{R}^{D_k \times D_v}$，实现 **时间复杂度 $O(T)$、推理显存 $O(1)$** 的序列混合器。分为简单累加型（`StandardLinear`·`RetNet`·`GLA`·`Mamba-2 SSD`）与先擦除再覆写旧记忆的 **Householder Delta 规则**（`DeltaNet`·`GDN`·`GDN-2`·`KDA`）。
- **状态空间模型（`SSM`，State Space Model）**：借助控制理论中的连续/离散状态方程 $h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t$、$y_t = C_t h_t$，将长序列压缩进固定大小状态向量并以线性时间处理的模型（`Mamba` / `Mamba-2`）。
- **`RoPE` / `M-RoPE` / `ALiBi` / `RelativeBias2D`**：
  - **`RoPE`**：将注意力头向量两两配对按位置角度旋转。**Meta `interleaved`** 配对 `(2i, 2i+1)`，而 **HF/NeoX `split-half`** 配对 `(i, i + D/2)`。
  - **`M-RoPE`（`MultiAxisRope`）**：将 `head_dim` 划分为 `(t, h, w)` 三个轴，旋转视频与多模态坐标。
  - **`ALiBi`** 在注意力分数上叠加与距离成正比的负线性偏置；**`RelativeBias2D`** 叠加对应 2D 窗口相对坐标 `(Δy, Δx)` 的可学习偏置表。
- **领域专用注意力（视觉 · 多模态生成 · 3D 几何）**：
  - **Swin Window / Axial / Deformable（`MSDeformAttn`）**：通过局部窗口划分（`W-MSA`/`SW-MSA`）、轴向分解（行/列/时间）或可学习多尺度坐标采样，降低 2D/3D 网格上的 $O((HW)^2)$ 开销。
  - **`MMDiT` 与音视频同步**：图像/视频/音频流与条件流各自维持独立的 `AdaLN-Zero`、`QKV` 与 `QK-RMSNorm`，再拼接序列执行联合双向注意力（`SD3`/`Flux`/`Veo`）。
  - **`IPA`（Invariant Point Attention）与 Triangle Attention**：在蛋白质折叠（`AlphaFold2/3`·`RFdiffusion`）中，结合各残基 3D 刚体帧 $T_i = (R_i, t_i)$ 上的 3D 点距离与 2D 成对（Pair）三角一致性，计算 **`SE(3)` 不变**注意力。

---

## 2. 广义序列混合与注意力设计空间：6 个正交轴

LLM 的 `Causal + GQA + 1D RoPE + FlashAttention` 只是**序列混合设计空间中的一个组合**。为在统一体系中覆盖语言/混合长上下文（`Qwen3-Next`/`Kimi-Linear`/`Jamba`）、视觉（`Swin`/`ViT`/`Deformable DETR`）、多模态生成（`SD3`/`Flux`/`Sora`/`Veo`/`Conformer`）和蛋白质折叠（`AlphaFold2/3`），SynOP 将设计拆分为以下 **6 个正交轴**：

| 设计轴 | 代表技术 | SynOP 实现与执行路径 |
| :--- | :--- | :--- |
| **1. 序列混合器家族 (`SequenceMixer` SPI)** | **Softmax Attention**、**Linear Attention (8 种)**、**SSM (`Mamba`)**、**混合栈** | **已实现（0 D2H）** — `UniversalAttention`、`LinearAttention`（`StandardLinear`/`RetNet`/`GLA`/`Mamba2Ssd`/`DeltaNet`/`GDN`/`GDN-2`/`KDA`）、`SsmBlock`（`ssm_scan`）、`HybridSequenceBlock`（`linear_attn.rs` · `specialized.rs`） |
| **2. 连接拓扑（Topology / Mask）** | Causal、Bidirectional、Sliding-Window、Cross-Attention、Block-Diffusion、Hybrid Prefix | **已实现（0 D2H）** — `AttentionMaskMode` `6` 种（`universal_attn.rs`，设备常驻 `sdpa`/`block_diffusion_attn_fwd`/`general_sdpa`） |
| **3. 位置编码** | None、1D RoPE、**3D M-RoPE**、**ALiBi**、**2D 相对位置偏置** | **已实现（0 D2H）** — `PositionEncodingKind` `5` 种（`universal_attn.rs`，含 `apply_multiaxis_rope`、`RelativeBias2D` 全程设备常驻） |
| **4. 投影与状态压缩** | MHA、GQA、MQA、**MLA**（低秩潜变量 KV）、**$O(1)$ 循环状态** | **已实现（0 D2H）** — `StandardGqa`、`MultiHeadLatent` + `absorbed_mla_paged_attention`、`LinearAttention` / `SsmBlock` 的 `init_state → final_state` |
| **5. 视觉 · 多模态 · 3D 几何** | **Swin**、**Axial (2D/3D)**、**MSDeformAttn**、**MMDiT**、**Audio-Visual Sync**、**AlphaFold `IPA` / Triangle** | **已实现** — `spatial_attn.rs`、`multimodal_gen.rs`、`bio_attn.rs`（`Axial`·`MMDiT`·`AVSync`·`TriangleMult`·`TriangleAttn`·`Conformer`·`Swin` 为 0 D2H 设备常驻；`IPA`·`ConvTranspose3d` 为多核线程池并行） |
| **6. 硬件分块与分布式执行** | `FlashAttention` 分块、`Varlen`、`PagedAttention`、`Cascade LSE`、**Ring / Ulysses CP** | **已实现（0 D2H）** — `FlashAttnTileConfig`、`flash_attn_varlen`、`paged_attention_splitk`、`cascade_merge_lse`、`ExternalFlashAttnPort`、`RingAttentionCp`·`UlyssesAllToAllCp`（`synop-dist/src/parallel.rs`） |

---

## 3. 核心结构

:::cards
@card [平级 SPI] `SequenceMixer` · `HybridSequenceBlock` (`linear_attn.rs`)
将 `SoftmaxAttention`（`UniversalAttention`）、`LinearAttention`（8 种变体 + Layer-1 `linear_attention_recurrence` CPU/CUDA 内核）、`StateSpaceModel`（`SsmBlock` + `ssm_scan` CPU/CUDA 内核）抽象为统一的 `Arc<dyn SequenceMixer>`，无需改代码即可组合 `3:1 GDN:GQA`、`3:1 KDA:MLA`、`Jamba` 等混合骨干。

@card [通用 Softmax 注意力] `UniversalAttention` (`universal_attn.rs`)
以 **0 D2H 设备常驻路径**执行 `6` 种 `AttentionMaskMode` × `5` 种 `PositionEncodingKind` × `2` 种 `AttentionProjectionKind`，并统一支持 QK-RMSNorm、logit soft-capping 与 `RelativeBias2D` 偏置表。

@card [多模态 · 空间 · 3D 几何] `spatial_attn.rs` · `multimodal_gen.rs` · `bio_attn.rs`
提供视觉（`SwinWindowAttention`·`AxialAttention`·`MSDeformAttn`）、图像/视频/音频生成（`MMDiTBlock`·`AudioVisualSyncBlock`·`CausalConv3d`·`ConvTranspose1d/3d`·`PatchEmbed3d`·`SnakeActivation`）以及蛋白质折叠（`InvariantPointAttention`·`TriangleAttention`·`TriangleMultiplicativeUpdate`·`fape_loss`）。

@card [分块 · 服务 · 分布式 CP] `flash_attn_port.rs` · `serving_attn.rs` · `synop-dist`
通过 `FlashAttnTileConfig`·`ExternalFlashAttnPort` 衔接不同世代的 `br × bc` 分块与外部内核，并以 `flash_attn_varlen`·`paged_attention_splitk`·`cascade_merge_lse` 以及设备常驻 `RingAttentionCp`·`UlyssesAllToAllCp` 分布式处理超长序列。
:::

```mermaid
flowchart TD
    subgraph SPI["SequenceMixer 平级层 (Arc<dyn SequenceMixer>)"]
        SOFT["SoftmaxAttention<br/>UniversalAttention（6 掩码 × 5 位置 × 2 投影）"]:::copper
        LIN["LinearAttention（O(1) 状态，8 种）<br/>Standard · RetNet · GLA · Mamba2SSD · DeltaNet · GDN · GDN2 · KDA"]:::copper
        SSM["StateSpaceModel（O(1) 状态）<br/>SsmBlock (ssm_scan CPU/CUDA)"]:::copper
    end

    subgraph DOMAIN["领域专用注意力与生成块"]
        SPAT["视觉·空间 (spatial_attn.rs)<br/>SwinWindow · Axial(2D/3D) · MSDeformAttn"]:::teal
        MM["多模态生成 (multimodal_gen.rs)<br/>MMDiT · AudioVisualSync · CausalConv3d · PatchEmbed3d"]:::teal
        BIO["3D 几何·蛋白质 (bio_attn.rs)<br/>IPA (SE(3) 不变) · TriangleMult · TriangleAttn"]:::teal
    end

    subgraph EXEC["执行 · 分块 · 分布式并行 (Layer 1 & synop-dist)"]
        L1["sdpa / block_diffusion_attn / linear_attention_recurrence / ssm_scan"]:::teal
        DIST["RingAttentionCp · UlyssesAllToAllCp · cascade_merge_lse"]:::teal
        SERV["flash_attn_varlen · paged_attention_splitk · ExternalFlashAttnPort"]:::teal
    end

    SOFT & LIN & SSM --> L1
    SPAT & MM & BIO --> L1
    L1 --> DIST & SERV
```

---

## 4. 与传统方案的差异

:::compare
@col bad 单一 Softmax LLM 假设 + 按领域割裂引擎
- 在 `HBM` 中实体化 `[B, H, S, S]` 注意力矩阵，显存以 $O(S^2)$ 爆炸，长上下文中 KV 缓存线性增长。
- Softmax 注意力、线性注意力（`DeltaNet`/`GDN`）、`SSM`（`Mamba`）接口各异，构建混合架构时每次都要重写推理与缓存路径。
- 视觉（`Swin`/`Axial`/`Deformable`）、多模态（`MMDiT`）、蛋白质（`IPA`/`Triangle`）各自维护独立注意力栈。
- 即使混用 Meta `interleaved` 与 HF `split-half` 的 `RoPE`，也不会报错，只会悄无声息地毁掉精度。

@col good SynOP `SequenceMixer` 统一 + 6 轴组合式设计
- 通过统一的 `SequenceMixer` SPI 与 `HybridSequenceBlock` 无缝替换或混合 Softmax（`UniversalAttention`）、`O(1)` 线性注意力（`LinearAttention` 8 种）与 `SSM`（`SsmBlock`）。
- Softmax 路径靠 `br × bc` 分块与 `LSE` 合并（`cascade_merge_lse`、`RingAttentionCp`）保持 `HBM` $O(S)$；线性/`SSM` 路径以 `O(1)` 状态张量处理长上下文。
- 视觉、多模态与 3D 几何模块共享同一套 Layer-1 `sdpa`/`matmul`/`permute_nd` 设备常驻算子。
- 提供 `rope_interleaved_to_half_f32` / `rope_half_to_interleaved_f32` 转换器，杜绝 `RoPE` 布局不匹配。
:::

---

## 5. 执行流程

:::steps
#### 1. 按任务特性选择序列混合器或领域块
需要精确全局检索时选 `UniversalAttention`（Softmax），需要超长文 $O(1)$ 显存时选 `LinearAttention`（`GDN`/`KDA`/`Mamba2Ssd`）或 `SsmBlock`，希望兼得两者优势时选 `HybridSequenceBlock`（如 `3:1` 线性:Softmax 比例）。视觉、生成与蛋白质领域则接入 `SwinWindowAttention`、`AxialAttention`、`MMDiTBlock`、`AudioVisualSyncBlock`、`InvariantPointAttention`、`TriangleAttention`。

#### 2. 对齐位置编码与检查点 `RoPE` 布局
1D 序列选 `Rope`，视频/多模态选 `MultiAxisRope`（`3D M-RoPE`），2D 窗口选 `RelativeBias2D`，基于距离外推选 `Alibi`。Meta `interleaved` 权重在送入 NeoX `split-half` 内核前需经 `rope_interleaved_to_half_f32`（`synop-translate`）对齐。

#### 3. 分派 Layer-1 设备内核与硬件分块调度
Softmax 路径由 `FlashAttnTileConfig::for_profile` 根据 `GpuArchProfile` 在 `Fa4BlackwellTcgen05Tmem` 到 `SdpaFallback` 之间自动选择；线性注意力与 `SSM` 路径直达 `linear_attention_recurrence` / `ssm_scan` 的 CPU/CUDA 内核。

#### 4. 服务打包与多 GPU Context Parallel 合并
变长批处理与预填充（prefill）走 `flash_attn_varlen`，自回归解码走 `paged_attention_splitk` + `cascade_merge_lse`。超出单卡显存的超长序列通过 `synop-dist` 的设备常驻 `RingAttentionCp`（环形 KV 轮转 + `cascade_merge_lse`）或 `UlyssesAllToAllCp`（`AllToAll` 序列↔头转置）切分执行。

#### 5. 6 种开发语言的统一 ABI 调用
核心序列混合器以 C99 ABI（`synop_c_nn.h`）为边界，在 Rust · Python(PyO3) · TypeScript(Node-API) · C99/C++20 · C#/Unity · Java 23(Panama FFM) 中使用相同的 `variant` 字符串（`"standard"`、`"retnet"`、`"gla"`、`"mamba2_ssd"`、`"deltanet"`、`"gdn"`、`"gdn2"`、`"kda"`）与不透明句柄调用。

| 开发语言 | Softmax (`GQA`/`MLA`) · 线性(`O(1)` 8 种) · `SSM` | 空间 · 多模态生成 · 3D 几何注意力 10 种 |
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

## 6. 当前限制与注意事项

- **尚未拆分专用 CUDA 内核的模块**：`UniversalAttention`、`LinearAttention`、`SsmBlock`、`MMDiTBlock`、`AudioVisualSyncBlock`、`AxialAttention`、`TriangleMultiplicativeUpdate`、`TriangleAttention`、`RingAttentionCp`、`UlyssesAllToAllCp` 均以 0-D2H 设备常驻路径（CUDA + 多核 CPU）运行。而 `MultiScaleDeformableAttention`（`MSDeformAttn`）、`InvariantPointAttention`（`IPA`）、`ConvTranspose3d` 目前使用多核 CPU 线程池或主机核心路径，尚未单独实现融合 CUDA 内核。
- **尚未暴露至宿主语言 FFI 的剩余项**：上述 10 种模块已在全部 6 种开发语言中暴露并完成验证；但 `MultiScaleDeformableAttention`（`MSDeformAttn`）、`ConvTranspose3d`、`PatchEmbed3d`/`Unpatchify3d`、`fape_loss` 目前仅限 Rust `synop-nn` 使用，尚未补充其他语言的 FFI 封装。
- **独立的 `rope()` 算子默认按 1D `split-half` 执行**：若需对 3D `(t, h, w)` 坐标旋转，应使用 `UniversalAttention` 的 `PositionEncodingKind::MultiAxisRope` 路径，而非 `synop-compute::ops::rope`。

---

:::details 实现规范（公式 · `LinearAttention` / `SSM` 递推式 · `FlashAttnTileConfig` 世代分块表）
**1. 在线 Softmax 更新公式**（$\mathrm{LSE} = m + \ln \ell$）：

$$
m_{\text{new}} = \max(m, \max(S_t)), \qquad
\ell_{\text{new}} = e^{m - m_{\text{new}}}\,\ell + \sum \exp(S_t - m_{\text{new}})
$$

$$
\tilde{O}_{\text{new}} = e^{m - m_{\text{new}}}\,\tilde{O} + \exp(S_t - m_{\text{new}})\,V_t, \qquad
O = \tilde{O} / \ell
$$

**2. `O(1)` 状态线性注意力 · Delta 规则 (`linear_attn.rs`) 与 `SSM` (`specialized.rs`) 递推式**：

- 加性衰减（`RetNet` / `GLA` / `Mamba-2 SSD`）：

$$
S_t = \operatorname{diag}(\alpha_t)\, S_{t-1} + \beta_t\, k_t v_t^\top, \qquad o_t = q_t^\top S_t
$$

- Householder Delta 规则（`DeltaNet` / `GDN` / `GDN-2` / `KDA`）：

$$
S_t = \operatorname{diag}(\alpha_t)\, S_{t-1}\,(I - \beta_t k_t k_t^\top) + \beta_t\, k_t v_t^\top, \qquad o_t = q_t^\top S_t
$$

- 选择性状态空间模型（`SsmBlock` / `ssm_scan`）：

$$
h_t = \bar{A}_t \odot h_{t-1} + \bar{B}_t \odot x_t, \qquad y_t = C_t^\top h_t
$$

**3. `RoPE` 旋转公式**（$\theta_i = \text{base}^{-2i / D}$）：

$$
\begin{pmatrix} x'_a \\ x'_b \end{pmatrix} =
\begin{pmatrix} \cos(p\theta_i) & -\sin(p\theta_i) \\ \sin(p\theta_i) & \cos(p\theta_i) \end{pmatrix}
\begin{pmatrix} x_a \\ x_b \end{pmatrix}
$$

**4. `FlashAttnTileConfig` 矩阵（`flash_attn_port.rs`）**：

| 变体 | 分块 (`br × bc`) | Warp / 级数 | 核心硬件特性 | 入口符号 |
| :--- | :--- | :--- | :--- | :--- |
| `Fa4BlackwellTcgen05Tmem` | `128 × 128` | `8` / `4` | `TMA`, `tcgen05` TMEM, FP8/NVFP4 KV | `synop_fa4_blackwell_sm100_fwd` |
| `Fa3HopperWgmmaTma` | `128 × 64` | `8` / `3` | `TMA`, Hopper `wgmma`, FP8 KV | `synop_fa3_hopper_async_fwd` |
| `Fa2Sm120BlockScaled` | `64 × 64` | `4` / `2` | `TMA`, 分块缩放 MMA, FP8/NVFP4 KV | `synop_fa2_sm120_blockscaled_fwd` |
| `Fa2WarpMma` | `64 × 64` (SM80) / `64 × 32` | `4` / `2` | `cp.async`, Warp MMA, 可选 FP8 KV | `synop_fa2_warp_mma_smem_fwd` |
| `Fa1Tiled` | `32 × 32` | `4` / `1` | 共享内存分块 | `synop_fa1_tiled_smem_fwd` |
| `SdpaFallback` | `16 × 16` | `1` / `1` | 通用回退 | `synop_fa1_tiled_smem_fwd` |
:::
