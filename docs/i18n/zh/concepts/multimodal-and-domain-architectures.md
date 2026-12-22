# 多模态生成与领域扩展架构

:::tldr
- **解决的问题** | 图像/视频/音频生成、3D 神经渲染（`3DGS`/`NeRF`）、蛋白质折叠（`SE(3)` 几何）与图网络（`GNN`）不得不拆分成各自独立的框架、C++ 扩展和构建流水线所造成的碎片化。
- **统一设计** | SynOP 在同一套 `DenseTensor` · `CachingAllocator` · `PortModule` · `ParamOverlay`（LoRA/量化）核心之上，以模块化方式叠加 **视觉（`synop-vision`）· 音频（`synop-audio`）· 多模态生成（`multimodal_gen.rs`·`diffusion_flow.rs`）· 3D 渲染/体素（`synop-3d`）· 3D 几何/蛋白质（`bio_attn.rs`·`EquivariantTpLayer`）· 图/科学计算（`gnn.rs`·`scientific.rs`）**。
- **运行时 · 语言支持** | 所有领域 crate 均维持 `#![forbid(unsafe_code)]` 与零外部 C++ 依赖原则；核心生成与几何模块（`MMDiTBlock`·`AudioVisualSyncBlock`·`CausalConv3d`·`ConvTranspose1d`·`SnakeActivation`·`TriangleAttention`·`TriangleMultiplicativeUpdate`·`InvariantPointAttention`）可在 **6 种开发语言（Rust·Python·TypeScript·C99/C++20·C#/Unity·Java 23）** 中直接调用。
:::

---

## 1. 需先了解的核心术语

- **多模态生成（`Diffusion` / `Rectified Flow` / `MMDiT`）**：从高斯噪声逐步还原图像、视频、音频潜变量表示的生成范式。**`Rectified Flow`** 沿直线轨迹（$x_t = (1-t)x_0 + t\epsilon$）在噪声与数据间插值，以更少步数获得高质量结果；**`MMDiT`**（`SD3`·`Flux`·`Veo`）为图像/视频/音频流与文本/条件流配备各自独立的 `AdaLN-Zero` 调制与 `QKV` 投影，并执行联合双向注意力。
- **无分类器引导（`CFG`，Classifier-Free Guidance）**：将无条件预测（`uncond`）与有条件预测（`cond`）之差按引导系数 $w$ 放大（$\hat{\epsilon} = \epsilon_\varnothing + w(\epsilon_c - \epsilon_\varnothing)$），以增强提示词、音频或图像对齐度的方法。
- **时间因果 3D 卷积（`CausalConv3d`）与周期性激活（`SnakeActivation`）**：
  - **`CausalConv3d`**：在视频 3D VAE（`Wan-VAE`·`CogVideoX`·`Sora`）中仅于时间轴 `T` 的过去（左侧）方向填充 `(kT - 1)`，防止输出帧 `t` 引用未来帧 `> t`。
  - **`SnakeActivation`**：形如 $x + \frac{1}{\alpha}\sin^2(\alpha x)$ 的周期激活函数，可在语音与音乐波形声码器（`BigVGAN`·`DAC`）中稳定还原高频周期信号。
- **可微 3D 表示（`3D Gaussian Splatting` 与 `HashGrid NeRF`）**：
  - **`3DGS`（3D Gaussian Splatting）**：用数万至数百万个 3D 高斯椭球（位置、协方差、不透明度、球谐颜色）表示场景，通过 **EWA（Elliptical Weighted Average）投影** 投射到 2D 屏幕，再经从前到后的 alpha 混合完成可微光栅化。
  - **`HashGrid NeRF`（Instant-NGP）**：在多分辨率网格角点上对 3D 坐标 $(x,y,z)$ 执行空间哈希查表（`(x·p1 ^ y·p2 ^ z·p3) mod T`）并三线性插值，再由轻量 MLP 与体积分还原颜色与密度。
- **`SE(3)` 等变性（Equivariance）/ 不变性（Invariance）与刚体帧（`Rigid3D`）**：三维空间的旋转与平移群称为 **`SE(3)`**。在分子与蛋白质结构预测（`AlphaFold2/3`·`NequIP`·`MACE`）中，整体旋转/平移坐标时标量预测保持不变（**不变**），而向量预测同步旋转（**等变**），方能满足物理一致性。
- **消息传递（`GNN`）与傅里叶神经算子（`FNO2D`）**：
  - **`GNN`**：在非结构化图上汇聚邻居节点与边特征（`index_select` → `scatter_add_dim`）以更新节点表示（`GATv2`·`GraphSAGE`·`GIN`·`MPNN`·`R-GCN`）。
  - **`FNO2D`**：利用 2D FFT 在频域执行卷积，以分辨率无关的方式学习偏微分方程（PDE）等连续物理场。

---

## 2. 面临的问题与 SynOP 的领域统一思路

实际深度学习流水线往往不止文本 LLM。当同时处理多模态生成（视频+音频+图像）、3D 场景重建（Unity/UE5 嵌入）、结构生物学/分子模拟和图推荐时，传统生态通常需要**为每个领域单独编译 C++/CUDA 扩展（diff-gaussian-rasterization、tiny-cuda-nn、PyG、torchaudio、OpenFold）**，导致张量分配器、自动微分磁带、LoRA 适配器与部署 ABI 在各领域之间相互割裂。

为此，SynOP 固定**核心三契约（`DenseTensor` + `PortModule` + `ParamOverlay`）**，将所有非 LLM 领域统一构建在同一套 Layer-1 算子、内存池与自动微分边界之上。

| 领域 | SynOP crate · 模块 | 核心原语 | 执行路径（CPU / CUDA） |
| :--- | :--- | :--- | :--- |
| **图像 · 视频生成** | `synop-nn` (`diffusion_flow.rs`, `multimodal_gen.rs`) | `NoiseFlowScheduler`（DDPM/DDIM/Rectified Flow）、`ConditionedDiTBlock`、`MMDiTBlock`、`CausalConv3d`、`PatchEmbed3d`/`Unpatchify3d`、`ConvTranspose3d`、`cfg_combine`/`multi_cfg_combine` | **`MMDiT`·`CausalConv3d`·`PatchEmbed3d`·`CFG` 0-D2H 设备常驻**；`ConvTranspose3d` 多核线程池 |
| **音频 · 语音 · AV 同步** | `synop-audio` + `multimodal_gen.rs` | `ConformerBlock`、`RnntTransducerModel`、`ResidualVectorQuantizer`（RVQ）、`FsqQuantizer`、`ConvTranspose1d`、`SnakeActivation`、`AudioVisualSyncBlock`、`STFT`/`LogMel`/`MFCC` | **`Conformer`·`RNN-T Joint`·`ConvTranspose1d`·`Snake`·`AVSync` 0-D2H 设备常驻**；`RVQ`/`FSQ` 多核并行 |
| **视觉骨干** | `synop-vision` (`blocks.rs`, `ops.rs`) + `spatial_attn.rs` | `ConvNeXtBlock`、`SwinTransformerBlock`、`SwinWindowAttention`、`AxialAttention`、`VitVisionBlock`、`MbConvBlock`、`FPN`、`DeformConv2d`、`MSDeformAttn`、`RoIAlign`、`NMS` | **`synop-vision/blocks.rs` 整体 0-D2H 设备常驻**；`MSDeformAttn` 内置解析反向传播 |
| **3D · 可微渲染** | `synop-3d` (`gs3d.rs`, `nerf.rs`, `pointnet.rs`) + `specialized.rs` | `GaussianSplat3dScene`（EWA 投影+alpha 合成）、`InstantNgpNerfModel`（多分辨率 `HashGrid`）、`PointNet2SetAbstraction`、`Conv3d`、`SubmanifoldSparseConv3d`（`VoxelRulebook`） | `domains/rendering.rs` + `Conv3d` + `SparseConv3d` CPU/CUDA 内核 + 解析反向传播 |
| **蛋白质折叠 · `SE(3)` 几何** | `synop-nn` (`bio_attn.rs`, `specialized.rs`) | `Rigid3D`、`InvariantPointAttention`（`IPA`）、`TriangleMultiplicativeUpdate`、`TriangleAttention`、`fape_loss`、`EquivariantTpLayer`（$Y_{lm}$ $l=0,1,2$ + Clebsch-Gordan TP） | **`TriangleMult`·`TriangleAttn`·`EquivariantTpLayer` 0-D2H 设备常驻**；`IPA` 多核并行并验证 `SE(3)` 不变性 |
| **图网络 · 科学 ML · SNN** | `synop-nn` (`gnn.rs`, `scientific.rs`, `snn.rs`) | `GatV2Conv`、`GraphSageConv`、`GinConv`、`MpnnEdgeConv`、`RGcnConv`、`GraphTransformerGpsBlock`、`Fno2dBlock`、`TttLinearBlock`、`AelifSpikingBlock`、`SpikformerBlock` | **`GIN`·`MPNN`·`R-GCN`·`GraphSAGE(Sum/Mean)` 0-D2H 设备常驻**；`FNO2D` 2D FFT 内核 |

---

## 3. 核心结构

:::cards
@card [多模态生成栈] `diffusion_flow.rs` · `multimodal_gen.rs`
组合 `NoiseFlowScheduler`（Philox4x32 确定性噪声 + DDPM/DDIM/Rectified Flow）与 `MMDiTBlock`·`AudioVisualSyncBlock`·`CausalConv3d`·`PatchEmbed3d`·`ConvTranspose1d`·`SnakeActivation`，在同一框架内构建图像、视频、音频生成骨干。

@card [可微 3D 与渲染案例] `synop-3d` · `domains/rendering.rs`
无需外部 C++ 扩展，直接以 `#![forbid(unsafe_code)]` Rust + CUDA 内核运行 `GaussianSplat3dScene`（EWA 投影、深度排序、分块 alpha 混合、自适应致密化/裁剪）与 `InstantNgpNerfModel`（多分辨率 `HashGrid` + 体积分），可直接嵌入 Unity、UE5 与移动端。

@card [蛋白质与 `SE(3)` 几何栈] `bio_attn.rs` · `EquivariantTpLayer`
通过基于刚体帧 `Rigid3D` 的 `InvariantPointAttention`（`IPA`）和 `fape_loss`、基于批量 GEMM 的 `TriangleMultiplicativeUpdate`·`TriangleAttention`，以及球谐 + Clebsch-Gordan `EquivariantTpLayer`（CPU/CUDA/Autograd）支持 3D 分子与蛋白质模型。

@card [统一扩展契约] `PortModule` · `TensorPacket` · `ParamOverlay`
所有领域块共享同一个 `DenseTensor` 内存池、基于名称的 `TensorPacket` 端口以及 `ParamOverlay`（LoRA/量化非侵入注入），跨领域多模态互联无需额外适配层。
:::

```mermaid
flowchart TD
    subgraph CORE["统一核心契约 (Layer 0~3)"]
        DT["DenseTensor + CachingAllocator + Philox4x32"]:::copper
        PM["PortModule (TensorPacket) + ParamOverlay (LoRA/Quant)"]:::copper
        L1["Layer-1 并行内核: sdpa · matmul · conv1d/2d/3d · permute_nd · scatter_add_dim"]:::copper
    end

    subgraph GEN["多模态生成（图像 · 视频 · 音频）"]
        MM["MMDiTBlock · ConditionedDiTBlock · NoiseFlowScheduler"]:::teal
        VID["CausalConv3d · PatchEmbed3d · AudioVisualSyncBlock"]:::teal
        AUD["Conformer · RNN-T · RVQ/FSQ · ConvTranspose1d · Snake"]:::teal
    end

    subgraph PHYS["3D · 几何 · 图 · 科学计算"]
        R3D["synop-3d: 3DGS (EWA) · HashGrid NeRF · SparseConv3d"]:::teal
        BIO["bio_attn.rs: IPA (SE(3)) · Triangle · EquivariantTp"]:::teal
        GNN["gnn.rs · scientific.rs: GATv2/GIN/R-GCN · FNO2D · TTT"]:::teal
    end

    DT & PM & L1 --> MM & VID & AUD
    DT & PM & L1 --> R3D & BIO & GNN
```

---

## 4. 与传统方案的差异

:::compare
@col bad 按领域碎片化的 C++/CUDA 扩展生态
- 视频 DiT（`diffusers`）、音频（`torchaudio`）、3DGS（`diff-gaussian-rasterization`）、NeRF（`tiny-cuda-nn`）、GNN（`PyG`）、蛋白质（`OpenFold`）各需单独构建和锁定 C++/CUDA 扩展版本。
- 不同框架间张量格式、内存池与随机数生成器各不相同，多模态拼接时伴随拷贝开销与可复现性破坏。
- 难以将 3DGS、音频、视频模型直接嵌入游戏引擎（Unity/UE5）或 JVM/C# 环境。

@col good SynOP 单一核心 + 模块化领域扩展
- 视觉、音频、视频生成、3D 渲染（`3DGS`/`NeRF`）、蛋白质 `SE(3)` 与 GNN 共享**单一 `DenseTensor` + `CachingAllocator` + `Philox4x32`**。
- 无需构建外部 C++ SDK，仅凭纯 Rust 与运行时 `dlopen` GPU 内核即可编译与部署。
- 通过同一套 C99 ABI 防火墙，除 Python 外还可直接在 **C++20、C#/Unity、Java 23、TypeScript** 中执行同样的生成与领域模块。
:::

---

## 5. 执行流程与 6 种开发语言集成

:::steps
#### 1. 搭建各模态编码器与分块化
图像通过 `PatchEmbed2d` / `ConvNeXtBlock`，视频通过 `CausalConv3d` + `PatchEmbed3d`（同步输出 `3D M-RoPE` 坐标），音频通过 `LogMelFrontend` / `ConformerBlock` / `RVQ`·`FSQ`，3D 与分子通过 `HashGrid` / `SubmanifoldSparseConv3d` / `Rigid3D` 投影至统一的 `DenseTensor` 空间。

#### 2. 骨干融合与生成调度执行
图像/视频/音频生成使用 `NoiseFlowScheduler`（Rectified Flow/DDIM）+ `MMDiTBlock` + `AudioVisualSyncBlock` + `cfg_combine`；蛋白质结构预测使用 `TriangleMultiplicativeUpdate` + `TriangleAttention` + `InvariantPointAttention`。

#### 3. 解码器与可微渲染/合成
视频潜张量经 `Unpatchify3d` + `ConvTranspose3d` 还原，音频潜序列经 `ConvTranspose1d` + `SnakeActivation` 合成，3D 场景经 `GaussianSplat3dScene::render_camera`（3DGS）或 `InstantNgpNerfModel`（HashGrid NeRF）渲染出最终输出。

#### 4. 在 6 种开发语言中调用同一模块
`MMDiTBlock`、`AudioVisualSyncBlock`、`CausalConv3d`、`ConvTranspose1d`、`SnakeActivation`、`SwinWindowAttention`、`AxialAttention`、`TriangleAttention`、`TriangleMultiplicativeUpdate`、`InvariantPointAttention` 这 10 种模块已在 **Rust · Python(`synop.nn`) · TypeScript(`synop-node`) · C99(`synop_c_nn.h`) · C++20(`synop/nn.hpp`) · C#/Unity(`SynOP.Nn`) · Java 23(`rs.synop.nn.AttentionModules`)** 全部 6 种开发语言中暴露并完成验证。
:::

---

## 6. 当前限制与注意事项

- **3DGS/NeRF 及部分辅助算子的主机边界**：`synop-compute::domains::rendering` 中已实现 3DGS 光栅化、HashGrid 编码与体渲染的 CUDA 内核，但上层封装（`synop-3d/src/gs3d.rs`、`pointnet.rs`）的相机预处理与致密化（`densify_and_prune`）部分区间仍会经过主机 CPU 路径。
- **尚未拆分专用 CUDA 内核的条目**：`MMDiTBlock`、`AudioVisualSyncBlock`、`CausalConv3d`、`ConvTranspose1d`、`SnakeActivation`、`ConformerBlock`、`RNN-T Joint`、`TriangleMult/Attn`、`GIN`/`MPNN`/`R-GCN` 均以 0-D2H 设备常驻路径（CUDA + 多核 CPU）运行。而 `ConvTranspose3d`、`InvariantPointAttention`（`IPA`）、`MSDeformAttn`、`RVQ`/`FSQ` 目前基于多核 CPU 线程池运行，尚未单独实现融合 CUDA 内核。
- **部分 3D/生成辅助函数的 FFI 范围**：`ConvTranspose3d`、`PatchEmbed3d`/`Unpatchify3d`、`MSDeformAttn`、`fape_loss` 目前仅限 Rust `synop-nn` 使用，尚未添加其他语言的 FFI 封装。

---

:::details 实现规范（核心公式：Rectified Flow · Snake · SE(3) IPA/FAPE · 3DGS EWA · HashGrid）
**1. Rectified Flow 与多条件 CFG（`diffusion_flow.rs` · `multimodal_gen.rs`）**：

$$
x_t = (1 - t)\,x_0 + t\,\epsilon, \qquad v_\theta(x_t, t) \approx \epsilon - x_0
$$

$$
\hat{v} = v_\varnothing + \sum_{k} w_k\,(v_{c_k} - v_\varnothing)
$$

**2. 音频声码器 Snake 激活（`multimodal_gen.rs`）**：

$$
\operatorname{Snake}_\alpha(x) = x + \frac{1}{\alpha}\sin^2(\alpha x)
$$

**3. 蛋白质折叠 `SE(3)` 不变 FAPE 损失（`bio_attn.rs`）**：

$$
\mathcal{L}_{\text{FAPE}} = \frac{1}{N M} \sum_{i=1}^{N}\sum_{j=1}^{M}
\frac{\min\!\left(\left\| T_{\text{pred}, i}^{-1}(x_{\text{pred}, j}) - T_{\text{true}, i}^{-1}(x_{\text{true}, j}) \right\|_2,\; d_{\text{clamp}}\right)}{Z}
$$

**4. 3D Gaussian Splatting EWA 投影与 alpha 合成（`synop-3d` · `domains/rendering.rs`）**：

$$
\Sigma_{3D} = R\, S\, S^\top R^\top, \qquad
\Sigma_{2D} = J\, W\, \Sigma_{3D}\, W^\top J^\top + \epsilon I
$$

$$
C = \sum_{i=1}^{K} c_i\,\alpha_i \prod_{j=1}^{i-1}(1 - \alpha_j), \qquad
T_i = \prod_{j=1}^{i-1}(1 - \alpha_j)
$$

**5. Instant-NGP 多分辨率空间哈希（`HashGrid`, `domains/rendering.rs`）**：

$$
h(x, y, z) = \bigl((x \cdot \pi_1) \oplus (y \cdot \pi_2) \oplus (z \cdot \pi_3)\bigr) \bmod T,
\qquad \pi_1 = 1,\; \pi_2 = 2{,}654{,}435{,}761,\; \pi_3 = 805{,}459{,}861
$$
:::
