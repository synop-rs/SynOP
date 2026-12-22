# 多模态生成与领域扩展架构

:::tldr
- **目标** | 了解 SynOP 如何在统一的 `DenseTensor` + `PortModule` + `ParamOverlay` 核心之上集成视觉（`synop-vision`）、音频（`synop-audio`）、图像/视频/音频生成（`MMDiTBlock`、`CausalConv3d`、`AudioVisualSyncBlock`、`ConvTranspose1d`、`SnakeActivation`）、可微 3D 渲染（`3DGS`、`HashGrid NeRF`）、蛋白质 `SE(3)` 几何（`IPA`、`TriangleAttention`）与 GNN。
- **路径** | 模态编码器 -> 核心主干（`MMDiTBlock` / `NoiseFlowScheduler` / `IPA` / `GNN`）-> 解码器与可微渲染器（`3DGS` / `HashGrid NeRF`）
- **保证** | `#![forbid(unsafe_code)]`、零外部 C++ SDK、核心路径零 D2H 设备驻留，并覆盖 6 种编程语言的统一 ABI。
:::

---

## 1. 两种互补的神经渲染模型

神经 3D 场景需要在训练表示、查询成本与运行时部署体积之间取得平衡。`synop-3d` 在零外部依赖和 `#![forbid(unsafe_code)]` 约束下并行提供这两大旗舰范式。

**3D Gaussian Splatting（3DGS）** 存储显式的各向异性 3D 高斯点云，投影为 2D 椭圆后从前向后合成。**Instant-NGP NeRF** 则将隐式辐射场存储在紧凑的多分辨率空间哈希表中，并由 2 层 MLP 解码。

:::cards
@card [3DGS] `GaussianSplat3dScene`（`gs3d.rs`）
保存可学习的 `means3d [N, 3]`、`log_scales [N, 3]`、`quats_wxyz [N, 4]`、`sh_dc [N, 3]` 与 `opacity_logits [N]`。实现 `render_camera`、`backward_raster` 以及基于 `densify_and_prune` 的自适应密度控制。

@card [EWA + 光栅化] 投影与 Alpha 合成（`rendering.rs`）
`gaussian_3d_project_splats` 使用 EWA 仿射线性化投影 3D 协方差，并基于 IEEE-754 `f32::total_cmp` 进行深度排序。`gaussian_splat_rasterize_fwd`/`bwd` 在 CUDA NVRTC（`synop_gaussian_splat_rasterize_fwd_f32`）或 CPU 并行行块上执行从前向后的 Alpha 混合。

@card [HASHGRID] `HashGridConfig`（`rendering.rs`）
将 $[0, 1]^3$ 内的 3D 坐标跨 `num_levels`（默认 `8`）层几何网格映射至 `[L, T, F]` 表格（默认 `table_size = 4096`，`feat_dim = 2`）。使用确定性素数异或哈希执行三线性角点插值。

@card [NERF] `InstantNgpNerfModel`（`nerf.rs`）
将 `hash_table [L, T, F]` 与 `mlp_fc1`（ReLU）及 `mlp_out`（`[sigma_raw, r, g, b]`）组合。使用 softplus 密度、sigmoid RGB 与可微发射-吸收体渲染积分（`nerf_volume_render_fwd_tensor` / `nerf_volume_render_bwd`）。
:::

```mermaid
flowchart TD
    subgraph GS["3D Gaussian Splatting（gs3d.rs）"]
        GPARAM["means3d, log_scales, quats_wxyz<br/>sh_dc, opacity_logits"]:::copper
        EWA["gaussian_3d_project_splats()<br/>EWA Sigma_2D = J W Sigma_3D W^T J^T + 0.3 I"]:::teal
        RAST["gaussian_splat_rasterize_fwd/bwd()<br/>从前向后 Alpha + T &lt; 1e-4 早停"]:::teal
    end

    subgraph NGP["Instant-NGP HashGrid NeRF（nerf.rs）"]
        COORDS["射线采样坐标 [N, 3]，范围 [0, 1]^3"]:::copper
        HASH["hash_grid_encode_fwd/bwd()<br/>多分辨率三线性 + ngp_spatial_hash"]:::teal
        MLP["mlp_fc1 (ReLU) -&gt; mlp_out<br/>softplus(sigma), sigmoid(RGB)"]:::teal
        VOL["nerf_volume_render_fwd/bwd()<br/>发射-吸收积分"]:::teal
    end

    subgraph OUT["共享纯 Rust 输出"]
        IMG["RGB 图像、深度、透射率<br/>零外部 crate（#![forbid(unsafe_code)]）"]
    end

    GPARAM --> EWA --> RAST --> IMG
    COORDS --> HASH --> MLP --> VOL --> IMG
```

---

## 2. 核心数学：EWA 投影、Alpha 混合与空间哈希

在 3DGS 中，**椭圆加权平均（Elliptical Weighted Average，EWA）**泼溅通过视图旋转 $W$ 与透视雅可比 $J$ 投影每个 3D 协方差 $\Sigma_{3D}$，并加上 `0.3 I` 低通滤波器以防止亚像素混叠：

$$
\Sigma_{2D} = J W \Sigma_{3D} W^\top J^\top + 0.3 I
$$

在从前向后的光栅化过程中，每个泼溅计算其 2D 圆锥指数 $p = -\frac{1}{2}(a\,\Delta x^2 + 2b\,\Delta x\Delta y + c\,\Delta y^2)$，跳过超出 $[-20, 0]$ 或 $\alpha < 1/255$ 的泼溅，将 $\alpha$ 裁剪至 $\le 0.99$，并在剩余透射率低于 $10^{-4}$ 时提前终止：

$$
C = \sum_i T_i \alpha_i c_i + T_{\text{rem}} c_{\text{bg}}, \qquad
T_{i+1} = T_i (1 - \alpha_i)
$$

在 Instant-NGP 中，第 $l$ 层计算分辨率 $N_l = \lfloor N_{\text{base}} \cdot b^l \rfloor$，将立方体八个角点 $(x, y, z)$ 哈希进大小为 $T$ 的扁平表，并对其特征向量做三线性插值：

$$
h(x, y, z) = (x \oplus 2654435761\,y \oplus 805459861\,z) \bmod T
$$

:::compare
@col bad 笨重的 Python + 自定义 C++/CUDA 扩展
- 仅为了渲染一帧就要拉取 PyTorch、`nvcc`、`ninja` 与平台特定 wheel 工具链。
- 在缺少 Python 的 Unity、Unreal Engine 5、iOS、Android 或 Web 目标上崩溃或无法构建。
- 训练与引擎代码库分离，导致检查点与运行时输出之间出现数值漂移。
- 排序时未经检查的 `NaN` 深度可能导致 Panic 或破坏泼溅顺序。

@col good 纯 Rust `synop-3d`（零外部 crate）
- 仅依赖工作区 crate（`synop-dtype`..`synop-nn`），在 `#![forbid(unsafe_code)]` 下编译。
- 无需 Python，直接经由 `synop-ffi` / C-ABI 嵌入 Unity、UE5、桌面游戏与移动应用。
- 在 CPU 线程或 CUDA NVRTC（`AUDIO_VISION_3D_CUDA_SRC`）上运行相同的解析前向/反向算子。
- 使用 IEEE-754 `f32::total_cmp` 对泼溅排序，并提供可失败的 `try_gaussian_3d_project_splats`。
:::

---

## 3. 为何纯 Rust 能直接嵌入 Unity、UE5 与移动端

游戏引擎和移动应用以原生 C/C++ 插件交付，对二进制体积、安全性与交叉编译有着严格要求。嵌入 Python 解释器或庞大的厂商 CUDA 构建流水线会破坏移动端打包，并带来数 GB 的运行时负担。

由于 `synop-3d` 零外部 crate 且零 `unsafe` 块，它可与 `synop-ffi` 一同干净地编译为小巧的原生库。同一套场景权重（`GaussianSplat3dScene` 或 `InstantNgpNerfModel`）可在开发机 CPU、移动设备与 CUDA 工作站上确定性地运行。

:::steps
#### 1. 显式实时场景选 3DGS，紧凑辐射场选 HashGrid NeRF
需要可编辑的点状图元及 `densify_and_prune` 自适应密度控制时，使用 `GaussianSplat3dScene`。需要在任意 3D 点查询定长哈希表 `[L, T, F]` 与微型 2 层 MLP 时，使用 `InstantNgpNerfModel`。

#### 2. 通过 `ComputeContext` 运行投影与渲染
在 CUDA 上下文中，`gaussian_splat_rasterize_fwd`、`hash_grid_encode_fwd` 与 `nerf_volume_render_fwd_tensor` 会从 `AUDIO_VISION_3D_CUDA_SRC` 编译并启动 NVRTC 内核。在 CPU 上下文中，它们无需修改调用方代码即可执行并行分块循环。

#### 3. 注意当前光栅化器的执行模型
在当前的 `synop-compute::domains::rendering` 内核中，`synop_gaussian_splat_rasterize_fwd_f32` 在深度排序后的泼溅列表上启动一维像素并行网格 `(height * width).div_ceil(256)`（尚未采用共享内存 2D 分块分箱），从而在中小型场景下保持内核简洁且易于移植。

#### 4. 使用解析反向传播进行训练或微调
直接调用 `backward_raster`、`backward_hash_grid` 与 `backward_volume_render`，即可获得泼溅参数、哈希表条目、密度与颜色的精确梯度。
:::

---

## 4. 模块与配置参考

:::details `synop-3d` 公开 API 与 `HashGridConfig` 默认值
| 符号 | 模块 | 职责 / 默认值 |
| :--- | :--- | :--- |
| `GaussianSplat3dScene` | `synop-3d::gs3d` | 保存 `means3d`、`log_scales`、`quats_wxyz`、`sh_dc`、`opacity_logits`；实现 `Module` 与 `PortModule`。 |
| `CameraIntrinsics` | `synop-3d::ops` | 针孔模型：`width`、`height`、`fx`、`fy`、`cx`、`cy`、`view_r: [f32; 9]`、`view_t: [f32; 3]`。 |
| `ProjectedSplatSet` | `synop-3d::ops` | 按深度排序的 `indices`、`means2d`、`conics`、`colors`、`opacities`、`depths`。 |
| `try_gaussian_3d_project_splats` | `synop-compute` | 可失败投影，遇到 `NaN`/`Inf` 输入或深度时返回 `Err(ComputeError::InvalidArgument)`。 |
| `InstantNgpNerfModel` | `synop-3d::nerf` | 组合 `hash_table [L, T, F]`、`mlp_fc1`（ReLU）与 `mlp_out`（4 个输出）。 |
| `HashGridConfig::default()` | `synop-3d::ops` | `num_levels: 8`、`table_size: 4096`、`feat_dim: 2`、`base_resolution: 8`、`per_level_scale: 1.5`。 |
| `ngp_spatial_hash` | `domains/rendering.rs` | 素数异或哈希：`(x ^ y.wrapping_mul(2_654_435_761) ^ z.wrapping_mul(805_459_861)) % table_size`。 |
| `PointNet2SetAbstraction` | `synop-3d::pointnet` | 3D 点云集合抽象层，配合 `ball_query_gpu` 与 `scatter_sum_gpu` 使用。 |
:::
