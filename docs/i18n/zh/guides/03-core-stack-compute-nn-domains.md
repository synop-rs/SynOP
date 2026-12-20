# 03 — 核心计算栈：HAL、计算、自动微分、神经网络与领域模块

:::tldr
- **目标** | 从 `synop-dtype` 出发，沿硬件 PAL、计算内核、分布式分片、SSA JIT、自动微分到各领域 Crate，全面掌握 SynOP 纯 Rust 数值内核。
- **路径** | 无环 DAG：基础层（`synop-dtype`、`synop-opschema`）→ Layer 0（`synop-hal`）→ Layer 1/1.5（`synop-compute`、`synop-dist`、`synop-graph`）→ Layer 2（`synop-tensor`、`synop-io`）→ Layer 3（`synop-autograd`、`synop-nn`、`vision`/`audio`/`3d`）。
- **保证** | 零外部运行时 Crate、硬件边界之上全面 `#![forbid(unsafe_code)]`，以及零循环重编译。
:::

---

## 1. 核心执行栈

SynOP 从裸机 `#![no_std]` 标量类型到多模态神经网络层强制维持严格无环的 Crate DAG。所有硬件 `unsafe` 代码均隔离在 `synop-hal` 与底层内核桥接内，修改 `synop-nn` 中的层绝不会触发底层重编译。

```mermaid
flowchart TD
    subgraph FND["基础层与硬件 PAL"]
        DTYPE["synop-dtype<br/>33 种 DType 与 26 种量化"]
        SCHEMA["synop-opschema<br/>63 核心算子 SSOT"]
        HAL["synop-hal<br/>13 行 PAL 与 6 种后端"]
        DTYPE --> HAL
        SCHEMA --> HAL
    end

    subgraph COMP_AUTO["计算、扩展与自动微分"]
        COMP["synop-compute<br/>分配器、FlashAttn、扫描"]
        DIST["synop-dist &amp; synop-graph<br/>DTensor/FSDP2 与 SSA JIT"]
        TIO["synop-tensor &amp; synop-io<br/>线性代数/稀疏与 Mmap IO"]
        AUTO["synop-autograd<br/>4 种微分模式与 12 优化器"]
        COMP --> TIO
        COMP --> AUTO
        DIST --> AUTO
        TIO --> AUTO
    end

    subgraph NN_DOM["神经网络与领域模块"]
        NN["synop-nn<br/>LLM、MoE、SNN 与 GNN"]
        VIS["synop-vision<br/>ViT、Swin、RoIAlign"]
        AUD["synop-audio<br/>STFT、Conformer、RVQ"]
        D3["synop-3d<br/>3DGS、HashGrid NeRF"]
        NN --> VIS
        NN --> AUD
        NN --> D3
    end

    HAL --> COMP
    HAL --> DIST
    AUTO --> NN
```

:::cards
@card [DTYPE] 逻辑类型与物理存储解耦
`synop-dtype` 将逻辑元素（33 种 `ScalarDType`）与 8 字节 `StorageFormat` 打包布局（`Dense`、`BlockQuantized`、`PackedSubByte`、`BitPacked1`、`CustomFloat`、`CustomQuant`）分离。内置确定性 `PhiloxRng`/`Philox4x32` 与拒绝 `NaN` 的新类型（`FiniteF32`..`LogProbF32`）。

@card [SSOT] 63 核心算子与 6 语言代码生成
`synop-opschema` 将横跨 14 个十六进制域段的 63 个算子固定在 64B 对齐的 `.rodata` `CORE_OP_TABLE` 与 7 KiB $O(1)$ `CORE_OP_SLOTS` 中，配合 `OpFlags(u64)`、`FiveAxisNumericPolicy` 与 ARM64 安全的 `SymDim`。`synop-xtask codegen` 同步生成 Rust、Python、TS、C99/C++20、C# 与 Java/Kotlin 产物。

@card [PAL] 13 行 OS 防火墙与零 OpenMP
`synop-hal::pal` 之外零 `#[cfg(target_os)]`。通过动态驱动加载（`DynamicLib`）、W^X JIT 页（`WxCodeBuffer`）、`ForkGuard`、无锁 `CpuWorkStealingPool`（无 `libgomp`/`libiomp5`）、`DenormalGuard` 与 24B `HalEventToken` 隔离所有操作系统与加速器。

@card [KERNELS] FlashAttn 1–4、量化与扫描
`ComputeContext` 组合 `ExecutionStream` 与 2 的幂次 `CachingAllocator`（`PooledBuffer`），提供自动分发的 FlashAttention 1–4（`wgmma`/`tcgen05`）、吸收式 MLA 分页注意力、26 种量化矩阵乘以及线性时间结合/SSM 扫描。
:::

---

## 2. 前向-反向训练步流程

每个训练步依次经过 `DenseTensor`、池化内核、反向模式 `Tape` 与 `VerifiedGrads`，确保任何单个 `NaN` 或 `Inf` 梯度都无法污染优化器动量。

```mermaid
sequenceDiagram
    autonumber
    participant User as 用户代码
    participant Tensor as DenseTensor
    participant Alloc as 分配器 / 内核
    participant Tape as AutogradTape
    participant VGrads as VerifiedGrads
    participant Opt as 优化器

    User->>Tensor: 构建输入与叶节点张量
    User->>Tape: tape.leaf(x) 与 forward_train()
    Tape->>Alloc: 启动融合内核 (PooledBuffer)
    Alloc-->>Tape: 输出张量 + VJP 上下文
    User->>Tape: mse_loss() 与 backward_from_loss()
    Tape-->>VGrads: GradStore 传入 try_from_slice()
    Note over VGrads: 在权重更新前拦截任何 NaN / Inf
    VGrads->>Opt: step_verified(params_mut, verified)
    Opt-->>User: 更新后的参数
```

:::steps
#### 1. 分配张量并注册叶节点
从设备无关的 2 的幂次 `CachingAllocator`（RAII `PooledBuffer`）分配 `DenseTensor` 缓冲区，并通过 `tape.leaf(...)` 将输入与参数挂载到新建的 `Tape` 上。

#### 2. 运行前向内核并记录 VJP 图
调用 `layer.forward_train(...)` 分发融合的 `synop-compute` 内核（`flash_attn_dispatch`、`rmsnorm`、`rope`、`swiglu`、`ssm_scan`），同时在 `Tape` 上记录轻量级反向闭包。

#### 3. 计算损失并求导
计算标量目标（`tape.mse_loss`）并调用 `tape.backward_from_loss(loss_id)` 填充 `GradStore`。按需配合 `clip_grad_norm_` 裁剪范数，或用 `GradScaler` 与 `GradAccumulator` 处理混合精度缩放与梯度累积。

#### 4. 通过 `VerifiedGrads` 闸门并步进优化器
使用 `VerifiedGrads::try_from_slice(&raw_grads)` 封装原始梯度并调用 `opt.step_verified(...)`（支持全部 12 种优化器及 `CosineWarmupScheduler`、`OneCycleLR` 等 9 种学习率调度器）。
:::

:::tabs group=lang
@tab [py] Python (synop.autograd + synop.nn)
```python
import synop
from synop import autograd, nn

x = synop.Tensor.from_list([1.0, 2.0, -1.0, 0.5, 0.25, -0.5], [2, 3])
target = synop.Tensor.from_list([2.0, -1.0, 0.5, 1.5], [2, 2])
layer = nn.Linear(3, 2, bias=True, seed=123)
w, b = layer.weight, layer.bias

opt = autograd.AdamW([w, b], lr=0.05, weight_decay=0.01)
sched = autograd.CosineWarmupScheduler(base_lr=0.05, min_lr=0.005, warmup_steps=2, total_steps=10)

for step in range(10):
    opt.set_lr(sched.lr_at(step))
    layer.set_weight(w); layer.set_bias(b)
    tape = autograd.Tape()
    tx = tape.leaf(x, requires_grad=False)
    ty, leaves = layer.forward_train(tape, tx)
    loss, loss_id = tape.mse_loss(ty, target)
    grads = tape.backward_from_loss(loss_id)
    _, clipped = autograd.clip_grad_norm([grads.get(leaves[0]), grads.get(leaves[1])], max_norm=1.0)
    w, b = opt.step([w, b], clipped)
```

@tab [rs] Rust (synop_autograd + synop_nn)
```rust
use synop_autograd::{AdamW, AdamWConfig, Optimizer, Tape, VerifiedGrads};
use synop_compute::ComputeContext;
use synop_nn::Linear;

fn train_step(ctx: &ComputeContext, layer: &mut Linear, opt: &mut AdamW, x: &DenseTensor, y: &DenseTensor) {
    let mut tape = Tape::new();
    let tx = tape.leaf(x.clone(), false);
    let (pred, param_leaves) = layer.forward_train(ctx, &mut tape, &tx).unwrap();
    let (_loss, loss_id) = tape.mse_loss(ctx, &pred, y).unwrap();
    let grads = tape.backward_from_loss(ctx, loss_id).unwrap();
    let raw_grads: Vec<_> = param_leaves.iter().map(|id| grads.get(*id).unwrap().clone()).collect();
    // VerifiedGrads guarantees zero NaN/Inf gradients ever reach parameter memory
    let verified = VerifiedGrads::try_from_slice(&raw_grads).expect("non-finite gradient!");
    opt.step_verified(ctx, layer.params_mut(), verified).unwrap();
}
```
:::

---

## 3. 即时执行 vs 静态编译图与精度权衡

动态控制流与调试场景选用即时 Tape 执行；热路径则下沉至 `synop-graph`，获得算子融合、无冒险静态内存规划与零预热 AOT 产物。

:::compare
@col a 即时 Tape（`synop-autograd`）
- **执行方式**：经 `ComputeContext` 直接 `Tier 0` 分发；处理动态分支、变长批次与 H-Net 路由，零 Guard 未命中开销。
- **4 种微分模式**：反向 `Tape`/`TrackedTensor`、前向 `DualTensor`/`jvp`/`HvpLinearOperator`/`kth_directional_derivative`、隐式 `ImplicitIftSolver`（DEQ/QP $O(1)$ 内存），以及 `NeuralOdeAdjoint`/`pinn_pde_derivatives`。
- **内存控制**：搭配二项 Revolve 激活重计算（长序列扫描 $O(\log T)$ 内存）。

@col b 静态 SSA 图（`synop-graph`）
- **4 阶段流水线**：`GraphTracer` → arena SSA `IrGraph` → `dce_pass` 与 epoch 作用域 `cse_pass` → `fusion_pass`/`general_fusion_pass`（`FusedAddRmsNorm`、`FusedBiasAct`、`FusedRegionIr`）→ `MemoryPlanner`（`StorageLoc::Slot(i)` + `PointsToAliasDb::verify_hazard_free()` 证明零 WAW/WAR 重叠）。
- **分层 JIT（`TieredJitEngine`）**：Tier 1 追踪重放（`GuardKey7Layer` / `SymbolicGuardCache`）；Tier 2 NVRTC + `CudaGraphService`（`GraphExecutor`）或 x86_64 AVX2 W^X JIT（`emit_x86_64_avx2_kernel`）。
- **零预热 AOT**：Tier 3（`JitTier::Tier3AotFrozen`）导出并加载带校验和的 `SYNPAOT3` 预编译二进制包。
:::

### 选择 FP8 与分块量化精度

| FP8 格式 | 位宽（E/M）与范围 | 默认用途 | 硬件 / 编解码说明 |
| :--- | :--- | :--- | :--- |
| **`F8E4M3FN`** | 4E / 3M，最大 `448.0`，无 Inf | 前向激活与权重 | NVIDIA Hopper/Blackwell 默认格式；额外尾数位保持困惑度。 |
| **`F8E5M2`** | 5E / 2M，最大 `57344.0`，IEEE Inf/NaN | 反向梯度（`dY`、`dX`） | 宽动态范围防止训练期梯度下溢。 |
| **`F8E8M0FNU`** | 8E / 0M，纯指数缩放 $2^{e-127}$ | 共享块指数（`MXFP4`/`6`/`8`） | OCP Microscaling 硬件中的纯移位指数加法。 |
| **`F8E4M3FNUZ` / `F8E5M2FNUZ` / `F8E4M3B11FNUZ`** | 无负零变体 | AMD CDNA3（MI300）、Graphcore/Gaudi | `Fp8Codec` 为全部 9 种 FP8 格式提供无分支 8 通道 SWAR NaN 检测。 |

分块量化缓冲区大小由 `StorageFormat::BlockQuantized(scheme).checked_byte_size(numel)`（底层为 `QuantBlockSpec` 与 `BlockAlignmentGuard`）以零运行时开销完成溢出与对齐校验：

$$
\text{Total Bytes} = \frac{N_{\text{params}}}{\text{block\_elements}} \times \left(\text{data\_block\_bytes} + \text{per\_block\_scale\_bytes}\right)
$$

---

## 4. 领域模块（`synop-nn`、`vision`、`audio`、`3d`）

切换标签页查看覆盖序列/LLM/SNN/GNN、计算机视觉、音频 DSP 与 3D 神经渲染的 Layer 3 神经网络构件。

:::tabs group=domain
@tab [nn] 核心 NN、LLM、SNN 与 GNN
- **注意力与序列**：`Linear`、`QuantizedLinearQ4_0`、`Embedding`、`RmsNorm`、`LayerNorm`、`GroupNorm`、`MultiHeadAttention`（MHA/GQA/MQA）、`UniversalAttention`（MHA/GQA/MQA/MLA + RoPE/ALiBi/Partial-RoPE）、`SparseAttentionBlock`（`AvgPoolCompressor`、`SoftmaxPoolCompressor`、`FpsL2KMeansCompressor`）、`LinearAttention`、`SsmBlock`、`TttLinearBlock`、`LlamaBlock`、`LoopedTransformerBlock`、`ConditionedDiTBlock`、`KvCache`。
- **MoE 与流形残差高速路**：`MoeLayer`、`UniversalMoeBlock`（`SharedExpertBranch`、`SwiGluExpertBank`、DeepSeek 风格 `AuxLossFreeBiasState`、`LatentBottleneckProjector`）；`StandardResidual`、`GatedResidualConnection`、`AttentionResidualConnection`、`HyperConnection`、`ManifoldHyperConnection`（$O(1)$ `RaonHelmertRadialProjector` 或 `SinkhornKnoppProjector`）。
- **记忆与投机解码**：`EngramMemoryBlock`（多头 N-gram 查找表）、`HNetBlock`（`DynamicChunkRouter`）、`DSparkConfidenceDrafter`、`DFlashBlockDiffusionDrafter`、`MtpDepthHead` / `MtpModuleChain`。
- **脉冲神经网络（`synop-nn::snn`）**：`LifNeuron`、`PlifNeuron`、`AlifNeuron`、`AelifNeuron`/`AelifSpikingBlock`（融合 `aelif_step`/`aelif_step_bwd`）、`IzhikevichNeuron`、零乘法 `BitPackedSpikeLinear`（`BitPackedWord` + `ActiveBitIter` + `bitpacked_spike_matmul`）、`SpikformerBlock`、$O(1)$ 内存 `EpropLinear` 与局部 `StdpSynapse`。
- **GNN 与科学计算（`synop-nn::gnn`、`specialized`、`scientific`）**：`GcnConv`、`GatV2Conv`、`GraphSageConv`、`GinConv`、`MpnnEdgeConv`、`RGcnConv`、`GlobalGraphPool`、`GraphTransformerGpsBlock`（基于 CSR `GraphBatch`）；E(3)/SE(3) `EquivariantTpLayer`（`spherical_harmonics_l012` + `e3_cg_tp`）；复数 `C64` `Fno2dBlock` / `SpectralConv1d` / `SpectralConv2d`。

```python
import synop
from synop import nn

# Step a Parametric LIF neuron with fast-sigmoid surrogate gradients & soft reset
plif = nn.PlifNeuron(4, init_beta=0.8, threshold=1.0, surrogate="fast_sigmoid", reset_mode="soft")
current_in = synop.Tensor.from_list([1.5, 0.2, 2.0, 0.0], [1, 4])
v_mem = synop.Tensor.zeros([1, 4])
spikes, v_next, _ = plif.step(current_in, v_mem)
assert spikes.tolist() == [1.0, 0.0, 1.0, 0.0]
```

@tab [vision] 视觉 (synop-vision)
零外部图像处理运行时依赖的纯 Rust `torchvision` + `timm` 等价实现。

| 类别 | 原语与模块 |
| :--- | :--- |
| **数据增强流水线** | `VisionTransforms`、`VisionPipeline`（裁剪、翻转、色彩抖动、归一化、Mixup、CutMix） |
| **检测与空间算子** | `roi_align_2d`、`nms_2d`、`box_iou_matrix`、`giou_loss_boxes`、`grid_sample_2d`、Swin `window_partition_2d` / `window_reverse_2d` |
| **骨干与颈部模块** | `PatchEmbed2d`、`VitVisionBlock`、`ConvNeXtBlock`、`SwinTransformerBlock`、`MbConvBlock`、`SqueezeExcite2d`、`FeaturePyramidNetwork`、`DeformConv2d`（`DCNv2–v4`） |

@tab [audio] 音频 DSP (synop-audio)
融合前端信号处理与神经语音/编解码层的纯 Rust `torchaudio` 等价实现。

| 类别 | 原语与模块 |
| :--- | :--- |
| **频谱与波形 DSP** | `stft` / `istft`、Slaney 与 HTK `LogMelFrontend`、`MfccFrontend`（+ $\Delta$/$\Delta\Delta$）、`GriffinLimVocoder`、Kaiser `SincResampler`、`MuLawCodec`、`SpecAugmentTransform` |
| **对齐与语音模型** | `rnnt_loss_fwd_bwd`（基于 `log_semiring_dp_scan`）、`ConformerBlock`、`RnntTransducerModel` |
| **神经音频编解码** | `ResidualVectorQuantizer`（RVQ）、`FsqQuantizer`（FSQ） |

@tab [3d] 3D / 3DGS / NeRF (synop-3d)
可微神经渲染、点云处理与稀疏 LiDAR 卷积；在 `GATE-07` 下所有空间坐标严格固定为 `F32`。

| 领域 | 核心结构体与内核 |
| :--- | :--- |
| **3D Gaussian Splatting** | `GaussianSplat3dScene`、可微 EWA 投影 + 分块光栅化器（前向/反向） |
| **Instant-NGP NeRF** | `InstantNgpNerfModel`、多分辨率 `HashGrid`、`nerf_volume_render_fwd` / `nerf_volume_render_bwd` |
| **点云处理** | 基于 `synop-tensor::sparse_spatial`（`ball_query`、`farthest_point_sampling`、`knn_search`、`radius_search`）的 `PointNet2SetAbstraction` |
| **稀疏 3D 体素** | 面向 LiDAR 感知的 `VoxelRulebook`、`SubmanifoldSparseConv3d` |
:::

---

## 5. 深度参考

:::details 26 种量化格式、33 种 ScalarDType 与 FP8 对照表
### 33 种按字节寻址的 `ScalarDType`（1 字节 NonZero-Niche 枚举）

| 分组 | 具体变体 | 字节宽度 | 主要用途 |
| :--- | :--- | :---: | :--- |
| **标准与扩展浮点** | `F16`、`BF16`、`TF32`、`F32`、`F64`、`F128` | 2, 2, 4, 4, 8, 16 | `BF16` LLM 权重/激活；`F32` 主权重、累加器与 `GATE-07` 3D 坐标；`F64`/`F128` 刚性 ODE/PDE。 |
| **复数类型** | `C32`、`C64`、`C128`、`C256` | 4, 8, 16, 32 | `SpectralConv1d`/`2d`、FFT/STFT 音频前端、`Fno2dBlock`。 |
| **9× FP8 格式** | `F8E4M3FN`、`F8E5M2`、`F8E4M3FNUZ`、`F8E5M2FNUZ`、`F8E8M0FNU`、`F8E5M3FNU`、`F8E3M4`、`F8E4M3`、`F8E4M3B11FNUZ` | 1 | Hopper/Blackwell/MI300 FP8 Tensor Core、延迟 amax 缩放、OCP MX 块指数。 |
| **布尔与整数** | `Bool`、`U8`、`I8`、`U16`、`I16`、`U32`、`I32`、`U64`、`I64`、`U128`、`I128` | 1–16 | 掩码、token ID、CSR/COO 索引、Philox 计数器、量化载荷。 |
| **仿射量化整数** | `QInt8`、`QUInt8`、`QInt32` | 1, 1, 4 | 逐张量/逐通道 INT8 推理与 INT32 累加暂存。 |
| **亚字节与紧缩存储** *（经 `StorageFormat`）* | `PackedSubByte(FP4_E2M1FN)`（`fp4_e2m1_x2`）、`BlockQuantized(Mxfp4E2M1 / Nvfp4E2M1)`、`BitPacked1`、`CustomQuant(CustomQuantId)`（`0x8000..=0xFFFF`） | 0.5B / 1 bit | Blackwell NVFP4/MXFP4（2 元素/字节）、64 位 `BitPackedWord` SNN 脉冲序列（64 脉冲占 8B）与外部扩展格式。 |

### 26 种一等 `QuantScheme` 与显存占用

| 系列 | 方案（`QuantScheme`） | 块几何（`elems → bytes`） | 等效 bpw | 7B 内存 | 70B 内存 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **GGUF 内联（13）** | `GgufQ4_0`、`GgufQ4_1`、`GgufQ8_0`、`GgufQ4_K`、`GgufQ5_K`、`GgufQ6_K`、`GgufQ2_K`、`GgufQ3_K`、`GgufIq1S`、`GgufIq2Xxs`、`GgufIq3Xxs`、`GgufIq4Nl`、`GgufIq4Xs` | `Q4_0`: 32 → 18B（`F16` 缩放）<br>`Q4_K`: 256 → 144B（`F16`+6b）<br>`Q6_K`: 256 → 210B<br>`Q8_0`: 32 → 34B（`F16` 缩放） | `Q4_0`: 4.50<br>`Q4_K`: 4.50<br>`Q6_K`: 6.56<br>`Q8_0`: 8.50 | 3.94 GB<br>3.94 GB<br>5.74 GB<br>7.44 GB | 39.4 GB<br>39.4 GB<br>57.4 GB<br>74.4 GB |
| **OCP MX 与 NVFP4（6）** | `Mxfp4E2M1`、`Nvfp4E2M1`、`Mxfp6E2M3`、`Mxfp6E3M2`、`Mxfp8E4M3`、`Mxfp8E5M2` | `MXFP4`: 32 → 16B + 1B `E8M0`<br>`NVFP4`: 16 → 8B + 1B `E4M3FN` + `F32` 缩放 | `MXFP4`: 4.25<br>`NVFP4`: 4.50<br>`MXFP6`: 6.25 | 3.72 GB<br>3.94 GB<br>5.47 GB | 37.2 GB<br>39.4 GB<br>54.7 GB |
| **仅权重量化与三值（7）** | `Nf4`、`AwqInt4`、`GptqInt4`、`BitNet158`、`BnbFp4`、`HqqInt4`、`HqqInt2` | `NF4`: 64 → 32B（两级缩放）<br>`AWQ`/`GPTQ`: 128 → 64B + `F16`<br>`BitNet158`: 128 → 32B（三值） | `NF4`: ~4.13<br>`AWQ/GPTQ`: ~4.25<br>`BitNet158`: ~2.25 | 3.61 GB<br>3.72 GB<br>1.97 GB | 36.1 GB<br>37.2 GB<br>19.7 GB |
:::

:::details 12 种融合优化器、4 种自动微分模式与分布式（`synop-dist`）
### 4 种微分模式（`synop-autograd`）

| 模式 | API 入口 | 开销特性 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **1. 反向模式 Tape** | `Tape`、`TrackedTensor`、`GradStore` | 标量损失对 $N$ 个参数仅 $O(1)$ 次反向遍历 | 标准深度学习（$N \gg 1$ 输入、1 个标量损失）；可搭配 `synop-graph` 激活重计算。 |
| **2. 前向模式 Dual / JVP / HVP** | `DualTensor`、`ForwardDualGuard`、`jvp`、`HvpLinearOperator`、`kth_directional_derivative` | 每个输入方向 $O(1)$；无需 $N \times N$ Hessian 即可精确求 $H \cdot v$ | 少输入多输出、Newton-CG/自然梯度、$k$ 阶方向导数。 |
| **3. 隐函数定理（IFT）** | `ImplicitIftSolver` | $O(1)$ 内存，与前向求解迭代次数无关 | DEQ、可微凸优化/QP 层、不动点物理求解器（$f(x^*, \theta) = 0$）。 |
| **4. 连续时间 Neural ODE 伴随** | `NeuralOdeAdjoint`、`pinn_pde_derivatives` | 连续时间 $[t_0, t_1]$ 上保持 $O(1)$ 内存 | 连续归一化流、流匹配轨迹、不规则时间序列、PINN。 |

### 全部 12 种内置优化器（均支持 `step_verified(VerifiedGrads<'_>)`）

| 优化器 | 状态 / 参数 | 核心机制 | 推荐场景 |
| :--- | :---: | :--- | :--- |
| **`Sgd`** | 1×（动量） | 重球 / Nesterov 动量 | 视觉 CNN（ResNet/ConvNeXt）、RL 策略基线。 |
| **`Adam`** | 2×（`m`、`v`） | 自适应一阶与二阶矩（耦合 L2） | 小模型、快速原型验证、RL Critic。 |
| **`AdamW`** | 2×（`m`、`v`） | 解耦权重衰减 | Transformer、Embedding、偏置与归一化层的通用默认选择。 |
| **`Muon`** | 1×（动量） | 5 步 Newton-Schulz 正交化（`muon_newton_schulz_5`） | LLM/ViT 预训练中的 2D 隐藏层矩阵（1D 参数配 `AdamW`）。 |
| **`Lion`** | 1×（`m`） | 基于符号的动量更新 | 大批次视觉/扩散模型；优化器状态显存减半。 |
| **`Lbfgs`** | $2m$ 历史 | 有限内存拟牛顿曲率估计 | PINN、隐式物理层、小规模科学拟合。 |
| **`Adafactor`** | $O(\sqrt{N})$ 分解 | 行/列分解二阶矩 | 显存受限的单卡 LLM 微调。 |
| **`RMSprop`** | 1×（`v`） | 梯度平方指数滑动平均 | RNN、非平稳在线 RL 价值头。 |
| **`Adagrad`** | 1×（`v`） | 累积梯度平方缩放 | 稀疏 Embedding 与推荐系统表。 |
| **`Adadelta`** | 2× | 量纲一致的滑动窗口更新 | 无需手动学习率的传统序列模型。 |
| **`RAdam`** | 2×（`m`、`v`） | 早期步方差修正 | 无预热的 Transformer 训练。 |
| **`NAdam`** | 2×（`m`、`v`） | Nesterov 前瞻 + Adam | 平滑的表格/NLP 收敛任务。 |

### 可组合 N 维并行（`synop-dist`）

`synop-dist` 动态加载 `libnccl.so.2`（`NcclCollectiveBackend`，测试用确定性 `InProcessCollectiveBackend`），并暴露 `DeviceMesh`（`init_device_mesh`、`submesh`、`flatten`）与 `DTensor`（`Placement::Shard(dim)`、`Replicate`、`Partial`）。每次集合通信均挂载飞行记录环形缓冲区与 SWAR NaN 载荷检测。

| 策略 | SynOP 原语 | 分片对象 | 通信模式 | 选用时机 |
| :--- | :--- | :--- | :--- | :--- |
| **FSDP2 (1D)** | `fully_shard` / `FullyShardedModel` | 权重、梯度、优化器状态 | 3 通道重叠 AllGather + ReduceScatter | 7B–70B 模型单层可放入单卡时的默认方案。 |
| **HSDP (2D)** | `("replicate", "shard")` 上的 `fully_shard` | 节点内分片，节点间复制 | NVLink AG/RS + 周期性节点间 AllReduce | 机间 IB/以太网慢于机内 NVLink 的多机集群。 |
| **张量并行 (TP)** | `ColwiseParallelLinear`、`RowwiseParallelLinear`、`TensorParallelMlp` | 矩阵乘隐藏维 | 每层 2× AllReduce | 单层/KV 超出单卡容量，或低延迟 NVLink 解码。 |
| **序列并行 (SP)** | 在 norm/dropout 处与 TP 组合 | TP 矩阵乘之外的序列维 | ReduceScatter + AllGather | 训练期始终与 TP 搭配以削减重复激活显存。 |
| **上下文并行 (CP)** | `RingAttentionCp`、`UlyssesAllToAllCp`、`MagiSparseCpEngine` | 注意力上的序列维 | 环形 KV P2P / 头-序列 AllToAll / 稀疏裁剪 | 长上下文训练（`32k–1M+` tokens）。 |
| **专家并行 (EP)** | `MoEAllToAllDispatcher`、`LatentMoEAllToAllDispatcher` | 跨 rank 分片 MoE 专家 | Token AllToAll 分发与聚合 | 稀疏 MoE（DeepSeek V3/V4、Mixtral、Qwen3-MoE，64–256 专家）。 |
| **流水线并行 (PP)** | `PipelineSchedule1F1B` | 跨节点切分层 | P2P 激活/梯度收发 | 百亿至千亿级模型跨多节点微批次训练。 |

```python
import synop
from synop import dist

# 2-rank in-process mesh (swap for NCCL across GPUs with identical API)
mesh = dist.DeviceMesh.in_process([2], ["tp"])
global_w = synop.Tensor.from_list([float(i) for i in range(16)], [4, 4])

# Shard row-wise across "tp" -> each rank owns a [2, 4] local shard
sharded = dist.distribute_tensor(mesh, global_w, [dist.Placement.shard(0)])
assert sharded.global_shape == [4, 4]
assert [s.shape for s in sharded.local_shards()] == [[2, 4], [2, 4]]
```
:::

:::details 注意力内核、扫描、线性代数、稀疏格式与 I/O（`synop-compute`、`synop-tensor`、`synop-io`）
### 注意力内核目录（`synop-compute`）

| 内核入口 | 适用场景 | 核心机制 |
| :--- | :--- | :--- |
| `flash_attn_dispatch` | 训练与 Prefill | 通过 `resolve_flash_attention_version` 自动选择分块 FA1/FA2、Hopper `wgmma` FA3（`flash_attn_fa3_hopper_wgmma_bf16`）或 Blackwell `tcgen05` FA4（`flash_attn_fa4_blackwell_tcgen05_bf16`）。 |
| `flash_attn_varlen` | 紧缩变长批次 | 通过累积偏移 `cu_seqlens` 执行零填充变长注意力。 |
| `paged_attention_splitk` | 长上下文 Decode | 跨非连续物理页在多个线程块间切分长 KV 序列。 |
| `absorbed_mla_paged_attention` | DeepSeek V2/V3/V4 MLA | 将 $W_{UK}$/$W_{UV}$ 吸收进 Q/O，直接在压缩潜变量 $c_{KV}$ 页上计算注意力（KV 显存减少 4–16×）。 |
| `block_diffusion_attn_fwd` | LLaDA / TiDAR / DFlash | 单遍因果前缀 + 双向块掩码（`BlockDiffMaskTag`）。 |
| `msa2_shared_kv_sparse_attn_fwd` | 超长稀疏上下文 | 在共享压缩 KV 页上执行两阶段 top-$k$ 块选择（`msa2_exp_free_block_score_topk`）。 |
| `cascade_merge_lse` | 前缀缓存与 Ring CP | 跨共享前缀 + 后缀或分布式分块精确合并 log-sum-exp（`LSE`）输出。 |

- **量化 GEMM 与基础原语**：`cuda_fp8_tensorcore_gemm_raw`、`cuda_nvfp4_tensorcore_gemm_raw`、`quant_matmul`（全部 26 种 `QuantScheme`）、`quantized_linear_q4_0`、`rmsnorm`、`layernorm`、`groupnorm`、`rope`、`partial_rope_fwd`、`swiglu`、`geglu`、`softmax`、`log_softmax`、`sum_dim`、`mean_dim`、`argmax_dim`、`cat_dim`、`stack_dim`、`permute_nd`、`where_select`。
- **时序与序列扫描**：串行融合 `ssm_scan`/`ssm_scan_bwd`（二项 Revolve $O(\log T)$ 检查点）、工作高效 `parallel_associative_scan`（Mamba-2 SSD、Gated DeltaNet、RWKV-7、`linear_attention_recurrence`、`ttt_linear_inner_step`），以及 `log_semiring_dp_scan`（CTC、RNN-T、CRF）。

### 线性代数与稀疏格式（`synop-tensor`）

- **稠密 BLAS 与求解器**：`einsum`（`EinsumSpec`）、FP8/MX `scaled_mm`、MoE `grouped_mm`、批处理 `ExactDecompositionEngine`、`KrylovIterativeSolver` 与 `RandomizedSpectralEngine`（CPU 与 `cuSOLVER`：Cholesky、SVD、`eigh`、LU/QR/三角 `solve`、`expm`、`muon_newton_schulz_5`）。
- **空间索引（`synop-tensor::sparse_spatial`）**：`knn_search`、`ball_query`、`radius_search`、`farthest_point_sampling`。

| 格式 | 结构体 | 适用负载 | 关键操作 |
| :--- | :--- | :--- | :--- |
| **CSR** | `CsrMatrix` | 按行切分的 SpMV/SpMM、GNN 消息传递 | `SpMM`、`scatter_reduce`、`scatter_softmax`（CPU 与 GPU） |
| **CSC** | `CscMatrix` | 按列稀疏求解与 CSR 转置 | 列聚集、稀疏 LU/Cholesky 分解 |
| **COO** | `CooMatrix` | 增量构图与边表导入 | 快速排序/归并为 CSR/CSC、`SDDMM` |
| **BSR** | `BsrMatrix` | 块稀疏注意力与 2:4 / 16×16 剪枝 | 分块 `SpMM` 与 `SDDMM` |

### 零 Pickle 检查点与 DataLoader（`synop-io`）

Pickle（`.pt`/`.pth`）在加载时会执行任意 Python 字节码，SynOP 严格禁用。`synop-io` 仅基于零拷贝 `MmapFile` 读取经边界校验的二进制格式：
- **Safetensors v1**（`load_safetensors`、`save_safetensors`、`serialize_safetensors_with_metadata`）：精确字节偏移校验与可选有限性检查。
- **GGUF v3**（`GgufFile`、`GgufWriter`）：直接 mmap 访问 `F32`、`F16`、`BF16`、`Q4_0`、`Q4_K`、`Q5_K`、`Q6_K`、`Q8_0` 与 `IQ2_XXS`，无需前置反量化拷贝。
- **无死锁 DataLoader**（`ParallelDataLoader` / `BatchPrefetchIter`）：确定性 epoch 洗牌（`SamplerKind`）、有界无锁预取队列，以及提前退出或 `Ctrl-C` 时的干净释放语义。
:::

:::details 13 行 OS PAL 与 6 种加速器后端（`synop-hal`）
### 13 行跨平台 OS PAL（`synop-hal::pal`）

| PAL 行 | 抽象 | Linux / macOS / Windows 保证 |
| :--- | :--- | :--- |
| **1–2. 虚拟内存与 `mmap`** | `OsPal::vm_reserve` / `mmap_readonly` | 页对齐保留/提交与零拷贝只读权重映射。 |
| **3. 大页 / THP** | `HugePagePolicy`、`THP_THRESHOLD_BYTES` | 启用 THP 提示（`MADV_HUGEPAGE` / 大页）降低 TLB 未命中。 |
| **4. W^X JIT 页** | `WxCodeBuffer` | 分配 `RW`、写入机器码、刷新指令缓存、切换为 `RX`（绝不出现 `RWX`）。 |
| **5. 亲和性与 NUMA** | `NumaNodeId`、`NumaSlabAllocator` | 将工作线程与内存 slab 固定到本地 NUMA 节点。 |
| **6. 驱动加载器** | `DynamicLib`、`DriverProbeSpec`、`LibrarySearchPolicy` | 经路径净化的运行时 `dlopen`/`LoadLibraryW`；零编译期厂商库链接。 |
| **7. 符号解析器** | `SymbolResolver`、`RawSymbolPtr` | 为 `libcuda`、`libcublasLt`、`libnccl`、`libamdhip64`、`libtpu` 提供类型安全 vtable 加载。 |
| **8. Fork 安全** | `ForkEpochStamp`（`ForkGuard`） | 追踪 PID 与 fork 代次，在 POSIX `fork()` 后快速失败。 |
| **9. 单调时钟** | `monotonic_now_ns` | 用于 SLA 追踪与性能剖析的纳秒单调时钟。 |
| **10. IPC 句柄** | `OsPal` IPC 原语 | 跨进程 CUDA/Vulkan/SHM 句柄传递，支撑分离式推理与集合通信。 |
| **11. 路径安全** | `PathNormalizer` | 拦截 `..` 目录穿越、符号链接逃逸与绝对路径覆写（ZIP-slip 防火墙）。 |
| **12–13. 能力探测** | `IsaCapabilityProbe`、`OsPal` 环境守卫 | 安全的 CPUID/sysctl 特性检测与线程安全环境变量读取。 |

### 并行 CPU 与加速器配置（`synop-hal::cpu`、`synop-hal::accel`）

- **并行 CPU（零 OpenMP）**：`CpuWorkStealingPool`（Chase-Lev `WorkStealingDeque`）、`IsaCapabilityProbe` + `SimdKernelVTable`（AVX2+FMA+F16C、AVX-512、ARM NEON、Scalar、BLIS 6×16 `blis_gemm_f32`）、RAII MXCSR `DenormalGuard` 与 `NumaSlabAllocator`。
- **跨设备同步**：24 字节零填充 POD `HalEventToken` `(device, stream_id, stream_gen, event_id, flags)` 无互斥锁地在 CUDA、Metal 与 CPU 流间移交缓冲区。

| 后端 | 硬件覆盖 | 关键能力 |
| :--- | :--- | :--- |
| **NVIDIA CUDA** | `SM70`..`SM121`（Volta → Blackwell DC `SM100` / WS `SM120`） | 运行时 `libcuda`/`libnvrtc`/`libcublasLt`/`libcufft`；Hopper `wgmma` 与 Blackwell `tcgen05`+TMEM（`GpuArchProfile`）；私有池 `CudaGraphService`；`CudaVmmService`；`CudaGreenContextCarveout`。 |
| **AMD ROCm / HIP** | CDNA2/3（MI250/MI300）、RDNA3/4 | 动态 `libamdhip64` + `libhiprtc`（`HiprtcCompiler`），原生 FNUZ FP8。 |
| **Apple Metal** | M1/M2/M3/M4 Apple Silicon | UMA 4 级零拷贝主机/GPU 缓冲区、3 级 AOT Metallib 缓存、`MTLSharedEvent`。 |
| **Vulkan 1.3** | 桌面端、Android、嵌入式 GPU | SPIR-V 计算着色器、存储缓冲区、`VkFence` 与 Timeline Semaphores。 |
| **Google TPU（`PJRT`）** | Cloud TPU v4/v5e/v5p/v6e | 直连 OpenXLA PJRT C API（`libtpu.so` / `PJRT_PLUGIN_PATH`、`PjrtProgram`）。 |
| **边缘 NPU 与 OOT** | 自定义 NPU、神经形态芯片 | 面向树外设备的开放 `HalDeviceRegistry`（`DeviceKind::OOT_BASE`）。 |
:::

:::details 快速验证清单（基础层 → Layer 3）
修改数据类型、内核、自动微分或领域 Crate 后，运行以下 CPU 隔离命令：

```bash
# 1. Verify SSOT 6-language OpSchema codegen & no_std dtype invariants
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
CUDA_VISIBLE_DEVICES= cargo test -p synop-dtype -p synop-opschema

# 2. Verify HAL PAL, compute kernels, graph JIT/SYNPAOT3, and autograd/NN
CUDA_VISIBLE_DEVICES= cargo test -p synop-hal -p synop-compute -p synop-graph -p synop-autograd -p synop-nn

# 3. Verify Python E2E parity for Layers 0–3
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/test_foundation.py tests/python/test_hal.py \
  tests/python/test_layer1.py tests/python/test_layer2.py tests/python/test_layer3.py
```
:::

---

**下一步**：前往 [04 — 模型与高吞吐推理服务](04-models-and-serving.md)，了解如何将 Layer 3 模块组装为 31+ 模型架构，并部署连续批处理、分页 KV 缓存、前缀基数树与投机解码。
