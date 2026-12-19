# 03 — 核心技术栈：HAL、计算、分布式、JIT、自动微分、神经网络与多领域扩展

本指南介绍 SynOP 工作区的 **Foundation 至 Layer 3**——涵盖纯 Rust 数值底座、硬件抽象、图编译器、神经网络与科学智能（AI for Science）核心层。

---

## 1. Foundation 基础层（`no_std`，零外部 Crate 依赖）

### `synop-dtype`
- **33 种 `ScalarDType`**：`F64`、`F32`、`F16`、`BF16`、`F128`、`C64`、`C128`、`C256`、**9 种 FP8 格式**（`E4M3FN`、`E4M3FNUZ`、`E5M2`、`E5M2FNUZ`、`E4M3B11FNUZ`、`E8M0` 等）、`FP4`/`MXFP4`/`NVFP4`、有符号/无符号整数（`I8`..`I64`、`U8`..`U64`）、`Bool` 以及 `BitPacked1`（面向脉冲神经网络 SNN 的 1-bit 脉冲表示）。
- **26 种分块量化方案**：GGUF `Q4_0`、`Q4_1`、`Q4_K`、`Q5_0`、`Q5_K`、`Q6_K`、`Q8_0`、`IQ2`/`IQ3`/`IQ4`、`NF4`、`MXFP4`、`NVFP4`、`FP8` 分块缩放因子，并配有对齐校验的 `QuantLayoutDescriptor`。
- **基于计数器的 `PhiloxRng`** 与**领域数值新类型**（`FiniteF32`、`PositiveF32`、`LogProbF32`）。

### `synop-opschema` 与 `synop-xtask`
- **63 个核心算子（Core Ops）**固定存储于 `.rodata` 只读数据段（`CORE_OP_TABLE`），零堆内存分配，具备定长位标志 `OpFlags(u64)` 与五轴数值安全策略。
- **`synop-xtask codegen`**：在 `generated/` 目录下同步生成覆盖 **6 种语言**（Rust、Python、TypeScript、C99/C++20、C#、Java、Kotlin）的算子模式绑定。随时可通过 `cargo run -p synop-xtask -- codegen --check` 校验一致性。

---

## 2. Layer 0 — 硬件与操作系统抽象层（`synop-hal`）

- **13 行跨平台 OS PAL（`synop-hal::pal`）**：将 Linux、Windows 与 macOS 的底层差异（虚拟内存、`mmap`、W^X JIT 可执行内存、线程亲和性/NUMA、动态库加载、IPC 句柄传递、`ForkGuard`）统一封装于单一平台抽象层之后，PAL 之外零 `#[cfg(target_os)]`。
- **Parallel-CPU 后端**：零 OpenMP 依赖的 NUMA 感知线程池，配备无锁屏障、SIMD 分发（AVX2/AVX-512/NEON）以及 W^X JIT 执行支持。
- **加速器配置（Accelerator Profiles）**：
  - **NVIDIA CUDA（`SM70`..`SM121`）**：支持 Volta/Ampere、Hopper `wgmma`、Blackwell 数据中心（`tcgen05` + TMEM）、Blackwell 工作站（`SM120`），以及带私有内存池虚拟地址隔离的 CUDA Graph 捕获。
  - **AMD ROCm**、**Apple Metal**（UMA 四级零拷贝 + 三级 AOT Metallib）、**Vulkan**（时间线信号量 Timeline Semaphores）、**Google TPU**（`PJRT`）、**边缘 NPU**，以及**树外（Out-of-Tree，OOT）神经形态/定制设备**。
- 统一的 24 字节 `HalEventToken` 用于跨异构加速器的完成同步。

---

## 3. Layer 1 与 1.5 — 计算、分布式与图 JIT 编译

### `synop-compute`
- **注意力内核**：支持 FlashAttention 1–4 分发、变长（Variable-Length）FlashAttention、分页注意力 Paged Attention Split-K、吸收式 MLA 分页注意力（Absorbed MLA Paged Attention）、分块扩散注意力（Block Diffusion Attention）、稀疏 MSA-2 注意力以及级联 LSE 合并（Cascade LSE Merge）。
- **量化与低精度 GEMM**：原生 `FP8`、`NVFP4`、`MXFP4`、`NF4` 与 `Q4_0` 矩阵乘法内核，同时覆盖 `f32`/`bf16`/`f16` 矩阵乘法及一元/二元/广播/归约算子（`sum_dim`、`mean_dim`、`argmax_dim`、`cat_dim`、`stack_dim`、`permute_nd`、`where_select`、`softmax`、`log_softmax`、`rmsnorm`、`layernorm`、`groupnorm`、`rope`、`swiglu`、`geglu`）。
- **时序与序列扫描**：顺序融合扫描（支持 Binomial Revolve 梯度检查点）、`parallel_associative_scan`（Mamba SSD / Gated DeltaNet / RWKV-7 / TTT）以及对数半环（Log-Semiring）动态规划扫描。
- **科学与领域专用内核**：1D/2D FFT（`SpectralOps`）、可变形二维卷积（`DCNv2–v4`）、脉冲神经元内核（`LIF`/`PLIF`/`ALIF`/`AELIF`/`Izhikevich`）、`BitPacked1` 纯加法 `bitpacked_spike_matmul`、GNN 稀疏聚合、E(3)/SE(3) 球谐函数与 Clebsch-Gordan 张量积（`e3_cg_tp`），以及 3D 体渲染与点云算子。

### `synop-dist`
- **N 维 `DeviceMesh` 与 `DTensor`**：支持跨步/正交分片规约（`Shard`、`Replicate`、`Partial`）。
- **并行策略**：FSDP2 / HSDP（固定内存池槽位、三通道流重叠）、张量并行（TP）、序列并行（SP）、上下文并行（CP / `MagiSparse`）以及流水线并行（PP-1F1B）。
- **集合通信健康度**：内置飞行记录器环形缓冲区（Flight Recorder）及针对集合通信负载的 SWAR NaN 检测。

### `synop-graph`
- **SSA IR 与融合编译器**：支持算子融合、死代码消除（DCE）、内存规划以及分层 JIT / AOT 二进制缓存（`SYNPAOT3` 格式）。

---

## 4. Layer 2 — 独立张量库与零 Pickle IO

### `synop-tensor`
- **批量线性代数**：Cholesky 分解、SVD、对称特征值分解（`eigh`）、三角与线性方程组求解（`solve`）、矩阵指数（`expm`）以及 Newton-Schulz 正交化（为 `Muon` 优化器提供底层支撑）。
- **稀疏张量**：支持 `CSR`、`CSC`、`COO` 与 `BSR` 存储格式，内置稀疏-稠密矩阵乘法（`SpMM`）与采样稠密-稠密矩阵乘法（`SDDMM`）。

### `synop-io`
- **零 Pickle 模型格式**：基于内存映射（mmap）的 **Safetensors** 与 **GGUF v3** 读写器，具备严格边界与有限值校验——彻底杜绝任意代码执行风险。
- **并行 DataLoader**：无锁预取流水线（`BatchPrefetchIter`），支持确定性 epoch 洗牌与无死锁的释放语义。

---

## 5. Layer 3 — 自动微分、神经网络与多模态领域

### `synop-autograd`
- **4 种微分模式**：
  1. **反向模式计算带（Reverse-Mode Tape）**（支持激活检查点的标准反向传播）
  2. **前向模式对偶数 / JVP** 与 **Hessian-向量积（HVP）**
  3. **隐函数定理（IFT）**不动点微分
  4. **连续时间神经 ODE 伴随法（Adjoint）**与 $k$ 阶 PINN 导数

### `synop-nn`
- **12 种优化器**：`SGD`（含动量/Nesterov）、`Adam`、`AdamW`、`Muon`（Newton-Schulz 谱正交化）、`Lion`、`L-BFGS`、`Adagrad`、`Adadelta`、`RMSprop`、`RAdam`、`NAdam`、`Adafactor`——全部支持 `step_verified(VerifiedGrads<'_>)`。
- **现代序列与 Transformer 模块**：`Linear`、`QuantizedLinearQ4_0`、`Embedding`、`RmsNorm`、`LayerNorm`、`GroupNorm`、`Conv1d/2d/3d`、`DeformConv2d`、`MultiHeadAttention`（MHA/GQA/MQA）、`UniversalAttention`、`LinearAttention`、`SsmBlock`（Mamba）、`TttLinearBlock`、`LlamaBlock`、`LoopedTransformerBlock`、`MoeLayer` / `UniversalMoeBlock`（含 `AuxLossFreeBiasState`）、`HyperConnection` / `ManifoldHyperConnection`（`mHC-Raon`）、`EngramMemoryBlock`、`HNetBlock`、`ConditionedDiTBlock`、`KvCache`。
- **投机解码草稿模型（Speculative Decoding Drafters）**：`DSparkConfidenceDrafter`、`DFlashBlockDiffusionDrafter`、`MtpDepthHead`、`MtpModuleChain`。
- **全栈脉冲神经网络（SNN）**：`LifNeuron`、`PlifNeuron`、`AlifNeuron`、`AelifNeuron`、`AelifSpikingBlock`、`IzhikevichNeuron`、`SpikformerBlock`、`BitPackedSpikeLinear`、`EpropLinear`、`StdpSynapse`。
- **图神经网络（GNN）与等变网络层**：`GcnConv`、`GatV2Conv`、`GraphSageConv`、`GinConv`、`MpnnEdgeConv`、`RGcnConv`、`GraphTransformerGpsBlock`、`EquivariantTpLayer`、`Fno2dBlock`（傅里叶神经算子）。

### 领域专用 Crate（`synop-vision`、`synop-audio`、`synop-3d`）
- **`synop-vision`**：图像变换、RoI Align、NMS、PatchEmbed、ViT/ConvNeXt/UNet/DiT 视觉基础组件以及多尺度可变形注意力。
- **`synop-audio`**：`STFT` / `iSTFT`、`LogMelSpectrogram`、`MFCC`、`Conformer`、`RNN-T` 变换器损失、残差矢量量化（`RVQ`）、有限标量量化（`FSQ`）及 Whisper/Codec-LM 音频前端。
- **`synop-3d`**：3D 高斯溅射（`3DGS`）分块光栅化器、Instant-NGP 多分辨率 `HashGrid` NeRF、`PointNet++`、球查询（Ball Query）、最远点采样（`FPS`）以及 `VoxelRulebook` 子流形 3D 稀疏卷积。
