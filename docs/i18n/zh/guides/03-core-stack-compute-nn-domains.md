# 03 — 核心技术栈：HAL、计算、分布式、JIT、自动微分、神经网络与多领域

本手册将自底向上带你走完 SynOP 工作区的**基础层（Foundation）至第 3 层（Layer 3）**——即纯 Rust 的数值、硬件、编译器、神经网络与科学智能核心。从 `synop-dtype` 到 `synop-3d` 的每一个 crate 均以**零外部运行时依赖**编译，并在硬件边界之上处处强制执行 `#![forbid(unsafe_code)]`。

---

## 1. 为什么采用严格无环的分层技术栈？

大多数机器学习框架最终都会演变成盘根错节的依赖图：优化器引入分布式钩子、模型直接调用底层 CUDA API、序列化则拽入 Python pickle。SynOP 在自底向上的六个层级之间强制执行**严格无环有向图（DAG）**：

```
Foundation (no_std, 0 crates):  synop-dtype  ──▶  synop-opschema (+ synop-xtask codegen)
                                      │
Layer 0 (Hardware & OS PAL):     synop-hal  (CPU SIMD, CUDA, ROCm, Metal, Vulkan, TPU, OOT)
                                      │
Layer 1 (Kernels & Allocator):   synop-compute  (CachingAllocator, DenseTensor, Fused Ops)
                                      │
Layer 1.5 (Scale & Compile):     synop-dist (Mesh/DTensor/FSDP2)   │   synop-graph (SSA JIT/AOT)
                                      │                                       │
Layer 2 (Math & Safe IO):        synop-tensor (Linalg/Sparse)      │   synop-io (Safetensors/GGUF)
                                      │
Layer 3 (Differentiation & NN):  synop-autograd ──▶ synop-nn ──▶ synop-vision / synop-audio / synop-3d
```

这条准则立刻带来三项工程收益：

1. **零循环重编译与高速 CI**：修改 `synop-nn` 中的 Transformer 模块绝不会触发 `synop-hal` 或 `synop-compute` 的重新编译。
2. **嵌入式与 `#![no_std]` 可移植性**：`synop-dtype` 与 `synop-opschema` 无需堆分配器或 `libm`，即可运行在裸机微控制器、WebAssembly 和游戏引擎中。
3. **编译期安全边界**：硬件相关的 `unsafe` 代码被严格隔离在 `synop-hal` 与底层内核启动桥接中，而数值类型、自动微分磁带、优化器与网络层均为 100% 安全 Rust。

---

## 2. 基础层（`synop-dtype` 与 `synop-opschema`）

### 2.1 `synop-dtype`：33 种 `ScalarDType` 与 `StorageFormat`

`synop-dtype` 将**逻辑元素表示**与**物理缓冲区打包方式**解耦。每个张量都携带一个 8 字节的 `StorageFormat` 枚举（`Dense(ScalarDType)`、`BlockQuantized(QuantScheme)`、`PackedSubByte(CompactFloatSpec)`、`BitPacked1`、`CustomFloat`，或用于 `0x8000..=0xFFFF` 树外格式的 `CustomQuant(CustomQuantId)`）。

#### 33 种按字节可寻址的 `ScalarDType`（1 字节 NonZero-Niche 枚举）

| 分组 | 具体变体 | 字节宽度 | 主要应用场景 |
| :--- | :--- | :---: | :--- |
| **标准与扩展浮点** | `F16`、`BF16`、`TF32`、`F32`、`F64`、`F128` | 2, 2, 4, 4, 8, 16 | `BF16` 用于 LLM 激活与权重；`F32` 用于主权重、累加器与 3D 坐标（`GATE-07`）；`F64`/`F128` 用于刚性 ODE 与科学 PDE。 |
| **复数类型** | `C32`、`C64`、`C128`、`C256` | 4, 8, 16, 32 | 频域卷积（`SpectralConv1d`/`2d`）、FFT/STFT 音频前端以及傅里叶神经算子（`Fno2dBlock`）。 |
| **9 种 FP8 格式** | `F8E4M3FN`、`F8E5M2`、`F8E4M3FNUZ`、`F8E5M2FNUZ`、`F8E8M0FNU`、`F8E5M3FNU`、`F8E3M4`、`F8E4M3`、`F8E4M3B11FNUZ` | 1 | Hopper/Blackwell/MI300 FP8 Tensor Core、延迟 amax 缩放以及 OCP Microscaling 块指数。 |
| **布尔与整数** | `Bool`、`U8`、`I8`、`U16`、`I16`、`U32`、`I32`、`U64`、`I64`、`U128`、`I128` | 1–16 | 掩码、token ID、CSR/COO 稀疏索引、Philox 计数器及量化载荷。 |
| **仿射量化整数** | `QInt8`、`QUInt8`、`QInt32` | 1, 1, 4 | 经典逐张量/逐通道 INT8 推理与 INT32 累加器暂存。 |
| **亚字节与位打包** *（通过 `StorageFormat`）* | `PackedSubByte(FP4_E2M1FN)`（`fp4_e2m1_x2`）、`BlockQuantized(Mxfp4E2M1 / Nvfp4E2M1)`、`BitPacked1` | 0.5B / 1 bit | Blackwell NVFP4/MXFP4 权重（每字节 2 个元素）以及 64 位字打包的 `BitPackedWord` SNN 脉冲序列（每 64 个脉冲占 8 字节）。 |

#### 在实践中选择合适的 FP8 格式

- **`F8E4M3FN`**（4 位指数、3 位尾数、最大值 `448.0`、无 Inf）：NVIDIA Hopper/Blackwell 上**前向激活与权重的默认格式**——更高的尾数精度可更好地保持模型困惑度。
- **`F8E5M2`**（5 位指数、2 位尾数、最大值 `57344.0`、支持 IEEE Inf/NaN）：**反向梯度（`dY`、`dX`）的默认格式**——梯度动态范围横跨多个数量级，下溢对收敛的伤害远大于少 1 位尾数。
- **`F8E8M0FNU`**（8 位无符号指数、0 位尾数、纯 2 的幂缩放因子 `2^(e-127)`）：OCP Microscaling（`MXFP4`、`MXFP6`、`MXFP8`）的**共享块指数**——乘以 `E8M0` 在硬件上仅需一次移位指数加法。
- **`F8E4M3FNUZ` / `F8E5M2FNUZ` / `F8E4M3B11FNUZ`**：AMD CDNA3（MI300）与 Graphcore/Gaudi FP8 单元所需的无负零变体（`Fp8Codec` 为全部 9 种格式提供无分支 8 通道 SWAR NaN 检测）。

#### 26 种块量化方案（`QuantScheme`）与显存计算

SynOP 内置 **26 种一等 `QuantScheme`**，分为三大族，每种方案均配有编译期 `QuantBlockSpec` 与 `BlockAlignmentGuard`（确保未对齐切片快速失败，绝不越界读取块边界）：

| 族别 | 方案列表（`QuantScheme`） | 块几何结构（`elems → bytes`） | 有效位宽（bpw） | 7B 参数占用 | 70B 参数占用 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **GGUF 内联**（13 种） | `GgufQ4_0`、`GgufQ4_1`、`GgufQ8_0`、`GgufQ4_K`、`GgufQ5_K`、`GgufQ6_K`、`GgufQ2_K`、`GgufQ3_K`、`GgufIq1S`、`GgufIq2Xxs`、`GgufIq3Xxs`、`GgufIq4Nl`、`GgufIq4Xs` | `Q4_0`: 32 → 18B（`F16` scale）<br>`Q4_K`: 256 → 144B（`F16`+6b）<br>`Q6_K`: 256 → 210B<br>`Q8_0`: 32 → 34B（`F16` scale） | `Q4_0`: 4.50 bpw<br>`Q4_K`: 4.50 bpw<br>`Q6_K`: 6.56 bpw<br>`Q8_0`: 8.50 bpw | 3.94 GB<br>3.94 GB<br>5.74 GB<br>7.44 GB | 39.4 GB<br>39.4 GB<br>57.4 GB<br>74.4 GB |
| **OCP MX 与 NVFP4**（6 种） | `Mxfp4E2M1`、`Nvfp4E2M1`、`Mxfp6E2M3`、`Mxfp6E3M2`、`Mxfp8E4M3`、`Mxfp8E5M2` | `MXFP4`: 32 → 16B + 1B `E8M0`<br>`NVFP4`: 16 → 8B + 1B `E4M3FN` + `F32` 张量 scale | `MXFP4`: 4.25 bpw<br>`NVFP4`: 4.50 bpw<br>`MXFP6`: 6.25 bpw | 3.72 GB<br>3.94 GB<br>5.47 GB | 37.2 GB<br>39.4 GB<br>54.7 GB |
| **仅权重与三值量化**（7 种） | `Nf4`、`AwqInt4`、`GptqInt4`、`BitNet158`、`BnbFp4`、`HqqInt4`、`HqqInt2` | `NF4`: 64 → 32B（双层 scale）<br>`AWQ`/`GPTQ`: 128 → 64B + `F16`<br>`BitNet158`: 128 → 32B（三值） | `NF4`: ~4.13 bpw<br>`AWQ/GPTQ`: ~4.25 bpw<br>`BitNet158`: ~2.25 bpw | 3.61 GB<br>3.72 GB<br>1.97 GB | 36.1 GB<br>37.2 GB<br>19.7 GB |

> **公式**：`Total Bytes = (NumParams / block_elements) * (data_block_bytes + per_block_scale_bytes)`。调用 `StorageFormat::BlockQuantized(scheme).checked_byte_size(numel)` 即可零运行时开销地完成防溢出、对齐校验后的精确字节大小计算。

`synop-dtype` 同时提供基于计数器的确定性 **`PhiloxRng` / `Philox4x32`**（跨 CPU 线程与 GPU warp 产出完全一致的随机流）以及零成本领域新类型（**`FiniteF32`**、**`FiniteF64`**、**`PositiveF32`**、**`NonNegativeF32`**、**`UnitIntervalF32`**、**`LogProbF32`**），在 API 边界直接拦截 `NaN`/`Inf`。

### 2.2 `synop-opschema` 与 6 语言 SSOT 代码生成

`synop-opschema` 将跨越 14 个十六进制分段域的全部 **63 个核心算子**固化在一个 64 字节缓存行对齐的 `.rodata` 表（`CORE_OP_TABLE`）与一个 7 KiB 的 O(1) 查找表（`CORE_OP_SLOTS`）中，做到**零堆分配、零 `.init_array` 启动开销**。每个 `OpDescriptor` 声明：
- 定长位域 **`OpFlags(u64)`**（`PURE`、`POINTWISE`、`FP32_COORD_REQUIRED` 等），并在编译期校验不存在未知标志位。
- **`FiveAxisNumericPolicy`**（累加精度 dtype、精度立场、非规格化数模式、SDPA 后端偏好以及坐标 FP32 锁定）。
- 基于栈内存、且对 ARM64 TBI/MTE 安全的 `SymDim` **`infer_meta_fn`** 形状/dtype/布局推断。

由于 `CORE_OP_TABLE` 是单一事实来源（SSOT），**`synop-xtask codegen`** 会为 **6 种语言**（Rust、Python、TypeScript、C99/C++20、C#、Java/Kotlin）在 `generated/` 下生成完全同步的算子表、操作码与标志位掩码。每次提交 PR 前可通过以下命令验证零漂移：

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

---

## 3. Layer 0 — 硬件与操作系统抽象层（`synop-hal`）

`synop-hal` 将所有 CPU、GPU、TPU 与自定义加速器统一为一致的 trait 接口（`HardwareDevice`、`DeviceBuffer`、`ExecutionStream`、`CompiledKernel`），且**零编译期厂商 SDK 链接**——所有驱动（`libcuda.so`、`libamdhip64.so`、`libtpu.so`、Metal、Vulkan）均在运行时通过 `DynamicLib` 动态探测加载。

### 3.1 13 行跨平台操作系统抽象层（`synop-hal::pal`）

SynOP 实施一道严格防火墙：**在 `synop-hal::pal` 之外不存在任何 `#[cfg(target_os)]` 属性**。Linux、Windows 与 macOS 之间的所有操作系统差异都被折叠进一张 13 行的平台抽象层（`OsPal`），从而使所有上层代码保持 100% 操作系统无关：

| PAL 条目 | 抽象接口 | Linux / macOS / Windows 保障 |
| :--- | :--- | :--- |
| **1–2. 虚拟内存与 `mmap`** | `OsPal::vm_reserve` / `mmap_readonly` | 页对齐保留/提交以及用于 Safetensors/GGUF 权重的零拷贝只读文件映射。 |
| **3. 大页 / THP** | `HugePagePolicy`、`THP_THRESHOLD_BYTES` | 自动建议透明大页（`MADV_HUGEPAGE` / Large Pages），显著降低多 GB 缓冲区的 TLB 缺失。 |
| **4. W^X JIT 代码页** | `WxCodeBuffer` | 分配 `RW`、写入机器码、刷新指令缓存后再切换为 `RX`——绝不同时可写与可执行（满足 macOS Apple Silicon 与加固 Linux 要求）。 |
| **5. 线程亲和性与 NUMA** | `NumaNodeId`、`NumaSlabAllocator` | 将工作线程与 slab 绑定至本地 NUMA 插槽，避免跨插槽 QPI/UPI 延迟停顿。 |
| **6. 动态驱动加载器** | `DynamicLib`、`DriverProbeSpec`、`LibrarySearchPolicy` | 使用清洗后的搜索路径在运行时执行 `dlopen`/`LoadLibraryW`——零编译期 CUDA/ROCm/TPU 链接。 |
| **7. 符号解析** | `SymbolResolver`、`RawSymbolPtr` | 为 `libcuda`、`libcublasLt`、`libnccl`、`libamdhip64` 与 `libtpu` 提供类型安全的虚表加载。 |
| **8. Fork 安全** | `ForkEpochStamp`（`ForkGuard`） | 记录进程 PID 与 fork 纪元；检测 POSIX `fork()`，令子进程快速失败而不会破坏继承的 GPU 上下文或互斥锁。 |
| **9. 单调时钟** | `monotonic_now_ns` | 跨平台纳秒级单调时钟，用于 SLA 跟踪与性能剖析。 |
| **10. IPC 句柄传递** | `OsPal` IPC 原语 | 跨工作进程传递 CUDA/Vulkan/SHM 内存句柄，支撑分离式推理服务与多卡集合通信。 |
| **11. 路径安全** | `PathNormalizer` | 拦截 `..` 目录穿越、符号链接逃逸与绝对路径覆写（分片检查点的 ZIP-slip 防火墙）。 |
| **12–13. 硬件与环境探测** | `IsaCapabilityProbe`、`OsPal` 环境守卫 | 安全的 CPUID / sysctl 特性探测与线程安全的环境变量读取。 |

### 3.2 并行 CPU 后端（零 OpenMP）

为了避免链接 `libgomp` 或 `libiomp5`（它们在 `fork()` 后极易死锁，或与 Python wheel 产生运行时冲突），`synop-hal::cpu` 原生实现了：
- **`CpuWorkStealingPool`**：持久化无锁 Chase-Lev `WorkStealingDeque` 线程池，零 OpenMP 运行时依赖。
- **`IsaCapabilityProbe` 与 `SimdKernelVTable`**：运行时 CPU 指令集探测，显式分发 **AVX2+FMA+F16C**、**AVX-512**、**ARM NEON** 或 **Scalar** 微内核，并提供多核 **BLIS 6×16 `blis_gemm_f32`** 与量化 GEMV。
- **`DenormalGuard`**：RAII MXCSR FTZ/DAZ 守卫，防止长时训练中因非规格化浮点数引发 100× 性能骤降。
- **`NumaSlabAllocator`**：NUMA 亲和 slab 分配器，超过 `THP_THRESHOLD_BYTES` 自动提升为透明大页。

### 3.3 加速器画像与统一 24 字节 `HalEventToken`

| 后端 | 硬件覆盖范围 | `synop-hal::accel` 中的核心能力 |
| :--- | :--- | :--- |
| **NVIDIA CUDA** | `SM70`..`SM121`（Volta、Ampere、Ada、Hopper、Blackwell DC `SM100`、Blackwell Workstation `SM120`） | 运行时加载 `libcuda`/`libnvrtc`/`libcublasLt`/`libcufft`；Hopper **`wgmma`** 与 Blackwell **`tcgen05` + TMEM** 画像（`GpuArchProfile`）；带私有池 VA 隔离的 **`CudaGraphService`**（防止捕获期间分配器地址别名冲突）；**`CudaVmmService`** 虚拟显存与 **`CudaGreenContextCarveout`** SM 切分。 |
| **AMD ROCm / HIP** | CDNA2/3（MI250/MI300）、RDNA3/4 | 动态 `libamdhip64` + `libhiprtc` JIT 编译（`HiprtcCompiler`），原生支持 FNUZ FP8。 |
| **Apple Metal** | M1/M2/M3/M4 Apple Silicon | **UMA 四级零拷贝**主机/GPU 共享缓冲区、三级 AOT Metallib 缓存、`MTLSharedEvent` 同步。 |
| **Vulkan 1.3 Compute** | 跨厂商桌面、Android 与嵌入式 GPU | SPIR-V 计算着色器、存储缓冲区，以及用于细粒度异步队列的 **`VkFence` 与 Timeline Semaphore**。 |
| **Google TPU（`PJRT`）** | Cloud TPU v4/v5e/v5p/v6e | 直连 OpenXLA **PJRT C API**（`libtpu.so` / `PJRT_PLUGIN_PATH`），原生编译并执行 `PjrtProgram` 缓冲区。 |
| **边缘 NPU 与 OOT** | 自定义 NPU、神经形态芯片 | 开放式 **`HalDeviceRegistry`**（`DeviceKind::OOT_BASE`），允许外部厂商无需修改 SynOP 核心即可注册新设备。 |

跨设备同步由 **`HalEventToken`** 完成——一个精确的 **24 字节零填充 POD**，携带 `(device, stream_id, stream_gen, event_id, flags)`，使 CUDA 流、Metal 队列与 CPU 工作线程无需互斥锁即可安全交接缓冲区所有权。

---

## 4. Layer 1 与 Layer 1.5 — 计算、分布式与图 JIT

### 4.1 `synop-compute`：注意力、量化 GEMM 与时序扫描

`ComputeContext` 聚合了一个 `ExecutionStream`、一个设备无关的 2 的幂 **`CachingAllocator`**（返回 RAII `PooledBuffer`）、缓存的 `CudaBlasService` 句柄以及 NVRTC 内核缓存。

#### 注意力内核目录

| 内核入口 | 最适用场景 | 核心机制 |
| :--- | :--- | :--- |
| `flash_attn_dispatch` | 标准训练与 Prefill | 通过 `resolve_flash_attention_version` 自动选择 FA1/FA2 分块、FA3 Hopper `wgmma`（`flash_attn_fa3_hopper_wgmma_bf16`）或 FA4 Blackwell `tcgen05`（`flash_attn_fa4_blackwell_tcgen05_bf16`）。 |
| `flash_attn_varlen` | 紧凑不等长批次 | 通过累积 `cu_seqlens` 偏移量执行零填充变长注意力。 |
| `paged_attention_splitk` | 长上下文 Decode | 在非连续物理页上跨线程块切分长 KV 序列，彻底消除 KV 显存碎片。 |
| `absorbed_mla_paged_attention` | DeepSeek V2/V3/V4 MLA | 将 `W_UK`/`W_UV` 吸收进 Q/O 投影，直接对压缩潜变量 `c_KV` 分页执行注意力（KV 显存减少 4–16×）。 |
| `block_diffusion_attn_fwd` | LLaDA / TiDAR / DFlash | 单次前向内支持因果前缀 + 双向块掩码（`BlockDiffMaskTag`）。 |
| `msa2_shared_kv_sparse_attn_fwd` | 超长稀疏上下文 | 在共享压缩 KV 页上执行两阶段 top-k 块选择（`msa2_exp_free_block_score_topk`）。 |
| `cascade_merge_lse` | 前缀缓存与 Ring CP | 跨共享前缀 + 独立后缀或分布式切片执行精确的 log-sum-exp（`LSE`）注意力输出合并。 |

#### 量化 GEMM 与核心原语
- 原生 Tensor Core 路径：`cuda_fp8_tensorcore_gemm_raw`、`cuda_nvfp4_tensorcore_gemm_raw`、`quant_matmul`（覆盖全部 26 种 `QuantScheme`）以及 `quantized_linear_q4_0`。
- 完备的逐元素、广播、归一化与激活算子套件：`rmsnorm`、`layernorm`、`groupnorm`、`rope`、`partial_rope_fwd`、`swiglu`、`geglu`、`softmax`、`log_softmax`、`sum_dim`、`mean_dim`、`argmax_dim`、`cat_dim`、`stack_dim`、`permute_nd`、`where_select`。

#### 时序与序列扫描
1. **串行融合扫描（`ssm_scan` / `ssm_scan_bwd`）**：支持 Binomial Revolve 激活检查点（超长序列下显存复杂度为 `O(log T)`）。
2. **功高效 `parallel_associative_scan`**：驱动线性时间序列模型——**Mamba-2 SSD**、**Gated DeltaNet**、**RWKV-7**、`linear_attention_recurrence` 以及测试时训练 **`ttt_linear_inner_step`**。
3. **`log_semiring_dp_scan`**：数值稳定的对数空间动态规划，用于 CTC、RNN-T 与 CRF 对齐损失。

### 4.2 `synop-dist`：`DeviceMesh`、`DTensor` 与可组合 N 维并行

`synop-dist` 在运行时动态加载 `libnccl.so.2`（`NcclCollectiveBackend`，并内置用于确定性单机测试的 `InProcessCollectiveBackend`），暴露 PyTorch 2.x 风格的 **N 维 `DeviceMesh`**（`init_device_mesh`、`submesh`、`flatten`）与 **`DTensor`**（`Placement::Shard(dim)`、`Placement::Replicate`、`Placement::Partial`）。

#### 我应该选择哪种并行策略？

| 并行策略 | SynOP 原语 | 切分对象 | 通信模式 | 适用时机 |
| :--- | :--- | :--- | :--- | :--- |
| **FSDP2 (1D)** | `fully_shard` / `FullyShardedModel` | 跨所有 GPU 切分权重、梯度与优化器状态 | AllGather（前向）+ ReduceScatter（反向），三通道重叠 | 1–8 节点上 7B–70B 模型的默认起点（单层可装入单卡）。 |
| **HSDP (2D)** | 2D `("replicate", "shard")` 网格上的 `fully_shard` | 节点内切分、节点间复制 | 节点内高速 NVLink AllGather/RS + 周期性节点间 AllReduce | 节点间 InfiniBand/以太网带宽显著低于节点内 NVLink 的多机集群。 |
| **张量并行 (TP)** | `ColwiseParallelLinear`、`RowwiseParallelLinear`、`TensorParallelMlp` | 每个矩阵乘法的隐藏维度 | 每层 Transformer 2× AllReduce（高带宽需求） | 单层或 KV 缓存超出单卡容量，或低延迟推理需要跨 NVLink 多卡切分 Decode。 |
| **序列并行 (SP)** | 与 TP 组合应用于归一化/Dropout | TP 矩阵乘之外的序列维度 | 用 ReduceScatter + AllGather 替代 TP AllReduce | 训练时应始终与 TP 配对使用，以消除冗余复制的激活显存。 |
| **上下文并行 (CP)** | `RingAttentionCp`、`UlyssesAllToAllCp`、`MagiSparseCpEngine` | 跨注意力切分序列维度 | 环形 KV P2P 或 head-to-seq AllToAll（或裁剪稀疏片段） | 即使开启 FlashAttention 激活仍会爆显存的超长上下文训练（`32k–1M+` tokens）。 |
| **专家并行 (EP)** | `MoEAllToAllDispatcher`、`LatentMoEAllToAllDispatcher` | 跨 rank 分布 MoE 专家 | Token AllToAll 分发/聚合 | 拥有 64–256 个专家的稀疏 MoE 模型（DeepSeek V3/V4、Mixtral、Qwen3-MoE）。 |
| **流水线并行 (PP)** | `PipelineSchedule1F1B` | 跨节点切分层（阶段） | 点对点激活/梯度收发 | 跨越大量节点的 100B+ 模型、节点间带宽有限；配合微批次（micro-batching）压缩气泡开销。 |

所有集合通信均挂载了**飞行记录环形缓冲区（flight recorder ring buffer）**（便于瞬时定位死锁挂起）与载荷 **SWAR NaN 检测**，确保单个损坏的 rank 绝不会静默毒化整次 AllReduce。

#### `DeviceMesh` + `DTensor` 快速分片示例（Python）

```python
import synop
from synop import dist

# Create a 2-rank in-process mesh (swap for NCCL across GPUs with identical API)
mesh = dist.DeviceMesh.in_process([2], ["tp"])
global_w = synop.Tensor.from_list([float(i) for i in range(16)], [4, 4])

# Shard row-wise across the "tp" axis -> each rank owns a [2, 4] local shard
sharded = dist.distribute_tensor(mesh, global_w, [dist.Placement.shard(0)])
assert sharded.global_shape == [4, 4]
assert [s.shape for s in sharded.local_shards()] == [[2, 4], [2, 4]]
```

### 4.3 `synop-graph`：SSA IR、算子融合与 `SYNPAOT3` 二进制缓存

`synop-graph` 将动态追踪记录（`GraphTracer`）转化为基于区域分配（arena-allocated）的 **SSA IR（`IrGraph`）**，并执行确定性的四阶段优化流水线：

1. **图清理（`dce_pass` 与纪元作用域 `cse_pass`）**：移除死节点并对纯子表达式去重，同时绝不跨激活检查点纪元合并节点。
2. **算子融合（`fusion_pass` 与 `general_fusion_pass`）**：将访存受限链条（`FusedAddRmsNorm`、`FusedBiasAct` 以及通用 `FusedRegionIr` 微算子 DAG）折叠为单次内核启动，将中间激活驻留在寄存器/SRAM 中。
3. **静态内存规划（`MemoryPlanner` + `PointsToAliasDb`）**：通过线性扫描最佳适配算法将每个 SSA `ValueId` 映射到复用的物理槽位 `StorageLoc::Slot(i)`，随后通过 `PointsToAliasDb::verify_hazard_free()` 证明**零 WAW/WAR 槽位重叠冒险**。
4. **分层执行与 `SYNPAOT3` 缓存（`TieredJitEngine`）**：
   - **Tier 0 / Tier 1**：解释型即时执行与带 `GuardKey7Layer` 形状/dtype/设备守卫（`SymbolicGuardCache`）的追踪 SSA 重放。
   - **Tier 2（编译型 JIT）**：生成融合 CUDA NVRTC 内核并结合 `CudaGraphService` 捕获/重放（`GraphExecutor`），或在 CPU 上直接生成原生 x86_64 AVX2 W^X JIT 机器码（`emit_x86_64_avx2_kernel`）。
   - **Tier 3（`JitTier::Tier3AotFrozen`）**：导出/加载自校验 **`SYNPAOT3`** 二进制包（魔数 `SYNPAOT3` + 校验和 + 序列化 `IrGraph` + 预编译目标产物），使生产进程实现**零 JIT 预热延迟**冷启动。

---

## 5. Layer 2 — 独立张量数学与零 Pickle I/O

### 5.1 `synop-tensor`：批量线性代数与稀疏格式

`synop-tensor` 清晰地位于自动微分与神经网络之下，使科学求解器与数据流水线无需引入训练代码即可使用稠密/稀疏线性代数：
- **稠密 BLAS 与 Einsum**：`einsum`（`EinsumSpec`）、FP8/MX `scaled_mm` 与 MoE `grouped_mm`。
- **批量线性代数**（CPU 与 `cuSOLVER` 上的 `ExactDecompositionEngine`、`KrylovIterativeSolver`、`RandomizedSpectralEngine`）：**Cholesky**、**SVD**、对称特征分解 **`eigh`**、**LU / QR / 三角 `solve`**、矩阵指数（**`expm`**），以及 5 步 **Newton-Schulz 正交化**（支撑 `Muon` 优化器的 `muon_newton_schulz_5`）。

#### 稀疏格式选型指南

| 格式 | 结构体 | 最适用负载 | 核心算子 |
| :--- | :--- | :--- | :--- |
| **CSR** | `CsrMatrix` | 按行切分的 SpMV/SpMM、GNN 消息传递、在线子图查询 | `SpMM`、`scatter_reduce`、`scatter_softmax`（CPU & GPU） |
| **CSC** | `CscMatrix` | 列优先稀疏求解与 CSR 图的转置视图 | 列聚集（gather）、稀疏 LU/Cholesky 因子 |
| **COO** | `CooMatrix` | 增量图构建与边表导入 | 快速排序/合并为 CSR/CSC、`SDDMM` |
| **BSR** | `BsrMatrix` | 块稀疏注意力与 2:4 / 16×16 Tensor Core 结构化剪枝 | 分块 `SpMM` 与 `SDDMM` |

`synop-tensor::sparse_spatial` 还提供空间索引原语（**`knn_search`**、**`ball_query`**、**`radius_search`**、**`farthest_point_sampling`**），由 `synop-3d` 与几何 GNN 直接调用。

### 5.2 `synop-io`：零 Pickle 检查点与无死锁 DataLoader

**为什么严禁 Pickle**：PyTorch 的 `.pt`/`.pth` 文件在反序列化期间会经由 `pickle.loads()` 执行任意 Python 字节码——这既是严重的供应链远程代码执行（RCE）漏洞面，也完全无法在 Rust/C++/移动端运行时中使用。`synop-io` **仅支持由零拷贝 `MmapFile` 驱动的纯二进制、头部校验格式**：
- **Safetensors v1**（`load_safetensors`、`save_safetensors`、`serialize_safetensors_with_metadata`）：带边界检查的头部解析、精确字节偏移验证以及可选有限性校验。
- **GGUF v3**（`GgufFile`、`GgufWriter`）：原生读写 `F32`、`F16`、`BF16`、`Q4_0`、`Q4_K`、`Q5_K`、`Q6_K`、`Q8_0` 与 `IQ2_XXS`，直接从 mmap 映射读取而无需中间反量化拷贝。
- **无死锁 DataLoader（`ParallelDataLoader` / `BatchPrefetchIter`）**：确定性轮次洗牌（`SamplerKind`）、有界无锁预取队列，以及在提前退出循环或按下 `Ctrl-C` 时绝不挂起工作线程的干净析构语义。

---

## 6. Layer 3 — 自动微分、优化器、神经网络模块与科学领域

### 6.1 `synop-autograd`：四种微分模式选型

| 微分模式 | API 入口 | 计算与显存特征 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **1. 反向模式磁带（Reverse-Mode Tape）** | `Tape`、`TrackedTensor`、`GradStore` | 标量损失对 `N` 个参数的反向传播仅需 `O(1)` 次遍历 | 标准深度学习（`N ≫ 1` 输入、1 个标量损失）；深层网络可配合 `synop-graph` 激活检查点。 |
| **2. 前向模式对偶数 / JVP / HVP** | `DualTensor`、`ForwardDualGuard`、`jvp`、`HvpLinearOperator`、`kth_directional_derivative` | 每个输入方向 `O(1)`；无需显式构造 `N×N` Hessian 即可计算精确二阶 `H·v` | 少输入/多输出任务、牛顿-共轭梯度/自然梯度所需的精确 Hessian-向量积，以及 `k` 阶方向导数。 |
| **3. 隐函数定理（IFT）** | `ImplicitIftSolver` | 显存占用 `O(1)`，与前向不动点迭代次数无关 | 深度平衡模型（DEQ）、可微凸优化/QP 层以及不动点物理求解器（`f(x*, θ) = 0`）。 |
| **4. 连续时间神经 ODE 伴随** | `NeuralOdeAdjoint`、`pinn_pde_derivatives` | 在连续时间区间 `[t0, t1]` 上保持 `O(1)` 显存 | 连续归一化流、流匹配（Flow Matching）轨迹、不规则时间序列以及物理信息神经网络（PINN）。 |

### 6.2 全部 12 种内置优化器（支持 `VerifiedGrads` 安全保障）

每个优化器均实现 `Optimizer` trait 并支持 **`step_verified(VerifiedGrads<'_>)`**，一旦任何梯度包含 `NaN` 或 `Inf` 便拒绝修改参数内存（并辅以 `GradScaler`、`GradAccumulator`、`clip_grad_norm_` 以及含 `CosineWarmupScheduler` 与 `OneCycleLR` 在内的 9 种学习率调度器）。

| 优化器 | 状态显存 / 参数 | 核心机制 | 最佳适用场景 |
| :--- | :---: | :--- | :--- |
| **`Sgd`** | 1×（动量） | 重球（Heavy-ball）/ Nesterov 动量 | 视觉 CNN（ResNet/ConvNeXt）、RL 策略基线、锐利泛化场景。 |
| **`Adam`** | 2×（`m`、`v`） | 自适应一阶与二阶矩（耦合 L2） | 小模型、快速原型验证、RL 评论家网络（Critic）。 |
| **`AdamW`** | 2×（`m`、`v`） | 解耦权重衰减 | Transformer、嵌入层、偏置与归一化层的**通用默认选择**。 |
| **`Muon`** | 1×（动量） | 5 步 Newton-Schulz 谱正交化（`muon_newton_schulz_5`） | LLM/ViT 预训练中的 **2D 隐藏层权重矩阵**（比 AdamW 收敛更快、显存更低；1D 归一化与嵌入层搭配 AdamW）。 |
| **`Lion`** | 1×（`m`） | 基于符号函数的动量更新 | 大批次视觉/扩散模型训练；将优化器状态显存减半。 |
| **`Lbfgs`** | `2m` 历史 | 有限内存拟牛顿曲率近似 | PINN、隐式物理层、小参数量科学拟合。 |
| **`Adafactor`** | `O(√N)` 分解 | 行/列低秩分解的二阶矩 | 单卡极限显存受限场景下的 LLM 微调。 |
| **`RMSprop`** | 1×（`v`） | 梯度平方的指数移动平均 | RNN、非平稳在线强化学习价值头。 |
| **`Adagrad`** | 1×（`v`） | 累积梯度平方缩放 | 稀疏嵌入与推荐系统特征表。 |
| **`Adadelta`** | 2× | 量纲一致的滑动窗口更新 | 无需手动设定学习率的传统序列模型。 |
| **`RAdam`** | 2×（`m`、`v`） | 早期步方差修正 | 调度调参成本高昂的无预热（warmup-free）Transformer 训练。 |
| **`NAdam`** | 2×（`m`、`v`） | Nesterov 前瞻与 Adam 结合 | 平滑表格/NLP 任务上的更快收敛。 |

#### 完整训练步示例 — Python（`synop.autograd` + `synop.nn`）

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

#### 完整训练步示例 — Rust（`synop_autograd` + `synop_nn`）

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

### 6.3 `synop-nn` 前沿模块、SNN、GNN 与多模态领域 Crate

#### 现代序列、MoE 与残差高速通道模块（`synop-nn`）
- **核心与注意力**：`Linear`、`QuantizedLinearQ4_0`、`Embedding`、`RmsNorm`、`LayerNorm`、`GroupNorm`、`MultiHeadAttention`（MHA/GQA/MQA）、`UniversalAttention`（MHA/GQA/MQA/MLA + RoPE/ALiBi/Partial-RoPE）、`SparseAttentionBlock`（含 `AvgPoolCompressor`、`SoftmaxPoolCompressor`、`FpsL2KMeansCompressor`）、`LinearAttention`、`SsmBlock`、`TttLinearBlock`、`LlamaBlock`、`LoopedTransformerBlock`、`ConditionedDiTBlock` 以及 `KvCache`。
- **混合专家（MoE）**：`MoeLayer` 与 `UniversalMoeBlock`，支持 `SharedExpertBranch`、`SwiGluExpertBank`、DeepSeek 风格的 **`AuxLossFreeBiasState`**（在不引入干扰梯度的辅助损失前提下平衡专家负载）以及 `LatentBottleneckProjector`。
- **流形残差高速通道**：`StandardResidual`、`GatedResidualConnection`、`AttentionResidualConnection`、`HyperConnection` 以及由 **`RaonHelmertRadialProjector`**（零 Sinkhorn 迭代的 O(1) 闭式双随机 Birkhoff 多胞体投影）或 `SinkhornKnoppProjector` 驱动的 **`ManifoldHyperConnection`**。
- **前沿记忆与投机草稿器**：**`EngramMemoryBlock`**（多头 N-gram 查找表记忆）、**`HNetBlock`**（经由 `DynamicChunkRouter` 实现动态不等长分块）以及投机草稿器（**`DSparkConfidenceDrafter`**、**`DFlashBlockDiffusionDrafter`**、**`MtpDepthHead` / `MtpModuleChain`**）。

#### 脉冲神经网络（SNN）全栈支持（`synop-nn::snn`）
SynOP 将事件驱动的神经形态计算视为一等公民，而非事后补丁：
- **神经元动力学**：
  - **`LifNeuron`**（漏积分发放）与 **`PlifNeuron`**（逐通道可学习膜衰减系数 `beta`）。
  - **`AlifNeuron`**（自适应发放阈值）与 **`AelifNeuron` / `AelifSpikingBlock`**（带融合 CPU/CUDA `aelif_step`/`aelif_step_bwd` 的自适应指数 LIF）。
  - **`IzhikevichNeuron`**（双变量生物物理簇发放动力学）。
- **零乘法推理与局部可塑性**：
  - **`BitPackedSpikeLinear`**：将二值脉冲打包为 64 位 `BitPackedWord`（`StorageFormat::BitPacked1`），并执行纯加法 `bitpacked_spike_matmul`——通过 `ActiveBitIter` 跳过静默位，实现零浮点乘法推理。
  - **`SpikformerBlock`**：无需 softmax 指数运算的脉冲驱动 Transformer 注意力。
  - **`EpropLinear`**（无需时间反向传播 BPTT 的 `O(1)` 显存在线资格迹训练）与 **`StdpSynapse`**（生物局部脉冲时间依赖可塑性）。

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

#### 图神经网络（GNN）与 E(3)/SE(3) 科学计算层
- **消息传递算子库（`synop-nn::gnn`）**：基于 CSR `GraphBatch` 运行的 **`GcnConv`**、**`GatV2Conv`**、**`GraphSageConv`**、**`GinConv`**、**`MpnnEdgeConv`**、**`RGcnConv`**（多关系异构边图）、**`GlobalGraphPool`** 与 **`GraphTransformerGpsBlock`**。
- **等变与频谱 PDE 算子（`synop-nn::specialized`、`scientific`）**：
  - **`EquivariantTpLayer`**：利用 `spherical_harmonics_l012` 与 `e3_cg_tp`（Clebsch-Gordan 缩并）构建 E(3)/SE(3) 旋转与平移等变张量积，面向分子动力学与蛋白质折叠。
  - **`Fno2dBlock` / `SpectralConv1d` / `SpectralConv2d`**：面向 Navier-Stokes 流体力学与气候 PDE 的复数域（`C64`）傅里叶神经算子。

#### 多模态领域 Crate（`synop-vision`、`synop-audio`、`synop-3d`）
- **`synop-vision`**（对标 `torchvision` + `timm`）：`VisionTransforms` / `VisionPipeline`（裁剪、翻转、色彩抖动、归一化、Mixup/CutMix）、`roi_align_2d`、`nms_2d`、`box_iou_matrix`、`giou_loss_boxes`、`grid_sample_2d`、Swin `window_partition_2d`/`window_reverse_2d`，以及 `PatchEmbed2d`、`VitVisionBlock`、`ConvNeXtBlock`、`SwinTransformerBlock`、`MbConvBlock`、`SqueezeExcite2d`、`FeaturePyramidNetwork` 与 `DeformConv2d`（`DCNv2–v4`）。
- **`synop-audio`**（对标 `torchaudio`）：纯 Rust DSP（`stft`/`istft`、Slaney/HTK `LogMelFrontend`、`MfccFrontend` + Δ/ΔΔ、`GriffinLimVocoder`、Kaiser `SincResampler`、`MuLawCodec`、`SpecAugmentTransform`、`rnnt_loss_fwd_bwd`）以及神经语音模块（**`ConformerBlock`**、**`RnntTransducerModel`**、**`ResidualVectorQuantizer` (RVQ)** 与 **`FsqQuantizer` (FSQ)**）。
- **`synop-3d`**（3D 与神经渲染）：可微 **3D 高斯泼溅**（`GaussianSplat3dScene`，EWA 泼溅投影 + 分块光栅化前向/反向）、**Instant-NGP** 多分辨率 **`HashGrid`** NeRF（`InstantNgpNerfModel`、`nerf_volume_render_fwd`/`bwd`）、**`PointNet2SetAbstraction`**（由 `ball_query` 与 `farthest_point_sampling` 支撑），以及用于稀疏激光雷达感知的 **`VoxelRulebook` / `SubmanifoldSparseConv3d`**（所有空间坐标均在 `GATE-07` 下严格锁定为 FP32）。

---

## 7. 快速验证清单（基础层 → Layer 3）

每当修改核心 dtype、计算内核、自动微分或领域 crate 时，均可运行以下 CPU 隔离命令进行回归验证：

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

---

**下一篇**：继续阅读 [04 — 模型库与高吞吐推理服务](04-models-and-serving.md)，了解如何将这些 Layer 3 模块组装为 31+ 种完整模型架构，并通过连续批处理、分页 KV 缓存、前缀基数树与投机解码对外提供高吞吐推理服务。
