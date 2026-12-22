# 分布式并行与 `DeviceMesh` · `FSDP2`

:::tldr
- **解决的问题** | 训练或推理超出单张 GPU `VRAM` 的超大模型、超长上下文与稀疏 MoE 时遇到的显存瓶颈，以及不同并行策略（`DP`/`FSDP`/`TP`/`CP`/`EP`/`PP`）下通信组与张量切分代码相互纠缠的复杂度。
- **统一设计** | `synop-dist` 在 N 维进程网格 **`DeviceMesh`** 与分布式布局规范 **`DTensor`**（`Shard`·`Replicate`·`Partial`）之上，按轴正交组合 **FSDP2/HSDP**、**Tensor/Sequence Parallel**、**Ring & Ulysses Context Parallel**（0-D2H）、**MoE Expert Parallel**、**1F1B Pipeline Parallel** 与 **MagiSparse CP**。
- **运行时 · 语言支持** | 无需链接厂商 SDK，运行时通过 `dlopen` 加载 `libnccl.so.2`（`NcclCollectiveBackend`），在 CPU/测试环境自动回退至 `InProcessCollectiveBackend`；可在全部 **6 种开发语言（Rust·Python·TypeScript·C99/C++20·C#/Unity·Java 23）** 中以统一 API 控制。
:::

---

## 1. 需先了解的核心术语

- **集合通信（Collective Communication）**：在多个 GPU（rank）之间交换与归约张量的基础通信原语。
  - **`AllReduce`**：将所有 rank 的张量求和（或取平均），并让每个 rank 都获得相同的完整结果（`DDP`、`Rowwise TP`）。
  - **`AllGather`**：收集各 rank 持有的分片（shard）以还原完整张量（`FSDP2` 前向计算前、`SP` 输入还原）。
  - **`ReduceScatter`**：在对所有 rank 的张量求和的同时，按分片分发给各 rank（`FSDP2` 反向梯度切分）。
  - **`AllToAll`**：每个 rank 将不同数据一对一交叉发送给各个目标 rank（`Ulysses CP`、`MoE EP`）。
  - **`Send / Recv (P2P)`**：相邻 rank 之间点对点（Point-to-Point）传递激活或 KV 块（`Ring Attention CP`、`1F1B Pipeline`）。
- **`DeviceMesh` 与 `DTensor`**：
  - **`DeviceMesh`**：将 GPU 集合组织成 `(dp, tp)` 或 `(dp_replicate, dp_shard, cp, tp)` 等 **N 维网格**，并为每个轴（`axis`）创建独立的通信组（`MeshAxisGroup`）。
  - **`DTensor`**：用 **`Placement::Shard(dim)`**、**`Placement::Replicate`**、**`Placement::Partial`** 声明全局张量在 `DeviceMesh` 各轴上的分布方式，并由 `redistribute()` 自动生成布局转换通信。
- **5 种并行维度（`5D Parallelism`）**：
  - **`DP` / `FSDP2` / `HSDP`**：数据并行；其中 **`FSDP2`**（ZeRO-3）将参数、梯度与优化器状态也按 rank 数 $N$ 切分保存，仅在计算前执行 `AllGather`。**`HSDP`** 是节点内分片（`dp_shard`）、节点间复制（`dp_replicate`）的 2D 混合方案。
  - **`TP`（Tensor Parallel）与 `SP`（Sequence Parallel）**：按输出列（`Colwise`）或输入行（`Rowwise`）切分矩阵乘法，并在 LayerNorm/Dropout 区间沿序列轴切分激活以消除重复显存。
  - **`CP`（Context Parallel）**：在 GPU 间切分超长序列以协同执行注意力。**`RingAttentionCp`** 通过环形轮转 KV 块并以 `LSE` 合并；**`UlyssesAllToAllCp`** 通过 `AllToAll` 将序列切分翻转为头切分后执行本地 FlashAttention。
  - **`EP`（Expert Parallel）**：将 MoE 模型的专家（Expert）分散部署到不同 GPU，并通过 `AllToAll` 将 token 路由到对应专家所在的 GPU。
  - **`PP`（Pipeline Parallel，`1F1B`）**：按层切分模型到不同阶段（stage），借助 `1 Forward – 1 Backward` 调度将显存中同时滞留的微批次数量限制在阶段数 $P$ 以内。

---

## 2. 面临的问题与 SynOP 的 N 维分布式设计

若单独实现各种并行策略，往往会出现两类瓶颈：
1. **组合爆炸**：同时开启 `FSDP2`、`TP`、`Ring CP`、`MoE EP` 时，如果各模块手动切分 `world_rank` 与 NCCL 通信器，极易引发难以排查的 Bug。
2. **经由主机的停顿**：若在分布式通信前后将张量拉回 CPU 主机（`.to_f32_vec`）做打包、解包或注意力合并，GPU 间 NVLink 带宽与计算-通信重叠便会失效。

SynOP `synop-dist` 将所有并行原语设计为只引用 **`DeviceMesh` 的轴名称（`"dp_shard"`、`"tp"`、`"cp"`、`"ep"`、`"pp"`）**，并通过 **0-D2H 设备常驻算子（`sdpa`·`cascade_merge_lse`·`permute_nd`）** 运行 `RingAttentionCp`、`UlyssesAllToAllCp` 与 `FSDP2` 的设备路径。

| 并行轴 | SynOP 核心类型 (`synop-dist`) | 主要通信原语 | 显存节省 / 效果 |
| :--- | :--- | :--- | :--- |
| **网格 · 分布式张量** | `DeviceMesh`, `DTensor`, `Placement` | `redistribute()` | N 维轴自动分组及 `Shard`/`Replicate`/`Partial` 自动转换 |
| **数据 · 分片 (`dp`)** | `DdpGroup`, `FullyShardedModel` (`fully_shard`, `FSDP2`/`HSDP`) | `AllGather` + `ReduceScatter` | 参数、梯度、优化器状态降至 $1/N_{\text{shard}}$；支持 `ReshardAfterForward` 与 `CpuOffloadPolicy` |
| **张量 · 序列 (`tp`)** | `ColwiseParallelLinear`, `RowwiseParallelLinear`, `TensorParallelMlp` | `AllReduce` 或 `AllGather`/`ReduceScatter` (SP) | 切分单层权重与激活 |
| **上下文 (`cp`)** | `RingAttentionCp`, `UlyssesAllToAllCp`, `MagiSparseCpEngine` | `send_recv_ring` 或 `AllToAll` | **0-D2H 设备常驻**（`sdpa` + `cascade_merge_lse` + `permute_nd`）；因果掩码下跳过未来 KV 块计算 |
| **专家 (`ep`)** | `MoEAllToAllDispatcher`, `LatentMoEAllToAllDispatcher` | `AllToAll` (Dispatch + Combine) | 分散专家权重 + 潜变量压缩 EP（`LatentMoE`）最高可节省 4 倍通信量 |
| **流水线 (`pp`)** | `PipelineSchedule1F1B` (`Warmup → Steady 1F1B → Cooldown`) | P2P 阶段交接 | 保证同时驻留激活数 $\le P$ |

---

## 3. 核心结构

:::cards
@card [N 维网格 · `DTensor`] `mesh.rs` · `dtensor.rs`
`DeviceMesh` 生成 `(dp_replicate, dp_shard, cp, tp)` 等任意维度的进程网格与按轴子组；`DTensor` 负责校验并执行包括不均匀分片（uneven sharding）在内的所有 `Placement` 转换。

@card [FSDP2 · HSDP 引擎] `fsdp2.rs`
提供与 PyTorch 2.x `fully_shard` 模型等价的 `FullyShardedModel`。支持混合精度（`MixedPrecisionPolicy`）、前向后重分片策略（`ReshardAfterForwardPolicy`）、`CommStreamPool` 异步通信重叠、梯度桶合并、`no_sync` 累积以及可选的 `CpuOffloadPolicy`。

@card [设备常驻 CP · TP · EP · PP] `parallel.rs` · `magisparse.rs`
以可组合方式提供 `RingAttentionCp`（环形 KV 轮转 + `sdpa` + `cascade_merge_lse`）、`UlyssesAllToAllCp`（5 阶 `permute_nd` + `AllToAll` + `sdpa`）、`Colwise/RowwiseParallelLinear`、`MoEAllToAllDispatcher`/`LatentMoEAllToAllDispatcher`、`PipelineSchedule1F1B` 以及 `MagiSparseCpEngine`。

@card [动态 NCCL · 零 SDK 后端] `nccl_sys.rs` · `backend.rs`
编译期无需 NCCL 头文件或静态链接，运行时通过 `dlopen` 加载 `libnccl.so.2` 并填充 `NcclApiVTable`。在无多卡的本地/CI 环境中，可经实现同一 `CollectiveBackend` 接口的 `InProcessCollectiveBackend` 验证比特级一致性。
:::

```mermaid
flowchart TD
    subgraph MESH["1. N 维网格与张量规范"]
        DM["DeviceMesh<br/>(dp_replicate × dp_shard × cp × tp × ep × pp)"]:::copper
        DT["DTensor (Placement: Shard · Replicate · Partial)"]:::copper
    end

    subgraph STRAT["2. 组合式分布式并行模块 (synop-dist)"]
        FSDP["FSDP2 / HSDP (fully_shard)<br/>AllGather · ReduceScatter · Prefetch"]:::teal
        TP["Tensor / Sequence Parallel<br/>Colwise · Rowwise · SP"]:::teal
        CP["Context Parallel (0 D2H)<br/>RingAttentionCp · UlyssesAllToAllCp · MagiSparse"]:::teal
        EP["Expert & Pipeline Parallel<br/>MoEAllToAll · LatentMoE · 1F1B PP"]:::teal
    end

    subgraph BACK["3. 动态集合通信后端（Zero-SDK）"]
        NCCL["NcclCollectiveBackend<br/>运行时 dlopen(libnccl.so.2) + CommStreamPool"]:::copper
        INP["InProcessCollectiveBackend<br/>单节点 CPU/本地一致性验证"]:::copper
    end

    DM --> DT --> FSDP & TP & CP & EP
    FSDP & TP & CP & EP --> NCCL & INP
```

---

## 4. 与传统方案的差异

:::compare
@col bad 手动管理通信组 + 静态依赖 NCCL 构建
- 每当组合 `DDP`/`FSDP`/`TP`/`CP`，都要在模型代码中到处散落 rank 计算与进程组拆分逻辑。
- 若构建机未安装 CUDA/NCCL SDK，交叉编译与纯 CPU 测试二进制构建都会失败。
- 若分布式封装内部将张量拉回 CPU 做打包或注意力计算，多 GPU 扩展效率会骤降。

@col good SynOP `DeviceMesh` + 0-D2H 组合并行 + 动态 NCCL
- 所有并行模块均通过 `DeviceMesh` 轴名（`"dp_shard"`、`"tp"`、`"cp"`、`"ep"`、`"pp"`）正交组合。
- 通过运行时 `dlopen` 探测 `libnccl.so.2`，保持**零厂商 SDK 单一二进制**原则；在纯 CPU 本地环境中也可通过 `InProcessCollectiveBackend` 验证全部策略的数值一致性。
- `RingAttentionCp`、`UlyssesAllToAllCp` 与 `FSDP2`（设备路径）借助 `sdpa`、`cascade_merge_lse`、`permute_nd` 实现**零主机往返**的设备常驻执行。
:::

---

## 5. 执行流程与 6 种开发语言集成

:::steps
#### 1. 创建 `DeviceMesh` 并命名各轴
针对可用 GPU 集合（或本地测试 rank），例如以 `mesh_shape = [2, 2]`、`dim_names = ["dp_shard", "cp"]` 初始化 `DeviceMesh`。

#### 2. 绑定 `DTensor` 布局或 `fully_shard` / 并行模块
将 `FullyShardedModel`（`fully_shard`）用于数据分片，将 `ColwiseParallelLinear`/`RowwiseParallelLinear` 用于大线性层，将 `RingAttentionCp` 或 `UlyssesAllToAllCp` 用于超长序列，将 `MoEAllToAllDispatcher`/`LatentMoEAllToAllDispatcher` 用于 MoE，分别绑定至对应轴名。

#### 3. 异步流重叠与训练步执行
通过 `CommStreamPool` 让下一分片单元的 `AllGather` 与当前单元计算重叠，反向传播后利用 `ReduceScatter` 得到的梯度分片更新优化器。需要时可使用 `no_sync` 累积多个微批次，仅在最后一步同步。

#### 4. 6 种开发语言的统一 ABI 控制
`synop-dist` 的 `DeviceMesh`、`DTensor`、`FullyShardedModel`（FSDP2/HSDP）、`MagiSparseDispatchPlan`、`ZigZagRingAttentionCp`、`ZeroBubblePpSchedule`、`DualPipeSchedule`、`AutoShardingPropagator` 等均可通过 C99 ABI（`synop_c_dist.h`）在 **Rust · Python(`synop.dist`) · TypeScript(`synop-node`) · C99/C++20(`synop/dist.hpp`) · C#/Unity(`SynOP.Dist`) · Java 23(`rs.synop.dist`)** 全部 6 种开发语言中一致调用。
:::

---

## 6. 超越 LLM 的领域专用并行与自动分片

除面向语言模型的 5D（DP/TP/PP/CP/EP）外，`synop-dist` 还一并提供多模态生成、视觉、蛋白质折叠、大规模服务与自动分布式能力。

- **下一代 LLM 训练与服务（`llm_parallel.rs`, `spmd.rs`）**：
  - **`ZigZagRingAttentionCp` 与 `HybridUlyssesRingCp` (0 D2H)**：提供将因果掩码 FLOPs 负载不均拉平至 `1.0x` 的对称 `(i, 2P-1-i)` ZigZag 环，以及结合节点内 `Ulysses`（NVLink）× 节点间 `Ring`（IB）的 2D Hybrid CP（USP）。
  - **`Interleaved1F1BSchedule` · `ZeroBubblePpSchedule` (`ZB-H1/H2`) · `DualPipeSchedule`**：将反向拆分为输入梯度（`B`）与权重梯度（`W`）以填充流水线气泡，或在双向流水线中重叠前反向（F&B）。
  - **`AsyncTensorParallelLinear` (0 D2H)**：按输出分块粒度重叠 `CommStreamPool` 的 `all_reduce_async` 与 GEMM 计算。
  - **`PdDisaggregationCoordinator` 与 `DpAttnEpFfnRouter`**：支持服务场景下 Prefill/Decode rank 池分离（Paged KV 迁移）以及 Attention-DP + MoE-EP 混合路由。
  - **`SpmdEnv` & `TcpStore` + AMD `librccl.so`**：支持解析 `torchrun`/SLURM 环境变量、纯 Rust TCP 键值会合（`barrier`、128B `NcclUniqueId` 交换）以及动态加载 NVIDIA `libnccl.so.2` 与 AMD `librccl.so`。
- **非 LLM 领域专用并行（`domain_parallel.rs`，全部 0 D2H）**：
  - **扩散 / 视频 / 音频生成**：`CfgParallelExecutor`（条件/无条件 2-rank 并行执行）、`DistriFusionPatchCache`（复用上一去噪步缓存并重叠后台 `all_gather_async`）。
  - **视觉 / 3D 视频 VAE / 科学 PDE**：`SpatialHaloExchange`（仅通过 P2P 环交换空间分块边界的 `halo_width` 切片，全局边界补零）。
  - **蛋白质折叠（`[B, L, L, C]` Pair）**：`DynamicAxialParallelPair`（行分片 ↔ 列分片 `AllToAll` 切换，将 $O(L^2)$ 显存降至 $1/P$）。
  - **多模态 / RLVR**：`ModalityMeshPlanner`（按模态划分非对称子网格）与 `RolloutLearnerResharder`（学习器 ↔ rollout worker 间直接执行 `DTensor::redistribute` 重分片）。
- **计算图自动分片传播（`auto_parallel.rs`）**：`AutoShardingPropagator` 与 `InterconnectCostModel`（NVLink vs IB 带宽与延迟模型）会为 SSA 图节点（`MatMul`、`Elementwise`、`Softmax`、`LayerNorm`、`Attention`、`ConvSpatial`）自动传播 `Placement`，并仅在通信代价最低处插入 `AllGather`/`AllReduce`/`ReduceScatter`/`AllToAll`/`HaloExchange`。

---

## 7. 当前限制与注意事项

- **`PipelineSchedule1F1B::execute_1f1b` 返回路径**：`RingAttentionCp`、`ZigZagRingAttentionCp`、`HybridUlyssesRingCp`、`UlyssesAllToAllCp`、`MoEAllToAllDispatcher`、`AsyncTensorParallelLinear`、`FSDP2` 设备路径、`CfgParallelExecutor`、`DistriFusionPatchCache`、`SpatialHaloExchange`、`DynamicAxialParallelPair` 均支持 0-D2H 设备常驻执行。但 `PipelineSchedule1F1B::execute_1f1b` 的主机 `Vec<Vec<Vec<f32>>>` 返回路径与 `FSDP2` 的 `CpuOffloadPolicy::PinnedHost` 路径有意经由主机内存。
- **多 GPU NCCL/RCCL 实机验证条件**：基于 `InProcessCollectiveBackend` 的 4-rank 一致性测试（21 个测试套件）可在 CPU 环境完成验证；但实际的 `NcclCollectiveBackend` NVLink/PCIe 与多节点通信验证需要至少 2 张物理 GPU 及宿主机上的 `libnccl.so.2`（或 `librccl.so`）。

---

:::details 实现规范（各策略通信量 · 显存复杂度 · `FSDP2` 生命周期）
**1. 分布式并行策略的显存与通信特征**（参数量 $\Psi$、序列长度 $S$、隐藏维度 $D$、批大小 $B$、轴大小 $N$）：

| 策略 | 参数显存 | 激活 / KV 显存 | 每层 / 每步主要通信量 |
| :--- | :--- | :--- | :--- |
| **`DDP`** | $\Psi$（复制） | $O(B/N)$ | 每步 `AllReduce`：$2\Psi$ |
| **`FSDP2` (ZeRO-3)** | $\Psi / N$ | $O(B/N)$ | 每步 `AllGather` + `ReduceScatter`：$3\Psi$（重分片时） |
| **`TP` + `SP` / `AsyncTP`** | $\Psi / N$ | $O(S/N)$ | 每层 `AllGather` + `ReduceScatter`：$4 B S D$（`AsyncTP` 分块重叠） |
| **`ZigZagRing` / `2D Hybrid CP`** | — | KV $O(S/N)$ | 1.0x 因果负载均衡 / 节点内 `Ulysses` × 节点间 `Ring` |
| **`MoE EP` (0 D2H)** | 专家 $\Psi_E / N$ | Top-$k$ token | Dispatch + Combine `AllToAll`：$2 k B S D$（`LatentMoE` 节省 $r/D$ 倍） |
| **`ZeroBubble` / `DualPipe PP`** | $\Psi / P$ | 驻留 $\le P$ 微批次 | 通过拆分 `B`/`W` 或双向重叠最小化流水线气泡 |
| **`CFG` / `DistriFusion` / `Halo` / `DAP`** | 因领域而异 | $1/N$ 分块 / Pair | 边界 `halo` 切片或单次 `AllToAll`/`AllGather` |

**2. `FSDP2` (`FullyShardedModel`) 单步生命周期**：
1. **Prefetch `AllGather`**：在 `CommStreamPool` 上还原下一个分片单元的参数（FP32 主权重 → 转换为 `MixedPrecisionPolicy` 计算 dtype）。
2. **Forward**：用还原后的权重执行该单元前向计算；若策略为 `ReshardAfterForwardPolicy::Always`，则结束后立即释放以回收 VRAM。
3. **Backward + `ReduceScatter`**：反向计算前按需再次 `AllGather` → 计算本地梯度 → 通过 `ReduceScatter` 让每个 rank 仅接收自己负责分片的梯度。
4. **Sharded Optimizer Step**：`ShardStorage::Device` 在 GPU 上常驻执行 `adamw_step`；`ShardStorage::HostOffload` 在 CPU 主机分片上更新 FP32 主权重。
:::
