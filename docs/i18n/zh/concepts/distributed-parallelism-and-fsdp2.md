# 分布式并行、DeviceMesh 与 FSDP2

:::tldr
- **目标** | 在统一的 `DeviceMesh` + `DTensor` 抽象之上正交组合 N-D 分布式训练与长上下文推理（`FSDP2`/`HSDP`、`TP`/`SP`、`Ring` 与 `Ulysses` 上下文并行、`MoE` 专家并行、`1F1B` 流水线并行、`MagiSparse` CP）。
- **流水线** | `DeviceMesh` -> `DTensor`（`Shard` / `Replicate` / `Partial`）-> `FullyShardedModel`（`fully_shard`）/ `RingAttentionCp` / `UlyssesAllToAllCp` / `MoEAllToAllDispatcher` / `PipelineSchedule1F1B` -> `NcclCollectiveBackend`（动态 `dlopen("libnccl.so.2")`）或 `InProcessCollectiveBackend`
- **保证** | 零编译期 NCCL SDK 依赖，`RingAttentionCp`、`UlyssesAllToAllCp` 与 `FSDP2` 设备存储全程 0 D2H 设备驻留，并提供 6 种编程语言的完整对等支持（`Rust`、`Python`、`TypeScript`、`C99/C++20`、`C#/Unity`、`Java 23`）。
:::

---

## 1. 核心术语

- **集合通信（Collective Communication）**：多 Rank 同步原语——`AllReduce`（全局归约）、`AllGather`（汇总分片为完整张量）、`ReduceScatter`（归约并切分分片）、`AllToAll`（全对全转置）以及点对点 `Send/Recv`。
- **`DeviceMesh` 与 `DTensor`**：`DeviceMesh` 将 GPU 组织为 N-D 网格（如 `[dp_replicate, dp_shard, cp, tp]`），并为每个轴构建独立通信组（`MeshAxisGroup`）。`DTensor` 记录各轴的 `Placement`（`Shard(dim)`、`Replicate`、`Partial`）并自动完成 `redistribute()`。
- **5D 并行**：
  - **`FSDP2` / `HSDP`**：按 $1/N_{\text{shard}}$ 对参数、梯度和优化器状态进行分片（`fully_shard`），仅在计算瞬间按需聚合。
  - **`TP` / `SP`**：按列/行切分线性层（`ColwiseParallelLinear`、`RowwiseParallelLinear`），并沿序列维度切分归一化与 Dropout 激活值。
  - **`CP`（上下文并行）**：通过 `RingAttentionCp`（KV 环形轮转 + `sdpa` + `cascade_merge_lse`）或 `UlyssesAllToAllCp`（`AllToAll` 序列↔注意力头转置 + `sdpa`）将长序列切分至多张 GPU。
  - **`EP`（专家并行）与 `1F1B PP`**：通过 `AllToAll` 分发 MoE 专家（`MoEAllToAllDispatcher`、`LatentMoEAllToAllDispatcher`），并通过 `PipelineSchedule1F1B` 将在途微批次数量约束在 $\le P$ 以内。

---

## 2. 架构与执行流

```mermaid
flowchart TD
    DM["DeviceMesh（N-D 轴通信组）"]:::copper --> DT["DTensor（Shard / Replicate / Partial）"]:::copper
    DT --> FSDP["FSDP2 / HSDP（fully_shard）"]:::teal
    DT --> TP["TP / SP（Colwise · Rowwise）"]:::teal
    DT --> CP["CP（0 D2H）：RingAttentionCp · UlyssesAllToAllCp · MagiSparse"]:::teal
    DT --> EP["EP 与 PP：MoEAllToAll · LatentMoE · 1F1B"]:::teal
    FSDP & TP & CP & EP --> BACK["NcclCollectiveBackend（dlopen）/ InProcessCollectiveBackend"]:::copper
```

## 3. 当前约束

- `RingAttentionCp`、`UlyssesAllToAllCp`、`FSDP2` 设备存储与 `TP` 已在设备端实现 0 D2H 执行；`MoEAllToAllDispatcher` 的数据包打包与 `PipelineSchedule1F1B` 的梯度累积目前仍需经由主机缓冲区。
- 实机多 GPU NCCL 验证需要 $\ge 2$ 张物理 CUDA GPU 与宿主机 `libnccl.so.2`；单机 CPU 对等测试运行在 `InProcessCollectiveBackend` 之上。
