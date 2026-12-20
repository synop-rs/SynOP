# 动态 `Tape` 与静态 SSA `IrGraph` 对比

:::tldr
- **目标** | 对比 `synop-autograd` 中的动态反向模式 `Tape`/VJP 执行与 `synop-graph` 中的编译期静态 SSA `IrGraph` 执行。
- **路径** | `GraphTracer` -> `IrGraph` -> `dce_pass` -> `cse_pass` -> `fusion_pass` -> `MemoryPlanner` -> `GraphExecutor`（`capture_cuda_graph` / `replay_cuda_graph`）
- **保证** | `synop-graph` 全量 `#![forbid(unsafe_code)]`、贪心最佳适应静态槽位复用（零逐帧分配），以及单次启动 `CUgraphExec` 重放。
:::

---

## 1. SynOP 中的两种执行模型

动态反向模式自动微分在算子执行的同时记录操作，因此 Python 式调试与任意控制流都十分直观。编译期静态图则将计算冻结为基于 Arena 的 SSA 有向无环图（DAG），随后执行优化 Pass、内存规划与内核融合。

SynOP 将两种引擎都作为一等公民保留。原型探索和不规则控制流使用 `Tape`；稳态训练或推理循环则编译为 `IrGraph` 与 `GraphExecutor`。

:::cards
@card [动态图] `Tape` &amp; `TrackedTensor`（`synop-autograd`）
在前向执行期间动态记录 `TapeNode` 条目，并通过 `backward_from_loss()` 或 `backward()` 反向遍历以填充 `GradStore`。支持动态分支与隐式 VJP（`implicit_vjp`），无需编译步骤。

@card [静态 IR] `IrGraph`（`synop-graph/src/ir.rs`）
在紧凑 Arena 中存储 `ValueId`、`NodeId`、`ValueMeta` 与 `IrOp` 条目，并支持检查点分组与重计算轮次（rematerialization epoch）。可通过 `GraphBuilder` 直接构建，或经由 `GraphTracer` 与 `TracedTensor` 捕获。

@card [PASS] 编译器流水线（`passes.rs`）
`optimize_graph` 执行 `DCE -> CSE -> Fusion -> DCE`（`dce_pass`、`cse_pass`、`fusion_pass`）。`optimize_graph_general` 则切换为基于 `FusionPolicy` 的 `general_fusion_pass` 以发射 `FusedRegionIr` 子图。

@card [运行时] `GraphExecutor`（`executor.rs`）
在 `compile()` 或 `compile_jit()` 时运行一次 `MemoryPlanner::plan`，预分配 `input_buffers`、`slot_buffers` 与 `output_buffers`。可选内嵌 `InGraphAdamWState`，并通过 `capture_cuda_graph()` 与 `replay_cuda_graph()` 重放整步执行。
:::

```mermaid
flowchart TD
    subgraph EAGER["动态反向模式（synop-autograd）"]
        FWD["前向算子执行<br/>TrackedTensor"]:::copper
        TAPE["Tape（Vec&lt;TapeNode&gt;）<br/>逐帧记录"]:::copper
        BWD["backward_from_loss() / backward()<br/>GradStore VJP 遍历"]:::copper
    end

    subgraph STATIC["编译期静态 SSA 图（synop-graph）"]
        TR["GraphBuilder / GraphTracer<br/>IrGraph（ValueId + NodeId + IrOp）"]:::teal
        AD["静态图自动微分<br/>build_ce_backward_graph() / build_mse_backward_graph()"]:::teal
        OPT["optimize_graph()<br/>DCE -&gt; CSE -&gt; Fusion -&gt; DCE"]:::teal
        MEM["MemoryPlanner::plan()<br/>最佳适应线性扫描槽位"]:::teal
        EXEC["GraphExecutor<br/>预分配缓冲区 + CudaGraphExec"]:::teal
    end

    FWD --> TAPE --> BWD
    TR --> AD --> OPT --> MEM --> EXEC
    EXEC -->|"replay_cuda_graph()"| EXEC
```

---

## 2. 动态 `Tape` 与编译期 `IrGraph`

动态 `Tape` 在每一步的每个算子上都要付出派发、分配与内核启动开销。由于引擎在执行当前节点前无法窥见后续节点，它无法融合 `Add + RmsNorm`，也无法在静态阶段复用中间缓冲区。

静态 `IrGraph` 从一开始就能看到完整 DAG。它会在第一步运行之前消除死节点、合并纯表达式、将访存受限序列融合为单个内核，并将中间张量打包进可复用槽位。

:::compare
@col bad 动态反向模式 `Tape`（即时执行）
- 在每个前向步都会分配 `TapeNode` 记录与中间缓冲区。
- 从宿主端逐个派发内核，在小张量上暴露启动延迟。
- 无法在全局证明跨算子活性，因此峰值激活显存接近已保存张量之和。
- 每次迭代都要重新解释相同算子序列，无法融合或重放计算图。

@col good 静态 SSA `IrGraph` + `GraphExecutor`
- 运行 `dce_pass`（从 `graph.outputs` 反向 DFS）、按轮次作用域化的 `cse_pass` 与 `fusion_pass`（`FusedAddRmsNorm`、`FusedBiasAct`）。
- 在 `MemoryPlanner` 中计算 `[def_step, last_use_step]` 区间，以零逐帧分配复用 `SlotSpec` 缓冲区。
- 在优化前构建带检查点重计算的静态反向图（`build_ce_backward_graph`、`build_mse_backward_graph`）。
- 将前向、反向及可选的图内 `AdamW` 捕获为单个 `CudaGraphExec`，由 `cuGraphLaunch` 启动。
:::

---

## 3. 从追踪捕获到单次启动 CUDA Graph 重放

`GraphExecutor::compile()` 会冻结图结构，并在启用 `optimize` 时运行 `optimize_graph`。对于 CPU 工作负载，`compile_jit()` 会运行 `optimize_graph_general`，并将 `FusedRegionIr` 节点与 `PointsToAliasDb` 校验及原生 `x86_64` AVX2+FMA JIT 生成相结合。

:::steps
#### 1. 捕获或构建 SSA 图
通过 `GraphTracer` 与 `TracedTensor` 记录算子，或使用 `GraphBuilder` 直接发射 `IrOp` 节点。输入映射到 `StorageLoc::Input(slot)`，可训练权重映射到 `StorageLoc::Param(param_idx)`。

#### 2. 追加静态反向图与检查点轮次
调用 `build_ce_backward_graph` 或 `build_mse_backward_graph`，直接在同一个 `IrGraph` 中发射静态 VJP 节点。激活重计算轮次在优化 Pass 运行前以额外算力换取有界显存。

#### 3. 运行 DCE、CSE 与融合 Pass
`optimize_graph` 依次执行 `dce_pass`、`cse_pass`、`fusion_pass` 与收尾的 `dce_pass`。冗余的 `Add + RmsNorm` 对会折叠为 `FusedAddRmsNorm`，`AddBias + Activation` 会折叠为 `FusedBiasAct`。

#### 4. 通过线性扫描着色规划静态槽位
`MemoryPlanner::plan` 会固定输入、参数与输出，随后按拓扑序追踪活跃计算节点的 `[def_step, last_use_step]`。每个中间张量都会分配满足 `ScalarDType` 匹配且 `slot_free_after < my_def` 的最小空闲 `SlotSpec`。

#### 5. 预分配并可选捕获 CUDA Graph
`GraphExecutor` 在编译期一次性分配 `input_buffers`、`slot_buffers` 与 `output_buffers`。调用 `enable_in_graph_adamw()` 可将优化器更新折叠进图中，随后 `capture_cuda_graph()` 会记录单个 `CudaGraphExec` 供后续 `replay_cuda_graph()` 重复调用。
:::

---

## 4. 编译器 Pass 与类型参考

:::details `synop-autograd` 与 `synop-graph` 核心符号矩阵
| 符号 | Crate / 模块 | 职责 / 关键不变量 |
| :--- | :--- | :--- |
| `Tape` / `TrackedTensor` | `synop-autograd/src/tape.rs` | 保存 `TapeNode` 记录的动态反向模式磁带；填充 `GradStore`。 |
| `IrGraph` / `GraphBuilder` | `synop-graph/src/ir.rs` | 以 `ValueId(u32)` 与 `NodeId(u32)` 索引的紧凑 Arena SSA IR。 |
| `dce_pass` | `synop-graph/src/passes.rs` | 通过从 `graph.outputs` 出发的反向 DFS 将不可达的非源节点标记为死节点。 |
| `cse_pass` | `synop-graph/src/passes.rs` | 以 `CseKey` 为键、满足交换律且按轮次作用域化的公共子表达式消除。 |
| `fusion_pass` | `synop-graph/src/passes.rs` | 将 `Add + RmsNorm` 重写为 `FusedAddRmsNorm`，将 `AddBias + Act` 重写为 `FusedBiasAct`。 |
| `general_fusion_pass` | `synop-graph/src/fusion.rs` | 策略驱动的 DAG 子图融合，发射 `FusedRegionIr`。 |
| `MemoryPlanner::plan` | `synop-graph/src/passes.rs` | 贪心最佳适应线性扫描着色，返回 `naive_intermediate_bytes` 与 `planned_intermediate_bytes`。 |
| `GraphExecutor::compile` | `synop-graph/src/executor.rs` | 运行 `optimize_graph`、构建 `MemoryPlan` 并一次性预分配静态缓冲区。 |
| `GraphExecutor::compile_jit` | `synop-graph/src/executor.rs` | 运行 `optimize_graph_general`、`PointsToAliasDb` 检查及 `x86_64` AVX2+FMA W^X JIT 准备。 |
| `capture_cuda_graph` | `synop-graph/src/executor.rs` | 将流执行捕获进 `CudaGraphExec`，供 `cuGraphLaunch` 重放。 |
| `InGraphAdamWState` | `synop-graph/src/executor.rs` | 在 `GraphExecutor` 内持有 `m_bufs`、`v_bufs` 与 `step_counter`，支持融合训练步。 |
:::
