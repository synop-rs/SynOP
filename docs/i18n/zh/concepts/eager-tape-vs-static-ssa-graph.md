# 即时执行 `Tape` vs 静态 SSA `IrGraph`

:::tldr
- **解决的问题** | PyTorch 风格的即时执行（Eager）自动微分擅长动态分支与调试，但每步都会重复内核启动延迟、临时缓冲区重分配以及内核间的显存往返（HBM 瓶颈）；相反，纯静态图又难以应对动态形状（可变序列长度、条件分支）。
- **统一设计** | SynOP 在同一个 `DenseTensor` 上让 `synop-autograd` 的即时执行引擎（反向模式 `Tape`·前向模式 `DualTensor`·隐式微分 `ImplicitIftSolver`·`NeuralOdeAdjoint`）与 `synop-graph` 的静态 SSA 编译器（`IrGraph` → `DCE`/`CSE`/`Fusion` → `MemoryPlanner` → `SymbolicJitExecutor`·`TieredJitEngine`·`CudaGraphExec`）并存。
- **运行时与语言支持** | `synop-graph` 的 IR、优化 Pass 与内存规划器全局启用 `#![forbid(unsafe_code)]`，静态槽位复用实现每步 0 次动态分配，内置基于 `GuardKey7Layer` 的可变形状缓存，并在 **Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23** 6 种开发语言间对等支持。
:::

---

## 1. 现有框架如何处理自动微分

深度学习框架的自动微分设计，始终围绕着**“在执行时构图，还是在执行前固定图”**这一核心轴线演进。

- **PyTorch（动态 Autograd → 可选图编译）**：
  - 默认执行模式下，每调用一次张量算子，C++ `Autograd` 引擎都会即时构建由 `grad_fn` 节点和边组成的动态反向传播 DAG（Define-by-Run）。这种方式可以直接使用 Python 的 `if`/`for` 分支与调试器，但 `loss.backward()` 结束后图即被销毁，每步都要重新付出内核启动延迟与临时缓冲区分配开销。
  - 为弥补这一短板，`torch.compile`（TorchDynamo + AOTAutograd + Inductor）会整体提取前向与反向图，执行内核融合与静态缓冲区复用。不过一旦混入动态形状或 Python 副作用，就会引发图断裂（graph break）与重编译开销。

```mermaid
flowchart LR
    PT1["前向算子调用"]:::copper
    PT2["内核即时执行"]:::copper
    PT3["记录 grad_fn 动态 DAG"]:::copper
    PT4["loss.backward() 逆序执行"]:::teal
    PT5["销毁 DAG 并更新参数"]:::slate
    PT6["torch.compile: Dynamo/AOTAutograd 融合"]:::teal
    PT1 --> PT2
    PT2 --> PT3
    PT3 --> PT4
    PT4 --> PT5
    PT1 --> PT6
    PT6 --> PT5
```

- **TensorFlow（静态图 → 即时执行磁带 + AutoGraph）**：
  - TensorFlow 1.x 采用先声明计算图（`tf.Graph`）、再将反向算子静态插入同一张图的方式（Define-and-Run），部署与优化能力强，但动态控制流与调试体验较差。
  - TensorFlow 2.x 转向默认即时执行与 `tf.GradientTape` 磁带记录模式；对性能敏感的区间，则通过 `@tf.function` + AutoGraph 将 Python 函数转换为静态图并交给 XLA 编译。

```mermaid
flowchart LR
    TF1["v2: 进入 GradientTape"]:::copper
    TF2["即时执行并记录磁带"]:::copper
    TF3["tape.gradient() 逆向追踪"]:::teal
    TF4["apply_gradients() 更新"]:::slate
    TF0["v1 / @tf.function"]:::slate
    TF5["追踪静态 tf.Graph"]:::teal
    TF6["XLA 编译并批量执行"]:::teal
    TF1 --> TF2
    TF2 --> TF3
    TF3 --> TF4
    TF0 --> TF5
    TF5 --> TF6
    TF6 --> TF4
```

- **JAX（函数式追踪 + `jvp`/`vjp`/`transpose` 变换）**：
  - 将抽象值（tracer）输入无状态纯函数，提取出 SSA 形式的中间表示（`Jaxpr`），再组合前向模式（`jvp`）、反向模式（`vjp`）、转置（`transpose`）等程序变换，统一实现高阶微分与 XLA 编译。
  - 它换来了极一致的数学可组合性与强大的 XLA 融合，但代价是副作用、可变状态和数据依赖的动态控制流必须通过 `lax.cond`/`lax.scan` 等专用原语绕行。

```mermaid
flowchart LR
    JX1["纯函数 + Tracer 输入"]:::copper
    JX2["提取 Jaxpr SSA IR"]:::copper
    JX3["jvp / vjp / transpose 变换"]:::teal
    JX4["XLA HLO 优化与融合"]:::teal
    JX5["调用编译后可执行体"]:::slate
    JX6["返回新参数树"]:::slate
    JX1 --> JX2
    JX2 --> JX3
    JX3 --> JX4
    JX4 --> JX5
    JX5 --> JX6
```

| 框架 | 默认微分模型 | 构图与微分时机 | 优势 | 典型权衡 |
| :--- | :--- | :--- | :--- | :--- |
| **PyTorch** | 动态 `grad_fn` DAG（+ `AOTAutograd`） | 运行时记录（`torch.compile` 时预提取） | 自然的分支与调试、完善生态 | 每步启动/分配开销，动态分支触发 graph break |
| **TensorFlow** | `tf.GradientTape`（+ `@tf.function`） | v1 静态 / v2 运行时磁带与 XLA | 生产级静态优化、部署工具链 | 磁带路径与 `@tf.function` 路径存在行为差异 |
| **JAX** | `Jaxpr` 函数变换（`jvp`·`vjp`·`grad`） | 追踪后编译（XLA） | 高阶/前向微分易组合、强融合 | 纯函数约束、形状变化触发重编译 |
| **SynOP** | `Tape`·`DualTensor`·`IFT/ODE` + 静态 `IrGraph` | 按需选择（共享同一 `DenseTensor`） | 即时执行、静态编译、前向/隐式微分共存 | 静态 `IrGraph` 反向构建器以 CE/MSE 为主 |

SynOP 将上述谱系的优缺点解耦，使兼容 Python 的动态研究与特殊微分（`Tape`、`DualTensor`、`IFT/ODE`）能够与每步 0 次分配的静态 SSA 编译（`IrGraph` + `MemoryPlanner` + `CudaGraphExec`）在同一套张量表示上按需切换。

```mermaid
flowchart LR
    SY1["单一 DenseTensor"]:::copper
    SY2["即时执行: Tape / Dual / IFT"]:::copper
    SY3["VerifiedGrads 校验后更新"]:::slate
    SY4["静态路径: IrGraph + 生成 Bwd"]:::teal
    SY5["DCE/CSE/Fusion + 槽位规划"]:::teal
    SY6["CUDA Graph / JIT 批量重放"]:::slate
    SY1 --> SY2
    SY2 --> SY3
    SY1 --> SY4
    SY4 --> SY5
    SY5 --> SY6
```

---

## 2. 预备核心术语

- **即时执行自动微分（Eager / Define-by-Run Autograd）**：调用算子时立刻执行内核，同时把反向传播所需记录（`TapeNode`）追加到磁带上。可直接对包含 Python `if`/`for` 分支或结构随输入变化的模型求导。
- **反向模式 VJP（`Tape`）vs 前向模式 JVP（`DualTensor`）**：
  - **反向模式（Reverse-Mode, VJP）**：从标量损失 $L$ 向所有参数反向求导（最适合 $\mathbb{R}^N \to \mathbb{R}^1$，是常规深度学习训练的基础）。
  - **前向模式（Forward-Mode, JVP）**：将数值与切向量 $(x, \dot{x})$ 成对（`DualTensor`）向前传播（适合 $\mathbb{R}^1 \to \mathbb{R}^M$、雅可比-向量积、高阶微分及 PINN 物理偏导数）。
- **SSA（Static Single Assignment，静态单赋值）IR**：图中每个值（`ValueId`）恰好只定义一次且此后不可变的中间表示。由于值不会被覆写，死代码消除（`DCE`）、公共子表达式消除（`CSE`）以及基于生命周期 `[def_step, last_use_step]` 的缓冲区复用都能在数学上安全证明。
- **内核融合（Kernel Fusion）**：将 `Add` 后紧接 `RmsNorm` 等连续访存密集算子合并为单个内核（`FusedAddRmsNorm`、`FusedRegionIr`），避免中间张量反复读写 HBM（显存）造成的带宽浪费。
- **激活检查点重计算（Activation Checkpointing / Recomputation）**：前向传播时不保存全部中间激活，只保留区间边界；反向传播进入该区间时再重新计算（`begin_checkpoint`/`end_checkpoint`），以降低显存峰值上限。
- **CUDA Graph（`CUgraphExec`）**：将数百次零散的 GPU 内核启动一次性录制到流中（`capture_cuda_graph`），后续步骤只需一次 `cuGraphLaunch`（`replay_cuda_graph`）即可重放整步计算，彻底消除宿主机 CPU 调度延迟。

---

## 3. 常见问题与 SynOP 的解决思路

深度学习框架总是在两类互相冲突的诉求之间拉扯：

1. **只用即时执行（`Tape`）时的瓶颈**：
   - 在小 Batch 或解码步骤中，CPU 端的内核启动延迟甚至高于 GPU 实际计算时间。
   - `Add → RmsNorm`、`Bias → GELU` 等逐元素算子会反复读写 HBM。
   - 当前算子执行完之前无法预知后续图结构，因此无法全局复用中间激活缓冲区。
2. **只用纯静态图时的局限**：
   - 在条件分支、可变序列长度、不动点迭代（DEQ/Neural ODE）等模型中，每次形状变化都会触发重编译风暴（recompilation storm）。

SynOP 通过**双模执行 + 符号守卫层**化解这一矛盾：
- **探索、动态控制流与科学机器学习微分**：直接使用 `synop-autograd` 的 `Tape`（反向模式）、`DualTensor`（前向模式·高阶微分）、`ImplicitIftSolver`（不动点隐式微分）与 `NeuralOdeAdjoint`（连续时间伴随反向传播）。
- **重复训练与高吞吐推理循环**：通过 `GraphTracer` 或 `GraphBuilder` 将计算固化为 SSA `IrGraph`，再经 `optimize_graph` → `MemoryPlanner` → `GraphExecutor` 编译，实现**每步 0 次分配 + 内核融合 + 图内 `AdamW` + 单次 `CUgraphExec` 重放**。
- **可变序列长度、精度切换与 LoRA 适配器热更换区间**：由 `SymEngine` + `GuardKey7Layer`（`SymbolicGuardCache`）+ `SymbolicJitExecutor` 以符号维度、精度纪元和适配器标签为键进行缓存，阻止无谓的重编译。

---

## 4. 框架内部如何实际处理反向传播

两套引擎都实现相同的链式法则（Chain Rule），但**计算、累加和保存梯度的时机与数据结构**存在本质差异。

### 4-1. 动态 `Tape` 的运行时反向传播（`synop-autograd/src/tape.rs`）
1. **前向记录（`OpRecord`）**：调用 `tape.matmul(&a, &b)` 或 `tape.sdpa(...)` 时，内核立刻执行，并在 `Tape.nodes: Vec<TapeNode>` 末尾追加 `(requires_grad, OpRecord)`。`OpRecord` 不保存整张计算图，仅保留反向公式必需的最小输入引用（`NodeId`）和辅助统计量（如 `RmsNorm` 的 `rstd`、`SDPA` 的 `lse` 与 `o`）。
2. **逆序单遍 VJP 遍历**：调用 `backward_from_loss(loss_id)` 时，创建长度等于节点数的 `GradStore { grads: Vec<Option<DenseTensor>> }`，在损失节点位置写入上游梯度 `1.0`，随后从后向前（`(0..len).rev()`）单遍扫描 `nodes`。
3. **局部 VJP 执行与多消费者累加（Fan-out Accumulation）**：
   - 若当前节点存在上游梯度 $dY$，立即执行对应 `OpRecord` 的局部 VJP 内核。例如对 $Y = A B^T$，计算 $dA = dY \cdot B$ 与 $dB = dY^T \cdot A$。
   - 对于残差连接（`x + f(x)`）或共享权重等同一张量被多个算子消费的情形，`GradStore::accumulate()` 在 `grads[target]` 已有值时调用 `add(ctx, &existing, &grad)` 累加，否则直接写入。
4. **数值安全闸门**：反向传播结束后，`VerifiedGrads::verify()` 会先通过 4 字节设备锁存器检查 `NaN`/`Inf`，确认无误后才交给 `AdamW::step`，防止被污染的梯度破坏权重。

### 4-2. 静态 SSA `IrGraph` 的编译期反向传播（`synop-graph/src/autodiff.rs`）
1. **将反向传播本身构建为 SSA 节点**：`build_ce_backward_graph` / `build_mse_backward_graph` 并不在运行时执行求导，而是**在编译期于前向 `IrGraph` 之后追加反向 `IrOp` 节点（`RmsNormBwd`、`SwiGluBwd`、`CausalSdpaBwd`、`EmbeddingBwd` 等），组成一张统一的联合图（`joint: IrGraph`）**。
2. **静态 `grad_map` 与显式 `Add` 节点**：按逆拓扑序（`(0..fwd_node_count).rev()`）遍历前向节点，用 `grad_map: HashMap<ValueId, ValueId>` 映射每个值的梯度 `ValueId`。遇到多消费者（fan-out）时，直接在图中插入显式 `IrOp::Add` 节点表达累加。
3. **检查点重计算的纪元（`epoch = g + 1`）机制**：
   - 当 `enable_checkpointing == true` 时，反向传播首次进入检查点区间 `g`，会从区间边界输入（`ValueId`）出发，以新的纪元编号（`epoch = g + 1`）克隆该区间的前向节点（`val_remat_map`），并插入到对应反向节点之前。
   - **分离纪元的核心原因**：若后续 `cse_pass` 把前向（`epoch = 0`）与重计算（`epoch = g + 1`）当作相同表达式合并，前向激活就会被迫存活到反向传播结束，显存节省效果将彻底丧失。SynOP 的 `cse_pass` **仅在同一纪元内部**去重，因此前向中间张量的生命周期可以提前结束，`MemoryPlanner` 会立刻把其槽位复用给其他算子。
4. **前向 + 反向 + 优化器的统一 DAG 优化**：由于前向与反向同处一张 `IrGraph` 中，`dce_pass` 可以整枝裁剪无需梯度的分支，`fusion_pass` 与 `MemoryPlanner` 则能将前向已过期的缓冲区槽位直接复用于反向梯度存储。

### 4-3. 不堆积磁带的特殊微分路径（`DualTensor` · `IFT` · `Neural ODE`）
- **前向模式 `DualTensor`**：不创建反向磁带，单次前向即可同时算出函数值 $y$ 与切向量 $\dot{y} = J_f(x)\dot{x}$（通过 `DiffLevelId` 嵌套支持二阶及以上高阶微分）。
- **隐式微分（`ImplicitIftSolver` · `NeuralOdeAdjoint`）**：若把不动点迭代 $z^* = f_\theta(z^*, x)$ 或连续时间 ODE 的整条积分轨迹都记入磁带，显存将随迭代步数线性爆炸。SynOP 改为在收敛点 $z^*$ 求解隐函数定理（IFT）线性方程组，或对连续伴随方程反向积分，以 $O(1)$ 内存获得精确梯度。

---

## 5. 核心架构

:::cards
- **即时执行自动微分（`synop-autograd`）** | 提供反向模式 `Tape`·`TrackedTensor`·`GradStore`·`VerifiedGrads`，前向模式 `DualTensor`（支持 `DiffLevelId` 嵌套），以及隐式微分 `ImplicitIftSolver`·`NeuralOdeAdjoint`·`pinn_pde_derivatives`
- **静态 SSA IR 与优化 Pass（`synop-graph`）** | 紧凑竞技场 `IrGraph`（`ValueId`·`NodeId`·`IrOp`）、静态反向生成（`build_ce_backward_graph`·`build_mse_backward_graph`）、`DCE → CSE(纪元作用域) → Fusion → DCE` 以及策略驱动的 `general_fusion_pass`（`FusedRegionIr`）
- **内存规划器与别名安全验证** | `MemoryPlanner::plan` 基于 `[def_step, last_use_step]` 线性扫描最优适配着色实现每步 0 次动态分配；`PointsToAliasDb::verify_hazard_free` 提前拦截缓冲区覆写冒险
- **分层 JIT · AOT · CUDA Graph** | `SymbolicJitExecutor` + `GuardKey7Layer`（符号形状·精度纪元·LoRA 标签）、`TieredJitEngine`（`x86_64` AVX2+FMA JIT / PTX·SPIR-V 代码生成 / `SynopModelContainer` AOT v3）、`GraphExecutor::capture_cuda_graph` + `InGraphAdamWState`
:::

```mermaid
flowchart TD
    subgraph EAGER["即时执行引擎 (synop-autograd)"]
        FWD["前向执行<br/>TrackedTensor / DualTensor"]:::copper
        TAPE["动态记录<br/>Tape(VJP) · ForwardDual(JVP) · IFT/ODE"]:::copper
        BWD["反向传播与校验<br/>GradStore -> VerifiedGrads"]:::copper
    end

    subgraph STATIC["静态 SSA 编译器 (synop-graph)"]
        TR["图构建<br/>GraphTracer / GraphBuilder -> IrGraph"]:::teal
        AD["静态自动微分与检查点<br/>build_ce/mse_backward_graph + 重计算纪元"]:::teal
        OPT["优化 Pass<br/>DCE -> CSE -> Fusion(FusedRegionIr) -> DCE"]:::teal
        MEM["内存与安全校验<br/>MemoryPlanner(线性扫描) + PointsToAliasDb"]:::teal
        EXEC["执行后端<br/>GraphExecutor · SymbolicJitExecutor · CudaGraphExec"]:::teal
    end

    FWD --> TAPE
    TAPE --> BWD
    TR --> AD
    AD --> OPT
    OPT --> MEM
    MEM --> EXEC
    EXEC -->|"replay_cuda_graph() / GuardKey7Layer 缓存命中"| EXEC
```

---

## 6. 与传统方案的差异

:::compare
- **单独使用即时执行 `Tape`** | 每步都要新分配 `TapeNode` 与中间缓冲区；因无法获知全局生命周期，峰值激活显存居高不下，也无法做 `Add + RmsNorm` 等跨算子内核融合或单次 `cuGraphLaunch` 重放。
- **静态 SSA `IrGraph` + `SymbolicJitExecutor`** | 编译期仅执行一次 `optimize_graph` 与 `MemoryPlanner::plan` 预分配 `SlotSpec` 缓冲区，达到每步 0 次动态分配。前向、反向与 `InGraphAdamWState` 可打包进同一个 `CudaGraphExec` 重放，可变形状则通过 `GuardKey7Layer` 符号缓存将重编译降至最低。
:::

---

## 7. 执行流程与 6 种开发语言映射

:::steps
1. **选择执行模式**：对于依赖数据的控制流、高阶微分及 PINN/ODE 研究场景，直接使用 `synop-autograd` 的 `Tape`/`DualTensor`/`ImplicitIftSolver` 即时执行。
2. **捕获 SSA 图并生成静态反向图**：对结构固定的训练/推理模块，通过 `GraphTracer`（或 `GraphBuilder`）构造 `IrGraph`，按需设置 `checkpoint` 边界并调用 `build_ce_backward_graph`/`build_mse_backward_graph`。
3. **Pass 优化与静态槽位规划**：`GraphExecutor::compile()`（或 CPU 融合专用的 `compile_jit()`）依次执行 `DCE → CSE → Fusion → DCE` 与 `MemoryPlanner::plan`，一次性预分配 `input_buffers`·`slot_buffers`·`output_buffers`，并由 `PointsToAliasDb` 完成内存冒险校验。
4. **图内优化器与 CUDA Graph 重放**：训练循环中调用 `enable_in_graph_adamw()` 将优化器步骤一并纳入图内，然后循环执行 `capture_cuda_graph()` → `replay_cuda_graph()`。部署时可通过 `TieredJitEngine::freeze_to_aot_v3_bytes()` 冻结为 `SynopModelContainer`。
5. **6 种编程语言对等调用**：`Tape`·`AdamW`·`GraphBuilder`·`IrGraph`·`GraphExecutor`·`SymbolicJitExecutor` 均经由 C99 ABI（`synop_c_autograd.h`、`synop_c_graph.h`）向 **Rust · Python（`synop.autograd`、`synop.graph`） · TypeScript（`synop-node`） · C99/C++20（`synop/graph.hpp`） · C#/Unity（`SynOP.Graph`） · Java 23（`rs.synop.graph`）** 暴露完全一致的语义。
:::

---

## 8. 当前限制与注意事项

- **静态反向构建器范围**：`IrGraph` 内置的静态反向生成器（`autodiff.rs`）当前提供 `build_ce_backward_graph` 与 `build_mse_backward_graph`。任意自定义损失函数或数据依赖分支（如 `if loss > threshold`）仍需使用 `synop-autograd` 的 `Tape` 路径。
- **原生 CPU JIT 架构限制**：`x86_jit.rs` 中的 AVX2+FMA W^X 原生 JIT 编译器仅在 `x86_64` 宿主机启用；在 `aarch64` 等非 x86 CPU 上会自动回退至 `FusedRegionIr::eval_cpu_tensors` 安全解释器路径。
- **CUDA Graph 捕获约束**：`capture_cuda_graph()` 捕获区间内不得存在宿主机同步（如 D2H 拷贝或动态内存分配）；当输入形状变化时，需在 `SymbolicJitExecutor` 的 `slot_capacity_rows` 上限内填充（padding），或经 `GuardKey7Layer` 触发重新捕获。

---

:::details 实现规范（`synop-autograd` 与 `synop-graph` 核心符号矩阵）

| 符号 | Crate / 模块 | 职责与核心不变量 |
| :--- | :--- | :--- |
| `Tape` / `TrackedTensor` / `GradStore` | `synop-autograd/src/tape.rs` | 动态反向模式自动微分磁带；`VerifiedGrads` 阻断 NaN/Inf 传播 |
| `DualTensor` / `ForwardDualGuard` | `synop-autograd/src/forward_dual.rs` | 支持 `DiffLevelId` 嵌套的前向模式 JVP 与高阶微分引擎 |
| `ImplicitIftSolver` / `NeuralOdeAdjoint` | `synop-autograd/src/implicit.rs` | 不动点隐式微分（IFT VJP）、RK4 连续时间伴随法、PINN 偏导数 |
| `IrGraph` / `GraphBuilder` / `GraphTracer` | `synop-graph/src/ir.rs`, `tracer.rs` | 基于 `ValueId(u32)`·`NodeId(u32)` 紧凑竞技场的 SSA IR 与检查点纪元 |
| `dce_pass` / `cse_pass` / `fusion_pass` | `synop-graph/src/passes.rs` | 逆向 DFS 死代码消除、纪元内交换律 CSE、`FusedAddRmsNorm`/`FusedBiasAct` |
| `general_fusion_pass` / `FusedRegionIr` | `synop-graph/src/fusion.rs` | 基于 `FusionPolicy` 的通用 DAG 子图融合与结构指纹（`structural_fingerprint`） |
| `MemoryPlanner::plan` / `PointsToAliasDb` | `synop-graph/src/passes.rs`, `alias_guard_aot.rs` | `[def_step, last_use_step]` 最优适配槽位着色（0 次分配）+ 冒险完整性验证 |
| `SymEngine` / `GuardKey7Layer` / `SymbolicJitExecutor` | `synop-graph/src/sym_engine.rs`, `tiered_jit.rs` | 符号维度证明、精度纪元与 LoRA 适配器失效缓存 |
| `GraphExecutor` / `InGraphAdamWState` | `synop-graph/src/executor.rs` | 静态缓冲区预分配、图内 `AdamW`、`capture_cuda_graph` / `replay_cuda_graph` |
| `TieredJitEngine` / `SynopModelContainer` | `synop-graph/src/tiered_jit.rs`, `x86_jit.rs` | `x86_64` AVX2+FMA JIT、PTX/SPIR-V 代码生成、AOT v3 冻结与加载 |
:::
