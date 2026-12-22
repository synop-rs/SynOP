# Eager `Tape` vs Static SSA `IrGraph`

:::tldr
- **Problem Solved** | PyTorch-style eager autograd excels at dynamic branching and debugging, yet every step repeats kernel-launch overhead, temporary buffer allocations, and inter-kernel HBM round-trips. Conversely, pure static graphs struggle with dynamic shapes (variable sequence lengths and branching).
- **Unified Design** | SynOP co-locates `synop-autograd`'s eager engines (reverse-mode `Tape`, forward-mode `DualTensor`, implicit differentiation `ImplicitIftSolver`, and `NeuralOdeAdjoint`) alongside `synop-graph`'s static SSA compiler (`IrGraph` → `DCE`/`CSE`/`Fusion` → `MemoryPlanner` → `SymbolicJitExecutor`, `TieredJitEngine`, and `CudaGraphExec`) on top of a single `DenseTensor`.
- **Runtime & Language Support** | `#![forbid(unsafe_code)]` across `synop-graph` IR, passes, and memory planner; zero dynamic allocations per step via static slot reuse; dynamic-shape caching through `GuardKey7Layer`; and equal support across **Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23**.
:::

---

## 1. How Existing Frameworks Handle Differentiation

Autodiff design in deep learning frameworks has evolved around one central axis: **"Should the graph be built at runtime, or fixed before execution?"**

- **PyTorch (Dynamic Autograd → Optional Graph Compilation)**:
  - By default, every tensor operation executed by PyTorch's C++ `Autograd` engine constructs a dynamic backward DAG of `grad_fn` nodes and edges on the fly (Define-by-Run). Python `if`/`for` branches and debuggers work naturally, but the graph is discarded after `loss.backward()`, repeating kernel-launch latency and temporary allocations on every step.
  - To offset that cost, `torch.compile` (TorchDynamo + AOTAutograd + Inductor) captures forward and backward passes together for kernel fusion and static buffer reuse. However, dynamic shapes or Python side effects trigger graph breaks and recompilation overhead.

```mermaid
flowchart LR
    PT1["Forward op invocation"]:::copper
    PT2["Immediate kernel launch"]:::copper
    PT3["Record dynamic grad_fn DAG"]:::copper
    PT4["loss.backward() reverse pass"]:::teal
    PT5["Discard DAG and update params"]:::slate
    PT6["torch.compile: Dynamo/AOTAutograd fusion"]:::teal
    PT1 --> PT2 --> PT3 --> PT4 --> PT5
    PT1 --> PT6 --> PT5
```

- **TensorFlow (Static Graph → Eager Tape + AutoGraph)**:
  - TensorFlow 1.x followed a Define-and-Run model: declare a computation graph (`tf.Graph`) first and statically insert backward operations into that same graph. It excelled at deployment and optimization, but dynamic control flow and debugging were cumbersome.
  - TensorFlow 2.x switched to eager execution with `tf.GradientTape` by default, recording operations onto a tape. Performance-critical regions opt into `@tf.function` + AutoGraph to trace Python functions into static graphs for XLA compilation.

```mermaid
flowchart LR
    TF0["v1 / @tf.function"]:::slate
    TF1["v2: Enter GradientTape"]:::copper
    TF2["Eager exec and tape recording"]:::copper
    TF3["tape.gradient() reverse trace"]:::teal
    TF4["apply_gradients() update"]:::slate
    TF5["Trace static tf.Graph"]:::teal
    TF6["XLA compile and batch execute"]:::teal
    TF1 --> TF2
    TF2 --> TF3
    TF3 --> TF4
    TF0 --> TF5
    TF5 --> TF6
    TF6 --> TF4
```

- **JAX (Functional Tracing + `jvp`/`vjp`/`transpose` Transforms)**:
  - JAX feeds abstract tracers through stateless pure functions to extract an SSA intermediate representation (`Jaxpr`), then composes program transforms—forward-mode (`jvp`), reverse-mode (`vjp`), and `transpose`—to unify higher-order differentiation with XLA compilation.
  - This yields clean mathematical composability and aggressive XLA fusion, at the cost of requiring side-effect-free code and routing mutable state or data-dependent control flow through primitives like `lax.cond` and `lax.scan`.

```mermaid
flowchart LR
    JX1["Pure function + Tracer inputs"]:::copper
    JX2["Extract Jaxpr SSA IR"]:::copper
    JX3["jvp / vjp / transpose transforms"]:::teal
    JX4["XLA HLO optimization and fusion"]:::teal
    JX5["Invoke compiled executable"]:::slate
    JX6["Return new parameter pytree"]:::slate
    JX1 --> JX2
    JX2 --> JX3
    JX3 --> JX4
    JX4 --> JX5
    JX5 --> JX6
```

| Framework | Default Differentiation Model | Graph Construction / Diff Timing | Strengths | Key Trade-off |
| :--- | :--- | :--- | :--- | :--- |
| **PyTorch** | Dynamic `grad_fn` DAG (+ `AOTAutograd`) | Recorded at runtime (extracted ahead with `torch.compile`) | Natural branching and debugging, broad ecosystem | Per-step launch/alloc cost; graph breaks on dynamic branches |
| **TensorFlow** | `tf.GradientTape` (+ `@tf.function`) | Static in v1 / runtime tape & XLA in v2 | Mature static production optimization and deployment | Behavioral divergence between tape and `@tf.function` paths |
| **JAX** | `Jaxpr` transforms (`jvp`, `vjp`, `grad`) | Traced then compiled (XLA) | Composable higher-order & forward-mode AD, strong fusion | Pure-function restriction; recompilation on shape change |
| **SynOP** | `Tape`, `DualTensor`, `IFT/ODE` + static `IrGraph` | Chosen per workload (shared `DenseTensor`) | Coexistence of eager, static compiled, forward-mode, and implicit AD | Static `IrGraph` backward builders target CE/MSE losses |

SynOP separates the strengths of each lineage so Python-friendly dynamic research and specialized differentiation (`Tape`, `DualTensor`, `IFT/ODE`) coexist with zero-allocation static SSA compilation (`IrGraph` + `MemoryPlanner` + `CudaGraphExec`) over the same tensor representation.

```mermaid
flowchart LR
    SY1["Single DenseTensor"]:::copper
    SY2["Eager path: Tape / Dual / IFT"]:::copper
    SY3["Verify via VerifiedGrads and update"]:::slate
    SY4["Static path: IrGraph + Bwd gen"]:::teal
    SY5["DCE/CSE/Fusion + Slot planning"]:::teal
    SY6["CUDA Graph / JIT batch replay"]:::slate
    SY1 --> SY2
    SY2 --> SY3
    SY1 --> SY4
    SY4 --> SY5
    SY5 --> SY6
```

---

## 2. Key Terms to Know First

- **Eager / Define-by-Run Autograd**: Executes each kernel immediately when called while appending a record (`TapeNode`) onto a tape for backward execution. Models with Python `if`/`for` branches or data-dependent structure can be differentiated directly.
- **Reverse-Mode VJP (`Tape`) vs Forward-Mode JVP (`DualTensor`)**:
  - **Reverse-Mode (VJP)**: Differentiates backward from a scalar loss $L$ to all parameters (optimal for $\mathbb{R}^N \to \mathbb{R}^1$, the default for deep learning training).
  - **Forward-Mode (JVP)**: Propagates primal values and tangent vectors $(x, \dot{x})$ together as a pair (`DualTensor`) (essential for $\mathbb{R}^1 \to \mathbb{R}^M$, Jacobian-vector products, higher-order derivatives, and PINN PDEs).
- **SSA (Static Single Assignment) IR**: An intermediate representation where every value (`ValueId`) is defined exactly once and remains immutable thereafter. Because values are never overwritten, dead-code elimination (`DCE`), common-subexpression elimination (`CSE`), and lifetime-interval (`[def_step, last_use_step]`) buffer reuse are mathematically sound.
- **Kernel Fusion**: Combines consecutive memory-bound operations such as `Add` followed by `RmsNorm` into a single kernel (`FusedAddRmsNorm`, `FusedRegionIr`), eliminating intermediate HBM (VRAM) write-and-read round-trips.
- **Activation Checkpointing (Recomputation)**: Saves only segment boundary activations during the forward pass and recomputes interior segments during the backward pass (`begin_checkpoint`/`end_checkpoint`), lowering peak VRAM usage.
- **CUDA Graph (`CUgraphExec`)**: Records hundreds of individual GPU kernel launches into a stream once (`capture_cuda_graph`), then replays the entire step with a single `cuGraphLaunch` (`replay_cuda_graph`) to eliminate host CPU dispatch latency.

---

## 3. The Problem and SynOP's Approach

Deep learning frameworks continually trade off two competing demands:

1. **Bottlenecks of pure eager (`Tape`) execution**:
   - At small batch sizes or during decoding steps, host CPU kernel-launch latency outweighs GPU compute time.
   - Elementwise chains like `Add → RmsNorm` and `Bias → GELU` incur repeated HBM reads and writes.
   - Because future operations are unknown until invoked, intermediate activation buffers cannot be reused globally.
2. **Limits of pure static graphs**:
   - Conditional branches, variable sequence lengths, and fixed-point iterations (DEQ/Neural ODE) trigger recompilation storms whenever shapes shift.

SynOP resolves this tension through **dual execution plus a symbolic guard layer**:
- For **exploration, dynamic control flow, and scientific ML differentiation**, use `synop-autograd`'s `Tape` (reverse-mode), `DualTensor` (forward-mode and higher-order derivatives), `ImplicitIftSolver` (fixed-point implicit differentiation), and `NeuralOdeAdjoint` (continuous-time adjoint).
- For **repeated training and high-throughput inference loops**, capture a static SSA `IrGraph` via `GraphTracer` or `GraphBuilder`, then compile through `optimize_graph` → `MemoryPlanner` → `GraphExecutor` to run with **zero per-step allocations, fused kernels, in-graph `AdamW`, and single-call `CUgraphExec` replay**.
- For **variable sequence lengths, precision switches, or LoRA adapter swaps**, `SymEngine` + `GuardKey7Layer` (`SymbolicGuardCache`) + `SymbolicJitExecutor` key compiled plans by symbolic dimensions, precision epoch, and adapter tag to avoid unnecessary recompilation.

---

## 4. How Backpropagation Actually Works Inside Both Engines

Both engines implement the same chain rule, yet differ fundamentally in **when and how gradients are computed, accumulated, and stored**.

### 4-1. Runtime Backprop in Dynamic `Tape` (`synop-autograd/src/tape.rs`)
1. **Forward recording (`OpRecord`)**: Calling `tape.matmul(&a, &b)` or `tape.sdpa(...)` runs the kernel immediately and pushes `(requires_grad, OpRecord)` onto `Tape.nodes: Vec<TapeNode>`. Each `OpRecord` stores only the minimal input handles (`NodeId`) and auxiliary statistics (`rstd` for `RmsNorm`; `lse` and `o` for `SDPA`) required by the local derivative formula.
2. **Single reverse VJP sweep**: `backward_from_loss(loss_id)` allocates `GradStore { grads: Vec<Option<DenseTensor>> }` sized to the node count, seeds the loss slot with upstream gradient `1.0`, and walks `nodes` backward (`(0..len).rev()`) in a single pass.
3. **Local VJP execution & fan-out accumulation**:
   - If the current node holds an upstream gradient $dY$, its local VJP kernel runs immediately (for example, $Y = A B^T$ computes $dA = dY \cdot B$ and $dB = dY^T \cdot A$).
   - When a tensor feeds multiple consumers—residual connections (`x + f(x)`) or tied weights—`GradStore::accumulate()` adds into `grads[target]` via `add(ctx, &existing, &grad)` if already populated, or inserts it directly otherwise.
4. **Numeric safety gate**: Once backprop finishes, `VerifiedGrads::verify()` checks a 4-byte device latch for `NaN`/`Inf` before handing gradients to `AdamW::step`, preventing corrupted gradients from poisoning weights.

### 4-2. Compile-Time Backprop in Static SSA `IrGraph` (`synop-graph/src/autodiff.rs`)
1. **Lowering backprop itself into SSA nodes**: `build_ce_backward_graph` and `build_mse_backward_graph` do not differentiate at runtime; instead, **at compile time they append backward `IrOp` nodes (`RmsNormBwd`, `SwiGluBwd`, `CausalSdpaBwd`, `EmbeddingBwd`, etc.) right after the forward `IrGraph` to emit a single joint graph (`joint: IrGraph`)**.
2. **Static `grad_map` and explicit `Add` nodes**: Walking forward nodes in reverse topological order (`(0..fwd_node_count).rev()`), the builder maps each value's gradient `ValueId` in `grad_map: HashMap<ValueId, ValueId>`. Fan-out accumulation emits an explicit `IrOp::Add` node directly into the graph.
3. **Why checkpointing uses recomputation epochs (`epoch = g + 1`)**:
   - When `enable_checkpointing == true` and backprop enters checkpoint region `g` for the first time, forward nodes of region `g` are cloned from boundary `ValueId`s under a new epoch (`epoch = g + 1`) via `val_remat_map` and inserted immediately before their corresponding backward nodes.
   - **Why epochs must stay separate**: If `cse_pass` merged forward nodes (`epoch = 0`) with recomputed nodes (`epoch = g + 1`), forward activations would remain live until the end of backprop, completely erasing the memory savings. SynOP's `cse_pass` deduplicates **strictly within the same epoch**, allowing forward intermediates to expire early so `MemoryPlanner` immediately recycles their buffer slots.
4. **Single-DAG optimization across forward, backward, and optimizer**: Because forward and backward live in one `IrGraph`, `dce_pass` prunes unused branches end-to-end, and `fusion_pass` + `MemoryPlanner` reuse expired forward activation slots directly for backward gradient buffers.

### 4-3. Tape-Free Specialized Differentiation (`DualTensor`, `IFT`, `Neural ODE`)
- **Forward-mode `DualTensor`**: Computes both value $y$ and tangent $\dot{y} = J_f(x)\dot{x}$ in a single forward pass with no backward tape (nested `DiffLevelId` supports second- and higher-order derivatives).
- **Implicit differentiation (`ImplicitIftSolver` & `NeuralOdeAdjoint`)**: Storing full trajectories of fixed-point iterations $z^* = f_\theta(z^*, x)$ or continuous-time ODE integrations on a tape explodes memory linearly with step count. SynOP solves the Implicit Function Theorem (IFT) linear system at the converged point $z^*$ or integrates the continuous adjoint equation backward, obtaining exact gradients in $O(1)$ memory.

---

## 5. Core Architecture

:::cards
- **Eager Autodiff (`synop-autograd`)** | Provides reverse-mode `Tape`, `TrackedTensor`, `GradStore`, and `VerifiedGrads`; forward-mode `DualTensor` (nested `DiffLevelId`); and implicit `ImplicitIftSolver`, `NeuralOdeAdjoint`, and `pinn_pde_derivatives`
- **Static SSA IR & Passes (`synop-graph`)** | Dense-arena `IrGraph` (`ValueId`, `NodeId`, `IrOp`), static backprop (`build_ce_backward_graph`, `build_mse_backward_graph`), `DCE → CSE (epoch-scoped) → Fusion → DCE`, and policy-driven `general_fusion_pass` (`FusedRegionIr`)
- **Memory Planner & Alias Verification** | `MemoryPlanner::plan` performs linear-scan best-fit coloring over `[def_step, last_use_step]` for zero per-step allocations; `PointsToAliasDb::verify_hazard_free` blocks buffer-overwrite hazards ahead of execution
- **Tiered JIT, AOT, & CUDA Graph** | `SymbolicJitExecutor` + `GuardKey7Layer` (symbolic shape, precision epoch, LoRA tag), `TieredJitEngine` (`x86_64` AVX2+FMA JIT / PTX & SPIR-V codegen / `SynopModelContainer` AOT v3), and `GraphExecutor::capture_cuda_graph` + `InGraphAdamWState`
:::

```mermaid
flowchart TD
    subgraph EAGER["Eager Engine (synop-autograd)"]
        FWD["Forward execution<br/>TrackedTensor / DualTensor"]:::copper
        TAPE["Dynamic recording<br/>Tape(VJP) · ForwardDual(JVP) · IFT/ODE"]:::copper
        BWD["Backprop and verification<br/>GradStore -> VerifiedGrads"]:::copper
    end

    subgraph STATIC["Static SSA Compiler (synop-graph)"]
        TR["Graph construction<br/>GraphTracer / GraphBuilder -> IrGraph"]:::teal
        AD["Static autodiff and checkpointing<br/>build_ce/mse_backward_graph + remat epochs"]:::teal
        OPT["Optimization passes<br/>DCE -> CSE -> Fusion(FusedRegionIr) -> DCE"]:::teal
        MEM["Memory and safety verification<br/>MemoryPlanner (linear scan) + PointsToAliasDb"]:::teal
        EXEC["Execution backends<br/>GraphExecutor · SymbolicJitExecutor · CudaGraphExec"]:::teal
    end

    FWD --> TAPE --> BWD
    TR --> AD --> OPT --> MEM --> EXEC
    EXEC -->|"replay_cuda_graph() / GuardKey7Layer cache hit"| EXEC
```

---

## 6. Comparison with Conventional Approaches

:::compare
- **Eager `Tape` Alone** | Allocates fresh `TapeNode` entries and intermediate buffers every step. Global lifetimes are invisible, increasing peak activation memory, and neither cross-op fusion (`Add + RmsNorm`) nor single `cuGraphLaunch` replay is possible.
- **Static SSA `IrGraph` + `SymbolicJitExecutor`** | Runs `optimize_graph` and `MemoryPlanner::plan` once at compile time to preallocate `SlotSpec` buffers for zero dynamic allocations per step. Bundles forward, backward, and `InGraphAdamWState` into one `CudaGraphExec`, while `GuardKey7Layer` caches symbolic shapes to minimize recompilation.
:::

---

## 7. Execution Flow and 6-Language Mapping

:::steps
1. **Pick the execution mode**: Use `synop-autograd` (`Tape`, `DualTensor`, or `ImplicitIftSolver`) for data-dependent control flow, higher-order derivatives, and PINN/ODE research.
2. **Capture the SSA graph and attach static backprop**: Wrap repeatable training or inference blocks with `GraphTracer` (or `GraphBuilder`) to emit `IrGraph`, adding `checkpoint` boundaries and `build_ce_backward_graph`/`build_mse_backward_graph` as needed.
3. **Optimize passes and plan static slots**: `GraphExecutor::compile()` (or `compile_jit()` for CPU fusion) runs `DCE → CSE → Fusion → DCE` and `MemoryPlanner::plan`, preallocating `input_buffers`, `slot_buffers`, and `output_buffers` once and validating hazard freedom via `PointsToAliasDb`.
4. **Enable in-graph optimizer and replay CUDA Graphs**: In training loops, call `enable_in_graph_adamw()` to fold optimizer steps into the graph, then loop `capture_cuda_graph()` → `replay_cuda_graph()`. For deployment, freeze with `TieredJitEngine::freeze_to_aot_v3_bytes()` into a `SynopModelContainer`.
5. **Call identically from all 6 development languages**: `Tape`, `AdamW`, `GraphBuilder`, `IrGraph`, `GraphExecutor`, and `SymbolicJitExecutor` are exposed over the C99 ABI (`synop_c_autograd.h`, `synop_c_graph.h`) with identical semantics in **Rust · Python (`synop.autograd`, `synop.graph`) · TypeScript (`synop-node`) · C99/C++20 (`synop/graph.hpp`) · C#/Unity (`SynOP.Graph`) · Java 23 (`rs.synop.graph`)**.
:::

---

## 8. Current Limitations and Caveats

- **Static backward builder coverage**: `IrGraph`'s compile-time backward generator (`autodiff.rs`) currently provides `build_ce_backward_graph` and `build_mse_backward_graph`. Arbitrary custom losses or data-dependent branches (e.g., `if loss > threshold`) should run on `synop-autograd`'s `Tape` path.
- **Native CPU JIT target constraint**: The AVX2+FMA W^X native JIT compiler in `x86_jit.rs` is active only on `x86_64` hosts; non-x86 CPUs such as `aarch64` automatically fall back to the safe `FusedRegionIr::eval_cpu_tensors` interpreter.
- **CUDA Graph capture constraints**: `capture_cuda_graph()` forbids host synchronization inside the capture window (no D2H copies or dynamic allocations). When input shapes vary, either pad within `SymbolicJitExecutor`'s `slot_capacity_rows` ceiling or recapture under a new `GuardKey7Layer`.

---

:::details Implementation Specification (Core `synop-autograd` and `synop-graph` Symbol Matrix)

| Symbol | Crate / Module | Role & Key Invariant |
| :--- | :--- | :--- |
| `Tape` / `TrackedTensor` / `GradStore` | `synop-autograd/src/tape.rs` | Dynamic reverse-mode autodiff tape; `VerifiedGrads` blocks NaN/Inf propagation |
| `DualTensor` / `ForwardDualGuard` | `synop-autograd/src/forward_dual.rs` | Forward-mode JVP and higher-order derivatives via nested `DiffLevelId` |
| `ImplicitIftSolver` / `NeuralOdeAdjoint` | `synop-autograd/src/implicit.rs` | Fixed-point implicit differentiation (IFT VJP), RK4 continuous adjoint, PINN PDEs |
| `IrGraph` / `GraphBuilder` / `GraphTracer` | `synop-graph/src/ir.rs`, `tracer.rs` | Dense-arena SSA IR (`ValueId(u32)`, `NodeId(u32)`) with checkpoint epochs |
| `dce_pass` / `cse_pass` / `fusion_pass` | `synop-graph/src/passes.rs` | Reverse-DFS DCE, epoch-scoped commutative CSE, `FusedAddRmsNorm`/`FusedBiasAct` |
| `general_fusion_pass` / `FusedRegionIr` | `synop-graph/src/fusion.rs` | `FusionPolicy`-driven general DAG subgraph fusion with `structural_fingerprint` |
| `MemoryPlanner::plan` / `PointsToAliasDb` | `synop-graph/src/passes.rs`, `alias_guard_aot.rs` | Best-fit slot coloring on `[def_step, last_use_step]` (0 allocs) + hazard verification |
| `SymEngine` / `GuardKey7Layer` / `SymbolicJitExecutor` | `synop-graph/src/sym_engine.rs`, `tiered_jit.rs` | Symbolic dimension proofs; invalidation cache keyed by precision epoch & LoRA tag |
| `GraphExecutor` / `InGraphAdamWState` | `synop-graph/src/executor.rs` | Static buffer preallocation, in-graph `AdamW`, `capture_cuda_graph` / `replay_cuda_graph` |
| `TieredJitEngine` / `SynopModelContainer` | `synop-graph/src/tiered_jit.rs`, `x86_jit.rs` | `x86_64` AVX2+FMA JIT, PTX/SPIR-V codegen, AOT v3 freeze/load |
:::
