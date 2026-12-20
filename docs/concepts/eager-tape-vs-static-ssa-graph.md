# Eager `Tape` vs. Static SSA `IrGraph`

:::tldr
- **Goal** | Compare dynamic reverse-mode `Tape`/VJP execution in `synop-autograd` against compiled static SSA `IrGraph` execution in `synop-graph`.
- **Pipeline** | `GraphTracer` -> `IrGraph` -> `dce_pass` -> `cse_pass` -> `fusion_pass` -> `MemoryPlanner` -> `GraphExecutor` (`capture_cuda_graph` / `replay_cuda_graph`)
- **Guarantee** | `#![forbid(unsafe_code)]` across `synop-graph`, greedy best-fit static slot reuse with zero per-step allocations, and single-launch `CUgraphExec` replay.
:::

---

## 1. Two Execution Models in SynOP

Dynamic reverse-mode autodiff records operations as they execute, making Python-style debugging and arbitrary control flow straightforward. Compiled static graphs freeze the computation into an arena-backed SSA DAG before running optimizer passes, memory planning, and kernel fusion.

SynOP keeps both engines as first-class layers. Use `Tape` while prototyping irregular control flow, then compile steady-state training or inference loops into `IrGraph` and `GraphExecutor`.

:::cards
@card [EAGER] `Tape` &amp; `TrackedTensor` (`synop-autograd`)
Records `TapeNode` entries dynamically during forward execution and traverses them in reverse via `backward_from_loss()` or `backward()` to populate `GradStore`. Supports dynamic branching and implicit VJPs (`implicit_vjp`) with zero compilation step.

@card [STATIC IR] `IrGraph` (`synop-graph/src/ir.rs`)
Stores a dense arena of `ValueId`, `NodeId`, `ValueMeta`, and `IrOp` entries with checkpoint groups and rematerialization epochs. Built directly with `GraphBuilder` or captured via `GraphTracer` and `TracedTensor`.

@card [PASSES] Compiler Pipeline (`passes.rs`)
`optimize_graph` executes `DCE -> CSE -> Fusion -> DCE` (`dce_pass`, `cse_pass`, `fusion_pass`). `optimize_graph_general` swaps in `general_fusion_pass` using `FusionPolicy` to emit `FusedRegionIr` subgraphs.

@card [RUNTIME] `GraphExecutor` (`executor.rs`)
Runs `MemoryPlanner::plan` once at `compile()` or `compile_jit()` to pre-allocate `input_buffers`, `slot_buffers`, and `output_buffers`. Optionally embeds `InGraphAdamWState` and replays the entire step via `capture_cuda_graph()` and `replay_cuda_graph()`.
:::

```mermaid
flowchart TD
    subgraph EAGER["Dynamic Reverse-Mode (synop-autograd)"]
        FWD["Forward Op Execution<br/>TrackedTensor"]:::copper
        TAPE["Tape (Vec&lt;TapeNode&gt;)<br/>Recorded Per Step"]:::copper
        BWD["backward_from_loss() / backward()<br/>GradStore VJP Walk"]:::copper
    end

    subgraph STATIC["Compiled Static SSA Graph (synop-graph)"]
        TR["GraphBuilder / GraphTracer<br/>IrGraph (ValueId + NodeId + IrOp)"]:::teal
        AD["Static Graph Autodiff<br/>build_ce_backward_graph() / build_mse_backward_graph()"]:::teal
        OPT["optimize_graph()<br/>DCE -&gt; CSE -&gt; Fusion -&gt; DCE"]:::teal
        MEM["MemoryPlanner::plan()<br/>Best-Fit Linear-Scan Slots"]:::teal
        EXEC["GraphExecutor<br/>Pre-Allocated Buffers + CudaGraphExec"]:::teal
    end

    FWD --> TAPE --> BWD
    TR --> AD --> OPT --> MEM --> EXEC
    EXEC -->|"replay_cuda_graph()"| EXEC
```

---

## 2. Dynamic `Tape` vs. Compiled `IrGraph`

An eager `Tape` pays dispatch, allocation, and launch overhead on every operation of every step. Because the engine cannot inspect future nodes before executing the current one, it cannot fuse `Add + RmsNorm` or recycle intermediate buffers statically.

A static `IrGraph` sees the entire DAG up front. It eliminates dead nodes, deduplicates pure expressions, merges memory-bound sequences into single fused kernels, and packs intermediate tensors into reusable slots before step one runs.

:::compare
@col bad Dynamic Reverse-Mode `Tape` (Eager)
- Allocates `TapeNode` records and intermediate buffers on every forward step.
- Dispatches each kernel individually from the host, exposing launch latency on small tensors.
- Cannot prove cross-op liveness globally, so peak activation memory stays near the sum of saved tensors.
- Re-interprets the same op sequence every iteration without fusion or graph replay.

@col good Static SSA `IrGraph` + `GraphExecutor`
- Runs `dce_pass` (reverse DFS from `graph.outputs`), epoch-scoped `cse_pass`, and `fusion_pass` (`FusedAddRmsNorm`, `FusedBiasAct`).
- Computes `[def_step, last_use_step]` intervals in `MemoryPlanner` to reuse `SlotSpec` buffers with zero per-step allocations.
- Builds static backward graphs (`build_ce_backward_graph`, `build_mse_backward_graph`) with checkpoint rematerialization before optimization.
- Captures forward, backward, and optional in-graph `AdamW` into one `CudaGraphExec` launched by `cuGraphLaunch`.
:::

---

## 3. From Tracing to Single-Launch CUDA Graph Replay

`GraphExecutor::compile()` freezes the graph structure and runs `optimize_graph` when `optimize` is enabled. For CPU workloads, `compile_jit()` runs `optimize_graph_general` and pairs `FusedRegionIr` nodes with `PointsToAliasDb` verification and native `x86_64` AVX2+FMA JIT emission.

:::steps
#### 1. Capture or build the SSA graph
Record ops through `GraphTracer` and `TracedTensor` or emit `IrOp` nodes directly via `GraphBuilder`. Inputs map to `StorageLoc::Input(slot)` and trainable weights map to `StorageLoc::Param(param_idx)`.

#### 2. Append static backward and checkpoint epochs
Call `build_ce_backward_graph` or `build_mse_backward_graph` to emit static VJP nodes directly inside the same `IrGraph`. Activation rematerialization epochs trade extra compute for bounded memory before passes run.

#### 3. Run DCE, CSE, and fusion passes
`optimize_graph` executes `dce_pass`, `cse_pass`, `fusion_pass`, and a trailing `dce_pass`. Redundant `Add + RmsNorm` pairs collapse into `FusedAddRmsNorm`, and `AddBias + Activation` collapses into `FusedBiasAct`.

#### 4. Plan static buffer slots with linear-scan coloring
`MemoryPlanner::plan` pins inputs, params, and outputs, then tracks `[def_step, last_use_step]` across live compute nodes in topological order. Each intermediate receives the smallest free `SlotSpec` with matching `ScalarDType` whose `slot_free_after < my_def`.

#### 5. Pre-allocate and optionally capture a CUDA Graph
`GraphExecutor` allocates `input_buffers`, `slot_buffers`, and `output_buffers` once during compilation. Calling `enable_in_graph_adamw()` folds optimizer updates into the graph, and `capture_cuda_graph()` records one `CudaGraphExec` for repeated `replay_cuda_graph()` calls.
:::

---

## 4. Compiler Pass and Type Reference

:::details `synop-autograd` and `synop-graph` Core Symbols Matrix
| Symbol | Crate / Module | Role / Key Invariant |
| :--- | :--- | :--- |
| `Tape` / `TrackedTensor` | `synop-autograd/src/tape.rs` | Dynamic reverse-mode tape storing `TapeNode` records; populates `GradStore`. |
| `IrGraph` / `GraphBuilder` | `synop-graph/src/ir.rs` | Dense arena SSA IR indexed by `ValueId(u32)` and `NodeId(u32)`. |
| `dce_pass` | `synop-graph/src/passes.rs` | Marks unreachable non-source nodes dead via reverse DFS from `graph.outputs`. |
| `cse_pass` | `synop-graph/src/passes.rs` | Commutative, epoch-scoped deduplication keyed by `CseKey`. |
| `fusion_pass` | `synop-graph/src/passes.rs` | Rewrites `Add + RmsNorm -> FusedAddRmsNorm` and `AddBias + Act -> FusedBiasAct`. |
| `general_fusion_pass` | `synop-graph/src/fusion.rs` | Policy-driven DAG subgraph fusion emitting `FusedRegionIr`. |
| `MemoryPlanner::plan` | `synop-graph/src/passes.rs` | Greedy best-fit linear-scan coloring returning `naive_intermediate_bytes` vs. `planned_intermediate_bytes`. |
| `GraphExecutor::compile` | `synop-graph/src/executor.rs` | Runs `optimize_graph`, builds `MemoryPlan`, and pre-allocates static buffers once. |
| `GraphExecutor::compile_jit` | `synop-graph/src/executor.rs` | Runs `optimize_graph_general`, `PointsToAliasDb` checks, and `x86_64` AVX2+FMA W^X JIT prep. |
| `capture_cuda_graph` | `synop-graph/src/executor.rs` | Captures stream execution into `CudaGraphExec` for `cuGraphLaunch` replay. |
| `InGraphAdamWState` | `synop-graph/src/executor.rs` | Holds `m_bufs`, `v_bufs`, and `step_counter` inside `GraphExecutor` for fused training steps. |
:::
