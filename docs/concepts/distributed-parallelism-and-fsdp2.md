# Distributed Parallelism, `DeviceMesh`, and `FSDP2`

:::tldr
- **Problem Solved** | Memory limits when training or serving massive models, ultra-long contexts, or sparse MoEs beyond a single GPU's `VRAM`, plus the complexity of tangled communication groups and sharding code across `DP`/`FSDP`/`TP`/`CP`/`EP`/`PP`.
- **Unified Design** | `synop-dist` orthogonally composes **FSDP2/HSDP**, **Tensor/Sequence Parallel**, **Ring & Ulysses Context Parallel** (0-D2H), **MoE Expert Parallel**, **1F1B Pipeline Parallel**, and **MagiSparse CP** on top of an N-dimensional process grid **`DeviceMesh`** and placement spec **`DTensor`** (`Shard`, `Replicate`, `Partial`).
- **Runtime & Language Support** | Loads `libnccl.so.2` via runtime `dlopen` with zero vendor SDK linking (`NcclCollectiveBackend`), falls back automatically to `InProcessCollectiveBackend` on CPU/test hosts, and exposes the same API across **6 host languages (Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23)**.
:::

---

## 1. Core Terms to Know First

- **Collective Communication**: Core communication primitives that exchange or reduce tensors across multiple GPUs (ranks).
  - **`AllReduce`**: Sums (or averages) tensors across all ranks so every rank receives the identical result (`DDP`, `Rowwise TP`).
  - **`AllGather`**: Collects every rank's shard to reconstruct the full tensor (before `FSDP2` forward, or reconstructing `SP` inputs).
  - **`ReduceScatter`**: Sums tensors across all ranks while simultaneously splitting the result into per-rank shards (`FSDP2` backward gradient sharding).
  - **`AllToAll`**: Exchanges distinct slices 1:1 from every rank to every destination rank (`Ulysses CP`, `MoE EP`).
  - **`Send / Recv (P2P)`**: Point-to-point handoff of activations or KV blocks between adjacent ranks (`Ring Attention CP`, `1F1B Pipeline`).
- **`DeviceMesh` and `DTensor`**:
  - **`DeviceMesh`**: Organizes GPUs into an **N-dimensional grid** such as `(dp, tp)` or `(dp_replicate, dp_shard, cp, tp)` and creates an independent communicator group (`MeshAxisGroup`) along each axis.
  - **`DTensor`**: Declares how a global tensor is distributed along each `DeviceMesh` axis using **`Placement::Shard(dim)`**, **`Placement::Replicate`**, or **`Placement::Partial`**, and automatically emits transition collectives via `redistribute()`.
- **The 5 Axes of Parallelism (`5D Parallelism`)**:
  - **`DP` / `FSDP2` / `HSDP`**: Splits data; **`FSDP2`** (ZeRO-3) also shards parameters, gradients, and optimizer state by $N$, reconstructing weights with `AllGather` only right before compute. **`HSDP`** is a 2D hybrid that shards inside a node (`dp_shard`) and replicates across nodes (`dp_replicate`).
  - **`TP` (Tensor Parallel) & `SP` (Sequence Parallel)**: Splits matrix-multiply output columns (`Colwise`) or input rows (`Rowwise`) across GPUs, and shards LayerNorm/Dropout activations along the sequence axis to eliminate duplicate memory.
  - **`CP` (Context Parallel)**: Splits ultra-long sequences across GPUs for attention. **`RingAttentionCp`** rotates KV blocks around a ring and merges with `LSE`; **`UlyssesAllToAllCp`** flips sequence sharding into head sharding via `AllToAll` for local FlashAttention.
  - **`EP` (Expert Parallel)**: Places MoE experts on distinct GPUs and routes tokens via `AllToAll` to the owning expert GPU.
  - **`PP` (Pipeline Parallel, `1F1B`)**: Splits layers into pipeline stages and uses a `1 Forward – 1 Backward` schedule to cap in-flight microbatches at the stage count $P$.

---

## 2. The Problem and SynOP's N-Dimensional Distributed Design

Implementing parallelism strategies one by one creates two severe bottlenecks:
1. **Combinatorial explosion**: Combining `FSDP2`, `TP`, `Ring CP`, and `MoE EP` by manually computing `world_rank` and splitting NCCL communicators inside every module rapidly breeds bugs.
2. **Host round-trip stalls**: Pulling tensors back to the CPU (`.to_f32_vec`) for packing, unpacking, or attention merging around collectives destroys NVLink bandwidth and kills compute-communication overlap.

SynOP `synop-dist` designs every parallelism primitive to reference only **`DeviceMesh` axis names (`"dp_shard"`, `"tp"`, `"cp"`, `"ep"`, `"pp"`)**, and executes `RingAttentionCp`, `UlyssesAllToAllCp`, and the `FSDP2` device path with **0-D2H device-resident ops (`sdpa`, `cascade_merge_lse`, `permute_nd`)**.

| Parallelism Axis | Key SynOP Types (`synop-dist`) | Primary Collective | Memory Savings / Effect |
| :--- | :--- | :--- | :--- |
| **Mesh · Distributed Tensor** | `DeviceMesh`, `DTensor`, `Placement` | `redistribute()` | Automatic N-D axis grouping and `Shard`/`Replicate`/`Partial` transitions |
| **Data · Sharding (`dp`)** | `DdpGroup`, `FullyShardedModel` (`fully_shard`, `FSDP2`/`HSDP`) | `AllGather` + `ReduceScatter` | $1/N_{\text{shard}}$ params, grads, and optimizer states; supports `ReshardAfterForward` & `CpuOffloadPolicy` |
| **Tensor · Sequence (`tp`)** | `ColwiseParallelLinear`, `RowwiseParallelLinear`, `TensorParallelMlp` | `AllReduce` or `AllGather`/`ReduceScatter` (SP) | Splits single-layer weights and activations |
| **Context (`cp`)** | `RingAttentionCp`, `UlyssesAllToAllCp`, `MagiSparseCpEngine` | `send_recv_ring` or `AllToAll` | **0-D2H device-resident** (`sdpa` + `cascade_merge_lse` + `permute_nd`); skips future KV blocks under causal masks |
| **Expert (`ep`)** | `MoEAllToAllDispatcher`, `LatentMoEAllToAllDispatcher` | `AllToAll` (Dispatch + Combine) | Shards expert weights + latent compression (`LatentMoE`) cuts traffic up to 4× |
| **Pipeline (`pp`)** | `PipelineSchedule1F1B` (`Warmup → Steady 1F1B → Cooldown`) | P2P stage handoff | Guarantees in-flight activations $\le P$ |

---

## 3. Core Architecture

:::cards
@card [N-D Mesh · `DTensor`] `mesh.rs` · `dtensor.rs`
`DeviceMesh` constructs arbitrary-dimensional process grids such as `(dp_replicate, dp_shard, cp, tp)` with per-axis subgroups, while `DTensor` validates and executes all `Placement` transitions including uneven sharding.

@card [FSDP2 · HSDP Engine] `fsdp2.rs`
Provides `FullyShardedModel`, matching PyTorch 2.x `fully_shard` semantics. Supports `MixedPrecisionPolicy`, `ReshardAfterForwardPolicy`, asynchronous overlap on `CommStreamPool`, gradient bucket coalescing, `no_sync` accumulation, and optional `CpuOffloadPolicy`.

@card [Device-Resident CP · TP · EP · PP] `parallel.rs` · `magisparse.rs`
Offers composable `RingAttentionCp` (ring KV rotation + `sdpa` + `cascade_merge_lse`), `UlyssesAllToAllCp` (rank-5 `permute_nd` + `AllToAll` + `sdpa`), `Colwise/RowwiseParallelLinear`, `MoEAllToAllDispatcher`/`LatentMoEAllToAllDispatcher`, `PipelineSchedule1F1B`, and `MagiSparseCpEngine`.

@card [Dynamic NCCL · Zero-SDK Backend] `nccl_sys.rs` · `backend.rs`
Populates `NcclApiVTable` by calling `dlopen` on `libnccl.so.2` at runtime with no compile-time NCCL headers or static linking. On single-host CPU/CI machines, `InProcessCollectiveBackend` implements the same `CollectiveBackend` interface for bit-exact parity testing.
:::

```mermaid
flowchart TD
    subgraph MESH["1. N-D Process Grid & Tensor Placement"]
        DM["DeviceMesh<br/>(dp_replicate × dp_shard × cp × tp × ep × pp)"]:::copper
        DT["DTensor (Placement: Shard · Replicate · Partial)"]:::copper
    end

    subgraph STRAT["2. Composable Parallelism Modules (synop-dist)"]
        FSDP["FSDP2 / HSDP (fully_shard)<br/>AllGather · ReduceScatter · Prefetch"]:::teal
        TP["Tensor / Sequence Parallel<br/>Colwise · Rowwise · SP"]:::teal
        CP["Context Parallel (0 D2H)<br/>RingAttentionCp · UlyssesAllToAllCp · MagiSparse"]:::teal
        EP["Expert & Pipeline Parallel<br/>MoEAllToAll · LatentMoE · 1F1B PP"]:::teal
    end

    subgraph BACK["3. Dynamic Collective Backend (Zero-SDK)"]
        NCCL["NcclCollectiveBackend<br/>Runtime dlopen(libnccl.so.2) + CommStreamPool"]:::copper
        INP["InProcessCollectiveBackend<br/>Single-Node CPU/Local Parity Checks"]:::copper
    end

    DM --> DT --> FSDP & TP & CP & EP
    FSDP & TP & CP & EP --> NCCL & INP
```

---

## 4. Comparison with Traditional Approaches

:::compare
@col bad Manual Communicator Management + Static NCCL Builds
- Every combination of `DDP`/`FSDP`/`TP`/`CP` scatters rank math and communicator splitting across model code.
- Without CUDA and NCCL SDKs installed on the build host, cross-compilation and CPU-only test builds fail.
- Pulling tensors down to the CPU inside distributed wrappers tanks multi-GPU scaling efficiency.

@col good SynOP `DeviceMesh` + 0-D2H Composable Parallelism + Dynamic NCCL
- All parallelism modules compose orthogonally via `DeviceMesh` axis names (`"dp_shard"`, `"tp"`, `"cp"`, `"ep"`, `"pp"`).
- Runtime `dlopen` of `libnccl.so.2` preserves the **single binary, zero vendor SDK** rule while letting `InProcessCollectiveBackend` verify numerical parity of every strategy on CPU.
- `RingAttentionCp`, `UlyssesAllToAllCp`, and the `FSDP2` device path execute on-device via `sdpa`, `cascade_merge_lse`, and `permute_nd` with **zero host round-trips**.
:::

---

## 5. Execution Flow and Integration Across 6 Host Languages

:::steps
#### 1. Create a `DeviceMesh` and Name Its Axes
Initialize `DeviceMesh` over available GPUs (or local test ranks), for example with `mesh_shape = [2, 2]` and `dim_names = ["dp_shard", "cp"]`.

#### 2. Attach `DTensor` Placements, `fully_shard`, or Parallel Modules
Bind `FullyShardedModel` (`fully_shard`) for data sharding, `ColwiseParallelLinear`/`RowwiseParallelLinear` for large projections, `RingAttentionCp` or `UlyssesAllToAllCp` for ultra-long sequences, and `MoEAllToAllDispatcher`/`LatentMoEAllToAllDispatcher` for MoEs using those axis names.

#### 3. Overlap Streams and Execute Training Steps
Use `CommStreamPool` to overlap the next unit's `AllGather` with the current unit's compute, then update optimizers on the `ReduceScatter`ed gradient shard. Use `no_sync` when accumulating multiple microbatches before synchronizing on the final step.

#### 4. Identical ABI Control Across 6 Host Languages
`DeviceMesh`, `DTensor`, `FullyShardedModel` (FSDP2/HSDP), `MagiSparseDispatchPlan`, `ZigZagRingAttentionCp`, `ZeroBubblePpSchedule`, `DualPipeSchedule`, and `AutoShardingPropagator` are all callable over the C99 ABI (`synop_c_dist.h`) from all 6 host languages: **Rust · Python (`synop.dist`) · TypeScript (`synop-node`) · C99/C++20 (`synop/dist.hpp`) · C#/Unity (`SynOP.Dist`) · Java 23 (`rs.synop.dist`)**.
:::

---

## 6. Domain-Specific Parallelism Beyond LLMs and Automatic Sharding

Beyond LLM-centric 5D parallelism (DP/TP/PP/CP/EP), `synop-dist` also covers multimodal generation, vision, protein folding, large-scale serving, and automatic sharding:

- **Next-Gen LLM Training & Serving (`llm_parallel.rs`, `spmd.rs`)**:
  - **`ZigZagRingAttentionCp` & `HybridUlyssesRingCp` (0 D2H)**: Symmetric `(i, 2P-1-i)` ZigZag ring balancing causal-mask FLOPs to `1.0x`, plus 2D Hybrid CP (USP) combining intra-node `Ulysses` (NVLink) with inter-node `Ring` (IB).
  - **`Interleaved1F1BSchedule` · `ZeroBubblePpSchedule` (`ZB-H1/H2`) · `DualPipeSchedule`**: Splits backward into input-grad (`B`) and weight-grad (`W`) to fill pipeline bubbles, or overlaps forward and backward in a bidirectional pipeline.
  - **`AsyncTensorParallelLinear` (0 D2H)**: Overlaps tile-wise `CommStreamPool` `all_reduce_async` with GEMM computation.
  - **`PdDisaggregationCoordinator` & `DpAttnEpFfnRouter`**: Separates Prefill/Decode rank pools for serving (with paged KV migration) and routes Attention-DP + MoE-EP hybrids.
  - **`SpmdEnv` & `TcpStore` + AMD `librccl.so`**: Parses `torchrun`/SLURM environment variables, runs pure-Rust TCP key-value rendezvous (`barrier`, 128 B `NcclUniqueId` exchange), and dynamically loads NVIDIA `libnccl.so.2` or AMD `librccl.so`.
- **Non-LLM Domain-Specific Parallelism (`domain_parallel.rs`, all 0 D2H)**:
  - **Diffusion · Video · Audio Generation**: `CfgParallelExecutor` (2-rank parallel conditional/unconditional execution) and `DistriFusionPatchCache` (reuses previous denoising step caches overlapped with background `all_gather_async`).
  - **Vision · 3D Video VAE · SciML PDEs**: `SpatialHaloExchange` (P2P ring exchange of only boundary `halo_width` slices, zero-padding global borders).
  - **Protein Folding (`[B, L, L, C]` Pair)**: `DynamicAxialParallelPair` (switches row sharding ↔ column sharding via `AllToAll` to shrink $O(L^2)$ pair memory by $1/P$).
  - **Multimodal · RLVR**: `ModalityMeshPlanner` (asymmetric per-modality sub-mesh partitioning) and `RolloutLearnerResharder` (direct `DTensor::redistribute` resharding between learner and rollout workers).
- **Automatic Graph Sharding Propagation (`auto_parallel.rs`)**: `AutoShardingPropagator` and `InterconnectCostModel` (NVLink vs. IB bandwidth/latency model) propagate `Placement` through SSA graph nodes (`MatMul`, `Elementwise`, `Softmax`, `LayerNorm`, `Attention`, `ConvSpatial`) and insert `AllGather`/`AllReduce`/`ReduceScatter`/`AllToAll`/`HaloExchange` only where communication cost is minimized.

---

## 7. Current Limitations and Caveats

- **`PipelineSchedule1F1B::execute_1f1b` return path**: `RingAttentionCp`, `ZigZagRingAttentionCp`, `HybridUlyssesRingCp`, `UlyssesAllToAllCp`, `MoEAllToAllDispatcher`, `AsyncTensorParallelLinear`, the `FSDP2` device path, `CfgParallelExecutor`, `DistriFusionPatchCache`, `SpatialHaloExchange`, and `DynamicAxialParallelPair` all support 0-D2H device-resident execution. However, the host `Vec<Vec<Vec<f32>>>` return path of `PipelineSchedule1F1B::execute_1f1b` and `FSDP2`'s `CpuOffloadPolicy::PinnedHost` intentionally traverse host memory.
- **Multi-GPU NCCL/RCCL hardware validation**: The 4-rank parity suite (21 test suites) built on `InProcessCollectiveBackend` runs and verifies on CPU hosts, whereas real `NcclCollectiveBackend` NVLink/PCIe and multi-node validation requires at least 2 physical GPUs and host `libnccl.so.2` (or `librccl.so`).

---

:::details Implementation Reference (Communication Volume & Memory Complexity by Strategy · `FSDP2` Lifecycle)
**1. Memory and Communication Characteristics by Parallelism Strategy** (parameter count $\Psi$, sequence length $S$, hidden dim $D$, batch $B$, axis size $N$):

| Strategy | Parameter Memory | Activation / KV Memory | Primary Communication per Layer / Step |
| :--- | :--- | :--- | :--- |
| **`DDP`** | $\Psi$ (replicated) | $O(B/N)$ | `AllReduce` per step: $2\Psi$ |
| **`FSDP2` (ZeRO-3)** | $\Psi / N$ | $O(B/N)$ | `AllGather` + `ReduceScatter` per step: $3\Psi$ (when resharded) |
| **`TP` + `SP` / `AsyncTP`** | $\Psi / N$ | $O(S/N)$ | `AllGather` + `ReduceScatter` per layer: $4 B S D$ (`AsyncTP` overlaps tiles) |
| **`ZigZagRing` / `2D Hybrid CP`** | — | KV $O(S/N)$ | 1.0x causal load balance / intra-node `Ulysses` × inter-node `Ring` |
| **`MoE EP` (0 D2H)** | Experts $\Psi_E / N$ | Top-$k$ tokens | Dispatch + Combine `AllToAll`: $2 k B S D$ (`LatentMoE` cuts by $r/D$) |
| **`ZeroBubble` / `DualPipe PP`** | $\Psi / P$ | In-flight $\le P$ microbatches | Minimizes bubbles via `B`/`W` split or bidirectional overlap |
| **`CFG` / `DistriFusion` / `Halo` / `DAP`** | Domain-specific | $1/N$ tile / pair | Boundary `halo` slices or one `AllToAll`/`AllGather` |

**2. `FSDP2` (`FullyShardedModel`) Single-Step Lifecycle**:
1. **Prefetch `AllGather`**: Reconstruct the next shard unit's parameters on `CommStreamPool` (casting FP32 master weights to the `MixedPrecisionPolicy` compute dtype).
2. **Forward**: Run the unit's forward pass on full weights; under `ReshardAfterForwardPolicy::Always`, release them immediately to reclaim VRAM.
3. **Backward + `ReduceScatter`**: Re-`AllGather` if needed before backward → compute local gradients → `ReduceScatter` so each rank receives only the gradient shard it owns.
4. **Sharded Optimizer Step**: `ShardStorage::Device` runs device-resident `adamw_step`; `ShardStorage::HostOffload` updates FP32 master weights on the CPU host shard.
:::
