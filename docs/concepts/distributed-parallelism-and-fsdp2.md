# Distributed Parallelism, DeviceMesh & FSDP2

:::tldr
- **Goal** | Compose N-D distributed training and long-context inference (`FSDP2`/`HSDP`, `TP`/`SP`, `Ring` & `Ulysses` Context Parallel, `MoE` Expert Parallel, `1F1B` Pipeline Parallel, `MagiSparse` CP) orthogonally over a single `DeviceMesh` + `DTensor` abstraction.
- **Pipeline** | `DeviceMesh` -> `DTensor` (`Shard` / `Replicate` / `Partial`) -> `FullyShardedModel` (`fully_shard`) / `RingAttentionCp` / `UlyssesAllToAllCp` / `MoEAllToAllDispatcher` / `PipelineSchedule1F1B` -> `NcclCollectiveBackend` (dynamic `dlopen("libnccl.so.2")`) or `InProcessCollectiveBackend`
- **Guarantee** | Zero compile-time NCCL SDK dependency, 0-D2H device-resident paths for `RingAttentionCp`, `UlyssesAllToAllCp`, and `FSDP2` device storage, plus full 6-programming-language parity (`Rust`, `Python`, `TypeScript`, `C99/C++20`, `C#/Unity`, `Java 23`).
:::

---

## 1. Key Terminology

- **Collective Communication**: Multi-rank synchronization primitives — `AllReduce` (global reduction), `AllGather` (gather shards to full tensor), `ReduceScatter` (reduce and partition shards), `AllToAll` (all-to-all transpose), and point-to-point `Send/Recv`.
- **`DeviceMesh` & `DTensor`**: `DeviceMesh` organizes GPUs into an N-D grid (e.g., `[dp_replicate, dp_shard, cp, tp]`) with per-axis communicator groups (`MeshAxisGroup`). `DTensor` tracks per-axis `Placement` (`Shard(dim)`, `Replicate`, `Partial`) and automates `redistribute()`.
- **5D Parallelism**:
  - **`FSDP2` / `HSDP`**: Shards parameters, gradients, and optimizer states by $1/N_{\text{shard}}$ (`fully_shard`), all-gathering just in time for compute.
  - **`TP` / `SP`**: Splits linear layers column/row-wise (`ColwiseParallelLinear`, `RowwiseParallelLinear`) and shards norm/dropout activations along sequence length.
  - **`CP` (Context Parallel)**: Splits long sequences across GPUs via `RingAttentionCp` (KV ring rotation + `sdpa` + `cascade_merge_lse`) or `UlyssesAllToAllCp` (`AllToAll` seq↔head transpose + `sdpa`).
  - **`EP` (Expert Parallel)** & **`1F1B PP`**: Distributes MoE experts via `AllToAll` (`MoEAllToAllDispatcher`, `LatentMoEAllToAllDispatcher`) and bounds in-flight pipeline microbatches to $\le P$ (`PipelineSchedule1F1B`).

---

## 2. Architecture & Execution

```mermaid
flowchart TD
    DM["DeviceMesh (N-D Axis Groups)"]:::copper --> DT["DTensor (Shard / Replicate / Partial)"]:::copper
    DT --> FSDP["FSDP2 / HSDP (fully_shard)"]:::teal
    DT --> TP["TP / SP (Colwise · Rowwise)"]:::teal
    DT --> CP["CP (0 D2H): RingAttentionCp · UlyssesAllToAllCp · MagiSparse"]:::teal
    DT --> EP["EP & PP: MoEAllToAll · LatentMoE · 1F1B"]:::teal
    FSDP & TP & CP & EP --> BACK["NcclCollectiveBackend (dlopen) / InProcessCollectiveBackend"]:::copper
```

## 3. Next-Gen LLM, Non-LLM Domain & Auto-Sharding Extensions

- **Next-Gen LLM (`llm_parallel.rs`, `spmd.rs`)**: `SpmdEnv` + pure-Rust `TcpStore` (SLURM/`torchrun` rendezvous & 128B `NcclUniqueId` exchange), dynamic `librccl.so` fallback, `ZigZagRingAttentionCp` (1.0x causal balance), `HybridUlyssesRingCp` (2D USP), `Interleaved1F1BSchedule`, `ZeroBubblePpSchedule` (`ZB-H1/H2`), `DualPipeSchedule`, `AsyncTensorParallelLinear`, `PdDisaggregationCoordinator`, and `DpAttnEpFfnRouter`.
- **Non-LLM Domains (`domain_parallel.rs`)**: `CfgParallelExecutor` (2-rank CFG), `DistriFusionPatchCache` (async displaced patch KV cache), `SpatialHaloExchange` (2D/3D Vision/Video VAE/PDE boundary halo), `DynamicAxialParallelPair` (AlphaFold `[B, L, L, C]` 2D Pair DAP), `ModalityMeshPlanner`, and `RolloutLearnerResharder`.
- **Graph Auto-Sharding (`auto_parallel.rs`)**: `AutoShardingPropagator` + `InterconnectCostModel` propagates `Placement` over SSA graphs and inserts minimum-communication collectives (`AllGather`, `AllReduce`, `ReduceScatter`, `AllToAll`, `HaloExchange`).

## 4. Current Constraints

- `RingAttentionCp`, `ZigZagRingAttentionCp`, `HybridUlyssesRingCp`, `UlyssesAllToAllCp`, `MoEAllToAllDispatcher`, `AsyncTensorParallelLinear`, `FSDP2` device storage, and all `domain_parallel` primitives run 0-D2H on-device; `PipelineSchedule1F1B::execute_1f1b` host return buffers and `FSDP2` `CpuOffloadPolicy::PinnedHost` intentionally touch host memory.
- Live multi-GPU NCCL/RCCL validation requires $\ge 2$ physical GPUs and host `libnccl.so.2` (or `librccl.so`); single-machine CPU parity tests (21 suites) run on `InProcessCollectiveBackend`.
