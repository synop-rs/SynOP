# Hardware, CUDA, and NCCL DType Compatibility Guard and Heterogeneous Cluster Negotiation

:::tldr
- **Problem Solved** | Even with identical model code, support for `BF16`, `FP8`, `NVFP4`, and `FP64` varies across GPU generations (Volta, Ampere, Ada, Hopper, Blackwell, ROCm, Metal), CUDA toolkit versions, NCCL versions, and heterogeneous cluster mixes—causing `CUDA_ERROR_INVALID_PTX`, `ncclInvalidArgument`, or silent numerical corruption.
- **Unified Design** | Layered on top of HAL's `GpuArchProfile` + `RuntimeSystemProfile` (SM architecture, CUDA, and NCCL versions), `DTypeCompatibilityResolver` validates compute DType (`resolved_compute`) and collective wire DType (`resolved_collective_wire`) independently. For heterogeneous clusters, `negotiate_cluster_dtype()` computes the lowest common denominator DType across all ranks and identifies the bottleneck rank.
- **Runtime & Policy Support** | Callers can choose between `DTypeFallbackPolicy::AutoFallback` (safe fallback with `GradScaler` recommendation and a diagnostic report) and `StrictError` (fail fast before any kernel or NCCL call). End-to-end `BF16`/`FP16` execution is supported across `tensor_core_cpu.rs` and `synop-dist`.
:::

---

## 1. Key Terms to Know First

- **SM Compute Capability (`sm_XY`)**: The number identifying an NVIDIA GPU's hardware instruction set architecture (ISA) generation. For example: Volta (V100) is `sm_70`, Turing (T4/RTX 20) is `sm_75`, Ampere (A100/RTX 30) is `sm_80`/`sm_86`, Ada Lovelace (RTX 40/6000 Ada) is `sm_89`, Hopper (H100/H200) is `sm_90`, Blackwell datacenter (B100/B200) is `sm_100`, and Blackwell workstation (RTX 5090/DGX Spark) is `sm_120`.
- **Compute DType vs Collective Wire DType**: Compute DType is the numeric type used by matrix multiplication and attention kernels on Tensor Cores, whereas collective wire DType is the numeric type sent over NVLink/InfiniBand during `AllReduce`, `AllGather`, and `ReduceScatter`. Even if a GPU supports `FP8` compute, an older host NCCL version cannot carry `FP8` on the collective wire.
- **`GradScaler` (Dynamic Loss Scaling)**: `FP16` has only 5 exponent bits (dynamic range roughly $6.1 \times 10^{-5}$ to $6.55 \times 10^4$), making small gradients prone to underflowing to zero. When falling back from `BF16` (8 exponent bits, matching FP32 range) to `FP16`, you must enable `GradScaler`—multiplying the loss by a large scale factor before backprop and unscaling before the optimizer step—to prevent training divergence.
- **Heterogeneous Cluster**: A single distributed training job combining nodes with different GPU generations (e.g., H100 + A100, Ada + Volta) or different CUDA/NCCL versions. Checking only the local rank may pass, yet collective communication will immediately fail due to cross-rank DType mismatches.

---

## 2. The Problem and SynOP's Approach

In real multi-GPU and multi-cluster deployments, DType conflicts typically fail in five patterns:

1. **Running `BF16` on Volta/Turing or older Apple Silicon**: `sm_70`/`sm_75` and Apple M1/M2 lack native hardware `BF16` instructions, leading to `CUDA_ERROR_INVALID_PTX` at launch or slow software emulation.
2. **Requesting `FP8` on Ampere/CDNA2**: `sm_80` (A100) and AMD MI250 (`gfx90a`) do not have `FP8` Tensor Cores.
3. **Hardware supports it, but the toolkit is too old**: Even on Ada (`sm_89`) or Hopper (`sm_90`), CUDA `< 11.8` cannot compile `FP8` PTX; even on Blackwell (`sm_100`/`sm_120`), CUDA `< 12.8` cannot execute `NVFP4` block-scaled MMA instructions.
4. **`FP8` compute works, but `NCCL < 2.24`**: NCCL added native collective support for `ncclFloat8e4m3`/`ncclFloat8e5m2` in version `2.24`. Passing FP8 tensors directly into an older NCCL aborts training with `ncclInvalidArgument`.
5. **Cross-rank mismatch in heterogeneous clusters**: If rank 0 (H100) runs `FP8` while rank 1 (A100) silently falls back to `BF16`, `AllGather`/`AllReduce` buffer byte sizes diverge, causing deadlocks or memory corruption.

SynOP blocks all five failure modes with a **3-stage pre-launch guard**:
1. `GpuArchProfile` in the HAL layer (`crates/synop-hal/src/core/types.rs`) precisely identifies SM/ROCm/Metal/CPU hardware capabilities.
2. `RuntimeSystemProfile` binds `GpuArchProfile` to the host's actual `toolkit_version` (CUDA/ROCm) and `nccl_version` (`NcclApiVTable::version_tuple()`).
3. `DTypeCompatibilityResolver` (`crates/synop-dist/src/dtype_compat.rs`) evaluates **compute DType and collective wire DType separately** for either a single rank (`resolve_rank`, `resolve_nvfp4`) or an entire cluster (`negotiate_cluster_dtype`), finalizing the plan under `AutoFallback` or `StrictError`.

---

## 3. Core Architecture

:::cards
- **RuntimeSystemProfile** | Encapsulates `GpuArchProfile` (SM, ROCm, Metal, CPU) + `toolkit_version` (CUDA/ROCm) + `nccl_version` into a single immutable fingerprint
- **Independent Compute/Wire Resolution (`resolve_rank`)** | Checks `resolved_compute` and `resolved_collective_wire` separately so `NCCL < 2.24` safely splits FP8 compute from BF16 collective communication
- **Heterogeneous Cluster Negotiation (`negotiate_cluster_dtype`)** | Scans every rank profile to compute the cluster-wide lowest common denominator DType and returns `bottleneck_rank` alongside `DTypeConflictReason`
- **DType-Agnostic Data Movement Kernels** | `permute_nd`, `slice_dim`, `cat_dim`, and `index_select` in `tensor_core_cpu.rs` plus `synop-dist` collective buffers operate dynamically on `elem_bytes` and `input.dtype()`, guaranteeing end-to-end `BF16`/`FP16` passthrough
:::

```mermaid
flowchart TD
    REQ["Requested DType (BF16 / FP8 / NVFP4 / FP64)"]:::copper
    PROF["RuntimeSystemProfile (GpuArchProfile + CUDA + NCCL)"]:::copper
    COMP{"Hardware + toolkit support compute?"}:::teal
    WIRE{"NCCL / collective supports wire?"}:::teal
    POL1{"Fallback policy"}:::slate
    FB1["Safe fallback (BF16->F16+GradScaler / FP8->BF16 / F64->F32)"]:::teal
    ERR["Abort immediately before kernel launch"]:::slate
    OK["Finalized (resolved_compute == resolved_wire)"]:::copper
    SPLIT["Split finalized (compute FP8 / wire BF16)"]:::copper
    CLUST["Heterogeneous negotiate_cluster_dtype (cluster LCD + bottleneck_rank)"]:::copper

    REQ --> PROF
    PROF --> COMP
    COMP -- "Supported" --> WIRE
    COMP -- "Unsupported" --> POL1
    POL1 -- "AutoFallback" --> FB1
    POL1 -- "StrictError" --> ERR
    WIRE -- "Supported" --> OK
    WIRE -- "NCCL < 2.24" --> SPLIT
    FB1 --> CLUST
    OK --> CLUST
    SPLIT --> CLUST
```

---

## 4. Comparison with Conventional Approaches

:::compare
- **Conventional Frameworks (Implicit Failure)** | Setting `dtype=torch.float8_e4m3fn` or `bfloat16` succeeds until a late kernel launch or NCCL call crashes with `CUDA_ERROR_INVALID_PTX` or `ncclInvalidArgument`. In heterogeneous clusters, independent per-rank fallbacks risk collective hangs.
- **SynOP `DTypeCompatibilityResolver`** | Cross-checks `GpuArchProfile × CUDA × NCCL` before any kernel or collective executes, resolving compute and wire DTypes separately. Returns structured diagnostics including `recommend_grad_scaler=true` on `BF16 → F16` fallback and the exact `bottleneck_rank`.
:::

---

## 5. Execution Flow

:::steps
1. **Collect per-rank system profiles**: On each rank, construct a `RuntimeSystemProfile` from `DeviceCapabilitiesSummary`, the CUDA/ROCm toolkit version, and the version tuple returned by `NcclApiVTable::probe_and_load()`.
2. **Invoke single-rank resolution or cluster negotiation**: Call `DTypeCompatibilityResolver::resolve_rank(&profile, requested, policy)` on a single node, or gather profiles across ranks via `TcpStore` and call `negotiate_cluster_dtype(&profiles, requested, policy)` in heterogeneous multi-GPU/multi-node jobs.
3. **Apply policy and wire up `GradScaler`**: Under `StrictError`, any incompatibility aborts before training starts. Under `AutoFallback`, configure model compute precision with `report.resolved_compute`, configure `FSDP2`/`Ring`/`AllToAll` wire buffers with `report.resolved_collective_wire`, and enable loss scaling whenever `report.recommend_grad_scaler == true`.
4. **Related primers**: For bit-level quantization formats (FP8, NVFP4, Q4_0), see [Quantization and Philox Determinism](quantization-and-philox-determinism.html). For the 5D and domain-parallel collectives protected by this guard, see [Distributed Parallelism, DeviceMesh, and FSDP2](distributed-parallelism-and-fsdp2.html).
:::

---

## 6. Current Limitations and Caveats

- **Physical heterogeneous GPU test coverage**: All nine architecture-generation and heterogeneous-cluster scenarios plus end-to-end `BF16`/`FP16` distributed runs are verified via the CPU `InProcessCollectiveBackend` and the profile matrix test suite (`crates/synop-dist/tests/dtype_compat_and_bf16_suite.rs`). Live NCCL runs on physically mixed-GPU nodes (e.g., H100 + A100 in the same host) still require verification on matching hardware.
- **CPU execution paths for `BF16`/`FP16`**: Memory-reordering kernels in `synop-compute` (`permute_nd`, `slice_dim`, `cat_dim`, `index_select`) natively copy any element byte width, while `sdpa` and `cascade_merge_lse` accumulate in `F32` on CPU before casting back to the original `dtype`. Some specialized CPU kernels (`universal_cpu.rs`, `specialized_cpu.rs`, `optim_cpu.rs`) remain `F32`-only and require either GPU execution or an explicit `cast`.

---

:::details Implementation Specification (DType Compatibility Matrix by Hardware, Toolkit, and NCCL Generation)

| Architecture / Backend | `FP16` | `BF16` | `FP8 (E4M3/E5M2)` | `NVFP4` | `FP64` | Default Fallback & Diagnostic Code |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **NVIDIA Volta (`sm_70`) / Turing (`sm_75`)** | Yes | No | No | No | Yes | `BF16 → F16` (`HardwareLacksBf16`, `recommend_grad_scaler=true`) |
| **NVIDIA Ampere (`sm_80` / `sm_86`)** | Yes | Yes | No | No | Yes | `FP8 → BF16` (`HardwareLacksFp8`) |
| **NVIDIA Ada (`sm_89`) / Hopper (`sm_90`)** | Yes | Yes | Yes (`CUDA ≥ 11.8`) | No | Yes | `CUDA < 11.8`: `CudaVersionTooOldForFp8` / `NCCL < 2.24`: wire `BF16` (`NcclVersionTooOldForFp8`) |
| **NVIDIA Blackwell (`sm_100` / `sm_120`)** | Yes | Yes | Yes (`CUDA ≥ 11.8`) | Yes (`CUDA ≥ 12.8`) | Yes | `CUDA < 12.8`: `NVFP4 → F8E4M3` (`CudaVersionTooOldForNvfp4`) |
| **AMD ROCm CDNA2 (`MI250`) / CDNA3 (`MI300X`)** | Yes | Yes | CDNA3 only | No | Yes | CDNA2 `FP8 → BF16` (`HardwareLacksFp8`) |
| **Apple Metal (M1/M2 vs M3/M4)** | Yes | M3+ only | No | No | No | `F64 → F32` (`HardwareLacksFp64`), M1/M2 `BF16 → F16` |
| **CPU SIMD (`x86_64` / `aarch64`)** | Bridge | Bridge | No | No | Yes | `FP8/NVFP4 → F32` (internal F32 accumulation bridge) |
:::
