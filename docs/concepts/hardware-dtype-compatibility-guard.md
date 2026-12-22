# Hardware, CUDA & NCCL DType Compatibility Guard

:::tldr
- **Goal** | Prevent `CUDA_ERROR_INVALID_PTX`, `ncclInvalidArgument`, and silent numerical corruption across GPU generations (`Volta` through `Blackwell`, `ROCm`, `Metal`, `CPU`), toolkit versions, NCCL versions, and heterogeneous multi-GPU clusters.
- **Pipeline** | `DeviceCapabilitiesSummary` -> `GpuArchProfile` -> `RuntimeSystemProfile` (`SM` + `CUDA` + `NCCL`) -> `DTypeCompatibilityResolver` (`resolve_rank`, `resolve_nvfp4`, `negotiate_cluster_dtype`) -> `(resolved_compute, resolved_collective_wire)`
- **Guarantee** | Cleanly separates compute DType from collective wire DType (e.g., `FP8` compute + `BF16` wire on `NCCL < 2.24`), flags `recommend_grad_scaler` on `BF16 -> F16` fallback, and computes exact cluster-wide common DType + `bottleneck_rank` under `AutoFallback` or `StrictError`.
:::

---

## 1. Key Terminology

- **Compute DType vs Collective Wire DType**: Compute DType is used by GEMM/attention kernels on Tensor Cores, whereas Collective Wire DType is transmitted over NVLink/InfiniBand by `AllReduce`/`AllGather`/`ReduceScatter`. Hardware may support `FP8` compute while host `NCCL < 2.24` requires promoting the collective wire DType to `BF16`.
- **Heterogeneous Cluster Negotiation**: When a cluster mixes GPU generations (e.g., `H100 + A100` or `Ada + Volta`) or toolkit/NCCL versions, `negotiate_cluster_dtype()` derives the greatest common safe `(compute, wire)` DType across all ranks and identifies `bottleneck_rank`.
- **`DTypeFallbackPolicy`**: Choose `AutoFallback` (downgrade safely with structured `DTypeResolutionReport` and `recommend_grad_scaler`) or `StrictError` (fail fast before launching any incompatible kernel or collective).

---

## 2. Architecture & Resolution Flow

```mermaid
flowchart TD
    REQ["Requested DType (BF16 / FP8 / NVFP4 / FP64)"]:::copper --> PROF["RuntimeSystemProfile (GpuArchProfile + CUDA + NCCL)"]:::copper
    PROF --> COMP{"HW + Toolkit Compute Support?"}:::teal
    COMP -- "Yes" --> WIRE{"NCCL Collective Wire Support?"}:::teal
    COMP -- "No" --> FB["AutoFallback (BF16->F16+GradScaler / FP8->BF16 / F64->F32) or StrictError"]:::slate
    WIRE -- "Yes" --> OK["Resolved (compute == wire)"]:::copper
    WIRE -- "NCCL < 2.24" --> SPLIT["Split Resolved (compute FP8 / wire BF16)"]:::copper
    FB & OK & SPLIT --> CLUST["negotiate_cluster_dtype() -> Cluster Common DType + bottleneck_rank"]:::copper
```

## 3. Current Constraints

- All 9 architecture/toolkit/heterogeneous-cluster scenarios and `BF16`/`FP16` distributed end-to-end paths (`SpatialHaloExchange`, `DynamicAxialParallelPair`, `CfgParallelExecutor`, `ZigZagRingAttentionCp`, `HybridUlyssesRingCp`, `DistriFusionPatchCache`) are verified in `dtype_compat_and_bf16_suite.rs` on `InProcessCollectiveBackend`; live multi-generation physical GPU validation requires heterogeneous hardware nodes.
