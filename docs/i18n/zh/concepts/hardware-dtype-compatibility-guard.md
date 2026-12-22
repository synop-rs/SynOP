# 硬件、CUDA 与 NCCL DType 兼容性守卫与异构集群协商

:::tldr
- **目标** | 在跨代 GPU（`Volta` 至 `Blackwell`、`ROCm`、`Metal`、`CPU`）、CUDA/NCCL 版本差异与异构多卡集群中事前阻断 `CUDA_ERROR_INVALID_PTX`、`ncclInvalidArgument` 与静默数值损坏。
- **流水线** | `DeviceCapabilitiesSummary` -> `GpuArchProfile` -> `RuntimeSystemProfile`（`SM` + `CUDA` + `NCCL`）-> `DTypeCompatibilityResolver`（`resolve_rank`、`resolve_nvfp4`、`negotiate_cluster_dtype`）-> `(resolved_compute, resolved_collective_wire)`
- **保证** | 将计算 DType 与集合通信传输 DType 解耦（如 `NCCL < 2.24` 时保持 `FP8` 计算并自动将通信传输提升为 `BF16`），在 `BF16 -> F16` 回退时标记 `recommend_grad_scaler`，并支持 `AutoFallback` 与 `StrictError` 两种策略。
:::

---

## 1. 核心术语

- **计算 DType 与集合通信传输 DType**：Tensor Core 矩阵乘使用的类型与 NVLink/IB 集合通信传输的类型相互解耦；即使 GPU 支持 `FP8` 计算，低版本 `NCCL < 2.24` 仍需将通信传输提升为 `BF16`。
- **异构集群公共 DType 协商**：`negotiate_cluster_dtype()` 遍历所有 Rank 指纹，求取混合集群（如 `H100 + A100` → `BF16`）的最大安全公共 DType，并定位 `bottleneck_rank`。
- **`DTypeFallbackPolicy`**：支持 `AutoFallback`（安全回退并输出结构化诊断报告）与 `StrictError`（核函数启动前立即报错阻断）。

---

## 2. 架构与裁决流程

```mermaid
flowchart TD
    REQ["请求 DType（BF16 / FP8 / NVFP4 / FP64）"]:::copper --> PROF["RuntimeSystemProfile（GpuArchProfile + CUDA + NCCL）"]:::copper
    PROF --> COMP{"硬件与工具链支持计算？"}:::teal
    COMP -- "是" --> WIRE{"NCCL 集合通信支持？"}:::teal
    COMP -- "否" --> FB["AutoFallback（BF16->F16+GradScaler / FP8->BF16）或 StrictError"]:::slate
    WIRE -- "是" --> OK["统一确定（计算 == 传输）"]:::copper
    WIRE -- "NCCL < 2.24" --> SPLIT["分离确定（计算 FP8 / 传输 BF16）"]:::copper
    FB & OK & SPLIT --> CLUST["negotiate_cluster_dtype() -> 集群公共 DType + bottleneck_rank"]:::copper
```

## 3. 当前约束

- 全部 9 类硬件/版本/异构集群场景及 `BF16`/`FP16` 分布式端到端路径已在 `dtype_compat_and_bf16_suite.rs` 中基于 `InProcessCollectiveBackend` 通过验证；实机异构多 GPU 节点验证需对应物理硬件环境。
