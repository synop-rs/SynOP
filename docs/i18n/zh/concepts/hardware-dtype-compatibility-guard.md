# 硬件·CUDA·NCCL DType 兼容性守卫与异构集群协商

:::tldr
- **解决的问题** | 同一份模型代码在不同的 GPU 代际（Volta·Ampere·Ada·Hopper·Blackwell·ROCm·Metal）、CUDA 工具链版本、NCCL 版本及异构集群组合下，`BF16`·`FP8`·`NVFP4`·`FP64` 的支持情况各不相同，容易引发 `CUDA_ERROR_INVALID_PTX`、`ncclInvalidArgument` 或静默数值损坏。
- **统一设计** | 在 HAL 的 `GpuArchProfile` 与 `RuntimeSystemProfile`（SM 架构·CUDA·NCCL 版本）之上构建 `DTypeCompatibilityResolver`，将计算 DType（`resolved_compute`）与集合通信线路 DType（`resolved_collective_wire`）解耦校验，并在异构集群中通过 `negotiate_cluster_dtype()` 计算所有 Rank 的最大公约 DType 与瓶颈 Rank。
- **运行时与策略支持** | 可在 `DTypeFallbackPolicy::AutoFallback`（安全回退 + 建议启用 `GradScaler` + 诊断报告）与 `StrictError`（在内核/NCCL 调用前立即拦截）间切换，并在 `tensor_core_cpu.rs` 与 `synop-dist` 全局支持 `BF16`/`FP16` 端到端执行。
:::

---

## 1. 预备核心术语

- **SM Compute Capability (`sm_XY`)**：标识 NVIDIA GPU 硬件指令集（ISA）代际的编号。例如 Volta（V100）为 `sm_70`，Turing（T4/RTX 20）为 `sm_75`，Ampere（A100/RTX 30）为 `sm_80`/`sm_86`，Ada Lovelace（RTX 40/6000 Ada）为 `sm_89`，Hopper（H100/H200）为 `sm_90`，Blackwell 数据中心（B100/B200）为 `sm_100`，Blackwell 工作站（RTX 5090/DGX Spark）为 `sm_120`。
- **计算 DType（`Compute DType`）与通信线路 DType（`Collective Wire DType`）**：矩阵乘、注意力内核在 Tensor Core 上使用的数据类型是计算 DType；`AllReduce`·`AllGather`·`ReduceScatter` 通过 NVLink/InfiniBand 传输的数据类型是通信线路 DType。即使 GPU 硬件支持 `FP8` 计算，如果宿主机 NCCL 版本过低，通信线路上也无法使用 `FP8`。
- **`GradScaler`（动态损失缩放）**：`FP16` 仅含 5 位指数（表示范围 $6.1 \times 10^{-5} \sim 6.55 \times 10^4$），较小的梯度极易下溢为 0。从 `BF16`（8 位指数，与 FP32 范围相同）回退到 `FP16` 时，需要配合 `GradScaler` 将损失乘以较大常数后再反向传播，并在优化器更新前还原缩放比例，以防止训练发散。
- **异构集群（Heterogeneous Cluster）**：单个分布式训练作业中混用不同 GPU 代际（如 H100 + A100、Ada + Volta）或不同 CUDA/NCCL 版本节点的部署形态。若仅在单个 Rank 本地校验通过，集合通信阶段会因 Rank 间 DType 不一致而立即故障。

---

## 2. 常见问题与 SynOP 的解决思路

在真实的多 GPU 与多集群环境中，DType 冲突主要表现为 5 类模式：

1. **在 Volta/Turing 或旧款 Apple Silicon 上执行 `BF16`**：`sm_70`/`sm_75` 与 Apple M1/M2 缺乏硬件原生 `BF16` 指令，内核启动时会报 `CUDA_ERROR_INVALID_PTX` 或退化到低速软件模拟。
2. **在 Ampere/CDNA2 上请求 `FP8`**：`sm_80`（A100）与 AMD MI250（`gfx90a`）没有 `FP8` Tensor Core。
3. **硬件支持但工具链版本过低**：即便使用 Ada（`sm_89`）或 Hopper（`sm_90`），若 CUDA `< 11.8` 也无法编译 `FP8` PTX；即便使用 Blackwell（`sm_100`/`sm_120`），若 CUDA `< 12.8` 也无法执行 `NVFP4` 块缩放 MMA。
4. **支持 `FP8` 计算但 `NCCL < 2.24`**：NCCL 从 `2.24` 起才原生支持 `ncclFloat8e4m3`/`ncclFloat8e5m2` 集合通信。将 FP8 张量直接传入旧版 NCCL 会触发 `ncclInvalidArgument` 并中断训练。
5. **异构集群 Rank 不一致**：若 Rank 0（H100）保持 `FP8` 而 Rank 1（A100）自行回退到 `BF16`，`AllGather`/`AllReduce` 的字节长度将不一致，从而引发死锁（deadlock）或内存越界污染。

SynOP 在内核执行前通过**三级前置守卫**阻断这些问题：
1. HAL 层（`crates/synop-hal/src/core/types.rs`）的 `GpuArchProfile` 精确识别 SM/ROCm/Metal/CPU 的硬件能力。
2. `RuntimeSystemProfile` 将 `GpuArchProfile` 与宿主机的实际 `toolkit_version`（CUDA/ROCm）及 `nccl_version`（`NcclApiVTable::version_tuple()`）绑定在一起。
3. `DTypeCompatibilityResolver`（`crates/synop-dist/src/dtype_compat.rs`）对单 Rank（`resolve_rank`、`resolve_nvfp4`）或整个集群（`negotiate_cluster_dtype`）**分别判定计算 DType 与通信线路 DType**，并按 `AutoFallback` 或 `StrictError` 策略安全锁定。

---

## 3. 核心架构

:::cards
- **RuntimeSystemProfile** | 将 `GpuArchProfile`（SM·ROCm·Metal·CPU）、`toolkit_version`（CUDA/ROCm）与 `nccl_version` 封装为单一不可变系统指纹
- **计算与通信解耦判定（`resolve_rank`）** | 独立校验计算 DType（`resolved_compute`）与集合通信线路 DType（`resolved_collective_wire`），在 `NCCL < 2.24` 环境下也能安全拆分为 FP8 计算 + BF16 通信
- **异构集群协商（`negotiate_cluster_dtype`）** | 遍历所有 Rank 画像，得出集群最大公约 DType，并在诊断报告中返回 `bottleneck_rank` 与 `DTypeConflictReason`
- **DType 无关的内存重排内核** | `tensor_core_cpu.rs` 中的 `permute_nd`·`slice_dim`·`cat_dim`·`index_select` 以及 `synop-dist` 通信缓冲区均按 `elem_bytes`·`input.dtype()` 动态工作，确保 `BF16`/`FP16` 无损透传
:::

```mermaid
flowchart TD
    REQ["请求 DType (BF16 / FP8 / NVFP4 / FP64)"]:::copper
    PROF["RuntimeSystemProfile (GpuArchProfile + CUDA + NCCL)"]:::copper
    COMP{"硬件 + 工具链是否支持计算?"}:::teal
    WIRE{"NCCL / 集合通信线路是否支持?"}:::teal
    POL1{"Fallback 策略"}:::slate
    FB1["安全回退 (BF16→F16+GradScaler / FP8→BF16 / F64→F32)"]:::teal
    ERR["内核执行前立即报错拦截"]:::slate
    OK["锁定 (resolved_compute == resolved_wire)"]:::copper
    SPLIT["拆分锁定 (计算 FP8 / 线路 BF16)"]:::copper
    CLUST["异构集群 negotiate_cluster_dtype (全体 Rank 最大公约 + bottleneck_rank)"]:::copper

    REQ --> PROF
    PROF --> COMP
    COMP -- "支持" --> WIRE
    COMP -- "不支持" --> POL1
    POL1 -- "AutoFallback" --> FB1
    POL1 -- "StrictError" --> ERR
    WIRE -- "支持" --> OK
    WIRE -- "NCCL < 2.24" --> SPLIT
    FB1 --> CLUST
    OK --> CLUST
    SPLIT --> CLUST
```

---

## 4. 与传统方案的差异

:::compare
- **通用框架（隐式失败）** | 指定 `dtype=torch.float8_e4m3fn` 或 `bfloat16` 后，直到内核启动或调用 NCCL 时才以 `CUDA_ERROR_INVALID_PTX`、`ncclInvalidArgument` 事后崩溃。在异构集群中，各 Rank 自行回退极易导致通信挂起（hang）。
- **SynOP `DTypeCompatibilityResolver`** | 在内核与通信启动前交叉校验 `GpuArchProfile × CUDA × NCCL`，将计算与线路 DType 解耦锁定。当 `BF16→F16` 回退时，以结构化报告提供 `recommend_grad_scaler=true` 标志和 `bottleneck_rank`。
:::

---

## 5. 执行流程

:::steps
1. **收集各 Rank 系统画像**：在每个 Rank 上结合 `DeviceCapabilitiesSummary`、CUDA/ROCm 工具链版本以及 `NcclApiVTable::probe_and_load()` 返回的版本元组，构造 `RuntimeSystemProfile`。
2. **调用单 Rank 或集群协商**：单节点调用 `DTypeCompatibilityResolver::resolve_rank(&profile, requested, policy)`；异构多 GPU/多节点则对通过 `TcpStore` 汇总的画像数组调用 `negotiate_cluster_dtype(&profiles, requested, policy)`。
3. **应用策略并联动 `GradScaler`**：在 `StrictError` 策略下若检测到不兼容，训练开始前即刻中止。在 `AutoFallback` 策略下，使用 `report.resolved_compute` 配置模型计算精度、使用 `report.resolved_collective_wire` 配置 `FSDP2`/`Ring`/`AllToAll` 通信缓冲区精度，并在 `report.recommend_grad_scaler == true` 时启用损失缩放器。
4. **延伸阅读**：量化格式（FP8·NVFP4·Q4_0）的位布局见[量化与 Philox 确定性](quantization-and-philox-determinism.html)；受本守卫保护的 5D/域分布式通信架构见[分布式并行与 DeviceMesh · FSDP2](distributed-parallelism-and-fsdp2.html)。
:::

---

## 6. 当前限制与注意事项

- **真实异构 GPU 硬件验证范围**：`DTypeCompatibilityResolver` 的 9 类代际与异构集群场景，以及 `BF16`/`FP16` 分布式端到端执行，已通过 CPU `InProcessCollectiveBackend` 与画像矩阵测试（`crates/synop-dist/tests/dtype_compat_and_bf16_suite.rs`）验证。在真实物理异构 GPU（例如同节点混插 H100 + A100）上的 NCCL 实机测试仍需在对应硬件环境中进一步确认。
- **CPU 内核的 `BF16`/`FP16` 执行方式**：`synop-compute` 的内存重排内核（`permute_nd`·`slice_dim`·`cat_dim`·`index_select`）对所有字节宽度执行原生复制；`sdpa` 与 `cascade_merge_lse` 在 CPU 端先以 `F32` 累加再还原为原始 `dtype`。部分专用 CPU 内核（`universal_cpu.rs`、`specialized_cpu.rs`、`optim_cpu.rs`）目前仅支持 `F32`，需要 GPU 执行或显式 `cast`。

---

:::details 实现规范（按硬件·工具链·NCCL 代际划分的 DType 兼容性矩阵）

| 架构 / 后端 | `FP16` | `BF16` | `FP8 (E4M3/E5M2)` | `NVFP4` | `FP64` | 不支持时的默认回退与诊断代码 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **NVIDIA Volta (`sm_70`) / Turing (`sm_75`)** | O | X | X | X | O | `BF16 → F16` (`HardwareLacksBf16`, `recommend_grad_scaler=true`) |
| **NVIDIA Ampere (`sm_80` / `sm_86`)** | O | O | X | X | O | `FP8 → BF16` (`HardwareLacksFp8`) |
| **NVIDIA Ada (`sm_89`) / Hopper (`sm_90`)** | O | O | O (`CUDA ≥ 11.8`) | X | O | `CUDA < 11.8`: `CudaVersionTooOldForFp8` / `NCCL < 2.24`: 线路 `BF16` (`NcclVersionTooOldForFp8`) |
| **NVIDIA Blackwell (`sm_100` / `sm_120`)** | O | O | O (`CUDA ≥ 11.8`) | O (`CUDA ≥ 12.8`) | O | `CUDA < 12.8`: `NVFP4 → F8E4M3` (`CudaVersionTooOldForNvfp4`) |
| **AMD ROCm CDNA2 (`MI250`) / CDNA3 (`MI300X`)** | O | O | 仅 CDNA3 支持 | X | O | CDNA2 `FP8 → BF16` (`HardwareLacksFp8`) |
| **Apple Metal (M1/M2 vs M3/M4)** | O | 仅 M3+ 支持 | X | X | X | `F64 → F32` (`HardwareLacksFp64`), M1/M2 `BF16 → F16` |
| **CPU SIMD (`x86_64` / `aarch64`)** | 桥接 O | 桥接 O | X | X | O | `FP8/NVFP4 → F32`（内部 F32 累加桥接） |
:::
