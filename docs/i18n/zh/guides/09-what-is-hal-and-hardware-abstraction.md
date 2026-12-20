# 09 — 什么是 HAL？硬件抽象层架构解析

:::tldr
- **目标** | 理解什么是硬件抽象层（HAL）、深度学习框架缺乏 HAL 为何会陷入困境，以及 `synop-hal` 如何用单一二进制跨 CPU、CUDA、ROCm、Metal、Vulkan、TPU 与自定义 NPU 运行。
- **路径** | `OS PAL (dlopen)` -> `Probe ISA / GPU` -> `DeviceBacking (non-null)` -> `ExecutionStream` -> `Kernel Launch`
- **保证** | 零编译期厂商 SDK 链接、物理级 `NULL` 消除（`DeviceAddr(NonZeroU64)`）以及 `fork` 安全的运行时驱动发现。
:::

---

## 1. 什么是 HAL（硬件抽象层）？

**硬件抽象层（Hardware Abstraction Layer，HAL）** 是位于机器学习代码与物理芯片（CPU、NVIDIA GPU、AMD GPU、Apple Silicon、Vulkan GPU、Google TPU 与自定义 NPU）之间的精简 Layer-0 边界。

如果没有 HAL，每个张量算子（`matmul`、`softmax`、`rmsnorm`）都必须硬编码特定厂商的 C 调用（`cuLaunchKernel`、`hipModuleLaunchKernel`、`MTLComputeCommandEncoder`）。借助 `synop-hal`，上层模块（`synop-compute`、`synop-nn`、`synop-serve`、`synop-framework`）只需面向四个稳定的 Trait —— `HardwareDevice`、`DeviceBuffer`、`ExecutionStream` 和 `CompiledKernel` —— 而底层驱动发现、内存地址与内核派发均由 HAL 统一处理。

:::cards
@card [LAYER 0A] `synop_hal::pal`（OS 防火墙）
在运行时通过 `dlopen`/`dlsym` 动态加载共享库（`libcuda.so.1`、`libamdhip64.so`、`libvulkan.so.1`、`libtpu.so`）。同时强制实施 `ForkEpochStamp`、OS CSPRNG 与防 ZIP-slip 的 `PathNormalizer`。

@card [LAYER 0B] `synop_hal::core`（零 NULL 契约）
定义 `DeviceAddr(NonZeroU64)`、`DeviceBacking::{Empty, Allocated}`、24B `HalEventToken`、36B `LaunchGrid`、`GpuArchProfile` 以及 4 个 dyn 兼容设备 Trait。

@card [LAYER 0C] `synop_hal::cpu`（SIMD 与 BLIS 引擎）
在运行时探测 CPU ISA（AVX2+FMA+F16C / NEON），配置 MXCSR `DenormalGuard`，管理基于 Linux THP 的 `NumaSlabAllocator`，并执行多核 6x16 `blis_gemm_f32` 与量化 GEMV。

@card [LAYER 0D] `synop_hal::accel`（6 大后端 + OOT/NPU）
运行时动态加载 CUDA、ROCm/HIP、Apple Metal、Vulkan 1.3 Compute 与 Google TPU/PJRT，并提供 `HalDeviceRegistry` 以接入树外（OOT）NPU 插件。
:::

```mermaid
flowchart TD
    subgraph APP["SynOP 上层技术栈（硬件无关）"]
        UP["synop-compute / synop-nn / synop-serve / synop-framework<br/>调用 HardwareDevice、DeviceBuffer、ExecutionStream"]:::copper
    end

    subgraph HAL_CORE["Layer 0 — synop-hal 核心与 OS PAL"]
        CORE["synop_hal::core<br/>DeviceAddr(NonZeroU64) + DeviceBacking + 36B LaunchGrid"]:::teal
        PAL["synop_hal::pal<br/>dlopen / dlsym + ForkEpochStamp + PathNormalizer"]:::teal
    end

    subgraph SILICON["运行时加载的硬件后端（零编译期 SDK）"]
        CPU["CPU 引擎<br/>AVX2+FMA / BLIS 6x16 / THP"]
        CUDA["NVIDIA CUDA<br/>libcuda / NVRTC / cuBLASLt"]
        ROCM["AMD ROCm / HIP<br/>libamdhip64 / hiprtc"]
        MTL["Apple Metal<br/>UMA / MSL / MTLSharedEvent"]
        VK["Vulkan 1.3<br/>SPIR-V / VkFence"]
        TPU["TPU 与 OOT NPU<br/>PJRT C API / HalDeviceRegistry"]
    end

    UP --> CORE --> PAL
    PAL --> CPU & CUDA & ROCM & MTL & VK & TPU
```

---

## 2. 为何运行时 `dlopen` HAL 胜过编译期 SDK 链接

传统框架在编译期直接链接 `libcudart.so` 或 `libamdhip64.so`。这迫使用户仅为了编译就要下载 4 GB 的厂商工具包，而且当二进制文件在纯 CPU 笔记本或 CI 节点上运行时，动态链接器会立即崩溃（`libcuda.so not found`）。

:::compare
@col bad 传统编译期 SDK 链接
- 要求每台构建机器都预先安装 NVIDIA CUDA Toolkit 或 ROCm SDK。
- 必须分别为纯 CPU、CUDA 12.1、CUDA 12.8 和 ROCm 构建独立的 wheel/二进制包。
- 缺少驱动会导致进程在进入 `main()` 之前就直接启动崩溃。
- 裸 `uint64_t` 设备指针允许 `0x0` 空指针解引用直接传入 GPU 内核。

@col good SynOP 运行时 `dlopen` PAL（`synop-hal`）
- 单一纯 Rust 二进制可在任意机器上零厂商 SDK 编译。
- `OsPal` 在运行时探测驱动；未检测到 GPU 时平滑回退至 AVX2/NEON CPU。
- `ForkEpochStamp` 检测工作进程中的 `fork()` 并使失效的 GPU 上下文作废。
- `DeviceBacking::from_raw` 对 `(ptr == 0, len > 0)` 返回 `Err(HalError::NullPointer)` 加以拦截。
:::

---

## 3. 硬件发现、内存分配与内核启动时序

所有后端都遵循相同的五步执行流程，从驱动发现一路贯通至内核执行完成。

```mermaid
sequenceDiagram
    autonumber
    participant App as 调用方 / synop-compute
    participant Pal as synop_hal::pal (OsPal)
    participant Core as synop_hal::core
    participant Dev as 后端 (CPU / CUDA / Metal / TPU)

    App->>Pal: DynamicLib::open(DriverProbeSpec)
    Pal-->>App: SymbolResolver 或平滑 CpuFallback
    App->>Dev: enumerate_all_devices() / probe_cpu_isa()
    Dev-->>App: DeviceCapabilitiesSummary + GpuArchProfile
    App->>Core: DeviceBacking::from_raw(ptr, byte_len, op)
    Note over Core,Dev: 在启动前拦截 (ptr == 0 && byte_len > 0)
    Core->>Dev: stream.launch(CompiledKernel, LaunchGrid, KernelArgs)
    Dev-->>App: 24B HalEventToken（异步完成栅栏）
```

:::steps
#### 1. 探测硬件与运行时驱动（`pal` + `accel`）
`enumerate_all_devices()` 始终先注册 CPU 设备，随后请求 `OsPal` 探测可选的加速器共享库（`libcuda.so.1`、`libamdhip64.so`、`Metal.framework`、`libvulkan.so.1`、`libtpu.so` / `PJRT_PLUGIN_PATH`）。

#### 2. 查询 ISA 与 GPU 架构画像
在 CPU 上使用 `IsaCapabilityProbe`（AVX2、FMA、F16C、AVX-512、NEON），在 NVIDIA GPU 上使用 `GpuArchProfile::from_sm(major, minor)` 以选择 FlashAttention 版本（`FA1`..`FA4`）、FP8 Tensor Core 支持及 `NvrtcTargetResolver` 编译目标。

#### 3. 将每个缓冲区包装为 `DeviceBacking`（零 NULL 闸门）
零字节张量构造为 `DeviceBacking::Empty`（完全不含地址字段）。非空分配则在 `DeviceAddr` 中封装 `NonZeroU64`，并与 `NonZeroUsize` 字节长度配对。

#### 4. 配置 `DenormalGuard`（CPU）或 `ExecutionStream`（GPU/TPU）
在 CPU 上，`DenormalGuard` 通过 RAII 设置 MXCSR FTZ/DAZ 标志位以消除 100 倍次正规浮点数性能退化，并在析构时恢复硬件寄存器。在加速器上，操作会被入队到带有 `StreamGenId` 标记的强类型 `ExecutionStream` 句柄中。

#### 5. 启动内核并通过 24B `HalEventToken` 同步
每次内核启动都会传递 36 字节定长布局的 `LaunchGrid`（`grid[3]`、`block[3]`、`shared_mem_bytes`、`flags`），并返回或记录一个 24 字节零填充的 `HalEventToken` 用于跨流依赖同步。
:::

---

## 4. 在全部 6 种语言中探测 HAL

每种宿主语言均暴露一致的运行时 HAL 发现、CPU ISA 探测、GPU SM 画像以及 `blis_gemm_f32` 原语。

:::tabs group=lang
@tab [rs] Rust
```rust
use synop_hal::{
    enumerate_all_devices, DeviceBacking, GpuArchProfile, IsaCapabilityProbe,
    NvrtcTargetResolver,
};

let isa = IsaCapabilityProbe::probe();
let devices = enumerate_all_devices();
let sm89 = GpuArchProfile::from_sm(8, 9); // RTX 4090 / RTX 6000 Ada
let nvrtc = NvrtcTargetResolver::resolve(8, 9, 12, 8);
let empty = DeviceBacking::from_raw(0, 0, "demo")?;
assert!(DeviceBacking::from_raw(0, 4096, "demo").is_err()); // HalError::NullPointer
println!("ISA={:?} devices={} fa={:?} nvrtc={}", isa.level, devices.len(), sm89.max_fa, nvrtc.arch_flag);
```

@tab [py] Python
```python
from synop import hal as sh

isa = sh.probe_cpu_isa()
devices = sh.enumerate_devices()
ada = sh.GpuArchProfile.from_sm(8, 9)
nvrtc = sh.resolve_nvrtc_target(8, 9, 12, 8)
print("CPU ISA:", isa, "Devices:", len(devices), "Ada FA:", ada, "NVRTC:", nvrtc)
print("DenormalGuard OK:", sh.verify_denormal_guard())
```

@tab [ts] TypeScript
```ts
import { hal } from "@synop-rs/synop";

const isa = hal.probeCpuIsa();
const ada = hal.gpuProfileFromSm(8, 9);
const fa2Ok = hal.gpuProfileSupportsFa(8, 9, "fa2");
const nvrtc = hal.resolveNvrtcTarget(8, 9, 12, 8);
console.log({ isa, ada, fa2Ok, nvrtc, thpBytes: hal.THP_THRESHOLD_BYTES });
```

@tab [cpp] C++20
```cpp
#include <cstdio>
#include "synop/hal.hpp"

int main() {
    auto isa = synop::hal::probe_cpu_isa();
    auto ada = synop::hal::gpu_profile_from_sm(8, 9);
    auto page = synop::hal::os_page_size();
    std::printf("page=%zu has_avx2=%d\n", page, isa.value().has_avx2 ? 1 : 0);
    return 0;
}
```

@tab [cs] C# / Unity
```csharp
using SynOP.Hal;

var isa = HalRuntime.ProbeCpuIsa();
var ada = HalRuntime.GpuProfileFromSm(8, 9);
ulong pageSize = HalRuntime.OsPageSize();
Console.WriteLine($"Page={pageSize}, AVX2={isa.HasAvx2}");
```

@tab [java] Java 23 / KMP
```java
import rs.synop.hal.HalRuntime;

var isa = HalRuntime.probeCpuIsa().unwrap();
var ada = HalRuntime.gpuProfileFromSm(8, 9).unwrap();
long page = HalRuntime.osPageSize();
System.out.println("Page=" + page + " AVX2=" + isa.hasAvx2());
```
:::

---

## 5. 深度参考与后端矩阵

:::details 支持的硬件后端与运行时驱动矩阵
| 后端 | `OsPal` 加载的运行时库 | 执行与编译器栈 | 主要应用场景 |
| :--- | :--- | :--- | :--- |
| **CPU** | 无（始终可用） | 显式 AVX2+FMA+F16C / NEON、6x16 `blis_gemm_f32`、`CpuWorkStealingPool`、Linux THP `NumaSlabAllocator`、MXCSR `DenormalGuard` | 通用回退、CI 测试、边缘设备与游戏引擎 CPU 推理 |
| **NVIDIA CUDA** | `libcuda.so.1`、`libnvrtc.so`、`libcublasLt.so`、`libcufft.so` | Driver API、NVRTC JIT、cuBLASLt、VMM（`CudaVmmService`）、CUDA Graphs（`CudaGraphService`）、Green Contexts | 高吞吐 LLM 训练、FP8/BF16 推理服务、FlashAttention |
| **AMD ROCm / HIP** | `libamdhip64.so`、`libhiprtc.so` | HIP 驱动虚表 + `HiprtcCompiler` | AMD Instinct MI250/MI300 GPU 训练与推理服务 |
| **Apple Metal** | `Metal.framework`（macOS / iOS） | 统一内存架构（UMA）、MSL/metallib、`MTLSharedEvent` | Apple Silicon Mac 笔记本与 iOS 端侧推理 |
| **Vulkan 1.3** | `libvulkan.so.1` / `vulkan-1.dll` | SPIR-V 计算着色器、存储缓冲区、`VkFence` | 无 CUDA/Metal 依赖的跨厂商桌面/Android GPU 计算 |
| **Google TPU / OpenXLA** | `libtpu.so` 或 `$PJRT_PLUGIN_PATH` | 完整 PJRT C API 虚表（`PjrtApiVTable`、`TpuDevice`、`TpuCompiledExecutable`） | Cloud TPU Pod 与兼容 OpenXLA PJRT 的加速器 |
| **Custom OOT / NPU** | 通过 `HalDeviceRegistry` 注册的用户插件 | 实现 `HardwareDevice`、`DeviceBuffer`、`ExecutionStream`、`CompiledKernel` | 专有 NPU、AI ASIC、自定义嵌入式 DSP |
:::

:::details HAL 核心定长布局类型与安全守卫
| 符号 | 大小 / 不变量 | 作用 |
| :--- | :--- | :--- |
| `DeviceAddr` | `8 B`（`#[repr(transparent)] NonZeroU64`） | 物理级非空设备地址；`checked_add` 拒绝 `u64` 回绕 |
| `DeviceBacking` | 枚举（`Empty` / `Allocated { addr, len }`） | 从结构上隔离 0 字节视图与非空已分配缓冲区 |
| `HalEventToken` | `24 B`（零填充） | 可安全跨越 C99 FFI 的跨流同步令牌 |
| `LaunchGrid` | `36 B`（定长布局） | 3D grid/block 维度、共享内存字节数及启动标志 |
| `ForkEpochStamp` | 进程 PID + 纪元计数器 | 检测 Python/Unix 工作进程中的 `fork()`，防止损坏 GPU 驱动句柄 |
| `PathNormalizer` | 严格词法路径沙箱 | 加载插件/模型时拦截 `..` 目录遍历与 ZIP-slip 攻击 |
| `DenormalGuard` | RAII MXCSR 寄存器守卫 | 在 CPU 内核执行期间启用 FTZ/DAZ，并在析构时恢复硬件状态 |
| `THP_THRESHOLD_BYTES` | `2 MiB`（`2_097_152 B`） | `NumaSlabAllocator` 启用 Linux 透明大页（THP）的对齐阈值 |
:::

:::details HAL 验证与故障排查命令
```bash
# 安全运行全部 synop-hal 单元测试，不触碰正在使用的 GPU
CUDA_VISIBLE_DEVICES= cargo test -p synop-hal

# 检查 C99/C++20 HAL ABI 与 POD 布局证明
CUDA_VISIBLE_DEVICES= cargo test -p synop-ffi hal
```

| 现象 | 根本原因 | 解决方法 |
| :--- | :--- | :--- |
| 在 GPU 机器上 `enumerate_all_devices()` 仅返回 CPU | `CUDA_VISIBLE_DEVICES=` 被设为空，或 `libcuda.so.1` 不在 `LD_LIBRARY_PATH` 中 | 运行 GPU 任务时取消设置 `CUDA_VISIBLE_DEVICES`，并用 `ldconfig -p \| grep libcuda` 检查 |
| 内核启动时出现 `HalError::NullPointer` | 非空 `byte_len > 0` 与裸指针 `0` 配对 | 空切片应以 `byte_len == 0` 构造（`DeviceBacking::Empty`） |
| Python `multiprocessing` `fork` 后出现失效 CUDA 句柄错误 | 子进程继承了父进程的 CUDA 主上下文 | 改用 `spawn` 启动方式，或在重新初始化前检查 `ForkEpochStamp::is_forked()` |
:::
