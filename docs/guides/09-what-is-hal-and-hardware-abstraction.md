# 09 — What Is HAL? Hardware Abstraction Layer Architecture

:::tldr
- **Goal** | Understand what a Hardware Abstraction Layer (HAL) is, why deep learning frameworks break without one, and how `synop-hal` runs one binary across CPU, CUDA, ROCm, Metal, Vulkan, TPU, and custom NPUs.
- **Order** | `OS PAL (dlopen)` -> `Probe ISA / GPU` -> `DeviceBacking (non-null)` -> `ExecutionStream` -> `Kernel Launch`
- **Guarantee** | Zero compile-time vendor SDK linkage, physical `NULL` elimination (`DeviceAddr(NonZeroU64)`), and fork-safe runtime driver discovery.
:::

---

## 1. What Is HAL (Hardware Abstraction Layer)?

A **Hardware Abstraction Layer (HAL)** is the thin Layer-0 boundary between your machine learning code and physical silicon (CPUs, NVIDIA GPUs, AMD GPUs, Apple Silicon, Vulkan GPUs, Google TPUs, and custom NPUs).

Without a HAL, every tensor op (`matmul`, `softmax`, `rmsnorm`) would hardcode vendor-specific C calls (`cuLaunchKernel`, `hipModuleLaunchKernel`, `MTLComputeCommandEncoder`). With `synop-hal`, upper layers (`synop-compute`, `synop-nn`, `synop-serve`, `synop-framework`) speak to four stable traits — `HardwareDevice`, `DeviceBuffer`, `ExecutionStream`, and `CompiledKernel` — while the HAL handles driver discovery, memory addresses, and dispatch underneath.

:::cards
@card [LAYER 0A] `synop_hal::pal` (OS Firewall)
Loads shared libraries (`libcuda.so.1`, `libamdhip64.so`, `libvulkan.so.1`, `libtpu.so`) via `dlopen`/`dlsym` at runtime. Also enforces `ForkEpochStamp`, OS CSPRNG, and ZIP-slip-proof `PathNormalizer`.

@card [LAYER 0B] `synop_hal::core` (Zero-NULL Contract)
Defines `DeviceAddr(NonZeroU64)`, `DeviceBacking::{Empty, Allocated}`, 24B `HalEventToken`, 36B `LaunchGrid`, `GpuArchProfile`, and the 4 dyn-compatible device traits.

@card [LAYER 0C] `synop_hal::cpu` (SIMD & BLIS Engine)
Probes runtime CPU ISA (AVX2+FMA+F16C / NEON), sets MXCSR `DenormalGuard`, manages Linux THP `NumaSlabAllocator`, and executes multi-core 6x16 `blis_gemm_f32` and quantized GEMV.

@card [LAYER 0D] `synop_hal::accel` (6 Backends + OOT/NPU)
Runtime-loaded CUDA, ROCm/HIP, Apple Metal, Vulkan 1.3 Compute, Google TPU/PJRT, plus `HalDeviceRegistry` for out-of-tree (OOT) NPU plugins.
:::

```mermaid
flowchart TD
    subgraph APP["Upper SynOP Stack (Hardware-Agnostic)"]
        UP["synop-compute / synop-nn / synop-serve / synop-framework<br/>Calls HardwareDevice, DeviceBuffer, ExecutionStream"]:::copper
    end

    subgraph HAL_CORE["Layer 0 — synop-hal Core & OS PAL"]
        CORE["synop_hal::core<br/>DeviceAddr(NonZeroU64) + DeviceBacking + 36B LaunchGrid"]:::teal
        PAL["synop_hal::pal<br/>dlopen / dlsym + ForkEpochStamp + PathNormalizer"]:::teal
    end

    subgraph SILICON["Runtime-Loaded Hardware Backends (Zero Compile-Time SDK)"]
        CPU["CPU Engine<br/>AVX2+FMA / BLIS 6x16 / THP"]
        CUDA["NVIDIA CUDA<br/>libcuda / NVRTC / cuBLASLt"]
        ROCM["AMD ROCm / HIP<br/>libamdhip64 / hiprtc"]
        MTL["Apple Metal<br/>UMA / MSL / MTLSharedEvent"]
        VK["Vulkan 1.3<br/>SPIR-V / VkFence"]
        TPU["TPU & OOT NPU<br/>PJRT C API / HalDeviceRegistry"]
    end

    UP --> CORE --> PAL
    PAL --> CPU & CUDA & ROCM & MTL & VK & TPU
```

---

## 2. Why Runtime `dlopen` HAL Beats Compile-Time SDK Linking

Traditional frameworks link `libcudart.so` or `libamdhip64.so` at compile time. That forces users to download 4 GB vendor toolkits just to compile, and causes immediate dynamic-linker crashes (`libcuda.so not found`) when the binary runs on a CPU-only laptop or CI node.

:::compare
@col bad Traditional Compile-Time SDK Linking
- Requires NVIDIA CUDA Toolkit or ROCm SDK installed on every build machine.
- Separate wheel/binary builds needed for CPU-only, CUDA 12.1, CUDA 12.8, and ROCm.
- Missing driver crashes process startup before `main()` even runs.
- Raw `uint64_t` device pointers allow `0x0` NULL dereferences into GPU kernels.

@col good SynOP Runtime `dlopen` PAL (`synop-hal`)
- One pure-Rust binary compiles on any machine with zero vendor SDKs installed.
- `OsPal` probes drivers at runtime; missing GPUs cleanly fall back to AVX2/NEON CPU.
- `ForkEpochStamp` detects `fork()` in worker processes and invalidates stale GPU contexts.
- `DeviceBacking::from_raw` rejects `(ptr == 0, len > 0)` with `Err(HalError::NullPointer)`.
:::

---

## 3. Hardware Discovery, Allocation & Launch Sequence

Every backend follows the same five-step execution sequence from driver discovery to kernel completion.

```mermaid
sequenceDiagram
    autonumber
    participant App as Caller / synop-compute
    participant Pal as synop_hal::pal (OsPal)
    participant Core as synop_hal::core
    participant Dev as Backend (CPU / CUDA / Metal / TPU)

    App->>Pal: DynamicLib::open(DriverProbeSpec)
    Pal-->>App: SymbolResolver or clean CpuFallback
    App->>Dev: enumerate_all_devices() / probe_cpu_isa()
    Dev-->>App: DeviceCapabilitiesSummary + GpuArchProfile
    App->>Core: DeviceBacking::from_raw(ptr, byte_len, op)
    Note over Core,Dev: Rejects (ptr == 0 && byte_len > 0) before launch
    Core->>Dev: stream.launch(CompiledKernel, LaunchGrid, KernelArgs)
    Dev-->>App: 24B HalEventToken (async completion fence)
```

:::steps
#### 1. Probe hardware and runtime drivers (`pal` + `accel`)
`enumerate_all_devices()` always registers the CPU device first, then asks `OsPal` to probe optional accelerator libraries (`libcuda.so.1`, `libamdhip64.so`, `Metal.framework`, `libvulkan.so.1`, `libtpu.so` / `PJRT_PLUGIN_PATH`).

#### 2. Query ISA and GPU architecture profile
Use `IsaCapabilityProbe` on CPU (AVX2, FMA, F16C, AVX-512, NEON) and `GpuArchProfile::from_sm(major, minor)` on NVIDIA GPUs to select FlashAttention version (`FA1`..`FA4`), FP8 Tensor Core support, and `NvrtcTargetResolver` compilation targets.

#### 3. Wrap every buffer in `DeviceBacking` (Zero-NULL Gate)
Zero-byte tensors construct `DeviceBacking::Empty` (no address field at all). Non-empty allocations wrap a `NonZeroU64` inside `DeviceAddr` paired with `NonZeroUsize` byte length.

#### 4. Configure `DenormalGuard` (CPU) or `ExecutionStream` (GPU/TPU)
On CPU, `DenormalGuard` sets MXCSR FTZ/DAZ bits via RAII to eliminate 100x subnormal float slowdowns, then restores the hardware register on drop. On accelerators, operations enqueue onto typed `ExecutionStream` handles tagged with `StreamGenId`.

#### 5. Launch kernels and synchronize with 24B `HalEventToken`
Every kernel launch passes a 36-byte fixed-layout `LaunchGrid` (`grid[3]`, `block[3]`, `shared_mem_bytes`, `flags`) and returns or records a 24-byte zero-padding `HalEventToken` for cross-stream dependencies.
:::

---

## 4. Probing HAL Across All 6 Languages

Every host language exposes the same runtime HAL discovery, CPU ISA probe, GPU SM profile, and `blis_gemm_f32` primitives.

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

## 5. Deep Reference & Backend Matrix

:::details Supported Hardware Backends & Runtime Driver Matrix
| Backend | Runtime Library Loaded by `OsPal` | Execution & Compiler Stack | Primary Use Case |
| :--- | :--- | :--- | :--- |
| **CPU** | None (always available) | Explicit AVX2+FMA+F16C / NEON, 6x16 `blis_gemm_f32`, `CpuWorkStealingPool`, Linux THP `NumaSlabAllocator`, MXCSR `DenormalGuard` | Universal fallback, CI tests, edge & game-engine CPU inference |
| **NVIDIA CUDA** | `libcuda.so.1`, `libnvrtc.so`, `libcublasLt.so`, `libcufft.so` | Driver API, NVRTC JIT, cuBLASLt, VMM (`CudaVmmService`), CUDA Graphs (`CudaGraphService`), Green Contexts | High-throughput LLM training, FP8/BF16 serving, FlashAttention |
| **AMD ROCm / HIP** | `libamdhip64.so`, `libhiprtc.so` | HIP Driver vtable + `HiprtcCompiler` | AMD Instinct MI250/MI300 GPU training & serving |
| **Apple Metal** | `Metal.framework` (macOS / iOS) | Unified Memory Architecture (UMA), MSL/metallib, `MTLSharedEvent` | Apple Silicon Mac laptops & iOS on-device inference |
| **Vulkan 1.3** | `libvulkan.so.1` / `vulkan-1.dll` | SPIR-V compute shaders, storage buffers, `VkFence` | Cross-vendor desktop/Android GPU compute without CUDA/Metal |
| **Google TPU / OpenXLA** | `libtpu.so` or `$PJRT_PLUGIN_PATH` | Full PJRT C API vtable (`PjrtApiVTable`, `TpuDevice`, `TpuCompiledExecutable`) | Cloud TPU pods & OpenXLA PJRT-compatible accelerators |
| **Custom OOT / NPU** | User plugin via `HalDeviceRegistry` | Implement `HardwareDevice`, `DeviceBuffer`, `ExecutionStream`, `CompiledKernel` | Proprietary NPUs, AI ASICs, custom embedded DSPs |
:::

:::details HAL Core Fixed-Layout Types & Security Guards
| Symbol | Size / Invariant | Purpose |
| :--- | :--- | :--- |
| `DeviceAddr` | `8 B` (`#[repr(transparent)] NonZeroU64`) | Physically non-null device address; `checked_add` rejects `u64` wraparound |
| `DeviceBacking` | Enum (`Empty` / `Allocated { addr, len }`) | Structurally separates 0-byte views from non-null allocated buffers |
| `HalEventToken` | `24 B` (zero padding) | Cross-stream synchronization token safe across C99 FFI |
| `LaunchGrid` | `36 B` (fixed layout) | 3D grid/block dimensions, shared memory bytes, and launch flags |
| `ForkEpochStamp` | Process PID + epoch counter | Detects `fork()` in Python/Unix workers to prevent corrupted GPU driver handles |
| `PathNormalizer` | Strict lexical path jail | Blocks `..` directory traversal and ZIP-slip attacks when loading plugins/models |
| `DenormalGuard` | RAII MXCSR register guard | Enables FTZ/DAZ during CPU kernel execution and restores hardware state on drop |
| `THP_THRESHOLD_BYTES` | `2 MiB` (`2_097_152 B`) | Alignment threshold for Linux Transparent Huge Pages in `NumaSlabAllocator` |
:::

:::details HAL Verification & Troubleshooting Commands
```bash
# Run all synop-hal unit tests safely without touching active GPUs
CUDA_VISIBLE_DEVICES= cargo test -p synop-hal

# Check C99/C++20 HAL ABI & POD layout proofs
CUDA_VISIBLE_DEVICES= cargo test -p synop-ffi hal
```

| Symptom | Root Cause | Fix |
| :--- | :--- | :--- |
| `enumerate_all_devices()` returns only CPU on a GPU machine | `CUDA_VISIBLE_DEVICES=` is set empty, or `libcuda.so.1` is not on `LD_LIBRARY_PATH` | Unset `CUDA_VISIBLE_DEVICES` for GPU runs and verify `ldconfig -p \| grep libcuda` |
| `HalError::NullPointer` on kernel launch | Non-empty `byte_len > 0` paired with raw pointer `0` | Construct empty slices with `byte_len == 0` (`DeviceBacking::Empty`) |
| Stale CUDA handle error after Python `multiprocessing` `fork` | Child process inherited parent's CUDA primary context | Use `spawn` start method or check `ForkEpochStamp::is_forked()` before re-initializing |
:::
