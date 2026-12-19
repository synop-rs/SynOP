# 01 — 快速开始与多语言构建矩阵

欢迎使用 **SynOP** —— 一个纯 Rust 原生、跨硬件（CPU、CUDA、ROCm、Metal、Vulkan、TPU/PJRT 及自定义 OOT/NPU）的深度学习、推理服务与通用强化学习框架。

本手册将循序渐进地介绍工作区的组织方式，如何在每种受支持的语言和游戏引擎中安装与构建 SynOP，如何用六种语言编写并运行你的第一个端到端程序，以及如何排查常见的环境问题。

> **GPU 隔离约定**：在运行活跃 GPU 负载的工作站上，本指南中的所有 CPU 单元测试、集成测试和代码生成检查均可通过在命令前添加 `CUDA_VISIBLE_DEVICES=` 安全执行。

---

## 1. 适用读者与 SynOP 架构组织

无论你是编写零分配 Rust 或 C++20 内核的**系统工程师**、在 Python 中结合 PyTorch/HuggingFace 互操作进行迭代的**机器学习研究员**、在 Node.js 中运行诊断套件的**全栈 TypeScript 工程师**，还是在 Unreal Engine 5、Unity、Android 或 iOS 中交付推理能力的**游戏/移动端开发者**——你所交互的都是完全一致的 Rust 执行引擎。

SynOP 在整个代码仓库中强制执行三条架构准则：
1. **核心技术栈零外部运行时依赖**：从 FP8/GGUF 量化与 BLIS GEMM，到自动微分、神经网络层、推理服务、深度诊断与跨框架转译器，全部实现于 22 个模块化工作区 crate 之中。
2. **单一事实来源（SSOT）ABI 代码生成**：`synop-opschema` 定义了规范的 63 个核心算子与模式常量；`synop-xtask` 确定性地为 **6 种语言**生成完全同步的头文件与绑定（`generated/{include,python,ts,csharp,java,kotlin}`）。
3. **编译期安全优先**：数值有限性、物理 NULL 排除以及 FFI panic 防火墙是所有语言绑定共享的核心不变量（参见 [02 — 安全性与数值完整性](02-safety-and-numeric-integrity.md)）。

### 22 个工作区 Crate 一览

| 层级 | Crate | 核心职责 | 何时需要接触 |
| :--- | :--- | :--- | :--- |
| **根门面** | `synop` (`.`) | 统一 Rust 门面，重导出所有层级并提供可选 PyO3 Python 扩展（`src/python/`） | 在 Rust 应用中引入 SynOP，或通过 `maturin` 构建 Python wheel |
| **基础层** | `synop-dtype` | `#![no_std]` 数值格式、SoftFloat、FP8（9 种类型）、BitPacked1、17 种量化方案、领域标量（`FiniteF32`..`LogProbF32`）与 `PhiloxRng` | 新增量化编解码器、dtype、领域标量或确定性随机数逻辑 |
| **基础层** | `synop-opschema` | `#![no_std]` 64B `OpDescriptor`、63 个核心算子模式、符号形状推断与 14 个领域算子规范 | 在运行 `synop-xtask` 之前新增或修改规范算子签名 |
| **Layer 0 (HAL)** | `synop-hal` | OS PAL 动态驱动加载器（`dlopen`）、`DeviceAddr`/`DeviceBacking`、AVX2+FMA CPU BLIS GEMM，以及运行时加载的 CUDA/ROCm/Metal/Vulkan/TPU-PJRT 后端 | 移植到新硬件、调优 SIMD/GPU 驱动或调试设备发现 |
| **Layer 1** | `synop-compute` | 缓存块分配器、`DenseTensor`、零字节 `TypedTensor<S>`、`DeviceNumericStatus` 锁存器以及融合 CPU/GPU 计算内核 | 实现或优化张量内核、FlashAttention 或类型状态转换 |
| **Layer 1.5** | `synop-dist` | 运行时 `libnccl.so.2` 加载器、可插拔 `CollectiveBackend` SPI、DDP 与 FSDP ZeRO-3 | 配置多卡集合通信或分片分布式训练 |
| **Layer 2** | `synop-tensor` | 独立矩阵数学、einsum、缩放/分组 BLAS、精确/迭代/随机化线性代数（cuSOLVER + CPU）、稀疏 CSR/COO 与空间 kNN | 在不引入神经网络依赖的情况下执行数值线性代数或稀疏/空间算子 |
| **Layer 2** | `synop-graph` | 静态 SSA 图 IR、编译器 Pass（DCE/CSE/融合）、静态内存规划器与 CUDA Graph 捕获/重放 | 编译静态执行图或降低内核启动开销 |
| **Layer 2** | `synop-io` | 零依赖 Safetensors v1 与 GGUF v3 检查点读写器 | 加载 HuggingFace `.safetensors` 或量化 `.gguf` 权重 |
| **Layer 3a** | `synop-autograd` | 反向模式 Tape/VJP 引擎、10 种融合优化器（`AdamW`、`Lion`、`Adafactor` 等）、`VerifiedGrads<'a>` 与 `GradScaler` | 编写自定义反向传播、优化器或混合精度训练循环 |
| **Layer 3a** | `synop-nn` | 核心网络层（`Linear`、`RmsNorm`、`Embedding`、`Conv`）、KV 缓存、`LlamaForCausalLM`、MoE、SSM、DiT、DLM 与投机草稿器 | 构建模型架构或训练神经网络模块 |
| **Layer 3a** | `synop-vision` | `RoIAlign`、`GridSample`、NMS、GIoU、Swin 窗口、Mixup/CutMix 与 ConvNeXt/Swin/ViT/MBConv/FPN 主干网络 | 计算机视觉预处理、目标检测或主干模型 |
| **Layer 3a** | `synop-audio` | STFT、Mel、MFCC、Griffin-Lim、SincResample、SpecAugment 与 Conformer/RNN-T/RVQ/FSQ 语音模块 | 音频 DSP 前端或语音/声学建模 |
| **Layer 3a** | `synop-3d` | 3D 高斯泼溅（EWA 投影 + 分块光栅化器）、Instant-NGP HashGrid NeRF 与 PointNet++ 网络层 | 神经渲染、点云处理或 3D 空间游戏引擎集成 |
| **Layer 3b** | `synop-inspect` | 零开销 `ActiveSessionRegistry`、`JacobianLens`、`GradientChecker`、`NormChecker`、`DiagnosticsSuite`、CKA 与量化 SQNR 取证 | 排查 NaN/梯度爆炸、校验 VJP/JVP 伴随或分析各层健康度 |
| **Layer 4** | `synop-model` | 冻结多网络拓扑、零拷贝 `WeightBank`、CoW `StateBank`、4 域 `PrecisionMap`、`AdapterBank` 与 `ModalityRouter` | 管理多适配器模型、LoRA 权重库或混合精度计划 |
| **Layer 5** | `synop-serve` | 纯推理引擎：连续批处理、分页 KV 池、前缀基数树缓存、无状态 Philox 解码、投机解码与多 LoRA SGMV | 部署无训练开销的低延迟 LLM/多模态推理服务 |
| **Layer 6** | `synop-framework` | 轻量可组合训练与通用强化学习框架（`GRPO`、`Dr.GRPO`、`RLOO`、`PPO`、`DPO`、`SimPO`、`OPD`、扩散/流 RL、控制 RL） | 运行后训练 RLVR、蒸馏或控制类强化学习循环 |
| **互操作轴** | `synop-translate` | 中心枢纽规范 IR、`DialectVerifier`、`SourceRewriter`、权重/布局翻译器、多目标代码生成器（PyTorch/HF/JAX/SynOP）与等价性预言机 | 将 PyTorch/HuggingFace/JAX 模型导入 SynOP 或跨框架导出 |
| **FFI 桥接** | `synop-ffi` | 纯 C99 ABI（`libsynop_ffi`）、1032B `dlclose` 安全 TLS `PanicFirewall`，以及 C++20/C#/Java/UE5/Unity/移动端原生目标 | 向 C99、C++20、C#、Java、Kotlin、Swift、UE5 或 Unity 暴露新的 Rust API |
| **Node 桥接** | `synop-node` | 纯 C Node-API v9（`napi-rs`）原生插件（`synop_node.node`），支撑 `@synop-rs/synop` | 向 TypeScript 与 Node.js 暴露新的 Rust API |
| **代码生成工具** | `synop-xtask` | 确定性 SSOT 代码生成器，向 `generated/` 输出 ABI 头文件与算子表 | 编辑 `synop-opschema` 后重新生成或校验（`--check`）6 语言模式产物 |

---

## 2. 工具链前置条件矩阵

| 目标平台 | 最低工具链要求 | 构建 / 测试命令 | 打包产物 |
| :--- | :--- | :--- | :--- |
| **Rust 核心** | Rust 1.75+（2021 edition） | `cargo test` | 工作区 crate（`synop` + 21 个 crate） |
| **Python** | Python 3.10+（已测 3.11） | `uv` + `maturin` + `pytest` | PyPI wheel（`synop`） |
| **TypeScript / JS** | Node.js 20.0+（ESM + TC39 `using`） | `cargo` + `node ./scripts/stage-native.mjs` + `npm test` | `@synop-rs/synop`（`synop_node.node` + `dist/`） |
| **C99 & C++20** | GCC 11+ / Clang 14+ / MSVC 2022，CMake 3.20+ | `cargo` + `cmake` + `ctest` | `libsynop_ffi.{so,dylib,dll,a}` + `cpp/include/synop/` |
| **Unreal Engine 5** | UE 5.3+（C++20） | `./scripts/pack_unreal_plugin.sh` | `unreal/Plugins/SynOP/` |
| **C# / .NET / Unity** | .NET 8 SDK（`netstandard2.1` + `net8.0`），Unity 2022.3+ | `dotnet test csharp/SynOP.sln` + `./scripts/pack_unity_upm.sh` | `SynOP.dll` 与 UPM `unity/Packages/com.synop.runtime/` |
| **Java / KMP / 移动端** | JDK 23（Panama FFM），Gradle 8.12+，Android NDK / Xcode | `gradle -p jvm check` + `pack_android_aar.sh` / `pack_ios_xcframework.sh` | Maven JAR、Android `jniLibs` AAR、iOS `SynOPFFI.xcframework` |

---

## 3. 分步安装与环境配置

首先克隆代码仓库并进入工作区根目录：

```bash
git clone https://github.com/synop-rs/SynOP.git
cd SynOP
```

### 3.1 Rust 核心（全部 22 个工作区 Crate）

确认 `rustc --version` 输出 `1.75.0` 或更高版本（`rustup update stable`）。CPU 构建无需任何系统 C 库：

```bash
# Verify TypedTensor typestate safety, Deep Diagnostics Suite, Transpiler, and SSOT codegen
CUDA_VISIBLE_DEVICES= cargo test -p synop-compute --lib typed_tensor
CUDA_VISIBLE_DEVICES= cargo test -p synop-inspect
CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-translate
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

### 3.2 Python（`uv` + `maturin` + 可选 PyTorch/HF 等价性验证环境）

SynOP 使用 `uv` 构建快速且可复现的 Python 环境，并通过 `maturin` 编译 PyO3 原生模块（`synop._core`）：

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python maturin pytest
CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv      # Editable PyO3 build into .venv
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/   # Full zero-dep Python suite
```

**可选的实机 PyTorch + HuggingFace 数值等价性测试**：将 `torch` 和 `transformers` 安装在独立环境中，以保持 `.venv` 零依赖，然后运行：

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=python /path/to/torch-env/bin/python -m pytest -v tests/python/test_translate.py
```

### 3.3 TypeScript / Node.js（`@synop-rs/synop`，Node-API v9）

确认 `node --version` 为 `>=20.0.0`（`ts/package.json` 要求支持原生 ESM、`node:test` 以及 TC39 `using` / `Symbol.dispose`）：

```bash
(cd ts && npm install)
CUDA_VISIBLE_DEVICES= cargo build -p synop-node
# Stage target/debug/libsynop_node.{so,dylib,dll} -> ts/synop_node.node and sync _opschema_generated.ts
node ts/scripts/stage-native.mjs
# (Release: cargo build -p synop-node --release && SYNOP_PROFILE=release node ts/scripts/stage-native.mjs)
(cd ts && CUDA_VISIBLE_DEVICES= npm test)
```

也可以一次性执行 `(cd ts && CUDA_VISIBLE_DEVICES= npm run build && npm test)`。

### 3.4 C99 与 C++20（`libsynop_ffi`，`-fno-exceptions -fno-rtti`）

`cpp/include/synop/` 中的每个 C++20 头文件都在标准 C++20 以及严格的 `-fno-exceptions -fno-rtti`（返回 `synop::Expected<T>` 而非抛出异常）两种模式下通过测试：

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
# Defaults SYNOP_FFI_LIB_DIR to target/debug; pass -DSYNOP_FFI_LIB_DIR=$PWD/target/release for release
CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build
CUDA_VISIBLE_DEVICES= cmake --build cpp/build -j
CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build --output-on-failure -V
```

在你自己的 CMake 项目中，直接链接 `SynOP::synop`（该目标会自动导出 `cpp/include`、`generated/include`、`cxx_std_20` 与 `libsynop_ffi`）。

### 3.5 Unreal Engine 5.3+ 原生插件

SynOP 内置 UE5 插件描述文件（`unreal/Plugins/SynOP/SynOP.uplugin`，支持 UE `5.3.0+`，覆盖 `Win64`、`Linux`、`Mac`、`Android` 与 `IOS`）：

```bash
# Validates SynOP.uplugin, builds release synop-ffi, and stages headers + synop_abi.h + native lib
CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh   # Optional flags: --debug, --skip-rust
cp -r unreal/Plugins/SynOP /path/to/YourUEProject/Plugins/SynOP
```

随后在 `.uproject` 中启用 `"SynOP"`，在 `<YourGame>.Build.cs` 的 `PublicDependencyModuleNames` 中加入 `"SynOPRuntime"`，重新生成项目文件，并 `#include "synop/synop.hpp"`（完全兼容 Unreal 默认的 `-fno-exceptions -fno-rtti` 编译选项）。

### 3.6 C# / .NET / Unity（`netstandard2.1` + `net8.0` + UPM + IL2CPP）

`csharp/src/SynOP/SynOP.csproj` 同时面向 `netstandard2.1`（Unity Mono + IL2CPP）与 `net8.0`（桌面/服务端 .NET）多目标编译：

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln
CUDA_VISIBLE_DEVICES= ./scripts/pack_unity_upm.sh       # Optional flags: --debug, --skip-rust, --skip-dotnet
```

`pack_unity_upm.sh` 会校验 `unity/Packages/com.synop.runtime/Runtime/` 中不存在同目录 `.asmdef` 冲突或空 `.asmdef` 目录，然后将 `SynOP.dll` 暂存到 `Plugins/Managed/`，并将 `libsynop_ffi.*` 暂存到 `Plugins/<OS>/<Arch>/`。在 Unity 2022.3+ 中，通过 **Package Manager → Add package from disk... → `unity/Packages/com.synop.runtime/package.json`** 即可导入。

> **Unity IL2CPP AOT 说明**：所有 P/Invoke 结构体（`FiniteF32`、`DeviceAddr`、`SynopNumericStatusInfoNative`、`SynopGrpoLossResultNative`）均为严格可直传（blittable）类型，并附带与 C99 对齐的布局断言。热路径 API 接受 `ReadOnlySpan<float>` / `Span<float>`（支持 `stackalloc` 与 `NativeArray<T>`），确保在 IL2CPP 下实现**零 GC** 的逐帧更新。

### 3.7 Java 23（Panama FFM）/ Kotlin Multiplatform / Android AAR / iOS XCFramework

`jvm/` 包含 `:synop-java`（JDK 23 Panama FFM —— 零 JNI 样板代码）、`:synop-jni`（Android/旧版 JVM）、`:synop-kmp`（Kotlin Multiplatform）以及 `:synop-android`（在设置了 `ANDROID_HOME` 或 `ANDROID_SDK_ROOT` 时自动启用）：

```bash
# Ensure JDK 23 is active (`java -version`); use GRADLE_OPTS if Gradle needs extra heap or no daemon
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= GRADLE_OPTS="-Xmx2g -Dorg.gradle.daemon=false" gradle -p jvm check

# Android AAR (requires ANDROID_NDK_HOME, `cargo install cargo-ndk`, and Android rustup targets)
ANDROID_NDK_HOME=/path/to/ndk ./scripts/pack_android_aar.sh   # Flags: --arm64-only, --api 28, --debug

# iOS XCFramework (macOS + Xcode + aarch64-apple-ios / aarch64-apple-ios-sim targets)
./scripts/pack_ios_xcframework.sh   # Outputs ios/build/SynOPFFI.xcframework
```

---

## 4. 首批完整程序（逐行导览）

下面的每个示例都使用仓库测试套件中已验证的 API 构建一条真实的端到端 SynOP 流水线。

### 4.1 Rust — 编译期安全的因果注意力 Softmax

```rust
use synop_compute::{
    apply_additive_mask, softmax_mask_safe, ComputeContext, ComputeResult, Finite, MaskSafe,
    TypedTensor,
};

fn main() -> ComputeResult<()> {
    // 1. Create a 2-thread CPU compute context (owns allocator + 4B DeviceNumericStatus latch).
    let ctx = ComputeContext::cpu(2)?;

    // 2. Construct proven-Finite attention scores [2, 2]; rejects NaN / ±Inf immediately.
    let scores = TypedTensor::<Finite>::from_f32_slice(&ctx, &[2, 2], &[1.0, 2.0, 0.5, 1.5])?;

    // 3. Build an upper-triangular causal mask [2, 2] with 0.0 on/below diagonal and -Inf above.
    let mask = TypedTensor::<MaskSafe>::causal_mask_f32(&ctx, 2)?;

    // 4. Add Finite + MaskSafe -> MaskSafe (compile-time state transition).
    let masked = apply_additive_mask(&ctx, &scores, &mask)?;

    // 5. Purify MaskSafe -> Finite via softmax (maps -Inf -> 0.0 safely).
    let probs: TypedTensor<Finite> = softmax_mask_safe(&ctx, &masked)?;

    // 6. Copy result back to host Vec<f32> and print.
    let values = probs.as_dense().to_f32_vec(&ctx)?;
    println!("shape={:?} probs={:?}", probs.shape(), values);
    Ok(())
}
// Expected output:
// shape=[2, 2] probs=[1.0, 0.0, 0.26894143, 0.7310586]
```

### 4.2 Python — 原生 RMSNorm + SiLU + 线性投影

```python
import synop
import synop.compute as sc
import synop.nn as snn

# 1. Allocate a native Rust-backed FP32 tensor of shape [2, 4] on CPU.
x = synop.Tensor.from_list([1.0, -0.5, 0.25, 2.0, 0.1, -1.2, 0.8, 0.3], [2, 4])

# 2. Instantiate native Rust modules (deterministic Philox seed on Linear).
norm = snn.RmsNorm(4, eps=1e-5)
proj = snn.Linear(4, 2, bias=True, seed=42)

# 3. Run RMSNorm -> SiLU activation -> Linear projection entirely in Rust.
h = sc.activation(norm.forward(x), "silu")
out = proj.forward(h)

# 4. Inspect shape and host Python list.
print("shape:", out.shape)
print("values:", [round(v, 4) for v in out.tolist()])
# Expected output:
# shape: [2, 2]
# values: [<4 deterministic finite floats for seed=42>]
```

### 4.3 TypeScript — 确定性 RAII（`using`）+ 矩阵乘法 + 范数诊断

```ts
import { NormChecker, Tensor } from "@synop-rs/synop";

// 1. Allocate native Rust tensors backed by TC39 Symbol.dispose (`using` frees deterministically).
using a = Tensor.fromFloat32Array(new Float32Array([1, 2, 3, 4]), [2, 2]);
using b = Tensor.fromFloat32Array([5, 6, 7, 8], [2, 2]);

// 2. Execute native Rust matrix multiplication: [[1,2],[3,4]] @ [[5,6],[7,8]].
using prod = a.matmul(b);
const values = prod.toFloat32Array();
console.log("matmul:", Array.from(values));

// 3. Compute spectral norm, stable rank, and FP8 E4M3 overflow headroom via synop-inspect.
const stats = NormChecker.computeTensorNorms(values, { rows: 2, cols: 2, powerIters: 40 });
console.log({
  l2Norm: Number(stats.l2Norm.toFixed(4)),
  spectralNorm: Number((stats.spectralNorm ?? 0).toFixed(4)),
  fp8HeadroomDb: Number(stats.fp8E4m3HeadroomDb.toFixed(2)),
  hasNonFinite: stats.hasNonFinite,
});
// Expected output:
// matmul: [ 19, 22, 43, 50 ]
// { l2Norm: 72.0694, spectralNorm: 72.0659, fp8HeadroomDb: 19.04, hasNonFinite: false }
```

### 4.4 C++20（`-fno-exceptions -fno-rtti`）— 零开销 `TypedTensor` 流水线

```cpp
#include <cstdio>
#include "synop/synop.hpp"

int main() {
    // 1. Stack-allocated shape and scores (zero heap allocations on input).
    const int64_t dims[2] = {2, 2};
    const float scores[4] = {1.0f, 2.0f, 0.5f, 1.5f};

    // 2. Construct compile-time TypedTensor<FiniteState> and causal TypedTensor<MaskSafeState>.
    auto fin  = synop::TypedTensor<synop::FiniteState>::from_f32_finite(scores, dims);
    auto mask = synop::TypedTensor<synop::MaskSafeState>::causal_mask_f32(2);
    if (!fin || !mask) {
        std::fprintf(stderr, "init failed: %s\n", (!fin ? fin.error() : mask.error()).message.c_str());
        return 1;
    }

    // 3. Apply additive mask (Finite + MaskSafe -> MaskSafe) and purify via softmax (-> Finite).
    auto masked = fin.value().apply_additive_mask(mask.value());
    if (!masked) return 1;
    auto probs = masked.value().softmax_mask_safe();
    if (!probs) return 1;

    // 4. Read back proven-finite probabilities; RAII destructors free all handles automatically.
    auto vec = probs.value().as_tensor().to_vec_f32();
    if (!vec) return 1;
    std::printf("probs = [%.4f, %.4f, %.4f, %.4f]\n",
                vec.value()[0], vec.value()[1], vec.value()[2], vec.value()[3]);
    return 0;
}
// Expected output:
// probs = [1.0000, 0.0000, 0.2689, 0.7311]
```

### 4.5 C# / .NET — 零 GC `Span` 因果 Softmax

```csharp
using System;
using SynOP.Core;

// 1. Allocate input buffers on the stack (zero GC allocations — Unity IL2CPP friendly).
ReadOnlySpan<long> dims = stackalloc long[] { 2, 2 };
ReadOnlySpan<float> scores = stackalloc float[] { 1.0f, 2.0f, 0.5f, 1.5f };

// 2. Create compile-time-tagged FiniteState and MaskSafeState tensors with deterministic Dispose.
using TypedTensor<FiniteState> tFin = TypedTensorOps.FromF32Finite(scores, dims).Unwrap();
using TypedTensor<MaskSafeState> tMask = TypedTensorOps.CausalMaskF32(2).Unwrap();

// 3. Transition Finite + MaskSafe -> MaskSafe -> Finite via purifying softmax.
using TypedTensor<MaskSafeState> tMasked = tFin.ApplyAdditiveMask(tMask).Unwrap();
using TypedTensor<FiniteState> tProbs = tMasked.SoftmaxMaskSafe().Unwrap();

// 4. Copy proven-finite results into a stack buffer with zero heap allocation.
Span<float> outBuf = stackalloc float[4];
tProbs.AsTensor.CopyF32To(outBuf).Unwrap();
Console.WriteLine($"probs = [{outBuf[0]:F4}, {outBuf[1]:F4}, {outBuf[2]:F4}, {outBuf[3]:F4}]");
// Expected output:
// probs = [1.0000, 0.0000, 0.2689, 0.7311]
```

### 4.6 Java 23（Panama FFM）— 零 JNI 原生 `TypedTensor` 流水线

```java
import java.util.Arrays;
import rs.synop.SynopRuntime;
import rs.synop.core.TypedTensor;
import rs.synop.core.TypedTensor.FiniteState;
import rs.synop.core.TypedTensor.MaskSafeState;

public final class QuickStart {
    public static void main(String[] args) {
        System.out.println("SynOP " + SynopRuntime.version() + " ops=" + SynopRuntime.coreOpCount());
        long[] dims = {2L, 2L};
        float[] scores = {1.0f, 2.0f, 0.5f, 1.5f};

        // Try-with-resources deterministically frees Rust handles through Panama FFM.
        try (TypedTensor<FiniteState> tFin = TypedTensor.fromF32Finite(scores, dims).unwrap();
             TypedTensor<MaskSafeState> tMask = TypedTensor.causalMaskF32(2L).unwrap();
             TypedTensor<MaskSafeState> tMasked = TypedTensor.applyAdditiveMask(tFin, tMask).unwrap();
             TypedTensor<FiniteState> tProbs = TypedTensor.softmaxMaskSafe(tMasked).unwrap()) {

            float[] probs = tProbs.asTensor().toF32Array().unwrap();
            System.out.println("probs = " + Arrays.toString(probs));
        }
    }
}
// Expected output:
// SynOP 0.0.1 ops=63
// probs = [1.0, 0.0, 0.26894143, 0.7310586]
```

---

## 5. 工作区目录导览

```text
SynOP/
├── Cargo.toml                         # 22-crate workspace manifest & root `synop` package
├── clippy.toml                        # Workspace-wide lint gates (bans NaN-unsafe partial_cmp)
├── src/                               # Root Rust facade + PyO3 Python bindings (`src/python/`)
├── crates/                            # 21 modular crates (Foundation, L0–L6, Translate, FFI, Node, xtask)
├── python/synop/                      # Pythonic wrapper package (`nn`, `compute`, `inspect`, `translate`, `rl`)
├── ts/                                # `@synop-rs/synop` TypeScript package (Node-API v9 + `scripts/stage-native.mjs`)
├── cpp/                               # Pure C99 headers + C++20 RAII headers + CMake/CTest suite
├── csharp/                            # `SynOP.sln` (`netstandard2.1` + `net8.0`) + xUnit tests
├── unity/Packages/com.synop.runtime/  # Unity UPM package (Mono + IL2CPP AOT)
├── unreal/Plugins/SynOP/              # Unreal Engine 5.3+ native plugin (`SynOP.uplugin`)
├── jvm/                               # `synop-java` (JDK 23 Panama FFM), `synop-jni`, `synop-kmp`, `synop-android`
├── ios/                               # `module.modulemap` & iOS XCFramework build output
├── generated/                         # SSOT 6-language schema artifacts (`include`, `python`, `ts`, `csharp`, `java`, `kotlin`)
├── scripts/                           # `pack_unreal_plugin.sh`, `pack_unity_upm.sh`, `pack_android_aar.sh`, `pack_ios_xcframework.sh`
├── tests/python/                      # Pytest suite (core, diagnostics, RL trainers, translate parity)
└── docs/guides/                       # Engineering manuals 01–08
```

---

## 6. CI 验证清单

在提交 Pull Request 或发布新版本之前，请在工作区根目录依次运行以下命令：

- [ ] **Rust 核心与安全**：`CUDA_VISIBLE_DEVICES= cargo test -p synop-dtype -p synop-hal -p synop-compute -p synop-autograd`
- [ ] **诊断套件与转译器**：`CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-inspect -p synop-translate`
- [ ] **SSOT 6 语言代码生成**：`CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check`
- [ ] **Python 测试套件**：`CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv && CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/`
- [ ] **TypeScript 测试套件**：`CUDA_VISIBLE_DEVICES= cargo build -p synop-node && node ts/scripts/stage-native.mjs && (cd ts && CUDA_VISIBLE_DEVICES= npm test)`
- [ ] **C99 与 C++20（`-fno-exceptions -fno-rtti`）**：`CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi && cmake -S cpp -B cpp/build && cmake --build cpp/build -j && ctest --test-dir cpp/build --output-on-failure`
- [ ] **C# / .NET**：`CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln`
- [ ] **Java 23 / KMP**：`CUDA_VISIBLE_DEVICES= gradle -p jvm check`

---

## 7. 常见环境配置故障排查

| 现象 | 常见原因 | 解决方案 |
| :--- | :--- | :--- |
| 测试在繁忙服务器上意外分配了 GPU 显存 | 未清空 `CUDA_VISIBLE_DEVICES` | 在命令前加上 `CUDA_VISIBLE_DEVICES=` 以强制仅使用 CPU 执行。 |
| `maturin develop` 找不到 Python 或误用系统 `pip` | 缺少 `--uv` 标志或虚拟环境不匹配 | 先通过 `uv venv --python 3.11 .venv` 创建 `.venv`，再运行 `.venv/bin/maturin develop --uv`。 |
| `ts/npm test` 报错 `Cannot find module '.../synop_node.node'` | 原生插件已编译但未暂存到 `ts/` | 运行 `cargo build -p synop-node && node ts/scripts/stage-native.mjs`（Release 构建请加上 `SYNOP_PROFILE=release`）。 |
| C++/C#/Java 运行时无法加载 `libsynop_ffi.so` | 共享库尚未构建或不在动态加载路径中 | 运行 `cargo build -p synop-ffi`；对于 CTest 之外的自定义二进制文件，请设置 `LD_LIBRARY_PATH=$PWD/target/debug`（Linux）或 `DYLD_LIBRARY_PATH`（macOS）。 |
| 执行 `--release` 构建后 CMake 找不到 `synop_ffi` | `SYNOP_FFI_LIB_DIR` 默认指向 `target/debug` | 使用 `cmake -S cpp -B cpp/build -DSYNOP_FFI_LIB_DIR=$PWD/target/release` 重新配置。 |
| `gradle -p jvm check` 遇到 OOM、JDK 版本错误或 Panama 异常 | 当前激活的 JDK 低于 23 或守护进程堆内存过小 | 将 `JAVA_HOME` 指向 JDK 23 并运行 `GRADLE_OPTS="-Xmx2g -Dorg.gradle.daemon=false" gradle -p jvm check`。 |
| `synop-xtask -- codegen --check` 校验失败 | 修改 `synop-opschema` 后未重新生成产物 | 运行 `cargo run -p synop-xtask -- codegen` 并提交 `generated/` 下的更新文件。 |
| `pack_android_aar.sh` 启动后立即退出 | 缺少 `ANDROID_NDK_HOME` 或 `cargo-ndk` | 导出 `ANDROID_NDK_HOME=/path/to/ndk`，安装 `cargo install cargo-ndk`，并通过 `rustup target add` 添加 `aarch64-linux-android` / `x86_64-linux-android`。 |

---

## 8. 延伸阅读

- **深入了解 SynOP 的五层编译期安全保障**：[02 — 安全性与数值完整性](02-safety-and-numeric-integrity.md)
- **探索计算、神经网络、视觉、音频与 3D 核心技术栈**：[03 — 核心技术栈：计算、NN 与多领域](03-core-stack-compute-nn-domains.md)
- **深入检查雅可比谱、有限差分梯度与范数健康度**：[06 — 深度诊断套件](06-deep-diagnostics-suite.md)
- **通过 SynOP 转译 PyTorch / HuggingFace / JAX 模型**：[07 — SynOP 中心枢纽转译器](07-synop-central-hub-transpiler.md)
- **深入了解 C++/C#/Unity/UE5/Java/移动端 FFI 互操作**：[08 — 多语言互操作与游戏引擎](08-polyglot-interop-and-engines.md)
