# 01 — 快速开始与多语言构建矩阵

:::tldr
- **目标** | 在 Rust、Python、TypeScript、C99/C++20、UE5、C#/Unity 与 Java 23/KMP/移动端构建、验证并运行 SynOP。
- **路径** | 架构与 SSOT 流水线 -> 克隆与宿主语言构建 -> 首个可运行程序 -> 深度参考表。
- **保证** | 单一纯 Rust 22-crate 引擎、面向 6 种语言生成的 63 个 SSOT 核心算子，以及共享的编译期数值安全。
:::

---

## 1. 架构与 SSOT 流水线

每种语言绑定与游戏引擎插件均调用同一套 22-crate Rust 执行引擎。`synop-opschema` 定义规范的 63 个核心算子与 14 个领域算子规范，`synop-xtask` 为全部六个宿主目标输出同步的 ABI 产物。

```mermaid
flowchart TD
    subgraph S1 ["1. 基础层与 SSOT Schema (#![no_std] · 2 个 Crate)"]
        DTYPE["synop-dtype<br/>FP8 · 17 种量化 · 标量 · PhiloxRng"]:::copper
        SCHEMA["synop-opschema<br/>64B OpDescriptor · 63 核心算子"]:::copper
    end

    subgraph S2 ["2. HAL、计算、领域与代码生成 (13 个 Crate)"]
        L02["L0–L2 HAL、计算与 IR<br/>hal · compute · dist · tensor · graph · io"]:::teal
        L3["L3a–L3b 训练、领域与诊断<br/>autograd · nn · vision · audio · 3d · inspect"]:::teal
        XTASK["synop-xtask 代码生成<br/>63 核心算子 -&gt; generated/"]:::copper
    end

    subgraph S3 ["3. 推理服务、RL、Hub、FFI 与生成 ABI (7 个 Crate)"]
        L46["L4–L6 模型、服务、RL 与 Hub<br/>model · serve · framework · translate · synop"]:::teal
        FFI["原生 FFI 桥接<br/>PyO3 · synop-node · synop-ffi (C99)"]:::teal
        GEN["generated/ SSOT 产物<br/>include · py · ts · csharp · java · kt"]:::copper
    end

    subgraph S4 ["4. 六种宿主语言与游戏 / 移动端引擎"]
        H1["Rust · Python · TypeScript<br/>Cargo · maturin · Node-API v9"]:::copper
        H2["C99 / C++20 · Unreal Engine 5<br/>-fno-exceptions · SynOP.uplugin"]:::copper
        H3["C#/Unity · Java 23 / KMP<br/>IL2CPP UPM · Panama · AAR/iOS"]:::copper
    end

    DTYPE --> L02
    SCHEMA --> L02
    SCHEMA --> L3
    SCHEMA --> XTASK
    L02 --> L46
    L3 --> L46
    L3 --> FFI
    XTASK --> GEN
    L46 --> H1
    FFI --> H1
    FFI --> H2
    GEN --> H2
    FFI --> H3
    GEN --> H3
```

:::cards
@card [ZERO-DEP CORE] 22 个自包含工作区 Crate
FP8/GGUF 量化、BLIS GEMM、自动微分、神经网络层、推理服务、诊断套件与跨框架转译器均零外部运行时依赖。

@card [SSOT CODEGEN] 一套 Schema，六种语言
`synop-opschema` 定义 63 个核心算子；`synop-xtask` 确定性地在 `generated/{include,python,ts,csharp,java,kotlin}` 下生成同步的头文件与算子表。

@card [SAFETY FIRST] 共享编译期不变量
数值有限性（`TypedTensor<S>`）、物理 NULL 排除（`DeviceBacking`）与 FFI panic 防火墙在所有绑定中保持一致——参见 [02 — 安全与数值完整性架构](02-safety-and-numeric-integrity.md)。
:::

:::details 完整 22-Crate 工作区矩阵
| 层级 | Crate | 核心职责 | 何时修改 |
| :--- | :--- | :--- | :--- |
| **根门面** | `synop` (`.`) | 统一 Rust 门面，重导出所有层级并提供可选 PyO3 Python 扩展（`src/python/`） | 在 Rust 应用中导入 SynOP 或通过 `maturin` 构建 Python wheel |
| **基础层** | `synop-dtype` | `#![no_std]` 格式、SoftFloat、FP8（9 种类型）、BitPacked1、17 种量化方案、领域标量（`FiniteF32`..`LogProbF32`）与 `PhiloxRng` | 新增量化编解码、数据类型、领域标量或确定性 RNG 逻辑 |
| **基础层** | `synop-opschema` | `#![no_std]` 64B `OpDescriptor`、63 个核心算子 Schema、符号形状推导与 14 个领域算子规范 | 在运行 `synop-xtask` 前新增或修改规范算子签名 |
| **Layer 0 (HAL)** | `synop-hal` | OS PAL 动态驱动加载器（`dlopen`）、`DeviceAddr`/`DeviceBacking`、AVX2+FMA CPU BLIS GEMM 与运行时加载的 CUDA/ROCm/Metal/Vulkan/TPU-PJRT 后端 | 移植新硬件、调优 SIMD/GPU 驱动或排查设备发现问题 |
| **Layer 1** | `synop-compute` | 缓存块分配器、`DenseTensor`、零字节 `TypedTensor<S>`、`DeviceNumericStatus` 锁存器与融合 CPU/GPU 计算内核 | 实现或优化张量内核、FlashAttention 或 typestate 状态转换 |
| **Layer 1.5** | `synop-dist` | 运行时 `libnccl.so.2` 加载器、可插拔 `CollectiveBackend` SPI、DDP 与 FSDP ZeRO-3 | 配置多 GPU 集合通信或分片分布式训练 |
| **Layer 2** | `synop-tensor` | 独立矩阵数学、einsum、缩放/分组 BLAS、精确/迭代/随机线性代数（cuSOLVER + CPU）、稀疏 CSR/COO 与空间 kNN | 在不引入神经网络依赖的情况下执行数值线性代数或稀疏/空间算子 |
| **Layer 2** | `synop-graph` | 静态 SSA Graph IR、编译 Pass（DCE/CSE/融合）、静态内存规划器与 CUDA Graph 捕获/重放 | 编译静态执行图或降低内核启动开销 |
| **Layer 2** | `synop-io` | 零依赖 Safetensors v1 与 GGUF v3 检查点读写器 | 加载 HuggingFace `.safetensors` 或量化 `.gguf` 权重 |
| **Layer 3a** | `synop-autograd` | 反向模式 Tape/VJP 引擎、10 种融合优化器（`AdamW`、`Lion`、`Adafactor` 等）、`VerifiedGrads<'a>` 与 `GradScaler` | 编写自定义反向传播、优化器或混合精度训练循环 |
| **Layer 3a** | `synop-nn` | 核心层（`Linear`、`RmsNorm`、`Embedding`、`Conv`）、KV-cache、`LlamaForCausalLM`、MoE、SSM、DiT、DLM 与投机草稿器 | 构建模型架构或训练神经网络模块 |
| **Layer 3a** | `synop-vision` | `RoIAlign`、`GridSample`、NMS、GIoU、Swin 窗口、Mixup/CutMix 与 ConvNeXt/Swin/ViT/MBConv/FPN 骨干网络 | 计算机视觉预处理、检测或骨干模型 |
| **Layer 3a** | `synop-audio` | STFT、Mel、MFCC、Griffin-Lim、SincResample、SpecAugment 与 Conformer/RNN-T/RVQ/FSQ 语音模块 | 音频 DSP 前端或语音/声学建模 |
| **Layer 3a** | `synop-3d` | 3D Gaussian Splatting（EWA 投影 + 分块光栅化器）、Instant-NGP HashGrid NeRF 与 PointNet++ 层 | 神经渲染、点云或 3D 空间游戏引擎集成 |
| **Layer 3b** | `synop-inspect` | 零开销 `ActiveSessionRegistry`、`JacobianLens`、`GradientChecker`、`NormChecker`、`DiagnosticsSuite`、CKA 与量化 SQNR 取证 | 排查 NaN/梯度爆炸、校验 VJP/JVP 伴随或分析层级健康度 |
| **Layer 4** | `synop-model` | 冻结多网络拓扑、零拷贝 `WeightBank`、CoW `StateBank`、4 域 `PrecisionMap`、`AdapterBank` 与 `ModalityRouter` | 管理多适配器模型、LoRA 库或混合精度方案 |
| **Layer 5** | `synop-serve` | 纯推理引擎：连续批处理、分页 KV 池、前缀基数缓存、无状态 Philox 解码、投机解码 + 多 LoRA SGMV | 无训练开销地部署低延迟 LLM/多模态推理服务 |
| **Layer 6** | `synop-framework` | 轻量可组合训练与通用 RL 框架（`GRPO`、`Dr.GRPO`、`RLOO`、`PPO`、`DPO`、`SimPO`、`OPD`、扩散/流 RL、控制 RL） | 运行后训练 RLVR、蒸馏或控制 RL 循环 |
| **互操作轴** | `synop-translate` | Central Hub 规范 IR、`DialectVerifier`、`SourceRewriter`、权重/布局转换器、多目标代码生成器（PyTorch/HF/JAX/SynOP）与等价性校验器 | 将 PyTorch/HuggingFace/JAX 模型导入 SynOP 或跨框架导出 |
| **FFI 桥接** | `synop-ffi` | 纯 C99 ABI（`libsynop_ffi`）、1032B `dlclose` 安全 TLS `PanicFirewall`，面向 C++20/C#/Java/UE5/Unity/移动端原生目标 | 向 C99、C++20、C#、Java、Kotlin、Swift、UE5 或 Unity 暴露新 Rust API |
| **Node 桥接** | `synop-node` | 支撑 `@synop-rs/synop` 的纯 C Node-API v9（`napi-rs`）原生插件（`synop_node.node`） | 向 TypeScript 与 Node.js 暴露新 Rust API |
| **代码生成工具** | `synop-xtask` | 确定性 SSOT 代码生成器，向 `generated/` 输出 ABI 头文件与算子表 | 修改 `synop-opschema` 后重新生成或校验（`--check`）6 语言 Schema 产物 |
:::

---

## 2. 安装与构建步骤

:::steps
#### 1. 克隆工作区并启用 GPU 隔离

克隆仓库并进入工作区根目录。运行 CPU 单元测试、集成测试与代码生成检查时加上 `CUDA_VISIBLE_DEVICES=` 前缀，避免干扰活跃的 GPU 任务。

```bash
git clone https://github.com/synop-rs/SynOP.git
cd SynOP
```

#### 2. 选择宿主语言并构建

点击目标语言一次，该选择将与第 3 节的可运行程序同步。

:::tabs group=lang
@tab [rs] Rust
需要 Rust 1.75+（2021 edition），CPU 构建零外部 C 库依赖。

```bash
CUDA_VISIBLE_DEVICES= cargo test -p synop-compute --lib typed_tensor
CUDA_VISIBLE_DEVICES= cargo test -p synop-inspect
CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-translate
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

@tab [py] Python
使用 `uv` 创建隔离的 Python 3.10+（已测 3.11）环境，并通过 `maturin` 编译 PyO3 原生模块（`synop._core`）。

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python maturin pytest
CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv      # Editable PyO3 build into .venv
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/   # Full zero-dep Python suite
```

将 `torch` 与 `transformers` 放在独立环境中，用于实机 PyTorch/HuggingFace 数值等价性测试：

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=python /path/to/torch-env/bin/python -m pytest -v tests/python/test_translate.py
```

@tab [ts] TypeScript
`@synop-rs/synop`（Node-API v9）需要 Node.js 20.0+（原生 ESM、`node:test` 与 TC39 `using` / `Symbol.dispose`）。

```bash
(cd ts && npm install)
CUDA_VISIBLE_DEVICES= cargo build -p synop-node
# Stage target/debug/libsynop_node.{so,dylib,dll} -> ts/synop_node.node and sync _opschema_generated.ts
node ts/scripts/stage-native.mjs
# Release: cargo build -p synop-node --release && SYNOP_PROFILE=release node ts/scripts/stage-native.mjs
(cd ts && CUDA_VISIBLE_DEVICES= npm test)
```

一键构建与测试：`(cd ts && CUDA_VISIBLE_DEVICES= npm run build && npm test)`。

@tab [cpp] C++20
`cpp/include/synop/` 下的所有头文件均在标准 C++20 与严格 `-fno-exceptions -fno-rtti`（返回 `synop::Expected<T>`）模式下通过测试。

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
# Defaults SYNOP_FFI_LIB_DIR to target/debug; pass -DSYNOP_FFI_LIB_DIR=$PWD/target/release for release
CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build
CUDA_VISIBLE_DEVICES= cmake --build cpp/build -j
CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build --output-on-failure -V
```

外部 CMake 目标直接链接 `SynOP::synop`（导出 `cpp/include`、`generated/include`、`cxx_std_20` 与 `libsynop_ffi`）。

@tab [ue5] Unreal Engine 5
内置 UE 5.3+ 原生插件（`unreal/Plugins/SynOP/SynOP.uplugin`），支持 `Win64`、`Linux`、`Mac`、`Android` 与 `IOS`。

```bash
# Validates SynOP.uplugin, builds release synop-ffi, and stages headers + synop_abi.h + native lib
CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh   # Optional flags: --debug, --skip-rust
cp -r unreal/Plugins/SynOP /path/to/YourUEProject/Plugins/SynOP
```

在 `.uproject` 中启用 `"SynOP"`，在 `<YourGame>.Build.cs` 的 `PublicDependencyModuleNames` 中加入 `"SynOPRuntime"`，重新生成工程文件后直接 `#include "synop/synop.hpp"`（兼容 Unreal 默认的 `-fno-exceptions -fno-rtti`）。

@tab [cs] C# / Unity
`csharp/src/SynOP/SynOP.csproj` 同时面向 `netstandard2.1`（Unity Mono + IL2CPP）与 `net8.0`。

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln
CUDA_VISIBLE_DEVICES= ./scripts/pack_unity_upm.sh       # Optional flags: --debug, --skip-rust, --skip-dotnet
```

`pack_unity_upm.sh` 会校验 `unity/Packages/com.synop.runtime/Runtime/` 中无 `.asmdef` 冲突或空目录，再将 `SynOP.dll` 归档至 `Plugins/Managed/`、将 `libsynop_ffi.*` 归档至 `Plugins/<OS>/<Arch>/`。在 Unity 中通过 **Package Manager -> Add package from disk... -> `unity/Packages/com.synop.runtime/package.json`** 导入。

> **Unity IL2CPP AOT**：所有 P/Invoke 结构体（`FiniteF32`、`DeviceAddr`、`SynopNumericStatusInfoNative`、`SynopGrpoLossResultNative`）均严格 blittable 并与 C99 布局一致。热路径 API 接受 `ReadOnlySpan<float>` / `Span<float>`（支持 `stackalloc` 与 `NativeArray<T>`），实现每帧零 GC 更新。

@tab [java] Java 23 / KMP
`jvm/` 提供 `:synop-java`（JDK 23 Panama FFM——零 JNI 样板代码）、`:synop-jni`、`:synop-kmp` 与 `:synop-android`（设置 `ANDROID_HOME` 或 `ANDROID_SDK_ROOT` 时自动启用）。

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= GRADLE_OPTS="-Xmx2g -Dorg.gradle.daemon=false" gradle -p jvm check

# Android AAR (requires ANDROID_NDK_HOME, `cargo install cargo-ndk`, and Android rustup targets)
ANDROID_NDK_HOME=/path/to/ndk ./scripts/pack_android_aar.sh   # Flags: --arm64-only, --api 28, --debug

# iOS XCFramework (macOS + Xcode + aarch64-apple-ios / aarch64-apple-ios-sim targets)
./scripts/pack_ios_xcframework.sh   # Outputs ios/build/SynOPFFI.xcframework
```
:::

#### 3. 运行 CI 验证门禁

提交 PR 或发布版本前，按需执行对应的工作区门禁。

- [ ] **Rust 核心与安全**：`CUDA_VISIBLE_DEVICES= cargo test -p synop-dtype -p synop-hal -p synop-compute -p synop-autograd`
- [ ] **诊断与转译器**：`CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-inspect -p synop-translate`
- [ ] **SSOT 6 语言代码生成**：`CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check`
- [ ] **Python 测试套件**：`CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv && CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/`
- [ ] **TypeScript 测试套件**：`CUDA_VISIBLE_DEVICES= cargo build -p synop-node && node ts/scripts/stage-native.mjs && (cd ts && CUDA_VISIBLE_DEVICES= npm test)`
- [ ] **C99 与 C++20（`-fno-exceptions -fno-rtti`）**：`CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi && cmake -S cpp -B cpp/build && cmake --build cpp/build -j && ctest --test-dir cpp/build --output-on-failure`
- [ ] **C# / .NET**：`CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln`
- [ ] **Java 23 / KMP**：`CUDA_VISIBLE_DEVICES= gradle -p jvm check`
:::

---

## 3. 首个可运行程序

以下各标签页均提供经过仓库测试套件验证的端到端示例。

:::tabs group=lang
@tab [rs] Rust
编译期安全的因果注意力 Softmax（`Finite` + `MaskSafe` -> `MaskSafe` -> `Finite`）。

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

@tab [py] Python
原生 Rust RMSNorm + SiLU 激活 + 确定性 Philox 种子 Linear 投影。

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

@tab [ts] TypeScript
确定性 TC39 `using` RAII、原生 Rust 矩阵乘法与 `NormChecker` 诊断。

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

@tab [cpp] C++20
在 `-fno-exceptions -fno-rtti` 下无警告编译的零开销 `TypedTensor` 流水线。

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

@tab [cs] C# / Unity
兼容 Unity IL2CPP AOT 的零 GC `stackalloc` `Span<float>` 因果 Softmax。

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

@tab [java] Java 23 / KMP
基于 JDK 23 Panama FFM 的零 JNI 原生 `TypedTensor` 流水线，结合 try-with-resources 确定性释放句柄。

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
:::

---

## 4. 深度参考

:::details 环境依赖矩阵
| 目标平台 | 最低工具链要求 | 构建 / 测试命令 | 打包产物 |
| :--- | :--- | :--- | :--- |
| **Rust 核心** | Rust 1.75+（2021 edition） | `cargo test` | 工作区 Crate（`synop` + 21 个 Crate） |
| **Python** | Python 3.10+（已测 3.11） | `uv` + `maturin` + `pytest` | PyPI wheel（`synop`） |
| **TypeScript / JS** | Node.js 20.0+（ESM + TC39 `using`） | `cargo` + `node ./scripts/stage-native.mjs` + `npm test` | `@synop-rs/synop`（`synop_node.node` + `dist/`） |
| **C99 & C++20** | GCC 11+ / Clang 14+ / MSVC 2022，CMake 3.20+ | `cargo` + `cmake` + `ctest` | `libsynop_ffi.{so,dylib,dll,a}` + `cpp/include/synop/` |
| **Unreal Engine 5** | UE 5.3+（C++20） | `./scripts/pack_unreal_plugin.sh` | `unreal/Plugins/SynOP/` |
| **C# / .NET / Unity** | .NET 8 SDK（`netstandard2.1` + `net8.0`），Unity 2022.3+ | `dotnet test csharp/SynOP.sln` + `./scripts/pack_unity_upm.sh` | `SynOP.dll` 与 UPM `unity/Packages/com.synop.runtime/` |
| **Java / KMP / 移动端** | JDK 23（Panama FFM），Gradle 8.12+，Android NDK / Xcode | `gradle -p jvm check` + `pack_android_aar.sh` / `pack_ios_xcframework.sh` | Maven JAR、Android `jniLibs` AAR、iOS `SynOPFFI.xcframework` |
:::

:::details 工作区目录结构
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
:::

:::details 安装排查矩阵
| 现象 | 常见原因 | 解决方法 |
| :--- | :--- | :--- |
| 测试在繁忙服务器上误占 GPU 显存 | 未清空 `CUDA_VISIBLE_DEVICES` | 命令前加 `CUDA_VISIBLE_DEVICES=` 强制仅在 CPU 运行。 |
| `maturin develop` 找不到 Python 或误用系统 `pip` | 缺少 `--uv` 参数或虚拟环境不对 | 先用 `uv venv --python 3.11 .venv` 创建环境，再运行 `.venv/bin/maturin develop --uv`。 |
| `ts/npm test` 报 `Cannot find module '.../synop_node.node'` | 原生插件已编译但未归档 | 运行 `cargo build -p synop-node && node ts/scripts/stage-native.mjs`（Release 模式加 `SYNOP_PROFILE=release`）。 |
| C++/C#/Java 运行时无法加载 `libsynop_ffi.so` | 共享库未编译或不在动态库搜索路径中 | 运行 `cargo build -p synop-ffi`；CTest 以外的自定义二进制请设置 `LD_LIBRARY_PATH=$PWD/target/debug`（Linux）或 `DYLD_LIBRARY_PATH`（macOS）。 |
| `--release` 构建后 CMake 找不到 `synop_ffi` | `SYNOP_FFI_LIB_DIR` 默认指向 `target/debug` | 使用 `cmake -S cpp -B cpp/build -DSYNOP_FFI_LIB_DIR=$PWD/target/release` 重新配置。 |
| `gradle -p jvm check` 遇到 OOM、JDK 版本不符或 Panama 报错 | 当前 `JAVA_HOME` 低于 JDK 23 或守护进程堆内存不足 | 将 `JAVA_HOME` 指向 JDK 23，并运行 `GRADLE_OPTS="-Xmx2g -Dorg.gradle.daemon=false" gradle -p jvm check`。 |
| `synop-xtask -- codegen --check` 失败 | 修改了 `synop-opschema` 但未重新生成产物 | 运行 `cargo run -p synop-xtask -- codegen` 并提交 `generated/` 下的更新文件。 |
| `pack_android_aar.sh` 立即退出 | 缺少 `ANDROID_NDK_HOME` 或 `cargo-ndk` | 导出 `ANDROID_NDK_HOME=/path/to/ndk`，安装 `cargo install cargo-ndk`，并通过 `rustup target add` 添加 `aarch64-linux-android` / `x86_64-linux-android`。 |
:::

### 下一步

- [02 — 安全与数值完整性架构](02-safety-and-numeric-integrity.md) — 5 层编译期 NULL、NaN 与 Inf 消除机制。
- [03 — 核心计算栈：计算、神经网络与多模态领域](03-core-stack-compute-nn-domains.md) — HAL、FlashAttention、量化、自动微分、视觉、音频与 3D。
- [06 — 深度诊断套件](06-deep-diagnostics-suite.md) — Jacobian SVD、有限差分梯度检验与范数取证。
- [07 — SynOP Central Hub 转译器](07-synop-central-hub-transpiler.md) — PyTorch、HuggingFace 与 JAX 双向转译。
- [08 — 多语言互操作与游戏引擎](08-polyglot-interop-and-engines.md) — C99/C++20、UE5、C#/Unity IL2CPP、Java 23、KMP、Android 与 iOS。
