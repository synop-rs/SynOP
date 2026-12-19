# 01 — 快速开始与多语言构建矩阵

本指南涵盖 **SynOP** 所支持的全部语言与引擎的环境前置条件、构建命令、验证测试套件及最小可运行示例。

> **GPU 隔离约定**：所有 CPU 单元测试和集成测试均可通过在命令前加上 `CUDA_VISIBLE_DEVICES=` 安全执行，避免触碰本地 GPU。

---

## 1. 前置条件矩阵

| 目标平台 | 最低工具链要求 | 构建 / 测试工具 | 打包产物 |
| :--- | :--- | :--- | :--- |
| **Rust Core** | Rust 1.75+（2021 edition） | `cargo` | `crates.io`（`synop`，22 个工作区 crate） |
| **Python** | Python 3.10+（已测 3.11） | `uv` + `maturin` + `pytest` | PyPI wheel（`synop-rs`） |
| **TypeScript / JS** | Node.js 18+（已测 20.20） | `npm` + `napi-rs` | `@synop-rs/synop`（`.node` 原生插件） |
| **C99 & C++20** | GCC 11+ / Clang 14+ / MSVC 2022，CMake 3.20+ | `cargo` + `cmake` + `ctest` | `libsynop_ffi.{so,dylib,dll,a}` + `cpp/include/synop/` |
| **Unreal Engine 5** | UE 5.3+（C++20） | `./scripts/pack_unreal_plugin.sh` | `unreal/Plugins/SynOP/` |
| **C# / .NET / Unity** | .NET 8 SDK（`netstandard2.1` + `net8.0`），Unity 2021.3+ | `dotnet test` + `./scripts/pack_unity_upm.sh` | NuGet `SynOP.NET` 与 UPM `com.synop.runtime` |
| **Java / Kotlin / Mobile** | JDK 23（Panama FFM），Gradle 8.12+，Android NDK / Xcode | `gradle -p jvm check` + `pack_android_aar.sh` / `pack_ios_xcframework.sh` | Maven JAR、Android AAR、iOS `SynOPFFI.xcframework` |

---

## 2. 按语言构建与验证

### Rust（全部 22 个工作区 Crate）

```bash
# Verify core typestate and numeric safety
CUDA_VISIBLE_DEVICES= cargo test -p synop-compute --lib typed_tensor

# Verify Deep Diagnostics Suite (JacobianLens, GradientChecker, NormChecker, DiagnosticsSuite)
CUDA_VISIBLE_DEVICES= cargo test -p synop-inspect

# Verify SynOP Central Hub Transpiler & Source Rewriter Registry
CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-translate

# Verify SSOT 6-language OpSchema codegen is up to date
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

### Python（`PyO3` + `maturin`）

```bash
# Editable native extension build (uv-managed venv recommended)
CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv

# Full zero-dependency Python test suite (102 core tests)
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/

# Optional: run live PyTorch + HuggingFace numerical equivalence tests in an env with torch & transformers
CUDA_VISIBLE_DEVICES= PYTHONPATH=python /path/to/torch-env/bin/python -m pytest -v tests/python/test_translate.py
```

最小 Python 快速上手示例：

```python
import synop
import synop.nn as snn
import synop.compute as sc

x = synop.Tensor.from_list([1.0, -0.5, 0.25, 2.0, 0.1, -1.2, 0.8, 0.3], [2, 4])
norm = snn.RmsNorm(4, eps=1e-6)
proj = snn.Linear(4, 2, bias=True)

h = sc.activation(norm(x), "silu")
out = proj(h)
print(out.shape, out.tolist())
```

### TypeScript（`@synop-rs/synop`，Node-API v9）

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-node
cd ts && CUDA_VISIBLE_DEVICES= npm test
```

最小 TypeScript 快速上手示例：

```ts
import { Tensor, inspect } from "@synop-rs/synop";

using x = Tensor.fromF32([1.0, 2.0, 3.0, 4.0], [2, 2]);
const checker = new inspect.NormChecker();
const stats = checker.computeTensorNorms([1.0, 2.0, 3.0, 4.0], 2, 2);
console.log({ l2: stats.l2, spectralNorm: stats.spectralNorm });
```

### C99 & C++20（`libsynop_ffi`，`-fno-exceptions -fno-rtti`）

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build
CUDA_VISIBLE_DEVICES= cmake --build cpp/build -j
CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build --output-on-failure -V
```

最小 C++20 快速上手示例（零异常、零 RTTI、编译期 `TypedTensor` 类型状态检查）：

```cpp
#include "synop/synop.hpp"

int main() {
    const int64_t dims[2] = {2, 2};
    const float scores[4] = {1.0f, 2.0f, 0.5f, 1.5f};

    auto fin  = synop::TypedTensor<synop::FiniteState>::from_f32_finite(scores, dims);
    auto mask = synop::TypedTensor<synop::MaskSafeState>::causal_mask_f32(2);
    if (!fin || !mask) return 1;

    auto masked = fin.value().apply_additive_mask(mask.value());
    auto probs  = masked.value().softmax_mask_safe(); // returns TypedTensor<FiniteState>
    return probs.has_value() ? 0 : 1;
}
```

### C# / .NET / Unity（`netstandard2.1` + `.NET 8.0` + UPM）

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln
# Stage managed DLL + native library into unity/Packages/com.synop.runtime/Plugins/
./scripts/pack_unity_upm.sh
```

### Java 23（Panama FFM）/ Kotlin Multiplatform / Android JNI / iOS

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= gradle -p jvm check

# Mobile packaging (requires Android NDK or macOS Xcode respectively)
./scripts/pack_android_aar.sh
./scripts/pack_ios_xcframework.sh
```

### Unreal Engine 5.3+ 原生插件

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
./scripts/pack_unreal_plugin.sh
# Copy unreal/Plugins/SynOP/ into <YourUEProject>/Plugins/SynOP/
```

---

## 3. 仓库目录结构概览

```text
SynOP/
├── Cargo.toml                 # 22-crate workspace manifest
├── src/                       # Root `synop` facade + PyO3 native extension (`src/python/`)
├── crates/                    # 21 modular crates (Foundation, L0–L6, Translate, FFI, Node)
├── python/synop/              # Pythonic wrapper package (incl. `synop.translate`, `synop.inspect`)
├── ts/                        # TypeScript package (`@synop-rs/synop`, Node-API v9)
├── cpp/                       # Pure C99 headers + C++20 RAII headers + CTest suite
├── csharp/                    # SynOP.NET (`netstandard2.1` + `net8.0`) + xUnit tests
├── unity/Packages/com.synop.runtime/  # Unity UPM package (Mono + IL2CPP AOT)
├── unreal/Plugins/SynOP/      # Unreal Engine 5.3+ native plugin
├── jvm/                       # `synop-java` (Panama FFM), `synop-jni`, `synop-android` (AAR), `synop-kmp`
├── ios/                       # Swift / Kotlin/Native iOS `cinterop` bindings
├── generated/                 # SSOT 6-language schema artifacts emitted by `synop-xtask`
├── scripts/                   # UPM / UE5 / Android AAR / iOS XCFramework packaging scripts
├── tests/python/              # Python pytest suite (102 core + live PyTorch/HF/SynOP equivalence)
└── docs/                      # Developer guides (`docs/guides/`) + UML architecture (`docs/architecture/`)
```

---

## 4. 下一步阅读

- 了解 SynOP 如何在编译期根除 NULL、NaN 与 Inf 缺陷：[02 — 安全性与数值完整性架构](02-safety-and-numeric-integrity.md)
- 通过 SynOP 转换 PyTorch / HuggingFace / JAX 模型：[07 — SynOP 中心枢纽转译器与精准源码重写器](07-synop-central-hub-transpiler.md)
- 检查雅可比矩阵、有限差分梯度与范数健康度：[06 — 深度诊断套件](06-deep-diagnostics-suite.md)
