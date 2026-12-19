# 01 — Primeros pasos y matriz de compilación multilenguaje

Esta guía cubre los requisitos previos del entorno, los comandos de compilación, las suites de verificación y ejemplos mínimos funcionales en todos los lenguajes y motores compatibles con **SynOP**.

> **Convención de aislamiento de GPU**: Todas las pruebas unitarias y de integración en CPU pueden ejecutarse de forma segura sin tocar las GPU locales anteponiendo `CUDA_VISIBLE_DEVICES=` a los comandos.

---

## 1. Matriz de requisitos previos

| Objetivo | Cadena de herramientas mínima | Herramienta de compilación / pruebas | Artefacto de empaquetado |
| :--- | :--- | :--- | :--- |
| **Núcleo Rust** | Rust 1.75+ (edición 2021) | `cargo` | `crates.io` (`synop`, 22 crates del workspace) |
| **Python** | Python 3.10+ (probado en 3.11) | `uv` + `maturin` + `pytest` | Wheel de PyPI (`synop-rs`) |
| **TypeScript / JS** | Node.js 18+ (probado en 20.20) | `npm` + `napi-rs` | `@synop-rs/synop` (complemento `.node`) |
| **C99 y C++20** | GCC 11+ / Clang 14+ / MSVC 2022, CMake 3.20+ | `cargo` + `cmake` + `ctest` | `libsynop_ffi.{so,dylib,dll,a}` + `cpp/include/synop/` |
| **Unreal Engine 5** | UE 5.3+ (C++20) | `./scripts/pack_unreal_plugin.sh` | `unreal/Plugins/SynOP/` |
| **C# / .NET / Unity** | SDK de .NET 8 (`netstandard2.1` + `net8.0`), Unity 2021.3+ | `dotnet test` + `./scripts/pack_unity_upm.sh` | NuGet `SynOP.NET` y UPM `com.synop.runtime` |
| **Java / Kotlin / Móvil** | JDK 23 (Panama FFM), Gradle 8.12+, Android NDK / Xcode | `gradle -p jvm check` + `pack_android_aar.sh` / `pack_ios_xcframework.sh` | Maven JAR, Android AAR, iOS `SynOPFFI.xcframework` |

---

## 2. Compilación y verificación por lenguaje

### Rust (los 22 crates del workspace)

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

### Python (`PyO3` + `maturin`)

```bash
# Editable native extension build (uv-managed venv recommended)
CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv

# Full zero-dependency Python test suite (102 core tests)
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/

# Optional: run live PyTorch + HuggingFace numerical equivalence tests in an env with torch & transformers
CUDA_VISIBLE_DEVICES= PYTHONPATH=python /path/to/torch-env/bin/python -m pytest -v tests/python/test_translate.py
```

Inicio rápido mínimo en Python:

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

### TypeScript (`@synop-rs/synop`, Node-API v9)

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-node
cd ts && CUDA_VISIBLE_DEVICES= npm test
```

Inicio rápido mínimo en TypeScript:

```ts
import { Tensor, inspect } from "@synop-rs/synop";

using x = Tensor.fromF32([1.0, 2.0, 3.0, 4.0], [2, 2]);
const checker = new inspect.NormChecker();
const stats = checker.computeTensorNorms([1.0, 2.0, 3.0, 4.0], 2, 2);
console.log({ l2: stats.l2, spectralNorm: stats.spectralNorm });
```

### C99 y C++20 (`libsynop_ffi`, `-fno-exceptions -fno-rtti`)

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build
CUDA_VISIBLE_DEVICES= cmake --build cpp/build -j
CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build --output-on-failure -V
```

Inicio rápido mínimo en C++20 (cero excepciones, cero RTTI y typestate `TypedTensor` en tiempo de compilación):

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

### C# / .NET / Unity (`netstandard2.1` + `.NET 8.0` + UPM)

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln
# Stage managed DLL + native library into unity/Packages/com.synop.runtime/Plugins/
./scripts/pack_unity_upm.sh
```

### Java 23 (Panama FFM) / Kotlin Multiplatform / Android JNI / iOS

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= gradle -p jvm check

# Mobile packaging (requires Android NDK or macOS Xcode respectively)
./scripts/pack_android_aar.sh
./scripts/pack_ios_xcframework.sh
```

### Plugin nativo para Unreal Engine 5.3+

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
./scripts/pack_unreal_plugin.sh
# Copy unreal/Plugins/SynOP/ into <YourUEProject>/Plugins/SynOP/
```

---

## 3. Estructura general del repositorio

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

## 4. Próximos pasos

- Comprende cómo SynOP elimina los errores de NULL, NaN e Inf en tiempo de compilación: [02 — Seguridad e integridad numérica](02-safety-and-numeric-integrity.md)
- Traduce modelos de PyTorch / HuggingFace / JAX a través de SynOP: [07 — Transpilador central SynOP y reescritor de código fuente](07-synop-central-hub-transpiler.md)
- Inspecciona jacobianos, gradientes por diferencias finitas y salud de normas: [06 — Suite de diagnóstico profundo](06-deep-diagnostics-suite.md)
