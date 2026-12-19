# 01 — Primeros pasos y matriz de compilación multilenguaje

Bienvenido a **SynOP**, un framework puro y nativo en Rust, multihardware (CPU, CUDA, ROCm, Metal, Vulkan, TPU/PJRT y OOT/NPU personalizados) para aprendizaje profundo, servicio de inferencia y aprendizaje por refuerzo universal.

Este manual te guía paso a paso por la organización del workspace, cómo instalar y compilar SynOP en cada lenguaje y motor de videojuegos soportado, cómo escribir y ejecutar tu primer programa de extremo a extremo en seis lenguajes, y cómo resolver los problemas de entorno más habituales.

> **Convención de aislamiento de GPU**: Cada prueba unitaria en CPU, prueba de integración y comprobación de generación de código en esta guía puede ejecutarse de forma segura en una estación de trabajo con cargas de GPU activas anteponiendo `CUDA_VISIBLE_DEVICES=` a los comandos.

---

## 1. Para quién es esta guía y cómo está estructurado SynOP

Tanto si eres un **ingeniero de sistemas** que escribe kernels en Rust o C++20 sin asignaciones, un **investigador de ML** que itera en Python con interoperabilidad con PyTorch/HuggingFace, un **ingeniero full-stack de TypeScript** que ejecuta diagnósticos en Node.js, o un **desarrollador de videojuegos/móvil** que despliega inferencia dentro de Unreal Engine 5, Unity, Android o iOS, siempre interactúas con exactamente el mismo motor de ejecución en Rust.

SynOP impone tres reglas estructurales en todo el repositorio:
1. **Cero dependencias externas en tiempo de ejecución en la pila central**: Todo, desde la cuantización FP8/GGUF y BLIS GEMM hasta autograd, capas neuronales, servicio, diagnósticos y el transpilador entre frameworks, vive dentro de 22 crates modulares del workspace.
2. **Generación de código ABI con Fuente Única de Verdad (SSOT)**: `synop-opschema` define los 63 operadores centrales canónicos y las constantes de esquema; `synop-xtask` genera de manera determinista cabeceras y bindings sincronizados para **6 lenguajes** (`generated/{include,python,ts,csharp,java,kotlin}`).
3. **Seguridad en tiempo de compilación ante todo**: La finitud numérica, la exclusión física de NULL y los cortafuegos de pánico FFI son invariantes compartidos en todos los bindings de lenguaje (consulta [02 — Seguridad e integridad numérica](02-safety-and-numeric-integrity.md)).

### Los 22 crates del workspace de un vistazo

| Capa | Crate | Qué hace | Cuándo lo modificas o utilizas |
| :--- | :--- | :--- | :--- |
| **Fachada raíz** | `synop` (`.`) | Fachada unificada en Rust que reexporta todas las capas más la extensión opcional PyO3 para Python (`src/python/`) | Al importar SynOP en aplicaciones Rust o compilar el wheel de Python mediante `maturin` |
| **Base** | `synop-dtype` | Formatos `#![no_std]`, SoftFloat, FP8 (9 tipos), BitPacked1, 17 esquemas de cuantización, escalares de dominio (`FiniteF32`..`LogProbF32`) y `PhiloxRng` | Al añadir códecs de cuantización, tipos de datos (dtypes), escalares de dominio o lógica de RNG determinista |
| **Base** | `synop-opschema` | `OpDescriptor` de 64B `#![no_std]`, 63 esquemas de operadores centrales, inferencia simbólica de formas y 14 especificaciones de operadores de dominio | Al añadir o modificar firmas de operadores canónicos antes de ejecutar `synop-xtask` |
| **Capa 0 (HAL)** | `synop-hal` | Cargador dinámico de controladores PAL del SO (`dlopen`), `DeviceAddr`/`DeviceBacking`, BLIS GEMM en CPU AVX2+FMA y backends cargados en tiempo de ejecución para CUDA/ROCm/Metal/Vulkan/TPU-PJRT | Al portar a nuevo hardware, ajustar controladores SIMD/GPU o depurar el descubrimiento de dispositivos |
| **Capa 1** | `synop-compute` | Asignador de bloques con caché, `DenseTensor`, `TypedTensor<S>` de cero bytes, latch `DeviceNumericStatus` y kernels fusionados de CPU/GPU | Al implementar u optimizar kernels de tensores, FlashAttention o transiciones de estado de tipos (typestate) |
| **Capa 1.5** | `synop-dist` | Cargador en tiempo de ejecución de `libnccl.so.2`, SPI conectable `CollectiveBackend`, DDP y FSDP ZeRO-3 | Al configurar operaciones colectivas multi-GPU o entrenamiento distribuido fragmentado |
| **Capa 2** | `synop-tensor` | Matemática matricial independiente, einsum, BLAS escalado/agrupado, álgebra lineal exacta/iterativa/aleatorizada (cuSOLVER + CPU), dispersos CSR/COO y kNN espacial | Al ejecutar álgebra lineal numérica u operaciones dispersas/espaciales sin dependencias de redes neuronales |
| **Capa 2** | `synop-graph` | IR de grafo SSA estático, pases de compilación (DCE/CSE/fusión), planificador de memoria estático y captura/reproducción de CUDA Graph | Al compilar grafos de ejecución estáticos o reducir la sobrecarga de lanzamiento de kernels |
| **Capa 2** | `synop-io` | Lectores/escritores sin dependencias para checkpoints Safetensors v1 y GGUF v3 | Al cargar pesos `.safetensors` de HuggingFace o `.gguf` cuantizados |
| **Capa 3a** | `synop-autograd` | Motor Tape/VJP en modo inverso, 10 optimizadores fusionados (`AdamW`, `Lion`, `Adafactor`, etc.), `VerifiedGrads<'a>` y `GradScaler` | Al escribir pases backward personalizados, optimizadores o bucles de entrenamiento en precisión mixta |
| **Capa 3a** | `synop-nn` | Capas centrales (`Linear`, `RmsNorm`, `Embedding`, `Conv`), KV-cache, `LlamaForCausalLM`, MoE, SSM, DiT, DLM y modelos borrador (drafters) especulativos | Al construir arquitecturas de modelos o entrenar módulos de redes neuronales |
| **Capa 3a** | `synop-vision` | `RoIAlign`, `GridSample`, NMS, GIoU, ventanas Swin, Mixup/CutMix y backbones ConvNeXt/Swin/ViT/MBConv/FPN | Para preprocesamiento de visión por computador, detección o modelos backbone |
| **Capa 3a** | `synop-audio` | STFT, Mel, MFCC, Griffin-Lim, SincResample, SpecAugment y módulos de voz Conformer/RNN-T/RVQ/FSQ | Para frontends DSP de audio o modelado acústico y del habla |
| **Capa 3a** | `synop-3d` | 3D Gaussian Splatting (proyección EWA + rasterizador por mosaicos), Instant-NGP HashGrid NeRF y capas PointNet++ | Para renderizado neuronal, nubes de puntos o integración espacial 3D en motores de videojuegos |
| **Capa 3b** | `synop-inspect` | `ActiveSessionRegistry` sin sobrecarga, `JacobianLens`, `GradientChecker`, `NormChecker`, `DiagnosticsSuite`, CKA y análisis forense SQNR de cuantización | Al depurar NaN o gradientes explosivos, comprobar adjuntos VJP/JVP o perfilar la salud por capa |
| **Capa 4** | `synop-model` | Topología multirred congelada, `WeightBank` sin copias, `StateBank` CoW, `PrecisionMap` de 4 dominios, `AdapterBank` y `ModalityRouter` | Al gestionar modelos con múltiples adaptadores, bancos LoRA o planes de precisión mixta |
| **Capa 5** | `synop-serve` | Motor de inferencia puro: continuous batching, pool KV paginado, prefix radix cache, decodificación sin estado Philox, especulativa + multi-LoRA SGMV | Al desplegar servicio LLM/multimodal de baja latencia sin sobrecarga de entrenamiento |
| **Capa 6** | `synop-framework` | Framework componible ligero de entrenamiento y RL universal (`GRPO`, `Dr.GRPO`, `RLOO`, `PPO`, `DPO`, `SimPO`, `OPD`, RL de difusión/flujo, RL de control) | Al ejecutar bucles de postentrenamiento RLVR, destilación o RL de control |
| **Eje Interop** | `synop-translate` | IR canónico de hub central, `DialectVerifier`, `SourceRewriter`, traductor de pesos/disposición, emisores multidestino (PyTorch/HF/JAX/SynOP) y oráculo de equivalencia | Al importar modelos de PyTorch/HuggingFace/JAX a SynOP o exportar entre frameworks |
| **Puente FFI** | `synop-ffi` | ABI C99 pura (`libsynop_ffi`), `PanicFirewall` TLS de 1032B seguro ante `dlclose` y destino nativo para C++20/C#/Java/UE5/Unity/móvil | Al exponer nuevas APIs de Rust a C99, C++20, C#, Java, Kotlin, Swift, UE5 o Unity |
| **Puente Node** | `synop-node` | Complemento nativo puro en C Node-API v9 (`napi-rs`) (`synop_node.node`) que respalda `@synop-rs/synop` | Al exponer nuevas APIs de Rust a TypeScript y Node.js |
| **Herramienta Codegen** | `synop-xtask` | Generador determinista de código SSOT que emite cabeceras ABI y tablas de operadores en `generated/` | Al regenerar o verificar (`--check`) los artefactos de esquema en 6 lenguajes tras editar `synop-opschema` |

---

## 2. Matriz de requisitos previos

| Destino | Cadena de herramientas mínima | Comando de compilación / prueba | Artefacto empaquetado |
| :--- | :--- | :--- | :--- |
| **Núcleo Rust** | Rust 1.75+ (edición 2021) | `cargo test` | Crates del workspace (`synop` + 21 crates) |
| **Python** | Python 3.10+ (probado en 3.11) | `uv` + `maturin` + `pytest` | Wheel PyPI (`synop`) |
| **TypeScript / JS** | Node.js 20.0+ (ESM + TC39 `using`) | `cargo` + `node ./scripts/stage-native.mjs` + `npm test` | `@synop-rs/synop` (`synop_node.node` + `dist/`) |
| **C99 y C++20** | GCC 11+ / Clang 14+ / MSVC 2022, CMake 3.20+ | `cargo` + `cmake` + `ctest` | `libsynop_ffi.{so,dylib,dll,a}` + `cpp/include/synop/` |
| **Unreal Engine 5** | UE 5.3+ (C++20) | `./scripts/pack_unreal_plugin.sh` | `unreal/Plugins/SynOP/` |
| **C# / .NET / Unity** | .NET 8 SDK (`netstandard2.1` + `net8.0`), Unity 2022.3+ | `dotnet test csharp/SynOP.sln` + `./scripts/pack_unity_upm.sh` | `SynOP.dll` y UPM `unity/Packages/com.synop.runtime/` |
| **Java / KMP / Móvil** | JDK 23 (Panama FFM), Gradle 8.12+, Android NDK / Xcode | `gradle -p jvm check` + `pack_android_aar.sh` / `pack_ios_xcframework.sh` | JARs de Maven, AAR `jniLibs` de Android, `SynOPFFI.xcframework` de iOS |

---

## 3. Instalación paso a paso y configuración del entorno

Primero clona el repositorio y entra en la raíz del workspace:

```bash
git clone https://github.com/synop-rs/SynOP.git
cd SynOP
```

### 3.1 Núcleo Rust (los 22 crates del workspace)

Asegúrate de que `rustc --version` indique `1.75.0` o superior (`rustup update stable`). No se requieren librerías C del sistema para compilaciones en CPU:

```bash
# Verify TypedTensor typestate safety, Deep Diagnostics Suite, Transpiler, and SSOT codegen
CUDA_VISIBLE_DEVICES= cargo test -p synop-compute --lib typed_tensor
CUDA_VISIBLE_DEVICES= cargo test -p synop-inspect
CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-translate
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

### 3.2 Python (`uv` + `maturin` + entorno opcional de equivalencia PyTorch/HF)

SynOP utiliza `uv` para entornos Python rápidos y reproducibles, y `maturin` para compilar el módulo nativo PyO3 (`synop._core`):

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python maturin pytest
CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv      # Editable PyO3 build into .venv
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/   # Full zero-dep Python suite
```

**Equivalencia numérica en vivo opcional con PyTorch + HuggingFace**: Mantén `torch` y `transformers` en un entorno separado para que `.venv` conserve cero dependencias, y luego ejecuta:

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=python /path/to/torch-env/bin/python -m pytest -v tests/python/test_translate.py
```

### 3.3 TypeScript / Node.js (`@synop-rs/synop`, Node-API v9)

Comprueba que `node --version` sea `>=20.0.0` (requerido por `ts/package.json` para ESM nativo, `node:test` y TC39 `using` / `Symbol.dispose`):

```bash
(cd ts && npm install)
CUDA_VISIBLE_DEVICES= cargo build -p synop-node
# Stage target/debug/libsynop_node.{so,dylib,dll} -> ts/synop_node.node and sync _opschema_generated.ts
node ts/scripts/stage-native.mjs
# (Release: cargo build -p synop-node --release && SYNOP_PROFILE=release node ts/scripts/stage-native.mjs)
(cd ts && CUDA_VISIBLE_DEVICES= npm test)
```

También puedes ejecutar `(cd ts && CUDA_VISIBLE_DEVICES= npm run build && npm test)` en un solo paso.

### 3.4 C99 y C++20 (`libsynop_ffi`, `-fno-exceptions -fno-rtti`)

Todas las cabeceras C++20 en `cpp/include/synop/` se prueban bajo **ambos** modos: C++20 estándar y el modo estricto `-fno-exceptions -fno-rtti` (devolviendo `synop::Expected<T>` en lugar de lanzar excepciones):

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
# Defaults SYNOP_FFI_LIB_DIR to target/debug; pass -DSYNOP_FFI_LIB_DIR=$PWD/target/release for release
CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build
CUDA_VISIBLE_DEVICES= cmake --build cpp/build -j
CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build --output-on-failure -V
```

En tu propio proyecto CMake, enlaza contra `SynOP::synop` (exporta `cpp/include`, `generated/include`, `cxx_std_20` y `libsynop_ffi`).

### 3.5 Plugin nativo de Unreal Engine 5.3+

SynOP incluye un descriptor de plugin para UE5 (`unreal/Plugins/SynOP/SynOP.uplugin`, UE `5.3.0+`, compatible con `Win64`, `Linux`, `Mac`, `Android` e `IOS`):

```bash
# Validates SynOP.uplugin, builds release synop-ffi, and stages headers + synop_abi.h + native lib
CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh   # Optional flags: --debug, --skip-rust
cp -r unreal/Plugins/SynOP /path/to/YourUEProject/Plugins/SynOP
```

Luego habilita `"SynOP"` en tu `.uproject`, añade `"SynOPRuntime"` a `PublicDependencyModuleNames` en `<YourGame>.Build.cs`, regenera los archivos del proyecto e incluye `#include "synop/synop.hpp"` (compila limpiamente con los valores predeterminados `-fno-exceptions -fno-rtti` de Unreal).

### 3.6 C# / .NET / Unity (`netstandard2.1` + `net8.0` + UPM + IL2CPP)

`csharp/src/SynOP/SynOP.csproj` tiene compilación multidestino para `netstandard2.1` (Unity Mono + IL2CPP) y `net8.0` (.NET de escritorio/servidor):

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln
CUDA_VISIBLE_DEVICES= ./scripts/pack_unity_upm.sh       # Optional flags: --debug, --skip-rust, --skip-dotnet
```

`pack_unity_upm.sh` verifica que no haya colisiones de `.asmdef` en el mismo directorio ni carpetas `.asmdef` vacías en `unity/Packages/com.synop.runtime/Runtime/`, y luego copia `SynOP.dll` en `Plugins/Managed/` y `libsynop_ffi.*` en `Plugins/<OS>/<Arch>/`. Impórtalo en Unity 2022.3+ mediante **Package Manager → Add package from disk... → `unity/Packages/com.synop.runtime/package.json`**.

> **Notas sobre Unity IL2CPP AOT**: Todas las estructuras P/Invoke (`FiniteF32`, `DeviceAddr`, `SynopNumericStatusInfoNative`, `SynopGrpoLossResultNative`) son estrictamente blittable con aserciones de disposición que coinciden con C99. Las APIs de ruta crítica aceptan `ReadOnlySpan<float>` / `Span<float>` (`stackalloc` y `NativeArray<T>`) para actualizaciones por fotograma con **cero asignaciones en el GC** bajo IL2CPP.

### 3.7 Java 23 (Panama FFM) / Kotlin Multiplatform / Android AAR / iOS XCFramework

`jvm/` contiene `:synop-java` (JDK 23 Panama FFM, sin código repetitivo JNI), `:synop-jni` (Android/JVM heredado), `:synop-kmp` (Kotlin Multiplatform) y `:synop-android` (habilitado automáticamente cuando se define `ANDROID_HOME` o `ANDROID_SDK_ROOT`):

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

## 4. Primeros programas completos (recorrido línea por línea)

Cada ejemplo siguiente construye un pipeline real de SynOP de extremo a extremo utilizando APIs verificadas de las suites de pruebas del repositorio.

### 4.1 Rust — Softmax de atención causal seguro en tiempo de compilación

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

### 4.2 Python — RMSNorm nativo + SiLU + proyección lineal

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

### 4.3 TypeScript — RAII determinista (`using`) + MatMul + diagnósticos de norma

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

### 4.4 C++20 (`-fno-exceptions -fno-rtti`) — Pipeline `TypedTensor` sin sobrecarga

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

### 4.5 C# / .NET — Softmax causal con `Span` y cero asignaciones en el GC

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

### 4.6 Java 23 (Panama FFM) — Pipeline nativo `TypedTensor` sin JNI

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

## 5. Recorrido por el directorio del workspace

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

## 6. Lista de verificación de CI

Ejecuta estos comandos desde la raíz del workspace antes de abrir un pull request o publicar una nueva versión:

- [ ] **Núcleo Rust y seguridad**: `CUDA_VISIBLE_DEVICES= cargo test -p synop-dtype -p synop-hal -p synop-compute -p synop-autograd`
- [ ] **Diagnósticos y transpilador**: `CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-inspect -p synop-translate`
- [ ] **Generación de código SSOT en 6 lenguajes**: `CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check`
- [ ] **Suite de Python**: `CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv && CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/`
- [ ] **Suite de TypeScript**: `CUDA_VISIBLE_DEVICES= cargo build -p synop-node && node ts/scripts/stage-native.mjs && (cd ts && CUDA_VISIBLE_DEVICES= npm test)`
- [ ] **C99 y C++20 (`-fno-exceptions -fno-rtti`)**: `CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi && cmake -S cpp -B cpp/build && cmake --build cpp/build -j && ctest --test-dir cpp/build --output-on-failure`
- [ ] **C# / .NET**: `CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln`
- [ ] **Java 23 / KMP**: `CUDA_VISIBLE_DEVICES= gradle -p jvm check`

---

## 7. Solución de problemas comunes de configuración

| Síntoma | Causa probable | Solución |
| :--- | :--- | :--- |
| Las pruebas asignan accidentalmente memoria de GPU en un servidor ocupado | No se limpió `CUDA_VISIBLE_DEVICES` | Antepón `CUDA_VISIBLE_DEVICES=` a los comandos para forzar ejecución exclusiva en CPU. |
| `maturin develop` no encuentra Python o usa el `pip` del sistema | Falta el indicador `--uv` o entorno virtual incorrecto | Ejecuta `.venv/bin/maturin develop --uv` tras crear `.venv` con `uv venv --python 3.11 .venv`. |
| `ts/npm test` falla con `Cannot find module '.../synop_node.node'` | El complemento nativo se compiló pero no se preparó (staged) | Ejecuta `cargo build -p synop-node && node ts/scripts/stage-native.mjs` (usa `SYNOP_PROFILE=release` para compilaciones release). |
| C++/C#/Java no pueden cargar `libsynop_ffi.so` en tiempo de ejecución | La librería compartida no está compilada o no está en la ruta del cargador | Ejecuta `cargo build -p synop-ffi`; para binarios personalizados fuera de CTest, configura `LD_LIBRARY_PATH=$PWD/target/debug` (Linux) o `DYLD_LIBRARY_PATH` (macOS). |
| CMake no encuentra `synop_ffi` tras compilar con `--release` | `SYNOP_FFI_LIB_DIR` apunta por defecto a `target/debug` | Reconfigura con `cmake -S cpp -B cpp/build -DSYNOP_FFI_LIB_DIR=$PWD/target/release`. |
| `gradle -p jvm check` sufre OOM, JDK incorrecto o error de Panama | Hay un JDK < 23 activo o el heap del demonio es insuficiente | Apunta `JAVA_HOME` a JDK 23 y ejecuta `GRADLE_OPTS="-Xmx2g -Dorg.gradle.daemon=false" gradle -p jvm check`. |
| `synop-xtask -- codegen --check` falla | Se modificó `synop-opschema` sin regenerar artefactos | Ejecuta `cargo run -p synop-xtask -- codegen` y haz commit de los archivos actualizados bajo `generated/`. |
| `pack_android_aar.sh` termina inmediatamente | Falta `ANDROID_NDK_HOME` o `cargo-ndk` | Exporta `ANDROID_NDK_HOME=/path/to/ndk`, instala `cargo install cargo-ndk` y añade `aarch64-linux-android` / `x86_64-linux-android` con `rustup target add`. |

---

## 8. Próximos pasos

- **Comprende las garantías de seguridad en tiempo de compilación de 5 capas de SynOP**: [02 — Seguridad e integridad numérica](02-safety-and-numeric-integrity.md)
- **Explora las pilas de Compute, NN, Visión, Audio y 3D**: [03 — Pila central: HAL, cómputo, NN y dominios](03-core-stack-compute-nn-domains.md)
- **Inspecciona jacobianos, gradientes por diferencias finitas y salud de normas**: [06 — Suite de diagnóstico profundo](06-deep-diagnostics-suite.md)
- **Traduce modelos de PyTorch / HuggingFace / JAX a través de SynOP**: [07 — Transpilador central SynOP](07-synop-central-hub-transpiler.md)
- **Profundiza en C++/C#/Unity/UE5/Java/FFI móvil**: [08 — Interoperabilidad políglota y motores de videojuegos](08-polyglot-interop-and-engines.md)
