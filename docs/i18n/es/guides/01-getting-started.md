# 01 — Primeros pasos y matriz de compilación multilenguaje

:::tldr
- **Objetivo** | Compilar, verificar y ejecutar SynOP en Rust, Python, TypeScript, C99/C++20, UE5, C#/Unity y Java 23/KMP/Móvil.
- **Orden** | Arquitectura y pipeline SSOT -> Clonación y compilación por lenguaje -> Primer programa ejecutable -> Tablas de referencia.
- **Garantía** | Un único motor en Rust puro de 22 crates, 63 operadores centrales SSOT generados para 6 lenguajes y seguridad numérica compartida en tiempo de compilación.
:::

---

## 1. Arquitectura y pipeline SSOT

Todos los bindings de lenguaje y plugins de motores de videojuegos invocan el mismo motor de ejecución en Rust de 22 crates. `synop-opschema` define los 63 operadores centrales canónicos y 14 especificaciones de dominio, mientras que `synop-xtask` genera artefactos ABI sincronizados para los seis lenguajes objetivo.

```mermaid
flowchart TD
    subgraph S1 ["1. Base y esquema SSOT (#![no_std] · 2 crates)"]
        DTYPE["synop-dtype<br/>FP8 · 17 Quant · Escalares · PhiloxRng"]:::copper
        SCHEMA["synop-opschema<br/>OpDescriptor 64B · 63 Ops centrales"]:::copper
    end

    subgraph S2 ["2. HAL, Cómputo, Dominios y Codegen (13 crates)"]
        L02["L0–L2 HAL, Cómputo e IR<br/>hal · compute · dist · tensor · graph · io"]:::teal
        L3["L3a–L3b Entrenamiento, Dominios e Inspect<br/>autograd · nn · vision · audio · 3d · inspect"]:::teal
        XTASK["synop-xtask Codegen<br/>63 Ops centrales -&gt; generated/"]:::copper
    end

    subgraph S3 ["3. Serving, RL, Hub, FFI y ABI generado (7 crates)"]
        L46["L4–L6 Modelo, Serve, RL y Hub<br/>model · serve · framework · translate · synop"]:::teal
        FFI["Puentes FFI nativos<br/>PyO3 · synop-node · synop-ffi (C99)"]:::teal
        GEN["Artefactos SSOT en generated/<br/>include · py · ts · csharp · java · kt"]:::copper
    end

    subgraph S4 ["4. Seis lenguajes anfitrión y motores gráficos / móviles"]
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
@card [NÚCLEO SIN DEPS] 22 crates autocontenidos
Cuantización FP8/GGUF, BLIS GEMM, autograd, capas neuronales, serving, diagnósticos y el transpilador entre frameworks se distribuyen sin dependencias externas en tiempo de ejecución.

@card [CODEGEN SSOT] Un esquema, seis lenguajes
`synop-opschema` define 63 operadores centrales; `synop-xtask` genera de forma determinista cabeceras y tablas sincronizadas en `generated/{include,python,ts,csharp,java,kotlin}`.

@card [SEGURIDAD PRIMERO] Invariantes compartidos en compilación
La finitud numérica (`TypedTensor<S>`), la exclusión física de punteros NULL (`DeviceBacking`) y el cortafuegos de pánicos FFI se cumplen por igual en cada binding — consulte [02 — Seguridad e integridad numérica](02-safety-and-numeric-integrity.md).
:::

:::details Matriz completa del workspace de 22 crates
| Capa | Crate | Función | Cuándo modificarlo |
| :--- | :--- | :--- | :--- |
| **Fachada raíz** | `synop` (`.`) | Fachada unificada en Rust que reexporta todas las capas más la extensión opcional PyO3 (`src/python/`) | Al importar SynOP en apps Rust o compilar el wheel de Python con `maturin` |
| **Base** | `synop-dtype` | Formatos `#![no_std]`, SoftFloat, FP8 (9 tipos), BitPacked1, 17 esquemas de cuantización, escalares de dominio (`FiniteF32`..`LogProbF32`) y `PhiloxRng` | Al añadir códecs de cuantización, dtypes, escalares de dominio o lógica RNG determinista |
| **Base** | `synop-opschema` | `OpDescriptor` de 64B en `#![no_std]`, 63 esquemas de ops centrales, inferencia simbólica de formas y 14 especificaciones de dominio | Al añadir o modificar firmas de operadores canónicos antes de ejecutar `synop-xtask` |
| **Capa 0 (HAL)** | `synop-hal` | Cargador dinámico de drivers OS PAL (`dlopen`), `DeviceAddr`/`DeviceBacking`, BLIS GEMM en CPU AVX2+FMA y backends cargados en runtime para CUDA/ROCm/Metal/Vulkan/TPU-PJRT | Al portar a nuevo hardware, ajustar drivers SIMD/GPU o depurar detección de dispositivos |
| **Capa 1** | `synop-compute` | Asignador de bloques con caché, `DenseTensor`, `TypedTensor<S>` de cero bytes, latch `DeviceNumericStatus` y kernels fusionados de CPU/GPU | Al implementar u optimizar kernels de tensores, FlashAttention o transiciones typestate |
| **Capa 1.5** | `synop-dist` | Cargador en runtime de `libnccl.so.2`, SPI conectable `CollectiveBackend`, DDP y FSDP ZeRO-3 | Al configurar colectivos multi-GPU o entrenamiento distribuido particionado |
| **Capa 2** | `synop-tensor` | Álgebra matricial autónoma, einsum, BLAS escalado/agrupado, álgebra lineal exacta/iterativa/aleatorizada (cuSOLVER + CPU), disperso CSR/COO y kNN espacial | Al ejecutar álgebra lineal numérica u ops dispersas/espaciales sin dependencias de redes neuronales |
| **Capa 2** | `synop-graph` | IR de grafo estático SSA, pasadas de compilador (DCE/CSE/fusión), planificador estático de memoria y captura/reproducción CUDA Graph | Al compilar grafos estáticos de ejecución o reducir sobrecarga de lanzamiento de kernels |
| **Capa 2** | `synop-io` | Lectores/escritores sin dependencias para checkpoints Safetensors v1 y GGUF v3 | Al cargar pesos `.safetensors` de HuggingFace o `.gguf` cuantizados |
| **Capa 3a** | `synop-autograd` | Motor Tape/VJP en modo inverso, 10 optimizadores fusionados (`AdamW`, `Lion`, `Adafactor`, etc.), `VerifiedGrads<'a>` y `GradScaler` | Al escribir pasadas backward personalizadas, optimizadores o bucles de precisión mixta |
| **Capa 3a** | `synop-nn` | Capas base (`Linear`, `RmsNorm`, `Embedding`, `Conv`), KV-cache, `LlamaForCausalLM`, MoE, SSM, DiT, DLM y drafters especulativos | Al construir arquitecturas de modelos o entrenar módulos neuronales |
| **Capa 3a** | `synop-vision` | `RoIAlign`, `GridSample`, NMS, GIoU, ventanas Swin, Mixup/CutMix y backbones ConvNeXt/Swin/ViT/MBConv/FPN | Preprocesamiento de visión por computador, detección o backbones |
| **Capa 3a** | `synop-audio` | STFT, Mel, MFCC, Griffin-Lim, SincResample, SpecAugment y módulos de voz Conformer/RNN-T/RVQ/FSQ | Frontends DSP de audio o modelado acústico y de voz |
| **Capa 3a** | `synop-3d` | 3D Gaussian Splatting (proyección EWA + rasterizador por tiles), Instant-NGP HashGrid NeRF y capas PointNet++ | Renderizado neuronal, nubes de puntos o integración espacial 3D en motores gráficos |
| **Capa 3b** | `synop-inspect` | `ActiveSessionRegistry` de coste cero, `JacobianLens`, `GradientChecker`, `NormChecker`, `DiagnosticsSuite`, CKA y análisis SQNR de cuantización | Al depurar gradientes NaN/explosivos, validar adjuntos VJP/JVP o perfilar salud por capa |
| **Capa 4** | `synop-model` | Topología multi-red congelada, `WeightBank` sin copia, `StateBank` CoW, `PrecisionMap` de 4 dominios, `AdapterBank` y `ModalityRouter` | Al gestionar modelos con múltiples adaptadores, bancos LoRA o planes de precisión mixta |
| **Capa 5** | `synop-serve` | Motor puro de inferencia: batching continuo, pool KV paginado, caché radix de prefijos, decodificación Philox sin estado, especulativa + multi-LoRA SGMV | Al desplegar serving LLM/multimodal de baja latencia sin sobrecarga de entrenamiento |
| **Capa 6** | `synop-framework` | Framework ligero y componible de entrenamiento y RL universal (`GRPO`, `Dr.GRPO`, `RLOO`, `PPO`, `DPO`, `SimPO`, `OPD`, RL de difusión/flujo, RL de control) | Al ejecutar bucles de post-entrenamiento RLVR, destilación o RL de control |
| **Eje Interop** | `synop-translate` | IR canónico Central Hub, `DialectVerifier`, `SourceRewriter`, traductor de pesos/layouts, emisores multi-objetivo (PyTorch/HF/JAX/SynOP) y oráculo de equivalencia | Al importar modelos PyTorch/HuggingFace/JAX a SynOP o exportar entre frameworks |
| **Puente FFI** | `synop-ffi` | ABI C99 puro (`libsynop_ffi`), `PanicFirewall` TLS de 1032B seguro ante `dlclose` y binario nativo para C++20/C#/Java/UE5/Unity/móvil | Al exponer nuevas APIs de Rust hacia C99, C++20, C#, Java, Kotlin, Swift, UE5 o Unity |
| **Puente Node** | `synop-node` | Addon nativo C Node-API v9 (`napi-rs`, `synop_node.node`) que respalda `@synop-rs/synop` | Al exponer nuevas APIs de Rust hacia TypeScript y Node.js |
| **Codegen** | `synop-xtask` | Generador determinista SSOT que emite cabeceras ABI y tablas de operadores en `generated/` | Al regenerar o verificar (`--check`) artefactos de esquema para 6 lenguajes tras editar `synop-opschema` |
:::

---

## 2. Procedimiento de configuración

:::steps
#### 1. Clonar el workspace y aplicar aislamiento de GPU

Clone el repositorio y entre en la raíz del workspace. Anteponiendo `CUDA_VISIBLE_DEVICES=` a pruebas unitarias de CPU, pruebas de integración y verificaciones de codegen evita interferir con cargas activas de GPU.

```bash
git clone https://github.com/synop-rs/SynOP.git
cd SynOP
```

#### 2. Seleccionar el lenguaje anfitrión y compilar

Elija su lenguaje objetivo una vez; la selección queda sincronizada con los programas ejecutables de la Sección 3.

:::tabs group=lang
@tab [rs] Rust
Requiere Rust 1.75+ (edición 2021) sin librerías C externas para compilaciones CPU.

```bash
CUDA_VISIBLE_DEVICES= cargo test -p synop-compute --lib typed_tensor
CUDA_VISIBLE_DEVICES= cargo test -p synop-inspect
CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-translate
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

@tab [py] Python
Usa `uv` para entornos aislados Python 3.10+ (probado en 3.11) y `maturin` para compilar el módulo nativo PyO3 (`synop._core`).

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python maturin pytest
CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv      # Editable PyO3 build into .venv
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/   # Full zero-dep Python suite
```

Mantenga `torch` y `transformers` en un entorno separado para comprobaciones de equivalencia numérica en vivo con PyTorch/HuggingFace:

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=python /path/to/torch-env/bin/python -m pytest -v tests/python/test_translate.py
```

@tab [ts] TypeScript
Requiere Node.js 20.0+ (ESM nativo, `node:test` y TC39 `using` / `Symbol.dispose`) para `@synop-rs/synop` (Node-API v9).

```bash
(cd ts && npm install)
CUDA_VISIBLE_DEVICES= cargo build -p synop-node
# Stage target/debug/libsynop_node.{so,dylib,dll} -> ts/synop_node.node and sync _opschema_generated.ts
node ts/scripts/stage-native.mjs
# Release: cargo build -p synop-node --release && SYNOP_PROFILE=release node ts/scripts/stage-native.mjs
(cd ts && CUDA_VISIBLE_DEVICES= npm test)
```

Compilación y pruebas en un solo paso: `(cd ts && CUDA_VISIBLE_DEVICES= npm run build && npm test)`.

@tab [cpp] C++20
Todas las cabeceras en `cpp/include/synop/` pasan pruebas tanto en C++20 estándar como bajo `-fno-exceptions -fno-rtti` estricto (devolviendo `synop::Expected<T>`).

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
# Defaults SYNOP_FFI_LIB_DIR to target/debug; pass -DSYNOP_FFI_LIB_DIR=$PWD/target/release for release
CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build
CUDA_VISIBLE_DEVICES= cmake --build cpp/build -j
CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build --output-on-failure -V
```

Enlace objetivos CMake externos contra `SynOP::synop` (exporta `cpp/include`, `generated/include`, `cxx_std_20` y `libsynop_ffi`).

@tab [ue5] Unreal Engine 5
Incluye un plugin nativo para UE 5.3+ (`unreal/Plugins/SynOP/SynOP.uplugin`) con soporte para `Win64`, `Linux`, `Mac`, `Android` e `IOS`.

```bash
# Validates SynOP.uplugin, builds release synop-ffi, and stages headers + synop_abi.h + native lib
CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh   # Optional flags: --debug, --skip-rust
cp -r unreal/Plugins/SynOP /path/to/YourUEProject/Plugins/SynOP
```

Habilite `"SynOP"` en `.uproject`, añada `"SynOPRuntime"` a `PublicDependencyModuleNames` en `<YourGame>.Build.cs`, regenere los archivos de proyecto e incluya `#include "synop/synop.hpp"` (compatible con `-fno-exceptions -fno-rtti` de Unreal).

@tab [cs] C# / Unity
`csharp/src/SynOP/SynOP.csproj` compila para `netstandard2.1` (Unity Mono + IL2CPP) y `net8.0`.

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln
CUDA_VISIBLE_DEVICES= ./scripts/pack_unity_upm.sh       # Optional flags: --debug, --skip-rust, --skip-dotnet
```

`pack_unity_upm.sh` verifica la ausencia de colisiones `.asmdef` o carpetas `.asmdef` vacías en `unity/Packages/com.synop.runtime/Runtime/`, y empaqueta `SynOP.dll` en `Plugins/Managed/` y `libsynop_ffi.*` en `Plugins/<OS>/<Arch>/`. Importe mediante **Package Manager -> Add package from disk... -> `unity/Packages/com.synop.runtime/package.json`**.

> **Unity IL2CPP AOT**: Todas las estructuras P/Invoke (`FiniteF32`, `DeviceAddr`, `SynopNumericStatusInfoNative`, `SynopGrpoLossResultNative`) son estrictamente blittable con layout idéntico a C99. Las APIs de ruta crítica aceptan `ReadOnlySpan<float>` / `Span<float>` (`stackalloc` y `NativeArray<T>`) para actualizaciones por fotograma sin GC.

@tab [java] Java 23 / KMP
`jvm/` ofrece `:synop-java` (JDK 23 Panama FFM — sin código repetitivo JNI), `:synop-jni`, `:synop-kmp` y `:synop-android` (activado automáticamente al definir `ANDROID_HOME` o `ANDROID_SDK_ROOT`).

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
CUDA_VISIBLE_DEVICES= GRADLE_OPTS="-Xmx2g -Dorg.gradle.daemon=false" gradle -p jvm check

# Android AAR (requires ANDROID_NDK_HOME, `cargo install cargo-ndk`, and Android rustup targets)
ANDROID_NDK_HOME=/path/to/ndk ./scripts/pack_android_aar.sh   # Flags: --arm64-only, --api 28, --debug

# iOS XCFramework (macOS + Xcode + aarch64-apple-ios / aarch64-apple-ios-sim targets)
./scripts/pack_ios_xcframework.sh   # Outputs ios/build/SynOPFFI.xcframework
```
:::

#### 3. Ejecutar las compuertas de verificación CI

Ejecute las compuertas pertinentes antes de abrir un pull request o publicar una versión.

- [ ] **Núcleo Rust y seguridad**: `CUDA_VISIBLE_DEVICES= cargo test -p synop-dtype -p synop-hal -p synop-compute -p synop-autograd`
- [ ] **Diagnósticos y transpilador**: `CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-inspect -p synop-translate`
- [ ] **Codegen SSOT de 6 lenguajes**: `CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check`
- [ ] **Suite Python**: `CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv && CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/`
- [ ] **Suite TypeScript**: `CUDA_VISIBLE_DEVICES= cargo build -p synop-node && node ts/scripts/stage-native.mjs && (cd ts && CUDA_VISIBLE_DEVICES= npm test)`
- [ ] **C99 y C++20 (`-fno-exceptions -fno-rtti`)**: `CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi && cmake -S cpp -B cpp/build && cmake --build cpp/build -j && ctest --test-dir cpp/build --output-on-failure`
- [ ] **C# / .NET**: `CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln`
- [ ] **Java 23 / KMP**: `CUDA_VISIBLE_DEVICES= gradle -p jvm check`
:::

---

## 3. Primer programa ejecutable

Cada pestaña ejecuta un pipeline completo verificado contra las suites de pruebas del repositorio.

:::tabs group=lang
@tab [rs] Rust
Softmax de atención causal seguro en tiempo de compilación (`Finite` + `MaskSafe` -> `MaskSafe` -> `Finite`).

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
RMSNorm nativo en Rust + activación SiLU + proyección Linear con semilla Philox determinista.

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
RAII determinista TC39 `using`, multiplicación matricial nativa en Rust y diagnósticos con `NormChecker`.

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
Pipeline `TypedTensor` sin sobrecarga que compila limpiamente bajo `-fno-exceptions -fno-rtti`.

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
Softmax causal sin GC con `stackalloc` y `Span<float>`, compatible con Unity IL2CPP AOT.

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
Pipeline nativo `TypedTensor` sin JNI sobre JDK 23 Panama FFM con liberación determinista try-with-resources.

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

## 4. Referencia técnica

:::details Matriz de requisitos previos
| Objetivo | Toolchain mínimo | Comando de compilación / prueba | Artefacto empaquetado |
| :--- | :--- | :--- | :--- |
| **Núcleo Rust** | Rust 1.75+ (edición 2021) | `cargo test` | Crates del workspace (`synop` + 21 crates) |
| **Python** | Python 3.10+ (probado 3.11) | `uv` + `maturin` + `pytest` | Wheel PyPI (`synop`) |
| **TypeScript / JS** | Node.js 20.0+ (ESM + TC39 `using`) | `cargo` + `node ./scripts/stage-native.mjs` + `npm test` | `@synop-rs/synop` (`synop_node.node` + `dist/`) |
| **C99 y C++20** | GCC 11+ / Clang 14+ / MSVC 2022, CMake 3.20+ | `cargo` + `cmake` + `ctest` | `libsynop_ffi.{so,dylib,dll,a}` + `cpp/include/synop/` |
| **Unreal Engine 5** | UE 5.3+ (C++20) | `./scripts/pack_unreal_plugin.sh` | `unreal/Plugins/SynOP/` |
| **C# / .NET / Unity** | .NET 8 SDK (`netstandard2.1` + `net8.0`), Unity 2022.3+ | `dotnet test csharp/SynOP.sln` + `./scripts/pack_unity_upm.sh` | `SynOP.dll` y UPM `unity/Packages/com.synop.runtime/` |
| **Java / KMP / Móvil** | JDK 23 (Panama FFM), Gradle 8.12+, Android NDK / Xcode | `gradle -p jvm check` + `pack_android_aar.sh` / `pack_ios_xcframework.sh` | JARs Maven, Android `jniLibs` AAR, iOS `SynOPFFI.xcframework` |
:::

:::details Estructura de directorios del workspace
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

:::details Matriz de resolución de problemas de configuración
| Síntoma | Causa probable | Solución |
| :--- | :--- | :--- |
| Las pruebas reservan memoria GPU en un servidor ocupado | `CUDA_VISIBLE_DEVICES` no está vacío | Anteponga `CUDA_VISIBLE_DEVICES=` para forzar ejecución exclusiva en CPU. |
| `maturin develop` no encuentra Python o usa `pip` del sistema | Falta el flag `--uv` o venv incorrecto | Ejecute `.venv/bin/maturin develop --uv` tras crear `.venv` con `uv venv --python 3.11 .venv`. |
| `ts/npm test` falla con `Cannot find module '.../synop_node.node'` | Addon nativo compilado pero sin copiar a `ts/` | Ejecute `cargo build -p synop-node && node ts/scripts/stage-native.mjs` (use `SYNOP_PROFILE=release` para release). |
| C++/C#/Java no logran cargar `libsynop_ffi.so` en runtime | Librería compartida no compilada o fuera del path del cargador | Ejecute `cargo build -p synop-ffi`; fuera de CTest, defina `LD_LIBRARY_PATH=$PWD/target/debug` (Linux) o `DYLD_LIBRARY_PATH` (macOS). |
| CMake no encuentra `synop_ffi` tras compilar con `--release` | `SYNOP_FFI_LIB_DIR` apunta por defecto a `target/debug` | Reconfigure con `cmake -S cpp -B cpp/build -DSYNOP_FFI_LIB_DIR=$PWD/target/release`. |
| `gradle -p jvm check` sufre OOM, JDK erróneo o error de Panama | JDK < 23 activo o heap insuficiente del daemon | Apunte `JAVA_HOME` a JDK 23 y ejecute `GRADLE_OPTS="-Xmx2g -Dorg.gradle.daemon=false" gradle -p jvm check`. |
| `synop-xtask -- codegen --check` falla | Se modificó `synop-opschema` sin regenerar | Ejecute `cargo run -p synop-xtask -- codegen` y confirme los archivos actualizados en `generated/`. |
| `pack_android_aar.sh` termina de inmediato | Falta `ANDROID_NDK_HOME` o `cargo-ndk` | Exporte `ANDROID_NDK_HOME=/path/to/ndk`, instale `cargo install cargo-ndk` y añada `aarch64-linux-android` / `x86_64-linux-android` con `rustup target add`. |
:::

### Siguientes pasos

- [02 — Seguridad e integridad numérica](02-safety-and-numeric-integrity.md) — Eliminación en 5 capas de NULL, NaN e Inf en tiempo de compilación.
- [03 — Stack central: Cómputo, NN y Dominios](03-core-stack-compute-nn-domains.md) — HAL, FlashAttention, cuantización, autograd, Visión, Audio y 3D.
- [06 — Suite de diagnósticos profundos](06-deep-diagnostics-suite.md) — SVD jacobiano, comprobación de gradientes por diferencias finitas y análisis forense de normas.
- [07 — Transpilador Central Hub de SynOP](07-synop-central-hub-transpiler.md) — Traducción bidireccional PyTorch, HuggingFace y JAX.
- [08 — Interoperabilidad políglota y motores de juegos](08-polyglot-interop-and-engines.md) — C99/C++20, UE5, C#/Unity IL2CPP, Java 23, KMP, Android e iOS.
