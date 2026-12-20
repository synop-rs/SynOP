# 08 — Interoperabilidad nativa políglota y motores de juegos / móviles

:::tldr
- **Objetivo** | Ejecutar cómputo en Rust puro, seguridad, diagnósticos, 20 entrenadores RL y transpilador de SynOP en 6 lenguajes anfitrión y 4 motores gráficos/móviles desde un único núcleo nativo compilado.
- **Orden** | Comprender el cortafuegos ABI C99 -> seguir el ciclo de codegen SSOT `synop-xtask` -> integrar la guía de su lenguaje o motor -> ejecutar la suite CI políglota de 6 compuertas.
- **Garantía** | Cero `Python.h`, cero cabeceras C++ de V8, cero `msvcp140`, 1,759 símbolos C99, 179 PODs con tamaño bloqueado y un `PanicFirewall` TLS de 1032B seguro ante `dlclose`.
:::

## 1. Topología de puentes y cortafuegos ABI

Un único núcleo en Rust de 22 crates se despliega mediante tres puentes nativos (`PyO3 0.23`, `Node-API v9` y `libsynop_ffi` compilado como `cdylib` y `staticlib`) hacia todos los runtimes de escritorio, servidor, videojuegos y móviles soportados.

```mermaid
flowchart TD
    CORE["Núcleo SynOP en Rust puro<br/>22 crates · Cero deps externas"]:::copper

    subgraph BRIDGES["Puentes nativos (Sin Python.h ni cabeceras V8)"]
        PYB["PyO3 0.23<br/>Extensión Python"]
        NAPIB["Node-API v9<br/>libsynop_node"]
        FFIB["libsynop_ffi (ABI C99)<br/>1,759 símbolos · 179 PODs"]:::safe
    end

    subgraph HOSTS["6 lenguajes anfitrión"]
        PY["Python 3.10+<br/>33 DTypes · Cero deps"]
        TS["TypeScript / Node 20<br/>Float32Array · using"]
        CPP["C99 y C++20<br/>-fno-exceptions -fno-rtti"]
        CS["C# / .NET 8<br/>netstandard2.1 · P/Invoke"]
        JVM["Java 23 y Kotlin (KMP)<br/>Panama · JNI · cinterop"]
    end

    subgraph ENGINES["4 motores de juegos y móviles"]
        UE5["Unreal Engine 5.3+<br/>SynOP.uplugin · División UHT"]
        UNITY["Unity 2022.3+ UPM<br/>Mono + IL2CPP __Internal"]
        ANDROID["Android ART AAR<br/>74 ops JNI · DirectBuf"]
        IOS["iOS XCFramework<br/>SynOPFFI.xcframework"]
    end

    CORE --> PYB
    CORE --> NAPIB
    CORE --> FFIB

    PYB --> PY
    NAPIB --> TS
    FFIB --> CPP
    FFIB --> CS
    FFIB --> JVM

    CPP --> UE5
    CS --> UNITY
    JVM --> ANDROID
    JVM --> IOS
```

Cada punto de entrada C99 en `crates/synop-ffi` aplica tres contratos ABI estrictos para que editores de videojuegos, JVMs y sandboxes móviles nunca colapsen al cruzar la frontera nativa.

:::cards
@card [CERO PÁNICOS] `PanicFirewall` (`firewall.rs`)
Los 1,759 símbolos C99 se ejecutan dentro de `ffi_guard(...)` (`std::panic::catch_unwind(AssertUnwindSafe(...))`), traduciendo todo fallo o pánico al tipo fijo `SynopStatus` (`uint32_t`: `0..6` o `255`).

@card [SEGURO ANTE DLCLOSE] `ErrorSlot` TLS de 1032B `!needs_drop`
El detalle del error vive en una estructura `#[repr(C)]` `Copy` (`code: u32`, `len: u32`, `msg: [u8; 1024]`) sin destructor TLS — segura para recarga en caliente de UE5 y recarga de dominio del Editor de Unity vía `dlclose`/`FreeLibrary`.

@card [BLOQUEO EN 4 CAPAS] 179 PODs con tamaño verificado
Cada POD `#[repr(C)]` se verifica simultáneamente al compilar/probar en Rust (`size_of`), C99/C++20 (`SYNOP_STATIC_ASSERT`), C# (`Unsafe.SizeOf`) y Java 23 Panama (`MemoryLayout.byteSize`).
:::

---

## 2. Secuencia de llamada FFI y limpieza

Toda llamada C99 limpia el estado de error local al hilo, atrapa pánicos antes de cruzar `extern "C"` y confía en liberaciones emparejadas deterministas (`synop_string_free` / `*_free`).

```mermaid
sequenceDiagram
    autonumber
    participant Host as Runtime anfitrión
    participant Firewall as PanicFirewall
    participant Core as Núcleo Rust
    participant TLS as ErrorSlot TLS

    Host->>Firewall: Llamar símbolo C99 (libsynop_ffi)
    Firewall->>TLS: Limpiar slot Copy 1032B (!needs_drop)
    Firewall->>Core: Comprobación NonNull + catch_unwind
    Core-->>Firewall: Ok(result) o Err / pánico atrapado
    Firewall->>TLS: Si falla: guardar SynopStatus + msg UTF-8
    Firewall-->>Host: Devolver SynopStatus (0..6 o 255)
    Host->>TLS: synop_last_error_utf8(&len) si != SYNOP_OK
    Host->>Firewall: synop_string_free / *_free (limpieza)
```

### Añadir un nuevo operador vía codegen SSOT `synop-xtask`

Los 6 lenguajes anfitrión permanecen sincronizados con `synop-opschema::CORE_OP_TABLE` y `SCHEMA_ABI_VERSION`. Nunca edite manualmente los archivos bajo `generated/`.

:::steps
#### 1. Editar `synop-opschema`
Registre el operador una vez en `crates/synop-opschema/` (`CORE_OP_TABLE`) e incremente `SCHEMA_ABI_VERSION` si cambia el formato en cable.

#### 2. Ejecutar `synop-xtask codegen`
Regenere atómicamente los artefactos de esquema para los 6 lenguajes:
- `generated/include/synop_abi.h` (C99, C++20, UE5, iOS `cinterop`)
- `generated/python/synop_opschema.py` (Python)
- `generated/ts/synop_opschema.ts` (TypeScript, sincronizado en `ts/src/_opschema_generated.ts`)
- `generated/csharp/SynopOpSchema.g.cs` (C# / .NET / Unity UPM)
- `generated/java/SynopOpSchema.java` (Java 23 / Android JNI)
- `generated/kotlin/SynopOpSchema.kt` (Kotlin Multiplatform)

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen
```

#### 3. Empaquetar paquetes de motores y verificar `--check`
Sincronice los bindings empaquetados (`node ts/scripts/stage-native.mjs`, `./scripts/pack_unreal_plugin.sh`, `./scripts/pack_unity_upm.sh`) y ejecute la compuerta CI sin deriva:

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

#### 4. Ejecutar la suite de paridad en 6 lenguajes
Ejecute Rust `synop-ffi`/`synop-translate`, CTest (`-pedantic` + `-fno-exceptions -fno-rtti`), Python `pytest`, Node 20 `npm test`, `dotnet test` y Gradle `:synop-java:test` + `:synop-kmp` (comandos en Referencia técnica).
:::

---

## 3. Guías de integración por lenguaje y motor

Seleccione su runtime objetivo para obtener comandos de compilación, ciclos de memoria/error, código listo para copiar y particularidades de plataforma.

:::tabs group=lang
@tab [py] Python
**Transporte**: `PyO3 0.23` + `maturin` (`src/python/`, `python/synop/`). Los kernels pesados liberan el GIL (`py.allow_threads(...)`), `Tensor.tolist()` soporta los **33 DTypes de SynOP** y `.venv` ejecuta el 100% de SynOP sin dependencias ML externas (instalar `torch` + `transformers` habilita `verify_pytorch_equivalence` y `verify_huggingface_live` en vivo).

```bash
CUDA_VISIBLE_DEVICES= uv run maturin develop --release
```

```python
import synop
from synop import translate as st

t = synop.Tensor.from_f32_finite([1.0, 2.0, 3.0, 4.0], [2, 2])
assert t.tolist() == [[1.0, 2.0], [3.0, 4.0]]  # Supports all 33 SynOP DTypes
dialects = st.supported_dialects()             # Zero external ML deps required
```

- **Ciclo de vida y errores**: `#[pyclass]` enlaza el `Drop` de Rust a la finalización del objeto Python; los errores de Rust se traducen a `ValueError` / `RuntimeError`.
- **Precauciones**: Nunca mezcle `pip install` en un `.venv` gestionado por `uv`; anteponga `CUDA_VISIBLE_DEVICES=` a pruebas de CPU cuando haya cargas activas en GPU.

@tab [ts] TypeScript
**Transporte**: Node-API v9 en C puro (`crates/synop-node`, `@synop-rs/synop`, cero cabeceras C++ de V8). Acepta y devuelve búferes `Float32Array` sin copia e implementa TC39 `using` / `[Symbol.dispose]()` en todos los handles.

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-node --release
SYNOP_PROFILE=release node ts/scripts/stage-native.mjs
cd ts && npm run build && npm test
```

```ts
import { Tensor, compute, translate } from "@synop-rs/synop";

{
  using a = Tensor.fromF32Finite(new Float32Array([1, 2, 3, 4]), [2, 2]);
  using b = Tensor.fromF32Finite(new Float32Array([5, 6, 7, 8]), [2, 2]);
  using c = compute.matmul(a, b);
  console.log("matmul:", c.toFloat32Array());
} // Deterministic Rust drop on block exit — zero GC lag

const dialects = translate.SynopTranslateHub.supportedDialects();
```

- **Ciclo de vida y errores**: `stage-native.mjs` copia `target/<profile>/libsynop_node.{so,dylib,dll}` a `ts/synop_node.node` y sincroniza `generated/ts/synop_opschema.ts` -> `ts/src/_opschema_generated.ts`. Los fallos `SynopStatus` lanzan JS `Error`; el paquete pasa `tsc --noEmit` estricto.
- **Precauciones**: Referenciar un handle `using` ya liberado lanza error de inmediato; defina `SYNOP_PROFILE=release` para binarios release (por defecto `debug`).

@tab [cpp] C99 / C++20
**Transporte**: `libsynop_ffi` en C99 puro + C++20 solo cabeceras (`cpp/include/synop/`). Supera `gcc -std=c99 -Wall -Wextra -Werror -pedantic` y `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`.

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build && ctest --test-dir cpp/build --output-on-failure
```

```cmake
target_include_directories(my_app PRIVATE ${SYNOP_ROOT}/cpp/include ${SYNOP_ROOT}/generated/include)
target_link_libraries(my_app PRIVATE ${SYNOP_ROOT}/target/release/libsynop_ffi.so)
```

```cpp
#include "synop/tensor.hpp"

auto logits = synop::TypedTensor<synop::FiniteState>::from_f32_finite(raw_logits, dims);
auto mask   = synop::TypedTensor<synop::MaskSafeState>::causal_mask_f32(seq_len);
if (!logits || !mask) {
    std::fprintf(stderr, "SynOP error %u: %s\n", logits.error().code, logits.error().message);
}
```

- **Ciclo de vida y errores**: Handles RAII solo-movibles de 8 bytes (`synop::Tensor`, `synop::translate::OwnedCString`), `synop::Expected<T>` con `synop::ErrorInfo` fijo de 288B y `TypedTensor<FiniteState | MaskSafeState | UnverifiedState>` de cero bytes en compilación (`sizeof == 8`).
- **Precauciones**: Marque como `noexcept` los callbacks nativos en C y devuelva un código `SynopStatus` — nunca propague excepciones C++ a través de `libsynop_ffi`.

@tab [ue5] Unreal Engine 5
**Transporte**: `unreal/Plugins/SynOP/` (UE 5.3+, C++20 `-fno-exceptions -fno-rtti`). Las 4 cabeceras del plugin pasan `cpp/tests/ue5_adapter_test.cpp` con las 15 macros invasivas de Unreal/Windows predefinidas (`check`, `verify`, `ensure`, `checkf`, `TEXT`, `PI`, `TRUE`, `FALSE`, `ERROR`, `near`, `far`, `small`, `interface`, `min`, `max`).

```bash
# Validates SynOP.uplugin, builds synop-ffi (release), stages headers + synop_abi.h + native libs
CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh
# Optional flags: --skip-rust | --debug
```

**División UHT limpia**: `SynopVecEnvBridge.h` ofrece `ISynopVecEnvHandler` / `FSynopVecEnvBridge` en C++20 puro (síncrono en el game thread, cero hilos ocultos); `SynopVecEnvComponent.h` lo envuelve en un `UCLASS()` instanciable desde Blueprint.

```cpp
UCLASS(ClassGroup = (SynOP), meta = (BlueprintSpawnableComponent))
class UMyAgentEnvComponent : public USynopVecEnvComponent {
    GENERATED_BODY()
public:
    synop::Expected<void> OnResetEnv(size_t EnvIndex, std::optional<uint64_t> Seed, std::span<float> OutObs) noexcept override {
        std::fill(OutObs.begin(), OutObs.end(), 0.0f);
        return {};
    }
    synop::Expected<synop::rl::EnvStepOutput> OnStepEnv(size_t EnvIndex, std::span<const float> Action, std::span<float> OutObs) noexcept override {
        return synop::rl::EnvStepOutput{/*reward=*/1.0f, /*terminated=*/false, /*truncated=*/false};
    }
};
```

- **Instalación**: Copie `unreal/Plugins/SynOP/` (poblado en `Source/ThirdParty/SynOPFFI/{Include/synop,GeneratedInclude/synop_abi.h,Lib}`) dentro de `<Project>/Plugins/SynOP/`, habilite `"SynOP"` en `.uproject` y regenere los archivos del proyecto.
- **Precauciones**: Mantenga `*.generated.h` como último `#include`; llame a `Bridge.Shutdown()` en `EndPlay()` antes del cierre de PIE.

@tab [cs] C# / Unity
**Transporte**: P/Invoke para `netstandard2.1` (C# 9.0, Unity 2021.3+ Mono e IL2CPP AOT) y `net8.0` (`csharp/`, `unity/Packages/com.synop.runtime/`). `SynopNativeLib.LibName` cambia a `[DllImport("__Internal")]` bajo `(UNITY_IOS || UNITY_TVOS || UNITY_VISIONOS || UNITY_WEBGL) && !UNITY_EDITOR` (`libsynop_ffi.a` estática) y `"synop_ffi"` en el resto.

```bash
# Checks zero .asmdef collisions, builds synop-ffi + SynOP.dll, stages UPM package
CUDA_VISIBLE_DEVICES= ./scripts/pack_unity_upm.sh
# Optional flags: --skip-rust | --skip-dotnet | --debug
```

```csharp
using SynOP.Core;
using SynOP.Rl;
using SynOP.Safety;
using SynOP.Unity;
using Unity.Collections;

public sealed class CartPoleEnv : SynopVecEnvBehaviour {
    protected override SynopUnitResult OnResetEnv(int envIndex, ulong? seed, Span<float> obsOut) {
        obsOut.Clear();
        return SynopUnitResult.Ok();
    }
    protected override SynopResult<EnvStepOutput> OnStepEnv(int envIndex, ReadOnlySpan<float> action, Span<float> nextObsOut) {
        nextObsOut.Clear();
        return SynopResult<EnvStepOutput>.Ok(new EnvStepOutput(reward: 1.0f, terminated: false, truncated: false));
    }
}

// Zero-GC Unity NativeArray<float> round-trip (#if UNITY_5_3_OR_NEWER, Jobs/Burst friendly)
using var obsTensor = SynopUnityExtensions.FromNativeArrayFinite(nativeObs, stackalloc long[] { 1, 8 }).Unwrap();
obsTensor.CopyF32ToNativeArray(nativeOut);
```

- **Instalación y callbacks**: Añada `unity/Packages/com.synop.runtime/package.json` desde Unity Package Manager (**Add package from disk...**). Los trampolines estáticos `[AOT.MonoPInvokeCallback(typeof(...))]` fijan el contexto con `GCHandle` (liberado en `drop_fn`).
- **Precauciones**: Nunca pase lambdas de instancia como punteros a función nativos bajo IL2CPP; mantenga scripts de Unity en `Runtime/Unity/` (`SynOP.Unity.asmdef`) para evitar colisiones `.asmdef` con `SynOP.dll`.

@tab [java] Java 23 FFM
**Transporte**: JDK 23 Panama FFM (`jvm/synop-java`) enlazando directamente los **1,759** símbolos C99 y **179** `StructLayout` mediante `java.lang.foreign.Linker`, `MethodHandle` y `MemorySegment` — cero código C JNI.

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
cd jvm && ./gradlew :synop-java:test
```

```java
// 1. Live RL SyncVecEnv with Linker.upcallStub callbacks in owned Arena.ofShared()
try (SyncVecEnv env = SyncVecEnv.create(4, 8, 2, resetFn, stepFn).unwrap()) {
    VecEnvStepResult step = env.step(actions).unwrap();
    System.out.println("rewards=" + step.rewards().length);
}

// 2. Central Hub Transpiler (uses Arena.ofConfined() + synop_string_free in finally)
SynopResult<String> dialects = SynopTranslate.supportedDialectsJson();
if (!dialects.isOk()) {
    throw new IllegalStateException("SynOP FFI error: " + dialects.error().message());
}
```

- **Ciclo de vida**: `SyncVecEnv.close()` libera **primero** el handle nativo en Rust (para que Rust invoque `drop_fn` mientras los upcall stubs siguen vivos) y después cierra el `Arena` de callbacks.
- **Precauciones**: Pase `--enable-native-access=ALL-UNNAMED` en JDK 23+; nunca cierre un `Arena` compartido de callbacks antes de cerrar su handle nativo propietario.

@tab [android] Android AAR
**Transporte**: Puente JNI compacto en C99 (`jvm/synop-jni`, `jvm/synop-android`, **74 / 74** métodos de paridad JNI) para Android ART Java 17 (sin Panama FFM). Emplea `ByteBuffer.allocateDirect(...).order(ByteOrder.nativeOrder())` sin copia (`GetDirectBufferAddress`) y `JavaVM` + `GlobalRef` para callbacks de `SyncVecEnv`.

```bash
# Requires: ANDROID_NDK_HOME, rustup targets aarch64-linux-android + x86_64-linux-android, `cargo install cargo-ndk`
./scripts/pack_android_aar.sh          # Builds arm64-v8a + x86_64 (API 26) -> jvm/synop-android/src/main/jniLibs/
cd jvm && ./gradlew :synop-android:assembleRelease
```

```java
SynopEnvCallback cb = new SynopEnvCallback() {
    @Override public int onReset(int envIdx, boolean hasSeed, long seed, float[] outObs) {
        java.util.Arrays.fill(outObs, 0.0f);
        return SynopJniBridge.SYNOP_OK;
    }
    @Override public int onStep(int envIdx, float[] action, float[] outObs, float[] outRewardAndFlags) {
        outRewardAndFlags[OUT_REWARD_INDEX] = 1.0f;
        outRewardAndFlags[OUT_TERMINATED_INDEX] = 0.0f;
        outRewardAndFlags[OUT_TRUNCATED_INDEX] = 0.0f;
        return SynopJniBridge.SYNOP_OK;
    }
};
```

- **Precauciones**: `ByteBuffer.allocate(...)` en heap falla la extracción de dirección directa — use siempre `allocateDirect(...)`; pase `--arm64-only` a `pack_android_aar.sh` para iterar más rápido en dispositivo y cierre `SyncVecEnv` en `Activity.onDestroy`.

@tab [kmp] KMP / iOS
**Transporte**: `expect`/`actual` en `commonMain` de `jvm/synop-kmp` respaldado por `jvmMain` (`:synop-java` Panama FFM), `androidMain` (`:synop-jni` + kernels puros Kotlin de layout/equivalencia `SynopTranslateKmp`) e `iosMain` (`libsynop_ffi.a` + las 18 cabeceras ISO C99 `cpp/include/synop/synop_c*.h` vía `cinterop` de Kotlin/Native).

```bash
# Requires: macOS Xcode (`xcodebuild`), rustup targets aarch64-apple-ios & aarch64-apple-ios-sim
./scripts/pack_ios_xcframework.sh
# Outputs: ios/build/SynOPFFI.xcframework (device arm64 + simulator arm64 + ios/module.modulemap)
```

```kotlin
// Shared commonMain code — compiles identically for JVM, Android, and iOS
val receipt = SynopTranslateKmp.transpileHfConfig(configJson, targetDialect = "pytorch")
val transposed = SynopTranslateKmp.transpose2dF32(weights, rows = 32, cols = 16)
```

- **Precauciones**: `xcodebuild -create-xcframework` solo corre en macOS (CI en Linux compila `jvmMain` y `androidMain` con `kotlinc -Werror`); envuelva objetos Kotlin pasados a callbacks C en `iosMain` con `kotlinx.cinterop.StableRef.create(obj)` y libérelos en `drop_fn`.
:::

---

## 4. Referencia técnica

:::details Matriz completa de paridad en 6 lenguajes y 4 motores (1,759 símbolos, 179 PODs)
| Lenguaje / Plataforma | Crate / Directorio de binding | ABI / Transporte | Símbolos / PODs | Entrenadores RL en vivo | Diagnósticos y Translate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Rust** | `synop` + 21 crates | API Rust directa | API nativa de 22 crates | 20 / 20 | Completo |
| **Python** | `src/python/` + `python/synop/` | `PyO3 0.23` + `maturin` | 18 crates completos + `translate` | 20 / 20 | Completo + HTML Jupyter + Reescritor AST |
| **TypeScript / JS** | `crates/synop-node` + `ts/` | Node-API v9 en C puro (`napi-rs`) | 18 crates completos + `Symbol.dispose` | 20 / 20 | Completo (22 ops N-API Translate) |
| **C99 y C++20** | `crates/synop-ffi` + `cpp/` | `libsynop_ffi` en C99 puro | **1,759 / 1,759** · **179 / 179** PODs | 20 / 20 | Completo (20 ops C99 Translate) |
| **Unreal Engine 5.3+** | `unreal/Plugins/SynOP/` | C++20 `-fno-exceptions -fno-rtti` + división UHT | **1,759 / 1,759** + `USynopVecEnvComponent` | 20 / 20 | Completo |
| **C# / .NET / Unity** | `csharp/` + `unity/Packages/com.synop.runtime/` | P/Invoke (`netstandard2.1` + `net8.0`, IL2CPP `__Internal`) | **1,759 / 1,759** · **179 / 179** `Unsafe.SizeOf` | 20 / 20 | Completo (`SynopTranslationHub`) |
| **Java 23 (Escritorio/Servidor)** | `jvm/synop-java` | JDK 23 Panama FFM (`MethodHandle` + `Linker.upcallStub`) | **1,759 / 1,759** · **179 / 179** `StructLayout` | 20 / 20 | Completo (`SynopTranslate`) |
| **Android (Java 17 / Kotlin)** | `jvm/synop-jni` + `jvm/synop-android` | C99 JNI + `DirectByteBuffer` + `JavaVM` `GlobalRef` | **74 / 74** paridad JNI + AAR | Puente en vivo `SyncVecEnv` | Núcleo + respaldo KMP |
| **Kotlin Multiplatform e iOS** | `jvm/synop-kmp` + `ios/` | KMP `commonMain`/`jvmMain`/`androidMain`/`iosMain` + `cinterop` | API KMP unificada + `SynOPFFI.xcframework` | API KMP unificada | Completo (`SynopTranslateKmp`) |
:::

:::details Verificación de PODs en 4 capas y contrato de propiedad de memoria
### Códigos `SynopStatus` y símbolos de inspección de error

Símbolos de inspección locales al hilo: `SynopStatus synop_last_error_code(void)`, `const char* synop_last_error_utf8(size_t* out_len)` (UTF-8 terminado en NUL válido hasta el siguiente error en ese hilo) y `void synop_clear_last_error(void)`.

| Constante `SynopStatus` | Código | Condición desencadenante | Acción recomendada en el host |
| :--- | :-: | :--- | :--- |
| `SYNOP_OK` | `0` | Llamada exitosa | Leer búferes / handles de salida con seguridad |
| `SYNOP_ERR_NULL_POINTER` | `1` | `NULL` pasado a un puntero requerido o slice no vacío | Corregir marshaling / asignación de búfer en el llamador |
| `SYNOP_ERR_INVALID_ARG` | `2` | Forma, rango, dialecto o JSON malformado | Mostrar `synop_last_error_utf8` al usuario |
| `SYNOP_ERR_NON_FINITE` | `3` | `NaN` o `+/-Inf` rechazado en entrada finita / frontera matemática | Inspeccionar entradas previas o usar entrada `MaskSafe` |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4` | Violación escalar de dominio (`PositiveF32`, `UnitIntervalF32`, `LogProbF32`) | Acotar/validar el hiperparámetro antes de la llamada FFI |
| `SYNOP_ERR_COMPUTE` | `5` | Error de ejecución en kernel o HAL | Revisar `synop_numeric_status_snapshot` y el texto de error |
| `SYNOP_ERR_RL` | `6` | Fallo en entrenador RL, búfer de rollout o callback de entorno | Comprobar código de retorno del callback y dimensiones del entorno |
| `SYNOP_ERR_PANIC` | `255` | Pánico de Rust atrapado en la frontera `PanicFirewall` | Registrar reporte de error; el proceso host sigue vivo |

### Bloqueo de tamaño POD en 4 capas (179 estructuras)

| Capa de verificación | Mecanismo exacto | Ejemplos de tamaños POD bloqueados |
| :--- | :--- | :--- |
| **Rust (`crates/synop-ffi`)** | `const _: () = assert!(core::mem::size_of::<T>() == N);` | `SynopNumericStatusInfo` = `12B` · `ErrorSlot` = `1032B` |
| **C99 / C++20 (`cpp/include/synop/`)** | `SYNOP_STATIC_ASSERT(sizeof(T) == N, ...)` | `SynopHubCertSummary` = `32B` · `SynopGrpoLossResult` = `40B` |
| **C# / Unity (`csharp/SynOP.Tests/`)** | Aserciones `Unsafe.SizeOf<T>()` (`netstandard2.1` + `net8.0`) | `SynopEquivalenceReport` = `48B` (los 179 PODs) |
| **Java 23 Panama (`jvm/synop-java/`)** | Aserciones `MemoryLayout.byteSize()` | Los 179 `StructLayout` verificados contra cabeceras C99 |

### Reglas de propiedad y ejemplo mínimo en C99

- **Rechazo físico de NULL**: Todo puntero pasa por `NonNull::new`; `NULL` devuelve `SYNOP_ERR_NULL_POINTER`.
- **Cadenas UTF-8 propiedad de Rust**: Libere cada asignación `char** out_*` con `synop_string_free(char* ptr)` — nunca con `free()` del host.
- **Handles opacos de 8 bytes**: Libere `SynopTensorHandle*`, `SynopSyncVecEnvHandle*`, handles de entrenadores y monitores de diagnóstico con su `*_free` emparejado (`NULL` es un no-op seguro).

```c
#include <stdio.h>
#include "synop/synop_c.h"
#include "synop/synop_c_translate.h"

int main(void) {
    char* dialects_json = NULL;
    SynopStatus st = synop_translate_supported_dialects_json(&dialects_json);
    if (st != SYNOP_OK) {
        size_t err_len = 0;
        const char* msg = synop_last_error_utf8(&err_len);
        fprintf(stderr, "SynOP error %u: %.*s\n", st, (int)err_len, msg);
        return 1;
    }
    printf("Dialects: %s\n", dialects_json);
    synop_string_free(dialects_json);
    return 0;
}
```
:::

:::details Comandos completos de verificación CI políglota
Ejecute localmente las 6 compuertas antes de publicar una versión o cambiar cualquier símbolo/POD C99 (mantenga `CUDA_VISIBLE_DEVICES=` siempre que haya ejecuciones activas en GPU):

```bash
# 1. SSOT schema drift gate & Rust core + FFI crates
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-ffi -p synop-translate

# 2. C99 (-pedantic) & C++20 (-fno-exceptions -fno-rtti) + UE5 macro-pollution tests
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build
ctest --test-dir cpp/build --output-on-failure

# 3. Python (zero-dep .venv)
CUDA_VISIBLE_DEVICES= uv run pytest

# 4. TypeScript (Node-API v9 + strict tsc)
CUDA_VISIBLE_DEVICES= cargo build -p synop-node --release
SYNOP_PROFILE=release node ts/scripts/stage-native.mjs
(cd ts && npm run build && npm test)

# 5. C# / .NET / Unity (netstandard2.1 + net8.0 + Unsafe.SizeOf POD checks)
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln -c Release

# 6. Java 23 Panama FFM + Kotlin Multiplatform (jvmMain + androidMain -Werror)
(cd jvm && ./gradlew :synop-java:test :synop-kmp:jvmTest :synop-kmp:compileDebugKotlinAndroid)
```
:::
