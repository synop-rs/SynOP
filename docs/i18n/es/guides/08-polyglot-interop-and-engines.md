# 08 — Interoperabilidad nativa políglota y motores de videojuegos / móvil

SynOP expone su núcleo puro en Rust de cómputo, seguridad numérica, diagnóstico, RL y transpilador central a través de **6 lenguajes anfitriones** y **4 plataformas de despliegue de videojuegos y móvil** a partir de un único motor nativo compilado, con **cero `Python.h`**, **cero cabeceras C++ de V8**, **cero dependencia en tiempo de ejecución de `msvcp140`** y **100% de paridad en símbolos y disposición de PODs**.

Este manual recorre el cortafuegos de ABI C99 en el corazón de SynOP, seguido de instrucciones paso a paso de compilación, ciclo de vida de memoria, manejo de errores, callbacks, empaquetado y solución de problemas para cada lenguaje y motor soportado.

---

## 1. Matriz completa de paridad en 6 lenguajes + 4 motores

| Lenguaje / Plataforma | Crate / Directorio de bindings | ABI / Transporte | Símbolos / PODs | Entrenadores RL activos | Diagnóstico y traducción |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Rust** | `synop` + 21 crates | API directa en Rust | API nativa de 22 crates | 20 / 20 | Completo |
| **Python** | `src/python/` + `python/synop/` | `PyO3 0.23` + `maturin` | 18 crates completos + `translate` | 20 / 20 | Completo + HTML Jupyter + Reescritor AST |
| **TypeScript / JS** | `crates/synop-node` + `ts/` | Node-API v9 en C puro (`napi-rs`) | 18 crates completos + `Symbol.dispose` | 20 / 20 | Completo (22 ops N-API de traducción) |
| **C99 y C++20** | `crates/synop-ffi` + `cpp/` | `libsynop_ffi` en C99 puro | **1,759 / 1,759** · **179 / 179** PODs | 20 / 20 | Completo (20 ops C99 de traducción) |
| **Unreal Engine 5.3+** | `unreal/Plugins/SynOP/` | C++20 `-fno-exceptions -fno-rtti` + división UHT | **1,759 / 1,759** + `USynopVecEnvComponent` | 20 / 20 | Completo |
| **C# / .NET / Unity** | `csharp/` + `unity/Packages/com.synop.runtime/` | P/Invoke (`netstandard2.1` + `net8.0`, IL2CPP `__Internal`) | **1,759 / 1,759** · **179 / 179** `Unsafe.SizeOf` | 20 / 20 | Completo (`SynopTranslationHub`) |
| **Java 23 (escritorio/servidor)** | `jvm/synop-java` | JDK 23 Panama FFM (`MethodHandle` + `Linker.upcallStub`) | **1,759 / 1,759** · **179 / 179** `StructLayout` | 20 / 20 | Completo (`SynopTranslate`) |
| **Android (Java 17 / Kotlin)** | `jvm/synop-jni` + `jvm/synop-android` | JNI C99 + `DirectByteBuffer` + `JavaVM` `GlobalRef` | **74 / 74** paridad JNI + AAR | Puente activo `SyncVecEnv` | Núcleo + respaldo KMP |
| **Kotlin Multiplatform e iOS** | `jvm/synop-kmp` + `ios/` | KMP `commonMain`/`jvmMain`/`androidMain`/`iosMain` + `cinterop` | API KMP unificada + `SynOPFFI.xcframework` | API KMP unificada | Completo (`SynopTranslateKmp`) |

```mermaid
flowchart LR
    CORE["Núcleo SynOP en Rust puro (22 crates)"] --> PY["PyO3 0.23<br/>Python (.venv / torch)"]
    CORE --> NAPI["Node-API v9<br/>TypeScript (@synop-rs/synop)"]
    CORE --> FFI["Cortafuegos ABI C99 puro<br/>libsynop_ffi (cdylib + staticlib)<br/>1,759 símbolos · 179 PODs"]

    FFI --> CPP["C99 y C++20<br/>(-fno-exceptions -fno-rtti)"]
    CPP --> UE5["Unreal Engine 5.3+<br/>SynOP.uplugin"]
    FFI --> CS["C# / .NET 8 y netstandard2.1<br/>Unity UPM (Mono + IL2CPP)"]
    FFI --> JAVA["Java 23 Panama FFM<br/>(jvm/synop-java)"]
    FFI --> JNI["Android ART JNI + AAR<br/>(jvm/synop-jni / synop-android)"]
    FFI --> IOS["iOS XCFramework<br/>(cinterop + libsynop_ffi.a)"]
    JAVA & JNI & IOS --> KMP["Kotlin Multiplatform<br/>(jvm/synop-kmp commonMain)"]
```

---

## 2. Inmersión profunda en el cortafuegos ABI C99 puro (`crates/synop-ffi`)

`libsynop_ffi` (compilada simultáneamente como `cdylib` y `staticlib`) es el único binario nativo que respalda a C99, C++20, Unreal Engine 5, C#/.NET, Unity IL2CPP, Java 23 Panama FFM, Android JNI e iOS `cinterop`. Tres garantías de ingeniería innegociables la hacen segura dentro de motores de videojuegos, JVMs y entornos sandbox móviles.

### 2.1 `PanicFirewall` y ranura TLS de error segura ante `dlclose` (`crates/synop-ffi/src/firewall.rs`)

Desenrollar un pánico de Rust a través de `extern "C"` constituye Comportamiento Indefinido inmediato. Cada uno de los **1,759** símbolos C exportados se ejecuta dentro de `ffi_guard(...)`:

1. **Limpiar y atrapar**: Limpia la ranura de error del hilo invocador y ejecuta el cuerpo FFI dentro de `std::panic::catch_unwind(AssertUnwindSafe(...))`.
2. **`SynopStatus` de ancho fijo (`uint32_t`)**: Mapea `Ok(())`, errores de dominio, punteros NULL, flotantes no finitos y pánicos capturados a códigos de estado deterministas:
   - `SYNOP_OK = 0` · `SYNOP_ERR_NULL_POINTER = 1` · `SYNOP_ERR_INVALID_ARG = 2` · `SYNOP_ERR_NON_FINITE = 3` · `SYNOP_ERR_OUT_OF_DOMAIN = 4` · `SYNOP_ERR_COMPUTE = 5` · `SYNOP_ERR_RL = 6` · `SYNOP_ERR_PANIC = 255`.
3. **Búfer TLS `Copy` de 1032 bytes seguro ante `dlclose`**: El contexto de error reside en una estructura `#[repr(C)]` `Copy` (`!needs_drop`, verificada en compilación con `size_of::<ErrorSlot>() == 1032`: `code: u32`, `len: u32`, `msg: [u8; 1024]`). Como no se ejecuta ningún destructor TLS al finalizar un hilo worker, descargar dinámicamente `libsynop_ffi.so` mediante `dlclose`/`FreeLibrary` (recarga en caliente de Unreal Editor, recarga de dominio de Unity Editor) nunca provoca fallos de segmentación.
4. **Símbolos C99 de inspección de errores**:
   - `SynopStatus synop_last_error_code(void)` — devuelve el último código de estado del hilo.
   - `const char* synop_last_error_utf8(size_t* out_len)` — devuelve un puntero a un mensaje de diagnóstico UTF-8 terminado en NUL válido hasta el siguiente error FFI en ese hilo (los bindings de alto nivel lo exponen como `.message` / `ErrorInfo`).
   - `void synop_clear_last_error(void)` — limpia la ranura de error del hilo invocador.

| Constante `SynopStatus` | Código | Condición de disparo | Acción recomendada del anfitrión |
| :--- | :-: | :--- | :--- |
| `SYNOP_OK` | `0` | Llamada exitosa | Leer búferes / handles de salida con seguridad |
| `SYNOP_ERR_NULL_POINTER` | `1` | Se pasó `NULL` a un puntero obligatorio o porción no vacía | Corregir el marshaling / asignación de búfer del invocador |
| `SYNOP_ERR_INVALID_ARG` | `2` | Forma, rango, nombre de dialecto incorrectos o JSON malformado | Mostrar `synop_last_error_utf8` al usuario |
| `SYNOP_ERR_NON_FINITE` | `3` | `NaN` o `±Inf` rechazados en la frontera finita o matemática | Inspeccionar entradas aguas arriba o usar ingreso `MaskSafe` |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4` | Violación de escalar de dominio (`PositiveF32`, `UnitIntervalF32`, `LogProbF32`) | Recortar/validar el hiperparámetro antes de la llamada FFI |
| `SYNOP_ERR_COMPUTE` | `5` | Error de ejecución de kernel o HAL | Inspeccionar `synop_numeric_status_snapshot` y el texto del error |
| `SYNOP_ERR_RL` | `6` | Fallo del entrenador RL, búfer de rollout o callback de entorno | Comprobar código de retorno del callback y dimensiones del entorno |
| `SYNOP_ERR_PANIC` | `255` | Pánico de Rust atrapado en la frontera `PanicFirewall` | Registrar reporte de error; el proceso anfitrión sigue vivo y seguro |

### 2.2 Verificación de disposición de PODs en cuatro capas

Todas las **179** estructuras POD `#[repr(C)]` tienen el tamaño bloqueado simultáneamente en cuatro lenguajes para que cualquier deriva de campo o alineación falle en tiempo de compilación o pruebas:

| Capa de verificación | Mecanismo exacto | Ejemplos de tamaños POD bloqueados |
| :--- | :--- | :--- |
| **Rust (`crates/synop-ffi`)** | `const _: () = assert!(core::mem::size_of::<T>() == N);` | `SynopNumericStatusInfo` = `12B` · `ErrorSlot` = `1032B` |
| **C99 / C++20 (`cpp/include/synop/`)** | `SYNOP_STATIC_ASSERT(sizeof(T) == N, ...)` | `SynopHubCertSummary` = `32B` · `SynopGrpoLossResult` = `40B` |
| **C# / Unity (`csharp/SynOP.Tests/`)** | Aserciones `Unsafe.SizeOf<T>()` (`netstandard2.1` + `net8.0`) | `SynopEquivalenceReport` = `48B` (los 179 PODs) |
| **Java 23 Panama (`jvm/synop-java/`)** | Aserciones `MemoryLayout.byteSize()` | Los 179 `StructLayout` verificados contra las cabeceras C99 |

### 2.3 Propiedad de memoria y contrato de limpieza determinista

- **Rechazo físico de NULL**: Cada parámetro puntero pasa por `NonNull::new` antes de desreferenciarse; `NULL` devuelve limpiamente `SYNOP_ERR_NULL_POINTER`.
- **Cadenas UTF-8 propiedad de Rust**: Toda cadena `char** out_*` asignada por Rust **debe** liberarse mediante `synop_string_free(char* ptr)`, nunca con el `free()` del anfitrión.
- **Handles opacos de 8 bytes**: Cada handle opaco (`SynopTensorHandle*`, `SynopSyncVecEnvHandle*`, handles de entrenadores, monitores de diagnóstico) se libera mediante su función emparejada `*_free` (`NULL` es una operación inocua segura):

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
    synop_string_free(dialects_json); /* Always release Rust heap strings via synop_string_free */
    return 0;
}
```

---

## 3. Guía paso a paso por lenguaje y motor de videojuegos / móvil

### 3.1 Python (`PyO3 0.23` + `maturin`)

- **Compilación e instalación**:
  ```bash
  CUDA_VISIBLE_DEVICES= uv run maturin develop --release
  ```
- **Gestión del GIL e interoperabilidad con 33 DTypes**: Los puntos de entrada de Rust intensivos en cómputo liberan el GIL de Python (`py.allow_threads(...)`), permitiendo que workers Python multihilo escalen a través de los núcleos. `Tensor.tolist()` y la entrada de búferes admiten los **33 DTypes de SynOP** (`F32`, `F64`, `F16`, `BF16`, `FP8`, enteros y formatos cuantizados) con estricta validación de finitud.
- **Núcleo sin dependencias frente a integración ML en vivo**:
  - El entorno `.venv` sin dependencias ejecuta el **100% de SynOP** —cómputo central, diagnósticos, los 20 entrenadores RL, el hub canónico `synop.translate`, `HubOracle` y `SourceRewriter`— sin `torch` ni `transformers`.
  - Instalar `torch` y `transformers` habilita las puertas de paridad en vivo `verify_pytorch_equivalence` y `verify_huggingface_live`.
  ```python
  import synop
  from synop import translate as st

  t = synop.Tensor.from_f32_finite([1.0, 2.0, 3.0, 4.0], [2, 2])
  assert t.tolist() == [[1.0, 2.0], [3.0, 4.0]]  # Supports all 33 SynOP DTypes
  dialects = st.supported_dialects()             # Zero external ML deps required
  ```
- **Ciclo de vida de memoria y errores**: Los envoltorios `#[pyclass]` de PyO3 vinculan las liberaciones nativas de `Arc`/box de Rust a la finalización de objetos de Python; los errores de Rust se traducen a excepciones tipadas de Python (`ValueError`, `RuntimeError`) sin fallos de segmentación crudos.
- **Errores frecuentes**:
  - Nunca mezcles `pip install` dentro de un entorno gestionado por `uv`; utiliza siempre `uv run maturin develop`.
  - Antepón `CUDA_VISIBLE_DEVICES=` a los comandos de prueba en CPU cuando haya un entrenamiento GPU activo en la misma máquina.

### 3.2 TypeScript / JavaScript (`@synop-rs/synop`, Node-API v9)

- **Compilación y preparación nativa**:
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-node --release
  SYNOP_PROFILE=release node ts/scripts/stage-native.mjs
  cd ts && npm run build && npm test
  ```
  `ts/scripts/stage-native.mjs` copia `target/<profile>/libsynop_node.{so,dylib,dll}` a `ts/synop_node.node` y copia `generated/ts/synop_opschema.ts` a `ts/src/_opschema_generated.ts`.
- **`Float32Array` sin copias y TC39 `using` / `Symbol.dispose`**: Las APIs numéricas aceptan y devuelven `Float32Array` directamente sobre búferes de arreglos tipados Node-API v9 (cero acoplamiento a cabeceras C++ de V8). Cada handle nativo (`Tensor`, monitores de diagnóstico, entrenadores RL) implementa `[Symbol.dispose]()` para liberación determinista fuera del heap:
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
- **Manejo de errores y tipado**: Todos los fallos de `SynopStatus` lanzan objetos estándar `Error` de JS con el mensaje de diagnóstico de Rust; todo el paquete pasa `tsc --noEmit` estricto.
- **Errores frecuentes**:
  - No referencies un handle `using` tras salir de su bloque (o después de llamar a `.dispose()`); SynOP protege contra use-after-free y lanza una excepción de inmediato.
  - Pasa `SYNOP_PROFILE=release` a `stage-native.mjs` para binarios release (por defecto usa `debug`).

### 3.3 C99 y C++20 (`cpp/include/synop/`)

- **Compilación e integración con CMake**:
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
  cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
  cmake --build cpp/build && ctest --test-dir cpp/build --output-on-failure
  ```
  Intégralo en cualquier proyecto CMake:
  ```cmake
  target_include_directories(my_app PRIVATE ${SYNOP_ROOT}/cpp/include ${SYNOP_ROOT}/generated/include)
  target_link_libraries(my_app PRIVATE ${SYNOP_ROOT}/target/release/libsynop_ffi.so)
  ```
- **RAII bajo `-fno-exceptions -fno-rtti`, `Expected<T>` y `TypedTensor` de cero bytes**:
  - Todas las cabeceras C99 pasan `gcc -std=c99 -Wall -Wextra -Werror -pedantic`; todas las cabeceras C++20 pasan `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`.
  - Cada handle (`synop::Tensor`, `synop::translate::OwnedCString`) es un envoltorio RAII de 8 bytes solo movible (move-only).
  - Las funciones falibles devuelven `synop::Expected<T>` (valor `T` o un `synop::ErrorInfo` fijo de 288 bytes poblado mediante `synop_last_error_utf8`).
  - `synop::TypedTensor<FiniteState | MaskSafeState | UnverifiedState>` codifica la seguridad numérica en tiempo de compilación con **0 bytes de sobrecarga en tiempo de ejecución** (`sizeof(TypedTensor<S>) == 8`):
  ```cpp
  #include "synop/tensor.hpp"

  auto logits = synop::TypedTensor<synop::FiniteState>::from_f32_finite(raw_logits, dims);
  auto mask   = synop::TypedTensor<synop::MaskSafeState>::causal_mask_f32(seq_len);
  if (!logits || !mask) {
      std::fprintf(stderr, "SynOP error %u: %s\n", logits.error().code, logits.error().message);
  }
  ```
- **Errores frecuentes**: Nunca permitas que excepciones C++ se desenrollen fuera de callbacks C pasados a `libsynop_ffi`; marca los callbacks como `noexcept` y devuelve un código de error `SynopStatus`.

### 3.4 Unreal Engine 5.3+ (`unreal/Plugins/SynOP/`)

- **Higiene de macros**: `CoreMinimal.h` de Unreal y `Windows.h` definen 15 macros notoriamente invasivas (`check`, `verify`, `ensure`, `checkf`, `TEXT`, `PI`, `TRUE`, `FALSE`, `ERROR`, `near`, `far`, `small`, `interface`, `min`, `max`). `cpp/tests/ue5_adapter_test.cpp` compila y ejecuta las 4 cabeceras del plugin UE5 con todas y cada una de esas macros predefinidas antes de su inclusión.
- **División limpia para UHT (`Source/SynOPRuntime/Public/`)**:
  - `SynopVecEnvBridge.h`: `synop::unreal::ISynopVecEnvHandler` y `FSynopVecEnvBridge` en C++20 puro (compila de forma independiente sin Unreal Header Tool; ejecuta callbacks sincrónicamente en el hilo de juego/simulación sin hilos ocultos).
  - `SynopVecEnvComponent.h`: `UCLASS()` de nivel superior `USynopVecEnvComponent : public UActorComponent, public synop::unreal::ISynopVecEnvHandler` listo para actores Blueprint/C++:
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
          // Step Unreal simulation on game thread and fill OutObs + reward/terminated/truncated
          return synop::rl::EnvStepOutput{/*reward=*/1.0f, /*terminated=*/false, /*truncated=*/false};
      }
  };
  ```
- **Empaquetado e instalación**:
  ```bash
  # Validates SynOP.uplugin, builds synop-ffi (release), stages C/C++20 headers + synop_abi.h + native libs
  CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh
  # Optional flags: --skip-rust (re-stage existing libs) | --debug (stage target/debug)
  ```
  El script puebla `unreal/Plugins/SynOP/Source/ThirdParty/SynOPFFI/` (`Include/synop/`, `GeneratedInclude/synop_abi.h`, `Lib/`). Copia `unreal/Plugins/SynOP/` en `<YourUE5Project>/Plugins/SynOP/`, habilita `"SynOP"` en tu `.uproject` y regenera los archivos de proyecto de Visual Studio / Rider / Xcode.
- **Errores frecuentes**: Mantén siempre `*.generated.h` como el último `#include` en cabeceras UHT y deja que `EndPlay()` llame a `Bridge.Shutdown()` antes de finalizar PIE (Play-In-Editor).

### 3.5 C# / .NET (`netstandard2.1` + `net8.0`) y Unity UPM (`com.synop.runtime`)

- **Doble destino y enlazado IL2CPP AOT**:
  - Compila limpiamente tanto para `netstandard2.1` (C# 9.0, Unity 2021.3+ Mono e IL2CPP AOT) como para `.NET 8.0`.
  - `SynopNativeLib.LibName` selecciona automáticamente `[DllImport("__Internal")]` bajo `(UNITY_IOS || UNITY_TVOS || UNITY_VISIONOS || UNITY_WEBGL) && !UNITY_EDITOR` (enlazando estáticamente `libsynop_ffi.a` dentro de la compilación IL2CPP) y `"synop_ffi"` en el resto de plataformas.
- **Callbacks seguros para IL2CPP y `Span<float>` / `NativeArray<float>` con cero GC**:
  - Cada callback de RL o diagnóstico se enruta a través de trampolines estáticos `[AOT.MonoPInvokeCallback(typeof(...))]` emparejados con fijación de contexto `GCHandle` (cero emisión JIT en tiempo de ejecución; `GCHandle.Free()` se ejecuta automáticamente dentro de `drop_fn`).
  - Subclasifica `SynopVecEnvBehaviour` (`Runtime/Unity/SynopVecEnvBehaviour.cs`) para entornos RL listos para usar en Unity, o utiliza `SynopUnityExtensions` (`#if UNITY_5_3_OR_NEWER`) para transferencias `NativeArray<float>` con Burst/Jobs y cero asignaciones en el GC:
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

  // Zero-GC Unity NativeArray<float> round-trip (Unity Jobs / Burst friendly)
  using var obsTensor = SynopUnityExtensions.FromNativeArrayFinite(nativeObs, stackalloc long[] { 1, 8 }).Unwrap();
  obsTensor.CopyF32ToNativeArray(nativeOut);
  ```
- **Empaquetado e instalación en Unity**:
  ```bash
  # Checks zero .asmdef same-directory collisions, builds synop-ffi + SynOP.dll, stages into UPM
  CUDA_VISIBLE_DEVICES= ./scripts/pack_unity_upm.sh
  # Optional flags: --skip-rust | --skip-dotnet | --debug
  ```
  En Unity Package Manager, haz clic en **Add package from disk…** y elige `unity/Packages/com.synop.runtime/package.json`.
- **Errores frecuentes**: Nunca pases una lambda de instancia directamente como puntero a función nativo bajo IL2CPP; mantén los scripts exclusivos de Unity dentro de `Runtime/Unity/` (con `SynOP.Unity.asmdef`) para evitar colisiones de `.asmdef` con `SynOP.dll`.

### 3.6 Java 23 Panama FFM (`jvm/synop-java`)

- **Compilación y pruebas**:
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
  cd jvm && ./gradlew :synop-java:test
  ```
- **Arquitectura sin JNI y ciclo de vida determinista**:
  - Vincula los **1,759** símbolos C99 y **179** `StructLayout` directamente mediante `java.lang.foreign.Linker`, `MethodHandle` y `MemorySegment`, sin código repetitivo JNI en C.
  - Las llamadas de corta duración asignan dentro de `try (Arena arena = Arena.ofConfined())` y liberan las cadenas del heap de Rust mediante `synop_string_free` en bloques `finally`.
  - `SyncVecEnv` fija los callbacks `Linker.upcallStub` en un `Arena.ofShared()` de su propiedad. Al ejecutar `close()`, **libera primero el handle nativo de Rust** (de modo que Rust invoque `drop_fn` mientras los stubs upcall siguen siendo válidos) y **después** cierra el `Arena` de callbacks:
  ```java
  // 1. Live RL SyncVecEnv with Linker.upcallStub callbacks
  try (SyncVecEnv env = SyncVecEnv.create(4, 8, 2, resetFn, stepFn).unwrap()) {
      VecEnvStepResult step = env.step(actions).unwrap();
      System.out.println("rewards=" + step.rewards().length);
  }

  // 2. Central Hub Transpiler (uses Arena.ofConfined() + synop_string_free internally)
  SynopResult<String> dialects = SynopTranslate.supportedDialectsJson();
  if (!dialects.isOk()) {
      throw new IllegalStateException("SynOP FFI error: " + dialects.error().message());
  }
  ```
- **Errores frecuentes**: Pasa `--enable-native-access=ALL-UNNAMED` en JDK 23+; nunca cierres un `Arena` compartido de callbacks antes de cerrar el handle nativo propietario.

### 3.7 Android ART JNI y AAR (`jvm/synop-jni`, `jvm/synop-android`)

- **Por qué JNI en Android**: Android ART apunta a Java 17 y no incluye Panama FFM de JDK 23. `jvm/synop-jni` envuelve `libsynop_ffi.so` con un puente JNI compacto en C99 (**74 / 74** métodos de paridad):
  - **`DirectByteBuffer` sin copias**: Utiliza `ByteBuffer.allocateDirect(...).order(ByteOrder.nativeOrder())` (`GetDirectBufferAddress`) para intercambiar flotantes sin copias de arreglos por paso.
  - **Puente activo `SyncVecEnv` con `JavaVM` + `GlobalRef`**: `SynopJniBridge` adjunta un `GlobalRef` JNI a tu `SynopEnvCallback` (`onReset`, `onStep`) y lo libera limpiamente cuando se libera el handle nativo del entorno:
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
- **Empaquetado del AAR de Android**:
  ```bash
  # Prerequisites: ANDROID_NDK_HOME set, rustup targets aarch64-linux-android + x86_64-linux-android, `cargo install cargo-ndk`
  ./scripts/pack_android_aar.sh                 # Builds arm64-v8a + x86_64 (API 26) -> jvm/synop-android/src/main/jniLibs/
  cd jvm && ./gradlew :synop-android:assembleRelease
  ```
- **Errores frecuentes**: `ByteBuffer.allocate(...)` respaldado en heap falla al extraer la dirección directa —usa siempre `allocateDirect(...)`—; pasa `--arm64-only` a `pack_android_aar.sh` para compilaciones más rápidas en dispositivo y cierra `SyncVecEnv` en `Activity.onDestroy`.

### 3.8 Kotlin Multiplatform e iOS (`jvm/synop-kmp`, `ios/`)

- **Arquitectura `expect` / `actual` de `commonMain`**:
  `jvm/synop-kmp/src/commonMain/kotlin/rs/synop/kmp/` declara una única API compartida en Kotlin (`SynopTranslateKmp`, tensores, diagnósticos, RL) implementada por tres plataformas `actual`:
  - `jvmMain` → delega en `:synop-java` (Java 23 Panama FFM).
  - `androidMain` → delega en `:synop-jni` + kernels puros en Kotlin de disposición/equivalencia para `SynopTranslateKmp`.
  - `iosMain` → enlaza `libsynop_ffi.a` + las 18 cabeceras ISO C99 (`cpp/include/synop/synop_c*.h`) directamente mediante `cinterop` de Kotlin/Native.
  ```kotlin
  // Shared commonMain code — compiles identically for JVM, Android, and iOS
  val receipt = SynopTranslateKmp.transpileHfConfig(configJson, targetDialect = "pytorch")
  val transposed = SynopTranslateKmp.transpose2dF32(weights, rows = 32, cols = 16)
  ```
- **Empaquetado de `SynOPFFI.xcframework` (requiere macOS + Xcode)**:
  ```bash
  # Prerequisites: macOS Xcode (`xcodebuild`), rustup targets aarch64-apple-ios & aarch64-apple-ios-sim
  ./scripts/pack_ios_xcframework.sh
  # Outputs: ios/build/SynOPFFI.xcframework (device arm64 + simulator arm64 + ios/module.modulemap)
  ```
- **Errores frecuentes**: `xcodebuild -create-xcframework` solo se ejecuta en macOS (la CI en Linux compila y verifica `jvmMain` y `androidMain` con `kotlinc -Werror`); envuelve los objetos Kotlin pasados a callbacks C de `iosMain` con `kotlinx.cinterop.StableRef.create(obj)` y libéralos en `drop_fn`.

---

## 4. Generación de código de esquema de operadores SSOT en 6 lenguajes (`synop-xtask`)

Los 6 lenguajes anfitriones permanecen sincronizados con una única Fuente Única de Verdad —`synop-opschema::CORE_OP_TABLE` y `SCHEMA_ABI_VERSION`— mediante `crates/synop-xtask`. Nunca edites manualmente los archivos bajo `generated/`.

### Flujo de trabajo paso a paso para añadir un nuevo operador

1. **Registra el operador una sola vez** en `crates/synop-opschema/` (`CORE_OP_TABLE`), incrementando `SCHEMA_ABI_VERSION` si cambia la disposición binaria.
2. **Ejecuta el generador de 6 lenguajes**:
   ```bash
   CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen
   ```
   Esto regenera atómicamente los artefactos de esquema en los 6 lenguajes:
   - `generated/include/synop_abi.h` — C99, C++20, Unreal Engine 5, iOS `cinterop`
   - `generated/python/synop_opschema.py` — Python
   - `generated/ts/synop_opschema.ts` — TypeScript (sincronizado a `ts/src/_opschema_generated.ts` por `stage-native.mjs`)
   - `generated/csharp/SynopOpSchema.g.cs` — C# / .NET / Unity UPM
   - `generated/java/SynopOpSchema.java` — Java 23 / Android JNI
   - `generated/kotlin/SynopOpSchema.kt` — Kotlin Multiplatform
3. **Actualiza los paquetes de motores preparados**: Ejecuta `node ts/scripts/stage-native.mjs`, `./scripts/pack_unreal_plugin.sh` y `./scripts/pack_unity_upm.sh` según corresponda.
4. **Verifica cero deriva (puerta de CI)**:
   ```bash
   CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
   ```
   Si cualquier archivo de esquema generado diverge de `CORE_OP_TABLE`, `--check` sale inmediatamente con código distinto de cero antes de ejecutar las suites de pruebas de los lenguajes dependientes.

---

## 5. Lista de verificación políglota de extremo a extremo

Antes de publicar una versión o modificar cualquier símbolo/POD C99, ejecuta localmente la suite completa de verificación políglota (manteniendo `CUDA_VISIBLE_DEVICES=` cuando haya ejecuciones de GPU activas):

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

Cada capa valida exactamente el mismo núcleo Rust compilado, por lo que cuando las seis puertas pasan, cuentas con paridad de extremo a extremo en ABI, disposición, seguridad de memoria y exactitud numérica en escritorio, servidor, web, Unreal Engine 5, Unity, Android e iOS.
