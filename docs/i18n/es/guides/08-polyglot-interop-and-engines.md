# 08 — Interoperabilidad nativa políglota y motores de juegos / móviles

SynOP expone su núcleo en Rust puro en **6 lenguajes anfitriones** y **4 plataformas de despliegue de juegos y móviles** a partir de un único núcleo nativo compilado —con **cero `Python.h`**, **cero cabeceras C++ de V8**, **cero dependencia de ejecución `msvcp140`** y **100% de paridad en símbolos y disposiciones POD**.

---

## 1. Matriz de paridad políglota

| Lenguaje / Plataforma | Crate / Directorio de enlace | ABI / Transporte | Símbolos / PODs | Entrenadores RL activos | Diagnóstico y traducción |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Rust** | `synop` + 21 crates | API directa de Rust | API nativa de 22 crates | 20 / 20 | Completa |
| **Python** | `src/python/` + `python/synop/` | `PyO3 0.23` + `maturin` | 18 crates completos + `translate` | 20 / 20 | Completa + HTML Jupyter + Reescritor AST |
| **TypeScript / JS** | `crates/synop-node` + `ts/` | Node-API v9 en C puro (`napi-rs`) | 18 crates completos + `Symbol.dispose` | 20 / 20 | Completa (22 ops N-API de Translate) |
| **C99 y C++20** | `crates/synop-ffi` + `cpp/` | `libsynop_ffi` en C99 puro | **1,759 / 1,759** · **179 / 179** PODs | 20 / 20 | Completa (20 ops C99 de Translate) |
| **Unreal Engine 5.3+** | `unreal/Plugins/SynOP/` | C++20 `-fno-exceptions -fno-rtti` + separación UHT | **1,759 / 1,759** + `USynopVecEnvComponent` | 20 / 20 | Completa |
| **C# / .NET / Unity** | `csharp/` + `unity/Packages/com.synop.runtime/` | P/Invoke (`netstandard2.1` + `net8.0`, IL2CPP `__Internal`) | **1,759 / 1,759** · **179 / 179** `Unsafe.SizeOf` | 20 / 20 | Completa (`SynopTranslationHub`) |
| **Java 23 (Escritorio/Servidor)** | `jvm/synop-java` | JDK 23 Panama FFM (`MethodHandle` + `Linker.upcallStub`) | **1,759 / 1,759** · **179 / 179** `StructLayout` | 20 / 20 | Completa (`SynopTranslate`) |
| **Android (Java 17 / Kotlin)** | `jvm/synop-jni` + `jvm/synop-android` | C99 JNI + `DirectByteBuffer` + `JavaVM` `GlobalRef` | **74 / 74** paridad JNI + AAR | Puente activo `SyncVecEnv` | Núcleo + respaldo KMP |
| **Kotlin Multiplatform e iOS** | `jvm/synop-kmp` + `ios/` | KMP `commonMain`/`jvmMain`/`androidMain`/`iosMain` + `cinterop` | API KMP unificada + `SynOPFFI.xcframework` | API KMP unificada | Completa (`SynopTranslateKmp`) |

---

## 2. Cortafuegos ABI en C99 puro (`crates/synop-ffi`)

`libsynop_ffi` (`cdylib` + `staticlib`) actúa como la base binaria única para C, C++20, Unreal Engine 5, C#, Unity IL2CPP, Java 23 Panama FFM, Android JNI e iOS `cinterop`:

- **Cortafuegos de pánicos**: cada punto de entrada `extern "C"` envuelve la ejecución en `catch_unwind`, respaldado por un búfer de errores por hilo de 1032 bytes `Copy` y seguro ante `dlclose` (`synop_last_error_code()`, `synop_last_error_message()`). Los pánicos de Rust nunca se desenrollan a través de FFI.
- **Contratos exactos de disposición POD**: las **179** estructuras POD `#[repr(C)]` se verifican simultáneamente mediante:
  - Rust `const _: () = assert!(size_of::<T>() == ...)`
  - C99/C++20 `STATIC_ASSERT(sizeof(...))` (`cpp/include/synop/synop_c*.h`)
  - C# `Unsafe.SizeOf<T>()` (`csharp/SynOP.Tests/`)
  - Java 23 `MemoryLayout.byteSize()` (`jvm/synop-java/`)
- **RAII en C++20 sin excepciones (`cpp/include/synop/`)**:
  - Compila limpiamente con `-fno-exceptions -fno-rtti` (requisito de Unreal Engine y compilaciones embebidas o de videojuegos).
  - Cada identificador es un envoltorio RAII solo movible de 8 bytes que devuelve `synop::Expected<T, Error>`.
  - Incluye `synop::TypedTensor<FiniteState | MaskSafeState | UnverifiedState>` de cero bytes verificado en tiempo de compilación.

---

## 3. Integraciones con motores de videojuegos

### Unreal Engine 5.3+ (`unreal/Plugins/SynOP/`)
- **Higiene de cabeceras resistente a macros**: probado bajo contaminación simulada de macros de Unreal (`check`, `verify`, `TEXT`, `PI`, `MIN`, `MAX`, `UE_LOG`) en `cpp/tests/ue5_adapter_test.cpp`.
- **Separación limpia para UHT**:
  - `SynopVecEnvBridge.h`: puente C++20 puro (compilable fuera de Unreal Header Tool)
  - `SynopVecEnvComponent.h`: `UCLASS()` `USynopVecEnvComponent` de nivel superior tipo ActorComponent para entornos de RL en Blueprint/C++
- **Empaquetado**:
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
  ./scripts/pack_unreal_plugin.sh
  ```

### Unity (`unity/Packages/com.synop.runtime/`)
- **Objetivo dual**: `netstandard2.1` (C# 9.0, Unity 2021.3+ Mono e IL2CPP AOT) y `.NET 8.0`.
- **Listo para IL2CPP AOT**:
  - iOS y WebGL enlazan `libsynop_ffi.a` (`staticlib`) mediante `[DllImport("__Internal")]`.
  - Todos los callbacks de RL y diagnóstico emplean delegados estáticos `[MonoPInvokeCallback]` + fijación de contexto con `GCHandle` (cero emisión JIT en tiempo de ejecución).
  - Adaptadores sin GC `Span<float>` / `NativeArray<float>` bajo `Runtime/Unity/` (verificados bajo `#define UNITY_5_3_OR_NEWER`).
- **Empaquetado**:
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
  ./scripts/pack_unity_upm.sh
  ```

---

## 4. Integraciones con JVM, Kotlin Multiplatform y móviles

### Java 23 Panama FFM (`jvm/synop-java`)
- Cero código repetitivo de JNI en JVMs de escritorio o servidor: enlaza los **1,759** símbolos C99 directamente mediante `java.lang.foreign.Linker` y `MemorySegment`, con ciclo de vida determinista fuera del heap mediante `Arena` (`AutoCloseable`) y callbacks activos de RL/diagnóstico vía `Linker.upcallStub`.

### Android ART JNI y AAR (`jvm/synop-jni`, `jvm/synop-android`)
- Orientado a Java 17 / Android ART (que no incluye Panama FFM) mediante una capa ligera JNI en C99 (`74 / 74` métodos) que utiliza `DirectByteBuffer` de copia cero y un puente activo de callbacks de RL `SyncVecEnv` con `JavaVM` `GlobalRef`.
- Empaquetado (requiere Android NDK): `./scripts/pack_android_aar.sh`

### Kotlin Multiplatform e iOS (`jvm/synop-kmp`, `ios/`)
- API compartida de Kotlin en `commonMain` respaldada por `jvmMain` (Panama FFM), `androidMain` (JNI) e `iosMain` (`cinterop` de Kotlin/Native contra `synop_c.h` + `libsynop_ffi.a`).
- Empaquetado (requiere Xcode en macOS): `./scripts/pack_ios_xcframework.sh`

---

## 5. Generación de código SSOT del esquema de operadores (`synop-xtask`)

Los 6 lenguajes permanecen sincronizados con `synop-opschema::CORE_OP_TABLE` mediante:

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

Los artefactos generados residen en `generated/` (`python/`, `typescript/`, `cpp/`, `csharp/`, `java/`, `kotlin/`).
