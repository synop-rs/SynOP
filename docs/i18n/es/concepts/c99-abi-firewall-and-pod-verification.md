# ¿Qué son el cortafuegos ABI C99 y la verificación POD de 4 capas?

:::tldr
- **Objetivo** | Comprender cómo `libsynop_ffi` bloquea el desenrollado de pila (*unwind*) de Rust, atrapa punteros `NULL` y entradas no finitas, y bloquea la disposición en bytes de los structs en 6 lenguajes.
- **Pipeline** | `Host Call` -> `ffi_guard` (`catch_unwind`) -> `NonNull` / Verificación de dominio -> `Rust Core` -> `ErrorSlot` TLS de 1032B
- **Garantía** | Cero pánicos a través de la ABI, TLS `!needs_drop` seguro frente a `dlclose` y 4 capas de verificación de tamaño POD en compilación/pruebas sobre `SYNOP_SCHEMA_ABI_VERSION 0x00010300`.
:::

---

## 1. ¿Qué es el cortafuegos ABI C99?

El **cortafuegos ABI C99** es la capa frontera en `crates/synop-ffi` que aísla los internos de Rust detrás de una superficie pura `extern "C"` (`libsynop_ffi.so` / `libsynop_ffi.a`). Ningún pánico de Rust, `Result` ni puntero ancho (*fat pointer*) cruza jamás esta frontera.

Cada función exportada envuelve su cuerpo en `ffi_guard`, devuelve un `SynopStatus` (`u32`) de ancho fijo y guarda diagnósticos UTF-8 en un `ErrorSlot` local al hilo (*thread-local*). Los hosts inspeccionan los fallos mediante `synop_last_error_code()` y `synop_last_error_utf8(out_len)`.

:::cards
@card [FIREWALL] `ffi_guard` (`PanicFirewall`)
Ejecuta clausuras dentro de `catch_unwind(AssertUnwindSafe(f))` y limpia los errores previos del hilo al entrar. Convierte cargas de pánico `&str` o `String` en `SYNOP_ERR_PANIC` (`255`).

@card [TLS] `ErrorSlot` `Copy` de 1032B
Almacena `code: u32`, `len: u32` y `msg: [u8; 1024]` con un terminador NUL limitado a 1023 bytes. Comprueba `!needs_drop::<ErrorSlot>()` para que `dlclose` y `FreeLibrary` nunca ejecuten destructores de heap.

@card [INGRESS] Comprobaciones de punteros y slices `NonNull`
`require_non_null`, `require_non_null_mut`, `require_slice` y `require_slice_mut` rechazan punteros `NULL` con `SYNOP_ERR_NULL_POINTER` (`1`). Los slices de longitud cero devuelven `&[]` de forma segura sin desreferenciar.

@card [RAII] Handles opacos de 8B
`SynopTensorHandle` cruza hacia C como un puntero opaco de 8 bytes respaldado por `Box::into_raw`. Tanto `synop_tensor_free` como `synop_string_free` son operaciones nulas seguras frente a `NULL`, equivalentes al `free` de C.
:::

```mermaid
flowchart TD
    subgraph SSOT["Fuente única de verdad (synop-opschema)"]
        ABI["SCHEMA_ABI_VERSION = 0x00010300<br/>63 ops principales + contratos #[repr(C)] fijos"]:::copper
    end

    subgraph LOCK["Bloqueo de disposición POD en 4 capas para 6 lenguajes"]
        L1["Capa 1: Rust (crates/synop-ffi)<br/>307 size_of + 106 asserts !needs_drop"]:::teal
        L2["Capa 2: C99 / C++20 (cpp/include)<br/>179 SYNOP_STATIC_ASSERT + 255 static_assert"]:::teal
        L3["Capa 3: C# / .NET / Unity (csharp)<br/>189 aserciones Unsafe.SizeOf&lt;T&gt;()"]:::teal
        L4["Capa 4: Java 23 Panama / Kotlin (jvm)<br/>180 structLayout + 183 comprobaciones byteSize()"]:::teal
        NATIVE["Python (PyO3) &amp; TypeScript (napi-rs)<br/>ABI directa de Rust + tablas SSOT compartidas"]:::copper
    end

    ABI --> L1
    L1 --> L2
    L2 --> L3
    L2 --> L4
    ABI --> NATIVE
```

---

## 2. Por qué un `extern "C"` sin protección falla en producción

En Rust, desenrollar un pánico a través de un marco `extern "C"` es comportamiento indefinido (UB). Los compiladores dirigidos a C99, C++20 (`-fno-exceptions -fno-rtti`), .NET o la JVM no pueden interpretar los marcos de pila de Rust.

Los búferes de error locales al hilo conllevan un segundo riesgo cuando las bibliotecas se descargan dinámicamente mediante `dlclose` o `FreeLibrary`. Si una ranura TLS guarda un `String` en heap con destructor, la finalización del hilo tras descargar la biblioteca puede saltar a código no mapeado.

:::compare
@col bad `extern "C"` sin protección y TLS en heap
- Un pánico dentro de Rust se desenrolla a través de `extern "C"`, causando UB o el aborto inmediato del proceso.
- Desreferenciar punteros crudos sin validar provoca *segfault* en los runtimes host (JVM, CLR, Python, C++).
- Los búferes TLS `String` en heap registran destructores que pueden fallar tras `dlclose`/`FreeLibrary`.
- La deriva silenciosa en el tamaño de los structs corrompe campos entre lenguajes cuando una cabecera olvida el relleno (*padding*).

@col good `PanicFirewall` + `ErrorSlot` TLS `!needs_drop` de 1032B
- `ffi_guard` atrapa cada pánico y `Err` dentro de `catch_unwind`, devolviendo un `SynopStatus` de tipo `u32`.
- Las guardas `NonNull` convierten todo puntero o slice `NULL` en `SYNOP_ERR_NULL_POINTER` (`1`).
- `ErrorSlot` se inicializa con `const`, es `Copy`, ocupa `1032` bytes y demuestra `!needs_drop` en tiempo de compilación.
- Cuatro capas de verificación detectan cualquier desajuste de tamaño o alineación al compilar o probar.
:::

---

## 3. Trazando una llamada FFI protegida y el bloqueo POD de 4 capas

Toda llamada FFI sigue un protocolo determinista sobre la ranura de error. `ffi_guard` limpia el `ErrorSlot` local al hilo del llamador antes de entrar en Rust, asegurando que nunca se filtren mensajes obsoletos entre llamadas.

El búfer auxiliar `LAST_ERROR_BUF` (`UnsafeCell<[u8; 1024]>`) conserva de forma síncrona los bytes UTF-8 copiados y terminados en NUL en el mismo hilo. Los punteros devueltos por `synop_last_error_utf8` permanecen válidos hasta el siguiente error FFI en ese hilo.

```mermaid
sequenceDiagram
    autonumber
    participant Host as Host (C / C++ / C# / Java)
    participant Firewall as PanicFirewall (ffi_guard)
    participant Core as RustCore (synop-compute / rl)
    participant TLS as ErrorSlotTLS (1032B Copy)

    Host->>Firewall: llamada extern "C" (punteros crudos, escalares)
    Firewall->>TLS: clear_last_error() -> ErrorSlot::EMPTY
    Firewall->>Core: catch_unwind(AssertUnwindSafe(f))
    alt Éxito normal
        Core-->>Firewall: Ok(())
        Firewall-->>Host: SYNOP_OK (0)
    else NULL / no finito / error de cómputo
        Core-->>Firewall: Err((code, msg))
        Firewall->>TLS: set_last_error(code, msg[..1023] + NUL)
        Firewall-->>Host: SynopStatus (1..6)
        Host->>TLS: synop_last_error_utf8(&amp;len)
    else Pánico de Rust atrapado
        Core-->>Firewall: Err(carga de pánico)
        Firewall->>TLS: set_last_error(255, "Rust panic caught...")
        Firewall-->>Host: SYNOP_ERR_PANIC (255)
        Host->>TLS: synop_last_error_utf8(&amp;len)
    end
```

:::steps
#### 1. Bloquear las disposiciones de Rust con `size_of` y `!needs_drop`
Cada struct POD `#[repr(C)]` en `crates/synop-ffi/src/*.rs` incluye comprobaciones `const _: () = { assert!(core::mem::size_of::<T>() == N); assert!(!core::mem::needs_drop::<T>()); };`. El crate aplica actualmente **307** aserciones `size_of` y **106** aserciones `!needs_drop` en tiempo de compilación.

#### 2. Replicar disposiciones en `_Static_assert` de C99 y `static_assert` de C++20
`generated/include/synop_abi.h` define `SYNOP_STATIC_ASSERT(cond, msg)` como `_Static_assert` en C99 y `static_assert` en C++20. Las cabeceras bajo `cpp/include/` aplican **179** comprobaciones `SYNOP_STATIC_ASSERT` más **255** comprobaciones `static_assert` en envoltorios C++20.

#### 3. Verificar structs C# *blittable* con `Unsafe.SizeOf<T>()`
Los structs administrados de P/Invoke en `csharp/` no pueden ejecutar aserciones del preprocesador de C. Las pruebas unitarias como `Stage0SmokeTests.cs` ejecutan **189** comprobaciones `Unsafe.SizeOf<T>()` frente a los conteos exactos en bytes de C99.

#### 4. Imponer disposiciones de Java 23 Panama mediante `ValueLayout` y `byteSize()`
`jvm/synop-java/src/main/java/rs/synop/nativeabi/*.java` declara **180** definiciones `MemoryLayout.structLayout(...)` construidas a partir de primitivas explícitas `ValueLayout.*`. Las pruebas JUnit verifican **183** igualdades exactas de `byteSize()` antes de invocar manejadores *downcall*.
:::

---

## 4. Referencia de `SynopStatus` y POD de disposición fija

:::details Todos los códigos `SynopStatus` y ejemplos verificados de POD de disposición fija
| Símbolo / Struct | Valor / Tamaño | Alineación / Regla | Fuente / Capa de verificación |
| :--- | :--- | :--- | :--- |
| `SYNOP_OK` | `0u` | Retorno limpio | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_NULL_POINTER` | `1u` | Rechazado por `NonNull::new` | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_INVALID_ARG` | `2u` | Índice, forma o capacidad de búfer fuera de rango | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_NON_FINITE` | `3u` | `NaN` o `±Inf` en la entrada de dominio/tensor | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4u` | `DomainScalarError::OutOfDomain` | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_COMPUTE` | `5u` | Mapeo de respaldo para `ComputeError` | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_RL` | `6u` | Errores RL de `framework` activados por feature | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_PANIC` | `255u` | Atrapado por `catch_unwind` en `ffi_guard` | `firewall.rs`, `synop_c.h` |
| `ErrorSlot` | `1032 B` | `Copy`, `!needs_drop`, mensaje máx. 1023B + NUL | `firewall.rs` (`size_of`, `!needs_drop`) |
| `SynopDeviceHandle` | `8 B` | `kind: u32` + `id: u32` | `generated/include/synop_abi.h` |
| `SynopNumericStatusInfo` | `12 B` | `align(4)`; 2 `u32` + 4 banderas `u8` | `synop_c.h`, C# `Unsafe.SizeOf`, Java `ValueLayout` |
| `SynopVisionBox4` | `16 B` | POD de caja delimitadora `!needs_drop` | `vision.rs`, `synop_c_vision.h` |
| `SynopGrpoLossResult` | `40 B` | `align(8)`; 5 métricas `f64` / `double` | `synop_c.h`, C# `Unsafe.SizeOf`, Java `ValueLayout` |
| `SynopServeSamplingParams` | `48 B` | POD de configuración de muestreo | `serve.rs`, C# `Unsafe.SizeOf`, Java `ValueLayout` |
| `SynopTensorShapeSpec` | `72 B` | `dims[8]` (`i64`) + `rank: u8` + `_pad[7]` | `generated/include/synop_abi.h` |
| `SynopRlFlowGrpoConfig` | `80 B` | POD de configuración del entrenador Flow-GRPO | `rl_trainers.rs` (`size_of`) |
| `SynopVisionLayerCatalog` | `128 B` | Tabla de tamaños de capas de visión `!needs_drop` | `vision.rs`, `synop_c_vision.h` |
| `SynopTensorMetaInfo` | `184 B` | POD de instantánea de metadatos de tensor | `tensor.rs`, `synop_c_tensor.h` |
| `SynopModelCardInfo` | `208 B` | POD de resumen de ficha del modelo | `model.rs`, `synop_c_model.h`, C# `Unsafe.SizeOf` |
:::
