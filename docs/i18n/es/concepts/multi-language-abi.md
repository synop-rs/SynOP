# Soporte multilenguaje y ABI entre lenguajes

:::tldr
- **Objetivo (soporte multilenguaje)** | En lugar de reescribir el núcleo del motor de deep learning 6 veces (una por lenguaje), **un único núcleo Rust se comparte con el mismo rendimiento y comportamiento en 6 lenguajes de desarrollo: Python, TypeScript, C99/C++20, C#/Unity, Java 23/Kotlin y Rust**.
- **Solución (ABI C99 entre lenguajes)** | Se adopta como frontera intermedia una **ABI C99 pura** (`libsynop_ffi`, `1,798` símbolos), común denominador de todos los lenguajes, y sobre ella se colocan `ffi_guard` (cortafuegos de pánicos `catch_unwind`), un `ErrorSlot` TLS `!needs_drop` de `1032B` y **verificación de tamaño POD en 4 capas** (`180` estructuras) para bloquear de raíz caídas y corrupción de memoria entre lenguajes.
- **Ecosistema compatible** | Python (`PyO3`, investigación y entrenamiento) · TypeScript (`Node-API v9`, web/servidor) · C99/C++20 (`-fno-exceptions -fno-rtti`, Unreal/embebidos) · C# (`netstandard2.1` + IL2CPP, Unity) · Java 23 (`Panama FFM`)/Kotlin (backends Android/iOS).
:::

---

## 1. ¿Por qué usar una ABI entre lenguajes para el soporte multilenguaje?

Los modelos de IA suelen investigarse en Python, pero en producción se ejecutan en **entornos de lenguajes distintos**: servidores web (TypeScript), motores de juego (C++/Unreal, C#/Unity), backends empresariales y móviles (Java/Kotlin, Android/iOS) o runtimes de sistema (Rust/C).

El enfoque más común consiste en reimplementar el motor para cada lenguaje, pero eso provoca divergencias numéricas entre lenguajes y multiplica por 6 el coste de mantenimiento. SynOP adopta la estrategia contraria: **implementar un único núcleo en Rust y colocar al frente una «ABI entre lenguajes (especificación C99)» que todos los lenguajes comprenden de manera idéntica**.

```mermaid
flowchart TD
    CORE["Núcleo único SynOP en Rust (22 crates: cálculo, entrenamiento, distribución, servicio, diagnóstico)"]:::copper
    ABI["Solución: frontera común ABI C99 entre lenguajes (libsynop_ffi: 1,798 símbolos + 180 POD)"]:::teal
    FW["Seguridad de frontera: PanicFirewall + ErrorSlot de 1032B + verificación POD en 4 capas"]:::slate
    PY["Python (enlace directo PyO3): investigación, entrenamiento, Jupyter"]:::copper
    TS["TypeScript (enlace directo Node-API v9): web y servidores API"]:::copper
    CPP["C99 / C++20: Unreal, embebidos y sistemas"]:::teal
    CS["C# / .NET / Unity (IL2CPP): juegos y escritorio"]:::teal
    JVM["Java 23 (Panama FFM) / Kotlin: backend y Android/iOS"]:::teal

    CORE --> ABI
    ABI --> FW
    CORE --> PY
    CORE --> TS
    FW --> CPP
    FW --> CS
    FW --> JVM
```

Este diagrama resume toda la estrategia multilenguaje de SynOP:
- **Python (`PyO3`) y TypeScript (`Node-API v9`)** se conectan directamente al núcleo Rust mediante interfaces de extensión nativa.
- **C99/C++20, C#/Unity y Java 23/Kotlin** invocan ese mismo núcleo a través de la **ABI C99 común (`libsynop_ffi`)**.
- En las siguientes secciones se explica el funcionamiento concreto del **cortafuegos (`PanicFirewall`) y la verificación POD en 4 capas** que SynOP construyó para que esta ABI entre lenguajes no falle en producción.

---

## 2. Términos clave previos

- **ABI (*Application Binary Interface*)**: No se refiere a los nombres de función (API), sino al contrato binario compilado que define **en qué registros se pasan los argumentos, en qué desplazamiento en bytes reside cada campo de una estructura y quién libera la memoria**. El layout interno de los tipos Rust puede variar entre versiones del compilador y no debe exponerse directamente al exterior.
- **FFI (*Foreign Function Interface*)**: Puente que permite a lenguajes como Python, C#, Java o C++ invocar directamente funciones de una biblioteca compartida nativa (`libsynop_ffi.so` / `.dll` / `.dylib`).
- **Desenrollado de pila (*Stack Unwinding*) y comportamiento indefinido (UB)**: Proceso mediante el cual, al ocurrir un pánico en Rust, se recorre la pila en reversa ejecutando destructores. Si ese desenrollado cruza la frontera `extern "C"`, los runtimes de C/JVM/CLR no pueden interpretar los marcos de pila de Rust y se produce **comportamiento indefinido (caída inmediata o corrupción de memoria)**.
- **POD (*Plain Old Data*, layout fijo `#[repr(C)]`)**: Estructura de datos simple sin constructores, destructores ni indirección por punteros (`!needs_drop`), con **tamaño en bytes fijo y disposición de campos según reglas C**, de modo que C#, Java y C++ puedan leerla byte a byte de manera idéntica.
- **TLS (*Thread-Local Storage*) y seguridad ante `dlclose`**: Búfer global de errores independiente por hilo. Si contiene objetos con destructor como un `String` en heap, cuando el host descarga la biblioteca con `dlclose()` y el hilo termina después, se **ejecuta código de destructor ya desmapeado** causando un *segfault*.
- **Manejador opaco (*Opaque Handle*)**: Puntero de 8 bytes (`SynopTensorHandle*`, etc.) que oculta la definición interna de la estructura Rust. El host no toca el interior y mantiene la seguridad de memoria invocando exclusivamente las funciones de creación, operación y liberación provistas (`synop_*_free`).

---

## 3. Problemas que ocurren y cómo los resuelve SynOP

Al desplegar un motor de deep learning multilenguaje en producción (p. ej., motores de juego Unity/Unreal, backends JVM o servidores Python/Node), los accidentes en la frontera suelen producirse por cuatro vías:

1. **Fuga de pánicos**: Si un `unwrap()` o un pánico por acceso fuera de límites atraviesa un marco `extern "C"`, el proceso host completo muere de forma irrecuperable.
2. **Punteros NULL y slices inválidos**: Si el GC o el código no administrado del host pasa un puntero NULL o una longitud inválida y se desreferencia sin validar, ocurre un *segfault* inmediato.
3. **Caída posterior a `dlclose` / `FreeLibrary`**: Al recargar plugins en caliente, el destructor de un objeto TLS de error en heap se ejecuta tardíamente y salta a una dirección de memoria ya liberada.
4. **Desalineación silenciosa de relleno (*padding*)**: Si tan solo una capa entre cabecera C, `[StructLayout]` en C# o `MemoryLayout` en Java difiere en 4 bytes de relleno, los campos se mezclan sin emitir error y contaminan los valores numéricos.

SynOP bloquea de raíz estos riesgos mediante `crates/synop-ffi/src/firewall.rs` y el **bloqueo de layout en 4 capas en tiempo de compilación y prueba**:
- Envuelve todo punto de entrada `extern "C"` en `ffi_guard` (`catch_unwind`), traduciendo cualquier pánico al código de estado `SYNOP_ERR_PANIC` (`255`).
- Valida `NonNull`, slices y finitud, rechazando NULL con `SYNOP_ERR_NULL_POINTER` (`1`) y `NaN`/`±Inf` con `SYNOP_ERR_NON_FINITE` (`3`).
- `ErrorSlot` es una estructura `Copy` de `1032B` inicializable en `const` (`code: u32`, `len: u32`, `msg: [u8; 1024]`) que demuestra en tiempo de compilación `!needs_drop::<ErrorSlot>()`, eliminando los fallos por `dlclose`.
- Toma `SYNOP_SCHEMA_ABI_VERSION` de `synop-opschema` como única fuente de verdad (SSOT) y verifica `size_of` / `_Static_assert` / `Unsafe.SizeOf` / `byteSize()` en las **4 capas: Rust → C99/C++20 → C# → Java 23 Panama**.

---

## 4. Arquitectura principal

:::cards
- **`ffi_guard` (`PanicFirewall`)** | Atrapa todo pánico o `Err` de Rust mediante `catch_unwind(AssertUnwindSafe(f))` y lo convierte en un `SynopStatus` (`u32`) de ancho fijo
- **`ErrorSlot` `!needs_drop` de `1032B`** | `code: u32` + `len: u32` + `msg: [u8; 1024]` (hasta `1023B` + NUL). 0 llamadas a destructores durante `dlclose`/`FreeLibrary`
- **Guardias de entrada y manejadores opacos de 8B** | `require_non_null` y `require_slice` rechazan NULL y devuelven un `&[]` seguro sin desreferenciar cuando la longitud es `0`; `synop_*_free` es un *no-op* seguro ante NULL
- **Bloqueo de layout POD en 4 capas** | Rust `size_of`/`!needs_drop` → C99 `_Static_assert` y C++20 `static_assert` → C# `Unsafe.SizeOf<T>()` → Java 23 `ValueLayout` y `byteSize()`
:::

```mermaid
flowchart TD
    SSOT["Única fuente de verdad: synop-opschema (SCHEMA_ABI_VERSION)"]:::copper
    L1["Capa 1 Rust (synop-ffi): aserciones en compilación size_of y !needs_drop"]:::teal
    L2["Capa 2 C99 / C++20 (cpp/include): _Static_assert / static_assert"]:::teal
    L3["Capa 3 C# / .NET / Unity: verificación unitaria Unsafe.SizeOf<T>()"]:::teal
    L4["Capa 4 Java 23 Panama / Kotlin: verificación structLayout y byteSize()"]:::teal
    NAT["Python (PyO3) y TypeScript (Node-API v9): enlace directo a ABI Rust"]:::copper

    SSOT --> L1
    L1 --> L2
    L2 --> L3
    L2 --> L4
    SSOT --> NAT
```

---

## 5. Diferencia frente a enfoques tradicionales

:::compare
- **`extern "C"` sin protección y TLS en heap** | Un pánico en Rust cruza la frontera causando UB y terminando de golpe el proceso. Sin validación de punteros crudos, el host JVM/CLR/Python sufre *segfault*, y el destructor TLS en heap provoca caídas tras `dlclose`.
- **`PanicFirewall` + verificación POD en 4 capas de SynOP** | Todas las llamadas pasan por `ffi_guard` y guardias `NonNull` devolviendo un `SynopStatus` estructurado. El TLS `!needs_drop` de `1032B` hace seguro a `dlclose`, y cualquier desajuste de relleno o tamaño falla de inmediato en compilación o pruebas.
:::

---

## 6. Flujo de ejecución y mapeo en 6 lenguajes de desarrollo

:::steps
1. **Bloqueo de layout en Rust (Capa 1)**: Cada estructura POD `#[repr(C)]` fija su tamaño y ausencia de destructor en compilación mediante `const _: () = { assert!(size_of::<T>() == N); assert!(!needs_drop::<T>()); };`.
2. **Validación en cabeceras C99 / C++20 (Capa 2)**: `SYNOP_STATIC_ASSERT` en `generated/include/synop_abi.h` y `static_assert` de C++20 fuerzan la coincidencia exacta de tamaños y desplazamientos de cada campo (compatible con `-fno-exceptions -fno-rtti`).
3. **Validación en runtimes administrados (Capas 3 y 4)**: C# valida las estructuras *blittable* con `Unsafe.SizeOf<T>()`, y Java 23 Panama comprueba el tamaño en bytes mediante `MemoryLayout.structLayout(...)` + `byteSize()` antes de cualquier *downcall*.
4. **Protocolo de llamada protegida en ejecución**: Cuando el host invoca una función `extern "C"`, `ffi_guard` limpia el `ErrorSlot` del hilo, ejecuta la lógica y ante error o pánico devuelve `SynopStatus`; el host lee luego el mensaje diagnóstico UTF-8 con `synop_last_error_utf8(&len)`.
5. **Paridad en 6 lenguajes de desarrollo**: Los `1,798` símbolos C99 y `180` POD fijos operan con el mismo contrato de códigos de estado y errores en **Rust, Python (`synop`), TypeScript (`synop-node`), C99/C++20, C#/Unity y Java 23/Kotlin**.
:::

```mermaid
sequenceDiagram
    autonumber
    participant Host as Host (C / C++ / C# / Java)
    participant Firewall as PanicFirewall (ffi_guard)
    participant Core as RustCore (synop-*)
    participant TLS as ErrorSlotTLS (1032B Copy)

    Host->>Firewall: Llamada extern C (puntero crudo, escalar)
    Firewall->>TLS: clear_last_error() -> ErrorSlot::EMPTY
    Firewall->>Core: catch_unwind(AssertUnwindSafe(f))
    alt Éxito normal
        Core-->>Firewall: Ok(())
        Firewall-->>Host: SYNOP_OK (0)
    else NULL / no finito / error de operación
        Core-->>Firewall: Err((code, msg))
        Firewall->>TLS: set_last_error(code, msg[..1023] + NUL)
        Firewall-->>Host: SynopStatus (1..6)
        Host->>TLS: synop_last_error_utf8(&len)
    else Pánico Rust capturado
        Core-->>Firewall: Err(panic payload)
        Firewall->>TLS: set_last_error(255, panic message)
        Firewall-->>Host: SYNOP_ERR_PANIC (255)
        Host->>TLS: synop_last_error_utf8(&len)
    end
```

---

## 7. Limitaciones actuales y precauciones

- **Perfil de compilación `panic = "abort"`**: El `catch_unwind` de `ffi_guard` únicamente captura pánicos con `panic = "unwind"` (valor por defecto). Si el perfil *release* se cambia a `panic = "abort"`, un pánico terminará inmediatamente el proceso sin devolver `SYNOP_ERR_PANIC`.
- **Longitud y vigencia del mensaje de error**: Al ser `ErrorSlot` de `1032B` fijos, cualquier mensaje UTF-8 mayor a `1023B` se trunca al final. Además, el puntero devuelto por `synop_last_error_utf8` solo es válido **hasta que ocurra el siguiente error FFI en el mismo hilo**, por lo que debe copiarse en el lado del host si se desea conservar.
- **Propiedad de los búferes del host**: `require_slice`/`require_slice_mut` solo garantizan seguridad frente a NULL y longitud `0`. Asegurar que el puntero apunte realmente a `len` elementos de memoria válida y libre de carreras de datos entre hilos es responsabilidad contractual del lenguaje llamador (C/C++/C#/Java).

---

:::details Especificación de implementación (códigos `SynopStatus`, `ErrorSlot` y POD fijos representativos)

| Símbolo / Estructura | Valor / Tamaño | Alineación / Regla | Origen / Capa de verificación |
| :--- | :--- | :--- | :--- |
| `SYNOP_OK` | `0u` | Retorno normal | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_NULL_POINTER` | `1u` | Rechazo de NULL en `NonNull::new` | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_INVALID_ARG` | `2u` | Índice, forma o capacidad de búfer fuera de rango | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_NON_FINITE` | `3u` | `NaN` / `±Inf` en entradas de dominio o tensor | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4u` | `DomainScalarError::OutOfDomain` | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_COMPUTE` | `5u` | Mapeo general de `ComputeError` | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_RL` | `6u` | Error RL con la característica `framework` activa | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_PANIC` | `255u` | Captura mediante `catch_unwind` en `ffi_guard` | `firewall.rs`, `synop_c.h` |
| `ErrorSlot` | `1032 B` | `Copy`, `!needs_drop`, máximo `1023B` + NUL | `firewall.rs` |
| `SynopDeviceHandle` | `8 B` | `kind: u32` + `id: u32` | `generated/include/synop_abi.h` |
| `SynopNumericStatusInfo` | `12 B` | `align(4)`; dos `u32` + cuatro banderas `u8` | Verificado en 4 capas |
| `SynopVisionBox4` | `16 B` | POD de caja delimitadora `!needs_drop` | `vision.rs`, `synop_c_vision.h` |
| `SynopGrpoLossResult` | `40 B` | `align(8)`; cinco métricas `f64` | Verificado en 4 capas |
| `SynopServeSamplingParams` | `48 B` | POD de configuración de muestreo | Verificado en 4 capas |
| `SynopTensorShapeSpec` | `72 B` | `dims[8]` (`i64`) + `rank: u8` + `_pad[7]` | `generated/include/synop_abi.h` |
| `SynopRlFlowGrpoConfig` | `80 B` | POD de configuración del entrenador Flow-GRPO | `rl_trainers.rs` |
| `SynopVisionLayerCatalog` | `128 B` | Tabla de tamaños de capas de visión `!needs_drop` | `vision.rs`, `synop_c_vision.h` |
| `SynopTensorMetaInfo` | `184 B` | Instantánea POD de metadatos de tensor | `tensor.rs`, `synop_c_tensor.h` |
| `SynopModelCardInfo` | `208 B` | POD resumen de tarjeta de modelo | `model.rs`, `synop_c_model.h` |
:::
