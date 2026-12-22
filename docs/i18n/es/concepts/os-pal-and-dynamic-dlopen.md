# OS PAL y carga dinámica de controladores con `dlopen` en tiempo de ejecución

:::tldr
- **Problema que resuelve** | Vincular directamente SDK de GPU del proveedor en tiempo de compilación rompe la compilación y ejecución en máquinas sin SDK, mientras que `fork()` y rutas de archivos maliciosas provocan fallos en ejecución y vulnerabilidades de seguridad.
- **Ruta de ejecución** | Verificar política de búsqueda -> apertura única (`dlopen`) -> validar símbolos obligatorios y versión de `ABI` -> registrar `ForkEpochStamp` -> validar ruta (`PathNormalizer`)
- **Coste en ejecución** | Tipo de validación de ruta `0 B`; el descubrimiento de controladores se realiza una sola vez al inicializar y, si no hay controlador, devuelve un estado de *fallback* a CPU en lugar de terminar el proceso.
:::

---

## 1. Términos clave que conviene conocer

Antes de entrar en detalle, definimos los términos de sistema operativo y cargador usados en este documento.

- **`OS PAL` (Operating System Platform Abstraction Layer, capa de abstracción del sistema operativo)**: capa delgada que oculta las diferencias entre Linux, Windows y macOS al abrir archivos, cargar bibliotecas y aplicar reglas de ruta detrás de una interfaz común. El código superior invoca las mismas funciones sin ramificaciones condicionales por sistema operativo.
- **Enlazado dinámico y `dlopen` / `dlsym` / `dlclose`**:
  - El **enlazado en tiempo de compilación** vincula de antemano bibliotecas externas como `libcuda.so.1` al construir el programa. Si ese archivo no existe en la máquina de ejecución, el proceso termina antes de ejecutar `main()`.
  - **`dlopen`** es la función del sistema operativo que abre una biblioteca compartida (`.so`/`.dll`/`.dylib`) **en tiempo de ejecución**. **`dlsym`** busca por nombre la dirección de la función deseada en la biblioteca abierta, y **`dlclose`** descarga de memoria la biblioteca una vez terminada su utilización.
- **`ABI` (Application Binary Interface, interfaz binaria de aplicación)**: especificación binaria (nombres de funciones, tamaño de argumentos, disposición de structs y versión) que deben acordar dos piezas de código compilado para invocarse e intercambiar datos. Si la versión del controlador es antigua y la `ABI` no coincide, la memoria puede corromperse inmediatamente al invocar la función.
- **`TOCTOU` (Time-Of-Check to Time-Of-Use)**: condición de carrera en la que el archivo cambia entre el **momento en que se comprueba** su existencia y el **momento en que se abre**. Comprobar los símbolos y la versión directamente sobre el mismo handle abierto una sola vez elimina esa ventana.
- **`fork()`**: llamada al sistema en Linux/Unix que duplica el proceso padre en ejecución para crear un proceso hijo. Es el comportamiento predeterminado de `multiprocessing` en Python; heredar directamente un handle activo de controlador GPU hacia el hijo provoca bloqueos (*hang*) o corrupción de memoria por desajuste de identificador de proceso.
- **Secuestro de `CWD` (Current Working Directory Hijacking)**: técnica que coloca una `libcuda.so` o `foo.dll` falsa en el directorio de trabajo actual para inducir al programa a abrir el archivo malicioso en lugar del controlador legítimo del sistema.
- **Escape de ruta / `ZIP-slip` y enlaces simbólicos (*symlinks*)**: vulnerabilidad en la que un nombre de entrada dentro de un archivo comprimido o complemento incluye saltos a directorios padre (`../../evil.so`) para sobrescribir o leer archivos fuera del directorio permitido. Como un **enlace simbólico** apunta a otra ruta, seguirlo sin validación permite salir del directorio autorizado.
- **`RAII` (Resource Acquisition Is Initialization)**: patrón que abre el recurso al construir el objeto y lo libera automáticamente al final de su vida útil (`Drop`). Reduce omisiones de `dlclose` y errores en el orden de liberación.

---

## 2. El problema y cómo lo resuelve SynOP

Si se enlazan SDK de GPU como CUDA, ROCm o Vulkan en tiempo de compilación, todos los equipos de desarrollo y servidores de CI deben instalar *toolkits* de varios GB. Más grave aún, en un entorno solo con CPU el programa falla inmediatamente con un error del enlazador dinámico antes siquiera de alcanzar el código de manejo de errores.

SynOP aísla las llamadas del sistema operativo dentro de `OsPal` en `synop_hal::pal` y pospone el descubrimiento de archivos de controlador y la carga de símbolos hasta el tiempo de ejecución (`dlopen`/`dlsym`). Al mismo tiempo, mantiene la estabilidad y la seguridad con cuatro reglas:

1. **Restricción de rutas de búsqueda**: de forma predeterminada solo se permiten las rutas de bibliotecas del sistema, bloqueando el secuestro del directorio de trabajo actual (`CWD`).
2. **Sonda de apertura única (*single-open probe*)**: el archivo se abre una sola vez y sobre ese mismo handle se verifican los símbolos obligatorios y la versión mínima de `ABI`, eliminando `TOCTOU`.
3. **Orden de cierre fijo**: la propiedad se estructura para que `dlclose` se ejecute únicamente después de haber limpiado por completo el contexto GPU y las herramientas de trabajo.
4. **Bloqueo de `fork()` y escape de rutas**: el sello de número de proceso (`ForkEpochStamp`) y la normalización de rutas (`PathNormalizer`) rechazan handles heredados tras un fork e intentos de `ZIP-slip`.

---

## 3. Arquitectura principal

:::cards
@card [Capa de SO] `OsPal` (`backend.rs`)
Envuelve las llamadas POSIX `dlopen`/`dlsym`/`dlclose`/`dlerror` sin *crates* externos. El módulo superior (`loader.rs`) no contiene ramificaciones condicionales por sistema operativo (`#[cfg(target_os)]`).

@card [Handles de biblioteca] `DynamicLib` · `RawSymbolPtr`
Posee el handle de biblioteca abierto mediante `RAII` y extrae direcciones de función mediante un puntero de símbolo que prohíbe su transferencia entre hilos. La conversión a puntero de función verifica tamaño y alineación en tiempo de compilación.

@card [Sonda] `DriverProbeSpec` · `SymbolResolver`
Abre cada nombre candidato una sola vez para comprobar la lista de símbolos obligatorios y la versión mínima de `ABI`. El resultado se devuelve como una de tres variantes: `Found`, `NotInstalled` (*fallback* seguro a CPU) o `IncompatibleAbi`.

@card [Cortafuegos de rutas] `PathNormalizer` (`0 B`)
Bloquea saltos a directorios padre (`..`), barras invertidas (`\`), dos puntos de unidad (`:`), caracteres de control, rutas superiores a `4096 B`, escapes por enlace simbólico y nombres reservados de Windows (`CON`–`LPT9`).
:::

```mermaid
flowchart TD
    subgraph UPPER["Capa superior (sin ramificaciones por SO)"]
        SPEC["DriverProbeSpec::probe()<br/>lista de candidatos · símbolos obligatorios · ABI mínima"]:::copper
        PATH["Cargador de archivos / complementos<br/>PathNormalizer::join_confined()"]:::copper
    end

    subgraph PAL_MOD["synop_hal::pal (abstracción de SO · frontera de seguridad)"]
        POL["LibrarySearchPolicy<br/>Política contra secuestro de CWD"]:::teal
        LIB["DynamicLib + SymbolResolver<br/>Handle de apertura única · vida útil RAII"]:::teal
        FORK["ForkEpochStamp<br/>Detección de desajuste PID padre/hijo"]:::teal
        OS["OsPal (backend.rs)<br/>dlopen / dlsym / dlclose"]:::teal
    end

    subgraph OUT["Resultado explícito en tiempo de ejecución"]
        FOUND["Found<br/>Arc&lt;DynamicLib&gt; + ruta + versión ABI"]
        NONE["NotInstalled<br/>Fallback a CPU sin fallo"]
        BAD["IncompatibleAbi<br/>Símbolo ausente o ABI inferior"]
    end

    SPEC --> POL --> LIB --> OS
    PATH --> OS
    LIB --> FORK
    OS --> FOUND & NONE & BAD
```

---

## 4. Diferencia frente al enfoque tradicional

:::compare
@col bad Enlazado directo con SDK del proveedor en compilación
- Exige instalar los SDK de CUDA y ROCm en todos los entornos de desarrollo y ejecutores de CI.
- Obliga a compilar binarios o paquetes separados para solo CPU, cada versión de CUDA y ROCm.
- En máquinas sin controlador, el proceso termina antes de ejecutar el código de manejo de errores.
- Si `dlclose` se llama demasiado pronto, el código GPU en uso se descarga y provoca un fallo crítico.

@col good SynOP `dlopen` / `dlsym` en ejecución (`synop_hal::pal`)
- Se compila como un único binario sin SDK del proveedor.
- Abre cada candidato una sola vez y devuelve `Found`, `NotInstalled` o `IncompatibleAbi` de forma segura en tipos.
- `LibrarySearchPolicy` bloquea por defecto el secuestro de bibliotecas en el directorio de trabajo actual (`CWD`).
- Al colocar `_lib: Arc<DynamicLib>` como último campo del struct vtable, el contexto GPU se libera siempre antes que `dlclose`.
:::

---

## 5. Flujo de detección de `fork()` y bloqueo de escape de rutas

Cuando Python usa el método `fork()` de `multiprocessing`, los handles de controlador GPU abiertos por el padre se copian tal cual al proceso hijo. SynOP registra `(pid, epoch)` en `ForkEpochStamp` al crear el handle y lo compara con el ID del proceso actual mediante `verify_current()` antes de usarlo. Si el valor no coincide, rechaza de inmediato el uso del handle GPU obsoleto.

Además, al abrir un complemento *sidecar* o un archivo de modelo, `PathNormalizer` valida primero las reglas de cadena (`validate_archive_entry`) y a continuación bloquea cualquier escape por enlace simbólico en el sistema de archivos real (`join_confined`).

```mermaid
sequenceDiagram
    autonumber
    participant Parent as Proceso padre (PID 100)
    participant Pal as OsPal / DynamicLib
    participant Child as Hijo tras fork (PID 101)
    participant Guard as PathNormalizer (0 B)

    Parent->>Pal: DynamicLib::open_arc("libcuda.so.1", SystemOnly)
    Pal-->>Parent: Arc&lt;DynamicLib&gt; + ForkEpochStamp(pid=100, epoch=100)
    Parent->>Child: multiprocessing fork()
    Child->>Pal: stamp.verify_current()
    Pal-->>Child: Err((100, 101)) — handle GPU heredado bloqueado
    Note over Child,Guard: Justo antes de cargar un complemento o archivo externo:
    Child->>Guard: join_confined(base_dir, "../../evil.so")
    Guard-->>Child: Err(LoaderError::PathTraversal)
```

:::steps
#### 1. Política de búsqueda y validación de cadena antes de abrir
`DynamicLib::open` rechaza rutas que contengan bytes NUL internos (`\0`) (`LoaderError::InteriorNul`). Con la política `ExplicitAbsPathOnly`, las rutas relativas se bloquean con `LoaderError::PolicyViolation`.

#### 2. Validación de símbolos y `ABI` sobre un handle único
`DriverProbeSpec::probe()` verifica todos los `required_symbol` y `abi_probe_fn` sobre el mismo handle abierto con `DynamicLib::open_arc`. Al no reconsultar ni reabrir la ruta, se evita `TOCTOU`.

#### 3. Disposición de campos para garantizar el orden de `Drop`
Rust libera los campos de un struct en orden de declaración (del primero al último, RFC 1857). Al situar `_lib: Arc<DynamicLib>` como último campo de cada `*ApiVTable`, `dlclose` solo se invoca tras completar la limpieza de los handles GPU dependientes.

#### 4. Doble validación de entradas de archivo y rutas reales
`validate_archive_entry` filtra cadenas vacías, longitudes mayores de `4096 B`, bytes de control (`< 0x20`), `\`, `:`, `/` inicial, `.`, `..`, `.`/espacio final y nombres reservados de Windows (`CON`–`LPT9`); después, `join_confined` rechaza escapes por enlaces simbólicos o puntos de reanálisis (*reparse points*).
:::

---

## 6. Limitaciones y precauciones actuales

- **Método recomendado para multiprocesamiento en Python**: aunque `ForkEpochStamp` impide el uso de handles corruptos tras `fork()`, se recomienda usar el modo de inicio `spawn` cuando varios trabajadores utilizan GPU.
- **Entornos de verificación sin conexión**: en máquinas sin controlador GPU real o con `CUDA_VISIBLE_DEVICES=` vacío, el sistema opera como `NotInstalled` / *fallback* a CPU, por lo que la carga real de controladores CUDA/ROCm solo se confirma en nodos con ese hardware.

---

:::details Especificación de implementación (`LibrarySearchPolicy` · `PalError` · `LoaderError`)
| Tipo / variante | Tamaño / regla | Función |
| :--- | :--- | :--- |
| `LibrarySearchPolicy::SystemOnly` | `u8` (`0`) | Carga solo desde rutas de biblioteca del SO para bloquear el secuestro de `CWD`. |
| `LibrarySearchPolicy::SystemAndBundled` | `u8` (`1`) | Permite rutas del sistema y el directorio *sidecar* empaquetado. |
| `LibrarySearchPolicy::ExplicitAbsPathOnly` | `u8` (`2`) | Solo permite rutas absolutas que pasen `validate_explicit_library_path`. |
| `RawSymbolPtr` | `#[repr(transparent)] NonNull<c_void>` | Puntero de símbolo `!Send + !Sync`; `transmute_fn` verifica tamaño y alineación en compilación. |
| `ForkEpochStamp` | `pid: u32` + `epoch: u64` | Detecta `fork()` si `cur.pid != self.pid` o `cur.epoch != self.epoch`. |
| `PathNormalizer` | `0 B` ZST | Bloquea `ZIP-slip`, recorrido de rutas, escape de enlaces simbólicos, bytes de control y `CON`–`LPT9`. |
| `PalError` | `24 B` (`Copy`) | `NotFound`, `SymbolNotFound`, `PermissionDenied`, `InvalidArgument`, `OsRaw`. |
| `LoaderError` | `Display + Error + Send + Sync` | `LibraryNotFound`, `LoadFailed`, `SymbolNotFound`, `IncompatibleAbi`, `PolicyViolation`, `PathTraversal`, `SymlinkEscape`, `InteriorNul`, `InvalidUtf8Path`. |
:::
