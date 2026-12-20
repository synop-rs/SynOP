# ¿Qué son la PAL del SO y `dlopen` dinámico?

:::tldr
- **Objetivo** | Aprender cómo `synop_hal::pal` aísla las llamadas al SO tras `dlopen`/`dlsym` en ejecución, detecta `fork()` y bloquea ataques de ruta ZIP-slip.
- **Pipeline** | `LibrarySearchPolicy` -> `DynamicLib::open` -> `DriverProbeSpec::probe` -> `SymbolResolver` -> `ForkEpochStamp`
- **Garantía** | Cero enlaces con SDKs de fabricantes en tiempo de compilación, cero secuestro de DLL en el CWD, `dlclose` seguro en liberación según RFC 1857 y `PathNormalizer` de 0 bytes.
:::

---

## 1. ¿Qué es una PAL del SO?

Una **capa de abstracción de plataforma del SO (PAL)** es la delgada frontera entre SynOP y las APIs crudas del sistema operativo. En `synop-hal`, `loader.rs` no contiene ninguna rama `#[cfg(target_os)]` y delega cada llamada del SO a `OsPal` en `backend.rs`.

Esta separación mantiene la carga de controladores, la resolución de símbolos y las comprobaciones de rutas idénticas en Linux, Windows y macOS. Los controladores de GPU ausentes devuelven un valor tipado `DriverProbeResult::NotInstalled` en lugar de abortar el arranque.

:::cards
@card [MODULE 037] `OsPal` & `ForkEpochStamp`
Envuelve `dlopen`/`dlsym`/`dlclose`/`dlerror` de POSIX con cero crates externos. Guarda `(pid: u32, epoch: u64)` en `ForkEpochStamp` para detectar procesos hijos tras `fork()`.

@card [MODULE 040] `DynamicLib` & `RawSymbolPtr`
Posee el `RawLibHandle` mediante RAII y resuelve símbolos como valores `RawSymbolPtr` `!Send + !Sync`. `transmute_fn` verifica tamaño y alineación del puntero a función en tiempo de compilación.

@card [PROBE] `DriverProbeSpec` & `SymbolResolver`
Ejecuta una sonda de apertura única libre de TOCTOU sobre los nombres candidatos específicos del SO. Comprueba los símbolos requeridos y `min_abi_version` antes de mover `Arc<DynamicLib>` dentro de `Found`.

@card [FIREWALL] `PathNormalizer` (ZST de 0B)
Rechaza recorrido de rutas, barras invertidas, dos puntos de unidad, bytes de control, enlaces simbólicos y nombres reservados de Windows (`CON`..`LPT9`). Impone un límite de 4096 bytes para rutas relativas.
:::

```mermaid
flowchart TD
    subgraph UPPER["Capa llamadora (Cero cfg(target_os))"]
        SPEC["DriverProbeSpec::probe()<br/>candidates + required_symbols + min_abi_version"]:::copper
        PATH["Cargador de archivos / plugins<br/>PathNormalizer::join_confined()"]:::copper
    end

    subgraph PAL_MOD["synop_hal::pal (Cortafuegos del SO)"]
        POL["LibrarySearchPolicy<br/>SystemOnly / SystemAndBundled / ExplicitAbsPathOnly"]:::teal
        LIB["DynamicLib + SymbolResolver<br/>RAII RawLibHandle + RawSymbolPtr"]:::teal
        FORK["ForkEpochStamp<br/>pid: u32 + epoch: u64"]:::teal
        OS["OsPal (backend.rs)<br/>POSIX dlopen / dlsym / dlclose"]:::teal
    end

    subgraph OUT["Resultados seguros en ejecución"]
        FOUND["DriverProbeResult::Found<br/>Arc&lt;DynamicLib&gt; + path + abi_version"]
        NONE["DriverProbeResult::NotInstalled<br/>Respaldo limpio a CPU"]
        BAD["DriverProbeResult::IncompatibleAbi<br/>missing_symbol o ABI antigua"]
    end

    SPEC --> POL --> LIB --> OS
    PATH --> OS
    LIB --> FORK
    OS --> FOUND & NONE & BAD
```

---

## 2. Por qué `dlopen` en ejecución supera al enlace de SDK en compilación

El enlace estático o en compilación contra SDKs obliga a cada máquina de compilación a instalar toolkits de fabricantes de varios gigabytes. Peor aún, un binario enlazado contra `libcuda.so.1` falla dentro del enlazador dinámico del SO antes de ejecutar `main()` en equipos solo con CPU.

`dlopen` y `dlsym` en ejecución posponen el descubrimiento de controladores hasta la ejecución. Un único binario en Rust puro se compila sin SDKs de CUDA, ROCm, Vulkan ni TPU y se adapta al silicio disponible al arrancar.

:::compare
@col bad Enlace de SDK del fabricante en compilación
- Exige SDKs de CUDA, ROCm o del fabricante en cada portátil de desarrollo y nodo de CI.
- Necesita binarios o *wheels* separados para CPU, CUDA 12.x y destinos ROCm.
- Un controlador ausente aborta el arranque antes de que corra el manejo de errores de la aplicación.
- Un orden de `dlclose` sin controlar puede descargar bibliotecas compartidas mientras contextos de GPU siguen ejecutándose.

@col good `dlopen` / `dlsym` en ejecución de SynOP (`synop_hal::pal`)
- Compila un único binario sin ningún toolkit SDK de fabricante instalado.
- `DriverProbeSpec::probe()` abre cada candidato una sola vez y devuelve `Found`, `NotInstalled` o `IncompatibleAbi`.
- `LibrarySearchPolicy` bloquea por defecto el secuestro de DLL desde el directorio de trabajo actual (CWD).
- Colocar `_lib: Arc<DynamicLib>` como último campo de la vtable garantiza que los contextos de GPU se destruyan antes de `dlclose` (RFC 1857).
:::

---

## 3. Protegiendo frente a `fork()` y bloqueando ZIP-slip

Dos fallos a nivel de SO corrompen silenciosamente los runtimes de ML: heredar contextos de GPU vivos a través de `fork()` en Unix y extraer archivos de modelo maliciosos fuera del directorio destino.

`multiprocessing` de Python usa `fork()` por defecto en Linux. Un hijo bifurcado copia handles de controlador del padre que ahora pertenecen al proceso incorrecto, causando bloqueos o corrupción de memoria de GPU.

`ForkEpochStamp::current()` toma una instantánea de `(std::process::id(), pid as u64)` al crear un contexto. Llamar a `verify_current()` compara el PID y la época activos, devolviendo `Err((old_epoch, cur_epoch))` si ocurrió un fork.

```mermaid
sequenceDiagram
    autonumber
    participant Parent as Proceso padre (PID 100)
    participant Pal as OsPal / DynamicLib
    participant Child as Worker bifurcado (PID 101)
    participant Zip as PathNormalizer (ZST 0B)

    Parent->>Pal: DynamicLib::open_arc("libcuda.so.1", SystemOnly)
    Pal-->>Parent: Arc&lt;DynamicLib&gt; + ForkEpochStamp(pid=100, epoch=100)
    Parent->>Child: multiprocessing.fork()
    Child->>Pal: stamp.verify_current()
    Pal-->>Child: Err((100, 101)) — handle de GPU obsoleto bloqueado
    Note over Child,Zip: Antes de cargar plugins auxiliares o archivos:
    Child->>Zip: join_confined(base_dir, "../../evil.so")
    Zip-->>Child: Err(LoaderError::PathTraversal)
```

:::steps
#### 1. Imponer `LibrarySearchPolicy` antes de abrir
`DynamicLib::open` rechaza bytes NUL internos (`LoaderError::InteriorNul`). Bajo `ExplicitAbsPathOnly`, los nombres relativos fallan con `LoaderError::PolicyViolation`.

#### 2. Sondear una sola vez para eliminar carreras TOCTOU
`DriverProbeSpec::probe()` llama a `DynamicLib::open_arc`, verifica cada `required_symbol` y ejecuta `abi_probe_fn` sobre ese mismo handle. No ocurre ninguna segunda búsqueda de ruta ni reapertura.

#### 3. Ordenar los campos de la vtable para liberación segura RFC 1857
Rust destruye los campos de un struct del primero al último. Cada `*ApiVTable` almacena `_lib: Arc<DynamicLib>` como su **último** campo para que los handles del controlador caigan antes de `dlclose`.

#### 4. Validar entradas de archivo y rutas explícitas con `PathNormalizer`
`validate_archive_entry` bloquea cadenas vacías, rutas mayores de 4096 bytes, bytes `< 0x20`, `\`, `:`, `/` inicial, `.`, `..`, `.`/` ` finales y nombres reservados de Windows (`CON`–`LPT9`). `join_confined` luego rechaza enlaces simbólicos o puntos de reanálisis existentes (`LoaderError::SymlinkEscape`).
:::

---

## 4. Referencia de API y políticas de seguridad

:::details Matriz de `LibrarySearchPolicy`, `PalError` y `LoaderError`
| Tipo / Variante | Tamaño / Regla | Propósito |
| :--- | :--- | :--- |
| `LibrarySearchPolicy::SystemOnly` | `u8` (`0`) | Carga solo desde rutas de bibliotecas del sistema del SO; bloquea secuestro por CWD. |
| `LibrarySearchPolicy::SystemAndBundled` | `u8` (`1`) | Permite rutas del sistema y directorios auxiliares empaquetados. |
| `LibrarySearchPolicy::ExplicitAbsPathOnly` | `u8` (`2`) | Requiere ruta absoluta canonizada mediante `validate_explicit_library_path`. |
| `RawSymbolPtr` | `#[repr(transparent)] NonNull<c_void>` | Puntero a símbolo `!Send + !Sync`; aserción de tamaño/alineación en compilación en `transmute_fn`. |
| `ForkEpochStamp` | `pid: u32` + `epoch: u64` | Detecta `fork()` cuando `cur.pid != self.pid` o `cur.epoch != self.epoch`. |
| `PathNormalizer` | ZST de `0 B` | Bloquea ZIP-slip (`..`, `\`, `:`, `/` inicial, bytes de control, `CON`–`LPT9`, enlaces simbólicos). |
| `PalError` | `24 B` (`Copy`) | Enum de error a nivel SO: `NotFound`, `SymbolNotFound`, `PermissionDenied`, `InvalidArgument`, `OsRaw`. |
| `LoaderError` | `Display + Error + Send + Sync` | Enum de error del cargador que cubre `LibraryNotFound`, `LoadFailed`, `SymbolNotFound`, `IncompatibleAbi`, `PolicyViolation`, `PathTraversal`, `SymlinkEscape`, `InteriorNul`, `InvalidUtf8Path`. |
:::
