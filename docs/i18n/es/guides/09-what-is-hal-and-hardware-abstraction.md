# 09 — ¿Qué es HAL? Arquitectura de la capa de abstracción de hardware

:::tldr
- **Objetivo** | Comprender qué es una capa de abstracción de hardware (HAL), por qué los frameworks de deep learning fallan sin ella y cómo `synop-hal` ejecuta un único binario en CPU, CUDA, ROCm, Metal, Vulkan, TPU y NPUs personalizadas.
- **Orden** | `OS PAL (dlopen)` -> `Probe ISA / GPU` -> `DeviceBacking (non-null)` -> `ExecutionStream` -> `Kernel Launch`
- **Garantía** | Cero enlace en tiempo de compilación con SDKs de fabricantes, eliminación física de `NULL` (`DeviceAddr(NonZeroU64)`) y descubrimiento de controladores en tiempo de ejecución seguro frente a `fork()`.
:::

---

## 1. ¿Qué es HAL (Hardware Abstraction Layer)?

Una **capa de abstracción de hardware (HAL)** es la delgada frontera de Capa 0 entre tu código de aprendizaje automático y el silicio físico (CPUs, GPUs NVIDIA, GPUs AMD, Apple Silicon, GPUs Vulkan, Google TPUs y NPUs personalizadas).

Sin un HAL, cada operación tensorial (`matmul`, `softmax`, `rmsnorm`) tendría que incrustar llamadas C específicas del fabricante (`cuLaunchKernel`, `hipModuleLaunchKernel`, `MTLComputeCommandEncoder`). Con `synop-hal`, las capas superiores (`synop-compute`, `synop-nn`, `synop-serve`, `synop-framework`) se comunican con cuatro traits estables — `HardwareDevice`, `DeviceBuffer`, `ExecutionStream` y `CompiledKernel` — mientras que el HAL gestiona por debajo el descubrimiento de controladores, las direcciones de memoria y el despacho.

:::cards
@card [LAYER 0A] `synop_hal::pal` (Cortafuegos del SO)
Carga bibliotecas compartidas (`libcuda.so.1`, `libamdhip64.so`, `libvulkan.so.1`, `libtpu.so`) mediante `dlopen`/`dlsym` en tiempo de ejecución. También impone `ForkEpochStamp`, el CSPRNG del SO y `PathNormalizer` a prueba de ZIP-slip.

@card [LAYER 0B] `synop_hal::core` (Contrato Cero-NULL)
Define `DeviceAddr(NonZeroU64)`, `DeviceBacking::{Empty, Allocated}`, `HalEventToken` de 24 B, `LaunchGrid` de 36 B, `GpuArchProfile` y los 4 traits de dispositivo compatibles con `dyn`.

@card [LAYER 0C] `synop_hal::cpu` (Motor SIMD y BLIS)
Sondea la ISA de CPU en tiempo de ejecución (AVX2+FMA+F16C / NEON), configura el `DenormalGuard` MXCSR, gestiona `NumaSlabAllocator` con Linux THP y ejecuta `blis_gemm_f32` multinúcleo 6x16 y GEMV cuantizado.

@card [LAYER 0D] `synop_hal::accel` (6 Backends + OOT/NPU)
CUDA, ROCm/HIP, Apple Metal, Vulkan 1.3 Compute y Google TPU/PJRT cargados en tiempo de ejecución, además de `HalDeviceRegistry` para plugins NPU fuera del árbol (OOT).
:::

```mermaid
flowchart TD
    subgraph APP["Pila superior de SynOP (independiente del hardware)"]
        UP["synop-compute / synop-nn / synop-serve / synop-framework<br/>Invoca HardwareDevice, DeviceBuffer, ExecutionStream"]:::copper
    end

    subgraph HAL_CORE["Capa 0 — synop-hal Core y OS PAL"]
        CORE["synop_hal::core<br/>DeviceAddr(NonZeroU64) + DeviceBacking + LaunchGrid 36 B"]:::teal
        PAL["synop_hal::pal<br/>dlopen / dlsym + ForkEpochStamp + PathNormalizer"]:::teal
    end

    subgraph SILICON["Backends de hardware cargados en ejecución (cero SDK en compilación)"]
        CPU["Motor CPU<br/>AVX2+FMA / BLIS 6x16 / THP"]
        CUDA["NVIDIA CUDA<br/>libcuda / NVRTC / cuBLASLt"]
        ROCM["AMD ROCm / HIP<br/>libamdhip64 / hiprtc"]
        MTL["Apple Metal<br/>UMA / MSL / MTLSharedEvent"]
        VK["Vulkan 1.3<br/>SPIR-V / VkFence"]
        TPU["TPU y OOT NPU<br/>PJRT C API / HalDeviceRegistry"]
    end

    UP --> CORE --> PAL
    PAL --> CPU & CUDA & ROCM & MTL & VK & TPU
```

---

## 2. Por qué un HAL con `dlopen` en ejecución supera al enlace de SDK en compilación

Los frameworks tradicionales enlazan `libcudart.so` o `libamdhip64.so` en tiempo de compilación. Eso obliga a los usuarios a descargar toolkits de fabricantes de 4 GB solo para compilar, y provoca fallos inmediatos del enlazador dinámico (`libcuda.so not found`) cuando el binario se ejecuta en un portátil solo con CPU o en un nodo de CI.

:::compare
@col bad Enlace tradicional de SDK en tiempo de compilación
- Requiere instalar NVIDIA CUDA Toolkit o ROCm SDK en cada máquina de compilación.
- Necesita compilaciones separadas de wheels/binarios para solo CPU, CUDA 12.1, CUDA 12.8 y ROCm.
- Un controlador ausente hace fallar el arranque del proceso incluso antes de ejecutar `main()`.
- Los punteros de dispositivo sin procesar `uint64_t` permiten desreferencias NULL `0x0` en kernels de GPU.

@col good PAL `dlopen` en tiempo de ejecución de SynOP (`synop-hal`)
- Un único binario en Rust puro se compila en cualquier máquina sin ningún SDK de fabricante instalado.
- `OsPal` sondea los controladores en ejecución; si faltan GPUs, recurre limpiamente a CPU AVX2/NEON.
- `ForkEpochStamp` detecta `fork()` en procesos trabajadores e invalida contextos de GPU obsoletos.
- `DeviceBacking::from_raw` rechaza `(ptr == 0, len > 0)` con `Err(HalError::NullPointer)`.
:::

---

## 3. Secuencia de descubrimiento de hardware, asignación y lanzamiento

Cada backend sigue la misma secuencia de ejecución de cinco pasos desde el descubrimiento del controlador hasta la finalización del kernel.

```mermaid
sequenceDiagram
    autonumber
    participant App as Invocador / synop-compute
    participant Pal as synop_hal::pal (OsPal)
    participant Core as synop_hal::core
    participant Dev as Backend (CPU / CUDA / Metal / TPU)

    App->>Pal: DynamicLib::open(DriverProbeSpec)
    Pal-->>App: SymbolResolver o CpuFallback limpio
    App->>Dev: enumerate_all_devices() / probe_cpu_isa()
    Dev-->>App: DeviceCapabilitiesSummary + GpuArchProfile
    App->>Core: DeviceBacking::from_raw(ptr, byte_len, op)
    Note over Core,Dev: Rechaza (ptr == 0 && byte_len > 0) antes del lanzamiento
    Core->>Dev: stream.launch(CompiledKernel, LaunchGrid, KernelArgs)
    Dev-->>App: HalEventToken 24 B (barrera de finalización asíncrona)
```

:::steps
#### 1. Sondear el hardware y los controladores en ejecución (`pal` + `accel`)
`enumerate_all_devices()` siempre registra primero el dispositivo CPU y luego pide a `OsPal` que sondee las bibliotecas opcionales de aceleradores (`libcuda.so.1`, `libamdhip64.so`, `Metal.framework`, `libvulkan.so.1`, `libtpu.so` / `PJRT_PLUGIN_PATH`).

#### 2. Consultar la ISA y el perfil de arquitectura GPU
Utiliza `IsaCapabilityProbe` en CPU (AVX2, FMA, F16C, AVX-512, NEON) y `GpuArchProfile::from_sm(major, minor)` en GPUs NVIDIA para seleccionar la versión de FlashAttention (`FA1`..`FA4`), el soporte de FP8 Tensor Core y los objetivos de compilación de `NvrtcTargetResolver`.

#### 3. Envolver cada búfer en `DeviceBacking` (puerta Cero-NULL)
Los tensores de cero bytes construyen `DeviceBacking::Empty` (sin campo de dirección alguno). Las asignaciones no vacías envuelven un `NonZeroU64` dentro de `DeviceAddr` emparejado con una longitud en bytes `NonZeroUsize`.

#### 4. Configurar `DenormalGuard` (CPU) o `ExecutionStream` (GPU/TPU)
En CPU, `DenormalGuard` activa los bits MXCSR FTZ/DAZ mediante RAII para eliminar ralentizaciones de 100x por flotantes subnormales y restaura el registro de hardware al hacer `drop`. En aceleradores, las operaciones se encolan en handles tipados `ExecutionStream` etiquetados con `StreamGenId`.

#### 5. Lanzar kernels y sincronizar con `HalEventToken` de 24 B
Cada lanzamiento de kernel pasa un `LaunchGrid` de disposición fija de 36 bytes (`grid[3]`, `block[3]`, `shared_mem_bytes`, `flags`) y devuelve o registra un `HalEventToken` de 24 bytes sin relleno para dependencias entre streams.
:::

---

## 4. Sondeo del HAL en los 6 lenguajes

Cada lenguaje anfitrión expone las mismas primitivas en tiempo de ejecución de descubrimiento HAL, sondeo de ISA de CPU, perfil SM de GPU y `blis_gemm_f32`.

:::tabs group=lang
@tab [rs] Rust
```rust
use synop_hal::{
    enumerate_all_devices, DeviceBacking, GpuArchProfile, IsaCapabilityProbe,
    NvrtcTargetResolver,
};

let isa = IsaCapabilityProbe::probe();
let devices = enumerate_all_devices();
let sm89 = GpuArchProfile::from_sm(8, 9); // RTX 4090 / RTX 6000 Ada
let nvrtc = NvrtcTargetResolver::resolve(8, 9, 12, 8);
let empty = DeviceBacking::from_raw(0, 0, "demo")?;
assert!(DeviceBacking::from_raw(0, 4096, "demo").is_err()); // HalError::NullPointer
println!("ISA={:?} devices={} fa={:?} nvrtc={}", isa.level, devices.len(), sm89.max_fa, nvrtc.arch_flag);
```

@tab [py] Python
```python
from synop import hal as sh

isa = sh.probe_cpu_isa()
devices = sh.enumerate_devices()
ada = sh.GpuArchProfile.from_sm(8, 9)
nvrtc = sh.resolve_nvrtc_target(8, 9, 12, 8)
print("CPU ISA:", isa, "Devices:", len(devices), "Ada FA:", ada, "NVRTC:", nvrtc)
print("DenormalGuard OK:", sh.verify_denormal_guard())
```

@tab [ts] TypeScript
```ts
import { hal } from "@synop-rs/synop";

const isa = hal.probeCpuIsa();
const ada = hal.gpuProfileFromSm(8, 9);
const fa2Ok = hal.gpuProfileSupportsFa(8, 9, "fa2");
const nvrtc = hal.resolveNvrtcTarget(8, 9, 12, 8);
console.log({ isa, ada, fa2Ok, nvrtc, thpBytes: hal.THP_THRESHOLD_BYTES });
```

@tab [cpp] C++20
```cpp
#include <cstdio>
#include "synop/hal.hpp"

int main() {
    auto isa = synop::hal::probe_cpu_isa();
    auto ada = synop::hal::gpu_profile_from_sm(8, 9);
    auto page = synop::hal::os_page_size();
    std::printf("page=%zu has_avx2=%d\n", page, isa.value().has_avx2 ? 1 : 0);
    return 0;
}
```

@tab [cs] C# / Unity
```csharp
using SynOP.Hal;

var isa = HalRuntime.ProbeCpuIsa();
var ada = HalRuntime.GpuProfileFromSm(8, 9);
ulong pageSize = HalRuntime.OsPageSize();
Console.WriteLine($"Page={pageSize}, AVX2={isa.HasAvx2}");
```

@tab [java] Java 23 / KMP
```java
import rs.synop.hal.HalRuntime;

var isa = HalRuntime.probeCpuIsa().unwrap();
var ada = HalRuntime.gpuProfileFromSm(8, 9).unwrap();
long page = HalRuntime.osPageSize();
System.out.println("Page=" + page + " AVX2=" + isa.hasAvx2());
```
:::

---

## 5. Referencia profunda y matriz de backends

:::details Backends de hardware soportados y matriz de controladores en ejecución
| Backend | Biblioteca de ejecución cargada por `OsPal` | Pila de ejecución y compilación | Caso de uso principal |
| :--- | :--- | :--- | :--- |
| **CPU** | Ninguna (siempre disponible) | AVX2+FMA+F16C / NEON explícitos, `blis_gemm_f32` 6x16, `CpuWorkStealingPool`, `NumaSlabAllocator` Linux THP, `DenormalGuard` MXCSR | Respaldo universal, pruebas CI, inferencia en CPU en edge y motores de juego |
| **NVIDIA CUDA** | `libcuda.so.1`, `libnvrtc.so`, `libcublasLt.so`, `libcufft.so` | Driver API, NVRTC JIT, cuBLASLt, VMM (`CudaVmmService`), CUDA Graphs (`CudaGraphService`), Green Contexts | Entrenamiento LLM de alto rendimiento, servicio FP8/BF16, FlashAttention |
| **AMD ROCm / HIP** | `libamdhip64.so`, `libhiprtc.so` | Vtable del controlador HIP + `HiprtcCompiler` | Entrenamiento y servicio en GPUs AMD Instinct MI250/MI300 |
| **Apple Metal** | `Metal.framework` (macOS / iOS) | Arquitectura de memoria unificada (UMA), MSL/metallib, `MTLSharedEvent` | Portátiles Mac con Apple Silicon e inferencia local en iOS |
| **Vulkan 1.3** | `libvulkan.so.1` / `vulkan-1.dll` | Shaders de cómputo SPIR-V, búferes de almacenamiento, `VkFence` | Cómputo GPU multifabricante en escritorio/Android sin CUDA/Metal |
| **Google TPU / OpenXLA** | `libtpu.so` o `$PJRT_PLUGIN_PATH` | Vtable completa de la API C PJRT (`PjrtApiVTable`, `TpuDevice`, `TpuCompiledExecutable`) | Pods Cloud TPU y aceleradores compatibles con OpenXLA PJRT |
| **Custom OOT / NPU** | Plugin de usuario mediante `HalDeviceRegistry` | Implementa `HardwareDevice`, `DeviceBuffer`, `ExecutionStream`, `CompiledKernel` | NPUs propietarias, ASICs de IA, DSPs embebidos personalizados |
:::

:::details Tipos de disposición fija del núcleo HAL y guardas de seguridad
| Símbolo | Tamaño / Invariante | Propósito |
| :--- | :--- | :--- |
| `DeviceAddr` | `8 B` (`#[repr(transparent)] NonZeroU64`) | Dirección de dispositivo físicamente no nula; `checked_add` rechaza el desbordamiento de `u64` |
| `DeviceBacking` | Enum (`Empty` / `Allocated { addr, len }`) | Separa estructuralmente vistas de 0 bytes de búferes asignados no nulos |
| `HalEventToken` | `24 B` (sin relleno) | Token de sincronización entre streams seguro a través de FFI C99 |
| `LaunchGrid` | `36 B` (disposición fija) | Dimensiones 3D de rejilla/bloque, bytes de memoria compartida y banderas de lanzamiento |
| `ForkEpochStamp` | PID del proceso + contador de época | Detecta `fork()` en trabajadores Python/Unix para evitar handles corruptos de controladores GPU |
| `PathNormalizer` | Jaula léxica estricta de rutas | Bloquea recorridos de directorios `..` y ataques ZIP-slip al cargar plugins/modelos |
| `DenormalGuard` | Guarda RAII del registro MXCSR | Activa FTZ/DAZ durante la ejecución de kernels CPU y restaura el estado de hardware al hacer `drop` |
| `THP_THRESHOLD_BYTES` | `2 MiB` (`2_097_152 B`) | Umbral de alineación para Linux Transparent Huge Pages en `NumaSlabAllocator` |
:::

:::details Comandos de verificación y resolución de problemas del HAL
```bash
# Ejecutar todas las pruebas unitarias de synop-hal de forma segura sin tocar GPUs activas
CUDA_VISIBLE_DEVICES= cargo test -p synop-hal

# Comprobar las pruebas de ABI HAL C99/C++20 y disposición POD
CUDA_VISIBLE_DEVICES= cargo test -p synop-ffi hal
```

| Síntoma | Causa raíz | Solución |
| :--- | :--- | :--- |
| `enumerate_all_devices()` solo devuelve CPU en una máquina con GPU | `CUDA_VISIBLE_DEVICES=` está vacío o `libcuda.so.1` no está en `LD_LIBRARY_PATH` | Quitar `CUDA_VISIBLE_DEVICES` en ejecuciones con GPU y verificar `ldconfig -p \| grep libcuda` |
| `HalError::NullPointer` al lanzar un kernel | `byte_len > 0` no vacío emparejado con puntero sin procesar `0` | Construir slices vacíos con `byte_len == 0` (`DeviceBacking::Empty`) |
| Error de handle CUDA obsoleto tras `fork` en `multiprocessing` de Python | El proceso hijo heredó el contexto primario CUDA del padre | Usar el método de inicio `spawn` o comprobar `ForkEpochStamp::is_forked()` antes de reinicializar |
:::
