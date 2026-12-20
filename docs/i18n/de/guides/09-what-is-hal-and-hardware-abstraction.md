# 09 — Was ist HAL? Architektur der Hardware-Abstraktionsschicht

:::tldr
- **Ziel** | Verstehen, was eine Hardware-Abstraktionsschicht (HAL) ist, warum Deep-Learning-Frameworks ohne sie scheitern und wie `synop-hal` ein einziges Binary auf CPU, CUDA, ROCm, Metal, Vulkan, TPU und benutzerdefinierten NPUs ausführt.
- **Reihenfolge** | `OS PAL (dlopen)` -> `Probe ISA / GPU` -> `DeviceBacking (non-null)` -> `ExecutionStream` -> `Kernel Launch`
- **Garantie** | Null Compile-Time-Verknüpfung mit Hersteller-SDKs, physische `NULL`-Eliminierung (`DeviceAddr(NonZeroU64)`) und Fork-sichere Laufzeit-Treibererkennung.
:::

---

## 1. Was ist HAL (Hardware Abstraction Layer)?

Eine **Hardware-Abstraktionsschicht (HAL)** ist die schlanke Schicht-0-Grenze zwischen Ihrem Machine-Learning-Code und physischem Silizium (CPUs, NVIDIA-GPUs, AMD-GPUs, Apple Silicon, Vulkan-GPUs, Google TPUs und benutzerdefinierten NPUs).

Ohne HAL müsste jede Tensor-Operation (`matmul`, `softmax`, `rmsnorm`) herstellerspezifische C-Aufrufe hart verdrahten (`cuLaunchKernel`, `hipModuleLaunchKernel`, `MTLComputeCommandEncoder`). Mit `synop-hal` sprechen obere Schichten (`synop-compute`, `synop-nn`, `synop-serve`, `synop-framework`) gegen vier stabile Traits — `HardwareDevice`, `DeviceBuffer`, `ExecutionStream` und `CompiledKernel` — während die HAL darunter Treibererkennung, Speicheradressen und Dispatch übernimmt.

:::cards
@card [LAYER 0A] `synop_hal::pal` (OS-Firewall)
Lädt dynamische Bibliotheken (`libcuda.so.1`, `libamdhip64.so`, `libvulkan.so.1`, `libtpu.so`) zur Laufzeit per `dlopen`/`dlsym`. Erzwingt außerdem `ForkEpochStamp`, OS-CSPRNG und ZIP-Slip-sicheren `PathNormalizer`.

@card [LAYER 0B] `synop_hal::core` (Zero-NULL-Vertrag)
Definiert `DeviceAddr(NonZeroU64)`, `DeviceBacking::{Empty, Allocated}`, 24B `HalEventToken`, 36B `LaunchGrid`, `GpuArchProfile` sowie die 4 dyn-kompatiblen Device-Traits.

@card [LAYER 0C] `synop_hal::cpu` (SIMD- & BLIS-Engine)
Erkennt die CPU-ISA zur Laufzeit (AVX2+FMA+F16C / NEON), setzt MXCSR `DenormalGuard`, verwaltet den Linux-THP-`NumaSlabAllocator` und führt Multi-Core-6x16-`blis_gemm_f32` sowie quantisiertes GEMV aus.

@card [LAYER 0D] `synop_hal::accel` (6 Backends + OOT/NPU)
Zur Laufzeit geladene CUDA-, ROCm/HIP-, Apple-Metal-, Vulkan-1.3-Compute- und Google-TPU/PJRT-Backends sowie `HalDeviceRegistry` für Out-of-Tree-(OOT)-NPU-Plugins.
:::

```mermaid
flowchart TD
    subgraph APP["Oberer SynOP-Stack (Hardware-agnostisch)"]
        UP["synop-compute / synop-nn / synop-serve / synop-framework<br/>Ruft HardwareDevice, DeviceBuffer, ExecutionStream auf"]:::copper
    end

    subgraph HAL_CORE["Schicht 0 — synop-hal Core & OS PAL"]
        CORE["synop_hal::core<br/>DeviceAddr(NonZeroU64) + DeviceBacking + 36B LaunchGrid"]:::teal
        PAL["synop_hal::pal<br/>dlopen / dlsym + ForkEpochStamp + PathNormalizer"]:::teal
    end

    subgraph SILICON["Zur Laufzeit geladene Hardware-Backends (Null Compile-Time-SDK)"]
        CPU["CPU-Engine<br/>AVX2+FMA / BLIS 6x16 / THP"]
        CUDA["NVIDIA CUDA<br/>libcuda / NVRTC / cuBLASLt"]
        ROCM["AMD ROCm / HIP<br/>libamdhip64 / hiprtc"]
        MTL["Apple Metal<br/>UMA / MSL / MTLSharedEvent"]
        VK["Vulkan 1.3<br/>SPIR-V / VkFence"]
        TPU["TPU & OOT NPU<br/>PJRT C API / HalDeviceRegistry"]
    end

    UP --> CORE --> PAL
    PAL --> CPU & CUDA & ROCM & MTL & VK & TPU
```

---

## 2. Warum Laufzeit-`dlopen`-HAL das Compile-Time-SDK-Linking schlägt

Traditionelle Frameworks linken `libcudart.so` oder `libamdhip64.so` bereits zur Kompilierzeit. Dadurch müssen Nutzer allein zum Bauen 4 GB große Hersteller-Toolkits herunterladen, und auf einem reinen CPU-Laptop oder CI-Knoten stürzt der dynamische Linker sofort ab (`libcuda.so not found`).

:::compare
@col bad Traditionelles Compile-Time-SDK-Linking
- Erfordert ein installiertes NVIDIA CUDA Toolkit oder ROCm SDK auf jeder Build-Maschine.
- Getrennte Wheel-/Binary-Builds für CPU-only, CUDA 12.1, CUDA 12.8 und ROCm nötig.
- Ein fehlender Treiber lässt den Prozessstart abstürzen, noch bevor `main()` läuft.
- Rohe `uint64_t`-Device-Pointer ermöglichen `0x0`-NULL-Dereferenzierungen in GPU-Kerneln.

@col good SynOP Laufzeit-`dlopen`-PAL (`synop-hal`)
- Ein reines Rust-Binary kompiliert auf jeder Maschine ohne installierte Hersteller-SDKs.
- `OsPal` prüft Treiber zur Laufzeit; fehlende GPUs fallen sauber auf AVX2/NEON-CPU zurück.
- `ForkEpochStamp` erkennt `fork()` in Worker-Prozessen und invalidiert veraltete GPU-Kontexte.
- `DeviceBacking::from_raw` lehnt `(ptr == 0, len > 0)` mit `Err(HalError::NullPointer)` ab.
:::

---

## 3. Hardware-Erkennung, Allokation & Launch-Sequenz

Jedes Backend folgt derselben fünfstufigen Ausführungssequenz von der Treibererkennung bis zum Abschluss des Kernels.

```mermaid
sequenceDiagram
    autonumber
    participant App as Aufrufer / synop-compute
    participant Pal as synop_hal::pal (OsPal)
    participant Core as synop_hal::core
    participant Dev as Backend (CPU / CUDA / Metal / TPU)

    App->>Pal: DynamicLib::open(DriverProbeSpec)
    Pal-->>App: SymbolResolver oder sauberer CpuFallback
    App->>Dev: enumerate_all_devices() / probe_cpu_isa()
    Dev-->>App: DeviceCapabilitiesSummary + GpuArchProfile
    App->>Core: DeviceBacking::from_raw(ptr, byte_len, op)
    Note over Core,Dev: Lehnt (ptr == 0 && byte_len > 0) vor dem Start ab
    Core->>Dev: stream.launch(CompiledKernel, LaunchGrid, KernelArgs)
    Dev-->>App: 24B HalEventToken (asynchrone Abschluss-Fence)
```

:::steps
#### 1. Hardware und Laufzeittreiber sondieren (`pal` + `accel`)
`enumerate_all_devices()` registriert immer zuerst das CPU-Gerät und weist dann `OsPal` an, optionale Beschleunigerbibliotheken zu prüfen (`libcuda.so.1`, `libamdhip64.so`, `Metal.framework`, `libvulkan.so.1`, `libtpu.so` / `PJRT_PLUGIN_PATH`).

#### 2. ISA- und GPU-Architekturprofil abfragen
Verwenden Sie `IsaCapabilityProbe` auf der CPU (AVX2, FMA, F16C, AVX-512, NEON) und `GpuArchProfile::from_sm(major, minor)` auf NVIDIA-GPUs, um die FlashAttention-Version (`FA1`..`FA4`), FP8-Tensor-Core-Unterstützung und `NvrtcTargetResolver`-Kompilierziele auszuwählen.

#### 3. Jeden Puffer in `DeviceBacking` kapseln (Zero-NULL-Gate)
Null-Byte-Tensoren erzeugen `DeviceBacking::Empty` (völlig ohne Adressfeld). Nicht-leere Allokationen kapseln ein `NonZeroU64` innerhalb von `DeviceAddr`, gepaart mit einer `NonZeroUsize`-Bytelänge.

#### 4. `DenormalGuard` (CPU) oder `ExecutionStream` (GPU/TPU) konfigurieren
Auf der CPU setzt `DenormalGuard` per RAII die MXCSR-Bits FTZ/DAZ, um 100-fache Verlangsamungen durch subnormale Gleitkommazahlen zu eliminieren, und stellt das Hardwareregister beim Drop wieder her. Auf Beschleunigern werden Operationen in typisierte, mit `StreamGenId` versehene `ExecutionStream`-Handles eingereiht.

#### 5. Kernel starten und mit 24B `HalEventToken` synchronisieren
Jeder Kernel-Start übergibt ein 36-Byte-`LaunchGrid` mit festem Layout (`grid[3]`, `block[3]`, `shared_mem_bytes`, `flags`) und liefert oder zeichnet ein 24-Byte-`HalEventToken` ohne Padding für Stream-übergreifende Abhängigkeiten auf.
:::

---

## 4. HAL-Abfrage in allen 6 Sprachen

Jede Host-Sprache stellt dieselben Laufzeit-Primitive für HAL-Erkennung, CPU-ISA-Abfrage, GPU-SM-Profil und `blis_gemm_f32` bereit.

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

## 5. Tiefenreferenz & Backend-Matrix

:::details Unterstützte Hardware-Backends & Laufzeit-Treibermatrix
| Backend | Von `OsPal` geladene Laufzeitbibliothek | Ausführungs- & Compiler-Stack | Hauptanwendungsfall |
| :--- | :--- | :--- | :--- |
| **CPU** | Keine (immer verfügbar) | Explizites AVX2+FMA+F16C / NEON, 6x16 `blis_gemm_f32`, `CpuWorkStealingPool`, Linux-THP `NumaSlabAllocator`, MXCSR `DenormalGuard` | Universeller Fallback, CI-Tests, Edge- & Game-Engine-CPU-Inferenz |
| **NVIDIA CUDA** | `libcuda.so.1`, `libnvrtc.so`, `libcublasLt.so`, `libcufft.so` | Driver API, NVRTC JIT, cuBLASLt, VMM (`CudaVmmService`), CUDA Graphs (`CudaGraphService`), Green Contexts | Hochdurchsatz-LLM-Training, FP8/BF16-Serving, FlashAttention |
| **AMD ROCm / HIP** | `libamdhip64.so`, `libhiprtc.so` | HIP-Driver-Vtable + `HiprtcCompiler` | Training & Serving auf AMD Instinct MI250/MI300 GPUs |
| **Apple Metal** | `Metal.framework` (macOS / iOS) | Unified Memory Architecture (UMA), MSL/metallib, `MTLSharedEvent` | Apple-Silicon-Mac-Laptops & iOS-On-Device-Inferenz |
| **Vulkan 1.3** | `libvulkan.so.1` / `vulkan-1.dll` | SPIR-V-Compute-Shader, Storage-Buffer, `VkFence` | Herstellerübergreifendes Desktop-/Android-GPU-Compute ohne CUDA/Metal |
| **Google TPU / OpenXLA** | `libtpu.so` oder `$PJRT_PLUGIN_PATH` | Vollständige PJRT-C-API-Vtable (`PjrtApiVTable`, `TpuDevice`, `TpuCompiledExecutable`) | Cloud-TPU-Pods & OpenXLA-PJRT-kompatible Beschleuniger |
| **Custom OOT / NPU** | Benutzer-Plugin über `HalDeviceRegistry` | Implementiert `HardwareDevice`, `DeviceBuffer`, `ExecutionStream`, `CompiledKernel` | Proprietäre NPUs, KI-ASICs, benutzerdefinierte Embedded-DSPs |
:::

:::details HAL-Core-Fixed-Layout-Typen & Sicherheitswächter
| Symbol | Größe / Invariante | Zweck |
| :--- | :--- | :--- |
| `DeviceAddr` | `8 B` (`#[repr(transparent)] NonZeroU64`) | Physisch nicht-null Geräteadresse; `checked_add` lehnt `u64`-Überlauf ab |
| `DeviceBacking` | Enum (`Empty` / `Allocated { addr, len }`) | Trennt 0-Byte-Ansichten strukturell von nicht-null allokierten Puffern |
| `HalEventToken` | `24 B` (Null-Padding) | Stream-übergreifendes Synchronisations-Token, sicher über C99-FFI |
| `LaunchGrid` | `36 B` (festes Layout) | 3D-Grid-/Block-Dimensionen, Shared-Memory-Bytes und Launch-Flags |
| `ForkEpochStamp` | Prozess-PID + Epochenzähler | Erkennt `fork()` in Python-/Unix-Workern, um korrupte GPU-Treiber-Handles zu verhindern |
| `PathNormalizer` | Strikte lexikalische Pfad-Jail | Blockiert `..`-Verzeichnis-Traversal und ZIP-Slip-Angriffe beim Laden von Plugins/Modellen |
| `DenormalGuard` | RAII-MXCSR-Registerwächter | Aktiviert FTZ/DAZ während der CPU-Kernel-Ausführung und stellt den Hardwarezustand beim Drop wieder her |
| `THP_THRESHOLD_BYTES` | `2 MiB` (`2_097_152 B`) | Ausrichtungsschwelle für Linux Transparent Huge Pages im `NumaSlabAllocator` |
:::

:::details HAL-Verifizierungs- & Fehlerbehebungsbefehle
```bash
# Alle synop-hal-Unit-Tests sicher ausführen, ohne aktive GPUs zu berühren
CUDA_VISIBLE_DEVICES= cargo test -p synop-hal

# C99/C++20-HAL-ABI- & POD-Layout-Nachweise prüfen
CUDA_VISIBLE_DEVICES= cargo test -p synop-ffi hal
```

| Symptom | Ursache | Lösung |
| :--- | :--- | :--- |
| `enumerate_all_devices()` liefert auf einer GPU-Maschine nur die CPU | `CUDA_VISIBLE_DEVICES=` ist leer gesetzt oder `libcuda.so.1` liegt nicht im `LD_LIBRARY_PATH` | `CUDA_VISIBLE_DEVICES` für GPU-Läufe aufheben und `ldconfig -p \| grep libcuda` prüfen |
| `HalError::NullPointer` beim Kernel-Start | Nicht-leeres `byte_len > 0` kombiniert mit Rohzeiger `0` | Leere Slices mit `byte_len == 0` konstruieren (`DeviceBacking::Empty`) |
| Fehler wegen veraltetem CUDA-Handle nach Python-`multiprocessing`-`fork` | Kindprozess hat den primären CUDA-Kontext des Elternprozesses geerbt | Startmethode `spawn` verwenden oder vor der Neuinitialisierung `ForkEpochStamp::is_forked()` prüfen |
:::
