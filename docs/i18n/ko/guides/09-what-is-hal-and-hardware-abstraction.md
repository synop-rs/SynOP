# 09 — HAL이란 무엇인가? 하드웨어 추상화 계층 아키텍처

:::tldr
- **목표** | HAL(Hardware Abstraction Layer)의 개념과 필요성, 그리고 `synop-hal`이 단일 바이너리로 CPU·CUDA·ROCm·Metal·Vulkan·TPU·커스텀 NPU를 구동하는 원리를 이해합니다.
- **순서** | `OS PAL (dlopen)` -> `ISA / GPU 프로브` -> `DeviceBacking (논널)` -> `ExecutionStream` -> `커널 런치`
- **보장** | 컴파일 타임 벤더 SDK 링크 제로, 물리적 `NULL` 배제(`DeviceAddr(NonZeroU64)`), 포크 안전 런타임 드라이버 탐지.
:::

> **함께 읽기**: OS 계층 동적 로딩과 `fork()` 보호는 [OS PAL과 런타임 `dlopen`](../concepts/os-pal-and-dynamic-dlopen.html), GPU 세대·CUDA·NCCL 간 DType 충돌 방지는 [하드웨어·CUDA·NCCL DType 호환성 가드](../concepts/hardware-dtype-compatibility-guard.html) 개념서에서 먼저 큰 그림을 볼 수 있습니다.

---

## 1. HAL(Hardware Abstraction Layer)이란 무엇인가?

**HAL(하드웨어 추상화 계층)**은 딥러닝 연산 코드와 실제 물리 실리콘(CPU, NVIDIA GPU, AMD GPU, Apple Silicon, Vulkan GPU, Google TPU, 커스텀 NPU) 사이에 놓이는 **레이어 0 경계**입니다.

HAL이 없으면 `matmul`, `softmax`, `rmsnorm` 같은 모든 연산이 벤더별 저수준 C 호출(`cuLaunchKernel`, `hipModuleLaunchKernel`, `MTLComputeCommandEncoder`)을 직접 하드코딩해야 합니다. `synop-hal`을 두면 상위 레이어(`synop-compute`, `synop-nn`, `synop-serve`, `synop-framework`)는 오직 4개의 안정적인 트레이트(`HardwareDevice`, `DeviceBuffer`, `ExecutionStream`, `CompiledKernel`)만 호출하고, 드라이버 탐색·메모리 주소·커널 디스패치는 모두 HAL이 전담합니다.

:::cards
@card [레이어 0A] `synop_hal::pal` (OS 방화벽)
런타임에 `dlopen`/`dlsym`으로 드라이버 라이브러리(`libcuda.so.1`, `libamdhip64.so`, `libvulkan.so.1`, `libtpu.so`)를 동적 로드합니다. `ForkEpochStamp`, OS CSPRNG, ZIP-slip 차단 `PathNormalizer`도 담당합니다.

@card [레이어 0B] `synop_hal::core` (제로-NULL 계약)
`DeviceAddr(NonZeroU64)`, `DeviceBacking::{Empty, Allocated}`, 24B `HalEventToken`, 36B `LaunchGrid`, `GpuArchProfile`, 4개 디바이스 트레이트를 정의합니다.

@card [레이어 0C] `synop_hal::cpu` (SIMD · BLIS 엔진)
런타임 CPU ISA(AVX2+FMA+F16C / NEON)를 프로브하고, MXCSR `DenormalGuard`, Linux THP `NumaSlabAllocator`, 멀티코어 6x16 `blis_gemm_f32` 및 양자화 GEMV를 실행합니다.

@card [레이어 0D] `synop_hal::accel` (6대 백엔드 + OOT/NPU)
런타임 로드 CUDA, ROCm/HIP, Apple Metal, Vulkan 1.3 Compute, Google TPU/PJRT와 커스텀 NPU 등록용 `HalDeviceRegistry`를 제공합니다.
:::

```mermaid
flowchart TD
    subgraph APP["상위 SynOP 스택 (하드웨어 비종속)"]
        UP["synop-compute / synop-nn / synop-serve / synop-framework<br/>HardwareDevice · DeviceBuffer · ExecutionStream 호출"]:::copper
    end

    subgraph HAL_CORE["레이어 0 — synop-hal 코어 및 OS PAL"]
        CORE["synop_hal::core<br/>DeviceAddr(NonZeroU64) + DeviceBacking + 36B LaunchGrid"]:::teal
        PAL["synop_hal::pal<br/>dlopen / dlsym + ForkEpochStamp + PathNormalizer"]:::teal
    end

    subgraph SILICON["런타임 동적 로드 백엔드 (컴파일 타임 SDK 제로)"]
        CPU["CPU 엔진<br/>AVX2+FMA / BLIS 6x16 / THP"]
        CUDA["NVIDIA CUDA<br/>libcuda / NVRTC / cuBLASLt"]
        ROCM["AMD ROCm / HIP<br/>libamdhip64 / hiprtc"]
        MTL["Apple Metal<br/>UMA / MSL / MTLSharedEvent"]
        VK["Vulkan 1.3<br/>SPIR-V / VkFence"]
        TPU["TPU 및 OOT NPU<br/>PJRT C API / HalDeviceRegistry"]
    end

    UP --> CORE --> PAL
    PAL --> CPU & CUDA & ROCM & MTL & VK & TPU
```

---

## 2. 왜 런타임 `dlopen` HAL이 컴파일 타임 SDK 링크보다 우월한가?

기존 프레임워크는 빌드 시점에 `libcudart.so`나 `libamdhip64.so`를 직접 링크합니다. 이로 인해 개발자는 단순 컴파일만 하려 해도 수 GB짜리 벤더 툴킷을 설치해야 하고, GPU가 없는 노트북이나 CI 서버에서는 `main()`에 진입하기도 전에 동적 링커 오류(`libcuda.so not found`)로 프로세스가 종료됩니다.

:::compare
@col bad 기존 방식 — 컴파일 타임 벤더 SDK 링크
- 모든 빌드 머신에 CUDA Toolkit 또는 ROCm SDK 설치가 강제됩니다.
- CPU 전용, CUDA 12.1, CUDA 12.8, ROCm용 바이너리·휠을 제각각 따로 빌드해야 합니다.
- 드라이버가 없는 환경에서는 프로그램 시작 즉시 동적 링커 크래시가 발생합니다.
- 원시 `uint64_t` 디바이스 포인터가 커널 런치에 `0x0` NULL 역참조를 허용합니다.

@col good SynOP 방식 — 런타임 `dlopen` PAL (`synop-hal`)
- 벤더 SDK 없이 어떤 머신에서도 단일 순수 Rust 바이너리로 깔끔하게 빌드됩니다.
- `OsPal`이 실행 시점에 드라이버를 탐색하며, GPU가 없으면 AVX2/NEON CPU로 안전 폴백합니다.
- `ForkEpochStamp`가 워커 프로세스의 `fork()`를 감지해 오염된 GPU 컨텍스트 재사용을 차단합니다.
- `DeviceBacking::from_raw`가 `(ptr == 0, len > 0)` 조합을 `Err(HalError::NullPointer)`로 즉시 거부합니다.
:::

---

## 3. 하드웨어 탐색, 할당 및 커널 실행 순서

모든 하드웨어 백엔드는 드라이버 탐색부터 커널 완료 펜스까지 동일한 5단계 절차를 따릅니다.

```mermaid
sequenceDiagram
    autonumber
    participant App as 호출자 / synop-compute
    participant Pal as synop_hal::pal (OsPal)
    participant Core as synop_hal::core
    participant Dev as 백엔드 (CPU / CUDA / Metal / TPU)

    App->>Pal: DynamicLib::open(DriverProbeSpec)
    Pal-->>App: SymbolResolver 또는 CPU 폴백
    App->>Dev: enumerate_all_devices() / probe_cpu_isa()
    Dev-->>App: DeviceCapabilitiesSummary + GpuArchProfile
    App->>Core: DeviceBacking::from_raw(ptr, byte_len, op)
    Note over Core,Dev: 런치 전 (ptr == 0 && byte_len > 0) 차단
    Core->>Dev: stream.launch(CompiledKernel, LaunchGrid, KernelArgs)
    Dev-->>App: 24B HalEventToken (비동기 완료 펜스)
```

:::steps
#### 1. 하드웨어 및 런타임 드라이버 프로브 (`pal` + `accel`)
`enumerate_all_devices()`는 항상 CPU 디바이스를 먼저 등록한 뒤, `OsPal`을 통해 선택적 가속기 라이브러리(`libcuda.so.1`, `libamdhip64.so`, `Metal.framework`, `libvulkan.so.1`, `libtpu.so` / `PJRT_PLUGIN_PATH`)를 동적 탐색합니다.

#### 2. CPU ISA 및 GPU 아키텍처 프로파일 조회
CPU에서는 `IsaCapabilityProbe`(AVX2, FMA, F16C, AVX-512, NEON)를, NVIDIA GPU에서는 `GpuArchProfile::from_sm(major, minor)`를 조회해 FlashAttention 버전(`FA1`..`FA4`), FP8 Tensor Core 지원 여부, `NvrtcTargetResolver` 타깃을 결정합니다.

#### 3. 모든 버퍼를 `DeviceBacking`으로 감싸기 (제로-NULL 관문)
0바이트 텐서는 주소 필드 자체가 없는 `DeviceBacking::Empty`로 생성됩니다. 비어 있지 않은 할당은 `NonZeroU64` 기반 `DeviceAddr`와 `NonZeroUsize` 바이트 길이를 한 쌍으로 보유합니다.

#### 4. CPU `DenormalGuard` 또는 가속기 `ExecutionStream` 설정
CPU에서는 `DenormalGuard`가 RAII 방식으로 MXCSR FTZ/DAZ 비트를 켜 비정규(subnormal) 부동소수점 100배 성능 저하를 차단하고 스코프 종료 시 레지스터를 복원합니다. 가속기에서는 `StreamGenId`가 태그된 `ExecutionStream`에 커널을 큐잉합니다.

#### 5. 커널 런치 및 24B `HalEventToken` 동기화
모든 커널 런치는 36바이트 고정 레이아웃 `LaunchGrid`(`grid[3]`, `block[3]`, `shared_mem_bytes`, `flags`)를 전달하고, 크로스 스트림 동기화용 24바이트 제로 패딩 `HalEventToken`을 기록·반환합니다.
:::

---

## 4. 6개 언어에서 HAL 프로브 호출하기

6개 호스트 언어 모두 동일한 런타임 HAL 탐색, CPU ISA 프로브, GPU SM 프로파일, `blis_gemm_f32` API를 제공합니다.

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

## 5. 상세 레퍼런스 및 백엔드 매트릭스

:::details 지원 하드웨어 백엔드 및 런타임 드라이버 매트릭스
| 백엔드 | `OsPal`이 런타임 로드하는 라이브러리 | 실행 및 컴파일러 스택 | 주요 용도 |
| :--- | :--- | :--- | :--- |
| **CPU** | 없음 (항상 활성화) | AVX2+FMA+F16C / NEON, 6x16 `blis_gemm_f32`, `CpuWorkStealingPool`, Linux THP `NumaSlabAllocator`, MXCSR `DenormalGuard` | 범용 폴백, CI 테스트, 엣지·게임 엔진 CPU 추론 |
| **NVIDIA CUDA** | `libcuda.so.1`, `libnvrtc.so`, `libcublasLt.so`, `libcufft.so` | Driver API, NVRTC JIT, cuBLASLt, VMM(`CudaVmmService`), CUDA Graphs(`CudaGraphService`), Green Contexts | 고처리량 LLM 학습, FP8/BF16 서빙, FlashAttention |
| **AMD ROCm / HIP** | `libamdhip64.so`, `libhiprtc.so` | HIP Driver vtable + `HiprtcCompiler` | AMD Instinct MI250/MI300 GPU 학습 및 서빙 |
| **Apple Metal** | `Metal.framework` (macOS / iOS) | 통합 메모리(UMA), MSL/metallib, `MTLSharedEvent` | Apple Silicon 맥북 및 iOS 온디바이스 추론 |
| **Vulkan 1.3** | `libvulkan.so.1` / `vulkan-1.dll` | SPIR-V 컴퓨트 셰이더, 스토리지 버퍼, `VkFence` | CUDA/Metal 없는 데스크톱·Android GPU 범용 연산 |
| **Google TPU / OpenXLA** | `libtpu.so` 또는 `$PJRT_PLUGIN_PATH` | PJRT C API vtable(`PjrtApiVTable`, `TpuDevice`, `TpuCompiledExecutable`) | Cloud TPU 포드 및 OpenXLA PJRT 호환 가속기 |
| **커스텀 OOT / NPU** | `HalDeviceRegistry`를 통한 사용자 플러그인 | `HardwareDevice`, `DeviceBuffer`, `ExecutionStream`, `CompiledKernel` 구현 | 사내 전용 NPU, AI ASIC, 커스텀 임베디드 DSP |
:::

:::details HAL 코어 고정 레이아웃 타입 및 보안 가드
| 심볼 | 크기 / 불변식 | 역할 |
| :--- | :--- | :--- |
| `DeviceAddr` | `8 B` (`#[repr(transparent)] NonZeroU64`) | 물리적 논널 디바이스 주소; `checked_add`로 `u64` 오버플로 차단 |
| `DeviceBacking` | 열거형 (`Empty` / `Allocated { addr, len }`) | 0바이트 뷰와 논널 할당 버퍼를 타입 차원에서 분리 |
| `HalEventToken` | `24 B` (제로 패딩) | C99 FFI 경계에서 안전한 크로스 스트림 동기화 토큰 |
| `LaunchGrid` | `36 B` (고정 레이아웃) | 3D 그리드/블록 차원, 공유 메모리 바이트, 런치 플래그 |
| `ForkEpochStamp` | 프로세스 PID + 에포크 카운터 | Python/Unix 워커 `fork()`를 감지해 오염된 GPU 핸들 재사용 방지 |
| `PathNormalizer` | 엄격한 어휘 경로 격리 | 플러그인·모델 로드 시 `..` 경로 탈출 및 ZIP-slip 공격 차단 |
| `DenormalGuard` | RAII MXCSR 레지스터 가드 | CPU 커널 실행 중 FTZ/DAZ 활성화 후 스코프 종료 시 자동 복원 |
| `THP_THRESHOLD_BYTES` | `2 MiB` (`2_097_152 B`) | `NumaSlabAllocator`의 Linux Transparent Huge Pages 정렬 임계치 |
:::

:::details HAL 검증 및 트러블슈팅 명령어
```bash
# 실행 중인 GPU 워크로드에 영향 없이 synop-hal 단위 테스트 실행
CUDA_VISIBLE_DEVICES= cargo test -p synop-hal

# C99/C++20 HAL ABI 및 POD 레이아웃 검증
CUDA_VISIBLE_DEVICES= cargo test -p synop-ffi hal
```

| 증상 | 원인 | 해결 방법 |
| :--- | :--- | :--- |
| GPU 머신에서 `enumerate_all_devices()`가 CPU만 반환 | `CUDA_VISIBLE_DEVICES=`가 비어 있거나 `LD_LIBRARY_PATH`에 `libcuda.so.1`이 없음 | GPU 실행 시 `CUDA_VISIBLE_DEVICES`를 해제하고 `ldconfig -p \| grep libcuda` 확인 |
| 커널 런치 시 `HalError::NullPointer` 반환 | `byte_len > 0`인데 원시 포인터가 `0`으로 전달됨 | 빈 슬라이스는 `byte_len == 0`(`DeviceBacking::Empty`)으로 생성 |
| Python `multiprocessing` `fork` 이후 CUDA 컨텍스트 오류 | 자식 프로세스가 부모의 CUDA 기본 컨텍스트를 그대로 상속함 | `spawn` 시작 방식을 사용하거나 재초기화 전 `ForkEpochStamp::is_forked()` 확인 |
:::
