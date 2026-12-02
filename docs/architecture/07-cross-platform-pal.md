# 07. Cross-Platform OS Abstraction Architecture (`synop-hal::pal`)

> **Status**: Design Review Ready (Windows · Linux · macOS Long-Term Portability Baseline)
> **Diagram**: [13-cross-platform-os-pal-matrix.puml](diagrams/02-deployment/puml/13-cross-platform-os-pal-matrix.puml) ([PNG](diagrams/02-deployment/rendered/13-cross-platform-os-pal-matrix.png))

---

## 1. 핵심 설계 원칙: "PAL 외부 `#[cfg(target_os)]` 0줄"

초장기 멀티-OS 딥러닝 프레임워크에서 가장 흔한 실패 원인은 OS별 분기(`#[cfg(target_os = "windows")]` 등)가 텐서·JIT·서빙·FFI 코드 곳곳에 퍼져 한 OS를 고치면 다른 OS가 깨지는 현상입니다.

SynOP은 이를 아키텍처 레벨에서 차단합니다:
- **단일 OS 격리 벽 (`synop-hal::pal`)**: OS 커널 API 호출은 오직 `synop-hal::pal` 내부의 `linux.rs` / `windows.rs` / `macos.rs` 3개 모듈에만 존재한다.
- **상위 전 계층 100% OS-Agnostic**: `synop-hal::cpu`(스케줄러/BLIS), `synop-compute`, `synop-tensor`, `synop-nn`, `synop-inspect`, `synop-model`, `synop-serve`, `synop-framework`, `synop-translate`는 OS 종류를 알지 못하며 오직 `pal`의 통일 트레이트만 호출한다.
- **가속기 드라이버 런타임 동적 로딩**: CUDA/ROCm/Vulkan/Metal/DirectML 드라이버를 컴파일 시 정적 링크하지 않고 실행 시 `pal::DynamicLib`으로 탐색·로딩한다. 따라서 CUDA SDK가 없는 일반 사용자의 Windows/Linux PC에서도 **동일한 단일 바이너리**가 깨지지 않고 실행되어 사용 가능한 프로세서를 자동 활성화한다.

---

## 2. 3대 OS(Linux · Windows · macOS) 8대 핵심 차이점과 정밀 해결책

| # | 시스템 영역 | Linux (`x86_64` / `arm64`) | Windows (`x86_64` / `arm64`) | macOS (`Apple Silicon` / `x86_64`) | `synop-hal::pal` 통일 추상화 |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **저지연 스레드 대기 (Hybrid Spin-Park)** | `futex(FUTEX_WAIT / WAKE)` | `WaitOnAddress` / `WakeByAddressSingle` | `ulock` / `os_unfair_lock` + `condvar` | `pal::FutexWord` (32-bit atomic wait/wake) |
| **2** | **CPU 코어 피닝 · NUMA · P/E-Core 분리** | `sched_setaffinity`, `/sys/devices/system/cpu`, `mbind`/`libnuma` | `SetThreadGroupAffinity` *(64코어 초과 Processor Group 필수 대응!)*, `GetLogicalProcessorInformationEx`, `VirtualAllocExNuma` | **OS가 하드 코어 피닝 금지** → 대신 `pthread_set_qos_class_self_np` (`USER_INTERACTIVE` = P-Core 추론 / `UTILITY` = E-Core 포렌식) + `sysctl hw.perflevel*` | `pal::TopologyInfo` + `pal::PinPolicy` (`HardCorePin` on Linux/Win, `QosTierSplit` on macOS) |
| **3** | **64B 정렬 메모리 · Zero-Copy `mmap` (GGUF)** | `posix_memalign`, `mmap(MAP_PRIVATE)` + `madvise(MADV_WILLNEED \| MADV_HUGEPAGE)`, `mlock` | `_aligned_malloc`, `CreateFileMappingW` + `MapViewOfFile`, `PrefetchVirtualMemory`, `VirtualLock` | `posix_memalign`, `mmap(MAP_PRIVATE)` + `madvise(MADV_WILLNEED)`, `mlock` *(UMA에서 Metal 버퍼와 물리 페이지 공유)* | `pal::AlignedMem`, `pal::MappedFile`, `pal::PinnedMem` |
| **4** | **In-Memory JIT 실행 메모리 (W^X 보안)** | `mmap(RW)` → 코드 기록 → `mprotect(RX)` + I-cache flush | `VirtualAlloc(PAGE_READWRITE)` → 코드 기록 → `VirtualProtect(PAGE_EXECUTE_READ)` + `FlushInstructionCache` | **Apple Silicon 필수 규약**: `mmap(RWX, MAP_JIT)` + 쓰기 전 `pthread_jit_write_protect_np(0)` → 쓰기 후 `pthread_jit_write_protect_np(1)` + `sys_icache_invalidate` | `pal::JitCodeBuffer` (RAII 쓰기→실행 상태 전이 강제, W^X 위반 컴파일 타임 차단) |
| **5** | **공유 라이브러리 & 호출 규약 (`.so`/`.dll`/`.dylib`)** | `dlopen` / `dlsym`, `lib*.so`, ELF, SysV ABI, `$ORIGIN` | `LoadLibraryExW` / `GetProcAddress`, `*.dll`, PE/COFF, **MS x64 ABI**, `.lib` import lib | `dlopen` / `dlsym`, `lib*.dylib`, Mach-O, `@loader_path` / `@rpath`, Hardened Runtime | `pal::DynamicLib` + `extern "C"` 심볼 자동 ABI 매핑 |
| **6** | **GPU / NPU 백엔드 런타임 매핑** | `libcuda.so`, `libamdhip64.so`, `libvulkan.so.1`, `libtpu.so`, AVX-512/AVX2/NEON | `nvcuda.dll`, `amdhip64.dll`, `vulkan-1.dll`, `DirectML.dll` (Windows NPU/GPU), AVX-512/AVX2 | `Metal.framework` (UMA Zero-Copy), `CoreML`/`ANE` (Apple NPU), `MoltenVK`, ARM64 NEON/AMX | `pal::AcceleratorProbe` (실행 시 가용 드라이버 자동 탐지·우선순위 바인딩) |
| **7** | **파일 경로 · 대용량 파일 · IPC 공유 메모리** | POSIX UTF-8, `shm_open` / Unix Domain Socket | UTF-16(`WideChar`) + `\\?\` 긴 경로 지원, `CreateFileMappingW` Named Shared Mem / Named Pipe | POSIX UTF-8 *(APFS 대소문자 무감 주의)*, `shm_open` / Mach VM | `pal::PathUtil` + `pal::SharedMemIpc` |
| **8** | **C-ABI 정수 크기 (LP64 vs LLP64)** | `long` = 64-bit (LP64), `glibc` (`manylinux_2_28`) | **`long` = 32-bit (LLP64!)**, MSVC `ucrt` | `long` = 64-bit (LP64), Universal (`arm64`+`x86_64`) | `synop.h`에서 `long`/`int` 사용 전면 금지 → **고정폭 `int32_t`, `int64_t`, `uint64_t`, `uintptr_t`만 허용** |

---

## 3. 비전공자를 위한 핵심 함정 4선 (반드시 초기 설계에 못 박아야 하는 이유)

1. **Apple Silicon(macOS)의 `MAP_JIT` W^X 강제**:
   - Linux/Windows처럼 메모리에 기계어를 쓴 뒤 실행 권한을 바꾸는 방식만 구현하면 macOS M1/M2/M3/M4에서 JIT 코드가 첫 실행 순간 즉시 `SIGBUS`로 강제 종료됩니다.
   - `pal::JitCodeBuffer`가 `write_code(|buf| ...)` 클로저 안에서 자동으로 `MAP_JIT` 쓰기 잠금 해제 → 기계어 복사 → I-cache 무효화 → 쓰기 재잠금을 보장합니다.
2. **Windows 64코어 초과 서버의 `Processor Group`**:
   - Windows는 64개 초과의 논리 코어를 여러 Processor Group으로 나눕니다. 구형 `SetThreadAffinityMask`를 쓰면 128코어 워크스테이션에서 절반(64코어)만 쓰게 됩니다.
   - `pal::PinPolicy`는 처음부터 `SetThreadGroupAffinity`를 사용해 모든 물리 코어와 NUMA 노드를 100% 활용합니다.
3. **macOS의 하드 코어 피닝 불가 → P-Core / E-Core QoS 계층화**:
   - macOS 커널은 일반 프로세스가 특정 코어 번호에 스레드를 못 박는 것을 허용하지 않습니다.
   - 대신 `CorePartition::Inference`는 `QOS_CLASS_USER_INTERACTIVE`(고성능 P-Core 유도), `CorePartition::Inspect`는 `QOS_CLASS_UTILITY`(효율 E-Core 유도)로 매핑해 동일한 "추론-분석 간섭 격리" 효과를 달성합니다.
4. **Windows `LLP64` ABI로 인한 C/Java FFI 메모리 깨짐 방지**:
   - Linux/macOS에서 C의 `long`은 8바이트지만 Windows MSVC에서는 4바이트입니다.
   - `synop-ffi`의 모든 `#[repr(C)]` 구조체(`SynopTensorDesc`, `SynopStatus`, 핸들, IR Builder 인자)는 오직 `i32`/`i64`/`u64`/`usize` (`int32_t`/`int64_t`/`uint64_t`/`uintptr_t`)만 사용해 3대 OS 바이너리 레이아웃을 100% 일치시킵니다.

---

## 4. 3-OS 지속 검증 전략 (CI Portability Matrix)

모든 PR 및 릴리스는 아래 3대 OS 매트릭스에서 동일한 수치·병렬성·JIT·FFI 테스트를 통과해야 머지됩니다:
- **Linux**: `x86_64` (AVX2/AVX-512, `manylinux_2_28`) + `aarch64` (NEON) — CUDA/ROCm/CPU
- **Windows**: `x86_64-pc-windows-msvc` + `aarch64-pc-windows-msvc` — CUDA/Vulkan/DirectML/CPU
- **macOS**: `aarch64-apple-darwin` (Apple Silicon Metal + `MAP_JIT` + QoS P/E-Core)
