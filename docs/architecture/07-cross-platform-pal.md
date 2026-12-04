# 07. Cross-Platform OS Abstraction Architecture (`synop-hal::pal`)

> **Status**: Design Frozen — Baseline v1.3 (Windows · Linux · macOS 13-Row PAL & Zero-OpenMP Portability Baseline)
> **Diagrams**: [13-cross-platform-os-pal-matrix.puml](diagrams/02-deployment/puml/13-cross-platform-os-pal-matrix.puml) ([PNG](diagrams/02-deployment/rendered/13-cross-platform-os-pal-matrix.png)) · [02-hal-pal-and-parallel-cpu.puml](diagrams/03-component/puml/02-hal-pal-and-parallel-cpu.puml) ([PNG](diagrams/03-component/rendered/02-hal-pal-and-parallel-cpu.png)) · Atomic Class Views: [037](diagrams/06-class/puml/037-pal-backend-firewall-and-os-impls.puml)–[042](diagrams/06-class/puml/042-pal-csprng-clock-crash-process-fork.puml) ([10-class-architecture.md](10-class-architecture.md))

---

## 1. 핵심 설계 원칙: "PAL 외부 `#[cfg(target_os)]` 0줄"

초장기 멀티-OS 딥러닝 프레임워크에서 가장 흔한 실패 원인은 OS별 분기(`#[cfg(target_os = "windows")]` 등)가 텐서·JIT·서빙·FFI 코드 곳곳에 퍼져 한 OS를 수정하면 다른 OS가 깨지는 현상이다.

SynOP은 이를 아키텍처와 CI 게이트(`GATE-02`, `GATE-03`, `GATE-06`) 레벨에서 차단한다:
- **단일 OS 격리 벽 (`synop-hal::pal`)**: OS 커널 API 호출은 오직 `synop-hal/src/pal/` 내부의 `linux.rs` / `windows.rs` / `macos.rs` 3개 모듈에만 존재한다. 총 11개 PAL 컴포넌트가 아래 **13행 OS 격리 매트릭스**와 1:1 정합한다.
- **상위 전 계층 100% OS-Agnostic**: `synop-hal::cpu`(스케줄러/BLIS), `synop-compute`, `synop-tensor`, `synop-nn`, `synop-inspect`, `synop-model`, `synop-serve`, `synop-framework`, `synop-translate` 및 `synop-ffi` 코어는 OS 종류를 알지 못하며 오직 `pal`의 통일 인터페이스만 호출한다(`#[cfg(target_os)]` · `windows_sys` · `libc` · `pthread_atfork` 참조 **0건**).
- **가속기 드라이버 런타임 동적 로딩 & Zero-OpenMP**: CUDA/ROCm/Vulkan/Metal/DirectML/NCCL/RDMA 드라이버를 컴파일 시 정적 링크하지 않고 실행 시 `pal::DynamicLib`으로 탐색·로딩하며, 외부 OpenMP 런타임과 정적 NUMA 라이브러리 링크를 0건으로 유지한다. 따라서 가속기 SDK가 없는 일반 사용자의 Windows/Linux/macOS 환경에서도 **동일한 단일 바이너리**가 깨지지 않고 실행된다.

---

## 2. 3대 OS(Linux · Windows · macOS) 13대 핵심 차이점과 정밀 해결책

| # | 시스템 영역 | Linux (`x86_64` / `arm64`) | Windows (`x86_64` / `arm64`) | macOS (`Apple Silicon` / `x86_64`) | `synop-hal::pal` 통일 추상화 |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **저지연 스레드 대기 (Hybrid Spin-Park)** | `futex(FUTEX_WAIT / WAKE)` | `WaitOnAddress` / `WakeByAddressSingle` | `ulock` / `os_unfair_lock` + `condvar` | `pal::FutexWord` (32-bit atomic wait/wake, `SyncBarrier` 백킹) |
| **2** | **CPU 코어 피닝 · NUMA · P/E-Core 분리** | `sched_setaffinity`, `/sys/devices/system/cpu`, `/sys/devices/system/node` (**런타임 sysfs 토폴로지 탐색 + 병렬 워커 First-Touch Slab 초기화**; 컴파일 타임 정적 NUMA 라이브러리 링크 및 사후 페이지 마이그레이션 금지, 필요 시 선택적 `pal::DynamicLib` 1회 캐싱) | `SetThreadGroupAffinity` *(64코어 초과 Processor Group 필수 대응)*, `GetLogicalProcessorInformationEx`, `VirtualAllocExNuma` | **OS가 하드 코어 피닝 금지** → `pthread_set_qos_class_self_np` (`USER_INTERACTIVE` = P-Core 추론 / `UTILITY` = E-Core 포렌식) + `sysctl hw.perflevel*` | `pal::TopologyInfo` + `pal::PinPolicy` (`HardCorePin` on Linux/Win, `QosTierSplit` on macOS) |
| **3** | **캐시라인/THP 정렬 메모리 · 64b Zero-Copy `mmap`** | `posix_memalign` (64B / `>= 2 MiB` 청크 **실제 2 MiB 경계 정렬 + `MADV_HUGEPAGE`** + 64B 테일 패딩), `mmap(MAP_PRIVATE)` + `madvise(MADV_WILLNEED)`, `mlock` | `_aligned_malloc`, **64-bit `LARGE_INTEGER` + UTF-16 `CreateFileW`** + `CreateFileMappingW` / `MapViewOfFile` *(4 GiB 절단 차단)*, `PrefetchVirtualMemory`, `VirtualLock` | `posix_memalign` (**Apple Silicon `CACHE_LINE_BYTES = 128B`** L2 정렬), `mmap(MAP_PRIVATE)` + `madvise(MADV_WILLNEED)`, `mlock` *(UMA에서 Metal 버퍼와 물리 페이지 공유)* | `pal::AlignedMem`, `pal::MappedFile`(64b), `pal::PinnedMem` |
| **4** | **In-Memory JIT 실행 메모리 (W^X 보안)** | `mmap(RW)` → 코드 기록 → `mprotect(RX)` + I-cache flush | `VirtualAlloc(PAGE_READWRITE)` → 코드 기록 → `VirtualProtect(PAGE_EXECUTE_READ)` + `FlushInstructionCache` | **Apple Silicon 필수 규약**: `mmap(RWX, MAP_JIT)` + 쓰기 전 `pthread_jit_write_protect_np(0)` → 쓰기 후 `pthread_jit_write_protect_np(1)` + `sys_icache_invalidate` | `pal::JitCodeBuffer` (RAII 쓰기→실행 상태 전이 강제, W^X 위반 컴파일 타임 차단) |
| **5** | **공유 라이브러리 · RPATH · 호출 규약 (`.so`/`.dll`/`.dylib`)** | `dlopen` / `dlsym`, `lib*.so`, ELF, SysV ABI, **`$ORIGIN` RPATH 전용** (`CMAKE_INSTALL_RPATH_USE_LINK_PATH` 금지) | **`LoadLibraryExW`**: 드라이버는 `LOAD_LIBRARY_SEARCH_SYSTEM32 \| DEFAULT_DIRS`, 사이드카 번들은 **`LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR \| DEFAULT_DIRS`**(런타임 `PATH` 변조 금지), PE/COFF, MS x64 ABI | `dlopen` / `dlsym`, `lib*.dylib`, Mach-O, **`@loader_path` / `@rpath`**(사후 `install_name_tool`·`_dyld_image_count()` 금지), **`-weak_framework Foundation/Metal/IOKit`** + **`include_bytes!` MSL**, Hardened Runtime + `codesign` | `pal::DynamicLib` (`LibSearchPolicy::{SystemDriver, SidecarBundle}`) + `extern "C"` ABI 매핑 |
| **6** | **GPU / NPU 백엔드 런타임 매핑** | `libcuda.so`, `libamdhip64.so`, `libvulkan.so.1`, `libtpu.so`, AVX-512/AVX2/NEON/SVE/RVV | `nvcuda.dll`, `amdhip64.dll`, `vulkan-1.dll`, `DirectML.dll` (Windows NPU/GPU), AVX-512/AVX2 | `Metal.framework` (약링크 UMA Zero-Copy + 3단 AOT 메탈립), `CoreML`/`ANE`, `MoltenVK`, ARM64 NEON/AMX | `pal::AcceleratorProbe` + `VersionedDriverLoader` (`CARGO_CFG_TARGET_*` 100% 크로스-컴파일) |
| **7** | **파일 경로 · IPC 공유 메모리 · GPU VMM `HandleTransfer`** | POSIX UTF-8, `shm_open` / UDS + **GPU VMM IPC**: `pidfd_open`/`pidfd_getfd` (커널 ≥5.6, 하드코딩 시스콜 번호 금지) 또는 `SCM_RIGHTS` + MNNVL `CUmemFabricHandle` | UTF-16(`WideChar`) + `\\?\` 긴 경로, `CreateFileMappingW` Named Shared Mem / Named Pipe + **GPU VMM IPC**: `DuplicateHandle` / `CU_MEM_HANDLE_TYPE_WIN32` | POSIX UTF-8 *(APFS 대소문자 무감 주의)*, `shm_open` / Mach VM / IOSurface 핸들 | `pal::PathUtil` + `pal::SharedMemIpc` + **`pal::HandleTransfer`** |
| **8** | **C-ABI 정수 크기 (LP64 vs LLP64) & CRT** | `long` = 64-bit (LP64), `glibc` (`manylinux_2_28`) | **`long` = 32-bit (LLP64)**, 순수 MSVC **`ucrt` + SRWLOCK** (`msvcp140.dll` 의존성 0건) | `long` = 64-bit (LP64), Universal (`arm64`+`x86_64`) | `synop.h`에서 `long`/`int` 전면 금지 → 고정폭 `int32_t`, `int64_t`, `uint64_t`, `uintptr_t` 전용 |
| **9** | **암호학적 난수 시드 (`Csprng`)** | `getrandom(2)` | `BCryptGenRandom` | `CCRandomGenerateBytes` | **`pal::Csprng`** (`steady_clock` 시드 충돌 해소 · P2P 64b `alloc_id` 생성) |
| **10** | **고해상도 단조 시계 & CPU 사이클 (`Clock`)** | `CLOCK_MONOTONIC` + `rdtsc`/`cntvct_el0` | `QueryPerformanceCounter` + `__rdtsc` | `mach_continuous_time` + `cntvct_el0` | **`pal::Clock`** (프로파일러 · 타임아웃 · 워치독 공용 단조 타임스탬프) |
| **11** | **환경 스냅샷 & OS 스레드 명명 (`EnvSnapshot` & `ThreadMeta`)** | 부팅 시 1회 불변 `env` 스냅샷 + `pthread_setname_np` | 부팅 시 1회 불변 `env` 스냅샷 + `SetThreadDescription` | 부팅 시 1회 불변 `env` 스냅샷 + `pthread_setname_np` | **`pal::EnvSnapshot` & `pal::ThreadMeta`** (런타임 `getenv`/`setenv` 데이터 레이스 원천 차단) |
| **12** | **크래시 진단 & 비동기-시그널 안전 기록 (`CrashDiag`)** | Out-of-process Watchdog 또는 `sigaltstack` + async-signal-safe `write(2)` | `SetUnhandledExceptionFilter` + Out-of-process MiniDump | `sigaltstack` + async-signal-safe `write(2)` / Mach Exception Port | **`pal::CrashDiag`** (시그널 핸들러 내 힙 할당·락·`malloc` 영구 차단) |
| **13** | **POSIX Fork 세대 보호 (`ForkGuard`)** | `pthread_atfork` 1회 등록 + 단조 `FORK_GENERATION: AtomicU64(Acquire)` | 정적 no-op (`fork(2)` 미존재) | `pthread_atfork` 1회 등록 + 단조 `FORK_GENERATION: AtomicU64(Acquire)` | **`pal::ForkGuard`** (`fork_generation()`, No-GIL `Mutex`/`OnceLock` 기반 CUDA/ROCm/Metal/Vulkan/NPU 전 가속기 대칭 포크 보호) |

---

## 3. 초기 설계에 반드시 못 박아야 하는 3-OS 핵심 함정 6선

1. **Apple Silicon(macOS)의 `MAP_JIT` W^X 강제**:
   - Linux/Windows처럼 메모리에 기계어를 기록한 뒤 실행 권한만 바꾸면 macOS Apple Silicon에서 JIT 코드 첫 실행 순간 `SIGBUS`로 강제 종료된다.
   - `pal::JitCodeBuffer`가 `write_code(|buf| ...)` 클로저 안에서 `MAP_JIT` 쓰기 잠금 해제 → 기계어 복사 → I-cache 무효화 → 쓰기 재잠금을 RAII로 강제한다.
2. **Windows 64코어 초과 서버의 `Processor Group`**:
   - Windows는 64개 초과의 논리 코어를 여러 Processor Group으로 나눈다. 구형 `SetThreadAffinityMask`는 128코어 워크스테이션에서 절반(64코어)만 사용한다.
   - `pal::PinPolicy`는 처음부터 `SetThreadGroupAffinity`를 사용해 모든 물리 코어와 NUMA 노드를 100% 활용한다.
3. **macOS의 하드 코어 피닝 불가 → P-Core / E-Core QoS 계층화**:
   - macOS 커널은 일반 프로세스가 특정 코어 번호에 스레드를 고정하는 것을 허용하지 않는다.
   - `CorePartition::Inference`는 `QOS_CLASS_USER_INTERACTIVE`(고성능 P-Core 유도), `CorePartition::Inspect`는 `QOS_CLASS_UTILITY`(효율 E-Core 유도)로 매핑해 동일한 추론-분석 간섭 격리 효과를 달성한다.
4. **Windows `LLP64` ABI로 인한 C/Java FFI 메모리 깨짐 방지**:
   - Linux/macOS에서 C의 `long`은 8바이트지만 Windows MSVC에서는 4바이트다.
   - `synop-ffi`의 모든 `#[repr(C)]` 구조체(`SynopTensorDesc`, `SynopScalar`, `SynopStatus`, 핸들, IR Builder 인자)는 오직 고정폭 정수(`int32_t`/`int64_t`/`uint64_t`/`uintptr_t`)만 사용해 3대 OS 바이너리 레이아웃을 100% 일치시킨다.
5. **Windows 다중 DLL 경계 `thread_local` / `constexpr` 페널티 → 내부 12크레이트 정적 `rlib` 모놀리스**:
   - Windows PE/COFF에서 프레임워크 내부 계층을 다중 DLL로 분할하면 `dllexport`/`dllimport` 경계마다 `thread_local` 심볼 컴파일 오류(`C2492`), 16B 초과 값 반환 시 `sret` 간접 복사, `*_API` 매크로 매트릭스 폭발이 발생한다.
   - SynOP은 내부 12개 워크스페이스 크레이트를 **정적 `rlib` 모놀리스**로 링크하고 오직 `synop-ffi::core`의 단일 `cdylib`(`libsynop.dll/.so/.dylib`, ≤512 심볼)만 외부에 노출한다.
6. **Windows `msvcp140.dll` (`WinError 1114`) · DLL `PATH` 하이재킹 & OpenMP 이중 런타임 종결**:
   - C++ STL 런타임(`msvcp140.dll`) 동적 의존은 Windows 배포 환경에서 `WinError 1114`와 CRT 불일치 크래시를 유발하고, 런타임 `os.environ["PATH"]` 변조는 DLL 하이재킹 보안 취약점을 만든다. 또한 외부 OpenMP(`libomp`/`libgomp`/`vcomp`)는 OS별 이중 런타임 충돌(`KMP_DUPLICATE_LIB_OK`)과 GOMP 전-팀 기상 스톨을 야기한다.
   - SynOP은 순수 Rust `ucrt` + SRWLOCK 직결 `cdylib`(`msvcp140.dll` 0의존), `LoadLibraryExW(LOAD_LIBRARY_SEARCH_SYSTEM32 | LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR)` 전용 로딩, 그리고 `synop-hal::cpu` 자체 `IsolatedWorkStealingPool`(**외부 OpenMP 링크·번들링 0건**)으로 세 문제를 원천 종결한다.

---

## 4. 3-OS 지속 검증 전략 (CI Portability Matrix & Governance Gates)

모든 PR 및 릴리스는 아래 3대 OS 타깃 매트릭스와 자동 거버넌스 게이트(`GATE-02`, `GATE-03`, `GATE-06`)를 통과해야 머지된다.

### 4.1 3-OS 타깃 빌드·테스트 매트릭스
- **Linux**:
  - `x86_64-unknown-linux-gnu` (AVX2/AVX-512, `manylinux_2_28`) — CUDA/ROCm/CPU
  - `aarch64-unknown-linux-gnu` (NEON/SVE, **`.cargo/config.toml` 필수 링커·코드젠 프로파일**: `-Wl,-z,max-page-size=0x10000` 64 KiB 페이지 호환 · `-Wl,--stub-group-size=0x2000000` 32 MiB 브랜치 베니어 · `-C force-frame-pointers=yes`) — CUDA/CPU
- **Windows**: `x86_64-pc-windows-msvc` + `aarch64-pc-windows-msvc` — 순수 `ucrt`, CUDA/Vulkan/DirectML/CPU
- **macOS**: `aarch64-apple-darwin` (Apple Silicon `128B` 캐시라인 · `-weak_framework Metal*` · `include_bytes!` MSL · `MAP_JIT` · QoS P/E-Core)

### 4.2 자동 이식성 CI 게이트
1. **PAL 외부 `#[cfg(target_os)]` 0줄 린트 (`GATE-02`)**: `synop-hal/src/pal/` 외부 전체 크레이트에서 `#[cfg(target_os)]` · `windows_sys` · `libc` · `pthread_atfork` 참조 **0건** 강제.
2. **100% `CARGO_CFG_TARGET_*` 크로스-컴파일 순수성 (`GATE-02`)**: `build.rs`는 오직 `OUT_DIR` 산출물과 `CARGO_CFG_TARGET_*` 환경 변수만 참조하며, 호스트 실행 프로브(`CHECK_C_SOURCE_RUNS`류) 및 소스 트리 오염을 금지한다.
3. **Zero-OpenMP · Zero-`msvcp140` · Zero-정적 SDK/NUMA 링크 감사 (`GATE-03`)**: `libsynop` 및 `synop-hal` 링크 단위에서 벤더 SDK · 정적 NUMA 라이브러리 · `libomp`/`libgomp`/`vcomp` · `msvcp140.dll` · whole-archive · `.init_array`/`#[ctor]` **0건** 검증.
4. **3-OS RPATH 및 코드 서명 감사 (`GATE-06`)**: Linux `readelf -d`(`$ORIGIN` 전용), macOS `otool -l`(중복 `LC_RPATH`·호스트 절대 경로 0건) & `codesign --verify`, Windows `dumpbin /DEPENDENTS`(무-`msvcp140`) 자동 검증.
