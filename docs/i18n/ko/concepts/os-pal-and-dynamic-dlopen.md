# OS PAL과 동적 `dlopen`이란 무엇인가?

:::tldr
- **목표** | `synop_hal::pal`이 런타임 `dlopen`/`dlsym` 뒤에 OS 호출을 격리하고, `fork()`와 ZIP-slip 경로 공격을 차단하는 원리를 이해합니다.
- **파이프라인** | `LibrarySearchPolicy` -> `DynamicLib::open` -> `DriverProbeSpec::probe` -> `SymbolResolver` -> `ForkEpochStamp`
- **보장** | 컴파일 타임 벤더 SDK 링크 제로, CWD DLL 하이재킹 차단, RFC 1857 드롭 순서 보장 `dlclose`, 0바이트 `PathNormalizer`.
:::

---

## 1. OS PAL이란 무엇인가?

**OS 플랫폼 추상화 계층(PAL)**은 SynOP과 원시 운영체제 API 사이에 놓이는 얇은 경계입니다. `synop-hal`의 `loader.rs`에는 `#[cfg(target_os)]` 분기가 단 하나도 없으며, 모든 OS 호출을 `backend.rs`의 `OsPal`로 위임합니다.

이 분리 덕분에 드라이버 로딩, 심볼 해석, 경로 검증이 Linux·Windows·macOS에서 동일하게 동작합니다. GPU 드라이버가 없는 환경에서도 시작 시 크래시 대신 타입화된 `DriverProbeResult::NotInstalled`를 반환합니다.

:::cards
@card [모듈 037] `OsPal` · `ForkEpochStamp`
외부 크레이트 없이 POSIX `dlopen`/`dlsym`/`dlclose`/`dlerror`를 래핑합니다. `ForkEpochStamp`에 `(pid: u32, epoch: u64)`를 저장해 `fork()` 이후 자식 프로세스를 감지합니다.

@card [모듈 040] `DynamicLib` · `RawSymbolPtr`
RAII로 `RawLibHandle`을 소유하고 `!Send + !Sync` `RawSymbolPtr`로 심볼을 해석합니다. `transmute_fn`은 컴파일 타임에 함수 포인터 크기와 정렬을 검증합니다.

@card [프로브] `DriverProbeSpec` · `SymbolResolver`
OS별 후보 이름을 단 한 번만 열어 TOCTOU 경쟁 없이 프로브합니다. 필수 심볼과 `min_abi_version`을 확인한 뒤 `Arc<DynamicLib>`을 `Found`로 이동합니다.

@card [방화벽] `PathNormalizer` (0B ZST)
경로 탈출, 백슬래시, 드라이브 콜론, 제어 바이트, 심볼릭 링크, Windows 예약어(`CON`..`LPT9`)를 차단합니다. 상대 경로 길이는 최대 4096바이트로 제한합니다.
:::

```mermaid
flowchart TD
    subgraph UPPER["호출 계층 (cfg(target_os) 제로)"]
        SPEC["DriverProbeSpec::probe()<br/>후보 목록 + required_symbols + min_abi_version"]:::copper
        PATH["아카이브 / 플러그인 로더<br/>PathNormalizer::join_confined()"]:::copper
    end

    subgraph PAL_MOD["synop_hal::pal (OS 방화벽)"]
        POL["LibrarySearchPolicy<br/>SystemOnly / SystemAndBundled / ExplicitAbsPathOnly"]:::teal
        LIB["DynamicLib + SymbolResolver<br/>RAII RawLibHandle + RawSymbolPtr"]:::teal
        FORK["ForkEpochStamp<br/>pid: u32 + epoch: u64"]:::teal
        OS["OsPal (backend.rs)<br/>POSIX dlopen / dlsym / dlclose"]:::teal
    end

    subgraph OUT["안전한 런타임 결과"]
        FOUND["DriverProbeResult::Found<br/>Arc&lt;DynamicLib&gt; + path + abi_version"]
        NONE["DriverProbeResult::NotInstalled<br/>CPU 안전 폴백"]
        BAD["DriverProbeResult::IncompatibleAbi<br/>missing_symbol 또는 하위 ABI"]
    end

    SPEC --> POL --> LIB --> OS
    PATH --> OS
    LIB --> FORK
    OS --> FOUND & NONE & BAD
```

---

## 2. 왜 런타임 `dlopen`이 컴파일 타임 SDK 링크보다 유리한가?

빌드 시점에 SDK를 직접 링크하면 모든 빌드 머신에 수 GB짜리 벤더 툴킷을 설치해야 합니다. 더 큰 문제로, `libcuda.so.1`에 링크된 바이너리는 CPU 전용 머신에서 `main()`이 실행되기도 전에 동적 링커 오류로 종료됩니다.

런타임 `dlopen`/`dlsym`은 드라이버 탐색을 실행 시점으로 늦춥니다. 순수 Rust 바이너리 하나가 CUDA·ROCm·Vulkan·TPU SDK 없이 빌드되고 실행 환경의 실리콘에 맞춰 동작합니다.

:::compare
@col bad 컴파일 타임 벤더 SDK 링크
- 모든 개발자 노트북과 CI 러너에 CUDA·ROCm 등 벤더 SDK 설치가 강제됩니다.
- CPU 전용, CUDA 12.x, ROCm 타깃마다 별도 바이너리나 휠을 빌드해야 합니다.
- 드라이버가 없으면 애플리케이션 오류 처리 전에 프로세스가 즉시 종료됩니다.
- `dlclose` 순서가 어긋나면 GPU 컨텍스트 실행 도중 공유 라이브러리가 언로드될 수 있습니다.

@col good SynOP 런타임 `dlopen` / `dlsym` (`synop_hal::pal`)
- 벤더 SDK 없이 단일 순수 Rust 바이너리로 컴파일됩니다.
- `DriverProbeSpec::probe()`가 후보를 한 번만 열어 `Found`, `NotInstalled`, `IncompatibleAbi`를 반환합니다.
- `LibrarySearchPolicy`가 기본적으로 현재 작업 디렉터리(CWD) DLL 하이재킹을 차단합니다.
- vtable 구조체 마지막 필드에 `_lib: Arc<DynamicLib>`을 두어 GPU 컨텍스트가 `dlclose`보다 먼저 드롭됩니다(RFC 1857).
:::

---

## 3. `fork()` 감지와 ZIP-Slip 차단

두 가지 OS 수준 버그가 ML 런타임을 조용히 망가뜨립니다. Unix `fork()`를 넘어 살아 있는 GPU 컨텍스트를 상속하는 문제와, 악성 모델 아카이브를 대상 디렉터리 밖에 압축 해제하는 문제입니다.

Linux에서 Python `multiprocessing`의 기본 방식은 `fork()`입니다. 포크된 자식 프로세스는 부모의 드라이버 핸들을 그대로 복제해 프로세스 정체성 불일치로 행(hang)이나 GPU 메모리 손상을 일으킵니다.

`ForkEpochStamp::current()`는 컨텍스트 생성 시 `(std::process::id(), pid as u64)`를 기록합니다. `verify_current()`는 현재 PID·에포크를 비교해 포크가 감지되면 `Err((old_epoch, cur_epoch))`를 반환합니다.

```mermaid
sequenceDiagram
    autonumber
    participant Parent as 부모 프로세스 (PID 100)
    participant Pal as OsPal / DynamicLib
    participant Child as 포크된 워커 (PID 101)
    participant Zip as PathNormalizer (0B ZST)

    Parent->>Pal: DynamicLib::open_arc("libcuda.so.1", SystemOnly)
    Pal-->>Parent: Arc&lt;DynamicLib&gt; + ForkEpochStamp(pid=100, epoch=100)
    Parent->>Child: multiprocessing.fork()
    Child->>Pal: stamp.verify_current()
    Pal-->>Child: Err((100, 101)) — 구 GPU 핸들 차단
    Note over Child,Zip: 사이드카 플러그인·아카이브 로드 전:
    Child->>Zip: join_confined(base_dir, "../../evil.so")
    Zip-->>Child: Err(LoaderError::PathTraversal)
```

:::steps
#### 1. 열기 전 `LibrarySearchPolicy` 강제
`DynamicLib::open`은 내부 NUL 바이트를 거부합니다(`LoaderError::InteriorNul`). `ExplicitAbsPathOnly` 정책에서는 상대 경로가 `LoaderError::PolicyViolation`으로 실패합니다.

#### 2. 단일 오픈 프로브로 TOCTOU 경쟁 제거
`DriverProbeSpec::probe()`는 `DynamicLib::open_arc`로 연 동일 핸들에서 모든 `required_symbol`과 `abi_probe_fn`을 검사합니다. 경로 재조회나 재오픈이 발생하지 않습니다.

#### 3. RFC 1857 드롭 순서에 맞춘 vtable 필드 배치
Rust는 구조체 필드를 앞에서 뒤 순서로 드롭합니다. 모든 `*ApiVTable`은 `_lib: Arc<DynamicLib>`을 **마지막** 필드로 두어 드라이버 핸들이 `dlclose` 전에 정리되게 합니다.

#### 4. `PathNormalizer`로 아카이브 항목과 명시적 경로 검증
`validate_archive_entry`는 빈 문자열, 4096바이트 초과, `< 0x20` 제어 바이트, `\`, `:`, 선행 `/`, `.`, `..`, 후행 `.`/공백, Windows 예약어(`CON`–`LPT9`)를 차단합니다. 이어서 `join_confined`가 기존 심볼릭 링크·리파스 포인트를 거부합니다(`LoaderError::SymlinkEscape`).
:::

---

## 4. API 및 보안 정책 레퍼런스

:::details `LibrarySearchPolicy`, `PalError`, `LoaderError` 매트릭스
| 타입 / 변형 | 크기 / 규칙 | 역할 |
| :--- | :--- | :--- |
| `LibrarySearchPolicy::SystemOnly` | `u8` (`0`) | OS 시스템 라이브러리 경로에서만 로드해 CWD 하이재킹을 차단합니다. |
| `LibrarySearchPolicy::SystemAndBundled` | `u8` (`1`) | 시스템 경로와 번들 사이드카 디렉터리를 허용합니다. |
| `LibrarySearchPolicy::ExplicitAbsPathOnly` | `u8` (`2`) | `validate_explicit_library_path`로 정규화된 절대 경로만 허용합니다. |
| `RawSymbolPtr` | `#[repr(transparent)] NonNull<c_void>` | `!Send + !Sync` 심볼 포인터; `transmute_fn`에서 크기·정렬을 컴파일 타임 검증합니다. |
| `ForkEpochStamp` | `pid: u32` + `epoch: u64` | `cur.pid != self.pid` 또는 `cur.epoch != self.epoch`이면 `fork()`로 판정합니다. |
| `PathNormalizer` | `0 B` ZST | ZIP-slip(`..`, `\`, `:`, 선행 `/`, 제어 바이트, `CON`–`LPT9`, 심볼릭 링크)을 차단합니다. |
| `PalError` | `24 B` (`Copy`) | OS 수준 오류 열거형: `NotFound`, `SymbolNotFound`, `PermissionDenied`, `InvalidArgument`, `OsRaw`. |
| `LoaderError` | `Display + Error + Send + Sync` | `LibraryNotFound`, `LoadFailed`, `SymbolNotFound`, `IncompatibleAbi`, `PolicyViolation`, `PathTraversal`, `SymlinkEscape`, `InteriorNul`, `InvalidUtf8Path`를 포함합니다. |
:::
