# OS PAL과 런타임 `dlopen` 드라이버 로딩

:::tldr
- **해결하는 문제** | 빌드 시점에 벤더 GPU SDK를 직접 링크하면 SDK가 없는 머신에서 빌드·실행이 깨지고, `fork()`나 악성 아카이브 경로가 런타임 장애·보안 사고를 일으키는 문제.
- **동작 경로** | 검색 정책 확인 -> 단일 오픈(`dlopen`) -> 필수 심볼·ABI 버전 검증 -> `ForkEpochStamp` 기록 -> 경로 검증(`PathNormalizer`)
- **런타임 비용** | 경로 검증 타입 `0 B`; 드라이버 탐색은 초기화 시 한 번만 수행하며, 드라이버가 없으면 종료 대신 CPU 폴백 상태를 반환합니다.
:::

---

## 1. 먼저 알아둘 핵심 용어

이 문서에서 다루는 운영체제·로더 관련 용어의 정확한 뜻을 먼저 정리합니다.

- **`OS PAL` (Operating System Platform Abstraction Layer, 운영체제 추상화 계층)**: Linux, Windows, macOS마다 다른 파일 열기·라이브러리 로딩·경로 규칙을 하나의 공통 인터페이스 뒤에 감추는 얇은 계층입니다. 상위 코드는 운영체제별 조건 분기 없이 같은 함수를 호출합니다.
- **동적 링크와 `dlopen` / `dlsym` / `dlclose`**:
  - **빌드 시점 링크**는 프로그램을 만들 때 `libcuda.so.1` 같은 외부 라이브러리를 미리 묶어 두는 방식입니다. 실행 머신에 해당 파일이 없으면 `main()` 실행 전에 종료됩니다.
  - **`dlopen`**은 프로그램이 **실행 중일 때** 공유 라이브러리(`.so`/`.dll`/`.dylib`)를 여는 운영체제 함수입니다. **`dlsym`**은 연 라이브러리에서 원하는 함수 주소를 이름으로 찾고, **`dlclose`**는 사용을 마친 라이브러리를 메모리에서 내립니다.
- **`ABI` (Application Binary Interface, 응용 프로그램 이진 인터페이스)**: 컴파일된 두 코드가 함수를 호출하고 데이터를 주고받을 때 맞아야 하는 이진 규격(함수 이름, 인자 크기, 구조체 배치, 버전)입니다. 드라이버 버전이 낮아 `ABI`가 맞지 않으면 호출 즉시 메모리가 깨질 수 있습니다.
- **`TOCTOU` (Time-Of-Check to Time-Of-Use)**: 파일이 있는지 **검사한 시점**과 실제로 **여는 시점** 사이에 다른 파일로 바뀌어 버리는 경쟁 상태 버그입니다. 한 번 연 핸들에서 바로 심볼과 버전을 검사하면 이 틈이 사라집니다.
- **`fork()`**: Linux/Unix에서 실행 중인 부모 프로세스를 복제해 자식 프로세스를 만드는 시스템 호출입니다. Python `multiprocessing`의 기본 동작이며, 살아 있는 GPU 드라이버 핸들을 자식에게 그대로 물려주면 프로세스 식별자 불일치로 행(hang)이나 메모리 손상이 발생합니다.
- **`CWD` 하이재킹 (Current Working Directory Hijacking)**: 현재 작업 폴더에 가짜 `libcuda.so`나 `foo.dll`을 놓아 프로그램이 시스템 정식 드라이버 대신 악성 파일을 열도록 유도하는 기법입니다.
- **경로 탈출 / `ZIP-slip`과 심볼릭 링크**: 압축 파일이나 플러그인 항목 이름에 `../../evil.so` 같은 상위 폴더 이동(`..`)을 넣어 허용된 디렉터리 밖의 파일을 덮어쓰거나 읽는 취약점입니다. **심볼릭 링크**는 다른 경로를 가리키는 파일이므로, 검사 없이 따라가면 정해진 폴더 밖으로 빠져나갈 수 있습니다.
- **`RAII` (Resource Acquisition Is Initialization)**: 객체가 만들어질 때 자원을 열고, 그 객체가 수명을 다해 사라질 때(`Drop`) 자동으로 자원을 정리하는 패턴입니다. `dlclose` 호출 누락이나 순서 실수를 줄입니다.

---

## 2. 발생하는 문제와 SynOP의 해결 방향

CUDA·ROCm·Vulkan 같은 GPU SDK를 빌드 시점에 직접 링크하면 모든 개발 PC와 CI 서버에 수 GB짜리 툴킷을 설치해야 합니다. 더 큰 문제는 CPU 전용 환경에서 프로그램이 오류 처리 코드에 닿기도 전에 동적 링커 오류로 즉시 종료된다는 점입니다.

SynOP은 운영체제 호출을 `synop_hal::pal`의 `OsPal`로 격리하고, 드라이버 파일 탐색과 심볼 로딩을 실행 시점(`dlopen`/`dlsym`)으로 미룹니다. 동시에 다음 네 가지 규칙으로 런타임 안정성과 보안을 유지합니다.

1. **검색 경로 제한**: 기본적으로 시스템 라이브러리 경로만 허용해 현재 작업 폴더(`CWD`) 하이재킹을 차단합니다.
2. **단일 오픈 프로브**: 파일을 한 번만 열고 그 핸들에서 필수 심볼과 최소 `ABI` 버전을 함께 검사해 `TOCTOU`를 없앱니다.
3. **종료 순서 고정**: GPU 컨텍스트와 작업 도구가 모두 정리된 뒤에만 `dlclose`가 실행되도록 소유 구조를 배치합니다.
4. **`fork()` 및 경로 탈출 차단**: 프로세스 번호 도장(`ForkEpochStamp`)과 경로 정규화(`PathNormalizer`)로 복제된 자식 핸들과 `ZIP-slip`을 거부합니다.

---

## 3. 핵심 구조

:::cards
@card [OS 계층] `OsPal` (`backend.rs`)
외부 크레이트 없이 POSIX `dlopen`/`dlsym`/`dlclose`/`dlerror` 호출을 감쌉니다. 상위 모듈(`loader.rs`)에는 운영체제별 조건 분기(`#[cfg(target_os)]`)가 없습니다.

@card [라이브러리 핸들] `DynamicLib` · `RawSymbolPtr`
`RAII`로 열린 라이브러리 핸들을 소유하고, 스레드 간 이동이 금지된 심볼 포인터로 함수 주소를 꺼냅니다. 함수 포인터 변환 시 크기와 정렬을 컴파일 시점에 검증합니다.

@card [프로브] `DriverProbeSpec` · `SymbolResolver`
후보 파일 이름을 한 번만 열어 필수 심볼 목록과 최소 `ABI` 버전을 확인합니다. 결과는 `Found`, `NotInstalled`(CPU 안전 폴백), `IncompatibleAbi` 세 가지 중 하나로 반환됩니다.

@card [경로 방화벽] `PathNormalizer` (`0 B`)
상위 폴더 이동(`..`), 역슬래시(`\`), 드라이브 콜론(`:`), 제어 문자, `4096 B` 초과 경로, 심볼릭 링크 탈출, Windows 예약어(`CON`–`LPT9`)를 차단합니다.
:::

```mermaid
flowchart TD
    subgraph UPPER["상위 계층 (운영체제 조건 분기 없음)"]
        SPEC["DriverProbeSpec::probe()<br/>후보 목록 · 필수 심볼 · 최소 ABI 버전"]:::copper
        PATH["아카이브 / 플러그인 로더<br/>PathNormalizer::join_confined()"]:::copper
    end

    subgraph PAL_MOD["synop_hal::pal (OS 추상화 · 보안 경계)"]
        POL["LibrarySearchPolicy<br/>CWD 하이재킹 차단 정책"]:::teal
        LIB["DynamicLib + SymbolResolver<br/>단일 오픈 핸들 · RAII 수명 관리"]:::teal
        FORK["ForkEpochStamp<br/>부모/자식 PID 불일치 감지"]:::teal
        OS["OsPal (backend.rs)<br/>dlopen / dlsym / dlclose"]:::teal
    end

    subgraph OUT["명시적 런타임 결과"]
        FOUND["Found<br/>Arc&lt;DynamicLib&gt; + 경로 + ABI 버전"]
        NONE["NotInstalled<br/>크래시 없이 CPU 폴백"]
        BAD["IncompatibleAbi<br/>누락 심볼 또는 낮은 ABI 버전"]
    end

    SPEC --> POL --> LIB --> OS
    PATH --> OS
    LIB --> FORK
    OS --> FOUND & NONE & BAD
```

---

## 4. 기존 방식과 차이

:::compare
@col bad 빌드 시점 벤더 SDK 직접 링크
- 모든 개발 환경과 CI 러너에 CUDA·ROCm SDK 설치가 필요합니다.
- CPU 전용·CUDA 버전별·ROCm별 바이너리나 패키지를 따로 빌드해야 합니다.
- 드라이버가 없는 머신에서는 오류 처리 코드가 실행되기 전에 프로세스가 종료됩니다.
- `dlclose`가 너무 일찍 호출되면 사용 중인 GPU 코드가 언로드되어 크래시할 수 있습니다.

@col good SynOP 런타임 `dlopen` / `dlsym` (`synop_hal::pal`)
- 벤더 SDK 없이 단일 바이너리로 컴파일됩니다.
- 후보를 한 번만 열어 `Found`, `NotInstalled`, `IncompatibleAbi`를 타입 안전하게 돌려줍니다.
- `LibrarySearchPolicy`가 기본값으로 현재 작업 폴더(`CWD`) 라이브러리 하이재킹을 막습니다.
- vtable 구조체 마지막 필드에 `_lib: Arc<DynamicLib>`을 두어 GPU 컨텍스트가 `dlclose`보다 먼저 해제됩니다.
:::

---

## 5. `fork()` 감지와 경로 탈출 차단 흐름

Python에서 `multiprocessing`의 `fork()` 방식을 쓰면 부모가 연 GPU 드라이버 핸들이 자식 프로세스에 그대로 복사됩니다. SynOP은 핸들을 만들 때 `(pid, epoch)`를 `ForkEpochStamp`에 기록해 두고, 사용 전 `verify_current()`로 현재 프로세스 ID와 비교합니다. 값이 다르면 오래된 GPU 핸들 사용을 즉시 거부합니다.

또한 사이드카 플러그인이나 모델 아카이브를 열 때는 `PathNormalizer`가 먼저 문자열 규칙을 검사하고(`validate_archive_entry`), 이어서 실제 파일시스템의 심볼릭 링크 탈출 여부(`join_confined`)를 차단합니다.

```mermaid
sequenceDiagram
    autonumber
    participant Parent as 부모 프로세스 (PID 100)
    participant Pal as OsPal / DynamicLib
    participant Child as 포크된 자식 (PID 101)
    participant Guard as PathNormalizer (0 B)

    Parent->>Pal: DynamicLib::open_arc("libcuda.so.1", SystemOnly)
    Pal-->>Parent: Arc&lt;DynamicLib&gt; + ForkEpochStamp(pid=100, epoch=100)
    Parent->>Child: multiprocessing fork()
    Child->>Pal: stamp.verify_current()
    Pal-->>Child: Err((100, 101)) — 복제된 구 GPU 핸들 차단
    Note over Child,Guard: 외부 플러그인 · 아카이브 로드 직전:
    Child->>Guard: join_confined(base_dir, "../../evil.so")
    Guard-->>Child: Err(LoaderError::PathTraversal)
```

:::steps
#### 1. 열기 전 검색 정책과 문자열 검사
`DynamicLib::open`은 내부 NUL(`\0`) 바이트가 포함된 경로를 거부합니다(`LoaderError::InteriorNul`). `ExplicitAbsPathOnly` 정책에서는 상대 경로가 `LoaderError::PolicyViolation`으로 차단됩니다.

#### 2. 단일 오픈 핸들로 심볼·ABI 검증
`DriverProbeSpec::probe()`는 `DynamicLib::open_arc`로 연 같은 핸들에서 모든 `required_symbol`과 `abi_probe_fn`을 확인합니다. 경로 재조회나 재오픈이 없어 `TOCTOU`가 발생하지 않습니다.

#### 3. 드롭 순서 보장을 위한 필드 배치
Rust는 구조체 필드를 선언 순서(앞 -> 뒤)대로 해제합니다(RFC 1857). 모든 `*ApiVTable`의 마지막 필드에 `_lib: Arc<DynamicLib>`을 두어, 하위 GPU 핸들 정리가 끝난 뒤에만 `dlclose`가 호출됩니다.

#### 4. 아카이브 항목과 실제 경로의 이중 검증
`validate_archive_entry`로 빈 문자열, `4096 B` 초과, 제어 바이트(`< 0x20`), `\`, `:`, 선행 `/`, `.`, `..`, 후행 `.`/공백, Windows 예약어(`CON`–`LPT9`)를 걸러 낸 뒤, `join_confined`가 심볼릭 링크·리파스 포인트 탈출을 거부합니다.
:::

---

## 6. 현재 제약과 주의점

- **Python 멀티프로세싱 권장 방식**: `ForkEpochStamp`가 `fork()` 이후의 손상된 핸들 사용을 막아 주지만, GPU를 여러 워커에서 쓰려면 `spawn` 시작 방식을 사용하는 것이 안전합니다.
- **오프라인 검증 환경**: 실제 GPU 드라이버가 없는 머신이나 `CUDA_VISIBLE_DEVICES=`가 비어 있는 환경에서는 `NotInstalled` / CPU 폴백으로 동작하므로, CUDA/ROCm 드라이버 로딩 자체는 해당 하드웨어가 있는 노드에서만 확인됩니다.

---

:::details 구현 명세 (`LibrarySearchPolicy` · `PalError` · `LoaderError`)
| 타입 / 변형 | 크기 / 규칙 | 역할 |
| :--- | :--- | :--- |
| `LibrarySearchPolicy::SystemOnly` | `u8` (`0`) | OS 시스템 라이브러리 경로에서만 로드해 `CWD` 하이재킹 차단. |
| `LibrarySearchPolicy::SystemAndBundled` | `u8` (`1`) | 시스템 경로와 번들 사이드카 디렉터리 허용. |
| `LibrarySearchPolicy::ExplicitAbsPathOnly` | `u8` (`2`) | `validate_explicit_library_path`를 통과한 절대 경로만 허용. |
| `RawSymbolPtr` | `#[repr(transparent)] NonNull<c_void>` | `!Send + !Sync` 심볼 포인터; `transmute_fn`에서 크기·정렬 컴파일 시점 검증. |
| `ForkEpochStamp` | `pid: u32` + `epoch: u64` | `cur.pid != self.pid` 또는 `cur.epoch != self.epoch`이면 `fork()` 감지. |
| `PathNormalizer` | `0 B` ZST | `ZIP-slip`, 경로 탈출, 심볼릭 링크 탈출, 제어 바이트, `CON`–`LPT9` 차단. |
| `PalError` | `24 B` (`Copy`) | `NotFound`, `SymbolNotFound`, `PermissionDenied`, `InvalidArgument`, `OsRaw`. |
| `LoaderError` | `Display + Error + Send + Sync` | `LibraryNotFound`, `LoadFailed`, `SymbolNotFound`, `IncompatibleAbi`, `PolicyViolation`, `PathTraversal`, `SymlinkEscape`, `InteriorNul`, `InvalidUtf8Path`. |
:::
