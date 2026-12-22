# 다중 프로그래밍 언어 지원과 언어 간 ABI

:::tldr
- **목표 (다중 프로그래밍 언어 지원)** | 딥러닝 엔진 코어를 언어마다 6번 다시 짜지 않고, **단일 Rust 코어 하나를 Python · TypeScript · C99/C++20 · C#/Unity · Java 23/Kotlin · Rust 6개 개발 언어에서 동일한 성능과 동작으로 공유**합니다.
- **해결책 (언어 간 C99 ABI)** | 모든 언어의 공통 공약수인 **순수 C99 ABI**(`libsynop_ffi`, `1,798`개 심볼)를 중간 경계로 채택하고, 그 경계 위에 `ffi_guard`(`catch_unwind` 패닉 방화벽) · `1032B` `!needs_drop` TLS `ErrorSlot` · **4계층 POD 크기 검증**(`180`개 구조체)을 두어 언어 간 충돌과 메모리 오염을 원천 차단합니다.
- **지원 생태계** | Python(`PyO3` 연구·학습) · TypeScript(`Node-API v9` 웹/서버) · C99/C++20(`-fno-exceptions -fno-rtti` Unreal/임베디드) · C#(`netstandard2.1` + IL2CPP Unity) · Java 23(`Panama FFM`)/Kotlin(Android/iOS 백엔드).
:::

---

## 1. 왜 다중 프로그래밍 언어 지원에 언어 간 ABI를 쓰는가?

AI 모델은 보통 Python으로 연구하지만, 실제 서비스는 웹 서버(TypeScript), 게임 엔진(C++/Unreal · C#/Unity), 엔터프라이즈·모바일 백엔드(Java/Kotlin · Android/iOS), 시스템 런타임(Rust/C) 등 **서로 다른 언어 환경**에서 돌아갑니다.

이를 해결하는 가장 흔한 방법은 언어마다 엔진을 따로 구현하는 것이지만, 그러면 연산 결과가 언어마다 어긋나고 유지보수 비용이 6배로 뜁니다. SynOP은 반대로 **하나의 Rust 코어만 구현하고, 그 앞단에 모든 언어가 똑같이 이해할 수 있는 '언어 간 ABI(C99 규격)'를 세우는 전략**을 택했습니다.

```mermaid
flowchart TD
    CORE["단일 SynOP Rust 코어 (22개 크레이트: 연산·학습·분산·서빙·진단)"]:::copper
    ABI["해결책: 공통 언어 간 C99 ABI 경계 (libsynop_ffi: 1,798 심볼 + 180 POD)"]:::teal
    FW["경계 안전장치: PanicFirewall + 1032B ErrorSlot + 4계층 POD 검증"]:::slate
    PY["Python (PyO3 직결): 연구 · 학습 · Jupyter"]:::copper
    TS["TypeScript (Node-API v9 직결): 웹 · API 서버"]:::copper
    CPP["C99 / C++20: Unreal · 임베디드 · 시스템"]:::teal
    CS["C# / .NET / Unity (IL2CPP): 게임 · 데스크톱"]:::teal
    JVM["Java 23 (Panama FFM) / Kotlin: 백엔드 · Android/iOS"]:::teal

    CORE --> ABI
    ABI --> FW
    CORE --> PY
    CORE --> TS
    FW --> CPP
    FW --> CS
    FW --> JVM
```

이 그림이 SynOP의 다중 언어 전략 전체입니다.
- **Python(`PyO3`)과 TypeScript(`Node-API v9`)**는 네이티브 확장 인터페이스로 Rust 코어와 직접 연결합니다.
- **C99/C++20, C#/Unity, Java 23/Kotlin**은 공통 **C99 ABI(`libsynop_ffi`)**를 통해 같은 코어를 호출합니다.
- 아래 절에서는 이 언어 간 ABI가 실제 프로덕션에서 깨지지 않도록 SynOP이 구축한 **방화벽(`PanicFirewall`)과 4계층 POD 검증**의 구체적 작동 원리를 설명합니다.

---

## 2. 먼저 알아둘 핵심 용어

- **ABI (Application Binary Interface, 응용 프로그램 이진 인터페이스)**: 함수 이름(API)이 아니라, 컴파일된 바이너리 수준에서 **인자를 어느 레지스터에 넣고, 구조체 필드가 몇 바이트 오프셋에 놓이며, 메모리를 누가 해제하는지** 정한 약속입니다. Rust 내부 타입 레이아웃은 컴파일러 버전마다 달라질 수 있어 직접 외부에 노출할 수 없습니다.
- **FFI (Foreign Function Interface, 외부 함수 인터페이스)**: Python·C#·Java·C++ 같은 다른 언어가 네이티브 공유 라이브러리(`libsynop_ffi.so` / `.dll` / `.dylib`)의 함수를 직접 호출하는 다리입니다.
- **언와인딩 (Stack Unwinding) & 미정의 동작 (UB)**: Rust 패닉이 발생할 때 호출 스택을 거꾸로 풀며 소멸자를 실행하는 과정입니다. 이 언와인딩이 `extern "C"` 경계를 넘으면 C/JVM/CLR 런타임이 Rust 스택 프레임을 해석하지 못해 **미정의 동작(즉시 크래시 또는 메모리 파괴)**이 됩니다.
- **POD (Plain Old Data, `#[repr(C)]` 고정 레이아웃)**: 생성자·소멸자·포인터 간접 참조 없이 **정해진 바이트 크기와 C 규칙 필드 배치**만 갖는 단순 데이터 구조체입니다(`!needs_drop`). C#, Java, C++이 바이트 단위로 똑같이 읽을 수 있어야 합니다.
- **TLS (Thread-Local Storage) & `dlclose` 안전성**: 스레드마다 독립으로 갖는 전역 오류 버퍼입니다. 이 버퍼가 힙 `String`처럼 소멸자를 갖고 있으면, 호스트가 `dlclose()`로 라이브러리를 내린 뒤 스레드가 끝날 때 **이미 매핑 해제된 소멸자 코드를 실행**해 세그폴트가 납니다.
- **불투명 핸들 (Opaque Handle)**: 내부 Rust 구조체 정의를 감춘 8바이트 포인터(`SynopTensorHandle*` 등)입니다. 호스트는 내부를 직접 건드리지 않고 제공된 생성/호출/해제 함수(`synop_*_free`)만 호출해 메모리 안전성을 유지합니다.

---

## 3. 발생하는 문제와 SynOP의 해결 방향

멀티언어 딥러닝 엔진을 프로덕션(예: Unity/Unreal 게임 엔진, JVM 백엔드, Python/Node 서버)에 올릴 때 경계 사고는 보통 4가지 경로로 터집니다.

1. **패닉 누출**: Rust 내부에서 `unwrap()`이나 경계 초과 패닉이 `extern "C"` 프레임을 뚫고 나가면 호스트 프로세스 전체가 복구 불가능하게 죽습니다.
2. **NULL · 잘못된 슬라이스**: 호스트 언어의 GC/비관리 코드가 NULL 포인터나 잘못된 길이를 넘길 때 검증 없이 역참조하면 즉시 세그폴트가 발생합니다.
3. **`dlclose` / `FreeLibrary` 이후 크래시**: 플러그인 핫 리로드 시 힙 기반 TLS 오류 객체의 소멸자가 늦게 실행되어 해제된 메모리 주소로 점프합니다.
4. **조용한 구조체 패딩 어긋남**: C 헤더·C# `[StructLayout]`·Java `MemoryLayout` 중 한 곳만 4바이트 패딩이 달라져도 에러 없이 필드가 뒤섞여 수치 값이 오염됩니다.

SynOP은 이를 `crates/synop-ffi/src/firewall.rs`와 **4계층 컴파일·테스트 타임 레이아웃 잠금**으로 원천 차단합니다.
- 모든 `extern "C"` 진입점을 `ffi_guard`(`catch_unwind`)로 감싸 패닉을 `SYNOP_ERR_PANIC`(`255`) 상태 코드로 변환합니다.
- `NonNull`·슬라이스·유한성 검증으로 NULL은 `SYNOP_ERR_NULL_POINTER`(`1`), `NaN`/`±Inf`는 `SYNOP_ERR_NON_FINITE`(`3`)로 거부합니다.
- `ErrorSlot`은 `const` 초기화되는 `1032B` `Copy` 구조체(`code: u32`, `len: u32`, `msg: [u8; 1024]`)이며 컴파일 타임에 `!needs_drop::<ErrorSlot>()`을 증명해 `dlclose` 크래시를 제거합니다.
- `synop-opschema`의 `SYNOP_SCHEMA_ABI_VERSION`을 단일 진실 공급원(SSOT)으로 삼아 **Rust → C99/C++20 → C# → Java 23 Panama** 4계층 모두에서 `size_of` / `_Static_assert` / `Unsafe.SizeOf` / `byteSize()`를 검증합니다.

---

## 4. 핵심 구조

:::cards
- **`ffi_guard` (`PanicFirewall`)** | `catch_unwind(AssertUnwindSafe(f))`로 모든 Rust 패닉·`Err`를 포획하고 고정 폭 `SynopStatus`(`u32`)로 변환
- **`1032B` `!needs_drop` `ErrorSlot`** | `code: u32` + `len: u32` + `msg: [u8; 1024]`(최대 `1023B` + NUL). `dlclose`/`FreeLibrary` 시 소멸자 호출 0건
- **진입부 가드 & 불투명 8B 핸들** | `require_non_null`, `require_slice`가 NULL을 거부하고 길이 `0`은 역참조 없이 안전한 `&[]` 반환; `synop_*_free`는 NULL 안전 무연산
- **4계층 POD 레이아웃 잠금** | Rust `size_of`/`!needs_drop` → C99 `_Static_assert` & C++20 `static_assert` → C# `Unsafe.SizeOf<T>()` → Java 23 `ValueLayout` & `byteSize()`
:::

```mermaid
flowchart TD
    SSOT["단일 진실 공급원: synop-opschema (SCHEMA_ABI_VERSION)"]:::copper
    L1["1계층 Rust (synop-ffi): size_of 및 !needs_drop 컴파일 타임 단언"]:::teal
    L2["2계층 C99 / C++20 (cpp/include): _Static_assert / static_assert"]:::teal
    L3["3계층 C# / .NET / Unity: Unsafe.SizeOf<T>() 단위 검증"]:::teal
    L4["4계층 Java 23 Panama / Kotlin: structLayout 및 byteSize() 검증"]:::teal
    NAT["Python (PyO3) & TypeScript (Node-API v9): Rust ABI 직결"]:::copper

    SSOT --> L1
    L1 --> L2
    L2 --> L3
    L2 --> L4
    SSOT --> NAT
```

---

## 5. 기존 방식과 차이

:::compare
- **보호 없는 `extern "C"` & 힙 TLS** | Rust 패닉이 경계를 넘어 UB로 프로세스를 즉시 종료합니다. 원시 포인터 검증이 없으면 JVM/CLR/Python 호스트가 세그폴트되며, 힙 TLS 소멸자는 `dlclose` 후 크래시를 일으킵니다.
- **SynOP `PanicFirewall` + 4계층 POD 검증** | 모든 호출이 `ffi_guard`와 `NonNull` 가드를 통과해 구조화된 `SynopStatus`를 반환합니다. `1032B` `!needs_drop` TLS로 `dlclose`가 안전하며, 패딩·크기 어긋남은 컴파일·테스트 단계에서 즉시 실패합니다.
:::

---

## 6. 실행 흐름과 6개 개발용 언어 매핑

:::steps
1. **Rust 레이아웃 잠금 (1계층)**: `#[repr(C)]` POD 구조체마다 `const _: () = { assert!(size_of::<T>() == N); assert!(!needs_drop::<T>()); };`로 크기와 무소멸성을 컴파일 타임에 확정합니다.
2. **C99 / C++20 헤더 검증 (2계층)**: `generated/include/synop_abi.h`의 `SYNOP_STATIC_ASSERT`와 C++20 `static_assert`로 모든 필드 크기·오프셋 일치를 강제합니다(`-fno-exceptions -fno-rtti` 호환).
3. **관리형 런타임 검증 (3·4계층)**: C#은 `Unsafe.SizeOf<T>()`로 blittable 구조체를, Java 23 Panama는 `MemoryLayout.structLayout(...)` + `byteSize()`로 다운콜 전 바이트 크기를 검증합니다.
4. **보호된 런타임 호출 프로토콜**: 호스트가 `extern "C"` 함수를 호출하면 `ffi_guard`가 스레드 `ErrorSlot`을 비운 뒤 실행하고, 오류나 패닉 시 `SynopStatus`를 반환하며 호스트는 `synop_last_error_utf8(&len)`로 UTF-8 진단 메시지를 읽습니다.
5. **6개 개발용 언어 동등 지원**: `1,798`개 C99 심볼과 `180`개 고정 POD는 **Rust · Python(`synop`) · TypeScript(`synop-node`) · C99/C++20 · C#/Unity · Java 23/Kotlin** 6개 언어 전체에서 동일한 상태 코드·에러 계약으로 동작합니다.
:::

```mermaid
sequenceDiagram
    autonumber
    participant Host as 호스트 (C / C++ / C# / Java)
    participant Firewall as PanicFirewall (ffi_guard)
    participant Core as RustCore (synop-*)
    participant TLS as ErrorSlotTLS (1032B Copy)

    Host->>Firewall: extern C 호출 (원시 포인터, 스칼라)
    Firewall->>TLS: clear_last_error() -> ErrorSlot::EMPTY
    Firewall->>Core: catch_unwind(AssertUnwindSafe(f))
    alt 정상 성공
        Core-->>Firewall: Ok(())
        Firewall-->>Host: SYNOP_OK (0)
    else NULL / 비유한 / 연산 오류
        Core-->>Firewall: Err((code, msg))
        Firewall->>TLS: set_last_error(code, msg[..1023] + NUL)
        Firewall-->>Host: SynopStatus (1..6)
        Host->>TLS: synop_last_error_utf8(&len)
    else Rust 패닉 포획
        Core-->>Firewall: Err(panic payload)
        Firewall->>TLS: set_last_error(255, panic message)
        Firewall-->>Host: SYNOP_ERR_PANIC (255)
        Host->>TLS: synop_last_error_utf8(&len)
    end
```

---

## 7. 현재 제약과 주의점

- **`panic = "abort"` 빌드 프로파일**: `ffi_guard`의 `catch_unwind`는 `panic = "unwind"`(기본값)에서만 패닉을 포획합니다. 릴리스 프로파일을 `panic = "abort"`로 바꾸면 패닉 발생 시 `SYNOP_ERR_PANIC`을 반환하지 않고 프로세스가 즉시 종료됩니다.
- **오류 메시지 길이 및 수명**: `ErrorSlot`은 고정 `1032B`이므로 UTF-8 메시지가 `1023B`를 넘으면 끝이 잘립니다. 또한 `synop_last_error_utf8`가 반환한 포인터는 **같은 스레드에서 다음 FFI 오류가 발생하기 전까지만** 유효하므로 오래 보관하려면 호스트 측에 복사해야 합니다.
- **호스트 버퍼 소유권**: `require_slice`/`require_slice_mut`는 NULL 및 길이 `0` 안전성만 보장합니다. 전달한 포인터가 실제로 `len`개 원소만큼 유효한 메모리를 가리키고 다른 스레드와 데이터 레이스가 없는지는 호출 측 언어(C/C++/C#/Java)의 계약입니다.

---

:::details 구현 명세 (`SynopStatus` 코드 · `ErrorSlot` · 대표 고정 POD)

| 심볼 / 구조체 | 값 / 크기 | 정렬 / 규칙 | 출처 / 검증 계층 |
| :--- | :--- | :--- | :--- |
| `SYNOP_OK` | `0u` | 정상 반환 | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_NULL_POINTER` | `1u` | `NonNull::new`에서 NULL 거부 | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_INVALID_ARG` | `2u` | 인덱스·형상·버퍼 용량 범위 초과 | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_NON_FINITE` | `3u` | 도메인·텐서 진입부의 `NaN` / `±Inf` | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4u` | `DomainScalarError::OutOfDomain` | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_COMPUTE` | `5u` | 일반 `ComputeError` 매핑 | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_RL` | `6u` | `framework` 피처 활성 시 RL 오류 | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_PANIC` | `255u` | `ffi_guard`의 `catch_unwind` 포획 | `firewall.rs`, `synop_c.h` |
| `ErrorSlot` | `1032 B` | `Copy`, `!needs_drop`, 최대 `1023B` + NUL | `firewall.rs` |
| `SynopDeviceHandle` | `8 B` | `kind: u32` + `id: u32` | `generated/include/synop_abi.h` |
| `SynopNumericStatusInfo` | `12 B` | `align(4)`; `u32` 2개 + `u8` 플래그 4개 | 4계층 검증 완료 |
| `SynopVisionBox4` | `16 B` | `!needs_drop` 바운딩 박스 POD | `vision.rs`, `synop_c_vision.h` |
| `SynopGrpoLossResult` | `40 B` | `align(8)`; `f64` 지표 5개 | 4계층 검증 완료 |
| `SynopServeSamplingParams` | `48 B` | 샘플링 설정 POD | 4계층 검증 완료 |
| `SynopTensorShapeSpec` | `72 B` | `dims[8]` (`i64`) + `rank: u8` + `_pad[7]` | `generated/include/synop_abi.h` |
| `SynopRlFlowGrpoConfig` | `80 B` | Flow-GRPO 트레이너 설정 POD | `rl_trainers.rs` |
| `SynopVisionLayerCatalog` | `128 B` | `!needs_drop` 비전 레이어 크기 표 | `vision.rs`, `synop_c_vision.h` |
| `SynopTensorMetaInfo` | `184 B` | 텐서 메타데이터 스냅샷 POD | `tensor.rs`, `synop_c_tensor.h` |
| `SynopModelCardInfo` | `208 B` | 모델 카드 요약 POD | `model.rs`, `synop_c_model.h` |
:::
