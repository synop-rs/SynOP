# C99 ABI 방화벽과 4계층 POD 검증이란 무엇인가?

:::tldr
- **목표** | `libsynop_ffi`가 Rust 언와인드를 차단하고, NULL 및 비유한 입력을 걸러내며, 6개 언어 간 구조체 바이트 레이아웃을 고정하는 원리를 이해합니다.
- **파이프라인** | `호스트 호출` -> `ffi_guard` (`catch_unwind`) -> `NonNull` / 도메인 검증 -> `Rust 코어` -> 1032B TLS `ErrorSlot`
- **보장** | ABI 경계 패닉 전파 제로, `dlclose` 안전 `!needs_drop` TLS, 그리고 `SYNOP_SCHEMA_ABI_VERSION 0x00010300` 기반 4계층 POD 크기 검증.
:::

---

## 1. C99 ABI 방화벽이란 무엇인가?

**C99 ABI 방화벽**은 `crates/synop-ffi`에서 Rust 내부 구현을 순수 `extern "C"` 인터페이스(`libsynop_ffi.so` / `libsynop_ffi.a`) 뒤에 격리하는 경계 계층입니다. 어떤 Rust 패닉, `Result`, 팻 포인터도 이 경계를 넘지 못합니다.

모든 공개 함수는 본문을 `ffi_guard`로 감싸 고정 폭 `SynopStatus`(`u32`)를 반환하고, UTF-8 진단 메시지를 스레드 로컬 `ErrorSlot`에 기록합니다. 호출 측 호스트는 `synop_last_error_code()`와 `synop_last_error_utf8(out_len)`로 오류를 조회합니다.

:::cards
@card [방화벽] `ffi_guard` (`PanicFirewall`)
`catch_unwind(AssertUnwindSafe(f))` 내부에서 클로저를 실행하고 진입 시 이전 스레드 오류를 비웁니다. `&str`·`String` 패닉 페이로드를 `SYNOP_ERR_PANIC`(`255`)으로 변환합니다.

@card [TLS] 1032B `Copy` `ErrorSlot`
`code: u32`, `len: u32`, `msg: [u8; 1024]`를 저장하며 NUL 종료자를 위해 최대 1023바이트만 복사합니다. `!needs_drop::<ErrorSlot>()`을 검증해 `dlclose`·`FreeLibrary` 시 힙 소멸자를 실행하지 않습니다.

@card [진입부] `NonNull` 포인터·슬라이스 검증
`require_non_null`, `require_non_null_mut`, `require_slice`, `require_slice_mut`는 NULL을 `SYNOP_ERR_NULL_POINTER`(`1`)로 거부합니다. 길이가 0인 슬라이스는 역참조 없이 안전한 `&[]`를 반환합니다.

@card [RAII] 불투명 8B 핸들
`SynopTensorHandle`은 `Box::into_raw` 기반 불투명 8바이트 포인터로 C 경계를 통과합니다. `synop_tensor_free`와 `synop_string_free` 모두 C `free`와 같이 NULL 안전 무연산으로 동작합니다.
:::

```mermaid
flowchart TD
    subgraph SSOT["단일 진실 공급원 (synop-opschema)"]
        ABI["SCHEMA_ABI_VERSION = 0x00010300<br/>코어 연산 63개 + 고정 #[repr(C)] 계약"]:::copper
    end

    subgraph LOCK["6개 언어 대상 4계층 POD 레이아웃 잠금"]
        L1["1계층: Rust (crates/synop-ffi)<br/>size_of 307개 + !needs_drop 106개 단언"]:::teal
        L2["2계층: C99 / C++20 (cpp/include)<br/>SYNOP_STATIC_ASSERT 179개 + static_assert 255개"]:::teal
        L3["3계층: C# / .NET / Unity (csharp)<br/>Unsafe.SizeOf&lt;T&gt;() 검증 189개"]:::teal
        L4["4계층: Java 23 Panama / Kotlin (jvm)<br/>structLayout 180개 + byteSize() 검증 183개"]:::teal
        NATIVE["Python (PyO3) &amp; TypeScript (napi-rs)<br/>Rust ABI 직결 + 공용 SSOT 연산 테이블"]:::copper
    end

    ABI --> L1
    L1 --> L2
    L2 --> L3
    L2 --> L4
    ABI --> NATIVE
```

---

## 2. 왜 보호되지 않은 `extern "C"`가 프로덕션에서 실패하는가?

Rust에서 패닉이 `extern "C"` 프레임을 넘어 언와인드되는 것은 미정의 동작(UB)입니다. C99, C++20(`-fno-exceptions -fno-rtti`), .NET, JVM 런타임은 Rust 스택 프레임을 해석할 수 없습니다.

`dlclose`나 `FreeLibrary`로 라이브러리가 동적 언로드될 때는 스레드 로컬 오류 버퍼가 두 번째 위험 요소가 됩니다. TLS 슬롯이 소멸자가 있는 힙 `String`을 들고 있으면, 언로드 이후 스레드 종료 시 매핑 해제된 코드로 점프할 수 있습니다.

:::compare
@col bad 보호되지 않은 `extern "C"` 및 힙 TLS
- Rust 내부 패닉이 `extern "C"`를 넘어 언와인드되어 UB나 즉시 프로세스 중단을 일으킵니다.
- 검증 없는 원시 포인터 역참조가 JVM, CLR, Python, C++ 호스트를 세그폴트시킵니다.
- 힙 할당 TLS `String` 버퍼의 소멸자가 `dlclose`/`FreeLibrary` 이후 크래시를 유발할 수 있습니다.
- 한 헤더에서 패딩을 누락하면 언어 간 구조체 크기 불일치가 조용히 필드를 오염시킵니다.

@col good `PanicFirewall` + 1032B `!needs_drop` TLS `ErrorSlot`
- `ffi_guard`가 모든 패닉과 `Err`를 `catch_unwind` 안에서 포획해 `u32` `SynopStatus`를 반환합니다.
- `NonNull` 가드가 모든 NULL 포인터·슬라이스를 `SYNOP_ERR_NULL_POINTER`(`1`)로 변환합니다.
- `ErrorSlot`은 `const` 초기화되는 `Copy` `1032`바이트 구조체이며 `!needs_drop`이 컴파일 타임 증명됩니다.
- 4계층 검증이 바이트 크기나 정렬 불일치를 컴파일 또는 테스트 시점에 즉시 차단합니다.
:::

---

## 3. 보호된 FFI 호출 흐름과 4계층 POD 잠금

모든 FFI 호출은 결정론적 오류 슬롯 프로토콜을 따릅니다. `ffi_guard`는 Rust 본문 진입 전 해당 스레드의 `ErrorSlot`을 비워 이전 호출의 메시지가 누출되지 않게 합니다.

보조 버퍼 `LAST_ERROR_BUF`(`UnsafeCell<[u8; 1024]>`)는 같은 스레드에서 동기적으로 복사된 NUL 종료 UTF-8 바이트를 보관합니다. `synop_last_error_utf8`이 반환한 포인터는 같은 스레드에서 다음 FFI 오류가 발생할 때까지 유효합니다.

```mermaid
sequenceDiagram
    autonumber
    participant Host as 호스트 (C / C++ / C# / Java)
    participant Firewall as PanicFirewall (ffi_guard)
    participant Core as RustCore (synop-compute / rl)
    participant TLS as ErrorSlotTLS (1032B Copy)

    Host->>Firewall: extern "C" 호출 (원시 포인터, 스칼라)
    Firewall->>TLS: clear_last_error() -> ErrorSlot::EMPTY
    Firewall->>Core: catch_unwind(AssertUnwindSafe(f))
    alt 정상 성공
        Core-->>Firewall: Ok(())
        Firewall-->>Host: SYNOP_OK (0)
    else NULL / 비유한 / 연산 오류
        Core-->>Firewall: Err((code, msg))
        Firewall->>TLS: set_last_error(code, msg[..1023] + NUL)
        Firewall-->>Host: SynopStatus (1..6)
        Host->>TLS: synop_last_error_utf8(&amp;len)
    else Rust 패닉 포획
        Core-->>Firewall: Err(panic payload)
        Firewall->>TLS: set_last_error(255, "Rust panic caught...")
        Firewall-->>Host: SYNOP_ERR_PANIC (255)
        Host->>TLS: synop_last_error_utf8(&amp;len)
    end
```

:::steps
#### 1. `size_of`와 `!needs_drop`으로 Rust 레이아웃 잠금
`crates/synop-ffi/src/*.rs`의 `#[repr(C)]` POD 구조체는 `const _: () = { assert!(core::mem::size_of::<T>() == N); assert!(!core::mem::needs_drop::<T>()); };` 단언을 포함합니다. 현재 `size_of` **307개**, `!needs_drop` **106개**가 컴파일 타임에 검증됩니다.

#### 2. C99 `_Static_assert`와 C++20 `static_assert`로 레이아웃 미러링
`generated/include/synop_abi.h`는 `SYNOP_STATIC_ASSERT(cond, msg)`를 C99 `_Static_assert`와 C++20 `static_assert`로 정의합니다. `cpp/include/` 헤더들은 `SYNOP_STATIC_ASSERT` **179개**와 C++20 `static_assert` **255개**를 강제합니다.

#### 3. `Unsafe.SizeOf<T>()`로 C# blittable 구조체 검증
`csharp/`의 관리형 P/Invoke 구조체는 C 전처리기 단언을 사용할 수 없습니다. `Stage0SmokeTests.cs` 같은 단위 테스트가 **189개**의 `Unsafe.SizeOf<T>()` 검사로 C99 바이트 크기 일치를 확인합니다.

#### 4. `ValueLayout`과 `byteSize()`로 Java 23 Panama 레이아웃 강제
`jvm/synop-java/src/main/java/rs/synop/nativeabi/*.java`는 명시적 `ValueLayout.*` 원시 타입으로 **180개**의 `MemoryLayout.structLayout(...)`을 선언합니다. JUnit 테스트는 다운콜 핸들 호출 전에 **183개**의 `byteSize()` 일치를 단언합니다.
:::

---

## 4. `SynopStatus` 및 고정 레이아웃 POD 레퍼런스

:::details 전체 `SynopStatus` 코드 및 검증된 고정 레이아웃 POD 예시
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
| `ErrorSlot` | `1032 B` | `Copy`, `!needs_drop`, 최대 1023B + NUL | `firewall.rs` (`size_of`, `!needs_drop`) |
| `SynopDeviceHandle` | `8 B` | `kind: u32` + `id: u32` | `generated/include/synop_abi.h` |
| `SynopNumericStatusInfo` | `12 B` | `align(4)`; `u32` 2개 + `u8` 플래그 4개 | `synop_c.h`, C# `Unsafe.SizeOf`, Java `ValueLayout` |
| `SynopVisionBox4` | `16 B` | `!needs_drop` 바운딩 박스 POD | `vision.rs`, `synop_c_vision.h` |
| `SynopGrpoLossResult` | `40 B` | `align(8)`; `f64` / `double` 지표 5개 | `synop_c.h`, C# `Unsafe.SizeOf`, Java `ValueLayout` |
| `SynopServeSamplingParams` | `48 B` | 샘플링 설정 POD | `serve.rs`, C# `Unsafe.SizeOf`, Java `ValueLayout` |
| `SynopTensorShapeSpec` | `72 B` | `dims[8]` (`i64`) + `rank: u8` + `_pad[7]` | `generated/include/synop_abi.h` |
| `SynopRlFlowGrpoConfig` | `80 B` | Flow-GRPO 트레이너 설정 POD | `rl_trainers.rs` (`size_of`) |
| `SynopVisionLayerCatalog` | `128 B` | `!needs_drop` 비전 레이어 크기 표 | `vision.rs`, `synop_c_vision.h` |
| `SynopTensorMetaInfo` | `184 B` | 텐서 메타데이터 스냅샷 POD | `tensor.rs`, `synop_c_tensor.h` |
| `SynopModelCardInfo` | `208 B` | 모델 카드 요약 POD | `model.rs`, `synop_c_model.h`, C# `Unsafe.SizeOf` |
:::
