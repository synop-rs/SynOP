# What Is the C99 ABI Firewall and 4-Layer POD Verification?

:::tldr
- **Goal** | Understand how `libsynop_ffi` blocks Rust unwinds, traps NULLs and non-finite inputs, and locks struct byte layouts across 6 languages.
- **Pipeline** | `Host Call` -> `ffi_guard` (`catch_unwind`) -> `NonNull` / Domain Check -> `Rust Core` -> 1032B TLS `ErrorSlot`
- **Guarantee** | Zero cross-ABI panics, `dlclose`-safe `!needs_drop` TLS, and 4 compile/test-time POD size verification layers over `SYNOP_SCHEMA_ABI_VERSION 0x00010300`.
:::

---

## 1. What Is the C99 ABI Firewall?

The **C99 ABI Firewall** is the boundary layer in `crates/synop-ffi` that isolates Rust internals behind a pure `extern "C"` surface (`libsynop_ffi.so` / `libsynop_ffi.a`). No Rust panic, `Result`, or fat pointer ever crosses this boundary.

Every exported function wraps its body in `ffi_guard`, returning a fixed-width `SynopStatus` (`u32`) and storing UTF-8 diagnostics in a thread-local `ErrorSlot`. Downstream hosts inspect failures through `synop_last_error_code()` and `synop_last_error_utf8(out_len)`.

:::cards
@card [FIREWALL] `ffi_guard` (`PanicFirewall`)
Executes closures inside `catch_unwind(AssertUnwindSafe(f))` and clears stale thread errors on entry. Downcasts `&str` or `String` panic payloads into `SYNOP_ERR_PANIC` (`255`).

@card [TLS] 1032B `Copy` `ErrorSlot`
Stores `code: u32`, `len: u32`, and `msg: [u8; 1024]` with a NUL terminator capped at 1023 bytes. Asserts `!needs_drop::<ErrorSlot>()` so `dlclose` and `FreeLibrary` never run heap destructors.

@card [INGRESS] `NonNull` Pointer & Slice Checks
`require_non_null`, `require_non_null_mut`, `require_slice`, and `require_slice_mut` reject NULL pointers with `SYNOP_ERR_NULL_POINTER` (`1`). Zero-length slices return `&[]` safely without dereferencing.

@card [RAII] Opaque 8B Handles
`SynopTensorHandle` crosses C as an opaque 8-byte pointer backed by `Box::into_raw`. Both `synop_tensor_free` and `synop_string_free` are NULL-safe no-ops matching C `free`.
:::

```mermaid
flowchart TD
    subgraph SSOT["Single Source of Truth (synop-opschema)"]
        ABI["SCHEMA_ABI_VERSION = 0x00010300<br/>63 Core Ops + Fixed #[repr(C)] Contracts"]:::copper
    end

    subgraph LOCK["4-Layer POD Layout Lock Across 6 Languages"]
        L1["Layer 1: Rust (crates/synop-ffi)<br/>307 size_of + 106 !needs_drop asserts"]:::teal
        L2["Layer 2: C99 / C++20 (cpp/include)<br/>179 SYNOP_STATIC_ASSERT + 255 static_assert"]:::teal
        L3["Layer 3: C# / .NET / Unity (csharp)<br/>189 Unsafe.SizeOf&lt;T&gt;() assertions"]:::teal
        L4["Layer 4: Java 23 Panama / Kotlin (jvm)<br/>180 structLayout + 183 byteSize() checks"]:::teal
        NATIVE["Python (PyO3) &amp; TypeScript (napi-rs)<br/>Direct Rust ABI + Shared SSOT Op Tables"]:::copper
    end

    ABI --> L1
    L1 --> L2
    L2 --> L3
    L2 --> L4
    ABI --> NATIVE
```

---

## 2. Why Unprotected `extern "C"` Fails in Production

In Rust, unwinding a panic across an `extern "C"` frame is undefined behavior. Compilers targeting C99, C++20 (`-fno-exceptions -fno-rtti`), .NET, or the JVM cannot interpret Rust stack frames.

Thread-local error buffers carry a second hazard when libraries unload dynamically via `dlclose` or `FreeLibrary`. If a TLS slot holds a heap `String` with a destructor, thread teardown after library unload can jump into unmapped code.

:::compare
@col bad Unprotected `extern "C"` & Heap TLS
- A panic inside Rust unwinds across `extern "C"`, causing UB or immediate process abort.
- Unchecked raw pointer dereferences segfault host runtimes (JVM, CLR, Python, C++).
- Heap-allocated TLS `String` buffers register destructors that can crash after `dlclose`/`FreeLibrary`.
- Silent struct-size drift corrupts fields across languages when one header forgets padding.

@col good `PanicFirewall` + 1032B `!needs_drop` TLS `ErrorSlot`
- `ffi_guard` traps every panic and `Err` inside `catch_unwind`, returning a `u32` `SynopStatus`.
- `NonNull` guards convert every NULL pointer or slice into `SYNOP_ERR_NULL_POINTER` (`1`).
- `ErrorSlot` is `const`-initialized, `Copy`, `1032` bytes, and compile-time proven `!needs_drop`.
- Four verification layers catch any byte-size or alignment mismatch at compile or test time.
:::

---

## 3. Tracing a Guarded FFI Call & the 4-Layer POD Lock

Every FFI call follows a deterministic error-slot protocol. `ffi_guard` clears the caller's thread-local `ErrorSlot` before entering Rust, ensuring stale messages never leak across calls.

The companion buffer `LAST_ERROR_BUF` (`UnsafeCell<[u8; 1024]>`) holds the copied NUL-terminated UTF-8 bytes synchronously on the same thread. Pointers returned by `synop_last_error_utf8` stay valid until the next FFI error on that thread.

```mermaid
sequenceDiagram
    autonumber
    participant Host as Host (C / C++ / C# / Java)
    participant Firewall as PanicFirewall (ffi_guard)
    participant Core as RustCore (synop-compute / rl)
    participant TLS as ErrorSlotTLS (1032B Copy)

    Host->>Firewall: extern "C" call (raw ptrs, scalars)
    Firewall->>TLS: clear_last_error() -> ErrorSlot::EMPTY
    Firewall->>Core: catch_unwind(AssertUnwindSafe(f))
    alt Normal success
        Core-->>Firewall: Ok(())
        Firewall-->>Host: SYNOP_OK (0)
    else NULL / non-finite / compute error
        Core-->>Firewall: Err((code, msg))
        Firewall->>TLS: set_last_error(code, msg[..1023] + NUL)
        Firewall-->>Host: SynopStatus (1..6)
        Host->>TLS: synop_last_error_utf8(&amp;len)
    else Rust panic trapped
        Core-->>Firewall: Err(panic payload)
        Firewall->>TLS: set_last_error(255, "Rust panic caught...")
        Firewall-->>Host: SYNOP_ERR_PANIC (255)
        Host->>TLS: synop_last_error_utf8(&amp;len)
    end
```

:::steps
#### 1. Lock Rust layouts with `size_of` and `!needs_drop`
Each `#[repr(C)]` POD struct in `crates/synop-ffi/src/*.rs` carries `const _: () = { assert!(core::mem::size_of::<T>() == N); assert!(!core::mem::needs_drop::<T>()); };` checks. The crate currently enforces **307** `size_of` and **106** `!needs_drop` compile-time assertions.

#### 2. Mirror layouts in C99 `_Static_assert` and C++20 `static_assert`
`generated/include/synop_abi.h` defines `SYNOP_STATIC_ASSERT(cond, msg)` as `_Static_assert` in C99 and `static_assert` in C++20. Headers under `cpp/include/` enforce **179** `SYNOP_STATIC_ASSERT` checks plus **255** C++20 `static_assert` wrapper checks.

#### 3. Verify blittable C# structs with `Unsafe.SizeOf<T>()`
Managed P/Invoke structs in `csharp/` cannot run C preprocessor asserts. Unit tests such as `Stage0SmokeTests.cs` execute **189** `Unsafe.SizeOf<T>()` checks against the exact C99 byte counts.

#### 4. Enforce Java 23 Panama layouts via `ValueLayout` and `byteSize()`
`jvm/synop-java/src/main/java/rs/synop/nativeabi/*.java` declares **180** `MemoryLayout.structLayout(...)` definitions built from explicit `ValueLayout.*` primitives. JUnit tests assert **183** exact `byteSize()` equalities before invoking downcall handles.
:::

---

## 4. `SynopStatus` & Fixed-Layout POD Reference

:::details All `SynopStatus` Codes & Verified Fixed-Layout POD Examples
| Symbol / Struct | Value / Size | Alignment / Rule | Source / Verification Layer |
| :--- | :--- | :--- | :--- |
| `SYNOP_OK` | `0u` | Clean return | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_NULL_POINTER` | `1u` | Rejected by `NonNull::new` | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_INVALID_ARG` | `2u` | Out-of-range index, shape, or buffer cap | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_NON_FINITE` | `3u` | `NaN` or `±Inf` at domain/tensor ingress | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4u` | `DomainScalarError::OutOfDomain` | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_COMPUTE` | `5u` | Fallback `ComputeError` mapping | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_RL` | `6u` | Feature-gated `framework` RL errors | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_PANIC` | `255u` | Trapped by `catch_unwind` in `ffi_guard` | `firewall.rs`, `synop_c.h` |
| `ErrorSlot` | `1032 B` | `Copy`, `!needs_drop`, 1023B max msg + NUL | `firewall.rs` (`size_of`, `!needs_drop`) |
| `SynopDeviceHandle` | `8 B` | `kind: u32` + `id: u32` | `generated/include/synop_abi.h` |
| `SynopNumericStatusInfo` | `12 B` | `align(4)`; 2 `u32` + 4 `u8` flags | `synop_c.h`, C# `Unsafe.SizeOf`, Java `ValueLayout` |
| `SynopVisionBox4` | `16 B` | `!needs_drop` bounding box POD | `vision.rs`, `synop_c_vision.h` |
| `SynopGrpoLossResult` | `40 B` | `align(8)`; 5 `f64` / `double` metrics | `synop_c.h`, C# `Unsafe.SizeOf`, Java `ValueLayout` |
| `SynopServeSamplingParams` | `48 B` | Sampling config POD | `serve.rs`, C# `Unsafe.SizeOf`, Java `ValueLayout` |
| `SynopTensorShapeSpec` | `72 B` | `dims[8]` (`i64`) + `rank: u8` + `_pad[7]` | `generated/include/synop_abi.h` |
| `SynopRlFlowGrpoConfig` | `80 B` | Flow-GRPO trainer config POD | `rl_trainers.rs` (`size_of`) |
| `SynopVisionLayerCatalog` | `128 B` | `!needs_drop` vision layer size table | `vision.rs`, `synop_c_vision.h` |
| `SynopTensorMetaInfo` | `184 B` | Tensor metadata snapshot POD | `tensor.rs`, `synop_c_tensor.h` |
| `SynopModelCardInfo` | `208 B` | Model card summary POD | `model.rs`, `synop_c_model.h`, C# `Unsafe.SizeOf` |
:::
