# Multi-Language Support & Cross-Language ABI

:::tldr
- **Goal (Multi-Language Support)** | Instead of rewriting the deep learning engine core six times for each language, SynOP shares **a single Rust core with identical performance and behavior across 6 development languages: Python · TypeScript · C99/C++20 · C#/Unity · Java 23/Kotlin · Rust**.
- **Solution (Cross-Language C99 ABI)** | It adopts a **pure C99 ABI** (`libsynop_ffi`, `1,798` symbols) as the common denominator boundary, guarded by `ffi_guard` (`catch_unwind` panic firewall), a **`1032B` `!needs_drop` TLS `ErrorSlot`**, and **4-tier POD size verification** (`180` structs) to prevent cross-language crashes and memory corruption.
- **Supported Ecosystems** | Python (`PyO3` research & training) · TypeScript (`Node-API v9` web/servers) · C99/C++20 (`-fno-exceptions -fno-rtti` Unreal/embedded) · C# (`netstandard2.1` + IL2CPP Unity) · Java 23 (`Panama FFM`) / Kotlin (Android/iOS backends).
:::

---

## 1. Why Use a Cross-Language ABI for Multi-Language Support?

AI models are typically researched in Python, yet real-world services run in **diverse language environments**: web servers (TypeScript), game engines (C++/Unreal · C#/Unity), enterprise and mobile backends (Java/Kotlin · Android/iOS), and systems runtimes (Rust/C).

The most common approach is to implement a separate engine per language, but that causes numerical behavior to diverge across languages and multiplies maintenance costs by 6x. SynOP takes the opposite strategy: **implement a single Rust core, and place a "cross-language ABI (C99 standard)" in front of it that every language can understand identically**.

```mermaid
flowchart TD
    CORE["Single SynOP Rust Core (22 crates: compute, training, distributed, serving, diagnostics)"]:::copper
    ABI["Solution: Shared Cross-Language C99 ABI Boundary (libsynop_ffi: 1,798 symbols + 180 PODs)"]:::teal
    FW["Boundary Safeguards: PanicFirewall + 1032B ErrorSlot + 4-Tier POD Verification"]:::slate
    PY["Python (Direct PyO3): Research · Training · Jupyter"]:::copper
    TS["TypeScript (Direct Node-API v9): Web · API Servers"]:::copper
    CPP["C99 / C++20: Unreal · Embedded · Systems"]:::teal
    CS["C# / .NET / Unity (IL2CPP): Games · Desktop"]:::teal
    JVM["Java 23 (Panama FFM) / Kotlin: Backends · Android/iOS"]:::teal

    CORE --> ABI
    ABI --> FW
    CORE --> PY
    CORE --> TS
    FW --> CPP
    FW --> CS
    FW --> JVM
```

This diagram captures SynOP's entire multi-language strategy:
- **Python (`PyO3`) and TypeScript (`Node-API v9`)** connect directly to the Rust core through native extension interfaces.
- **C99/C++20, C#/Unity, and Java 23/Kotlin** invoke the same core through the shared **C99 ABI (`libsynop_ffi`)**.
- The sections below explain the concrete mechanics of the **firewall (`PanicFirewall`) and 4-tier POD verification** SynOP built to ensure this cross-language ABI does not break in production.

---

## 2. Key Terms to Know First

- **ABI (Application Binary Interface)**: Unlike a source-level API, an ABI specifies at the compiled binary level **which registers carry arguments, at what byte offsets struct fields sit, and who owns/frees memory**. Because Rust's internal type layouts can shift across compiler releases, they cannot be exposed directly.
- **FFI (Foreign Function Interface)**: The bridge letting Python, C#, Java, or C++ call functions exported by a native shared library (`libsynop_ffi.so` / `.dll` / `.dylib`).
- **Stack Unwinding & Undefined Behavior (UB)**: When a Rust panic fires, the runtime unwinds stack frames to run destructors. If unwinding crosses an `extern "C"` boundary, the C/JVM/CLR runtime cannot interpret Rust frames, triggering **UB (immediate crash or memory corruption)**.
- **POD (Plain Old Data, `#[repr(C)]` Fixed Layout)**: A simple value struct with no constructors, destructors, or pointer indirection—only a **fixed byte size and C-rule field layout** (`!needs_drop`), readable identically byte-for-byte in C#, Java, and C++.
- **TLS (Thread-Local Storage) & `dlclose` Safety**: A per-thread global error buffer. If that buffer owns a heap `String` with a destructor, unloading the library via `dlclose()` causes exiting threads to jump into **already unmapped destructor code**, causing a segfault.
- **Opaque Handle**: An 8-byte pointer (`SynopTensorHandle*`, etc.) hiding internal Rust definitions. Hosts never dereference it directly; they only pass it to paired create/call/free functions (`synop_*_free`).

---

## 3. The Problem and SynOP's Approach

Embedding a multi-language deep learning engine inside production hosts (Unity/Unreal game engines, JVM backends, Python/Node servers) exposes four classic boundary hazards:

1. **Panic leakage**: Any `unwrap()` or bounds-check panic escaping an `extern "C"` frame takes down the host process unrecoverably.
2. **NULL or invalid slices**: Passing a NULL pointer or invalid length from GC-managed or unmanaged code without validation triggers an immediate segfault.
3. **Post-`dlclose` / `FreeLibrary` crashes**: During plugin hot reload, destructors on heap-backed TLS error objects run after the library is unmapped.
4. **Silent struct padding drift**: If even a single C header, C# `[StructLayout]`, or Java `MemoryLayout` disagrees by 4 bytes of padding, fields silently scramble and corrupt numeric values.

SynOP eliminates all four via `crates/synop-ffi/src/firewall.rs` and **4-tier compile- and test-time layout locking**:
- Every `extern "C"` entry point runs inside `ffi_guard` (`catch_unwind`), translating panics into `SYNOP_ERR_PANIC` (`255`).
- `NonNull`, slice, and finiteness guards reject NULL as `SYNOP_ERR_NULL_POINTER` (`1`) and `NaN`/`±Inf` as `SYNOP_ERR_NON_FINITE` (`3`).
- `ErrorSlot` is a `const`-initialized `1032B` `Copy` struct (`code: u32`, `len: u32`, `msg: [u8; 1024]`) with a compile-time `!needs_drop::<ErrorSlot>()` proof, eliminating `dlclose` crashes.
- Using `SYNOP_SCHEMA_ABI_VERSION` in `synop-opschema` as the single source of truth (SSOT), **Rust → C99/C++20 → C# → Java 23 Panama** each lock layout via `size_of` / `_Static_assert` / `Unsafe.SizeOf` / `byteSize()`.

---

## 4. Core Architecture

:::cards
- **`ffi_guard` (`PanicFirewall`)** | Wraps calls in `catch_unwind(AssertUnwindSafe(f))`, converting every Rust panic or `Err` into a fixed-width `SynopStatus` (`u32`)
- **`1032B` `!needs_drop` `ErrorSlot`** | `code: u32` + `len: u32` + `msg: [u8; 1024]` (up to `1023B` + NUL). Zero destructor calls on `dlclose`/`FreeLibrary`
- **Entry Guards & Opaque 8B Handles** | `require_non_null` and `require_slice` reject NULL while returning a safe empty `&[]` for length `0` without dereferencing; `synop_*_free` is a NULL-safe no-op
- **4-Tier POD Layout Locking** | Rust `size_of`/`!needs_drop` → C99 `_Static_assert` & C++20 `static_assert` → C# `Unsafe.SizeOf<T>()` → Java 23 `ValueLayout` & `byteSize()`
:::

```mermaid
flowchart TD
    SSOT["Single source of truth: synop-opschema (SCHEMA_ABI_VERSION)"]:::copper
    L1["Tier 1 Rust (synop-ffi): compile-time size_of and !needs_drop"]:::teal
    L2["Tier 2 C99 / C++20 (cpp/include): _Static_assert / static_assert"]:::teal
    L3["Tier 3 C# / .NET / Unity: Unsafe.SizeOf<T>() unit verification"]:::teal
    L4["Tier 4 Java 23 Panama / Kotlin: structLayout and byteSize() checks"]:::teal
    NAT["Python (PyO3) & TypeScript (Node-API v9): direct Rust ABI"]:::copper

    SSOT --> L1
    L1 --> L2
    L2 --> L3
    L2 --> L4
    SSOT --> NAT
```

---

## 5. Comparison with Conventional Approaches

:::compare
- **Unprotected `extern "C"` & Heap TLS** | Rust panics cross the boundary as UB and kill the host process. Unvalidated raw pointers segfault JVM/CLR/Python hosts, and heap TLS destructors crash after `dlclose`.
- **SynOP `PanicFirewall` + 4-Tier POD Verification** | Every call passes through `ffi_guard` and `NonNull` guards to return a structured `SynopStatus`. The `1032B` `!needs_drop` TLS is `dlclose`-safe, and any padding/size drift fails immediately at compile or test time.
:::

---

## 6. Execution Flow and 6-Language Mapping

:::steps
1. **Rust layout lock (Tier 1)**: Every `#[repr(C)]` POD struct enforces `const _: () = { assert!(size_of::<T>() == N); assert!(!needs_drop::<T>()); };` at compile time.
2. **C99 / C++20 header verification (Tier 2)**: `SYNOP_STATIC_ASSERT` in `generated/include/synop_abi.h` and C++20 `static_assert` enforce matching field sizes and offsets (compatible with `-fno-exceptions -fno-rtti`).
3. **Managed runtime verification (Tiers 3 & 4)**: C# verifies blittable structs via `Unsafe.SizeOf<T>()`, while Java 23 Panama checks byte sizes before downcalls via `MemoryLayout.structLayout(...)` + `byteSize()`.
4. **Protected runtime call protocol**: When a host invokes an `extern "C"` entry point, `ffi_guard` clears the thread-local `ErrorSlot`, runs the body, and on error or panic returns a `SynopStatus` code while letting the host fetch UTF-8 diagnostics via `synop_last_error_utf8(&len)`.
5. **Equal support across all 6 development languages**: All `1,798` C99 symbols and `180` fixed PODs share the exact same status codes and error contract across **Rust · Python (`synop`) · TypeScript (`synop-node`) · C99/C++20 · C#/Unity · Java 23/Kotlin**.
:::

```mermaid
sequenceDiagram
    autonumber
    participant Host as Host (C / C++ / C# / Java)
    participant Firewall as PanicFirewall (ffi_guard)
    participant Core as RustCore (synop-*)
    participant TLS as ErrorSlotTLS (1032B Copy)

    Host->>Firewall: extern C call (raw pointers, scalars)
    Firewall->>TLS: clear_last_error() -> ErrorSlot::EMPTY
    Firewall->>Core: catch_unwind(AssertUnwindSafe(f))
    alt Success
        Core-->>Firewall: Ok(())
        Firewall-->>Host: SYNOP_OK (0)
    else NULL / non-finite / compute error
        Core-->>Firewall: Err((code, msg))
        Firewall->>TLS: set_last_error(code, msg[..1023] + NUL)
        Firewall-->>Host: SynopStatus (1..6)
        Host->>TLS: synop_last_error_utf8(&len)
    else Rust panic caught
        Core-->>Firewall: Err(panic payload)
        Firewall->>TLS: set_last_error(255, panic message)
        Firewall-->>Host: SYNOP_ERR_PANIC (255)
        Host->>TLS: synop_last_error_utf8(&len)
    end
```

---

## 7. Current Limitations and Caveats

- **`panic = "abort"` build profiles**: `ffi_guard`'s `catch_unwind` catches panics only under `panic = "unwind"` (the default). Switching a release profile to `panic = "abort"` terminates the process immediately instead of returning `SYNOP_ERR_PANIC`.
- **Error message length and lifetime**: Because `ErrorSlot` is fixed at `1032B`, UTF-8 messages longer than `1023B` are truncated. Moreover, the pointer returned by `synop_last_error_utf8` remains valid only **until the next FFI error on the same thread**; copy it host-side if retaining it longer.
- **Host buffer ownership**: `require_slice` and `require_slice_mut` verify only NULL safety and length `0`. Ensuring the passed pointer actually backs `len` valid elements without cross-thread data races remains the calling language's contract (C/C++/C#/Java).

---

:::details Implementation Specification (`SynopStatus` Codes, `ErrorSlot`, and Representative Fixed PODs)

| Symbol / Struct | Value / Size | Alignment / Rule | Source / Verification Tier |
| :--- | :--- | :--- | :--- |
| `SYNOP_OK` | `0u` | Success return | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_NULL_POINTER` | `1u` | Rejected by `NonNull::new` | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_INVALID_ARG` | `2u` | Out-of-range index, shape, or buffer capacity | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_NON_FINITE` | `3u` | `NaN` / `±Inf` at domain or tensor boundary | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4u` | `DomainScalarError::OutOfDomain` | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_COMPUTE` | `5u` | General `ComputeError` mapping | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_RL` | `6u` | RL error when `framework` feature is enabled | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_PANIC` | `255u` | Caught by `ffi_guard`'s `catch_unwind` | `firewall.rs`, `synop_c.h` |
| `ErrorSlot` | `1032 B` | `Copy`, `!needs_drop`, up to `1023B` + NUL | `firewall.rs` |
| `SynopDeviceHandle` | `8 B` | `kind: u32` + `id: u32` | `generated/include/synop_abi.h` |
| `SynopNumericStatusInfo` | `12 B` | `align(4)`; two `u32` + four `u8` flags | Verified across 4 tiers |
| `SynopVisionBox4` | `16 B` | `!needs_drop` bounding-box POD | `vision.rs`, `synop_c_vision.h` |
| `SynopGrpoLossResult` | `40 B` | `align(8)`; five `f64` metrics | Verified across 4 tiers |
| `SynopServeSamplingParams` | `48 B` | Sampling configuration POD | Verified across 4 tiers |
| `SynopTensorShapeSpec` | `72 B` | `dims[8]` (`i64`) + `rank: u8` + `_pad[7]` | `generated/include/synop_abi.h` |
| `SynopRlFlowGrpoConfig` | `80 B` | Flow-GRPO trainer configuration POD | `rl_trainers.rs` |
| `SynopVisionLayerCatalog` | `128 B` | `!needs_drop` vision layer size table | `vision.rs`, `synop_c_vision.h` |
| `SynopTensorMetaInfo` | `184 B` | Tensor metadata snapshot POD | `tensor.rs`, `synop_c_tensor.h` |
| `SynopModelCardInfo` | `208 B` | Model card summary POD | `model.rs`, `synop_c_model.h` |
:::
