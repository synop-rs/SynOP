# Was ist die C99-ABI-Firewall und die 4-Schichten-POD-Prüfung?

:::tldr
- **Ziel** | Verstehen, wie `libsynop_ffi` Rust-Unwinds abfängt, NULL-Zeiger und nicht-endliche Eingaben abweist und Struct-Byte-Layouts über 6 Sprachen hinweg festschreibt.
- **Pipeline** | `Host-Aufruf` -> `ffi_guard` (`catch_unwind`) -> `NonNull`- / Wertebereichsprüfung -> `Rust-Kern` -> 1032B TLS `ErrorSlot`
- **Garantie** | Null ABI-übergreifende Panics, `dlclose`-sicheres `!needs_drop`-TLS und 4 Compile-/Testzeit-Prüfschichten für POD-Größen über `SYNOP_SCHEMA_ABI_VERSION 0x00010300`.
:::

---

## 1. Was ist die C99-ABI-Firewall?

Die **C99-ABI-Firewall** ist die Grenzschicht in `crates/synop-ffi`, die Rust-Interna hinter einer reinen `extern "C"`-Oberfläche (`libsynop_ffi.so` / `libsynop_ffi.a`) isoliert. Kein Rust-Panic, kein `Result` und kein Fat Pointer überschreitet jemals diese Grenze.

Jede exportierte Funktion kapselt ihren Rumpf in `ffi_guard`, liefert einen festbreiten `SynopStatus` (`u32`) zurück und legt UTF-8-Diagnosen in einem Thread-lokalen `ErrorSlot` ab. Nachgelagerte Hosts lesen Fehler über `synop_last_error_code()` und `synop_last_error_utf8(out_len)` aus.

:::cards
@card [FIREWALL] `ffi_guard` (`PanicFirewall`)
Führt Closures innerhalb von `catch_unwind(AssertUnwindSafe(f))` aus und löscht beim Eintritt veraltete Thread-Fehler. Wandelt `&str`- oder `String`-Panic-Payloads per Downcast in `SYNOP_ERR_PANIC` (`255`) um.

@card [TLS] 1032B `Copy` `ErrorSlot`
Speichert `code: u32`, `len: u32` und `msg: [u8; 1024]` mit NUL-Terminator bei maximal 1023 Bytes. Prüft per Assertion `!needs_drop::<ErrorSlot>()`, sodass `dlclose` und `FreeLibrary` niemals Heap-Destruktoren ausführen.

@card [EINGANG] `NonNull`-Zeiger- & Slice-Prüfungen
`require_non_null`, `require_non_null_mut`, `require_slice` und `require_slice_mut` weisen NULL-Zeiger mit `SYNOP_ERR_NULL_POINTER` (`1`) ab. Slices der Länge null liefern sicher `&[]` zurück, ohne zu dereferenzieren.

@card [RAII] Opake 8B-Handles
`SynopTensorHandle` überquert C als opaker 8-Byte-Zeiger auf Basis von `Box::into_raw`. Sowohl `synop_tensor_free` als auch `synop_string_free` sind NULL-sichere No-Ops analog zu C `free`.
:::

```mermaid
flowchart TD
    subgraph SSOT["Single Source of Truth (synop-opschema)"]
        ABI["SCHEMA_ABI_VERSION = 0x00010300<br/>63 Kern-Ops + Feste #[repr(C)]-Verträge"]:::copper
    end

    subgraph LOCK["4-Schichten-POD-Layout-Sperre über 6 Sprachen"]
        L1["Schicht 1: Rust (crates/synop-ffi)<br/>307 size_of + 106 !needs_drop Assertions"]:::teal
        L2["Schicht 2: C99 / C++20 (cpp/include)<br/>179 SYNOP_STATIC_ASSERT + 255 static_assert"]:::teal
        L3["Schicht 3: C# / .NET / Unity (csharp)<br/>189 Unsafe.SizeOf&lt;T&gt;()-Assertions"]:::teal
        L4["Schicht 4: Java 23 Panama / Kotlin (jvm)<br/>180 structLayout + 183 byteSize()-Prüfungen"]:::teal
        NATIVE["Python (PyO3) &amp; TypeScript (napi-rs)<br/>Direkte Rust-ABI + gemeinsame SSOT-Op-Tabellen"]:::copper
    end

    ABI --> L1
    L1 --> L2
    L2 --> L3
    L2 --> L4
    ABI --> NATIVE
```

---

## 2. Warum ungeschütztes `extern "C"` in Produktion scheitert

In Rust ist das Unwinding eines Panics über einen `extern "C"`-Stackframe hinweg undefiniertes Verhalten (UB). Compiler für C99, C++20 (`-fno-exceptions -fno-rtti`), .NET oder die JVM können Rust-Stackframes nicht interpretieren.

Thread-lokale Fehlerpuffer bergen beim dynamischen Entladen über `dlclose` oder `FreeLibrary` ein zweites Risiko. Hält ein TLS-Slot einen Heap-`String` mit Destruktor, kann das Thread-Teardown nach dem Entladen der Bibliothek in nicht gemappten Code springen.

:::compare
@col bad Ungeschütztes `extern "C"` & Heap-TLS
- Ein Panic innerhalb von Rust entlädt sich über `extern "C"` und führt zu UB oder sofortigem Prozessabbruch.
- Ungeprüfte Dereferenzierungen roher Zeiger lösen Segfaults in Host-Runtimes (JVM, CLR, Python, C++) aus.
- Auf dem Heap allozierte TLS-`String`-Puffer registrieren Destruktoren, die nach `dlclose`/`FreeLibrary` abstürzen können.
- Stille Struct-Größenabweichungen beschädigen Felder sprachübergreifend, wenn ein Header Padding vergisst.

@col good `PanicFirewall` + 1032B `!needs_drop`-TLS-`ErrorSlot`
- `ffi_guard` fängt jeden Panic und jedes `Err` innerhalb von `catch_unwind` ab und gibt einen `u32`-`SynopStatus` zurück.
- `NonNull`-Guards wandeln jeden NULL-Zeiger oder Slice in `SYNOP_ERR_NULL_POINTER` (`1`) um.
- `ErrorSlot` ist `const`-initialisiert, `Copy`, `1032` Bytes groß und zur Kompilierzeit nachweislich `!needs_drop`.
- Vier Prüfschichten erkennen jede Byte-Größen- oder Ausrichtungsabweichung zur Kompilier- oder Testzeit.
:::

---

## 3. Ablauf eines geschützten FFI-Aufrufs & der 4-Schichten-POD-Sperre

Jeder FFI-Aufruf folgt einem deterministischen Error-Slot-Protokoll. `ffi_guard` löscht den Thread-lokalen `ErrorSlot` des Aufrufers vor dem Eintritt in Rust, sodass niemals veraltete Meldungen über Aufrufe hinweg durchsickern.

Der Begleitpuffer `LAST_ERROR_BUF` (`UnsafeCell<[u8; 1024]>`) hält die kopierten, NUL-terminierten UTF-8-Bytes synchron auf demselben Thread. Von `synop_last_error_utf8` zurückgegebene Zeiger bleiben bis zum nächsten FFI-Fehler auf diesem Thread gültig.

```mermaid
sequenceDiagram
    autonumber
    participant Host as Host (C / C++ / C# / Java)
    participant Firewall as PanicFirewall (ffi_guard)
    participant Core as RustCore (synop-compute / rl)
    participant TLS as ErrorSlotTLS (1032B Copy)

    Host->>Firewall: extern "C"-Aufruf (rohe Zeiger, Skalare)
    Firewall->>TLS: clear_last_error() -> ErrorSlot::EMPTY
    Firewall->>Core: catch_unwind(AssertUnwindSafe(f))
    alt Normaler Erfolg
        Core-->>Firewall: Ok(())
        Firewall-->>Host: SYNOP_OK (0)
    else NULL / nicht-endlich / Rechenfehler
        Core-->>Firewall: Err((code, msg))
        Firewall->>TLS: set_last_error(code, msg[..1023] + NUL)
        Firewall-->>Host: SynopStatus (1..6)
        Host->>TLS: synop_last_error_utf8(&amp;len)
    else Rust-Panic abgefangen
        Core-->>Firewall: Err(panic payload)
        Firewall->>TLS: set_last_error(255, "Rust panic caught...")
        Firewall-->>Host: SYNOP_ERR_PANIC (255)
        Host->>TLS: synop_last_error_utf8(&amp;len)
    end
```

:::steps
#### 1. Rust-Layouts mit `size_of` und `!needs_drop` absichern
Jedes `#[repr(C)]`-POD-Struct in `crates/synop-ffi/src/*.rs` enthält `const _: () = { assert!(core::mem::size_of::<T>() == N); assert!(!core::mem::needs_drop::<T>()); };`-Prüfungen. Die Crate erzwingt derzeit **307** `size_of`- und **106** `!needs_drop`-Compile-Time-Assertions.

#### 2. Layouts in C99 `_Static_assert` und C++20 `static_assert` spiegeln
`generated/include/synop_abi.h` definiert `SYNOP_STATIC_ASSERT(cond, msg)` als `_Static_assert` in C99 und als `static_assert` in C++20. Header unter `cpp/include/` erzwingen **179** `SYNOP_STATIC_ASSERT`-Prüfungen sowie **255** C++20-`static_assert`-Wrapper-Prüfungen.

#### 3. Blittable C#-Structs mit `Unsafe.SizeOf<T>()` verifizieren
Verwaltete P/Invoke-Structs in `csharp/` können keine C-Präprozessor-Assertions ausführen. Unit-Tests wie `Stage0SmokeTests.cs` führen **189** `Unsafe.SizeOf<T>()`-Prüfungen gegen die exakten C99-Byte-Größen aus.

#### 4. Java-23-Panama-Layouts über `ValueLayout` und `byteSize()` erzwingen
`jvm/synop-java/src/main/java/rs/synop/nativeabi/*.java` deklariert **180** `MemoryLayout.structLayout(...)`-Definitionen aus expliziten `ValueLayout.*`-Primitiven. JUnit-Tests prüfen **183** exakte `byteSize()`-Gleichheiten, bevor Downcall-Handles aufgerufen werden.
:::

---

## 4. Referenz für `SynopStatus` & PODs mit festem Layout

:::details Alle `SynopStatus`-Codes & verifizierte POD-Beispiele mit festem Layout
| Symbol / Struct | Wert / Größe | Ausrichtung / Regel | Quelle / Prüfschicht |
| :--- | :--- | :--- | :--- |
| `SYNOP_OK` | `0u` | Fehlerfreie Rückkehr | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_NULL_POINTER` | `1u` | Abgewiesen durch `NonNull::new` | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_INVALID_ARG` | `2u` | Ungültiger Index, Shape oder Pufferkapazität | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_NON_FINITE` | `3u` | `NaN` oder `±Inf` am Domain-/Tensor-Eingang | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4u` | `DomainScalarError::OutOfDomain` | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_COMPUTE` | `5u` | Fallback-Abbildung für `ComputeError` | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_RL` | `6u` | Feature-gesicherte `framework`-RL-Fehler | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_PANIC` | `255u` | Abgefangen durch `catch_unwind` in `ffi_guard` | `firewall.rs`, `synop_c.h` |
| `ErrorSlot` | `1032 B` | `Copy`, `!needs_drop`, max. 1023B Nachricht + NUL | `firewall.rs` (`size_of`, `!needs_drop`) |
| `SynopDeviceHandle` | `8 B` | `kind: u32` + `id: u32` | `generated/include/synop_abi.h` |
| `SynopNumericStatusInfo` | `12 B` | `align(4)`; 2 `u32` + 4 `u8`-Flags | `synop_c.h`, C# `Unsafe.SizeOf`, Java `ValueLayout` |
| `SynopVisionBox4` | `16 B` | `!needs_drop` Bounding-Box-POD | `vision.rs`, `synop_c_vision.h` |
| `SynopGrpoLossResult` | `40 B` | `align(8)`; 5 `f64`- / `double`-Metriken | `synop_c.h`, C# `Unsafe.SizeOf`, Java `ValueLayout` |
| `SynopServeSamplingParams` | `48 B` | Sampling-Konfigurations-POD | `serve.rs`, C# `Unsafe.SizeOf`, Java `ValueLayout` |
| `SynopTensorShapeSpec` | `72 B` | `dims[8]` (`i64`) + `rank: u8` + `_pad[7]` | `generated/include/synop_abi.h` |
| `SynopRlFlowGrpoConfig` | `80 B` | Flow-GRPO-Trainer-Konfigurations-POD | `rl_trainers.rs` (`size_of`) |
| `SynopVisionLayerCatalog` | `128 B` | `!needs_drop` Vision-Layer-Größentabelle | `vision.rs`, `synop_c_vision.h` |
| `SynopTensorMetaInfo` | `184 B` | Tensor-Metadaten-Snapshot-POD | `tensor.rs`, `synop_c_tensor.h` |
| `SynopModelCardInfo` | `208 B` | Model-Card-Zusammenfassungs-POD | `model.rs`, `synop_c_model.h`, C# `Unsafe.SizeOf` |
:::
