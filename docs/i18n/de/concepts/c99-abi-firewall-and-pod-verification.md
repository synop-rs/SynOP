# Multi-Sprachunterstützung & sprachübergreifende ABI

:::tldr
- **Ziel (Multi-Sprachunterstützung)** | Anstatt den Deep-Learning-Engine-Kern sechsmal pro Sprache neu zu implementieren, teilen sich **alle 6 Entwicklersprachen — Python · TypeScript · C99/C++20 · C#/Unity · Java 23/Kotlin · Rust — denselben einzelnen Rust-Kern** mit identischer Leistung und identischem Verhalten.
- **Lösung (sprachübergreifende C99-ABI)** | Als gemeinsamer kleinster Nenner dient eine **reine C99-ABI** (`libsynop_ffi`, `1,798` Symbole) an der Sprachgrenze; darüber verhindern `ffi_guard` (`catch_unwind`-Panic-Firewall), ein `1032B`-`!needs_drop`-TLS-`ErrorSlot` und die **4-Schichten-POD-Größenverifikation** (`180` Structs) sprachübergreifende Abstürze und Speicherkorruption bereits im Ansatz.
- **Unterstütztes Ökosystem** | Python (`PyO3`, Forschung & Training) · TypeScript (`Node-API v9`, Web/Server) · C99/C++20 (`-fno-exceptions -fno-rtti`, Unreal/Embedded) · C# (`netstandard2.1` + IL2CPP, Unity) · Java 23 (`Panama FFM`) / Kotlin (Android-/iOS-Backends).
:::

---

## 1. Warum nutzt Multi-Sprachunterstützung eine sprachübergreifende ABI?

KI-Modelle entstehen meist in Python, produktive Systeme laufen jedoch in **unterschiedlichen Sprachumgebungen**: Web-Server (TypeScript), Game-Engines (C++/Unreal · C#/Unity), Enterprise- und Mobile-Backends (Java/Kotlin · Android/iOS) sowie Systemlaufzeiten (Rust/C).

Der übliche Ansatz — die Engine für jede Sprache separat zu implementieren — führt zu abweichenden Rechenergebnissen zwischen den Sprachen und versechsfacht den Wartungsaufwand. SynOP geht den umgekehrten Weg: **Ein einziger Rust-Kern** wird implementiert, und davor steht eine **sprachübergreifende ABI (C99-Spezifikation)**, die jede Host-Sprache identisch versteht.

```mermaid
flowchart TD
    CORE["Einzelner SynOP-Rust-Kern (22 Crates: Compute · Training · Distributed · Serving · Diagnostics)"]:::copper
    ABI["Lösung: Gemeinsame sprachübergreifende C99-ABI-Grenze (libsynop_ffi: 1,798 Symbole + 180 PODs)"]:::teal
    FW["Grenzschutz: PanicFirewall + 1032B ErrorSlot + 4-Schichten-POD-Verifikation"]:::slate
    PY["Python (PyO3 direkt): Forschung · Training · Jupyter"]:::copper
    TS["TypeScript (Node-API v9 direkt): Web · API-Server"]:::copper
    CPP["C99 / C++20: Unreal · Embedded · System"]:::teal
    CS["C# / .NET / Unity (IL2CPP): Spiele · Desktop"]:::teal
    JVM["Java 23 (Panama FFM) / Kotlin: Backend · Android/iOS"]:::teal

    CORE --> ABI
    ABI --> FW
    CORE --> PY
    CORE --> TS
    FW --> CPP
    FW --> CS
    FW --> JVM
```

Diese Grafik zeigt die gesamte Multi-Sprachstrategie von SynOP:
- **Python (`PyO3`) und TypeScript (`Node-API v9`)** binden sich über native Erweiterungsschnittstellen direkt an den Rust-Kern an.
- **C99/C++20, C#/Unity und Java 23/Kotlin** rufen denselben Kern über die gemeinsame **C99-ABI (`libsynop_ffi`)** auf.
- Die folgenden Abschnitte erläutern im Detail, wie die **Firewall (`PanicFirewall`) und die 4-Schichten-POD-Verifikation** sicherstellen, dass diese sprachübergreifende ABI im Produktionsbetrieb stabil bleibt.

---

## 2. Zentrale Begriffe vorab

- **ABI (Application Binary Interface)**: Nicht die Funktionsnamen auf API-Ebene, sondern die binäre Vereinbarung, **in welchen Registern Argumente übergeben werden, an welchen Byte-Offsets Struct-Felder liegen und wer Speicher freigibt**. Da sich interne Rust-Layouts zwischen Compiler-Versionen ändern können, dürfen sie nicht direkt nach außen offengelegt werden.
- **FFI (Foreign Function Interface)**: Brücke, über die andere Sprachen wie Python, C#, Java oder C++ Funktionen einer nativen dynamischen Bibliothek (`libsynop_ffi.so` / `.dll` / `.dylib`) direkt aufrufen.
- **Stack-Unwinding & undefiniertes Verhalten (UB)**: Tritt ein Rust-Panic auf, rollt Unwinding den Aufruf-Stack rückwärts ab und führt Destruktoren aus. Überschreitet dieser Vorgang eine `extern "C"`-Grenze, können C-/JVM-/CLR-Laufzeiten den Rust-Stackframe nicht interpretieren, was zu **undefiniertem Verhalten (sofortiger Absturz oder Speicherzerstörung)** führt.
- **POD (Plain Old Data, festes `#[repr(C)]`-Layout)**: Einfache Datenstrukturen ohne Konstruktor, Destruktor oder Zeiger-Indirektion, mit **fester Byte-Größe und C-konformer Feldanordnung** (`!needs_drop`). C#, Java und C++ müssen sie bytegenau identisch lesen können.
- **TLS (Thread-Local Storage) & `dlclose`-Sicherheit**: Thread-spezifischer globaler Fehlerpuffer. Besitzt dieser Puffer einen Destruktor (wie ein Heap-`String`), führt das Beenden eines Threads nach einem `dlclose()` durch den Host **bereits entladenen Destruktorcode** aus und erzeugt einen Segfault.
- **Opakes Handle (Opaque Handle)**: Ein 8-Byte-Zeiger (`SynopTensorHandle*` usw.), der die interne Rust-Definition verbirgt. Der Host manipuliert den Inhalt nicht direkt, sondern nutzt ausschließlich die bereitgestellten Erzeugungs-, Aufruf- und Freigabefunktionen (`synop_*_free`).

---

## 3. Auftretende Probleme und Lösungsansatz von SynOP

Beim Einsatz einer mehrsprachigen Deep-Learning-Engine in Produktion (z. B. Unity-/Unreal-Engines, JVM-Backends, Python-/Node-Server) treten Grenzprobleme typischerweise über 4 Wege auf:

1. **Panic-Leck**: Durchbricht ein `unwrap()` oder ein Index-Panic aus Rust einen `extern "C"`-Frame, stürzt der gesamte Host-Prozess irreparabel ab.
2. **NULL- und ungültige Slices**: Übergibt verwalteter oder nativer Host-Code einen NULL-Zeiger oder eine ungültige Länge, verursacht eine ungeprüfte Dereferenzierung sofort einen Segfault.
3. **Absturz nach `dlclose` / `FreeLibrary`**: Beim Hot-Reloading von Plugins springt der verzögerte Destruktor eines heapbasierten TLS-Fehlerobjekts in bereits freigegebenen Speicher.
4. **Stiller Struct-Padding-Versatz**: Weicht die Ausrichtung nur in einer einzigen Sprache (C-Header, C# `[StructLayout]` oder Java `MemoryLayout`) um 4 Bytes ab, geraten Felder ohne Fehlermeldung durcheinander und verfälschen numerische Werte.

SynOP blockiert dies in `crates/synop-ffi/src/firewall.rs` sowie durch eine **4-Schichten-Layoutverriegelung zur Kompilier- und Testzeit**:
- Jeder `extern "C"`-Einstiegspunkt wird mit `ffi_guard` (`catch_unwind`) umschlossen, sodass ein Panic sauber als Statuscode `SYNOP_ERR_PANIC` (`255`) zurückgegeben wird.
- `NonNull`-, Slice- und Finitheitsprüfungen lehnen NULL mit `SYNOP_ERR_NULL_POINTER` (`1`) und `NaN`/`±Inf` mit `SYNOP_ERR_NON_FINITE` (`3`) ab.
- `ErrorSlot` ist ein `const`-initialisiertes `1032B`-`Copy`-Struct (`code: u32`, `len: u32`, `msg: [u8; 1024]`), für das zur Kompilierzeit `!needs_drop::<ErrorSlot>()` bewiesen wird, sodass `dlclose`-Crashes ausgeschlossen sind.
- `SYNOP_SCHEMA_ABI_VERSION` in `synop-opschema` dient als Single Source of Truth (SSOT) und wird über **alle 4 Schichten (Rust → C99/C++20 → C# → Java 23 Panama)** per `size_of`, `_Static_assert`, `Unsafe.SizeOf` und `byteSize()` verifiziert.

---

## 4. Kernarchitektur

:::cards
- **`ffi_guard` (`PanicFirewall`)** | Fängt über `catch_unwind(AssertUnwindSafe(f))` sämtliche Rust-Panics und `Err`-Werte ab und bildet sie auf einen festbreiten `SynopStatus` (`u32`) ab
- **`1032B`-`!needs_drop`-`ErrorSlot`** | `code: u32` + `len: u32` + `msg: [u8; 1024]` (max. `1023B` + NUL). Bei `dlclose`/`FreeLibrary` werden 0 Destruktoren aufgerufen
- **Eingangswächter & opake 8B-Handles** | `require_non_null` und `require_slice` weisen NULL ab; Länge `0` liefert ohne Dereferenzierung ein sicheres `&[]`; `synop_*_free` ist NULL-sicher
- **4-Schichten-POD-Layoutverriegelung** | Rust `size_of`/`!needs_drop` → C99 `_Static_assert` & C++20 `static_assert` → C# `Unsafe.SizeOf<T>()` → Java 23 `ValueLayout` & `byteSize()`
:::

```mermaid
flowchart TD
    SSOT["Single Source of Truth: synop-opschema (SCHEMA_ABI_VERSION)"]:::copper
    L1["Schicht 1 Rust (synop-ffi): Compile-Time-Assert für size_of & !needs_drop"]:::teal
    L2["Schicht 2 C99 / C++20 (cpp/include): _Static_assert / static_assert"]:::teal
    L3["Schicht 3 C# / .NET / Unity: Unit-Prüfung mit Unsafe.SizeOf<T>()"]:::teal
    L4["Schicht 4 Java 23 Panama / Kotlin: Prüfung von structLayout & byteSize()"]:::teal
    NAT["Python (PyO3) & TypeScript (Node-API v9): direkte Rust-ABI-Anbindung"]:::copper

    SSOT --> L1
    L1 --> L2
    L2 --> L3
    L2 --> L4
    SSOT --> NAT
```

---

## 5. Unterschied zu herkömmlichen Ansätzen

:::compare
- **Ungeschütztes `extern "C"` & Heap-TLS** | Ein Rust-Panic überschreitet die Grenze als UB und beendet den Host-Prozess sofort. Fehlende Zeigerprüfungen bringen JVM-, CLR- oder Python-Hosts per Segfault zu Fall, und Heap-TLS-Destruktoren crashen nach `dlclose`.
- **SynOP `PanicFirewall` + 4-Schichten-POD-Verifikation** | Jeder Aufruf passiert `ffi_guard` und `NonNull`-Wächter und liefert einen strukturierten `SynopStatus`. Das `1032B`-`!needs_drop`-TLS ist `dlclose`-sicher, und Abweichungen bei Padding oder Größe schlagen bereits zur Kompilier- oder Testzeit fehl.
:::

---

## 6. Ausführungsablauf und Zuordnung auf 6 Entwicklersprachen

:::steps
1. **Rust-Layout verriegeln (Schicht 1)**: Für jedes `#[repr(C)]`-POD-Struct fixiert `const _: () = { assert!(size_of::<T>() == N); assert!(!needs_drop::<T>()); };` Größe und Destruktorfreiheit zur Kompilierzeit.
2. **C99-/C++20-Header prüfen (Schicht 2)**: `SYNOP_STATIC_ASSERT` in `generated/include/synop_abi.h` und C++20-`static_assert` erzwingen identische Feldgrößen und Offsets (kompatibel mit `-fno-exceptions -fno-rtti`).
3. **Verwaltete Laufzeiten prüfen (Schichten 3 & 4)**: C# validiert blittable Structs per `Unsafe.SizeOf<T>()`, während Java 23 Panama die Byte-Größe vor dem Downcall über `MemoryLayout.structLayout(...)` + `byteSize()` absichert.
4. **Geschütztes Laufzeit-Aufrufprotokoll**: Beim Aufruf einer `extern "C"`-Funktion leert `ffi_guard` zunächst den thread-lokalen `ErrorSlot`, führt den Code aus und liefert bei Fehler oder Panic einen `SynopStatus`; der Host liest die UTF-8-Diagnosemeldung anschließend über `synop_last_error_utf8(&len)`.
5. **Gleichwertige Unterstützung in 6 Entwicklersprachen**: Alle `1,798` C99-Symbole und `180` festen PODs arbeiten in **Rust, Python (`synop`), TypeScript (`synop-node`), C99/C++20, C#/Unity und Java 23/Kotlin** nach demselben Statuscode- und Fehlervertrag.
:::

```mermaid
sequenceDiagram
    autonumber
    participant Host as Host (C / C++ / C# / Java)
    participant Firewall as PanicFirewall (ffi_guard)
    participant Core as RustCore (synop-*)
    participant TLS as ErrorSlotTLS (1032B Copy)

    Host->>Firewall: extern-C-Aufruf (Rohzeiger, Skalare)
    Firewall->>TLS: clear_last_error() -> ErrorSlot::EMPTY
    Firewall->>Core: catch_unwind(AssertUnwindSafe(f))
    alt Erfolgreich
        Core-->>Firewall: Ok(())
        Firewall-->>Host: SYNOP_OK (0)
    else NULL / nicht-finit / Rechenfehler
        Core-->>Firewall: Err((code, msg))
        Firewall->>TLS: set_last_error(code, msg[..1023] + NUL)
        Firewall-->>Host: SynopStatus (1..6)
        Host->>TLS: synop_last_error_utf8(&len)
    else Rust-Panic abgefangen
        Core-->>Firewall: Err(panic payload)
        Firewall->>TLS: set_last_error(255, panic message)
        Firewall-->>Host: SYNOP_ERR_PANIC (255)
        Host->>TLS: synop_last_error_utf8(&len)
    end
```

---

## 7. Aktuelle Einschränkungen und Hinweise

- **Build-Profil `panic = "abort"`**: `catch_unwind` in `ffi_guard` fängt Panics nur mit `panic = "unwind"` (Standard) ab. Wird ein Release-Profil auf `panic = "abort"` umgestellt, beendet ein Panic den Prozess sofort, ohne `SYNOP_ERR_PANIC` zurückzugeben.
- **Länge und Lebensdauer von Fehlermeldungen**: Da `ErrorSlot` fest `1032B` groß ist, werden UTF-8-Meldungen oberhalb von `1023B` abgeschnitten. Zudem bleibt der von `synop_last_error_utf8` zurückgegebene Zeiger nur **bis zum nächsten FFI-Fehler auf demselben Thread** gültig und muss für längere Aufbewahrung vom Host kopiert werden.
- **Eigentum an Host-Puffern**: `require_slice` / `require_slice_mut` garantieren nur Sicherheit gegenüber NULL und Länge `0`. Dass ein übergebener Zeiger tatsächlich auf `len` gültige Elemente verweist und frei von Data-Races mit anderen Threads ist, liegt im Vertrag der aufrufenden Sprache (C/C++/C#/Java).

---

:::details Implementierungsspezifikation (`SynopStatus`-Codes, `ErrorSlot` & repräsentative feste PODs)

| Symbol / Struct | Wert / Größe | Ausrichtung / Regel | Quelle / Prüfschicht |
| :--- | :--- | :--- | :--- |
| `SYNOP_OK` | `0u` | Normale Rückgabe | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_NULL_POINTER` | `1u` | NULL in `NonNull::new` abgelehnt | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_INVALID_ARG` | `2u` | Index-, Form- oder Pufferkapazitätsfehler | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_NON_FINITE` | `3u` | `NaN` / `±Inf` am Domänen- oder Tensor-Eingang | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4u` | `DomainScalarError::OutOfDomain` | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_COMPUTE` | `5u` | Allgemeine Zuordnung von `ComputeError` | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_RL` | `6u` | RL-Fehler bei aktiviertem `framework`-Feature | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_PANIC` | `255u` | Durch `catch_unwind` in `ffi_guard` abgefangen | `firewall.rs`, `synop_c.h` |
| `ErrorSlot` | `1032 B` | `Copy`, `!needs_drop`, max. `1023B` + NUL | `firewall.rs` |
| `SynopDeviceHandle` | `8 B` | `kind: u32` + `id: u32` | `generated/include/synop_abi.h` |
| `SynopNumericStatusInfo` | `12 B` | `align(4)`; 2× `u32` + 4× `u8`-Flags | Über 4 Schichten verifiziert |
| `SynopVisionBox4` | `16 B` | `!needs_drop`-Bounding-Box-POD | `vision.rs`, `synop_c_vision.h` |
| `SynopGrpoLossResult` | `40 B` | `align(8)`; 5 `f64`-Metriken | Über 4 Schichten verifiziert |
| `SynopServeSamplingParams` | `48 B` | POD für Sampling-Konfiguration | Über 4 Schichten verifiziert |
| `SynopTensorShapeSpec` | `72 B` | `dims[8]` (`i64`) + `rank: u8` + `_pad[7]` | `generated/include/synop_abi.h` |
| `SynopRlFlowGrpoConfig` | `80 B` | POD für Flow-GRPO-Trainer-Konfiguration | `rl_trainers.rs` |
| `SynopVisionLayerCatalog` | `128 B` | `!needs_drop`-Größentabelle für Vision-Layer | `vision.rs`, `synop_c_vision.h` |
| `SynopTensorMetaInfo` | `184 B` | Tensor-Metadaten-Snapshot-POD | `tensor.rs`, `synop_c_tensor.h` |
| `SynopModelCardInfo` | `208 B` | Modellkarten-Zusammenfassungs-POD | `model.rs`, `synop_c_model.h` |
:::
