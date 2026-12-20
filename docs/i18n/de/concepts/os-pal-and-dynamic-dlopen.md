# Was sind OS-PAL und dynamisches `dlopen`?

:::tldr
- **Ziel** | Lernen, wie `synop_hal::pal` Betriebssystemaufrufe hinter Laufzeit-`dlopen`/`dlsym` isoliert, `fork()` erkennt und ZIP-Slip-Pfadangriffe blockiert.
- **Pipeline** | `LibrarySearchPolicy` -> `DynamicLib::open` -> `DriverProbeSpec::probe` -> `SymbolResolver` -> `ForkEpochStamp`
- **Garantie** | Null Compile-Time-Verknüpfung mit Hersteller-SDKs, null CWD-DLL-Hijacking, RFC-1857-drop-sicheres `dlclose` und 0-Byte-`PathNormalizer`.
:::

---

## 1. Was ist eine OS-PAL?

Eine **OS Platform Abstraction Layer (PAL)** ist die schlanke Grenze zwischen SynOP und rohen Betriebssystem-APIs. In `synop-hal` enthält `loader.rs` null `#[cfg(target_os)]`-Zweige und delegiert jeden OS-Aufruf an `OsPal` in `backend.rs`.

Diese Trennung hält Treiberladen, Symbolauflösung und Pfadprüfungen unter Linux, Windows und macOS identisch. Fehlende GPU-Treiber geben einen typisierten `DriverProbeResult::NotInstalled`-Wert zurück, statt den Programmstart zum Absturz zu bringen.

:::cards
@card [MODUL 037] `OsPal` & `ForkEpochStamp`
Kapselt POSIX-`dlopen`/`dlsym`/`dlclose`/`dlerror` ohne externe Crates. Speichert `(pid: u32, epoch: u64)` in `ForkEpochStamp`, um Kindprozesse nach `fork()` abzufangen.

@card [MODUL 040] `DynamicLib` & `RawSymbolPtr`
Besitzt das `RawLibHandle` per RAII und löst Symbole als `!Send + !Sync`-`RawSymbolPtr`-Werte auf. `transmute_fn` prüft Größe und Ausrichtung von Funktionszeigern zur Kompilierzeit.

@card [PROBE] `DriverProbeSpec` & `SymbolResolver`
Führt eine einmalige, TOCTOU-freie Probe über betriebssystemspezifische Kandidatennamen durch. Prüft erforderliche Symbole und `min_abi_version`, bevor `Arc<DynamicLib>` in `Found` übergeben wird.

@card [FIREWALL] `PathNormalizer` (0B ZST)
Weist Path Traversal, Backslashes, Laufwerks-Doppelpunkte, Steuerbytes, Symlinks und reservierte Windows-Namen (`CON`..`LPT9`) ab. Erzwingt ein Limit von 4096 Bytes für relative Pfade.
:::

```mermaid
flowchart TD
    subgraph UPPER["Aufrufer-Schicht (Null cfg(target_os))"]
        SPEC["DriverProbeSpec::probe()<br/>candidates + required_symbols + min_abi_version"]:::copper
        PATH["Archiv- / Plugin-Loader<br/>PathNormalizer::join_confined()"]:::copper
    end

    subgraph PAL_MOD["synop_hal::pal (OS-Firewall)"]
        POL["LibrarySearchPolicy<br/>SystemOnly / SystemAndBundled / ExplicitAbsPathOnly"]:::teal
        LIB["DynamicLib + SymbolResolver<br/>RAII RawLibHandle + RawSymbolPtr"]:::teal
        FORK["ForkEpochStamp<br/>pid: u32 + epoch: u64"]:::teal
        OS["OsPal (backend.rs)<br/>POSIX dlopen / dlsym / dlclose"]:::teal
    end

    subgraph OUT["Sichere Laufzeitergebnisse"]
        FOUND["DriverProbeResult::Found<br/>Arc&lt;DynamicLib&gt; + path + abi_version"]
        NONE["DriverProbeResult::NotInstalled<br/>Sauberer CPU-Fallback"]
        BAD["DriverProbeResult::IncompatibleAbi<br/>missing_symbol oder alte ABI"]
    end

    SPEC --> POL --> LIB --> OS
    PATH --> OS
    LIB --> FORK
    OS --> FOUND & NONE & BAD
```

---

## 2. Warum Laufzeit-`dlopen` Compile-Time-SDK-Linking schlägt

Statisches oder Build-Time-SDK-Linking zwingt jeden Build-Host dazu, mehrere Gigabyte große Hersteller-Toolkits zu installieren. Zudem scheitert ein gegen `libcuda.so.1` gelinktes Binary auf reinen CPU-Maschinen bereits im dynamischen Linker des Betriebssystems, bevor `main()` überhaupt läuft.

Laufzeit-`dlopen` und `dlsym` verschieben die Treibererkennung in die Ausführung. Ein einziges Pure-Rust-Binary baut ohne CUDA-, ROCm-, Vulkan- oder TPU-SDKs und passt sich beim Start an das vorhandene Silizium an.

:::compare
@col bad Compile-Time-Verknüpfung mit Hersteller-SDKs
- Erfordert CUDA-, ROCm- oder Hersteller-SDKs auf jedem Entwickler-Laptop und CI-Runner.
- Benötigt separate Binaries oder Wheels für CPU-only-, CUDA-12.x- und ROCm-Ziele.
- Ein fehlender Treiber bricht den Start ab, bevor die Fehlerbehandlung der Anwendung greift.
- Ungeprüfte `dlclose`-Reihenfolge kann dynamische Bibliotheken entladen, während GPU-Kontexte noch laufen.

@col good SynOP Laufzeit-`dlopen` / `dlsym` (`synop_hal::pal`)
- Kompiliert ein einziges Binary ohne installierte Hersteller-SDK-Toolkits.
- `DriverProbeSpec::probe()` öffnet einen Kandidaten genau einmal und liefert `Found`, `NotInstalled` oder `IncompatibleAbi`.
- `LibrarySearchPolicy` blockiert DLL-Hijacking aus dem aktuellen Arbeitsverzeichnis standardmäßig.
- Durch `_lib: Arc<DynamicLib>` als letztes Vtable-Feld werden GPU-Kontexte garantiert vor `dlclose` verworfen (RFC 1857).
:::

---

## 3. `fork()` absichern und ZIP-Slip blockieren

Zwei OS-nahe Fehler korrumpieren ML-Runtimes stillschweigend: das Vererben aktiver GPU-Kontexte über Unix-`fork()` und das Entpacken bösartiger Modellarchive außerhalb des Zielverzeichnisses.

Pythons `multiprocessing` nutzt unter Linux standardmäßig `fork()`. Ein geforktes Kind erbt Treiber-Handles des Elternprozesses, die nun zum falschen Prozess gehören — was Hänger oder korrupten GPU-Speicher verursacht.

`ForkEpochStamp::current()` speichert `(std::process::id(), pid as u64)` bei der Kontexterstellung. Ein Aufruf von `verify_current()` vergleicht Live-PID und Epoche und liefert `Err((old_epoch, cur_epoch))`, falls ein Fork stattgefunden hat.

```mermaid
sequenceDiagram
    autonumber
    participant Parent as Elternprozess (PID 100)
    participant Pal as OsPal / DynamicLib
    participant Child as Geforkter Worker (PID 101)
    participant Zip as PathNormalizer (0B ZST)

    Parent->>Pal: DynamicLib::open_arc("libcuda.so.1", SystemOnly)
    Pal-->>Parent: Arc&lt;DynamicLib&gt; + ForkEpochStamp(pid=100, epoch=100)
    Parent->>Child: multiprocessing.fork()
    Child->>Pal: stamp.verify_current()
    Pal-->>Child: Err((100, 101)) — veraltetes GPU-Handle blockiert
    Note over Child,Zip: Vor dem Laden von Sidecar-Plugins oder Archiven:
    Child->>Zip: join_confined(base_dir, "../../evil.so")
    Zip-->>Child: Err(LoaderError::PathTraversal)
```

:::steps
#### 1. `LibrarySearchPolicy` vor dem Öffnen erzwingen
`DynamicLib::open` weist interne NUL-Bytes ab (`LoaderError::InteriorNul`). Unter `ExplicitAbsPathOnly` schlagen relative Namen mit `LoaderError::PolicyViolation` fehl.

#### 2. Einmalig proben, um TOCTOU-Races auszuschließen
`DriverProbeSpec::probe()` ruft `DynamicLib::open_arc` auf, prüft jedes `required_symbol` und führt `abi_probe_fn` auf demselben Handle aus. Es findet weder eine zweite Pfadsuche noch ein erneutes Öffnen statt.

#### 3. Vtable-Felder für RFC-1857-Drop-Sicherheit ordnen
Rust verwirft Struct-Felder von vorn nach hinten. Jedes `*ApiVTable` legt `_lib: Arc<DynamicLib>` als **letztes** Feld ab, damit Treiber-Handles vor `dlclose` freigegeben werden.

#### 4. Archiveinträge und explizite Pfade mit `PathNormalizer` prüfen
`validate_archive_entry` blockiert leere Strings, Pfade über 4096 Bytes, Bytes `< 0x20`, `\`, `:`, führende `/`, `.`, `..`, abschließende `.`/` ` sowie reservierte Windows-Stämme (`CON`–`LPT9`). `join_confined` weist anschließend vorhandene Symlinks oder Reparse-Points ab (`LoaderError::SymlinkEscape`).
:::

---

## 4. API- & Sicherheitsrichtlinien-Referenz

:::details Matrix für `LibrarySearchPolicy`, `PalError` und `LoaderError`
| Typ / Variante | Größe / Regel | Zweck |
| :--- | :--- | :--- |
| `LibrarySearchPolicy::SystemOnly` | `u8` (`0`) | Lädt nur aus System-Bibliothekspfaden des OS; blockiert CWD-Hijacking. |
| `LibrarySearchPolicy::SystemAndBundled` | `u8` (`1`) | Erlaubt Systempfade sowie mitgelieferte Sidecar-Verzeichnisse. |
| `LibrarySearchPolicy::ExplicitAbsPathOnly` | `u8` (`2`) | Erfordert kanonisierten absoluten Pfad über `validate_explicit_library_path`. |
| `RawSymbolPtr` | `#[repr(transparent)] NonNull<c_void>` | `!Send + !Sync`-Symbolzeiger; Compile-Time-Größen-/Ausrichtungs-Assertion in `transmute_fn`. |
| `ForkEpochStamp` | `pid: u32` + `epoch: u64` | Erkennt `fork()`, sobald `cur.pid != self.pid` oder `cur.epoch != self.epoch`. |
| `PathNormalizer` | `0 B` ZST | Blockiert ZIP-Slip (`..`, `\`, `:`, führendes `/`, Steuerbytes, `CON`–`LPT9`, Symlinks). |
| `PalError` | `24 B` (`Copy`) | OS-Fehler-Enum: `NotFound`, `SymbolNotFound`, `PermissionDenied`, `InvalidArgument`, `OsRaw`. |
| `LoaderError` | `Display + Error + Send + Sync` | Loader-Fehler-Enum für `LibraryNotFound`, `LoadFailed`, `SymbolNotFound`, `IncompatibleAbi`, `PolicyViolation`, `PathTraversal`, `SymlinkEscape`, `InteriorNul`, `InvalidUtf8Path`. |
:::
