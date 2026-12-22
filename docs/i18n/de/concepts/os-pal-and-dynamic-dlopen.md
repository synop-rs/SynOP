# OS-PAL und dynamisches `dlopen`-Treiberladen

:::tldr
- **Gelöstes Problem** | Das direkte Linken von Hersteller-GPU-SDKs zur Build-Zeit lässt Build und Ausführung auf Rechnern ohne SDK scheitern; zudem verursachen `fork()` oder manipulierte Archivpfade Laufzeitausfälle und Sicherheitsvorfälle.
- **Ablaufpfad** | Suchrichtlinie prüfen -> einmaliges Öffnen (`dlopen`) -> Pflichtsymbole und ABI-Version prüfen -> `ForkEpochStamp` speichern -> Pfadvalidierung (`PathNormalizer`)
- **Laufzeitkosten** | Pfadvalidierungstyp `0 B`; die Treibersuche läuft nur einmal bei der Initialisierung, und ohne installierten Treiber wird statt eines Abbruchs ein CPU-Fallback-Status zurückgegeben.
:::

---

## 1. Wichtige Grundbegriffe vorab

Zunächst fassen wir die genaue Bedeutung der Betriebssystem- und Loader-Begriffe in diesem Dokument zusammen.

- **`OS PAL` (Operating System Platform Abstraction Layer, Betriebssystem-Abstraktionsschicht)**: Eine dünne Schicht, die plattformspezifische Regeln für das Öffnen von Dateien, das Laden von Bibliotheken und die Pfadauflösung unter Linux, Windows und macOS hinter einer gemeinsamen Schnittstelle verbirgt. Höherer Code ruft ohne betriebssystemspezifische Bedingungszweige dieselben Funktionen auf.
- **Dynamisches Linken und `dlopen` / `dlsym` / `dlclose`**:
  - Beim **Build-Zeit-Linken** werden externe Bibliotheken wie `libcuda.so.1` bereits beim Erstellen des Programms fest eingebunden. Fehlt die Datei auf dem Zielrechner, beendet sich der Prozess noch vor `main()`.
  - **`dlopen`** ist die Betriebssystemfunktion zum Laden einer dynamischen Bibliothek (`.so`/`.dll`/`.dylib`) **zur Laufzeit**. **`dlsym`** sucht in der geöffneten Bibliothek nach der Adresse einer Funktion anhand ihres Namens, und **`dlclose`** entlädt eine nicht mehr benötigte Bibliothek wieder aus dem Speicher.
- **`ABI` (Application Binary Interface, Binärschnittstelle)**: Die binäre Spezifikation (Funktionsnamen, Parametergrößen, Struct-Layout, Version), die zwischen zwei kompilierten Codeteilen übereinstimmen muss, damit Funktionsaufrufe und Datenaustausch korrekt funktionieren. Bei veraltetem Treiber und inkompatiblem `ABI` kann ein Aufruf sofort Speicher korrumpieren.
- **`TOCTOU` (Time-Of-Check to Time-Of-Use)**: Eine Race Condition, bei der zwischen dem **Prüfzeitpunkt** einer Datei und dem tatsächlichen **Öffnen** eine andere Datei untergeschoben wird. Werden Symbole und Version direkt am einmalig geöffneten Handle geprüft, entfällt dieses Zeitfenster.
- **`fork()`**: Ein Systemaufruf unter Linux/Unix, der einen laufenden Elternprozess klont und einen Kindprozess erzeugt. Dies ist das Standardverhalten von Python `multiprocessing`; wird ein aktives GPU-Treiber-Handle unverändert an das Kind vererbt, führen unterschiedliche Prozess-IDs zu Hängern (Hangs) oder Speicherkorruption.
- **`CWD`-Hijacking (Current Working Directory Hijacking)**: Eine Angriffstechnik, bei der eine gefälschte `libcuda.so` oder `foo.dll` im aktuellen Arbeitsverzeichnis platziert wird, damit ein Programm statt des regulären Systemtreibers die manipulierte Datei lädt.
- **Pfad-Traversal / `ZIP-slip` und symbolische Links**: Eine Schwachstelle, bei der Archiv- oder Plugin-Einträge über `../../evil.so` mit Elternverzeichnis-Sprüngen (`..`) Dateien außerhalb des erlaubten Verzeichnisses überschreiben oder lesen. Da **symbolische Links** auf beliebige andere Pfade zeigen können, droht ohne Prüfung ebenfalls ein Ausbruch aus dem Zielordner.
- **`RAII` (Resource Acquisition Is Initialization)**: Ein Muster, bei dem eine Ressource bei der Objekterzeugung geöffnet und beim Ende der Lebensdauer (`Drop`) automatisch freigegeben wird. Das reduziert vergessene oder falsch geordnete `dlclose`-Aufrufe.

---

## 2. Das Problem und der Lösungsansatz von SynOP

Werden GPU-SDKs wie CUDA, ROCm oder Vulkan direkt zur Build-Zeit gelinkt, muss jeder Entwicklungsrechner und jeder CI-Runner ein mehrere Gigabyte großes Toolkit installieren. Noch schwerwiegender ist, dass das Programm in reinen CPU-Umgebungen durch einen Fehler des dynamischen Linkers sofort abbricht, noch bevor Fehlerbehandlungscode überhaupt erreicht wird.

SynOP kapselt Betriebssystemaufrufe in `OsPal` unter `synop_hal::pal` und verschiebt Treibersuche sowie Symbolauflösung auf die Laufzeit (`dlopen`/`dlsym`). Gleichzeitig sichern vier Regeln Stabilität und Sicherheit zur Laufzeit:

1. **Eingeschränkte Suchpfade**: Standardmäßig sind nur Systembibliotheksverzeichnisse erlaubt, um `CWD`-Hijacking zu unterbinden.
2. **Single-Open-Probe**: Jede Datei wird nur einmal geöffnet; Pflichtsymbole und minimale `ABI`-Version werden direkt an diesem Handle geprüft, sodass kein `TOCTOU` entsteht.
3. **Feste Freigabereihenfolge**: Die Eigentumsstruktur stellt sicher, dass `dlclose` erst aufgerufen wird, nachdem alle GPU-Kontexte und Werkzeuge vollständig freigegeben wurden.
4. **Schutz vor `fork()` und Pfad-Traversal**: Prozess-Stempel (`ForkEpochStamp`) und Pfadnormalisierung (`PathNormalizer`) weisen geklonte Kind-Handles sowie `ZIP-slip` ab.

---

## 3. Kernarchitektur

:::cards
@card [OS-Schicht] `OsPal` (`backend.rs`)
Kapselt POSIX-Aufrufe (`dlopen`/`dlsym`/`dlclose`/`dlerror`) ohne externe Crates. Im übergeordneten Modul (`loader.rs`) gibt es keine betriebssystemspezifischen `#[cfg(target_os)]`-Zweige.

@card [Bibliotheks-Handle] `DynamicLib` · `RawSymbolPtr`
Besitzt das geöffnete Bibliotheks-Handle per `RAII` und liefert Funktionsadressen als Symbol-Pointer, die nicht zwischen Threads verschoben werden dürfen. Bei der Umwandlung in Funktionszeiger werden Größe und Alignment zur Kompilierzeit geprüft.

@card [Probe] `DriverProbeSpec` · `SymbolResolver`
Öffnet jeden Kandidatennamen genau einmal und prüft Pflichtsymbolliste sowie minimale `ABI`-Version. Das Ergebnis ist explizit eines von drei Varianten: `Found`, `NotInstalled` (sicherer CPU-Fallback) oder `IncompatibleAbi`.

@card [Pfad-Firewall] `PathNormalizer` (`0 B`)
Blockiert Elternverzeichnis-Sprünge (`..`), Backslashes (`\`), Laufwerksdoppelpunkte (`:`), Steuerzeichen, Pfade über `4096 B`, Symlink-Ausbrüche sowie reservierte Windows-Namen (`CON`–`LPT9`).
:::

```mermaid
flowchart TD
    subgraph UPPER["Übergeordnete Schicht (ohne OS-Bedingungszweige)"]
        SPEC["DriverProbeSpec::probe()<br/>Kandidaten · Pflichtsymbole · min. ABI-Version"]:::copper
        PATH["Archiv- / Plugin-Loader<br/>PathNormalizer::join_confined()"]:::copper
    end

    subgraph PAL_MOD["synop_hal::pal (OS-Abstraktion · Sicherheitsgrenze)"]
        POL["LibrarySearchPolicy<br/>Schutz vor CWD-Hijacking"]:::teal
        LIB["DynamicLib + SymbolResolver<br/>Single-Open-Handle · RAII-Lebensdauer"]:::teal
        FORK["ForkEpochStamp<br/>Erkennung von Eltern-/Kind-PID-Abweichung"]:::teal
        OS["OsPal (backend.rs)<br/>dlopen / dlsym / dlclose"]:::teal
    end

    subgraph OUT["Explizite Laufzeitergebnisse"]
        FOUND["Found<br/>Arc&lt;DynamicLib&gt; + Pfad + ABI-Version"]
        NONE["NotInstalled<br/>CPU-Fallback ohne Absturz"]
        BAD["IncompatibleAbi<br/>Fehlendes Symbol oder zu niedrige ABI-Version"]
    end

    SPEC --> POL --> LIB --> OS
    PATH --> OS
    LIB --> FORK
    OS --> FOUND & NONE & BAD
```

---

## 4. Unterschied zu herkömmlichen Ansätzen

:::compare
@col bad Direktes Linken von Hersteller-SDKs zur Build-Zeit
- Alle Entwicklungsumgebungen und CI-Runner benötigen installierte CUDA- oder ROCm-SDKs.
- Für CPU-only, verschiedene CUDA-Versionen und ROCm müssen getrennte Binaries oder Pakete gebaut werden.
- Auf Rechnern ohne Treiber bricht der Prozess ab, bevor Fehlerbehandlungscode ausgeführt wird.
- Ein zu frühes `dlclose` kann aktiven GPU-Code entladen und zum Absturz führen.

@col good SynOP Laufzeit-`dlopen` / `dlsym` (`synop_hal::pal`)
- Kompiliert als ein einziges Binary ganz ohne Hersteller-SDKs.
- Öffnet jeden Kandidaten genau einmal und liefert typsicher `Found`, `NotInstalled` oder `IncompatibleAbi`.
- `LibrarySearchPolicy` blockiert standardmäßig Hijacking über das aktuelle Arbeitsverzeichnis (`CWD`).
- Das letzte Feld der vtable-Structs (`_lib: Arc<DynamicLib>`) garantiert, dass der GPU-Kontext vor `dlclose` freigegeben wird.
:::

---

## 5. `fork()`-Erkennung und Blockade von Pfad-Traversal

Bei `multiprocessing` mit `fork()` in Python erbt der Kindprozess die vom Elternprozess geöffneten GPU-Treiber-Handles unverändert. SynOP speichert beim Anlegen eines Handles `(pid, epoch)` in `ForkEpochStamp` und gleicht diesen Wert vor der Nutzung per `verify_current()` mit der aktuellen Prozess-ID ab. Stimmen die Werte nicht überein, wird die Verwendung des veralteten GPU-Handles sofort verweigert.

Beim Öffnen von Sidecar-Plugins oder Modellarchiven prüft `PathNormalizer` außerdem zunächst die Zeichenkettenregeln (`validate_archive_entry`) und verhindert anschließend Symlink-Ausbrüche im realen Dateisystem (`join_confined`).

```mermaid
sequenceDiagram
    autonumber
    participant Parent as Elternprozess (PID 100)
    participant Pal as OsPal / DynamicLib
    participant Child as Geforktes Kind (PID 101)
    participant Guard as PathNormalizer (0 B)

    Parent->>Pal: DynamicLib::open_arc("libcuda.so.1", SystemOnly)
    Pal-->>Parent: Arc&lt;DynamicLib&gt; + ForkEpochStamp(pid=100, epoch=100)
    Parent->>Child: multiprocessing fork()
    Child->>Pal: stamp.verify_current()
    Pal-->>Child: Err((100, 101)) — veraltetes GPU-Handle blockiert
    Note over Child,Guard: Direkt vor dem Laden externer Plugins / Archive:
    Child->>Guard: join_confined(base_dir, "../../evil.so")
    Guard-->>Child: Err(LoaderError::PathTraversal)
```

:::steps
#### 1. Suchrichtlinie und Zeichenkettenprüfung vor dem Öffnen
`DynamicLib::open` weist Pfade mit eingebetteten NUL-Bytes (`\0`) ab (`LoaderError::InteriorNul`). Unter der Richtlinie `ExplicitAbsPathOnly` werden relative Pfade mit `LoaderError::PolicyViolation` blockiert.

#### 2. Symbol- und ABI-Prüfung am selben Handle
`DriverProbeSpec::probe()` prüft alle `required_symbol`-Einträge und `abi_probe_fn` direkt am über `DynamicLib::open_arc` geöffneten Handle. Ohne erneute Pfadauflösung oder zweites Öffnen entfällt jedes `TOCTOU`-Risiko.

#### 3. Feldanordnung für garantierte Drop-Reihenfolge
Rust gibt Struct-Felder in Deklarationsreihenfolge (von vorn nach hinten) frei (RFC 1857). Da alle `*ApiVTable`-Typen `_lib: Arc<DynamicLib>` als letztes Feld führen, wird `dlclose` erst aufgerufen, nachdem alle nachgelagerten GPU-Handles freigegeben wurden.

#### 4. Zweistufige Prüfung für Archiveinträge und reale Pfade
Zuerst filtert `validate_archive_entry` leere Strings, Längen über `4096 B`, Steuerbytes (`< 0x20`), `\`, `:`, führende `/`, `.`, `..`, abschließende `.`/Leerzeichen sowie reservierte Windows-Namen (`CON`–`LPT9`) aus; danach blockiert `join_confined` Symlink- und Reparse-Point-Ausbrüche.
:::

---

## 6. Aktuelle Einschränkungen und Hinweise

- **Empfohlene Startmethode für Python-Multiprocessing**: Obwohl `ForkEpochStamp` die Nutzung beschädigter Handles nach `fork()` verhindert, sollte für den Multi-Worker-GPU-Betrieb sicherheitshalber die Startmethode `spawn` verwendet werden.
- **Offline-Prüfumgebungen**: Auf Rechnern ohne GPU-Treiber oder mit leerem `CUDA_VISIBLE_DEVICES=` greift `NotInstalled` / CPU-Fallback. Das tatsächliche Laden von CUDA-/ROCm-Treibern kann daher nur auf Knoten mit entsprechender Hardware verifiziert werden.

---

:::details Implementierungsspezifikation (`LibrarySearchPolicy` · `PalError` · `LoaderError`)
| Typ / Variante | Größe / Regel | Aufgabe |
| :--- | :--- | :--- |
| `LibrarySearchPolicy::SystemOnly` | `u8` (`0`) | Lädt nur aus OS-Systembibliotheksverzeichnissen und verhindert `CWD`-Hijacking. |
| `LibrarySearchPolicy::SystemAndBundled` | `u8` (`1`) | Erlaubt Systempfade sowie mitgelieferte Sidecar-Verzeichnisse. |
| `LibrarySearchPolicy::ExplicitAbsPathOnly` | `u8` (`2`) | Erlaubt nur absolute Pfade, die `validate_explicit_library_path` passieren. |
| `RawSymbolPtr` | `#[repr(transparent)] NonNull<c_void>` | `!Send + !Sync`-Symbolzeiger; `transmute_fn` prüft Größe und Alignment zur Kompilierzeit. |
| `ForkEpochStamp` | `pid: u32` + `epoch: u64` | Meldet `fork()`, sobald `cur.pid != self.pid` oder `cur.epoch != self.epoch` gilt. |
| `PathNormalizer` | `0 B` ZST | Blockiert `ZIP-slip`, Pfad-Traversal, Symlink-Ausbrüche, Steuerbytes und `CON`–`LPT9`. |
| `PalError` | `24 B` (`Copy`) | `NotFound`, `SymbolNotFound`, `PermissionDenied`, `InvalidArgument`, `OsRaw`. |
| `LoaderError` | `Display + Error + Send + Sync` | `LibraryNotFound`, `LoadFailed`, `SymbolNotFound`, `IncompatibleAbi`, `PolicyViolation`, `PathTraversal`, `SymlinkEscape`, `InteriorNul`, `InvalidUtf8Path`. |
:::
