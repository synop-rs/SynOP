# Zero-Pickle-Checkpoints: Safetensors v1 und GGUF v3

:::tldr
- **Gelöstes Problem** | PyTorch-Checkpoints im `.pt`/`.bin`-Format enthalten Bytecode der virtuellen Python-`pickle`-Maschine, sodass bereits das Laden von Modellgewichten zur Ausführung beliebigen Codes (RCE) führen kann. Zudem lässt das vollständige Kopieren Dutzender GB an Gewichten in den Heap-Speicher Ladezeiten und RAM-Bedarf explodieren.
- **Integriertes Design** | `synop-io` implementiert Parser und Writer für **Safetensors v1** und **GGUF v3** in reinem Rust ganz ohne externe Abhängigkeiten oder Skript-Interpreter. Dateien werden schreibgeschützt per POSIX-`mmap` (`PROT_READ | MAP_PRIVATE`) eingebunden und anschließend strikt auf Header-Grenzen, Ausrichtung und Offsets geprüft.
- **Laufzeit- & Sprachunterstützung** | 0 ausführbare Deserialisierungs-Opcodes, Zero-Copy-`&[u8]`-Slices (`GgufFile::tensor_bytes`), klare Trennung zwischen Formatvalidierung und Laufzeit-Numeriksicherheit (`DeviceNumericStatus`) sowie gleichwertige Unterstützung in **6 Entwicklersprachen: Rust, Python, TypeScript, C99/C++20, C#/Unity und Java 23**.
:::

---

## 1. Zentrale Begriffe vorab

- **`pickle`-Deserialisierungsangriff (Arbitrary Code Execution)**: Python-`pickle` ist kein reines Datenformat, sondern eine stapelbasierte virtuelle Maschine. Liest `torch.load()` eine nicht vertrauenswürdige `.pt`/`.bin`-Datei, können Befehle wie `REDUCE` oder `GLOBAL` noch vor dem Aufbau des Modells beliebigen Code (z. B. Shell-Aufrufe) ausführen.
- **Memory Mapping (`mmap`)**: Anstatt eine Datei mit `read()` komplett in den Heap zu kopieren, wird sie in den virtuellen Adressraum des Prozesses eingebunden und bedarfsgerecht seitenweise gelesen. Mit `PROT_READ | MAP_PRIVATE` bleiben Originaldatei und Prozess voneinander isoliert, während der OS-Page-Cache direkt geteilt wird.
- **Zero-Copy-Slice (`&[u8]`)**: Gibt nach Prüfung von Offset und Länge eine direkte Byte-Ansicht auf den gemappten Bereich zurück. Dadurch entfallen unnötige temporäre Pufferkopien beim Laden mehrerer GB an Gewichten.
- **Speicherausrichtung (`Alignment`, z. B. 32 Bytes)**: Legt fest, dass der Start-Offset von Tensordaten auf einem Vielfachen einer festen Byte-Größe liegt (bei GGUF standardmäßig `32` Bytes), damit SIMD (`AVX2`/`NEON`) und GPU-DMA effizient zugreifen können.
- **Quantisierungs-Superblock**: Feste Binärlayouts wie `Q4_K`, `Q5_K`, `Q6_K` und `IQ2_XXS` in GGUF, die jeweils `256` Elemente gemeinsam mit Skalen und Nullpunkten komprimiert speichern.

---

## 2. Auftretende Probleme und Lösungsansatz von SynOP

Gewichts-Loader scheitern in der Praxis vor allem an 3 Stellen:

1. **Sicherheitsrisiko durch Community-Checkpoints**: Von Plattformen wie Hugging Face heruntergeladene `.pt`/`.bin`-Dateien können schädliche `pickle`-Payloads verbergen. Umgehungsoptionen wie `weights_only=True` brechen bei älteren Versionen oder benutzerdefinierten Klassen leicht weg.
2. **Speicherbeschädigung durch manipulierte oder defekte Binär-Header**: Abgeschnittene Dateien, `u64`-Längenüberläufe, invertierte Offsets (`start > end`), ungültiges UTF-8 oder Slices, die nicht zum Byte-Vielfachen ihres `dtype` passen (z. B. 5 Bytes für `F32`), verursachen Abstürze oder Fehlinterpretationen.
3. **Vermischung von Formatladung und numerischer Validierung**: Überschreibt ein Parser `NaN`/`Inf` stillschweigend mit `0`, werden Fehler im Ausgangsmodell oder Quantisierungsschäden verschleiert und unauffindbar.

SynOP löst dies über die deklarative Parsing-Schicht in `synop-io`:
- **Kein Code-Ausführungspfad**: Nativ werden nur Safetensors v1 und GGUF v3 unterstützt, die ausschließlich Header (Name, Form, `dtype`, Offset) und rohe Zahlenbytes enthalten.
- **Strikte Grenzprüfung ohne Abhängigkeiten**: Ein eigener rekursiver Abstiegsparser `JsonCursor` (`safetensors.rs`) und der Binärleser (`gguf.rs`) verzichten komplett auf externe JSON-Crates, prüfen jede Länge, jeden Offset, jede Ausrichtung und jedes Tag und liefern bei Verletzung sofort `IoError::InvalidFormat`.
- **Saubere Verantwortungstrennung**: `synop-io` bewahrt Rohbits und garantiert Formatintegrität; explizite `is_finite()`-Prüfungen übernimmt die Konvertierungspipeline in `synop-translate`, und die Laufzeitüberwachung auf `NaN`/`Inf` erfolgt über das 4-Byte-Latch `DeviceNumericStatus` in `synop-compute`.

---

## 3. Kernarchitektur

:::cards
- **`MmapFile` (`synop-io/src/mmap.rs`)** | Schreibgeschütztes POSIX-`mmap(PROT_READ, MAP_PRIVATE)` ohne externe Crates (Datei-Lese-Fallback auf Nicht-Unix-Systemen). Macht mehrgigabytegroße Checkpoints ohne Heap-Kopie zugänglich
- **Safetensors v1 (`safetensors.rs`)** | Parsing und Schreiben von 8B LE `header_len` + UTF-8-JSON (`JsonCursor`) + Roh-Payload (`serialize_safetensors_with_metadata`, `load_safetensors`). Prüft Byte-Ausrichtung (`F32` `% 4`, `BF16`/`F16` `% 2`)
- **GGUF v3 (`gguf.rs`)** | Parsing (`GgufFile`) und Erstellung (`GgufWriter`) mit `b"GGUF"`-Magic, Version `2`/`3`, KV-Metadaten-Tags (`0`–`12`), `general.alignment` (Standard `32B`) und quantisierten Tensoren (`Q4_0`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ2_XXS`)
- **Kopplung an die numerische Sicherheitsgrenze** | `synop-io` erhält Rohbits → `synop-translate` prüft `is_finite()` bei der Konvertierung → `DeviceNumericStatus` (4B `AtomicU32`) verriegelt `NaN`/`Inf` zur Laufzeit
:::

```mermaid
flowchart TD
    ST["Safetensors v1 (.safetensors): 8B Länge + JSON + Payload"]:::copper
    GG["GGUF v3 (.gguf): GGUF-Magic + KV + Tensortabelle + 32B-Ausrichtung"]:::copper
    MM["MmapFile::open() (PROT_READ | MAP_PRIVATE)"]:::teal
    SC["deserialize_safetensors(): JsonCursor + Grenz- & Ausrichtungsprüfung"]:::teal
    GC["GgufFile::parse(): Magic/Version + general.alignment(32B)"]:::teal
    DT["DenseTensor-Upload (Zero-Copy-Slice-Ansicht)"]:::copper
    TR["synop-translate: is_finite()-Prüfung von Konfiguration & Gewichten"]:::slate
    LAT["DeviceNumericStatus (4B): Laufzeit-NaN/Inf-Latch"]:::slate

    ST --> MM
    GG --> MM
    MM --> SC
    MM --> GC
    SC --> DT
    GC --> DT
    DT --> TR
    DT --> LAT
```

---

## 4. Unterschied zu herkömmlichen Ansätzen

:::compare
- **Python-`pickle` / `torch.load`** | Integriert eine Bytecode-VM (`REDUCE`, `GLOBAL`), die beim Laden beliebigen Code ausführen kann. Erfordert eine Python-Laufzeit sowie undurchsichtige Objektrekonstruktion und birgt beim Laden fremder Checkpoints hohe Sicherheitsrisiken.
- **Reines Rust `synop-io` (Safetensors v1 · GGUF v3)** | Enthält 0 ausführbare Opcodes und 0 externe Crate-Abhängigkeiten. Auf einem schreibgeschützten `MmapFile` werden abgeschnittene Dateien, UTF-8-Fehler, Überläufe, invertierte Offsets und unausgerichtete Slices sofort mit `IoError::InvalidFormat` abgewiesen.
:::

---

## 5. Ausführungsablauf und Zuordnung auf 6 Entwicklersprachen

:::steps
1. **Schreibgeschützt einbinden**: `load_safetensors()` oder `MmapFile::open()` öffnet die Datei und bindet sie mit `PROT_READ | MAP_PRIVATE` in den OS-Page-Cache ein.
2. **Safetensors-v1-Header prüfen**: Es wird verifiziert, dass die Datei mindestens `8` Bytes umfasst, `8 + header_len <= bytes.len()` gilt und der Header gültiges UTF-8-JSON darstellt. Anschließend werden `dtype`, `shape`, `data_offsets` (`off.len() == 2`, `off[0] <= off[1]`, `end <= payload.len()`) und die Byte-Ausrichtung je Tensor geprüft.
3. **GGUF-v3-Header und Ausrichtung prüfen**: Magic `b"GGUF"`, Version (`2` oder `3`), Metadaten-Tags (`0`–`12`), `numel` per `saturating_mul` sowie der auf `general.alignment` (Standard `32B`) aufgerundete Daten-Offset (`data_section_offset <= raw.len()`) werden validiert; `tensor_bytes()` liefert den Zero-Copy-Slice.
4. **Quantisierung/Präzision zuordnen und weiterreichen**: `ggml_type_to_storage_format()` unterscheidet `Dense` (`F32`/`F16`/`BF16`) und Quantisierungsblöcke (`Q4_0`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ2_XXS`), lädt auf das Gerät und führt die Finitheitsprüfung in Konvertierungs- und Laufzeitschicht fort.
5. **Gleichwertiger Aufruf aus 6 Entwicklersprachen**: Checkpoint-Parsing, Serialisierung und `ParallelDataLoader` stehen über die C99-ABI (`synop_c_io.h`) in **Rust, Python (`synop.io`), TypeScript (`synop-node`), C99/C++20 (`synop/io.hpp`), C#/Unity (`SynOP.Io`) und Java 23 (`rs.synop.io`)** identisch bereit.
:::

---

## 6. Aktuelle Einschränkungen und Hinweise

- **Unterstützter Formatumfang**: Die Zero-Pickle-Parser in `synop-io` konzentrieren sich auf die offiziellen Formate Safetensors v1 und GGUF v2/v3. Ältere PyTorch-`.pt`/`.bin`-Dateien (pickle) werden nicht direkt gelesen, sondern grundsätzlich erst in der `synop-translate`-Pipeline in sicheres Safetensors konvertiert.
- **Fallback auf Nicht-Unix-Systemen**: Unter Unix wird natives `PROT_READ | MAP_PRIVATE`-`mmap` verwendet; Nicht-Unix-Ziele fallen auf Standard-Dateipuffer zurück und beanspruchen beim Laden großer Checkpoints entsprechend Heap-Speicher.
- **Behandlung von rohem `F16`**: In Safetensors v1 nutzen `F32` und `BF16` native Upload-Pfade, während `F16` je nach Plattform über den Decode-Pfad `F16::from_bits().to_f32()` laufen kann.

---

:::details Implementierungsspezifikation (Binärspezifikation für Safetensors v1 und GGUF v3)

| Format | Feld / Typ | Konstante / Prüfregel | SynOP-Verarbeitung |
| :--- | :--- | :--- | :--- |
| Safetensors v1 | Header-Präfix | `8B` LE `u64` | Sofortige Ablehnung bei `< 8B` oder `8 + header_len > bytes.len()` |
| Safetensors v1 | Header-Inhalt | UTF-8-JSON-Objekt | Abhängigkeitsfreies Parsing via `JsonCursor` (`"__metadata__"` übersprungen) |
| Safetensors v1 | Tensor-Eintrag | `dtype`, `shape`, `data_offsets` | `off.len() == 2`, `off[0] <= off[1]`, `end <= payload.len()` |
| Safetensors v1 | `F32` / `BF16` / `F16` | Länge `% 4 == 0` / `% 2 == 0` | `IoError::InvalidFormat` bei fehlender Ausrichtung |
| GGUF v3 | Magic / Version | `b"GGUF"`, Version `2` oder `3` | `IoError::InvalidFormat` bei Abweichung |
| GGUF v3 | Ausrichtung | `general.alignment` (Standard `32B`) | `data_section_offset = r.pos.div_ceil(alignment) * alignment` |
| GGUF v3 | `GGML_TYPE_F32` / `F16` / `BF16` | Tags `0`, `1`, `30` | Abbildung auf `StorageFormat::Dense` |
| GGUF v3 | `GGML_TYPE_Q4_0` / `Q8_0` | Tags `2`, `8` (`32` Elemente/Block) | `18B` (`Q4_0`) bzw. `34B` (`Q8_0`) pro Block |
| GGUF v3 | `GGML_TYPE_Q4_K` / `Q5_K` / `Q6_K` | Tags `12`, `13`, `14` (`256` Elemente/Block) | `144B` / `176B` / `210B` pro Superblock |
| GGUF v3 | `GGML_TYPE_IQ2_XXS` | Tag `16` (`256` Elemente/Block) | `66B` pro Superblock, `QuantScheme::GgufIq2Xxs` |
:::
