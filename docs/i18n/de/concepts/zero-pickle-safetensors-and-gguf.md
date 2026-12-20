# Zero-Pickle-Checkpoints: Safetensors v1 und GGUF v3

:::tldr
- **Ziel** | Verstehen, warum Pythons `pickle`/`torch.load` beim Laden beliebigen Code ausführt und wie `synop-io` Safetensors-v1- und GGUF-v3-Header in reinem Rust mit strengen Grenz- und Ausrichtungsprüfungen parst.
- **Pipeline** | `MmapFile::open` (`MAP_PRIVATE | PROT_READ`) -> Prüfung von Header-Länge / Magic / Version -> Grenz- &amp; Ausrichtungsvalidierung -> Zero-Copy-Slice oder `DenseTensor`-Upload
- **Garantie** | Null externe Abhängigkeiten in `synop-io`, null ausführbare Deserialisierungs-Opcodes, schreibgeschütztes `mmap`-Parsing und explizite Trennung von Formatgrenzprüfungen und numerischen Endlichkeitsprüfungen.
:::

---

## 1. Warum `pickle` und `torch.load` ein Sicherheitsrisiko sind

Herkömmliche PyTorch-`.pt`/`.bin`-Checkpoints serialisieren Python-Objekte über die virtuelle `pickle`-Maschine. Das Laden einer nicht vertrauenswürdigen Datei führt über Opcodes wie `REDUCE` und `GLOBAL` beliebigen Python-Bytecode aus, noch bevor ein einziger Gewichtstensor das Modell erreicht.

Sichere Formate trennen statische Metadaten von rohen numerischen Bytes. `synop-io` implementiert sowohl das offizielle **Safetensors v1** als auch **GGUF v3** direkt in reinem Rust — ohne externe Crates und ohne Skript-Interpreter.

:::cards
@card [MMAP] `MmapFile` (`synop-io/src/mmap.rs`)
Öffnet Checkpoint-Dateien schreibgeschützt per POSIX-`mmap(PROT_READ, MAP_PRIVATE)` ohne externe Crates. Stellt ein unveränderliches `&[u8]`-Slice direkt aus dem OS-Page-Cache bereit, ohne Gigabyte an Gewichten auf den Heap zu kopieren.

@card [SAFETENSORS] `safetensors.rs` (v1)
Liest ein 8-Byte-Little-Endian-`header_len`, prüft UTF-8 sowie Grenzen und parst den JSON-Header mit einem minimalen Recursive-Descent-`JsonCursor`. Kontrolliert Offset-Reihenfolge und Teilbarkeit der Dtype-Bytegrößen (`% 4` für `F32`, `% 2` für `BF16`/`F16`).

@card [GGUF] `gguf.rs` (v3)
Parst die `llama.cpp`-GGUF-Magic (`b"GGUF"`), Versionen `2`–`3`, typisierte KV-Metadaten, Tensordeskriptoren und `general.alignment` (Standard `GGUF_DEFAULT_ALIGNMENT = 32`). Liefert Zero-Copy-`&[u8]`-Views über `GgufFile::tensor_bytes()`.

@card [NUMERIK] Endlichkeitsgrenze
`synop-io` prüft strikt binäre Formatgrenzen, UTF-8 und Ausrichtung und erhält die rohen Tensorbits. Explizite `is_finite()`-Prüfungen laufen in den Konfigurations-/Gewichtsprüfungen von `synop-translate`, während Laufzeit-`NaN`/`Inf`-Erkennung im `DeviceNumericStatus`-Latch (`synop-compute`) greift.
:::

```mermaid
flowchart TD
    subgraph FILE["Checkpoint-Datei auf dem Datenträger"]
        ST["Safetensors v1 (.safetensors)<br/>8B u64 LE len + UTF-8 JSON + rohe Nutzdaten"]:::copper
        GG["GGUF v3 (.gguf)<br/>'GGUF' + Ver. + KVs + Tensortabelle + ausgerichteter Blob"]:::copper
    end

    subgraph IO["synop-io Pure-Rust-Parser (0 externe Deps)"]
        MM["MmapFile::open()<br/>PROT_READ | MAP_PRIVATE"]:::teal
        SC["deserialize_safetensors()<br/>JsonCursor + Grenzen + % 4 / % 2 Prüfungen"]:::teal
        GC["GgufFile::parse()<br/>Magic/Ver. + general.alignment (32B) + Grenzen"]:::teal
    end

    subgraph VER["Nachgelagerte Ausführung &amp; numerische Sicherheit"]
        DT["DenseTensor-Upload<br/>(F32 / BF16 / F16 -&gt; F32)"]
        TR["synop-translate-Prüfung<br/>is_finite() auf Konfiguration &amp; Gewichten"]
        LAT["DeviceNumericStatus (4B AtomicU32)<br/>Laufzeit-NaN / +Inf / -Inf Latch"]
    end

    ST --> MM
    GG --> MM
    MM --> SC --> DT
    MM --> GC -->|"tensor_bytes() Zero-Copy-Slice"| DT
    DT --> TR
    DT --> LAT
```

---

## 2. Vergleich der Formatsicherheit

Ein Checkpoint-Loader sollte jedes Byte auf dem Datenträger als nicht vertrauenswürdig betrachten. Fehlerhafte Offsets oder unbekannte Tags abzuweisen, schlägt die Ausführung versteckter Konstruktorfunktionen jederzeit.

:::compare
@col bad Python `pickle` / `torch.load`
- Bettet eine stackbasierte Bytecode-VM (`REDUCE`, `GLOBAL`) ein, die beim Laden beliebigen Code ausführt.
- Benötigt Python-Runtime und Objektrekonstruktion, bevor Tensorbytes inspiziert werden können.
- Fördert Vollkopien auf dem Heap und undurchsichtige verschachtelte Objektgraphen.
- Ohne externes Sandboxing unsicher für Community-Checkpoints.

@col good Reines Rust Safetensors v1 &amp; GGUF v3 (`synop-io`)
- Deklarative binäre Header enthalten nur Namen, Shapes, Dtypes und Byte-Offsets — null Codeausführung.
- Weist abgeschnittene Dateien, ungültiges UTF-8, `u64`-Parse-Überläufe, umgekehrte oder zu große Offsets und falsch ausgerichtete Dtype-Slices ab.
- Mappt Dateien schreibgeschützt über `MmapFile` (`MAP_PRIVATE | PROT_READ`) ohne externe Crate-Abhängigkeiten.
- Erzwingt `general.alignment` (`32` Bytes Standard) und grenzgeprüfte `raw.get(start..end)`-Lesezugriffe in `GgufFile`.
:::

---

## 3. Exakte Validierungsregeln in `synop-io`

Beide Parser brechen frühzeitig mit `IoError::InvalidFormat` ab, bevor ein Tensor-Handle zurückgegeben wird.

:::steps
#### 1. Datei schreibgeschützt ohne Heap-Duplizierung mappen
`load_safetensors()` öffnet den Checkpoint über `MmapFile::open()` und mappt Seiten unter Unix mit `PROT_READ | MAP_PRIVATE` (mit Fallback-Lesepfad auf Nicht-Unix-Zielen).

#### 2. Safetensors-v1-Header, JSON-Schema und Byte-Teilbarkeit prüfen
`deserialize_safetensors()` weist Dateien unter `8` Bytes ab, prüft `8 + header_len <= bytes.len()`, validiert UTF-8 und parst Einträge mit `JsonCursor` (überspringt `"__metadata__"`). Jeder Tensor muss `dtype`, `shape` und `data_offsets` mit `off.len() == 2`, `off[0] <= off[1]` und `end <= payload.len()` liefern.

#### 3. GGUF-v3-Magic, Version, Metadaten-Tags und Ausrichtung prüfen
`GgufFile::parse()` prüft die 4-Byte-Magic `b"GGUF"` und beschränkt Versionen auf `2` oder `3`. Es validiert jedes Metadaten-Wert-Tag (`0`–`12`), berechnet `numel` per `saturating_mul`, rundet `data_section_offset` auf `general.alignment` (Standard `32`) auf und bestätigt `data_section_offset <= raw.len()`.

#### 4. Numerische Endlichkeitsprüfungen auf der richtigen Schicht anwenden
`synop-io` schreibt `NaN`- oder `Inf`-Bytes innerhalb roher Gewichtsblobs nicht stillschweigend um. Konfigurations- und Übersetzungspipelines führen explizite `is_finite()`-Prüfungen in `synop-translate` aus, während die laufende Ausführung Anomalien über das 4-Byte-Latch `DeviceNumericStatus` in `synop-compute` überwacht.
:::

---

## 4. Binäres Layout und unterstützte Dtype-Matrix

:::details Spezifikationen von Safetensors v1 &amp; GGUF v3 (`safetensors.rs` &amp; `gguf.rs`)
| Format | Feld / Typ | Konstante / Regel | Verarbeitung in SynOP |
| :--- | :--- | :--- | :--- |
| Safetensors v1 | Header-Präfix | `8` Bytes LE `u64` | Weist `< 8` Bytes oder `8 + header_len > bytes.len()` ab. |
| Safetensors v1 | Header-Rumpf | UTF-8-JSON-Objekt | Geparst durch abhängigkeitsfreies `JsonCursor`; überspringt `"__metadata__"`. |
| Safetensors v1 | Tensor-Eintrag | `dtype`, `shape`, `data_offsets` | Prüft `off.len() == 2`, `off[0] <= off[1]`, `end <= payload.len()`. |
| Safetensors v1 | `F32` / `BF16` / `F16` | Byte-Länge `% 4 == 0` / `% 2 == 0` | Lädt `F32` &amp; `BF16` nativ hoch; decodiert `F16` per `F16::from_bits().to_f32()` zu `F32`. |
| GGUF v3 | Magic / Version | `b"GGUF"`, Version `2` oder `3` | Bricht bei Abweichung sofort mit `IoError::InvalidFormat` ab. |
| GGUF v3 | Ausrichtung | `general.alignment` (Standard `32`B) | `data_section_offset = r.pos.div_ceil(alignment) * alignment`. |
| GGUF v3 | `GGML_TYPE_F32` / `F16` / `BF16` | Tags `0`, `1`, `30` | Abgebildet auf `StorageFormat::Dense` (`F32`, `F16`, `BF16`). |
| GGUF v3 | `GGML_TYPE_Q4_0` / `Q8_0` | Tags `2`, `8` (`32` Elem./Block) | `18` Bytes/Block (`Q4_0`), `34` Bytes/Block (`Q8_0`). |
| GGUF v3 | `GGML_TYPE_Q4_K` / `Q5_K` / `Q6_K` | Tags `12`, `13`, `14` (`256` Elem./Block) | `144` / `176` / `210` Bytes pro Superblock. |
| GGUF v3 | `GGML_TYPE_IQ2_XXS` | Tag `16` (`256` Elem./Block) | `66` Bytes pro Superblock; abgebildet auf `QuantScheme::GgufIq2Xxs`. |
:::
