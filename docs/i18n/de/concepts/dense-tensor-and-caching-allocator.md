# `DenseTensor` und Caching-Allokator (`CachingAllocator`)

:::tldr
- **Gelöstes Problem** | Treibersynchronisierungs- und Page-Fault-Overhead durch wiederholte `malloc`/`cuMemAlloc`-Aufrufe je Schritt sowie unnötige Speicherkopien bei Formänderungen von Tensoren.
- **Ablaufpfad** | `DenseTensor::allocate` -> Zweierpotenz-Bucket abfragen -> `PooledBuffer` (`RAII`-Rückgabe) -> Zero-Copy-View auf Basis von `Arc` bei `reshape`
- **Laufzeitkosten** | Mindestgröße und Alignment der Buckets `256 B`, Obergrenze `256` gecachte Puffer je Bucket; `reshape`/`clone` erfordern `0` Allokationen und `0` Byte-Kopien.
:::

---

## 1. Wichtige Grundbegriffe vorab

Zunächst fassen wir die zentralen Speicher- und Tensorbegriffe in diesem Dokument zusammen.

- **Speicherallokator (Allocator)**: Die Schicht, die bei Bedarf Speicher beim Betriebssystem (`malloc`/`mmap`) oder GPU-Treiber (`cuMemAlloc`) anfordert und danach wieder freigibt. Wiederholte direkte GPU-Allokationen und -Freigaben serialisieren den Befehlsstrom und senken den Durchsatz massiv.
- **Bucket-Pooling**: Statt exakt die angeforderte Bytezahl beim Treiber zu reservieren, wird sie auf feste Größenklassen (in SynOP Zweierpotenzen ab `256 B`: `256`, `512`, `1024`, ...) aufgerundet und in Größenlisten zur Wiederverwendung gepuffert.
- **Speicherfragmentierung**: Obwohl insgesamt genügend freier Speicher vorhanden ist, ist er in viele kleine, unzusammenhängende Stücke zerteilt, sodass kein großer zusammenhängender Tensor mehr hineinpasst.
- **Page Fault und `TLB`**: Ein **Page Fault** entsteht, wenn das Betriebssystem beim ersten Schreibzugriff auf eine frisch allozierte virtuelle Adresse physischen Speicher zuordnet und dabei kurz pausiert. Der **`TLB` (Translation Lookaside Buffer)** ist ein CPU-Cache für Übersetzungen von virtuellen in physische Adressen; ständiges Neuanlegen und Freigeben von Puffern verschlechtert die `TLB`-Trefferrate.
- **Speicher-Alignment**: Die Regel, dass Puffer an Adressen beginnen, die durch z. B. `256` Byte teilbar sind. GPU-DMA sowie SIMD-/TensorCore-Kernel erreichen nur bei korrektem Alignment maximale Bandbreite.
- **Stride und Zero-Copy-View**: Ein **Stride** gibt an, wie viele Elemente im Speicher übersprungen werden müssen, um in einer Dimension eine Position weiterzugehen. Ein **Zero-Copy-View** kopiert keine Daten, sondern berechnet nur `shape` und `strides` neu und verweist auf denselben physischen Puffer.
- **`RAII` und Referenzzählung (`Arc`)**: Bei **`RAII`** wird eine Ressource beim Lebensende (`Drop`) automatisch zurückgegeben. **`Arc` (Atomic Reference Counted)** lässt mehrere Tensoren denselben physischen Puffer threadsicher teilen und gibt ihn erst frei, wenn der letzte Nutzer ihn loslässt.

---

## 2. Das Problem und der Lösungsansatz von SynOP

In jedem Trainings- oder Inferenzschritt entstehen und verschwinden dutzende temporäre Aktivierungstensoren. Wenn jeder einzelne direkt beim Betriebssystem oder GPU-Treiber alloziert und freigegeben wird, können Page Faults, `TLB`-Ersetzungen, Treibersynchronisierungen und Fragmentierung teurer sein als die eigentliche Kernel-Laufzeit.

SynOP trennt in `synop-compute` vier Schichten sauber voneinander: Gerätebesitz (`ComputeContext`), Speicher-Pooling (`CachingAllocator`), automatischen Recycling-Wrapper (`PooledBuffer`) und Tensor-Metadaten (`DenseTensor`).

1. **Keine Treiberaufrufe nach dem Warmup**: Freigegebene Puffer werden direkt aus den Zweierpotenz-Freelisten wiederverwendet.
2. **Speicherobergrenze und explizite Freigabe**: Pro Bucket werden höchstens `256` ungenutzte Puffer gehalten; bei Bedarf gibt `empty_cache()` sie wieder an den Treiber zurück.
3. **Keine Kopien bei Formänderungen**: Durch die Trennung von physischem Puffer (`Arc<PooledBuffer>`) und logischen Metadaten (`shape`, `strides`) benötigen `reshape()` und `clone()` keine Byte-Kopien.

---

## 3. Kernarchitektur

:::cards
@card [Kontext] `ComputeContext`
Besitzt Geräte-Handle, eigenen `ExecutionStream`, `CachingAllocator`, Cache für kompilierte Kernel sowie das `4 B`-Fehlerflag (`DeviceNumericStatus`). Herstellerspezifische Dienste liegen getrennt in einer `TypeId`-Map, sodass der Tensor-Core frei von SDK-Abhängigkeiten bleibt.

@card [Speicherpool] `CachingAllocator`
Verwaltet Zweierpotenz-Freelisten auf jedem `Arc<dyn HardwareDevice>`. Zählt `cache_hits`, `cache_misses`, `live_bytes` und `cached_bytes` über atomare Zähler.

@card [Recycling-Wrapper] `PooledBuffer`
Speichert den eigentlichen `DeviceBuffer` zusammen mit der angeforderten `logical_len` und der aufgerundeten `bucket_len`. Beim `Drop` landet der Puffer zurück im `bucket_len`-Bucket statt im Treiber-Free.

@card [Tensor] `DenseTensor`
Kombiniert Formdaten, festes `8`-dimensionales `strides: [i64; 8]`, Datentyp (`ScalarDType`) und Speicherformat (`StorageFormat`) mit `storage: Arc<PooledBuffer>`. Optional wird ein `quant_scales`-Puffer für Block-Quantisierungsformate wie `NVFP4`, `MXFP4`, `NF4` oder `AWQ` mitgeführt.
:::

```mermaid
flowchart TD
    subgraph API["Tensor- und Operator-Schicht (synop-compute)"]
        CTX["ComputeContext<br/>Stream · Kernel-Cache · Service-Map"]:::copper
        TENS["DenseTensor<br/>shape · strides[8] · Arc&lt;PooledBuffer&gt;"]:::copper
        VIEW["DenseTensor::reshape()<br/>Zero-Copy-View (geteilter Puffer)"]:::copper
    end

    subgraph POOL["Caching-Blockallokator (allocator.rs)"]
        BUCKET["Bucket-Größe<br/>nächste Zweierpotenz von max(bytes, 256)"]:::teal
        FREELIST["free_buckets Freelist<br/>Obergrenze 256 pro Bucket"]:::teal
        PB["PooledBuffer (RAII)<br/>logical_len / bucket_len · Rückgabe bei Drop"]:::teal
    end

    subgraph HAL["synop-hal Gerätegrenze"]
        DEV["Arc&lt;dyn HardwareDevice&gt;<br/>CPU · CUDA · ROCm · Metal · Vulkan · TPU"]
        STAT["DeviceNumericStatus<br/>4 B NaN / +Inf / -Inf Fehlerflag"]
    end

    CTX --> TENS
    TENS --> VIEW
    TENS --> BUCKET --> FREELIST
    FREELIST -->|"Hit (Wiederverwendung)"| PB
    FREELIST -->|"Miss (Neuallokation)"| DEV --> PB
    PB -->|"Recycling bei Drop"| FREELIST
    CTX --> STAT
```

---

## 4. Unterschied zu herkömmlichen Ansätzen

:::compare
@col bad Direkte `malloc`- / `cuMemAlloc`-Aufrufe je Schritt
- Jeder temporäre Aktivierungstensor löst wiederholt Page Faults oder GPU-Treibersynchronisierungen aus.
- Unregelmäßige Puffergrößen führen im Dauerbetrieb zu Speicherfragmentierung.
- Freigegebene Puffer gehen sofort an den Treiber zurück und werden im nächsten Schritt in gleicher Größe neu angefordert.
- Direkte Abhängigkeit von herstellerspezifischen Speicher-APIs erschwert die Portierung auf andere Backends.

@col good SynOP `CachingAllocator` + `PooledBuffer`
- Rundet Anforderungen auf `bytes.max(256).next_power_of_two()` auf und garantiert `align.max(256)`-Alignment.
- Entnimmt freie Blöcke in O(1) aus der Bucket-Map und erfasst Hits/Misses atomar.
- Begrenzt den Cache auf `256` Puffer pro Bucket und erlaubt explizite Freigabe via `empty_cache()`.
- Arbeitet identisch auf CPU, CUDA, ROCm, Metal, Vulkan und TPU hinter der gemeinsamen `DeviceBuffer`-Schnittstelle.
:::

---

## 5. Puffer-Lebenszyklus und Zero-Copy-View

Fordert `DenseTensor::allocate` eine Bytegröße an, berechnet `CachingAllocator` zunächst `bucket_size` und hält den Lock nur für das Entnehmen aus diesem Bucket. Ist der Bucket leer, wird einmalig Speicher beim Gerät angefordert; nach außen exponiert `PooledBuffer` jedoch nur die angeforderte Länge (`logical_len`).

```mermaid
sequenceDiagram
    autonumber
    participant Op as Kernel / Layer-Operation
    participant Tensor as DenseTensor
    participant Alloc as CachingAllocator
    participant Pool as free_buckets[bucket]
    participant Dev as HardwareDevice

    Op->>Tensor: DenseTensor::allocate(ctx, dims, dtype)
    Tensor->>Alloc: allocate(byte_len, 256)
    Alloc->>Pool: pop(bucket_size)
    alt Cache-Miss (Warmup)
        Pool-->>Alloc: None
        Alloc->>Dev: allocate(bucket, eff_align, device_local)
        Dev-->>Alloc: Box&lt;dyn DeviceBuffer&gt;
    else Cache-Hit (Normalbetrieb)
        Pool-->>Alloc: Some(Box&lt;dyn DeviceBuffer&gt;)
    end
    Alloc-->>Tensor: Arc&lt;PooledBuffer&gt; (live_bytes += bucket)
    Op->>Tensor: t.reshape(new_dims)
    Tensor-->>Op: Neuer DenseTensor mit geteiltem Arc (0 Allokationen · 0 Kopien)
    Note over Op,Pool: Beim Drop des letzten Arc&lt;PooledBuffer&gt;:
    Op->>Alloc: PooledBuffer::drop() -> recycle(bucket_len, buf)
    Alloc->>Pool: push, falls Anzahl < 256 (sonst Rückgabe an Treiber)
```

:::steps
#### 1. Überlaufprüfung für Dimensionen und Bytegröße
`TensorShapeSpec::from_concrete(dims)` weist ungültige Shapes ab, und geprüfte Multiplikationen verhindern Integer-Überläufe bei Elementanzahl (`numel`) und Bytegröße.

#### 2. Zweierpotenz-Bucket und `256 B`-Alignment berechnen
Jede Anforderung wird auf eine Zweierpotenz ab mindestens `256 B` aufgerundet; die Startadresse wird auf `align.max(256)` ausgerichtet.

#### 3. Speicher bei Zero-Copy-View und Klonen teilen
`reshape()` prüft, ob `numel` unverändert bleibt, berechnet nur neue zusammenhängende Strides und teilt per `Arc::clone(&self.storage)` sowie `quant_scales` ohne jede Allokation oder Kopie.

#### 4. Automatisches Recycling beim letzten Drop
Sobald der `Arc`-Referenzzähler auf `0` fällt, gibt `PooledBuffer::drop()` den Block zurück in den Bucket für `bucket_len`.
:::

---

## 6. Aktuelle Einschränkungen und Hinweise

- **Interne Fragmentierung**: Durch das Aufrunden auf Zweierpotenzen belegt z. B. eine Anforderung von `1.1 MB` einen `2 MB`-Bucket (Overhead unter Faktor 2).
- **Zeitpunkt der Speicherrückgabe**: Freigegebene Puffer verbleiben bis zum Limit von `256` Stück je Bucket im Pool. Muss GPU-Speicher sofort an andere Prozesse abgegeben werden, ist `empty_cache()` explizit aufzurufen.
- **Maximale Dimensionsanzahl**: Das feste `strides`-Array von `DenseTensor` hat die Länge `[i64; 8]` und unterstützt somit maximal `8`-dimensionale Tensoren.

---

:::details Implementierungsspezifikation (`CachingAllocator` · `PooledBuffer` · `ComputeContext` · `DenseTensor`)
| Symbol | Datei | Kernregel / Feld |
| :--- | :--- | :--- |
| `MIN_BUCKET_BYTES` | `allocator.rs` | Mindestgröße der Buckets und Alignment-Basis (`256` Byte). |
| `MAX_CACHED_PER_BUCKET` | `allocator.rs` | Obergrenze ungenutzter Puffer pro Größenklasse (`256` Stück). |
| `CachingAllocator::empty_cache()` | `allocator.rs` | Leert `free_buckets`, setzt `cached_bytes` auf `0` und gibt Speicher an den Treiber zurück. |
| `PooledBuffer` | `allocator.rs` | Exponiert `logical_len` nach außen und recycelt beim `Drop` anhand von `bucket_len`. |
| `ComputeContext::init_services` | `tensor.rs` | Unveränderliche `TypeId`-`HashMap` für lock-freies Nachschlagen von Hersteller-/OOT-Diensten. |
| `ComputeContext::kernel_cache` | `tensor.rs` | `RwLock<HashMap<(&'static str, u8), Arc<dyn CompiledKernel>>>` für NVRTC, HIPRTC, MSL und SPIR-V. |
| `DeviceNumericStatus` | `tensor.rs` | `4 B` `AtomicU32`-Fehlerflag (Bit 31 `NaN`, Bit 30 `+Inf`, Bit 29 `-Inf`, Bits 0..28 `op_tag`). |
| `DenseTensor::reshape()` | `tensor.rs` | Prüft `numel == self.numel` und liefert einen Zero-Copy-View mit geteiltem `Arc<PooledBuffer>`. |
| `DenseTensor::quant_scales` | `tensor.rs` | Separater Skalierungspuffer für Block-Quantisierungsformate (`Option<Arc<PooledBuffer>>`). |
:::
