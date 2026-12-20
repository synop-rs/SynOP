# Was sind `DenseTensor` und der Caching-Allocator?

:::tldr
- **Ziel** | Verstehen, wie `ComputeContext`, `DenseTensor`, `CachingAllocator` und `PooledBuffer` Allocator-Stalls pro Schritt beseitigen und Zero-Copy-Views ermöglichen.
- **Pipeline** | `DenseTensor::allocate` -> `CachingAllocator::allocate` -> `PooledBuffer` (Zweierpotenz-Bucket) -> `Drop::drop` -> `recycle`
- **Garantie** | 256 Bytes Mindest-Bucket und -Ausrichtung, begrenzter Free-List-Cache (`MAX_CACHED_PER_BUCKET = 256`), RAII-Wiederverwendung über jedes `Arc<dyn HardwareDevice>` und lock-freies `DeviceNumericStatus`-Latching.
:::

---

## 1. Der zentrale Speicher-Stack in `synop-compute`

Jeder Trainings- oder Inferenzschritt erzeugt und verwirft Dutzende kurzlebiger Aktivierungstensoren. Für jeden Tensor das Betriebssystem (`mmap`/`malloc`) oder den GPU-Treiber (`cuMemAlloc`/`cuMemFree`) aufzurufen, macht die Speicherverwaltung zum dominierenden Flaschenhals.

SynOP trennt Gerätebesitz, Block-Pooling und Tensor-Metadaten in vier zusammenwirkende Typen. Gemeinsam halten sie heiße Schleifen über CPU-, CUDA-, ROCm-, Metal-, Vulkan- und TPU-Backends hinweg frei von Treiber-Allokationen.

:::cards
@card [KONTEXT] `ComputeContext`
Besitzt das Geräte-Handle, einen dedizierten `ExecutionStream`, den `CachingAllocator`, den Multi-IR-`kernel_cache` und das lock-freie `DeviceNumericStatus`-Latch. Speichert Herstellerdienste in einer offenen, nach `TypeId` geschlüsselten `ServiceInitMap` ohne herstellergebundene Struct-Felder.

@card [POOL] `CachingAllocator`
Verwaltet Zweierpotenz-Größenklassen-Free-Lists (`HashMap<usize, Vec<Box<dyn DeviceBuffer>>>`) über jedem `Arc<dyn HardwareDevice>`. Zählt `cache_hits`, `cache_misses`, `live_bytes` und `cached_bytes` mit Relaxed-Atomics.

@card [RAII] `PooledBuffer`
Kapselt einen allozierten `Box<dyn DeviceBuffer>` samt `logical_len`, gerundetem `bucket_len` und `Arc<CachingAllocator>`. Beim `Drop` gibt er den physischen Block an die Free-List zurück, statt die Treiber-Free-API aufzurufen.

@card [TENSOR] `DenseTensor`
Kombiniert `TensorMetaSpec`, 8-spurige `strides: [i64; 8]`, `ScalarDType` und `StorageFormat` mit `storage: Arc<PooledBuffer>`. Unterstützt optionale geräteresidente `quant_scales`-Puffer für blockquantisierte Formate wie `NVFP4`, `MXFP4`, `NF4` und `AWQ`.
:::

```mermaid
flowchart TD
    subgraph API["Tensor- &amp; Op-Schicht (synop-compute)"]
        CTX["ComputeContext<br/>stream + kernel_cache + ServiceInitMap"]:::copper
        TENS["DenseTensor<br/>meta + strides[8] + Arc&lt;PooledBuffer&gt;"]:::copper
        VIEW["DenseTensor::reshape()<br/>Zero-Copy Arc::clone(&amp;storage)"]:::copper
    end

    subgraph POOL["L1 Caching-Block-Allocator (allocator.rs)"]
        BUCKET["bucket_size(bytes)<br/>bytes.max(256).next_power_of_two()"]:::teal
        FREELIST["free_buckets HashMap&lt;usize, Vec&lt;Box&lt;dyn DeviceBuffer&gt;&gt;&gt;<br/>Limit: 256 Blöcke pro Bucket"]:::teal
        PB["PooledBuffer (RAII)<br/>logical_len + bucket_len + Recycle bei Drop"]:::teal
    end

    subgraph HAL["synop-hal Gerätegrenze"]
        DEV["Arc&lt;dyn HardwareDevice&gt;<br/>CPU / CUDA / ROCm / Metal / Vulkan / TPU"]
        STAT["DeviceNumericStatus<br/>4B AtomicU32 NaN / +Inf / -Inf Latch"]
    end

    CTX --> TENS
    TENS --> VIEW
    TENS --> BUCKET --> FREELIST
    FREELIST -->|"Cache Hit"| PB
    FREELIST -->|"Cache Miss"| DEV --> PB
    PB -->|"Drop::drop"| FREELIST
    CTX --> STAT
```

---

## 2. Warum `malloc` und `cudaMalloc` pro Schritt den Durchsatz zerstören

Treiber-Allokatoren sind auf seltene, grobkörnige Anforderungen ausgelegt. Auf GPUs serialisieren `cuMemAlloc` und `cuMemFree` häufig Befehlsstreams oder lösen Seitentabellen-Aktualisierungen im Kernel-Modus aus.

Selbst auf der CPU verursachen Multi-Megabyte-Allokationen pro Schritt Page Faults und TLB-Churn. Ein Zweierpotenz-Caching-Pool zahlt diese Treiberkosten einmalig beim Warmup und bedient spätere Schritte mit einem einzigen Bucket-Pop.

:::compare
@col bad Direktes `malloc` / `cuMemAlloc` pro Schritt
- Löst bei jedem temporären Aktivierungstensor OS-Page-Faults oder GPU-Treibersynchronisationen aus.
- Variable Tensor-Shapes fragmentieren Gerätespeicher in langen Läufen in unbrauchbare Lücken.
- Das Verwerfen eines Tensors gibt VRAM sofort an den Treiber zurück und erzwingt eine Neuallokation im nächsten Schritt.
- Hart verdrahtete Hersteller-Allokatoren binden Tensor-Code an ein einzelnes GPU-SDK.

@col good SynOP `CachingAllocator` + `PooledBuffer`
- Rundet jede Anforderung per `bytes.max(256).next_power_of_two()` und erzwingt `align.max(256)`.
- Verwendet freigegebene Blöcke in O(1)-Hash-Map-Pop-Zeit mit atomaren Relaxed-Hit/Miss-Zählern wieder.
- Begrenzt die Vorhaltung auf `MAX_CACHED_PER_BUCKET = 256`; `empty_cache()` gibt VRAM bei Bedarf frei.
- Arbeitet über den `DeviceBuffer`-Trait identisch auf jedem `Arc<dyn HardwareDevice>`.
:::

---

## 3. Lebenszyklus: Hit, Miss, Zero-Copy-View und Recycle

Wenn `DenseTensor::allocate` `bytes` anfordert, berechnet `CachingAllocator` die Ziel-Bucket-Größe und sperrt `free_buckets` nur so lange, um einen Block zu entnehmen. Ist der Bucket leer, wird einmalig `device.allocate(bucket, eff_align, AllocHint::device_local())` aufgerufen.

`PooledBuffer` legt gegenüber Aufrufern über `byte_len()`, `as_host_slice()` und `as_host_slice_mut()` ausschließlich `logical_len` offen. Gleichzeitig bleibt `bucket_len` gespeichert, damit `recycle()` den Block exakt in seine ursprüngliche Größenklasse zurückgibt.

```mermaid
sequenceDiagram
    autonumber
    participant Op as Kernel / Layer-Op
    participant Tensor as DenseTensor
    participant Alloc as CachingAllocator
    participant Pool as free_buckets[bucket]
    participant Dev as HardwareDevice

    Op->>Tensor: DenseTensor::allocate(ctx, dims, dtype)
    Tensor->>Alloc: allocate(byte_len, 256)
    Alloc->>Pool: pop(bytes.max(256).next_power_of_two())
    alt Cache Miss (Warmup)
        Pool-->>Alloc: None
        Alloc->>Dev: allocate(bucket, eff_align, device_local)
        Dev-->>Alloc: Box&lt;dyn DeviceBuffer&gt;
    else Cache Hit (stationärer Zustand)
        Pool-->>Alloc: Some(Box&lt;dyn DeviceBuffer&gt;)
    end
    Alloc-->>Tensor: Arc&lt;PooledBuffer&gt; (live_bytes += bucket)
    Op->>Tensor: t.reshape(new_dims)
    Tensor-->>Op: Neuer DenseTensor teilt Arc&lt;PooledBuffer&gt; (0 Allokationen)
    Note over Op,Pool: Sobald das letzte Arc&lt;PooledBuffer&gt; gedroppt wird:
    Op->>Alloc: PooledBuffer::drop() -&gt; recycle(bucket_len, buf)
    Alloc->>Pool: push(buf) falls len &lt; 256 (sonst Rückgabe an Treiber)
```

---

## 4. Strides, Zero-Copy-Views und Speicherlayout

Die logische Shape eines Tensors und sein physischer Puffer sind entkoppelt. `DenseTensor` speichert `meta: TensorMetaSpec` sowie ein festgroßes `strides: [i64; 8]`-Array neben seinem referenzgezählten `storage: Arc<PooledBuffer>`.

Ein Aufruf von `reshape(&self, new_dims)` prüft, ob die Elementanzahl mit `self.numel` übereinstimmt, und berechnet neue zusammenhängende Strides. Er liefert einen neuen `DenseTensor` mit `Arc::clone(&self.storage)` und geklontem `quant_scales`-Handle zurück — bei null Geräte-Allokationen und null kopierten Bytes.

:::steps
#### 1. Dimensionen und Byte-Größe validieren
`TensorShapeSpec::from_concrete(dims)` weist ungültige Shapes ab, und geprüfte Multiplikationen schützen vor Überläufen bei `numel` und `byte_len`.

#### 2. Zweierpotenz-Bucket und effektive Ausrichtung berechnen
`CachingAllocator::bucket_size` bildet jede Anforderung auf mindestens `256` Bytes ab und rundet per `next_power_of_two()` auf, mit `eff_align = align.max(256)`.

#### 3. Speicher für Zero-Copy-Views und Klone teilen
Sowohl `DenseTensor::clone()` als auch `DenseTensor::reshape()` erhöhen den Referenzzähler von `Arc<PooledBuffer>`, statt Gerätespeicher zu duplizieren.

#### 4. Deterministisch per RAII und Schritt-Latches freigeben
Das Verwerfen des letzten Views recycelt den Block automatisch, ohne die Ausführung zu blockieren. Davon getrennt protokolliert `DeviceNumericStatus` `NaN`/`+Inf`/`-Inf` in einem einzelnen 4-Byte-`AtomicU32`-Latch, das einmal pro Schritt über `check_and_clear` geprüft wird.
:::

---

## 5. Wichtige Konstanten und Typ-Referenz

:::details Matrix für `CachingAllocator`, `PooledBuffer`, `ComputeContext` und `DenseTensor`
| Symbol | Ort | Zentrale Regel / Feld |
| :--- | :--- | :--- |
| `MIN_BUCKET_BYTES` | `allocator.rs` | `256` Bytes Mindest-Größenklasse für alle gepoolten Allokationen. |
| `MAX_CACHED_PER_BUCKET` | `allocator.rs` | Maximal `256` ungenutzte Puffer pro Zweierpotenz-Bucket vorgehalten. |
| `CachingAllocator::empty_cache()` | `allocator.rs` | Leert `free_buckets`, setzt `cached_bytes` auf `0` und gibt Speicher an den Treiber zurück. |
| `PooledBuffer` | `allocator.rs` | Implementiert `DeviceBuffer`; exponiert `logical_len`, recycelt `bucket_len` beim `Drop`. |
| `ComputeContext::init_services` | `tensor.rs` | Unveränderliche, nach `TypeId` geschlüsselte `HashMap` für lock-freie Hersteller-/OOT-Dienste im Hot-Path. |
| `ComputeContext::kernel_cache` | `tensor.rs` | `RwLock<HashMap<(&'static str, u8), Arc<dyn CompiledKernel>>>` für NVRTC, HIPRTC, MSL, SPIR-V. |
| `DeviceNumericStatus` | `tensor.rs` | 4-Byte-`AtomicU32`-Latch: Bit 31 `NaN`, Bit 30 `+Inf`, Bit 29 `-Inf`, Bits 0..28 `op_tag`. |
| `DenseTensor::reshape()` | `tensor.rs` | Zero-Copy-View; prüft `numel == self.numel` und teilt `Arc<PooledBuffer>`. |
| `DenseTensor::quant_scales` | `tensor.rs` | Optionales `Option<Arc<PooledBuffer>>` für ausgelagerte Skalen blockquantisierter Formate. |
:::
