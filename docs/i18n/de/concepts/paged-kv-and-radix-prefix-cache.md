# `PagedKvPool` und `PrefixRadixCache`

:::tldr
- **Ziel** | Verstehen, warum zusammenhängende KV-Vorallokation 60–80 % VRAM verschwendet und wie SynOP `PagedKvPool` mit `PrefixRadixCache` kombiniert, um System-Prompts sicher zwischen nebenläufigen Anfragen zu teilen.
- **Pipeline** | `AdmissionRequest` -> `PrefixRadixCache::match_prefix_and_fork` -> `PagedKvBlockTable` (O(1)-CoW-Lease) -> `PagedKvPool` -> `evict_lru_pages` (OOM-Priorität `8`)
- **Garantie** | Reine Inferenz (`synop-serve`, INV-5), kollisionssicheres 4-Tupel `RadixEdgeKey`, RAII-DMA-Pin-Versiegelung (`PageLeaseGuard` / `RadixEvictionGuard`) und POD-Quittungen mit festem Layout (`16B`/`32B`/`48B`/`64B`).
:::

---

## 1. Block-Paged-KV-Speicher und geteilte Präfixe

Autoregressives Serving speichert vergangene Key- und Value-Vektoren für jede aktive Sequenz. Reserviert man einen zusammenhängenden Puffer für `max_seq_len`, bleibt der Großteil des VRAM ungenutzt oder in externer Fragmentierung gefangen.

In `synop-serve` trennt SynOP physischen KV-Speicher von der logischen Sequenzreihenfolge. `PagedKvPool` verwaltet festgroße physische Blöcke, und `PrefixRadixCache` indiziert wiederverwendbare Prompt-Blöcke, sodass nebenläufige Anfragen identische System-Prompts ohne Speicherkopien teilen.

:::cards
@card [POOL] `PagedKvPool` (`core/kv.rs`)
Verwaltet echte CPU/GPU-`DenseTensor`-basierte Blöcke fester Token-Anzahl mit 4-Byte-`PagedBlockId`. Unterstützt `KvQuantKind` (`UnquantizedDense`, `Fp8E4M3Fn`, `Fp8E5M2`, `Fp8E4M3Fnuz`, `Int4SymmetricGroup`, `Int4AsymmetricGroup`, `MlaCompressedLatent`) und OOM-Stufenpriorität `48`.

@card [TABELLE] `PagedKvBlockTable` &amp; `KvPageEntry`
Bildet die logischen Token-Seiten jeder Sequenz über exakte 16-Byte-`#[repr(C)]`-`KvPageEntry`-Einträge auf physische Blöcke ab. Unterstützt Zero-Copy-`cow_fork()` und spekulatives Zurücksetzen per `truncate_to_tokens()` mit Rückgabe einer 32-Byte-`KvRewindReceipt`.

@card [RADIX] `PrefixRadixCache` (`core/prefix_radix.rs`)
Indiziert festgeschriebene KV-Seitenblöcke in einem Radix-Baum für anfrageübergreifende Präfix-Wiederverwendung und O(1)-pro-Seite-CoW-Lease-Forking. Läuft auf OOM-Stufenpriorität `8` (wird zuerst vor `PagedKvPool`-Priorität `48` freigegeben).

@card [ISOLATION] `RadixEdgeKey` &amp; Guards
Schlüsselt jede Kante auf ein 4-Tupel: `(page_tokens, adapter_slot_id, mm_hash, quant_fingerprint)`. Blockiert die Verdrängung aktiver DMA-Seiten per `PageLeaseGuard` und RAII-`RadixEvictionGuard` und stellt einen 64-Byte-Snapshot `PrefixCacheMetrics` bereit.
:::

```mermaid
flowchart TD
    subgraph REQ["Nebenläufige Anfragen (gleicher System-Prompt)"]
        R1["Anfrage A<br/>Adapter 0 + System + User A"]:::copper
        R2["Anfrage B<br/>Adapter 0 + System + User B"]:::copper
        R3["Anfrage C<br/>Adapter 7 (LoRA) + System + User C"]:::copper
    end

    subgraph RADIX["PrefixRadixCache (OOM-Priorität 8)"]
        KEY["4-Tupel RadixEdgeKey<br/>tokens + adapter_slot_id + 32B ModalityHash + quant_fingerprint"]:::teal
        ROOT["Geteilter Präfix-Knoten<br/>Adapter 0 + System-Blöcke"]:::teal
        ISO["Isolierter Knoten<br/>Adapter 7 + System-Blöcke"]:::teal
        MET["PrefixCacheMetrics (64B POD)<br/>Hit/Miss-Tokens + verdrängte + dma_pin-Blöcke"]:::teal
    end

    subgraph POOL["PagedKvPool (OOM-Priorität 48)"]
        B0["Physischer Block #12<br/>ref_count = 2 (Geteilt)"]
        B1["Physischer Block #19<br/>Privates Ende (Anfr. A)"]
        B2["Physischer Block #24<br/>Privates Ende (Anfr. B)"]
        B3["Physischer Block #31<br/>Isolierter LoRA-Block (Anfr. C)"]
    end

    R1 --> KEY
    R2 --> KEY
    R3 --> KEY
    KEY -->|"Adapter 0 Hit"| ROOT
    KEY -->|"Adapter 7 isoliert"| ISO
    ROOT --> B0
    R1 --> B1
    R2 --> B2
    ISO --> B3
    RADIX --> MET
```

---

## 2. Warum zusammenhängende Vorallokation 60–80 % VRAM verschwendet

Statische Serving-Engines bemessen jeden Anfragepuffer vorab auf die maximale Kontextlänge des Modells (etwa 4K oder 32K Tokens). Reale Last mischt kurze Anfragen, mittlere Dialogrunden und gelegentlich lange Prompts, sodass die meisten reservierten Slots bis zum Ende leer bleiben.

Selbst wenn ein dynamischer Allocator bei Ankunft exakte Größen anfordert, reißen unterschiedliche Laufzeiten nicht zusammenhängende Lücken in den VRAM. Diese Lücken können keine neue lange Sequenz aufnehmen, was zu 60–80 % kombiniertem internem und externem Verschnitt führt.

:::compare
@col bad Zusammenhängende Vorallokation pro Sequenz
- Reserviert `max_seq_len` Bytes pro Anfrage, selbst wenn die Generierung nach 128 Tokens endet.
- Erleidet 60–80 % VRAM-Verschnitt durch ungenutzte Restreservierungen und Fragmentierung variabler Längen.
- Berechnet identische System-Prompts für jede nebenläufige Nutzeranfrage erneut.
- Riskiert mandanten- oder präzisionsübergreifende Korruption, wenn Präfix-Caches nur Token-IDs hashen.

@col good `PagedKvPool` + `PrefixRadixCache`
- Alloziert physische `PagedBlockId`-Seiten bedarfsgerecht beim Token-Wachstum und eliminiert externe Fragmentierung.
- Teilt System-Prompts über Anfragen hinweg per O(1)-pro-Seite-CoW-Leases in `match_prefix_and_fork()`.
- Isoliert Kanten durch das 4-Tupel `RadixEdgeKey` (`tokens`, `adapter_slot_id`, 32B `ModalityHash`, `quant_fingerprint`).
- Beachtet `dma_pin_count` bei der Verdrängung und markiert gepinnte Rücksetzungen über `FLAG_DEFERRED_REWIND` als aufgeschoben.
:::

---

## 3. Lebenszyklus: Präfix-Hit, CoW-Fork, Commit und DMA-sichere Verdrängung

Trifft eine Anfrage ein, durchläuft `PrefixRadixCache::match_prefix_and_fork()` den Radix-Baum Seite für Seite. Jede gefundene Kante erhöht Referenzzähler und gibt ein `PagedBlockLease` zurück, ohne KV-Bytes zu kopieren.

Führt eine Anfrage eine abweichende LoRA-`adapter_slot_id`, einen anderen multimodalen `ModalityHash` oder einen anderen `KvBlockQuantDesc::quant_fingerprint()` mit, stoppt der Abgleich an dieser Grenze. Das schließt LoRA-, Modalitäts- oder Präzisionsvergiftungen im KV-Cache aus.

```mermaid
sequenceDiagram
    autonumber
    participant Sched as ContinuousBatchScheduler
    participant Radix as PrefixRadixCache
    participant Table as PagedKvBlockTable
    participant Pool as PagedKvPool

    Sched->>Radix: match_prefix_and_fork(tokens, adapter_id, mm_hash, quant)
    alt Präfix-Hit (gleiches 4-Tupel RadixEdgeKey)
        Radix-->>Sched: PrefixMatchResult (matched_leases + node_id)
        Sched->>Table: attach_prefix_leases(matched_leases)
    else Cache Miss (neue Suffix-Seite)
        Sched->>Pool: alloc_block() -&gt; PagedBlockLease
        Pool-->>Table: append_private_leases(new_leases)
    end
    Note over Radix,Pool: Nach Commit einer vollen Seite in Prefill/Decode:
    Sched->>Radix: insert_committed_prefix(page_key, lease)
    Radix->>Pool: mark_prefix_cached(block_id, true)
    Note over Radix,Pool: Bei Speicherdruck (OOM-Priorität 8 zuerst):
    Pool-->>Radix: try_reclaim_oom_bytes(target_bytes)
    Radix->>Pool: can_evict_prefix_block(block_id)?
    alt active_seq_refs == 0 und dma_pin_count == 0
        Radix->>Pool: Drop PagedBlockLease (Block kehrt in Free-Pool zurück)
    else DMA gepinnt
        Radix-->>Radix: eviction_blocked_by_dma_pin_total += 1
    end
```

---

## 4. Betriebsgarantien und Verdrängungsreihenfolge

:::steps
#### 1. Quantisierungslayout vor dem Caching prüfen
`KvBlockQuantDesc::dense_f32` erzwingt Zweierpotenzen für `page_size_tokens` sowie Köpfe, Head-Dimension und Layer größer null. Sein 32-Bit-`quant_fingerprint()` fließt direkt in `RadixEdgeKey` ein.

#### 2. Schreibgeschützte Präfix-Blöcke per CoW-Leases teilen
`PagedKvBlockTable::attach_prefix_leases()` setzt `KvPageEntry::FLAG_SHARED_PREFIX` auf geteilten Einträgen. `cow_fork()` klont Leases für verzweigende Sequenzen, ohne VRAM-Seiten zu duplizieren.

#### 3. Aktive DMA-Transfers vor Verdrängung schützen
`PagedBlockLease::acquire_dma_pin()` erhöht `dma_pin_count` für die Dauer eines Host-Swaps oder disaggregierten Transfers. `evict_lru_pages()` überspringt jeden Knoten, der durch `RadixEvictionGuard` versiegelt ist oder `dma_pin_count > 0` aufweist.

#### 4. Präfix-Cache vor aktiven Pools freigeben
Unter OOM-Druck verdrängt `PrefixRadixCache` (`OOM_PRIORITY = 8`) zuerst ungenutzte LRU-Blattseiten. Aktive `PagedKvPool`-Allokationen (`OOM_PRIORITY = 48`) werden erst angegriffen, nachdem die Präfix-Freigabe abgeschlossen ist.
:::

---

## 5. Referenz für PODs mit festem Layout und Konstanten

:::details Matrix für KV-Pool und Präfix-Cache in `synop-serve`
| Symbol | Größe / Wert | Zweck / Layout-Garantie |
| :--- | :--- | :--- |
| `PagedBlockId` | `4` Bytes | `#[repr(transparent)]` `u32`-Kennung einer physischen Seite in `PagedKvPool`. |
| `PageLeaseKind` / `KvQuantKind` | je `1` Byte | `#[repr(u8)]`-Diskriminatoren für DMA-Richtung und KV-Präzision. |
| `KvPageEntry` | `16` Bytes | `#[repr(C)]`-Seitentabelleneintrag (`block_id`, `alloc_gen`, `filled_tokens`, `flags`, `swap_slot_id`). |
| `KvRewindReceipt` | `32` Bytes | `#[repr(C)]`-Rollback-Quittung für sofortige vs. aufgeschobene gepinnte Seiten. |
| `KvBlockQuantDesc` | `48` Bytes | `#[repr(C)]`-Layout- und Quantisierungsdeskriptor, der `quant_fingerprint()` erzeugt. |
| `SeqLayerReady` | `64` Bytes | `#[repr(C)]`-reine C99-POD-Benachrichtigung an `ContinuousBatchScheduler`. |
| `PrefixCacheMetrics` | `64` Bytes (`align 8`) | `#[repr(C)]`-lock-sicherer Snapshot aus Lookups, Hit/Miss-Tokens, Verdrängungen und DMA-Pin-Blockaden. |
| `PrefixRadixCache::OOM_PRIORITY` | `8` | Erste Verdrängungsstufe in der 8-stufigen OOM-Rettungsleiter. |
| `PagedKvPool::OOM_PRIORITY` | `48` | Spätere Rettungsstufe, geschützt bis ungenutzte Präfix-Cache-Seiten freigegeben wurden. |
:::
