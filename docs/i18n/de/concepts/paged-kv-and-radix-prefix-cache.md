# `PagedKvPool` und `PrefixRadixCache`

:::tldr
- **Gelöstes Problem** | Reserviert ein LLM- oder multimodaler Inferenzserver pro Anfrage den gesamten maximalen Kontext als zusammenhängenden KV-Cache, verschwenden ungenutzte Reservierungen und externe Fragmentierung 60–80 % des VRAMs. Zusätzlich entstehen redundante Prefills identischer System-Prompts, Cache-Kontaminationen zwischen LoRA/Multimodalität/Quantisierung sowie Abstürze durch Seitenverdrängung während aktiver DMA-Transfers.
- **Integriertes Design** | `synop-serve` trennt den physischen Block-Pool (`PagedKvPool`, OOM-Priorität `48`) von der logischen Seitentabelle (`PagedKvBlockTable`, 16B `KvPageEntry`) und kombiniert den auf einem 4-Tupel-Isolationsschlüssel (`RadixEdgeKey`) basierenden `PrefixRadixCache` (OOM-Priorität `8`) mit einem hybriden rekurrenten Zustandspool (`PagedStatePool`) für Zero-Copy-CoW-Sharing und DMA-sichere Verdrängung.
- **Laufzeit- & Sprachunterstützung** | Inferenz-exklusive Grenze (`synop-serve`), Unterstützung für 9 `KvQuantKind`-Layouts (`FP8` / `INT4` / `MLA` / **TurboQuant (3/4 Bit, orthogonale Rotation + QJL)**), Rollback für spekulatives Decoding (`KvRewindReceipt`), Prefill-Decode-Disaggregation (`DisaggregatedKvTransferPort`) sowie 6-Sprachen-Parität in **Rust, Python, TypeScript, C99/C++20, C#/Unity und Java 23**.
:::

---

## 1. Zentrale Begriffe vorab

- **KV-Cache (Key-Value Cache)**: Puffer im GPU-Speicher, der Key- und Value-Vektoren vorheriger Token zwischenspeichert, damit sie beim autoregressiven Decoding nicht neu berechnet werden müssen. Bei langen Kontexten und großen Batches belegt der KV-Cache oft mehr VRAM als die Modellgewichte.
- **Interne / externe Fragmentierung**: Wird pro Anfrage ein zusammenhängender Puffer der Größe `max_seq_len` vorab reserviert, entsteht ungenutzter Freiraum bei kurzen Anfragen (**interne Fragmentierung**) sowie nicht zusammenhängende Lücken zwischen belegten Bereichen (**externe Fragmentierung**), was OOM deutlich früher auslöst als der tatsächliche Bedarf.
- **Paged KV-Speicher (PagedAttention-Prinzip)**: Ähnlich wie virtuelle Speicherseiten im Betriebssystem wird eine logische Tokenfolge nicht zusammenhängend auf **physische Blöcke (`PagedBlockId`)** fester Größe abgebildet. Blöcke werden erst beim Wachsen der Sequenz angefordert, wodurch externe Fragmentierung entfällt.
- **Radix-Präfix-Cache**: Indiziert gemeinsame Präfixe mehrerer Anfragen (System-Prompts, gemeinsame RAG-Dokumente usw.) in einer Baumstruktur und teilt den KV-Speicher ohne Kopie per Referenzzähler (**Copy-on-Write-Lease**).
- **DMA-Pin (`dma_pin_count`)**: Zähler, der physische Blöcke während direkter Hardware-Transfers (RDMA/NVLink bei Prefill-Decode-Trennung oder Host-Offload) sperrt, damit sie weder durch LRU-Verdrängung noch durch Rollbacks vorzeitig freigegeben werden.
- **Hybrider rekurrenter Zustand (`PagedStatePool`)**: Mamba/SSM- oder Linear-Attention-Modelle pflegen statt Token-KV einen rekurrenten Hidden-State fester Größe. Für spekulatives Decoding oder Branching (Beam/Tree) benötigt auch dieser Zustand Snapshots und CoW-Forks.

---

## 2. Auftretende Probleme und Lösungsansatz von SynOP

Im produktiven Inferenz-Serving scheitert die KV-Cache-Verwaltung typischerweise an 4 Stellen:

1. **60–80 % VRAM-Verschwendung durch zusammenhängende Voraballokation**: Selbst Anfragen mit nur 128 erzeugten Token belegen 32K-Token-Puffer und drücken die maximale Batch-Größe drastisch.
2. **Redundanter Prefill identischer System-Prompts**: Wenn Hunderte Nutzer dieselben Instruktionen oder Tool-Schemas senden, wird der Prefill wiederholt von Grund auf berechnet und verschlechtert die TTFT (Time To First Token).
3. **Kreuzkontamination durch reines Token-ID-Hashing**: Zwei Anfragen mit identischem Text liefern völlig unterschiedliche Ergebnisse, wenn sich LoRA-Adapter, Bild-/Audio-Eingabe (`ModalityHash`) oder KV-Quantisierungsformat (`FP8`/`INT4`/`MLA`/`TurboQuant3Bit`/`TurboQuant4Bit`) unterscheiden. Ein reiner Token-Vergleich führt zu **stiller Ergebnisverfälschung**.
4. **Use-After-Free während asynchroner Transfers oder Rollbacks**: Werden Blöcke bei aktivem DMA-Transfer zwischen Prefill- und Decode-Worker oder beim Verwerfen von Draft-Token im spekulativen Decoding (`truncate_to_tokens`) ohne Pin-Prüfung freigegeben, entstehen ungültige Speicherzugriffe oder Abstürze.

SynOP löst dies mit 4 Mechanismen in `synop-serve`:
- **Logische/physische Trennung**: Eine 16-Byte-`KvPageEntry`-Tabelle und `PagedKvPool` allokieren Seiten fester Größe verzögert bei Bedarf.
- **Isolation über 4-Tupel-`RadixEdgeKey`**: Weicht eine Komponente aus `(page_tokens, adapter_slot_id, 32B ModalityHash, quant_fingerprint)` ab, bricht das Präfix-Matching sofort ab und verhindert Kreuzkontamination zuverlässig.
- **Zweistufige OOM-Rückgewinnungspriorität**: Unter Speicherdruck wird zunächst der inaktive `PrefixRadixCache` (`OOM_PRIORITY = 8`) geleert, während aktive Blöcke in `PagedKvPool` (`OOM_PRIORITY = 48`) bis zuletzt geschützt bleiben.
- **RAII-DMA-Pin + verzögerter Rollback**: `RadixEvictionGuard` und `dma_pin_count` sperren übertragene Blöcke. Tritt bei einem gepinnten Block ein Rollback auf, wird er nicht sofort freigegeben, sondern mit `FLAG_DEFERRED_REWIND` markiert und erst nach Transferende sicher zurückgegeben.

---

## 3. Kernarchitektur

:::cards
- **`PagedKvPool` (`core/kv.rs`)** | Physischer Seiten-Pool mit 4B-`PagedBlockId` (`OOM_PRIORITY = 48`). Verwaltet 9 `KvQuantKind`-Layouts (`UnquantizedDense`, `FP8(E4M3/E5M2/FNUZ)`, `INT4(Sym/Asym)`, `MlaCompressedLatent`, **`TurboQuant3Bit` · `TurboQuant4Bit`**) sowie `dma_pin_count` und `ref_count`
- **`PagedKvBlockTable` & `KvPageEntry`** | 16B `#[repr(C)]`-Eintrag für die logisch→physische Abbildung. Unterstützt Zero-Copy-`cow_fork()` und `truncate_to_tokens()` für spekulatives Decoding (liefert 32B `KvRewindReceipt`)
- **`PrefixRadixCache` (`core/prefix_radix.rs`)** | Geteilter Präfix-Baum auf Basis des 4-Tupels `RadixEdgeKey` (`OOM_PRIORITY = 8`). Bietet O(1)-CoW-Lease-Fork pro Seite, `RadixEvictionGuard` und 64B `PrefixCacheMetrics`
- **Erweiterte Serving-Schichten (`state_and_online.rs`, `disagg.rs`, `offload_kv.rs`)** | Anbindung von `PagedStatePool` (hybride SSMs), `DisaggregatedKvTransferPort` (Prefill-Decode-Trennung), `OffloadedSparseKvPrefetcher` (Host-Offload-Prefetching) und `MultiLoraBatchDispatcher`
:::

```mermaid
flowchart TD
    R1["Anfrage A (Adapter 0, identischer System-Prompt)"]:::copper
    R2["Anfrage B (Adapter 0, identischer System-Prompt)"]:::copper
    R3["Anfrage C (Adapter 7 LoRA, identischer Text)"]:::copper
    KEY["4-Tupel RadixEdgeKey: tokens + adapter_id + mm_hash + quant_fp"]:::teal
    ROOT["Geteilter Knoten (Adapter 0)"]:::teal
    ISO["Isolierter Knoten (Adapter 7)"]:::slate
    B0["Physischer Block #12 (ref_count = 2 geteilt)"]:::copper
    B1["Physischer Block #19 (exklusiv Anfrage A)"]:::slate
    B2["Physischer Block #24 (exklusiv Anfrage B)"]:::slate
    B3["Physischer Block #31 (LoRA-isoliert Anfrage C)"]:::slate

    R1 --> KEY
    R2 --> KEY
    R3 --> KEY
    KEY --> ROOT
    KEY --> ISO
    ROOT --> B0
    R1 --> B1
    R2 --> B2
    ISO --> B3
```

---

## 4. Unterschied zu herkömmlichen Ansätzen

:::compare
- **Zusammenhängende Voraballokation / einfaches Token-Hash-Caching** | Verschwendet 60–80 % VRAM durch Reservierung von `max_seq_len`. System-Prompts werden bei jeder Anfrage neu berechnet, oder ein reiner Token-Vergleich vermischt KV-Daten zwischen unterschiedlichen LoRAs, Modalitäten und Präzisionen.
- **`PagedKvPool` + `PrefixRadixCache`** | Allokiert Blöcke fester Größe nur für die tatsächliche Sequenzlänge und beseitigt externe Fragmentierung. Das 4-Tupel `RadixEdgeKey` isoliert Mandanten-, Modalitäts- und Quantisierungsgrenzen strikt, während `dma_pin_count` und die zweistufige OOM-Priorität (`8` vs. `48`) sichere Verdrängung und Rollbacks garantieren.
:::

---

## 5. Ausführungsablauf und Zuordnung auf 6 Entwicklersprachen

:::steps
1. **Quantisierungslayout prüfen und Fingerabdruck erzeugen**: `KvBlockQuantDesc` (48B) verifiziert die Zweierpotenz-Bedingung für `page_size_tokens` und berechnet den 32-Bit-`quant_fingerprint()`. Bei Auswahl von `KvBlockQuantDesc::turboquant_3bit()` / `turboquant_4bit()` wird zusätzlich die Zweierpotenz-Bedingung für `head_dim` geprüft und ohne Block-Min/Max-Metadaten (0 B; `13.824 B` / `17.920 B` pro Seite bei `16×8×128`, entspricht `~4,74×` / `~3,66×` ggü. FP16) ein eigener Fingerabdruck vergeben — diese `quant_fingerprint()`-Isolation verhindert zuverlässig jede Vermischung mit bestehenden FP16-/FP8-Präfixseiten.
2. **Präfix abfragen und per Zero-Copy forken**: `PrefixRadixCache::match_prefix_and_fork()` steigt mit dem 4-Tupel `RadixEdgeKey` in den Baum hinab, erhöht für Trefferseiten lediglich den Referenzzähler der `PagedBlockLease` (ohne KV-Kopie) und bindet sie mit `FLAG_SHARED_PREFIX` ein.
3. **Neue Seiten allokieren und committen**: Nur der nicht gecachte Suffix-Bereich erhält neue Blöcke über `PagedKvPool::alloc_block()`. Sobald eine Seite voll ist, registriert `insert_committed_prefix()` sie im Radix-Baum.
4. **Rollback, disaggregierter Transfer & OOM-Verdrängung**: Bei Fehlschlag im spekulativen Decoding gibt `truncate_to_tokens()` Endblöcke sofort (oder verzögert nach DMA-Freigabe) zurück. Bei Prefill-Decode-Trennung überträgt `DisaggregatedKvTransferPort` mit erhöhtem `dma_pin_count`; unter OOM-Druck verdrängt `PrefixRadixCache` (`OOM_PRIORITY = 8`) zuerst ungenutzte Blattseiten mit Pin `0`.
5. **Gleichwertiger Aufruf aus 6 Entwicklersprachen**: `PagedKvPool`, `PrefixRadixCache`, `PagedKvBlockTable`, `KvBlockQuantDesc` und `ContinuousBatchScheduler` lassen sich über die C99-ABI (`synop_c_serve.h`) in **Rust, Python (`synop.serve`), TypeScript (`synop-node`), C99/C++20 (`synop/serve.hpp`), C#/Unity (`SynOP.Serve`) und Java 23 (`rs.synop.serve`)** einheitlich steuern.
:::

```mermaid
sequenceDiagram
    autonumber
    participant Sched as ContinuousBatchScheduler
    participant Radix as PrefixRadixCache
    participant Table as PagedKvBlockTable
    participant Pool as PagedKvPool

    Sched->>Radix: match_prefix_and_fork(tokens, adapter_id, mm_hash, quant_fp)
    alt Präfix-Treffer (identisches 4-Tupel RadixEdgeKey)
        Radix-->>Sched: PrefixMatchResult (matched_leases + node_id)
        Sched->>Table: attach_prefix_leases(matched_leases)
    else Cache-Miss (neues Suffix)
        Sched->>Pool: alloc_block()
        Pool-->>Table: append_private_leases(new_leases)
    end
    Sched->>Radix: insert_committed_prefix(page_key, lease)
    Radix->>Pool: mark_prefix_cached(block_id, true)
    Pool-->>Radix: try_reclaim_oom_bytes(target_bytes) [OOM-Priorität 8]
    alt active_seq_refs == 0 and dma_pin_count == 0
        Radix->>Pool: PagedBlockLease freigeben (zurück in freien Pool)
    else DMA-Pin aktiv
        Radix-->>Radix: eviction_blocked_by_dma_pin_total += 1
    end
```

---

## 6. Aktuelle Einschränkungen und Hinweise

- **Ausrichtung an Seitengrenzen**: `PrefixRadixCache` committet und teilt ausschließlich **vollständige Seiten fester Größe (`page_size_tokens`)**. Ein unvollständiger Token-Rest am Ende (Tail) wird nicht geteilt und verbleibt im privaten Block der jeweiligen Anfrage.
- **Backend für disaggregierte Transfers**: Die Standardimplementierung `InProcessKvTransferBackend` in `exec/disagg.rs` dient zur Validierung von Pool-zu-Pool-Transfers innerhalb eines Prozesses bzw. einer Maschine. Für echten Multi-Node-RDMA-/NVLink-over-IB-Transfer wird eine entsprechende Implementierung des Traits `KvTransferBackend` angebunden.
- **Host-Offload-Latenz**: Seiten, die über `OffloadedSparseKvPrefetcher` in den CPU-Host-Speicher ausgelagert wurden, verursachen im nächsten Attention-Schritt volle PCIe-Transferlatenz, falls sie nicht rechtzeitig über `schedule_lookahead_prefetch()` vorab geladen werden.

---

:::details Implementierungsspezifikation (PODs mit festem Layout, Konstanten und Kerntypen)

| Symbol | Größe / Wert | Zweck und Layout-Garantie |
| :--- | :--- | :--- |
| `PagedBlockId` | `4B` | `#[repr(transparent)]`-`u32`-Kennung physischer Seiten in `PagedKvPool` |
| `PageLeaseKind` / `KvQuantKind` | je `1B` | `#[repr(u8)]` DMA-Richtung und 9 `KvQuantKind`-Diskriminatoren (`Dense`, 3× `FP8`, 2× `INT4`, `MLA`, `TurboQuant3Bit`, `TurboQuant4Bit`) |
| `KvPageEntry` | `16B` | `#[repr(C)]` Seitentabelleneintrag (`block_id`, `alloc_gen`, `filled_tokens`, `flags`, `swap_slot_id`) |
| `KvRewindReceipt` | `32B` | Rollback-Quittung für spekulatives Decoding; verfolgt sofortige und verzögerte (`FLAG_DEFERRED_REWIND`) Freigaben |
| `KvBlockQuantDesc` | `48B` | `#[repr(C)]` Layout- und Quantisierungsdeskriptor zur Berechnung von `quant_fingerprint()` (inkl. Konstruktoren `turboquant_3bit` / `turboquant_4bit`) |
| `SeqLayerReady` | `64B` | Reines C99-`#[repr(C)]`-POD-Signal an `ContinuousBatchScheduler` |
| `PrefixCacheMetrics` | `64B` (`align 8`) | Snapshot für Abfragen, Treffer-/Miss-Token, Verdrängungen und durch DMA-Pin blockierte Vorgänge |
| `PrefixRadixCache::OOM_PRIORITY` | `8` | Gibt inaktive Präfix-Seiten in der OOM-Leiter als Erstes frei |
| `PagedKvPool::OOM_PRIORITY` | `48` | Schützt aktive Sequenzblöcke bis zum Abschluss der Präfix-Rückgewinnung |
| `PagedStatePool` | — | Verwaltung von CoW-Snapshots, Rollbacks und Forks hybrider SSM-/Linear-Attention-Zustände |
:::
