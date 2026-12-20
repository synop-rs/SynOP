# `PagedKvPool` y `PrefixRadixCache`

:::tldr
- **Objetivo** | Comprender por qué la preasignación contigua de KV desperdicia el 60–80% de la VRAM y cómo SynOP combina `PagedKvPool` con `PrefixRadixCache` para compartir prompts del sistema de forma segura entre solicitudes concurrentes.
- **Pipeline** | `AdmissionRequest` -> `PrefixRadixCache::match_prefix_and_fork` -> `PagedKvBlockTable` (arrendamiento CoW O(1)) -> `PagedKvPool` -> `evict_lru_pages` (prioridad OOM `8`)
- **Garantía** | Inferencia pura (`synop-serve`, INV-5), clave `RadixEdgeKey` de 4 tuplas a prueba de colisiones, sellado RAII de fijación DMA (`PageLeaseGuard` / `RadixEvictionGuard`) y recibos POD de disposición fija (`16B`/`32B`/`48B`/`64B`).
:::

---

## 1. Memoria KV paginada por bloques y prefijos compartidos

El servicio autorregresivo guarda los vectores clave y valor pasados para cada secuencia activa. Reservar un único búfer contiguo dimensionado para `max_seq_len` obliga al asignador a dejar la mayor parte de la VRAM vacía o atrapada en fragmentación externa.

En `synop-serve`, SynOP separa el almacenamiento físico KV del orden lógico de la secuencia. `PagedKvPool` administra bloques físicos de tamaño fijo, y `PrefixRadixCache` indexa bloques de prompt reutilizables para que solicitudes concurrentes compartan prompts del sistema idénticos sin copiar memoria.

:::cards
@card [POOL] `PagedKvPool` (`core/kv.rs`)
Administra bloques reales de tokens fijos respaldados por `DenseTensor` en CPU/GPU identificados por `PagedBlockId` de 4 bytes. Admite `KvQuantKind` (`UnquantizedDense`, `Fp8E4M3Fn`, `Fp8E5M2`, `Fp8E4M3Fnuz`, `Int4SymmetricGroup`, `Int4AsymmetricGroup`, `MlaCompressedLatent`) y prioridad `48` en la escalera OOM.

@card [TABLE] `PagedKvBlockTable` &amp; `KvPageEntry`
Mapea las páginas lógicas de tokens de cada secuencia hacia bloques físicos usando registros exactos `#[repr(C)]` `KvPageEntry` de 16 bytes. Soporta `cow_fork()` sin copia y reversión especulativa mediante `truncate_to_tokens()`, devolviendo un `KvRewindReceipt` de 32 bytes.

@card [RADIX] `PrefixRadixCache` (`core/prefix_radix.rs`)
Indexa bloques de páginas KV confirmados en un árbol radix para reutilización de prefijos entre solicitudes y bifurcación de arrendamientos CoW en O(1)/página. Opera en la prioridad `8` de la escalera de recuperación OOM (se reclama primero antes de `PagedKvPool`, prioridad `48`).

@card [ISOLATION] `RadixEdgeKey` &amp; guardas
Indexa cada arista con una 4-tupla: `(page_tokens, adapter_slot_id, mm_hash, quant_fingerprint)`. Impide la expulsión de páginas DMA en curso mediante `PageLeaseGuard` y `RadixEvictionGuard` RAII, y expone una instantánea `PrefixCacheMetrics` de 64 bytes.
:::

```mermaid
flowchart TD
    subgraph REQ["Solicitudes concurrentes (mismo prompt del sistema)"]
        R1["Solicitud A<br/>adaptador 0 + Sistema + Usuario A"]:::copper
        R2["Solicitud B<br/>adaptador 0 + Sistema + Usuario B"]:::copper
        R3["Solicitud C<br/>adaptador 7 (LoRA) + Sistema + Usuario C"]:::copper
    end

    subgraph RADIX["PrefixRadixCache (Prioridad OOM 8)"]
        KEY["RadixEdgeKey de 4 tuplas<br/>tokens + adapter_slot_id + 32B ModalityHash + quant_fingerprint"]:::teal
        ROOT["Nodo de prefijo compartido<br/>adaptador 0 + bloques del sistema"]:::teal
        ISO["Nodo aislado<br/>adaptador 7 + bloques del sistema"]:::teal
        MET["PrefixCacheMetrics (POD 64B)<br/>tokens acierto/fallo + expulsados + bloques dma_pin"]:::teal
    end

    subgraph POOL["PagedKvPool (Prioridad OOM 48)"]
        B0["Bloque físico #12<br/>ref_count = 2 (compartido)"]
        B1["Bloque físico #19<br/>Cola privada (Sol. A)"]
        B2["Bloque físico #24<br/>Cola privada (Sol. B)"]
        B3["Bloque físico #31<br/>Bloque LoRA aislado (Sol. C)"]
    end

    R1 --> KEY
    R2 --> KEY
    R3 --> KEY
    KEY -->|"acierto adaptador 0"| ROOT
    KEY -->|"adaptador 7 aislado"| ISO
    ROOT --> B0
    R1 --> B1
    R2 --> B2
    ISO --> B3
    RADIX --> MET
```

---

## 2. Por qué la preasignación contigua desperdicia el 60–80% de la VRAM

Los motores de servicio estáticos dimensionan cada búfer de solicitud al máximo de contexto del modelo (por ejemplo, 4K o 32K tokens) desde el inicio. El tráfico real mezcla consultas cortas, turnos medios y prompts largos ocasionales, por lo que la mayoría de las ranuras reservadas permanecen vacías hasta que la solicitud termina.

Incluso cuando un asignador dinámico pide tamaños exactos al llegar, los tiempos variables de finalización abren huecos no contiguos en la VRAM. Esos espacios no sirven para una nueva secuencia larga, produciendo un desperdicio interno y externo combinado del 60–80%.

:::compare
@col bad Preasignación contigua por secuencia
- Reserva bytes de `max_seq_len` por solicitud incluso si la generación se detiene tras 128 tokens.
- Sufre un 60–80% de desperdicio de VRAM por reservas de cola sin usar y fragmentación por longitudes variables.
- Recalcula prompts del sistema idénticos por separado para cada solicitud de usuario concurrente.
- Corre riesgo de corrupción entre inquilinos o precisiones si las cachés de prefijos solo hacen hash de IDs de tokens.

@col good `PagedKvPool` + `PrefixRadixCache`
- Asigna páginas físicas `PagedBlockId` bajo demanda a medida que crecen los tokens, eliminando la fragmentación externa.
- Comparte prompts del sistema entre solicitudes mediante arrendamientos CoW `match_prefix_and_fork()` en O(1)/página.
- Aísla aristas con la 4-tupla `RadixEdgeKey` (`tokens`, `adapter_slot_id`, `ModalityHash` de 32B, `quant_fingerprint`).
- Respeta `dma_pin_count` durante la expulsión y marca los retrocesos fijados como diferidos con `FLAG_DEFERRED_REWIND`.
:::

---

## 3. Ciclo de vida: acierto de prefijo, bifurcación CoW, confirmación y expulsión segura frente a DMA

Cuando llega una solicitud, `PrefixRadixCache::match_prefix_and_fork()` recorre el árbol radix de una página completa de tokens a la vez. Cada arista coincidente incrementa los conteos de referencia y devuelve un `PagedBlockLease` sin copiar bytes KV.

Si una solicitud entrante trae un `adapter_slot_id` LoRA diferente, un `ModalityHash` multimodal diferente o un `KvBlockQuantDesc::quant_fingerprint()` diferente, la coincidencia se detiene en esa frontera. Eso garantiza cero envenenamiento KV cruzado entre LoRAs, modalidades o precisiones.

```mermaid
sequenceDiagram
    autonumber
    participant Sched as ContinuousBatchScheduler
    participant Radix as PrefixRadixCache
    participant Table as PagedKvBlockTable
    participant Pool as PagedKvPool

    Sched->>Radix: match_prefix_and_fork(tokens, adapter_id, mm_hash, quant)
    alt Acierto de prefijo (misma 4-tupla RadixEdgeKey)
        Radix-->>Sched: PrefixMatchResult (matched_leases + node_id)
        Sched->>Table: attach_prefix_leases(matched_leases)
    else Fallo de caché (nueva página sufijo)
        Sched->>Pool: alloc_block() -&gt; PagedBlockLease
        Pool-->>Table: append_private_leases(new_leases)
    end
    Note over Radix,Pool: Después de que prefill/decode confirma una página completa:
    Sched->>Radix: insert_committed_prefix(page_key, lease)
    Radix->>Pool: mark_prefix_cached(block_id, true)
    Note over Radix,Pool: Bajo presión de memoria (Prioridad OOM 8 primero):
    Pool-->>Radix: try_reclaim_oom_bytes(target_bytes)
    Radix->>Pool: can_evict_prefix_block(block_id)?
    alt active_seq_refs == 0 y dma_pin_count == 0
        Radix->>Pool: Drop PagedBlockLease (devuelve el bloque al pool libre)
    else Fijado por DMA
        Radix-->>Radix: eviction_blocked_by_dma_pin_total += 1
    end
```

---

## 4. Garantías operativas y orden de expulsión

:::steps
#### 1. Validar la disposición de cuantización antes de cachear
`KvBlockQuantDesc::dense_f32` impone que `page_size_tokens` sea potencia de dos y que cabezas, dimensión de cabeza y capas sean distintas de cero. Su `quant_fingerprint()` de 32 bits alimenta directamente a `RadixEdgeKey`.

#### 2. Compartir bloques de prefijo de solo lectura con arrendamientos CoW
`PagedKvBlockTable::attach_prefix_leases()` registra `KvPageEntry::FLAG_SHARED_PREFIX` en las entradas compartidas. Llamar a `cow_fork()` clona arrendamientos para secuencias ramificadas sin duplicar páginas en VRAM.

#### 3. Proteger transferencias DMA activas frente a la expulsión
`PagedBlockLease::acquire_dma_pin()` incrementa `dma_pin_count` mientras dura un intercambio con el host o una transferencia desagregada. `evict_lru_pages()` omite cualquier nodo sellado por `RadixEvictionGuard` o con `dma_pin_count` distinto de cero.

#### 4. Reclamar la caché de prefijos antes de tocar pools activos
Bajo presión OOM, `PrefixRadixCache` (`OOM_PRIORITY = 8`) expulsa primero las páginas hoja LRU inactivas. Las asignaciones activas de `PagedKvPool` (`OOM_PRIORITY = 48`) solo reciben presión una vez completada la recuperación de prefijos.
:::

---

## 5. Referencia de POD de disposición fija y constantes

:::details Matriz del pool KV y caché de prefijos de `synop-serve`
| Símbolo | Tamaño / Valor | Propósito / Garantía de disposición |
| :--- | :--- | :--- |
| `PagedBlockId` | `4` bytes | Identificador físico de página `u32` `#[repr(transparent)]` en `PagedKvPool`. |
| `PageLeaseKind` / `KvQuantKind` | `1` byte cada uno | Discriminadores `#[repr(u8)]` de dirección DMA y precisión KV. |
| `KvPageEntry` | `16` bytes | Entrada de tabla de páginas `#[repr(C)]` (`block_id`, `alloc_gen`, `filled_tokens`, `flags`, `swap_slot_id`). |
| `KvRewindReceipt` | `32` bytes | Recibo `#[repr(C)]` de reversión especulativa que rastrea páginas fijadas inmediatas vs. diferidas. |
| `KvBlockQuantDesc` | `48` bytes | Descriptor `#[repr(C)]` de disposición y cuantización que produce `quant_fingerprint()`. |
| `SeqLayerReady` | `64` bytes | Notificación POD C99 pura `#[repr(C)]` entregada a `ContinuousBatchScheduler`. |
| `PrefixCacheMetrics` | `64` bytes (`align 8`) | Instantánea `#[repr(C)]` segura frente a bloqueos de búsquedas, tokens de acierto/fallo, expulsiones y bloqueos DMA-pin. |
| `PrefixRadixCache::OOM_PRIORITY` | `8` | Primer nivel de expulsión en la escalera de recuperación OOM de 8 niveles. |
| `PagedKvPool::OOM_PRIORITY` | `48` | Nivel posterior protegido hasta reclamar páginas inactivas de la caché de prefijos. |
:::
