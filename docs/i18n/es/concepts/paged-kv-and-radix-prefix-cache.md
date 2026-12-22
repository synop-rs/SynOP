# `PagedKvPool` y `PrefixRadixCache`

:::tldr
- **Problema que resuelve** | Cuando un servidor de inferencia LLM o multimodal preasigna una caché KV contigua del tamaño máximo de contexto para cada solicitud, se desperdicia del 60 al 80% de la VRAM por reserva no usada y fragmentación externa. Además, aparecen prefill redundante de prompts de sistema idénticos, contaminación de caché entre adaptadores LoRA/modalidades/cuantizaciones y caídas por desalojo de páginas durante transferencias DMA.
- **Diseño unificado** | `synop-serve` separa el grupo de bloques físicos (`PagedKvPool`, prioridad OOM `48`) de la tabla de páginas lógicas (`PagedKvBlockTable`, `KvPageEntry` de 16B) y los combina con `PrefixRadixCache` (prioridad OOM `8`) indexado por clave aislada de 4 tuplas (`RadixEdgeKey`) y un grupo de estados recurrentes híbridos (`PagedStatePool`), garantizando compartición CoW *zero-copy* y desalojo seguro ante DMA.
- **Soporte de ejecución e idiomas** | Frontera exclusiva de inferencia (`synop-serve`), soporte de 9 formatos KV (`FP8` / `INT4` / `MLA` / **TurboQuant de 3 y 4 bits con rotación ortogonal + QJL**), reversión de decodificación especulativa (`KvRewindReceipt`), transferencia desagregada Prefill-Decode (`DisaggregatedKvTransferPort`) y paridad en **6 lenguajes de desarrollo: Rust, Python, TypeScript, C99/C++20, C#/Unity y Java 23**.
:::

---

## 1. Términos clave previos

- **Caché KV (*Key-Value Cache*)**: Búfer en memoria GPU que conserva los vectores Key y Value de atención de tokens previos para no recalcularlos durante la decodificación autorregresiva. En contextos largos y lotes grandes, ocupa más VRAM que los propios pesos del modelo.
- **Fragmentación interna y externa**: Si cada petición reserva un búfer contiguo de tamaño `max_seq_len`, el espacio sin usar de las peticiones cortas (**fragmentación interna**) y los huecos no contiguos dejados por peticiones que terminan en tiempos distintos (**fragmentación externa**) provocan OOM mucho antes de agotar la capacidad real.
- **Memoria KV paginada (estilo PagedAttention)**: Al igual que la memoria virtual del sistema operativo, mapea el orden lógico de tokens sobre **bloques físicos de tamaño fijo (`PagedBlockId`)** de forma no contigua. Solo asigna un bloque nuevo cuando la secuencia crece, eliminando la fragmentación externa.
- **Caché de prefijos en árbol Radix (*Radix Prefix Cache*)**: Indexa en forma de árbol los prefijos compartidos por múltiples peticiones (prompts de sistema, documentos comunes de RAG, etc.) y reutiliza el KV sin copiarlo, incrementando únicamente su contador de referencias (**arrendamiento *Copy-on-Write***).
- **Pin DMA (`dma_pin_count`)**: Contador que fija un bloque físico para impedir que sea desalojado por LRU o liberado en una reversión mientras el hardware lo lee directamente durante una transferencia desagregada Prefill-Decode (RDMA/NVLink) o descarga (*offload*) al host.
- **Estado recurrente híbrido (`PagedStatePool`)**: Los modelos Mamba/SSM o de atención lineal mantienen un estado oculto recurrente de tamaño fijo en lugar de KV por token. Para soportar reversión de decodificación especulativa o ramificación (*beam/tree*), este estado recurrente también requiere instantáneas y bifurcación CoW.

---

## 2. Problemas que ocurren y cómo los resuelve SynOP

En serving de inferencia en producción, la gestión de la caché KV suele fallar en cuatro puntos críticos:

1. **Desperdicio del 60~80% de VRAM por preasignación contigua**: Reservar un búfer de 32K tokens para una petición que generará solo 128 tokens desploma el tamaño máximo de lote concurrente.
2. **Prefill duplicado del mismo prompt de sistema**: Recalcular desde cero la fase de Prefill para cientos de usuarios que comparten las mismas instrucciones y esquemas de herramientas degrada la latencia al primer token (TTFT).
3. **Contaminación cruzada en cachés de prefijo por solo hashear IDs de token**: Aunque dos peticiones tengan idénticos tokens de texto, si difiere su adaptador LoRA, entrada de imagen/audio (`ModalityHash`) o formato de cuantización KV (`FP8`/`INT4`/`MLA`/`TurboQuant3Bit`/`TurboQuant4Bit`), el resultado es completamente distinto. Reutilizar caché comparando solo tokens introduce **corrupción silenciosa de respuestas**.
4. ***Use-After-Free* durante transferencias asíncronas o reversiones**: Recuperar un bloque sin comprobar pins mientras se transfiere por DMA de un worker Prefill a uno Decode, o al descartar tokens borrador en decodificación especulativa (`truncate_to_tokens`), provoca lecturas inválidas o caídas.

SynOP resuelve estos fallos mediante cuatro mecanismos en `synop-serve`:
- **Separación lógico/física**: Asigna páginas de tamaño fijo bajo demanda combinando tablas `KvPageEntry` de 16 bytes y `PagedKvPool`.
- **Aislamiento con `RadixEdgeKey` de 4 tuplas**: Si cualquiera de `(page_tokens, adapter_slot_id, 32B ModalityHash, quant_fingerprint)` difiere, corta de inmediato la coincidencia de prefijo para bloquear la contaminación cruzada.
- **Prioridad de recuperación OOM en 2 niveles**: Ante presión de memoria, reclama primero la caché inactiva `PrefixRadixCache` (`OOM_PRIORITY = 8`) y protege hasta el último momento el `PagedKvPool` ocupado por secuencias activas (`OOM_PRIORITY = 48`).
- **Pin DMA RAII + reversión diferida**: Bloquea bloques en tránsito mediante `RadixEvictionGuard` y `dma_pin_count`; si ocurre una reversión sobre un bloque pineado, no lo libera de inmediato sino que lo marca con `FLAG_DEFERRED_REWIND` para reciclarlo con seguridad al terminar la transferencia.

---

## 3. Arquitectura principal

:::cards
- **`PagedKvPool` (`core/kv.rs`)** | Grupo de páginas físicas basado en `PagedBlockId` de 4B (`OOM_PRIORITY = 48`). Gestiona 9 formatos `KvQuantKind` (`UnquantizedDense`, `FP8(E4M3/E5M2/FNUZ)`, `INT4(Sym/Asym)`, `MlaCompressedLatent`, **`TurboQuant3Bit` · `TurboQuant4Bit`**), `dma_pin_count` y `ref_count`
- **`PagedKvBlockTable` y `KvPageEntry`** | Entrada de mapeo lógico→físico `#[repr(C)]` de 16B. Soporta `cow_fork()` *zero-copy* y `truncate_to_tokens()` para decodificación especulativa (devuelve `KvRewindReceipt` de 32B)
- **`PrefixRadixCache` (`core/prefix_radix.rs`)** | Árbol de prefijos compartidos basado en `RadixEdgeKey` de 4 tuplas (`OOM_PRIORITY = 8`). Ofrece bifurcación de arrendamiento CoW O(1) por página, `RadixEvictionGuard` y `PrefixCacheMetrics` de 64B
- **Capa extendida de serving (`state_and_online.rs`, `disagg.rs`, `offload_kv.rs`)** | Integra `PagedStatePool` para SSM híbrido, transferencia desagregada Prefill-Decode (`DisaggregatedKvTransferPort`), precarga anticipada desde host (`OffloadedSparseKvPrefetcher`) y despacho multi-LoRA (`MultiLoraBatchDispatcher`)
:::

```mermaid
flowchart TD
    R1["Petición A (adapter 0, mismo prompt de sistema)"]:::copper
    R2["Petición B (adapter 0, mismo prompt de sistema)"]:::copper
    R3["Petición C (adapter 7 LoRA, mismo texto)"]:::copper
    KEY["RadixEdgeKey de 4 tuplas: tokens + adapter_id + mm_hash + quant_fp"]:::teal
    ROOT["Nodo compartido (adapter 0)"]:::teal
    ISO["Nodo aislado (adapter 7)"]:::slate
    B0["Bloque físico #12 (ref_count = 2 compartido)"]:::copper
    B1["Bloque físico #19 (exclusivo petición A)"]:::slate
    B2["Bloque físico #24 (exclusivo petición B)"]:::slate
    B3["Bloque físico #31 (aislado para LoRA petición C)"]:::slate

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

## 4. Diferencia frente a enfoques tradicionales

:::compare
- **Preasignación contigua / caché por hash simple de tokens** | Desperdicia entre el 60% y el 80% de VRAM al reservar `max_seq_len` por petición. Recalcula el prompt de sistema en cada llamada o corre el riesgo de mezclar KV entre peticiones con diferente LoRA, modalidad o precisión al comparar solo IDs de token.
- **`PagedKvPool` + `PrefixRadixCache`** | Asigna bloques de tamaño fijo únicamente para la longitud generada, eliminando la fragmentación externa. Aísla estrictamente inquilino, modalidad y cuantización mediante `RadixEdgeKey` de 4 tuplas y garantiza desalojos y reversiones seguras con `dma_pin_count` y dos niveles de prioridad OOM (`8` vs `48`).
:::

---

## 5. Flujo de ejecución y mapeo en 6 lenguajes de desarrollo

:::steps
1. **Validación del layout de cuantización y huella**: `KvBlockQuantDesc` (48B) verifica que `page_size_tokens` sea potencia de 2 y calcula la huella `quant_fingerprint()` de 32 bits. Al seleccionar `KvBlockQuantDesc::turboquant_3bit()` / `turboquant_4bit()`, valida también la restricción de potencia de 2 en `head_dim` y asigna una huella dedicada con 0 B de metadatos min/max por bloque (`13.824 B` / `17.920 B` por página en `16×8×128`, compresión de `~4,74×` / `~3,66×` frente a FP16), asegurando el aislamiento vía `quant_fingerprint()` para que nunca se mezclen con páginas de prefijo FP16/FP8 existentes.
2. **Consulta de prefijo y bifurcación *zero-copy***: `PrefixRadixCache::match_prefix_and_fork()` desciende por el árbol usando la clave de 4 tuplas `RadixEdgeKey` y, para las páginas coincidentes, enlaza con `FLAG_SHARED_PREFIX` incrementando solo el contador de referencias de `PagedBlockLease` sin copiar KV.
3. **Asignación y confirmación de nuevas páginas**: Solo para el sufijo sin acierto en caché asigna nuevos bloques con `PagedKvPool::alloc_block()` para prefill/decode; cuando una página se llena, la registra en el árbol radix mediante `insert_committed_prefix()`.
4. **Reversión, transferencia desagregada y desalojo OOM**: Si falla un borrador de decodificación especulativa, `truncate_to_tokens()` libera los bloques finales de inmediato (o los difiere tras soltar el pin). En entornos desagregados Prefill-Decode, `DisaggregatedKvTransferPort` mantiene elevado `dma_pin_count` durante el envío; ante presión OOM, `PrefixRadixCache` (`OOM_PRIORITY = 8`) desaloja primero las páginas hoja inactivas con pin igual a 0.
5. **Invocación equivalente en 6 lenguajes**: `PagedKvPool`, `PrefixRadixCache`, `PagedKvBlockTable`, `KvBlockQuantDesc` y `ContinuousBatchScheduler` pueden controlarse de forma idéntica vía C99 ABI (`synop_c_serve.h`) desde **Rust, Python (`synop.serve`), TypeScript (`synop-node`), C99/C++20 (`synop/serve.hpp`), C#/Unity (`SynOP.Serve`) y Java 23 (`rs.synop.serve`)**.
:::

```mermaid
sequenceDiagram
    autonumber
    participant Sched as ContinuousBatchScheduler
    participant Radix as PrefixRadixCache
    participant Table as PagedKvBlockTable
    participant Pool as PagedKvPool

    Sched->>Radix: match_prefix_and_fork(tokens, adapter_id, mm_hash, quant_fp)
    alt Acierto de prefijo (RadixEdgeKey de 4 tuplas idéntico)
        Radix-->>Sched: PrefixMatchResult (matched_leases + node_id)
        Sched->>Table: attach_prefix_leases(matched_leases)
    else Fallo de caché (sufijo nuevo)
        Sched->>Pool: alloc_block()
        Pool-->>Table: append_private_leases(new_leases)
    end
    Sched->>Radix: insert_committed_prefix(page_key, lease)
    Radix->>Pool: mark_prefix_cached(block_id, true)
    Pool-->>Radix: try_reclaim_oom_bytes(target_bytes) [Prioridad OOM 8]
    alt active_seq_refs == 0 y dma_pin_count == 0
        Radix->>Pool: Liberar PagedBlockLease (retorno al pool libre)
    else Pin DMA activo
        Radix-->>Radix: eviction_blocked_by_dma_pin_total += 1
    end
```

---

## 6. Limitaciones actuales y precauciones

- **Alineación a límites de página**: `PrefixRadixCache` confirma y comparte únicamente por **páginas completas de tamaño fijo (`page_size_tokens`)**. El tramo residual (*tail*) final que no completa una página no se comparte y permanece en el bloque exclusivo de cada petición.
- **Backend de transferencia desagregada**: `InProcessKvTransferBackend`, la implementación por defecto en `exec/disagg.rs`, sirve para validar transferencias entre pools dentro de una misma máquina o proceso. Para transferencia KV multi-nodo sobre RDMA o NVLink-over-IB debe conectarse una implementación propia del trait `KvTransferBackend`.
- **Latencia de descarga al host**: Si las páginas descargadas a memoria CPU mediante `OffloadedSparseKvPrefetcher` no se traen por adelantado con `schedule_lookahead_prefetch()`, la latencia PCIe queda expuesta directamente en el siguiente paso de atención.

---

:::details Especificación de implementación (POD de layout fijo, constantes y matriz de tipos clave)

| Símbolo | Tamaño / Valor | Propósito y garantía de layout |
| :--- | :--- | :--- |
| `PagedBlockId` | `4B` | Identificador de página física `u32` `#[repr(transparent)]` dentro de `PagedKvPool` |
| `PageLeaseKind` / `KvQuantKind` | `1B` cada uno | Discriminadores `#[repr(u8)]` de dirección DMA y 9 formatos `KvQuantKind` (`Dense` / `FP8` ×3 / `INT4` ×2 / `MLA` / `TurboQuant3Bit` / `TurboQuant4Bit`) |
| `KvPageEntry` | `16B` | Entrada `#[repr(C)]` de tabla de páginas (`block_id`, `alloc_gen`, `filled_tokens`, `flags`, `swap_slot_id`) |
| `KvRewindReceipt` | `32B` | Recibo de reversión especulativa que rastrea páginas recuperadas al instante y diferidas con `FLAG_DEFERRED_REWIND` |
| `KvBlockQuantDesc` | `48B` | Descriptor `#[repr(C)]` de layout y cuantización que produce `quant_fingerprint()` (incluye constructores `turboquant_3bit` / `turboquant_4bit`) |
| `SeqLayerReady` | `64B` | Notificación POD pura C99 `#[repr(C)]` entregada a `ContinuousBatchScheduler` |
| `PrefixCacheMetrics` | `64B` (`align 8`) | Instantánea con conteos de consultas, tokens con acierto/fallo, desalojos y bloqueos por pin DMA |
| `PrefixRadixCache::OOM_PRIORITY` | `8` | En la escalera de recuperación OOM, reclama con máxima prioridad las páginas de prefijo inactivas |
| `PagedKvPool::OOM_PRIORITY` | `48` | Protege los bloques de secuencias activas hasta concluir la recuperación de prefijos |
| `PagedStatePool` | — | Gestiona instantáneas CoW, reversión y bifurcación de estados recurrentes SSM/atención lineal |
:::
