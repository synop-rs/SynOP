# ¿Qué son `DenseTensor` y el asignador con caché?

:::tldr
- **Objetivo** | Comprender cómo `ComputeContext`, `DenseTensor`, `CachingAllocator` y `PooledBuffer` eliminan las pausas del asignador por paso y habilitan vistas sin copia (*zero-copy*).
- **Pipeline** | `DenseTensor::allocate` -> `CachingAllocator::allocate` -> `PooledBuffer` (cubeta potencia de dos) -> `Drop::drop` -> `recycle`
- **Garantía** | Cubeta y alineación mínimas de 256 bytes, caché de lista libre acotada (`MAX_CACHED_PER_BUCKET = 256`), reutilización RAII sobre cualquier `Arc<dyn HardwareDevice>` y latch `DeviceNumericStatus` sin bloqueos.
:::

---

## 1. La pila de memoria principal en `synop-compute`

Cada paso de entrenamiento o inferencia crea y destruye decenas de tensores de activación de vida corta. Llamar al sistema operativo (`mmap`/`malloc`) o al controlador de GPU (`cuMemAlloc`/`cuMemFree`) para cada tensor convierte la gestión de memoria en el cuello de botella dominante.

SynOP separa la propiedad del dispositivo, el agrupamiento de bloques y los metadatos del tensor en cuatro tipos cooperantes. Juntos mantienen los bucles críticos libres de asignaciones en el controlador a través de backends CPU, CUDA, ROCm, Metal, Vulkan y TPU.

:::cards
@card [CONTEXT] `ComputeContext`
Posee el handle del dispositivo, un `ExecutionStream` dedicado, `CachingAllocator`, `kernel_cache` multi-IR y el latch `DeviceNumericStatus` sin bloqueos. Guarda servicios de fabricantes en un `ServiceInitMap` abierto indexado por `TypeId` sin campos acoplados a ningún fabricante.

@card [POOL] `CachingAllocator`
Mantiene listas libres por clases de tamaño potencia de dos (`HashMap<usize, Vec<Box<dyn DeviceBuffer>>>`) sobre cualquier `Arc<dyn HardwareDevice>`. Registra `cache_hits`, `cache_misses`, `live_bytes` y `cached_bytes` con atómicos relajados.

@card [RAII] `PooledBuffer`
Envuelve un `Box<dyn DeviceBuffer>` asignado junto con su `logical_len`, su `bucket_len` redondeado y `Arc<CachingAllocator>`. En `Drop`, devuelve el bloque físico a la lista libre en lugar de llamar a la API de liberación del controlador.

@card [TENSOR] `DenseTensor`
Empareja `TensorMetaSpec`, `strides: [i64; 8]` de 8 carriles, `ScalarDType` y `StorageFormat` con `storage: Arc<PooledBuffer>`. Admite búferes opcionales `quant_scales` residentes en dispositivo para formatos cuantizados por bloques como `NVFP4`, `MXFP4`, `NF4` y `AWQ`.
:::

```mermaid
flowchart TD
    subgraph API["Capa de tensores y ops (synop-compute)"]
        CTX["ComputeContext<br/>stream + kernel_cache + ServiceInitMap"]:::copper
        TENS["DenseTensor<br/>meta + strides[8] + Arc&lt;PooledBuffer&gt;"]:::copper
        VIEW["DenseTensor::reshape()<br/>Zero-Copy Arc::clone(&amp;storage)"]:::copper
    end

    subgraph POOL["Asignador de bloques con caché L1 (allocator.rs)"]
        BUCKET["bucket_size(bytes)<br/>bytes.max(256).next_power_of_two()"]:::teal
        FREELIST["free_buckets HashMap&lt;usize, Vec&lt;Box&lt;dyn DeviceBuffer&gt;&gt;&gt;<br/>Límite: 256 bloques por cubeta"]:::teal
        PB["PooledBuffer (RAII)<br/>logical_len + bucket_len + recicla en Drop"]:::teal
    end

    subgraph HAL["Frontera de dispositivo synop-hal"]
        DEV["Arc&lt;dyn HardwareDevice&gt;<br/>CPU / CUDA / ROCm / Metal / Vulkan / TPU"]
        STAT["DeviceNumericStatus<br/>Latch AtomicU32 de 4B para NaN / +Inf / -Inf"]
    end

    CTX --> TENS
    TENS --> VIEW
    TENS --> BUCKET --> FREELIST
    FREELIST -->|"Acierto de caché"| PB
    FREELIST -->|"Fallo de caché"| DEV --> PB
    PB -->|"Drop::drop"| FREELIST
    CTX --> STAT
```

---

## 2. Por qué `malloc` y `cudaMalloc` por paso arruinan el rendimiento

Los asignadores de controladores están diseñados para solicitudes infrecuentes y de grano grueso. En GPUs, `cuMemAlloc` y `cuMemFree` suelen serializar flujos de comandos o disparar actualizaciones de tablas de páginas en modo kernel.

Incluso en CPU, asignar búferes de varios megabytes en cada paso provoca fallos de página y rotación del TLB. Un pool con caché en potencias de dos paga ese costo del controlador una sola vez durante el calentamiento y atiende los pasos posteriores extrayendo un bloque de la cubeta.

:::compare
@col bad `malloc` / `cuMemAlloc` directo en cada paso
- Provoca fallos de página del SO o sincronización del controlador de GPU en cada tensor de activación temporal.
- Las formas variables de los tensores fragmentan la memoria del dispositivo en huecos inutilizables en ejecuciones largas.
- Soltar un tensor devuelve inmediatamente la VRAM al controlador, forzando su reasignación en el siguiente paso.
- Codificar asignadores específicos ata el código tensorial a un único SDK de GPU.

@col good `CachingAllocator` + `PooledBuffer` de SynOP
- Redondea cada solicitud con `bytes.max(256).next_power_of_two()` e impone `align.max(256)`.
- Reutiliza bloques liberados en tiempo O(1) de extracción de mapa hash con contadores atómicos relajados de aciertos/fallos.
- Limita la retención a `MAX_CACHED_PER_BUCKET = 256`; `empty_cache()` libera la VRAM bajo demanda.
- Funciona de manera idéntica sobre cualquier `Arc<dyn HardwareDevice>` mediante el trait `DeviceBuffer`.
:::

---

## 3. Ciclo de vida: acierto, fallo, vista sin copia y reciclaje

Cuando `DenseTensor::allocate` solicita `bytes`, `CachingAllocator` calcula el tamaño de cubeta objetivo y bloquea `free_buckets` solo el tiempo necesario para extraer un bloque. Si la cubeta está vacía, llama una sola vez a `device.allocate(bucket, eff_align, AllocHint::device_local())`.

`PooledBuffer` expone solo `logical_len` a los llamadores a través de `byte_len()`, `as_host_slice()` y `as_host_slice_mut()`. Mientras tanto, `bucket_len` permanece registrado para que `recycle()` devuelva el bloque exactamente a la clase de tamaño de la que provino.

```mermaid
sequenceDiagram
    autonumber
    participant Op as Kernel / Op de capa
    participant Tensor as DenseTensor
    participant Alloc as CachingAllocator
    participant Pool as free_buckets[bucket]
    participant Dev as HardwareDevice

    Op->>Tensor: DenseTensor::allocate(ctx, dims, dtype)
    Tensor->>Alloc: allocate(byte_len, 256)
    Alloc->>Pool: pop(bytes.max(256).next_power_of_two())
    alt Fallo de caché (calentamiento)
        Pool-->>Alloc: None
        Alloc->>Dev: allocate(bucket, eff_align, device_local)
        Dev-->>Alloc: Box&lt;dyn DeviceBuffer&gt;
    else Acierto de caché (estado estable)
        Pool-->>Alloc: Some(Box&lt;dyn DeviceBuffer&gt;)
    end
    Alloc-->>Tensor: Arc&lt;PooledBuffer&gt; (live_bytes += bucket)
    Op->>Tensor: t.reshape(new_dims)
    Tensor-->>Op: Nuevo DenseTensor compartiendo Arc&lt;PooledBuffer&gt; (0 asignaciones)
    Note over Op,Pool: Cuando cae el último Arc&lt;PooledBuffer&gt;:
    Op->>Alloc: PooledBuffer::drop() -&gt; recycle(bucket_len, buf)
    Alloc->>Pool: push(buf) si len &lt; 256 (si no, devuelve al controlador)
```

---

## 4. Strides, vistas sin copia y disposición de memoria

La forma lógica de un tensor y su búfer físico están desacoplados. `DenseTensor` almacena `meta: TensorMetaSpec` y un arreglo de tamaño fijo `strides: [i64; 8]` junto a su almacenamiento con conteo de referencias `storage: Arc<PooledBuffer>`.

Llamar a `reshape(&self, new_dims)` verifica que el número de elementos coincida con `self.numel` y calcula nuevos strides contiguos. Devuelve un nuevo `DenseTensor` que retiene `Arc::clone(&self.storage)` y clona cualquier handle `quant_scales`, ejecutando cero asignaciones en dispositivo y cero copias de bytes.

:::steps
#### 1. Validar dimensiones y tamaño en bytes
`TensorShapeSpec::from_concrete(dims)` rechaza formas inválidas, y la multiplicación comprobada protege frente a desbordamientos de `numel` y `byte_len`.

#### 2. Calcular la cubeta potencia de dos y la alineación efectiva
`CachingAllocator::bucket_size` asigna cada solicitud a al menos `256` bytes y redondea hacia arriba mediante `next_power_of_two()`, con `eff_align = align.max(256)`.

#### 3. Compartir almacenamiento para vistas y clones sin copia
Tanto `DenseTensor::clone()` como `DenseTensor::reshape()` incrementan el contador de referencias de `Arc<PooledBuffer>` en lugar de duplicar la memoria del dispositivo.

#### 4. Recuperar de forma determinista con RAII y latches por paso
Soltar la vista final recicla el bloque automáticamente sin bloquear la ejecución. Por separado, `DeviceNumericStatus` registra `NaN`/`+Inf`/`-Inf` en un latch `AtomicU32` de 4 bytes que se inspecciona una vez por paso mediante `check_and_clear`.
:::

---

## 5. Referencia de constantes clave y tipos

:::details Matriz de `CachingAllocator`, `PooledBuffer`, `ComputeContext` y `DenseTensor`
| Símbolo | Ubicación | Regla / Campo clave |
| :--- | :--- | :--- |
| `MIN_BUCKET_BYTES` | `allocator.rs` | Clase de tamaño mínima de `256` bytes para todas las asignaciones del pool. |
| `MAX_CACHED_PER_BUCKET` | `allocator.rs` | Máximo de `256` búferes inactivos retenidos por cada cubeta potencia de dos. |
| `CachingAllocator::empty_cache()` | `allocator.rs` | Limpia `free_buckets` y reinicia `cached_bytes` a `0`, liberando memoria hacia el controlador. |
| `PooledBuffer` | `allocator.rs` | Implementa `DeviceBuffer`; expone `logical_len` mientras recicla `bucket_len` en `Drop`. |
| `ComputeContext::init_services` | `tensor.rs` | `HashMap` inmutable indexado por `TypeId` para servicios de fabricante/OOT sin bloqueos en la ruta crítica. |
| `ComputeContext::kernel_cache` | `tensor.rs` | `RwLock<HashMap<(&'static str, u8), Arc<dyn CompiledKernel>>>` para NVRTC, HIPRTC, MSL y SPIR-V. |
| `DeviceNumericStatus` | `tensor.rs` | Latch `AtomicU32` de 4 bytes: bit 31 `NaN`, bit 30 `+Inf`, bit 29 `-Inf`, bits 0..28 `op_tag`. |
| `DenseTensor::reshape()` | `tensor.rs` | Vista sin copia que valida `numel == self.numel` y comparte `Arc<PooledBuffer>`. |
| `DenseTensor::quant_scales` | `tensor.rs` | `Option<Arc<PooledBuffer>>` opcional con escalas separadas para formatos cuantizados por bloques. |
:::
