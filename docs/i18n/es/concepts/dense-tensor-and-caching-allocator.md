# `DenseTensor` y el asignador en caché (`CachingAllocator`)

:::tldr
- **Problema que resuelve** | La sobrecarga de sincronización del controlador y fallos de página provocada por llamadas repetidas a `malloc`/`cuMemAlloc` en cada paso, además del coste de copiar memoria al cambiar la forma de un tensor.
- **Ruta de ejecución** | `DenseTensor::allocate` -> consulta en cubeta (*bucket*) potencia de `2` -> `PooledBuffer` (devolución automática `RAII`) -> vista *zero-copy* basada en `Arc` durante `reshape`
- **Coste en ejecución** | Tamaño y alineación mínima de cubeta `256 B`, límite de retención de `256` bloques por cubeta; `reshape`/`clone` realizan `0` asignaciones y `0` copias de bytes.
:::

---

## 1. Términos clave que conviene conocer

A continuación definimos con precisión los términos de memoria y tensores utilizados en este documento.

- **Asignador de memoria (*Allocator*)**: capa que solicita memoria al sistema operativo (`malloc`/`mmap`) o al controlador GPU (`cuMemAlloc`) cuando el programa la necesita y la devuelve al terminar. Repetir asignaciones y liberaciones directas en GPU serializa el flujo de comandos y desploma el rendimiento.
- **Agrupación por cubetas (*Bucket Pooling*)**: técnica que, en lugar de reservar el tamaño exacto solicitado, lo redondea hacia arriba a clases de tamaño fijas (en SynOP, potencias de `2` a partir de `256 B`: `256`, `512`, `1024`, ...) para guardar y reutilizar bloques en listas por tamaño.
- **Fragmentación de memoria**: fenómeno por el cual la suma total de memoria libre es suficiente, pero está troceada en tamaños irregulares y no existe un espacio contiguo capaz de alojar un tensor grande.
- **Fallo de página (*Page Fault*) y `TLB`**: un **fallo de página** es la pausa en que incurre el sistema operativo al vincular memoria física real la primera vez que se escribe en una dirección virtual recién asignada. La **`TLB` (Translation Lookaside Buffer)** es una caché hardware de la CPU que acelera la traducción de direcciones virtuales a físicas; asignar y liberar búferes nuevos constantemente reduce su tasa de acierto.
- **Alineación de memoria (*Alignment*)**: regla que coloca la dirección inicial de un búfer en un múltiplo como `256` bytes. Los motores DMA y los kernels SIMD/TensorCore de la GPU operan al máximo ancho de banda cuando los datos están alineados.
- **Paso (*Stride*) y vista *zero-copy***: el **stride** es el arreglo que indica cuántos elementos saltar en memoria para avanzar una posición en cada dimensión del tensor. Una **vista *zero-copy*** es un tensor que comparte el mismo búfer físico recalculando solo `shape` y `strides`, sin copiar los datos.
- **`RAII` y conteo de referencias (`Arc`)**: **`RAII`** libera automáticamente el recurso al finalizar la vida del objeto (`Drop`). **`Arc` (Atomic Reference Counted)** permite que varios tensores compartan un mismo búfer físico llevando un conteo seguro entre hilos y devolviendo el bloque únicamente cuando se suelta la última referencia.

---

## 2. El problema y cómo lo resuelve SynOP

En cada paso de entrenamiento o inferencia se crean y destruyen decenas de tensores temporales de activación. Si cada uno solicita y libera memoria directamente al sistema operativo o al controlador GPU, el coste de gestión (fallos de página, reemplazo en `TLB`, sincronización de controlador y fragmentación) puede superar al tiempo de ejecución de los propios kernels.

SynOP separa cuatro responsabilidades dentro de `synop-compute`: propiedad del dispositivo (`ComputeContext`), pool de memoria (`CachingAllocator`), envoltura de reciclaje automático (`PooledBuffer`) y metadatos del tensor (`DenseTensor`).

1. **Eliminar llamadas al controlador tras el calentamiento**: extrae y reutiliza inmediatamente búferes liberados desde listas libres potencia de `2`.
2. **Límite de retención y liberación explícita**: acota a `256` el número de búferes inactivos por cubeta y permite devolverlos al controlador mediante `empty_cache()`.
3. **Eliminar copias al cambiar de forma**: separa el búfer físico (`Arc<PooledBuffer>`) de los metadatos lógicos (`shape`, `strides`) en `DenseTensor` para lograr `0` copias en `reshape()` y `clone()`.

---

## 3. Arquitectura principal

:::cards
@card [Contexto] `ComputeContext`
Posee el handle del dispositivo, el flujo de ejecución dedicado (`ExecutionStream`), `CachingAllocator`, la caché de kernels compilados y la bandera de fallo de `4 B` (`DeviceNumericStatus`). Los servicios específicos del proveedor se guardan en un mapa por clave `TypeId` para evitar que el núcleo tensorial dependa de un SDK concreto.

@card [Pool de memoria] `CachingAllocator`
Gestiona listas libres por potencias de `2` sobre cualquier `Arc<dyn HardwareDevice>`. Contabiliza `cache_hits`, `cache_misses`, `live_bytes` y `cached_bytes` con contadores atómicos.

@card [Envoltura de reciclaje] `PooledBuffer`
Guarda el `DeviceBuffer` real junto con `logical_len` (solicitado por el invocador) y `bucket_len` (redondeado). Al ejecutarse `Drop`, en vez de llamar a la API de liberación del controlador, devuelve el bloque a la cubeta `bucket_len`.

@card [Tensor] `DenseTensor`
Empareja metadatos de forma, `strides: [i64; 8]` de rango fijo hasta `8`, tipo escalar (`ScalarDType`) y formato de almacenamiento (`StorageFormat`) con `storage: Arc<PooledBuffer>`. También admite un búfer opcional `quant_scales` para formatos cuantizados como `NVFP4`, `MXFP4`, `NF4` y `AWQ`.
:::

```mermaid
flowchart TD
    subgraph API["Capa de tensores y operaciones (synop-compute)"]
        CTX["ComputeContext<br/>flujo · caché de kernels · mapa de servicios"]:::copper
        TENS["DenseTensor<br/>shape · strides[8] · Arc&lt;PooledBuffer&gt;"]:::copper
        VIEW["DenseTensor::reshape()<br/>Vista zero-copy (búfer compartido)"]:::copper
    end

    subgraph POOL["Asignador de bloques en caché (allocator.rs)"]
        BUCKET["Cálculo de cubeta<br/>siguiente potencia de 2 de max(bytes, 256)"]:::teal
        FREELIST["Lista libre free_buckets<br/>límite de 256 por cubeta"]:::teal
        PB["PooledBuffer (RAII)<br/>logical_len / bucket_len · devuelve en Drop"]:::teal
    end

    subgraph HAL["Frontera de dispositivo synop-hal"]
        DEV["Arc&lt;dyn HardwareDevice&gt;<br/>CPU · CUDA · ROCm · Metal · Vulkan · TPU"]
        STAT["DeviceNumericStatus<br/>Bandera de fallo 4 B NaN / +Inf / -Inf"]
    end

    CTX --> TENS
    TENS --> VIEW
    TENS --> BUCKET --> FREELIST
    FREELIST -->|"acierto (reutiliza)"| PB
    FREELIST -->|"fallo (nueva asignación)"| DEV --> PB
    PB -->|"reciclaje automático en Drop"| FREELIST
    CTX --> STAT
```

---

## 4. Diferencia frente al enfoque tradicional

:::compare
@col bad `malloc` / `cuMemAlloc` directo en cada paso
- Cada tensor temporal de activación repite fallos de página o sincronizaciones del controlador GPU.
- Tamaños de petición irregulares fragmentan la memoria durante ejecuciones prolongadas.
- Un búfer recién devuelto al controlador vuelve a solicitarse con el mismo tamaño en el paso siguiente.
- Depender directamente de APIs de memoria de un proveedor dificulta migrar a otros backends hardware.

@col good SynOP `CachingAllocator` + `PooledBuffer`
- Redondea las solicitudes con `bytes.max(256).next_power_of_two()` y garantiza alineación `align.max(256)`.
- Reutiliza bloques liberados desde un mapa hash en O(1) y rastrea aciertos/fallos con contadores atómicos.
- Limita la retención a `256` bloques por cubeta y permite devolver memoria inactiva al controlador con `empty_cache()`.
- Funciona igual sobre CPU, CUDA, ROCm, Metal, Vulkan y TPU gracias a la interfaz común `DeviceBuffer`.
:::

---

## 5. Ciclo de vida del búfer y vista *zero-copy*

Cuando `DenseTensor::allocate` pide un tamaño en bytes, `CachingAllocator` calcula `bucket_size` y toma el bloqueo solo para extraer de esa cubeta. Si está vacía, solicita una sola asignación al dispositivo y devuelve un `PooledBuffer` que expone únicamente `logical_len`.

```mermaid
sequenceDiagram
    autonumber
    participant Op as Kernel / capa
    participant Tensor as DenseTensor
    participant Alloc as CachingAllocator
    participant Pool as free_buckets[bucket]
    participant Dev as HardwareDevice

    Op->>Tensor: DenseTensor::allocate(ctx, dims, dtype)
    Tensor->>Alloc: allocate(byte_len, 256)
    Alloc->>Pool: pop(bucket_size)
    alt Fallo de caché (calentamiento inicial)
        Pool-->>Alloc: None
        Alloc->>Dev: allocate(bucket, eff_align, device_local)
        Dev-->>Alloc: Box&lt;dyn DeviceBuffer&gt;
    else Acierto de caché (estado estable)
        Pool-->>Alloc: Some(Box&lt;dyn DeviceBuffer&gt;)
    end
    Alloc-->>Tensor: Arc&lt;PooledBuffer&gt; (live_bytes += bucket)
    Op->>Tensor: t.reshape(new_dims)
    Tensor-->>Op: Nuevo DenseTensor compartiendo Arc (0 asignaciones · 0 copias)
    Note over Op,Pool: Al liberar el último Arc&lt;PooledBuffer&gt;:
    Op->>Alloc: PooledBuffer::drop() -> recycle(bucket_len, buf)
    Alloc->>Pool: Si retenidos < 256 hace push (si supera, libera al controlador)
```

:::steps
#### 1. Comprobar desbordamiento en dimensiones y bytes
`TensorShapeSpec::from_concrete(dims)` rechaza formas inválidas y la multiplicación verificada (*checked*) impide desbordamientos al calcular el número de elementos (`numel`) y el tamaño en bytes.

#### 2. Calcular la cubeta potencia de `2` y la alineación de `256 B`
Toda petición se redondea a la siguiente potencia de `2` con mínimo `256 B`, y la dirección inicial se alinea a `align.max(256)`.

#### 3. Compartir almacenamiento en vistas y clones *zero-copy*
`reshape()` verifica que `numel` no cambie, recalcula únicamente los nuevos *strides* contiguos y comparte `Arc::clone(&self.storage)` y `quant_scales` con `0` asignaciones y `0` copias.

#### 4. Reciclar automáticamente al soltar la última referencia
Cuando el contador de referencias de `Arc` llega a `0`, `PooledBuffer::drop()` devuelve el bloque a su cubeta `bucket_len`.
:::

---

## 6. Limitaciones y precauciones actuales

- **Fragmentación interna**: al redondear hacia arriba a potencias de `2`, pedir `1.1 MB` ocupa una cubeta de `2 MB` (sobrecarga siempre inferior a 2×).
- **Momento de devolución de memoria inactiva**: se retienen hasta `256` búferes por cubeta. Si se necesita ceder memoria GPU inmediatamente a otro proceso, debe invocarse `empty_cache()` explícitamente.
- **Número máximo de dimensiones**: el arreglo fijo `strides` en `DenseTensor` es `[i64; 8]`, por lo que representa tensores de hasta `8` dimensiones.

---

:::details Especificación de implementación (`CachingAllocator` · `PooledBuffer` · `ComputeContext` · `DenseTensor`)
| Símbolo | Ubicación | Regla / campo principal |
| :--- | :--- | :--- |
| `MIN_BUCKET_BYTES` | `allocator.rs` | Tamaño mínimo de cubeta y base de alineación (`256` bytes). |
| `MAX_CACHED_PER_BUCKET` | `allocator.rs` | Límite de búferes inactivos retenidos por clase de tamaño (`256`). |
| `CachingAllocator::empty_cache()` | `allocator.rs` | Vacía `free_buckets`, reinicia `cached_bytes` a `0` y devuelve memoria al controlador. |
| `PooledBuffer` | `allocator.rs` | Expone `logical_len` hacia fuera y recicla según `bucket_len` en `Drop`. |
| `ComputeContext::init_services` | `tensor.rs` | `HashMap` inmutable indexado por `TypeId` para consulta sin bloqueo de servicios del proveedor/OOT. |
| `ComputeContext::kernel_cache` | `tensor.rs` | `RwLock<HashMap<(&'static str, u8), Arc<dyn CompiledKernel>>>` para NVRTC, HIPRTC, MSL y SPIR-V. |
| `DeviceNumericStatus` | `tensor.rs` | Bandera de fallo `AtomicU32` de `4 B` (bit 31 `NaN`, bit 30 `+Inf`, bit 29 `-Inf`, bits 0..28 `op_tag`). |
| `DenseTensor::reshape()` | `tensor.rs` | Valida `numel == self.numel` y devuelve vista *zero-copy* compartiendo `Arc<PooledBuffer>`. |
| `DenseTensor::quant_scales` | `tensor.rs` | Búfer separado de escalas para formatos cuantizados por bloques (`Option<Arc<PooledBuffer>>`). |
:::
