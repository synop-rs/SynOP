# Checkpoints cero-pickle: Safetensors v1 y GGUF v3

:::tldr
- **Problema que resuelve** | Los checkpoints `.pt`/`.bin` de PyTorch contienen bytecode de la máquina virtual Python `pickle`, de modo que cargar los pesos de un modelo puede ejecutar código arbitrario (RCE). Además, copiar decenas de GB de pesos a memoria heap dispara el tiempo de carga y el consumo de RAM.
- **Diseño unificado** | `synop-io` implementa analizadores y escritores de **Safetensors v1** y **GGUF v3** en Rust puro, sin dependencias externas ni intérpretes de scripts. Mapea los archivos mediante POSIX `mmap` de solo lectura (`PROT_READ | MAP_PRIVATE`) y verifica estrictamente los límites de cabecera, la alineación y los desplazamientos.
- **Soporte de ejecución e idiomas** | 0 opcodes ejecutables de deserialización, exposición de slices `&[u8]` *zero-copy* (`GgufFile::tensor_bytes`), separación entre la capa de validación de formato y la seguridad numérica en ejecución (`DeviceNumericStatus`), y paridad en **6 lenguajes de desarrollo: Rust, Python, TypeScript, C99/C++20, C#/Unity y Java 23**.
:::

---

## 1. Términos clave previos

- **Ataque de deserialización `pickle` (ejecución arbitraria de código)**: `pickle` en Python no es un formato de datos simple, sino una máquina virtual basada en pila. Cuando `torch.load()` lee un archivo `.pt`/`.bin` no confiable, pueden ejecutarse instrucciones como `REDUCE` o `GLOBAL` antes de cargar los pesos, permitiendo invocar comandos de shell u otro código arbitrario.
- **Mapeo en memoria (`mmap`)**: En lugar de copiar todo el archivo de disco al heap mediante `read()`, lo vincula al espacio de direcciones virtual del sistema operativo para leer bajo demanda únicamente las páginas necesarias. Abrir con `PROT_READ | MAP_PRIVATE` protege el archivo original de modificaciones accidentales y permite compartir directamente la caché de páginas del SO.
- **Slice *zero-copy* (`&[u8]`)**: Devuelve una vista de bytes tras validar únicamente el desplazamiento y la longitud dentro del área mapeada. Evita copias temporales innecesarias al cargar pesos de varios GB y minimiza la latencia de arranque.
- **Alineación de memoria (*Alignment*, p. ej., 32 bytes)**: Regla que ajusta el desplazamiento inicial de los datos de cada tensor a un múltiplo de bytes (por defecto `32` bytes en GGUF) para que SIMD (`AVX2`/`NEON`) o DMA de GPU lean de forma eficiente.
- **Superbloque de cuantización (*Super-block*)**: Layout binario de tamaño fijo que empaqueta `256` elementos junto con escalas y puntos cero, como en los formatos `Q4_K`/`Q5_K`/`Q6_K`/`IQ2_XXS` de GGUF.

---

## 2. Problemas que ocurren y cómo los resuelve SynOP

Los cargadores de pesos de modelos suelen fallar en producción por tres motivos:

1. **Riesgo de seguridad en checkpoints comunitarios**: Los archivos `.pt`/`.bin` descargados de repositorios como Hugging Face pueden ocultar cargas útiles maliciosas en `pickle`. Opciones paliativas como `weights_only=True` fallan con facilidad en versiones antiguas o clases personalizadas.
2. **Corrupción de memoria por cabeceras binarias maliciosas o dañadas**: Archivos truncados, desbordamientos de longitud `u64`, desplazamientos invertidos (`start > end`), cadenas UTF-8 inválidas o slices no divisibles por el tamaño del `dtype` (p. ej., un `F32` de 5 bytes) provocan caídas del parser o malas interpretaciones de bits.
3. **Confusión entre carga y validación numérica**: Si un parser sobrescribe silenciosamente `NaN`/`Inf` con `0`, oculta anomalías del modelo original o daños por cuantización, haciendo imposible la depuración.

SynOP resuelve esto mediante la capa de análisis declarativo de `synop-io`:
- **Eliminación total de rutas de ejecución de código**: Solo analiza de forma nativa Safetensors v1 y GGUF v3, que contienen únicamente metadatos declarativos (nombre, forma, dtype, desplazamiento) y bytes numéricos crudos.
- **Validación estricta de límites sin dependencias**: Con un analizador descendente recursivo propio `JsonCursor` (`safetensors.rs`) y lector binario (`gguf.rs`) sin crates JSON externos, valida cada longitud, desplazamiento, alineación y etiqueta, devolviendo `IoError::InvalidFormat` de inmediato ante cualquier infracción.
- **Separación de responsabilidades**: `synop-io` preserva los bits crudos y garantiza únicamente la integridad del formato; la verificación explícita `is_finite()` corresponde al pipeline de conversión de `synop-translate`, y la detección de `NaN`/`Inf` en tiempo de ejecución recae en el latch de 4 bytes `DeviceNumericStatus` de `synop-compute`.

---

## 3. Arquitectura principal

:::cards
- **`MmapFile` (`synop-io/src/mmap.rs`)** | Mapeo de solo lectura POSIX `mmap(PROT_READ, MAP_PRIVATE)` sin crates externos (fallback a lectura de archivo en plataformas no-Unix). Expone checkpoints de varios GB sin copias en heap
- **Safetensors v1 (`safetensors.rs`)** | Análisis y escritura (`serialize_safetensors_with_metadata`, `load_safetensors`) de longitud LE de 8B + JSON UTF-8 (`JsonCursor`) + payload crudo. Valida múltiplos de byte `% 4` para `F32` y `% 2` para `BF16`/`F16`
- **GGUF v3 (`gguf.rs`)** | Análisis (`GgufFile`) y generación (`GgufWriter`) de magia `b"GGUF"`, versiones `2`/`3`, etiquetas de metadatos KV (`0`~`12`), `general.alignment` (`32B` por defecto) y tensores cuantizados (`Q4_0`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ2_XXS`)
- **Integración con la frontera de seguridad numérica** | `synop-io` preserva los bits crudos → `synop-translate` verifica `is_finite()` al traducir → `DeviceNumericStatus` (`AtomicU32` de 4B) captura `NaN`/`Inf` en ejecución
:::

```mermaid
flowchart TD
    ST["Safetensors v1 (.safetensors): longitud 8B + JSON + payload"]:::copper
    GG["GGUF v3 (.gguf): magia GGUF + KV + tabla de tensores + alineación 32B"]:::copper
    MM["MmapFile::open() (PROT_READ | MAP_PRIVATE)"]:::teal
    SC["deserialize_safetensors(): JsonCursor + validación de límites y alineación"]:::teal
    GC["GgufFile::parse(): magia/versión + general.alignment(32B)"]:::teal
    DT["Carga en DenseTensor (vista de slice zero-copy)"]:::copper
    TR["synop-translate: comprobación is_finite() en config y pesos"]:::slate
    LAT["DeviceNumericStatus (4B): latch NaN/Inf en ejecución"]:::slate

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

## 4. Diferencia frente a enfoques tradicionales

:::compare
- **`pickle` de Python / `torch.load`** | Incluye una máquina virtual de bytecode (`REDUCE`, `GLOBAL`) capaz de ejecutar código arbitrario al cargar. Requiere el runtime de Python y reconstrucción opaca de objetos, con alto riesgo de incidentes de seguridad al abrir checkpoints comunitarios.
- **`synop-io` en Rust puro (Safetensors v1 y GGUF v3)** | Tiene 0 opcodes ejecutables y ninguna dependencia de crates externos. Sobre el mapeo de solo lectura `MmapFile`, rechaza de inmediato con `IoError::InvalidFormat` archivos truncados, errores UTF-8, desbordamientos, desplazamientos invertidos y slices desalineados.
:::

---

## 5. Flujo de ejecución y mapeo en 6 lenguajes de desarrollo

:::steps
1. **Mapeo de solo lectura**: Abre el archivo con `load_safetensors()` o `MmapFile::open()` y lo conecta a la caché de páginas del SO con `PROT_READ | MAP_PRIVATE`.
2. **Validación de cabecera Safetensors v1**: Confirma que el archivo tenga al menos `8` bytes, que `8 + header_len <= bytes.len()` y que la cabecera sea JSON UTF-8 válido; luego verifica `dtype`, `shape`, `data_offsets` (`off.len() == 2`, `off[0] <= off[1]`, `end <= payload.len()`) y la divisibilidad en bytes de cada tensor.
3. **Validación de cabecera y alineación GGUF v3**: Comprueba la magia `b"GGUF"` y versión (`2` o `3`), etiquetas de metadatos (`0`~`12`), `numel` con `saturating_mul` y desplazamiento redondeado con `general.alignment` (`32B` por defecto, `data_section_offset <= raw.len()`), devolviendo slices *zero-copy* mediante `tensor_bytes()`.
4. **Mapeo de cuantización/precisión y entrega a ejecución**: Identifica con `ggml_type_to_storage_format()` si se trata de `Dense` (`F32`/`F16`/`BF16`) o bloques cuantizados (`Q4_0`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ2_XXS`), carga el tensor en el dispositivo y delega las comprobaciones de finitud a las capas de traducción y ejecución.
5. **Invocación equivalente en 6 lenguajes**: El análisis/serialización de checkpoints y el cargador de datos (`ParallelDataLoader`) son invocables por igual vía C99 ABI (`synop_c_io.h`) desde **Rust, Python (`synop.io`), TypeScript (`synop-node`), C99/C++20 (`synop/io.hpp`), C#/Unity (`SynOP.Io`) y Java 23 (`rs.synop.io`)**.
:::

---

## 6. Limitaciones actuales y precauciones

- **Alcance de formatos soportados**: El analizador cero-pickle de `synop-io` se concentra en los formatos oficiales Safetensors v1 y GGUF v2/v3. Los archivos heredados `.pt`/`.bin` (pickle) de PyTorch no se leen directamente; la política base consiste en convertirlos primero a Safetensors seguro mediante el pipeline de `synop-translate`.
- **Fallback de `mmap` en no-Unix**: En sistemas Unix utiliza `mmap` nativo `PROT_READ | MAP_PRIVATE`, pero en destinos no-Unix recurre a un búfer estándar de lectura de archivo que consume memoria heap al cargar checkpoints grandes.
- **Tratamiento de `F16` crudo**: En Safetensors v1, `F32` y `BF16` siguen rutas nativas de carga, mientras que `F16` puede pasar por la ruta de decodificación `F16::from_bits().to_f32()` según la plataforma.

---

:::details Especificación de implementación (especificación binaria de Safetensors v1 y GGUF v3)

| Formato | Campo / Tipo | Constante / Regla de validación | Tratamiento en SynOP |
| :--- | :--- | :--- | :--- |
| Safetensors v1 | Prefijo de cabecera | `u64` LE de `8B` | Rechazo inmediato si `< 8B` o `8 + header_len > bytes.len()` |
| Safetensors v1 | Cuerpo de cabecera | Objeto JSON UTF-8 | Análisis `JsonCursor` sin dependencias (omite `"__metadata__"`) |
| Safetensors v1 | Entrada de tensor | `dtype`, `shape`, `data_offsets` | `off.len() == 2`, `off[0] <= off[1]`, `end <= payload.len()` |
| Safetensors v1 | `F32` / `BF16` / `F16` | Longitud `% 4 == 0` / `% 2 == 0` | `IoError::InvalidFormat` si no coincide el múltiplo de byte |
| GGUF v3 | Magia / Versión | `b"GGUF"`, versión `2` o `3` | `IoError::InvalidFormat` ante discrepancia |
| GGUF v3 | Alineación | `general.alignment` (`32B` por defecto) | `data_section_offset = r.pos.div_ceil(alignment) * alignment` |
| GGUF v3 | `GGML_TYPE_F32` / `F16` / `BF16` | Etiquetas `0`, `1`, `30` | Mapeo a `StorageFormat::Dense` |
| GGUF v3 | `GGML_TYPE_Q4_0` / `Q8_0` | Etiquetas `2`, `8` (`32` elem/bloque) | `18B` (`Q4_0`), `34B` (`Q8_0`) por bloque |
| GGUF v3 | `GGML_TYPE_Q4_K` / `Q5_K` / `Q6_K` | Etiquetas `12`, `13`, `14` (`256` elem/bloque) | `144B` / `176B` / `210B` por superbloque |
| GGUF v3 | `GGML_TYPE_IQ2_XXS` | Etiqueta `16` (`256` elem/bloque) | `66B` por superbloque, `QuantScheme::GgufIq2Xxs` |
:::
