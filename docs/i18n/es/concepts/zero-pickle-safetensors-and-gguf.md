# Checkpoints sin Pickle: Safetensors v1 y GGUF v3

:::tldr
- **Objetivo** | Comprender por qué `pickle`/`torch.load` de Python ejecuta código arbitrario al cargar y cómo `synop-io` analiza cabeceras Safetensors v1 y GGUF v3 en Rust puro con comprobaciones estrictas de límites y alineación.
- **Pipeline** | `MmapFile::open` (`MAP_PRIVATE | PROT_READ`) -> comprobación de longitud de cabecera / firma mágica / versión -> validación de límites y alineación -> slice sin copia o carga a `DenseTensor`
- **Garantía** | Cero dependencias externas en `synop-io`, cero opcodes ejecutables de deserialización, análisis `mmap` de solo lectura y separación explícita entre comprobaciones de límites de formato y de finitud numérica.
:::

---

## 1. Por qué `pickle` y `torch.load` son un riesgo de seguridad

Los checkpoints estándar `.pt`/`.bin` de PyTorch serializan objetos Python usando la máquina virtual `pickle`. Cargar un archivo no confiable ejecuta bytecode Python arbitrario mediante opcodes como `REDUCE` y `GLOBAL` antes de que un solo tensor de pesos llegue al modelo.

Los formatos seguros separan los metadatos estáticos de los bytes numéricos crudos. `synop-io` implementa tanto **Safetensors v1** como **GGUF v3** oficiales directamente en Rust puro con cero crates externos y cero intérpretes de scripts.

:::cards
@card [MMAP] `MmapFile` (`synop-io/src/mmap.rs`)
Abre archivos de checkpoint en solo lectura usando `mmap(PROT_READ, MAP_PRIVATE)` de POSIX con cero crates externos. Expone un slice inmutable `&[u8]` directamente desde la caché de páginas del SO sin duplicar gigabytes de pesos en el heap.

@card [SAFETENSORS] `safetensors.rs` (v1)
Lee un `header_len` de 8 bytes en *little-endian*, valida UTF-8 y límites, y analiza la cabecera JSON con un `JsonCursor` mínimo de descenso recursivo. Comprueba el orden de los desplazamientos y la divisibilidad de tamaño en bytes por tipo (`% 4` para `F32`, `% 2` para `BF16`/`F16`).

@card [GGUF] `gguf.rs` (v3)
Analiza la firma mágica GGUF de `llama.cpp` (`b"GGUF"`), versiones `2`–`3`, metadatos KV tipados, descriptores de tensores y `general.alignment` (por defecto `GGUF_DEFAULT_ALIGNMENT = 32`). Devuelve vistas `&[u8]` sin copia mediante `GgufFile::tensor_bytes()`.

@card [NUMERICS] Frontera de finitud
`synop-io` valida estrictamente los límites del formato binario, UTF-8 y la alineación conservando intactos los bits crudos del tensor. La validación explícita `is_finite()` corre en las comprobaciones de configuración/pesos de `synop-translate`, y la detección de `NaN`/`Inf` en ejecución queda registrada en `DeviceNumericStatus` (`synop-compute`).
:::

```mermaid
flowchart TD
    subgraph FILE["Archivo checkpoint en disco"]
        ST["Safetensors v1 (.safetensors)<br/>8B u64 LE len + JSON UTF-8 + carga cruda"]:::copper
        GG["GGUF v3 (.gguf)<br/>'GGUF' + ver + KVs + tabla tensores + bloque alineado"]:::copper
    end

    subgraph IO["Analizador Rust puro synop-io (0 deps externas)"]
        MM["MmapFile::open()<br/>PROT_READ | MAP_PRIVATE"]:::teal
        SC["deserialize_safetensors()<br/>JsonCursor + límites + comp. % 4 / % 2"]:::teal
        GC["GgufFile::parse()<br/>magia/ver + general.alignment (32B) + límites"]:::teal
    end

    subgraph VER["Ejecución posterior y seguridad numérica"]
        DT["Carga a DenseTensor<br/>(F32 / BF16 / F16 -&gt; F32)"]
        TR["Verificación synop-translate<br/>is_finite() en config y pesos"]
        LAT["DeviceNumericStatus (4B AtomicU32)<br/>Latch NaN / +Inf / -Inf en ejecución"]
    end

    ST --> MM
    GG --> MM
    MM --> SC --> DT
    MM --> GC -->|"tensor_bytes() slice sin copia"| DT
    DT --> TR
    DT --> LAT
```

---

## 2. Comparación de seguridad de formatos

Un cargador de checkpoints debe tratar cada byte en disco como entrada no confiable. Rechazar desplazamientos malformados o etiquetas desconocidas siempre supera a ejecutar funciones constructoras ocultas.

:::compare
@col bad `pickle` / `torch.load` de Python
- Incrusta una VM de bytecode basada en pila (`REDUCE`, `GLOBAL`) que ejecuta código arbitrario al cargar.
- Requiere el runtime de Python y la reconstrucción de objetos antes de poder inspeccionar los bytes tensoriales.
- Fomenta copias completas del archivo en el heap y grafos opacos de objetos anidados.
- Inseguro para cargar checkpoints de la comunidad sin aislamiento (*sandboxing*) externo.

@col good Safetensors v1 &amp; GGUF v3 en Rust puro (`synop-io`)
- Las cabeceras binarias declarativas solo contienen nombres, formas, dtypes y desplazamientos en bytes: cero ejecución de código.
- Rechaza archivos truncados, UTF-8 inválido, desbordamientos al analizar `u64`, desplazamientos invertidos o fuera de rango y slices desalineados para el dtype.
- Mapea archivos en solo lectura mediante `MmapFile` (`MAP_PRIVATE | PROT_READ`) con cero dependencias de crates externos.
- Impone `general.alignment` (`32` bytes por defecto) y lecturas con comprobación de límites `raw.get(start..end)` en `GgufFile`.
:::

---

## 3. Reglas exactas de validación en `synop-io`

Ambos analizadores fallan rápido con `IoError::InvalidFormat` antes de devolver cualquier handle tensorial.

:::steps
#### 1. Mapear el archivo en solo lectura sin duplicación en heap
`load_safetensors()` abre el checkpoint mediante `MmapFile::open()`, mapeando páginas con `PROT_READ | MAP_PRIVATE` en Unix (con una ruta alternativa de lectura en destinos no Unix).

#### 2. Verificar cabecera, esquema JSON y divisibilidad en bytes de Safetensors v1
`deserialize_safetensors()` rechaza archivos de menos de `8` bytes, verifica `8 + header_len <= bytes.len()`, valida UTF-8 y analiza entradas con `JsonCursor` (omitiendo `"__metadata__"`). Cada tensor debe incluir `dtype`, `shape` y `data_offsets` con `off.len() == 2`, `off[0] <= off[1]` y `end <= payload.len()`.

#### 3. Verificar firma mágica, versión, etiquetas de metadatos y alineación de GGUF v3
`GgufFile::parse()` comprueba la firma mágica de 4 bytes `b"GGUF"` y restringe las versiones a `2` o `3`. Valida cada etiqueta de valor de metadatos (`0`–`12`), calcula `numel` con `saturating_mul`, redondea `data_section_offset` hacia arriba según `general.alignment` (por defecto `32`) y confirma `data_section_offset <= raw.len()`.

#### 4. Aplicar comprobaciones de finitud numérica en la capa adecuada
`synop-io` no reescribe en silencio bytes `NaN` o `Inf` dentro de los bloques crudos de pesos. Los pipelines de configuración y traducción ejecutan comprobaciones explícitas `is_finite()` en `synop-translate`, mientras que la ejecución activa monitorea anomalías mediante el latch `DeviceNumericStatus` de 4 bytes en `synop-compute`.
:::

---

## 4. Disposición binaria y matriz de dtypes soportados

:::details Especificaciones de Safetensors v1 &amp; GGUF v3 (`safetensors.rs` &amp; `gguf.rs`)
| Formato | Campo / Tipo | Constante / Regla | Manejo en SynOP |
| :--- | :--- | :--- | :--- |
| Safetensors v1 | Prefijo de cabecera | `8` bytes `u64` LE | Rechaza `< 8` bytes o `8 + header_len > bytes.len()`. |
| Safetensors v1 | Cuerpo de cabecera | Objeto JSON UTF-8 | Analizado por `JsonCursor` sin dependencias; omite `"__metadata__"`. |
| Safetensors v1 | Entrada de tensor | `dtype`, `shape`, `data_offsets` | Comprueba `off.len() == 2`, `off[0] <= off[1]`, `end <= payload.len()`. |
| Safetensors v1 | `F32` / `BF16` / `F16` | Long. en bytes `% 4 == 0` / `% 2 == 0` | Carga `F32` &amp; `BF16` de forma nativa; decodifica `F16` a `F32` vía `F16::from_bits().to_f32()`. |
| GGUF v3 | Magia / Versión | `b"GGUF"`, versión `2` o `3` | Falla rápido con `IoError::InvalidFormat` si no coincide. |
| GGUF v3 | Alineación | `general.alignment` (`32`B por defecto) | `data_section_offset = r.pos.div_ceil(alignment) * alignment`. |
| GGUF v3 | `GGML_TYPE_F32` / `F16` / `BF16` | Etiquetas `0`, `1`, `30` | Mapeado a `StorageFormat::Dense` (`F32`, `F16`, `BF16`). |
| GGUF v3 | `GGML_TYPE_Q4_0` / `Q8_0` | Etiquetas `2`, `8` (`32` elem/bloque) | `18` bytes/bloque (`Q4_0`), `34` bytes/bloque (`Q8_0`). |
| GGUF v3 | `GGML_TYPE_Q4_K` / `Q5_K` / `Q6_K` | Etiquetas `12`, `13`, `14` (`256` elem/bloque) | `144` / `176` / `210` bytes por superbloque. |
| GGUF v3 | `GGML_TYPE_IQ2_XXS` | Etiqueta `16` (`256` elem/bloque) | `66` bytes por superbloque; mapeado a `QuantScheme::GgufIq2Xxs`. |
:::
