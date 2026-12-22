# Cuantización por bloques y números aleatorios deterministas `Philox`

:::tldr
- **Problema que resuelve** | El alto coste de memoria y ancho de banda de los pesos y vectores KV en `f32`, el desperdicio de escala de bloque por valores atípicos (*outliers*), junto con los fallos de reproducibilidad, el sesgo de módulo y los errores `ln(0)` provocados por compartir un estado global de números aleatorios.
- **Ruta de ejecución** | Cuantización por bloques de disposición fija (`FP8` / `GGUF` / `NF4` / `MXFP4` / `NVFP4`) + **TurboQuant** en línea basado en rotación ortogonal vía `Philox` (`RHT` + `Lloyd-Max` + `QJL de 1 bit`) + `Philox4x32-10` sin estado `(key, counter)` · aislamiento de `13` etiquetas `RngDomain`
- **Coste en ejecución** | La caché de bloques de `4` palabras reduce 4× las llamadas a `Philox`; compresión de `2.06` a `8.50` bits por peso y compresión KV en línea `TurboQuant` de 3–4 bits (hasta `4,7×` frente a FP16).
:::

---

## 1. Términos clave que conviene conocer

A continuación se definen con precisión los términos de cuantización y generación aleatoria usados en este documento.

- **Cuantización por bloques (*Block Quantization*)**: método de compresión que agrupa `N` reales consecutivos (p. ej., `32`, `64` o `256`) en un bloque y almacena **una única escala compartida** por bloque en lugar de bits de exponente por cada elemento. Preserva las diferencias relativas dentro del bloque y reduce drásticamente el tamaño y el ancho de banda de memoria.
- **Nibble y LUT (*Lookup Table*)**: un **nibble** es la mitad de `1 byte (8 bits)`, es decir, una unidad de `4 bits` (caben 2 números en `1 byte`). Una **LUT** es una tabla predefinida con valores reales frecuentes donde cada peso guarda únicamente el índice corto de esa tabla.
- **`FP8` / `GGUF` / `NF4` / `MXFP4` / `NVFP4`**:
  - **`FP8`**: formato de coma flotante de `1 byte (8 bits)` (`E4M3` tiene 4 bits de exponente y 3 de mantisa para mayor precisión; `E5M2` prioriza el rango).
  - **`GGUF` K-quant**: formato comprimido que empaqueta pesos y escalas en bloques de bytes fijos de `32` o `256` elementos (`Q4_0`, `Q8_0`, `Q4_K`–`Q6_K`, `IQ2_XXS`).
  - **`NF4` (NormalFloat 4-bit)**: método de `QLoRA` que usa una `LUT` de `16` valores ajustada a pesos con distribución normal y vuelve a comprimir los propios valores de escala (doble cuantización).
  - **`MXFP4`**: estándar abierto `OCP` de microescalado que empareja `32` números de `4 bits` con `1 byte` de escala compartida potencia de `2` (`F8E8M0FNU`).
  - **`NVFP4`**: formato de `4 bits` con escala en 2 niveles diseñado para la generación NVIDIA Blackwell (`QuantScheme::Nvfp4E2M1`). Cada `16` elementos `FP4 E2M1` (`8 B`) tiene una escala de bloque de `1 B` (`F8E4M3FN`) y, por encima, una escala global `f32` por tensor (la mitad de tamaño de bloque que `MXFP4`, más favorable ante valores atípicos, e incluye guardia de bloque cero para devolver `0.0` en lugar de `NaN` cuando `s_eff == 0.0`).
- **TurboQuant (`TurboQuant_mse` · `TurboQuant_prod`)**: técnica de **cuantización en línea independiente de los datos (*data-oblivious*) para vectores y caché KV** propuesta por Google Research. Sin calibración previa ni metadatos min/max por bloque (`0 B` de metadatos min/max por bloque), (1) genera signos deterministas vía `Philox4x32` para aplicar una **rotación ortogonal rápida de Walsh-Hadamard aleatoria (RHT/FWHT)** en `O(d log d)`, repartiendo uniformemente sobre todas las coordenadas la energía de valores atípicos concentrada en ejes concretos, y (2) comprime mediante **centroides escalares de Lloyd-Max (`2`/`3`/`4` bits)** óptimos según la teoría de la información para la distribución normal $\mathcal{N}(0, 1)$ (`TurboQuant_mse`). En operaciones donde el sesgo resulta crítico, como el producto interno de atención ($\langle q, k \rangle$), (3) añade un **boceto residual QJL (*Quantized Johnson-Lindenstrauss*) de 1 bit** sobre el residuo MSE de `(b-1)` bits $r = x - \hat{x}_{\text{mse}}$ para obtener un **estimador insesgado del producto interno** (`TurboQuant_prod`).
- **`PRNG` (Pseudo-Random Number Generator)**: algoritmo determinista que produce una secuencia aparentemente aleatoria a partir de una semilla.
- **RNG de estado global vs. RNG basado en contador**: un **RNG con estado global** (como `torch.manual_seed`) comparte un único cursor interno en todo el proceso; una sola extracción adicional cambia toda la secuencia posterior. Un **RNG basado en contador** (`Philox4x32-10`) es una función pura sin cursor interno que evalúa `(key, counter)`, devolviendo siempre el mismo valor en la misma coordenada sin importar el orden de llamada o la planificación de hilos.
- **Sesgo de módulo (*Modulo Bias*)**: distorsión que aparece al recortar un entero aleatorio al rango `bound` mediante el residuo simple (`r % bound`); si `bound` no divide a `2^32` o `2^64`, los residuos bajos ocurren con mayor frecuencia que los altos.
- **Intervalo abierto `(0, 1)` y `ln(0)`**: rango que excluye tanto `0` como `1`. El muestreo Gumbel-Max y la transformación Box-Muller calculan `ln(u)`, por lo que obtener `u == 0.0` provoca `-Inf`.

---

## 2. El problema y cómo lo resuelve SynOP

Al almacenar modelos de decenas o cientos de miles de millones de parámetros en `f32` (`4 bytes` por elemento), el cuello de botella de inferencia no es tanto la capacidad sino el **ancho de banda necesario para leer los pesos desde memoria hasta las unidades de cómputo**. Al mismo tiempo, compartir un generador global acopla *dropout*, mezcla de datos, ruido de difusión y muestreo de tokens, de modo que añadir una sola muestra para registro altera todo el experimento.

SynOP aborda ambos problemas en `synop-dtype` con dos principios:

1. **Cuantización por bloques de disposición fija + cuantización en línea por rotación ortogonal (TurboQuant)**: implementa las familias `FP8`, `GGUF`, `NF4`, `MXFP4` y `NVFP4` para almacenamiento de pesos con tamaños de bloque fijados en compilación (la detección de `NaN` en `FP8` usa `SWAR` de 8 carriles), mientras que los vectores de caché KV y *embeddings* en tiempo real se comprimen sin metadatos de bloque (`0 B` de metadatos min/max por bloque) mediante **TurboQuant** `#![no_std]` (`synop-dtype/src/turboquant.rs`), basado en rotación ortogonal vía `Philox4x32`, cuantización Lloyd-Max y boceto residual QJL de 1 bit.
2. **Números aleatorios por contador aislados por dominio**: en lugar de una semilla global única, combina un `PhiloxKey` de `16 bytes`, un contador `u64` y `13` etiquetas únicas `RngDomain` para impedir interferencias entre subsistemas. Los signos de la rotación ortogonal y la matriz de proyección QJL de TurboQuant también usan directamente este `Philox4x32`, garantizando equivalencia bit a bit entre dispositivos y lenguajes.

---

## 3. Arquitectura principal

:::cards
@card [Familia FP8] 9 envolturas de `1 B`
Ofrece `F8E4M3FN`, `F8E5M2`, `F8E3M4`, `F8E4M3`, `F8E4M3FNUZ`, `F8E5M2FNUZ`, `F8E4M3B11FNUZ`, `F8E8M0FNU` y `F8E5M3FNU`. Incluye `DECODE_LUT[256]` y detección `swar_has_nan_u64` sin saltos sobre 8 carriles.

@card [GGUF] K-quant y bloques base
Bloques de bytes fijos: `Q4_0` (`18 B/32`), `Q8_0` (`34 B/32`), `IQ4_NL` (`18 B/32`), `Q4_K` (`144 B/256`), `Q5_K` (`176 B/256`), `Q6_K` (`210 B/256`) e `IQ2_XXS` (`66 B/256`).

@card [NF4 · MXFP4 · NVFP4] Códecs especializados de 4 bits
`Nf4DoubleQuantCodec` (`8 B`) usa `block_size: 64`, `dq_group_size: 256` y `NF4_LUT` de `16` entradas. `Mxfp4Codec` (`0 B`) empaqueta `32` valores `FP4_E2M1FN` (`16 B`) + `F8E8M0FNU` (`1 B`), y `Nvfp4TwoLevelCodec` (`0 B`) empaqueta `16` valores `FP4 E2M1` (`8 B`) + `F8E4M3FN` (`1 B`) + escala global `f32`.

@card [TurboQuant] Rotación ortogonal + Lloyd-Max + QJL de 1 bit
`synop-dtype/src/turboquant.rs` (`#![no_std]`, `#![forbid(unsafe_code)]`, sin `libm`). Ofrece rotación rápida de Walsh-Hadamard (RHT/FWHT) en 2 rondas vía `Philox4x32` (`rht_forward_inplace`), libros de códigos óptimos Lloyd-Max de `2`/`3`/`4` bits (`TurboQuant_mse`) y producto interno insesgado con boceto residual QJL de 1 bit (`TurboQuant_prod`), con paridad en 6 lenguajes (`Rust` · `Python` · `TypeScript` · `C99/C++20` · `C#` · `Java 23`).

@card [Aleatoriedad determinista] `PhiloxRng` · `13` `RngDomain`
Calcula y almacena en caché bloques de 4 palabras desde `(key, counter)` mediante `Philox4x32-10`. Elimina el sesgo de módulo con muestreo por rechazo de Lemire y evita `ln(0)` con `f64` de `53` bits en `(0, 1)`.
:::

```mermaid
flowchart TD
    subgraph SEED["Semilla raíz y aislamiento de dominios"]
        ROOT["Semilla de usuario (u64)"]:::copper
        DOM["13 etiquetas RngDomain de 64 bits<br/>inicialización · dropout · barajado · muestreo · diagnóstico"]:::teal
        FOLD["PhiloxKey::from_seed_domain_stream()<br/>Separación dominio/stream con fold_in de 10 rondas"]:::teal
    end

    subgraph ENGINE["Motor por contador Philox4x32-10"]
        BLK["PhiloxRng (caché de bloque de 4 palabras)<br/>4x menos invocaciones"]:::teal
        OUT1["f64 de 53 bits en abierto (0, 1)<br/>Evita ln(0) (Box-Muller / Gumbel-Max)"]
        OUT2["Muestreo acotado por rechazo de Lemire<br/>u32/u64 sin sesgo de módulo · Fisher-Yates"]
        OUT3["Rademacher {-1.0, +1.0}<br/>Redondeo estocástico · TurboQuant RHT/QJL"]
    end

    ROOT --> FOLD
    DOM --> FOLD
    FOLD --> BLK
    BLK --> OUT1 & OUT2 & OUT3
```

---

## 4. Diferencia frente al enfoque tradicional

:::compare
@col bad Aleatoriedad de estado global (`torch.manual_seed`)
- *Dropout*, barajado de datos, ruido de difusión y muestreo de tokens comparten un mismo cursor mutable.
- Añadir una sola lectura para telemetría o cambiar el número de trabajadores altera todos los tensores posteriores.
- `r % bound` introduce sesgo de módulo cuando el tamaño del vocabulario o dataset no es potencia de 2.
- Un `f32` de `24` bits aplasta probabilidades pequeñas y deja abierto el riesgo de `ln(0)` en Gumbel-Max.

@col good SynOP `PhiloxRng` + `13` etiquetas `RngDomain`
- El par `PhiloxKey` (`16 B`) y contador `u64` produce resultados idénticos sin importar el dispositivo o el orden de hilos.
- `13` etiquetas únicas `RngDomain` de 64 bits se separan con `fold_in` de 10 rondas para aislar los subsistemas.
- El método de multiplicación y rechazo por bits altos de Lemire (`sample_bounded_u32` / `u64`) elimina el sesgo de módulo.
- `f64` de `53` bits en intervalo estrictamente abierto (`sample_open01_f64`) evita tanto la pérdida de precisión como `ln(0)`.
:::

---

## 5. Flujo de derivación y extracción aleatoria

:::steps
#### 1. Crear un `PhiloxKey` aislado por dominio
Construya la clave con `PhiloxRng::from_seed(seed, RngDomain::DLM_SAMPLE)` o `PhiloxKey::from_seed_domain_stream(seed, domain, stream_id)`. Aunque dos subsistemas usen el mismo `(seed, counter)`, sus secuencias no se solapan.

#### 2. Derivar flujos hijos independientes con `fork(sub_tag)`
`PhiloxRng::fork` aplica `fold_in(sub_tag)` durante 10 rondas para generar un subgenerador no correlacionado. Así, trabajadores por capa o por *rank* distribuido reproducen secuencias idénticas bit a bit independientemente del orden.

#### 3. Reducir llamadas con la caché de 4 palabras
`PhiloxRng` conserva internamente un bloque `[u32; 4]` y ejecuta las rondas cifradas solo una vez cada 4 extracciones `u32`.

#### 4. Invocar la función de distribución segura adecuada
Use `next_open01_f64()` para transformaciones con `ln(u)`, `next_bounded_u64(bound)` para índices sin sesgo y `shuffle(slice)` para permutaciones en el sitio.
:::

---

## 6. Limitaciones y precauciones actuales

- **La cuantización por bloques tiene pérdida**: reducir `f32` a `2`–`8` bits introduce error de redondeo inevitable; en capas sensibles conviene comprobar antes el error tolerado con `synop-inspect::QuantSensitivityForensics` (medición SQNR).
- **Compatibilidad entre variantes FP8**: las variantes `FNUZ` (AMD CDNA/MI300, etc.) y `FN` (NVIDIA Ada/Hopper, etc.) difieren en la codificación de bits `NaN` y en el sesgo de escala; debe elegirse la envoltura correspondiente al hardware.
- **Alcance de ejecución hardware para `NVFP4`**: `Nvfp4TwoLevelCodec` y la ruta CPU/genérica de `quant_matmul` están verificados por pruebas unitarias; la aceleración real por TensorCore en `cuda_nvfp4_tensorcore_gemm_raw` requiere hardware Blackwell (SM100/SM120).
- **Restricción de potencia de 2 en TurboQuant y varianza QJL**: la transformada rápida de Walsh-Hadamard (`FWHT`) solo opera con exactitud cuando la dimensión del vector `d` es potencia de 2 (`32`, `64`, `128`, `256`, etc.); cualquier otra dimensión devuelve `TurboQuantError::DimNotPowerOfTwo`. Además, aunque la corrección QJL de 1 bit en `TurboQuant_prod` es insesgada en valor esperado (`bias ≈ 0`), una muestra de una sola semilla presenta varianza $O(\|q\|_2 \|r\|_2 / \sqrt{d})$, por lo que en cabezas que exijan alta precisión se recomienda emplear `4` bits (`3b MSE + 1b QJL`).

---

:::details Especificación de implementación (bloques · constantes `Philox` · 13 etiquetas `RngDomain`)
Constantes de `Philox4x32-10`: `M0 = 0xD251_1F53`, `M1 = 0xCD9E_8D57`, `W0 = 0x9E37_79B9`, `W1 = 0xBB67_AE85`. `SWAR` (*SIMD Within A Register*): técnica que empaqueta `8` valores `FP8` en un entero de `64` bits para detectar `NaN` simultáneamente sin ramificaciones (`swar_has_nan_u64`).

| Formato / struct | Elementos por bloque | Bytes empaquetados | Bits/peso (aprox.) | Características clave |
| :--- | :---: | :---: | :---: | :--- |
| FP8 (`F8E4M3FN` .. `F8E5M3FNU`) | `1` | `1 B` | `8.00` | `9` envolturas; `DECODE_LUT[256]`; chequeo `NaN` SWAR de 8 carriles |
| `GgufQ8_0Block` | `32` | `34 B` | `8.50` | `32 × i8` + escala de `2 B` |
| `GgufQ4_0Block` / `GgufIq4NlBlock` | `32` | `18 B` | `4.50` | `16 B` de nibbles empaquetados + escala de `2 B` |
| `GgufQ4KBlock` | `256` | `144 B` | `4.50` | Superbloque K-quant con escalas de subbloque |
| `GgufQ5KBlock` | `256` | `176 B` | `5.50` | Superbloque K-quant de 5 bits |
| `GgufQ6KBlock` | `256` | `210 B` | `6.56` | Superbloque K-quant de 6 bits |
| `GgufIq2XxsBlock` | `256` | `66 B` | `2.06` | Bloque de cuantización por importancia de ultra bajo bit |
| `Mxfp4Codec` (`0 B` ZST) | `32` | `16 B` + escala `1 B` | `4.25` | `FP4_E2M1FN` + `F8E8M0FNU` compartida (`2^-127..=2^127`, `0xFF`=`NaN`) |
| `Nvfp4TwoLevelCodec` (`0 B` ZST) | `16` | `8 B` + `1 B` + `f32` global | `~4.50` (+`4 B` global) | `FP4 E2M1` + escala de bloque `F8E4M3FN` + escala global `f32`; guardia de bloque cero; entrada GEMM fusionada GPU (`cuda_nvfp4_tensorcore_gemm_raw`) |
| `Nf4DoubleQuantCodec` (`8 B`) | `64` (`dq=256`) | `32 B` nibbles + escala dq | `~4.13` | `NF4_LUT` de `16` entradas en `[-1.0, +1.0]`, nibble MSB primero |
| `TurboQuantCodec` (`MSE` 2/3/4b) | `d` (`2^k`, p. ej., `128`) | `d·b/8` + norma `4 B` | `2.25` / `3.25` / `4.25` | Rotación ortogonal FWHT en 2 rondas vía `Philox4x32` + centroides Lloyd-Max $\mathcal{N}(0,1)$, 0 B de metadatos min/max por bloque |
| `TurboQuantCodec` (`Prod` 3/4b) | `d` (`2^k`, p. ej., `128`) | `d·(b-1)/8` + `d/8` QJL + `8 B` | `3.50` / `4.50` | MSE de `(b-1)` bits + boceto residual QJL de 1 bit insesgado; estimador $\widehat{\langle q, k\rangle}$; paridad FFI/bindings en 6 lenguajes |

| Constante `RngDomain` | Etiqueta hex | Subsistema aislado |
| :--- | :--- | :--- |
| `WEIGHT_INIT` | `0x5749_4E49_5400_0001` | Inicialización de parámetros |
| `DROPOUT` | `0x4452_4F50_4F55_5402` | Máscara de *dropout* |
| `DIFFUSION_INIT` | `0x4449_4646_494E_4903` | Ruido latente inicial de difusión |
| `DIFFUSION_STEP` | `0x4449_4646_5354_4504` | Inyección de ruido en pasos de *denoising* |
| `DIFFUSION_TIMESTEP` | `0x4449_4646_5449_4D05` | Muestreo de *timesteps* en entrenamiento |
| `DLM_CORRUPT` | `0x444C_4D43_4F52_5206` | Enmascarado / corrupción de tokens DLM |
| `DLM_SAMPLE` | `0x444C_4D53_414D_5007` | Muestreo inverso DLM |
| `DLM_REMASK` | `0x444C_4D52_454D_4108` | Reenmascarado por confianza DLM |
| `TOKEN_SAMPLE` | `0x544F_4B53_414D_5009` | Muestreo autorregresivo de tokens |
| `SPEC_VERIFY` | `0x5350_4543_5645_520A` | Verificación de decodificación especulativa |
| `DATA_SHUFFLE` | `0x4441_5441_5348_550B` | Barajado Fisher-Yates de dataset / lotes |
| `SKETCH_LINALG` | `0x534B_4554_4348_4C0C` | *Sketching* de álgebra lineal aleatoria |
| `TELEMETRY` | `0x5445_4C45_4D45_540D` | Telemetría de muestreo / diagnóstico |
:::
