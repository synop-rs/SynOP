# ¿Qué son la cuantización por bloques y el determinismo Philox?

:::tldr
- **Objetivo** | Comprender los formatos de cuantización por bloques de SynOP (FP8, K-quants GGUF, NF4, MXFP4) y el determinismo basado en contadores de `PhiloxRng`.
- **Idea central** | Compartir escalas por bloque para comprimir pesos a 2–8 bits y reemplazar el estado global del RNG por aritmética pura `(key, counter)`.
- **Garantía** | Comprobaciones `NaN` SWAR de 8 carriles sin ramificaciones en FP8, muestreo acotado de Lemire sin sesgo y 13 flujos `RngDomain` aislados.
:::

---

## 1. ¿Qué es la cuantización por bloques?

La **cuantización por bloques** agrupa `N` flotantes consecutivos (como 32, 64 o 256) y almacena una sola escala compartida por bloque en lugar de un exponente FP32 completo por peso. Esto reduce el ancho de banda de memoria preservando el rango dinámico local.

`synop-dtype` implementa cuatro familias principales en Rust `#![no_std]` con tamaños de bloque exactos en tiempo de compilación. Cada envoltorio FP8 está verificado en `1 byte`, y cada códec expone rutas deterministas de codificación/decodificación.

:::cards
@card [1 BYTE] Familia FP8 (9 envoltorios)
`F8E4M3FN`, `F8E5M2`, `F8E3M4`, `F8E4M3`, `F8E4M3FNUZ`, `F8E5M2FNUZ`, `F8E4M3B11FNUZ`, `F8E8M0FNU` y `F8E5M3FNU`. Incluye comprobaciones sin ramificaciones `swar_has_nan_u64` de 8 carriles.

@card [GGUF] K-Quants y bloques heredados
Disposiciones fijas en bytes: `Q4_0` (18B/32), `Q8_0` (34B/32), `IQ4_NL` (18B/32), `Q4_K` (144B/256), `Q5_K` (176B/256), `Q6_K` (210B/256) e `IQ2_XXS` (66B/256).

@card [QLORA] Doble cuantización NF4
`Nf4DoubleQuantCodec` (8B) usa `block_size: 64`, `dq_group_size: 256` y `msb_first_nibbles: true`. Mapea índices de 4 bits a través de `NF4_LUT` de 16 entradas en `[-1.0, +1.0]`.

@card [OCP] Microescalado MXFP4 (ZST de `0 B`)
`Mxfp4Codec` empaqueta 32 elementos `FP4_E2M1FN` en 16 bytes de datos más una escala potencia de dos compartida `F8E8M0FNU` (`2^-127..=2^127`, `0xFF` = `NaN`).
:::

---

## 2. ¿Qué es `Philox4x32-10` y por qué falla el RNG global?

Un **PRNG basado en contadores** calcula bits aleatorios como una función matemática sin estado de `(key, counter)`. `Philox4x32` ejecuta 10 rondas de mezcla de multiplicación alta (*multiply-high*) con constantes fijas (`M0 = 0xD251_1F53`, `M1 = 0xCD9E_8D57`, `W0 = 0x9E37_79B9`, `W1 = 0xBB67_AE85`).

Por el contrario, `torch.manual_seed` global muta un único cursor compartido entre cada kernel y capa. La planificación de hilos, la división de lotes o añadir una sola lectura para registros desplaza silenciosamente todos los números aleatorios posteriores.

:::compare
@col bad Semilla global con estado (`torch.manual_seed`)
- Un único generador mutable compartido por dropout, barajado de datos, difusión y muestreo de tokens.
- Añadir una sola muestra de telemetría o cambiar el número de workers altera todos los tensores siguientes.
- `% bound` introduce sesgo de módulo en vocabularios o conjuntos de datos cuyo tamaño no es potencia de dos.
- Uniformes `f32` de 24 bits cuantizan probabilidades pequeñas y arriesgan `ln(0)` en Gumbel-Max.

@col good `PhiloxRng` + 13 etiquetas `RngDomain` de SynOP
- `PhiloxKey` `#[repr(C)]` puro de 16 bytes + contador `u64` produce salidas idénticas en cualquier dispositivo u orden de hilos.
- `PhiloxKey::from_seed_domain` pliega una de 13 etiquetas únicas `RngDomain` de 64 bits mediante `fold_in` de 10 rondas.
- El rechazo por multiplicación alta de Lemire (`sample_bounded_u32` / `u64`) elimina por completo el sesgo de módulo.
- `f64` estricto de 53 bits en intervalo abierto (`sample_open01_f64`) elimina el sesgo de 24 bits y evita `ln(0)`.
:::

```mermaid
flowchart TD
    subgraph SEED["Semilla raíz y separación de dominios"]
        ROOT["Semilla de usuario (u64)"]:::copper
        DOM["13 etiquetas RngDomain de 64 bits<br/>WEIGHT_INIT .. TELEMETRY"]:::teal
        FOLD["PhiloxKey::from_seed_domain_stream()<br/>10 rondas fold_in(domain).fold_in(stream_id)"]:::teal
    end

    subgraph ENGINE["Motor contador Philox4x32-10"]
        BLK["PhiloxRng (caché de bloque de 4 palabras)<br/>4x menos llamadas al cifrador que índice sin estado"]:::teal
        OUT1["f64 53 bits abierto (0, 1)<br/>Box-Muller / Gumbel-Max"]
        OUT2["Límites de rechazo de Lemire<br/>u32/u64 sin sesgo + barajado Fisher-Yates"]
        OUT3["Rademacher {-1.0, +1.0}<br/>Redondeo estocástico (PhiloxKey)"]
    end

    ROOT --> FOLD
    DOM --> FOLD
    FOLD --> BLK
    BLK --> OUT1 & OUT2 & OUT3
```

---

## 3. Pasos de caché, bifurcación y muestreo sin sesgo

:::steps
#### 1. Derivar un `PhiloxKey` separado por dominio
Llama a `PhiloxRng::from_seed(seed, RngDomain::DLM_SAMPLE)` o `PhiloxKey::from_seed_domain_stream(seed, domain, stream_id)`. Pares `(seed, counter)` idénticos en distintos subsistemas nunca comparten el mismo flujo de clave.

#### 2. Bifurcar flujos hijos independientes con `fork(sub_tag)`
`PhiloxRng::fork` aplica `fold_in(sub_tag)` completo de 10 rondas para derivar un generador hijo no correlacionado. Los workers por capa o por rango reproducen flujos idénticos bit a bit sin importar el orden de lanzamiento.

#### 3. Amortizar evaluaciones del cifrador con la caché de bloque de 4 palabras
`PhiloxRng` almacena en búfer cada bloque de salida `[u32; 4]` (`block_idx`, `buf`, `lane`) y lo recarga cada cuatro extracciones `u32`. Eso reduce las evaluaciones de `Philox4x32` en 4x frente a la indexación sin estado por elemento.

#### 4. Obtener uniformes, cotas o barajados exactos
Usa `next_open01_f64()` para transformaciones `ln(u)`, `next_bounded_u64(bound)` para indexación sin sesgo y `shuffle(slice)` para permutaciones Fisher-Yates *in-place* sin sesgo.
:::

---

## 4. Tablas de referencia: cuantización y las 13 etiquetas `RngDomain`

:::details Disposiciones de bloques de cuantización y precisión efectiva
| Formato / Struct | Elementos / bloque | Bytes empaquetados | Bits / peso (aprox.) | Detalle clave |
| :--- | :---: | :---: | :---: | :--- |
| FP8 (`F8E4M3FN` .. `F8E5M3FNU`) | 1 | `1 B` | 8.00 | 9 envoltorios; `DECODE_LUT[256]`; comprobación `NaN` SWAR de 8 carriles |
| `GgufQ8_0Block` | 32 | `34 B` | 8.50 | 32×`i8` + escala 2B |
| `GgufQ4_0Block` / `GgufIq4NlBlock` | 32 | `18 B` | 4.50 | 16B nibbles empaquetados + escala 2B |
| `GgufQ4KBlock` | 256 | `144 B` | 4.50 | Superbloque K-quant con escalas de subbloque empaquetadas |
| `GgufQ5KBlock` | 256 | `176 B` | 5.50 | Superbloque K-quant de 5 bits |
| `GgufQ6KBlock` | 256 | `210 B` | 6.56 | Superbloque K-quant de 6 bits |
| `GgufIq2XxsBlock` | 256 | `66 B` | 2.06 | Bloque ultracompacto con cuantización por importancia |
| `Mxfp4Codec` (ZST de `0 B`) | 32 | `16 B` + escala `1 B` | 4.25 | Datos `FP4_E2M1FN` + escala pow2 `F8E8M0FNU` compartida |
| `Nf4DoubleQuantCodec` (`8 B`) | 64 (`dq=256`) | `32 B` nibbles + escala dq | ~4.13 | `NF4_LUT` de 16 entradas en `[-1.0, +1.0]`, nibbles MSB primero |
:::

:::details Las 13 etiquetas canónicas de separación `RngDomain` de 64 bits
| Constante | Etiqueta Hex | Subsistema aislado |
| :--- | :--- | :--- |
| `WEIGHT_INIT` | `0x5749_4E49_5400_0001` | Inicialización de parámetros |
| `DROPOUT` | `0x4452_4F50_4F55_5402` | Máscaras de dropout |
| `DIFFUSION_INIT` | `0x4449_4646_494E_4903` | Ruido latente inicial de difusión |
| `DIFFUSION_STEP` | `0x4449_4646_5354_4504` | Inyección de ruido en el paso de eliminación de ruido |
| `DIFFUSION_TIMESTEP` | `0x4449_4646_5449_4D05` | Muestreo de pasos de tiempo en entrenamiento |
| `DLM_CORRUPT` | `0x444C_4D43_4F52_5206` | Enmascaramiento / corrupción de tokens en LM de difusión |
| `DLM_SAMPLE` | `0x444C_4D53_414D_5007` | Muestreo inverso en LM de difusión |
| `DLM_REMASK` | `0x444C_4D52_454D_4108` | Reenmascaramiento por confianza en LM de difusión |
| `TOKEN_SAMPLE` | `0x544F_4B53_414D_5009` | Muestreo autorregresivo de tokens |
| `SPEC_VERIFY` | `0x5350_4543_5645_520A` | Verificación de decodificación especulativa |
| `DATA_SHUFFLE` | `0x4441_5441_5348_550B` | Barajado Fisher-Yates de datasets / lotes |
| `SKETCH_LINALG` | `0x534B_4554_4348_4C0C` | Proyección aleatoria de álgebra lineal (*sketching*) |
| `TELEMETRY` | `0x5445_4C45_4D45_540D` | Telemetría de muestreo / diagnósticos |
:::
