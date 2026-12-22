# Herramientas integrales de diagnóstico: explosión de gradientes, entropía de LLM, control de DType/dispositivo/SO y `JacobianLens`

:::tldr
- **Problema que resuelve** | Las ejecuciones de deep learning y LLM no solo fallan por errores algebraicos en la retropropagación, sino en toda la pila: **explosión y desvanecimiento de gradientes**, **`NaN`/`Inf` y desbordamiento**, **colapso de entropía de salida y desborde de logits en LLM**, **conflictos de DType por generación de GPU**, **instrucciones ISA no soportadas por el dispositivo** y **llamadas al sistema o bibliotecas ausentes en el SO**.
- **Diseño unificado** | SynOP reúne en un **sistema integral de control de errores y compatibilidad** a `synop-inspect` (`NormChecker`, `LogitEntropyForensics`, `GradientChecker`, `JacobianLens` y analizadores forenses), `synop-dist` (`DTypeCompatibilityResolver`), `synop-hal` (`GpuArchProfile`) y `synop-pal` (abstracción de SO y fallback dinámico `dlopen`).
- **Soporte de ejecución e idiomas** | `#![forbid(unsafe_code)]` en todo `synop-inspect`, producto interno con compensación de Kahan, sondas deterministas `PhiloxRng`, `DiagnosticsSuite` (informes JSON/Markdown/HTML) y paridad en **6 lenguajes de desarrollo: Rust, Python, TypeScript, C99/C++20, C#/Unity y Java 23**.
:::

---

## 1. Términos clave previos

- **Explosión / desvanecimiento de gradientes (*Gradient Exploding / Vanishing*)**: Fenómeno en el que, durante la retropropagación, la norma del gradiente por capa (`||∇W||₂`) crece exponencialmente causando divergencia, o cae cerca de `0` impidiendo entrenar las capas tempranas. Se detecta prematuramente mediante la razón entre capas adyacentes (`layer_flow_ratio`) y la ganancia logarítmica acumulada ($\sum \ln \sigma_{\max}$).
- **Saturación de recorte (*Clip Saturation*)**: Estado en el que se aplica `clip_grad_norm` para frenar explosiones, pero en la mayoría de los pasos los gradientes chocan contra el límite y se pierde su información direccional (`global_clip_saturation_rate`).
- **Factor de cresta (*Crest Factor*, $L_\infty / \text{RMS}$)**: Razón entre la magnitud máxima absoluta de un tensor y su valor RMS. Cuando pocos canales presentan valores atípicos extremos (*outliers*), la media y la varianza parecen normales pero la cuantización en `FP8` (`448.0`) o `FP16` colapsa de inmediato.
- **Pico z-score de Welford en línea**: Técnica estadística que actualiza media y varianza en memoria $O(1)$ sin guardar todo el historial, detectando en tiempo real si la norma del gradiente actual se desvía $4\sigma$ o más de su distribución habitual.
- **Diferencias finitas (`Richardson4th`) y adjunción (*Adjointness*)**: Verifica que la implementación de autodiferenciación carezca de bugs comparando con derivadas numéricas por perturbación de paso $h$ (`Richardson4th`: error $O(h^4)$) y comprobando la identidad de dualidad $\langle Jv, u \rangle = \langle v, J^\top u \rangle$.
- **Valores singulares, número de condición y rango estable (`JacobianLens`)**: Usa los valores singulares $\{\sigma_i\}$ del Jacobiano $J$ para medir el número de condición $\kappa = \sigma_{\max}/\sigma_{\min}$, la ganancia cuadrática media $\chi_1 = \|J\|_F^2/\text{in\_dim}$ y el rango estable $\|J\|_F^2/\sigma_{\max}^2$, diagnosticando colapso de rango y divergencia inicial antes de entrenar.

---

## 2. Ejes de error recurrentes en producción y control integrado de SynOP

Los errores históricos que detienen o estancan sistemas de deep learning y LLM convergen en **9 ejes**. SynOP asigna detectores específicos, guardias previas y fallbacks seguros a cada eje para bloquear corrupciones silenciosas en cualquier capa.

| Eje de error recurrente | Síntoma y riesgo | Detector / mecanismo de control en SynOP y umbrales base |
| :--- | :--- | :--- |
| **`NaN` / `Inf` / desbordamiento** | Un único `NaN` contamina el momento de `AdamW` y todos los pesos | Latch de 4B `DeviceNumericStatus` + `push_non_finite_warning` / `push_overflow_warning` (`stderr`/callback) |
| **Explosión, desvanecimiento y picos de gradiente** | Divergencia de pérdida a `NaN` o estancamiento de capas iniciales | `NormChecker`: `grad_weight_ratio` (`warn=1.0`, `critical=10.0`), `layer_flow_ratio` (`[1e-2, 1e2]`), Welford `z_score_spike_threshold=4.0` |
| **Actualización excesiva / estancada y saturación de clip** | LR demasiado alto/bajo, pérdida de dirección por recorte constante | `update_weight_ratio` (`\|\|ΔW\|\|₂/\|\|W\|\|₂`, saludable `[1e-5, 1e-2]`, crítico `1e-1`), `global_clip_saturation_rate` |
| **Colapso de entropía y desborde de logits en LLM** | Repeticiones/exceso de confianza, degeneración uniforme, overflow `f32` en `exp(88.7)`, *attention sink* | `analyze_logit_entropy` (`LogitEntropyConfig`: `overflow_logit_threshold=80.0`, `low=0.02`, `high=0.98`, `z_loss_mean`, `perplexity`), `analyze_attention_weights`, `analyze_moe_routing` |
| **Outliers y colapso en baja precisión** | Recorte en `FP8 E4M3` (`448.0`), underflow `BF16`, neuronas muertas | `crest_factor` (`warn=15.0`, `critical=50.0`), `dead_fraction_warn=0.5`, `ActivationDistributionProbe`, `QuantSensitivityForensics` |
| **Conflicto multitarea, bajo SNR y sobreajuste** | Cancelación entre gradientes de tareas, exceso de ruido en micro-lotes | `GradConflictAnalyzer`, `GradScaleAndSnrAnalyzer`, `ParamMatrixSpectralAnalyzer` (Heavy-Tail / MP), Linear CKA / Procrustes |
| **Bugs en backward y colapso de rango** | Transposiciones erróneas, máscaras omitidas, escalas mal puestas, pérdida de dimensión | `GradientChecker` (`Richardson4th` $O(h^4)$, `check_adjoint_vjp_jvp`, `check_hessian_symmetry`, determinismo `f64::to_bits`) + `JacobianLens` |
| **Errores de DType y choque en clúster heterogéneo** | Fallo `BF16` en Volta, fallo `NVFP4` con `CUDA < 12.8`, error `FP8` con `NCCL < 2.24` | `DTypeCompatibilityResolver` (`RuntimeSystemProfile`, `AutoFallback`/`StrictError`, promoción de transporte a `BF16`, `recommend_grad_scaler`) — detalle: [Guardia de compatibilidad de DType para hardware, CUDA y NCCL](hardware-dtype-compatibility-guard.html) |
| **Instrucciones y bibliotecas no soportadas por dispositivo/SO** | Ejecutar `wgmma` de Hopper en SM100/SM120, JIT AVX2 en no-x86, ausencia de `libnccl.so.2`, `mmap` en no-Unix | `GpuArchProfile::supports_flash_attention_version()`, `synop-pal` `DynamicLib`/`LibrarySearchPolicy`, fallback de lectura de archivo en no-Unix, intérprete seguro en no-x86 — detalle: [OS PAL y `dlopen` dinámico](os-pal-and-dynamic-dlopen.html) |

> **Conexiones clave**:
> - **Vigilancia de entropía y logits en LLM (`ext.rs`)**: `analyze_logit_entropy()` calcula mediante log-sum-exp estabilizado la entropía de Shannon por posición (`normalized_entropy = H / ln(V)`), perplejidad, margen Top-1/Top-2, `z_loss_mean` y `overflow_risk_positions` (`|logit| > 80.0`), detectando de forma temprana **colapso por exceso de confianza (`<= 0.02`), degeneración aleatoria (`>= 0.98`) y desbordamiento de softmax**.
> - **Bloqueo previo de incompatibilidades de dispositivo/SO**: Antes de ejecutar, `GpuArchProfile` filtra ISAs no soportadas por generación SM (`wgmma` vs `tcgen05`/TMEM vs escala por bloque `sm_120`), mientras que `synop-pal` y `synop-graph` (`x86_jit.rs`) redirigen a rutas de fallback seguras antes de invocar `mmap`, `dlopen` o instrucciones `AVX2+FMA` no soportadas por el SO o CPU.

---

## 3. Arquitectura principal

:::cards
- **Vigilancia de salud en tiempo real (`norm_checker.rs`, `telemetry_reports.rs`)** | `NormChecker` rastrea por capa `L2`, `L_inf`, `RMS`, factor de cresta, proporción de ceros muertos, razón de flujo entre capas, saturación de recorte y picos de Welford, emitiendo alertas inmediatas de `NaN`/`Overflow`
- **Análisis forense de pesos, gradientes y cuantización (`param_grad.rs`, `ext.rs`)** | `GradConflictAnalyzer` (conflicto entre tareas), `GradScaleAndSnrAnalyzer` (SNR), `ParamMatrixSpectralAnalyzer` (MP/Heavy-Tail), `QuantSensitivityForensics` y `RepresentationSimilarityProbe` (Linear CKA/Procrustes)
- **Validación de integridad de autodiferenciación (`grad_checker.rs`)** | Diferencias finitas `Richardson4th` ($O(h^4)$), prueba libre de matrices de adjunción JVP/VJP con producto interno de Kahan (`16` pares), simetría del Hessiano y determinismo a nivel de bits (`4` ejecuciones)
- **Espectro del Jacobiano e informe unificado (`jacobian_lens.rs`, `diagnostics.rs`)** | Si `min(in, out) <= 32` usa SVD Jacobi cíclico exacto; por encima conmuta automáticamente a iteración de subespacio Hutchinson + MGS de 2 pasadas; `DiagnosticsSuite` genera instantáneas JSON/Markdown/HTML
:::

```mermaid
flowchart TD
    TRAIN["Solicitud de entrenamiento / inferencia (modelo, DType, dispositivo, SO)"]:::copper
    GATE["Guardia previa: GpuArchProfile + DTypeCompatibilityResolver + synop-pal"]:::slate
    NORM["NormChecker: explosión/desvanecimiento, cresta, elementos muertos, picos Welford"]:::copper
    LLM["Entropía y enrutamiento LLM: analyze_logit_entropy, attention_weights, moe_routing"]:::copper
    ALERT["telemetry_reports: alertas NaN/Inf/overflow y telemetría de 48B"]:::slate
    FOR["Forense: GradConflict, SNR, Heavy-Tail, sensibilidad de cuantización, CKA"]:::teal
    GC["GradientChecker: Richardson4th O(h^4), adjunción, Hessiano, determinismo"]:::teal
    JL["JacobianLens: SVD Jacobi o Hutchinson+MGS (chi_1, stable_rank)"]:::teal
    SUITE["DiagnosticsSuite: veredicto SeverityLevel e informe JSON/MD/HTML"]:::copper

    TRAIN --> GATE
    GATE --> NORM
    GATE --> LLM
    GATE --> FOR
    GATE --> GC
    GATE --> JL
    NORM --> ALERT
    LLM --> ALERT
    NORM --> SUITE
    LLM --> SUITE
    ALERT --> SUITE
    FOR --> SUITE
    GC --> SUITE
    JL --> SUITE
```

---

## 4. Diferencia frente a enfoques tradicionales

:::compare
- **Curva simple de pérdida / `print(grad.norm())` manual** | Solo detecta el problema cuando la pérdida ya explotó a `NaN`. No logra aislar en qué capa el factor de cresta superó `50`, si se alcanzó el techo de `FP8` (`448.0`), si hay conflicto entre tareas o si una transposición de autodiferenciación es incorrecta.
- **Sistema integral `synop-inspect` de SynOP** | Reúne en un solo informe `DiagnosticsSuite` la vigilancia en ejecución (`NormChecker` + alertas `NaN`/overflow), el análisis forense estadístico y de cuantización (`param_grad.rs` + `ext.rs`), la validación autodiff $O(h^4)$ (`GradientChecker`) y el diagnóstico espectral (`JacobianLens`).
:::

---

## 5. Flujo de ejecución y mapeo en 6 lenguajes de desarrollo

:::steps
1. **Validación de exactitud tras desarrollo o portado (`GradientChecker`)**: Al incorporar un kernel o capa nueva, primero se validan `Richardson4th` (`eps = 1e-3`, `rtol = 1e-4`, `atol = 1e-5`), `check_adjoint_vjp_jvp` (`16` pares de sondas) y `check_determinism_and_finiteness` (`4` ejecuciones).
2. **Inspección de salud de inicialización antes de entrenar (`JacobianLens`)**: Ejecuta `analyze_dynamical_isometry()` para revisar $\sigma_{\max}$, $\kappa$, $\chi_1$ y rango estable por capa, detectando de antemano desvanecimiento (`worst_vanishing_layer`), explosión (`worst_exploding_layer`) y colapso de rango (`worst_rank_collapse_layer`).
3. **Monitoreo en tiempo real en cada paso (`NormChecker` + alertas)**: Invoca `observe_step()` para seguir `grad_weight_ratio`, `update_weight_ratio`, `crest_factor`, `layer_flow_ratio`, `global_clip_saturation_rate` y picos z-score de Welford en línea; ante `NaN`/overflow dispara inmediatamente callbacks de alerta y logs en `stderr`.
4. **Análisis forense profundo y exportación de informe (`ext.rs` + `DiagnosticsSuite`)**: Antes de cuantizar, localiza canales atípicos con `ActivationDistributionProbe` y `QuantSensitivityForensics`, y exporta los resultados con `to_json()`/`to_markdown()`/`to_html()`.
5. **Invocación equivalente en 6 lenguajes**: `NormChecker`, `GradientChecker`, `JacobianLens` y `DiagnosticsSuite` se utilizan por igual vía C99 ABI (`synop_c_inspect.h`) desde **Rust, Python (`synop.inspect`), TypeScript (`synop-node`), C99/C++20 (`synop/inspect.hpp`), C#/Unity (`SynOP.Inspect`) y Java 23 (`rs.synop.inspect`)**.
:::

---

## 6. Limitaciones actuales y precauciones

- **Límites de diferencias finitas en puntos no diferenciables**: Cerca de las esquinas ($x = 0$) de `ReLU`, `abs` o `max`, la plantilla de 4 puntos de `Richardson4th` cruza regiones de distinta pendiente y aumenta el error numérico.
- **Diferencias finitas en baja precisión (`FP16`/`BF16`)**: Cuando el épsilon de máquina es grande domina el error de cancelación; por ello, las verificaciones estrictas de gradiente deben ejecutarse siempre en la ruta de acumulación `f64` (valor predeterminado de `synop-inspect`).
- **Varianza en estimación espectral libre de matrices**: El método Hutchinson + MGS de 2 pasadas empleado cuando `min(in, out) > 32` es una aproximación estocástica; para rastrear con precisión picos estrechos de valores singulares conviene aumentar `hutchinson_probes` y `power_iters`.

---

:::details Especificación de implementación (umbrales base de `NormChecker`, derivación `Richardson4th` y parámetros de `JacobianLens`)

**1. Diferencia central de 2.º orden vs extrapolación `Richardson4th`** (combina $t = h$ y $t = h/2$ para cancelar el término $O(h^2)$):

$$
D_4(h) = \frac{4\,D_2(h/2) - D_2(h)}{3} = \frac{-f(x + h) + 8\,f(x + h/2) - 8\,f(x - h/2) + f(x - h)}{6h}
$$

El paso óptimo es $h^* \sim \varepsilon_{\text{mach}}^{1/3} \approx 6 \times 10^{-6}$ en `Central2nd`, mientras que en `Richardson4th` es $h^* \sim \varepsilon_{\text{mach}}^{1/5} \approx 7.4 \times 10^{-4}$, permitiendo usar un `eps = 1e-3` seguro y alejado de la región de cancelación catastrófica de IEEE 754.

**2. Principales umbrales base y constantes (`norm_checker.rs` / `grad_checker.rs` / `jacobian_lens.rs`)**

| Componente / Umbral | Significado | Valor predeterminado |
| :--- | :--- | :--- |
| `update_weight_ratio` (`min`/`max`/`critical`) | Razón de actualización de parámetros `\|\|ΔW\|\|₂ / \|\|W\|\|₂` | `1e-5` / `1e-2` / `1e-1` |
| `grad_weight_ratio` (`warn`/`critical`) | Razón gradiente-peso `\|\|∇W\|\|₂ / \|\|W\|\|₂` | `1.0` / `10.0` |
| `crest_factor` (`warn`/`critical`) | Factor de cresta de outliers `L_inf / RMS` | `15.0` / `50.0` |
| `layer_flow_ratio` (`min`/`max`) | Razón de propagación de norma de gradiente entre capas vecinas | `1e-2` / `1e2` |
| `dead_fraction_warn` | Alerta por fracción de elementos exactamente `0` | `0.5` |
| `z_score_spike_threshold` | Alerta de pico de gradiente de Welford en línea | `4.0` |
| `FP8_E4M3_MAX_FINITE` / `BF16_MIN_NORMAL` | Referencia de margen de rango dinámico | `448.0` / `2^-126` |
| `LogitEntropyConfig` (`overflow` / `low` / `high`) | Desborde de logits LLM y colapso/degeneración de entropía de Shannon | `80.0` / `0.02` / `0.98` |
| `FiniteDiffMethod::Richardson4th` | Plantilla base de diferencias finitas de 4 puntos | `eps = 1e-3`, `atol = 1e-5`, `rtol = 1e-4` |
| `check_adjoint_vjp_jvp` | Sondas de adjunción basadas en producto interno de Kahan | `adjoint_probes = 16`, `determinism_trials = 4` |
| `EXACT_AUTO_MIN_DIM_THRESHOLD` | Cambio entre SVD Jacobi exacto y método libre de matrices | `32` (`JACOBI_MAX_SWEEPS = 128`) |
| `vanishing` / `exploding` / `ill_conditioned` / `rank_collapse` | Criterios de alarma de `JacobianLens` | `1e-3` / `1e2` / `1e4` / `0.15` |
| `HwTelemetrySample` | POD de temporización monotónica y marca de agua VRAM | `48B` (`align 8`, búfer en anillo sin sincronización) |
:::
