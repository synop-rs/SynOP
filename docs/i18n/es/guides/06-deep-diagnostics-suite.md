# 06 — Suite de diagnóstico profundo (`synop-inspect`)

Los errores numéricos silenciosos —reglas backward personalizadas incorrectas, jacobianos de capa que explotan o se desvanecen, picos de gradiente, desbordamiento en FP8 o kernels no deterministas— desperdician días de cómputo.

La **Suite de diagnóstico profundo de SynOP** (`crates/synop-inspect`, `#![forbid(unsafe_code)]`, **0 crates externos**) ofrece a los ingenieros introspección en tiempo real con rigor matemático en **los 6 lenguajes** (Rust, Python, TypeScript, C99/C++20, C#/Unity, Java 23 / KMP).

---

## 1. Visión general de la arquitectura

```mermaid
flowchart TD
    M["Modelo / Op personalizado / Paso de entrenamiento"] --> JL["JacobianLens<br/>SVD de Jacobi exacto y sin matriz<br/>Hutchinson / Rayleigh-Ritz"]
    M --> GC["GradientChecker<br/>Forward 1st / Central 2nd /<br/>Richardson 4th / Adjunto O(1) /<br/>Simetría del Hessiano / Determinismo"]
    M --> NC["NormChecker<br/>L1/L2/Linf/RMS/Espectral/StableRank<br/>Margen FP8 y BF16<br/>Update-to-Weight y picos Welford"]

    JL & GC & NC --> DS["DiagnosticsSuite"]
    DS --> JSON["JSON RFC 8259"]
    DS --> MD["Informe Markdown"]
    DS --> HTML["HTML SVG interactivo autónomo<br/>(+ Jupyter _repr_html_())"]
    DS --> CB["DiagnosticsCallback<br/>(Hook de entrenador del framework)"]
```

---

## 2. `JacobianLens` — Análisis espectral y de isometría dinámica

Analiza la sensibilidad lineal local $J = \frac{\partial f(x)}{\partial x}$ para diagnosticar propagación de señales que se desvanecen o explotan y problemas de mal condicionamiento:

- **SVD de Jacobi exacto**: materializa el jacobiano completo mediante sondeo JVP/diferencias finitas para capas pequeñas o medianas y calcula los valores singulares exactos $\sigma_1 \ge \dots \ge \sigma_r$, el número de condición $\kappa = \sigma_1 / \sigma_r$, la norma de Frobenius, el rango efectivo y el rango estable $\|J\|_F^2 / \|J\|_2^2$.
- **Análisis espectral a gran escala sin matriz**: para capas de alta dimensión donde materializar $J$ resulta inviable:
  - **Estimador de traza de Hutchinson** (sondas de Rademacher/gaussianas) para $\|J\|_F^2 = \mathrm{tr}(J^\top J)$
  - **Rayleigh-Ritz / iteración de potencias** mediante clausuras JVP y VJP para los mayores valores singulares $\sigma_{\max}$
- **Perfil multicapa de isometría dinámica**: rastrea la dispersión de los valores singulares a lo largo de la profundidad para verificar si la varianza de la señal permanece cerca de $1.0$ a través de pilas profundas residuales o de atención.
- **Mapa de sensibilidad direccional**: identifica qué coordenadas de entrada ejercen la máxima sensibilidad sobre la salida.

---

## 3. `GradientChecker` — Verificación numérica y adjunta en 4 modos

Verifica pasadas hacia atrás analíticas (`autograd` o kernels personalizados) con precisión matemática:

| Modo | Fórmula / Método | Error de truncamiento | Ideal para |
| :--- | :--- | :--- | :--- |
| **`Forward1st`** | $\frac{f(x + h e_i) - f(x)}{h}$ | $O(h)$ | Comprobaciones rápidas de cordura |
| **`Central2nd`** | $\frac{f(x + h e_i) - f(x - h e_i)}{2h}$ | $O(h^2)$ | `gradcheck` estándar en producción |
| **`Richardson4th`** | $\frac{4 D_c(h/2) - D_c(h)}{3}$ | **$O(h^4)$** | Verificación de alta precisión en kernels sensibles (Softmax, RMSNorm, RoPE, SDEs) |
| **Prueba adjunta VJP–JVP `O(1)`** | $\langle \mathrm{JVP}(v), u \rangle \stackrel{?}{=} \langle v, \mathrm{VJP}(u) \rangle$ | $\epsilon$ de máquina | **Tensores arbitrariamente grandes** (1M+ parámetros) en $O(1)$ llamadas forward/backward |

Comprobaciones integradas adicionales:
- **Simetría del Hessiano y `gradgradcheck` (HVP)**: verifica $v^\top H w = w^\top H v$ y diferencias finitas de segundo orden.
- **Comprobación de determinismo bit a bit**: ejecuta evaluaciones repetidas para detectar condiciones de carrera ocultas o reducciones atómicas no deterministas.

---

## 4. `NormChecker` — Multinorma, margen de precisión y detección de picos

Supervisa la salud de tensores, pesos, gradientes y actualizaciones del optimizador sin dependencias externas:

- **Métricas multinorma**: $L_1$, $L_2$, $L_\infty$, RMS, recuento de valores no finitos (`NaN`/`Inf`), fracción de ceros, **norma espectral 2D $\sigma_{\max}$** y **rango estable**.
- **Margen de baja precisión**:
  - Razón de saturación finita máxima de `FP8 E4M3` (`FP8_E4M3_MAX_FINITE = 448.0`)
  - Riesgo de subnormales / subdesbordamiento de `BF16` (`BF16_MIN_NORMAL`)
- **Razones de optimización y flujo**:
  - **Razón gradiente-a-peso** ($\|\nabla W\|_2 / \|W\|_2$)
  - **Razón actualización-a-peso** ($\|\Delta W\|_2 / \|W\|_2$, zona saludable habitualmente $10^{-4} \sim 10^{-2}$)
  - **Razón de flujo entre capas adyacentes** ($\|a_{\ell+1}\|_2 / \|a_\ell\|_2$)
- **Alertas de picos Welford en línea**: rastrea la media y varianza continuas de las normas por paso mediante `OnlineWelfordState` de 4.º orden y emite hallazgos `Warn` / `Critical` ante picos súbitos en el puntaje z.

---

## 5. `DiagnosticsSuite` y `DiagnosticsCallback`

Agrega instantáneas de `JacobianLens`, `GradientChecker` y `NormChecker` a lo largo de los pasos de entrenamiento y exporta:

- **JSON RFC 8259** (`to_json()`) para compuertas automáticas de CI e ingesta de telemetría
- **Markdown** (`to_markdown()`) para registros de experimentos y resúmenes de PR
- **HTML SVG interactivo autónomo** (`to_html()`) — cero dependencias externas de JS/CDN, se renderiza en línea en Jupyter mediante `_repr_html_()`
- **`DiagnosticsCallback`**: callback acoplable a los entrenadores de `synop-framework` para monitorización automática paso a paso durante ejecuciones de SFT, RL o preentrenamiento.

---

## 6. Inicio rápido en Python

```python
from synop.inspect import (
    JacobianLens,
    GradientChecker,
    NormChecker,
    DiagnosticsSuite,
)

# 1. Richardson 4th-order finite-difference gradient check
gc = GradientChecker(method="richardson4th", eps=1e-4, rtol=1e-6, atol=1e-8)
report = gc.check_scalar(
    fn=lambda x: sum(v * v * v for v in x),
    analytic_grad=lambda x: [3.0 * v * v for v in x],
    x=[0.5, -1.2, 0.8],
)
assert report["passed"] and report["max_rel_err"] < 1e-9

# 2. Exact Jacobian SVD & dynamical isometry
jl = JacobianLens()
spec = jl.analyze_dense_jacobian([[2.0, 0.0], [0.0, 0.5]])
print("singular_values:", spec["singular_values"], "cond:", spec["condition_number"])

# 3. Norm health + FP8 headroom + Welford spike detection
nc = NormChecker()
norms = nc.compute_tensor_norms([0.1, -0.4, 1.2, 0.8], rows=2, cols=2)

# 4. Unified suite -> JSON / Markdown / Interactive SVG HTML
suite = DiagnosticsSuite()
suite.record_step(step=1, grad_check=report, norm_layers={"fc1": norms})
html_dashboard = suite.to_html()
```
