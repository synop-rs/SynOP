# 06 — Suite de diagnósticos profundos (`synop-inspect`)

:::tldr
- **Objetivo** | Detectar kernels backward erróneos, jacobianos explosivos, trampas de precisión FP8/BF16, deriva CKA y pérdida SQNR por cuantización antes de desperdiciar cómputo del clúster.
- **Orden** | Escaneo de normas y margen (`NormChecker`) -> Diferencias finitas y adjunto (`GradientChecker`) -> Isometría espectral (`JacobianLens`) -> CKA y SQNR de cuantización (`RepresentationSimilarityProbe` / `QuantSensitivityForensics`).
- **Garantía** | `#![forbid(unsafe_code)]`, 0 crates externos, bypass en reposo del 0.0% vía `ActiveSessionRegistry`, sondas deterministas L0 `PhiloxRng` y paridad en 6 lenguajes.
:::

## 1. Flujo de diagnóstico sin sobrecarga

La Capa 3b (`crates/synop-inspect`) reside estrictamente por debajo de `synop-model` sin dependencias BLAS/LAPACK y ejecuta los mismos verificadores matemáticos en pruebas de kernels CUDA, bucles de entrenamiento, runtimes UE5/Unity y compuertas CI. Cinco analizadores especializados alimentan `DiagnosticsSuite` e `InspectReport` para emitir JSON RFC 8259, Markdown y HTML SVG interactivo sin conexión.

```mermaid
flowchart TD
    subgraph Entry["Modelo / Op personalizada / Paso de entrenamiento"]
        REG["ActiveSessionRegistry<br/>Bypass 0.0% en 1 carga atómica"]
    end

    subgraph Tools["5 herramientas de diagnóstico de Capa 3b"]
        NC["NormChecker<br/>Multinorma, FP8/BF16, Welford"]
        GC["GradientChecker<br/>FD 1.º/2.º/4.º y adjunto O(1)"]
        JL["JacobianLens<br/>SVD Jacobi y Hutchinson/RR"]
        CKA["RepresentationSimilarityProbe<br/>CKA lineal y Procrustes"]
        QF["QuantSensitivityForensics<br/>SQNR N-Shadow O(1) (26 esquemas)"]
    end

    subgraph Reports["Informes unificados y exportadores"]
        DS["DiagnosticsSuite / InspectReport<br/>Hallazgos SeverityLevel y puerta CI"]
        OUT["JSON / Markdown / HTML SVG<br/>DiagnosticsCallback y Jupyter"]
    end

    REG --> NC & GC & JL & CKA & QF
    NC & GC & JL & CKA & QF --> DS --> OUT
```

:::cards
@card [CADA PASO] NormChecker
Memoria $O(1)$ por capa en cada paso. Rastrea $L_1/L_2/L_\infty/\text{RMS}$, norma espectral, cociente actualización/peso, flujo entre capas adyacentes, margen FP8 E4M3 / BF16, saturación de recorte y picos de gradiente Welford de 4.º orden.

@card [UNITARIO / CI] GradientChecker
Verifica kernels backward personalizados y HVPs de doble backward mediante `Forward1st`, `Central2nd`, `Richardson4th`, pruebas de adjunto VJP–JVP sin matrices en $O(1)$, simetría hessiana, `gradgradcheck` y determinismo bit a bit.

@card [INICIO / WARMUP] JacobianLens
Extrae SVD Jacobi cíclico exacto ($\min(m,n) \le 32$) o espectros Hutchinson + Rayleigh-Ritz sin matrices ($\sigma_{\max}, \sigma_{\min}, \kappa, \chi_1$, rango estable/efectivo), `DynamicalIsometryProfile` y `SensitivityMap`.

@card [DERIVA / ALINEACIÓN] RepresentationSimilarityProbe
Calcula `linear_cka` y `orthogonal_procrustes` entre checkpoints, capas maestro/estudiante o bloques podados para detectar colapso representacional y deriva de características.

@card [QUANT] QuantSensitivityForensics
Perfila SQNR N-Shadow en $O(1)$ sobre los 26 `QuantScheme` (más códecs propios) y genera planes `QuantRecommendationReport` / `PrecisionMap` junto con `ChannelEqualizationPlan` de SmoothQuant.
:::

## 2. Ciclo de vida de hooks y secuencia de verificación

Sin ninguna `ProbeSession` registrada, `ActiveSessionRegistry` hace cortocircuito en una única carga atómica (0.0% de sobrecarga). Las sesiones armadas transmiten muestras sin bloqueos por `StepBoundaryMarker` / `ProbeSessionStream` hacia `DiagnosticsSuite` e `InspectReport`.

```mermaid
sequenceDiagram
    autonumber
    participant Model as Modelo / Op
    participant Reg as ActiveSessionRegistry
    participant Pass as Forward / VJP
    participant Suite as DiagnosticsSuite
    participant Rep as InspectReport

    Model->>Reg: active_signature() (1 carga atómica)
    Reg-->>Pass: ProbeWeavePlan (bypass 0.0% si inactivo)
    Pass->>Suite: observe_step / GradTap / ActivationStats
    Pass->>Suite: check_adjoint_vjp_jvp / analyze_dynamical_isometry
    Suite->>Rep: agregar DiagnosticFinding + HwTelemetrySample
    Rep-->>Model: to_json() / to_html() / StopTraining si Critical
```

:::steps
#### 1. Ejecutar comprobación de normas y margen de precisión sin sobrecarga
Invoque primero `NormChecker::observe_step`. Revise `has_non_finite`, `grad_norm_z_score > 4.0`, `crest_factor > 50.0`, `update_to_weight_ratio` fuera de `[1e-5, 1e-2]`, `clip_saturation_rate > 0.5`, `fp8_e4m3_headroom_db < 0` y `bf16_min_normal_margin < 0`.

#### 2. Verificar kernels propios con gradiente por diferencias finitas
Aísle operadores sospechosos con `GradientChecker::check_scalar_grad` (`Richardson4th`, `eps=1e-3`, `rtol=1e-6`, `atol=1e-8`) y `check_determinism` (`determinism_trials=4`, `f64::to_bits` IEEE-754) para atrapar cambios de signo, strides erróneos o reducciones `atomicAdd` no deterministas en GPU.

#### 3. Auditar adjuntos VJP/JVP y valores singulares jacobianos
En capas grandes ($10^5\text{–}10^8$ params), verifique $\langle \mathrm{JVP}(v), u \rangle = \langle v, \mathrm{VJP}(u) \rangle$ con `check_adjoint_vjp_jvp` en $O(1)$ (16 sondas `PhiloxRng`) y `check_hessian_symmetry` / `check_gradgrad` para ops de 2.º orden. Ejecute `JacobianLens::analyze_dynamical_isometry` en el paso 0 y tras el calentamiento para localizar `worst_vanishing_layer`, `worst_exploding_layer` y `worst_rank_collapse_layer`.

#### 4. Ejecutar análisis forense CKA y SQNR de cuantización
Compare activaciones sanas frente a degradadas con `RepresentationSimilarityProbe::linear_cka` / `orthogonal_procrustes`. Perfile el error de cuantización con `QuantSensitivityForensics::observe_n_shadow_tap` -> `recommend_precision_map` y ecualice canales atípicos con `ActivationDistributionProbe::compute_channel_equalization`.
:::

## 3. Diferencias finitas centrales de 2.º orden vs. Richardson de 4.º orden

El error total por diferencias finitas equilibra truncamiento frente a cancelación en punto flotante: $E_{\text{total}}(h) \approx C_{\text{trunc}} h^p + C_{\text{round}} \epsilon_{\text{mach}}/h$ ($\epsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$), con paso óptimo $h^* \sim \epsilon_{\text{mach}}^{1/(p+1)}$.

:::compare
@col a Central 2.º orden — O(h^2)
$$D_c(h) = \frac{f(x + h e_i) - f(x - h e_i)}{2h} = f'(x_i) + \frac{h^2}{6} f'''(x_i) + O(h^4)$$

- **Coste y valores por defecto**: $2n$ llamadas forward; `eps = 1e-4`.
- **Paso óptimo**: $h^* \approx 6 \times 10^{-6}$, precisión techo $\sim 10^{-11}$.
- **Cuándo usarlo**: `gradcheck` estándar en capas suaves pequeñas/medianas.

@col b Richardson 4.º orden — O(h^4) (Por defecto)
$$D_R(h) = \frac{4 D_c(h/2) - D_c(h)}{3} = \frac{-f(x + h e_i) + 8 f(x + \tfrac{h}{2} e_i) - 8 f(x - \tfrac{h}{2} e_i) + f(x - h e_i)}{6h} = f'(x_i) - \frac{h^4}{120} f^{(5)}(x_i) + O(h^6)$$

- **Coste y valores por defecto**: $4n$ llamadas forward; `eps = 1e-3`.
- **Paso óptimo**: $h^* \approx 7 \times 10^{-4}$, precisión techo **$\sim 10^{-13}$** (nunca use `h = 1e-7`, que pierde ~7 dígitos por cancelación).
- **Cuándo usarlo**: Ops de alta curvatura (Softmax, LogSumExp, RMSNorm, RoPE, log-probs SDE).
:::

| Modo | Llamadas | Error | `eps` por defecto | Mejor caso de uso |
| :--- | :--- | :--- | :--- | :--- |
| `Forward1st` | $n + 1$ forward | $O(h)$ | `1e-6` | Prueba rápida en prototipado ($D_f(h) = (f(x+he_i)-f(x))/h$) |
| `Central2nd` | $2n$ forward | $O(h^2)$ | `1e-4` | `gradcheck` estándar en ops pequeñas/medianas |
| `Richardson4th` | $4n$ forward | **$O(h^4)$** | `1e-3` | Ops curvas (Softmax, RMSNorm, RoPE, SDEs) |
| `check_adjoint_vjp_jvp` | $16$ JVP + $16$ VJP | $\epsilon$ máquina | N/A | Capas de producción ($10^5\text{–}10^8$ params) en tiempo $O(1)$ vía $\langle Jv, u \rangle = \langle v, J^\top u \rangle$ |

## 4. Ejemplos ejecutables de diagnósticos (en los 6 lenguajes)

:::tabs group=lang
@tab [rs] Rust
```rust
use std::sync::Arc;
use synop_framework::{DiagnosticsCallback, DiagnosticsCallbackConfig};
use synop_inspect::{
    ActiveSessionRegistry, DiagnosticsSnapshot, FiniteDiffMethod, GradCheckConfig,
    GradientChecker, JacobianLens, LayerNormInput, NormChecker, NormCheckerConfig,
};

// Zero-overhead check: 1 atomic load returns true when no ProbeSession is attached.
let registry = ActiveSessionRegistry::new();
assert!(registry.is_detached());

// 1. 4th-order Richardson gradient check + exact Jacobi SVD
let gc = GradientChecker::new(GradCheckConfig::for_method(FiniteDiffMethod::Richardson4th));
let rep = gc.check_scalar_grad(&[0.5, -1.2], &[0.75, 4.32], |x| Ok(x.iter().map(|v| v * v * v).sum()))?;
assert!(rep.passed);

let _spec = JacobianLens::analyze_exact_matrix(&[3.0, 0.0, 4.0, 0.0, 0.0, 2.0], 3, 2)?;

// 2. Step-level NormChecker + DiagnosticsSnapshot + Trainer callback hook
let mut nc = NormChecker::new(NormCheckerConfig::default())?;
let norm_rep = nc.observe_step(1, &[LayerNormInput::new(0, "fc1", &[0.1, -0.4, 1.2, 0.8])
    .with_weight_shape(2, 2).with_grads(&[0.01, -0.02, 0.03, 0.01])], Some(1.0))?;

let snap = DiagnosticsSnapshot::new(1, "demo_mlp").with_norm_report(norm_rep);
let _json = snap.to_json();
let _cb = DiagnosticsCallback::with_probe(DiagnosticsCallbackConfig::default(),
    Arc::new(move |step, _metrics| Some(DiagnosticsSnapshot::new(step as u64, "demo_mlp"))));
```

@tab [py] Python
```python
import json, math
from synop.inspect import JacobianLens, GradientChecker, NormChecker, DiagnosticsSuite

# 1. Richardson 4th-order gradient check, O(1) VJP-JVP adjoint, 2nd-order HVP & determinism
gc = GradientChecker(method="richardson4th", eps=1e-3, rtol=1e-6, atol=1e-8)
g_rep = gc.check_scalar_grad(
    x=[0.5, -1.2, 0.8],
    analytic_grad=[3.0 * v * v for v in [0.5, -1.2, 0.8]],
    f=lambda x: sum(v * v * v for v in x),
)
assert g_rep["passed"] and g_rep["max_rel_err"] < 1e-9

adj = gc.check_adjoint_vjp_jvp(
    in_dim=3, out_dim=2,
    jvp_fn=lambda v: [2.0 * v[0] - v[1], v[1] + 3.0 * v[2]],
    vjp_fn=lambda u: [2.0 * u[0], -u[0] + u[1], 3.0 * u[1]],
)
assert adj["passed"]
assert gc.check_hessian_symmetry(dim=2, hvp_fn=lambda v: [2.0 * v[0] + v[1], v[0] + 5.0 * v[1]])["passed"]
assert gc.check_gradgrad(
    x=[0.4, -0.7], v=[1.0, -0.5], analytic_hvp=[1.5, -1.5],
    grad_fn=lambda pt: [2.0 * pt[0] + pt[1], pt[0] + 5.0 * pt[1]],
)["passed"]
assert gc.check_determinism(eval_fn=lambda: [0.125, -2.5, 1.0])["bitwise_deterministic"]

# 2. Exact Jacobian SVD, dynamical isometry profile & sensitivity map
spec = JacobianLens.analyze_exact_matrix([3.0, 0.0, 4.0, 0.0, 0.0, 2.0], out_dim=3, in_dim=2)
assert math.isclose(spec["sigma_max"], 5.0, rel_tol=1e-12)

lens = JacobianLens(power_iters=40, top_k=4, hutchinson_probes=64, seed=42)
profile = lens.analyze_dynamical_isometry([
    ("embed", 4, 4, lambda v: [1.0 * x for x in v], lambda u: [1.0 * y for y in u]),
    ("bottleneck", 4, 4, lambda v: [1e-4 * x for x in v], lambda u: [1e-4 * y for y in u]),
    ("mlp_block", 4, 4, lambda v: [250.0 * x for x in v], lambda u: [250.0 * y for y in u]),
    ("lm_head", 4, 4, lambda v: [0.95 * x for x in v], lambda u: [0.95 * y for y in u]),
])
assert profile["worst_vanishing_layer"] == 1 and profile["worst_exploding_layer"] == 2
sens = JacobianLens.sensitivity_from_matrix([1.0, 0.0, 3.0, 0.0, 2.0, 4.0], out_dim=2, in_dim=3, top_k=2)

# 3. NormChecker + DiagnosticsSuite unified dashboard (renders inline in Jupyter via _repr_html_)
nc = NormChecker(z_score_spike_threshold=4.0)
t_norms = nc.compute_tensor_norms([0.1, -0.4, 1.2, 0.8], matrix_shape=(2, 2))
print("FP8 headroom (dB):", t_norms["fp8_e4m3_headroom_db"], "spectral:", t_norms["spectral_norm"])

suite = DiagnosticsSuite(model_name="demo_mlp")
suite.observe_layer(step=1, path_id=0, layer_name="fc1", weights=[0.1, -0.4, 1.2, 0.8],
                    shape=(2, 2), grads=[0.01, -0.02, 0.03, 0.01], updates=[1e-4, -2e-4, 3e-4, 1e-4])
suite.record_jacobian(path_id=0, layer_name="fc1", spectrum_dict=spec)
suite.record_grad_check(path_id=0, name="cubic_loss", report_dict=g_rep)
assert not suite.has_critical
payload = json.loads(suite.to_json())
html = suite.to_html()
```

@tab [ts] TypeScript
```ts
import { JacobianLens, GradientChecker, NormChecker, DiagnosticsSuite } from "@synop/core";

const spec = JacobianLens.analyzeExactMatrix([4.0, 0.0, 0.0, 0.9, 0.0, 1.2], 3, 2);
const gc = new GradientChecker({ method: "richardson4th", eps: 1e-3, rtol: 1e-6, atol: 1e-8 });
const gRep = gc.checkScalarGrad([0.5, -1.2], [0.75, 4.32], (x) => x.reduce((a, v) => a + v ** 3, 0));
const tNorm = new NormChecker().computeTensorNorms([0.1, -0.4, 1.2, 0.8], [2, 2]);

using suite = new DiagnosticsSuite("ts_model");
suite.observeLayer("fc1", [0.1, -0.4, 1.2, 0.8], { shape: [2, 2], grads: [0.01, -0.02, 0.03, 0.01] });
const html: string = suite.toHtml();
```

@tab [cpp] C++20
```cpp
#include "synop/diagnostics.hpp"
using namespace synop::diagnostics;

// 4th-order Richardson gradient check + matrix-free O(1) adjoint check (-fno-exceptions clean)
const double x[2] = {0.5, -1.2}, grad[2] = {0.75, 4.32};
auto gc = grad_check_scalar(x, grad, [](std::span<const double> pt) {
    return pt[0]*pt[0]*pt[0] + pt[1]*pt[1]*pt[1];
}, FiniteDiffMethod::Richardson4th, 1e-3, 1e-6, 1e-8);

auto adj = grad_check_adjoint(
    2, 2,
    [](std::span<const double> v, std::span<double> y) { y[0] = 2.0*v[0]; y[1] = 3.0*v[1]; },
    [](std::span<const double> u, std::span<double> g) { g[0] = 2.0*u[0]; g[1] = 3.0*u[1]; });

if (gc.has_value() && gc->info.passed != 0 && adj.has_value() && adj->passed != 0) {
    auto suite = DiagnosticsSuite::create("cpp_model");
    if (suite.has_value()) {
        const float w[4] = {0.1f, -0.4f, 1.2f, 0.8f};
        const float g[4] = {0.01f, -0.02f, 0.03f, 0.01f};
        (void)suite->observe_layer(1, 0, "fc1", w, 2, 2, g);
        auto json = suite->export_json(); // RFC 8259 JSON, zero C++ exceptions
    }
}
```

@tab [cs] C# / Unity
```csharp
using SynOP.Inspect;
using SynOP.Safety;

var spec = JacobianLens.AnalyzeExactMatrix(new[] { 3.0, 0.0, 0.0, 0.0, 4.0, 0.0 }, 2, 3).Unwrap();
var gc = GradientChecker.CheckScalarGrad(
    new[] { 0.5, -1.2 }, new[] { 0.75, 4.32 },
    (ReadOnlySpan<double> pt, out double v) => { v = pt[0]*pt[0]*pt[0] + pt[1]*pt[1]*pt[1]; return SynopStatus.Ok; },
    method: FiniteDiffMethod.Richardson4th, eps: 1e-3, rtol: 1e-6, atol: 1e-8).Unwrap();

using var suite = DiagnosticsSuite.Create("unity_policy").Unwrap();
suite.ObserveLayer(
    step: 1, pathId: 0, layerName: "policy_head",
    weights: new[] { 0.1f, -0.4f, 1.2f, 0.8f }, rows: 2, cols: 2,
    grads: new[] { 0.01f, -0.02f, 0.03f, 0.01f }).Unwrap();
string html = suite.ExportHtml().Unwrap();
```

@tab [java] Java 23
```java
import rs.synop.diagnostics.*;
import rs.synop.diagnostics.Diagnostics.*;

JacobianSpectrum spec = JacobianLens.analyzeExactMatrix(
    new double[]{5.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.5}, 3, 3).unwrap();
TensorNormMetrics norms = NormChecker.computeTensorNorms(
    new float[]{0.1f, -0.4f, 1.2f, 0.8f}, 2, 2, 20).unwrap();

try (DiagnosticsSuite suite = DiagnosticsSuite.create("jvm_model").unwrap()) {
    suite.observeLayer(1L, 0, "fc1", new float[]{0.1f, -0.4f, 1.2f, 0.8f}, 2, 2,
        new float[]{0.01f, -0.02f, 0.03f, 0.01f}, null, 1.0).unwrap();
    String json = suite.exportJson().unwrap();
    String html = suite.exportHtml().unwrap();
}
```
:::

## 5. Referencia técnica

:::details Niveles de severidad de diagnóstico y umbrales
#### `SeverityLevel`, exportadores y patrón de puerta CI
- **Niveles de severidad**: `SeverityLevel::Info = 0`, `SeverityLevel::Warn = 1`, `SeverityLevel::Critical = 2`.
- **Exportadores**: `to_json()` / `export_json()` (conforme a RFC 8259; los flotantes no finitos se serializan como `null` conservando intactos `nan_count`/`pos_inf_count`), `to_markdown()` / `export_markdown()` y HTML SVG autocontenido sin conexión `to_html()` / `export_html()` (`_repr_html_()` en Jupyter).
- **Puerta CI**: Hacer fallar una prueba de humo de 10 pasos si `summary.has_critical == true` o `summary.grad_check_passed_count < summary.grad_check_count`.

```json
{
  "step": 100,
  "model_name": "transformer_7b",
  "summary": {
    "critical_count": 0, "warn_count": 1, "info_count": 0, "has_critical": false,
    "norm_layer_count": 32, "jacobian_layer_count": 8,
    "grad_check_count": 2, "grad_check_passed_count": 2
  },
  "norm_report": { "step": 100, "global_param_l2": 42.1, "global_grad_l2": 0.85, "layers": [], "flow_ratios": [] },
  "jacobian_layers": [], "grad_checks": [], "findings": []
}
```

#### Métricas de un tensor y umbrales por paso de `NormChecker`

| Métrica / Campo de configuración | Fórmula / Valor por defecto | Rango sano y disparador de severidad |
| :--- | :--- | :--- |
| `l1_norm`, `l2_norm`, `linf_norm`, `rms_norm` | $\sum \lvert x_i \rvert$, $\sqrt{\sum x_i^2}$, $\max \lvert x_i \rvert$, $\sqrt{\frac{1}{N}\sum x_i^2}$ | Comparación de escala entre anchuras |
| `crest_factor` (`crest_factor_warn` / `_critical`) | $L_\infty / \max(\text{RMS}, \epsilon)$; `15.0` / `50.0` | `Warn > 15.0`, `Critical > 50.0` (valor atípico de logit/quant) |
| `zero_fraction` (`dead_fraction_warn`) | $\frac{1}{N}\sum \mathbb{1}[x_i = 0]$; `0.5` | `Warn > 50%` (ReLU muerta / LoRA colapsado) |
| `subnormal_fraction`, `nan_count`, `pos_inf_count`, `neg_inf_count` | Subnormales `f32` IEEE-754 y conteos exactos no finitos | Cualquier no finito dispara `Critical` |
| `fp8_e4m3_headroom_db` | $20\log_{10}(448.0 / \max(L_\infty, \epsilon))$ (`FP8_E4M3_MAX_FINITE = 448.0`) | Valor negativo = desbordamiento/saturación FP8 E4M3 |
| `bf16_min_normal_margin` | $\log_{10}(\min_{x_i \neq 0}\lvert x_i \rvert / 2^{-126})$ (`BF16_MIN_NORMAL = f32::MIN_POSITIVE`) | Valor negativo = riesgo de subdesbordamiento a subnormal BF16 |
| `spectral_norm` y `stable_rank` | $\sigma_{\max}(W)$ (`spectral_power_iters = 20`) y $\lVert W \rVert_F^2 / \sigma_{\max}^2$ | Calculado cuando se pasa `matrix_shape = (rows, cols)` |
| `grad_weight_ratio_warn` / `_critical` | $\lVert \nabla W \rVert_2 / \lVert W \rVert_2$; `1.0` / `10.0` | `Warn > 1.0`, `Critical > 10.0` |
| `update_weight_ratio_min` / `_max` / `_critical` | $\lVert \Delta W \rVert_2 / \lVert W \rVert_2$; `1e-5` / `1e-2` / `1e-1` | Zona sana $10^{-4}\text{–}10^{-2}$; `Warn` fuera de `[1e-5, 1e-2]`, `Critical > 1e-1` |
| `layer_flow_ratio_min` / `_max` | $\lVert \nabla_{\text{from}} \rVert_2 / \max(\lVert \nabla_{\text{to}} \rVert_2, \epsilon)$; `1e-2` / `1e2` | `Warn` fuera de `[1e-2, 1e2]`; `Critical` fuera de `[1e-3, 1e3]` |
| `z_score_spike_threshold` / `clip_saturation_rate` | `OnlineWelfordState` de 4.º orden; `4.0` (`4.5` en `DiagnosticsCallback`) | `Warn > 4.0σ`; saturación de recorte sostenida `> 50%` indica LR excesivo |

#### Regímenes, métricas y valores por defecto de `JacobianLens`
- **SVD Jacobi cíclico exacto** ($\min(m, n) \le 32$): Materializa $J$ mediante `exact_jacobian_from_jvp` ($n$ llamadas), `exact_jacobian_from_vjp` ($m$ llamadas) o `exact_jacobian_from_fd`; ejecuta hasta 128 barridos Jacobi cíclicos `f64` en Rust puro sobre $J^\top J$ o $J J^\top$ (memoria $O(mn)$, SVD $O(\min(m,n)^3)$).
- **Hutchinson sin matrices + Rayleigh-Ritz en subespacio** ($d \ge 256$): Usa `hutchinson_probes = 32` sondas Rademacher `PhiloxRng` deterministas ($\widehat{\lVert J \rVert_F^2} = \frac{1}{P}\sum_r \lVert J z_r \rVert_2^2$) más iteración de subespacio Gram-Schmidt modificado en dos pasadas (`power_iters = 32`, `top_k = 8`, sobremuestreo `+2`) con memoria $O((m+n)k)$.

| Campo / Configuración | Fórmula / Valor por defecto | Interpretación |
| :--- | :--- | :--- |
| `sigma_max` / `sigma_min` | $\lVert J \rVert_2$ / menor valor singular | Objetivo cercano a `1.0`; `vanishing_threshold = 1e-3`, `exploding_threshold = 1e2` |
| `condition_number` ($\kappa$) | $\sigma_{\max} / \sigma_{\min}$ | `< 10` ideal; `ill_conditioned_threshold = 1e4` |
| `mean_squared_gain_chi1` ($\chi_1$) | $\lVert J \rVert_F^2 / n_{\text{in}} = \frac{1}{n_{\text{in}}}\sum_i \sigma_i^2$ | Objetivo de isometría dinámica: $\chi_1 \approx 1.0$ |
| `stable_rank` / `effective_rank` | $\lVert J \rVert_F^2 / \sigma_{\max}^2$ / $\exp(-\sum_i p_i \ln p_i)$ | Marca colapso de rango cuando $\text{stable\_rank} / \min(m, n) < 0.15$ (`rank_collapse_ratio`) |
| `cumulative_log_gain` / `SensitivityMap` | $\sum_{\ell} \ln \sigma_{\max}^{(\ell)}$ / normas $L_2$ por col y fila | Acota el escalado en profundidad ($e^{\pm 30} \approx 10^{\pm 13}$); `top_influential_inputs` revela atajos |
| `seed` / `eps` | `0x51A0_7AC0` / `1e-12` | Secuencias de sondas L0 `PhiloxRng` idénticas bit a bit |

#### Criterios de aprobación y comprobaciones de 2.º orden de `GradientChecker`
- **Aprobación elemento a elemento**: $\lvert a_i - n_i \rvert \le \text{atol} + \text{rtol} \cdot \lvert n_i \rvert$ (por defecto `rtol = 1e-4`, `atol = 1e-5`), reportando `max_abs_err`, `max_rel_err`, `mean_abs_err`, `worst_index`, `analytic_at_worst`, `numeric_at_worst` y `non_finite_count`.
- **2.º orden y determinismo**: `check_hessian_symmetry` ($u^\top H v \stackrel{?}{=} v^\top H u$), `check_gradgrad` (HVP direccional vs. diferencia finita de $\nabla f(x + tv)$) y `check_determinism` (`determinism_trials = 4`, comparación cruda `f64::to_bits` + `subnormal_count`).
:::

:::details API completa de diagnósticos y superficie FFI C99
#### Mapa de módulos Rust de `synop-inspect` (`crates/synop-inspect/src/lib.rs`)

| Módulo | Tipos y funciones públicas |
| :--- | :--- |
| `session` | `ActiveSessionRegistry`, `ProbeSession`, `StepBoundaryMarker` (seqlock 32B), `ProbeSessionStream`, `OnlineWelfordState`, `ProbeWeavePlan`, `ActiveProbeSignature` |
| `telemetry_reports` | `HwTelemetrySample` (48B), `TelemetryCollector`, `InspectReport`, `DiagnosticFinding`, `SeverityLevel` |
| `param_grad` | `ParamMatrixSpectralAnalyzer` (ESD/MP/Hill-$\alpha$), `ParamDistributionAnalyzer`, `ParamSnapshotDeltaAnalyzer`, `GradTap` (32B), `GradConflictAnalyzer`, `GradScaleAndSnrAnalyzer`, `scan_non_finite` |
| `ext` | `HessianSpectrumProbe`, `ActivationDistributionProbe`, `ChannelEqualizationPlan`, `RepresentationSimilarityProbe` (`linear_cka`, `orthogonal_procrustes`), `QuantSensitivityForensics` (`observe_n_shadow_tap`, `recommend_precision_map`), `analyze_attention_weights`, `analyze_moe_routing`, `analyze_spike_rates`, `AnalyzerPlugin` |
| `jacobian_lens` | `JacobianLens`, `JacobianLensConfig`, `JacobianSpectrumReport`, `DynamicalIsometryProfile`, `SensitivityMap` |
| `grad_checker` | `GradientChecker`, `GradCheckConfig`, `FiniteDiffMethod`, `GradCheckReport`, `AdjointCheckReport`, `HessianSymmetryReport`, `DeterminismCheckReport` |
| `norm_checker` | `NormChecker`, `NormCheckerConfig`, `LayerNormInput`, `TensorNormMetrics`, `NormCheckReport`, `LayerFlowRatio`, `FP8_E4M3_MAX_FINITE`, `BF16_MIN_NORMAL` |
| `diagnostics` | `DiagnosticsSuite`, `DiagnosticsSnapshot` (+ `synop_framework::DiagnosticsCallback`) |

#### ABI ISO C99 pura (`cpp/include/synop/synop_c_diagnostics.h`)
- **Callbacks (3)**: `SynopDiagScalarFn`, `SynopDiagVecFn`, `SynopDiagDropFn`
- **Handle opaco (1)**: `SynopDiagnosticsSuiteHandle`
- **Estructuras POD de layout fijo (5)**: `SynopJacobianSpectrumInfo` (80B), `SynopGradCheckInfo` (56B), `SynopAdjointCheckInfo` (48B), `SynopTensorNormInfo` (112B), `SynopLayerHealthInfo` (64B)
- **Constantes de stencil (3)**: `SYNOP_FD_FORWARD_1ST` (`0u`), `SYNOP_FD_CENTRAL_2ND` (`1u`), `SYNOP_FD_RICHARDSON_4TH` (`2u`)
- **Funciones C99 (16)**:
  - Jacobiano: `synop_diag_jacobian_exact_matrix`, `synop_diag_jacobian_matrix_free`, `synop_diag_jacobian_sensitivity`
  - Gradiente: `synop_diag_grad_check_scalar`, `synop_diag_grad_check_adjoint`, `synop_diag_grad_check_hessian_symmetry`
  - Normas: `synop_diag_tensor_norms`
  - Ciclo de vida y exportación de suite: `synop_diag_suite_new`, `synop_diag_suite_free`, `synop_diag_suite_observe_layer`, `synop_diag_suite_record_jacobian`, `synop_diag_suite_record_grad_check`, `synop_diag_suite_export_json`, `synop_diag_suite_export_markdown`, `synop_diag_suite_export_html`, `synop_diag_suite_has_critical`
:::

:::details Tabla de triaje: síntoma de fallo -> herramienta de diagnóstico
| Síntoma observado | Métrica / Herramienta a comprobar | Causa raíz probable | Solución concreta |
| :--- | :--- | :--- | :--- |
| La pérdida se estanca en una op nueva | `GradientChecker::check_adjoint_vjp_jvp` y `check_scalar_grad` (`Richardson4th`) | Signo invertido, transpuesta omitida o escala de reducción perdida en el VJP | Corrija la regla backward hasta que `adjoint` pase a $\epsilon$ de máquina y `Richardson4th` `< 1e-8` |
| Red profunda solo entrena capas altas; capas iniciales congeladas | `JacobianLens::analyze_dynamical_isometry` (`cumulative_log_gain`, `worst_vanishing_layer`) y `NormChecker::flow_ratios` | $\sigma_{\max} \ll 1$ o $\chi_1 \ll 1$ en cuello de botella / rama residual | Use inicialización ortogonal/muP, Pre-LN / RMSNorm o escalado residual $1/\sqrt{2L}$ |
| `NaN` súbito tras cientos de pasos sanos | `NormChecker`: `grad_norm_z_score > 4.0`, `crest_factor > 50`, `fp8_e4m3_headroom_db < 0` | Valor atípico en logits de atención o saturación FP8 E4M3 (`> 448.0`) | Active QK-Norm / soft-capping de logits, aplique SmoothQuant (`ChannelEqualizationPlan`) y `VerifiedGrads::clip_and_verify` |
| El entrenamiento oscila; los pesos derivan sin control | `update_to_weight_ratio > 1e-2` (`> 1e-1` crítico) y `clip_saturation_rate > 0.5` | LR demasiado alto o calentamiento de AdamW demasiado corto | Divida LR pico entre 2–3, alargue el calentamiento y verifique que `update_to_weight_ratio` se estabilice en $10^{-4}\text{–}10^{-2}$ |
| Pérdida silenciosa de precisión en BF16 / precisión mixta | `bf16_min_normal_margin < 0` o `subnormal_fraction` en aumento | Gradientes diminutos cayendo a subnormales BF16 o cero | Active escalado dinámico `GradScaler` o mantenga reducciones de log-prob/acumuladores en `f32` |
| Colapso representacional / LoRA | `stable_rank` / `effective_rank -> 1.0`; `zero_fraction > 0.5`; caída en `linear_cka` | Weight decay excesivo, unidades ReLU muertas o dominancia de gradiente de rango 1 | Sustituya ReLU por SiLU/GELU, fije weight decay 0 en normas/sesgos e inspeccione `GradConflictAnalyzer` |
| Misma semilla produce curvas de pérdida distintas | `GradientChecker::check_determinism` (`bitwise_deterministic == false`) | `atomicAdd` no determinista en GPU, dropout sin semilla o condición de carrera | Active reducciones deterministas y propague semillas L0 `PhiloxRng` en todas las ops estocásticas |
| Optimizador de 2.º orden / MAML / meta-gradiente diverge | `GradientChecker::check_hessian_symmetry` y `check_gradgrad` | Grafo HVP de segundo orden asimétrico u obsoleto ($u^\top H v \neq v^\top H u$) | Conserve limpiamente el grafo de primer orden y verifique simetría HVP `< 1e-6` antes de entrenar |
:::
