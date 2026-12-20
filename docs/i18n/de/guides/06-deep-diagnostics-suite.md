# 06 — Deep Diagnostics Suite (`synop-inspect`)

:::tldr
- **Ziel** | Fehlerhafte Custom-Backward-Kernel, explodierende Jacobi-Matrizen, FP8/BF16-Präzisionsfallen, CKA-Drift und Quantisierungs-SQNR-Verluste abfangen, bevor Cluster-Rechenzeit verbrannt wird.
- **Reihenfolge** | Norm- & Headroom-Scan (`NormChecker`) -> Finite-Diff- & Adjoint-Check (`GradientChecker`) -> Spektrale Isometrie (`JacobianLens`) -> CKA & Quant-SQNR (`RepresentationSimilarityProbe` / `QuantSensitivityForensics`).
- **Garantie** | `#![forbid(unsafe_code)]`, 0 externe Crates, 0.0 % Idle-Bypass via `ActiveSessionRegistry`, deterministische L0-`PhiloxRng`-Probes und 6-Sprachen-Parität.
:::

## 1. Zero-Overhead-Diagnostik-Workflow

Schicht 3b (`crates/synop-inspect`) liegt strikt unterhalb von `synop-model` ohne BLAS-/LAPACK-Abhängigkeiten und führt dieselben mathematischen Verifier in CUDA-Kernel-Tests, Trainingsschleifen, UE5/Unity-Laufzeiten und CI-Gates aus. Fünf spezialisierte Analyzer speisen `DiagnosticsSuite` und `InspectReport`, um RFC-8259-JSON, Markdown und offline-fähiges interaktives SVG-HTML auszugeben.

```mermaid
flowchart TD
    subgraph Entry["Modell / Custom-Op / Trainingsschritt"]
        REG["ActiveSessionRegistry<br/>1-Load 0.0% Idle-Bypass"]
    end

    subgraph Tools["5 Schicht-3b-Diagnostik-Werkzeuge"]
        NC["NormChecker<br/>Multi-Norm, FP8/BF16, Welford"]
        GC["GradientChecker<br/>FD 1./2./4. &amp; O(1)-Adjoint"]
        JL["JacobianLens<br/>Jacobi-SVD &amp; Hutchinson/RR"]
        CKA["RepresentationSimilarityProbe<br/>Lineares CKA &amp; Procrustes"]
        QF["QuantSensitivityForensics<br/>N-Shadow O(1) SQNR (26 Schemata)"]
    end

    subgraph Reports["Einheitliche Berichte & Exporter"]
        DS["DiagnosticsSuite / InspectReport<br/>SeverityLevel-Befunde &amp; CI-Gate"]
        OUT["JSON / Markdown / SVG-HTML<br/>DiagnosticsCallback &amp; Jupyter"]
    end

    REG --> NC & GC & JL & CKA & QF
    NC & GC & JL & CKA & QF --> DS --> OUT
```

:::cards
@card [EVERY STEP] NormChecker
$O(1)$-Speicher pro Schicht in jedem Schritt. Verfolgt $L_1/L_2/L_\infty/\text{RMS}$, Spektralnorm, Update-zu-Gewicht-Verhältnis, Fluss zwischen Nachbarschichten, FP8-E4M3-/BF16-Headroom, Clip-Sättigung und Welford-Gradientenspikes 4. Ordnung.

@card [UNIT / CI] GradientChecker
Verifiziert eigene Backward-Kernel und Double-Backward-HVPs über `Forward1st`, `Central2nd`, `Richardson4th`, matrixfreie $O(1)$-VJP–JVP-Adjoint-Tests, Hesse-Symmetrie, `gradgradcheck` und bitgenauen Determinismus.

@card [INIT / WARMUP] JacobianLens
Berechnet exakte zyklische Jacobi-SVD ($\min(m,n) \le 32$) oder matrixfreie Hutchinson- + Rayleigh-Ritz-Spektren ($\sigma_{\max}, \sigma_{\min}, \kappa, \chi_1$, stabiler/effektiver Rang), `DynamicalIsometryProfile` und `SensitivityMap`.

@card [DRIFT / ALIGN] RepresentationSimilarityProbe
Berechnet `linear_cka` und `orthogonal_procrustes` über Checkpoints, Teacher/Student-Schichten oder geprunte Blöcke hinweg, um Repräsentationskollaps und Feature-Drift zu erkennen.

@card [QUANT] QuantSensitivityForensics
Profiliert N-Shadow-$O(1)$-SQNR über alle 26 `QuantScheme`s (plus eigene Codecs) und erzeugt `QuantRecommendationReport`- / `PrecisionMap`-Pläne samt SmoothQuant-`ChannelEqualizationPlan`.
:::

## 2. Hook-Lebenszyklus & Verifikationssequenz

Ist keine `ProbeSession` registriert, schaltet `ActiveSessionRegistry` nach einem einzigen atomaren Load ab (0.0 % Overhead). Aktivierte Sessions streamen Taps über lockfreie `StepBoundaryMarker` / `ProbeSessionStream` in `DiagnosticsSuite` und `InspectReport`.

```mermaid
sequenceDiagram
    autonumber
    participant Model as Modell / Op
    participant Reg as ActiveSessionRegistry
    participant Pass as Forward / VJP
    participant Suite as DiagnosticsSuite
    participant Rep as InspectReport

    Model->>Reg: active_signature() (1 atomarer Load)
    Reg-->>Pass: ProbeWeavePlan (0.0% Bypass bei Leerlauf)
    Pass->>Suite: observe_step / GradTap / ActivationStats
    Pass->>Suite: check_adjoint_vjp_jvp / analyze_dynamical_isometry
    Suite->>Rep: DiagnosticFinding + HwTelemetrySample aggregieren
    Rep-->>Model: to_json() / to_html() / StopTraining bei Critical
```

:::steps
#### 1. Zero-Overhead-Norm- und Präzisions-Headroom-Prüfung ausführen
Starten Sie mit `NormChecker::observe_step`. Prüfen Sie `has_non_finite`, `grad_norm_z_score > 4.0`, `crest_factor > 50.0`, `update_to_weight_ratio` außerhalb von `[1e-5, 1e-2]`, `clip_saturation_rate > 0.5`, `fp8_e4m3_headroom_db < 0` und `bf16_min_normal_margin < 0`.

#### 2. Eigene Kernel per Finite-Differenzen-Gradientenprüfung verifizieren
Isolieren Sie verdächtige Ops mit `GradientChecker::check_scalar_grad` (`Richardson4th`, `eps=1e-3`, `rtol=1e-6`, `atol=1e-8`) und `check_determinism` (`determinism_trials=4`, IEEE-754-`f64::to_bits`), um Vorzeichenfehler, falsche Strides oder nicht-deterministische GPU-`atomicAdd`-Reduktionen zu finden.

#### 3. VJP/JVP-Adjoints & Jacobi-Singulärwerte auditieren
Prüfen Sie bei großen Schichten ($10^5\text{–}10^8$ Parameter) $\langle \mathrm{JVP}(v), u \rangle = \langle v, \mathrm{VJP}(u) \rangle$ über $O(1)$-`check_adjoint_vjp_jvp` (16 `PhiloxRng`-Probes) sowie `check_hessian_symmetry` / `check_gradgrad` für Ops 2. Ordnung. Führen Sie `JacobianLens::analyze_dynamical_isometry` bei Schritt 0 und nach dem Warmup aus, um `worst_vanishing_layer`, `worst_exploding_layer` und `worst_rank_collapse_layer` zu lokalisieren.

#### 4. CKA- & Quantisierungs-SQNR-Forensik ausführen
Vergleichen Sie gesunde und degradierte Aktivierungen mit `RepresentationSimilarityProbe::linear_cka` / `orthogonal_procrustes`. Profilieren Sie Quantisierungsfehler via `QuantSensitivityForensics::observe_n_shadow_tap` -> `recommend_precision_map` und glätten Sie Ausreißerkanäle mit `ActivationDistributionProbe::compute_channel_equalization`.
:::

## 3. Zentrale 2. Ordnung vs. Richardson 4. Ordnung bei finiten Differenzen

Der Gesamtfehler finiter Differenzen balanciert Abbruchfehler gegen Gleitkomma-Auslöschung: $E_{\text{total}}(h) \approx C_{\text{trunc}} h^p + C_{\text{round}} \epsilon_{\text{mach}}/h$ ($\epsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$), woraus sich die optimale Schrittweite $h^* \sim \epsilon_{\text{mach}}^{1/(p+1)}$ ergibt.

:::compare
@col a Zentral 2. Ordnung — O(h^2)
$$D_c(h) = \frac{f(x + h e_i) - f(x - h e_i)}{2h} = f'(x_i) + \frac{h^2}{6} f'''(x_i) + O(h^4)$$

- **Kosten & Defaults**: $2n$ Forward-Aufrufe; Standard `eps = 1e-4`.
- **Optimale Schrittweite**: $h^* \approx 6 \times 10^{-6}$, maximale Genauigkeit $\sim 10^{-11}$.
- **Einsatz**: Standard-`gradcheck` auf kleinen/mittleren glatten Schichten.

@col b Richardson 4. Ordnung — O(h^4) (Standard)
$$D_R(h) = \frac{4 D_c(h/2) - D_c(h)}{3} = \frac{-f(x + h e_i) + 8 f(x + \tfrac{h}{2} e_i) - 8 f(x - \tfrac{h}{2} e_i) + f(x - h e_i)}{6h} = f'(x_i) - \frac{h^4}{120} f^{(5)}(x_i) + O(h^6)$$

- **Kosten & Defaults**: $4n$ Forward-Aufrufe; Standard `eps = 1e-3`.
- **Optimale Schrittweite**: $h^* \approx 7 \times 10^{-4}$, maximale Genauigkeit **$\sim 10^{-13}$** (niemals `h = 1e-7` wählen — das kostet ~7 Stellen durch Auslöschung).
- **Einsatz**: Stark gekrümmte Ops (Softmax, LogSumExp, RMSNorm, RoPE, SDE-Log-Probs).
:::

| Modus | Aufrufe | Fehler | Standard-`eps` | Bester Einsatzbereich |
| :--- | :--- | :--- | :--- | :--- |
| `Forward1st` | $n + 1$ Forward | $O(h)$ | `1e-6` | Schneller Prototyping-Smoke-Check ($D_f(h) = (f(x+he_i)-f(x))/h$) |
| `Central2nd` | $2n$ Forward | $O(h^2)$ | `1e-4` | Standard-`gradcheck` für kleine/mittlere Ops |
| `Richardson4th` | $4n$ Forward | **$O(h^4)$** | `1e-3` | Gekrümmte Ops (Softmax, RMSNorm, RoPE, SDEs) |
| `check_adjoint_vjp_jvp` | $16$ JVP + $16$ VJP | Maschinen-$\epsilon$ | k. A. | Produktivschichten ($10^5\text{–}10^8$ Parameter) in $O(1)$-Zeit via $\langle Jv, u \rangle = \langle v, J^\top u \rangle$ |

## 4. Lauffähige Diagnostik-Beispiele (alle 6 Sprachen)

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

## 5. Detailreferenz

:::details Diagnostik-Schweregrade & Schwellenwerte
#### `SeverityLevel`, Exporter & CI-Gate-Muster
- **Schweregrade**: `SeverityLevel::Info = 0`, `SeverityLevel::Warn = 1`, `SeverityLevel::Critical = 2`.
- **Exporter**: `to_json()` / `export_json()` (RFC-8259-konform; nicht-endliche Floats serialisieren als `null`, während exakte `nan_count`/`pos_inf_count` erhalten bleiben), `to_markdown()` / `export_markdown()` und eigenständiges Offline-SVG `to_html()` / `export_html()` (`_repr_html_()` in Jupyter).
- **CI-Gate**: Lassen Sie einen 10-Schritt-Smoke-Test fehlschlagen, wenn `summary.has_critical == true` oder `summary.grad_check_passed_count < summary.grad_check_count`.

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

#### `NormChecker` Einzeltensor-Metriken & Schritt-Schwellenwerte

| Metrik / Config-Feld | Formel / Default | Gesunder Bereich & Auslöser |
| :--- | :--- | :--- |
| `l1_norm`, `l2_norm`, `linf_norm`, `rms_norm` | $\sum \lvert x_i \rvert$, $\sqrt{\sum x_i^2}$, $\max \lvert x_i \rvert$, $\sqrt{\frac{1}{N}\sum x_i^2}$ | Skalenvergleich über Breiten hinweg |
| `crest_factor` (`crest_factor_warn` / `_critical`) | $L_\infty / \max(\text{RMS}, \epsilon)$; `15.0` / `50.0` | `Warn > 15.0`, `Critical > 50.0` (Logit-/Quant-Ausreißer) |
| `zero_fraction` (`dead_fraction_warn`) | $\frac{1}{N}\sum \mathbb{1}[x_i = 0]$; `0.5` | `Warn > 50%` (tote ReLUs / kollabiertes LoRA) |
| `subnormal_fraction`, `nan_count`, `pos_inf_count`, `neg_inf_count` | IEEE-754-`f32`-Subnormals & exakte nicht-endliche Zähler | Jeder nicht-endliche Wert löst `Critical` aus |
| `fp8_e4m3_headroom_db` | $20\log_{10}(448.0 / \max(L_\infty, \epsilon))$ (`FP8_E4M3_MAX_FINITE = 448.0`) | Negativer Wert = FP8-E4M3-Überlauf/Sättigung |
| `bf16_min_normal_margin` | $\log_{10}(\min_{x_i \neq 0}\lvert x_i \rvert / 2^{-126})$ (`BF16_MIN_NORMAL = f32::MIN_POSITIVE`) | Negativer Wert = BF16-Subnormal-Underflow-Risiko |
| `spectral_norm` & `stable_rank` | $\sigma_{\max}(W)$ (`spectral_power_iters = 20`) & $\lVert W \rVert_F^2 / \sigma_{\max}^2$ | Berechnet, sobald `matrix_shape = (rows, cols)` übergeben wird |
| `grad_weight_ratio_warn` / `_critical` | $\lVert \nabla W \rVert_2 / \lVert W \rVert_2$; `1.0` / `10.0` | `Warn > 1.0`, `Critical > 10.0` |
| `update_weight_ratio_min` / `_max` / `_critical` | $\lVert \Delta W \rVert_2 / \lVert W \rVert_2$; `1e-5` / `1e-2` / `1e-1` | Gesunder Bereich $10^{-4}\text{–}10^{-2}$; `Warn` außerhalb `[1e-5, 1e-2]`, `Critical > 1e-1` |
| `layer_flow_ratio_min` / `_max` | $\lVert \nabla_{\text{from}} \rVert_2 / \max(\lVert \nabla_{\text{to}} \rVert_2, \epsilon)$; `1e-2` / `1e2` | `Warn` außerhalb `[1e-2, 1e2]`; `Critical` außerhalb `[1e-3, 1e3]` |
| `z_score_spike_threshold` / `clip_saturation_rate` | `OnlineWelfordState` 4. Ordnung; `4.0` (`4.5` in `DiagnosticsCallback`) | `Warn > 4.0σ`; anhaltende Clip-Sättigung `> 50%` deutet auf zu hohe LR hin |

#### `JacobianLens`-Regimes, Metriken & Defaults
- **Exakte zyklische Jacobi-SVD** ($\min(m, n) \le 32$): Materialisiert $J$ via `exact_jacobian_from_jvp` ($n$ Aufrufe), `exact_jacobian_from_vjp` ($m$ Aufrufe) oder `exact_jacobian_from_fd`; führt bis zu 128 reine Rust-`f64`-Jacobi-Sweeps auf $J^\top J$ oder $J J^\top$ aus ($O(mn)$-Speicher, $O(\min(m,n)^3)$-SVD).
- **Matrixfreies Hutchinson + Subspace-Rayleigh-Ritz** ($d \ge 256$): Nutzt `hutchinson_probes = 32` deterministische `PhiloxRng`-Rademacher-Probes ($\widehat{\lVert J \rVert_F^2} = \frac{1}{P}\sum_r \lVert J z_r \rVert_2^2$) plus zweistufige Modified-Gram-Schmidt-Subraumiteration (`power_iters = 32`, `top_k = 8`, Oversampling `+2`) bei $O((m+n)k)$-Speicher.

| Feld / Config | Formel / Default | Interpretation |
| :--- | :--- | :--- |
| `sigma_max` / `sigma_min` | $\lVert J \rVert_2$ / kleinster Singulärwert | Ziel nahe `1.0`; `vanishing_threshold = 1e-3`, `exploding_threshold = 1e2` |
| `condition_number` ($\kappa$) | $\sigma_{\max} / \sigma_{\min}$ | `< 10` ideal; `ill_conditioned_threshold = 1e4` |
| `mean_squared_gain_chi1` ($\chi_1$) | $\lVert J \rVert_F^2 / n_{\text{in}} = \frac{1}{n_{\text{in}}}\sum_i \sigma_i^2$ | Ziel dynamischer Isometrie: $\chi_1 \approx 1.0$ |
| `stable_rank` / `effective_rank` | $\lVert J \rVert_F^2 / \sigma_{\max}^2$ / $\exp(-\sum_i p_i \ln p_i)$ | Meldet Rangkollaps, wenn $\text{stable\_rank} / \min(m, n) < 0.15$ (`rank_collapse_ratio`) |
| `cumulative_log_gain` / `SensitivityMap` | $\sum_{\ell} \ln \sigma_{\max}^{(\ell)}$ / Spalten- & Zeilen-$L_2$-Normen | Begrenzt Tiefenskalierung ($e^{\pm 30} \approx 10^{\pm 13}$); `top_influential_inputs` deckt Shortcuts auf |
| `seed` / `eps` | `0x51A0_7AC0` / `1e-12` | Bit-identische L0-`PhiloxRng`-Probe-Sequenzen |

#### `GradientChecker`-Bestehenskriterien & Prüfungen 2. Ordnung
- **Elementweises Kriterium**: $\lvert a_i - n_i \rvert \le \text{atol} + \text{rtol} \cdot \lvert n_i \rvert$ (Defaults `rtol = 1e-4`, `atol = 1e-5`), Ausgabe von `max_abs_err`, `max_rel_err`, `mean_abs_err`, `worst_index`, `analytic_at_worst`, `numeric_at_worst` und `non_finite_count`.
- **2. Ordnung & Determinismus**: `check_hessian_symmetry` ($u^\top H v \stackrel{?}{=} v^\top H u$), `check_gradgrad` (gerichteter HVP vs. finite Differenz von $\nabla f(x + tv)$) und `check_determinism` (`determinism_trials = 4`, direkter `f64::to_bits`-Vergleich + `subnormal_count`).
:::

:::details Vollständige Diagnostik-API & C99-FFI-Oberfläche
#### Rust-`synop-inspect`-Modulkarte (`crates/synop-inspect/src/lib.rs`)

| Modul | Öffentliche Typen & Funktionen |
| :--- | :--- |
| `session` | `ActiveSessionRegistry`, `ProbeSession`, `StepBoundaryMarker` (32B Seqlock), `ProbeSessionStream`, `OnlineWelfordState`, `ProbeWeavePlan`, `ActiveProbeSignature` |
| `telemetry_reports` | `HwTelemetrySample` (48B), `TelemetryCollector`, `InspectReport`, `DiagnosticFinding`, `SeverityLevel` |
| `param_grad` | `ParamMatrixSpectralAnalyzer` (ESD/MP/Hill-$\alpha$), `ParamDistributionAnalyzer`, `ParamSnapshotDeltaAnalyzer`, `GradTap` (32B), `GradConflictAnalyzer`, `GradScaleAndSnrAnalyzer`, `scan_non_finite` |
| `ext` | `HessianSpectrumProbe`, `ActivationDistributionProbe`, `ChannelEqualizationPlan`, `RepresentationSimilarityProbe` (`linear_cka`, `orthogonal_procrustes`), `QuantSensitivityForensics` (`observe_n_shadow_tap`, `recommend_precision_map`), `analyze_attention_weights`, `analyze_moe_routing`, `analyze_spike_rates`, `AnalyzerPlugin` |
| `jacobian_lens` | `JacobianLens`, `JacobianLensConfig`, `JacobianSpectrumReport`, `DynamicalIsometryProfile`, `SensitivityMap` |
| `grad_checker` | `GradientChecker`, `GradCheckConfig`, `FiniteDiffMethod`, `GradCheckReport`, `AdjointCheckReport`, `HessianSymmetryReport`, `DeterminismCheckReport` |
| `norm_checker` | `NormChecker`, `NormCheckerConfig`, `LayerNormInput`, `TensorNormMetrics`, `NormCheckReport`, `LayerFlowRatio`, `FP8_E4M3_MAX_FINITE`, `BF16_MIN_NORMAL` |
| `diagnostics` | `DiagnosticsSuite`, `DiagnosticsSnapshot` (+ `synop_framework::DiagnosticsCallback`) |

#### Reine ISO-C99-ABI (`cpp/include/synop/synop_c_diagnostics.h`)
- **Callbacks (3)**: `SynopDiagScalarFn`, `SynopDiagVecFn`, `SynopDiagDropFn`
- **Opakes Handle (1)**: `SynopDiagnosticsSuiteHandle`
- **POD-Structs mit festem Layout (5)**: `SynopJacobianSpectrumInfo` (80B), `SynopGradCheckInfo` (56B), `SynopAdjointCheckInfo` (48B), `SynopTensorNormInfo` (112B), `SynopLayerHealthInfo` (64B)
- **Stencil-Konstanten (3)**: `SYNOP_FD_FORWARD_1ST` (`0u`), `SYNOP_FD_CENTRAL_2ND` (`1u`), `SYNOP_FD_RICHARDSON_4TH` (`2u`)
- **C99-Funktionen (16)**:
  - Jacobi: `synop_diag_jacobian_exact_matrix`, `synop_diag_jacobian_matrix_free`, `synop_diag_jacobian_sensitivity`
  - Gradient: `synop_diag_grad_check_scalar`, `synop_diag_grad_check_adjoint`, `synop_diag_grad_check_hessian_symmetry`
  - Normen: `synop_diag_tensor_norms`
  - Suite-Lebenszyklus & Export: `synop_diag_suite_new`, `synop_diag_suite_free`, `synop_diag_suite_observe_layer`, `synop_diag_suite_record_jacobian`, `synop_diag_suite_record_grad_check`, `synop_diag_suite_export_json`, `synop_diag_suite_export_markdown`, `synop_diag_suite_export_html`, `synop_diag_suite_has_critical`
:::

:::details Triage-Tabelle: Fehlersymptom -> Diagnostik-Werkzeug
| Beobachtetes Symptom | Zu prüfende Metrik / Werkzeug | Wahrscheinliche Ursache | Konkreter Fix |
| :--- | :--- | :--- | :--- |
| Loss stagniert bei neuem Custom-Op | `GradientChecker::check_adjoint_vjp_jvp` & `check_scalar_grad` (`Richardson4th`) | Vorzeichenfehler, fehlende Transponierung oder vergessener Reduktionsfaktor im Custom-VJP | Backward-Regel korrigieren, bis `adjoint` bis Maschinen-$\epsilon$ und `Richardson4th` `< 1e-8` bestehen |
| Tiefer Stack trainiert nur obere Schichten; frühe eingefroren | `JacobianLens::analyze_dynamical_isometry` (`cumulative_log_gain`, `worst_vanishing_layer`) & `NormChecker::flow_ratios` | $\sigma_{\max} \ll 1$ oder $\chi_1 \ll 1$ im Engpass- / Residual-Zweig | Orthogonale/muP-Initialisierung, Pre-LN / RMSNorm oder $1/\sqrt{2L}$-Residual-Skalierung nutzen |
| Plötzliches `NaN` nach Hunderten gesunden Schritten | `NormChecker`: `grad_norm_z_score > 4.0`, `crest_factor > 50`, `fp8_e4m3_headroom_db < 0` | Attention-Logit-Ausreißer oder FP8-E4M3-Sättigung (`> 448.0`) | QK-Norm / Logit-Soft-Capping aktivieren, SmoothQuant (`ChannelEqualizationPlan`) anwenden, `VerifiedGrads::clip_and_verify` nutzen |
| Training oszilliert; Gewichte driften stark | `update_to_weight_ratio > 1e-2` (`> 1e-1` kritisch) & `clip_saturation_rate > 0.5` | LR zu hoch oder AdamW-Warmup zu kurz | Peak-LR um Faktor 2–3 senken, Warmup verlängern, prüfen dass `update_to_weight_ratio` in $10^{-4}\text{–}10^{-2}$ liegt |
| Stiller Präzisionsverlust in BF16 / Mixed Precision | `bf16_min_normal_margin < 0` oder steigende `subnormal_fraction` | Winzige Gradienten rutschen in BF16-Subnormals oder Null | Dynamisches Loss-Scaling via `GradScaler` aktivieren oder Log-Prob-/Akkumulator-Reduktionen in `f32` belassen |
| Repräsentations- / LoRA-Kollaps | `stable_rank` / `effective_rank -> 1.0`; `zero_fraction > 0.5`; fallendes `linear_cka` | Zu hoher Weight Decay, tote ReLU-Einheiten oder Rang-1-Gradientendominanz | ReLU durch SiLU/GELU ersetzen, Weight Decay auf Norms/Biases auf 0 setzen, `GradConflictAnalyzer` prüfen |
| Gleicher Seed liefert unterschiedliche Loss-Kurven | `GradientChecker::check_determinism` (`bitwise_deterministic == false`) | Nicht-deterministisches GPU-`atomicAdd`, ungeseedetes Dropout oder Race | Deterministische Reduktionen aktivieren und L0-`PhiloxRng`-Seeds durch alle stochastischen Ops fädeln |
| 2.-Ordnung-Optimierer / MAML / Meta-Grad divergiert | `GradientChecker::check_hessian_symmetry` & `check_gradgrad` | Asymmetrischer oder veralteter HVP-Graph 2. Ordnung ($u^\top H v \neq v^\top H u$) | Graph 1. Ordnung sauber beibehalten und HVP-Symmetrie vor Trainingsstart auf `< 1e-6` prüfen |
:::
