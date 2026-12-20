# 06 — Deep Diagnostics Suite (`synop-inspect`)

:::tldr
- **Goal** | Catch wrong custom backward kernels, exploding Jacobians, FP8/BF16 precision traps, CKA drift, and quantization SQNR loss before burning cluster compute.
- **Order** | Norm & headroom scan (`NormChecker`) -> Finite-diff & adjoint check (`GradientChecker`) -> Spectral isometry (`JacobianLens`) -> CKA & Quant SQNR (`RepresentationSimilarityProbe` / `QuantSensitivityForensics`).
- **Guarantee** | `#![forbid(unsafe_code)]`, 0 external crates, 0.0% idle bypass via `ActiveSessionRegistry`, deterministic L0 `PhiloxRng` probes, and 6-language parity.
:::

## 1. Zero-Overhead Diagnostic Workflow

Layer 3b (`crates/synop-inspect`) sits strictly below `synop-model` with zero BLAS/LAPACK dependencies, running the same mathematical verifiers inside CUDA kernel tests, training loops, UE5/Unity runtimes, and CI gates. Five specialized analyzers feed `DiagnosticsSuite` and `InspectReport` to emit RFC 8259 JSON, Markdown, and offline interactive SVG HTML.

```mermaid
flowchart TD
    subgraph Entry["Model / Custom Op / Training Step"]
        REG["ActiveSessionRegistry<br/>1-load 0.0% idle bypass"]
    end

    subgraph Tools["5 Layer-3b Diagnostic Tools"]
        NC["NormChecker<br/>Multi-norm, FP8/BF16, Welford"]
        GC["GradientChecker<br/>FD 1st/2nd/4th &amp; O(1) Adjoint"]
        JL["JacobianLens<br/>Jacobi SVD &amp; Hutchinson/RR"]
        CKA["RepresentationSimilarityProbe<br/>Linear CKA &amp; Procrustes"]
        QF["QuantSensitivityForensics<br/>N-Shadow O(1) SQNR (26 schemes)"]
    end

    subgraph Reports["Unified Reports & Exporters"]
        DS["DiagnosticsSuite / InspectReport<br/>SeverityLevel findings &amp; CI gate"]
        OUT["JSON / Markdown / SVG HTML<br/>DiagnosticsCallback &amp; Jupyter"]
    end

    REG --> NC & GC & JL & CKA & QF
    NC & GC & JL & CKA & QF --> DS --> OUT
```

:::cards
@card [EVERY STEP] NormChecker
$O(1)$ memory per layer on every step. Tracks $L_1/L_2/L_\infty/\text{RMS}$, spectral norm, update-to-weight ratios, adjacent-layer flow, FP8 E4M3 / BF16 headroom, clip saturation, and 4th-order Welford gradient spikes.

@card [UNIT / CI] GradientChecker
Verifies custom backward kernels and double-backward HVPs via `Forward1st`, `Central2nd`, `Richardson4th`, $O(1)$ matrix-free VJP–JVP adjoint tests, Hessian symmetry, `gradgradcheck`, and bitwise determinism.

@card [INIT / WARMUP] JacobianLens
Extracts exact cyclic Jacobi SVD ($\min(m,n) \le 32$) or matrix-free Hutchinson + Rayleigh-Ritz spectra ($\sigma_{\max}, \sigma_{\min}, \kappa, \chi_1$, stable/effective rank), `DynamicalIsometryProfile`, and `SensitivityMap`.

@card [DRIFT / ALIGN] RepresentationSimilarityProbe
Computes `linear_cka` and `orthogonal_procrustes` across checkpoints, teacher/student layers, or pruned blocks to detect representation collapse and feature drift.

@card [QUANT] QuantSensitivityForensics
Profiles N-Shadow $O(1)$ SQNR across all 26 `QuantScheme`s (plus custom codecs) and outputs `QuantRecommendationReport` / `PrecisionMap` plans alongside SmoothQuant `ChannelEqualizationPlan`.
:::

## 2. Hook Lifecycle & Verification Sequence

When no `ProbeSession` is registered, `ActiveSessionRegistry` short-circuits on a single atomic load (0.0% overhead). Armed sessions stream taps through lock-free `StepBoundaryMarker` / `ProbeSessionStream` into `DiagnosticsSuite` and `InspectReport`.

```mermaid
sequenceDiagram
    autonumber
    participant Model as Model / Op
    participant Reg as ActiveSessionRegistry
    participant Pass as Forward / VJP
    participant Suite as DiagnosticsSuite
    participant Rep as InspectReport

    Model->>Reg: active_signature() (1 atomic load)
    Reg-->>Pass: ProbeWeavePlan (0.0% bypass if idle)
    Pass->>Suite: observe_step / GradTap / ActivationStats
    Pass->>Suite: check_adjoint_vjp_jvp / analyze_dynamical_isometry
    Suite->>Rep: aggregate DiagnosticFinding + HwTelemetrySample
    Rep-->>Model: to_json() / to_html() / StopTraining on Critical
```

:::steps
#### 1. Run zero-overhead norm and precision headroom check
Call `NormChecker::observe_step` first. Check `has_non_finite`, `grad_norm_z_score > 4.0`, `crest_factor > 50.0`, `update_to_weight_ratio` outside `[1e-5, 1e-2]`, `clip_saturation_rate > 0.5`, `fp8_e4m3_headroom_db < 0`, and `bf16_min_normal_margin < 0`.

#### 2. Verify custom kernels with finite-difference gradient check
Isolate suspect ops with `GradientChecker::check_scalar_grad` (`Richardson4th`, `eps=1e-3`, `rtol=1e-6`, `atol=1e-8`) and `check_determinism` (`determinism_trials=4`, IEEE-754 `f64::to_bits`) to catch sign flips, wrong strides, or non-deterministic GPU `atomicAdd` reductions.

#### 3. Audit VJP/JVP adjoints and Jacobian singular values
On large layers ($10^5\text{–}10^8$ params), verify $\langle \mathrm{JVP}(v), u \rangle = \langle v, \mathrm{VJP}(u) \rangle$ via $O(1)$ `check_adjoint_vjp_jvp` (16 `PhiloxRng` probes) and `check_hessian_symmetry` / `check_gradgrad` for 2nd-order ops. Run `JacobianLens::analyze_dynamical_isometry` at step 0 and post-warmup to locate `worst_vanishing_layer`, `worst_exploding_layer`, and `worst_rank_collapse_layer`.

#### 4. Run CKA and quantization SQNR forensics
Compare healthy vs. degraded activations with `RepresentationSimilarityProbe::linear_cka` / `orthogonal_procrustes`. Profile quantization error with `QuantSensitivityForensics::observe_n_shadow_tap` -> `recommend_precision_map` and equalize outlier channels with `ActivationDistributionProbe::compute_channel_equalization`.
:::

## 3. Central 2nd-Order vs. Richardson 4th-Order Finite Differences

Total finite-difference error balances truncation error against floating-point cancellation roundoff: $E_{\text{total}}(h) \approx C_{\text{trunc}} h^p + C_{\text{round}} \epsilon_{\text{mach}}/h$ ($\epsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$), yielding optimal step $h^* \sim \epsilon_{\text{mach}}^{1/(p+1)}$.

:::compare
@col a Central 2nd-Order — O(h^2)
$$D_c(h) = \frac{f(x + h e_i) - f(x - h e_i)}{2h} = f'(x_i) + \frac{h^2}{6} f'''(x_i) + O(h^4)$$

- **Cost & defaults**: $2n$ forward calls; default `eps = 1e-4`.
- **Optimal step**: $h^* \approx 6 \times 10^{-6}$, ceiling accuracy $\sim 10^{-11}$.
- **Use for**: Standard `gradcheck` on small/medium smooth layers.

@col b Richardson 4th-Order — O(h^4) (Default)
$$D_R(h) = \frac{4 D_c(h/2) - D_c(h)}{3} = \frac{-f(x + h e_i) + 8 f(x + \tfrac{h}{2} e_i) - 8 f(x - \tfrac{h}{2} e_i) + f(x - h e_i)}{6h} = f'(x_i) - \frac{h^4}{120} f^{(5)}(x_i) + O(h^6)$$

- **Cost & defaults**: $4n$ forward calls; default `eps = 1e-3`.
- **Optimal step**: $h^* \approx 7 \times 10^{-4}$, ceiling accuracy **$\sim 10^{-13}$** (never use `h = 1e-7`, which loses ~7 digits to cancellation).
- **Use for**: High-curvature ops (Softmax, LogSumExp, RMSNorm, RoPE, SDE log-probs).
:::

| Mode | Calls | Error | Default `eps` | Best Use Case |
| :--- | :--- | :--- | :--- | :--- |
| `Forward1st` | $n + 1$ forward | $O(h)$ | `1e-6` | Rapid prototyping smoke check ($D_f(h) = (f(x+he_i)-f(x))/h$) |
| `Central2nd` | $2n$ forward | $O(h^2)$ | `1e-4` | Standard small/medium op `gradcheck` |
| `Richardson4th` | $4n$ forward | **$O(h^4)$** | `1e-3` | Curved ops (Softmax, RMSNorm, RoPE, SDEs) |
| `check_adjoint_vjp_jvp` | $16$ JVP + $16$ VJP | Machine $\epsilon$ | N/A | Production layers ($10^5\text{–}10^8$ params) in $O(1)$ time via $\langle Jv, u \rangle = \langle v, J^\top u \rangle$ |

## 4. Runnable Diagnostics Examples (All 6 Languages)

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

## 5. Deep Reference

:::details Diagnostic Severity Levels & Thresholds
#### `SeverityLevel`, Exporters & CI Gate Pattern
- **Severity tiers**: `SeverityLevel::Info = 0`, `SeverityLevel::Warn = 1`, `SeverityLevel::Critical = 2`.
- **Exporters**: `to_json()` / `export_json()` (RFC 8259 compliant; non-finite floats serialize as `null` while exact `nan_count`/`pos_inf_count` stay intact), `to_markdown()` / `export_markdown()`, and offline self-contained SVG `to_html()` / `export_html()` (`_repr_html_()` in Jupyter).
- **CI Gate**: Fail a 10-step smoke test if `summary.has_critical == true` or `summary.grad_check_passed_count < summary.grad_check_count`.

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

#### `NormChecker` Single-Tensor Metrics & Step Thresholds

| Metric / Config Field | Formula / Default | Healthy Range & Severity Trigger |
| :--- | :--- | :--- |
| `l1_norm`, `l2_norm`, `linf_norm`, `rms_norm` | $\sum \lvert x_i \rvert$, $\sqrt{\sum x_i^2}$, $\max \lvert x_i \rvert$, $\sqrt{\frac{1}{N}\sum x_i^2}$ | Scale comparison across widths |
| `crest_factor` (`crest_factor_warn` / `_critical`) | $L_\infty / \max(\text{RMS}, \epsilon)$; `15.0` / `50.0` | `Warn > 15.0`, `Critical > 50.0` (logit/quant outlier) |
| `zero_fraction` (`dead_fraction_warn`) | $\frac{1}{N}\sum \mathbb{1}[x_i = 0]$; `0.5` | `Warn > 50%` (dead ReLU / collapsed LoRA) |
| `subnormal_fraction`, `nan_count`, `pos_inf_count`, `neg_inf_count` | IEEE-754 `f32` subnormals & exact non-finite counts | Any non-finite triggers `Critical` |
| `fp8_e4m3_headroom_db` | $20\log_{10}(448.0 / \max(L_\infty, \epsilon))$ (`FP8_E4M3_MAX_FINITE = 448.0`) | Negative value = FP8 E4M3 overflow/saturation |
| `bf16_min_normal_margin` | $\log_{10}(\min_{x_i \neq 0}\lvert x_i \rvert / 2^{-126})$ (`BF16_MIN_NORMAL = f32::MIN_POSITIVE`) | Negative value = BF16 subnormal underflow risk |
| `spectral_norm` & `stable_rank` | $\sigma_{\max}(W)$ (`spectral_power_iters = 20`) & $\lVert W \rVert_F^2 / \sigma_{\max}^2$ | Computed when `matrix_shape = (rows, cols)` is passed |
| `grad_weight_ratio_warn` / `_critical` | $\lVert \nabla W \rVert_2 / \lVert W \rVert_2$; `1.0` / `10.0` | `Warn > 1.0`, `Critical > 10.0` |
| `update_weight_ratio_min` / `_max` / `_critical` | $\lVert \Delta W \rVert_2 / \lVert W \rVert_2$; `1e-5` / `1e-2` / `1e-1` | Healthy zone $10^{-4}\text{–}10^{-2}$; `Warn` outside `[1e-5, 1e-2]`, `Critical > 1e-1` |
| `layer_flow_ratio_min` / `_max` | $\lVert \nabla_{\text{from}} \rVert_2 / \max(\lVert \nabla_{\text{to}} \rVert_2, \epsilon)$; `1e-2` / `1e2` | `Warn` outside `[1e-2, 1e2]`; `Critical` outside `[1e-3, 1e3]` |
| `z_score_spike_threshold` / `clip_saturation_rate` | 4th-order `OnlineWelfordState`; `4.0` (`4.5` in `DiagnosticsCallback`) | `Warn > 4.0σ`; sustained clip saturation `> 50%` signals excessive LR |

#### `JacobianLens` Regimes, Metrics & Defaults
- **Exact Cyclic Jacobi SVD** ($\min(m, n) \le 32$): Materializes $J$ via `exact_jacobian_from_jvp` ($n$ calls), `exact_jacobian_from_vjp` ($m$ calls), or `exact_jacobian_from_fd`; runs up to 128 pure-Rust `f64` cyclic Jacobi sweeps on $J^\top J$ or $J J^\top$ ($O(mn)$ memory, $O(\min(m,n)^3)$ SVD).
- **Matrix-Free Hutchinson + Subspace Rayleigh-Ritz** ($d \ge 256$): Uses `hutchinson_probes = 32` deterministic `PhiloxRng` Rademacher probes ($\widehat{\lVert J \rVert_F^2} = \frac{1}{P}\sum_r \lVert J z_r \rVert_2^2$) plus two-pass Modified Gram-Schmidt subspace iteration (`power_iters = 32`, `top_k = 8`, oversampling `+2`) at $O((m+n)k)$ memory.

| Field / Config | Formula / Default | Interpretation |
| :--- | :--- | :--- |
| `sigma_max` / `sigma_min` | $\lVert J \rVert_2$ / smallest singular value | Target near `1.0`; `vanishing_threshold = 1e-3`, `exploding_threshold = 1e2` |
| `condition_number` ($\kappa$) | $\sigma_{\max} / \sigma_{\min}$ | `< 10` ideal; `ill_conditioned_threshold = 1e4` |
| `mean_squared_gain_chi1` ($\chi_1$) | $\lVert J \rVert_F^2 / n_{\text{in}} = \frac{1}{n_{\text{in}}}\sum_i \sigma_i^2$ | Dynamical isometry target: $\chi_1 \approx 1.0$ |
| `stable_rank` / `effective_rank` | $\lVert J \rVert_F^2 / \sigma_{\max}^2$ / $\exp(-\sum_i p_i \ln p_i)$ | Flags rank collapse when $\text{stable\_rank} / \min(m, n) < 0.15$ (`rank_collapse_ratio`) |
| `cumulative_log_gain` / `SensitivityMap` | $\sum_{\ell} \ln \sigma_{\max}^{(\ell)}$ / col & row $L_2$ norms | Bounds depth scaling ($e^{\pm 30} \approx 10^{\pm 13}$); `top_influential_inputs` exposes shortcuts |
| `seed` / `eps` | `0x51A0_7AC0` / `1e-12` | Bit-identical L0 `PhiloxRng` probe sequences |

#### `GradientChecker` Pass Criteria & 2nd-Order Checks
- **Elementwise pass**: $\lvert a_i - n_i \rvert \le \text{atol} + \text{rtol} \cdot \lvert n_i \rvert$ (defaults `rtol = 1e-4`, `atol = 1e-5`), reporting `max_abs_err`, `max_rel_err`, `mean_abs_err`, `worst_index`, `analytic_at_worst`, `numeric_at_worst`, and `non_finite_count`.
- **2nd-order & determinism**: `check_hessian_symmetry` ($u^\top H v \stackrel{?}{=} v^\top H u$), `check_gradgrad` (directional HVP vs. finite diff of $\nabla f(x + tv)$), and `check_determinism` (`determinism_trials = 4`, raw `f64::to_bits` comparison + `subnormal_count`).
:::

:::details Complete Diagnostics API & C99 FFI Surface
#### Rust `synop-inspect` Module Map (`crates/synop-inspect/src/lib.rs`)

| Module | Public Types & Functions |
| :--- | :--- |
| `session` | `ActiveSessionRegistry`, `ProbeSession`, `StepBoundaryMarker` (32B seqlock), `ProbeSessionStream`, `OnlineWelfordState`, `ProbeWeavePlan`, `ActiveProbeSignature` |
| `telemetry_reports` | `HwTelemetrySample` (48B), `TelemetryCollector`, `InspectReport`, `DiagnosticFinding`, `SeverityLevel` |
| `param_grad` | `ParamMatrixSpectralAnalyzer` (ESD/MP/Hill-$\alpha$), `ParamDistributionAnalyzer`, `ParamSnapshotDeltaAnalyzer`, `GradTap` (32B), `GradConflictAnalyzer`, `GradScaleAndSnrAnalyzer`, `scan_non_finite` |
| `ext` | `HessianSpectrumProbe`, `ActivationDistributionProbe`, `ChannelEqualizationPlan`, `RepresentationSimilarityProbe` (`linear_cka`, `orthogonal_procrustes`), `QuantSensitivityForensics` (`observe_n_shadow_tap`, `recommend_precision_map`), `analyze_attention_weights`, `analyze_moe_routing`, `analyze_spike_rates`, `AnalyzerPlugin` |
| `jacobian_lens` | `JacobianLens`, `JacobianLensConfig`, `JacobianSpectrumReport`, `DynamicalIsometryProfile`, `SensitivityMap` |
| `grad_checker` | `GradientChecker`, `GradCheckConfig`, `FiniteDiffMethod`, `GradCheckReport`, `AdjointCheckReport`, `HessianSymmetryReport`, `DeterminismCheckReport` |
| `norm_checker` | `NormChecker`, `NormCheckerConfig`, `LayerNormInput`, `TensorNormMetrics`, `NormCheckReport`, `LayerFlowRatio`, `FP8_E4M3_MAX_FINITE`, `BF16_MIN_NORMAL` |
| `diagnostics` | `DiagnosticsSuite`, `DiagnosticsSnapshot` (+ `synop_framework::DiagnosticsCallback`) |

#### Pure ISO C99 ABI (`cpp/include/synop/synop_c_diagnostics.h`)
- **Callbacks (3)**: `SynopDiagScalarFn`, `SynopDiagVecFn`, `SynopDiagDropFn`
- **Opaque handle (1)**: `SynopDiagnosticsSuiteHandle`
- **Fixed-layout POD structs (5)**: `SynopJacobianSpectrumInfo` (80B), `SynopGradCheckInfo` (56B), `SynopAdjointCheckInfo` (48B), `SynopTensorNormInfo` (112B), `SynopLayerHealthInfo` (64B)
- **Stencil constants (3)**: `SYNOP_FD_FORWARD_1ST` (`0u`), `SYNOP_FD_CENTRAL_2ND` (`1u`), `SYNOP_FD_RICHARDSON_4TH` (`2u`)
- **C99 functions (16)**:
  - Jacobian: `synop_diag_jacobian_exact_matrix`, `synop_diag_jacobian_matrix_free`, `synop_diag_jacobian_sensitivity`
  - Gradient: `synop_diag_grad_check_scalar`, `synop_diag_grad_check_adjoint`, `synop_diag_grad_check_hessian_symmetry`
  - Norms: `synop_diag_tensor_norms`
  - Suite lifecycle & export: `synop_diag_suite_new`, `synop_diag_suite_free`, `synop_diag_suite_observe_layer`, `synop_diag_suite_record_jacobian`, `synop_diag_suite_record_grad_check`, `synop_diag_suite_export_json`, `synop_diag_suite_export_markdown`, `synop_diag_suite_export_html`, `synop_diag_suite_has_critical`
:::

:::details Failure Symptom -> Diagnostic Tool Triage Table
| Observed Symptom | Metric / Tool to Check | Likely Root Cause | Concrete Fix |
| :--- | :--- | :--- | :--- |
| Loss plateaus on a new custom op | `GradientChecker::check_adjoint_vjp_jvp` & `check_scalar_grad` (`Richardson4th`) | Sign flip, missing transpose, or dropped reduction scale in custom VJP | Fix backward rule until `adjoint` passes at machine $\epsilon$ and `Richardson4th` `< 1e-8` |
| Deep stack trains top layers only; early layers frozen | `JacobianLens::analyze_dynamical_isometry` (`cumulative_log_gain`, `worst_vanishing_layer`) & `NormChecker::flow_ratios` | $\sigma_{\max} \ll 1$ or $\chi_1 \ll 1$ in bottleneck / residual branch | Use orthogonal/muP init, Pre-LN / RMSNorm, or $1/\sqrt{2L}$ residual scaling |
| Sudden `NaN` after hundreds of healthy steps | `NormChecker`: `grad_norm_z_score > 4.0`, `crest_factor > 50`, `fp8_e4m3_headroom_db < 0` | Attention logit outlier or FP8 E4M3 saturation (`> 448.0`) | Enable QK-Norm / logit soft-capping, apply SmoothQuant (`ChannelEqualizationPlan`), add `VerifiedGrads::clip_and_verify` |
| Training oscillates; weights drift wildly | `update_to_weight_ratio > 1e-2` (`> 1e-1` critical) & `clip_saturation_rate > 0.5` | LR too high or AdamW warmup too short | Cut peak LR 2–3×, lengthen warmup, verify `update_to_weight_ratio` settles in $10^{-4}\text{–}10^{-2}$ |
| Silent precision loss in BF16 / mixed precision | `bf16_min_normal_margin < 0` or rising `subnormal_fraction` | Tiny grads flushing to BF16 subnormals or zero | Enable `GradScaler` dynamic loss scaling or keep log-prob/accumulator reductions in `f32` |
| Representation / LoRA collapse | `stable_rank` / `effective_rank -> 1.0`; `zero_fraction > 0.5`; dropping `linear_cka` | Excessive weight decay, dead ReLU units, or rank-1 gradient dominance | Swap ReLU for SiLU/GELU, zero weight decay on norms/biases, inspect `GradConflictAnalyzer` |
| Identical seed yields different loss curves | `GradientChecker::check_determinism` (`bitwise_deterministic == false`) | Non-deterministic GPU `atomicAdd`, unseeded dropout, or race | Enable deterministic reductions and thread L0 `PhiloxRng` seeds through all stochastic ops |
| 2nd-order optimizer / MAML / meta-grad diverges | `GradientChecker::check_hessian_symmetry` & `check_gradgrad` | Asymmetric or stale second-order HVP graph ($u^\top H v \neq v^\top H u$) | Retain first-order graph cleanly and verify HVP symmetry to `< 1e-6` before training |
:::
