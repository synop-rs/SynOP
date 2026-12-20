# 06 — Suite de diagnostics approfondis (`synop-inspect`)

:::tldr
- **Objectif** | Détecter les noyaux backward faux, jacobiens explosifs, pièges de précision FP8/BF16, dérives CKA et pertes SQNR de quantification avant de gaspiller du calcul sur cluster.
- **Ordre** | Balayage normes & marges (`NormChecker`) -> Différences finies & adjoint (`GradientChecker`) -> Isométrie spectrale (`JacobianLens`) -> CKA & SQNR quant (`RepresentationSimilarityProbe` / `QuantSensitivityForensics`).
- **Garantie** | `#![forbid(unsafe_code)]`, 0 crate externe, contournement inactif à 0,0 % via `ActiveSessionRegistry`, sondes `PhiloxRng` L0 déterministes et parité sur 6 langages.
:::

## 1. Flux de diagnostic sans surcoût

La couche 3b (`crates/synop-inspect`) se situe strictement sous `synop-model` sans dépendance BLAS/LAPACK, exécutant les mêmes vérificateurs mathématiques dans les tests de noyaux CUDA, boucles d'entraînement, runtimes UE5/Unity et portes CI. Cinq analyseurs spécialisés alimentent `DiagnosticsSuite` et `InspectReport` pour exporter du JSON RFC 8259, du Markdown et du HTML SVG interactif hors ligne.

```mermaid
flowchart TD
    subgraph Entry["Modèle / Op sur mesure / Étape d'entraînement"]
        REG["ActiveSessionRegistry<br/>Bypass inactif 0,0% (1 lecture)"]
    end

    subgraph Tools["5 outils de diagnostic Couche 3b"]
        NC["NormChecker<br/>Multi-normes, FP8/BF16, Welford"]
        GC["GradientChecker<br/>DF 1er/2e/4e &amp; adjoint O(1)"]
        JL["JacobianLens<br/>SVD Jacobi &amp; Hutchinson/RR"]
        CKA["RepresentationSimilarityProbe<br/>CKA linéaire &amp; Procrustes"]
        QF["QuantSensitivityForensics<br/>SQNR N-Shadow O(1) (26 schémas)"]
    end

    subgraph Reports["Rapports unifiés & Exporteurs"]
        DS["DiagnosticsSuite / InspectReport<br/>Alertes SeverityLevel &amp; porte CI"]
        OUT["JSON / Markdown / SVG HTML<br/>DiagnosticsCallback &amp; Jupyter"]
    end

    REG --> NC & GC & JL & CKA & QF
    NC & GC & JL & CKA & QF --> DS --> OUT
```

:::cards
@card [CHAQUE PAS] NormChecker
Mémoire $O(1)$ par couche à chaque étape. Suit $L_1/L_2/L_\infty/\text{RMS}$, norme spectrale, ratios mise à jour/poids, flux entre couches adjacentes, marges FP8 E4M3 / BF16, saturation d'écrêtage et pics Welford d'ordre 4.

@card [UNITAIRE / CI] GradientChecker
Vérifie noyaux backward sur mesure et HVP double-backward via `Forward1st`, `Central2nd`, `Richardson4th`, tests adjoint VJP–JVP sans matrice $O(1)$, symétrie hessienne, `gradgradcheck` et déterminisme bit à bit.

@card [INIT / WARMUP] JacobianLens
Extrait la SVD cyclique de Jacobi exacte ($\min(m,n) \le 32$) ou les spectres sans matrice Hutchinson + Rayleigh-Ritz ($\sigma_{\max}, \sigma_{\min}, \kappa, \chi_1$, rang stable/effectif), `DynamicalIsometryProfile` et `SensitivityMap`.

@card [DÉRIVE / ALIGN] RepresentationSimilarityProbe
Calcule `linear_cka` et `orthogonal_procrustes` entre checkpoints, couches enseignant/étudiant ou blocs élagués pour détecter l'effondrement de représentation et la dérive de caractéristiques.

@card [QUANT] QuantSensitivityForensics
Profile le SQNR N-Shadow en $O(1)$ sur les 26 `QuantScheme` (plus codecs personnalisés) et génère des plans `QuantRecommendationReport` / `PrecisionMap` ainsi que `ChannelEqualizationPlan` SmoothQuant.
:::

## 2. Cycle de vie des hooks & séquence de vérification

Lorsqu'aucune `ProbeSession` n'est enregistrée, `ActiveSessionRegistry` court-circuite sur une unique lecture atomique (0,0 % de surcoût). Les sessions armées diffusent leurs relevés via `StepBoundaryMarker` / `ProbeSessionStream` sans verrou vers `DiagnosticsSuite` et `InspectReport`.

```mermaid
sequenceDiagram
    autonumber
    participant Model as Modèle / Op
    participant Reg as ActiveSessionRegistry
    participant Pass as Forward / VJP
    participant Suite as DiagnosticsSuite
    participant Rep as InspectReport

    Model->>Reg: active_signature() (1 lecture atomique)
    Reg-->>Pass: ProbeWeavePlan (bypass 0,0% si inactif)
    Pass->>Suite: observe_step / GradTap / ActivationStats
    Pass->>Suite: check_adjoint_vjp_jvp / analyze_dynamical_isometry
    Suite->>Rep: agréger DiagnosticFinding + HwTelemetrySample
    Rep-->>Model: to_json() / to_html() / StopTraining si Critical
```

:::steps
#### 1. Exécuter le contrôle sans surcoût des normes et marges de précision
Appelez d'abord `NormChecker::observe_step`. Surveillez `has_non_finite`, `grad_norm_z_score > 4.0`, `crest_factor > 50.0`, `update_to_weight_ratio` hors `[1e-5, 1e-2]`, `clip_saturation_rate > 0.5`, `fp8_e4m3_headroom_db < 0` et `bf16_min_normal_margin < 0`.

#### 2. Vérifier les noyaux sur mesure par différences finies
Isolez les opérateurs suspects avec `GradientChecker::check_scalar_grad` (`Richardson4th`, `eps=1e-3`, `rtol=1e-6`, `atol=1e-8`) et `check_determinism` (`determinism_trials=4`, `f64::to_bits` IEEE-754) pour détecter inversions de signe, mauvais strides ou réductions GPU `atomicAdd` non déterministes.

#### 3. Auditer les adjoints VJP/JVP et les valeurs singulières jacobiennes
Sur les grandes couches ($10^5\text{–}10^8$ params), vérifiez $\langle \mathrm{JVP}(v), u \rangle = \langle v, \mathrm{VJP}(u) \rangle$ via `check_adjoint_vjp_jvp` en $O(1)$ (16 sondes `PhiloxRng`) et `check_hessian_symmetry` / `check_gradgrad` pour le 2e ordre. Exécutez `JacobianLens::analyze_dynamical_isometry` au pas 0 et après warmup pour identifier `worst_vanishing_layer`, `worst_exploding_layer` et `worst_rank_collapse_layer`.

#### 4. Mener l'analyse CKA et SQNR de quantification
Comparez activations saines et dégradées avec `RepresentationSimilarityProbe::linear_cka` / `orthogonal_procrustes`. Profilez l'erreur de quantification via `QuantSensitivityForensics::observe_n_shadow_tap` -> `recommend_precision_map` et égalisez les canaux aberrants avec `ActivationDistributionProbe::compute_channel_equalization`.
:::

## 3. Différences finies centrées d'ordre 2 vs Richardson d'ordre 4

L'erreur totale par différences finies équilibre troncature et annulation en virgule flottante : $E_{\text{total}}(h) \approx C_{\text{trunc}} h^p + C_{\text{round}} \epsilon_{\text{mach}}/h$ ($\epsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$), donnant un pas optimal $h^* \sim \epsilon_{\text{mach}}^{1/(p+1)}$.

:::compare
@col a Centrée ordre 2 — O(h^2)
$$D_c(h) = \frac{f(x + h e_i) - f(x - h e_i)}{2h} = f'(x_i) + \frac{h^2}{6} f'''(x_i) + O(h^4)$$

- **Coût & défauts** : $2n$ appels forward ; `eps = 1e-4` par défaut.
- **Pas optimal** : $h^* \approx 6 \times 10^{-6}$, précision plafond $\sim 10^{-11}$.
- **Usage** : `gradcheck` standard sur petites et moyennes couches lisses.

@col b Richardson ordre 4 — O(h^4) (Par défaut)
$$D_R(h) = \frac{4 D_c(h/2) - D_c(h)}{3} = \frac{-f(x + h e_i) + 8 f(x + \tfrac{h}{2} e_i) - 8 f(x - \tfrac{h}{2} e_i) + f(x - h e_i)}{6h} = f'(x_i) - \frac{h^4}{120} f^{(5)}(x_i) + O(h^6)$$

- **Coût & défauts** : $4n$ appels forward ; `eps = 1e-3` par défaut.
- **Pas optimal** : $h^* \approx 7 \times 10^{-4}$, précision plafond **$\sim 10^{-13}$** (n'utilisez jamais `h = 1e-7`, qui perd ~7 chiffres par annulation).
- **Usage** : Opérateurs à forte courbure (Softmax, LogSumExp, RMSNorm, RoPE, log-probs SDE).
:::

| Mode | Appels | Erreur | `eps` par défaut | Cas d'usage idéal |
| :--- | :--- | :--- | :--- | :--- |
| `Forward1st` | $n + 1$ forward | $O(h)$ | `1e-6` | Test fumigène rapide en prototypage ($D_f(h) = (f(x+he_i)-f(x))/h$) |
| `Central2nd` | $2n$ forward | $O(h^2)$ | `1e-4` | `gradcheck` standard sur opérateurs petits/moyens |
| `Richardson4th` | $4n$ forward | **$O(h^4)$** | `1e-3` | Opérateurs courbes (Softmax, RMSNorm, RoPE, SDE) |
| `check_adjoint_vjp_jvp` | $16$ JVP + $16$ VJP | $\epsilon$ machine | N/A | Couches de production ($10^5\text{–}10^8$ params) en $O(1)$ via $\langle Jv, u \rangle = \langle v, J^\top u \rangle$ |

## 4. Exemples exécutables de diagnostics (6 langages)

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

## 5. Référence approfondie

:::details Niveaux de sévérité & seuils diagnostiques
#### `SeverityLevel`, exporteurs & motif de porte CI
- **Niveaux de sévérité** : `SeverityLevel::Info = 0`, `SeverityLevel::Warn = 1`, `SeverityLevel::Critical = 2`.
- **Exporteurs** : `to_json()` / `export_json()` (conforme RFC 8259 ; les flottants non finis se sérialisent en `null` tandis que `nan_count`/`pos_inf_count` exacts sont préservés), `to_markdown()` / `export_markdown()`, et `to_html()` / `export_html()` SVG autonome hors ligne (`_repr_html_()` dans Jupyter).
- **Porte CI** : Faites échouer un test fumigène de 10 pas si `summary.has_critical == true` ou `summary.grad_check_passed_count < summary.grad_check_count`.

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

#### Métriques mono-tenseur & seuils par étape de `NormChecker`

| Métrique / champ Config | Formule / défaut | Plage saine & seuil de sévérité |
| :--- | :--- | :--- |
| `l1_norm`, `l2_norm`, `linf_norm`, `rms_norm` | $\sum \lvert x_i \rvert$, $\sqrt{\sum x_i^2}$, $\max \lvert x_i \rvert$, $\sqrt{\frac{1}{N}\sum x_i^2}$ | Comparaison d'échelle entre largeurs |
| `crest_factor` (`crest_factor_warn` / `_critical`) | $L_\infty / \max(\text{RMS}, \epsilon)$ ; `15.0` / `50.0` | `Warn > 15.0`, `Critical > 50.0` (aberration logit/quant) |
| `zero_fraction` (`dead_fraction_warn`) | $\frac{1}{N}\sum \mathbb{1}[x_i = 0]$ ; `0.5` | `Warn > 50%` (ReLU mort / LoRA effondré) |
| `subnormal_fraction`, `nan_count`, `pos_inf_count`, `neg_inf_count` | Sous-normaux `f32` IEEE-754 & comptes non finis exacts | Toute valeur non finie déclenche `Critical` |
| `fp8_e4m3_headroom_db` | $20\log_{10}(448.0 / \max(L_\infty, \epsilon))$ (`FP8_E4M3_MAX_FINITE = 448.0`) | Valeur négative = saturation/débordement FP8 E4M3 |
| `bf16_min_normal_margin` | $\log_{10}(\min_{x_i \neq 0}\lvert x_i \rvert / 2^{-126})$ (`BF16_MIN_NORMAL = f32::MIN_POSITIVE`) | Valeur négative = risque d'underflow sous-normal BF16 |
| `spectral_norm` & `stable_rank` | $\sigma_{\max}(W)$ (`spectral_power_iters = 20`) & $\lVert W \rVert_F^2 / \sigma_{\max}^2$ | Calculés lorsque `matrix_shape = (rows, cols)` est fourni |
| `grad_weight_ratio_warn` / `_critical` | $\lVert \nabla W \rVert_2 / \lVert W \rVert_2$ ; `1.0` / `10.0` | `Warn > 1.0`, `Critical > 10.0` |
| `update_weight_ratio_min` / `_max` / `_critical` | $\lVert \Delta W \rVert_2 / \lVert W \rVert_2$ ; `1e-5` / `1e-2` / `1e-1` | Zone saine $10^{-4}\text{–}10^{-2}$ ; `Warn` hors `[1e-5, 1e-2]`, `Critical > 1e-1` |
| `layer_flow_ratio_min` / `_max` | $\lVert \nabla_{\text{from}} \rVert_2 / \max(\lVert \nabla_{\text{to}} \rVert_2, \epsilon)$ ; `1e-2` / `1e2` | `Warn` hors `[1e-2, 1e2]` ; `Critical` hors `[1e-3, 1e3]` |
| `z_score_spike_threshold` / `clip_saturation_rate` | `OnlineWelfordState` ordre 4 ; `4.0` (`4.5` dans `DiagnosticsCallback`) | `Warn > 4.0σ` ; saturation d'écrêtage durable `> 50%` signale un LR excessif |

#### Régimes, métriques & défauts de `JacobianLens`
- **SVD cyclique de Jacobi exacte** ($\min(m, n) \le 32$) : Matérialise $J$ via `exact_jacobian_from_jvp` ($n$ appels), `exact_jacobian_from_vjp` ($m$ appels) ou `exact_jacobian_from_fd` ; exécute jusqu'à 128 balayages Jacobi cycliques `f64` pure-Rust sur $J^\top J$ ou $J J^\top$ (mémoire $O(mn)$, SVD $O(\min(m,n)^3)$).
- **Hutchinson sans matrice + sous-espace Rayleigh-Ritz** ($d \ge 256$) : Utilise `hutchinson_probes = 32` sondes Rademacher `PhiloxRng` déterministes ($\widehat{\lVert J \rVert_F^2} = \frac{1}{P}\sum_r \lVert J z_r \rVert_2^2$) plus itération de sous-espace Gram-Schmidt modifié en deux passes (`power_iters = 32`, `top_k = 8`, sur-échantillonnage `+2`) en mémoire $O((m+n)k)$.

| Champ / Config | Formule / défaut | Interprétation |
| :--- | :--- | :--- |
| `sigma_max` / `sigma_min` | $\lVert J \rVert_2$ / plus petite valeur singulière | Cible proche de `1.0` ; `vanishing_threshold = 1e-3`, `exploding_threshold = 1e2` |
| `condition_number` ($\kappa$) | $\sigma_{\max} / \sigma_{\min}$ | `< 10` idéal ; `ill_conditioned_threshold = 1e4` |
| `mean_squared_gain_chi1` ($\chi_1$) | $\lVert J \rVert_F^2 / n_{\text{in}} = \frac{1}{n_{\text{in}}}\sum_i \sigma_i^2$ | Cible d'isométrie dynamique : $\chi_1 \approx 1.0$ |
| `stable_rank` / `effective_rank` | $\lVert J \rVert_F^2 / \sigma_{\max}^2$ / $\exp(-\sum_i p_i \ln p_i)$ | Signale un effondrement de rang si $\text{stable\_rank} / \min(m, n) < 0.15$ (`rank_collapse_ratio`) |
| `cumulative_log_gain` / `SensitivityMap` | $\sum_{\ell} \ln \sigma_{\max}^{(\ell)}$ / normes $L_2$ colonnes & lignes | Borne la mise à l'échelle en profondeur ($e^{\pm 30} \approx 10^{\pm 13}$) ; `top_influential_inputs` révèle les raccourcis |
| `seed` / `eps` | `0x51A0_7AC0` / `1e-12` | Séquences de sondes `PhiloxRng` L0 bit à bit identiques |

#### Critères de réussite & contrôles du 2e ordre de `GradientChecker`
- **Succès élément par élément** : $\lvert a_i - n_i \rvert \le \text{atol} + \text{rtol} \cdot \lvert n_i \rvert$ (défauts `rtol = 1e-4`, `atol = 1e-5`), rapportant `max_abs_err`, `max_rel_err`, `mean_abs_err`, `worst_index`, `analytic_at_worst`, `numeric_at_worst` et `non_finite_count`.
- **2e ordre & déterminisme** : `check_hessian_symmetry` ($u^\top H v \stackrel{?}{=} v^\top H u$), `check_gradgrad` (HVP directionnel vs diff finie de $\nabla f(x + tv)$) et `check_determinism` (`determinism_trials = 4`, comparaison brute `f64::to_bits` + `subnormal_count`).
:::

:::details API complète de diagnostics & surface FFI C99
#### Carte des modules Rust `synop-inspect` (`crates/synop-inspect/src/lib.rs`)

| Module | Types & fonctions publiques |
| :--- | :--- |
| `session` | `ActiveSessionRegistry`, `ProbeSession`, `StepBoundaryMarker` (seqlock 32 o), `ProbeSessionStream`, `OnlineWelfordState`, `ProbeWeavePlan`, `ActiveProbeSignature` |
| `telemetry_reports` | `HwTelemetrySample` (48 o), `TelemetryCollector`, `InspectReport`, `DiagnosticFinding`, `SeverityLevel` |
| `param_grad` | `ParamMatrixSpectralAnalyzer` (ESD/MP/Hill-$\alpha$), `ParamDistributionAnalyzer`, `ParamSnapshotDeltaAnalyzer`, `GradTap` (32 o), `GradConflictAnalyzer`, `GradScaleAndSnrAnalyzer`, `scan_non_finite` |
| `ext` | `HessianSpectrumProbe`, `ActivationDistributionProbe`, `ChannelEqualizationPlan`, `RepresentationSimilarityProbe` (`linear_cka`, `orthogonal_procrustes`), `QuantSensitivityForensics` (`observe_n_shadow_tap`, `recommend_precision_map`), `analyze_attention_weights`, `analyze_moe_routing`, `analyze_spike_rates`, `AnalyzerPlugin` |
| `jacobian_lens` | `JacobianLens`, `JacobianLensConfig`, `JacobianSpectrumReport`, `DynamicalIsometryProfile`, `SensitivityMap` |
| `grad_checker` | `GradientChecker`, `GradCheckConfig`, `FiniteDiffMethod`, `GradCheckReport`, `AdjointCheckReport`, `HessianSymmetryReport`, `DeterminismCheckReport` |
| `norm_checker` | `NormChecker`, `NormCheckerConfig`, `LayerNormInput`, `TensorNormMetrics`, `NormCheckReport`, `LayerFlowRatio`, `FP8_E4M3_MAX_FINITE`, `BF16_MIN_NORMAL` |
| `diagnostics` | `DiagnosticsSuite`, `DiagnosticsSnapshot` (+ `synop_framework::DiagnosticsCallback`) |

#### ABI ISO C99 pure (`cpp/include/synop/synop_c_diagnostics.h`)
- **Callbacks (3)** : `SynopDiagScalarFn`, `SynopDiagVecFn`, `SynopDiagDropFn`
- **Poignée opaque (1)** : `SynopDiagnosticsSuiteHandle`
- **Structures POD à layout fixe (5)** : `SynopJacobianSpectrumInfo` (80 o), `SynopGradCheckInfo` (56 o), `SynopAdjointCheckInfo` (48 o), `SynopTensorNormInfo` (112 o), `SynopLayerHealthInfo` (64 o)
- **Constantes de stencil (3)** : `SYNOP_FD_FORWARD_1ST` (`0u`), `SYNOP_FD_CENTRAL_2ND` (`1u`), `SYNOP_FD_RICHARDSON_4TH` (`2u`)
- **Fonctions C99 (16)** :
  - Jacobien : `synop_diag_jacobian_exact_matrix`, `synop_diag_jacobian_matrix_free`, `synop_diag_jacobian_sensitivity`
  - Gradient : `synop_diag_grad_check_scalar`, `synop_diag_grad_check_adjoint`, `synop_diag_grad_check_hessian_symmetry`
  - Normes : `synop_diag_tensor_norms`
  - Cycle de vie & export suite : `synop_diag_suite_new`, `synop_diag_suite_free`, `synop_diag_suite_observe_layer`, `synop_diag_suite_record_jacobian`, `synop_diag_suite_record_grad_check`, `synop_diag_suite_export_json`, `synop_diag_suite_export_markdown`, `synop_diag_suite_export_html`, `synop_diag_suite_has_critical`
:::

:::details Table de triage symptôme -> outil de diagnostic
| Symptôme observé | Métrique / outil à consulter | Cause racine probable | Correctif concret |
| :--- | :--- | :--- | :--- |
| La perte plafonne sur un nouvel opérateur | `GradientChecker::check_adjoint_vjp_jvp` & `check_scalar_grad` (`Richardson4th`) | Inversion de signe, transposée manquante ou facteur de réduction omis dans le VJP | Corriger la règle backward jusqu'à valider `adjoint` à $\epsilon$ machine et `Richardson4th` `< 1e-8` |
| Pile profonde : seules les couches hautes apprennent ; basses figées | `JacobianLens::analyze_dynamical_isometry` (`cumulative_log_gain`, `worst_vanishing_layer`) & `NormChecker::flow_ratios` | $\sigma_{\max} \ll 1$ ou $\chi_1 \ll 1$ dans le goulot / branche résiduelle | Initialisation orthogonale/muP, Pre-LN / RMSNorm ou mise à l'échelle résiduelle $1/\sqrt{2L}$ |
| `NaN` soudain après des centaines de pas sains | `NormChecker` : `grad_norm_z_score > 4.0`, `crest_factor > 50`, `fp8_e4m3_headroom_db < 0` | Valeur aberrante de logit d'attention ou saturation FP8 E4M3 (`> 448.0`) | Activer QK-Norm / soft-capping logits, appliquer SmoothQuant (`ChannelEqualizationPlan`), ajouter `VerifiedGrads::clip_and_verify` |
| L'entraînement oscille ; les poids dérivent fortement | `update_to_weight_ratio > 1e-2` (`> 1e-1` critique) & `clip_saturation_rate > 0.5` | LR trop élevé ou warmup AdamW trop court | Diviser le LR pic par 2–3, allonger le warmup, vérifier que `update_to_weight_ratio` se stabilise dans $10^{-4}\text{–}10^{-2}$ |
| Perte silencieuse de précision en BF16 / précision mixte | `bf16_min_normal_margin < 0` ou `subnormal_fraction` en hausse | Petits gradients écrasés en sous-normaux BF16 ou zéro | Activer le scaling dynamique `GradScaler` ou garder les réductions log-prob/accumulateurs en `f32` |
| Effondrement de représentation / LoRA | `stable_rank` / `effective_rank -> 1.0` ; `zero_fraction > 0.5` ; chute de `linear_cka` | Weight decay excessif, unités ReLU mortes ou dominance d'un gradient rang 1 | Remplacer ReLU par SiLU/GELU, mettre le weight decay à zéro sur normes/biais, inspecter `GradConflictAnalyzer` |
| Même graine produisant des courbes de perte différentes | `GradientChecker::check_determinism` (`bitwise_deterministic == false`) | `atomicAdd` GPU non déterministe, dropout non amorcé ou race | Activer les réductions déterministes et propager les graines `PhiloxRng` L0 dans tous les ops stochastiques |
| Optimiseur 2e ordre / MAML / méta-gradient diverge | `GradientChecker::check_hessian_symmetry` & `check_gradgrad` | Graphe HVP du 2e ordre asymétrique ou périmé ($u^\top H v \neq v^\top H u$) | Conserver proprement le graphe du 1er ordre et vérifier la symétrie HVP à `< 1e-6` avant d'entraîner |
:::
