# 06 — Deep Diagnostics Suite (`synop-inspect`)

Stille numerische Fehler — falsche eigene Rückwärtsregeln, explodierende oder verschwindende Schicht-Jacobi-Matrizen, Gradientenspitzen, FP8-E4M3-Sättigung, subnormaler BF16-Underflow oder nicht-deterministische atomare Reduktionen — verschwenden Tage an Cluster-Rechenzeit, bevor eine Loss-Kurve sichtbar explodiert.

Die **SynOP Deep Diagnostics Suite** (`crates/synop-inspect`, `#![forbid(unsafe_code)]`, **0 externe Crates**, deterministische L0-`PhiloxRng`-Sonden) bietet ML-Ingenieuren mathematisch rigorose Echtzeit-Introspektion über **alle 6 Sprachen** (Rust, Python, TypeScript, C99/C++20, C#/Unity IL2CPP sowie Java 23 Panama FFM / KMP).

---

## 1. Architekturüberblick

```mermaid
flowchart TD
    M["Modell / Custom Op / Trainingsschritt"] --> JL["JacobianLens<br/>Exakte Jacobi-SVD &amp; matrixfreies<br/>Hutchinson / Rayleigh-Ritz"]
    M --> GC["GradientChecker<br/>Forward 1. / Central 2. /<br/>Richardson 4. / O(1) Adjoint /<br/>Hesse-Symmetrie / Determinismus"]
    M --> NC["NormChecker<br/>L1/L2/Linf/RMS/Spectral/StableRank<br/>FP8- &amp; BF16-Headroom<br/>Update-to-Weight &amp; Welford-Spikes"]

    JL & GC & NC --> DS["DiagnosticsSuite"]
    DS --> JSON["RFC 8259 JSON"]
    DS --> MD["Markdown-Bericht"]
    DS --> HTML["Eigenständiges interaktives SVG-HTML<br/>(+ Jupyter _repr_html_())"]
    DS --> CB["DiagnosticsCallback<br/>(Framework-Trainer-Hook)"]
```

Jedes Diagnosemodul liegt strikt in **Schicht 3b** ohne Aufwärtsabhängigkeit von `synop-model` und ohne externe BLAS-/LAPACK-Abhängigkeiten — sodass Sie exakt denselben mathematischen Verifier in einem Unit-Test für einen eigenen CUDA-Kernel, einer PyTorch-/SynOP-Pretraining-Schleife, einer Unreal-Engine-C++20-Runtime oder einem CI-Pull-Request-Gate ausführen können.

---

## 2. `JacobianLens` — Spektralgeometrie & dynamische Isometrie

Für eine Schicht $f: \mathbb{R}^{n} \to \mathbb{R}^{m}$ steuert die lokale lineare Abbildung $J = \frac{\partial f(x)}{\partial x} \in \mathbb{R}^{m \times n}$ sowohl die Vorwärts-Signalausbreitung als auch den Rückwärts-Gradientenfluss. `JacobianLens` unterstützt automatisch zwei Betriebsarten (in `analyze_dynamical_isometry` nutzen Schichten mit $\min(m, n) \le 32$ exakte SVD; größere Schichten wechseln nahtlos auf matrixfreies Probing):

### Exakte Jacobi-SVD vs. matrixfreies randomisiertes Probing

| Modus | Algorithmus & Kosten | Formeln | Wann verwenden? |
| :--- | :--- | :--- | :--- |
| **Exakte Materialisierung + zyklische Jacobi-SVD** | Materialisiert $J$ via `exact_jacobian_from_jvp` ($n$ JVP-Aufrufe), `exact_jacobian_from_vjp` ($m$ VJP-Aufrufe) oder zentrale FD 2. Ordnung (`exact_jacobian_from_fd`). Führt rein in Rust geschriebenen `f64`-zyklischen Jacobi-Eigenlöser (bis zu 128 Sweeps) auf der kleineren Gram-Matrix aus ($J^\top J$ bei $n \le m$, sonst $J J^\top$). Kosten: $O(mn)$ Speicher, $O(\min(m,n)^3)$ SVD. | $\sigma_i = \sqrt{\lambda_i(J^\top J)}$ exakt bis Maschinengenauigkeit | Kleine/mittlere Ops, eigene Aktivierungen, Unit-Tests, Schichten mit $\min(m,n) \le 32$ |
| **Matrixfreies Hutchinson + Subspace-Rayleigh-Ritz** | Materialisiert $J$ niemals. Kombiniert `hutchinson_probes` (Standard `32`) deterministische `PhiloxRng`-Rademacher-Sonden $z_r \in \{-1, +1\}^n$ mit zweistufiger Modifizierter Gram-Schmidt-Unterraumiteration (`power_iters=32`, `top_k=8`, Oversampling `+2`) + Rayleigh-Ritz-Projektion. Kosten: $O(P + \text{iters} \cdot (k + 2))$ JVP-/VJP-Aufrufe, $O((m+n)k)$ Speicher. | $\widehat{\|J\|_F^2} = \frac{1}{P}\sum_{r=1}^{P} \|J z_r\|_2^2$ (exakt auf Diagonalmatrizen!), Top-$k$-Singulärwerte $\hat{\sigma}_1 \ge \dots \ge \hat{\sigma}_k$ via Rayleigh-Ritz auf $J^\top J$ | Hochdimensionale Attention-Blöcke, MLPs, ResBlocks, Diffusions-UNets ($d \ge 256$) |

### `JacobianSpectrumReport`, dynamische Isometrie & Sensitivitätskarten richtig lesen

| Feld / Metrik | Formel | Gesunder Bereich & Interpretation |
| :--- | :--- | :--- |
| `sigma_max` ($\sigma_{\max}$) | $\|J\|_2 = \max_{\|v\|_2=1} \|Jv\|_2$ | Nahe $1.0$ pro Block; `< vanishing_threshold` (`1e-3`) meldet verschwindende Verstärkung, `> exploding_threshold` (`1e2`) meldet explodierende Verstärkung |
| `sigma_min` ($\sigma_{\min}$) | Kleinster Singulärwert von $J$ | Nahe `0` deutet auf Kernraum / Informationsverlust entlang bestimmter Eingaberichtungen hin |
| `condition_number` ($\kappa$) | $\sigma_{\max} / \sigma_{\min}$ | `< 10` ideal; `> ill_conditioned_threshold` (`1e4`) bremst Optimizer erster Ordnung drastisch aus |
| `mean_squared_gain_chi1` ($\chi_1$) | $\|J\|_F^2 / n_{\text{in}} = \frac{1}{n_{\text{in}}}\sum_i \sigma_i^2$ | **Ziel der dynamischen Isometrie**: $\chi_1 \approx 1.0$ erhält Aktivierungs- & Gradientenvarianz über die Tiefe hinweg |
| `stable_rank` | $\|J\|_F^2 / \sigma_{\max}^2 \in [1, \min(m, n)]$ | Stetiger Proxy für den numerischen Rang; fällt bei Repräsentationskollaps nahe `1.0` (`rank_collapse_ratio = 0.15`) |
| `effective_rank` | $\exp\!\big(-\sum_i p_i \ln p_i\big)$, $p_i = \sigma_i^2 / \sum_j \sigma_j^2$ | Shannon-Entropie des quadrierten Singulärspektrums; zeigt, wie gleichmäßig Kapazität genutzt wird |
| `cumulative_log_gain` | $\sum_{\ell=0}^{L} \ln \sigma_{\max}^{(\ell)}$ | In `DynamicalIsometryProfile`: bleibt bei isometrischen Stacks nahe `0`; identifiziert `worst_vanishing_layer`, `worst_exploding_layer` und `worst_rank_collapse_layer` |
| `SensitivityMap` | Spaltennormen $\|J_{\cdot, j}\|_2$, Zeilennormen $\|J_{i, \cdot}\|_2$ | `sensitivity_from_matrix` ordnet `top_influential_inputs`, um Shortcut-Features oder tote Ausgabekanäle aufzudecken |

### Standardwerte von `JacobianLensConfig` & praktischer Durchgang

| Parameter | Standard | Aufgabe |
| :--- | :--- | :--- |
| `power_iters` | `32` | Unterraum-Iterationsdurchläufe auf $J^\top J$ (auf `48–64` erhöhen, wenn obere Singulärwerte dicht beieinanderliegen) |
| `top_k` | `8` | Anzahl der im matrixfreien Modus extrahierten Top-Singulärwerte (intern mit `+2` überabgetastet) |
| `hutchinson_probes` | `32` | Deterministische `PhiloxRng`-Rademacher-Sonden für $\widehat{\|J\|_F^2}$ (auf `64–128` erhöhen für geringere $\chi_1$-Varianz) |
| `seed` | `0x51A0_7AC0` | Reproduzierbarer L0-Philox-Seed, damit wiederholte Diagnose-Snapshots bitidentisch bleiben |
| `vanishing_threshold` | `1e-3` | Markiert Schichten mit $\sigma_{\max} < 10^{-3}$ in `DynamicalIsometryProfile` und `DiagnosticsSuite` |
| `exploding_threshold` | `1e2` | Markiert Schichten mit $\sigma_{\max} > 10^2$ als explodierende Verstärkung |
| `ill_conditioned_threshold` | `1e4` | Markiert Schichten mit $\kappa = \sigma_{\max} / \sigma_{\min} > 10^4$ |
| `rank_collapse_ratio` | `0.15` | Markiert Schichten, bei denen $\text{stable\_rank} / \min(m, n) < 0.15$ gilt |

**Praxis-Faustregel für tiefe Stacks (32–128 Transformer-Schichten):**
Führen Sie `analyze_dynamical_isometry` bei der Initialisierung (Schritt 0) und nach dem Warmup (Schritt 500) aus. In einem isometrischen Residual-Netz bleibt `log_sigma_max` jedes Blocks nahe `0.0` (etwa $[-0.1, +0.15]$), sodass `total_log_gain` begrenzt bleibt, statt Richtung $\pm 30$ zu driften (was einer Gradientenskalierung von $e^{\pm 30} \approx 10^{\pm 13}$ entspricht!). Nutzen Sie `sensitivity_from_matrix` auf kleinen Routing-/Gating-Heads, um sicherzustellen, dass keine einzelne Eingabekoordinate die Ausgabevarianz dominiert.

```python
from synop.inspect import JacobianLens

lens = JacobianLens(power_iters=40, top_k=4, hutchinson_probes=64, seed=42)
profile = lens.analyze_dynamical_isometry([
    ("embed", 4, 4, lambda v: [1.0 * x for x in v], lambda u: [1.0 * y for y in u]),
    ("bottleneck", 4, 4, lambda v: [1e-4 * x for x in v], lambda u: [1e-4 * y for y in u]),
    ("mlp_block", 4, 4, lambda v: [250.0 * x for x in v], lambda u: [250.0 * y for y in u]),
    ("lm_head", 4, 4, lambda v: [0.95 * x for x in v], lambda u: [0.95 * y for y in u]),
])
assert profile["worst_vanishing_layer"] == 1  # bottleneck
assert profile["worst_exploding_layer"] == 2  # mlp_block

# Pinpoint which input dimensions drive output changes:
sens = JacobianLens.sensitivity_from_matrix([1.0, 0.0, 3.0, 0.0, 2.0, 4.0], out_dim=2, in_dim=3, top_k=2)
print("Top influential input indices:", sens["top_influential_inputs"])  # [(2, 5.0), (1, 2.0)]
```

---

## 3. `GradientChecker` — Numerische & Adjungierten-Verifikation in 4 Modi

Ein subtiler Vorzeichenfehler, ein vergessener Kettenregelfaktor oder ein falscher Reduktions-Stride in einem eigenen Backward-Kernel kann die Modellqualität stillschweigend verschlechtern, ohne abzustürzen. `GradientChecker` verifiziert skalare Gradienten (`check_scalar_grad`), vollständige Jacobi-Matrizen (`check_jacobian`), matrixfreie Adjungierte (`check_adjoint_vjp_jvp`), HVPs zweiter Ordnung (`check_hessian_symmetry`, `check_gradgrad`) und bitgenauen Determinismus (`check_determinism`).

### Vollständige Herleitung & Vergleich aller 4 Verifikationsmodi

1. **`Forward1st`** — $O(h)$-Abbruchfehler (Standard `eps = 1e-6`):
   $$D_f(h) = \frac{f(x + h e_i) - f(x)}{h} = f'(x_i) + \frac{h}{2} f''(x_i) + O(h^2)$$
   Erfordert $n + 1$ Vorwärtsauswertungen. Schneller Smoke-Check, kann aber subtile $10^{-5}$-Kernel-Fehler nicht vom Abbruchfehler trennen.

2. **`Central2nd`** — $O(h^2)$-Abbruchfehler (Standard `eps = 1e-4`):
   $$D_c(h) = \frac{f(x + h e_i) - f(x - h e_i)}{2h} = f'(x_i) + \frac{h^2}{6} f'''(x_i) + O(h^4)$$
   Erfordert $2n$ Vorwärtsauswertungen. Symmetrische Störungen heben alle geraden Taylor-Terme ($f''$, $f^{(4)}$, $\dots$) auf.

3. **`Richardson4th` (Standard)** — $O(h^4)$-Abbruchfehler (Standard `eps = 1e-3`):
   Ein Schritt Richardson-Extrapolation tilgt den $O(h^2)$-Term aus $D_c(h)$ und $D_c(h/2)$:
   $$D_R(h) = \frac{4\, D_c(h/2) - D_c(h)}{3} = \frac{-f(x + h e_i) + 8 f(x + \tfrac{h}{2} e_i) - 8 f(x - \tfrac{h}{2} e_i) + f(x - h e_i)}{6h} = f'(x_i) - \frac{h^4}{120} f^{(5)}(x_i) + O(h^6)$$
   Erfordert $4n$ Auswertungen und eliminiert sowohl $O(h^2)$- als auch $O(h^3)$-Fehler!

   > **Warum `h = 1e-4 .. 1e-3` in IEEE-754-`f64` besser ist als `h = 1e-7`:**
   > Der numerische Gesamtfehler ist die Summe aus **Abbruchfehler** und **Gleitkomma-Auslöschungsrundung**:
   > $$E_{\text{total}}(h) \approx C_{\text{trunc}}\, h^p + C_{\text{round}}\, \frac{\epsilon_{\text{mach}}}{h}, \qquad \epsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$$
   > Minimierung von $E_{\text{total}}(h)$ liefert $h^* \sim \epsilon_{\text{mach}}^{1/(p+1)}$. Für `Central2nd` ($p=2$) gilt $h^* \approx 6 \times 10^{-6}$ (beste Genauigkeit $\sim 10^{-11}$); für `Richardson4th` ($p=4$) gilt $h^* \approx 7 \times 10^{-4}$ (beste Genauigkeit **$\sim 10^{-13}$**!). Die Wahl von $h = 10^{-7}$ verschenkt 7 Ziffern durch katastrophale Auslöschung in $f(x+h) - f(x-h)$, ohne bei $h^4$ etwas zu gewinnen. Nutzen Sie `Richardson4th` mit `eps=1e-4..1e-3` immer bei stark gekrümmten Ops wie Softmax, LogSumExp, RMSNorm, RoPE oder SDE-Log-Probs.

4. **`O(1)`-matrixfreier VJP–JVP-Adjungiertentest** (`check_adjoint_vjp_jvp`):
   Finite Differenzen skalieren mit $O(n)$ Vorwärtspässen — unbrauchbar bei einem 10M-Parameter-Attention- oder MoE-Kernel. Nach Definition der Transponierten gilt für **jeden** zufälligen Eingabetangentenvektor $v \in \mathbb{R}^n$ und Ausgabekotangentenvektor $u \in \mathbb{R}^m$:
   $$\langle \mathrm{JVP}(v),\; u \rangle = \langle J v,\; u \rangle \stackrel{?}{=} \langle v,\; J^\top u \rangle = \langle v,\; \mathrm{VJP}(u) \rangle$$
   Mit `adjoint_probes = 16` deterministischen `PhiloxRng`-Paaren lässt sich ein beliebig großer eigener Kernel in **$O(1)$ Vorwärts- + Rückwärtsaufrufen** bis auf Maschinengenauigkeit prüfen!

### Kurzreferenz zur Moduswahl

| Modus | Vorwärts-/Rückwärtsaufrufe | Abbruchfehler | Standard-`eps` | Bester Anwendungsfall |
| :--- | :--- | :--- | :--- | :--- |
| `Forward1st` | $n + 1$ Vorwärts | $O(h)$ | `1e-6` | Schneller Smoke-Test beim Prototyping |
| `Central2nd` | $2n$ Vorwärts | $O(h^2)$ | `1e-4` | Standard-`gradcheck` auf kleinen/mittleren Ops |
| `Richardson4th` | $4n$ Vorwärts | **$O(h^4)$** | `1e-3` | Hochpräzise Prüfung gekrümmter Ops (Softmax, RMSNorm, RoPE, SDEs) |
| `check_adjoint_vjp_jvp` | $16$ JVP + $16$ VJP | Maschinen-$\epsilon$ | k. A. | Schichten im Produktionsmaßstab ($10^5\text{–}10^8$ Params) in $O(1)$-Zeit |

### Bestanden/Fehlgeschlagen-Toleranz & Prüfungen zweiter Ordnung / Determinismus

- **Elementweises Kriterium**: $|a_i - n_i| \le \text{atol} + \text{rtol} \cdot |n_i|$ (Standard `rtol = 1e-4`, `atol = 1e-5`), mit Bericht von `max_abs_err`, `max_rel_err`, `mean_abs_err`, `worst_index`, `analytic_at_worst`, `numeric_at_worst` und `non_finite_count`.
- **Hesse-Symmetrie (`check_hessian_symmetry`)**: Prüft $u^\top (H v) \stackrel{?}{=} v^\top (H u)$ über `adjoint_probes` Zufallspaare mittels einer HVP-Closure. Findet defekte Double-Backward- / Zweite-Ordnung-Regeln sofort.
- **Grad-von-Grad (`check_gradgrad`)**: Verifiziert ein analytisches gerichtetes Hesse-Vektor-Produkt $H(x)v$ gegen finite Differenzen von $\nabla f(x + t v)$ entlang der Richtung $v$ mit dem konfigurierten Stencil (`Forward1st` / `Central2nd` / `Richardson4th`).
- **Bitgenauer Determinismus (`check_determinism`)**: Ruft `eval_fn` `determinism_trials = 4`-mal auf und vergleicht rohe IEEE-754-Bitmuster (`f64::to_bits`), mit Meldung von `bitwise_deterministic`, `max_drift`, `non_finite_count` und `subnormal_count` — entlarvt nicht-deterministische GPU-`atomicAdd`-Reduktionen oder uninitialisierte Puffer.

```python
from synop.inspect import GradientChecker

gc = GradientChecker(method="richardson4th", eps=1e-3, rtol=1e-6, atol=1e-8)

# Second-order checks: Hessian symmetry + directional HVP (gradgradcheck)
# For f(x) = 0.5 * (2*x0^2 + 2*x0*x1 + 5*x1^2), H = [[2, 1], [1, 5]]
h_sym = gc.check_hessian_symmetry(dim=2, hvp_fn=lambda v: [2.0 * v[0] + v[1], v[0] + 5.0 * v[1]])
assert h_sym["passed"]

gg = gc.check_gradgrad(
    x=[0.4, -0.7], v=[1.0, -0.5],
    analytic_hvp=[2.0 * 1.0 + (-0.5), 1.0 + 5.0 * (-0.5)],
    grad_fn=lambda pt: [2.0 * pt[0] + pt[1], pt[0] + 5.0 * pt[1]],
)
assert gg["passed"]

# Bitwise determinism & subnormal audit
det = gc.check_determinism(eval_fn=lambda: [0.125, -2.5, 1.0])
assert det["bitwise_deterministic"] and det["non_finite_count"] == 0
```

---

## 4. `NormChecker` — Multi-Norm, Präzisions-Headroom & Welford-Spike-Alarme

`NormChecker` (`crates/synop-inspect/src/norm_checker.rs`) prüft Gewichte, Gradienten, Aktivierungen und Optimizer-Updates in jedem Trainingsschritt mit $O(1)$ Speicher pro Schicht.

### Einzel-Tensor-Metriken (`TensorNormMetrics` über `compute_tensor_norms`)

| Metrik | Mathematische Definition | Diagnostischer Zweck |
| :--- | :--- | :--- |
| `l1_norm`, `l2_norm`, `linf_norm` | $\sum |x_i|$, $\sqrt{\sum x_i^2}$, $\max |x_i|$ | Gesamtenergie, Sparsity vs. dichte Amplitude, Maximal-Ausreißer |
| `rms_norm` | $\sqrt{\frac{1}{N} \sum x_i^2}$ | Dimensionsnormierte Skala, vergleichbar über Schichten unterschiedlicher Breite |
| `crest_factor` | $L_\infty / \max(\text{RMS}, \epsilon)$ | Ausreißer-Spitzigkeit; Warnung ab `15.0`, kritisch ab `50.0` (kündigt Quantisierungs- & Attention-Logit-Explosion an) |
| `zero_fraction` | $\frac{1}{N} \sum \mathbb{1}[x_i = 0]$ | Detektor für tote ReLUs / kollabiertes LoRA / maskierte Kanäle (`dead_fraction_warn = 0.5`) |
| `subnormal_fraction` | Anteil subnormaler IEEE-754-`f32`-Werte | Erkennt Präzisionsverlust & CPU-/GPU-Slow-Path-Leistungsfallen |
| `nan_count`, `pos_inf_count`, `neg_inf_count` | Exakte Zähler nicht-endlicher Werte (`has_non_finite`) | Sofortiger `Critical`-Befund ohne Abbruch der Berichtserzeugung |
| `fp8_e4m3_headroom_db` | $20 \log_{10}\!\big(\frac{448.0}{\max(L_\infty, \epsilon)}\big)$ | Reserve in dB unterhalb von `FP8_E4M3_MAX_FINITE = 448.0`; **negativ = FP8-Überlauf/-Sättigung!** |
| `bf16_min_normal_margin` | $\log_{10}\!\big(\frac{\min_{x_i \neq 0}|x_i|}{2^{-126}}\big)$ | Dekaden oberhalb von `BF16_MIN_NORMAL = f32::MIN_POSITIVE`; **negativ = BF16-Underflow-Risiko!** |
| `spectral_norm` & `stable_rank` | $\sigma_{\max}(W)$ (20 Potenziterationen) & $\|W\|_F^2 / \sigma_{\max}^2$ | Wird berechnet, sobald `matrix_shape = (rows, cols)` übergeben wird; verfolgt Gewichtsrang-Kollaps & Lipschitz-Wachstum |

### Schrittweise Schichtverhältnisse, Fluss & Online-Welford-Spikes 4. Ordnung (`observe_step`)

Wenn Sie geordnete Schichten (`weights`, optional `grads`, `activations`, `updates`, `weight_shape`) an `observe_step(step, layers, grad_clip_threshold)` übergeben:

1. **Gradient-to-Weight-Verhältnis** ($\|\nabla W\|_2 / \|W\|_2$): Warnt ab `grad_weight_ratio_warn = 1.0`, kritisch ab `grad_weight_ratio_critical = 10.0`.
2. **Update-to-Weight-Verhältnis** ($\|\Delta W\|_2 / \|W\|_2$): Klassischer Karpathy-/DeepMind-Stabilitätsindikator — **der gesunde Bereich liegt typischerweise bei $10^{-4}\text{–}10^{-2}$**. `NormCheckerConfig` meldet unterhalb von `update_weight_ratio_min = 1e-5` (eingefrorene/untersteuerte Schicht), warnt oberhalb von `update_weight_ratio_max = 1e-2` und markiert oberhalb von `update_weight_ratio_critical = 1e-1` als kritisch (Schrittweite sprengt Parameterskala).
3. **Gradientenfluss-Verhältnis benachbarter Schichten** (`LayerFlowRatio`): Berechnet $\|\nabla_{\text{from}}\|_2 / \max(\|\nabla_{\text{to}}\|_2, \epsilon)$ zwischen aufeinanderfolgenden Schichten mit endlichen Gradienten und alarmiert außerhalb von `[layer_flow_ratio_min = 1e-2, layer_flow_ratio_max = 1e2]` (sowie `Critical` außerhalb von `[1e-3, 1e3]`) — begleitet von optionaler `activation_norms`-Überwachung gegen Vorwärts-/Rückwärtsdämpfung.
4. **Online-Welford-Spike-Erkennung**: Führt pro `path_id` einen `OnlineWelfordState` 4. Ordnung für laufenden Mittelwert & Varianz der Gradienten-$L_2$-Norm jeder Schicht. Nach dem Warmup erzeugt jeder Schritt mit $|g_t - \mu| / \sigma > \text{z\_score\_spike\_threshold}$ (Standard `4.0` in `NormChecker`, `4.5` in `DiagnosticsCallback`) einen `Warn`-Befund samt exaktem `grad_norm_z_score`.
5. **Tracking der Clip-Sättigung**: Erfasst `clip_saturated` pro Schicht sowie `clip_saturation_rate` / `global_clip_saturation_rate()` über alle Schritte — dauerhafte Sättigung `> 50 %` zeigt, dass Ihre Lernrate oder Loss-Skalierung in jedem Schritt gegen den Gradienten-Clipper ankämpft.

### Schwellenwert-Übersicht von `NormCheckerConfig`

| Config-Feld | Standard | Schweregrad-Auslöser |
| :--- | :--- | :--- |
| `update_weight_ratio_min` / `_max` / `_critical` | `1e-5` / `1e-2` / `1e-1` | `Warn` außerhalb `[1e-5, 1e-2]`; `Critical` oberhalb `1e-1` |
| `grad_weight_ratio_warn` / `_critical` | `1.0` / `10.0` | `Warn` oberhalb `1.0`; `Critical` oberhalb `10.0` |
| `crest_factor_warn` / `_critical` | `15.0` / `50.0` | `Warn` oberhalb `15.0`; `Critical` oberhalb `50.0` |
| `layer_flow_ratio_min` / `_max` | `1e-2` / `1e2` | `Warn` außerhalb `[1e-2, 1e2]`; `Critical` außerhalb `[1e-3, 1e3]` |
| `dead_fraction_warn` | `0.5` | `Warn`, wenn der Anteil exakter Nullen `50 %` überschreitet |
| `z_score_spike_threshold` | `4.0` | `Warn`, wenn der schichtweise Welford-Gradienten-$L_2$-z-Score `4.0σ` überschreitet |
| `spectral_power_iters` / `eps` | `20` / `1e-12` | Steuert 2D-$\sigma_{\max}$-Genauigkeit und Sicherheitsboden gegen Division durch null |

```python
from synop.inspect import NormChecker

nc = NormChecker(z_score_spike_threshold=4.0)
for step in range(1, 8):
    scale = 25.0 if step == 7 else 1.0  # simulate a sudden step-7 gradient spike
    rep = nc.observe_step(
        step=step,
        layers=[
            {"path_id": 0, "layer_name": "attn.q_proj", "weights": [0.5, -0.3, 0.2, 0.4],
             "weight_shape": (2, 2), "grads": [0.02 * scale, -0.01 * scale, 0.01 * scale, 0.02 * scale]},
            {"path_id": 1, "layer_name": "mlp.down", "weights": [0.4, 0.1, -0.5, 0.3],
             "weight_shape": (2, 2), "grads": [0.01, -0.02, 0.01, -0.01]},
        ],
        grad_clip_threshold=1.0,
    )
print("Step 7 findings:", rep["findings"])
print("Adjacent flow ratios:", rep["flow_ratios"])
print("Global clip saturation rate:", nc.global_clip_saturation_rate())
```

---

## 5. `DiagnosticsSuite` & `DiagnosticsCallback`

`DiagnosticsSuite` vereint die Ausgaben von `NormChecker`, `JacobianLens` und `GradientChecker` in einem einzigen `DiagnosticsSnapshot` mit **abhängigkeitsfreien Exportern**:

- **RFC 8259 JSON (`to_json()` / `export_json()`)**: Strikt konformes JSON — nicht-endliche Floats (`NaN`, `±Inf`) werden als `null` serialisiert, während exakte Ganzzahlen `nan_count` / `pos_inf_count` erhalten bleiben. Ideal für CI-Regressions-Gates:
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
    "jacobian_layers": [],
    "grad_checks": [],
    "findings": []
  }
  ```
- **GitHub-Flavored Markdown (`to_markdown()` / `export_markdown()`)**: Direkt einfügbar in PR-Kommentare, Experimentlogs oder Slack-/GitHub-Actions-Zusammenfassungen.
- **Eigenständiges interaktives SVG-HTML (`to_html()` / `export_html()` + Python `_repr_html_()`)**: Keine externen JS- oder CDN-Links — öffnet sich offline in jedem Browser und rendert automatisch inline in Jupyter-Notebooks!
- **`DiagnosticsCallback` (`synop-framework`)**: Lässt sich direkt in jeden Schicht-6-Trainer (`SftTrainer`, `GrpoTrainer`, `PpoTrainer`, `DpoTrainer`, `EnvPpoTrainer` usw.) einhängen. Konfigurieren Sie `DiagnosticsCallbackConfig { model_name, every_n_steps, max_history, spike_z_threshold, stop_on_critical }`, oder nutzen Sie `DiagnosticsCallback::with_probe(cfg, probe_fn)`, um alle $N$ Schritte vollständige `JacobianLens`- / `NormChecker`-Snapshots einzuspeisen.
- **Automatisiertes CI-Gate-Muster**: Parsen Sie `to_json()` am Ende eines 10-Schritt-Smoke-Tests und lassen Sie die Pipeline fehlschlagen, falls `summary.has_critical == true` oder `summary.grad_check_passed_count < summary.grad_check_count` — so fangen Sie defekte eigene Kernel, NaNs oder FP8-Überläufe ab, *bevor* ein Multi-Node-Lauf startet.

---

## 6. Vollständige ausführbare Beispiele in allen 6 Sprachen

### 1. Python (`synop.inspect`)
```python
import json, math
from synop.inspect import JacobianLens, GradientChecker, NormChecker, DiagnosticsSuite

# 1. Richardson 4th-order gradient check + O(1) VJP-JVP adjoint test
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

# 2. Exact Jacobian SVD + matrix-free spectral analysis
spec = JacobianLens.analyze_exact_matrix([3.0, 0.0, 4.0, 0.0, 0.0, 2.0], out_dim=3, in_dim=2)
assert math.isclose(spec["sigma_max"], 5.0, rel_tol=1e-12)

# 3. NormChecker standalone + DiagnosticsSuite unified dashboard (renders inline in Jupyter!)
nc = NormChecker()
t_norms = nc.compute_tensor_norms([0.1, -0.4, 1.2, 0.8], matrix_shape=(2, 2))
print("FP8 headroom (dB):", t_norms["fp8_e4m3_headroom_db"], "spectral:", t_norms["spectral_norm"])

suite = DiagnosticsSuite(model_name="demo_mlp")
suite.observe_layer(step=1, path_id=0, layer_name="fc1", weights=[0.1, -0.4, 1.2, 0.8],
                    shape=(2, 2), grads=[0.01, -0.02, 0.03, 0.01], updates=[1e-4, -2e-4, 3e-4, 1e-4])
suite.record_jacobian(path_id=0, layer_name="fc1", spectrum_dict=spec)
suite.record_grad_check(path_id=0, name="cubic_loss", report_dict=g_rep)
assert not suite.has_critical
payload = json.loads(suite.to_json())
html = suite.to_html()  # also returned by suite._repr_html_() in Jupyter
```

### 2. Rust (`synop_inspect` + `DiagnosticsCallback`)
```rust
use std::sync::Arc;
use synop_framework::{DiagnosticsCallback, DiagnosticsCallbackConfig};
use synop_inspect::{
    DiagnosticsSnapshot, FiniteDiffMethod, GradCheckConfig, GradientChecker,
    JacobianLens, JacobianLensConfig, LayerNormInput, NormChecker, NormCheckerConfig,
};

let gc = GradientChecker::new(GradCheckConfig::for_method(FiniteDiffMethod::Richardson4th));
let rep = gc.check_scalar_grad(&[0.5, -1.2], &[0.75, 4.32], |x| Ok(x.iter().map(|v| v * v * v).sum()))?;
assert!(rep.passed);

let spec = JacobianLens::analyze_exact_matrix(&[3.0, 0.0, 4.0, 0.0, 0.0, 2.0], 3, 2)?;
let mut nc = NormChecker::new(NormCheckerConfig::default())?;
let norm_rep = nc.observe_step(1, &[LayerNormInput::new(0, "fc1", &[0.1, -0.4, 1.2, 0.8])
    .with_weight_shape(2, 2).with_grads(&[0.01, -0.02, 0.03, 0.01])], Some(1.0))?;

let snap = DiagnosticsSnapshot::new(1, "demo_mlp").with_norm_report(norm_rep);
let _json = snap.to_json();
let _cb = DiagnosticsCallback::with_probe(DiagnosticsCallbackConfig::default(),
    Arc::new(move |step, _metrics| Some(DiagnosticsSnapshot::new(step as u64, "demo_mlp"))));
```

### 3. TypeScript (`@synop/core` Node-API v9)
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

### 4. C++20 (`synop/diagnostics.hpp`, `-fno-exceptions`-kompatibel)
```cpp
#include "synop/diagnostics.hpp"
using namespace synop::diagnostics;

// 1. 4th-order Richardson gradient check + matrix-free O(1) adjoint check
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

### 5. C# / Unity (`SynOP.Inspect`)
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

### 6. Java 23 Panama FFM (`rs.synop.diagnostics.Diagnostics`)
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

---

## 7. Diagnose-Triage-Spickzettel

Verwenden Sie diese Schnellreferenz immer dann, wenn ein Trainingslauf stagniert, divergiert oder unerwartete Gradienten liefert:

| Beobachtetes Symptom | Zu prüfende Metrik / Tool | Wahrscheinliche Ursache | Konkrete Lösung |
| :--- | :--- | :--- | :--- |
| Loss stagniert sofort bei einem neuen eigenen Op | `GradientChecker::check_adjoint_vjp_jvp` & `check_scalar_grad` (`Richardson4th`) | Vorzeichenfehler, fehlende Transponierung oder vergessene Reduktionsskala im eigenen VJP | Rückwärtsformel korrigieren, bis `adjoint` bis Maschinen-$\epsilon$ und `Richardson4th` `< 1e-8` besteht |
| Tiefes Netz trainiert nur obere Schichten; frühe Schichten eingefroren | `JacobianLens::analyze_dynamical_isometry` (`cumulative_log_gain`, `worst_vanishing_layer`) & `NormChecker::flow_ratios` | $\sigma_{\max} \ll 1$ oder $\chi_1 \ll 1$ im Engpass- / Residual-Zweig | Auf orthogonale/muP-Initialisierung wechseln, Pre-LN / RMSNorm hinzufügen oder Residual-Zweige mit $1/\sqrt{2L}$ skalieren |
| Plötzliches `NaN` nach Hunderten gesunder Schritte | `NormChecker`: `grad_norm_z_score > 4.0`, `crest_factor > 50`, `fp8_e4m3_headroom_db < 0` | Attention-Logit-Ausreißer oder FP8-E4M3-Sättigung (`> 448.0`) | QK-Norm / Logit-Soft-Capping aktivieren, SmoothQuant-Kanalausgleich anwenden, `VerifiedGrads::clip_and_verify` ergänzen |
| Training oszilliert; Gewichte driften wild | `update_to_weight_ratio > 1e-2` (oder `> 1e-1` kritisch) & `clip_saturation_rate > 0.5` | Lernrate zu hoch oder AdamW-Warmup zu kurz | Spitzen-LR um Faktor 2–3 reduzieren, Warmup verlängern, prüfen dass `update_to_weight_ratio` sich in $10^{-4}\text{–}10^{-2}$ einpendelt |
| Stiller Präzisionsverlust in BF16 / Mixed Precision | `bf16_min_normal_margin < 0` oder steigende `subnormal_fraction` | Winzige Gradienten / Loss-Werte fallen auf BF16-Subnormals oder null ab | Dynamische Loss-Skalierung via `GradScaler` aktivieren oder Akkumulator-/Log-Prob-Reduktionen in `f32` halten |
| Repräsentations- / LoRA-Kollaps (geringe Ausgabediversität) | `stable_rank` / `effective_rank` stürzen Richtung `1.0`; `zero_fraction > 0.5` | Zu aggressives Weight Decay, tote ReLU-Einheiten oder Rang-1-Gradientendominanz | ReLU durch SiLU/GELU ersetzen, Weight Decay auf Normen/Biases senken, `GradConflictAnalyzer` auf gegensätzliche Tasks prüfen |
| Identischer Seed liefert unterschiedliche Loss-Kurven über Läufe | `GradientChecker::check_determinism` (`bitwise_deterministic == false`) | Nicht-deterministisches GPU-`atomicAdd`, ungeseedetes Dropout oder Race Condition | Deterministische Reduktionskernel aktivieren und L0-`PhiloxRng`-Seeds durch alle stochastischen Ops durchreichen |
| 2.-Ordnung-Optimizer / MAML / Meta-Grad divergiert | `GradientChecker::check_hessian_symmetry` & `check_gradgrad` | Asymmetrischer oder veralteter HVP-Graph zweiter Ordnung (`u^T H v != v^T H u`) | Berechnungsgraph erster Ordnung sauber erhalten und HVP-Symmetrie vor dem Training auf `< 1e-6` verifizieren |
