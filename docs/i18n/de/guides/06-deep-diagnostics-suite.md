# 06 — Deep Diagnostics Suite (`synop-inspect`)

Stille numerische Fehler — fehlerhafte benutzerdefinierte Backward-Regeln, explodierende oder verschwindende Layer-Jacobi-Matrizen, Gradienten-Spikes, FP8-Überläufe oder nicht-deterministische Kernel — verschwenden Tage an Rechenzeit.

Die **SynOP Deep Diagnostics Suite** (`crates/synop-inspect`, `#![forbid(unsafe_code)]`, **0 externe Crates**) bietet Entwicklern mathematisch fundierte Echtzeit-Introspektion in **allen 6 Sprachen** (Rust, Python, TypeScript, C99/C++20, C#/Unity, Java 23 / KMP).

---

## 1. Architekturübersicht

```mermaid
flowchart TD
    M["Modell / Custom Op / Trainingsschritt"] --> JL["JacobianLens<br/>Exakte Jacobi-SVD &amp; Matrix-Free<br/>Hutchinson / Rayleigh-Ritz"]
    M --> GC["GradientChecker<br/>Forward 1st / Central 2nd /<br/>Richardson 4th / O(1) Adjoint /<br/>Hesse-Symmetrie / Determinismus"]
    M --> NC["NormChecker<br/>L1/L2/Linf/RMS/Spektral/StableRank<br/>FP8- &amp; BF16-Headroom<br/>Update-to-Weight &amp; Welford-Spikes"]

    JL & GC & NC --> DS["DiagnosticsSuite"]
    DS --> JSON["RFC 8259 JSON"]
    DS --> MD["Markdown-Bericht"]
    DS --> HTML["Eigenständiges interaktives SVG-HTML<br/>(+ Jupyter _repr_html_())"]
    DS --> CB["DiagnosticsCallback<br/>(Framework-Trainer-Hook)"]
```

---

## 2. `JacobianLens` — Spektral- & Dynamische Isometrieanalyse

Analysiert die lokale lineare Sensitivität $J = \frac{\partial f(x)}{\partial x}$, um verschwindende oder explodierende Signalausbreitung sowie schlechte Konditionierung frühzeitig aufzudecken:

- **Exakte Jacobi-SVD**: Materialisiert die vollständige Jacobi-Matrix per JVP-/Finite-Differenzen-Abtastung für kleine bis mittlere Schichten und berechnet exakte Singulärwerte $\sigma_1 \ge \dots \ge \sigma_r$, Konditionszahl $\kappa = \sigma_1 / \sigma_r$, Frobenius-Norm, effektiven Rang sowie den stabilen Rang $\|J\|_F^2 / \|J\|_2^2$.
- **Matrixfreie Spektralanalyse im Großmaßstab**: Für hochdimensionale Schichten, bei denen das Materialisieren von $J$ nicht praktikabel ist:
  - **Hutchinson-Spurschätzer** (Rademacher-/Gauß-Sonden) für $\|J\|_F^2 = \mathrm{tr}(J^\top J)$
  - **Rayleigh-Ritz / Potenziteration** über JVP- & VJP-Closures für die größten Singulärwerte $\sigma_{\max}$
- **Mehrschichtiges Profil für dynamische Isometrie**: Verfolgt die Streuung der Singulärwerte über die Tiefe, um zu prüfen, ob die Signalvarianz in tiefen Residual-/Attention-Stacks nahe $1.0$ bleibt.
- **Direktionale Sensitivitätskarte**: Identifiziert, welche Eingangskoordinaten den stärksten Einfluss auf die Ausgabe ausüben.

---

## 3. `GradientChecker` — Numerische & Adjungierte Verifikation in 4 Modi

Überprüft analytische Backward-Pässe (`autograd` oder benutzerdefinierte Kernel) mit mathematischer Präzision:

| Modus | Formel / Verfahren | Abbruchfehler | Optimal für |
| :--- | :--- | :--- | :--- |
| **`Forward1st`** | $\frac{f(x + h e_i) - f(x)}{h}$ | $O(h)$ | Sehr schnelle Plausibilitäts- und Smoke-Checks |
| **`Central2nd`** | $\frac{f(x + h e_i) - f(x - h e_i)}{2h}$ | $O(h^2)$ | Produktiven Standard-`gradcheck` |
| **`Richardson4th`** | $\frac{4 D_c(h/2) - D_c(h)}{3}$ | **$O(h^4)$** | Hochpräzise Verifikation empfindlicher Kernel (Softmax, RMSNorm, RoPE, SDEs) |
| **`O(1)` VJP–JVP-Adjungiertentest** | $\langle \mathrm{JVP}(v), u \rangle \stackrel{?}{=} \langle v, \mathrm{VJP}(u) \rangle$ | Maschinen-$\epsilon$ | **Beliebig große Tensoren** (1M+ Parameter) in $O(1)$ Forward-/Backward-Aufrufen! |

Zusätzliche integrierte Prüfungen:
- **Hesse-Symmetrie & `gradgradcheck` (HVP)**: Verifiziert $v^\top H w = w^\top H v$ sowie finite Differenzen zweiter Ordnung.
- **Bitgenauer Determinismus-Test**: Führt wiederholte Auswertungen aus, um versteckte Race Conditions oder nicht-deterministische atomare Reduktionen aufzuspüren.

---

## 4. `NormChecker` — Multi-Norm, Präzisions-Headroom & Spike-Erkennung

Überwacht die Gesundheit von Tensoren, Gewichten, Gradienten und Optimierer-Updates ohne externe Abhängigkeiten:

- **Multi-Norm-Metriken**: $L_1$, $L_2$, $L_\infty$, RMS, Anzahl nicht-endlicher Werte (`NaN`/`Inf`), Null-Anteil, **2D-Spektralnorm $\sigma_{\max}$** & **Stable Rank**.
- **Low-Precision-Headroom**:
  - Sättigungsverhältnis gegen das Maximum von `FP8 E4M3` (`FP8_E4M3_MAX_FINITE = 448.0`)
  - Subnormal-/Underflow-Risiko für `BF16` (`BF16_MIN_NORMAL`)
- **Optimierungsverhältnisse & Signalfluss**:
  - **Gradient-to-Weight Ratio** ($\|\nabla W\|_2 / \|W\|_2$)
  - **Update-to-Weight Ratio** ($\|\Delta W\|_2 / \|W\|_2$, gesunder Bereich typischerweise $10^{-4} \sim 10^{-2}$)
  - **Adjacent-Layer Flow Ratio** ($\|a_{\ell+1}\|_2 / \|a_\ell\|_2$)
- **Online-Welford-Spike-Warnungen**: Verfolgt laufenden Mittelwert und Varianz der Schrittnormen mit `OnlineWelfordState` 4. Ordnung und meldet `Warn`-/`Critical`-Befunde bei plötzlichen Z-Score-Ausreißern.

---

## 5. `DiagnosticsSuite` & `DiagnosticsCallback`

Aggregiert Schnappschüsse von `JacobianLens`, `GradientChecker` und `NormChecker` über Trainingsschritte hinweg und exportiert sie als:

- **RFC 8259 JSON** (`to_json()`) für automatisierte CI-Gates und Telemetrie-Ingestion
- **Markdown** (`to_markdown()`) für Experimentprotokolle und PR-Zusammenfassungen
- **Eigenständiges interaktives SVG-HTML** (`to_html()`) — ohne externe JS-/CDN-Abhängigkeiten, direkt inline in Jupyter über `_repr_html_()` darstellbar
- **`DiagnosticsCallback`**: Einbindbarer Trainer-Callback für `synop-framework` zur automatischen schrittweisen Überwachung während SFT-, RL- und Pretraining-Läufen.

---

## 6. Python-Schnellstart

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
