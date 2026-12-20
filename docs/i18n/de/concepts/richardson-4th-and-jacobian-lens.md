# Richardson-Differenzen 4. Ordnung und `JacobianLens`

:::tldr
- **Ziel** | Analytische Autodiff-Ableitungen jenseits der 2.-Ordnung-Rauschgrenze mit `Richardson4th`-Finite-Differences, matrixfreien JVP/VJP-Adjungiertheitstests und spektralem `JacobianLens`-Profiling prüfen.
- **Pipeline** | `GradientChecker` (`Richardson4th` `O(h^4)`, `check_adjoint_vjp_jvp`, `check_hessian_symmetry`) -> `JacobianLens` (exakte zyklische Jacobi-SVD für `min(in, out) <= 32`, sonst Hutchinson + MGS-Subraumiteration).
- **Garantie** | `#![forbid(unsafe_code)]` in ganz `synop-inspect`, Kahan-kompensierte Skalarprodukte, deterministische `PhiloxRng`-Sonden und Früherkennung von verschwindenden, explodierenden oder im Rang kollabierenden Layern.
:::

---

## 1. Zwei komplementäre Gradientenprüfungen

Unit-Tests auf skalaren Loss-Werten übersehen subtile Backward-Pass-Fehler wie transponierte Projektionen, verlorene Masken oder Skalierungsfehler. `synop-inspect` trennt die Korrektheitsprüfung (`GradientChecker`) vom spektralen Stabilitätsprofil (`JacobianLens`).

Beide Module laufen in reinem Rust-`f64` mit deterministischen `PhiloxRng`-Sonden und null externen Abhängigkeiten.

:::cards
@card [FD-STENCIL] `Richardson4th` (`grad_checker.rs`)
Hebt den $O(h^2)$-Taylor-Fehlerterm zentraler Differenzen durch Kombination der Schrittweiten $h$ und $h/2$ auf. Verwendet standardmäßig `eps = 1e-3` und erreicht $O(h^4)$-Abbruchgenauigkeit, ohne $h$ in starke Gleitkomma-Auslöschung zu treiben.

@card [ADJUNGIERTE] `check_adjoint_vjp_jvp` (`grad_checker.rs`)
Prüft die matrixfreie Identität $\langle J v_k, u_k \rangle = \langle v_k, J^\top u_k \rangle$ über `16` deterministische Gauß-Sondenpaare mit Kahan-kompensierten Skalarprodukten (`kahan_dot`). Erkennt JVP/VJP-Fehler in $O(1)$ Auswertungen pro Sonde.

@card [SPEKTRUM] `JacobianLens` (`jacobian_lens.rs`)
Extrahiert Singulärwerte $\sigma_{\max}, \sigma_{\min}$, Konditionszahl $\kappa$, mittlere quadratische Verstärkung $\chi_1$, stabilen Rang und effektiven Shannon-Rang. Schaltet automatisch zwischen exakter zyklischer Jacobi-SVD und matrixfreier randomisierter Subraumiteration um.

@card [ISOMETRIE] `DynamicalIsometryProfile` (`jacobian_lens.rs`)
Akkumuliert $\ln \sigma_{\max}$ über geordnete Layer und markiert `worst_vanishing_layer`, `worst_exploding_layer` und `worst_rank_collapse_layer`, bevor ein voller Trainingslauf Rechenzeit verschwendet.
:::

```mermaid
flowchart TD
    subgraph GC["Ableitungskorrektheit (grad_checker.rs)"]
        FD["FiniteDiffMethod::Richardson4th<br/>(-f(x+h)+8f(x+h/2)-8f(x-h/2)+f(x-h)) / 6h"]:::copper
        ADJ["check_adjoint_vjp_jvp()<br/>&lt;Jv, u&gt; == &lt;v, J^T u&gt; (kahan_dot)"]:::copper
        HES["check_hessian_symmetry()<br/>&lt;u, Hv&gt; == &lt;v, Hu&gt;"]:::copper
    end

    subgraph JL["Spektrale Gesundheit (jacobian_lens.rs)"]
        DIM{"min(in_dim, out_dim) &lt;= 32?"}:::teal
        EXACT["Exaktes J per JVP/VJP<br/>Zyklische Jacobi-SVD auf Gram-Matrix"]:::teal
        MF["Matrixfrei randomisiert<br/>Hutchinson-Frobenius + MGS-Subraum"]:::teal
        ISO["DynamicalIsometryProfile<br/>chi_1, stable_rank, kum. Log-Gain"]:::teal
    end

    FD --> GC_OUT["GradCheckReport<br/>|a - n| &lt;= atol + rtol * |n|"]:::copper
    ADJ --> GC_OUT
    HES --> GC_OUT
    DIM -->|"Ja"| EXACT --> ISO
    DIM -->|"Nein"| MF --> ISO
```

---

## 2. Herleitung: Zentral 2. Ordnung vs. Richardson 4. Ordnung

Die Taylor-Entwicklung einer glatten Funktion $f(x)$ liefert die symmetrische zentrale Differenz bei Schrittweite $t$:

$$
D_2(t) = \frac{f(x + t) - f(x - t)}{2t} = f'(x) + \frac{f'''(x)}{6} t^2 + \frac{f^{(5)}(x)}{120} t^4 + O(t^6)
$$

Die Auswertung von $D_2$ bei $t = h$ und $t = h/2$ isoliert den $t^2$-Fehler im Verhältnis $4\times$. Die Richardson-Extrapolation hebt den $O(h^2)$-Term algebraisch auf:

$$
D_4(h) = \frac{4\,D_2(h/2) - D_2(h)}{3} = \frac{-f(x + h) + 8\,f(x + h/2) - 8\,f(x - h/2) + f(x - h)}{6h}
$$

Ihr führender Abbruchterm sinkt auf $-\frac{1}{480} f^{(5)}(x) h^4 = O(h^4)$. Da der Gesamtfehler Abbruch- und IEEE-754-`f64`-Rundungsauslöschung ($\varepsilon_{\text{mach}} / h$ mit $\varepsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$) ausbalanciert, erlaubt die höhere Ordnung eine **größere**, numerisch ruhigere Schrittweite $h$:

$$
E_{\text{Central}}(h) \approx C_2 h^2 + \frac{\varepsilon_{\text{mach}}}{h} \;\Rightarrow\; h^* \sim \varepsilon_{\text{mach}}^{1/3} \approx 6 \times 10^{-6}
$$

$$
E_{\text{Richardson}}(h) \approx C_4 h^4 + \frac{\varepsilon_{\text{mach}}}{h} \;\Rightarrow\; h^* \sim \varepsilon_{\text{mach}}^{1/5} \approx 7.4 \times 10^{-4}
$$

:::compare
@col bad `Forward1st` / enges `Central2nd`
- `Forward1st` leidet unter $O(h)$-Abbruchfehler und braucht winziges `h` (`1e-6`), was Auslöschung verstärkt.
- `Central2nd` senkt den Bias auf $O(h^2)$, doch ein `h` nahe `1e-6` verliert ca. 6 Stellen `f64`-Genauigkeit an Subtraktionsrauschen.
- Vollständige koordinatenweise finite Differenzen kosten $O(n)$ Forward-Durchläufe und stocken bei breiten Layern.

@col good `Richardson4th` + matrixfreie Adjungiertheitstests
- Eliminiert den $O(h^2)$-Fehler mit 4 symmetrischen Auswertungen und erreicht $O(h^4)$-Genauigkeit bei sicherem `default_eps = 1e-3`.
- Hält drei zusätzliche Größenordnungen Abstand zur katastrophalen IEEE-754-Auslöschung.
- Gepaart mit `check_adjoint_vjp_jvp` (`16` `PhiloxRng`-Sonden) werden volle Jacobi-Matrizen in $O(1)$ Aufrufen pro Sonde geprüft.
:::

---

## 3. Adjungiertheit, Hesse-Symmetrie und Determinismusprüfungen

Koordinatenweise finite Differenzen liefern eine exakte Basislinie für kleine Testvektoren. Bei hochdimensionalen Layern prüft `GradientChecker` die Dualität linearer Operatoren direkt, ohne die Jacobi-Matrix zu materialisieren.

:::steps
#### 1. Skalare/Vektor-Gradienten mit `Richardson4th` verifizieren
Rufen Sie `GradientChecker::default()` auf; es nutzt `FiniteDiffMethod::Richardson4th`, `eps = 1e-3`, `rtol = 1e-4` und `atol = 1e-5`. Jedes Element besteht, sofern $|a - n| \le \text{atol} + \text{rtol} \cdot |n|$ gilt.

#### 2. JVP/VJP-Adjungiertheit in $O(1)$ pro Sonde prüfen
`check_adjoint_vjp_jvp` zieht deterministische Gauß-Paare $(v_k, u_k)$ aus `PhiloxRng::from_seed(seed, RngDomain::TELEMETRY).fork(ADJOINT_PROBE_TAG)`. Es vergleicht `kahan_dot(&jv, &u)` mit `kahan_dot(&v, &jtu)` über `adjoint_probes` (Standard `16`).

#### 3. Symmetrie 2. Ordnung und HVP-Korrektheit bestätigen
`check_hessian_symmetry` prüft $\langle u_k, H v_k \rangle = \langle v_k, H u_k \rangle$ über `HESSIAN_SYM_PROBE_TAG`. `check_gradgrad` validiert gerichtete Hesse-Vektor-Produkte gegen finite Differenzen.

#### 4. Bitweisen Determinismus und Endlichkeit erzwingen
`check_determinism_and_finiteness` wiederholt die Auswertung `determinism_trials`-mal (Standard `4`), vergleicht rohe `f64::to_bits`-Darstellungen und zählt nicht-endliche sowie subnormale Ausgaben.
:::

---

## 4. `JacobianLens`-Singulärwerte und frühe Instabilitätserkennung

Ein korrekter Gradient kann dennoch das Training verfehlen, wenn die Layer-Jacobi-Matrix Signale mit der Tiefe exponentiell schrumpft oder verstärkt. `JacobianLens` untersucht das Singulärspektrum $\{\sigma_i\}$ jeder Layer-Jacobi-Matrix $J \in \mathbb{R}^{\text{out\_dim} \times \text{in\_dim}}$.

Gilt `in_dim.min(out_dim) <= 32` (`EXACT_AUTO_MIN_DIM_THRESHOLD`), materialisiert es $J$ per `exact_jacobian_from_jvp` (falls `in_dim <= out_dim`) oder `exact_jacobian_from_vjp` und löst die kleinere Gram-Matrix ($J^\top J$ oder $J J^\top$) mit einem reinen Rust-zyklischen Jacobi-Eigenlöser (bis zu `128` Sweeps).

Für breitere Layer schaltet es auf matrixfreie Schätzung um: `PhiloxRng`-Rademacher-Hutchinson-Sonden (`hutchinson_probes = 32`) schätzen $\|J\|_F^2$, während eine zweipassige modifizierte Gram-Schmidt-Subraumiteration (`power_iters = 32`, `top_k = 8`, Oversampling `2`) mit Rayleigh-Ritz die dominanten Singulärwerte extrahiert.

Aus diesen Werten markiert `JacobianLens` drei Fehlermodi bereits vor Trainingsbeginn:

- **Verschwindend (Vanishing)**: $\sigma_{\max} < 10^{-3}$ oder mittlere quadratische Verstärkung $\chi_1 = \|J\|_F^2 / \text{in\_dim} < 10^{-3}$.
- **Explodierend (Exploding)**: $\sigma_{\max} > 10^2$ oder rasch wachsender kumulativer Log-Gain $\sum \ln \sigma_{\max}$.
- **Rangkollaps**: normierter stabiler Rang $(\|J\|_F^2 / \sigma_{\max}^2) / \min(\text{in\_dim}, \text{out\_dim}) < 0.15$.

---

## 5. Referenz für Stencils, Schwellwerte und Symbole

:::details Stencils von `GradientChecker` und Standardwerte von `JacobianLens`
| Komponente / Methode | Formel oder Regel | Standardparameter |
| :--- | :--- | :--- |
| `FiniteDiffMethod::Forward1st` | $(f(x + h e_i) - f(x)) / h$, Fehler $O(h)$ | `default_eps = 1e-6` |
| `FiniteDiffMethod::Central2nd` | $(f(x + h e_i) - f(x - h e_i)) / (2h)$, Fehler $O(h^2)$ | `default_eps = 1e-4` |
| `FiniteDiffMethod::Richardson4th` | $(-f(x+h) + 8f(x+h/2) - 8f(x-h/2) + f(x-h)) / (6h)$, Fehler $O(h^4)$ | `default_eps = 1e-3` (Standard) |
| Elementtoleranz | $\|a - n\| \le \text{atol} + \text{rtol} \cdot \|n\|$ | `atol = 1e-5`, `rtol = 1e-4` |
| `check_adjoint_vjp_jvp` | $\langle J v_k, u_k \rangle = \langle v_k, J^\top u_k \rangle$ (`kahan_dot`) | `adjoint_probes = 16`, `seed = 0x6AAD_C4EC` |
| `check_determinism_and_finiteness` | Exaktes `f64::to_bits`, NaN/Inf, Subnormal-Prüfung | `determinism_trials = 4` |
| `EXACT_AUTO_MIN_DIM_THRESHOLD` | Umschaltung exakte Gram-Jacobi-SVD vs. matrixfrei | `32` (`JACOBI_MAX_SWEEPS = 128`) |
| Matrixfreie Subraumiteration | Hutchinson $\|J\|_F^2$ + 2-Pass-MGS + Rayleigh-Ritz | `power_iters = 32`, `top_k = 8`, `hutchinson_probes = 32` |
| `vanishing_threshold` | `sigma_max < t \|\| chi_1 < t` | `1e-3` |
| `exploding_threshold` | `sigma_max > t` | `1e2` |
| `ill_conditioned_threshold` | Konditionszahl $\kappa = \sigma_{\max} / \sigma_{\min}$ | `1e4` |
| `rank_collapse_ratio` | `stable_rank / min(in_dim, out_dim) < r` | `0.15` |
| Effektiver Shannon-Rang | $\exp(-\sum_i p_i \ln p_i)$, $p_i = \sigma_i^2 / \sum_j \sigma_j^2$ | Immer gemeldet |
:::
