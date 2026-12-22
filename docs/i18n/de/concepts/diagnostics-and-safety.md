# Umfassende Diagnosewerkzeuge: Gradientenexplosion, LLM-Entropie, DType-/Geräte-/OS-Schutz und `JacobianLens`

:::tldr
- **Gelöstes Problem** | Deep-Learning- und LLM-Läufe scheitern nicht nur an fehlerhaften Ableitungsformeln, sondern auf allen Schichten: **Gradientenexplosion/-verschwinden**, **`NaN`/`Inf` und Überläufe**, **Entropiekollaps und Logit-Ausreißer bei LLMs**, **DType-Konflikte zwischen GPU-Generationen**, **nicht unterstützte Geräte-ISA-Befehle** sowie **fehlende OS-Syscalls oder Bibliotheken**.
- **Integriertes Design** | SynOP bündelt `synop-inspect` (`NormChecker`, `LogitEntropyForensics`, `GradientChecker`, `JacobianLens`, forensische Analysatoren), `synop-dist` (`DTypeCompatibilityResolver`), `synop-hal` (`GpuArchProfile`) und `synop-pal` (OS-Abstraktion und dynamischer `dlopen`-Fallback) zu einem **einheitlichen Fehler- und Kompatibilitätskontrollsystem**.
- **Laufzeit- & Sprachunterstützung** | Durchgehend `#![forbid(unsafe_code)]` in `synop-inspect`, Kahan-kompensiertes Skalarprodukt, deterministische `PhiloxRng`-Probes, `DiagnosticsSuite` (JSON-/Markdown-/HTML-Berichte) sowie gleichwertige Unterstützung in **6 Entwicklersprachen: Rust, Python, TypeScript, C99/C++20, C#/Unity und Java 23**.
:::

---

## 1. Zentrale Begriffe vorab

- **Gradientenexplosion / -verschwinden**: Beim Rückwärtsdurchlauf wachsen die schichtweisen Gradientennormen (`||∇W||₂`) exponentiell an (Divergenz) oder schrumpfen gegen `0`, sodass vordere Schichten nicht mehr lernen. Beide Zustände werden frühzeitig über das Verhältnis benachbarter Schichten (`layer_flow_ratio`) und die akkumulierte Log-Verstärkung ($\sum \ln \sigma_{\max}$) erkannt.
- **Clipping-Sättigung (Clip Saturation)**: Ein gesetztes `clip_grad_norm` begrenzt zwar Explosionen, doch schlägt die Schranke in den meisten Schritten an, verliert der Gradient seine Richtungsinformation (`global_clip_saturation_rate`).
- **Scheitelfaktor (Crest Factor, $L_\infty / \text{RMS}$)**: Verhältnis des maximalen Betrags eines Tensors zu seiner RMS-Größe. Einzelne extreme Ausreißer (Outlier) lassen Mittelwert und Varianz unauffällig erscheinen, bringen aber `FP8` (`448.0`) und `FP16` sofort zum Einsturz.
- **Online-Welford-z-Score-Spike**: Aktualisiert Mittelwert und Varianz mit $O(1)$-Speicher ohne vollständige Historie und meldet in Echtzeit, ob die aktuelle Gradientennorm um mehr als $4\sigma$ aus der gewohnten Verteilung ausschlägt.
- **Finite Differenzen (`Richardson4th`) & Adjungiertheit**: Überprüft die Autodiff-Implementierung selbst auf Fehler mithilfe numerischer Differentiation (`Richardson4th`, Fehler $O(h^4)$) sowie der Dualitätsidentität $\langle Jv, u \rangle = \langle v, J^\top u \rangle$.
- **Singulärwerte, Konditionszahl & stabiler Rang (`JacobianLens`)**: Misst aus den Singulärwerten $\{\sigma_i\}$ der Jacobi-Matrix $J$ die Konditionszahl $\kappa = \sigma_{\max}/\sigma_{\min}$, den mittleren quadratischen Gain $\chi_1 = \|J\|_F^2/\text{in\_dim}$ und den stabilen Rang $\|J\|_F^2/\sigma_{\max}^2$, um Rank-Collapse und anfängliche Divergenz schon vor dem Training aufzudecken.

---

## 2. Wiederkehrende Fehlerachsen in der Praxis und integrierte Kontrolle in SynOP

Die in realen Deep-Learning- und LLM-Systemen auftretenden Fehler lassen sich auf **9 zentrale Achsen** verdichten. SynOP weist jeder Achse eigene Detektoren, Vorab-Wächter und sichere Fallbacks zu, um stille Datenbeschädigungen auf jeder Ebene zu verhindern.

| Wiederkehrende Fehlerachse | Symptom & Risiko | SynOP-Detektor / Kontrollmechanismus & Standardgrenzen |
| :--- | :--- | :--- |
| **`NaN` / `Inf` / Überlauf** | Ein einziges `NaN` verseucht `AdamW`-Momente und sämtliche Gewichte | 4B-Latch `DeviceNumericStatus` + `push_non_finite_warning` / `push_overflow_warning` (`stderr`/Callback) |
| **Gradientenexplosion, -verschwinden & Spikes** | Loss-Divergenz auf `NaN` oder eingefrorene vordere Schichten | `NormChecker`: `grad_weight_ratio` (`warn=1.0`, `critical=10.0`), `layer_flow_ratio` (`[1e-2, 1e2]`), Welford `z_score_spike_threshold=4.0` |
| **Über-/Unter-Updates & Clipping-Sättigung** | LR zu hoch/niedrig, Richtungsverlust durch dauerhaftes Clipping | `update_weight_ratio` (`||ΔW||₂/||W||₂`, gesund `[1e-5, 1e-2]`, kritisch `1e-1`), `global_clip_saturation_rate` |
| **LLM-Entropiekollaps & Logit-Ausreißer** | Wiederholungs-/Überkonfidenzkollaps, uniforme Entartung, `exp(88.7)`-`f32`-Überlauf, Attention-Sink | `analyze_logit_entropy` (`LogitEntropyConfig`: `overflow_logit_threshold=80.0`, `low=0.02`, `high=0.98`, `z_loss_mean`, `perplexity`), `analyze_attention_weights`, `analyze_moe_routing` |
| **Ausreißer (Outlier) & Niedrigpräzisions-Kollaps** | Clipping an `FP8 E4M3` (`448.0`), `BF16`-Unterlauf, tote Neuronen | `crest_factor` (`warn=15.0`, `critical=50.0`), `dead_fraction_warn=0.5`, `ActivationDistributionProbe`, `QuantSensitivityForensics` |
| **Multi-Task-Konflikte, niedriges SNR & Overfitting** | Sich aufhebende Task-Gradienten, zu starkes Microbatch-Rauschen | `GradConflictAnalyzer`, `GradScaleAndSnrAnalyzer`, `ParamMatrixSpectralAnalyzer` (Heavy-Tail / MP), Linear CKA / Procrustes |
| **Backward-Bugs & Rank-Collapse** | Transpositionsfehler, fehlende Masken, Skalierungsfehler, Dimensionsverlust | `GradientChecker` (`Richardson4th` $O(h^4)$, `check_adjoint_vjp_jvp`, `check_hessian_symmetry`, `f64::to_bits`-Determinismus) + `JacobianLens` |
| **DType-Fehler & heterogene Cluster-Konflikte** | `BF16`-Absturz auf Volta, NVFP4-Fehler bei `CUDA < 12.8`, FP8-Fehler bei `NCCL < 2.24` | `DTypeCompatibilityResolver` (`RuntimeSystemProfile`, `AutoFallback`/`StrictError`, Wire-Promotion auf `BF16`, `recommend_grad_scaler`) — Details: [Hardware-, CUDA- und NCCL-DType-Kompatibilitätswächter](hardware-dtype-compatibility-guard.html) |
| **Nicht unterstützte Geräte-/OS-Befehle & Bibliotheken** | Hopper-`wgmma` auf SM100/SM120, AVX2-JIT auf Nicht-x86, fehlendes `libnccl.so.2`, Nicht-Unix-`mmap` | `GpuArchProfile::supports_flash_attention_version()`, `synop-pal` `DynamicLib`/`LibrarySearchPolicy`, Datei-Lese-Fallback unter Nicht-Unix, sicherer Interpreter-Fallback auf Nicht-x86 — Details: [OS-PAL und dynamisches `dlopen`](os-pal-and-dynamic-dlopen.html) |

> **Zentrale Verknüpfung**:
> - **LLM-Entropie- und Logit-Überwachung (`ext.rs`)**: `analyze_logit_entropy()` berechnet per stabilisiertem Log-Sum-Exp positionsweise die Shannon-Entropie (`normalized_entropy = H / ln(V)`), Perplexity, Top-1/Top-2-Marge, `z_loss_mean` sowie `overflow_risk_positions` (`|logit| > 80.0`) und erkennt **Überkonfidenzkollaps (`<= 0.02`), Zufallsentartung (`>= 0.98`) und Softmax-Überläufe** frühzeitig.
> - **Vorabblockade bei fehlender Geräte-/OS-Unterstützung**: Vor der Ausführung filtert `GpuArchProfile` nicht unterstützte ISAs je SM-Generation (`wgmma` vs. `tcgen05`/TMEM vs. `sm_120`-Block-Scale) heraus; `synop-pal` und `synop-graph` (`x86_jit.rs`) weichen auf sichere Fallbacks aus, bevor fehlende `mmap`-, `dlopen`- oder `AVX2+FMA`-Befehle aufgerufen werden.

---

## 3. Kernarchitektur

:::cards
- **Echtzeit-Überwachung (`norm_checker.rs`, `telemetry_reports.rs`)** | `NormChecker` verfolgt schichtweise `L2`, `L_inf`, `RMS`, Scheitelfaktor, Anteil toter Elemente, Schichtflussverhältnis, Clipping-Sättigung und Welford-Spikes und meldet `NaN`/Überlauf sofort
- **Gewichts-, Gradienten- & Quantisierungsforensik (`param_grad.rs`, `ext.rs`)** | `GradConflictAnalyzer` (Task-Konflikte), `GradScaleAndSnrAnalyzer` (SNR), `ParamMatrixSpectralAnalyzer` (MP/Heavy-Tail), `QuantSensitivityForensics`, `RepresentationSimilarityProbe` (Linear CKA/Procrustes)
- **Autodiff-Integritätsprüfung (`grad_checker.rs`)** | Finite Differenzen via `Richardson4th` ($O(h^4)$), matrixfreie JVP/VJP-Adjungiertheitsprüfung auf Basis von Kahan-Skalarprodukten (`16` Paare), Hessian-Symmetrie und Bit-Determinismus (`4` Läufe)
- **Jacobi-Spektrum & Gesamtbericht (`jacobian_lens.rs`, `diagnostics.rs`)** | Bei `min(in, out) <= 32` exakte zyklische Jacobi-SVD, darüber automatischer Wechsel auf Hutchinson + 2-Pass-MGS-Subraumiteration; `DiagnosticsSuite` exportiert JSON-/Markdown-/HTML-Snapshots
:::

```mermaid
flowchart TD
    TRAIN["Trainings- / Inferenzanforderung (Modell, DType, Zielgerät, OS)"]:::copper
    GATE["Vorab-Wächter: GpuArchProfile + DTypeCompatibilityResolver + synop-pal"]:::slate
    NORM["NormChecker: Explosion/Verschwinden, Scheitelfaktor, tote Elemente, Welford-Spikes"]:::copper
    LLM["LLM-Entropie & Routing: analyze_logit_entropy, attention_weights, moe_routing"]:::copper
    ALERT["telemetry_reports: NaN/Inf/Überlauf-Warnungen & 48B-Telemetrie"]:::slate
    FOR["Forensik: GradConflict, SNR, Heavy-Tail, Quant-Sensitivität, CKA"]:::teal
    GC["GradientChecker: Richardson4th O(h^4), Adjungiertheit, Hessian, Determinismus"]:::teal
    JL["JacobianLens: Jacobi-SVD oder Hutchinson+MGS (chi_1, stable_rank)"]:::teal
    SUITE["DiagnosticsSuite: SeverityLevel-Bewertung & JSON/MD/HTML-Bericht"]:::copper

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

## 4. Unterschied zu herkömmlichen Ansätzen

:::compare
- **Reine Loss-Kurve / manuelles `print(grad.norm())`** | Probleme fallen erst auf, wenn der Loss auf `NaN` springt. Es bleibt unklar, in welcher Schicht der Scheitelfaktor `50` überschritten hat, ob `FP8` (`448.0`) berührt wurde, ob Multi-Task-Gradienten konfligieren oder ob eine Autodiff-Transposition fehlerhaft ist.
- **Umfassende SynOP-Diagnose (`synop-inspect`)** | Führt Echtzeitüberwachung (`NormChecker` + `NaN`/Überlauf-Warnungen), statistische & Quantisierungsforensik (`param_grad.rs` + `ext.rs`), `O(h^4)`-Autodiff-Verifikation (`GradientChecker`) und Spektraldiagnose (`JacobianLens`) in einem einzigen `DiagnosticsSuite`-Bericht zusammen.
:::

---

## 5. Ausführungsablauf und Zuordnung auf 6 Entwicklersprachen

:::steps
1. **Korrektheitsprüfung direkt nach Entwicklung oder Portierung (`GradientChecker`)**: Neue Kernel und Layer durchlaufen zuerst `Richardson4th` (`eps = 1e-3`, `rtol = 1e-4`, `atol = 1e-5`), `check_adjoint_vjp_jvp` (`16` Probe-Paare) und `check_determinism_and_finiteness` (`4` Läufe).
2. **Initialisierungsprüfung vor Trainingsbeginn (`JacobianLens`)**: `analyze_dynamical_isometry()` prüft schichtweise $\sigma_{\max}$, $\kappa$, $\chi_1$ und stabilen Rang, um Verschwinden (`worst_vanishing_layer`), Explosion (`worst_exploding_layer`) und Rank-Collapse (`worst_rank_collapse_layer`) vorab zu erkennen.
3. **Echtzeitüberwachung je Trainingsschritt (`NormChecker` + Warnungen)**: `observe_step()` überwacht `grad_weight_ratio`, `update_weight_ratio`, `crest_factor`, `layer_flow_ratio`, `global_clip_saturation_rate` und Online-Welford-z-Score-Spikes und protokolliert `NaN`/Überläufe unmittelbar per Callback und `stderr`.
4. **Tiefenforensik und Berichtsexport (`ext.rs` + `DiagnosticsSuite`)**: Vor der Quantisierung identifizieren `ActivationDistributionProbe` und `QuantSensitivityForensics` Ausreißer-Kanäle; sämtliche Ergebnisse lassen sich über `to_json()`, `to_markdown()` oder `to_html()` exportieren.
5. **Gleichwertiger Aufruf aus 6 Entwicklersprachen**: `NormChecker`, `GradientChecker`, `JacobianLens` und `DiagnosticsSuite` sind über die C99-ABI (`synop_c_inspect.h`) in **Rust, Python (`synop.inspect`), TypeScript (`synop-node`), C99/C++20 (`synop/inspect.hpp`), C#/Unity (`SynOP.Inspect`) und Java 23 (`rs.synop.inspect`)** identisch nutzbar.
:::

---

## 6. Aktuelle Einschränkungen und Hinweise

- **Finite Differenzen an nicht-glatten Punkten**: Nahe Knickstellen ($x = 0$) von `ReLU`, `abs` oder `max` kann der 4-Punkt-Stencil von `Richardson4th` über unterschiedliche Steigungsbereiche greifen und größere numerische Fehler erzeugen.
- **Finite Differenzen in niedriger Präzision (`FP16`/`BF16`)**: Bei großem Maschinen-Epsilon dominieren Auslöschungsfehler; präzise Gradientenprüfungen laufen daher grundsätzlich auf dem `f64`-Akkumulationspfad (Standard in `synop-inspect`).
- **Varianz bei matrixfreier Spektralschätzung**: Das bei `min(in, out) > 32` eingesetzte Verfahren aus Hutchinson + 2-Pass-MGS ist stochastisch. Für die genaue Verfolgung enger Singulärwert-Spikes sollten `hutchinson_probes` und `power_iters` erhöht werden.

---

:::details Implementierungsspezifikation (`NormChecker`-Standardgrenzen, `Richardson4th`-Herleitung & `JacobianLens`-Parameter)

**1. Zentrale 2. Ordnung vs. `Richardson4th`-Extrapolation** (Kombination aus $t = h$ und $t = h/2$ eliminiert den $O(h^2)$-Term):

$$
D_4(h) = \frac{4\,D_2(h/2) - D_2(h)}{3} = \frac{-f(x + h) + 8\,f(x + h/2) - 8\,f(x - h/2) + f(x - h)}{6h}
$$

Während die optimale Schrittweite von `Central2nd` bei $h^* \sim \varepsilon_{\text{mach}}^{1/3} \approx 6 \times 10^{-6}$ liegt, nutzt `Richardson4th` $h^* \sim \varepsilon_{\text{mach}}^{1/5} \approx 7.4 \times 10^{-4}$ und arbeitet damit mit einem sicheren `eps = 1e-3` weit entfernt von kritischer IEEE-754-Auslöschung.

**2. Wichtige Standardgrenzen und Konstanten (`norm_checker.rs` / `grad_checker.rs` / `jacobian_lens.rs`)**

| Komponente / Grenzwert | Bedeutung | Standardwert |
| :--- | :--- | :--- |
| `update_weight_ratio` (`min`/`max`/`critical`) | Parameter-Update-Verhältnis `\|\|ΔW\|\|₂ / \|\|W\|\|₂` | `1e-5` / `1e-2` / `1e-1` |
| `grad_weight_ratio` (`warn`/`critical`) | Gradienten-Gewichts-Verhältnis `\|\|∇W\|\|₂ / \|\|W\|\|₂` | `1.0` / `10.0` |
| `crest_factor` (`warn`/`critical`) | Ausreißer-Scheitelfaktor `L_inf / RMS` | `15.0` / `50.0` |
| `layer_flow_ratio` (`min`/`max`) | Ausbreitungsverhältnis der Gradientennorm zwischen Nachbarschichten | `1e-2` / `1e2` |
| `dead_fraction_warn` | Warnschwelle für Anteil exakt `0`-wertiger toter Elemente | `0.5` |
| `z_score_spike_threshold` | Online-Welford-Alarm für Gradientenspikes | `4.0` |
| `FP8_E4M3_MAX_FINITE` / `BF16_MIN_NORMAL` | Referenz für Dynamikbereichsreserve | `448.0` / `2^-126` |
| `LogitEntropyConfig` (`overflow` / `low` / `high`) | LLM-Logit-Ausreißer sowie Kollaps/Entartung der Shannon-Entropie | `80.0` / `0.02` / `0.98` |
| `FiniteDiffMethod::Richardson4th` | Standard-4-Punkt-Stencil für finite Differenzen | `eps = 1e-3`, `atol = 1e-5`, `rtol = 1e-4` |
| `check_adjoint_vjp_jvp` | Adjungiertheits-Probes per Kahan-Skalarprodukt | `adjoint_probes = 16`, `determinism_trials = 4` |
| `EXACT_AUTO_MIN_DIM_THRESHOLD` | Umschaltung zwischen exakter Jacobi-SVD und matrixfreiem Verfahren | `32` (`JACOBI_MAX_SWEEPS = 128`) |
| `vanishing` / `exploding` / `ill_conditioned` / `rank_collapse` | Alarmschwellen für `JacobianLens` | `1e-3` / `1e2` / `1e4` / `0.15` |
| `HwTelemetrySample` | POD für monotones Timing & VRAM-Wasserzeichen | `48B` (`align 8`, synchronisationsfreier Ringpuffer) |
:::
