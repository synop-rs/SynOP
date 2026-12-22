# Diagnose-Suite: Gradientengesundheit, numerische Sicherheit & `JacobianLens`

:::tldr
- **Ziel** | Reale Trainingsfehler in einem einzigen `#![forbid(unsafe_code)]`-Crate (`synop-inspect`) erkennen: Gradientenexplosion/-schwund, `NaN`/`Inf`, Welford-Spitzen, Clip-Sättigung, tote Neuronen, FP8/BF16-Ausreißer und Autodiff-Fehler.
- **Pipeline** | `NormChecker` + `telemetry_reports` + Forensik (`GradConflict`, `SNR`, `QuantSensitivityForensics`, CKA) + `GradientChecker` (`Richardson4th` `O(h^4)`) + `JacobianLens` -> `DiagnosticsSuite` (JSON/MD/HTML).
- **Garantie** | Kahan-kompensierte Skalarprodukte, deterministische `PhiloxRng`-Sonden und volle Parität über 6 Programmiersprachen.
:::

---

## Architektur

```mermaid
flowchart TD
    TRAIN["Trainings- / Auswertungsschritt"]:::copper
    NORM["NormChecker: Flussverhältnis, Crest-Faktor, Welford-Spitzen"]:::copper
    ALERT["telemetry_reports: NaN/Inf/Overflow-Warnungen"]:::slate
    FOR["Forensik: GradConflict, SNR, MP, Quant, CKA"]:::teal
    GC["GradientChecker: Richardson4th O(h^4) + Adjungiertheit"]:::teal
    JL["JacobianLens: Jacobi-SVD / Hutchinson + MGS"]:::teal
    SUITE["DiagnosticsSuite: JSON / Markdown / HTML"]:::copper

    TRAIN --> NORM --> ALERT --> SUITE
    TRAIN --> FOR --> SUITE
    TRAIN --> GC --> SUITE
    TRAIN --> JL --> SUITE
    NORM --> SUITE
```
