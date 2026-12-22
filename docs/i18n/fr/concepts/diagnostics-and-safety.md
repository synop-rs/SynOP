# Suite de diagnostic : santé des gradients, sécurité numérique & `JacobianLens`

:::tldr
- **Objectif** | Détecter en un seul crate `#![forbid(unsafe_code)]` (`synop-inspect`) les pannes réelles d'entraînement : explosion/évanescence des gradients, `NaN`/`Inf`, pics de Welford, saturation du clipping, neurones morts, valeurs aberrantes FP8/BF16 et bugs d'autograd.
- **Pipeline** | `NormChecker` + `telemetry_reports` + Forensics (`GradConflict`, `SNR`, `QuantSensitivityForensics`, CKA) + `GradientChecker` (`Richardson4th` `O(h^4)`) + `JacobianLens` -> `DiagnosticsSuite` (JSON/MD/HTML).
- **Garantie** | Produits scalaires compensés de Kahan, sondes `PhiloxRng` déterministes et parité sur 6 langages de programmation.
:::

---

## Architecture

```mermaid
flowchart TD
    TRAIN["Étape d'entraînement / évaluation"]:::copper
    NORM["NormChecker: flux, crest factor, pics Welford"]:::copper
    ALERT["telemetry_reports: alertes NaN/Inf/overflow"]:::slate
    FOR["Forensics: GradConflict, SNR, MP, Quant, CKA"]:::teal
    GC["GradientChecker: Richardson4th O(h^4) + adjoint"]:::teal
    JL["JacobianLens: SVD Jacobi / Hutchinson + MGS"]:::teal
    SUITE["DiagnosticsSuite: JSON / Markdown / HTML"]:::copper

    TRAIN --> NORM --> ALERT --> SUITE
    TRAIN --> FOR --> SUITE
    TRAIN --> GC --> SUITE
    TRAIN --> JL --> SUITE
    NORM --> SUITE
```
