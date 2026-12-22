# Suite de diagnóstico: salud de gradientes, seguridad numérica y `JacobianLens`

:::tldr
- **Objetivo** | Detectar fallos reales de entrenamiento en un único crate `#![forbid(unsafe_code)]` (`synop-inspect`): explosión/desvanecimiento de gradientes, `NaN`/`Inf`, picos de Welford, saturación de recorte, neuronas muertas, valores atípicos FP8/BF16 y errores de autograd.
- **Flujo** | `NormChecker` + `telemetry_reports` + Forense (`GradConflict`, `SNR`, `QuantSensitivityForensics`, CKA) + `GradientChecker` (`Richardson4th` `O(h^4)`) + `JacobianLens` -> `DiagnosticsSuite` (JSON/MD/HTML).
- **Garantía** | Productos escalares compensados de Kahan, sondas `PhiloxRng` deterministas y paridad completa en 6 lenguajes de programación.
:::

---

## Arquitectura

```mermaid
flowchart TD
    TRAIN["Paso de entrenamiento / evaluación"]:::copper
    NORM["NormChecker: flujo, crest factor, picos Welford"]:::copper
    ALERT["telemetry_reports: alertas NaN/Inf/overflow"]:::slate
    FOR["Forense: GradConflict, SNR, MP, Quant, CKA"]:::teal
    GC["GradientChecker: Richardson4th O(h^4) + adjunto"]:::teal
    JL["JacobianLens: SVD Jacobi / Hutchinson + MGS"]:::teal
    SUITE["DiagnosticsSuite: JSON / Markdown / HTML"]:::copper

    TRAIN --> NORM --> ALERT --> SUITE
    TRAIN --> FOR --> SUITE
    TRAIN --> GC --> SUITE
    TRAIN --> JL --> SUITE
    NORM --> SUITE
```
