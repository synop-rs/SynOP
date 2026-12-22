# Diagnostics Suite: Gradient Health, Numeric Safety & `JacobianLens`

:::tldr
- **Goal** | Detect real-world training failure modes — gradient explosion/vanishing, `NaN`/`Inf` propagation, Welford spikes, clip saturation, dead neurons, quantization outliers, multi-task conflicts, and autograd bugs — in one unified `#![forbid(unsafe_code)]` diagnostics crate (`synop-inspect`).
- **Pipeline** | `NormChecker` (norms, crest factor, flow ratios, Welford z-score spikes) + `telemetry_reports` (`NaN`/overflow alerts) + Forensics (`GradConflict`, `SNR`, Heavy-Tail/MP, `QuantSensitivityForensics`, CKA) + `GradientChecker` (`Richardson4th` `O(h^4)`, adjoint, Hessian, determinism) + `JacobianLens` (Jacobi SVD / Hutchinson + MGS) -> `DiagnosticsSuite` (JSON/MD/HTML).
- **Guarantee** | Kahan-compensated inner products, deterministic `PhiloxRng` probes, `48B` `HwTelemetrySample` PODs, and full 6-programming-language parity (`Rust`, `Python`, `TypeScript`, `C99/C++20`, `C#/Unity`, `Java 23`).
:::

---

## 1. Failure Modes Caught by `synop-inspect`

| Failure Mode | Detector & Default Thresholds |
| :--- | :--- |
| **`NaN` / `Inf` / Overflow** | `DeviceNumericStatus` 4B latch + `push_non_finite_warning` / `push_overflow_warning` |
| **Gradient Explosion / Vanishing / Spikes** | `NormChecker`: `grad_weight_ratio` (`1.0`/`10.0`), `layer_flow_ratio` (`[1e-2, 1e2]`), Welford `z_score_spike_threshold = 4.0` |
| **Update Instability / Clip Saturation** | `update_weight_ratio` (`[1e-5, 1e-2]`, critical `1e-1`), `global_clip_saturation_rate` |
| **Outliers / Low-Precision Collapse** | `crest_factor` (`15.0`/`50.0`), `dead_fraction_warn = 0.5`, `FP8_E4M3_MAX_FINITE = 448.0`, `ActivationDistributionProbe`, `QuantSensitivityForensics` |
| **Multi-Task Conflict / Low SNR / Drift** | `GradConflictAnalyzer`, `GradScaleAndSnrAnalyzer`, `ParamMatrixSpectralAnalyzer`, Linear CKA / Procrustes |
| **Autograd Bugs / Rank Collapse** | `GradientChecker` (`Richardson4th` `eps=1e-3`, 16 adjoint probes, 4 determinism trials) + `JacobianLens` (`min_dim <= 32` exact Jacobi SVD else Hutchinson + MGS) |

---

## 2. Architecture

```mermaid
flowchart TD
    TRAIN["Training / Eval Step (activations, weights, grads)"]:::copper
    NORM["NormChecker: flow ratio, crest factor, Welford spike"]:::copper
    ALERT["telemetry_reports: NaN/Inf/overflow alerts + 48B POD"]:::slate
    FOR["Forensics: GradConflict, SNR, MP, Quant, CKA"]:::teal
    GC["GradientChecker: Richardson4th O(h^4) + adjoint + determinism"]:::teal
    JL["JacobianLens: Jacobi SVD / Hutchinson + MGS"]:::teal
    SUITE["DiagnosticsSuite: JSON / Markdown / HTML"]:::copper

    TRAIN --> NORM --> ALERT --> SUITE
    TRAIN --> FOR --> SUITE
    TRAIN --> GC --> SUITE
    TRAIN --> JL --> SUITE
    NORM --> SUITE
```
