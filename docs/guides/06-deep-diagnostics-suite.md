# 06 — Deep Diagnostics Suite (`synop-inspect`)

Silent numerical bugs — wrong custom backward rules, exploding/vanishing layer Jacobians, gradient spikes, FP8 overflow, or non-deterministic kernels — waste days of compute.

**SynOP Deep Diagnostics Suite** (`crates/synop-inspect`, `#![forbid(unsafe_code)]`, **0 external crates**) gives engineers mathematically rigorous, real-time introspection across **all 6 languages** (Rust, Python, TypeScript, C99/C++20, C#/Unity, Java 23 / KMP).

---

## 1. Architecture Overview

```mermaid
flowchart TD
    M["Model / Custom Op / Training Step"] --> JL["JacobianLens<br/>Exact Jacobi SVD &amp; Matrix-Free<br/>Hutchinson / Rayleigh-Ritz"]
    M --> GC["GradientChecker<br/>Forward 1st / Central 2nd /<br/>Richardson 4th / O(1) Adjoint /<br/>Hessian Symmetry / Determinism"]
    M --> NC["NormChecker<br/>L1/L2/Linf/RMS/Spectral/StableRank<br/>FP8 &amp; BF16 Headroom<br/>Update-to-Weight &amp; Welford Spikes"]

    JL & GC & NC --> DS["DiagnosticsSuite"]
    DS --> JSON["RFC 8259 JSON"]
    DS --> MD["Markdown Report"]
    DS --> HTML["Self-Contained Interactive SVG HTML<br/>(+ Jupyter _repr_html_())"]
    DS --> CB["DiagnosticsCallback<br/>(Framework Trainer Hook)"]
```

---

## 2. `JacobianLens` — Spectral & Dynamical Isometry Analysis

Analyzes local linear sensitivity $J = \frac{\partial f(x)}{\partial x}$ to diagnose vanishing/exploding signal propagation and ill-conditioning:

- **Exact Jacobi SVD**: Materializes the full Jacobian via JVP/finite-difference probing for small/medium layers and computes exact singular values $\sigma_1 \ge \dots \ge \sigma_r$, condition number $\kappa = \sigma_1 / \sigma_r$, Frobenius norm, effective rank, and stable rank $\|J\|_F^2 / \|J\|_2^2$.
- **Matrix-Free Large-Scale Spectral Analysis**: For high-dimensional layers where materializing $J$ is infeasible:
  - **Hutchinson Trace Estimator** (Rademacher/Gaussian probes) for $\|J\|_F^2 = \mathrm{tr}(J^\top J)$
  - **Rayleigh-Ritz / Power Iteration** via JVP & VJP closures for top singular values $\sigma_{\max}$
- **Multi-Layer Dynamical Isometry Profile**: Tracks singular value spread across depth to verify whether signal variance stays near $1.0$ through deep residual/attention stacks.
- **Directional Sensitivity Map**: Identifies which input coordinates exert maximal output sensitivity.

---

## 3. `GradientChecker` — 4-Mode Numerical & Adjoint Verification

Verifies analytical backward passes (`autograd` or custom kernels) with mathematical precision:

| Mode | Formula / Method | Truncation Error | Best For |
| :--- | :--- | :--- | :--- |
| **`Forward1st`** | $\frac{f(x + h e_i) - f(x)}{h}$ | $O(h)$ | Ultra-fast sanity smoke checks |
| **`Central2nd`** | $\frac{f(x + h e_i) - f(x - h e_i)}{2h}$ | $O(h^2)$ | Standard production `gradcheck` |
| **`Richardson4th`** | $\frac{4 D_c(h/2) - D_c(h)}{3}$ | **$O(h^4)$** | High-precision verification of sensitive kernels (Softmax, RMSNorm, RoPE, SDEs) |
| **`O(1)` VJP–JVP Adjoint Test** | $\langle \mathrm{JVP}(v), u \rangle \stackrel{?}{=} \langle v, \mathrm{VJP}(u) \rangle$ | Machine $\epsilon$ | **Arbitrarily large tensors** (1M+ parameters) in $O(1)$ forward/backward calls! |

Additional built-in checks:
- **Hessian Symmetry & `gradgradcheck` (HVP)**: Verifies $v^\top H w = w^\top H v$ and second-order finite differences.
- **Bitwise Determinism Check**: Runs repeated evaluations to detect hidden race conditions or non-deterministic atomic reductions.

---

## 4. `NormChecker` — Multi-Norm, Precision Headroom & Spike Detection

Tracks tensor, weight, gradient, and optimizer-update health with zero external dependencies:

- **Multi-Norm Metrics**: $L_1$, $L_2$, $L_\infty$, RMS, non-finite count (`NaN`/`Inf`), zero fraction, **2D Spectral Norm $\sigma_{\max}$** & **Stable Rank**.
- **Low-Precision Headroom**:
  - `FP8 E4M3` max-finite saturation ratio (`FP8_E4M3_MAX_FINITE = 448.0`)
  - `BF16` subnormal / underflow risk (`BF16_MIN_NORMAL`)
- **Optimization Ratios & Flow**:
  - **Gradient-to-Weight Ratio** ($\|\nabla W\|_2 / \|W\|_2$)
  - **Update-to-Weight Ratio** ($\|\Delta W\|_2 / \|W\|_2$, healthy zone typically $10^{-4} \sim 10^{-2}$)
  - **Adjacent-Layer Flow Ratio** ($\|a_{\ell+1}\|_2 / \|a_\ell\|_2$)
- **Online Welford Spike Alerts**: Tracks running mean/variance of step norms with 4th-order `OnlineWelfordState` and emits `Warn` / `Critical` findings on sudden z-score spikes.

---

## 5. `DiagnosticsSuite` & `DiagnosticsCallback`

Aggregates `JacobianLens`, `GradientChecker`, and `NormChecker` snapshots across training steps and exports:

- **RFC 8259 JSON** (`to_json()`) for automated CI gates and telemetry ingestion
- **Markdown** (`to_markdown()`) for experiment logs and PR summaries
- **Self-Contained Interactive SVG HTML** (`to_html()`) — zero external JS/CDN dependencies, renders inline in Jupyter via `_repr_html_()`
- **`DiagnosticsCallback`**: Pluggable `synop-framework` trainer callback for automatic step-level monitoring during SFT/RL/pretraining runs.

---

## 6. Python Quickstart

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
