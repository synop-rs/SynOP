# Comprehensive Diagnostics: Gradient Explosion, LLM Entropy, DType/Device/OS Guards, and `JacobianLens`

:::tldr
- **Problem Solved** | Deep learning and LLM runs fail not only from wrong backward formulas, but across every layer of the stack: **exploding/vanishing gradients**, **`NaN`/`Inf` and overflow**, **LLM output entropy collapse and logit blow-up**, **GPU-generation DType mismatches**, **unsupported device ISA instructions**, and **missing OS syscalls or shared libraries**.
- **Unified Design** | SynOP brings together `synop-inspect` (`NormChecker`, `LogitEntropyForensics`, `GradientChecker`, `JacobianLens`, forensic analyzers), `synop-dist` (`DTypeCompatibilityResolver`), `synop-hal` (`GpuArchProfile`), and `synop-pal` (OS abstraction and dynamic `dlopen` fallbacks) into one **integrated fault and compatibility control stack**.
- **Runtime & Language Support** | `#![forbid(unsafe_code)]` across `synop-inspect`, Kahan-compensated dot products, deterministic `PhiloxRng` probes, `DiagnosticsSuite` (JSON/Markdown/HTML reports), and equal support across **Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23**.
:::

---

## 1. Key Terms to Know First

- **Gradient Exploding / Vanishing**: During backprop, per-layer gradient norms (`||∇W||₂`) either grow exponentially until weights diverge, or decay toward `0` so early layers stop learning. Early warning signals are adjacent-layer flow ratio (`layer_flow_ratio`) and cumulative log gain ($\sum \ln \sigma_{\max}$).
- **Clip Saturation**: When `clip_grad_norm` clamps gradients on almost every step to prevent explosion, directional information is flattened (`global_clip_saturation_rate`).
- **Crest Factor ($L_\infty / \text{RMS}$)**: The ratio of a tensor's maximum absolute magnitude to its RMS magnitude. Even when mean and variance look healthy, a few massive channel outliers break `FP8` (`448.0`) and `FP16` quantization immediately.
- **Online Welford z-score Spike**: Updates running mean and variance in $O(1)$ memory without buffering full step histories, flagging real-time gradient-norm spikes exceeding $4\sigma$ above baseline.
- **Finite Differences (`Richardson4th`) & Adjointness**: Verifies autodiff implementations directly against numerical derivatives obtained with small step $h$ (`Richardson4th`: $O(h^4)$ error) and the duality identity $\langle Jv, u \rangle = \langle v, J^\top u \rangle$.
- **Singular Values, Condition Number, and Stable Rank (`JacobianLens`)**: Measures the Jacobian $J$'s singular values $\{\sigma_i\}$ to report condition number $\kappa = \sigma_{\max}/\sigma_{\min}$, mean squared gain $\chi_1 = \|J\|_F^2/\text{in\_dim}$, and stable rank $\|J\|_F^2/\sigma_{\max}^2$, catching rank collapse and initialization blow-up before training begins.

---

## 2. Recurring Failure Axes and SynOP's Integrated Controls

Real-world deep learning and LLM failures converge on **nine recurring axes**. SynOP places dedicated detectors, pre-flight guards, and safe fallbacks along each axis to stop silent corruption at every layer.

| Recurring Failure Axis | Symptom & Risk | SynOP Detector / Guard & Default Thresholds |
| :--- | :--- | :--- |
| **`NaN` / `Inf` / Overflow** | A single step's `NaN` poisons `AdamW` momentum and every weight | 4B `DeviceNumericStatus` latch + `push_non_finite_warning` / `push_overflow_warning` (`stderr`/callback) |
| **Exploding / Vanishing / Spiking Gradients** | Loss diverges to `NaN` or early layers stall | `NormChecker`: `grad_weight_ratio` (`warn=1.0`, `critical=10.0`), `layer_flow_ratio` (`[1e-2, 1e2]`), Welford `z_score_spike_threshold=4.0` |
| **Over-/Under-Update & Clip Saturation** | LR too high or low; clipping constantly flattens gradient direction | `update_weight_ratio` (`||ΔW||₂/||W||₂`, healthy `[1e-5, 1e-2]`, critical `1e-1`), `global_clip_saturation_rate` |
| **LLM Entropy Collapse & Logit Blow-Up** | Repetitive/overconfident collapse, uniform degeneration, `exp(88.7)` `f32` overflow, attention sinks | `analyze_logit_entropy` (`LogitEntropyConfig`: `overflow_logit_threshold=80.0`, `low=0.02`, `high=0.98`, `z_loss_mean`, `perplexity`), `analyze_attention_weights`, `analyze_moe_routing` |
| **Outliers & Low-Precision Collapse** | `FP8 E4M3` (`448.0`) clipping, `BF16` underflow, dead neurons | `crest_factor` (`warn=15.0`, `critical=50.0`), `dead_fraction_warn=0.5`, `ActivationDistributionProbe`, `QuantSensitivityForensics` |
| **Multi-Task Conflict, Low SNR & Overfitting** | Conflicting task gradients cancel out; noisy microbatches | `GradConflictAnalyzer`, `GradScaleAndSnrAnalyzer`, `ParamMatrixSpectralAnalyzer` (Heavy-Tail / MP), Linear CKA / Procrustes |
| **Autodiff Bugs & Rank Collapse** | Transpose mistakes, missing masks, scale bugs, collapsed representation | `GradientChecker` (`Richardson4th` $O(h^4)$, `check_adjoint_vjp_jvp`, `check_hessian_symmetry`, `f64::to_bits` determinism) + `JacobianLens` |
| **DType Errors & Heterogeneous Cluster Conflicts** | Volta `BF16` failure, `CUDA < 12.8` NVFP4 failure, `NCCL < 2.24` FP8 error | `DTypeCompatibilityResolver` (`RuntimeSystemProfile`, `AutoFallback`/`StrictError`, wire `BF16` promotion, `recommend_grad_scaler`) — details: [Hardware, CUDA, and NCCL DType Compatibility Guard](hardware-dtype-compatibility-guard.html) |
| **Unsupported Device / OS Instructions & Libraries** | Running Hopper `wgmma` on SM100/SM120, non-x86 AVX2 JIT, missing `libnccl.so.2`, non-Unix `mmap` | `GpuArchProfile::supports_flash_attention_version()`, `synop-pal` `DynamicLib`/`LibrarySearchPolicy`, non-Unix file-read fallback, non-x86 safe interpreter fallback — details: [OS PAL and Dynamic `dlopen`](os-pal-and-dynamic-dlopen.html) |

> **Key Connections**:
> - **LLM entropy and logit monitoring (`ext.rs`)**: `analyze_logit_entropy()` uses stabilized log-sum-exp to compute per-position Shannon entropy (`normalized_entropy = H / ln(V)`), perplexity, Top-1/Top-2 margin, `z_loss_mean`, and `overflow_risk_positions` (`|logit| > 80.0`)—catching **overconfident collapse (`<= 0.02`), uniform degeneration (`>= 0.98`), and softmax overflow** early.
> - **Pre-flight blocking of unsupported devices/OS features**: Before launch, `GpuArchProfile` filters SM-incompatible ISAs (`wgmma` vs `tcgen05`/TMEM vs `sm_120` block-scaled), while `synop-pal` and `synop-graph` (`x86_jit.rs`) redirect unsupported `mmap`, `dlopen`, and `AVX2+FMA` paths to safe fallbacks before invoking them.

---

## 3. Core Architecture

:::cards
- **Real-Time Health Monitoring (`norm_checker.rs`, `telemetry_reports.rs`)** | `NormChecker` tracks per-layer `L2`/`L_inf`/`RMS`, crest factor, dead fraction, adjacent-layer flow ratio, clip saturation rate, and Welford spikes, emitting `NaN`/`Overflow` warnings immediately
- **Weight, Gradient & Quantization Forensics (`param_grad.rs`, `ext.rs`)** | Includes `GradConflictAnalyzer` (cross-task conflict), `GradScaleAndSnrAnalyzer` (SNR), `ParamMatrixSpectralAnalyzer` (MP/Heavy-Tail), `QuantSensitivityForensics`, and `RepresentationSimilarityProbe` (Linear CKA/Procrustes)
- **Autodiff Integrity Checking (`grad_checker.rs`)** | `Richardson4th` ($O(h^4)$ finite differences), Kahan-dot matrix-free JVP/VJP adjointness (`16` probes), Hessian symmetry checks, and bitwise determinism (`4` trials)
- **Jacobian Spectrum & Unified Reports (`jacobian_lens.rs`, `diagnostics.rs`)** | Uses exact cyclic Jacobi SVD when `min(in, out) <= 32`, auto-switching to Hutchinson + 2-pass MGS subspace iteration above that threshold; `DiagnosticsSuite` exports JSON/Markdown/HTML snapshots
:::

```mermaid
flowchart TD
    TRAIN["Training / inference request (model, DType, device, OS)"]:::copper
    GATE["Pre-flight guards: GpuArchProfile + DTypeCompatibilityResolver + synop-pal"]:::slate
    NORM["NormChecker: explode/vanish, crest factor, dead fraction, Welford spikes"]:::copper
    LLM["LLM entropy & routing: analyze_logit_entropy, attention_weights, moe_routing"]:::copper
    ALERT["telemetry_reports: NaN/Inf/overflow warnings & 48B telemetry"]:::slate
    FOR["Forensics: GradConflict, SNR, Heavy-Tail, quant sensitivity, CKA"]:::teal
    GC["GradientChecker: Richardson4th O(h^4), adjoint, Hessian, determinism"]:::teal
    JL["JacobianLens: Jacobi SVD or Hutchinson+MGS (chi_1, stable_rank)"]:::teal
    SUITE["DiagnosticsSuite: SeverityLevel verdict & JSON/MD/HTML reports"]:::copper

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

## 4. Comparison with Conventional Approaches

:::compare
- **Loss Curves & Manual `print(grad.norm())`** | Problems surface only after the loss explodes to `NaN`, without isolating which layer crossed crest factor `50`, hit the `FP8` ceiling (`448.0`), suffered multi-task gradient conflict, or had a transposed autograd rule.
- **SynOP `synop-inspect` Integrated Suite** | Unifies real-time runtime monitoring (`NormChecker` + `NaN`/overflow alerts), statistical and quantization forensics (`param_grad.rs` + `ext.rs`), `O(h^4)` autodiff verification (`GradientChecker`), and spectral analysis (`JacobianLens`) inside one `DiagnosticsSuite` report.
:::

---

## 5. Execution Flow and 6-Language Mapping

:::steps
1. **Verify correctness right after writing or porting ops (`GradientChecker`)**: For any new kernel or layer, pass `Richardson4th` (`eps = 1e-3`, `rtol = 1e-4`, `atol = 1e-5`), `check_adjoint_vjp_jvp` (`16` probe pairs), and `check_determinism_and_finiteness` (`4` trials) first.
2. **Audit initialization health before training (`JacobianLens`)**: Run `analyze_dynamical_isometry()` to inspect per-layer $\sigma_{\max}$, $\kappa$, $\chi_1$, and stable rank—catching `worst_vanishing_layer`, `worst_exploding_layer`, and `worst_rank_collapse_layer` up front.
3. **Monitor every step in real time (`NormChecker` + alerts)**: Call `observe_step()` to watch `grad_weight_ratio`, `update_weight_ratio`, `crest_factor`, `layer_flow_ratio`, `global_clip_saturation_rate`, and online Welford z-score spikes, logging `NaN`/overflow immediately via callback or `stderr`.
4. **Run deep forensics and export reports (`ext.rs` + `DiagnosticsSuite`)**: Before quantizing, locate outlier channels using `ActivationDistributionProbe` and `QuantSensitivityForensics`, then export findings with `to_json()`, `to_markdown()`, or `to_html()`.
5. **Call identically from all 6 development languages**: `NormChecker`, `GradientChecker`, `JacobianLens`, and `DiagnosticsSuite` are exposed through the C99 ABI (`synop_c_inspect.h`) across **Rust · Python (`synop.inspect`) · TypeScript (`synop-node`) · C99/C++20 (`synop/inspect.hpp`) · C#/Unity (`SynOP.Inspect`) · Java 23 (`rs.synop.inspect`)**.
:::

---

## 6. Current Limitations and Caveats

- **Finite differences at non-smooth kinks**: Near kinks ($x = 0$) of `ReLU`, `abs`, or `max`, the 4-point `Richardson4th` stencil straddles distinct linear segments, inflating numerical derivative error.
- **Finite differences in low precision (`FP16`/`BF16`)**: Large machine epsilons cause catastrophic cancellation to dominate; always run precision gradient checks on the `f64`-accumulated path (`synop-inspect`'s default).
- **Variance in matrix-free spectral estimates**: For `min(in, out) > 32`, Hutchinson + 2-pass MGS is stochastic; raise `hutchinson_probes` and `power_iters` when resolving narrow singular-value spikes.

---

:::details Implementation Specification (`NormChecker` Default Thresholds, `Richardson4th` Derivation, and `JacobianLens` Parameters)

**1. Central 2nd-Order vs `Richardson4th` Extrapolation** (combining $t = h$ and $t = h/2$ cancels the $O(h^2)$ term):

$$
D_4(h) = \frac{4\,D_2(h/2) - D_2(h)}{3} = \frac{-f(x + h) + 8\,f(x + h/2) - 8\,f(x - h/2) + f(x - h)}{6h}
$$

The optimal step size is $h^* \sim \varepsilon_{\text{mach}}^{1/3} \approx 6 \times 10^{-6}$ for `Central2nd`, versus $h^* \sim \varepsilon_{\text{mach}}^{1/5} \approx 7.4 \times 10^{-4}$ for `Richardson4th`, allowing a safe `eps = 1e-3` far from IEEE 754 catastrophic cancellation.

**2. Key Default Thresholds and Constants (`norm_checker.rs` / `grad_checker.rs` / `jacobian_lens.rs`)**

| Component / Threshold | Meaning | Default Value |
| :--- | :--- | :--- |
| `update_weight_ratio` (`min`/`max`/`critical`) | Parameter update ratio `\|\|ΔW\|\|₂ / \|\|W\|\|₂` | `1e-5` / `1e-2` / `1e-1` |
| `grad_weight_ratio` (`warn`/`critical`) | Gradient-to-weight ratio `\|\|∇W\|\|₂ / \|\|W\|\|₂` | `1.0` / `10.0` |
| `crest_factor` (`warn`/`critical`) | Outlier crest factor `L_inf / RMS` | `15.0` / `50.0` |
| `layer_flow_ratio` (`min`/`max`) | Adjacent-layer gradient-norm propagation ratio | `1e-2` / `1e2` |
| `dead_fraction_warn` | Warning threshold for exact-zero dead elements | `0.5` |
| `z_score_spike_threshold` | Online Welford gradient-spike alert | `4.0` |
| `FP8_E4M3_MAX_FINITE` / `BF16_MIN_NORMAL` | Dynamic-range headroom references | `448.0` / `2^-126` |
| `LogitEntropyConfig` (`overflow` / `low` / `high`) | LLM logit blow-up and Shannon entropy collapse/degeneration | `80.0` / `0.02` / `0.98` |
| `FiniteDiffMethod::Richardson4th` | Default 4-point finite-difference stencil | `eps = 1e-3`, `atol = 1e-5`, `rtol = 1e-4` |
| `check_adjoint_vjp_jvp` | Kahan-dot adjointness probe defaults | `adjoint_probes = 16`, `determinism_trials = 4` |
| `EXACT_AUTO_MIN_DIM_THRESHOLD` | Exact Jacobi SVD vs matrix-free switchover | `32` (`JACOBI_MAX_SWEEPS = 128`) |
| `vanishing` / `exploding` / `ill_conditioned` / `rank_collapse` | `JacobianLens` alert thresholds | `1e-3` / `1e2` / `1e4` / `0.15` |
| `HwTelemetrySample` | Monotonic timing & VRAM watermark POD | `48B` (`align 8`, lock-free ring buffer) |
:::
