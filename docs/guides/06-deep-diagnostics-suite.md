# 06 — Deep Diagnostics Suite (`synop-inspect`)

Silent numerical bugs — wrong custom backward rules, exploding or vanishing layer Jacobians, gradient spikes, FP8 E4M3 saturation, BF16 subnormal underflow, or non-deterministic atomic reductions — waste days of cluster compute before a loss curve visibly blows up.

**SynOP Deep Diagnostics Suite** (`crates/synop-inspect`, `#![forbid(unsafe_code)]`, **0 external crates**, deterministic L0 `PhiloxRng` probes) gives ML engineers mathematically rigorous, real-time introspection across **all 6 languages** (Rust, Python, TypeScript, C99/C++20, C#/Unity IL2CPP, and Java 23 Panama FFM / KMP).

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

Every diagnostic module sits strictly in **Layer 3b** with zero upward dependency on `synop-model` and zero external BLAS/LAPACK dependencies, so you can run the exact same mathematical verifier inside a custom CUDA kernel unit test, a PyTorch/SynOP pretraining loop, an Unreal Engine C++20 runtime, or a CI pull-request gate.

---

## 2. `JacobianLens` — Spectral Geometry & Dynamical Isometry

For a layer $f: \mathbb{R}^{n} \to \mathbb{R}^{m}$, the local linear map $J = \frac{\partial f(x)}{\partial x} \in \mathbb{R}^{m \times n}$ governs both forward signal propagation and backward gradient flow. `JacobianLens` supports two regimes automatically (in `analyze_dynamical_isometry`, layers with $\min(m, n) \le 32$ use exact SVD; larger layers switch seamlessly to matrix-free probing):

### Exact Jacobi SVD vs. Matrix-Free Randomized Probing

| Mode | Algorithm & Cost | Formulas | When to Use |
| :--- | :--- | :--- | :--- |
| **Exact Materialization + Cyclic Jacobi SVD** | Materializes $J$ via `exact_jacobian_from_jvp` ($n$ JVP calls), `exact_jacobian_from_vjp` ($m$ VJP calls), or 2nd-order central FD (`exact_jacobian_from_fd`). Runs pure-Rust `f64` cyclic Jacobi eigensolver (up to 128 sweeps) on the smaller Gram matrix ($J^\top J$ if $n \le m$, else $J J^\top$). Cost: $O(mn)$ memory, $O(\min(m,n)^3)$ SVD. | $\sigma_i = \sqrt{\lambda_i(J^\top J)}$ exact to machine precision | Small/medium ops, custom activations, unit tests, layers with $\min(m,n) \le 32$ |
| **Matrix-Free Hutchinson + Subspace Rayleigh-Ritz** | Never materializes $J$. Combines `hutchinson_probes` (default `32`) deterministic `PhiloxRng` Rademacher probes $z_r \in \{-1, +1\}^n$ with two-pass Modified Gram-Schmidt subspace iteration (`power_iters=32`, `top_k=8`, oversampling `+2`) + Rayleigh-Ritz projection. Cost: $O(P + \text{iters} \cdot (k + 2))$ JVP/VJP calls, $O((m+n)k)$ memory. | $\widehat{\|J\|_F^2} = \frac{1}{P}\sum_{r=1}^{P} \|J z_r\|_2^2$ (exact on diagonal matrices!), top-$k$ singular values $\hat{\sigma}_1 \ge \dots \ge \hat{\sigma}_k$ via Rayleigh-Ritz on $J^\top J$ | High-dimensional attention blocks, MLPs, ResBlocks, diffusion UNets ($d \ge 256$) |

### How to Read `JacobianSpectrumReport`, Dynamical Isometry & Sensitivity Maps

| Field / Metric | Formula | Healthy Range & Interpretation |
| :--- | :--- | :--- |
| `sigma_max` ($\sigma_{\max}$) | $\|J\|_2 = \max_{\|v\|_2=1} \|Jv\|_2$ | Near $1.0$ per block; `< vanishing_threshold` (`1e-3`) flags vanishing gain, `> exploding_threshold` (`1e2`) flags exploding gain |
| `sigma_min` ($\sigma_{\min}$) | Smallest singular value of $J$ | Near `0` implies nullspace / information loss along certain input directions |
| `condition_number` ($\kappa$) | $\sigma_{\max} / \sigma_{\min}$ | `< 10` ideal; `> ill_conditioned_threshold` (`1e4`) slows first-order optimizers dramatically |
| `mean_squared_gain_chi1` ($\chi_1$) | $\|J\|_F^2 / n_{\text{in}} = \frac{1}{n_{\text{in}}}\sum_i \sigma_i^2$ | **Dynamical isometry target**: $\chi_1 \approx 1.0$ preserves activation & gradient variance across depth |
| `stable_rank` | $\|J\|_F^2 / \sigma_{\max}^2 \in [1, \min(m, n)]$ | Continuous proxy for numerical rank; drops near `1.0` during representation collapse (`rank_collapse_ratio = 0.15`) |
| `effective_rank` | $\exp\!\big(-\sum_i p_i \ln p_i\big)$, $p_i = \sigma_i^2 / \sum_j \sigma_j^2$ | Shannon entropy of squared singular spectrum; tracks how evenly capacity is utilized |
| `cumulative_log_gain` | $\sum_{\ell=0}^{L} \ln \sigma_{\max}^{(\ell)}$ | Inside `DynamicalIsometryProfile`: stays near `0` for isometric stacks; pinpoints `worst_vanishing_layer`, `worst_exploding_layer`, and `worst_rank_collapse_layer` |
| `SensitivityMap` | Col norms $\|J_{\cdot, j}\|_2$, Row norms $\|J_{i, \cdot}\|_2$ | `sensitivity_from_matrix` ranks `top_influential_inputs` to expose shortcut features or dead output channels |

### `JacobianLensConfig` Defaults & Practical Walkthrough

| Parameter | Default | Role |
| :--- | :--- | :--- |
| `power_iters` | `32` | Subspace iteration sweeps on $J^\top J$ (increase to `48–64` when top singular values are tightly clustered) |
| `top_k` | `8` | Number of top singular values extracted in matrix-free mode (internally oversampled by `+2`) |
| `hutchinson_probes` | `32` | Deterministic `PhiloxRng` Rademacher probes for $\widehat{\|J\|_F^2}$ (increase to `64–128` for tighter $\chi_1$ variance) |
| `seed` | `0x51A0_7AC0` | Reproducible L0 Philox seed so repeated diagnostic snapshots are bit-identical |
| `vanishing_threshold` | `1e-3` | Flags layers with $\sigma_{\max} < 10^{-3}$ in `DynamicalIsometryProfile` and `DiagnosticsSuite` |
| `exploding_threshold` | `1e2` | Flags layers with $\sigma_{\max} > 10^2$ as exploding gain |
| `ill_conditioned_threshold` | `1e4` | Flags layers with $\kappa = \sigma_{\max} / \sigma_{\min} > 10^4$ |
| `rank_collapse_ratio` | `0.15` | Flags layers where $\text{stable\_rank} / \min(m, n) < 0.15$ |

**Practical rule of thumb for deep stacks (32–128 Transformer layers):**
Run `analyze_dynamical_isometry` at initialization (step 0) and after warmup (step 500). In an isometric residual network, each block's `log_sigma_max` stays close to `0.0` (say $[-0.1, +0.15]$) so `total_log_gain` stays bounded rather than drifting to $\pm 30$ (which corresponds to $e^{\pm 30} \approx 10^{\pm 13}$ gradient scaling!). Use `sensitivity_from_matrix` on small routing/gating heads to verify no single input coordinate dominates output variance.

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

## 3. `GradientChecker` — 4-Mode Numerical & Adjoint Verification

A subtle sign error, missing chain-rule factor, or wrong reduction stride in a custom backward kernel can quietly degrade model quality without crashing. `GradientChecker` verifies scalar gradients (`check_scalar_grad`), full Jacobians (`check_jacobian`), matrix-free adjoints (`check_adjoint_vjp_jvp`), second-order HVPs (`check_hessian_symmetry`, `check_gradgrad`), and bitwise determinism (`check_determinism`).

### Complete Derivation & Comparison of All 4 Verification Modes

1. **`Forward1st`** — $O(h)$ truncation error (default `eps = 1e-6`):
   $$D_f(h) = \frac{f(x + h e_i) - f(x)}{h} = f'(x_i) + \frac{h}{2} f''(x_i) + O(h^2)$$
   Requires $n + 1$ forward evaluations. Fast smoke check, but cannot separate subtle $10^{-5}$ kernel bugs from truncation error.

2. **`Central2nd`** — $O(h^2)$ truncation error (default `eps = 1e-4`):
   $$D_c(h) = \frac{f(x + h e_i) - f(x - h e_i)}{2h} = f'(x_i) + \frac{h^2}{6} f'''(x_i) + O(h^4)$$
   Requires $2n$ forward evaluations. Symmetric perturbations cancel all even Taylor terms ($f''$, $f^{(4)}$, $\dots$).

3. **`Richardson4th` (Default)** — $O(h^4)$ truncation error (default `eps = 1e-3`):
   Applying one step of Richardson extrapolation to cancel the $O(h^2)$ term in $D_c(h)$ and $D_c(h/2)$:
   $$D_R(h) = \frac{4\, D_c(h/2) - D_c(h)}{3} = \frac{-f(x + h e_i) + 8 f(x + \tfrac{h}{2} e_i) - 8 f(x - \tfrac{h}{2} e_i) + f(x - h e_i)}{6h} = f'(x_i) - \frac{h^4}{120} f^{(5)}(x_i) + O(h^6)$$
   Requires $4n$ evaluations and eliminates both $O(h^2)$ and $O(h^3)$ errors!

   > **Why `h = 1e-4 .. 1e-3` beats `h = 1e-7` in IEEE-754 `f64`:**
   > Total numerical error is the sum of **truncation error** and **floating-point cancellation roundoff**:
   > $$E_{\text{total}}(h) \approx C_{\text{trunc}}\, h^p + C_{\text{round}}\, \frac{\epsilon_{\text{mach}}}{h}, \qquad \epsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$$
   > Minimizing $E_{\text{total}}(h)$ gives $h^* \sim \epsilon_{\text{mach}}^{1/(p+1)}$. For `Central2nd` ($p=2$), $h^* \approx 6 \times 10^{-6}$ (best accuracy $\sim 10^{-11}$); for `Richardson4th` ($p=4$), $h^* \approx 7 \times 10^{-4}$ (best accuracy **$\sim 10^{-13}$**!). Choosing $h = 10^{-7}$ throws away 7 digits to catastrophic cancellation in $f(x+h) - f(x-h)$ while gaining nothing from smaller $h^4$. Use `Richardson4th` with `eps=1e-4..1e-3` whenever verifying high-curvature ops like Softmax, LogSumExp, RMSNorm, RoPE, or SDE log-probs.

4. **`O(1)` Matrix-Free VJP–JVP Adjoint Test** (`check_adjoint_vjp_jvp`):
   Finite differences scale as $O(n)$ forward passes — unusable on a 10M-parameter attention or MoE kernel. By definition of the transpose, for **any** random input tangent $v \in \mathbb{R}^n$ and output cotangent $u \in \mathbb{R}^m$:
   $$\langle \mathrm{JVP}(v),\; u \rangle = \langle J v,\; u \rangle \stackrel{?}{=} \langle v,\; J^\top u \rangle = \langle v,\; \mathrm{VJP}(u) \rangle$$
   Running `adjoint_probes = 16` deterministic `PhiloxRng` pairs verifies an arbitrarily huge custom kernel in **$O(1)$ forward + backward calls** down to floating-point machine epsilon!

### Mode Selection Quick-Reference

| Mode | Forward/Backward Calls | Truncation Error | Default `eps` | Best Use Case |
| :--- | :--- | :--- | :--- | :--- |
| `Forward1st` | $n + 1$ forward | $O(h)$ | `1e-6` | Rapid smoke test during prototyping |
| `Central2nd` | $2n$ forward | $O(h^2)$ | `1e-4` | Standard `gradcheck` on small/medium ops |
| `Richardson4th` | $4n$ forward | **$O(h^4)$** | `1e-3` | High-precision verification of curved ops (Softmax, RMSNorm, RoPE, SDEs) |
| `check_adjoint_vjp_jvp` | $16$ JVP + $16$ VJP | Machine $\epsilon$ | N/A | Production-scale layers ($10^5\text{–}10^8$ params) in $O(1)$ time |

### Pass/Fail Tolerance & Second-Order / Determinism Checks

- **Elementwise pass criterion**: $|a_i - n_i| \le \text{atol} + \text{rtol} \cdot |n_i|$ (defaults `rtol = 1e-4`, `atol = 1e-5`), reporting `max_abs_err`, `max_rel_err`, `mean_abs_err`, `worst_index`, `analytic_at_worst`, `numeric_at_worst`, and `non_finite_count`.
- **Hessian Symmetry (`check_hessian_symmetry`)**: Probes $u^\top (H v) \stackrel{?}{=} v^\top (H u)$ via `adjoint_probes` random pairs using an HVP closure. Catches broken double-backward / second-order rules immediately.
- **Grad-of-Grad (`check_gradgrad`)**: Verifies an analytical directional Hessian-vector product $H(x)v$ against finite differences of $\nabla f(x + t v)$ along direction $v$ using the configured stencil (`Forward1st` / `Central2nd` / `Richardson4th`).
- **Bitwise Determinism (`check_determinism`)**: Invokes `eval_fn` `determinism_trials = 4` times and compares raw IEEE-754 bit patterns (`f64::to_bits`), reporting `bitwise_deterministic`, `max_drift`, `non_finite_count`, and `subnormal_count` — catching non-deterministic GPU `atomicAdd` reductions or uninitialized buffers.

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

## 4. `NormChecker` — Multi-Norm, Precision Headroom & Welford Spike Alerts

`NormChecker` (`crates/synop-inspect/src/norm_checker.rs`) inspects weights, gradients, activations, and optimizer updates at every training step with $O(1)$ memory per layer.

### Single-Tensor Metrics (`TensorNormMetrics` via `compute_tensor_norms`)

| Metric | Mathematical Definition | Diagnostic Purpose |
| :--- | :--- | :--- |
| `l1_norm`, `l2_norm`, `linf_norm` | $\sum |x_i|$, $\sqrt{\sum x_i^2}$, $\max |x_i|$ | Overall energy, sparsity vs. dense magnitude, peak outlier |
| `rms_norm` | $\sqrt{\frac{1}{N} \sum x_i^2}$ | Dimension-normalized scale comparable across layers of different widths |
| `crest_factor` | $L_\infty / \max(\text{RMS}, \epsilon)$ | Outlier spikiness; warns at `15.0`, critical at `50.0` (predicts quantization & attention logit blow-up) |
| `zero_fraction` | $\frac{1}{N} \sum \mathbb{1}[x_i = 0]$ | Dead ReLU / collapsed LoRA / masked channel detector (`dead_fraction_warn = 0.5`) |
| `subnormal_fraction` | Fraction of IEEE-754 `f32` subnormals | Detects precision loss & CPU/GPU slow-path performance traps |
| `nan_count`, `pos_inf_count`, `neg_inf_count` | Exact non-finite counts (`has_non_finite`) | Immediate `Critical` finding without aborting summary generation |
| `fp8_e4m3_headroom_db` | $20 \log_{10}\!\big(\frac{448.0}{\max(L_\infty, \epsilon)}\big)$ | Headroom in dB below `FP8_E4M3_MAX_FINITE = 448.0`; **negative = FP8 overflow/saturation!** |
| `bf16_min_normal_margin` | $\log_{10}\!\big(\frac{\min_{x_i \neq 0}|x_i|}{2^{-126}}\big)$ | Decades above `BF16_MIN_NORMAL = f32::MIN_POSITIVE`; **negative = BF16 underflow risk!** |
| `spectral_norm` & `stable_rank` | $\sigma_{\max}(W)$ (20 power iters) & $\|W\|_F^2 / \sigma_{\max}^2$ | Computed whenever `matrix_shape = (rows, cols)` is passed; tracks weight rank collapse & Lipschitz growth |

### Step-Level Layer Ratios, Flow & 4th-Order Online Welford Spikes (`observe_step`)

When you pass ordered layers (`weights`, optional `grads`, `activations`, `updates`, `weight_shape`) to `observe_step(step, layers, grad_clip_threshold)`:

1. **Gradient-to-Weight Ratio** ($\|\nabla W\|_2 / \|W\|_2$): Warns at `grad_weight_ratio_warn = 1.0`, critical at `grad_weight_ratio_critical = 10.0`.
2. **Update-to-Weight Ratio** ($\|\Delta W\|_2 / \|W\|_2$): Classic Karpathy/DeepMind stability indicator — **healthy zone is typically $10^{-4}\text{–}10^{-2}$**. `NormCheckerConfig` alerts below `update_weight_ratio_min = 1e-5` (frozen/under-stepping layer), warns above `update_weight_ratio_max = 1e-2`, and flags critical above `update_weight_ratio_critical = 1e-1` (step size blowing past parameter scale).
3. **Adjacent-Layer Gradient Flow Ratio** (`LayerFlowRatio`): Computes $\|\nabla_{\text{from}}\|_2 / \max(\|\nabla_{\text{to}}\|_2, \epsilon)$ between consecutive layers with finite gradients, alerting outside `[layer_flow_ratio_min = 1e-2, layer_flow_ratio_max = 1e2]` (and `Critical` outside `[1e-3, 1e3]`) — alongside optional `activation_norms` monitoring to catch forward/backward attenuation.
4. **Online Welford Spike Detection**: Maintains a per-`path_id` 4th-order `OnlineWelfordState` streaming mean & variance over each layer's gradient $L_2$ norm. Once warmed up, any step with $|g_t - \mu| / \sigma > \text{z\_score\_spike\_threshold}$ (default `4.0` in `NormChecker`, `4.5` in `DiagnosticsCallback`) emits a `Warn` finding with the exact `grad_norm_z_score`.
5. **Clip Saturation Tracking**: Records `clip_saturated` per layer and `clip_saturation_rate` / `global_clip_saturation_rate()` across steps — sustained saturation `> 50%` means your learning rate or loss scaling is fighting the gradient clipper on every step.

### `NormCheckerConfig` Threshold Summary

| Config Field | Default | Severity Trigger |
| :--- | :--- | :--- |
| `update_weight_ratio_min` / `_max` / `_critical` | `1e-5` / `1e-2` / `1e-1` | `Warn` outside `[1e-5, 1e-2]`; `Critical` above `1e-1` |
| `grad_weight_ratio_warn` / `_critical` | `1.0` / `10.0` | `Warn` above `1.0`; `Critical` above `10.0` |
| `crest_factor_warn` / `_critical` | `15.0` / `50.0` | `Warn` above `15.0`; `Critical` above `50.0` |
| `layer_flow_ratio_min` / `_max` | `1e-2` / `1e2` | `Warn` outside `[1e-2, 1e2]`; `Critical` outside `[1e-3, 1e3]` |
| `dead_fraction_warn` | `0.5` | `Warn` when exact-zero fraction exceeds `50%` |
| `z_score_spike_threshold` | `4.0` | `Warn` when per-layer Welford gradient $L_2$ z-score exceeds `4.0σ` |
| `spectral_power_iters` / `eps` | `20` / `1e-12` | Controls 2D $\sigma_{\max}$ accuracy and zero-division safety floor |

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

`DiagnosticsSuite` unifies `NormChecker`, `JacobianLens`, and `GradientChecker` outputs into a single `DiagnosticsSnapshot` with **zero-dependency exporters**:

- **RFC 8259 JSON (`to_json()` / `export_json()`)**: Strictly compliant JSON — non-finite floats (`NaN`, `±Inf`) are serialized as `null` while exact `nan_count` / `pos_inf_count` integers remain intact. Ideal for CI regression gates:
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
- **GitHub-Flavored Markdown (`to_markdown()` / `export_markdown()`)**: Ready to paste into PR comments, experiment logs, or Slack/GitHub Actions summaries.
- **Self-Contained Interactive SVG HTML (`to_html()` / `export_html()` + Python `_repr_html_()`)**: Zero external JS or CDN links — opens offline in any browser and renders inline automatically inside Jupyter notebooks!
- **`DiagnosticsCallback` (`synop-framework`)**: Plug directly into any Layer 6 trainer (`SftTrainer`, `GrpoTrainer`, `PpoTrainer`, `DpoTrainer`, `EnvPpoTrainer`, etc.). Configure `DiagnosticsCallbackConfig { model_name, every_n_steps, max_history, spike_z_threshold, stop_on_critical }`, or attach `DiagnosticsCallback::with_probe(cfg, probe_fn)` to inject full `JacobianLens` / `NormChecker` snapshots every $N$ steps.
- **Automated CI Gate Pattern**: Parse `to_json()` at the end of a 10-step smoke test and fail the pipeline if `summary.has_critical == true` or `summary.grad_check_passed_count < summary.grad_check_count` — catching broken custom kernels, NaNs, or FP8 overflow *before* launching a multi-node run.

---

## 6. Complete Runnable Examples Across All 6 Languages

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

### 4. C++20 (`synop/diagnostics.hpp`, `-fno-exceptions` Clean)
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

## 7. Diagnostic Triage Cheat Sheet

Use this quick-reference map whenever a training run stalls, diverges, or produces unexpected gradients:

| Observed Symptom | Metric / Tool to Check | Likely Root Cause | Concrete Fix |
| :--- | :--- | :--- | :--- |
| Loss plateaus immediately on a new custom op | `GradientChecker::check_adjoint_vjp_jvp` & `check_scalar_grad` (`Richardson4th`) | Sign flip, missing transpose, or dropped reduction scale in custom VJP | Fix backward formula until `adjoint` passes at machine $\epsilon$ and `Richardson4th` passes `< 1e-8` |
| Deep network trains top layers only; early layers frozen | `JacobianLens::analyze_dynamical_isometry` (`cumulative_log_gain`, `worst_vanishing_layer`) & `NormChecker::flow_ratios` | $\sigma_{\max} \ll 1$ or $\chi_1 \ll 1$ in bottleneck / residual branch | Switch to orthogonal/muP init, add Pre-LN / RMSNorm, or scale residual branches by $1/\sqrt{2L}$ |
| Sudden `NaN` after hundreds of healthy steps | `NormChecker`: `grad_norm_z_score > 4.0`, `crest_factor > 50`, `fp8_e4m3_headroom_db < 0` | Attention logit outlier or FP8 E4M3 saturation (`> 448.0`) | Enable QK-Norm / logit soft-capping, apply SmoothQuant channel equalization, add `VerifiedGrads::clip_and_verify` |
| Training oscillates; weights drift wildly | `update_to_weight_ratio > 1e-2` (or `> 1e-1` critical) & `clip_saturation_rate > 0.5` | Learning rate too high or AdamW warmup too short | Reduce peak LR by 2–3×, lengthen warmup, verify `update_to_weight_ratio` settles inside $10^{-4}\text{–}10^{-2}$ |
| Silent precision loss in BF16 / mixed precision | `bf16_min_normal_margin < 0` or rising `subnormal_fraction` | Tiny gradients / loss values flushing to BF16 subnormals or zero | Enable `GradScaler` dynamic loss scaling or keep accumulator/log-prob reductions in `f32` |
| Representation / LoRA collapse (low output diversity) | `stable_rank` / `effective_rank` plummeting toward `1.0`; `zero_fraction > 0.5` | Over-aggressive weight decay, dead ReLU units, or rank-1 gradient dominance | Swap ReLU for SiLU/GELU, lower weight decay on norms/biases, check `GradConflictAnalyzer` for opposing tasks |
| Identical seed gives different loss curves across runs | `GradientChecker::check_determinism` (`bitwise_deterministic == false`) | Non-deterministic GPU `atomicAdd`, unseeded dropout, or race condition | Enable deterministic reduction kernels and thread L0 `PhiloxRng` seeds through all stochastic ops |
| 2nd-order optimizer / MAML / meta-grad diverges | `GradientChecker::check_hessian_symmetry` & `check_gradgrad` | Asymmetric or stale second-order HVP graph (`u^T H v != v^T H u`) | Retain first-order computation graph properly and verify HVP symmetry to `< 1e-6` before training |
