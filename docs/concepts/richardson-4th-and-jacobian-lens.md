# Richardson 4th-Order Differences and `JacobianLens`

:::tldr
- **Goal** | Verify analytic autodiff derivatives beyond 2nd-order noise floors using `Richardson4th` finite differences, matrix-free JVP/VJP adjoint checks, and `JacobianLens` spectral profiling.
- **Pipeline** | `GradientChecker` (`Richardson4th` `O(h^4)`, `check_adjoint_vjp_jvp`, `check_hessian_symmetry`) -> `JacobianLens` (exact cyclic Jacobi SVD for `min(in, out) <= 32`, else Hutchinson + MGS subspace iteration).
- **Guarantee** | `#![forbid(unsafe_code)]` across `synop-inspect`, Kahan-compensated inner products, deterministic `PhiloxRng` probes, and early detection of vanishing, exploding, or rank-collapsed layers.
:::

---

## 1. Two Complementary Gradient Integrity Checks

Unit tests on scalar loss values miss subtle backward-pass bugs such as transposed projections, dropped masks, or scaling errors. `synop-inspect` separates correctness verification (`GradientChecker`) from spectral stability profiling (`JacobianLens`).

Both modules run in pure-Rust `f64` with deterministic `PhiloxRng` probes and zero external dependencies.

:::cards
@card [FD STENCIL] `Richardson4th` (`grad_checker.rs`)
Cancels the $O(h^2)$ Taylor error term of central differences by combining step sizes $h$ and $h/2$. Defaults to `eps = 1e-3`, reaching $O(h^4)$ truncation accuracy without shrinking $h$ into severe floating-point cancellation.

@card [ADJOINT] `check_adjoint_vjp_jvp` (`grad_checker.rs`)
Tests the matrix-free identity $\langle J v_k, u_k \rangle = \langle v_k, J^\top u_k \rangle$ across `16` deterministic Gaussian probe pairs using Kahan-compensated dot products (`kahan_dot`). Catches JVP/VJP bugs in $O(1)$ evaluations per probe.

@card [SPECTRUM] `JacobianLens` (`jacobian_lens.rs`)
Extracts singular values $\sigma_{\max}, \sigma_{\min}$, condition number $\kappa$, mean squared gain $\chi_1$, stable rank, and Shannon effective rank. Switches automatically between exact cyclic Jacobi SVD and matrix-free randomized subspace iteration.

@card [ISOMETRY] `DynamicalIsometryProfile` (`jacobian_lens.rs`)
Accumulates $\ln \sigma_{\max}$ across ordered layers and flags `worst_vanishing_layer`, `worst_exploding_layer`, and `worst_rank_collapse_layer` before a full training run wastes compute.
:::

```mermaid
flowchart TD
    subgraph GC["Derivative Correctness (grad_checker.rs)"]
        FD["FiniteDiffMethod::Richardson4th<br/>(-f(x+h)+8f(x+h/2)-8f(x-h/2)+f(x-h)) / 6h"]:::copper
        ADJ["check_adjoint_vjp_jvp()<br/>&lt;Jv, u&gt; == &lt;v, J^T u&gt; (kahan_dot)"]:::copper
        HES["check_hessian_symmetry()<br/>&lt;u, Hv&gt; == &lt;v, Hu&gt;"]:::copper
    end

    subgraph JL["Spectral Health (jacobian_lens.rs)"]
        DIM{"min(in_dim, out_dim) &lt;= 32?"}:::teal
        EXACT["Exact J via JVP/VJP<br/>Cyclic Jacobi SVD on Gram Matrix"]:::teal
        MF["Matrix-Free Randomized<br/>Hutchinson Frobenius + MGS Subspace"]:::teal
        ISO["DynamicalIsometryProfile<br/>chi_1, stable_rank, cum log gain"]:::teal
    end

    FD --> GC_OUT["GradCheckReport<br/>|a - n| &lt;= atol + rtol * |n|"]:::copper
    ADJ --> GC_OUT
    HES --> GC_OUT
    DIM -->|"Yes"| EXACT --> ISO
    DIM -->|"No"| MF --> ISO
```

---

## 2. Central 2nd-Order vs. Richardson 4th-Order Derivation

Expanding a smooth function $f(x)$ in a Taylor series gives the symmetric central difference at step $t$:

$$
D_2(t) = \frac{f(x + t) - f(x - t)}{2t} = f'(x) + \frac{f'''(x)}{6} t^2 + \frac{f^{(5)}(x)}{120} t^4 + O(t^6)
$$

Evaluating $D_2$ at $t = h$ and $t = h/2$ isolates the $t^2$ error with a $4\times$ ratio. Richardson extrapolation cancels the $O(h^2)$ term algebraically:

$$
D_4(h) = \frac{4\,D_2(h/2) - D_2(h)}{3} = \frac{-f(x + h) + 8\,f(x + h/2) - 8\,f(x - h/2) + f(x - h)}{6h}
$$

Its leading truncation term drops to $-\frac{1}{480} f^{(5)}(x) h^4 = O(h^4)$. Because total error balances truncation against IEEE 754 `f64` round-off cancellation ($\varepsilon_{\text{mach}} / h$ with $\varepsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$), higher order allows a **larger**, numerically calmer step size $h$:

$$
E_{\text{Central}}(h) \approx C_2 h^2 + \frac{\varepsilon_{\text{mach}}}{h} \;\Rightarrow\; h^* \sim \varepsilon_{\text{mach}}^{1/3} \approx 6 \times 10^{-6}
$$

$$
E_{\text{Richardson}}(h) \approx C_4 h^4 + \frac{\varepsilon_{\text{mach}}}{h} \;\Rightarrow\; h^* \sim \varepsilon_{\text{mach}}^{1/5} \approx 7.4 \times 10^{-4}
$$

:::compare
@col bad `Forward1st` / Tight-Step `Central2nd`
- `Forward1st` suffers $O(h)$ truncation bias and needs tiny `h` (`1e-6`), amplifying cancellation error.
- `Central2nd` reduces bias to $O(h^2)$, yet shrinking `h` near `1e-6` loses ~6 digits of `f64` precision to subtraction noise.
- Computing full coordinate-wise finite differences costs $O(n)$ forward passes and stalls on wide layers.

@col good `Richardson4th` + Matrix-Free Adjoint Checks
- Cancels $O(h^2)$ error using 4 symmetric evaluations, achieving $O(h^4)$ accuracy at a safe `default_eps = 1e-3`.
- Keeps three extra orders of magnitude away from IEEE 754 catastrophic cancellation.
- Pairs with `check_adjoint_vjp_jvp` (`16` `PhiloxRng` probes) to validate full-width Jacobians in $O(1)$ calls per probe.
:::

---

## 3. Adjoint, Hessian Symmetry, and Determinism Checks

Coordinate-wise finite differences establish an exact baseline for small test vectors. For high-dimensional layers, `GradientChecker` verifies linear-operator duality directly without materializing the Jacobian.

:::steps
#### 1. Verify scalar/vector gradients with `Richardson4th`
Call `GradientChecker::default()`, which uses `FiniteDiffMethod::Richardson4th`, `eps = 1e-3`, `rtol = 1e-4`, and `atol = 1e-5`. Each element passes when $|a - n| \le \text{atol} + \text{rtol} \cdot |n|$.

#### 2. Check JVP/VJP adjoint consistency in $O(1)$ per probe
`check_adjoint_vjp_jvp` samples deterministic Gaussian pairs $(v_k, u_k)$ from `PhiloxRng::from_seed(seed, RngDomain::TELEMETRY).fork(ADJOINT_PROBE_TAG)`. It compares `kahan_dot(&jv, &u)` against `kahan_dot(&v, &jtu)` across `adjoint_probes` (default `16`).

#### 3. Confirm second-order symmetry and HVP correctness
`check_hessian_symmetry` verifies $\langle u_k, H v_k \rangle = \langle v_k, H u_k \rangle$ via `HESSIAN_SYM_PROBE_TAG`. `check_gradgrad` validates directional Hessian-vector products against finite differences.

#### 4. Enforce bitwise determinism and finiteness
`check_determinism_and_finiteness` repeats evaluation `determinism_trials` times (default `4`), comparing raw `f64::to_bits` representations while counting non-finite and subnormal outputs.
:::

---

## 4. `JacobianLens` Singular Values and Early Instability Detection

A correct gradient can still fail to train if the layer Jacobian shrinks or amplifies signals exponentially with depth. `JacobianLens` inspects the singular spectrum $\{\sigma_i\}$ of each layer Jacobian $J \in \mathbb{R}^{\text{out\_dim} \times \text{in\_dim}}$.

When `in_dim.min(out_dim) <= 32` (`EXACT_AUTO_MIN_DIM_THRESHOLD`), it materializes $J$ via `exact_jacobian_from_jvp` (if `in_dim <= out_dim`) or `exact_jacobian_from_vjp`, then solves the smaller Gram matrix ($J^\top J$ or $J J^\top$) with a pure-Rust cyclic Jacobi eigensolver (up to `128` sweeps).

For wider layers, it switches to matrix-free estimation: `PhiloxRng` Rademacher Hutchinson probes (`hutchinson_probes = 32`) estimate $\|J\|_F^2$, while two-pass Modified Gram-Schmidt subspace iteration (`power_iters = 32`, `top_k = 8`, oversampling `2`) with Rayleigh-Ritz extracts the dominant singular values.

From those values, `JacobianLens` flags three failure modes before training begins:

- **Vanishing**: $\sigma_{\max} < 10^{-3}$ or mean squared singular gain $\chi_1 = \|J\|_F^2 / \text{in\_dim} < 10^{-3}$.
- **Exploding**: $\sigma_{\max} > 10^2$ or rapidly growing cumulative log gain $\sum \ln \sigma_{\max}$.
- **Rank collapse**: normalized stable rank $(\|J\|_F^2 / \sigma_{\max}^2) / \min(\text{in\_dim}, \text{out\_dim}) < 0.15$.

---

## 5. Stencils, Thresholds, and Symbols Reference

:::details `GradientChecker` Stencils and `JacobianLens` Defaults
| Component / Method | Formula or Rule | Default Parameter |
| :--- | :--- | :--- |
| `FiniteDiffMethod::Forward1st` | $(f(x + h e_i) - f(x)) / h$, error $O(h)$ | `default_eps = 1e-6` |
| `FiniteDiffMethod::Central2nd` | $(f(x + h e_i) - f(x - h e_i)) / (2h)$, error $O(h^2)$ | `default_eps = 1e-4` |
| `FiniteDiffMethod::Richardson4th` | $(-f(x+h) + 8f(x+h/2) - 8f(x-h/2) + f(x-h)) / (6h)$, error $O(h^4)$ | `default_eps = 1e-3` (default) |
| Element tolerance | $\|a - n\| \le \text{atol} + \text{rtol} \cdot \|n\|$ | `atol = 1e-5`, `rtol = 1e-4` |
| `check_adjoint_vjp_jvp` | $\langle J v_k, u_k \rangle = \langle v_k, J^\top u_k \rangle$ (`kahan_dot`) | `adjoint_probes = 16`, `seed = 0x6AAD_C4EC` |
| `check_determinism_and_finiteness` | Exact `f64::to_bits`, NaN/Inf, subnormal check | `determinism_trials = 4` |
| `EXACT_AUTO_MIN_DIM_THRESHOLD` | Exact Gram Jacobi SVD vs. matrix-free switch | `32` (`JACOBI_MAX_SWEEPS = 128`) |
| Matrix-free subspace iteration | Hutchinson $\|J\|_F^2$ + 2-pass MGS + Rayleigh-Ritz | `power_iters = 32`, `top_k = 8`, `hutchinson_probes = 32` |
| `vanishing_threshold` | `sigma_max < t \|\| chi_1 < t` | `1e-3` |
| `exploding_threshold` | `sigma_max > t` | `1e2` |
| `ill_conditioned_threshold` | Condition number $\kappa = \sigma_{\max} / \sigma_{\min}$ | `1e4` |
| `rank_collapse_ratio` | `stable_rank / min(in_dim, out_dim) < r` | `0.15` |
| Shannon effective rank | $\exp(-\sum_i p_i \ln p_i)$, $p_i = \sigma_i^2 / \sum_j \sigma_j^2$ | Always reported |
:::
