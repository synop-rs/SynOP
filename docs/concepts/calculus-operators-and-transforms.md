# First-Class Calculus Operators (Integration) × Differential Transforms

> **Architectural Principle**: In `synop-math` (Layer 3), **Integration** (`DefiniteIntegral`, `VariableBoundIntegral`, `OdeSolve`) is a **first-class operator node** on `Tape`, while **Differentiation** (`DifferentialTransform`) is a **graph/function transformation** over `Tape`.

---

## 1. Why Split Integration (Node) and Differentiation (Transform)?

Standard autograd frameworks (e.g., PyTorch) treat all computation as flat algebraic ops on a single tape. This breaks down in three fundamental calculus scenarios:

1. **Variable-bound integrals (Leibniz integral rule)**:
   $$\frac{d}{d\theta}\int_{a(\theta)}^{b(\theta)} f(t; \theta)\,dt = f(b(\theta); \theta)\,b'(\theta) - f(a(\theta); \theta)\,a'(\theta) + \int_{a(\theta)}^{b(\theta)} \frac{\partial f}{\partial \theta}(t; \theta)\,dt$$
   A flat algebraic tape cannot automatically differentiate with respect to variable integration bounds $a(\theta), b(\theta)$.
2. **$O(1)$-memory Adjoint ODEs**:
   Unrolling a 100-step RK4 ODE onto a standard tape stores 400 intermediate tensors in VRAM. Recognizing `OdeSolve` as a first-class node lets the reverse pass integrate the augmented Adjoint ODE backward ($t_1 \to t_0$) in $O(1)$ memory.
3. **Fundamental Theorem of Calculus (FTC) Short-Circuit**:
   When differentiating $F(x) = \int_a^x f(t)\,dt$ with respect to its upper bound $x$, recognizing `VariableBoundIntegral` under `CalculusPolicy::FtcShortCircuit` skips interior quadrature backprop and evaluates $f(x)$ directly with zero discretization error.

Conversely, making **Differentiation** itself a `Tape` op node (nested tapes inside algebraic ops) bloats the 1st-order backward hot path. Keeping differentiation as a **transform** (`DifferentialTransform`) preserves **0 ns overhead** on standard neural networks (`mlp_us`, `gemm2048_us`, `einsum_us`).

---

## 2. Core Types & Policies

| Type / Method | Role |
|---|---|
| `CalculusOpKind` | Enumerates `DefiniteIntegral { a, b, rule, n_panels }`, `VariableBoundIntegral { rule, n_panels, has_var_a, has_var_b }`, and `OdeSolve { t0, t1, steps }`. |
| `CalculusPolicy` | Controls execution/differentiation strategy: `FtcShortCircuit`, `LeibnizExact`, `AdjointO1`, `UnrollTape`. |
| `CalculusNodeInfo` | Inspection record `(node_id, kind, policy, tag)` returned by `Tape::calculus_ops()` and `Tape::calculus_op_of(id)`. |
| `DifferentialTransform` | Transform over `Tape`: `backward_with_audit`, `vjp_with_audit`, `ftc_derivative_at_upper`. |

---

## 3. Rust API Example (`synop-math`)

```rust
use std::sync::Arc;
use synop_compute::{ComputeContext, DenseTensor};
use synop_math::{
    CalculusPolicy, DifferentialTransform, QuadratureRule, Tape, TapeIntegrandFn,
};

let ctx = ComputeContext::cpu(2)?;
let mut tape = Tape::new(Arc::clone(&ctx));

// F(a, b, theta) = ∫_a^b (theta * t^2) dt
let a = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[1], &[0.4])?, true);
let b = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[1], &[1.6])?, true);
let theta = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[1], &[2.0])?, true);

let integrand: TapeIntegrandFn = Arc::new(|sub, t, params| {
    let s = sub.leaf(DenseTensor::from_f32_slice(sub.ctx(), &[1], &[(t * t) as f32])?, false);
    sub.mul(&params[0], &s)
});

let integral = tape.integrate_variable_bounds(
    &a,
    &b,
    &[&theta],
    8,
    QuadratureRule::GaussLegendre4,
    CalculusPolicy::LeibnizExact,
    integrand,
)?;

// Inspect calculus nodes recorded on the tape
let info = tape.calculus_op_of(integral.id()).unwrap();
assert_eq!(info.policy, CalculusPolicy::LeibnizExact);

// Differentiate with full calculus audit log
let ones = DenseTensor::from_f32_slice(&ctx, &[1], &[1.0])?;
let (grads, audit) = DifferentialTransform::vjp_with_audit(&tape, &integral, ones)?;
```

---

## 4. Python API Example (`synop.analysis` / `synop.autograd`)

```python
import math
import synop
from synop.analysis import CalculusPolicy, DifferentialTransform, QuadratureRule
from synop.autograd import Tape

tape = Tape()
a = tape.leaf(synop.Tensor.from_list([0.0], [1]), requires_grad=False)
x = tape.leaf(synop.Tensor.from_list([1.25], [1]), requires_grad=True)

def integrand(sub_tape, t, _params):
    return sub_tape.leaf(
        synop.Tensor.from_list([math.sin(t) + t * t], [1]),
        requires_grad=False,
    )

integral = tape.integrate_variable_bounds(
    a, x, [], integrand,
    n_panels=8,
    rule=QuadratureRule.GAUSS_LEGENDRE_4,
    policy=CalculusPolicy.FTC_SHORT_CIRCUIT,
)

# Tape natively reports the calculus operator metadata
print(tape.calculus_op_of(integral.id))
# CalculusNodeInfo(node_id=2, kind='VariableBoundIntegral(...)', policy='ftc_short_circuit', ...)

grads, audit = DifferentialTransform.vjp_with_audit(tape, integral)
df_dx = grads.get(x).tolist()[0]  # == sin(1.25) + 1.25^2
```

---

## 5. Verification & Performance Guarantees

- **Zero Hot-Path Regression**: Calculus metadata is stored only inside `OpRecord::CustomVjp { calculus: Option<CalculusMeta>, .. }`. Standard neural ops (`MatMul`, `Add`, `RmsNorm`, `Einsum`) pay **0 ns overhead** (verified on RTX 4070 Ti: `mlp_us = 59.3 µs`, `gemm2048_us = 1992.3 µs`, `ode_rk4_us = 455.0 µs`).
- **Rust Test Suite**: `crates/synop-math/tests/calculus_operator_suite.rs` (4/4 PASS on CPU and RTX 4070 Ti CUDA 12.8).
- **Python Test Suite**: `tests/python/test_calculus_operators.py` (FTC, Leibniz variable-bound + parametric, `leibniz_exact` $O(1)$ tape vs `unroll_tape` parity).
