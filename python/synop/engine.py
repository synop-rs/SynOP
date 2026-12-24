"""SynOP Analysis Engine session & scoped context managers backed by Rust `AnalysisEngine`.

Unifies mathematical analysis operations — reverse-mode VJP, forward/higher-order differentiation
(`jvp`, `kth_derivative`), numerical integration (`integrate_1d`, `integrate_tensor`, `ode_solve_rk4`),
and `VerifiedGrads` finite-value safety — under a single controllable engine.
"""

from __future__ import annotations

import contextvars
import math
from contextlib import contextmanager
from typing import Any, Callable, Iterator

from synop._core import Tensor
from synop._core import autograd as _ag

ParamId = _ag.ParamId
GradPolicy = _ag.GradPolicy
GradMap = _ag.GradMap
RustAnalysisEngine = _ag.AnalysisEngine
RustCalculusEngine = RustAnalysisEngine
RustGradEngine = RustAnalysisEngine
quadrature_nodes_weights = _ag.quadrature_nodes_weights

GradHookFn = Callable[[int, Tensor], Tensor | None]

_ACTIVE_ENGINE: contextvars.ContextVar["AnalysisEngineSession | None"] = contextvars.ContextVar(
    "synop_active_analysis_engine", default=None
)
_DEFAULT_ENGINE: contextvars.ContextVar["AnalysisEngineSession | None"] = contextvars.ContextVar(
    "synop_default_analysis_engine", default=None
)


class LossValue:
    """Scalar loss handle supporting `float(loss)`, `loss.item()`, and `loss.backward()`."""

    def __init__(
        self,
        value: float,
        loss_id: int,
        session: "AnalysisEngineSession",
    ) -> None:
        self._value = float(value)
        self._loss_id = int(loss_id)
        self._session = session
        self._backward_done = False

    def item(self) -> float:
        return self._value

    def __float__(self) -> float:
        return self._value

    def __repr__(self) -> str:
        return f"LossValue({self._value:.6f})"

    def backward(self) -> dict[str, Any]:
        """Runs reverse-mode backward through the active Rust `GradEngine`."""
        if self._backward_done:
            raise RuntimeError("LossValue.backward() has already been called for this graph")
        self._backward_done = True
        return self._session.backward(self._loss_id)


class AnalysisEngineSession:
    """High-level controllable Analysis Engine backed directly by Rust `synop_math::AnalysisEngine`."""

    def __init__(self, policy: GradPolicy | None = None, device: Any = None) -> None:
        self._rust = RustAnalysisEngine(policy, device)
        self._device = device
        self._tape: Any | None = None
        self._bindings: list[tuple[int, Any]] = []
        self._params: dict[int, Any] = {}
        self._param_hooks: dict[int, list[GradHookFn]] = {}
        self._global_hooks: list[GradHookFn] = []
        self._ready_grad_map: Any | None = None
        self._last_status: str = "idle"
        self._skipped_non_finite: int = 0
        self._step_count: int = 0

    @property
    def policy(self) -> GradPolicy:
        return self._rust.policy

    def set_policy(self, policy: GradPolicy) -> None:
        self._rust.set_policy(policy)

    @property
    def is_grad_enabled(self) -> bool:
        return self._rust.policy.mode in ("train", "checkpointed")

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def skipped_non_finite(self) -> int:
        return self._skipped_non_finite

    @property
    def current_micro_step(self) -> int:
        return int(self._rust.current_micro_step)

    @property
    def last_status(self) -> str:
        return self._last_status

    def register_grad_hook(self, param_or_id: Any, hook: GradHookFn) -> None:
        """Registers a per-parameter gradient hook executed before finite verification."""
        pid = int(param_or_id.id) if hasattr(param_or_id, "id") else int(param_or_id)
        self._param_hooks.setdefault(pid, []).append(hook)

    def register_global_hook(self, hook: GradHookFn) -> None:
        """Registers a hook executed on every parameter gradient before finite verification."""
        self._global_hooks.append(hook)

    def clear_hooks(self) -> None:
        self._param_hooks.clear()
        self._global_hooks.clear()

    def _bind_device_if_unset(self, device: Any) -> None:
        if self._device is None and device is not None:
            self._device = device
            self._rust = RustAnalysisEngine(self._rust.policy, device)

    def ensure_tape(self, device: Any = None) -> Any:
        if self._tape is None:
            self._bind_device_if_unset(device)
            self._tape = self._rust.new_tape()
            self._bindings = []
        return self._tape

    def record_param_leaf(self, param: Any, leaf: Any) -> None:
        pid = int(param.id)
        self._params[pid] = param
        self._bindings.append((pid, leaf))

    @contextmanager
    def activate(self) -> Iterator["AnalysisEngineSession"]:
        """Activates this engine session as the scoped active engine."""
        token = _ACTIVE_ENGINE.set(self)
        try:
            yield self
        finally:
            _ACTIVE_ENGINE.reset(token)

    def zero_grad(self) -> None:
        self._rust.zero_grad()
        self._tape = None
        self._bindings = []
        self._ready_grad_map = None
        for p in self._params.values():
            p.grad = None

    def backward(self, loss_id: int) -> dict[str, Any]:
        if not self.is_grad_enabled:
            self._tape = None
            self._bindings = []
            self._last_status = "no_grad"
            return {"status": "no_grad"}

        if self._tape is None:
            raise RuntimeError("GradEngineSession.backward() called with no active forward graph")

        tape = self._tape
        bindings = self._bindings
        self._tape = None
        self._bindings = []

        gmap = self._rust.backward_and_accumulate(tape, loss_id, bindings)
        if gmap is None:
            self._ready_grad_map = None
            self._last_status = "accumulating"
            return {
                "status": "accumulating",
                "micro_step": self.current_micro_step,
                "accum_steps": self.policy.accum_steps,
            }

        # Apply frozen mask & Python hooks before VerifiedGrads verification
        for pid in gmap.param_ids():
            grad = gmap.get(pid)
            if grad is None:
                continue
            param = self._params.get(pid)
            if param is not None and not param.requires_grad:
                grad = Tensor.zeros(list(grad.shape)).to(param.device)
                gmap.set(pid, grad)
            for hook in self._param_hooks.get(pid, ()):
                updated = hook(pid, grad)
                if updated is not None:
                    grad = updated
                    gmap.set(pid, grad)
            for hook in self._global_hooks:
                updated = hook(pid, grad)
                if updated is not None:
                    grad = updated
                    gmap.set(pid, grad)
            if param is not None:
                param.grad = grad

        self._ready_grad_map = gmap
        self._last_status = "ready"
        return {"status": "ready", "num_grads": len(gmap)}

    def verify_for_step(
        self,
        params: list[Any],
        clip_max_norm_override: float | None = None,
    ) -> dict[str, Any]:
        if not self.is_grad_enabled:
            self._last_status = "no_grad"
            return {"status": "no_grad", "grad_norm": 0.0, "grads": []}

        if self._ready_grad_map is None:
            if self._last_status == "accumulating":
                return {
                    "status": "accumulating",
                    "micro_step": self.current_micro_step,
                    "accum_steps": self.policy.accum_steps,
                    "grads": [],
                }
            # Fallback: assemble from Parameter.grad if user set grads manually
            gmap = GradMap()
            for p in params:
                if p.grad is None:
                    raise RuntimeError(
                        f"Missing gradient for Parameter(id={int(p.id)}). Call loss.backward() first."
                    )
                gmap.set(int(p.id), p.grad)
        else:
            gmap = self._ready_grad_map
            self._ready_grad_map = None

        if params and self._device is None:
            self._bind_device_if_unset(getattr(params[0], "device", None))
        param_ids = [int(p.id) for p in params]
        res = self._rust.verify_grads(param_ids, gmap, clip_max_norm_override)
        status = res["status"]
        if status == "skipped_non_finite":
            self._skipped_non_finite += 1
        elif status == "ok":
            self._step_count += 1
        self._last_status = status
        return res

    # ── Higher-Order Differentiation & Numerical Integration ──────────────

    def jvp(self, fn: Callable[[Any], Any], primal: Tensor, tangent: Tensor) -> tuple[Tensor, Tensor]:
        """Forward-mode Jacobian-vector product via Rust `DualTensor`."""
        return _ag.jvp(fn, primal, tangent)

    def kth_derivative(
        self, fn: Callable[[Any], Any], x: Tensor, v: Tensor, order: int
    ) -> Tensor:
        """Higher-order directional derivative via Rust `DualTensor`."""
        return _ag.kth_directional_derivative(fn, x, v, int(order))

    def integrate_1d(
        self,
        fn: Callable[[float], float],
        a: float,
        b: float,
        *,
        n_panels: int = 8,
        rule: str = "gauss_legendre4",
    ) -> float:
        """Definite scalar integral `∫_a^b fn(t) dt` using Rust quadrature nodes/weights."""
        pts = quadrature_nodes_weights(float(a), float(b), int(n_panels), rule)
        acc = 0.0
        for t, w in pts:
            val = float(fn(t))
            if not math.isfinite(val):
                raise RuntimeError(f"CalculusEngine.integrate_1d: non-finite integrand at t={t}")
            acc += w * val
        if not math.isfinite(acc):
            raise RuntimeError("CalculusEngine.integrate_1d: non-finite integral result")
        return acc

    def integrate_tensor(
        self,
        fn: Callable[[float], Tensor],
        a: float,
        b: float,
        *,
        n_panels: int = 8,
        rule: str = "simpson",
    ) -> Tensor:
        """Definite tensor-valued integral `∫_a^b fn(t) dt` using Rust quadrature nodes/weights."""
        pts = quadrature_nodes_weights(float(a), float(b), int(n_panels), rule)
        acc: list[float] | None = None
        shape: list[int] | None = None
        for t, w in pts:
            sample = fn(t)
            vals = sample.tolist()
            if not all(math.isfinite(v) for v in vals):
                raise RuntimeError(f"CalculusEngine.integrate_tensor: non-finite value at t={t}")
            if acc is None:
                shape = list(sample.shape)
                acc = [v * w for v in vals]
            else:
                if list(sample.shape) != shape:
                    raise ValueError("CalculusEngine.integrate_tensor: integrand shape changed")
                for i, v in enumerate(vals):
                    acc[i] += v * w
        assert acc is not None and shape is not None
        return Tensor.from_list(acc, shape)

    def ode_solve_rk4(
        self,
        rhs: Callable[[float, Tensor], Tensor],
        y0: Tensor,
        t0: float,
        t1: float,
        *,
        steps: int = 20,
    ) -> Tensor:
        """Integrates tensor ODE `dy/dt = rhs(t, y)` from `t0` to `t1` via 4th-order RK4."""
        if steps <= 0:
            raise ValueError("ode_solve_rk4: steps must be >= 1")
        shape = list(y0.shape)
        y = list(y0.tolist())
        n = len(y)
        h = (float(t1) - float(t0)) / float(steps)

        def _eval(t: float, state: list[float]) -> list[float]:
            out = rhs(t, Tensor.from_list(state, shape)).tolist()
            if not all(math.isfinite(v) for v in out):
                raise RuntimeError(f"ode_solve_rk4: non-finite rhs at t={t}")
            return out

        for s in range(steps):
            t = float(t0) + s * h
            k1 = _eval(t, y)
            k2 = _eval(t + 0.5 * h, [y[i] + 0.5 * h * k1[i] for i in range(n)])
            k3 = _eval(t + 0.5 * h, [y[i] + 0.5 * h * k2[i] for i in range(n)])
            k4 = _eval(t + h, [y[i] + h * k3[i] for i in range(n)])
            y = [y[i] + (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) for i in range(n)]
            if not all(math.isfinite(v) for v in y):
                raise RuntimeError(f"ode_solve_rk4: non-finite state at step={s}")
        return Tensor.from_list(y, shape)

    def monte_carlo_integrate(
        self,
        domain: Any,
        fn: Callable[[list[float]], float],
        *,
        n_samples: int = 4096,
        seed: int = 42,
    ) -> float:
        """Multi-dimensional definite integral `∫_Ω fn(x) dx = vol(Ω) * E_{U(Ω)}[fn]`."""
        vol = domain.measure()
        if vol is None:
            raise ValueError("monte_carlo_integrate requires a bounded Domain with finite measure")
        pts = domain.sample_uniform(int(n_samples), int(seed))
        total = 0.0
        for pt in pts:
            v = float(fn(pt))
            if not math.isfinite(v):
                raise RuntimeError("monte_carlo_integrate: non-finite integrand value")
            total += v
        return float(vol) * (total / float(len(pts)))

    def laplacian(
        self,
        fn: Callable[[list[float]], float],
        x: list[float],
        *,
        h: float = 1e-4,
    ) -> float:
        """Central-difference Laplacian `Δf(x) = Σ ∂²f / ∂x_i²`."""
        fx = float(fn(list(x)))
        inv_h2 = 1.0 / (h * h)
        pt = list(x)
        lap = 0.0
        for i in range(len(pt)):
            orig = pt[i]
            pt[i] = orig + h
            fp = float(fn(list(pt)))
            pt[i] = orig - h
            fm = float(fn(list(pt)))
            pt[i] = orig
            lap += (fp - 2.0 * fx + fm) * inv_h2
        if not math.isfinite(lap):
            raise RuntimeError("AnalysisEngine.laplacian: non-finite result")
        return lap

    def divergence(
        self,
        field: Callable[[list[float]], list[float]],
        x: list[float],
        *,
        h: float = 1e-4,
    ) -> float:
        """Central-difference divergence `∇·F(x) = Σ ∂F_i / ∂x_i`."""
        inv_2h = 0.5 / h
        pt = list(x)
        div = 0.0
        for i in range(len(pt)):
            orig = pt[i]
            pt[i] = orig + h
            fp = field(list(pt))
            pt[i] = orig - h
            fm = field(list(pt))
            pt[i] = orig
            div += (float(fp[i]) - float(fm[i])) * inv_2h
        if not math.isfinite(div):
            raise RuntimeError("AnalysisEngine.divergence: non-finite result")
        return div

    def fixed_point(
        self,
        g: Callable[[list[float]], list[float]],
        x0: list[float],
        *,
        tol: float = 1e-9,
        max_iters: int = 200,
    ) -> tuple[list[float], int]:
        """Banach fixed-point iteration `x_{k+1} = g(x_k)`."""
        cur = [float(v) for v in x0]
        for it in range(1, int(max_iters) + 1):
            nxt = [float(v) for v in g(list(cur))]
            dist = _ag.py_vector_distance(cur, nxt, "l2")
            cur = nxt
            if dist <= tol:
                return cur, it
        return cur, int(max_iters)

    def newton_1d(
        self,
        f: Callable[[float], float],
        df: Callable[[float], float],
        x0: float,
        *,
        tol: float = 1e-12,
        max_iters: int = 50,
    ) -> tuple[float, int]:
        """1D Newton-Raphson root solver `f(x) = 0`."""
        x = float(x0)
        for it in range(1, int(max_iters) + 1):
            fx = float(f(x))
            if abs(fx) <= tol:
                return x, it
            dfx = float(df(x))
            if abs(dfx) < 1e-15:
                raise ValueError("newton_1d: near-zero derivative")
            nxt = x - fx / dfx
            if not math.isfinite(nxt):
                raise RuntimeError("newton_1d: non-finite iterate")
            if abs(nxt - x) <= tol:
                return nxt, it
            x = nxt
        return x, int(max_iters)


CalculusEngineSession = AnalysisEngineSession
GradEngineSession = AnalysisEngineSession


def has_active_engine() -> bool:
    """Returns True if execution is currently inside a `with synop.analysis_engine(...)` block."""
    return _ACTIVE_ENGINE.get() is not None


def get_active_engine() -> AnalysisEngineSession:
    """Returns the scoped `AnalysisEngineSession`, or lazily creates the context-local default."""
    eng = _ACTIVE_ENGINE.get()
    if eng is not None:
        return eng
    eng = _DEFAULT_ENGINE.get()
    if eng is None:
        eng = AnalysisEngineSession()
        _DEFAULT_ENGINE.set(eng)
    return eng


@contextmanager
def analysis_engine(
    *,
    mode: str = "train",
    non_finite: str = "reject",
    clip_max_norm: float | None = None,
    accum_steps: int = 1,
    use_grad_scaler: bool = False,
    init_loss_scale: float = 65536.0,
    policy: GradPolicy | None = None,
    device: Any = None,
) -> Iterator[AnalysisEngineSession]:
    """Scoped context manager providing full control over the Rust `AnalysisEngine`."""
    pol = (
        policy
        if policy is not None
        else GradPolicy(
            mode=mode,
            non_finite=non_finite,
            clip_max_norm=clip_max_norm,
            accum_steps=accum_steps,
            use_grad_scaler=use_grad_scaler,
            init_loss_scale=init_loss_scale,
        )
    )
    session = AnalysisEngineSession(pol, device=device)
    token = _ACTIVE_ENGINE.set(session)
    try:
        yield session
    finally:
        _ACTIVE_ENGINE.reset(token)


calculus_engine = analysis_engine
grad_engine = analysis_engine


@contextmanager
def no_grad() -> Iterator[AnalysisEngineSession]:
    """Disables gradient tracking within the scoped block."""
    with analysis_engine(mode="no_grad") as session:
        yield session


__all__ = [
    "ParamId",
    "GradPolicy",
    "GradMap",
    "RustAnalysisEngine",
    "RustCalculusEngine",
    "RustGradEngine",
    "quadrature_nodes_weights",
    "LossValue",
    "AnalysisEngineSession",
    "CalculusEngineSession",
    "GradEngineSession",
    "has_active_engine",
    "get_active_engine",
    "analysis_engine",
    "calculus_engine",
    "grad_engine",
    "no_grad",
]
