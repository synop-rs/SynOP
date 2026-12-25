"""SynOP Mathematical Analysis & Taping module (`synop.analysis`).

Canonical home for SynOP's unified mathematical analysis engine:
  - Explicit Taping (`Tape`, `TrackedTensor`, `TapeSession`, `synop.tape()`)
  - Reverse-mode VJP, Forward-mode JVP (`DualTensor`, `jvp`), Higher-order (`hvp`, `kth_directional_derivative`, `pinn_pde_derivatives`)
  - Numerical Integration & Quadrature (`QuadratureRule`, `quadrature_nodes_weights`)
  - Implicit Function Theorem (`ImplicitIftSolver`) & Neural ODE Adjoint (`NeuralOdeAdjoint`)
  - Activation Checkpointing (`checkpoint_sequential`)
  - Differential Geometry (`Domain`, `Manifold`, `SpaceSpec`, `Differential`, `@analytic`)
"""

from __future__ import annotations

import functools
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, TypeVar, overload

from synop._core import Tensor, autograd as _ag
from synop.l3_tensor_math.engine import (
    AnalysisEngineSession,
    GradMap,
    GradPolicy,
    LossValue,
    ParamId,
    RustAnalysisEngine as AnalysisEngine,
    analysis_engine,
    get_active_engine,
    no_grad,
    quadrature_nodes_weights,
)

F = TypeVar("F", bound=Callable[..., Any])

# Core Rust Taping & Calculus Primitives
Tape = _ag.Tape
TrackedTensor = _ag.TrackedTensor
GradStore = _ag.GradStore
ForwardDualGuard = _ag.ForwardDualGuard
DualTensor = _ag.DualTensor
jvp = _ag.jvp
hvp = _ag.hvp
kth_directional_derivative = _ag.kth_directional_derivative
pinn_pde_derivatives = _ag.pinn_pde_derivatives
ImplicitIftSolver = _ag.ImplicitIftSolver
NeuralOdeAdjoint = _ag.NeuralOdeAdjoint

# Differential Geometry & Metric Spaces
Domain = _ag.Domain
Manifold = _ag.Manifold
SpaceSpec = _ag.SpaceSpec
CalculusNodeInfo = _ag.CalculusNodeInfo
vector_norm = _ag.py_vector_norm
vector_distance = _ag.py_vector_distance


class CalculusPolicy:
    """Execution and differentiation policy for first-class calculus nodes on `Tape`."""

    FTC_SHORT_CIRCUIT: str = "ftc_short_circuit"
    LEIBNIZ_EXACT: str = "leibniz_exact"
    ADJOINT_O1: str = "adjoint_o1"
    UNROLL_TAPE: str = "unroll_tape"


class QuadratureRule:
    """Numerical quadrature rule for first-class `Tape` definite integrals."""

    TRAPEZOID: str = "trapezoid"
    SIMPSON: str = "simpson"
    GAUSS_LEGENDRE_4: str = "gauss_legendre_4"


class DifferentialTransform:
    """Graph/function-level differentiation transform over a `Tape` with calculus-node auditing."""

    @staticmethod
    def vjp_with_audit(
        tape: Any,
        output: Any,
        grad_out: Tensor | None = None,
    ) -> tuple[Any, list[Any]]:
        """Runs reverse-mode VJP and returns `(GradStore, list[CalculusNodeInfo])`."""
        return tape.backward_with_audit(output, grad_out)


@dataclass
class Differential:
    """First-class analytic differential generalizing 1st-order `grad` to VJP, JVP, higher-order
    derivatives, and integral/ODE sensitivities."""

    vjp: Tensor | None = None
    jvp: Tensor | None = None
    order: int = 1
    tag: str = "vjp"

    @property
    def grad(self) -> Tensor | None:
        """Convenience alias for reverse-mode `vjp`."""
        return self.vjp


class TapeSession:
    """Ergonomic Python wrapper over Rust `AnalysisEngineSession` + `Tape`.

    Enables a concise, explicit-tape workflow without manual `ParamId` plumbing:

        with synop.tape() as t:
            loss = synop.functional.mse_loss(model(x), y)
        grads = t.grad(loss, model.parameters())
        opt.step(grads)
    """

    def __init__(self, session: AnalysisEngineSession) -> None:
        self._session = session

    @property
    def engine(self) -> AnalysisEngineSession:
        return self._session

    @property
    def raw_tape(self) -> Any:
        return self._session.ensure_tape()

    @property
    def last_status(self) -> str:
        return self._session.last_status

    def watch(self, tensor: Tensor) -> Any:
        """Registers a plain `Tensor` as a differentiable leaf on this tape."""
        return self._session.ensure_tape(device=tensor.device).leaf(tensor, requires_grad=True)

    def grad(
        self,
        loss: Any,
        params: Iterable[Any] | None = None,
    ) -> list[Tensor | None] | dict[int, Tensor | None]:
        """Runs reverse-mode VJP for `loss` and returns gradients.

        - If `params` is provided, returns `list[Tensor | None]` aligned 1:1 with `params`.
        - If `params` is omitted, returns `{param_id: grad}` for all parameters recorded on this tape.
        """
        if isinstance(loss, LossValue):
            if not getattr(loss, "_backward_done", False):
                loss.backward()
        elif hasattr(loss, "backward"):
            loss.backward()
        else:
            raise TypeError(
                f"tape.grad() expects a LossValue or backward-capable loss handle, got {type(loss).__name__}"
            )
        if params is not None:
            return [getattr(p, "grad", None) for p in params]
        return {pid: getattr(p, "grad", None) for pid, p in self._session._params.items()}

    def jvp(self, fn: Callable[[Any], Any], primal: Tensor, tangent: Tensor) -> tuple[Tensor, Tensor]:
        return self._session.jvp(fn, primal, tangent)

    def kth_derivative(self, fn: Callable[[Any], Any], x: Tensor, v: Tensor, order: int) -> Tensor:
        return self._session.kth_derivative(fn, x, v, order)

    def integrate_1d(self, *args: Any, **kwargs: Any) -> float:
        return self._session.integrate_1d(*args, **kwargs)

    def integrate_tensor(self, *args: Any, **kwargs: Any) -> Tensor:
        return self._session.integrate_tensor(*args, **kwargs)

    def ode_solve_rk4(self, *args: Any, **kwargs: Any) -> list[Tensor]:
        return self._session.ode_solve_rk4(*args, **kwargs)


@contextmanager
def tape(
    *,
    non_finite: str = "reject",
    clip_max_norm: float | None = None,
    accum_steps: int = 1,
    use_grad_scaler: bool = False,
    init_loss_scale: float = 65536.0,
    policy: GradPolicy | None = None,
    device: Any = None,
) -> Iterator[TapeSession]:
    """Ergonomic scoped taping context backed directly by Rust `AnalysisEngine`.

    Usage:
        with synop.tape() as t:
            loss = synop.functional.mse_loss(model(x), y)
        grads = t.grad(loss, model.parameters())
        opt.step(grads)
    """
    with analysis_engine(
        mode="train",
        non_finite=non_finite,
        clip_max_norm=clip_max_norm,
        accum_steps=accum_steps,
        use_grad_scaler=use_grad_scaler,
        init_loss_scale=init_loss_scale,
        policy=policy,
        device=device,
    ) as session:
        yield TapeSession(session)


def _run_stage_vjp_backward(
    stage_fn: Callable[[Any], Any],
    stage_input: Any,
    *,
    need_input_grad: bool,
    device: Any,
    loss_fn: Callable[[Any, Any], Any] | None = None,
    target: Any = None,
    upstream_grad: Any = None,
) -> tuple[Any, float]:
    """Shared exact GPU-native VJP backward helper for Activation Checkpointing & PP 1F1B.

    Runs `stage_fn(stage_input)` inside `analysis_engine(device=device)`, either computing `loss_fn`
    at the terminal stage or injecting `upstream_grad` via exact MSE surrogate
    `d/dy MSE(y, stop(y) - (N/2) * g) == g`, and returns `(input_grad_or_None, scalar_loss)`.
    """
    import synop

    loss_val = 0.0
    with analysis_engine(device=device) as eng:
        in_param = synop.nn.Parameter(stage_input, requires_grad=need_input_grad)
        if need_input_grad:
            raw_tape = eng.ensure_tape()
            cur = raw_tape.leaf(in_param.data, requires_grad=True)
            eng.record_param_leaf(in_param, cur)
        else:
            cur = stage_input

        out = stage_fn(cur)
        if loss_fn is not None:
            loss = loss_fn(out, target)
            loss_val = float(loss.item())
        else:
            g_local = upstream_grad.to(device)
            out_raw = out.tensor() if callable(getattr(out, "tensor", None)) else out
            scaled_g = (
                synop.Tensor.from_list(
                    [v * (0.5 * float(g_local.numel)) for v in g_local.to("cpu").tolist()],
                    list(g_local.shape),
                ).to(device)
                if not hasattr(g_local, "scale")
                else g_local.scale(0.5 * float(g_local.numel))
            )
            loss = synop.functional.mse_loss(out, out_raw - scaled_g)
        loss.backward()

    return (in_param.grad if need_input_grad else None), loss_val


def custom_vjp(
    inputs: Iterable[Any],
    output: Tensor,
    vjp_fn: Callable[[Tensor], Iterable[Tensor | None]],
) -> Any:
    """Registers a custom reverse-mode VJP boundary on the active `AnalysisEngine` `Tape`.

    Equivalent to PyTorch `torch.autograd.Function`, backed directly by Rust `Tape::register_boundary`.
    When no tape/grad context is active, returns `output` directly with zero overhead.
    """
    from synop.l3_tensor_math.engine import has_active_engine

    in_list = list(inputs)
    if not has_active_engine() or not get_active_engine().is_grad_enabled:
        return output
    eng = get_active_engine()
    tape_obj = eng.ensure_tape(device=output.device)
    tracked_inputs = []
    for x in in_list:
        u = x._value if (hasattr(x, "_value") and hasattr(x, "is_locked_constant")) else x
        if isinstance(u, TrackedTensor):
            tracked_inputs.append(u)
        elif hasattr(u, "data") and hasattr(u, "requires_grad"):
            leaf = tape_obj.leaf(u.data, requires_grad=bool(u.requires_grad))
            eng.record_param_leaf(u, leaf)
            tracked_inputs.append(leaf)
        else:
            tracked_inputs.append(tape_obj.leaf(u, requires_grad=False))
    return tape_obj.record_custom_vjp(tracked_inputs, output, vjp_fn)


def checkpoint(fn: Callable[..., Any], *args: Any) -> Any:
    """Arbitrary-function Activation Checkpointing (`O(1)` intermediate activation VRAM).

    Executes `fn(*args)` under `no_grad()` during the forward pass so intermediate activations
    are discarded immediately, then recomputes `fn` inside a local sub-tape during `backward()`
    to produce exact gradients for both `args` and any `nn.Parameter`s closed over by `fn`.
    """
    import synop
    from synop.l3_tensor_math.engine import has_active_engine

    raw_args = []
    for a in args:
        u = a._value if (hasattr(a, "_value") and hasattr(a, "is_locked_constant")) else a
        if isinstance(u, TrackedTensor):
            raw_args.append(u.tensor())
        elif hasattr(u, "data") and hasattr(u, "requires_grad"):
            raw_args.append(u.data)
        else:
            raw_args.append(u)

    with no_grad():
        out = fn(*raw_args)
    out_raw = out.tensor() if isinstance(out, TrackedTensor) else out

    if not has_active_engine() or not get_active_engine().is_grad_enabled:
        return out_raw

    dev_spec = out_raw.device

    def _recompute_vjp(grad_out: Tensor) -> list[Tensor | None]:
        with analysis_engine(device=dev_spec) as sub_eng:
            sub_tape = sub_eng.ensure_tape(device=dev_spec)
            in_params = []
            sub_inputs = []
            for raw_a in raw_args:
                if isinstance(raw_a, Tensor):
                    p = synop.nn.Parameter(raw_a, requires_grad=True)
                    leaf = sub_tape.leaf(p.data, requires_grad=True)
                    sub_eng.record_param_leaf(p, leaf)
                    in_params.append(p)
                    sub_inputs.append(leaf)
                else:
                    in_params.append(None)
                    sub_inputs.append(raw_a)

            re_out = fn(*sub_inputs)
            re_raw = re_out.tensor() if isinstance(re_out, TrackedTensor) else re_out
            g_local = grad_out.to(dev_spec)
            half_n = 0.5 * float(g_local.numel)
            scaled_g = (
                g_local.scale(half_n)
                if hasattr(g_local, "scale")
                else synop.Tensor.from_list(
                    [v * half_n for v in g_local.to("cpu").tolist()], list(g_local.shape)
                ).to(dev_spec)
            )
            surrogate = synop.functional.mse_loss(re_out, re_raw - scaled_g)
            surrogate.backward()

            # Preserve gradients on any nn.Parameters closed over by `fn`
            return [p.grad if p is not None else None for p in in_params]

    return custom_vjp(args, out_raw, _recompute_vjp)


def checkpoint_sequential(
    modules: Iterable[Any],
    segments: int,
    x: Any,
    target: Any,
    loss_fn: Callable[[Any, Any], Any],
    *,
    device: Any = None,
) -> float:
    """Activation Checkpointing (`O(sqrt(L))` VRAM) for sequential layer stacks.

    Runs forward pass saving ONLY segment boundary tensors (discarding all intermediate layer
    activations), then recomputes each segment in reverse order during backward and propagates
    exact GPU-native activation gradients across segment boundaries.

    Returns the scalar loss value as `float`, with exact `.grad` populated on all parameters.
    """
    mods = list(modules)
    n = len(mods)
    if n == 0:
        raise ValueError("checkpoint_sequential requires at least 1 module")
    n_seg = max(1, min(int(segments), n))
    seg_size = (n + n_seg - 1) // n_seg
    seg_groups = [mods[i : i + seg_size] for i in range(0, n, seg_size)]

    dev_spec = device if device is not None else x.device

    boundaries = []
    h = x
    for s_idx, group in enumerate(seg_groups):
        boundaries.append(h)
        if s_idx < len(seg_groups) - 1:
            for mod in group:
                h = mod(h)

    upstream_grad = None
    loss_val = 0.0
    for s_idx in range(len(seg_groups) - 1, -1, -1):
        group = seg_groups[s_idx]
        for mod in group:
            for p in mod.parameters():
                p.grad = None

        def _run_group(inp: Any, _grp: list[Any] = group) -> Any:
            cur = inp
            for m in _grp:
                cur = m(cur)
            return cur

        is_last = s_idx == len(seg_groups) - 1
        upstream_grad, seg_loss = _run_stage_vjp_backward(
            _run_group,
            boundaries[s_idx],
            need_input_grad=(s_idx > 0),
            device=dev_spec,
            loss_fn=loss_fn if is_last else None,
            target=target if is_last else None,
            upstream_grad=None if is_last else upstream_grad,
        )
        if is_last:
            loss_val = seg_loss

    return loss_val


@overload
def analytic(fn: F) -> F: ...


@overload
def analytic(
    fn: None = None,
    *,
    mode: str = "train",
    non_finite: str = "reject",
    clip_max_norm: float | None = None,
    accum_steps: int = 1,
    policy: GradPolicy | None = None,
) -> Callable[[F], F]: ...


def analytic(
    fn: F | None = None,
    *,
    mode: str = "train",
    non_finite: str = "reject",
    clip_max_norm: float | None = None,
    accum_steps: int = 1,
    policy: GradPolicy | None = None,
) -> Any:
    """Decorator activating the `AnalysisEngine` (`Differential` tracking) for a standalone
    Python function outside an `nn.Module`."""

    def _decorate(target: F) -> F:
        @functools.wraps(target)
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            with analysis_engine(
                mode=mode,
                non_finite=non_finite,
                clip_max_norm=clip_max_norm,
                accum_steps=accum_steps,
                policy=policy,
            ):
                return target(*args, **kwargs)

        setattr(_wrapped, "__synop_analytic__", True)
        return _wrapped  # type: ignore[return-value]

    if fn is not None:
        return _decorate(fn)
    return _decorate


__all__ = [
    "AnalysisEngine",
    "AnalysisEngineSession",
    "Tape",
    "TapeSession",
    "TrackedTensor",
    "GradStore",
    "GradMap",
    "GradPolicy",
    "ParamId",
    "LossValue",
    "ForwardDualGuard",
    "DualTensor",
    "jvp",
    "hvp",
    "kth_directional_derivative",
    "pinn_pde_derivatives",
    "ImplicitIftSolver",
    "NeuralOdeAdjoint",
    "Domain",
    "Manifold",
    "SpaceSpec",
    "CalculusNodeInfo",
    "CalculusPolicy",
    "QuadratureRule",
    "DifferentialTransform",
    "Differential",
    "analytic",
    "tape",
    "analysis_engine",
    "get_active_engine",
    "no_grad",
    "quadrature_nodes_weights",
    "vector_norm",
    "vector_distance",
    "checkpoint",
    "checkpoint_sequential",
    "custom_vjp",
]
