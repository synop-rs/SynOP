"""SynOP Mathematical Analysis module (`Domain`, `Manifold`, `Differential`, `@analytic`,
`AnalysisEngine`, norms, and operators).

Analysis / `Differential` activation rule:
  - Plain `Tensor` operations outside a model or `@analytic` function run with analysis OFF
    (pure `compute`, zero graph overhead).
  - Analysis (`Differential` / `Tape`) is active ONLY inside:
      1. an `nn.Module` bound to / running under `AnalysisEngine`, OR
      2. a Python function decorated with `@synop.analytic` (or `@synop.analytic(...)`).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, Callable, TypeVar, overload

from synop._core import Tensor, autograd as _ag
from synop.engine import (
    AnalysisEngineSession,
    GradPolicy,
    ParamId,
    analysis_engine,
    no_grad,
    quadrature_nodes_weights,
)

F = TypeVar("F", bound=Callable[..., Any])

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
    Python function outside an `nn.Module`.

    Usage:
        @synop.analytic
        def loss_fn(x): ...

        @synop.analytic(non_finite="strict", clip_max_norm=5.0)
        def step_fn(x): ...

    Functions without `@synop.analytic` (and outside an `AnalysisEngine`-bound `nn.Module`) run
    with analysis OFF (zero graph overhead).
    """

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
    "Domain",
    "Manifold",
    "SpaceSpec",
    "CalculusNodeInfo",
    "CalculusPolicy",
    "QuadratureRule",
    "DifferentialTransform",
    "Differential",
    "analytic",
    "vector_norm",
    "vector_distance",
    "AnalysisEngineSession",
    "GradPolicy",
    "ParamId",
    "analysis_engine",
    "no_grad",
    "quadrature_nodes_weights",
]
