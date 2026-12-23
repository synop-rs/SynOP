"""SynOP Gradient Engine session & scoped context managers backed by Rust `GradEngine`."""

from __future__ import annotations

import contextvars
from contextlib import contextmanager
from typing import Any, Callable, Iterator

from synop._core import Tensor
from synop._core import autograd as _ag

ParamId = _ag.ParamId
GradPolicy = _ag.GradPolicy
GradMap = _ag.GradMap
RustGradEngine = _ag.GradEngine

GradHookFn = Callable[[int, Tensor], Tensor | None]

_ACTIVE_ENGINE: contextvars.ContextVar["GradEngineSession | None"] = contextvars.ContextVar(
    "synop_active_grad_engine", default=None
)
_DEFAULT_ENGINE: contextvars.ContextVar["GradEngineSession | None"] = contextvars.ContextVar(
    "synop_default_grad_engine", default=None
)


class LossValue:
    """Scalar loss handle supporting `float(loss)`, `loss.item()`, and `loss.backward()`."""

    def __init__(
        self,
        value: float,
        loss_id: int,
        session: "GradEngineSession",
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


class GradEngineSession:
    """High-level controllable Gradient Engine backed directly by Rust `synop_autograd::GradEngine`."""

    def __init__(self, policy: GradPolicy | None = None) -> None:
        self._rust = RustGradEngine(policy)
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

    def ensure_tape(self) -> Any:
        if self._tape is None:
            self._tape = self._rust.new_tape()
            self._bindings = []
        return self._tape

    def record_param_leaf(self, param: Any, leaf: Any) -> None:
        pid = int(param.id)
        self._params[pid] = param
        self._bindings.append((pid, leaf))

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
                grad = Tensor.zeros(list(grad.shape))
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

        param_ids = [int(p.id) for p in params]
        res = self._rust.verify_grads(param_ids, gmap, clip_max_norm_override)
        status = res["status"]
        if status == "skipped_non_finite":
            self._skipped_non_finite += 1
        elif status == "ok":
            self._step_count += 1
        self._last_status = status
        return res


def has_active_engine() -> bool:
    """Returns True if execution is currently inside a `with synop.grad_engine(...)` block."""
    return _ACTIVE_ENGINE.get() is not None


def get_active_engine() -> GradEngineSession:
    """Returns the scoped `GradEngineSession`, or lazily creates the context-local default."""
    eng = _ACTIVE_ENGINE.get()
    if eng is not None:
        return eng
    eng = _DEFAULT_ENGINE.get()
    if eng is None:
        eng = GradEngineSession()
        _DEFAULT_ENGINE.set(eng)
    return eng


@contextmanager
def grad_engine(
    *,
    mode: str = "train",
    non_finite: str = "reject",
    clip_max_norm: float | None = None,
    accum_steps: int = 1,
    use_grad_scaler: bool = False,
    init_loss_scale: float = 65536.0,
    policy: GradPolicy | None = None,
) -> Iterator[GradEngineSession]:
    """Scoped context manager providing full control over the Rust `GradEngine`."""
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
    session = GradEngineSession(pol)
    token = _ACTIVE_ENGINE.set(session)
    try:
        yield session
    finally:
        _ACTIVE_ENGINE.reset(token)


@contextmanager
def no_grad() -> Iterator[GradEngineSession]:
    """Disables gradient tracking within the scoped block."""
    with grad_engine(mode="no_grad") as session:
        yield session


__all__ = [
    "ParamId",
    "GradPolicy",
    "GradMap",
    "RustGradEngine",
    "LossValue",
    "GradEngineSession",
    "has_active_engine",
    "get_active_engine",
    "grad_engine",
    "no_grad",
]
