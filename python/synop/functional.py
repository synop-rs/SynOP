"""SynOP `nn.functional` — Neural execution functions built on top of atomic `synop.compute`.

3-Tier Operator Hierarchy:
1. `synop.compute`: atomic, stateless low-level Tensor operations (`Tensor -> Tensor`).
2. `synop.nn.functional` (also `synop.functional`): inherits `synop.compute` primitives and adds
   `GradEngine` / `Tape` differentiation for `nn.Module` execution.
3. `synop.nn.Module`: stateful parameter-owning modules delegating execution to `nn.functional`.
"""

from __future__ import annotations

from typing import Any

from synop._core import Tensor, autograd as _ag, compute as _compute
from synop.engine import LossValue, get_active_engine, has_active_engine

_TrackedTensor = _ag.TrackedTensor


def _is_tracked(x: Any) -> bool:
    return isinstance(x, _TrackedTensor)


def _should_track(*args: Any) -> bool:
    if any(_is_tracked(a) for a in args):
        return True
    return has_active_engine() and get_active_engine().is_grad_enabled


def _to_tracked(tape: Any, x: Any) -> Any:
    return x if _is_tracked(x) else tape.leaf(x, requires_grad=False)


def _to_raw(x: Any) -> Tensor:
    return x.tensor() if _is_tracked(x) else x


def _activation(x: Any, op_name: str) -> Any:
    if _should_track(x):
        eng = get_active_engine()
        tape = eng.ensure_tape()
        return getattr(tape, op_name)(_to_tracked(tape, x))
    return _compute.activation(_to_raw(x), op_name)


def relu(x: Any) -> Any:
    return _activation(x, "relu")


def gelu(x: Any) -> Any:
    return _activation(x, "gelu")


def silu(x: Any) -> Any:
    return _activation(x, "silu")


def sigmoid(x: Any) -> Any:
    return _activation(x, "sigmoid")


def tanh(x: Any) -> Any:
    return _activation(x, "tanh")


def add(a: Any, b: Any) -> Any:
    if _should_track(a, b):
        eng = get_active_engine()
        tape = eng.ensure_tape()
        return tape.add(_to_tracked(tape, a), _to_tracked(tape, b))
    return _compute.add(_to_raw(a), _to_raw(b))


def mul(a: Any, b: Any) -> Any:
    if _should_track(a, b):
        eng = get_active_engine()
        tape = eng.ensure_tape()
        return tape.mul(_to_tracked(tape, a), _to_tracked(tape, b))
    return _compute.mul(_to_raw(a), _to_raw(b))


def matmul(a: Any, b: Any) -> Any:
    if _should_track(a, b):
        eng = get_active_engine()
        tape = eng.ensure_tape()
        return tape.matmul(_to_tracked(tape, a), _to_tracked(tape, b))
    return _compute.matmul(_to_raw(a), _to_raw(b))


def softmax(x: Any) -> Any:
    if _should_track(x):
        eng = get_active_engine()
        tape = eng.ensure_tape()
        return tape.softmax(_to_tracked(tape, x))
    return _compute.softmax(_to_raw(x))


def rmsnorm(x: Any, weight: Any, eps: float = 1e-6) -> Any:
    if _should_track(x, weight):
        eng = get_active_engine()
        tape = eng.ensure_tape()
        return tape.rmsnorm(_to_tracked(tape, x), _to_tracked(tape, weight), eps)
    return _compute.rmsnorm(_to_raw(x), _to_raw(weight), eps)


def cross_entropy(logits: Any, targets: Tensor) -> LossValue:
    eng = get_active_engine()
    if _is_tracked(logits):
        tape = eng.ensure_tape()
        loss_val, loss_id = tape.cross_entropy_loss(logits, targets)
        return LossValue(loss_val, loss_id, eng)
    tape = _ag.Tape()
    tl = tape.leaf(logits, requires_grad=False)
    loss_val, loss_id = tape.cross_entropy_loss(tl, targets)
    return LossValue(loss_val, loss_id, eng)


def mse_loss(pred: Any, target: Tensor) -> LossValue:
    eng = get_active_engine()
    if _is_tracked(pred):
        tape = eng.ensure_tape()
        loss_val, loss_id = tape.mse_loss(pred, target)
        return LossValue(loss_val, loss_id, eng)
    tape = _ag.Tape()
    tp = tape.leaf(pred, requires_grad=False)
    loss_val, loss_id = tape.mse_loss(tp, target)
    return LossValue(loss_val, loss_id, eng)


__all__ = [
    "relu",
    "gelu",
    "silu",
    "sigmoid",
    "tanh",
    "add",
    "mul",
    "matmul",
    "softmax",
    "rmsnorm",
    "cross_entropy",
    "mse_loss",
]
