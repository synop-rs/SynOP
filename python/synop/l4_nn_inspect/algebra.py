"""SynOP Layer 1 Algebra (`PrimeField`, `ModRing`, `SO3`, `SE3`, `MorphismSpec`, `AlgebraEngine`)."""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

from synop._core import Tensor, autograd as _ag, compute as _compute

PrimeField = _ag.PrimeField
ModRing = _ag.ModRing
SO3 = _ag.SO3
SE3 = _ag.SE3
MorphismSpec = _ag.MorphismSpec


class AlgebraEngine:
    """Pre-execution algebraic engine for morphism verification, Lie/affine folding, and equivariance."""

    @staticmethod
    def verify_composition(chain: Sequence[Any]) -> dict[str, Any]:
        """Checks domain/codomain compatibility across a chain of `MorphismSpec`."""
        return dict(_ag.py_verify_composition(list(chain)))

    @staticmethod
    def fold_so3_chain(rotations: Sequence[Any]) -> Any:
        """Folds `[R_1, ..., R_n]` into `R_n ... R_1`."""
        return _ag.py_fold_so3_chain(list(rotations))

    @staticmethod
    def fold_se3_chain(transforms: Sequence[Any]) -> Any:
        """Folds `[T_1, ..., T_n]` into `T_n ... T_1`."""
        return _ag.py_fold_se3_chain(list(transforms))

    @staticmethod
    def check_so3_equivariance(
        fn: Callable[[list[float]], list[float]],
        x: Sequence[float],
        omegas: Sequence[Sequence[float]],
        *,
        tol: float = 1e-6,
    ) -> dict[str, Any]:
        """Empirically checks `||fn(R·x) - R·fn(x)||_2 <= tol` over `SO3.exp_map(omega)` probes."""
        x3 = [float(v) for v in x]
        fx = [float(v) for v in fn(x3)]
        max_err = 0.0
        for omega in omegas:
            rot = SO3.exp_map([float(w) for w in omega])
            lhs = [float(v) for v in fn(list(rot.act(x3)))]
            rhs = list(rot.act(fx))
            err = math.sqrt(sum((a - b) ** 2 for a, b in zip(lhs, rhs)))
            if err > max_err:
                max_err = err
        return {
            "max_error": max_err,
            "is_equivariant": max_err <= tol,
            "num_trials": len(omegas),
        }

    @staticmethod
    def fold_sequential_linears(seq: Any) -> Any:
        """Algebraically folds consecutive `nn.Linear` layers in a `Sequential` container:
        `W2 (W1 x + b1) + b2 = (W2 W1) x + (W2 b1 + b2)`.
        """
        from synop.l4_nn_inspect._nn_module import Linear, Sequential

        layers = list(seq)
        out_layers: list[Any] = []
        i = 0
        while i < len(layers):
            cur = layers[i]
            if isinstance(cur, Linear):
                w_acc = cur.weight  # [out1, in1]
                b_acc = cur.bias    # [out1] or None
                in_f = cur.in_features
                out_f = cur.out_features
                j = i + 1
                while j < len(layers) and isinstance(layers[j], Linear):
                    nxt = layers[j]
                    w2 = nxt.weight  # [out2, out1]
                    b2 = nxt.bias
                    # W_fused = W2 @ W_acc -> [out2, in1]
                    w_acc = _compute.matmul(w2, w_acc)
                    # b_fused = W2 @ b_acc + b2
                    if b_acc is not None:
                        b_col = b_acc.reshape([out_f, 1])
                        wb = _compute.matmul(w2, b_col).reshape([nxt.out_features])
                        b_acc = _compute.add(wb, b2) if b2 is not None else wb
                    else:
                        b_acc = b2
                    out_f = nxt.out_features
                    j += 1
                if j > i + 1:
                    fused = Linear(in_f, out_f, bias=(b_acc is not None))
                    fused.set_weight(w_acc)
                    if b_acc is not None:
                        fused.set_bias(b_acc)
                    out_layers.append(fused)
                else:
                    out_layers.append(cur)
                i = j
            else:
                out_layers.append(cur)
                i += 1
        return Sequential(*out_layers)


__all__ = [
    "PrimeField",
    "ModRing",
    "SO3",
    "SE3",
    "MorphismSpec",
    "AlgebraEngine",
]
