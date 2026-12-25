"""Backward-compatible facade for `synop.hf.autograd_nn` & `synop.hf.autograd_math`."""

from __future__ import annotations

from synop.hf.autograd_math import make_autograd_ops, make_math_autograd_ops
from synop.hf.autograd_nn import make_nn_autograd_ops

__all__ = [
    "make_autograd_ops",
    "make_math_autograd_ops",
    "make_nn_autograd_ops",
]
