"""Backward-compatible facade for `synop.hf.reinterpreter` & `synop.hf.leaf_converter`."""

from __future__ import annotations

from synop.hf.bridge import ReinterpretationStats
from synop.hf.dispatch import create_synop_dispatch_mode
from synop.hf.leaf_converter import ConversionReport
from synop.hf.reinterpreter import _SynopReinterpretedModule, accelerate

__all__ = [
    "ConversionReport",
    "ReinterpretationStats",
    "_SynopReinterpretedModule",
    "accelerate",
    "create_synop_dispatch_mode",
]
