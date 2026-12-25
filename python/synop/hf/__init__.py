"""Modular Universal HuggingFace & PyTorch Reinterpretation Subpackage (`synop.hf`).

Clean single-responsibility layers (zero model-class hardcoding, zero NumPy):
  - `bridge`            : `ReinterpretationStats` + zero-copy DLPack PyTorch <-> SynOP helpers
  - `ops_core`          : pure-SynOP linear, matmul, embedding, elemwise, activation, reduction kernels
  - `ops_norm_attn`     : pure-SynOP norms, Lp-norm, softmax, Flash GQA SDPA, MultiheadAttention
  - `ops_extended`      : pure-SynOP LSTM/GRU, ConvTranspose1d/2d, FFT, Bernoulli/Multinomial, special math
  - `autograd_nn`       : differentiable Rust autograd bridges for NN layers, norms, pools & CrossEntropy
  - `autograd_math`     : differentiable Rust autograd bridges for math, inplace ops, pad, interpolate & SDPA
  - `dispatch_nn`       : `TorchFunctionMode` handlers for NN/linear/conv/norm/attn/loss ops
  - `dispatch_math`     : `TorchFunctionMode` handlers for activation/math/reduce/scatter/pad/pool ops
  - `dispatch_extended` : `TorchFunctionMode` handlers for RNN/FFT/Linalg/GridSample/rounding/stochastic ops
  - `dispatch`          : `create_synop_dispatch_mode` + prebuilt lookup tables
  - `wrappers`          : pure-SynOP accelerated leaf wrappers & duck-typed structural MLP blocks
  - `leaf_converter`    : `ConversionReport`, 45+ leaf converter & structural block recognizer
  - `reinterpreter`     : `_SynopReinterpretedModule` (`forward`/`generate`/`train`) & `accelerate()`
"""

from __future__ import annotations

from synop.hf.autograd_math import make_autograd_ops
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
    "make_autograd_ops",
]
