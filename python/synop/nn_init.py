"""PyTorch-compatible weight initialization (`synop.nn.init`, all 15 standard functions)."""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple
from synop import _nd as _syn

from synop.ops._common import _from_np, _tensor_device, _to_np


def _assign_tensor(target: Any, arr: _syn.ndarray) -> Any:
    """Writes initialized array back into a `Parameter` (in-place via `set_data`) or returns a new `Tensor`."""
    dev = _tensor_device(target.data if hasattr(target, "data") and hasattr(target, "set_data") else target)
    orig = _to_np(target.data if hasattr(target, "data") and hasattr(target, "set_data") else target)
    out_dtype = orig.dtype if _syn.issubdtype(orig.dtype, _syn.floating) else _syn.float32
    t = _from_np(arr.astype(out_dtype, copy=False), device=dev)
    if hasattr(target, "set_data"):
        target.set_data(t)
        return target
    return t


def _shape_of(tensor: Any) -> Tuple[int, ...]:
    t = tensor.data if hasattr(tensor, "data") and hasattr(tensor, "set_data") else tensor
    if hasattr(t, "shape"):
        return tuple(int(s) for s in t.shape)
    return tuple(int(s) for s in _to_np(t).shape)


def _calculate_fan_in_and_fan_out(tensor: Any) -> Tuple[int, int]:
    shape = _shape_of(tensor)
    if len(shape) < 2:
        raise ValueError("Fan in and fan out can not be computed for tensor with fewer than 2 dimensions")
    num_input_fmaps = shape[1]
    num_output_fmaps = shape[0]
    receptive_field_size = 1
    for s in shape[2:]:
        receptive_field_size *= s
    return num_input_fmaps * receptive_field_size, num_output_fmaps * receptive_field_size


def calculate_gain(nonlinearity: str, param: Optional[float] = None) -> float:
    """Matches `torch.nn.init.calculate_gain`."""
    linear_fns = (
        "linear",
        "conv1d",
        "conv2d",
        "conv3d",
        "conv_transpose1d",
        "conv_transpose2d",
        "conv_transpose3d",
    )
    if nonlinearity in linear_fns or nonlinearity == "sigmoid":
        return 1.0
    if nonlinearity == "tanh":
        return 5.0 / 3.0
    if nonlinearity == "relu":
        return math.sqrt(2.0)
    if nonlinearity == "leaky_relu":
        neg_slope = 0.01 if param is None else float(param)
        return math.sqrt(2.0 / (1.0 + neg_slope * neg_slope))
    if nonlinearity == "selu":
        return 3.0 / 4.0
    raise ValueError(f"Unsupported nonlinearity {nonlinearity}")


def uniform_(tensor: Any, a: float = 0.0, b: float = 1.0, generator: Optional[_syn.random.Generator] = None):
    rng = generator if generator is not None else _syn.random.default_rng()
    arr = rng.uniform(float(a), float(b), size=_shape_of(tensor))
    return _assign_tensor(tensor, arr)


def normal_(tensor: Any, mean: float = 0.0, std: float = 1.0, generator: Optional[_syn.random.Generator] = None):
    rng = generator if generator is not None else _syn.random.default_rng()
    arr = rng.normal(float(mean), float(std), size=_shape_of(tensor))
    return _assign_tensor(tensor, arr)


def trunc_normal_(
    tensor: Any,
    mean: float = 0.0,
    std: float = 1.0,
    a: float = -2.0,
    b: float = 2.0,
    generator: Optional[_syn.random.Generator] = None,
):
    """Inverse-CDF truncated normal matching `torch.nn.init.trunc_normal_`."""
    rng = generator if generator is not None else _syn.random.default_rng()
    shape = _shape_of(tensor)
    n = int(_syn.prod(shape)) if shape else 1
    out = _syn.empty(n, dtype=_syn.float64)
    filled = 0
    while filled < n:
        batch = rng.normal(float(mean), float(std), size=max(n - filled, 64) * 2)
        valid = batch[(batch >= float(a)) & (batch <= float(b))]
        take = min(valid.size, n - filled)
        out[filled : filled + take] = valid[:take]
        filled += take
    return _assign_tensor(tensor, out.reshape(shape))


def constant_(tensor: Any, val: float):
    arr = _syn.full(_shape_of(tensor), float(val), dtype=_syn.float64)
    return _assign_tensor(tensor, arr)


def ones_(tensor: Any):
    return constant_(tensor, 1.0)


def zeros_(tensor: Any):
    return constant_(tensor, 0.0)


def eye_(tensor: Any):
    shape = _shape_of(tensor)
    if len(shape) != 2:
        raise ValueError("Only 2D tensors are supported for eye_")
    return _assign_tensor(tensor, _syn.eye(shape[0], shape[1], dtype=_syn.float64))


def dirac_(tensor: Any, groups: int = 1):
    shape = _shape_of(tensor)
    if len(shape) not in (3, 4, 5):
        raise ValueError("Only 3D, 4D, or 5D tensors are supported for dirac_")
    out = _syn.zeros(shape, dtype=_syn.float64)
    g = int(groups)
    out_ch_per_g = shape[0] // g
    in_ch = shape[1]
    min_dim = min(out_ch_per_g, in_ch)
    centers = tuple(s // 2 for s in shape[2:])
    for grp in range(g):
        for d in range(min_dim):
            out[(grp * out_ch_per_g + d, d) + centers] = 1.0
    return _assign_tensor(tensor, out)


def xavier_uniform_(tensor: Any, gain: float = 1.0, generator: Optional[_syn.random.Generator] = None):
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    std = float(gain) * math.sqrt(2.0 / float(fan_in + fan_out))
    a = math.sqrt(3.0) * std
    return uniform_(tensor, -a, a, generator=generator)


def xavier_normal_(tensor: Any, gain: float = 1.0, generator: Optional[_syn.random.Generator] = None):
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    std = float(gain) * math.sqrt(2.0 / float(fan_in + fan_out))
    return normal_(tensor, 0.0, std, generator=generator)


def kaiming_uniform_(
    tensor: Any,
    a: float = 0.0,
    mode: str = "fan_in",
    nonlinearity: str = "leaky_relu",
    generator: Optional[_syn.random.Generator] = None,
):
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    fan = fan_in if mode == "fan_in" else fan_out
    gain = calculate_gain(nonlinearity, a)
    std = gain / math.sqrt(float(fan))
    bound = math.sqrt(3.0) * std
    return uniform_(tensor, -bound, bound, generator=generator)


def kaiming_normal_(
    tensor: Any,
    a: float = 0.0,
    mode: str = "fan_in",
    nonlinearity: str = "leaky_relu",
    generator: Optional[_syn.random.Generator] = None,
):
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    fan = fan_in if mode == "fan_in" else fan_out
    gain = calculate_gain(nonlinearity, a)
    std = gain / math.sqrt(float(fan))
    return normal_(tensor, 0.0, std, generator=generator)


def orthogonal_(tensor: Any, gain: float = 1.0, generator: Optional[_syn.random.Generator] = None):
    """Orthogonal matrix initialization backed by SynOP Layer 2 Rust Householder QR (`synop.linalg.qr`)."""
    from synop import linalg as _slinalg

    shape = _shape_of(tensor)
    if len(shape) < 2:
        raise ValueError("Only tensors with 2 or more dimensions are supported for orthogonal_")
    rows = shape[0]
    cols = int(_syn.prod(shape[1:]))
    rng = generator if generator is not None else _syn.random.default_rng()
    flattened = rng.normal(0.0, 1.0, size=(rows, cols)).astype(_syn.float32)
    if rows < cols:
        flattened = flattened.T
    q_t, r_t = _slinalg.qr(_from_np(flattened))
    q = _to_np(q_t, dtype=_syn.float64)
    r = _to_np(r_t, dtype=_syn.float64)
    d = _syn.diag(r)
    ph = _syn.sign(d)
    ph[ph == 0] = 1.0
    q = q * ph
    if rows < cols:
        q = q.T
    return _assign_tensor(tensor, (q * float(gain)).reshape(shape))


def sparse_(tensor: Any, sparsity: float, std: float = 0.01, generator: Optional[_syn.random.Generator] = None):
    shape = _shape_of(tensor)
    if len(shape) != 2:
        raise ValueError("Only 2D tensors are supported for sparse_")
    rows, cols = shape
    rng = generator if generator is not None else _syn.random.default_rng()
    arr = rng.normal(0.0, float(std), size=(rows, cols))
    num_zeros = int(math.ceil(float(sparsity) * rows))
    for col in range(cols):
        zero_idx = rng.choice(rows, size=min(num_zeros, rows), replace=False)
        arr[zero_idx, col] = 0.0
    return _assign_tensor(tensor, arr)


__all__ = [
    "calculate_gain",
    "uniform_",
    "normal_",
    "trunc_normal_",
    "constant_",
    "ones_",
    "zeros_",
    "eye_",
    "dirac_",
    "xavier_uniform_",
    "xavier_normal_",
    "kaiming_uniform_",
    "kaiming_normal_",
    "orthogonal_",
    "sparse_",
]
