"""Complete PyTorch-compatible `nn` containers, layers, norms, activations, RNNs, Transformer blocks, and `nn.utils`."""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union
from synop.l3_tensor_math import _nd as _syn

from synop._core import Tensor, autograd as _ag, compute as _compute
from synop.l4_nn_inspect._nn_module import Linear, Module, MultiheadAttention, Parameter, TransformerEncoderLayer
from synop.l3_tensor_math.engine import get_active_engine
from synop.l3_tensor_math.ops._common import _from_np, _normalize_dim, _tensor_device, _to_np, _wrap_like
from synop.l3_tensor_math.ops.signal_vision import adaptive_avg_pool, adaptive_max_pool

_TrackedTensor = _ag.TrackedTensor


def _np_to_param(arr: _syn.ndarray, requires_grad: bool = True) -> Parameter:
    return Parameter(_from_np(arr.astype(_syn.float32, copy=False)), requires_grad=requires_grad)


def _sigmoid_np(x: _syn.ndarray) -> _syn.ndarray:
    return 1.0 / (1.0 + _syn.exp(-_syn.clip(x, -60.0, 60.0)))


# ---------------------------------------------------------------------------
# 1. Containers & Identity (5)
# ---------------------------------------------------------------------------


class Identity(Module):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__()

    def forward(self, x: Any) -> Any:
        return x


class ModuleList(Module):
    def __init__(self, modules: Optional[Iterable[Module]] = None) -> None:
        super().__init__()
        self._items: List[Module] = []
        if modules is not None:
            self.extend(modules)

    def append(self, module: Module) -> "ModuleList":
        idx = len(self._items)
        self._items.append(module)
        setattr(self, str(idx), module)
        return self

    def extend(self, modules: Iterable[Module]) -> "ModuleList":
        for m in modules:
            self.append(m)
        return self

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> Module:
        return self._items[idx]

    def __iter__(self) -> Iterator[Module]:
        return iter(self._items)


class ModuleDict(Module):
    def __init__(self, modules: Optional[Dict[str, Module]] = None) -> None:
        super().__init__()
        self._dict: Dict[str, Module] = {}
        if modules is not None:
            for k, v in modules.items():
                self[k] = v

    def __getitem__(self, key: str) -> Module:
        return self._dict[key]

    def __setitem__(self, key: str, module: Module) -> None:
        self._dict[key] = module
        setattr(self, key, module)

    def __len__(self) -> int:
        return len(self._dict)

    def __iter__(self) -> Iterator[str]:
        return iter(self._dict)

    def keys(self):
        return self._dict.keys()

    def values(self):
        return self._dict.values()

    def items(self):
        return self._dict.items()


class ParameterList(Module):
    def __init__(self, values: Optional[Iterable[Parameter]] = None) -> None:
        super().__init__()
        self._items: List[Parameter] = []
        if values is not None:
            self.extend(values)

    def append(self, param: Parameter) -> "ParameterList":
        idx = len(self._items)
        self._items.append(param)
        setattr(self, str(idx), param)
        return self

    def extend(self, values: Iterable[Parameter]) -> "ParameterList":
        for p in values:
            self.append(p)
        return self

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> Parameter:
        return self._items[idx]

    def __iter__(self) -> Iterator[Parameter]:
        return iter(self._items)


class ParameterDict(Module):
    def __init__(self, parameters: Optional[Dict[str, Parameter]] = None) -> None:
        super().__init__()
        self._dict: Dict[str, Parameter] = {}
        if parameters is not None:
            for k, v in parameters.items():
                self[k] = v

    def __getitem__(self, key: str) -> Parameter:
        return self._dict[key]

    def __setitem__(self, key: str, param: Parameter) -> None:
        self._dict[key] = param
        setattr(self, key, param)

    def __len__(self) -> int:
        return len(self._dict)

    def __iter__(self) -> Iterator[str]:
        return iter(self._dict)

    def keys(self):
        return self._dict.keys()

    def values(self):
        return self._dict.values()

    def items(self):
        return self._dict.items()


# ---------------------------------------------------------------------------
# 2. Linear / Bilinear / EmbeddingBag (3)
# ---------------------------------------------------------------------------


class Bilinear(Module):
    def __init__(self, in1_features: int, in2_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in1_features = int(in1_features)
        self.in2_features = int(in2_features)
        self.out_features = int(out_features)
        bound = 1.0 / math.sqrt(max(self.in1_features, 1))
        rng = _syn.random.default_rng()
        self.weight = _np_to_param(rng.uniform(-bound, bound, size=(self.out_features, self.in1_features, self.in2_features)))
        self.bias = _np_to_param(rng.uniform(-bound, bound, size=(self.out_features,))) if bias else None

    def forward(self, input1: Any, input2: Any):
        x1 = _to_np(input1, dtype=_syn.float64)
        x2 = _to_np(input2, dtype=_syn.float64)
        w = _to_np(self.weight.data, dtype=_syn.float64)
        out = _syn.einsum("...i,oij,...j->...o", x1, w, x2)
        if self.bias is not None:
            out = out + _to_np(self.bias.data, dtype=_syn.float64)
        return _from_np(out.astype(_syn.float32), device=_tensor_device(input1))


class LazyLinear(Module):
    def __init__(self, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.out_features = int(out_features)
        self._use_bias = bool(bias)
        self._linear: Optional[Linear] = None

    def forward(self, x: Any):
        if self._linear is None:
            in_features = int(_to_np(x).shape[-1])
            self._linear = Linear(in_features, self.out_features, bias=self._use_bias)
        return self._linear(x)


class EmbeddingBag(Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, mode: str = "mean") -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.mode = mode
        rng = _syn.random.default_rng()
        self.weight = _np_to_param(rng.normal(0.0, 1.0, size=(self.num_embeddings, self.embedding_dim)))

    def forward(self, input: Any, offsets: Any = None, per_sample_weights: Any = None):
        w = _to_np(self.weight.data, dtype=_syn.float64)
        idx = _to_np(input).astype(_syn.int64)
        if idx.ndim == 2:
            gathered = w[idx]  # [B, L, D]
            if per_sample_weights is not None:
                pw = _to_np(per_sample_weights, dtype=_syn.float64)[..., None]
                gathered = gathered * pw
            if self.mode == "sum":
                out = _syn.sum(gathered, axis=1)
            elif self.mode == "mean":
                out = _syn.mean(gathered, axis=1)
            elif self.mode == "max":
                out = _syn.max(gathered, axis=1)
            else:
                raise ValueError(f"Unsupported mode: {self.mode}")
            return _from_np(out.astype(_syn.float32), device=_tensor_device(input))
        # 1D input + offsets
        offs = _to_np(offsets).astype(_syn.int64) if offsets is not None else _syn.array([0], dtype=_syn.int64)
        pw = _to_np(per_sample_weights, dtype=_syn.float64) if per_sample_weights is not None else None
        bags = []
        for i in range(offs.size):
            s = int(offs[i])
            e = int(offs[i + 1]) if i + 1 < offs.size else idx.size
            seg = w[idx[s:e]]
            if pw is not None:
                seg = seg * pw[s:e, None]
            if seg.shape[0] == 0:
                bags.append(_syn.zeros((self.embedding_dim,), dtype=_syn.float64))
            elif self.mode == "sum":
                bags.append(_syn.sum(seg, axis=0))
            elif self.mode == "mean":
                bags.append(_syn.mean(seg, axis=0))
            elif self.mode == "max":
                bags.append(_syn.max(seg, axis=0))
            else:
                raise ValueError(f"Unsupported mode: {self.mode}")
        return _from_np(_syn.stack(bags, axis=0).astype(_syn.float32), device=_tensor_device(input))


# ---------------------------------------------------------------------------
# 3. Norms (5)
# ---------------------------------------------------------------------------


class BatchNorm3d(Module):
    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1, affine: bool = True) -> None:
        super().__init__()
        self.num_features = int(num_features)
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.affine = bool(affine)
        self.weight = _np_to_param(_syn.ones(self.num_features)) if affine else None
        self.bias = _np_to_param(_syn.zeros(self.num_features)) if affine else None
        self.running_mean = _syn.zeros(self.num_features, dtype=_syn.float64)
        self.running_var = _syn.ones(self.num_features, dtype=_syn.float64)

    def forward(self, x: Any):
        arr = _to_np(x, dtype=_syn.float64)
        axes = (0, 2, 3, 4)
        if self.training:
            mean = arr.mean(axis=axes)
            var = arr.var(axis=axes)
            n = arr.size // arr.shape[1]
            unbiased_var = var * n / max(n - 1, 1)
            self.running_mean = (1.0 - self.momentum) * self.running_mean + self.momentum * mean
            self.running_var = (1.0 - self.momentum) * self.running_var + self.momentum * unbiased_var
        else:
            mean = self.running_mean
            var = self.running_var
        out = (arr - mean[None, :, None, None, None]) / _syn.sqrt(var[None, :, None, None, None] + self.eps)
        if self.affine:
            out = out * _to_np(self.weight.data, dtype=_syn.float64)[None, :, None, None, None] + _to_np(self.bias.data, dtype=_syn.float64)[None, :, None, None, None]
        return _from_np(out.astype(_syn.float32), device=_tensor_device(x))


class SyncBatchNorm(BatchNorm3d):
    """Synchronized BatchNorm supporting 2D/3D/4D/5D inputs (falls back to local stats on single rank)."""

    def forward(self, x: Any):
        arr = _to_np(x, dtype=_syn.float64)
        axes = tuple(i for i in range(arr.ndim) if i != 1)
        shape = [1] * arr.ndim
        shape[1] = arr.shape[1]
        if self.training:
            mean = arr.mean(axis=axes)
            var = arr.var(axis=axes)
            self.running_mean = (1.0 - self.momentum) * self.running_mean + self.momentum * mean
            self.running_var = (1.0 - self.momentum) * self.running_var + self.momentum * var
        else:
            mean = self.running_mean
            var = self.running_var
        out = (arr - mean.reshape(shape)) / _syn.sqrt(var.reshape(shape) + self.eps)
        if self.affine:
            out = out * _to_np(self.weight.data, dtype=_syn.float64).reshape(shape) + _to_np(self.bias.data, dtype=_syn.float64).reshape(shape)
        return _from_np(out.astype(_syn.float32), device=_tensor_device(x))


class _InstanceNormNd(Module):
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = False) -> None:
        super().__init__()
        self.num_features = int(num_features)
        self.eps = float(eps)
        self.affine = bool(affine)
        self.weight = _np_to_param(_syn.ones(self.num_features)) if affine else None
        self.bias = _np_to_param(_syn.zeros(self.num_features)) if affine else None

    def forward(self, x: Any):
        arr = _to_np(x, dtype=_syn.float64)
        axes = tuple(range(2, arr.ndim))
        mean = arr.mean(axis=axes, keepdims=True)
        var = arr.var(axis=axes, keepdims=True)
        out = (arr - mean) / _syn.sqrt(var + self.eps)
        if self.affine:
            shape = [1] * arr.ndim
            shape[1] = arr.shape[1]
            out = out * _to_np(self.weight.data, dtype=_syn.float64).reshape(shape) + _to_np(self.bias.data, dtype=_syn.float64).reshape(shape)
        return _from_np(out.astype(_syn.float32), device=_tensor_device(x))


class InstanceNorm1d(_InstanceNormNd):
    pass


class InstanceNorm3d(_InstanceNormNd):
    pass


class RMSNorm(Module):
    """PyTorch 2.4+ `torch.nn.RMSNorm`."""

    def __init__(self, normalized_shape: Union[int, Sequence[int]], eps: Optional[float] = None, elementwise_affine: bool = True) -> None:
        super().__init__()
        self.normalized_shape = (int(normalized_shape),) if isinstance(normalized_shape, int) else tuple(int(s) for s in normalized_shape)
        self.eps = float(eps) if eps is not None else float(_syn.finfo(_syn.float32).eps)
        self.elementwise_affine = bool(elementwise_affine)
        self.weight = _np_to_param(_syn.ones(self.normalized_shape)) if elementwise_affine else None

    def forward(self, x: Any):
        if len(self.normalized_shape) == 1 and self.elementwise_affine and self.weight is not None:
            if isinstance(x, _TrackedTensor):
                eng = get_active_engine()
                tape = eng.ensure_tape()
                w_tr = tape.leaf(self.weight.data, requires_grad=self.weight.requires_grad)
                eng.record_param_leaf(self.weight, w_tr)
                return tape.rmsnorm(x, w_tr, float(self.eps))
            if isinstance(x, Tensor):
                return _compute.rmsnorm(x, self.weight.data.to(x.device), float(self.eps))
        arr = _to_np(x, dtype=_syn.float64)
        axes = tuple(range(arr.ndim - len(self.normalized_shape), arr.ndim))
        rms = _syn.sqrt(_syn.mean(arr * arr, axis=axes, keepdims=True) + self.eps)
        out = arr / rms
        if self.elementwise_affine and self.weight is not None:
            out = out * _to_np(self.weight.data, dtype=_syn.float64)
        return _from_np(out.astype(_syn.float32), device=_tensor_device(x))


# ---------------------------------------------------------------------------
# 4. Dropout variants (3)
# ---------------------------------------------------------------------------


class _ChannelDropout(Module):
    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        self.p = float(p)

    def forward(self, x: Any):
        if not self.training or self.p <= 0.0:
            return x
        arr = _to_np(x, dtype=_syn.float32)
        keep = 1.0 - self.p
        mask_shape = arr.shape[:2] + (1,) * (arr.ndim - 2)
        mask = (_syn.random.default_rng().random(mask_shape) < keep).astype(_syn.float32) / max(keep, 1e-12)
        return _wrap_like(arr * mask, x)


class Dropout1d(_ChannelDropout):
    pass


class Dropout3d(_ChannelDropout):
    pass


class AlphaDropout(Module):
    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        self.p = float(p)

    def forward(self, x: Any):
        if not self.training or self.p <= 0.0:
            return x
        arr = _to_np(x, dtype=_syn.float64)
        alpha = -1.7580993408473766
        keep = 1.0 - self.p
        a = (keep + alpha * alpha * keep * self.p) ** -0.5
        b = -a * alpha * self.p
        mask = (_syn.random.default_rng().random(arr.shape) < keep)
        out = a * _syn.where(mask, arr, alpha) + b
        return _from_np(out.astype(_syn.float32), device=_tensor_device(x))


# ---------------------------------------------------------------------------
# 5. Pooling, Padding, Upsample, Unflatten (15)
# ---------------------------------------------------------------------------


def _pool_nd(arr: _syn.ndarray, kernel_size, stride, padding, mode: str, nd: int) -> _syn.ndarray:
    ks = (kernel_size,) * nd if isinstance(kernel_size, int) else tuple(kernel_size)
    st = ks if stride is None else ((stride,) * nd if isinstance(stride, int) else tuple(stride))
    pd = (padding,) * nd if isinstance(padding, int) else tuple(padding)
    if any(p > 0 for p in pd):
        pad_val = -_syn.inf if mode == "max" else 0.0
        pad_width = [(0, 0), (0, 0)] + [(p, p) for p in pd]
        arr = _syn.pad(arr, pad_width, mode="constant", constant_values=pad_val)
    n, c = arr.shape[:2]
    sp = arr.shape[2:]
    out_sp = tuple((sp[i] - ks[i]) // st[i] + 1 for i in range(nd))
    out = _syn.empty((n, c) + out_sp, dtype=arr.dtype)
    if nd == 1:
        for i in range(out_sp[0]):
            sl = arr[:, :, i * st[0] : i * st[0] + ks[0]]
            out[:, :, i] = sl.max(axis=-1) if mode == "max" else sl.mean(axis=-1)
    elif nd == 3:
        for d in range(out_sp[0]):
            for h in range(out_sp[1]):
                for w in range(out_sp[2]):
                    sl = arr[:, :, d * st[0] : d * st[0] + ks[0], h * st[1] : h * st[1] + ks[1], w * st[2] : w * st[2] + ks[2]]
                    out[:, :, d, h, w] = sl.max(axis=(2, 3, 4)) if mode == "max" else sl.mean(axis=(2, 3, 4))
    return out


class MaxPool1d(Module):
    def __init__(self, kernel_size: int, stride: Optional[int] = None, padding: int = 0) -> None:
        super().__init__()
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding

    def forward(self, x: Any):
        return _wrap_like(_pool_nd(_to_np(x), self.kernel_size, self.stride, self.padding, "max", 1), x)


class MaxPool3d(Module):
    def __init__(self, kernel_size, stride=None, padding=0) -> None:
        super().__init__()
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding

    def forward(self, x: Any):
        return _wrap_like(_pool_nd(_to_np(x), self.kernel_size, self.stride, self.padding, "max", 3), x)


class AvgPool1d(Module):
    def __init__(self, kernel_size: int, stride: Optional[int] = None, padding: int = 0) -> None:
        super().__init__()
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding

    def forward(self, x: Any):
        return _wrap_like(_pool_nd(_to_np(x), self.kernel_size, self.stride, self.padding, "avg", 1), x)


class AvgPool3d(Module):
    def __init__(self, kernel_size, stride=None, padding=0) -> None:
        super().__init__()
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding

    def forward(self, x: Any):
        return _wrap_like(_pool_nd(_to_np(x), self.kernel_size, self.stride, self.padding, "avg", 3), x)


class AdaptiveAvgPool1d(Module):
    def __init__(self, output_size: int) -> None:
        super().__init__()
        self.output_size = int(output_size)

    def forward(self, x: Any):
        arr = _to_np(x)
        n, c, l = arr.shape
        out = _syn.empty((n, c, self.output_size), dtype=arr.dtype)
        for i in range(self.output_size):
            s = (i * l) // self.output_size
            e = ((i + 1) * l + self.output_size - 1) // self.output_size
            out[:, :, i] = arr[:, :, s:e].mean(axis=-1)
        return _wrap_like(out, x)


class AdaptiveAvgPool3d(Module):
    def __init__(self, output_size) -> None:
        super().__init__()
        self.output_size = (output_size,) * 3 if isinstance(output_size, int) else tuple(output_size)

    def forward(self, x: Any):
        arr = _to_np(x)
        n, c, d, h, w = arr.shape
        od, oh, ow = self.output_size
        out = _syn.empty((n, c, od, oh, ow), dtype=arr.dtype)
        for i in range(od):
            sd, ed = (i * d) // od, ((i + 1) * d + od - 1) // od
            for j in range(oh):
                sh, eh = (j * h) // oh, ((j + 1) * h + oh - 1) // oh
                for k in range(ow):
                    sw, ew = (k * w) // ow, ((k + 1) * w + ow - 1) // ow
                    out[:, :, i, j, k] = arr[:, :, sd:ed, sh:eh, sw:ew].mean(axis=(2, 3, 4))
        return _wrap_like(out, x)


class AdaptiveMaxPool1d(Module):
    def __init__(self, output_size: int) -> None:
        super().__init__()
        self.output_size = int(output_size)

    def forward(self, x: Any):
        arr = _to_np(x)
        n, c, l = arr.shape
        out = _syn.empty((n, c, self.output_size), dtype=arr.dtype)
        for i in range(self.output_size):
            s = (i * l) // self.output_size
            e = ((i + 1) * l + self.output_size - 1) // self.output_size
            out[:, :, i] = arr[:, :, s:e].max(axis=-1)
        return _wrap_like(out, x)


class AdaptiveMaxPool2d(Module):
    def __init__(self, output_size, return_indices: bool = False) -> None:
        super().__init__()
        self.output_size = output_size
        self.return_indices = return_indices

    def forward(self, x: Any):
        return adaptive_max_pool(x, self.output_size, return_indices=self.return_indices)


class AdaptiveMaxPool3d(Module):
    def __init__(self, output_size) -> None:
        super().__init__()
        self.output_size = (output_size,) * 3 if isinstance(output_size, int) else tuple(output_size)

    def forward(self, x: Any):
        arr = _to_np(x)
        n, c, d, h, w = arr.shape
        od, oh, ow = self.output_size
        out = _syn.empty((n, c, od, oh, ow), dtype=arr.dtype)
        for i in range(od):
            sd, ed = (i * d) // od, ((i + 1) * d + od - 1) // od
            for j in range(oh):
                sh, eh = (j * h) // oh, ((j + 1) * h + oh - 1) // oh
                for k in range(ow):
                    sw, ew = (k * w) // ow, ((k + 1) * w + ow - 1) // ow
                    out[:, :, i, j, k] = arr[:, :, sd:ed, sh:eh, sw:ew].max(axis=(2, 3, 4))
        return _wrap_like(out, x)


class Unflatten(Module):
    def __init__(self, dim: int, unflattened_size: Sequence[int]) -> None:
        super().__init__()
        self.dim = int(dim)
        self.unflattened_size = tuple(int(s) for s in unflattened_size)

    def forward(self, x: Any):
        arr = _to_np(x)
        d = _normalize_dim(self.dim, arr.ndim)
        new_shape = arr.shape[:d] + self.unflattened_size + arr.shape[d + 1 :]
        return _wrap_like(arr.reshape(new_shape), x)


class Upsample(Module):
    def __init__(self, size=None, scale_factor=None, mode: str = "nearest", align_corners: Optional[bool] = None) -> None:
        super().__init__()
        self.size = size
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x: Any):
        arr = _to_np(x, dtype=_syn.float64)
        n, c, h, w = arr.shape
        if self.size is not None:
            oh, ow = (self.size, self.size) if isinstance(self.size, int) else tuple(self.size)
        else:
            sf = (self.scale_factor, self.scale_factor) if isinstance(self.scale_factor, (int, float)) else tuple(self.scale_factor)
            oh, ow = int(h * sf[0]), int(w * sf[1])
        if self.mode == "nearest":
            yi = _syn.minimum((_syn.arange(oh) * h) // oh, h - 1)
            xi = _syn.minimum((_syn.arange(ow) * w) // ow, w - 1)
            out = arr[:, :, yi[:, None], xi[None, :]]
        elif self.mode == "bilinear":
            ac = bool(self.align_corners) if self.align_corners is not None else False
            if ac and oh > 1:
                ys = _syn.linspace(0, h - 1, oh)
            else:
                ys = _syn.clip((_syn.arange(oh) + 0.5) * (h / oh) - 0.5, 0.0, h - 1.0)
            if ac and ow > 1:
                xs = _syn.linspace(0, w - 1, ow)
            else:
                xs = _syn.clip((_syn.arange(ow) + 0.5) * (w / ow) - 0.5, 0.0, w - 1.0)
            y0 = _syn.floor(ys).astype(_syn.int64)
            x0 = _syn.floor(xs).astype(_syn.int64)
            y1 = _syn.minimum(y0 + 1, h - 1)
            x1 = _syn.minimum(x0 + 1, w - 1)
            wy = (ys - y0)[:, None]
            wx = (xs - x0)[None, :]
            out = (
                arr[:, :, y0[:, None], x0[None, :]] * (1 - wy) * (1 - wx)
                + arr[:, :, y0[:, None], x1[None, :]] * (1 - wy) * wx
                + arr[:, :, y1[:, None], x0[None, :]] * wy * (1 - wx)
                + arr[:, :, y1[:, None], x1[None, :]] * wy * wx
            )
        else:
            raise ValueError(f"Unsupported Upsample mode: {self.mode}")
        return _from_np(out.astype(_syn.float32), device=_tensor_device(x))


def _pad_tuple_2d(padding) -> Tuple[int, int, int, int]:
    if isinstance(padding, int):
        return (padding, padding, padding, padding)
    return tuple(int(p) for p in padding)


class ConstantPad2d(Module):
    def __init__(self, padding, value: float) -> None:
        super().__init__()
        self.padding = _pad_tuple_2d(padding)
        self.value = float(value)

    def forward(self, x: Any):
        l, r, t, b = self.padding
        arr = _to_np(x)
        pw = [(0, 0)] * (arr.ndim - 2) + [(t, b), (l, r)]
        return _wrap_like(_syn.pad(arr, pw, mode="constant", constant_values=self.value), x)


class ZeroPad2d(ConstantPad2d):
    def __init__(self, padding) -> None:
        super().__init__(padding, 0.0)


class ReflectionPad2d(Module):
    def __init__(self, padding) -> None:
        super().__init__()
        self.padding = _pad_tuple_2d(padding)

    def forward(self, x: Any):
        l, r, t, b = self.padding
        arr = _to_np(x)
        pw = [(0, 0)] * (arr.ndim - 2) + [(t, b), (l, r)]
        return _wrap_like(_syn.pad(arr, pw, mode="reflect"), x)


class ReplicationPad2d(Module):
    def __init__(self, padding) -> None:
        super().__init__()
        self.padding = _pad_tuple_2d(padding)

    def forward(self, x: Any):
        l, r, t, b = self.padding
        arr = _to_np(x)
        pw = [(0, 0)] * (arr.ndim - 2) + [(t, b), (l, r)]
        return _wrap_like(_syn.pad(arr, pw, mode="edge"), x)


# ---------------------------------------------------------------------------
# 6. Activations (15)
# ---------------------------------------------------------------------------


class ReLU6(Module):
    def forward(self, x: Any):
        if isinstance(x, _TrackedTensor):
            return get_active_engine().ensure_tape().clamp(x, 0.0, 6.0)
        return _wrap_like(_syn.clip(_to_np(x), 0.0, 6.0), x)


class LeakyReLU(Module):
    def __init__(self, negative_slope: float = 0.01) -> None:
        super().__init__()
        self.negative_slope = float(negative_slope)

    def forward(self, x: Any):
        if isinstance(x, _TrackedTensor):
            tape = get_active_engine().ensure_tape()
            pos = tape.relu(x)
            neg = tape.scale(tape.neg(tape.relu(tape.neg(x))), self.negative_slope)
            return tape.add(pos, neg)
        a = _to_np(x)
        return _wrap_like(_syn.where(a >= 0, a, a * self.negative_slope).astype(a.dtype), x)


class ELU(Module):
    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        self.alpha = float(alpha)

    def forward(self, x: Any):
        if isinstance(x, _TrackedTensor):
            tape = get_active_engine().ensure_tape()
            pos = tape.relu(x)
            neg_x = tape.neg(tape.relu(tape.neg(x)))
            ones = tape.leaf(Tensor.ones(list(x.tensor().shape)), requires_grad=False)
            neg = tape.scale(tape.sub(tape.exp(neg_x), ones), self.alpha)
            return tape.add(pos, neg)
        a = _to_np(x, dtype=_syn.float64)
        return _from_np(_syn.where(a > 0, a, self.alpha * (_syn.exp(_syn.minimum(a, 0.0)) - 1.0)).astype(_syn.float32), device=_tensor_device(x))


class SELU(Module):
    def forward(self, x: Any):
        alpha = 1.6732632423543772
        scale = 1.0507009873554805
        if isinstance(x, _TrackedTensor):
            tape = get_active_engine().ensure_tape()
            pos = tape.relu(x)
            neg_x = tape.neg(tape.relu(tape.neg(x)))
            ones = tape.leaf(Tensor.ones(list(x.tensor().shape)), requires_grad=False)
            neg = tape.scale(tape.sub(tape.exp(neg_x), ones), alpha)
            return tape.scale(tape.add(pos, neg), scale)
        a = _to_np(x, dtype=_syn.float64)
        out = scale * _syn.where(a > 0, a, alpha * (_syn.exp(_syn.minimum(a, 0.0)) - 1.0))
        return _from_np(out.astype(_syn.float32), device=_tensor_device(x))


class CELU(Module):
    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        self.alpha = float(alpha)

    def forward(self, x: Any):
        if isinstance(x, _TrackedTensor):
            tape = get_active_engine().ensure_tape()
            pos = tape.relu(x)
            neg_x = tape.scale(tape.neg(tape.relu(tape.neg(x))), 1.0 / self.alpha)
            ones = tape.leaf(Tensor.ones(list(x.tensor().shape)), requires_grad=False)
            neg = tape.scale(tape.sub(tape.exp(neg_x), ones), self.alpha)
            return tape.add(pos, neg)
        a = _to_np(x, dtype=_syn.float64)
        out = _syn.maximum(0.0, a) + _syn.minimum(0.0, self.alpha * (_syn.exp(_syn.minimum(a / self.alpha, 0.0)) - 1.0))
        return _from_np(out.astype(_syn.float32), device=_tensor_device(x))


class Mish(Module):
    def forward(self, x: Any):
        if isinstance(x, _TrackedTensor):
            tape = get_active_engine().ensure_tape()
            ones = tape.leaf(Tensor.ones(list(x.tensor().shape)), requires_grad=False)
            # softplus(x) = relu(x) + log(1 + exp(-|x|))
            sp = tape.add(tape.relu(x), tape.log(tape.add(ones, tape.exp(tape.neg(tape.abs(x))))))
            return tape.mul(x, tape.tanh(sp))
        a = _to_np(x, dtype=_syn.float64)
        sp = _syn.log1p(_syn.exp(-_syn.abs(a))) + _syn.maximum(a, 0.0)
        return _from_np((a * _syn.tanh(sp)).astype(_syn.float32), device=_tensor_device(x))


class Hardswish(Module):
    def forward(self, x: Any):
        if isinstance(x, _TrackedTensor):
            tape = get_active_engine().ensure_tape()
            three = tape.leaf(_from_np(_syn.full(list(x.tensor().shape), 3.0, dtype=_syn.float32)), requires_grad=False)
            gate = tape.scale(tape.clamp(tape.add(x, three), 0.0, 6.0), 1.0 / 6.0)
            return tape.mul(x, gate)
        a = _to_np(x, dtype=_syn.float64)
        out = a * _syn.clip(a + 3.0, 0.0, 6.0) / 6.0
        return _from_np(out.astype(_syn.float32), device=_tensor_device(x))


class Hardsigmoid(Module):
    def forward(self, x: Any):
        if isinstance(x, _TrackedTensor):
            tape = get_active_engine().ensure_tape()
            three = tape.leaf(_from_np(_syn.full(list(x.tensor().shape), 3.0, dtype=_syn.float32)), requires_grad=False)
            return tape.scale(tape.clamp(tape.add(x, three), 0.0, 6.0), 1.0 / 6.0)
        a = _to_np(x, dtype=_syn.float64)
        return _from_np((_syn.clip(a + 3.0, 0.0, 6.0) / 6.0).astype(_syn.float32), device=_tensor_device(x))


class Hardtanh(Module):
    def __init__(self, min_val: float = -1.0, max_val: float = 1.0) -> None:
        super().__init__()
        self.min_val = float(min_val)
        self.max_val = float(max_val)

    def forward(self, x: Any):
        if isinstance(x, _TrackedTensor):
            return get_active_engine().ensure_tape().clamp(x, self.min_val, self.max_val)
        return _wrap_like(_syn.clip(_to_np(x), self.min_val, self.max_val), x)


class Softmax(Module):
    def __init__(self, dim: int = -1) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, x: Any):
        if isinstance(x, _TrackedTensor) and self.dim == -1:
            return get_active_engine().ensure_tape().softmax(x)
        if isinstance(x, Tensor) and (self.dim == -1 or self.dim == len(x.shape) - 1):
            return _compute.softmax(x)
        a = _to_np(x, dtype=_syn.float64)
        d = _normalize_dim(self.dim, a.ndim)
        m = _syn.max(a, axis=d, keepdims=True)
        e = _syn.exp(a - m)
        return _from_np((e / _syn.sum(e, axis=d, keepdims=True)).astype(_syn.float32), device=_tensor_device(x))


class LogSoftmax(Module):
    def __init__(self, dim: int = -1) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, x: Any):
        if isinstance(x, _TrackedTensor) and self.dim == -1:
            return get_active_engine().ensure_tape().log_softmax(x)
        if isinstance(x, Tensor) and (self.dim == -1 or self.dim == len(x.shape) - 1):
            return _compute.log_softmax(x)
        a = _to_np(x, dtype=_syn.float64)
        d = _normalize_dim(self.dim, a.ndim)
        m = _syn.max(a, axis=d, keepdims=True)
        out = (a - m) - _syn.log(_syn.sum(_syn.exp(a - m), axis=d, keepdims=True))
        return _from_np(out.astype(_syn.float32), device=_tensor_device(x))


class Softplus(Module):
    def __init__(self, beta: float = 1.0, threshold: float = 20.0) -> None:
        super().__init__()
        self.beta = float(beta)
        self.threshold = float(threshold)

    def forward(self, x: Any):
        if isinstance(x, _TrackedTensor):
            tape = get_active_engine().ensure_tape()
            bx = tape.scale(x, self.beta) if self.beta != 1.0 else x
            ones = tape.leaf(Tensor.ones(list(x.tensor().shape)), requires_grad=False)
            sp = tape.add(tape.relu(bx), tape.log(tape.add(ones, tape.exp(tape.neg(tape.abs(bx))))))
            return tape.scale(sp, 1.0 / self.beta) if self.beta != 1.0 else sp
        a = _to_np(x, dtype=_syn.float64)
        bx = self.beta * a
        out = _syn.where(bx > self.threshold, a, _syn.log1p(_syn.exp(_syn.minimum(bx, self.threshold))) / self.beta)
        return _from_np(out.astype(_syn.float32), device=_tensor_device(x))


class Softsign(Module):
    def forward(self, x: Any):
        if isinstance(x, _TrackedTensor):
            tape = get_active_engine().ensure_tape()
            ones = tape.leaf(Tensor.ones(list(x.tensor().shape)), requires_grad=False)
            return tape.div(x, tape.add(ones, tape.abs(x)))
        a = _to_np(x, dtype=_syn.float64)
        return _from_np((a / (1.0 + _syn.abs(a))).astype(_syn.float32), device=_tensor_device(x))


class GLU(Module):
    def __init__(self, dim: int = -1) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, x: Any):
        a = _to_np(x, dtype=_syn.float64)
        d = _normalize_dim(self.dim, a.ndim)
        first, second = _syn.split(a, 2, axis=d)
        return _from_np((first * _sigmoid_np(second)).astype(_syn.float32), device=_tensor_device(x))


class Threshold(Module):
    def __init__(self, threshold: float, value: float) -> None:
        super().__init__()
        self.threshold = float(threshold)
        self.value = float(value)

    def forward(self, x: Any):
        a = _to_np(x)
        return _wrap_like(_syn.where(a > self.threshold, a, self.value).astype(a.dtype), x)


# ---------------------------------------------------------------------------
# 7. Recurrent Cells & Modules: RNN, LSTM, GRU (6)
# ---------------------------------------------------------------------------


class RNNCell(Module):
    def __init__(self, input_size: int, hidden_size: int, bias: bool = True, nonlinearity: str = "tanh") -> None:
        super().__init__()
        self.input_size, self.hidden_size, self.nonlinearity = int(input_size), int(hidden_size), nonlinearity
        k = 1.0 / math.sqrt(max(self.hidden_size, 1))
        rng = _syn.random.default_rng()
        self.weight_ih = _np_to_param(rng.uniform(-k, k, size=(self.hidden_size, self.input_size)))
        self.weight_hh = _np_to_param(rng.uniform(-k, k, size=(self.hidden_size, self.hidden_size)))
        self.bias_ih = _np_to_param(rng.uniform(-k, k, size=(self.hidden_size,))) if bias else None
        self.bias_hh = _np_to_param(rng.uniform(-k, k, size=(self.hidden_size,))) if bias else None

    def forward(self, x: Any, hx: Any = None):
        if self._should_track(x) or isinstance(x, _TrackedTensor) or isinstance(hx, _TrackedTensor):
            eng = get_active_engine()
            tape = eng.ensure_tape()
            tx = x if isinstance(x, _TrackedTensor) else tape.leaf(x, requires_grad=False)
            b = int(tx.tensor().shape[0])
            th = (
                tape.leaf(Tensor.zeros([b, self.hidden_size]), requires_grad=False)
                if hx is None
                else (hx if isinstance(hx, _TrackedTensor) else tape.leaf(hx, requires_grad=False))
            )
            w_ih = tape.leaf(self.weight_ih.data, requires_grad=self.weight_ih.requires_grad)
            w_hh = tape.leaf(self.weight_hh.data, requires_grad=self.weight_hh.requires_grad)
            eng.record_param_leaf(self.weight_ih, w_ih)
            eng.record_param_leaf(self.weight_hh, w_hh)
            pre = tape.add(tape.matmul(tx, w_ih, True), tape.matmul(th, w_hh, True))
            if self.bias_ih is not None and self.bias_hh is not None:
                b_ih = tape.leaf(self.bias_ih.data, requires_grad=self.bias_ih.requires_grad)
                b_hh = tape.leaf(self.bias_hh.data, requires_grad=self.bias_hh.requires_grad)
                eng.record_param_leaf(self.bias_ih, b_ih)
                eng.record_param_leaf(self.bias_hh, b_hh)
                pre = tape.add_bias(tape.add_bias(pre, b_ih, 1), b_hh, 1)
            return tape.relu(pre) if self.nonlinearity == "relu" else tape.tanh(pre)
        xa = _to_np(x, dtype=_syn.float64)
        h = _syn.zeros((xa.shape[0], self.hidden_size), dtype=_syn.float64) if hx is None else _to_np(hx, dtype=_syn.float64)
        pre = xa @ _to_np(self.weight_ih.data, dtype=_syn.float64).T + h @ _to_np(self.weight_hh.data, dtype=_syn.float64).T
        if self.bias_ih is not None:
            pre = pre + _to_np(self.bias_ih.data, dtype=_syn.float64) + _to_np(self.bias_hh.data, dtype=_syn.float64)
        out = _syn.maximum(0.0, pre) if self.nonlinearity == "relu" else _syn.tanh(pre)
        return _from_np(out.astype(_syn.float32), device=_tensor_device(x))


def _tape_gate_slice(tape: Any, gates: Any, num_gates: int, idx: int, hidden: int):
    """Differentiably extracts gate block `idx` of size `hidden` from `[B, num_gates*hidden]` via constant selector."""
    sel = _syn.zeros((num_gates * hidden, hidden), dtype=_syn.float32)
    sel[idx * hidden : (idx + 1) * hidden, :] = _syn.eye(hidden, dtype=_syn.float32)
    s_leaf = tape.leaf(_from_np(sel), requires_grad=False)
    return tape.matmul(gates, s_leaf, False)


class LSTMCell(Module):
    def __init__(self, input_size: int, hidden_size: int, bias: bool = True) -> None:
        super().__init__()
        self.input_size, self.hidden_size = int(input_size), int(hidden_size)
        k = 1.0 / math.sqrt(max(self.hidden_size, 1))
        rng = _syn.random.default_rng()
        self.weight_ih = _np_to_param(rng.uniform(-k, k, size=(4 * self.hidden_size, self.input_size)))
        self.weight_hh = _np_to_param(rng.uniform(-k, k, size=(4 * self.hidden_size, self.hidden_size)))
        self.bias_ih = _np_to_param(rng.uniform(-k, k, size=(4 * self.hidden_size,))) if bias else None
        self.bias_hh = _np_to_param(rng.uniform(-k, k, size=(4 * self.hidden_size,))) if bias else None

    def forward(self, x: Any, hx: Optional[Tuple[Any, Any]] = None):
        if self._should_track(x) or isinstance(x, _TrackedTensor) or (hx is not None and (isinstance(hx[0], _TrackedTensor) or isinstance(hx[1], _TrackedTensor))):
            eng = get_active_engine()
            tape = eng.ensure_tape()
            tx = x if isinstance(x, _TrackedTensor) else tape.leaf(x, requires_grad=False)
            b = int(tx.tensor().shape[0])
            if hx is None:
                th = tape.leaf(Tensor.zeros([b, self.hidden_size]), requires_grad=False)
                tc = tape.leaf(Tensor.zeros([b, self.hidden_size]), requires_grad=False)
            else:
                th = hx[0] if isinstance(hx[0], _TrackedTensor) else tape.leaf(hx[0], requires_grad=False)
                tc = hx[1] if isinstance(hx[1], _TrackedTensor) else tape.leaf(hx[1], requires_grad=False)
            w_ih = tape.leaf(self.weight_ih.data, requires_grad=self.weight_ih.requires_grad)
            w_hh = tape.leaf(self.weight_hh.data, requires_grad=self.weight_hh.requires_grad)
            eng.record_param_leaf(self.weight_ih, w_ih)
            eng.record_param_leaf(self.weight_hh, w_hh)
            gates = tape.add(tape.matmul(tx, w_ih, True), tape.matmul(th, w_hh, True))
            if self.bias_ih is not None and self.bias_hh is not None:
                b_ih = tape.leaf(self.bias_ih.data, requires_grad=self.bias_ih.requires_grad)
                b_hh = tape.leaf(self.bias_hh.data, requires_grad=self.bias_hh.requires_grad)
                eng.record_param_leaf(self.bias_ih, b_ih)
                eng.record_param_leaf(self.bias_hh, b_hh)
                gates = tape.add_bias(tape.add_bias(gates, b_ih, 1), b_hh, 1)
            gi = tape.sigmoid(_tape_gate_slice(tape, gates, 4, 0, self.hidden_size))
            gf = tape.sigmoid(_tape_gate_slice(tape, gates, 4, 1, self.hidden_size))
            gg = tape.tanh(_tape_gate_slice(tape, gates, 4, 2, self.hidden_size))
            go = tape.sigmoid(_tape_gate_slice(tape, gates, 4, 3, self.hidden_size))
            cy = tape.add(tape.mul(gf, tc), tape.mul(gi, gg))
            hy = tape.mul(go, tape.tanh(cy))
            return hy, cy
        xa = _to_np(x, dtype=_syn.float64)
        if hx is None:
            h = _syn.zeros((xa.shape[0], self.hidden_size), dtype=_syn.float64)
            c = _syn.zeros((xa.shape[0], self.hidden_size), dtype=_syn.float64)
        else:
            h, c = _to_np(hx[0], dtype=_syn.float64), _to_np(hx[1], dtype=_syn.float64)
        gates = xa @ _to_np(self.weight_ih.data, dtype=_syn.float64).T + h @ _to_np(self.weight_hh.data, dtype=_syn.float64).T
        if self.bias_ih is not None:
            gates = gates + _to_np(self.bias_ih.data, dtype=_syn.float64) + _to_np(self.bias_hh.data, dtype=_syn.float64)
        i, f, g, o = _syn.split(gates, 4, axis=-1)
        cy = _sigmoid_np(f) * c + _sigmoid_np(i) * _syn.tanh(g)
        hy = _sigmoid_np(o) * _syn.tanh(cy)
        dev = _tensor_device(x)
        return _from_np(hy.astype(_syn.float32), device=dev), _from_np(cy.astype(_syn.float32), device=dev)


class GRUCell(Module):
    def __init__(self, input_size: int, hidden_size: int, bias: bool = True) -> None:
        super().__init__()
        self.input_size, self.hidden_size = int(input_size), int(hidden_size)
        k = 1.0 / math.sqrt(max(self.hidden_size, 1))
        rng = _syn.random.default_rng()
        self.weight_ih = _np_to_param(rng.uniform(-k, k, size=(3 * self.hidden_size, self.input_size)))
        self.weight_hh = _np_to_param(rng.uniform(-k, k, size=(3 * self.hidden_size, self.hidden_size)))
        self.bias_ih = _np_to_param(rng.uniform(-k, k, size=(3 * self.hidden_size,))) if bias else None
        self.bias_hh = _np_to_param(rng.uniform(-k, k, size=(3 * self.hidden_size,))) if bias else None

    def forward(self, x: Any, hx: Any = None):
        if self._should_track(x) or isinstance(x, _TrackedTensor) or isinstance(hx, _TrackedTensor):
            eng = get_active_engine()
            tape = eng.ensure_tape()
            tx = x if isinstance(x, _TrackedTensor) else tape.leaf(x, requires_grad=False)
            b = int(tx.tensor().shape[0])
            th = tape.leaf(Tensor.zeros([b, self.hidden_size]), requires_grad=False) if hx is None else (hx if isinstance(hx, _TrackedTensor) else tape.leaf(hx, requires_grad=False))
            w_ih = tape.leaf(self.weight_ih.data, requires_grad=self.weight_ih.requires_grad)
            w_hh = tape.leaf(self.weight_hh.data, requires_grad=self.weight_hh.requires_grad)
            eng.record_param_leaf(self.weight_ih, w_ih)
            eng.record_param_leaf(self.weight_hh, w_hh)
            gi = tape.matmul(tx, w_ih, True)
            gh = tape.matmul(th, w_hh, True)
            if self.bias_ih is not None and self.bias_hh is not None:
                b_ih = tape.leaf(self.bias_ih.data, requires_grad=self.bias_ih.requires_grad)
                b_hh = tape.leaf(self.bias_hh.data, requires_grad=self.bias_hh.requires_grad)
                eng.record_param_leaf(self.bias_ih, b_ih)
                eng.record_param_leaf(self.bias_hh, b_hh)
                gi = tape.add_bias(gi, b_ih, 1)
                gh = tape.add_bias(gh, b_hh, 1)
            ri, zi, ni = _tape_gate_slice(tape, gi, 3, 0, self.hidden_size), _tape_gate_slice(tape, gi, 3, 1, self.hidden_size), _tape_gate_slice(tape, gi, 3, 2, self.hidden_size)
            rh, zh, nh = _tape_gate_slice(tape, gh, 3, 0, self.hidden_size), _tape_gate_slice(tape, gh, 3, 1, self.hidden_size), _tape_gate_slice(tape, gh, 3, 2, self.hidden_size)
            r = tape.sigmoid(tape.add(ri, rh))
            z = tape.sigmoid(tape.add(zi, zh))
            n = tape.tanh(tape.add(ni, tape.mul(r, nh)))
            ones = tape.leaf(Tensor.ones([b, self.hidden_size]), requires_grad=False)
            hy = tape.add(tape.mul(tape.sub(ones, z), n), tape.mul(z, th))
            return hy
        xa = _to_np(x, dtype=_syn.float64)
        h = _syn.zeros((xa.shape[0], self.hidden_size), dtype=_syn.float64) if hx is None else _to_np(hx, dtype=_syn.float64)
        gi = xa @ _to_np(self.weight_ih.data, dtype=_syn.float64).T
        gh = h @ _to_np(self.weight_hh.data, dtype=_syn.float64).T
        if self.bias_ih is not None:
            gi = gi + _to_np(self.bias_ih.data, dtype=_syn.float64)
            gh = gh + _to_np(self.bias_hh.data, dtype=_syn.float64)
        ri, zi, ni = _syn.split(gi, 3, axis=-1)
        rh, zh, nh = _syn.split(gh, 3, axis=-1)
        r = _sigmoid_np(ri + rh)
        z = _sigmoid_np(zi + zh)
        n = _syn.tanh(ni + r * nh)
        hy = (1.0 - z) * n + z * h
        return _from_np(hy.astype(_syn.float32), device=_tensor_device(x))


class RNN(Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1, nonlinearity: str = "tanh", bias: bool = True, batch_first: bool = False) -> None:
        super().__init__()
        self.hidden_size, self.num_layers, self.batch_first = int(hidden_size), int(num_layers), bool(batch_first)
        self.cells = ModuleList([RNNCell(input_size if i == 0 else hidden_size, hidden_size, bias=bias, nonlinearity=nonlinearity) for i in range(self.num_layers)])

    def forward(self, x: Any, hx: Any = None):
        xa = _to_np(x, dtype=_syn.float32)
        if self.batch_first:
            xa = _syn.swapaxes(xa, 0, 1)  # [T, B, D]
        t_len, b, _ = xa.shape
        h_in = _syn.zeros((self.num_layers, b, self.hidden_size), dtype=_syn.float32) if hx is None else _to_np(hx, dtype=_syn.float32)
        h_n = []
        seq = xa
        for l_idx, cell in enumerate(self.cells):
            h = _from_np(h_in[l_idx])
            outs = []
            for t in range(t_len):
                h = cell(_from_np(seq[t]), h)
                outs.append(_to_np(h, dtype=_syn.float32))
            seq = _syn.stack(outs, axis=0)
            h_n.append(_to_np(h, dtype=_syn.float32))
        if self.batch_first:
            seq = _syn.swapaxes(seq, 0, 1)
        dev = _tensor_device(x)
        return _from_np(seq, device=dev), _from_np(_syn.stack(h_n, axis=0), device=dev)


class LSTM(Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1, bias: bool = True, batch_first: bool = False) -> None:
        super().__init__()
        self.hidden_size, self.num_layers, self.batch_first = int(hidden_size), int(num_layers), bool(batch_first)
        self.cells = ModuleList([LSTMCell(input_size if i == 0 else hidden_size, hidden_size, bias=bias) for i in range(self.num_layers)])

    def forward(self, x: Any, hx: Optional[Tuple[Any, Any]] = None):
        xa = _to_np(x, dtype=_syn.float32)
        if self.batch_first:
            xa = _syn.swapaxes(xa, 0, 1)
        t_len, b, _ = xa.shape
        if hx is None:
            h_in = _syn.zeros((self.num_layers, b, self.hidden_size), dtype=_syn.float32)
            c_in = _syn.zeros((self.num_layers, b, self.hidden_size), dtype=_syn.float32)
        else:
            h_in, c_in = _to_np(hx[0], dtype=_syn.float32), _to_np(hx[1], dtype=_syn.float32)
        h_n, c_n = [], []
        seq = xa
        for l_idx, cell in enumerate(self.cells):
            h, c = _from_np(h_in[l_idx]), _from_np(c_in[l_idx])
            outs = []
            for t in range(t_len):
                h, c = cell(_from_np(seq[t]), (h, c))
                outs.append(_to_np(h, dtype=_syn.float32))
            seq = _syn.stack(outs, axis=0)
            h_n.append(_to_np(h, dtype=_syn.float32))
            c_n.append(_to_np(c, dtype=_syn.float32))
        if self.batch_first:
            seq = _syn.swapaxes(seq, 0, 1)
        dev = _tensor_device(x)
        return _from_np(seq, device=dev), (_from_np(_syn.stack(h_n, axis=0), device=dev), _from_np(_syn.stack(c_n, axis=0), device=dev))


class GRU(Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1, bias: bool = True, batch_first: bool = False) -> None:
        super().__init__()
        self.hidden_size, self.num_layers, self.batch_first = int(hidden_size), int(num_layers), bool(batch_first)
        self.cells = ModuleList([GRUCell(input_size if i == 0 else hidden_size, hidden_size, bias=bias) for i in range(self.num_layers)])

    def forward(self, x: Any, hx: Any = None):
        xa = _to_np(x, dtype=_syn.float32)
        if self.batch_first:
            xa = _syn.swapaxes(xa, 0, 1)
        t_len, b, _ = xa.shape
        h_in = _syn.zeros((self.num_layers, b, self.hidden_size), dtype=_syn.float32) if hx is None else _to_np(hx, dtype=_syn.float32)
        h_n = []
        seq = xa
        for l_idx, cell in enumerate(self.cells):
            h = _from_np(h_in[l_idx])
            outs = []
            for t in range(t_len):
                h = cell(_from_np(seq[t]), h)
                outs.append(_to_np(h, dtype=_syn.float32))
            seq = _syn.stack(outs, axis=0)
            h_n.append(_to_np(h, dtype=_syn.float32))
        if self.batch_first:
            seq = _syn.swapaxes(seq, 0, 1)
        dev = _tensor_device(x)
        return _from_np(seq, device=dev), _from_np(_syn.stack(h_n, axis=0), device=dev)


# ---------------------------------------------------------------------------
# 8. Transformer Encoder / Decoder / Full Transformer & Distance Modules (6)
# ---------------------------------------------------------------------------


def _mha_np(q: _syn.ndarray, k: _syn.ndarray, v: _syn.ndarray, num_heads: int) -> _syn.ndarray:
    b, tq, d = q.shape
    tk = k.shape[1]
    hd = d // num_heads
    qh = q.reshape(b, tq, num_heads, hd).transpose(0, 2, 1, 3)
    kh = k.reshape(b, tk, num_heads, hd).transpose(0, 2, 1, 3)
    vh = v.reshape(b, tk, num_heads, hd).transpose(0, 2, 1, 3)
    scores = (qh @ kh.transpose(0, 1, 3, 2)) / math.sqrt(hd)
    scores -= scores.max(axis=-1, keepdims=True)
    w = _syn.exp(scores)
    w /= w.sum(axis=-1, keepdims=True)
    out = (w @ vh).transpose(0, 2, 1, 3).reshape(b, tq, d)
    return out


def _ln_np(x: _syn.ndarray, eps: float = 1e-5) -> _syn.ndarray:
    m = x.mean(axis=-1, keepdims=True)
    v = x.var(axis=-1, keepdims=True)
    return (x - m) / _syn.sqrt(v + eps)


class TransformerEncoder(Module):
    def __init__(self, encoder_layer: Module, num_layers: int, norm: Optional[Module] = None) -> None:
        super().__init__()
        self.layers = ModuleList([copy.deepcopy(encoder_layer) for _ in range(int(num_layers))])
        self.norm = norm

    def forward(self, src: Any, mask: Any = None, src_key_padding_mask: Any = None):
        out = src
        for layer in self.layers:
            out = layer(out)
        if self.norm is not None:
            out = self.norm(out)
        return out


class TransformerDecoderLayer(Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1, batch_first: bool = True) -> None:
        super().__init__()
        self.d_model, self.nhead, self.batch_first = int(d_model), int(nhead), bool(batch_first)
        self.linear1 = Linear(self.d_model, int(dim_feedforward))
        self.linear2 = Linear(int(dim_feedforward), self.d_model)

    def forward(self, tgt: Any, memory: Any):
        t = _to_np(tgt, dtype=_syn.float64)
        m = _to_np(memory, dtype=_syn.float64)
        if not self.batch_first:
            t = _syn.swapaxes(t, 0, 1)
            m = _syn.swapaxes(m, 0, 1)
        x = _ln_np(t + _mha_np(t, t, t, self.nhead))
        x = _ln_np(x + _mha_np(x, m, m, self.nhead))
        w1 = _to_np(self.linear1.weight, dtype=_syn.float64)
        b1 = _to_np(self.linear1.bias, dtype=_syn.float64) if self.linear1.bias is not None else 0.0
        w2 = _to_np(self.linear2.weight, dtype=_syn.float64)
        b2 = _to_np(self.linear2.bias, dtype=_syn.float64) if self.linear2.bias is not None else 0.0
        ff = _syn.maximum(0.0, x @ w1.T + b1) @ w2.T + b2
        out = _ln_np(x + ff)
        if not self.batch_first:
            out = _syn.swapaxes(out, 0, 1)
        return _from_np(out.astype(_syn.float32), device=_tensor_device(tgt))


class TransformerDecoder(Module):
    def __init__(self, decoder_layer: Module, num_layers: int, norm: Optional[Module] = None) -> None:
        super().__init__()
        self.layers = ModuleList([copy.deepcopy(decoder_layer) for _ in range(int(num_layers))])
        self.norm = norm

    def forward(self, tgt: Any, memory: Any):
        out = tgt
        for layer in self.layers:
            out = layer(out, memory)
        if self.norm is not None:
            out = self.norm(out)
        return out


class Transformer(Module):
    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        batch_first: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.batch_first = bool(batch_first)
        enc_layer = TransformerEncoderLayer(d_model=self.d_model, nhead=self.nhead, dim_feedforward=dim_feedforward)
        dec_layer = TransformerDecoderLayer(d_model=self.d_model, nhead=self.nhead, dim_feedforward=dim_feedforward, batch_first=batch_first)
        self.encoder = TransformerEncoder(enc_layer, num_encoder_layers)
        self.decoder = TransformerDecoder(dec_layer, num_decoder_layers)

    def forward(self, src: Any, tgt: Any):
        mem = self.encoder(src)
        return self.decoder(tgt, mem)


class CosineSimilarity(Module):
    def __init__(self, dim: int = 1, eps: float = 1e-8) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)

    def forward(self, x1: Any, x2: Any):
        from synop.l3_tensor_math import analysis as _sanalysis

        a = _to_np(x1, dtype=_syn.float64)
        b = _to_np(x2, dtype=_syn.float64)
        d = _normalize_dim(self.dim, a.ndim)
        num = _syn.sum(a * b, axis=d)
        a_m = _syn.moveaxis(a, d, -1)
        b_m = _syn.moveaxis(b, d, -1)
        lead = a_m.shape[:-1]
        af = a_m.reshape(-1, a_m.shape[-1])
        bf = b_m.reshape(-1, b_m.shape[-1])
        na = _syn.array([_sanalysis.vector_norm(r.tolist(), "l2") for r in af], dtype=_syn.float64).reshape(lead)
        nb = _syn.array([_sanalysis.vector_norm(r.tolist(), "l2") for r in bf], dtype=_syn.float64).reshape(lead)
        den = _syn.maximum(na * nb, self.eps)
        return _from_np((num / den).astype(_syn.float32), device=_tensor_device(x1))


class PairwiseDistance(Module):
    def __init__(self, p: float = 2.0, eps: float = 1e-6, keepdim: bool = False) -> None:
        super().__init__()
        self.p = float(p)
        self.eps = float(eps)
        self.keepdim = bool(keepdim)

    def forward(self, x1: Any, x2: Any):
        a = _to_np(x1, dtype=_syn.float64)
        b = _to_np(x2, dtype=_syn.float64)
        dist = _syn.sum(_syn.abs(a - b + self.eps) ** self.p, axis=-1, keepdims=self.keepdim) ** (1.0 / self.p)
        return _from_np(dist.astype(_syn.float32), device=_tensor_device(x1))


# ---------------------------------------------------------------------------
# 9. synop.nn.utils (8 standard PyTorch nn.utils functions)
# ---------------------------------------------------------------------------


def clip_grad_norm_(parameters: Iterable[Any], max_norm: float, norm_type: float = 2.0) -> float:
    """Clips parameter gradients using `synop.analysis.vector_norm` (`synop-math::analysis`)."""
    from synop.l3_tensor_math import analysis as _sanalysis

    params = [p for p in parameters if getattr(p, "grad", None) is not None]
    if not params:
        return 0.0
    p_norm = float(norm_type)
    grads = [_to_np(p.grad, dtype=_syn.float64) for p in params]
    if math.isinf(p_norm):
        total_norm = max(_sanalysis.vector_norm(g.reshape(-1).tolist(), "linf") for g in grads)
    elif abs(p_norm - 2.0) < 1e-6:
        per = [_sanalysis.vector_norm(g.reshape(-1).tolist(), "l2") for g in grads]
        total_norm = _sanalysis.vector_norm(per, "l2")
    elif abs(p_norm - 1.0) < 1e-6:
        total_norm = sum(_sanalysis.vector_norm(g.reshape(-1).tolist(), "l1") for g in grads)
    else:
        total_norm = sum(float(_syn.sum(_syn.abs(g) ** p_norm)) for g in grads) ** (1.0 / p_norm)
    clip_coef = float(max_norm) / (total_norm + 1e-6)
    if clip_coef < 1.0:
        for p, g in zip(params, grads):
            p.grad = _from_np((g * clip_coef).astype(_syn.float32), device=_tensor_device(p.grad))
    return float(total_norm)


def clip_grad_value_(parameters: Iterable[Any], clip_value: float) -> None:
    cv = float(clip_value)
    for p in parameters:
        if getattr(p, "grad", None) is not None:
            g = _to_np(p.grad, dtype=_syn.float32)
            p.grad = _from_np(_syn.clip(g, -cv, cv), device=_tensor_device(p.grad))


def parameters_to_vector(parameters: Iterable[Any]) -> Tensor:
    parts = [_to_np(p.data if hasattr(p, "data") else p, dtype=_syn.float32).reshape(-1) for p in parameters]
    if not parts:
        return _from_np(_syn.empty((0,), dtype=_syn.float32))
    return _from_np(_syn.concatenate(parts, axis=0))


def vector_to_parameters(vec: Any, parameters: Iterable[Any]) -> None:
    v = _to_np(vec, dtype=_syn.float32).reshape(-1)
    offset = 0
    for p in parameters:
        t = p.data if hasattr(p, "data") and hasattr(p, "set_data") else p
        shape = tuple(_to_np(t).shape)
        n = int(_syn.prod(shape))
        chunk = v[offset : offset + n].reshape(shape)
        offset += n
        if hasattr(p, "set_data"):
            p.set_data(_from_np(chunk, device=_tensor_device(t)))


def weight_norm(module: Module, name: str = "weight", dim: int = 0) -> Module:
    from synop.l3_tensor_math import analysis as _sanalysis

    p = getattr(module, name)
    w = _to_np(p.data if hasattr(p, "data") else p, dtype=_syn.float64)
    d = _normalize_dim(dim, w.ndim)
    w_m = _syn.moveaxis(w, d, 0)
    g_vals = _syn.array(
        [_sanalysis.vector_norm(w_m[i].reshape(-1).tolist(), "l2") for i in range(w_m.shape[0])],
        dtype=_syn.float64,
    )
    g_shape = [1] * w.ndim
    g_shape[d] = w.shape[d]
    g = g_vals.reshape(g_shape)
    v = w / _syn.maximum(g, 1e-12)
    setattr(module, f"{name}_g", _np_to_param(g))
    setattr(module, f"{name}_v", _np_to_param(v))
    return module


def remove_weight_norm(module: Module, name: str = "weight") -> Module:
    if hasattr(module, f"{name}_g") and hasattr(module, f"{name}_v"):
        g = _to_np(getattr(module, f"{name}_g").data, dtype=_syn.float64)
        v = _to_np(getattr(module, f"{name}_v").data, dtype=_syn.float64)
        w = g * v
        p = getattr(module, name)
        if hasattr(p, "set_data"):
            p.set_data(_from_np(w.astype(_syn.float32), device=_tensor_device(p.data)))
        delattr(module, f"{name}_g")
        delattr(module, f"{name}_v")
    return module


def spectral_norm(module: Module, name: str = "weight", n_power_iterations: int = 1, eps: float = 1e-12) -> Module:
    from synop.l3_tensor_math import analysis as _sanalysis

    p = getattr(module, name)
    w = _to_np(p.data if hasattr(p, "data") else p, dtype=_syn.float64)
    mat = w.reshape(w.shape[0], -1)
    u = _syn.ones((mat.shape[0],), dtype=_syn.float64)
    u /= _sanalysis.vector_norm(u.tolist(), "l2") + eps
    for _ in range(max(1, int(n_power_iterations))):
        v = mat.T @ u
        v /= _sanalysis.vector_norm(v.tolist(), "l2") + eps
        u = mat @ v
        u /= _sanalysis.vector_norm(u.tolist(), "l2") + eps
    sigma = float(u @ (mat @ v))
    w_bar = w / max(sigma, eps)
    if hasattr(p, "set_data"):
        p.set_data(_from_np(w_bar.astype(_syn.float32), device=_tensor_device(p.data)))
    return module


def fuse_conv_bn_eval(conv: Any, bn: Any) -> Any:
    """Fuses Conv + BatchNorm weights/biases for eval inference (returns fused copy of conv)."""
    fused = copy.deepcopy(conv)
    w = _to_np(conv.weight.data if hasattr(conv.weight, "data") else conv.weight, dtype=_syn.float64)
    b = _to_np(conv.bias.data, dtype=_syn.float64) if getattr(conv, "bias", None) is not None else _syn.zeros(w.shape[0], dtype=_syn.float64)
    rm = _to_np(bn.running_mean, dtype=_syn.float64)
    rv = _to_np(bn.running_var, dtype=_syn.float64)
    gamma = _to_np(bn.weight.data, dtype=_syn.float64) if getattr(bn, "weight", None) is not None else _syn.ones(w.shape[0], dtype=_syn.float64)
    beta = _to_np(bn.bias.data, dtype=_syn.float64) if getattr(bn, "bias", None) is not None else _syn.zeros(w.shape[0], dtype=_syn.float64)
    scale = gamma / _syn.sqrt(rv + float(getattr(bn, "eps", 1e-5)))
    w_fused = w * scale.reshape((-1,) + (1,) * (w.ndim - 1))
    b_fused = (b - rm) * scale + beta
    if hasattr(fused.weight, "set_data"):
        fused.weight.set_data(_from_np(w_fused.astype(_syn.float32)))
    fused.bias = _np_to_param(b_fused)
    return fused


utils = SimpleNamespace(
    clip_grad_norm_=clip_grad_norm_,
    clip_grad_value_=clip_grad_value_,
    parameters_to_vector=parameters_to_vector,
    vector_to_parameters=vector_to_parameters,
    weight_norm=weight_norm,
    spectral_norm=spectral_norm,
    remove_weight_norm=remove_weight_norm,
    fuse_conv_bn_eval=fuse_conv_bn_eval,
)
