"""Pure-SynOP accelerated leaf layer wrappers and duck-typed structural blocks (`synop.hf.wrappers`)."""

from __future__ import annotations

from typing import Any, Optional, Tuple

from synop import _core
from synop._core import Tensor, autograd as _ag, compute as _compute
from synop._nn_module import GELU, Module, Parameter, Sigmoid
from synop.engine import get_active_engine
from synop.hf.ops_core import _synop_embedding
from synop.hf.ops_norm_attn import _synop_batchnorm, _synop_instancenorm
from synop.ops._common import _from_np

_TrackedTensor = _ag.TrackedTensor


def _torch_tensor_to_synop(t: Any, device: Optional[str] = None) -> Tensor:
    """Zero-copy DLPack transfer from a PyTorch Tensor (zero NumPy dependency)."""
    src = t.detach() if hasattr(t, "detach") else t
    if hasattr(src, "ndim") and src.ndim == 0:
        src = src.reshape(1)
    if hasattr(src, "is_contiguous") and not src.is_contiguous():
        src = src.contiguous()
    try:
        out = _core.from_dlpack(src)
    except Exception:
        out = _from_np(src.cpu().tolist(), device="cpu")
    if device is not None:
        out = out.to(device)
    return out


class _AcceleratedLayerNorm(Module):
    """Rust `Tape.layernorm` / `_compute.layernorm` replacement for `torch.nn.LayerNorm`."""

    def __init__(
        self,
        normalized_shape: Tuple[int, ...],
        eps: float = 1e-5,
        weight: Optional[Tensor] = None,
        bias: Optional[Tensor] = None,
    ) -> None:
        super().__init__()
        self.normalized_shape = tuple(int(s) for s in normalized_shape)
        self.eps = float(eps)
        self.weight = Parameter(weight, requires_grad=True) if weight is not None else None
        self.bias = Parameter(bias, requires_grad=True) if bias is not None else None

    def forward(self, x: Any):
        from synop.functional_nn import layer_norm

        if isinstance(x, _TrackedTensor) and len(self.normalized_shape) == 1:
            eng = get_active_engine()
            tape = eng.ensure_tape()
            if self.weight is not None:
                g_t = tape.leaf(self.weight.data, requires_grad=self.weight.requires_grad)
                eng.record_param_leaf(self.weight, g_t)
            else:
                g_t = tape.leaf(Tensor.ones([self.normalized_shape[0]]), requires_grad=False)
            if self.bias is not None:
                b_t = tape.leaf(self.bias.data, requires_grad=self.bias.requires_grad)
                eng.record_param_leaf(self.bias, b_t)
            else:
                b_t = tape.leaf(Tensor.zeros([self.normalized_shape[0]]), requires_grad=False)
            return tape.layernorm(x, g_t, b_t, self.eps)
        w = self.weight.data if self.weight is not None else None
        b = self.bias.data if self.bias is not None else None
        return layer_norm(x, self.normalized_shape, weight=w, bias=b, eps=self.eps)


class _AcceleratedConvNextLayerNorm(Module):
    """SynOP replacement for HF `ConvNextLayerNorm` (`channels_first` & `channels_last`)."""

    def __init__(
        self,
        normalized_shape: Tuple[int, ...],
        eps: float = 1e-6,
        data_format: str = "channels_last",
        weight: Optional[Tensor] = None,
        bias: Optional[Tensor] = None,
    ) -> None:
        super().__init__()
        self.normalized_shape = tuple(int(s) for s in normalized_shape)
        self.eps = float(eps)
        self.data_format = str(data_format)
        self.weight = Parameter(weight, requires_grad=True) if weight is not None else None
        self.bias = Parameter(bias, requires_grad=True) if bias is not None else None

    def forward(self, x: Any):
        from synop.functional_nn import layer_norm

        w = self.weight.data if self.weight is not None else None
        b = self.bias.data if self.bias is not None else None
        if self.data_format == "channels_first" and isinstance(x, Tensor) and len(x.shape) == 4:
            x_nhwc = x.permute([0, 2, 3, 1]).contiguous()
            y_nhwc = layer_norm(x_nhwc, self.normalized_shape, weight=w, bias=b, eps=self.eps)
            return y_nhwc.permute([0, 3, 1, 2]).contiguous()
        return layer_norm(x, self.normalized_shape, weight=w, bias=b, eps=self.eps)


class _AcceleratedGemmaRMSNorm(Module):
    """SynOP replacement for HF `GemmaRMSNorm` / `Gemma2RMSNorm` / `Gemma3RMSNorm` (`scale = 1 + weight`)."""

    def __init__(self, weight: Tensor, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = Parameter(weight, requires_grad=True)
        self.eps = float(eps)

    def forward(self, x: Any):
        ones = Tensor.ones(list(self.weight.data.shape), device=str(self.weight.data.device))
        if str(ones.dtype) != str(self.weight.data.dtype):
            ones = ones.cast(str(self.weight.data.dtype))
        scale = _compute.binary_broadcast(ones, self.weight.data, "add")
        if isinstance(x, _TrackedTensor):
            eng = get_active_engine()
            tape = eng.ensure_tape()
            s_t = tape.leaf(scale, requires_grad=self.weight.requires_grad)
            eng.record_param_leaf(self.weight, s_t)
            return tape.rmsnorm(x, s_t, self.eps)
        x32 = x.cast("float32") if str(x.dtype).lower() not in ("f32", "float32") else x
        s32 = scale.cast("float32") if str(scale.dtype).lower() not in ("f32", "float32") else scale
        y = _compute.rmsnorm(x32, s32, self.eps)
        return y.cast(str(x.dtype)) if str(y.dtype) != str(x.dtype) else y


class _AcceleratedGroupNorm(Module):
    """SynOP Rust `groupnorm` replacement for `torch.nn.GroupNorm`."""

    def __init__(
        self,
        num_groups: int,
        eps: float = 1e-5,
        weight: Optional[Tensor] = None,
        bias: Optional[Tensor] = None,
    ) -> None:
        super().__init__()
        self.num_groups = int(num_groups)
        self.eps = float(eps)
        self.weight = Parameter(weight, requires_grad=True) if weight is not None else None
        self.bias = Parameter(bias, requires_grad=True) if bias is not None else None

    def forward(self, x: Any):
        from synop.functional_nn import group_norm

        w = self.weight.data if self.weight is not None else None
        b = self.bias.data if self.bias is not None else None
        return group_norm(x, self.num_groups, weight=w, bias=b, eps=self.eps)


class _AcceleratedBatchNorm(Module):
    """SynOP replacement for `BatchNorm1d` / `BatchNorm2d` / `BatchNorm3d` / `SyncBatchNorm`."""

    def __init__(
        self,
        running_mean: Optional[Tensor],
        running_var: Optional[Tensor],
        weight: Optional[Tensor] = None,
        bias: Optional[Tensor] = None,
        momentum: float = 0.1,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.running_mean = running_mean
        self.running_var = running_var
        self.weight = Parameter(weight, requires_grad=True) if weight is not None else None
        self.bias = Parameter(bias, requires_grad=True) if bias is not None else None
        self.momentum = float(momentum)
        self.eps = float(eps)

    def forward(self, x: Any):
        w = self.weight.data if self.weight is not None else None
        b = self.bias.data if self.bias is not None else None
        if isinstance(x, Tensor):
            return _synop_batchnorm(x, self.running_mean, self.running_var, w, b, self.training, self.momentum, self.eps)
        from synop.functional_nn import batch_norm
        return batch_norm(x, self.running_mean, self.running_var, weight=w, bias=b, training=self.training, momentum=self.momentum, eps=self.eps)


class _AcceleratedInstanceNorm(Module):
    """SynOP replacement for `InstanceNorm1d` / `InstanceNorm2d` / `InstanceNorm3d`."""

    def __init__(
        self,
        weight: Optional[Tensor] = None,
        bias: Optional[Tensor] = None,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.weight = Parameter(weight, requires_grad=True) if weight is not None else None
        self.bias = Parameter(bias, requires_grad=True) if bias is not None else None
        self.eps = float(eps)

    def forward(self, x: Any):
        w = self.weight.data if self.weight is not None else None
        b = self.bias.data if self.bias is not None else None
        if isinstance(x, Tensor):
            return _synop_instancenorm(x, w, b, self.eps)
        from synop.functional_nn import instance_norm
        return instance_norm(x, weight=w, bias=b, eps=self.eps)


class _AcceleratedConvNd(Module):
    """SynOP Rust `conv1d`/`conv2d`/`conv3d`/`conv_transpose2d` replacement."""

    def __init__(
        self,
        kind: str,
        weight: Tensor,
        bias: Optional[Tensor],
        stride: Any,
        padding: Any,
        dilation: Any = 1,
        groups: int = 1,
        output_padding: Any = 0,
    ) -> None:
        super().__init__()
        self.kind = kind
        self.weight = Parameter(weight, requires_grad=True)
        self.bias = Parameter(bias, requires_grad=True) if bias is not None else None
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = int(groups)
        self.output_padding = output_padding

    def forward(self, x: Any):
        from synop import functional_nn as _fnn

        w = self.weight.data
        b = self.bias.data if self.bias is not None else None
        if isinstance(x, _TrackedTensor):
            eng = get_active_engine()
            tape = eng.ensure_tape()
            w_t = tape.leaf(w, requires_grad=self.weight.requires_grad)
            eng.record_param_leaf(self.weight, w_t)
            b_t = None
            if self.bias is not None:
                b_t = tape.leaf(self.bias.data, requires_grad=self.bias.requires_grad)
                eng.record_param_leaf(self.bias, b_t)
            w, b = w_t, b_t
        if self.kind == "conv1d":
            s = self.stride[0] if isinstance(self.stride, (tuple, list)) else self.stride
            p = self.padding[0] if isinstance(self.padding, (tuple, list)) else self.padding
            d = self.dilation[0] if isinstance(self.dilation, (tuple, list)) else self.dilation
            return _fnn.conv1d(x, w, b, stride=int(s), padding=int(p), dilation=int(d), groups=self.groups)
        if self.kind == "conv2d":
            return _fnn.conv2d(x, w, b, stride=self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups)
        if self.kind == "conv3d":
            return _fnn.conv3d(x, w, b, stride=self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups)
        return _fnn.conv_transpose2d(
            x, w, b, stride=self.stride, padding=self.padding,
            output_padding=self.output_padding, groups=self.groups, dilation=self.dilation,
        )


class _AcceleratedEmbedding(Module):
    """SynOP native `_core.index_select` replacement for `torch.nn.Embedding` (CPU & CUDA)."""

    def __init__(self, weight: Tensor, padding_idx: Optional[int] = None) -> None:
        super().__init__()
        self.weight = Parameter(weight, requires_grad=True)
        self.padding_idx = padding_idx

    def forward(self, x: Any):
        if isinstance(x, Tensor):
            return _synop_embedding(x, self.weight.data, padding_idx=self.padding_idx)
        from synop.functional_nn import embedding
        return embedding(x, self.weight.data, padding_idx=self.padding_idx)


class _AcceleratedDropout(Module):
    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        self.p = float(p)

    def forward(self, x: Any):
        from synop.functional_nn import dropout
        return dropout(x, p=self.p, training=self.training)


class _AcceleratedFlatten(Module):
    def __init__(self, start_dim: int = 1, end_dim: int = -1) -> None:
        super().__init__()
        self.start_dim = int(start_dim)
        self.end_dim = int(end_dim)

    def forward(self, x: Any):
        if isinstance(x, _TrackedTensor):
            s = list(x.tensor().shape)
            sd = self.start_dim if self.start_dim >= 0 else len(s) + self.start_dim
            ed = self.end_dim if self.end_dim >= 0 else len(s) + self.end_dim
            flat = 1
            for d in s[sd : ed + 1]:
                flat *= d
            return get_active_engine().ensure_tape().reshape(x, s[:sd] + [flat] + s[ed + 1 :])
        return x.flatten(self.start_dim, self.end_dim)


class _AcceleratedGeluApprox(Module):
    """GELU module respecting `approximate='tanh'` (HF `NewGELUActivation` / `PytorchGELUTanh`) vs exact."""

    def __init__(self, approximate: str = "none") -> None:
        super().__init__()
        self.approximate = str(approximate)

    def forward(self, x: Any):
        kind = "gelu" if self.approximate == "tanh" else "gelu_exact"
        if isinstance(x, _TrackedTensor):
            return get_active_engine().ensure_tape().activation(x, kind)
        if isinstance(x, Tensor):
            return _compute.activation(x, kind, 0.0)
        return GELU()(x)


class _AcceleratedReLUSquared(Module):
    """SynOP native `relu(x)^2` replacement for HF `ReLUSquaredActivation` (Nemotron/Primer)."""

    def forward(self, x: Any):
        if isinstance(x, _TrackedTensor):
            r = get_active_engine().ensure_tape().relu(x)
            return get_active_engine().ensure_tape().mul(r, r)
        if isinstance(x, Tensor):
            r = _compute.activation(x, "relu", 0.0)
            return _compute.binary_broadcast(r, r, "mul")
        r = x.relu()
        return r * r


class _AcceleratedQuickGELU(Module):
    """SynOP native `x * sigmoid(1.702 * x)` replacement for HF `QuickGELUActivation`."""

    def forward(self, x: Any):
        if isinstance(x, Tensor):
            sc = Tensor.from_list([1.702], [1], device=str(x.device))
            if str(sc.dtype) != str(x.dtype):
                sc = sc.cast(str(x.dtype))
            sig = _compute.activation(_compute.binary_broadcast(x, sc, "mul"), "sigmoid", 0.0)
            return _compute.binary_broadcast(x, sig, "mul")
        return x * Sigmoid()(x * 1.702)


class _AcceleratedPReLU(Module):
    def __init__(self, weight: Tensor) -> None:
        super().__init__()
        self.weight = Parameter(weight, requires_grad=True)

    def forward(self, x: Any):
        from synop.functional_nn import prelu
        return prelu(x, self.weight.data)


class _AcceleratedPool2d(Module):
    """SynOP `functional_nn` wrapper for `MaxPool2d` / `AvgPool2d` / `AdaptiveAvgPool2d`."""

    def __init__(self, kind: str, kernel_size: Any = None, stride: Any = None, padding: Any = 0, output_size: Any = None) -> None:
        super().__init__()
        self.kind = kind
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_size = output_size

    def forward(self, x: Any):
        from synop import functional_nn as _fnn

        if self.kind == "max_pool2d":
            return _fnn.max_pool2d(x, self.kernel_size, stride=self.stride, padding=self.padding)
        if self.kind == "avg_pool2d":
            return _fnn.avg_pool2d(x, self.kernel_size, stride=self.stride, padding=self.padding)
        return _fnn.adaptive_avg_pool2d(x, self.output_size)


class _AcceleratedPixelShuffle(Module):
    def __init__(self, upscale_factor: int, unshuffle: bool = False) -> None:
        super().__init__()
        self.factor = int(upscale_factor)
        self.unshuffle = bool(unshuffle)

    def forward(self, x: Any):
        if isinstance(x, Tensor):
            n, c, h, w = [int(d) for d in x.shape]
            r = self.factor
            if not self.unshuffle:
                co = c // (r * r)
                return x.reshape([n, co, r, r, h, w]).permute([0, 1, 4, 2, 5, 3]).contiguous().reshape([n, co, h * r, w * r])
            return x.reshape([n, c, h // r, r, w // r, r]).permute([0, 1, 3, 5, 2, 4]).contiguous().reshape([n, c * r * r, h // r, w // r])
        return x


class _SynopGatedMLP(Module):
    """Universal pure-SynOP Gated-MLP (`down_proj(act(gate_proj(x)) * up_proj(x))`)."""

    def __init__(self, gate_proj: Module, up_proj: Module, down_proj: Module, act_fn: Module) -> None:
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj
        self.act_fn = act_fn

    def forward(self, x: Any):
        from_torch = not isinstance(x, (Tensor, _TrackedTensor)) and hasattr(x, "__dlpack__")
        orig_dt = getattr(x, "dtype", None) if from_torch else None
        if from_torch:
            x = _torch_tensor_to_synop(x)
        g = self.act_fn(self.gate_proj(x))
        u = self.up_proj(x)
        if isinstance(g, _TrackedTensor) or isinstance(u, _TrackedTensor):
            tape = get_active_engine().ensure_tape()
            gt = g if isinstance(g, _TrackedTensor) else tape.leaf(g, requires_grad=False)
            ut = u if isinstance(u, _TrackedTensor) else tape.leaf(u, requires_grad=False)
            out = self.down_proj(tape.mul(gt, ut))
        else:
            out = self.down_proj(_compute.binary_broadcast(g, u, "mul"))
        if from_torch:
            import torch
            pt_out = torch.from_dlpack(out)
            return pt_out.to(dtype=orig_dt) if (orig_dt is not None and pt_out.dtype != orig_dt) else pt_out
        return out


class _SynopTwoLayerMLP(Module):
    """Universal pure-SynOP 2-layer MLP (`proj_out(act(proj_in(x)))`)."""

    def __init__(self, proj_in: Module, proj_out: Module, act_fn: Module, dropout: Optional[Module] = None) -> None:
        super().__init__()
        self.proj_in = proj_in
        self.proj_out = proj_out
        self.act_fn = act_fn
        self.dropout = dropout

    def forward(self, x: Any):
        from_torch = not isinstance(x, (Tensor, _TrackedTensor)) and hasattr(x, "__dlpack__")
        orig_dt = getattr(x, "dtype", None) if from_torch else None
        if from_torch:
            x = _torch_tensor_to_synop(x)
        h = self.proj_out(self.act_fn(self.proj_in(x)))
        if self.dropout is not None:
            h = self.dropout(h)
        if from_torch:
            import torch
            pt_out = torch.from_dlpack(h)
            return pt_out.to(dtype=orig_dt) if (orig_dt is not None and pt_out.dtype != orig_dt) else pt_out
        return h


__all__ = [
    "_AcceleratedBatchNorm",
    "_AcceleratedConvNd",
    "_AcceleratedConvNextLayerNorm",
    "_AcceleratedDropout",
    "_AcceleratedEmbedding",
    "_AcceleratedFlatten",
    "_AcceleratedGeluApprox",
    "_AcceleratedGemmaRMSNorm",
    "_AcceleratedGroupNorm",
    "_AcceleratedInstanceNorm",
    "_AcceleratedLayerNorm",
    "_AcceleratedPReLU",
    "_AcceleratedPixelShuffle",
    "_AcceleratedPool2d",
    "_AcceleratedQuickGELU",
    "_AcceleratedReLUSquared",
    "_SynopGatedMLP",
    "_SynopTwoLayerMLP",
    "_torch_tensor_to_synop",
]
