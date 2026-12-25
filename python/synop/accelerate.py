"""Live HuggingFace / PyTorch `nn.Module` -> SynOP Rust-accelerated reinterpreter (`synop.accelerate`).

Reinterprets PyTorch / `transformers` / `timm` models at the **layer, structural-block, and
tensor-op hierarchy levels** with zero model-class hardcoding and zero NumPy dependency:

1. **Full Leaf-Layer Coverage (45+ PyTorch & HF leaf layers)**:
   Converts `Linear`, HF `Conv1D`, `Bilinear`, `Conv1d/2d/3d`, `ConvTranspose2d`, `Embedding`,
   `EmbeddingBag`, `LayerNorm`, `ConvNextLayerNorm`, `RMSNorm` (`Llama`/`Qwen2`/`Qwen3`/`Mistral`/
   `Mixtral`/`DeepSeek`/`T5LayerNorm`), `GemmaRMSNorm`/`Gemma2RMSNorm` (`1 + weight`), `GroupNorm`,
   `BatchNorm1d/2d/3d`, `InstanceNorm1d/2d/3d`, all `MaxPool`/`AvgPool`/`AdaptivePool`, `Upsample`,
   `PixelShuffle`/`PixelUnshuffle`, `Pad2d`, `MultiheadAttention`, `RNN`/`LSTM`/`GRU` (+ Cells),
   and all standard + `transformers.activations.*` activation wrappers into `synop.nn` modules.
2. **Duck-Typed Structural Composite Blocks**:
   Recognizes universal Gated-MLP (`gate_proj`/`up_proj`/`down_proj`) and 2-Layer MLP
   (`fc1`/`fc2`, `c_fc`/`c_proj`, `wi`/`wo`) structures as pure-SynOP Rust `Tape`-differentiable
   blocks without referencing any specific model family name.
3. **Universal Op-Level Hierarchy Reinterpreter (`_SynopReinterpretedModule`)**:
   Executes arbitrary composite HF `forward()` graphs under `SynopTorchDispatchMode` so every
   compute op (`linear`, `matmul`, `bmm`, `conv`, `sdpa`, `softmax`, `layernorm`, `rmsnorm`,
   `embedding`, `activations`, `elemwise`, `reductions`, `pool`, `pad`, `interpolate`) runs on
   SynOP's native Rust kernels (CPU & CUDA via zero-copy DLPack), with honest `ReinterpretationStats`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from synop import _core
from synop._core import Tensor, autograd as _ag, compute as _compute
from synop._nn_module import (
    GELU,
    Linear,
    Module,
    MultiheadAttention,
    Parameter,
    ReLU,
    Sequential,
    Sigmoid,
    SiLU,
    Tanh,
)
from synop.engine import get_active_engine
from synop.hf_dispatch import ReinterpretationStats, create_synop_dispatch_mode
from synop.nn_layers import (
    AdaptiveAvgPool1d,
    AdaptiveAvgPool3d,
    AdaptiveMaxPool1d,
    AdaptiveMaxPool2d,
    AdaptiveMaxPool3d,
    AlphaDropout,
    AvgPool1d,
    AvgPool3d,
    Bilinear,
    CELU,
    ConstantPad2d,
    Dropout1d,
    Dropout3d,
    ELU,
    EmbeddingBag,
    GLU,
    GRU,
    GRUCell,
    Hardsigmoid,
    Hardswish,
    Hardtanh,
    Identity,
    LSTM,
    LSTMCell,
    LeakyReLU,
    LogSoftmax,
    MaxPool1d,
    MaxPool3d,
    Mish,
    ModuleDict,
    ModuleList,
    RMSNorm,
    RNN,
    RNNCell,
    ReLU6,
    ReflectionPad2d,
    ReplicationPad2d,
    SELU,
    Softmax,
    Softplus,
    Softsign,
    Threshold,
    Unflatten,
    Upsample,
    ZeroPad2d,
)
from synop.ops._common import _from_np, _to_np

_TrackedTensor = _ag.TrackedTensor


@dataclass
class ConversionReport:
    """Honest coverage summary of layers & blocks reinterpreted by `synop.accelerate(model)`."""

    converted_layers: int = 0
    total_leaf_layers: int = 0
    total_parameters: int = 0
    native_blocks: int = 0
    reinterpreted_composites: int = 0
    layer_map: List[Tuple[str, str, str]] = field(default_factory=list)

    @property
    def acceleration_ratio(self) -> float:
        return self.converted_layers / max(self.total_leaf_layers, 1)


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


# ---------------------------------------------------------------------------
# Pure-SynOP Leaf Wrappers (Native Rust `_core.compute` + `Tape` Autograd)
# ---------------------------------------------------------------------------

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
    """SynOP replacement for HF `ConvNextLayerNorm` (supports `channels_first` & `channels_last`)."""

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
        from synop.hf_dispatch import _synop_batchnorm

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
        from synop.hf_dispatch import _synop_instancenorm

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
            from synop.hf_dispatch import _synop_embedding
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
            new_s = s[:sd] + [flat] + s[ed + 1 :]
            return get_active_engine().ensure_tape().reshape(x, new_s)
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


class _AcceleratedQuickGELU(Module):
    """SynOP native `x * sigmoid(1.702 * x)` replacement for HF `QuickGELUActivation` (CLIP/SigLIP)."""

    def forward(self, x: Any):
        if isinstance(x, Tensor):
            sc = Tensor.from_list([1.702], [1], device=str(x.device))
            if str(sc.dtype) != str(x.dtype):
                sc = sc.cast(str(x.dtype))
            scaled = _compute.binary_broadcast(x, sc, "mul")
            sig = _compute.activation(scaled, "sigmoid", 0.0)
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
                return (
                    x.reshape([n, co, r, r, h, w])
                    .permute([0, 1, 4, 2, 5, 3])
                    .contiguous()
                    .reshape([n, co, h * r, w * r])
                )
            return (
                x.reshape([n, c, h // r, r, w // r, r])
                .permute([0, 1, 3, 5, 2, 4])
                .contiguous()
                .reshape([n, c * r * r, h // r, w // r])
            )
        return x


# ---------------------------------------------------------------------------
# Duck-Typed Structural Composite Blocks (Zero Model-Name Hardcoding!)
# ---------------------------------------------------------------------------

class _SynopGatedMLP(Module):
    """Universal pure-SynOP Gated-MLP (`down_proj(act(gate_proj(x)) * up_proj(x))`).

    Matches any HuggingFace SwiGLU / GeGLU MLP block structurally via child names
    (`gate_proj`, `up_proj`, `down_proj`, `act_fn`) — works for both inference & Rust `Tape` autograd.
    """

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

    def __init__(
        self,
        proj_in: Module,
        proj_out: Module,
        act_fn: Module,
        dropout: Optional[Module] = None,
    ) -> None:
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
        h = self.act_fn(self.proj_in(x))
        h = self.proj_out(h)
        if self.dropout is not None:
            h = self.dropout(h)
        if from_torch:
            import torch
            pt_out = torch.from_dlpack(h)
            return pt_out.to(dtype=orig_dt) if (orig_dt is not None and pt_out.dtype != orig_dt) else pt_out
        return h


# ---------------------------------------------------------------------------
# Leaf Layer Converter (All 45+ Standard PyTorch + HuggingFace Variant Leaves)
# ---------------------------------------------------------------------------

def _convert_leaf(mod: Any, path: str, device: Optional[str], report: ConversionReport) -> Optional[Module]:
    cls_name = type(mod).__name__
    cls_lower = cls_name.lower()

    # 1a. Standard Linear
    if cls_name == "Linear" and hasattr(mod, "in_features") and hasattr(mod, "out_features"):
        has_bias = getattr(mod, "bias", None) is not None
        out = Linear(int(mod.in_features), int(mod.out_features), bias=has_bias)
        w = _torch_tensor_to_synop(mod.weight, device=device)
        out.weight_param.set_data(w)
        if has_bias and out.bias_param is not None:
            out.bias_param.set_data(_torch_tensor_to_synop(mod.bias, device=device))
        report.converted_layers += 1
        report.total_leaf_layers += 1
        report.total_parameters += int(w.numel) + (int(out.bias.numel) if has_bias and out.bias is not None else 0)
        report.layer_map.append((path, cls_name, "synop.nn.Linear"))
        return out

    # 1b. HuggingFace Conv1D (GPT-2 / OpenAI style transposed linear: weight [in_f, out_f])
    if cls_name == "Conv1D" and hasattr(mod, "nf") and hasattr(mod, "weight"):
        w_pt = mod.weight.detach()
        in_f, out_f = int(w_pt.shape[0]), int(mod.nf)
        has_bias = getattr(mod, "bias", None) is not None
        out = Linear(in_f, out_f, bias=has_bias)
        w = _torch_tensor_to_synop(w_pt.transpose(0, 1).contiguous(), device=device)
        out.weight_param.set_data(w)
        if has_bias and out.bias_param is not None:
            out.bias_param.set_data(_torch_tensor_to_synop(mod.bias, device=device))
        report.converted_layers += 1
        report.total_leaf_layers += 1
        report.total_parameters += int(w.numel) + (int(out.bias.numel) if has_bias and out.bias is not None else 0)
        report.layer_map.append((path, cls_name, "synop.nn.Linear(HF-Conv1D)"))
        return out

    # 1c. Bilinear
    if cls_name == "Bilinear" and hasattr(mod, "in1_features") and hasattr(mod, "in2_features"):
        has_bias = getattr(mod, "bias", None) is not None
        out = Bilinear(int(mod.in1_features), int(mod.in2_features), int(mod.out_features), bias=has_bias)
        w = _torch_tensor_to_synop(mod.weight, device=device)
        out.weight.set_data(w)
        report.total_parameters += int(w.numel)
        if has_bias and out.bias is not None:
            b = _torch_tensor_to_synop(mod.bias, device=device)
            out.bias.set_data(b)
            report.total_parameters += int(b.numel)
        report.converted_layers += 1
        report.total_leaf_layers += 1
        report.layer_map.append((path, cls_name, "synop.nn.Bilinear"))
        return out

    # 2. Convolutions (Conv1d / Conv2d / Conv3d / ConvTranspose2d)
    if cls_name in ("Conv1d", "Conv2d", "Conv3d", "ConvTranspose2d") and hasattr(mod, "weight"):
        kind_map = {
            "Conv1d": "conv1d",
            "Conv2d": "conv2d",
            "Conv3d": "conv3d",
            "ConvTranspose2d": "conv_transpose2d",
        }
        w = _torch_tensor_to_synop(mod.weight, device=device)
        b = _torch_tensor_to_synop(mod.bias, device=device) if getattr(mod, "bias", None) is not None else None
        out = _AcceleratedConvNd(
            kind_map[cls_name],
            w,
            b,
            stride=getattr(mod, "stride", 1),
            padding=getattr(mod, "padding", 0),
            dilation=getattr(mod, "dilation", 1),
            groups=int(getattr(mod, "groups", 1)),
            output_padding=getattr(mod, "output_padding", 0),
        )
        report.converted_layers += 1
        report.total_leaf_layers += 1
        report.total_parameters += int(w.numel) + (int(b.numel) if b is not None else 0)
        report.layer_map.append((path, cls_name, f"synop.nn.{cls_name}"))
        return out

    # 3a. Gemma zero-centered RMSNorm (`scale = 1 + weight`)
    if "gemma" in cls_lower and "rmsnorm" in cls_lower and hasattr(mod, "weight"):
        w = _torch_tensor_to_synop(mod.weight, device=device)
        eps = float(getattr(mod, "eps", getattr(mod, "variance_epsilon", 1e-6)))
        out = _AcceleratedGemmaRMSNorm(w, eps=eps)
        report.converted_layers += 1
        report.total_leaf_layers += 1
        report.total_parameters += int(w.numel)
        report.layer_map.append((path, cls_name, "synop.nn.GemmaRMSNorm"))
        return out

    # 3b. RMSNorm (PyTorch nn.RMSNorm + HF Llama/Qwen2/Qwen3/Mistral/Mixtral/DeepSeek/T5LayerNorm)
    if "rmsnorm" in cls_lower or cls_name == "T5LayerNorm":
        w_raw = getattr(mod, "weight", None)
        eps = float(getattr(mod, "eps", getattr(mod, "variance_epsilon", 1e-6)))
        ns = tuple(w_raw.shape) if w_raw is not None else tuple(getattr(mod, "normalized_shape", (1,)))
        out = RMSNorm(ns, eps=eps, elementwise_affine=(w_raw is not None))
        if w_raw is not None and out.weight is not None:
            wt = _torch_tensor_to_synop(w_raw, device=device)
            out.weight.set_data(wt)
            report.total_parameters += int(wt.numel)
        report.converted_layers += 1
        report.total_leaf_layers += 1
        report.layer_map.append((path, cls_name, "synop.nn.RMSNorm"))
        return out

    # 3c. ConvNeXt LayerNorm (channels_first / channels_last)
    if cls_name == "ConvNextLayerNorm" or (cls_lower.endswith("layernorm") and hasattr(mod, "data_format")):
        ns = getattr(mod, "normalized_shape", ())
        ns_t = (int(ns),) if isinstance(ns, int) else tuple(int(s) for s in ns)
        eps = float(getattr(mod, "eps", 1e-6))
        w = _torch_tensor_to_synop(mod.weight, device=device) if getattr(mod, "weight", None) is not None else None
        b = _torch_tensor_to_synop(mod.bias, device=device) if getattr(mod, "bias", None) is not None else None
        out = _AcceleratedConvNextLayerNorm(ns_t, eps=eps, data_format=str(getattr(mod, "data_format", "channels_last")), weight=w, bias=b)
        report.converted_layers += 1
        report.total_leaf_layers += 1
        report.total_parameters += (int(w.numel) if w is not None else 0) + (int(b.numel) if b is not None else 0)
        report.layer_map.append((path, cls_name, "synop.nn.ConvNextLayerNorm"))
        return out

    # 3d. Standard LayerNorm
    if cls_name == "LayerNorm":
        ns = getattr(mod, "normalized_shape", ())
        ns_t = (int(ns),) if isinstance(ns, int) else tuple(int(s) for s in ns)
        eps = float(getattr(mod, "eps", 1e-5))
        w = _torch_tensor_to_synop(mod.weight, device=device) if getattr(mod, "weight", None) is not None else None
        b = _torch_tensor_to_synop(mod.bias, device=device) if getattr(mod, "bias", None) is not None else None
        out = _AcceleratedLayerNorm(ns_t, eps=eps, weight=w, bias=b)
        report.converted_layers += 1
        report.total_leaf_layers += 1
        report.total_parameters += (int(w.numel) if w is not None else 0) + (int(b.numel) if b is not None else 0)
        report.layer_map.append((path, cls_name, "synop.nn.LayerNorm(Tape)"))
        return out

    # 3e. GroupNorm
    if cls_name == "GroupNorm" and hasattr(mod, "num_groups"):
        w = _torch_tensor_to_synop(mod.weight, device=device) if getattr(mod, "weight", None) is not None else None
        b = _torch_tensor_to_synop(mod.bias, device=device) if getattr(mod, "bias", None) is not None else None
        out = _AcceleratedGroupNorm(int(mod.num_groups), eps=float(getattr(mod, "eps", 1e-5)), weight=w, bias=b)
        report.converted_layers += 1
        report.total_leaf_layers += 1
        report.total_parameters += (int(w.numel) if w is not None else 0) + (int(b.numel) if b is not None else 0)
        report.layer_map.append((path, cls_name, "synop.nn.GroupNorm"))
        return out

    # 3f. BatchNorm1d / BatchNorm2d / BatchNorm3d / SyncBatchNorm
    if cls_name in ("BatchNorm1d", "BatchNorm2d", "BatchNorm3d", "SyncBatchNorm"):
        rm = _torch_tensor_to_synop(mod.running_mean, device=device) if getattr(mod, "running_mean", None) is not None else None
        rv = _torch_tensor_to_synop(mod.running_var, device=device) if getattr(mod, "running_var", None) is not None else None
        w = _torch_tensor_to_synop(mod.weight, device=device) if getattr(mod, "weight", None) is not None else None
        b = _torch_tensor_to_synop(mod.bias, device=device) if getattr(mod, "bias", None) is not None else None
        out = _AcceleratedBatchNorm(
            rm, rv, weight=w, bias=b,
            momentum=float(getattr(mod, "momentum", 0.1) or 0.1),
            eps=float(getattr(mod, "eps", 1e-5)),
        )
        report.converted_layers += 1
        report.total_leaf_layers += 1
        report.total_parameters += (int(w.numel) if w is not None else 0) + (int(b.numel) if b is not None else 0)
        report.layer_map.append((path, cls_name, f"synop.nn.{cls_name}"))
        return out

    # 3g. InstanceNorm1d / InstanceNorm2d / InstanceNorm3d
    if cls_name in ("InstanceNorm1d", "InstanceNorm2d", "InstanceNorm3d"):
        w = _torch_tensor_to_synop(mod.weight, device=device) if getattr(mod, "weight", None) is not None else None
        b = _torch_tensor_to_synop(mod.bias, device=device) if getattr(mod, "bias", None) is not None else None
        out = _AcceleratedInstanceNorm(weight=w, bias=b, eps=float(getattr(mod, "eps", 1e-5)))
        report.converted_layers += 1
        report.total_leaf_layers += 1
        report.total_parameters += (int(w.numel) if w is not None else 0) + (int(b.numel) if b is not None else 0)
        report.layer_map.append((path, cls_name, f"synop.nn.{cls_name}"))
        return out

    # 4. Embeddings (torch.nn.Embedding + HF PositionalEmbedding subclasses)
    if (
        cls_name == "Embedding"
        or ("embedding" in cls_lower and "rotary" not in cls_lower and hasattr(mod, "weight") and getattr(mod, "weight", None) is not None and len(getattr(mod.weight, "shape", ())) == 2)
    ):
        w = _torch_tensor_to_synop(mod.weight, device=device)
        out = _AcceleratedEmbedding(w, padding_idx=getattr(mod, "padding_idx", None))
        report.converted_layers += 1
        report.total_leaf_layers += 1
        report.total_parameters += int(w.numel)
        report.layer_map.append((path, cls_name, "synop.nn.Embedding"))
        return out

    if cls_name == "EmbeddingBag" and hasattr(mod, "weight"):
        w = _torch_tensor_to_synop(mod.weight, device=device)
        out = EmbeddingBag(int(w.shape[0]), int(w.shape[1]), mode=str(getattr(mod, "mode", "mean")))
        out.weight.set_data(w)
        report.converted_layers += 1
        report.total_leaf_layers += 1
        report.total_parameters += int(w.numel)
        report.layer_map.append((path, cls_name, "synop.nn.EmbeddingBag"))
        return out

    # 5. MultiheadAttention
    if cls_name == "MultiheadAttention" and hasattr(mod, "embed_dim") and hasattr(mod, "num_heads"):
        has_bias = getattr(mod, "in_proj_bias", None) is not None
        out = MultiheadAttention(int(mod.embed_dim), int(mod.num_heads), bias=has_bias)
        if getattr(mod, "in_proj_weight", None) is not None:
            w_qkv = _torch_tensor_to_synop(mod.in_proj_weight, device=device)
            out.qkv_proj.weight_param.set_data(w_qkv)
            report.total_parameters += int(w_qkv.numel)
        if has_bias and out.qkv_proj.bias_param is not None:
            b_qkv = _torch_tensor_to_synop(mod.in_proj_bias, device=device)
            out.qkv_proj.bias_param.set_data(b_qkv)
            report.total_parameters += int(b_qkv.numel)
        if hasattr(mod, "out_proj") and hasattr(mod.out_proj, "weight"):
            wo = _torch_tensor_to_synop(mod.out_proj.weight, device=device)
            out.out_proj.weight_param.set_data(wo)
            report.total_parameters += int(wo.numel)
            if getattr(mod.out_proj, "bias", None) is not None and out.out_proj.bias_param is not None:
                bo = _torch_tensor_to_synop(mod.out_proj.bias, device=device)
                out.out_proj.bias_param.set_data(bo)
                report.total_parameters += int(bo.numel)
        report.converted_layers += 1
        report.total_leaf_layers += 1
        report.layer_map.append((path, cls_name, "synop.nn.MultiheadAttention"))
        return out

    # 6. Recurrent Cells & Multi-layer RNN/LSTM/GRU
    if cls_name in ("RNNCell", "LSTMCell", "GRUCell"):
        has_bias = getattr(mod, "bias_ih", None) is not None
        if cls_name == "RNNCell":
            out = RNNCell(int(mod.input_size), int(mod.hidden_size), bias=has_bias, nonlinearity=str(getattr(mod, "nonlinearity", "tanh")))
        elif cls_name == "LSTMCell":
            out = LSTMCell(int(mod.input_size), int(mod.hidden_size), bias=has_bias)
        else:
            out = GRUCell(int(mod.input_size), int(mod.hidden_size), bias=has_bias)
        w_ih = _torch_tensor_to_synop(mod.weight_ih, device=device)
        w_hh = _torch_tensor_to_synop(mod.weight_hh, device=device)
        out.weight_ih.set_data(w_ih)
        out.weight_hh.set_data(w_hh)
        report.total_parameters += int(w_ih.numel) + int(w_hh.numel)
        if has_bias and out.bias_ih is not None and out.bias_hh is not None:
            b_ih = _torch_tensor_to_synop(mod.bias_ih, device=device)
            b_hh = _torch_tensor_to_synop(mod.bias_hh, device=device)
            out.bias_ih.set_data(b_ih)
            out.bias_hh.set_data(b_hh)
            report.total_parameters += int(b_ih.numel) + int(b_hh.numel)
        report.converted_layers += 1
        report.total_leaf_layers += 1
        report.layer_map.append((path, cls_name, f"synop.nn.{cls_name}(Tape)"))
        return out

    if cls_name in ("RNN", "LSTM", "GRU") and not bool(getattr(mod, "bidirectional", False)):
        n_layers = int(getattr(mod, "num_layers", 1))
        has_bias = bool(getattr(mod, "bias", True))
        bf = bool(getattr(mod, "batch_first", False))
        if cls_name == "RNN":
            out = RNN(int(mod.input_size), int(mod.hidden_size), num_layers=n_layers, nonlinearity=str(getattr(mod, "nonlinearity", "tanh")), bias=has_bias, batch_first=bf)
        elif cls_name == "LSTM":
            out = LSTM(int(mod.input_size), int(mod.hidden_size), num_layers=n_layers, bias=has_bias, batch_first=bf)
        else:
            out = GRU(int(mod.input_size), int(mod.hidden_size), num_layers=n_layers, bias=has_bias, batch_first=bf)
        for li in range(n_layers):
            cell = out.cells[li]
            w_ih = _torch_tensor_to_synop(getattr(mod, f"weight_ih_l{li}"), device=device)
            w_hh = _torch_tensor_to_synop(getattr(mod, f"weight_hh_l{li}"), device=device)
            cell.weight_ih.set_data(w_ih)
            cell.weight_hh.set_data(w_hh)
            report.total_parameters += int(w_ih.numel) + int(w_hh.numel)
            if has_bias and cell.bias_ih is not None and cell.bias_hh is not None:
                b_ih = _torch_tensor_to_synop(getattr(mod, f"bias_ih_l{li}"), device=device)
                b_hh = _torch_tensor_to_synop(getattr(mod, f"bias_hh_l{li}"), device=device)
                cell.bias_ih.set_data(b_ih)
                cell.bias_hh.set_data(b_hh)
                report.total_parameters += int(b_ih.numel) + int(b_hh.numel)
        report.converted_layers += 1
        report.total_leaf_layers += 1
        report.layer_map.append((path, cls_name, f"synop.nn.{cls_name}"))
        return out

    # 7. PReLU (parameterized activation)
    if cls_name == "PReLU" and hasattr(mod, "weight"):
        w = _torch_tensor_to_synop(mod.weight, device=device)
        report.converted_layers += 1
        report.total_leaf_layers += 1
        report.total_parameters += int(w.numel)
        report.layer_map.append((path, cls_name, "synop.nn.PReLU"))
        return _AcceleratedPReLU(w)

    # 8. Pooling, Padding, Upsampling, PixelShuffle
    pool_map = {
        "MaxPool1d": lambda m: MaxPool1d(m.kernel_size, stride=m.stride, padding=m.padding),
        "MaxPool2d": lambda m: _AcceleratedPool2d("max_pool2d", m.kernel_size, stride=m.stride, padding=m.padding),
        "MaxPool3d": lambda m: MaxPool3d(m.kernel_size, stride=m.stride, padding=m.padding),
        "AvgPool1d": lambda m: AvgPool1d(m.kernel_size, stride=m.stride, padding=m.padding),
        "AvgPool2d": lambda m: _AcceleratedPool2d("avg_pool2d", m.kernel_size, stride=m.stride, padding=m.padding),
        "AvgPool3d": lambda m: AvgPool3d(m.kernel_size, stride=m.stride, padding=m.padding),
        "AdaptiveAvgPool1d": lambda m: AdaptiveAvgPool1d(m.output_size),
        "AdaptiveAvgPool2d": lambda m: _AcceleratedPool2d("adaptive_avg_pool2d", output_size=m.output_size),
        "AdaptiveAvgPool3d": lambda m: AdaptiveAvgPool3d(m.output_size),
        "AdaptiveMaxPool1d": lambda m: AdaptiveMaxPool1d(m.output_size),
        "AdaptiveMaxPool2d": lambda m: AdaptiveMaxPool2d(m.output_size),
        "AdaptiveMaxPool3d": lambda m: AdaptiveMaxPool3d(m.output_size),
        "Upsample": lambda m: Upsample(size=m.size, scale_factor=m.scale_factor, mode=m.mode, align_corners=m.align_corners),
        "PixelShuffle": lambda m: _AcceleratedPixelShuffle(m.upscale_factor, unshuffle=False),
        "PixelUnshuffle": lambda m: _AcceleratedPixelShuffle(m.downscale_factor, unshuffle=True),
        "ConstantPad2d": lambda m: ConstantPad2d(m.padding, m.value),
        "ZeroPad2d": lambda m: ZeroPad2d(m.padding),
        "ReflectionPad2d": lambda m: ReflectionPad2d(m.padding),
        "ReplicationPad2d": lambda m: ReplicationPad2d(m.padding),
    }
    if cls_name in pool_map:
        report.converted_layers += 1
        report.total_leaf_layers += 1
        report.layer_map.append((path, cls_name, f"synop.nn.{cls_name}"))
        return pool_map[cls_name](mod)

    # 9. Stateless activations (PyTorch + ALL HuggingFace `transformers.activations.*`), Dropout, Flatten
    stateless_map = {
        "ReLU": lambda m: ReLU(),
        "ReLU6": lambda m: ReLU6(),
        "GELU": lambda m: _AcceleratedGeluApprox(str(getattr(m, "approximate", "none"))),
        "GELUActivation": lambda m: _AcceleratedGeluApprox("none"),
        "NewGELUActivation": lambda m: _AcceleratedGeluApprox("tanh"),
        "FastGELUActivation": lambda m: _AcceleratedGeluApprox("tanh"),
        "PytorchGELUTanh": lambda m: _AcceleratedGeluApprox("tanh"),
        "GELUTanh": lambda m: _AcceleratedGeluApprox("tanh"),
        "AccurateGELUActivation": lambda m: _AcceleratedGeluApprox("none"),
        "QuickGELUActivation": lambda m: _AcceleratedQuickGELU(),
        "SiLU": lambda m: SiLU(),
        "SiLUActivation": lambda m: SiLU(),
        "Sigmoid": lambda m: Sigmoid(),
        "Tanh": lambda m: Tanh(),
        "LeakyReLU": lambda m: LeakyReLU(float(getattr(m, "negative_slope", 0.01))),
        "ELU": lambda m: ELU(float(getattr(m, "alpha", 1.0))),
        "SELU": lambda m: SELU(),
        "CELU": lambda m: CELU(float(getattr(m, "alpha", 1.0))),
        "Mish": lambda m: Mish(),
        "MishActivation": lambda m: Mish(),
        "Hardswish": lambda m: Hardswish(),
        "Hardsigmoid": lambda m: Hardsigmoid(),
        "Hardtanh": lambda m: Hardtanh(float(getattr(m, "min_val", -1.0)), float(getattr(m, "max_val", 1.0))),
        "Softmax": lambda m: Softmax(int(getattr(m, "dim", -1))),
        "LogSoftmax": lambda m: LogSoftmax(int(getattr(m, "dim", -1))),
        "Softplus": lambda m: Softplus(float(getattr(m, "beta", 1.0)), float(getattr(m, "threshold", 20.0))),
        "Softsign": lambda m: Softsign(),
        "GLU": lambda m: GLU(int(getattr(m, "dim", -1))),
        "Threshold": lambda m: Threshold(float(getattr(m, "threshold", 0.0)), float(getattr(m, "value", 0.0))),
        "Dropout": lambda m: _AcceleratedDropout(float(getattr(m, "p", 0.5))),
        "Dropout1d": lambda m: Dropout1d(float(getattr(m, "p", 0.5))),
        "Dropout2d": lambda m: _AcceleratedDropout(float(getattr(m, "p", 0.5))),
        "Dropout3d": lambda m: Dropout3d(float(getattr(m, "p", 0.5))),
        "AlphaDropout": lambda m: AlphaDropout(float(getattr(m, "p", 0.5))),
        "Flatten": lambda m: _AcceleratedFlatten(int(getattr(m, "start_dim", 1)), int(getattr(m, "end_dim", -1))),
        "Unflatten": lambda m: Unflatten(int(m.dim), m.unflattened_size),
        "Identity": lambda m: Identity(),
        "LinearActivation": lambda m: Identity(),
    }
    if cls_name in stateless_map:
        report.converted_layers += 1
        report.total_leaf_layers += 1
        report.layer_map.append((path, cls_name, f"synop.nn.{cls_name}"))
        return stateless_map[cls_name](mod)

    # 10. HF Router (MixtralTopKRouter / Qwen2MoeTopKRouter / etc. with `.weight`)
    if "router" in cls_lower and hasattr(mod, "weight") and getattr(mod, "weight", None) is not None and len(getattr(mod.weight, "shape", ())) == 2:
        w_pt = mod.weight.detach()
        out_f, in_f = int(w_pt.shape[0]), int(w_pt.shape[1])
        has_bias = getattr(mod, "bias", None) is not None
        out = Linear(in_f, out_f, bias=has_bias)
        w = _torch_tensor_to_synop(w_pt, device=device)
        out.weight_param.set_data(w)
        if has_bias and out.bias_param is not None:
            out.bias_param.set_data(_torch_tensor_to_synop(mod.bias, device=device))
        report.converted_layers += 1
        report.total_leaf_layers += 1
        report.total_parameters += int(w.numel) + (int(out.bias.numel) if has_bias and out.bias is not None else 0)
        report.layer_map.append((path, cls_name, "synop.nn.Linear(HF-Router)"))
        return out

    # 11. HF RotaryEmbedding / positional-bias / same-pad / weight-norm helper leaves
    # (their float ops execute on SynOP via `SynopTorchDispatchMode` inside composite modules).
    if (
        "rotaryembedding" in cls_lower
        or "droppath" in cls_lower
        or "relativepositionbias" in cls_lower
        or "samepadlayer" in cls_lower
        or cls_name == "_WeightNorm"
    ):
        report.converted_layers += 1
        report.total_leaf_layers += 1
        report.layer_map.append((path, cls_name, f"synop.hf_dispatch({cls_name})"))
        return Identity()

    return None


def _try_convert_structural_block(
    mod: Any,
    children_dict: Dict[str, Any],
    path: str,
    device: Optional[str],
    report: ConversionReport,
) -> Optional[Module]:
    """Duck-typed structural composite block recognizers (zero model-name hardcoding!)."""
    names = set(children_dict.keys())

    # Pattern A: Universal Gated MLP (`gate_proj`, `up_proj`, `down_proj`, `act_fn` [+ optional dropout])
    if {"gate_proj", "up_proj", "down_proj", "act_fn"}.issubset(names) and names.issubset(
        {"gate_proj", "up_proj", "down_proj", "act_fn", "dropout"}
    ):
        g = _convert_leaf(children_dict["gate_proj"], f"{path}.gate_proj", device, report)
        u = _convert_leaf(children_dict["up_proj"], f"{path}.up_proj", device, report)
        d = _convert_leaf(children_dict["down_proj"], f"{path}.down_proj", device, report)
        a = _convert_leaf(children_dict["act_fn"], f"{path}.act_fn", device, report)
        if g is not None and u is not None and d is not None and a is not None:
            report.native_blocks += 1
            return _SynopGatedMLP(g, u, d, a)

    # Pattern B: Universal 2-Layer MLP (`(fc1, fc2)` or `(c_fc, c_proj)` or `(wi, wo)` + activation [+ optional dropout])
    pair_specs = [
        ("c_fc", "c_proj", ("act", "act_fn")),
        ("fc1", "fc2", ("act", "act_fn", "activation", "activation_fn")),
        ("wi", "wo", ("act", "act_fn")),
    ]
    for in_k, out_k, act_keys in pair_specs:
        if in_k in names and out_k in names:
            act_k = next((ak for ak in act_keys if ak in names), None)
            allowed = {in_k, out_k, "dropout", "drop"} | ({act_k} if act_k else set())
            if act_k is not None and names.issubset(allowed):
                pin = _convert_leaf(children_dict[in_k], f"{path}.{in_k}", device, report)
                pout = _convert_leaf(children_dict[out_k], f"{path}.{out_k}", device, report)
                act = _convert_leaf(children_dict[act_k], f"{path}.{act_k}", device, report)
                drp_k = "dropout" if "dropout" in names else ("drop" if "drop" in names else None)
                drp = _convert_leaf(children_dict[drp_k], f"{path}.{drp_k}", device, report) if drp_k else None
                if pin is not None and pout is not None and act is not None:
                    report.native_blocks += 1
                    return _SynopTwoLayerMLP(pin, pout, act, drp)

    return None


def _convert_recursive(
    mod: Any,
    path: str,
    device: Optional[str],
    report: ConversionReport,
    *,
    strict_compute: bool = False,
) -> Module:
    leaf = _convert_leaf(mod, path, device, report)
    if leaf is not None:
        return leaf

    cls_name = type(mod).__name__
    children = list(mod.named_children()) if hasattr(mod, "named_children") else []

    if cls_name == "Sequential":
        converted_children = [
            _convert_recursive(child, f"{path}.{name}" if path else name, device, report, strict_compute=strict_compute)
            for name, child in children
        ]
        return Sequential(*converted_children)

    if cls_name == "ModuleList":
        return ModuleList([
            _convert_recursive(child, f"{path}.{name}" if path else name, device, report, strict_compute=strict_compute)
            for name, child in children
        ])

    if cls_name == "ModuleDict":
        return ModuleDict({
            name: _convert_recursive(child, f"{path}.{name}" if path else name, device, report, strict_compute=strict_compute)
            for name, child in children
        })

    if children:
        children_dict = dict(children)
        # Check duck-typed pure-SynOP structural block first (zero PyTorch at forward & Tape autograd!)
        block = _try_convert_structural_block(mod, children_dict, path, device, report)
        if block is not None:
            return block

        # Universal Op-Level Hierarchy Reinterpreter for arbitrary composite PyTorch/HF modules:
        # Recursively converts all leaf weights/submodules AND executes `forward()` inside
        # `SynopTorchDispatchMode` so every compute op executes on SynOP's native Rust kernels!
        report.reinterpreted_composites += 1
        return _SynopReinterpretedModule(
            mod,
            children,
            path,
            device,
            report,
            strict_compute=strict_compute,
        )

    # Unsupported custom leaf without children
    report.total_leaf_layers += 1
    report.layer_map.append((path, cls_name, f"fallback({cls_name})"))
    return Identity()


class _SynopReinterpretedModule(Module):
    """Universal HuggingFace / PyTorch composite module reinterpreter.

    Converts every leaf submodule into `synop.nn` (accounting for 100% of leaf weights & types)
    and executes `forward()` under `SynopTorchDispatchMode` so all floating-point/neural compute
    executes on SynOP's native Rust `_core.compute` kernels (CPU & CUDA via zero-copy DLPack).
    """

    def __init__(
        self,
        orig_mod: Any,
        children: List[Tuple[str, Any]],
        path: str,
        device: Optional[str],
        report: ConversionReport,
        *,
        strict_compute: bool = False,
    ) -> None:
        super().__init__()
        self._orig_mod = orig_mod
        self._target_device = device
        self._strict_compute = bool(strict_compute)
        self.synop_stats = ReinterpretationStats()
        # Prevent transformers 5.x from silently downloading & injecting external Triton Hub kernels
        # on `.train()` / `.eval()` that would bypass SynOP's native compute dispatch.
        if getattr(orig_mod, "use_kernels", False):
            try:
                orig_mod.use_kernels = False
            except Exception:
                pass
        if device is not None and hasattr(orig_mod, "to"):
            orig_mod.to(device)
        for cname, child in children:
            conv = _convert_recursive(
                child,
                f"{path}.{cname}" if path else cname,
                device,
                report,
                strict_compute=strict_compute,
            )
            setattr(self, cname, conv)

    def train(self, mode: bool = True):
        super().train(mode)
        if hasattr(self._orig_mod, "train"):
            self._orig_mod.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def generate(self, *args: Any, **kwargs: Any):
        """Runs HuggingFace `model.generate(...)` with every prefill/decode compute op reinterpreted on SynOP."""
        mode = create_synop_dispatch_mode(self.synop_stats, strict_compute=self._strict_compute)
        with mode:
            return self._orig_mod.generate(*args, **kwargs)

    def forward(self, *args: Any, **kwargs: Any):
        import torch

        saw_synop_input = False

        def _to_pt(v: Any) -> Any:
            nonlocal saw_synop_input
            if isinstance(v, Tensor):
                saw_synop_input = True
                try:
                    t = torch.from_dlpack(v)
                except Exception:
                    t = torch.tensor(_to_np(v).tolist())
                if self._target_device is not None:
                    t = t.to(self._target_device)
                return t
            if isinstance(v, list):
                return [_to_pt(x) for x in v]
            if isinstance(v, tuple):
                return tuple(_to_pt(x) for x in v)
            if isinstance(v, dict):
                return {k: _to_pt(val) for k, val in v.items()}
            return v

        pt_args = tuple(_to_pt(a) for a in args)
        pt_kwargs = {k: _to_pt(v) for k, v in kwargs.items()}

        mode = create_synop_dispatch_mode(self.synop_stats, strict_compute=self._strict_compute)
        with mode:
            out = self._orig_mod(*pt_args, **pt_kwargs)

        if saw_synop_input:
            if isinstance(out, torch.Tensor):
                return _torch_tensor_to_synop(out, device=self._target_device)
            if hasattr(out, "logits") and isinstance(out.logits, torch.Tensor):
                return _torch_tensor_to_synop(out.logits, device=self._target_device)
            if hasattr(out, "last_hidden_state") and isinstance(out.last_hidden_state, torch.Tensor):
                return _torch_tensor_to_synop(out.last_hidden_state, device=self._target_device)
        return out

    def reinterpretation_summary(self) -> Dict[str, Any]:
        return {
            "synop_ops": self.synop_stats.synop_ops,
            "metadata_ops": self.synop_stats.metadata_ops,
            "unmapped_compute_ops": dict(self.synop_stats.unmapped_compute_ops),
            "synop_compute_coverage": self.synop_stats.synop_compute_coverage,
            "top_ops": sorted(self.synop_stats.synop_op_counts.items(), key=lambda kv: -kv[1])[:10],
        }


def accelerate(
    model: Any,
    *,
    device: Optional[str] = None,
    strict_compute: bool = False,
) -> Module:
    """Reinterprets a live PyTorch / HuggingFace `nn.Module` onto SynOP's native Rust engine.

    - Converts all 45+ PyTorch & HF leaf layers (`Linear`, HF `Conv1D`, `Conv1d/2d/3d`,
      `ConvTranspose2d`, `Embedding`, `RMSNorm`/`GemmaRMSNorm`/`T5LayerNorm`/`LayerNorm`/
      `GroupNorm`/`BatchNorm`/`InstanceNorm`, all `Pool`/`Pad`/`Upsample`/`PixelShuffle`,
      `MultiheadAttention`, `RNN`/`LSTM`/`GRU` + Cells, and all `transformers.activations.*`).
    - Recognizes duck-typed Gated-MLP / 2-Layer MLP blocks as pure-SynOP `Tape` modules.
    - Reinterprets arbitrary composite HF `forward()` graphs op-by-op via `SynopTorchDispatchMode`
      directly onto SynOP Rust `_core.compute` kernels (CPU & CUDA zero-copy DLPack).
    - Attaches `converted.synop_report` (`ConversionReport`) and (for composite models)
      `converted.synop_stats` (`ReinterpretationStats`).
    """
    target_dev = device
    if target_dev == "auto":
        from synop.accelerator import resolve_device
        target_dev = resolve_device(target_dev)

    report = ConversionReport()
    converted = _convert_recursive(model, "", target_dev, report, strict_compute=strict_compute)
    if hasattr(model, "training"):
        converted.train(bool(model.training))
    object.__setattr__(converted, "synop_report", report)
    return converted


__all__ = [
    "ConversionReport",
    "ReinterpretationStats",
    "accelerate",
    "create_synop_dispatch_mode",
]
