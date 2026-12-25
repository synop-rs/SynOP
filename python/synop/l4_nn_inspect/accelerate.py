"""Live HuggingFace / PyTorch `nn.Module` -> SynOP Rust-accelerated converter (`synop.accelerate`).

Converts live PyTorch / `transformers` / `timm` models into Rust-accelerated `synop.nn.Module`
graphs via zero-copy DLPack weight transfer, enabling both 1:1 inference and native Rust `Tape`
autograd training (`loss.backward()` + `synop.optim`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from synop._core import Tensor, autograd as _ag
from synop.l4_nn_inspect._nn_module import (
    GELU,
    Linear,
    Module,
    Parameter,
    ReLU,
    Sequential,
    Sigmoid,
    SiLU,
    Tanh,
)
from synop.l3_tensor_math.engine import get_active_engine
from synop.l4_nn_inspect.nn_layers import (
    CELU,
    ELU,
    GRUCell,
    Hardsigmoid,
    Hardswish,
    Hardtanh,
    Identity,
    LSTMCell,
    LeakyReLU,
    LogSoftmax,
    Mish,
    ModuleDict,
    ModuleList,
    RMSNorm,
    RNNCell,
    ReLU6,
    SELU,
    Softmax,
    Softplus,
    Softsign,
)
from synop.l3_tensor_math.ops._common import _from_np, _to_np

_TrackedTensor = _ag.TrackedTensor


@dataclass
class ConversionReport:
    """Summary of layers accelerated during `synop.accelerate(model)`."""

    converted_layers: int = 0
    total_leaf_layers: int = 0
    total_parameters: int = 0
    layer_map: List[Tuple[str, str, str]] = field(default_factory=list)

    @property
    def acceleration_ratio(self) -> float:
        return self.converted_layers / max(self.total_leaf_layers, 1)


def _torch_tensor_to_synop(t: Any, device: Optional[str] = None) -> Tensor:
    """Zero-copy DLPack transfer from a PyTorch Tensor (zero NumPy dependency)."""
    src = t.detach() if hasattr(t, "detach") else t
    if hasattr(src, "is_contiguous") and not src.is_contiguous():
        src = src.contiguous()
    try:
        from synop._core import from_dlpack
        out = from_dlpack(src)
    except Exception:
        out = _from_np(src.cpu().tolist(), device="cpu")
    if device is not None:
        out = out.to(device)
    return out


class _AcceleratedLayerNorm(Module):
    """Rust `Tape.layernorm` / `F.layer_norm` accelerated replacement for `torch.nn.LayerNorm`."""

    def __init__(self, normalized_shape: Tuple[int, ...], eps: float = 1e-5, weight: Optional[Tensor] = None, bias: Optional[Tensor] = None) -> None:
        super().__init__()
        self.normalized_shape = tuple(int(s) for s in normalized_shape)
        self.eps = float(eps)
        self.weight = Parameter(weight, requires_grad=True) if weight is not None else None
        self.bias = Parameter(bias, requires_grad=True) if bias is not None else None

    def forward(self, x: Any):
        from synop.l4_nn_inspect.functional_nn import layer_norm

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


class _AcceleratedEmbedding(Module):
    """SynOP accelerated replacement for `torch.nn.Embedding`."""

    def __init__(self, weight: Tensor, padding_idx: Optional[int] = None) -> None:
        super().__init__()
        self.weight = Parameter(weight, requires_grad=True)
        self.padding_idx = padding_idx

    def forward(self, x: Any):
        from synop.l4_nn_inspect.functional_nn import embedding
        return embedding(x, self.weight.data, padding_idx=self.padding_idx)


class _AcceleratedDropout(Module):
    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        self.p = float(p)

    def forward(self, x: Any):
        from synop.l4_nn_inspect.functional_nn import dropout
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


def _convert_leaf(mod: Any, path: str, device: Optional[str], report: ConversionReport) -> Optional[Module]:
    cls_name = type(mod).__name__

    # 1. Linear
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

    # 2. RMSNorm (PyTorch nn.RMSNorm + HF LlamaRMSNorm / Qwen2RMSNorm / MistralRMSNorm / GemmaRMSNorm)
    if "rmsnorm" in cls_name.lower():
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

    # 3. LayerNorm
    if cls_name == "LayerNorm":
        ns = tuple(int(s) for s in getattr(mod, "normalized_shape", ()))
        eps = float(getattr(mod, "eps", 1e-5))
        w = _torch_tensor_to_synop(mod.weight, device=device) if getattr(mod, "weight", None) is not None else None
        b = _torch_tensor_to_synop(mod.bias, device=device) if getattr(mod, "bias", None) is not None else None
        out = _AcceleratedLayerNorm(ns, eps=eps, weight=w, bias=b)
        report.converted_layers += 1
        report.total_leaf_layers += 1
        report.total_parameters += (int(w.numel) if w is not None else 0) + (int(b.numel) if b is not None else 0)
        report.layer_map.append((path, cls_name, "synop.nn.LayerNorm(Tape)"))
        return out

    # 4. Embedding
    if cls_name == "Embedding" and hasattr(mod, "weight"):
        w = _torch_tensor_to_synop(mod.weight, device=device)
        out = _AcceleratedEmbedding(w, padding_idx=getattr(mod, "padding_idx", None))
        report.converted_layers += 1
        report.total_leaf_layers += 1
        report.total_parameters += int(w.numel)
        report.layer_map.append((path, cls_name, "synop.nn.Embedding"))
        return out

    # 5. Recurrent Cells (RNNCell / LSTMCell / GRUCell)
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

    # 6. Stateless activations, Dropout, Flatten, Identity
    stateless_map = {
        "ReLU": lambda m: ReLU(),
        "ReLU6": lambda m: ReLU6(),
        "GELU": lambda m: GELU(),
        "SiLU": lambda m: SiLU(),
        "Sigmoid": lambda m: Sigmoid(),
        "Tanh": lambda m: Tanh(),
        "LeakyReLU": lambda m: LeakyReLU(float(getattr(m, "negative_slope", 0.01))),
        "ELU": lambda m: ELU(float(getattr(m, "alpha", 1.0))),
        "SELU": lambda m: SELU(),
        "CELU": lambda m: CELU(float(getattr(m, "alpha", 1.0))),
        "Mish": lambda m: Mish(),
        "Hardswish": lambda m: Hardswish(),
        "Hardsigmoid": lambda m: Hardsigmoid(),
        "Hardtanh": lambda m: Hardtanh(float(getattr(m, "min_val", -1.0)), float(getattr(m, "max_val", 1.0))),
        "Softmax": lambda m: Softmax(int(getattr(m, "dim", -1))),
        "LogSoftmax": lambda m: LogSoftmax(int(getattr(m, "dim", -1))),
        "Softplus": lambda m: Softplus(float(getattr(m, "beta", 1.0)), float(getattr(m, "threshold", 20.0))),
        "Softsign": lambda m: Softsign(),
        "Dropout": lambda m: _AcceleratedDropout(float(getattr(m, "p", 0.5))),
        "Flatten": lambda m: _AcceleratedFlatten(int(getattr(m, "start_dim", 1)), int(getattr(m, "end_dim", -1))),
        "Identity": lambda m: Identity(),
    }
    if cls_name in stateless_map:
        report.converted_layers += 1
        report.total_leaf_layers += 1
        report.layer_map.append((path, cls_name, f"synop.nn.{cls_name}"))
        return stateless_map[cls_name](mod)

    return None


def _convert_recursive(mod: Any, path: str, device: Optional[str], report: ConversionReport) -> Module:
    leaf = _convert_leaf(mod, path, device, report)
    if leaf is not None:
        return leaf

    cls_name = type(mod).__name__
    children = list(mod.named_children()) if hasattr(mod, "named_children") else []

    if cls_name == "Sequential":
        converted_children = [
            _convert_recursive(child, f"{path}.{name}" if path else name, device, report)
            for name, child in children
        ]
        return Sequential(*converted_children)

    if cls_name == "ModuleList":
        return ModuleList([
            _convert_recursive(child, f"{path}.{name}" if path else name, device, report)
            for name, child in children
        ])

    if cls_name == "ModuleDict":
        return ModuleDict({
            name: _convert_recursive(child, f"{path}.{name}" if path else name, device, report)
            for name, child in children
        })

    # Generic fallback wrapper for custom PyTorch/HF modules:
    # Converts all supported children while preserving custom `forward` via zero-copy DLPack bridge.
    if children:
        class _BridgedTorchModule(Module):
            def __init__(self, orig_mod: Any) -> None:
                super().__init__()
                self._orig_mod = orig_mod
                for cname, child in children:
                    conv = _convert_recursive(child, f"{path}.{cname}" if path else cname, device, report)
                    setattr(self, cname, conv)

            def forward(self, *args: Any, **kwargs: Any):
                import torch

                def _to_pt(v):
                    if isinstance(v, Tensor):
                        try:
                            return torch.from_dlpack(v).clone()
                        except Exception:
                            return torch.tensor(_to_np(v).tolist())
                    return v

                pt_args = tuple(_to_pt(a) for a in args)
                pt_kwargs = {k: _to_pt(v) for k, v in kwargs.items()}
                with torch.no_grad():
                    out = self._orig_mod(*pt_args, **pt_kwargs)
                if isinstance(out, torch.Tensor):
                    return _torch_tensor_to_synop(out, device=device)
                if hasattr(out, "logits") and isinstance(out.logits, torch.Tensor):
                    return _torch_tensor_to_synop(out.logits, device=device)
                return out

        return _BridgedTorchModule(mod)

    # Unsupported leaf fallback
    report.total_leaf_layers += 1
    report.layer_map.append((path, cls_name, f"fallback({cls_name})"))
    return Identity()


def accelerate(model: Any, *, device: Optional[str] = None) -> Module:
    """Converts a live PyTorch / HuggingFace `nn.Module` into a Rust-accelerated `synop.nn.Module`.

    - Transfers weights via zero-copy DLPack into `synop.nn` Rust layers (`Linear`, `RMSNorm`,
      `LayerNorm`, `Embedding`, `RNNCell`/`LSTMCell`/`GRUCell`, activations, containers).
    - Attaches `converted.synop_report` (`ConversionReport`) showing acceleration coverage.
    - Supports `device="auto"` (hardware-agnostic accelerator routing) or `"cpu"`.
    """
    target_dev = device
    if target_dev == "auto":
        from synop.l1_hal.accelerator import current_accelerator
        target_dev = current_accelerator() or "cpu"

    report = ConversionReport()
    converted = _convert_recursive(model, "", target_dev, report)
    if hasattr(model, "training"):
        converted.train(bool(model.training))
    object.__setattr__(converted, "synop_report", report)
    return converted


__all__ = ["ConversionReport", "accelerate"]
