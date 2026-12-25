"""45+ leaf layer converter & duck-typed structural block recognizer (`synop.hf.leaf_converter`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from synop._nn_module import Linear, Module, MultiheadAttention, ReLU, Sigmoid, SiLU, Tanh
from synop.hf.wrappers import (
    _AcceleratedBatchNorm,
    _AcceleratedConvNd,
    _AcceleratedConvNextLayerNorm,
    _AcceleratedDropout,
    _AcceleratedEmbedding,
    _AcceleratedFlatten,
    _AcceleratedGeluApprox,
    _AcceleratedGemmaRMSNorm,
    _AcceleratedGroupNorm,
    _AcceleratedInstanceNorm,
    _AcceleratedLayerNorm,
    _AcceleratedPReLU,
    _AcceleratedPixelShuffle,
    _AcceleratedPool2d,
    _AcceleratedQuickGELU,
    _AcceleratedReLUSquared,
    _SynopGatedMLP,
    _SynopTwoLayerMLP,
    _torch_tensor_to_synop,
)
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


@dataclass
class ConversionReport:
    """Honest coverage summary of layers & blocks reinterpreted by `synop.accelerate(model)`."""

    converted_layers: int = 0
    native_leaves: int = 0
    dispatched_leaves: int = 0
    total_leaf_layers: int = 0
    total_parameters: int = 0
    native_blocks: int = 0
    reinterpreted_composites: int = 0
    layer_map: List[Tuple[str, str, str]] = field(default_factory=list)

    @property
    def acceleration_ratio(self) -> float:
        return self.converted_layers / max(self.total_leaf_layers, 1)


_POOL_PAD_MAP = {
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

_STATELESS_MAP = {
    "ReLU": lambda m: ReLU(),
    "ReLU6": lambda m: ReLU6(),
    "GELU": lambda m: _AcceleratedGeluApprox(str(getattr(m, "approximate", "none"))),
    "GELUActivation": lambda m: _AcceleratedGeluApprox("none"),
    "NewGELUActivation": lambda m: _AcceleratedGeluApprox("tanh"),
    "FastGELUActivation": lambda m: _AcceleratedGeluApprox("tanh"),
    "PytorchGELUTanh": lambda m: _AcceleratedGeluApprox("tanh"),
    "GELUTanh": lambda m: _AcceleratedGeluApprox("tanh"),
    "AccurateGELUActivation": lambda m: _AcceleratedGeluApprox("none"),
    "BloomGelu": lambda m: _AcceleratedGeluApprox("tanh"),
    "QuickGELUActivation": lambda m: _AcceleratedQuickGELU(),
    "ReLUSquaredActivation": lambda m: _AcceleratedReLUSquared(),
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


def _convert_leaf(mod: Any, path: str, device: Optional[str], report: ConversionReport) -> Optional[Module]:
    """Converts any PyTorch or HuggingFace leaf layer (including subclasses) into its SynOP equivalent."""
    import torch.nn as _tnn

    cls_name = type(mod).__name__
    cls_lower = cls_name.lower()
    has_children = any(mod.named_children()) if hasattr(mod, "named_children") else False

    # 1a. Standard Linear & ALL nn.Linear subclasses (e.g., FalconLinear, LoRA/custom Linear)
    if (isinstance(mod, _tnn.Linear) or (cls_name == "Linear" and hasattr(mod, "in_features") and hasattr(mod, "out_features"))) and not has_children:
        has_bias = getattr(mod, "bias", None) is not None
        out = Linear(int(mod.in_features), int(mod.out_features), bias=has_bias)
        w = _torch_tensor_to_synop(mod.weight, device=device)
        out.weight_param.set_data(w)
        if has_bias and out.bias_param is not None:
            out.bias_param.set_data(_torch_tensor_to_synop(mod.bias, device=device))
        report.converted_layers += 1
        report.native_leaves += 1
        report.total_leaf_layers += 1
        report.total_parameters += int(w.numel) + (int(out.bias.numel) if has_bias and out.bias is not None else 0)
        report.layer_map.append((path, cls_name, "synop.nn.Linear"))
        return out

    # 1b. HuggingFace Conv1D (transposed linear: weight [in_f, out_f])
    if cls_name == "Conv1D" and hasattr(mod, "nf") and hasattr(mod, "weight"):
        w_pt = mod.weight.detach()
        has_bias = getattr(mod, "bias", None) is not None
        out = Linear(int(w_pt.shape[0]), int(mod.nf), bias=has_bias)
        w = _torch_tensor_to_synop(w_pt.transpose(0, 1).contiguous(), device=device)
        out.weight_param.set_data(w)
        if has_bias and out.bias_param is not None:
            out.bias_param.set_data(_torch_tensor_to_synop(mod.bias, device=device))
        report.converted_layers += 1
        report.native_leaves += 1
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
        report.native_leaves += 1
        report.total_leaf_layers += 1
        report.layer_map.append((path, cls_name, "synop.nn.Bilinear"))
        return out

    # 2. Convolutions (including nn.Conv* subclasses)
    if not has_children and (
        cls_name in ("Conv1d", "Conv2d", "Conv3d", "ConvTranspose2d")
        or isinstance(mod, (_tnn.Conv1d, _tnn.Conv2d, _tnn.Conv3d, _tnn.ConvTranspose2d))
    ) and hasattr(mod, "weight"):
        if isinstance(mod, _tnn.ConvTranspose2d) or cls_name == "ConvTranspose2d":
            ckind = "conv_transpose2d"
        elif isinstance(mod, _tnn.Conv3d) or cls_name == "Conv3d":
            ckind = "conv3d"
        elif isinstance(mod, _tnn.Conv2d) or cls_name == "Conv2d":
            ckind = "conv2d"
        else:
            ckind = "conv1d"
        w = _torch_tensor_to_synop(mod.weight, device=device)
        b = _torch_tensor_to_synop(mod.bias, device=device) if getattr(mod, "bias", None) is not None else None
        out = _AcceleratedConvNd(
            ckind, w, b,
            stride=getattr(mod, "stride", 1), padding=getattr(mod, "padding", 0),
            dilation=getattr(mod, "dilation", 1), groups=int(getattr(mod, "groups", 1)),
            output_padding=getattr(mod, "output_padding", 0),
        )
        report.converted_layers += 1
        report.native_leaves += 1
        report.total_leaf_layers += 1
        report.total_parameters += int(w.numel) + (int(b.numel) if b is not None else 0)
        report.layer_map.append((path, cls_name, f"synop.nn.{cls_name}"))
        return out

    # 3. Normalizations
    if "gemma" in cls_lower and "rmsnorm" in cls_lower and hasattr(mod, "weight"):
        w = _torch_tensor_to_synop(mod.weight, device=device)
        eps = float(getattr(mod, "eps", getattr(mod, "variance_epsilon", 1e-6)))
        report.converted_layers += 1
        report.native_leaves += 1
        report.total_leaf_layers += 1
        report.total_parameters += int(w.numel)
        report.layer_map.append((path, cls_name, "synop.nn.GemmaRMSNorm"))
        return _AcceleratedGemmaRMSNorm(w, eps=eps)

    if "rmsnorm" in cls_lower or cls_name == "T5LayerNorm":
        w_raw = getattr(mod, "weight", None)
        raw_eps = getattr(mod, "eps", None)
        if raw_eps is None:
            raw_eps = getattr(mod, "variance_epsilon", None)
        eps = 1e-6 if raw_eps is None else float(raw_eps)
        ns = tuple(w_raw.shape) if w_raw is not None else tuple(getattr(mod, "normalized_shape", (1,)))
        out = RMSNorm(ns, eps=eps, elementwise_affine=(w_raw is not None))
        if w_raw is not None and out.weight is not None:
            wt = _torch_tensor_to_synop(w_raw, device=device)
            out.weight.set_data(wt)
            report.total_parameters += int(wt.numel)
        report.converted_layers += 1
        report.native_leaves += 1
        report.total_leaf_layers += 1
        report.layer_map.append((path, cls_name, "synop.nn.RMSNorm"))
        return out

    if cls_name == "ConvNextLayerNorm" or (cls_lower.endswith("layernorm") and hasattr(mod, "data_format")):
        ns = getattr(mod, "normalized_shape", ())
        ns_t = (int(ns),) if isinstance(ns, int) else tuple(int(s) for s in ns)
        w = _torch_tensor_to_synop(mod.weight, device=device) if getattr(mod, "weight", None) is not None else None
        b = _torch_tensor_to_synop(mod.bias, device=device) if getattr(mod, "bias", None) is not None else None
        out = _AcceleratedConvNextLayerNorm(ns_t, eps=float(getattr(mod, "eps", 1e-6)), data_format=str(getattr(mod, "data_format", "channels_last")), weight=w, bias=b)
        report.converted_layers += 1
        report.native_leaves += 1
        report.total_leaf_layers += 1
        report.total_parameters += (int(w.numel) if w is not None else 0) + (int(b.numel) if b is not None else 0)
        report.layer_map.append((path, cls_name, "synop.nn.ConvNextLayerNorm"))
        return out

    if not has_children and (isinstance(mod, _tnn.LayerNorm) or "layernorm" in cls_lower):
        ns = getattr(mod, "normalized_shape", None)
        if ns is None and getattr(mod, "weight", None) is not None:
            ns = tuple(int(s) for s in mod.weight.shape)
        ns_t = (int(ns),) if isinstance(ns, int) else tuple(int(s) for s in (ns or ()))
        w = _torch_tensor_to_synop(mod.weight, device=device) if getattr(mod, "weight", None) is not None else None
        b = _torch_tensor_to_synop(mod.bias, device=device) if getattr(mod, "bias", None) is not None else None
        out = _AcceleratedLayerNorm(ns_t, eps=float(getattr(mod, "eps", getattr(mod, "variance_epsilon", 1e-5))), weight=w, bias=b)
        report.converted_layers += 1
        report.native_leaves += 1
        report.total_leaf_layers += 1
        report.total_parameters += (int(w.numel) if w is not None else 0) + (int(b.numel) if b is not None else 0)
        report.layer_map.append((path, cls_name, "synop.nn.LayerNorm(Tape)"))
        return out

    if cls_name == "GroupNorm" and hasattr(mod, "num_groups"):
        w = _torch_tensor_to_synop(mod.weight, device=device) if getattr(mod, "weight", None) is not None else None
        b = _torch_tensor_to_synop(mod.bias, device=device) if getattr(mod, "bias", None) is not None else None
        out = _AcceleratedGroupNorm(int(mod.num_groups), eps=float(getattr(mod, "eps", 1e-5)), weight=w, bias=b)
        report.converted_layers += 1
        report.native_leaves += 1
        report.total_leaf_layers += 1
        report.total_parameters += (int(w.numel) if w is not None else 0) + (int(b.numel) if b is not None else 0)
        report.layer_map.append((path, cls_name, "synop.nn.GroupNorm"))
        return out

    if not has_children and (cls_name in ("BatchNorm1d", "BatchNorm2d", "BatchNorm3d", "SyncBatchNorm") or "batchnorm" in cls_lower):
        rm = _torch_tensor_to_synop(mod.running_mean, device=device) if getattr(mod, "running_mean", None) is not None else None
        rv = _torch_tensor_to_synop(mod.running_var, device=device) if getattr(mod, "running_var", None) is not None else None
        w = _torch_tensor_to_synop(mod.weight, device=device) if getattr(mod, "weight", None) is not None else None
        b = _torch_tensor_to_synop(mod.bias, device=device) if getattr(mod, "bias", None) is not None else None
        out = _AcceleratedBatchNorm(rm, rv, weight=w, bias=b, momentum=float(getattr(mod, "momentum", 0.1) or 0.1), eps=float(getattr(mod, "eps", 1e-5)))
        report.converted_layers += 1
        report.native_leaves += 1
        report.total_leaf_layers += 1
        report.total_parameters += (int(w.numel) if w is not None else 0) + (int(b.numel) if b is not None else 0)
        report.layer_map.append((path, cls_name, f"synop.nn.{cls_name}"))
        return out

    if cls_name in ("InstanceNorm1d", "InstanceNorm2d", "InstanceNorm3d"):
        w = _torch_tensor_to_synop(mod.weight, device=device) if getattr(mod, "weight", None) is not None else None
        b = _torch_tensor_to_synop(mod.bias, device=device) if getattr(mod, "bias", None) is not None else None
        out = _AcceleratedInstanceNorm(weight=w, bias=b, eps=float(getattr(mod, "eps", 1e-5)))
        report.converted_layers += 1
        report.native_leaves += 1
        report.total_leaf_layers += 1
        report.total_parameters += (int(w.numel) if w is not None else 0) + (int(b.numel) if b is not None else 0)
        report.layer_map.append((path, cls_name, f"synop.nn.{cls_name}"))
        return out

    # 4. Embeddings
    if (
        cls_name == "Embedding"
        or ("embedding" in cls_lower and "rotary" not in cls_lower and hasattr(mod, "weight") and getattr(mod, "weight", None) is not None and len(getattr(mod.weight, "shape", ())) == 2)
    ):
        w = _torch_tensor_to_synop(mod.weight, device=device)
        report.converted_layers += 1
        report.native_leaves += 1
        report.total_leaf_layers += 1
        report.total_parameters += int(w.numel)
        report.layer_map.append((path, cls_name, "synop.nn.Embedding"))
        return _AcceleratedEmbedding(w, padding_idx=getattr(mod, "padding_idx", None))

    if cls_name == "EmbeddingBag" and hasattr(mod, "weight"):
        w = _torch_tensor_to_synop(mod.weight, device=device)
        out = EmbeddingBag(int(w.shape[0]), int(w.shape[1]), mode=str(getattr(mod, "mode", "mean")))
        out.weight.set_data(w)
        report.converted_layers += 1
        report.native_leaves += 1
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
        report.native_leaves += 1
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
        w_ih, w_hh = _torch_tensor_to_synop(mod.weight_ih, device=device), _torch_tensor_to_synop(mod.weight_hh, device=device)
        out.weight_ih.set_data(w_ih)
        out.weight_hh.set_data(w_hh)
        report.total_parameters += int(w_ih.numel) + int(w_hh.numel)
        if has_bias and out.bias_ih is not None and out.bias_hh is not None:
            b_ih, b_hh = _torch_tensor_to_synop(mod.bias_ih, device=device), _torch_tensor_to_synop(mod.bias_hh, device=device)
            out.bias_ih.set_data(b_ih)
            out.bias_hh.set_data(b_hh)
            report.total_parameters += int(b_ih.numel) + int(b_hh.numel)
        report.converted_layers += 1
        report.native_leaves += 1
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
        report.native_leaves += 1
        report.total_leaf_layers += 1
        report.layer_map.append((path, cls_name, f"synop.nn.{cls_name}"))
        return out

    # 7. PReLU / Pooling / Padding / Upsampling / Stateless activations
    if cls_name == "PReLU" and hasattr(mod, "weight"):
        w = _torch_tensor_to_synop(mod.weight, device=device)
        report.converted_layers += 1
        report.native_leaves += 1
        report.total_leaf_layers += 1
        report.total_parameters += int(w.numel)
        report.layer_map.append((path, cls_name, "synop.nn.PReLU"))
        return _AcceleratedPReLU(w)

    if not has_children and cls_name in _POOL_PAD_MAP:
        if cls_name == "Upsample" and not isinstance(mod, _tnn.Upsample):
            pass
        else:
            report.converted_layers += 1
            report.native_leaves += 1
            report.total_leaf_layers += 1
            report.layer_map.append((path, cls_name, f"synop.nn.{cls_name}"))
            return _POOL_PAD_MAP[cls_name](mod)

    if not has_children and cls_name in _STATELESS_MAP:
        report.converted_layers += 1
        report.native_leaves += 1
        report.total_leaf_layers += 1
        report.layer_map.append((path, cls_name, f"synop.nn.{cls_name}"))
        return _STATELESS_MAP[cls_name](mod)

    # 8. HF Router & helper leaves
    if "router" in cls_lower and hasattr(mod, "weight") and getattr(mod, "weight", None) is not None and len(getattr(mod.weight, "shape", ())) == 2:
        w_pt = mod.weight.detach()
        has_bias = getattr(mod, "bias", None) is not None
        out = Linear(int(w_pt.shape[1]), int(w_pt.shape[0]), bias=has_bias)
        w = _torch_tensor_to_synop(w_pt, device=device)
        out.weight_param.set_data(w)
        if has_bias and out.bias_param is not None:
            out.bias_param.set_data(_torch_tensor_to_synop(mod.bias, device=device))
        report.converted_layers += 1
        report.native_leaves += 1
        report.total_leaf_layers += 1
        report.total_parameters += int(w.numel) + (int(out.bias.numel) if has_bias and out.bias is not None else 0)
        report.layer_map.append((path, cls_name, "synop.nn.Linear(HF-Router)"))
        return out

    if (
        "rotaryembedding" in cls_lower
        or "droppath" in cls_lower
        or "relativepositionbias" in cls_lower
        or "samepadlayer" in cls_lower
        or cls_name == "_WeightNorm"
    ):
        report.converted_layers += 1
        report.dispatched_leaves += 1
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
    """Duck-typed structural composite block recognizers (zero model-name hardcoding)."""
    names = set(children_dict.keys())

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

    for in_k, out_k, act_keys in (
        ("c_fc", "c_proj", ("act", "act_fn")),
        ("fc1", "fc2", ("act", "act_fn", "activation", "activation_fn")),
        ("wi", "wo", ("act", "act_fn")),
    ):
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


__all__ = ["ConversionReport", "_convert_leaf", "_try_convert_structural_block"]
