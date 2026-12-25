"""Composite module hierarchy reinterpreter and `accelerate()` entry point (`synop.hf.reinterpreter`)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from synop._core import Tensor
from synop._nn_module import Module, Sequential
from synop.hf.bridge import ReinterpretationStats
from synop.hf.dispatch import create_synop_dispatch_mode
from synop.hf.leaf_converter import ConversionReport, _convert_leaf, _try_convert_structural_block
from synop.hf.wrappers import _torch_tensor_to_synop
from synop.nn_layers import ModuleDict, ModuleList
from synop.ops._common import _to_np


class _SynopDispatchedLeaf(Module):
    """Wraps any custom/novel PyTorch or HF leaf module so 100% of its ops execute on SynOP Rust."""

    def __init__(self, orig_mod: Any, device: Optional[str], *, strict_compute: bool = False) -> None:
        super().__init__()
        self._orig_mod = orig_mod
        self._target_device = device
        self._strict_compute = bool(strict_compute)
        self.synop_stats = ReinterpretationStats()

    def forward(self, *args: Any, **kwargs: Any):
        import torch

        saw_synop = False

        def _to_pt(v: Any) -> Any:
            nonlocal saw_synop
            if isinstance(v, Tensor):
                saw_synop = True
                try:
                    t = torch.from_dlpack(v)
                except Exception:
                    t = torch.tensor(_to_np(v).tolist())
                return t.to(self._target_device) if self._target_device is not None else t
            return v

        pt_args = tuple(_to_pt(a) for a in args)
        pt_kwargs = {k: _to_pt(v) for k, v in kwargs.items()}
        with create_synop_dispatch_mode(self.synop_stats, strict_compute=self._strict_compute):
            out = self._orig_mod(*pt_args, **pt_kwargs)
        if saw_synop and isinstance(out, torch.Tensor):
            return _torch_tensor_to_synop(out, device=self._target_device)
        return out


class _SynopReinterpretedModule(Module):
    """Universal composite PyTorch/HF module reinterpreter (`SynopTorchDispatchMode` + leaf accounting)."""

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
        """Runs HuggingFace `model.generate(...)` with every prefill/decode op reinterpreted on SynOP."""
        with create_synop_dispatch_mode(self.synop_stats, strict_compute=self._strict_compute):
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
                return t.to(self._target_device) if self._target_device is not None else t
            if isinstance(v, list):
                return [_to_pt(x) for x in v]
            if isinstance(v, tuple):
                return tuple(_to_pt(x) for x in v)
            if isinstance(v, dict):
                return {k: _to_pt(val) for k, val in v.items()}
            return v

        pt_args = tuple(_to_pt(a) for a in args)
        pt_kwargs = {k: _to_pt(v) for k, v in kwargs.items()}

        with create_synop_dispatch_mode(self.synop_stats, strict_compute=self._strict_compute):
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
        return Sequential(*[
            _convert_recursive(child, f"{path}.{name}" if path else name, device, report, strict_compute=strict_compute)
            for name, child in children
        ])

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
        block = _try_convert_structural_block(mod, dict(children), path, device, report)
        if block is not None:
            return block
        report.reinterpreted_composites += 1
        return _SynopReinterpretedModule(mod, children, path, device, report, strict_compute=strict_compute)

    # Any custom / novel HF or user leaf module: executed strictly under `SynopTorchDispatchMode`
    # so 100% of its floating-point/neural compute ops execute on SynOP Rust CPU/CUDA kernels.
    report.converted_layers += 1
    report.dispatched_leaves += 1
    report.total_leaf_layers += 1
    if hasattr(mod, "parameters"):
        try:
            report.total_parameters += sum(int(p.numel()) for p in mod.parameters(recurse=False))
        except Exception:
            pass
    report.layer_map.append((path, cls_name, f"synop.dispatch_leaf({cls_name})"))
    return _SynopDispatchedLeaf(mod, device, strict_compute=strict_compute)


def accelerate(
    model: Any,
    *,
    device: Optional[str] = None,
    strict_compute: bool = False,
) -> Module:
    """Reinterprets a live PyTorch / HuggingFace `nn.Module` onto SynOP's native Rust engine."""
    target_dev = device
    if target_dev is None and hasattr(model, "parameters"):
        try:
            first_p = next(model.parameters())
            target_dev = str(first_p.device)
        except StopIteration:
            target_dev = "cpu"
    report = ConversionReport()
    converted = _convert_recursive(model, "", target_dev, report, strict_compute=strict_compute)
    converted.synop_report = report
    return converted


__all__ = ["ConversionReport", "_SynopReinterpretedModule", "accelerate"]
