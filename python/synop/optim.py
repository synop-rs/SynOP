"""PyTorch-style optimizers backed by Rust `synop_math::GradEngine` and fused optimizers."""

from __future__ import annotations

from typing import Any, Iterable

from synop._core import Tensor, autograd as _ag
from synop.engine import get_active_engine


class _ManagedOptimizer:
    """Base wrapper connecting `Parameter` objects, Rust `GradEngine`, and Rust optimizers."""

    def __init__(self, params: Iterable[Any], rust_opt: Any) -> None:
        self._params: list[Any] = list(params)
        if not self._params:
            raise ValueError("Optimizer requires at least one Parameter")
        self._rust_opt = rust_opt

    @property
    def lr(self) -> float:
        return float(self._rust_opt.lr)

    def set_lr(self, lr: float) -> None:
        self._rust_opt.set_lr(float(lr))

    @property
    def step_count(self) -> int:
        return int(getattr(self._rust_opt, "step_count", getattr(self, "_local_step_count", 0)))

    def zero_grad(self) -> None:
        for p in self._params:
            p.grad = None
        eng = get_active_engine()
        if eng.current_micro_step == 0:
            eng.zero_grad()

    def step(
        self,
        grads: Iterable[Any] | None = None,
        *,
        max_norm: float | None = None,
    ) -> dict[str, Any]:
        """Verifies gradients through Rust `AnalysisEngine` (`VerifiedGrads`) and applies
        space-aware updates according to each `Parameter.space` (`Free` / `Projected` / `Intrinsic`).

        Accepts either:
        - `opt.step()` (uses gradients populated by `loss.backward()` / `tape.grad(loss)`), or
        - `opt.step(grads)` (explicit `list[Tensor]` returned by `tape.grad(loss, model.parameters())`).
        """
        if grads is not None:
            grad_list = list(grads)
            if len(grad_list) != len(self._params):
                raise ValueError(
                    f"opt.step(grads): expected {len(self._params)} gradients, got {len(grad_list)}"
                )
            for p, g in zip(self._params, grad_list):
                p.grad = g
        eng = get_active_engine()
        ver = eng.verify_for_step(self._params, clip_max_norm_override=max_norm)
        status = ver["status"]
        if status != "ok":
            return ver

        raw_params = [p.data for p in self._params]
        verified_grads = ver["grads"]
        updated = self._rust_opt.step(raw_params, verified_grads)
        lr = self.lr
        for p, new_tensor, grad_tensor in zip(self._params, updated, verified_grads):
            if not p.requires_grad:
                continue
            mode = getattr(p.space, "mode", "free")
            if mode == "free":
                p.set_data(new_tensor)
            elif mode == "projected":
                proj = p.space.project_if_needed(new_tensor.tolist())
                p.set_data(Tensor.from_list(proj, list(new_tensor.shape)))
            elif mode == "intrinsic":
                moved = p.space.apply_step(p.data.tolist(), grad_tensor.tolist(), lr)
                p.set_data(Tensor.from_list(moved, list(p.data.shape)))
            else:
                p.set_data(new_tensor)
        return {
            "status": "applied",
            "grad_norm": float(ver["grad_norm"]),
            "step_count": self.step_count,
        }


class AdamW(_ManagedOptimizer):
    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        amsgrad: bool = False,
    ) -> None:
        plist = list(params)
        rust_opt = _ag.AdamW(
            [p.data for p in plist],
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
        )
        super().__init__(plist, rust_opt)


class Adam(_ManagedOptimizer):
    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
    ) -> None:
        plist = list(params)
        rust_opt = _ag.Adam(
            [p.data for p in plist],
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
        )
        super().__init__(plist, rust_opt)


class Sgd(_ManagedOptimizer):
    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-2,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        nesterov: bool = False,
    ) -> None:
        plist = list(params)
        rust_opt = _ag.Sgd(
            [p.data for p in plist],
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
        )
        super().__init__(plist, rust_opt)


class Rmsprop(_ManagedOptimizer):
    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-2,
        alpha: float = 0.99,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        momentum: float = 0.0,
        centered: bool = False,
    ) -> None:
        plist = list(params)
        rust_opt = _ag.Rmsprop(
            [p.data for p in plist],
            lr=lr,
            alpha=alpha,
            eps=eps,
            weight_decay=weight_decay,
            momentum=momentum,
            centered=centered,
        )
        super().__init__(plist, rust_opt)


class Lion(_ManagedOptimizer):
    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-4,
        beta1: float = 0.9,
        beta2: float = 0.99,
        weight_decay: float = 0.0,
    ) -> None:
        plist = list(params)
        rust_opt = _ag.Lion(
            [p.data for p in plist],
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            weight_decay=weight_decay,
        )
        super().__init__(plist, rust_opt)


# Low-level Rust optimizers, gradient utilities, and LR schedulers
Adagrad = _ag.Adagrad
Adadelta = _ag.Adadelta
NAdam = _ag.NAdam
RAdam = _ag.RAdam
Adafactor = _ag.Adafactor
Muon = _ag.Muon
Lbfgs = _ag.Lbfgs
Sam = _ag.Sam
ParamGroup = _ag.ParamGroup
OptimizerStateDict = _ag.OptimizerStateDict
GradScaler = _ag.GradScaler
GradAccumulator = _ag.GradAccumulator
AsyncGradOffloader = _ag.AsyncGradOffloader
clip_grad_norm = _ag.clip_grad_norm
muon_newton_schulz_5 = _ag.muon_newton_schulz_5

CosineWarmupScheduler = _ag.CosineWarmupScheduler
StepLR = _ag.StepLR
MultiStepLR = _ag.MultiStepLR
ExponentialLR = _ag.ExponentialLR
LinearLR = _ag.LinearLR
PolynomialLR = _ag.PolynomialLR
OneCycleLR = _ag.OneCycleLR
CosineAnnealingWarmRestarts = _ag.CosineAnnealingWarmRestarts
ReduceLROnPlateau = _ag.ReduceLROnPlateau

__all__ = [
    "AdamW",
    "Adam",
    "Sgd",
    "Rmsprop",
    "Lion",
    "Adagrad",
    "Adadelta",
    "NAdam",
    "RAdam",
    "Adafactor",
    "Muon",
    "Lbfgs",
    "Sam",
    "ParamGroup",
    "OptimizerStateDict",
    "GradScaler",
    "GradAccumulator",
    "AsyncGradOffloader",
    "clip_grad_norm",
    "muon_newton_schulz_5",
    "CosineWarmupScheduler",
    "StepLR",
    "MultiStepLR",
    "ExponentialLR",
    "LinearLR",
    "PolynomialLR",
    "OneCycleLR",
    "CosineAnnealingWarmRestarts",
    "ReduceLROnPlateau",
]
