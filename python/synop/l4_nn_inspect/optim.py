"""PyTorch-style optimizers backed by Rust `synop_math::AnalysisEngine` and fused optimizers."""

from __future__ import annotations

from typing import Any, Iterable

from synop._core import Tensor, autograd as _ag
from synop.l3_tensor_math.engine import get_active_engine


def _unwrap_param_data(params: list[Any]) -> list[Tensor]:
    return [p.data if hasattr(p, "data") and not isinstance(p, Tensor) else p for p in params]


class _ManagedOptimizer:
    """Base wrapper connecting `Parameter` (or raw `Tensor`) objects, Rust `AnalysisEngine`, and Rust optimizers."""

    def __init__(self, params: Iterable[Any], rust_opt: Any) -> None:
        self._params: list[Any] = list(params)
        if not self._params:
            raise ValueError("Optimizer requires at least one Parameter or Tensor")
        self._raw_mode: bool = isinstance(self._params[0], Tensor)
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
        grads_or_params: Iterable[Any] | None = None,
        raw_grads: Iterable[Any] | None = None,
        *,
        max_norm: float | None = None,
    ) -> Any:
        """Verifies gradients through Rust `AnalysisEngine` (`VerifiedGrads`) and applies
        space-aware updates according to each `Parameter.space` (`Free` / `Projected` / `Intrinsic`).

        Accepts:
        - `opt.step()` (managed `Parameter` mode after `loss.backward()` / `tape.grad(loss)`)
        - `opt.step(grads)` (managed `Parameter` mode with explicit `list[Tensor]` from `tape.grad(loss, params)`)
        - `opt.step(params, grads)` (raw functional `Tensor` mode delegating directly to the Rust optimizer)
        """
        if raw_grads is not None:
            return self._rust_opt.step(list(grads_or_params), list(raw_grads))
        if grads_or_params is not None:
            grad_list = list(grads_or_params)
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
            _unwrap_param_data(plist),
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
            _unwrap_param_data(plist),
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
            _unwrap_param_data(plist),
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
            _unwrap_param_data(plist),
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
            _unwrap_param_data(plist),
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
class GradScaler:
    """Mixed-precision dynamic loss scaler accepting either `synop.optim.AdamW` or raw Rust handles."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._inner = _ag.GradScaler(*args, **kwargs)

    def step_adamw(self, adamw: Any, params: Any, grads: Any) -> Any:
        raw_opt = getattr(adamw, "_rust_opt", adamw)
        return self._inner.step_adamw(raw_opt, params, grads)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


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

# PyTorch-compatible canonical aliases & additional optimizers/schedulers
Optimizer = _ManagedOptimizer
SGD = Sgd
RMSprop = Rmsprop
LBFGS = Lbfgs


class Adamax:
    """PyTorch-compatible `torch.optim.Adamax` (infinity-norm Adam)."""

    def __init__(self, params: Iterable[Any], lr: float = 2e-3, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.0) -> None:
        self._params = list(params)
        self.lr = float(lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self._step = 0
        self._m: dict[int, Any] = {}
        self._u: dict[int, Any] = {}

    def set_lr(self, lr: float) -> None:
        self.lr = float(lr)

    def zero_grad(self) -> None:
        for p in self._params:
            p.grad = None

    def step(self) -> None:
        from synop.l3_tensor_math import _nd as _syn
        from synop.l3_tensor_math.ops._common import _from_np, _tensor_device, _to_np

        self._step += 1
        bc1 = 1.0 - self.beta1 ** self._step
        for i, p in enumerate(self._params):
            if getattr(p, "grad", None) is None:
                continue
            w = _to_np(p.data, dtype=_syn.float64)
            g = _to_np(p.grad, dtype=_syn.float64)
            if self.weight_decay != 0.0:
                g = g + self.weight_decay * w
            m = self._m.get(i, _syn.zeros_like(w))
            u = self._u.get(i, _syn.zeros_like(w))
            m = self.beta1 * m + (1.0 - self.beta1) * g
            u = _syn.maximum(self.beta2 * u, _syn.abs(g) + self.eps)
            w = w - (self.lr / bc1) * (m / u)
            self._m[i], self._u[i] = m, u
            p.set_data(_from_np(w.astype(_syn.float32), device=_tensor_device(p.data)))


class ASGD:
    """PyTorch-compatible `torch.optim.ASGD` (Averaged Stochastic Gradient Descent)."""

    def __init__(self, params: Iterable[Any], lr: float = 1e-2, lambd: float = 1e-4, alpha: float = 0.75, t0: float = 1e6, weight_decay: float = 0.0) -> None:
        self._params = list(params)
        self.lr = float(lr)
        self.lambd, self.alpha, self.t0 = float(lambd), float(alpha), float(t0)
        self.weight_decay = float(weight_decay)
        self._step = 0
        self._ax: dict[int, Any] = {}

    def set_lr(self, lr: float) -> None:
        self.lr = float(lr)

    def zero_grad(self) -> None:
        for p in self._params:
            p.grad = None

    def step(self) -> None:
        from synop.l3_tensor_math import _nd as _syn
        from synop.l3_tensor_math.ops._common import _from_np, _tensor_device, _to_np

        self._step += 1
        eta = self.lr / ((1.0 + self.lambd * self.lr * self._step) ** self.alpha)
        mu = 1.0 / max(1.0, self._step - self.t0)
        for i, p in enumerate(self._params):
            if getattr(p, "grad", None) is None:
                continue
            w = _to_np(p.data, dtype=_syn.float64)
            g = _to_np(p.grad, dtype=_syn.float64)
            if self.weight_decay != 0.0:
                g = g + self.weight_decay * w
            w = w - eta * g
            ax = self._ax.get(i, w.copy())
            ax = ax + mu * (w - ax)
            self._ax[i] = ax
            p.set_data(_from_np(w.astype(_syn.float32), device=_tensor_device(p.data)))


class _PyLRScheduler:
    def __init__(self, optimizer: Any, last_epoch: int = -1) -> None:
        self.optimizer = optimizer
        self.base_lr = float(getattr(optimizer, "lr", 1e-3))
        self.last_epoch = int(last_epoch)
        self._last_lr = [self.base_lr]
        self.step()

    def get_lr(self) -> list[float]:
        return [self.base_lr]

    def get_last_lr(self) -> list[float]:
        return list(self._last_lr)

    def step(self, epoch: int | None = None) -> None:
        self.last_epoch = self.last_epoch + 1 if epoch is None else int(epoch)
        lrs = self.get_lr()
        self._last_lr = [float(x) for x in lrs]
        if hasattr(self.optimizer, "set_lr"):
            self.optimizer.set_lr(self._last_lr[0])
        elif hasattr(self.optimizer, "lr"):
            self.optimizer.lr = self._last_lr[0]


class CosineAnnealingLR(_PyLRScheduler):
    def __init__(self, optimizer: Any, T_max: int, eta_min: float = 0.0, last_epoch: int = -1) -> None:
        self.T_max = max(1, int(T_max))
        self.eta_min = float(eta_min)
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> list[float]:
        import math
        return [self.eta_min + (self.base_lr - self.eta_min) * (1.0 + math.cos(math.pi * self.last_epoch / self.T_max)) / 2.0]


class CyclicLR(_PyLRScheduler):
    def __init__(self, optimizer: Any, base_lr: float, max_lr: float, step_size_up: int = 2000, step_size_down: int | None = None, mode: str = "triangular", last_epoch: int = -1) -> None:
        self._min_lr = float(base_lr)
        self._max_lr = float(max_lr)
        self.step_size_up = max(1, int(step_size_up))
        self.step_size_down = max(1, int(step_size_down)) if step_size_down is not None else self.step_size_up
        self.mode = mode
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> list[float]:
        import math
        total = self.step_size_up + self.step_size_down
        cycle = math.floor(1 + self.last_epoch / total)
        x = 1.0 + self.last_epoch / total - cycle
        if x <= self.step_size_up / total:
            scale_x = x / (self.step_size_up / total)
        else:
            scale_x = (1.0 - x) / (self.step_size_down / total)
        scale_fn = 1.0 if self.mode == "triangular" else (0.5 ** (cycle - 1))
        return [self._min_lr + (self._max_lr - self._min_lr) * max(0.0, scale_x) * scale_fn]


class LambdaLR(_PyLRScheduler):
    def __init__(self, optimizer: Any, lr_lambda: Any, last_epoch: int = -1) -> None:
        self.lr_lambda = lr_lambda
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> list[float]:
        return [self.base_lr * float(self.lr_lambda(self.last_epoch))]


class MultiplicativeLR(_PyLRScheduler):
    def __init__(self, optimizer: Any, lr_lambda: Any, last_epoch: int = -1) -> None:
        self.lr_lambda = lr_lambda
        self._cur = float(getattr(optimizer, "lr", 1e-3))
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> list[float]:
        if self.last_epoch > 0:
            self._cur *= float(self.lr_lambda(self.last_epoch))
        return [self._cur]


class ConstantLR(_PyLRScheduler):
    def __init__(self, optimizer: Any, factor: float = 1.0 / 3.0, total_iters: int = 5, last_epoch: int = -1) -> None:
        self.factor = float(factor)
        self.total_iters = int(total_iters)
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> list[float]:
        return [self.base_lr * self.factor if self.last_epoch < self.total_iters else self.base_lr]


class SequentialLR:
    def __init__(self, optimizer: Any, schedulers: list[Any], milestones: list[int], last_epoch: int = -1) -> None:
        self.optimizer = optimizer
        self._schedulers = list(schedulers)
        self._milestones = list(milestones)
        self.last_epoch = int(last_epoch)

    def step(self) -> None:
        self.last_epoch += 1
        idx = 0
        for m in self._milestones:
            if self.last_epoch >= m:
                idx += 1
        idx = min(idx, len(self._schedulers) - 1)
        self._schedulers[idx].step()

    def get_last_lr(self) -> list[float]:
        return [float(getattr(self.optimizer, "lr", 0.0))]


class ChainedScheduler:
    def __init__(self, schedulers: list[Any]) -> None:
        self._schedulers = list(schedulers)

    def step(self) -> None:
        for s in self._schedulers:
            s.step()


from types import SimpleNamespace as _SimpleNamespace
import sys as _sys

lr_scheduler = _SimpleNamespace(
    StepLR=StepLR,
    MultiStepLR=MultiStepLR,
    ExponentialLR=ExponentialLR,
    CosineAnnealingLR=CosineAnnealingLR,
    CosineAnnealingWarmRestarts=CosineAnnealingWarmRestarts,
    ReduceLROnPlateau=ReduceLROnPlateau,
    OneCycleLR=OneCycleLR,
    CyclicLR=CyclicLR,
    LambdaLR=LambdaLR,
    MultiplicativeLR=MultiplicativeLR,
    LinearLR=LinearLR,
    ConstantLR=ConstantLR,
    SequentialLR=SequentialLR,
    ChainedScheduler=ChainedScheduler,
    PolynomialLR=PolynomialLR,
    CosineWarmupScheduler=CosineWarmupScheduler,
)
__path__ = []  # allow `import synop.l4_nn_inspect.optim.lr_scheduler`
_sys.modules.setdefault("synop.optim.lr_scheduler", lr_scheduler)

__all__ = [
    "Optimizer",
    "AdamW",
    "Adam",
    "Sgd",
    "SGD",
    "Rmsprop",
    "RMSprop",
    "Lion",
    "Adagrad",
    "Adadelta",
    "Adamax",
    "ASGD",
    "NAdam",
    "RAdam",
    "Adafactor",
    "Muon",
    "Lbfgs",
    "LBFGS",
    "Sam",
    "ParamGroup",
    "OptimizerStateDict",
    "GradScaler",
    "GradAccumulator",
    "AsyncGradOffloader",
    "clip_grad_norm",
    "muon_newton_schulz_5",
    "lr_scheduler",
    "CosineWarmupScheduler",
    "StepLR",
    "MultiStepLR",
    "ExponentialLR",
    "LinearLR",
    "PolynomialLR",
    "OneCycleLR",
    "CosineAnnealingLR",
    "CosineAnnealingWarmRestarts",
    "ReduceLROnPlateau",
    "CyclicLR",
    "LambdaLR",
    "MultiplicativeLR",
    "ConstantLR",
    "SequentialLR",
    "ChainedScheduler",
]
