"""Real-time `TensorController`: audits and enforces mathematical invariants (`SpaceSpec`,
finiteness, norms) across all parameters of a neural network `nn.Module`."""

from __future__ import annotations

import math
from typing import Any, Callable

from synop._core import Tensor, autograd as _ag


class TensorController:
    """Unified control tower monitoring and enforcing `SpaceSpec` & numeric health on `nn.Module`."""

    def __init__(self, model: Any) -> None:
        self._model = model

    @property
    def model(self) -> Any:
        return self._model

    def audit(self, *, tol: float = 1e-6) -> dict[str, Any]:
        """Inspects every `Parameter` in `model`: finiteness, L2/Linf norms, `SpaceSpec` drift, and grad norm."""
        drift_params: list[str] = []
        non_finite_params: list[str] = []
        per_param: dict[str, dict[str, Any]] = {}

        for name, param in self._model.named_parameters():
            vals = param.data.tolist()
            finite = all(math.isfinite(v) for v in vals)
            if not finite:
                non_finite_params.append(name)
                l2 = float("nan")
                linf = float("nan")
                in_space = False
            else:
                l2 = float(_ag.py_vector_norm(vals, "l2"))
                linf = float(_ag.py_vector_norm(vals, "linf"))
                in_space = bool(param.space.contains(vals, tol))
                if not in_space:
                    drift_params.append(name)

            grad_l2: float | None = None
            if param.grad is not None:
                gvals = param.grad.tolist()
                if all(math.isfinite(v) for v in gvals):
                    grad_l2 = float(_ag.py_vector_norm(gvals, "l2"))
                else:
                    grad_l2 = float("nan")

            per_param[name] = {
                "param_id": int(param.id),
                "space_mode": getattr(param.space, "mode", "free"),
                "finite": finite,
                "in_space": in_space,
                "l2_norm": l2,
                "linf_norm": linf,
                "grad_l2_norm": grad_l2,
                "requires_grad": param.requires_grad,
            }

        return {
            "healthy": (len(drift_params) == 0 and len(non_finite_params) == 0),
            "drift_params": drift_params,
            "non_finite_params": non_finite_params,
            "per_param": per_param,
        }

    def enforce_spaces(self, *, tol: float = 1e-6) -> list[str]:
        """Re-projects any drifted parameter back onto its declared `SpaceSpec`."""
        repaired: list[str] = []
        for name, param in self._model.named_parameters():
            if getattr(param.space, "mode", "free") == "free":
                continue
            vals = param.data.tolist()
            if not param.space.contains(vals, tol):
                proj = param.space.project_if_needed(vals)
                repaired_t = Tensor.from_list(proj, list(param.data.shape))
                if str(param.data.device) != "cpu":
                    repaired_t = repaired_t.to(param.data.device)
                param.set_data(repaired_t)
                repaired.append(name)
        return repaired

    def controlled_step(
        self,
        optimizer: Any,
        x: Any,
        targets: Tensor,
        *,
        loss_fn: Callable[[Any, Tensor], Any] | None = None,
        auto_repair: bool = True,
        tol: float = 1e-6,
    ) -> dict[str, Any]:
        """Executes the complete controlled training step:
        [1] Pre-audit & optional space repair -> [2] `Module.train_step` -> [3] Post-audit.
        """
        repaired_before = self.enforce_spaces(tol=tol) if auto_repair else []
        loss_val, step_outcome = self._model.train_step(optimizer, x, targets, loss_fn=loss_fn)
        post_audit = self.audit(tol=tol)
        return {
            "loss": loss_val,
            "step": step_outcome,
            "repaired_before": repaired_before,
            "post_audit": post_audit,
        }


__all__ = ["TensorController"]
