"""`synop.supervised` — Supervised Fine-Tuning (SFT) kernels, trainers & runners (non-RL).

1:1 mirror of Rust `synop_framework::supervised`.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from synop._core import supervised as _sup_core
from synop.runtime import PolicyBackend

SftTrainer = _sup_core.SftTrainer
sft_masked_ce_loss = _sup_core.sft_masked_ce_loss


class SftStepRunner:
    """Composable Supervised Fine-Tuning (SFT) masked-CE runner over Rust `sft_masked_ce_loss`."""

    def __init__(self, policy: PolicyBackend, *, learning_rate: float = 1e-4) -> None:
        self.policy = policy
        self.learning_rate = learning_rate

    def step(self, samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        lps = self.policy.compute_log_probs(samples)
        grads: list[list[float]] = []
        total_loss = 0.0
        for sample, lp in zip(samples, lps):
            mask = list(sample.get("loss_mask", [True] * len(lp)))
            loss, g = sft_masked_ce_loss(lp, mask)
            total_loss += float(loss)
            grads.append(g)
        grad_norm = self.policy.apply_step(samples, grads, self.learning_rate)
        return {
            "loss": total_loss / max(len(samples), 1),
            "grad_norm": grad_norm,
            "weight_generation": self.policy.weight_generation(),
        }


__all__ = [
    "SftTrainer",
    "sft_masked_ce_loss",
    "SftStepRunner",
]
