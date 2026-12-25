"""`synop.alignment` — Offline Preference Optimization & Reward Modeling (DPO/IPO/cDPO/SimPO/KTO/ORPO/RM, non-RL).

1:1 mirror of Rust `synop_framework::alignment`.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from synop._core import alignment as _align_core
from synop.runtime import PolicyBackend

# Native Rust offline alignment & reward-modeling trainers
DpoTrainer = _align_core.DpoTrainer
RewardTrainer = _align_core.RewardTrainer
DiffusionDpoTrainer = _align_core.DiffusionDpoTrainer
AudioLmDpoTrainer = _align_core.AudioLmDpoTrainer

# Native Rust offline preference & reward losses
dpo_loss = _align_core.dpo_loss
kto_loss = _align_core.kto_loss
orpo_loss = _align_core.orpo_loss
bradley_terry_reward_loss = _align_core.bradley_terry_reward_loss
diffusion_dpo_loss = _align_core.diffusion_dpo_loss


class DpoStepRunner:
    """Composable preference optimization (DPO / IPO / cDPO / SimPO) step runner over Rust kernels."""

    def __init__(
        self,
        policy: PolicyBackend,
        *,
        beta: float = 0.1,
        kind: str = "sigmoid",
        learning_rate: float = 1e-4,
    ) -> None:
        self.policy = policy
        self.beta = beta
        self.kind = kind
        self.learning_rate = learning_rate

    def step(self, pairs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not pairs:
            raise ValueError("DpoStepRunner.step: pairs must be non-empty")
        chosen_samples = [p["chosen"] for p in pairs]
        rejected_samples = [p["rejected"] for p in pairs]
        c_lps = [sum(lp) for lp in self.policy.compute_log_probs(chosen_samples)]
        r_lps = [sum(lp) for lp in self.policy.compute_log_probs(rejected_samples)]
        ref_c = [float(p["ref_chosen_logp"]) for p in pairs] if "ref_chosen_logp" in pairs[0] else None
        ref_r = [float(p["ref_rejected_logp"]) for p in pairs] if "ref_rejected_logp" in pairs[0] else None
        out = dpo_loss(c_lps, r_lps, ref_chosen_logp=ref_c, ref_rejected_logp=ref_r, beta=self.beta, kind=self.kind)
        grad_norm = self.policy.apply_step(
            chosen_samples + rejected_samples,
            [[g] for g in out["chosen_grads"]] + [[g] for g in out["rejected_grads"]],
            self.learning_rate,
        )
        return {
            "loss": float(out["loss"]),
            "accuracy": float(out["accuracy"]),
            "margin_mean": float(out["margin_mean"]),
            "grad_norm": grad_norm,
            "weight_generation": self.policy.weight_generation(),
        }


__all__ = [
    "DpoTrainer",
    "RewardTrainer",
    "DiffusionDpoTrainer",
    "AudioLmDpoTrainer",
    "dpo_loss",
    "kto_loss",
    "orpo_loss",
    "bradley_terry_reward_loss",
    "diffusion_dpo_loss",
    "DpoStepRunner",
]
