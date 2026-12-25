"""`synop.distill` — Knowledge, Diffusion, Video & Audio Distillation plus Direct Differentiable Fine-Tuning (non-RL).

1:1 mirror of Rust `synop_framework::distill` (OPD, DMD/DMD2, sCM, AudioLM-OPD, Self-Forcing Video, ReFL).
"""

from __future__ import annotations

from typing import Any, Protocol, Sequence, runtime_checkable

from synop._core import distill as _distill_core
from synop.runtime import PolicyBackend, RolloutBackend

# Native Rust distillation & differentiable fine-tuning trainers
OpdTrainer = _distill_core.OpdTrainer
DmdTrainer = _distill_core.DmdTrainer
ScmTrainer = _distill_core.ScmTrainer
AudioLmOpdTrainer = _distill_core.AudioLmOpdTrainer
SelfForcingVideoTrainer = _distill_core.SelfForcingVideoTrainer
ReflTrainer = _distill_core.ReflTrainer

# Native Rust distillation & auxiliary modality losses
opd_divergence_loss = _distill_core.opd_divergence_loss
opd_hybrid_advantage = _distill_core.opd_hybrid_advantage
dmd_score_matching_grad = _distill_core.dmd_score_matching_grad
fake_score_denoising_loss = _distill_core.fake_score_denoising_loss
dmd2_gan_critic_loss = _distill_core.dmd2_gan_critic_loss
dmd2_gan_generator_loss = _distill_core.dmd2_gan_generator_loss
dmd_regression_anchor_loss = _distill_core.dmd_regression_anchor_loss
scm_consistency_loss = _distill_core.scm_consistency_loss
refl_direct_reward_loss = _distill_core.refl_direct_reward_loss
video_temporal_consistency_loss = _distill_core.video_temporal_consistency_loss
audio_text_alignment_loss = _distill_core.audio_text_alignment_loss


@runtime_checkable
class TeacherPolicy(Protocol):
    """Open Python SPI for frozen teacher scoring in OPD / GKD / cross-modal distillation."""

    def teacher_log_probs(self, samples: Sequence[Any]) -> list[list[float]]: ...


class OpdStepRunner:
    """Composable On-Policy Distillation (OPD / GKD / hybrid RL+OPD) runner over Rust kernels."""

    def __init__(
        self,
        student: PolicyBackend,
        teacher: TeacherPolicy,
        rollout: RolloutBackend,
        *,
        kind: str = "reverse_kl",
        beta: float = 0.5,
        alpha: float = 0.1,
        group_size: int = 2,
        learning_rate: float = 1e-4,
    ) -> None:
        self.student = student
        self.teacher = teacher
        self.rollout = rollout
        self.kind = kind
        self.beta = beta
        self.alpha = alpha
        self.group_size = group_size
        self.learning_rate = learning_rate

    def step(self, prompts: Sequence[Any]) -> dict[str, Any]:
        samples = self.rollout.generate(prompts, self.group_size)
        s_lps = self.student.compute_log_probs(samples)
        t_lps = self.teacher.teacher_log_probs(samples)
        grads: list[list[float]] = []
        total_loss = 0.0
        for s_lp, t_lp in zip(s_lps, t_lps):
            out = opd_divergence_loss(s_lp, t_lp, kind=self.kind, beta=self.beta, alpha=self.alpha)
            total_loss += float(out["loss"])
            grads.append(out["student_log_prob_grads"])
        grad_norm = self.student.apply_step(samples, grads, self.learning_rate)
        n = max(len(samples), 1)
        return {
            "loss": total_loss / n,
            "grad_norm": grad_norm,
            "weight_generation": self.student.weight_generation(),
            "num_samples": len(samples),
        }


class DmdStepRunner:
    """Composable DMD / DMD2 one-step/few-step distillation runner over Rust score-matching & GAN kernels."""

    def __init__(
        self,
        *,
        timestep_weight: float = 1.0,
        anchor_weight: float = 0.0,
        gan_weight: float = 0.0,
    ) -> None:
        self.timestep_weight = timestep_weight
        self.anchor_weight = anchor_weight
        self.gan_weight = gan_weight

    def compute_step(
        self,
        x_fake: Sequence[float],
        real_score_pred: Sequence[float],
        fake_score_pred: Sequence[float],
        *,
        x_anchor: Sequence[float] | None = None,
        real_logits: Sequence[float] | None = None,
        fake_logits: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        dmd_loss, grad = dmd_score_matching_grad(
            list(x_fake), list(real_score_pred), list(fake_score_pred), self.timestep_weight, True
        )
        total = float(dmd_loss)
        if self.anchor_weight > 0.0 and x_anchor is not None:
            a_loss, a_grad = dmd_regression_anchor_loss(list(x_fake), list(x_anchor), self.anchor_weight)
            total += float(a_loss)
            grad = [g + ag for g, ag in zip(grad, a_grad)]
        critic_loss = 0.0
        if self.gan_weight > 0.0 and real_logits is not None and fake_logits is not None:
            critic_loss = float(dmd2_gan_critic_loss(list(real_logits), list(fake_logits)))
            total += self.gan_weight * float(dmd2_gan_generator_loss(list(fake_logits)))
        return {"total_loss": total, "dmd_loss": float(dmd_loss), "critic_loss": critic_loss, "grad": grad}


__all__ = [
    "OpdTrainer",
    "DmdTrainer",
    "ScmTrainer",
    "AudioLmOpdTrainer",
    "SelfForcingVideoTrainer",
    "ReflTrainer",
    "TeacherPolicy",
    "opd_divergence_loss",
    "opd_hybrid_advantage",
    "dmd_score_matching_grad",
    "fake_score_denoising_loss",
    "dmd2_gan_critic_loss",
    "dmd2_gan_generator_loss",
    "dmd_regression_anchor_loss",
    "scm_consistency_loss",
    "refl_direct_reward_loss",
    "video_temporal_consistency_loss",
    "audio_text_alignment_loss",
    "OpdStepRunner",
    "DmdStepRunner",
]
