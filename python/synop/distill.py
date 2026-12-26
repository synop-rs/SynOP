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


def depth_ladder_schedule(max_loops: int, mode: str = "ladder") -> list[tuple[int, int]]:
    """Returns canonical `(student_depth, teacher_depth)` pairs for `1..max_loops`.

    - `'ladder'`: `[(1, 2), (2, 3), ..., (max_loops - 1, max_loops)]`
    - `'top_teacher'`: `[(1, max_loops), (2, max_loops), ..., (max_loops - 1, max_loops)]`
    """
    return list(_distill_core.depth_ladder_schedule(int(max_loops), mode=mode))


def depth_distillation_step(
    student_logits: Sequence[float],
    teacher_logits: Sequence[float],
    student_depth: int = 1,
    teacher_depth: int = 2,
    max_loops: int = 4,
    temperature: float = 1.0,
    mode: str = "ladder",
    divergence: str = "forward_kl",
    kl_weight: float = 1.0,
    ce_weight: float = 0.0,
    anchor_kl_weight: float = 0.05,
    anchor_logits: Sequence[float] | None = None,
    target_token: int | None = None,
    *,
    jsd_beta: float = 0.5,
    skew_alpha: float = 0.1,
) -> dict[str, Any]:
    """Evaluates one model-agnostic elastic depth distillation step with exact analytical logit gradients."""
    anchor = None if anchor_logits is None else [float(v) for v in anchor_logits]
    target = None if target_token is None else int(target_token)
    return _distill_core.depth_distillation_step(
        [float(v) for v in student_logits],
        [float(v) for v in teacher_logits],
        student_depth=int(student_depth),
        teacher_depth=int(teacher_depth),
        max_loops=int(max_loops),
        temperature=float(temperature),
        mode=mode,
        divergence=divergence,
        kl_weight=float(kl_weight),
        ce_weight=float(ce_weight),
        anchor_kl_weight=float(anchor_kl_weight),
        anchor_logits=anchor,
        target_token=target,
        jsd_beta=float(jsd_beta),
        skew_alpha=float(skew_alpha),
    )


def mean_flow_step(
    u_pred: Sequence[float],
    v_t: Sequence[float],
    jvp_du_dt: Sequence[float],
    r: float,
    t: float,
    *,
    adaptive_p: float = 1.0,
    adaptive_c: float = 1e-3,
    jvp_clip_norm: float | None = None,
) -> dict[str, Any]:
    """Evaluates one MeanFlow average-velocity distillation step over `[r, t]` with exact analytical gradients."""
    clip_norm = None if jvp_clip_norm is None else float(jvp_clip_norm)
    return _distill_core.mean_flow_step(
        [float(v) for v in u_pred],
        [float(v) for v in v_t],
        [float(v) for v in jvp_du_dt],
        float(r),
        float(t),
        adaptive_p=float(adaptive_p),
        adaptive_c=float(adaptive_c),
        jvp_clip_norm=clip_norm,
    )


def shortcut_scfm_step(
    s_2d: Sequence[float],
    s_1: Sequence[float],
    s_2: Sequence[float],
    t: float,
    step_size_d: float,
    *,
    fm_anchor: tuple[Sequence[float], Sequence[float]] | None = None,
    cumulative_target: Sequence[float] | None = None,
    sc_weight: float = 1.0,
    fm_weight: float = 0.25,
    cumulative_weight: float = 0.1,
) -> dict[str, Any]:
    """Evaluates one Shortcut / SCFM self-consistency velocity distillation step with exact analytical gradients."""
    anchor_pair = (
        None
        if fm_anchor is None
        else ([float(v) for v in fm_anchor[0]], [float(v) for v in fm_anchor[1]])
    )
    cum_tgt = None if cumulative_target is None else [float(v) for v in cumulative_target]
    return _distill_core.shortcut_scfm_step(
        [float(v) for v in s_2d],
        [float(v) for v in s_1],
        [float(v) for v in s_2],
        float(t),
        float(step_size_d),
        fm_anchor=anchor_pair,
        cumulative_target=cum_tgt,
        sc_weight=float(sc_weight),
        fm_weight=float(fm_weight),
        cumulative_weight=float(cumulative_weight),
    )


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
    "depth_ladder_schedule",
    "depth_distillation_step",
    "mean_flow_step",
    "shortcut_scfm_step",
    "OpdStepRunner",
    "DmdStepRunner",
]
