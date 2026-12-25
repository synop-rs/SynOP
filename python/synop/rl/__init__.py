"""`synop.rl` — Universal Rust Layer 6 RL kernels, replay buffers & open TRL-style SPIs."""

from __future__ import annotations

from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from synop._core import rl as _rl

# Replay buffers (native Rust)
UniformReplayBuffer = _rl.UniformReplayBuffer
PrioritizedReplayBuffer = _rl.PrioritizedReplayBuffer

# Live callback-bridged RL trainers (all 20 native Rust trainers)
GrpoTrainer = _rl.GrpoTrainer
PpoTrainer = _rl.PpoTrainer
DpoTrainer = _rl.DpoTrainer
SftTrainer = _rl.SftTrainer
OpdTrainer = _rl.OpdTrainer
RewardTrainer = _rl.RewardTrainer
EnvPpoTrainer = _rl.EnvPpoTrainer
SacTrainer = _rl.SacTrainer
DqnTrainer = _rl.DqnTrainer
DreamerTrainer = _rl.DreamerTrainer
FlowGrpoTrainer = _rl.FlowGrpoTrainer
DiffusionDpoTrainer = _rl.DiffusionDpoTrainer
ReflTrainer = _rl.ReflTrainer
VideoGrpoTrainer = _rl.VideoGrpoTrainer
SelfForcingVideoTrainer = _rl.SelfForcingVideoTrainer
AudioLmGrpoTrainer = _rl.AudioLmGrpoTrainer
AudioLmDpoTrainer = _rl.AudioLmDpoTrainer
AudioLmOpdTrainer = _rl.AudioLmOpdTrainer
DmdTrainer = _rl.DmdTrainer
ScmTrainer = _rl.ScmTrainer

# Advantage, return & KL estimators (native Rust)
grpo_advantages = _rl.grpo_advantages
rloo_advantages = _rl.rloo_advantages
gae_advantages = _rl.gae_advantages
monte_carlo_returns = _rl.monte_carlo_returns
n_step_td_targets = _rl.n_step_td_targets
kl_divergence = _rl.kl_divergence
opd_hybrid_advantage = _rl.opd_hybrid_advantage

# LLM / Multimodal RLHF & RLVR losses (native Rust)
ppo_clip_loss = _rl.ppo_clip_loss
grpo_loss = _rl.grpo_loss
sft_masked_ce_loss = _rl.sft_masked_ce_loss
dpo_loss = _rl.dpo_loss
kto_loss = _rl.kto_loss
orpo_loss = _rl.orpo_loss
bradley_terry_reward_loss = _rl.bradley_terry_reward_loss

# Distillation losses: OPD / DMD / DMD2 / sCM (native Rust)
opd_divergence_loss = _rl.opd_divergence_loss
dmd_score_matching_grad = _rl.dmd_score_matching_grad
fake_score_denoising_loss = _rl.fake_score_denoising_loss
dmd2_gan_critic_loss = _rl.dmd2_gan_critic_loss
dmd2_gan_generator_loss = _rl.dmd2_gan_generator_loss
dmd_regression_anchor_loss = _rl.dmd_regression_anchor_loss
scm_consistency_loss = _rl.scm_consistency_loss

# Image / Video / Audio LM RL losses (native Rust)
ddpo_flow_grpo_loss = _rl.ddpo_flow_grpo_loss
diffusion_dpo_loss = _rl.diffusion_dpo_loss
refl_direct_reward_loss = _rl.refl_direct_reward_loss
video_temporal_consistency_loss = _rl.video_temporal_consistency_loss
rvq_multi_codebook_grpo_loss = _rl.rvq_multi_codebook_grpo_loss
audio_text_alignment_loss = _rl.audio_text_alignment_loss

# Control, Offline & World-Model RL losses (native Rust)
sac_critic_loss = _rl.sac_critic_loss
sac_actor_loss = _rl.sac_actor_loss
sac_alpha_loss = _rl.sac_alpha_loss
td3_actor_loss = _rl.td3_actor_loss
double_dqn_huber_loss = _rl.double_dqn_huber_loss
cql_conservative_penalty = _rl.cql_conservative_penalty
iql_expectile_loss = _rl.iql_expectile_loss
dreamer_lambda_returns = _rl.dreamer_lambda_returns
world_dynamics_kl_loss = _rl.world_dynamics_kl_loss
symlog = _rl.symlog
symexp = _rl.symexp


@runtime_checkable
class PolicyBackend(Protocol):
    """Open Python SPI for trainable policies (SynOP, PyTorch/FSDP, LoRA, or remote workers)."""

    def compute_log_probs(self, samples: Sequence[Any]) -> list[list[float]]: ...
    def apply_step(
        self,
        samples: Sequence[Any],
        grad_signals: Sequence[Sequence[float]],
        learning_rate: float,
    ) -> float: ...
    def weight_generation(self) -> int: ...


@runtime_checkable
class RewardFn(Protocol):
    """Open Python SPI for external reward models, verifiers, ASR/UTMOS, or HTTP/gRPC judges."""

    @property
    def name(self) -> str: ...
    def score(self, samples: Sequence[Any]) -> list[float]: ...


@runtime_checkable
class RolloutBackend(Protocol):
    """Open Python SPI for local or remote rollout samplers (vLLM, SGLang, DiT, Audio LM)."""

    def generate(self, prompts: Sequence[Any], group_size: int) -> list[Any]: ...


@runtime_checkable
class TeacherPolicy(Protocol):
    """Open Python SPI for frozen teacher scoring in OPD / GKD / cross-modal distillation."""

    def teacher_log_probs(self, samples: Sequence[Any]) -> list[list[float]]: ...


@runtime_checkable
class WeightSyncPort(Protocol):
    """Open Python SPI for publishing updated policy weights to inference/rollout servers."""

    def sync_weights(self, generation: int, params: Mapping[str, Any]) -> int: ...


@runtime_checkable
class Env(Protocol):
    """Open Python SPI compatible with Gymnasium / MuJoCo / IsaacLab control environments."""

    def reset(self, seed: int | None = None) -> Any: ...
    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]: ...


class GrpoStepRunner:
    """Thin, service-composable TRL-style GRPO/RLVR step runner over Rust `synop.rl` kernels."""

    def __init__(
        self,
        policy: PolicyBackend,
        rollout: RolloutBackend,
        reward_fn: RewardFn,
        *,
        group_size: int = 4,
        clip_low: float = 0.2,
        clip_high: float = 0.2,
        kl_beta: float = 0.04,
        kl_kind: str = "k3",
        scale_by_std: bool = True,
        learning_rate: float = 1e-4,
    ) -> None:
        self.policy = policy
        self.rollout = rollout
        self.reward_fn = reward_fn
        self.group_size = group_size
        self.clip_low = clip_low
        self.clip_high = clip_high
        self.kl_beta = kl_beta
        self.kl_kind = kl_kind
        self.scale_by_std = scale_by_std
        self.learning_rate = learning_rate

    def step(self, prompts: Sequence[Any]) -> dict[str, Any]:
        samples = self.rollout.generate(prompts, self.group_size)
        rewards = self.reward_fn.score(samples)
        group_ids = [int(s["group_id"]) for s in samples]
        advantages = grpo_advantages(group_ids, rewards, scale_by_std=self.scale_by_std)
        new_lps = self.policy.compute_log_probs(samples)

        grad_signals: list[list[float]] = []
        total_loss = 0.0
        total_kl = 0.0
        for sample, new_lp, adv in zip(samples, new_lps, advantages):
            old_lp = sample["old_log_probs"]
            ref_lp = sample.get("ref_log_probs")
            tok_adv = [float(adv)] * len(new_lp)
            out = grpo_loss(
                new_lp,
                old_lp,
                tok_adv,
                ref_log_probs=ref_lp,
                clip_low=self.clip_low,
                clip_high=self.clip_high,
                kl_beta=self.kl_beta,
                kl_kind=self.kl_kind,
            )
            total_loss += float(out["total_loss"])
            total_kl += float(out["kl_loss"])
            grad_signals.append(out["log_prob_grads"])

        grad_norm = self.policy.apply_step(samples, grad_signals, self.learning_rate)
        n = max(len(samples), 1)
        return {
            "loss": total_loss / n,
            "kl": total_kl / n,
            "reward_mean": sum(rewards) / n,
            "grad_norm": grad_norm,
            "weight_generation": self.policy.weight_generation(),
            "num_samples": len(samples),
        }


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


class PpoStepRunner:
    """Composable PPO-Clip + GAE runner over Rust `gae_advantages` and `ppo_clip_loss`."""

    def __init__(
        self,
        policy: PolicyBackend,
        *,
        clip_low: float = 0.2,
        clip_high: float = 0.2,
        kl_coef: float = 0.02,
        kl_kind: str = "k3",
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        learning_rate: float = 1e-4,
    ) -> None:
        self.policy = policy
        self.clip_low = clip_low
        self.clip_high = clip_high
        self.kl_coef = kl_coef
        self.kl_kind = kl_kind
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.learning_rate = learning_rate

    def step(self, trajectories: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        new_lps = self.policy.compute_log_probs(trajectories)
        grads: list[list[float]] = []
        total_loss = 0.0
        for traj, new_lp in zip(trajectories, new_lps):
            advs, _rets = gae_advantages(
                list(traj["rewards"]),
                list(traj["values"]),
                list(traj["dones"]),
                last_value=float(traj.get("last_value", 0.0)),
                gamma=self.gamma,
                gae_lambda=self.gae_lambda,
            )
            out = ppo_clip_loss(
                new_lp,
                list(traj["old_log_probs"]),
                advs,
                clip_low=self.clip_low,
                clip_high=self.clip_high,
                ref_log_probs=traj.get("ref_log_probs"),
                kl_coef=self.kl_coef,
                kl_kind=self.kl_kind,
            )
            total_loss += float(out["total_loss"])
            grads.append(out["log_prob_grads"])
        grad_norm = self.policy.apply_step(trajectories, grads, self.learning_rate)
        return {
            "loss": total_loss / max(len(trajectories), 1),
            "grad_norm": grad_norm,
            "weight_generation": self.policy.weight_generation(),
        }


class FlowGrpoStepRunner:
    """Composable Image/Video Diffusion & Flow-Matching GRPO runner over Rust `ddpo_flow_grpo_loss`."""

    def __init__(
        self,
        policy: PolicyBackend,
        reward_fn: RewardFn,
        *,
        clip_low: float = 0.2,
        clip_high: float = 0.2,
        kl_beta: float = 0.04,
        temporal_weight: float = 0.0,
        learning_rate: float = 1e-4,
    ) -> None:
        self.policy = policy
        self.reward_fn = reward_fn
        self.clip_low = clip_low
        self.clip_high = clip_high
        self.kl_beta = kl_beta
        self.temporal_weight = temporal_weight
        self.learning_rate = learning_rate

    def step(self, trajectories: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        rewards = self.reward_fn.score(trajectories)
        gids = [int(t["group_id"]) for t in trajectories]
        advs = grpo_advantages(gids, rewards)
        new_lps = self.policy.compute_log_probs(trajectories)
        grads: list[list[float]] = []
        total_loss = 0.0
        for traj, new_lp, adv in zip(trajectories, new_lps, advs):
            out = ddpo_flow_grpo_loss(
                new_lp,
                list(traj["old_step_log_probs"]),
                float(adv),
                ref_step_log_probs=traj.get("ref_step_log_probs"),
                step_weights=traj.get("step_weights"),
                clip_low=self.clip_low,
                clip_high=self.clip_high,
                kl_beta=self.kl_beta,
            )
            loss_i = float(out["total_loss"])
            if self.temporal_weight > 0.0 and "frame_latents" in traj:
                loss_i += self.temporal_weight * video_temporal_consistency_loss(traj["frame_latents"])
            total_loss += loss_i
            grads.append(out["log_prob_grads"])
        grad_norm = self.policy.apply_step(trajectories, grads, self.learning_rate)
        n = max(len(trajectories), 1)
        return {
            "loss": total_loss / n,
            "reward_mean": sum(rewards) / n,
            "grad_norm": grad_norm,
            "weight_generation": self.policy.weight_generation(),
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


class AudioLmGrpoStepRunner:
    """Composable Audio-LM (Moshi/CosyVoice/SpeechTokenizer) multi-codebook RVQ GRPO runner."""

    def __init__(
        self,
        text_weight: float = 1.0,
        codebook_weights: Sequence[float] = (1.0, 0.5),
        kl_beta: float = 0.04,
    ) -> None:
        self.text_weight = text_weight
        self.codebook_weights = list(codebook_weights)
        self.kl_beta = kl_beta

    def compute_batch(
        self,
        samples: Sequence[Mapping[str, Any]],
        rewards: Sequence[float],
    ) -> dict[str, Any]:
        gids = [int(s["group_id"]) for s in samples]
        advs = grpo_advantages(gids, list(rewards))
        total_loss = 0.0
        grads: list[list[float]] = []
        for s, adv in zip(samples, advs):
            out = rvq_multi_codebook_grpo_loss(
                list(s["new_text_lp"]),
                list(s["old_text_lp"]),
                [list(cb) for cb in s["new_cb_lps"]],
                [list(cb) for cb in s["old_cb_lps"]],
                self.text_weight,
                self.codebook_weights,
                float(adv),
                ref_text_lp=s.get("ref_text_lp"),
                ref_cb_lps=s.get("ref_cb_lps"),
                kl_beta=self.kl_beta,
            )
            total_loss += float(out["total_loss"])
            grads.append(out["log_prob_grads"])
        return {"loss": total_loss / max(len(samples), 1), "advantages": advs, "grads": grads}


class DreamerStepRunner:
    """Composable World-Model DreamerV3 imagination & dynamics KL runner over Rust kernels."""

    def __init__(self, *, gamma: float = 0.99, gae_lambda: float = 0.95, free_bits: float = 1.0) -> None:
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.free_bits = free_bits

    def compute_imagination(
        self,
        rewards: Sequence[float],
        values: Sequence[float],
        continues: Sequence[float],
        post_log_probs: Sequence[float],
        prior_log_probs: Sequence[float],
    ) -> dict[str, Any]:
        lam_rets = dreamer_lambda_returns(
            list(rewards), list(values), list(continues), gamma=self.gamma, gae_lambda=self.gae_lambda
        )
        dyn_kl = world_dynamics_kl_loss(list(post_log_probs), list(prior_log_probs), free_bits=self.free_bits)
        return {
            "lambda_returns": lam_rets,
            "symlog_returns": [symlog(r) for r in lam_rets],
            "dynamics_kl": float(dyn_kl),
        }


__all__ = [
    "UniformReplayBuffer",
    "PrioritizedReplayBuffer",
    "GrpoTrainer",
    "PpoTrainer",
    "DpoTrainer",
    "SftTrainer",
    "OpdTrainer",
    "RewardTrainer",
    "EnvPpoTrainer",
    "SacTrainer",
    "DqnTrainer",
    "DreamerTrainer",
    "FlowGrpoTrainer",
    "DiffusionDpoTrainer",
    "ReflTrainer",
    "VideoGrpoTrainer",
    "SelfForcingVideoTrainer",
    "AudioLmGrpoTrainer",
    "AudioLmDpoTrainer",
    "AudioLmOpdTrainer",
    "DmdTrainer",
    "ScmTrainer",
    "grpo_advantages",
    "rloo_advantages",
    "gae_advantages",
    "monte_carlo_returns",
    "n_step_td_targets",
    "kl_divergence",
    "opd_hybrid_advantage",
    "ppo_clip_loss",
    "grpo_loss",
    "sft_masked_ce_loss",
    "dpo_loss",
    "kto_loss",
    "orpo_loss",
    "bradley_terry_reward_loss",
    "opd_divergence_loss",
    "dmd_score_matching_grad",
    "fake_score_denoising_loss",
    "dmd2_gan_critic_loss",
    "dmd2_gan_generator_loss",
    "dmd_regression_anchor_loss",
    "scm_consistency_loss",
    "ddpo_flow_grpo_loss",
    "diffusion_dpo_loss",
    "refl_direct_reward_loss",
    "video_temporal_consistency_loss",
    "rvq_multi_codebook_grpo_loss",
    "audio_text_alignment_loss",
    "sac_critic_loss",
    "sac_actor_loss",
    "sac_alpha_loss",
    "td3_actor_loss",
    "double_dqn_huber_loss",
    "cql_conservative_penalty",
    "iql_expectile_loss",
    "dreamer_lambda_returns",
    "world_dynamics_kl_loss",
    "symlog",
    "symexp",
    "PolicyBackend",
    "RewardFn",
    "RolloutBackend",
    "TeacherPolicy",
    "WeightSyncPort",
    "Env",
    "GrpoStepRunner",
    "OpdStepRunner",
    "DpoStepRunner",
    "SftStepRunner",
    "PpoStepRunner",
    "FlowGrpoStepRunner",
    "DmdStepRunner",
    "AudioLmGrpoStepRunner",
    "DreamerStepRunner",
]
