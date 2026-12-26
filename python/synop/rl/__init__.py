"""`synop.rl` — Pure Reinforcement Learning ONLY (1:1 mirror of Rust `synop_framework::rl`).

Explicitly contrasts with non-RL sibling modules:
- `synop.supervised`: Supervised Fine-Tuning (`SftTrainer`, `SftStepRunner`, `sft_masked_ce_loss`)
- `synop.alignment`: Offline Preference Optimization & Reward Modeling (`DpoTrainer`, `RewardTrainer`, `DiffusionDpoTrainer`, `AudioLmDpoTrainer`, `DpoStepRunner`)
- `synop.distill`: Knowledge/Diffusion/Video Distillation & Direct Reward Fine-Tuning (`OpdTrainer`, `DmdTrainer`, `ScmTrainer`, `AudioLmOpdTrainer`, `SelfForcingVideoTrainer`, `ReflTrainer`, `OpdStepRunner`, `DmdStepRunner`)
- `synop.runtime`: Shared Policy/Rollout/Weight-Sync SPIs (`PolicyBackend`, `RolloutBackend`, `WeightSyncPort`)
- `synop.special`: General mathematical transforms (`symlog`, `symexp`)
"""

from __future__ import annotations

from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from synop._core import rl as _rl
from synop.distill import video_temporal_consistency_loss as _video_temporal_consistency_loss
from synop.runtime import PolicyBackend, RolloutBackend, WeightSyncPort
from synop.special import symlog as _symlog

# Replay buffers (native Rust)
UniformReplayBuffer = _rl.UniformReplayBuffer
PrioritizedReplayBuffer = _rl.PrioritizedReplayBuffer

# Pure RL callback-bridged trainers (9 pure RL trainers)
GrpoTrainer = _rl.GrpoTrainer
PpoTrainer = _rl.PpoTrainer
EnvPpoTrainer = _rl.EnvPpoTrainer
SacTrainer = _rl.SacTrainer
DqnTrainer = _rl.DqnTrainer
DreamerTrainer = _rl.DreamerTrainer
FlowGrpoTrainer = _rl.FlowGrpoTrainer
VideoGrpoTrainer = _rl.VideoGrpoTrainer
AudioLmGrpoTrainer = _rl.AudioLmGrpoTrainer

# Advantage, return & KL estimators (native Rust)
grpo_advantages = _rl.grpo_advantages
rloo_advantages = _rl.rloo_advantages
gae_advantages = _rl.gae_advantages
monte_carlo_returns = _rl.monte_carlo_returns
n_step_td_targets = _rl.n_step_td_targets
kl_divergence = _rl.kl_divergence

# Pure RL policy-gradient, generative-RL, control, offline & world-model losses (native Rust)
ppo_clip_loss = _rl.ppo_clip_loss
grpo_loss = _rl.grpo_loss
ddpo_flow_grpo_loss = _rl.ddpo_flow_grpo_loss
rvq_multi_codebook_grpo_loss = _rl.rvq_multi_codebook_grpo_loss
sac_critic_loss = _rl.sac_critic_loss
sac_actor_loss = _rl.sac_actor_loss
sac_alpha_loss = _rl.sac_alpha_loss
td3_actor_loss = _rl.td3_actor_loss
double_dqn_huber_loss = _rl.double_dqn_huber_loss
cql_conservative_penalty = _rl.cql_conservative_penalty
iql_expectile_loss = _rl.iql_expectile_loss
dreamer_lambda_returns = _rl.dreamer_lambda_returns
world_dynamics_kl_loss = _rl.world_dynamics_kl_loss


def calibrated_decision_loss(
    candidate_logits: Sequence[float],
    target_class: int,
    rule: str = "hybrid",
    kl_coef: float = 0.0,
    temperature: float = 1.0,
    ref_logits: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Computes Layer 6 RLCD calibrated decision loss and analytical candidate logit gradients.

    Supports strictly proper scoring rules (`'log'`, `'brier'`, `'spherical'`) and
    `'hybrid'` (proper scoring + smooth listwise margin) with optional frozen reference KL anchor.
    """
    ref = None if ref_logits is None else [float(v) for v in ref_logits]
    return _rl.calibrated_decision_loss(
        [float(v) for v in candidate_logits],
        int(target_class),
        rule=rule,
        kl_coef=float(kl_coef),
        temperature=float(temperature),
        ref_logits=ref,
    )


def rlcd_reward(
    probs: Sequence[float],
    target_class: int,
    rule: str = "brier",
) -> float:
    """Computes strictly proper bounded RLCD reward in `[0.0, 1.0]` for an outcome class."""
    return float(_rl.rlcd_reward([float(p) for p in probs], int(target_class), rule=rule))


def ppo_clip_loss_masked(
    new_logp: Sequence[float],
    old_logp: Sequence[float],
    advantages: Sequence[float],
    mask: Sequence[int | bool | float] | None,
    clip_eps: float = 0.2,
    *,
    entropy_coef: float = 0.0,
    ref_logp: Sequence[float] | None = None,
    kl_coef: float = 0.0,
    kl_kind: str = "k3",
) -> dict[str, Any]:
    """Computes masked PPO-Clip surrogate loss where `mask[i] == 0` tokens receive exact zero gradient."""
    ref = None if ref_logp is None else [float(v) for v in ref_logp]
    mask_list = None if mask is None else list(mask)
    return _rl.ppo_clip_loss_masked(
        [float(v) for v in new_logp],
        [float(v) for v in old_logp],
        [float(v) for v in advantages],
        mask_list,
        clip_eps=float(clip_eps),
        entropy_coef=float(entropy_coef),
        ref_logp=ref,
        kl_coef=float(kl_coef),
        kl_kind=kl_kind,
    )


def cispo_loss_masked(
    new_logp: Sequence[float],
    old_logp: Sequence[float],
    advantages: Sequence[float],
    mask: Sequence[int | bool | float] | None,
    clip_eps_low: float = 0.2,
    clip_eps_high: float = 0.2,
    *,
    ref_logp: Sequence[float] | None = None,
    kl_coef: float = 0.0,
    kl_kind: str = "k3",
) -> dict[str, Any]:
    """Computes masked CISPO surrogate loss with detached clipped importance weights."""
    ref = None if ref_logp is None else [float(v) for v in ref_logp]
    mask_list = None if mask is None else list(mask)
    return _rl.cispo_loss_masked(
        [float(v) for v in new_logp],
        [float(v) for v in old_logp],
        [float(v) for v in advantages],
        mask_list,
        clip_eps_low=float(clip_eps_low),
        clip_eps_high=float(clip_eps_high),
        ref_logp=ref,
        kl_coef=float(kl_coef),
        kl_kind=kl_kind,
    )


def gspo_loss_masked(
    new_logp: Sequence[float],
    old_logp: Sequence[float],
    advantages: Sequence[float],
    mask: Sequence[int | bool | float] | None,
    seq_lens: Sequence[int] | None = None,
    clip_eps: float = 0.2,
    *,
    ref_logp: Sequence[float] | None = None,
    kl_coef: float = 0.0,
    kl_kind: str = "k3",
) -> dict[str, Any]:
    """Computes masked GSPO sequence-level surrogate loss across one or more packed sequences."""
    ref = None if ref_logp is None else [float(v) for v in ref_logp]
    mask_list = None if mask is None else list(mask)
    lens_list = None if seq_lens is None else [int(l) for l in seq_lens]
    return _rl.gspo_loss_masked(
        [float(v) for v in new_logp],
        [float(v) for v in old_logp],
        [float(v) for v in advantages],
        mask_list,
        seq_lens=lens_list,
        clip_eps=float(clip_eps),
        ref_logp=ref,
        kl_coef=float(kl_coef),
        kl_kind=kl_kind,
    )


def grpo_guard_regulated_ratio(
    group_log_ratios: Sequence[float],
    *,
    target_std: float = 0.2,
    variance_eps: float = 1e-8,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
    center_log_ratios: bool = False,
    always_normalize: bool = False,
) -> dict[str, Any]:
    """GRPO-Guard per-timestep cross-group log-ratio variance normalization and regulated asymmetric clipping."""
    return _rl.grpo_guard_regulated_ratio(
        [float(v) for v in group_log_ratios],
        target_std=float(target_std),
        variance_eps=float(variance_eps),
        eps_low=float(eps_low),
        eps_high=float(eps_high),
        center_log_ratios=bool(center_log_ratios),
        always_normalize=bool(always_normalize),
    )


def negative_wer_reward(
    reference_words: str | Sequence[str],
    hypothesis_words: str | Sequence[str],
) -> float:
    """Exact Levenshtein word edit distance reward `-WER` in `(-inf, 0.0]`."""
    ref_list = reference_words.split() if isinstance(reference_words, str) else [str(w) for w in reference_words]
    hyp_list = hypothesis_words.split() if isinstance(hypothesis_words, str) else [str(w) for w in hypothesis_words]
    return float(_rl.negative_wer_reward(ref_list, hyp_list))


def reinflow_step_loss(
    mu: Sequence[Sequence[float]],
    log_sigma: Sequence[Sequence[float]],
    next_actions: Sequence[Sequence[float]],
    old_log_prob: float,
    advantage: float,
    *,
    ref_log_prob: float | None = None,
    clip_low: float = 0.2,
    clip_high: float = 0.2,
    entropy_coef: float = 0.01,
    kl_beta: float = 0.02,
    kl_kind: str = "k3",
    min_log_sigma: float = -10.0,
    max_log_sigma: float = 2.0,
) -> dict[str, Any]:
    """Evaluates ReinFlow Gaussian SDE trajectory surrogate loss and analytical `(d_mu, d_log_sigma)` gradients."""
    ref_lp = None if ref_log_prob is None else float(ref_log_prob)
    return _rl.reinflow_step_loss(
        [[float(v) for v in row] for row in mu],
        [[float(v) for v in row] for row in log_sigma],
        [[float(v) for v in row] for row in next_actions],
        float(old_log_prob),
        float(advantage),
        ref_log_prob=ref_lp,
        clip_low=float(clip_low),
        clip_high=float(clip_high),
        entropy_coef=float(entropy_coef),
        kl_beta=float(kl_beta),
        kl_kind=kl_kind,
        min_log_sigma=float(min_log_sigma),
        max_log_sigma=float(max_log_sigma),
    )


def fql_step(
    v_pred: Sequence[float],
    a0_noise: Sequence[float],
    a1_data: Sequence[float],
    q_pred: float,
    reward: float,
    done: bool,
    next_target_q: float,
    a_1step: Sequence[float],
    a_flow_sg: Sequence[float],
    q_1step: float,
    d_q_da: Sequence[float],
    *,
    gamma: float = 0.99,
    alpha_distill: float = 10.0,
    bc_weight: float = 1.0,
    critic_weight: float = 1.0,
    actor_weight: float = 1.0,
) -> dict[str, Any]:
    """Evaluates one 3-term Flow Q-Learning (FQL) step (Flow BC + TD Critic + 1-Step Distilled Actor)."""
    return _rl.fql_step(
        [float(v) for v in v_pred],
        [float(v) for v in a0_noise],
        [float(v) for v in a1_data],
        float(q_pred),
        float(reward),
        bool(done),
        float(next_target_q),
        [float(v) for v in a_1step],
        [float(v) for v in a_flow_sg],
        float(q_1step),
        [float(v) for v in d_q_da],
        gamma=float(gamma),
        alpha_distill=float(alpha_distill),
        bc_weight=float(bc_weight),
        critic_weight=float(critic_weight),
        actor_weight=float(actor_weight),
    )


@runtime_checkable
class RewardFn(Protocol):
    """Open Python SPI for external reward models, verifiers, ASR/UTMOS, or HTTP/gRPC judges."""

    @property
    def name(self) -> str: ...
    def score(self, samples: Sequence[Any]) -> list[float]: ...


@runtime_checkable
class Env(Protocol):
    """Open Python SPI compatible with Gymnasium / MuJoCo / IsaacLab control environments."""

    def reset(self, seed: int | None = None) -> Any: ...
    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]: ...


class GrpoStepRunner:
    """Thin, service-composable GRPO/RLVR step runner over Rust `synop.rl` kernels."""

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
                loss_i += self.temporal_weight * _video_temporal_consistency_loss(traj["frame_latents"])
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
            "symlog_returns": [_symlog(r) for r in lam_rets],
            "dynamics_kl": float(dyn_kl),
        }


__all__ = [
    "UniformReplayBuffer",
    "PrioritizedReplayBuffer",
    "GrpoTrainer",
    "PpoTrainer",
    "EnvPpoTrainer",
    "SacTrainer",
    "DqnTrainer",
    "DreamerTrainer",
    "FlowGrpoTrainer",
    "VideoGrpoTrainer",
    "AudioLmGrpoTrainer",
    "grpo_advantages",
    "rloo_advantages",
    "gae_advantages",
    "monte_carlo_returns",
    "n_step_td_targets",
    "kl_divergence",
    "ppo_clip_loss",
    "grpo_loss",
    "ddpo_flow_grpo_loss",
    "rvq_multi_codebook_grpo_loss",
    "sac_critic_loss",
    "sac_actor_loss",
    "sac_alpha_loss",
    "td3_actor_loss",
    "double_dqn_huber_loss",
    "cql_conservative_penalty",
    "iql_expectile_loss",
    "dreamer_lambda_returns",
    "world_dynamics_kl_loss",
    "calibrated_decision_loss",
    "rlcd_reward",
    "ppo_clip_loss_masked",
    "cispo_loss_masked",
    "gspo_loss_masked",
    "grpo_guard_regulated_ratio",
    "negative_wer_reward",
    "reinflow_step_loss",
    "fql_step",
    "PolicyBackend",
    "RewardFn",
    "RolloutBackend",
    "WeightSyncPort",
    "Env",
    "GrpoStepRunner",
    "PpoStepRunner",
    "FlowGrpoStepRunner",
    "AudioLmGrpoStepRunner",
    "DreamerStepRunner",
]
