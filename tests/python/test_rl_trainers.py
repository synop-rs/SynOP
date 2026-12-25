"""End-to-end live callback-bridged Python tests for ALL 20 Rust trainers split by layer:
- `synop.rl`: 9 pure RL trainers
- `synop.supervised`: 1 SFT trainer
- `synop.alignment`: 4 offline preference / reward trainers
- `synop.distill`: 6 distillation / direct-reward trainers
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import pytest

import synop._core as _core
from synop import alignment, distill, rl, supervised


PURE_RL_9_TRAINERS = [
    "GrpoTrainer",
    "PpoTrainer",
    "EnvPpoTrainer",
    "SacTrainer",
    "DqnTrainer",
    "DreamerTrainer",
    "FlowGrpoTrainer",
    "VideoGrpoTrainer",
    "AudioLmGrpoTrainer",
]

SUPERVISED_1_TRAINER = [
    "SftTrainer",
]

ALIGNMENT_4_TRAINERS = [
    "DpoTrainer",
    "RewardTrainer",
    "DiffusionDpoTrainer",
    "AudioLmDpoTrainer",
]

DISTILL_6_TRAINERS = [
    "OpdTrainer",
    "DmdTrainer",
    "ScmTrainer",
    "AudioLmOpdTrainer",
    "SelfForcingVideoTrainer",
    "ReflTrainer",
]

ALL_20_TRAINERS = (
    PURE_RL_9_TRAINERS
    + SUPERVISED_1_TRAINER
    + ALIGNMENT_4_TRAINERS
    + DISTILL_6_TRAINERS
)


def _l2_norm(vals: Sequence[float]) -> float:
    return math.sqrt(sum(float(v) * float(v) for v in vals))


def _assert_step_ok(
    summary: dict[str, Any],
    trainer: Any,
    expected_step: int,
    prev_gen: int,
    required_metric_key: str,
) -> int:
    assert summary["step"] == expected_step
    assert trainer.step_count == expected_step
    assert isinstance(summary["loss"], float) and math.isfinite(summary["loss"])
    assert isinstance(summary["grad_norm"], float) and math.isfinite(summary["grad_norm"])
    assert summary["grad_norm"] >= 0.0
    assert isinstance(summary["weight_generation"], int)
    assert summary["weight_generation"] > prev_gen
    metrics = summary["metrics"]
    assert isinstance(metrics, dict) and len(metrics) > 0
    assert required_metric_key in metrics
    for k, v in metrics.items():
        assert isinstance(k, str)
        assert isinstance(v, float) and math.isfinite(v), f"non-finite metric {k}={v}"
    return int(summary["weight_generation"])


# ============================================================================
# Stateful Live Python Backend Implementations (Real Math, Zero Mocks)
# ============================================================================


class LiveTokenPolicy:
    def __init__(self, init_bias: float = -0.3) -> None:
        self.bias = init_bias
        self.val_bias = 0.25
        self.gen = 0

    def compute_log_probs(self, samples: Sequence[dict[str, Any]]) -> list[list[float]]:
        out: list[list[float]] = []
        for s in samples:
            resp = s["response_ids"]
            out.append([self.bias - 0.05 * ((tok % 5) + 1) for tok in resp])
        return out

    def compute_values(self, samples: Sequence[dict[str, Any]]) -> list[list[float]]:
        out: list[list[float]] = []
        for s in samples:
            resp = s["response_ids"]
            out.append([self.val_bias + 0.02 * (tok % 4) for tok in resp])
        return out

    def apply_step(
        self,
        samples: Sequence[dict[str, Any]],
        grad_signals: Sequence[Sequence[float]],
        learning_rate: float,
        max_grad_norm: float | None = None,
    ) -> float:
        flat = [g for row in grad_signals for g in row]
        norm = _l2_norm(flat)
        if max_grad_norm is not None and norm > max_grad_norm and norm > 0.0:
            scale = max_grad_norm / norm
            flat = [g * scale for g in flat]
            norm = max_grad_norm
        mean_g = sum(flat) / max(len(flat), 1)
        self.bias -= learning_rate * mean_g
        self.val_bias -= 0.5 * learning_rate * mean_g
        self.gen += 1
        return norm

    def weight_generation(self) -> int:
        return self.gen

    def snapshot_params(self) -> dict[str, list[float]]:
        return {"bias": [self.bias], "val_bias": [self.val_bias]}


class LiveTokenRollout:
    def __init__(self, policy: LiveTokenPolicy) -> None:
        self.policy = policy
        self._next_id = 1

    def generate(self, prompts: Sequence[dict[str, Any]], group_size: int) -> list[dict[str, Any]]:
        samples: list[dict[str, Any]] = []
        for p in prompts:
            pid = int(p["prompt_id"])
            prompt_ids = list(p["token_ids"]) or [1, 2]
            for g in range(group_size):
                resp = [10 + g, 11 + g, 12 + g]
                old_lp = [self.policy.bias - 0.05 * ((t % 5) + 1) for t in resp]
                ref_lp = [-0.45 - 0.05 * ((t % 5) + 1) for t in resp]
                samples.append(
                    {
                        "sample_id": self._next_id,
                        "group_id": pid,
                        "prompt_ids": prompt_ids,
                        "response_ids": resp,
                        "old_log_probs": old_lp,
                        "ref_log_probs": ref_lp,
                        "values": [0.2 + 0.05 * g] * len(resp),
                        "finish_reason": "stop",
                    }
                )
                self._next_id += 1
        return samples


class LivePointEnv:
    def __init__(self, obs_dim: int = 4, discrete: bool = False) -> None:
        self.obs_dim = obs_dim
        self.discrete = discrete
        self.state = [0.0] * obs_dim
        self.t = 0

    def reset(self, seed: int | None = None) -> tuple[list[float], dict[str, Any]]:
        base = float((seed or 0) % 7) * 0.05
        self.state = [base + 0.1 * i for i in range(self.obs_dim)]
        self.t = 0
        return list(self.state), {}

    def step(self, action: Any) -> tuple[list[float], float, bool, bool, dict[str, Any]]:
        self.t += 1
        if self.discrete:
            delta = 0.1 if int(action) % 2 == 0 else -0.1
            self.state = [s * 0.9 + delta for s in self.state]
        else:
            act = list(action)
            self.state = [
                s * 0.9 + 0.1 * float(act[i % len(act)]) for i, s in enumerate(self.state)
            ]
        reward = 1.0 - 0.1 * sum(s * s for s in self.state)
        terminated = self.t >= 6
        truncated = False
        return list(self.state), float(reward), terminated, truncated, {"step": float(self.t)}


class LiveControlActorCritic:
    def __init__(self, action_dim: int = 2, discrete: bool = False) -> None:
        self.action_dim = action_dim
        self.discrete = discrete
        self.w = 0.25
        self.v_w = 0.15
        self.gen = 0

    def act(self, obs: Sequence[float]) -> tuple[Any, float, float]:
        s = sum(obs) / max(len(obs), 1)
        val = self.v_w * s + 0.1
        if self.discrete:
            a = 0 if (self.w * s) >= 0.0 else 1 % self.action_dim
            return a, -0.6931, val
        act = [math.tanh(self.w * (obs[i % len(obs)] + 0.1 * i)) for i in range(self.action_dim)]
        return act, -0.5, val

    def value(self, obs: Sequence[float]) -> float:
        return self.v_w * (sum(obs) / max(len(obs), 1)) + 0.1

    def evaluate(self, obs: Sequence[float], action: Any) -> tuple[float, float, float]:
        s = sum(obs) / max(len(obs), 1)
        lp = -0.55 - 0.05 * self.w * s
        val = self.v_w * s + 0.1
        return lp, val, 0.25

    def update(
        self,
        transitions: Sequence[dict[str, Any]],
        log_prob_grads: Sequence[float],
        returns: Sequence[float],
        vf_coef: float,
        learning_rate: float,
        max_grad_norm: float | None = None,
    ) -> float:
        gn = _l2_norm(log_prob_grads)
        if max_grad_norm is not None and gn > max_grad_norm:
            gn = max_grad_norm
        mean_g = sum(log_prob_grads) / max(len(log_prob_grads), 1)
        mean_r = sum(returns) / max(len(returns), 1)
        self.w -= learning_rate * mean_g
        self.v_w += learning_rate * vf_coef * 0.01 * mean_r
        self.gen += 1
        return gn

    def weight_generation(self) -> int:
        return self.gen


class LiveSacAgent:
    def __init__(self, action_dim: int = 2) -> None:
        self.action_dim = action_dim
        self.actor_w = 0.2
        self.q1_w = 0.3
        self.q2_w = 0.25
        self.tq1_w = 0.3
        self.tq2_w = 0.25
        self.gen = 0

    def sample_action(self, obs: Sequence[float], deterministic: bool) -> tuple[list[float], float]:
        s = sum(obs) / max(len(obs), 1)
        act = [math.tanh(self.actor_w * (s + 0.1 * i)) for i in range(self.action_dim)]
        lp = -0.4 if deterministic else -0.6 - 0.02 * abs(s)
        return act, lp

    def eval_q_pair(self, obs: Sequence[float], action: Sequence[float]) -> tuple[float, float]:
        f = sum(obs) * 0.1 + sum(action) * 0.2
        return self.q1_w * f + 0.5, self.q2_w * f + 0.45

    def eval_target_q_pair(self, obs: Sequence[float], action: Sequence[float]) -> tuple[float, float]:
        f = sum(obs) * 0.1 + sum(action) * 0.2
        return self.tq1_w * f + 0.5, self.tq2_w * f + 0.45

    def update_critics(
        self,
        transitions: Sequence[dict[str, Any]],
        targets: Sequence[float],
        is_weights: Sequence[float],
        learning_rate: float,
    ) -> float:
        err = sum(t * w for t, w in zip(targets, is_weights)) / max(len(targets), 1)
        self.q1_w += learning_rate * 0.01 * err
        self.q2_w += learning_rate * 0.01 * err
        return abs(err) * 0.1 + 0.05

    def update_actor(
        self,
        obs_batch: Sequence[Sequence[float]],
        alpha: float,
        learning_rate: float,
    ) -> float:
        mean_o = sum(sum(o) for o in obs_batch) / max(len(obs_batch), 1)
        self.actor_w -= learning_rate * 0.01 * (alpha + mean_o)
        self.gen += 1
        return abs(mean_o) * 0.05 + 0.05

    def soft_update_targets(self, tau: float) -> None:
        self.tq1_w = tau * self.q1_w + (1.0 - tau) * self.tq1_w
        self.tq2_w = tau * self.q2_w + (1.0 - tau) * self.tq2_w

    def weight_generation(self) -> int:
        return self.gen


class LiveDqnAgent:
    def __init__(self, num_actions: int = 3) -> None:
        self.num_actions = num_actions
        self.w = [0.1 * (i + 1) for i in range(num_actions)]
        self.tw = list(self.w)
        self.gen = 0

    def q_values(self, obs: Sequence[float]) -> list[float]:
        s = sum(obs) / max(len(obs), 1)
        return [w * (1.0 + s) for w in self.w]

    def target_q_values(self, obs: Sequence[float]) -> list[float]:
        s = sum(obs) / max(len(obs), 1)
        return [w * (1.0 + s) for w in self.tw]

    def update_q_network(
        self,
        transitions: Sequence[dict[str, Any]],
        targets: Sequence[float],
        is_weights: Sequence[float],
        huber_delta: float,
        learning_rate: float,
    ) -> float:
        grad = sum(t * w for t, w in zip(targets, is_weights)) / max(len(targets), 1)
        self.w = [w + learning_rate * 0.01 * grad for w in self.w]
        self.gen += 1
        return min(abs(grad), huber_delta) + 0.05

    def sync_target_network(self, tau: float) -> None:
        self.tw = [tau * w + (1.0 - tau) * tw for w, tw in zip(self.w, self.tw)]

    def weight_generation(self) -> int:
        return self.gen


class LiveWorldModel:
    def __init__(self, action_dim: int = 2, latent_dim: int = 3) -> None:
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.wm_w = 0.2
        self.ac_w = 0.15
        self.gen = 0

    def act_real(self, obs: Sequence[float]) -> tuple[list[float], float, float]:
        s = sum(obs) / max(len(obs), 1)
        act = [math.tanh(self.ac_w * (s + 0.1 * i)) for i in range(self.action_dim)]
        return act, -0.5, 0.4 + 0.1 * s

    def update_world_model(
        self, transitions: Sequence[dict[str, Any]], learning_rate: float
    ) -> dict[str, float]:
        mean_r = sum(float(tr["reward"]) for tr in transitions) / max(len(transitions), 1)
        self.wm_w += learning_rate * 0.01 * mean_r
        return {
            "dynamics_kl": 0.12,
            "recon_loss": 0.25,
            "reward_loss": 0.08,
            "continue_loss": 0.04,
            "grad_norm": 0.3,
        }

    def imagine_rollouts(
        self, start_obs: Sequence[Sequence[float]], horizon: int
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for obs in start_obs:
            s = sum(obs) / max(len(obs), 1)
            latents = [[self.wm_w * s + 0.05 * t + 0.01 * d for d in range(self.latent_dim)] for t in range(horizon)]
            actions = [[0.1 * ((t % 3) - 1)] * self.action_dim for t in range(horizon)]
            rewards = [0.5 + 0.05 * t for t in range(horizon)]
            continues = [0.95 for _ in range(horizon)]
            values = [0.4 + 0.04 * t for t in range(horizon)]
            log_probs = [-0.5 for _ in range(horizon)]
            out.append(
                {
                    "latent_states": latents,
                    "actions": actions,
                    "predicted_rewards": rewards,
                    "predicted_continues": continues,
                    "values": values,
                    "log_probs": log_probs,
                }
            )
        return out

    def update_actor_critic_imagined(
        self,
        imaginations: Sequence[dict[str, Any]],
        lambda_returns: Sequence[Sequence[float]],
        advantages: Sequence[Sequence[float]],
        learning_rate: float,
    ) -> tuple[float, float, float]:
        flat_adv = [a for row in advantages for a in row]
        mean_adv = sum(flat_adv) / max(len(flat_adv), 1)
        self.ac_w += learning_rate * 0.05 * mean_adv
        self.gen += 1
        return 0.2, 0.15, _l2_norm(flat_adv) * 0.1 + 0.05

    def weight_generation(self) -> int:
        return self.gen


class LiveGenerator:
    def __init__(self) -> None:
        self.scale = 0.8
        self.gen = 0

    def generate(
        self, noise: Sequence[float], conditioning: Sequence[float], timestep: float
    ) -> list[float]:
        c = sum(conditioning) / max(len(conditioning), 1) if conditioning else 0.0
        return [self.scale * n + 0.1 * c * timestep for n in noise]

    def apply_generator_step(
        self,
        noise_batch: Sequence[Sequence[float]],
        conditioning_batch: Sequence[Sequence[float]],
        timesteps: Sequence[float],
        output_grads: Sequence[Sequence[float]],
        learning_rate: float,
        max_grad_norm: float | None = None,
    ) -> float:
        flat = [g for row in output_grads for g in row]
        gn = _l2_norm(flat)
        if max_grad_norm is not None and gn > max_grad_norm:
            gn = max_grad_norm
        mean_g = sum(flat) / max(len(flat), 1)
        self.scale -= learning_rate * mean_g
        self.gen += 1
        return gn

    def weight_generation(self) -> int:
        return self.gen

    def snapshot_params(self) -> dict[str, list[float]]:
        return {"scale": [self.scale]}


class LiveScoreCritic:
    def __init__(self) -> None:
        self.fake_bias = 0.1

    def predict_real_score(
        self, noisy_x: Sequence[float], conditioning: Sequence[float], timestep: float
    ) -> list[float]:
        return [0.5 * x for x in noisy_x]

    def predict_fake_score(
        self, noisy_x: Sequence[float], conditioning: Sequence[float], timestep: float
    ) -> list[float]:
        return [0.5 * x + self.fake_bias for x in noisy_x]

    def update_fake_score(
        self,
        noisy_batch: Sequence[Sequence[float]],
        conditioning_batch: Sequence[Sequence[float]],
        timesteps: Sequence[float],
        targets: Sequence[Sequence[float]],
        learning_rate: float,
    ) -> float:
        self.fake_bias *= 1.0 - min(learning_rate, 0.5)
        return 0.15


class LiveGanDiscriminator:
    def __init__(self) -> None:
        self.w = 0.3

    def gan_logit(
        self, noisy_x: Sequence[float], conditioning: Sequence[float], timestep: float
    ) -> float:
        return self.w * (sum(noisy_x) / max(len(noisy_x), 1))

    def update_gan_critic(
        self,
        real_noisy: Sequence[Sequence[float]],
        fake_noisy: Sequence[Sequence[float]],
        conditioning: Sequence[Sequence[float]],
        timesteps: Sequence[float],
        learning_rate: float,
    ) -> float:
        self.w += learning_rate * 0.01
        return 0.1


# ============================================================================
# Export Parity Check
# ============================================================================


def test_all_20_rl_trainers_exported_on_synop_rl() -> None:
    assert len(ALL_20_TRAINERS) == 20
    # 9 pure RL trainers live exclusively on `synop.rl`
    for name in PURE_RL_9_TRAINERS:
        assert hasattr(rl, name), f"synop.rl missing pure RL trainer {name}"
        assert hasattr(_core.rl, name), f"synop._core.rl missing {name}"
        assert getattr(rl, name) is getattr(_core.rl, name)

    # 11 non-RL trainers live in their proper sibling modules (both Python and PyO3 `_core`) and MUST NOT leak into `rl`
    for mod, core_mod, names in (
        (supervised, _core.supervised, SUPERVISED_1_TRAINER),
        (alignment, _core.alignment, ALIGNMENT_4_TRAINERS),
        (distill, _core.distill, DISTILL_6_TRAINERS),
    ):
        for name in names:
            assert hasattr(mod, name), f"{mod.__name__} missing {name}"
            assert hasattr(core_mod, name), f"{core_mod.__name__} missing {name}"
            assert not hasattr(rl, name), f"non-RL trainer {name} must not leak into synop.rl"
            assert not hasattr(_core.rl, name), f"non-RL trainer {name} must not leak into synop._core.rl"
            assert getattr(mod, name) is getattr(core_mod, name)


# ============================================================================
# 1..6: LLM / Alignment / Reward Trainers
# ============================================================================


def test_grpo_trainer_live() -> None:
    policy = LiveTokenPolicy()
    rollout = LiveTokenRollout(policy)
    sync_calls: list[int] = []

    def reward_fn(samples: Sequence[dict[str, Any]]) -> list[float]:
        return [float(sum(s["response_ids"]) % 7) * 0.25 for s in samples]

    def weight_sync(gen: int, params: dict[str, list[float]]) -> int:
        sync_calls.append(gen)
        return gen

    trainer = rl.GrpoTrainer(
        policy,
        rollout,
        reward_fn,
        use_cached_ref=True,
        weight_sync=weight_sync,
        group_size=3,
        ppo_epochs=2,
        learning_rate=0.02,
    )
    prompts = [{"prompt_id": 1, "token_ids": [1, 2]}, {"prompt_id": 2, "token_ids": [3, 4]}]
    g1 = _assert_step_ok(trainer.step(prompts), trainer, 1, 0, "grpo/loss")
    _assert_step_ok(trainer.step(prompts), trainer, 2, g1, "grpo/reward_mean")
    assert len(sync_calls) == 2


def test_ppo_trainer_live() -> None:
    policy = LiveTokenPolicy()
    rollout = LiveTokenRollout(policy)
    trainer = rl.PpoTrainer(
        policy,
        rollout,
        lambda samples: [1.0 + 0.1 * i for i, _ in enumerate(samples)],
        use_cached_ref=True,
        ppo_epochs=2,
        learning_rate=0.01,
    )
    prompts = [[1, 2, 3], [4, 5]]
    g1 = _assert_step_ok(trainer.step(prompts), trainer, 1, 0, "ppo/loss")
    _assert_step_ok(trainer.step(prompts), trainer, 2, g1, "ppo/value_loss")


def test_dpo_trainer_live_paired_and_kto() -> None:
    policy = LiveTokenPolicy()
    trainer = alignment.DpoTrainer(policy, use_cached_ref=True, beta=0.1, algorithm="sigmoid", learning_rate=0.02)
    pairs = [
        {
            "prompt_id": 1,
            "chosen": {"prompt_ids": [1], "response_ids": [10, 11], "old_log_probs": [-0.3, -0.3], "ref_log_probs": [-0.4, -0.4]},
            "rejected": {"prompt_ids": [1], "response_ids": [14, 15], "old_log_probs": [-0.8, -0.8], "ref_log_probs": [-0.6, -0.6]},
        }
    ]
    g1 = _assert_step_ok(trainer.step(pairs), trainer, 1, 0, "dpo/loss")
    _assert_step_ok(trainer.step(pairs), trainer, 2, g1, "dpo/accuracy")

    # Also verify KTO unpaired step
    kto_policy = LiveTokenPolicy()
    kto_trainer = alignment.DpoTrainer(kto_policy, use_cached_ref=True, algorithm="kto", learning_rate=0.02)
    kto_batch = [
        {
            "prompt_id": 1,
            "desirable": True,
            "sample": {"prompt_ids": [1], "response_ids": [10, 11], "old_log_probs": [-0.3, -0.3], "ref_log_probs": [-0.4, -0.4]},
        },
        {
            "prompt_id": 2,
            "desirable": False,
            "sample": {"prompt_ids": [2], "response_ids": [14, 15], "old_log_probs": [-0.9, -0.9], "ref_log_probs": [-0.5, -0.5]},
        },
    ]
    _assert_step_ok(kto_trainer.step_kto(kto_batch), kto_trainer, 1, 0, "kto/loss")


def test_sft_trainer_live() -> None:
    policy = LiveTokenPolicy()
    trainer = supervised.SftTrainer(policy, learning_rate=0.02, completion_only=True)
    batch = [
        {"input_ids": [1, 2, 3], "target_ids": [2, 3, 4], "loss_mask": [False, True, True]},
        {"input_ids": [5, 6, 7], "target_ids": [6, 7, 8], "loss_mask": [False, True, True]},
    ]
    g1 = _assert_step_ok(trainer.step(batch), trainer, 1, 0, "sft/loss")
    _assert_step_ok(trainer.step(batch), trainer, 2, g1, "sft/perplexity")


def test_opd_trainer_live() -> None:
    student = LiveTokenPolicy(init_bias=-0.5)
    rollout = LiveTokenRollout(student)
    teacher = lambda samples: [[-0.25 for _ in s["response_ids"]] for s in samples]
    reward_fn = lambda samples: [float(i + 1) * 0.5 for i, _ in enumerate(samples)]
    trainer = distill.OpdTrainer(
        student,
        rollout,
        teacher,
        reward_fn=reward_fn,
        group_size=2,
        divergence="jsd",
        distill_weight=1.0,
        rl_weight=0.25,
        learning_rate=0.02,
    )
    prompts = [{"prompt_id": 7, "token_ids": [1, 2]}]
    g1 = _assert_step_ok(trainer.step(prompts), trainer, 1, 0, "opd/loss")
    _assert_step_ok(trainer.step(prompts), trainer, 2, g1, "opd/distill_loss")


def test_reward_trainer_live() -> None:
    model = LiveTokenPolicy()
    trainer = alignment.RewardTrainer(model, learning_rate=0.02, margin=0.1)
    pairs = [
        {
            "prompt_id": 1,
            "chosen": {"prompt_ids": [1], "response_ids": [10, 11]},
            "rejected": {"prompt_ids": [1], "response_ids": [12, 13]},
        }
    ]
    g1 = _assert_step_ok(trainer.step(pairs), trainer, 1, 0, "rm/loss")
    _assert_step_ok(trainer.step(pairs), trainer, 2, g1, "rm/accuracy")


# ============================================================================
# 7..10: Control & World-Model RL Trainers
# ============================================================================


def test_env_ppo_trainer_live() -> None:
    agent = LiveControlActorCritic(action_dim=2, discrete=False)
    trainer = rl.EnvPpoTrainer(
        agent,
        lambda idx: LivePointEnv(obs_dim=4, discrete=False),
        obs_dim=4,
        action_dim=2,
        is_discrete=False,
        num_envs=2,
        rollout_steps=6,
        ppo_epochs=2,
        learning_rate=0.01,
    )
    g1 = _assert_step_ok(trainer.step(), trainer, 1, 0, "env_ppo/loss")
    _assert_step_ok(trainer.step(), trainer, 2, g1, "env_ppo/env_steps_total")
    assert trainer.env_steps_total == 24


def test_sac_trainer_live_with_shared_replay_buffer() -> None:
    agent = LiveSacAgent(action_dim=2)
    env = LivePointEnv(obs_dim=4, discrete=False)
    buf = rl.UniformReplayBuffer(capacity=128, seed=11)
    trainer = rl.SacTrainer(
        agent,
        env,
        replay_buffer=buf,
        obs_dim=4,
        action_dim=2,
        batch_size=4,
        learning_starts=4,
        learning_rate=0.01,
    )
    g1 = _assert_step_ok(trainer.step(collect_steps=4), trainer, 1, 0, "sac/critic_loss")
    assert len(buf) == 4 and trainer.replay_len == 4
    _assert_step_ok(trainer.step(collect_steps=2), trainer, 2, g1, "sac/actor_loss")
    assert len(buf) == 6 and trainer.alpha > 0.0


def test_dqn_trainer_live_with_prioritized_replay_buffer() -> None:
    agent = LiveDqnAgent(num_actions=3)
    env = LivePointEnv(obs_dim=4, discrete=True)
    per = rl.PrioritizedReplayBuffer(capacity=128, alpha=0.6, beta=0.4, seed=13)
    trainer = rl.DqnTrainer(
        agent,
        env,
        replay_buffer=per,
        obs_dim=4,
        num_actions=3,
        batch_size=4,
        learning_starts=4,
        target_update_every=1,
        learning_rate=0.01,
    )
    g1 = _assert_step_ok(trainer.step(collect_steps=4), trainer, 1, 0, "dqn/loss")
    assert len(per) == 4
    _assert_step_ok(trainer.step(collect_steps=2), trainer, 2, g1, "dqn/epsilon")
    assert len(per) == 6 and 0.0 <= trainer.epsilon <= 1.0


def test_dreamer_trainer_live_with_shared_replay_buffer() -> None:
    wm = LiveWorldModel(action_dim=2, latent_dim=3)
    env = LivePointEnv(obs_dim=4, discrete=False)
    buf = rl.UniformReplayBuffer(capacity=128, seed=17)
    trainer = rl.DreamerTrainer(
        wm,
        env,
        replay_buffer=buf,
        obs_dim=4,
        action_dim=2,
        batch_size=4,
        learning_starts=4,
        imagination_horizon=4,
        learning_rate=0.01,
    )
    g1 = _assert_step_ok(trainer.step(collect_steps=4), trainer, 1, 0, "dreamer/total_loss")
    assert len(buf) == 4
    _assert_step_ok(trainer.step(collect_steps=2), trainer, 2, g1, "dreamer/world_model_loss")
    assert len(buf) == 6


# ============================================================================
# 11..15: Diffusion / Flow / Video RL Trainers
# ============================================================================


def test_flow_grpo_trainer_live() -> None:
    class FlowPolicy:
        def __init__(self) -> None:
            self.bias = -0.2
            self.gen = 0

        def compute_log_probs(self, samples: Sequence[dict[str, Any]]) -> list[list[float]]:
            return [[lp + self.bias * 0.1 for lp in s["step_log_probs"]] for s in samples]

        def apply_step(self, samples: Any, grads: Sequence[Sequence[float]], lr: float, _clip: Any = None) -> float:
            flat = [g for r in grads for g in r]
            self.bias -= lr * (sum(flat) / max(len(flat), 1))
            self.gen += 1
            return _l2_norm(flat)

        def weight_generation(self) -> int:
            return self.gen

    def rollout(prompts: Sequence[dict[str, Any]], group_size: int) -> list[dict[str, Any]]:
        out = []
        sid = 1
        for p in prompts:
            for g in range(group_size):
                out.append(
                    {
                        "sample_id": sid,
                        "group_id": p["prompt_id"],
                        "latent_shape": [1, 2, 1, 2, 2],
                        "timesteps": [1.0, 0.5, 0.25],
                        "step_log_probs": [-0.4 - 0.05 * g, -0.35, -0.3],
                        "step_ref_log_probs": [-0.4, -0.4, -0.4],
                        "final_sample": [0.1 * g, 0.2, 0.3, 0.4],
                        "prompt_embedding": list(p["conditioning"]),
                    }
                )
                sid += 1
        return out

    trainer = rl.FlowGrpoTrainer(
        FlowPolicy(),
        rollout,
        lambda samples: [sum(s["final_sample"]) for s in samples],
        use_cached_ref=True,
        group_size=3,
        video_early_step_boost=1.2,
        learning_rate=0.02,
    )
    prompts = [[0.5, -0.2, 0.1]]
    g1 = _assert_step_ok(trainer.step(prompts), trainer, 1, 0, "flow_grpo/loss")
    _assert_step_ok(trainer.step(prompts), trainer, 2, g1, "flow_grpo/video_ratio")


def test_diffusion_dpo_trainer_live() -> None:
    class DiffPolicy:
        def __init__(self) -> None:
            self.shift = 0.05
            self.gen = 0

        def compute_log_probs(self, samples: Sequence[dict[str, Any]]) -> list[list[float]]:
            return [[v + self.shift for v in s["pred_velocity_or_eps"]] for s in samples]

        def apply_step(self, samples: Any, grads: Sequence[Sequence[float]], lr: float, _clip: Any = None) -> float:
            flat = [g for r in grads for g in r]
            self.shift -= lr * (sum(flat) / max(len(flat), 1))
            self.gen += 1
            return _l2_norm(flat)

        def weight_generation(self) -> int:
            return self.gen

    trainer = alignment.DiffusionDpoTrainer(DiffPolicy(), beta=10.0, learning_rate=0.01)
    pairs = [
        {
            "prompt_id": 1,
            "chosen": {
                "pred_velocity_or_eps": [0.1, 0.2, 0.1],
                "ref_velocity_or_eps": [0.4, 0.4, 0.4],
                "target_velocity_or_eps": [0.0, 0.0, 0.0],
                "final_sample": [0.1, 0.2, 0.1],
            },
            "rejected": {
                "pred_velocity_or_eps": [0.8, 0.7, 0.9],
                "ref_velocity_or_eps": [0.4, 0.4, 0.4],
                "target_velocity_or_eps": [0.0, 0.0, 0.0],
                "final_sample": [0.8, 0.7, 0.9],
            },
        }
    ]
    g1 = _assert_step_ok(trainer.step(pairs), trainer, 1, 0, "diffusion_dpo/loss")
    _assert_step_ok(trainer.step(pairs), trainer, 2, g1, "diffusion_dpo/accuracy")


def test_refl_trainer_live() -> None:
    class ReflPolicy:
        def __init__(self) -> None:
            self.bias = 0.2
            self.gen = 0

        def compute_log_probs(self, samples: Sequence[dict[str, Any]]) -> list[list[float]]:
            return [[v + self.bias for v in s["pred_velocity_or_eps"]] for s in samples]

        def apply_step(self, samples: Any, grads: Sequence[Sequence[float]], lr: float, _clip: Any = None) -> float:
            flat = [g for r in grads for g in r]
            self.bias -= lr * (sum(flat) / max(len(flat), 1))
            self.gen += 1
            return _l2_norm(flat)

        def weight_generation(self) -> int:
            return self.gen

    def diff_reward(traj: dict[str, Any], pred: Sequence[float]) -> tuple[float, list[float]]:
        # Maximize negative L2 distance to target [1.0, 1.0, ...]
        rew = -sum((p - 1.0) ** 2 for p in pred) / max(len(pred), 1)
        grad = [-2.0 * (p - 1.0) / max(len(pred), 1) for p in pred]
        return float(rew), grad

    trainer = distill.ReflTrainer(ReflPolicy(), diff_reward, reward_scale=1.0, anchor_weight=0.1, learning_rate=0.02)
    trajs = [
        {
            "pred_velocity_or_eps": [0.2, 0.3, 0.4],
            "ref_velocity_or_eps": [0.2, 0.3, 0.4],
            "final_sample": [0.2, 0.3, 0.4],
        }
    ]
    g1 = _assert_step_ok(trainer.step(trajs), trainer, 1, 0, "refl/loss")
    _assert_step_ok(trainer.step(trajs), trainer, 2, g1, "refl/reward_mean")


def test_video_grpo_trainer_live() -> None:
    class VideoPolicy:
        def __init__(self) -> None:
            self.bias = -0.1
            self.gen = 0

        def compute_log_probs(self, samples: Sequence[dict[str, Any]]) -> list[list[float]]:
            return [[lp + self.bias * 0.05 for lp in s["chunk_log_probs"]] for s in samples]

        def apply_step(self, samples: Any, grads: Sequence[Sequence[float]], lr: float, _clip: Any = None) -> float:
            flat = [g for r in grads for g in r]
            self.bias -= lr * (sum(flat) / max(len(flat), 1))
            self.gen += 1
            return _l2_norm(flat)

        def weight_generation(self) -> int:
            return self.gen

    def video_rollout(prompts: Sequence[dict[str, Any]], group_size: int) -> list[dict[str, Any]]:
        out = []
        sid = 1
        for p in prompts:
            for g in range(group_size):
                out.append(
                    {
                        "sample_id": sid,
                        "group_id": p["prompt_id"],
                        "chunk_log_probs": [-0.4 - 0.05 * g, -0.35],
                        "chunk_ref_log_probs": [-0.4, -0.4],
                        "chunk_boundaries": [0, 2, 4],
                        "frame_latents": [
                            [0.1 * g, 0.2],
                            [0.1 * g + 0.05, 0.22],
                            [0.1 * g + 0.1, 0.24],
                            [0.1 * g + 0.15, 0.26],
                        ],
                        "conditioning": list(p["conditioning"]),
                        "fps": 24.0,
                    }
                )
                sid += 1
        return out

    trainer = rl.VideoGrpoTrainer(
        VideoPolicy(),
        video_rollout,
        lambda samples: [1.0 + 0.3 * i for i, _ in enumerate(samples)],
        use_cached_ref=True,
        group_size=3,
        learning_rate=0.02,
    )
    prompts = [[0.2, 0.4, 0.6]]
    g1 = _assert_step_ok(trainer.step(prompts), trainer, 1, 0, "video_grpo/loss")
    _assert_step_ok(trainer.step(prompts), trainer, 2, g1, "video_grpo/temporal_penalty_mean")


def test_self_forcing_video_trainer_live() -> None:
    gen = LiveGenerator()
    critic = LiveScoreCritic()
    trainer = distill.SelfForcingVideoTrainer(
        gen,
        critic,
        fake_score_steps_per_gen_step=2,
        boundary_continuity_weight=0.1,
        grad_horizon_chunks=2,
        learning_rate=0.01,
    )
    batch = [
        {
            "chunk_noises": [[0.2, -0.1, 0.3], [0.1, 0.2, -0.2], [-0.1, 0.4, 0.1]],
            "chunk_diff_noises": [[0.05, 0.05, 0.05], [-0.05, 0.05, 0.02], [0.02, -0.02, 0.04]],
            "chunk_timesteps": [0.7, 0.5, 0.3],
            "prompt_conditioning": [0.5, -0.5],
        }
    ]
    g1 = _assert_step_ok(trainer.step(batch), trainer, 1, 0, "self_forcing/loss")
    _assert_step_ok(trainer.step(batch), trainer, 2, g1, "self_forcing/boundary_loss")


# ============================================================================
# 16..20: Audio LM & Distillation (DMD / DMD2 / sCM) Trainers
# ============================================================================


class LiveAudioPolicy:
    def __init__(self, bias: float = -0.3) -> None:
        self.bias = bias
        self.gen = 0

    def compute_log_probs(self, samples: Sequence[dict[str, Any]]) -> list[list[float]]:
        out = []
        for s in samples:
            flat = [lp + self.bias * 0.05 for lp in s["text_old_log_probs"]]
            for cb in s["codebook_old_log_probs"]:
                flat.extend([lp + self.bias * 0.05 for lp in cb])
            out.append(flat)
        return out

    def apply_step(self, samples: Any, grads: Sequence[Sequence[float]], lr: float, _clip: Any = None) -> float:
        flat = [g for r in grads for g in r]
        self.bias -= lr * (sum(flat) / max(len(flat), 1))
        self.gen += 1
        return _l2_norm(flat)

    def weight_generation(self) -> int:
        return self.gen


def _make_audio_rollout(sample_id: int, group_id: int, offset: float = 0.0) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "group_id": group_id,
        "text_ids": [1, 2],
        "text_old_log_probs": [-0.3 - offset, -0.4 - offset],
        "text_ref_log_probs": [-0.35, -0.35],
        "codebook_tokens": [[10, 11, 12, 13], [20, 21, 22, 23]],
        "codebook_old_log_probs": [
            [-0.5 - offset, -0.45, -0.4, -0.35],
            [-0.6 - offset, -0.55, -0.5, -0.45],
        ],
        "codebook_ref_log_probs": [
            [-0.5, -0.5, -0.5, -0.5],
            [-0.55, -0.55, -0.55, -0.55],
        ],
        "alignment_spans": [(0, 2, 0, 4)],
        "sample_rate_hz": 24000,
        "frame_rate_hz": 12.5,
    }


def test_audio_lm_grpo_trainer_live() -> None:
    def audio_rollout(prompts: Sequence[dict[str, Any]], group_size: int) -> list[dict[str, Any]]:
        out = []
        sid = 1
        for p in prompts:
            for g in range(group_size):
                out.append(_make_audio_rollout(sid, int(p["prompt_id"]), offset=0.05 * g))
                sid += 1
        return out

    trainer = rl.AudioLmGrpoTrainer(
        LiveAudioPolicy(),
        audio_rollout,
        lambda samples: [1.0 + 0.25 * i for i, _ in enumerate(samples)],
        use_cached_ref=True,
        group_size=3,
        codebook_weights=[1.0, 0.5],
        learning_rate=0.02,
    )
    prompts = [[1, 2, 3]]
    g1 = _assert_step_ok(trainer.step(prompts), trainer, 1, 0, "audio_lm_grpo/loss")
    _assert_step_ok(trainer.step(prompts), trainer, 2, g1, "audio_lm_grpo/mean_codebooks")


def test_audio_lm_dpo_trainer_live() -> None:
    trainer = alignment.AudioLmDpoTrainer(
        LiveAudioPolicy(),
        use_cached_ref=True,
        beta=0.1,
        codebook_weights=[1.0, 0.5],
        learning_rate=0.02,
    )
    pairs = [
        {
            "prompt_id": 1,
            "chosen": _make_audio_rollout(1, 1, offset=0.0),
            "rejected": _make_audio_rollout(2, 1, offset=0.3),
        }
    ]
    g1 = _assert_step_ok(trainer.step(pairs), trainer, 1, 0, "audio_lm_dpo/loss")
    _assert_step_ok(trainer.step(pairs), trainer, 2, g1, "audio_lm_dpo/accuracy")


def test_audio_lm_opd_trainer_live_both_modes() -> None:
    def audio_rollout(prompts: Sequence[dict[str, Any]], group_size: int) -> list[dict[str, Any]]:
        out = []
        sid = 1
        for p in prompts:
            for g in range(group_size):
                out.append(_make_audio_rollout(sid, int(p["prompt_id"]), offset=0.04 * g))
                sid += 1
        return out

    # Mode 1: SpeechToSpeech
    def s2s_teacher(samples: Sequence[dict[str, Any]]) -> list[list[float]]:
        res = []
        for s in samples:
            n = len(s["text_old_log_probs"]) + sum(len(cb) for cb in s["codebook_old_log_probs"])
            res.append([-0.25] * n)
        return res

    s2s_trainer = distill.AudioLmOpdTrainer(
        LiveAudioPolicy(),
        audio_rollout,
        s2s_teacher,
        group_size=2,
        mode="speech_to_speech",
        codebook_weights=[1.0, 0.5],
        learning_rate=0.02,
    )
    g1 = _assert_step_ok(s2s_trainer.step([[1, 2]]), s2s_trainer, 1, 0, "audio_lm_opd/loss")
    _assert_step_ok(s2s_trainer.step([[1, 2]]), s2s_trainer, 2, g1, "audio_lm_opd/audio_loss")

    # Mode 2: TextTeacherToAudioStudent
    t2a_trainer = distill.AudioLmOpdTrainer(
        LiveAudioPolicy(),
        audio_rollout,
        lambda samples: [[-0.2 for _ in s["text_old_log_probs"]] for s in samples],
        use_cached_ref=True,
        group_size=2,
        mode="text_teacher_to_audio_student",
        codebook_weights=[1.0, 0.5],
        learning_rate=0.02,
    )
    _assert_step_ok(t2a_trainer.step([[1, 2]]), t2a_trainer, 1, 0, "audio_lm_opd/text_loss")


def test_dmd_trainer_live_with_gan_and_anchor() -> None:
    gen = LiveGenerator()
    critic = LiveScoreCritic()
    disc = LiveGanDiscriminator()
    trainer = distill.DmdTrainer(
        gen,
        critic,
        gan_discriminator=disc,
        fake_score_steps_per_gen_step=2,
        gan_weight=0.1,
        regression_anchor_weight=0.2,
        learning_rate=0.01,
    )
    batch = [
        {
            "noise": [0.5, -0.3, 0.2, 0.1],
            "conditioning": [0.1, 0.2],
            "diffusion_noise": [0.1, 0.1, -0.1, 0.05],
            "timestep": 0.5,
            "real_sample": [0.3, -0.2, 0.1, 0.05],
            "ode_anchor": [0.35, -0.25, 0.15, 0.08],
        }
    ]
    g1 = _assert_step_ok(trainer.step(batch), trainer, 1, 0, "dmd/loss")
    s2 = trainer.step(batch)
    _assert_step_ok(s2, trainer, 2, g1, "dmd/gan_critic_loss")
    assert s2["metrics"]["dmd/anchor_loss"] >= 0.0


def test_scm_trainer_live() -> None:
    gen = LiveGenerator()
    trainer = distill.ScmTrainer(gen, huber_c=0.05, tangent_warmup_steps=4, learning_rate=0.01)
    batch = [
        {
            "clean_sample": [0.4, -0.2, 0.6, 0.1],
            "noise": [-0.3, 0.5, 0.2, -0.4],
            "conditioning": [0.2, -0.1],
            "t_high": 0.6,
            "t_low": 0.3,
        }
    ]
    g1 = _assert_step_ok(trainer.step(batch), trainer, 1, 0, "scm/loss")
    _assert_step_ok(trainer.step(batch), trainer, 2, g1, "scm/warmup_scale")


# ============================================================================
# Error Propagation & Invalid Config Tests (Zero Panics)
# ============================================================================


def test_error_propagation_invalid_config_and_callback_exceptions() -> None:
    policy = LiveTokenPolicy()
    rollout = LiveTokenRollout(policy)

    # 1. Invalid config raises ValueError cleanly
    with pytest.raises(ValueError):
        rl.GrpoTrainer(policy, rollout, lambda s: [1.0] * len(s), learning_rate=0.0)
    with pytest.raises(ValueError):
        rl.GrpoTrainer(policy, rollout, lambda s: [1.0] * len(s), group_size=0)
    with pytest.raises(ValueError):
        rl.GrpoTrainer(policy, rollout, lambda s: [1.0] * len(s), kl_kind="invalid_kl")
    with pytest.raises(ValueError):
        alignment.DpoTrainer(policy, beta=-0.5)

    # 2. Empty batch raises ValueError cleanly
    sft = supervised.SftTrainer(policy)
    with pytest.raises(ValueError):
        sft.step([])

    # 3. Python callback raising ValueError propagates cleanly as ValueError without panicking
    def failing_reward(_samples: Sequence[dict[str, Any]]) -> list[float]:
        raise ValueError("reward callback boom")

    bad_grpo = rl.GrpoTrainer(policy, rollout, failing_reward, group_size=2)
    with pytest.raises(ValueError, match="reward callback boom"):
        bad_grpo.step([[1, 2]])

    # 4. Python callback raising RuntimeError propagates cleanly as RuntimeError without panicking
    class FailingEnv:
        def reset(self, seed: int | None = None) -> list[float]:
            return [0.0, 0.0, 0.0, 0.0]

        def step(self, action: Any) -> Any:
            raise RuntimeError("simulator crashed")

    bad_sac = rl.SacTrainer(LiveSacAgent(action_dim=2), FailingEnv(), obs_dim=4, action_dim=2)
    with pytest.raises(RuntimeError, match="simulator crashed"):
        bad_sac.step(collect_steps=1)
