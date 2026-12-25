"""Layer 6 (`synop.framework` + `synop.{rl,supervised,alignment,distill,runtime}`) E2E Python tests."""

from __future__ import annotations

import math
from typing import Any, Sequence

from synop import alignment, distill, framework, rl, runtime, supervised


def test_framework_train_config_grad_accum_and_checkpoint_store() -> None:
    cfg = framework.TrainConfig(max_steps=50, grad_accum_steps=4, learning_rate=3e-4)
    cfg.validate()
    assert cfg.max_steps == 50 and cfg.grad_accum_steps == 4

    ctrl = framework.GradAccumController(accum_steps=3)
    assert math.isclose(ctrl.accum_scale, 1.0 / 3.0, rel_tol=1e-5)
    assert ctrl.record_micro_step() is False
    assert ctrl.record_micro_step() is False
    assert ctrl.record_micro_step() is True
    assert ctrl.optimizer_step == 1

    norm, clipped = framework.clip_grad_norm_l2([3.0, 4.0], max_norm=2.5)
    assert math.isclose(norm, 5.0, abs_tol=1e-5)
    assert math.isclose(clipped[0], 1.5, abs_tol=1e-5)
    assert math.isclose(clipped[1], 2.0, abs_tol=1e-5)

    store = framework.InMemoryCheckpointStore()
    assert isinstance(store, framework.CheckpointPort)
    tag = store.save(
        tag="step-10",
        step=10,
        weight_generation=3,
        params={"w": [1.0, 2.0]},
        metrics={"loss": 0.25},
        extras={"meta": b"synop-l6"},
    )
    assert tag == "step-10"
    assert store.list_tags() == ["step-10"]
    snap = store.load("step-10")
    assert snap["step"] == 10
    assert snap["weight_generation"] == 3
    assert snap["params"]["w"] == [1.0, 2.0]
    assert snap["extras"]["meta"] == b"synop-l6"


def test_rl_universal_losses_across_all_domains() -> None:
    # SFT masked CE (`synop.supervised`)
    sft_loss, sft_grads = supervised.sft_masked_ce_loss([-0.5, -1.0, -2.0], [False, True, True])
    assert math.isclose(sft_loss, 1.5, abs_tol=1e-5)
    assert sft_grads[0] == 0.0 and sft_grads[1] < 0.0

    # GRPO (`synop.rl`) and KTO, ORPO, Bradley-Terry RM (`synop.alignment`)
    g_out = rl.grpo_loss([-0.4, -0.5], [-0.4, -0.5], [1.0, -1.0], ref_log_probs=[-0.5, -0.5])
    assert math.isfinite(g_out["total_loss"]) and len(g_out["log_prob_grads"]) == 2

    kto_val, kto_g = alignment.kto_loss([-0.3, -1.2], [-0.5, -0.5], [True, False], beta=0.1)
    assert kto_val > 0.0 and len(kto_g) == 2

    orpo_out = alignment.orpo_loss([-0.2, -0.3], [-1.5, -1.8], lam=0.1)
    assert orpo_out["accuracy"] == 1.0

    bt_out = alignment.bradley_terry_reward_loss([2.0, 1.5], [0.2, 0.5], margin=0.0)
    assert bt_out["accuracy"] == 1.0

    # Hybrid OPD + RLVR advantage & Fake Score denoising (`synop.distill`)
    hyb = distill.opd_hybrid_advantage([-1.0, -0.5], [-0.4, -0.5], rl_advantage=1.0, rl_weight=0.5, opd_weight=0.5)
    assert hyb[0] > hyb[1]
    assert distill.fake_score_denoising_loss([1.0, 2.0], [1.0, 2.0], weight=1.0) == 0.0

    # Diffusion-DPO (`synop.alignment`) & ReFL (`synop.distill`)
    ddpo_loss, ddpo_margin, gw, gl = alignment.diffusion_dpo_loss(
        [0.1, 0.1], [0.0, 0.0], [0.5, 0.5],
        [0.8, 0.8], [0.0, 0.0], [0.5, 0.5],
        beta=10.0,
    )
    assert ddpo_margin > 0.0 and ddpo_loss < math.log(2.0) and len(gw) == 2 and len(gl) == 2

    refl_loss, refl_g = distill.refl_direct_reward_loss(2.0, 1.0, [0.5, 0.5], [0.0, 0.0], anchor_weight=0.1)
    assert refl_loss < 0.0 and len(refl_g) == 2

    # Control & Offline RL: SAC, TD3, Double-DQN, CQL, IQL
    sac_c, td_err = rl.sac_critic_loss([1.0, 2.0], [1.5, 1.5])
    assert sac_c > 0.0 and len(td_err) == 2
    assert math.isfinite(rl.sac_actor_loss([-0.5, -0.4], [2.0, 3.0], alpha=0.2))
    assert math.isclose(rl.td3_actor_loss([2.0, 4.0]), -3.0, abs_tol=1e-5)

    dqn_l, dqn_td = rl.double_dqn_huber_loss([1.0, 2.0], [1.5, 0.5], delta=1.0)
    assert dqn_l > 0.0 and len(dqn_td) == 2

    cql_pen = rl.cql_conservative_penalty([[1.0, 2.0, 3.0], [0.5, 1.5]], [2.0, 0.5], cql_alpha=1.0)
    assert cql_pen > 0.0
    assert rl.iql_expectile_loss([2.0, 1.0], [1.5, 1.5], tau=0.7) > 0.0


def test_rl_replay_buffers_and_composable_grpo_step_runner() -> None:
    # Uniform & Prioritized Experience Replay (native Rust)
    urb = rl.UniformReplayBuffer(capacity=8, seed=7)
    per = rl.PrioritizedReplayBuffer(capacity=8, alpha=0.6, beta=0.4, seed=7)
    for i in range(6):
        urb.push([float(i)], [0.1 * i], reward=1.0, next_obs=[float(i + 1)])
        per.push([float(i)], [0.1 * i], reward=1.0, next_obs=[float(i + 1)])
    assert len(urb) == 6 and len(per) == 6
    b_u = urb.sample(4)
    assert len(b_u["obs"]) == 4 and len(b_u["weights"]) == 4
    b_p = per.sample(4)
    per.update_priorities(b_p["indices"], [0.5, 2.0, 0.1, 1.0])
    per.set_beta(0.8)
    assert len(per.sample(4)["rewards"]) == 4

    # Composable TRL-style GrpoStepRunner with open Python SPIs
    class DummyPolicy:
        def __init__(self) -> None:
            self.bias = 0.0
            self.gen = 1

        def compute_log_probs(self, samples: Sequence[Any]) -> list[list[float]]:
            return [[lp + self.bias for lp in s["old_log_probs"]] for s in samples]

        def apply_step(
            self,
            samples: Sequence[Any],
            grad_signals: Sequence[Sequence[float]],
            learning_rate: float,
        ) -> float:
            flat = [g for row in grad_signals for g in row]
            norm, clipped = framework.clip_grad_norm_l2(flat, max_norm=1.0)
            self.bias -= learning_rate * (sum(clipped) / max(len(clipped), 1))
            self.gen += 1
            return norm

        def weight_generation(self) -> int:
            return self.gen

    class DummyRollout:
        def generate(self, prompts: Sequence[Any], group_size: int) -> list[Any]:
            out = []
            for gid, _ in enumerate(prompts):
                for k in range(group_size):
                    out.append(
                        {
                            "group_id": gid,
                            "score_hint": float(k),
                            "old_log_probs": [-0.5 - 0.1 * k, -0.4],
                            "ref_log_probs": [-0.5, -0.5],
                        }
                    )
            return out

    class DummyReward:
        name = "exact_verifier"

        def score(self, samples: Sequence[Any]) -> list[float]:
            return [float(s["score_hint"]) for s in samples]

    policy = DummyPolicy()
    rollout = DummyRollout()
    reward_fn = DummyReward()
    assert isinstance(policy, runtime.PolicyBackend)
    assert isinstance(rollout, runtime.RolloutBackend)
    assert isinstance(reward_fn, rl.RewardFn)

    runner = rl.GrpoStepRunner(policy, rollout, reward_fn, group_size=4, learning_rate=0.05)
    summary = runner.step(["prompt_a", "prompt_b"])
    assert summary["num_samples"] == 8
    assert summary["weight_generation"] == 2
    assert math.isclose(summary["reward_mean"], 1.5, abs_tol=1e-5)
    assert summary["grad_norm"] > 0.0
