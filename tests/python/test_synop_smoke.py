"""End-to-end Python smoke tests for the native PyO3 `synop` extension."""

from __future__ import annotations

import math

import pytest

import synop
from synop import Device, Tensor, alignment, distill, opschema, rl, special


def test_core_metadata_and_opschema_sync() -> None:
    assert synop.version() == synop.__version__ == "0.0.1"
    assert synop.core_op_count() == opschema.CORE_OP_COUNT == 63
    assert synop.abi_version() == opschema.SCHEMA_ABI_VERSION
    assert "cpu" in synop.target_backends()
    assert "cuda" in synop.target_backends()
    assert str(Device.cpu()) == "cpu"
    assert str(Device.cuda(0)) == "cuda:0"
    assert Device.tpu(1).kind == "tpu"


def test_native_rust_tensor_ops_cpu() -> None:
    a = Tensor.from_list([1.0, 2.0, 3.0, 4.0], [2, 2])
    b = Tensor.from_list([5.0, 6.0, 7.0, 8.0], [2, 2])
    c = a + b
    assert c.shape == [2, 2]
    assert c.numel == 4
    assert c.tolist() == pytest.approx([6.0, 8.0, 10.0, 12.0])

    # [[1, 2], [3, 4]] @ [[5, 6], [7, 8]] = [[19, 22], [43, 50]]
    mm = a @ b
    assert mm.shape == [2, 2]
    assert mm.tolist() == pytest.approx([19.0, 22.0, 43.0, 50.0])

    probs = Tensor.from_list([0.0, 0.0], [1, 2]).softmax().tolist()
    assert probs == pytest.approx([0.5, 0.5])

    # Exhaustive ScalarDType tolist() (including BF16 cast)
    bf16_t = synop.compute.cast_f32_to_bf16(a)
    assert bf16_t.tolist() == pytest.approx([1.0, 2.0, 3.0, 4.0], rel=1e-2)


def test_universal_rl_and_distillation_kernels_from_python() -> None:
    # 1. GRPO / Dr.GRPO / RLOO / GAE
    adv = rl.grpo_advantages([1, 1, 2, 2], [1.0, 0.0, 0.2, 0.8])
    assert adv[0] > 0.0 and adv[1] < 0.0 and adv[3] > 0.0
    adv_dr = rl.grpo_advantages([1, 1], [1.0, 0.0], scale_by_std=False)
    assert adv_dr == pytest.approx([0.5, -0.5])
    adv_rloo = rl.rloo_advantages([1, 1, 1, 1], [1.0, 0.0, 0.0, 0.0])
    assert adv_rloo[0] == pytest.approx(1.0)
    gae_adv, gae_ret = rl.gae_advantages([1.0, 0.0, 2.0], [0.5, 0.4, 0.3], [False, False, True])
    assert len(gae_adv) == 3 and len(gae_ret) == 3

    # 2. PPO-clip (`synop.rl`) & DPO / SimPO (`synop.alignment`)
    ppo = rl.ppo_clip_loss([-1.0, -1.2], [-1.0, -1.1], [1.0, -1.0], ref_log_probs=[-1.0, -1.0], kl_coef=0.05)
    assert math.isfinite(ppo["total_loss"]) and len(ppo["log_prob_grads"]) == 2
    dpo = alignment.dpo_loss([-0.4, -0.5], [-1.5, -1.2], [-0.8, -0.8], [-0.9, -0.9], beta=0.2, kind="simpo")
    assert math.isfinite(dpo["loss"]) and dpo["accuracy"] == 1.0

    # 3. OPD / DMD2 / sCM (`synop.distill`)
    opd = distill.opd_divergence_loss([-1.5, -1.5], [-0.5, -0.6], kind="reverse_kl")
    assert opd["loss"] > 0.0 and len(opd["student_log_prob_grads"]) == 2
    dmd_loss, dmd_grads = distill.dmd_score_matching_grad([-1.0, -1.0], [1.0, 1.0], [-1.0, -1.0])
    assert dmd_loss > 0.0 and dmd_grads[0] < 0.0
    scm_loss, scm_grads = distill.scm_consistency_loss([0.0, 0.0], [1.0, 1.0])
    assert scm_loss > 0.0 and scm_grads[0] < 0.0

    # 4. Video temporal consistency (`synop.distill`) + Audio LM multi-codebook RVQ GRPO + Dreamer lambda-returns
    flicker_smooth = distill.video_temporal_consistency_loss([[0.5, 0.5], [0.51, 0.51], [0.52, 0.52]])
    flicker_bad = distill.video_temporal_consistency_loss([[0.0, 0.0], [2.0, -2.0], [-2.0, 2.0]])
    assert flicker_bad > flicker_smooth

    aud = rl.rvq_multi_codebook_grpo_loss(
        new_text_lp=[-1.0, -1.1],
        old_text_lp=[-1.0, -1.1],
        new_cb_lps=[[-1.2, -1.2], [-1.3, -1.3]],
        old_cb_lps=[[-1.2, -1.2], [-1.3, -1.3]],
        text_weight=1.0,
        codebook_weights=[1.0, 0.5],
        advantage=1.0,
    )
    assert math.isfinite(aud["total_loss"]) and len(aud["log_prob_grads"]) == 6

    lam_rets = rl.dreamer_lambda_returns([1.0, 1.0, 1.0], [0.5, 0.5, 0.5], [0.99, 0.99, 0.0])
    assert len(lam_rets) == 3 and lam_rets[0] > lam_rets[2]
    assert special.symexp(special.symlog(-7.25)) == pytest.approx(-7.25, rel=1e-5)
