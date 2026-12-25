"""Wave 3 Rust->Python parity tests: Layer 4 (model), Layer 5 (serve), Layer 6 (framework, rl)."""

import json
import synop
from synop import alignment, distill, framework, model, rl, serve


def test_wave3_model_executor_precision_state_and_adapters():
    reg = model.ArchitectureRegistry.with_builtins()
    cfg_json = json.dumps(
        {
            "model_type": "llama",
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
        }
    )
    built = reg.build_from_json(cfg_json, seed=42)
    assert len(built.param_paths()) > 0

    # Live forward pass through ModelExecutor::forward_dag_ports_for_adapter
    hidden = synop.Tensor.from_list([0.05 * ((i % 9) - 4) for i in range(4 * 16)], [1, 4, 16])
    out = built.forward(hidden, entry_role="backbone")
    assert out.shape == [1, 4, 32]

    # 14 QuantRecipePresets + PrecisionMapManager
    presets = model.all_quant_recipe_presets()
    assert len(presets) == 14
    pm = built.precision_manager("fp8_blockwise_1x128")
    assert pm.guard_epoch >= 1
    entry = pm.resolve_path(0)
    assert "forward_dtype" in entry and "accum_dtype" in entry

    # CoW ModelStateContainer fork
    st = built.state_container()
    forked = st.fork_branch(deep=False)
    assert forked is not None

    # AdapterLayerWeights (LoRA + Steering) non-mutating apply (INV-5)
    base_w = synop.Tensor.from_list([1.0, 0.0, 0.0, 1.0], [2, 2])
    lora_a = synop.Tensor.from_list([1.0, 0.5], [1, 2])
    lora_b = synop.Tensor.from_list([0.2, -0.2], [2, 1])
    lora = model.AdapterLayerWeights.lora(0, lora_a, lora_b, rank=1, alpha=2.0)
    adapted = lora.apply(base_w)
    assert adapted.shape == [2, 2] and adapted.tolist() != base_w.tolist()

    steer = model.AdapterLayerWeights.steering(0, synop.Tensor.from_list([0.5, 0.5, 0.5, 0.5], [2, 2]), alpha=1.0)
    steered = steer.apply(base_w)
    assert abs(steered.tolist()[0] - 1.5) < 1e-5


def test_wave3_serve_processors_detokenizer_governance_and_offload_kv():
    # Logit processors & no-repeat n-gram
    chain = serve.LogitProcessorChain()
    chain.add_no_repeat_ngram(2)
    chain.add_typical_warper(0.9)
    chain.add_eta_warper(1e-3)
    chain.add_epsilon_warper(1e-3)

    masked = serve.apply_no_repeat_ngram([1.0, 2.0, 3.0, 4.0], [1, 2, 1], ngram_size=2)
    assert masked[2] == float("-inf") and masked[3] == 4.0

    # Pure-Rust streaming UTF-8 ByteVocabDetokenizer (multi-byte emoji split across tokens)
    detok = serve.ByteVocabDetokenizer([list(b"hi "), [0xF0, 0x9F], [0x98, 0x80]])
    assert detok.push_token(0) == "hi "
    assert detok.push_token(1) == ""
    assert detok.push_token(2) == "😀"
    assert detok.flush() == ""

    # Multi-tenant WFQ AdmissionGovernanceController
    gov = serve.AdmissionGovernanceController(max_concurrent=4, max_queued=16, max_kv_util_reject=0.9)
    gov.set_tenant_policy(tenant_id=7, max_in_flight_reqs=2, fair_share_weight=200, priority_tier=2)
    cap = gov.check_and_reserve(tenant_id=7, est_kv_pages=4, cur_kv_util=0.2, cur_queued=0)
    assert cap == 2
    assert gov.fairness_priority_score(7, 500) > 0
    gov.release(tenant_id=7, rel_kv_pages=4, gen_tokens=16)

    # OffloadedSparseKvPrefetcher (Host FP8 -> HBM 2-layer lookahead prefetch)
    pf = serve.OffloadedSparseKvPrefetcher(block_tokens=4, head_dim=8, hbm_cache_capacity_pages=8)
    nbytes = pf.offload_block(layer_idx=2, block_id=0, values=[0.1 * i for i in range(4 * 8)])
    assert nbytes > 0
    transferred = pf.schedule_lookahead_prefetch(target_layer=2, block_ids=[0])
    assert transferred == 1
    st = pf.stats()
    assert st["stored_host_pages"] == 1 and st["hbm_cache_misses"] == 1
    # Second prefetch is an HBM cache hit!
    assert pf.schedule_lookahead_prefetch(target_layer=2, block_ids=[0]) == 0
    assert pf.stats()["hbm_cache_hits"] == 1


def test_wave3_framework_history_and_rl_complete_suite():
    # HistoryCallback
    cb = framework.HistoryCallback()
    cb.record_step(1, 0.75, {"reward": 1.2})
    cb.record_step(2, 0.50, {"reward": 1.8})
    hist = cb.step_history()
    assert len(hist) == 2 and hist[1][0] == 2 and abs(hist[1][1]["loss"] - 0.50) < 1e-6

    # All 10 newly bound RL/distillation/world-model functions
    mc = rl.monte_carlo_returns([1.0, 1.0, 1.0], [False, False, True], gamma=0.5)
    assert abs(mc[0] - 1.75) < 1e-5
    td = rl.n_step_td_targets([1.0, 2.0], [False, False], [10.0, 20.0], gamma=0.5, n_step=2)
    assert len(td) == 2
    assert rl.kl_divergence(-1.0, -1.5, "k3") >= 0.0

    ddpo = rl.ddpo_flow_grpo_loss([-1.0, -1.1], [-1.05, -1.08], advantage=0.8, ref_step_log_probs=[-1.0, -1.0])
    assert "total_loss" in ddpo and len(ddpo["log_prob_grads"]) == 2

    aloss, agrad = rl.sac_alpha_loss(0.0, [-1.0, -2.0], target_entropy=-1.0)
    assert isinstance(aloss, float) and isinstance(agrad, float)

    assert distill.dmd2_gan_critic_loss([2.0, 1.5], [-1.5, -2.0]) > 0.0
    assert distill.dmd2_gan_generator_loss([1.0, 0.5]) > 0.0
    reg_l, reg_g = distill.dmd_regression_anchor_loss([1.0, 2.0], [0.5, 2.5], weight=1.0)
    assert reg_l > 0.0 and len(reg_g) == 2
    assert distill.audio_text_alignment_loss([(0, 2, 0, 10)], 1.0, 10.0) == 0.0
    assert rl.world_dynamics_kl_loss([-0.2, -1.6], [-0.5, -0.9], free_bits=0.0) >= 0.0

    # Composable OpdStepRunner (`synop.distill`) & DpoStepRunner (`synop.alignment`)
    class DummyPolicy:
        def __init__(self):
            self.gen = 0
        def compute_log_probs(self, samples):
            return [[-0.5, -0.4] for _ in samples]
        def apply_step(self, samples, grad_signals, lr):
            self.gen += 1
            return 0.1
        def weight_generation(self):
            return self.gen

    class DummyTeacher:
        def teacher_log_probs(self, samples):
            return [[-0.4, -0.3] for _ in samples]

    class DummyRollout:
        def generate(self, prompts, group_size):
            return [{"prompt": p} for p in prompts for _ in range(group_size)]

    opd_res = distill.OpdStepRunner(DummyPolicy(), DummyTeacher(), DummyRollout()).step(["hello"])
    assert opd_res["num_samples"] == 2 and opd_res["weight_generation"] == 1

    dpo_res = alignment.DpoStepRunner(DummyPolicy()).step(
        [{"chosen": "a", "rejected": "b", "ref_chosen_logp": -1.0, "ref_rejected_logp": -1.2}]
    )
    assert "loss" in dpo_res and dpo_res["weight_generation"] == 1
