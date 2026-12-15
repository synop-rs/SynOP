"""Layer 4 (`synop.model`) + Layer 5 (`synop.serve`) E2E Python tests."""

from __future__ import annotations

import json
import math

import synop
from synop import model, serve


def test_model_31_builtin_recipes_and_live_build() -> None:
    reg = model.ArchitectureRegistry.with_builtins()
    assert reg.recipe_count == 31

    for mt in [
        "llama",
        "qwen3",
        "deepseek_v4",
        "raon",
        "llada",
        "tidar",
        "diffusion_gemma",
        "spikformer",
        "3dgs",
        "instant_ngp",
        "aelif_snn",
    ]:
        assert reg.supports_model_type(mt), f"missing recipe for {mt}"

    llama_cfg_json = json.dumps(
        {
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "vocab_size": 128,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
        }
    )
    cfg = model.HfConfig.from_json_str(llama_cfg_json)
    assert cfg.model_type == "llama"
    assert cfg.hidden_size == 32 and cfg.num_key_value_heads == 2

    built = reg.build_from_config(cfg, seed=7)
    assert built.family_name == "causal_gqa_decoder"
    assert built.subnet_count >= 2
    assert built.param_count > 0

    raon_json = json.dumps(
        {
            "model_type": "raon",
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
        }
    )
    raon_built = reg.build_from_json(raon_json, seed=9)
    assert raon_built.family_name == "krafton_raon_mhc"
    assert raon_built.param_count > 0


def test_model_tokenizer_modality_hash_and_safety_bounds() -> None:
    # Minimal WordPiece HF tokenizer.json
    wp_json = json.dumps(
        {
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "vocab": {
                    "[UNK]": 0,
                    "[CLS]": 1,
                    "[SEP]": 2,
                    "synop": 3,
                    "rust": 4,
                    "##lang": 5,
                },
            },
            "added_tokens": [
                {"id": 1, "content": "[CLS]", "special": True},
                {"id": 2, "content": "[SEP]", "special": True},
            ],
            "normalizer": {"lowercase": True},
        }
    )
    tok = model.Tokenizer.from_hf_tokenizer_json(wp_json)
    assert tok.vocab_size == 6
    ids = tok.encode("SynOP rustlang", add_special_tokens=False)
    assert ids == [3, 4, 5]
    assert tok.decode(ids, skip_special_tokens=True) == "synop rustlang"

    # GATE-07 FP32 coordinate enforcement & BLAKE2b-256 ModalityHash
    assert model.modality_requires_fp32_coords("point_cloud_voxel_3d") is True
    assert model.modality_requires_fp32_coords("action_chunk") is True
    assert model.modality_requires_fp32_coords("text_token") is False

    fmt = synop.StorageFormat.dense(synop.float32)
    h1 = model.modality_hash("vision", 1, [1, 3, 4, 4], fmt, b"frame_a")
    h2 = model.modality_hash("vision", 1, [1, 3, 4, 4], fmt, b"frame_b")
    assert len(h1) == 32 and h1 != h2

    # Robotics ActionSafetyBounds clamping & delta limit
    bounds = model.ActionSafetyBounds(lower=[-1.0, -2.0], upper=[1.0, 2.0], max_abs_delta=0.5)
    chunk = synop.Tensor.from_list([0.0, 0.0, 5.0, -5.0], [2, 2])
    safe = bounds.clamp_action_chunk(chunk)
    vals = safe.tolist()
    assert math.isclose(vals[2], 0.5, abs_tol=1e-5)
    assert math.isclose(vals[3], -0.5, abs_tol=1e-5)

    # Layer 0 -> Layer 4 PrecisionScope
    scope = model.precision_scope_from_dtype(synop.bfloat16)
    assert scope["forward_dtype"] == "bfloat16"
    assert scope["accum_dtype"] == "float32"


def test_serve_stateless_philox_sampler_and_stop_criteria() -> None:
    sampler = serve.StatelessTokenSampler(seed=1234)
    logits = [0.1, 3.5, 1.2, -0.5]

    greedy = serve.SamplingParams.greedy(max_new_tokens=8)
    out = sampler.sample_step(logits, greedy, seq_id=1, step_index=0, eos_token_ids=[3])
    assert out["token_id"] == 1
    assert out["stop_reason"] == "not_stopped"

    # Batch-invariant Philox stochastic determinism
    stoch = serve.SamplingParams.stochastic(seed=77, temperature=0.8, top_k=3, top_p=0.95, max_new_tokens=8)
    r1 = sampler.sample_step(logits, stoch, seq_id=9, step_index=4)
    r2 = sampler.sample_step(logits, stoch, seq_id=9, step_index=4)
    assert r1["token_id"] == r2["token_id"]
    assert math.isclose(r1["logprob"], r2["logprob"], abs_tol=1e-6)

    stop = serve.StopCriteriaEvaluator(eos_token_ids=[2], max_new_tokens=5, stop_sequences=[[10, 11]])
    assert stop.evaluate([], 2, 1) == "eos_token"
    assert stop.evaluate([10], 11, 2) == "stop_sequence_matched"
    assert stop.evaluate([1, 2, 3, 4], 5, 5) == "max_new_tokens_reached"


def test_serve_prefix_radix_cache_4tuple_isolation_and_hdr_telemetry() -> None:
    qdesc = serve.KvBlockQuantDesc.dense_f32(page_size_tokens=4, num_kv_heads=2, head_dim=16, num_layers=2)
    assert qdesc.block_bytes == 2 * 4 * 2 * 16 * 4
    pool = serve.PagedKvPool(qdesc, total_blocks=16)
    assert pool.free_blocks == 16

    cache = serve.PrefixRadixCache(pool, qdesc, max_cached_pages=16)
    prompt = [10, 20, 30, 40, 50, 60, 70, 80]
    fmt = synop.StorageFormat.dense(synop.float32)
    mm_a = model.modality_hash("vision", 1, [1, 3, 2, 2], fmt, b"img_a")
    mm_b = model.modality_hash("vision", 1, [1, 3, 2, 2], fmt, b"img_b")

    cache.insert_prompt_pages(prompt, adapter_slot_id=1, mm_hash=mm_a)

    # Exact 4-tuple hit
    hit = cache.match_prefix(prompt, adapter_slot_id=1, mm_hash=mm_a)
    assert hit["matched_pages"] == 2
    assert hit["matched_tokens"] == 8

    # Cross-LoRA isolation: different adapter_slot_id MUST miss!
    miss_lora = cache.match_prefix(prompt, adapter_slot_id=2, mm_hash=mm_a)
    assert miss_lora["matched_pages"] == 0

    # Cross-multimodal isolation: different mm_hash MUST miss!
    miss_mm = cache.match_prefix(prompt, adapter_slot_id=1, mm_hash=mm_b)
    assert miss_mm["matched_pages"] == 0

    metrics = cache.metrics()
    assert metrics["lookup_total"] == 3
    assert metrics["hit_tokens_total"] == 8

    # Lock-free HDR latency histogram & TokenBudgetPlanner
    hdr = serve.LockFreeHdrHistogram()
    for lat in [100, 200, 300, 400, 5000]:
        hdr.record_us(lat)
    assert hdr.count == 5
    assert hdr.min_max_us() == (100, 5000)
    assert hdr.percentile_us(0.99) >= 4000

    planner = serve.TokenBudgetPlanner.default_planner()
    assert planner.step_token_budget == 2048
    assert planner.kv_page_size == 16
