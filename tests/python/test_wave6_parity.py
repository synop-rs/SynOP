"""Wave 6 Rust->Python deep parity tests: full model runtime, serve engine & 6 pipelines, dist CP/EP/FSDP2, graph & nn."""

import json
import synop
from synop import (
    dtype,
    dist,
    graph,
    io as sio,
    autograd,
    nn,
    model,
    serve,
)


def _tiny_llama_arch():
    reg = model.ArchitectureRegistry.with_builtins()
    cfg = json.dumps(
        {
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
        }
    )
    return reg.build_from_json(cfg)


def test_wave6_batch6a_model_banks_runtime_modality_and_recipes():
    arch = _tiny_llama_arch()
    card = arch.card()
    assert card["vocab_size"] == 32 and card["parameter_count_total"] > 0

    wb = arch.create_weight_bank()
    assert wb.total_physical_bytes > 0 and wb.verify_complete() is True
    ab = arch.create_adapter_bank(wb, max_resident=8)
    assert ab.adapter_count == 0
    rt = arch.create_bound_runtime(ab)
    assert len(rt.model_id) > 0 and rt.adapter_count == 0

    # Multimodal state slots on ModelStateContainer (StateBank)
    sb = arch.state_container()
    assert sb.slot_count == 0 and sb.epoch == 0
    sb.insert_spiking("backbone", 1, synop.Tensor.from_list([0.1] * 8, [2, 4]))
    sb.insert_world_latent("backbone", 2, synop.Tensor.from_list([0.2] * 8, [2, 4]), world_step=3)
    sb.insert_control_window(
        "backbone",
        3,
        synop.Tensor.from_list([0.1] * 4, [1, 4]),
        synop.Tensor.from_list([0.0] * 4, [1, 4]),
        control_hz=50,
    )
    sb.insert_denoising_trajectory("backbone", 4, synop.Tensor.from_list([0.3] * 8, [2, 4]), total_steps=5)
    rem = sb.insert_discrete_diffusion("backbone", 5, [1, 2], gen_len=4, mask_token_id=0, total_steps=2)
    assert rem == 4
    sb.insert_calibration_stats("backbone", 6, synop.Tensor.from_list([1.0, 2.0], [2]))
    assert sb.slot_count == 6
    assert sb.advance_epoch(0) == 1

    # ModalityPayload + ModalityCodecRegistry + WeightSources + Json + 31 Recipes
    mp = model.ModalityPayload("vision", synop.Tensor.from_list([0.5] * 16, [1, 4, 4]))
    assert mp.validate() is True
    mreg = model.ModalityCodecRegistry()
    mreg.register_dense_f32_input(1, "vision", 16)
    assert mreg.has_input_codec("vision") is True

    st_bytes = sio.serialize_safetensors({"w": synop.Tensor.from_list([1.0, 2.0, 3.0, 4.0], [2, 2])})
    ws_info = model.inspect_weight_source_bytes(arch, "safetensors", st_bytes)
    assert ws_info["format_family"] == "safetensors"
    assert model.parse_json_kind('{"k": 1}') == "object"

    specs = model.list_builtin_recipe_specs()
    assert len(specs) == 31


def test_wave6_batch6b_serve_engine_pipelines_lora_hotswap_and_transport():
    arch = _tiny_llama_arch()
    wb1 = arch.create_weight_bank()
    wb2 = arch.create_weight_bank()
    ab = arch.create_adapter_bank(wb1, max_resident=8)
    rt = arch.create_bound_runtime(ab)
    sb = arch.state_container()

    # WeightHotSwapCoordinator: atomic push + rollback + commit
    tele = serve.LiveTelemetrySidecar(seed=7)
    swapper = serve.WeightHotSwapCoordinator(ab, tele)
    g0 = swapper.current_weight_gen
    rec = swapper.push_weight_cutover(wb2, expected_prev_gen=g0)
    assert rec["active_gen"] > g0
    rb = swapper.rollback_weight_cutover()
    assert rb["active_gen"] > rec["active_gen"]
    rec2 = swapper.push_weight_cutover(wb2, expected_prev_gen=rb["active_gen"])
    swapper.commit_weight_cutover(rec2["active_gen"])

    # MultiLoraBatchDispatcher + SpeculativeDecodeCoordinator + FrameTransport + RecSysHook
    lora_disp = serve.MultiLoraBatchDispatcher(ab, max_active_adapters_per_batch=8, telemetry=tele)
    assert lora_disp.adapter_count == 0

    qdesc = serve.KvBlockQuantDesc.dense_f32(page_size_tokens=4, num_kv_heads=2, head_dim=4, num_layers=1)
    pool = serve.PagedKvPool(qdesc, total_blocks=16)
    kvm = serve.KvCacheManager(pool, qdesc)
    rcache = serve.PrefixRadixCache(pool, qdesc, 16)
    sampler = serve.StatelessTokenSampler()
    gov = serve.AdmissionGovernanceController()

    spec = serve.SpeculativeDecodeCoordinator(rt, kvm, sampler, max_draft_tokens=4)
    assert spec.ready is True

    tx = serve.InMemoryFrameTransport()
    tx.inject_token_frame(req_id=1, token_id=7, seq_pos=0, logprob=-0.25, is_final=True)
    assert isinstance(tx.drain_outbound(), list)

    recsys = serve.OnlineSubgraphRecSysHook()
    assert recsys.is_cpu is True

    # PipelineRegistry with ALL 6 serving paradigms
    preg = serve.PipelineRegistry()
    preg.register_autoregressive("ar", rt, serve.SamplingParams.greedy(2), serve.StopCriteriaEvaluator(eos_token_ids=[2], max_new_tokens=2), seed=1)
    preg.register_encoder("enc", rt, pooling="mean", l2_normalize=True)
    preg.register_denoising_flow("flow", rt, [1, 4, 16], time_embed_dim=16, shift=1.0)
    preg.register_discrete_diffusion("dlm", rt, vocab_size=32, d_model=16, gen_len=4, tidar_block_len=2)
    preg.register_world_rollout("world", rt)
    preg.register_realtime_control("ctrl", rt, lower=[-1.0, -1.0], upper=[1.0, 1.0], default_hz=50.0)
    assert preg.route_count == 6 and preg.has_route("dlm") and preg.route_kind("enc") == "Encoder"

    # End-to-end ServingEngine instantiation + SLO snapshot + graceful drain
    eng = serve.ServingEngine("tiny-llama", rt, sb, kvm, rcache, sampler, tele, gov)
    assert eng.model_id == "tiny-llama" and eng.active_weight_generation >= 1
    assert "kv_total_pages" in eng.slo_snapshot()
    assert eng.graceful_drain(timeout_ms=50) is True


def test_wave6_batch6c_dist_graph_and_nn_remaining_engines():
    # Dist: DTensor, RingAttentionCp, UlyssesAllToAllCp, MagiSparseCpEngine, MoE/LatentMoE EP, FSDP2 FullyShardedModel
    mesh = dist.DeviceMesh.in_process([2], ["cp"])
    gt = synop.Tensor.from_list([float(i) for i in range(16)], [4, 4])
    dt = dist.distribute_tensor(mesh, gt, [dist.Placement.shard(0)])
    assert dt.global_shape == [4, 4] and len(dt.local_shards()) == 2 and dt.local_shards()[0].shape == [2, 4]

    q_chunk = synop.Tensor.from_list([0.1] * (1 * 2 * 2 * 4), [1, 2, 2, 4])
    ring_out = dist.RingAttentionCp(mesh, "cp", causal=True).forward([q_chunk, q_chunk], [q_chunk, q_chunk], [q_chunk, q_chunk])
    assert len(ring_out) == 2 and ring_out[0].shape == [1, 2, 2, 4]
    uly_out = dist.UlyssesAllToAllCp(mesh, "cp", causal=True).forward([q_chunk, q_chunk], [q_chunk, q_chunk], [q_chunk, q_chunk])
    assert len(uly_out) == 2 and uly_out[0].shape == [1, 2, 2, 4]

    m_eng = dist.MagiSparseCpEngine(mesh, cp_axis=0, d_r=4, block_tokens=4, top_k_blocks=2)
    assert m_eng.block_tokens == 4 and m_eng.top_k_blocks == 2

    ep_mesh = dist.DeviceMesh.in_process([2], ["ep"])
    e_ws = [[0.1] * (4 * 4) for _ in range(4)]
    ep_disp = dist.MoEAllToAllDispatcher.from_all_expert_weights(ep_mesh, "ep", e_ws, hidden_dim=4)
    tok_r = synop.Tensor.from_list([0.5] * (2 * 4), [2, 4])
    routes = [[[(0, 0.6), (2, 0.4)], [(1, 0.5), (3, 0.5)]] for _ in range(2)]
    ep_out = ep_disp.forward([tok_r, tok_r], routes)
    assert len(ep_out) == 2 and ep_out[0].shape == [2, 4]

    lat_disp = dist.LatentMoEAllToAllDispatcher(ep_mesh, "ep", 4, 2, [0.1] * 8, [0.1] * 8, [[0.1] * 4 for _ in range(4)])
    assert lat_disp.d_latent == 2

    fsdp_cfg = dist.FullyShardConfig(reshard_after_forward=True)
    fsdp = dist.FullyShardedModel(mesh, fsdp_cfg)
    fsdp.shard_mlp_unit("block0", hidden_dim=4, ffn_dim=8, w1_init=[0.1] * 32, w2_init=[0.1] * 32, cfg=fsdp_cfg)
    assert fsdp.num_units == 1

    # Graph: resolve_graph_dispatch
    mode_s, route_s = graph.resolve_graph_dispatch("cpu")
    assert "Cpu" in mode_s and "Host" in route_s

    # NN: VoxelRulebook + SubmanifoldSparseConv3d, MoeLayer, SharedExpertBranch, HeavyKvCompressor, RunningNormStats
    rb = nn.VoxelRulebook.build([[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], [3, 3, 3])
    assert rb.n_active == 3 and rb.total_rules >= 3
    sconv = nn.SubmanifoldSparseConv3d(4, 6, [3, 3, 3])
    assert sconv.forward(synop.Tensor.from_list([0.2] * (3 * 4), [3, 4]), rb).shape == [3, 6]

    tape = autograd.Tape()
    mx = tape.leaf(synop.Tensor.from_list([0.2] * (2 * 4), [2, 4]), requires_grad=True)
    mo_out, mo_probs, mo_leaves = nn.MoeLayer(4, 8, 2).forward_train(tape, mx)
    assert mo_out.shape == [2, 4] and mo_probs.shape == [2, 2] and len(mo_leaves) > 0

    sh = nn.SharedExpertBranch(2, 8, 16, with_sigmoid_gate=True)
    assert sh.forward(synop.Tensor.from_list([0.1] * (3 * 8), [3, 8])).shape == [3, 8]

    hc = nn.HeavyKvCompressor(2, residual_blend=0.5)
    assert hc.compress_keys(synop.Tensor.from_list([0.1] * (1 * 8 * 4), [1, 8, 4])).shape == [1, 4, 4]

    rns = nn.RunningNormStats(8)
    assert rns.running_mean.shape == [8] and rns.running_var.shape == [8]
