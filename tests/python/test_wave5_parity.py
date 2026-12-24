"""Wave 5 Rust->Python parity tests across all 17 workspace crates (Batches 5A, 5B, 5C)."""

import tempfile
import pathlib
import synop
from synop import (
    dtype,
    opschema,
    compute,
    dist,
    graph,
    io as sio,
    analysis,
    optim,
    nn,
    inspect as sinspect,
    model,
    serve,
    framework,
)


def test_wave5_batch5a_io_autograd_nn_inspect():
    # IO: MmapFile zero-copy read
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(b"synop-mmap-payload-12345")
        tmp_path = tf.name
    try:
        mm = sio.MmapFile.open(tmp_path)
        assert len(mm) == 24 and not mm.is_empty
        assert mm.read_bytes(6, 4) == b"mmap"
    finally:
        pathlib.Path(tmp_path).unlink(missing_ok=True)

    # Autograd 100% pub use parity: ParamGroup, OptimizerStateDict, ForwardDualGuard, hvp
    pg = optim.ParamGroup([0, 1], lr=1e-3, weight_decay=0.01)
    assert pg.param_indices == [0, 1] and abs(pg.lr - 1e-3) < 1e-7
    sd = optim.OptimizerStateDict("AdamW", step_count=5)
    assert sd.optimizer_type == "AdamW" and sd.step_count == 5 and sd.to_dict()["step_count"] == 5
    assert analysis.ForwardDualGuard.max_nesting_depth() == 32
    assert analysis.ForwardDualGuard.verify_nested_enter(3) == 3

    # Exact HVP: f(x) = 0.5 * sum(3*x^2) => grad(x) = 3*x => H(x) @ v = 3*v
    pt = synop.Tensor.from_list([2.0, -1.0], [2])
    vec = synop.Tensor.from_list([1.0, 4.0], [2])
    hv = analysis.hvp(lambda d: d.scale(3.0), pt, vec)
    assert abs(hv.tolist()[0] - 3.0) < 1e-4 and abs(hv.tolist()[1] - 12.0) < 1e-4

    # NN: GruCell, LstmCell, LoopedTransformerBlock, QuantizedLinearQ4_0, SwiGluExpert, LatentBottleneckProjector,
    # AuxLossFreeBiasState, Compressors, StandardResidual, TensorDataset, DataLoader, join_param_path
    assert nn.join_param_path("layers.0", "weight") == "layers.0.weight"
    tape = analysis.Tape()
    x0 = tape.leaf(synop.Tensor.from_list([0.2] * 8, [2, 4]), requires_grad=True)
    h0 = tape.leaf(synop.Tensor.from_list([0.0] * 12, [2, 6]), requires_grad=False)
    c0 = tape.leaf(synop.Tensor.from_list([0.0] * 12, [2, 6]), requires_grad=False)
    gru = nn.GruCell(4, 6)
    gh, g_leaves = gru.unroll_train(tape, [x0, x0], h0)
    assert gh.shape == [2, 6] and len(g_leaves) == 12
    lstm = nn.LstmCell(4, 6)
    lh, lc, l_leaves = lstm.unroll_train(tape, [x0], h0, c0)
    assert lh.shape == [2, 6] and lc.shape == [2, 6] and len(l_leaves) == 16

    lt = nn.LoopedTransformerBlock(d_model=8, d_ff=16, num_heads=2, max_loops=3)
    lt_out, loops = lt.forward(synop.Tensor.from_list([0.1] * (1 * 4 * 8), [1, 4, 8]))
    assert lt_out.shape == [1, 4, 8] and loops == 3

    q4 = nn.QuantizedLinearQ4_0.from_f32_weights([0.1] * (4 * 32), out_features=4, in_features=32)
    assert q4.forward(synop.Tensor.from_list([0.5] * (2 * 32), [2, 32])).shape == [2, 4]

    exp = nn.SwiGluExpert(8, 16)
    assert exp.forward(synop.Tensor.from_list([0.1] * (3 * 8), [3, 8])).shape == [3, 8]
    proj = nn.LatentBottleneckProjector(8, 4)
    assert proj.compression_ratio > 1.5
    z = proj.compress(synop.Tensor.from_list([0.1] * (3 * 8), [3, 8]))
    assert z.shape == [3, 4] and proj.expand(z).shape == [3, 8]

    bias_st = nn.AuxLossFreeBiasState(4, update_rate_gamma=0.01)
    bias_st.update_from_loads([10, 0, 2, 4])
    assert len(bias_st.biases) == 4 and bias_st.biases[1] > bias_st.biases[0]

    keys = synop.Tensor.from_list([0.1 * (i % 7) for i in range(1 * 8 * 4)], [1, 8, 4])
    assert nn.AvgPoolCompressor(2).compress_keys(keys).shape == [1, 4, 4]
    assert nn.SoftmaxPoolCompressor(2, 4).compress_keys(keys).shape == [1, 4, 4]
    assert nn.FpsL2KMeansCompressor(4, 2, iters=2).compress_keys(keys).shape == [1, 4, 4]

    sr = nn.StandardResidual()
    h3 = synop.Tensor.from_list([1.0] * 16, [1, 2, 8])
    assert sr.apply_step(h3, h3).tolist()[0] == 2.0

    ds = nn.TensorDataset([float(i) for i in range(16)], [float(i) for i in range(8)], feat_dim=2, tgt_dim=1)
    assert len(ds) == 8
    dl = nn.DataLoader(ds, batch_size=3, sampler="random", seed=7, drop_last=False)
    batches = dl.collect_epoch(epoch=0)
    assert len(batches) == 3 and sum(b["batch_size"] for b in batches) == 8

    # Inspect: PluginRegistry, GradTap, compute_channel_equalization, recommend_precision_map
    preg = sinspect.PluginRegistry()
    assert preg.summaries() == []
    gt = sinspect.GradTap(grad_path_id=3, stage="post_sync")
    assert gt.grad_path_id == 3 and gt.stage == "post_sync"

    aprobe = sinspect.ActivationDistributionProbe(outlier_sigma=3.0, migration_alpha=0.5)
    aprobe.observe_activation(1, synop.Tensor.from_list([1.0, 4.0, 2.0, 8.0], [2, 2]))
    eq = sinspect.compute_channel_equalization(aprobe, 1, synop.Tensor.from_list([0.5, 1.0, 0.5, 2.0], [2, 2]))
    assert eq["path_id"] == 1 and len(eq["channel_scales"]) == 2

    qfor = sinspect.QuantSensitivityForensics([dtype.QuantScheme.from_name("gguf_q8_0")], dtype.f16, min_safe_sqnr_db=10.0)
    qfor.observe(7, synop.Tensor.from_list([0.05 * i for i in range(64)], [64]))
    rec = sinspect.recommend_precision_map(qfor, min_safe_sqnr_db=10.0, report_epoch=2)
    assert rec["report_epoch"] == 2 and len(rec["recommendations"]) == 1


def test_wave5_batch5b_dtype_opschema_compute_dist_graph():
    # Foundation dtype: QuantBlockSpec, BlockAlignmentGuard, read/write c128, custom_quant_exists
    q4_scheme = dtype.QuantScheme.from_name("gguf_q4_0")
    spec = dtype.get_quant_block_spec(q4_scheme)
    assert spec["block_elements"] == 32 and spec["data_block_bytes"] == 18
    assert dtype.validate_quant_inner_dim(q4_scheme, 64) is True
    c_bytes = dtype.write_dense_elem_c128(dtype.c64, 1.5, -2.5)
    re_v, im_v = dtype.read_dense_elem_c128(c_bytes, dtype.c64, 0)
    assert abs(re_v - 1.5) < 1e-5 and abs(im_v + 2.5) < 1e-5
    assert dtype.custom_quant_exists(65530) is False

    # OpSchema: live infer_core_op_meta for MATMUL
    outs = opschema.infer_core_op_meta(int(opschema.OpCode.MATMUL), [[2, 4], [4, 3]], [dtype.f32, dtype.f32])
    assert len(outs) == 1 and outs[0]["dims"] == [2, 3]

    # Compute: 18 new native ops
    x = synop.Tensor.from_list([1.0, 5.0, 3.0, 2.0, 8.0, 4.0], [2, 3])
    g_idx = synop.Tensor.from_u32_list([2, 0, 1, 2], [2, 2])
    assert compute.gather_dim(x, 1, g_idx).shape == [2, 2]
    sc = compute.scatter_add_dim([2, 3], 1, g_idx, synop.Tensor.from_list([1.0, 2.0, 3.0, 4.0], [2, 2]))
    assert sc.shape == [2, 3]
    mv, mi = compute.max_min_dim(x, 1, is_max=True, keepdim=False)
    assert mv.tolist() == [5.0, 8.0] and mi.shape == [2]

    t4 = synop.Tensor.from_list([0.1] * (1 * 2 * 3 * 4), [1, 2, 3, 4])
    assert compute.transpose_12(t4).shape == [1, 3, 2, 4]
    assert compute.partial_rope_fwd(t4, d_r=2).shape == [1, 2, 3, 4]

    cache = synop.Tensor.from_list([0.0] * (1 * 2 * 6 * 4), [1, 2, 6, 4])
    new_kv = synop.Tensor.from_list([1.0] * (1 * 2 * 2 * 4), [1, 2, 2, 4])
    compute.kv_cache_update(cache, new_kv, pos_offset=0)
    assert compute.kv_cache_slice(cache, valid_len=2).shape == [1, 2, 2, 4]

    bf = compute.cast_f32_to_bf16(x)
    back = compute.cast_bf16_to_f32(bf)
    assert abs(back.tolist()[0] - 1.0) < 1e-2
    assert compute.matmul_ex(x, x, transpose_a=False, transpose_b=True).shape == [2, 2]
    assert abs(compute.l2_norm_sq_f32(synop.Tensor.from_list([3.0, 4.0], [2])) - 25.0) < 1e-4
    assert compute.grouped_dropout(synop.Tensor.from_list([1.0] * 16, [2, 8]), group_size=2, p=0.25).shape == [2, 8]

    scores, path = compute.log_semiring_dp_scan(
        emissions=[0.0, -1.0, -1.0, 0.0],
        transitions=[0.0, -2.0, -2.0, 0.0],
        init_scores=[0.0, -1.0],
        t_len=2,
        num_states=2,
        mode="maxplus",
    )
    assert len(scores) == 4 and len(path) == 4

    k_idx = synop.Tensor.from_list([0.1] * (1 * 8 * 4), [1, 8, 4])
    pq = synop.Tensor.from_list([0.2] * 4, [4])
    assert compute.msa2_softmax_pool_keys_fwd(k_idx, pq, win_c=2).shape == [1, 4, 4]
    assert compute.rand_uniform_philox([4], low=0.0, high=1.0, seed=11).shape == [4]
    assert compute.randn_philox([4], mean=0.0, std=1.0, seed=11).shape == [4]
    assert compute.sample_categorical_probs_f64([0.1, 0.8, 0.1], seed=11) in (0, 1, 2)
    tok, gscore = compute.sample_gumbel_max_logits([0.1, 2.0, -0.5], temperature=1.0, seed=11)
    assert tok in (0, 1, 2) and isinstance(gscore, float)

    # Dist: ColwiseParallelLinear, RowwiseParallelLinear, TensorParallelMlp, DdpGroup, HierarchicalKvExchange
    mesh = dist.DeviceMesh.in_process([2], ["tp"])
    w1 = [0.1] * (8 * 4)
    w2 = [0.1] * (4 * 8)
    x_r = synop.Tensor.from_list([0.5] * (2 * 4), [2, 4])
    col = dist.ColwiseParallelLinear.from_full_weight(mesh, "tp", w1, out_features=8, in_features=4)
    col_out = col.forward([x_r, x_r])
    assert len(col_out) == 2 and col_out[0].shape == [2, 4]
    row = dist.RowwiseParallelLinear.from_full_weight(mesh, "tp", w2, out_features=4, in_features=8)
    row_out = row.forward(col_out)
    assert len(row_out) == 2 and row_out[0].shape == [2, 4]
    tp_mlp = dist.TensorParallelMlp.from_full_weights(mesh, "tp", w1, w2, hidden_dim=4, ffn_dim=8)
    mlp_out = tp_mlp.forward([x_r, x_r])
    assert len(mlp_out) == 2 and mlp_out[0].shape == [2, 4]

    ddp = dist.DdpGroup(2)
    g0 = synop.Tensor.from_list([1.0, 3.0], [2])
    g1 = synop.Tensor.from_list([5.0, 7.0], [2])
    synced = ddp.sync_gradients([g0, g1])
    assert abs(synced[0].tolist()[0] - 3.0) < 1e-5 and abs(synced[1].tolist()[1] - 5.0) < 1e-5

    plan = dist.plan_magisparse_cp([16, 16], chunk_size=4, cp_size=4)
    hstats = dist.analyze_hierarchical_kv_exchange(plan, mode="two_stage", ranks_per_node=2)
    assert "inter_node_reduction_ratio" in hstats

    # Graph: GraphTracer, PointsToAliasDb, SymbolicGuardCache, AOT container, backward graph builders
    tr = graph.GraphTracer()
    ti = tr.input([2, 4], dtype.f32)
    to = tr.silu(tr.relu(ti))
    traced_g = tr.finish([to])
    mp = traced_g.plan_memory()
    adb = graph.PointsToAliasDb.analyze(traced_g, mp)
    assert adb.verify_hazard_free() is True
    sgc = graph.SymbolicGuardCache()
    assert sgc.is_empty() and sgc.hits == 0
    aot_bytes = graph.save_aot_container(traced_g)
    reloaded = graph.load_aot_container(aot_bytes)
    assert reloaded.num_nodes == traced_g.num_nodes

    gb = graph.GraphBuilder()
    vp = gb.input([2, 4], dtype.f32)
    vt = gb.input([2, 4], dtype.f32)
    vr = gb.activation(vp, "relu")
    gb.set_outputs([vr])
    fg = gb.build()
    bwd_g = graph.build_mse_backward_graph(fg, vr, vt, enable_checkpointing=False)
    assert bwd_g.num_nodes >= fg.num_nodes


def test_wave5_batch5c_model_serve_framework():
    # Model: ByteLevelBpeTokenizer, WordPieceTokenizer, UnigramTokenizer, WeightKeyMapper, ShardedWeightManifest, QatStePolicy
    assert len(model.gpt2_byte_to_unicode()) == 256
    bpe = model.ByteLevelBpeTokenizer({"a": 0, "b": 1, "ab": 2}, merges=[("a", "b")])
    assert bpe.vocab_size == 3 and bpe.encode("ab") == [2] and bpe.decode([2]) == "ab"
    wp = model.WordPieceTokenizer({"[UNK]": 0, "play": 1, "##ing": 2})
    assert wp.vocab_size == 3 and wp.encode("playing") == [1, 2]
    ug = model.UnigramTokenizer([("<unk>", -10.0), ("\u2581hello", -1.0), ("world", -2.0)])
    assert ug.vocab_size == 3 and len(ug.encode("hello")) >= 1

    mapper = model.WeightKeyMapper()
    mapper.add_exact("model.embed_tokens.weight", "backbone.embed.weight")
    mapper.add_prefix("model.layers.", "backbone.blocks.")
    assert mapper.rule_count == 2
    assert mapper.map_hf_to_synop("model.layers.0.attn.weight") == "backbone.blocks.0.attn.weight"
    assert mapper.map_synop_to_hf("backbone.embed.weight") == "model.embed_tokens.weight"

    man = model.ShardedWeightManifest("safetensors", ["model-00001.safetensors"], [1024], [bytes(32)])
    assert man.shard_count == 1 and man.manifest_fingerprint != 0
    qat = model.QatStePolicy(dual_axis=True, stochastic_bwd_rounding=True)
    assert qat.is_dual_axis is True and qat.stochastic_bwd_rounding is True

    # Serve: DecodeGraphBucketRunner, PagedStatePool, OnlineSequenceStateTable, PreemptionCoordinator,
    # LiveTelemetrySidecar, DisaggConfig, InProcessKvTransferBackend, monotonic_now_ns
    assert serve.monotonic_now_ns() > 0
    buckets = serve.DecodeGraphBucketRunner([1, 2, 4, 8])
    assert buckets.select_bucket(3) == 4
    buckets.mark_captured(4)
    assert any(s["bucket_size"] == 4 and s["captured"] for s in buckets.snapshot_stats())

    spool = serve.PagedStatePool(max_slots=8)
    assert spool.available_slots == 8
    st_t = synop.Tensor.from_list([0.1] * 8, [2, 4])
    slot_handle = spool.allocate_ssm_slot(1, st_t, seq_pos=4)
    assert spool.available_slots == 7
    snap_id = spool.create_cow_snapshot(slot_handle)
    assert snap_id > 0
    spool.free_slot(slot_handle)
    assert spool.available_slots == 8

    ost = serve.OnlineSequenceStateTable(spool)
    ost.register_sequence(req_id=10, seq_id=20, state=st_t, seq_pos=2)
    ost.remove_sequence(seq_id=20)

    pcoord = serve.PreemptionCoordinator(policy="adaptive", swap_recompute_token_threshold=128, watermark_pages=2)
    actions, reclaimed = pcoord.plan_preemptions([(1, 1, 100, 64, 4, False), (2, 2, 200, 256, 4, False)], deficit_pages=4, host_swap_pages_avail=8)
    assert len(actions) == 1 and reclaimed >= 4

    tele = serve.LiveTelemetrySidecar(seed=7)
    tele.record_ttft_us(1200)
    tele.record_tpot_us(45)
    tele.record_kv_pages(4, 16)
    tele.record_prefix_lookup(3, 4)
    snap = tele.snapshot()
    assert snap["kv_used_pages"] == 4 and abs(snap["prefix_hit_rate"] - 0.75) < 1e-4

    dcfg = serve.DisaggConfig(role="prefill", local_peer_id=1)
    assert dcfg.local_peer_id == 1 and dcfg.enable_layerwise_pipeline is True
    qdesc = serve.KvBlockQuantDesc.dense_f32(page_size_tokens=4, num_kv_heads=2, head_dim=4, num_layers=1)
    p1 = serve.PagedKvPool(qdesc, total_blocks=8)
    p2 = serve.PagedKvPool(qdesc, total_blocks=8)
    xfer = serve.InProcessKvTransferBackend(p1)
    xfer.register_peer_pool(2, p2)

    # Framework: CallbackChain, StepSummary, TrainRunSummary
    hist = framework.HistoryCallback()
    chain = framework.CallbackChain()
    chain.push_history(hist)
    chain.push_callable(lambda step: "stop" if step >= 3 else "continue")
    assert not chain.is_empty
    assert chain.emit_step_end(1, 0.9) == "continue"
    assert chain.emit_step_end(3, 0.2) == "stop"
    assert len(hist.step_history()) == 2
    ss = framework.StepSummary(step=3, loss=0.2, grad_norm=0.5, weight_generation=3)
    trs = framework.TrainRunSummary(total_steps=3, stopped_early=True, final_loss=0.2, final_weight_generation=3)
    assert ss.step == 3 and trs.stopped_early is True
