"""Wave 7 Exhaustive Granular Sub-Feature Parity Test Suite (Batches 7A-7D).

Verifies real Rust execution paths (zero mocks) across all newly exposed granular
sub-APIs in `dtype`, `opschema`, `hal`, `tensor`, `io`, `compute`, `dist`, `graph`,
`nn`, `inspect`, `model`, and `serve`.
"""

from __future__ import annotations

import math
import pytest
import synop


def test_wave7a_foundation_hal_tensor_io():
    # dtype granular sub-APIs
    bits = synop.dtype.iter_active_bits(0b10110)
    assert list(bits) == [1, 2, 4]

    block = synop.dtype.philox4x32_block(seed=42, domain=1, block_idx=0)
    assert len(block) == 4 and all(isinstance(v, int) for v in block)

    fspec = synop.dtype.FloatSpec.f32()
    limits = synop.dtype.float_spec_limits(fspec)
    assert limits is not None and limits["total_bits"] == 32

    assert isinstance(synop.dtype.dtype_category(synop.dtype.DType.from_name("bf16")), str)
    cast_kind = synop.dtype.classify_cast(
        synop.dtype.DType.from_name("bf16"), synop.dtype.DType.from_name("f32")
    )
    assert isinstance(cast_kind, str) and len(cast_kind) > 0

    q4 = synop.dtype.QuantScheme.from_name("gguf_q4_0")
    verdict = synop.dtype.validate_quant_slice(q4, inner_offset=0, inner_len=64)
    assert isinstance(verdict, dict) and verdict["kind"] == "zero_copy_aligned"

    q_bytes, q_scales = synop.dtype.quantize_block_f32(q4, [0.5] * 32)
    dot = synop.dtype.quantized_dot_f32(q4, q_bytes, q_scales, [2.0] * 32)
    assert abs(dot - 32.0) < 2.0

    # opschema granular sub-APIs
    assert synop.opschema.TOTAL_DEFINED_CORE_OPS > 0
    ctx = synop.opschema.CompileContext(stance="default", exec_mode="eager")
    assert isinstance(ctx.stance, str) and isinstance(ctx.exec_mode, str)
    assert ctx.allows_recompile(0, 0) is True
    details = synop.opschema.get_op_details(1)
    assert isinstance(details, dict) and "name" in details and "adjoint_policy" in details

    # hal granular sub-APIs
    assert synop.hal.THP_THRESHOLD_BYTES > 0
    c_mat = synop.hal.blis_gemm_f32(
        m=2,
        n=2,
        k=2,
        a=[1.0, 2.0, 3.0, 4.0],
        b=[5.0, 6.0, 7.0, 8.0],
    )
    assert len(c_mat) == 4
    assert abs(c_mat[0] - 19.0) < 1e-4 and abs(c_mat[3] - 50.0) < 1e-4
    guard_mode = synop.hal.verify_denormal_guard(True)
    assert "Flush" in guard_mode
    assert synop.hal.hal_registry_device_count() >= 0

    # tensor granular sub-APIs
    spec = synop.tensor.EinsumSpec.parse("ij,jk->ik", [2, 2])
    assert len(spec.inputs) == 2 and spec.output == "ik"
    dims, strides = synop.tensor.contiguous_shape_strides([2, 3, 4])
    assert dims == [2, 3, 4] and strides == [12, 4, 1]
    t = synop.Tensor.from_list([1.0, 2.0, 3.0, 4.0], [2, 2])
    meta = synop.tensor.tensor_meta(t)
    assert meta["numel"] == 4 and meta["dims"] == [2, 2]
    counters = synop.tensor.linalg_telemetry_counters()
    assert "cusolver_handle_creates" in counters

    # io granular sub-APIs
    mapped = synop.io.map_parallel_batches([1.0, 2.0, 3.0, 4.0], scale=3.0, offset=1.0, batch_size=2)
    assert mapped == [[4.0, 7.0], [10.0, 13.0]]


def test_wave7b_compute_granular_ops():
    # Forward & utility ops
    x = synop.Tensor.from_list([1.0, -2.0, 3.0, -4.0], [2, 2])
    y = synop.Tensor.from_list([0.5, 1.5, -0.5, 2.0], [2, 2])
    cat2d = synop.compute.concat_last_dim_2d_fwd(x, y)
    assert cat2d.shape == [2, 4]

    scales = synop.Tensor.from_list([0.0, 0.0], [2])
    rs = synop.compute.row_sigmoid_scale_fwd(x, scales)
    assert rs.shape == [2, 2] and abs(rs.tolist()[0] - 0.5) < 1e-5

    mb = synop.compute.multi_branch_init_fwd(x, 3)
    assert 3 in mb.shape
    w_mb = synop.Tensor.from_list([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], [3])
    red = synop.compute.multi_branch_reduce_fwd(mb, w_mb)
    assert red.shape == [2, 2]

    packed = synop.compute.pack_spikes_bitpacked1([1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0], 1, 8)
    unpacked = synop.compute.unpack_spikes_bitpacked1(packed, 1, 8)
    assert unpacked == [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0]

    sp, vn, vp = synop.compute.lif_step_ex(
        synop.Tensor.from_list([1.5, 0.2], [2]),
        synop.Tensor.from_list([0.0, 0.0], [2]),
        beta_per_neuron=[0.9, 0.9],
        threshold_per_neuron=[1.0, 1.0],
        reset_mode="soft",
    )
    assert sp.tolist() == [1.0, 0.0] and vp.shape == [2]

    word = synop.compute.pack_msa2_score_block_u32(1.25, 7)
    assert synop.compute.unpack_msa2_block_id(word) == 7
    win = synop.compute.make_window("hann", 8)
    assert len(win) == 8

    # RNG & dispatch
    rl = synop.compute.rand_like(x, seed=7)
    rnl = synop.compute.randn_like(x, seed=7)
    rad = synop.compute.rand_rademacher_philox([4], seed=7)
    assert rl.shape == [2, 2] and rnl.shape == [2, 2] and all(v in (-1.0, 1.0) for v in rad.tolist())
    ri = synop.compute.randint_vec(10, 20, 5, seed=7)
    assert len(ri) == 5 and all(10 <= v < 20 for v in ri)
    dm, dr = synop.compute.resolve_compute_dispatch()
    assert len(dm) > 0 and len(dr) > 0

    # Standalone backward kernels
    dy = synop.Tensor.from_list([1.0, 1.0, 1.0, 1.0], [2, 2])
    dx = synop.compute.activation_bwd(dy, x, "relu")
    assert dx.tolist() == [1.0, 0.0, 1.0, 0.0]

    sm = synop.compute.softmax(x)
    dsm = synop.compute.softmax_bwd(dy, sm)
    assert dsm.shape == [2, 2]

    w_norm = synop.Tensor.from_list([1.0, 1.0], [2])
    rstd = synop.Tensor.from_list([0.5, 0.2], [2])
    dx_rms, dw_rms = synop.compute.rmsnorm_bwd(dy, x, w_norm, rstd)
    assert dx_rms.shape == [2, 2] and dw_rms.shape == [2]

    dg, du = synop.compute.swiglu_bwd(dy, x, y)
    assert dg.shape == [2, 2] and du.shape == [2, 2]

    db = synop.compute.bias_bwd(dy, 1)
    assert db.tolist() == [2.0, 2.0]

    # Stateless fused optimizer steps
    p = synop.Tensor.from_list([1.0, 2.0], [2])
    g = synop.Tensor.from_list([0.1, -0.2], [2])
    m = synop.Tensor.from_list([0.0, 0.0], [2])
    v = synop.Tensor.from_list([0.0, 0.0], [2])
    synop.compute.adamw_step(p, g, m, v, lr=0.1, step=1)
    assert p.tolist()[0] < 1.0 and p.tolist()[1] > 2.0

    p2 = synop.Tensor.from_list([1.0, 2.0], [2])
    m2 = synop.Tensor.from_list([0.0, 0.0], [2])
    v2 = synop.Tensor.from_list([0.0, 0.0], [2])
    synop.compute.adam_fused_step(p2, g, m2, v2, lr=0.05, step=1)
    assert p2.tolist()[0] < 1.0

    mt = synop.compute.matmul_typed(x, y, trans_b=False)
    assert mt.shape == [2, 2]


def test_wave7c_dist_graph_nn_inspect():
    # dist granular sub-APIs
    assert synop.dist.NCCL_SPLIT_NOCOLOR == -1
    abi = synop.dist.nccl_abi_info()
    assert abi["unique_id_bytes"] == 128 and len(abi["dtypes"]) >= 10

    sp = synop.dist.FsdpShardedParam.from_f32_slice(2, [2, 4], [1.0] * 8)
    assert sp.shard_numel == 4 and sp.full_numel == 8
    gathered = sp.all_gather_full()
    assert len(gathered) == 2 and gathered[0].tolist() == [1.0] * 8

    csp = synop.dist.CommStreamPool(2)
    assert csp.world_size == 2

    plan = synop.dist.plan_magisparse_cp([16, 16], chunk_size=8, cp_size=2)
    slices0 = plan.rank_slices(0)
    assert len(slices0) >= 1 and "doc_id" in slices0[0]

    mesh = synop.dist.DeviceMesh.in_process([2], ["dp"])
    fcfg = synop.dist.FullyShardConfig()
    fm = synop.dist.FullyShardedModel(mesh, fcfg)
    assert isinstance(fm.last_telemetry(), dict)

    # graph granular sub-APIs
    gb = synop.graph.GraphBuilder()
    a = gb.input([4])
    b = gb.input([4])
    c = gb.add(a, b)
    gb.set_outputs([c])
    g = gb.build()
    nodes = g.inspect_nodes()
    vals = g.inspect_values()
    assert len(nodes) >= 3 and len(vals) >= 3
    mp = g.plan_memory()
    assert isinstance(mp.inspect_slots(), list)
    assert len(mp.value_locations()) == len(vals)

    code = synop.graph.emit_x86_64_avx2_add_kernel(64)
    assert isinstance(code, (bytes, bytearray)) and len(code) > 0
    preds = synop.graph.list_attention_mask_predicates()
    assert len(preds["predicates"]) == 5

    # nn granular sub-APIs
    assert synop.nn.PORT_AUX_KL_LOSS == "aux_kl_loss"
    cat = synop.nn.nn_enum_catalog()
    assert len(cat["sparse_attention_variants"]) == 6

    lcfg = synop.nn.LlamaConfig(vocab_size=32, d_model=8, n_layers=1, n_heads=2, n_kv_heads=2, d_ff=16)
    blk = synop.nn.LlamaBlock(lcfg, seed=7)
    x_seq = synop.Tensor.from_list([0.1] * 24, [1, 3, 8])
    assert blk.forward(x_seq).shape == [1, 3, 8]

    hnet_bb = synop.nn.HNetRaggedBackbone(d_main=8, n_heads=2, n_kv_heads=2, d_ff=16, seed=7)
    x_packed = synop.Tensor.from_list([0.1] * 24, [3, 8])
    assert hnet_bb.forward_ragged(x_packed, [0, 3]).shape == [3, 8]

    mtp_h = synop.nn.MtpDepthHead(d_model=8, seed=7)
    assert mtp_h.step(x_packed, x_packed).shape == [3, 8]

    router = synop.nn.UniversalMoeRouter(d_model=8, num_experts=4, top_k=2, seed=7)
    rplan = router.route(synop.Tensor.from_list([0.2] * 16, [2, 8]))
    assert rplan["num_tokens"] == 2 and rplan["top_k"] == 2

    hyb = synop.nn.HybridSequenceBlock(d_model=8, n_heads=2, variant="gdn", seed=7)
    assert "Linear" in hyb.mixer_kind or len(hyb.mixer_kind) > 0
    assert hyb.forward(x_seq).shape == [1, 3, 8]

    res = synop.nn.ResidualBlock(8, seed=7)
    assert res.forward(synop.Tensor.from_list([0.1] * 16, [2, 8])).shape == [2, 8]

    upa = synop.nn.UnaryPortAdapter(8, 4, seed=7)
    assert upa.forward(synop.Tensor.from_list([0.1] * 16, [2, 8])).shape == [2, 4]

    pcf = synop.nn.PortCrossFusionBlock(8, 4, 6, seed=7)
    assert pcf.forward(
        synop.Tensor.from_list([0.1] * 16, [2, 8]),
        synop.Tensor.from_list([0.2] * 8, [2, 4]),
    ).shape == [2, 6]

    canon = synop.nn.LutTokenCanonicalizer.from_vocab_surfaces(["Hello", " hello", "WORLD"])
    assert canon.unique_canonical_count == 2
    assert canon.canonicalize_ids([0, 1, 2]) == [0, 0, 1]

    dopt = synop.nn.DiffusionStepOptions(prediction_type="v_prediction", variance_type="fixed_large")
    assert dopt.num_inference_steps == 50

    # inspect granular sub-APIs
    d0 = synop.inspect.ProbeWeaveDirective(target_path_id=1, point_kind="forward", field_mask=3)
    assert d0.target_path_id == 1
    reg = synop.inspect.ActiveSessionRegistry()
    sess = reg.attach_global(signature_bits=1, directives=[d0])
    stream = sess.stream()
    assert stream.publish_record(step_index=1, path_id=1, mean=0.5, std=0.1, l2_norm=1.2) is True
    recs = stream.drain_records()
    assert len(recs) == 1 and recs[0]["path_id"] == 1
    assert reg.emit_tap(required_sig_bits=1, step_index=2, path_id=1, mean=0.3) == 1
    assert len(stream.drain_records()) == 1
    sess.detach()


def test_wave7d_model_serve_granular():
    # model granular sub-APIs
    mgb = synop.model.ModelGraphBuilder("wave7_custom", hidden_size=8)
    mgb.add_linear_subnet("backbone", 8, 8, seed=7)
    mgb.add_linear_subnet("lm_head", 8, 4, seed=9)
    mgb.connect_ports("backbone", "output", "lm_head", "input")
    summary = mgb.build_summary()
    assert summary["subnet_count"] == 2 and summary["edge_count"] == 1 and summary["param_count"] >= 2

    kv_spec = synop.model.KvCachePrecisionSpec(
        synop.dtype.DType.from_name("f16"),
        synop.dtype.DType.from_name("f16"),
        descale_granularity="per_head",
        k_scaling="per_channel",
        v_scaling="per_channel",
    )
    assert kv_spec.validate() is True

    msh = synop.model.ModalitySpanHeader(token_offset=4, token_len=16, encoder_role="vision_encoder", kind="vision")
    assert msh.token_len == 16
    epb = synop.model.EncoderProjectorBridge(
        kind="vision", encoder_role="vision_encoder", target_role="backbone", output_dim=8, projector_role="projector"
    )
    assert epb.output_dim == 8

    arch_reg = synop.model.ArchitectureRegistry.with_builtins()
    cfg = synop.model.HfConfig.from_json_str(
        '{"model_type":"llama","vocab_size":32,"hidden_size":8,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"intermediate_size":16}'
    )
    built = arch_reg.build_from_config(cfg, seed=7)
    topo = synop.model.inspect_architecture_topology(built)
    assert topo["subnet_count"] >= 1 and topo["param_count"] >= 1

    # serve granular sub-APIs
    assert synop.serve.MSA2_OFFLOAD_BLOCK_TOKENS == 16
    assert synop.serve.MSA2_OFFLOAD_PAGE_BYTES == 16 * 256

    ring = synop.serve.BoundedTelemetryRing(64)
    assert ring.try_push(req_id_raw=1, kv_bw_gbps=120.5, layer_idx=0) is True
    drained = ring.drain_batch(8)
    assert len(drained) == 1 and abs(drained[0]["kv_bw_gbps"] - 120.5) < 1e-3

    runs = synop.serve.DisaggregatedKvTransferPort.coalesce_page_runs([0, 1, 2, 10], [4, 5, 6, 20], 4096)
    assert len(runs) == 2 and runs[0]["page_count"] == 3 and runs[1]["page_count"] == 1

    bridge = synop.serve.FrontierSpeculativeBridge.new_mtp(d_model=8, vocab_size=32, num_depths=2, verify_len=2, seed=7)
    assert len(bridge.strategy_descriptor) > 0

    scat = synop.serve.serve_enum_catalog()
    assert len(scat["kv_quant_kinds"]) == 7 and len(scat["page_lease_kinds"]) == 3
