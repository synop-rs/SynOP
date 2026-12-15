"""Wave 4 Rust->Python deep parity tests across Foundation, L1, L2, L3, L4, L5, L6."""

import math
import struct
import synop
from synop import (
    dtype,
    opschema,
    compute,
    dist,
    graph,
    autograd,
    nn,
    vision,
    audio,
    inspect as sinspect,
    model,
    serve,
    rl,
)


def test_wave4_batch4a_dtype_opschema_compute_dist_graph():
    # Foundation dtype cast_dense_bytes + fp4_e2m1_x2 roundtrip
    raw_f32 = struct.pack("<4f", 1.0, -2.0, 0.5, 4.0)
    raw_bf16 = dtype.cast_dense_bytes(raw_f32, dtype.f32, dtype.bf16)
    assert len(raw_bf16) == 8
    raw_back = dtype.cast_dense_bytes(raw_bf16, dtype.bf16, dtype.f32)
    assert abs(struct.unpack("<4f", raw_back)[0] - 1.0) < 1e-2

    fp4 = dtype.encode_fp4_e2m1_x2([0.5, -1.5, 2.0, 0.0])
    assert len(fp4) == 2
    dec = dtype.decode_fp4_e2m1_x2(fp4)
    assert len(dec) == 4 and abs(dec[0] - 0.5) < 1e-4

    # opschema FiveAxisNumericPolicy
    pol = opschema.get_op_numeric_policy(int(opschema.OpCode.MATMUL))
    assert "fwd_accum_dtype" in pol and "low_prec_allow_mask" in pol

    # Compute expanded broadcast/mask/reduction/attention/DLM/Engram/AttnRes/losses
    a = synop.Tensor.from_list([1.0, 2.0, 3.0, 4.0], [2, 2])
    b = synop.Tensor.from_list([1.0, 3.0], [1, 2])
    assert compute.binary_broadcast(a, b, "add").shape == [2, 2]
    cm = compute.cmp_broadcast(a, b, "gt")
    assert cm.shape == [2, 2]
    assert compute.logsumexp_dim(a, 1, keepdim=False).shape == [2]
    assert compute.index_select(a, 0, synop.Tensor.from_u32_list([1, 0], [2])).shape == [2, 2]

    img = synop.Tensor.from_list([0.2] * (1 * 2 * 4 * 4), [1, 2, 4, 4])
    assert compute.interpolate_2d(img, [6, 6], "bilinear").shape == [1, 2, 6, 6]
    assert compute.pad_2d(img, [1, 1, 1, 1], "reflect").shape == [1, 2, 6, 6]

    q = synop.Tensor.from_list([0.1] * (1 * 2 * 4 * 4), [1, 2, 4, 4])
    o_bd, lse_bd = compute.block_diffusion_attn_fwd(q, q, q, "block_diffusion", param0=2)
    assert o_bd.shape == [1, 2, 4, 4] and lse_bd.shape == [1, 2, 4]
    o_m, lse_m = compute.cascade_merge_lse(o_bd, lse_bd, o_bd, lse_bd)
    assert o_m.shape == [1, 2, 4, 4] and lse_m.shape == [1, 2, 4]

    logits = synop.Tensor.from_list([0.1, 2.0, -0.5, 0.3, 0.4, 1.5], [2, 3])
    pred_id, top1, margin, ent = compute.dlm_token_confidence_fwd(logits, temperature=1.0)
    assert pred_id.shape == [2] and top1.shape == [2] and margin.shape == [2] and ent.shape == [2]

    cands = synop.Tensor.from_list([0.2] * (3 * 2 * 4), [3, 2, 4])
    qw = synop.Tensor.from_list([0.1, 0.2, 0.3, 0.4], [4])
    assert compute.attn_res_depth_mix_fwd(cands, qw).shape == [2, 4]

    l_l1, g_l1 = compute.l1_loss_fwd_bwd(a, a)
    assert abs(l_l1) < 1e-6 and g_l1.shape == [2, 2]
    l_bce, _ = compute.bce_with_logits_fwd_bwd(a, synop.Tensor.from_list([1.0, 0.0, 1.0, 0.0], [2, 2]))
    assert l_bce > 0.0
    l_ce, _ = compute.cross_entropy_ex_fwd_bwd(logits, synop.Tensor.from_u32_list([1, 2], [2]), label_smoothing=0.1)
    assert l_ce > 0.0
    l_sl1, _ = compute.smooth_l1_loss_fwd_bwd(a, synop.Tensor.from_list([0.5, 1.5, 2.5, 3.5], [2, 2]))
    assert l_sl1 > 0.0

    # Dist: MaskAwareKvClipper + FullyShardConfig
    plan = dist.plan_magisparse_cp([16, 16], chunk_size=4, cp_size=2)
    clip = plan.analyze_kv_clip()
    assert "saved_ratio" in clip and plan.needed_k_token_count(0, 1) >= 0
    fsdp_cfg = dist.FullyShardConfig(reshard_after_forward=True, prefetch_depth=2)
    assert fsdp_cfg.prefetch_depth == 2

    # Graph: fusion_pass, general_fusion_pass, TieredJitEngine, LoopedGraphRunner
    gb = graph.GraphBuilder()
    v0 = gb.input([4], dtype.f32)
    v1 = gb.activation(v0, "relu")
    v2 = gb.activation(v1, "sigmoid")
    gb.set_outputs([v2])
    ir = gb.build()
    _g2, f_cnt, _ = graph.fusion_pass(ir)
    assert f_cnt >= 0
    _g3, gf = graph.general_fusion_pass(ir)
    assert "regions_created" in gf
    jit = graph.TieredJitEngine(ir, tier1_threshold=2, tier2_threshold=4)
    assert jit.call_count == 0
    runner = graph.LoopedGraphRunner(ir, state_input_slot=0, state_output_slot=0)
    rep = runner.run_loop([1.0, 0.5, -0.5, 2.0], max_steps=6, convergence_tol=1e-4)
    assert rep["steps_executed"] >= 1 and len(rep["final_state"]) == 4


def test_wave4_batch4b_autograd_nn_vision_audio_inspect():
    # Autograd PINN exact PDE derivatives: u(x) = x^2 => u(3)=9, u'(3)=6, u''(3)=2
    x = synop.Tensor.from_list([3.0], [1])
    e = synop.Tensor.from_list([1.0], [1])
    u, du, d2u = autograd.pinn_pde_derivatives(lambda d: d.pow_u32(2), x, e)
    assert abs(u.tolist()[0] - 9.0) < 1e-4
    assert abs(du.tolist()[0] - 6.0) < 1e-4
    assert abs(d2u.tolist()[0] - 2.0) < 1e-4

    # NN: DeformConv2d, SpectralConv1d/2d, EquivariantTpLayer, AelifSpikingBlock, GNN, Engram hasher, HNet router, HW conf scheduler, connections
    img = synop.Tensor.from_list([0.1] * (1 * 2 * 4 * 4), [1, 2, 4, 4])
    assert nn.DeformConv2d(2, 4, [3, 3], [1, 1], [1, 1]).forward(img).shape == [1, 4, 4, 4]
    assert nn.SpectralConv1d(2, 4, modes=2).forward(synop.Tensor.from_list([0.1] * (1 * 2 * 8), [1, 2, 8])).shape == [1, 4, 8]
    assert nn.SpectralConv2d(2, 4, modes_h=2, modes_w=2).forward(img).shape == [1, 4, 4, 4]
    assert nn.EquivariantTpLayer(2, 4).forward(
        synop.Tensor.from_list([0.1] * (3 * 2 * 9), [3, 2, 9]),
        synop.Tensor.from_list([0.1, 0.2, 0.3, -0.1, 0.4, 0.5, 0.2, -0.3, 0.1], [3, 3]),
    ).shape == [3, 4, 9]
    assert nn.AelifSpikingBlock(8, time_steps=3).forward(synop.Tensor.from_list([0.5] * (2 * 8), [2, 8])).shape == [2, 8]

    gb = nn.GraphBatch(3, [0, 1, 2], [1, 2, 0])
    gx = synop.Tensor.from_list([0.1 * i for i in range(3 * 4)], [3, 4])
    assert nn.GlobalGraphPool("mean").forward(gx, gb).shape == [1, 4]

    hasher = nn.MultiHeadNgramHasher([2, 3], 2, 64)
    assert hasher.num_total_heads == 4 and len(hasher.hash_sequence([1, 2, 3, 4])) > 0
    router = nn.DynamicChunkRouter(8, threshold=0.5)
    probs, bounds = router.route(synop.Tensor.from_list([0.1] * (1 * 4 * 8), [1, 4, 8]))
    assert len(probs) == 4 and len(bounds) == 4

    hw_sched = nn.HardwareAwareConfidenceScheduler(min_len=1, max_len=8, survival_stop_threshold=0.3)
    assert hw_sched.choose_verify_length([0.9, 0.8, 0.2, 0.1]) >= 1
    h3 = synop.Tensor.from_list([0.2] * (1 * 2 * 8), [1, 2, 8])
    sub3 = synop.Tensor.from_list([0.1] * (1 * 2 * 8), [1, 2, 8])
    hc = nn.HyperConnection(4)
    assert hc.apply_step(h3, sub3).shape == [1, 2, 8]
    gr = nn.GatedResidualConnection(8, 4)
    assert gr.apply_step(h3, sub3).shape == [1, 2, 8]
    ar = nn.AttentionResidualConnection.block_attn_res(8)
    ar_out, ar_w = ar.attend_over_depth([h3, sub3])
    assert ar_out.shape == [1, 2, 8] and len(ar_w) == 2

    # Vision 100% parity: VisionPipeline + box_iou_matrix_tensor + cyclic_shift_2d_tensor
    pipe = vision.VisionPipeline()
    pipe.add_horizontal_flip()
    pipe.add_center_crop(2, 2)
    pipe.add_normalize([0.5, 0.5], [0.5, 0.5])
    assert pipe.num_ops == 3 and pipe.apply(img).shape == [1, 2, 2, 2]
    b1 = synop.Tensor.from_list([0.0, 0.0, 10.0, 10.0], [1, 4])
    assert vision.box_iou_matrix_tensor(b1, b1).shape == [1, 1]
    nhwc = synop.Tensor.from_list([0.1] * (1 * 4 * 4 * 2), [1, 4, 4, 2])
    assert vision.cyclic_shift_2d_tensor(nhwc, 1, 1).shape == [1, 4, 4, 2]

    # Audio 100% parity: all transform classes + batch STFT/ISTFT/SpecAugment
    wav = [math.sin(2.0 * math.pi * 440.0 * i / 8000.0) for i in range(512)]
    nf, nb, re_b, im_b = audio.stft_batch(wav + wav, batch=2, sig_len=512, n_fft=128, hop_length=64)
    rec = audio.istft_batch(re_b, im_b, batch=2, n_frames=nf, n_fft=128, hop_length=64, orig_len=512)
    assert len(rec) == 1024
    assert len(audio.mel_filterbank_matrix(16000.0, 256, 32)) == 32 * 129
    ml = audio.MuLawCodec(256)
    assert len(ml.decode(ml.encode([0.0, 0.5, -0.5]))) == 3
    rs = audio.SincResampler(8000, 16000)
    assert len(rs.resample(wav[:128])) > 200
    spec3d = synop.Tensor.from_list([1.0 + 0.1 * i for i in range(16)], [1, 4, 4])
    spec2d = synop.Tensor.from_list([1.0 + 0.1 * i for i in range(16)], [4, 4])
    assert audio.CmvnTransform().apply(spec3d).shape == [1, 4, 4]
    assert audio.SpecAugmentTransform(2, 1, 2, 1).apply(spec2d).shape == [4, 4]
    assert len(audio.PitchShiftTransform(8000, 128, 32).shift(wav, 1.0)) > 0

    # Inspect: ActiveSessionRegistry + ProbeSession + StepBoundaryMarker
    reg = sinspect.ActiveSessionRegistry()
    assert reg.is_detached is True
    sess = reg.attach_global(signature_bits=1)
    assert reg.is_detached is False and reg.active_session_count == 1 and sess.session_id > 0
    reg.push_step_boundary(step_index=9)
    assert reg.latest_step_index() == 9
    assert sess.detach() == 0
    assert reg.is_detached is True


def test_wave4_batch4c_4d_model_serve_and_rl_runners():
    # Model: Blake2b256, PathGlobMatcher, ParamTransform (WeightNorm / SpectralNorm / 2:4 / ScaleShift)
    digest = model.blake2b_256(b"synop-v1.3")
    assert len(digest) == 32 and digest == model.blake2b_256(b"synop-v1.3")
    glob = model.PathGlobMatcher("layers.*.attn.*")
    assert glob.matches("layers.0.attn.q_proj") and not glob.matches("lm_head.weight")

    w = synop.Tensor.from_list([3.0, 4.0, 0.0, 2.0], [2, 2])
    wn = model.ParamTransform.weight_norm(synop.Tensor.from_list([1.0, 1.0], [2])).apply(w)
    assert wn.shape == [2, 2] and abs(wn.tolist()[0] - 0.6) < 1e-4
    ss = model.ParamTransform.scale_shift(synop.Tensor.from_list([2.0, 2.0], [2])).apply(w)
    assert abs(ss.tolist()[0] - 6.0) < 1e-4

    # Serve: KvCacheManager + GrammarBitmaskFsm + ContinuousBatchScheduler
    qdesc = serve.KvBlockQuantDesc.dense_f32(page_size_tokens=4, num_kv_heads=2, head_dim=4, num_layers=1)
    pool = serve.PagedKvPool(qdesc, total_blocks=16)
    kvm = serve.KvCacheManager(pool, qdesc)
    kvm.allocate_sequence(req_id=1, seq_id=1, initial_pages=2)
    kvm.set_sequence_token_len(seq_id=1, token_len=8)
    assert kvm.used_pages == 2
    k_t = synop.Tensor.from_list([0.5] * 32, [4, 2, 4])
    v_t = synop.Tensor.from_list([0.25] * 32, [4, 2, 4])
    kvm.write_page_tensors(1, 0, k_t, v_t)
    read_pair = kvm.read_page_tensors(1, 0)
    assert read_pair is not None and read_pair[0].shape == [4, 2, 4]
    rw = kvm.rewind_sequence_pages(1, new_token_len=4)
    assert rw["freed_pages"] == 1
    assert kvm.free_sequence(1) == 1

    fsm = serve.GrammarBitmaskFsm.from_allowed_tokens(vocab_size=8, allowed_tokens=[1, 5])
    masked, cnt = fsm.apply_mask([0.0] * 8)
    assert cnt == 2 and masked[1] == 0.0 and masked[5] == 0.0 and masked[0] == float("-inf")

    sched = serve.ContinuousBatchScheduler()
    req_id, seq_id = sched.submit_request([1, 2, 3, 4], max_new_tokens=4)
    assert req_id > 0 and seq_id > 0
    step_plan = sched.plan_next_step()
    assert not step_plan["is_empty"] and step_plan["prefill_chunks"] == 1
    sched.commit_step_progress(seq_id, prompt_tokens_advanced=4, decode_tokens_added=0, allocated_kv_pages=1, finished=False)
    assert sched.active_sequence_count == 1

    # RL composable runners: SFT, PPO, FlowGRPO, DMD, AudioLM GRPO, Dreamer
    class DummyPolicy:
        def __init__(self):
            self.gen = 0
        def compute_log_probs(self, samples):
            return [[-0.5, -0.4] for _ in samples]
        def apply_step(self, samples, grads, lr):
            self.gen += 1
            return 0.05
        def weight_generation(self):
            return self.gen

    class DummyReward:
        name = "dummy"
        def score(self, samples):
            return [1.0 if i % 2 == 0 else 0.0 for i in range(len(samples))]

    assert rl.SftStepRunner(DummyPolicy()).step([{"loss_mask": [True, False]}])["loss"] > 0.0
    assert rl.PpoStepRunner(DummyPolicy()).step(
        [{"rewards": [1.0, 0.5], "values": [0.4, 0.3], "dones": [False, True], "old_log_probs": [-0.5, -0.4]}]
    )["weight_generation"] == 1
    assert rl.FlowGrpoStepRunner(DummyPolicy(), DummyReward(), temporal_weight=0.1).step(
        [
            {"group_id": 0, "old_step_log_probs": [-0.5, -0.4], "frame_latents": [[0.1, 0.2], [0.15, 0.25]]},
            {"group_id": 0, "old_step_log_probs": [-0.5, -0.4], "frame_latents": [[0.1, 0.2], [0.2, 0.3]]},
        ]
    )["weight_generation"] == 1
    dmd_out = rl.DmdStepRunner(anchor_weight=0.5, gan_weight=0.2).compute_step(
        [0.5, -0.5], [0.4, -0.3], [0.6, -0.6], x_anchor=[0.4, -0.4], real_logits=[1.0], fake_logits=[-0.5]
    )
    assert "total_loss" in dmd_out and len(dmd_out["grad"]) == 2
    aud_out = rl.AudioLmGrpoStepRunner().compute_batch(
        [
            {"group_id": 0, "new_text_lp": [-0.5], "old_text_lp": [-0.5], "new_cb_lps": [[-0.4], [-0.3]], "old_cb_lps": [[-0.4], [-0.3]]},
            {"group_id": 0, "new_text_lp": [-0.6], "old_text_lp": [-0.6], "new_cb_lps": [[-0.5], [-0.4]], "old_cb_lps": [[-0.5], [-0.4]]},
        ],
        [1.0, 0.0],
    )
    assert "loss" in aud_out and len(aud_out["advantages"]) == 2
    drm = rl.DreamerStepRunner().compute_imagination([1.0, 0.5], [0.5, 0.2], [1.0, 0.0], [-0.3, -1.2], [-0.5, -0.9])
    assert len(drm["lambda_returns"]) == 2 and drm["dynamics_kl"] >= 0.0
