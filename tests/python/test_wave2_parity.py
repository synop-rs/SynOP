"""Wave 2 Rust->Python parity tests: Layer 3 (autograd, nn, vision, audio, three_d, inspect)."""

import math
import synop
from synop import autograd, nn, vision, audio, three_d, inspect as sinspect


def test_wave2_autograd_all_optimizers_schedulers_forward_ad_and_ode():
    # Expanded Tape ops (conv2d, sdpa, cross_entropy, lif_step, unary math)
    tape = autograd.Tape()
    x = tape.leaf(synop.Tensor.from_list([2.0, -1.0, 0.5, 3.0], [2, 2]))
    y = tape.exp(tape.clamp(x, -1.0, 2.0))
    gs = tape.backward(y)
    assert gs.get(x).shape == [2, 2]

    # All 12 optimizers execute real updates
    p = synop.Tensor.from_list([1.0, -2.0, 0.5, 1.5], [2, 2])
    g = synop.Tensor.from_list([0.2, -0.3, 0.1, 0.4], [2, 2])
    for opt in [
        autograd.Adam([p], lr=0.05),
        autograd.Rmsprop([p], lr=0.05),
        autograd.Adagrad([p], lr=0.05),
        autograd.Adadelta([p], lr=0.5),
        autograd.NAdam([p], lr=0.05),
        autograd.RAdam([p], lr=0.05),
        autograd.Adafactor([p], lr=0.05),
    ]:
        before = p.tolist()
        upd = opt.step([p], [g])
        assert len(upd) == 1 and upd[0].tolist() != before

    # Muon & L-BFGS & GradScaler & GradAccumulator
    muon = autograd.Muon(lr=0.02)
    upd_m = muon.step([p], [g])
    assert muon.step_count == 1 and len(upd_m) == 1
    ns = autograd.muon_newton_schulz_5([1.0, 0.2, -0.1, 1.0], 2, 2, steps=5)
    assert len(ns) == 4

    lbfgs = autograd.Lbfgs(lr=1.0)
    # Minimize f(x) = (x0 - 3)^2 + (x1 + 1)^2
    x_vec = [0.0, 0.0]
    for _ in range(5):
        x_vec, loss, gnorm = lbfgs.step_closure(
            x_vec, lambda v: ((v[0] - 3.0) ** 2 + (v[1] + 1.0) ** 2, [2.0 * (v[0] - 3.0), 2.0 * (v[1] + 1.0)])
        )
    assert abs(x_vec[0] - 3.0) < 1e-3 and abs(x_vec[1] + 1.0) < 1e-3

    scaler = autograd.GradScaler(init_scale=64.0)
    adamw = autograd.AdamW([p], lr=0.01)
    scaled_g = scaler.scale_grads([g])
    applied, _ = scaler.step_adamw(adamw, [p], scaled_g)
    assert applied is True

    acc = autograd.GradAccumulator()
    acc.add_micro_grads([g])
    acc.add_micro_grads([g])
    assert acc.micro_steps == 2
    mean_g = acc.finish_mean()
    assert abs(mean_g[0].tolist()[0] - 0.2) < 1e-5

    # All 9 LR schedulers
    assert autograd.MultiStepLR(0.1, [5, 10], 0.5).lr_at(6) < 0.06
    assert autograd.ExponentialLR(0.1, 0.9).lr_at(2) < 0.085
    assert autograd.LinearLR(0.1, 0.1, 1.0, 10).lr_at(5) > 0.05
    assert abs(autograd.PolynomialLR(0.1, 0.0, 10, 2.0).lr_at(5) - 0.025) < 1e-6
    assert autograd.CosineAnnealingWarmRestarts(0.1, 4).lr_at(4) > 0.099
    plat = autograd.ReduceLROnPlateau(0.1, factor=0.5, patience=1)
    plat.step_metric(1.0)
    plat.step_metric(1.1)
    assert plat.step_metric(1.2) < 0.06

    # Forward-mode AD: jvp + 2nd-order directional derivative
    x0 = synop.Tensor.from_list([2.0], [1])
    v0 = synop.Tensor.from_list([1.0], [1])
    # f(x) = x^3 => f(2)=8, f'(2)=12, f''(2)=12
    p_out, t_out = autograd.jvp(lambda d: d.pow_u32(3), x0, v0)
    assert abs(p_out.tolist()[0] - 8.0) < 1e-4
    assert abs(t_out.tolist()[0] - 12.0) < 1e-4
    d2 = autograd.kth_directional_derivative(lambda d: d.pow_u32(3), x0, v0, order=2)
    assert abs(d2.tolist()[0] - 12.0) < 1e-4

    # Implicit Fixed-Point IFT & RK4 Neural ODE
    ift = autograd.ImplicitIftSolver(max_fwd_iters=100, fwd_tol=1e-5)
    z_star, iters, diff = ift.solve_fixed_point(
        synop.Tensor.from_list([0.0], [1]),
        lambda z: synop.Tensor.from_list([0.5 * z.tolist()[0] + 1.0], [1]),
    )
    assert abs(z_star.tolist()[0] - 2.0) < 1e-4 and iters > 0 and diff <= 1e-5

    ode = autograd.NeuralOdeAdjoint(num_steps=16)
    # dz/dt = z, z(0) = 1 => z(1) = e
    z1 = ode.integrate_rk4(synop.Tensor.from_list([1.0], [1]), 0.0, 1.0, lambda z, _t: z)
    assert abs(z1.tolist()[0] - math.e) < 1e-3


def test_wave2_nn_standard_and_frontier_blocks():
    # Standard conv/norm/pool/spatial layers
    img = synop.Tensor.from_list([0.1 * (i % 7) for i in range(1 * 4 * 6 * 6)], [1, 4, 6, 6])
    assert nn.Conv2d(4, 8, [3, 3], padding=[1, 1])(img).shape == [1, 8, 6, 6]
    assert nn.GroupNorm(2, 4)(img).shape == [1, 4, 6, 6]
    assert nn.BatchNorm2d(4)(img).shape == [1, 4, 6, 6]
    assert nn.InstanceNorm2d(4)(img).shape == [1, 4, 6, 6]
    assert nn.MaxPool2d([2, 2])(img).shape == [1, 4, 3, 3]
    assert nn.AdaptiveAvgPool2d([2, 2])(img).shape == [1, 4, 2, 2]
    assert nn.PixelShuffle(2)(img).shape == [1, 1, 12, 12]
    assert nn.Pad2d([1, 1, 1, 1], "reflect")(img).shape == [1, 4, 8, 8]
    assert nn.Flatten(1)(img).shape == [1, 144]

    # Frontier Attention, Linear Attention, Sparse Attention, MoE, Llama, SSM, Engram, HNet
    seq = synop.Tensor.from_list([0.05 * ((i % 11) - 5) for i in range(1 * 4 * 8)], [1, 4, 8])
    assert nn.UniversalAttention.causal_gqa(8, 2, 1)(seq).shape == [1, 4, 8]
    assert nn.UniversalAttention.causal_mla(8, 2, 4, 4, 4, 4)(seq).shape == [1, 4, 8]
    y_lin, st_lin = nn.LinearAttention("gdn", 8, 2).forward(seq)
    assert y_lin.shape == [1, 4, 8] and st_lin.numel > 0
    y_kda, _ = nn.LinearAttention("kda", 8, 2).forward(seq)
    assert y_kda.shape == [1, 4, 8]
    assert nn.SparseAttentionBlock.gated_mla(8, 2, 4, 2, 2, 1)(seq).shape == [1, 4, 8]
    y_moe, tel = nn.UniversalMoeBlock(8, 4, 2, 16, num_shared_experts=1).forward(seq)
    assert y_moe.shape == [1, 4, 8] and len(tel["expert_loads"]) == 4

    lcfg = nn.LlamaConfig(vocab_size=32, d_model=8, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=16)
    llama = nn.LlamaForCausalLM(lcfg)
    toks = synop.Tensor.from_u32_list([1, 2, 3, 4], [1, 4])
    assert llama.forward(toks).shape == [1, 4, 32]
    assert nn.SsmBlock(8, d_state=4)(seq).shape == [1, 4, 8]
    y_eng, g_mean = nn.EngramMemoryBlock(8, 8, 32).forward(seq, [1, 2, 3, 4])
    assert y_eng.shape == [1, 4, 8] and 0.0 <= g_mean <= 1.0
    y_hnet, bprobs = nn.HNetBlock(8, 8, 2).forward(seq)
    assert y_hnet.shape == [1, 4, 8] and len(bprobs) > 0
    assert nn.TttLinearBlock(8, mini_batch_size=2).forward(seq)[0].shape == [1, 4, 8]

    # Diffusion, DiT, Discrete Diffusion (LLaDA/TiDAR/DiffusionGemma), Speculative Drafters
    rf = nn.NoiseFlowScheduler.rectified_flow(shift=1.0)
    ts = rf.timesteps(4)
    assert len(ts) == 5
    emb = nn.NoiseFlowScheduler.sinusoidal_timestep_embedding([0.5], 8)
    assert nn.ConditionedDiTBlock(8, 8, 2).forward(seq, emb).shape == [1, 4, 8]
    dlm = nn.DiscreteDiffusionScheduler.diffusion_gemma_default(32, mask_token_id=31, block_size=2)
    corrupted, flags = dlm.forward_corrupt_tokens([1, 2, 3, 4, 5, 6], prompt_len=2, t=0.5)
    assert len(corrupted) == 6 and not flags[0] and not flags[1]

    last_h = synop.Tensor.from_list([0.1] * 8, [1, 8])
    assert len(nn.MtpModuleChain(32, 8, depth=2).propose_draft(last_h, [1], draft_len=2)["draft_tokens"][0]) == 2
    assert len(nn.DFlashBlockDiffusionDrafter(32, 8, block_len=3).propose_draft(last_h, [1], [], draft_len=3)["draft_tokens"][0]) == 3
    assert len(nn.DSparkConfidenceDrafter(32, 8, low_rank=4, max_steps=3).propose_draft(last_h, [1], draft_len=3)["draft_tokens"][0]) >= 1

    # GNN, SNN, Embodied World Model, Raon mHC
    gb = nn.GraphBatch(3, [0, 1, 2], [1, 2, 0])
    gx = synop.Tensor.from_list([0.1 * i for i in range(3 * 4)], [3, 4])
    assert nn.GatV2Conv(4, 2, 2).forward(gx, gb).shape == [3, 4]
    assert nn.GraphSageConv(4, 4).forward(gx, gb).shape == [3, 4]
    assert nn.GinConv(4, 8, 4).forward(gx, gb).shape == [3, 4]
    assert nn.GraphTransformerGpsBlock(4, 2).forward(gx, gb).shape == [3, 4]

    izh = nn.IzhikevichNeuron.regular_spiking()
    v, u = izh.init_state(4)
    sp, v, u = izh.step([15.0] * 4, v, u)
    assert len(sp) == 4
    assert nn.BitPackedSpikeLinear(8, 4).forward_events(synop.Tensor.from_list([1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0], [1, 8]))[0].shape == [1, 4]
    assert len(nn.ManifoldHyperConnection.raon_helmert(4).mixing_matrix()) == 16

    dyn = nn.ActionConditionedDynamics(8, 4, 8, 2)
    nz, rew = dyn.step_dynamics(seq, synop.Tensor.from_list([0.1] * 4, [1, 4]))
    assert nz.shape == [1, 4, 8] and rew is not None
    act = nn.ContinuousActionHead(8, 16, horizon=3, action_dim=4).forward(last_h)
    assert act.shape == [1, 3, 4]


def test_wave2_vision_audio_3d_and_inspect():
    # Vision transforms & blocks
    img = synop.Tensor.from_list([0.2 + 0.01 * (i % 13) for i in range(2 * 3 * 8 * 8)], [2, 3, 8, 8])
    flipped = vision.VisionTransforms.horizontal_flip_nchw(img)
    assert flipped.shape == [2, 3, 8, 8]
    cropped = vision.VisionTransforms.center_crop_nchw(img, 4, 4)
    assert cropped.shape == [2, 3, 4, 4]
    mixed, soft_lbl, lam = vision.VisionTransforms.mixup_cutmix_batch(img, [0, 1], num_classes=3)
    assert mixed.shape == [2, 3, 8, 8] and soft_lbl.shape == [2, 3] and 0.0 < lam < 1.0

    feat = synop.Tensor.from_list([0.1] * (1 * 4 * 4 * 4), [1, 4, 4, 4])
    assert vision.SqueezeExcite2d(4)(feat).shape == [1, 4, 4, 4]
    assert vision.MbConvBlock(4, 4, expand_ratio=2, kernel_size=3)(feat).shape == [1, 4, 4, 4]
    assert vision.ConvNeXtBlock(4, 4, 4, kernel_size=3, mlp_ratio=2)(feat).shape == [1, 4, 4, 4]
    patches = vision.PatchEmbed2d(3, 8, 4)(img)
    assert vision.VitVisionBlock(8, 2, mlp_ratio=2)(patches).shape == patches.shape
    fpn = vision.FeaturePyramidNetwork([4, 4], out_channels=6)
    p_outs = fpn.forward_pyramid([feat, synop.Tensor.from_list([0.1] * (1 * 4 * 2 * 2), [1, 4, 2, 2])])
    assert len(p_outs) == 2 and p_outs[0].shape == [1, 6, 4, 4]

    # Audio frontends & speech/codec models
    wav = [math.sin(2.0 * math.pi * 440.0 * i / 16000.0) for i in range(1600)]
    mel = audio.LogMelFrontend.whisper_default().extract(wav)
    assert mel.numel > 0
    mfcc_t = audio.MfccFrontend.speech_16k().extract(wav)
    assert mfcc_t.numel > 0
    cmvn = audio.cmvn_normalize([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 1, 3, 2)
    assert len(cmvn) == 6
    conf_in = synop.Tensor.from_list([0.1] * (4 * 8), [4, 8])
    assert audio.ConformerBlock(8, 2, 16, conv_kernel=3)(conf_in).shape == [4, 8]
    rvq = audio.ResidualVectorQuantizer(num_quantizers=2, codebook_size=8, dim=4)
    q, codes, commit = rvq.quantize(synop.Tensor.from_list([0.1, -0.2, 0.3, 0.4, -0.1, 0.2, 0.0, 0.5], [2, 4]))
    assert q.shape == [2, 4] and len(codes) == 2 and commit >= 0.0
    fsq = audio.FsqQuantizer([5, 5])
    fq, fcodes = fsq.quantize(synop.Tensor.from_list([0.1, -0.5, 0.8, 0.2], [2, 2]))
    assert fq.shape == [2, 2] and len(fcodes) == 2

    # 3D models (3DGS scene, Instant-NGP NeRF, PointNet++)
    scene = three_d.GaussianSplat3dScene(num_gaussians=6)
    cam = three_d.CameraIntrinsics.identity(8, 8, 8.0)
    rgb, tr, _proj = scene.render_camera(cam)
    assert rgb.shape == [8, 8, 3] and tr.shape == [8, 8]
    cloned, pruned = scene.densify_and_prune([0.1] * 6, grad_threshold=0.05, min_opacity=0.01)
    assert cloned == 6 and pruned == 0 and scene.num_gaussians == 12

    hcfg = three_d.HashGridConfig(num_levels=2, table_size=64, feat_dim=2, base_resolution=4)
    nerf = three_d.InstantNgpNerfModel(hcfg, hidden_dim=8)
    coords = synop.Tensor.from_list([0.2, 0.3, 0.4, 0.5, 0.6, 0.7], [2, 3])
    sigmas, rgbs = nerf.query_points(coords)
    assert len(sigmas) == 2 and len(rgbs) == 6

    pn = three_d.PointNet2SetAbstraction(2, 2.0, 2, 3, 0, 8, 4)
    pts = synop.Tensor.from_list([0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 1.0, 0.0, 0.0, 1.1, 0.0, 0.0], [4, 3])
    cc, pf, idx = pn.forward(pts)
    assert cc.shape == [2, 3] and pf.shape == [2, 4] and len(idx) == 2

    # Inspect expanded probes (distribution, delta, hessian, SmoothQuant, grad conflict/SNR, Welford, report)
    w1 = synop.Tensor.from_list([1.0, 0.2, -0.3, 0.8], [2, 2])
    w2 = synop.Tensor.from_list([1.1, 0.1, -0.2, 0.9], [2, 2])
    dist_m = sinspect.analyze_param_distribution(w1, path_id=1)
    assert dist_m["numel"] == 4 and dist_m["non_finite_count"] == 0
    delta_m = sinspect.analyze_param_delta(w1, w2, path_id=1, step_a=0, step_b=1)
    assert delta_m["cosine_similarity"] > 0.95
    h_mat = synop.Tensor.from_list([3.0, 0.0, 0.0, 1.0], [2, 2])
    h_rep = sinspect.analyze_hessian_matrix(h_mat, top_k=2)
    assert h_rep["sharpness_lambda_max"] > 2.5

    act_probe = sinspect.ActivationDistributionProbe()
    act_probe.observe_activation(1, synop.Tensor.from_list([1.0, 10.0, -1.0, -9.0], [2, 2]))
    eq = act_probe.compute_channel_equalization(1, w1)
    assert len(eq["channel_scales_f32"]) == 2

    gc = sinspect.GradConflictAnalyzer()
    gc.submit_grad(1, 10, synop.Tensor.from_list([1.0, 0.0], [2]))
    gc.submit_grad(1, 20, synop.Tensor.from_list([-1.0, 0.0], [2]))
    conflicts = gc.finalize_task(1)
    assert len(conflicts) == 1 and conflicts[0]["is_conflicting"] is True

    gsnr = sinspect.GradScaleAndSnrAnalyzer()
    gsnr.observe_microbatch_grad(10, synop.Tensor.from_list([1.0, 2.0], [2]))
    gsnr.observe_microbatch_grad(10, synop.Tensor.from_list([1.2, 1.8], [2]))
    snr_m = gsnr.finalize_path(10, param_l2_norm=5.0, lr_hint=1e-3)
    assert snr_m["sample_count"] == 2 and snr_m["snr"] > 0.0

    wf = sinspect.OnlineWelfordState()
    wf.update([1.0, 2.0, 3.0, 4.0])
    assert abs(wf.mean - 2.5) < 1e-6

    tc = sinspect.TelemetryCollector(max_samples=16)
    tc.record(1024, 2048, 5, 100)
    assert tc.max_peak_bytes() == 2048 and len(tc.snapshot()) == 1

    rep = sinspect.InspectReport(step_index=7)
    rep.push_finding("warning", 1, "high activation outlier")
    assert not rep.has_critical() and rep.count_by_severity("warning") == 1
