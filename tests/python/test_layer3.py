"""Layer 3 (`autograd`, `nn`, `vision`, `audio`, `three_d`, `inspect`) E2E Python tests."""

from __future__ import annotations

import math

import synop
from synop import audio, autograd, inspect, nn, three_d, vision


def _assert_close(a: list[float], b: list[float], tol: float = 1e-4) -> None:
    assert len(a) == len(b), f"len mismatch {len(a)} vs {len(b)}"
    for i, (x, y) in enumerate(zip(a, b)):
        assert math.isclose(x, y, rel_tol=tol, abs_tol=tol), f"idx {i}: {x} != {y}"


def test_autograd_tape_and_fused_adamw_reduces_loss() -> None:
    x = synop.Tensor.from_list([1.0, 2.0, -1.0, 0.5, 0.25, -0.5], [2, 3])
    target = synop.Tensor.from_list([2.0, -1.0, 0.5, 1.5], [2, 2])
    layer = nn.Linear(3, 2, bias=True, seed=123)
    w = layer.weight
    b = layer.bias
    assert b is not None

    opt = autograd.AdamW([w, b], lr=0.05, weight_decay=0.0)
    sched = autograd.CosineWarmupScheduler(base_lr=0.05, min_lr=0.005, warmup_steps=2, total_steps=10)
    assert math.isclose(sched.lr_at(0), 0.025, rel_tol=1e-5)
    assert math.isclose(sched.lr_at(10), 0.005, rel_tol=1e-5)

    losses: list[float] = []
    for step in range(8):
        opt.set_lr(sched.lr_at(step))
        layer.set_weight(w)
        layer.set_bias(b)
        tape = autograd.Tape()
        tx = tape.leaf(x, requires_grad=False)
        ty, leaves = layer.forward_train(tape, tx)
        loss, loss_id = tape.mse_loss(ty, target)
        losses.append(loss)
        grads = tape.backward_from_loss(loss_id)
        gw = grads.get(leaves[0])
        gb = grads.get(leaves[1])
        assert gw is not None and gb is not None
        norm, clipped = autograd.clip_grad_norm([gw, gb], max_norm=10.0)
        assert norm > 0.0
        w, b = opt.step([w, b], clipped)

    assert opt.step_count == 8
    assert losses[-1] < losses[0], f"expected loss decrease: {losses[0]} -> {losses[-1]}"


def test_nn_layers_quantize_raon_helmert_and_snn() -> None:
    # Linear + RmsNorm + Embedding + BlockQuantized inference
    emb = nn.Embedding(16, 32, seed=7)
    h = emb.forward([1, 5, 9])
    assert h.shape == [3, 32]

    norm = nn.RmsNorm(32, eps=1e-5)
    hn = norm.forward(h)
    assert hn.shape == [3, 32]

    lin = nn.Linear(32, 8, bias=False, seed=11)
    y_fp32 = lin.forward(hn)
    lin_q = lin.quantize_block(synop.QuantScheme.from_name("gguf_q8_0"))
    y_q8 = lin_q.forward(hn)
    assert y_q8.shape == y_fp32.shape
    max_diff = max(abs(a - b) for a, b in zip(y_fp32.tolist(), y_q8.tolist()))
    assert max_diff < 0.05

    # KRAFTON Raon closed-form Helmert radial Birkhoff polytope projector (n = 4)
    raon = nn.RaonHelmertRadialProjector(num_branches=4, eta=0.0)
    assert raon.method_name == "mhc_raon_helmert_radial"
    assert raon.param_len == 9
    z = [0.17, -0.08, 0.34, -0.07, 0.01, 0.54, 0.19, -0.18, -0.06]
    det = raon.project_detailed(z)
    h_mat = det["H"]
    assert len(h_mat) == 16
    assert all(v > 0.0 for v in h_mat)
    # Every row sum and col sum must be strictly 1.0 (exact doubly stochastic, zero iterations!)
    for i in range(4):
        row_sum = sum(h_mat[i * 4 + j] for j in range(4))
        col_sum = sum(h_mat[j * 4 + i] for j in range(4))
        assert math.isclose(row_sum, 1.0, abs_tol=1e-5)
        assert math.isclose(col_sum, 1.0, abs_tol=1e-5)

    # Sinkhorn-Knopp projector
    sk = nn.SinkhornKnoppProjector(num_branches=4, iters=30)
    h_sk = sk.project([0.1 * i for i in range(16)])
    assert math.isclose(sum(h_sk[:4]), 1.0, abs_tol=1e-4)

    # SNN PlifNeuron temporal step
    plif = nn.PlifNeuron(4, init_beta=0.8, threshold=1.0, surrogate="fast_sigmoid", reset_mode="soft")
    x_step = synop.Tensor.from_list([1.5, 0.2, 2.0, 0.0], [1, 4])
    v0 = synop.Tensor.zeros([1, 4])
    spikes, v1, _ = plif.step(x_step, v0)
    _assert_close(spikes.tolist(), [1.0, 0.0, 1.0, 0.0])
    assert v1.shape == [1, 4]


def test_vision_ops_detection_and_swin_windows() -> None:
    boxes = [[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0], [50.0, 50.0, 60.0, 60.0]]
    iou = vision.box_iou_matrix(boxes, boxes)
    assert math.isclose(iou[0][0], 1.0, abs_tol=1e-5)
    assert iou[0][1] > 0.6 and iou[0][2] == 0.0

    keep = vision.nms_2d(boxes, [0.9, 0.8, 0.7], iou_threshold=0.5)
    assert keep == [0, 2]
    assert math.isclose(vision.giou_loss_boxes(boxes, boxes), 0.0, abs_tol=1e-5)

    # Swin window partition -> reverse exact round-trip
    x = synop.Tensor.from_list([float(i) for i in range(1 * 4 * 4 * 2)], [1, 4, 4, 2])
    wins = vision.window_partition_2d(x, window_size=2)
    assert wins.shape == [4, 4, 2]
    restored = vision.window_reverse_2d(wins, batch=1, height=4, width=4, channels=2, window_size=2)
    _assert_close(restored.tolist(), x.tolist(), tol=1e-6)

    # RoIAlign2D smoke
    feat = synop.Tensor.from_list([float(i + 1) for i in range(1 * 1 * 4 * 4)], [1, 1, 4, 4])
    rois = synop.Tensor.from_list([0.0, 0.0, 0.0, 4.0, 4.0], [1, 5])
    pooled = vision.roi_align_2d(feat, rois, pooled_h=2, pooled_w=2, spatial_scale=1.0)
    assert pooled.shape == [1, 1, 2, 2]


def test_audio_dsp_stft_mfcc_mulaw_and_rnnt() -> None:
    # Sine wave STFT -> ISTFT round-trip
    sr = 16000.0
    sig = [math.sin(2.0 * math.pi * 440.0 * i / sr) for i in range(1024)]
    nf, nb, re, im = audio.stft(sig, n_fft=256, hop_length=64, window="hann")
    assert nb == 129 and nf > 1
    recon = audio.istft(re, im, nf, n_fft=256, hop_length=64, window="hann")
    assert len(recon) == len(sig)
    # Interior region (away from boundary window taper) matches original waveform closely
    interior_err = max(abs(a - b) for a, b in zip(sig[256:-256], recon[256:-256]))
    assert interior_err < 1e-4

    # MFCC + deltas
    feats, mfcc_frames = audio.mfcc(sig, sample_rate=sr, n_fft=256, hop_length=128, n_mels=24, n_mfcc=13)
    assert mfcc_frames > 0 and len(feats) == mfcc_frames * 13
    deltas = audio.compute_deltas(feats, mfcc_frames, 13, win_length=5)
    assert len(deltas) == len(feats)

    # Mu-Law companding round-trip
    codes = audio.mu_law_encode([-0.5, 0.0, 0.5], quantization_channels=256)
    decoded = audio.mu_law_decode(codes, quantization_channels=256)
    _assert_close(decoded, [-0.5, 0.0, 0.5], tol=0.03)

    # Warp-RNNT loss + gradient
    logits = synop.Tensor.zeros([1, 3, 3, 4])  # [B=1, T=3, U=2+1, V=4]
    loss, grad = audio.rnnt_loss_fwd_bwd(logits, targets=[1, 2], logit_lens=[3], target_lens=[2], blank_id=0)
    assert loss > 0.0 and math.isfinite(loss)
    assert grad.shape == [1, 3, 3, 4]


def test_three_d_gaussian_splatting_hashgrid_and_nerf() -> None:
    cam = three_d.CameraIntrinsics.identity(width=8, height=8, focal=8.0)
    proj = three_d.gaussian_3d_project_splats(
        means3d=[0.0, 0.0, 2.0],
        log_scales=[-1.0, -1.0, -1.0],
        quats_wxyz=[1.0, 0.0, 0.0, 0.0],
        sh_dc=[1.0, 0.0, 0.0],
        opacity_logits=[2.0],
        cam=cam,
    )
    assert proj.count == 1
    m2 = synop.Tensor.from_list(proj.means2d, [1, 2])
    cn = synop.Tensor.from_list(proj.conics, [1, 3])
    col = synop.Tensor.from_list(proj.colors, [1, 3])
    op = synop.Tensor.from_list(proj.opacities, [1])
    img, trans = three_d.gaussian_splat_rasterize_fwd(m2, cn, col, op, height=8, width=8)
    assert img.shape == [8, 8, 3]
    assert trans.shape == [8, 8]
    # Center pixel (4, 4) should be partially opaque (transmittance < 1.0)
    assert trans.tolist()[4 * 8 + 4] < 0.9

    # Instant-NGP HashGrid fwd & bwd
    cfg = three_d.HashGridConfig(num_levels=2, table_size=64, feat_dim=2, base_resolution=4, per_level_scale=2.0)
    coords = synop.Tensor.from_list([0.25, 0.5, 0.75, 0.1, 0.2, 0.3], [2, 3])
    table = synop.Tensor.ones([2, 64, 2])
    enc = three_d.hash_grid_encode_fwd(coords, table, cfg)
    assert enc.shape == [2, 4]
    _assert_close(enc.tolist(), [1.0] * 8, tol=1e-5)
    d_table = three_d.hash_grid_encode_bwd(coords, synop.Tensor.ones([2, 4]), cfg)
    assert d_table.shape == [2, 64, 2]

    # NeRF volume rendering
    sigmas = synop.Tensor.from_list([1.0, 2.0, 0.5, 1.5], [2, 2])
    rgbs = synop.Tensor.from_list([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0], [2, 2, 3])
    deltas = synop.Tensor.from_list([0.5, 0.5, 0.5, 0.5], [2, 2])
    z_vals = synop.Tensor.from_list([1.0, 1.5, 1.0, 1.5], [2, 2])
    rgb, depth, acc, weights = three_d.nerf_volume_render_fwd(sigmas, rgbs, deltas, z_vals, n_rays=2, n_samples=2)
    assert rgb.shape == [2, 3] and depth.shape == [2] and acc.shape == [2] and weights.shape == [2, 2]


def test_inspect_spectral_cka_quant_forensics_and_domain_probes() -> None:
    w = synop.Tensor.from_list([2.0, 0.1, -0.2, 0.1, 1.5, 0.3, -0.2, 0.3, 1.0], [3, 3])
    assert inspect.scan_non_finite(w) == (0, 0)

    spec = inspect.analyze_param_spectral(w, path_id=7)
    assert spec["path_id"] == 7
    assert spec["sigma_max"] >= spec["sigma_min"] > 0.0
    assert spec["stable_rank"] >= 1.0

    # Linear CKA is invariant to isotropic scaling: CKA(X, 3*X) == 1.0
    x = synop.Tensor.from_list([1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 2.5, -2.0], [4, 2])
    x3 = synop.Tensor.from_list([v * 3.0 for v in x.tolist()], [4, 2])
    assert math.isclose(inspect.linear_cka(x, x3), 1.0, abs_tol=1e-5)
    assert inspect.orthogonal_procrustes(x, x) < 1e-5

    # N-Shadow QuantSensitivityForensics across Q8_0 and Q4_0
    q8 = synop.QuantScheme.from_name("gguf_q8_0")
    q4 = synop.QuantScheme.from_name("gguf_q4_0")
    qf = inspect.QuantSensitivityForensics([q8, q4], synop.float32, min_safe_sqnr_db=20.0)
    sample = synop.Tensor.from_list([math.sin(i * 0.1) for i in range(64)], [64])
    qf.observe(path_id=1, clean_tensor=sample)
    m_q8 = qf.metrics_for(1, q8)
    m_q4 = qf.metrics_for(1, q4)
    assert m_q8 is not None and m_q4 is not None
    assert m_q8["sqnr_db"] > m_q4["sqnr_db"]
    report = qf.recommend_precision_map(min_safe_sqnr_db=20.0, report_epoch=3)
    assert report["report_epoch"] == 3
    assert len(report["recommendations"]) == 1

    # Domain forensics (Attention, MoE, SNN)
    attn = synop.Tensor.from_list([0.9, 0.1, 0.8, 0.2], [1, 2, 2])
    af = inspect.analyze_attention_weights(attn)
    assert math.isclose(af["sink_token_mass_pos0"], 0.85, abs_tol=1e-5)

    moe = inspect.analyze_moe_routing([100, 100, 100, 0])
    assert moe["dead_expert_count"] == 1 and moe["num_experts"] == 4

    spikes = synop.Tensor.from_list([1.0, 0.0, 1.0, 0.0, 0.0, 1.0], [3, 2])
    sf = inspect.analyze_spike_rates(spikes)
    assert math.isclose(sf["mean_firing_rate"], 0.5, abs_tol=1e-5)
