"""CPU & CUDA numerical parity tests for the Extended Architecture Suite:
Vision/SAM2-3/DINOv2-3, Video/World Models, Audio/Speech, 3D/GNN/FNO2D.
"""

from __future__ import annotations

import math
import pytest
import torch
import torch.nn.functional as F
import synop


def _to_synop(t: torch.Tensor, device: str) -> synop.Tensor:
    if device == "cuda":
        return synop.from_dlpack(t.contiguous().cuda())
    return synop.from_dlpack(t.contiguous().cpu())


def _to_torch(t: synop.Tensor) -> torch.Tensor:
    return torch.from_dlpack(t).cpu()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_ext_arch_suite(device: str):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    torch.manual_seed(42)

    # 1. RoIAlign 2D
    feat = torch.randn(2, 4, 8, 8, dtype=torch.float32)
    rois = torch.tensor(
        [
            [0.0, 1.0, 1.0, 5.0, 5.0],
            [1.0, 0.5, 2.0, 6.5, 7.0],
            [0.0, 2.0, 0.0, 7.0, 6.0],
        ],
        dtype=torch.float32,
    )
    y_roi = _to_torch(synop.roi_align_2d(_to_synop(feat, device), _to_synop(rois, device), 3, 3, 1.0, 2))
    assert y_roi.shape == (3, 4, 3, 3)
    assert torch.isfinite(y_roi).all()
    if device == "cuda":
        y_roi_cpu = _to_torch(synop.roi_align_2d(_to_synop(feat, "cpu"), _to_synop(rois, "cpu"), 3, 3, 1.0, 2))
        torch.testing.assert_close(y_roi, y_roi_cpu, atol=1e-4, rtol=1e-4)

    # 2. NMS 2D
    boxes = torch.tensor(
        [
            [0.0, 0.0, 10.0, 10.0],
            [1.0, 1.0, 10.0, 10.0],  # high IoU with box 0
            [50.0, 50.0, 60.0, 60.0],
        ],
        dtype=torch.float32,
    )
    scores = torch.tensor([0.9, 0.8, 0.7], dtype=torch.float32)
    keep = _to_torch(synop.nms_2d(_to_synop(boxes, device), _to_synop(scores, device), 0.5))
    assert keep.tolist() == [0, 2]

    # 3. SAM 2/3 Memory Attention (Cross-Attention via FA2)
    q_curr = torch.randn(2, 4, 16, 32, dtype=torch.float32)
    k_mem = torch.randn(2, 4, 48, 32, dtype=torch.float32)
    v_mem = torch.randn(2, 4, 48, 32, dtype=torch.float32)
    y_sam_mem = _to_torch(
        synop.sam_memory_attention(_to_synop(q_curr, device), _to_synop(k_mem, device), _to_synop(v_mem, device))
    )
    ref_sam_mem = F.scaled_dot_product_attention(q_curr, k_mem, v_mem)
    torch.testing.assert_close(y_sam_mem, ref_sam_mem, atol=2e-3, rtol=2e-3)

    # 4. SAM 2/3 Two-Way Attention (Prompt <-> Image)
    q_p = torch.randn(2, 4, 8, 32, dtype=torch.float32)
    k_img = torch.randn(2, 4, 32, 32, dtype=torch.float32)
    v_img = torch.randn(2, 4, 32, 32, dtype=torch.float32)
    qo, ko = synop.sam_two_way_attention(_to_synop(q_p, device), _to_synop(k_img, device), _to_synop(v_img, device))
    ref_qo = F.scaled_dot_product_attention(q_p, k_img, v_img)
    ref_ko = F.scaled_dot_product_attention(k_img, ref_qo, ref_qo)
    torch.testing.assert_close(_to_torch(qo), ref_qo, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(_to_torch(ko), ref_ko, atol=2e-3, rtol=2e-3)

    # 5. DINOv2/3 KoLeo Loss
    x_dino = torch.randn(16, 32, dtype=torch.float32)
    koleo = synop.dino_koleo_loss(_to_synop(x_dino, device), 1e-8)
    xn = F.normalize(x_dino, dim=-1)
    dots = xn @ xn.T
    dots.fill_diagonal_(-2.0)
    max_cos = dots.max(dim=-1).values
    min_dist = torch.clamp(2.0 - 2.0 * max_cos, min=0.0).sqrt()
    ref_koleo = (-torch.log(min_dist + 1e-8)).mean().item()
    assert abs(koleo - ref_koleo) < 1e-3, f"koleo={koleo} vs ref={ref_koleo}"

    # 6. DINOv2/3 Sinkhorn-Knopp
    logits = torch.randn(16, 32, dtype=torch.float32)
    q_sk = _to_torch(synop.dino_sinkhorn_knopp(_to_synop(logits, device), 0.1, 3))
    assert q_sk.shape == (16, 32)
    torch.testing.assert_close(q_sk.sum(dim=-1), torch.ones(16), atol=1e-3, rtol=1e-3)
    if device == "cuda":
        q_sk_cpu = _to_torch(synop.dino_sinkhorn_knopp(_to_synop(logits, "cpu"), 0.1, 3))
        torch.testing.assert_close(q_sk, q_sk_cpu, atol=1e-4, rtol=1e-4)

    # 7. Causal Conv3d
    x_vid = torch.randn(1, 3, 4, 6, 6, dtype=torch.float32)
    w_c3d = torch.randn(5, 3, 3, 3, 3, dtype=torch.float32)
    b_c3d = torch.randn(5, dtype=torch.float32)
    y_c3d = _to_torch(
        synop.causal_conv3d(
            _to_synop(x_vid, device), _to_synop(w_c3d, device), _to_synop(b_c3d, device), (1, 1, 1), (1, 1)
        )
    )
    x_vid_pad = F.pad(x_vid, (1, 1, 1, 1, 2, 0))
    ref_c3d = F.conv3d(x_vid_pad, w_c3d, b_c3d)
    torch.testing.assert_close(y_c3d, ref_c3d, atol=1e-3, rtol=1e-3)

    # 8. 3D Patchify & Unpatchify roundtrip
    x_p = torch.randn(2, 3, 4, 8, 8, dtype=torch.float32)
    toks = synop.patchify_3d(_to_synop(x_p, device), 2, 2, 2)
    assert tuple(toks.shape) == (2, 2 * 4 * 4, 3 * 8)
    rec = _to_torch(synop.unpatchify_3d(toks, 4, 8, 8, 2, 2, 2))
    torch.testing.assert_close(rec, x_p, atol=1e-6, rtol=1e-6)

    # 9. Video STA 3D
    q_v = torch.randn(1, 2, 3, 4, 4, 16, dtype=torch.float32)
    k_v = torch.randn(1, 2, 3, 4, 4, 16, dtype=torch.float32)
    v_v = torch.randn(1, 2, 3, 4, 4, 16, dtype=torch.float32)
    y_sta = _to_torch(
        synop.video_sta_3d(_to_synop(q_v, device), _to_synop(k_v, device), _to_synop(v_v, device), 3, 3, 3)
    )
    assert y_sta.shape == q_v.shape
    if device == "cuda":
        y_sta_cpu = _to_torch(
            synop.video_sta_3d(_to_synop(q_v, "cpu"), _to_synop(k_v, "cpu"), _to_synop(v_v, "cpu"), 3, 3, 3)
        )
        torch.testing.assert_close(y_sta, y_sta_cpu, atol=1e-4, rtol=1e-4)

    # 10. Conformer Conv Module
    x_cf = torch.randn(2, 16, 32, dtype=torch.float32)
    pw1 = torch.randn(64, 32, dtype=torch.float32) * 0.1
    dw = torch.randn(32, 5, dtype=torch.float32) * 0.1
    pw2 = torch.randn(32, 32, dtype=torch.float32) * 0.1
    y_cf = _to_torch(
        synop.conformer_conv_module(
            _to_synop(x_cf, device), _to_synop(pw1, device), _to_synop(dw, device), _to_synop(pw2, device)
        )
    )
    h1 = F.linear(x_cf, pw1)
    h_glu = F.glu(h1, dim=-1).transpose(1, 2)
    h_dw = F.conv1d(h_glu, dw.unsqueeze(1), padding=2, groups=32).transpose(1, 2)
    ref_cf = F.linear(F.silu(h_dw), pw2)
    torch.testing.assert_close(y_cf, ref_cf, atol=2e-3, rtol=2e-3)

    # 11. CTC Loss GPU
    T, B, V = 12, 2, 8
    logits_ctc = torch.randn(T, B, V, dtype=torch.float32)
    log_probs = F.log_softmax(logits_ctc, dim=-1)
    targets = torch.tensor([[1, 2, 3, 0], [2, 2, 4, 0]], dtype=torch.int32)
    in_lens = torch.tensor([12, 10], dtype=torch.int32)
    tg_lens = torch.tensor([3, 3], dtype=torch.int32)
    y_ctc = _to_torch(
        synop.ctc_loss_gpu(
            _to_synop(log_probs, device),
            _to_synop(targets, device),
            _to_synop(in_lens, device),
            _to_synop(tg_lens, device),
            0,
        )
    )
    ref_ctc = F.ctc_loss(log_probs, targets[:, :3], in_lens, tg_lens, blank=0, reduction="none")
    torch.testing.assert_close(y_ctc, ref_ctc, atol=1e-3, rtol=1e-3)

    # 12. 3D Farthest Point Sampling (FPS)
    pts = torch.randn(2, 64, 3, dtype=torch.float32)
    idx_fps = _to_torch(synop.fps_3d(_to_synop(pts, device), 16))
    assert idx_fps.shape == (2, 16)
    if device == "cuda":
        idx_fps_cpu = _to_torch(synop.fps_3d(_to_synop(pts, "cpu"), 16))
        assert idx_fps.tolist() == idx_fps_cpu.tolist()

    # 13. 3D Ball-Query
    q_pts = torch.randn(2, 12, 3, dtype=torch.float32)
    s_pts = torch.randn(2, 48, 3, dtype=torch.float32)
    bq = _to_torch(synop.ball_query_3d(_to_synop(q_pts, device), _to_synop(s_pts, device), 1.5, 8))
    assert bq.shape == (2, 12, 8)
    if device == "cuda":
        bq_cpu = _to_torch(synop.ball_query_3d(_to_synop(q_pts, "cpu"), _to_synop(s_pts, "cpu"), 1.5, 8))
        assert bq.tolist() == bq_cpu.tolist()

    # 14. GNN Segment Softmax
    src = torch.randn(32, dtype=torch.float32)
    seg_idx = torch.randint(0, 6, (32,), dtype=torch.int32)
    y_seg = _to_torch(synop.gnn_segment_softmax(_to_synop(src, device), _to_synop(seg_idx, device), 6))
    for s in range(6):
        mask = seg_idx == s
        if mask.any():
            torch.testing.assert_close(y_seg[mask], torch.softmax(src[mask], dim=0), atol=1e-5, rtol=1e-5)

    # 15. FNO2D Spectral Convolution
    x_fno = torch.randn(2, 4, 8, 8, dtype=torch.float32)
    w_re = torch.randn(3, 4, 4, 4, dtype=torch.float32) * 0.2
    w_im = torch.randn(3, 4, 4, 4, dtype=torch.float32) * 0.2
    y_fno = _to_torch(
        synop.fno2d_spectral_conv(_to_synop(x_fno, device), _to_synop(w_re, device), _to_synop(w_im, device))
    )
    x_ft = torch.fft.rfft2(x_fno)
    out_ft = torch.zeros(2, 3, 8, 5, dtype=torch.complex64)
    w_c = torch.complex(w_re, w_im)
    out_ft[:, :, :4, :4] = torch.einsum("bixy,oixy->boxy", x_ft[:, :, :4, :4], w_c)
    ref_fno = torch.fft.irfft2(out_ft, s=(8, 8))
    torch.testing.assert_close(y_fno, ref_fno, atol=1e-4, rtol=1e-4)
