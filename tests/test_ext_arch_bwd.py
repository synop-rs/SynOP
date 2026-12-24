"""CPU & CUDA Autograd parity tests for Extended Architecture Backward Kernels (9 ops):
adaln_zero_bwd, mrope_3d_bwd, roi_align_2d_bwd, causal_conv3d_bwd, patchify_3d_bwd,
conformer_conv_module_bwd, ctc_loss_bwd, gnn_segment_softmax_bwd, fno2d_spectral_conv_bwd.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
import synop


def _to_s(t: torch.Tensor, device: str) -> synop.Tensor:
    return synop.from_dlpack(t.detach().contiguous().cuda() if device == "cuda" else t.detach().contiguous().cpu())


def _to_t(t: synop.Tensor) -> torch.Tensor:
    return torch.from_dlpack(t).cpu()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_ext_arch_backward_suite(device: str):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    torch.manual_seed(123)

    # 1. AdaLN-Zero Backward (with gate & broadcast cond)
    x = torch.randn(16, 64, requires_grad=True)
    sh = torch.randn(1, 64, requires_grad=True)
    sc = torch.randn(1, 64, requires_grad=True)
    gt = torch.randn(1, 64, requires_grad=True)
    rs = torch.randn(16, 64)
    go = torch.randn(16, 64)
    y_ref = rs + gt * (F.layer_norm(x, (64,), eps=1e-6) * (1.0 + sc) + sh)
    dx_r, dsh_r, dsc_r, dgt_r = torch.autograd.grad(y_ref, (x, sh, sc, gt), go)
    dx, dsh, dsc, dgt = synop.adaln_zero_bwd(
        _to_s(go, device), _to_s(x, device), _to_s(sh, device), _to_s(sc, device), _to_s(gt, device), 1e-6
    )
    torch.testing.assert_close(_to_t(dx), dx_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(_to_t(dsh), dsh_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(_to_t(dsc), dsc_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(_to_t(dgt), dgt_r, atol=1e-4, rtol=1e-4)

    # 2. 3D mRoPE Backward (exact orthogonal adjoint: mrope_bwd(mrope(x)) == x)
    xm = torch.randn(2, 4, 16, 24)
    pt = torch.arange(16, dtype=torch.float32).unsqueeze(0).expand(2, -1).contiguous()
    ph = (pt * 0.5).contiguous()
    pw = (pt * 0.25).contiguous()
    ym = synop.mrope_3d(_to_s(xm, device), _to_s(pt, device), _to_s(ph, device), _to_s(pw, device), 10000.0)
    dxm = _to_t(synop.mrope_3d_bwd(ym, _to_s(pt, device), _to_s(ph, device), _to_s(pw, device), 10000.0))
    torch.testing.assert_close(dxm, xm, atol=1e-5, rtol=1e-5)

    # 3. RoIAlign 2D Backward (dot-product adjoint test: <roi_align(x), g> == <x, roi_align_bwd(g)>)
    feat = torch.randn(2, 4, 8, 8)
    rois = torch.tensor([[0.0, 1.0, 1.0, 5.0, 5.0], [1.0, 0.5, 2.0, 6.5, 7.0]], dtype=torch.float32)
    go_roi = torch.randn(2, 4, 3, 3)
    y_roi = _to_t(synop.roi_align_2d(_to_s(feat, device), _to_s(rois, device), 3, 3, 1.0, 2))
    dx_roi = _to_t(synop.roi_align_2d_bwd(_to_s(go_roi, device), _to_s(rois, device), 2, 4, 8, 8, 1.0, 2))
    lhs = (y_roi * go_roi).sum().item()
    rhs = (feat * dx_roi).sum().item()
    assert abs(lhs - rhs) < 1e-4, f"RoIAlign adjoint mismatch: {lhs} vs {rhs}"

    # 4. Causal Conv3d Backward
    xv = torch.randn(1, 3, 4, 6, 6, requires_grad=True)
    wv = torch.randn(5, 3, 3, 3, 3, requires_grad=True)
    bv = torch.randn(5, requires_grad=True)
    yv_ref = F.conv3d(F.pad(xv, (1, 1, 1, 1, 2, 0)), wv, bv)
    go_v = torch.randn_like(yv_ref)
    dxv_r, dwv_r, dbv_r = torch.autograd.grad(yv_ref, (xv, wv, bv), go_v)
    dxv, dwv, dbv = synop.causal_conv3d_bwd(
        _to_s(go_v, device), _to_s(xv, device), _to_s(wv, device), True, (1, 1, 1), (1, 1)
    )
    torch.testing.assert_close(_to_t(dxv), dxv_r, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(_to_t(dwv), dwv_r, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(_to_t(dbv), dbv_r, atol=2e-3, rtol=2e-3)

    # 5. Patchify 3D Backward
    xp = torch.randn(2, 3, 4, 8, 8)
    toks = synop.patchify_3d(_to_s(xp, device), 2, 2, 2)
    dxp = _to_t(synop.patchify_3d_bwd(toks, 4, 8, 8, 2, 2, 2))
    torch.testing.assert_close(dxp, xp, atol=1e-6, rtol=1e-6)

    # 6. Conformer Conv Module Backward
    xc = torch.randn(2, 12, 16, requires_grad=True)
    p1 = (torch.randn(32, 16) * 0.1).requires_grad_(True)
    dw = (torch.randn(16, 5) * 0.1).requires_grad_(True)
    p2 = (torch.randn(16, 16) * 0.1).requires_grad_(True)
    h1 = F.glu(F.linear(xc, p1), dim=-1).transpose(1, 2)
    hdw = F.conv1d(h1, dw.unsqueeze(1), padding=2, groups=16).transpose(1, 2)
    yc_ref = F.linear(F.silu(hdw), p2)
    go_c = torch.randn_like(yc_ref)
    dxc_r, dp1_r, ddw_r, dp2_r = torch.autograd.grad(yc_ref, (xc, p1, dw, p2), go_c)
    dxc, dp1, ddw, dp2 = synop.conformer_conv_module_bwd(
        _to_s(go_c, device), _to_s(xc, device), _to_s(p1, device), _to_s(dw, device), _to_s(p2, device)
    )
    torch.testing.assert_close(_to_t(dxc), dxc_r, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(_to_t(dp1), dp1_r, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(_to_t(ddw), ddw_r, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(_to_t(dp2), dp2_r, atol=2e-3, rtol=2e-3)

    # 7. CTC Loss Backward
    logits_ctc = torch.randn(12, 2, 8, requires_grad=True)
    lp = F.log_softmax(logits_ctc, dim=-1)
    lp.retain_grad()
    targets = torch.tensor([[1, 2, 3, 0], [2, 2, 4, 0]], dtype=torch.int32)
    in_lens = torch.tensor([12, 10], dtype=torch.int32)
    tg_lens = torch.tensor([3, 3], dtype=torch.int32)
    loss_ref = F.ctc_loss(lp, targets[:, :3], in_lens, tg_lens, blank=0, reduction="none")
    loss_ref.sum().backward()
    loss_s, dlp_s = synop.ctc_loss_bwd(
        _to_s(lp, device), _to_s(targets, device), _to_s(in_lens, device), _to_s(tg_lens, device), 0
    )
    torch.testing.assert_close(_to_t(loss_s), loss_ref.detach(), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(_to_t(dlp_s), lp.grad, atol=1e-3, rtol=1e-3)

    # 8. GNN Segment Softmax Backward
    src = torch.randn(32, requires_grad=True)
    seg_idx = torch.randint(0, 6, (32,), dtype=torch.int32)
    y_seg_t = torch.zeros_like(src)
    for s in range(6):
        mask = seg_idx == s
        if mask.any():
            y_seg_t = y_seg_t + torch.where(mask, torch.softmax(torch.where(mask, src, torch.tensor(-1e9)), dim=0), torch.tensor(0.0))
    go_seg = torch.randn(32)
    (dsrc_r,) = torch.autograd.grad(y_seg_t, (src,), go_seg)
    y_seg_s = synop.gnn_segment_softmax(_to_s(src, device), _to_s(seg_idx, device), 6)
    dsrc_s = _to_t(synop.gnn_segment_softmax_bwd(_to_s(go_seg, device), y_seg_s, _to_s(seg_idx, device), 6))
    torch.testing.assert_close(dsrc_s, dsrc_r, atol=1e-5, rtol=1e-5)

    # 9. FNO2D Spectral Conv Backward
    xf = torch.randn(2, 4, 8, 8, requires_grad=True)
    wr = (torch.randn(3, 4, 4, 4) * 0.2).requires_grad_(True)
    wi = (torch.randn(3, 4, 4, 4) * 0.2).requires_grad_(True)
    x_ft = torch.fft.rfft2(xf)
    out_ft = torch.zeros(2, 3, 8, 5, dtype=torch.complex64)
    out_ft[:, :, :4, :4] = torch.einsum("bixy,oixy->boxy", x_ft[:, :, :4, :4], torch.complex(wr, wi))
    yf_ref = torch.fft.irfft2(out_ft, s=(8, 8))
    go_f = torch.randn_like(yf_ref)
    dxf_r, dwr_r, dwi_r = torch.autograd.grad(yf_ref, (xf, wr, wi), go_f)
    dxf, dwr, dwi = synop.fno2d_spectral_conv_bwd(_to_s(go_f, device), _to_s(xf, device), _to_s(wr, device), _to_s(wi, device))
    torch.testing.assert_close(_to_t(dxf), dxf_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(_to_t(dwr), dwr_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(_to_t(dwi), dwi_r, atol=1e-4, rtol=1e-4)

    # 10. GLA Backward
    B, H, T, Dk, Dv = 2, 2, 10, 12, 10
    qg = (torch.randn(B, H, T, Dk) * 0.2).requires_grad_(True)
    kg = (torch.randn(B, H, T, Dk) * 0.2).requires_grad_(True)
    vg = (torch.randn(B, H, T, Dv) * 0.2).requires_grad_(True)
    gg = torch.sigmoid(torch.randn(B, H, T, Dk)).detach().requires_grad_(True)
    S = torch.zeros(B, H, Dk, Dv)
    outs = []
    for t in range(T):
        S = S * gg[:, :, t].unsqueeze(-1) + torch.einsum("bhi,bhj->bhij", kg[:, :, t], vg[:, :, t])
        outs.append(torch.einsum("bhi,bhij->bhj", qg[:, :, t], S))
    og_ref = torch.stack(outs, dim=2)
    go_g = torch.randn_like(og_ref)
    dqg_r, dkg_r, dvg_r, dgg_r = torch.autograd.grad(og_ref, (qg, kg, vg, gg), go_g)
    dqg, dkg, dvg, dgg = synop.gla_bwd(_to_s(go_g, device), _to_s(qg, device), _to_s(kg, device), _to_s(vg, device), _to_s(gg, device))
    torch.testing.assert_close(_to_t(dqg), dqg_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(_to_t(dkg), dkg_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(_to_t(dvg), dvg_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(_to_t(dgg), dgg_r, atol=1e-4, rtol=1e-4)

    # 11. Gated DeltaNet Backward
    qd = (torch.randn(B, H, T, Dk) * 0.2).requires_grad_(True)
    kd = F.normalize(torch.randn(B, H, T, Dk), dim=-1).detach().requires_grad_(True)
    vd = (torch.randn(B, H, T, Dv) * 0.2).requires_grad_(True)
    ad = torch.sigmoid(torch.randn(B, H, T)).detach().requires_grad_(True)
    bd = torch.sigmoid(torch.randn(B, H, T)).detach().requires_grad_(True)
    S = torch.zeros(B, H, Dk, Dv)
    outs = []
    for t in range(T):
        S = S * ad[:, :, t].view(B, H, 1, 1)
        ks = torch.einsum("bhi,bhij->bhj", kd[:, :, t], S)
        delta = bd[:, :, t].unsqueeze(-1) * (vd[:, :, t] - ks)
        S = S + torch.einsum("bhi,bhj->bhij", kd[:, :, t], delta)
        outs.append(torch.einsum("bhi,bhij->bhj", qd[:, :, t], S))
    od_ref = torch.stack(outs, dim=2)
    go_d = torch.randn_like(od_ref)
    dqd_r, dkd_r, dvd_r, dad_r, dbd_r = torch.autograd.grad(od_ref, (qd, kd, vd, ad, bd), go_d)
    dqd, dkd, dvd, dad, dbd = synop.gated_deltanet_bwd(
        _to_s(go_d, device), _to_s(qd, device), _to_s(kd, device), _to_s(vd, device), _to_s(ad, device), _to_s(bd, device)
    )
    torch.testing.assert_close(_to_t(dqd), dqd_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(_to_t(dkd), dkd_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(_to_t(dvd), dvd_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(_to_t(dad), dad_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(_to_t(dbd), dbd_r, atol=1e-4, rtol=1e-4)

    # 12. Mamba-2 SSD Backward
    Bm, Hm, Gm, Tm, Pm, Nm = 2, 4, 2, 10, 8, 8
    xm = (torch.randn(Bm, Hm, Tm, Pm) * 0.2).requires_grad_(True)
    dtm = (F.softplus(torch.randn(Bm, Hm, Tm)) * 0.1).detach().requires_grad_(True)
    am = (-torch.rand(Hm) - 0.2).detach().requires_grad_(True)
    bm = (torch.randn(Bm, Gm, Tm, Nm) * 0.2).requires_grad_(True)
    cm = (torch.randn(Bm, Gm, Tm, Nm) * 0.2).requires_grad_(True)
    dm = torch.randn(Hm, requires_grad=True)
    S = torch.zeros(Bm, Hm, Nm, Pm)
    outs = []
    for t in range(Tm):
        dec = torch.exp(dtm[:, :, t] * am.view(1, Hm)).view(Bm, Hm, 1, 1)
        b_e = bm[:, :, t].repeat_interleave(Hm // Gm, dim=1)
        c_e = cm[:, :, t].repeat_interleave(Hm // Gm, dim=1)
        S = S * dec + torch.einsum("bhn,bhp->bhnp", b_e, dtm[:, :, t].unsqueeze(-1) * xm[:, :, t])
        y = torch.einsum("bhn,bhnp->bhp", c_e, S) + dm.view(1, Hm, 1) * xm[:, :, t]
        outs.append(y)
    om_ref = torch.stack(outs, dim=2)
    go_m = torch.randn_like(om_ref)
    dxm_r, ddtm_r, dam_r, dbm_r, dcm_r, ddm_r = torch.autograd.grad(om_ref, (xm, dtm, am, bm, cm, dm), go_m)
    dxm, ddtm, dam, dbm, dcm, ddm = synop.mamba2_ssd_bwd(
        _to_s(go_m, device), _to_s(xm, device), _to_s(dtm, device), _to_s(am, device), _to_s(bm, device), _to_s(cm, device), _to_s(dm, device)
    )
    torch.testing.assert_close(_to_t(dxm), dxm_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(_to_t(ddtm), ddtm_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(_to_t(dam), dam_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(_to_t(dbm), dbm_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(_to_t(dcm), dcm_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(_to_t(ddm), ddm_r, atol=1e-4, rtol=1e-4)

    # 13. 2D NATTEN Backward (finite-difference / exact autograd parity)
    qn = (torch.randn(1, 2, 4, 4, 16) * 0.3).requires_grad_(True)
    kn = (torch.randn(1, 2, 4, 4, 16) * 0.3).requires_grad_(True)
    vn = (torch.randn(1, 2, 4, 4, 16) * 0.3).requires_grad_(True)
    sc_n = 1.0 / 4.0
    out_n = torch.zeros_like(qn)
    for y in range(4):
        for x_i in range(4):
            y0, y1 = max(0, y - 1), min(3, y + 1)
            x0, x1 = max(0, x_i - 1), min(3, x_i + 1)
            k_win = kn[:, :, y0 : y1 + 1, x0 : x1 + 1, :].reshape(1, 2, -1, 16)
            v_win = vn[:, :, y0 : y1 + 1, x0 : x1 + 1, :].reshape(1, 2, -1, 16)
            att = torch.softmax(torch.einsum("bhd,bhkd->bhk", qn[:, :, y, x_i], k_win) * sc_n, dim=-1)
            out_n[:, :, y, x_i] = torch.einsum("bhk,bhkd->bhd", att, v_win)
    go_n = torch.randn_like(out_n)
    dqn_r, dkn_r, dvn_r = torch.autograd.grad(out_n, (qn, kn, vn), go_n)
    on_s = synop.natten_2d(_to_s(qn, device), _to_s(kn, device), _to_s(vn, device), 3, sc_n)
    dqn, dkn, dvn = synop.natten_2d_bwd(_to_s(go_n, device), _to_s(qn, device), _to_s(kn, device), _to_s(vn, device), on_s, 3, sc_n)
    torch.testing.assert_close(_to_t(dqn), dqn_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(_to_t(dkn), dkn_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(_to_t(dvn), dvn_r, atol=1e-4, rtol=1e-4)

    # 14. 3D Video STA Backward
    qv = (torch.randn(1, 2, 3, 3, 3, 16) * 0.3).requires_grad_(True)
    kv = (torch.randn(1, 2, 3, 3, 3, 16) * 0.3).requires_grad_(True)
    vv = (torch.randn(1, 2, 3, 3, 3, 16) * 0.3).requires_grad_(True)
    out_v = torch.zeros_like(qv)
    for ti in range(3):
        for yi in range(3):
            for xi in range(3):
                t0, t1 = max(0, ti - 1), min(2, ti + 1)
                y0, y1 = max(0, yi - 1), min(2, yi + 1)
                x0, x1 = max(0, xi - 1), min(2, xi + 1)
                kw = kv[:, :, t0 : t1 + 1, y0 : y1 + 1, x0 : x1 + 1, :].reshape(1, 2, -1, 16)
                vw = vv[:, :, t0 : t1 + 1, y0 : y1 + 1, x0 : x1 + 1, :].reshape(1, 2, -1, 16)
                att = torch.softmax(torch.einsum("bhd,bhkd->bhk", qv[:, :, ti, yi, xi], kw) * sc_n, dim=-1)
                out_v[:, :, ti, yi, xi] = torch.einsum("bhk,bhkd->bhd", att, vw)
    go_sta = torch.randn_like(out_v)
    dqv_r, dkv_r, dvv_r = torch.autograd.grad(out_v, (qv, kv, vv), go_sta)
    ov_s = synop.video_sta_3d(_to_s(qv, device), _to_s(kv, device), _to_s(vv, device), 3, 3, 3, sc_n)
    dqv, dkv, dvv = synop.video_sta_3d_bwd(_to_s(go_sta, device), _to_s(qv, device), _to_s(kv, device), _to_s(vv, device), ov_s, 3, 3, 3, sc_n)
    torch.testing.assert_close(_to_t(dqv), dqv_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(_to_t(dkv), dkv_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(_to_t(dvv), dvv_r, atol=1e-4, rtol=1e-4)
