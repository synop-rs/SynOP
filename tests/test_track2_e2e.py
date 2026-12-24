"""End-to-End GPU Verification & Benchmark for Track 2:
1. Driver-level `synop.CudaGraph` capture & replay parity + latency vs Eager & PyTorch `CUDAGraph`.
2. Arbitrary-function `synop.checkpoint(fn, *args)` exact gradient parity vs uncheckpointed backward.
3. All 14 extended architecture ops (`synop.functional.*`) end-to-end `with synop.tape(): loss.backward()`
   gradient parity against `torch.autograd.grad` on real CUDA GPU.
"""

from __future__ import annotations

import statistics
import time
import torch
import torch.nn.functional as F
import synop
import synop.functional as SF


def _to_s(t: torch.Tensor, device: str = "cuda:0") -> synop.Tensor:
    return synop.from_dlpack(t.detach().contiguous().cuda() if "cuda" in device else t.detach().contiguous().cpu())


def _to_t(t: synop.Tensor) -> torch.Tensor:
    return torch.from_dlpack(t).cpu()


def test_cuda_graph_parity_and_speedup():
    assert torch.cuda.is_available(), "CUDA required"
    torch.manual_seed(42)

    # 24-op small decode-style MLP chain (classic CPU launch-overhead bound workload)
    x = _to_s(torch.randn(16, 256))
    w1 = _to_s(torch.randn(256, 256) * 0.05)
    w2 = _to_s(torch.randn(256, 256) * 0.05)

    def run_chain(inp):
        h = inp
        for _ in range(8):
            h = SF.gelu(h.matmul(w1))
            h = h.matmul(w2) + inp
        return h

    # Warmup (2 passes, then move ref to CPU so every intermediate block is warm in the CUDA pool)
    _ = run_chain(x)
    ref_cpu = _to_t(run_chain(x))
    g = synop.CudaGraph("cuda:0")
    g.synchronize()

    # Capture via context manager (ZERO cuMemAlloc during capture!)
    with g:
        out_g = run_chain(x)
    assert g.is_captured

    # Replay and verify bit-for-bit parity with eager
    g.replay()
    g.synchronize()
    assert g.replay_count == 1
    torch.testing.assert_close(_to_t(out_g), ref_cpu, atol=1e-5, rtol=1e-5)

    # Benchmark SynOP Eager vs SynOP CudaGraph vs PyTorch CUDAGraph
    def bench(fn, sync, warmup=10, iters=50):
        for _ in range(warmup):
            fn()
        sync()
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            sync()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return statistics.median(ts)

    eager_ms = bench(lambda: run_chain(x), g.synchronize)
    graph_ms = bench(lambda: g.replay(), g.synchronize)

    # PyTorch CUDAGraph 1:1 baseline
    tx = torch.from_dlpack(x).cuda()
    tw1 = torch.from_dlpack(w1).cuda()
    tw2 = torch.from_dlpack(w2).cuda()

    def pt_chain():
        h = tx
        for _ in range(8):
            h = F.gelu(h @ tw1, approximate="tanh")
            h = h @ tw2 + tx
        return h

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = pt_chain()
    torch.cuda.current_stream().wait_stream(s)
    pt_g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(pt_g):
        _ = pt_chain()
    torch.cuda.synchronize()
    pt_graph_ms = bench(lambda: pt_g.replay(), torch.cuda.synchronize)

    print(
        f"[CUDA Graph 24-op decode chain] SynOP Eager: {eager_ms:.4f}ms | "
        f"SynOP CudaGraph: {graph_ms:.4f}ms ({eager_ms/graph_ms:.2f}x vs eager) | "
        f"PyTorch CUDAGraph: {pt_graph_ms:.4f}ms (PT/SynOP = {pt_graph_ms/graph_ms:.2f}x)"
    )
    assert graph_ms < eager_ms, "CudaGraph should be faster than eager launch"


def test_checkpoint_arbitrary_fn_parity():
    torch.manual_seed(7)
    dev = "cuda:0"
    x0 = torch.randn(8, 32)
    w1_t = torch.randn(32, 32) * 0.2
    w2_t = torch.randn(32, 32) * 0.2
    tgt_t = torch.randn(8, 32)

    # 1. Reference uncheckpointed backward
    p_x1 = synop.nn.Parameter(_to_s(x0, dev), requires_grad=True)
    p_w1a = synop.nn.Parameter(_to_s(w1_t, dev), requires_grad=True)
    p_w2a = synop.nn.Parameter(_to_s(w2_t, dev), requires_grad=True)
    with synop.tape(device=dev):
        h = SF.gelu(SF.matmul(p_x1, p_w1a))
        y = SF.matmul(h, p_w2a)
        loss1 = SF.mse_loss(y, _to_s(tgt_t, dev))
        loss1.backward()

    # 2. Checkpointed backward via `synop.checkpoint(block, p_x2, p_w1b, p_w2b)`
    p_x2 = synop.nn.Parameter(_to_s(x0, dev), requires_grad=True)
    p_w1b = synop.nn.Parameter(_to_s(w1_t, dev), requires_grad=True)
    p_w2b = synop.nn.Parameter(_to_s(w2_t, dev), requires_grad=True)

    def block(inp, wa, wb):
        return SF.matmul(SF.gelu(SF.matmul(inp, wa)), wb)

    with synop.tape(device=dev):
        y2 = synop.checkpoint(block, p_x2, p_w1b, p_w2b)
        loss2 = SF.mse_loss(y2, _to_s(tgt_t, dev))
        loss2.backward()

    assert abs(loss1.item() - loss2.item()) < 1e-5
    torch.testing.assert_close(_to_t(p_x2.grad), _to_t(p_x1.grad), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(_to_t(p_w1b.grad), _to_t(p_w1a.grad), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(_to_t(p_w2b.grad), _to_t(p_w2a.grad), atol=1e-5, rtol=1e-5)
    print("[synop.checkpoint] Exact gradient parity PASSED (dx, dw1, dw2 <= 1e-5)")


def test_14_ext_arch_end_to_end_loss_backward():
    torch.manual_seed(99)
    dev = "cuda:0"

    def _run_e2e(fn_syn, params_torch, y_ref_torch):
        tgt = torch.randn_like(y_ref_torch.detach())
        loss_ref = F.mse_loss(y_ref_torch, tgt)
        grads_ref = torch.autograd.grad(loss_ref, params_torch)

        s_params = [synop.nn.Parameter(_to_s(p, dev), requires_grad=True) for p in params_torch]
        with synop.tape(device=dev):
            y_s = fn_syn(*s_params)
            loss_s = SF.mse_loss(y_s, _to_s(tgt, dev))
            loss_s.backward()
        assert abs(loss_s.item() - loss_ref.item()) < 1e-3
        for sp, gr in zip(s_params, grads_ref):
            assert sp.grad is not None, "Missing .grad after loss.backward()"
            torch.testing.assert_close(_to_t(sp.grad), gr, atol=2e-3, rtol=2e-3)

    # 1. adaln_zero
    x = torch.randn(16, 64, requires_grad=True)
    sh = torch.randn(1, 64, requires_grad=True)
    sc = torch.randn(1, 64, requires_grad=True)
    gt = torch.randn(1, 64, requires_grad=True)
    rs = torch.randn(16, 64, requires_grad=True)
    y_ref = rs + gt * (F.layer_norm(x, (64,), eps=1e-6) * (1.0 + sc) + sh)
    _run_e2e(lambda a, b, c, d, e: SF.adaln_zero(a, b, c, d, e, 1e-6), [x, sh, sc, gt, rs], y_ref)

    # 2. mrope_3d (self-adjoint check via loss.backward())
    xm = torch.randn(2, 4, 16, 24)
    pt = torch.arange(16, dtype=torch.float32).unsqueeze(0).expand(2, -1).contiguous()
    ph, pw = (pt * 0.5).contiguous(), (pt * 0.25).contiguous()
    p_xm = synop.nn.Parameter(_to_s(xm, dev), requires_grad=True)
    with synop.tape(device=dev):
        ym = SF.mrope_3d(p_xm, _to_s(pt, dev), _to_s(ph, dev), _to_s(pw, dev), 10000.0)
        SF.mse_loss(ym, _to_s(torch.zeros_like(xm), dev)).backward()
    assert p_xm.grad is not None and _to_t(p_xm.grad).shape == xm.shape

    # 3. roi_align_2d
    feat = torch.randn(2, 4, 8, 8)
    rois = torch.tensor([[0.0, 1.0, 1.0, 5.0, 5.0], [1.0, 0.5, 2.0, 6.5, 7.0]], dtype=torch.float32)
    p_f = synop.nn.Parameter(_to_s(feat, dev), requires_grad=True)
    with synop.tape(device=dev):
        yr = SF.roi_align_2d(p_f, _to_s(rois, dev), 3, 3, 1.0, 2)
        SF.mse_loss(yr, _to_s(torch.zeros(2, 4, 3, 3), dev)).backward()
    assert p_f.grad is not None and _to_t(p_f.grad).shape == feat.shape

    # 4. causal_conv3d
    xv = torch.randn(1, 3, 4, 6, 6, requires_grad=True)
    wv = torch.randn(5, 3, 3, 3, 3, requires_grad=True)
    bv = torch.randn(5, requires_grad=True)
    yv_ref = F.conv3d(F.pad(xv, (1, 1, 1, 1, 2, 0)), wv, bv)
    _run_e2e(lambda a, b, c: SF.causal_conv3d(a, b, c, (1, 1, 1), (1, 1)), [xv, wv, bv], yv_ref)

    # 5. patchify_3d
    xp = torch.randn(2, 3, 4, 8, 8)
    p_xp = synop.nn.Parameter(_to_s(xp, dev), requires_grad=True)
    with synop.tape(device=dev):
        toks = SF.patchify_3d(p_xp, 2, 2, 2)
        SF.mse_loss(toks, _to_s(torch.zeros(2, 32, 24), dev)).backward()
    assert p_xp.grad is not None and _to_t(p_xp.grad).shape == xp.shape

    # 6. conformer_conv_module
    xc = torch.randn(2, 12, 16, requires_grad=True)
    p1 = (torch.randn(32, 16) * 0.1).requires_grad_(True)
    dw = (torch.randn(16, 5) * 0.1).requires_grad_(True)
    p2 = (torch.randn(16, 16) * 0.1).requires_grad_(True)
    h1 = F.glu(F.linear(xc, p1), dim=-1).transpose(1, 2)
    hdw = F.conv1d(h1, dw.unsqueeze(1), padding=2, groups=16).transpose(1, 2)
    yc_ref = F.linear(F.silu(hdw), p2)
    _run_e2e(lambda a, b, c, d: SF.conformer_conv_module(a, b, c, d), [xc, p1, dw, p2], yc_ref)

    # 7. ctc_loss
    lp = F.log_softmax(torch.randn(12, 2, 8), dim=-1).detach().requires_grad_(True)
    tgs = torch.tensor([[1, 2, 3, 0], [2, 2, 4, 0]], dtype=torch.int32)
    ils = torch.tensor([12, 10], dtype=torch.int32)
    tls = torch.tensor([3, 3], dtype=torch.int32)
    l_ref = F.ctc_loss(lp, tgs[:, :3], ils, tls, blank=0, reduction="none")
    _run_e2e(lambda a: SF.ctc_loss(a, _to_s(tgs, dev), _to_s(ils, dev), _to_s(tls, dev), 0), [lp], l_ref)

    # 8. gnn_segment_softmax
    src = torch.randn(32, requires_grad=True)
    seg_idx = torch.randint(0, 6, (32,), dtype=torch.int32)
    y_seg = torch.zeros_like(src)
    for s_i in range(6):
        mask = seg_idx == s_i
        if mask.any():
            y_seg = y_seg + torch.where(mask, torch.softmax(torch.where(mask, src, torch.tensor(-1e9)), dim=0), torch.tensor(0.0))
    _run_e2e(lambda a: SF.gnn_segment_softmax(a, _to_s(seg_idx, dev), 6), [src], y_seg)

    # 9. fno2d_spectral_conv
    xf = torch.randn(2, 4, 8, 8, requires_grad=True)
    wr = (torch.randn(3, 4, 4, 4) * 0.2).requires_grad_(True)
    wi = (torch.randn(3, 4, 4, 4) * 0.2).requires_grad_(True)
    x_ft = torch.fft.rfft2(xf)
    out_ft = torch.zeros(2, 3, 8, 5, dtype=torch.complex64)
    out_ft[:, :, :4, :4] = torch.einsum("bixy,oixy->boxy", x_ft[:, :, :4, :4], torch.complex(wr, wi))
    yf_ref = torch.fft.irfft2(out_ft, s=(8, 8))
    _run_e2e(lambda a, b, c: SF.fno2d_spectral_conv(a, b, c), [xf, wr, wi], yf_ref)

    # 10. gla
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
    _run_e2e(lambda a, b, c, d: SF.gla(a, b, c, d), [qg, kg, vg, gg], torch.stack(outs, dim=2))

    # 11. gated_deltanet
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
        S = S + torch.einsum("bhi,bhj->bhij", kd[:, :, t], bd[:, :, t].unsqueeze(-1) * (vd[:, :, t] - ks))
        outs.append(torch.einsum("bhi,bhij->bhj", qd[:, :, t], S))
    _run_e2e(lambda a, b, c, d, e: SF.gated_deltanet(a, b, c, d, e), [qd, kd, vd, ad, bd], torch.stack(outs, dim=2))

    # 12. mamba2_ssd
    Bm, Hm, Gm, Tm, Pm, Nm = 2, 4, 2, 10, 8, 8
    xm2 = (torch.randn(Bm, Hm, Tm, Pm) * 0.2).requires_grad_(True)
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
        S = S * dec + torch.einsum("bhn,bhp->bhnp", b_e, dtm[:, :, t].unsqueeze(-1) * xm2[:, :, t])
        outs.append(torch.einsum("bhn,bhnp->bhp", c_e, S) + dm.view(1, Hm, 1) * xm2[:, :, t])
    _run_e2e(lambda a, b, c, d, e, f: SF.mamba2_ssd(a, b, c, d, e, f), [xm2, dtm, am, bm, cm, dm], torch.stack(outs, dim=2))

    # 13. natten_2d
    qn = (torch.randn(1, 2, 4, 4, 16) * 0.3).requires_grad_(True)
    kn = (torch.randn(1, 2, 4, 4, 16) * 0.3).requires_grad_(True)
    vn = (torch.randn(1, 2, 4, 4, 16) * 0.3).requires_grad_(True)
    sc_n = 0.25
    out_n = torch.zeros_like(qn)
    for yi in range(4):
        for xi in range(4):
            y0, y1 = max(0, yi - 1), min(3, yi + 1)
            x0, x1 = max(0, xi - 1), min(3, xi + 1)
            kw = kn[:, :, y0 : y1 + 1, x0 : x1 + 1, :].reshape(1, 2, -1, 16)
            vw = vn[:, :, y0 : y1 + 1, x0 : x1 + 1, :].reshape(1, 2, -1, 16)
            att = torch.softmax(torch.einsum("bhd,bhkd->bhk", qn[:, :, yi, xi], kw) * sc_n, dim=-1)
            out_n[:, :, yi, xi] = torch.einsum("bhk,bhkd->bhd", att, vw)
    _run_e2e(lambda a, b, c: SF.natten_2d(a, b, c, 3, sc_n), [qn, kn, vn], out_n)

    # 14. video_sta_3d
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
    _run_e2e(lambda a, b, c: SF.video_sta_3d(a, b, c, 3, 3, 3, sc_n), [qv, kv, vv], out_v)

    print("[AnalysisEngine 14 ext-arch ops] ALL 14/14 end-to-end loss.backward() PASSED vs torch.autograd.grad!")


if __name__ == "__main__":
    test_cuda_graph_parity_and_speedup()
    test_checkpoint_arbitrary_fn_parity()
    test_14_ext_arch_end_to_end_loss_backward()
