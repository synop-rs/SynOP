"""Numerical parity tests for Next-Generation Sequence Architectures (CPU & CUDA):
- GLA (Gated Linear Attention)
- Gated DeltaNet (GDN)
- Kimi Delta Attention (KDA)
- Complex-KDA (CKDA: signed alpha in [-1, 1], extended beta in [0, 2])
- Solar Delta Attention (FlashSDA: channel-grouped decay)
- Muir (decoupled erase/write gating + matched-filter readout)
- Mamba-2 SSD (Structured State-Space Duality)
- MLA (DeepSeek Multi-Head Latent Attention, dense absorbed prefill)
"""

import math
import pytest
import torch
import synop


def _to_synop(t: torch.Tensor):
    return synop.from_dlpack(t.contiguous())


def _ref_delta_seq(q, k, v, alpha, beta_e=None, beta_w=None, readout=None, mode="gla", group_size=16, init_state=None):
    B, H, T, DK = q.shape
    DV = v.shape[-1]
    S = torch.zeros(B, H, DK, DV, dtype=torch.float32, device=q.device) if init_state is None else init_state.float().clone()
    out = torch.zeros(B, H, T, DV, dtype=torch.float32, device=q.device)
    qf, kf, vf, af = q.float(), k.float(), v.float(), alpha.float()
    bef = beta_e.float() if beta_e is not None else None
    bwf = beta_w.float() if beta_w is not None else None
    rf = readout.float() if readout is not None else None

    for t in range(T):
        qt = qf[:, :, t, :]  # [B, H, DK]
        kt = kf[:, :, t, :]  # [B, H, DK]
        vt = vf[:, :, t, :]  # [B, H, DV]
        if mode == "gdn":
            g = af[:, :, t].unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
        elif mode == "sda":
            # Expand group decay [B, H, N_GRP] -> [B, H, DK]
            g_grp = af[:, :, t, :]
            g = g_grp.repeat_interleave(group_size, dim=-1)[..., :DK].unsqueeze(-1)
        else:
            g = af[:, :, t, :].unsqueeze(-1)  # [B, H, DK, 1]

        S = S * g
        if mode == "gla":
            S = S + kt.unsqueeze(-1) * vt.unsqueeze(-2)
            out[:, :, t, :] = torch.einsum("bhk,bhkv->bhv", qt, S)
        else:
            ks = torch.einsum("bhk,bhkv->bhv", kt, S)
            be = bef[:, :, t].unsqueeze(-1)
            if mode == "muir":
                bw = bwf[:, :, t].unsqueeze(-1)
                delta = bw * vt - be * ks
                S = S + kt.unsqueeze(-1) * delta.unsqueeze(-2)
                q_eff = qt * rf[:, :, t, :]
                out[:, :, t, :] = torch.einsum("bhk,bhkv->bhv", q_eff, S)
            else:
                delta = be * (vt - ks)
                S = S + kt.unsqueeze(-1) * delta.unsqueeze(-2)
                out[:, :, t, :] = torch.einsum("bhk,bhkv->bhv", qt, S)
    return out, S


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_all_6_delta_family_architectures(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(42)
    B, H, T, DK, DV = 2, 4, 32, 64, 64
    q = torch.randn(B, H, T, DK, device=device) * 0.25
    k = torch.nn.functional.normalize(torch.randn(B, H, T, DK, device=device), dim=-1) * 0.5
    v = torch.randn(B, H, T, DV, device=device) * 0.25
    init_s = torch.randn(B, H, DK, DV, device=device) * 0.1

    # 1. GLA
    g = torch.sigmoid(torch.randn(B, H, T, DK, device=device))
    o, st = synop.gla(_to_synop(q), _to_synop(k), _to_synop(v), _to_synop(g), _to_synop(init_s))
    ref_o, ref_st = _ref_delta_seq(q, k, v, g, mode="gla", init_state=init_s)
    assert torch.allclose(torch.from_dlpack(o), ref_o, atol=1e-4, rtol=1e-4)
    assert torch.allclose(torch.from_dlpack(st), ref_st, atol=1e-4, rtol=1e-4)

    # 2. Gated DeltaNet
    a_sc = torch.sigmoid(torch.randn(B, H, T, device=device))
    beta = torch.sigmoid(torch.randn(B, H, T, device=device))
    o, st = synop.gated_deltanet(_to_synop(q), _to_synop(k), _to_synop(v), _to_synop(a_sc), _to_synop(beta))
    ref_o, ref_st = _ref_delta_seq(q, k, v, a_sc, beta_e=beta, mode="gdn")
    assert torch.allclose(torch.from_dlpack(o), ref_o, atol=1e-4, rtol=1e-4)
    assert torch.allclose(torch.from_dlpack(st), ref_st, atol=1e-4, rtol=1e-4)

    # 3. Kimi Delta Attention (KDA)
    a_ch = torch.sigmoid(torch.randn(B, H, T, DK, device=device))
    o, st = synop.kimi_delta_attention(_to_synop(q), _to_synop(k), _to_synop(v), _to_synop(a_ch), _to_synop(beta))
    ref_o, ref_st = _ref_delta_seq(q, k, v, a_ch, beta_e=beta, mode="kda")
    assert torch.allclose(torch.from_dlpack(o), ref_o, atol=1e-4, rtol=1e-4)
    assert torch.allclose(torch.from_dlpack(st), ref_st, atol=1e-4, rtol=1e-4)

    # 4. Complex-KDA (signed alpha in [-1, 1], extended beta in [0, 2])
    a_signed = torch.tanh(torch.randn(B, H, T, DK, device=device))  # [-1, 1]
    beta_ext = 2.0 * torch.sigmoid(torch.randn(B, H, T, device=device))  # [0, 2]
    o, st = synop.complex_kda(_to_synop(q), _to_synop(k), _to_synop(v), _to_synop(a_signed), _to_synop(beta_ext))
    ref_o, ref_st = _ref_delta_seq(q, k, v, a_signed, beta_e=beta_ext, mode="ckda")
    assert torch.allclose(torch.from_dlpack(o), ref_o, atol=1e-4, rtol=1e-4)
    assert torch.allclose(torch.from_dlpack(st), ref_st, atol=1e-4, rtol=1e-4)

    # 5. Solar Delta Attention (FlashSDA, group_size=16)
    grp = 16
    a_grp = torch.sigmoid(torch.randn(B, H, T, DK // grp, device=device))
    o, st = synop.solar_delta_attention(_to_synop(q), _to_synop(k), _to_synop(v), _to_synop(a_grp), _to_synop(beta), group_size=grp)
    ref_o, ref_st = _ref_delta_seq(q, k, v, a_grp, beta_e=beta, mode="sda", group_size=grp)
    assert torch.allclose(torch.from_dlpack(o), ref_o, atol=1e-4, rtol=1e-4)
    assert torch.allclose(torch.from_dlpack(st), ref_st, atol=1e-4, rtol=1e-4)

    # 6. Muir (decoupled erase/write gating + matched-filter readout)
    beta_e = torch.sigmoid(torch.randn(B, H, T, device=device))
    beta_w = torch.sigmoid(torch.randn(B, H, T, device=device))
    readout = torch.sigmoid(torch.randn(B, H, T, DK, device=device))
    o, st = synop.muir_attention(
        _to_synop(q), _to_synop(k), _to_synop(v), _to_synop(a_ch),
        _to_synop(beta_e), _to_synop(beta_w), _to_synop(readout),
    )
    ref_o, ref_st = _ref_delta_seq(q, k, v, a_ch, beta_e=beta_e, beta_w=beta_w, readout=readout, mode="muir")
    assert torch.allclose(torch.from_dlpack(o), ref_o, atol=1e-4, rtol=1e-4)
    assert torch.allclose(torch.from_dlpack(st), ref_st, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_mamba2_ssd_and_mla_parity(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(7)
    # Mamba-2 SSD
    B, H, G, T, P, N = 2, 4, 2, 32, 64, 64
    x = torch.randn(B, H, T, P, device=device) * 0.2
    dt = torch.nn.functional.softplus(torch.randn(B, H, T, device=device)) * 0.1
    A = -torch.rand(H, device=device) - 0.5
    B_in = torch.randn(B, G, T, N, device=device) * 0.2
    C_in = torch.randn(B, G, T, N, device=device) * 0.2
    D = torch.randn(H, device=device)

    o, st = synop.mamba2_ssd(_to_synop(x), _to_synop(dt), _to_synop(A), _to_synop(B_in), _to_synop(C_in), _to_synop(D))
    # Reference Mamba-2 SSD
    S = torch.zeros(B, H, N, P, device=device)
    ref_o = torch.zeros_like(x)
    for t in range(T):
        decay = torch.exp(dt[:, :, t] * A.view(1, H)).unsqueeze(-1).unsqueeze(-1)
        B_exp = B_in[:, :, t, :].repeat_interleave(H // G, dim=1)
        C_exp = C_in[:, :, t, :].repeat_interleave(H // G, dim=1)
        dx = dt[:, :, t].unsqueeze(-1) * x[:, :, t, :]
        S = S * decay + B_exp.unsqueeze(-1) * dx.unsqueeze(-2)
        ref_o[:, :, t, :] = torch.einsum("bhn,bhnp->bhp", C_exp, S) + D.view(1, H, 1) * x[:, :, t, :]
    assert torch.allclose(torch.from_dlpack(o), ref_o, atol=1e-4, rtol=1e-4)
    assert torch.allclose(torch.from_dlpack(st), S, atol=1e-4, rtol=1e-4)

    # DeepSeek MLA (absorbed dense prefill)
    B, H, Sq, Skv, Dc, Dr = 2, 4, 32, 32, 128, 32
    q_nope = torch.randn(B, H, Sq, Dc, device=device) * 0.2
    q_pe = torch.randn(B, H, Sq, Dr, device=device) * 0.2
    c_kv = torch.randn(B, Skv, Dc, device=device) * 0.2
    k_pe = torch.randn(B, Skv, Dr, device=device) * 0.2
    scale = 1.0 / math.sqrt(Dc + Dr)

    o_mla = synop.mla_attention(_to_synop(q_nope), _to_synop(q_pe), _to_synop(c_kv), _to_synop(k_pe), True, scale)
    scores = (torch.einsum("bhqd,bkd->bhqk", q_nope, c_kv) + torch.einsum("bhqr,bkr->bhqk", q_pe, k_pe)) * scale
    mask = torch.triu(torch.ones(Sq, Skv, device=device, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    ref_mla = torch.einsum("bhqk,bkd->bhqd", attn, c_kv)
    assert torch.allclose(torch.from_dlpack(o_mla), ref_mla, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_hippo_lmu_s4_mamba1_mamba3_and_flex_attention(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(123)

    # 1. HiPPO-LegS & LMU
    a_legs, b_legs = synop.hippo_matrix(16, "legs", 1.0, device)
    assert tuple(a_legs.shape) == (16, 16) and tuple(b_legs.shape) == (16,)
    a_lmu, b_lmu = synop.hippo_matrix(16, "lmu", 10.0, device)
    # Bilinear discretization A_bar = (I - dt/2 A)^-1 (I + dt/2 A)
    A_t = torch.from_dlpack(a_lmu).float()
    B_t = torch.from_dlpack(b_lmu).float()
    I = torch.eye(16, device=device)
    dt_lmu = 0.05
    A_bar = torch.linalg.solve(I - 0.5 * dt_lmu * A_t, I + 0.5 * dt_lmu * A_t).contiguous()
    B_bar = torch.linalg.solve(I - 0.5 * dt_lmu * A_t, (dt_lmu * B_t).unsqueeze(-1)).squeeze(-1).contiguous()
    u_lmu = torch.randn(2, 24, 8, device=device) * 0.2
    m_out = torch.from_dlpack(synop.lmu_forward(_to_synop(u_lmu), _to_synop(A_bar), _to_synop(B_bar)))
    # Reference LMU
    m_ref = torch.zeros(2, 24, 8, 16, device=device)
    m_cur = torch.zeros(2, 8, 16, device=device)
    for t in range(24):
        m_cur = torch.einsum("nm,bdm->bdn", A_bar, m_cur) + u_lmu[:, t, :].unsqueeze(-1) * B_bar
        m_ref[:, t] = m_cur
    assert torch.allclose(m_out, m_ref, atol=1e-4, rtol=1e-4)

    # 2. S4 (cuFFT global convolution on CUDA, direct on CPU)
    B, H, T, N = 2, 8, 64, 16
    u_s4 = torch.randn(B, H, T, device=device) * 0.2
    a_re = -torch.rand(H, N, device=device) - 0.2
    a_im = torch.randn(H, N, device=device)
    c_re = torch.randn(H, N, device=device) * 0.2
    c_im = torch.randn(H, N, device=device) * 0.2
    dt_s4 = torch.full((H,), 0.05, device=device)
    d_s4 = torch.randn(H, device=device)
    y_s4 = torch.from_dlpack(synop.s4_forward(_to_synop(u_s4), _to_synop(a_re), _to_synop(a_im), _to_synop(c_re), _to_synop(c_im), _to_synop(dt_s4), _to_synop(d_s4)))
    # Reference S4 via torch.fft
    t_idx = torch.arange(T, device=device, dtype=torch.float32).view(1, 1, T) * dt_s4.view(H, 1, 1)
    A_c = torch.complex(a_re, a_im).unsqueeze(-1)
    C_c = torch.complex(c_re, c_im).unsqueeze(-1)
    K_s4 = (C_c * torch.exp(t_idx * A_c)).sum(dim=1).real  # [H, T]
    fft_n = 2 * T
    y_ref = torch.fft.irfft(torch.fft.rfft(u_s4, n=fft_n) * torch.fft.rfft(K_s4, n=fft_n).unsqueeze(0), n=fft_n)[..., :T] + d_s4.view(1, H, 1) * u_s4
    assert torch.allclose(y_s4, y_ref, atol=1e-4, rtol=1e-4)

    # 3. Mamba-1 (S6 Selective Scan + SiLU gate)
    B, T, D, N = 2, 24, 32, 16
    u_m1 = torch.randn(B, T, D, device=device) * 0.2
    dt_m1 = torch.nn.functional.softplus(torch.randn(B, T, D, device=device)) * 0.1
    A_m1 = -torch.rand(D, N, device=device) - 0.5
    B_m1 = torch.randn(B, T, N, device=device) * 0.2
    C_m1 = torch.randn(B, T, N, device=device) * 0.2
    D_m1 = torch.randn(D, device=device)
    z_m1 = torch.randn(B, T, D, device=device)
    y_m1 = torch.from_dlpack(synop.mamba1_s6(_to_synop(u_m1), _to_synop(dt_m1), _to_synop(A_m1), _to_synop(B_m1), _to_synop(C_m1), _to_synop(D_m1), _to_synop(z_m1)))
    h = torch.zeros(B, D, N, device=device)
    y_m1_ref = torch.zeros_like(u_m1)
    for t in range(T):
        dec = torch.exp(dt_m1[:, t].unsqueeze(-1) * A_m1.unsqueeze(0))
        h = h * dec + (dt_m1[:, t] * u_m1[:, t]).unsqueeze(-1) * B_m1[:, t].unsqueeze(1)
        yt = (h * C_m1[:, t].unsqueeze(1)).sum(-1) + D_m1 * u_m1[:, t]
        y_m1_ref[:, t] = yt * torch.nn.functional.silu(z_m1[:, t])
    assert torch.allclose(y_m1, y_m1_ref, atol=1e-4, rtol=1e-4)

    # 4. Mamba-3 (Exponential-Trapezoidal + Complex RoPE + MIMO R=2)
    B, H, G, T, P, N, R = 2, 4, 2, 20, 16, 16, 2
    x_m3 = torch.randn(B, H, T, P, R, device=device) * 0.2
    dt_m3 = torch.nn.functional.softplus(torch.randn(B, H, T, device=device)) * 0.1
    A_m3 = -torch.rand(H, device=device) - 0.5
    B_m3 = torch.randn(B, G, T, N, R, device=device) * 0.2
    C_m3 = torch.randn(B, G, T, N, R, device=device) * 0.2
    theta = torch.randn(B, H, T, N // 2, device=device) * 0.3
    beta_t = torch.sigmoid(torch.randn(B, H, T, device=device)) * 0.5
    gamma_t = torch.sigmoid(torch.randn(B, H, T, device=device)) * 0.5
    D_m3 = torch.randn(H, device=device)
    o_m3, st_m3 = synop.mamba3_forward(
        _to_synop(x_m3), _to_synop(dt_m3), _to_synop(A_m3), _to_synop(B_m3), _to_synop(C_m3),
        _to_synop(theta), _to_synop(beta_t), _to_synop(gamma_t), _to_synop(D_m3),
    )
    # Reference Mamba-3
    S = torch.zeros(B, H, N, P, device=device)
    prev_bx = torch.zeros(B, H, N, P, device=device)
    ref_m3 = torch.zeros_like(x_m3)
    for t in range(T):
        alpha = torch.exp(dt_m3[:, :, t] * A_m3.view(1, H)).view(B, H, 1, 1)
        B_exp = B_m3[:, :, t].repeat_interleave(H // G, dim=1)  # [B, H, N, R]
        C_exp = C_m3[:, :, t].repeat_interleave(H // G, dim=1)
        cur_bx = torch.einsum("bhnr,bhpr->bhnp", B_exp, x_m3[:, :, t])
        c_th = torch.cos(theta[:, :, t]).unsqueeze(-1)
        s_th = torch.sin(theta[:, :, t]).unsqueeze(-1)
        sr, si = S[:, :, 0::2], S[:, :, 1::2]
        rot_r = alpha * (c_th * sr - s_th * si)
        rot_i = alpha * (s_th * sr + c_th * si)
        S_rot = torch.empty_like(S)
        S_rot[:, :, 0::2] = rot_r
        S_rot[:, :, 1::2] = rot_i
        bt = beta_t[:, :, t].view(B, H, 1, 1)
        gt = gamma_t[:, :, t].view(B, H, 1, 1)
        S = S_rot + bt * prev_bx + gt * cur_bx
        prev_bx = cur_bx
        ref_m3[:, :, t] = torch.einsum("bhnr,bhnp->bhpr", C_exp, S) + D_m3.view(1, H, 1, 1) * x_m3[:, :, t]
    assert torch.allclose(torch.from_dlpack(o_m3), ref_m3, atol=1e-4, rtol=1e-4)
    assert torch.allclose(torch.from_dlpack(st_m3), S, atol=1e-4, rtol=1e-4)

    # 5. FlexAttention (SlidingWindow + Softcap + ALiBi)
    B, H, Sq, D = 2, 4, 64, 64
    q = torch.randn(B, H, Sq, D, device=device) * 0.25
    k = torch.randn(B, H, Sq, D, device=device) * 0.25
    v = torch.randn(B, H, Sq, D, device=device) * 0.25
    scale = 1.0 / math.sqrt(D)
    win = 16
    cap = 30.0
    o_sw = torch.from_dlpack(synop.flex_attention(_to_synop(q), _to_synop(k), _to_synop(v), "sliding_window_softcap", win, scale, cap))
    sc = torch.einsum("bhqd,bhkd->bhqk", q, k) * scale
    sc = cap * torch.tanh(sc / cap)
    idx = torch.arange(Sq, device=device)
    m_win = (idx.unsqueeze(0) <= idx.unsqueeze(1)) & (idx.unsqueeze(0) >= (idx.unsqueeze(1) - win + 1))
    sc = sc.masked_fill(~m_win, float("-inf"))
    ref_sw = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(sc, dim=-1), v)
    assert torch.allclose(o_sw, ref_sw, atol=1e-4, rtol=1e-4)

    slopes = torch.linspace(0.05, 0.4, H, device=device)
    o_al = torch.from_dlpack(synop.flex_attention(_to_synop(q), _to_synop(k), _to_synop(v), "alibi", 0, scale, 50.0, _to_synop(slopes)))
    dist = (idx.unsqueeze(0) - idx.unsqueeze(1)).float()
    sc_al = torch.einsum("bhqd,bhkd->bhqk", q, k) * scale + slopes.view(1, H, 1, 1) * dist
    sc_al = sc_al.masked_fill(idx.unsqueeze(0) > idx.unsqueeze(1), float("-inf"))
    ref_al = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(sc_al, dim=-1), v)
    assert torch.allclose(o_al, ref_al, atol=1e-4, rtol=1e-4)

    # Also verify BF16 FA2 MMA FlexAttention fast path on CUDA
    if device == "cuda":
        qb, kb, vb = q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16)
        o_sw_bf = torch.from_dlpack(synop.flex_attention(_to_synop(qb), _to_synop(kb), _to_synop(vb), "sliding_window_softcap", win, scale, cap)).float()
        assert torch.allclose(o_sw_bf, ref_sw, atol=2e-2, rtol=2e-2)
        o_al_bf = torch.from_dlpack(synop.flex_attention(_to_synop(qb), _to_synop(kb), _to_synop(vb), "alibi", 0, scale, 50.0, _to_synop(slopes))).float()
        assert torch.allclose(o_al_bf, ref_al, atol=2e-2, rtol=2e-2)

