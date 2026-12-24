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


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_gdp_moe_and_sparse_attention_suite(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(99)

    # 1. GDP Linear-Attention (Gated Delta Product, n_h = 3 Householder steps per token)
    B, H, T, NH, DK, DV = 2, 4, 16, 3, 32, 32
    q = torch.randn(B, H, T, DK, device=device) * 0.2
    k = torch.nn.functional.normalize(torch.randn(B, H, T, NH, DK, device=device), dim=-1) * 0.5
    v = torch.randn(B, H, T, NH, DV, device=device) * 0.2
    alpha = torch.sigmoid(torch.randn(B, H, T, DK, device=device))
    beta = torch.sigmoid(torch.randn(B, H, T, NH, device=device))
    o_gdp, st_gdp = synop.gated_delta_product(_to_synop(q), _to_synop(k), _to_synop(v), _to_synop(alpha), _to_synop(beta))
    S = torch.zeros(B, H, DK, DV, device=device)
    ref_gdp = torch.zeros(B, H, T, DV, device=device)
    for t in range(T):
        S = S * alpha[:, :, t].unsqueeze(-1)
        for j in range(NH):
            kt, vt = k[:, :, t, j], v[:, :, t, j]
            ks = torch.einsum("bhk,bhkv->bhv", kt, S)
            delta = beta[:, :, t, j].unsqueeze(-1) * (vt - ks)
            S = S + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        ref_gdp[:, :, t] = torch.einsum("bhk,bhkv->bhv", q[:, :, t], S)
    assert torch.allclose(torch.from_dlpack(o_gdp), ref_gdp, atol=1e-4, rtol=1e-4)
    assert torch.allclose(torch.from_dlpack(st_gdp), S, atol=1e-4, rtol=1e-4)

    # 2. Fused MoE Top-K Router (DeepSeek-V3 Sigmoid + Aux-loss-free Router Bias) + MoE SwiGLU FFN
    N_tok, D, Inter, E, K = 32, 64, 128, 8, 2
    logits = torch.randn(N_tok, E, device=device)
    rbias = torch.randn(E, device=device) * 0.1
    tw, tids = synop.moe_topk_router(_to_synop(logits), K, True, True, _to_synop(rbias))
    probs = torch.sigmoid(logits)
    sel = probs + rbias.unsqueeze(0)
    _, ref_ids = torch.topk(sel, K, dim=-1)
    ref_w = torch.gather(probs, -1, ref_ids)
    ref_w = ref_w / ref_w.sum(dim=-1, keepdim=True)
    assert torch.equal(torch.from_dlpack(tids).to(torch.int64), ref_ids)
    assert torch.allclose(torch.from_dlpack(tw), ref_w, atol=1e-5, rtol=1e-5)

    x_moe = torch.randn(N_tok, D, device=device) * 0.2
    wg = torch.randn(E, Inter, D, device=device) * 0.15
    wu = torch.randn(E, Inter, D, device=device) * 0.15
    wd = torch.randn(E, D, Inter, device=device) * 0.15
    y_moe = torch.from_dlpack(synop.moe_swiglu_ffn(_to_synop(x_moe), _to_synop(wg), _to_synop(wu), _to_synop(wd), tw, tids))
    ref_moe = torch.zeros_like(x_moe)
    for t in range(N_tok):
        for ki in range(K):
            ei = ref_ids[t, ki].item()
            w = ref_w[t, ki]
            g_v = x_moe[t] @ wg[ei].T
            u_v = x_moe[t] @ wu[ei].T
            h_v = torch.nn.functional.silu(g_v) * u_v
            ref_moe[t] += w * (h_v @ wd[ei].T)
    assert torch.allclose(y_moe, ref_moe, atol=1e-4, rtol=1e-4)

    # 3. DeepSeek NSA (Native Sparse Attention) + Dilated Sparse + Block-Sparse
    B, H, Sq, D = 2, 4, 64, 32
    q_s = torch.randn(B, H, Sq, D, device=device) * 0.2
    k_s = torch.randn(B, H, Sq, D, device=device) * 0.2
    v_s = torch.randn(B, H, Sq, D, device=device) * 0.2
    blk = 16
    k_cmp = k_s.view(B, H, Sq // blk, blk, D).mean(dim=3).contiguous()
    v_cmp = v_s.view(B, H, Sq // blk, blk, D).mean(dim=3).contiguous()
    gates = torch.sigmoid(torch.randn(B, H, Sq, 3, device=device))
    o_nsa = torch.from_dlpack(synop.nsa_attention(_to_synop(q_s), _to_synop(k_s), _to_synop(v_s), _to_synop(k_cmp), _to_synop(v_cmp), _to_synop(gates), blk, 2, 16))
    assert o_nsa.shape == (B, H, Sq, D) and torch.isfinite(o_nsa).all()

    # Dilated Sparse Attention (dilation = 4)
    o_dil = torch.from_dlpack(synop.dilated_sparse_attention(_to_synop(q_s), _to_synop(k_s), _to_synop(v_s), 4, True))
    sc_d = torch.einsum("bhqd,bhkd->bhqk", q_s, k_s) / math.sqrt(D)
    idx = torch.arange(Sq, device=device)
    m_dil = (idx.unsqueeze(0) <= idx.unsqueeze(1)) & ((idx.unsqueeze(0) % 4) == 0)
    ref_dil = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(sc_d.masked_fill(~m_dil, float("-inf")), dim=-1), v_s)
    assert torch.allclose(o_dil, ref_dil, atol=1e-4, rtol=1e-4)

    # Block-Sparse Attention
    bm = torch.ones(Sq // 64, Sq // 32, device=device, dtype=torch.uint8)
    o_bs = torch.from_dlpack(synop.block_sparse_attention(_to_synop(q_s), _to_synop(k_s), _to_synop(v_s), _to_synop(bm), True))
    assert o_bs.shape == (B, H, Sq, D) and torch.isfinite(o_bs).all()

    # 4. DeepSeek-V4 HCA (Heavily Compressed Attention) & CSA (Compressed Sparse Attention)
    o_hca = torch.from_dlpack(synop.hca_attention(_to_synop(q_s), _to_synop(k_s), _to_synop(v_s), 16, 16, 0.5))
    o_csa = torch.from_dlpack(synop.csa_attention(_to_synop(q_s), _to_synop(k_s), _to_synop(v_s), 4, 4, 16, 0.5))
    assert o_hca.shape == (B, H, Sq, D) and torch.isfinite(o_hca).all()
    assert o_csa.shape == (B, H, Sq, D) and torch.isfinite(o_csa).all()
    # Cross-check CPU vs CUDA parity on CUDA device
    if device == "cuda":
        o_hca_cpu = torch.from_dlpack(synop.hca_attention(_to_synop(q_s.cpu()), _to_synop(k_s.cpu()), _to_synop(v_s.cpu()), 16, 16, 0.5))
        o_csa_cpu = torch.from_dlpack(synop.csa_attention(_to_synop(q_s.cpu()), _to_synop(k_s.cpu()), _to_synop(v_s.cpu()), 4, 4, 16, 0.5))
        assert torch.allclose(o_hca.cpu(), o_hca_cpu, atol=1e-4, rtol=1e-4)
        assert torch.allclose(o_csa.cpu(), o_csa_cpu, atol=1e-4, rtol=1e-4)

    # 5. Motif 3 GDLA (Grouped Differential Latent Attention)
    B, H, Sq, Dc = 2, 4, 32, 64
    q1 = torch.randn(B, H, Sq, Dc, device=device) * 0.2
    q2 = torch.randn(B, H, Sq, Dc, device=device) * 0.2
    c_kv = torch.randn(B, Sq, Dc, device=device) * 0.2
    ogate = torch.sigmoid(torch.randn(B, H, Sq, Dc, device=device))
    lam = 0.4
    sc_g = 1.0 / math.sqrt(Dc)
    o_gdla = torch.from_dlpack(synop.gdla_attention(_to_synop(q1), _to_synop(q2), _to_synop(c_kv), lam, _to_synop(ogate), True, sc_g))
    mask_g = torch.triu(torch.ones(Sq, Sq, device=device, dtype=torch.bool), diagonal=1)
    s1 = (torch.einsum("bhqd,bkd->bhqk", q1, c_kv) * sc_g).masked_fill(mask_g, float("-inf"))
    s2 = (torch.einsum("bhqd,bkd->bhqk", q2, c_kv) * sc_g).masked_fill(mask_g, float("-inf"))
    ref_gdla = torch.einsum("bhqk,bkd->bhqd", torch.softmax(s1, -1) - lam * torch.softmax(s2, -1), c_kv) * ogate
    assert torch.allclose(o_gdla, ref_gdla, atol=1e-4, rtol=1e-4)

    # 6. LatentMoE + Load Balancing (Switch Aux Loss + DeepSeek-V3 Dynamic Bias Update)
    N_l, D_l, L_lat, I_l, E_l, K_l = 32, 64, 16, 32, 8, 2
    x_l = torch.randn(N_l, D_l, device=device) * 0.2
    w_ld = torch.randn(L_lat, D_l, device=device) * 0.15
    w_lu = torch.randn(D_l, L_lat, device=device) * 0.15
    wg_l = torch.randn(E_l, I_l, L_lat, device=device) * 0.15
    wu_l = torch.randn(E_l, I_l, L_lat, device=device) * 0.15
    wd_l = torch.randn(E_l, L_lat, I_l, device=device) * 0.15
    nw_l = torch.ones(L_lat, device=device)
    lg_l = torch.randn(N_l, E_l, device=device)
    tw_l, tids_l = synop.moe_topk_router(_to_synop(lg_l), K_l, True, False)
    y_lmoe = torch.from_dlpack(synop.latent_moe_ffn(
        _to_synop(x_l), _to_synop(w_ld), _to_synop(w_lu),
        _to_synop(wg_l), _to_synop(wu_l), _to_synop(wd_l),
        tw_l, tids_l, _to_synop(nw_l),
    ))
    assert y_lmoe.shape == (N_l, D_l) and torch.isfinite(y_lmoe).all()

    probs_l = torch.softmax(lg_l, dim=-1)
    aux_loss, cnt_l = synop.moe_load_balance_loss(_to_synop(probs_l), tids_l, E_l, 0.01)
    assert aux_loss > 0.0 and torch.from_dlpack(cnt_l).sum().item() == N_l * K_l
    rb = torch.zeros(E_l, device=device)
    new_rb, cnt_b = synop.moe_update_router_bias(_to_synop(rb), tids_l, E_l, 0.01)
    assert torch.from_dlpack(cnt_b).sum().item() == N_l * K_l
    assert tuple(new_rb.shape) == (E_l,)

    # 7. DeepSeek-V4 mHC (Manifold-Constrained Hyper-Connections via Sinkhorn-Knopp)
    streams = torch.randn(16, 4, 64, device=device)
    h_raw = torch.randn(4, 4, device=device) * 0.5
    y_mhc = torch.from_dlpack(synop.mhc_sinkhorn_residual(_to_synop(streams), _to_synop(h_raw), 10))
    # Reference Sinkhorn-Knopp
    H_ds = torch.exp(h_raw)
    for _ in range(10):
        H_ds = H_ds / H_ds.sum(dim=-1, keepdim=True)
        H_ds = H_ds / H_ds.sum(dim=-2, keepdim=True)
    ref_mhc = torch.einsum("ij,njd->nid", H_ds, streams)
    assert torch.allclose(y_mhc, ref_mhc, atol=1e-4, rtol=1e-4)

