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
