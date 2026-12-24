"""Benchmark Next-Generation Sequence Architectures on GPU (SynOP Fused CUDA vs PyTorch Reference):
- GLA, Gated DeltaNet, Kimi Delta Attention (KDA), Complex-KDA, Solar Delta Attention (FlashSDA),
  Muir, Mamba-2 SSD, and DeepSeek MLA (absorbed dense prefill).
"""

import math
import time
import torch
import synop


def bench_ms(fn, warmup=3, iters=15):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def to_s(t):
    return synop.from_dlpack(t.contiguous())


def ref_delta(q, k, v, alpha, beta_e=None, beta_w=None, readout=None, mode="gla", grp=16):
    B, H, T, DK = q.shape
    DV = v.shape[-1]
    S = torch.zeros(B, H, DK, DV, dtype=torch.float32, device=q.device)
    out = torch.empty(B, H, T, DV, dtype=q.dtype, device=q.device)
    for t in range(T):
        qt, kt, vt = q[:, :, t].float(), k[:, :, t].float(), v[:, :, t].float()
        if mode == "gdn":
            g = alpha[:, :, t].float().unsqueeze(-1).unsqueeze(-1)
        elif mode == "sda":
            g = alpha[:, :, t].float().repeat_interleave(grp, dim=-1)[..., :DK].unsqueeze(-1)
        else:
            g = alpha[:, :, t].float().unsqueeze(-1)
        S = S * g
        if mode == "gla":
            S = S + kt.unsqueeze(-1) * vt.unsqueeze(-2)
            out[:, :, t] = torch.einsum("bhk,bhkv->bhv", qt, S).to(q.dtype)
        else:
            ks = torch.einsum("bhk,bhkv->bhv", kt, S)
            be = beta_e[:, :, t].float().unsqueeze(-1)
            if mode == "muir":
                bw = beta_w[:, :, t].float().unsqueeze(-1)
                S = S + kt.unsqueeze(-1) * (bw * vt - be * ks).unsqueeze(-2)
                out[:, :, t] = torch.einsum("bhk,bhkv->bhv", qt * readout[:, :, t].float(), S).to(q.dtype)
            else:
                S = S + kt.unsqueeze(-1) * (be * (vt - ks)).unsqueeze(-2)
                out[:, :, t] = torch.einsum("bhk,bhkv->bhv", qt, S).to(q.dtype)
    return out


def main():
    dev = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__} | SynOP: {synop.__version__}\n")
    print(f"{'Architecture (BF16, B=4, H=8, T=512, D=128)':46s} | {'SynOP (ms)':>10s} | {'PyTorch (ms)':>12s} | {'Speedup':>9s}")
    print("-" * 86)

    B, H, T, DK, DV = 4, 8, 512, 128, 128
    dt = torch.bfloat16
    q = torch.randn(B, H, T, DK, device=dev, dtype=dt) * 0.2
    k = torch.nn.functional.normalize(torch.randn(B, H, T, DK, device=dev, dtype=dt).float(), dim=-1).to(dt) * 0.5
    v = torch.randn(B, H, T, DV, device=dev, dtype=dt) * 0.2
    a_ch = torch.sigmoid(torch.randn(B, H, T, DK, device=dev)).to(dt)
    a_sc = torch.sigmoid(torch.randn(B, H, T, device=dev)).to(dt)
    a_sgn = torch.tanh(torch.randn(B, H, T, DK, device=dev)).to(dt)
    a_grp = torch.sigmoid(torch.randn(B, H, T, DK // 16, device=dev)).to(dt)
    beta = torch.sigmoid(torch.randn(B, H, T, device=dev)).to(dt)
    beta_ext = (2.0 * torch.sigmoid(torch.randn(B, H, T, device=dev))).to(dt)
    beta_w = torch.sigmoid(torch.randn(B, H, T, device=dev)).to(dt)
    readout = torch.sigmoid(torch.randn(B, H, T, DK, device=dev)).to(dt)

    sq, sk, sv = to_s(q), to_s(k), to_s(v)
    sa_ch, sa_sc, sa_sgn, sa_grp = to_s(a_ch), to_s(a_sc), to_s(a_sgn), to_s(a_grp)
    sb, sb_ext, sb_w, sr = to_s(beta), to_s(beta_ext), to_s(beta_w), to_s(readout)

    cases = [
        ("GLA (Gated Linear Attention)", lambda: synop.gla(sq, sk, sv, sa_ch), lambda: ref_delta(q, k, v, a_ch, mode="gla")),
        ("Gated DeltaNet (GDN)", lambda: synop.gated_deltanet(sq, sk, sv, sa_sc, sb), lambda: ref_delta(q, k, v, a_sc, beta, mode="gdn")),
        ("Kimi Delta Attention (KDA)", lambda: synop.kimi_delta_attention(sq, sk, sv, sa_ch, sb), lambda: ref_delta(q, k, v, a_ch, beta, mode="kda")),
        ("Complex-KDA (Signed D + H_t)", lambda: synop.complex_kda(sq, sk, sv, sa_sgn, sb_ext), lambda: ref_delta(q, k, v, a_sgn, beta_ext, mode="ckda")),
        ("Solar Delta Attention (FlashSDA, G=16)", lambda: synop.solar_delta_attention(sq, sk, sv, sa_grp, sb, 16), lambda: ref_delta(q, k, v, a_grp, beta, mode="sda", grp=16)),
        ("Muir (Erase/Write + Matched-Filter)", lambda: synop.muir_attention(sq, sk, sv, sa_ch, sb, sb_w, sr), lambda: ref_delta(q, k, v, a_ch, beta, beta_w, readout, mode="muir")),
    ]
    for name, fn_s, fn_p in cases:
        ms_s = bench_ms(fn_s, warmup=3, iters=15)
        ms_p = bench_ms(fn_p, warmup=1, iters=3)
        print(f"{name:46s} | {ms_s:10.4f} | {ms_p:12.4f} | {ms_p/ms_s:8.2f}x")

    # Mamba-2 SSD
    G, P, N = 2, 128, 64
    x = torch.randn(B, H, T, P, device=dev, dtype=dt) * 0.2
    dt_in = (torch.nn.functional.softplus(torch.randn(B, H, T, device=dev)) * 0.1).to(dt)
    A = (-torch.rand(H, device=dev) - 0.5).float()
    B_in = torch.randn(B, G, T, N, device=dev, dtype=dt) * 0.2
    C_in = torch.randn(B, G, T, N, device=dev, dtype=dt) * 0.2
    D = torch.randn(H, device=dev).float()
    sx, sdt, sA, sB, sC, sD = to_s(x), to_s(dt_in), to_s(A), to_s(B_in), to_s(C_in), to_s(D)

    def ref_mamba2():
        S = torch.zeros(B, H, N, P, device=dev, dtype=torch.float32)
        out = torch.empty_like(x)
        for t in range(T):
            dec = torch.exp(dt_in[:, :, t].float() * A.view(1, H)).unsqueeze(-1).unsqueeze(-1)
            Be = B_in[:, :, t].float().repeat_interleave(H // G, dim=1)
            Ce = C_in[:, :, t].float().repeat_interleave(H // G, dim=1)
            dx = dt_in[:, :, t].float().unsqueeze(-1) * x[:, :, t].float()
            S = S * dec + Be.unsqueeze(-1) * dx.unsqueeze(-2)
            out[:, :, t] = (torch.einsum("bhn,bhnp->bhp", Ce, S) + D.view(1, H, 1) * x[:, :, t].float()).to(dt)
        return out

    ms_s = bench_ms(lambda: synop.mamba2_ssd(sx, sdt, sA, sB, sC, sD), warmup=3, iters=15)
    ms_p = bench_ms(ref_mamba2, warmup=1, iters=3)
    print(f"{'Mamba-2 SSD (B=4,H=8,T=512,P=128,N=64)':46s} | {ms_s:10.4f} | {ms_p:12.4f} | {ms_p/ms_s:8.2f}x")

    # DeepSeek MLA (absorbed dense prefill)
    Sq, Skv, Dc, Dr = 512, 512, 256, 64
    q_nope = torch.randn(B, H, Sq, Dc, device=dev, dtype=dt) * 0.2
    q_pe = torch.randn(B, H, Sq, Dr, device=dev, dtype=dt) * 0.2
    c_kv = torch.randn(B, Skv, Dc, device=dev, dtype=dt) * 0.2
    k_pe = torch.randn(B, Skv, Dr, device=dev, dtype=dt) * 0.2
    scale = 1.0 / math.sqrt(Dc + Dr)
    sqn, sqp, sckv, skpe = to_s(q_nope), to_s(q_pe), to_s(c_kv), to_s(k_pe)
    mask = torch.triu(torch.ones(Sq, Skv, device=dev, dtype=torch.bool), diagonal=1)

    def ref_mla():
        sc = (torch.einsum("bhqd,bkd->bhqk", q_nope.float(), c_kv.float()) + torch.einsum("bhqr,bkr->bhqk", q_pe.float(), k_pe.float())) * scale
        sc = sc.masked_fill(mask, float("-inf"))
        w = torch.softmax(sc, dim=-1)
        return torch.einsum("bhqk,bkd->bhqd", w, c_kv.float()).to(dt)

    ms_s = bench_ms(lambda: synop.mla_attention(sqn, sqp, sckv, skpe, True, scale), warmup=3, iters=15)
    ms_p = bench_ms(ref_mla, warmup=3, iters=15)
    print(f"{'DeepSeek MLA (Absorbed Dc=256,Dr=64,S=512)':46s} | {ms_s:10.4f} | {ms_p:12.4f} | {ms_p/ms_s:8.2f}x")


if __name__ == "__main__":
    main()
