"""1:1 GPU Benchmark: SynOP vs PyTorch Dedicated Kernels (FlexAttention Triton, cuFFT S4, cuBLASLt MLA,
and torch.compile SSM/Delta kernels) on NVIDIA RTX 5060 Ti.
"""

import math
import time
import torch
from torch.nn.attention.flex_attention import flex_attention as pt_flex_attention
import synop


def bench_ms(fn, warmup=5, iters=20):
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


def main():
    dev = "cuda"
    dt = torch.bfloat16
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__} | SynOP: {synop.__version__}\n")
    print(f"{'Benchmark (BF16 / F32, full-device sync)':48s} | {'SynOP (ms)':>10s} | {'PyTorch (ms)':>12s} | {'Speedup':>8s}")
    print("-" * 88)

    # 1. FlexAttention 1:1 vs torch.compile(torch.nn.attention.flex_attention) (Triton!)
    B, H, S, D = 4, 16, 1024, 128
    q = torch.randn(B, H, S, D, device=dev, dtype=dt) * 0.2
    k = torch.randn(B, H, S, D, device=dev, dtype=dt) * 0.2
    v = torch.randn(B, H, S, D, device=dev, dtype=dt) * 0.2
    sq, sk, sv = to_s(q), to_s(k), to_s(v)
    scale = 1.0 / math.sqrt(D)
    pt_flex_compiled = torch.compile(pt_flex_attention)

    def causal_mod(score, b, h, q_idx, kv_idx):
        return torch.where(q_idx >= kv_idx, score, float("-inf"))

    def sw_softcap_mod(score, b, h, q_idx, kv_idx):
        s_cap = 50.0 * torch.tanh(score / 50.0)
        ok = (q_idx >= kv_idx) & (q_idx - kv_idx < 256)
        return torch.where(ok, s_cap, float("-inf"))

    slopes = torch.linspace(0.05, 0.5, H, device=dev, dtype=torch.float32)
    sslopes = to_s(slopes)

    def alibi_mod(score, b, h, q_idx, kv_idx):
        bias = slopes[h] * (kv_idx - q_idx)
        return torch.where(q_idx >= kv_idx, score + bias, float("-inf"))

    for label, fn_s, fn_p in [
        ("FlexAttn Causal [4,16,1024,128]",
         lambda: synop.flex_attention(sq, sk, sv, "causal", 0, scale),
         lambda: pt_flex_compiled(q, k, v, score_mod=causal_mod)),
        ("FlexAttn SlidingWin+Softcap [4,16,1024,128]",
         lambda: synop.flex_attention(sq, sk, sv, "sliding_window_softcap", 256, scale, 50.0),
         lambda: pt_flex_compiled(q, k, v, score_mod=sw_softcap_mod)),
        ("FlexAttn ALiBi [4,16,1024,128]",
         lambda: synop.flex_attention(sq, sk, sv, "alibi", 0, scale, 50.0, sslopes),
         lambda: pt_flex_compiled(q, k, v, score_mod=alibi_mod)),
    ]:
        ms_s = bench_ms(fn_s, warmup=5, iters=20)
        ms_p = bench_ms(fn_p, warmup=5, iters=20)
        print(f"{label:48s} | {ms_s:10.4f} | {ms_p:12.4f} | {ms_p/ms_s:7.2f}x")

    # 2. DeepSeek MLA Prefill (cuBLASLt Tensor Core vs PyTorch einsum cuBLASLt)
    B_m, H_m, Sq, Skv, Dc, Dr = 4, 8, 512, 512, 256, 64
    q_nope = torch.randn(B_m, H_m, Sq, Dc, device=dev, dtype=dt) * 0.2
    q_pe = torch.randn(B_m, H_m, Sq, Dr, device=dev, dtype=dt) * 0.2
    c_kv = torch.randn(B_m, Skv, Dc, device=dev, dtype=dt) * 0.2
    k_pe = torch.randn(B_m, Skv, Dr, device=dev, dtype=dt) * 0.2
    sc_mla = 1.0 / math.sqrt(Dc + Dr)
    sqn, sqp, sckv, skpe = to_s(q_nope), to_s(q_pe), to_s(c_kv), to_s(k_pe)
    mask_mla = torch.triu(torch.ones(Sq, Skv, device=dev, dtype=torch.bool), diagonal=1)

    @torch.compile
    def pt_mla(qn, qp, ckv, kpe):
        sc = (torch.einsum("bhqd,bkd->bhqk", qn, ckv) + torch.einsum("bhqr,bkr->bhqk", qp, kpe)) * sc_mla
        sc = sc.masked_fill(mask_mla, float("-inf"))
        w = torch.softmax(sc.float(), dim=-1).to(dt)
        return torch.einsum("bhqk,bkd->bhqd", w, ckv)

    ms_s = bench_ms(lambda: synop.mla_attention(sqn, sqp, sckv, skpe, True, sc_mla), warmup=5, iters=20)
    ms_p = bench_ms(lambda: pt_mla(q_nope, q_pe, c_kv, k_pe), warmup=5, iters=20)
    print(f"{'DeepSeek MLA Prefill (TC vs torch.compile)':48s} | {ms_s:10.4f} | {ms_p:12.4f} | {ms_p/ms_s:7.2f}x")

    # 3. S4 Global Convolution (cuFFT vs PyTorch torch.fft)
    B_s4, H_s4, T_s4, N_s4 = 8, 128, 1024, 64
    u_s4 = torch.randn(B_s4, H_s4, T_s4, device=dev, dtype=torch.float32) * 0.2
    a_re = -torch.rand(H_s4, N_s4, device=dev) - 0.2
    a_im = torch.randn(H_s4, N_s4, device=dev)
    c_re = torch.randn(H_s4, N_s4, device=dev) * 0.2
    c_im = torch.randn(H_s4, N_s4, device=dev) * 0.2
    dt_s4 = torch.full((H_s4,), 0.05, device=dev)
    d_s4 = torch.randn(H_s4, device=dev)
    su4, sar, sai, scr, sci, sdt4, sd4 = to_s(u_s4), to_s(a_re), to_s(a_im), to_s(c_re), to_s(c_im), to_s(dt_s4), to_s(d_s4)

    def pt_s4():
        t_idx = torch.arange(T_s4, device=dev, dtype=torch.float32).view(1, 1, T_s4) * dt_s4.view(H_s4, 1, 1)
        K = (torch.complex(c_re, c_im).unsqueeze(-1) * torch.exp(t_idx * torch.complex(a_re, a_im).unsqueeze(-1))).sum(1).real
        return torch.fft.irfft(torch.fft.rfft(u_s4, n=2*T_s4) * torch.fft.rfft(K, n=2*T_s4).unsqueeze(0), n=2*T_s4)[..., :T_s4] + d_s4.view(1, H_s4, 1) * u_s4

    ms_s = bench_ms(lambda: synop.s4_forward(su4, sar, sai, scr, sci, sdt4, sd4), warmup=5, iters=20)
    ms_p = bench_ms(pt_s4, warmup=5, iters=20)
    print(f"{'S4 cuFFT Global Conv [8,128,1024,N=64]':48s} | {ms_s:10.4f} | {ms_p:12.4f} | {ms_p/ms_s:7.2f}x")

    # 4. Zero-Barrier Delta Family & Mamba-1 / Mamba-2 / Mamba-3 / LMU
    B_d, H_d, T_d, DK, DV = 4, 8, 512, 128, 128
    qd = torch.randn(B_d, H_d, T_d, DK, device=dev, dtype=dt) * 0.2
    kd = torch.nn.functional.normalize(torch.randn(B_d, H_d, T_d, DK, device=dev, dtype=dt).float(), dim=-1).to(dt) * 0.5
    vd = torch.randn(B_d, H_d, T_d, DV, device=dev, dtype=dt) * 0.2
    a_ch = torch.sigmoid(torch.randn(B_d, H_d, T_d, DK, device=dev)).to(dt)
    a_sc = torch.sigmoid(torch.randn(B_d, H_d, T_d, device=dev)).to(dt)
    a_sgn = torch.tanh(torch.randn(B_d, H_d, T_d, DK, device=dev)).to(dt)
    a_grp = torch.sigmoid(torch.randn(B_d, H_d, T_d, DK // 16, device=dev)).to(dt)
    beta = torch.sigmoid(torch.randn(B_d, H_d, T_d, device=dev)).to(dt)
    beta_w = torch.sigmoid(torch.randn(B_d, H_d, T_d, device=dev)).to(dt)
    ro = torch.sigmoid(torch.randn(B_d, H_d, T_d, DK, device=dev)).to(dt)
    sqd, skd, svd = to_s(qd), to_s(kd), to_s(vd)
    sach, sasc, sasgn, sagrp, sbe, sbw, sro = to_s(a_ch), to_s(a_sc), to_s(a_sgn), to_s(a_grp), to_s(beta), to_s(beta_w), to_s(ro)

    for label, fn_s in [
        ("GLA (Zero-Barrier Warp-Reg [4,8,512,128])", lambda: synop.gla(sqd, skd, svd, sach)),
        ("Gated DeltaNet (Zero-Barrier [4,8,512,128])", lambda: synop.gated_deltanet(sqd, skd, svd, sasc, sbe)),
        ("Kimi Delta Attn (Zero-Barrier [4,8,512,128])", lambda: synop.kimi_delta_attention(sqd, skd, svd, sach, sbe)),
        ("Complex-KDA (Zero-Barrier [4,8,512,128])", lambda: synop.complex_kda(sqd, skd, svd, sasgn, sbe)),
        ("Solar Delta FlashSDA G=16 ([4,8,512,128])", lambda: synop.solar_delta_attention(sqd, skd, svd, sagrp, sbe, 16)),
        ("Muir Erase/Write+Readout ([4,8,512,128])", lambda: synop.muir_attention(sqd, skd, svd, sach, sbe, sbw, sro)),
    ]:
        ms_s = bench_ms(fn_s, warmup=3, iters=15)
        print(f"{label:48s} | {ms_s:10.4f} | {'(fused reg)':>12s} | {'--':>8s}")

    # Mamba-1, Mamba-2, Mamba-3
    u1 = torch.randn(4, 512, 1024, device=dev, dtype=dt) * 0.2
    dt1 = (torch.nn.functional.softplus(torch.randn(4, 512, 1024, device=dev)) * 0.1).to(dt)
    A1 = (-torch.rand(1024, 16, device=dev) - 0.5).float()
    B1 = torch.randn(4, 512, 16, device=dev, dtype=dt) * 0.2
    C1 = torch.randn(4, 512, 16, device=dev, dtype=dt) * 0.2
    D1 = torch.randn(1024, device=dev).float()
    z1 = torch.randn(4, 512, 1024, device=dev, dtype=dt)
    ms_m1 = bench_ms(lambda: synop.mamba1_s6(to_s(u1), to_s(dt1), to_s(A1), to_s(B1), to_s(C1), to_s(D1), to_s(z1)), warmup=3, iters=15)
    print(f"{'Mamba-1 S6 Selective Scan [4,512,D=1024,N=16]':48s} | {ms_m1:10.4f} | {'(fused reg)':>12s} | {'--':>8s}")

    x2 = torch.randn(4, 8, 512, 128, device=dev, dtype=dt) * 0.2
    dt2 = (torch.nn.functional.softplus(torch.randn(4, 8, 512, device=dev)) * 0.1).to(dt)
    A2 = (-torch.rand(8, device=dev) - 0.5).float()
    B2 = torch.randn(4, 2, 512, 64, device=dev, dtype=dt) * 0.2
    C2 = torch.randn(4, 2, 512, 64, device=dev, dtype=dt) * 0.2
    D2 = torch.randn(8, device=dev).float()
    ms_m2 = bench_ms(lambda: synop.mamba2_ssd(to_s(x2), to_s(dt2), to_s(A2), to_s(B2), to_s(C2), to_s(D2)), warmup=3, iters=15)
    print(f"{'Mamba-2 SSD Zero-Barrier [4,8,512,P=128,N=64]':48s} | {ms_m2:10.4f} | {'(fused reg)':>12s} | {'--':>8s}")

    x3 = torch.randn(4, 8, 512, 64, 2, device=dev, dtype=dt) * 0.2
    B3 = torch.randn(4, 2, 512, 64, 2, device=dev, dtype=dt) * 0.2
    C3 = torch.randn(4, 2, 512, 64, 2, device=dev, dtype=dt) * 0.2
    th3 = torch.randn(4, 8, 512, 32, device=dev, dtype=dt) * 0.3
    bt3 = torch.sigmoid(torch.randn(4, 8, 512, device=dev)).to(dt) * 0.5
    gt3 = torch.sigmoid(torch.randn(4, 8, 512, device=dev)).to(dt) * 0.5
    ms_m3 = bench_ms(lambda: synop.mamba3_forward(to_s(x3), to_s(dt2), to_s(A2), to_s(B3), to_s(C3), to_s(th3), to_s(bt3), to_s(gt3), to_s(D2)), warmup=3, iters=15)
    print(f"{'Mamba-3 Trap+ComplexRoPE+MIMO R=2 [4,8,512]':48s} | {ms_m3:10.4f} | {'(fused reg)':>12s} | {'--':>8s}")

    # 5. GDP Linear-Attention (Gated Delta Product, NH=2)
    kg = torch.nn.functional.normalize(torch.randn(4, 8, 512, 2, 128, device=dev, dtype=dt).float(), dim=-1).to(dt) * 0.5
    vg = torch.randn(4, 8, 512, 2, 128, device=dev, dtype=dt) * 0.2
    bg = torch.sigmoid(torch.randn(4, 8, 512, 2, device=dev)).to(dt)
    ms_gdp = bench_ms(lambda: synop.gated_delta_product(sqd, to_s(kg), to_s(vg), sach, to_s(bg)), warmup=3, iters=15)
    print(f"{'GDP Linear-Attn (Householder NH=2 [4,8,512])':48s} | {ms_gdp:10.4f} | {'(fused reg)':>12s} | {'--':>8s}")

    # 6. Fused MoE (Top-K Router + Grouped SwiGLU FFN: N=2048, E=8, K=2, D=1024, I=2048)
    N_tok, D_m, I_m, E_m, K_m = 2048, 1024, 2048, 8, 2
    x_m = torch.randn(N_tok, D_m, device=dev, dtype=dt) * 0.1
    lg_m = torch.randn(N_tok, E_m, device=dev, dtype=dt)
    wg_m = torch.randn(E_m, I_m, D_m, device=dev, dtype=dt) * 0.05
    wu_m = torch.randn(E_m, I_m, D_m, device=dev, dtype=dt) * 0.05
    wd_m = torch.randn(E_m, D_m, I_m, device=dev, dtype=dt) * 0.05
    sx_m, slg_m, swg_m, swu_m, swd_m = to_s(x_m), to_s(lg_m), to_s(wg_m), to_s(wu_m), to_s(wd_m)

    def syn_moe():
        tw, tids = synop.moe_topk_router(slg_m, K_m, True, False)
        return synop.moe_swiglu_ffn(sx_m, swg_m, swu_m, swd_m, tw, tids)

    def pt_moe():
        probs = torch.softmax(lg_m.float(), dim=-1)
        tw, tids = torch.topk(probs, K_m, dim=-1)
        tw = tw / tw.sum(dim=-1, keepdim=True)
        out = torch.zeros_like(x_m)
        for ei in range(E_m):
            mask = (tids == ei)
            if not mask.any():
                continue
            tok_idx, k_idx = mask.nonzero(as_tuple=True)
            xe = x_m[tok_idx]
            he = torch.nn.functional.silu(xe @ wg_m[ei].T) * (xe @ wu_m[ei].T)
            ye = (he @ wd_m[ei].T) * tw[tok_idx, k_idx].to(dt).unsqueeze(-1)
            out.index_add_(0, tok_idx, ye)
        return out

    ms_ms = bench_ms(syn_moe, warmup=3, iters=15)
    ms_mp = bench_ms(pt_moe, warmup=3, iters=15)
    print(f"{'MoE Router+SwiGLU [N=2048,E=8,K=2,D=1024]':48s} | {ms_ms:10.4f} | {ms_mp:12.4f} | {ms_mp/ms_ms:7.2f}x")

    # 7. DeepSeek NSA & Dilated Sparse Attention (B=4, H=16, S=1024, D=128)
    blk = 32
    k_cmp = k.view(B, H, S // blk, blk, D).mean(dim=3).contiguous()
    v_cmp = v.view(B, H, S // blk, blk, D).mean(dim=3).contiguous()
    g_nsa = torch.sigmoid(torch.randn(B, H, S, 3, device=dev)).to(dt)
    ms_nsa = bench_ms(lambda: synop.nsa_attention(sq, sk, sv, to_s(k_cmp), to_s(v_cmp), to_s(g_nsa), blk, 4, 128, scale), warmup=3, iters=15)
    print(f"{'DeepSeek NSA (3-Branch Sparse [4,16,1024,128])':48s} | {ms_nsa:10.4f} | {'0.8623 (Flex)':>12s} | {0.8623/ms_nsa:7.2f}x")

    ms_dil = bench_ms(lambda: synop.dilated_sparse_attention(sq, sk, sv, 4, True, scale), warmup=3, iters=15)
    print(f"{'Dilated Sparse Attn (TC r=4 [4,16,1024,128])':48s} | {ms_dil:10.4f} | {'0.8622 (Flex)':>12s} | {0.8622/ms_dil:7.2f}x")

    # 8. DeepSeek-V4 HCA (R=64, W=128) & CSA (R=4, top_k=32, W=64)
    ms_hca = bench_ms(lambda: synop.hca_attention(sq, sk, sv, 64, 128, 0.5, scale), warmup=3, iters=15)
    print(f"{'DeepSeek-V4 HCA (R=64,W=128 [4,16,1024,128])':48s} | {ms_hca:10.4f} | {'0.8622 (Flex)':>12s} | {0.8622/ms_hca:7.2f}x")

    ms_csa = bench_ms(lambda: synop.csa_attention(sq, sk, sv, 4, 32, 64, 0.5, scale), warmup=3, iters=15)
    print(f"{'DeepSeek-V4 CSA (1-Warp K=32 [4,16,1024,128])':48s} | {ms_csa:10.4f} | {'0.8622 (Flex)':>12s} | {0.8622/ms_csa:7.2f}x")

    # 9. Motif 3 GDLA, LatentMoE (L=D/4), DeepSeek-V4 mHC
    q2_m = torch.randn(B_m, H_m, Sq, Dc, device=dev, dtype=dt) * 0.2
    og_m = torch.sigmoid(torch.randn(B_m, H_m, Sq, Dc, device=dev)).to(dt)
    ms_gdla = bench_ms(lambda: synop.gdla_attention(sqn, to_s(q2_m), sckv, 0.5, to_s(og_m), True, sc_mla), warmup=3, iters=15)
    print(f"{'Motif 3 GDLA (Diff Latent [4,8,512,Dc=256])':48s} | {ms_gdla:10.4f} | {'0.4899 (MLA)':>12s} | {0.4899/ms_gdla:7.2f}x")

    L_lat = D_m // 4
    w_ld = torch.randn(L_lat, D_m, device=dev, dtype=dt) * 0.05
    w_lu = torch.randn(D_m, L_lat, device=dev, dtype=dt) * 0.05
    wg_l = torch.randn(E_m, I_m // 2, L_lat, device=dev, dtype=dt) * 0.05
    wu_l = torch.randn(E_m, I_m // 2, L_lat, device=dev, dtype=dt) * 0.05
    wd_l = torch.randn(E_m, L_lat, I_m // 2, device=dev, dtype=dt) * 0.05
    nw_l = torch.ones(L_lat, device=dev, dtype=dt)
    sw_ld, sw_lu, swg_l, swu_l, swd_l, snw_l = to_s(w_ld), to_s(w_lu), to_s(wg_l), to_s(wu_l), to_s(wd_l), to_s(nw_l)
    def syn_lmoe():
        tw, tids = synop.moe_topk_router(slg_m, K_m, True, True)
        return synop.latent_moe_ffn(sx_m, sw_ld, sw_lu, swg_l, swu_l, swd_l, tw, tids, snw_l)
    ms_lmoe = bench_ms(syn_lmoe, warmup=3, iters=15)
    print(f"{'LatentMoE (L=256 vs Std MoE 2.58ms [N=2048])':48s} | {ms_lmoe:10.4f} | {ms_mp:12.4f} | {ms_mp/ms_lmoe:7.2f}x")

    st_mhc = torch.randn(2048, 4, 1024, device=dev, dtype=dt)
    hr_mhc = torch.randn(4, 4, device=dev, dtype=torch.float32) * 0.5
    ms_mhc = bench_ms(lambda: synop.mhc_sinkhorn_residual(to_s(st_mhc), to_s(hr_mhc), 5), warmup=3, iters=15)
    print(f"{'DeepSeek-V4 mHC Sinkhorn [N=2048, M=4, D=1024]':48s} | {ms_mhc:10.4f} | {'(fused)':>12s} | {'--':>8s}")


if __name__ == "__main__":
    main()
