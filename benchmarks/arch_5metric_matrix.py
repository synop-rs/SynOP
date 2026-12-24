#!/usr/bin/env python3
"""SynOP All-Architecture 5-Metric + Multi-DType Benchmark Matrix.

Measures and records 5 core resource/speed metrics across all supported dtypes:
  1. CPU (%)      : Host process CPU utilization during CPU execution
  2. RAM (MB)     : Host RSS delta / peak during execution (/proc/self/status VmRSS)
  3. VRAM (MB)    : Driver-level GPU VRAM delta via torch.cuda.mem_get_info()
  4. CPU (ms)     : SynOP CPU latency (ms)
  5. GPU (ms)     : SynOP GPU latency (ms) vs PyTorch reference (ms) & speedup ratio

Outputs:
  - Markdown report table (default: benchmarks/results/arch_matrix_baseline.md)
  - JSON snapshot for longitudinal optimization tracking (.json)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.nn.functional as F
import synop


def _rss_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def _vram_used_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    torch.cuda.synchronize()
    free_b, total_b = torch.cuda.mem_get_info()
    return (total_b - free_b) / (1024.0 * 1024.0)


def _to_synop(t: torch.Tensor, device: str) -> synop.Tensor:
    if device == "cuda":
        return synop.from_dlpack(t.contiguous().cuda())
    return synop.from_dlpack(t.contiguous().cpu())


def _bench_gpu(fn: Callable[[], object], warmup: int = 5, iters: int = 25) -> tuple[float, float]:
    """Returns (latency_ms, vram_delta_mb)."""
    for _ in range(warmup):
        _ = fn()
    torch.cuda.synchronize()
    v0 = _vram_used_mb()
    t0 = time.perf_counter()
    peak_v = v0
    for i in range(iters):
        out = fn()
        if i == 0:
            peak_v = max(peak_v, _vram_used_mb())
        del out
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / iters
    return ms, max(0.0, peak_v - v0)


def _bench_cpu(fn: Callable[[], object], warmup: int = 1, iters: int = 3) -> tuple[float, float, float]:
    """Returns (latency_ms, cpu_util_pct, ram_delta_mb)."""
    for _ in range(warmup):
        _ = fn()
    gc.collect()
    r0 = _rss_mb()
    c0 = time.process_time()
    t0 = time.perf_counter()
    peak_r = r0
    for i in range(iters):
        out = fn()
        if i == 0:
            peak_r = max(peak_r, _rss_mb())
        del out
    wall = max(time.perf_counter() - t0, 1e-9)
    cpu_t = time.process_time() - c0
    ms = wall * 1000.0 / iters
    cpu_pct = (cpu_t / wall) * 100.0
    return ms, cpu_pct, max(0.0, peak_r - r0)


@dataclass
class BenchRow:
    domain: str
    op: str
    shape: str
    dtype: str
    cpu_ms: Optional[float]
    cpu_pct: Optional[float]
    ram_delta_mb: float
    vram_delta_mb: float
    gpu_ms: Optional[float]
    pt_gpu_ms: Optional[float]
    speedup: Optional[float]
    status: str = "OK"


DTYPE_MAP = {
    "F32": torch.float32,
    "BF16": torch.bfloat16,
    "F16": torch.float16,
}


def build_cases():
    """Returns list of (domain, op, shape_desc, dtypes, factory_fn).

    factory_fn(device, torch_dtype) -> (synop_fn, pt_gpu_fn_or_None)
    """
    cases = []

    def add(domain, op, shape, dtypes, factory):
        cases.append((domain, op, shape, dtypes, factory))

    # --- 1. Linear Attention / DeltaNet ---
    def mk_gla(dev, dt):
        q = torch.randn(2, 4, 128, 64, dtype=dt)
        k = torch.randn(2, 4, 128, 64, dtype=dt)
        v = torch.randn(2, 4, 128, 64, dtype=dt)
        g = torch.randn(2, 4, 128, 64, dtype=dt) * 0.1 - 1.0
        sq, sk, sv, sg = (_to_synop(x, dev) for x in (q, k, v, g))
        return (lambda: synop.gla(sq, sk, sv, sg)), None

    add("Seq/Delta", "gla", "B2,H4,S128,D64", ["F32", "BF16", "F16"], mk_gla)

    def mk_gdn(dev, dt):
        q = torch.randn(2, 4, 128, 64, dtype=dt)
        k = F.normalize(torch.randn(2, 4, 128, 64, dtype=torch.float32), dim=-1).to(dt)
        v = torch.randn(2, 4, 128, 64, dtype=dt)
        alpha = torch.sigmoid(torch.randn(2, 4, 128, dtype=dt))
        beta = torch.sigmoid(torch.randn(2, 4, 128, dtype=dt))
        sq, sk, sv, sa, sb = (_to_synop(x, dev) for x in (q, k, v, alpha, beta))
        return (lambda: synop.gated_deltanet(sq, sk, sv, sa, sb)), None

    add("Seq/Delta", "gated_deltanet", "B2,H4,S128,D64", ["F32", "BF16"], mk_gdn)

    def mk_kda(dev, dt):
        q = torch.randn(2, 4, 128, 64, dtype=dt)
        k = F.normalize(torch.randn(2, 4, 128, 64, dtype=torch.float32), dim=-1).to(dt)
        v = torch.randn(2, 4, 128, 64, dtype=dt)
        alpha = torch.sigmoid(torch.randn(2, 4, 128, 64, dtype=dt))
        beta = torch.sigmoid(torch.randn(2, 4, 128, dtype=dt))
        sq, sk, sv, sa, sb = (_to_synop(x, dev) for x in (q, k, v, alpha, beta))
        return (lambda: synop.kimi_delta_attention(sq, sk, sv, sa, sb)), None

    add("Seq/Delta", "kimi_delta_attn", "B2,H4,S128,D64", ["F32", "BF16"], mk_kda)

    def mk_gdla(dev, dt):
        q1 = torch.randn(2, 4, 128, 64, dtype=dt) * 0.2
        q2 = torch.randn(2, 4, 128, 64, dtype=dt) * 0.2
        c_kv = torch.randn(2, 128, 64, dtype=dt) * 0.2
        ogate = torch.sigmoid(torch.randn(2, 4, 128, 64, dtype=dt))
        sq1, sq2, sckv, sog = (_to_synop(x, dev) for x in (q1, q2, c_kv, ogate))
        return (lambda: synop.gdla_attention(sq1, sq2, sckv, 0.4, sog, True, 1.0 / 8.0)), None

    add("Seq/Delta", "gdla_attention", "B2,H4,S128,Dc64", ["F32", "BF16"], mk_gdla)

    # --- 2. SSM / Flex / MLA ---
    def mk_mamba2(dev, dt):
        x = torch.randn(2, 4, 128, 64, dtype=dt)
        dt_t = F.softplus(torch.randn(2, 4, 128, dtype=dt))
        a = -torch.rand(4, dtype=torch.float32) - 0.1
        b = torch.randn(2, 4, 128, 16, dtype=dt)
        c = torch.randn(2, 4, 128, 16, dtype=dt)
        sx, sdt, sa, sb, sc = (_to_synop(t, dev) for t in (x, dt_t, a, b, c))
        return (lambda: synop.mamba2_ssd(sx, sdt, sa, sb, sc)), None

    add("SSM/Flex", "mamba2_ssd", "B2,H4,S128,P64,N16", ["F32", "BF16"], mk_mamba2)

    def mk_mamba3(dev, dt):
        x = torch.randn(2, 4, 64, 16, 2, dtype=dt) * 0.2
        dt_t = F.softplus(torch.randn(2, 4, 64, dtype=dt)) * 0.1
        a = -torch.rand(4, dtype=torch.float32) - 0.5
        b = torch.randn(2, 2, 64, 16, 2, dtype=dt) * 0.2
        c = torch.randn(2, 2, 64, 16, 2, dtype=dt) * 0.2
        theta = torch.randn(2, 4, 64, 8, dtype=dt) * 0.2
        beta = torch.sigmoid(torch.randn(2, 4, 64, dtype=dt)) * 0.5
        gamma = torch.sigmoid(torch.randn(2, 4, 64, dtype=dt)) * 0.5
        d_skip = torch.randn(4, dtype=torch.float32)
        sx, sdt, sa, sb, sc, st, sbe, sga, sd = (
            _to_synop(t, dev) for t in (x, dt_t, a, b, c, theta, beta, gamma, d_skip)
        )
        return (lambda: synop.mamba3_forward(sx, sdt, sa, sb, sc, st, sbe, sga, sd)), None

    add("SSM/Flex", "mamba3_forward", "B2,H4,S64,P16,N16,R2", ["F32", "BF16"], mk_mamba3)

    def mk_flex(dev, dt):
        q = torch.randn(2, 8, 512, 64, dtype=dt)
        k = torch.randn(2, 8, 512, 64, dtype=dt)
        v = torch.randn(2, 8, 512, 64, dtype=dt)
        sq, sk, sv = (_to_synop(t, dev) for t in (q, k, v))
        pt_fn = None
        if dev == "cuda":
            qc, kc, vc = q.cuda(), k.cuda(), v.cuda()
            pt_fn = lambda: F.scaled_dot_product_attention(qc, kc, vc, is_causal=True)
        return (lambda: synop.flex_attention(sq, sk, sv, "causal", 0, None)), pt_fn

    add("SSM/Flex", "flex_attention", "B2,H8,S512,D64", ["F32", "BF16", "F16"], mk_flex)

    # --- 3. MoE / Sparse / mHC ---
    def mk_moe_router(dev, dt):
        logits = torch.randn(512, 64, dtype=dt)
        sl = _to_synop(logits, dev)
        pt_fn = None
        if dev == "cuda":
            lc = logits.cuda()
            pt_fn = lambda: torch.topk(torch.softmax(lc.float(), dim=-1), 8, dim=-1)
        return (lambda: synop.moe_topk_router(sl, 8)), pt_fn

    add("MoE/Sparse", "moe_topk_router", "T512,E64,K8", ["F32", "BF16"], mk_moe_router)

    def mk_latent_moe(dev, dt):
        x = torch.randn(256, 256, dtype=dt) * 0.2
        w_down = torch.randn(64, 256, dtype=dt) * 0.05
        w_up = torch.randn(256, 64, dtype=dt) * 0.05
        w_gate = torch.randn(8, 128, 64, dtype=dt) * 0.05
        w_u = torch.randn(8, 128, 64, dtype=dt) * 0.05
        w_d = torch.randn(8, 64, 128, dtype=dt) * 0.05
        norm_w = torch.ones(64, dtype=dt)
        ids = torch.randint(0, 8, (256, 2), dtype=torch.int32)
        wts = torch.softmax(torch.randn(256, 2, dtype=torch.float32), dim=-1)
        sx, swd, swu, swg, swup, swdn, swts, sids, snw = (
            _to_synop(t, dev) for t in (x, w_down, w_up, w_gate, w_u, w_d, wts, ids, norm_w)
        )
        return (lambda: synop.latent_moe_ffn(sx, swd, swu, swg, swup, swdn, swts, sids, snw)), None

    add("MoE/Sparse", "latent_moe_ffn", "T256,D256,L64,E8", ["F32", "BF16"], mk_latent_moe)

    def mk_mhc(dev, dt):
        streams = torch.randn(512, 4, 256, dtype=dt)
        h_raw = torch.randn(4, 4, dtype=torch.float32) * 0.5
        ss, sh = _to_synop(streams, dev), _to_synop(h_raw, dev)
        return (lambda: synop.mhc_sinkhorn_residual(ss, sh, 10)), None

    add("MoE/Sparse", "mhc_sinkhorn", "N512,M4,D256", ["F32", "BF16", "F16"], mk_mhc)

    # --- 4. Vision / SAM 2-3 / DINOv2-3 ---
    def mk_adaln(dev, dt):
        x = torch.randn(1024, 768, dtype=dt)
        sh = torch.randn(1024, 768, dtype=dt)
        sc = torch.randn(1024, 768, dtype=dt)
        gt = torch.randn(1024, 768, dtype=dt)
        rs = torch.randn(1024, 768, dtype=dt)
        sx, ssh, ssc, sgt, srs = (_to_synop(t, dev) for t in (x, sh, sc, gt, rs))
        pt_fn = None
        if dev == "cuda":
            xc, shc, scc, gtc, rsc = (t.cuda() for t in (x, sh, sc, gt, rs))
            pt_fn = lambda: rsc + gtc * (F.layer_norm(xc, (768,)) * (1.0 + scc) + shc)
        return (lambda: synop.adaln_zero(sx, ssh, ssc, sgt, srs, 1e-6)), pt_fn

    add("Vision/SAM/DINO", "adaln_zero", "N1024,D768", ["F32", "BF16", "F16"], mk_adaln)

    def mk_mrope(dev, dt):
        x = torch.randn(2, 8, 256, 64, dtype=dt)
        pt = torch.arange(256, dtype=torch.float32).unsqueeze(0).expand(2, -1).contiguous()
        ph = pt.clone()
        pw = pt.clone()
        sx, spt, sph, spw = (_to_synop(t, dev) for t in (x, pt, ph, pw))
        return (lambda: synop.mrope_3d(sx, spt, sph, spw, 10000.0)), None

    add("Vision/SAM/DINO", "mrope_3d", "B2,H8,S256,D64", ["F32", "BF16", "F16"], mk_mrope)

    def mk_natten(dev, dt):
        q = torch.randn(1, 8, 16, 16, 64, dtype=dt)
        k = torch.randn(1, 8, 16, 16, 64, dtype=dt)
        v = torch.randn(1, 8, 16, 16, 64, dtype=dt)
        sq, sk, sv = (_to_synop(t, dev) for t in (q, k, v))
        return (lambda: synop.natten_2d(sq, sk, sv, 5)), None

    add("Vision/SAM/DINO", "natten_2d", "B1,H8,16x16,D64,K5", ["F32", "BF16", "F16"], mk_natten)

    def mk_roi(dev, dt):
        feat = torch.randn(2, 128, 32, 32, dtype=torch.float32)
        rois = torch.cat([torch.zeros(64, 1), torch.rand(64, 2) * 16, torch.rand(64, 2) * 16 + 16], dim=1)
        sf, sr = _to_synop(feat, dev), _to_synop(rois, dev)
        return (lambda: synop.roi_align_2d(sf, sr, 7, 7, 1.0, 2)), None

    add("Vision/SAM/DINO", "roi_align_2d", "M64,C128,32x32->7x7", ["F32"], mk_roi)

    def mk_sam_mem(dev, dt):
        q = torch.randn(2, 8, 256, 64, dtype=dt)
        k = torch.randn(2, 8, 1024, 64, dtype=dt)
        v = torch.randn(2, 8, 1024, 64, dtype=dt)
        sq, sk, sv = (_to_synop(t, dev) for t in (q, k, v))
        pt_fn = None
        if dev == "cuda":
            qc, kc, vc = q.cuda(), k.cuda(), v.cuda()
            pt_fn = lambda: F.scaled_dot_product_attention(qc, kc, vc)
        return (lambda: synop.sam_memory_attention(sq, sk, sv)), pt_fn

    add("Vision/SAM/DINO", "sam_memory_attn", "B2,H8,Sq256,Sm1024,D64", ["F32", "BF16", "F16"], mk_sam_mem)

    def mk_sam_tw(dev, dt):
        qp = torch.randn(2, 8, 32, 64, dtype=dt)
        ki = torch.randn(2, 8, 1024, 64, dtype=dt)
        vi = torch.randn(2, 8, 1024, 64, dtype=dt)
        sqp, ski, svi = (_to_synop(t, dev) for t in (qp, ki, vi))
        pt_fn = None
        if dev == "cuda":
            qpc, kic, vic = qp.cuda(), ki.cuda(), vi.cuda()
            def pt_tw():
                qo = F.scaled_dot_product_attention(qpc, kic, vic)
                return qo, F.scaled_dot_product_attention(kic, qo, qo)
            pt_fn = pt_tw
        return (lambda: synop.sam_two_way_attention(sqp, ski, svi)), pt_fn

    add("Vision/SAM/DINO", "sam_two_way_attn", "B2,H8,Sp32,Si1024,D64", ["F32", "BF16", "F16"], mk_sam_tw)

    def mk_koleo(dev, dt):
        x = torch.randn(256, 384, dtype=torch.float32)
        sx = _to_synop(x, dev)
        pt_fn = None
        if dev == "cuda":
            xc = x.cuda()
            def pt_kl():
                xn = F.normalize(xc, dim=-1)
                d = xn @ xn.T
                d.fill_diagonal_(-2.0)
                return (-torch.log(torch.clamp(2.0 - 2.0 * d.max(dim=-1).values, min=0.0).sqrt() + 1e-8)).mean()
            pt_fn = pt_kl
        return (lambda: synop.dino_koleo_loss(sx, 1e-8)), pt_fn

    add("Vision/SAM/DINO", "dino_koleo_loss", "N256,D384", ["F32"], mk_koleo)

    def mk_sinkhorn(dev, dt):
        lg = torch.randn(256, 1024, dtype=torch.float32)
        slg = _to_synop(lg, dev)
        pt_fn = None
        if dev == "cuda":
            lc = lg.cuda()
            def pt_sk():
                Q = torch.exp((lc - lc.max()) / 0.05)
                for _ in range(3):
                    Q = Q / Q.sum(dim=0, keepdim=True) * (256.0 / 1024.0)
                    Q = Q / Q.sum(dim=1, keepdim=True)
                return Q
            pt_fn = pt_sk
        return (lambda: synop.dino_sinkhorn_knopp(slg, 0.05, 3)), pt_fn

    add("Vision/SAM/DINO", "dino_sinkhorn", "N256,K1024,I3", ["F32"], mk_sinkhorn)

    # --- 5. Video / World Models ---
    def mk_c3d(dev, dt):
        x = torch.randn(1, 16, 6, 16, 16, dtype=dt)
        w = torch.randn(16, 16, 3, 3, 3, dtype=dt)
        sx, sw = _to_synop(x, dev), _to_synop(w, dev)
        pt_fn = None
        if dev == "cuda":
            xc, wc = x.cuda(), w.cuda()
            pt_fn = lambda: F.conv3d(F.pad(xc, (1, 1, 1, 1, 2, 0)), wc)
        return (lambda: synop.causal_conv3d(sx, sw, None, (1, 1, 1), (1, 1))), pt_fn

    add("Video/World", "causal_conv3d", "1x16x6x16x16,k3", ["F32", "BF16"], mk_c3d)

    def mk_patch3d(dev, dt):
        x = torch.randn(2, 16, 8, 32, 32, dtype=dt)
        sx = _to_synop(x, dev)
        pt_fn = None
        if dev == "cuda":
            xc = x.cuda()
            pt_fn = lambda: xc.view(2, 16, 4, 2, 16, 2, 16, 2).permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(2, 1024, 128).contiguous()
        return (lambda: synop.patchify_3d(sx, 2, 2, 2)), pt_fn

    add("Video/World", "patchify_3d", "2x16x8x32x32,p2", ["F32", "BF16", "F16"], mk_patch3d)

    def mk_sta3d(dev, dt):
        q = torch.randn(1, 4, 4, 8, 8, 64, dtype=dt)
        k = torch.randn(1, 4, 4, 8, 8, 64, dtype=dt)
        v = torch.randn(1, 4, 4, 8, 8, 64, dtype=dt)
        sq, sk, sv = (_to_synop(t, dev) for t in (q, k, v))
        return (lambda: synop.video_sta_3d(sq, sk, sv, 3, 3, 3)), None

    add("Video/World", "video_sta_3d", "1x4x4x8x8,D64,w3", ["F32", "BF16", "F16"], mk_sta3d)

    # --- 6. Audio / Speech ---
    def mk_stft(dev, dt):
        wav = torch.randn(2, 8000, dtype=torch.float32)
        fb = torch.rand(80, 257, dtype=torch.float32)
        sw, sf = _to_synop(wav, dev), _to_synop(fb, dev)
        return (lambda: synop.stft_log_mel(sw, sf, 512, 160, 400)), None

    add("Audio/Speech", "stft_log_mel", "B2,L8000,M80", ["F32"], mk_stft)

    def mk_rvq(dev, dt):
        x = torch.randn(256, 64, dtype=torch.float32)
        cb = torch.randn(4, 128, 64, dtype=torch.float32)
        sx, scb = _to_synop(x, dev), _to_synop(cb, dev)
        return (lambda: synop.rvq_quantize(sx, scb)), None

    add("Audio/Speech", "rvq_quantize", "N256,L4,C128,D64", ["F32"], mk_rvq)

    def mk_fsq(dev, dt):
        x = torch.randn(4096, 6, dtype=torch.float32)
        lv = torch.tensor([8, 5, 5, 5, 5, 5], dtype=torch.int32)
        sx, slv = _to_synop(x, dev), _to_synop(lv, dev)
        return (lambda: synop.fsq_quantize(sx, slv)), None

    add("Audio/Speech", "fsq_quantize", "N4096,D6", ["F32"], mk_fsq)

    def mk_conformer(dev, dt):
        x = torch.randn(4, 128, 256, dtype=dt)
        p1 = torch.randn(512, 256, dtype=dt) * 0.05
        dw = torch.randn(256, 15, dtype=dt) * 0.05
        p2 = torch.randn(256, 256, dtype=dt) * 0.05
        sx, sp1, sdw, sp2 = (_to_synop(t, dev) for t in (x, p1, dw, p2))
        pt_fn = None
        if dev == "cuda":
            xc, p1c, dwc, p2c = (t.cuda() for t in (x, p1, dw, p2))
            def pt_cf():
                h = F.glu(F.linear(xc, p1c), dim=-1).transpose(1, 2)
                h = F.conv1d(h, dwc.unsqueeze(1), padding=7, groups=256).transpose(1, 2)
                return F.linear(F.silu(h), p2c)
            pt_fn = pt_cf
        return (lambda: synop.conformer_conv_module(sx, sp1, sdw, sp2)), pt_fn

    add("Audio/Speech", "conformer_conv", "B4,T128,D256,K15", ["F32", "BF16"], mk_conformer)

    def mk_ctc(dev, dt):
        lp = F.log_softmax(torch.randn(100, 16, 64, dtype=torch.float32), dim=-1)
        tg = torch.randint(1, 64, (16, 32), dtype=torch.int32)
        il = torch.full((16,), 100, dtype=torch.int32)
        tl = torch.full((16,), 32, dtype=torch.int32)
        slp, stg, sil, stl = (_to_synop(t, dev) for t in (lp, tg, il, tl))
        pt_fn = None
        if dev == "cuda":
            lpc, tgc, ilc, tlc = (t.cuda() for t in (lp, tg, il, tl))
            pt_fn = lambda: F.ctc_loss(lpc, tgc, ilc, tlc, blank=0, reduction="none")
        return (lambda: synop.ctc_loss_gpu(slp, stg, sil, stl, 0)), pt_fn

    add("Audio/Speech", "ctc_loss_gpu", "T100,B16,V64,L32", ["F32"], mk_ctc)

    # --- 7. 3D / GNN / SciML ---
    def mk_knn(dev, dt):
        q = torch.randn(2, 256, 3, dtype=torch.float32)
        s = torch.randn(2, 512, 3, dtype=torch.float32)
        sq, ss = _to_synop(q, dev), _to_synop(s, dev)
        pt_fn = None
        if dev == "cuda":
            qc, sc = q.cuda(), s.cuda()
            pt_fn = lambda: torch.topk(torch.cdist(qc, sc), 16, largest=False)
        return (lambda: synop.knn_3d(sq, ss, 16)), pt_fn

    add("3D/GNN/SciML", "knn_3d", "B2,N256,M512,K16", ["F32"], mk_knn)

    def mk_fps(dev, dt):
        pts = torch.randn(2, 1024, 3, dtype=torch.float32)
        sp = _to_synop(pts, dev)
        return (lambda: synop.fps_3d(sp, 128)), None

    add("3D/GNN/SciML", "fps_3d", "B2,N1024->M128", ["F32"], mk_fps)

    def mk_ball(dev, dt):
        q = torch.randn(2, 256, 3, dtype=torch.float32)
        s = torch.randn(2, 1024, 3, dtype=torch.float32)
        sq, ss = _to_synop(q, dev), _to_synop(s, dev)
        return (lambda: synop.ball_query_3d(sq, ss, 0.5, 32)), None

    add("3D/GNN/SciML", "ball_query_3d", "B2,N256,M1024,K32", ["F32"], mk_ball)

    def mk_sadd(dev, dt):
        src = torch.randn(16384, 64, dtype=torch.float32)
        idx = torch.randint(0, 2048, (16384,), dtype=torch.int32)
        ss, si = _to_synop(src, dev), _to_synop(idx, dev)
        return (lambda: synop.gnn_scatter_add(ss, si, 2048)), None

    add("3D/GNN/SciML", "gnn_scatter_add", "E16K,D64,N2048", ["F32"], mk_sadd)

    def mk_segsm(dev, dt):
        src = torch.randn(65536, dtype=torch.float32)
        idx = torch.randint(0, 4096, (65536,), dtype=torch.int32)
        ss, si = _to_synop(src, dev), _to_synop(idx, dev)
        return (lambda: synop.gnn_segment_softmax(ss, si, 4096)), None

    add("3D/GNN/SciML", "gnn_seg_softmax", "E65K,S4096", ["F32"], mk_segsm)

    def mk_fno2d(dev, dt):
        # Use 16x16 on CPU for speed, 64x64 on GPU
        sz = 64 if dev == "cuda" else 16
        md = 16 if dev == "cuda" else 4
        x = torch.randn(2, 16, sz, sz, dtype=torch.float32)
        wr = torch.randn(16, 16, md, md, dtype=torch.float32) * 0.05
        wi = torch.randn(16, 16, md, md, dtype=torch.float32) * 0.05
        sx, swr, swi = _to_synop(x, dev), _to_synop(wr, dev), _to_synop(wi, dev)
        pt_fn = None
        if dev == "cuda":
            xc, wc = x.cuda(), torch.complex(wr.cuda(), wi.cuda())
            def pt_fno():
                xf = torch.fft.rfft2(xc)
                of = torch.zeros(2, 16, sz, sz // 2 + 1, device="cuda", dtype=torch.complex64)
                of[:, :, :md, :md] = torch.einsum("bixy,oixy->boxy", xf[:, :, :md, :md], wc)
                return torch.fft.irfft2(of, s=(sz, sz))
            pt_fn = pt_fno
        return (lambda: synop.fno2d_spectral_conv(sx, swr, swi)), pt_fn

    add("3D/GNN/SciML", "fno2d_spectral", "B2,C16,64x64(CPU16)", ["F32"], mk_fno2d)

    return cases


def format_markdown(rows: list[BenchRow], meta: dict) -> str:
    lines = [
        "# SynOP All-Architecture 5-Metric + Multi-DType Benchmark Matrix",
        "",
        f"- **Timestamp (UTC)**: `{meta['timestamp']}`",
        f"- **GPU**: `{meta['gpu']}` | **PyTorch**: `{meta['pytorch']}` | **CPU**: `{meta['cpu']}`",
        "- **5 Core Metrics**: `CPU (ms)`, `CPU (%)`, `RAM Δ (MB)`, `VRAM Δ (MB)`, `GPU (ms)` (+ `PT GPU (ms)` & `Speedup`)",
        "",
        "| Domain | Op | Shape | DType | CPU (ms) | CPU (%) | RAM Δ (MB) | VRAM Δ (MB) | GPU (ms) | PT GPU (ms) | Speedup | Status |",
        "| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in rows:
        fmt = lambda v, s=".3f": f"{v:{s}}" if v is not None else "—"
        sp = f"**{r.speedup:.2f}×**" if r.speedup is not None else "—"
        lines.append(
            f"| {r.domain} | `{r.op}` | `{r.shape}` | `{r.dtype}` | "
            f"{fmt(r.cpu_ms, '.2f')} | {fmt(r.cpu_pct, '.0f')}% | {r.ram_delta_mb:.2f} | "
            f"{r.vram_delta_mb:.2f} | {fmt(r.gpu_ms, '.4f')} | {fmt(r.pt_gpu_ms, '.4f')} | {sp} | {r.status} |"
        )
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-md", default="/workspace/SynOP/benchmarks/results/arch_matrix_baseline.md")
    ap.add_argument("--out-json", default="/workspace/SynOP/benchmarks/results/arch_matrix_baseline.json")
    ap.add_argument("--skip-cpu", action="store_true")
    args = ap.parse_args()

    has_cuda = torch.cuda.is_available()
    meta = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(0) if has_cuda else "None",
        "pytorch": torch.__version__,
        "cpu": platform.processor() or platform.machine(),
    }

    rows: list[BenchRow] = []
    for domain, op, shape, dtypes, factory in build_cases():
        for dt_name in dtypes:
            dt = DTYPE_MAP[dt_name]
            cpu_ms = cpu_pct = gpu_ms = pt_ms = speedup = None
            ram_d = vram_d = 0.0
            status = "OK"
            status_parts = []
            if not args.skip_cpu:
                try:
                    s_cpu_fn, _ = factory("cpu", dt)
                    cpu_ms, cpu_pct, ram_d = _bench_cpu(s_cpu_fn)
                except BaseException as e:
                    status_parts.append(f"CPU:{type(e).__name__}")
            if has_cuda:
                try:
                    s_gpu_fn, pt_gpu_fn = factory("cuda", dt)
                    gpu_ms, vram_d = _bench_gpu(s_gpu_fn)
                    if pt_gpu_fn is not None:
                        pt_ms, _ = _bench_gpu(pt_gpu_fn)
                        speedup = pt_ms / max(gpu_ms, 1e-6)
                except BaseException as e:
                    status_parts.append(f"GPU:{type(e).__name__}")
            status = "OK" if not status_parts else ",".join(status_parts)

            row = BenchRow(domain, op, shape, dt_name, cpu_ms, cpu_pct, ram_d, vram_d, gpu_ms, pt_ms, speedup, status)
            rows.append(row)
            sp_s = f"{speedup:.2f}x" if speedup is not None else "-"
            gm_s = f"{gpu_ms:.4f}" if gpu_ms is not None else "-"
            cm_s = f"{cpu_ms:.2f}" if cpu_ms is not None else "-"
            print(f"{domain:<15} {op:<18} {dt_name:<4} | CPU {cm_s:>8}ms | GPU {gm_s:>8}ms | Speedup {sp_s:>6} | VRAM {vram_d:5.1f}MB | {status}")

    md = format_markdown(rows, meta)
    out_md = Path(args.out_md)
    out_json = Path(args.out_json)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    out_json.write_text(json.dumps({"meta": meta, "rows": [asdict(r) for r in rows]}, indent=2), encoding="utf-8")
    print(f"\nSaved Markdown report -> {out_md}")
    print(f"Saved JSON snapshot   -> {out_json}")


if __name__ == "__main__":
    main()
