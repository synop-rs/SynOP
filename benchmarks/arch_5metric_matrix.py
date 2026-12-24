#!/usr/bin/env python3
"""SynOP Complete All-Architecture (51 Forward + 14 Backward + Multi-DType Core)
5-Metric Benchmark Matrix.

5 Core Resource & Speed Metrics:
  1. CPU (%)       : Host process CPU utilization during CPU execution
  2. RAM (MB)      : Host RSS delta + IO tensor footprint (MB)
  3. VRAM (MB)     : Driver-level Cold GPU VRAM delta (mem_get_info before warmup) + IO footprint (MB)
  4. CPU (ms)      : SynOP CPU latency (ms)
  5. GPU (ms)      : SynOP GPU latency (ms) vs PyTorch reference (ms) & speedup ratio

DTypes covered: F32, BF16, F16, F64, FP8 (E4M3FN), NVFP4, I32, I64, U8, BOOL, C64.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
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
        return synop.from_dlpack(t.detach().contiguous().cuda())
    return synop.from_dlpack(t.detach().contiguous().cpu())


def _output_bytes(obj) -> int:
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, synop.Tensor):
        n = 1
        for d in obj.shape:
            n *= int(d)
        dt_s = str(obj.dtype).lower()
        bpe = 8 if ("64" in dt_s or "c64" in dt_s) else (2 if ("16" in dt_s) else (1 if ("8" in dt_s or "bool" in dt_s) else 4))
        return n * bpe
    if isinstance(obj, (tuple, list)):
        return sum(_output_bytes(x) for x in obj)
    return 0


def _bench_gpu(fn: Callable[[], object], warmup: int = 5, iters: int = 25, is_pytorch: bool = False) -> tuple[float, float]:
    """Returns (latency_ms, peak_vram_or_footprint_mb)."""
    torch.cuda.synchronize()
    v0 = _vram_used_mb()
    if is_pytorch:
        torch.cuda.reset_peak_memory_stats()
        a0 = torch.cuda.memory_allocated()
    first_out = fn()
    torch.cuda.synchronize()
    v_cold = max(0.0, _vram_used_mb() - v0)
    v_peak = 0.0
    if is_pytorch:
        v_peak = max(0.0, (torch.cuda.max_memory_allocated() - a0) / (1024.0 * 1024.0))
    out_mb = _output_bytes(first_out) / (1024.0 * 1024.0)
    del first_out
    for _ in range(max(0, warmup - 1)):
        _ = fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = fn()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / iters
    return ms, max(v_cold, v_peak, out_mb)


def _bench_cpu(fn: Callable[[], object], warmup: int = 1, iters: int = 3) -> tuple[float, float, float]:
    """Returns (latency_ms, cpu_util_pct, cold_ram_or_footprint_mb)."""
    gc.collect()
    r0 = _rss_mb()
    first_out = fn()
    r_cold = max(0.0, _rss_mb() - r0)
    out_mb = _output_bytes(first_out) / (1024.0 * 1024.0)
    del first_out
    for _ in range(max(0, warmup - 1)):
        _ = fn()
    c0 = time.process_time()
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = fn()
    wall = max(time.perf_counter() - t0, 1e-9)
    cpu_t = time.process_time() - c0
    ms = wall * 1000.0 / iters
    cpu_pct = (cpu_t / wall) * 100.0
    return ms, cpu_pct, max(r_cold, out_mb)


@dataclass
class BenchRow:
    domain: str
    op: str
    shape: str
    dtype: str
    cpu_ms: Optional[float]
    pt_cpu_ms: Optional[float]
    cpu_speedup: Optional[float]
    cpu_pct: Optional[float]
    ram_mb: float
    pt_ram_mb: Optional[float]
    vram_mb: float
    pt_vram_mb: Optional[float]
    gpu_ms: Optional[float]
    pt_gpu_ms: Optional[float]
    speedup: Optional[float]
    status: str = "OK"


DTYPE_MAP = {
    "F32": torch.float32,
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F64": torch.float64,
    "I32": torch.int32,
    "I64": torch.int64,
    "U8": torch.uint8,
    "BOOL": torch.bool,
    "C64": torch.complex64,
    "FP8": torch.float32,
    "NVFP4": torch.float32,
}


def build_cases():
    cases = []

    def add(domain, op, shape, dtypes, factory):
        cases.append((domain, op, shape, dtypes, factory))

    # =========================================================================
    # 1. Sequence / Linear Attention / DeltaNet / MLA (Forward)
    # =========================================================================
    def mk_gla(dev, dt):
        q, k, v = [torch.randn(2, 4, 128, 64, dtype=dt) * 0.2 for _ in range(3)]
        g = torch.sigmoid(torch.randn(2, 4, 128, 64, dtype=dt))
        sq, sk, sv, sg = (_to_synop(x, dev) for x in (q, k, v, g))
        return (lambda: synop.gla(sq, sk, sv, sg)), None
    add("Seq/Delta", "gla", "B2,H4,S128,D64", ["F32", "BF16", "F16"], mk_gla)

    def mk_gdn(dev, dt):
        q = torch.randn(2, 4, 128, 64, dtype=dt) * 0.2
        k = F.normalize(torch.randn(2, 4, 128, 64), dim=-1).to(dt)
        v = torch.randn(2, 4, 128, 64, dtype=dt) * 0.2
        a = torch.sigmoid(torch.randn(2, 4, 128, dtype=dt))
        b = torch.sigmoid(torch.randn(2, 4, 128, dtype=dt))
        sq, sk, sv, sa, sb = (_to_synop(x, dev) for x in (q, k, v, a, b))
        return (lambda: synop.gated_deltanet(sq, sk, sv, sa, sb)), None
    add("Seq/Delta", "gated_deltanet", "B2,H4,S128,D64", ["F32", "BF16"], mk_gdn)

    def mk_kda(dev, dt):
        q = torch.randn(2, 4, 128, 64, dtype=dt) * 0.2
        k = F.normalize(torch.randn(2, 4, 128, 64), dim=-1).to(dt)
        v = torch.randn(2, 4, 128, 64, dtype=dt) * 0.2
        a = torch.sigmoid(torch.randn(2, 4, 128, 64, dtype=dt))
        b = torch.sigmoid(torch.randn(2, 4, 128, dtype=dt))
        sq, sk, sv, sa, sb = (_to_synop(x, dev) for x in (q, k, v, a, b))
        return (lambda: synop.kimi_delta_attention(sq, sk, sv, sa, sb)), None
    add("Seq/Delta", "kimi_delta_attn", "B2,H4,S128,D64", ["F32", "BF16"], mk_kda)

    def mk_ckda(dev, dt):
        q = torch.randn(2, 4, 128, 64, dtype=dt) * 0.2
        k = F.normalize(torch.randn(2, 4, 128, 64), dim=-1).to(dt)
        v = torch.randn(2, 4, 128, 64, dtype=dt) * 0.2
        a = torch.sigmoid(torch.randn(2, 4, 128, 64, dtype=dt))
        b = torch.sigmoid(torch.randn(2, 4, 128, dtype=dt))
        th = torch.randn(2, 4, 128, 32, dtype=dt) * 0.1
        sq, sk, sv, sa, sb, sth = (_to_synop(x, dev) for x in (q, k, v, a, b, th))
        return (lambda: synop.complex_kda(sq, sk, sv, sa, sb, sth)), None
    add("Seq/Delta", "complex_kda", "B2,H4,S128,D64", ["F32", "BF16"], mk_ckda)

    def mk_solar(dev, dt):
        q = torch.randn(2, 4, 128, 64, dtype=dt) * 0.2
        k = F.normalize(torch.randn(2, 4, 128, 64), dim=-1).to(dt)
        v = torch.randn(2, 4, 128, 64, dtype=dt) * 0.2
        a = torch.sigmoid(torch.randn(2, 4, 128, 8, dtype=dt))
        b = torch.sigmoid(torch.randn(2, 4, 128, dtype=dt))
        sq, sk, sv, sa, sb = (_to_synop(x, dev) for x in (q, k, v, a, b))
        return (lambda: synop.solar_delta_attention(sq, sk, sv, sa, sb, 8)), None
    add("Seq/Delta", "solar_delta_attn", "B2,H4,S128,D64,G8", ["F32", "BF16"], mk_solar)

    def mk_muir(dev, dt):
        q = torch.randn(2, 4, 128, 64, dtype=dt) * 0.2
        k = F.normalize(torch.randn(2, 4, 128, 64), dim=-1).to(dt)
        v = torch.randn(2, 4, 128, 64, dtype=dt) * 0.2
        a = torch.sigmoid(torch.randn(2, 4, 128, 64, dtype=dt))
        be = torch.sigmoid(torch.randn(2, 4, 128, dtype=dt))
        bw = torch.sigmoid(torch.randn(2, 4, 128, dtype=dt))
        r = torch.sigmoid(torch.randn(2, 4, 128, 64, dtype=dt))
        sq, sk, sv, sa, sbe, sbw, sr = (_to_synop(x, dev) for x in (q, k, v, a, be, bw, r))
        return (lambda: synop.muir_attention(sq, sk, sv, sa, sbe, sbw, sr)), None
    add("Seq/Delta", "muir_attention", "B2,H4,S128,D64", ["F32", "BF16"], mk_muir)

    def mk_gdp(dev, dt):
        q = torch.randn(2, 4, 64, 32, dtype=dt) * 0.2
        k = F.normalize(torch.randn(2, 4, 64, 2, 32), dim=-1).to(dt)
        v = torch.randn(2, 4, 64, 2, 32, dtype=dt) * 0.2
        a = torch.sigmoid(torch.randn(2, 4, 64, dtype=dt))
        b = torch.sigmoid(torch.randn(2, 4, 64, 2, dtype=dt))
        sq, sk, sv, sa, sb = (_to_synop(x, dev) for x in (q, k, v, a, b))
        return (lambda: synop.gated_delta_product(sq, sk, sv, sa, sb)), None
    add("Seq/Delta", "gated_delta_prod", "B2,H4,S64,NH2,D32", ["F32", "BF16"], mk_gdp)

    def mk_gdla(dev, dt):
        q1 = torch.randn(2, 4, 128, 64, dtype=dt) * 0.2
        q2 = torch.randn(2, 4, 128, 64, dtype=dt) * 0.2
        c_kv = torch.randn(2, 128, 64, dtype=dt) * 0.2
        og = torch.sigmoid(torch.randn(2, 4, 128, 64, dtype=dt))
        sq1, sq2, sckv, sog = (_to_synop(x, dev) for x in (q1, q2, c_kv, og))
        return (lambda: synop.gdla_attention(sq1, sq2, sckv, 0.4, sog, True, 0.125)), None
    add("Seq/Delta", "gdla_attention", "B2,H4,S128,Dc64", ["F32", "BF16"], mk_gdla)

    def mk_mla(dev, dt):
        qn = torch.randn(2, 8, 128, 64, dtype=dt) * 0.2
        qp = torch.randn(2, 8, 128, 32, dtype=dt) * 0.2
        ckv = torch.randn(2, 128, 64, dtype=dt) * 0.2
        kp = torch.randn(2, 128, 32, dtype=dt) * 0.2
        sqn, sqp, sckv, skp = (_to_synop(x, dev) for x in (qn, qp, ckv, kp))
        return (lambda: synop.mla_attention(sqn, sqp, sckv, skp, True)), None
    add("Seq/Delta", "mla_attention", "B2,H8,S128,Dc64,Dr32", ["F32", "BF16"], mk_mla)

    # =========================================================================
    # 2. SSM / Flex (Forward)
    # =========================================================================
    def mk_hippo(dev, dt):
        return (lambda: synop.hippo_matrix(64, "legs")), None
    add("SSM/Flex", "hippo_matrix", "N64,legs", ["F32"], mk_hippo)

    def mk_mamba1(dev, dt):
        u = torch.randn(2, 64, 32, dtype=dt) * 0.2
        dt_t = F.softplus(torch.randn(2, 64, 32, dtype=dt)) * 0.1
        a = -torch.rand(32, 16, dtype=torch.float32) - 0.5
        b = torch.randn(2, 64, 16, dtype=dt) * 0.2
        c = torch.randn(2, 64, 16, dtype=dt) * 0.2
        d_s = torch.randn(32, dtype=torch.float32)
        z = torch.randn(2, 64, 32, dtype=dt)
        su, sdt, sa, sb, sc, sd, sz = (_to_synop(x, dev) for x in (u, dt_t, a, b, c, d_s, z))
        return (lambda: synop.mamba1_s6(su, sdt, sa, sb, sc, sd, sz)), None
    add("SSM/Flex", "mamba1_s6", "B2,T64,D32,N16", ["F32", "BF16"], mk_mamba1)

    def mk_mamba2(dev, dt):
        x = torch.randn(2, 4, 128, 64, dtype=dt) * 0.2
        dt_t = F.softplus(torch.randn(2, 4, 128, dtype=dt)) * 0.1
        a = -torch.rand(4, dtype=torch.float32) - 0.1
        b = torch.randn(2, 4, 128, 16, dtype=dt) * 0.2
        c = torch.randn(2, 4, 128, 16, dtype=dt) * 0.2
        sx, sdt, sa, sb, sc = (_to_synop(t, dev) for t in (x, dt_t, a, b, c))
        return (lambda: synop.mamba2_ssd(sx, sdt, sa, sb, sc)), None
    add("SSM/Flex", "mamba2_ssd", "B2,H4,S128,P64,N16", ["F32", "BF16"], mk_mamba2)

    def mk_mamba3(dev, dt):
        x = torch.randn(2, 4, 64, 16, 2, dtype=dt) * 0.2
        dt_t = F.softplus(torch.randn(2, 4, 64, dtype=dt)) * 0.1
        a = -torch.rand(4, dtype=torch.float32) - 0.5
        b = torch.randn(2, 2, 64, 16, 2, dtype=dt) * 0.2
        c = torch.randn(2, 2, 64, 16, 2, dtype=dt) * 0.2
        th = torch.randn(2, 4, 64, 8, dtype=dt) * 0.2
        be = torch.sigmoid(torch.randn(2, 4, 64, dtype=dt)) * 0.5
        ga = torch.sigmoid(torch.randn(2, 4, 64, dtype=dt)) * 0.5
        ds = torch.randn(4, dtype=torch.float32)
        args = [_to_synop(t, dev) for t in (x, dt_t, a, b, c, th, be, ga, ds)]
        return (lambda: synop.mamba3_forward(*args)), None
    add("SSM/Flex", "mamba3_forward", "B2,H4,S64,P16,N16,R2", ["F32", "BF16"], mk_mamba3)

    def mk_s4(dev, dt):
        u = torch.randn(2, 32, 128, dtype=torch.float32)
        a_re = -torch.rand(32, 16) - 0.5
        a_im = torch.randn(32, 16) * 0.5
        c_re = torch.randn(32, 16) * 0.2
        c_im = torch.randn(32, 16) * 0.2
        dt_s = F.softplus(torch.randn(32)) * 0.1
        d_s = torch.randn(32)
        args = [_to_synop(t, dev) for t in (u, a_re, a_im, c_re, c_im, dt_s, d_s)]
        return (lambda: synop.s4_forward(*args)), None
    add("SSM/Flex", "s4_forward", "B2,H32,L128,N16", ["F32"], mk_s4)

    def mk_lmu(dev, dt):
        u = torch.randn(2, 32, 64, dtype=torch.float32)
        a_bar = torch.eye(16) * 0.9
        b_bar = torch.ones(16) * 0.1
        su, sa, sb = (_to_synop(t, dev) for t in (u, a_bar, b_bar))
        return (lambda: synop.lmu_forward(su, sa, sb)), None
    add("SSM/Flex", "lmu_forward", "B2,H32,L64,D16", ["F32"], mk_lmu)

    def mk_flex(dev, dt):
        q, k, v = [torch.randn(2, 8, 512, 64, dtype=dt) for _ in range(3)]
        sq, sk, sv = (_to_synop(t, dev) for t in (q, k, v))
        pt_fn = None
        if dev in ("cpu", "cuda"):
            qc, kc, vc = q.to(dev), k.to(dev), v.to(dev)
            pt_fn = lambda: F.scaled_dot_product_attention(qc, kc, vc, is_causal=True)
        return (lambda: synop.flex_attention(sq, sk, sv, "causal", 0, None)), pt_fn
    add("SSM/Flex", "flex_attention", "B2,H8,S512,D64", ["F32", "BF16", "F16"], mk_flex)

    # =========================================================================
    # 3. MoE / Sparse / mHC (Forward)
    # =========================================================================
    def mk_moe_router(dev, dt):
        lg = torch.randn(512, 64, dtype=dt)
        sl = _to_synop(lg, dev)
        pt_fn = None
        if dev in ("cpu", "cuda"):
            lc = lg.to(dev)
            pt_fn = lambda: torch.topk(torch.softmax(lc.float(), dim=-1), 8, dim=-1)
        return (lambda: synop.moe_topk_router(sl, 8)), pt_fn
    add("MoE/Sparse", "moe_topk_router", "T512,E64,K8", ["F32", "BF16"], mk_moe_router)

    def mk_moe_ffn(dev, dt):
        x = torch.randn(128, 128, dtype=dt) * 0.2
        wg = torch.randn(8, 256, 128, dtype=dt) * 0.05
        wu = torch.randn(8, 256, 128, dtype=dt) * 0.05
        wd = torch.randn(8, 128, 256, dtype=dt) * 0.05
        ids = torch.randint(0, 8, (128, 2), dtype=torch.int32)
        wts = torch.softmax(torch.randn(128, 2), dim=-1)
        sx, swg, swu, swd, swts, sids = (_to_synop(t, dev) for t in (x, wg, wu, wd, wts, ids))
        return (lambda: synop.moe_swiglu_ffn(sx, swg, swu, swd, swts, sids)), None
    add("MoE/Sparse", "moe_swiglu_ffn", "T128,D128,I256,E8", ["F32", "BF16"], mk_moe_ffn)

    def mk_latent_moe(dev, dt):
        x = torch.randn(256, 256, dtype=dt) * 0.2
        w_down = torch.randn(64, 256, dtype=dt) * 0.05
        w_up = torch.randn(256, 64, dtype=dt) * 0.05
        wg = torch.randn(8, 128, 64, dtype=dt) * 0.05
        wu = torch.randn(8, 128, 64, dtype=dt) * 0.05
        wd = torch.randn(8, 64, 128, dtype=dt) * 0.05
        nw = torch.ones(64, dtype=dt)
        ids = torch.randint(0, 8, (256, 2), dtype=torch.int32)
        wts = torch.softmax(torch.randn(256, 2), dim=-1)
        args = [_to_synop(t, dev) for t in (x, w_down, w_up, wg, wu, wd, wts, ids, nw)]
        return (lambda: synop.latent_moe_ffn(*args)), None
    add("MoE/Sparse", "latent_moe_ffn", "T256,D256,L64,E8", ["F32", "BF16"], mk_latent_moe)

    def mk_moe_aux(dev, dt):
        p = torch.softmax(torch.randn(512, 16), dim=-1)
        ids = torch.randint(0, 16, (512, 2), dtype=torch.int32)
        sp, sids = _to_synop(p, dev), _to_synop(ids, dev)
        return (lambda: synop.moe_load_balance_loss(sp, sids, 16, 0.01)), None
    add("MoE/Sparse", "moe_load_bal", "T512,E16,K2", ["F32"], mk_moe_aux)

    def mk_moe_bias(dev, dt):
        rb = torch.zeros(16)
        ids = torch.randint(0, 16, (512, 2), dtype=torch.int32)
        srb, sids = _to_synop(rb, dev), _to_synop(ids, dev)
        return (lambda: synop.moe_update_router_bias(srb, sids, 16, 0.01)), None
    add("MoE/Sparse", "moe_router_bias", "T512,E16,K2", ["F32"], mk_moe_bias)

    def mk_nsa(dev, dt):
        q, k, v = [torch.randn(1, 4, 128, 64, dtype=dt) * 0.2 for _ in range(3)]
        k_cmp = k.view(1, 4, 8, 16, 64).mean(dim=3).contiguous()
        v_cmp = v.view(1, 4, 8, 16, 64).mean(dim=3).contiguous()
        g = torch.softmax(torch.randn(1, 4, 128, 3), dim=-1)
        sq, sk, sv, skc, svc, sg = (_to_synop(t, dev) for t in (q, k, v, k_cmp, v_cmp, g))
        return (lambda: synop.nsa_attention(sq, sk, sv, skc, svc, sg, 16, 2, 32)), None
    add("MoE/Sparse", "nsa_attention", "B1,H4,S128,D64", ["F32", "BF16"], mk_nsa)

    def mk_dilated(dev, dt):
        q, k, v = [torch.randn(1, 4, 128, 64, dtype=dt) * 0.2 for _ in range(3)]
        sq, sk, sv = (_to_synop(t, dev) for t in (q, k, v))
        return (lambda: synop.dilated_sparse_attention(sq, sk, sv, 4, True)), None
    add("MoE/Sparse", "dilated_sparse", "B1,H4,S128,D64,r4", ["F32", "BF16"], mk_dilated)

    def mk_bsparse(dev, dt):
        q, k, v = [torch.randn(1, 4, 128, 64, dtype=dt) * 0.2 for _ in range(3)]
        bm = torch.ones(2, 4, dtype=torch.uint8)
        sq, sk, sv, sbm = (_to_synop(t, dev) for t in (q, k, v, bm))
        return (lambda: synop.block_sparse_attention(sq, sk, sv, sbm, True)), None
    add("MoE/Sparse", "block_sparse", "B1,H4,S128,D64", ["F32", "BF16"], mk_bsparse)

    def mk_hca(dev, dt):
        q, k, v = [torch.randn(1, 4, 128, 64, dtype=dt) * 0.2 for _ in range(3)]
        sq, sk, sv = (_to_synop(t, dev) for t in (q, k, v))
        return (lambda: synop.hca_attention(sq, sk, sv, 16, 32, 0.5)), None
    add("MoE/Sparse", "hca_attention", "B1,H4,S128,D64", ["F32", "BF16"], mk_hca)

    def mk_csa(dev, dt):
        q, k, v = [torch.randn(1, 4, 128, 64, dtype=dt) * 0.2 for _ in range(3)]
        sq, sk, sv = (_to_synop(t, dev) for t in (q, k, v))
        return (lambda: synop.csa_attention(sq, sk, sv, 8, 4, 32, 0.5)), None
    add("MoE/Sparse", "csa_attention", "B1,H4,S128,D64", ["F32", "BF16"], mk_csa)

    def mk_mhc(dev, dt):
        streams = torch.randn(512, 4, 256, dtype=dt)
        h_raw = torch.randn(4, 4) * 0.5
        ss, sh = _to_synop(streams, dev), _to_synop(h_raw, dev)
        return (lambda: synop.mhc_sinkhorn_residual(ss, sh, 10)), None
    add("MoE/Sparse", "mhc_sinkhorn", "N512,M4,D256", ["F32", "BF16", "F16"], mk_mhc)

    # =========================================================================
    # 4. Vision / SAM 2-3 / DINOv2-3 (Forward)
    # =========================================================================
    def mk_adaln(dev, dt):
        x, sh, sc, gt, rs = [torch.randn(1024, 768, dtype=dt) for _ in range(5)]
        sx, ssh, ssc, sgt, srs = (_to_synop(t, dev) for t in (x, sh, sc, gt, rs))
        pt_fn = None
        if dev in ("cpu", "cuda"):
            xc, shc, scc, gtc, rsc = (t.to(dev) for t in (x, sh, sc, gt, rs))
            pt_fn = lambda: rsc + gtc * (F.layer_norm(xc, (768,)) * (1.0 + scc) + shc)
        return (lambda: synop.adaln_zero(sx, ssh, ssc, sgt, srs, 1e-6)), pt_fn
    add("Vision/SAM/DINO", "adaln_zero", "N1024,D768", ["F32", "BF16", "F16"], mk_adaln)

    def mk_mrope(dev, dt):
        x = torch.randn(2, 8, 256, 64, dtype=dt)
        pt = torch.arange(256, dtype=torch.float32).unsqueeze(0).expand(2, -1).contiguous()
        sx, spt = _to_synop(x, dev), _to_synop(pt, dev)
        return (lambda: synop.mrope_3d(sx, spt, spt, spt, 10000.0)), None
    add("Vision/SAM/DINO", "mrope_3d", "B2,H8,S256,D64", ["F32", "BF16", "F16"], mk_mrope)

    def mk_natten(dev, dt):
        q, k, v = [torch.randn(1, 8, 16, 16, 64, dtype=dt) for _ in range(3)]
        sq, sk, sv = (_to_synop(t, dev) for t in (q, k, v))
        return (lambda: synop.natten_2d(sq, sk, sv, 5)), None
    add("Vision/SAM/DINO", "natten_2d", "B1,H8,16x16,D64,K5", ["F32", "BF16", "F16"], mk_natten)

    def mk_roi(dev, dt):
        feat = torch.randn(2, 128, 32, 32)
        rois = torch.cat([torch.zeros(64, 1), torch.rand(64, 2) * 16, torch.rand(64, 2) * 16 + 16], dim=1)
        sf, sr = _to_synop(feat, dev), _to_synop(rois, dev)
        return (lambda: synop.roi_align_2d(sf, sr, 7, 7, 1.0, 2)), None
    add("Vision/SAM/DINO", "roi_align_2d", "M64,C128,32x32->7x7", ["F32"], mk_roi)

    def mk_nms(dev, dt):
        boxes = torch.cat([torch.rand(256, 2) * 50, torch.rand(256, 2) * 50 + 50], dim=1)
        scores = torch.rand(256)
        sb, ss = _to_synop(boxes, dev), _to_synop(scores, dev)
        return (lambda: synop.nms_2d(sb, ss, 0.5)), None
    add("Vision/SAM/DINO", "nms_2d", "N256,iou0.5", ["F32"], mk_nms)

    def mk_sam_mem(dev, dt):
        q = torch.randn(2, 8, 256, 64, dtype=dt)
        k = torch.randn(2, 8, 1024, 64, dtype=dt)
        v = torch.randn(2, 8, 1024, 64, dtype=dt)
        sq, sk, sv = (_to_synop(t, dev) for t in (q, k, v))
        pt_fn = None
        if dev in ("cpu", "cuda"):
            qc, kc, vc = q.to(dev), k.to(dev), v.to(dev)
            pt_fn = lambda: F.scaled_dot_product_attention(qc, kc, vc)
        return (lambda: synop.sam_memory_attention(sq, sk, sv)), pt_fn
    add("Vision/SAM/DINO", "sam_memory_attn", "B2,H8,Sq256,Sm1024", ["F32", "BF16", "F16"], mk_sam_mem)

    def mk_sam_tw(dev, dt):
        qp = torch.randn(2, 8, 32, 64, dtype=dt)
        ki = torch.randn(2, 8, 1024, 64, dtype=dt)
        vi = torch.randn(2, 8, 1024, 64, dtype=dt)
        sqp, ski, svi = (_to_synop(t, dev) for t in (qp, ki, vi))
        pt_fn = None
        if dev in ("cpu", "cuda"):
            qpc, kic, vic = qp.to(dev), ki.to(dev), vi.to(dev)
            def pt_tw():
                qo = F.scaled_dot_product_attention(qpc, kic, vic)
                return qo, F.scaled_dot_product_attention(kic, qo, qo)
            pt_fn = pt_tw
        return (lambda: synop.sam_two_way_attention(sqp, ski, svi)), pt_fn
    add("Vision/SAM/DINO", "sam_two_way_attn", "B2,H8,Sp32,Si1024", ["F32", "BF16", "F16"], mk_sam_tw)

    def mk_koleo(dev, dt):
        x = torch.randn(256, 384)
        sx = _to_synop(x, dev)
        pt_fn = None
        if dev in ("cpu", "cuda"):
            xc = x.to(dev)
            def pt_kl():
                xn = F.normalize(xc, dim=-1)
                d = xn @ xn.T
                d.fill_diagonal_(-2.0)
                return (-torch.log(torch.clamp(2.0 - 2.0 * d.max(dim=-1).values, min=0.0).sqrt() + 1e-8)).mean()
            pt_fn = pt_kl
        return (lambda: synop.dino_koleo_loss(sx, 1e-8)), pt_fn
    add("Vision/SAM/DINO", "dino_koleo_loss", "N256,D384", ["F32"], mk_koleo)

    def mk_sinkhorn(dev, dt):
        lg = torch.randn(256, 1024)
        slg = _to_synop(lg, dev)
        pt_fn = None
        if dev in ("cpu", "cuda"):
            lc = lg.to(dev)
            def pt_sk():
                Q = torch.exp((lc - lc.max()) / 0.05)
                for _ in range(3):
                    Q = Q / Q.sum(dim=0, keepdim=True) * (256.0 / 1024.0)
                    Q = Q / Q.sum(dim=1, keepdim=True)
                return Q
            pt_fn = pt_sk
        return (lambda: synop.dino_sinkhorn_knopp(slg, 0.05, 3)), pt_fn
    add("Vision/SAM/DINO", "dino_sinkhorn", "N256,K1024,I3", ["F32"], mk_sinkhorn)

    # =========================================================================
    # 5. Video / World Models (Forward)
    # =========================================================================
    def mk_c3d(dev, dt):
        x = torch.randn(1, 16, 6, 16, 16, dtype=dt)
        w = torch.randn(16, 16, 3, 3, 3, dtype=dt)
        sx, sw = _to_synop(x, dev), _to_synop(w, dev)
        pt_fn = None
        if dev in ("cpu", "cuda"):
            xc, wc = x.to(dev), w.to(dev)
            pt_fn = lambda: F.conv3d(F.pad(xc, (1, 1, 1, 1, 2, 0)), wc)
        return (lambda: synop.causal_conv3d(sx, sw, None, (1, 1, 1), (1, 1))), pt_fn
    add("Video/World", "causal_conv3d", "1x16x6x16x16,k3", ["F32", "BF16"], mk_c3d)

    def mk_patch3d(dev, dt):
        x = torch.randn(2, 16, 8, 32, 32, dtype=dt)
        sx = _to_synop(x, dev)
        pt_fn = None
        if dev in ("cpu", "cuda"):
            xc = x.to(dev)
            pt_fn = lambda: xc.view(2, 16, 4, 2, 16, 2, 16, 2).permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(2, 1024, 128).contiguous()
        return (lambda: synop.patchify_3d(sx, 2, 2, 2)), pt_fn
    add("Video/World", "patchify_3d", "2x16x8x32x32,p2", ["F32", "BF16", "F16"], mk_patch3d)

    def mk_unpatch3d(dev, dt):
        tok = torch.randn(2, 1024, 128, dtype=dt)
        st = _to_synop(tok, dev)
        return (lambda: synop.unpatchify_3d(st, 8, 32, 32, 2, 2, 2)), None
    add("Video/World", "unpatchify_3d", "2x1024x128->8x32^2", ["F32", "BF16", "F16"], mk_unpatch3d)

    def mk_sta3d(dev, dt):
        q, k, v = [torch.randn(1, 4, 4, 8, 8, 64, dtype=dt) for _ in range(3)]
        sq, sk, sv = (_to_synop(t, dev) for t in (q, k, v))
        return (lambda: synop.video_sta_3d(sq, sk, sv, 3, 3, 3)), None
    add("Video/World", "video_sta_3d", "1x4x4x8x8,D64,w3", ["F32", "BF16", "F16"], mk_sta3d)

    # =========================================================================
    # 6. Audio / Speech (Forward)
    # =========================================================================
    def mk_stft(dev, dt):
        wav = torch.randn(2, 8000)
        fb = torch.rand(80, 257)
        sw, sf = _to_synop(wav, dev), _to_synop(fb, dev)
        return (lambda: synop.stft_log_mel(sw, sf, 512, 160, 400)), None
    add("Audio/Speech", "stft_log_mel", "B2,L8000,M80", ["F32"], mk_stft)

    def mk_rvq(dev, dt):
        x = torch.randn(256, 64)
        cb = torch.randn(4, 128, 64)
        sx, scb = _to_synop(x, dev), _to_synop(cb, dev)
        return (lambda: synop.rvq_quantize(sx, scb)), None
    add("Audio/Speech", "rvq_quantize", "N256,L4,C128,D64", ["F32"], mk_rvq)

    def mk_fsq(dev, dt):
        x = torch.randn(4096, 6)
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
        if dev in ("cpu", "cuda"):
            xc, p1c, dwc, p2c = (t.to(dev) for t in (x, p1, dw, p2))
            def pt_cf():
                h = F.glu(F.linear(xc, p1c), dim=-1).transpose(1, 2)
                h = F.conv1d(h, dwc.unsqueeze(1), padding=7, groups=256).transpose(1, 2)
                return F.linear(F.silu(h), p2c)
            pt_fn = pt_cf
        return (lambda: synop.conformer_conv_module(sx, sp1, sdw, sp2)), pt_fn
    add("Audio/Speech", "conformer_conv", "B4,T128,D256,K15", ["F32", "BF16"], mk_conformer)

    def mk_ctc(dev, dt):
        lp = F.log_softmax(torch.randn(100, 16, 64), dim=-1)
        tg = torch.randint(1, 64, (16, 32), dtype=torch.int32)
        il = torch.full((16,), 100, dtype=torch.int32)
        tl = torch.full((16,), 32, dtype=torch.int32)
        slp, stg, sil, stl = (_to_synop(t, dev) for t in (lp, tg, il, tl))
        pt_fn = None
        if dev in ("cpu", "cuda"):
            lpc, tgc, ilc, tlc = (t.to(dev) for t in (lp, tg, il, tl))
            pt_fn = lambda: F.ctc_loss(lpc, tgc, ilc, tlc, blank=0, reduction="none")
        return (lambda: synop.ctc_loss_gpu(slp, stg, sil, stl, 0)), pt_fn
    add("Audio/Speech", "ctc_loss_gpu", "T100,B16,V64,L32", ["F32"], mk_ctc)

    # =========================================================================
    # 7. 3D / GNN / SciML (Forward)
    # =========================================================================
    def mk_knn(dev, dt):
        q = torch.randn(2, 256, 3)
        s = torch.randn(2, 512, 3)
        sq, ss = _to_synop(q, dev), _to_synop(s, dev)
        pt_fn = None
        if dev in ("cpu", "cuda"):
            qc, sc = q.to(dev), s.to(dev)
            pt_fn = lambda: torch.topk(torch.cdist(qc, sc), 16, largest=False)
        return (lambda: synop.knn_3d(sq, ss, 16)), pt_fn
    add("3D/GNN/SciML", "knn_3d", "B2,N256,M512,K16", ["F32"], mk_knn)

    def mk_fps(dev, dt):
        pts = torch.randn(2, 1024, 3)
        return (lambda: synop.fps_3d(_to_synop(pts, dev), 128)), None
    add("3D/GNN/SciML", "fps_3d", "B2,N1024->M128", ["F32"], mk_fps)

    def mk_ball(dev, dt):
        q, s = torch.randn(2, 256, 3), torch.randn(2, 1024, 3)
        sq, ss = _to_synop(q, dev), _to_synop(s, dev)
        return (lambda: synop.ball_query_3d(sq, ss, 0.5, 32)), None
    add("3D/GNN/SciML", "ball_query_3d", "B2,N256,M1024,K32", ["F32"], mk_ball)

    def mk_sadd(dev, dt):
        src = torch.randn(16384, 64)
        idx = torch.randint(0, 2048, (16384,), dtype=torch.int32)
        ss, si = _to_synop(src, dev), _to_synop(idx, dev)
        return (lambda: synop.gnn_scatter_add(ss, si, 2048)), None
    add("3D/GNN/SciML", "gnn_scatter_add", "E16K,D64,N2048", ["F32"], mk_sadd)

    def mk_segsm(dev, dt):
        src = torch.randn(65536)
        idx = torch.randint(0, 4096, (65536,), dtype=torch.int32)
        ss, si = _to_synop(src, dev), _to_synop(idx, dev)
        return (lambda: synop.gnn_segment_softmax(ss, si, 4096)), None
    add("3D/GNN/SciML", "gnn_seg_softmax", "E65K,S4096", ["F32"], mk_segsm)

    def mk_fno2d(dev, dt):
        sz, md = (64, 16) if dev == "cuda" else (16, 4)
        x = torch.randn(2, 16, sz, sz)
        wr = torch.randn(16, 16, md, md) * 0.05
        wi = torch.randn(16, 16, md, md) * 0.05
        sx, swr, swi = _to_synop(x, dev), _to_synop(wr, dev), _to_synop(wi, dev)
        pt_fn = None
        if dev in ("cpu", "cuda"):
            xc, wc = x.to(dev), torch.complex(wr.to(dev), wi.to(dev))
            def pt_fno():
                xf = torch.fft.rfft2(xc)
                of = torch.zeros(2, 16, sz, sz // 2 + 1, device="cuda", dtype=torch.complex64)
                of[:, :, :md, :md] = torch.einsum("bixy,oixy->boxy", xf[:, :, :md, :md], wc)
                return torch.fft.irfft2(of, s=(sz, sz))
            pt_fn = pt_fno
        return (lambda: synop.fno2d_spectral_conv(sx, swr, swi)), pt_fn
    add("3D/GNN/SciML", "fno2d_spectral", "B2,C16,64x64(CPU16)", ["F32"], mk_fno2d)

    # =========================================================================
    # 8. Extended Backward Suite (All 14 Backward Kernels)
    # =========================================================================
    def mk_adaln_bwd(dev, dt):
        x, sh, sc, gt, go = [torch.randn(1024, 768, dtype=dt) for _ in range(5)]
        sx, ssh, ssc, sgt, sgo = (_to_synop(t, dev) for t in (x, sh, sc, gt, go))
        pt_fn = None
        if dev in ("cpu", "cuda"):
            xc, shc, scc, gtc = (t.to(dev).requires_grad_(True) for t in (x, sh, sc, gt))
            goc = go.to(dev)
            yr = gtc * (F.layer_norm(xc, (768,), eps=1e-6) * (1.0 + scc) + shc)
            pt_fn = lambda: torch.autograd.grad(yr, (xc, shc, scc, gtc), goc, retain_graph=True)
        return (lambda: synop.adaln_zero_bwd(sgo, sx, ssh, ssc, sgt, 1e-6)), pt_fn
    add("Backward", "adaln_zero_bwd", "N1024,D768", ["F32", "BF16"], mk_adaln_bwd)

    def mk_mrope_bwd(dev, dt):
        go = torch.randn(2, 8, 256, 64, dtype=dt)
        pt = torch.arange(256, dtype=torch.float32).unsqueeze(0).expand(2, -1).contiguous()
        sgo, spt = _to_synop(go, dev), _to_synop(pt, dev)
        return (lambda: synop.mrope_3d_bwd(sgo, spt, spt, spt, 10000.0)), None
    add("Backward", "mrope_3d_bwd", "B2,H8,S256,D64", ["BF16"], mk_mrope_bwd)

    def mk_roi_bwd(dev, dt):
        go = torch.randn(64, 128, 7, 7)
        rois = torch.cat([torch.zeros(64, 1), torch.rand(64, 2) * 16, torch.rand(64, 2) * 16 + 16], dim=1)
        sgo, sr = _to_synop(go, dev), _to_synop(rois, dev)
        return (lambda: synop.roi_align_2d_bwd(sgo, sr, 2, 128, 32, 32, 1.0, 2)), None
    add("Backward", "roi_align_2d_bwd", "M64,C128,32x32", ["F32"], mk_roi_bwd)

    def mk_c3d_bwd(dev, dt):
        x = torch.randn(1, 16, 6, 16, 16, dtype=dt)
        w = torch.randn(16, 16, 3, 3, 3, dtype=dt)
        go = torch.randn(1, 16, 6, 16, 16, dtype=dt)
        sx, sw, sgo = (_to_synop(t, dev) for t in (x, w, go))
        pt_fn = None
        if dev in ("cpu", "cuda"):
            xc, wc = x.to(dev).requires_grad_(True), w.to(dev).requires_grad_(True)
            goc = go.to(dev)
            yr = F.conv3d(F.pad(xc, (1, 1, 1, 1, 2, 0)), wc)
            pt_fn = lambda: torch.autograd.grad(yr, (xc, wc), goc, retain_graph=True)
        return (lambda: synop.causal_conv3d_bwd(sgo, sx, sw, False, (1, 1, 1), (1, 1))), pt_fn
    add("Backward", "causal_conv3d_bwd", "1x16x6x16x16", ["F32"], mk_c3d_bwd)

    def mk_patch_bwd(dev, dt):
        tok = torch.randn(2, 1024, 128, dtype=dt)
        return (lambda: synop.patchify_3d_bwd(_to_synop(tok, dev), 8, 32, 32, 2, 2, 2)), None
    add("Backward", "patchify_3d_bwd", "2x1024x128", ["BF16"], mk_patch_bwd)

    def mk_cf_bwd(dev, dt):
        x = torch.randn(4, 128, 256, dtype=dt)
        p1 = torch.randn(512, 256, dtype=dt) * 0.05
        dw = torch.randn(256, 15, dtype=dt) * 0.05
        p2 = torch.randn(256, 256, dtype=dt) * 0.05
        go = torch.randn_like(x)
        sx, sp1, sdw, sp2, sgo = (_to_synop(t, dev) for t in (x, p1, dw, p2, go))
        pt_fn = None
        if dev in ("cpu", "cuda"):
            xc, p1c, dwc, p2c = (t.to(dev).requires_grad_(True) for t in (x, p1, dw, p2))
            goc = go.to(dev)
            yc = F.linear(F.silu(F.conv1d(F.glu(F.linear(xc, p1c), dim=-1).transpose(1, 2), dwc.unsqueeze(1), padding=7, groups=256).transpose(1, 2)), p2c)
            pt_fn = lambda: torch.autograd.grad(yc, (xc, p1c, dwc, p2c), goc, retain_graph=True)
        return (lambda: synop.conformer_conv_module_bwd(sgo, sx, sp1, sdw, sp2)), pt_fn
    add("Backward", "conformer_bwd", "B4,T128,D256", ["BF16"], mk_cf_bwd)

    def mk_ctc_bwd(dev, dt):
        lp = F.log_softmax(torch.randn(100, 16, 64), dim=-1)
        tg = torch.randint(1, 64, (16, 32), dtype=torch.int32)
        il = torch.full((16,), 100, dtype=torch.int32)
        tl = torch.full((16,), 32, dtype=torch.int32)
        slp, stg, sil, stl = (_to_synop(t, dev) for t in (lp, tg, il, tl))
        pt_fn = None
        if dev in ("cpu", "cuda"):
            lpc = lp.to(dev).requires_grad_(True)
            tgc, ilc, tlc = tg.to(dev), il.to(dev), tl.to(dev)
            def pt_cb():
                l = F.ctc_loss(lpc, tgc, ilc, tlc, blank=0, reduction="sum")
                return torch.autograd.grad(l, (lpc,))
            pt_fn = pt_cb
        return (lambda: synop.ctc_loss_bwd(slp, stg, sil, stl, 0)), pt_fn
    add("Backward", "ctc_loss_bwd", "T100,B16,V64", ["F32"], mk_ctc_bwd)

    def mk_seg_bwd(dev, dt):
        go, y = torch.randn(65536), torch.rand(65536)
        idx = torch.randint(0, 4096, (65536,), dtype=torch.int32)
        sgo, sy, si = (_to_synop(t, dev) for t in (go, y, idx))
        return (lambda: synop.gnn_segment_softmax_bwd(sgo, sy, si, 4096)), None
    add("Backward", "gnn_seg_sm_bwd", "E65K,S4096", ["F32"], mk_seg_bwd)

    def mk_fno_bwd(dev, dt):
        sz, md = (64, 16) if dev == "cuda" else (16, 4)
        x, go = torch.randn(2, 16, sz, sz), torch.randn(2, 16, sz, sz)
        wr, wi = torch.randn(16, 16, md, md) * 0.05, torch.randn(16, 16, md, md) * 0.05
        sx, sgo, swr, swi = (_to_synop(t, dev) for t in (x, go, wr, wi))
        pt_fn = None
        if dev in ("cpu", "cuda"):
            xc, wrc, wic = x.to(dev).requires_grad_(True), wr.to(dev).requires_grad_(True), wi.to(dev).requires_grad_(True)
            goc = go.to(dev)
            xft = torch.fft.rfft2(xc)
            oft = torch.zeros(2, 16, sz, sz // 2 + 1, device="cuda", dtype=torch.complex64)
            oft[:, :, :md, :md] = torch.einsum("bixy,oixy->boxy", xft[:, :, :md, :md], torch.complex(wrc, wic))
            yr = torch.fft.irfft2(oft, s=(sz, sz))
            pt_fn = lambda: torch.autograd.grad(yr, (xc, wrc, wic), goc, retain_graph=True)
        return (lambda: synop.fno2d_spectral_conv_bwd(sgo, sx, swr, swi)), pt_fn
    add("Backward", "fno2d_bwd", "B2,C16,64x64(CPU16)", ["F32"], mk_fno_bwd)

    def mk_gla_bwd(dev, dt):
        t_len = 128 if dev == "cuda" else 32
        q, k, v, go = [torch.randn(2, 4, t_len, 64, dtype=dt) * 0.2 for _ in range(4)]
        g = torch.sigmoid(torch.randn(2, 4, t_len, 64, dtype=dt))
        sgo, sq, sk, sv, sg = (_to_synop(t, dev) for t in (go, q, k, v, g))
        return (lambda: synop.gla_bwd(sgo, sq, sk, sv, sg)), None
    add("Backward", "gla_bwd", "B2,H4,S128,D64", ["F32"], mk_gla_bwd)

    def mk_gdn_bwd(dev, dt):
        t_len = 128 if dev == "cuda" else 32
        q, v, go = [torch.randn(2, 4, t_len, 64, dtype=dt) * 0.2 for _ in range(3)]
        k = F.normalize(torch.randn(2, 4, t_len, 64), dim=-1).to(dt)
        a, b = torch.sigmoid(torch.randn(2, 4, t_len, dtype=dt)), torch.sigmoid(torch.randn(2, 4, t_len, dtype=dt))
        sgo, sq, sk, sv, sa, sb = (_to_synop(t, dev) for t in (go, q, k, v, a, b))
        return (lambda: synop.gated_deltanet_bwd(sgo, sq, sk, sv, sa, sb)), None
    add("Backward", "deltanet_bwd", "B2,H4,S128,D64", ["F32"], mk_gdn_bwd)

    def mk_m2_bwd(dev, dt):
        t_len = 128 if dev == "cuda" else 32
        x, go = torch.randn(2, 4, t_len, 64, dtype=dt) * 0.2, torch.randn(2, 4, t_len, 64, dtype=dt) * 0.2
        dt_t = F.softplus(torch.randn(2, 4, t_len, dtype=dt)) * 0.1
        a = -torch.rand(4) - 0.2
        b, c = torch.randn(2, 4, t_len, 16, dtype=dt) * 0.2, torch.randn(2, 4, t_len, 16, dtype=dt) * 0.2
        sgo, sx, sdt, sa, sb, sc = (_to_synop(t, dev) for t in (go, x, dt_t, a, b, c))
        return (lambda: synop.mamba2_ssd_bwd(sgo, sx, sdt, sa, sb, sc)), None
    add("Backward", "mamba2_ssd_bwd", "B2,H4,S128,P64,N16", ["F32"], mk_m2_bwd)

    def mk_nat_bwd(dev, dt):
        q, k, v, go = [torch.randn(1, 8, 16, 16, 64, dtype=dt) for _ in range(4)]
        sq, sk, sv, sgo = (_to_synop(t, dev) for t in (q, k, v, go))
        so = synop.natten_2d(sq, sk, sv, 5)
        return (lambda: synop.natten_2d_bwd(sgo, sq, sk, sv, so, 5)), None
    add("Backward", "natten_2d_bwd", "B1,H8,16x16,K5", ["BF16"], mk_nat_bwd)

    def mk_sta_bwd(dev, dt):
        q, k, v, go = [torch.randn(1, 4, 4, 8, 8, 64, dtype=dt) for _ in range(4)]
        sq, sk, sv, sgo = (_to_synop(t, dev) for t in (q, k, v, go))
        so = synop.video_sta_3d(sq, sk, sv, 3, 3, 3)
        return (lambda: synop.video_sta_3d_bwd(sgo, sq, sk, sv, so, 3, 3, 3)), None
    add("Backward", "video_sta_3d_bwd", "1x4x4x8x8,D64", ["BF16"], mk_sta_bwd)

    # =========================================================================
    # 9. Multi-DType Core Matrix (F64, FP8, NVFP4, I32, I64, U8, BOOL, C64)
    # =========================================================================
    def mk_f64_add(dev, dt):
        a, b = torch.randn(512, 512, dtype=torch.float64), torch.randn(512, 512, dtype=torch.float64)
        sa, sb = _to_synop(a, dev), _to_synop(b, dev)
        pt_fn = None
        if dev in ("cpu", "cuda"):
            ac, bc = a.to(dev), b.to(dev)
            pt_fn = lambda: ac + bc
        return (lambda: sa + sb), pt_fn
    add("DType/Core", "elem_add_f64", "512x512", ["F64"], mk_f64_add)

    def mk_fp8_cast(dev, dt):
        x = torch.randn(1024, 1024, dtype=torch.float32)
        sx = _to_synop(x, dev)
        pt_fn = (lambda: x.to(dev).to(torch.float8_e4m3fn)) if dev in ("cpu", "cuda") else None
        return (lambda: sx.cast("f8e4m3fn")), pt_fn
    add("DType/Core", "cast_fp8_e4m3fn", "1024x1024", ["FP8"], mk_fp8_cast)

    def mk_nvfp4(dev, dt):
        M, N, K = 256, 256, 512
        a_p = torch.randint(0, 255, (M, K // 2), dtype=torch.uint8)
        b_p = torch.randint(0, 255, (N, K // 2), dtype=torch.uint8)
        sa_s = torch.full((M, K // 16), 0x38, dtype=torch.uint8)
        sb_s = torch.full((N, K // 16), 0x38, dtype=torch.uint8)
        sa, sb, ssa, ssb = (_to_synop(t, dev) for t in (a_p, b_p, sa_s, sb_s))
        return (lambda: synop.nvfp4_gemm(sa, sb, ssa, ssb, M, N, K, "f32", "nvfp4")), None
    add("DType/Core", "nvfp4_gemm", "M256,K512,N256", ["NVFP4"], mk_nvfp4)

    def mk_int_add(dev, dt):
        a = torch.randint(0, 100, (1024, 1024), dtype=dt)
        b = torch.randint(0, 100, (1024, 1024), dtype=dt)
        sa, sb = _to_synop(a, dev), _to_synop(b, dev)
        pt_fn = None
        if dev in ("cpu", "cuda"):
            ac, bc = a.to(dev), b.to(dev)
            pt_fn = lambda: ac + bc
        return (lambda: sa + sb), pt_fn
    add("DType/Core", "elem_add_int", "1024x1024", ["I32", "I64", "U8"], mk_int_add)

    def mk_bool_where(dev, dt):
        cond = torch.rand(1024, 1024) > 0.5
        x, y = torch.randn(1024, 1024), torch.randn(1024, 1024)
        sc, sx, sy = (_to_synop(t, dev) for t in (cond, x, y))
        pt_fn = None
        if dev in ("cpu", "cuda"):
            cc, xc, yc = cond.to(dev), x.to(dev), y.to(dev)
            pt_fn = lambda: torch.where(cc, xc, yc)
        return (lambda: synop.where(sc, sx, sy)), pt_fn
    add("DType/Core", "where_bool", "1024x1024", ["BOOL"], mk_bool_where)

    def mk_c64_fft(dev, dt):
        x = torch.randn(64, 1024, dtype=torch.float32)
        sx = _to_synop(x, dev)
        pt_fn = None
        if dev in ("cpu", "cuda"):
            xc = x.to(dev)
            pt_fn = lambda: torch.fft.rfft(xc)
        return (lambda: synop.fft.rfft(sx)), pt_fn
    add("DType/Core", "rfft_to_c64", "B64,N1024", ["C64"], mk_c64_fft)

    return cases


def format_markdown(rows: list[BenchRow], meta: dict) -> str:
    ok_cnt = sum(1 for r in rows if r.status == "OK")
    pt_gpu_rows = [r for r in rows if r.speedup is not None]
    gpu_ge1 = sum(1 for r in pt_gpu_rows if r.speedup >= 1.0)
    pt_cpu_rows = [r for r in rows if r.cpu_speedup is not None]
    cpu_ge1 = sum(1 for r in pt_cpu_rows if r.cpu_speedup >= 1.0)
    pt_vram_rows = [r for r in rows if r.pt_vram_mb is not None]
    vram_ok = sum(1 for r in pt_vram_rows if r.vram_mb <= r.pt_vram_mb * 1.05 + 0.05)
    pt_ram_rows = [r for r in rows if r.pt_ram_mb is not None]
    ram_ok = sum(1 for r in pt_ram_rows if r.ram_mb <= r.pt_ram_mb * 1.05 + 0.05)
    lines = [
        "# SynOP Complete All-Architecture & Multi-DType 5-Metric 1:1 Benchmark Matrix",
        "",
        f"- **Timestamp (UTC)**: `{meta['timestamp']}`",
        f"- **GPU**: `{meta['gpu']}` | **PyTorch**: `{meta['pytorch']}` | **CPU**: `{meta['cpu']}`",
        f"- **Coverage**: `{len(rows)}` rows (`{ok_cnt}/{len(rows)} OK`)",
        f"- **1:1 vs PyTorch Summary**: GPU Speed `>=1.0x`: **`{gpu_ge1}/{len(pt_gpu_rows)}`** | CPU Speed `>=1.0x`: **`{cpu_ge1}/{len(pt_cpu_rows)}`** | VRAM `<=PT`: **`{vram_ok}/{len(pt_vram_rows)}`** | RAM `<=PT`: **`{ram_ok}/{len(pt_ram_rows)}`**",
        "- **5 Core Metrics**: `CPU (ms)` vs `PT CPU`, `CPU (%)`, `RAM (MB)` vs `PT RAM`, `VRAM (MB)` vs `PT VRAM`, `GPU (ms)` vs `PT GPU`",
        "",
        "| Domain | Op | Shape | DType | CPU (ms) | PT CPU | CPU Sp | CPU (%) | RAM (MB) | PT RAM | VRAM (MB) | PT VRAM | GPU (ms) | PT GPU | GPU Sp | Status |",
        "| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in rows:
        fmt = lambda v, s=".3f": f"{v:{s}}" if v is not None else "—"
        gsp = f"**{r.speedup:.2f}×**" if r.speedup is not None else "—"
        csp = f"**{r.cpu_speedup:.2f}×**" if r.cpu_speedup is not None else "—"
        lines.append(
            f"| {r.domain} | `{r.op}` | `{r.shape}` | `{r.dtype}` | "
            f"{fmt(r.cpu_ms, '.2f')} | {fmt(r.pt_cpu_ms, '.2f')} | {csp} | {fmt(r.cpu_pct, '.0f')}% | "
            f"{r.ram_mb:.2f} | {fmt(r.pt_ram_mb, '.2f')} | "
            f"{r.vram_mb:.2f} | {fmt(r.pt_vram_mb, '.2f')} | "
            f"{fmt(r.gpu_ms, '.4f')} | {fmt(r.pt_gpu_ms, '.4f')} | {gsp} | {r.status} |"
        )
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-md", default="/workspace/SynOP/benchmarks/results/arch_matrix_full.md")
    ap.add_argument("--out-json", default="/workspace/SynOP/benchmarks/results/arch_matrix_full.json")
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
            cpu_ms = pt_cpu_ms = cpu_speedup = cpu_pct = gpu_ms = pt_ms = speedup = None
            pt_ram_mb = pt_vram_mb = None
            ram_mb = vram_mb = 0.0
            status_parts = []
            if not args.skip_cpu:
                try:
                    s_cpu_fn, pt_cpu_fn = factory("cpu", dt)
                    cpu_ms, cpu_pct, ram_mb = _bench_cpu(s_cpu_fn)
                    if pt_cpu_fn is not None:
                        try:
                            pt_cpu_ms, _, pt_ram_mb = _bench_cpu(pt_cpu_fn)
                            cpu_speedup = pt_cpu_ms / max(cpu_ms, 1e-6)
                        except BaseException:
                            pt_cpu_ms = pt_ram_mb = cpu_speedup = None
                except BaseException as e:
                    status_parts.append(f"CPU:{type(e).__name__}")
            if has_cuda:
                try:
                    s_gpu_fn, pt_gpu_fn = factory("cuda", dt)
                    gpu_ms, vram_mb = _bench_gpu(s_gpu_fn, is_pytorch=False)
                    if pt_gpu_fn is not None:
                        pt_ms, pt_vram_mb = _bench_gpu(pt_gpu_fn, is_pytorch=True)
                        speedup = pt_ms / max(gpu_ms, 1e-6)
                except BaseException as e:
                    status_parts.append(f"GPU:{type(e).__name__}")
            status = "OK" if not status_parts else ",".join(status_parts)

            row = BenchRow(
                domain, op, shape, dt_name,
                cpu_ms, pt_cpu_ms, cpu_speedup, cpu_pct,
                ram_mb, pt_ram_mb, vram_mb, pt_vram_mb,
                gpu_ms, pt_ms, speedup, status,
            )
            rows.append(row)
            sp_s = f"{speedup:.2f}x" if speedup is not None else "-"
            csp_s = f"{cpu_speedup:.2f}x" if cpu_speedup is not None else "-"
            gm_s = f"{gpu_ms:.4f}" if gpu_ms is not None else "-"
            cm_s = f"{cpu_ms:.2f}" if cpu_ms is not None else "-"
            pv_s = f"/{pt_vram_mb:.2f}" if pt_vram_mb is not None else ""
            pr_s = f"/{pt_ram_mb:.2f}" if pt_ram_mb is not None else ""
            print(f"{domain:<15} {op:<18} {dt_name:<5} | CPU {cm_s:>7}ms ({csp_s:>6}) | GPU {gm_s:>7}ms ({sp_s:>6}) | RAM {ram_mb:5.2f}{pr_s}MB | VRAM {vram_mb:5.2f}{pv_s}MB | {status}")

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
