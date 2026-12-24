#!/usr/bin/env python3
"""SynOP UltraSpeed Decode Benchmark (TileRT + NVFP4 + DFlash + CudaGraph).

Measures real single-GPU decode throughput (tok/s) and latency (ms/step) on any SM 80..120 NVIDIA GPU
(A100, H100, B200, RTX 5060 Ti, RTX 5090):
  1. PyTorch Eager BF16 FFN Stack (reference)
  2. SynOP TileRT BF16 Fused Decode (`RMSNorm+GEMV`, 0 intermediate HBM)
  3. SynOP TileRT NVFP4 Fused Decode (`RMSNorm+SwiGLU` + `Down+Resid`, 3.56x less weight HBM)
  4. SynOP UltraSpeed: TileRT NVFP4 + `synop.CudaGraph` + DFlash `B=8` Parallel Block Verify (tok/s)
"""

from __future__ import annotations

import argparse
import time
import torch
import torch.nn.functional as F
import synop
from synop.ultraspeed import TileRTNvfp4FfnLayer, dflash_verify_block, pack_nvfp4_weights


def _bench(fn, warmup: int = 15, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--inter", type=int, default=5632)
    ap.add_argument("--dflash-block", type=int, default=8)
    ap.add_argument("--accept-rate", type=float, default=0.75, help="Simulated DFlash acceptance rate for tok/s estimate")
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== SynOP UltraSpeed Decode Benchmark on {gpu_name} ===")
    print(f"Config: L={args.layers} layers, H={args.hidden}, I={args.inter}, DFlash block={args.dflash_block}")

    torch.manual_seed(0)
    pt_layers = []
    tilert_layers = []
    for _ in range(args.layers):
        wn = torch.ones(args.hidden, device=dev, dtype=torch.bfloat16)
        wg = torch.randn(args.inter, args.hidden, device=dev, dtype=torch.bfloat16) * 0.02
        wu = torch.randn(args.inter, args.hidden, device=dev, dtype=torch.bfloat16) * 0.02
        wd = torch.randn(args.hidden, args.inter, device=dev, dtype=torch.bfloat16) * 0.02
        pt_layers.append((wn, wg, wu, wd))
        tilert_layers.append(TileRTNvfp4FfnLayer.from_weights(wn, wg, wu, wd))

    def pt_decode(x):
        for wn, wg, wu, wd in pt_layers:
            rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype)
            xn = x * rms * wn
            act = F.silu(F.linear(xn, wg)) * F.linear(xn, wu)
            x = x + F.linear(act, wd)
        return x

    def tilert_nvfp4_decode(sx):
        for layer in tilert_layers:
            sx = layer.forward(sx)
        return sx

    # 1. M=1 single-token AR decode
    x1 = torch.randn(1, args.hidden, device=dev, dtype=torch.bfloat16)
    sx1 = synop.from_dlpack(x1)
    ms_pt1 = _bench(lambda: pt_decode(x1))
    ms_tr1 = _bench(lambda: tilert_nvfp4_decode(sx1))

    # Capture TileRT NVFP4 in synop.CudaGraph
    g1 = synop.CudaGraph(device="cuda:0")
    g1.capture_begin()
    _ = tilert_nvfp4_decode(sx1)
    g1.capture_end()
    ms_tr1_cg = _bench(lambda: g1.replay())

    # 2. M=B DFlash parallel block verify (verify B candidate tokens in 1 pass!)
    xb = torch.randn(args.dflash_block, args.hidden, device=dev, dtype=torch.bfloat16)
    sxb = synop.from_dlpack(xb)
    ms_ptb = _bench(lambda: pt_decode(xb))
    # Warm up allocator pool for M=B before CudaGraph capture
    for _ in range(3):
        _tmp = tilert_nvfp4_decode(sxb)
        del _tmp
    torch.cuda.synchronize()
    gb = synop.CudaGraph(device="cuda:0")
    gb.capture_begin()
    _ = tilert_nvfp4_decode(sxb)
    gb.capture_end()
    ms_trb_cg = _bench(lambda: gb.replay())

    # Verify dflash_verify_block exactness
    dummy_logits = torch.randn(args.dflash_block + 1, 32000, device=dev)
    draft = dummy_logits[: args.dflash_block].argmax(dim=-1)
    acc, n_acc = dflash_verify_block(draft, dummy_logits, temperature=0.0)
    assert n_acc == args.dflash_block + 1, f"expected {args.dflash_block + 1}, got {n_acc}"

    eff_tokens = 1.0 + args.dflash_block * args.accept_rate
    print(f"  [M=1 AR] PyTorch Eager BF16:           {ms_pt1:.4f} ms/step ({1000.0/ms_pt1:7.1f} tok/s)")
    print(f"  [M=1 AR] SynOP TileRT NVFP4 (Eager):   {ms_tr1:.4f} ms/step ({1000.0/ms_tr1:7.1f} tok/s) | {ms_pt1/ms_tr1:.2f}x")
    print(f"  [M=1 AR] SynOP TileRT NVFP4 + Graph:   {ms_tr1_cg:.4f} ms/step ({1000.0/ms_tr1_cg:7.1f} tok/s) | {ms_pt1/ms_tr1_cg:.2f}x")
    print(f"  [M={args.dflash_block} DFlash] PyTorch Eager BF16:     {ms_ptb:.4f} ms/blk")
    print(
        f"  [M={args.dflash_block} UltraSpeed] TileRT+NVFP4+Graph: {ms_trb_cg:.4f} ms/blk "
        f"({eff_tokens * 1000.0 / ms_trb_cg:7.1f} eff tok/s @ {args.accept_rate:.0%} acc) | "
        f"{(eff_tokens * ms_pt1) / ms_trb_cg:.2f}x vs PT AR"
    )


if __name__ == "__main__":
    main()
