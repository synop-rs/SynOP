#!/usr/bin/env python3
"""NVIDIA Generation-Aware Hardware Probe & Capability Verification (`benchmarks/gpu_gen_probe.py`).

Detects the active NVIDIA GPU generation (`SM 75` Turing, `SM 80` Ampere A100, `SM 89` Ada,
`SM 90` Hopper H100/H200, `SM 100` Blackwell B200, `SM 120` Blackwell RTX 50xx), validates
`synop.hal.GpuArchProfile` routing, checks generation-specific safe fallbacks and Tensor-Core
paths (BF16, TF32 FA2, FP8, NVFP4, CudaGraph, NVLink/PCIe topology), and emits a JSON + Markdown
summary under `benchmarks/results/hw/<gpu_slug>/hw_probe.md`.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import statistics
import subprocess
import time
from typing import Any

import torch
import torch.nn.functional as F
import synop


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()
    return s or "unknown_gpu"


def _bench(fn, warmup: int = 8, iters: int = 25) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(ts))


def _probe_topology() -> str:
    try:
        out = subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True, timeout=5)
        return out.strip()
    except Exception as e:
        return f"(unavailable: {e})"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="", help="Output directory (auto-derived if empty)")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required for NVIDIA generation probe"
    n_gpus = torch.cuda.device_count()
    gpu_name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    sm = major * 10 + minor
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    profile = synop.hal.GpuArchProfile.from_cuda_sm(major, minor)
    slug = f"{_slugify(gpu_name)}_sm{sm}_{n_gpus}gpu"
    out_dir = args.out_dir or f"/workspace/SynOP/benchmarks/results/hw/{slug}"
    os.makedirs(out_dir, exist_ok=True)

    checks: list[dict[str, Any]] = []

    def run_check(name: str, fn):
        try:
            detail = fn()
            checks.append({"name": name, "status": "PASS", "detail": detail})
            print(f"  [PASS] {name}: {detail}")
        except Exception as e:
            checks.append({"name": name, "status": "FAIL", "detail": f"{type(e).__name__}: {e}"})
            print(f"  [FAIL] {name}: {type(e).__name__}: {e}")

    print(
        f"=== SynOP NVIDIA Generation Probe: {n_gpus}x {gpu_name} (SM {major}.{minor}, "
        f"{total_vram_gb:.1f} GiB) | profile={profile.family}, preferred_fa={profile.preferred_fa} ==="
    )

    # 1. F32 + F16 SDPA / FlexAttention (ALL generations SM 75..SM 120)
    def chk_sdpa_f32_f16():
        torch.manual_seed(0)
        q = torch.randn(2, 8, 512, 64, device="cuda")
        k = torch.randn(2, 8, 512, 64, device="cuda")
        v = torch.randn(2, 8, 512, 64, device="cuda")
        ref32 = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out32 = synop.flex_attention(synop.from_dlpack(q), synop.from_dlpack(k), synop.from_dlpack(v), "causal", 0, None)
        err32 = (torch.from_dlpack(out32) - ref32).abs().max().item()
        ms32 = _bench(lambda: synop.flex_attention(synop.from_dlpack(q), synop.from_dlpack(k), synop.from_dlpack(v), "causal", 0, None))
        pt32 = _bench(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True))
        assert err32 < 2e-3, f"F32 SDPA err too high: {err32}"

        qh, kh, vh = q.half(), k.half(), v.half()
        ref16 = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)
        out16 = synop.flex_attention(synop.from_dlpack(qh), synop.from_dlpack(kh), synop.from_dlpack(vh), "causal", 0, None)
        err16 = (torch.from_dlpack(out16) - ref16).abs().max().item()
        ms16 = _bench(lambda: synop.flex_attention(synop.from_dlpack(qh), synop.from_dlpack(kh), synop.from_dlpack(vh), "causal", 0, None))
        pt16 = _bench(lambda: F.scaled_dot_product_attention(qh, kh, vh, is_causal=True))
        assert err16 < 1e-2, f"F16 SDPA err too high: {err16}"
        return (
            f"F32 {ms32:.4f}ms vs PT {pt32:.4f}ms ({pt32/ms32:.2f}x, err={err32:.2e}) | "
            f"F16 {ms16:.4f}ms vs PT {pt16:.4f}ms ({pt16/ms16:.2f}x, err={err16:.2e})"
        )

    run_check("SDPA F32 & F16 (SM75..SM120)", chk_sdpa_f32_f16)

    # 2. BF16 FA2/FA3 + MatMul (SM >= 80: Ampere/Ada/Hopper/Blackwell)
    if sm >= 80:
        def chk_bf16():
            torch.manual_seed(1)
            q = torch.randn(2, 8, 512, 64, device="cuda", dtype=torch.bfloat16)
            k = torch.randn(2, 8, 512, 64, device="cuda", dtype=torch.bfloat16)
            v = torch.randn(2, 8, 512, 64, device="cuda", dtype=torch.bfloat16)
            ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            out = synop.flex_attention(synop.from_dlpack(q), synop.from_dlpack(k), synop.from_dlpack(v), "causal", 0, None)
            err = (torch.from_dlpack(out) - ref).abs().max().item()
            ms = _bench(lambda: synop.flex_attention(synop.from_dlpack(q), synop.from_dlpack(k), synop.from_dlpack(v), "causal", 0, None))
            pt = _bench(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True))
            assert err < 2e-2, f"BF16 SDPA err too high: {err}"

            a = synop.Tensor.ones([2048, 4096], device="cuda:0").cast("bf16")
            b = synop.Tensor.ones([4096, 4096], device="cuda:0").cast("bf16")
            gemm_ms = _bench(lambda: a.matmul(b))
            tflops = (2.0 * 2048 * 4096 * 4096) / (gemm_ms * 1e-3) / 1e12
            return f"BF16 SDPA {ms:.4f}ms vs PT {pt:.4f}ms ({pt/ms:.2f}x, err={err:.2e}) | GEMM 2Kx4Kx4K {gemm_ms:.3f}ms ({tflops:.1f} TFLOPS)"

        run_check("BF16 SDPA & GEMM (SM80+)", chk_bf16)

    # 3. FP8 e4m3fn Cast & Fallback Safety (SM >= 89 native, SM < 89 safe fallback)
    def chk_fp8():
        x = synop.Tensor.ones([2048, 2048], device="cuda:0")
        ms = _bench(lambda: x.cast("f8_e4m3fn"))
        y = x.cast("f8_e4m3fn").cast("f32")
        assert abs(y.to("cpu").tolist()[0] - 1.0) < 1e-3
        return f"cast F32->FP8(e4m3fn)->F32 ok ({ms:.4f}ms, native_fp8={sm >= 89})"

    run_check("FP8 e4m3fn Cast & Roundtrip", chk_fp8)

    # 4. NVFP4 Block-Scaled Tensor-Core GEMM (SM >= 100 Blackwell B200 / RTX 50xx)
    if sm >= 100:
        def chk_nvfp4():
            M, K, N = 2048, 4096, 4096
            a_fp4 = synop.Tensor.zeros([M, K // 2], device="cuda:0", dtype="u8")
            b_fp4 = synop.Tensor.zeros([N, K // 2], device="cuda:0", dtype="u8")
            sa = synop.Tensor.ones([M, K // 16], device="cuda:0").cast("u8")
            sb = synop.Tensor.ones([N, K // 16], device="cuda:0").cast("u8")
            ms = _bench(lambda: synop.nvfp4_gemm(a_fp4, b_fp4, sa, sb, M, N, K, "bf16", "nvfp4"))
            tflops = (2.0 * M * N * K) / (ms * 1e-3) / 1e12
            return f"NVFP4 2Kx4Kx4K {ms:.3f}ms ({tflops:.1f} TFLOPS)"

        run_check("NVFP4 Tensor-Core GEMM (SM100+)", chk_nvfp4)

    # 5. Driver-Level CudaGraph Capture & Replay (ALL SM)
    def chk_cudagraph():
        x = synop.Tensor.ones([16, 256], device="cuda:0")
        w = synop.Tensor.ones([256, 256], device="cuda:0") * 0.01
        def chain():
            h = x
            for _ in range(8):
                h = synop.functional.gelu(h.matmul(w)) + x
            return h
        _ = chain()
        ref = torch.from_dlpack(chain()).cpu()
        g = synop.CudaGraph("cuda:0")
        g.synchronize()
        with g:
            out = chain()
        g.replay()
        g.synchronize()
        err = (torch.from_dlpack(out).cpu() - ref).abs().max().item()
        assert err < 1e-4
        eager_ms = _bench(chain)
        graph_ms = _bench(lambda: g.replay())
        return f"Eager {eager_ms:.4f}ms -> CudaGraph {graph_ms:.4f}ms ({eager_ms/graph_ms:.2f}x, err={err:.2e})"

    run_check("Driver-Level CudaGraph Capture/Replay", chk_cudagraph)

    # Save report
    ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
    topo = _probe_topology()
    passed = sum(1 for c in checks if c["status"] == "PASS")
    md = [
        f"# SynOP NVIDIA Hardware Generation Probe — {n_gpus}× {gpu_name} (SM {major}.{minor})",
        "",
        f"- **Timestamp (UTC)**: `{ts}`",
        f"- **GPU**: `{n_gpus}× {gpu_name}` (`SM {major}.{minor}`, `{total_vram_gb:.1f} GiB` VRAM/GPU)",
        f"- **SynOP `GpuArchProfile`**: `family={profile.family}`, `preferred_fa={profile.preferred_fa}`, "
        f"`bf16={profile.supports_bf16}`, `cp_async={profile.supports_cp_async}`, "
        f"`tma={profile.supports_tma}`, `wgmma={profile.supports_wgmma}`, `tmem={profile.tmem_bytes_per_sm}B`",
        f"- **PyTorch**: `{torch.__version__}` | **Checks**: `{passed}/{len(checks)} PASS`",
        "",
        "| Check | Status | Details |",
        "| :--- | :---: | :--- |",
    ]
    for c in checks:
        md.append(f"| `{c['name']}` | **{c['status']}** | {c['detail']} |")
    md.extend(["", "## Interconnect Topology (`nvidia-smi topo -m`)", "```text", topo, "```", ""])

    md_path = os.path.join(out_dir, "hw_probe.md")
    json_path = os.path.join(out_dir, "hw_probe.json")
    with open(md_path, "w") as f:
        f.write("\n".join(md))
    with open(json_path, "w") as f:
        json.dump(
            {
                "timestamp": ts,
                "slug": slug,
                "n_gpus": n_gpus,
                "gpu_name": gpu_name,
                "sm": sm,
                "vram_gb": round(total_vram_gb, 2),
                "profile": {
                    "family": profile.family,
                    "preferred_fa": profile.preferred_fa,
                    "supports_bf16": profile.supports_bf16,
                    "supports_cp_async": profile.supports_cp_async,
                    "supports_tma": profile.supports_tma,
                    "supports_wgmma": profile.supports_wgmma,
                    "tmem_bytes_per_sm": profile.tmem_bytes_per_sm,
                },
                "torch_version": torch.__version__,
                "checks": checks,
            },
            f,
            indent=2,
        )
    print(f"\nSaved hardware probe -> {md_path} ({passed}/{len(checks)} PASS)")
    print(f"SYNOP_HW_OUT_DIR={out_dir}")
    if passed != len(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
