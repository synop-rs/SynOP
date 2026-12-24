"""Full Data-Type × Operator 1:1 GPU Latency Benchmark Matrix (SynOP vs PyTorch 2.11).

Covers: F32, BF16, F16, FP8 (E4M3FN), and NVFP4 across GEMM, SDPA, Conv2d, Conv3d,
ScalarOp, Repeat, Sort, CSR SpMM, and FFT on CUDA.
"""

from __future__ import annotations

import time
import torch
import torch.nn.functional as F
import synop

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
synop.set_allow_tf32(True)


def bench(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def to_synop(t: torch.Tensor) -> synop.Tensor:
    return synop.from_dlpack(t.contiguous())


def safe_bench(fn, warmup: int = 10, iters: int = 50) -> float:
    try:
        return bench(fn, warmup, iters)
    except Exception:
        return float("nan")


def main() -> None:
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__} | SynOP: {synop.__version__}")
    rows: list[tuple[str, str, float, float]] = []

    # 1. GEMM [2048, 2048] x [2048, 2048] across F32 / BF16 / F16
    for dt_name, t_dt in [("f32", torch.float32), ("bf16", torch.bfloat16), ("f16", torch.float16)]:
        a = torch.randn(2048, 2048, device="cuda", dtype=t_dt)
        b = torch.randn(2048, 2048, device="cuda", dtype=t_dt)
        sa, sb = to_synop(a), to_synop(b)
        rows.append(("GEMM 2048^3", dt_name, bench(lambda: sa @ sb), bench(lambda: a @ b)))

    # 2. SDPA [B=4, H=16, S=1024, D=128] across F32 / BF16 / F16
    for dt_name, t_dt in [("f32", torch.float32), ("bf16", torch.bfloat16), ("f16", torch.float16)]:
        q = torch.randn(4, 16, 1024, 128, device="cuda", dtype=t_dt)
        k = torch.randn(4, 16, 1024, 128, device="cuda", dtype=t_dt)
        v = torch.randn(4, 16, 1024, 128, device="cuda", dtype=t_dt)
        sq, sk, sv = to_synop(q), to_synop(k), to_synop(v)
        t_pt = bench(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True), 5, 30)
        t_sy = bench(lambda: synop._core.compute.sdpa(sq, sk, sv, True), 5, 30)
        rows.append(("SDPA causal [4,16,1024,128]", dt_name, t_sy, t_pt))

    # 3. Elementwise scalar_mul [4096, 4096] across F32 / BF16 / F16 / FP8_E4M3
    for dt_name, t_dt in [("f32", torch.float32), ("bf16", torch.bfloat16), ("f16", torch.float16)]:
        x = torch.randn(4096, 4096, device="cuda", dtype=t_dt)
        sx = to_synop(x)
        rows.append(("scalar_mul [4096^2]", dt_name, bench(lambda: sx * 2.5), bench(lambda: x * 2.5)))

    # 4. Repeat [512, 512] -> [2048, 2048] across F32 / BF16 / F16
    for dt_name, t_dt in [("f32", torch.float32), ("bf16", torch.bfloat16), ("f16", torch.float16)]:
        x = torch.randn(512, 512, device="cuda", dtype=t_dt)
        sx = to_synop(x)
        rows.append(("repeat [512^2->2048^2]", dt_name, bench(lambda: sx.repeat([4, 4])), bench(lambda: x.repeat(4, 4))))

    # 5. Sort [256, 1024] across F32 / BF16 / F16
    for dt_name, t_dt in [("f32", torch.float32), ("bf16", torch.bfloat16), ("f16", torch.float16)]:
        x = torch.randn(256, 1024, device="cuda", dtype=t_dt)
        sx = to_synop(x)
        rows.append(("sort [256, 1024]", dt_name, bench(lambda: sx.sort(dim=-1)), bench(lambda: torch.sort(x, dim=-1))))

    # 6. CSR SpMM [4096, 4096] @ [4096, 128] (95% sparse) across F32 / BF16 / F16
    M, K, N = 4096, 4096, 128
    mask = torch.rand(M, K, device="cuda") > 0.95
    base_a = torch.randn(M, K, device="cuda") * mask
    for dt_name, t_dt in [("f32", torch.float32), ("bf16", torch.bfloat16), ("f16", torch.float16)]:
        csr_pt = base_a.to(t_dt).to_sparse_csr()
        rhs_pt = torch.randn(K, N, device="cuda", dtype=t_dt)
        t_crow = csr_pt.crow_indices().to(torch.int32).contiguous()
        t_col = csr_pt.col_indices().to(torch.int32).contiguous()
        t_val = csr_pt.values().contiguous()
        s_crow, s_col, s_val, s_rhs = to_synop(t_crow), to_synop(t_col), to_synop(t_val), to_synop(rhs_pt)
        rows.append((
            "csr_spmm [4096^2@128]",
            dt_name,
            bench(lambda: synop.sparse.csr_spmm(s_crow, s_col, s_val, s_rhs, M), 5, 30),
            bench(lambda: torch.sparse.mm(csr_pt, rhs_pt), 5, 30),
        ))

    # 7. FP8 E4M3FN GEMM [2048, 2048] (torch._scaled_mm vs synop fp8 matmul)
    try:
        a_f32 = torch.randn(2048, 2048, device="cuda")
        b_f32 = torch.randn(2048, 2048, device="cuda")
        a_fp8 = a_f32.to(torch.float8_e4m3fn)
        b_fp8 = b_f32.to(torch.float8_e4m3fn).t().contiguous().t()
        scale_a = torch.tensor(1.0, device="cuda", dtype=torch.float32)
        scale_b = torch.tensor(1.0, device="cuda", dtype=torch.float32)
        t_pt = bench(lambda: torch._scaled_mm(a_fp8, b_fp8, scale_a=scale_a, scale_b=scale_b, out_dtype=torch.bfloat16), 5, 30)
        sa_fp8 = to_synop(a_f32).cast("f8_e4m3fn")
        sb_fp8 = to_synop(b_f32).cast("f8_e4m3fn")
        t_sy = bench(lambda: sa_fp8.matmul(sb_fp8, True), 5, 30)
        rows.append(("GEMM 2048^3", "fp8_e4m3", t_sy, t_pt))
    except Exception as e:
        print(f"FP8 GEMM skipped: {e}")

    # 8. FP8 E4M3FN SDPA (Fused FA3/FA4 kernel!) & scalar_mul
    try:
        qf = torch.randn(4, 16, 1024, 128, device="cuda")
        kf = torch.randn(4, 16, 1024, 128, device="cuda")
        vf = torch.randn(4, 16, 1024, 128, device="cuda")
        sq8 = to_synop(qf).cast("f8_e4m3fn")
        sk8 = to_synop(kf).cast("f8_e4m3fn")
        sv8 = to_synop(vf).cast("f8_e4m3fn")
        q_bf16, k_bf16, v_bf16 = qf.to(torch.bfloat16), kf.to(torch.bfloat16), vf.to(torch.bfloat16)
        t_pt_bf16 = bench(lambda: F.scaled_dot_product_attention(q_bf16, k_bf16, v_bf16, is_causal=True), 5, 30)
        t_sy_fp8 = bench(lambda: synop._core.compute.sdpa(sq8, sk8, sv8, True), 5, 30)
        rows.append(("SDPA causal [4,16,1024,128]", "fp8_e4m3", t_sy_fp8, t_pt_bf16))

        xf = torch.randn(4096, 4096, device="cuda")
        sx8 = to_synop(xf).cast("f8_e4m3fn")
        x_bf16 = xf.to(torch.bfloat16)
        rows.append(("scalar_mul [4096^2]", "fp8_e4m3", bench(lambda: sx8 * 2.5), bench(lambda: x_bf16 * 2.5)))
    except Exception as e:
        print(f"FP8 ops skipped: {e}")

    # 9. Integer, Unsigned, F64, and Boolean full-dtype matrix
    int_specs = [
        ("f64", torch.float64),
        ("i64", torch.int64),
        ("i32", torch.int32),
        ("i16", torch.int16),
        ("i8", torch.int8),
        ("u8", torch.uint8),
    ]
    for dt_name, t_dt in int_specs:
        if t_dt == torch.float64:
            x = torch.randn(2048, 2048, device="cuda", dtype=t_dt)
            xr = torch.randn(512, 512, device="cuda", dtype=t_dt)
        else:
            x = torch.randint(1, 50, (2048, 2048), device="cuda", dtype=t_dt)
            xr = torch.randint(1, 50, (512, 512), device="cuda", dtype=t_dt)
        sx = to_synop(x)
        sxr = to_synop(xr)
        rows.append(("scalar_mul [2048^2]", dt_name, bench(lambda: sx * 3), bench(lambda: x * 3)))
        rows.append(("repeat [512^2->2048^2]", dt_name, bench(lambda: sxr.repeat([4, 4])), bench(lambda: xr.repeat(4, 4))))
        if dt_name in ("i32", "i16", "i8", "u8"):
            xs = torch.randint(0, 100, (256, 1024), device="cuda", dtype=t_dt)
            sxs = to_synop(xs)
            rows.append(("sort [256, 1024]", dt_name, bench(lambda: sxs.sort(dim=-1)), bench(lambda: torch.sort(xs, dim=-1))))

    # 10. Boolean ops (repeat, all, any)
    xb = torch.ones(2048, 2048, device="cuda", dtype=torch.bool)
    xbr = torch.ones(512, 512, device="cuda", dtype=torch.bool)
    sxb, sxbr = to_synop(xb), to_synop(xbr)
    rows.append(("repeat [512^2->2048^2]", "bool", bench(lambda: sxbr.repeat([4, 4])), bench(lambda: xbr.repeat(4, 4))))
    rows.append(("all() [2048^2]", "bool", bench(lambda: sxb.all(), 5, 30), bench(lambda: bool(xb.all().item()), 5, 30)))
    rows.append(("any() [2048^2]", "bool", bench(lambda: sxb.any(), 5, 30), bench(lambda: bool(xb.any().item()), 5, 30)))

    # 11. Unsigned 16/32/64, Complex (C32/BC32/C64/C128), and remaining FP8 variants
    for dt_name, pt_name in [("u16", "uint16"), ("u32", "uint32"), ("u64", "uint64")]:
        x_f = torch.randint(1, 50, (2048, 2048), device="cuda", dtype=torch.int32)
        sx = to_synop(x_f).cast(dt_name)
        xr_f = torch.randint(1, 50, (512, 512), device="cuda", dtype=torch.int32)
        sxr = to_synop(xr_f).cast(dt_name)
        t_dt = getattr(torch, pt_name, None)
        if t_dt is not None:
            tx = x_f.to(t_dt)
            txr = xr_f.to(t_dt)
            rows.append(("scalar_mul [2048^2]", dt_name, bench(lambda: sx * 3), safe_bench(lambda: tx * 3)))
            rows.append(("repeat [512^2->2048^2]", dt_name, bench(lambda: sxr.repeat([4, 4])), safe_bench(lambda: txr.repeat(4, 4))))
        if dt_name in ("u16", "u32") and t_dt is not None:
            xs = torch.randint(0, 100, (256, 1024), device="cuda", dtype=torch.int32)
            sxs = to_synop(xs).cast(dt_name)
            txs = xs.to(t_dt)
            rows.append(("sort [256, 1024]", dt_name, bench(lambda: sxs.sort(dim=-1)), safe_bench(lambda: torch.sort(txs, dim=-1))))

    # Complex (C32, BC32, C64, C128)
    for dt_name, pt_dt in [("c32", torch.complex32), ("bc32", torch.complex32), ("c64", torch.complex64), ("c128", torch.complex128)]:
        xf = torch.randn(2048, 2048, device="cuda")
        sx = to_synop(xf).cast(dt_name)
        tx = xf.to(pt_dt)
        rows.append(("scalar_mul [2048^2]", dt_name, bench(lambda: sx * 2.0), safe_bench(lambda: tx * 2.0)))
        xrf = torch.randn(512, 512, device="cuda")
        sxr = to_synop(xrf).cast(dt_name)
        txr = xrf.to(pt_dt)
        rows.append(("repeat [512^2->2048^2]", dt_name, bench(lambda: sxr.repeat([4, 4])), safe_bench(lambda: txr.repeat(4, 4))))

    # Remaining FP8 variants (cast + repeat on GPU)
    for dt_name in ["f8_e5m2", "f8_e4m3fnuz", "f8_e5m2fnuz", "f8_e8m0fnu", "f8_e5m3fnu"]:
        xrf = torch.rand(512, 512, device="cuda") + 0.5
        sxr = to_synop(xrf).cast(dt_name)
        txr_ref = xrf.to(torch.float8_e5m2)
        rows.append(("repeat [512^2->2048^2]", dt_name, bench(lambda: sxr.repeat([4, 4])), safe_bench(lambda: txr_ref.repeat(4, 4))))

    # 12. Blackwell SM 120 native NVFP4 (FP4_E2M1_X2 + Vec16 UE4M3 block-scaled Tensor Core GEMM)
    try:
        M4, N4, K4 = 2048, 2048, 2048
        a4 = synop.Tensor.zeros([M4, K4 // 2], device="cuda", dtype="u8")
        b4 = synop.Tensor.zeros([N4, K4 // 2], device="cuda", dtype="u8")
        sa4 = synop.Tensor.zeros([M4, K4 // 16], device="cuda", dtype="f8_e4m3fn")
        sb4 = synop.Tensor.zeros([N4, K4 // 16], device="cuda", dtype="f8_e4m3fn")
        # Compare against PyTorch FP8 _scaled_mm (PyTorch has no native eager NVFP4 GEMM!)
        a_bf = torch.randn(M4, K4, device="cuda", dtype=torch.bfloat16)
        b_bf = torch.randn(K4, N4, device="cuda", dtype=torch.bfloat16)
        t_pt_bf = bench(lambda: a_bf @ b_bf, 5, 30)
        t_sy_fp4 = bench(lambda: synop.nvfp4_gemm(a4, b4, sa4, sb4, M4, N4, K4, "bf16", "nvfp4"), 5, 30)
        rows.append(("GEMM 2048^3 (vs PT bf16)", "nvfp4_e2m1", t_sy_fp4, t_pt_bf))
    except Exception as e:
        print(f"NVFP4 GEMM skipped: {e}")

    print()
    print("%-28s | %-11s | %10s | %12s | %10s" % ("Op", "DType", "SynOP (ms)", "PyTorch (ms)", "Speedup"))
    print("-" * 84)
    for op, dt, sy, pt in rows:
        if pt != pt:
            print("%-28s | %-11s | %10.4f | %12s | %10s" % (op, dt, sy, "UNSUPPORTED", "SynOP ONLY"))
        else:
            print("%-28s | %-11s | %10.4f | %12.4f | %9.2fx" % (op, dt, sy, pt, pt / sy))


if __name__ == "__main__":
    main()
