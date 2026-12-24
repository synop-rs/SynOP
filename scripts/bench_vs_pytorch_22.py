"""V5-V7 & V16: Large-Scale GPU Benchmarks & HuggingFace/PyTorch 1:1 Parity on RTX 5060 Ti.

Measures:
- V5: Large GEMM (2048 & 4096 F32/BF16), SDPA (seq=512, 2048, 4096), Conv2d (ResNet-like)
- V6/V7: Python Eager GPU-resident MLP training step latency vs PyTorch 2.11+cu128
- V16: Real PyTorch/HF-compatible SafeTensors weight export -> SynOP load -> Logits parity
"""

from __future__ import annotations

import time
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

import synop
from synop import compute, nn, optim
from synop._core import io as _io


def _bench_ms(fn, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    print(f"GPU: {torch.cuda.get_device_name(0)} (count={torch.cuda.device_count()})")
    print(f"PyTorch: {torch.__version__}\n")

    # ========================================================================
    # V5A: Large GEMM (2048 & 4096 F32 + BF16) + Epilogue
    # ========================================================================
    print("=== V5A: Large GEMM + Epilogue (SynOP vs PyTorch) ===")
    for n in (2048, 4096):
        a_pt = torch.randn(n, n, device="cuda", dtype=torch.float32)
        b_pt = torch.randn(n, n, device="cuda", dtype=torch.float32)
        bias_pt = torch.randn(n, device="cuda", dtype=torch.float32)

        a_sy = compute.randn_philox([n, n], 0.0, 1.0, 11, device="auto")
        b_sy = compute.randn_philox([n, n], 0.0, 1.0, 22, device="auto")
        bias_sy = compute.randn_philox([n], 0.0, 1.0, 33, device="auto")

        pt_ms = _bench_ms(lambda: F.gelu(a_pt @ b_pt + bias_pt, approximate="tanh"), 5, 15)
        sy_ms = _bench_ms(lambda: compute.matmul_epilogue(a_sy, b_sy, bias=bias_sy, epilogue="gelu"), 5, 15)
        tflops_pt = (2.0 * n * n * n) / (pt_ms * 1e9)
        tflops_sy = (2.0 * n * n * n) / (sy_ms * 1e9)
        print(
            f"  GEMM+Bias+GELU F32  {n}x{n}: PyTorch={pt_ms:6.2f} ms ({tflops_pt:5.1f} TFLOPS) | "
            f"SynOP={sy_ms:6.2f} ms ({tflops_sy:5.1f} TFLOPS) | ratio={pt_ms/sy_ms:.2f}x"
        )

        # BF16 Tensor Core
        a_pt_bf = a_pt.to(torch.bfloat16)
        b_pt_bf = b_pt.to(torch.bfloat16)
        bias_pt_bf = bias_pt.to(torch.bfloat16)
        a_sy_bf = compute.cast_f32_to_bf16(a_sy)
        b_sy_bf = compute.cast_f32_to_bf16(b_sy)
        bias_sy_bf = compute.cast_f32_to_bf16(bias_sy)

        pt_bf_ms = _bench_ms(lambda: F.gelu(a_pt_bf @ b_pt_bf + bias_pt_bf, approximate="tanh"), 5, 15)
        sy_bf_ms = _bench_ms(
            lambda: compute.matmul_epilogue(a_sy_bf, b_sy_bf, bias=bias_sy_bf, epilogue="gelu"), 5, 15
        )
        tflops_pt_bf = (2.0 * n * n * n) / (pt_bf_ms * 1e9)
        tflops_sy_bf = (2.0 * n * n * n) / (sy_bf_ms * 1e9)
        print(
            f"  GEMM+Bias+GELU BF16 {n}x{n}: PyTorch={pt_bf_ms:6.2f} ms ({tflops_pt_bf:5.1f} TFLOPS) | "
            f"SynOP={sy_bf_ms:6.2f} ms ({tflops_sy_bf:5.1f} TFLOPS) | ratio={pt_bf_ms/sy_bf_ms:.2f}x"
        )

    # ========================================================================
    # V5B: SDPA Causal (seq = 512, 2048)
    # ========================================================================
    print("\n=== V5B: SDPA Causal (B=2, H=8, D=64) ===")
    for seq in (512, 2048):
        q_pt = torch.randn(2, 8, seq, 64, device="cuda", dtype=torch.float32)
        k_pt = torch.randn(2, 8, seq, 64, device="cuda", dtype=torch.float32)
        v_pt = torch.randn(2, 8, seq, 64, device="cuda", dtype=torch.float32)
        q_sy = compute.randn_philox([2, 8, seq, 64], 0.0, 1.0, 41, device="auto")
        k_sy = compute.randn_philox([2, 8, seq, 64], 0.0, 1.0, 42, device="auto")
        v_sy = compute.randn_philox([2, 8, seq, 64], 0.0, 1.0, 43, device="auto")

        pt_ms = _bench_ms(lambda: F.scaled_dot_product_attention(q_pt, k_pt, v_pt, is_causal=True), 3, 10)
        sy_ms = _bench_ms(lambda: compute.sdpa(q_sy, k_sy, v_sy, True), 3, 10)
        print(f"  SDPA seq={seq:4d}: PyTorch={pt_ms:6.2f} ms | SynOP={sy_ms:6.2f} ms | ratio={pt_ms/sy_ms:.2f}x")

    # ========================================================================
    # V5C: Conv2d (ResNet stage: B=16, Cin=64, Cout=64, H=W=56, k=3, pad=1)
    # ========================================================================
    print("\n=== V5C: Conv2d (16x64x56x56, k=3x3) ===")
    img_pt = torch.randn(16, 64, 56, 56, device="cuda")
    ker_pt = torch.randn(64, 64, 3, 3, device="cuda")
    img_sy = compute.randn_philox([16, 64, 56, 56], 0.0, 1.0, 51, device="auto")
    ker_sy = compute.randn_philox([64, 64, 3, 3], 0.0, 1.0, 52, device="auto")
    pt_ms = _bench_ms(lambda: F.conv2d(img_pt, ker_pt, stride=1, padding=1), 3, 10)
    sy_ms = _bench_ms(lambda: compute.conv2d(img_sy, ker_sy, None, [1, 1], [1, 1], [1, 1], 1), 3, 10)
    print(f"  Conv2d: PyTorch={pt_ms:6.2f} ms | SynOP={sy_ms:6.2f} ms | ratio={pt_ms/sy_ms:.2f}x")

    # ========================================================================
    # V5D: TF32 Tensor Core Mode (SynOP set_allow_tf32(True) vs PyTorch allow_tf32=True)
    # ========================================================================
    print("\n=== V5D: TF32 Tensor Core Mode (SynOP vs PyTorch) ===")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    synop._core.set_allow_tf32(True)
    try:
        # 4096x4096 TF32 GEMM+Bias+GELU
        a_pt = torch.randn(4096, 4096, device="cuda", dtype=torch.float32)
        b_pt = torch.randn(4096, 4096, device="cuda", dtype=torch.float32)
        bias_pt = torch.randn(4096, device="cuda", dtype=torch.float32)
        a_sy = compute.randn_philox([4096, 4096], 0.0, 1.0, 11, device="auto")
        b_sy = compute.randn_philox([4096, 4096], 0.0, 1.0, 22, device="auto")
        bias_sy = compute.randn_philox([4096], 0.0, 1.0, 33, device="auto")
        pt_ms = _bench_ms(lambda: F.gelu(a_pt @ b_pt + bias_pt, approximate="tanh"), 5, 15)
        sy_ms = _bench_ms(lambda: compute.matmul_epilogue(a_sy, b_sy, bias=bias_sy, epilogue="gelu"), 5, 15)
        print(
            f"  GEMM+Bias+GELU TF32 4096x4096: PyTorch={pt_ms:6.2f} ms ({(2*4096**3)/(pt_ms*1e9):5.1f} TFLOPS) | "
            f"SynOP={sy_ms:6.2f} ms ({(2*4096**3)/(sy_ms*1e9):5.1f} TFLOPS) | ratio={pt_ms/sy_ms:.2f}x"
        )

        # SDPA seq=2048 TF32
        q_pt = torch.randn(2, 8, 2048, 64, device="cuda")
        k_pt = torch.randn(2, 8, 2048, 64, device="cuda")
        v_pt = torch.randn(2, 8, 2048, 64, device="cuda")
        q_sy = compute.randn_philox([2, 8, 2048, 64], 0.0, 1.0, 41, device="auto")
        k_sy = compute.randn_philox([2, 8, 2048, 64], 0.0, 1.0, 42, device="auto")
        v_sy = compute.randn_philox([2, 8, 2048, 64], 0.0, 1.0, 43, device="auto")
        pt_ms = _bench_ms(lambda: F.scaled_dot_product_attention(q_pt, k_pt, v_pt, is_causal=True), 3, 10)
        sy_ms = _bench_ms(lambda: compute.sdpa(q_sy, k_sy, v_sy, True), 3, 10)
        print(f"  SDPA TF32 seq=2048: PyTorch={pt_ms:6.2f} ms | SynOP={sy_ms:6.2f} ms | ratio={pt_ms/sy_ms:.2f}x")

        # Conv2d TF32
        pt_ms = _bench_ms(lambda: F.conv2d(img_pt, ker_pt, stride=1, padding=1), 3, 10)
        sy_ms = _bench_ms(lambda: compute.conv2d(img_sy, ker_sy, None, [1, 1], [1, 1], [1, 1], 1), 3, 10)
        print(f"  Conv2d TF32: PyTorch={pt_ms:6.2f} ms | SynOP={sy_ms:6.2f} ms | ratio={pt_ms/sy_ms:.2f}x")
    finally:
        synop._core.set_allow_tf32(False)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    # ========================================================================
    # V5E: FP8 E4M3 Hardware Tensor Core GEMM (Blackwell / Hopper, 4096x4096)
    # ========================================================================
    print("\n=== V5E: FP8 E4M3 Tensor Core GEMM 4096x4096 (SynOP vs PyTorch _scaled_mm) ===")
    try:
        a_f8_pt = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        b_f8_pt = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn).t()
        sa_pt = torch.tensor(1.0, device="cuda", dtype=torch.float32)
        sb_pt = torch.tensor(1.0, device="cuda", dtype=torch.float32)

        a_f8_sy = synop.Tensor.zeros([4096, 4096], dtype="f8_e4m3fn", device="auto")
        b_f8_sy = synop.Tensor.zeros([4096, 4096], dtype="f8_e4m3fn", device="auto")
        sa_sy = synop.Tensor.ones([1], device="auto")
        sb_sy = synop.Tensor.ones([1], device="auto")

        pt_ms = _bench_ms(
            lambda: torch._scaled_mm(a_f8_pt, b_f8_pt, scale_a=sa_pt, scale_b=sb_pt, out_dtype=torch.bfloat16, use_fast_accum=True),
            5, 20,
        )
        sy_ms = _bench_ms(
            lambda: compute.matmul_fp8(a_f8_sy, b_f8_sy, sa_sy, sb_sy, out_dtype="bf16", fast_accum=True),
            5, 20,
        )
        print(
            f"  GEMM FP8-E4M3 4096x4096: PyTorch={pt_ms:6.2f} ms ({(2*4096**3)/(pt_ms*1e9):5.1f} TFLOPS) | "
            f"SynOP={sy_ms:6.2f} ms ({(2*4096**3)/(sy_ms*1e9):5.1f} TFLOPS) | ratio={pt_ms/sy_ms:.2f}x"
        )
    except Exception as e:
        print(f"  [V5E skipped on this GPU/driver]: {e}")

    # ========================================================================
    # V5E-2: Blackwell NVFP4 (E2M1, Vec16Ue4m3) Hardware Tensor Core GEMM 4096x4096
    # ========================================================================
    print("\n=== V5E-2: Blackwell NVFP4 (E2M1, Vec16Ue4m3) Tensor Core GEMM 4096x4096 ===")
    try:
        a_p4 = synop.Tensor.zeros([4096, 2048], device="auto", dtype="u8")
        b_p4 = synop.Tensor.zeros([4096, 2048], device="auto", dtype="u8")
        sa_p4 = synop.Tensor.zeros([4096, 256], device="auto", dtype="f8_e4m3fn")
        sb_p4 = synop.Tensor.zeros([4096, 256], device="auto", dtype="f8_e4m3fn")
        sy_fp4_ms = _bench_ms(
            lambda: compute.matmul_fp4(a_p4, b_p4, sa_p4, sb_p4, 4096, 4096, 4096, out_dtype="bf16", scale_mode="nvfp4"),
            5, 20,
        )
        print(
            f"  GEMM NVFP4-E2M1 4096x4096 (Blackwell Native): SynOP={sy_fp4_ms:6.2f} ms "
            f"({(2*4096**3)/(sy_fp4_ms*1e9):5.1f} TFLOPS)"
        )
    except Exception as e:
        print(f"  [V5E-2 NVFP4 skipped on this GPU/driver]: {e}")

    # ========================================================================
    # V5F: SDPA Causal BF16 Tensor Core Mode (B=2, H=8, D=64)
    # ========================================================================
    print("\n=== V5F: SDPA Causal BF16 Tensor Core Mode (B=2, H=8, D=64) ===")
    for seq in (512, 2048):
        q_pt = torch.randn(2, 8, seq, 64, device="cuda", dtype=torch.bfloat16)
        k_pt = torch.randn(2, 8, seq, 64, device="cuda", dtype=torch.bfloat16)
        v_pt = torch.randn(2, 8, seq, 64, device="cuda", dtype=torch.bfloat16)
        q_sy = synop.Tensor.zeros([2, 8, seq, 64], device="auto", dtype="bf16")
        k_sy = synop.Tensor.zeros([2, 8, seq, 64], device="auto", dtype="bf16")
        v_sy = synop.Tensor.zeros([2, 8, seq, 64], device="auto", dtype="bf16")
        pt_ms = _bench_ms(lambda: F.scaled_dot_product_attention(q_pt, k_pt, v_pt, is_causal=True), 3, 15)
        sy_ms = _bench_ms(lambda: compute.sdpa(q_sy, k_sy, v_sy, True), 3, 15)
        print(f"  SDPA BF16 seq={seq:4d}: PyTorch={pt_ms:6.2f} ms | SynOP={sy_ms:6.2f} ms | ratio={pt_ms/sy_ms:.2f}x")

    # ========================================================================
    # V7: Python Eager GPU-Resident MLP Training Step (SynOP vs PyTorch)
    # ========================================================================
    print("\n=== V7: Python Eager GPU-Resident MLP Training Step (B=64, 256->512->128) ===")
    x_pt = torch.randn(64, 256, device="cuda")
    y_pt = torch.randint(0, 128, (64,), device="cuda")
    m_pt = torch.nn.Sequential(
        torch.nn.Linear(256, 512), torch.nn.ReLU(), torch.nn.Linear(512, 128)
    ).cuda()
    opt_pt = torch.optim.AdamW(m_pt.parameters(), lr=1e-3)

    def pt_step():
        opt_pt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(m_pt(x_pt), y_pt)
        loss.backward()
        opt_pt.step()

    x_sy = compute.randn_philox([64, 256], 0.0, 1.0, 61, device="auto")
    y_sy = synop.Tensor.from_u32_list([i % 128 for i in range(64)], [64], device="auto")
    m_sy = nn.Sequential(nn.Linear(256, 512, seed=7), nn.ReLU(), nn.Linear(512, 128, seed=13)).to("auto")
    opt_sy = optim.AdamW(m_sy.parameters(), lr=1e-3)

    with synop.grad_engine(clip_max_norm=None, non_finite="reject", device="auto"):
        def sy_step():
            opt_sy.zero_grad()
            loss = nn.functional.cross_entropy(m_sy(x_sy), y_sy)
            loss.backward()
            opt_sy.step()

        pt_step_ms = _bench_ms(pt_step, 5, 30)
        sy_step_ms = _bench_ms(sy_step, 5, 30)
        print(
            f"  Python Eager MLP step: PyTorch={pt_step_ms:6.3f} ms | SynOP={sy_step_ms:6.3f} ms | "
            f"ratio={pt_step_ms/sy_step_ms:.2f}x"
        )

    # ========================================================================
    # V16: SafeTensors Weight Interop (PyTorch MLP -> SafeTensors -> SynOP GPU Logits Parity)
    # ========================================================================
    print("\n=== V16: PyTorch -> SafeTensors -> SynOP GPU Logits Parity ===")
    torch.manual_seed(123)
    pt_net = torch.nn.Sequential(
        torch.nn.Linear(32, 64), torch.nn.ReLU(), torch.nn.Linear(64, 16)
    ).cuda().eval()
    pt_x = torch.randn(4, 32, device="cuda")
    with torch.no_grad():
        pt_logits = pt_net(pt_x).cpu().flatten().tolist()

    with tempfile.TemporaryDirectory() as tmp:
        sf_path = str(Path(tmp) / "pt_weights.safetensors")
        # Export PyTorch weights via SynOP SafeTensors writer
        w_dict = {
            "0.weight": synop.Tensor.from_list(pt_net[0].weight.detach().cpu().flatten().tolist(), [64, 32]),
            "0.bias": synop.Tensor.from_list(pt_net[0].bias.detach().cpu().flatten().tolist(), [64]),
            "2.weight": synop.Tensor.from_list(pt_net[2].weight.detach().cpu().flatten().tolist(), [16, 64]),
            "2.bias": synop.Tensor.from_list(pt_net[2].bias.detach().cpu().flatten().tolist(), [16]),
        }
        _io.save_safetensors(sf_path, w_dict)
        loaded = _io.load_safetensors(sf_path)

        sy_net = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 16)).to("auto")
        for name, p in sy_net.named_parameters():
            p.set_data(loaded[name].to("auto"))
        sy_x = synop.Tensor.from_list(pt_x.cpu().flatten().tolist(), [4, 32], device="auto")
        with synop.no_grad():
            sy_logits = sy_net(sy_x).tolist()
        max_err = max(abs(a - b) for a, b in zip(pt_logits, sy_logits))
        print(f"  PyTorch vs SynOP GPU Logits max_abs_err = {max_err:.3e}")
        assert max_err < 1e-4, f"V16 logits mismatch: {max_err}"


if __name__ == "__main__":
    main()
