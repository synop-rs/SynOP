"""GPU resource stabilization, safety boundary, parity, and VRAM leak regression suite."""

import gc
import pytest
import synop
from synop import compute, nn, optim


def _has_cuda() -> bool:
    try:
        t = synop.Tensor.zeros([4], device="auto")
        return str(t.device).lower().startswith("cuda")
    except Exception:
        return False


def test_tensor_zeros_dtype_and_cast_cpu():
    z = synop.Tensor.zeros([4, 8], device="cpu", dtype="bf16")
    assert z.shape == [4, 8]
    assert str(z.dtype).lower() in ("bf16", "bfloat16")
    z32 = z.cast("f32")
    assert z32.shape == [4, 8]
    assert all(v == 0.0 for v in z32.tolist())


@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU required")
def test_winograd_conv2d_even_odd_and_bias_parity():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    prev_cudnn = torch.backends.cudnn.allow_tf32
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(42)
        for h, w, use_bias in [(56, 56, True), (15, 17, True), (19, 13, False)]:
            x_pt = torch.randn(3, 32, h, w, device="cuda")
            k_pt = torch.randn(32, 32, 3, 3, device="cuda")
            b_pt = torch.randn(32, device="cuda") if use_bias else None
            y_pt = F.conv2d(x_pt, k_pt, b_pt, stride=1, padding=1)

            x_sy = synop.Tensor.from_list(x_pt.cpu().flatten().tolist(), [3, 32, h, w], device="auto")
            k_sy = synop.Tensor.from_list(k_pt.cpu().flatten().tolist(), [32, 32, 3, 3], device="auto")
            b_sy = (
                synop.Tensor.from_list(b_pt.cpu().flatten().tolist(), [32], device="auto")
                if use_bias
                else None
            )
            y_sy = compute.conv2d(x_sy, k_sy, b_sy, [1, 1], [1, 1], [1, 1], 1)
            err = max(abs(a - b) for a, b in zip(y_pt.cpu().flatten().tolist(), y_sy.tolist()))
            assert err < 5e-4, f"Winograd parity failed for ({h}x{w}, bias={use_bias}): {err}"
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn
        torch.backends.cuda.matmul.allow_tf32 = prev_mm


@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU required")
def test_sdpa_fa2_bf16_and_safe_dtype_fallback():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    torch.manual_seed(7)
    # 1. FA2 Warp-MMA BF16 (D=64, D=128) + safe non-64/128 fallback (D=32, seq=48)
    for d, s, causal in [(64, 333, True), (128, 256, False), (32, 48, True)]:
        q_pt = torch.randn(2, 4, s, d, device="cuda", dtype=torch.bfloat16)
        k_pt = torch.randn(2, 4, s, d, device="cuda", dtype=torch.bfloat16)
        v_pt = torch.randn(2, 4, s, d, device="cuda", dtype=torch.bfloat16)
        o_pt = F.scaled_dot_product_attention(q_pt, k_pt, v_pt, is_causal=causal).float()

        q_sy = synop.Tensor.from_list(q_pt.float().cpu().flatten().tolist(), [2, 4, s, d], device="auto").cast("bf16")
        k_sy = synop.Tensor.from_list(k_pt.float().cpu().flatten().tolist(), [2, 4, s, d], device="auto").cast("bf16")
        v_sy = synop.Tensor.from_list(v_pt.float().cpu().flatten().tolist(), [2, 4, s, d], device="auto").cast("bf16")
        o_sy, _ = compute.sdpa(q_sy, k_sy, v_sy, causal)
        err = max(abs(a - b) for a, b in zip(o_pt.cpu().flatten().tolist(), o_sy.tolist()))
        assert err < 2e-2, f"BF16 SDPA parity failed (D={d}, seq={s}, causal={causal}): {err}"


@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU required")
def test_fp8_and_fp4_input_validation_guards():
    # Wrong dtype for FP8 (f32 instead of f8/u8)
    a_bad = synop.Tensor.zeros([32, 32], device="auto", dtype="f32")
    b_ok = synop.Tensor.zeros([32, 32], device="auto", dtype="f8_e4m3fn")
    with pytest.raises((ValueError, RuntimeError)):
        compute.matmul_fp8(a_bad, b_ok)

    # Non-16-aligned FP8 dimensions
    a_unaligned = synop.Tensor.zeros([17, 32], device="auto", dtype="f8_e4m3fn")
    with pytest.raises((ValueError, RuntimeError)):
        compute.matmul_fp8(a_unaligned, b_ok)

    # Undersized packed FP4 buffer must raise clean error instead of GPU illegal address
    a_small = synop.Tensor.zeros([16, 4], device="auto", dtype="u8")
    b_small = synop.Tensor.zeros([16, 4], device="auto", dtype="u8")
    sf_small = synop.Tensor.zeros([16, 1], device="auto", dtype="f8_e4m3fn")
    with pytest.raises((ValueError, RuntimeError)):
        compute.matmul_fp4(a_small, b_small, sf_small, sf_small, 128, 128, 128)


@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU required")
def test_vram_stability_zero_leak_150_iters():
    torch = pytest.importorskip("torch")

    x_conv = compute.randn_philox([4, 32, 56, 56], 0.0, 1.0, 1, device="auto")
    w_conv = compute.randn_philox([32, 32, 3, 3], 0.0, 1.0, 2, device="auto")
    q_bf16 = synop.Tensor.zeros([2, 4, 512, 64], device="auto", dtype="bf16")
    k_bf16 = synop.Tensor.zeros([2, 4, 512, 64], device="auto", dtype="bf16")
    v_bf16 = synop.Tensor.zeros([2, 4, 512, 64], device="auto", dtype="bf16")
    a_gemm = compute.randn_philox([512, 512], 0.0, 1.0, 3, device="auto")
    b_gemm = compute.randn_philox([512, 512], 0.0, 1.0, 4, device="auto")

    m = nn.Sequential(nn.Linear(64, 128, seed=1), nn.ReLU(), nn.Linear(128, 32, seed=2)).to("auto")
    opt = optim.AdamW(m.parameters(), lr=1e-3)
    x_mlp = compute.randn_philox([32, 64], 0.0, 1.0, 5, device="auto")
    y_mlp = synop.Tensor.from_u32_list([i % 32 for i in range(32)], [32], device="auto")

    def one_cycle():
        _ = compute.conv2d(x_conv, w_conv, None, [1, 1], [1, 1], [1, 1], 1)
        _ = compute.sdpa(q_bf16, k_bf16, v_bf16, True)
        _ = compute.matmul_epilogue(a_gemm, b_gemm, epilogue="gelu")
        with synop.analysis_engine(clip_max_norm=None, non_finite="reject", device="auto"):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(m(x_mlp), y_mlp)
            loss.backward()
            opt.step()

    # Warmup caching allocator + NVRTC caches
    for _ in range(5):
        one_cycle()
    gc.collect()
    torch.cuda.synchronize()
    free_before, _ = torch.cuda.mem_get_info()

    for _ in range(150):
        one_cycle()
    gc.collect()
    torch.cuda.synchronize()
    free_after, _ = torch.cuda.mem_get_info()

    leaked_mb = (free_before - free_after) / (1024 * 1024)
    assert leaked_mb < 8.0, f"Detected GPU VRAM drift over 150 cycles: {leaked_mb:.2f} MiB"


@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU required")
def test_dlpack_zero_copy_gpu_interop_and_tensor_ops():
    torch = pytest.importorskip("torch")

    # 1. PyTorch CUDA -> SynOP (zero-copy via DLPack)
    pt_a = torch.randn(32, 64, device="cuda", dtype=torch.float32)
    pt_b = torch.randn(32, 64, device="cuda", dtype=torch.float32)
    sy_a = synop.from_dlpack(pt_a)
    sy_b = synop.from_dlpack(pt_b)
    assert str(sy_a.device).lower().startswith("cuda")
    assert sy_a.shape == [32, 64]

    # GPU Tensor operators (sub, mul, transpose, matmul, mean, item)
    sy_diff = (sy_a - sy_b) * sy_a
    pt_diff = (pt_a - pt_b) * pt_a
    # 2. SynOP CUDA -> PyTorch CUDA (zero-copy via __dlpack__)
    pt_roundtrip = torch.from_dlpack(sy_diff)
    assert pt_roundtrip.is_cuda
    assert torch.allclose(pt_roundtrip, pt_diff, atol=1e-5)

    # Transpose + matmul + mean + item on GPU
    sy_mm = sy_a @ sy_b.transpose(0, 1)
    pt_mm = pt_a @ pt_b.transpose(0, 1)
    assert torch.allclose(torch.from_dlpack(sy_mm), pt_mm, atol=1e-4)
    assert abs(sy_mm.mean().item() - pt_mm.mean().item()) < 1e-4


@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU required")
def test_autocast_bf16_context_manager():
    a = compute.randn_philox([64, 64], 0.0, 1.0, 10, device="auto")
    b = compute.randn_philox([64, 64], 0.0, 1.0, 20, device="auto")
    q = compute.randn_philox([1, 4, 256, 64], 0.0, 1.0, 30, device="auto")
    k = compute.randn_philox([1, 4, 256, 64], 0.0, 1.0, 40, device="auto")
    v = compute.randn_philox([1, 4, 256, 64], 0.0, 1.0, 50, device="auto")

    assert not synop.amp.is_autocast_enabled()
    with synop.autocast("bf16"):
        assert synop.amp.is_autocast_enabled()
        assert synop.amp.get_autocast_dtype() == "bf16"
        out_mm = compute.matmul_epilogue(a, b, epilogue="gelu")
        assert str(out_mm.dtype).lower() in ("bf16", "bfloat16")
        out_sdpa, _ = compute.sdpa(q, k, v, True)
        assert str(out_sdpa.dtype).lower() in ("bf16", "bfloat16")
        # Nested disable restores FP32
        with synop.autocast(enabled=False):
            assert not synop.amp.is_autocast_enabled()
            out_f32 = compute.matmul_epilogue(a, b, epilogue="gelu")
            assert str(out_f32.dtype).lower() in ("f32", "float32")
    assert not synop.amp.is_autocast_enabled()



@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU required")
def test_conv2d_bwd_gpu_blas_parity():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    prev_cudnn = torch.backends.cudnn.allow_tf32
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(99)
        x_pt = torch.randn(4, 16, 16, 16, device="cuda", requires_grad=True)
        w_pt = torch.randn(24, 16, 3, 3, device="cuda", requires_grad=True)
        b_pt = torch.randn(24, device="cuda", requires_grad=True)
        dy_pt = torch.randn(4, 24, 16, 16, device="cuda")
        y_pt = F.conv2d(x_pt, w_pt, b_pt, stride=1, padding=1)
        y_pt.backward(dy_pt)

        x_sy = synop.from_dlpack(x_pt.detach())
        w_sy = synop.from_dlpack(w_pt.detach())
        dy_sy = synop.from_dlpack(dy_pt)
        dx_sy, dw_sy, db_sy = compute.conv2d_bwd(
            dy_sy, x_sy, w_sy, has_bias=True, stride=[1, 1], padding=[1, 1], dilation=[1, 1], groups=1
        )

        assert torch.allclose(torch.from_dlpack(dx_sy), x_pt.grad, atol=1e-3, rtol=1e-3)
        assert torch.allclose(torch.from_dlpack(dw_sy), w_pt.grad, atol=1e-3, rtol=1e-3)
        assert torch.allclose(torch.from_dlpack(db_sy), b_pt.grad, atol=1e-3, rtol=1e-3)
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn
        torch.backends.cuda.matmul.allow_tf32 = prev_mm


@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU required")
def test_compile_decorator_and_transformer_encoder_layer():
    torch = pytest.importorskip("torch")

    block = nn.TransformerEncoderLayer(d_model=256, nhead=4, dim_feedforward=512, is_causal=True).to("auto")
    compiled = synop.compile(block, dtype="bf16", allow_tf32=True)
    assert len(list(compiled.parameters())) > 0

    x_pt = torch.randn(2, 128, 256, device="cuda", dtype=torch.float32)
    x_sy = synop.from_dlpack(x_pt)

    y1 = compiled(x_sy)
    y2 = compiled(x_sy)
    assert y1.shape == [2, 128, 256]
    assert compiled.cache_misses == 1
    assert compiled.cache_hits == 1
    y_pt = torch.from_dlpack(y2)
    assert torch.isfinite(y_pt).all()


@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU required")
def test_tensor_getitem_div_neg_and_prefetch_dataloader():
    torch = pytest.importorskip("torch")

    pt = torch.randn(4, 6, 8, device="cuda", dtype=torch.float32)
    sy = synop.from_dlpack(pt)
    assert torch.allclose(torch.from_dlpack(sy[1, 2:5, 1:7]), pt[1, 2:5, 1:7], atol=1e-6)
    assert torch.allclose(torch.from_dlpack(-sy), -pt, atol=1e-6)
    denom = synop.Tensor.ones([4, 6, 8], device="auto") + synop.Tensor.ones([4, 6, 8], device="auto")
    assert torch.allclose(torch.from_dlpack(sy / denom), pt / 2.0, atol=1e-6)

    # AsyncPrefetchDataLoader stages CPU batches to GPU asynchronously
    cpu_batches = [
        (synop.Tensor.ones([8, 16], device="cpu"), synop.Tensor.zeros([8], device="cpu"))
        for _ in range(4)
    ]
    loader = synop.AsyncPrefetchDataLoader(cpu_batches, device="auto", prefetch_factor=2)
    out_batches = list(loader)
    assert len(out_batches) == 4
    assert str(out_batches[0][0].device).lower().startswith("cuda")


@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU required")
def test_sdpa_bwd_gpu_blas_parity():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    prev_mm = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(17)
        q_pt = torch.randn(2, 4, 128, 64, device="cuda", requires_grad=True)
        k_pt = torch.randn(2, 4, 128, 64, device="cuda", requires_grad=True)
        v_pt = torch.randn(2, 4, 128, 64, device="cuda", requires_grad=True)
        do_pt = torch.randn(2, 4, 128, 64, device="cuda")
        o_pt = F.scaled_dot_product_attention(q_pt, k_pt, v_pt, is_causal=True)
        o_pt.backward(do_pt)

        q_sy = synop.from_dlpack(q_pt.detach())
        k_sy = synop.from_dlpack(k_pt.detach())
        v_sy = synop.from_dlpack(v_pt.detach())
        do_sy = synop.from_dlpack(do_pt)
        o_sy, lse_sy = compute.sdpa(q_sy, k_sy, v_sy, True)
        dq_sy, dk_sy, dv_sy = compute.sdpa_bwd(do_sy, q_sy, k_sy, v_sy, o_sy, lse_sy, True)

        assert torch.allclose(torch.from_dlpack(dq_sy), q_pt.grad, atol=1e-3, rtol=1e-3)
        assert torch.allclose(torch.from_dlpack(dk_sy), k_pt.grad, atol=1e-3, rtol=1e-3)
        assert torch.allclose(torch.from_dlpack(dv_sy), v_pt.grad, atol=1e-3, rtol=1e-3)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
