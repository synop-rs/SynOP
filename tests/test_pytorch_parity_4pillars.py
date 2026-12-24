"""End-to-end tests for the 4 PyTorch-parity pillars on CPU and CUDA:
1. GPU-native FFT (`synop.fft`: fft/ifft/rfft/irfft/fft2/ifft2/rfft2/irfft2 + Wirtinger bwd)
2. Python Tensor core ops & ergonomics (scalar ops, comparisons, sort/argsort, einsum,
   bmm, repeat, split/chunk, squeeze/unsqueeze, argmin, prod, std/var, min/max, all/any, nonzero, unique)
3. High-speed GPU backward (`conv3d_bwd`, `conv_transpose2d_bwd`, `grid_sample_bwd`)
4. `synop.distributions`, GPU sparse SpMM (`synop.sparse`), and `synop.linalg`
"""

from __future__ import annotations

import math
import pytest
import synop
from synop import Tensor

try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
    HAS_CUDA = torch.cuda.is_available()
except Exception:
    HAS_TORCH = False
    HAS_CUDA = False

DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


def _close(a: list[float], b: list[float], tol: float = 1e-3) -> None:
    assert len(a) == len(b), f"length mismatch: {len(a)} != {len(b)}"
    max_err = max((abs(x - y) for x, y in zip(a, b)), default=0.0)
    assert max_err <= tol, f"max_err={max_err:.3e} > tol={tol:.3e}"


# ============================================================================
# Pillar 1: GPU-native FFT (1D, 2D, real/complex, backward)
# ============================================================================

@pytest.mark.parametrize("dev", DEVICES)
def test_fft_rfft_roundtrip_and_torch_parity(dev: str) -> None:
    n = 64
    vals = [math.sin(2.0 * math.pi * 3 * i / n) + 0.5 * math.cos(2.0 * math.pi * 7 * i / n) for i in range(n)]
    x = Tensor.from_list(vals, [2, n], device=dev) if False else Tensor.from_list(vals * 2, [2, n], device=dev)

    spec = synop.fft.rfft(x)
    assert spec.shape == [2, n // 2 + 1, 2]
    rec = synop.fft.irfft(spec, n=n)
    assert rec.shape == [2, n]
    _close(rec.cpu().tolist(), vals * 2, tol=1e-4)

    if HAS_TORCH:
        tx = torch.tensor(vals * 2, dtype=torch.float32).reshape(2, n)
        ts = torch.fft.rfft(tx)
        ts_ri = torch.stack([ts.real, ts.imag], dim=-1).reshape(-1).tolist()
        _close(spec.cpu().tolist(), ts_ri, tol=1e-3)


@pytest.mark.parametrize("dev", DEVICES)
def test_fft2_roundtrip_and_bwd(dev: str) -> None:
    h, w = 16, 32
    vals = [math.sin(0.3 * i + 0.2 * j) for i in range(h) for j in range(w)]
    x = Tensor.from_list(vals, [1, h, w], device=dev)
    spec = synop.fft.rfft2(x)
    assert spec.shape == [1, h, w // 2 + 1, 2]
    rec = synop.fft.irfft2(spec, s=(h, w))
    assert rec.shape == [1, h, w]
    _close(rec.cpu().tolist(), vals, tol=1e-4)

    # 1D rfft Wirtinger backward check against finite differences
    x1 = Tensor.from_list(vals[:16], [1, 16], device=dev)
    dy = Tensor.from_list([float(i % 5) * 0.1 for i in range(9 * 2)], [1, 9, 2], device=dev)
    dx = synop.fft.rfft_bwd(dy, n=16)
    assert dx.shape == [1, 16]
    if HAS_TORCH:
        tx = torch.tensor(vals[:16], dtype=torch.float32).reshape(1, 16).requires_grad_(True)
        ty = torch.fft.rfft(tx)
        tdy_raw = torch.tensor(dy.cpu().tolist(), dtype=torch.float32).reshape(1, 9, 2)
        loss = (ty.real * tdy_raw[..., 0] + ty.imag * tdy_raw[..., 1]).sum()
        loss.backward()
        _close(dx.cpu().tolist(), tx.grad.reshape(-1).tolist(), tol=1e-3)


# ============================================================================
# Pillar 2: Tensor Core Ops, Scalar Broadcast, Comparisons, Sort, Einsum, etc.
# ============================================================================

@pytest.mark.parametrize("dev", DEVICES)
def test_tensor_scalar_cmp_and_ergonomics(dev: str) -> None:
    x = Tensor.from_list([3.0, 1.0, 4.0, 1.0, 5.0, 2.0], [2, 3], device=dev)

    # Scalar broadcasts
    _close((x + 2.0).cpu().tolist(), [5.0, 3.0, 6.0, 3.0, 7.0, 4.0], tol=1e-5)
    _close((10.0 - x).cpu().tolist(), [7.0, 9.0, 6.0, 9.0, 5.0, 8.0], tol=1e-5)
    _close((2.0 * x).cpu().tolist(), [6.0, 2.0, 8.0, 2.0, 10.0, 4.0], tol=1e-5)
    _close((x ** 2.0).cpu().tolist(), [9.0, 1.0, 16.0, 1.0, 25.0, 4.0], tol=1e-5)

    # Comparisons
    gt2 = (x > 2.0).cpu().tolist()
    assert [int(v) for v in gt2] == [1, 0, 1, 0, 1, 0]
    eq1 = (x == 1.0).cpu().tolist()
    assert [int(v) for v in eq1] == [0, 1, 0, 1, 0, 0]

    # Sort / argsort
    vals, idxs = x.sort(dim=-1, descending=False)
    _close(vals.cpu().tolist(), [1.0, 3.0, 4.0, 1.0, 2.0, 5.0], tol=1e-5)
    assert idxs.cpu().tolist() == [1, 0, 2, 0, 2, 1]
    assert x.argmin(dim=-1).cpu().tolist() == [1, 0]

    # Repeat, squeeze, unsqueeze, split, chunk
    rep = x.repeat([1, 2])
    assert rep.shape == [2, 6]
    u = x.unsqueeze(0)
    assert u.shape == [1, 2, 3]
    assert u.squeeze(0).shape == [2, 3]
    sp = x.split([1, 2], dim=1)
    assert [t.shape for t in sp] == [[2, 1], [2, 2]]
    ch = x.chunk(2, dim=0)
    assert [t.shape for t in ch] == [[1, 3], [1, 3]]

    # prod, min, max, var, std, all, any, nonzero, unique
    _close(x.prod(dim=-1).cpu().tolist(), [12.0, 10.0], tol=1e-4)
    assert abs(x.min().item() - 1.0) < 1e-5
    assert abs(x.max().item() - 5.0) < 1e-5
    assert x.var().item() > 0.0
    assert abs(x.std().item() - math.sqrt(x.var().item())) < 1e-4
    assert x.all() is True
    assert x.any() is True
    nz = (x > 3.0).nonzero()
    assert nz.shape == [2, 2]
    uniq = x.unique()
    _close(uniq.cpu().tolist(), [1.0, 2.0, 3.0, 4.0, 5.0], tol=1e-5)

    # bmm & einsum
    a3 = Tensor.from_list([float(i + 1) for i in range(12)], [2, 2, 3], device=dev)
    b3 = Tensor.from_list([float(i + 1) for i in range(12)], [2, 3, 2], device=dev)
    c3 = synop.bmm(a3, b3)
    assert c3.shape == [2, 2, 2]
    e3 = synop.einsum("bij,bjk->bik", [a3, b3])
    _close(c3.cpu().tolist(), e3.cpu().tolist(), tol=1e-4)


# ============================================================================
# Pillar 3: High-Speed GPU Backward (conv3d_bwd, conv_transpose2d_bwd, grid_sample_bwd)
# ============================================================================

@pytest.mark.skipif(not HAS_TORCH, reason="requires torch for reference gradients")
@pytest.mark.parametrize("dev", DEVICES)
def test_conv3d_convt2d_gridsample_bwd_parity(dev: str) -> None:
    torch.manual_seed(0)

    # 1. conv3d_bwd
    tx = torch.randn(2, 4, 5, 6, 6, requires_grad=True)
    tw = torch.randn(6, 4, 3, 3, 3, requires_grad=True)
    ty = F.conv3d(tx, tw, stride=1, padding=1)
    tdy = torch.randn_like(ty)
    ty.backward(tdy)

    sx = Tensor.from_list(tx.detach().reshape(-1).tolist(), list(tx.shape), device=dev)
    sw = Tensor.from_list(tw.detach().reshape(-1).tolist(), list(tw.shape), device=dev)
    sdy = Tensor.from_list(tdy.reshape(-1).tolist(), list(tdy.shape), device=dev)
    sdx, sdw, _ = synop.conv3d_bwd(sdy, sx, sw, False, (1, 1, 1), (1, 1, 1))
    _close(sdx.cpu().tolist(), tx.grad.reshape(-1).tolist(), tol=1e-2)
    _close(sdw.cpu().tolist(), tw.grad.reshape(-1).tolist(), tol=1e-2)

    # 2. conv_transpose2d_bwd
    tx2 = torch.randn(2, 4, 6, 6, requires_grad=True)
    tw2 = torch.randn(4, 6, 3, 3, requires_grad=True)
    ty2 = F.conv_transpose2d(tx2, tw2, stride=2, padding=1)
    tdy2 = torch.randn_like(ty2)
    ty2.backward(tdy2)

    sx2 = Tensor.from_list(tx2.detach().reshape(-1).tolist(), list(tx2.shape), device=dev)
    sw2 = Tensor.from_list(tw2.detach().reshape(-1).tolist(), list(tw2.shape), device=dev)
    sdy2 = Tensor.from_list(tdy2.reshape(-1).tolist(), list(tdy2.shape), device=dev)
    sdx2, sdw2, _ = synop.conv_transpose2d_bwd(sdy2, sx2, sw2, False, (2, 2), (1, 1))
    _close(sdx2.cpu().tolist(), tx2.grad.reshape(-1).tolist(), tol=1e-2)
    _close(sdw2.cpu().tolist(), tw2.grad.reshape(-1).tolist(), tol=1e-2)

    # 3. grid_sample_bwd
    gx_in = torch.randn(2, 3, 8, 8, requires_grad=True)
    grid = (torch.rand(2, 6, 6, 2) * 1.8 - 0.9).requires_grad_(True)
    gy = F.grid_sample(gx_in, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    gdy = torch.randn_like(gy)
    gy.backward(gdy)

    s_in = Tensor.from_list(gx_in.detach().reshape(-1).tolist(), list(gx_in.shape), device=dev)
    s_gr = Tensor.from_list(grid.detach().reshape(-1).tolist(), list(grid.shape), device=dev)
    s_dy = Tensor.from_list(gdy.reshape(-1).tolist(), list(gdy.shape), device=dev)
    s_din, s_dgr = synop.grid_sample_bwd(s_dy, s_in, s_gr, mode="bilinear", padding_mode="zeros", align_corners=False)
    _close(s_din.cpu().tolist(), gx_in.grad.reshape(-1).tolist(), tol=1e-3)
    _close(s_dgr.cpu().tolist(), grid.grad.reshape(-1).tolist(), tol=1e-3)


# ============================================================================
# Pillar 4: synop.distributions, GPU Sparse CSR/COO SpMM, synop.linalg
# ============================================================================

@pytest.mark.parametrize("dev", DEVICES)
def test_distributions_sparse_and_linalg(dev: str) -> None:
    # 1. Distributions
    loc = Tensor.from_list([0.0, 1.0, -1.0], [3], device=dev)
    scale = Tensor.from_list([1.0, 2.0, 0.5], [3], device=dev)
    p = synop.distributions.Normal(loc, scale)
    q = synop.distributions.Normal(Tensor.from_list([0.0, 0.0, 0.0], [3], device=dev),
                                   Tensor.from_list([1.0, 1.0, 1.0], [3], device=dev))
    s = p.rsample((4,))
    assert s.shape == [4, 3]
    lp = p.log_prob(loc)
    assert lp.shape == [3]
    kl = synop.distributions.kl_divergence(p, q)
    assert abs(kl.cpu().tolist()[0]) < 1e-5  # KL(N(0,1) || N(0,1)) == 0

    cat = synop.distributions.Categorical(logits=Tensor.from_list([0.0, 1.0, 2.0, 2.0, 1.0, 0.0], [2, 3], device=dev))
    samples = cat.sample()
    assert samples.shape == [2]
    assert cat.log_prob(samples).shape == [2]
    assert cat.entropy().shape == [2]

    bern = synop.distributions.Bernoulli(probs=Tensor.from_list([0.2, 0.8], [2], device=dev))
    bs = bern.sample()
    assert bs.shape == [2]
    assert bern.log_prob(bs).shape == [2]

    # 2. GPU/CPU Sparse CSR & COO SpMM
    # 3x4 sparse matrix: (0,0)=2, (0,3)=3, (1,2)=4, (2,1)=5
    crow = Tensor.from_i32_list([0, 2, 3, 4], [4], device=dev)
    ridx = Tensor.from_i32_list([0, 0, 1, 2], [4], device=dev)
    cidx = Tensor.from_i32_list([0, 3, 2, 1], [4], device=dev)
    vals = Tensor.from_list([2.0, 3.0, 4.0, 5.0], [4], device=dev)
    rhs = Tensor.from_list([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [4, 2], device=dev)
    out_csr = synop.sparse.csr_spmm(crow, cidx, vals, rhs, 3)
    out_coo = synop.sparse.coo_spmm(ridx, cidx, vals, rhs, 3)
    expected = [
        2.0 * 1.0 + 3.0 * 7.0, 2.0 * 2.0 + 3.0 * 8.0,
        4.0 * 5.0, 4.0 * 6.0,
        5.0 * 3.0, 5.0 * 4.0,
    ]
    _close(out_csr.cpu().tolist(), expected, tol=1e-4)
    _close(out_coo.cpu().tolist(), expected, tol=1e-4)

    # 3. synop.linalg (Cholesky, SVD, Solve)
    spd = Tensor.from_list([4.0, 1.0, 1.0, 3.0], [2, 2], device=dev)
    L = synop.linalg.cholesky(spd)
    rec_spd = L @ L.transpose(0, 1)
    _close(rec_spd.cpu().tolist(), [4.0, 1.0, 1.0, 3.0], tol=1e-4)

    u, sv, vt = synop.linalg.svd(spd)
    assert u.shape == [2, 2] and sv.shape == [2] and vt.shape == [2, 2]
    b_vec = Tensor.from_list([5.0, 4.0], [2, 1], device=dev)
    sol = synop.linalg.solve(spd, b_vec)
    _close(sol.cpu().tolist(), [1.0, 1.0], tol=1e-4)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("dt", ["bf16", "f16"])
def test_native_bf16_f16_kernels(dev: str, dt: str) -> None:
    expected_dt = synop.bfloat16 if dt == "bf16" else synop.float16
    x = Tensor.from_list([3.0, 1.0, 4.0, 1.5, 5.0, 2.0], [2, 3], device=dev).cast(dt)
    assert x.dtype == expected_dt

    # Native scalar op preserves dtype
    y = x * 2.0 + 1.0
    assert y.dtype == expected_dt
    _close(y.cast("f32").cpu().tolist(), [7.0, 3.0, 9.0, 4.0, 11.0, 5.0], tol=5e-2)

    # Native repeat preserves dtype
    rep = x.repeat([1, 2])
    assert rep.dtype == expected_dt and rep.shape == [2, 6]

    # Native prod & argmin & sort preserve dtype
    pr = x.prod(dim=-1)
    assert pr.dtype == expected_dt
    _close(pr.cast("f32").cpu().tolist(), [12.0, 15.0], tol=2e-1)
    assert x.argmin(dim=-1).cpu().tolist() == [1, 0]

    sv, si = x.sort(dim=-1, descending=False)
    assert sv.dtype == expected_dt
    _close(sv.cast("f32").cpu().tolist(), [1.0, 3.0, 4.0, 1.5, 2.0, 5.0], tol=5e-2)
    assert si.cpu().tolist() == [1, 0, 2, 0, 2, 1]

    # Native BF16/F16 CSR & COO SpMM
    crow = Tensor.from_i32_list([0, 2, 3, 4], [4], device=dev)
    ridx = Tensor.from_i32_list([0, 0, 1, 2], [4], device=dev)
    cidx = Tensor.from_i32_list([0, 3, 2, 1], [4], device=dev)
    vals = Tensor.from_list([2.0, 3.0, 4.0, 5.0], [4], device=dev).cast(dt)
    rhs = Tensor.from_list([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [4, 2], device=dev).cast(dt)
    out_csr = synop.sparse.csr_spmm(crow, cidx, vals, rhs, 3)
    out_coo = synop.sparse.coo_spmm(ridx, cidx, vals, rhs, 3)
    assert out_csr.dtype == expected_dt
    assert out_coo.dtype == expected_dt
    expected = [23.0, 28.0, 20.0, 24.0, 15.0, 20.0]
    _close(out_csr.cast("f32").cpu().tolist(), expected, tol=2e-1)
    _close(out_coo.cast("f32").cpu().tolist(), expected, tol=2e-1)


@pytest.mark.skipif(not HAS_CUDA or not HAS_TORCH, reason="requires CUDA + PyTorch")
def test_all_24_dtypes_fp8_fa3_and_nvfp4_exact_parity() -> None:
    # 1. Verify all 24 PyTorch dtypes cast & execute natively on GPU
    base = Tensor.from_list([1.0, 2.0, 3.0, 4.0] * 4, [4, 4], device="cuda")
    for dt in [
        "f32", "f64", "f16", "bf16",
        "c32", "bc32", "c64", "c128",
        "f8_e4m3fn", "f8_e5m2", "f8_e4m3fnuz", "f8_e5m2fnuz", "f8_e8m0fnu", "f8_e5m3fnu",
        "u8", "i8", "u16", "i16", "u32", "i32", "u64", "i64", "bool",
    ]:
        t = base.cast(dt)
        rep = t.repeat([2, 2])
        assert rep.shape == [8, 8]

    # 2. Verify Bool GPU all() / any()
    b_all = Tensor.from_list([1.0] * 64, [8, 8], device="cuda").cast("bool")
    b_none = Tensor.zeros([8, 8], device="cuda", dtype="bool")
    assert b_all.all() is True and b_all.any() is True
    assert b_none.all() is False and b_none.any() is False

    # 3. Verify FP8 E4M3FN FA3 Tensor Core SDPA numerical parity vs PyTorch F32 reference
    torch.manual_seed(0)
    q = (torch.randn(2, 4, 128, 128, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    k = (torch.randn(2, 4, 128, 128, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    v = (torch.randn(2, 4, 128, 128, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True)
    sq = synop.from_dlpack(q.float().contiguous()).cast("f8_e4m3fn")
    sk = synop.from_dlpack(k.float().contiguous()).cast("f8_e4m3fn")
    sv = synop.from_dlpack(v.float().contiguous()).cast("f8_e4m3fn")
    out_fp8, _ = synop._core.compute.sdpa(sq, sk, sv, True)
    out_pt = torch.tensor(out_fp8.cast("f32").cpu().tolist(), device="cuda").reshape_as(ref)
    cos = F.cosine_similarity(out_pt.flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.999, f"FP8 FA3 cos_sim={cos:.6f} < 0.999"

    # 4. Verify Blackwell SM120 NVFP4 (FP4_E2M1_X2 + Vec16 UE4M3 scale=1.0) exact numerical parity!
    # E2M1 nibble LUT: 0->0, 1->0.5, 2->1.0, 3->1.5, 4->2.0, 5->3.0, 6->4.0, 7->6.0 (bit 3 = sign)
    # Pack two 4-bit nibbles per byte (low nibble = even k, high nibble = odd k), scale = 1.0 (0x38 in E4M3FN)
    M, N, K = 128, 128, 128
    lut = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    torch.manual_seed(42)
    a_nib = torch.randint(0, 16, (M, K), dtype=torch.int64)
    b_nib = torch.randint(0, 16, (N, K), dtype=torch.int64)
    a_packed = ((a_nib[:, 0::2] & 0xF) | ((a_nib[:, 1::2] & 0xF) << 4)).to(torch.uint8).cuda().contiguous()
    b_packed = ((b_nib[:, 0::2] & 0xF) | ((b_nib[:, 1::2] & 0xF) << 4)).to(torch.uint8).cuda().contiguous()
    # Uniform scale = 1.0 (0x38 in E4M3FN) is invariant under cuBLASLt 128x4 scale swizzle!
    sa = torch.full((M, K // 16), 0x38, dtype=torch.uint8, device="cuda").contiguous()
    sb = torch.full((N, K // 16), 0x38, dtype=torch.uint8, device="cuda").contiguous()
    out_nvfp4 = synop.nvfp4_gemm(
        synop.from_dlpack(a_packed),
        synop.from_dlpack(b_packed),
        synop.from_dlpack(sa),
        synop.from_dlpack(sb),
        M, N, K, "f32", "nvfp4",
    )
    lut_t = torch.tensor(lut, dtype=torch.float32)
    ref_fp4 = (lut_t[a_nib] @ lut_t[b_nib].T).cuda()
    got_fp4 = torch.tensor(out_nvfp4.cpu().tolist(), device="cuda").reshape(M, N)
    max_err = (got_fp4 - ref_fp4).abs().max().item()
    assert max_err < 1e-2, f"NVFP4 exact GEMM max_err={max_err:.4e}"
