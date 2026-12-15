"""Wave 1 Rust->Python Parity E2E tests (Foundation + Layer 1 + Layer 2 expanded ops)."""

from __future__ import annotations

import math

import synop
from synop import compute, dist, dtype, graph, io, tensor


def test_foundation_dtype_bitpacked_quant_surrogate_and_delayed_amax() -> None:
    # 1-bit BitPackedSliceCodec round-trip
    bits = [1.0, 0.0, 1.0, 1.0, 0.0] * 15  # 75 bits -> 2 x u64 words
    words, active = dtype.pack_bitpacked1(bits, threshold=0.5)
    assert len(words) == 2 and active == 45
    assert dtype.unpack_bitpacked1(words, len(bits)) == bits

    # QuantBlockRegistry direct encode/decode across GGUF Q8_0 and MXFP8
    src = [math.sin(i * 0.2) for i in range(64)]
    q8 = dtype.QuantScheme.from_name("gguf_q8_0")
    q_bytes, q_scales = dtype.quantize_block_f32(q8, src)
    recon = dtype.dequantize_block_f32(q8, q_bytes, q_scales, len(src))
    assert max(abs(a - b) for a, b in zip(src, recon)) < 0.03

    # Zero-libm surrogate gradient & FP8/NVFP4 delayed amax scaling
    assert dtype.surrogate_grad("fast_sigmoid", 0.0) == 1.0
    assert dtype.surrogate_grad("ste", 0.5) == 1.0
    amax = dtype.reduce_amax_history([1.0, 4.0, 2.0], algo="max")
    assert amax == 4.0
    scale = dtype.compute_fp8_scale(amax, dtype.f8_e4m3fn, margin_exp2=0)
    assert math.isclose(scale, 448.0 / 4.0, rel_tol=1e-4)
    sg, sb_bits = dtype.compute_nvfp4_two_level_scales(10.0, 2.0)
    assert sg > 0.0 and sb_bits > 0


def test_layer1_compute_expanded_ops_and_tensor_methods() -> None:
    # Tensor quantize/dequantize + quant_matmul + reshape/slice
    w = synop.Tensor.from_list([math.cos(i * 0.1) for i in range(4 * 32)], [4, 32])
    x = synop.Tensor.from_list([math.sin(i * 0.1) for i in range(2 * 32)], [2, 32])
    wq = w.quantize(dtype.QuantScheme.from_name("gguf_q8_0"))
    y_q = compute.quant_matmul(x, wq)
    y_fp = x.matmul(w, transpose_b=True)
    assert y_q.shape == [2, 4]
    assert max(abs(a - b) for a, b in zip(y_q.tolist(), y_fp.tolist())) < 0.08
    assert x.slice(0, 0, 1).shape == [1, 32]
    assert x.reshape([64]).shape == [64]

    # SDPA + RoPE
    q = synop.Tensor.ones([1, 2, 4, 8])
    k = synop.Tensor.ones([1, 2, 4, 8])
    v = synop.Tensor.ones([1, 2, 4, 8])
    o, lse = compute.sdpa(q, k, v, is_causal=True)
    assert o.shape == [1, 2, 4, 8] and lse.shape == [1, 2, 4]
    q_rot = compute.rope(q, theta=10000.0, pos_offset=0)
    assert q_rot.shape == [1, 2, 4, 8]

    # Conv2d + MaxPool2d + AdaptiveAvgPool2d + GroupNorm
    img = synop.Tensor.ones([1, 4, 6, 6])
    kern = synop.Tensor.ones([4, 4, 3, 3])
    c2 = compute.conv2d(img, kern, stride=[1, 1], padding=[1, 1])
    assert c2.shape == [1, 4, 6, 6]
    mp, _ = compute.max_pool2d(c2, [2, 2])
    assert mp.shape == [1, 4, 3, 3]
    aap = compute.adaptive_avg_pool2d(c2, [2, 2])
    assert aap.shape == [1, 4, 2, 2]
    gn = compute.groupnorm(c2, synop.Tensor.ones([4]), synop.Tensor.zeros([4]), num_groups=2)
    assert gn.shape == [1, 4, 6, 6]

    # FFT 1D round-trip
    re_in = [1.0, 2.0, 3.0, 4.0]
    im_in = [0.0, 0.0, 0.0, 0.0]
    fre, fim = compute.fft_1d(re_in, im_in, inverse=False)
    rre, rim = compute.fft_1d(fre, fim, inverse=True)
    assert max(abs(a - b) for a, b in zip(re_in, rre)) < 1e-6

    # TopK, CumSum, Tril, Losses, AELIF, BitPacked SpikeMatMul, Gumbel
    vals, idx = compute.topk_dim(synop.Tensor.from_list([3.0, 1.0, 4.0, 2.0], [1, 4]), k=2, dim=1)
    assert vals.tolist() == [4.0, 3.0]
    assert compute.cumsum_dim(synop.Tensor.from_list([1.0, 2.0, 3.0], [3]), dim=0).tolist() == [1.0, 3.0, 6.0]

    s, vn, wn, _ = compute.aelif_step(
        synop.Tensor.from_list([5.0, 0.0], [1, 2]),
        synop.Tensor.zeros([1, 2]),
        synop.Tensor.zeros([1, 2]),
        preset="adapting",
    )
    assert s.shape == [1, 2] and vn.shape == [1, 2] and wn.shape == [1, 2]

    ce_loss, ce_grad = compute.cross_entropy_fwd_bwd(
        synop.Tensor.from_list([2.0, 0.0, 0.0, 2.0], [2, 2]),
        synop.Tensor.from_u32_list([0, 1], [2]),
    )
    assert ce_loss > 0.0 and ce_grad.shape == [2, 2]

    noisy = compute.add_gumbel_noise([0.0, 0.0, 0.0, 0.0], temperature=1.0, seed=7)
    assert len(noisy) == 4 and len(set(noisy)) == 4


def test_layer1_dist_magisparse_and_graph_symengine() -> None:
    plan = dist.plan_magisparse_cp([100, 50, 200, 75], chunk_size=32, cp_size=4, policy="min_heap")
    assert plan.cp_size == 4
    assert plan.total_tokens == 425
    assert plan.padding_tokens == 0
    assert plan.flop_imbalance_ratio() < 1.3
    frags = plan.fragment_indices(0, 0)
    assert isinstance(frags, list)

    se = graph.SymEngine()
    b_id, b_expr = se.new_var("B", 1, 16)
    expr = (b_expr * graph.SymExpr.constant(4)) + graph.SymExpr.constant(2)
    assert se.bounds_of(expr) == (6, 66)
    assert se.eval(expr, {b_id: 5}) == 22


def test_layer2_tensor_scaled_grouped_mm_sparse_and_io_parallel_loader() -> None:
    # scaled_mm & grouped_mm
    a = synop.Tensor.from_list([1.0, 2.0, 3.0, 4.0], [2, 2])
    b = synop.Tensor.from_list([1.0, 0.0, 0.0, 1.0], [2, 2])
    sm = tensor.scaled_mm(a, b, scale_a=2.0, scale_b=0.5)
    assert sm.tolist() == [1.0, 2.0, 3.0, 4.0]

    x_pack = synop.Tensor.from_list([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2])
    w0 = synop.Tensor.from_list([1.0, 0.0, 0.0, 1.0], [2, 2])
    w1 = synop.Tensor.from_list([2.0, 0.0, 0.0, 2.0], [2, 2])
    gm = tensor.grouped_mm(x_pack, [w0, w1], [1, 3], transpose_w=False)
    assert gm.shape == [3, 2]
    assert gm.tolist() == [1.0, 2.0, 6.0, 8.0, 10.0, 12.0]

    # COO -> CSR -> CSC & BSR
    coo = tensor.CooMatrix(2, 2, [0, 1], [0, 1], [3.0, 4.0])
    csr = coo.to_csr()
    csc = tensor.CscMatrix.from_csr(csr)
    rhs = synop.Tensor.from_list([1.0, 2.0], [2, 1])
    assert csc.spmm(rhs).tolist() == [3.0, 8.0]

    bsr = tensor.BsrMatrix(1, 1, 2, 2, [0, 1], [0], [3.0, 0.0, 0.0, 4.0])
    assert bsr.spmm(rhs).tolist() == [3.0, 8.0]

    # ParallelDataLoader multi-worker deterministic ordered batches
    idx_seq = io.build_sample_indices(10, sampler="sequential")
    assert idx_seq == list(range(10))
    b_w0 = io.parallel_batch_indices(20, batch_size=6, num_workers=0, sampler="philox_shuffle", seed=99, epoch=1)
    b_w2 = io.parallel_batch_indices(20, batch_size=6, num_workers=2, sampler="philox_shuffle", seed=99, epoch=1)
    assert b_w0 == b_w2  # bit-identical order across 0 vs 2 workers!
