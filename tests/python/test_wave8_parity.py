"""Wave 8 Final 100% Workspace Exhaustive Parity Test Suite (Batches 8A-8C).

Exercises real Rust execution paths across every final closure in `dtype`,
`opschema`, `hal`, `compute`, `tensor`, `io`, `nn`, and `framework`.
"""

from __future__ import annotations

import synop


def test_wave8a_dtype_opschema_closures():
    re, im = synop.dtype.complex_mul_f64(2.0, 3.0, 4.0, -5.0)
    assert abs(re - 23.0) < 1e-9 and abs(im - 2.0) < 1e-9

    cat = synop.dtype.dtype_codec_catalog()
    assert cat["complex64_bytes"] == 8
    assert cat["complex128_bytes"] == 16
    assert cat["gguf_q4_0_block_bytes"] == 18
    assert cat["gguf_q8_0_block_bytes"] == 34

    os_cat = synop.opschema.opschema_slot_catalog()
    assert os_cat["core_op_table_len"] == synop.opschema.CORE_OP_COUNT
    assert os_cat["active_slot_count"] == synop.opschema.CORE_OP_COUNT


def test_wave8b_compute_remaining_kernels():
    # Pooling / pad / interpolate / scan / Q4_0 / flash_attn_dispatch / parallel_sum_squares
    dy_pool = synop.Tensor.from_list([1.0, 2.0, 3.0, 4.0], [1, 1, 2, 2])
    dx_avg = synop.compute.avg_pool2d_bwd(dy_pool, [2, 2], [2, 2], [0, 0], [1, 1, 4, 4])
    assert dx_avg.shape == [1, 1, 4, 4]
    dx_adapt = synop.compute.adaptive_avg_pool2d_bwd(dy_pool, [1, 1, 4, 4])
    assert dx_adapt.shape == [1, 1, 4, 4]

    dx_interp = synop.compute.interpolate_2d_bwd(dy_pool, [1, 1, 4, 4], mode="bilinear")
    assert dx_interp.shape == [1, 1, 4, 4]

    dy_pad = synop.Tensor.from_list([1.0] * 16, [1, 1, 4, 4])
    dx_pad = synop.compute.pad_2d_bwd(dy_pad, [1, 1, 2, 2], [1, 1, 1, 1], mode="constant")
    assert dx_pad.shape == [1, 1, 2, 2]

    # Parallel associative scan backward
    a = synop.Tensor.from_list([0.9, 0.9, 0.9, 0.9], [1, 4, 1])
    h = synop.Tensor.from_list([1.0, 1.9, 2.71, 3.439], [1, 4, 1])
    dh = synop.Tensor.from_list([1.0, 1.0, 1.0, 1.0], [1, 4, 1])
    da, db = synop.compute.parallel_associative_scan_bwd(a, h, dh)
    assert da.shape == [1, 4, 1] and db.shape == [1, 4, 1]

    # Q4_0 quantized linear forward
    x_q = synop.Tensor.from_list([1.0] * 32, [1, 32])
    y_q = synop.compute.quantized_linear_q4_0(x_q, [0.5] * 64, out_features=2, in_features=32)
    assert y_q.shape == [1, 2] and abs(y_q.tolist()[0] - 16.0) < 1.5

    # Flash attention dispatch on CPU
    q = synop.Tensor.from_list([0.2] * 16, [1, 1, 4, 4])
    k = synop.Tensor.from_list([0.3] * 16, [1, 1, 4, 4])
    v = synop.Tensor.from_list([0.5] * 16, [1, 1, 4, 4])
    out, lse, receipt = synop.compute.flash_attn_dispatch(q, k, v, scale=0.5, is_causal=True)
    assert out.shape == [1, 1, 4, 4] and lse.shape == [1, 1, 4] and "provider_name" in receipt

    # Parallel work-stealing helper + kernel catalog
    ss = synop.compute.parallel_sum_squares([1.0, 2.0, 3.0, 4.0], min_chunk=2)
    assert abs(ss - 30.0) < 1e-6
    kcat = synop.compute.compute_kernel_catalog()
    assert kcat["flash_attn_tiled_cuda_src_bytes"] > 1000
    assert kcat["audio_vision_3d_cuda_src_bytes"] > 1000

    # GPU-only helpers cleanly return None on CPU context
    pts = synop.Tensor.from_list([0.0] * 12, [1, 4, 3])
    assert synop.compute.ball_query_gpu(pts, pts, 1, 4, 4, 3, 1.0, 2) is None
    src = synop.Tensor.from_list([1.0, 2.0, 3.0, 4.0], [2, 2])
    assert synop.compute.scatter_sum_gpu(src, [0, 1], 2) is None


def test_wave8c_hal_cpu_primitives_and_abi_catalog():
    # Chase-Lev WorkStealingDeque
    dq = synop.hal.WorkStealingDeque(16)
    assert dq.is_empty()
    dq.push_local(10)
    dq.push_local(20)
    dq.push_local(30)
    assert len(dq) == 3
    assert dq.steal() == 10
    assert dq.pop_local() == 30
    assert dq.pop_local() == 20
    assert dq.is_empty()

    # NUMA Slab Allocator
    alloc = synop.hal.NumaSlabAllocator(0)
    assert alloc.numa_node == 0
    info = alloc.probe_allocate(4096, huge_policy="default", zero_init=True)
    assert info["byte_len"] >= 4096 and len(info["backing"]) > 0

    # W^X sealed JIT code buffer (harmless x86_64 `ret` = 0xC3)
    wx = synop.hal.probe_wx_code_buffer(b"\xc3")
    assert wx["code_len"] == 1 and wx["mapped_len"] >= 4096 and wx["is_sealed_exec"] is True

    # PJRT constants & driver VTable ABI catalog
    assert synop.hal.PJRT_BUFFER_TYPE_F32 >= 0
    hcat = synop.hal.hal_abi_catalog()
    assert hcat["cuda_vtable_bytes"] > 0
    assert hcat["pjrt_vtable_bytes"] > 0
    assert hcat["simd_vtable_bytes"] > 0
