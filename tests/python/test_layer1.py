"""Layer 1 (`synop.compute`, `synop.dist`, `synop.graph`) Python end-to-end tests."""

from __future__ import annotations

import math

import pytest

from synop import Tensor, compute, dist, dtype, graph


def test_compute_ops_and_philox_generator() -> None:
    assert compute.promote_dtypes(dtype.f16, dtype.f32) == dtype.f32
    assert compute.promote_dtypes(dtype.i32, dtype.bf16) == dtype.bf16
    assert compute.resolve_flash_attention_version(12, 0) == "fa2_sm120_block_scaled"
    assert compute.resolve_flash_attention_version(10, 0) == "fa4_blackwell_tcgen05_tmem"

    g1 = compute.Generator(123)
    g2 = compute.Generator(123)
    r1 = g1.randn([2, 4]).tolist()
    r2 = g2.randn([2, 4]).tolist()
    assert r1 == r2 and len(r1) == 8

    u = g1.rand([4]).tolist()
    assert all(0.0 <= v < 1.0 for v in u)

    probs = Tensor.from_list([0.0, 1.0, 1.0, 0.0], [4])
    bern = g1.bernoulli(probs).tolist()
    assert bern == pytest.approx([0.0, 1.0, 1.0, 0.0])

    # Elementwise, activations, norms, reductions, cat, permute
    a = Tensor.from_list([1.0, 2.0, 3.0, 4.0], [2, 2])
    b = Tensor.from_list([2.0, 2.0, 2.0, 2.0], [2, 2])
    assert compute.mul(a, b).tolist() == pytest.approx([2.0, 4.0, 6.0, 8.0])
    assert compute.sub(a, b).tolist() == pytest.approx([-1.0, 0.0, 1.0, 2.0])
    assert compute.activation(Tensor.from_list([-2.0, 0.0, 3.0], [3]), "relu").tolist() == pytest.approx([0.0, 0.0, 3.0])
    assert compute.unary_math(Tensor.from_list([0.0, 1.0], [2]), "exp").tolist() == pytest.approx([1.0, math.e], rel=1e-5)

    w = Tensor.ones([2])
    rms = compute.rmsnorm(a, w, eps=1e-6)
    assert rms.shape == [2, 2]
    ln = compute.layernorm(a, w, Tensor.zeros([2]))
    assert ln.shape == [2, 2]

    sw = compute.swiglu(Tensor.from_list([1.0, 2.0], [2]), Tensor.from_list([3.0, 4.0], [2]))
    assert sw.shape == [2] and all(math.isfinite(x) for x in sw.tolist())

    assert compute.sum_dim(a, 1).tolist() == pytest.approx([3.0, 7.0])
    assert compute.mean_dim(a, 1).tolist() == pytest.approx([1.5, 3.5])
    assert compute.argmax_dim(a, 1).tolist() == [1, 1]
    cat = compute.cat_dim([a, b], 0)
    assert cat.shape == [4, 2]
    tr = compute.permute_nd(a, [1, 0])
    assert tr.tolist() == pytest.approx([1.0, 3.0, 2.0, 4.0])


def test_dist_device_mesh_placements_and_1f1b() -> None:
    p_shard = dist.Placement.shard(0)
    p_rep = dist.Placement.replicate()
    p_part = dist.Placement.partial("sum")
    assert p_shard.kind == "shard" and p_shard.shard_dim == 0
    assert p_rep.kind == "replicate" and p_rep.shard_dim is None
    assert p_part.kind == "partial"

    # Real 2x2 HSDP in-process CPU DeviceMesh
    mesh = dist.DeviceMesh.in_process([2, 2], ["replicate", "shard"])
    assert mesh.ndim == 2
    assert mesh.world_size == 4
    assert mesh.dim_size("replicate") == 2
    assert mesh.dim_size("shard") == 2
    assert mesh.coord_of(3) == [1, 1]
    assert mesh.global_rank_at([1, 0]) == 2
    assert mesh.axis_group_ranks("shard") == [[0, 1], [2, 3]]
    assert mesh.axis_group_ranks("replicate") == [[0, 2], [1, 3]]

    flat = mesh.flatten(["replicate", "shard"], "dp")
    assert flat.mesh_shape == [4] and flat.dim_names == ["dp"]

    sched = dist.PipelineSchedule1F1B(num_stages=4, num_microbatches=8)
    actions_s0, peak_s0 = sched.stage_schedule(0)
    assert len(actions_s0) == 16  # 8 fwd + 8 bwd
    assert peak_s0 <= 4
    assert isinstance(dist.nccl_available(), bool)


def test_graph_ir_fusion_memory_plan_and_jit_execution() -> None:
    gb = graph.GraphBuilder()
    x = gb.input([2, 4])
    res = gb.input([2, 4])
    w = gb.param("norm.weight", Tensor.ones([4]))

    # Add + RMSNorm triggers FusedAddRmsNorm pass!
    summed = gb.add(x, res)
    normed = gb.rmsnorm(summed, w, eps=1e-6)
    out = gb.activation(normed, "silu")
    # Dead op to verify DCE removes it
    _dead = gb.scale(x, 99.0)
    gb.set_outputs([out])

    ir = gb.build()
    plan = ir.plan_memory()
    assert plan.planned_intermediate_bytes <= plan.naive_intermediate_bytes

    # Compile with standard optimizer (DCE + CSE + Fusion)
    exec_opt = graph.GraphExecutor.compile(ir, optimize=True, jit=False)
    rep = exec_opt.pass_report
    assert rep.dce_removed >= 1
    assert rep.fused_add_rmsnorm >= 1

    x_vals = [1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 1.5, 2.5]
    r_vals = [0.5, -0.5, 0.5, -0.5, 1.0, 1.0, 1.0, 1.0]
    exec_opt.set_input_f32(0, x_vals)
    exec_opt.set_input_f32(1, r_vals)
    exec_opt.execute()
    y_opt = exec_opt.read_output_f32(0)
    assert len(y_opt) == 8 and all(math.isfinite(v) for v in y_opt)

    # Compile with Phase J1-J2 native x86_64 AVX2 W^X JIT and verify bit-close match!
    exec_jit = graph.GraphExecutor.compile(ir, optimize=True, jit=True)
    exec_jit.set_input_f32(0, x_vals)
    exec_jit.set_input_f32(1, r_vals)
    exec_jit.execute()
    y_jit = exec_jit.read_output_f32(0)
    assert y_jit == pytest.approx(y_opt, abs=1e-4)

    targets = graph.list_codegen_targets()
    assert len(targets) == 8
