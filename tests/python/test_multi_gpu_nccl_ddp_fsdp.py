"""End-to-end live multi-GPU NVIDIA NCCL 2.x DDP & FSDP test suite (`synop.dist`).

Automatically skips if fewer than 2 CUDA GPUs or `libnccl.so.2` are available.
"""

from __future__ import annotations

import pytest
import synop


def _require_multi_gpu_nccl():
    if not synop.dist.nccl_available():
        pytest.skip("libnccl.so.2 unavailable on host")
    try:
        pg = synop.dist.NcclProcessGroup()
    except Exception as exc:
        pytest.skip(f"CUDA NcclProcessGroup unavailable: {exc}")
    if pg.world_size < 2:
        pytest.skip(f"Need >= 2 CUDA GPUs for live NCCL test, found {pg.world_size}")
    return pg


def test_nccl_process_group_all_reduce_broadcast_f32_and_bf16():
    pg = _require_multi_gpu_nccl()
    w = pg.world_size
    assert pg.nccl_version >= 20000
    assert pg.backend_name == "nccl-runtime-v2"

    # 1. F32 AllReduce (avg)
    t0 = synop.Tensor.from_list([1.0, 2.0, 3.0, 4.0], [4]).to(f"cuda:{pg.device_ids[0]}")
    t1 = synop.Tensor.from_list([5.0, 6.0, 7.0, 8.0], [4]).to(f"cuda:{pg.device_ids[1]}")
    tensors = [t0, t1] + [
        synop.Tensor.from_list([0.0, 0.0, 0.0, 0.0], [4]).to(f"cuda:{d}")
        for d in pg.device_ids[2:]
    ]
    pg.all_reduce(tensors, op="avg")
    expected = [(1.0 + 5.0) / w, (2.0 + 6.0) / w, (3.0 + 7.0) / w, (4.0 + 8.0) / w]
    for t in tensors:
        got = t.to("cpu").tolist()
        for a, b in zip(got, expected):
            assert abs(a - b) < 1e-5, f"all_reduce f32 mismatch: {got} vs {expected}"

    # 2. BF16 AllReduce (sum)
    b_tensors = [
        synop.Tensor.from_list([float(r + 1)] * 8, [8]).to(f"cuda:{d}").cast("bf16")
        for r, d in enumerate(pg.device_ids)
    ]
    pg.all_reduce(b_tensors, op="sum")
    exp_sum = float(sum(range(1, w + 1)))
    for bt in b_tensors:
        got = bt.cast("f32").to("cpu").tolist()
        assert all(abs(v - exp_sum) < 1e-2 for v in got), f"BF16 all_reduce mismatch: {got}"

    # 3. Broadcast from rank 0
    bc = [
        synop.Tensor.from_list([9.5, -3.25, 0.0, 4.75], [4]).to(f"cuda:{pg.device_ids[0]}")
    ] + [
        synop.Tensor.zeros([4], device=f"cuda:{d}") for d in pg.device_ids[1:]
    ]
    pg.broadcast(bc, root=0)
    for t in bc[1:]:
        assert t.to("cpu").tolist() == [9.5, -3.25, 0.0, 4.75]


def test_device_mesh_cuda_nccl():
    pg = _require_multi_gpu_nccl()
    w = pg.world_size
    mesh = synop.dist.DeviceMesh.cuda_nccl([w], ["dp"], device_ids=pg.device_ids)
    assert mesh.world_size == w
    assert mesh.mesh_shape == [w]
    assert mesh.dim_names == ["dp"]


def test_ddp_live_multi_gpu_training_matches_single_gpu():
    pg = _require_multi_gpu_nccl()
    devs = pg.device_ids[:2]
    pg2 = synop.dist.NcclProcessGroup(devs)

    # Build a 2-layer MLP factory and wrap with live NCCL DDP across 2 GPUs
    def make_mlp():
        return synop.nn.Sequential(
            synop.nn.Linear(32, 64),
            synop.nn.ReLU(),
            synop.nn.Linear(64, 16),
        )

    ddp = synop.dist.DistributedDataParallel(make_mlp, process_group=pg2, broadcast_init=True)

    # Verify broadcast_init made rank 0 and rank 1 weights bit-exact identical
    for p0, p1 in zip(ddp.replicas[0].parameters(), ddp.replicas[1].parameters()):
        assert p0.data.to("cpu").tolist() == p1.data.to("cpu").tolist()

    # Copy identical initial weights to a single-GPU reference model on cuda:0
    ref_model = make_mlp().to(f"cuda:{devs[0]}")
    for pr, p0 in zip(ref_model.parameters(), ddp.replicas[0].parameters()):
        pr.set_data(synop.Tensor.from_list(p0.data.to("cpu").tolist(), p0.shape).to(f"cuda:{devs[0]}"))

    opt_ref = synop.optim.SGD(ref_model.parameters(), lr=0.05)
    opts_ddp = [synop.optim.SGD(m.parameters(), lr=0.05) for m in ddp.replicas]

    # Deterministic global batch of 8 samples split 4 + 4 across GPU 0 and GPU 1
    x_all = [((i * 17 + 3) % 29 - 14) * 0.05 for i in range(8 * 32)]
    y_all = [((i * 11 + 5) % 19 - 9) * 0.05 for i in range(8 * 16)]

    x_ref = synop.Tensor.from_list(x_all, [8, 32]).to(f"cuda:{devs[0]}")
    y_ref = synop.Tensor.from_list(y_all, [8, 16]).to(f"cuda:{devs[0]}")

    x_shards = [
        synop.Tensor.from_list(x_all[: 4 * 32], [4, 32]).to(f"cuda:{devs[0]}"),
        synop.Tensor.from_list(x_all[4 * 32 :], [4, 32]).to(f"cuda:{devs[1]}"),
    ]
    y_shards = [
        synop.Tensor.from_list(y_all[: 4 * 16], [4, 16]).to(f"cuda:{devs[0]}"),
        synop.Tensor.from_list(y_all[4 * 16 :], [4, 16]).to(f"cuda:{devs[1]}"),
    ]

    for _step in range(3):
        # Single-GPU reference step
        opt_ref.zero_grad()
        with synop.autograd.Tape() as tape:
            pred_ref = ref_model(x_ref)
            loss_ref = synop.functional.mse_loss(pred_ref, y_ref)
        tape.backward(loss_ref)
        opt_ref.step()

        # 2-GPU NCCL DDP step
        for opt in opts_ddp:
            opt.zero_grad()
        for r in range(2):
            with synop.autograd.Tape() as tape:
                pred = ddp.replicas[r](x_shards[r])
                loss = synop.functional.mse_loss(pred, y_shards[r])
            tape.backward(loss)
        n_synced = ddp.sync_gradients(op="avg")
        assert n_synced == len(ddp.replicas[0].parameters())
        for opt in opts_ddp:
            opt.step()

    # Check rank-0 vs rank-1 bit/numeric agreement and single-GPU global-batch equivalence
    for pr, p0, p1 in zip(
        ref_model.parameters(),
        ddp.replicas[0].parameters(),
        ddp.replicas[1].parameters(),
    ):
        v_ref = pr.data.to("cpu").tolist()
        v0 = p0.data.to("cpu").tolist()
        v1 = p1.data.to("cpu").tolist()
        max_div = max(abs(a - b) for a, b in zip(v0, v1))
        max_err = max(abs(a - b) for a, b in zip(v_ref, v0))
        assert max_div < 1e-6, f"DDP rank divergence too high: {max_div}"
        assert max_err < 1e-4, f"DDP vs single-GPU global batch diff too high: {max_err}"


def test_fsdp_zero3_live_multi_gpu_all_gather_and_reduce_scatter():
    pg = _require_multi_gpu_nccl()
    devs = pg.device_ids[:2]
    pg2 = synop.dist.NcclProcessGroup(devs)

    w0 = synop.Tensor.from_list([float(i) * 0.25 for i in range(64)], [8, 8])
    fsdp = synop.dist.FullyShardedDataParallel([w0], process_group=pg2)

    assert fsdp.permanent_bytes_per_rank() == 64 * 4 // 2
    assert fsdp.full_bytes() == 64 * 4

    gathered = fsdp.all_gather_params()
    expected = w0.tolist()
    for r in range(2):
        got = gathered[0][r].to("cpu").tolist()
        assert got == expected, f"FSDP all_gather mismatch on rank {r}"

    # Reduce-scatter gradients: rank 0 has all 1.0, rank 1 has all 3.0 -> avg = 2.0 on both shards
    g0 = synop.Tensor.from_list([1.0] * 64, [8, 8]).to(f"cuda:{devs[0]}")
    g1 = synop.Tensor.from_list([3.0] * 64, [8, 8]).to(f"cuda:{devs[1]}")
    out_shards = fsdp.reduce_scatter_grads([[g0, g1]], op="avg")
    for r in range(2):
        got = out_shards[0][r].to("cpu").tolist()
        assert len(got) == 32
        assert all(abs(v - 2.0) < 1e-5 for v in got), f"FSDP reduce_scatter mismatch on rank {r}"
