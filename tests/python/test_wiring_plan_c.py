"""End-to-end tests for Plan C distributed parallelism wiring:
- PdDisaggregationCoordinator (prefill -> decode KV transfer)
- CfgParallelExecutor (2-rank diffusion classifier-free guidance AllGather + combine)
- HybridUlyssesRingCp (2D Ulysses + Ring context parallelism)
- reshard_learner_to_rollout (RLVR learner DTensor -> rollout placement resharding)
"""

from __future__ import annotations

import pytest

import synop
from synop import dist


def test_pd_disaggregation_coordinator_kv_transfer():
    pd = dist.PdDisaggregationCoordinator([0], [1])
    assert pd.prefill_ranks == [0]
    assert pd.decode_ranks == [1]

    k_src = synop.Tensor.from_list([1.0, 2.0, 3.0, 4.0], [2, 2])
    v_src = synop.Tensor.from_list([5.0, 6.0, 7.0, 8.0], [2, 2])
    k_dst, v_dst, nbytes = pd.transfer_kv_block(101, 0, 1, k_src, v_src)
    assert nbytes == 32
    assert k_dst.tolist() == pytest.approx([1.0, 2.0, 3.0, 4.0], rel=1e-6)
    assert v_dst.tolist() == pytest.approx([5.0, 6.0, 7.0, 8.0], rel=1e-6)


def test_cfg_parallel_executor_combines_cond_and_uncond():
    mesh = dist.DeviceMesh.in_process([2], ["cfg"])
    cfg = dist.CfgParallelExecutor(mesh, "cfg")

    cond = synop.Tensor.from_list([3.0, 5.0, 7.0, 9.0], [2, 2])
    uncond = synop.Tensor.from_list([1.0, 1.0, 1.0, 1.0], [2, 2])
    # uncond + 2.0 * (cond - uncond) = [5.0, 9.0, 13.0, 17.0]
    outs = cfg.combine([cond, uncond], 2.0)
    assert len(outs) == 2
    for out in outs:
        assert out.tolist() == pytest.approx([5.0, 9.0, 13.0, 17.0], rel=1e-6)


def test_hybrid_ulysses_ring_cp_2d_forward():
    mesh = dist.DeviceMesh.in_process([2, 2], ["ring", "ulysses"])
    hcp = dist.HybridUlyssesRingCp(mesh, "ring", "ulysses", causal=True)
    # 4 ranks, each with [B=1, S_loc=2, H=4, D=4] (H divisible by ulysses_size=2)
    qs = [synop.Tensor.ones([1, 2, 4, 4]) for _ in range(4)]
    ks = [synop.Tensor.ones([1, 2, 4, 4]) for _ in range(4)]
    vs = [synop.Tensor.ones([1, 2, 4, 4]) for _ in range(4)]
    outs = hcp.forward(qs, ks, vs)
    assert len(outs) == 4
    for out in outs:
        assert out.shape == [1, 2, 4, 4]


def test_reshard_learner_to_rollout_dtensor():
    mesh = dist.DeviceMesh.in_process([2], ["tp"])
    full = synop.Tensor.from_list([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [4, 2])
    learner_dt = dist.distribute_tensor(mesh, full, [dist.Placement.shard(0)])
    rollout_dt = dist.reshard_learner_to_rollout(learner_dt, [dist.Placement.replicate()])
    shards = rollout_dt.local_shards()
    assert shards[0].tolist() == pytest.approx(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], rel=1e-6
    )
    assert shards[1].tolist() == pytest.approx(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], rel=1e-6
    )
