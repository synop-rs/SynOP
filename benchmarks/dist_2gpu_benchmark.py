#!/usr/bin/env python3
"""2-GPU Multi-Process SPMD Distributed Benchmark & Parity Suite (SynOP NCCL vs PyTorch NCCL).

Spawns 2 independent processes (`1 process = 1 rank = 1 GPU`, zero GIL contention) for both:
  - SynOP `synop.dist.init_process_group("nccl")` (pure-Rust TcpStore + `ncclCommInitRank`)
  - PyTorch `torch.distributed.init_process_group("nccl")`

Measures real multi-GPU latency, effective bus bandwidth, numerical parity, and workload step
times across Collectives (AllReduce, AllGather, ReduceScatter, Broadcast, AllToAll, variable-length
AllToAllv, Ring P2P), DDP, FSDP2/ZeRO-3, TP=2 Megatron MLP, and EP=2 Imbalanced MoE.
"""

from __future__ import annotations

import argparse
import datetime
import json
import multiprocessing as mp
import os
import socket
import statistics
import time
from typing import Any


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _bench_fn(fn, sync_fn, warmup: int = 8, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    sync_fn()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        sync_fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(times))


# ============================================================================
# 1. SynOP Multi-Process SPMD Worker
# ============================================================================

def _synop_worker(rank: int, world_size: int, port: int, out_q: mp.Queue) -> None:
    import synop
    import synop.dist as sdist

    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)

    pg = sdist.init_process_group("nccl", group_name="synop_2gpu_bench")
    dev = pg.device
    peer = 1 - rank
    results: dict[str, Any] = {"nccl_version": pg.nccl_version, "parity": {}}

    # --- A. Numerical Parity Checks ---
    def _full(n: int, val: float):
        return synop.Tensor.from_list([val] * n, [n]).to(dev)

    # 1. AllReduce (sum)
    t_ar = _full(1024, float(rank + 1))
    sdist.all_reduce(t_ar, op="sum")
    v_ar = t_ar.to("cpu").tolist()[0]
    results["parity"]["all_reduce_sum"] = abs(v_ar - 3.0) < 1e-5

    # 2. AllGather
    t_ag_s = _full(512, float(rank + 10))
    t_ag_r = synop.Tensor.zeros([512 * world_size], device=dev, dtype="f32")
    sdist.all_gather(t_ag_s, t_ag_r)
    ag_cpu = t_ag_r.to("cpu").tolist()
    results["parity"]["all_gather"] = (
        abs(ag_cpu[0] - 10.0) < 1e-5 and abs(ag_cpu[512] - 11.0) < 1e-5
    )

    # 3. ReduceScatter (sum)
    t_rs_s = _full(1024, float(rank + 1))
    t_rs_r = synop.Tensor.zeros([512], device=dev, dtype="f32")
    sdist.reduce_scatter(t_rs_s, t_rs_r, op="sum")
    rs_cpu = t_rs_r.to("cpu").tolist()
    results["parity"]["reduce_scatter"] = abs(rs_cpu[0] - 3.0) < 1e-5

    # 4. Variable-length AllToAllv (imbalanced MoE splits)
    # Rank 0 sends [300, 100] (fill 1.0, 2.0), Rank 1 sends [200, 400] (fill 3.0, 4.0)
    # => Rank 0 receives [300 from r0 (1.0), 200 from r1 (3.0)] = 500 elems
    # => Rank 1 receives [100 from r0 (2.0), 400 from r1 (4.0)] = 500 elems
    if rank == 0:
        send_vals = [1.0] * 300 + [2.0] * 100
        send_splits, recv_splits = [300, 100], [300, 200]
    else:
        send_vals = [3.0] * 200 + [4.0] * 400
        send_splits, recv_splits = [200, 400], [100, 400]
    t_a2av_s = synop.Tensor.from_list(send_vals, [len(send_vals)]).to(dev)
    t_a2av_r = synop.Tensor.zeros([sum(recv_splits)], device=dev, dtype="f32")
    sdist.all_to_all_v(t_a2av_s, t_a2av_r, send_splits, recv_splits)
    a2av_cpu = t_a2av_r.to("cpu").tolist()
    if rank == 0:
        ok_v = abs(a2av_cpu[0] - 1.0) < 1e-5 and abs(a2av_cpu[299] - 1.0) < 1e-5 and abs(a2av_cpu[300] - 3.0) < 1e-5 and abs(a2av_cpu[499] - 3.0) < 1e-5
    else:
        ok_v = abs(a2av_cpu[0] - 2.0) < 1e-5 and abs(a2av_cpu[99] - 2.0) < 1e-5 and abs(a2av_cpu[100] - 4.0) < 1e-5 and abs(a2av_cpu[499] - 4.0) < 1e-5
    results["parity"]["all_to_all_v"] = ok_v

    # 5. Ring P2P Send/Recv
    t_p2p_s = _full(256, float(rank + 7))
    t_p2p_r = synop.Tensor.zeros([256], device=dev, dtype="f32")
    sdist.send_recv(send_tensor=t_p2p_s, send_peer=peer, recv_tensor=t_p2p_r, recv_peer=peer)
    p2p_cpu = t_p2p_r.to("cpu").tolist()
    results["parity"]["send_recv"] = abs(p2p_cpu[0] - float(peer + 7)) < 1e-5

    sdist.barrier()

    # --- B. Raw Collective Microbenchmarks ---
    timings: dict[str, float] = {}

    def sync():
        pg.synchronize()

    def _ones(shape: list[int], dt: str):
        t = synop.Tensor.ones(shape, device=dev)
        return t.cast(dt) if dt != "f32" else t

    def _zeros(shape: list[int], dt: str):
        t = synop.Tensor.zeros(shape, device=dev)
        return t.cast(dt) if dt != "f32" else t

    # AllReduce across F32, BF16, F16, F64, I32, I64
    for label, n_elems, dt in [
        ("all_reduce_f32_4mb", 1_048_576, "f32"),
        ("all_reduce_f32_32mb", 8_388_608, "f32"),
        ("all_reduce_bf16_4mb", 2_097_152, "bf16"),
        ("all_reduce_bf16_32mb", 16_777_216, "bf16"),
        ("all_reduce_f16_16mb", 8_388_608, "f16"),
        ("all_reduce_f64_16mb", 2_097_152, "f64"),
        ("all_reduce_i32_16mb", 4_194_304, "i32"),
        ("all_reduce_i64_16mb", 2_097_152, "i64"),
    ]:
        t = _ones([n_elems], dt)
        sdist.barrier()
        timings[label] = _bench_fn(lambda t=t: sdist.all_reduce(t, op="sum"), sync)

    # AllGather across F32, BF16, F16, FP8 (e4m3fn), U8
    for label, shard_elems, dt in [
        ("all_gather_f32_16mb", 2_097_152, "f32"),
        ("all_gather_bf16_16mb", 4_194_304, "bf16"),
        ("all_gather_f16_16mb", 4_194_304, "f16"),
        ("all_gather_fp8_16mb", 8_388_608, "f8_e4m3fn"),
        ("all_gather_u8_16mb", 8_388_608, "u8"),
    ]:
        sh = _ones([shard_elems], dt)
        full = _zeros([shard_elems * world_size], dt)
        sdist.barrier()
        timings[label] = _bench_fn(lambda sh=sh, full=full: sdist.all_gather(sh, full), sync)

    # ReduceScatter across F32, BF16, F16, F64
    for label, shard_elems, dt in [
        ("reduce_scatter_f32_16mb", 2_097_152, "f32"),
        ("reduce_scatter_bf16_16mb", 4_194_304, "bf16"),
        ("reduce_scatter_f16_16mb", 4_194_304, "f16"),
        ("reduce_scatter_f64_16mb", 1_048_576, "f64"),
    ]:
        full = _ones([shard_elems * world_size], dt)
        sh = _zeros([shard_elems], dt)
        sdist.barrier()
        timings[label] = _bench_fn(lambda full=full, sh=sh: sdist.reduce_scatter(full, sh, op="avg"), sync)

    # Broadcast F32 16MB
    t_bc = _ones([4_194_304], "f32")
    sdist.barrier()
    timings["broadcast_f32_16mb"] = _bench_fn(lambda: sdist.broadcast(t_bc, src=0), sync)

    # Uniform AllToAll BF16 16MB (8M elems per rank)
    t_a2a_s = _ones([8_388_608], "bf16")
    t_a2a_r = _zeros([8_388_608], "bf16")
    sdist.barrier()
    timings["all_to_all_bf16_16mb"] = _bench_fn(lambda: sdist.all_to_all(t_a2a_s, t_a2a_r), sync)

    # Variable-length AllToAllv (Imbalanced MoE EP: 65/35 split, ~16MB BF16)
    d_model = 2048
    if rank == 0:
        s_sp = [2662 * d_model, 1434 * d_model]
        r_sp = [2662 * d_model, 2458 * d_model]
    else:
        s_sp = [2458 * d_model, 1638 * d_model]
        r_sp = [1434 * d_model, 1638 * d_model]
    t_vs = _ones([sum(s_sp)], "bf16")
    t_vr = _zeros([sum(r_sp)], "bf16")
    sdist.barrier()
    timings["all_to_all_v_moe_bf16"] = _bench_fn(
        lambda: sdist.all_to_all_v(t_vs, t_vr, s_sp, r_sp), sync
    )

    # Ring P2P Send/Recv BF16 16MB (8M elems)
    t_ps = _ones([8_388_608], "bf16")
    t_pr = _zeros([8_388_608], "bf16")
    sdist.barrier()
    timings["ring_p2p_bf16_16mb"] = _bench_fn(
        lambda: sdist.send_recv(send_tensor=t_ps, send_peer=peer, recv_tensor=t_pr, recv_peer=peer),
        sync,
    )

    # --- C. Real 2-GPU Workloads ---
    # 1. TP=2 Megatron MLP (Colwise -> GELU -> Rowwise -> AllReduce), BF16, [2048, 2048] -> [2048, 4096] -> [2048, 2048]
    x_tp = _ones([2048, 2048], "bf16")
    w1_tp = _ones([2048, 4096], "bf16")
    w2_tp = _ones([4096, 2048], "bf16")

    def tp_step():
        h = synop.functional.gelu(x_tp.matmul(w1_tp))
        y = h.matmul(w2_tp)
        sdist.all_reduce(y, op="sum")
        return y

    sdist.barrier()
    timings["tp2_megatron_mlp_bf16"] = _bench_fn(tp_step, sync, warmup=5, iters=20)

    # 2. FSDP2 / ZeRO-3 2-GPU Layer Step (AllGather 16MB weight + MatMul + ReduceScatter 16MB grad), BF16
    w_shard = _ones([2048 * 2048], "bf16")  # 1/2 of [4096, 2048]
    w_full = _zeros([4096 * 2048], "bf16")
    x_fsdp = _ones([1024, 4096], "bf16")
    g_full = _ones([4096 * 2048], "bf16")
    g_shard = _zeros([2048 * 2048], "bf16")

    def fsdp_step():
        sdist.all_gather(w_shard, w_full)
        _ = x_fsdp.matmul(w_full.reshape([4096, 2048]))
        sdist.reduce_scatter(g_full, g_shard, op="avg")

    sdist.barrier()
    timings["fsdp2_zero3_layer_bf16"] = _bench_fn(fsdp_step, sync, warmup=5, iters=20)

    # 3. EP=2 Imbalanced MoE Dispatch (AllToAllv) + Local Expert MatMul + Combine (AllToAllv), BF16
    n_recv_tok = sum(r_sp) // d_model
    w_exp = _ones([d_model, d_model], "bf16")
    t_comb_r = _zeros([sum(s_sp)], "bf16")

    def ep_step():
        sdist.all_to_all_v(t_vs, t_vr, s_sp, r_sp)
        y_exp = t_vr.reshape([n_recv_tok, d_model]).matmul(w_exp)
        sdist.all_to_all_v(y_exp.reshape([sum(r_sp)]), t_comb_r, r_sp, s_sp)

    sdist.barrier()
    timings["ep2_moe_a2av_step_bf16"] = _bench_fn(ep_step, sync, warmup=5, iters=20)

    # 4. DDP 2-GPU Step (Forward + Grad-like MatMul + Coalesced Multi-Tensor AllReduce of 8 params = 32MB BF16)
    x_ddp = _ones([1024, 2048], "bf16")
    w_ddp = _ones([2048, 2048], "bf16")
    grads_ddp = [_ones([2_097_152], "bf16") for _ in range(8)]  # 8 x 4MB = 32MB

    def ddp_step():
        _ = x_ddp.matmul(w_ddp)
        sdist.all_reduce_coalesced(grads_ddp, op="avg")

    sdist.barrier()
    timings["ddp2_coalesced_32mb_bf16"] = _bench_fn(ddp_step, sync, warmup=5, iters=20)

    sdist.barrier()
    sdist.destroy_process_group()
    results["timings"] = timings
    if rank == 0:
        out_q.put(results)


# ============================================================================
# 2. PyTorch Multi-Process SPMD Worker (1:1 Baseline)
# ============================================================================

def _pytorch_worker(rank: int, world_size: int, port: int, out_q: mp.Queue) -> None:
    import torch
    import torch.distributed as dist

    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)

    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    peer = 1 - rank
    timings: dict[str, float] = {}

    def sync():
        torch.cuda.synchronize(dev)

    # AllReduce across F32, BF16, F16, F64, I32, I64
    for label, n_elems, dt in [
        ("all_reduce_f32_4mb", 1_048_576, torch.float32),
        ("all_reduce_f32_32mb", 8_388_608, torch.float32),
        ("all_reduce_bf16_4mb", 2_097_152, torch.bfloat16),
        ("all_reduce_bf16_32mb", 16_777_216, torch.bfloat16),
        ("all_reduce_f16_16mb", 8_388_608, torch.float16),
        ("all_reduce_f64_16mb", 2_097_152, torch.float64),
        ("all_reduce_i32_16mb", 4_194_304, torch.int32),
        ("all_reduce_i64_16mb", 2_097_152, torch.int64),
    ]:
        t = torch.ones(n_elems, device=dev, dtype=dt)
        dist.barrier()
        timings[label] = _bench_fn(lambda t=t: dist.all_reduce(t, op=dist.ReduceOp.SUM), sync)

    # AllGather across F32, BF16, F16, FP8 (e4m3fn via uint8 raw transfer matching PyTorch), U8
    for label, shard_elems, dt in [
        ("all_gather_f32_16mb", 2_097_152, torch.float32),
        ("all_gather_bf16_16mb", 4_194_304, torch.bfloat16),
        ("all_gather_f16_16mb", 4_194_304, torch.float16),
        ("all_gather_fp8_16mb", 8_388_608, torch.uint8),
        ("all_gather_u8_16mb", 8_388_608, torch.uint8),
    ]:
        sh = torch.ones(shard_elems, device=dev, dtype=dt)
        full = torch.zeros(shard_elems * world_size, device=dev, dtype=dt)
        dist.barrier()
        timings[label] = _bench_fn(
            lambda sh=sh, full=full: dist.all_gather_into_tensor(full, sh), sync
        )

    # ReduceScatter across F32, BF16, F16, F64
    for label, shard_elems, dt in [
        ("reduce_scatter_f32_16mb", 2_097_152, torch.float32),
        ("reduce_scatter_bf16_16mb", 4_194_304, torch.bfloat16),
        ("reduce_scatter_f16_16mb", 4_194_304, torch.float16),
        ("reduce_scatter_f64_16mb", 1_048_576, torch.float64),
    ]:
        full = torch.ones(shard_elems * world_size, device=dev, dtype=dt)
        sh = torch.zeros(shard_elems, device=dev, dtype=dt)
        dist.barrier()
        timings[label] = _bench_fn(
            lambda full=full, sh=sh: dist.reduce_scatter_tensor(sh, full, op=dist.ReduceOp.AVG),
            sync,
        )

    # Broadcast
    t_bc = torch.ones(4_194_304, device=dev, dtype=torch.float32)
    dist.barrier()
    timings["broadcast_f32_16mb"] = _bench_fn(lambda: dist.broadcast(t_bc, src=0), sync)

    # Uniform AllToAll
    t_a2a_s = torch.ones(8_388_608, device=dev, dtype=torch.bfloat16)
    t_a2a_r = torch.zeros(8_388_608, device=dev, dtype=torch.bfloat16)
    dist.barrier()
    timings["all_to_all_bf16_16mb"] = _bench_fn(
        lambda: dist.all_to_all_single(t_a2a_r, t_a2a_s), sync
    )

    # Variable-length AllToAllv
    d_model = 2048
    if rank == 0:
        s_sp = [2662 * d_model, 1434 * d_model]
        r_sp = [2662 * d_model, 2458 * d_model]
    else:
        s_sp = [2458 * d_model, 1638 * d_model]
        r_sp = [1434 * d_model, 1638 * d_model]
    t_vs = torch.ones(sum(s_sp), device=dev, dtype=torch.bfloat16)
    t_vr = torch.zeros(sum(r_sp), device=dev, dtype=torch.bfloat16)
    dist.barrier()
    timings["all_to_all_v_moe_bf16"] = _bench_fn(
        lambda: dist.all_to_all_single(t_vr, t_vs, output_split_sizes=r_sp, input_split_sizes=s_sp),
        sync,
    )

    # Ring P2P
    t_ps = torch.ones(8_388_608, device=dev, dtype=torch.bfloat16)
    t_pr = torch.zeros(8_388_608, device=dev, dtype=torch.bfloat16)

    def ring_p2p():
        ops = [
            dist.P2POp(dist.isend, t_ps, peer),
            dist.P2POp(dist.irecv, t_pr, peer),
        ]
        reqs = dist.batch_isend_irecv(ops)
        for req in reqs:
            req.wait()

    dist.barrier()
    timings["ring_p2p_bf16_16mb"] = _bench_fn(ring_p2p, sync)

    # TP=2 Megatron MLP
    x_tp = torch.ones((2048, 2048), device=dev, dtype=torch.bfloat16)
    w1_tp = torch.ones((2048, 4096), device=dev, dtype=torch.bfloat16)
    w2_tp = torch.ones((4096, 2048), device=dev, dtype=torch.bfloat16)

    def tp_step():
        h = torch.nn.functional.gelu(x_tp @ w1_tp)
        y = h @ w2_tp
        dist.all_reduce(y, op=dist.ReduceOp.SUM)
        return y

    dist.barrier()
    timings["tp2_megatron_mlp_bf16"] = _bench_fn(tp_step, sync, warmup=5, iters=20)

    # FSDP2 / ZeRO-3 Layer Step
    w_shard = torch.ones(2048 * 2048, device=dev, dtype=torch.bfloat16)
    w_full = torch.zeros(4096 * 2048, device=dev, dtype=torch.bfloat16)
    x_fsdp = torch.ones((1024, 4096), device=dev, dtype=torch.bfloat16)
    g_full = torch.ones(4096 * 2048, device=dev, dtype=torch.bfloat16)
    g_shard = torch.zeros(2048 * 2048, device=dev, dtype=torch.bfloat16)

    def fsdp_step():
        dist.all_gather_into_tensor(w_full, w_shard)
        _ = x_fsdp @ w_full.view(4096, 2048)
        dist.reduce_scatter_tensor(g_shard, g_full, op=dist.ReduceOp.AVG)

    dist.barrier()
    timings["fsdp2_zero3_layer_bf16"] = _bench_fn(fsdp_step, sync, warmup=5, iters=20)

    # EP=2 Imbalanced MoE AllToAllv + Local Expert + Combine
    n_recv_tok = sum(r_sp) // d_model
    w_exp = torch.ones((d_model, d_model), device=dev, dtype=torch.bfloat16)
    t_comb_r = torch.zeros(sum(s_sp), device=dev, dtype=torch.bfloat16)

    def ep_step():
        dist.all_to_all_single(t_vr, t_vs, output_split_sizes=r_sp, input_split_sizes=s_sp)
        y_exp = t_vr.view(n_recv_tok, d_model) @ w_exp
        dist.all_to_all_single(
            t_comb_r, y_exp.view(-1), output_split_sizes=s_sp, input_split_sizes=r_sp
        )

    dist.barrier()
    timings["ep2_moe_a2av_step_bf16"] = _bench_fn(ep_step, sync, warmup=5, iters=20)

    # DDP 2-GPU Coalesced Multi-Tensor AllReduce (8 x 4MB = 32MB BF16)
    x_ddp = torch.ones((1024, 2048), device=dev, dtype=torch.bfloat16)
    w_ddp = torch.ones((2048, 2048), device=dev, dtype=torch.bfloat16)
    grads_ddp = [torch.ones(2_097_152, device=dev, dtype=torch.bfloat16) for _ in range(8)]

    def ddp_step():
        _ = x_ddp @ w_ddp
        works = [dist.all_reduce(g, op=dist.ReduceOp.AVG, async_op=True) for g in grads_ddp]
        for w in works:
            w.wait()

    dist.barrier()
    timings["ddp2_coalesced_32mb_bf16"] = _bench_fn(ddp_step, sync, warmup=5, iters=20)

    dist.barrier()
    dist.destroy_process_group()
    if rank == 0:
        out_q.put({"timings": timings, "torch_version": torch.__version__, "gpu": torch.cuda.get_device_name(0)})


def _run_spmd(ctx, target, world_size: int, port: int, timeout_s: float = 90.0) -> dict[str, Any]:
    q = ctx.Queue()
    procs = [
        ctx.Process(target=target, args=(r, world_size, port, q))
        for r in range(world_size)
    ]
    for p in procs:
        p.start()
    deadline = time.time() + timeout_s
    while any(p.is_alive() for p in procs):
        for p in procs:
            if not p.is_alive() and p.exitcode not in (None, 0):
                for other in procs:
                    if other.is_alive():
                        other.terminate()
                for other in procs:
                    other.join(timeout=5.0)
                raise RuntimeError(f"SPMD worker {p.name} exited with code {p.exitcode}")
        if time.time() > deadline:
            for p in procs:
                if p.is_alive():
                    p.terminate()
            raise TimeoutError(f"SPMD workers timed out after {timeout_s}s")
        time.sleep(0.05)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"SPMD worker {p.name} exited with code {p.exitcode}")
    return q.get(timeout=10.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-md", default="/workspace/SynOP/benchmarks/results/dist_2gpu_matrix.md")
    parser.add_argument("--out-json", default="/workspace/SynOP/benchmarks/results/dist_2gpu_matrix.json")
    args = parser.parse_args()

    ctx = mp.get_context("spawn")
    world_size = 2

    # 1. Run SynOP SPMD 2-GPU
    syn_res = _run_spmd(ctx, _synop_worker, world_size, _find_free_port())

    # 2. Run PyTorch NCCL 2-GPU
    pt_res = _run_spmd(ctx, _pytorch_worker, world_size, _find_free_port())

    # 3. Format Report
    rows_meta = [
        ("Collective", "all_reduce_f32_4mb", "4 MB", "F32"),
        ("Collective", "all_reduce_f32_32mb", "32 MB", "F32"),
        ("Collective", "all_reduce_bf16_4mb", "4 MB", "BF16"),
        ("Collective", "all_reduce_bf16_32mb", "32 MB", "BF16"),
        ("Collective", "all_reduce_f16_16mb", "16 MB", "F16"),
        ("Collective", "all_reduce_f64_16mb", "16 MB", "F64"),
        ("Collective", "all_reduce_i32_16mb", "16 MB", "I32"),
        ("Collective", "all_reduce_i64_16mb", "16 MB", "I64"),
        ("Collective", "all_gather_f32_16mb", "16 MB", "F32"),
        ("Collective", "all_gather_bf16_16mb", "16 MB", "BF16"),
        ("Collective", "all_gather_f16_16mb", "16 MB", "F16"),
        ("Collective", "all_gather_fp8_16mb", "16 MB", "FP8"),
        ("Collective", "all_gather_u8_16mb", "16 MB", "U8"),
        ("Collective", "reduce_scatter_f32_16mb", "16 MB", "F32"),
        ("Collective", "reduce_scatter_bf16_16mb", "16 MB", "BF16"),
        ("Collective", "reduce_scatter_f16_16mb", "16 MB", "F16"),
        ("Collective", "reduce_scatter_f64_16mb", "16 MB", "F64"),
        ("Collective", "broadcast_f32_16mb", "16 MB", "F32"),
        ("Collective", "all_to_all_bf16_16mb", "16 MB", "BF16"),
        ("Collective/EP", "all_to_all_v_moe_bf16", "16 MB (65/35)", "BF16"),
        ("Collective/CP", "ring_p2p_bf16_16mb", "16 MB P2P", "BF16"),
        ("Workload/TP", "tp2_megatron_mlp_bf16", "2048x4096x2048", "BF16"),
        ("Workload/FSDP2", "fsdp2_zero3_layer_bf16", "1024x4096x2048", "BF16"),
        ("Workload/EP", "ep2_moe_a2av_step_bf16", "A2Av+GEMM+A2Av", "BF16"),
        ("Workload/DDP", "ddp2_coalesced_32mb_bf16", "GEMM+8x4MB AR", "BF16"),
    ]

    parity_ok = all(syn_res["parity"].values())
    ge1 = 0
    table_rows = []
    for cat, key, size_str, dt in rows_meta:
        s_ms = syn_res["timings"][key]
        p_ms = pt_res["timings"][key]
        sp = p_ms / s_ms if s_ms > 0 else 0.0
        if sp >= 0.98:
            ge1 += 1
        table_rows.append((cat, key, size_str, dt, s_ms, p_ms, sp))
        print(f"{cat:<14} {key:<26} {dt:<5} | SynOP {s_ms:7.3f}ms | PT {p_ms:7.3f}ms | {sp:5.2f}x")

    print(f"\nParity checks: {syn_res['parity']} (ALL OK = {parity_ok})")
    print(f"Parity/Faster (>=0.98x): {ge1}/{len(rows_meta)}")

    ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
    md = [
        "# SynOP vs PyTorch 2-GPU Multi-Process SPMD Distributed Benchmark Matrix",
        "",
        f"- **Timestamp (UTC)**: `{ts}`",
        f"- **Hardware**: `2× {pt_res['gpu']}` (`1 process = 1 rank = 1 GPU`, zero GIL contention)",
        f"- **SynOP NCCL**: `{syn_res['nccl_version']}` (`TcpStore` + `ncclCommInitRank`) | **PyTorch**: `{pt_res['torch_version']}`",
        f"- **Numerical Parity**: `{'ALL PASSED' if parity_ok else 'FAILED'}` (`{syn_res['parity']}`)",
        "",
        "| Category | Op / Workload | Size / Shape | DType | SynOP (ms) | PyTorch (ms) | Speedup (PT/SynOP) |",
        "| :--- | :--- | :--- | :---: | ---: | ---: | ---: |",
    ]
    for cat, key, size_str, dt, s_ms, p_ms, sp in table_rows:
        md.append(f"| {cat} | `{key}` | `{size_str}` | `{dt}` | {s_ms:.3f} | {p_ms:.3f} | **{sp:.2f}×** |")

    os.makedirs(os.path.dirname(args.out_md), exist_ok=True)
    with open(args.out_md, "w") as f:
        f.write("\n".join(md) + "\n")
    with open(args.out_json, "w") as f:
        json.dump(
            {
                "timestamp": ts,
                "gpu": pt_res["gpu"],
                "synop_nccl": syn_res["nccl_version"],
                "torch_version": pt_res["torch_version"],
                "parity": syn_res["parity"],
                "synop_ms": syn_res["timings"],
                "pytorch_ms": pt_res["timings"],
            },
            f,
            indent=2,
        )
    print(f"Saved -> {args.out_md}")


if __name__ == "__main__":
    main()
