"""Final SM 120 (2x RTX 5060 Ti) E2E Verification Suite:
1. Real 2-GPU Multi-Process `SpmdFSDP2` Training Loop (`0.5x` permanent param VRAM + AllGather +
   ReduceScatter + convergence) + Distributed Sharded Checkpoint (`save_sharded_checkpoint` on 2-GPU
   -> `load_sharded_checkpoint` resharded into 1-GPU consolidated & 4-rank sharded with 0.00e+00 error).
2. Real 2-GPU `PipelineParallel1F1B` Multi-Step Training Convergence (Stage 0 on `cuda:0` <->
   Stage 1 on `cuda:1`, 4 microbatches/step, 20 steps).
3. GPU-native CUDA backward parity & latency for `mhc_sinkhorn_residual_bwd`, `dino_koleo_loss_bwd`,
   and `moe_swiglu_ffn_bwd` vs `torch.autograd.grad` on `RTX 5060 Ti`.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import shutil
import socket
import statistics
import tempfile
import time
import torch
import torch.nn.functional as F
import synop
import synop.dist as sdist
import synop.functional as SF


def _to_s(t: torch.Tensor, device: str = "cuda:0") -> synop.Tensor:
    return synop.from_dlpack(t.detach().contiguous().cuda() if "cuda" in device else t.detach().contiguous().cpu())


def _to_t(t: synop.Tensor) -> torch.Tensor:
    return torch.from_dlpack(t).cpu()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# ============================================================================
# 1. Real 2-GPU SpmdFSDP2 Training + Distributed Sharded Checkpoint (DCP)
# ============================================================================

def _fsdp2_dcp_worker(rank: int, world_size: int, port: int, ckpt_dir: str, out_q: mp.Queue) -> None:
    import traceback
    import synop
    import synop.dist as sdist
    import synop.functional as SF

    try:
        os.environ.update(
            RANK=str(rank),
            LOCAL_RANK=str(rank),
            WORLD_SIZE=str(world_size),
            MASTER_ADDR="127.0.0.1",
            MASTER_PORT=str(port),
        )
        pg = sdist.init_process_group("nccl", group_name="fsdp2_dcp_e2e")
        dev = pg.device

        # Full model weights [64, 64] and [64, 32] (numel divisible by 2)
        torch.manual_seed(42)
        w_true = torch.randn(64, 32) * 0.25
        w1_init = synop.from_dlpack((torch.randn(64, 64) * 0.1).contiguous())
        w2_init = synop.from_dlpack((torch.randn(64, 32) * 0.1).contiguous())

        fsdp = sdist.SpmdFSDP2([w1_init, w2_init], group=pg)
        full_bytes = (64 * 64 + 64 * 32) * 4
        perm_bytes = fsdp.permanent_bytes()
        assert perm_bytes == full_bytes // world_size, f"Expected 0.5x VRAM, got {perm_bytes} vs {full_bytes}"

        # Per-rank local data
        torch.manual_seed(1000 + rank)
        bx = _to_s(torch.randn(32, 64), dev)
        by = _to_s(torch.from_dlpack(bx).cpu() @ w_true, dev)

        lr = 0.5
        losses = []
        for _step in range(40):
            # 1. Async AllGather full weights from local 1/2 shards
            w1_full, h1 = fsdp.all_gather_async(0)
            w2_full, h2 = fsdp.all_gather_async(1)
            h1.wait_on_compute()
            h2.wait_on_compute()

            p1 = synop.nn.Parameter(w1_full, requires_grad=True)
            p2 = synop.nn.Parameter(w2_full, requires_grad=True)
            with synop.tape(device=dev):
                pred = SF.matmul(SF.gelu(SF.matmul(bx, p1)), p2)
                loss = SF.mse_loss(pred, by)
                loss.backward()
            losses.append(float(loss.item()))

            # 2. Async ReduceScatter full grads -> 1/2 local grad shards
            g1_sh, hg1 = fsdp.reduce_scatter_async(0, p1.grad.reshape([64 * 64]), op="avg")
            g2_sh, hg2 = fsdp.reduce_scatter_async(1, p2.grad.reshape([64 * 32]), op="avg")
            hg1.wait_on_compute()
            hg2.wait_on_compute()

            # 3. Sharded SGD update directly on 1/2 local parameter shards
            fsdp.shards[0] = fsdp.shards[0] - g1_sh * lr
            fsdp.shards[1] = fsdp.shards[1] - g2_sh * lr

        pg.synchronize()

        # 4. Save Distributed Sharded Checkpoint in parallel across both GPUs
        sdist.save_sharded_checkpoint(
            ckpt_dir,
            {
                "w1": (fsdp.shards[0], [64, 64], "f32"),
                "w2": (fsdp.shards[1], [64, 32], "f32"),
            },
            group=pg,
        )

        # Gather final full w1 on rank 0 to compare with consolidated DCP load
        w1_final, hf = fsdp.all_gather_async(0)
        hf.wait()
        w1_ref = w1_final.to("cpu").tolist() if rank == 0 else []

        sdist.barrier()
        sdist.destroy_process_group()
        out_q.put(("ok", rank, perm_bytes, full_bytes, losses[0], losses[-1], w1_ref))
    except BaseException:
        out_q.put(("err", rank, traceback.format_exc()))
        raise


def test_1_fsdp2_and_sharded_checkpoint():
    ckpt_dir = tempfile.mkdtemp(prefix="synop_dcp_")
    try:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        port = _free_port()
        procs = [ctx.Process(target=_fsdp2_dcp_worker, args=(r, 2, port, ckpt_dir, q)) for r in range(2)]
        for p in procs:
            p.start()
        msgs = []
        deadline = time.time() + 45.0
        while len(msgs) < 2 and time.time() < deadline:
            try:
                msgs.append(q.get(timeout=0.1))
            except Exception:
                pass
            for p in procs:
                if not p.is_alive() and p.exitcode not in (None, 0):
                    for o in procs:
                        if o.is_alive():
                            o.terminate()
                    raise RuntimeError(f"FSDP2 worker failed: {msgs}")
        for p in procs:
            p.join(timeout=10.0)
        for m in msgs:
            if m[0] == "err":
                raise RuntimeError(f"Rank {m[1]} error:\n{m[2]}")
        res = sorted(msgs, key=lambda r: r[1])
        _, _, perm_b, full_b, l0_s, l0_e, w1_ref = res[0]
        _, _, _, _, l1_s, l1_e, _ = res[1]

        # Verify DCP reshard load: 2-GPU -> 1-GPU consolidated AND 2-GPU -> 4-rank resharded
        loaded_1gpu = sdist.load_sharded_checkpoint(ckpt_dir, target_world_size=1, target_rank=0, device="cuda:0")
        w1_1gpu = loaded_1gpu["w1"].to("cpu").reshape([64 * 64]).tolist()
        max_err_1gpu = max(abs(a - b) for a, b in zip(w1_ref, w1_1gpu))

        shards_4 = [
            sdist.load_sharded_checkpoint(ckpt_dir, target_world_size=4, target_rank=r, device="cpu")["w1"].tolist()
            for r in range(4)
        ]
        rejoined_4 = [v for sh in shards_4 for v in sh]
        max_err_4rank = max(abs(a - b) for a, b in zip(w1_ref, rejoined_4))

        print(
            f"[1. 2-GPU SpmdFSDP2 + DCP Reshard] perm_VRAM={perm_b}/{full_b}B (0.50x) | "
            f"R0 loss {l0_s:.4f} -> {l0_e:.4f} | R1 loss {l1_s:.4f} -> {l1_e:.4f} | "
            f"DCP 2->1 err={max_err_1gpu:.2e}, 2->4 err={max_err_4rank:.2e}"
        )
        assert l0_e < l0_s * 0.5 and l1_e < l1_s * 0.5
        assert max_err_1gpu == 0.0 and max_err_4rank == 0.0
    finally:
        shutil.rmtree(ckpt_dir, ignore_errors=True)


# ============================================================================
# 2. Real 2-GPU PipelineParallel1F1B Multi-Step Convergence (cuda:0 -> cuda:1)
# ============================================================================

def test_2_pipeline_parallel_1f1b_2gpu():
    torch.manual_seed(77)

    class Stage(synop.nn.Module):
        def __init__(self, in_d: int, out_d: int, act: bool):
            super().__init__()
            self.w = synop.nn.Parameter(synop.from_dlpack((torch.randn(in_d, out_d) * 0.15).contiguous()))
            self.act = act

        def forward(self, x):
            h = SF.matmul(x, self.w)
            return SF.gelu(h) if self.act else h

    s0 = Stage(32, 32, act=True)
    s1 = Stage(32, 16, act=False)
    pp = sdist.PipelineParallel1F1B([s0, s1], device_ids=[0, 1])

    w_true = torch.randn(32, 16) * 0.3
    mb_x = [synop.from_dlpack(torch.randn(16, 32).contiguous()) for _ in range(4)]
    mb_y = [synop.from_dlpack((torch.from_dlpack(x) @ w_true).contiguous()) for x in mb_x]

    opt0 = synop.optim.AdamW(s0.parameters(), lr=3e-2, weight_decay=0.0)
    opt1 = synop.optim.AdamW(s1.parameters(), lr=3e-2, weight_decay=0.0)

    losses = []
    peak_inflight = 0
    for _ in range(20):
        loss_val, peak_inflight = pp.forward_backward_step(mb_x, mb_y, SF.mse_loss)
        with synop.analysis_engine(device="cuda:0"):
            opt0.step()
        with synop.analysis_engine(device="cuda:1"):
            opt1.step()
        losses.append(loss_val)

    print(
        f"[2. 2-GPU PipelineParallel1F1B] 20 steps x 4 microbatches (cuda:0 -> cuda:1) | "
        f"loss {losses[0]:.4f} -> {losses[-1]:.4f} | peak_in_flight={peak_inflight}"
    )
    assert losses[-1] < losses[0] * 0.35, f"PP 1F1B did not converge: {losses[0]} -> {losses[-1]}"


# ============================================================================
# 3. GPU-Native CUDA Backward Parity & Latency (mHC, KoLeo, MoE SwiGLU)
# ============================================================================

def test_3_gpu_native_bwd_parity_and_perf():
    torch.manual_seed(99)
    dev = "cuda:0"
    print("[3. GPU-Native CUDA Backward Kernels Parity & Latency (RTX 5060 Ti)]")

    def bench(fn, warmup=5, iters=20):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return statistics.median(ts)

    # 3a. mhc_sinkhorn_residual_bwd
    xs = (torch.randn(512, 4, 256) * 0.3).requires_grad_(True)
    hr = (torch.randn(4, 4) * 0.3).requires_grad_(True)
    H = torch.exp(hr)
    for _ in range(5):
        H = H / H.sum(dim=1, keepdim=True)
        H = H / H.sum(dim=0, keepdim=True)
    ys = torch.einsum("ij,njd->nid", H, xs)
    go_s = torch.randn_like(ys)
    dxs_r, dhr_r = torch.autograd.grad(ys, (xs, hr), go_s)
    s_go, s_xs, s_hr = _to_s(go_s, dev), _to_s(xs, dev), _to_s(hr, dev)
    dxs, dhr = synop.mhc_sinkhorn_residual_bwd(s_go, s_xs, s_hr, 5)
    torch.testing.assert_close(_to_t(dxs), dxs_r, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(_to_t(dhr), dhr_r, atol=2e-3, rtol=2e-3)
    mhc_ms = bench(lambda: synop.mhc_sinkhorn_residual_bwd(s_go, s_xs, s_hr, 5))
    print(f"  - mhc_sinkhorn_residual_bwd (N512,M4,D256): PASSED | GPU {mhc_ms:.4f} ms")

    # 3b. dino_koleo_loss_bwd
    xk = (torch.randn(256, 384) * 0.5).requires_grad_(True)
    un = F.normalize(xk, p=2, dim=-1, eps=1e-6)
    dots = un @ un.t() - torch.eye(256) * 1e9
    max_d, _ = dots.max(dim=-1)
    lk = -torch.log(torch.sqrt((2.0 - 2.0 * max_d).clamp_min(0.0)) + 1e-4).mean()
    (dxk_r,) = torch.autograd.grad(lk, (xk,))
    s_xk = _to_s(xk, dev)
    l_s, dxk = synop.dino_koleo_loss_bwd(s_xk, 1e-4)
    assert abs(l_s - lk.item()) < 1e-3
    torch.testing.assert_close(_to_t(dxk), dxk_r, atol=2e-3, rtol=2e-3)
    koleo_ms = bench(lambda: synop.dino_koleo_loss_bwd(s_xk, 1e-4))
    print(f"  - dino_koleo_loss_bwd (N256,D384):          PASSED | GPU {koleo_ms:.4f} ms")

    # 3c. moe_swiglu_ffn_bwd
    xm = (torch.randn(64, 128) * 0.2).requires_grad_(True)
    wg = (torch.randn(8, 256, 128) * 0.1).requires_grad_(True)
    wu = (torch.randn(8, 256, 128) * 0.1).requires_grad_(True)
    wd = (torch.randn(8, 128, 256) * 0.1).requires_grad_(True)
    tw = torch.softmax(torch.randn(64, 2), dim=-1).detach().requires_grad_(True)
    tids = torch.randint(0, 8, (64, 2), dtype=torch.int32)
    ym = torch.zeros_like(xm)
    for tok in range(64):
        for ki in range(2):
            ei = int(tids[tok, ki].item())
            h = F.silu(xm[tok] @ wg[ei].t()) * (xm[tok] @ wu[ei].t())
            ym[tok] = ym[tok] + tw[tok, ki] * (h @ wd[ei].t())
    go_m = torch.randn_like(ym)
    dxm_r, dwg_r, dwu_r, dwd_r, dtw_r = torch.autograd.grad(ym, (xm, wg, wu, wd, tw), go_m)
    s_gom, s_xm, s_wg, s_wu, s_wd, s_tw, s_tids = (
        _to_s(go_m, dev), _to_s(xm, dev), _to_s(wg, dev), _to_s(wu, dev),
        _to_s(wd, dev), _to_s(tw, dev), _to_s(tids, dev),
    )
    dxm, dwg, dwu, dwd, dtw = synop.moe_swiglu_ffn_bwd(s_gom, s_xm, s_wg, s_wu, s_wd, s_tw, s_tids)
    torch.testing.assert_close(_to_t(dxm), dxm_r, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(_to_t(dwg), dwg_r, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(_to_t(dwu), dwu_r, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(_to_t(dwd), dwd_r, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(_to_t(dtw), dtw_r, atol=3e-3, rtol=3e-3)
    moe_ms = bench(lambda: synop.moe_swiglu_ffn_bwd(s_gom, s_xm, s_wg, s_wu, s_wd, s_tw, s_tids))
    print(f"  - moe_swiglu_ffn_bwd (T64,D128,I256,E8,K2): PASSED | GPU {moe_ms:.4f} ms")


if __name__ == "__main__":
    test_1_fsdp2_and_sharded_checkpoint()
    test_2_pipeline_parallel_1f1b_2gpu()
    test_3_gpu_native_bwd_parity_and_perf()
    print("\nALL 3 FINAL SM 120 E2E & GPU-NATIVE BWD TESTS PASSED!")
