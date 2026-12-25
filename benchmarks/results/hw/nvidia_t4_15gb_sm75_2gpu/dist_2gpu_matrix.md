# SynOP vs PyTorch 2-GPU Multi-Process SPMD Distributed Benchmark Matrix

- **Timestamp (UTC)**: `2026-12-25T00:42:40.966743+00:00`
- **Hardware**: `2× Tesla T4` (`1 process = 1 rank = 1 GPU`, zero GIL contention)
- **SynOP NCCL**: `23207` (`TcpStore` + `ncclCommInitRank`) | **PyTorch**: `2.11.0+cu128`
- **Numerical Parity**: `ALL PASSED` (`{'all_reduce_sum': True, 'all_gather': True, 'reduce_scatter': True, 'all_to_all_v': True, 'send_recv': True}`)

| Category | Op / Workload | Size / Shape | DType | SynOP (ms) | PyTorch (ms) | Speedup (PT/SynOP) |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: |
| Collective | `all_reduce_f32_4mb` | `4 MB` | `F32` | 0.866 | 0.893 | **1.03×** |
| Collective | `all_reduce_f32_32mb` | `32 MB` | `F32` | 6.407 | 6.362 | **0.99×** |
| Collective | `all_reduce_bf16_4mb` | `4 MB` | `BF16` | 0.798 | 0.828 | **1.04×** |
| Collective | `all_reduce_bf16_32mb` | `32 MB` | `BF16` | 6.038 | 6.041 | **1.00×** |
| Collective | `all_reduce_f16_16mb` | `16 MB` | `F16` | 3.037 | 3.058 | **1.01×** |
| Collective | `all_reduce_f64_16mb` | `16 MB` | `F64` | 3.048 | 3.055 | **1.00×** |
| Collective | `all_reduce_i32_16mb` | `16 MB` | `I32` | 3.034 | 3.056 | **1.01×** |
| Collective | `all_reduce_i64_16mb` | `16 MB` | `I64` | 3.043 | 3.053 | **1.00×** |
| Collective | `all_gather_f32_16mb` | `16 MB` | `F32` | 1.616 | 1.635 | **1.01×** |
| Collective | `all_gather_bf16_16mb` | `16 MB` | `BF16` | 1.625 | 1.639 | **1.01×** |
| Collective | `all_gather_f16_16mb` | `16 MB` | `F16` | 1.628 | 1.636 | **1.00×** |
| Collective | `all_gather_fp8_16mb` | `16 MB` | `FP8` | 1.621 | 1.637 | **1.01×** |
| Collective | `all_gather_u8_16mb` | `16 MB` | `U8` | 1.623 | 1.637 | **1.01×** |
| Collective | `reduce_scatter_f32_16mb` | `16 MB` | `F32` | 1.657 | 1.681 | **1.01×** |
| Collective | `reduce_scatter_bf16_16mb` | `16 MB` | `BF16` | 2.019 | 2.132 | **1.06×** |
| Collective | `reduce_scatter_f16_16mb` | `16 MB` | `F16` | 1.670 | 1.764 | **1.06×** |
| Collective | `reduce_scatter_f64_16mb` | `16 MB` | `F64` | 1.687 | 1.781 | **1.06×** |
| Collective | `broadcast_f32_16mb` | `16 MB` | `F32` | 2.862 | 2.863 | **1.00×** |
| Collective | `all_to_all_bf16_16mb` | `16 MB` | `BF16` | 1.425 | 1.469 | **1.03×** |
| Collective/EP | `all_to_all_v_moe_bf16` | `16 MB (65/35)` | `BF16` | 1.666 | 1.727 | **1.04×** |
| Collective/CP | `ring_p2p_bf16_16mb` | `16 MB P2P` | `BF16` | 2.796 | 2.935 | **1.05×** |
| Workload/TP | `tp2_megatron_mlp_bf16` | `2048x4096x2048` | `BF16` | 23.993 | 24.054 | **1.00×** |
| Workload/FSDP2 | `fsdp2_zero3_layer_bf16` | `1024x4096x2048` | `BF16` | 8.195 | 8.341 | **1.02×** |
| Workload/EP | `ep2_moe_a2av_step_bf16` | `A2Av+GEMM+A2Av` | `BF16` | 15.846 | 15.886 | **1.00×** |
| Workload/DDP | `ddp2_coalesced_32mb_bf16` | `GEMM+8x4MB AR` | `BF16` | 8.142 | 8.367 | **1.03×** |
