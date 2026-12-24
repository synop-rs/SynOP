# SynOP vs PyTorch 2-GPU Multi-Process SPMD Distributed Benchmark Matrix

- **Timestamp (UTC)**: `2026-12-24T12:02:10.767715+00:00`
- **Hardware**: `2× NVIDIA GeForce RTX 5060 Ti` (`1 process = 1 rank = 1 GPU`, zero GIL contention)
- **SynOP NCCL**: `23207` (`TcpStore` + `ncclCommInitRank`) | **PyTorch**: `2.11.0+cu128`
- **Numerical Parity**: `ALL PASSED` (`{'all_reduce_sum': True, 'all_gather': True, 'reduce_scatter': True, 'all_to_all_v': True, 'send_recv': True}`)

| Category | Op / Workload | Size / Shape | DType | SynOP (ms) | PyTorch (ms) | Speedup (PT/SynOP) |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: |
| Collective | `all_reduce_f32_4mb` | `4 MB` | `F32` | 0.597 | 0.639 | **1.07×** |
| Collective | `all_reduce_f32_32mb` | `32 MB` | `F32` | 4.626 | 4.719 | **1.02×** |
| Collective | `all_reduce_bf16_4mb` | `4 MB` | `BF16` | 0.600 | 0.614 | **1.02×** |
| Collective | `all_reduce_bf16_32mb` | `32 MB` | `BF16` | 4.843 | 4.584 | **0.95×** |
| Collective | `all_reduce_f16_16mb` | `16 MB` | `F16` | 2.321 | 2.303 | **0.99×** |
| Collective | `all_reduce_f64_16mb` | `16 MB` | `F64` | 2.310 | 2.542 | **1.10×** |
| Collective | `all_reduce_i32_16mb` | `16 MB` | `I32` | 2.318 | 2.375 | **1.02×** |
| Collective | `all_reduce_i64_16mb` | `16 MB` | `I64` | 2.316 | 2.485 | **1.07×** |
| Collective | `all_gather_f32_16mb` | `16 MB` | `F32` | 1.328 | 1.340 | **1.01×** |
| Collective | `all_gather_bf16_16mb` | `16 MB` | `BF16` | 1.334 | 1.352 | **1.01×** |
| Collective | `all_gather_f16_16mb` | `16 MB` | `F16` | 1.329 | 1.337 | **1.01×** |
| Collective | `all_gather_fp8_16mb` | `16 MB` | `FP8` | 1.329 | 1.347 | **1.01×** |
| Collective | `all_gather_u8_16mb` | `16 MB` | `U8` | 1.331 | 1.352 | **1.02×** |
| Collective | `reduce_scatter_f32_16mb` | `16 MB` | `F32` | 1.336 | 1.364 | **1.02×** |
| Collective | `reduce_scatter_bf16_16mb` | `16 MB` | `BF16` | 1.339 | 1.341 | **1.00×** |
| Collective | `reduce_scatter_f16_16mb` | `16 MB` | `F16` | 1.326 | 1.341 | **1.01×** |
| Collective | `reduce_scatter_f64_16mb` | `16 MB` | `F64` | 1.339 | 1.386 | **1.03×** |
| Collective | `broadcast_f32_16mb` | `16 MB` | `F32` | 1.331 | 1.345 | **1.01×** |
| Collective | `all_to_all_bf16_16mb` | `16 MB` | `BF16` | 1.250 | 1.280 | **1.02×** |
| Collective/EP | `all_to_all_v_moe_bf16` | `16 MB (65/35)` | `BF16` | 1.224 | 1.254 | **1.02×** |
| Collective/CP | `ring_p2p_bf16_16mb` | `16 MB P2P` | `BF16` | 2.249 | 2.323 | **1.03×** |
| Workload/TP | `tp2_megatron_mlp_bf16` | `2048x4096x2048` | `BF16` | 2.692 | 2.699 | **1.00×** |
| Workload/FSDP2 | `fsdp2_zero3_layer_bf16` | `1024x4096x2048` | `BF16` | 3.047 | 3.060 | **1.00×** |
| Workload/EP | `ep2_moe_a2av_step_bf16` | `A2Av+GEMM+A2Av` | `BF16` | 3.240 | 3.269 | **1.01×** |
| Workload/DDP | `ddp2_coalesced_32mb_bf16` | `GEMM+8x4MB AR` | `BF16` | 4.849 | 4.866 | **1.00×** |
