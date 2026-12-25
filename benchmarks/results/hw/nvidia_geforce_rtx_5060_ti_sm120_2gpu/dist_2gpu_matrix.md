# SynOP vs PyTorch 2-GPU Multi-Process SPMD Distributed Benchmark Matrix

- **Timestamp (UTC)**: `2026-12-25T00:44:56.415702+00:00`
- **Hardware**: `2× NVIDIA GeForce RTX 5060 Ti` (`1 process = 1 rank = 1 GPU`, zero GIL contention)
- **SynOP NCCL**: `23207` (`TcpStore` + `ncclCommInitRank`) | **PyTorch**: `2.11.0+cu128`
- **Numerical Parity**: `ALL PASSED` (`{'all_reduce_sum': True, 'all_gather': True, 'reduce_scatter': True, 'all_to_all_v': True, 'send_recv': True}`)

| Category | Op / Workload | Size / Shape | DType | SynOP (ms) | PyTorch (ms) | Speedup (PT/SynOP) |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: |
| Collective | `all_reduce_f32_4mb` | `4 MB` | `F32` | 1.033 | 1.165 | **1.13×** |
| Collective | `all_reduce_f32_32mb` | `32 MB` | `F32` | 7.946 | 8.551 | **1.08×** |
| Collective | `all_reduce_bf16_4mb` | `4 MB` | `BF16` | 1.039 | 1.176 | **1.13×** |
| Collective | `all_reduce_bf16_32mb` | `32 MB` | `BF16` | 7.891 | 8.770 | **1.11×** |
| Collective | `all_reduce_f16_16mb` | `16 MB` | `F16` | 4.013 | 4.563 | **1.14×** |
| Collective | `all_reduce_f64_16mb` | `16 MB` | `F64` | 3.970 | 5.011 | **1.26×** |
| Collective | `all_reduce_i32_16mb` | `16 MB` | `I32` | 3.937 | 4.370 | **1.11×** |
| Collective | `all_reduce_i64_16mb` | `16 MB` | `I64` | 3.960 | 4.635 | **1.17×** |
| Collective | `all_gather_f32_16mb` | `16 MB` | `F32` | 2.957 | 3.351 | **1.13×** |
| Collective | `all_gather_bf16_16mb` | `16 MB` | `BF16` | 2.996 | 3.350 | **1.12×** |
| Collective | `all_gather_f16_16mb` | `16 MB` | `F16` | 2.998 | 3.384 | **1.13×** |
| Collective | `all_gather_fp8_16mb` | `16 MB` | `FP8` | 2.989 | 3.280 | **1.10×** |
| Collective | `all_gather_u8_16mb` | `16 MB` | `U8` | 2.987 | 3.401 | **1.14×** |
| Collective | `reduce_scatter_f32_16mb` | `16 MB` | `F32` | 3.049 | 3.380 | **1.11×** |
| Collective | `reduce_scatter_bf16_16mb` | `16 MB` | `BF16` | 3.039 | 3.383 | **1.11×** |
| Collective | `reduce_scatter_f16_16mb` | `16 MB` | `F16` | 3.015 | 3.325 | **1.10×** |
| Collective | `reduce_scatter_f64_16mb` | `16 MB` | `F64` | 3.031 | 3.474 | **1.15×** |
| Collective | `broadcast_f32_16mb` | `16 MB` | `F32` | 7.112 | 7.816 | **1.10×** |
| Collective | `all_to_all_bf16_16mb` | `16 MB` | `BF16` | 3.015 | 3.306 | **1.10×** |
| Collective/EP | `all_to_all_v_moe_bf16` | `16 MB (65/35)` | `BF16` | 2.720 | 3.216 | **1.18×** |
| Collective/CP | `ring_p2p_bf16_16mb` | `16 MB P2P` | `BF16` | 5.889 | 6.719 | **1.14×** |
| Workload/TP | `tp2_megatron_mlp_bf16` | `2048x4096x2048` | `BF16` | 3.520 | 3.813 | **1.08×** |
| Workload/FSDP2 | `fsdp2_zero3_layer_bf16` | `1024x4096x2048` | `BF16` | 6.504 | 7.070 | **1.09×** |
| Workload/EP | `ep2_moe_a2av_step_bf16` | `A2Av+GEMM+A2Av` | `BF16` | 9.236 | 7.192 | **0.78×** |
| Workload/DDP | `ddp2_coalesced_32mb_bf16` | `GEMM+8x4MB AR` | `BF16` | 8.104 | 9.271 | **1.14×** |
