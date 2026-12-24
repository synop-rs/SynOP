# SynOP vs PyTorch 2-GPU Multi-Process SPMD Distributed Benchmark Matrix

- **Timestamp (UTC)**: `2026-12-24T15:34:20.786806+00:00`
- **Hardware**: `2× NVIDIA A100-SXM4-80GB` (`1 process = 1 rank = 1 GPU`, zero GIL contention)
- **SynOP NCCL**: `23207` (`TcpStore` + `ncclCommInitRank`) | **PyTorch**: `2.11.0+cu128`
- **Numerical Parity**: `ALL PASSED` (`{'all_reduce_sum': True, 'all_gather': True, 'reduce_scatter': True, 'all_to_all_v': True, 'send_recv': True}`)

| Category | Op / Workload | Size / Shape | DType | SynOP (ms) | PyTorch (ms) | Speedup (PT/SynOP) |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: |
| Collective | `all_reduce_f32_4mb` | `4 MB` | `F32` | 0.096 | 0.118 | **1.24×** |
| Collective | `all_reduce_f32_32mb` | `32 MB` | `F32` | 0.270 | 0.285 | **1.05×** |
| Collective | `all_reduce_bf16_4mb` | `4 MB` | `BF16` | 0.098 | 0.115 | **1.17×** |
| Collective | `all_reduce_bf16_32mb` | `32 MB` | `BF16` | 0.270 | 0.281 | **1.04×** |
| Collective | `all_reduce_f16_16mb` | `16 MB` | `F16` | 0.166 | 0.188 | **1.14×** |
| Collective | `all_reduce_f64_16mb` | `16 MB` | `F64` | 0.170 | 0.190 | **1.12×** |
| Collective | `all_reduce_i32_16mb` | `16 MB` | `I32` | 0.166 | 0.184 | **1.11×** |
| Collective | `all_reduce_i64_16mb` | `16 MB` | `I64` | 0.165 | 0.177 | **1.07×** |
| Collective | `all_gather_f32_16mb` | `16 MB` | `F32` | 0.129 | 0.141 | **1.09×** |
| Collective | `all_gather_bf16_16mb` | `16 MB` | `BF16` | 0.128 | 0.141 | **1.10×** |
| Collective | `all_gather_f16_16mb` | `16 MB` | `F16` | 0.129 | 0.141 | **1.10×** |
| Collective | `all_gather_fp8_16mb` | `16 MB` | `FP8` | 0.128 | 0.136 | **1.06×** |
| Collective | `all_gather_u8_16mb` | `16 MB` | `U8` | 0.128 | 0.136 | **1.06×** |
| Collective | `reduce_scatter_f32_16mb` | `16 MB` | `F32` | 0.119 | 0.136 | **1.14×** |
| Collective | `reduce_scatter_bf16_16mb` | `16 MB` | `BF16` | 0.114 | 0.138 | **1.20×** |
| Collective | `reduce_scatter_f16_16mb` | `16 MB` | `F16` | 0.114 | 0.134 | **1.18×** |
| Collective | `reduce_scatter_f64_16mb` | `16 MB` | `F64` | 0.123 | 0.134 | **1.10×** |
| Collective | `broadcast_f32_16mb` | `16 MB` | `F32` | 0.115 | 0.132 | **1.15×** |
| Collective | `all_to_all_bf16_16mb` | `16 MB` | `BF16` | 0.122 | 0.142 | **1.16×** |
| Collective/EP | `all_to_all_v_moe_bf16` | `16 MB (65/35)` | `BF16` | 0.111 | 0.135 | **1.22×** |
| Collective/CP | `ring_p2p_bf16_16mb` | `16 MB P2P` | `BF16` | 0.157 | 0.237 | **1.51×** |
| Workload/TP | `tp2_megatron_mlp_bf16` | `2048x4096x2048` | `BF16` | 0.592 | 0.597 | **1.01×** |
| Workload/FSDP2 | `fsdp2_zero3_layer_bf16` | `1024x4096x2048` | `BF16` | 0.351 | 0.348 | **0.99×** |
| Workload/EP | `ep2_moe_a2av_step_bf16` | `A2Av+GEMM+A2Av` | `BF16` | 0.448 | 0.458 | **1.02×** |
| Workload/DDP | `ddp2_coalesced_32mb_bf16` | `GEMM+8x4MB AR` | `BF16` | 0.347 | 0.725 | **2.09×** |
