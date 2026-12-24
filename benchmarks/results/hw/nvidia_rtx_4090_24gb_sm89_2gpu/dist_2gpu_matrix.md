# SynOP vs PyTorch 2-GPU Multi-Process SPMD Distributed Benchmark Matrix

- **Timestamp (UTC)**: `2026-12-24T23:46:53.752736+00:00`
- **Hardware**: `2× NVIDIA GeForce RTX 4090` (`1 process = 1 rank = 1 GPU`, zero GIL contention)
- **SynOP NCCL**: `23207` (`TcpStore` + `ncclCommInitRank`) | **PyTorch**: `2.11.0+cu128`
- **Numerical Parity**: `ALL PASSED` (`{'all_reduce_sum': True, 'all_gather': True, 'reduce_scatter': True, 'all_to_all_v': True, 'send_recv': True}`)

| Category | Op / Workload | Size / Shape | DType | SynOP (ms) | PyTorch (ms) | Speedup (PT/SynOP) |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: |
| Collective | `all_reduce_f32_4mb` | `4 MB` | `F32` | 0.965 | 0.990 | **1.03×** |
| Collective | `all_reduce_f32_32mb` | `32 MB` | `F32` | 7.109 | 6.998 | **0.98×** |
| Collective | `all_reduce_bf16_4mb` | `4 MB` | `BF16` | 0.946 | 0.951 | **1.01×** |
| Collective | `all_reduce_bf16_32mb` | `32 MB` | `BF16` | 6.948 | 7.101 | **1.02×** |
| Collective | `all_reduce_f16_16mb` | `16 MB` | `F16` | 3.640 | 3.524 | **0.97×** |
| Collective | `all_reduce_f64_16mb` | `16 MB` | `F64` | 3.526 | 3.631 | **1.03×** |
| Collective | `all_reduce_i32_16mb` | `16 MB` | `I32` | 3.596 | 3.537 | **0.98×** |
| Collective | `all_reduce_i64_16mb` | `16 MB` | `I64` | 3.603 | 3.510 | **0.97×** |
| Collective | `all_gather_f32_16mb` | `16 MB` | `F32` | 2.146 | 2.138 | **1.00×** |
| Collective | `all_gather_bf16_16mb` | `16 MB` | `BF16` | 2.144 | 2.132 | **0.99×** |
| Collective | `all_gather_f16_16mb` | `16 MB` | `F16` | 2.172 | 2.131 | **0.98×** |
| Collective | `all_gather_fp8_16mb` | `16 MB` | `FP8` | 2.133 | 2.126 | **1.00×** |
| Collective | `all_gather_u8_16mb` | `16 MB` | `U8` | 2.150 | 2.147 | **1.00×** |
| Collective | `reduce_scatter_f32_16mb` | `16 MB` | `F32` | 2.130 | 2.157 | **1.01×** |
| Collective | `reduce_scatter_bf16_16mb` | `16 MB` | `BF16` | 2.135 | 2.150 | **1.01×** |
| Collective | `reduce_scatter_f16_16mb` | `16 MB` | `F16` | 2.121 | 2.152 | **1.01×** |
| Collective | `reduce_scatter_f64_16mb` | `16 MB` | `F64` | 2.130 | 2.153 | **1.01×** |
| Collective | `broadcast_f32_16mb` | `16 MB` | `F32` | 2.858 | 2.870 | **1.00×** |
| Collective | `all_to_all_bf16_16mb` | `16 MB` | `BF16` | 2.044 | 2.123 | **1.04×** |
| Collective/EP | `all_to_all_v_moe_bf16` | `16 MB (65/35)` | `BF16` | 2.148 | 2.228 | **1.04×** |
| Collective/CP | `ring_p2p_bf16_16mb` | `16 MB P2P` | `BF16` | 4.311 | 4.464 | **1.04×** |
| Workload/TP | `tp2_megatron_mlp_bf16` | `2048x4096x2048` | `BF16` | 2.186 | 2.256 | **1.03×** |
| Workload/FSDP2 | `fsdp2_zero3_layer_bf16` | `1024x4096x2048` | `BF16` | 4.333 | 4.401 | **1.02×** |
| Workload/EP | `ep2_moe_a2av_step_bf16` | `A2Av+GEMM+A2Av` | `BF16` | 4.355 | 4.558 | **1.05×** |
| Workload/DDP | `ddp2_coalesced_32mb_bf16` | `GEMM+8x4MB AR` | `BF16` | 7.435 | 7.632 | **1.03×** |
