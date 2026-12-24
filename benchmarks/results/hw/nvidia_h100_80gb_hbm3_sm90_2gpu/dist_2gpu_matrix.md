# SynOP vs PyTorch 2-GPU Multi-Process SPMD Distributed Benchmark Matrix

- **Timestamp (UTC)**: `2026-12-24T12:56:40.467222+00:00`
- **Hardware**: `2× NVIDIA H100 80GB HBM3` (`1 process = 1 rank = 1 GPU`, zero GIL contention)
- **SynOP NCCL**: `23207` (`TcpStore` + `ncclCommInitRank`) | **PyTorch**: `2.11.0+cu128`
- **Numerical Parity**: `ALL PASSED` (`{'all_reduce_sum': True, 'all_gather': True, 'reduce_scatter': True, 'all_to_all_v': True, 'send_recv': True}`)

| Category | Op / Workload | Size / Shape | DType | SynOP (ms) | PyTorch (ms) | Speedup (PT/SynOP) |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: |
| Collective | `all_reduce_f32_4mb` | `4 MB` | `F32` | 0.079 | 0.084 | **1.06×** |
| Collective | `all_reduce_f32_32mb` | `32 MB` | `F32` | 0.365 | 0.372 | **1.02×** |
| Collective | `all_reduce_bf16_4mb` | `4 MB` | `BF16` | 0.078 | 0.082 | **1.05×** |
| Collective | `all_reduce_bf16_32mb` | `32 MB` | `BF16` | 0.365 | 0.369 | **1.01×** |
| Collective | `all_reduce_f16_16mb` | `16 MB` | `F16` | 0.200 | 0.207 | **1.03×** |
| Collective | `all_reduce_f64_16mb` | `16 MB` | `F64` | 0.198 | 0.208 | **1.05×** |
| Collective | `all_reduce_i32_16mb` | `16 MB` | `I32` | 0.199 | 0.205 | **1.03×** |
| Collective | `all_reduce_i64_16mb` | `16 MB` | `I64` | 0.199 | 0.205 | **1.03×** |
| Collective | `all_gather_f32_16mb` | `16 MB` | `F32` | 0.133 | 0.139 | **1.04×** |
| Collective | `all_gather_bf16_16mb` | `16 MB` | `BF16` | 0.133 | 0.136 | **1.02×** |
| Collective | `all_gather_f16_16mb` | `16 MB` | `F16` | 0.133 | 0.136 | **1.03×** |
| Collective | `all_gather_fp8_16mb` | `16 MB` | `FP8` | 0.132 | 0.136 | **1.03×** |
| Collective | `all_gather_u8_16mb` | `16 MB` | `U8` | 0.133 | 0.136 | **1.02×** |
| Collective | `reduce_scatter_f32_16mb` | `16 MB` | `F32` | 0.135 | 0.139 | **1.03×** |
| Collective | `reduce_scatter_bf16_16mb` | `16 MB` | `BF16` | 0.134 | 0.138 | **1.03×** |
| Collective | `reduce_scatter_f16_16mb` | `16 MB` | `F16` | 0.134 | 0.140 | **1.04×** |
| Collective | `reduce_scatter_f64_16mb` | `16 MB` | `F64` | 0.134 | 0.141 | **1.05×** |
| Collective | `broadcast_f32_16mb` | `16 MB` | `F32` | 0.167 | 0.172 | **1.03×** |
| Collective | `all_to_all_bf16_16mb` | `16 MB` | `BF16` | 0.141 | 0.153 | **1.08×** |
| Collective/EP | `all_to_all_v_moe_bf16` | `16 MB (65/35)` | `BF16` | 0.135 | 0.143 | **1.06×** |
| Collective/CP | `ring_p2p_bf16_16mb` | `16 MB P2P` | `BF16` | 0.244 | 0.287 | **1.17×** |
| Workload/TP | `tp2_megatron_mlp_bf16` | `2048x4096x2048` | `BF16` | 0.217 | 0.228 | **1.05×** |
| Workload/FSDP2 | `fsdp2_zero3_layer_bf16` | `1024x4096x2048` | `BF16` | 0.290 | 0.286 | **0.99×** |
| Workload/EP | `ep2_moe_a2av_step_bf16` | `A2Av+GEMM+A2Av` | `BF16` | 0.347 | 0.346 | **1.00×** |
| Workload/DDP | `ddp2_coalesced_32mb_bf16` | `GEMM+8x4MB AR` | `BF16` | 0.380 | 0.554 | **1.46×** |
