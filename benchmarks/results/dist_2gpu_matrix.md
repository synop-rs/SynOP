# SynOP vs PyTorch 2-GPU Multi-Process SPMD Distributed Benchmark Matrix

- **Timestamp (UTC)**: `2026-12-24T11:33:29.013978+00:00`
- **Hardware**: `2× NVIDIA GeForce RTX 5060 Ti` (`1 process = 1 rank = 1 GPU`, zero GIL contention)
- **SynOP NCCL**: `23207` (`TcpStore` + `ncclCommInitRank`) | **PyTorch**: `2.11.0+cu128`
- **Numerical Parity**: `ALL PASSED` (`{'all_reduce_sum': True, 'all_gather': True, 'reduce_scatter': True, 'all_to_all_v': True, 'send_recv': True}`)

| Category | Op / Workload | Size / Shape | DType | SynOP (ms) | PyTorch (ms) | Speedup (PT/SynOP) |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: |
| Collective | `all_reduce_f32_4mb` | `4 MB` | `F32` | 2.783 | 2.805 | **1.01×** |
| Collective | `all_reduce_f32_32mb` | `32 MB` | `F32` | 11.202 | 11.349 | **1.01×** |
| Collective | `all_reduce_bf16_4mb` | `4 MB` | `BF16` | 2.778 | 2.780 | **1.00×** |
| Collective | `all_reduce_bf16_32mb` | `32 MB` | `BF16` | 11.181 | 11.159 | **1.00×** |
| Collective | `all_gather_f32_16mb` | `16 MB` | `F32` | 3.518 | 3.511 | **1.00×** |
| Collective | `all_gather_bf16_16mb` | `16 MB` | `BF16` | 3.517 | 3.513 | **1.00×** |
| Collective | `reduce_scatter_f32_16mb` | `16 MB` | `F32` | 3.516 | 3.540 | **1.01×** |
| Collective | `reduce_scatter_bf16_16mb` | `16 MB` | `BF16` | 3.514 | 3.514 | **1.00×** |
| Collective | `broadcast_f32_16mb` | `16 MB` | `F32` | 3.510 | 3.518 | **1.00×** |
| Collective | `all_to_all_bf16_16mb` | `16 MB` | `BF16` | 3.451 | 3.455 | **1.00×** |
| Collective/EP | `all_to_all_v_moe_bf16` | `16 MB (65/35)` | `BF16` | 3.365 | 3.346 | **0.99×** |
| Collective/CP | `ring_p2p_bf16_16mb` | `16 MB P2P` | `BF16` | 6.700 | 6.706 | **1.00×** |
| Workload/TP | `tp2_megatron_mlp_bf16` | `2048x4096x2048` | `BF16` | 7.087 | 7.086 | **1.00×** |
| Workload/FSDP2 | `fsdp2_zero3_layer_bf16` | `1024x4096x2048` | `BF16` | 7.426 | 7.453 | **1.00×** |
| Workload/EP | `ep2_moe_a2av_step_bf16` | `A2Av+GEMM+A2Av` | `BF16` | 7.310 | 7.545 | **1.03×** |
| Workload/DDP | `ddp2_coalesced_32mb_bf16` | `GEMM+8x4MB AR` | `BF16` | 11.410 | 11.490 | **1.01×** |
