# SynOP Hardware Verification Summary — `2× NVIDIA GeForce RTX 5060 Ti 16GB (Blackwell WS SM 12.0)`

- **Date (UTC)**: `2026-12-25`
- **Hardware**: `2× NVIDIA GeForce RTX 5060 Ti` (`16,311 MiB` GDDR7/GPU, `SM 12.0`, PCIe `NODE`), 48 vCPU (`AMD EPYC 7402P`), 125 GiB RAM
- **Stack**: `CUDA 12.8.93`, `Driver 610.57.04`, `PyTorch 2.11.0+cu128`, `NCCL 2.28.9`
- **Profile**: `CudaBlackwellWorkstationSm120`, `preferred_fa=fa2_sm120_block_scaled`

## Verification Matrix

| Suite | Result | Key Numbers | Report |
| :--- | :---: | :--- | :--- |
| **NVIDIA Gen Probe (`gpu_gen_probe.py`)** | **5/5 PASS** | **Native NVFP4 GEMM 2K×4K×4K `331.2 TFLOPS`** (`0.207 ms`), BF16 GEMM `48.4 TFLOPS`, F32 SDPA **`1.91×`**, **CudaGraph `3.76×`** (`0.1534 → 0.0408 ms`, `err=0.00e+00`) | [hw_probe.md](hw_probe.md) |
| **Blackwell WS SM 12.0 Porting Suite (`gpu_arch_flash_attn_porting_suite`)** | **5/5 PASS** | `Fa2Sm120BlockScaled` (`synop_fa2_sm120_blockscaled_fwd`) `out_err=9.31e-9..5.96e-8`, live SM 12.0 C-ABI `.so` PASS, zero-WGMMA/zero-tcgen05 ISA guard PASS | Rust `synop-serve` |
| **UltraSpeed Decode (`TileRT` + `NVFP4` + `DFlash` + `CudaGraph`)** | **VERIFIED** | **`[M=1 AR]` `808.1 tok/s`** (`1.237 ms/step`, **`2.40×`** vs PyTorch BF16 `336.2 tok/s`), **`[M=8 DFlash]` `798.8 eff tok/s`** (`2.38× vs PT AR`) | `ultraspeed_decode_bench.py` |
| **Single-GPU 117-Row 5-Metric 1:1 Matrix (11 DTypes)** | **117/117 OK** | **VRAM `38/39 <= PT` (97.4%)**, **RAM `35/38 <= PT` (92.1%)**, **GPU `37/39 >= 1.0×`** (`cast_fp8 24.21×`, `knn_3d 20.69×`, `adaln_zero_bwd 10.16×`, `fno2d_bwd 5.32×`, `conformer_conv BF16 5.05×`, `nvfp4_gemm 0.0116 ms`), **CPU `13/38 >= 1.0×`** | [arch_matrix.md](arch_matrix.md) |
| **2× RTX 5060 Ti PCIe 8-DType SPMD Collective & Workload** | **24/25 (>=1.00×)** | 5/5 Parity ALL OK (`all_reduce`, `all_gather`, `reduce_scatter`, `all_to_all_v`, `ring_p2p`, TP/FSDP2/EP/DDP) | [dist_2gpu_matrix.md](dist_2gpu_matrix.md) |
| **Track 2 & 2-GPU `SpmdFSDP2` + DCP + `PipelineParallel1F1B` E2E** | **ALL PASS** | 1,000-step CudaGraph leak `0.00 MB`, 18/18 `loss.backward()` exact parity, `SpmdFSDP2` perm VRAM `0.50×`, DCP `2→1`/`2→4` `err=0.00e+00`, 1F1B loss `3.4923 → 0.2955` | E2E suites |
