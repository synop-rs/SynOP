# SynOP Hardware Verification Summary — `2× NVIDIA Tesla T4 15GB (Turing SM 7.5, PCIe PIX)`

- **Date (UTC)**: `2026-12-25`
- **Hardware**: `2× NVIDIA Tesla T4` (SM `7.5`, `15,360 MiB` GDDR6 per GPU, PCIe `PIX`), 56 vCPU (`Intel Xeon E5-2680 v4`), 125 GiB RAM
- **Stack**: `CUDA 12.8.93`, `Driver 595.112.07`, `PyTorch 2.11.0+cu128`, `NCCL 2.28.9`
- **Profile**: `CudaTuringSm75`, `preferred_fa=fa1_tiled`

## Verification Matrix

| Suite | Result | Key Numbers | Report |
| :--- | :---: | :--- | :--- |
| **NVIDIA Gen Probe (`gpu_gen_probe.py`)** | **3/3 PASS** | `CudaTuringSm75` / `fa1_tiled`, F32 & F16 SDPA parity (`err=7.15e-7 / 1.95e-3`), FP8 roundtrip OK, **CudaGraph `1.39×`** (`0.2535 → 0.1823 ms`, `err=0.00e+00`) | [hw_probe.md](hw_probe.md) |
| **Turing SM 7.5 FA1 Porting Suite (`gpu_arch_flash_attn_porting_suite`)** | **5/5 PASS** | `Fa1Tiled` (`synop_fa1_tiled_smem_fwd`) `out_err=9.31e-9..5.96e-8`, C-ABI dlopen `.so` on live SM 7.5 `CUstream` PASS, multi-arch PTX PASS | Rust `synop-serve` |
| **UltraSpeed Decode (`TileRT` + `NVFP4` + `DFlash` + `CudaGraph`)** | **VERIFIED** | **`[M=1 AR]` `281.9 tok/s`** (`3.547 ms/step`, **`1.57×`** vs PyTorch BF16 `179.4 tok/s`), **`[M=8 DFlash]` `289.5 eff tok/s`** (`1.61× vs PT AR`) | `ultraspeed_decode_bench.py` |
| **Single-GPU 117-Row 5-Metric 1:1 Matrix (11 DTypes)** | **117/117 OK** | **100% coverage on Turing SM 7.5** (`cast_fp8 9.64×`, `knn_3d 6.20×`, `ctc_loss_bwd 3.92×`, `fno2d_bwd 2.73×`, `rfft_to_c64 2.11×`, `nvfp4_gemm 0.215 ms`), **GPU `27/39 >= 1.0×`**, **VRAM `33/39 <= PT`**, **RAM `33/38 <= PT`**, **CPU `15/38 >= 1.0×`** | [arch_matrix.md](arch_matrix.md) |
| **2× Tesla T4 PCIe PIX 8-DType SPMD Collective & Workload** | **25/25 (>=0.99×)** | **`24/25 >= 1.00×`** (`reduce_scatter BF16/F16/F64 1.06×`, `ring_p2p 1.05×`, `all_to_all_v_moe 1.04×`, `ddp2_coalesced_32mb 1.03×`, `fsdp2_zero3 1.02×`), 5/5 Parity ALL OK | [dist_2gpu_matrix.md](dist_2gpu_matrix.md) |
| **Track 2 & 2-GPU `SpmdFSDP2` + DCP + `PipelineParallel1F1B` E2E** | **ALL PASS** | 14/14 `loss.backward()` parity, `SpmdFSDP2` perm VRAM `0.50×`, DCP `2→1`/`2→4` `err=0.00e+00`, 1F1B converged | E2E suites |
