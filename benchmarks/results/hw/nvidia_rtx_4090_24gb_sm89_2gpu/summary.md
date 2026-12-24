# SynOP Hardware Verification Summary — `2× NVIDIA GeForce RTX 4090 24GB (Ada Lovelace SM 8.9)`

- **Date (UTC)**: `2026-12-24`
- **Hardware**: `2× NVIDIA GeForce RTX 4090` (SM `8.9`, `24,564 MiB` GDDR6X per GPU, `128` SMs, PCIe `NODE`), 128 vCPU (`AMD EPYC 7B13 64-Core`), 503 GiB RAM
- **Stack**: `CUDA 12.8.93`, `Driver 620.70.06`, `PyTorch 2.11.0+cu128`, `NCCL 2.28.9`
- **Profile**: `CudaAdaSm89`, `preferred_fa=fa2_warp_mma`, `native_fp8=True`

## Verification Matrix

| Suite | Result | Key Numbers | Report |
| :--- | :---: | :--- | :--- |
| **NVIDIA Gen Probe (`gpu_gen_probe.py`)** | **4/4 PASS** | BF16 GEMM 2K×4K×4K **`136.8 TFLOPS`** (`0.502 ms`), F32 SDPA **`1.41×`**, BF16 SDPA **`1.09×`**, FP8 native **`True`**, **CudaGraph `3.04×`** (`0.1380 → 0.0454 ms`, `err=0.00e+00`) | [hw_probe.md](hw_probe.md) |
| **Ada SM 8.9 FA2 `cp.async` & FP8 Suite (`gpu_arch_flash_attn_porting_suite`)** | **5/5 PASS** | `Fa2WarpMma` `out_err=1.68e-8..4.47e-8`, C-ABI dlopen `diff=4.47e-8` | Rust suite |
| **UltraSpeed Decode (`TileRT` + `NVFP4` + `DFlash` + `CudaGraph`)** | **VERIFIED** | **`[M=1 AR]` `1,691.1 tok/s`** (`0.591 ms/step`, **`4.67×`** vs PyTorch BF16 `362.3 tok/s`), **`[M=8 DFlash]` `2,393.3 eff tok/s`** (`2.925 ms/blk`, **`6.61× vs PT AR`**) | `ultraspeed_decode_bench.py` |
| **Single-GPU 117-Row 5-Metric 1:1 Matrix (11 DTypes)** | **117/117 OK** | **GPU `39/39 >= 1.0×` (100% PERFECT!)** (`cast_fp8 39.84×`, `knn_3d 20.14×`, `adaln_zero_bwd 13.25×`, `causal_conv3d_bwd 8.33×`, `sam_two_way_attn BF16 2.75×`, `sam_memory_attn BF16 1.40×`), **VRAM `36/39 <= PT` (92.3%)**, **RAM `35/38 <= PT` (92.1%)**, **CPU `16/38 >= 1.0×` (42.1%)** | [arch_matrix.md](arch_matrix.md) |
| **2× RTX 4090 PCIe 8-DType SPMD Collective & Workload** | **23/25 (>=0.98×)** | 4대 워크로드 전원 추월: `ep2_moe_a2av` **`1.05×`**, `tp2_megatron_mlp` **`1.03×`**, `ddp2_coalesced_32mb` **`1.03×`**, `fsdp2_zero3` **`1.02×`**, `ring_p2p` **`1.04×`**, 5/5 Parity ALL OK | [dist_2gpu_matrix.md](dist_2gpu_matrix.md) |
| **Track 2 & 2-GPU `SpmdFSDP2` + DCP + `PipelineParallel1F1B` E2E** | **ALL PASS** | 14/14 `loss.backward()` exact parity, `SpmdFSDP2` perm VRAM `0.50×`, DCP `2→1`/`2→4` `err=0.00e+00`, 1F1B loss converged | E2E suites |

## Ada SM 8.9 Optimization Landed
- **SM 8.9 (128-SM) FlashDecoding Split-KV (`launchers.rs`)**: Extended Split-KV dispatch to `(sm_arch == 80 || sm_arch >= 89)` so Ada Lovelace (RTX 4090 128 SMs / L40S 142 SMs) saturates all SMs.
  - `sam_memory_attn BF16`: `0.0295 ms (0.77×)` → **`0.0171 ms (1.40×)`** (VRAM `0.50 MB` vs PT `4.58 MB` = **9.2× reduction**)
  - `sam_memory_attn F16`: `0.0295 ms (0.79×)` → **`0.0173 ms (1.31×)`** (VRAM `0.50 MB` vs PT `4.58 MB` = **9.2× reduction**)
  - `sam_two_way_attn BF16/F16`: **`2.75×` / `2.59×`** → RTX 4090 single-GPU matrix reaches **`39/39 >= 1.0× (100%)`**.
