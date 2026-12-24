# SynOP Hardware Verification Summary — `2× NVIDIA A100-SXM4-80GB (SM 8.0, NVLink NV12)`

- **Date (UTC)**: `2026-12-24`
- **Hardware**: `2× NVIDIA A100-SXM4-80GB` (SM `8.0`, `81,920 MiB` HBM2e per GPU, **NVLink `NV12`** interconnect), 128 vCPU (`AMD EPYC 7702 64-Core`), 881 GiB RAM
- **Stack**: `CUDA 12.8.93`, `Driver 610.57.04`, `PyTorch 2.11.0+cu128`, `NCCL 2.28.9`
- **Profile**: `CudaAmpereDcSm80`, `preferred_fa=fa2_warp_mma`

## Verification Matrix

| Suite | Result | Key Numbers | Report |
| :--- | :---: | :--- | :--- |
| **NVIDIA Gen Probe (`gpu_gen_probe.py`)** | **4/4 PASS** | BF16 GEMM 2K×4K×4K **`178.3 TFLOPS`** (`0.386 ms`), F32 SDPA **`1.46×`**, CudaGraph **`1.72×`** (`err=0.00e+00`) | [hw_probe.md](hw_probe.md) |
| **Ampere SM 80 FA2 `cp.async` Suite (`gpu_arch_flash_attn_porting_suite`)** | **5/5 PASS** | `Fa2WarpMma` `out_err=1.68e-8..4.47e-8`, C-ABI dlopen `diff=4.47e-8` | Rust suite |
| **UltraSpeed Decode (`TileRT` + `NVFP4` + `DFlash` + `CudaGraph`)** | **VERIFIED** | `[M=1 AR]` **`383.0 tok/s`** (`2.611 ms/step`, **`1.39×`** vs PyTorch BF16 `275.7 tok/s`), **`[M=8 DFlash]` `744.2 eff tok/s`** (`9.406 ms/blk`, **`2.70× vs PT AR`**) | `ultraspeed_decode_bench.py` |
| **Single-GPU 117-Row 5-Metric 1:1 Matrix (11 DTypes)** | **117/117 OK** | **VRAM `37/39 <= PT` (94.9%)**, **RAM `34/38 <= PT` (89.5%)**, **CPU `32/38 >= 1.0×` (84.2%)** (AMD EPYC 128-core: `conformer_bwd 624×`, `elem_add_U8 524×`, `knn_3d 472×`, `adaln_zero_bwd 74×`), **GPU `34/39 >= 1.0×`** (after SM 80 Split-KV: `sam_two_way_attn BF16` **`1.64×`**, `F16` **`1.62×`**, `sam_memory_attn BF16/F16` **`0.94×`**) | [arch_matrix.md](arch_matrix.md) |
| **2× A100 NVLink NV12 8-DType SPMD Collective & Workload** | **25/25 (>=0.99×)** | **`ddp2_coalesced_32mb_bf16` `2.09×`** (`0.347 ms` vs `0.725 ms`), `ring_p2p` **`1.51×`**, `all_reduce_f32_4mb` **`1.24×`**, `all_to_all_v_moe` **`1.22×`**, `reduce_scatter_bf16` **`1.20×`**, 5/5 Parity ALL OK | [dist_2gpu_matrix.md](dist_2gpu_matrix.md) |
| **Track 2 & 2-GPU `SpmdFSDP2` + DCP + `PipelineParallel1F1B` E2E** | **ALL PASS** | 14/14 `loss.backward()` parity, `SpmdFSDP2` perm VRAM `0.50×`, DCP `2→1`/`2→4` `err=0.00e+00`, 1F1B loss converged | E2E suites |

## A100 SM 80 Optimization Landed
- **SM 80 (108-SM) FlashDecoding Split-KV (`launchers.rs`)**: Extended Split-KV dispatch from `sm_arch >= 90` to `(sm_arch == 80 || sm_arch >= 90)`.
  - `sam_two_way_attn BF16`: `0.0555 ms (0.89×)` → **`0.0302 ms (1.64×)`** (**`1.84×`** speedup)
  - `sam_two_way_attn F16`: `0.0553 ms (0.95×)` → **`0.0307 ms (1.62×)`** (**`1.80×`** speedup)
  - `sam_memory_attn BF16/F16`: `0.0463 ms (0.67×)` → **`0.0328 ms (0.94×)`** (**`1.41×`** speedup, VRAM `0.50 MB` vs PT `2.55 MB`)
