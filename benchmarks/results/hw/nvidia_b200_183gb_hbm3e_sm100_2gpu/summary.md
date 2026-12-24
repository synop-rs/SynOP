# SynOP Hardware Verification Summary — `2× NVIDIA B200 183GB HBM3e (SM 10.0, NVLink NV18)`

- **Date (UTC)**: `2026-12-24`
- **Hardware**: `2× NVIDIA B200 183GB HBM3e` (SM `10.0`, `183,359 MiB` HBM3e per GPU, **NVLink `NV18`** interconnect), 192 vCPU (`Intel Xeon Platinum 8559C`), 1.9 TiB RAM
- **Stack**: `CUDA 12.8.93`, `Driver 595.91.07`, `PyTorch 2.11.0+cu128`, `NCCL 2.28.9`
- **Profile**: `CudaBlackwellDcSm100`, `preferred_fa=fa4_blackwell_tcgen05_tmem`, `compute_100a` (`tcgen05=true`)

## Verification Matrix

| Suite | Result | Key Numbers | Report |
| :--- | :---: | :--- | :--- |
| **NVIDIA Gen Probe (`gpu_gen_probe.py`)** | **5/5 PASS** | BF16 GEMM 2K×4K×4K **`1,255.7 TFLOPS`** (`0.055 ms`), **Native NVFP4 Tensor-Core GEMM 2K×4K×4K `2,117.0 TFLOPS`** (`0.032 ms`), F32 SDPA **`1.13×`**, CudaGraph **`1.53×`** (`err=0.00e+00`) | [hw_probe.md](hw_probe.md) |
| **Blackwell SM 100a FA4 `tcgen05`+`TMEM` & FP8/NVFP4 (`gpu_arch_flash_attn_porting_suite`)** | **5/5 PASS** | FA4 `tcgen05+TMEM` Native BF16-IO **`57.84 TFLOPS`** (`out_err=1.01e-4..1.95e-4`), cuBLASLt FP8-E4M3 **`3,059.4 TFLOPS`** (`0.045 ms`), **cuBLASLt NVFP4 (`Vec16Ue4m3`, `max_err=0e0`) `4,778.9 TFLOPS`** (`0.029 ms` @ 4K³) | Rust suite |
| **UltraSpeed Decode (`TileRT` + `NVFP4` + `DFlash` + `CudaGraph`)** | **VERIFIED** | `[M=1 AR]` **`1,510.7~1,646.2 tok/s`** (`0.608~0.662 ms/step`) vs PyTorch BF16 `647.6~684.7 tok/s` (**`2.21×~2.54×`**); **`[M=8 DFlash]` `2,384.5 eff tok/s`** (`2.936 ms/blk`, **`3.48× vs PT AR`**) | `ultraspeed_decode_bench.py` |
| **Single-GPU 117-Row 5-Metric 1:1 Matrix (11 DTypes)** | **117/117 OK** | **VRAM `37/39 <= PT` (94.9%)**, **RAM `36/38 <= PT` (94.7%)**, **GPU `34/39 >= 1.0×`** (`adaln_zero_bwd BF16` `31.59×`, `cast_fp8` `44.65×`, `nvfp4_gemm` `0.0097 ms`, `causal_conv3d_bwd` `8.49×`, `fno2d_bwd` `7.02×`), **CPU `10/38 >= 1.0×`** (`knn_3d` `5.42×`, `elem_add_U8` `4.04×`, `elem_add_F64` `2.33×`) | [arch_matrix.md](arch_matrix.md) |
| **Track 2 E2E (CudaGraph, Checkpoint, 14 Ext-Arch Bwd)** | **ALL PASS** | 24-op CudaGraph **`0.1233 ms`** (`1.29× vs eager`, `0.98× vs PT`), `checkpoint` exact parity, **14/14** `loss.backward()` exact parity | `test_track2_e2e.py` |
| **2× B200 NVLink NV18 8-DType SPMD Collective & Workload** | **22/25 (>=0.98×)** | **`ddp2_coalesced_32mb_bf16` `3.11×`** (`0.114 ms` vs `0.356 ms`), `ring_p2p` **`1.27×`**, `all_reduce_f32_4mb` **`1.25×`**, `all_reduce_bf16_32mb` **`0.099 ms`** (`1.01×`), 5/5 Parity ALL OK | [dist_2gpu_matrix.md](dist_2gpu_matrix.md) |
| **2× B200 `SpmdFSDP2` + DCP Reshard + `PipelineParallel1F1B`** | **ALL PASS** | `SpmdFSDP2` perm VRAM `0.50×`, DCP `2→1` & `2→4` **`0.00e+00` err**; `PipelineParallel1F1B` loss `3.4923 → 0.2955` | `test_sm120_final_e2e.py` |

## B200 SM 10.0 Optimizations Landed
1. **TileRT NVFP4 Zero-Spill Register-Only Dequant (`tilert_decode.cu` + `tilert_cuda.rs`)**:
   - Replaced 7-way `if/else` + `ldexpf` + `__constant__` LUT (warp constant-cache serialization) with 100% register-only IEEE-754 bit-cast E2M1 & UE4M3 decoders and per-token L2-resident CTAs (`126 MB` B200 L2 cache).
   - `[M=1 AR]` improved **`4.583 ms (218.2 tok/s) → 0.608~0.662 ms (1,510.7~1,646.2 tok/s)`** (**`7.5×`** speedup, **`2.21×~2.54× vs PyTorch BF16`**).
   - `[M=8 DFlash]` improved **`14.439 ms (484.8 eff tok/s) → 2.936 ms (2,384.5 eff tok/s)`** (**`4.9×`** speedup, **`3.48× vs PyTorch AR`**).

## Remaining Notes on B200
- **Short-Sequence BF16/F16 SDPA (`flex_attention`, `sam_memory_attn`)**: On B200's 148 SMs, 2-kernel Split-KV adds ~2–3 µs launch overhead vs PyTorch cuDNN/FA4 (`0.0155 ms` vs `0.0136~0.0145 ms`, `0.76×~0.95×`); single-pass SM 100a FA4 `tcgen05` tuning for `S <= 1024` will bring B200 single-GPU matrix to `39/39 >= 1.0×`.
