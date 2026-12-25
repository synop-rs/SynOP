# SynOP Hardware Verification Summary — `2× Tesla V100-SXM2-32GB (Volta SM 7.0, NVLink NV2) + Intel Xeon Gold 6130`

- **Date (UTC)**: `2026-12-25`
- **Hardware**: `2× Tesla V100-SXM2-32GB` (SM `7.0`, `32,768 MiB` HBM2 per GPU, **NVLink `NV2`**), 64 vCPU (`Intel Xeon Gold 6130 @ 2.10GHz`, AVX2+FMA+F16C+AVX-512), 376 GiB RAM
- **Stack**: `CUDA 12.8.93`, `Driver 580.178.04`, `PyTorch 2.11.0+cu128` (note: PyTorch 2.11+cu128 dropped SM 7.0 binaries; **SynOP runs natively on SM 7.0 via NVRTC runtime JIT!**)
- **Profile**: `CudaVoltaSm70`, `preferred_fa=fa1_tiled`

## Verification Matrix

| Suite | Result | Key Numbers | Report |
| :--- | :---: | :--- | :--- |
| **Volta SM 7.0 FA1 Porting Suite (`gpu_arch_flash_attn_porting_suite`)** | **5/5 PASS** | `Fa1Tiled` (`synop_fa1_tiled_smem_fwd`) `out_err=1.68e-8..2.98e-8`, C-ABI dlopen `.so` on live SM 7.0 `CUstream` PASS, multi-arch PTX PASS | Rust `synop-serve` |
| **NVIDIA Gen Probe (`gpu_gen_probe.py`)** | **SynOP PASS** | `CudaVoltaSm70` / `fa1_tiled`, FP8 cast roundtrip `0.0569 ms`, **CudaGraph `1.84×`** (`0.1447 → 0.0786 ms`, `err=0.00e+00`); PyTorch CUDA 2.11+cu128 lacks SM 7.0 kernel image | [hw_probe.md](hw_probe.md) |
| **Single-GPU 117-Row Matrix (V100 SM 7.0 + Xeon 6130 CPU)** | **111/111 SynOP V100 OK** | **All SynOP V100 kernels (including BF16, `nsa`/`hca`/`csa`, `nvfp4_gemm 0.0984 ms`, `rfft_to_c64 2.80×`) ran cleanly on SM 7.0** (remaining 6 rows failed only inside PyTorch input setup due to PT 2.11 dropping SM 7.0); **Xeon 6130 RAM `35/37 <= PT` (94.6%)**, **CPU `12/37 >= 1.0×`** (`adaln_zero_bwd F32 2.66×`, `knn_3d 2.05×`, `elem_add_U8 1.63×`, `elem_add_I64 1.15×`, `conformer_conv BF16 1.13×`) | [arch_matrix.md](arch_matrix.md) |

## Volta SM 7.0 & Intel Xeon Optimizations Landed
1. **Volta SM 7.0 `nsa`/`hca`/`csa` BF16 Guard (`ssm_flex_cuda.rs`)**: Added `sm_arch >= 80` guard to `synop_fa2_flex_bf16` (`mma.sync`), fixing `nsa_attention`, `hca_attention`, and `csa_attention` BF16 on SM 7.0 (`0.1224 / 0.0852 / 0.0849 ms`).
2. **Intel Xeon AVX2+FMA BLIS 6×16 GEMM BF16/F16 CPU FlashAttention-2 (`ops.rs` + `cpu.rs`)**:
   - `flex_attention BF16`: `79.05 ms` → **`13.42 ms` (`5.89×` speedup)**, RAM `1.00 / 12.68 MB`
   - `sam_memory_attn BF16`: `91.05 ms` → **`23.07 ms` (`3.95×` speedup)**, RAM `0.59 / 3.49 MB`
   - `sam_two_way_attn BF16`: `38.18 ms` → **`7.74 ms` (`4.93×` speedup)**, RAM `2.06 / 2.06 MB`
3. **Cross-Language CPU Thread Control + Idle `Condvar` Park (`cpu_pool.rs`)**:
   - Added `SYNOP_NUM_THREADS` env support, `Condvar` 0%-CPU idle park, and runtime `set_num_threads` / `get_num_threads` across **Rust, Python (`synop.set_num_threads`), C-FFI (`synop_set_num_threads`), and Node.js (`setNumThreads`)**.
