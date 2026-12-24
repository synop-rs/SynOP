# SynOP Hardware Verification Summary — `2× NVIDIA H100 80GB HBM3 (SM 9.0, NVLink NV6)`

- **Date (UTC)**: `2026-12-24`
- **Hardware**: `2× NVIDIA H100 80GB HBM3` (SM `9.0`, `80 GiB` HBM3 per GPU, **NVLink `NV6`** interconnect), 64 vCPU, 503 GiB RAM
- **Stack**: `CUDA 12.8`, `Driver 620.70.06`, `PyTorch 2.11.0+cu128`, `NCCL 2.28.9`
- **Profile**: `CudaHopperSm90`, `preferred_fa=fa3_hopper_wgmma_tma`, `compute_90a` + `-DSYNOP_HAS_WGMMA=1`

## Verification Matrix

| Suite | Result | Key Numbers | Report |
| :--- | :---: | :--- | :--- |
| **NVIDIA Gen Probe (`gpu_gen_probe.py`)** | **4/4 PASS** | BF16 GEMM 2K×4K×4K **`734.9 TFLOPS`** (`0.094 ms`), F32 SDPA **`1.26×`**, CudaGraph **`2.24×`** (`err=0.00e+00`) | [hw_probe.md](hw_probe.md) |
| **Hopper SM 90a FA3 WGMMA & FP8 (`gpu_arch_flash_attn_porting_suite`)** | **5/5 PASS** | FA3 2WG-WGMMA BF16 **`74.47 TFLOPS`** (`out_err=1.3e-4..3.4e-4`), cuBLASLt FP8-E4M3 **`1,484.5 TFLOPS`** (`0.046 ms`) | Rust suite |
| **Single-GPU 117-Row 5-Metric Matrix (11 DTypes)** | **117/117 OK** | **`37/39 >= 1.0×`** vs PyTorch (`rfft_to_c64` **`2.15×`**, `adaln_zero_bwd` **`11.25×`**, `cast_fp8` **`47.41×`**); `nvfp4_gemm` SM<100 GPU dequant+BF16 TC **`0.0217 ms`** | [arch_matrix.md](arch_matrix.md) |
| **Track 2 E2E (CudaGraph, Checkpoint, 14 Ext-Arch Bwd)** | **ALL PASS** | 24-op CudaGraph **`0.0876 ms`** vs PT `0.1118 ms` (**`1.28×`**); **14/14** `loss.backward()` exact parity | `test_track2_e2e.py` |
| **2× H100 NVLink NV6 8-DType SPMD Collective & Workload** | **25/25 (>=0.98×)** | `ddp2_coalesced_32mb_bf16` **`1.46×`** (`0.380ms` vs `0.554ms`), `ring_p2p` **`1.17×`**, `all_to_all` **`1.08×`**, `all_reduce_32mb` **`0.365ms`** (`1.02×`) | [dist_2gpu_matrix.md](dist_2gpu_matrix.md) |
| **2× H100 `SpmdFSDP2` + DCP Reshard + `PipelineParallel1F1B`** | **ALL PASS** | `SpmdFSDP2` perm VRAM `0.50×`, DCP `2→1` & `2→4` **`0.00e+00` err**; `PipelineParallel1F1B` loss `3.4923 → 0.2955` | `test_sm120_final_e2e.py` |
| **2× H100 `SpmdProcessGroup.split` (`ncclCommSplit`) + `SpmdPipeline1F1B`** | **PASS** | `new_subgroups_by_mesh((1,2))` exact `all_reduce`; 2-stage NVLink 1F1B loss `2.0788 → 0.2847` | Live 2× H100 test |

## Resource & SM 90 Optimizations Landed on H100

1. **`nvfp4_gemm` SM < 100 GPU Fallback**: `GPU:RuntimeError` → **`0.0217 ms` (`0.25 MB` VRAM, `117/117 OK`)** via `synop_dequant_fp4_to_bf16` + cuBLASLt BF16 Tensor Core GEMM.
2. **Native `cufftExecR2C` Zero-Scratch**: `rfft_to_c64` `0.0112 ms (0.87×)` → **`0.0052 ms (2.15× vs PyTorch)`**, 0 intermediate VRAM.
3. **16-Step Chunked Checkpointing (`gla_bwd` / `gated_deltanet_bwd`)**: `gla_bwd` VRAM **`16.00 MB → 1.00 MB` (`16×` reduction)** with exact `loss.backward()` parity.
4. **Compile-Time `template <int DT>` Delta Sequence Kernels**: `gla BF16` `0.2941 ms → 0.1601 ms` (**`1.84×`**), `gated_deltanet BF16` `0.2684 ms → 0.1288 ms` (**`2.08×`**), `kimi_delta_attn BF16` `0.3136 ms → 0.1720 ms` (**`1.82×`**).
5. **CPU Zero-Copy + `std::thread::scope` Parallelism**: `adaln_zero_bwd F32` RAM **`38.92 MB → 12.00 MB` (`3.24×` reduction)** and CPU **`14.68 ms → 0.93 ms` (`15.8×` faster)**; `gated_deltanet`/`kimi_delta_attn` CPU **`1.8×–2.2×` faster**.

## Known Remaining SM 90 Gap
- `sam_memory_attn` BF16/F16 (`B=2, H=8, Sq=256, Sk=1024, D=64`): `0.0301 ms` vs PyTorch `0.0195 ms` (`0.65×`/`0.68×`) — 64 CTA blocks under-utilize H100's 132 SMs; Split-KV / FlashDecoding over `Sk` will close this ~10 µs gap.
