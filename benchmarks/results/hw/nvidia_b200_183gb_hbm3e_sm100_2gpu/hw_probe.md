# SynOP NVIDIA Hardware Generation Probe — 2× NVIDIA B200 (SM 10.0)

- **Timestamp (UTC)**: `2026-12-24T15:13:01.663455+00:00`
- **GPU**: `2× NVIDIA B200` (`SM 10.0`, `178.3 GiB` VRAM/GPU)
- **SynOP `GpuArchProfile`**: `family=CudaBlackwellDcSm100`, `preferred_fa=fa4_blackwell_tcgen05_tmem`, `bf16=True`, `cp_async=True`, `tma=True`, `wgmma=False`, `tmem=262144B`
- **PyTorch**: `2.11.0+cu128` | **Checks**: `5/5 PASS`

| Check | Status | Details |
| :--- | :---: | :--- |
| `SDPA F32 & F16 (SM75..SM120)` | **PASS** | F32 0.0542ms vs PT 0.0611ms (1.13x, err=1.08e-03) | F16 0.0318ms vs PT 0.0256ms (0.81x, err=9.77e-04) |
| `BF16 SDPA & GEMM (SM80+)` | **PASS** | BF16 SDPA 0.0318ms vs PT 0.0259ms (0.81x, err=3.91e-03) | GEMM 2Kx4Kx4K 0.055ms (1255.7 TFLOPS) |
| `FP8 e4m3fn Cast & Roundtrip` | **PASS** | cast F32->FP8(e4m3fn)->F32 ok (0.0255ms, native_fp8=True) |
| `NVFP4 Tensor-Core GEMM (SM100+)` | **PASS** | NVFP4 2Kx4Kx4K 0.032ms (2117.0 TFLOPS) |
| `Driver-Level CudaGraph Capture/Replay` | **PASS** | Eager 0.1130ms -> CudaGraph 0.0740ms (1.53x, err=0.00e+00) |

## Interconnect Topology (`nvidia-smi topo -m`)
```text
[4mGPU0	GPU1	CPU Affinity	NUMA Affinity	GPU NUMA ID[0m
GPU0	 X 	NV18	48-95,144-191	1		N/A
GPU1	NV18	 X 	48-95,144-191	1		N/A

Legend:

  X    = Self
  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)
  NODE = Connection traversing PCIe as well as the interconnect between PCIe Host Bridges within a NUMA node
  PHB  = Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)
  PXB  = Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)
  PIX  = Connection traversing at most a single PCIe bridge
  NV#  = Connection traversing a bonded set of # NVLinks
```
