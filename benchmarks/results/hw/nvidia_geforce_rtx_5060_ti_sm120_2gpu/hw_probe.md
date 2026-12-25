# SynOP NVIDIA Hardware Generation Probe — 2× NVIDIA GeForce RTX 5060 Ti (SM 12.0)

- **Timestamp (UTC)**: `2026-12-25T00:44:22.521947+00:00`
- **GPU**: `2× NVIDIA GeForce RTX 5060 Ti` (`SM 12.0`, `15.5 GiB` VRAM/GPU)
- **SynOP `GpuArchProfile`**: `family=CudaBlackwellWorkstationSm120`, `preferred_fa=fa2_sm120_block_scaled`, `bf16=True`, `cp_async=True`, `tma=True`, `wgmma=False`, `tmem=0B`
- **PyTorch**: `2.11.0+cu128` | **Checks**: `5/5 PASS`

| Check | Status | Details |
| :--- | :---: | :--- |
| `SDPA F32 & F16 (SM75..SM120)` | **PASS** | F32 0.0785ms vs PT 0.1499ms (1.91x, err=1.51e-03) | F16 0.0515ms vs PT 0.0499ms (0.97x, err=4.88e-04) |
| `BF16 SDPA & GEMM (SM80+)` | **PASS** | BF16 SDPA 0.0515ms vs PT 0.0496ms (0.96x, err=3.91e-03) | GEMM 2Kx4Kx4K 1.420ms (48.4 TFLOPS) |
| `FP8 e4m3fn Cast & Roundtrip` | **PASS** | cast F32->FP8(e4m3fn)->F32 ok (0.0775ms, native_fp8=True) |
| `NVFP4 Tensor-Core GEMM (SM100+)` | **PASS** | NVFP4 2Kx4Kx4K 0.207ms (331.2 TFLOPS) |
| `Driver-Level CudaGraph Capture/Replay` | **PASS** | Eager 0.1534ms -> CudaGraph 0.0408ms (3.76x, err=0.00e+00) |

## Interconnect Topology (`nvidia-smi topo -m`)
```text
[4mGPU0	GPU1	CPU Affinity	NUMA Affinity	GPU NUMA ID[0m
GPU0	 X 	NODE	0-47	0		N/A
GPU1	NODE	 X 	0-47	0		N/A

Legend:

  X    = Self
  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)
  NODE = Connection traversing PCIe as well as the interconnect between PCIe Host Bridges within a NUMA node
  PHB  = Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)
  PXB  = Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)
  PIX  = Connection traversing at most a single PCIe bridge
  NV#  = Connection traversing a bonded set of # NVLinks
```
