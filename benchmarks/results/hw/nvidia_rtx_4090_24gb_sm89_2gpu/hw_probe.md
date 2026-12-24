# SynOP NVIDIA Hardware Generation Probe — 2× NVIDIA GeForce RTX 4090 (SM 8.9)

- **Timestamp (UTC)**: `2026-12-24T23:46:26.167555+00:00`
- **GPU**: `2× NVIDIA GeForce RTX 4090` (`SM 8.9`, `23.6 GiB` VRAM/GPU)
- **SynOP `GpuArchProfile`**: `family=CudaAdaSm89`, `preferred_fa=fa2_warp_mma`, `bf16=True`, `cp_async=True`, `tma=False`, `wgmma=False`, `tmem=0B`
- **PyTorch**: `2.11.0+cu128` | **Checks**: `4/4 PASS`

| Check | Status | Details |
| :--- | :---: | :--- |
| `SDPA F32 & F16 (SM75..SM120)` | **PASS** | F32 0.0644ms vs PT 0.0908ms (1.41x, err=1.22e-03) | F16 0.0505ms vs PT 0.0392ms (0.78x, err=4.88e-04) |
| `BF16 SDPA & GEMM (SM80+)` | **PASS** | BF16 SDPA 0.0362ms vs PT 0.0396ms (1.09x, err=7.81e-03) | GEMM 2Kx4Kx4K 0.502ms (136.8 TFLOPS) |
| `FP8 e4m3fn Cast & Roundtrip` | **PASS** | cast F32->FP8(e4m3fn)->F32 ok (0.0354ms, native_fp8=True) |
| `Driver-Level CudaGraph Capture/Replay` | **PASS** | Eager 0.1380ms -> CudaGraph 0.0454ms (3.04x, err=0.00e+00) |

## Interconnect Topology (`nvidia-smi topo -m`)
```text
[4mGPU0	GPU1	CPU Affinity	NUMA Affinity	GPU NUMA ID[0m
GPU0	 X 	NODE	0-127	0		N/A
GPU1	NODE	 X 	0-127	0		N/A

Legend:

  X    = Self
  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)
  NODE = Connection traversing PCIe as well as the interconnect between PCIe Host Bridges within a NUMA node
  PHB  = Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)
  PXB  = Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)
  PIX  = Connection traversing at most a single PCIe bridge
  NV#  = Connection traversing a bonded set of # NVLinks
```
