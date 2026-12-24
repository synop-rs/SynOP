# SynOP NVIDIA Hardware Generation Probe — 2× NVIDIA A100-SXM4-80GB (SM 8.0)

- **Timestamp (UTC)**: `2026-12-24T15:33:54.797659+00:00`
- **GPU**: `2× NVIDIA A100-SXM4-80GB` (`SM 8.0`, `79.3 GiB` VRAM/GPU)
- **SynOP `GpuArchProfile`**: `family=CudaAmpereDcSm80`, `preferred_fa=fa2_warp_mma`, `bf16=True`, `cp_async=True`, `tma=False`, `wgmma=False`, `tmem=0B`
- **PyTorch**: `2.11.0+cu128` | **Checks**: `4/4 PASS`

| Check | Status | Details |
| :--- | :---: | :--- |
| `SDPA F32 & F16 (SM75..SM120)` | **PASS** | F32 0.0850ms vs PT 0.1240ms (1.46x, err=1.09e-03) | F16 0.0547ms vs PT 0.0462ms (0.84x, err=9.77e-04) |
| `BF16 SDPA & GEMM (SM80+)` | **PASS** | BF16 SDPA 0.0549ms vs PT 0.0462ms (0.84x, err=3.91e-03) | GEMM 2Kx4Kx4K 0.386ms (178.3 TFLOPS) |
| `FP8 e4m3fn Cast & Roundtrip` | **PASS** | cast F32->FP8(e4m3fn)->F32 ok (0.0557ms, native_fp8=False) |
| `Driver-Level CudaGraph Capture/Replay` | **PASS** | Eager 0.1807ms -> CudaGraph 0.1052ms (1.72x, err=0.00e+00) |

## Interconnect Topology (`nvidia-smi topo -m`)
```text
[4mGPU0	GPU1	CPU Affinity	NUMA Affinity	GPU NUMA ID[0m
GPU0	 X 	NV12	0-63	0		N/A
GPU1	NV12	 X 	0-63	0		N/A

Legend:

  X    = Self
  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)
  NODE = Connection traversing PCIe as well as the interconnect between PCIe Host Bridges within a NUMA node
  PHB  = Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)
  PXB  = Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)
  PIX  = Connection traversing at most a single PCIe bridge
  NV#  = Connection traversing a bonded set of # NVLinks
```
