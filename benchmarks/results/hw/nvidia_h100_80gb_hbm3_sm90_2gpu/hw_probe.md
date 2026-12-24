# SynOP NVIDIA Hardware Generation Probe — 2× NVIDIA H100 80GB HBM3 (SM 9.0)

- **Timestamp (UTC)**: `2026-12-24T12:54:05.150116+00:00`
- **GPU**: `2× NVIDIA H100 80GB HBM3` (`SM 9.0`, `79.2 GiB` VRAM/GPU)
- **SynOP `GpuArchProfile`**: `family=CudaHopperSm90`, `preferred_fa=fa3_hopper_wgmma_tma`, `bf16=True`, `cp_async=True`, `tma=True`, `wgmma=True`, `tmem=0B`
- **PyTorch**: `2.11.0+cu128` | **Checks**: `4/4 PASS`

| Check | Status | Details |
| :--- | :---: | :--- |
| `SDPA F32 & F16 (SM75..SM120)` | **PASS** | F32 0.0564ms vs PT 0.0709ms (1.26x, err=1.08e-03) | F16 0.0356ms vs PT 0.0286ms (0.80x, err=4.88e-04) |
| `BF16 SDPA & GEMM (SM80+)` | **PASS** | BF16 SDPA 0.0360ms vs PT 0.0285ms (0.79x, err=3.91e-03) | GEMM 2Kx4Kx4K 0.094ms (734.9 TFLOPS) |
| `FP8 e4m3fn Cast & Roundtrip` | **PASS** | cast F32->FP8(e4m3fn)->F32 ok (0.0259ms, native_fp8=True) |
| `Driver-Level CudaGraph Capture/Replay` | **PASS** | Eager 0.1258ms -> CudaGraph 0.0562ms (2.24x, err=0.00e+00) |

## Interconnect Topology (`nvidia-smi topo -m`)
```text
[4mGPU0	GPU1	NIC0	NIC1	NIC2	NIC3	CPU Affinity	NUMA Affinity	GPU NUMA ID[0m
GPU0	 X 	NV6	SYS	SYS	SYS	SYS	16-31,48-63	1		N/A
GPU1	NV6	 X 	SYS	SYS	SYS	SYS	16-31,48-63	1		N/A
NIC0	SYS	SYS	 X 	PIX	NODE	NODE				
NIC1	SYS	SYS	PIX	 X 	NODE	NODE				
NIC2	SYS	SYS	NODE	NODE	 X 	PIX				
NIC3	SYS	SYS	NODE	NODE	PIX	 X 				

Legend:

  X    = Self
  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)
  NODE = Connection traversing PCIe as well as the interconnect between PCIe Host Bridges within a NUMA node
  PHB  = Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)
  PXB  = Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)
  PIX  = Connection traversing at most a single PCIe bridge
  NV#  = Connection traversing a bonded set of # NVLinks

NIC Legend:

  NIC0: mlx5_0
  NIC1: mlx5_1
  NIC2: mlx5_2
  NIC3: mlx5_3
```
