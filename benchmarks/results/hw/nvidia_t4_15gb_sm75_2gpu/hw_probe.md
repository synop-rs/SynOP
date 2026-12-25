# SynOP NVIDIA Hardware Generation Probe — 2× Tesla T4 (SM 7.5)

- **Timestamp (UTC)**: `2026-12-25T00:41:57.802859+00:00`
- **GPU**: `2× Tesla T4` (`SM 7.5`, `14.6 GiB` VRAM/GPU)
- **SynOP `GpuArchProfile`**: `family=CudaTuringSm75`, `preferred_fa=fa1_tiled`, `bf16=False`, `cp_async=False`, `tma=False`, `wgmma=False`, `tmem=0B`
- **PyTorch**: `2.11.0+cu128` | **Checks**: `3/3 PASS`

| Check | Status | Details |
| :--- | :---: | :--- |
| `SDPA F32 & F16 (SM75..SM120)` | **PASS** | F32 0.9583ms vs PT 0.6027ms (0.63x, err=7.15e-07) | F16 1.1239ms vs PT 0.1832ms (0.16x, err=1.95e-03) |
| `FP8 e4m3fn Cast & Roundtrip` | **PASS** | cast F32->FP8(e4m3fn)->F32 ok (0.3186ms, native_fp8=False) |
| `Driver-Level CudaGraph Capture/Replay` | **PASS** | Eager 0.2535ms -> CudaGraph 0.1823ms (1.39x, err=0.00e+00) |

## Interconnect Topology (`nvidia-smi topo -m`)
```text
[4mGPU0	GPU1	CPU Affinity	NUMA Affinity	GPU NUMA ID[0m
GPU0	 X 	PIX	0-13,28-41	0		N/A
GPU1	PIX	 X 	0-13,28-41	0		N/A

Legend:

  X    = Self
  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)
  NODE = Connection traversing PCIe as well as the interconnect between PCIe Host Bridges within a NUMA node
  PHB  = Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)
  PXB  = Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)
  PIX  = Connection traversing at most a single PCIe bridge
  NV#  = Connection traversing a bonded set of # NVLinks
```
