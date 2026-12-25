# SynOP NVIDIA Hardware Generation Probe — 2× Tesla V100-SXM2-32GB (SM 7.0)

- **Timestamp (UTC)**: `2026-12-25T00:18:41.699047+00:00`
- **GPU**: `2× Tesla V100-SXM2-32GB` (`SM 7.0`, `31.7 GiB` VRAM/GPU)
- **SynOP `GpuArchProfile`**: `family=CudaVoltaSm70`, `preferred_fa=fa1_tiled`, `bf16=False`, `cp_async=False`, `tma=False`, `wgmma=False`, `tmem=0B`
- **PyTorch**: `2.11.0+cu128` | **Checks**: `2/3 PASS`

| Check | Status | Details |
| :--- | :---: | :--- |
| `SDPA F32 & F16 (SM75..SM120)` | **FAIL** | AcceleratorError: CUDA error: no kernel image is available for execution on the device
Search for `cudaErrorNoKernelImageForDevice' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.
CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.
For debugging consider passing CUDA_LAUNCH_BLOCKING=1
Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.
 |
| `FP8 e4m3fn Cast & Roundtrip` | **PASS** | cast F32->FP8(e4m3fn)->F32 ok (0.0569ms, native_fp8=False) |
| `Driver-Level CudaGraph Capture/Replay` | **PASS** | Eager 0.1447ms -> CudaGraph 0.0786ms (1.84x, err=0.00e+00) |

## Interconnect Topology (`nvidia-smi topo -m`)
```text
[4mGPU0	GPU1	CPU Affinity	NUMA Affinity	GPU NUMA ID[0m
GPU0	 X 	NV2	0-15,32-47	0		N/A
GPU1	NV2	 X 	0-15,32-47	0		N/A

Legend:

  X    = Self
  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)
  NODE = Connection traversing PCIe as well as the interconnect between PCIe Host Bridges within a NUMA node
  PHB  = Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)
  PXB  = Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)
  PIX  = Connection traversing at most a single PCIe bridge
  NV#  = Connection traversing a bonded set of # NVLinks
```
