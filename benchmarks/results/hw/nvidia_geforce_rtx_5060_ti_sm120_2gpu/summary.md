# SynOP Hardware Verification Summary — `2× NVIDIA GeForce RTX 5060 Ti` (`SM 120`)

- **Date (UTC)**: `2026-12-24`
- **Hardware**: `2× NVIDIA GeForce RTX 5060 Ti` (`16 GiB` VRAM/GPU, `SM 120`, PCIe interconnect)
- **PyTorch Baseline**: `2.11.0+cu128`
- **Detailed Matrices**:
  - Single-GPU 117-Row × 11-DType 5-Metric Matrix: [`../../arch_matrix_full.md`](../../arch_matrix_full.md) (**`117/117 OK (100%)`**, **`39/39 >= 1.0× (100%)`**)
  - Multi-GPU 25-Row × 8-DType SPMD NCCL Matrix: [`../../dist_2gpu_matrix.md`](../../dist_2gpu_matrix.md) (**`5/5 Parity`**, **`24/25 >= 0.98×`**)

## 1. SM 120 Blackwell `NVFP4` vs `BF16` Large LLM Projection Scaling (`K=4096, N=4096`)

| `M` | `BF16` Latency | `BF16` TFLOPS | `NVFP4` Latency | `NVFP4` TFLOPS | Speedup (`BF16 / NVFP4`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `128` | `0.203 ms` | `21.1` | `0.032 ms` | `134.1` | **`6.35×`** |
| `512` | `0.394 ms` | `43.7` | `0.070 ms` | `244.2` | **`5.60×`** |
| `1024` | `0.771 ms` | `44.6` | `0.120 ms` | `286.8` | **`6.44×`** |
| `4096` | `2.763 ms` | `49.7` | `0.390 ms` | `352.0` | **`7.07×`** |

## 2. Driver-Level `CudaGraph`, `checkpoint`, and End-to-End Autograd (`18/18`)

| Verification Suite | Measured Result | Status |
| :--- | :--- | :---: |
| **`synop.CudaGraph` (24-op decode MLP)** | Eager `0.1824 ms` → **`0.0617 ms` (`2.96×`)** vs PyTorch `CUDAGraph` `0.0713 ms` (**`1.16×`**) | **PASS** |
| **1,000-step `CudaGraph` VRAM Leak Stress** | `1000` replays in `43.06 ms` (`0.0431 ms/replay`), VRAM delta **`0.00 MB`** | **PASS** |
| **`synop.checkpoint` (arbitrary block)** | Exact gradient parity (`dx, dw1, dw2 <= 1e-5`) | **PASS** |
| **18 Extended Arch Ops (`loss.backward()`)** | All `18/18` match `torch.autograd.grad` on CUDA | **PASS** |
| **GPU-Native CUDA Backward Kernels** | `mhc_sinkhorn_residual_bwd` `0.1736 ms`, `dino_koleo_loss_bwd` `0.3837 ms`, `moe_swiglu_ffn_bwd` `1.6257 ms` | **PASS** |

## 3. Multi-GPU (`2× RTX 5060 Ti`) Distributed Training & Checkpoint E2E

| Distributed Mode | Measured Result | Status |
| :--- | :--- | :---: |
| **`SpmdDDP` (`2 processes × 1 GPU`, 32 steps)** | R0 `6.7662 → 0.6827`, R1 `6.7616 → 0.7321`, max weight drift **`0.00e+00`** | **PASS** |
| **`SpmdFSDP2` (`2 processes × 1 GPU`, 40 steps)** | Permanent param VRAM **`0.50×`**, R0 `4.1283 → 0.4655`, R1 `3.8373 → 0.4220` | **PASS** |
| **Sharded DCP Resharding (`2→1` & `2→4`)** | `2-GPU → 1-GPU` max err **`0.00e+00`**, `2-GPU → 4-rank` max err **`0.00e+00`** | **PASS** |
| **`PipelineParallel1F1B` (`cuda:0 → cuda:1`, 20×4 MB)** | Loss **`3.4923 → 0.2955`**, `peak_in_flight = 2` | **PASS** |
