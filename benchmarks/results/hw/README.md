# SynOP Multi-Generation Hardware & Multi-OS Verification Index

- **Updated (UTC)**: `2026-12-25`
- **Coverage**: **7 NVIDIA GPU Generations (`SM 7.0 → SM 12.0`)** verified live on physical 2-GPU systems + **3 OSes (`Linux`, `Windows`, `macOS ARM64`)** verified continuously via GitHub Actions ([ci-multi-os.yml](../../../.github/workflows/ci-multi-os.yml)).

## 1. Live NVIDIA 7-Generation Matrix (Volta → Blackwell)

| Generation & Hardware | SM | Interconnect | 117-Row Coverage | GPU (`>=1.0×`) | VRAM / RAM (`<=PT`) | UltraSpeed (`AR` / `DFlash`) | 2-GPU SPMD (`>=0.98×`) | Report |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Volta** `2× Tesla V100-SXM2-32GB` | `7.0` | `NV2` | **111/111 SynOP OK**\* | FA1 `5/5 PASS`, CudaGraph `1.84×` | RAM `35/37` (Xeon 6130) | — (PT 2.11 dropped SM 7.0) | — | [summary.md](nvidia_v100_sxm2_32gb_sm70_2gpu/summary.md) |
| **Turing** `2× Tesla T4 15GB` | `7.5` | `PIX` | **117/117 OK** | `27/39` (`cast_fp8 9.64×`, FA1 `5/5`) | `33/39` · `33/38` | `282 tok/s (1.57×)` / `290 tok/s (1.61×)` | **`25/25`** (`24/25 >=1.00×`) | [summary.md](nvidia_t4_15gb_sm75_2gpu/summary.md) |
| **Ampere** `2× A100-SXM4-80GB` | `8.0` | `NV12` | **117/117 OK** | `34/39` (`sam_two_way 1.65×`) | `36/39` · `34/38` | `383 tok/s (1.39×)` / `744 tok/s (2.70×)` | **`25/25`** (`ddp2 2.09×`) | [summary.md](nvidia_a100_sxm4_80gb_sm80_2gpu/summary.md) |
| **Ada** `2× RTX 4090 24GB` | `8.9` | `NODE` | **117/117 OK** | **`39/39 (100%)`** | `36/39` · `35/38` | **`1,691 tok/s (4.67×)` / `2,393 tok/s (6.61×)`** | `23/25` (4 workloads `1.02–1.05×`) | [summary.md](nvidia_rtx_4090_24gb_sm89_2gpu/summary.md) |
| **Hopper** `2× H100 80GB HBM3` | `9.0` | `NV6` | **117/117 OK** | **`38/39` (`39/39 >=0.99×`)**, FP8 `1.48 PFLOPS` | `36/39` · `36/38` | `688 tok/s (1.51×)` | **`25/25`** (`ddp2 1.46×`) | [summary.md](nvidia_h100_80gb_hbm3_sm90_2gpu/summary.md) |
| **Blackwell DC** `2× B200 183GB HBM3e` | `10.0` | `NV18` | **117/117 OK** | `34/39`, **NVFP4 `4.78 PFLOPS`**, **FP8 `3.06 PFLOPS`**, **FA4 `tcgen05`** | **`37/39` · `36/38`** | **`1,646 tok/s (2.54×)` / `2,385 tok/s (3.48×)`** | `22/25` (`ddp2 3.11×`, `AR 0.099ms`) | [summary.md](nvidia_b200_183gb_hbm3e_sm100_2gpu/summary.md) |
| **Blackwell WS** `2× RTX 5060 Ti 16GB` | `12.0` | `NODE` | **117/117 OK** | `37/39`, **NVFP4 `331.2 TFLOPS`**, CudaGraph `3.76×` | **`38/39 (97.4%)` · `35/38`** | **`808 tok/s (2.40×)` / `799 tok/s (2.38×)`** | **`24/25 (>=1.00×)`** | [summary.md](nvidia_geforce_rtx_5060_ti_sm120_2gpu/summary.md) |

*\*On V100 SM 7.0, PyTorch 2.11+cu128 dropped SM 7.0 binaries (`cudaErrorNoKernelImageForDevice`), whereas SynOP runs natively via NVRTC JIT (`111/111` executable rows + `5/5` FA1 porting suite).*

## 2. SM89 (`RTX 4090`) vs SM120 (`RTX 5060 Ti`) & Decoupled Composable Serving Matrix
- Detailed live report & raw JSON: [serving_composable_matrix.md](serving_composable_matrix.md) · [serving_composable_matrix.json](serving_composable_matrix.json)
- Core `SynOP` stays strictly model-agnostic (`ComposableKvCache` + decoupled `TurboQuant` codec + `Flash`/`Paged`/`AttentionSink`/`PagedAttentionSink`); model-specific serving (`Qwen/Qwen3.5-4B`) runs **outside** the library in `../SynOP-Serve/` (`3.8 MB` standalone PyO3 extension).

| Dimension | Ada Lovelace `SM 8.9` (`2× RTX 4090 24GB`) | Blackwell WS `SM 12.0` (`2× RTX 5060 Ti 16GB`) |
| :--- | :---: | :---: |
| **Single-GPU Matrix (`>= 1.0× PT`)** | **`39/39 (100%)`** | `37/39 (94.9%)` |
| **VRAM (`<= PT`) / RAM (`<= PT`)** | `36/39` · `35/38` | **`38/39 (97.4%)`** · `35/38` |
| **BF16 / NVFP4 GEMM (2K×4K×4K)** | **`136.8 TFLOPS`** / — | `48.4 TFLOPS` / **`331.2 TFLOPS`** |
| **UltraSpeed Decode (`AR` / `DFlash`)** | **`1,691.1 tok/s` / `2,393.3 tok/s`** | **`808.1 tok/s` / `798.8 tok/s`** |
| **CudaGraph Replay Speedup** | **`3.04×`** | **`3.76×`** |
| **Kernel `ctx=1024` `paged_sink+tq3_qjl`** | Pending free SM89 GPU\* | **`0.0555 ms` (`cos=0.97434`, `4.34×`)** |
| **Real `Qwen/Qwen3.5-4B` (`L=2048`)** | Pending free SM89 GPU\* | **`paged_sink+tq3_qjl` `36.5 tok/s` (`3.04×` vs `f32`), `sink+tq3_qjl` `2.09 MiB` (`30.79×`)** |

*\*Local `4× RTX 6000 Ada (SM 8.9)` GPUs were occupied (`92–99%` util) during this run; no unmeasured SM89 Qwen3.5-4B numbers are fabricated.*

## 3. Multi-OS CI Verification (`ubuntu-latest`, `windows-latest`, `macos-latest`)
- Workflow: [`.github/workflows/ci-multi-os.yml`](../../../.github/workflows/ci-multi-os.yml)
- Verified across **Linux (`x86_64`)**, **Windows (`x86_64` MSVC)**, and **macOS (`ARM64` Apple Silicon)**:
  - `cargo check --workspace` (Rust + C-FFI + Node NAPI + Python PyO3)
  - `cargo test -p synop-hal -p synop-compute -p synop-graph -p synop-math`
  - Python wheel build (`maturin build`) & `synop.set_num_threads` / `get_num_threads` smoke test
