# Live Composable Serving Matrix & SM89 / SM120 GPU Benchmark Report

- **Updated (UTC)**: `2026-12-25`
- **Live Serving Benchmark Hardware**: `NVIDIA GeForce RTX 5060 Ti 16GB` (`SM 12.0`, CUDA `13.0`, PyTorch `2.14.1+cu130`)
- **Side-by-Side SM89 Reference**: `2× NVIDIA GeForce RTX 4090 24GB` (`SM 8.9`, CUDA `12.8.93`, archived live suite [summary.md](nvidia_rtx_4090_24gb_sm89_2gpu/summary.md))
- **Local Workstation Note**: Local `4× NVIDIA RTX 6000 Ada` (`SM 8.9`) GPUs were actively occupied (`92–99%` util) during this run and were left untouched (`CUDA_VISIBLE_DEVICES=`); no unmeasured SM89 Qwen3.5-4B numbers are fabricated.
- **Architecture Separation**: Model-specific Qwen3.5-4B serving engine lives **outside** the core `SynOP` library at `../SynOP-Serve/` (`synop_qwen35_serve._core`, `3.8 MB` standalone PyO3 extension consuming `SynOP` crates one-way).

## 1. SM89 (`RTX 4090 24GB`) vs SM120 (`RTX 5060 Ti 16GB`) Live Hardware Comparison

| Metric | Ada Lovelace `SM 8.9` (`2× RTX 4090 24GB`) | Blackwell WS `SM 12.0` (`2× RTX 5060 Ti 16GB`) |
| :--- | :---: | :---: |
| **117-Row 5-Metric Coverage** | `117/117 OK` | `117/117 OK` |
| **Single-GPU Compute (`>= 1.0× PT`)** | **`39/39 (100%)`** | `37/39 (94.9%)` |
| **VRAM (`<= PT`) / Host RAM (`<= PT`)** | `36/39` · `35/38` | **`38/39 (97.4%)`** · `35/38` |
| **BF16 GEMM (2K×4K×4K)** | **`136.8 TFLOPS`** (`0.502 ms`) | `48.4 TFLOPS` |
| **Native NVFP4 GEMM (2K×4K×4K)** | — (no HW NVFP4) | **`331.2 TFLOPS`** (`0.207 ms`) |
| **CudaGraph Replay Speedup** | **`3.04×`** (`0.1380 → 0.0454 ms`) | **`3.76×`** (`0.1534 → 0.0408 ms`) |
| **UltraSpeed Decode (`M=1 AR` / `M=8 DFlash`)** | **`1,691.1 tok/s` (`4.67×`) / `2,393.3 tok/s` (`6.61×`)** | **`808.1 tok/s` (`2.40×`) / `798.8 tok/s` (`2.38×`)** |
| **2-GPU SPMD Collective (`>= 0.98×`)** | `23/25` (`ep2 1.05×`, `tp2 1.03×`, `ddp2 1.03×`, `fsdp2 1.02×`) | **`24/25 (>= 1.00×)`** |
| **FlashAttention Backend** | `Fa2WarpMma` (`cp.async` + FP8 TC, Split-KV) | `Fa2Sm120BlockScaled` (zero-WGMMA/zero-tcgen05 guard) |
| **Real `Qwen/Qwen3.5-4B` (External `SynOP-Serve`)** | Pending free SM89 GPU\* | **`36.5 tok/s` (`paged_sink+tq3_qjl`), `30.79×` (`sink+tq3_qjl`)** |

*\*Run `../SynOP-Serve/benchmarks/bench_qwen35_combinations.py` on any idle SM89/SM90/SM100 GPU to append its live Qwen3.5-4B rows.*

## 2. SM120 Decoupled Kernel-Level Serving Matrix (`H_q=16, H_kv=4, D=256`)

TurboQuant is completely decoupled from PagedAttention and runs natively across **FlashAttention**, **PagedAttention Split-K**, **AttentionSink (StreamingLLM FP32 Sinks + TurboQuant Window)**, and **PagedAttentionSink**.

| Context | Serving Combination | Cosine Sim vs Exact Ref | Compression vs BF16 | Latency (ms) |
| :---: | :--- | :---: | :---: | :---: |
| `256` | `flash+tq2_qjl` | `0.91536` | **`5.95×`** | `0.3037` |
| `256` | `flash+tq3_fast` | `0.96331` | **`5.12×`** | `0.2646` |
| `256` | `flash+tq3_qjl` | `0.97409` | **`4.34×`** | `0.3118` |
| `256` | `flash+tq4_qjl` | `0.99263` | **`3.41×`** | `0.3134` |
| `256` | `paged+tq2_qjl` | `0.90812` | **`5.95×`** | `0.0863` |
| `256` | `paged+tq3_fast` | `0.96589` | **`5.12×`** | `0.0781` |
| `256` | `paged+tq3_qjl` | `0.97410` | **`4.34×`** | `0.0862` |
| `256` | `paged+tq4_qjl` | `0.99247` | **`3.41×`** | `0.0900` |
| `256` | `paged_sink+tq3_qjl` | `0.97410` | **`4.34×`** | `0.0862` |
| `1024` | `flash+tq2_qjl` | `0.91026` | **`5.95×`** | `1.2041` |
| `1024` | `flash+tq3_fast` | `0.96616` | **`5.12×`** | `1.0478` |
| `1024` | `flash+tq3_qjl` | `0.97208` | **`4.34×`** | `1.2370` |
| `1024` | `flash+tq4_qjl` | `0.99283` | **`3.41×`** | `1.2410` |
| `1024` | `paged+tq2_qjl` | `0.91455` | **`5.95×`** | `0.1887` |
| `1024` | `paged+tq3_fast` | `0.96745` | **`5.12×`** | `0.1760` |
| `1024` | `paged+tq3_qjl` | `0.97381` | **`4.34×`** | `0.1904` |
| `1024` | `paged+tq4_qjl` | `0.99291` | **`3.41×`** | `0.2086` |
| `1024` | `paged_sink+tq3_qjl` | `0.97434` | **`4.34×`** | `0.0555` |
| `1024` | `sink(4+256)+f32` | `1.00000` | **`1.97×`** | `2.0609` |
| `1024` | `sink(4fp32+256tq3)` | `0.97457` | **`15.28×`** | `0.3780` |

## 3. SM120 Real Official `Qwen/Qwen3.5-4B` (738 Tensors, BF16) — External `SynOP-Serve`

- **Official HF `transformers 5.27.1` Baseline (`cuda:1`, BF16)**: `17.2 tok/s` greedy decode
- **Real 4B Prefill Parity vs Official HF**: `cos = 0.999834` (exact Top-1 match)
- **Batched-2 1-Step MTP Speculative Decode (`mtp.*`)**: `lossless = True`, acceptance = **`83.3%`** (`10/12`), decode = **`21.6 tok/s`**

| Serving Combination (`mode+codec`) | Comp vs BF16 | Active KV (KB) | Step-10 Cos | Token Match (24) | Prefill (tok/s) | Decode (tok/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `flash+f32` | **`0.50×`** | `3392.0` | `0.99998` | **24/24** | `556.5` | **`33.8`** |
| `flash+tq3_qjl` | **`4.34×`** | `390.9` | `0.98616` | **24/24** | `591.6` | **`36.0`** |
| `paged+f32` | **`0.50×`** | `3392.0` | `0.99998` | **24/24** | `562.0` | **`30.0`** |
| `paged+int8` | **`1.97×`** | `861.2` | `0.99982` | **24/24** | `553.1` | **`32.9`** |
| `paged+fp8_e4m3` | **`1.97×`** | `861.2` | `0.99972` | **24/24** | `553.5` | **`26.4`** |
| `paged+tq2_qjl` | **`5.95×`** | `284.9` | `0.95527` | **2/24** | `553.4` | **`36.3`** |
| `paged+tq3_fast` | **`5.12×`** | `331.2` | `0.98389` | **24/24** | `557.8` | **`36.5`** |
| `paged+tq3_qjl` | **`4.34×`** | `390.9` | `0.98961` | **24/24** | `559.2` | **`36.4`** |
| `paged+tq4_fast` | **`3.88×`** | `437.2` | `0.99656` | **24/24** | `557.7` | **`36.5`** |
| `paged+tq4_qjl` | **`3.41×`** | `496.9` | `0.99776` | **24/24** | `554.0` | **`36.4`** |
| `sink+f32` | **`0.50×`** | `3392.0` | `0.99991` | **24/24** | `543.3` | **`33.3`** |
| `sink+tq3_qjl` | **`2.75×`** | `617.4` | `0.99065` | **24/24** | `559.5` | **`35.2`** |
| `paged_sink+tq3_qjl` | **`4.34×`** | `390.9` | `0.98961` | **24/24** | `559.1` | **`36.4`** |

> **Note on `paged+tq2_qjl`**: Aggressive 2-bit quantization achieved `5.95×` compression and `36.3 tok/s`, with `cos=0.95527` (`2/24` greedy token divergence on this prompt). All 3-bit and 4-bit TurboQuant combinations matched **`24/24` (100%)**.

## 4. SM120 Long-Context (`1024` & `2048` Tokens) KV Memory & Decode Speed

`sink+tq3_qjl` (4 pinned FP32 sink tokens + 256 TurboQuant 3-bit+QJL window tokens) holds KV cache memory **strictly constant at `2.09 MiB`** across `L=1024` (**`15.51×`**) and `L=2048` (**`30.79×`**), while `paged_sink+tq3_qjl` reaches **`36.5 tok/s` (`3.04×` faster than `paged+f32` `12.0 tok/s`, `5.89×` faster than `paged+fp8_e4m3` `6.2 tok/s`)**.

| Prompt Len | Combination | Active KV (MiB) | BF16 Equiv (MiB) | Comp vs BF16 | Window Evictions | Prefill (tok/s) | Decode (tok/s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1024` | `paged+f32` | **`64.94`** | `32.47` | **`0.50×`** | `0` | `1093.3` | **`18.0`** |
| `1024` | `paged+fp8_e4m3` | **`16.49`** | `32.47` | **`1.97×`** | `0` | `1092.3` | **`10.5`** |
| `1024` | `paged+tq3_qjl` | **`7.48`** | `32.47` | **`4.34×`** | `0` | `1091.2` | **`34.7`** |
| `1024` | `paged+tq3_fast` | **`6.34`** | `32.47` | **`5.12×`** | `0` | `1093.4` | **`35.0`** |
| `1024` | `paged+tq2_qjl` | **`5.45`** | `32.47` | **`5.95×`** | `0` | `1092.5` | **`34.7`** |
| `1024` | `paged_sink+tq3_qjl` | **`7.48`** | `32.47` | **`4.34×`** | `0` | `1256.1` | **`36.5`** |
| `1024` | `sink+tq3_qjl` | **`2.09`** | `32.47` | **`15.51×`** | `6232` | `1093.8` | **`32.2`** |
| `2048` | `paged+f32` | **`128.94`** | `64.47` | **`0.50×`** | `0` | `674.1` | **`12.0`** |
| `2048` | `paged+fp8_e4m3` | **`32.74`** | `64.47` | **`1.97×`** | `0` | `672.3` | **`6.2`** |
| `2048` | `paged+tq3_qjl` | **`14.86`** | `64.47` | **`4.34×`** | `0` | `673.3` | **`32.5`** |
| `2048` | `paged+tq3_fast` | **`12.59`** | `64.47` | **`5.12×`** | `0` | `672.8` | **`33.1`** |
| `2048` | `paged+tq2_qjl` | **`10.83`** | `64.47` | **`5.95×`** | `0` | `674.4` | **`32.5`** |
| `2048` | `paged_sink+tq3_qjl` | **`14.86`** | `64.47` | **`4.34×`** | `0` | `1016.5` | **`36.5`** |
| `2048` | `sink+tq3_qjl` | **`2.09`** | `64.47` | **`30.79×`** | `14424` | `674.8` | **`32.0`** |
