# 10. Model I/O (GGUF & Safetensors), HuggingFace Acceleration, PyTorch Parity & Hardware Benchmarks

SynOP separates **first-class production weight formats** (**GGUF** and **Safetensors**) from **subordinate legacy import formats** (`.pt`, `.pth`, `.bin`, `.h5`), provides 1-line Rust acceleration for live HuggingFace/PyTorch models, enforces hardware-agnostic execution (`accel()`), and ships verified 7-generation NVIDIA hardware benchmarks alongside Multi-OS CI.

---

## 1. Checkpoint & Model Weight Formats

SynOP standardizes production model storage around two zero-pickle, memory-safe primary formats and treats legacy framework-specific dumps as subordinate import formats.

### 1.1 Primary Formats (Main — Recommended for All Pipelines)

| Format | Primary Role | Key Properties | SynOP Entrypoints |
| :--- | :--- | :--- | :--- |
| **GGUF (v3 mmap)** | Quantized inference, edge & local serving | Zero-copy `mmap`, native `Q4_0` / `Q4_K_M` / `Q8_0` / `FP8` / `NVFP4` quantized blocks, embedded tokenizer & metadata, minimal host RAM | `synop_io::GgufReader`, `synop.io`, `synop.serve` |
| **Safetensors** | Full-precision & BF16/FP16 training, fine-tuning, sharded LLM weights | Zero-pickle memory safety, single-file (`model.safetensors`) & sharded (`model.safetensors.index.json`), `F32`/`F64`/`F16`/`BF16`/`I64`/`I32`/`I16`/`I8`/`U8`/`BOOL` | `synop.load("model.safetensors")`, `synop.load_safetensors_file(...)`, `synop.from_pretrained(dir)` |

```python
import synop

# Primary 1: Load a single or sharded Safetensors HuggingFace directory (zero-dependency)
bundle = synop.from_pretrained("./Qwen2.5-7B-Instruct")
print(bundle.architecture, bundle.num_tensors, bundle.num_parameters)

# Primary 2: Load a standalone Safetensors weight file directly
weights = synop.load("model.safetensors", map_location="auto")
```

### 1.2 Subordinate / Legacy Import Formats (Compatibility Sub-Formats)

Legacy formats are supported for **importing existing checkpoints** into SynOP without requiring external framework installations; for production training or serving, convert imported weights into **Safetensors** or **GGUF**.

| Sub-Format | Origin | Support Mechanism in SynOP | Notes |
| :--- | :--- | :--- | :--- |
| **`.pt` / `.pth`** | PyTorch `torch.save` ZIP archives | Zero-dependency restricted `Unpickler` (`synop.io_pytorch`, auto-dispatched via `synop.load`) | Reconstructs `F32`/`F64`/`F16`/`BF16`/`I64`/`Bool` & strided views directly into `synop.Tensor` without importing `torch` |
| **`.bin`** | Legacy HuggingFace `pytorch_model.bin` (single & sharded `pytorch_model.bin.index.json`) | Auto-detected by `synop.from_pretrained(dir)` and `synop.load(...)` | Prefer `model.safetensors` whenever available |
| **`.h5` / `.hdf5`** | Keras / TensorFlow / scientific HDF5 archives | Subordinate import via standard HDF5 tensor extraction into `synop.from_numpy(...)` / `synop.from_dlpack(...)` | Export to `.safetensors` or `.gguf` once ingested |

```python
import synop

# Subordinate import: read a PyTorch .pt/.pth/.bin checkpoint with zero `torch` dependency
sd = synop.load("legacy_checkpoint.pt", map_location="cpu")
model.load_state_dict(sd, strict=True)
```

---

## 2. Live HuggingFace & PyTorch Rust Acceleration (`synop.accelerate`)

Rather than duplicating the HuggingFace Hub, tokenizer, and `datasets` ecosystems, SynOP lets users load models and datasets with standard HuggingFace tools and immediately accelerate them in 1 line:

```python
import synop
import synop.nn as snn

# 1. Convert any live PyTorch / HuggingFace nn.Module into Rust-accelerated SynOP layers
s_model = synop.accelerate(hf_or_pt_model, device="auto")
print(s_model.synop_report)  # converted_layers, acceleration_ratio, layer_map

# 2. Stream a HuggingFace datasets.Dataset directly into synop.Tensor batches
loader = synop.data.from_hf_dataset(hf_dataset, batch_size=8, columns=["inputs", "labels"])

# 3. Train natively on Rust Tape autograd with synop.optim
s_model.train()
opt = synop.optim.AdamW(s_model.parameters(), lr=1e-3)
loss_fn = snn.CrossEntropyLoss()
for batch in loader:
    opt.zero_grad()
    loss = loss_fn(s_model(batch["inputs"]), batch["labels"])
    loss.backward()
    opt.step()
```

- Automatically recognizes HuggingFace norm/block conventions (`LlamaRMSNorm`, `Qwen2RMSNorm`, `MistralRMSNorm`, `GemmaRMSNorm`) alongside `Linear`, `LayerNorm`, `Embedding`, `RNNCell`/`LSTMCell`/`GRUCell` (with Rust `Tape` BPTT), 18 activations, and `Sequential`/`ModuleList`/`ModuleDict`.
- Transfers weights via **zero-copy DLPack** (`Complex64`/`Complex128` supported natively in `src/python/dlpack.rs`).

---

## 3. Hardware-Agnostic Execution & Unified `AnalysisEngine`

SynOP enforces two architectural guardrails to eliminate vendor lock-in and gradient state bugs:

1. **No `.cuda()` Vendor Lock-In**: `Tensor.cuda()`, `Module.cuda()`, and `synop.cuda` are intentionally excluded so user code never breaks when moving between **CUDA, ROCm, Metal, Vulkan, TPU, NPU, and CPU**.
   - Use **`tensor.accel()`** / **`module.accel()`** (routes to `"auto"` best available accelerator) and **`synop.accelerator`** (`list_devices`, `current_accelerator`, `is_available`, `device_count`, `synchronize`, `empty_cache`).
2. **Unified `AnalysisEngine` Gradient Lifecycle**: `nn.Module` intentionally omits `zero_grad()` and `requires_grad_()`. All gradient verification, clipping, and accumulation are governed exclusively by `AnalysisEngine` (`synop.calculus_engine`) and `synop.optim`.
3. **Scoped & Global `strict_finite` Guards + Precision Auditing & Deterministic Weight Editing (`synop.inspect`)**:
   - Activate `with synop.strict_finite():` (or `synop.set_strict_finite(True)`) to reject any `NaN`/`Inf` produced across all ops, losses, and layers at creation time, and call `synop.verify_finite(tensor)` on any CPU/accelerator tensor boundary.
   - **Forensic Detection (`audit_model`, `audit_activations`, `audit_grads`, `audit_tensor`)** (`crates/synop-inspect/src/weight_editor.rs`, `#![forbid(unsafe_code)]`): reports exact coordinates of `NaN`/`+Inf`/`-Inf`, dead rows, exploding elements, collapsed duplicate rows, SVD effective rank & condition number, nested submodule activation anomalies (`NaN`/saturation/dead activations even when masked by `ReLU`), and gradient anomalies (`NaN`/vanishing/exploding `||g||/||w||`).
   - **Deterministic Weight Editing (`WeightEditor`)**: explicit, receipt-tracked weight modification with snapshot rollback (`snapshot_weights` / `restore_weights`): `patch_weights`, `reinit_rows` (`kaiming`/`xavier`/`orthogonal`), `rescale_spectral`, `project_out_direction` ($W(I - vv^\top)$), null-space constrained `rank1_update`, and `blend_weights` (`lerp`/`slerp`).

---

## 4. PyTorch-Compatible Python API Surface (470+ Verified APIs)

All core namespaces are verified 1:1 against PyTorch (`tests/test_longtail_80_ops.py`, `tests/test_pytorch_full_parity.py`, `tests/test_tensor_methods_and_autograd.py`, `tests/test_pytorch_surface_131.py`, `tests/test_native_autograd_and_pt_loader.py`, `tests/test_hf_accelerate_bridge.py`):

| Namespace | Coverage | Highlights |
| :--- | :--- | :--- |
| `synop.Tensor` | **116 methods** | Native Rust `PyTensor` views (`t`, `flatten`, `unflatten`, `unbind`, `narrow`, `select`), casts (`float`/`half`/`bfloat16`/`long`/`bool`), zero-copy `numpy()`, true `PyRefMut` in-place chaining (`add_`/`mul_`/`zero_`/`fill_`/`clamp_`), `accel()` |
| `synop.nn.init` | **15 functions** | `xavier_uniform_`, `xavier_normal_`, `kaiming_uniform_`, `kaiming_normal_`, `trunc_normal_`, `orthogonal_`, `dirac_`, `sparse_`, `calculate_gain`, etc. |
| `synop.nn.*Loss` | **21 modules** | `CrossEntropyLoss`, `NLLLoss`, `BCEWithLogitsLoss`, `BCELoss`, `MSELoss`, `L1Loss`, `SmoothL1Loss`, `HuberLoss`, `KLDivLoss`, `CTCLoss`, `TripletMarginLoss`, etc. (core 8 wired directly to Rust `Tape`) |
| `synop.nn.functional` | **71 functions** | 20 loss functions + 51 layers/pooling/norms/activations/SDPA (`linear`, `conv1d/2d/3d`, `max_pool2d`, `layer_norm`, `group_norm`, `rms_norm`, `scaled_dot_product_attention` wired to Rust `Tape`) |
| `synop.nn` & `nn.utils` | **90+ modules + 8 utils** | Containers (`ModuleList`/`ModuleDict`/`ParameterList`/`ParameterDict`), `RNN`/`LSTM`/`GRU` + `Tape` BPTT cells, `Transformer`, `RMSNorm`, `clip_grad_norm_`, `weight_norm`, `spectral_norm`, `fuse_conv_bn_eval` |
| `synop.ops` (Long-Tail) | **80 operators** | Indexing (`index_put`/`searchsorted`/`cdist`/`pdist`), special math (`erf`/`digamma`/`bessel`/bitwise), linalg (`lu_factor`/`lstsq`/`eigvals`/`kron`/`tensordot`), signal/vision (`fftn`/`unfold`/`fold`/`pixel_shuffle`/`affine_grid`), stats/distributions, sparse CSR/COO, nested tensors |
| `synop.optim` & `lr_scheduler` | **12 opts + 15 schedulers** | `AdamW`, `Adam`, `SGD`, `RMSprop`, `Lion`, `Muon`, `Adagrad`, `Adadelta`, `Adamax`, `ASGD`, `NAdam`, `RAdam`, `LBFGS`, `CosineAnnealingLR`, `OneCycleLR`, `CyclicLR`, `SequentialLR`, `ChainedScheduler` |
| `synop.data` | **18 classes/funcs** | `Dataset`, `IterableDataset`, `TensorDataset`, `ConcatDataset`, `Subset`, `DataLoader`, `DistributedSampler`, `WeightedRandomSampler`, `BatchSampler`, `random_split`, `from_hf_dataset` |
| `synop.special` & `synop.func` | **18 functions** | `erf`, `erfc`, `gammaln`, `digamma`, `expit`, `logit`, `logsumexp`, `entr`, `ndtr`, `vmap`, `jacrev`, `jacfwd`, `hessian`, `vjp` |

---

## 5. Cross-Language Runtime CPU Thread Control

SynOP never saturates host CPUs when idle (threads park on OS `Condvar` at **0% idle CPU**) and exposes identical runtime thread control across all host languages:

- **Environment default**: `SYNOP_NUM_THREADS=<N>`
- **Rust**: `synop_hal::set_num_threads(n)` / `synop_hal::get_num_threads()`
- **Python**: `synop.set_num_threads(n)` / `synop.get_num_threads()`
- **C99 FFI**: `synop_set_num_threads(n)` / `synop_get_num_threads()`
- **Node.js / TypeScript**: `setNumThreads(n)` / `getNumThreads()`

---

## 6. 7-Generation Physical Hardware & Multi-OS Verification

SynOP has been benchmarked 1:1 against PyTorch across **7 consecutive NVIDIA GPU architectures (`SM 7.0 -> SM 12.0`)** on physical 2-GPU systems (plus continuous Multi-OS GitHub Actions CI across `ubuntu-latest`, `windows-latest`, and `macos-latest`). Full tables are archived in `benchmarks/results/hw/README.md`.

| Generation | GPU (2x Physical) | SM | Interconnect | Key Verified Highlights |
| :--- | :--- | :---: | :---: | :--- |
| **Volta** | Tesla V100-SXM2-16GB | 7.0 | NVLink2 | 111/111 executable OK, FA1 C-ABI port 5/5 PASS, Xeon AVX2+FMA BLIS 3.95x–5.89x CPU speedup |
| **Turing** | Tesla T4 | 7.5 | PCIe | 117/117 OK, 25/25 SPMD >= 0.99x, UltraSpeed 282 tok/s |
| **Ampere** | A100-SXM4-80GB | 8.0 | NVLink12 | 25/25 SPMD >= 0.99x, DDP2 2.09x, 108-SM Split-KV FlashDecoding 1.64x |
| **Ada** | RTX 4090 | 8.9 | PCIe | **GPU 39/39 (100% >= PyTorch)**, UltraSpeed 1,691 tok/s AR / 2,393 tok/s DFlash, CudaGraph 3.04x |
| **Hopper** | H100-SXM5-80GB | 9.0 | NVLink6 | VRAM 38/39 (97.4%), RAM 36/38 (94.7%), L1-tiled CPU FA2 & zero-scratch IRFFT |
| **Blackwell DC** | B200 | 10.0 | NVLink18 | **4,778.9 TFLOPS NVFP4**, 3,059.4 TFLOPS FP8, FA4 `tcgen05+TMEM` 57.84 TFLOPS, UltraSpeed 1,646 tok/s AR / 2,385 tok/s DFlash |
| **Blackwell WS** | RTX 5060 Ti | 12.0 | PCIe | 117/117 OK, VRAM 38/39 (97.4%), NVFP4 331.2 TFLOPS, UltraSpeed 808 tok/s, 24/25 SPMD >= 1.00x |

### 6.1 SM89 (`RTX 4090`) vs SM120 (`RTX 5060 Ti`) Live Side-by-Side Comparison

| Metric | Ada Lovelace `SM 8.9` (`2× RTX 4090 24GB`) | Blackwell WS `SM 12.0` (`2× RTX 5060 Ti 16GB`) |
| :--- | :---: | :---: |
| **Single-GPU Compute (`>= 1.0× PT`)** | **`39/39 (100%)`** | `37/39 (94.9%)` |
| **VRAM (`<= PT`) / RAM (`<= PT`)** | `36/39` · `35/38` | **`38/39 (97.4%)`** · `35/38` |
| **BF16 GEMM / NVFP4 GEMM** | **`136.8 TFLOPS`** / — | `48.4 TFLOPS` / **`331.2 TFLOPS`** |
| **UltraSpeed Decode (`AR` / `DFlash`)** | **`1,691.1 tok/s` / `2,393.3 tok/s`** | **`808.1 tok/s` / `798.8 tok/s`** |
| **CudaGraph Replay Speedup** | **`3.04×`** | **`3.76×`** |
| **2-GPU SPMD (`>= 0.98×`)** | `23/25` (`ep2 1.05×`, `tp2 1.03×`, `ddp2 1.03×`) | **`24/25 (>= 1.00×)`** |
| **Real `Qwen/Qwen3.5-4B` (External `SynOP-Serve`)** | Pending free SM89 GPU\* | **`36.5 tok/s` (`paged_sink+tq3_qjl`), `30.79×` (`sink+tq3_qjl` @ 2K)** |

*\*Local `4× RTX 6000 Ada (SM 8.9)` GPUs were occupied (`92–99%`) during the run; unmeasured SM89 Qwen3.5-4B numbers are intentionally left pending.*

### 6.2 Decoupled Composable Serving Matrix (`SM 12.0`, Real `Qwen/Qwen3.5-4B` via External `SynOP-Serve`)

Core `SynOP` provides **orthogonal, model-agnostic serving primitives** (`FlashAttention`, `PagedAttention`, `AttentionSink`, `PagedAttentionSink` × `F32`, `INT8`, `FP8_E4M3FN`, `TurboQuant 2/3/4-bit ± 1-bit QJL`). Model-specific serving engines live **outside** the core library (e.g., `../SynOP-Serve/`). Full JSON/MD report: `benchmarks/results/hw/serving_composable_matrix.md`.

| Prompt Len | Combination (`mode+codec`) | Active KV | Comp vs BF16 | Step-10 Cos / Match | Prefill (tok/s) | Decode (tok/s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `30` | `flash+f32` | `3,392.0 KB` | `0.50×` | `0.99998` · **24/24** | `556.5` | `33.8` |
| `30` | `flash+tq3_qjl` | `390.9 KB` | **`4.34×`** | `0.98616` · **24/24** | **`591.6`** | `36.0` |
| `30` | `paged+f32` | `3,392.0 KB` | `0.50×` | `0.99998` · **24/24** | `562.0` | `30.0` |
| `30` | `paged+int8` | `861.2 KB` | `1.97×` | `0.99982` · **24/24** | `553.1` | `32.9` |
| `30` | `paged+fp8_e4m3` | `861.2 KB` | `1.97×` | `0.99972` · **24/24** | `553.5` | `26.4` |
| `30` | `paged+tq3_fast` | `331.2 KB` | **`5.12×`** | `0.98389` · **24/24** | `557.8` | **`36.5`** |
| `30` | `paged+tq3_qjl` | `390.9 KB` | **`4.34×`** | `0.98961` · **24/24** | `559.2` | `36.4` |
| `30` | `paged+tq4_qjl` | `496.9 KB` | **`3.41×`** | `0.99776` · **24/24** | `554.0` | `36.4` |
| `30` | `sink+tq3_qjl` (4 FP32 sinks) | `617.4 KB` | **`2.75×`** | `0.99065` · **24/24** | `559.5` | `35.2` |
| `30` | `paged_sink+tq3_qjl` | `390.9 KB` | **`4.34×`** | `0.98961` · **24/24** | `559.1` | `36.4` |
| `2,048` | `paged+f32` | `128.94 MiB` | `0.50×` | — | `674.1` | `12.0` |
| `2,048` | `paged+fp8_e4m3` | `32.74 MiB` | `1.97×` | — | `672.3` | `6.2` |
| `2,048` | `paged+tq3_fast` | `12.59 MiB` | **`5.12×`** | — | `672.8` | `33.1` |
| `2,048` | `paged_sink+tq3_qjl` | `14.86 MiB` | **`4.34×`** | — | **`1,016.5`** | **`36.5`** |
| `2,048` | `sink+tq3_qjl` (4 FP32 + 256 Win) | **`2.09 MiB`** | **`30.79×`** | — | `674.8` | `32.0` |

- **Official HF `transformers 5.27.1` Baseline (`cuda:1`, BF16)**: `17.2 tok/s` (`prefill cos = 0.999834`, exact Top-1 match).
- **Batched-2 1-Step MTP Speculative Decode**: `lossless=True`, **`83.3%` acceptance (`10/12`)**, `21.6 tok/s`.
- **2-bit Note**: `paged+tq2_qjl` delivered `5.95×` compression and `36.3 tok/s` (`cos=0.95527`, `2/24` greedy token divergence on the test prompt); all 3-bit and 4-bit modes matched **`24/24`**.
