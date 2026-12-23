# GPU Auto-Fusion JIT, cuBLASLt Epilogue, and Memory Architecture

> **Architectural Principle**: SynOP eliminates host-overhead, intermediate HBM round-trips, and allocator fragmentation through four cooperating subsystems:
> 1. **8-Sub-Bucket `CachingAllocator`** with real CUDA Event `record_stream` deferred recycling (`synop-compute`).
> 2. **Pinned-Memory `AsyncGradOffloader`** with `cuMemHostAlloc` + dedicated D2H stream and 7 host optimizers (`synop-math`).
> 3. **Composable `Sam` / `ASAM`** sharpness-aware optimization wrapper (`synop-math`).
> 4. **CUDA NVRTC Auto-Fusion JIT + CUDA Graph Capture + cuBLASLt Native GEMM Epilogue** (`synop-graph`, `synop-compute`, `synop-hal`).

---

## 1. 8-Sub-Bucket `CachingAllocator` & `record_stream`

Standard power-of-two GPU allocators waste up to 50% of VRAM on internal fragmentation. `synop-compute::CachingAllocator` uses **8 sub-buckets per power-of-two octave** (`<= 12.5%` worst-case fragmentation), automatic **OOM cache eviction**, and lock-free `peak_live_bytes` / `peak_reserved_bytes` telemetry.

For multi-stream safety (e.g., overlapping backward compute with asynchronous gradient offloading or all-reduce), `DenseTensor::record_stream` / `PooledBuffer::record_stream` records a real HAL hardware event (`cuEventRecord`) on the consuming stream and defers pool recycling until `cuEventQuery` confirms completion.

### Measured RTX 4070 Ti Parity vs PyTorch 2.11.0+cu128

| Workload | SynOP Time | PyTorch Time | Speedup | SynOP Peak VRAM (Live / Reserved) | PyTorch Peak VRAM (Alloc / Reserved) | VRAM Reduction |
|---|---:|---:|---:|---:|---:|---:|
| `mlp` (fwd+bwd) | `61.5 µs` | `448.1 µs` | **7.29×** | `2.44 / 2.75 MiB` | `18.44 / 24.00 MiB` | **8.73× less** |
| `einsum` (fwd+bwd) | `35.6 µs` | `365.6 µs` | **10.27×** | `3.88 / 3.88 MiB` | `19.25 / 24.00 MiB` | **6.19× less** |
| `fanout16` | `186.5 µs` | `938.5 µs` | **5.03×** | `3.00 / 3.00 MiB` | `16.75 / 22.00 MiB` | **7.33× less** |
| `ode_rk4` | `455.0 µs` | `2653.9 µs` | **5.83×** | `2.63 / 2.63 MiB` | — | GPU-resident |
| `gemm2048` | `2005.2 µs` | `2026.4 µs` | **1.01×** | `98.63 / 98.63 MiB` | `112.25 / 118.00 MiB` | **1.20× less** |

---

## 2. DeepSpeed ZeRO-Offload Style `AsyncGradOffloader`

`synop_math::AsyncGradOffloader` keeps master FP32 parameters and optimizer states (`m`, `v`, momentum buffers) in host RAM while overlapping D2H gradient copies on a dedicated low-priority CUDA stream using real **`cuMemHostAlloc` page-locked (pinned) staging buffers**.

Supported host optimizers (`OffloadOptimizerKind`):
- `Sgd`, `Adam`, `AdamW`, `Lion`, `Rmsprop`, `Adagrad`, `Muon` (Newton–Schulz orthogonalized momentum).

On RTX 4070 Ti (4 × `1024×1024` FP32 parameters):
- On-device `AdamW`: `64.00 MiB` peak VRAM (`124.35 ms`)
- Pinned `AsyncGradOffloader`: **`20.00 MiB` peak VRAM (`101.35 ms`) — 68.8% VRAM saved**

### Python Usage (`synop.autograd.AsyncGradOffloader`)

```python
import synop
from synop.autograd import AsyncGradOffloader

offloader = AsyncGradOffloader(
    lr=1e-3,
    optimizer="adamw",      # "sgd" | "adam" | "adamw" | "lion" | "rmsprop" | "adagrad" | "muon"
    weight_decay=0.01,
    grad_accum_steps=2,
)
```

---

## 3. Sharpness-Aware Minimization (`Sam` / `ASAM`)

`synop_math::Sam<O>` wraps any base optimizer (`AdamW`, `Sgd`, `Lion`, `Muon`, etc.) to minimize worst-case loss in an $\ell_2$ neighborhood of radius $\rho$ (`adaptive=True` enables ASAM elementwise scaling $|w_i| \cdot |g_i|$). `second_step` validates gradient finiteness directly on-device via `l2_norm_sq` so NaN/Inf gradients never corrupt weights on CUDA.

### Python Usage (`synop.autograd.Sam`)

```python
import synop
from synop.autograd import Sam

sam = Sam(lr=1e-3, rho=0.05, adaptive=True, base_optimizer="adamw")
```

---

## 4. CUDA NVRTC Auto-Fusion JIT & CUDA Graph Capture

`synop-graph::GraphExecutor::compile_jit` lowers arbitrary `IrGraph` DAGs through `general_fusion_pass` into `FusedRegionIr` (`Elementwise1D` with arbitrary 1D/last-dim broadcasts & multi-output skip connections, or `RowRmsNormFused`), emits CUDA C++ kernels on the fly, compiles them via NVRTC into a zero-allocation `(fingerprint, device_id)` cache, and executes each fused region in a **single GPU kernel launch**.

When combined with `GraphExecutor::capture_cuda_graph()` and `replay_cuda_graph()`, an entire multi-node graph executes in a **single `cuGraphLaunch`**.

### Measured RTX 4070 Ti Auto-Fusion Benchmarks

| Test | Unfused | Auto-Fused / Captured | Speedup / Accuracy |
|---|---:|---:|---|
| 5-op Elementwise + 1D Broadcast (1M elems) | `27.1 µs` | **`6.5 µs`** | **4.17× speedup**, max err `5.96e-8` |
| `RowRmsNormFused` (256×512) | CPU W^X JIT ref | CUDA NVRTC fused | max err `7.15e-7` |
| CUDA Graph × `RowRmsNormFused` (512×512) | multi-launch | **`3.4 µs` replay** | `0e0` err vs eager |

### Python Usage (`synop.graph.GraphExecutor`)

```python
import synop
from synop import DType
from synop.graph import GraphTracer, GraphExecutor

tr = GraphTracer()
x = tr.input([256, 512], DType.from_name("f32"))
b = tr.input([256, 512], DType.from_name("f32"))
y = tr.silu(tr.add(x, b))
graph = tr.finish([y])

# Device-agnostic JIT compilation: "auto" picks the active accelerator (CUDA/ROCm/Metal/Vulkan/TPU/NPU) or CPU,
# or pass synop.Device.cpu() / synop.Device.cuda(0) / synop.Device.metal(0) / "rocm:0" explicitly.
exec_ = GraphExecutor.compile(graph, optimize=True, jit=True, device="auto")
exec_.set_input_f32(0, [0.5] * (256 * 512))
exec_.set_input_f32(1, [0.1] * (256 * 512))
if exec_.supports_graph_capture:
    exec_.capture_graph()
    exec_.replay_graph()
else:
    exec_.execute()
out = exec_.read_output_f32(0)
```

---

## 5. cuBLASLt Native GEMM Epilogue (`matmul_epilogue`)

`synop_compute::matmul_epilogue` fuses `D = epilogue(A @ op(B) + bias)` directly inside cuBLASLt's Tensor Core epilogue (`CUBLASLT_EPILOGUE_BIAS`, `RELU_BIAS`, `GELU_BIAS`), avoiding intermediate HBM writes for the GEMM output and separate bias/activation kernel launches.

### Measured RTX 4070 Ti cuBLASLt Epilogue Benchmarks (`1024×1024` FP32)

| Variant | Unfused (`GEMM + Bias + Act`) | Hardware Epilogue (`matmul_epilogue`) | Accuracy / VRAM |
|---|---:|---:|---|
| `ReLU + Bias` | `112.2 µs` / `24.00 MiB` | **`107.9 µs` / `20.00 MiB`** | `0e0` err, **-16.7% VRAM** |
| `GELU + Bias` | `112.4 µs` / `24.00 MiB` | **`105.7 µs` / `20.00 MiB`** | **1.06×**, `4.17e-7` err, **-16.7% VRAM** |

### Python Usage (`synop.compute.matmul_epilogue` / `synop.functional.matmul_epilogue`)

```python
import synop
from synop.compute import matmul_epilogue

a = synop.Tensor.from_list([1.0, -2.0, 3.0, 4.0], [2, 2])
b = synop.Tensor.from_list([0.5, 1.0, -1.0, 0.5], [2, 2])
bias = synop.Tensor.from_list([0.25, -0.5], [2])

# epilogue: "none" | "relu" | "gelu"; device: "auto" | "cpu" | "cuda" | "rocm" | "metal" | synop.Device
y = matmul_epilogue(a, b, transpose_b=False, bias=bias, epilogue="gelu", device="auto")
```
