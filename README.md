<p align="center">
  <img src="https://raw.githubusercontent.com/synop-rs/SynOP/main/SynOP_logo.png" alt="SynOP — Rust-Native Multi-Hardware Neural Framework" width="280" />
</p>

<h1 align="center">SynOP</h1>

<p align="center">
  <strong>Pure Rust-Native Multi-Hardware (GPU / TPU / NPU) Deep Learning Framework</strong>
</p>

<p align="center">
  <a href="https://crates.io/crates/synop"><img src="https://img.shields.io/crates/v/synop.svg" alt="Crates.io" /></a>
  <a href="https://pypi.org/project/synop-rs/"><img src="https://img.shields.io/pypi/v/synop-rs.svg" alt="PyPI" /></a>
  <a href="LICENSE-MIT"><img src="https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg" alt="License: MIT OR Apache-2.0" /></a>
  <img src="https://img.shields.io/badge/rust-1.75%2B-orange.svg" alt="Rust 1.75+" />
</p>

---

> **Project Status (`v0.0.1`)**: Early scaffolding and architecture phase. Core tensor primitives, autograd engine, and hardware backends are under active development.

## Vision

Modern deep learning workloads are no longer confined to a single vendor's GPU ecosystem. Yet most training and inference stacks remain tightly coupled to C++ runtimes, brittle Python glue, and hardware-specific silos.

**SynOP** is built from the ground up in **pure Rust** to serve as a modern, high-performance alternative to PyTorch across heterogeneous accelerators:

- **Rust-Native Core**: A memory-safe, zero-overhead execution engine written in Rust—eliminating GIL bottlenecks, legacy C++ build complexity, and unsafe memory surprises.
- **PyTorch-Class Ergonomics in Python & Rust**: First-class Rust crate (`crates.io`) alongside native Python bindings (`PyPI`) built with **PyO3 + maturin**, combining familiar eager deep learning APIs with compiled Rust performance.
- **Unified Multi-Hardware Architecture**: A single operator IR and backend trait abstraction engineered for **GPUs** (CUDA, ROCm, Metal, Vulkan/WebGPU), **TPUs**, and **NPUs** without rewriting model code.
- **End-to-End Compilation & Portability**: From local research prototyping to distributed multi-accelerator training and edge deployment—one framework, one IR, every accelerator.

## Planned Architecture

```text
+---------------------------------------------------------------+
|          Python API (PyO3 / maturin)  |  Native Rust API      |
+---------------------------------------------------------------+
|               Eager Tensor, Autograd & nn Modules             |
+---------------------------------------------------------------+
|           Unified Operator IR & Graph Fusion Engine           |
+---------------------------------------------------------------+
|  CPU  |  CUDA / ROCm  |  Metal / Vulkan  |   TPU   |   NPU    |
+---------------------------------------------------------------+
```

## Target Hardware Backends

| Backend | Target Devices | Status |
| :--- | :--- | :--- |
| `cpu` | x86_64 / ARM64 SIMD host execution | Planned |
| `cuda` / `rocm` | NVIDIA & AMD datacenter / workstation GPUs | Planned |
| `metal` / `vulkan` | Apple Silicon & portable cross-vendor GPUs | Planned |
| `tpu` | Google Cloud TPUs (PJRT / XLA bridge) | Planned |
| `npu` | AI accelerators & edge NPUs | Planned |

## Quick Start

### Rust

Add `synop` to your `Cargo.toml`:

```toml
[dependencies]
synop = "0.0.1"
```

```rust
use synop::{Device, target_backends, version};

fn main() {
    println!("SynOP v{}", version());
    println!("Default device: {}", Device::default());
    println!("Target backends: {:?}", target_backends());
}
```

### Python

Install from PyPI (once published) or build locally with `maturin`:

```bash
pip install synop-rs
```

```python
import synop

print(synop.__version__)
print(synop.target_backends())
```

## Development

### Check the Rust Core

```bash
cargo check
cargo test
```

### Build Python Bindings Locally

```bash
uv tool run maturin develop
```

## Roadmap

- [x] **v0.0.1** — Repository structure, Rust + PyO3/maturin scaffolding, dual licensing
- [ ] **v0.1.0** — Core `Tensor` storage, strided views, CPU backend, and reverse-mode autograd
- [ ] **v0.2.0** — `nn` modules, optimizers, serialization, and PyTorch-compatible Python API
- [ ] **v0.3.0** — GPU backends (CUDA / Metal / Vulkan) with unified kernel dispatch
- [ ] **v0.4.0** — TPU & NPU backend plugins, graph capture, and operator fusion

## License

SynOP is dual-licensed under either of the following licenses, at your option:

- **MIT License** ([LICENSE-MIT](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)
- **Apache License, Version 2.0** ([LICENSE-APACHE](LICENSE-APACHE) or <https://www.apache.org/licenses/LICENSE-2.0>)

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in SynOP by you, as defined in the Apache-2.0 license, shall be dual-licensed as above, without any additional terms or conditions.
