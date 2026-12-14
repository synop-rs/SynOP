//! # SynOP
//!
//! Pure Rust-native, multi-hardware (GPU / TPU / NPU) deep learning framework.
//!
//! SynOP is designed as a modern, memory-safe alternative to PyTorch with a
//! unified operator IR, zero-overhead Rust core, and ergonomic Python bindings
//! powered by PyO3 and maturin.
//!
//! > **Status:** Early architecture scaffolding (`0.0.1`). Core tensor,
//! > autograd, and hardware backend APIs are under active development.

use std::fmt;

// Unified top-level facade re-exporting Layers 0–6 (`synop::rl`, `synop::framework`, etc.).
pub use synop_3d as three_d;
pub use synop_audio as audio;
pub use synop_autograd as autograd;
pub use synop_compute as compute;
pub use synop_dist as dist;
pub use synop_dtype as dtype;
pub use synop_framework as framework;
pub use synop_framework::rl;
pub use synop_graph as graph;
pub use synop_hal as hal;
pub use synop_inspect as inspect;
pub use synop_io as io;
pub use synop_model as model;
pub use synop_nn as nn;
pub use synop_opschema as opschema;
pub use synop_serve as serve;
pub use synop_tensor as tensor;
pub use synop_vision as vision;

/// Crate version string matching `Cargo.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Target compute device supported by the SynOP backend abstraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Device {
    /// Host CPU execution.
    #[default]
    Cpu,
    /// NVIDIA CUDA GPU device by ordinal index.
    Cuda(usize),
    /// AMD ROCm GPU device by ordinal index.
    Rocm(usize),
    /// Apple Metal GPU device by ordinal index.
    Metal(usize),
    /// Vulkan / WebGPU portable compute device by ordinal index.
    Vulkan(usize),
    /// Google TPU device by ordinal index.
    Tpu(usize),
    /// Neural Processing Unit (NPU) accelerator by ordinal index.
    Npu(usize),
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Device::Cpu => write!(f, "cpu"),
            Device::Cuda(idx) => write!(f, "cuda:{idx}"),
            Device::Rocm(idx) => write!(f, "rocm:{idx}"),
            Device::Metal(idx) => write!(f, "metal:{idx}"),
            Device::Vulkan(idx) => write!(f, "vulkan:{idx}"),
            Device::Tpu(idx) => write!(f, "tpu:{idx}"),
            Device::Npu(idx) => write!(f, "npu:{idx}"),
        }
    }
}

/// Returns the current SynOP library version.
pub fn version() -> &'static str {
    VERSION
}

/// Returns the list of target hardware backend families planned in SynOP.
pub fn target_backends() -> &'static [&'static str] {
    &["cpu", "cuda", "rocm", "metal", "vulkan", "tpu", "npu"]
}

#[cfg(feature = "python")]
mod python {
    use pyo3::prelude::*;

    /// Return the installed SynOP package version.
    #[pyfunction]
    fn version() -> &'static str {
        crate::version()
    }

    /// Return the list of target hardware backend families.
    #[pyfunction]
    fn target_backends() -> Vec<&'static str> {
        crate::target_backends().to_vec()
    }

    /// Python extension module for SynOP.
    #[pymodule]
    fn synop(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add("__version__", crate::VERSION)?;
        m.add_function(wrap_pyfunction!(version, m)?)?;
        m.add_function(wrap_pyfunction!(target_backends, m)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_is_non_empty() {
        assert_eq!(version(), "0.0.1");
    }

    #[test]
    fn device_display_formatting() {
        assert_eq!(Device::default().to_string(), "cpu");
        assert_eq!(Device::Cuda(0).to_string(), "cuda:0");
        assert_eq!(Device::Tpu(1).to_string(), "tpu:1");
        assert_eq!(Device::Npu(2).to_string(), "npu:2");
    }

    #[test]
    fn target_backends_includes_multi_hardware() {
        let backends = target_backends();
        assert!(backends.contains(&"cpu"));
        assert!(backends.contains(&"cuda"));
        assert!(backends.contains(&"tpu"));
        assert!(backends.contains(&"npu"));
    }

    #[test]
    fn synop_rl_facade_exposes_universal_rl_api() {
        let norm = crate::rl::GrpoGroupNormalizer::standard();
        let adv = norm.compute(&[1, 1, 2, 2], &[1.0, 0.0, 0.2, 0.8]).unwrap();
        assert!(adv[0] > 0.0 && adv[1] < 0.0);
        assert!(adv[3] > 0.0 && adv[2] < 0.0);
        assert_eq!(crate::rl::FlowGrpoConfig::default().group_size, 4);
        assert_eq!(crate::rl::OpdConfig::default().divergence, crate::rl::OpdDivergenceKind::ReverseKl);
        assert_eq!(crate::rl::DmdConfig::default().fake_score_steps_per_gen_step, 2);
        assert_eq!(crate::rl::VideoGrpoConfig::default().group_size, 4);
        assert_eq!(crate::rl::AudioLmGrpoConfig::default().codebook_weights.len(), 4);
        assert_eq!(crate::rl::DreamerConfig::default().imagination_horizon, 8);
    }
}
