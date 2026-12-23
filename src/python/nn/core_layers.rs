use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_compute::{DenseTensor, InterpolateMode};
use synop_nn::{
    AdaptiveAvgPool2d, AvgPool2d, BatchNorm1d, BatchNorm2d, BirkhoffProjector, Conv1d, Conv2d,
    Conv3d, ConvTranspose2d, DropPath, Dropout, Dropout2d, Embedding, Flatten, GroupNorm,
    InstanceNorm2d, LayerNorm, Linear, ManifoldHyperConnection, MaxPool2d, PReLU, Pad2d,
    PixelShuffle, PixelUnshuffle, RaonHelmertRadialProjector, RmsNorm, SinkhornKnoppProjector,
    SplitMix64, UnaryModule, Upsample2d, build_helmert_basis as rust_build_helmert_basis,
};

use crate::python::{PyTensor, cpu_ctx};
use crate::python::autograd::{PyTape, PyTrackedTensor};
use crate::python::foundation::PyQuantScheme;

use super::compute_err;

// ============================================================================
// Core Neural Layers: Linear, Embedding, Norms, Convs, Pools, Spatial
// ============================================================================

#[pyclass(name = "Linear")]
pub struct PyLinear {
    inner: Linear,
}

#[pymethods]
impl PyLinear {
    #[new]
    #[pyo3(signature = (in_features, out_features, bias=true, seed=42))]
    fn new(in_features: usize, out_features: usize, bias: bool, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let inner = if bias {
            Linear::new_with_bias(&ctx, in_features, out_features, &mut rng)
        } else {
            Linear::new(&ctx, in_features, out_features, &mut rng)
        }
        .map_err(compute_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn in_features(&self) -> usize { self.inner.in_features }
    #[getter]
    fn out_features(&self) -> usize { self.inner.out_features }
    #[getter]
    fn weight(&self) -> PyTensor { PyTensor { inner: self.inner.weight.clone() } }
    #[getter]
    fn bias(&self) -> Option<PyTensor> {
        self.inner.bias.as_ref().cloned().map(|inner| PyTensor { inner })
    }
    fn set_weight(&mut self, weight: &PyTensor) { self.inner.weight = weight.inner.clone(); }
    #[pyo3(signature = (bias=None))]
    fn set_bias(&mut self, bias: Option<&PyTensor>) {
        self.inner.bias = bias.map(|b| b.inner.clone());
    }

    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = crate::python::ctx_for_tensor(&x.inner)?;
        Ok(PyTensor { inner: self.inner.forward_infer(&ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }

    fn forward_train(
        &self,
        tape: &mut PyTape,
        x: &PyTrackedTensor,
    ) -> PyResult<(PyTrackedTensor, Vec<PyTrackedTensor>)> {
        let mut leaves = Vec::new();
        let y = self
            .inner
            .forward_train(&mut tape.inner, &x.inner, &mut leaves)
            .map_err(compute_err)?;
        Ok((
            PyTrackedTensor { inner: y },
            leaves.into_iter().map(|inner| PyTrackedTensor { inner }).collect(),
        ))
    }

    fn quantize_block(&self, scheme: &PyQuantScheme) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.quantize_block(&ctx, scheme.inner).map_err(compute_err)? })
    }

    fn __repr__(&self) -> String {
        format!(
            "Linear(in_features={}, out_features={}, bias={})",
            self.inner.in_features,
            self.inner.out_features,
            self.inner.bias.is_some()
        )
    }
}

#[pyclass(name = "Embedding")]
pub struct PyEmbedding {
    inner: Embedding,
}

#[pymethods]
impl PyEmbedding {
    #[new]
    #[pyo3(signature = (vocab_size, d_model, seed=42))]
    fn new(vocab_size: usize, d_model: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self { inner: Embedding::new(&ctx, vocab_size, d_model, &mut rng).map_err(compute_err)? })
    }
    #[getter]
    fn weight(&self) -> PyTensor { PyTensor { inner: self.inner.weight.clone() } }
    fn forward(&self, ids: Vec<u32>) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let id_t = DenseTensor::from_slice::<u32>(&ctx, &[ids.len() as i64], &ids)
            .map_err(compute_err)?;
        Ok(PyTensor { inner: self.inner.forward_infer(&ctx, &id_t).map_err(compute_err)? })
    }
    fn __call__(&self, ids: Vec<u32>) -> PyResult<PyTensor> { self.forward(ids) }
}

#[pyclass(name = "RmsNorm")]
pub struct PyRmsNorm {
    inner: RmsNorm,
}

#[pymethods]
impl PyRmsNorm {
    #[new]
    #[pyo3(signature = (d_model, eps=1e-5))]
    fn new(d_model: usize, eps: f32) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: RmsNorm::new(&ctx, d_model, eps).map_err(compute_err)? })
    }
    #[getter]
    fn weight(&self) -> PyTensor { PyTensor { inner: self.inner.weight.clone() } }
    #[getter]
    fn eps(&self) -> f32 { self.inner.eps }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = crate::python::ctx_for_tensor(&x.inner)?;
        Ok(PyTensor { inner: self.inner.forward_infer(&ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
    fn forward_train(
        &self,
        tape: &mut PyTape,
        x: &PyTrackedTensor,
    ) -> PyResult<(PyTrackedTensor, Vec<PyTrackedTensor>)> {
        let mut leaves = Vec::new();
        let y = self
            .inner
            .forward_train(&mut tape.inner, &x.inner, &mut leaves)
            .map_err(compute_err)?;
        Ok((
            PyTrackedTensor { inner: y },
            leaves.into_iter().map(|inner| PyTrackedTensor { inner }).collect(),
        ))
    }
}

#[pyclass(name = "LayerNorm")]
pub struct PyLayerNorm {
    inner: LayerNorm,
}

#[pymethods]
impl PyLayerNorm {
    #[new]
    #[pyo3(signature = (normalized_shape, eps=1e-5))]
    fn new(normalized_shape: usize, eps: f32) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: LayerNorm::new(&ctx, normalized_shape, eps).map_err(compute_err)? })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = crate::python::ctx_for_tensor(&x.inner)?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "GroupNorm")]
pub struct PyGroupNorm {
    inner: GroupNorm,
}

#[pymethods]
impl PyGroupNorm {
    #[new]
    #[pyo3(signature = (num_groups, num_channels, eps=1e-5))]
    fn new(num_groups: usize, num_channels: usize, eps: f32) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: GroupNorm::new(&ctx, num_groups, num_channels, eps).map_err(compute_err)? })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = crate::python::ctx_for_tensor(&x.inner)?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "BatchNorm1d")]
pub struct PyBatchNorm1d {
    inner: BatchNorm1d,
}

#[pymethods]
impl PyBatchNorm1d {
    #[new]
    #[pyo3(signature = (num_features, momentum=0.1, eps=1e-5))]
    fn new(num_features: usize, momentum: f32, eps: f32) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: BatchNorm1d::new(&ctx, num_features, momentum, eps).map_err(compute_err)? })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = crate::python::ctx_for_tensor(&x.inner)?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "BatchNorm2d")]
pub struct PyBatchNorm2d {
    inner: BatchNorm2d,
}

#[pymethods]
impl PyBatchNorm2d {
    #[new]
    #[pyo3(signature = (num_features, momentum=0.1, eps=1e-5))]
    fn new(num_features: usize, momentum: f32, eps: f32) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: BatchNorm2d::new(&ctx, num_features, momentum, eps).map_err(compute_err)? })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = crate::python::ctx_for_tensor(&x.inner)?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "InstanceNorm2d")]
pub struct PyInstanceNorm2d {
    inner: InstanceNorm2d,
}

#[pymethods]
impl PyInstanceNorm2d {
    #[new]
    #[pyo3(signature = (num_features, eps=1e-5))]
    fn new(num_features: usize, eps: f32) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: InstanceNorm2d::new(&ctx, num_features, eps).map_err(compute_err)? })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = crate::python::ctx_for_tensor(&x.inner)?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "Conv1d")]
pub struct PyConv1d {
    inner: Conv1d,
}

#[pymethods]
impl PyConv1d {
    #[new]
    #[pyo3(signature = (in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=true, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
        bias: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: Conv1d::new(
                &ctx, in_channels, out_channels, kernel_size, stride, padding, dilation, groups,
                bias, &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = crate::python::ctx_for_tensor(&x.inner)?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "Conv2d")]
pub struct PyConv2d {
    inner: Conv2d,
}

#[pymethods]
impl PyConv2d {
    #[new]
    #[pyo3(signature = (in_channels, out_channels, kernel_size, stride=[1, 1], padding=[0, 0], dilation=[1, 1], groups=1, bias=true, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
        bias: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: Conv2d::new(
                &ctx, in_channels, out_channels, kernel_size, stride, padding, dilation, groups,
                bias, &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = crate::python::ctx_for_tensor(&x.inner)?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "Conv3d")]
pub struct PyConv3d {
    inner: Conv3d,
}

#[pymethods]
impl PyConv3d {
    #[new]
    #[pyo3(signature = (in_channels, out_channels, kernel_size, stride=[1, 1, 1], padding=[0, 0, 0], bias=true, seed=42))]
    fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 3],
        stride: [usize; 3],
        padding: [usize; 3],
        bias: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: Conv3d::new(
                &ctx, in_channels, out_channels, kernel_size, stride, padding, bias, &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = crate::python::ctx_for_tensor(&x.inner)?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "ConvTranspose2d")]
pub struct PyConvTranspose2d {
    inner: ConvTranspose2d,
}

#[pymethods]
impl PyConvTranspose2d {
    #[new]
    #[pyo3(signature = (in_channels, out_channels, kernel_size, stride=[1, 1], padding=[0, 0], bias=true, seed=42))]
    fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        bias: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: ConvTranspose2d::new(
                &ctx, in_channels, out_channels, kernel_size, stride, padding, bias, &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = crate::python::ctx_for_tensor(&x.inner)?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "MaxPool2d", frozen)]
pub struct PyMaxPool2d { inner: MaxPool2d }

#[pymethods]
impl PyMaxPool2d {
    #[new]
    #[pyo3(signature = (kernel, stride=None, padding=[0, 0]))]
    fn new(kernel: [usize; 2], stride: Option<[usize; 2]>, padding: [usize; 2]) -> Self {
        Self { inner: MaxPool2d::new(kernel, stride.unwrap_or(kernel), padding) }
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = crate::python::ctx_for_tensor(&x.inner)?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "AvgPool2d", frozen)]
pub struct PyAvgPool2d { inner: AvgPool2d }

#[pymethods]
impl PyAvgPool2d {
    #[new]
    #[pyo3(signature = (kernel, stride=None, padding=[0, 0]))]
    fn new(kernel: [usize; 2], stride: Option<[usize; 2]>, padding: [usize; 2]) -> Self {
        Self { inner: AvgPool2d::new(kernel, stride.unwrap_or(kernel), padding) }
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = crate::python::ctx_for_tensor(&x.inner)?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "AdaptiveAvgPool2d", frozen)]
pub struct PyAdaptiveAvgPool2d { inner: AdaptiveAvgPool2d }

#[pymethods]
impl PyAdaptiveAvgPool2d {
    #[new]
    fn new(out_hw: [usize; 2]) -> Self { Self { inner: AdaptiveAvgPool2d::new(out_hw) } }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = crate::python::ctx_for_tensor(&x.inner)?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "Upsample2d", frozen)]
pub struct PyUpsample2d { inner: Upsample2d }

#[pymethods]
impl PyUpsample2d {
    #[new]
    #[pyo3(signature = (out_hw, mode="bilinear", align_corners=false))]
    fn new(out_hw: [usize; 2], mode: &str, align_corners: bool) -> PyResult<Self> {
        let m = match mode.to_ascii_lowercase().as_str() {
            "nearest" => InterpolateMode::Nearest,
            "bilinear" => InterpolateMode::Bilinear,
            other => return Err(PyValueError::new_err(format!("unknown mode '{other}'"))),
        };
        Ok(Self { inner: Upsample2d::new(out_hw, m, align_corners) })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = crate::python::ctx_for_tensor(&x.inner)?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "PixelShuffle", frozen)]
pub struct PyPixelShuffle { inner: PixelShuffle }

#[pymethods]
impl PyPixelShuffle {
    #[new]
    fn new(upscale_factor: usize) -> Self { Self { inner: PixelShuffle::new(upscale_factor) } }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = crate::python::ctx_for_tensor(&x.inner)?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "PixelUnshuffle", frozen)]
pub struct PyPixelUnshuffle { inner: PixelUnshuffle }

#[pymethods]
impl PyPixelUnshuffle {
    #[new]
    fn new(downscale_factor: usize) -> Self { Self { inner: PixelUnshuffle::new(downscale_factor) } }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = crate::python::ctx_for_tensor(&x.inner)?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "Pad2d", frozen)]
pub struct PyPad2d { inner: Pad2d }

#[pymethods]
impl PyPad2d {
    #[new]
    #[pyo3(signature = (pad, mode="zero"))]
    fn new(pad: [usize; 4], mode: &str) -> PyResult<Self> {
        let inner = match mode.to_ascii_lowercase().as_str() {
            "zero" | "constant" => Pad2d::zero(pad),
            "reflect" | "reflection" => Pad2d::reflection(pad),
            "replicate" | "replication" => Pad2d::replication(pad),
            other => return Err(PyValueError::new_err(format!("unknown pad mode '{other}'"))),
        };
        Ok(Self { inner })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = crate::python::ctx_for_tensor(&x.inner)?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "Dropout", frozen)]
pub struct PyDropout { inner: Dropout }

#[pymethods]
impl PyDropout {
    #[new]
    #[pyo3(signature = (p=0.5))]
    fn new(p: f32) -> Self { Self { inner: Dropout { p } } }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = crate::python::ctx_for_tensor(&x.inner)?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "Dropout2d", frozen)]
pub struct PyDropout2d { inner: Dropout2d }

#[pymethods]
impl PyDropout2d {
    #[new]
    #[pyo3(signature = (p=0.5))]
    fn new(p: f32) -> Self { Self { inner: Dropout2d::new(p) } }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = crate::python::ctx_for_tensor(&x.inner)?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "DropPath", frozen)]
pub struct PyDropPath { inner: DropPath }

#[pymethods]
impl PyDropPath {
    #[new]
    #[pyo3(signature = (drop_prob=0.1))]
    fn new(drop_prob: f32) -> Self { Self { inner: DropPath::new(drop_prob) } }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = crate::python::ctx_for_tensor(&x.inner)?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "PReLU")]
pub struct PyPReLU { inner: PReLU }

#[pymethods]
impl PyPReLU {
    #[new]
    #[pyo3(signature = (num_parameters=1, init=0.25))]
    fn new(num_parameters: usize, init: f32) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: PReLU::new(&ctx, num_parameters, init).map_err(compute_err)? })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = crate::python::ctx_for_tensor(&x.inner)?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "Flatten", frozen)]
pub struct PyFlatten { inner: Flatten }

#[pymethods]
impl PyFlatten {
    #[new]
    #[pyo3(signature = (start_dim=1))]
    fn new(start_dim: usize) -> Self { Self { inner: Flatten { start_dim } } }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = crate::python::ctx_for_tensor(&x.inner)?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

// ============================================================================
// Birkhoff Polytope / mHC Residual Projectors (Raon Helmert & Sinkhorn-Knopp)
// ============================================================================

#[pyfunction]
pub(super) fn build_helmert_basis(n: usize) -> PyResult<Vec<f32>> {
    rust_build_helmert_basis(n).map_err(compute_err)
}

#[pyclass(name = "RaonHelmertRadialProjector")]
pub struct PyRaonHelmertRadialProjector {
    inner: RaonHelmertRadialProjector,
}

#[pymethods]
impl PyRaonHelmertRadialProjector {
    #[new]
    #[pyo3(signature = (num_branches, eta=0.0))]
    fn new(num_branches: usize, eta: f32) -> PyResult<Self> {
        Ok(Self { inner: RaonHelmertRadialProjector::new(num_branches, eta).map_err(compute_err)? })
    }
    #[getter]
    fn method_name(&self) -> &'static str { self.inner.method_name() }
    #[getter]
    fn num_branches(&self) -> usize { self.inner.num_branches() }
    #[getter]
    fn param_len(&self) -> usize { self.inner.param_len() }
    #[getter]
    fn eta(&self) -> f32 { self.inner.eta() }
    fn helmert_q(&self) -> Vec<f32> { self.inner.helmert_q().to_vec() }
    fn project(&self, z_params: Vec<f32>) -> PyResult<Vec<f32>> {
        self.inner.project(&z_params).map_err(compute_err)
    }
    #[pyo3(signature = (z_params, eta_override=None))]
    fn project_detailed<'py>(
        &self,
        py: Python<'py>,
        z_params: Vec<f32>,
        eta_override: Option<f32>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (h, phi, e, rho, gamma) = self
            .inner
            .project_detailed(&z_params, eta_override)
            .map_err(compute_err)?;
        let d = PyDict::new(py);
        d.set_item("H", h)?;
        d.set_item("Phi", phi)?;
        d.set_item("E", e)?;
        d.set_item("rho", rho)?;
        d.set_item("gamma", gamma)?;
        Ok(d)
    }
}

#[pyclass(name = "SinkhornKnoppProjector")]
pub struct PySinkhornKnoppProjector {
    inner: SinkhornKnoppProjector,
}

#[pymethods]
impl PySinkhornKnoppProjector {
    #[new]
    #[pyo3(signature = (num_branches, iters=20))]
    fn new(num_branches: usize, iters: usize) -> PyResult<Self> {
        Ok(Self { inner: SinkhornKnoppProjector::new(num_branches, iters).map_err(compute_err)? })
    }
    #[getter]
    fn method_name(&self) -> &'static str { self.inner.method_name() }
    #[getter]
    fn num_branches(&self) -> usize { self.inner.num_branches() }
    #[getter]
    fn param_len(&self) -> usize { self.inner.param_len() }
    fn project(&self, params: Vec<f32>) -> PyResult<Vec<f32>> {
        self.inner.project(&params).map_err(compute_err)
    }
}

#[pyclass(name = "ManifoldHyperConnection")]
pub struct PyManifoldHyperConnection {
    inner: ManifoldHyperConnection,
}

#[pymethods]
impl PyManifoldHyperConnection {
    #[staticmethod]
    #[pyo3(signature = (num_branches, eta=0.0, seed=42))]
    fn raon_helmert(num_branches: usize, eta: f32, seed: u64) -> PyResult<Self> {
        Ok(Self {
            inner: ManifoldHyperConnection::new_raon_helmert(num_branches, eta, seed)
                .map_err(compute_err)?,
        })
    }
    #[staticmethod]
    #[pyo3(signature = (num_branches, iters=20, seed=42))]
    fn sinkhorn(num_branches: usize, iters: usize, seed: u64) -> PyResult<Self> {
        Ok(Self {
            inner: ManifoldHyperConnection::new_sinkhorn(num_branches, iters, seed)
                .map_err(compute_err)?,
        })
    }
    fn mixing_matrix(&self) -> PyResult<Vec<f32>> {
        self.inner.mixing_matrix().map_err(compute_err)
    }
}
