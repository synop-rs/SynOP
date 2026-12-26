//! PyO3 native extension module (`synop._core`) organized bottom-up by SynOP layer:
//! - `foundation`: Foundation Layer (`synop-dtype` + `synop-opschema`)
//! - `rl`: Layer 6 (`synop-framework::rl`)

mod audio;
mod autograd;
mod compute;
mod diagnostics;
mod dist;
mod dlpack;
mod fft;
mod foundation;
mod framework;
mod graph;
mod hal;
mod inspect;
mod io;
mod model;
mod nn;
mod rl;
mod rl_trainers;
mod serve;
mod sparse;
mod tensor;
mod three_d;
mod translate;
mod vision;

use std::sync::{Arc, OnceLock};

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use synop_compute::ops::{add as compute_add, softmax as compute_softmax};
use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::ScalarDType;
use synop_opschema::{CoreOpTableView, SCHEMA_ABI_VERSION};

use crate::Device;

pub(crate) fn cpu_ctx() -> PyResult<Arc<ComputeContext>> {
    static CTX: OnceLock<Arc<ComputeContext>> = OnceLock::new();
    if let Some(c) = CTX.get() {
        return Ok(Arc::clone(c));
    }
    let threads = synop_hal::CpuDevice::detect_physical_cores();
    let created = ComputeContext::cpu(threads)
        .map_err(|e| PyRuntimeError::new_err(format!("ComputeContext::cpu failed: {e:?}")))?;
    Ok(Arc::clone(CTX.get_or_init(|| created)))
}

static GLOBAL_ALLOW_TF32: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
type DeviceCtxMap = std::collections::BTreeMap<(u32, u32), Arc<ComputeContext>>;
static DEV_CTXS: OnceLock<std::sync::Mutex<DeviceCtxMap>> = OnceLock::new();

pub(crate) fn device_ctx(handle: synop_opschema::DeviceHandle) -> PyResult<Arc<ComputeContext>> {
    if handle.kind == synop_opschema::DeviceKind::CPU && handle.id.0 == 0 {
        return cpu_ctx();
    }
    let cache = DEV_CTXS.get_or_init(|| std::sync::Mutex::new(std::collections::BTreeMap::new()));
    let key = (handle.kind.0, handle.id.0);
    let mut guard = cache
        .lock()
        .map_err(|_| PyRuntimeError::new_err("device context cache mutex poisoned"))?;
    if let Some(existing) = guard.get(&key) {
        return Ok(Arc::clone(existing));
    }
    let created = ComputeContext::open(handle).map_err(|e| {
        PyRuntimeError::new_err(format!("ComputeContext::open({handle:?}) failed: {e:?}"))
    })?;
    created.set_allow_tf32(GLOBAL_ALLOW_TF32.load(std::sync::atomic::Ordering::Relaxed));
    guard.insert(key, Arc::clone(&created));
    Ok(created)
}

pub(crate) fn auto_ctx() -> PyResult<Arc<ComputeContext>> {
    let devices = ComputeContext::enumerate_available_devices().map_err(|e| {
        PyRuntimeError::new_err(format!("enumerate_available_devices failed: {e:?}"))
    })?;
    if let Some(accel) = devices
        .iter()
        .find(|d| d.handle().kind != synop_opschema::DeviceKind::CPU)
    {
        return device_ctx(accel.handle());
    }
    cpu_ctx()
}

fn parse_device_handle(spec: &str) -> PyResult<Option<synop_opschema::DeviceHandle>> {
    use synop_opschema::{DeviceHandle, DeviceId, DeviceKind};
    let lower = spec.trim().to_ascii_lowercase();
    if lower.is_empty() || lower == "cpu" {
        return Ok(Some(DeviceHandle::cpu(0)));
    }
    if lower == "auto" {
        return Ok(None);
    }
    let (kind_str, idx_str) = match lower.split_once(':') {
        Some((k, i)) => (k, Some(i)),
        None => (lower.as_str(), None),
    };
    let idx: u32 = match idx_str {
        Some(s) => s.parse().map_err(|_| {
            PyValueError::new_err(format!("invalid device ordinal in '{spec}'"))
        })?,
        None => 0,
    };
    let kind = match kind_str {
        "cpu" => DeviceKind::CPU,
        "cuda" => DeviceKind::CUDA,
        "rocm" | "hip" => DeviceKind::ROCM,
        "metal" | "mps" => DeviceKind::METAL,
        "vulkan" => DeviceKind::VULKAN,
        "tpu" => DeviceKind::TPU,
        "npu" => DeviceKind::NPU,
        "webgpu" | "wgpu" => DeviceKind::WEBGPU,
        _ => {
            return Err(PyValueError::new_err(format!(
                "unsupported device '{spec}' (expected 'auto', 'cpu', 'cuda[:idx]', 'rocm[:idx]', 'metal[:idx]', 'vulkan[:idx]', 'tpu[:idx]', 'npu[:idx]', 'webgpu[:idx]')"
            )));
        }
    };
    Ok(Some(DeviceHandle::new(kind, DeviceId(idx))))
}

pub(crate) fn py_device_to_handle(dev: Device) -> PyResult<synop_opschema::DeviceHandle> {
    use synop_opschema::{DeviceHandle, DeviceId, DeviceKind};
    let to_u32 = |idx: usize| -> PyResult<u32> {
        u32::try_from(idx)
            .map_err(|_| PyValueError::new_err(format!("device ordinal {idx} exceeds u32")))
    };
    Ok(match dev {
        Device::Cpu => DeviceHandle::cpu(0),
        Device::Cuda(i) => DeviceHandle::new(DeviceKind::CUDA, DeviceId(to_u32(i)?)),
        Device::Rocm(i) => DeviceHandle::new(DeviceKind::ROCM, DeviceId(to_u32(i)?)),
        Device::Metal(i) => DeviceHandle::new(DeviceKind::METAL, DeviceId(to_u32(i)?)),
        Device::Vulkan(i) => DeviceHandle::new(DeviceKind::VULKAN, DeviceId(to_u32(i)?)),
        Device::Tpu(i) => DeviceHandle::new(DeviceKind::TPU, DeviceId(to_u32(i)?)),
        Device::Npu(i) => DeviceHandle::new(DeviceKind::NPU, DeviceId(to_u32(i)?)),
    })
}

pub(crate) fn ctx_for_tensor(t: &DenseTensor) -> PyResult<Arc<ComputeContext>> {
    device_ctx(t.buffer().device())
}

pub(crate) fn handle_to_py_device(handle: synop_opschema::DeviceHandle) -> PyDevice {
    use synop_opschema::DeviceKind;
    let idx = handle.id.0 as usize;
    let inner = match handle.kind {
        DeviceKind::CPU => Device::Cpu,
        DeviceKind::CUDA => Device::Cuda(idx),
        DeviceKind::ROCM => Device::Rocm(idx),
        DeviceKind::METAL => Device::Metal(idx),
        DeviceKind::VULKAN => Device::Vulkan(idx),
        DeviceKind::TPU => Device::Tpu(idx),
        DeviceKind::NPU => Device::Npu(idx),
        _ => Device::Cpu,
    };
    PyDevice { inner }
}

pub(crate) fn ctx_for_py_device(
    device: Option<&Bound<'_, PyAny>>,
) -> PyResult<Arc<ComputeContext>> {
    let Some(obj) = device else {
        return cpu_ctx();
    };
    if let Ok(py_dev) = obj.extract::<PyRef<'_, PyDevice>>() {
        let handle = py_device_to_handle(py_dev.inner)?;
        return device_ctx(handle);
    }
    if let Ok(spec) = obj.extract::<String>() {
        return match parse_device_handle(&spec)? {
            Some(handle) => device_ctx(handle),
            None => auto_ctx(),
        };
    }
    Err(PyValueError::new_err(
        "device must be None, a synop.Device, or a device string ('auto', 'cpu', 'cuda[:i]', 'rocm[:i]', 'metal[:i]', 'vulkan[:i]', 'tpu[:i]', 'npu[:i]')",
    ))
}

/// Python-facing target compute device (`synop.Device`).
#[pyclass(name = "Device", frozen)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PyDevice {
    inner: Device,
}

#[pymethods]
impl PyDevice {
    #[staticmethod]
    fn cpu() -> Self {
        Self { inner: Device::Cpu }
    }
    #[staticmethod]
    #[pyo3(signature = (index=0))]
    fn cuda(index: usize) -> Self {
        Self {
            inner: Device::Cuda(index),
        }
    }
    #[staticmethod]
    #[pyo3(signature = (index=0))]
    fn rocm(index: usize) -> Self {
        Self {
            inner: Device::Rocm(index),
        }
    }
    #[staticmethod]
    #[pyo3(signature = (index=0))]
    fn metal(index: usize) -> Self {
        Self {
            inner: Device::Metal(index),
        }
    }
    #[staticmethod]
    #[pyo3(signature = (index=0))]
    fn vulkan(index: usize) -> Self {
        Self {
            inner: Device::Vulkan(index),
        }
    }
    #[staticmethod]
    #[pyo3(signature = (index=0))]
    fn tpu(index: usize) -> Self {
        Self {
            inner: Device::Tpu(index),
        }
    }
    #[staticmethod]
    #[pyo3(signature = (index=0))]
    fn npu(index: usize) -> Self {
        Self {
            inner: Device::Npu(index),
        }
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            Device::Cpu => "cpu",
            Device::Cuda(_) => "cuda",
            Device::Rocm(_) => "rocm",
            Device::Metal(_) => "metal",
            Device::Vulkan(_) => "vulkan",
            Device::Tpu(_) => "tpu",
            Device::Npu(_) => "npu",
        }
    }

    fn __str__(&self) -> String {
        self.inner.to_string()
    }
    fn __repr__(&self) -> String {
        format!("Device('{}')", self.inner)
    }
    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
}

/// Native Rust `DenseTensor` exposed to Python (`synop.Tensor`).
#[pyclass(name = "Tensor")]
#[derive(Clone)]
pub struct PyTensor {
    pub(crate) inner: DenseTensor,
}

#[pymethods]
impl PyTensor {
    #[staticmethod]
    #[pyo3(signature = (data, shape, device=None))]
    fn from_list(
        data: Vec<f32>,
        shape: Vec<i64>,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let expected: i64 = shape.iter().product();
        if expected < 0 || (expected as usize) != data.len() {
            return Err(PyValueError::new_err(format!(
                "data length {} does not match shape {shape:?}",
                data.len()
            )));
        }
        let ctx = ctx_for_py_device(device)?;
        let t = DenseTensor::from_f32_slice(&ctx, &shape, &data)
            .map_err(|e| PyRuntimeError::new_err(format!("DenseTensor::from_f32_slice: {e:?}")))?;
        Ok(Self { inner: t })
    }

    #[staticmethod]
    #[pyo3(signature = (data, shape, device=None))]
    fn from_i32_list(
        data: Vec<i32>,
        shape: Vec<i64>,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let expected: i64 = shape.iter().product();
        if expected < 0 || (expected as usize) != data.len() {
            return Err(PyValueError::new_err(format!(
                "data length {} does not match shape {shape:?}",
                data.len()
            )));
        }
        let ctx = ctx_for_py_device(device)?;
        let t = DenseTensor::from_slice::<i32>(&ctx, &shape, &data)
            .map_err(|e| PyRuntimeError::new_err(format!("from_i32_list: {e:?}")))?;
        Ok(Self { inner: t })
    }

    #[staticmethod]
    #[pyo3(signature = (data, shape, device=None))]
    fn from_u32_list(
        data: Vec<u32>,
        shape: Vec<i64>,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let expected: i64 = shape.iter().product();
        if expected < 0 || (expected as usize) != data.len() {
            return Err(PyValueError::new_err(format!(
                "data length {} does not match shape {shape:?}",
                data.len()
            )));
        }
        let ctx = ctx_for_py_device(device)?;
        let t = DenseTensor::from_slice::<u32>(&ctx, &shape, &data)
            .map_err(|e| PyRuntimeError::new_err(format!("from_u32_list: {e:?}")))?;
        Ok(Self { inner: t })
    }

    #[staticmethod]
    #[pyo3(signature = (data, shape, device=None))]
    fn from_f64_list(
        data: Vec<f64>,
        shape: Vec<i64>,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let expected: i64 = shape.iter().product();
        if expected < 0 || (expected as usize) != data.len() {
            return Err(PyValueError::new_err(format!(
                "data length {} does not match shape {shape:?}",
                data.len()
            )));
        }
        let ctx = ctx_for_py_device(device)?;
        let mut bytes = Vec::with_capacity(data.len() * 8);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let t = DenseTensor::from_raw_bytes(
            &ctx,
            &shape,
            synop_dtype::StorageFormat::Dense(ScalarDType::F64),
            &bytes,
        )
        .map_err(|e| PyRuntimeError::new_err(format!("from_f64_list: {e:?}")))?;
        Ok(Self { inner: t })
    }

    #[staticmethod]
    #[pyo3(signature = (data, shape, device=None))]
    fn from_i64_list(
        data: Vec<i64>,
        shape: Vec<i64>,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let expected: i64 = shape.iter().product();
        if expected < 0 || (expected as usize) != data.len() {
            return Err(PyValueError::new_err(format!(
                "data length {} does not match shape {shape:?}",
                data.len()
            )));
        }
        let ctx = ctx_for_py_device(device)?;
        let mut bytes = Vec::with_capacity(data.len() * 8);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let t = DenseTensor::from_raw_bytes(
            &ctx,
            &shape,
            synop_dtype::StorageFormat::Dense(ScalarDType::I64),
            &bytes,
        )
        .map_err(|e| PyRuntimeError::new_err(format!("from_i64_list: {e:?}")))?;
        Ok(Self { inner: t })
    }

    #[staticmethod]
    #[pyo3(signature = (data, shape, device=None))]
    fn from_bool_list(
        data: Vec<bool>,
        shape: Vec<i64>,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let expected: i64 = shape.iter().product();
        if expected < 0 || (expected as usize) != data.len() {
            return Err(PyValueError::new_err(format!(
                "data length {} does not match shape {shape:?}",
                data.len()
            )));
        }
        let ctx = ctx_for_py_device(device)?;
        let bytes: Vec<u8> = data.into_iter().map(u8::from).collect();
        let t = DenseTensor::from_raw_bytes(
            &ctx,
            &shape,
            synop_dtype::StorageFormat::Dense(ScalarDType::Bool),
            &bytes,
        )
        .map_err(|e| PyRuntimeError::new_err(format!("from_bool_list: {e:?}")))?;
        Ok(Self { inner: t })
    }

    #[staticmethod]
    #[pyo3(signature = (data, shape, dtype="float32", device=None))]
    fn from_bytes(
        data: &[u8],
        shape: Vec<i64>,
        dtype: &str,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let dt = parse_scalar_dtype(dtype)?;
        let ctx = ctx_for_py_device(device)?;
        let t = DenseTensor::from_raw_bytes(
            &ctx,
            &shape,
            synop_dtype::StorageFormat::Dense(dt),
            data,
        )
        .map_err(|e| PyRuntimeError::new_err(format!("from_bytes({dtype}): {e:?}")))?;
        Ok(Self { inner: t })
    }

    fn to_bytes(&self, py: Python<'_>) -> PyResult<Py<pyo3::types::PyBytes>> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let raw = self
            .inner
            .to_raw_bytes(&ctx)
            .map_err(|e| PyRuntimeError::new_err(format!("to_bytes: {e:?}")))?;
        Ok(pyo3::types::PyBytes::new(py, &raw).unbind())
    }

    #[staticmethod]
    #[pyo3(signature = (shape, device=None, dtype=None))]
    fn zeros(
        shape: Vec<i64>,
        device: Option<&Bound<'_, PyAny>>,
        dtype: Option<&str>,
    ) -> PyResult<Self> {
        let ctx = ctx_for_py_device(device)?;
        let dt = match dtype {
            None => ScalarDType::F32,
            Some(s) => parse_scalar_dtype(s)?,
        };
        let t = DenseTensor::zeros(&ctx, &shape, dt)
            .map_err(|e| PyRuntimeError::new_err(format!("DenseTensor::zeros: {e:?}")))?;
        Ok(Self { inner: t })
    }

    #[staticmethod]
    #[pyo3(signature = (shape, device=None))]
    fn ones(shape: Vec<i64>, device: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let numel: i64 = shape.iter().product();
        if numel < 0 {
            return Err(PyValueError::new_err(format!("invalid shape {shape:?}")));
        }
        Self::from_list(vec![1.0f32; numel as usize], shape, device)
    }

    #[getter]
    fn shape(&self) -> Vec<i64> {
        self.inner.dims()[..self.inner.rank()]
            .iter()
            .map(|&d| d as i64)
            .collect()
    }

    #[getter]
    fn numel(&self) -> usize {
        self.inner.numel()
    }

    #[getter]
    fn dtype(&self) -> foundation::PyDType {
        foundation::PyDType {
            inner: self.inner.dtype(),
        }
    }

    #[getter]
    fn device(&self) -> PyDevice {
        handle_to_py_device(self.inner.buffer().device())
    }

    /// Moves this tensor to any hardware backend (`"auto"`, `"cpu"`, `"cuda[:i]"`, `"rocm[:i]"`,
    /// `"metal[:i]"`, `"vulkan[:i]"`, `"tpu[:i]"`, `"npu[:i]"`, or `synop.Device`).
    /// Zero-copy when already resident on the target device.
    fn to(&self, device: &Bound<'_, PyAny>) -> PyResult<Self> {
        let src_handle = self.inner.buffer().device();
        let dst_ctx = ctx_for_py_device(Some(device))?;
        if src_handle == dst_ctx.device_handle() {
            return Ok(self.clone());
        }
        let src_ctx = device_ctx(src_handle)?;
        let moved = self
            .inner
            .to_device(&src_ctx, &dst_ctx)
            .map_err(|e| PyRuntimeError::new_err(format!("Tensor.to: {e:?}")))?;
        Ok(Self { inner: moved })
    }

    /// Moves this tensor back to CPU host memory (zero-copy if already on CPU).
    fn cpu(&self) -> PyResult<Self> {
        let src_handle = self.inner.buffer().device();
        let dst_ctx = cpu_ctx()?;
        if src_handle == dst_ctx.device_handle() {
            return Ok(self.clone());
        }
        let src_ctx = device_ctx(src_handle)?;
        let moved = self
            .inner
            .to_device(&src_ctx, &dst_ctx)
            .map_err(|e| PyRuntimeError::new_err(format!("Tensor.cpu: {e:?}")))?;
        Ok(Self { inner: moved })
    }

    /// Casts this tensor to any of the 34 `ScalarDType`s (including F32/F64/BF16/F16,
    /// all FP8 variants, I8..I64, U8..U64, Bool, C32/BC32/C64/C128) on its resident device.
    fn cast(&self, dtype: &str) -> PyResult<Self> {
        let dt = parse_scalar_dtype(dtype)?;
        if self.inner.dtype() == dt {
            return Ok(self.clone());
        }
        let ctx = device_ctx(self.inner.buffer().device())?;
        let src = self
            .inner
            .contiguous(&ctx)
            .map_err(|e| PyRuntimeError::new_err(format!("Tensor.cast contiguous: {e:?}")))?;
        let out = src
            .cast(&ctx, dt)
            .map_err(|e| PyRuntimeError::new_err(format!("Tensor.cast: {e:?}")))?;
        Ok(Self { inner: out })
    }

    fn tolist(&self, py: Python<'_>) -> PyResult<PyObject> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let to_err = |e: synop_compute::ComputeError| PyRuntimeError::new_err(format!("tolist: {e:?}"));
        let t = self.inner.contiguous(&ctx).map_err(to_err)?;
        match t.dtype() {
            ScalarDType::F32 => Ok(t.to_f32_vec(&ctx).map_err(to_err)?.into_pyobject(py)?.into_any().unbind()),
            ScalarDType::F64 => Ok(t.to_vec::<f64>(&ctx).map_err(to_err)?.into_pyobject(py)?.into_any().unbind()),
            ScalarDType::I64 => Ok(t.to_vec::<i64>(&ctx).map_err(to_err)?.into_pyobject(py)?.into_any().unbind()),
            ScalarDType::I32 | ScalarDType::QInt32 => {
                let raw = t.to_raw_bytes(&ctx).map_err(to_err)?;
                let vals: Vec<i32> = raw
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                Ok(vals.into_pyobject(py)?.into_any().unbind())
            }
            ScalarDType::U32 => Ok(t.to_vec::<u32>(&ctx).map_err(to_err)?.into_pyobject(py)?.into_any().unbind()),
            ScalarDType::U64 => Ok(t.to_vec::<u64>(&ctx).map_err(to_err)?.into_pyobject(py)?.into_any().unbind()),
            ScalarDType::U16 => {
                let raw = t.to_raw_bytes(&ctx).map_err(to_err)?;
                let vals: Vec<u16> = raw
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect();
                Ok(vals.into_pyobject(py)?.into_any().unbind())
            }
            ScalarDType::I16 => {
                let raw = self.inner.to_raw_bytes(&ctx).map_err(to_err)?;
                let vals: Vec<i16> = raw
                    .chunks_exact(2)
                    .map(|c| i16::from_le_bytes([c[0], c[1]]))
                    .collect();
                Ok(vals.into_pyobject(py)?.into_any().unbind())
            }
            ScalarDType::U128 => {
                let raw = self.inner.to_raw_bytes(&ctx).map_err(to_err)?;
                let vals: Vec<u128> = raw
                    .chunks_exact(16)
                    .map(|c| {
                        let mut b = [0u8; 16];
                        b.copy_from_slice(c);
                        u128::from_le_bytes(b)
                    })
                    .collect();
                Ok(vals.into_pyobject(py)?.into_any().unbind())
            }
            ScalarDType::I128 => {
                let raw = self.inner.to_raw_bytes(&ctx).map_err(to_err)?;
                let vals: Vec<i128> = raw
                    .chunks_exact(16)
                    .map(|c| {
                        let mut b = [0u8; 16];
                        b.copy_from_slice(c);
                        i128::from_le_bytes(b)
                    })
                    .collect();
                Ok(vals.into_pyobject(py)?.into_any().unbind())
            }
            ScalarDType::U8 | ScalarDType::QUInt8 => {
                let raw = self.inner.to_raw_bytes(&ctx).map_err(to_err)?;
                Ok(raw.into_pyobject(py)?.into_any().unbind())
            }
            ScalarDType::I8 | ScalarDType::QInt8 => {
                let raw = self.inner.to_raw_bytes(&ctx).map_err(to_err)?;
                let vals: Vec<i8> = raw.into_iter().map(|b| b as i8).collect();
                Ok(vals.into_pyobject(py)?.into_any().unbind())
            }
            ScalarDType::Bool => Ok(self.inner.to_vec::<bool>(&ctx).map_err(to_err)?.into_pyobject(py)?.into_any().unbind()),
            ScalarDType::F16 => {
                let raw = self.inner.to_raw_bytes(&ctx).map_err(to_err)?;
                let vals: Vec<f32> = raw
                    .chunks_exact(2)
                    .map(|c| synop_dtype::ScalarCodec::to_f32(synop_dtype::F16::from_bits(u16::from_le_bytes([c[0], c[1]]))))
                    .collect();
                Ok(vals.into_pyobject(py)?.into_any().unbind())
            }
            ScalarDType::BF16 => {
                let raw = self.inner.to_raw_bytes(&ctx).map_err(to_err)?;
                let vals: Vec<f32> = raw
                    .chunks_exact(2)
                    .map(|c| synop_dtype::ScalarCodec::to_f32(synop_dtype::BF16::from_bits(u16::from_le_bytes([c[0], c[1]]))))
                    .collect();
                Ok(vals.into_pyobject(py)?.into_any().unbind())
            }
            ScalarDType::TF32 => {
                let raw = self.inner.to_raw_bytes(&ctx).map_err(to_err)?;
                let vals: Vec<f32> = raw
                    .chunks_exact(4)
                    .map(|c| synop_dtype::ScalarCodec::to_f32(synop_dtype::TF32::from_bits_canonicalized(u32::from_le_bytes([c[0], c[1], c[2], c[3]]))))
                    .collect();
                Ok(vals.into_pyobject(py)?.into_any().unbind())
            }
            ScalarDType::F128 => {
                let raw = self.inner.to_raw_bytes(&ctx).map_err(to_err)?;
                let vals: Vec<f64> = raw
                    .chunks_exact(16)
                    .map(|c| {
                        let mut b = [0u8; 16];
                        b.copy_from_slice(c);
                        let bits = u128::from_le_bytes(b);
                        let sign = ((bits >> 127) & 1) as u64;
                        let exp = ((bits >> 112) & 0x7FFF) as i32;
                        let mant = bits & ((1u128 << 112) - 1);
                        let f64_bits: u64 = if exp == 0x7FFF {
                            (sign << 63) | (0x7FFu64 << 52) | if mant != 0 { 1 } else { 0 }
                        } else if exp == 0 && mant == 0 {
                            sign << 63
                        } else {
                            let unbiased = exp - 16383;
                            let f64_exp = unbiased + 1023;
                            if f64_exp >= 2047 {
                                (sign << 63) | (0x7FFu64 << 52)
                            } else if f64_exp <= 0 {
                                sign << 63
                            } else {
                                (sign << 63) | ((f64_exp as u64) << 52) | ((mant >> 60) as u64)
                            }
                        };
                        f64::from_bits(f64_bits)
                    })
                    .collect();
                Ok(vals.into_pyobject(py)?.into_any().unbind())
            }
            dt @ (ScalarDType::F8E4M3FN
            | ScalarDType::F8E5M2
            | ScalarDType::F8E4M3FNUZ
            | ScalarDType::F8E5M2FNUZ
            | ScalarDType::F8E8M0FNU
            | ScalarDType::F8E5M3FNU
            | ScalarDType::F8E3M4
            | ScalarDType::F8E4M3
            | ScalarDType::F8E4M3B11FNUZ) => {
                let spec = dt
                    .float_spec()
                    .ok_or_else(|| PyRuntimeError::new_err(format!("missing float_spec for {dt:?}")))?;
                let raw = self.inner.to_raw_bytes(&ctx).map_err(to_err)?;
                let mut vals = Vec::with_capacity(raw.len());
                for b in raw {
                    let v = synop_dtype::GenericSoftFloatEngine::decode_to_f32(spec, u32::from(b))
                        .map_err(|e| PyRuntimeError::new_err(format!("tolist {dt:?}: {e:?}")))?;
                    vals.push(v);
                }
                Ok(vals.into_pyobject(py)?.into_any().unbind())
            }
            ScalarDType::BC32 => {
                let raw = self.inner.to_raw_bytes(&ctx).map_err(to_err)?;
                let list = pyo3::types::PyList::empty(py);
                for c in raw.chunks_exact(4) {
                    let re = synop_dtype::ScalarCodec::to_f32(synop_dtype::BF16::from_bits(u16::from_le_bytes([c[0], c[1]])));
                    let im = synop_dtype::ScalarCodec::to_f32(synop_dtype::BF16::from_bits(u16::from_le_bytes([c[2], c[3]])));
                    list.append(pyo3::types::PyComplex::from_doubles(py, f64::from(re), f64::from(im)))?;
                }
                Ok(list.into_any().unbind())
            }
            ScalarDType::C32 => {
                let raw = self.inner.to_raw_bytes(&ctx).map_err(to_err)?;
                let list = pyo3::types::PyList::empty(py);
                for c in raw.chunks_exact(4) {
                    let re = synop_dtype::ScalarCodec::to_f32(synop_dtype::F16::from_bits(u16::from_le_bytes([c[0], c[1]])));
                    let im = synop_dtype::ScalarCodec::to_f32(synop_dtype::F16::from_bits(u16::from_le_bytes([c[2], c[3]])));
                    list.append(pyo3::types::PyComplex::from_doubles(py, f64::from(re), f64::from(im)))?;
                }
                Ok(list.into_any().unbind())
            }
            ScalarDType::C64 => {
                let raw = self.inner.to_raw_bytes(&ctx).map_err(to_err)?;
                let list = pyo3::types::PyList::empty(py);
                for c in raw.chunks_exact(8) {
                    let re = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    let im = f32::from_le_bytes([c[4], c[5], c[6], c[7]]);
                    list.append(pyo3::types::PyComplex::from_doubles(py, f64::from(re), f64::from(im)))?;
                }
                Ok(list.into_any().unbind())
            }
            ScalarDType::C128 => {
                let raw = self.inner.to_raw_bytes(&ctx).map_err(to_err)?;
                let list = pyo3::types::PyList::empty(py);
                for c in raw.chunks_exact(16) {
                    let re = f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                    let im = f64::from_le_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]);
                    list.append(pyo3::types::PyComplex::from_doubles(py, re, im))?;
                }
                Ok(list.into_any().unbind())
            }
            ScalarDType::C256 => {
                let raw = self.inner.to_raw_bytes(&ctx).map_err(to_err)?;
                let decode_f128 = |slice: &[u8]| -> f64 {
                    let mut b = [0u8; 16];
                    b.copy_from_slice(slice);
                    let bits = u128::from_le_bytes(b);
                    let sign = ((bits >> 127) & 1) as u64;
                    let exp = ((bits >> 112) & 0x7FFF) as i32;
                    let mant = bits & ((1u128 << 112) - 1);
                    let f64_bits: u64 = if exp == 0x7FFF {
                        (sign << 63) | (0x7FFu64 << 52) | if mant != 0 { 1 } else { 0 }
                    } else if exp == 0 && mant == 0 {
                        sign << 63
                    } else {
                        let f64_exp = (exp - 16383) + 1023;
                        if f64_exp >= 2047 {
                            (sign << 63) | (0x7FFu64 << 52)
                        } else if f64_exp <= 0 {
                            sign << 63
                        } else {
                            (sign << 63) | ((f64_exp as u64) << 52) | ((mant >> 60) as u64)
                        }
                    };
                    f64::from_bits(f64_bits)
                };
                let list = pyo3::types::PyList::empty(py);
                for c in raw.chunks_exact(32) {
                    let re = decode_f128(&c[0..16]);
                    let im = decode_f128(&c[16..32]);
                    list.append(pyo3::types::PyComplex::from_doubles(py, re, im))?;
                }
                Ok(list.into_any().unbind())
            }
        }
    }

    fn add(&self, other: &Self) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = compute_add(&ctx, &self.inner, &other.inner)
            .map_err(|e| PyRuntimeError::new_err(format!("add: {e:?}")))?;
        Ok(Self { inner: out })
    }

    #[pyo3(signature = (other, transpose_b=false))]
    fn matmul(&self, other: &Self, transpose_b: bool) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = synop_compute::matmul_ex(&ctx, &self.inner, &other.inner, false, transpose_b)
            .map_err(|e| PyRuntimeError::new_err(format!("matmul: {e:?}")))?;
        Ok(Self { inner: out })
    }

    fn softmax(&self) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = compute_softmax(&ctx, &self.inner)
            .map_err(|e| PyRuntimeError::new_err(format!("softmax: {e:?}")))?;
        Ok(Self { inner: out })
    }

    fn reshape(&self, new_shape: Vec<i64>) -> PyResult<Self> {
        let src = if self.inner.is_contiguous() {
            self.inner.clone()
        } else {
            let ctx = ctx_for_tensor(&self.inner)?;
            self.inner
                .contiguous(&ctx)
                .map_err(|e| PyRuntimeError::new_err(format!("reshape contiguous: {e:?}")))?
        };
        let out = src
            .reshape(&new_shape)
            .map_err(|e| PyValueError::new_err(format!("reshape: {e:?}")))?;
        Ok(Self { inner: out })
    }

    /// O(1) zero-copy strided permutation view (no memory allocation or kernel launch!).
    fn permute(&self, perm: Vec<usize>) -> PyResult<Self> {
        let out = self
            .inner
            .permute_view(&perm)
            .map_err(|e| PyValueError::new_err(format!("permute: {e:?}")))?;
        Ok(Self { inner: out })
    }

    /// O(1) zero-copy strided slice view along `dim` (`[start:end:step]`, default `step=1`).
    #[pyo3(signature = (dim, start, end, step=1))]
    fn slice(&self, dim: usize, start: usize, end: usize, step: usize) -> PyResult<Self> {
        let out = self
            .inner
            .slice_view(dim, start, end, step)
            .map_err(|e| PyValueError::new_err(format!("slice: {e:?}")))?;
        Ok(Self { inner: out })
    }

    /// O(1) zero-copy broadcast view (`expand`) with 0-stride singleton dimensions.
    fn expand(&self, new_shape: Vec<i64>) -> PyResult<Self> {
        let out = self
            .inner
            .expand_view(&new_shape)
            .map_err(|e| PyValueError::new_err(format!("expand: {e:?}")))?;
        Ok(Self { inner: out })
    }

    fn is_contiguous(&self) -> bool {
        self.inner.is_contiguous()
    }

    fn contiguous(&self) -> PyResult<Self> {
        if self.inner.is_contiguous() {
            return Ok(self.clone());
        }
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = self
            .inner
            .contiguous(&ctx)
            .map_err(|e| PyRuntimeError::new_err(format!("contiguous: {e:?}")))?;
        Ok(Self { inner: out })
    }

    #[getter]
    fn strides(&self) -> Vec<i64> {
        self.inner.strides_slice().to_vec()
    }

    fn flip(&self, dims: Vec<isize>) -> PyResult<Self> {
        let rank = self.inner.rank();
        let norm_dims: Vec<usize> = dims.into_iter().map(|d| norm_dim(d, rank)).collect::<PyResult<_>>()?;
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = synop_compute::flip(&ctx, &self.inner, &norm_dims)
            .map_err(|e| PyRuntimeError::new_err(format!("flip: {e:?}")))?;
        Ok(Self { inner: out })
    }

    #[pyo3(signature = (shift, dim=-1))]
    fn roll(&self, shift: isize, dim: isize) -> PyResult<Self> {
        let d = norm_dim(dim, self.inner.rank())?;
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = synop_compute::roll(&ctx, &self.inner, shift, d)
            .map_err(|e| PyRuntimeError::new_err(format!("roll: {e:?}")))?;
        Ok(Self { inner: out })
    }

    fn view(&self, new_shape: Vec<i64>) -> PyResult<Self> {
        let out = self
            .inner
            .reshape(&new_shape)
            .map_err(|e| PyValueError::new_err(format!("view: {e:?}")))?;
        Ok(Self { inner: out })
    }

    /// O(1) zero-copy strided transpose view swapping `dim0` and `dim1`.
    fn transpose(&self, dim0: isize, dim1: isize) -> PyResult<Self> {
        let rank = self.inner.rank();
        let d0 = norm_dim(dim0, rank)?;
        let d1 = norm_dim(dim1, rank)?;
        let out = self
            .inner
            .transpose_view(d0, d1)
            .map_err(|e| PyValueError::new_err(format!("transpose: {e:?}")))?;
        Ok(Self { inner: out })
    }

    fn item(&self) -> PyResult<f64> {
        if self.inner.numel() != 1 {
            return Err(PyValueError::new_err(format!(
                "item() requires a 1-element tensor, got {} elements",
                self.inner.numel()
            )));
        }
        let ctx = ctx_for_tensor(&self.inner)?;
        let vals = self
            .inner
            .to_f32_vec(&ctx)
            .map_err(|e| PyRuntimeError::new_err(format!("item: {e:?}")))?;
        Ok(vals[0] as f64)
    }

    #[pyo3(signature = (dim=None, keepdim=false))]
    fn sum(&self, dim: Option<usize>, keepdim: bool) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = match dim {
            Some(d) => synop_compute::sum_dim(&ctx, &self.inner, d, keepdim),
            None => {
                let flat = self.inner.reshape(&[self.inner.numel() as i64]).map_err(|e| {
                    PyRuntimeError::new_err(format!("sum reshape: {e:?}"))
                })?;
                synop_compute::sum_dim(&ctx, &flat, 0, keepdim)
            }
        }
        .map_err(|e| PyRuntimeError::new_err(format!("sum: {e:?}")))?;
        Ok(Self { inner: out })
    }

    #[pyo3(signature = (dim=None, keepdim=false))]
    fn mean(&self, dim: Option<usize>, keepdim: bool) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = match dim {
            Some(d) => synop_compute::mean_dim(&ctx, &self.inner, d, keepdim),
            None => {
                let flat = self.inner.reshape(&[self.inner.numel() as i64]).map_err(|e| {
                    PyRuntimeError::new_err(format!("mean reshape: {e:?}"))
                })?;
                synop_compute::mean_dim(&ctx, &flat, 0, keepdim)
            }
        }
        .map_err(|e| PyRuntimeError::new_err(format!("mean: {e:?}")))?;
        Ok(Self { inner: out })
    }

    #[pyo3(signature = (stream=None))]
    fn __dlpack__(&self, py: Python<'_>, stream: Option<&Bound<'_, PyAny>>) -> PyResult<PyObject> {
        let _ = stream;
        if self.inner.is_contiguous() {
            dlpack::export_dlpack(py, &self.inner)
        } else {
            let ctx = ctx_for_tensor(&self.inner)?;
            let c = self
                .inner
                .contiguous(&ctx)
                .map_err(|e| PyRuntimeError::new_err(format!("__dlpack__ contiguous: {e:?}")))?;
            dlpack::export_dlpack(py, &c)
        }
    }

    fn __dlpack_device__(&self) -> PyResult<(i32, i32)> {
        dlpack::dlpack_device_tuple(&self.inner)
    }

    fn quantize(&self, scheme: &foundation::PyQuantScheme) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = self
            .inner
            .quantize(&ctx, scheme.inner)
            .map_err(|e| PyRuntimeError::new_err(format!("quantize: {e:?}")))?;
        Ok(Self { inner: out })
    }

    #[pyo3(signature = (dtype=None))]
    fn dequantize(&self, dtype: Option<&foundation::PyDType>) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let dt = dtype.map_or(ScalarDType::F32, |d| d.inner);
        let out = self
            .inner
            .dequantize(&ctx, dt)
            .map_err(|e| PyRuntimeError::new_err(format!("dequantize: {e:?}")))?;
        Ok(Self { inner: out })
    }

    fn sub(&self, other: &Self) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = synop_compute::sub(&ctx, &self.inner, &other.inner)
            .map_err(|e| PyRuntimeError::new_err(format!("sub: {e:?}")))?;
        Ok(Self { inner: out })
    }

    fn mul(&self, other: &Self) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = synop_compute::mul(&ctx, &self.inner, &other.inner)
            .map_err(|e| PyRuntimeError::new_err(format!("mul: {e:?}")))?;
        Ok(Self { inner: out })
    }

    fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(rhs) = other.extract::<PyRef<'_, Self>>() {
            return self.add(&rhs);
        }
        if let Ok(s) = other.extract::<f32>() {
            let ctx = ctx_for_tensor(&self.inner)?;
            let out = synop_compute::scalar_op(&ctx, &self.inner, 0, s)
                .map_err(|e| PyRuntimeError::new_err(format!("scalar add: {e:?}")))?;
            return Ok(Self { inner: out });
        }
        Err(PyValueError::new_err("Tensor.__add__ expects Tensor or float/int"))
    }

    fn __radd__(&self, other: f32) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = synop_compute::scalar_op(&ctx, &self.inner, 0, other)
            .map_err(|e| PyRuntimeError::new_err(format!("scalar radd: {e:?}")))?;
        Ok(Self { inner: out })
    }

    fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(rhs) = other.extract::<PyRef<'_, Self>>() {
            return self.sub(&rhs);
        }
        if let Ok(s) = other.extract::<f32>() {
            let ctx = ctx_for_tensor(&self.inner)?;
            let out = synop_compute::scalar_op(&ctx, &self.inner, 1, s)
                .map_err(|e| PyRuntimeError::new_err(format!("scalar sub: {e:?}")))?;
            return Ok(Self { inner: out });
        }
        Err(PyValueError::new_err("Tensor.__sub__ expects Tensor or float/int"))
    }

    fn __rsub__(&self, other: f32) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = synop_compute::scalar_op(&ctx, &self.inner, 2, other)
            .map_err(|e| PyRuntimeError::new_err(format!("scalar rsub: {e:?}")))?;
        Ok(Self { inner: out })
    }

    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(rhs) = other.extract::<PyRef<'_, Self>>() {
            return self.mul(&rhs);
        }
        if let Ok(s) = other.extract::<f32>() {
            let ctx = ctx_for_tensor(&self.inner)?;
            let out = synop_compute::scalar_op(&ctx, &self.inner, 3, s)
                .map_err(|e| PyRuntimeError::new_err(format!("scalar mul: {e:?}")))?;
            return Ok(Self { inner: out });
        }
        Err(PyValueError::new_err("Tensor.__mul__ expects Tensor or float/int"))
    }

    fn __rmul__(&self, other: f32) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = synop_compute::scalar_op(&ctx, &self.inner, 3, other)
            .map_err(|e| PyRuntimeError::new_err(format!("scalar rmul: {e:?}")))?;
        Ok(Self { inner: out })
    }

    fn __matmul__(&self, other: &Self) -> PyResult<Self> {
        self.matmul(other, false)
    }

    fn __truediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        if let Ok(rhs) = other.extract::<PyRef<'_, Self>>() {
            if (!self.inner.is_contiguous() || !rhs.inner.is_contiguous())
                && self.inner.rank() == rhs.inner.rank()
                && self.inner.dims()[..self.inner.rank()] == rhs.inner.dims()[..rhs.inner.rank()]
                && self.inner.dtype() == rhs.inner.dtype()
            {
                let out = synop_compute::strided_binary_op(&ctx, &self.inner, &rhs.inner, 3)
                    .map_err(|e| PyRuntimeError::new_err(format!("truediv: {e:?}")))?;
                return Ok(Self { inner: out });
            }
            let out = synop_compute::binary_broadcast(
                &ctx,
                &self.inner,
                &rhs.inner,
                synop_compute::BinaryBroadcastOp::Div,
            )
            .map_err(|e| PyRuntimeError::new_err(format!("truediv: {e:?}")))?;
            return Ok(Self { inner: out });
        }
        if let Ok(s) = other.extract::<f32>() {
            let out = synop_compute::scalar_op(&ctx, &self.inner, 4, s)
                .map_err(|e| PyRuntimeError::new_err(format!("scalar div: {e:?}")))?;
            return Ok(Self { inner: out });
        }
        Err(PyValueError::new_err("Tensor.__truediv__ expects Tensor or float/int"))
    }

    fn __rtruediv__(&self, other: f32) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = synop_compute::scalar_op(&ctx, &self.inner, 5, other)
            .map_err(|e| PyRuntimeError::new_err(format!("scalar rdiv: {e:?}")))?;
        Ok(Self { inner: out })
    }

    fn __pow__(&self, exponent: f32, modulo: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        if modulo.is_some() {
            return Err(PyValueError::new_err("Tensor.__pow__ does not support modulo"));
        }
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = synop_compute::scalar_op(&ctx, &self.inner, 6, exponent)
            .map_err(|e| PyRuntimeError::new_err(format!("scalar pow: {e:?}")))?;
        Ok(Self { inner: out })
    }

    fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: pyo3::basic::CompareOp) -> PyResult<Self> {
        use pyo3::basic::CompareOp;
        use synop_compute::tensor_core_ops::CmpOp;
        let cmp_op = match op {
            CompareOp::Eq => CmpOp::Eq,
            CompareOp::Ne => CmpOp::Ne,
            CompareOp::Lt => CmpOp::Lt,
            CompareOp::Le => CmpOp::Le,
            CompareOp::Gt => CmpOp::Gt,
            CompareOp::Ge => CmpOp::Ge,
        };
        let ctx = ctx_for_tensor(&self.inner)?;
        let rhs_tensor = if let Ok(rhs) = other.extract::<PyRef<'_, Self>>() {
            rhs.inner.clone()
        } else if let Ok(s) = other.extract::<f32>() {
            DenseTensor::from_f32_slice(&ctx, &[1], &[s])
                .map_err(|e| PyRuntimeError::new_err(format!("cmp scalar: {e:?}")))?
        } else {
            return Err(PyValueError::new_err("Tensor comparison expects Tensor or float/int"));
        };
        let out = synop_compute::tensor_core_ops::cmp_broadcast(&ctx, &self.inner, &rhs_tensor, cmp_op)
            .map_err(|e| PyRuntimeError::new_err(format!("cmp_broadcast: {e:?}")))?;
        Ok(Self { inner: out })
    }

    fn __neg__(&self) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = synop_compute::unary_math(&ctx, &self.inner, synop_compute::UnaryMathOp::Neg)
            .map_err(|e| PyRuntimeError::new_err(format!("neg: {e:?}")))?;
        Ok(Self { inner: out })
    }

    fn exp(&self) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = synop_compute::unary_math(&ctx, &self.inner, synop_compute::UnaryMathOp::Exp)
            .map_err(|e| PyRuntimeError::new_err(format!("exp: {e:?}")))?;
        Ok(Self { inner: out })
    }

    fn log(&self) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = synop_compute::unary_math(&ctx, &self.inner, synop_compute::UnaryMathOp::Log)
            .map_err(|e| PyRuntimeError::new_err(format!("log: {e:?}")))?;
        Ok(Self { inner: out })
    }

    fn sqrt(&self) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = synop_compute::unary_math(&ctx, &self.inner, synop_compute::UnaryMathOp::Sqrt)
            .map_err(|e| PyRuntimeError::new_err(format!("sqrt: {e:?}")))?;
        Ok(Self { inner: out })
    }

    fn abs(&self) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = synop_compute::unary_math(&ctx, &self.inner, synop_compute::UnaryMathOp::Abs)
            .map_err(|e| PyRuntimeError::new_err(format!("abs: {e:?}")))?;
        Ok(Self { inner: out })
    }

    fn sin(&self) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = synop_compute::unary_math(&ctx, &self.inner, synop_compute::UnaryMathOp::Sin)
            .map_err(|e| PyRuntimeError::new_err(format!("sin: {e:?}")))?;
        Ok(Self { inner: out })
    }

    fn cos(&self) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = synop_compute::unary_math(&ctx, &self.inner, synop_compute::UnaryMathOp::Cos)
            .map_err(|e| PyRuntimeError::new_err(format!("cos: {e:?}")))?;
        Ok(Self { inner: out })
    }

    fn tanh(&self) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = synop_compute::activation(&ctx, &self.inner, synop_compute::ActivationOp::Tanh)
            .map_err(|e| PyRuntimeError::new_err(format!("tanh: {e:?}")))?;
        Ok(Self { inner: out })
    }

    fn sigmoid(&self) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = synop_compute::activation(&ctx, &self.inner, synop_compute::ActivationOp::Sigmoid)
            .map_err(|e| PyRuntimeError::new_err(format!("sigmoid: {e:?}")))?;
        Ok(Self { inner: out })
    }

    /// PyTorch-compatible indexing & slicing (`x[0]`, `x[1:4]`, `x[0, :, 2:6]`).
    fn __getitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<Self> {
        use pyo3::types::{PySlice, PyTuple};

        let items: Vec<Bound<'_, PyAny>> = if let Ok(tup) = key.downcast::<PyTuple>() {
            tup.iter().collect()
        } else {
            vec![key.clone()]
        };

        let mut cur = self.inner.clone();
        let ctx = ctx_for_tensor(&cur)?;
        let mut dim_idx = 0usize;

        for item in items {
            if dim_idx >= cur.rank() {
                return Err(PyValueError::new_err("too many indices for tensor"));
            }
            let dim_len = cur.dims()[dim_idx] as isize;
            if let Ok(sl) = item.downcast::<PySlice>() {
                let idx = sl.indices(dim_len)?;
                if idx.step <= 0 {
                    return Err(PyValueError::new_err(
                        "Tensor slicing requires positive step >= 1 (use flip() for negative step)",
                    ));
                }
                let start = idx.start.max(0) as usize;
                let stop = idx.stop.max(0) as usize;
                let step = idx.step as usize;
                if start != 0 || stop != dim_len as usize || step != 1 {
                    cur = cur
                        .slice_view(dim_idx, start, stop, step)
                        .map_err(|e| PyValueError::new_err(format!("slice: {e:?}")))?;
                }
                dim_idx += 1;
            } else if let Ok(mut i) = item.extract::<isize>() {
                if i < 0 {
                    i += dim_len;
                }
                if i < 0 || i >= dim_len {
                    return Err(PyValueError::new_err(format!(
                        "index {i} out of bounds for dim {dim_idx} of size {dim_len}"
                    )));
                }
                cur = cur
                    .slice_view(dim_idx, i as usize, (i + 1) as usize, 1)
                    .map_err(|e| PyValueError::new_err(format!("index slice: {e:?}")))?;
                // Squeeze this integer-indexed dimension (keep rank >= 1 for scalar-like 1-elem)
                if cur.rank() > 1 {
                    let c = cur
                        .contiguous(&ctx)
                        .map_err(|e| PyRuntimeError::new_err(format!("index contiguous: {e:?}")))?;
                    let mut new_shape: Vec<i64> = Vec::with_capacity(c.rank() - 1);
                    for d in 0..c.rank() {
                        if d != dim_idx {
                            new_shape.push(c.dims()[d] as i64);
                        }
                    }
                    cur = c
                        .reshape(&new_shape)
                        .map_err(|e| PyValueError::new_err(format!("squeeze: {e:?}")))?;
                } else {
                    dim_idx += 1;
                }
            } else {
                return Err(PyValueError::new_err(
                    "Tensor.__getitem__ supports int, slice, or tuple of int/slice",
                ));
            }
        }
        Ok(Self { inner: cur })
    }

    /// Elementwise masked fill: replaces elements where `mask != 0` with `value` (CPU & CUDA native).
    fn masked_fill(&self, mask: &PyTensor, value: f32) -> PyResult<Self> {
        let ctx = device_ctx(self.inner.device())?;
        let out = synop_compute::tensor_core_ops::masked_fill(&ctx, &self.inner, &mask.inner, value)
            .map_err(|e| PyRuntimeError::new_err(format!("masked_fill failed: {e:?}")))?;
        Ok(Self { inner: out })
    }

    /// Returns indices (`U32`) of maximum values along `dim` (CPU & CUDA native).
    #[pyo3(signature = (dim=-1))]
    fn argmax(&self, dim: isize) -> PyResult<Self> {
        let d = norm_dim(dim, self.inner.rank())?;
        let ctx = device_ctx(self.inner.device())?;
        let out = synop_compute::tensor_core_ops::argmax_dim(&ctx, &self.inner, d)
            .map_err(|e| PyRuntimeError::new_err(format!("argmax failed: {e:?}")))?;
        Ok(Self { inner: out })
    }

    /// Returns indices (`U32`) of minimum values along `dim` (CPU & CUDA native).
    #[pyo3(signature = (dim=-1))]
    fn argmin(&self, dim: isize) -> PyResult<Self> {
        let d = norm_dim(dim, self.inner.rank())?;
        let ctx = device_ctx(self.inner.device())?;
        let out = synop_compute::argmin_dim(&ctx, &self.inner, d)
            .map_err(|e| PyRuntimeError::new_err(format!("argmin failed: {e:?}")))?;
        Ok(Self { inner: out })
    }

    /// Sorts elements along `dim`, returning `(values, indices)` (CPU & CUDA native).
    #[pyo3(signature = (dim=-1, descending=false))]
    fn sort(&self, dim: isize, descending: bool) -> PyResult<(Self, Self)> {
        let d = norm_dim(dim, self.inner.rank())?;
        let ctx = device_ctx(self.inner.device())?;
        let (vals, idxs) = synop_compute::sort_dim(&ctx, &self.inner, d, descending)
            .map_err(|e| PyRuntimeError::new_err(format!("sort failed: {e:?}")))?;
        Ok((Self { inner: vals }, Self { inner: idxs }))
    }

    /// Returns indices (`U32`) that sort elements along `dim` (CPU & CUDA native).
    #[pyo3(signature = (dim=-1, descending=false))]
    fn argsort(&self, dim: isize, descending: bool) -> PyResult<Self> {
        let (_, idxs) = self.sort(dim, descending)?;
        Ok(idxs)
    }

    /// Batched 3D matrix multiplication (`[B, M, K] @ [B, K, N] -> [B, M, N]`).
    fn bmm(&self, other: &Self) -> PyResult<Self> {
        if self.inner.rank() != 3 || other.inner.rank() != 3 {
            return Err(PyValueError::new_err("bmm expects 3D tensors [B, M, K] and [B, K, N]"));
        }
        self.matmul(other, false)
    }

    /// Repeats tensor along each dimension (`repeats.len() == rank`).
    fn repeat(&self, repeats: Vec<usize>) -> PyResult<Self> {
        let ctx = device_ctx(self.inner.device())?;
        let out = synop_compute::repeat_nd(&ctx, &self.inner, &repeats)
            .map_err(|e| PyRuntimeError::new_err(format!("repeat failed: {e:?}")))?;
        Ok(Self { inner: out })
    }

    /// Removes dimensions of size 1 (all if `dim=None`, or specific `dim`).
    #[pyo3(signature = (dim=None))]
    fn squeeze(&self, dim: Option<isize>) -> PyResult<Self> {
        let rank = self.inner.rank();
        let dims = &self.inner.dims()[..rank];
        let mut new_shape: Vec<i64> = Vec::with_capacity(rank);
        match dim {
            Some(d_raw) => {
                let d = norm_dim(d_raw, rank)?;
                for (i, &sz) in dims.iter().enumerate() {
                    if i == d && sz == 1 {
                        continue;
                    }
                    new_shape.push(sz as i64);
                }
            }
            None => {
                for &sz in dims {
                    if sz != 1 {
                        new_shape.push(sz as i64);
                    }
                }
            }
        }
        if new_shape.is_empty() {
            new_shape.push(1);
        }
        self.reshape(new_shape)
    }

    /// Inserts a dimension of size 1 at `dim`.
    fn unsqueeze(&self, dim: isize) -> PyResult<Self> {
        let rank = self.inner.rank();
        let d = norm_dim(dim, rank + 1)?;
        let mut new_shape: Vec<i64> = self.inner.dims()[..rank].iter().map(|&x| x as i64).collect();
        new_shape.insert(d, 1);
        self.reshape(new_shape)
    }

    /// Splits tensor along `dim` into chunks of `split_size` (int) or section sizes (list[int]).
    #[pyo3(signature = (split_size_or_sections, dim=0))]
    fn split(&self, split_size_or_sections: &Bound<'_, PyAny>, dim: isize) -> PyResult<Vec<Self>> {
        let d = norm_dim(dim, self.inner.rank())?;
        let dim_len = self.inner.dims()[d];
        let sections: Vec<usize> = if let Ok(sz) = split_size_or_sections.extract::<usize>() {
            if sz == 0 {
                return Err(PyValueError::new_err("split_size must be > 0"));
            }
            let mut v = Vec::new();
            let mut rem = dim_len;
            while rem > 0 {
                let take = rem.min(sz);
                v.push(take);
                rem -= take;
            }
            v
        } else if let Ok(secs) = split_size_or_sections.extract::<Vec<usize>>() {
            if secs.iter().sum::<usize>() != dim_len {
                return Err(PyValueError::new_err(format!(
                    "split sections sum {} != dim size {dim_len}",
                    secs.iter().sum::<usize>()
                )));
            }
            secs
        } else {
            return Err(PyValueError::new_err("split expects int or list[int]"));
        };
        let mut out = Vec::with_capacity(sections.len());
        let mut start = 0usize;
        for len in sections {
            let sliced = self
                .inner
                .slice_view(d, start, start + len, 1)
                .map_err(|e| PyRuntimeError::new_err(format!("split slice_view: {e:?}")))?;
            out.push(Self { inner: sliced });
            start += len;
        }
        Ok(out)
    }

    /// Splits tensor into `chunks` approximately equal pieces along `dim`.
    #[pyo3(signature = (chunks, dim=0))]
    fn chunk(&self, chunks: usize, dim: isize) -> PyResult<Vec<Self>> {
        if chunks == 0 {
            return Err(PyValueError::new_err("chunk requires chunks > 0"));
        }
        let d = norm_dim(dim, self.inner.rank())?;
        let dim_len = self.inner.dims()[d];
        let chunk_size = dim_len.div_ceil(chunks).max(1);
        let mut out = Vec::new();
        let mut start = 0usize;
        while start < dim_len {
            let end = (start + chunk_size).min(dim_len);
            let sliced = self
                .inner
                .slice_view(d, start, end, 1)
                .map_err(|e| PyRuntimeError::new_err(format!("chunk slice_view: {e:?}")))?;
            out.push(Self { inner: sliced });
            start = end;
        }
        Ok(out)
    }

    /// Product reduction along `dim` (or all elements if `dim=None`).
    #[pyo3(signature = (dim=None, keepdim=false))]
    fn prod(&self, dim: Option<isize>, keepdim: bool) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = match dim {
            Some(d_raw) => {
                let d = norm_dim(d_raw, self.inner.rank())?;
                synop_compute::prod_dim(&ctx, &self.inner, d, keepdim)
            }
            None => {
                let flat = self.inner.contiguous(&ctx)
                    .and_then(|c| c.reshape(&[self.inner.numel() as i64]))
                    .map_err(|e| PyRuntimeError::new_err(format!("prod flatten: {e:?}")))?;
                synop_compute::prod_dim(&ctx, &flat, 0, keepdim)
            }
        }
        .map_err(|e| PyRuntimeError::new_err(format!("prod: {e:?}")))?;
        Ok(Self { inner: out })
    }

    /// Maximum along `dim` (returns `(values, indices)` when `dim` is specified, or scalar Tensor when `dim=None`).
    #[pyo3(signature = (dim=None, keepdim=false))]
    fn max(&self, py: Python<'_>, dim: Option<isize>, keepdim: bool) -> PyResult<PyObject> {
        let ctx = ctx_for_tensor(&self.inner)?;
        match dim {
            Some(d_raw) => {
                let d = norm_dim(d_raw, self.inner.rank())?;
                let (vals, idxs) = synop_compute::tensor_core_ops::max_min_dim(&ctx, &self.inner, d, true, keepdim)
                    .map_err(|e| PyRuntimeError::new_err(format!("max: {e:?}")))?;
                Ok((Self { inner: vals }, Self { inner: idxs }).into_pyobject(py)?.into_any().unbind())
            }
            None => {
                let flat = self.inner.contiguous(&ctx)
                    .and_then(|c| c.reshape(&[self.inner.numel() as i64]))
                    .map_err(|e| PyRuntimeError::new_err(format!("max flatten: {e:?}")))?;
                let (vals, _) = synop_compute::tensor_core_ops::max_min_dim(&ctx, &flat, 0, true, keepdim)
                    .map_err(|e| PyRuntimeError::new_err(format!("max: {e:?}")))?;
                Ok(Self { inner: vals }.into_pyobject(py)?.into_any().unbind())
            }
        }
    }

    /// Minimum along `dim` (returns `(values, indices)` when `dim` is specified, or scalar Tensor when `dim=None`).
    #[pyo3(signature = (dim=None, keepdim=false))]
    fn min(&self, py: Python<'_>, dim: Option<isize>, keepdim: bool) -> PyResult<PyObject> {
        let ctx = ctx_for_tensor(&self.inner)?;
        match dim {
            Some(d_raw) => {
                let d = norm_dim(d_raw, self.inner.rank())?;
                let (vals, idxs) = synop_compute::tensor_core_ops::max_min_dim(&ctx, &self.inner, d, false, keepdim)
                    .map_err(|e| PyRuntimeError::new_err(format!("min: {e:?}")))?;
                Ok((Self { inner: vals }, Self { inner: idxs }).into_pyobject(py)?.into_any().unbind())
            }
            None => {
                let flat = self.inner.contiguous(&ctx)
                    .and_then(|c| c.reshape(&[self.inner.numel() as i64]))
                    .map_err(|e| PyRuntimeError::new_err(format!("min flatten: {e:?}")))?;
                let (vals, _) = synop_compute::tensor_core_ops::max_min_dim(&ctx, &flat, 0, false, keepdim)
                    .map_err(|e| PyRuntimeError::new_err(format!("min: {e:?}")))?;
                Ok(Self { inner: vals }.into_pyobject(py)?.into_any().unbind())
            }
        }
    }

    /// Variance along `dim` (or all elements if `dim=None`).
    #[pyo3(signature = (dim=None, unbiased=true, keepdim=false))]
    fn var(&self, dim: Option<isize>, unbiased: bool, keepdim: bool) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let out = match dim {
            Some(d_raw) => {
                let d = norm_dim(d_raw, self.inner.rank())?;
                synop_compute::tensor_core_ops::var_dim(&ctx, &self.inner, d, unbiased, keepdim)
            }
            None => {
                let flat = self.inner.contiguous(&ctx)
                    .and_then(|c| c.reshape(&[self.inner.numel() as i64]))
                    .map_err(|e| PyRuntimeError::new_err(format!("var flatten: {e:?}")))?;
                synop_compute::tensor_core_ops::var_dim(&ctx, &flat, 0, unbiased, keepdim)
            }
        }
        .map_err(|e| PyRuntimeError::new_err(format!("var: {e:?}")))?;
        Ok(Self { inner: out })
    }

    /// Standard deviation along `dim` (or all elements if `dim=None`).
    #[pyo3(signature = (dim=None, unbiased=true, keepdim=false))]
    fn std(&self, dim: Option<isize>, unbiased: bool, keepdim: bool) -> PyResult<Self> {
        let v = self.var(dim, unbiased, keepdim)?;
        v.sqrt()
    }

    /// Returns True if all elements are non-zero (GPU-native fast reduction on CUDA).
    fn all(&self) -> PyResult<bool> {
        let ctx = ctx_for_tensor(&self.inner)?;
        synop_compute::tensor_core_ops::reduce_all_any(&ctx, &self.inner, true)
            .map_err(|e| PyRuntimeError::new_err(format!("all: {e:?}")))
    }

    /// Returns True if any element is non-zero (GPU-native fast reduction on CUDA).
    fn any(&self) -> PyResult<bool> {
        let ctx = ctx_for_tensor(&self.inner)?;
        synop_compute::tensor_core_ops::reduce_all_any(&ctx, &self.inner, false)
            .map_err(|e| PyRuntimeError::new_err(format!("any: {e:?}")))
    }

    /// Returns a 2D `U32` tensor `[K, rank]` of multi-dimensional indices where elements are non-zero.
    fn nonzero(&self) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let rank = self.inner.rank();
        let dims = self.inner.dims()[..rank].to_vec();
        let vals = self.inner.contiguous(&ctx)
            .and_then(|c| c.to_f32_vec(&ctx))
            .map_err(|e| PyRuntimeError::new_err(format!("nonzero: {e:?}")))?;
        let mut coords: Vec<u32> = Vec::new();
        let mut count = 0usize;
        for (flat, &v) in vals.iter().enumerate() {
            if v != 0.0 {
                let mut rem = flat;
                let base = coords.len();
                coords.resize(base + rank, 0);
                for d in (0..rank).rev() {
                    coords[base + d] = (rem % dims[d]) as u32;
                    rem /= dims[d];
                }
                count += 1;
            }
        }
        let out = DenseTensor::from_slice::<u32>(&ctx, &[count as i64, rank as i64], &coords)
            .map_err(|e| PyRuntimeError::new_err(format!("nonzero tensor: {e:?}")))?;
        Ok(Self { inner: out })
    }

    /// Returns unique elements of the tensor (1D, sorted by default).
    #[pyo3(signature = (sorted=true))]
    fn unique(&self, sorted: bool) -> PyResult<Self> {
        let ctx = ctx_for_tensor(&self.inner)?;
        let mut vals = self.inner.contiguous(&ctx)
            .and_then(|c| c.to_f32_vec(&ctx))
            .map_err(|e| PyRuntimeError::new_err(format!("unique: {e:?}")))?;
        if sorted {
            vals.sort_by(|a, b| a.total_cmp(b));
            vals.dedup_by(|a, b| a.to_bits() == b.to_bits());
        } else {
            let mut seen = std::collections::HashSet::new();
            vals.retain(|v| seen.insert(v.to_bits()));
        }
        let out = DenseTensor::from_f32_slice(&ctx, &[vals.len() as i64], &vals)
            .map_err(|e| PyRuntimeError::new_err(format!("unique tensor: {e:?}")))?;
        Ok(Self { inner: out })
    }

    /// Returns `(values, indices)` of the `k` largest/smallest elements along `dim` (CPU & CUDA native).
    #[pyo3(signature = (k, dim=-1, largest=true))]
    fn topk(&self, k: usize, dim: isize, largest: bool) -> PyResult<(Self, Self)> {
        let d = norm_dim(dim, self.inner.rank())?;
        let ctx = device_ctx(self.inner.device())?;
        let (vals, idxs) = synop_compute::tensor_core_ops::topk_dim(&ctx, &self.inner, k, d, largest)
            .map_err(|e| PyRuntimeError::new_err(format!("topk failed: {e:?}")))?;
        Ok((Self { inner: vals }, Self { inner: idxs }))
    }

    /// Cumulative sum along `dim` (CPU & CUDA native).
    #[pyo3(signature = (dim=-1, reverse=false))]
    fn cumsum(&self, dim: isize, reverse: bool) -> PyResult<Self> {
        let d = norm_dim(dim, self.inner.rank())?;
        let ctx = device_ctx(self.inner.device())?;
        let out = synop_compute::tensor_core_ops::cumsum_dim(&ctx, &self.inner, d, reverse)
            .map_err(|e| PyRuntimeError::new_err(format!("cumsum failed: {e:?}")))?;
        Ok(Self { inner: out })
    }

    /// Lower triangular part of a 2D+ tensor (CPU & CUDA native).
    #[pyo3(signature = (diagonal=0))]
    fn tril(&self, diagonal: i32) -> PyResult<Self> {
        let ctx = device_ctx(self.inner.device())?;
        let out = synop_compute::tensor_core_ops::tril_triu(&ctx, &self.inner, diagonal, false)
            .map_err(|e| PyRuntimeError::new_err(format!("tril failed: {e:?}")))?;
        Ok(Self { inner: out })
    }

    /// Upper triangular part of a 2D+ tensor (CPU & CUDA native).
    #[pyo3(signature = (diagonal=0))]
    fn triu(&self, diagonal: i32) -> PyResult<Self> {
        let ctx = device_ctx(self.inner.device())?;
        let out = synop_compute::tensor_core_ops::tril_triu(&ctx, &self.inner, diagonal, true)
            .map_err(|e| PyRuntimeError::new_err(format!("triu failed: {e:?}")))?;
        Ok(Self { inner: out })
    }

    /// Gathers values along `dim` specified by `index` (`U32`) (CPU & CUDA native).
    fn gather(&self, dim: isize, index: &PyTensor) -> PyResult<Self> {
        let d = norm_dim(dim, self.inner.rank())?;
        let ctx = device_ctx(self.inner.device())?;
        let out = synop_compute::tensor_core_ops::gather_dim(&ctx, &self.inner, d, &index.inner)
            .map_err(|e| PyRuntimeError::new_err(format!("gather failed: {e:?}")))?;
        Ok(Self { inner: out })
    }

    /// Clamps all elements into `[min, max]` (CPU & CUDA native).
    #[pyo3(signature = (min=None, max=None))]
    fn clamp(&self, min: Option<f32>, max: Option<f32>) -> PyResult<Self> {
        let ctx = device_ctx(self.inner.device())?;
        let mut cur = self.inner.clone();
        if let Some(lo) = min {
            let lo_t = DenseTensor::from_f32_slice(&ctx, &[1], &[lo])
                .map_err(|e| PyRuntimeError::new_err(format!("clamp min scalar failed: {e:?}")))?;
            let mask = synop_compute::tensor_core_ops::cmp_broadcast(
                &ctx,
                &cur,
                &lo_t,
                synop_compute::tensor_core_ops::CmpOp::Lt,
            )
            .map_err(|e| PyRuntimeError::new_err(format!("clamp min cmp failed: {e:?}")))?;
            cur = synop_compute::tensor_core_ops::masked_fill(&ctx, &cur, &mask, lo)
                .map_err(|e| PyRuntimeError::new_err(format!("clamp min fill failed: {e:?}")))?;
        }
        if let Some(hi) = max {
            let hi_t = DenseTensor::from_f32_slice(&ctx, &[1], &[hi])
                .map_err(|e| PyRuntimeError::new_err(format!("clamp max scalar failed: {e:?}")))?;
            let mask = synop_compute::tensor_core_ops::cmp_broadcast(
                &ctx,
                &cur,
                &hi_t,
                synop_compute::tensor_core_ops::CmpOp::Gt,
            )
            .map_err(|e| PyRuntimeError::new_err(format!("clamp max cmp failed: {e:?}")))?;
            cur = synop_compute::tensor_core_ops::masked_fill(&ctx, &cur, &mask, hi)
                .map_err(|e| PyRuntimeError::new_err(format!("clamp max fill failed: {e:?}")))?;
        }
        Ok(Self { inner: cur })
    }

    // -----------------------------------------------------------------------
    // PyTorch Tensor Method Parity (66 methods: metadata, casts, views,
    // math, in-place ops, comparisons, reductions, indexing)
    // -----------------------------------------------------------------------

    #[pyo3(signature = (dim=None))]
    fn size(&self, py: Python<'_>, dim: Option<isize>) -> PyResult<PyObject> {
        let s = self.shape();
        if let Some(d) = dim {
            let idx = norm_dim(d, s.len())?;
            Ok(s[idx].into_pyobject(py)?.into_any().unbind())
        } else {
            Ok(pyo3::types::PyTuple::new(py, &s)?.into_any().unbind())
        }
    }

    fn dim(&self) -> usize {
        self.inner.rank()
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.inner.rank()
    }

    fn nelement(&self) -> usize {
        self.inner.numel()
    }

    fn element_size(&self) -> usize {
        self.inner.dtype().byte_size()
    }

    fn is_floating_point(&self) -> bool {
        matches!(
            self.inner.dtype(),
            ScalarDType::F16 | ScalarDType::BF16 | ScalarDType::F32 | ScalarDType::F64
        )
    }

    #[getter]
    fn requires_grad(&self) -> bool {
        false
    }

    fn backward(&self) -> PyResult<()> {
        Err(PyRuntimeError::new_err(
            "backward() called on untracked synop.Tensor; use synop.nn.Parameter / TrackedTensor / LossValue.backward()",
        ))
    }

    #[pyo3(signature = (device=None))]
    fn accel(&self, py: Python<'_>, device: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        if let Some(dev) = device {
            return self.to(dev);
        }
        let py_auto = "auto".into_pyobject(py)?.into_any();
        self.to(&py_auto)
    }

    fn float(&self) -> PyResult<Self> { self.cast("f32") }
    fn double(&self) -> PyResult<Self> { self.cast("f64") }
    fn half(&self) -> PyResult<Self> { self.cast("f16") }
    fn bfloat16(&self) -> PyResult<Self> { self.cast("bf16") }
    fn int(&self) -> PyResult<Self> { self.cast("i32") }
    fn long(&self) -> PyResult<Self> { self.cast("i64") }
    fn short(&self) -> PyResult<Self> { self.cast("i16") }
    fn byte(&self) -> PyResult<Self> { self.cast("u8") }
    fn bool(&self) -> PyResult<Self> { self.cast("bool") }

    fn type_as(&self, other: &Self) -> PyResult<Self> {
        let out = self.cast(other.inner.dtype().canonical_name())?;
        if out.inner.device() != other.inner.device() {
            let src_ctx = device_ctx(out.inner.device())?;
            let dst_ctx = device_ctx(other.inner.device())?;
            let moved = out
                .inner
                .to_device(&src_ctx, &dst_ctx)
                .map_err(|e| PyRuntimeError::new_err(format!("type_as device move failed: {e:?}")))?;
            return Ok(Self { inner: moved });
        }
        Ok(out)
    }

    fn clone(&self) -> Self {
        Clone::clone(self)
    }

    fn detach(&self) -> Self {
        Clone::clone(self)
    }

    fn numpy(&self, py: Python<'_>) -> PyResult<PyObject> {
        let np = py.import("numpy")?;
        let cpu_t = self.cpu()?;
        let py_obj = Py::new(py, cpu_t)?;
        let arr = np.call_method1("from_dlpack", (py_obj,))?;
        Ok(arr.unbind())
    }

    fn t(&self) -> PyResult<Self> {
        let r = self.inner.rank();
        if r > 2 {
            return Err(PyValueError::new_err(format!(
                "t() expects a tensor with <= 2 dimensions, got {r}"
            )));
        }
        if r < 2 {
            return Ok(Clone::clone(self));
        }
        self.transpose(0, 1)
    }

    #[pyo3(signature = (start_dim=0, end_dim=-1))]
    fn flatten(&self, start_dim: isize, end_dim: isize) -> PyResult<Self> {
        let s = self.shape();
        if s.is_empty() {
            return self.reshape(vec![1]);
        }
        let sd = norm_dim(start_dim, s.len())?;
        let ed = norm_dim(end_dim, s.len())?;
        if sd > ed {
            return Err(PyValueError::new_err("start_dim cannot come after end_dim"));
        }
        let mut new_shape = Vec::new();
        for &d in &s[..sd] {
            new_shape.push(d);
        }
        let flat: i64 = s[sd..=ed].iter().product();
        new_shape.push(flat);
        for &d in &s[ed + 1..] {
            new_shape.push(d);
        }
        self.reshape(new_shape)
    }

    fn unflatten(&self, dim: isize, sizes: Vec<i64>) -> PyResult<Self> {
        let s = self.shape();
        let d = norm_dim(dim, s.len())?;
        let mut new_shape = Vec::new();
        for &v in &s[..d] {
            new_shape.push(v);
        }
        new_shape.extend(sizes);
        for &v in &s[d + 1..] {
            new_shape.push(v);
        }
        self.reshape(new_shape)
    }

    #[pyo3(signature = (dim=0))]
    fn unbind(&self, dim: isize) -> PyResult<Vec<Self>> {
        let s = self.shape();
        let d = norm_dim(dim, s.len())?;
        let n = s[d] as usize;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let sl = self.slice(d, i, i + 1, 1)?;
            out.push(sl.squeeze(Some(d as isize))?);
        }
        Ok(out)
    }

    fn movedim(&self, source: isize, destination: isize) -> PyResult<Self> {
        let r = self.inner.rank();
        let src = norm_dim(source, r)?;
        let dst = norm_dim(destination, r)?;
        let mut perm: Vec<usize> = (0..r).collect();
        let elem = perm.remove(src);
        perm.insert(dst, elem);
        self.permute(perm)
    }

    fn swapaxes(&self, dim0: isize, dim1: isize) -> PyResult<Self> {
        self.transpose(dim0, dim1)
    }

    fn narrow(&self, dim: isize, start: usize, length: usize) -> PyResult<Self> {
        let d = norm_dim(dim, self.inner.rank())?;
        self.slice(d, start, start + length, 1)
    }

    fn select(&self, dim: isize, index: isize) -> PyResult<Self> {
        let s = self.shape();
        let d = norm_dim(dim, s.len())?;
        let len = s[d];
        let idx_i64 = index as i64;
        let idx = if idx_i64 < 0 { len + idx_i64 } else { idx_i64 };
        if idx < 0 || idx >= len {
            return Err(PyValueError::new_err(format!(
                "select index {index} out of range for dim {d} of size {len}"
            )));
        }
        let sl = self.slice(d, idx as usize, idx as usize + 1, 1)?;
        sl.squeeze(Some(d as isize))
    }

    fn div(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.__truediv__(other)
    }

    fn pow(&self, exponent: f32) -> PyResult<Self> {
        self.__pow__(exponent, None)
    }

    fn neg(&self) -> PyResult<Self> {
        self.__neg__()
    }

    fn rsqrt(&self) -> PyResult<Self> {
        let sq = self.sqrt()?;
        sq.__rtruediv__(1.0)
    }

    fn relu(&self) -> PyResult<Self> {
        self.clamp(Some(0.0), None)
    }

    fn reciprocal(&self) -> PyResult<Self> {
        self.__rtruediv__(1.0)
    }

    fn round(&self) -> PyResult<Self> {
        let ctx = device_ctx(self.inner.device())?;
        let vals = self.inner.to_f32_vec(&ctx).map_err(|e| PyRuntimeError::new_err(format!("round: {e:?}")))?;
        let out: Vec<f32> = vals.into_iter().map(|v| v.round_ties_even()).collect();
        let t = DenseTensor::from_f32_slice(&ctx, &self.shape(), &out).map_err(|e| PyRuntimeError::new_err(format!("round: {e:?}")))?;
        Ok(Self { inner: t })
    }

    fn floor(&self) -> PyResult<Self> {
        let ctx = device_ctx(self.inner.device())?;
        let vals = self.inner.to_f32_vec(&ctx).map_err(|e| PyRuntimeError::new_err(format!("floor: {e:?}")))?;
        let out: Vec<f32> = vals.into_iter().map(|v| v.floor()).collect();
        let t = DenseTensor::from_f32_slice(&ctx, &self.shape(), &out).map_err(|e| PyRuntimeError::new_err(format!("floor: {e:?}")))?;
        Ok(Self { inner: t })
    }

    fn ceil(&self) -> PyResult<Self> {
        let ctx = device_ctx(self.inner.device())?;
        let vals = self.inner.to_f32_vec(&ctx).map_err(|e| PyRuntimeError::new_err(format!("ceil: {e:?}")))?;
        let out: Vec<f32> = vals.into_iter().map(|v| v.ceil()).collect();
        let t = DenseTensor::from_f32_slice(&ctx, &self.shape(), &out).map_err(|e| PyRuntimeError::new_err(format!("ceil: {e:?}")))?;
        Ok(Self { inner: t })
    }

    fn sign(&self) -> PyResult<Self> {
        let ctx = device_ctx(self.inner.device())?;
        let vals = self.inner.to_f32_vec(&ctx).map_err(|e| PyRuntimeError::new_err(format!("sign: {e:?}")))?;
        let out: Vec<f32> = vals.into_iter().map(|v| if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 }).collect();
        let t = DenseTensor::from_f32_slice(&ctx, &self.shape(), &out).map_err(|e| PyRuntimeError::new_err(format!("sign: {e:?}")))?;
        Ok(Self { inner: t })
    }

    // In-place operations (return the exact same Python object for PyTorch chaining `m.add_(1).mul_(2)`)
    fn add_(mut slf: PyRefMut<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Py<Self>> {
        let res = slf.__add__(other)?;
        slf.inner = res.inner;
        Ok(slf.into())
    }

    fn sub_(mut slf: PyRefMut<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Py<Self>> {
        let res = slf.__sub__(other)?;
        slf.inner = res.inner;
        Ok(slf.into())
    }

    fn mul_(mut slf: PyRefMut<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Py<Self>> {
        let res = slf.__mul__(other)?;
        slf.inner = res.inner;
        Ok(slf.into())
    }

    fn div_(mut slf: PyRefMut<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Py<Self>> {
        let res = slf.__truediv__(other)?;
        slf.inner = res.inner;
        Ok(slf.into())
    }

    fn zero_(mut slf: PyRefMut<'_, Self>) -> PyResult<Py<Self>> {
        let ctx = device_ctx(slf.inner.device())?;
        let data = vec![0.0f32; slf.inner.numel()];
        slf.inner = DenseTensor::from_f32_slice(&ctx, &slf.shape(), &data)
            .map_err(|e| PyRuntimeError::new_err(format!("zero_ failed: {e:?}")))?;
        Ok(slf.into())
    }

    fn fill_(mut slf: PyRefMut<'_, Self>, value: f32) -> PyResult<Py<Self>> {
        let ctx = device_ctx(slf.inner.device())?;
        let data = vec![value; slf.inner.numel()];
        slf.inner = DenseTensor::from_f32_slice(&ctx, &slf.shape(), &data)
            .map_err(|e| PyRuntimeError::new_err(format!("fill_ failed: {e:?}")))?;
        Ok(slf.into())
    }

    #[pyo3(signature = (min=None, max=None))]
    fn clamp_(mut slf: PyRefMut<'_, Self>, min: Option<f32>, max: Option<f32>) -> PyResult<Py<Self>> {
        let res = slf.clamp(min, max)?;
        slf.inner = res.inner;
        Ok(slf.into())
    }

    fn copy_(mut slf: PyRefMut<'_, Self>, src: &Self) -> PyResult<Py<Self>> {
        let dst_ctx = device_ctx(slf.inner.device())?;
        let moved = if src.inner.device() == slf.inner.device() {
            src.inner.clone()
        } else {
            let src_ctx = device_ctx(src.inner.device())?;
            src.inner
                .to_device(&src_ctx, &dst_ctx)
                .map_err(|e| PyRuntimeError::new_err(format!("copy_ failed: {e:?}")))?
        };
        slf.inner = moved;
        Ok(slf.into())
    }

    fn masked_fill_(mut slf: PyRefMut<'_, Self>, mask: &PyTensor, value: f32) -> PyResult<Py<Self>> {
        let res = slf.masked_fill(mask, value)?;
        slf.inner = res.inner;
        Ok(slf.into())
    }

    #[pyo3(signature = (a=0.0, b=1.0))]
    fn uniform_(mut slf: PyRefMut<'_, Self>, py: Python<'_>, a: f32, b: f32) -> PyResult<Py<Self>> {
        let np = py.import("numpy")?;
        let rng = np.getattr("random")?.call_method0("default_rng")?;
        let shape_tuple = pyo3::types::PyTuple::new(py, slf.shape())?;
        let arr = rng.call_method1("uniform", (a as f64, b as f64, shape_tuple))?;
        let f32_arr = arr.call_method1("astype", ("float32",))?;
        let flat: Vec<f32> = f32_arr.call_method0("ravel")?.call_method0("tolist")?.extract()?;
        let ctx = device_ctx(slf.inner.device())?;
        slf.inner = DenseTensor::from_f32_slice(&ctx, &slf.shape(), &flat)
            .map_err(|e| PyRuntimeError::new_err(format!("uniform_ failed: {e:?}")))?;
        Ok(slf.into())
    }

    #[pyo3(signature = (mean=0.0, std=1.0))]
    fn normal_(mut slf: PyRefMut<'_, Self>, py: Python<'_>, mean: f32, std: f32) -> PyResult<Py<Self>> {
        let np = py.import("numpy")?;
        let rng = np.getattr("random")?.call_method0("default_rng")?;
        let shape_tuple = pyo3::types::PyTuple::new(py, slf.shape())?;
        let arr = rng.call_method1("normal", (mean as f64, std as f64, shape_tuple))?;
        let f32_arr = arr.call_method1("astype", ("float32",))?;
        let flat: Vec<f32> = f32_arr.call_method0("ravel")?.call_method0("tolist")?.extract()?;
        let ctx = device_ctx(slf.inner.device())?;
        slf.inner = DenseTensor::from_f32_slice(&ctx, &slf.shape(), &flat)
            .map_err(|e| PyRuntimeError::new_err(format!("normal_ failed: {e:?}")))?;
        Ok(slf.into())
    }

    // Comparisons (CPU & CUDA native via cmp_broadcast)
    fn eq(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.__richcmp__(other, pyo3::basic::CompareOp::Eq)
    }
    fn ne(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.__richcmp__(other, pyo3::basic::CompareOp::Ne)
    }
    fn gt(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.__richcmp__(other, pyo3::basic::CompareOp::Gt)
    }
    fn ge(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.__richcmp__(other, pyo3::basic::CompareOp::Ge)
    }
    fn lt(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.__richcmp__(other, pyo3::basic::CompareOp::Lt)
    }
    fn le(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.__richcmp__(other, pyo3::basic::CompareOp::Le)
    }

    // Reductions: amax, amin, norm, cumprod
    #[pyo3(signature = (dim=None, keepdim=false))]
    fn amax(&self, dim: Option<isize>, keepdim: bool) -> PyResult<Self> {
        let ctx = device_ctx(self.inner.device())?;
        if let Some(d_in) = dim {
            let d = norm_dim(d_in, self.inner.rank())?;
            let (out, _) = synop_compute::tensor_core_ops::max_min_dim(&ctx, &self.inner, d, true, keepdim)
                .map_err(|e| PyRuntimeError::new_err(format!("amax failed: {e:?}")))?;
            Ok(Self { inner: out })
        } else {
            let vals = self.inner.to_f32_vec(&ctx).map_err(|e| PyRuntimeError::new_err(format!("amax: {e:?}")))?;
            let m = vals.into_iter().fold(f32::NEG_INFINITY, f32::max);
            let t = DenseTensor::from_f32_slice(&ctx, &[1], &[m]).map_err(|e| PyRuntimeError::new_err(format!("amax: {e:?}")))?;
            Ok(Self { inner: t })
        }
    }

    #[pyo3(signature = (dim=None, keepdim=false))]
    fn amin(&self, dim: Option<isize>, keepdim: bool) -> PyResult<Self> {
        let ctx = device_ctx(self.inner.device())?;
        if let Some(d_in) = dim {
            let d = norm_dim(d_in, self.inner.rank())?;
            let (out, _) = synop_compute::tensor_core_ops::max_min_dim(&ctx, &self.inner, d, false, keepdim)
                .map_err(|e| PyRuntimeError::new_err(format!("amin failed: {e:?}")))?;
            Ok(Self { inner: out })
        } else {
            let vals = self.inner.to_f32_vec(&ctx).map_err(|e| PyRuntimeError::new_err(format!("amin: {e:?}")))?;
            let m = vals.into_iter().fold(f32::INFINITY, f32::min);
            let t = DenseTensor::from_f32_slice(&ctx, &[1], &[m]).map_err(|e| PyRuntimeError::new_err(format!("amin: {e:?}")))?;
            Ok(Self { inner: t })
        }
    }

    #[pyo3(signature = (p=2.0, dim=None, keepdim=false))]
    fn norm(&self, p: f32, dim: Option<isize>, keepdim: bool) -> PyResult<Self> {
        let abs_t = self.abs()?;
        let pow_t = abs_t.pow(p)?;
        let d_opt = match dim {
            Some(d) => Some(norm_dim(d, self.inner.rank())?),
            None => None,
        };
        let s = pow_t.sum(d_opt, keepdim)?;
        s.pow(1.0 / p)
    }

    fn cumprod(&self, py: Python<'_>, dim: isize) -> PyResult<PyObject> {
        let ops = py.import("synop.ops.stats_random")?;
        let me = Py::new(py, Clone::clone(self))?;
        Ok(ops.call_method1("cumprod", (me, dim))?.unbind())
    }

    // Indexing & selection
    fn index_select(&self, dim: isize, index: &PyTensor) -> PyResult<Self> {
        let d = norm_dim(dim, self.inner.rank())?;
        let ctx = device_ctx(self.inner.device())?;
        let idx_u32 = if index.inner.dtype() == ScalarDType::U32 {
            index.inner.clone()
        } else {
            index.cast("u32")?.inner
        };
        let out = synop_compute::tensor_core_ops::index_select(&ctx, &self.inner, d, &idx_u32)
            .map_err(|e| PyRuntimeError::new_err(format!("index_select failed: {e:?}")))?;
        Ok(Self { inner: out })
    }

    fn masked_select(&self, mask: &PyTensor) -> PyResult<Self> {
        let ctx = device_ctx(self.inner.device())?;
        let mctx = device_ctx(mask.inner.device())?;
        let vals = self.inner.to_f32_vec(&ctx).map_err(|e| PyRuntimeError::new_err(format!("masked_select: {e:?}")))?;
        let mvals = mask.inner.to_f32_vec(&mctx).map_err(|e| PyRuntimeError::new_err(format!("masked_select mask: {e:?}")))?;
        let selected: Vec<f32> = vals
            .into_iter()
            .zip(mvals)
            .filter_map(|(v, m)| if m != 0.0 { Some(v) } else { None })
            .collect();
        let n = selected.len() as i64;
        let t = DenseTensor::from_f32_slice(&ctx, &[n], &selected)
            .map_err(|e| PyRuntimeError::new_err(format!("masked_select out: {e:?}")))?;
        Ok(Self { inner: t })
    }

    fn scatter(&self, py: Python<'_>, dim: isize, index: &PyTensor, src: &Bound<'_, PyAny>) -> PyResult<Self> {
        let np = py.import("numpy")?;
        let d = norm_dim(dim, self.inner.rank())?;
        let out_arr = self.numpy(py)?.call_method0(py, "copy")?;
        let idx_arr = index.numpy(py)?.call_method1(py, "astype", ("int64",))?;
        let shape = self.shape();
        let grid = np.call_method1("indices", (idx_arr.getattr(py, "shape")?,))?;
        let mut idx_tuple_items: Vec<PyObject> = Vec::with_capacity(shape.len());
        for axis in 0..shape.len() {
            if axis == d {
                idx_tuple_items.push(idx_arr.clone_ref(py));
            } else {
                idx_tuple_items.push(grid.get_item(axis)?.unbind());
            }
        }
        let idx_tuple = pyo3::types::PyTuple::new(py, &idx_tuple_items)?;
        let src_val: PyObject = if let Ok(st) = src.extract::<PyRef<'_, PyTensor>>() {
            st.numpy(py)?
        } else {
            src.clone().unbind()
        };
        out_arr.bind(py).set_item(idx_tuple, src_val)?;
        let flat: Vec<f32> = out_arr.bind(py).call_method1("astype", ("float32",))?.call_method0("ravel")?.call_method0("tolist")?.extract()?;
        let ctx = device_ctx(self.inner.device())?;
        let t = DenseTensor::from_f32_slice(&ctx, &shape, &flat)
            .map_err(|e| PyRuntimeError::new_err(format!("scatter out: {e:?}")))?;
        Ok(Self { inner: t })
    }

    fn scatter_(mut slf: PyRefMut<'_, Self>, py: Python<'_>, dim: isize, index: &PyTensor, src: &Bound<'_, PyAny>) -> PyResult<Py<Self>> {
        let res = slf.scatter(py, dim, index, src)?;
        slf.inner = res.inner;
        Ok(slf.into())
    }

    #[pyo3(name = "where")]
    fn where_method(&self, condition: &PyTensor, other: &PyTensor) -> PyResult<Self> {
        let ctx = device_ctx(self.inner.device())?;
        let out = synop_compute::tensor_core_ops::where_select(&ctx, &condition.inner, &self.inner, &other.inner)
            .map_err(|e| PyRuntimeError::new_err(format!("where failed: {e:?}")))?;
        Ok(Self { inner: out })
    }

    fn __repr__(&self) -> String {
        format!(
            "Tensor(shape={:?}, dtype={})",
            self.shape(),
            self.inner.dtype().canonical_name()
        )
    }
}

fn parse_scalar_dtype(spec: &str) -> PyResult<ScalarDType> {
    let norm = spec.trim().to_ascii_lowercase().replace('-', "_");
    if let Some(dt) = synop_dtype::AccumulationPolicyTable::from_name(&norm) {
        return Ok(dt);
    }
    match norm.as_str() {
        "fp32" | "float32" | "f32" => Ok(ScalarDType::F32),
        "fp64" | "float64" | "f64" => Ok(ScalarDType::F64),
        "fp16" | "float16" | "f16" => Ok(ScalarDType::F16),
        "bf16" | "bfloat16" => Ok(ScalarDType::BF16),
        "int8" | "i8" => Ok(ScalarDType::I8),
        "int16" | "i16" => Ok(ScalarDType::I16),
        "int32" | "i32" => Ok(ScalarDType::I32),
        "int64" | "i64" => Ok(ScalarDType::I64),
        "uint8" | "u8" => Ok(ScalarDType::U8),
        "uint16" | "u16" => Ok(ScalarDType::U16),
        "uint32" | "u32" => Ok(ScalarDType::U32),
        "uint64" | "u64" => Ok(ScalarDType::U64),
        "bool" | "bool_" => Ok(ScalarDType::Bool),
        "complex64" | "c64" => Ok(ScalarDType::C64),
        "complex128" | "c128" => Ok(ScalarDType::C128),
        "f8_e4m3fn" | "fp8_e4m3" | "fp8_e4m3fn" => Ok(ScalarDType::F8E4M3FN),
        "f8_e5m2" | "fp8_e5m2" => Ok(ScalarDType::F8E5M2),
        "f8_e4m3fnuz" | "fp8_e4m3fnuz" => Ok(ScalarDType::F8E4M3FNUZ),
        "f8_e5m2fnuz" | "fp8_e5m2fnuz" => Ok(ScalarDType::F8E5M2FNUZ),
        "f8_e8m0fnu" | "fp8_e8m0fnu" => Ok(ScalarDType::F8E8M0FNU),
        "f8_e5m3fnu" | "fp8_e5m3fnu" => Ok(ScalarDType::F8E5M3FNU),
        other => Err(PyValueError::new_err(format!("unsupported dtype '{other}'"))),
    }
}

fn norm_dim(dim: isize, rank: usize) -> PyResult<usize> {
    let r = rank as isize;
    let d = if dim < 0 { dim + r } else { dim };
    if d < 0 || d >= r {
        return Err(PyValueError::new_err(format!(
            "dimension out of range (got {dim} for rank {rank})"
        )));
    }
    Ok(d as usize)
}

#[pyfunction]
#[pyo3(signature = (tensors, dim=0))]
fn cat(tensors: Vec<PyRef<'_, PyTensor>>, dim: isize) -> PyResult<PyTensor> {
    if tensors.is_empty() {
        return Err(PyValueError::new_err("cat requires at least 1 tensor"));
    }
    let d = norm_dim(dim, tensors[0].inner.rank())?;
    let ctx = device_ctx(tensors[0].inner.device())?;
    let refs: Vec<&DenseTensor> = tensors.iter().map(|t| &t.inner).collect();
    let out = synop_compute::tensor_core_ops::cat_dim(&ctx, &refs, d)
        .map_err(|e| PyRuntimeError::new_err(format!("cat failed: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (tensors, dim=0))]
fn stack(tensors: Vec<PyRef<'_, PyTensor>>, dim: isize) -> PyResult<PyTensor> {
    if tensors.is_empty() {
        return Err(PyValueError::new_err("stack requires at least 1 tensor"));
    }
    let d = norm_dim(dim, tensors[0].inner.rank() + 1)?;
    let ctx = device_ctx(tensors[0].inner.device())?;
    let refs: Vec<&DenseTensor> = tensors.iter().map(|t| &t.inner).collect();
    let out = synop_compute::tensor_core_ops::stack_dim(&ctx, &refs, d)
        .map_err(|e| PyRuntimeError::new_err(format!("stack failed: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn where_select(condition: &PyTensor, x: &PyTensor, y: &PyTensor) -> PyResult<PyTensor> {
    let ctx = device_ctx(x.inner.device())?;
    let out = synop_compute::tensor_core_ops::where_select(&ctx, &condition.inner, &x.inner, &y.inner)
        .map_err(|e| PyRuntimeError::new_err(format!("where failed: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (x, k, dim=-1, largest=true))]
fn topk(x: &PyTensor, k: usize, dim: isize, largest: bool) -> PyResult<(PyTensor, PyTensor)> {
    x.topk(k, dim, largest)
}

#[pyfunction]
fn gather(x: &PyTensor, dim: isize, index: &PyTensor) -> PyResult<PyTensor> {
    x.gather(dim, index)
}

#[pyfunction]
fn index_select(x: &PyTensor, dim: isize, index: &PyTensor) -> PyResult<PyTensor> {
    let d = norm_dim(dim, x.inner.rank())?;
    let ctx = device_ctx(x.inner.device())?;
    let out = synop_compute::tensor_core_ops::index_select(&ctx, &x.inner, d, &index.inner)
        .map_err(|e| PyRuntimeError::new_err(format!("index_select failed: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn scatter_add(out_shape: Vec<i64>, dim: isize, index: &PyTensor, src: &PyTensor) -> PyResult<PyTensor> {
    let d = norm_dim(dim, out_shape.len())?;
    let ctx = device_ctx(src.inner.device())?;
    let out = synop_compute::tensor_core_ops::scatter_add_dim(&ctx, &out_shape, d, &index.inner, &src.inner)
        .map_err(|e| PyRuntimeError::new_err(format!("scatter_add failed: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (x, dim=-1, reverse=false))]
fn cumsum(x: &PyTensor, dim: isize, reverse: bool) -> PyResult<PyTensor> {
    x.cumsum(dim, reverse)
}

#[pyfunction]
#[pyo3(signature = (x, dim=-1))]
fn argmax(x: &PyTensor, dim: isize) -> PyResult<PyTensor> {
    x.argmax(dim)
}

#[pyfunction]
#[pyo3(signature = (x, dim=-1))]
fn argmin(x: &PyTensor, dim: isize) -> PyResult<PyTensor> {
    x.argmin(dim)
}

#[pyfunction]
#[pyo3(signature = (x, dim=-1, descending=false))]
fn sort(x: &PyTensor, dim: isize, descending: bool) -> PyResult<(PyTensor, PyTensor)> {
    x.sort(dim, descending)
}

#[pyfunction]
#[pyo3(signature = (x, dim=-1, descending=false))]
fn argsort(x: &PyTensor, dim: isize, descending: bool) -> PyResult<PyTensor> {
    x.argsort(dim, descending)
}

#[pyfunction]
fn bmm(a: &PyTensor, b: &PyTensor) -> PyResult<PyTensor> {
    a.bmm(b)
}

#[pyfunction]
#[pyo3(signature = (x, split_size_or_sections, dim=0))]
fn split(x: &PyTensor, split_size_or_sections: &Bound<'_, PyAny>, dim: isize) -> PyResult<Vec<PyTensor>> {
    x.split(split_size_or_sections, dim)
}

#[pyfunction]
#[pyo3(signature = (x, chunks, dim=0))]
fn chunk(x: &PyTensor, chunks: usize, dim: isize) -> PyResult<Vec<PyTensor>> {
    x.chunk(chunks, dim)
}

#[pyfunction]
#[pyo3(signature = (x, dim=None))]
fn squeeze(x: &PyTensor, dim: Option<isize>) -> PyResult<PyTensor> {
    x.squeeze(dim)
}

#[pyfunction]
fn unsqueeze(x: &PyTensor, dim: isize) -> PyResult<PyTensor> {
    x.unsqueeze(dim)
}

#[pyfunction]
#[pyo3(signature = (x, dim=None, keepdim=false))]
fn prod(x: &PyTensor, dim: Option<isize>, keepdim: bool) -> PyResult<PyTensor> {
    x.prod(dim, keepdim)
}

#[pyfunction]
fn nonzero(x: &PyTensor) -> PyResult<PyTensor> {
    x.nonzero()
}

#[pyfunction]
#[pyo3(signature = (x, sorted=true))]
fn unique(x: &PyTensor, sorted: bool) -> PyResult<PyTensor> {
    x.unique(sorted)
}

#[pyfunction]
#[pyo3(signature = (x, diagonal=0))]
fn tril(x: &PyTensor, diagonal: i32) -> PyResult<PyTensor> {
    x.tril(diagonal)
}

#[pyfunction]
#[pyo3(signature = (x, diagonal=0))]
fn triu(x: &PyTensor, diagonal: i32) -> PyResult<PyTensor> {
    x.triu(diagonal)
}

#[pyfunction]
#[pyo3(signature = (input, grid, mode="bilinear", padding_mode="zeros", align_corners=false))]
fn grid_sample(
    input: &PyTensor,
    grid: &PyTensor,
    mode: &str,
    padding_mode: &str,
    align_corners: bool,
) -> PyResult<PyTensor> {
    let nearest = match mode {
        "bilinear" => false,
        "nearest" => true,
        other => return Err(PyValueError::new_err(format!("grid_sample unsupported mode '{other}'"))),
    };
    let p = match padding_mode {
        "zeros" => synop_compute::GridPaddingMode::Zeros,
        "border" => synop_compute::GridPaddingMode::Border,
        "reflection" => synop_compute::GridPaddingMode::Reflection,
        other => return Err(PyValueError::new_err(format!("grid_sample unsupported padding_mode '{other}'"))),
    };
    let ctx = ctx_for_tensor(&input.inner)?;
    let out = synop_compute::grid_sample_2d(&ctx, &input.inner, &grid.inner, nearest, p, align_corners)
        .map_err(|e| PyRuntimeError::new_err(format!("grid_sample: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (grad_out, input, grid, mode="bilinear", padding_mode="zeros", align_corners=false))]
fn grid_sample_bwd(
    grad_out: &PyTensor,
    input: &PyTensor,
    grid: &PyTensor,
    mode: &str,
    padding_mode: &str,
    align_corners: bool,
) -> PyResult<(PyTensor, PyTensor)> {
    let nearest = match mode {
        "bilinear" => false,
        "nearest" => true,
        other => return Err(PyValueError::new_err(format!("grid_sample_bwd unsupported mode '{other}'"))),
    };
    let p = match padding_mode {
        "zeros" => synop_compute::GridPaddingMode::Zeros,
        "border" => synop_compute::GridPaddingMode::Border,
        "reflection" => synop_compute::GridPaddingMode::Reflection,
        other => return Err(PyValueError::new_err(format!("grid_sample_bwd unsupported padding_mode '{other}'"))),
    };
    let ctx = ctx_for_tensor(&input.inner)?;
    let (di, dg) = synop_compute::grid_sample_2d_bwd(&ctx, &grad_out.inner, &input.inner, &grid.inner, nearest, p, align_corners)
        .map_err(|e| PyRuntimeError::new_err(format!("grid_sample_bwd: {e:?}")))?;
    Ok((PyTensor { inner: di }, PyTensor { inner: dg }))
}

#[pyfunction]
#[pyo3(signature = (dy, input, weight, has_bias=false, stride=(1, 1), padding=(0, 0)))]
fn conv_transpose2d_bwd(
    dy: &PyTensor,
    input: &PyTensor,
    weight: &PyTensor,
    has_bias: bool,
    stride: (usize, usize),
    padding: (usize, usize),
) -> PyResult<(PyTensor, PyTensor, Option<PyTensor>)> {
    let ctx = ctx_for_tensor(&input.inner)?;
    let (dx, dw, db) = synop_compute::conv_transpose2d_bwd(
        &ctx,
        &dy.inner,
        &input.inner,
        &weight.inner,
        has_bias,
        [stride.0, stride.1],
        [padding.0, padding.1],
    )
    .map_err(|e| PyRuntimeError::new_err(format!("conv_transpose2d_bwd: {e:?}")))?;
    Ok((
        PyTensor { inner: dx },
        PyTensor { inner: dw },
        db.map(|t| PyTensor { inner: t }),
    ))
}

#[pyfunction]
#[pyo3(signature = (dy, input, weight, has_bias=false, stride=(1, 1, 1), padding=(0, 0, 0)))]
fn conv3d_bwd(
    dy: &PyTensor,
    input: &PyTensor,
    weight: &PyTensor,
    has_bias: bool,
    stride: (usize, usize, usize),
    padding: (usize, usize, usize),
) -> PyResult<(PyTensor, PyTensor, Option<PyTensor>)> {
    let ctx = ctx_for_tensor(&input.inner)?;
    let (dx, dw, db) = synop_compute::conv3d_bwd(
        &ctx,
        &dy.inner,
        &input.inner,
        &weight.inner,
        has_bias,
        [stride.0, stride.1, stride.2],
        [padding.0, padding.1, padding.2],
    )
    .map_err(|e| PyRuntimeError::new_err(format!("conv3d_bwd: {e:?}")))?;
    Ok((
        PyTensor { inner: dx },
        PyTensor { inner: dw },
        db.map(|t| PyTensor { inner: t }),
    ))
}

#[pyfunction]
#[pyo3(signature = (input, weight, bias=None, stride=(1, 1), padding=(0, 0), output_padding=(0, 0)))]
fn conv_transpose2d(
    input: &PyTensor,
    weight: &PyTensor,
    bias: Option<&PyTensor>,
    stride: (usize, usize),
    padding: (usize, usize),
    output_padding: (usize, usize),
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&input.inner)?;
    let out = synop_compute::conv_transpose2d_ex(
        &ctx,
        &input.inner,
        &weight.inner,
        bias.map(|b| &b.inner),
        [stride.0, stride.1],
        [padding.0, padding.1],
        [output_padding.0, output_padding.1],
    )
    .map_err(|e| PyRuntimeError::new_err(format!("conv_transpose2d: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (input, weight, bias=None, stride=(1, 1, 1), padding=(0, 0, 0)))]
fn conv3d(
    input: &PyTensor,
    weight: &PyTensor,
    bias: Option<&PyTensor>,
    stride: (usize, usize, usize),
    padding: (usize, usize, usize),
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&input.inner)?;
    let out = synop_compute::conv3d(
        &ctx,
        &input.inner,
        &weight.inner,
        bias.map(|b| &b.inner),
        [stride.0, stride.1, stride.2],
        [padding.0, padding.1, padding.2],
    )
    .map_err(|e| PyRuntimeError::new_err(format!("conv3d: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn flip(x: &PyTensor, dims: Vec<isize>) -> PyResult<PyTensor> {
    x.flip(dims)
}

#[pyfunction]
#[pyo3(signature = (x, shift, dim=-1))]
fn roll(x: &PyTensor, shift: isize, dim: isize) -> PyResult<PyTensor> {
    x.roll(shift, dim)
}

#[pyfunction]
#[pyo3(signature = (x, pad, value=0.0))]
fn pad(x: &PyTensor, pad: Vec<usize>, value: f32) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let out = synop_compute::pad_nd(&ctx, &x.inner, &pad, value)
        .map_err(|e| PyRuntimeError::new_err(format!("pad: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (a_fp4, b_fp4_t, a_scales, b_scales, m, n, k, out_dtype="bf16", mode="nvfp4"))]
#[allow(clippy::too_many_arguments)]
fn nvfp4_gemm(
    a_fp4: &PyTensor,
    b_fp4_t: &PyTensor,
    a_scales: &PyTensor,
    b_scales: &PyTensor,
    m: usize,
    n: usize,
    k: usize,
    out_dtype: &str,
    mode: &str,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&a_fp4.inner)?;
    let out_dt = parse_scalar_dtype(out_dtype)?;
    let scale_mode = match mode.trim().to_ascii_lowercase().as_str() {
        "nvfp4" | "vec16" | "ue4m3" => synop_hal::CublasLtScaleMode::Vec16Ue4m3,
        "mxfp4" | "vec32" | "ue8m0" => synop_hal::CublasLtScaleMode::Vec32Ue8m0,
        other => {
            return Err(PyValueError::new_err(format!(
                "nvfp4_gemm unsupported mode '{other}' (expected 'nvfp4' or 'mxfp4')"
            )));
        }
    };
    if ctx.device_kind() == synop_opschema::DeviceKind::CPU {
        // Clean-room CPU reference for NVFP4/MXFP4 block-scaled GEMM
        const E2M1_LUT: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let decode_scale = |b: u8| -> f32 {
            match scale_mode {
                synop_hal::CublasLtScaleMode::Vec16Ue4m3 => {
                    let e = ((b >> 3) & 0x0F) as i32;
                    let mant = (b & 0x07) as f32;
                    if e == 0 { (mant / 8.0) * 2.0f32.powi(-6) } else { (1.0 + mant / 8.0) * 2.0f32.powi(e - 7) }
                }
                synop_hal::CublasLtScaleMode::Vec32Ue8m0 => 2.0f32.powi((b as i32) - 127),
                _ => 1.0,
            }
        };
        let blk = match scale_mode {
            synop_hal::CublasLtScaleMode::Vec16Ue4m3 => 16usize,
            synop_hal::CublasLtScaleMode::Vec32Ue8m0 => 32usize,
            _ => 16usize,
        };
        let ab = a_fp4.inner.to_vec::<u8>(&ctx).map_err(|e| PyRuntimeError::new_err(format!("nvfp4_gemm: {e:?}")))?;
        let bb = b_fp4_t.inner.to_vec::<u8>(&ctx).map_err(|e| PyRuntimeError::new_err(format!("nvfp4_gemm: {e:?}")))?;
        let sab = a_scales.inner.to_vec::<u8>(&ctx).map_err(|e| PyRuntimeError::new_err(format!("nvfp4_gemm: {e:?}")))?;
        let sbb = b_scales.inner.to_vec::<u8>(&ctx).map_err(|e| PyRuntimeError::new_err(format!("nvfp4_gemm: {e:?}")))?;
        let mut af = vec![0.0f32; m * k];
        let mut bf = vec![0.0f32; n * k];
        let k_blks = k / blk;
        for r in 0..m {
            for c in 0..k {
                let byte = ab[r * (k / 2) + c / 2];
                let nib = if c % 2 == 0 { byte & 0x0F } else { (byte >> 4) & 0x0F };
                af[r * k + c] = E2M1_LUT[nib as usize] * decode_scale(sab[r * k_blks + c / blk]);
            }
        }
        for r in 0..n {
            for c in 0..k {
                let byte = bb[r * (k / 2) + c / 2];
                let nib = if c % 2 == 0 { byte & 0x0F } else { (byte >> 4) & 0x0F };
                bf[r * k + c] = E2M1_LUT[nib as usize] * decode_scale(sbb[r * k_blks + c / blk]);
            }
        }
        let at = synop_compute::DenseTensor::from_f32_slice(&ctx, &[m as i64, k as i64], &af)
            .map_err(|e| PyRuntimeError::new_err(format!("nvfp4_gemm: {e:?}")))?;
        let bt = synop_compute::DenseTensor::from_f32_slice(&ctx, &[n as i64, k as i64], &bf)
            .map_err(|e| PyRuntimeError::new_err(format!("nvfp4_gemm: {e:?}")))?;
        let out_f32 = synop_compute::ops::matmul_ex(&ctx, &at, &bt, false, true)
            .map_err(|e| PyRuntimeError::new_err(format!("nvfp4_gemm: {e:?}")))?;
        let out = if out_dt == ScalarDType::F32 {
            out_f32
        } else {
            out_f32.cast(&ctx, out_dt).map_err(|e| PyRuntimeError::new_err(format!("nvfp4_gemm: {e:?}")))?
        };
        return Ok(PyTensor { inner: out });
    }
    let out = synop_compute::kernels::dtype_cuda::cuda_nvfp4_tensorcore_gemm_raw(
        &ctx,
        &a_fp4.inner,
        &b_fp4_t.inner,
        &a_scales.inner,
        &b_scales.inner,
        m,
        n,
        k,
        out_dt,
        scale_mode,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("nvfp4_gemm: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (x, w_norm, w_proj, residual=None, eps=1e-6))]
fn tilert_rmsnorm_gemv_bf16(
    x: &PyTensor,
    w_norm: &PyTensor,
    w_proj: &PyTensor,
    residual: Option<&PyTensor>,
    eps: f32,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let out = synop_compute::kernels::tilert_cuda::cuda_tilert_rmsnorm_gemv_bf16(
        &ctx,
        &x.inner,
        &w_norm.inner,
        &w_proj.inner,
        residual.map(|r| &r.inner),
        eps,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("tilert_rmsnorm_gemv_bf16: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (x, w_norm, w_fp4, w_scales, n, residual=None, eps=1e-6))]
#[allow(clippy::too_many_arguments)]
fn tilert_rmsnorm_gemv_nvfp4(
    x: &PyTensor,
    w_norm: &PyTensor,
    w_fp4: &PyTensor,
    w_scales: &PyTensor,
    n: usize,
    residual: Option<&PyTensor>,
    eps: f32,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let out = synop_compute::kernels::tilert_cuda::cuda_tilert_rmsnorm_gemv_nvfp4(
        &ctx,
        &x.inner,
        &w_norm.inner,
        &w_fp4.inner,
        &w_scales.inner,
        residual.map(|r| &r.inner),
        n,
        eps,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("tilert_rmsnorm_gemv_nvfp4: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (x, w_norm, wg_fp4, wg_scales, wu_fp4, wu_scales, n, eps=1e-6))]
#[allow(clippy::too_many_arguments)]
fn tilert_rmsnorm_swiglu_nvfp4(
    x: &PyTensor,
    w_norm: &PyTensor,
    wg_fp4: &PyTensor,
    wg_scales: &PyTensor,
    wu_fp4: &PyTensor,
    wu_scales: &PyTensor,
    n: usize,
    eps: f32,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let out = synop_compute::kernels::tilert_cuda::cuda_tilert_rmsnorm_swiglu_nvfp4(
        &ctx,
        &x.inner,
        &w_norm.inner,
        &wg_fp4.inner,
        &wg_scales.inner,
        &wu_fp4.inner,
        &wu_scales.inner,
        n,
        eps,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("tilert_rmsnorm_swiglu_nvfp4: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (q, k, v, g, initial_state=None))]
fn gla(
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    g: &PyTensor,
    initial_state: Option<&PyTensor>,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let (out, st) = synop_compute::ops::delta_seq_fwd(
        &ctx,
        &q.inner,
        &k.inner,
        &v.inner,
        &g.inner,
        None,
        None,
        None,
        initial_state.map(|s| &s.inner),
        synop_compute::kernels::seq_arch_cuda::DeltaSeqMode::Gla,
        1,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("gla: {e:?}")))?;
    Ok((PyTensor { inner: out }, PyTensor { inner: st }))
}

#[pyfunction]
#[pyo3(signature = (q, k, v, alpha, beta, initial_state=None))]
fn gated_deltanet(
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    alpha: &PyTensor,
    beta: &PyTensor,
    initial_state: Option<&PyTensor>,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let (out, st) = synop_compute::ops::delta_seq_fwd(
        &ctx,
        &q.inner,
        &k.inner,
        &v.inner,
        &alpha.inner,
        Some(&beta.inner),
        None,
        None,
        initial_state.map(|s| &s.inner),
        synop_compute::kernels::seq_arch_cuda::DeltaSeqMode::GatedDeltaNet,
        1,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("gated_deltanet: {e:?}")))?;
    Ok((PyTensor { inner: out }, PyTensor { inner: st }))
}

#[pyfunction]
#[pyo3(signature = (q, k, v, alpha, beta, initial_state=None))]
fn kimi_delta_attention(
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    alpha: &PyTensor,
    beta: &PyTensor,
    initial_state: Option<&PyTensor>,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let (out, st) = synop_compute::ops::delta_seq_fwd(
        &ctx,
        &q.inner,
        &k.inner,
        &v.inner,
        &alpha.inner,
        Some(&beta.inner),
        None,
        None,
        initial_state.map(|s| &s.inner),
        synop_compute::kernels::seq_arch_cuda::DeltaSeqMode::KimiDelta,
        1,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("kimi_delta_attention: {e:?}")))?;
    Ok((PyTensor { inner: out }, PyTensor { inner: st }))
}

#[pyfunction]
#[pyo3(signature = (q, k, v, alpha, beta, initial_state=None))]
fn complex_kda(
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    alpha: &PyTensor,
    beta: &PyTensor,
    initial_state: Option<&PyTensor>,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let (out, st) = synop_compute::ops::delta_seq_fwd(
        &ctx,
        &q.inner,
        &k.inner,
        &v.inner,
        &alpha.inner,
        Some(&beta.inner),
        None,
        None,
        initial_state.map(|s| &s.inner),
        synop_compute::kernels::seq_arch_cuda::DeltaSeqMode::ComplexKda,
        1,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("complex_kda: {e:?}")))?;
    Ok((PyTensor { inner: out }, PyTensor { inner: st }))
}

#[pyfunction]
#[pyo3(signature = (q, k, v, alpha_grp, beta, group_size=16, initial_state=None))]
#[allow(clippy::too_many_arguments)]
fn solar_delta_attention(
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    alpha_grp: &PyTensor,
    beta: &PyTensor,
    group_size: usize,
    initial_state: Option<&PyTensor>,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let (out, st) = synop_compute::ops::delta_seq_fwd(
        &ctx,
        &q.inner,
        &k.inner,
        &v.inner,
        &alpha_grp.inner,
        Some(&beta.inner),
        None,
        None,
        initial_state.map(|s| &s.inner),
        synop_compute::kernels::seq_arch_cuda::DeltaSeqMode::SolarDelta,
        group_size,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("solar_delta_attention: {e:?}")))?;
    Ok((PyTensor { inner: out }, PyTensor { inner: st }))
}

#[pyfunction]
#[pyo3(signature = (q, k, v, alpha, beta_erase, beta_write, readout_gate, initial_state=None))]
#[allow(clippy::too_many_arguments)]
fn muir_attention(
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    alpha: &PyTensor,
    beta_erase: &PyTensor,
    beta_write: &PyTensor,
    readout_gate: &PyTensor,
    initial_state: Option<&PyTensor>,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let (out, st) = synop_compute::ops::delta_seq_fwd(
        &ctx,
        &q.inner,
        &k.inner,
        &v.inner,
        &alpha.inner,
        Some(&beta_erase.inner),
        Some(&beta_write.inner),
        Some(&readout_gate.inner),
        initial_state.map(|s| &s.inner),
        synop_compute::kernels::seq_arch_cuda::DeltaSeqMode::Muir,
        1,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("muir_attention: {e:?}")))?;
    Ok((PyTensor { inner: out }, PyTensor { inner: st }))
}

#[pyfunction]
#[pyo3(signature = (x, dt, a, b, c, d=None, initial_state=None))]
#[allow(clippy::too_many_arguments)]
fn mamba2_ssd(
    x: &PyTensor,
    dt: &PyTensor,
    a: &PyTensor,
    b: &PyTensor,
    c: &PyTensor,
    d: Option<&PyTensor>,
    initial_state: Option<&PyTensor>,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let (out, st) = synop_compute::ops::mamba2_ssd_fwd(
        &ctx,
        &x.inner,
        &dt.inner,
        &a.inner,
        &b.inner,
        &c.inner,
        d.map(|t| &t.inner),
        initial_state.map(|s| &s.inner),
    )
    .map_err(|e| PyRuntimeError::new_err(format!("mamba2_ssd: {e:?}")))?;
    Ok((PyTensor { inner: out }, PyTensor { inner: st }))
}

#[pyfunction]
#[pyo3(signature = (q_nope, q_pe, c_kv, k_pe, is_causal=true, scale=None))]
fn mla_attention(
    q_nope: &PyTensor,
    q_pe: &PyTensor,
    c_kv: &PyTensor,
    k_pe: &PyTensor,
    is_causal: bool,
    scale: Option<f32>,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&q_nope.inner)?;
    let d_eff = q_nope.inner.dims()[3] + q_pe.inner.dims()[3];
    let sc = scale.unwrap_or_else(|| 1.0 / (d_eff as f32).sqrt());
    let out = synop_compute::ops::mla_dense_fwd(
        &ctx,
        &q_nope.inner,
        &q_pe.inner,
        &c_kv.inner,
        &k_pe.inner,
        is_causal,
        sc,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("mla_attention: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (n, mode="legs", theta=1.0, device="cpu"))]
fn hippo_matrix(n: usize, mode: &str, theta: f32, device: &str) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = if device.eq_ignore_ascii_case("cuda") {
        device_ctx(synop_opschema::DeviceHandle::cuda(0))?
    } else {
        cpu_ctx()?
    };
    let (a, b) = synop_compute::ops::hippo_matrix(&ctx, n, mode, theta)
        .map_err(|e| PyRuntimeError::new_err(format!("hippo_matrix: {e:?}")))?;
    Ok((PyTensor { inner: a }, PyTensor { inner: b }))
}

#[pyfunction]
#[pyo3(signature = (u, dt, a, b, c, d=None, z=None))]
#[allow(clippy::too_many_arguments)]
fn mamba1_s6(
    u: &PyTensor,
    dt: &PyTensor,
    a: &PyTensor,
    b: &PyTensor,
    c: &PyTensor,
    d: Option<&PyTensor>,
    z: Option<&PyTensor>,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&u.inner)?;
    let out = synop_compute::ops::mamba1_s6_fwd(
        &ctx,
        &u.inner,
        &dt.inner,
        &a.inner,
        &b.inner,
        &c.inner,
        d.map(|t| &t.inner),
        z.map(|t| &t.inner),
    )
    .map_err(|e| PyRuntimeError::new_err(format!("mamba1_s6: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (x, dt, a, b, c, theta, beta_trap, gamma_trap, d=None, initial_state=None))]
#[allow(clippy::too_many_arguments)]
fn mamba3_forward(
    x: &PyTensor,
    dt: &PyTensor,
    a: &PyTensor,
    b: &PyTensor,
    c: &PyTensor,
    theta: &PyTensor,
    beta_trap: &PyTensor,
    gamma_trap: &PyTensor,
    d: Option<&PyTensor>,
    initial_state: Option<&PyTensor>,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let (out, st) = synop_compute::ops::mamba3_fwd(
        &ctx,
        &x.inner,
        &dt.inner,
        &a.inner,
        &b.inner,
        &c.inner,
        &theta.inner,
        &beta_trap.inner,
        &gamma_trap.inner,
        d.map(|t| &t.inner),
        initial_state.map(|s| &s.inner),
    )
    .map_err(|e| PyRuntimeError::new_err(format!("mamba3_forward: {e:?}")))?;
    Ok((PyTensor { inner: out }, PyTensor { inner: st }))
}

#[pyfunction]
#[pyo3(signature = (u, a_re, a_im, c_re, c_im, dt, d=None))]
#[allow(clippy::too_many_arguments)]
fn s4_forward(
    u: &PyTensor,
    a_re: &PyTensor,
    a_im: &PyTensor,
    c_re: &PyTensor,
    c_im: &PyTensor,
    dt: &PyTensor,
    d: Option<&PyTensor>,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&u.inner)?;
    let out = synop_compute::ops::s4_fwd(
        &ctx,
        &u.inner,
        &a_re.inner,
        &a_im.inner,
        &c_re.inner,
        &c_im.inner,
        &dt.inner,
        d.map(|t| &t.inner),
    )
    .map_err(|e| PyRuntimeError::new_err(format!("s4_forward: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (u, a_bar, b_bar))]
fn lmu_forward(u: &PyTensor, a_bar: &PyTensor, b_bar: &PyTensor) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&u.inner)?;
    let out = synop_compute::ops::lmu_fwd(&ctx, &u.inner, &a_bar.inner, &b_bar.inner)
        .map_err(|e| PyRuntimeError::new_err(format!("lmu_forward: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (q, k, v, score_mod="causal", window_size=256, scale=None, softcap=50.0, alibi_slopes=None, doc_ids=None, block_mask=None))]
#[allow(clippy::too_many_arguments)]
fn flex_attention(
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    score_mod: &str,
    window_size: usize,
    scale: Option<f32>,
    softcap: f32,
    alibi_slopes: Option<&PyTensor>,
    doc_ids: Option<&PyTensor>,
    block_mask: Option<&PyTensor>,
) -> PyResult<PyTensor> {
    use synop_compute::kernels::ssm_flex_cuda::FlexScoreMod;
    let ctx = ctx_for_tensor(&q.inner)?;
    let sm = match score_mod.trim().to_ascii_lowercase().as_str() {
        "none" => FlexScoreMod::None,
        "causal" => FlexScoreMod::Causal,
        "sliding_window" | "window" => FlexScoreMod::SlidingWindow,
        "alibi" => FlexScoreMod::Alibi,
        "softcap" => FlexScoreMod::Softcap,
        "causal_softcap" => FlexScoreMod::CausalSoftcap,
        "sliding_window_softcap" => FlexScoreMod::SlidingWindowSoftcap,
        "document_mask" | "doc_mask" => FlexScoreMod::DocumentMask,
        other => return Err(PyValueError::new_err(format!("flex_attention unknown score_mod '{other}'"))),
    };
    let sc = scale.unwrap_or_else(|| 1.0 / (q.inner.dims()[3] as f32).sqrt());
    let out = synop_compute::ops::flex_attention_fwd(
        &ctx,
        &q.inner,
        &k.inner,
        &v.inner,
        sm,
        window_size,
        sc,
        softcap,
        alibi_slopes.map(|t| &t.inner),
        doc_ids.map(|t| &t.inner),
        block_mask.map(|t| &t.inner),
    )
    .map_err(|e| PyRuntimeError::new_err(format!("flex_attention: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (q, k, v, alpha, beta, initial_state=None))]
fn gated_delta_product(
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    alpha: &PyTensor,
    beta: &PyTensor,
    initial_state: Option<&PyTensor>,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let (out, st) = synop_compute::ops::gdp_fwd(
        &ctx,
        &q.inner,
        &k.inner,
        &v.inner,
        &alpha.inner,
        &beta.inner,
        initial_state.map(|s| &s.inner),
    )
    .map_err(|e| PyRuntimeError::new_err(format!("gated_delta_product: {e:?}")))?;
    Ok((PyTensor { inner: out }, PyTensor { inner: st }))
}

#[pyfunction]
#[pyo3(signature = (logits, k, norm_weights=true, use_sigmoid=false, router_bias=None))]
fn moe_topk_router(
    logits: &PyTensor,
    k: usize,
    norm_weights: bool,
    use_sigmoid: bool,
    router_bias: Option<&PyTensor>,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&logits.inner)?;
    let (w, ids) = synop_compute::ops::moe_topk_router(
        &ctx,
        &logits.inner,
        k,
        norm_weights,
        use_sigmoid,
        router_bias.map(|b| &b.inner),
    )
    .map_err(|e| PyRuntimeError::new_err(format!("moe_topk_router: {e:?}")))?;
    Ok((PyTensor { inner: w }, PyTensor { inner: ids }))
}

#[pyfunction]
#[pyo3(signature = (x, w_gate, w_up, w_down, topk_weights, topk_ids))]
fn moe_swiglu_ffn(
    x: &PyTensor,
    w_gate: &PyTensor,
    w_up: &PyTensor,
    w_down: &PyTensor,
    topk_weights: &PyTensor,
    topk_ids: &PyTensor,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let out = synop_compute::ops::moe_swiglu_ffn(
        &ctx,
        &x.inner,
        &w_gate.inner,
        &w_up.inner,
        &w_down.inner,
        &topk_weights.inner,
        &topk_ids.inner,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("moe_swiglu_ffn: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (q, k, v, k_cmp, v_cmp, branch_gates, block_size=32, top_n=4, window_size=128, scale=None))]
#[allow(clippy::too_many_arguments)]
fn nsa_attention(
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    k_cmp: &PyTensor,
    v_cmp: &PyTensor,
    branch_gates: &PyTensor,
    block_size: usize,
    top_n: usize,
    window_size: usize,
    scale: Option<f32>,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let sc = scale.unwrap_or_else(|| 1.0 / (q.inner.dims()[3] as f32).sqrt());
    let out = synop_compute::ops::nsa_attention_fwd(
        &ctx,
        &q.inner,
        &k.inner,
        &v.inner,
        &k_cmp.inner,
        &v_cmp.inner,
        &branch_gates.inner,
        block_size,
        top_n,
        window_size,
        sc,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("nsa_attention: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (q, k, v, dilation=2, is_causal=true, scale=None))]
fn dilated_sparse_attention(
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    dilation: usize,
    is_causal: bool,
    scale: Option<f32>,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let sc = scale.unwrap_or_else(|| 1.0 / (q.inner.dims()[3] as f32).sqrt());
    let out = synop_compute::ops::dilated_sparse_attn_fwd(
        &ctx, &q.inner, &k.inner, &v.inner, dilation, is_causal, sc,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("dilated_sparse_attention: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (q, k, v, block_mask, is_causal=true, scale=None))]
fn block_sparse_attention(
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    block_mask: &PyTensor,
    is_causal: bool,
    scale: Option<f32>,
) -> PyResult<PyTensor> {
    use synop_compute::kernels::ssm_flex_cuda::FlexScoreMod;
    let ctx = ctx_for_tensor(&q.inner)?;
    let sc = scale.unwrap_or_else(|| 1.0 / (q.inner.dims()[3] as f32).sqrt());
    let sm = if is_causal { FlexScoreMod::Causal } else { FlexScoreMod::None };
    let out = synop_compute::ops::flex_attention_fwd(
        &ctx, &q.inner, &k.inner, &v.inner, sm, 0, sc, 50.0, None, None, Some(&block_mask.inner),
    )
    .map_err(|e| PyRuntimeError::new_err(format!("block_sparse_attention: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (q, k, v, compress_ratio=64, window_size=128, local_gate=0.5, scale=None))]
fn hca_attention(
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    compress_ratio: usize,
    window_size: usize,
    local_gate: f32,
    scale: Option<f32>,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let sc = scale.unwrap_or_else(|| 1.0 / (q.inner.dims()[3] as f32).sqrt());
    let out = synop_compute::ops::hca_attention_fwd(
        &ctx, &q.inner, &k.inner, &v.inner, compress_ratio, window_size, local_gate, sc,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("hca_attention: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (q, k, v, compress_ratio=4, top_k=32, window_size=64, local_gate=0.5, scale=None))]
#[allow(clippy::too_many_arguments)]
fn csa_attention(
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    compress_ratio: usize,
    top_k: usize,
    window_size: usize,
    local_gate: f32,
    scale: Option<f32>,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let sc = scale.unwrap_or_else(|| 1.0 / (q.inner.dims()[3] as f32).sqrt());
    let out = synop_compute::ops::csa_attention_fwd(
        &ctx, &q.inner, &k.inner, &v.inner, compress_ratio, top_k, window_size, local_gate, sc,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("csa_attention: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (q1, q2, c_kv, lambda_val=0.5, out_gate=None, is_causal=true, scale=None))]
#[allow(clippy::too_many_arguments)]
fn gdla_attention(
    q1: &PyTensor,
    q2: &PyTensor,
    c_kv: &PyTensor,
    lambda_val: f32,
    out_gate: Option<&PyTensor>,
    is_causal: bool,
    scale: Option<f32>,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&q1.inner)?;
    let sc = scale.unwrap_or_else(|| 1.0 / (q1.inner.dims()[3] as f32).sqrt());
    let out = synop_compute::ops::gdla_attention_fwd(
        &ctx,
        &q1.inner,
        &q2.inner,
        &c_kv.inner,
        lambda_val,
        out_gate.map(|g| &g.inner),
        is_causal,
        sc,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("gdla_attention: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (x, w_lat_down, w_lat_up, w_gate, w_up, w_down, topk_weights, topk_ids, norm_weight=None))]
#[allow(clippy::too_many_arguments)]
fn latent_moe_ffn(
    x: &PyTensor,
    w_lat_down: &PyTensor,
    w_lat_up: &PyTensor,
    w_gate: &PyTensor,
    w_up: &PyTensor,
    w_down: &PyTensor,
    topk_weights: &PyTensor,
    topk_ids: &PyTensor,
    norm_weight: Option<&PyTensor>,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let out = synop_compute::ops::latent_moe_ffn(
        &ctx,
        &x.inner,
        &w_lat_down.inner,
        &w_lat_up.inner,
        &w_gate.inner,
        &w_up.inner,
        &w_down.inner,
        &topk_weights.inner,
        &topk_ids.inner,
        norm_weight.map(|w| &w.inner),
    )
    .map_err(|e| PyRuntimeError::new_err(format!("latent_moe_ffn: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (router_probs, topk_ids, num_experts, alpha=0.01))]
fn moe_load_balance_loss(
    router_probs: &PyTensor,
    topk_ids: &PyTensor,
    num_experts: usize,
    alpha: f32,
) -> PyResult<(f32, PyTensor)> {
    let ctx = ctx_for_tensor(&router_probs.inner)?;
    let (loss, cnt) = synop_compute::ops::moe_load_balance_loss(
        &ctx, &router_probs.inner, &topk_ids.inner, num_experts, alpha,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("moe_load_balance_loss: {e:?}")))?;
    Ok((loss, PyTensor { inner: cnt }))
}

#[pyfunction]
#[pyo3(signature = (router_bias, topk_ids, num_experts, gamma=0.001))]
fn moe_update_router_bias(
    router_bias: &PyTensor,
    topk_ids: &PyTensor,
    num_experts: usize,
    gamma: f32,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&router_bias.inner)?;
    let (new_b, cnt) = synop_compute::ops::moe_update_router_bias(
        &ctx, &router_bias.inner, &topk_ids.inner, num_experts, gamma,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("moe_update_router_bias: {e:?}")))?;
    Ok((PyTensor { inner: new_b }, PyTensor { inner: cnt }))
}

#[pyfunction]
#[pyo3(signature = (streams, h_raw, sinkhorn_iters=5))]
fn mhc_sinkhorn_residual(
    streams: &PyTensor,
    h_raw: &PyTensor,
    sinkhorn_iters: usize,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&streams.inner)?;
    let out = synop_compute::ops::mhc_sinkhorn_residual(&ctx, &streams.inner, &h_raw.inner, sinkhorn_iters)
        .map_err(|e| PyRuntimeError::new_err(format!("mhc_sinkhorn_residual: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (x, shift, scale, gate=None, residual=None, eps=1e-6))]
#[allow(clippy::too_many_arguments)]
fn adaln_zero(
    x: &PyTensor,
    shift: &PyTensor,
    scale: &PyTensor,
    gate: Option<&PyTensor>,
    residual: Option<&PyTensor>,
    eps: f32,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let out = synop_compute::ops::adaln_zero(
        &ctx, &x.inner, &shift.inner, &scale.inner, gate.map(|t| &t.inner), residual.map(|t| &t.inner), eps,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("adaln_zero: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (x, pos_t, pos_h, pos_w, theta_base=10000.0))]
fn mrope_3d(
    x: &PyTensor,
    pos_t: &PyTensor,
    pos_h: &PyTensor,
    pos_w: &PyTensor,
    theta_base: f32,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let out = synop_compute::ops::mrope_3d(&ctx, &x.inner, &pos_t.inner, &pos_h.inner, &pos_w.inner, theta_base)
        .map_err(|e| PyRuntimeError::new_err(format!("mrope_3d: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (q, k, v, kernel_size=7, scale=None))]
fn natten_2d(
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    kernel_size: usize,
    scale: Option<f32>,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let sc = scale.unwrap_or_else(|| 1.0 / (q.inner.dims()[4] as f32).sqrt());
    let out = synop_compute::ops::natten_2d(&ctx, &q.inner, &k.inner, &v.inner, kernel_size, sc)
        .map_err(|e| PyRuntimeError::new_err(format!("natten_2d: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (wav, mel_fb, n_fft=512, hop_length=160, win_length=400))]
fn stft_log_mel(
    wav: &PyTensor,
    mel_fb: &PyTensor,
    n_fft: usize,
    hop_length: usize,
    win_length: usize,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&wav.inner)?;
    let out = synop_compute::ops::stft_log_mel(&ctx, &wav.inner, &mel_fb.inner, n_fft, hop_length, win_length)
        .map_err(|e| PyRuntimeError::new_err(format!("stft_log_mel: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn rvq_quantize(x: &PyTensor, codebooks: &PyTensor) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let (q, ids) = synop_compute::ops::rvq_quantize(&ctx, &x.inner, &codebooks.inner)
        .map_err(|e| PyRuntimeError::new_err(format!("rvq_quantize: {e:?}")))?;
    Ok((PyTensor { inner: q }, PyTensor { inner: ids }))
}

#[pyfunction]
fn fsq_quantize(x: &PyTensor, levels: &PyTensor) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let (q, idx) = synop_compute::ops::fsq_quantize(&ctx, &x.inner, &levels.inner)
        .map_err(|e| PyRuntimeError::new_err(format!("fsq_quantize: {e:?}")))?;
    Ok((PyTensor { inner: q }, PyTensor { inner: idx }))
}

#[pyfunction]
fn knn_3d(query: &PyTensor, support: &PyTensor, k: usize) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&query.inner)?;
    let (idx, dist) = synop_compute::ops::knn_3d(&ctx, &query.inner, &support.inner, k)
        .map_err(|e| PyRuntimeError::new_err(format!("knn_3d: {e:?}")))?;
    Ok((PyTensor { inner: idx }, PyTensor { inner: dist }))
}

#[pyfunction]
fn gnn_scatter_add(src: &PyTensor, index: &PyTensor, dim_size: usize) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&src.inner)?;
    let out = synop_compute::ops::scatter_add(&ctx, &src.inner, &index.inner, dim_size)
        .map_err(|e| PyRuntimeError::new_err(format!("gnn_scatter_add: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (input, rois, output_h, output_w, spatial_scale=1.0, sampling_ratio=0))]
fn roi_align_2d(
    input: &PyTensor,
    rois: &PyTensor,
    output_h: usize,
    output_w: usize,
    spatial_scale: f32,
    sampling_ratio: usize,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&input.inner)?;
    let out = synop_compute::ops::roi_align_2d(&ctx, &input.inner, &rois.inner, output_h, output_w, spatial_scale, sampling_ratio)
        .map_err(|e| PyRuntimeError::new_err(format!("roi_align_2d: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (boxes, scores, iou_threshold=0.5))]
fn nms_2d(boxes: &PyTensor, scores: &PyTensor, iou_threshold: f32) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&boxes.inner)?;
    let out = synop_compute::ops::nms_2d(&ctx, &boxes.inner, &scores.inner, iou_threshold)
        .map_err(|e| PyRuntimeError::new_err(format!("nms_2d: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn sam_memory_attention(q_curr: &PyTensor, k_mem: &PyTensor, v_mem: &PyTensor) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&q_curr.inner)?;
    let out = synop_compute::ops::sam_memory_attention(&ctx, &q_curr.inner, &k_mem.inner, &v_mem.inner)
        .map_err(|e| PyRuntimeError::new_err(format!("sam_memory_attention: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn sam_two_way_attention(queries: &PyTensor, keys: &PyTensor, vals: &PyTensor) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&queries.inner)?;
    let (qo, ko) = synop_compute::ops::sam_two_way_attention(&ctx, &queries.inner, &keys.inner, &vals.inner)
        .map_err(|e| PyRuntimeError::new_err(format!("sam_two_way_attention: {e:?}")))?;
    Ok((PyTensor { inner: qo }, PyTensor { inner: ko }))
}

#[pyfunction]
#[pyo3(signature = (x, eps=1e-8))]
fn dino_koleo_loss(x: &PyTensor, eps: f32) -> PyResult<f32> {
    let ctx = ctx_for_tensor(&x.inner)?;
    synop_compute::ops::dino_koleo_loss(&ctx, &x.inner, eps)
        .map_err(|e| PyRuntimeError::new_err(format!("dino_koleo_loss: {e:?}")))
}

#[pyfunction]
#[pyo3(signature = (logits, temp=0.05, iters=3))]
fn dino_sinkhorn_knopp(logits: &PyTensor, temp: f32, iters: usize) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&logits.inner)?;
    let out = synop_compute::ops::dino_sinkhorn_knopp(&ctx, &logits.inner, temp, iters)
        .map_err(|e| PyRuntimeError::new_err(format!("dino_sinkhorn_knopp: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (x, weight, bias=None, stride=(1,1,1), spatial_pad=(0,0)))]
fn causal_conv3d(
    x: &PyTensor,
    weight: &PyTensor,
    bias: Option<&PyTensor>,
    stride: (usize, usize, usize),
    spatial_pad: (usize, usize),
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let out = synop_compute::ops::causal_conv3d(
        &ctx,
        &x.inner,
        &weight.inner,
        bias.map(|b| &b.inner),
        [stride.0, stride.1, stride.2],
        [spatial_pad.0, spatial_pad.1],
    )
    .map_err(|e| PyRuntimeError::new_err(format!("causal_conv3d: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn patchify_3d(x: &PyTensor, pt: usize, ph: usize, pw: usize) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let out = synop_compute::ops::patchify_3d(&ctx, &x.inner, pt, ph, pw)
        .map_err(|e| PyRuntimeError::new_err(format!("patchify_3d: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn unpatchify_3d(
    tokens: &PyTensor,
    t: usize,
    h: usize,
    w: usize,
    pt: usize,
    ph: usize,
    pw: usize,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&tokens.inner)?;
    let out = synop_compute::ops::unpatchify_3d(&ctx, &tokens.inner, t, h, w, pt, ph, pw)
        .map_err(|e| PyRuntimeError::new_err(format!("unpatchify_3d: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (q, k, v, wt=3, wh=3, ww=3, scale=None))]
fn video_sta_3d(
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    wt: usize,
    wh: usize,
    ww: usize,
    scale: Option<f32>,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let s = scale.unwrap_or_else(|| 1.0f32 / (q.inner.dims()[5].max(1) as f32).sqrt());
    let out = synop_compute::ops::video_sta_3d(&ctx, &q.inner, &k.inner, &v.inner, wt, wh, ww, s)
        .map_err(|e| PyRuntimeError::new_err(format!("video_sta_3d: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn conformer_conv_module(
    x: &PyTensor,
    pw1_w: &PyTensor,
    dw_w: &PyTensor,
    pw2_w: &PyTensor,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let out = synop_compute::ops::conformer_conv_module(&ctx, &x.inner, &pw1_w.inner, &dw_w.inner, &pw2_w.inner)
        .map_err(|e| PyRuntimeError::new_err(format!("conformer_conv_module: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (log_probs, targets, input_lengths, target_lengths, blank=0))]
fn ctc_loss_gpu(
    log_probs: &PyTensor,
    targets: &PyTensor,
    input_lengths: &PyTensor,
    target_lengths: &PyTensor,
    blank: usize,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&log_probs.inner)?;
    let out = synop_compute::ops::ctc_loss_gpu(&ctx, &log_probs.inner, &targets.inner, &input_lengths.inner, &target_lengths.inner, blank)
        .map_err(|e| PyRuntimeError::new_err(format!("ctc_loss_gpu: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn fps_3d(points: &PyTensor, n_samples: usize) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&points.inner)?;
    let out = synop_compute::ops::fps_3d(&ctx, &points.inner, n_samples)
        .map_err(|e| PyRuntimeError::new_err(format!("fps_3d: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn ball_query_3d(query: &PyTensor, support: &PyTensor, radius: f32, max_neighbors: usize) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&query.inner)?;
    let out = synop_compute::ops::ball_query_3d(&ctx, &query.inner, &support.inner, radius, max_neighbors)
        .map_err(|e| PyRuntimeError::new_err(format!("ball_query_3d: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn gnn_segment_softmax(src: &PyTensor, index: &PyTensor, num_segments: usize) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&src.inner)?;
    let out = synop_compute::ops::gnn_segment_softmax(&ctx, &src.inner, &index.inner, num_segments)
        .map_err(|e| PyRuntimeError::new_err(format!("gnn_segment_softmax: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn fno2d_spectral_conv(x: &PyTensor, w_re: &PyTensor, w_im: &PyTensor) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let out = synop_compute::ops::fno2d_spectral_conv(&ctx, &x.inner, &w_re.inner, &w_im.inner)
        .map_err(|e| PyRuntimeError::new_err(format!("fno2d_spectral_conv: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (grad_out, x, shift, scale, gate=None, eps=1e-6))]
fn adaln_zero_bwd(
    grad_out: &PyTensor,
    x: &PyTensor,
    shift: &PyTensor,
    scale: &PyTensor,
    gate: Option<&PyTensor>,
    eps: f32,
) -> PyResult<(PyTensor, PyTensor, PyTensor, Option<PyTensor>)> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let (dx, dsh, dsc, dg) = synop_compute::ops::adaln_zero_bwd(
        &ctx,
        &grad_out.inner,
        &x.inner,
        &shift.inner,
        &scale.inner,
        gate.map(|g| &g.inner),
        eps,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("adaln_zero_bwd: {e:?}")))?;
    Ok((
        PyTensor { inner: dx },
        PyTensor { inner: dsh },
        PyTensor { inner: dsc },
        dg.map(|t| PyTensor { inner: t }),
    ))
}

#[pyfunction]
#[pyo3(signature = (grad_out, pos_t, pos_h, pos_w, theta_base=10000.0))]
fn mrope_3d_bwd(
    grad_out: &PyTensor,
    pos_t: &PyTensor,
    pos_h: &PyTensor,
    pos_w: &PyTensor,
    theta_base: f32,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&grad_out.inner)?;
    let dx = synop_compute::ops::mrope_3d_bwd(&ctx, &grad_out.inner, &pos_t.inner, &pos_h.inner, &pos_w.inner, theta_base)
        .map_err(|e| PyRuntimeError::new_err(format!("mrope_3d_bwd: {e:?}")))?;
    Ok(PyTensor { inner: dx })
}

#[pyfunction]
#[pyo3(signature = (grad_out, rois, n, c, h, w, spatial_scale=1.0, sampling_ratio=0))]
#[allow(clippy::too_many_arguments)]
fn roi_align_2d_bwd(
    grad_out: &PyTensor,
    rois: &PyTensor,
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    spatial_scale: f32,
    sampling_ratio: usize,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&grad_out.inner)?;
    let dx = synop_compute::ops::roi_align_2d_bwd(&ctx, &grad_out.inner, &rois.inner, n, c, h, w, spatial_scale, sampling_ratio)
        .map_err(|e| PyRuntimeError::new_err(format!("roi_align_2d_bwd: {e:?}")))?;
    Ok(PyTensor { inner: dx })
}

#[pyfunction]
#[pyo3(signature = (grad_out, x, weight, has_bias=false, stride=(1,1,1), spatial_pad=(0,0)))]
fn causal_conv3d_bwd(
    grad_out: &PyTensor,
    x: &PyTensor,
    weight: &PyTensor,
    has_bias: bool,
    stride: (usize, usize, usize),
    spatial_pad: (usize, usize),
) -> PyResult<(PyTensor, PyTensor, Option<PyTensor>)> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let (dx, dw, db) = synop_compute::ops::causal_conv3d_bwd(
        &ctx,
        &grad_out.inner,
        &x.inner,
        &weight.inner,
        has_bias,
        [stride.0, stride.1, stride.2],
        [spatial_pad.0, spatial_pad.1],
    )
    .map_err(|e| PyRuntimeError::new_err(format!("causal_conv3d_bwd: {e:?}")))?;
    Ok((
        PyTensor { inner: dx },
        PyTensor { inner: dw },
        db.map(|t| PyTensor { inner: t }),
    ))
}

#[pyfunction]
fn patchify_3d_bwd(
    grad_out: &PyTensor,
    t: usize,
    h: usize,
    w: usize,
    pt: usize,
    ph: usize,
    pw: usize,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&grad_out.inner)?;
    let dx = synop_compute::ops::patchify_3d_bwd(&ctx, &grad_out.inner, t, h, w, pt, ph, pw)
        .map_err(|e| PyRuntimeError::new_err(format!("patchify_3d_bwd: {e:?}")))?;
    Ok(PyTensor { inner: dx })
}

#[pyfunction]
fn conformer_conv_module_bwd(
    grad_out: &PyTensor,
    x: &PyTensor,
    pw1_w: &PyTensor,
    dw_w: &PyTensor,
    pw2_w: &PyTensor,
) -> PyResult<(PyTensor, PyTensor, PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let (dx, dp1, ddw, dp2) = synop_compute::ops::conformer_conv_module_bwd(
        &ctx,
        &grad_out.inner,
        &x.inner,
        &pw1_w.inner,
        &dw_w.inner,
        &pw2_w.inner,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("conformer_conv_module_bwd: {e:?}")))?;
    Ok((
        PyTensor { inner: dx },
        PyTensor { inner: dp1 },
        PyTensor { inner: ddw },
        PyTensor { inner: dp2 },
    ))
}

#[pyfunction]
#[pyo3(signature = (log_probs, targets, input_lengths, target_lengths, blank=0))]
fn ctc_loss_bwd(
    log_probs: &PyTensor,
    targets: &PyTensor,
    input_lengths: &PyTensor,
    target_lengths: &PyTensor,
    blank: usize,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&log_probs.inner)?;
    let (loss, dlp) = synop_compute::ops::ctc_loss_bwd(
        &ctx,
        &log_probs.inner,
        &targets.inner,
        &input_lengths.inner,
        &target_lengths.inner,
        blank,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("ctc_loss_bwd: {e:?}")))?;
    Ok((PyTensor { inner: loss }, PyTensor { inner: dlp }))
}

#[pyfunction]
fn gnn_segment_softmax_bwd(
    grad_out: &PyTensor,
    softmax_out: &PyTensor,
    index: &PyTensor,
    num_segments: usize,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&grad_out.inner)?;
    let dsrc = synop_compute::ops::gnn_segment_softmax_bwd(
        &ctx,
        &grad_out.inner,
        &softmax_out.inner,
        &index.inner,
        num_segments,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("gnn_segment_softmax_bwd: {e:?}")))?;
    Ok(PyTensor { inner: dsrc })
}

#[pyfunction]
fn fno2d_spectral_conv_bwd(
    grad_out: &PyTensor,
    x: &PyTensor,
    w_re: &PyTensor,
    w_im: &PyTensor,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let (dx, dwr, dwi) = synop_compute::ops::fno2d_spectral_conv_bwd(&ctx, &grad_out.inner, &x.inner, &w_re.inner, &w_im.inner)
        .map_err(|e| PyRuntimeError::new_err(format!("fno2d_spectral_conv_bwd: {e:?}")))?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: dwr }, PyTensor { inner: dwi }))
}

#[pyfunction]
fn gla_bwd(
    grad_out: &PyTensor,
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    g: &PyTensor,
) -> PyResult<(PyTensor, PyTensor, PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let (dq, dk, dv, dg) = synop_compute::ops::gla_bwd(&ctx, &grad_out.inner, &q.inner, &k.inner, &v.inner, &g.inner)
        .map_err(|e| PyRuntimeError::new_err(format!("gla_bwd: {e:?}")))?;
    Ok((PyTensor { inner: dq }, PyTensor { inner: dk }, PyTensor { inner: dv }, PyTensor { inner: dg }))
}

#[pyfunction]
fn gated_deltanet_bwd(
    grad_out: &PyTensor,
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    alpha: &PyTensor,
    beta: &PyTensor,
) -> PyResult<(PyTensor, PyTensor, PyTensor, PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let (dq, dk, dv, da, db) = synop_compute::ops::gated_deltanet_bwd(
        &ctx, &grad_out.inner, &q.inner, &k.inner, &v.inner, &alpha.inner, &beta.inner,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("gated_deltanet_bwd: {e:?}")))?;
    Ok((
        PyTensor { inner: dq },
        PyTensor { inner: dk },
        PyTensor { inner: dv },
        PyTensor { inner: da },
        PyTensor { inner: db },
    ))
}

#[pyfunction]
#[pyo3(signature = (grad_out, x, dt, a, b, c, d=None))]
fn mamba2_ssd_bwd(
    grad_out: &PyTensor,
    x: &PyTensor,
    dt: &PyTensor,
    a: &PyTensor,
    b: &PyTensor,
    c: &PyTensor,
    d: Option<&PyTensor>,
) -> PyResult<(PyTensor, PyTensor, PyTensor, PyTensor, PyTensor, Option<PyTensor>)> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let (dx, ddt, da, db, dc, dd) = synop_compute::ops::mamba2_ssd_bwd(
        &ctx, &grad_out.inner, &x.inner, &dt.inner, &a.inner, &b.inner, &c.inner, d.map(|t| &t.inner),
    )
    .map_err(|e| PyRuntimeError::new_err(format!("mamba2_ssd_bwd: {e:?}")))?;
    Ok((
        PyTensor { inner: dx },
        PyTensor { inner: ddt },
        PyTensor { inner: da },
        PyTensor { inner: db },
        PyTensor { inner: dc },
        dd.map(|t| PyTensor { inner: t }),
    ))
}

#[pyfunction]
#[pyo3(signature = (grad_out, q, k, v, out, kernel_size=3, scale=None))]
fn natten_2d_bwd(
    grad_out: &PyTensor,
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    out: &PyTensor,
    kernel_size: usize,
    scale: Option<f32>,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let s = scale.unwrap_or_else(|| 1.0f32 / (q.inner.dims()[4].max(1) as f32).sqrt());
    let (dq, dk, dv) = synop_compute::ops::natten_2d_bwd(&ctx, &grad_out.inner, &q.inner, &k.inner, &v.inner, &out.inner, kernel_size, s)
        .map_err(|e| PyRuntimeError::new_err(format!("natten_2d_bwd: {e:?}")))?;
    Ok((PyTensor { inner: dq }, PyTensor { inner: dk }, PyTensor { inner: dv }))
}

#[pyfunction]
#[pyo3(signature = (grad_out, q, k, v, out, wt=3, wh=3, ww=3, scale=None))]
#[allow(clippy::too_many_arguments)]
fn video_sta_3d_bwd(
    grad_out: &PyTensor,
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    out: &PyTensor,
    wt: usize,
    wh: usize,
    ww: usize,
    scale: Option<f32>,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let s = scale.unwrap_or_else(|| 1.0f32 / (q.inner.dims()[5].max(1) as f32).sqrt());
    let (dq, dk, dv) = synop_compute::ops::video_sta_3d_bwd(&ctx, &grad_out.inner, &q.inner, &k.inner, &v.inner, &out.inner, wt, wh, ww, s)
        .map_err(|e| PyRuntimeError::new_err(format!("video_sta_3d_bwd: {e:?}")))?;
    Ok((PyTensor { inner: dq }, PyTensor { inner: dk }, PyTensor { inner: dv }))
}

#[pyfunction]
fn version() -> &'static str {
    crate::version()
}

#[pyfunction]
fn target_backends() -> Vec<&'static str> {
    crate::target_backends().to_vec()
}

#[pyfunction]
fn abi_version() -> u32 {
    SCHEMA_ABI_VERSION
}

#[pyfunction]
fn core_op_count() -> usize {
    CoreOpTableView::pin_core_op_table().len()
}

/// Enables or disables TF32 Tensor Core acceleration globally across all cached/future device contexts.
#[pyfunction]
fn set_allow_tf32(allow: bool) -> PyResult<()> {
    GLOBAL_ALLOW_TF32.store(allow, std::sync::atomic::Ordering::Relaxed);
    if let Some(cache) = DEV_CTXS.get() {
        let guard = cache
            .lock()
            .map_err(|_| PyRuntimeError::new_err("device context cache mutex poisoned"))?;
        for ctx in guard.values() {
            ctx.set_allow_tf32(allow);
        }
    }
    Ok(())
}

/// Returns whether TF32 Tensor Core acceleration is currently enabled globally.
#[pyfunction]
fn get_allow_tf32() -> bool {
    GLOBAL_ALLOW_TF32.load(std::sync::atomic::Ordering::Relaxed)
}

/// Native PyO3 extension module loaded as `synop._core`.
#[pyfunction]
#[pyo3(signature = (go, q, k, v, score_mod="causal", window_size=0, scale=None, softcap=0.0, alibi_slopes=None))]
#[allow(clippy::too_many_arguments)]
fn flex_attention_bwd(
    go: &PyTensor,
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    score_mod: &str,
    window_size: usize,
    scale: Option<f32>,
    softcap: f32,
    alibi_slopes: Option<&PyTensor>,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = device_ctx(q.inner.device())?;
    let sm = match score_mod {
        "none" | "full" => synop_compute::kernels::ssm_flex_cuda::FlexScoreMod::None,
        "causal" => synop_compute::kernels::ssm_flex_cuda::FlexScoreMod::Causal,
        "sliding_window" | "window" => synop_compute::kernels::ssm_flex_cuda::FlexScoreMod::SlidingWindow,
        "alibi" => synop_compute::kernels::ssm_flex_cuda::FlexScoreMod::Alibi,
        "softcap" | "tanh_softcap" => synop_compute::kernels::ssm_flex_cuda::FlexScoreMod::Softcap,
        "doc_mask" | "document" => synop_compute::kernels::ssm_flex_cuda::FlexScoreMod::DocumentMask,
        other => {
            return Err(PyValueError::new_err(format!(
                "flex_attention_bwd unknown score_mod '{other}'"
            )));
        }
    };
    let sc = scale.unwrap_or_else(|| 1.0f32 / (q.inner.dims()[3] as f32).sqrt());
    let (dq, dk, dv) = synop_compute::kernels::core_arch_bwd::flex_attention_bwd(
        &ctx,
        &go.inner,
        &q.inner,
        &k.inner,
        &v.inner,
        sm,
        window_size,
        sc,
        softcap,
        alibi_slopes.map(|t| &t.inner),
    )
    .map_err(|e| PyRuntimeError::new_err(format!("flex_attention_bwd: {e:?}")))?;
    Ok((
        PyTensor { inner: dq },
        PyTensor { inner: dk },
        PyTensor { inner: dv },
    ))
}

#[pyfunction]
fn moe_swiglu_ffn_bwd(
    go: &PyTensor,
    x: &PyTensor,
    w_gate: &PyTensor,
    w_up: &PyTensor,
    w_down: &PyTensor,
    topk_weights: &PyTensor,
    topk_ids: &PyTensor,
) -> PyResult<(PyTensor, PyTensor, PyTensor, PyTensor, PyTensor)> {
    let ctx = device_ctx(x.inner.device())?;
    let (dx, dwg, dwu, dwd, dtw) = synop_compute::kernels::core_arch_bwd::moe_swiglu_ffn_bwd(
        &ctx,
        &go.inner,
        &x.inner,
        &w_gate.inner,
        &w_up.inner,
        &w_down.inner,
        &topk_weights.inner,
        &topk_ids.inner,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("moe_swiglu_ffn_bwd: {e:?}")))?;
    Ok((
        PyTensor { inner: dx },
        PyTensor { inner: dwg },
        PyTensor { inner: dwu },
        PyTensor { inner: dwd },
        PyTensor { inner: dtw },
    ))
}

#[pyfunction]
#[pyo3(signature = (go, streams, h_raw, sinkhorn_iters=5))]
fn mhc_sinkhorn_residual_bwd(
    go: &PyTensor,
    streams: &PyTensor,
    h_raw: &PyTensor,
    sinkhorn_iters: usize,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = device_ctx(streams.inner.device())?;
    let (dx, dh) = synop_compute::kernels::core_arch_bwd::mhc_sinkhorn_residual_bwd(
        &ctx,
        &go.inner,
        &streams.inner,
        &h_raw.inner,
        sinkhorn_iters,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("mhc_sinkhorn_residual_bwd: {e:?}")))?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: dh }))
}

#[pyfunction]
#[pyo3(signature = (x, eps=1e-8))]
fn dino_koleo_loss_bwd(x: &PyTensor, eps: f32) -> PyResult<(f32, PyTensor)> {
    let ctx = device_ctx(x.inner.device())?;
    let (loss, dx) = synop_compute::kernels::core_arch_bwd::dino_koleo_loss_bwd(&ctx, &x.inner, eps)
        .map_err(|e| PyRuntimeError::new_err(format!("dino_koleo_loss_bwd: {e:?}")))?;
    Ok((loss, PyTensor { inner: dx }))
}

#[pymodule]
fn _core(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", crate::VERSION)?;
    m.add_class::<PyDevice>()?;
    m.add_class::<PyTensor>()?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(target_backends, m)?)?;
    m.add_function(wrap_pyfunction!(abi_version, m)?)?;
    m.add_function(wrap_pyfunction!(core_op_count, m)?)?;
    m.add_function(wrap_pyfunction!(set_allow_tf32, m)?)?;
    m.add_function(wrap_pyfunction!(get_allow_tf32, m)?)?;
    m.add_function(wrap_pyfunction!(dlpack::from_dlpack, m)?)?;
    m.add_function(wrap_pyfunction!(cat, m)?)?;
    m.add_function(wrap_pyfunction!(stack, m)?)?;
    m.add_function(wrap_pyfunction!(where_select, m)?)?;
    m.add_function(wrap_pyfunction!(topk, m)?)?;
    m.add_function(wrap_pyfunction!(gather, m)?)?;
    m.add_function(wrap_pyfunction!(index_select, m)?)?;
    m.add_function(wrap_pyfunction!(scatter_add, m)?)?;
    m.add_function(wrap_pyfunction!(gnn_scatter_add, m)?)?;
    m.add_function(wrap_pyfunction!(cumsum, m)?)?;
    m.add_function(wrap_pyfunction!(argmax, m)?)?;
    m.add_function(wrap_pyfunction!(argmin, m)?)?;
    m.add_function(wrap_pyfunction!(sort, m)?)?;
    m.add_function(wrap_pyfunction!(argsort, m)?)?;
    m.add_function(wrap_pyfunction!(bmm, m)?)?;
    m.add_function(wrap_pyfunction!(split, m)?)?;
    m.add_function(wrap_pyfunction!(chunk, m)?)?;
    m.add_function(wrap_pyfunction!(squeeze, m)?)?;
    m.add_function(wrap_pyfunction!(unsqueeze, m)?)?;
    m.add_function(wrap_pyfunction!(prod, m)?)?;
    m.add_function(wrap_pyfunction!(nonzero, m)?)?;
    m.add_function(wrap_pyfunction!(unique, m)?)?;
    m.add_function(wrap_pyfunction!(tril, m)?)?;
    m.add_function(wrap_pyfunction!(triu, m)?)?;
    m.add_function(wrap_pyfunction!(grid_sample, m)?)?;
    m.add_function(wrap_pyfunction!(grid_sample_bwd, m)?)?;
    m.add_function(wrap_pyfunction!(conv_transpose2d, m)?)?;
    m.add_function(wrap_pyfunction!(conv_transpose2d_bwd, m)?)?;
    m.add_function(wrap_pyfunction!(conv3d, m)?)?;
    m.add_function(wrap_pyfunction!(conv3d_bwd, m)?)?;
    m.add_function(wrap_pyfunction!(flip, m)?)?;
    m.add_function(wrap_pyfunction!(roll, m)?)?;
    m.add_function(wrap_pyfunction!(pad, m)?)?;
    m.add_function(wrap_pyfunction!(nvfp4_gemm, m)?)?;
    m.add_function(wrap_pyfunction!(gla, m)?)?;
    m.add_function(wrap_pyfunction!(gated_deltanet, m)?)?;
    m.add_function(wrap_pyfunction!(kimi_delta_attention, m)?)?;
    m.add_function(wrap_pyfunction!(complex_kda, m)?)?;
    m.add_function(wrap_pyfunction!(solar_delta_attention, m)?)?;
    m.add_function(wrap_pyfunction!(muir_attention, m)?)?;
    m.add_function(wrap_pyfunction!(mamba2_ssd, m)?)?;
    m.add_function(wrap_pyfunction!(mla_attention, m)?)?;
    m.add_function(wrap_pyfunction!(hippo_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(mamba1_s6, m)?)?;
    m.add_function(wrap_pyfunction!(mamba3_forward, m)?)?;
    m.add_function(wrap_pyfunction!(s4_forward, m)?)?;
    m.add_function(wrap_pyfunction!(lmu_forward, m)?)?;
    m.add_function(wrap_pyfunction!(flex_attention, m)?)?;
    m.add_function(wrap_pyfunction!(gated_delta_product, m)?)?;
    m.add_function(wrap_pyfunction!(moe_topk_router, m)?)?;
    m.add_function(wrap_pyfunction!(moe_swiglu_ffn, m)?)?;
    m.add_function(wrap_pyfunction!(nsa_attention, m)?)?;
    m.add_function(wrap_pyfunction!(dilated_sparse_attention, m)?)?;
    m.add_function(wrap_pyfunction!(block_sparse_attention, m)?)?;
    m.add_function(wrap_pyfunction!(hca_attention, m)?)?;
    m.add_function(wrap_pyfunction!(csa_attention, m)?)?;
    m.add_function(wrap_pyfunction!(gdla_attention, m)?)?;
    m.add_function(wrap_pyfunction!(latent_moe_ffn, m)?)?;
    m.add_function(wrap_pyfunction!(moe_load_balance_loss, m)?)?;
    m.add_function(wrap_pyfunction!(moe_update_router_bias, m)?)?;
    m.add_function(wrap_pyfunction!(mhc_sinkhorn_residual, m)?)?;
    m.add_function(wrap_pyfunction!(adaln_zero, m)?)?;
    m.add_function(wrap_pyfunction!(mrope_3d, m)?)?;
    m.add_function(wrap_pyfunction!(natten_2d, m)?)?;
    m.add_function(wrap_pyfunction!(stft_log_mel, m)?)?;
    m.add_function(wrap_pyfunction!(rvq_quantize, m)?)?;
    m.add_function(wrap_pyfunction!(fsq_quantize, m)?)?;
    m.add_function(wrap_pyfunction!(knn_3d, m)?)?;
    m.add_function(wrap_pyfunction!(roi_align_2d, m)?)?;
    m.add_function(wrap_pyfunction!(nms_2d, m)?)?;
    m.add_function(wrap_pyfunction!(sam_memory_attention, m)?)?;
    m.add_function(wrap_pyfunction!(sam_two_way_attention, m)?)?;
    m.add_function(wrap_pyfunction!(dino_koleo_loss, m)?)?;
    m.add_function(wrap_pyfunction!(dino_sinkhorn_knopp, m)?)?;
    m.add_function(wrap_pyfunction!(causal_conv3d, m)?)?;
    m.add_function(wrap_pyfunction!(patchify_3d, m)?)?;
    m.add_function(wrap_pyfunction!(unpatchify_3d, m)?)?;
    m.add_function(wrap_pyfunction!(video_sta_3d, m)?)?;
    m.add_function(wrap_pyfunction!(conformer_conv_module, m)?)?;
    m.add_function(wrap_pyfunction!(ctc_loss_gpu, m)?)?;
    m.add_function(wrap_pyfunction!(fps_3d, m)?)?;
    m.add_function(wrap_pyfunction!(ball_query_3d, m)?)?;
    m.add_function(wrap_pyfunction!(gnn_segment_softmax, m)?)?;
    m.add_function(wrap_pyfunction!(fno2d_spectral_conv, m)?)?;
    m.add_function(wrap_pyfunction!(adaln_zero_bwd, m)?)?;
    m.add_function(wrap_pyfunction!(mrope_3d_bwd, m)?)?;
    m.add_function(wrap_pyfunction!(roi_align_2d_bwd, m)?)?;
    m.add_function(wrap_pyfunction!(causal_conv3d_bwd, m)?)?;
    m.add_function(wrap_pyfunction!(patchify_3d_bwd, m)?)?;
    m.add_function(wrap_pyfunction!(conformer_conv_module_bwd, m)?)?;
    m.add_function(wrap_pyfunction!(ctc_loss_bwd, m)?)?;
    m.add_function(wrap_pyfunction!(gnn_segment_softmax_bwd, m)?)?;
    m.add_function(wrap_pyfunction!(fno2d_spectral_conv_bwd, m)?)?;
    m.add_function(wrap_pyfunction!(gla_bwd, m)?)?;
    m.add_function(wrap_pyfunction!(gated_deltanet_bwd, m)?)?;
    m.add_function(wrap_pyfunction!(mamba2_ssd_bwd, m)?)?;
    m.add_function(wrap_pyfunction!(natten_2d_bwd, m)?)?;
    m.add_function(wrap_pyfunction!(video_sta_3d_bwd, m)?)?;
    m.add_function(wrap_pyfunction!(flex_attention_bwd, m)?)?;
    m.add_function(wrap_pyfunction!(moe_swiglu_ffn_bwd, m)?)?;
    m.add_function(wrap_pyfunction!(mhc_sinkhorn_residual_bwd, m)?)?;
    m.add_function(wrap_pyfunction!(dino_koleo_loss_bwd, m)?)?;
    m.add_function(wrap_pyfunction!(tilert_rmsnorm_gemv_bf16, m)?)?;
    m.add_function(wrap_pyfunction!(tilert_rmsnorm_gemv_nvfp4, m)?)?;
    m.add_function(wrap_pyfunction!(tilert_rmsnorm_swiglu_nvfp4, m)?)?;
    #[pyfunction]
    fn set_num_threads(num_threads: usize) {
        synop_compute::set_num_threads(num_threads);
    }
    #[pyfunction]
    fn get_num_threads() -> usize {
        synop_compute::get_num_threads()
    }
    m.add_function(wrap_pyfunction!(set_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(get_num_threads, m)?)?;

    foundation::register_dtype_module(py, m)?;
    foundation::register_opschema_module(py, m)?;
    hal::register_hal_module(py, m)?;
    compute::register_compute_module(py, m)?;
    fft::register_fft_module(py, m)?;
    sparse::register_sparse_module(py, m)?;
    dist::register_dist_module(py, m)?;
    graph::register_graph_module(py, m)?;
    tensor::register_tensor_module(py, m)?;
    io::register_io_module(py, m)?;
    autograd::register_autograd_module(py, m)?;
    nn::register_nn_module(py, m)?;
    vision::register_vision_module(py, m)?;
    audio::register_audio_module(py, m)?;
    three_d::register_three_d_module(py, m)?;
    inspect::register_inspect_module(py, m)?;
    let inspect_mod = m.getattr("inspect")?.downcast_into::<PyModule>()?;
    diagnostics::register_diagnostics_into(py, &inspect_mod)?;
    model::register_model_module(py, m)?;
    serve::register_serve_module(py, m)?;
    framework::register_framework_module(py, m)?;
    rl::register_rl_module(py, m)?;
    rl::register_supervised_module(py, m)?;
    rl::register_alignment_module(py, m)?;
    rl::register_distill_module(py, m)?;
    translate::register_translate_module(py, m)?;
    Ok(())
}
