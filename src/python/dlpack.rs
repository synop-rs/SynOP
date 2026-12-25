//! Zero-copy DLPack v0.8 export (`__dlpack__`) and import (`from_dlpack`) for PyTorch/NumPy/JAX interop.

use core::any::Any;
use core::ffi::{c_char, c_void, CStr};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use synop_compute::DenseTensor;
use synop_dtype::ScalarDType;
use synop_hal::{DeviceBuffer, DeviceHandle, DeviceId, DeviceKind};

use super::{ctx_for_tensor, device_ctx, PyTensor};

const K_DL_CPU: i32 = 1;
const K_DL_CUDA: i32 = 2;
const K_DL_VULKAN: i32 = 7;
const K_DL_METAL: i32 = 8;
const K_DL_ROCM: i32 = 10;

const K_DL_INT: u8 = 0;
const K_DL_UINT: u8 = 1;
const K_DL_FLOAT: u8 = 2;
const K_DL_BFLOAT: u8 = 4;
const K_DL_COMPLEX: u8 = 5;
const K_DL_BOOL: u8 = 6;

const DLTENSOR_NAME: &CStr = c"dltensor";
const USED_DLTENSOR_NAME: &CStr = c"used_dltensor";

#[repr(C)]
#[derive(Clone, Copy)]
struct DLDevice {
    device_type: i32,
    device_id: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DLDataType {
    code: u8,
    bits: u8,
    lanes: u16,
}

#[repr(C)]
struct DLTensor {
    data: *mut c_void,
    device: DLDevice,
    ndim: i32,
    dtype: DLDataType,
    shape: *mut i64,
    strides: *mut i64,
    byte_offset: u64,
}

#[repr(C)]
struct DLManagedTensor {
    dl_tensor: DLTensor,
    manager_ctx: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

fn device_handle_to_dl(h: DeviceHandle) -> PyResult<DLDevice> {
    let device_type = match h.kind {
        DeviceKind::CPU => K_DL_CPU,
        DeviceKind::CUDA => K_DL_CUDA,
        DeviceKind::ROCM => K_DL_ROCM,
        DeviceKind::METAL => K_DL_METAL,
        DeviceKind::VULKAN => K_DL_VULKAN,
        other => {
            return Err(PyValueError::new_err(format!(
                "DLPack export unsupported for device kind {other:?}"
            )));
        }
    };
    Ok(DLDevice {
        device_type,
        device_id: h.id.0 as i32,
    })
}

fn dl_to_device_handle(d: DLDevice) -> PyResult<DeviceHandle> {
    let kind = match d.device_type {
        K_DL_CPU => DeviceKind::CPU,
        K_DL_CUDA => DeviceKind::CUDA,
        K_DL_ROCM => DeviceKind::ROCM,
        K_DL_METAL => DeviceKind::METAL,
        K_DL_VULKAN => DeviceKind::VULKAN,
        other => {
            return Err(PyValueError::new_err(format!(
                "DLPack import unsupported device_type={other}"
            )));
        }
    };
    Ok(DeviceHandle::new(kind, DeviceId(d.device_id.max(0) as u32)))
}

fn dtype_to_dl(dt: ScalarDType) -> PyResult<DLDataType> {
    let (code, bits) = match dt {
        ScalarDType::I8 | ScalarDType::QInt8 => (K_DL_INT, 8),
        ScalarDType::I16 => (K_DL_INT, 16),
        ScalarDType::I32 | ScalarDType::QInt32 => (K_DL_INT, 32),
        ScalarDType::I64 => (K_DL_INT, 64),
        ScalarDType::U8 | ScalarDType::QUInt8 => (K_DL_UINT, 8),
        ScalarDType::U16 => (K_DL_UINT, 16),
        ScalarDType::U32 => (K_DL_UINT, 32),
        ScalarDType::U64 => (K_DL_UINT, 64),
        ScalarDType::F16 => (K_DL_FLOAT, 16),
        ScalarDType::F32 => (K_DL_FLOAT, 32),
        ScalarDType::F64 => (K_DL_FLOAT, 64),
        ScalarDType::BF16 => (K_DL_BFLOAT, 16),
        ScalarDType::C64 => (K_DL_COMPLEX, 64),
        ScalarDType::C128 => (K_DL_COMPLEX, 128),
        ScalarDType::Bool => (K_DL_BOOL, 8),
        other => {
            return Err(PyValueError::new_err(format!(
                "DLPack export unsupported dtype {other:?}"
            )));
        }
    };
    Ok(DLDataType {
        code,
        bits,
        lanes: 1,
    })
}

fn dl_to_dtype(dt: DLDataType) -> PyResult<ScalarDType> {
    if dt.lanes != 1 {
        return Err(PyValueError::new_err(format!(
            "DLPack import requires lanes=1, got {}",
            dt.lanes
        )));
    }
    match (dt.code, dt.bits) {
        (K_DL_INT, 8) => Ok(ScalarDType::I8),
        (K_DL_INT, 16) => Ok(ScalarDType::I16),
        (K_DL_INT, 32) => Ok(ScalarDType::I32),
        (K_DL_INT, 64) => Ok(ScalarDType::I64),
        (K_DL_UINT, 8) => Ok(ScalarDType::U8),
        (K_DL_UINT, 16) => Ok(ScalarDType::U16),
        (K_DL_UINT, 32) => Ok(ScalarDType::U32),
        (K_DL_UINT, 64) => Ok(ScalarDType::U64),
        (K_DL_FLOAT, 16) => Ok(ScalarDType::F16),
        (K_DL_FLOAT, 32) => Ok(ScalarDType::F32),
        (K_DL_FLOAT, 64) => Ok(ScalarDType::F64),
        (K_DL_BFLOAT, 16) => Ok(ScalarDType::BF16),
        (K_DL_COMPLEX, 64) => Ok(ScalarDType::C64),
        (K_DL_COMPLEX, 128) => Ok(ScalarDType::C128),
        (K_DL_BOOL, 8) => Ok(ScalarDType::Bool),
        (c, b) => Err(PyValueError::new_err(format!(
            "DLPack import unsupported dtype (code={c}, bits={b})"
        ))),
    }
}

struct DlPackExportCtx {
    _tensor: DenseTensor,
    _shape: Vec<i64>,
    _strides: Vec<i64>,
}

unsafe extern "C" fn synop_dlpack_deleter(managed: *mut DLManagedTensor) {
    if managed.is_null() {
        return;
    }
    let ctx_ptr = (*managed).manager_ctx as *mut DlPackExportCtx;
    if !ctx_ptr.is_null() {
        drop(Box::from_raw(ctx_ptr));
    }
    drop(Box::from_raw(managed));
}

unsafe extern "C" fn synop_capsule_destructor(capsule: *mut ffi::PyObject) {
    // Per DLPack protocol: if consumer did NOT rename capsule to "used_dltensor", free it here.
    if ffi::PyCapsule_IsValid(capsule, DLTENSOR_NAME.as_ptr() as *const c_char) != 0 {
        let ptr = ffi::PyCapsule_GetPointer(capsule, DLTENSOR_NAME.as_ptr() as *const c_char)
            as *mut DLManagedTensor;
        if !ptr.is_null() {
            if let Some(del) = (*ptr).deleter {
                del(ptr);
            }
        }
    }
}

pub(super) fn dlpack_device_tuple(t: &DenseTensor) -> PyResult<(i32, i32)> {
    let dl = device_handle_to_dl(t.buffer().device())?;
    Ok((dl.device_type, dl.device_id))
}

pub(super) fn export_dlpack(py: Python<'_>, t: &DenseTensor) -> PyResult<PyObject> {
    let ctx = ctx_for_tensor(t)?;
    // Materialize non-contiguous / offset views so every DLPack consumer (PyTorch/NumPy/JAX)
    // sees exact zero-offset row-major payloads without stride/offset mismatches.
    let owned = t
        .contiguous(&ctx)
        .map_err(|e| PyRuntimeError::new_err(format!("__dlpack__ contiguous: {e:?}")))?;
    let t = &owned;
    ctx.synchronize()
        .map_err(|e| PyRuntimeError::new_err(format!("__dlpack__ sync: {e:?}")))?;
    let dl_dev = device_handle_to_dl(t.buffer().device())?;
    let dl_dt = dtype_to_dl(t.dtype())?;

    let rank = t.rank();
    let shape: Vec<i64> = t.dims()[..rank].iter().map(|&d| d as i64).collect();
    let mut strides = vec![1i64; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1].max(1);
    }

    let data_ptr = t.buffer().raw_ptr() as *mut c_void;
    let mut export_ctx = Box::new(DlPackExportCtx {
        _tensor: owned,
        _shape: shape,
        _strides: strides,
    });
    let shape_ptr = export_ctx._shape.as_mut_ptr();
    let strides_ptr = export_ctx._strides.as_mut_ptr();
    let ctx_raw = Box::into_raw(export_ctx) as *mut c_void;

    let managed = Box::into_raw(Box::new(DLManagedTensor {
        dl_tensor: DLTensor {
            data: data_ptr,
            device: dl_dev,
            ndim: rank as i32,
            dtype: dl_dt,
            shape: shape_ptr,
            strides: strides_ptr,
            byte_offset: 0,
        },
        manager_ctx: ctx_raw,
        deleter: Some(synop_dlpack_deleter),
    }));

    let cap = unsafe {
        ffi::PyCapsule_New(
            managed as *mut c_void,
            DLTENSOR_NAME.as_ptr() as *const c_char,
            Some(synop_capsule_destructor),
        )
    };
    if cap.is_null() {
        unsafe { synop_dlpack_deleter(managed) };
        return Err(PyRuntimeError::new_err("PyCapsule_New failed"));
    }
    Ok(unsafe { PyObject::from_owned_ptr(py, cap) })
}

struct ExternalDlPackBuffer {
    managed: *mut DLManagedTensor,
    device: DeviceHandle,
    ptr: usize,
    byte_len: usize,
}

// SAFETY: DLManagedTensor GPU/CPU memory ownership is transferred exclusively to this buffer
// and released via the producer's deleter on Drop.
unsafe impl Send for ExternalDlPackBuffer {}
unsafe impl Sync for ExternalDlPackBuffer {}

impl DeviceBuffer for ExternalDlPackBuffer {
    fn device(&self) -> DeviceHandle {
        self.device
    }
    fn byte_len(&self) -> usize {
        self.byte_len
    }
    fn align(&self) -> usize {
        256
    }
    fn raw_ptr(&self) -> usize {
        self.ptr
    }
    fn as_host_slice(&self) -> Option<&[u8]> {
        if self.device.kind == DeviceKind::CPU && self.ptr != 0 {
            Some(unsafe { core::slice::from_raw_parts(self.ptr as *const u8, self.byte_len) })
        } else {
            None
        }
    }
    fn as_host_slice_mut(&mut self) -> Option<&mut [u8]> {
        if self.device.kind == DeviceKind::CPU && self.ptr != 0 {
            Some(unsafe { core::slice::from_raw_parts_mut(self.ptr as *mut u8, self.byte_len) })
        } else {
            None
        }
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for ExternalDlPackBuffer {
    fn drop(&mut self) {
        if !self.managed.is_null() {
            unsafe {
                if let Some(del) = (*self.managed).deleter {
                    del(self.managed);
                }
            }
            self.managed = core::ptr::null_mut();
        }
    }
}

#[pyfunction]
pub(super) fn from_dlpack(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
    let cap_obj: PyObject = if obj.hasattr("__dlpack__")? {
        obj.call_method0("__dlpack__")?.unbind()
    } else {
        obj.clone().unbind()
    };
    let cap_ptr = cap_obj.as_ptr();
    if unsafe { ffi::PyCapsule_IsValid(cap_ptr, DLTENSOR_NAME.as_ptr() as *const c_char) } == 0 {
        return Err(PyValueError::new_err(
            "from_dlpack expects a valid unconsumed 'dltensor' PyCapsule or an object implementing __dlpack__",
        ));
    }
    let managed = unsafe {
        ffi::PyCapsule_GetPointer(cap_ptr, DLTENSOR_NAME.as_ptr() as *const c_char)
            as *mut DLManagedTensor
    };
    if managed.is_null() {
        return Err(PyValueError::new_err("DLPack capsule contains null pointer"));
    }

    let dl = unsafe { &(*managed).dl_tensor };
    let dev_handle = dl_to_device_handle(dl.device)?;
    let dtype = dl_to_dtype(dl.dtype)?;
    let ndim = dl.ndim.max(0) as usize;
    let dims: Vec<i64> = if ndim == 0 {
        vec![1]
    } else {
        unsafe { core::slice::from_raw_parts(dl.shape, ndim) }.to_vec()
    };

    // Validate row-major contiguous layout if strides are explicitly provided
    if !dl.strides.is_null() && ndim > 0 {
        let strides = unsafe { core::slice::from_raw_parts(dl.strides, ndim) };
        let mut expected = 1i64;
        for i in (0..ndim).rev() {
            if dims[i] > 1 && strides[i] != expected {
                return Err(PyValueError::new_err(format!(
                    "from_dlpack currently requires C-contiguous tensor (dim {i}: stride={} != expected={expected}); call .contiguous() first",
                    strides[i]
                )));
            }
            expected *= dims[i].max(1);
        }
    }

    let numel: usize = dims.iter().map(|&d| d.max(0) as usize).product();
    let byte_len = numel * dtype.byte_size();
    let data_ptr = (dl.data as usize).saturating_add(dl.byte_offset as usize);

    // Take ownership: rename capsule to "used_dltensor" per DLPack protocol
    let rc = unsafe { ffi::PyCapsule_SetName(cap_ptr, USED_DLTENSOR_NAME.as_ptr() as *const c_char) };
    if rc != 0 {
        return Err(PyRuntimeError::new_err("PyCapsule_SetName failed"));
    }

    let ext_buf = Box::new(ExternalDlPackBuffer {
        managed,
        device: dev_handle,
        ptr: data_ptr,
        byte_len,
    });
    let _ = py;
    let ctx = device_ctx(dev_handle)?;
    let tensor = DenseTensor::from_external_buffer(&ctx, ext_buf, &dims, dtype)
        .map_err(|e| PyRuntimeError::new_err(format!("from_dlpack: {e:?}")))?;
    Ok(PyTensor { inner: tensor })
}
