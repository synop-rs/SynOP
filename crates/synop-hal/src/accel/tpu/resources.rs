//! RAII PJRT client, HBM buffer, compiled StableHLO executable, stream, and event wrappers.

use core::any::Any;
use core::ffi::c_void;
use core::ptr;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::core::{
    CompiledKernel, DeviceBuffer, DeviceHandle, DeviceId, DeviceKind, ExecutionStream, StreamKey,
    StreamPriority,
};

use super::pjrt_ffi::{
    PjrtApiVTable, PjrtBufferDeleteArgs, PjrtBufferDestroyArgs, PjrtClientDestroyArgs,
    PjrtEventDestroyArgs, PjrtLoadedExecutableDestroyArgs,
};

pub(super) struct PjrtClientOwner {
    pub(super) raw_client: *mut c_void,
    pub(super) vtable: Arc<PjrtApiVTable>,
}

// SAFETY: `PJRT_Client` is documented thread-safe in OpenXLA PJRT C API.
unsafe impl Send for PjrtClientOwner {}
unsafe impl Sync for PjrtClientOwner {}

impl Drop for PjrtClientOwner {
    fn drop(&mut self) {
        if !self.raw_client.is_null() {
            if let Some(destroy_fn) = self.vtable.raw().pjrt_client_destroy {
                let mut args = PjrtClientDestroyArgs {
                    struct_size: core::mem::size_of::<PjrtClientDestroyArgs>(),
                    extension_start: ptr::null_mut(),
                    client: self.raw_client,
                };
                let err = unsafe { destroy_fn(&mut args) };
                let _ = self.vtable.check_err(
                    DeviceHandle::new(DeviceKind::TPU, DeviceId(0)),
                    err,
                    "PJRT_Client_Destroy",
                );
            }
        }
    }
}

/// TPU / PJRT HBM device buffer wrapping a live `PJRT_Buffer*`.
pub struct TpuBuffer {
    pub(super) device: DeviceHandle,
    pub(super) raw_buf: Mutex<usize>,
    pub(super) byte_len: usize,
    pub(super) align: usize,
    pub(super) client: Arc<PjrtClientOwner>,
}

// SAFETY: `raw_buf` is synchronized via `Mutex`.
unsafe impl Send for TpuBuffer {}
unsafe impl Sync for TpuBuffer {}

impl TpuBuffer {
    pub(super) fn current_raw(&self) -> *mut c_void {
        (*self.raw_buf.lock().expect("tpu buf poisoned")) as *mut c_void
    }

    pub(super) fn replace_raw(&self, new_buf: *mut c_void) {
        let mut g = self.raw_buf.lock().expect("tpu buf poisoned");
        let old = *g as *mut c_void;
        *g = new_buf as usize;
        drop(g);
        self.destroy_raw(old);
    }

    fn destroy_raw(&self, buf: *mut c_void) {
        if buf.is_null() {
            return;
        }
        let raw = self.client.vtable.raw();
        if let Some(del_fn) = raw.pjrt_buffer_delete {
            let mut dargs = PjrtBufferDeleteArgs {
                struct_size: core::mem::size_of::<PjrtBufferDeleteArgs>(),
                extension_start: ptr::null_mut(),
                buffer: buf,
            };
            let err = unsafe { del_fn(&mut dargs) };
            let _ = self
                .client
                .vtable
                .check_err(self.device, err, "PJRT_Buffer_Delete");
        }
        if let Some(destroy_fn) = raw.pjrt_buffer_destroy {
            let mut dargs = PjrtBufferDestroyArgs {
                struct_size: core::mem::size_of::<PjrtBufferDestroyArgs>(),
                extension_start: ptr::null_mut(),
                buffer: buf,
            };
            let err = unsafe { destroy_fn(&mut dargs) };
            let _ = self
                .client
                .vtable
                .check_err(self.device, err, "PJRT_Buffer_Destroy");
        }
    }
}

impl DeviceBuffer for TpuBuffer {
    fn device(&self) -> DeviceHandle {
        self.device
    }
    fn byte_len(&self) -> usize {
        self.byte_len
    }
    fn align(&self) -> usize {
        self.align
    }
    fn raw_ptr(&self) -> usize {
        self.current_raw() as usize
    }
    fn as_host_slice(&self) -> Option<&[u8]> {
        None
    }
    fn as_host_slice_mut(&mut self) -> Option<&mut [u8]> {
        None
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for TpuBuffer {
    fn drop(&mut self) {
        let old = {
            let mut g = self.raw_buf.lock().expect("tpu buf poisoned");
            let v = *g as *mut c_void;
            *g = 0;
            v
        };
        self.destroy_raw(old);
    }
}

/// Compiled StableHLO / XLA HLO executable (`PJRT_LoadedExecutable*`).
pub struct TpuCompiledExecutable {
    pub(super) device: DeviceHandle,
    pub(super) name: Arc<str>,
    pub(super) raw_exec: *mut c_void,
    pub(super) client: Arc<PjrtClientOwner>,
}

// SAFETY: `PJRT_LoadedExecutable` is thread-safe for concurrent execution.
unsafe impl Send for TpuCompiledExecutable {}
unsafe impl Sync for TpuCompiledExecutable {}

impl CompiledKernel for TpuCompiledExecutable {
    fn name(&self) -> &str {
        &self.name
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for TpuCompiledExecutable {
    fn drop(&mut self) {
        if !self.raw_exec.is_null() {
            if let Some(destroy_fn) = self.client.vtable.raw().pjrt_loaded_executable_destroy {
                let mut args = PjrtLoadedExecutableDestroyArgs {
                    struct_size: core::mem::size_of::<PjrtLoadedExecutableDestroyArgs>(),
                    extension_start: ptr::null_mut(),
                    executable: self.raw_exec,
                };
                let err = unsafe { destroy_fn(&mut args) };
                let _ = self.client.vtable.check_err(
                    self.device,
                    err,
                    "PJRT_LoadedExecutable_Destroy",
                );
            }
        }
    }
}

/// TPU / PJRT asynchronous execution stream tracking the most recent pending `PJRT_Event*`.
pub struct TpuStream {
    pub(super) key: StreamKey,
    pub(super) priority: StreamPriority,
    pub(super) pending_event: Mutex<usize>,
    pub(super) client: Arc<PjrtClientOwner>,
}

// SAFETY: `pending_event` is mutex-protected.
unsafe impl Send for TpuStream {}
unsafe impl Sync for TpuStream {}

impl TpuStream {
    pub(super) fn set_pending_event(&self, ev: *mut c_void) {
        let mut g = self.pending_event.lock().expect("tpu stream poisoned");
        let prev = *g as *mut c_void;
        *g = ev as usize;
        drop(g);
        if !prev.is_null() {
            let _ = self
                .client
                .vtable
                .await_and_destroy_event(self.key.device, prev);
        }
    }

    pub(super) fn take_pending_event(&self) -> *mut c_void {
        let mut g = self.pending_event.lock().expect("tpu stream poisoned");
        let prev = *g as *mut c_void;
        *g = 0;
        prev
    }
}

impl ExecutionStream for TpuStream {
    fn key(&self) -> StreamKey {
        self.key
    }
    fn device(&self) -> DeviceHandle {
        self.key.device
    }
    fn priority(&self) -> StreamPriority {
        self.priority
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for TpuStream {
    fn drop(&mut self) {
        let ev = self.take_pending_event();
        if !ev.is_null() {
            let _ = self
                .client
                .vtable
                .await_and_destroy_event(self.key.device, ev);
        }
    }
}

pub(super) struct TpuEventSlot {
    pub(super) pjrt_event: Mutex<usize>,
    pub(super) recorded_at: Instant,
    pub(super) device: DeviceHandle,
    pub(super) client: Arc<PjrtClientOwner>,
}

impl Drop for TpuEventSlot {
    fn drop(&mut self) {
        let ev = {
            let mut g = self.pjrt_event.lock().expect("tpu event poisoned");
            let v = *g as *mut c_void;
            *g = 0;
            v
        };
        if !ev.is_null() {
            if let Some(destroy_fn) = self.client.vtable.raw().pjrt_event_destroy {
                let mut dargs = PjrtEventDestroyArgs {
                    struct_size: core::mem::size_of::<PjrtEventDestroyArgs>(),
                    extension_start: ptr::null_mut(),
                    event: ev,
                };
                let err = unsafe { destroy_fn(&mut dargs) };
                let _ = self
                    .client
                    .vtable
                    .check_err(self.device, err, "PJRT_Event_Destroy");
            }
        }
    }
}
