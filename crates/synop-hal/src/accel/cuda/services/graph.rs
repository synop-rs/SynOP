//! CUDA Graph stream capture and zero-overhead replay (`CudaGraphService`, `CudaGraphExec`).

use core::ffi::c_int;
use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::accel::cuda::driver::{
    CudaDevice, CudaDriverApiVTable, CudaPrimaryContext, CudaStream,
};
use crate::core::{DeviceHandle, ExecutionStream, HalError, HalResult, HardwareDevice};
use crate::pal::ForkEpochStamp;

const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;

// ============================================================================
// CudaGraphService & CudaGraphExec (Stream Capture & Zero-Overhead Replay)
// ============================================================================

/// Executable instantiated CUDA Graph handle (`RAII`, `Send + Sync`).
pub struct CudaGraphExec {
    device: DeviceHandle,
    raw_graph: usize,
    raw_exec: usize,
    replay_count: AtomicU64,
    fork_epoch: ForkEpochStamp,
    primary_ctx: Arc<CudaPrimaryContext>,
    vtable: Arc<CudaDriverApiVTable>,
}

// SAFETY: CUgraphExec is thread-safe to launch on any CUDA stream in the same context.
unsafe impl Send for CudaGraphExec {}
unsafe impl Sync for CudaGraphExec {}

impl CudaGraphExec {
    pub fn replay_count(&self) -> u64 {
        self.replay_count.load(Ordering::Relaxed)
    }

    pub fn launch_on(&self, stream: &dyn ExecutionStream) -> HalResult<()> {
        self.primary_ctx
            .bind_current()
            .map_err(|e| e.into_hal(self.device))?;
        let cu_stream = stream
            .downcast_ref::<CudaStream>()
            .ok_or(HalError::InvalidArgument {
                op: "CudaGraphExec::launch_on",
                reason: "stream is not a CudaStream",
            })?;
        // SAFETY: `self.raw_exec` is an instantiated CUgraphExec and `cu_stream` is live.
        let rc = unsafe { (self.vtable.cu_graph_launch)(self.raw_exec, cu_stream.raw_stream()) };
        self.vtable
            .check_rc(rc, "cuGraphLaunch")
            .map_err(|e| e.into_hal(self.device))?;
        self.replay_count.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if self.fork_epoch.verify_current().is_err() {
            return;
        }
        if self.primary_ctx.bind_current().is_ok() {
            if self.raw_exec != 0 {
                // SAFETY: destroying owned CUgraphExec.
                let _ = unsafe { (self.vtable.cu_graph_exec_destroy)(self.raw_exec) };
            }
            if self.raw_graph != 0 {
                // SAFETY: destroying owned template CUgraph.
                let _ = unsafe { (self.vtable.cu_graph_destroy)(self.raw_graph) };
            }
        }
    }
}

/// CUDA Graph stream capture service (`058`).
pub struct CudaGraphService {
    device: DeviceHandle,
    fork_epoch: ForkEpochStamp,
    primary_ctx: Arc<CudaPrimaryContext>,
    vtable: Arc<CudaDriverApiVTable>,
}

impl CudaGraphService {
    pub fn new(dev: &CudaDevice) -> Arc<Self> {
        Arc::new(Self {
            device: dev.handle(),
            fork_epoch: dev.fork_epoch(),
            primary_ctx: dev.primary_ctx(),
            vtable: dev.driver_vtable(),
        })
    }

    /// Begins thread-local CUDA stream capture on `stream`. Must be paired with [`Self::end_capture`].
    pub fn begin_capture(&self, stream: &dyn ExecutionStream) -> HalResult<()> {
        self.primary_ctx
            .bind_current()
            .map_err(|e| e.into_hal(self.device))?;
        let cu_stream = stream
            .downcast_ref::<CudaStream>()
            .ok_or(HalError::InvalidArgument {
                op: "CudaGraphService::begin_capture",
                reason: "stream is not a CudaStream",
            })?;
        // SAFETY: begins thread-local stream capture on a live CUDA stream.
        let b_rc = unsafe {
            (self.vtable.cu_stream_begin_capture_v2)(
                cu_stream.raw_stream(),
                CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
        };
        self.vtable
            .check_rc(b_rc, "cuStreamBeginCapture_v2")
            .map_err(|e| e.into_hal(self.device))
    }

    /// Ends CUDA stream capture on `stream` and instantiates an executable [`CudaGraphExec`].
    pub fn end_capture(&self, stream: &dyn ExecutionStream) -> HalResult<CudaGraphExec> {
        self.primary_ctx
            .bind_current()
            .map_err(|e| e.into_hal(self.device))?;
        let cu_stream = stream
            .downcast_ref::<CudaStream>()
            .ok_or(HalError::InvalidArgument {
                op: "CudaGraphService::end_capture",
                reason: "stream is not a CudaStream",
            })?;
        let mut raw_graph: usize = 0;
        // SAFETY: ends stream capture initiated by `begin_capture`.
        let e_rc = unsafe { (self.vtable.cu_stream_end_capture)(cu_stream.raw_stream(), &mut raw_graph) };
        self.vtable
            .check_rc(e_rc, "cuStreamEndCapture")
            .map_err(|e| e.into_hal(self.device))?;

        let mut raw_exec: usize = 0;
        // SAFETY: instantiating captured CUgraph into CUgraphExec.
        let i_rc = unsafe { (self.vtable.cu_graph_instantiate_with_flags)(&mut raw_exec, raw_graph, 0) };
        if i_rc != 0 {
            let _ = unsafe { (self.vtable.cu_graph_destroy)(raw_graph) };
            return Err(self
                .vtable
                .check_rc(i_rc, "cuGraphInstantiateWithFlags")
                .unwrap_err()
                .into_hal(self.device));
        }
        Ok(CudaGraphExec {
            device: self.device,
            raw_graph,
            raw_exec,
            replay_count: AtomicU64::new(0),
            fork_epoch: self.fork_epoch,
            primary_ctx: Arc::clone(&self.primary_ctx),
            vtable: Arc::clone(&self.vtable),
        })
    }

    /// Captures all CUDA launches/copies enqueued by `f` on `stream` into an executable [`CudaGraphExec`].
    pub fn capture<F>(&self, stream: &dyn ExecutionStream, f: F) -> HalResult<CudaGraphExec>
    where
        F: FnOnce() -> HalResult<()>,
    {
        self.begin_capture(stream)?;
        let body_res = f();
        let end_res = self.end_capture(stream);
        body_res?;
        end_res
    }
}

impl crate::core::CapturedGraphExec for CudaGraphExec {
    fn replay_count(&self) -> u64 {
        CudaGraphExec::replay_count(self)
    }

    fn launch_on(&self, stream: &dyn ExecutionStream) -> HalResult<()> {
        CudaGraphExec::launch_on(self, stream)
    }
}

impl crate::core::GraphCaptureService for CudaGraphService {
    fn capture_stream(
        &self,
        stream: &dyn ExecutionStream,
        record_fn: &mut dyn FnMut() -> HalResult<()>,
    ) -> HalResult<Box<dyn crate::core::CapturedGraphExec>> {
        let exec = self.capture(stream, record_fn)?;
        Ok(Box::new(exec))
    }
}
