//! Pluggable `synop-graph` Backend Compiler SPI & [`GraphBackendRegistry`].
//! Decouples `synop-graph` IR execution & graph capture from hardcoded `DeviceKind::CUDA` branches,
//! enabling external developers to plug in Metal CommandBuffer, ROCm HIP Graph, Vulkan CommandBuffer,
//! or custom OOT accelerator graph compilers via `GraphBackendRegistry::global().register(...)`.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

use synop_compute::{ComputeError, ComputeResult, DomainDispatchMode};
use synop_hal::DeviceKind;

/// Pluggable device-level graph execution & capture SPI for `synop-graph`.
pub trait GraphBackendCompiler: Send + Sync + 'static {
    fn device_kind(&self) -> DeviceKind;
    fn name(&self) -> &'static str;
    fn supports_graph_capture(&self) -> bool {
        false
    }
    fn dispatch_mode(&self) -> DomainDispatchMode {
        DomainDispatchMode::HostBridged
    }
}

pub struct CpuGraphBackend;

impl GraphBackendCompiler for CpuGraphBackend {
    fn device_kind(&self) -> DeviceKind {
        DeviceKind::CPU
    }
    fn name(&self) -> &'static str {
        "synop-graph-cpu-runtime"
    }
    fn supports_graph_capture(&self) -> bool {
        false
    }
    fn dispatch_mode(&self) -> DomainDispatchMode {
        DomainDispatchMode::NativeCpu
    }
}

pub struct CudaGraphBackend;

impl GraphBackendCompiler for CudaGraphBackend {
    fn device_kind(&self) -> DeviceKind {
        DeviceKind::CUDA
    }
    fn name(&self) -> &'static str {
        "synop-graph-cuda-capture"
    }
    fn supports_graph_capture(&self) -> bool {
        true
    }
    fn dispatch_mode(&self) -> DomainDispatchMode {
        DomainDispatchMode::NativeCuda
    }
}

/// Process-global pluggable registry of [`GraphBackendCompiler`] implementations.
pub struct GraphBackendRegistry {
    backends: RwLock<HashMap<DeviceKind, Arc<dyn GraphBackendCompiler>>>,
}

impl GraphBackendRegistry {
    pub fn global() -> &'static Self {
        static REG: OnceLock<GraphBackendRegistry> = OnceLock::new();
        REG.get_or_init(|| {
            let mut m: HashMap<DeviceKind, Arc<dyn GraphBackendCompiler>> = HashMap::new();
            m.insert(DeviceKind::CPU, Arc::new(CpuGraphBackend));
            m.insert(DeviceKind::CUDA, Arc::new(CudaGraphBackend));
            Self {
                backends: RwLock::new(m),
            }
        })
    }

    pub fn register(&self, backend: Arc<dyn GraphBackendCompiler>) -> ComputeResult<()> {
        let kind = backend.device_kind();
        let mut g = self
            .backends
            .write()
            .map_err(|_| ComputeError::InvalidArgument("GraphBackendRegistry poisoned"))?;
        g.insert(kind, backend);
        Ok(())
    }

    pub fn unregister(&self, kind: DeviceKind) -> Option<Arc<dyn GraphBackendCompiler>> {
        self.backends.write().ok()?.remove(&kind)
    }

    pub fn get(&self, kind: DeviceKind) -> ComputeResult<Arc<dyn GraphBackendCompiler>> {
        let g = self
            .backends
            .read()
            .map_err(|_| ComputeError::InvalidArgument("GraphBackendRegistry poisoned"))?;
        g.get(&kind)
            .cloned()
            .ok_or(ComputeError::InvalidArgument(
                "no GraphBackendCompiler registered for DeviceKind",
            ))
    }
}

#[inline]
pub fn resolve_graph_dispatch_mode(kind: DeviceKind) -> ComputeResult<DomainDispatchMode> {
    Ok(GraphBackendRegistry::global().get(kind)?.dispatch_mode())
}
