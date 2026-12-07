//! Pluggable `synop-graph` Backend Compiler SPI & [`GraphBackendRegistry`].
//! Decouples `synop-graph` IR execution & graph capture from hardcoded `DeviceKind::CUDA` branches,
//! enabling external developers to plug in Metal CommandBuffer, ROCm HIP Graph, Vulkan CommandBuffer,
//! or custom OOT accelerator graph compilers via `GraphBackendRegistry::global().register(...)`.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

use synop_compute::{BackendRegistry, ComputeError, ComputeResult, DomainDispatchMode, DomainRoute};
use synop_hal::DeviceKind;

/// Pluggable device-level graph execution & capture SPI for `synop-graph`.
pub trait GraphBackendCompiler: Send + Sync + 'static {
    fn device_kind(&self) -> DeviceKind;
    fn name(&self) -> &'static str;
    fn supports_graph_capture(&self) -> bool {
        false
    }
    /// Vendor-neutral Layer 1 [`DomainRoute`] for this graph backend.
    fn domain_route(&self) -> DomainRoute {
        DomainRoute::HostBridged
    }
    /// Legacy compatibility projection to [`DomainDispatchMode`].
    fn dispatch_mode(&self) -> DomainDispatchMode {
        match self.domain_route() {
            DomainRoute::NativeHost => DomainDispatchMode::NativeCpu,
            DomainRoute::NativeDevice => DomainDispatchMode::NativeCuda,
            DomainRoute::HostBridged => DomainDispatchMode::HostBridged,
        }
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
    fn domain_route(&self) -> DomainRoute {
        DomainRoute::NativeHost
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
    fn domain_route(&self) -> DomainRoute {
        DomainRoute::NativeDevice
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

/// Resolves the vendor-neutral Layer 1 [`DomainRoute`] for `kind`.
/// If no dedicated [`GraphBackendCompiler`] is registered for an OOT device, falls back cleanly
/// to [`DomainRoute::HostBridged`] whenever Layer 1 [`BackendRegistry`] recognizes `kind`!
#[inline]
pub fn resolve_graph_domain_route(kind: DeviceKind) -> ComputeResult<DomainRoute> {
    if let Ok(b) = GraphBackendRegistry::global().get(kind) {
        return Ok(b.domain_route());
    }
    // Check Layer 1 BackendRegistry so any registered OOT accelerator automatically gets
    // seamless graph-level HostBridged execution without needing a separate graph plugin.
    if BackendRegistry::global().get(kind).is_ok() {
        return Ok(DomainRoute::HostBridged);
    }
    Err(ComputeError::InvalidArgument(
        "no GraphBackendCompiler or ComputeBackend registered for DeviceKind",
    ))
}

#[inline]
pub fn resolve_graph_dispatch_mode(kind: DeviceKind) -> ComputeResult<DomainDispatchMode> {
    match resolve_graph_domain_route(kind)? {
        DomainRoute::NativeHost => Ok(DomainDispatchMode::NativeCpu),
        DomainRoute::NativeDevice => Ok(DomainDispatchMode::NativeCuda),
        DomainRoute::HostBridged => Ok(DomainDispatchMode::HostBridged),
    }
}
