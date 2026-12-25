//! Optional Vendor / External SDPA Plugin SPI (`SdpaBackendPlugin` + `SdpaPluginRegistry`).
//!
//! Enables plugging in vendor-optimized attention engines (NVIDIA cuDNN 9 SDPA, Hopper/Blackwell
//! FlashAttention-3/4, AMD Composable Kernel, Apple MPSGraph) at runtime without hardcoding
//! external `.so` dependencies into SynOP's core crates. Any unaccepted `(device, dtype, shape)`
//! falls back cleanly with zero overhead to SynOP's built-in FA2/FA3 kernels.

use std::sync::{Arc, OnceLock, RwLock};

use synop_dtype::ScalarDType;
use synop_hal::DeviceKind;

use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

/// Descriptor passed to registered [`SdpaBackendPlugin`]s for capability matching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SdpaDispatchQuery {
    pub device_kind: DeviceKind,
    pub dtype: ScalarDType,
    pub batch: usize,
    pub heads_q: usize,
    pub heads_kv: usize,
    pub seq_q: usize,
    pub valid_kv_len: usize,
    pub kv_stride: usize,
    pub head_dim: usize,
    pub is_causal: bool,
}

/// Pluggable external SDPA backend trait (`Send + Sync + 'static`).
pub trait SdpaBackendPlugin: Send + Sync + 'static {
    fn name(&self) -> &'static str;

    /// Returns `true` if this plugin can execute `query` natively.
    fn supports(&self, query: &SdpaDispatchQuery) -> bool;

    /// Executes SDPA forward, returning `(output, lse)`.
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        ctx: &ComputeContext,
        q: &DenseTensor,
        k_cache: &DenseTensor,
        v_cache: &DenseTensor,
        valid_kv_len: usize,
        is_causal: bool,
        scale: f32,
    ) -> ComputeResult<(DenseTensor, DenseTensor)>;
}

/// Global thread-safe registry of optional external SDPA plugins (checked in LIFO priority order).
pub struct SdpaPluginRegistry {
    plugins: RwLock<Vec<Arc<dyn SdpaBackendPlugin>>>,
}

impl SdpaPluginRegistry {
    pub fn global() -> &'static Self {
        static REG: OnceLock<SdpaPluginRegistry> = OnceLock::new();
        REG.get_or_init(|| Self {
            plugins: RwLock::new(Vec::new()),
        })
    }

    pub fn register(&self, plugin: Arc<dyn SdpaBackendPlugin>) {
        if let Ok(mut g) = self.plugins.write() {
            g.retain(|p| p.name() != plugin.name());
            g.push(plugin);
        }
    }

    pub fn unregister(&self, name: &str) -> bool {
        if let Ok(mut g) = self.plugins.write() {
            let before = g.len();
            g.retain(|p| p.name() != name);
            return g.len() < before;
        }
        false
    }

    pub fn list_names(&self) -> Vec<&'static str> {
        self.plugins
            .read()
            .map(|g| g.iter().map(|p| p.name()).collect())
            .unwrap_or_default()
    }

    /// Fast-path check: returns `Ok(None)` immediately (single uncontended read) when no plugin
    /// is registered or none accepts `query`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_forward(
        &self,
        ctx: &ComputeContext,
        query: &SdpaDispatchQuery,
        q: &DenseTensor,
        k_cache: &DenseTensor,
        v_cache: &DenseTensor,
        valid_kv_len: usize,
        is_causal: bool,
        scale: f32,
    ) -> ComputeResult<Option<(DenseTensor, DenseTensor)>> {
        let matched = {
            let Ok(guard) = self.plugins.read() else {
                return Ok(None);
            };
            if guard.is_empty() {
                return Ok(None);
            }
            guard.iter().rev().find(|p| p.supports(query)).cloned()
        };
        match matched {
            Some(plugin) => Ok(Some(plugin.forward(
                ctx,
                q,
                k_cache,
                v_cache,
                valid_kv_len,
                is_causal,
                scale,
            )?)),
            None => Ok(None),
        }
    }
}

/// Clean-room dynamic runtime probe for vendor cuDNN shared libraries via `synop-hal` PAL
/// (`libcudnn.so.9` / `libcudnn.so` on Linux, `cudnn64_9.dll` / `cudnn64_8.dll` on Windows).
///
/// Uses `synop_hal::DriverProbeSpec` + `cudnnGetVersion` only (zero compile-time linking, zero raw OS FFI)
/// so external [`SdpaBackendPlugin`] implementations or diagnostics can detect cuDNN availability at runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudnnRuntimeInfo {
    pub library_name: &'static str,
    pub version: usize,
}

const CUDNN_PROBE_SPEC: synop_hal::DriverProbeSpec = synop_hal::DriverProbeSpec {
    driver_name: "cudnn",
    linux_candidates: &["libcudnn.so.9", "libcudnn_graph.so.9", "libcudnn.so"],
    windows_candidates: &["cudnn64_9.dll", "cudnn_graph64_9.dll", "cudnn64_8.dll"],
    macos_candidates: &[],
    required_symbols: &[c"cudnnGetVersion"],
    abi_probe_fn: None,
    min_abi_version: 1,
    policy: synop_hal::LibrarySearchPolicy::SystemOnly,
};

pub fn probe_cudnn_runtime() -> Option<CudnnRuntimeInfo> {
    for &label in CUDNN_PROBE_SPEC.candidates_for_current_os() {
        let Ok(lib) = synop_hal::DynamicLib::open(label, CUDNN_PROBE_SPEC.policy) else {
            continue;
        };
        let Some(sym) = lib.try_get_symbol(c"cudnnGetVersion") else {
            continue;
        };
        // SAFETY: `cudnnGetVersion` has C signature `size_t cudnnGetVersion(void)` and `lib` stays alive across the call.
        let get_ver: unsafe extern "C" fn() -> usize = unsafe { sym.transmute_fn() };
        let ver = unsafe { get_ver() };
        if ver > 0 {
            return Some(CudnnRuntimeInfo {
                library_name: label,
                version: ver,
            });
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct MockFa4Plugin {
        hits: Arc<AtomicUsize>,
    }

    impl SdpaBackendPlugin for MockFa4Plugin {
        fn name(&self) -> &'static str {
            "mock-fa4-test"
        }
        fn supports(&self, q: &SdpaDispatchQuery) -> bool {
            q.head_dim == 128 && q.dtype == ScalarDType::F32
        }
        fn forward(
            &self,
            ctx: &ComputeContext,
            q: &DenseTensor,
            _k: &DenseTensor,
            _v: &DenseTensor,
            _valid_kv_len: usize,
            _is_causal: bool,
            _scale: f32,
        ) -> ComputeResult<(DenseTensor, DenseTensor)> {
            self.hits.fetch_add(1, Ordering::SeqCst);
            let qd = q.dims();
            let o = DenseTensor::zeros(ctx, &[qd[0] as i64, qd[1] as i64, qd[2] as i64, qd[3] as i64], q.dtype())?;
            let lse = DenseTensor::zeros(ctx, &[qd[0] as i64, qd[1] as i64, qd[2] as i64], ScalarDType::F32)?;
            Ok((o, lse))
        }
    }

    #[test]
    fn sdpa_plugin_intercepts_matching_and_falls_back_otherwise() {
        let ctx = ComputeContext::cpu(1).unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let reg = SdpaPluginRegistry::global();
        reg.register(Arc::new(MockFa4Plugin { hits: Arc::clone(&hits) }));

        let q128 = DenseTensor::zeros(&ctx, &[1, 1, 4, 128], ScalarDType::F32).unwrap();
        let k128 = DenseTensor::zeros(&ctx, &[1, 1, 4, 128], ScalarDType::F32).unwrap();
        let v128 = DenseTensor::zeros(&ctx, &[1, 1, 4, 128], ScalarDType::F32).unwrap();
        let _ = crate::ops::sdpa_cached(&ctx, &q128, &k128, &v128, 4, true).unwrap();
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        // Non-matching head_dim=64 must cleanly fall back to built-in SDPA
        let q64 = DenseTensor::zeros(&ctx, &[1, 1, 4, 64], ScalarDType::F32).unwrap();
        let k64 = DenseTensor::zeros(&ctx, &[1, 1, 4, 64], ScalarDType::F32).unwrap();
        let v64 = DenseTensor::zeros(&ctx, &[1, 1, 4, 64], ScalarDType::F32).unwrap();
        let _ = crate::ops::sdpa_cached(&ctx, &q64, &k64, &v64, 4, true).unwrap();
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        assert!(reg.unregister("mock-fa4-test"));
    }

    #[test]
    fn cudnn_runtime_probe_is_safe() {
        let info = probe_cudnn_runtime();
        if let Some(ci) = info {
            assert!(ci.version >= 8000);
        }
    }
}
