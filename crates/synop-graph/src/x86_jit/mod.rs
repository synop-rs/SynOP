//! Phase J2: Zero-Crate Pure-Rust `x86_64` AVX2+FMA Native Machine-Code JIT Compiler.
//!
//! Compiles any [`FusedRegionIr`] directly into position-independent `x86_64` AVX2+FMA machine
//! code adhering to [`synop_hal::CpuJitEntryFn`] (System V AMD64 ABI), loads it into strict W^X
//! executable pages via `CpuDevice::compile_kernel(KernelSpec::FMT_CPU_JIT_WX)`, and caches
//! compiled kernels by [`FusedRegionIr::structural_fingerprint`] across layers.
//!
//! - Zero external crates (no LLVM, no Cranelift, no `libm` calls).
//! - Inline 8-wide AVX2+FMA vectorized transcendentals (`exp`, `sigmoid`, `silu`, `tanh`,
//!   `gelu`, `softcap`, `act_bwd`) with `< 1e-6` accuracy and exact scalar tail loops.
//! - Supports `Elementwise1D`, `Elementwise2D` (last-dim broadcast), and `RowRmsNormFused`
//!   (multi-output pre-ops + horizontal-sum `rstd` barrier + post-ops).
//! - Graceful portable fallback on non-`x86_64` or CPUs lacking AVX2+FMA.

mod asm;
mod emitter;

pub use emitter::emit_x86_64_avx2_kernel;

use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_hal::{
    CompiledKernel, CpuCompiledKernel, CpuIsaLevel, DeviceBuffer, DeviceKind, ExecutionContext,
    IsaCapabilityProbe, KernelArgs, KernelSpec, LaunchGrid,
};

use crate::fusion::{FusedRegionIr, FusedRegionKind};

use asm::FAST_VREG_COUNT;

/// Summary metadata for a compiled native CPU JIT kernel.
#[derive(Clone, Debug)]
pub struct CompiledJitKernelInfo {
    pub fingerprint: u64,
    pub code_bytes: usize,
    pub mapped_bytes: usize,
    pub num_vregs: u16,
    pub spill_slots: usize,
    pub used_native_avx2: bool,
}

/// Process-global cache mapping `FusedRegionIr::structural_fingerprint()` -> compiled `CpuCompiledKernel`.
/// Identical fused patterns across transformer layers compile once and share the same W^X page.
pub struct CpuJitKernelCache {
    entries: RwLock<HashMap<u64, Arc<Box<dyn CompiledKernel>>>>,
}

impl CpuJitKernelCache {
    pub fn global() -> &'static Self {
        static CACHE: OnceLock<CpuJitKernelCache> = OnceLock::new();
        CACHE.get_or_init(|| Self {
            entries: RwLock::new(HashMap::new()),
        })
    }

    pub fn len(&self) -> usize {
        self.entries.read().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&self) {
        self.entries.write().unwrap_or_else(|e| e.into_inner()).clear();
    }

    /// Returns whether the host CPU supports native `x86_64` AVX2+FMA W^X JIT execution.
    pub fn host_supports_native_jit() -> bool {
        #[cfg(all(target_arch = "x86_64", any(target_os = "linux", target_os = "macos")))]
        {
            let probe = IsaCapabilityProbe::probe();
            matches!(
                probe.active_isa,
                CpuIsaLevel::Avx2Fma | CpuIsaLevel::Avx512F
            )
        }
        #[cfg(not(all(target_arch = "x86_64", any(target_os = "linux", target_os = "macos"))))]
        {
            false
        }
    }

    /// Compiles (or fetches from cache) a [`FusedRegionIr`] onto `ctx`'s `CpuDevice` via
    /// `KernelSpec::FMT_CPU_JIT_WX`.
    pub fn get_or_compile(
        &self,
        ctx: &ComputeContext,
        region: &FusedRegionIr,
    ) -> ComputeResult<(Arc<Box<dyn CompiledKernel>>, CompiledJitKernelInfo)> {
        if ctx.device_kind() != DeviceKind::CPU {
            return Err(ComputeError::InvalidArgument(
                "CpuJitKernelCache requires a CPU ComputeContext",
            ));
        }
        let fp = region.structural_fingerprint();
        if let Some(hit) = self
            .entries
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&fp)
            .cloned()
        {
            let (code_bytes, mapped_bytes) = hit
                .downcast_ref::<CpuCompiledKernel>()
                .map(|k| (k.code_len(), k.mapped_len()))
                .unwrap_or((0, 0));
            let spill_slots = (region.num_vregs as usize).saturating_sub(FAST_VREG_COUNT);
            return Ok((
                hit,
                CompiledJitKernelInfo {
                    fingerprint: fp,
                    code_bytes,
                    mapped_bytes,
                    num_vregs: region.num_vregs,
                    spill_slots,
                    used_native_avx2: true,
                },
            ));
        }

        let code = emit_x86_64_avx2_kernel(region)?;
        let name = format!("synop_jit_x86_{fp:016x}");
        let max_args = (region.external_inputs.len() + region.num_outputs).min(255) as u8;
        let spec = KernelSpec::new(
            &name,
            &name,
            DeviceKind::CPU,
            KernelSpec::FMT_CPU_JIT_WX,
            &code,
        )
        .with_max_args(max_args);

        let compiled = ctx.device().compile_kernel(&spec)?;
        let (code_bytes, mapped_bytes) = compiled
            .downcast_ref::<CpuCompiledKernel>()
            .map(|k| (k.code_len(), k.mapped_len()))
            .unwrap_or((code.len(), 0));
        let arc = Arc::new(compiled);
        self.entries
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(fp, Arc::clone(&arc));

        let spill_slots = (region.num_vregs as usize).saturating_sub(FAST_VREG_COUNT);
        Ok((
            arc,
            CompiledJitKernelInfo {
                fingerprint: fp,
                code_bytes,
                mapped_bytes,
                num_vregs: region.num_vregs,
                spill_slots,
                used_native_avx2: true,
            },
        ))
    }

    /// Executes `region` on `ctx` using the compiled native x86_64 AVX2+FMA W^X kernel when
    /// supported, or falls back transparently to [`FusedRegionIr::eval_cpu_tensors`].
    pub fn execute_region(
        &self,
        ctx: &ComputeContext,
        region: &FusedRegionIr,
        inputs: &[&DenseTensor],
        outputs: &[&DenseTensor],
        allow_parallel: bool,
    ) -> ComputeResult<bool> {
        if !Self::host_supports_native_jit() || ctx.device_kind() != DeviceKind::CPU {
            region.eval_cpu_tensors(inputs, outputs)?;
            return Ok(false);
        }
        let (kernel, _) = self.get_or_compile(ctx, region)?;

        // Pack `[inputs..., outputs...]` DeviceBuffer references for `CpuDevice::launch`.
        let total_bufs = inputs.len() + outputs.len();
        let mut bufs: Vec<&dyn DeviceBuffer> = Vec::with_capacity(total_bufs);
        for t in inputs {
            bufs.push(t.buffer());
        }
        for t in outputs {
            bufs.push(t.buffer());
        }

        let (total_work, grain) = match region.kind {
            FusedRegionKind::Elementwise1D { total_elems } => (total_elems, 4096usize),
            FusedRegionKind::Elementwise2D { rows, cols }
            | FusedRegionKind::RowRmsNormFused { rows, cols } => {
                let target_rows_per_chunk = (4096usize / cols.max(1)).max(1);
                (rows, target_rows_per_chunk)
            }
        };
        if total_work == 0 {
            return Ok(true);
        }

        let grid_x = if allow_parallel && total_work >= grain.saturating_mul(2) {
            total_work.div_ceil(grain).max(1) as u32
        } else {
            1u32
        };
        let block_x = grain.min(u32::MAX as usize) as u32;
        let grid = LaunchGrid::new_1d(grid_x, block_x);
        let args = KernelArgs::new(grid, &bufs, &[]).with_total_elems(total_work);
        let exec_ctx = ExecutionContext::default();
        ctx.device()
            .launch(ctx.stream().as_ref(), kernel.as_ref().as_ref(), &args, &exec_ctx)?;
        Ok(true)
    }
}
