//! Module `052`: Dyn-compatible `HardwareDevice`, `DeviceBuffer`, `ExecutionStream`, `CompiledKernel` & Zero-Alloc Launch/Copy ABI.

use core::any::Any;
use std::sync::Arc;

use crate::core::types::{
    AllocHint, DeviceAddr, DeviceBacking, DeviceCapabilitiesTable, DeviceHandle, DeviceKind,
    EventFlags, ExecutionContext, HalError, HalEventToken, HalResult, L2AccessPolicyWindow,
    L2CacheCapabilities, PartitionId, StreamGenId, StreamId, StreamKey, StreamLeaseKind,
    StreamPriority,
};

pub type DeviceBufRef<'a> = &'a dyn DeviceBuffer;
pub type DeviceBufMut<'a> = &'a mut dyn DeviceBuffer;

/// 4-byte bitset summarizing supported optional HAL device extensions.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct DeviceExtensionSet(pub u32);

impl DeviceExtensionSet {
    pub const EMPTY: Self = Self(0);
    pub const VMM: u32 = 1 << 0;
    pub const GRAPH_CAPTURE: u32 = 1 << 1;
    pub const UMA: u32 = 1 << 2;
    pub const BLAS: u32 = 1 << 3;
    pub const FFT: u32 = 1 << 4;
    pub const SDPA: u32 = 1 << 5;
    pub const SPARSE_GRAPH: u32 = 1 << 6;
    pub const SCAN_SORT: u32 = 1 << 7;
    pub const DOMAIN_KERNELS: u32 = 1 << 8;
    pub const MEM_ORDER: u32 = 1 << 9;

    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    pub const fn bits(self) -> u32 {
        self.0
    }

    pub const fn contains(self, flag: u32) -> bool {
        (self.0 & flag) == flag
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn from_caps(caps: &DeviceCapabilitiesTable) -> Self {
        let mut bits = 0u32;
        if caps.supports_vmm_expandable {
            bits |= Self::VMM;
        }
        if caps.supports_graph_capture {
            bits |= Self::GRAPH_CAPTURE;
        }
        if caps.supports_uma_zero_copy {
            bits |= Self::UMA;
        }
        if caps.supports_stream_mem_ops {
            bits |= Self::MEM_ORDER;
        }
        Self(bits)
    }
}

/// 1-byte DMA memory copy direction classification.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryCopyKind {
    HostToHost = 0,
    HostToDevice = 1,
    DeviceToHost = 2,
    DeviceToDevice = 3,
    PeerToPeer = 4,
}

impl MemoryCopyKind {
    pub const fn involves_host(self) -> bool {
        matches!(
            self,
            Self::HostToHost | Self::HostToDevice | Self::DeviceToHost
        )
    }

    pub const fn is_cross_device(self) -> bool {
        matches!(self, Self::PeerToPeer)
    }
}

/// Dyn-compatible hardware memory buffer (`Any + Send + Sync + 'static`).
pub trait DeviceBuffer: Any + Send + Sync + 'static {
    fn device(&self) -> DeviceHandle;
    fn byte_len(&self) -> usize;
    fn align(&self) -> usize;
    fn raw_ptr(&self) -> usize;
    fn as_host_slice(&self) -> Option<&[u8]>;
    fn as_host_slice_mut(&mut self) -> Option<&mut [u8]>;
    fn as_any(&self) -> &dyn Any;
}

impl dyn DeviceBuffer {
    pub fn downcast_ref<T: DeviceBuffer>(&self) -> Option<&T> {
        self.as_any().downcast_ref::<T>()
    }

    pub fn is_empty(&self) -> bool {
        self.byte_len() == 0
    }

    pub fn is_host_accessible(&self) -> bool {
        self.as_host_slice().is_some()
    }

    /// Returns a structurally non-null [`DeviceBacking`] (`Empty` or `Allocated { addr, len }`).
    /// Rejects corrupted non-empty buffers whose raw pointer is `0` with `HalError::NullPointer`.
    pub fn backing(&self) -> HalResult<DeviceBacking> {
        DeviceBacking::from_raw(self.raw_ptr() as u64, self.byte_len(), "DeviceBuffer::backing")
    }

    /// Requires a non-zero [`DeviceAddr`] for non-empty buffer kernel dispatch.
    pub fn require_device_addr(&self, op: &'static str) -> HalResult<DeviceAddr> {
        self.backing()?.require_allocated(op).map(|(addr, _)| addr)
    }
}

/// Zero-copy, bounds-checked byte-offset view into an existing [`DeviceBuffer`].
///
/// Replaces ad-hoc per-kernel pointer-offset structs across `synop-compute` / `synop-graph`
/// with a single device-agnostic HAL primitive (analogous to PyTorch ATen `storage_offset`).
/// The caller must ensure the backing [`DeviceBuffer`] outlives this view.
#[derive(Debug, Clone, Copy)]
pub struct SubBufferView {
    device: DeviceHandle,
    ptr: usize,
    len: usize,
    align: usize,
}

impl SubBufferView {
    /// Creates a bounds-checked sub-view at `byte_offset..byte_offset + byte_len` inside `base`.
    pub fn from_buffer(
        base: &dyn DeviceBuffer,
        byte_offset: usize,
        byte_len: usize,
    ) -> HalResult<Self> {
        let end = byte_offset.checked_add(byte_len).ok_or(HalError::InvalidArgument {
            op: "SubBufferView::from_buffer",
            reason: "byte_offset + byte_len overflow",
        })?;
        if end > base.byte_len() {
            return Err(HalError::InvalidArgument {
                op: "SubBufferView::from_buffer",
                reason: "sub-view exceeds backing DeviceBuffer length",
            });
        }
        Ok(Self {
            device: base.device(),
            ptr: base.raw_ptr().wrapping_add(byte_offset),
            len: byte_len,
            align: base.align(),
        })
    }
}

impl DeviceBuffer for SubBufferView {
    fn device(&self) -> DeviceHandle {
        self.device
    }
    fn byte_len(&self) -> usize {
        self.len
    }
    fn align(&self) -> usize {
        self.align
    }
    fn raw_ptr(&self) -> usize {
        self.ptr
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

/// Zero-allocation DMA copy endpoint (`Copy`).
#[derive(Clone, Copy)]
pub enum CopyEndpoint<'a> {
    DeviceBuf {
        buf: &'a dyn DeviceBuffer,
        offset_bytes: usize,
    },
    DeviceRawPtr {
        device: DeviceHandle,
        ptr: usize,
    },
    HostReadPtr {
        ptr: *const u8,
        len: usize,
        is_pinned: bool,
    },
    HostWritePtr {
        ptr: *mut u8,
        len: usize,
        is_pinned: bool,
    },
}

impl<'a> CopyEndpoint<'a> {
    pub const fn device_buf(buf: &'a dyn DeviceBuffer, offset_bytes: usize) -> Self {
        Self::DeviceBuf { buf, offset_bytes }
    }

    /// # Safety
    /// Caller guarantees `addr` is a valid device address on `device` for the transfer length.
    pub const unsafe fn device_addr(device: DeviceHandle, addr: DeviceAddr) -> Self {
        Self::DeviceRawPtr {
            device,
            ptr: addr.get() as usize,
        }
    }

    /// # Safety
    /// Caller guarantees `ptr` is a valid device address on `device` for the transfer length.
    pub const unsafe fn device_raw(device: DeviceHandle, ptr: usize) -> Self {
        Self::DeviceRawPtr { device, ptr }
    }

    pub const fn host_slice(slice: &'a [u8], is_pinned: bool) -> Self {
        Self::HostReadPtr {
            ptr: slice.as_ptr(),
            len: slice.len(),
            is_pinned,
        }
    }

    pub fn host_slice_mut(slice: &'a mut [u8], is_pinned: bool) -> Self {
        Self::HostWritePtr {
            ptr: slice.as_mut_ptr(),
            len: slice.len(),
            is_pinned,
        }
    }

    pub fn device_handle(&self) -> Option<DeviceHandle> {
        match *self {
            Self::DeviceBuf { buf, .. } => Some(buf.device()),
            Self::DeviceRawPtr { device, .. } => Some(device),
            Self::HostReadPtr { .. } | Self::HostWritePtr { .. } => None,
        }
    }

    pub const fn is_host(&self) -> bool {
        matches!(self, Self::HostReadPtr { .. } | Self::HostWritePtr { .. })
    }

    pub const fn is_pinned_host(&self) -> bool {
        match *self {
            Self::HostReadPtr { is_pinned, .. } | Self::HostWritePtr { is_pinned, .. } => is_pinned,
            _ => false,
        }
    }

    pub fn validate_bounds(&self, bytes: usize) -> HalResult<()> {
        match *self {
            Self::DeviceBuf { buf, offset_bytes } => {
                let end = offset_bytes.checked_add(bytes).ok_or(HalError::InvalidArgument {
                    op: "copy_async",
                    reason: "offset + bytes overflow",
                })?;
                if end > buf.byte_len() {
                    return Err(HalError::InvalidArgument {
                        op: "copy_async",
                        reason: "copy exceeds device buffer length",
                    });
                }
                Ok(())
            }
            Self::HostReadPtr { len, .. } | Self::HostWritePtr { len, .. } => {
                if bytes > len {
                    return Err(HalError::InvalidArgument {
                        op: "copy_async",
                        reason: "copy exceeds host slice length",
                    });
                }
                Ok(())
            }
            Self::DeviceRawPtr { .. } => Ok(()),
        }
    }

    pub fn classify_copy(src: &Self, dst: &Self) -> MemoryCopyKind {
        match (src.device_handle(), dst.device_handle()) {
            (None, None) => MemoryCopyKind::HostToHost,
            (None, Some(_)) => MemoryCopyKind::HostToDevice,
            (Some(_), None) => MemoryCopyKind::DeviceToHost,
            (Some(a), Some(b)) => {
                if a == b {
                    MemoryCopyKind::DeviceToDevice
                } else {
                    MemoryCopyKind::PeerToPeer
                }
            }
        }
    }
}

/// Exact 36-byte C99 ABI launch grid descriptor (`align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LaunchGrid {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared_mem_bytes: u32,
    pub cluster_dims: [u16; 3],
    pub flags: u16,
}

impl LaunchGrid {
    pub const FLAG_COOPERATIVE: u16 = 1 << 0;
    pub const FLAG_USE_NON_TMA_FALLBACK: u16 = 1 << 1;

    pub const fn new_1d(grid_x: u32, block_x: u32) -> Self {
        Self {
            grid: [grid_x, 1, 1],
            block: [block_x, 1, 1],
            shared_mem_bytes: 0,
            cluster_dims: [1, 1, 1],
            flags: 0,
        }
    }

    pub const fn new_3d(grid: [u32; 3], block: [u32; 3], shared_mem_bytes: u32) -> Self {
        Self {
            grid,
            block,
            shared_mem_bytes,
            cluster_dims: [1, 1, 1],
            flags: 0,
        }
    }

    pub const fn with_cluster(mut self, dims: [u16; 3]) -> Self {
        self.cluster_dims = dims;
        self
    }

    pub const fn has_cluster(&self) -> bool {
        self.cluster_dims[0] > 1 || self.cluster_dims[1] > 1 || self.cluster_dims[2] > 1
    }

    pub const fn total_threads(&self) -> Option<u64> {
        let Some(g01) = (self.grid[0] as u64).checked_mul(self.grid[1] as u64) else {
            return None;
        };
        let Some(g) = g01.checked_mul(self.grid[2] as u64) else {
            return None;
        };
        let Some(b01) = (self.block[0] as u64).checked_mul(self.block[1] as u64) else {
            return None;
        };
        let Some(b) = b01.checked_mul(self.block[2] as u64) else {
            return None;
        };
        g.checked_mul(b)
    }

    pub const fn validate(&self) -> HalResult<()> {
        if self.grid[0] == 0
            || self.grid[1] == 0
            || self.grid[2] == 0
            || self.block[0] == 0
            || self.block[1] == 0
            || self.block[2] == 0
        {
            return Err(HalError::InvalidArgument {
                op: "LaunchGrid::validate",
                reason: "grid and block dimensions must be non-zero",
            });
        }
        Ok(())
    }
}

/// Zero-allocation kernel launch argument packet (`Copy`).
#[derive(Clone, Copy)]
pub struct KernelArgs<'a> {
    pub grid: LaunchGrid,
    pub buffers: &'a [&'a dyn DeviceBuffer],
    pub scalars_u64: &'a [u64],
    pub push_constants: &'a [u8],
    pub total_elems: usize,
}

impl<'a> KernelArgs<'a> {
    pub const fn new(
        grid: LaunchGrid,
        buffers: &'a [&'a dyn DeviceBuffer],
        scalars_u64: &'a [u64],
    ) -> Self {
        Self {
            grid,
            buffers,
            scalars_u64,
            push_constants: &[],
            total_elems: 0,
        }
    }

    pub const fn with_push_constants(mut self, pc: &'a [u8]) -> Self {
        self.push_constants = pc;
        self
    }

    pub const fn with_total_elems(mut self, elems: usize) -> Self {
        self.total_elems = elems;
        self
    }

    pub const fn total_arg_count(&self) -> usize {
        self.buffers.len() + self.scalars_u64.len()
    }
}

/// Zero-allocation kernel artifact specification (`Copy`).
#[derive(Debug, Clone, Copy)]
pub struct KernelSpec<'a> {
    pub name: &'a str,
    pub entry_point: &'a str,
    pub fallback_entry_point: Option<&'a str>,
    pub target_kind: DeviceKind,
    pub format_tag: u8,
    pub max_args: u8,
    pub required_arch_code: u32,
    pub binary: &'a [u8],
    pub push_const_bytes: u16,
    pub compile_flags: u32,
}

impl<'a> KernelSpec<'a> {
    pub const FMT_CPU_STATIC_FN: u8 = 0;
    pub const FMT_CPU_JIT_WX: u8 = 1;
    pub const FMT_CUDA_PTX: u8 = 2;
    pub const FMT_CUDA_CUBIN: u8 = 3;
    pub const FMT_ROCM_HSACO: u8 = 4;
    pub const FMT_METAL_LIB: u8 = 5;
    pub const FMT_METAL_MSL: u8 = 6;
    pub const FMT_VULKAN_SPIRV: u8 = 7;
    pub const FMT_TPU_STABLEHLO: u8 = 8;
    pub const FMT_NPU_SUBGRAPH: u8 = 9;
    pub const FMT_OOT_CUSTOM: u8 = 10;
    /// Runtime CUDA C source compiled on-device via `libnvrtc`.
    pub const FMT_CUDA_NVRTC_SRC: u8 = 11;
    /// Runtime AMD HIP C++ source compiled on-device via `libhiprtc`.
    pub const FMT_ROCM_HIPRTC_SRC: u8 = 12;
    /// Portable WebGPU Shading Language (WGSL) compute shader source.
    pub const FMT_WEBGPU_WGSL: u8 = 13;

    pub const fn new(
        name: &'a str,
        entry_point: &'a str,
        target_kind: DeviceKind,
        format_tag: u8,
        binary: &'a [u8],
    ) -> Self {
        Self {
            name,
            entry_point,
            fallback_entry_point: None,
            target_kind,
            format_tag,
            max_args: 16,
            required_arch_code: 0,
            binary,
            push_const_bytes: 0,
            compile_flags: 0,
        }
    }

    pub const fn with_fallback_entry(mut self, entry: &'a str) -> Self {
        self.fallback_entry_point = Some(entry);
        self
    }

    pub const fn with_max_args(mut self, n: u8) -> Self {
        self.max_args = n;
        self
    }

    pub const fn validate(&self) -> HalResult<()> {
        if self.name.is_empty() || self.entry_point.is_empty() || self.binary.is_empty() {
            return Err(HalError::InvalidArgument {
                op: "KernelSpec::validate",
                reason: "name, entry_point, and binary must be non-empty",
            });
        }
        Ok(())
    }
}

/// Dyn-compatible execution stream (`Any + Send + Sync + 'static`).
pub trait ExecutionStream: Any + Send + Sync + 'static {
    fn key(&self) -> StreamKey;
    fn device(&self) -> DeviceHandle;
    fn priority(&self) -> StreamPriority;
    fn as_any(&self) -> &dyn Any;
}

impl dyn ExecutionStream {
    pub fn stream_id(&self) -> StreamId {
        self.key().id
    }

    pub fn stream_gen(&self) -> StreamGenId {
        self.key().gen
    }

    pub fn downcast_ref<T: ExecutionStream>(&self) -> Option<&T> {
        self.as_any().downcast_ref::<T>()
    }
}

/// Dyn-compatible compiled kernel handle (`Any + Send + Sync + 'static`).
pub trait CompiledKernel: Any + Send + Sync + 'static {
    fn name(&self) -> &str;
    fn as_any(&self) -> &dyn Any;
}

impl dyn CompiledKernel {
    pub fn downcast_ref<T: CompiledKernel>(&self) -> Option<&T> {
        self.as_any().downcast_ref::<T>()
    }
}

/// Core dyn-compatible hardware device interface (`052` SSOT, 0 assoc types, 0 generic methods).
pub trait HardwareDevice: Send + Sync + 'static {
    fn handle(&self) -> DeviceHandle;
    fn capabilities(&self) -> &DeviceCapabilitiesTable;
    fn allocate(&self, bytes: usize, align: usize, hint: AllocHint) -> HalResult<Box<dyn DeviceBuffer>>;
    fn create_stream(
        &self,
        prio: StreamPriority,
        lease: StreamLeaseKind,
        part: Option<PartitionId>,
    ) -> HalResult<Arc<dyn ExecutionStream>>;
    fn record_event(
        &self,
        stream: &dyn ExecutionStream,
        flags: EventFlags,
    ) -> HalResult<HalEventToken>;
    fn query_event(&self, token: &HalEventToken) -> HalResult<bool>;
    fn wait_event(&self, stream: &dyn ExecutionStream, token: &HalEventToken) -> HalResult<()>;
    fn elapsed_ms(&self, start: &HalEventToken, end: &HalEventToken) -> HalResult<f32>;
    fn compile_kernel(&self, spec: &KernelSpec<'_>) -> HalResult<Box<dyn CompiledKernel>>;
    fn launch(
        &self,
        stream: &dyn ExecutionStream,
        kernel: &dyn CompiledKernel,
        args: &KernelArgs<'_>,
        ctx: &ExecutionContext,
    ) -> HalResult<()>;
    fn copy_async(
        &self,
        stream: &dyn ExecutionStream,
        src: CopyEndpoint<'_>,
        dst: CopyEndpoint<'_>,
        bytes: usize,
    ) -> HalResult<()>;
    fn synchronize(&self, stream: &dyn ExecutionStream) -> HalResult<()>;
    fn shutdown(&self) -> HalResult<()>;

    fn supported_extensions(&self) -> DeviceExtensionSet {
        DeviceExtensionSet::from_caps(self.capabilities())
    }

    /// Returns hardware L2 cache capacity and persisting-line pinning capabilities.
    fn l2_cache_capabilities(&self) -> L2CacheCapabilities {
        L2CacheCapabilities::unsupported_with_l2(self.capabilities().summary.l2_cache_bytes as usize)
    }

    /// Configures the device context's persisting L2 cache set-aside in bytes, returning the
    /// effective clamped byte size applied by the driver.
    fn set_persisting_l2_cache_size(&self, _bytes: usize) -> HalResult<usize> {
        Err(HalError::UnsupportedCapability {
            device: self.handle(),
            capability: "l2_cache_persistence",
        })
    }

    /// Resets all persisting L2 cache lines back to normal eviction policy.
    fn reset_persisting_l2_cache(&self) -> HalResult<()> {
        Err(HalError::UnsupportedCapability {
            device: self.handle(),
            capability: "l2_cache_persistence",
        })
    }

    /// Binds an L2 cache access policy window to subsequent work submitted on `stream`.
    fn set_stream_l2_access_window(
        &self,
        _stream: &dyn ExecutionStream,
        _window: &L2AccessPolicyWindow,
    ) -> HalResult<()> {
        Err(HalError::UnsupportedCapability {
            device: self.handle(),
            capability: "l2_cache_persistence",
        })
    }

    /// Clears any active L2 cache access policy window on `stream` (resets `num_bytes = 0`, `Normal`).
    fn clear_stream_l2_access_window(&self, stream: &dyn ExecutionStream) -> HalResult<()> {
        self.set_stream_l2_access_window(stream, &L2AccessPolicyWindow::disabled())
    }
}

/// RAII guard binding an [`L2AccessPolicyWindow`] to an [`ExecutionStream`] and automatically
/// clearing it (`num_bytes = 0`, `Normal`) on [`Drop`] or explicit [`Self::release`].
pub struct StreamL2PinGuard<'a> {
    device: &'a dyn HardwareDevice,
    stream: &'a dyn ExecutionStream,
    window: L2AccessPolicyWindow,
    active: bool,
}

impl<'a> StreamL2PinGuard<'a> {
    /// Pins `window` onto `stream` and returns an active RAII guard that resets the stream's
    /// L2 access policy window when dropped.
    pub fn pin(
        device: &'a dyn HardwareDevice,
        stream: &'a dyn ExecutionStream,
        window: L2AccessPolicyWindow,
    ) -> HalResult<Self> {
        device.set_stream_l2_access_window(stream, &window)?;
        Ok(Self {
            device,
            stream,
            window,
            active: true,
        })
    }

    /// Returns the [`L2AccessPolicyWindow`] pinned by this guard.
    pub const fn window(&self) -> L2AccessPolicyWindow {
        self.window
    }

    /// Returns `true` while the stream access window remains active (not yet released).
    pub const fn is_active(&self) -> bool {
        self.active
    }

    /// Explicitly clears the stream's L2 access policy window and propagates any backend error.
    ///
    /// Disarms [`Drop`] so `clear_stream_l2_access_window` is never called twice.
    pub fn release(mut self) -> HalResult<()> {
        if !self.active {
            return Ok(());
        }
        self.active = false;
        self.device.clear_stream_l2_access_window(self.stream)
    }
}

impl core::fmt::Debug for StreamL2PinGuard<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StreamL2PinGuard")
            .field("device", &self.device.handle())
            .field("stream", &self.stream.key())
            .field("window", &self.window)
            .field("active", &self.active)
            .finish()
    }
}

impl Drop for StreamL2PinGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let _ = self.device.clear_stream_l2_access_window(self.stream);
        }
    }
}

/// Hardware-agnostic GEMM epilogue fusion mode (`D = epilogue(alpha * op(A) @ op(B) + bias)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GemmEpilogue {
    Default,
    Relu,
    Bias,
    ReluBias,
    Gelu,
    GeluBias,
}

/// Device-agnostic hardware BLAS epilogue service (implemented by cuBLASLt, rocBLASLt, MPSGraph, etc.).
pub trait BlasEpilogueService: Send + Sync {
    #[allow(clippy::too_many_arguments)]
    fn gemm_row_major_epilogue(
        &self,
        stream: &dyn ExecutionStream,
        m: usize,
        n: usize,
        k: usize,
        a_dtype: synop_dtype::ScalarDType,
        b_dtype: synop_dtype::ScalarDType,
        c_dtype: synop_dtype::ScalarDType,
        transpose_a: bool,
        transpose_b: bool,
        allow_tf32: bool,
        alpha: f32,
        a: &dyn DeviceBuffer,
        b: &dyn DeviceBuffer,
        beta: f32,
        c: &dyn DeviceBuffer,
        epilogue: GemmEpilogue,
        bias: Option<&dyn DeviceBuffer>,
    ) -> HalResult<()>;

    /// Strided batched row-major GEMM (`batch_count` independent GEMMs in a single hardware call).
    /// `stride_a`, `stride_b`, `stride_c` are element strides between consecutive matrices (`0` broadcasts).
    /// Backends that do not override this fall back cleanly to `SubBufferView` iteration.
    #[allow(clippy::too_many_arguments)]
    fn gemm_strided_batched(
        &self,
        stream: &dyn ExecutionStream,
        batch_count: usize,
        m: usize,
        n: usize,
        k: usize,
        a_dtype: synop_dtype::ScalarDType,
        b_dtype: synop_dtype::ScalarDType,
        c_dtype: synop_dtype::ScalarDType,
        transpose_a: bool,
        transpose_b: bool,
        allow_tf32: bool,
        alpha: f32,
        a: &dyn DeviceBuffer,
        stride_a_elems: usize,
        b: &dyn DeviceBuffer,
        stride_b_elems: usize,
        beta: f32,
        c: &dyn DeviceBuffer,
        stride_c_elems: usize,
    ) -> HalResult<()> {
        let a_es = a_dtype.byte_size();
        let b_es = b_dtype.byte_size();
        let c_es = c_dtype.byte_size();
        let a_mat_bytes = m * k * a_es;
        let b_mat_bytes = k * n * b_es;
        let c_mat_bytes = m * n * c_es;
        for bi in 0..batch_count {
            let av = SubBufferView::from_buffer(a, bi * stride_a_elems * a_es, a_mat_bytes)?;
            let bv = SubBufferView::from_buffer(b, bi * stride_b_elems * b_es, b_mat_bytes)?;
            let cv = SubBufferView::from_buffer(c, bi * stride_c_elems * c_es, c_mat_bytes)?;
            self.gemm_row_major_epilogue(
                stream,
                m,
                n,
                k,
                a_dtype,
                b_dtype,
                c_dtype,
                transpose_a,
                transpose_b,
                allow_tf32,
                alpha,
                &av,
                &bv,
                beta,
                &cv,
                GemmEpilogue::Default,
                None,
            )?;
        }
        Ok(())
    }
}

/// Device-agnostic handle to a captured single-launch execution graph (CUDA Graph, HIP Graph, Metal CB, etc.).
pub trait CapturedGraphExec: Send + Sync {
    fn replay_count(&self) -> u64;
    fn launch_on(&self, stream: &dyn ExecutionStream) -> HalResult<()>;
}

/// Device-agnostic stream-capture service producing reusable [`CapturedGraphExec`] instances.
pub trait GraphCaptureService: Send + Sync {
    fn capture_stream(
        &self,
        stream: &dyn ExecutionStream,
        record_fn: &mut dyn FnMut() -> HalResult<()>,
    ) -> HalResult<Box<dyn CapturedGraphExec>>;
}

// Gate 0 compile-time proofs.
const _: () = {
    assert!(core::mem::size_of::<LaunchGrid>() == 36);
    assert!(core::mem::align_of::<LaunchGrid>() == 4);
    assert!(core::mem::size_of::<DeviceExtensionSet>() == 4);
    assert!(core::mem::size_of::<MemoryCopyKind>() == 1);
};
