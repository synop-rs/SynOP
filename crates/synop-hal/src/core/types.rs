//! Module `051`: Core Device/Stream/Event IDs, 24B Zero-Pad `HalEventToken`, Capabilities Table & `HalError`.

use core::fmt;
use synop_dtype::ScalarDType;
pub use synop_opschema::{
    DenormalMode, DeviceHandle, DeviceId, DeviceKind, ExecutionContext, PrecisionPolicy,
    SdpaBackendPref,
};

use crate::pal::{HugePagePolicy, LoaderError, NumaNodeId, PalError};

pub type HalResult<T> = Result<T, HalError>;

/// 4-byte opaque stream identifier within a device.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StreamId(pub u32);

impl StreamId {
    pub const DEFAULT: Self = Self(0);
    pub const INVALID: Self = Self(u32::MAX);

    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    pub const fn raw(self) -> u32 {
        self.0
    }

    pub const fn is_valid(self) -> bool {
        self.0 != u32::MAX
    }

    pub const fn is_default(self) -> bool {
        self.0 == 0
    }
}

/// 8-byte monotonic stream generation counter (`0 = INVALID`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StreamGenId(pub u64);

impl StreamGenId {
    pub const INVALID: Self = Self(0);
    pub const FIRST: Self = Self(1);

    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    pub const fn raw(self) -> u64 {
        self.0
    }

    pub const fn is_valid(self) -> bool {
        self.0 != 0
    }
}

/// 4-byte execution partition identifier (inference / inspect / IO).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PartitionId(pub u32);

impl PartitionId {
    pub const INFERENCE: Self = Self(0);
    pub const INSPECT: Self = Self(1);
    pub const IO: Self = Self(2);

    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    pub const fn raw(self) -> u32 {
        self.0
    }

    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// 1-byte stream scheduling priority.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum StreamPriority {
    Low = 0,
    #[default]
    Normal = 1,
    High = 2,
    Realtime = 3,
}

impl StreamPriority {
    pub const fn is_high_or_above(self) -> bool {
        matches!(self, Self::High | Self::Realtime)
    }

    pub const fn map_driver_range(self, least: i32, greatest: i32) -> i32 {
        match self {
            Self::Low => least,
            Self::Normal => least + (greatest - least) / 3,
            Self::High => least + (2 * (greatest - least)) / 3,
            Self::Realtime => greatest,
        }
    }
}

/// 1-byte stream lease discipline.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum StreamLeaseKind {
    Dedicated = 0,
    #[default]
    Pooled = 1,
}

impl StreamLeaseKind {
    pub const fn is_dedicated(self) -> bool {
        matches!(self, Self::Dedicated)
    }

    pub const fn is_pooled(self) -> bool {
        matches!(self, Self::Pooled)
    }
}

/// 4-byte event creation/recording flags (`053::sync` canonical owner).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct EventFlags(pub u32);

impl EventFlags {
    pub const DEFAULT: Self = Self(0);
    pub const ENABLE_TIMING: Self = Self(1 << 0);
    pub const BLOCKING_SYNC: Self = Self(1 << 1);
    pub const INTERPROCESS: Self = Self(1 << 2);

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

/// Exact 24-byte zero-padding C99 ABI event token (`032`/`051`/`193` byte-for-byte parity).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HalEventToken {
    pub device: DeviceHandle,
    pub stream_id: StreamId,
    pub pool_slot: u32,
    pub timeline_value: u64,
}

impl HalEventToken {
    pub const SLOT_NONE: u32 = u32::MAX;
    pub const INVALID: Self = Self {
        device: DeviceHandle::cpu(u32::MAX),
        stream_id: StreamId::INVALID,
        pool_slot: Self::SLOT_NONE,
        timeline_value: 0,
    };

    pub const fn new(
        device: DeviceHandle,
        stream_id: StreamId,
        pool_slot: u32,
        timeline_value: u64,
    ) -> Self {
        Self {
            device,
            stream_id,
            pool_slot,
            timeline_value,
        }
    }

    pub const fn pack_pool_slot(slot_idx: u16, slot_gen: u16) -> u32 {
        ((slot_gen as u32) << 16) | (slot_idx as u32)
    }

    pub const fn slot_index(self) -> Option<u16> {
        if self.pool_slot == Self::SLOT_NONE {
            None
        } else {
            Some((self.pool_slot & 0xFFFF) as u16)
        }
    }

    pub const fn slot_generation(self) -> u16 {
        (self.pool_slot >> 16) as u16
    }

    pub const fn is_valid(self) -> bool {
        self.timeline_value != 0 && self.stream_id.is_valid()
    }

    pub const fn has_pool_slot(self) -> bool {
        self.pool_slot != Self::SLOT_NONE
    }

    pub const fn same_stream_as(self, other: Self) -> bool {
        self.device.kind.raw() == other.device.kind.raw()
            && self.device.id.0 == other.device.id.0
            && self.stream_id.0 == other.stream_id.0
    }

    pub const fn is_dominated_by(self, other: Self) -> bool {
        self.same_stream_as(other) && self.timeline_value <= other.timeline_value
    }
}

/// Exact 24-byte stream key (`_pad` always zero-initialized).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StreamKey {
    pub device: DeviceHandle,
    pub id: StreamId,
    _pad: u32,
    pub gen: StreamGenId,
}

impl StreamKey {
    pub const INVALID: Self = Self {
        device: DeviceHandle::cpu(u32::MAX),
        id: StreamId::INVALID,
        _pad: 0,
        gen: StreamGenId::INVALID,
    };

    pub const fn new(device: DeviceHandle, id: StreamId, gen: StreamGenId) -> Self {
        Self {
            device,
            id,
            _pad: 0,
            gen,
        }
    }

    pub const fn gen_id(self) -> StreamGenId {
        self.gen
    }

    pub const fn is_valid(self) -> bool {
        self.id.is_valid() && self.gen.is_valid()
    }

    pub const fn same_stream(self, other: Self) -> bool {
        self.device.kind.raw() == other.device.kind.raw()
            && self.device.id.0 == other.device.id.0
            && self.id.0 == other.id.0
            && self.gen.0 == other.gen.0
    }

    pub const fn same_device(self, other: Self) -> bool {
        self.device.kind.raw() == other.device.kind.raw()
            && self.device.id.0 == other.device.id.0
    }

    pub const fn matches_token(self, tok: HalEventToken) -> bool {
        self.device.kind.raw() == tok.device.kind.raw()
            && self.device.id.0 == tok.device.id.0
            && self.id.0 == tok.stream_id.0
    }
}

/// Exact 16-byte C99 ABI memory allocation hint (`align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AllocHint {
    pub flags: u32,
    pub numa_node: NumaNodeId,
    pub huge_page: HugePagePolicy,
    pub uma_tier: u8,
    pub partition: u32,
    pub peer_mask: u32,
}

impl AllocHint {
    pub const ZERO_INIT: u32 = 1 << 0;
    pub const HOST_PINNED: u32 = 1 << 1;
    pub const HOST_VISIBLE_UMA: u32 = 1 << 2;
    pub const WRITE_COMBINED: u32 = 1 << 3;
    pub const EXPORTABLE_IPC: u32 = 1 << 4;
    pub const SYMMETRIC_MULTICAST: u32 = 1 << 5;
    pub const GRAPH_PRIVATE: u32 = 1 << 6;
    pub const FIRST_TOUCH_PARALLEL: u32 = 1 << 7;
    pub const READ_ONLY_WEIGHT: u32 = 1 << 8;

    pub const DEFAULT: Self = Self {
        flags: 0,
        numa_node: NumaNodeId::UNSPECIFIED,
        huge_page: HugePagePolicy::Default,
        uma_tier: 0,
        partition: u32::MAX,
        peer_mask: 0,
    };

    pub const fn device_local() -> Self {
        Self::DEFAULT
    }

    pub const fn host_pinned() -> Self {
        Self::DEFAULT.with_flag(Self::HOST_PINNED)
    }

    pub const fn uma_shared(tier: u8) -> Self {
        Self {
            uma_tier: tier,
            ..Self::DEFAULT.with_flag(Self::HOST_VISIBLE_UMA)
        }
    }

    pub const fn cpu_numa(node: NumaNodeId, huge: HugePagePolicy) -> Self {
        Self {
            numa_node: node,
            huge_page: huge,
            ..Self::DEFAULT
        }
    }

    pub const fn with_flag(mut self, bit: u32) -> Self {
        self.flags |= bit;
        self
    }

    pub const fn with_partition(mut self, part: PartitionId) -> Self {
        self.partition = part.0;
        self
    }

    pub const fn has_flag(self, bit: u32) -> bool {
        (self.flags & bit) == bit
    }

    pub const fn partition_id(self) -> Option<PartitionId> {
        if self.partition == u32::MAX {
            None
        } else {
            Some(PartitionId(self.partition))
        }
    }
}

/// Compact hardware capability summary (`051`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceCapabilitiesSummary {
    pub owner: DeviceHandle,
    pub compute_major: u16,
    pub compute_minor: u16,
    pub multiprocessor_count: u32,
    pub warp_size: u32,
    pub max_threads_per_block: u32,
    pub max_shared_mem_per_block: u32,
    pub total_memory_bytes: u64,
    pub l2_cache_bytes: u32,
    pub memory_bus_width_bits: u32,
    pub clock_rate_khz: u32,
    pub memory_clock_khz: u32,
    pub supports_fp16: bool,
    pub supports_bf16: bool,
    pub supports_tf32: bool,
    pub supports_fp8: bool,
    pub supports_fp4: bool,
    pub _pad: [u8; 3],
}

/// Full structured device capabilities table (`051`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceCapabilitiesTable {
    pub summary: DeviceCapabilitiesSummary,
    pub device_name: Box<str>,
    pub vendor_name: Box<str>,
    pub arch_name: Box<str>,
    pub driver_version: Box<str>,
    pub abi_version: u32,
    pub pci_bus_id: Option<Box<str>>,
    pub uuid: [u8; 16],
    pub max_grid_dims: [u32; 3],
    pub max_block_dims: [u32; 3],
    pub max_cluster_dims: [u16; 3],
    pub max_push_constant_bytes: u32,
    pub max_buffer_binding_bytes: u64,
    pub max_in_flight_cmd_buffers: u16,
    pub numa_node_count: u16,
    pub async_engine_count: u8,
    pub supports_fp64: bool,
    pub supports_tma: bool,
    pub supports_cooperative_matrix: bool,
    pub supports_vmm_expandable: bool,
    pub supports_graph_capture: bool,
    pub supports_uma_zero_copy: bool,
    pub supports_symmetric_memory: bool,
    pub supports_rdma_gpudirect: bool,
    pub supports_stream_mem_ops: bool,
    pub supports_dynamic_fft: bool,
    pub supports_domain_kernels: bool,
    pub supports_p2p_peer_access: bool,
}

impl DeviceCapabilitiesTable {
    pub fn from_summary(
        summary: DeviceCapabilitiesSummary,
        device_name: impl Into<Box<str>>,
        vendor_name: impl Into<Box<str>>,
        arch_name: impl Into<Box<str>>,
    ) -> Self {
        let arch = GpuArchProfile::from_device_summary(&summary);
        Self {
            summary,
            device_name: device_name.into(),
            vendor_name: vendor_name.into(),
            arch_name: arch_name.into(),
            driver_version: Box::from("unknown"),
            abi_version: 0,
            pci_bus_id: None,
            uuid: [0u8; 16],
            max_grid_dims: [65535, 65535, 65535],
            max_block_dims: [1024, 1024, 64],
            max_cluster_dims: if arch.supports_cta_clusters { [2, 1, 1] } else { [1, 1, 1] },
            max_push_constant_bytes: 256,
            max_buffer_binding_bytes: summary.total_memory_bytes,
            max_in_flight_cmd_buffers: 64,
            numa_node_count: 1,
            async_engine_count: 1,
            supports_fp64: true,
            supports_tma: arch.supports_tma,
            supports_cooperative_matrix: summary.compute_major >= 7,
            supports_vmm_expandable: summary.compute_major >= 6,
            supports_graph_capture: true,
            supports_uma_zero_copy: false,
            supports_symmetric_memory: arch.supports_cta_clusters,
            supports_rdma_gpudirect: false,
            supports_stream_mem_ops: true,
            supports_dynamic_fft: false,
            supports_domain_kernels: false,
            supports_p2p_peer_access: false,
        }
    }

    /// Returns the exact hardware-generation capability profile (SM70..SM121 / ROCm / Metal / CPU / OOT).
    pub const fn arch_profile(&self) -> GpuArchProfile {
        GpuArchProfile::from_device_summary(&self.summary)
    }

    pub const fn summary(&self) -> &DeviceCapabilitiesSummary {
        &self.summary
    }

    pub const fn owner(&self) -> DeviceHandle {
        self.summary.owner
    }

    pub const fn supports_native_dtype(&self, dt: ScalarDType) -> bool {
        match dt {
            ScalarDType::F16 => self.summary.supports_fp16,
            ScalarDType::BF16 => self.summary.supports_bf16,
            ScalarDType::TF32 => self.summary.supports_tf32,
            ScalarDType::F64 => self.supports_fp64,
            ScalarDType::F8E4M3FN | ScalarDType::F8E5M2 => self.summary.supports_fp8,
            _ => true,
        }
    }

    pub const fn supports_tensor_core(&self, dt: ScalarDType) -> bool {
        match dt {
            ScalarDType::F16 => self.summary.supports_fp16 && self.supports_cooperative_matrix,
            ScalarDType::BF16 => self.summary.supports_bf16 && self.supports_cooperative_matrix,
            ScalarDType::TF32 => self.summary.supports_tf32 && self.supports_cooperative_matrix,
            ScalarDType::F8E4M3FN | ScalarDType::F8E5M2 => {
                self.summary.supports_fp8 && self.supports_cooperative_matrix
            }
            _ => false,
        }
    }

    pub const fn cache_line_bytes(&self) -> usize {
        128
    }

    pub const fn vmm_granularity_bytes(&self) -> u64 {
        2 * 1024 * 1024
    }
}

/// Unified HAL error taxonomy (`051`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HalError {
    ForkedChildContextInvalid {
        device: DeviceHandle,
        expected_epoch: u64,
        actual_epoch: u64,
    },
    IllegalSyncDuringCapture {
        device: DeviceHandle,
        stream_id: StreamId,
    },
    TransportAborted {
        peer_id: u32,
        detail: Box<str>,
    },
    DeviceNotFound(DeviceHandle),
    DeviceShutDown(DeviceHandle),
    DeviceMismatch {
        expected: DeviceHandle,
        actual: DeviceHandle,
    },
    OutOfMemory {
        device: DeviceHandle,
        requested_bytes: usize,
        available_bytes: Option<usize>,
    },
    InvalidAlignment {
        requested: usize,
        required_multiple: usize,
    },
    InvalidArgument {
        op: &'static str,
        reason: &'static str,
    },
    NullPointer {
        op: &'static str,
    },
    InvalidPartitionId {
        device: DeviceHandle,
        partition: PartitionId,
    },
    EventPoolExhausted {
        device: DeviceHandle,
        capacity: usize,
    },
    InvalidEventToken(HalEventToken),
    EventNotReady(HalEventToken),
    EventTimingDisabled(HalEventToken),
    WaitTimeout {
        token: HalEventToken,
        timeout_ns: u64,
    },
    StreamQueueFull {
        stream: StreamKey,
        capacity: usize,
    },
    StreamClosed {
        stream: StreamKey,
    },
    VmmExactVaMismatch {
        requested_va: u64,
        actual_va: u64,
    },
    KernelCompileFailed {
        device: DeviceHandle,
        kernel_name: Box<str>,
        log: Box<str>,
    },
    KernelLaunchFailed {
        device: DeviceHandle,
        kernel_name: Box<str>,
        code: i64,
    },
    UnsupportedCapability {
        device: DeviceHandle,
        capability: &'static str,
    },
    DriverBackendError {
        device: DeviceHandle,
        backend: &'static str,
        raw_code: i64,
        message: Box<str>,
    },
    Pal(PalError),
    Loader(LoaderError),
}

impl From<PalError> for HalError {
    fn from(e: PalError) -> Self {
        Self::Pal(e)
    }
}

impl From<LoaderError> for HalError {
    fn from(e: LoaderError) -> Self {
        Self::Loader(e)
    }
}

impl HalError {
    pub const fn is_oom(&self) -> bool {
        matches!(self, Self::OutOfMemory { .. })
    }

    pub const fn is_fork_invalid(&self) -> bool {
        matches!(self, Self::ForkedChildContextInvalid { .. })
    }

    pub const fn is_not_ready(&self) -> bool {
        matches!(self, Self::EventNotReady(_))
    }

    pub const fn is_transport_aborted(&self) -> bool {
        matches!(self, Self::TransportAborted { .. })
    }
}

impl fmt::Display for HalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ForkedChildContextInvalid {
                device,
                expected_epoch,
                actual_epoch,
            } => write!(
                f,
                "forked child context invalid on {device:?} (expected={expected_epoch}, actual={actual_epoch})"
            ),
            Self::IllegalSyncDuringCapture { device, stream_id } => {
                write!(f, "illegal sync during graph capture on {device:?} stream {stream_id:?}")
            }
            Self::TransportAborted { peer_id, detail } => {
                write!(f, "transport aborted for peer {peer_id}: {detail}")
            }
            Self::DeviceNotFound(d) => write!(f, "device not found: {d:?}"),
            Self::DeviceShutDown(d) => write!(f, "device shut down: {d:?}"),
            Self::DeviceMismatch { expected, actual } => {
                write!(f, "device mismatch: expected {expected:?}, got {actual:?}")
            }
            Self::OutOfMemory {
                device,
                requested_bytes,
                available_bytes,
            } => write!(
                f,
                "OOM on {device:?}: requested {requested_bytes}B (available={available_bytes:?})"
            ),
            Self::InvalidAlignment {
                requested,
                required_multiple,
            } => write!(
                f,
                "invalid alignment {requested} (must be multiple of {required_multiple})"
            ),
            Self::InvalidArgument { op, reason } => {
                write!(f, "invalid argument in {op}: {reason}")
            }
            Self::NullPointer { op } => {
                write!(f, "null pointer rejected at HAL boundary in {op}")
            }
            Self::InvalidPartitionId { device, partition } => {
                write!(f, "invalid partition {partition:?} on {device:?}")
            }
            Self::EventPoolExhausted { device, capacity } => {
                write!(f, "event pool exhausted on {device:?} (capacity={capacity})")
            }
            Self::InvalidEventToken(t) => write!(f, "invalid event token {t:?}"),
            Self::EventNotReady(t) => write!(f, "event not ready {t:?}"),
            Self::EventTimingDisabled(t) => write!(f, "event timing disabled {t:?}"),
            Self::WaitTimeout { token, timeout_ns } => {
                write!(f, "event wait timeout after {timeout_ns}ns for {token:?}")
            }
            Self::StreamQueueFull { stream, capacity } => {
                write!(f, "stream queue full for {stream:?} (capacity={capacity})")
            }
            Self::StreamClosed { stream } => write!(f, "stream closed: {stream:?}"),
            Self::VmmExactVaMismatch {
                requested_va,
                actual_va,
            } => write!(
                f,
                "VMM exact VA mismatch: requested 0x{requested_va:X}, got 0x{actual_va:X}"
            ),
            Self::KernelCompileFailed {
                device,
                kernel_name,
                log,
            } => write!(f, "kernel '{kernel_name}' compile failed on {device:?}:\n{log}"),
            Self::KernelLaunchFailed {
                device,
                kernel_name,
                code,
            } => write!(
                f,
                "kernel '{kernel_name}' launch failed on {device:?} (code={code})"
            ),
            Self::UnsupportedCapability { device, capability } => {
                write!(f, "unsupported capability '{capability}' on {device:?}")
            }
            Self::DriverBackendError {
                device,
                backend,
                raw_code,
                message,
            } => write!(
                f,
                "{backend} driver error on {device:?} (code={raw_code}): {message}"
            ),
            Self::Pal(e) => write!(f, "PAL error: {e}"),
            Self::Loader(e) => write!(f, "loader error: {e}"),
        }
    }
}

impl std::error::Error for HalError {}

// Gate 0 compile-time C99 ABI layout proofs.
const _: () = {
    assert!(core::mem::size_of::<DeviceKind>() == 4);
    assert!(core::mem::size_of::<DeviceId>() == 4);
    assert!(core::mem::size_of::<DeviceHandle>() == 8);
    assert!(core::mem::size_of::<StreamId>() == 4);
    assert!(core::mem::size_of::<StreamGenId>() == 8);
    assert!(core::mem::size_of::<PartitionId>() == 4);
    assert!(core::mem::size_of::<StreamKey>() == 24);
    assert!(core::mem::align_of::<StreamKey>() == 8);
    assert!(core::mem::size_of::<HalEventToken>() == 24);
    assert!(core::mem::align_of::<HalEventToken>() == 8);
    assert!(core::mem::size_of::<AllocHint>() == 16);
    assert!(core::mem::align_of::<AllocHint>() == 4);
    assert!(core::mem::size_of::<ExecutionContext>() == 32);
    assert!(core::mem::size_of::<L2AccessProperty>() == 4);
};

// ============================================================================
// Hardware L2 Cache Persistence Pinning Types (CUDA 11+ / Hardware-Agnostic HAL)
// ============================================================================

/// L2 cache access policy property matching CUDA `CUaccessProperty` (`0..=2`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum L2AccessProperty {
    /// Normal cache persistence (`CU_ACCESS_PROPERTY_NORMAL = 0`).
    #[default]
    Normal = 0,
    /// Streaming access: less likely to persist in L2 (`CU_ACCESS_PROPERTY_STREAMING = 1`).
    Streaming = 1,
    /// Persisting access: prioritized to remain resident in L2 persisting set-aside (`CU_ACCESS_PROPERTY_PERSISTING = 2`).
    Persisting = 2,
}

/// Hardware L2 cache capacity and persisting-line pinning capabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct L2CacheCapabilities {
    /// Total hardware L2 cache capacity in bytes (`0` if unavailable).
    pub l2_cache_bytes: usize,
    /// Maximum persisting L2 set-aside size in bytes (`CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE`).
    pub max_persisting_l2_bytes: usize,
    /// Maximum access-policy window extent in bytes (`CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE`).
    pub max_access_policy_window_bytes: usize,
    /// `true` iff both the hardware architecture and loaded driver support L2 persistence pinning.
    pub supports_l2_pinning: bool,
}

impl L2CacheCapabilities {
    /// Constructs an unsupported L2 pinning descriptor while preserving total L2 cache size.
    pub const fn unsupported_with_l2(l2_bytes: usize) -> Self {
        Self {
            l2_cache_bytes: l2_bytes,
            max_persisting_l2_bytes: 0,
            max_access_policy_window_bytes: 0,
            supports_l2_pinning: false,
        }
    }
}

/// Stream-scoped L2 cache access policy window (hardware-agnostic counterpart to `CUaccessPolicyWindow`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct L2AccessPolicyWindow {
    /// Starting device virtual address of the window (`0` when disabled).
    pub base_ptr: u64,
    /// Window extent in bytes (`0` clears/resets the stream window per CUDA specification).
    pub num_bytes: usize,
    /// Fraction of window lines in `[0.0, 1.0]` assigned `hit_prop`; remaining lines use `miss_prop`.
    pub hit_ratio: f32,
    /// Access property applied to hit segments.
    pub hit_prop: L2AccessProperty,
    /// Access property applied to miss segments (must be `Normal` or `Streaming`).
    pub miss_prop: L2AccessProperty,
}

impl L2AccessPolicyWindow {
    /// Constructs a validated persisting L2 access window (`hit_prop = Persisting`, `miss_prop = Streaming`).
    ///
    /// Rejects null `base_ptr` when `num_bytes > 0` and any non-finite or out-of-range `hit_ratio`.
    pub fn persisting(base_ptr: u64, num_bytes: usize, hit_ratio: f32) -> HalResult<Self> {
        if num_bytes > 0 && base_ptr == 0 {
            return Err(HalError::NullPointer {
                op: "L2AccessPolicyWindow::persisting",
            });
        }
        if !hit_ratio.is_finite() || !(0.0..=1.0).contains(&hit_ratio) {
            return Err(HalError::InvalidArgument {
                op: "L2AccessPolicyWindow::persisting",
                reason: "hit_ratio must be finite and within 0.0..=1.0",
            });
        }
        Ok(Self {
            base_ptr,
            num_bytes,
            hit_ratio,
            hit_prop: L2AccessProperty::Persisting,
            miss_prop: L2AccessProperty::Streaming,
        })
    }

    /// Official CUDA specification reset window (`num_bytes = 0`, `Normal` / `Normal`),
    /// disabling any active stream L2 access policy window.
    pub const fn disabled() -> Self {
        Self {
            base_ptr: 0,
            num_bytes: 0,
            hit_ratio: 0.0,
            hit_prop: L2AccessProperty::Normal,
            miss_prop: L2AccessProperty::Normal,
        }
    }

    /// Validates window pointer, `hit_ratio`, and `miss_prop` invariants before driver submission.
    pub fn validate(&self) -> HalResult<()> {
        if self.num_bytes > 0 && self.base_ptr == 0 {
            return Err(HalError::NullPointer {
                op: "L2AccessPolicyWindow::validate",
            });
        }
        if !self.hit_ratio.is_finite() || !(0.0..=1.0).contains(&self.hit_ratio) {
            return Err(HalError::InvalidArgument {
                op: "L2AccessPolicyWindow::validate",
                reason: "hit_ratio must be finite and within 0.0..=1.0",
            });
        }
        if self.miss_prop == L2AccessProperty::Persisting {
            return Err(HalError::InvalidArgument {
                op: "L2AccessPolicyWindow::validate",
                reason: "miss_prop must be Normal or Streaming",
            });
        }
        Ok(())
    }

    /// Returns `true` when `num_bytes == 0` (window disabled / reset).
    pub const fn is_disabled(&self) -> bool {
        self.num_bytes == 0
    }
}

// ============================================================================
// GPU Generation Profile (SM70..SM121 / ROCm / Metal / CPU / OOT) & FlashAttention Version SSOT
// ============================================================================

/// Hardware microarchitecture family separating instruction-incompatible GPU generations
/// (crucially separating Hopper SM90 `wgmma`, Blackwell DC SM100/103 `tcgen05`+TMEM, and
/// Blackwell Workstation/Consumer SM120/121 `mma.sync`+block-scaled NVFP4 with NO TMEM/NO `wgmma`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuArchFamily {
    CpuSimd = 0,
    CudaVoltaSm70 = 1,
    CudaTuringSm75 = 2,
    CudaAmpereDcSm80 = 3,
    CudaAmpereConsumerSm86 = 4,
    CudaAdaSm89 = 5,
    CudaHopperSm90 = 6,
    /// Blackwell Datacenter (B100 / B200 / GB200 / GB300 — SM100 / SM103):
    /// TMA + 2-CTA Cluster + 256 KB/SM TMEM + `tcgen05.mma` UMMA + NVFP4/MXFP. NO `wgmma`!
    CudaBlackwellDcSm100 = 7,
    /// Blackwell Workstation / GeForce / DGX Spark (RTX 5090 / RTX PRO 6000 BW / GB10 — SM120 / SM121):
    /// TMA + warp-level `mma.sync` with Blackwell block-scaled NVFP4/MXFP4/MXFP8.
    /// NO TMEM, NO `tcgen05.mma`, NO Hopper `wgmma`!
    CudaBlackwellWorkstationSm120 = 8,
    RocmCdna = 9,
    MetalApple = 10,
    VulkanCompute = 11,
    TpuPjrt = 12,
    OotCustom = 13,
}

/// Concrete FlashAttention algorithmic & hardware kernel generation.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FlashAttentionVersion {
    /// Generic memory-efficient online-softmax SDPA fallback (CPU / Vulkan / TPU / OOT).
    SdpaFallback = 0,
    /// FlashAttention-1 tiled SMEM online-softmax (Volta SM70 / Turing SM75, FP16/FP32).
    Fa1Tiled = 1,
    /// FlashAttention-2 warp-level `mma.sync` + `cp.async` (Ampere SM80/86, Ada SM89, ROCm/Metal).
    Fa2WarpMma = 2,
    /// FlashAttention-2 Blackwell Workstation specialization (SM120 / SM121):
    /// TMA + warp-level `mma.sync` + FP8/NVFP4 block-scale (explicitly avoids Hopper `wgmma` and SM100 `tcgen05`/TMEM!).
    Fa2Sm120BlockScaled = 3,
    /// FlashAttention-3 Hopper Async (SM90 `sm_90a`): TMA + `wgmma.mma_async` + Warp-Group 128T + FP8.
    Fa3HopperWgmmaTma = 4,
    /// FlashAttention-4 Blackwell Datacenter (SM100 / SM103 `sm_100a`): TMA + 2-CTA Cluster + TMEM + `tcgen05.mma` + NVFP4/FP8.
    Fa4BlackwellTcgen05Tmem = 5,
}

impl FlashAttentionVersion {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SdpaFallback => "sdpa_fallback",
            Self::Fa1Tiled => "fa1_tiled",
            Self::Fa2WarpMma => "fa2_warp_mma",
            Self::Fa2Sm120BlockScaled => "fa2_sm120_block_scaled",
            Self::Fa3HopperWgmmaTma => "fa3_hopper_wgmma_tma",
            Self::Fa4BlackwellTcgen05Tmem => "fa4_blackwell_tcgen05_tmem",
        }
    }
}

/// Exact hardware-generation capability profile driving NVRTC target selection, FlashAttention
/// version routing, SMEM tile sizes, and Layer 5 KV-quantization defaults across SM70..SM121.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GpuArchProfile {
    pub family: GpuArchFamily,
    pub sm_arch: u32,
    pub preferred_fa: FlashAttentionVersion,
    pub max_smem_per_sm_bytes: u32,
    pub tmem_bytes_per_sm: u32,
    pub supports_bf16: bool,
    pub supports_cp_async: bool,
    pub supports_tma: bool,
    pub supports_cta_clusters: bool,
    /// Hopper SM90-exclusive `wgmma.mma_async` (FALSE on SM100 and SM120!).
    pub supports_wgmma: bool,
    /// Blackwell Datacenter SM100/SM103-exclusive `tcgen05.mma` + Tensor Memory (FALSE on SM90 and SM120!).
    pub supports_tcgen05_tmem: bool,
    /// Blackwell Workstation SM120/SM121 block-scaled warp `mma.sync` (FP8/MXFP/NVFP4 without TMEM).
    pub supports_sm120_block_scaled_mma: bool,
    pub supports_fp8_tensorcore: bool,
    pub supports_nvfp4_hw: bool,
    pub supports_mxfp_hw: bool,
    pub requires_arch_a_suffix: bool,
}

impl GpuArchProfile {
    /// Exact CUDA compute capability (`major`, `minor`) hardware profile lookup.
    pub const fn from_cuda_sm(major: u16, minor: u16) -> Self {
        let sm = (major as u32) * 10 + (minor as u32);
        match (major, minor) {
            // Blackwell Workstation / Consumer / DGX Spark (SM120: RTX 5090 / RTX PRO 6000 BW, SM121: GB10)
            // CRITICAL: NO TMEM, NO tcgen05.mma, NO Hopper wgmma -> MUST select Fa2Sm120BlockScaled!
            (12, _) => Self {
                family: GpuArchFamily::CudaBlackwellWorkstationSm120,
                sm_arch: sm,
                preferred_fa: FlashAttentionVersion::Fa2Sm120BlockScaled,
                max_smem_per_sm_bytes: 100 * 1024,
                tmem_bytes_per_sm: 0,
                supports_bf16: true,
                supports_cp_async: true,
                supports_tma: true,
                supports_cta_clusters: false,
                supports_wgmma: false,
                supports_tcgen05_tmem: false,
                supports_sm120_block_scaled_mma: true,
                supports_fp8_tensorcore: true,
                supports_nvfp4_hw: true,
                supports_mxfp_hw: true,
                requires_arch_a_suffix: true,
            },
            // Blackwell Datacenter (SM100: B100/B200/GB200, SM103: B300/GB300)
            // CRITICAL: TMA + 2-CTA Cluster + 256 KB TMEM + tcgen05.mma + NVFP4 -> FA4! NO Hopper wgmma!
            (10, _) => Self {
                family: GpuArchFamily::CudaBlackwellDcSm100,
                sm_arch: sm,
                preferred_fa: FlashAttentionVersion::Fa4BlackwellTcgen05Tmem,
                max_smem_per_sm_bytes: 228 * 1024,
                tmem_bytes_per_sm: 256 * 1024,
                supports_bf16: true,
                supports_cp_async: true,
                supports_tma: true,
                supports_cta_clusters: true,
                supports_wgmma: false,
                supports_tcgen05_tmem: true,
                supports_sm120_block_scaled_mma: false,
                supports_fp8_tensorcore: true,
                supports_nvfp4_hw: true,
                supports_mxfp_hw: true,
                requires_arch_a_suffix: true,
            },
            // Hopper (SM90: H100 / H200) -> FA3 (TMA + wgmma.mma_async + 228 KB SMEM)
            (9, _) => Self {
                family: GpuArchFamily::CudaHopperSm90,
                sm_arch: sm,
                preferred_fa: FlashAttentionVersion::Fa3HopperWgmmaTma,
                max_smem_per_sm_bytes: 228 * 1024,
                tmem_bytes_per_sm: 0,
                supports_bf16: true,
                supports_cp_async: true,
                supports_tma: true,
                supports_cta_clusters: true,
                supports_wgmma: true,
                supports_tcgen05_tmem: false,
                supports_sm120_block_scaled_mma: false,
                supports_fp8_tensorcore: true,
                supports_nvfp4_hw: false,
                supports_mxfp_hw: false,
                requires_arch_a_suffix: true,
            },
            // Ada Lovelace (SM89: RTX 6000 Ada / L40S / RTX 4090) -> FA2 + FP8 TensorCore
            (8, 9) => Self {
                family: GpuArchFamily::CudaAdaSm89,
                sm_arch: 89,
                preferred_fa: FlashAttentionVersion::Fa2WarpMma,
                max_smem_per_sm_bytes: 100 * 1024,
                tmem_bytes_per_sm: 0,
                supports_bf16: true,
                supports_cp_async: true,
                supports_tma: false,
                supports_cta_clusters: false,
                supports_wgmma: false,
                supports_tcgen05_tmem: false,
                supports_sm120_block_scaled_mma: false,
                supports_fp8_tensorcore: true,
                supports_nvfp4_hw: false,
                supports_mxfp_hw: false,
                requires_arch_a_suffix: false,
            },
            // Ampere Datacenter (SM80: A100 — 164 KB SMEM)
            (8, 0) => Self {
                family: GpuArchFamily::CudaAmpereDcSm80,
                sm_arch: 80,
                preferred_fa: FlashAttentionVersion::Fa2WarpMma,
                max_smem_per_sm_bytes: 164 * 1024,
                tmem_bytes_per_sm: 0,
                supports_bf16: true,
                supports_cp_async: true,
                supports_tma: false,
                supports_cta_clusters: false,
                supports_wgmma: false,
                supports_tcgen05_tmem: false,
                supports_sm120_block_scaled_mma: false,
                supports_fp8_tensorcore: false,
                supports_nvfp4_hw: false,
                supports_mxfp_hw: false,
                requires_arch_a_suffix: false,
            },
            // Ampere Workstation/Consumer (SM86/87: A10 / RTX 3090 / Orin — 100 KB SMEM)
            (8, _) => Self {
                family: GpuArchFamily::CudaAmpereConsumerSm86,
                sm_arch: sm,
                preferred_fa: FlashAttentionVersion::Fa2WarpMma,
                max_smem_per_sm_bytes: 100 * 1024,
                tmem_bytes_per_sm: 0,
                supports_bf16: true,
                supports_cp_async: true,
                supports_tma: false,
                supports_cta_clusters: false,
                supports_wgmma: false,
                supports_tcgen05_tmem: false,
                supports_sm120_block_scaled_mma: false,
                supports_fp8_tensorcore: false,
                supports_nvfp4_hw: false,
                supports_mxfp_hw: false,
                requires_arch_a_suffix: false,
            },
            // Turing (SM75: T4 / RTX 20) -> FA1 Tiled (FP16 only, no BF16)
            (7, 5) => Self {
                family: GpuArchFamily::CudaTuringSm75,
                sm_arch: 75,
                preferred_fa: FlashAttentionVersion::Fa1Tiled,
                max_smem_per_sm_bytes: 64 * 1024,
                tmem_bytes_per_sm: 0,
                supports_bf16: false,
                supports_cp_async: false,
                supports_tma: false,
                supports_cta_clusters: false,
                supports_wgmma: false,
                supports_tcgen05_tmem: false,
                supports_sm120_block_scaled_mma: false,
                supports_fp8_tensorcore: false,
                supports_nvfp4_hw: false,
                supports_mxfp_hw: false,
                requires_arch_a_suffix: false,
            },
            // Volta (SM70: V100) or older CUDA -> FA1 Tiled / SDPA
            (7, _) => Self {
                family: GpuArchFamily::CudaVoltaSm70,
                sm_arch: sm,
                preferred_fa: FlashAttentionVersion::Fa1Tiled,
                max_smem_per_sm_bytes: 96 * 1024,
                tmem_bytes_per_sm: 0,
                supports_bf16: false,
                supports_cp_async: false,
                supports_tma: false,
                supports_cta_clusters: false,
                supports_wgmma: false,
                supports_tcgen05_tmem: false,
                supports_sm120_block_scaled_mma: false,
                supports_fp8_tensorcore: false,
                supports_nvfp4_hw: false,
                supports_mxfp_hw: false,
                requires_arch_a_suffix: false,
            },
            // Future CUDA major >= 13: conservative forward-compat TMA + FA4/FA2 check
            (m, _) if m >= 13 => Self {
                family: GpuArchFamily::CudaBlackwellDcSm100,
                sm_arch: sm,
                preferred_fa: FlashAttentionVersion::Fa4BlackwellTcgen05Tmem,
                max_smem_per_sm_bytes: 228 * 1024,
                tmem_bytes_per_sm: 256 * 1024,
                supports_bf16: true,
                supports_cp_async: true,
                supports_tma: true,
                supports_cta_clusters: true,
                supports_wgmma: false,
                supports_tcgen05_tmem: true,
                supports_sm120_block_scaled_mma: false,
                supports_fp8_tensorcore: true,
                supports_nvfp4_hw: true,
                supports_mxfp_hw: true,
                requires_arch_a_suffix: true,
            },
            _ => Self::cpu_default(),
        }
    }

    pub const fn cpu_default() -> Self {
        Self {
            family: GpuArchFamily::CpuSimd,
            sm_arch: 0,
            preferred_fa: FlashAttentionVersion::SdpaFallback,
            max_smem_per_sm_bytes: 0,
            tmem_bytes_per_sm: 0,
            supports_bf16: false,
            supports_cp_async: false,
            supports_tma: false,
            supports_cta_clusters: false,
            supports_wgmma: false,
            supports_tcgen05_tmem: false,
            supports_sm120_block_scaled_mma: false,
            supports_fp8_tensorcore: false,
            supports_nvfp4_hw: false,
            supports_mxfp_hw: false,
            requires_arch_a_suffix: false,
        }
    }

    /// Derives [`GpuArchProfile`] from any Layer 0 [`DeviceCapabilitiesSummary`] (CPU/CUDA/ROCm/Metal/Vulkan/TPU/OOT).
    pub const fn from_device_summary(summary: &DeviceCapabilitiesSummary) -> Self {
        match summary.owner.kind {
            DeviceKind::CUDA => Self::from_cuda_sm(summary.compute_major, summary.compute_minor),
            DeviceKind::CPU => Self::cpu_default(),
            DeviceKind::ROCM => Self {
                family: GpuArchFamily::RocmCdna,
                sm_arch: (summary.compute_major as u32) * 10 + (summary.compute_minor as u32),
                preferred_fa: FlashAttentionVersion::Fa2WarpMma,
                max_smem_per_sm_bytes: 64 * 1024,
                tmem_bytes_per_sm: 0,
                supports_bf16: summary.supports_bf16,
                supports_cp_async: false,
                supports_tma: false,
                supports_cta_clusters: false,
                supports_wgmma: false,
                supports_tcgen05_tmem: false,
                supports_sm120_block_scaled_mma: false,
                supports_fp8_tensorcore: summary.supports_fp8,
                supports_nvfp4_hw: false,
                supports_mxfp_hw: false,
                requires_arch_a_suffix: false,
            },
            DeviceKind::METAL => Self {
                family: GpuArchFamily::MetalApple,
                sm_arch: 0,
                preferred_fa: FlashAttentionVersion::Fa2WarpMma,
                max_smem_per_sm_bytes: 32 * 1024,
                tmem_bytes_per_sm: 0,
                supports_bf16: summary.supports_bf16,
                supports_cp_async: false,
                supports_tma: false,
                supports_cta_clusters: false,
                supports_wgmma: false,
                supports_tcgen05_tmem: false,
                supports_sm120_block_scaled_mma: false,
                supports_fp8_tensorcore: false,
                supports_nvfp4_hw: false,
                supports_mxfp_hw: false,
                requires_arch_a_suffix: false,
            },
            DeviceKind::VULKAN => Self {
                family: GpuArchFamily::VulkanCompute,
                ..Self::cpu_default()
            },
            DeviceKind::TPU => Self {
                family: GpuArchFamily::TpuPjrt,
                supports_bf16: true,
                ..Self::cpu_default()
            },
            _ => Self {
                family: GpuArchFamily::OotCustom,
                ..Self::cpu_default()
            },
        }
    }

    /// Validates whether a requested [`FlashAttentionVersion`] is ISA-compatible on this hardware.
    /// Crucially prevents running Hopper `wgmma` (FA3) on SM100/SM120 and prevents running
    /// Blackwell DC `tcgen05`/TMEM (FA4) on SM120!
    pub const fn supports_flash_attention_version(self, ver: FlashAttentionVersion) -> bool {
        match ver {
            FlashAttentionVersion::SdpaFallback => true,
            FlashAttentionVersion::Fa1Tiled => matches!(
                self.family,
                GpuArchFamily::CudaVoltaSm70
                    | GpuArchFamily::CudaTuringSm75
                    | GpuArchFamily::CudaAmpereDcSm80
                    | GpuArchFamily::CudaAmpereConsumerSm86
                    | GpuArchFamily::CudaAdaSm89
                    | GpuArchFamily::CudaHopperSm90
                    | GpuArchFamily::CudaBlackwellDcSm100
                    | GpuArchFamily::CudaBlackwellWorkstationSm120
            ),
            FlashAttentionVersion::Fa2WarpMma => matches!(
                self.family,
                GpuArchFamily::CudaAmpereDcSm80
                    | GpuArchFamily::CudaAmpereConsumerSm86
                    | GpuArchFamily::CudaAdaSm89
                    | GpuArchFamily::CudaHopperSm90
                    | GpuArchFamily::CudaBlackwellDcSm100
                    | GpuArchFamily::CudaBlackwellWorkstationSm120
                    | GpuArchFamily::RocmCdna
                    | GpuArchFamily::MetalApple
            ),
            FlashAttentionVersion::Fa2Sm120BlockScaled => self.supports_sm120_block_scaled_mma,
            FlashAttentionVersion::Fa3HopperWgmmaTma => self.supports_wgmma && self.supports_tma,
            FlashAttentionVersion::Fa4BlackwellTcgen05Tmem => {
                self.supports_tcgen05_tmem && self.supports_tma
            }
        }
    }
}

/// Resolved NVRTC `--gpu-architecture` target string and effective feature flags after accounting
/// for both the physical GPU SM and the installed `libnvrtc` toolkit version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NvrtcTargetResolution {
    pub requested_sm: u32,
    pub resolved_sm: u32,
    pub arch_flag: &'static str,
    pub clamped_by_toolkit: bool,
    pub effective_fa: FlashAttentionVersion,
}

/// Selects an NVRTC virtual architecture for the device and installed toolkit.
pub struct NvrtcTargetResolver;

impl NvrtcTargetResolver {
    pub const fn resolve_for_nvrtc(
        sm_arch: u32,
        nvrtc_major: i32,
        nvrtc_minor: i32,
    ) -> NvrtcTargetResolution {
        let ver_code = nvrtc_major * 100 + nvrtc_minor; // e.g. 12.4 -> 1204, 12.8 -> 1208, 13.0 -> 1300
        let (resolved_sm, arch_flag, clamped) = match sm_arch {
            122.. => {
                if ver_code >= 1209 {
                    (121, "--gpu-architecture=compute_121", true)
                } else if ver_code >= 1208 {
                    (120, "--gpu-architecture=compute_120", true)
                } else if ver_code >= 1200 {
                    (90, "--gpu-architecture=compute_90", true)
                } else {
                    (89, "--gpu-architecture=compute_89", true)
                }
            }
            121 => {
                if ver_code >= 1209 {
                    (121, "--gpu-architecture=compute_121a", false)
                } else if ver_code >= 1208 {
                    // NVRTC 12.8 predates SM121. Only generic SM120 PTX is forward
                    // compatible here: the 'a' suffix locks the code to SM120.
                    (120, "--gpu-architecture=compute_120", true)
                } else if ver_code >= 1200 {
                    (90, "--gpu-architecture=compute_90", true)
                } else {
                    (89, "--gpu-architecture=compute_89", true)
                }
            }
            120 => {
                if ver_code >= 1208 {
                    (120, "--gpu-architecture=compute_120a", false)
                } else if ver_code >= 1200 {
                    (90, "--gpu-architecture=compute_90", true)
                } else {
                    (89, "--gpu-architecture=compute_89", true)
                }
            }
            104..=119 => {
                if ver_code >= 1209 {
                    (103, "--gpu-architecture=compute_103", true)
                } else if ver_code >= 1208 {
                    (100, "--gpu-architecture=compute_100", true)
                } else if ver_code >= 1200 {
                    (90, "--gpu-architecture=compute_90", true)
                } else {
                    (89, "--gpu-architecture=compute_89", true)
                }
            }
            103 => {
                if ver_code >= 1209 {
                    (103, "--gpu-architecture=compute_103a", false)
                } else if ver_code >= 1208 {
                    // NVRTC 12.8 predates SM103 (Blackwell Ultra). Only generic SM100 PTX
                    // is forward compatible: `compute_100a` locks PTX to SM100 and fails
                    // with CUDA_ERROR_INVALID_PTX on SM103.
                    (100, "--gpu-architecture=compute_100", true)
                } else if ver_code >= 1200 {
                    (90, "--gpu-architecture=compute_90", true)
                } else {
                    (89, "--gpu-architecture=compute_89", true)
                }
            }
            101..=102 => {
                if ver_code >= 1208 {
                    (100, "--gpu-architecture=compute_100", true)
                } else if ver_code >= 1200 {
                    (90, "--gpu-architecture=compute_90", true)
                } else {
                    (89, "--gpu-architecture=compute_89", true)
                }
            }
            100 => {
                if ver_code >= 1208 {
                    (100, "--gpu-architecture=compute_100a", false)
                } else if ver_code >= 1200 {
                    (90, "--gpu-architecture=compute_90", true)
                } else {
                    (89, "--gpu-architecture=compute_89", true)
                }
            }
            91..=99 => {
                if ver_code >= 1200 {
                    (90, "--gpu-architecture=compute_90", true)
                } else {
                    (89, "--gpu-architecture=compute_89", true)
                }
            }
            90 => {
                if ver_code >= 1200 {
                    (90, "--gpu-architecture=compute_90a", false)
                } else {
                    (89, "--gpu-architecture=compute_89", true)
                }
            }
            89 => {
                if ver_code >= 1108 {
                    (89, "--gpu-architecture=compute_89", false)
                } else {
                    (86, "--gpu-architecture=compute_86", true)
                }
            }
            86..=88 => (86, "--gpu-architecture=compute_86", false),
            80..=85 => (80, "--gpu-architecture=compute_80", false),
            75..=79 => (75, "--gpu-architecture=compute_75", false),
            _ => (70, "--gpu-architecture=compute_70", false),
        };

        let target_profile = GpuArchProfile::from_cuda_sm((sm_arch / 10) as u16, (sm_arch % 10) as u16);
        // If toolkit clamped SM90+ to a generic or older target (without the exact arch 'a' suffix),
        // downgrade effective FA cleanly to Fa2WarpMma so wgmma/tcgen05/sm120a-only paths stay off.
        let effective_fa = if clamped && sm_arch >= 90 {
            FlashAttentionVersion::Fa2WarpMma
        } else {
            target_profile.preferred_fa
        };

        NvrtcTargetResolution {
            requested_sm: sm_arch,
            resolved_sm,
            arch_flag,
            clamped_by_toolkit: clamped,
            effective_fa,
        }
    }
}

/// Non-zero device memory address (`NonZeroU64`), physically excluding `0` (NULL) at the type level.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceAddr(core::num::NonZeroU64);

impl DeviceAddr {
    /// Wraps a raw device address, returning `None` if `raw == 0` (NULL).
    #[inline]
    pub const fn new(raw: u64) -> Option<Self> {
        match core::num::NonZeroU64::new(raw) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    /// Returns the underlying guaranteed non-zero `u64` address.
    #[inline]
    pub const fn get(self) -> u64 {
        self.0.get()
    }

    /// Checked byte-offset addition that rejects overflow.
    #[inline]
    pub const fn checked_add(self, offset: u64) -> Option<Self> {
        match self.0.get().checked_add(offset) {
            Some(v) => Self::new(v),
            None => None,
        }
    }
}

impl core::fmt::Display for DeviceAddr {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "0x{:016x}", self.0.get())
    }
}

/// Structurally non-null backing representation for a hardware buffer.
///
/// Eliminates the `0`-address NULL sentinel by construction: zero-byte buffers have no address
/// field at all (`Empty`), while non-empty buffers carry both a guaranteed non-zero [`DeviceAddr`]
/// and a guaranteed non-zero byte length (`NonZeroUsize`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceBacking {
    /// Zero-byte buffer with no backing device address.
    Empty,
    /// Non-empty buffer backed by a guaranteed non-zero device address and non-zero byte length.
    Allocated {
        addr: DeviceAddr,
        len: core::num::NonZeroUsize,
    },
}

impl DeviceBacking {
    /// Constructs a validated `DeviceBacking` from a raw pointer integer and byte length.
    /// Returns `Err(HalError::NullPointer)` if `byte_len > 0` while `raw_ptr == 0`.
    #[inline]
    pub const fn from_raw(
        raw_ptr: u64,
        byte_len: usize,
        op: &'static str,
    ) -> HalResult<Self> {
        match core::num::NonZeroUsize::new(byte_len) {
            None => Ok(Self::Empty),
            Some(len) => match DeviceAddr::new(raw_ptr) {
                Some(addr) => Ok(Self::Allocated { addr, len }),
                None => Err(HalError::NullPointer { op }),
            },
        }
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    #[inline]
    pub const fn byte_len(&self) -> usize {
        match *self {
            Self::Empty => 0,
            Self::Allocated { len, .. } => len.get(),
        }
    }

    #[inline]
    pub const fn addr(&self) -> Option<DeviceAddr> {
        match *self {
            Self::Empty => None,
            Self::Allocated { addr, .. } => Some(addr),
        }
    }

    /// Requires a non-empty, non-null allocation, failing with `HalError::NullPointer` if empty.
    #[inline]
    pub const fn require_allocated(
        &self,
        op: &'static str,
    ) -> HalResult<(DeviceAddr, core::num::NonZeroUsize)> {
        match *self {
            Self::Allocated { addr, len } => Ok((addr, len)),
            Self::Empty => Err(HalError::NullPointer { op }),
        }
    }
}
