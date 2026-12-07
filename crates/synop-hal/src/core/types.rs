//! Module `051`: Core Device/Stream/Event IDs, 24B Zero-Pad `HalEventToken`, Capabilities Table & `HalError`.

use core::fmt;
use synop_dtype::ScalarDType;

use crate::pal::{HugePagePolicy, LoaderError, NumaNodeId, PalError};

pub type HalResult<T> = Result<T, HalError>;

/// 4-byte backend device kind tag (`011` SSOT).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DeviceKind {
    Cpu = 1,
    Cuda = 2,
    Rocm = 3,
    Metal = 4,
    Vulkan = 5,
    Tpu = 6,
    Npu = 7,
    Oot = 8,
}

/// 4-byte ordinal device index within a [`DeviceKind`].
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct DeviceId(pub u32);

/// 8-byte C99 ABI handle uniquely identifying a hardware device (`[0..4] kind`, `[4..8] id`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceHandle {
    pub kind: DeviceKind,
    pub id: DeviceId,
}

impl DeviceHandle {
    pub const fn new(kind: DeviceKind, id: u32) -> Self {
        Self {
            kind,
            id: DeviceId(id),
        }
    }

    pub const fn cuda(id: u32) -> Self {
        Self::new(DeviceKind::Cuda, id)
    }

    pub const fn cpu(id: u32) -> Self {
        Self::new(DeviceKind::Cpu, id)
    }
}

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
        self.device.kind as u32 == other.device.kind as u32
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
        self.device.kind as u32 == other.device.kind as u32
            && self.device.id.0 == other.device.id.0
            && self.id.0 == other.id.0
            && self.gen.0 == other.gen.0
    }

    pub const fn same_device(self, other: Self) -> bool {
        self.device.kind as u32 == other.device.kind as u32
            && self.device.id.0 == other.device.id.0
    }

    pub const fn matches_token(self, tok: HalEventToken) -> bool {
        self.device.kind as u32 == tok.device.kind as u32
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

/// 32-byte per-launch execution policy context (`013` SSOT).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExecutionContext {
    pub deterministic: bool,
    pub allow_tf32: bool,
    pub allow_fp8_tensor_core: bool,
    pub allow_tma: bool,
    pub flags: u32,
    pub seed: u64,
    pub workspace_limit_bytes: u64,
    pub _reserved: u64,
}

impl Default for ExecutionContext {
    fn default() -> Self {
        Self {
            deterministic: false,
            allow_tf32: true,
            allow_fp8_tensor_core: true,
            allow_tma: true,
            flags: 0,
            seed: 0,
            workspace_limit_bytes: 0,
            _reserved: 0,
        }
    }
}

/// Compact hardware capability summary (`013` SSOT).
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
            max_cluster_dims: [1, 1, 1],
            max_push_constant_bytes: 256,
            max_buffer_binding_bytes: summary.total_memory_bytes,
            max_in_flight_cmd_buffers: 64,
            numa_node_count: 1,
            async_engine_count: 1,
            supports_fp64: true,
            supports_tma: summary.compute_major >= 9,
            supports_cooperative_matrix: summary.compute_major >= 7,
            supports_vmm_expandable: summary.compute_major >= 6,
            supports_graph_capture: true,
            supports_uma_zero_copy: false,
            supports_symmetric_memory: summary.compute_major >= 9,
            supports_rdma_gpudirect: false,
            supports_stream_mem_ops: true,
            supports_dynamic_fft: false,
            supports_domain_kernels: false,
            supports_p2p_peer_access: false,
        }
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
};
