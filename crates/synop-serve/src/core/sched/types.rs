use core::fmt;
use core::num::NonZeroU64;
use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};
use synop_compute::ComputeError;
use synop_model::ModelError;
use synop_tensor::TensorError;

// ============================================================================
// Compact Fixed-Layout IDs & Enums (161)
// ============================================================================

/// 8-byte non-zero request identifier (`Option<RequestId> == 8B`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RequestId(NonZeroU64);

pub type ReqId = RequestId;

impl RequestId {
    pub const fn new(raw: u64) -> Option<Self> {
        match NonZeroU64::new(raw) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    pub const fn from_nonzero(nz: NonZeroU64) -> Self {
        Self(nz)
    }

    pub const fn raw(self) -> u64 {
        self.0.get()
    }
}

/// 8-byte non-zero sequence identifier (`Option<SeqId> == 8B`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SeqId(NonZeroU64);

impl SeqId {
    pub const fn new(raw: u64) -> Option<Self> {
        match NonZeroU64::new(raw) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    pub const fn from_nonzero(nz: NonZeroU64) -> Self {
        Self(nz)
    }

    pub const fn raw(self) -> u64 {
        self.0.get()
    }
}

/// 1-byte preemption policy tag.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PreemptionPolicy {
    Recompute = 0,
    SwapToHostPinned = 1,
    #[default]
    AdaptiveRecomputeOrSwap = 2,
}

impl PreemptionPolicy {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Recompute),
            1 => Some(Self::SwapToHostPinned),
            2 => Some(Self::AdaptiveRecomputeOrSwap),
            _ => None,
        }
    }

    pub const fn resolve_concrete(
        self,
        computed_tokens: u32,
        swap_threshold_tokens: u32,
        host_swap_pages_avail: u32,
        seq_kv_pages: u32,
    ) -> Self {
        match self {
            Self::Recompute => Self::Recompute,
            Self::SwapToHostPinned => {
                if host_swap_pages_avail >= seq_kv_pages {
                    Self::SwapToHostPinned
                } else {
                    Self::Recompute
                }
            }
            Self::AdaptiveRecomputeOrSwap => {
                if computed_tokens >= swap_threshold_tokens && host_swap_pages_avail >= seq_kv_pages
                {
                    Self::SwapToHostPinned
                } else {
                    Self::Recompute
                }
            }
        }
    }
}

/// 1-byte sequence execution phase.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SeqExecPhase {
    WaitingAdmission = 0,
    WaitingRemoteKv = 1,
    PrefillChunked = 2,
    Decoding = 3,
    SwappedOut = 4,
    Completed = 5,
    Cancelled = 6,
    PeerAbortedReschedule = 7,
}

impl SeqExecPhase {
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Cancelled)
    }

    pub const fn is_active_on_device(self) -> bool {
        matches!(self, Self::PrefillChunked | Self::Decoding)
    }
}

// ============================================================================
// Unified Acyclic Layer 5 Error Enum (`ServeError`, `ServeResult<T>`)
// ============================================================================

#[derive(Debug)]
pub enum ServeError {
    Compute(ComputeError),
    Tensor(TensorError),
    Model(ModelError),
    InvalidConfig { reason: &'static str },
    QueueFull { capacity: usize },
    TenantQuotaExceeded { tenant_id: u32, limit: u32 },
    OverloadRejected { reason: &'static str },
    UnknownRequest(RequestId),
    UnknownSequence(SeqId),
    InvalidPhaseTransition {
        seq_id: SeqId,
        from: SeqExecPhase,
        to: SeqExecPhase,
    },
    RequestCancelled(RequestId),
    RequestTimedOut { req_id: RequestId, elapsed_ns: u64 },
    ForkedChildInvalid { expected_epoch: u64, actual_epoch: u64 },
    KvPoolExhausted { requested: u32, free: u32 },
    PagePinnedByDma { seq_id: SeqId, active_pins: u32 },
    LayerIndexOutOfBounds { layer_idx: u16, total_layers: u16 },
    DuplicateLayerReady { seq_id: SeqId, layer_idx: u16 },
    InvalidKvQuantSpec(&'static str),
    InvalidPageRange(&'static str),
    PrefixIsolationMismatch(&'static str),
    RadixNodeSealedByLease { node_id: u64 },
    StateSlotExhausted { capacity: u32 },
    StateKindMismatch(&'static str),
    SnapshotNotFound { snapshot_id: u64 },
    OnlineGraphOrRecSysFailed(String),
    InvalidSamplingParams(&'static str),
    EmptyVocabAfterMask { seq_id: SeqId },
    GrammarFsmInvalid(&'static str),
    DetokenizerFailed(String),
    PeerTransportAborted {
        peer_id: u32,
        affected_seqs: usize,
        detail: Box<str>,
    },
    DisaggTransferFailed(String),
    SpeculativeFailed(String),
    AdapterDispatchFailed(String),
    TelemetryFailed(&'static str),
    TransportFailed(String),
    WeightSwapFailed(String),
}

pub type ServeResult<T> = Result<T, ServeError>;

impl fmt::Display for ServeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ServeError {}

impl From<ComputeError> for ServeError {
    fn from(e: ComputeError) -> Self {
        Self::Compute(e)
    }
}

impl From<TensorError> for ServeError {
    fn from(e: TensorError) -> Self {
        Self::Tensor(e)
    }
}

impl From<ModelError> for ServeError {
    fn from(e: ModelError) -> Self {
        Self::Model(e)
    }
}

// ============================================================================
// Event-Driven Zero-Sleep Wakeup Handle (0.0ms Condvar Wakeup)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitOutcome {
    Signaled,
    TimedOut,
}

/// Zero-sleep event-driven wakeup primitive used by `EngineCoreQueue`,
/// `ContinuousBatchScheduler`, `DisaggregatedKvTransferPort`, and `AdmissionGovernanceController`.
pub struct AsyncWakeHandle {
    signaled: AtomicBool,
    lock: Mutex<()>,
    cvar: Condvar,
}

impl Default for AsyncWakeHandle {
    fn default() -> Self {
        Self::new()
    }
}

impl AsyncWakeHandle {
    pub fn new() -> Self {
        Self {
            signaled: AtomicBool::new(false),
            lock: Mutex::new(()),
            cvar: Condvar::new(),
        }
    }

    pub fn notify_one(&self) {
        self.signaled.store(true, Ordering::Release);
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.cvar.notify_one();
    }

    pub fn notify_all(&self) {
        self.signaled.store(true, Ordering::Release);
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.cvar.notify_all();
    }

    pub fn wait(&self, timeout: Option<Duration>) -> WaitOutcome {
        if self.signaled.swap(false, Ordering::AcqRel) {
            return WaitOutcome::Signaled;
        }
        let guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.signaled.swap(false, Ordering::AcqRel) {
            return WaitOutcome::Signaled;
        }
        match timeout {
            None => {
                let mut g = guard;
                while !self.signaled.swap(false, Ordering::AcqRel) {
                    g = self.cvar.wait(g).unwrap_or_else(|e| e.into_inner());
                }
                WaitOutcome::Signaled
            }
            Some(dur) => {
                let (_g, res) = self
                    .cvar
                    .wait_timeout(guard, dur)
                    .unwrap_or_else(|e| e.into_inner());
                if self.signaled.swap(false, Ordering::AcqRel) {
                    WaitOutcome::Signaled
                } else if res.timed_out() {
                    WaitOutcome::TimedOut
                } else {
                    WaitOutcome::Signaled
                }
            }
        }
    }
}

/// Process-monotonic nanosecond clock helper.
pub fn monotonic_now_ns() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let start = START.get_or_init(Instant::now);
    start.elapsed().as_nanos() as u64
}
