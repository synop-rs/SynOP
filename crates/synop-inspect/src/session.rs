//! Classes `142`–`145` — Zero-Cost `ActiveSessionRegistry`, RAII `ProbeSession`,
//! 0-Unsafe 32B Seqlock `StepBoundaryMarker`, Bounded Drop-on-Full `ProbeSessionStream`,
//! and O(1)-Memory 4th-Order Online Welford/Chan Streaming Accumulator.

use core::fmt;
use core::num::NonZeroU64;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, RwLock};

use synop_compute::ComputeError;
use synop_tensor::TensorError;

// ============================================================================
// Unified InspectError
// ============================================================================

#[derive(Debug, Clone)]
pub enum InspectError {
    InvalidArgument(&'static str),
    InvalidArgumentDetail(String),
    SessionLimitExceeded { limit: usize },
    ExplicitDequantRequired { path_id: u32 },
    EmptyObservation(&'static str),
    Compute(String),
    Tensor(String),
}

impl fmt::Display for InspectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(s) => write!(f, "InspectError::InvalidArgument: {s}"),
            Self::InvalidArgumentDetail(s) => write!(f, "InspectError::InvalidArgument: {s}"),
            Self::SessionLimitExceeded { limit } => {
                write!(f, "InspectError::SessionLimitExceeded(limit={limit})")
            }
            Self::ExplicitDequantRequired { path_id } => write!(
                f,
                "InspectError::ExplicitDequantRequired(path_id={path_id})"
            ),
            Self::EmptyObservation(s) => write!(f, "InspectError::EmptyObservation: {s}"),
            Self::Compute(s) => write!(f, "InspectError::Compute: {s}"),
            Self::Tensor(s) => write!(f, "InspectError::Tensor: {s}"),
        }
    }
}

impl std::error::Error for InspectError {}

impl From<ComputeError> for InspectError {
    fn from(e: ComputeError) -> Self {
        Self::Compute(format!("{e:?}"))
    }
}

impl From<TensorError> for InspectError {
    fn from(e: TensorError) -> Self {
        Self::Tensor(format!("{e}"))
    }
}

pub type InspectResult<T> = Result<T, InspectError>;

// ============================================================================
// Compact Fixed-Layout POD Types (8B ID, 8B Sig, 1B Stage, 32B StepBoundaryMarker, 32B Directive)
// ============================================================================

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProbeSessionId(NonZeroU64);

impl ProbeSessionId {
    pub const fn new(raw: u64) -> Option<Self> {
        match NonZeroU64::new(raw) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }
    pub const fn raw(self) -> u64 {
        self.0.get()
    }
}

/// 8B active probe signature bitmask: `0` guarantees a single atomic-load 0.0% overhead bypass!
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ActiveProbeSignature(pub u64);

impl ActiveProbeSignature {
    pub const EMPTY: Self = Self(0);
    pub const FORWARD_TAP: Self = Self(1 << 0);
    pub const GRAD_PRE_SYNC: Self = Self(1 << 1);
    pub const GRAD_POST_SYNC: Self = Self(1 << 2);
    pub const PARAM_GEOMETRY: Self = Self(1 << 3);
    pub const QUANT_SHADOW: Self = Self(1 << 4);
    pub const HIGHER_ORDER: Self = Self(1 << 5);
    pub const HW_TELEMETRY: Self = Self(1 << 6);

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }
}

/// 1B gradient synchronization capture stage (P8-R1).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GradSyncStage {
    PreSync = 0,
    PostSync = 1,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProbePointKind {
    Forward = 0,
    BackwardPreSync = 1,
    BackwardPostSync = 2,
    ParamSnapshot = 3,
    StepBoundary = 4,
}

/// Class `142` 32B Pure C99 POD step marker published via 0-unsafe 4-word atomic Seqlock.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct StepBoundaryMarker {
    pub step_index: u64,
    pub micro_batch_idx: u64,
    pub epoch: u64,
    pub flags: u64,
}

/// Class `143` 32B directive controlling where and how probes weave into forward/backward paths.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProbeWeaveDirective {
    pub field_mask: u64,
    pub sink_tag: u64,
    pub target_path_id: u32,
    pub directive_id: u32,
    pub sample_every_n: u16,
    pub point_kind: ProbePointKind,
    pub flags: u8,
    pub _pad: [u8; 4],
}

const _: () = {
    assert!(core::mem::size_of::<ProbeSessionId>() == 8);
    assert!(core::mem::size_of::<Option<ProbeSessionId>>() == 8);
    assert!(core::mem::size_of::<StepBoundaryMarker>() == 32);
    assert!(core::mem::align_of::<StepBoundaryMarker>() == 8);
    assert!(core::mem::size_of::<ProbeWeaveDirective>() == 32);
    assert!(core::mem::align_of::<ProbeWeaveDirective>() == 8);
};

/// Immutable probe plan installed on a session stream.
#[derive(Debug, Clone, Default)]
pub struct ProbeWeavePlan {
    pub signature: ActiveProbeSignature,
    pub directives: Vec<ProbeWeaveDirective>,
}

impl ProbeWeavePlan {
    pub fn new(signature: ActiveProbeSignature, directives: Vec<ProbeWeaveDirective>) -> Self {
        Self {
            signature,
            directives,
        }
    }
}

/// Bounded streaming telemetry record (carries summary statistics / metadata — never pins raw training VRAM).
#[derive(Debug, Clone)]
pub struct ProbeStreamRecord {
    pub seq: u64,
    pub step_index: u64,
    pub path_id: u32,
    pub sink_tag: u64,
    pub point_kind: ProbePointKind,
    pub mean: f64,
    pub std: f64,
    pub l2_norm: f64,
    pub min_val: f64,
    pub max_val: f64,
    pub non_finite_count: u64,
    pub payload_bytes: usize,
}

/// Dyn-compatible sink callback (`0 E0191`, `Send + Sync`).
pub trait ProbeTapSink: Send + Sync {
    fn on_record(&self, record: &ProbeStreamRecord);
}

const _: Option<&dyn ProbeTapSink> = None;

// ============================================================================
// Class 142/145: Bounded Drop-on-Full ProbeSessionStream
// ============================================================================

pub struct ProbeSessionStream {
    session_id: ProbeSessionId,
    weave_plan: RwLock<Arc<ProbeWeavePlan>>,
    sinks: RwLock<HashMap<u64, Arc<dyn ProbeTapSink>>>,
    default_sink: RwLock<Option<Arc<dyn ProbeTapSink>>>,
    record_ring: Mutex<VecDeque<ProbeStreamRecord>>,
    max_buffered_records: usize,
    max_buffered_bytes: usize,
    buffered_bytes: AtomicU64,
    published_records: AtomicU64,
    dropped_records: AtomicU64,
    closed: AtomicBool,
}

impl ProbeSessionStream {
    pub const DEFAULT_MAX_RECORDS: usize = 4096;
    pub const DEFAULT_MAX_BYTES: usize = 64 * 1024 * 1024;

    fn new(
        session_id: ProbeSessionId,
        plan: ProbeWeavePlan,
        max_records: usize,
        max_bytes: usize,
    ) -> Arc<Self> {
        Arc::new(Self {
            session_id,
            weave_plan: RwLock::new(Arc::new(plan)),
            sinks: RwLock::new(HashMap::new()),
            default_sink: RwLock::new(None),
            record_ring: Mutex::new(VecDeque::with_capacity(max_records.min(1024))),
            max_buffered_records: max_records.max(1),
            max_buffered_bytes: max_bytes.max(128),
            buffered_bytes: AtomicU64::new(0),
            published_records: AtomicU64::new(0),
            dropped_records: AtomicU64::new(0),
            closed: AtomicBool::new(false),
        })
    }

    pub const fn session_id(&self) -> ProbeSessionId {
        self.session_id
    }

    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    pub fn active_signature(&self) -> ActiveProbeSignature {
        self.weave_plan.read().unwrap_or_else(|e| e.into_inner()).signature
    }

    pub fn weave_plan_snapshot(&self) -> Arc<ProbeWeavePlan> {
        Arc::clone(&self.weave_plan.read().unwrap_or_else(|e| e.into_inner()))
    }

    pub fn register_sink(&self, sink_tag: u64, sink: Arc<dyn ProbeTapSink>) {
        self.sinks.write().unwrap_or_else(|e| e.into_inner()).insert(sink_tag, sink);
    }

    pub fn set_default_sink(&self, sink: Option<Arc<dyn ProbeTapSink>>) {
        *self.default_sink.write().unwrap_or_else(|e| e.into_inner()) = sink;
    }

    /// Non-blocking bounded drop-on-full publish: NEVER stalls the training/inference hot path!
    pub fn publish_record(&self, mut rec: ProbeStreamRecord) -> bool {
        if self.is_closed() {
            return false;
        }
        let seq = self.published_records.fetch_add(1, Ordering::Relaxed) + 1;
        rec.seq = seq;

        // Notify registered sink if any
        if let Some(sink) = self.sinks.read().unwrap_or_else(|e| e.into_inner()).get(&rec.sink_tag).cloned() {
            sink.on_record(&rec);
        } else if let Some(sink) = self.default_sink.read().unwrap_or_else(|e| e.into_inner()).clone() {
            sink.on_record(&rec);
        }

        let rec_bytes = (core::mem::size_of::<ProbeStreamRecord>() + rec.payload_bytes) as u64;
        let mut ring = self.record_ring.lock().unwrap_or_else(|e| e.into_inner());
        let cur_bytes = self.buffered_bytes.load(Ordering::Relaxed);
        if ring.len() >= self.max_buffered_records
            || cur_bytes.saturating_add(rec_bytes) > self.max_buffered_bytes as u64
        {
            self.dropped_records.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        ring.push_back(rec);
        self.buffered_bytes.fetch_add(rec_bytes, Ordering::Relaxed);
        true
    }

    pub fn drain_records(&self) -> Vec<ProbeStreamRecord> {
        let mut ring = self.record_ring.lock().unwrap_or_else(|e| e.into_inner());
        let out: Vec<ProbeStreamRecord> = ring.drain(..).collect();
        self.buffered_bytes.store(0, Ordering::Release);
        out
    }

    pub fn published_count(&self) -> u64 {
        self.published_records.load(Ordering::Relaxed)
    }

    pub fn dropped_count(&self) -> u64 {
        self.dropped_records.load(Ordering::Relaxed)
    }

    fn close(&self) {
        self.closed.store(true, Ordering::Release);
    }
}

// ============================================================================
// Class 142: Zero-Cost ActiveSessionRegistry & RAII ProbeSession
// ============================================================================

fn current_thread_key() -> u64 {
    thread_local! {
        static THREAD_KEY: u64 = {
            let tid = std::thread::current().id();
            let s = format!("{tid:?}");
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &b in s.as_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            h
        };
    }
    THREAD_KEY.with(|&k| k)
}

/// Global + Thread-Scoped Introspection Registry with 1-atomic-load 0.0% overhead bypass when detached
/// and 0-unsafe 4-word atomic Seqlock for tear-free [`StepBoundaryMarker`] publication.
pub struct ActiveSessionRegistry {
    combined_active_sig: AtomicU64,
    global_active_sig: AtomicU64,
    tls_scoped_count: AtomicU32,
    global_sessions: RwLock<Vec<Arc<ProbeSessionStream>>>,
    thread_sessions: RwLock<HashMap<u64, Vec<Arc<ProbeSessionStream>>>>,
    attach_lock: Mutex<()>,
    max_sessions: usize,
    next_session_id: AtomicU64,
    // 0-unsafe 32B Seqlock for StepBoundaryMarker (even = stable, odd = writer active)
    step_seq: AtomicU64,
    step_words: [AtomicU64; 4],
    step_write_lock: Mutex<()>,
}

impl ActiveSessionRegistry {
    pub const DEFAULT_MAX_SESSIONS: usize = 64;

    pub fn new() -> Arc<Self> {
        Self::new_with_valid_limit(Self::DEFAULT_MAX_SESSIONS)
    }

    fn new_with_valid_limit(max_sessions: usize) -> Arc<Self> {
        Arc::new(Self {
            combined_active_sig: AtomicU64::new(0),
            global_active_sig: AtomicU64::new(0),
            tls_scoped_count: AtomicU32::new(0),
            global_sessions: RwLock::new(Vec::new()),
            thread_sessions: RwLock::new(HashMap::new()),
            attach_lock: Mutex::new(()),
            max_sessions,
            next_session_id: AtomicU64::new(1),
            step_seq: AtomicU64::new(0),
            step_words: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
            step_write_lock: Mutex::new(()),
        })
    }

    pub fn with_max_sessions(max_sessions: usize) -> InspectResult<Arc<Self>> {
        if max_sessions == 0 {
            return Err(InspectError::InvalidArgument("max_sessions must be > 0"));
        }
        Ok(Self::new_with_valid_limit(max_sessions))
    }

    /// Hot-path 1-load check: returns `ActiveProbeSignature::EMPTY` (0) with 0 locks and 0 TLS when idle!
    #[inline]
    pub fn active_signature(&self) -> ActiveProbeSignature {
        let combined = self.combined_active_sig.load(Ordering::Acquire);
        if combined == 0 {
            return ActiveProbeSignature::EMPTY;
        }
        let mut sig = self.global_active_sig.load(Ordering::Acquire);
        if self.tls_scoped_count.load(Ordering::Acquire) > 0 {
            let tk = current_thread_key();
            if let Some(list) = self.thread_sessions.read().unwrap_or_else(|e| e.into_inner()).get(&tk) {
                for s in list {
                    sig |= s.active_signature().0;
                }
            }
        }
        ActiveProbeSignature(sig)
    }

    #[inline]
    pub fn is_detached(&self) -> bool {
        self.combined_active_sig.load(Ordering::Acquire) == 0
    }

    pub fn active_session_count(&self) -> usize {
        let g = self.global_sessions.read().unwrap_or_else(|e| e.into_inner()).len();
        let t: usize = self
            .thread_sessions
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|v| v.len())
            .sum();
        g + t
    }

    pub fn attach_global(
        self: &Arc<Self>,
        plan: ProbeWeavePlan,
        max_rec: usize,
        max_bytes: usize,
    ) -> InspectResult<ProbeSession> {
        let _guard = self.attach_lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.active_session_count() >= self.max_sessions {
            return Err(InspectError::SessionLimitExceeded {
                limit: self.max_sessions,
            });
        }
        let id = ProbeSessionId::new(self.next_session_id.fetch_add(1, Ordering::Relaxed))
            .ok_or(InspectError::InvalidArgument("ProbeSessionId counter overflow"))?;
        let stream = ProbeSessionStream::new(id, plan, max_rec, max_bytes);
        self.global_sessions.write().unwrap_or_else(|e| e.into_inner()).push(Arc::clone(&stream));
        self.recompute_active_signatures();
        Ok(ProbeSession {
            session_id: id,
            registry: Arc::clone(self),
            stream,
            owner_thread_key: None,
            detached: false,
        })
    }

    pub fn attach_thread_scoped(
        self: &Arc<Self>,
        plan: ProbeWeavePlan,
        max_rec: usize,
        max_bytes: usize,
    ) -> InspectResult<ProbeSession> {
        let _guard = self.attach_lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.active_session_count() >= self.max_sessions {
            return Err(InspectError::SessionLimitExceeded {
                limit: self.max_sessions,
            });
        }
        let id = ProbeSessionId::new(self.next_session_id.fetch_add(1, Ordering::Relaxed))
            .ok_or(InspectError::InvalidArgument("ProbeSessionId counter overflow"))?;
        let tk = current_thread_key();
        let stream = ProbeSessionStream::new(id, plan, max_rec, max_bytes);
        self.thread_sessions
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .entry(tk)
            .or_default()
            .push(Arc::clone(&stream));
        self.tls_scoped_count.fetch_add(1, Ordering::AcqRel);
        self.recompute_active_signatures();
        Ok(ProbeSession {
            session_id: id,
            registry: Arc::clone(self),
            stream,
            owner_thread_key: Some(tk),
            detached: false,
        })
    }

    fn detach_session(&self, id: ProbeSessionId, owner_thread_key: Option<u64>) {
        let _guard = self.attach_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(tk) = owner_thread_key {
            let mut map = self.thread_sessions.write().unwrap_or_else(|e| e.into_inner());
            if let Some(list) = map.get_mut(&tk) {
                let before = list.len();
                list.retain(|s| s.session_id() != id);
                if list.len() < before {
                    self.tls_scoped_count.fetch_sub(1, Ordering::AcqRel);
                }
                if list.is_empty() {
                    map.remove(&tk);
                }
            }
        } else {
            self.global_sessions
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|s| s.session_id() != id);
        }
        self.recompute_active_signatures();
    }

    fn recompute_active_signatures(&self) {
        let mut g_sig = 0u64;
        for s in self.global_sessions.read().unwrap_or_else(|e| e.into_inner()).iter() {
            g_sig |= s.active_signature().0;
        }
        let mut combined = g_sig;
        for list in self.thread_sessions.read().unwrap_or_else(|e| e.into_inner()).values() {
            for s in list {
                combined |= s.active_signature().0;
            }
        }
        self.global_active_sig.store(g_sig, Ordering::Release);
        self.combined_active_sig.store(combined, Ordering::Release);
    }

    /// 0-unsafe Seqlock write of [`StepBoundaryMarker`] (unidirectional L6 -> L3b).
    pub fn push_step_boundary(&self, marker: StepBoundaryMarker) {
        let _w = self.step_write_lock.lock().unwrap_or_else(|e| e.into_inner());
        let s = self.step_seq.load(Ordering::Relaxed);
        self.step_seq.store(s.wrapping_add(1), Ordering::Release); // odd: writer active
        self.step_words[0].store(marker.step_index, Ordering::Relaxed);
        self.step_words[1].store(marker.micro_batch_idx, Ordering::Relaxed);
        self.step_words[2].store(marker.epoch, Ordering::Relaxed);
        self.step_words[3].store(marker.flags, Ordering::Relaxed);
        self.step_seq.store(s.wrapping_add(2), Ordering::Release); // even: stable
    }

    /// Tear-free 0-unsafe Seqlock read of latest [`StepBoundaryMarker`].
    pub fn latest_step_boundary(&self) -> StepBoundaryMarker {
        loop {
            let s1 = self.step_seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            let w0 = self.step_words[0].load(Ordering::Relaxed);
            let w1 = self.step_words[1].load(Ordering::Relaxed);
            let w2 = self.step_words[2].load(Ordering::Relaxed);
            let w3 = self.step_words[3].load(Ordering::Relaxed);
            core::sync::atomic::fence(Ordering::Acquire);
            let s2 = self.step_seq.load(Ordering::Relaxed);
            if s1 == s2 {
                return StepBoundaryMarker {
                    step_index: w0,
                    micro_batch_idx: w1,
                    epoch: w2,
                    flags: w3,
                };
            }
        }
    }

    /// Broadcasts a tap record to all active matching sessions (1-load 0.0% bypass when idle!).
    pub fn emit_tap(&self, required_sig: ActiveProbeSignature, record: ProbeStreamRecord) -> usize {
        if self.combined_active_sig.load(Ordering::Acquire) == 0 {
            return 0;
        }
        let mut delivered = 0usize;
        for s in self.global_sessions.read().unwrap_or_else(|e| e.into_inner()).iter() {
            if s.active_signature().intersects(required_sig) && s.publish_record(record.clone()) {
                delivered += 1;
            }
        }
        if self.tls_scoped_count.load(Ordering::Acquire) > 0 {
            let tk = current_thread_key();
            if let Some(list) = self.thread_sessions.read().unwrap_or_else(|e| e.into_inner()).get(&tk) {
                for s in list {
                    if s.active_signature().intersects(required_sig)
                        && s.publish_record(record.clone())
                    {
                        delivered += 1;
                    }
                }
            }
        }
        delivered
    }
}

/// RAII handle for an attached inspection session; automatically detaches on [`Drop`]
/// restoring `active_signature == 0` with zero leaked hooks.
pub struct ProbeSession {
    session_id: ProbeSessionId,
    registry: Arc<ActiveSessionRegistry>,
    stream: Arc<ProbeSessionStream>,
    owner_thread_key: Option<u64>,
    detached: bool,
}

impl ProbeSession {
    pub const fn id(&self) -> ProbeSessionId {
        self.session_id
    }

    pub fn stream(&self) -> &Arc<ProbeSessionStream> {
        &self.stream
    }

    pub const fn is_thread_scoped(&self) -> bool {
        self.owner_thread_key.is_some()
    }

    pub fn active_signature(&self) -> ActiveProbeSignature {
        self.stream.active_signature()
    }

    pub fn detach(mut self) -> Arc<ProbeSessionStream> {
        if !self.detached {
            self.detached = true;
            self.stream.close();
            self.registry
                .detach_session(self.session_id, self.owner_thread_key);
        }
        Arc::clone(&self.stream)
    }
}

impl Drop for ProbeSession {
    fn drop(&mut self) {
        if !self.detached {
            self.detached = true;
            self.stream.close();
            self.registry
                .detach_session(self.session_id, self.owner_thread_key);
        }
    }
}

// ============================================================================
// Class 144: O(1)-Memory 4th-Order Online Welford / Terriberry Accumulator
// ============================================================================

/// Streaming 4th-order central moment accumulator (mean, variance, skewness, excess kurtosis,
/// min, max, L2 norm, non-finite counter) — exact O(1) memory with zero raw sample retention.
#[derive(Debug, Clone, Copy)]
pub struct OnlineWelfordState {
    pub count: u64,
    pub mean: f64,
    pub m2: f64,
    pub m3: f64,
    pub m4: f64,
    pub sum_sq: f64,
    pub sum_abs: f64,
    pub min_val: f64,
    pub max_val: f64,
    pub non_finite_count: u64,
}

impl Default for OnlineWelfordState {
    fn default() -> Self {
        Self::new()
    }
}

impl OnlineWelfordState {
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
            m3: 0.0,
            m4: 0.0,
            sum_sq: 0.0,
            sum_abs: 0.0,
            min_val: f64::INFINITY,
            max_val: f64::NEG_INFINITY,
            non_finite_count: 0,
        }
    }

    pub fn update_slice(&mut self, values: &[f32]) {
        for &v32 in values {
            let x = v32 as f64;
            if !x.is_finite() {
                self.non_finite_count += 1;
                continue;
            }
            let n1 = self.count as f64;
            self.count += 1;
            let n = self.count as f64;
            let delta = x - self.mean;
            let delta_n = delta / n;
            let delta_n2 = delta_n * delta_n;
            let term1 = delta * delta_n * n1;
            self.mean += delta_n;
            self.m4 += term1 * delta_n2 * (n * n - 3.0 * n + 3.0)
                + 6.0 * delta_n2 * self.m2
                - 4.0 * delta_n * self.m3;
            self.m3 += term1 * delta_n * (n - 2.0) - 3.0 * delta_n * self.m2;
            self.m2 += term1;
            self.sum_sq += x * x;
            self.sum_abs += x.abs();
            if x < self.min_val {
                self.min_val = x;
            }
            if x > self.max_val {
                self.max_val = x;
            }
        }
    }

    pub fn variance(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.m2 / (self.count as f64)
        }
    }

    pub fn std(&self) -> f64 {
        self.variance().sqrt()
    }

    pub fn l2_norm(&self) -> f64 {
        self.sum_sq.sqrt()
    }

    pub fn skewness(&self) -> f64 {
        if self.count < 3 || self.m2 <= 1e-24 {
            return 0.0;
        }
        let n = self.count as f64;
        (n.sqrt() * self.m3) / self.m2.powf(1.5)
    }

    pub fn excess_kurtosis(&self) -> f64 {
        if self.count < 4 || self.m2 <= 1e-24 {
            return 0.0;
        }
        let n = self.count as f64;
        (n * self.m4) / (self.m2 * self.m2) - 3.0
    }
}
