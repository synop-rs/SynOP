use core::sync::atomic::{AtomicBool, Ordering};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use synop_hal::HalEventToken;
use crate::core::sched::{AsyncWakeHandle, RequestId, ServeError, ServeResult};

// ============================================================================
// Pure C99 PODs: 48B `TenantSlaPolicy`, 48B `WeightSwapReceipt`, 32B `TokenStreamFrame`
// ============================================================================

/// Exact **48-byte** Pure C99 POD per-tenant SLA & WFQ fairness policy.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TenantSlaPolicy {
    pub tenant_id: u64,
    pub ttft_slo_us: u64,
    pub tpot_slo_us: u64,
    pub max_in_flight_reqs: u32,
    pub max_tokens_per_sec: u32,
    pub max_kv_pages: u32,
    pub fair_share_weight: u16,
    pub priority_tier: u8,
    pub admission_flags: u8,
    pub default_adapter_raw: u32,
    pub _reserved: u32,
}

impl TenantSlaPolicy {
    pub const FLAG_ALLOW_PREEMPT: u8 = 1 << 0;
    pub const FLAG_ALLOW_SPECULATIVE: u8 = 1 << 1;
    pub const FLAG_REJECT_ON_SLO_BREACH: u8 = 1 << 2;

    pub const fn default_policy(tenant_id: u64) -> Self {
        Self {
            tenant_id,
            ttft_slo_us: 0,
            tpot_slo_us: 0,
            max_in_flight_reqs: 64,
            max_tokens_per_sec: 0,
            max_kv_pages: 0,
            fair_share_weight: 100,
            priority_tier: 1,
            admission_flags: Self::FLAG_ALLOW_PREEMPT | Self::FLAG_ALLOW_SPECULATIVE,
            default_adapter_raw: 0,
            _reserved: 0,
        }
    }

    pub fn validate(&self) -> ServeResult<()> {
        if self.max_in_flight_reqs == 0 || self.fair_share_weight == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "TenantSlaPolicy max_in_flight_reqs and fair_share_weight must be > 0",
            });
        }
        Ok(())
    }
}

/// Exact **48-byte** Pure C99 POD weight cutover receipt embedding 24B `HalEventToken`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WeightSwapReceipt {
    pub prev_gen: u64,
    pub active_gen: u64,
    pub drain_fence: HalEventToken,
    pub swapped_binding_count: u32,
    pub swap_kind: u8,
    pub rollback_retained: u8,
    pub stale_mix_count: u8,
    pub _pad: u8,
}

impl WeightSwapReceipt {
    pub const KIND_BASE_WEIGHTS_PUSH: u8 = 0;
    pub const KIND_BASE_WEIGHTS_PULL: u8 = 1;
    pub const KIND_ADAPTER_SLOT: u8 = 2;
    pub const KIND_ROLLBACK: u8 = 3;

    pub const fn new(
        prev_gen: u64,
        active_gen: u64,
        drain_fence: HalEventToken,
        swapped_binding_count: u32,
        swap_kind: u8,
        rollback_retained: bool,
    ) -> Self {
        Self {
            prev_gen,
            active_gen,
            drain_fence,
            swapped_binding_count,
            swap_kind,
            rollback_retained: rollback_retained as u8,
            stale_mix_count: 0,
            _pad: 0,
        }
    }
}

/// Exact **32-byte** Pure C99 wire frame streamed over `ServingTransportPort` (0 HTTP/JSON).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TokenStreamFrame {
    pub req_id_raw: u64,
    pub timestamp_ns: u64,
    pub token_id: u32,
    pub logprob_bits: u32,
    pub seq_pos: u32,
    pub frame_kind: u8,
    pub flags: u8,
    pub finish_or_err_code: u16,
}

impl TokenStreamFrame {
    pub const WIRE_BYTES: usize = 32;
    pub const KIND_TOKEN: u8 = 0;
    pub const KIND_FINISH: u8 = 1;
    pub const KIND_ERROR: u8 = 2;
    pub const KIND_CONTROL_CANCEL: u8 = 7;

    pub const FLAG_HAS_LOGPROB: u8 = 1 << 0;
    pub const FLAG_SPEC_ACCEPTED: u8 = 1 << 1;
    pub const FLAG_SPEC_BONUS: u8 = 1 << 2;
    pub const FLAG_FINAL: u8 = 1 << 3;

    pub fn token(
        req_id: RequestId,
        token_id: u32,
        seq_pos: u32,
        logprob: Option<f32>,
        mut flags: u8,
        timestamp_ns: u64,
        finish_code: u16,
    ) -> Self {
        let lp_bits = match logprob {
            Some(lp) => {
                flags |= Self::FLAG_HAS_LOGPROB;
                lp.to_bits()
            }
            None => 0x7FC0_0000,
        };
        Self {
            req_id_raw: req_id.raw(),
            timestamp_ns,
            token_id,
            logprob_bits: lp_bits,
            seq_pos,
            frame_kind: if (flags & Self::FLAG_FINAL) != 0 {
                Self::KIND_FINISH
            } else {
                Self::KIND_TOKEN
            },
            flags,
            finish_or_err_code: finish_code,
        }
    }

    pub fn logprob(&self) -> Option<f32> {
        if (self.flags & Self::FLAG_HAS_LOGPROB) != 0 {
            Some(f32::from_bits(self.logprob_bits))
        } else {
            None
        }
    }

    pub fn to_le_bytes(self) -> [u8; 32] {
        let mut b = [0u8; 32];
        b[0..8].copy_from_slice(&self.req_id_raw.to_le_bytes());
        b[8..16].copy_from_slice(&self.timestamp_ns.to_le_bytes());
        b[16..20].copy_from_slice(&self.token_id.to_le_bytes());
        b[20..24].copy_from_slice(&self.logprob_bits.to_le_bytes());
        b[24..28].copy_from_slice(&self.seq_pos.to_le_bytes());
        b[28] = self.frame_kind;
        b[29] = self.flags;
        b[30..32].copy_from_slice(&self.finish_or_err_code.to_le_bytes());
        b
    }

    pub fn from_le_bytes(b: &[u8; 32]) -> Self {
        Self {
            req_id_raw: u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            timestamp_ns: u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
            token_id: u32::from_le_bytes([b[16], b[17], b[18], b[19]]),
            logprob_bits: u32::from_le_bytes([b[20], b[21], b[22], b[23]]),
            seq_pos: u32::from_le_bytes([b[24], b[25], b[26], b[27]]),
            frame_kind: b[28],
            flags: b[29],
            finish_or_err_code: u16::from_le_bytes([b[30], b[31]]),
        }
    }
}

const _: () = {
    assert!(core::mem::size_of::<TenantSlaPolicy>() == 48);
    assert!(core::mem::align_of::<TenantSlaPolicy>() == 8);
    assert!(core::mem::size_of::<WeightSwapReceipt>() == 48);
    assert!(core::mem::align_of::<WeightSwapReceipt>() == 8);
    assert!(core::mem::size_of::<TokenStreamFrame>() == 32);
    assert!(core::mem::align_of::<TokenStreamFrame>() == 8);
};

// ============================================================================
// Dyn-Compatible `ServingTransportPort` (`0 E0191`) & `InMemoryFrameTransport`
// ============================================================================

pub trait ServingTransportPort: Send + Sync {
    fn transport_name(&self) -> &'static str;
    fn wake_handle(&self) -> &Arc<AsyncWakeHandle>;
    fn poll_inbound_frames(
        &self,
        out: &mut Vec<TokenStreamFrame>,
        max_frames: usize,
        timeout: Duration,
    ) -> ServeResult<usize>;
    fn push_outbound_frame(&self, frame: &TokenStreamFrame) -> ServeResult<()>;
    fn close_request_stream(&self, req_id: RequestId) -> ServeResult<()>;
    fn shutdown(&self);
}

const _: Option<&dyn ServingTransportPort> = None;

/// Lock-light in-process binary wire transport (`to_le_bytes`/`from_le_bytes` round-trip verified).
pub struct InMemoryFrameTransport {
    wake: Arc<AsyncWakeHandle>,
    inbound: Mutex<VecDeque<[u8; 32]>>,
    outbound: Mutex<VecDeque<[u8; 32]>>,
    closed: AtomicBool,
}

impl Default for InMemoryFrameTransport {
    fn default() -> Self {
        Self {
            wake: Arc::new(AsyncWakeHandle::new()),
            inbound: Mutex::new(VecDeque::new()),
            outbound: Mutex::new(VecDeque::new()),
            closed: AtomicBool::new(false),
        }
    }
}

impl InMemoryFrameTransport {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn inject_inbound(&self, frame: TokenStreamFrame) {
        self.inbound.lock().unwrap_or_else(|e| e.into_inner()).push_back(frame.to_le_bytes());
        self.wake.notify_one();
    }

    pub fn drain_outbound(&self) -> Vec<TokenStreamFrame> {
        self.outbound
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain(..)
            .map(|b| TokenStreamFrame::from_le_bytes(&b))
            .collect()
    }
}

impl ServingTransportPort for InMemoryFrameTransport {
    fn transport_name(&self) -> &'static str {
        "synop.in_memory_wire_32b"
    }

    fn wake_handle(&self) -> &Arc<AsyncWakeHandle> {
        &self.wake
    }

    fn poll_inbound_frames(
        &self,
        out: &mut Vec<TokenStreamFrame>,
        max_frames: usize,
        timeout: Duration,
    ) -> ServeResult<usize> {
        let mut take_fn = || {
            let mut q = self.inbound.lock().unwrap_or_else(|e| e.into_inner());
            let mut n = 0usize;
            while n < max_frames {
                let Some(raw) = q.pop_front() else { break };
                out.push(TokenStreamFrame::from_le_bytes(&raw));
                n += 1;
            }
            n
        };
        let n = take_fn();
        if n > 0 || timeout.is_zero() {
            return Ok(n);
        }
        let _ = self.wake.wait(Some(timeout));
        Ok(take_fn())
    }

    fn push_outbound_frame(&self, frame: &TokenStreamFrame) -> ServeResult<()> {
        if self.closed.load(Ordering::Acquire) {
            return Err(ServeError::TransportFailed("transport closed".to_owned()));
        }
        self.outbound.lock().unwrap_or_else(|e| e.into_inner()).push_back(frame.to_le_bytes());
        Ok(())
    }

    fn close_request_stream(&self, _req_id: RequestId) -> ServeResult<()> {
        Ok(())
    }

    fn shutdown(&self) {
        self.closed.store(true, Ordering::Release);
        self.wake.notify_all();
    }
}
