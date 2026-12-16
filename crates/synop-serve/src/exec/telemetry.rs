//! Class 168 — `crates/synop-serve/src/exec/telemetry.rs`:
//! Pure `exec/` leaf (0 imports from `166`/`167`/`169`, 0 L6 imports — INV-5):
//! 256-bucket `LockFreeHdrHistogram`, lock-free Vyukov MPSC `BoundedTelemetryRing`
//! (32B `KvLayerTelemetryRec` with `DropNewest` firewall — INV-4), and `LiveTelemetrySidecar`
//! with 1-load `AtomicBool` fast bypass into Layer 3b `synop_inspect::ProbeSessionStream`.

use core::cell::UnsafeCell;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use synop_dtype::{Philox4x32, PhiloxKey};
use synop_hal::ForkEpochStamp;
use synop_inspect::{ProbePointKind, ProbeSessionStream, ProbeStreamRecord};

use crate::core::sched::{monotonic_now_ns, ServeError, ServeResult};

// ============================================================================
// Exact 32B Pure C99 POD `KvLayerTelemetryRec`
// ============================================================================

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KvLayerTelemetryRec {
    pub req_id_raw: u64,
    pub timestamp_ns: u64,
    pub kv_bw_gbps: f32,
    pub coalesce_ratio: f32,
    pub cq_latency_us: f32,
    pub layer_idx: u16,
    pub record_kind: u8,
    pub flags: u8,
}

impl KvLayerTelemetryRec {
    pub const KIND_KV_LAYER_TRANSFER: u8 = 0;
    pub const KIND_SLO_SAMPLE: u8 = 1;
    pub const KIND_PEER_ABORT: u8 = 2;
    pub const KIND_SPEC_OR_LORA: u8 = 3;

    pub const FLAG_PHILOX_SAMPLED: u8 = 1 << 0;
    pub const FLAG_ANOMALY_CQ: u8 = 1 << 1;
    pub const FLAG_ANOMALY_COALESCE: u8 = 1 << 2;
    pub const FLAG_NVLINK_FAST_PATH: u8 = 1 << 3;

    pub const fn new_kv_layer(
        req_id_raw: u64,
        timestamp_ns: u64,
        kv_bw_gbps: f32,
        coalesce_ratio: f32,
        cq_latency_us: f32,
        layer_idx: u16,
        is_nvlink: bool,
    ) -> Self {
        let flags = if is_nvlink {
            Self::FLAG_NVLINK_FAST_PATH
        } else {
            0
        };
        Self {
            req_id_raw,
            timestamp_ns,
            kv_bw_gbps,
            coalesce_ratio,
            cq_latency_us,
            layer_idx,
            record_kind: Self::KIND_KV_LAYER_TRANSFER,
            flags,
        }
    }

    pub fn to_le_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&self.req_id_raw.to_le_bytes());
        out[8..16].copy_from_slice(&self.timestamp_ns.to_le_bytes());
        out[16..20].copy_from_slice(&self.kv_bw_gbps.to_le_bytes());
        out[20..24].copy_from_slice(&self.coalesce_ratio.to_le_bytes());
        out[24..28].copy_from_slice(&self.cq_latency_us.to_le_bytes());
        out[28..30].copy_from_slice(&self.layer_idx.to_le_bytes());
        out[30] = self.record_kind;
        out[31] = self.flags;
        out
    }
}

const _: () = {
    assert!(core::mem::size_of::<KvLayerTelemetryRec>() == 32);
    assert!(core::mem::align_of::<KvLayerTelemetryRec>() == 8);
};

// ============================================================================
// 256-Bucket `LockFreeHdrHistogram` (0 Mutex, 0 Hot-Path Alloc)
// ============================================================================

/// 256 log-linear atomic buckets (8 linear + 31 octaves x 8 sub-buckets, <= 6.25% rel err up to 4.77h).
pub struct LockFreeHdrHistogram {
    buckets: Box<[AtomicU64; 256]>,
    total_count: AtomicU64,
    sum_us: AtomicU64,
    min_us: AtomicU64,
    max_us: AtomicU64,
}

impl Default for LockFreeHdrHistogram {
    fn default() -> Self {
        Self::new()
    }
}

impl LockFreeHdrHistogram {
    pub const SUB_BUCKET_BITS: u32 = 3;
    pub const SUB_BUCKETS_PER_OCTAVE: usize = 8;
    pub const BUCKET_COUNT: usize = 256;

    pub fn new() -> Self {
        let arr: Box<[AtomicU64; 256]> = Box::new(core::array::from_fn(|_| AtomicU64::new(0)));
        Self {
            buckets: arr,
            total_count: AtomicU64::new(0),
            sum_us: AtomicU64::new(0),
            min_us: AtomicU64::new(u64::MAX),
            max_us: AtomicU64::new(0),
        }
    }

    pub const fn bucket_index(value_us: u64) -> usize {
        if value_us < 8 {
            return value_us as usize;
        }
        let msb = 63 - value_us.leading_zeros();
        let octave = msb - 3;
        if octave >= 31 {
            return 255;
        }
        let sub = ((value_us >> octave) & 0x7) as usize;
        8 + (octave as usize) * 8 + sub
    }

    pub const fn bucket_upper_bound_us(idx: usize) -> u64 {
        if idx < 8 {
            return idx as u64;
        }
        let shifted = idx - 8;
        let octave = (shifted / 8) as u32;
        let sub = (shifted % 8) as u64;
        ((8 + sub + 1) << octave).saturating_sub(1)
    }

    pub fn record_us(&self, latency_us: u64) {
        let idx = Self::bucket_index(latency_us);
        self.buckets[idx].fetch_add(1, Ordering::Relaxed);
        self.total_count.fetch_add(1, Ordering::Relaxed);
        self.sum_us.fetch_add(latency_us, Ordering::Relaxed);
        let mut cur_min = self.min_us.load(Ordering::Relaxed);
        while latency_us < cur_min {
            match self.min_us.compare_exchange_weak(
                cur_min,
                latency_us,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(v) => cur_min = v,
            }
        }
        let mut cur_max = self.max_us.load(Ordering::Relaxed);
        while latency_us > cur_max {
            match self.max_us.compare_exchange_weak(
                cur_max,
                latency_us,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(v) => cur_max = v,
            }
        }
    }

    pub fn count(&self) -> u64 {
        self.total_count.load(Ordering::Relaxed)
    }

    pub fn mean_us(&self) -> f64 {
        let c = self.count();
        if c == 0 {
            0.0
        } else {
            (self.sum_us.load(Ordering::Relaxed) as f64) / (c as f64)
        }
    }

    pub fn min_max_us(&self) -> (u64, u64) {
        let c = self.count();
        if c == 0 {
            (0, 0)
        } else {
            (
                self.min_us.load(Ordering::Relaxed),
                self.max_us.load(Ordering::Relaxed),
            )
        }
    }

    pub fn percentile_us(&self, quantile: f64) -> u64 {
        let total = self.count();
        if total == 0 {
            return 0;
        }
        let q = quantile.clamp(0.0, 1.0);
        let target = ((total as f64) * q).ceil().max(1.0) as u64;
        let mut cum = 0u64;
        for i in 0..256 {
            cum += self.buckets[i].load(Ordering::Relaxed);
            if cum >= target {
                return Self::bucket_upper_bound_us(i);
            }
        }
        Self::bucket_upper_bound_us(255)
    }
}

// ============================================================================
// Vyukov Lock-Free MPSC `BoundedTelemetryRing` + DropNewest Firewall (INV-4)
// ============================================================================

/// Lock-free Vyukov MPSC ring of 32B `KvLayerTelemetryRec`s (DropNewest on overflow = 0.0us stall).
pub struct BoundedTelemetryRing {
    capacity: usize,
    mask: usize,
    slot_seqs: Box<[AtomicU64]>,
    slots: Box<[UnsafeCell<MaybeUninit<KvLayerTelemetryRec>>]>,
    write_tail: AtomicU64,
    consumer_head: Mutex<u64>,
    enqueued_records: AtomicU64,
    dropped_records: AtomicU64,
    last_drop_iter: AtomicU64,
}

// SAFETY: Vyukov bounded MPSC sequence-stamp protocol synchronizes exclusive slot ownership
// between producers (CAS on `write_tail` + Release on `slot_seqs`) and single serialized consumer.
unsafe impl Send for BoundedTelemetryRing {}
// SAFETY: Shared references only access `slots` through the synchronized Vyukov ticket protocol
// and serialize consumer reads via `consumer_head: Mutex<u64>`.
unsafe impl Sync for BoundedTelemetryRing {}

impl BoundedTelemetryRing {
    pub fn new(capacity_pow2: usize) -> ServeResult<Arc<Self>> {
        if capacity_pow2 < 64 || !capacity_pow2.is_power_of_two() {
            return Err(ServeError::TelemetryFailed(
                "BoundedTelemetryRing capacity must be power-of-two >= 64",
            ));
        }
        let slot_seqs: Vec<AtomicU64> = (0..capacity_pow2)
            .map(|i| AtomicU64::new(i as u64))
            .collect();
        let slots: Vec<UnsafeCell<MaybeUninit<KvLayerTelemetryRec>>> = (0..capacity_pow2)
            .map(|_| UnsafeCell::new(MaybeUninit::uninit()))
            .collect();
        Ok(Arc::new(Self {
            capacity: capacity_pow2,
            mask: capacity_pow2 - 1,
            slot_seqs: slot_seqs.into_boxed_slice(),
            slots: slots.into_boxed_slice(),
            write_tail: AtomicU64::new(0),
            consumer_head: Mutex::new(0),
            enqueued_records: AtomicU64::new(0),
            dropped_records: AtomicU64::new(0),
            last_drop_iter: AtomicU64::new(0),
        }))
    }

    /// Wait-free `DropNewest` push: returns `false` immediately if ring is full (0.0us stall).
    pub fn try_push(&self, rec: KvLayerTelemetryRec, current_iter: u64) -> bool {
        loop {
            let pos = self.write_tail.load(Ordering::Relaxed);
            let idx = (pos as usize) & self.mask;
            let seq = self.slot_seqs[idx].load(Ordering::Acquire);
            let diff = (seq as i64).wrapping_sub(pos as i64);
            if diff == 0 {
                if self
                    .write_tail
                    .compare_exchange_weak(pos, pos + 1, Ordering::Relaxed, Ordering::Relaxed)
                    .is_ok()
                {
                    // SAFETY: CAS won exclusive ownership of slot `idx` at ticket `pos`.
                    unsafe {
                        (*self.slots[idx].get()).write(rec);
                    }
                    self.slot_seqs[idx].store(pos + 1, Ordering::Release);
                    self.enqueued_records.fetch_add(1, Ordering::Relaxed);
                    return true;
                }
            } else if diff < 0 {
                // Ring full — DropNewest firewall (INV-4).
                self.dropped_records.fetch_add(1, Ordering::Relaxed);
                self.last_drop_iter.store(current_iter, Ordering::Relaxed);
                return false;
            }
            // Contended producer advancing tail; retry CAS.
        }
    }

    pub fn drain_batch(&self, out: &mut Vec<KvLayerTelemetryRec>, max_batch: usize) -> usize {
        let mut head = self.consumer_head.lock().unwrap_or_else(|e| e.into_inner());
        let mut drained = 0usize;
        while drained < max_batch {
            let pos = *head;
            let idx = (pos as usize) & self.mask;
            let seq = self.slot_seqs[idx].load(Ordering::Acquire);
            let diff = (seq as i64).wrapping_sub((pos + 1) as i64);
            if diff == 0 {
                // SAFETY: producer published `pos + 1` with Release; slot is initialized.
                let val = unsafe { (*self.slots[idx].get()).assume_init_read() };
                self.slot_seqs[idx].store(pos + (self.capacity as u64), Ordering::Release);
                *head = pos + 1;
                out.push(val);
                drained += 1;
            } else {
                break;
            }
        }
        drained
    }

    pub fn dropped_total(&self) -> u64 {
        self.dropped_records.load(Ordering::Relaxed)
    }

    pub fn last_drop_iter(&self) -> u64 {
        self.last_drop_iter.load(Ordering::Relaxed)
    }

    pub fn enqueued_total(&self) -> u64 {
        self.enqueued_records.load(Ordering::Relaxed)
    }

    pub const fn capacity(&self) -> usize {
        self.capacity
    }
}

// ============================================================================
// `TelemetryConfig`, `ServingSloSnapshot` & `LiveTelemetrySidecar`
// ============================================================================

#[derive(Debug, Clone)]
pub struct TelemetryConfig {
    pub ring_capacity_pow2: usize,
    pub sampling_rate_ppm: u32,
    pub anomaly_cq_latency_us: f32,
    pub anomaly_coalesce_floor: f32,
    pub drain_batch_size: usize,
    pub drain_interval_ms: u32,
    pub sample_prng_key: PhiloxKey,
}

impl TelemetryConfig {
    pub const DEFAULT_RING_CAPACITY: usize = 4_096;
    pub const DEFAULT_SAMPLING_RATE_PPM: u32 = 10_000; // 1.0%
    pub const DEFAULT_ANOMALY_CQ_US: f32 = 500.0;
    pub const DEFAULT_ANOMALY_COALESCE_FLOOR: f32 = 0.50;

    pub fn default_with_key(sample_prng_key: PhiloxKey) -> Self {
        Self {
            ring_capacity_pow2: Self::DEFAULT_RING_CAPACITY,
            sampling_rate_ppm: Self::DEFAULT_SAMPLING_RATE_PPM,
            anomaly_cq_latency_us: Self::DEFAULT_ANOMALY_CQ_US,
            anomaly_coalesce_floor: Self::DEFAULT_ANOMALY_COALESCE_FLOOR,
            drain_batch_size: 256,
            drain_interval_ms: 10,
            sample_prng_key,
        }
    }

    pub fn validate(&self) -> ServeResult<()> {
        if self.ring_capacity_pow2 < 64 || !self.ring_capacity_pow2.is_power_of_two() {
            return Err(ServeError::TelemetryFailed(
                "ring_capacity_pow2 must be power-of-two >= 64",
            ));
        }
        if self.sampling_rate_ppm > 1_000_000 {
            return Err(ServeError::TelemetryFailed(
                "sampling_rate_ppm must be <= 1_000_000",
            ));
        }
        if self.drain_batch_size == 0 {
            return Err(ServeError::TelemetryFailed("drain_batch_size must be > 0"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ServingSloSnapshot {
    pub captured_at_ns: u64,
    pub ttft_p50_us: u64,
    pub ttft_p95_us: u64,
    pub ttft_p99_us: u64,
    pub tpot_p50_us: u64,
    pub tpot_p95_us: u64,
    pub tpot_p99_us: u64,
    pub queue_wait_p50_us: u64,
    pub queue_wait_p99_us: u64,
    pub kv_used_pages: u32,
    pub kv_total_pages: u32,
    pub kv_utilization_ratio: f32,
    pub prefix_hit_tokens: u64,
    pub prefix_total_tokens: u64,
    pub prefix_hit_rate: f32,
    pub spec_accepted_tokens: u64,
    pub spec_proposed_tokens: u64,
    pub spec_acceptance_rate: f32,
    pub lora_adapter_swaps_total: u64,
    pub lora_active_adapters: u32,
    pub dkv_mean_bw_gbps: f32,
    pub dkv_mean_coalesce_ratio: f32,
    pub dkv_cq_p99_us: u64,
    pub dkv_peer_aborts_total: u64,
    pub telemetry_dropped_total: u64,
    pub active_requests: u32,
    pub queued_requests: u32,
}

pub struct LiveTelemetrySidecar {
    config: TelemetryConfig,
    sampling_rate_ppm: AtomicU32,
    ring: Arc<BoundedTelemetryRing>,
    ttft_hist: LockFreeHdrHistogram,
    tpot_hist: LockFreeHdrHistogram,
    queue_wait_hist: LockFreeHdrHistogram,
    cq_latency_hist: LockFreeHdrHistogram,
    kv_used_pages: AtomicU32,
    kv_total_pages: AtomicU32,
    prefix_hit_tokens: AtomicU64,
    prefix_total_tokens: AtomicU64,
    spec_accepted_tokens: AtomicU64,
    spec_proposed_tokens: AtomicU64,
    lora_adapter_swaps_total: AtomicU64,
    lora_active_adapters: AtomicU32,
    dkv_peer_aborts_total: AtomicU64,
    dkv_samples_drained: AtomicU64,
    dkv_bw_sum_mbps: AtomicU64,
    dkv_coalesce_sum_ppm: AtomicU64,
    active_requests: AtomicU32,
    queued_requests: AtomicU32,
    inspect_attached: AtomicBool,
    inspect_stream: RwLock<Option<Arc<ProbeSessionStream>>>,
    inspect_sink_tag: AtomicU64,
    #[allow(dead_code)]
    fork_epoch: ForkEpochStamp,
}

impl LiveTelemetrySidecar {
    pub fn new(config: TelemetryConfig) -> ServeResult<Arc<Self>> {
        config.validate()?;
        let ring = BoundedTelemetryRing::new(config.ring_capacity_pow2)?;
        let rate = config.sampling_rate_ppm;
        Ok(Arc::new(Self {
            config,
            sampling_rate_ppm: AtomicU32::new(rate),
            ring,
            ttft_hist: LockFreeHdrHistogram::new(),
            tpot_hist: LockFreeHdrHistogram::new(),
            queue_wait_hist: LockFreeHdrHistogram::new(),
            cq_latency_hist: LockFreeHdrHistogram::new(),
            kv_used_pages: AtomicU32::new(0),
            kv_total_pages: AtomicU32::new(0),
            prefix_hit_tokens: AtomicU64::new(0),
            prefix_total_tokens: AtomicU64::new(0),
            spec_accepted_tokens: AtomicU64::new(0),
            spec_proposed_tokens: AtomicU64::new(0),
            lora_adapter_swaps_total: AtomicU64::new(0),
            lora_active_adapters: AtomicU32::new(0),
            dkv_peer_aborts_total: AtomicU64::new(0),
            dkv_samples_drained: AtomicU64::new(0),
            dkv_bw_sum_mbps: AtomicU64::new(0),
            dkv_coalesce_sum_ppm: AtomicU64::new(0),
            active_requests: AtomicU32::new(0),
            queued_requests: AtomicU32::new(0),
            inspect_attached: AtomicBool::new(false),
            inspect_stream: RwLock::new(None),
            inspect_sink_tag: AtomicU64::new(0),
            fork_epoch: ForkEpochStamp::current(),
        }))
    }

    pub fn should_sample_req(&self, req_id_raw: u64) -> bool {
        let ppm = self.sampling_rate_ppm.load(Ordering::Relaxed);
        if ppm == 0 {
            return false;
        }
        if ppm >= 1_000_000 {
            return true;
        }
        // Unbiased Lemire bounded integer draw in [0, 1_000_000) — zero modulo bias!
        let r = Philox4x32::sample_bounded_u32(
            self.config.sample_prng_key,
            req_id_raw,
            1_000_000,
        );
        r < ppm
    }

    pub fn try_record_kv_layer(&self, mut rec: KvLayerTelemetryRec, current_iter: u64) -> bool {
        let sampled = self.should_sample_req(rec.req_id_raw);
        let anom_cq = rec.cq_latency_us >= self.config.anomaly_cq_latency_us;
        let anom_coal = rec.coalesce_ratio < self.config.anomaly_coalesce_floor;
        if sampled {
            rec.flags |= KvLayerTelemetryRec::FLAG_PHILOX_SAMPLED;
        }
        if anom_cq {
            rec.flags |= KvLayerTelemetryRec::FLAG_ANOMALY_CQ;
        }
        if anom_coal {
            rec.flags |= KvLayerTelemetryRec::FLAG_ANOMALY_COALESCE;
        }
        self.cq_latency_hist
            .record_us(rec.cq_latency_us.max(0.0) as u64);
        if !(sampled || anom_cq || anom_coal) {
            return false;
        }
        self.ring.try_push(rec, current_iter)
    }

    pub fn record_ttft_us(&self, us: u64) {
        self.ttft_hist.record_us(us);
    }

    pub fn record_tpot_us(&self, us: u64) {
        self.tpot_hist.record_us(us);
    }

    pub fn record_queue_wait_us(&self, us: u64) {
        self.queue_wait_hist.record_us(us);
    }

    pub fn record_kv_pages(&self, used: u32, total: u32) {
        self.kv_used_pages.store(used, Ordering::Relaxed);
        self.kv_total_pages.store(total, Ordering::Relaxed);
    }

    pub fn record_prefix_lookup(&self, hit: u64, total: u64) {
        self.prefix_hit_tokens.fetch_add(hit, Ordering::Relaxed);
        self.prefix_total_tokens.fetch_add(total, Ordering::Relaxed);
    }

    pub fn record_spec_verify(&self, acc: u64, prop: u64) {
        self.spec_accepted_tokens.fetch_add(acc, Ordering::Relaxed);
        self.spec_proposed_tokens.fetch_add(prop, Ordering::Relaxed);
    }

    pub fn record_lora_swap(&self, active_adapters: u32) {
        self.lora_adapter_swaps_total.fetch_add(1, Ordering::Relaxed);
        self.lora_active_adapters
            .store(active_adapters, Ordering::Relaxed);
    }

    pub fn record_peer_abort(&self) {
        self.dkv_peer_aborts_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_queue_depth(&self, active: u32, queued: u32) {
        self.active_requests.store(active, Ordering::Relaxed);
        self.queued_requests.store(queued, Ordering::Relaxed);
    }

    pub fn set_sampling_rate_ppm(&self, ppm: u32) -> ServeResult<()> {
        if ppm > 1_000_000 {
            return Err(ServeError::TelemetryFailed(
                "sampling_rate_ppm must be <= 1_000_000",
            ));
        }
        self.sampling_rate_ppm.store(ppm, Ordering::Release);
        Ok(())
    }

    pub fn attach_inspect_stream(&self, stream: Arc<ProbeSessionStream>, sink_tag: u64) {
        self.inspect_sink_tag.store(sink_tag, Ordering::Release);
        *self.inspect_stream.write().unwrap_or_else(|e| e.into_inner()) = Some(stream);
        self.inspect_attached.store(true, Ordering::Release);
    }

    pub fn detach_inspect_stream(&self) -> Option<Arc<ProbeSessionStream>> {
        self.inspect_attached.store(false, Ordering::Release);
        self.inspect_stream.write().unwrap_or_else(|e| e.into_inner()).take()
    }

    /// Drains bounded telemetry ring and optionally forwards summaries to attached Layer 3b
    /// `synop_inspect::ProbeSessionStream` (1-load `Acquire` fast bypass when detached).
    pub fn drain_once_on_inspect_partition(&self, scratch: &mut Vec<KvLayerTelemetryRec>) -> usize {
        scratch.clear();
        let n = self.ring.drain_batch(scratch, self.config.drain_batch_size);
        if n == 0 {
            return 0;
        }
        let mut bw_mbps_sum = 0u64;
        let mut coal_ppm_sum = 0u64;
        for r in scratch.iter() {
            bw_mbps_sum += (r.kv_bw_gbps.max(0.0) * 1000.0) as u64;
            coal_ppm_sum += (r.coalesce_ratio.clamp(0.0, 1.0) * 1_000_000.0) as u64;
        }
        self.dkv_samples_drained
            .fetch_add(n as u64, Ordering::Relaxed);
        self.dkv_bw_sum_mbps
            .fetch_add(bw_mbps_sum, Ordering::Relaxed);
        self.dkv_coalesce_sum_ppm
            .fetch_add(coal_ppm_sum, Ordering::Relaxed);

        // 1-cycle fast bypass when no L3b inspect session is attached!
        if self.inspect_attached.load(Ordering::Acquire) {
            if let Some(stream) = self.inspect_stream.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
                let tag = self.inspect_sink_tag.load(Ordering::Acquire);
                for r in scratch.iter() {
                    let _ = stream.publish_record(ProbeStreamRecord {
                        seq: r.req_id_raw,
                        step_index: r.timestamp_ns,
                        path_id: r.layer_idx as u32,
                        sink_tag: tag,
                        point_kind: ProbePointKind::Forward,
                        mean: r.kv_bw_gbps as f64,
                        std: r.coalesce_ratio as f64,
                        l2_norm: r.cq_latency_us as f64,
                        min_val: 0.0,
                        max_val: r.kv_bw_gbps as f64,
                        non_finite_count: 0,
                        payload_bytes: core::mem::size_of::<KvLayerTelemetryRec>(),
                    });
                }
            }
        }
        n
    }

    pub fn snapshot(&self) -> ServingSloSnapshot {
        let used = self.kv_used_pages.load(Ordering::Relaxed);
        let total = self.kv_total_pages.load(Ordering::Relaxed);
        let kv_util = if total == 0 {
            0.0
        } else {
            (used as f32) / (total as f32)
        };
        let phit = self.prefix_hit_tokens.load(Ordering::Relaxed);
        let ptot = self.prefix_total_tokens.load(Ordering::Relaxed);
        let prate = if ptot == 0 {
            0.0
        } else {
            (phit as f32) / (ptot as f32)
        };
        let sacc = self.spec_accepted_tokens.load(Ordering::Relaxed);
        let sprop = self.spec_proposed_tokens.load(Ordering::Relaxed);
        let srate = if sprop == 0 {
            0.0
        } else {
            (sacc as f32) / (sprop as f32)
        };
        let dkv_n = self.dkv_samples_drained.load(Ordering::Relaxed);
        let dkv_bw = if dkv_n == 0 {
            0.0
        } else {
            (self.dkv_bw_sum_mbps.load(Ordering::Relaxed) as f32) / ((dkv_n as f32) * 1000.0)
        };
        let dkv_coal = if dkv_n == 0 {
            0.0
        } else {
            (self.dkv_coalesce_sum_ppm.load(Ordering::Relaxed) as f32)
                / ((dkv_n as f32) * 1_000_000.0)
        };
        ServingSloSnapshot {
            captured_at_ns: monotonic_now_ns(),
            ttft_p50_us: self.ttft_hist.percentile_us(0.50),
            ttft_p95_us: self.ttft_hist.percentile_us(0.95),
            ttft_p99_us: self.ttft_hist.percentile_us(0.99),
            tpot_p50_us: self.tpot_hist.percentile_us(0.50),
            tpot_p95_us: self.tpot_hist.percentile_us(0.95),
            tpot_p99_us: self.tpot_hist.percentile_us(0.99),
            queue_wait_p50_us: self.queue_wait_hist.percentile_us(0.50),
            queue_wait_p99_us: self.queue_wait_hist.percentile_us(0.99),
            kv_used_pages: used,
            kv_total_pages: total,
            kv_utilization_ratio: kv_util,
            prefix_hit_tokens: phit,
            prefix_total_tokens: ptot,
            prefix_hit_rate: prate,
            spec_accepted_tokens: sacc,
            spec_proposed_tokens: sprop,
            spec_acceptance_rate: srate,
            lora_adapter_swaps_total: self.lora_adapter_swaps_total.load(Ordering::Relaxed),
            lora_active_adapters: self.lora_active_adapters.load(Ordering::Relaxed),
            dkv_mean_bw_gbps: dkv_bw,
            dkv_mean_coalesce_ratio: dkv_coal,
            dkv_cq_p99_us: self.cq_latency_hist.percentile_us(0.99),
            dkv_peer_aborts_total: self.dkv_peer_aborts_total.load(Ordering::Relaxed),
            telemetry_dropped_total: self.ring.dropped_total(),
            active_requests: self.active_requests.load(Ordering::Relaxed),
            queued_requests: self.queued_requests.load(Ordering::Relaxed),
        }
    }

    pub fn ring(&self) -> &Arc<BoundedTelemetryRing> {
        &self.ring
    }

    pub fn config(&self) -> &TelemetryConfig {
        &self.config
    }
}
