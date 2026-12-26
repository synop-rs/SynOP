//! Class 166 — `crates/synop-serve/src/exec/disagg.rs`:
//! Disaggregated Prefill-Decode KV Transfer Port (`I_DKV`) with:
//! - Open dyn-compatible `KvTransferBackend` SPI (`0 E0191`) + real `InProcessKvTransferBackend`
//! - Exact 32B `CoalescedPageRun` physical-page run coalescer (`<= 4` spans per WR)
//! - `DisaggConfig` with volatile-zeroized `hmac_key` on `Drop`
//! - Dual-side RAII `PageLeaseGuard` (`DmaRead` / `DmaWrite`) + 64B `SeqLayerReady` CQ delivery
//! - Peer-isolated `handle_peer_abort(peer_id)` (0 blast radius to survivors, 0 leaked pins)
//! - Acyclic `From<DisaggError> for ServeError` (P9-R6).

use core::fmt;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::collections::{HashMap, HashSet};
use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::{StorageFormat, SynopDTypeTag};
use synop_hal::{DeviceHandle, ForkEpochStamp, HalEventToken};

use crate::core::kv::{
    KvCacheManager, PageLeaseGuard, PageLeaseKind, PagedBlockId, PagedKvPool, SeqLayerReady,
};
use crate::core::sched::{
    monotonic_now_ns, AsyncWakeHandle, ContinuousBatchScheduler, RequestId, SeqId, ServeError,
    WaitOutcome,
};
use crate::exec::telemetry::{KvLayerTelemetryRec, LiveTelemetrySidecar};

// ============================================================================
// 1B Tag Enums, 32B `CoalescedPageRun` & `DisaggError`
// ============================================================================

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DisaggRole {
    Prefill = 0,
    Decode = 1,
    Hybrid = 2,
}

impl DisaggRole {
    pub const fn can_send_kv(self) -> bool {
        matches!(self, Self::Prefill | Self::Hybrid)
    }

    pub const fn can_recv_kv(self) -> bool {
        matches!(self, Self::Decode | Self::Hybrid)
    }

    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Prefill),
            1 => Some(Self::Decode),
            2 => Some(Self::Hybrid),
            _ => None,
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvTransportKind {
    RdmaGpudirect = 0,
    NvlinkIpcP2p = 1,
    MnnvlFabric = 2,
    HostStagingFallback = 3,
}

impl KvTransportKind {
    pub const fn is_zero_copy_p2p(self) -> bool {
        matches!(self, Self::NvlinkIpcP2p | Self::MnnvlFabric)
    }

    pub const fn is_rdma(self) -> bool {
        matches!(self, Self::RdmaGpudirect)
    }
}

/// Exact **32-byte** Pure C99 POD contiguous physical page run (`<= 4` spans per SG-WR).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CoalescedPageRun {
    pub local_byte_offset: u64,
    pub remote_byte_offset: u64,
    pub byte_len: u32,
    pub page_count: u32,
    pub start_src_page: u32,
    pub start_dst_page: u32,
}

const _: () = {
    assert!(core::mem::size_of::<DisaggRole>() == 1);
    assert!(core::mem::size_of::<KvTransportKind>() == 1);
    assert!(core::mem::size_of::<CoalescedPageRun>() == 32);
    assert!(core::mem::align_of::<CoalescedPageRun>() == 8);
};

#[derive(Debug)]
pub enum DisaggError {
    InvalidConfig { reason: &'static str },
    RoleMismatch { expected: DisaggRole, actual: DisaggRole },
    PeerNotCached { peer_id: u32 },
    EmptyTransfer { req_id: RequestId },
    PageCountMismatch { req_id: RequestId, src_len: usize, dst_len: usize },
    GrantOutOfBounds { peer_id: u32, offset: u64, len: u64, limit: u64 },
    TransferTimedOut { peer_id: u32, req_id: RequestId, elapsed_ms: u64 },
    TransportAborted { peer_id: u32, released_leases: usize },
    ForkedChildInvalid { expected_epoch: u64, actual_epoch: u64 },
    Backend(String),
    Serve(Box<ServeError>),
}

impl fmt::Display for DisaggError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for DisaggError {}

impl From<ServeError> for DisaggError {
    fn from(e: ServeError) -> Self {
        Self::Serve(Box::new(e))
    }
}

/// Acyclic P9-R6 bridge: `DisaggError -> 161::ServeError` (zero cycle back to `161`).
impl From<DisaggError> for ServeError {
    fn from(e: DisaggError) -> Self {
        match e {
            DisaggError::Serve(inner) => *inner,
            DisaggError::TransportAborted {
                peer_id,
                released_leases,
            } => Self::PeerTransportAborted {
                peer_id,
                affected_seqs: released_leases,
                detail: "disaggregated peer transport aborted".into(),
            },
            other => Self::DisaggTransferFailed(other.to_string()),
        }
    }
}

// ============================================================================
// Open Dyn-Compatible `KvTransferBackend` SPI (`0 E0191`) + In-Process Real Copy
// ============================================================================

/// Open SPI for pluggable KV transfer transports (RDMA GPUDirect, NVLink P2P, or in-process GPU/CPU transfer).
pub trait KvTransferBackend: Send + Sync {
    fn transport_kind(&self) -> KvTransportKind;
    fn submit_runs(
        &self,
        peer_id: u32,
        wr_id: u64,
        runs: &[CoalescedPageRun],
    ) -> Result<HalEventToken, DisaggError>;
    fn poll_completions(&self, out_wr_ids: &mut Vec<u64>) -> Result<usize, DisaggError>;
    fn abort_peer(&self, peer_id: u32) -> Result<usize, DisaggError>;
}

const _: Option<&dyn KvTransferBackend> = None;

/// Real zero-stub in-process KV transfer backend copying actual K/V `DenseTensor` pages
/// between a Prefill `PagedKvPool` and a Decode `PagedKvPool` (CPU or RTX 6000 Ada GPU).
pub struct InProcessKvTransferBackend {
    src_pool: Arc<PagedKvPool>,
    peer_pools: RwLock<HashMap<u32, Arc<PagedKvPool>>>,
    completed_wrs: Mutex<Vec<u64>>,
    pending_peer_wrs: Mutex<HashMap<u32, Vec<u64>>>,
    next_event_id: AtomicU64,
    transport_kind: KvTransportKind,
}

impl InProcessKvTransferBackend {
    pub fn new(src_pool: Arc<PagedKvPool>, transport_kind: KvTransportKind) -> Arc<Self> {
        Arc::new(Self {
            src_pool,
            peer_pools: RwLock::new(HashMap::new()),
            completed_wrs: Mutex::new(Vec::new()),
            pending_peer_wrs: Mutex::new(HashMap::new()),
            next_event_id: AtomicU64::new(1),
            transport_kind,
        })
    }

    pub fn register_peer_pool(&self, peer_id: u32, dst_pool: Arc<PagedKvPool>) {
        self.peer_pools.write().unwrap_or_else(|e| e.into_inner()).insert(peer_id, dst_pool);
    }
}

impl KvTransferBackend for InProcessKvTransferBackend {
    fn transport_kind(&self) -> KvTransportKind {
        self.transport_kind
    }

    fn submit_runs(
        &self,
        peer_id: u32,
        wr_id: u64,
        runs: &[CoalescedPageRun],
    ) -> Result<HalEventToken, DisaggError> {
        let dst_pool = self
            .peer_pools
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&peer_id)
            .cloned()
            .ok_or(DisaggError::PeerNotCached { peer_id })?;
        for run in runs {
            for offset in 0..run.page_count {
                let src_id = PagedBlockId(run.start_src_page + offset);
                let dst_id = PagedBlockId(run.start_dst_page + offset);
                if let Some((k_t, v_t)) = self.src_pool.read_page_kv(src_id)? {
                    dst_pool.write_page_kv(dst_id, k_t, v_t)?;
                }
            }
        }
        self.completed_wrs.lock().unwrap_or_else(|e| e.into_inner()).push(wr_id);
        self.pending_peer_wrs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(peer_id)
            .or_default()
            .push(wr_id);
        let ev = self.next_event_id.fetch_add(1, Ordering::Relaxed);
        Ok(HalEventToken {
            device: dst_pool.device(),
            stream_id: synop_hal::StreamId(0),
            pool_slot: (ev as u32) & 0xFFFF,
            timeline_value: ev,
        })
    }

    fn poll_completions(&self, out_wr_ids: &mut Vec<u64>) -> Result<usize, DisaggError> {
        let mut q = self.completed_wrs.lock().unwrap_or_else(|e| e.into_inner());
        let n = q.len();
        out_wr_ids.extend(q.drain(..));
        Ok(n)
    }

    fn abort_peer(&self, peer_id: u32) -> Result<usize, DisaggError> {
        let flushed = self
            .pending_peer_wrs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&peer_id)
            .map(|v| v.len())
            .unwrap_or(0);
        Ok(flushed)
    }
}

// ============================================================================
// Zero-Dependency Cross-Process/Cross-Node TCP KV Transfer (`SKV1` Wire Protocol)
// ============================================================================

/// Wire protocol magic bytes (`SKV1`).
pub const TCP_KV_MAGIC: [u8; 4] = *b"SKV1";
/// Exact fixed binary header size in bytes (`SKV1`).
pub const TCP_KV_HEADER_BYTES: usize = 100;
/// Optional HMAC-SHA256 authentication tag size in bytes (appended when `TCP_KV_FLAG_AUTH_TAG` is set).
pub const TCP_KV_AUTH_TAG_BYTES: usize = 32;

/// Wire message type: Prefill -> Decode KV page payload transfer.
pub const TCP_KV_MSG_PUT_PAGE: u16 = 1;
/// Wire message type: Decode -> Prefill page write acknowledgement.
pub const TCP_KV_MSG_ACK: u16 = 2;
/// Wire message type: Decode -> Prefill rejection / error response.
pub const TCP_KV_MSG_ERR: u16 = 3;
/// Wire message type: Graceful connection/server shutdown signal.
pub const TCP_KV_MSG_SHUTDOWN: u16 = 4;

/// Wire header flag: a 32-byte HMAC-SHA256 tag immediately follows `[header][k_bytes][v_bytes]`.
pub const TCP_KV_FLAG_AUTH_TAG: u16 = 1 << 0;

/// Defensive per-tensor payload upper bound (256 MiB) preventing corrupted headers from triggering OOM.
const TCP_KV_MAX_TENSOR_BYTES: u32 = 256 * 1024 * 1024;
/// Maximum UTF-8 error reason payload carried inside `TCP_KV_MSG_ERR`.
const TCP_KV_MAX_ERR_BYTES: u32 = 4096;

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 {
            c = if (c & 1) != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            j += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

/// Incremental IEEE 802.3 CRC-32 (`0xEDB88320` reflected polynomial), zero external crates.
#[inline]
pub fn ieee_crc32_update(crc: u32, data: &[u8]) -> u32 {
    let mut c = !crc;
    for &b in data {
        c = CRC32_TABLE[((c ^ (b as u32)) & 0xFF) as usize] ^ (c >> 8);
    }
    !c
}

/// Computes standard IEEE 802.3 CRC-32 (`0xEDB88320`) over `data`.
#[inline]
pub fn ieee_crc32(data: &[u8]) -> u32 {
    ieee_crc32_update(0, data)
}

/// Minimal zero-dependency FIPS 180-4 SHA-256 hasher used exclusively for optional HMAC-SHA256 frame authentication.
struct Sha256State {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256State {
    const H0: [u32; 8] = [
        0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
        0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
    ];
    const K: [u32; 64] = [
        0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
        0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
        0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
        0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7, 0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
        0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
        0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
        0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
        0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
    ];

    fn new() -> Self {
        Self {
            h: Self::H0,
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    fn compress(h: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, chunk) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for (i, &wi) in w.iter().enumerate() {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64).wrapping_mul(8));
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.h, &block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            Self::compress(&mut self.h, &block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            Self::compress(&mut self.h, &block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&self.total_bits.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.h, &block);
        let mut out = [0u8; 32];
        for (i, &word) in self.h.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

/// Standard RFC 2104 HMAC-SHA256 over a multi-part wire frame (`header || k_bytes || v_bytes`).
fn hmac_sha256_frame(key: &[u8; 32], hdr: &[u8; TCP_KV_HEADER_BYTES], k_bytes: &[u8], v_bytes: &[u8]) -> [u8; 32] {
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5Cu8; 64];
    for i in 0..32 {
        ipad[i] ^= key[i];
        opad[i] ^= key[i];
    }
    let mut inner = Sha256State::new();
    inner.update(&ipad);
    inner.update(hdr);
    inner.update(k_bytes);
    inner.update(v_bytes);
    let inner_digest = inner.finalize();

    let mut outer = Sha256State::new();
    outer.update(&opad);
    outer.update(&inner_digest);
    outer.finalize()
}

#[inline]
fn constant_time_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

fn zeroize_key_material(key: &mut [u8; 32]) {
    for b in key.iter_mut() {
        // SAFETY: `b` is a valid mutable reference inside `key`.
        unsafe { core::ptr::write_volatile(b, 0) };
    }
    core::sync::atomic::fence(Ordering::SeqCst);
}

/// Decoded 100-byte `SKV1` binary wire frame header for cross-process/cross-node TCP KV transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TcpKvFrameHeader {
    pub magic: [u8; 4],
    pub flags: u16,
    pub msg_type: u16,
    pub wr_id: u64,
    pub dst_page_id: u32,
    pub k_dtype: u8,
    pub v_dtype: u8,
    pub k_rank: u8,
    pub v_rank: u8,
    pub k_dims: [u64; 4],
    pub v_dims: [u64; 4],
    pub k_byte_len: u32,
    pub v_byte_len: u32,
    pub crc32_checksum: u32,
}

impl TcpKvFrameHeader {
    pub fn encode(&self) -> [u8; TCP_KV_HEADER_BYTES] {
        let mut buf = [0u8; TCP_KV_HEADER_BYTES];
        buf[0..4].copy_from_slice(&self.magic);
        buf[4..6].copy_from_slice(&self.flags.to_le_bytes());
        buf[6..8].copy_from_slice(&self.msg_type.to_le_bytes());
        buf[8..16].copy_from_slice(&self.wr_id.to_le_bytes());
        buf[16..20].copy_from_slice(&self.dst_page_id.to_le_bytes());
        buf[20] = self.k_dtype;
        buf[21] = self.v_dtype;
        buf[22] = self.k_rank;
        buf[23] = self.v_rank;
        for (i, dim) in self.k_dims.iter().enumerate() {
            let off = 24 + i * 8;
            buf[off..off + 8].copy_from_slice(&dim.to_le_bytes());
        }
        for (i, dim) in self.v_dims.iter().enumerate() {
            let off = 56 + i * 8;
            buf[off..off + 8].copy_from_slice(&dim.to_le_bytes());
        }
        buf[88..92].copy_from_slice(&self.k_byte_len.to_le_bytes());
        buf[92..96].copy_from_slice(&self.v_byte_len.to_le_bytes());
        buf[96..100].copy_from_slice(&self.crc32_checksum.to_le_bytes());
        buf
    }

    pub fn decode(buf: &[u8; TCP_KV_HEADER_BYTES]) -> Result<Self, DisaggError> {
        let magic = [buf[0], buf[1], buf[2], buf[3]];
        if magic != TCP_KV_MAGIC {
            return Err(DisaggError::Backend(format!(
                "invalid SKV1 frame magic: {magic:?}"
            )));
        }
        let mut k_dims = [0u64; 4];
        for (i, slot) in k_dims.iter_mut().enumerate() {
            let off = 24 + i * 8;
            *slot = u64::from_le_bytes([
                buf[off], buf[off + 1], buf[off + 2], buf[off + 3],
                buf[off + 4], buf[off + 5], buf[off + 6], buf[off + 7],
            ]);
        }
        let mut v_dims = [0u64; 4];
        for (i, slot) in v_dims.iter_mut().enumerate() {
            let off = 56 + i * 8;
            *slot = u64::from_le_bytes([
                buf[off], buf[off + 1], buf[off + 2], buf[off + 3],
                buf[off + 4], buf[off + 5], buf[off + 6], buf[off + 7],
            ]);
        }
        Ok(Self {
            magic,
            flags: u16::from_le_bytes([buf[4], buf[5]]),
            msg_type: u16::from_le_bytes([buf[6], buf[7]]),
            wr_id: u64::from_le_bytes([
                buf[8], buf[9], buf[10], buf[11], buf[12], buf[13], buf[14], buf[15],
            ]),
            dst_page_id: u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]),
            k_dtype: buf[20],
            v_dtype: buf[21],
            k_rank: buf[22],
            v_rank: buf[23],
            k_dims,
            v_dims,
            k_byte_len: u32::from_le_bytes([buf[88], buf[89], buf[90], buf[91]]),
            v_byte_len: u32::from_le_bytes([buf[92], buf[93], buf[94], buf[95]]),
            crc32_checksum: u32::from_le_bytes([buf[96], buf[97], buf[98], buf[99]]),
        })
    }

    pub fn compute_crc32(&self, k_bytes: &[u8], v_bytes: &[u8]) -> u32 {
        let raw = self.encode();
        let c = ieee_crc32_update(0, &raw[..96]);
        let c = ieee_crc32_update(c, k_bytes);
        ieee_crc32_update(c, v_bytes)
    }

    fn new_control(msg_type: u16, flags: u16, wr_id: u64, dst_page_id: u32, err_len: u32) -> Self {
        Self {
            magic: TCP_KV_MAGIC,
            flags,
            msg_type,
            wr_id,
            dst_page_id,
            k_dtype: 0,
            v_dtype: 0,
            k_rank: 0,
            v_rank: 0,
            k_dims: [0; 4],
            v_dims: [0; 4],
            k_byte_len: err_len,
            v_byte_len: 0,
            crc32_checksum: 0,
        }
    }
}

/// Atomic telemetry counters shared by [`TcpKvTransferBackend`] (sender) and [`TcpKvTransferServer`] (receiver).
#[derive(Debug, Default)]
pub struct TcpKvTelemetry {
    pub pages_sent: AtomicU64,
    pub bytes_sent: AtomicU64,
    pub pages_received: AtomicU64,
    pub bytes_received: AtomicU64,
    pub checksum_errors: AtomicU64,
    pub auth_errors: AtomicU64,
    pub io_errors: AtomicU64,
}

impl TcpKvTelemetry {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    #[inline]
    pub fn pages_sent(&self) -> u64 {
        self.pages_sent.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn bytes_sent(&self) -> u64 {
        self.bytes_sent.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn pages_received(&self) -> u64 {
        self.pages_received.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn bytes_received(&self) -> u64 {
        self.bytes_received.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn checksum_errors(&self) -> u64 {
        self.checksum_errors.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn auth_errors(&self) -> u64 {
        self.auth_errors.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn io_errors(&self) -> u64 {
        self.io_errors.load(Ordering::Relaxed)
    }
}

fn write_framed_message(
    stream: &mut TcpStream,
    hdr: &TcpKvFrameHeader,
    k_bytes: &[u8],
    v_bytes: &[u8],
    auth_key: Option<&[u8; 32]>,
) -> std::io::Result<()> {
    let mut framed = *hdr;
    if auth_key.is_some() {
        framed.flags |= TCP_KV_FLAG_AUTH_TAG;
    }
    framed.crc32_checksum = framed.compute_crc32(k_bytes, v_bytes);
    let raw_hdr = framed.encode();
    stream.write_all(&raw_hdr)?;
    if !k_bytes.is_empty() {
        stream.write_all(k_bytes)?;
    }
    if !v_bytes.is_empty() {
        stream.write_all(v_bytes)?;
    }
    if let Some(key) = auth_key {
        let tag = hmac_sha256_frame(key, &raw_hdr, k_bytes, v_bytes);
        stream.write_all(&tag)?;
    }
    stream.flush()
}

fn read_exact_with_deadline(
    stream: &mut TcpStream,
    buf: &mut [u8],
    deadline: Instant,
    shutdown_flag: &AtomicBool,
) -> std::io::Result<()> {
    let mut read_total = 0usize;
    while read_total < buf.len() {
        if shutdown_flag.load(Ordering::Acquire) {
            return Err(std::io::Error::new(
                ErrorKind::Interrupted,
                "TCP KV server shutting down",
            ));
        }
        let now = Instant::now();
        if now >= deadline {
            return Err(std::io::Error::new(
                ErrorKind::TimedOut,
                "TCP KV frame read timed out",
            ));
        }
        let rem = deadline.saturating_duration_since(now);
        let slice_timeout = rem.min(Duration::from_millis(50)).max(Duration::from_millis(1));
        let _ = stream.set_read_timeout(Some(slice_timeout));
        match stream.read(&mut buf[read_total..]) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    ErrorKind::UnexpectedEof,
                    "peer closed connection mid-frame",
                ));
            }
            Ok(n) => read_total += n,
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted) => {
                continue;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Reads the next 100B wire header on a Decode-side server connection, returning `Ok(None)` on
/// clean peer EOF or server shutdown without busy-spinning or hanging.
fn read_next_server_header(
    stream: &mut TcpStream,
    io_timeout: Duration,
    shutdown_flag: &AtomicBool,
) -> std::io::Result<Option<[u8; TCP_KV_HEADER_BYTES]>> {
    let mut raw = [0u8; TCP_KV_HEADER_BYTES];
    let poll_timeout = io_timeout.min(Duration::from_millis(50)).max(Duration::from_millis(1));
    loop {
        if shutdown_flag.load(Ordering::Acquire) {
            return Ok(None);
        }
        let _ = stream.set_read_timeout(Some(poll_timeout));
        match stream.read(&mut raw[..1]) {
            Ok(0) => return Ok(None),
            Ok(1) => {
                let deadline = Instant::now() + io_timeout;
                read_exact_with_deadline(stream, &mut raw[1..], deadline, shutdown_flag)?;
                return Ok(Some(raw));
            }
            Ok(_) => unreachable!(),
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted) => {
                continue;
            }
            Err(e) => return Err(e),
        }
    }
}

struct ServerAuthKey(Option<[u8; 32]>);

impl Drop for ServerAuthKey {
    fn drop(&mut self) {
        if let Some(ref mut k) = self.0 {
            zeroize_key_material(k);
        }
    }
}

struct TcpKvServerInner {
    dst_pool: Arc<PagedKvPool>,
    dst_ctx: Arc<ComputeContext>,
    io_timeout: Duration,
    auth_key: ServerAuthKey,
    shutdown_flag: Arc<AtomicBool>,
    telemetry: Arc<TcpKvTelemetry>,
}

/// Decode-side real TCP KV receiver writing verified `SKV1` pages directly into a Decode [`PagedKvPool`].
pub struct TcpKvTransferServer {
    local_addr: SocketAddr,
    shutdown_flag: Arc<AtomicBool>,
    telemetry: Arc<TcpKvTelemetry>,
    listener_thread: Mutex<Option<JoinHandle<()>>>,
    worker_threads: Arc<Mutex<Vec<JoinHandle<()>>>>,
}

impl TcpKvTransferServer {
    /// Binds a Decode-side TCP KV receiver on `bind_addr` (supports `"127.0.0.1:0"` ephemeral ports).
    pub fn bind<A: ToSocketAddrs>(
        bind_addr: A,
        dst_pool: Arc<PagedKvPool>,
        dst_ctx: Arc<ComputeContext>,
        io_timeout: Duration,
    ) -> Result<Self, DisaggError> {
        Self::bind_with_auth(bind_addr, dst_pool, dst_ctx, io_timeout, None)
    }

    /// Binds a Decode-side TCP KV receiver with an optional 32-byte shared-secret HMAC-SHA256 key.
    pub fn bind_with_auth<A: ToSocketAddrs>(
        bind_addr: A,
        dst_pool: Arc<PagedKvPool>,
        dst_ctx: Arc<ComputeContext>,
        io_timeout: Duration,
        auth_key: Option<[u8; 32]>,
    ) -> Result<Self, DisaggError> {
        if io_timeout.is_zero() {
            return Err(DisaggError::InvalidConfig {
                reason: "TcpKvTransferServer io_timeout must be > 0",
            });
        }
        let listener = TcpListener::bind(bind_addr)
            .map_err(|e| DisaggError::Backend(format!("TcpKvTransferServer bind failed: {e}")))?;
        let local_addr = listener
            .local_addr()
            .map_err(|e| DisaggError::Backend(format!("TcpKvTransferServer local_addr failed: {e}")))?;
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let telemetry = TcpKvTelemetry::new();
        let worker_threads: Arc<Mutex<Vec<JoinHandle<()>>>> = Arc::new(Mutex::new(Vec::new()));

        let inner = Arc::new(TcpKvServerInner {
            dst_pool,
            dst_ctx,
            io_timeout,
            auth_key: ServerAuthKey(auth_key),
            shutdown_flag: Arc::clone(&shutdown_flag),
            telemetry: Arc::clone(&telemetry),
        });
        let workers_clone = Arc::clone(&worker_threads);
        let listener_thread = thread::Builder::new()
            .name(format!("synop-tcp-kv-srv-{}", local_addr.port()))
            .spawn(move || {
                Self::accept_loop(listener, inner, workers_clone);
            })
            .map_err(|e| DisaggError::Backend(format!("failed to spawn TcpKvTransferServer thread: {e}")))?;

        Ok(Self {
            local_addr,
            shutdown_flag,
            telemetry,
            listener_thread: Mutex::new(Some(listener_thread)),
            worker_threads,
        })
    }

    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn telemetry(&self) -> &Arc<TcpKvTelemetry> {
        &self.telemetry
    }

    pub fn is_running(&self) -> bool {
        !self.shutdown_flag.load(Ordering::Acquire)
    }

    /// Gracefully stops the listener and joins all active client worker threads (idempotent).
    pub fn shutdown(&self) {
        if !self.shutdown_flag.swap(true, Ordering::AcqRel) {
            let wake_ip = match self.local_addr.ip() {
                IpAddr::V4(ip) if ip.is_unspecified() => IpAddr::V4(Ipv4Addr::LOCALHOST),
                IpAddr::V6(ip) if ip.is_unspecified() => IpAddr::V6(Ipv6Addr::LOCALHOST),
                other => other,
            };
            let wake_addr = SocketAddr::new(wake_ip, self.local_addr.port());
            if let Ok(mut wake_stream) = TcpStream::connect_timeout(&wake_addr, Duration::from_millis(200)) {
                let _ = wake_stream.set_write_timeout(Some(Duration::from_millis(100)));
                let hdr = TcpKvFrameHeader::new_control(TCP_KV_MSG_SHUTDOWN, 0, 0, 0, 0);
                let _ = write_framed_message(&mut wake_stream, &hdr, &[], &[], None);
            }
        }
        if let Some(handle) = self
            .listener_thread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let _ = handle.join();
        }
        let workers: Vec<JoinHandle<()>> = {
            let mut g = self.worker_threads.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *g)
        };
        for w in workers {
            let _ = w.join();
        }
    }

    fn accept_loop(
        listener: TcpListener,
        inner: Arc<TcpKvServerInner>,
        worker_threads: Arc<Mutex<Vec<JoinHandle<()>>>>,
    ) {
        while !inner.shutdown_flag.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((stream, _peer_addr)) => {
                    if inner.shutdown_flag.load(Ordering::Acquire) {
                        let _ = stream.shutdown(Shutdown::Both);
                        break;
                    }
                    let state = Arc::clone(&inner);
                    let spawn_res = thread::Builder::new()
                        .name("synop-tcp-kv-conn".into())
                        .spawn(move || {
                            Self::handle_connection(stream, state);
                        });
                    if let Ok(handle) = spawn_res {
                        let mut g = worker_threads.lock().unwrap_or_else(|e| e.into_inner());
                        g.retain(|h| !h.is_finished());
                        g.push(handle);
                    }
                }
                Err(e) if matches!(e.kind(), ErrorKind::Interrupted | ErrorKind::WouldBlock) => {
                    continue;
                }
                Err(_) => {
                    if !inner.shutdown_flag.load(Ordering::Acquire) {
                        inner.telemetry.io_errors.fetch_add(1, Ordering::Relaxed);
                    }
                    break;
                }
            }
        }
    }

    fn send_err(
        stream: &mut TcpStream,
        wr_id: u64,
        dst_page_id: u32,
        reason: &str,
        auth_key: Option<&[u8; 32]>,
    ) {
        let mut msg = reason.as_bytes();
        if msg.len() > TCP_KV_MAX_ERR_BYTES as usize {
            msg = &msg[..TCP_KV_MAX_ERR_BYTES as usize];
        }
        let hdr = TcpKvFrameHeader::new_control(TCP_KV_MSG_ERR, 0, wr_id, dst_page_id, msg.len() as u32);
        let _ = write_framed_message(stream, &hdr, msg, &[], auth_key);
    }

    fn handle_connection(mut stream: TcpStream, inner: Arc<TcpKvServerInner>) {
        let _ = stream.set_nodelay(true);
        let _ = stream.set_write_timeout(Some(inner.io_timeout));
        let auth_key = inner.auth_key.0.as_ref();

        loop {
            let raw_hdr = match read_next_server_header(&mut stream, inner.io_timeout, &inner.shutdown_flag) {
                Ok(Some(h)) => h,
                Ok(None) => break,
                Err(_) => {
                    if !inner.shutdown_flag.load(Ordering::Acquire) {
                        inner.telemetry.io_errors.fetch_add(1, Ordering::Relaxed);
                    }
                    break;
                }
            };

            let hdr = match TcpKvFrameHeader::decode(&raw_hdr) {
                Ok(h) => h,
                Err(e) => {
                    inner.telemetry.checksum_errors.fetch_add(1, Ordering::Relaxed);
                    Self::send_err(&mut stream, 0, 0, &e.to_string(), auth_key);
                    break;
                }
            };

            if hdr.msg_type == TCP_KV_MSG_SHUTDOWN {
                break;
            }
            if hdr.msg_type != TCP_KV_MSG_PUT_PAGE {
                inner.telemetry.io_errors.fetch_add(1, Ordering::Relaxed);
                Self::send_err(&mut stream, hdr.wr_id, hdr.dst_page_id, "unsupported SKV1 msg_type", auth_key);
                break;
            }
            if hdr.k_byte_len > TCP_KV_MAX_TENSOR_BYTES
                || hdr.v_byte_len > TCP_KV_MAX_TENSOR_BYTES
                || hdr.k_rank > 4
                || hdr.v_rank > 4
            {
                inner.telemetry.io_errors.fetch_add(1, Ordering::Relaxed);
                Self::send_err(&mut stream, hdr.wr_id, hdr.dst_page_id, "frame tensor length or rank out of bounds", auth_key);
                break;
            }

            let deadline = Instant::now() + inner.io_timeout;
            let mut k_bytes = vec![0u8; hdr.k_byte_len as usize];
            let mut v_bytes = vec![0u8; hdr.v_byte_len as usize];
            if !k_bytes.is_empty()
                && read_exact_with_deadline(&mut stream, &mut k_bytes, deadline, &inner.shutdown_flag).is_err()
            {
                inner.telemetry.io_errors.fetch_add(1, Ordering::Relaxed);
                break;
            }
            if !v_bytes.is_empty()
                && read_exact_with_deadline(&mut stream, &mut v_bytes, deadline, &inner.shutdown_flag).is_err()
            {
                inner.telemetry.io_errors.fetch_add(1, Ordering::Relaxed);
                break;
            }

            let has_auth_flag = (hdr.flags & TCP_KV_FLAG_AUTH_TAG) != 0;
            let mut recv_tag = [0u8; TCP_KV_AUTH_TAG_BYTES];
            if has_auth_flag
                && read_exact_with_deadline(&mut stream, &mut recv_tag, deadline, &inner.shutdown_flag).is_err()
            {
                inner.telemetry.io_errors.fetch_add(1, Ordering::Relaxed);
                break;
            }

            match (auth_key, has_auth_flag) {
                (Some(key), true) => {
                    let expected_tag = hmac_sha256_frame(key, &raw_hdr, &k_bytes, &v_bytes);
                    if !constant_time_eq_32(&expected_tag, &recv_tag) {
                        inner.telemetry.auth_errors.fetch_add(1, Ordering::Relaxed);
                        inner.telemetry.checksum_errors.fetch_add(1, Ordering::Relaxed);
                        Self::send_err(&mut stream, hdr.wr_id, hdr.dst_page_id, "HMAC-SHA256 authentication failed", auth_key);
                        break;
                    }
                }
                (Some(_), false) | (None, true) => {
                    inner.telemetry.auth_errors.fetch_add(1, Ordering::Relaxed);
                    Self::send_err(&mut stream, hdr.wr_id, hdr.dst_page_id, "authentication mode mismatch", auth_key);
                    break;
                }
                (None, false) => {}
            }

            // Verify IEEE 802.3 CRC-32 across header metadata + K payload + V payload.
            let calc_crc = hdr.compute_crc32(&k_bytes, &v_bytes);
            if calc_crc != hdr.crc32_checksum {
                inner.telemetry.checksum_errors.fetch_add(1, Ordering::Relaxed);
                Self::send_err(&mut stream, hdr.wr_id, hdr.dst_page_id, "CRC-32 checksum mismatch", auth_key);
                continue;
            }

            match Self::materialize_and_store(&inner, &hdr, &k_bytes, &v_bytes) {
                Ok(()) => {
                    inner.telemetry.pages_received.fetch_add(1, Ordering::Relaxed);
                    inner
                        .telemetry
                        .bytes_received
                        .fetch_add((k_bytes.len() + v_bytes.len()) as u64, Ordering::Relaxed);
                    let ack = TcpKvFrameHeader::new_control(
                        TCP_KV_MSG_ACK,
                        0,
                        hdr.wr_id,
                        hdr.dst_page_id,
                        0,
                    );
                    if write_framed_message(&mut stream, &ack, &[], &[], auth_key).is_err() {
                        inner.telemetry.io_errors.fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                }
                Err(err_msg) => {
                    inner.telemetry.io_errors.fetch_add(1, Ordering::Relaxed);
                    Self::send_err(&mut stream, hdr.wr_id, hdr.dst_page_id, &err_msg, auth_key);
                }
            }
        }
    }

    fn materialize_and_store(
        inner: &TcpKvServerInner,
        hdr: &TcpKvFrameHeader,
        k_bytes: &[u8],
        v_bytes: &[u8],
    ) -> Result<(), String> {
        let k_dt = SynopDTypeTag(hdr.k_dtype as u32)
            .into_scalar_dtype()
            .map_err(|_| format!("unknown k_dtype tag {}", hdr.k_dtype))?;
        let v_dt = SynopDTypeTag(hdr.v_dtype as u32)
            .into_scalar_dtype()
            .map_err(|_| format!("unknown v_dtype tag {}", hdr.v_dtype))?;

        let mut k_dims_i64 = Vec::with_capacity(hdr.k_rank as usize);
        for &d in &hdr.k_dims[..hdr.k_rank as usize] {
            let di = i64::try_from(d).map_err(|_| "k_dim exceeds i64::MAX".to_string())?;
            k_dims_i64.push(di);
        }
        let mut v_dims_i64 = Vec::with_capacity(hdr.v_rank as usize);
        for &d in &hdr.v_dims[..hdr.v_rank as usize] {
            let di = i64::try_from(d).map_err(|_| "v_dim exceeds i64::MAX".to_string())?;
            v_dims_i64.push(di);
        }

        let k_t = DenseTensor::from_raw_bytes(
            &inner.dst_ctx,
            &k_dims_i64,
            StorageFormat::Dense(k_dt),
            k_bytes,
        )
        .map_err(|e| format!("failed to materialize K DenseTensor: {e}"))?;
        let v_t = DenseTensor::from_raw_bytes(
            &inner.dst_ctx,
            &v_dims_i64,
            StorageFormat::Dense(v_dt),
            v_bytes,
        )
        .map_err(|e| format!("failed to materialize V DenseTensor: {e}"))?;

        inner
            .dst_pool
            .write_page_kv(PagedBlockId(hdr.dst_page_id), k_t, v_t)
            .map_err(|e| format!("failed to write KV page {}: {e}", hdr.dst_page_id))
    }
}

impl Drop for TcpKvTransferServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct PooledPeerConn {
    stream: Arc<Mutex<TcpStream>>,
    /// Cloned socket handle enabling instant lock-free `shutdown(Shutdown::Both)` on `abort_peer`.
    abort_handle: TcpStream,
}

/// Prefill-side real cross-process / cross-node TCP KV transfer backend implementing [`KvTransferBackend`].
///
/// Uses persistent per-peer pooled `TcpStream` connections, 100-byte `SKV1` binary framing,
/// IEEE 802.3 CRC-32 integrity verification, optional HMAC-SHA256 shared-secret authentication,
/// bounded read/write timeouts, and lock-free peer-isolated socket abort.
pub struct TcpKvTransferBackend {
    src_pool: Arc<PagedKvPool>,
    src_ctx: Arc<ComputeContext>,
    peers: RwLock<HashMap<u32, SocketAddr>>,
    conn_pool: Mutex<HashMap<u32, PooledPeerConn>>,
    io_timeout: Duration,
    auth_key: Option<[u8; 32]>,
    completed_wrs: Mutex<Vec<u64>>,
    pending_peer_wrs: Mutex<HashMap<u32, Vec<u64>>>,
    aborted_peers: RwLock<HashSet<u32>>,
    next_event_id: AtomicU64,
    telemetry: Arc<TcpKvTelemetry>,
}

impl TcpKvTransferBackend {
    pub fn new(
        src_pool: Arc<PagedKvPool>,
        src_ctx: Arc<ComputeContext>,
        io_timeout: Duration,
    ) -> Arc<Self> {
        Self::new_with_auth(src_pool, src_ctx, io_timeout, None)
    }

    pub fn new_with_auth(
        src_pool: Arc<PagedKvPool>,
        src_ctx: Arc<ComputeContext>,
        io_timeout: Duration,
        auth_key: Option<[u8; 32]>,
    ) -> Arc<Self> {
        let safe_timeout = if io_timeout.is_zero() {
            Duration::from_millis(DisaggConfig::DEFAULT_TRANSFER_TIMEOUT_MS as u64)
        } else {
            io_timeout
        };
        Arc::new(Self {
            src_pool,
            src_ctx,
            peers: RwLock::new(HashMap::new()),
            conn_pool: Mutex::new(HashMap::new()),
            io_timeout: safe_timeout,
            auth_key,
            completed_wrs: Mutex::new(Vec::new()),
            pending_peer_wrs: Mutex::new(HashMap::new()),
            aborted_peers: RwLock::new(HashSet::new()),
            next_event_id: AtomicU64::new(1),
            telemetry: TcpKvTelemetry::new(),
        })
    }

    /// Registers (or updates) a Decode peer's TCP endpoint and clears any prior abort mark for `peer_id`.
    pub fn register_peer_addr(&self, peer_id: u32, addr: SocketAddr) {
        self.peers
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(peer_id, addr);
        self.aborted_peers
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&peer_id);
        if let Some(old) = self
            .conn_pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&peer_id)
        {
            let _ = old.abort_handle.shutdown(Shutdown::Both);
        }
    }

    pub fn is_peer_aborted(&self, peer_id: u32) -> bool {
        self.aborted_peers
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&peer_id)
    }

    pub fn telemetry(&self) -> &Arc<TcpKvTelemetry> {
        &self.telemetry
    }

    fn open_peer_stream(&self, addr: SocketAddr) -> Result<PooledPeerConn, DisaggError> {
        let stream = TcpStream::connect_timeout(&addr, self.io_timeout).map_err(|e| {
            self.telemetry.io_errors.fetch_add(1, Ordering::Relaxed);
            DisaggError::Backend(format!("TCP connect to {addr} failed: {e}"))
        })?;
        let _ = stream.set_nodelay(true);
        stream.set_read_timeout(Some(self.io_timeout)).map_err(|e| {
            DisaggError::Backend(format!("TCP set_read_timeout failed: {e}"))
        })?;
        stream.set_write_timeout(Some(self.io_timeout)).map_err(|e| {
            DisaggError::Backend(format!("TCP set_write_timeout failed: {e}"))
        })?;
        let abort_handle = stream.try_clone().map_err(|e| {
            DisaggError::Backend(format!("TCP stream try_clone failed: {e}"))
        })?;
        Ok(PooledPeerConn {
            stream: Arc::new(Mutex::new(stream)),
            abort_handle,
        })
    }

    fn get_or_connect_peer(
        &self,
        peer_id: u32,
        addr: SocketAddr,
    ) -> Result<(Arc<Mutex<TcpStream>>, bool), DisaggError> {
        if let Some(existing) = self
            .conn_pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&peer_id)
            .map(|e| Arc::clone(&e.stream))
        {
            return Ok((existing, true));
        }
        let opened = self.open_peer_stream(addr)?;
        if self.is_peer_aborted(peer_id) {
            let _ = opened.abort_handle.shutdown(Shutdown::Both);
            return Err(DisaggError::TransportAborted {
                peer_id,
                released_leases: 0,
            });
        }
        let stream_arc = Arc::clone(&opened.stream);
        self.conn_pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(peer_id, opened);
        Ok((stream_arc, false))
    }

    fn evict_peer_conn(&self, peer_id: u32, broken: &Arc<Mutex<TcpStream>>) {
        let mut pool = self.conn_pool.lock().unwrap_or_else(|e| e.into_inner());
        let matches_same = pool
            .get(&peer_id)
            .is_some_and(|e| Arc::ptr_eq(&e.stream, broken));
        if matches_same {
            if let Some(removed) = pool.remove(&peer_id) {
                let _ = removed.abort_handle.shutdown(Shutdown::Both);
            }
        }
    }

    fn encode_tensor_meta(t: &DenseTensor, label: &'static str) -> Result<(u8, u8, [u64; 4]), DisaggError> {
        let Some(dt) = t.storage_format().as_dense() else {
            return Err(DisaggError::Backend(format!(
                "TcpKvTransferBackend requires dense StorageFormat for {label} page tensor"
            )));
        };
        let rank = t.rank();
        if rank > 4 {
            return Err(DisaggError::Backend(format!(
                "TcpKvTransferBackend supports tensor rank <= 4 for {label}, got {rank}"
            )));
        }
        let raw_dims = t.dims();
        let mut dims = [0u64; 4];
        for (i, slot) in dims.iter_mut().enumerate().take(rank) {
            *slot = raw_dims[i] as u64;
        }
        Ok((dt as u8, rank as u8, dims))
    }

    fn send_page_and_await_ack(
        &self,
        stream: &mut TcpStream,
        hdr: &TcpKvFrameHeader,
        k_bytes: &[u8],
        v_bytes: &[u8],
    ) -> Result<(), DisaggError> {
        let auth_key = self.auth_key.as_ref();
        write_framed_message(stream, hdr, k_bytes, v_bytes, auth_key).map_err(|e| {
            self.telemetry.io_errors.fetch_add(1, Ordering::Relaxed);
            DisaggError::Backend(format!("TCP PUT_PAGE write failed: {e}"))
        })?;

        let mut reply_raw = [0u8; TCP_KV_HEADER_BYTES];
        stream.read_exact(&mut reply_raw).map_err(|e| {
            self.telemetry.io_errors.fetch_add(1, Ordering::Relaxed);
            DisaggError::Backend(format!("TCP ACK read failed: {e}"))
        })?;
        let reply = TcpKvFrameHeader::decode(&reply_raw)?;
        let err_payload = if reply.msg_type == TCP_KV_MSG_ERR && reply.k_byte_len > 0 {
            let n = reply.k_byte_len.min(TCP_KV_MAX_ERR_BYTES) as usize;
            let mut buf = vec![0u8; n];
            stream.read_exact(&mut buf).map_err(|e| {
                self.telemetry.io_errors.fetch_add(1, Ordering::Relaxed);
                DisaggError::Backend(format!("TCP ERR reason read failed: {e}"))
            })?;
            buf
        } else {
            Vec::new()
        };

        let reply_has_auth = (reply.flags & TCP_KV_FLAG_AUTH_TAG) != 0;
        let mut reply_tag = [0u8; TCP_KV_AUTH_TAG_BYTES];
        if reply_has_auth {
            stream.read_exact(&mut reply_tag).map_err(|e| {
                self.telemetry.io_errors.fetch_add(1, Ordering::Relaxed);
                DisaggError::Backend(format!("TCP reply auth tag read failed: {e}"))
            })?;
        }
        if let Some(key) = auth_key {
            if !reply_has_auth {
                self.telemetry.auth_errors.fetch_add(1, Ordering::Relaxed);
                return Err(DisaggError::Backend("remote peer reply missing HMAC-SHA256 tag".into()));
            }
            let expected = hmac_sha256_frame(key, &reply_raw, &err_payload, &[]);
            if !constant_time_eq_32(&expected, &reply_tag) {
                self.telemetry.auth_errors.fetch_add(1, Ordering::Relaxed);
                return Err(DisaggError::Backend("remote peer reply HMAC-SHA256 mismatch".into()));
            }
        }
        let expected_crc = reply.compute_crc32(&err_payload, &[]);
        if expected_crc != reply.crc32_checksum {
            self.telemetry.checksum_errors.fetch_add(1, Ordering::Relaxed);
            return Err(DisaggError::Backend("TCP reply CRC-32 mismatch".into()));
        }

        match reply.msg_type {
            TCP_KV_MSG_ACK => {
                if reply.wr_id != hdr.wr_id || reply.dst_page_id != hdr.dst_page_id {
                    return Err(DisaggError::Backend(format!(
                        "TCP ACK mismatch: expected (wr={}, page={}), got (wr={}, page={})",
                        hdr.wr_id, hdr.dst_page_id, reply.wr_id, reply.dst_page_id
                    )));
                }
                Ok(())
            }
            TCP_KV_MSG_ERR => {
                let reason = String::from_utf8_lossy(&err_payload);
                Err(DisaggError::Backend(format!(
                    "remote Decode peer rejected page {} (wr {}): {}",
                    hdr.dst_page_id, hdr.wr_id, reason
                )))
            }
            other => Err(DisaggError::Backend(format!(
                "unexpected SKV1 reply msg_type {other}"
            ))),
        }
    }
}

impl Drop for TcpKvTransferBackend {
    fn drop(&mut self) {
        if let Some(ref mut k) = self.auth_key {
            zeroize_key_material(k);
        }
        let conns: HashMap<u32, PooledPeerConn> = {
            let mut g = self.conn_pool.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *g)
        };
        for (_, entry) in conns {
            let _ = entry.abort_handle.shutdown(Shutdown::Both);
        }
    }
}

impl KvTransferBackend for TcpKvTransferBackend {
    fn transport_kind(&self) -> KvTransportKind {
        KvTransportKind::HostStagingFallback
    }

    fn submit_runs(
        &self,
        peer_id: u32,
        wr_id: u64,
        runs: &[CoalescedPageRun],
    ) -> Result<HalEventToken, DisaggError> {
        if self.is_peer_aborted(peer_id) {
            return Err(DisaggError::TransportAborted {
                peer_id,
                released_leases: 0,
            });
        }
        let addr = self
            .peers
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&peer_id)
            .copied()
            .ok_or(DisaggError::PeerNotCached { peer_id })?;

        let (mut stream_arc, mut was_reused) = self.get_or_connect_peer(peer_id, addr)?;

        for run in runs {
            for offset in 0..run.page_count {
                if self.is_peer_aborted(peer_id) {
                    return Err(DisaggError::TransportAborted {
                        peer_id,
                        released_leases: 0,
                    });
                }
                let src_id = PagedBlockId(run.start_src_page + offset);
                let dst_id = PagedBlockId(run.start_dst_page + offset);
                let Some((k_t, v_t)) = self.src_pool.read_page_kv(src_id)? else {
                    continue;
                };

                let (k_dtype, k_rank, k_dims) = Self::encode_tensor_meta(&k_t, "K")?;
                let (v_dtype, v_rank, v_dims) = Self::encode_tensor_meta(&v_t, "V")?;
                let k_bytes = k_t
                    .to_raw_bytes(&self.src_ctx)
                    .map_err(|e| DisaggError::Backend(format!("K tensor to_raw_bytes failed: {e}")))?;
                let v_bytes = v_t
                    .to_raw_bytes(&self.src_ctx)
                    .map_err(|e| DisaggError::Backend(format!("V tensor to_raw_bytes failed: {e}")))?;
                let k_byte_len = u32::try_from(k_bytes.len()).map_err(|_| {
                    DisaggError::Backend("K page tensor exceeds u32 byte length".into())
                })?;
                let v_byte_len = u32::try_from(v_bytes.len()).map_err(|_| {
                    DisaggError::Backend("V page tensor exceeds u32 byte length".into())
                })?;
                if k_byte_len > TCP_KV_MAX_TENSOR_BYTES || v_byte_len > TCP_KV_MAX_TENSOR_BYTES {
                    return Err(DisaggError::Backend(
                        "KV page tensor exceeds SKV1 256 MiB per-tensor frame limit".into(),
                    ));
                }

                let hdr = TcpKvFrameHeader {
                    magic: TCP_KV_MAGIC,
                    flags: 0,
                    msg_type: TCP_KV_MSG_PUT_PAGE,
                    wr_id,
                    dst_page_id: dst_id.0,
                    k_dtype,
                    v_dtype,
                    k_rank,
                    v_rank,
                    k_dims,
                    v_dims,
                    k_byte_len,
                    v_byte_len,
                    crc32_checksum: 0,
                };

                let send_res = {
                    let mut guard = stream_arc.lock().unwrap_or_else(|e| e.into_inner());
                    self.send_page_and_await_ack(&mut guard, &hdr, &k_bytes, &v_bytes)
                };
                if let Err(first_err) = send_res {
                    let is_remote_reject = matches!(&first_err, DisaggError::Backend(m) if m.starts_with("remote Decode peer rejected"));
                    if is_remote_reject {
                        return Err(first_err);
                    }
                    self.evict_peer_conn(peer_id, &stream_arc);
                    if self.is_peer_aborted(peer_id) {
                        return Err(DisaggError::TransportAborted {
                            peer_id,
                            released_leases: 0,
                        });
                    }
                    if was_reused {
                        // Retry once on a fresh TCP connection in case the pooled socket went stale.
                        let (fresh_arc, _) = self.get_or_connect_peer(peer_id, addr)?;
                        stream_arc = fresh_arc;
                        let retry_res = {
                            let mut guard = stream_arc.lock().unwrap_or_else(|e| e.into_inner());
                            self.send_page_and_await_ack(&mut guard, &hdr, &k_bytes, &v_bytes)
                        };
                        if let Err(retry_err) = retry_res {
                            self.evict_peer_conn(peer_id, &stream_arc);
                            return Err(retry_err);
                        }
                    } else {
                        return Err(first_err);
                    }
                }

                was_reused = false;
                self.telemetry.pages_sent.fetch_add(1, Ordering::Relaxed);
                self.telemetry
                    .bytes_sent
                    .fetch_add((k_bytes.len() + v_bytes.len()) as u64, Ordering::Relaxed);
            }
        }

        self.completed_wrs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(wr_id);
        self.pending_peer_wrs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(peer_id)
            .or_default()
            .push(wr_id);
        let ev = self.next_event_id.fetch_add(1, Ordering::Relaxed);
        Ok(HalEventToken {
            device: self.src_pool.device(),
            stream_id: synop_hal::StreamId(0),
            pool_slot: (ev as u32) & 0xFFFF,
            timeline_value: ev,
        })
    }

    fn poll_completions(&self, out_wr_ids: &mut Vec<u64>) -> Result<usize, DisaggError> {
        let mut q = self.completed_wrs.lock().unwrap_or_else(|e| e.into_inner());
        let n = q.len();
        out_wr_ids.extend(q.drain(..));
        Ok(n)
    }

    fn abort_peer(&self, peer_id: u32) -> Result<usize, DisaggError> {
        self.aborted_peers
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(peer_id);
        if let Some(entry) = self
            .conn_pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&peer_id)
        {
            let _ = entry.abort_handle.shutdown(Shutdown::Both);
        }
        let aborted_wrs = self
            .pending_peer_wrs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&peer_id)
            .unwrap_or_default();
        let flushed = aborted_wrs.len();
        if !aborted_wrs.is_empty() {
            let aborted_set: HashSet<u64> = aborted_wrs.into_iter().collect();
            self.completed_wrs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|wid| !aborted_set.contains(wid));
        }
        Ok(flushed)
    }
}

// ============================================================================
// `DisaggConfig`, Grants, `InFlightKvTransfer` & `DisaggregatedKvTransferPort`
// ============================================================================

#[derive(Clone)]
pub struct DisaggConfig {
    pub role: DisaggRole,
    pub local_peer_id: u32,
    pub transfer_timeout_ms: u32,
    pub cq_wait_timeout_ms: u32,
    pub max_spans_per_wr: u8,
    pub enable_layerwise_pipeline: bool,
    pub enable_nvlink_fast_path: bool,
    pub hmac_key: [u8; 32],
}

impl DisaggConfig {
    pub const DEFAULT_TRANSFER_TIMEOUT_MS: u32 = 5_000;
    pub const DEFAULT_CQ_WAIT_TIMEOUT_MS: u32 = 25;
    pub const MAX_BATCH_SPANS: u8 = 4;

    pub fn new(role: DisaggRole, local_peer_id: u32, hmac_key: [u8; 32]) -> Result<Self, DisaggError> {
        let cfg = Self {
            role,
            local_peer_id,
            transfer_timeout_ms: Self::DEFAULT_TRANSFER_TIMEOUT_MS,
            cq_wait_timeout_ms: Self::DEFAULT_CQ_WAIT_TIMEOUT_MS,
            max_spans_per_wr: Self::MAX_BATCH_SPANS,
            enable_layerwise_pipeline: true,
            enable_nvlink_fast_path: true,
            hmac_key,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), DisaggError> {
        if self.max_spans_per_wr == 0 || self.max_spans_per_wr > Self::MAX_BATCH_SPANS {
            return Err(DisaggError::InvalidConfig {
                reason: "max_spans_per_wr must be in 1..=4",
            });
        }
        if self.transfer_timeout_ms == 0 {
            return Err(DisaggError::InvalidConfig {
                reason: "transfer_timeout_ms must be > 0",
            });
        }
        Ok(())
    }
}

impl Drop for DisaggConfig {
    fn drop(&mut self) {
        // Volatile zeroization of HMAC key material + SeqCst fence.
        for b in &mut self.hmac_key {
            // SAFETY: `b` is a valid mutable reference inside `self.hmac_key`.
            unsafe { core::ptr::write_volatile(b, 0) };
        }
        core::sync::atomic::fence(Ordering::SeqCst);
    }
}

#[derive(Debug, Clone)]
pub struct VerifiedRemoteSlabGrant {
    pub peer_id: u32,
    pub peer_role: DisaggRole,
    pub transport: KvTransportKind,
    pub remote_page_bytes: u64,
    pub remote_total_pages: u32,
    pub peer_device_handle: DeviceHandle,
    pub cached_at_ns: u64,
    pub comm_epoch: u64,
}

impl VerifiedRemoteSlabGrant {
    pub fn remote_slab_bytes(&self) -> Result<u64, DisaggError> {
        self.remote_page_bytes
            .checked_mul(self.remote_total_pages as u64)
            .ok_or(DisaggError::InvalidConfig {
                reason: "remote_slab_bytes u64 overflow",
            })
    }

    pub fn validate_remote_span(&self, remote_off: u64, byte_len: u64) -> Result<u64, DisaggError> {
        let limit = self.remote_slab_bytes()?;
        let end = remote_off
            .checked_add(byte_len)
            .ok_or(DisaggError::GrantOutOfBounds {
                peer_id: self.peer_id,
                offset: remote_off,
                len: byte_len,
                limit,
            })?;
        if end > limit {
            return Err(DisaggError::GrantOutOfBounds {
                peer_id: self.peer_id,
                offset: remote_off,
                len: byte_len,
                limit,
            });
        }
        Ok(end)
    }
}

#[derive(Debug, Clone)]
pub struct KvLayerTransferRequest {
    pub req_id: RequestId,
    pub seq_id: SeqId,
    pub peer_id: u32,
    pub layer_start: u16,
    pub layer_end: u16,
    pub total_layers: u16,
    pub src_pages: Vec<PagedBlockId>,
    pub dst_pages: Vec<PagedBlockId>,
    pub page_bytes: u64,
    pub deadline_ns: u64,
}

impl KvLayerTransferRequest {
    pub fn validate(&self) -> Result<(), DisaggError> {
        if self.src_pages.is_empty() {
            return Err(DisaggError::EmptyTransfer {
                req_id: self.req_id,
            });
        }
        if self.src_pages.len() != self.dst_pages.len() {
            return Err(DisaggError::PageCountMismatch {
                req_id: self.req_id,
                src_len: self.src_pages.len(),
                dst_len: self.dst_pages.len(),
            });
        }
        if self.layer_start >= self.layer_end || self.layer_end > self.total_layers {
            return Err(DisaggError::InvalidConfig {
                reason: "invalid layer_start..layer_end bounds",
            });
        }
        Ok(())
    }
}

/// RAII in-flight transfer owning a `162::PageLeaseGuard` (`Drop` unpins strictly out-of-lock).
pub struct InFlightKvTransfer {
    pub wr_id: u64,
    pub req_id: RequestId,
    pub seq_id: SeqId,
    pub peer_id: u32,
    pub layer_start: u16,
    pub layer_end: u16,
    pub total_layers: u16,
    pub transport: KvTransportKind,
    pub started_at_ns: u64,
    pub deadline_ns: u64,
    pub total_bytes: u64,
    pub raw_page_count: u32,
    pub coalesced_run_count: u32,
    pub dma_fence: HalEventToken,
    lease_guard: Option<PageLeaseGuard>,
}

impl InFlightKvTransfer {
    pub fn is_timed_out(&self, now_ns: u64) -> bool {
        now_ns >= self.deadline_ns
    }

    pub fn release_lease_now(&mut self) -> usize {
        self.lease_guard
            .take()
            .map(|g| g.release_now())
            .unwrap_or(0)
    }
}

impl Drop for InFlightKvTransfer {
    fn drop(&mut self) {
        let _ = self.release_lease_now();
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeerAbortReport {
    pub peer_id: u32,
    pub qp_flushed_wrs: usize,
    pub released_leases: usize,
    pub reclaimed_pages: u32,
    pub affected_reqs: Vec<RequestId>,
    pub recovered_at_ns: u64,
}

pub struct DisaggregatedKvTransferPort {
    config: DisaggConfig,
    kv_manager: Arc<KvCacheManager>,
    scheduler: Arc<ContinuousBatchScheduler>,
    backend: Arc<dyn KvTransferBackend>,
    peer_grants: RwLock<HashMap<u32, VerifiedRemoteSlabGrant>>,
    in_flight: Mutex<HashMap<u64, InFlightKvTransfer>>,
    cq_wake: Arc<AsyncWakeHandle>,
    telemetry: Option<Arc<LiveTelemetrySidecar>>,
    next_wr_id: AtomicU64,
    fork_epoch: ForkEpochStamp,
}

pub type IDisaggregatedKvTransfer = DisaggregatedKvTransferPort;

impl DisaggregatedKvTransferPort {
    pub fn new(
        config: DisaggConfig,
        kv_manager: Arc<KvCacheManager>,
        scheduler: Arc<ContinuousBatchScheduler>,
        backend: Arc<dyn KvTransferBackend>,
        telemetry: Option<Arc<LiveTelemetrySidecar>>,
    ) -> Result<Arc<Self>, DisaggError> {
        config.validate()?;
        Ok(Arc::new(Self {
            config,
            kv_manager,
            scheduler,
            backend,
            peer_grants: RwLock::new(HashMap::new()),
            in_flight: Mutex::new(HashMap::new()),
            cq_wake: Arc::new(AsyncWakeHandle::new()),
            telemetry,
            next_wr_id: AtomicU64::new(1),
            fork_epoch: ForkEpochStamp::current(),
        }))
    }

    pub const fn role(&self) -> DisaggRole {
        self.config.role
    }

    pub fn cq_wake_handle(&self) -> &Arc<AsyncWakeHandle> {
        &self.cq_wake
    }

    pub fn cache_peer_grant(&self, grant: VerifiedRemoteSlabGrant) -> Result<(), DisaggError> {
        grant.remote_slab_bytes()?;
        self.peer_grants
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(grant.peer_id, grant);
        Ok(())
    }

    /// T1 Physical Page Coalescer: merges contiguous `(src_page, dst_page)` runs into 32B PODs.
    pub fn coalesce_page_runs(
        src_pages: &[PagedBlockId],
        dst_pages: &[PagedBlockId],
        page_bytes: u64,
    ) -> Result<Vec<CoalescedPageRun>, DisaggError> {
        if src_pages.len() != dst_pages.len() || src_pages.is_empty() || page_bytes == 0 {
            return Err(DisaggError::InvalidConfig {
                reason: "coalesce_page_runs requires matching non-empty src/dst pages & page_bytes > 0",
            });
        }
        let mut runs: Vec<CoalescedPageRun> = Vec::new();
        for (&sp, &dp) in src_pages.iter().zip(dst_pages.iter()) {
            let mut merged = false;
            if let Some(last) = runs.last_mut() {
                let expected_src = last.start_src_page + last.page_count;
                let expected_dst = last.start_dst_page + last.page_count;
                let next_bytes = (last.byte_len as u64) + page_bytes;
                if sp.0 == expected_src && dp.0 == expected_dst && next_bytes <= u32::MAX as u64 {
                    last.page_count += 1;
                    last.byte_len = next_bytes as u32;
                    merged = true;
                }
            }
            if !merged {
                runs.push(CoalescedPageRun {
                    local_byte_offset: (sp.0 as u64) * page_bytes,
                    remote_byte_offset: (dp.0 as u64) * page_bytes,
                    byte_len: page_bytes as u32,
                    page_count: 1,
                    start_src_page: sp.0,
                    start_dst_page: dp.0,
                });
            }
        }
        Ok(runs)
    }

    /// Initiates a DMA-pinned, page-coalesced KV layer transfer (Prefill -> Decode).
    pub fn transfer_kv_layer_async(
        &self,
        req: &KvLayerTransferRequest,
    ) -> Result<(u64, HalEventToken), DisaggError> {
        self.fork_epoch
            .verify_current()
            .map_err(|(expected_epoch, actual_epoch)| DisaggError::ForkedChildInvalid {
                expected_epoch,
                actual_epoch,
            })?;
        if !self.config.role.can_send_kv() {
            return Err(DisaggError::RoleMismatch {
                expected: DisaggRole::Prefill,
                actual: self.config.role,
            });
        }
        req.validate()?;
        let grant = self
            .peer_grants
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&req.peer_id)
            .cloned()
            .ok_or(DisaggError::PeerNotCached {
                peer_id: req.peer_id,
            })?;
        let runs = Self::coalesce_page_runs(&req.src_pages, &req.dst_pages, req.page_bytes)?;
        let mut total_bytes = 0u64;
        for r in &runs {
            grant.validate_remote_span(r.remote_byte_offset, r.byte_len as u64)?;
            total_bytes += r.byte_len as u64;
        }

        // Acquire RAII DmaRead PageLeaseGuard before DMA submission!
        let guard = self.kv_manager.acquire_page_lease(
            req.seq_id,
            PageLeaseKind::DmaRead,
            0..req.src_pages.len(),
            Some(req.peer_id),
        )?;
        let _ = self
            .scheduler
            .set_seq_dma_pin_count(req.seq_id, guard.pinned_page_count() as u32);

        let wr_id = self.next_wr_id.fetch_add(1, Ordering::Relaxed);
        let started = monotonic_now_ns();
        let fence = self.backend.submit_runs(req.peer_id, wr_id, &runs)?;

        let transfer = InFlightKvTransfer {
            wr_id,
            req_id: req.req_id,
            seq_id: req.seq_id,
            peer_id: req.peer_id,
            layer_start: req.layer_start,
            layer_end: req.layer_end,
            total_layers: req.total_layers,
            transport: self.backend.transport_kind(),
            started_at_ns: started,
            deadline_ns: req.deadline_ns,
            total_bytes,
            raw_page_count: req.src_pages.len() as u32,
            coalesced_run_count: runs.len() as u32,
            dma_fence: fence,
            lease_guard: Some(guard),
        };
        self.in_flight.lock().unwrap_or_else(|e| e.into_inner()).insert(wr_id, transfer);
        self.cq_wake.notify_one();
        Ok((wr_id, fence))
    }

    /// Polls backend completions, drops `PageLeaseGuard` strictly OUT-OF-LOCK, records 32B telemetry,
    /// and delivers 64B `SeqLayerReady` directly into `ContinuousBatchScheduler`!
    pub fn poll_cq_and_notify_ready(
        &self,
        timeout: Duration,
        current_iter: u64,
        ready_out: &mut Vec<SeqLayerReady>,
    ) -> Result<WaitOutcome, DisaggError> {
        let mut done_wrs = Vec::new();
        self.backend.poll_completions(&mut done_wrs)?;
        if done_wrs.is_empty() {
            let outcome = self.cq_wake.wait(Some(timeout));
            self.backend.poll_completions(&mut done_wrs)?;
            if done_wrs.is_empty() {
                return Ok(outcome);
            }
        }
        // Extract completed transfers under lock, then drop guards & notify scheduler OUT-OF-LOCK!
        let completed: Vec<InFlightKvTransfer> = {
            let mut map = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            done_wrs
                .into_iter()
                .filter_map(|wid| map.remove(&wid))
                .collect()
        };
        let now = monotonic_now_ns();
        for mut tr in completed {
            tr.release_lease_now();
            let _ = self.scheduler.set_seq_dma_pin_count(tr.seq_id, 0);
            let elapsed_ns = now.saturating_sub(tr.started_at_ns).max(1);
            let bw_gbps = (tr.total_bytes as f32) / (elapsed_ns as f32);
            let coal_ratio = if tr.raw_page_count == 0 {
                0.0
            } else {
                1.0 - ((tr.coalesced_run_count as f32) / (tr.raw_page_count as f32))
            };
            let cq_us = (elapsed_ns as f32) / 1000.0;

            for layer in tr.layer_start..tr.layer_end {
                let ready = SeqLayerReady::new(
                    tr.req_id,
                    tr.seq_id,
                    layer,
                    tr.total_layers,
                    tr.dma_fence,
                    Some(tr.peer_id),
                    tr.raw_page_count,
                    SeqLayerReady::FLAG_REMOTE_RDMA,
                )?;
                // Deliver downward if target sequence is registered on this scheduler.
                let _ = ready.deliver_to(&self.scheduler);
                ready_out.push(ready);
                if let Some(tel) = &self.telemetry {
                    let rec = KvLayerTelemetryRec::new_kv_layer(
                        tr.req_id.raw(),
                        now,
                        bw_gbps,
                        coal_ratio,
                        cq_us,
                        layer,
                        tr.transport.is_zero_copy_p2p(),
                    );
                    tel.try_record_kv_layer(rec, current_iter);
                }
            }
        }
        Ok(WaitOutcome::Signaled)
    }

    /// Peer-isolated fault recovery: flushes ONLY `peer_id`'s QP and in-flight leases out-of-lock
    /// (0B HBM leak, 0 blast radius to surviving peers, 0 `os._exit`).
    pub fn handle_peer_abort(&self, peer_id: u32) -> Result<PeerAbortReport, DisaggError> {
        let qp_flushed = self.backend.abort_peer(peer_id)?;
        let victim_transfers: Vec<InFlightKvTransfer> = {
            let mut map = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            let keys: Vec<u64> = map
                .iter()
                .filter(|(_, tr)| tr.peer_id == peer_id)
                .map(|(k, _)| *k)
                .collect();
            keys.into_iter().filter_map(|k| map.remove(&k)).collect()
        };
        let mut released_leases = 0usize;
        let mut reclaimed_pages = 0u32;
        let mut affected_reqs = Vec::new();
        for mut tr in victim_transfers {
            let n = tr.release_lease_now();
            released_leases += usize::from(n > 0);
            reclaimed_pages += n as u32;
            affected_reqs.push(tr.req_id);
            let _ = self.scheduler.set_seq_dma_pin_count(tr.seq_id, 0);
        }
        let _ = self.scheduler.peer_abort_reschedule(peer_id);
        if let Some(tel) = &self.telemetry {
            tel.record_peer_abort();
        }
        Ok(PeerAbortReport {
            peer_id,
            qp_flushed_wrs: qp_flushed,
            released_leases,
            reclaimed_pages,
            affected_reqs,
            recovered_at_ns: monotonic_now_ns(),
        })
    }

    pub fn in_flight_count(&self) -> usize {
        self.in_flight.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}
