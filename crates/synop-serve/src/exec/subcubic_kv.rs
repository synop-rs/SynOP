#![forbid(unsafe_code)]
//! SubCubic-LLM Pillar 4: Weight Input-Sum ($I^W$) Caching, 4-State KV↔$I^W$ Dynamic Memory FSM,
//! Dyadic Eviction Order, and Roofline Cubic Cut-Off (`exec::subcubic_kv`).
//!
//! Pure-inference Layer 5 memory co-management controller (zero external crates, zero unsafe,
//! zero Layer 6 imports):
//! - [`SubCubicKvIwState`]: 4-state dynamic memory machine coordinating `PagedKvPool` pages and
//!   cached Strassen-Winograd weight input-sum ($I^W$) buffers across GPU HBM and host CPU RAM.
//! - [`dyadic_eviction_order`]: exact BFS binary-partition midpoint ordering over `[0, num_groups)`
//!   maximizing inter-eviction GPU-resident layer spacing so CPU→GPU PCIe transfers overlap cleanly
//!   with GPU-resident compute during Prefill.
//! - [`SubCubicRooflineParams`] & [`SubCubicExecutionChoice`]: deterministic roofline estimator
//!   comparing per-layer $I^W$ PCIe streaming latency against Strassen-Winograd compute time,
//!   immediately enforcing the **Cubic Cut-Off** during latency-sensitive Decode when
//!   `T_stream(I^W) > T_compute(S-W)`.
//! - [`SubCubicWeightKvController`]: stateful controller enforcing exact HBM byte conservation,
//!   `PagedKvPool`-compatible page reclamation, dyadic eviction, reverse-dyadic restoration with
//!   watermark hysteresis, and bounded-memory telemetry suitable for looped models.

use std::collections::VecDeque;

use crate::core::kv::PagedKvPool;
use crate::core::sched::{ServeError, ServeResult};

/// Default Strassen-Winograd Level-1 FLOP factor (`7 / 8 = 0.875`).
pub const DEFAULT_SW1_FLOP_FACTOR: f64 = 0.875;

/// Default Strassen-Winograd Level-2 FLOP factor (`(7 / 8)^2 = 49 / 64 = 0.765625`).
pub const DEFAULT_SW2_FLOP_FACTOR: f64 = 0.765625;

/// Maximum bounded length of the state-transition ring buffer (guarantees zero memory growth).
const MAX_STATE_HISTORY: usize = 64;

// ============================================================================
// 1. 4-State Dynamic Memory Machine (`SubCubicKvIwState`)
// ============================================================================

/// Exact 4-state SubCubic-LLM dynamic memory FSM coordinating GPU KV cache ($K_t$) and
/// cached Strassen-Winograd weight input-sums ($I^W$).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SubCubicKvIwState {
    /// KV cache + all $I^W$ groups fit in GPU HBM -> run SubCubic with GPU-cached $I^W$.
    LowKtFullIw = 0,
    /// KV pressure crossed high-watermark while all $I^W$ are still GPU-resident -> actively
    /// reclaiming contiguous $T_G$-layer $I^W$ groups into `PagedKvPool` pages in Dyadic order.
    HighKtFullIw = 1,
    /// One or more $I^W$ groups have been evicted to host CPU memory -> stream $I^W$ from CPU
    /// to GPU during compute-heavy Prefill, OR apply Cubic Cut-Off during latency-sensitive
    /// Decode when `T_stream(I^W) > T_compute(S-W)`.
    LargeKtPartialIw = 2,
    /// Active requests finished & KV pages released -> free HBM headroom detected, eligible to
    /// re-cache evicted $I^W$ groups back to GPU in reverse-dyadic order and return to
    /// [`Self::LowKtFullIw`].
    FreeKtPartialIw = 3,
}

impl SubCubicKvIwState {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn has_evicted_iw(self) -> bool {
        matches!(self, Self::LargeKtPartialIw | Self::FreeKtPartialIw)
    }
}

// ============================================================================
// 2. Dyadic Eviction Order (`dyadic_eviction_order`)
// ============================================================================

/// Computes the exact binary-partition midpoint eviction order over `[0, num_groups)` via
/// level-order BFS over half-open intervals.
///
/// - Evicts the global midpoint `num_groups / 2` first.
/// - Recursively visits midpoints of `[lo, mid)` and `[mid + 1, hi)` breadth-first.
/// - Guarantees an exact permutation of `0..num_groups` for every `num_groups >= 0` while
///   maximally spreading every evicted prefix across model depth so CPU→GPU PCIe transfers
///   overlap with intervening GPU-resident layers.
pub fn dyadic_eviction_order(num_groups: usize) -> Vec<usize> {
    if num_groups == 0 {
        return Vec::new();
    }

    let mut order = Vec::with_capacity(num_groups);
    let mut queue = VecDeque::with_capacity(num_groups);
    queue.push_back((0usize, num_groups));

    while let Some((lo, hi)) = queue.pop_front() {
        if lo >= hi {
            continue;
        }
        let mid = lo + (hi - lo) / 2;
        order.push(mid);
        if lo < mid {
            queue.push_back((lo, mid));
        }
        if mid + 1 < hi {
            queue.push_back((mid + 1, hi));
        }
    }

    order
}

// ============================================================================
// 3. Roofline Cubic Cut-Off Estimator & Stream Descriptors
// ============================================================================

/// Hardware roofline parameters governing SubCubic dimension crossover, Strassen-Winograd
/// compute estimation, and PCIe $I^W$ streaming cut-off.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubCubicRooflineParams {
    pub gpu_peak_tflops: f64,
    pub hbm_bandwidth_gbps: f64,
    pub pcie_bandwidth_gbps: f64,
    pub min_subcubic_dim: usize,
    pub sw1_flop_factor: f64,
    pub sw2_flop_factor: f64,
}

impl Default for SubCubicRooflineParams {
    fn default() -> Self {
        Self::rtx_a6000_ada()
    }
}

impl SubCubicRooflineParams {
    /// NVIDIA RTX 6000 Ada Generation BF16 dense Tensor Core + PCIe Gen4 x16 defaults.
    pub const fn rtx_a6000_ada() -> Self {
        Self {
            gpu_peak_tflops: 364.0,
            hbm_bandwidth_gbps: 960.0,
            pcie_bandwidth_gbps: 32.0,
            min_subcubic_dim: 1024,
            sw1_flop_factor: DEFAULT_SW1_FLOP_FACTOR,
            sw2_flop_factor: DEFAULT_SW2_FLOP_FACTOR,
        }
    }

    /// NVIDIA H100 SXM/PCIe BF16 dense Tensor Core + PCIe Gen5 x16 defaults.
    pub const fn h100_pcie_gen5() -> Self {
        Self {
            gpu_peak_tflops: 989.0,
            hbm_bandwidth_gbps: 3_350.0,
            pcie_bandwidth_gbps: 64.0,
            min_subcubic_dim: 1024,
            sw1_flop_factor: DEFAULT_SW1_FLOP_FACTOR,
            sw2_flop_factor: DEFAULT_SW2_FLOP_FACTOR,
        }
    }

    /// NVIDIA Blackwell B200 BF16 dense Tensor Core + PCIe Gen6/NVLink-C2C class defaults.
    pub const fn blackwell_b200() -> Self {
        Self {
            gpu_peak_tflops: 2_250.0,
            hbm_bandwidth_gbps: 8_000.0,
            pcie_bandwidth_gbps: 128.0,
            min_subcubic_dim: 1024,
            sw1_flop_factor: DEFAULT_SW1_FLOP_FACTOR,
            sw2_flop_factor: DEFAULT_SW2_FLOP_FACTOR,
        }
    }

    /// Validates all hardware rates, crossover dimensions, and Strassen-Winograd FLOP factors.
    pub fn validate(&self) -> ServeResult<()> {
        if !self.gpu_peak_tflops.is_finite() || self.gpu_peak_tflops <= 0.0 {
            return Err(ServeError::InvalidConfig {
                reason: "SubCubicRooflineParams::gpu_peak_tflops must be finite and > 0",
            });
        }
        if !self.hbm_bandwidth_gbps.is_finite() || self.hbm_bandwidth_gbps <= 0.0 {
            return Err(ServeError::InvalidConfig {
                reason: "SubCubicRooflineParams::hbm_bandwidth_gbps must be finite and > 0",
            });
        }
        if !self.pcie_bandwidth_gbps.is_finite() || self.pcie_bandwidth_gbps <= 0.0 {
            return Err(ServeError::InvalidConfig {
                reason: "SubCubicRooflineParams::pcie_bandwidth_gbps must be finite and > 0",
            });
        }
        if self.min_subcubic_dim < 2 {
            return Err(ServeError::InvalidConfig {
                reason: "SubCubicRooflineParams::min_subcubic_dim must be >= 2",
            });
        }
        if !self.sw1_flop_factor.is_finite()
            || self.sw1_flop_factor <= 0.0
            || self.sw1_flop_factor > 1.0
        {
            return Err(ServeError::InvalidConfig {
                reason: "SubCubicRooflineParams::sw1_flop_factor must be finite in (0.0, 1.0]",
            });
        }
        if !self.sw2_flop_factor.is_finite()
            || self.sw2_flop_factor <= 0.0
            || self.sw2_flop_factor > self.sw1_flop_factor
        {
            return Err(ServeError::InvalidConfig {
                reason: "SubCubicRooflineParams::sw2_flop_factor must be finite in (0.0, sw1_flop_factor]",
            });
        }
        Ok(())
    }

    /// Hardware roofline ridge point in FLOPs/byte (`peak_flops / hbm_bandwidth`).
    pub fn ridge_point_flops_per_byte(&self) -> f64 {
        (self.gpu_peak_tflops * 1e3) / self.hbm_bandwidth_gbps
    }

    /// Selects Strassen-Winograd recursion depth (`0` = cubic, `1` = SW1, `2` = SW2).
    pub fn select_recursion_level(&self, m_tokens: usize, n_out: usize, k_in: usize) -> u8 {
        let min_dim = m_tokens.min(n_out).min(k_in);
        let sw2_threshold = self.min_subcubic_dim.saturating_mul(2);
        if min_dim >= sw2_threshold {
            2
        } else if min_dim >= self.min_subcubic_dim {
            1
        } else {
            0
        }
    }

    /// Returns the FLOP scaling factor for `recursion_level` (`0` -> 1.0, `1` -> SW1, `>= 2` -> SW2).
    pub const fn flop_factor_for_level(&self, recursion_level: u8) -> f64 {
        match recursion_level {
            0 => 1.0,
            1 => self.sw1_flop_factor,
            _ => self.sw2_flop_factor,
        }
    }

    /// Estimates standard cubic GEMM compute time in milliseconds (`2 * m * n * k / peak_tflops`).
    pub fn estimate_cubic_compute_ms(&self, m_tokens: usize, n_out: usize, k_in: usize) -> f64 {
        let flops = 2.0 * (m_tokens as f64) * (n_out as f64) * (k_in as f64);
        flops / (self.gpu_peak_tflops * 1e9)
    }

    /// Estimates Strassen-Winograd compute time in milliseconds for a given `recursion_level`.
    pub fn estimate_subcubic_compute_ms(
        &self,
        m_tokens: usize,
        n_out: usize,
        k_in: usize,
        recursion_level: u8,
    ) -> f64 {
        self.estimate_cubic_compute_ms(m_tokens, n_out, k_in)
            * self.flop_factor_for_level(recursion_level)
    }

    /// Estimates HBM memory transfer time in milliseconds for a dense GEMM of element width `elem_bytes`.
    pub fn estimate_hbm_gemm_ms(
        &self,
        m_tokens: usize,
        n_out: usize,
        k_in: usize,
        elem_bytes: usize,
    ) -> f64 {
        let m = m_tokens as f64;
        let n = n_out as f64;
        let k = k_in as f64;
        let total_bytes = (m * k + k * n + m * n) * (elem_bytes as f64);
        total_bytes / (self.hbm_bandwidth_gbps * 1e6)
    }

    /// Estimates host-to-device PCIe streaming latency in milliseconds for `bytes`.
    pub fn estimate_stream_ms(&self, bytes: usize) -> f64 {
        (bytes as f64) / (self.pcie_bandwidth_gbps * 1e6)
    }
}

/// Reason why a layer fell back from SubCubic Strassen-Winograd to standard cubic GEMM.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubicFallbackReason {
    /// GEMM dimensions `(m, n, k)` fall below the Strassen-Winograd hardware crossover threshold.
    BelowDimensionThreshold = 0,
    /// Evicted $I^W$ PCIe streaming latency exceeds SubCubic compute latency (Decode cut-off).
    StreamExceedsComputeDecodeCutoff = 1,
    /// Evicted layer group has no valid host backing buffer available for CPU→GPU streaming.
    HostBufferUnavailable = 2,
}

/// CPU→GPU DMA descriptor for streaming an evicted $T_G$-layer $I^W$ group into a GPU staging buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IwStreamDescriptor {
    pub group_idx: usize,
    pub layer_start: usize,
    pub layer_end: usize,
    pub host_buf_id: u64,
    pub device_staging_addr: u64,
    pub bytes: usize,
}

/// Execution plan selected by [`SubCubicWeightKvController::plan_layer_execution`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SubCubicExecutionChoice {
    /// Layer group $I^W$ is resident in GPU HBM; run SubCubic directly with zero PCIe traffic.
    SubCubicGpuCached {
        recursion_level: u8,
        estimated_compute_ms: f64,
    },
    /// Layer group $I^W$ is evicted to host CPU memory, and Prefill compute hides PCIe streaming.
    SubCubicCpuStreamed {
        recursion_level: u8,
        stream_desc: IwStreamDescriptor,
        estimated_compute_ms: f64,
        estimated_stream_ms: f64,
    },
    /// Fallback to standard cubic GEMM (dimension crossover, decode roofline cut-off, or missing host buffer).
    CubicFallback {
        reason: CubicFallbackReason,
        estimated_cubic_ms: f64,
        estimated_stream_ms: f64,
    },
}

// ============================================================================
// 4. Dynamic Memory Controller (`SubCubicWeightKvController`)
// ============================================================================

/// Configuration for [`SubCubicWeightKvController`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubCubicKvControllerConfig {
    pub num_layers: usize,
    pub layers_per_group_tg: usize,
    pub iw_bytes_per_layer: usize,
    pub kv_page_bytes: usize,
    pub total_gpu_budget_bytes: usize,
    pub high_kv_watermark_ratio: f64,
    pub low_kv_restore_ratio: f64,
    pub roofline: SubCubicRooflineParams,
}

impl SubCubicKvControllerConfig {
    /// Extracts the exact byte size per physical KV page directly from a [`PagedKvPool`].
    pub fn kv_page_bytes_from_pool(pool: &PagedKvPool) -> usize {
        pool.quant_desc().block_bytes as usize
    }

    /// Validates all layer, group, memory budget, watermark, and roofline invariants.
    pub fn validate(&self) -> ServeResult<()> {
        if self.num_layers == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "SubCubicKvControllerConfig::num_layers must be > 0",
            });
        }
        if self.layers_per_group_tg == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "SubCubicKvControllerConfig::layers_per_group_tg must be > 0",
            });
        }
        if self.iw_bytes_per_layer == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "SubCubicKvControllerConfig::iw_bytes_per_layer must be > 0",
            });
        }
        if self.kv_page_bytes == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "SubCubicKvControllerConfig::kv_page_bytes must be > 0",
            });
        }
        if self.total_gpu_budget_bytes == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "SubCubicKvControllerConfig::total_gpu_budget_bytes must be > 0",
            });
        }
        if !self.high_kv_watermark_ratio.is_finite()
            || self.high_kv_watermark_ratio <= 0.0
            || self.high_kv_watermark_ratio > 1.0
        {
            return Err(ServeError::InvalidConfig {
                reason: "SubCubicKvControllerConfig::high_kv_watermark_ratio must be finite in (0.0, 1.0]",
            });
        }
        if !self.low_kv_restore_ratio.is_finite()
            || self.low_kv_restore_ratio < 0.0
            || self.low_kv_restore_ratio >= self.high_kv_watermark_ratio
        {
            return Err(ServeError::InvalidConfig {
                reason: "SubCubicKvControllerConfig::low_kv_restore_ratio must be finite in [0.0, high_kv_watermark_ratio)",
            });
        }
        let total_iw_bytes = self
            .num_layers
            .checked_mul(self.iw_bytes_per_layer)
            .ok_or(ServeError::InvalidConfig {
                reason: "SubCubicKvControllerConfig total I^W bytes overflowed usize",
            })?;
        if total_iw_bytes > self.total_gpu_budget_bytes {
            return Err(ServeError::InvalidConfig {
                reason: "SubCubicKvControllerConfig total I^W bytes exceed total_gpu_budget_bytes",
            });
        }
        self.roofline.validate()?;
        Ok(())
    }
}

/// Physical residency of a contiguous $T_G$-layer $I^W$ group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LayerGroupResidence {
    /// Cached in GPU HBM.
    GpuCached,
    /// Evicted from GPU HBM to host CPU memory (`host_buf_id == 0` marks an invalidated/unavailable buffer).
    EvictedToCpu { host_buf_id: u64 },
}

/// Receipt emitted for each $T_G$-layer $I^W$ group reclaimed from GPU HBM into `PagedKvPool` capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EvictionReceipt {
    pub group_idx: usize,
    pub layer_start: usize,
    pub layer_end: usize,
    pub reclaimed_bytes: usize,
    pub freed_kv_pages: usize,
    pub new_state: SubCubicKvIwState,
}

/// Point-in-time snapshot of [`SubCubicWeightKvController`] residency and dispatch counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubCubicControllerTelemetry {
    pub state: SubCubicKvIwState,
    pub total_groups: usize,
    pub gpu_resident_groups: usize,
    pub cpu_evicted_groups: usize,
    pub kv_used_bytes: usize,
    pub iw_gpu_used_bytes: usize,
    pub reclaimed_kv_pages_total: usize,
    pub subcubic_gpu_hits: u64,
    pub subcubic_cpu_stream_hits: u64,
    pub cubic_cutoffs: u64,
    pub restored_groups_total: usize,
}

/// 4-state dynamic KV↔$I^W$ memory controller with dyadic eviction, reverse-dyadic restoration,
/// `PagedKvPool` page reclamation accounting, and roofline Cubic Cut-Off planning.
#[derive(Debug, Clone)]
pub struct SubCubicWeightKvController {
    cfg: SubCubicKvControllerConfig,
    state: SubCubicKvIwState,
    eviction_order: Vec<usize>,
    /// Stack of currently evicted group indices (invariant: always an exact prefix of `eviction_order`).
    evicted_stack: Vec<usize>,
    group_residence: Vec<LayerGroupResidence>,
    group_bytes: Vec<usize>,
    kv_used_bytes: usize,
    iw_gpu_used_bytes: usize,
    total_iw_bytes: usize,
    high_watermark_bytes: usize,
    low_restore_bytes: usize,
    next_host_buf_id: u64,
    reclaimed_kv_pages_total: usize,
    restored_groups_total: usize,
    subcubic_gpu_hits: u64,
    subcubic_cpu_stream_hits: u64,
    cubic_cutoffs: u64,
    recent_state_transitions: VecDeque<SubCubicKvIwState>,
}

impl SubCubicWeightKvController {
    /// Creates a validated controller starting in [`SubCubicKvIwState::LowKtFullIw`] with all
    /// $T_G$-layer $I^W$ groups resident in GPU HBM.
    pub fn new(cfg: SubCubicKvControllerConfig) -> ServeResult<Self> {
        cfg.validate()?;

        let total_groups = cfg.num_layers.div_ceil(cfg.layers_per_group_tg);
        let eviction_order = dyadic_eviction_order(total_groups);
        let mut group_bytes = Vec::with_capacity(total_groups);
        let mut total_iw_bytes = 0usize;

        for g in 0..total_groups {
            let layer_start = g.saturating_mul(cfg.layers_per_group_tg);
            let layer_end = layer_start
                .saturating_add(cfg.layers_per_group_tg)
                .min(cfg.num_layers);
            let layers_in_group = layer_end.saturating_sub(layer_start);
            let bytes = layers_in_group
                .checked_mul(cfg.iw_bytes_per_layer)
                .ok_or(ServeError::InvalidConfig {
                    reason: "group I^W bytes overflowed usize",
                })?;
            group_bytes.push(bytes);
            total_iw_bytes = total_iw_bytes.checked_add(bytes).ok_or(ServeError::InvalidConfig {
                reason: "total I^W bytes overflowed usize",
            })?;
        }

        let high_watermark_bytes = (((cfg.total_gpu_budget_bytes as f64)
            * cfg.high_kv_watermark_ratio)
            .floor() as usize)
            .min(cfg.total_gpu_budget_bytes);
        let low_restore_bytes = (((cfg.total_gpu_budget_bytes as f64)
            * cfg.low_kv_restore_ratio)
            .floor() as usize)
            .min(high_watermark_bytes);

        let mut recent_state_transitions = VecDeque::with_capacity(MAX_STATE_HISTORY);
        recent_state_transitions.push_back(SubCubicKvIwState::LowKtFullIw);

        Ok(Self {
            cfg,
            state: SubCubicKvIwState::LowKtFullIw,
            eviction_order,
            evicted_stack: Vec::with_capacity(total_groups),
            group_residence: vec![LayerGroupResidence::GpuCached; total_groups],
            group_bytes,
            kv_used_bytes: 0,
            iw_gpu_used_bytes: total_iw_bytes,
            total_iw_bytes,
            high_watermark_bytes,
            low_restore_bytes,
            next_host_buf_id: 1,
            reclaimed_kv_pages_total: 0,
            restored_groups_total: 0,
            subcubic_gpu_hits: 0,
            subcubic_cpu_stream_hits: 0,
            cubic_cutoffs: 0,
            recent_state_transitions,
        })
    }

    /// Computes active KV cache occupancy in bytes directly from a live [`PagedKvPool`].
    pub fn kv_used_bytes_from_pool(pool: &PagedKvPool) -> usize {
        let used_blocks = pool.total_blocks().saturating_sub(pool.free_blocks()) as usize;
        used_blocks.saturating_mul(pool.quant_desc().block_bytes as usize)
    }

    pub const fn config(&self) -> &SubCubicKvControllerConfig {
        &self.cfg
    }

    pub const fn state(&self) -> SubCubicKvIwState {
        self.state
    }

    pub fn eviction_order(&self) -> &[usize] {
        &self.eviction_order
    }

    pub const fn high_watermark_bytes(&self) -> usize {
        self.high_watermark_bytes
    }

    pub const fn low_restore_bytes(&self) -> usize {
        self.low_restore_bytes
    }

    pub const fn total_iw_bytes(&self) -> usize {
        self.total_iw_bytes
    }

    /// Bounded recent state-transition history (capped at 64 entries for zero memory leak).
    pub fn recent_state_transitions(&self) -> &VecDeque<SubCubicKvIwState> {
        &self.recent_state_transitions
    }

    /// Returns the residency of a specific $T_G$-layer group.
    pub fn group_residence(&self, group_idx: usize) -> Option<LayerGroupResidence> {
        self.group_residence.get(group_idx).copied()
    }

    /// Resolves `layer_idx` into its owning $T_G$-layer group index.
    pub fn layer_group_index(&self, layer_idx: usize) -> ServeResult<usize> {
        if layer_idx >= self.cfg.num_layers {
            return Err(ServeError::LayerIndexOutOfBounds {
                layer_idx: layer_idx.min(u16::MAX as usize) as u16,
                total_layers: self.cfg.num_layers.min(u16::MAX as usize) as u16,
            });
        }
        Ok(layer_idx / self.cfg.layers_per_group_tg)
    }

    /// Returns the physical residency of `layer_idx`'s $I^W$ group.
    pub fn layer_residence(&self, layer_idx: usize) -> ServeResult<LayerGroupResidence> {
        let group_idx = self.layer_group_index(layer_idx)?;
        self.group_residence
            .get(group_idx)
            .copied()
            .ok_or(ServeError::LayerIndexOutOfBounds {
                layer_idx: layer_idx.min(u16::MAX as usize) as u16,
                total_layers: self.cfg.num_layers.min(u16::MAX as usize) as u16,
            })
    }

    /// Marks an evicted group's host staging buffer unavailable (`host_buf_id = 0`), causing
    /// subsequent execution plans for layers in that group to emit
    /// [`CubicFallbackReason::HostBufferUnavailable`].
    pub fn invalidate_host_buffer(&mut self, group_idx: usize) -> ServeResult<()> {
        let slot = self
            .group_residence
            .get_mut(group_idx)
            .ok_or(ServeError::InvalidPageRange(
                "SubCubic group_idx out of bounds",
            ))?;
        match slot {
            LayerGroupResidence::EvictedToCpu { host_buf_id } => {
                *host_buf_id = 0;
                Ok(())
            }
            LayerGroupResidence::GpuCached => Err(ServeError::InvalidConfig {
                reason: "cannot invalidate host buffer for a GPU-cached I^W group",
            }),
        }
    }

    /// Evaluates KV watermark crossings without immediately evicting or restoring groups, allowing
    /// two-phase schedulers to directly observe [`SubCubicKvIwState::HighKtFullIw`] and
    /// [`SubCubicKvIwState::FreeKtPartialIw`] before issuing reclamation or reload work.
    pub fn observe_kv_pressure(&mut self, kv_used_bytes: usize) -> SubCubicKvIwState {
        self.kv_used_bytes = kv_used_bytes;
        let combined = self.kv_used_bytes.saturating_add(self.iw_gpu_used_bytes);

        match self.state {
            SubCubicKvIwState::LowKtFullIw => {
                if combined > self.high_watermark_bytes {
                    self.transition_to(SubCubicKvIwState::HighKtFullIw);
                }
            }
            SubCubicKvIwState::HighKtFullIw => {
                if combined <= self.low_restore_bytes {
                    self.transition_to(SubCubicKvIwState::LowKtFullIw);
                }
            }
            SubCubicKvIwState::LargeKtPartialIw => {
                if combined <= self.low_restore_bytes || self.kv_used_bytes == 0 {
                    self.transition_to(SubCubicKvIwState::FreeKtPartialIw);
                }
            }
            SubCubicKvIwState::FreeKtPartialIw => {
                if combined > self.high_watermark_bytes {
                    self.transition_to(SubCubicKvIwState::LargeKtPartialIw);
                }
            }
        }
        self.state
    }

    /// Reclaims exactly one contiguous $T_G$-layer $I^W$ group in strict [`dyadic_eviction_order`],
    /// transitioning `LowKtFullIw -> HighKtFullIw -> LargeKtPartialIw`.
    pub fn evict_next_group(&mut self) -> Option<EvictionReceipt> {
        let next_pos = self.evicted_stack.len();
        let &group_idx = self.eviction_order.get(next_pos)?;
        let reclaimed_bytes = self.group_bytes.get(group_idx).copied()?;

        if self.state == SubCubicKvIwState::LowKtFullIw {
            self.transition_to(SubCubicKvIwState::HighKtFullIw);
        }

        let host_buf_id = self.alloc_host_buf_id();
        if let Some(slot) = self.group_residence.get_mut(group_idx) {
            *slot = LayerGroupResidence::EvictedToCpu { host_buf_id };
        }
        self.evicted_stack.push(group_idx);
        self.iw_gpu_used_bytes = self.iw_gpu_used_bytes.saturating_sub(reclaimed_bytes);

        let freed_kv_pages = reclaimed_bytes / self.cfg.kv_page_bytes;
        self.reclaimed_kv_pages_total = self
            .reclaimed_kv_pages_total
            .saturating_add(freed_kv_pages);

        self.transition_to(SubCubicKvIwState::LargeKtPartialIw);

        let (layer_start, layer_end) = self.group_layer_bounds(group_idx);
        Some(EvictionReceipt {
            group_idx,
            layer_start,
            layer_end,
            reclaimed_bytes,
            freed_kv_pages,
            new_state: self.state,
        })
    }

    /// Re-caches the most recently evicted $I^W$ group (reverse-dyadic order) if GPU HBM headroom
    /// allows, returning `Some(group_idx)` and transitioning to [`SubCubicKvIwState::LowKtFullIw`]
    /// once all groups are GPU-resident again.
    pub fn restore_next_group(&mut self) -> Option<usize> {
        let &group_idx = self.evicted_stack.last()?;
        let group_bytes = self.group_bytes.get(group_idx).copied()?;

        let restore_ceiling = self.restore_ceiling_bytes();
        let projected = self
            .kv_used_bytes
            .saturating_add(self.iw_gpu_used_bytes)
            .saturating_add(group_bytes);
        if projected > restore_ceiling {
            return None;
        }

        if self.state == SubCubicKvIwState::LargeKtPartialIw {
            self.transition_to(SubCubicKvIwState::FreeKtPartialIw);
        }

        self.evicted_stack.pop();
        if let Some(slot) = self.group_residence.get_mut(group_idx) {
            *slot = LayerGroupResidence::GpuCached;
        }
        self.iw_gpu_used_bytes = self.iw_gpu_used_bytes.saturating_add(group_bytes);
        self.restored_groups_total = self.restored_groups_total.saturating_add(1);

        if self.evicted_stack.is_empty() {
            self.transition_to(SubCubicKvIwState::LowKtFullIw);
        } else {
            self.transition_to(SubCubicKvIwState::FreeKtPartialIw);
        }

        Some(group_idx)
    }

    /// Handles rising KV cache occupancy: transitions `LowKtFullIw -> HighKtFullIw -> LargeKtPartialIw`,
    /// evicting $T_G$-layer $I^W$ groups strictly in [`dyadic_eviction_order`] until
    /// `kv_used_bytes + iw_gpu_used_bytes <= high_watermark` (or all groups are evicted).
    pub fn on_kv_memory_pressure(&mut self, kv_used_bytes: usize) -> Vec<EvictionReceipt> {
        self.kv_used_bytes = kv_used_bytes;
        let mut receipts = Vec::new();

        if self.kv_used_bytes.saturating_add(self.iw_gpu_used_bytes) <= self.high_watermark_bytes {
            return receipts;
        }

        match self.state {
            SubCubicKvIwState::LowKtFullIw => {
                self.transition_to(SubCubicKvIwState::HighKtFullIw);
            }
            SubCubicKvIwState::FreeKtPartialIw => {
                self.transition_to(SubCubicKvIwState::LargeKtPartialIw);
            }
            SubCubicKvIwState::HighKtFullIw | SubCubicKvIwState::LargeKtPartialIw => {}
        }

        while self.kv_used_bytes.saturating_add(self.iw_gpu_used_bytes) > self.high_watermark_bytes
        {
            match self.evict_next_group() {
                Some(receipt) => receipts.push(receipt),
                None => break,
            }
        }

        receipts
    }

    /// Handles KV memory release: transitions `LargeKtPartialIw -> FreeKtPartialIw` once headroom
    /// crosses the restore watermark, re-caching evicted groups in reverse-dyadic order and
    /// returning to [`SubCubicKvIwState::LowKtFullIw`] once all groups are GPU-resident again.
    ///
    /// Returns the number of $I^W$ groups restored back to GPU HBM during this call.
    pub fn on_kv_memory_freed(&mut self, kv_used_bytes: usize) -> usize {
        self.kv_used_bytes = kv_used_bytes;
        let combined = self.kv_used_bytes.saturating_add(self.iw_gpu_used_bytes);

        match self.state {
            SubCubicKvIwState::LowKtFullIw => return 0,
            SubCubicKvIwState::HighKtFullIw => {
                if combined <= self.low_restore_bytes || self.kv_used_bytes == 0 {
                    self.transition_to(SubCubicKvIwState::LowKtFullIw);
                }
                return 0;
            }
            SubCubicKvIwState::LargeKtPartialIw => {
                if combined > self.low_restore_bytes && self.kv_used_bytes > 0 {
                    return 0;
                }
                self.transition_to(SubCubicKvIwState::FreeKtPartialIw);
            }
            SubCubicKvIwState::FreeKtPartialIw => {}
        }

        let mut restored = 0usize;
        while self.restore_next_group().is_some() {
            restored = restored.saturating_add(1);
        }

        if self.evicted_stack.is_empty() {
            self.transition_to(SubCubicKvIwState::LowKtFullIw);
        }
        restored
    }

    /// Native [`PagedKvPool`] integration for KV growth pressure.
    pub fn on_kv_pool_pressure(&mut self, pool: &PagedKvPool) -> Vec<EvictionReceipt> {
        self.on_kv_memory_pressure(Self::kv_used_bytes_from_pool(pool))
    }

    /// Native [`PagedKvPool`] integration for KV release / reclamation headroom.
    pub fn on_kv_pool_freed(&mut self, pool: &PagedKvPool) -> usize {
        self.on_kv_memory_freed(Self::kv_used_bytes_from_pool(pool))
    }

    /// Plans SubCubic vs. CPU-streamed SubCubic vs. Cubic Fallback execution for a single layer GEMM
    /// `[m_tokens, k_in] x [k_in, n_out]`.
    ///
    /// - GPU-cached group passing dimension crossover -> [`SubCubicExecutionChoice::SubCubicGpuCached`].
    /// - Evicted group during compute-heavy Prefill (`compute_ms >= stream_ms`) ->
    ///   [`SubCubicExecutionChoice::SubCubicCpuStreamed`] with exact [`IwStreamDescriptor`].
    /// - Evicted group during latency-sensitive Decode (`stream_ms > compute_ms`) -> immediate
    ///   [`SubCubicExecutionChoice::CubicFallback`] with
    ///   [`CubicFallbackReason::StreamExceedsComputeDecodeCutoff`].
    pub fn plan_layer_execution(
        &mut self,
        layer_idx: usize,
        m_tokens: usize,
        n_out: usize,
        k_in: usize,
        device_staging_addr: u64,
    ) -> ServeResult<SubCubicExecutionChoice> {
        let group_idx = self.layer_group_index(layer_idx)?;
        if m_tokens == 0 || n_out == 0 || k_in == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "plan_layer_execution requires m_tokens > 0, n_out > 0, k_in > 0",
            });
        }

        let residence = self
            .group_residence
            .get(group_idx)
            .copied()
            .ok_or(ServeError::LayerIndexOutOfBounds {
                layer_idx: layer_idx.min(u16::MAX as usize) as u16,
                total_layers: self.cfg.num_layers.min(u16::MAX as usize) as u16,
            })?;
        let group_bytes = self
            .group_bytes
            .get(group_idx)
            .copied()
            .ok_or(ServeError::LayerIndexOutOfBounds {
                layer_idx: layer_idx.min(u16::MAX as usize) as u16,
                total_layers: self.cfg.num_layers.min(u16::MAX as usize) as u16,
            })?;

        let estimated_cubic_ms =
            self.cfg
                .roofline
                .estimate_cubic_compute_ms(m_tokens, n_out, k_in);
        let recursion_level =
            self.cfg
                .roofline
                .select_recursion_level(m_tokens, n_out, k_in);

        match residence {
            LayerGroupResidence::GpuCached => {
                if recursion_level == 0 {
                    self.cubic_cutoffs = self.cubic_cutoffs.saturating_add(1);
                    return Ok(SubCubicExecutionChoice::CubicFallback {
                        reason: CubicFallbackReason::BelowDimensionThreshold,
                        estimated_cubic_ms,
                        estimated_stream_ms: 0.0,
                    });
                }
                let estimated_compute_ms = self.cfg.roofline.estimate_subcubic_compute_ms(
                    m_tokens,
                    n_out,
                    k_in,
                    recursion_level,
                );
                self.subcubic_gpu_hits = self.subcubic_gpu_hits.saturating_add(1);
                Ok(SubCubicExecutionChoice::SubCubicGpuCached {
                    recursion_level,
                    estimated_compute_ms,
                })
            }
            LayerGroupResidence::EvictedToCpu { host_buf_id } => {
                // Per-layer PCIe streaming cost compared apples-to-apples against per-layer compute
                // (T_G cancels identically between group transfer and T_G GPU-resident overlap window).
                let estimated_stream_ms = self
                    .cfg
                    .roofline
                    .estimate_stream_ms(self.cfg.iw_bytes_per_layer);

                if host_buf_id == 0 {
                    self.cubic_cutoffs = self.cubic_cutoffs.saturating_add(1);
                    return Ok(SubCubicExecutionChoice::CubicFallback {
                        reason: CubicFallbackReason::HostBufferUnavailable,
                        estimated_cubic_ms,
                        estimated_stream_ms,
                    });
                }

                let eval_level = recursion_level.max(1);
                let estimated_compute_ms = self.cfg.roofline.estimate_subcubic_compute_ms(
                    m_tokens, n_out, k_in, eval_level,
                );

                // Roofline Cubic Cut-Off: latency-bound Decode where PCIe stream exceeds compute.
                if estimated_stream_ms > estimated_compute_ms {
                    self.cubic_cutoffs = self.cubic_cutoffs.saturating_add(1);
                    return Ok(SubCubicExecutionChoice::CubicFallback {
                        reason: CubicFallbackReason::StreamExceedsComputeDecodeCutoff,
                        estimated_cubic_ms,
                        estimated_stream_ms,
                    });
                }

                if recursion_level == 0 {
                    self.cubic_cutoffs = self.cubic_cutoffs.saturating_add(1);
                    return Ok(SubCubicExecutionChoice::CubicFallback {
                        reason: CubicFallbackReason::BelowDimensionThreshold,
                        estimated_cubic_ms,
                        estimated_stream_ms,
                    });
                }

                let (layer_start, layer_end) = self.group_layer_bounds(group_idx);
                self.subcubic_cpu_stream_hits = self.subcubic_cpu_stream_hits.saturating_add(1);
                Ok(SubCubicExecutionChoice::SubCubicCpuStreamed {
                    recursion_level,
                    stream_desc: IwStreamDescriptor {
                        group_idx,
                        layer_start,
                        layer_end,
                        host_buf_id,
                        device_staging_addr,
                        bytes: group_bytes,
                    },
                    estimated_compute_ms,
                    estimated_stream_ms,
                })
            }
        }
    }

    /// Returns a point-in-time telemetry snapshot covering state, residency, bytes, pages, and hits.
    pub fn telemetry(&self) -> SubCubicControllerTelemetry {
        let total_groups = self.group_residence.len();
        let cpu_evicted_groups = self.evicted_stack.len();
        let gpu_resident_groups = total_groups.saturating_sub(cpu_evicted_groups);

        SubCubicControllerTelemetry {
            state: self.state,
            total_groups,
            gpu_resident_groups,
            cpu_evicted_groups,
            kv_used_bytes: self.kv_used_bytes,
            iw_gpu_used_bytes: self.iw_gpu_used_bytes,
            reclaimed_kv_pages_total: self.reclaimed_kv_pages_total,
            subcubic_gpu_hits: self.subcubic_gpu_hits,
            subcubic_cpu_stream_hits: self.subcubic_cpu_stream_hits,
            cubic_cutoffs: self.cubic_cutoffs,
            restored_groups_total: self.restored_groups_total,
        }
    }

    fn group_layer_bounds(&self, group_idx: usize) -> (usize, usize) {
        let layer_start = group_idx.saturating_mul(self.cfg.layers_per_group_tg);
        let layer_end = layer_start
            .saturating_add(self.cfg.layers_per_group_tg)
            .min(self.cfg.num_layers);
        (layer_start, layer_end)
    }

    fn restore_ceiling_bytes(&self) -> usize {
        if self.kv_used_bytes == 0 {
            self.high_watermark_bytes
                .max(self.total_iw_bytes)
                .min(self.cfg.total_gpu_budget_bytes)
        } else {
            self.low_restore_bytes
        }
    }

    fn alloc_host_buf_id(&mut self) -> u64 {
        let id = self.next_host_buf_id;
        self.next_host_buf_id = self.next_host_buf_id.wrapping_add(1);
        if self.next_host_buf_id == 0 {
            self.next_host_buf_id = 1;
        }
        id
    }

    fn transition_to(&mut self, next: SubCubicKvIwState) {
        if self.state != next {
            self.state = next;
            if self.recent_state_transitions.len() >= MAX_STATE_HISTORY {
                self.recent_state_transitions.pop_front();
            }
            self.recent_state_transitions.push_back(next);
        }
    }
}
