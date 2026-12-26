#![forbid(unsafe_code)]
//! Hardware-Aware Looped Transformer TPS Acceleration Engine (`exec::cross_loop`).
//!
//! Pure-inference scheduling, L2 SRAM residency planning, diagonal loop folding,
//! LoopCache cycle alignment, and hardware roofline estimation for looped transformers:
//! - [`GpuL2HardwareProfile`] & [`LoopedL2ResidencyPlanner`]: classifies looped working sets into
//!   whole-block persisting L2 pinning, 1–2 layer micro-loop L2 pinning, or HBM-bound cross-loop +
//!   self-speculative execution (`CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW` window/hit-ratio sizing).
//! - [`DynamicHaltingCompactor`] & [`CrossLoopBatchScheduler`]: merges active tokens across
//!   heterogeneous loop stages into one shared-weight GEMM wave while compacting out ACT-halted
//!   and Engram-bypassed tokens.
//! - [`ContinuousDepthBatcher`]: loop-step granularity slot refill that immediately backfills
//!   vacated slots from a waiting queue at `loop = 0` without iteration-level bubbles.
//! - [`LoopFoldPlanner`]: causal diagonal wavefront folding (`t + k == wave`) reducing sequential
//!   HBM weight reads from `T * K` to `T + K - 1` even at batch size 1.
//! - [`LoopCacheCycleBatcher`]: aligns pending `Draft` and `Verify` tokens to their nearest
//!   matching recurrent KV-cache cycle slot for single-HBM-read co-execution.
//! - [`LoopedTpsRooflineEstimator`]: closed-form hardware roofline estimator quantifying HBM
//!   traffic speedup, decode TPS, and Time-to-Solution speedup with latent CoT token reduction.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use synop_compute::ComputeContext;
use synop_hal::{
    DeviceBuffer, L2AccessPolicyWindow, L2CacheCapabilities, StreamL2PinGuard,
};

use crate::core::sched::{ServeError, ServeResult};
use crate::exec::composable_kv::RecurrentKvCacheMode;

const MIB: usize = 1024 * 1024;
const L2_SAFE_HEADROOM_NUM: usize = 9;
const L2_SAFE_HEADROOM_DEN: usize = 10;
const MAX_MICRO_LOOP_CHUNK_LAYERS: usize = 2;

// ============================================================================
// Pillar 1 & 2: GPU L2 Hardware Profile & Looped L2 Residency Planner
// ============================================================================

/// Hardware L2 SRAM, CUDA persisting-L2 window limits, and HBM/L2 bandwidth profile.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuL2HardwareProfile {
    pub name: &'static str,
    pub l2_bytes: usize,
    pub max_persisting_l2_bytes: usize,
    pub max_window_bytes: usize,
    pub hbm_bandwidth_gbps: f64,
    pub l2_bandwidth_gbps: f64,
}

impl GpuL2HardwareProfile {
    /// NVIDIA H100 SXM5 (50 MiB L2, 38 MiB persisting L2, 3.35 TB/s HBM3).
    pub const fn h100_sxm() -> Self {
        Self {
            name: "NVIDIA H100 SXM",
            l2_bytes: 50 * MIB,
            max_persisting_l2_bytes: 38 * MIB,
            max_window_bytes: 128 * MIB,
            hbm_bandwidth_gbps: 3_350.0,
            l2_bandwidth_gbps: 12_000.0,
        }
    }

    /// NVIDIA RTX 4090 (72 MiB L2, 54 MiB persisting L2, 1.008 TB/s GDDR6X).
    pub const fn rtx_4090() -> Self {
        Self {
            name: "NVIDIA RTX 4090",
            l2_bytes: 72 * MIB,
            max_persisting_l2_bytes: 54 * MIB,
            max_window_bytes: 128 * MIB,
            hbm_bandwidth_gbps: 1_008.0,
            l2_bandwidth_gbps: 4_800.0,
        }
    }

    /// NVIDIA RTX 5090 (96 MiB L2, 72 MiB persisting L2, 1.792 TB/s GDDR7).
    pub const fn rtx_5090() -> Self {
        Self {
            name: "NVIDIA RTX 5090",
            l2_bytes: 96 * MIB,
            max_persisting_l2_bytes: 72 * MIB,
            max_window_bytes: 128 * MIB,
            hbm_bandwidth_gbps: 1_792.0,
            l2_bandwidth_gbps: 6_500.0,
        }
    }

    /// NVIDIA RTX 6000 Ada Generation (96 MiB L2, 72 MiB persisting L2, 960 GB/s GDDR6 ECC).
    pub const fn rtx_a6000_ada() -> Self {
        Self {
            name: "NVIDIA RTX 6000 Ada",
            l2_bytes: 96 * MIB,
            max_persisting_l2_bytes: 72 * MIB,
            max_window_bytes: 128 * MIB,
            hbm_bandwidth_gbps: 960.0,
            l2_bandwidth_gbps: 5_000.0,
        }
    }

    /// NVIDIA Blackwell B200 (126 MiB L2, 96 MiB persisting L2, 8.0 TB/s HBM3e).
    pub const fn blackwell_b200() -> Self {
        Self {
            name: "NVIDIA Blackwell B200",
            l2_bytes: 126 * MIB,
            max_persisting_l2_bytes: 96 * MIB,
            max_window_bytes: 128 * MIB,
            hbm_bandwidth_gbps: 8_000.0,
            l2_bandwidth_gbps: 24_000.0,
        }
    }

    /// Creates a validated custom GPU L2 / memory bandwidth hardware profile.
    pub fn custom(
        l2_bytes: usize,
        max_persisting_bytes: usize,
        max_window_bytes: usize,
        hbm_bandwidth_gbps: f64,
        l2_bandwidth_gbps: f64,
    ) -> ServeResult<Self> {
        let profile = Self {
            name: "custom",
            l2_bytes,
            max_persisting_l2_bytes: max_persisting_bytes,
            max_window_bytes,
            hbm_bandwidth_gbps,
            l2_bandwidth_gbps,
        };
        profile.validate()?;
        Ok(profile)
    }

    /// Builds a hardware L2 profile directly from a live L0 `synop-hal` device probe.
    ///
    /// Returns `None` when the backend does not expose CUDA persisting-L2 pinning support.
    pub fn from_hal_capabilities(
        caps: &L2CacheCapabilities,
        hbm_bandwidth_gbps: f64,
        l2_bandwidth_gbps: f64,
    ) -> Option<Self> {
        if !caps.supports_l2_pinning
            || caps.l2_cache_bytes == 0
            || caps.max_persisting_l2_bytes == 0
            || caps.max_access_policy_window_bytes == 0
        {
            return None;
        }
        Self::custom(
            caps.l2_cache_bytes,
            caps.max_persisting_l2_bytes.min(caps.l2_cache_bytes),
            caps.max_access_policy_window_bytes,
            hbm_bandwidth_gbps,
            l2_bandwidth_gbps.max(hbm_bandwidth_gbps),
        )
        .ok()
    }

    /// Validates all hardware capacities and bandwidth invariants.
    pub fn validate(&self) -> ServeResult<()> {
        if self.l2_bytes == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "GpuL2HardwareProfile::l2_bytes must be > 0",
            });
        }
        if self.max_persisting_l2_bytes == 0 || self.max_persisting_l2_bytes > self.l2_bytes {
            return Err(ServeError::InvalidConfig {
                reason: "GpuL2HardwareProfile::max_persisting_l2_bytes must be in 1..=l2_bytes",
            });
        }
        if self.max_window_bytes == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "GpuL2HardwareProfile::max_window_bytes must be > 0",
            });
        }
        if !self.hbm_bandwidth_gbps.is_finite() || self.hbm_bandwidth_gbps <= 0.0 {
            return Err(ServeError::InvalidConfig {
                reason: "GpuL2HardwareProfile::hbm_bandwidth_gbps must be finite and > 0",
            });
        }
        if !self.l2_bandwidth_gbps.is_finite() || self.l2_bandwidth_gbps < self.hbm_bandwidth_gbps {
            return Err(ServeError::InvalidConfig {
                reason: "GpuL2HardwareProfile::l2_bandwidth_gbps must be finite and >= hbm_bandwidth_gbps",
            });
        }
        Ok(())
    }

    /// Effective persisting L2 budget enforcing both `max_persisting_l2_bytes` and 90% L2 headroom.
    pub const fn safe_persisting_l2_budget(&self) -> usize {
        let ninety_pct = (self.l2_bytes / L2_SAFE_HEADROOM_DEN)
            .saturating_mul(L2_SAFE_HEADROOM_NUM)
            .saturating_add(
                ((self.l2_bytes % L2_SAFE_HEADROOM_DEN) * L2_SAFE_HEADROOM_NUM)
                    / L2_SAFE_HEADROOM_DEN,
            );
        if self.max_persisting_l2_bytes < ninety_pct {
            self.max_persisting_l2_bytes
        } else {
            ninety_pct
        }
    }
}

/// Looped core block weight working-set specification (dense core + active routed experts).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoopedWorkingSetSpec {
    pub core_layers: usize,
    pub dense_params_per_core_layer: u64,
    pub active_experts_per_loop: usize,
    pub params_per_expert: u64,
    pub bits_per_weight: f64,
    pub supports_micro_loop: bool,
    pub max_loops: usize,
}

impl LoopedWorkingSetSpec {
    /// Validates geometry, parameter counts, quantization bitwidth, and loop budget.
    pub fn validate(&self) -> ServeResult<()> {
        if self.core_layers == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "LoopedWorkingSetSpec::core_layers must be > 0",
            });
        }
        if self.max_loops == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "LoopedWorkingSetSpec::max_loops must be > 0",
            });
        }
        if !self.bits_per_weight.is_finite()
            || self.bits_per_weight <= 0.0
            || self.bits_per_weight > 64.0
        {
            return Err(ServeError::InvalidConfig {
                reason: "LoopedWorkingSetSpec::bits_per_weight must be finite in (0.0, 64.0]",
            });
        }
        let total_params = self.total_active_params()?;
        if total_params == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "LoopedWorkingSetSpec must have > 0 active parameters",
            });
        }
        Ok(())
    }

    /// Exact active parameter count per loop pass (`core_layers * dense + active_experts * expert`).
    pub fn total_active_params(&self) -> ServeResult<u128> {
        let dense = (self.core_layers as u128)
            .checked_mul(self.dense_params_per_core_layer as u128)
            .ok_or(ServeError::InvalidConfig {
                reason: "dense parameter count overflowed u128",
            })?;
        let experts = (self.active_experts_per_loop as u128)
            .checked_mul(self.params_per_expert as u128)
            .ok_or(ServeError::InvalidConfig {
                reason: "expert parameter count overflowed u128",
            })?;
        dense.checked_add(experts).ok_or(ServeError::InvalidConfig {
            reason: "total active parameter count overflowed u128",
        })
    }

    /// Exact quantized working-set size in bytes for the full looped core block.
    pub fn total_working_set_bytes(&self) -> ServeResult<usize> {
        let total_params = self.total_active_params()?;
        bytes_from_params(total_params as f64, self.bits_per_weight)
    }

    /// Quantized working-set size in bytes for a single looped core layer (including amortized active experts).
    pub fn single_layer_bytes(&self) -> ServeResult<usize> {
        if self.core_layers == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "LoopedWorkingSetSpec::core_layers must be > 0",
            });
        }
        let expert_params_per_layer = ((self.active_experts_per_loop as f64)
            / (self.core_layers as f64))
            * (self.params_per_expert as f64);
        let single_layer_params = (self.dense_params_per_core_layer as f64) + expert_params_per_layer;
        bytes_from_params(single_layer_params, self.bits_per_weight)
    }
}

fn bytes_from_params(params: f64, bits_per_weight: f64) -> ServeResult<usize> {
    let raw = (params * (bits_per_weight / 8.0)).ceil();
    if !raw.is_finite() || raw < 1.0 || raw > (usize::MAX as f64) {
        return Err(ServeError::InvalidConfig {
            reason: "working set byte size must be finite and fit in usize",
        });
    }
    Ok(raw as usize)
}

/// Hardware-selected execution strategy for a looped transformer core block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LoopedExecutionStrategy {
    /// Entire quantized core block + active experts pin inside persisting L2 (`loops 2..K` bypass HBM).
    L2PinnedWholeBlock {
        working_set_bytes: usize,
        pin_window_bytes: usize,
        hit_ratio: f32,
    },
    /// Full block exceeds persisting L2, but 1–2 layer micro-loop chunks (`L1->L1->L1`) pin inside L2.
    L2PinnedMicroLoop {
        chunk_layers: usize,
        chunk_bytes: usize,
        pin_window_bytes: usize,
        hit_ratio: f32,
    },
    /// Working set overflows L2 even at single-layer granularity; mitigate with cross-loop batching + self-spec.
    HbmBoundCrossLoopAndSelfSpec {
        working_set_bytes: usize,
        l2_overflow_ratio: f64,
        recommended_draft_loops: usize,
        recommended_verify_tokens: usize,
    },
}

/// Complete L2 residency plan produced by [`LoopedL2ResidencyPlanner::plan`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoopedL2Plan {
    pub strategy: LoopedExecutionStrategy,
    pub total_core_working_set_bytes: usize,
    pub single_layer_bytes: usize,
    /// Fraction of the full working set that fits within the safe persisting L2 budget (`(0.0, 1.0]`).
    pub l2_fit_ratio: f64,
    /// Estimated fraction of total looped weight reads served from L2 SRAM (`[0.0, 1.0)`).
    pub estimated_l2_hit_fraction: f64,
    /// Bytes to request for CUDA persisting L2 pinning (`CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`).
    pub persisting_l2_request_bytes: usize,
}

impl LoopedL2Plan {
    /// Pins `buffer` on `ctx`'s active stream using CUDA L2 persistence when this plan selected
    /// whole-block or micro-loop L2 pinning and the active device supports L2 pinning.
    ///
    /// Returns `None` cleanly on CPU/unsupported backends or when the plan is HBM-bound.
    pub fn try_pin_buffer<'a>(
        &self,
        ctx: &'a ComputeContext,
        buffer: &dyn DeviceBuffer,
    ) -> Option<StreamL2PinGuard<'a>> {
        let (window_bytes, hit_ratio) = match self.strategy {
            LoopedExecutionStrategy::L2PinnedWholeBlock {
                pin_window_bytes,
                hit_ratio,
                ..
            }
            | LoopedExecutionStrategy::L2PinnedMicroLoop {
                pin_window_bytes,
                hit_ratio,
                ..
            } => (pin_window_bytes, hit_ratio),
            LoopedExecutionStrategy::HbmBoundCrossLoopAndSelfSpec { .. } => return None,
        };
        let device = ctx.device();
        let caps = device.l2_cache_capabilities();
        if !caps.supports_l2_pinning || buffer.byte_len() == 0 {
            return None;
        }
        let num_bytes = window_bytes
            .min(buffer.byte_len())
            .min(caps.max_access_policy_window_bytes);
        if num_bytes == 0 {
            return None;
        }
        let _ = device.set_persisting_l2_cache_size(
            self.persisting_l2_request_bytes
                .min(caps.max_persisting_l2_bytes),
        );
        let window =
            L2AccessPolicyWindow::persisting(buffer.raw_ptr() as u64, num_bytes, hit_ratio).ok()?;
        StreamL2PinGuard::pin(device.as_ref(), ctx.stream().as_ref(), window).ok()
    }
}

/// Deterministic hardware planner deciding between whole-block L2 pinning, micro-loop L2 pinning,
/// and HBM-bound cross-loop + self-speculative execution.
pub struct LoopedL2ResidencyPlanner;

impl LoopedL2ResidencyPlanner {
    /// Computes an exact L2 residency and execution strategy plan for `(hw, ws)`.
    pub fn plan(hw: &GpuL2HardwareProfile, ws: &LoopedWorkingSetSpec) -> ServeResult<LoopedL2Plan> {
        hw.validate()?;
        ws.validate()?;

        let total_bytes = ws.total_working_set_bytes()?;
        let single_layer_bytes = ws.single_layer_bytes()?;
        let safe_budget = hw.safe_persisting_l2_budget();
        let l2_fit_ratio = ((safe_budget as f64) / (total_bytes as f64)).min(1.0);
        let repeat_loop_fraction = if ws.max_loops > 1 {
            ((ws.max_loops - 1) as f64) / (ws.max_loops as f64)
        } else {
            0.0
        };

        // 1. Whole-block L2 residency when core + active experts fit within safe persisting L2 budget.
        if total_bytes <= safe_budget {
            let pin_window_bytes = total_bytes.min(hw.max_window_bytes);
            let persisting_ratio = (hw.max_persisting_l2_bytes as f64) / (total_bytes as f64);
            let window_coverage = (pin_window_bytes as f64) / (total_bytes as f64);
            let hit_ratio = persisting_ratio.min(window_coverage).min(1.0) as f32;
            let estimated_l2_hit_fraction = repeat_loop_fraction * (hit_ratio as f64);
            return Ok(LoopedL2Plan {
                strategy: LoopedExecutionStrategy::L2PinnedWholeBlock {
                    working_set_bytes: total_bytes,
                    pin_window_bytes,
                    hit_ratio,
                },
                total_core_working_set_bytes: total_bytes,
                single_layer_bytes,
                l2_fit_ratio,
                estimated_l2_hit_fraction,
                persisting_l2_request_bytes: pin_window_bytes.min(safe_budget),
            });
        }

        // 2. Micro-loop L2 pinning (1..=2 layer chunks) when supported by the model architecture.
        if ws.supports_micro_loop && single_layer_bytes <= safe_budget {
            let max_chunk = ws.core_layers.min(MAX_MICRO_LOOP_CHUNK_LAYERS);
            let mut best_chunk_layers = 1usize;
            let mut best_chunk_bytes = single_layer_bytes;
            for layers in (1..=max_chunk).rev() {
                let candidate_bytes = single_layer_bytes.saturating_mul(layers).min(total_bytes);
                if candidate_bytes <= safe_budget {
                    best_chunk_layers = layers;
                    best_chunk_bytes = candidate_bytes;
                    break;
                }
            }
            let pin_window_bytes = best_chunk_bytes.min(hw.max_window_bytes);
            let persisting_ratio = (hw.max_persisting_l2_bytes as f64) / (best_chunk_bytes as f64);
            let window_coverage = (pin_window_bytes as f64) / (best_chunk_bytes as f64);
            let hit_ratio = persisting_ratio.min(window_coverage).min(1.0) as f32;
            let estimated_l2_hit_fraction = repeat_loop_fraction * (hit_ratio as f64);
            return Ok(LoopedL2Plan {
                strategy: LoopedExecutionStrategy::L2PinnedMicroLoop {
                    chunk_layers: best_chunk_layers,
                    chunk_bytes: best_chunk_bytes,
                    pin_window_bytes,
                    hit_ratio,
                },
                total_core_working_set_bytes: total_bytes,
                single_layer_bytes,
                l2_fit_ratio,
                estimated_l2_hit_fraction,
                persisting_l2_request_bytes: pin_window_bytes.min(safe_budget),
            });
        }

        // 3. HBM-bound fallback: cyclic full-block traversal thrashes L2 -> cross-loop + self-spec.
        let l2_overflow_ratio = (total_bytes as f64) / (hw.l2_bytes as f64);
        let recommended_draft_loops = 1usize;
        let recommended_verify_tokens = if l2_overflow_ratio >= 20.0 {
            8
        } else if l2_overflow_ratio >= 5.0 {
            6
        } else {
            4
        };

        Ok(LoopedL2Plan {
            strategy: LoopedExecutionStrategy::HbmBoundCrossLoopAndSelfSpec {
                working_set_bytes: total_bytes,
                l2_overflow_ratio,
                recommended_draft_loops,
                recommended_verify_tokens,
            },
            total_core_working_set_bytes: total_bytes,
            single_layer_bytes,
            l2_fit_ratio,
            estimated_l2_hit_fraction: 0.0,
            persisting_l2_request_bytes: 0,
        })
    }
}

// ============================================================================
// Pillar 1 & 3: Cross-Loop Batching + Dynamic ACT Halting + Engram Synergy
// ============================================================================

/// Outcome for a single token slot after completing one loop step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HaltDecision {
    Continue,
    HaltedByAct,
    HaltedByBudget,
    SkippedByEngram,
}

/// Active or completed token slot tracked by [`CrossLoopBatchScheduler`] and [`ContinuousDepthBatcher`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossLoopTokenSlot {
    pub slot_id: usize,
    pub seq_id: u64,
    pub token_pos: u32,
    pub current_loop: usize,
    pub min_loops: usize,
    pub target_loops: usize,
    pub cum_halt_prob: f32,
    pub halted: bool,
    pub engram_bypassed: bool,
}

/// Unified shared-weight GEMM execution wave merging all active tokens across distinct loop stages.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossLoopWave {
    pub active_slots: Vec<usize>,
    pub seq_ids: Vec<u64>,
    pub loop_indices: Vec<usize>,
    pub target_loops: Vec<usize>,
    pub distinct_loop_stages: usize,
    pub hbm_weight_reads_without_cross_loop: usize,
    pub hbm_weight_reads_with_cross_loop: usize,
    pub weight_reuse_factor: f64,
}

/// Per-wave compaction metrics quantifying ACT halting, Engram skipping, and HBM savings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossLoopCompactionReport {
    pub active_before: usize,
    pub halted_by_act: usize,
    pub halted_by_budget: usize,
    pub skipped_by_engram: usize,
    pub active_after: usize,
    pub mean_effective_loops: f64,
    pub hbm_read_reduction_fraction: f64,
}

/// Cumulative telemetry snapshot for [`CrossLoopBatchScheduler`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossLoopSchedulerStats {
    pub total_enqueued: usize,
    pub active_slots: usize,
    pub completed_slots: usize,
    pub waves_executed: usize,
    pub total_naive_hbm_weight_reads: usize,
    pub total_actual_hbm_weight_reads: usize,
    pub cumulative_weight_reuse_factor: f64,
    pub halted_by_act_total: usize,
    pub halted_by_budget_total: usize,
    pub skipped_by_engram_total: usize,
    pub mean_effective_loops: f64,
    pub token_loop_reduction_fraction: f64,
}

/// Token-level ACT halting & Engram early-skip compactor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicHaltingCompactor {
    halting_threshold: f32,
    engram_skip_threshold: f32,
}

impl DynamicHaltingCompactor {
    /// Creates a validated compactor with `halting_threshold` and `engram_skip_threshold` in `(0.0, 1.0]`.
    pub fn new(halting_threshold: f32, engram_skip_threshold: f32) -> ServeResult<Self> {
        if !halting_threshold.is_finite()
            || halting_threshold <= 0.0
            || halting_threshold > 1.0
        {
            return Err(ServeError::InvalidConfig {
                reason: "halting_threshold must be finite and in (0.0, 1.0]",
            });
        }
        if !engram_skip_threshold.is_finite()
            || engram_skip_threshold <= 0.0
            || engram_skip_threshold > 1.0
        {
            return Err(ServeError::InvalidConfig {
                reason: "engram_skip_threshold must be finite and in (0.0, 1.0]",
            });
        }
        Ok(Self {
            halting_threshold,
            engram_skip_threshold,
        })
    }

    pub const fn halting_threshold(&self) -> f32 {
        self.halting_threshold
    }

    pub const fn engram_skip_threshold(&self) -> f32 {
        self.engram_skip_threshold
    }

    /// Evaluates whether an Engram N-gram lookup confidence qualifies for immediate deep-loop bypass.
    pub fn should_engram_bypass(&self, engram_confidence: Option<f32>) -> ServeResult<bool> {
        match engram_confidence {
            None => Ok(false),
            Some(conf) => {
                if !conf.is_finite() || !(0.0..=1.0).contains(&conf) {
                    return Err(ServeError::InvalidConfig {
                        reason: "engram_confidence must be finite and in [0.0, 1.0]",
                    });
                }
                Ok(conf >= self.engram_skip_threshold)
            }
        }
    }

    /// Advances a single active token slot by one loop and returns its compaction decision.
    pub fn evaluate_slot_step(
        &self,
        slot: &mut CrossLoopTokenSlot,
        step_halt_prob: f32,
    ) -> ServeResult<HaltDecision> {
        if slot.halted {
            return Err(ServeError::InvalidConfig {
                reason: "cannot step an already halted token slot",
            });
        }
        if !step_halt_prob.is_finite() || !(0.0..=1.0).contains(&step_halt_prob) {
            return Err(ServeError::InvalidConfig {
                reason: "step_halt_prob must be finite and in [0.0, 1.0]",
            });
        }

        slot.current_loop = slot.current_loop.saturating_add(1);
        slot.cum_halt_prob = (slot.cum_halt_prob + step_halt_prob).min(1.0);

        if slot.engram_bypassed && slot.current_loop >= slot.target_loops {
            slot.halted = true;
            return Ok(HaltDecision::SkippedByEngram);
        }
        if slot.current_loop < slot.target_loops
            && slot.current_loop >= slot.min_loops
            && slot.cum_halt_prob >= self.halting_threshold
        {
            slot.halted = true;
            return Ok(HaltDecision::HaltedByAct);
        }
        if slot.current_loop >= slot.target_loops {
            slot.halted = true;
            return Ok(HaltDecision::HaltedByBudget);
        }

        Ok(HaltDecision::Continue)
    }

    /// Returns surviving unhalted slot IDs compacted into contiguous execution order.
    pub fn compact_active_slot_ids(slots: &[CrossLoopTokenSlot]) -> Vec<usize> {
        slots
            .iter()
            .filter(|s| !s.halted)
            .map(|s| s.slot_id)
            .collect()
    }
}

#[derive(Debug, Clone, Copy)]
struct TrackedSlot {
    slot: CrossLoopTokenSlot,
    original_target_loops: usize,
    taken: bool,
}

fn build_wave_from_slots(slots: &[&CrossLoopTokenSlot]) -> Option<CrossLoopWave> {
    if slots.is_empty() {
        return None;
    }
    let mut active_slots = Vec::with_capacity(slots.len());
    let mut seq_ids = Vec::with_capacity(slots.len());
    let mut loop_indices = Vec::with_capacity(slots.len());
    let mut target_loops = Vec::with_capacity(slots.len());
    let mut distinct_loops = BTreeSet::new();

    for slot in slots {
        active_slots.push(slot.slot_id);
        seq_ids.push(slot.seq_id);
        loop_indices.push(slot.current_loop);
        target_loops.push(slot.target_loops);
        distinct_loops.insert(slot.current_loop);
    }

    let distinct_loop_stages = distinct_loops.len();
    let hbm_weight_reads_without_cross_loop = distinct_loop_stages;
    let hbm_weight_reads_with_cross_loop = 1usize;
    let weight_reuse_factor =
        (hbm_weight_reads_without_cross_loop as f64) / (hbm_weight_reads_with_cross_loop as f64);

    Some(CrossLoopWave {
        active_slots,
        seq_ids,
        loop_indices,
        target_loops,
        distinct_loop_stages,
        hbm_weight_reads_without_cross_loop,
        hbm_weight_reads_with_cross_loop,
        weight_reuse_factor,
    })
}

/// Cross-Loop Batch Scheduler unifying tokens at heterogeneous loop stages into one GEMM wave
/// while applying dynamic ACT halting and Engram early-exit compaction.
#[derive(Debug, Clone)]
pub struct CrossLoopBatchScheduler {
    compactor: DynamicHaltingCompactor,
    slots: Vec<TrackedSlot>,
    waves_executed: usize,
    total_naive_hbm_weight_reads: usize,
    total_actual_hbm_weight_reads: usize,
    halted_by_act_total: usize,
    halted_by_budget_total: usize,
    skipped_by_engram_total: usize,
}

impl CrossLoopBatchScheduler {
    /// Creates a new scheduler with validated ACT halting and Engram skip thresholds.
    pub fn new(halting_threshold: f32, engram_skip_threshold: f32) -> ServeResult<Self> {
        let compactor = DynamicHaltingCompactor::new(halting_threshold, engram_skip_threshold)?;
        Ok(Self {
            compactor,
            slots: Vec::new(),
            waves_executed: 0,
            total_naive_hbm_weight_reads: 0,
            total_actual_hbm_weight_reads: 0,
            halted_by_act_total: 0,
            halted_by_budget_total: 0,
            skipped_by_engram_total: 0,
        })
    }

    /// Enqueues a new token starting at `current_loop = 0`.
    /// High-confidence Engram hits (`>= engram_skip_threshold`) immediately cap `target_loops = min_loops`.
    pub fn enqueue_token(
        &mut self,
        seq_id: u64,
        token_pos: u32,
        min_loops: usize,
        target_loops: usize,
        engram_confidence: Option<f32>,
    ) -> ServeResult<usize> {
        self.enqueue_token_at_loop(
            seq_id,
            token_pos,
            0,
            min_loops,
            target_loops,
            engram_confidence,
        )
    }

    /// Enqueues a token already at `initial_loop` (e.g., mid-flight staggered or resumed sequence).
    pub fn enqueue_token_at_loop(
        &mut self,
        seq_id: u64,
        token_pos: u32,
        initial_loop: usize,
        min_loops: usize,
        target_loops: usize,
        engram_confidence: Option<f32>,
    ) -> ServeResult<usize> {
        if min_loops == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "min_loops must be >= 1",
            });
        }
        if target_loops < min_loops {
            return Err(ServeError::InvalidConfig {
                reason: "target_loops must be >= min_loops",
            });
        }
        let engram_bypassed = self.compactor.should_engram_bypass(engram_confidence)?;
        let effective_target = if engram_bypassed {
            min_loops
        } else {
            target_loops
        };
        if initial_loop >= effective_target {
            return Err(ServeError::InvalidConfig {
                reason: "initial_loop must be < effective target_loops",
            });
        }

        let slot_id = self.slots.len();
        self.slots.push(TrackedSlot {
            slot: CrossLoopTokenSlot {
                slot_id,
                seq_id,
                token_pos,
                current_loop: initial_loop,
                min_loops,
                target_loops: effective_target,
                cum_halt_prob: 0.0,
                halted: false,
                engram_bypassed,
            },
            original_target_loops: target_loops,
            taken: false,
        });
        Ok(slot_id)
    }

    /// Gathers all currently unhalted slots across all loop stages into one shared-weight GEMM wave.
    pub fn next_cross_loop_wave(&self) -> Option<CrossLoopWave> {
        let active: Vec<&CrossLoopTokenSlot> = self
            .slots
            .iter()
            .filter(|t| !t.slot.halted)
            .map(|t| &t.slot)
            .collect();
        build_wave_from_slots(&active)
    }

    /// Advances all slots in `wave_slot_ids` by one loop, applies ACT/Engram halting compaction,
    /// and returns exact compaction & HBM savings telemetry.
    pub fn step_wave_and_compact(
        &mut self,
        wave_slot_ids: &[usize],
        step_halt_probs: &[f32],
    ) -> ServeResult<CrossLoopCompactionReport> {
        if wave_slot_ids.is_empty() {
            return Err(ServeError::InvalidConfig {
                reason: "wave_slot_ids must not be empty",
            });
        }
        if wave_slot_ids.len() != step_halt_probs.len() {
            return Err(ServeError::InvalidConfig {
                reason: "wave_slot_ids and step_halt_probs must have identical length",
            });
        }

        let mut seen = BTreeSet::new();
        let mut distinct_loops = BTreeSet::new();
        for (&slot_id, &halt_p) in wave_slot_ids.iter().zip(step_halt_probs.iter()) {
            if !seen.insert(slot_id) {
                return Err(ServeError::InvalidConfig {
                    reason: "duplicate slot_id in wave_slot_ids",
                });
            }
            if !halt_p.is_finite() || !(0.0..=1.0).contains(&halt_p) {
                return Err(ServeError::InvalidConfig {
                    reason: "step_halt_probs entries must be finite and in [0.0, 1.0]",
                });
            }
            let tracked = self.slots.get(slot_id).ok_or(ServeError::InvalidConfig {
                reason: "slot_id out of bounds",
            })?;
            if tracked.slot.halted {
                return Err(ServeError::InvalidConfig {
                    reason: "cannot step an already halted slot_id",
                });
            }
            distinct_loops.insert(tracked.slot.current_loop);
        }

        let active_before = self.slots.iter().filter(|t| !t.slot.halted).count();
        let mut halted_by_act = 0usize;
        let mut halted_by_budget = 0usize;
        let mut skipped_by_engram = 0usize;

        for (&slot_id, &halt_p) in wave_slot_ids.iter().zip(step_halt_probs.iter()) {
            let tracked = self.slots.get_mut(slot_id).ok_or(ServeError::InvalidConfig {
                reason: "slot_id out of bounds",
            })?;
            match self.compactor.evaluate_slot_step(&mut tracked.slot, halt_p)? {
                HaltDecision::Continue => {}
                HaltDecision::HaltedByAct => halted_by_act += 1,
                HaltDecision::HaltedByBudget => halted_by_budget += 1,
                HaltDecision::SkippedByEngram => skipped_by_engram += 1,
            }
        }

        self.waves_executed += 1;
        self.total_naive_hbm_weight_reads += distinct_loops.len();
        self.total_actual_hbm_weight_reads += 1;
        self.halted_by_act_total += halted_by_act;
        self.halted_by_budget_total += halted_by_budget;
        self.skipped_by_engram_total += skipped_by_engram;

        let active_after = self.slots.iter().filter(|t| !t.slot.halted).count();
        let mean_effective_loops = self.compute_mean_effective_loops();
        let hbm_read_reduction_fraction = self.compute_hbm_read_reduction_fraction();

        Ok(CrossLoopCompactionReport {
            active_before,
            halted_by_act,
            halted_by_budget,
            skipped_by_engram,
            active_after,
            mean_effective_loops,
            hbm_read_reduction_fraction,
        })
    }

    /// Drains and returns all newly completed (halted) slots that have not yet been taken.
    pub fn take_completed_slots(&mut self) -> Vec<CrossLoopTokenSlot> {
        let mut out = Vec::new();
        for tracked in &mut self.slots {
            if tracked.slot.halted && !tracked.taken {
                tracked.taken = true;
                out.push(tracked.slot);
            }
        }
        out
    }

    /// Returns a snapshot of all currently active (unhalted) slots.
    pub fn active_slots(&self) -> Vec<CrossLoopTokenSlot> {
        self.slots
            .iter()
            .filter(|t| !t.slot.halted)
            .map(|t| t.slot)
            .collect()
    }

    /// Returns cumulative scheduling, reuse, and halting telemetry.
    pub fn telemetry_summary(&self) -> CrossLoopSchedulerStats {
        let active_slots = self.slots.iter().filter(|t| !t.slot.halted).count();
        let completed_slots = self.slots.iter().filter(|t| t.slot.halted).count();
        let cumulative_weight_reuse_factor = if self.total_actual_hbm_weight_reads > 0 {
            (self.total_naive_hbm_weight_reads as f64) / (self.total_actual_hbm_weight_reads as f64)
        } else {
            1.0
        };
        let token_loop_reduction_fraction = self.compute_token_loop_reduction_fraction();

        CrossLoopSchedulerStats {
            total_enqueued: self.slots.len(),
            active_slots,
            completed_slots,
            waves_executed: self.waves_executed,
            total_naive_hbm_weight_reads: self.total_naive_hbm_weight_reads,
            total_actual_hbm_weight_reads: self.total_actual_hbm_weight_reads,
            cumulative_weight_reuse_factor,
            halted_by_act_total: self.halted_by_act_total,
            halted_by_budget_total: self.halted_by_budget_total,
            skipped_by_engram_total: self.skipped_by_engram_total,
            mean_effective_loops: self.compute_mean_effective_loops(),
            token_loop_reduction_fraction,
        }
    }

    fn compute_mean_effective_loops(&self) -> f64 {
        let mut completed_count = 0usize;
        let mut completed_loop_sum = 0usize;
        for tracked in &self.slots {
            if tracked.slot.halted {
                completed_count += 1;
                completed_loop_sum += tracked.slot.current_loop;
            }
        }
        if completed_count > 0 {
            return (completed_loop_sum as f64) / (completed_count as f64);
        }
        if self.slots.is_empty() {
            return 0.0;
        }
        let sum: usize = self.slots.iter().map(|t| t.slot.current_loop).sum();
        (sum as f64) / (self.slots.len() as f64)
    }

    fn compute_token_loop_reduction_fraction(&self) -> f64 {
        let original_sum: usize = self.slots.iter().map(|t| t.original_target_loops).sum();
        if original_sum == 0 {
            return 0.0;
        }
        let effective_sum: usize = self
            .slots
            .iter()
            .map(|t| {
                if t.slot.halted {
                    t.slot.current_loop
                } else {
                    t.slot.target_loops
                }
            })
            .sum();
        let saved = original_sum.saturating_sub(effective_sum);
        ((saved as f64) / (original_sum as f64)).clamp(0.0, 1.0)
    }

    fn compute_hbm_read_reduction_fraction(&self) -> f64 {
        let cross_loop_remaining = if self.total_naive_hbm_weight_reads > 0 {
            (self.total_actual_hbm_weight_reads as f64)
                / (self.total_naive_hbm_weight_reads as f64)
        } else {
            1.0
        };
        let halting_remaining = 1.0 - self.compute_token_loop_reduction_fraction();
        (1.0 - (cross_loop_remaining * halting_remaining)).clamp(0.0, 1.0)
    }
}

// ============================================================================
// Pillar 4: Closed-Form Hardware Roofline TPS Estimator
// ============================================================================

/// Inputs to [`LoopedTpsRooflineEstimator::estimate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoopedRooflineInput {
    pub hw: GpuL2HardwareProfile,
    pub ws: LoopedWorkingSetSpec,
    pub batch_size: usize,
    pub mean_effective_loops: f64,
    pub self_spec_draft_loops: usize,
    pub self_spec_verify_len: usize,
    pub self_spec_expected_accepted: f64,
    /// Output token count reduction from latent CoT reasoning (e.g., `0.44` for 44% shorter CoT).
    pub latent_cot_token_reduction: f64,
}

/// Quantitative hardware roofline output covering all 4 TPS acceleration pillars.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoopedRooflineReport {
    pub naive_hbm_bytes_per_tok: f64,
    pub optimized_hbm_bytes_per_tok: f64,
    pub hbm_traffic_speedup: f64,
    pub estimated_decode_tps: f64,
    pub time_to_solution_speedup: f64,
    pub l2_plan: LoopedL2Plan,
}

/// Closed-form deterministic hardware roofline model for looped transformer decode TPS.
pub struct LoopedTpsRooflineEstimator;

impl LoopedTpsRooflineEstimator {
    /// Estimates HBM traffic, decode TPS, and Time-to-Solution speedup across all 4 acceleration pillars.
    pub fn estimate(input: &LoopedRooflineInput) -> ServeResult<LoopedRooflineReport> {
        input.hw.validate()?;
        input.ws.validate()?;

        if input.batch_size == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "LoopedRooflineInput::batch_size must be >= 1",
            });
        }
        if !input.mean_effective_loops.is_finite()
            || input.mean_effective_loops <= 0.0
            || input.mean_effective_loops > (input.ws.max_loops as f64)
        {
            return Err(ServeError::InvalidConfig {
                reason: "mean_effective_loops must be finite in (0.0, ws.max_loops]",
            });
        }
        if input.self_spec_verify_len == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "self_spec_verify_len must be >= 1",
            });
        }
        if input.self_spec_draft_loops > input.ws.max_loops {
            return Err(ServeError::InvalidConfig {
                reason: "self_spec_draft_loops must be <= ws.max_loops",
            });
        }
        if !input.self_spec_expected_accepted.is_finite()
            || input.self_spec_expected_accepted < 0.0
            || input.self_spec_expected_accepted > (input.self_spec_verify_len as f64)
        {
            return Err(ServeError::InvalidConfig {
                reason: "self_spec_expected_accepted must be finite in [0.0, self_spec_verify_len]",
            });
        }
        if !input.latent_cot_token_reduction.is_finite()
            || !(0.0..1.0).contains(&input.latent_cot_token_reduction)
        {
            return Err(ServeError::InvalidConfig {
                reason: "latent_cot_token_reduction must be finite in [0.0, 1.0)",
            });
        }

        let l2_plan = LoopedL2ResidencyPlanner::plan(&input.hw, &input.ws)?;
        let w_bytes = l2_plan.total_core_working_set_bytes as f64;
        let k_max = input.ws.max_loops as f64;
        let k_eff = input.mean_effective_loops;

        // Naive un-optimized batch-1 decode streams full weights from HBM on every loop.
        let naive_hbm_bytes_per_tok = w_bytes * k_max;

        let l2_hit_ratio = match l2_plan.strategy {
            LoopedExecutionStrategy::L2PinnedWholeBlock { hit_ratio, .. }
            | LoopedExecutionStrategy::L2PinnedMicroLoop { hit_ratio, .. } => hit_ratio as f64,
            LoopedExecutionStrategy::HbmBoundCrossLoopAndSelfSpec { .. } => 0.0,
        };

        let split_hbm_and_l2 = |loops: f64| -> (f64, f64) {
            let cold_loops = loops.min(1.0);
            let repeat_loops = (loops - 1.0).max(0.0);
            let hbm_loops = cold_loops + repeat_loops * (1.0 - l2_hit_ratio);
            let l2_loops = repeat_loops * l2_hit_ratio;
            (w_bytes * hbm_loops, w_bytes * l2_loops)
        };

        let (cycle_hbm_bytes, cycle_l2_bytes, tokens_emitted) = if input.self_spec_draft_loops > 0 {
            let gamma = input.self_spec_verify_len as f64;
            let (draft_hbm_1, draft_l2_1) = split_hbm_and_l2(input.self_spec_draft_loops as f64);
            let (verify_hbm, verify_l2) = split_hbm_and_l2(k_eff);
            (
                gamma * draft_hbm_1 + verify_hbm,
                gamma * draft_l2_1 + verify_l2,
                1.0 + input.self_spec_expected_accepted,
            )
        } else {
            let (hbm, l2) = split_hbm_and_l2(k_eff);
            (hbm, l2, 1.0)
        };

        // Cross-loop batching amortizes each shared weight read across `batch_size` sequences.
        let denom = tokens_emitted * (input.batch_size as f64);
        let optimized_hbm_bytes_per_tok = cycle_hbm_bytes / denom;
        let optimized_l2_bytes_per_tok = cycle_l2_bytes / denom;

        let hbm_bw_bytes_per_s = input.hw.hbm_bandwidth_gbps * 1e9;
        let l2_bw_bytes_per_s = input.hw.l2_bandwidth_gbps * 1e9;

        let naive_time_per_tok_s = naive_hbm_bytes_per_tok / hbm_bw_bytes_per_s;
        let opt_time_per_tok_s = (optimized_hbm_bytes_per_tok / hbm_bw_bytes_per_s)
            + (optimized_l2_bytes_per_tok / l2_bw_bytes_per_s);

        if !opt_time_per_tok_s.is_finite() || opt_time_per_tok_s <= 0.0 {
            return Err(ServeError::InvalidConfig {
                reason: "roofline time estimate must be strictly positive and finite",
            });
        }

        let hbm_traffic_speedup = naive_hbm_bytes_per_tok / optimized_hbm_bytes_per_tok;
        let estimated_decode_tps = 1.0 / opt_time_per_tok_s;
        let decode_tps_speedup = naive_time_per_tok_s / opt_time_per_tok_s;
        let time_to_solution_speedup =
            decode_tps_speedup / (1.0 - input.latent_cot_token_reduction);

        if !hbm_traffic_speedup.is_finite()
            || !estimated_decode_tps.is_finite()
            || !time_to_solution_speedup.is_finite()
        {
            return Err(ServeError::InvalidConfig {
                reason: "roofline metrics overflowed finite floating-point range",
            });
        }

        Ok(LoopedRooflineReport {
            naive_hbm_bytes_per_tok,
            optimized_hbm_bytes_per_tok,
            hbm_traffic_speedup,
            estimated_decode_tps,
            time_to_solution_speedup,
            l2_plan,
        })
    }
}

// ============================================================================
// Systems Mechanism 1: Continuous Depth Batching (CDB — Loop-Step Slot Refill)
// ============================================================================

/// Token waiting to enter an active execution slot in [`ContinuousDepthBatcher`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PendingDepthToken {
    pub seq_id: u64,
    pub token_pos: u32,
    pub min_loops: usize,
    pub target_loops: usize,
    pub engram_confidence: Option<f32>,
}

/// Per-loop-step report emitted by [`ContinuousDepthBatcher::step_cdb_wave`].
#[derive(Debug, Clone, PartialEq)]
pub struct CdbStepReport {
    pub wave: CrossLoopWave,
    pub compaction: CrossLoopCompactionReport,
    pub newly_completed: Vec<CrossLoopTokenSlot>,
    pub refilled_slot_ids: Vec<usize>,
    pub active_after_refill: usize,
    pub waiting_remaining: usize,
    pub step_slot_utilization: f64,
    pub cumulative_slot_utilization_ratio: f64,
    pub refills_performed_total: usize,
    pub bubbles_avoided_total: usize,
}

/// Cumulative utilization and refill metrics for [`ContinuousDepthBatcher`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CdbStats {
    pub max_active_slots: usize,
    pub total_loop_steps: usize,
    pub active_slots: usize,
    pub waiting_tokens: usize,
    pub completed_tokens: usize,
    pub slot_utilization_ratio: f64,
    pub refills_performed: usize,
    pub bubbles_avoided: usize,
    pub total_naive_hbm_reads: usize,
    pub total_actual_hbm_reads: usize,
    pub cumulative_weight_reuse_factor: f64,
}

#[derive(Debug, Clone, Copy)]
struct ActiveCdbEntry {
    slot: CrossLoopTokenSlot,
    original_target_loops: usize,
}

/// Continuous Depth Batcher (CDB): refills vacated active slots at **loop-step granularity**
/// from `waiting_queue` at `loop = 0` so surviving tokens advance to `loop + 1` in the same
/// unified shared-weight GEMM wave without waiting for the slowest token in the batch.
#[derive(Debug, Clone)]
pub struct ContinuousDepthBatcher {
    max_active_slots: usize,
    compactor: DynamicHaltingCompactor,
    active: Vec<ActiveCdbEntry>,
    waiting_queue: VecDeque<PendingDepthToken>,
    next_slot_id: usize,
    total_loop_steps: usize,
    total_active_slot_steps: usize,
    completed_tokens: usize,
    completed_loops_sum: usize,
    completed_original_target_sum: usize,
    refills_performed: usize,
    bubbles_avoided: usize,
    total_naive_hbm_reads: usize,
    total_actual_hbm_reads: usize,
}

impl ContinuousDepthBatcher {
    /// Creates a CDB scheduler with fixed active batch width `max_active_slots`.
    pub fn new(
        max_active_slots: usize,
        halting_threshold: f32,
        engram_skip_threshold: f32,
    ) -> ServeResult<Self> {
        if max_active_slots == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "ContinuousDepthBatcher::max_active_slots must be >= 1",
            });
        }
        let compactor = DynamicHaltingCompactor::new(halting_threshold, engram_skip_threshold)?;
        Ok(Self {
            max_active_slots,
            compactor,
            active: Vec::with_capacity(max_active_slots),
            waiting_queue: VecDeque::new(),
            next_slot_id: 0,
            total_loop_steps: 0,
            total_active_slot_steps: 0,
            completed_tokens: 0,
            completed_loops_sum: 0,
            completed_original_target_sum: 0,
            refills_performed: 0,
            bubbles_avoided: 0,
            total_naive_hbm_reads: 0,
            total_actual_hbm_reads: 0,
        })
    }

    /// Submits a token. Admits immediately into an open active slot if available (`Ok(true)`),
    /// otherwise queues it in `waiting_queue` (`Ok(false)`) for immediate loop-step refill.
    pub fn submit_token(&mut self, token: PendingDepthToken) -> ServeResult<bool> {
        self.validate_pending_token(&token)?;
        if self.active.len() < self.max_active_slots {
            let entry = self.materialize_entry(token)?;
            self.active.push(entry);
            Ok(true)
        } else {
            self.waiting_queue.push_back(token);
            Ok(false)
        }
    }

    /// Inspects the unified cross-loop wave covering all currently active slots.
    pub fn peek_next_wave(&self) -> Option<CrossLoopWave> {
        let refs: Vec<&CrossLoopTokenSlot> = self.active.iter().map(|e| &e.slot).collect();
        build_wave_from_slots(&refs)
    }

    /// Executes one unified shared-weight loop step across all active slots, compacts out
    /// early-halted/Engram-skipped/completed tokens, and immediately refills vacated slots from
    /// `waiting_queue` at `current_loop = 0` for the very next loop step.
    pub fn step_cdb_wave(&mut self, step_halt_probs: &[f32]) -> ServeResult<CdbStepReport> {
        if self.active.is_empty() {
            return Err(ServeError::InvalidConfig {
                reason: "cannot step CDB wave when no active slots exist",
            });
        }
        if step_halt_probs.len() != self.active.len() {
            return Err(ServeError::InvalidConfig {
                reason: "step_halt_probs length must match active slot count",
            });
        }
        for &p in step_halt_probs {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(ServeError::InvalidConfig {
                    reason: "step_halt_probs entries must be finite and in [0.0, 1.0]",
                });
            }
        }

        let wave = self
            .peek_next_wave()
            .ok_or(ServeError::InvalidConfig {
                reason: "active batch unexpectedly empty",
            })?;
        let active_before = self.active.len();

        let mut halted_by_act = 0usize;
        let mut halted_by_budget = 0usize;
        let mut skipped_by_engram = 0usize;
        let mut newly_completed = Vec::new();
        let mut survivors = Vec::with_capacity(self.active.len());

        for (mut entry, &halt_p) in self.active.drain(..).zip(step_halt_probs.iter()) {
            match self.compactor.evaluate_slot_step(&mut entry.slot, halt_p)? {
                HaltDecision::Continue => {
                    survivors.push(entry);
                }
                HaltDecision::HaltedByAct => {
                    halted_by_act += 1;
                    self.completed_tokens += 1;
                    self.completed_loops_sum += entry.slot.current_loop;
                    self.completed_original_target_sum += entry.original_target_loops;
                    newly_completed.push(entry.slot);
                }
                HaltDecision::HaltedByBudget => {
                    halted_by_budget += 1;
                    self.completed_tokens += 1;
                    self.completed_loops_sum += entry.slot.current_loop;
                    self.completed_original_target_sum += entry.original_target_loops;
                    newly_completed.push(entry.slot);
                }
                HaltDecision::SkippedByEngram => {
                    skipped_by_engram += 1;
                    self.completed_tokens += 1;
                    self.completed_loops_sum += entry.slot.current_loop;
                    self.completed_original_target_sum += entry.original_target_loops;
                    newly_completed.push(entry.slot);
                }
            }
        }

        let active_after = survivors.len();
        let max_survivor_remaining_loops = survivors
            .iter()
            .map(|e| e.slot.target_loops.saturating_sub(e.slot.current_loop))
            .max()
            .unwrap_or(0);

        self.active = survivors;

        // Immediately refill vacated slots at `loop = 0` from waiting_queue!
        let mut refilled_slot_ids = Vec::new();
        while self.active.len() < self.max_active_slots {
            let Some(next_token) = self.waiting_queue.pop_front() else {
                break;
            };
            let entry = self.materialize_entry(next_token)?;
            let new_slot_id = entry.slot.slot_id;
            if max_survivor_remaining_loops > 0 {
                self.bubbles_avoided +=
                    max_survivor_remaining_loops.min(entry.slot.target_loops);
            }
            self.active.push(entry);
            refilled_slot_ids.push(new_slot_id);
            self.refills_performed += 1;
        }

        self.total_loop_steps += 1;
        self.total_active_slot_steps += active_before;
        self.total_naive_hbm_reads += wave.hbm_weight_reads_without_cross_loop;
        self.total_actual_hbm_reads += wave.hbm_weight_reads_with_cross_loop;

        let step_slot_utilization = (active_before as f64) / (self.max_active_slots as f64);
        let cumulative_slot_utilization_ratio = self.slot_utilization_ratio();
        let mean_effective_loops = self.mean_effective_loops();
        let hbm_read_reduction_fraction = self.hbm_read_reduction_fraction();

        let compaction = CrossLoopCompactionReport {
            active_before,
            halted_by_act,
            halted_by_budget,
            skipped_by_engram,
            active_after,
            mean_effective_loops,
            hbm_read_reduction_fraction,
        };

        Ok(CdbStepReport {
            wave,
            compaction,
            newly_completed,
            refilled_slot_ids,
            active_after_refill: self.active.len(),
            waiting_remaining: self.waiting_queue.len(),
            step_slot_utilization,
            cumulative_slot_utilization_ratio,
            refills_performed_total: self.refills_performed,
            bubbles_avoided_total: self.bubbles_avoided,
        })
    }

    pub fn is_idle(&self) -> bool {
        self.active.is_empty() && self.waiting_queue.is_empty()
    }

    pub fn active_slots(&self) -> Vec<CrossLoopTokenSlot> {
        self.active.iter().map(|e| e.slot).collect()
    }

    pub fn stats(&self) -> CdbStats {
        let cumulative_weight_reuse_factor = if self.total_actual_hbm_reads > 0 {
            (self.total_naive_hbm_reads as f64) / (self.total_actual_hbm_reads as f64)
        } else {
            1.0
        };
        CdbStats {
            max_active_slots: self.max_active_slots,
            total_loop_steps: self.total_loop_steps,
            active_slots: self.active.len(),
            waiting_tokens: self.waiting_queue.len(),
            completed_tokens: self.completed_tokens,
            slot_utilization_ratio: self.slot_utilization_ratio(),
            refills_performed: self.refills_performed,
            bubbles_avoided: self.bubbles_avoided,
            total_naive_hbm_reads: self.total_naive_hbm_reads,
            total_actual_hbm_reads: self.total_actual_hbm_reads,
            cumulative_weight_reuse_factor,
        }
    }

    fn validate_pending_token(&self, token: &PendingDepthToken) -> ServeResult<()> {
        if token.min_loops == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "PendingDepthToken::min_loops must be >= 1",
            });
        }
        if token.target_loops < token.min_loops {
            return Err(ServeError::InvalidConfig {
                reason: "PendingDepthToken::target_loops must be >= min_loops",
            });
        }
        let _ = self.compactor.should_engram_bypass(token.engram_confidence)?;
        Ok(())
    }

    fn materialize_entry(&mut self, token: PendingDepthToken) -> ServeResult<ActiveCdbEntry> {
        let engram_bypassed = self.compactor.should_engram_bypass(token.engram_confidence)?;
        let effective_target = if engram_bypassed {
            token.min_loops
        } else {
            token.target_loops
        };
        let slot_id = self.next_slot_id;
        self.next_slot_id = self.next_slot_id.saturating_add(1);
        Ok(ActiveCdbEntry {
            slot: CrossLoopTokenSlot {
                slot_id,
                seq_id: token.seq_id,
                token_pos: token.token_pos,
                current_loop: 0,
                min_loops: token.min_loops,
                target_loops: effective_target,
                cum_halt_prob: 0.0,
                halted: false,
                engram_bypassed,
            },
            original_target_loops: token.target_loops,
        })
    }

    fn slot_utilization_ratio(&self) -> f64 {
        if self.total_loop_steps == 0 {
            return 0.0;
        }
        let capacity_steps = self.total_loop_steps.saturating_mul(self.max_active_slots);
        (self.total_active_slot_steps as f64) / (capacity_steps as f64)
    }

    fn mean_effective_loops(&self) -> f64 {
        if self.completed_tokens > 0 {
            (self.completed_loops_sum as f64) / (self.completed_tokens as f64)
        } else if self.active.is_empty() {
            0.0
        } else {
            let sum: usize = self.active.iter().map(|e| e.slot.current_loop).sum();
            (sum as f64) / (self.active.len() as f64)
        }
    }

    fn hbm_read_reduction_fraction(&self) -> f64 {
        let cross_loop_remaining = if self.total_naive_hbm_reads > 0 {
            (self.total_actual_hbm_reads as f64) / (self.total_naive_hbm_reads as f64)
        } else {
            1.0
        };
        let orig_total = self.completed_original_target_sum
            + self
                .active
                .iter()
                .map(|e| e.original_target_loops)
                .sum::<usize>();
        let eff_total = self.completed_loops_sum
            + self.active.iter().map(|e| e.slot.target_loops).sum::<usize>();
        let halting_remaining = if orig_total > 0 {
            (eff_total as f64) / (orig_total as f64)
        } else {
            1.0
        };
        (1.0 - (cross_loop_remaining * halting_remaining)).clamp(0.0, 1.0)
    }
}

// ============================================================================
// Systems Mechanism 2: Parallel Loop Folding (Diagonal Wavefront Folding)
// ============================================================================

/// Single `(token_idx, loop_idx)` execution unit inside a diagonal wavefront.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LoopFoldEntry {
    pub token_idx: usize,
    pub loop_idx: usize,
}

/// One shared-weight diagonal wavefront batch where all entries are mutually independent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopFoldWave {
    pub wave_step: usize,
    pub pairs: Vec<LoopFoldEntry>,
}

/// Complete causal diagonal wavefront schedule reducing sequential HBM reads from `T * K` to `T + K - 1`.
#[derive(Debug, Clone, PartialEq)]
pub struct LoopFoldSchedule {
    pub total_tokens: usize,
    pub num_loops: usize,
    pub naive_sequential_stages: usize,
    pub folded_stages: usize,
    pub stage_reduction_factor: f64,
    pub waves: Vec<LoopFoldWave>,
}

impl LoopFoldSchedule {
    /// Verifies that every `(t, k)` appears exactly once and respects strict causal ordering:
    /// `wave(t', k') < wave(t, k)` whenever `t' <= t && k' <= k && (t', k') != (t, k)`.
    pub fn verify_causal_ordering(&self) -> ServeResult<()> {
        let total_cells =
            self.total_tokens
                .checked_mul(self.num_loops)
                .ok_or(ServeError::InvalidConfig {
                    reason: "total_tokens * num_loops overflowed usize",
                })?;
        let mut cell_wave = vec![None::<usize>; total_cells];

        for (idx, wave) in self.waves.iter().enumerate() {
            if wave.wave_step != idx {
                return Err(ServeError::InvalidConfig {
                    reason: "wave_step indices must be contiguous starting at 0",
                });
            }
            if wave.pairs.is_empty() {
                return Err(ServeError::InvalidConfig {
                    reason: "diagonal wavefront must not be empty",
                });
            }
            for entry in &wave.pairs {
                if entry.token_idx >= self.total_tokens || entry.loop_idx >= self.num_loops {
                    return Err(ServeError::InvalidConfig {
                        reason: "LoopFoldEntry out of schedule bounds",
                    });
                }
                let flat = entry.token_idx * self.num_loops + entry.loop_idx;
                if cell_wave[flat].is_some() {
                    return Err(ServeError::InvalidConfig {
                        reason: "duplicate (token_idx, loop_idx) in LoopFoldSchedule",
                    });
                }
                cell_wave[flat] = Some(wave.wave_step);
            }
        }

        for t in 0..self.total_tokens {
            for k in 0..self.num_loops {
                let w = cell_wave[t * self.num_loops + k].ok_or(ServeError::InvalidConfig {
                    reason: "missing (token_idx, loop_idx) in LoopFoldSchedule",
                })?;
                if t > 0 {
                    let prev_tok_w = cell_wave[(t - 1) * self.num_loops + k].ok_or(
                        ServeError::InvalidConfig {
                            reason: "missing causal predecessor (t-1, k)",
                        },
                    )?;
                    if prev_tok_w >= w {
                        return Err(ServeError::InvalidConfig {
                            reason: "causal token dependency violated: wave(t-1, k) >= wave(t, k)",
                        });
                    }
                }
                if k > 0 {
                    let prev_loop_w = cell_wave[t * self.num_loops + (k - 1)].ok_or(
                        ServeError::InvalidConfig {
                            reason: "missing loop predecessor (t, k-1)",
                        },
                    )?;
                    if prev_loop_w >= w {
                        return Err(ServeError::InvalidConfig {
                            reason: "causal loop dependency violated: wave(t, k-1) >= wave(t, k)",
                        });
                    }
                }
            }
        }
        Ok(())
    }
}

/// Planner for Parallel Loop Transformers / Diagonal Wavefront Folding.
pub struct LoopFoldPlanner;

impl LoopFoldPlanner {
    /// Plans diagonal wavefront batches `(t, k)` satisfying `t + k == d` (with optional `max_fold_width`).
    pub fn plan(
        num_tokens: usize,
        num_loops: usize,
        max_fold_width: Option<usize>,
    ) -> ServeResult<LoopFoldSchedule> {
        if num_tokens == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "LoopFoldPlanner::num_tokens must be >= 1",
            });
        }
        if num_loops == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "LoopFoldPlanner::num_loops must be >= 1",
            });
        }
        if let Some(width) = max_fold_width {
            if width == 0 {
                return Err(ServeError::InvalidConfig {
                    reason: "LoopFoldPlanner::max_fold_width must be >= 1 when specified",
                });
            }
        }

        let naive_sequential_stages =
            num_tokens
                .checked_mul(num_loops)
                .ok_or(ServeError::InvalidConfig {
                    reason: "num_tokens * num_loops overflowed usize",
                })?;
        let num_diagonals = num_tokens
            .checked_add(num_loops)
            .and_then(|s| s.checked_sub(1))
            .ok_or(ServeError::InvalidConfig {
                reason: "num_tokens + num_loops - 1 overflowed usize",
            })?;

        let mut waves = Vec::with_capacity(num_diagonals);
        for d in 0..num_diagonals {
            let t_min = d.saturating_sub(num_loops - 1);
            let t_max = d.min(num_tokens - 1);
            let mut diag_pairs = Vec::with_capacity(t_max - t_min + 1);
            for t in t_min..=t_max {
                let k = d - t;
                diag_pairs.push(LoopFoldEntry {
                    token_idx: t,
                    loop_idx: k,
                });
            }

            match max_fold_width {
                Some(width) if diag_pairs.len() > width => {
                    for chunk in diag_pairs.chunks(width) {
                        let wave_step = waves.len();
                        waves.push(LoopFoldWave {
                            wave_step,
                            pairs: chunk.to_vec(),
                        });
                    }
                }
                _ => {
                    let wave_step = waves.len();
                    waves.push(LoopFoldWave {
                        wave_step,
                        pairs: diag_pairs,
                    });
                }
            }
        }

        let folded_stages = waves.len();
        let stage_reduction_factor = (naive_sequential_stages as f64) / (folded_stages as f64);

        Ok(LoopFoldSchedule {
            total_tokens: num_tokens,
            num_loops,
            naive_sequential_stages,
            folded_stages,
            stage_reduction_factor,
            waves,
        })
    }
}

// ============================================================================
// Systems Mechanism 3: LoopCache Cycle-Aligned Draft + Verify Batching
// ============================================================================

/// Token execution role pending cycle-aligned recurrent KV-cache batching.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LoopCacheTokenRole {
    Draft {
        seq_id: u64,
        token_pos: u32,
        loop_idx: usize,
    },
    Verify {
        seq_id: u64,
        token_pos: u32,
        loop_idx: usize,
    },
}

impl LoopCacheTokenRole {
    pub const fn seq_id(self) -> u64 {
        match self {
            Self::Draft { seq_id, .. } | Self::Verify { seq_id, .. } => seq_id,
        }
    }

    pub const fn token_pos(self) -> u32 {
        match self {
            Self::Draft { token_pos, .. } | Self::Verify { token_pos, .. } => token_pos,
        }
    }

    pub const fn loop_idx(self) -> usize {
        match self {
            Self::Draft { loop_idx, .. } | Self::Verify { loop_idx, .. } => loop_idx,
        }
    }

    pub const fn is_draft(self) -> bool {
        matches!(self, Self::Draft { .. })
    }

    pub const fn is_verify(self) -> bool {
        matches!(self, Self::Verify { .. })
    }
}

/// Co-cycling `Draft` + `Verify` batch aligned to a single recurrent KV-cache cycle slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopCacheAlignedBatch {
    pub cycle_slot: usize,
    pub draft_items: Vec<LoopCacheTokenRole>,
    pub verify_items: Vec<LoopCacheTokenRole>,
    pub total_tokens: usize,
    pub shared_hbm_reads: usize,
    pub saved_passes: usize,
}

/// Cycle-aligned recurrent KV-cache batcher merging co-cycling `Draft` and `Verify` tokens
/// into a single shared-weight HBM pass per recurrent KV cycle slot.
#[derive(Debug, Clone)]
pub struct LoopCacheCycleBatcher {
    cycle_period: usize,
    pending: Vec<LoopCacheTokenRole>,
}

impl LoopCacheCycleBatcher {
    /// Creates a batcher with recurrent KV cycle length `cycle_period` (`1` for `LastLoop`,
    /// `K` for `PerLoop`, or modular `cycle_period`).
    pub fn new(cycle_period: usize) -> ServeResult<Self> {
        if cycle_period == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "LoopCacheCycleBatcher::cycle_period must be >= 1",
            });
        }
        Ok(Self {
            cycle_period,
            pending: Vec::new(),
        })
    }

    /// Creates a batcher directly from Layer 5 [`RecurrentKvCacheMode`] and `max_loops`.
    pub fn from_recurrent_kv_mode(
        mode: RecurrentKvCacheMode,
        max_loops: usize,
    ) -> ServeResult<Self> {
        Self::new(mode.effective_loop_slots(max_loops))
    }

    pub const fn cycle_period(&self) -> usize {
        self.cycle_period
    }

    /// Maps an arbitrary `loop_idx` to its nearest matching recurrent KV cache cycle slot (`0..cycle_period`).
    pub fn nearest_matching_cycle(loop_idx: usize, cycle_period: usize) -> ServeResult<usize> {
        if cycle_period == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "cycle_period must be >= 1",
            });
        }
        Ok(loop_idx % cycle_period)
    }

    pub fn push(&mut self, item: LoopCacheTokenRole) {
        self.pending.push(item);
    }

    pub fn push_all<I>(&mut self, items: I)
    where
        I: IntoIterator<Item = LoopCacheTokenRole>,
    {
        self.pending.extend(items);
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Groups all pending items by `nearest_matching_cycle(loop_idx, cycle_period)` without consuming them.
    pub fn build_aligned_batches(&self) -> Vec<LoopCacheAlignedBatch> {
        Self::group_items(&self.pending, self.cycle_period)
    }

    /// Consumes all pending items and returns cycle-aligned merged `Draft` + `Verify` batches.
    pub fn drain_aligned_batches(&mut self) -> Vec<LoopCacheAlignedBatch> {
        let items = core::mem::take(&mut self.pending);
        Self::group_items(&items, self.cycle_period)
    }

    fn group_items(
        items: &[LoopCacheTokenRole],
        cycle_period: usize,
    ) -> Vec<LoopCacheAlignedBatch> {
        if items.is_empty() || cycle_period == 0 {
            return Vec::new();
        }

        // BTreeMap ensures deterministic ascending order by `cycle_slot`.
        let mut by_cycle: BTreeMap<usize, (Vec<LoopCacheTokenRole>, Vec<LoopCacheTokenRole>)> =
            BTreeMap::new();

        for &item in items {
            let slot = item.loop_idx() % cycle_period;
            let entry = by_cycle.entry(slot).or_default();
            match item {
                LoopCacheTokenRole::Draft { .. } => entry.0.push(item),
                LoopCacheTokenRole::Verify { .. } => entry.1.push(item),
            }
        }

        by_cycle
            .into_iter()
            .map(|(cycle_slot, (draft_items, verify_items))| {
                let mut distinct_passes: BTreeSet<(bool, usize)> = BTreeSet::new();
                for item in &draft_items {
                    distinct_passes.insert((true, item.loop_idx()));
                }
                for item in &verify_items {
                    distinct_passes.insert((false, item.loop_idx()));
                }
                let total_tokens = draft_items.len() + verify_items.len();
                let saved_passes = distinct_passes.len().saturating_sub(1);
                LoopCacheAlignedBatch {
                    cycle_slot,
                    draft_items,
                    verify_items,
                    total_tokens,
                    shared_hbm_reads: 1,
                    saved_passes,
                }
            })
            .collect()
    }
}
