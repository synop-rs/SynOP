//! SubCubic-LLM Pillar 3: Output-Sum Dependency Graph, Adjacent-Tile Interleaving,
//! Communication Warp Queue, and Overlapped Tensor-Parallel `AllReduce`.
//!
//! Decouples Strassen-Winograd sub-product execution from Tensor-Parallel collective
//! communication across `num_tiles` 2x2 block-matrix tiles:
//! - [`SwOutputDependencyGraph`]: Exact bipartite dependency graph between Winograd's 7
//!   sub-products (`M0..M6`) and 4 output quadrants (`C00`, `C01`, `C10`, `C11`).
//! - [`SubCubicTileInterleaver`]: Adjacent-tile interleaved wave scheduler that overlaps
//!   late emitting sub-products (`M5`, `M4`, `M6`) of tile `t - 1` with early warm-up
//!   sub-products (`M0`, `M3`, `M2`) of tile `t`, reducing maximum idle communication waves
//!   between quadrant emissions from `2` (naive) down to `<= 1` while keeping at most two
//!   adjacent tiles live simultaneously.
//! - [`SubCubicCommQueue`] & [`subcubic_tp_allreduce_overlapped`]: Bounded warp-level
//!   communication queue dispatching completed quadrants to [`CollectiveBackend::all_reduce_async`]
//!   over dedicated [`CommStreamPool`] streams so communication overlaps with subsequent waves.

use std::collections::VecDeque;
use std::sync::Arc;

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

use crate::backend::{
    clone_device_tensor, CollectiveBackend, CommStreamPool, CommWorkHandle, ReduceOp,
};

// ============================================================================
// 1. Exact Strassen-Winograd Output-Sum Dependency Graph
// ============================================================================

/// Identifier for one of the 7 Strassen-Winograd sub-products (`M0..M6`).
///
/// Exact algebraic mapping for `C = A @ B`:
/// - `M0 = A00 @ B00`
/// - `M1 = A01 @ B10`
/// - `M2 = (A10 + A11) @ (B01 - B00)`
/// - `M3 = (A10 + A11 - A00) @ (B00 - B01 + B11)`
/// - `M4 = (A00 - A10) @ (B11 - B01)`
/// - `M5 = (A00 + A01 - A10 - A11) @ B11`
/// - `M6 = A11 @ (B00 - B01 - B10 + B11)`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum SwSubProductId {
    M0 = 0,
    M1 = 1,
    M2 = 2,
    M3 = 3,
    M4 = 4,
    M5 = 5,
    M6 = 6,
}

impl SwSubProductId {
    /// All 7 Winograd sub-products in canonical index order.
    pub const ALL: [Self; 7] = [
        Self::M0,
        Self::M1,
        Self::M2,
        Self::M3,
        Self::M4,
        Self::M5,
        Self::M6,
    ];

    /// Bitmask with all 7 sub-product bits set (`0b0111_1111`).
    pub const ALL_MASK: u8 = 0b0111_1111;

    /// Zero-based index `0..=6`.
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Single-bit mask `1u8 << index`.
    #[inline]
    pub const fn bit(self) -> u8 {
        1u8 << (self as u8)
    }

    /// Converts an index `0..=6` into its [`SwSubProductId`].
    #[inline]
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::M0),
            1 => Some(Self::M1),
            2 => Some(Self::M2),
            3 => Some(Self::M3),
            4 => Some(Self::M4),
            5 => Some(Self::M5),
            6 => Some(Self::M6),
            _ => None,
        }
    }
}

/// Identifier for one of the 4 output quadrants of a 2x2 Strassen-Winograd output tile.
///
/// Output-sum formulas:
/// - `C00 = M0 + M1`
/// - `C01 = M0 + M2 + M3 + M5`
/// - `C11 = M0 + M2 + M3 + M4`
/// - `C10 = M0 + M3 + M4 - M6`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum SwOutputQuadrant {
    C00 = 0,
    C01 = 1,
    C10 = 2,
    C11 = 3,
}

impl SwOutputQuadrant {
    /// All 4 quadrants in canonical `[C00, C01, C10, C11]` array index order.
    pub const ALL: [Self; 4] = [Self::C00, Self::C01, Self::C10, Self::C11];

    /// Bitmask with all 4 quadrant bits set (`0b0000_1111`).
    pub const ALL_MASK: u8 = 0b0000_1111;

    /// Zero-based index `0..=3` matching `[DenseTensor; 4]` layout `[C00, C01, C10, C11]`.
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Single-bit mask `1u8 << index`.
    #[inline]
    pub const fn bit(self) -> u8 {
        1u8 << (self as u8)
    }

    /// Converts an index `0..=3` into its [`SwOutputQuadrant`].
    #[inline]
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::C00),
            1 => Some(Self::C01),
            2 => Some(Self::C10),
            3 => Some(Self::C11),
            _ => None,
        }
    }
}

const DEPS_C00: [SwSubProductId; 2] = [SwSubProductId::M0, SwSubProductId::M1];
const DEPS_C01: [SwSubProductId; 4] = [
    SwSubProductId::M0,
    SwSubProductId::M2,
    SwSubProductId::M3,
    SwSubProductId::M5,
];
const DEPS_C11: [SwSubProductId; 4] = [
    SwSubProductId::M0,
    SwSubProductId::M2,
    SwSubProductId::M3,
    SwSubProductId::M4,
];
const DEPS_C10: [SwSubProductId; 4] = [
    SwSubProductId::M0,
    SwSubProductId::M3,
    SwSubProductId::M4,
    SwSubProductId::M6,
];

const MASK_C00: u8 = SwSubProductId::M0.bit() | SwSubProductId::M1.bit();
const MASK_C01: u8 = SwSubProductId::M0.bit()
    | SwSubProductId::M2.bit()
    | SwSubProductId::M3.bit()
    | SwSubProductId::M5.bit();
const MASK_C11: u8 = SwSubProductId::M0.bit()
    | SwSubProductId::M2.bit()
    | SwSubProductId::M3.bit()
    | SwSubProductId::M4.bit();
const MASK_C10: u8 = SwSubProductId::M0.bit()
    | SwSubProductId::M3.bit()
    | SwSubProductId::M4.bit()
    | SwSubProductId::M6.bit();

/// Exact Strassen-Winograd output-sum dependency graph connecting `M0..M6` to `C00..C11`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SwOutputDependencyGraph;

impl SwOutputDependencyGraph {
    /// Returns the exact set of sub-products required to materialize output quadrant `quad`.
    #[inline]
    pub const fn dependencies(quad: SwOutputQuadrant) -> &'static [SwSubProductId] {
        match quad {
            SwOutputQuadrant::C00 => &DEPS_C00,
            SwOutputQuadrant::C01 => &DEPS_C01,
            SwOutputQuadrant::C11 => &DEPS_C11,
            SwOutputQuadrant::C10 => &DEPS_C10,
        }
    }

    /// Returns the bitmask of [`SwSubProductId`] bits required to emit `quad`.
    #[inline]
    pub const fn dependency_mask(quad: SwOutputQuadrant) -> u8 {
        match quad {
            SwOutputQuadrant::C00 => MASK_C00,
            SwOutputQuadrant::C01 => MASK_C01,
            SwOutputQuadrant::C11 => MASK_C11,
            SwOutputQuadrant::C10 => MASK_C10,
        }
    }

    /// Returns all quadrants whose full dependency mask is satisfied by `completed_mask`
    /// and that have not yet been marked in `emitted_mask`.
    pub fn newly_ready_quadrants(completed_mask: u8, emitted_mask: u8) -> Vec<SwOutputQuadrant> {
        let mut ready = Vec::new();
        for quad in SwOutputQuadrant::ALL {
            let qbit = quad.bit();
            if (emitted_mask & qbit) != 0 {
                continue;
            }
            let req = Self::dependency_mask(quad);
            if (completed_mask & req) == req {
                ready.push(quad);
            }
        }
        ready
    }

    /// Validates that `order` is a complete, duplicate-free execution order of all 7
    /// sub-products (`M0..M6`) that resolves every quadrant's dependencies exactly once.
    pub fn validate_topological_order(order: &[SwSubProductId]) -> bool {
        if order.len() != SwSubProductId::ALL.len() {
            return false;
        }
        let mut completed_mask = 0u8;
        let mut emitted_mask = 0u8;
        for &sub in order {
            let bit = sub.bit();
            if (completed_mask & bit) != 0 {
                return false;
            }
            completed_mask |= bit;
            for quad in Self::newly_ready_quadrants(completed_mask, emitted_mask) {
                let req = Self::dependency_mask(quad);
                if (completed_mask & req) != req {
                    return false;
                }
                emitted_mask |= quad.bit();
            }
        }
        completed_mask == SwSubProductId::ALL_MASK && emitted_mask == SwOutputQuadrant::ALL_MASK
    }

    /// Validates an entire multi-tile wave schedule against exact dependency semantics:
    /// every `(tile, M_k)` executes exactly once, wave indices are contiguous `0..steps.len()`,
    /// and each step's `ready_to_emit` matches [`Self::newly_ready_quadrants`] exactly.
    pub fn validate_schedule(steps: &[TileOpStep], num_tiles: usize) -> bool {
        if steps.len() != num_tiles * SwSubProductId::ALL.len() {
            return false;
        }
        let mut completed = vec![0u8; num_tiles];
        let mut emitted = vec![0u8; num_tiles];
        for (expected_wave, step) in steps.iter().enumerate() {
            if step.wave_idx != expected_wave || step.tile_idx >= num_tiles {
                return false;
            }
            let bit = step.sub_product.bit();
            if (completed[step.tile_idx] & bit) != 0 {
                return false;
            }
            completed[step.tile_idx] |= bit;
            let expected_ready =
                Self::newly_ready_quadrants(completed[step.tile_idx], emitted[step.tile_idx]);
            if step.ready_to_emit != expected_ready {
                return false;
            }
            for &quad in &step.ready_to_emit {
                let req = Self::dependency_mask(quad);
                if (completed[step.tile_idx] & req) != req {
                    return false;
                }
                emitted[step.tile_idx] |= quad.bit();
            }
        }
        completed.iter().all(|&m| m == SwSubProductId::ALL_MASK)
            && emitted.iter().all(|&m| m == SwOutputQuadrant::ALL_MASK)
    }
}

// ============================================================================
// 2. Adjacent-Tile Interleaved Scheduler
// ============================================================================

/// Single scheduled Strassen-Winograd sub-product wave and any quadrants made ready by it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileOpStep {
    pub wave_idx: usize,
    pub tile_idx: usize,
    pub sub_product: SwSubProductId,
    pub ready_to_emit: Vec<SwOutputQuadrant>,
}

/// Summary statistics comparing communication bubble gaps of a schedule vs naive per-tile execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileInterleaveStats {
    pub num_tiles: usize,
    pub total_waves: usize,
    pub total_emitted_quadrants: usize,
    pub max_idle_waves_between_emits: usize,
    pub non_interleaved_max_idle_waves: usize,
}

/// Adjacent-tile interleaved wave scheduler for Strassen-Winograd TP overlap.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SubCubicTileInterleaver;

impl SubCubicTileInterleaver {
    /// Naive per-tile sub-product order: `[M0, M1(C00), M3, M2, M5(C01), M4(C11), M6(C10)]`.
    const NAIVE_TILE_ORDER: [SwSubProductId; 7] = [
        SwSubProductId::M0,
        SwSubProductId::M1,
        SwSubProductId::M3,
        SwSubProductId::M2,
        SwSubProductId::M5,
        SwSubProductId::M4,
        SwSubProductId::M6,
    ];

    /// Builds the non-interleaved per-tile schedule (`[M0, M1(C00), M3, M2, M5(C01), M4(C11), M6(C10)]`
    /// repeated for each tile), exhibiting a 2-wave communication bubble (`M3`, `M2`) inside every tile.
    pub fn build_naive_schedule(num_tiles: usize) -> (Vec<TileOpStep>, TileInterleaveStats) {
        let mut raw_ops = Vec::with_capacity(num_tiles * SwSubProductId::ALL.len());
        for tile_idx in 0..num_tiles {
            for sub in Self::NAIVE_TILE_ORDER {
                raw_ops.push((tile_idx, sub));
            }
        }
        let steps = Self::materialize_steps(num_tiles, &raw_ops);
        let max_idle = Self::max_idle_waves_between_emits(&steps);
        let total_emitted = steps.iter().map(|s| s.ready_to_emit.len()).sum();
        let stats = TileInterleaveStats {
            num_tiles,
            total_waves: steps.len(),
            total_emitted_quadrants: total_emitted,
            max_idle_waves_between_emits: max_idle,
            non_interleaved_max_idle_waves: max_idle,
        };
        (steps, stats)
    }

    /// Builds the SubCubic-LLM adjacent-tile interleaved schedule across `0..num_tiles`.
    ///
    /// For tile `0`, the warm-up sub-products `{M0, M3, M2}` prepare the shared intermediate
    /// sums `U1 = M0 + M3` and `U2 = U1 + M2`. For every adjacent tile transition `t - 1 -> t`,
    /// tile `t - 1`'s late emitting sub-products (`M5(C01)`, `M4(C11)`, `M6(C10)`, preceded by
    /// `M1(C00)`) interleave 1-for-1 with tile `t`'s warm-up waves (`M0`, `M3`, `M2`):
    ///
    /// ```text
    /// (t-1, M1)->C00, (t, M0), (t-1, M5)->C01, (t, M3), (t-1, M4)->C11, (t, M2), (t-1, M6)->C10
    /// ```
    ///
    /// At most two adjacent tiles are live at any wave, every dependency in
    /// [`SwOutputDependencyGraph`] is strictly satisfied, and `max_idle_waves_between_emits`
    /// is bounded by `<= 1` (`0` for `num_tiles == 1`, `1` for all `num_tiles >= 2`),
    /// strictly improving upon the naive schedule's `2`-wave bubble.
    pub fn build_interleaved_schedule(num_tiles: usize) -> (Vec<TileOpStep>, TileInterleaveStats) {
        let mut raw_ops = Vec::with_capacity(num_tiles * SwSubProductId::ALL.len());
        if num_tiles > 0 {
            // Prologue: warm up tile 0's shared sums {M0, M3, M2}.
            raw_ops.push((0, SwSubProductId::M0));
            raw_ops.push((0, SwSubProductId::M3));
            raw_ops.push((0, SwSubProductId::M2));

            // Steady-state adjacent-tile interleaving:
            // interleave tile (t-1)'s emitting ops with tile t's warm-up ops {M0, M3, M2}.
            for t in 1..num_tiles {
                let prev = t - 1;
                raw_ops.push((prev, SwSubProductId::M1));
                raw_ops.push((t, SwSubProductId::M0));
                raw_ops.push((prev, SwSubProductId::M5));
                raw_ops.push((t, SwSubProductId::M3));
                raw_ops.push((prev, SwSubProductId::M4));
                raw_ops.push((t, SwSubProductId::M2));
                raw_ops.push((prev, SwSubProductId::M6));
            }

            // Epilogue: drain the final tile's 4 emitting sub-products back-to-back.
            let last = num_tiles - 1;
            raw_ops.push((last, SwSubProductId::M1));
            raw_ops.push((last, SwSubProductId::M5));
            raw_ops.push((last, SwSubProductId::M4));
            raw_ops.push((last, SwSubProductId::M6));
        }

        let steps = Self::materialize_steps(num_tiles, &raw_ops);
        let max_idle = Self::max_idle_waves_between_emits(&steps);
        let total_emitted = steps.iter().map(|s| s.ready_to_emit.len()).sum();
        let (_, naive_stats) = Self::build_naive_schedule(num_tiles);
        let stats = TileInterleaveStats {
            num_tiles,
            total_waves: steps.len(),
            total_emitted_quadrants: total_emitted,
            max_idle_waves_between_emits: max_idle,
            non_interleaved_max_idle_waves: naive_stats.max_idle_waves_between_emits,
        };
        (steps, stats)
    }

    fn materialize_steps(
        num_tiles: usize,
        raw_ops: &[(usize, SwSubProductId)],
    ) -> Vec<TileOpStep> {
        let mut completed = vec![0u8; num_tiles];
        let mut emitted = vec![0u8; num_tiles];
        let mut steps = Vec::with_capacity(raw_ops.len());
        for (wave_idx, &(tile_idx, sub_product)) in raw_ops.iter().enumerate() {
            completed[tile_idx] |= sub_product.bit();
            let ready_to_emit =
                SwOutputDependencyGraph::newly_ready_quadrants(completed[tile_idx], emitted[tile_idx]);
            for &quad in &ready_to_emit {
                emitted[tile_idx] |= quad.bit();
            }
            steps.push(TileOpStep {
                wave_idx,
                tile_idx,
                sub_product,
                ready_to_emit,
            });
        }
        steps
    }

    fn max_idle_waves_between_emits(steps: &[TileOpStep]) -> usize {
        let mut last_emit_wave: Option<usize> = None;
        let mut max_idle = 0usize;
        for step in steps {
            if !step.ready_to_emit.is_empty() {
                if let Some(prev) = last_emit_wave {
                    let gap = step.wave_idx.saturating_sub(prev + 1);
                    if gap > max_idle {
                        max_idle = gap;
                    }
                }
                last_emit_wave = Some(step.wave_idx);
            }
        }
        max_idle
    }
}

// ============================================================================
// 3. Warp-Level Communication Queue & Overlapped TP AllReduce
// ============================================================================

/// Descriptor enqueued by compute warps whenever a Strassen-Winograd quadrant completes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommWarpDescriptor {
    pub tile_idx: usize,
    pub quadrant: SwOutputQuadrant,
    pub wave_idx: usize,
    pub rank_group_size: usize,
    pub tensor_numel: usize,
}

/// Runtime overlap telemetry collected by [`SubCubicCommQueue`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CommOverlapTelemetry {
    pub enqueued_quadrants: usize,
    pub completed_collectives: usize,
    pub max_queue_depth: usize,
    pub max_idle_waves: usize,
}

/// In-flight async collective for a single completed quadrant across all ranks.
pub struct DispatchedQuadrantCollective {
    pub descriptor: CommWarpDescriptor,
    pub rank_tensors: Vec<DenseTensor>,
    pub handle: CommWorkHandle,
}

struct QueuedQuadrantEntry {
    descriptor: CommWarpDescriptor,
    rank_tensors: Vec<DenseTensor>,
}

/// Bounded compute-to-communication queue decoupling quadrant completion on compute streams
/// from non-blocking `all_reduce_async` dispatch on [`CommStreamPool`].
pub struct SubCubicCommQueue {
    capacity: usize,
    pending: VecDeque<QueuedQuadrantEntry>,
    telemetry: CommOverlapTelemetry,
    last_enqueued_wave: Option<usize>,
}

impl SubCubicCommQueue {
    /// Creates a bounded communication warp queue with maximum `capacity` queued quadrants.
    pub fn new(capacity: usize) -> ComputeResult<Self> {
        if capacity == 0 {
            return Err(ComputeError::InvalidArgument(
                "SubCubicCommQueue capacity must be >= 1",
            ));
        }
        Ok(Self {
            capacity,
            pending: VecDeque::with_capacity(capacity),
            telemetry: CommOverlapTelemetry::default(),
            last_enqueued_wave: None,
        })
    }

    /// Maximum bounded depth of the queue.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Current number of pending quadrants waiting to be dispatched.
    pub fn len(&self) -> usize {
        self.pending.len()
    }

    /// Returns `true` when no quadrants are currently queued.
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// Snapshot of accumulated overlap telemetry.
    pub fn telemetry(&self) -> CommOverlapTelemetry {
        self.telemetry
    }

    /// Peeks at the next descriptor to be dispatched without removing it.
    pub fn peek_front_descriptor(&self) -> Option<CommWarpDescriptor> {
        self.pending.front().map(|e| e.descriptor)
    }

    /// Enqueues a newly completed quadrant across all ranks in the TP group.
    pub fn enqueue_ready_quadrant(
        &mut self,
        descriptor: CommWarpDescriptor,
        rank_tensors: Vec<DenseTensor>,
    ) -> ComputeResult<()> {
        if self.pending.len() >= self.capacity {
            return Err(ComputeError::InvalidArgument(
                "SubCubicCommQueue bounded capacity exceeded",
            ));
        }
        if descriptor.rank_group_size == 0 || rank_tensors.len() != descriptor.rank_group_size {
            return Err(ComputeError::InvalidArgument(
                "SubCubicCommQueue rank_tensors length mismatch with descriptor.rank_group_size",
            ));
        }
        let first_dtype = rank_tensors[0].dtype();
        let first_dims = rank_tensors[0].dims();
        let first_rank = rank_tensors[0].rank();
        for t in &rank_tensors {
            if t.numel() != descriptor.tensor_numel
                || t.dtype() != first_dtype
                || t.rank() != first_rank
                || t.dims()[..first_rank] != first_dims[..first_rank]
            {
                return Err(ComputeError::InvalidArgument(
                    "SubCubicCommQueue requires homogeneous shape, dtype, and numel across ranks",
                ));
            }
        }

        if let Some(prev_wave) = self.last_enqueued_wave {
            if descriptor.wave_idx > prev_wave {
                let idle_gap = descriptor.wave_idx - prev_wave - 1;
                if idle_gap > self.telemetry.max_idle_waves {
                    self.telemetry.max_idle_waves = idle_gap;
                }
            }
        }
        self.last_enqueued_wave = Some(descriptor.wave_idx);

        self.pending.push_back(QueuedQuadrantEntry {
            descriptor,
            rank_tensors,
        });
        self.telemetry.enqueued_quadrants += 1;
        if self.pending.len() > self.telemetry.max_queue_depth {
            self.telemetry.max_queue_depth = self.pending.len();
        }
        Ok(())
    }

    /// Dispatches a single pending quadrant from the front of the queue onto `comm_pool` via
    /// non-blocking [`CollectiveBackend::all_reduce_async`].
    pub fn drain_one_to_collective_backend(
        &mut self,
        ctxs: &[Arc<ComputeContext>],
        comm_pool: &CommStreamPool,
        backend: &dyn CollectiveBackend,
        op: ReduceOp,
    ) -> ComputeResult<Option<DispatchedQuadrantCollective>> {
        let w = backend.world_size();
        let comm_streams = comm_pool.reduce_scatter_streams();
        if w == 0 || ctxs.len() != w || comm_streams.len() != w {
            return Err(ComputeError::InvalidArgument(
                "SubCubicCommQueue drain rank count mismatch with backend/comm_pool",
            ));
        }
        if let Some(front) = self.pending.front() {
            if front.descriptor.rank_group_size != w || front.rank_tensors.len() != w {
                return Err(ComputeError::InvalidArgument(
                    "SubCubicCommQueue queued entry rank_group_size mismatch with backend",
                ));
            }
        } else {
            return Ok(None);
        }

        let Some(mut entry) = self.pending.pop_front() else {
            return Ok(None);
        };
        let handle = backend.all_reduce_async(ctxs, comm_streams, &mut entry.rank_tensors, op)?;
        self.telemetry.completed_collectives += 1;
        Ok(Some(DispatchedQuadrantCollective {
            descriptor: entry.descriptor,
            rank_tensors: entry.rank_tensors,
            handle,
        }))
    }

    /// Drains all currently queued quadrants onto `comm_pool` using non-blocking
    /// [`CollectiveBackend::all_reduce_async`], returning their live [`DispatchedQuadrantCollective`]
    /// handles so communication overlaps with subsequent compute waves.
    pub fn drain_to_collective_backend(
        &mut self,
        ctxs: &[Arc<ComputeContext>],
        comm_pool: &CommStreamPool,
        backend: &dyn CollectiveBackend,
        op: ReduceOp,
    ) -> ComputeResult<Vec<DispatchedQuadrantCollective>> {
        let w = backend.world_size();
        let comm_streams = comm_pool.reduce_scatter_streams();
        if w == 0 || ctxs.len() != w || comm_streams.len() != w {
            return Err(ComputeError::InvalidArgument(
                "SubCubicCommQueue drain rank count mismatch with backend/comm_pool",
            ));
        }
        for entry in &self.pending {
            if entry.descriptor.rank_group_size != w || entry.rank_tensors.len() != w {
                return Err(ComputeError::InvalidArgument(
                    "SubCubicCommQueue queued entry rank_group_size mismatch with backend",
                ));
            }
        }

        let mut dispatched = Vec::with_capacity(self.pending.len());
        while let Some(mut entry) = self.pending.pop_front() {
            let handle =
                backend.all_reduce_async(ctxs, comm_streams, &mut entry.rank_tensors, op)?;
            self.telemetry.completed_collectives += 1;
            dispatched.push(DispatchedQuadrantCollective {
                descriptor: entry.descriptor,
                rank_tensors: entry.rank_tensors,
                handle,
            });
        }
        Ok(dispatched)
    }
}

/// Reduced per-rank quadrant tiles (`result[rank][tile_idx][quadrant_idx]`).
pub type AllRanksQuadrantTiles = Vec<Vec<[DenseTensor; 4]>>;

/// Executes wave-overlapped Tensor-Parallel `AllReduce(op)` across all ranks' Strassen-Winograd
/// quadrant tiles using [`SubCubicTileInterleaver`] and [`SubCubicCommQueue`], returning every
/// rank's reduced `[C00, C01, C10, C11]` tiles alongside [`CommOverlapTelemetry`].
///
/// - `ctxs`: one [`ComputeContext`] per rank in the TP group (`ctxs.len() == backend.world_size()`).
/// - `rank_quadrant_tiles`: slice of length `world_size`, where `rank_quadrant_tiles[r][t]` holds
///   rank `r`'s local partial `[C00, C01, C10, C11]` quadrant tensors for tile `t`.
pub fn subcubic_tp_allreduce_overlapped_all_ranks(
    ctxs: &[Arc<ComputeContext>],
    rank_quadrant_tiles: &[Vec<[DenseTensor; 4]>],
    backend: &dyn CollectiveBackend,
    op: ReduceOp,
) -> ComputeResult<(AllRanksQuadrantTiles, CommOverlapTelemetry)> {
    let w = backend.world_size();
    if w == 0 || ctxs.len() != w || rank_quadrant_tiles.len() != w {
        return Err(ComputeError::InvalidArgument(
            "subcubic_tp_allreduce_overlapped rank count mismatch with backend world_size",
        ));
    }

    let num_tiles = rank_quadrant_tiles[0].len();
    for rank_tiles in rank_quadrant_tiles.iter().skip(1) {
        if rank_tiles.len() != num_tiles {
            return Err(ComputeError::InvalidArgument(
                "subcubic_tp_allreduce_overlapped tile count mismatch across ranks",
            ));
        }
    }
    if num_tiles == 0 {
        return Ok((vec![Vec::new(); w], CommOverlapTelemetry::default()));
    }

    // Validate homogeneous shape & dtype across ranks for every (tile, quadrant).
    for tile_idx in 0..num_tiles {
        for q_idx in 0..SwOutputQuadrant::ALL.len() {
            let ref_t = &rank_quadrant_tiles[0][tile_idx][q_idx];
            let ref_rank = ref_t.rank();
            let ref_dims = &ref_t.dims()[..ref_rank];
            let ref_dtype = ref_t.dtype();
            for rank_tiles in rank_quadrant_tiles.iter().skip(1) {
                let t = &rank_tiles[tile_idx][q_idx];
                if t.dtype() != ref_dtype
                    || t.rank() != ref_rank
                    || &t.dims()[..t.rank()] != ref_dims
                {
                    return Err(ComputeError::InvalidArgument(
                        "subcubic_tp_allreduce_overlapped quadrant shape/dtype mismatch across ranks",
                    ));
                }
            }
        }
    }

    let (steps, _stats) = SubCubicTileInterleaver::build_interleaved_schedule(num_tiles);
    let comm_pool = CommStreamPool::new(ctxs)?;
    // Bounded queue capacity sized to hold a full tile's quadrants while draining every emitting wave.
    let mut queue = SubCubicCommQueue::new(SwOutputQuadrant::ALL.len())?;
    let mut in_flight: Vec<DispatchedQuadrantCollective> =
        Vec::with_capacity(num_tiles * SwOutputQuadrant::ALL.len());

    // Step through the interleaved Strassen-Winograd schedule wave by wave:
    // enqueue every newly ready quadrant and immediately dispatch non-blocking all_reduce_async
    // onto dedicated comm_streams so communication overlaps with subsequent compute waves.
    for step in &steps {
        for &quad in &step.ready_to_emit {
            let q_idx = quad.index();
            let mut rank_bufs = Vec::with_capacity(w);
            for r in 0..w {
                let cloned =
                    clone_device_tensor(&ctxs[r], &rank_quadrant_tiles[r][step.tile_idx][q_idx])?;
                rank_bufs.push(cloned);
            }
            let desc = CommWarpDescriptor {
                tile_idx: step.tile_idx,
                quadrant: quad,
                wave_idx: step.wave_idx,
                rank_group_size: w,
                tensor_numel: rank_bufs[0].numel(),
            };
            queue.enqueue_ready_quadrant(desc, rank_bufs)?;
        }
        if !queue.is_empty() {
            let mut dispatched =
                queue.drain_to_collective_backend(ctxs, &comm_pool, backend, op)?;
            in_flight.append(&mut dispatched);
        }
    }

    // Order compute streams after all in-flight communication streams without stalling host CPU,
    // then assemble each rank's reduced [C00, C01, C10, C11] tiles.
    let mut slots: Vec<Vec<[Option<DenseTensor>; 4]>> = (0..w)
        .map(|_| (0..num_tiles).map(|_| [None, None, None, None]).collect())
        .collect();

    for item in in_flight {
        item.handle.wait_on_compute_streams(ctxs)?;
        let tile_idx = item.descriptor.tile_idx;
        let q_idx = item.descriptor.quadrant.index();
        for (r, tensor) in item.rank_tensors.into_iter().enumerate() {
            slots[r][tile_idx][q_idx] = Some(tensor);
        }
    }

    let mut per_rank_tiles: AllRanksQuadrantTiles = Vec::with_capacity(w);
    for rank_slots in slots {
        let mut tiles = Vec::with_capacity(num_tiles);
        for [q0, q1, q2, q3] in rank_slots {
            let assembled = [
                q0.ok_or(ComputeError::InvalidArgument(
                    "subcubic_tp_allreduce_overlapped missing reduced C00 quadrant",
                ))?,
                q1.ok_or(ComputeError::InvalidArgument(
                    "subcubic_tp_allreduce_overlapped missing reduced C01 quadrant",
                ))?,
                q2.ok_or(ComputeError::InvalidArgument(
                    "subcubic_tp_allreduce_overlapped missing reduced C10 quadrant",
                ))?,
                q3.ok_or(ComputeError::InvalidArgument(
                    "subcubic_tp_allreduce_overlapped missing reduced C11 quadrant",
                ))?,
            ];
            tiles.push(assembled);
        }
        per_rank_tiles.push(tiles);
    }

    Ok((per_rank_tiles, queue.telemetry()))
}

/// Executes wave-overlapped Tensor-Parallel `AllReduce(op)` across all ranks' Strassen-Winograd
/// quadrant tiles using [`SubCubicTileInterleaver`] and [`SubCubicCommQueue`], returning the
/// reduced `[C00, C01, C10, C11]` output tiles (identical on every rank after `AllReduce`) and
/// [`CommOverlapTelemetry`].
pub fn subcubic_tp_allreduce_overlapped(
    ctxs: &[Arc<ComputeContext>],
    rank_quadrant_tiles: &[Vec<[DenseTensor; 4]>],
    backend: &dyn CollectiveBackend,
    op: ReduceOp,
) -> ComputeResult<(Vec<[DenseTensor; 4]>, CommOverlapTelemetry)> {
    let (all_ranks, telemetry) =
        subcubic_tp_allreduce_overlapped_all_ranks(ctxs, rank_quadrant_tiles, backend, op)?;
    let rank0_tiles = all_ranks.into_iter().next().ok_or(ComputeError::InvalidArgument(
        "subcubic_tp_allreduce_overlapped produced empty rank list",
    ))?;
    Ok((rank0_tiles, telemetry))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::InProcessCollectiveBackend;
    use synop_compute::cat_dim;

    fn cpu_ctxs(n: usize) -> Vec<Arc<ComputeContext>> {
        (0..n)
            .map(|_| ComputeContext::cpu(2).expect("create CPU ComputeContext"))
            .collect()
    }

    fn assemble_tile_matrix(ctx: &ComputeContext, quads: &[DenseTensor; 4]) -> DenseTensor {
        let top = cat_dim(ctx, &[&quads[0], &quads[1]], 1).expect("cat top row [C00, C01]");
        let bot = cat_dim(ctx, &[&quads[2], &quads[3]], 1).expect("cat bot row [C10, C11]");
        cat_dim(ctx, &[&top, &bot], 0).expect("cat rows [top; bot]")
    }

    fn assemble_all_tiles(ctx: &ComputeContext, tiles: &[[DenseTensor; 4]]) -> DenseTensor {
        let matrices: Vec<DenseTensor> = tiles
            .iter()
            .map(|q| assemble_tile_matrix(ctx, q))
            .collect();
        let refs: Vec<&DenseTensor> = matrices.iter().collect();
        cat_dim(ctx, &refs, 0).expect("cat all tile matrices along dim 0")
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn matmul_2d_f32(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            for p in 0..k {
                let a_ip = a[i * k + p];
                for j in 0..n {
                    out[i * n + j] += a_ip * b[p * n + j];
                }
            }
        }
        out
    }

    fn add_vec(a: &[f32], b: &[f32]) -> Vec<f32> {
        a.iter().zip(b.iter()).map(|(x, y)| x + y).collect()
    }

    fn sub_vec(a: &[f32], b: &[f32]) -> Vec<f32> {
        a.iter().zip(b.iter()).map(|(x, y)| x - y).collect()
    }

    #[test]
    fn sw_dependency_graph_exact_quadrant_triggers_and_topological_validation() {
        assert_eq!(
            SwOutputDependencyGraph::dependencies(SwOutputQuadrant::C00),
            &[SwSubProductId::M0, SwSubProductId::M1]
        );
        assert_eq!(
            SwOutputDependencyGraph::dependencies(SwOutputQuadrant::C01),
            &[
                SwSubProductId::M0,
                SwSubProductId::M2,
                SwSubProductId::M3,
                SwSubProductId::M5,
            ]
        );
        assert_eq!(
            SwOutputDependencyGraph::dependencies(SwOutputQuadrant::C11),
            &[
                SwSubProductId::M0,
                SwSubProductId::M2,
                SwSubProductId::M3,
                SwSubProductId::M4,
            ]
        );
        assert_eq!(
            SwOutputDependencyGraph::dependencies(SwOutputQuadrant::C10),
            &[
                SwSubProductId::M0,
                SwSubProductId::M3,
                SwSubProductId::M4,
                SwSubProductId::M6,
            ]
        );

        // Exact minimal trigger test: removing any single dependency prevents emission.
        for quad in SwOutputQuadrant::ALL {
            let full_mask = SwOutputDependencyGraph::dependency_mask(quad);
            let ready = SwOutputDependencyGraph::newly_ready_quadrants(full_mask, 0);
            assert_eq!(ready, vec![quad], "exact mask must trigger only {quad:?}");

            // Already emitted must not fire again.
            assert!(
                SwOutputDependencyGraph::newly_ready_quadrants(full_mask, quad.bit()).is_empty()
            );

            // Missing any single dependency must prevent triggering `quad`.
            for &dep in SwOutputDependencyGraph::dependencies(quad) {
                let incomplete = full_mask & !dep.bit();
                let partial_ready = SwOutputDependencyGraph::newly_ready_quadrants(incomplete, 0);
                assert!(
                    !partial_ready.contains(&quad),
                    "quadrant {quad:?} triggered despite missing {dep:?}"
                );
            }
        }

        // Step-by-step trigger check along the canonical Winograd order.
        let canonical = [
            SwSubProductId::M0,
            SwSubProductId::M1,
            SwSubProductId::M3,
            SwSubProductId::M2,
            SwSubProductId::M5,
            SwSubProductId::M4,
            SwSubProductId::M6,
        ];
        assert!(SwOutputDependencyGraph::validate_topological_order(
            &canonical
        ));

        let interleaved_tile_order = [
            SwSubProductId::M0,
            SwSubProductId::M3,
            SwSubProductId::M2,
            SwSubProductId::M1,
            SwSubProductId::M5,
            SwSubProductId::M4,
            SwSubProductId::M6,
        ];
        assert!(SwOutputDependencyGraph::validate_topological_order(
            &interleaved_tile_order
        ));

        // Invalid orders: too short, duplicate sub-product, or missing sub-product.
        assert!(!SwOutputDependencyGraph::validate_topological_order(
            &canonical[..6]
        ));
        assert!(!SwOutputDependencyGraph::validate_topological_order(&[
            SwSubProductId::M0,
            SwSubProductId::M0,
            SwSubProductId::M1,
            SwSubProductId::M2,
            SwSubProductId::M3,
            SwSubProductId::M4,
            SwSubProductId::M5,
        ]));

        // Verify algebraic identity of the exact dependency sets on real 2x2 block GEMM.
        let (mh, kh, nh) = (4usize, 4usize, 4usize);
        let mk = |seed: f32, rows: usize, cols: usize| -> Vec<f32> {
            (0..rows * cols)
                .map(|i| ((i as f32 + seed) * 0.37).sin())
                .collect()
        };
        let a00 = mk(1.0, mh, kh);
        let a01 = mk(2.0, mh, kh);
        let a10 = mk(3.0, mh, kh);
        let a11 = mk(4.0, mh, kh);
        let b00 = mk(5.0, kh, nh);
        let b01 = mk(6.0, kh, nh);
        let b10 = mk(7.0, kh, nh);
        let b11 = mk(8.0, kh, nh);

        let s1 = add_vec(&a10, &a11);
        let s2 = sub_vec(&s1, &a00);
        let s3 = sub_vec(&a00, &a10);
        let s4 = sub_vec(&a01, &s2);
        let t1 = sub_vec(&b01, &b00);
        let t2 = sub_vec(&b11, &t1);
        let t3 = sub_vec(&b11, &b01);
        let t4 = sub_vec(&t2, &b10);

        let m0 = matmul_2d_f32(&a00, &b00, mh, kh, nh);
        let m1 = matmul_2d_f32(&a01, &b10, mh, kh, nh);
        let m2 = matmul_2d_f32(&s1, &t1, mh, kh, nh);
        let m3 = matmul_2d_f32(&s2, &t2, mh, kh, nh);
        let m4 = matmul_2d_f32(&s3, &t3, mh, kh, nh);
        let m5 = matmul_2d_f32(&s4, &b11, mh, kh, nh);
        let m6 = matmul_2d_f32(&a11, &t4, mh, kh, nh);

        let c00_sw = add_vec(&m0, &m1);
        let u1 = add_vec(&m0, &m3);
        let u2 = add_vec(&u1, &m2);
        let c01_sw = add_vec(&u2, &m5);
        let c11_sw = add_vec(&u2, &m4);
        let u3 = add_vec(&u1, &m4);
        let c10_sw = sub_vec(&u3, &m6);

        let c00_ref = add_vec(
            &matmul_2d_f32(&a00, &b00, mh, kh, nh),
            &matmul_2d_f32(&a01, &b10, mh, kh, nh),
        );
        let c01_ref = add_vec(
            &matmul_2d_f32(&a00, &b01, mh, kh, nh),
            &matmul_2d_f32(&a01, &b11, mh, kh, nh),
        );
        let c10_ref = add_vec(
            &matmul_2d_f32(&a10, &b00, mh, kh, nh),
            &matmul_2d_f32(&a11, &b10, mh, kh, nh),
        );
        let c11_ref = add_vec(
            &matmul_2d_f32(&a10, &b01, mh, kh, nh),
            &matmul_2d_f32(&a11, &b11, mh, kh, nh),
        );

        assert!(max_abs_diff(&c00_sw, &c00_ref) < 1e-5);
        assert!(max_abs_diff(&c01_sw, &c01_ref) < 1e-5);
        assert!(max_abs_diff(&c10_sw, &c10_ref) < 1e-5);
        assert!(max_abs_diff(&c11_sw, &c11_ref) < 1e-5);
    }

    #[test]
    fn tile_interleaving_eliminates_two_wave_gap_for_1_2_4_8_tiles() {
        // Edge case: 0 tiles.
        let (steps0, stats0) = SubCubicTileInterleaver::build_interleaved_schedule(0);
        assert!(steps0.is_empty());
        assert_eq!(stats0.total_waves, 0);
        assert_eq!(stats0.total_emitted_quadrants, 0);
        assert_eq!(stats0.max_idle_waves_between_emits, 0);

        for num_tiles in [1usize, 2, 4, 8] {
            let (naive_steps, naive_stats) =
                SubCubicTileInterleaver::build_naive_schedule(num_tiles);
            let (inter_steps, inter_stats) =
                SubCubicTileInterleaver::build_interleaved_schedule(num_tiles);

            // Both schedules must strictly obey SwOutputDependencyGraph and execute every
            // (tile, M_k) pair exactly once.
            assert!(
                SwOutputDependencyGraph::validate_schedule(&naive_steps, num_tiles),
                "naive schedule invalid for num_tiles={num_tiles}"
            );
            assert!(
                SwOutputDependencyGraph::validate_schedule(&inter_steps, num_tiles),
                "interleaved schedule invalid for num_tiles={num_tiles}"
            );

            // Exact step & emission counts.
            assert_eq!(naive_stats.num_tiles, num_tiles);
            assert_eq!(naive_stats.total_waves, 7 * num_tiles);
            assert_eq!(naive_stats.total_emitted_quadrants, 4 * num_tiles);
            assert_eq!(naive_stats.max_idle_waves_between_emits, 2);

            assert_eq!(inter_stats.num_tiles, num_tiles);
            assert_eq!(inter_stats.total_waves, 7 * num_tiles);
            assert_eq!(inter_stats.total_emitted_quadrants, 4 * num_tiles);
            assert_eq!(
                inter_stats.non_interleaved_max_idle_waves,
                naive_stats.max_idle_waves_between_emits
            );

            // Core SubCubic-LLM guarantee: max idle waves between emits <= 1 and strictly < naive!
            assert!(
                inter_stats.max_idle_waves_between_emits <= 1,
                "num_tiles={num_tiles}: expected <= 1 idle wave, got {}",
                inter_stats.max_idle_waves_between_emits
            );
            assert!(
                inter_stats.max_idle_waves_between_emits
                    < naive_stats.max_idle_waves_between_emits,
                "num_tiles={num_tiles}: interleaved ({}) must strictly beat naive ({})",
                inter_stats.max_idle_waves_between_emits,
                naive_stats.max_idle_waves_between_emits
            );

            // Verify every per-tile sub-product projection is a valid topological order
            // and at most 2 adjacent tiles are simultaneously live (started & unfinished).
            let mut per_tile_order: Vec<Vec<SwSubProductId>> =
                (0..num_tiles).map(|_| Vec::with_capacity(7)).collect();
            let mut started_count = vec![0usize; num_tiles];
            let mut max_live_tiles = 0usize;
            for step in &inter_steps {
                per_tile_order[step.tile_idx].push(step.sub_product);
                started_count[step.tile_idx] += 1;
                let live = started_count
                    .iter()
                    .filter(|&&c| c > 0 && c < 7)
                    .count();
                if live > max_live_tiles {
                    max_live_tiles = live;
                }
            }
            for order in &per_tile_order {
                assert!(SwOutputDependencyGraph::validate_topological_order(order));
            }
            assert!(
                max_live_tiles <= 2,
                "adjacent-tile interleaving must keep <= 2 live tiles, saw {max_live_tiles}"
            );
        }
    }

    #[test]
    fn comm_queue_bounded_capacity_and_telemetry_tracking() {
        let ctxs = cpu_ctxs(2);
        let backend = InProcessCollectiveBackend::new(2);
        let comm_pool = CommStreamPool::new(&ctxs).expect("comm stream pool");

        assert!(SubCubicCommQueue::new(0).is_err());
        let mut queue = SubCubicCommQueue::new(2).expect("bounded queue cap=2");
        assert_eq!(queue.capacity(), 2);
        assert!(queue.is_empty());

        let mk_pair = |seed: f32| -> Vec<DenseTensor> {
            vec![
                DenseTensor::from_f32_slice(&ctxs[0], &[2, 2], &[seed, seed + 1.0, seed + 2.0, seed + 3.0])
                    .expect("rank0"),
                DenseTensor::from_f32_slice(&ctxs[1], &[2, 2], &[seed * 2.0, seed, 1.0, -1.0])
                    .expect("rank1"),
            ]
        };

        let d0 = CommWarpDescriptor {
            tile_idx: 0,
            quadrant: SwOutputQuadrant::C00,
            wave_idx: 3,
            rank_group_size: 2,
            tensor_numel: 4,
        };
        let d1 = CommWarpDescriptor {
            tile_idx: 0,
            quadrant: SwOutputQuadrant::C01,
            wave_idx: 5,
            rank_group_size: 2,
            tensor_numel: 4,
        };
        let d2 = CommWarpDescriptor {
            tile_idx: 0,
            quadrant: SwOutputQuadrant::C11,
            wave_idx: 7,
            rank_group_size: 2,
            tensor_numel: 4,
        };

        queue
            .enqueue_ready_quadrant(d0, mk_pair(1.0))
            .expect("enqueue d0");
        assert_eq!(queue.peek_front_descriptor(), Some(d0));
        queue
            .enqueue_ready_quadrant(d1, mk_pair(2.0))
            .expect("enqueue d1");
        assert_eq!(queue.len(), 2);

        // Queue is full (capacity == 2) -> third enqueue must fail cleanly.
        assert!(queue.enqueue_ready_quadrant(d2, mk_pair(3.0)).is_err());

        let dispatched = queue
            .drain_to_collective_backend(&ctxs, &comm_pool, backend.as_ref(), ReduceOp::Sum)
            .expect("drain 2 entries");
        assert_eq!(dispatched.len(), 2);
        assert!(queue.is_empty());

        let tel = queue.telemetry();
        assert_eq!(tel.enqueued_quadrants, 2);
        assert_eq!(tel.completed_collectives, 2);
        assert_eq!(tel.max_queue_depth, 2);
        assert_eq!(tel.max_idle_waves, 1); // wave 3 -> wave 5 has 1 idle wave (wave 4)

        // Verify exact reduced values on both ranks for d0:
        // rank0=[1, 2, 3, 4], rank1=[2, 1, 1, -1] => sum=[3, 3, 4, 3].
        for h in &dispatched {
            h.handle
                .wait_on_compute_streams(&ctxs)
                .expect("wait_on_compute_streams");
        }
        let got_r0 = dispatched[0].rank_tensors[0]
            .to_f32_vec(&ctxs[0])
            .expect("read r0");
        let got_r1 = dispatched[0].rank_tensors[1]
            .to_f32_vec(&ctxs[1])
            .expect("read r1");
        assert_eq!(got_r0, vec![3.0, 3.0, 4.0, 3.0]);
        assert_eq!(got_r1, vec![3.0, 3.0, 4.0, 3.0]);
    }

    fn verify_overlapped_tp_allreduce(
        world_size: usize,
        num_tiles: usize,
        quad_rows: usize,
        quad_cols: usize,
        op: ReduceOp,
    ) {
        let ctxs = cpu_ctxs(world_size);
        let backend = InProcessCollectiveBackend::new(world_size);
        let quad_numel = quad_rows * quad_cols;

        // Build deterministic per-rank partial quadrant tiles.
        let mut rank_quadrant_tiles: Vec<Vec<[DenseTensor; 4]>> = Vec::with_capacity(world_size);
        for (r, ctx_r) in ctxs.iter().enumerate() {
            let mut tiles = Vec::with_capacity(num_tiles);
            for t in 0..num_tiles {
                let mk_quad = |q: usize| -> DenseTensor {
                    let data: Vec<f32> = (0..quad_numel)
                        .map(|i| {
                            let idx = (r * 1009 + t * 131 + q * 29 + i) as f32;
                            (idx * 0.17).sin() * 2.5 + (idx * 0.03).cos()
                        })
                        .collect();
                    DenseTensor::from_f32_slice(
                        ctx_r,
                        &[quad_rows as i64, quad_cols as i64],
                        &data,
                    )
                    .expect("allocate quadrant tensor")
                };
                tiles.push([mk_quad(0), mk_quad(1), mk_quad(2), mk_quad(3)]);
            }
            rank_quadrant_tiles.push(tiles);
        }

        // 1. Monolithic synchronous reference: assemble each rank's full matrix across all tiles
        //    and run a single synchronous `CollectiveBackend::all_reduce`.
        let mut monolithic_per_rank: Vec<DenseTensor> = (0..world_size)
            .map(|r| assemble_all_tiles(&ctxs[r], &rank_quadrant_tiles[r]))
            .collect();
        backend
            .all_reduce(&ctxs, &mut monolithic_per_rank, op)
            .expect("monolithic all_reduce");
        let ref_vals = monolithic_per_rank[0]
            .to_f32_vec(&ctxs[0])
            .expect("read monolithic ref");

        // 2. Overlapped SubCubic TP AllReduce (single-copy API).
        let (reduced_tiles, telemetry) =
            subcubic_tp_allreduce_overlapped(&ctxs, &rank_quadrant_tiles, backend.as_ref(), op)
                .expect("subcubic_tp_allreduce_overlapped");
        assert_eq!(reduced_tiles.len(), num_tiles);
        assert_eq!(telemetry.enqueued_quadrants, 4 * num_tiles);
        assert_eq!(telemetry.completed_collectives, 4 * num_tiles);
        assert!(telemetry.max_idle_waves <= 1);
        assert!(telemetry.max_queue_depth >= 1);

        let overlapped_full = assemble_all_tiles(&ctxs[0], &reduced_tiles);
        let overlapped_vals = overlapped_full
            .to_f32_vec(&ctxs[0])
            .expect("read overlapped full");
        let diff = max_abs_diff(&ref_vals, &overlapped_vals);
        assert!(
            diff < 1e-6,
            "world={world_size} tiles={num_tiles} op={op:?}: max_abs_diff={diff}"
        );
        // With InProcessCollectiveBackend on identical elementwise reductions, match is bit-exact!
        assert_eq!(ref_vals, overlapped_vals);

        // 3. All-ranks variant must return bit-exact identical reduced matrices on EVERY rank.
        let (all_rank_tiles, all_tel) = subcubic_tp_allreduce_overlapped_all_ranks(
            &ctxs,
            &rank_quadrant_tiles,
            backend.as_ref(),
            op,
        )
        .expect("subcubic_tp_allreduce_overlapped_all_ranks");
        assert_eq!(all_rank_tiles.len(), world_size);
        assert_eq!(all_tel, telemetry);
        for (r, tiles_r) in all_rank_tiles.iter().enumerate() {
            let full_r = assemble_all_tiles(&ctxs[r], tiles_r)
                .to_f32_vec(&ctxs[r])
                .expect("read rank r full");
            assert_eq!(full_r, ref_vals, "rank {r} diverged from monolithic ref");
        }
    }

    #[test]
    fn subcubic_tp_allreduce_overlapped_2rank_and_4rank_bit_exact_vs_monolithic() {
        // 2-rank TP across 1, 2, and 4 tiles with Sum and Avg.
        verify_overlapped_tp_allreduce(2, 1, 4, 6, ReduceOp::Sum);
        verify_overlapped_tp_allreduce(2, 2, 4, 6, ReduceOp::Sum);
        verify_overlapped_tp_allreduce(2, 4, 8, 4, ReduceOp::Avg);

        // 4-rank TP across 2, 4, and 8 tiles with Sum, Avg, and Max.
        verify_overlapped_tp_allreduce(4, 2, 4, 4, ReduceOp::Sum);
        verify_overlapped_tp_allreduce(4, 4, 6, 8, ReduceOp::Sum);
        verify_overlapped_tp_allreduce(4, 8, 4, 4, ReduceOp::Avg);
        verify_overlapped_tp_allreduce(4, 4, 4, 6, ReduceOp::Max);
    }

    #[test]
    fn subcubic_tp_allreduce_overlapped_rejects_mismatched_inputs() {
        let ctxs = cpu_ctxs(2);
        let backend = InProcessCollectiveBackend::new(2);

        // Empty tile list succeeds cleanly with zero telemetry.
        let empty: Vec<Vec<[DenseTensor; 4]>> = vec![Vec::new(), Vec::new()];
        let (out, tel) = subcubic_tp_allreduce_overlapped(&ctxs, &empty, backend.as_ref(), ReduceOp::Sum)
            .expect("empty tiles ok");
        assert!(out.is_empty());
        assert_eq!(tel, CommOverlapTelemetry::default());

        // Rank count mismatch returns InvalidArgument.
        assert!(subcubic_tp_allreduce_overlapped(
            &ctxs[..1],
            &empty,
            backend.as_ref(),
            ReduceOp::Sum
        )
        .is_err());

        // Tile count mismatch across ranks returns InvalidArgument.
        let mk_quad = |c: &ComputeContext| {
            DenseTensor::from_f32_slice(c, &[2, 2], &[1.0, 2.0, 3.0, 4.0]).expect("quad")
        };
        let mismatched_tiles = vec![
            vec![[
                mk_quad(&ctxs[0]),
                mk_quad(&ctxs[0]),
                mk_quad(&ctxs[0]),
                mk_quad(&ctxs[0]),
            ]],
            Vec::new(),
        ];
        assert!(subcubic_tp_allreduce_overlapped(
            &ctxs,
            &mismatched_tiles,
            backend.as_ref(),
            ReduceOp::Sum
        )
        .is_err());
    }

    #[test]
    fn end_to_end_4rank_winograd_rowwise_tp_gemm_overlapped_matches_dense_reference() {
        // Rowwise TP GEMM: C = sum_{r=0..W-1} A^(r) @ B^(r) across 4 ranks and 4 tiled 2x2 blocks,
        // where each rank computes Winograd sub-products M0..M6 strictly following the interleaved
        // schedule and reduces completed quadrants via `subcubic_tp_allreduce_overlapped`.
        let world_size = 4usize;
        let num_tiles = 4usize;
        let (mh, kh, nh) = (4usize, 4usize, 6usize);
        let tile_m = 2 * mh;
        let tile_k = 2 * kh;
        let tile_n = 2 * nh;

        let ctxs = cpu_ctxs(world_size);
        let backend = InProcessCollectiveBackend::new(world_size);
        let (steps, stats) = SubCubicTileInterleaver::build_interleaved_schedule(num_tiles);
        assert_eq!(stats.max_idle_waves_between_emits, 1);
        assert_eq!(stats.non_interleaved_max_idle_waves, 2);

        // Generate per-rank, per-tile 2x2 sub-blocks A^(r, t) and B^(r, t).
        let mk_block = |r: usize, t: usize, tag: usize, rows: usize, cols: usize| -> Vec<f32> {
            (0..rows * cols)
                .map(|i| {
                    let v = (r * 521 + t * 89 + tag * 17 + i) as f32;
                    (v * 0.23).sin() * 0.6
                })
                .collect()
        };

        let mut rank_quadrant_tiles: Vec<Vec<[DenseTensor; 4]>> = Vec::with_capacity(world_size);
        let mut dense_ref_tiles: Vec<Vec<f32>> =
            (0..num_tiles).map(|_| vec![0.0f32; tile_m * tile_n]).collect();

        for (r, ctx_r) in ctxs.iter().enumerate() {
            // Prepare A_ij and B_ij blocks for each tile on rank r.
            let mut a_blocks: Vec<[Vec<f32>; 4]> = Vec::with_capacity(num_tiles);
            let mut b_blocks: Vec<[Vec<f32>; 4]> = Vec::with_capacity(num_tiles);
            for (t, dense_ref) in dense_ref_tiles.iter_mut().enumerate() {
                let a00 = mk_block(r, t, 0, mh, kh);
                let a01 = mk_block(r, t, 1, mh, kh);
                let a10 = mk_block(r, t, 2, mh, kh);
                let a11 = mk_block(r, t, 3, mh, kh);
                let b00 = mk_block(r, t, 4, kh, nh);
                let b01 = mk_block(r, t, 5, kh, nh);
                let b10 = mk_block(r, t, 6, kh, nh);
                let b11 = mk_block(r, t, 7, kh, nh);

                // Accumulate dense exact reference C_tile += A_full^(r,t) @ B_full^(r,t).
                let mut a_full = vec![0.0f32; tile_m * tile_k];
                let mut b_full = vec![0.0f32; tile_k * tile_n];
                for i in 0..mh {
                    for j in 0..kh {
                        a_full[i * tile_k + j] = a00[i * kh + j];
                        a_full[i * tile_k + (kh + j)] = a01[i * kh + j];
                        a_full[(mh + i) * tile_k + j] = a10[i * kh + j];
                        a_full[(mh + i) * tile_k + (kh + j)] = a11[i * kh + j];
                    }
                }
                for i in 0..kh {
                    for j in 0..nh {
                        b_full[i * tile_n + j] = b00[i * nh + j];
                        b_full[i * tile_n + (nh + j)] = b01[i * nh + j];
                        b_full[(kh + i) * tile_n + j] = b10[i * nh + j];
                        b_full[(kh + i) * tile_n + (nh + j)] = b11[i * nh + j];
                    }
                }
                let partial_dense = matmul_2d_f32(&a_full, &b_full, tile_m, tile_k, tile_n);
                for (acc, &v) in dense_ref.iter_mut().zip(partial_dense.iter()) {
                    *acc += v;
                }

                a_blocks.push([a00, a01, a10, a11]);
                b_blocks.push([b00, b01, b10, b11]);
            }

            // Execute sub-products strictly following the interleaved wave schedule.
            let mut m_products: Vec<[Option<Vec<f32>>; 7]> = (0..num_tiles)
                .map(|_| [None, None, None, None, None, None, None])
                .collect();
            let mut c_quads: Vec<[Option<DenseTensor>; 4]> = (0..num_tiles)
                .map(|_| [None, None, None, None])
                .collect();

            for step in &steps {
                let t = step.tile_idx;
                let [ref a00, ref a01, ref a10, ref a11] = a_blocks[t];
                let [ref b00, ref b01, ref b10, ref b11] = b_blocks[t];
                let prod = match step.sub_product {
                    SwSubProductId::M0 => matmul_2d_f32(a00, b00, mh, kh, nh),
                    SwSubProductId::M1 => matmul_2d_f32(a01, b10, mh, kh, nh),
                    SwSubProductId::M2 => {
                        let s1 = add_vec(a10, a11);
                        let t1 = sub_vec(b01, b00);
                        matmul_2d_f32(&s1, &t1, mh, kh, nh)
                    }
                    SwSubProductId::M3 => {
                        let s2 = sub_vec(&add_vec(a10, a11), a00);
                        let t2 = sub_vec(b11, &sub_vec(b01, b00));
                        matmul_2d_f32(&s2, &t2, mh, kh, nh)
                    }
                    SwSubProductId::M4 => {
                        let s3 = sub_vec(a00, a10);
                        let t3 = sub_vec(b11, b01);
                        matmul_2d_f32(&s3, &t3, mh, kh, nh)
                    }
                    SwSubProductId::M5 => {
                        let s2 = sub_vec(&add_vec(a10, a11), a00);
                        let s4 = sub_vec(a01, &s2);
                        matmul_2d_f32(&s4, b11, mh, kh, nh)
                    }
                    SwSubProductId::M6 => {
                        let t2 = sub_vec(b11, &sub_vec(b01, b00));
                        let t4 = sub_vec(&t2, b10);
                        matmul_2d_f32(a11, &t4, mh, kh, nh)
                    }
                };
                m_products[t][step.sub_product.index()] = Some(prod);

                for &quad in &step.ready_to_emit {
                    // Assert EVERY dependency in SwOutputDependencyGraph is already materialized.
                    for &dep in SwOutputDependencyGraph::dependencies(quad) {
                        assert!(m_products[t][dep.index()].is_some());
                    }
                    let get_m = |id: SwSubProductId| -> &[f32] {
                        m_products[t][id.index()]
                            .as_deref()
                            .expect("dependency materialized")
                    };
                    let quad_data = match quad {
                        SwOutputQuadrant::C00 => add_vec(get_m(SwSubProductId::M0), get_m(SwSubProductId::M1)),
                        SwOutputQuadrant::C01 => add_vec(
                            &add_vec(
                                &add_vec(get_m(SwSubProductId::M0), get_m(SwSubProductId::M3)),
                                get_m(SwSubProductId::M2),
                            ),
                            get_m(SwSubProductId::M5),
                        ),
                        SwOutputQuadrant::C11 => add_vec(
                            &add_vec(
                                &add_vec(get_m(SwSubProductId::M0), get_m(SwSubProductId::M3)),
                                get_m(SwSubProductId::M2),
                            ),
                            get_m(SwSubProductId::M4),
                        ),
                        SwOutputQuadrant::C10 => sub_vec(
                            &add_vec(
                                &add_vec(get_m(SwSubProductId::M0), get_m(SwSubProductId::M3)),
                                get_m(SwSubProductId::M4),
                            ),
                            get_m(SwSubProductId::M6),
                        ),
                    };
                    let tensor = DenseTensor::from_f32_slice(
                        ctx_r,
                        &[mh as i64, nh as i64],
                        &quad_data,
                    )
                    .expect("quadrant tensor");
                    c_quads[t][quad.index()] = Some(tensor);
                }
            }

            let tiles_r: Vec<[DenseTensor; 4]> = c_quads
                .into_iter()
                .map(|[q0, q1, q2, q3]| {
                    [
                        q0.expect("C00"),
                        q1.expect("C01"),
                        q2.expect("C10"),
                        q3.expect("C11"),
                    ]
                })
                .collect();
            rank_quadrant_tiles.push(tiles_r);
        }

        let (reduced_tiles, telemetry) = subcubic_tp_allreduce_overlapped(
            &ctxs,
            &rank_quadrant_tiles,
            backend.as_ref(),
            ReduceOp::Sum,
        )
        .expect("overlapped TP allreduce");
        assert_eq!(telemetry.enqueued_quadrants, 4 * num_tiles);
        assert_eq!(telemetry.completed_collectives, 4 * num_tiles);
        assert_eq!(telemetry.max_idle_waves, 1);

        for (t, reduced_quads) in reduced_tiles.iter().enumerate() {
            let got = assemble_tile_matrix(&ctxs[0], reduced_quads)
                .to_f32_vec(&ctxs[0])
                .expect("read reduced tile");
            let diff = max_abs_diff(&got, &dense_ref_tiles[t]);
            assert!(
                diff < 1e-5,
                "tile {t} Winograd+Overlapped TP GEMM diverged from dense reference: max_diff={diff}"
            );
        }
    }
}
