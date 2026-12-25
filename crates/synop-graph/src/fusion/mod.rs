//! Phase J1: Generalized DAG Subgraph Fusion Engine (`FusedRegionIr`, `FusedMicroOp`,
//! `FusionPartitioner`, `general_fusion_pass`) + Reference CPU Region Evaluator.
//!
//! Replaces hardcoded 2-pattern fusion with an arbitrary-DAG, convexity-verified, multi-output
//! subgraph fusion pass supporting:
//! - Vertical producer-consumer fusion (arbitrary Elementwise + Broadcast + Activation + Quant +
//!   Frontier `GatedResidualMix`/`Softcap`/`SwiGlu` + Backward `ActivationBwd` chains)
//! - Horizontal / multi-output fusion (preserves residual skip connections in 1 pass)
//! - Row-reduction fusion (`Pre-ops -> RmsNorm -> Post-ops` in a single row-parallel kernel)
//! - Algebraic FMA canonicalization (`a * b + c -> Fma(a, b, c)`)
//! - Strict `remat_epoch` scoping and topological acyclicity proof (convex cluster merge)
//! - Canonical 64-bit structural fingerprinting for cross-layer JIT kernel deduplication.

pub(crate) mod eval;
mod lowerer;
mod partitioner;

pub use partitioner::{FusionPolicy, GeneralFusionReport, general_fusion_pass};

use crate::ir::ValueId;

/// Loop-nest topology of a compiled [`FusedRegionIr`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum FusedRegionKind {
    /// Pure 1D contiguous elementwise DAG over `total_elems` elements (`begin..end`).
    Elementwise1D { total_elems: usize },
    /// 2D row-parallel elementwise DAG with 1D `[cols]` last-dim broadcast inputs.
    Elementwise2D { rows: usize, cols: usize },
    /// Row-parallel fused `Pre-ops -> RmsNorm(rstd) -> Post-ops` kernel over `(rows, cols)`.
    RowRmsNormFused { rows: usize, cols: usize },
}

/// SSA micro-operation inside a [`FusedRegionIr`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FusedMicroOp {
    /// Load from external input buffer `in_idx` (indexed by `col` if `broadcast_last_dim`).
    LoadInput {
        dst: u16,
        in_idx: u16,
        broadcast_last_dim: bool,
    },
    /// Materialize scalar f32 constant bit pattern.
    ConstF32 { dst: u16, bits: u32 },
    Add { dst: u16, a: u16, b: u16 },
    Sub { dst: u16, a: u16, b: u16 },
    Mul { dst: u16, a: u16, b: u16 },
    Div { dst: u16, a: u16, b: u16 },
    /// Fused multiply-add `a * b + c` (lowers directly to x86_64 `vfmadd213ps`).
    Fma { dst: u16, a: u16, b: u16, c: u16 },
    Neg { dst: u16, x: u16 },
    Abs { dst: u16, x: u16 },
    Sqrt { dst: u16, x: u16 },
    Rsqrt { dst: u16, x: u16, eps_bits: u32 },
    Exp { dst: u16, x: u16 },
    Tanh { dst: u16, x: u16 },
    Sigmoid { dst: u16, x: u16 },
    Relu { dst: u16, x: u16 },
    Silu { dst: u16, x: u16 },
    Gelu { dst: u16, x: u16 },
    Softcap { dst: u16, x: u16, cap_bits: u32 },
    Clamp {
        dst: u16,
        x: u16,
        min_bits: u32,
        max_bits: u32,
    },
    /// Activation backward derivative: `dy * act'(x)` (`op_tag`: 0=Relu, 1=Gelu, 2=Silu, 3=Sigmoid, 4=Tanh).
    ActBwd {
        dst: u16,
        dy: u16,
        x: u16,
        op_tag: u8,
    },
    /// Row-reduction barrier: computes `rstd = 1 / sqrt(mean_col(x^2) + eps)` over the row.
    /// Everything before this op belongs to Pass 1; everything after belongs to Pass 2.
    RowRmsRstd { dst: u16, x: u16, eps_bits: u32 },
    /// Store virtual register `src` into external output buffer `out_idx`.
    StoreOutput { out_idx: u16, src: u16 },
}

/// Self-contained, target-agnostic fused kernel IR produced by [`FusionPartitioner`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusedRegionIr {
    pub kind: FusedRegionKind,
    /// Graph-level SSA values bound to external input slots `0..external_inputs.len()`.
    pub external_inputs: Vec<ValueId>,
    /// Whether each external input is a 1D `[cols]` last-dim broadcast vector.
    pub input_broadcast_last_dim: Vec<bool>,
    /// Number of external output tensors produced by this fused region (supports multi-output!).
    pub num_outputs: usize,
    /// Total virtual SSA registers used inside `ops` (`0..num_vregs`).
    pub num_vregs: u16,
    /// Flat SSA micro-operation program.
    pub ops: Vec<FusedMicroOp>,
    /// Number of original `IrGraph` compute nodes absorbed into this region.
    pub fused_node_count: usize,
}

fn fnv_mix_u64(mut h: u64, v: u64) -> u64 {
    for b in v.to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

impl FusedRegionIr {
    /// Computes a canonical 64-bit structural fingerprint independent of concrete `ValueId`s
    /// so identical fused subgraphs across layers share one compiled W^X JIT kernel!
    pub fn structural_fingerprint(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        match self.kind {
            FusedRegionKind::Elementwise1D { .. } => {
                h = fnv_mix_u64(h, 1);
            }
            FusedRegionKind::Elementwise2D { cols, .. } => {
                h = fnv_mix_u64(h, 2);
                h = fnv_mix_u64(h, cols as u64);
            }
            FusedRegionKind::RowRmsNormFused { cols, .. } => {
                h = fnv_mix_u64(h, 3);
                h = fnv_mix_u64(h, cols as u64);
            }
        }
        h = fnv_mix_u64(h, self.external_inputs.len() as u64);
        for &bc in &self.input_broadcast_last_dim {
            h = fnv_mix_u64(h, bc as u64);
        }
        h = fnv_mix_u64(h, self.num_outputs as u64);
        h = fnv_mix_u64(h, self.num_vregs as u64);
        h = fnv_mix_u64(h, self.ops.len() as u64);
        for op in &self.ops {
            match *op {
                FusedMicroOp::LoadInput {
                    dst,
                    in_idx,
                    broadcast_last_dim,
                } => {
                    h = fnv_mix_u64(h, 10);
                    h = fnv_mix_u64(
                        h,
                        ((dst as u64) << 32) | ((in_idx as u64) << 1) | (broadcast_last_dim as u64),
                    );
                }
                FusedMicroOp::ConstF32 { dst, bits } => {
                    h = fnv_mix_u64(h, 11);
                    h = fnv_mix_u64(h, ((dst as u64) << 32) | bits as u64);
                }
                FusedMicroOp::Add { dst, a, b } => {
                    h = fnv_mix_u64(h, 12);
                    h = fnv_mix_u64(h, ((dst as u64) << 32) | ((a as u64) << 16) | b as u64);
                }
                FusedMicroOp::Sub { dst, a, b } => {
                    h = fnv_mix_u64(h, 13);
                    h = fnv_mix_u64(h, ((dst as u64) << 32) | ((a as u64) << 16) | b as u64);
                }
                FusedMicroOp::Mul { dst, a, b } => {
                    h = fnv_mix_u64(h, 14);
                    h = fnv_mix_u64(h, ((dst as u64) << 32) | ((a as u64) << 16) | b as u64);
                }
                FusedMicroOp::Div { dst, a, b } => {
                    h = fnv_mix_u64(h, 15);
                    h = fnv_mix_u64(h, ((dst as u64) << 32) | ((a as u64) << 16) | b as u64);
                }
                FusedMicroOp::Fma { dst, a, b, c } => {
                    h = fnv_mix_u64(h, 16);
                    h = fnv_mix_u64(
                        h,
                        ((dst as u64) << 48)
                            | ((a as u64) << 32)
                            | ((b as u64) << 16)
                            | (c as u64),
                    );
                }
                FusedMicroOp::Neg { dst, x } => {
                    h = fnv_mix_u64(h, 17);
                    h = fnv_mix_u64(h, ((dst as u64) << 16) | x as u64);
                }
                FusedMicroOp::Abs { dst, x } => {
                    h = fnv_mix_u64(h, 18);
                    h = fnv_mix_u64(h, ((dst as u64) << 16) | x as u64);
                }
                FusedMicroOp::Sqrt { dst, x } => {
                    h = fnv_mix_u64(h, 19);
                    h = fnv_mix_u64(h, ((dst as u64) << 16) | x as u64);
                }
                FusedMicroOp::Rsqrt { dst, x, eps_bits } => {
                    h = fnv_mix_u64(h, 20);
                    h = fnv_mix_u64(h, ((dst as u64) << 48) | ((x as u64) << 32) | eps_bits as u64);
                }
                FusedMicroOp::Exp { dst, x } => {
                    h = fnv_mix_u64(h, 21);
                    h = fnv_mix_u64(h, ((dst as u64) << 16) | x as u64);
                }
                FusedMicroOp::Tanh { dst, x } => {
                    h = fnv_mix_u64(h, 22);
                    h = fnv_mix_u64(h, ((dst as u64) << 16) | x as u64);
                }
                FusedMicroOp::Sigmoid { dst, x } => {
                    h = fnv_mix_u64(h, 23);
                    h = fnv_mix_u64(h, ((dst as u64) << 16) | x as u64);
                }
                FusedMicroOp::Relu { dst, x } => {
                    h = fnv_mix_u64(h, 24);
                    h = fnv_mix_u64(h, ((dst as u64) << 16) | x as u64);
                }
                FusedMicroOp::Silu { dst, x } => {
                    h = fnv_mix_u64(h, 25);
                    h = fnv_mix_u64(h, ((dst as u64) << 16) | x as u64);
                }
                FusedMicroOp::Gelu { dst, x } => {
                    h = fnv_mix_u64(h, 26);
                    h = fnv_mix_u64(h, ((dst as u64) << 16) | x as u64);
                }
                FusedMicroOp::Softcap { dst, x, cap_bits } => {
                    h = fnv_mix_u64(h, 27);
                    h = fnv_mix_u64(h, ((dst as u64) << 48) | ((x as u64) << 32) | cap_bits as u64);
                }
                FusedMicroOp::Clamp {
                    dst,
                    x,
                    min_bits,
                    max_bits,
                } => {
                    h = fnv_mix_u64(h, 28);
                    h = fnv_mix_u64(h, ((dst as u64) << 16) | x as u64);
                    h = fnv_mix_u64(h, ((min_bits as u64) << 32) | max_bits as u64);
                }
                FusedMicroOp::ActBwd { dst, dy, x, op_tag } => {
                    h = fnv_mix_u64(h, 29);
                    h = fnv_mix_u64(
                        h,
                        ((dst as u64) << 40)
                            | ((dy as u64) << 24)
                            | ((x as u64) << 8)
                            | op_tag as u64,
                    );
                }
                FusedMicroOp::RowRmsRstd { dst, x, eps_bits } => {
                    h = fnv_mix_u64(h, 30);
                    h = fnv_mix_u64(h, ((dst as u64) << 48) | ((x as u64) << 32) | eps_bits as u64);
                }
                FusedMicroOp::StoreOutput { out_idx, src } => {
                    h = fnv_mix_u64(h, 31);
                    h = fnv_mix_u64(h, ((out_idx as u64) << 16) | src as u64);
                }
            }
        }
        h
    }

    /// Splits a `RowRmsNormFused` region into `(pre_ops, rstd_op, post_ops)`.
    pub fn split_rms_barrier(
        &self,
    ) -> Option<(&[FusedMicroOp], FusedMicroOp, &[FusedMicroOp])> {
        let pos = self
            .ops
            .iter()
            .position(|op| matches!(op, FusedMicroOp::RowRmsRstd { .. }))?;
        Some((&self.ops[..pos], self.ops[pos], &self.ops[pos + 1..]))
    }

    /// Intra-region linear-scan virtual-register coloring pass.
    ///
    /// Reuses dead virtual registers across the micro-op tape so typical fused transformer blocks
    /// fit 100% inside x86_64 AVX2 `ymm0..ymm10` with ZERO stack spills!
    /// For `RowRmsNormFused`, keeps `rstd_vreg`'s live interval pinned from `[0, last_use]` so
    /// Pass 2's re-execution of `pre_ops` can never clobber `rstd`.
    pub fn compact_vregs(&mut self) {
        let n_vregs = self.num_vregs as usize;
        if n_vregs == 0 || self.ops.is_empty() {
            return;
        }
        let mut def_pos = vec![usize::MAX; n_vregs];
        let mut last_use = vec![0usize; n_vregs];

        #[inline]
        fn touch_use(last_use: &mut [usize], r: u16, pos: usize) {
            let idx = r as usize;
            if pos > last_use[idx] {
                last_use[idx] = pos;
            }
        }
        #[inline]
        fn touch_def(def_pos: &mut [usize], last_use: &mut [usize], r: u16, pos: usize) {
            let idx = r as usize;
            if def_pos[idx] == usize::MAX {
                def_pos[idx] = pos;
            }
            if pos > last_use[idx] {
                last_use[idx] = pos;
            }
        }

        for (pos, op) in self.ops.iter().enumerate() {
            match *op {
                FusedMicroOp::LoadInput { dst, .. } | FusedMicroOp::ConstF32 { dst, .. } => {
                    touch_def(&mut def_pos, &mut last_use, dst, pos);
                }
                FusedMicroOp::Add { dst, a, b }
                | FusedMicroOp::Sub { dst, a, b }
                | FusedMicroOp::Mul { dst, a, b }
                | FusedMicroOp::Div { dst, a, b } => {
                    touch_use(&mut last_use, a, pos);
                    touch_use(&mut last_use, b, pos);
                    touch_def(&mut def_pos, &mut last_use, dst, pos);
                }
                FusedMicroOp::Fma { dst, a, b, c } => {
                    touch_use(&mut last_use, a, pos);
                    touch_use(&mut last_use, b, pos);
                    touch_use(&mut last_use, c, pos);
                    touch_def(&mut def_pos, &mut last_use, dst, pos);
                }
                FusedMicroOp::Neg { dst, x }
                | FusedMicroOp::Abs { dst, x }
                | FusedMicroOp::Sqrt { dst, x }
                | FusedMicroOp::Rsqrt { dst, x, .. }
                | FusedMicroOp::Exp { dst, x }
                | FusedMicroOp::Tanh { dst, x }
                | FusedMicroOp::Sigmoid { dst, x }
                | FusedMicroOp::Relu { dst, x }
                | FusedMicroOp::Silu { dst, x }
                | FusedMicroOp::Gelu { dst, x }
                | FusedMicroOp::Softcap { dst, x, .. }
                | FusedMicroOp::Clamp { dst, x, .. } => {
                    touch_use(&mut last_use, x, pos);
                    touch_def(&mut def_pos, &mut last_use, dst, pos);
                }
                FusedMicroOp::ActBwd { dst, dy, x, .. } => {
                    touch_use(&mut last_use, dy, pos);
                    touch_use(&mut last_use, x, pos);
                    touch_def(&mut def_pos, &mut last_use, dst, pos);
                }
                FusedMicroOp::RowRmsRstd { dst, x, .. } => {
                    touch_use(&mut last_use, x, pos);
                    // `rstd` is loop-invariant across the entire Pass 2 column loop (`pre_ops` + `post_ops`)!
                    def_pos[dst as usize] = 0;
                    last_use[dst as usize] = self.ops.len();
                }
                FusedMicroOp::StoreOutput { src, .. } => {
                    touch_use(&mut last_use, src, pos);
                }
            }
        }

        // Collect defined virtual registers sorted by `(def_pos, old_vreg)`.
        let mut intervals: Vec<(usize, usize, usize)> = Vec::with_capacity(n_vregs);
        for v in 0..n_vregs {
            if def_pos[v] != usize::MAX {
                intervals.push((def_pos[v], last_use[v], v));
            }
        }
        intervals.sort_unstable();

        // Linear-scan coloring: free any slot whose `end < cur_start` (strict `<` prevents
        // destination from aliasing any live input of the exact same instruction).
        let mut remap = vec![0u16; n_vregs];
        let mut active: Vec<(usize, u16)> = Vec::new(); // (end_pos, phys_slot)
        let mut free_slots: Vec<u16> = Vec::new();
        let mut next_slot = 0u16;

        for (start, end, old_v) in intervals {
            active.retain(|&(a_end, slot)| {
                if a_end < start {
                    free_slots.push(slot);
                    false
                } else {
                    true
                }
            });
            free_slots.sort_unstable_by(|a, b| b.cmp(a)); // pop lowest slot first!
            let slot = if let Some(s) = free_slots.pop() {
                s
            } else {
                let s = next_slot;
                next_slot += 1;
                s
            };
            remap[old_v] = slot;
            active.push((end, slot));
        }

        let r = |v: &mut u16| *v = remap[*v as usize];
        for op in &mut self.ops {
            match op {
                FusedMicroOp::LoadInput { dst, .. } | FusedMicroOp::ConstF32 { dst, .. } => {
                    r(dst);
                }
                FusedMicroOp::Add { dst, a, b }
                | FusedMicroOp::Sub { dst, a, b }
                | FusedMicroOp::Mul { dst, a, b }
                | FusedMicroOp::Div { dst, a, b } => {
                    r(dst);
                    r(a);
                    r(b);
                }
                FusedMicroOp::Fma { dst, a, b, c } => {
                    r(dst);
                    r(a);
                    r(b);
                    r(c);
                }
                FusedMicroOp::Neg { dst, x }
                | FusedMicroOp::Abs { dst, x }
                | FusedMicroOp::Sqrt { dst, x }
                | FusedMicroOp::Rsqrt { dst, x, .. }
                | FusedMicroOp::Exp { dst, x }
                | FusedMicroOp::Tanh { dst, x }
                | FusedMicroOp::Sigmoid { dst, x }
                | FusedMicroOp::Relu { dst, x }
                | FusedMicroOp::Silu { dst, x }
                | FusedMicroOp::Gelu { dst, x }
                | FusedMicroOp::Softcap { dst, x, .. }
                | FusedMicroOp::Clamp { dst, x, .. }
                | FusedMicroOp::RowRmsRstd { dst, x, .. } => {
                    r(dst);
                    r(x);
                }
                FusedMicroOp::ActBwd { dst, dy, x, .. } => {
                    r(dst);
                    r(dy);
                    r(x);
                }
                FusedMicroOp::StoreOutput { src, .. } => {
                    r(src);
                }
            }
        }
        self.num_vregs = next_slot;
    }
}
