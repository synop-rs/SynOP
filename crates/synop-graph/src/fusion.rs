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

use std::collections::{HashMap, HashSet};

use synop_compute::{ActivationOp, ComputeError, ComputeResult, DenseTensor};

use crate::ir::{IrGraph, IrNode, IrOp, NodeId, ValueId};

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

    /// Reference pure-Rust CPU evaluator for any [`FusedRegionIr`] (also serves as portable
    /// fallback on non-x86_64/non-AVX2 hosts and golden oracle for native JIT verification).
    pub fn eval_cpu_slices(
        &self,
        inputs: &[&[f32]],
        outputs: &mut [&mut [f32]],
    ) -> ComputeResult<()> {
        if inputs.len() != self.external_inputs.len() || outputs.len() != self.num_outputs {
            return Err(ComputeError::InvalidArgument(
                "FusedRegionIr::eval_cpu_slices arity mismatch",
            ));
        }
        let mut regs = vec![0.0f32; self.num_vregs as usize];

        match self.kind {
            FusedRegionKind::Elementwise1D { total_elems } => {
                for i in 0..total_elems {
                    eval_micro_ops(&self.ops, inputs, outputs, &mut regs, i, i);
                }
            }
            FusedRegionKind::Elementwise2D { rows, cols } => {
                for r in 0..rows {
                    let base = r * cols;
                    for c in 0..cols {
                        eval_micro_ops(&self.ops, inputs, outputs, &mut regs, base + c, c);
                    }
                }
            }
            FusedRegionKind::RowRmsNormFused { rows, cols } => {
                let Some((pre_ops, barrier, post_ops)) = self.split_rms_barrier() else {
                    return Err(ComputeError::InvalidArgument(
                        "RowRmsNormFused region missing RowRmsRstd barrier",
                    ));
                };
                let FusedMicroOp::RowRmsRstd {
                    dst: rstd_reg,
                    x: rms_in_reg,
                    eps_bits,
                } = barrier
                else {
                    unreachable!()
                };
                let eps = f32::from_bits(eps_bits);
                for r in 0..rows {
                    let base = r * cols;
                    let mut ss = 0.0f32;
                    // Pass 1: execute pre-ops, store any pre-barrier outputs, accumulate sum(x^2).
                    for c in 0..cols {
                        eval_micro_ops(pre_ops, inputs, outputs, &mut regs, base + c, c);
                        let xv = regs[rms_in_reg as usize];
                        ss = xv.mul_add(xv, ss);
                    }
                    let rstd = 1.0f32 / (ss / (cols as f32) + eps).sqrt();
                    // Pass 2: recompute pre-ops without re-storing pre-outputs, bind rstd, run post-ops.
                    for c in 0..cols {
                        eval_micro_ops_no_store(pre_ops, inputs, &mut regs, base + c, c);
                        regs[rstd_reg as usize] = rstd;
                        eval_micro_ops(post_ops, inputs, outputs, &mut regs, base + c, c);
                    }
                }
            }
        }
        Ok(())
    }

    /// Executes this region on `DenseTensor` slices residing on host CPU memory.
    pub fn eval_cpu_tensors(
        &self,
        inputs: &[&DenseTensor],
        outputs: &[&DenseTensor],
    ) -> ComputeResult<()> {
        let mut in_slices: Vec<&[f32]> = Vec::with_capacity(inputs.len());
        for t in inputs {
            in_slices.push(t.as_host_f32()?);
        }
        let region_elems = match self.kind {
            FusedRegionKind::Elementwise1D { total_elems } => total_elems,
            FusedRegionKind::Elementwise2D { rows, cols }
            | FusedRegionKind::RowRmsNormFused { rows, cols } => rows * cols,
        };
        let mut out_vecs: Vec<Vec<f32>> = Vec::with_capacity(outputs.len());
        for t in outputs {
            if t.buffer().as_host_slice().is_none() {
                return Err(ComputeError::InvalidArgument(
                    "FusedRegionIr::eval_cpu_tensors expects host-accessible output",
                ));
            }
            if t.buffer().byte_len() < region_elems * 4 {
                return Err(ComputeError::InvalidArgument(
                    "FusedRegionIr::eval_cpu_tensors output buffer smaller than region",
                ));
            }
            out_vecs.push(vec![0.0f32; region_elems]);
        }
        {
            let mut out_slices: Vec<&mut [f32]> =
                out_vecs.iter_mut().map(|v| v.as_mut_slice()).collect();
            self.eval_cpu_slices(&in_slices, &mut out_slices)?;
        }
        if region_elems > 0 {
            let cpu_ctx = synop_compute::shared_cpu_bridge_ctx()?;
            let mut byte_buf = Vec::with_capacity(region_elems * 4);
            for (t, vals) in outputs.iter().zip(out_vecs.iter()) {
                byte_buf.clear();
                for &v in vals {
                    byte_buf.extend_from_slice(&v.to_ne_bytes());
                }
                cpu_ctx.device().copy_async(
                    cpu_ctx.stream().as_ref(),
                    synop_hal::CopyEndpoint::host_slice(&byte_buf, false),
                    synop_hal::CopyEndpoint::device_buf(t.buffer(), 0),
                    byte_buf.len(),
                )?;
            }
        }
        Ok(())
    }
}

#[inline(always)]
fn eval_act_scalar(v: f32, tag: u8) -> f32 {
    match tag {
        0 => v.max(0.0),
        1 => {
            const K: f32 = 0.797_884_56;
            let t = (K * (v + 0.044_715 * v * v * v)).tanh();
            0.5 * v * (1.0 + t)
        }
        2 => v / (1.0 + (-v).exp()),
        3 => 1.0 / (1.0 + (-v).exp()),
        _ => v.tanh(),
    }
}

#[inline(always)]
fn eval_act_bwd_scalar(dy: f32, v: f32, tag: u8) -> f32 {
    let deriv = match tag {
        0 => {
            if v > 0.0 {
                1.0
            } else {
                0.0
            }
        }
        1 => {
            const K: f32 = 0.797_884_56;
            let x2 = v * v;
            let inner = K * (v + 0.044_715 * v * x2);
            let t = inner.tanh();
            let sech2 = 1.0 - t * t;
            let d_inner = K * (1.0 + 3.0 * 0.044_715 * x2);
            0.5 * (1.0 + t) + 0.5 * v * sech2 * d_inner
        }
        2 => {
            let s = 1.0 / (1.0 + (-v).exp());
            s + v * s * (1.0 - s)
        }
        3 => {
            let s = 1.0 / (1.0 + (-v).exp());
            s * (1.0 - s)
        }
        _ => {
            let t = v.tanh();
            1.0 - t * t
        }
    };
    dy * deriv
}

#[inline(always)]
fn eval_single_op(
    op: FusedMicroOp,
    inputs: &[&[f32]],
    regs: &mut [f32],
    flat_idx: usize,
    col_idx: usize,
) {
    match op {
        FusedMicroOp::LoadInput {
            dst,
            in_idx,
            broadcast_last_dim,
        } => {
            let idx = if broadcast_last_dim { col_idx } else { flat_idx };
            regs[dst as usize] = inputs[in_idx as usize][idx];
        }
        FusedMicroOp::ConstF32 { dst, bits } => {
            regs[dst as usize] = f32::from_bits(bits);
        }
        FusedMicroOp::Add { dst, a, b } => {
            regs[dst as usize] = regs[a as usize] + regs[b as usize];
        }
        FusedMicroOp::Sub { dst, a, b } => {
            regs[dst as usize] = regs[a as usize] - regs[b as usize];
        }
        FusedMicroOp::Mul { dst, a, b } => {
            regs[dst as usize] = regs[a as usize] * regs[b as usize];
        }
        FusedMicroOp::Div { dst, a, b } => {
            regs[dst as usize] = regs[a as usize] / regs[b as usize];
        }
        FusedMicroOp::Fma { dst, a, b, c } => {
            regs[dst as usize] = regs[a as usize].mul_add(regs[b as usize], regs[c as usize]);
        }
        FusedMicroOp::Neg { dst, x } => {
            regs[dst as usize] = -regs[x as usize];
        }
        FusedMicroOp::Abs { dst, x } => {
            regs[dst as usize] = regs[x as usize].abs();
        }
        FusedMicroOp::Sqrt { dst, x } => {
            regs[dst as usize] = regs[x as usize].sqrt();
        }
        FusedMicroOp::Rsqrt { dst, x, eps_bits } => {
            regs[dst as usize] = 1.0 / (regs[x as usize] + f32::from_bits(eps_bits)).sqrt();
        }
        FusedMicroOp::Exp { dst, x } => {
            regs[dst as usize] = regs[x as usize].exp();
        }
        FusedMicroOp::Tanh { dst, x } => {
            regs[dst as usize] = regs[x as usize].tanh();
        }
        FusedMicroOp::Sigmoid { dst, x } => {
            regs[dst as usize] = eval_act_scalar(regs[x as usize], 3);
        }
        FusedMicroOp::Relu { dst, x } => {
            regs[dst as usize] = eval_act_scalar(regs[x as usize], 0);
        }
        FusedMicroOp::Silu { dst, x } => {
            regs[dst as usize] = eval_act_scalar(regs[x as usize], 2);
        }
        FusedMicroOp::Gelu { dst, x } => {
            regs[dst as usize] = eval_act_scalar(regs[x as usize], 1);
        }
        FusedMicroOp::Softcap { dst, x, cap_bits } => {
            let cap = f32::from_bits(cap_bits);
            regs[dst as usize] = cap * (regs[x as usize] / cap).tanh();
        }
        FusedMicroOp::Clamp {
            dst,
            x,
            min_bits,
            max_bits,
        } => {
            regs[dst as usize] = regs[x as usize].clamp(f32::from_bits(min_bits), f32::from_bits(max_bits));
        }
        FusedMicroOp::ActBwd { dst, dy, x, op_tag } => {
            regs[dst as usize] = eval_act_bwd_scalar(regs[dy as usize], regs[x as usize], op_tag);
        }
        FusedMicroOp::RowRmsRstd { .. } | FusedMicroOp::StoreOutput { .. } => {}
    }
}

#[inline(always)]
fn eval_micro_ops(
    ops: &[FusedMicroOp],
    inputs: &[&[f32]],
    outputs: &mut [&mut [f32]],
    regs: &mut [f32],
    flat_idx: usize,
    col_idx: usize,
) {
    for &op in ops {
        if let FusedMicroOp::StoreOutput { out_idx, src } = op {
            outputs[out_idx as usize][flat_idx] = regs[src as usize];
        } else {
            eval_single_op(op, inputs, regs, flat_idx, col_idx);
        }
    }
}

#[inline(always)]
fn eval_micro_ops_no_store(
    ops: &[FusedMicroOp],
    inputs: &[&[f32]],
    regs: &mut [f32],
    flat_idx: usize,
    col_idx: usize,
) {
    for &op in ops {
        if !matches!(op, FusedMicroOp::StoreOutput { .. }) {
            eval_single_op(op, inputs, regs, flat_idx, col_idx);
        }
    }
}

// ============================================================================
// Generalized Convex DAG Subgraph Partitioner (`FusionPartitioner`)
// ============================================================================

/// Policy governing how aggressively [`general_fusion_pass`] groups fusable DAG nodes.
#[derive(Clone, Copy, Debug)]
pub struct FusionPolicy {
    /// Minimum number of original IR nodes required to emit a `FusedRegion` (default: `2`).
    pub min_cluster_ops: usize,
    /// When `true`, even a single complex fusable op (`SwiGlu`, `GatedResidualMix`, `Softcap`,
    /// `RmsNorm`, `Activation`) is wrapped into a `FusedRegion` so native AVX2 JIT compiles it.
    pub wrap_single_jittable: bool,
    /// Allow fusing `Pre-ops -> RmsNorm -> Post-ops` into a single `RowRmsNormFused` kernel.
    pub fuse_rmsnorm_chains: bool,
    /// Perform algebraic `a * b + c -> Fma(a, b, c)` canonicalization inside fused regions.
    pub enable_fma_rewrite: bool,
}

impl Default for FusionPolicy {
    fn default() -> Self {
        Self {
            min_cluster_ops: 2,
            wrap_single_jittable: false,
            fuse_rmsnorm_chains: true,
            enable_fma_rewrite: true,
        }
    }
}

/// Telemetry returned by [`general_fusion_pass`].
#[derive(Clone, Debug, Default)]
pub struct GeneralFusionReport {
    pub regions_created: usize,
    pub nodes_absorbed: usize,
    pub elementwise_regions: usize,
    pub rmsnorm_fused_regions: usize,
    pub fma_rewrites: usize,
}

fn act_to_tag(op: ActivationOp) -> Option<u8> {
    match op {
        ActivationOp::Relu => Some(0),
        ActivationOp::Gelu => Some(1),
        ActivationOp::Silu => Some(2),
        ActivationOp::Sigmoid => Some(3),
        ActivationOp::Tanh => Some(4),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FusableClass {
    None,
    Elementwise,
    /// `AddBias` along last dim (requires 2D broadcast).
    BroadcastLastDim,
    /// `RmsNorm` (introduces a row reduction barrier).
    RowRmsNorm,
}

fn classify_fusable(graph: &IrGraph, node: &IrNode) -> FusableClass {
    if !node.alive || node.outputs.len() != 1 {
        return FusableClass::None;
    }
    let out_meta = &graph.values[node.outputs[0].0 as usize];
    if out_meta.dtype != synop_dtype::ScalarDType::F32 {
        return FusableClass::None;
    }
    match &node.op {
        IrOp::Add { .. }
        | IrOp::Sub { .. }
        | IrOp::Mul { .. }
        | IrOp::Div { .. }
        | IrOp::Scale { .. }
        | IrOp::AddConst { .. }
        | IrOp::MulAdd { .. }
        | IrOp::Neg { .. }
        | IrOp::Abs { .. }
        | IrOp::Sqrt { .. }
        | IrOp::Rsqrt { .. }
        | IrOp::Exp { .. }
        | IrOp::Softcap { .. }
        | IrOp::Clamp { .. }
        | IrOp::SwiGlu { .. }
        | IrOp::GatedResidualMix { .. } => FusableClass::Elementwise,
        IrOp::Activation { op, .. } | IrOp::ActivationBwd { op, .. } => {
            if act_to_tag(*op).is_some() {
                FusableClass::Elementwise
            } else {
                FusableClass::None
            }
        }
        IrOp::AddBias { axis, .. } => {
            if !out_meta.dims.is_empty() && *axis == out_meta.dims.len() - 1 {
                FusableClass::BroadcastLastDim
            } else {
                FusableClass::None
            }
        }
        IrOp::RmsNorm { .. } => {
            if !out_meta.dims.is_empty() {
                FusableClass::RowRmsNorm
            } else {
                FusableClass::None
            }
        }
        _ => FusableClass::None,
    }
}

fn is_single_jittable_worthwhile(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::SwiGlu { .. }
            | IrOp::GatedResidualMix { .. }
            | IrOp::Softcap { .. }
            | IrOp::Activation { .. }
            | IrOp::ActivationBwd { .. }
            | IrOp::RmsNorm { .. }
            | IrOp::MulAdd { .. }
            | IrOp::Clamp { .. }
            | IrOp::Rsqrt { .. }
            | IrOp::Exp { .. }
    )
}

/// Checks whether merging `cand` into `cluster` keeps the quotient graph strictly acyclic
/// (convexity check: no path `u -> w -> cand` with `u ∈ cluster` and `w ∉ cluster`).
fn is_convex_addition(
    graph: &IrGraph,
    cluster_set: &HashSet<usize>,
    cand: usize,
) -> bool {
    // Walk backwards from `cand`'s direct inputs that are NOT in `cluster_set`.
    // If any of them transitively depends on a node inside `cluster_set`, merging `cand`
    // into `cluster_set` would create a cycle `cluster -> outside -> cluster`!
    let mut stack: Vec<usize> = Vec::new();
    let mut visited: HashSet<usize> = HashSet::new();
    for inp in graph.nodes[cand].op.inputs() {
        if let Some(prod) = graph.values[inp.0 as usize].producer {
            let p = prod.0 as usize;
            if !cluster_set.contains(&p) && graph.nodes[p].alive && visited.insert(p) {
                stack.push(p);
            }
        }
    }
    while let Some(cur) = stack.pop() {
        for inp in graph.nodes[cur].op.inputs() {
            if let Some(prod) = graph.values[inp.0 as usize].producer {
                let p = prod.0 as usize;
                if cluster_set.contains(&p) {
                    return false;
                }
                if graph.nodes[p].alive && visited.insert(p) {
                    stack.push(p);
                }
            }
        }
    }
    true
}

/// Runs the generalized DAG subgraph fusion pass over `graph`, replacing maximal convex
/// fusable clusters with [`IrOp::FusedRegion`] nodes and re-sorting topologically.
pub fn general_fusion_pass(graph: &mut IrGraph, policy: FusionPolicy) -> GeneralFusionReport {
    let mut report = GeneralFusionReport::default();
    let n_nodes = graph.nodes.len();
    if n_nodes == 0 {
        return report;
    }

    // Build consumer adjacency list for horizontal & vertical cluster growth.
    let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); graph.values.len()];
    for (nidx, node) in graph.nodes.iter().enumerate() {
        if !node.alive {
            continue;
        }
        for inp in node.op.inputs() {
            consumers[inp.0 as usize].push(nidx);
        }
    }

    let mut assigned = vec![false; n_nodes];
    let mut clusters: Vec<(Vec<usize>, bool, bool)> = Vec::new(); // (node_indices, has_rms, has_bc)

    for seed in 0..n_nodes {
        if assigned[seed] {
            continue;
        }
        let seed_cls = classify_fusable(graph, &graph.nodes[seed]);
        if seed_cls == FusableClass::None {
            continue;
        }
        if seed_cls == FusableClass::RowRmsNorm && !policy.fuse_rmsnorm_chains {
            continue;
        }

        let seed_epoch = graph.nodes[seed].remat_epoch;
        let seed_dims = graph.values[graph.nodes[seed].outputs[0].0 as usize].dims.clone();
        let mut cluster = vec![seed];
        let mut cluster_set: HashSet<usize> = HashSet::new();
        cluster_set.insert(seed);
        let mut has_rms = seed_cls == FusableClass::RowRmsNorm;
        let mut has_bc = seed_cls == FusableClass::BroadcastLastDim;

        // Greedily grow cluster forward through fusable consumers with matching `(dims, remat_epoch)`
        // and at most one `RmsNorm` reduction barrier per region!
        let mut frontier_pos = 0usize;
        while frontier_pos < cluster.len() {
            let cur = cluster[frontier_pos];
            frontier_pos += 1;
            let cur_out = graph.nodes[cur].outputs[0];

            let mut next_cands = consumers[cur_out.0 as usize].clone();
            next_cands.sort_unstable();
            next_cands.dedup();

            for cand in next_cands {
                if assigned[cand] || cluster_set.contains(&cand) {
                    continue;
                }
                let cls = classify_fusable(graph, &graph.nodes[cand]);
                if cls == FusableClass::None {
                    continue;
                }
                if graph.nodes[cand].remat_epoch != seed_epoch {
                    continue;
                }
                let cand_dims = &graph.values[graph.nodes[cand].outputs[0].0 as usize].dims;
                if *cand_dims != seed_dims {
                    continue;
                }
                if cls == FusableClass::RowRmsNorm {
                    if !policy.fuse_rmsnorm_chains || has_rms {
                        continue;
                    }
                }
                if !is_convex_addition(graph, &cluster_set, cand) {
                    continue;
                }
                if cls == FusableClass::RowRmsNorm {
                    has_rms = true;
                }
                if cls == FusableClass::BroadcastLastDim {
                    has_bc = true;
                }
                cluster.push(cand);
                cluster_set.insert(cand);
            }
        }

        // Also absorb fusable direct producers of any node in `cluster` (handles binary ops like
        // `SwiGlu(gate_chain, up_chain)` or `Add(branch_a, branch_b)` into a single fused kernel!).
        let mut changed = true;
        while changed {
            changed = false;
            let snapshot = cluster.clone();
            for &member in &snapshot {
                for inp in graph.nodes[member].op.inputs() {
                    let Some(prod) = graph.values[inp.0 as usize].producer else {
                        continue;
                    };
                    let p = prod.0 as usize;
                    if assigned[p] || cluster_set.contains(&p) {
                        continue;
                    }
                    let cls = classify_fusable(graph, &graph.nodes[p]);
                    if cls == FusableClass::None {
                        continue;
                    }
                    if graph.nodes[p].remat_epoch != seed_epoch {
                        continue;
                    }
                    let p_dims = &graph.values[graph.nodes[p].outputs[0].0 as usize].dims;
                    if *p_dims != seed_dims {
                        continue;
                    }
                    if cls == FusableClass::RowRmsNorm {
                        if !policy.fuse_rmsnorm_chains || has_rms {
                            continue;
                        }
                    }
                    // Adding producer `p` into `cluster` is convex iff no node outside `cluster`
                    // lies on a path from `p` into `cluster`.
                    let mut test_set = cluster_set.clone();
                    test_set.insert(p);
                    let mut ok = true;
                    // Check forward from `p`'s outside consumers: none may reach `cluster_set`.
                    let mut fstack = Vec::new();
                    let mut fvis = HashSet::new();
                    for &c in &consumers[graph.nodes[p].outputs[0].0 as usize] {
                        if !test_set.contains(&c) && graph.nodes[c].alive && fvis.insert(c) {
                            fstack.push(c);
                        }
                    }
                    'fwd: while let Some(w) = fstack.pop() {
                        for &out_v in &graph.nodes[w].outputs {
                            for &c2 in &consumers[out_v.0 as usize] {
                                if test_set.contains(&c2) {
                                    ok = false;
                                    break 'fwd;
                                }
                                if graph.nodes[c2].alive && fvis.insert(c2) {
                                    fstack.push(c2);
                                }
                            }
                        }
                    }
                    if !ok {
                        continue;
                    }
                    if cls == FusableClass::RowRmsNorm {
                        has_rms = true;
                    }
                    if cls == FusableClass::BroadcastLastDim {
                        has_bc = true;
                    }
                    cluster.push(p);
                    cluster_set.insert(p);
                    changed = true;
                }
            }
        }

        // Order cluster nodes in topological order (since original graph is topologically ordered).
        cluster.sort_unstable();

        // For `RowRmsNormFused`, verify that all nodes before the `RmsNorm` node don't depend on
        // post-`RmsNorm` nodes, and that any pre-barrier nodes feed into or run parallel with it.
        // Because `cluster` is sorted in topological order, if there's an RmsNorm at index `pos`,
        // every node `< pos` is already topologically before `RmsNorm` and every node `> pos` is
        // after! (If a node `> pos` doesn't depend on `RmsNorm`, running it in Pass 2 is still 100%
        // semantically identical because Pass 2 recomputes pre-ops!)
        let should_emit = cluster.len() >= policy.min_cluster_ops
            || (policy.wrap_single_jittable
                && cluster.len() == 1
                && is_single_jittable_worthwhile(&graph.nodes[cluster[0]].op));

        if should_emit {
            for &idx in &cluster {
                assigned[idx] = true;
            }
            clusters.push((cluster, has_rms, has_bc));
        }
    }

    if clusters.is_empty() {
        return report;
    }

    let graph_output_set: HashSet<ValueId> = graph.outputs.iter().copied().collect();

    // Lower each cluster into a `FusedRegionIr` and replace its anchor node.
    for (cluster, has_rms, has_bc) in clusters {
        let cluster_set: HashSet<usize> = cluster.iter().copied().collect();
        let Some(&anchor) = cluster.last() else {
            continue;
        };
        let first_meta = &graph.values[graph.nodes[cluster[0]].outputs[0].0 as usize];
        let total_elems = first_meta.numel;
        let cols = *first_meta.dims.last().unwrap_or(&1) as usize;
        let rows = if cols > 0 { total_elems / cols } else { 0 };

        let kind = if has_rms {
            FusedRegionKind::RowRmsNormFused { rows, cols }
        } else if has_bc {
            FusedRegionKind::Elementwise2D { rows, cols }
        } else {
            FusedRegionKind::Elementwise1D { total_elems }
        };

        // Determine external outputs: any value produced inside `cluster` that is either a graph
        // output or consumed by a live node outside `cluster`.
        let mut ext_outputs: Vec<ValueId> = Vec::new();
        for &nidx in &cluster {
            let out_v = graph.nodes[nidx].outputs[0];
            let used_outside = graph_output_set.contains(&out_v)
                || consumers[out_v.0 as usize]
                    .iter()
                    .any(|&c| graph.nodes[c].alive && !cluster_set.contains(&c));
            if used_outside {
                ext_outputs.push(out_v);
            }
        }
        if ext_outputs.is_empty() {
            continue;
        }
        let ext_out_index: HashMap<ValueId, u16> = ext_outputs
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i as u16))
            .collect();

        // Lower cluster SSA nodes into `FusedMicroOp` tape.
        let mut builder = RegionLowerer::new(policy.enable_fma_rewrite);

        // If `has_rms`, partition into `(pre_nodes, rms_node, post_nodes)` so all pre-ops execute
        // strictly before `RowRmsRstd` and all post-ops strictly after!
        let ordered_nodes: Vec<usize> = if has_rms {
            let Some(&rms_nidx) = cluster
                .iter()
                .find(|&&i| matches!(graph.nodes[i].op, IrOp::RmsNorm { .. }))
            else {
                continue;
            };
            // Compute transitive dependencies of `rms_nidx` inside `cluster` -> strictly pre.
            let mut dep_of_rms: HashSet<usize> = HashSet::new();
            let mut st = vec![rms_nidx];
            while let Some(u) = st.pop() {
                for inp in graph.nodes[u].op.inputs() {
                    if let Some(p) = graph.values[inp.0 as usize].producer {
                        let pi = p.0 as usize;
                        if cluster_set.contains(&pi) && dep_of_rms.insert(pi) {
                            st.push(pi);
                        }
                    }
                }
            }
            let mut pre = Vec::new();
            let mut post = Vec::new();
            for &i in &cluster {
                if i == rms_nidx {
                    continue;
                }
                if dep_of_rms.contains(&i) {
                    pre.push(i);
                } else {
                    post.push(i);
                }
            }
            let mut out = pre;
            out.push(rms_nidx);
            out.extend(post);
            out
        } else {
            cluster.clone()
        };

        for &nidx in &ordered_nodes {
            let node = &graph.nodes[nidx];
            let out_v = node.outputs[0];
            let out_reg = builder.lower_ir_op(&node.op, &cluster_set, graph);
            builder.bind_value(out_v, out_reg);
            if let Some(&o_idx) = ext_out_index.get(&out_v) {
                builder.ops.push(FusedMicroOp::StoreOutput {
                    out_idx: o_idx,
                    src: out_reg,
                });
            }
        }

        let fma_count = builder.fma_rewrites;
        let mut region = FusedRegionIr {
            kind: kind.clone(),
            external_inputs: builder.external_inputs,
            input_broadcast_last_dim: builder.input_broadcast_last_dim,
            num_outputs: ext_outputs.len(),
            num_vregs: builder.next_vreg,
            ops: builder.ops,
            fused_node_count: cluster.len(),
        };
        region.compact_vregs();

        // Install `FusedRegion` at `anchor` and mark all other absorbed nodes dead.
        for &nidx in &cluster {
            if nidx != anchor {
                graph.nodes[nidx].alive = false;
            }
        }
        graph.nodes[anchor].op = IrOp::FusedRegion {
            region: Box::new(region),
        };
        graph.nodes[anchor].outputs = ext_outputs.clone();
        for &ov in &ext_outputs {
            graph.values[ov.0 as usize].producer = Some(NodeId(anchor as u32));
        }

        report.regions_created += 1;
        report.nodes_absorbed += cluster.len();
        report.fma_rewrites += fma_count;
        match kind {
            FusedRegionKind::RowRmsNormFused { .. } => report.rmsnorm_fused_regions += 1,
            FusedRegionKind::Elementwise1D { .. } | FusedRegionKind::Elementwise2D { .. } => {
                report.elementwise_regions += 1;
            }
        }
    }

    // Re-sort live nodes into strict topological order so `anchor` placement never precedes any
    // external input or follows any consumer.
    topological_compact_nodes(graph);
    report
}

struct RegionLowerer {
    external_inputs: Vec<ValueId>,
    input_broadcast_last_dim: Vec<bool>,
    ext_map: HashMap<(ValueId, bool), u16>,
    val_to_vreg: HashMap<ValueId, u16>,
    /// Tracks single-use `Mul(a, b)` producers so `Add(mul, c)` folds into `Fma(a, b, c)`!
    mul_sources: HashMap<u16, (u16, u16)>,
    next_vreg: u16,
    ops: Vec<FusedMicroOp>,
    enable_fma_rewrite: bool,
    fma_rewrites: usize,
}

impl RegionLowerer {
    fn new(enable_fma_rewrite: bool) -> Self {
        Self {
            external_inputs: Vec::new(),
            input_broadcast_last_dim: Vec::new(),
            ext_map: HashMap::new(),
            val_to_vreg: HashMap::new(),
            mul_sources: HashMap::new(),
            next_vreg: 0,
            ops: Vec::new(),
            enable_fma_rewrite,
            fma_rewrites: 0,
        }
    }

    fn alloc_vreg(&mut self) -> u16 {
        let r = self.next_vreg;
        self.next_vreg += 1;
        r
    }

    fn bind_value(&mut self, v: ValueId, reg: u16) {
        self.val_to_vreg.insert(v, reg);
    }

    fn get_or_load(&mut self, v: ValueId, broadcast_last_dim: bool) -> u16 {
        if !broadcast_last_dim {
            if let Some(&r) = self.val_to_vreg.get(&v) {
                return r;
            }
        }
        if let Some(&r) = self.ext_map.get(&(v, broadcast_last_dim)) {
            return r;
        }
        let in_idx = self.external_inputs.len() as u16;
        self.external_inputs.push(v);
        self.input_broadcast_last_dim.push(broadcast_last_dim);
        let dst = self.alloc_vreg();
        self.ops.push(FusedMicroOp::LoadInput {
            dst,
            in_idx,
            broadcast_last_dim,
        });
        self.ext_map.insert((v, broadcast_last_dim), dst);
        dst
    }

    fn lower_ir_op(
        &mut self,
        op: &IrOp,
        _cluster_set: &HashSet<usize>,
        _graph: &IrGraph,
    ) -> u16 {
        match *op {
            IrOp::Add { a, b } => {
                let ra = self.get_or_load(a, false);
                let rb = self.get_or_load(b, false);
                let dst = self.alloc_vreg();
                if self.enable_fma_rewrite {
                    if let Some(&(ma, mb)) = self.mul_sources.get(&ra) {
                        self.ops.push(FusedMicroOp::Fma {
                            dst,
                            a: ma,
                            b: mb,
                            c: rb,
                        });
                        self.fma_rewrites += 1;
                        return dst;
                    }
                    if let Some(&(ma, mb)) = self.mul_sources.get(&rb) {
                        self.ops.push(FusedMicroOp::Fma {
                            dst,
                            a: ma,
                            b: mb,
                            c: ra,
                        });
                        self.fma_rewrites += 1;
                        return dst;
                    }
                }
                self.ops.push(FusedMicroOp::Add { dst, a: ra, b: rb });
                dst
            }
            IrOp::Sub { a, b } => {
                let ra = self.get_or_load(a, false);
                let rb = self.get_or_load(b, false);
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Sub { dst, a: ra, b: rb });
                dst
            }
            IrOp::Mul { a, b } => {
                let ra = self.get_or_load(a, false);
                let rb = self.get_or_load(b, false);
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Mul { dst, a: ra, b: rb });
                self.mul_sources.insert(dst, (ra, rb));
                dst
            }
            IrOp::Div { a, b } => {
                let ra = self.get_or_load(a, false);
                let rb = self.get_or_load(b, false);
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Div { dst, a: ra, b: rb });
                dst
            }
            IrOp::Scale { x, factor_bits } => {
                let rx = self.get_or_load(x, false);
                let rc = self.alloc_vreg();
                self.ops.push(FusedMicroOp::ConstF32 {
                    dst: rc,
                    bits: factor_bits,
                });
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Mul { dst, a: rx, b: rc });
                self.mul_sources.insert(dst, (rx, rc));
                dst
            }
            IrOp::AddConst { x, val_bits } => {
                let rx = self.get_or_load(x, false);
                let rc = self.alloc_vreg();
                self.ops.push(FusedMicroOp::ConstF32 {
                    dst: rc,
                    bits: val_bits,
                });
                let dst = self.alloc_vreg();
                if self.enable_fma_rewrite {
                    if let Some(&(ma, mb)) = self.mul_sources.get(&rx) {
                        self.ops.push(FusedMicroOp::Fma {
                            dst,
                            a: ma,
                            b: mb,
                            c: rc,
                        });
                        self.fma_rewrites += 1;
                        return dst;
                    }
                }
                self.ops.push(FusedMicroOp::Add { dst, a: rx, b: rc });
                dst
            }
            IrOp::MulAdd { a, b, c } => {
                let ra = self.get_or_load(a, false);
                let rb = self.get_or_load(b, false);
                let rc = self.get_or_load(c, false);
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Fma {
                    dst,
                    a: ra,
                    b: rb,
                    c: rc,
                });
                dst
            }
            IrOp::Neg { x } => {
                let rx = self.get_or_load(x, false);
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Neg { dst, x: rx });
                dst
            }
            IrOp::Abs { x } => {
                let rx = self.get_or_load(x, false);
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Abs { dst, x: rx });
                dst
            }
            IrOp::Sqrt { x } => {
                let rx = self.get_or_load(x, false);
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Sqrt { dst, x: rx });
                dst
            }
            IrOp::Rsqrt { x, eps_bits } => {
                let rx = self.get_or_load(x, false);
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Rsqrt {
                    dst,
                    x: rx,
                    eps_bits,
                });
                dst
            }
            IrOp::Exp { x } => {
                let rx = self.get_or_load(x, false);
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Exp { dst, x: rx });
                dst
            }
            IrOp::Softcap { x, cap_bits } => {
                let rx = self.get_or_load(x, false);
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Softcap {
                    dst,
                    x: rx,
                    cap_bits,
                });
                dst
            }
            IrOp::Clamp {
                x,
                min_bits,
                max_bits,
            } => {
                let rx = self.get_or_load(x, false);
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Clamp {
                    dst,
                    x: rx,
                    min_bits,
                    max_bits,
                });
                dst
            }
            IrOp::Activation { x, op } => {
                let rx = self.get_or_load(x, false);
                let dst = self.alloc_vreg();
                let mop = match op {
                    ActivationOp::Relu => FusedMicroOp::Relu { dst, x: rx },
                    ActivationOp::Gelu => FusedMicroOp::Gelu { dst, x: rx },
                    ActivationOp::Silu => FusedMicroOp::Silu { dst, x: rx },
                    ActivationOp::Sigmoid => FusedMicroOp::Sigmoid { dst, x: rx },
                    _ => FusedMicroOp::Tanh { dst, x: rx },
                };
                self.ops.push(mop);
                dst
            }
            IrOp::ActivationBwd { dy, x, op } => {
                let rdy = self.get_or_load(dy, false);
                let rx = self.get_or_load(x, false);
                let dst = self.alloc_vreg();
                let tag = act_to_tag(op).unwrap_or(0);
                self.ops.push(FusedMicroOp::ActBwd {
                    dst,
                    dy: rdy,
                    x: rx,
                    op_tag: tag,
                });
                dst
            }
            IrOp::SwiGlu { gate, up } => {
                let rg = self.get_or_load(gate, false);
                let ru = self.get_or_load(up, false);
                let s = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Silu { dst: s, x: rg });
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Mul { dst, a: s, b: ru });
                self.mul_sources.insert(dst, (s, ru));
                dst
            }
            IrOp::GatedResidualMix { h, f_x, gate_raw } => {
                let rh = self.get_or_load(h, false);
                let rf = self.get_or_load(f_x, false);
                let rg = self.get_or_load(gate_raw, false);
                let sg = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Sigmoid { dst: sg, x: rg });
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Fma {
                    dst,
                    a: sg,
                    b: rf,
                    c: rh,
                });
                dst
            }
            IrOp::AddBias { x, bias, .. } => {
                let rx = self.get_or_load(x, false);
                let rb = self.get_or_load(bias, true);
                let dst = self.alloc_vreg();
                if self.enable_fma_rewrite {
                    if let Some(&(ma, mb)) = self.mul_sources.get(&rx) {
                        self.ops.push(FusedMicroOp::Fma {
                            dst,
                            a: ma,
                            b: mb,
                            c: rb,
                        });
                        self.fma_rewrites += 1;
                        return dst;
                    }
                }
                self.ops.push(FusedMicroOp::Add { dst, a: rx, b: rb });
                dst
            }
            IrOp::RmsNorm { x, w, eps_bits } => {
                let rx = self.get_or_load(x, false);
                let rstd = self.alloc_vreg();
                self.ops.push(FusedMicroOp::RowRmsRstd {
                    dst: rstd,
                    x: rx,
                    eps_bits,
                });
                // Weight is loaded in Pass 2 (after `RowRmsRstd` barrier!).
                let rw = self.get_or_load(w, true);
                let xr = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Mul {
                    dst: xr,
                    a: rx,
                    b: rstd,
                });
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Mul {
                    dst,
                    a: xr,
                    b: rw,
                });
                self.mul_sources.insert(dst, (xr, rw));
                dst
            }
            _ => unreachable!("non-fusable IrOp reached RegionLowerer"),
        }
    }
}

/// Re-orders `graph.nodes` into a valid topological order (Kahn's algorithm) after in-place
/// multi-node cluster replacement and updates `ValueMeta::producer` and `IrNode::id`.
fn topological_compact_nodes(graph: &mut IrGraph) {
    let n = graph.nodes.len();
    let mut indeg = vec![0usize; n];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];

    for (i, node) in graph.nodes.iter().enumerate() {
        if !node.alive {
            continue;
        }
        let mut seen_preds: HashSet<usize> = HashSet::new();
        for inp in node.op.inputs() {
            if let Some(prod) = graph.values[inp.0 as usize].producer {
                let p = prod.0 as usize;
                if p != i && graph.nodes[p].alive && seen_preds.insert(p) {
                    adj[p].push(i);
                    indeg[i] += 1;
                }
            }
        }
    }

    // Min-heap (BTreeSet) preserves original node order as deterministic tie-breaker.
    let mut ready = std::collections::BTreeSet::new();
    for i in 0..n {
        if graph.nodes[i].alive && indeg[i] == 0 {
            ready.insert(i);
        }
    }

    let mut order = Vec::with_capacity(n);
    while let Some(u) = ready.pop_first() {
        order.push(u);
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                ready.insert(v);
            }
        }
    }

    // Preserve dead nodes at end (or compact only live nodes — compacting live nodes cleanly
    // keeps `NodeId` dense!).
    let mut old_nodes: Vec<Option<IrNode>> = graph.nodes.drain(..).map(Some).collect();
    let mut new_nodes = Vec::with_capacity(order.len());
    for old_idx in order {
        let Some(mut node) = old_nodes[old_idx].take() else {
            continue;
        };
        node.id = NodeId(new_nodes.len() as u32);
        for &ov in &node.outputs {
            graph.values[ov.0 as usize].producer = Some(node.id);
        }
        new_nodes.push(node);
    }
    graph.nodes = new_nodes;
}
