use synop_compute::{ComputeError, ComputeResult, DenseTensor};

use super::{FusedMicroOp, FusedRegionIr, FusedRegionKind};

impl FusedRegionIr {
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
            const K: f32 = 0.797_884_6;
            let t = (K * (v + 0.044_715 * v * v * v)).tanh();
            0.5 * v * (1.0 + t)
        }
        2 => v * stable_sigmoid_f32(v),
        3 => stable_sigmoid_f32(v),
        _ => v.tanh(),
    }
}

#[inline(always)]
pub(crate) fn stable_sigmoid_f32(v: f32) -> f32 {
    if v >= 0.0 {
        1.0 / (1.0 + (-v).exp())
    } else {
        let e = v.exp();
        e / (1.0 + e)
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
            const K: f32 = 0.797_884_6;
            let x2 = v * v;
            let inner = K * (v + 0.044_715 * v * x2);
            let t = inner.tanh();
            let sech2 = 1.0 - t * t;
            let d_inner = K * (1.0 + 3.0 * 0.044_715 * x2);
            0.5 * (1.0 + t) + 0.5 * v * sech2 * d_inner
        }
        2 => {
            let s = stable_sigmoid_f32(v);
            s + v * s * (1.0 - s)
        }
        3 => {
            let s = stable_sigmoid_f32(v);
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
