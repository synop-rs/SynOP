//! Multi-Core Safe (`#[forbid(unsafe_code)]`) CPU Kernels for Composable PVT/EVT GEMM
//! and SubCubic-LLM (`arXiv:2612.40290`) Strassen-Winograd Recursion.

use synop_dtype::{f32_to_e4m3fn_rne_fast, F8E4M3FN, Fp8Codec, ScalarDType};
use synop_hal::CpuDevice;

use crate::cute::CuteLayout;
use crate::evt::{
    gelu_f32, quant_dequant_fp4_e2m1_f32, quant_dequant_fp8_e4m3_f32, round_bf16_f32, silu_f32,
    EpilogueNode, EvtPlan, PrologueVisitor,
};
use crate::subcubic::SubCubicPrecisionMode;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

/// Applies a [`PrologueVisitor`] to input matrix `A: [M, K]` and returns `(data_f32, eff_m, eff_k)`.
pub fn cpu_apply_prologue_a(
    ctx: &ComputeContext,
    a: &DenseTensor,
    prologue: &PrologueVisitor,
) -> ComputeResult<(Vec<f32>, usize, usize)> {
    let m = a.dims()[0];
    let k = a.dims()[1];
    let (eff_m, eff_k) = prologue.validate_and_output_shape(m, k)?;

    match prologue {
        PrologueVisitor::Identity => Ok((a.to_f32_vec(ctx)?, eff_m, eff_k)),
        PrologueVisitor::RowColPermute { row_perm, col_perm } => {
            let src = a.to_f32_vec(ctx)?;
            let mut dst = vec![0.0f32; m * k];
            for i in 0..m {
                let src_r = if row_perm.is_empty() { i } else { row_perm[i] };
                let src_row = &src[src_r * k..(src_r + 1) * k];
                let dst_row = &mut dst[i * k..(i + 1) * k];
                if col_perm.is_empty() {
                    dst_row.copy_from_slice(src_row);
                } else {
                    for (j, &src_c) in col_perm.iter().enumerate() {
                        dst_row[j] = src_row[src_c];
                    }
                }
            }
            Ok((dst, eff_m, eff_k))
        }
        PrologueVisitor::ScaleAndBias { scale, bias } => {
            let src = a.to_f32_vec(ctx)?;
            let mut dst = vec![0.0f32; m * k];
            for i in 0..m {
                let srow = &src[i * k..(i + 1) * k];
                let drow = &mut dst[i * k..(i + 1) * k];
                match bias {
                    Some(b) if b.len() == k => {
                        for j in 0..k {
                            drow[j] = srow[j] * *scale + b[j];
                        }
                    }
                    Some(b) => {
                        let bv = b[0];
                        for j in 0..k {
                            drow[j] = srow[j] * *scale + bv;
                        }
                    }
                    None => {
                        for j in 0..k {
                            drow[j] = srow[j] * *scale;
                        }
                    }
                }
            }
            Ok((dst, eff_m, eff_k))
        }
        PrologueVisitor::DequantFp8E4m3ToBf16 { scale } => {
            let mut dst = vec![0.0f32; m * k];
            if matches!(a.dtype(), ScalarDType::F8E4M3FN | ScalarDType::U8) {
                let raw = a.to_raw_bytes(ctx)?;
                for (o, &byte) in dst.iter_mut().zip(raw.iter()) {
                    *o = round_bf16_f32(F8E4M3FN::from_bits(byte).decode_f32() * *scale);
                }
            } else {
                let src = a.to_f32_vec(ctx)?;
                for (o, &v) in dst.iter_mut().zip(src.iter()) {
                    let q = f32_to_e4m3fn_rne_fast(v);
                    *o = round_bf16_f32(F8E4M3FN::from_bits(q).decode_f32() * *scale);
                }
            }
            Ok((dst, eff_m, eff_k))
        }
        PrologueVisitor::SubCubicInputSumPrep { linear_weights } => {
            let src = a.to_f32_vec(ctx)?;
            let quads = CuteLayout::quadrant_views_2x2(m, k)?;
            let w0 = linear_weights[0] as f32;
            let w1 = linear_weights[1] as f32;
            let w2 = linear_weights[2] as f32;
            let w3 = linear_weights[3] as f32;

            let mut dst = vec![0.0f32; eff_m * eff_k];
            for r in 0..eff_m {
                for c in 0..eff_k {
                    let v00 = quads[0].parent_offset(r, c).map_or(0.0, |o| src[o]);
                    let v01 = quads[1].parent_offset(r, c).map_or(0.0, |o| src[o]);
                    let v10 = quads[2].parent_offset(r, c).map_or(0.0, |o| src[o]);
                    let v11 = quads[3].parent_offset(r, c).map_or(0.0, |o| src[o]);
                    dst[r * eff_k + c] = w0 * v00 + w1 * v01 + w2 * v10 + w3 * v11;
                }
            }
            Ok((dst, eff_m, eff_k))
        }
    }
}

#[inline]
fn eval_evt_pre_swiglu(
    node: &EpilogueNode,
    row: usize,
    col: usize,
    raw_n: usize,
    accum: f32,
    aux_vecs: &[Vec<f32>],
) -> f32 {
    match node {
        EpilogueNode::AccumLoad => accum,
        EpilogueNode::AuxLoad { slot } => aux_vecs[*slot][row * raw_n + col],
        EpilogueNode::RowBiasBroadcast { slot } => aux_vecs[*slot][col],
        EpilogueNode::ScalarConst(v) => *v,
        EpilogueNode::Add(l, r) => {
            eval_evt_pre_swiglu(l, row, col, raw_n, accum, aux_vecs)
                + eval_evt_pre_swiglu(r, row, col, raw_n, accum, aux_vecs)
        }
        EpilogueNode::Sub(l, r) => {
            eval_evt_pre_swiglu(l, row, col, raw_n, accum, aux_vecs)
                - eval_evt_pre_swiglu(r, row, col, raw_n, accum, aux_vecs)
        }
        EpilogueNode::Mul(l, r) => {
            eval_evt_pre_swiglu(l, row, col, raw_n, accum, aux_vecs)
                * eval_evt_pre_swiglu(r, row, col, raw_n, accum, aux_vecs)
        }
        EpilogueNode::LinearComb {
            alpha,
            beta,
            left,
            right,
        } => {
            let lv = eval_evt_pre_swiglu(left, row, col, raw_n, accum, aux_vecs);
            let rv = eval_evt_pre_swiglu(right, row, col, raw_n, accum, aux_vecs);
            (*alpha).mul_add(lv, *beta * rv)
        }
        EpilogueNode::Relu(inner) => {
            eval_evt_pre_swiglu(inner, row, col, raw_n, accum, aux_vecs).max(0.0)
        }
        EpilogueNode::Gelu(inner) => {
            gelu_f32(eval_evt_pre_swiglu(inner, row, col, raw_n, accum, aux_vecs))
        }
        EpilogueNode::Silu(inner) => {
            silu_f32(eval_evt_pre_swiglu(inner, row, col, raw_n, accum, aux_vecs))
        }
        EpilogueNode::SwiGluInterleaved(_) => 0.0,
        EpilogueNode::QuantizeFp8E4m3 { inv_scale, inner } => {
            let v = eval_evt_pre_swiglu(inner, row, col, raw_n, accum, aux_vecs);
            quant_dequant_fp8_e4m3_f32(v, *inv_scale)
        }
        EpilogueNode::RoundBf16(inner) => {
            round_bf16_f32(eval_evt_pre_swiglu(inner, row, col, raw_n, accum, aux_vecs))
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_evt_post_swiglu(
    node: &EpilogueNode,
    row: usize,
    out_col: usize,
    raw_n: usize,
    out_n: usize,
    accum_up: f32,
    accum_gate: f32,
    aux_vecs: &[Vec<f32>],
) -> f32 {
    match node {
        EpilogueNode::AccumLoad => accum_up,
        EpilogueNode::AuxLoad { slot } => aux_vecs[*slot][row * out_n + out_col],
        EpilogueNode::RowBiasBroadcast { slot } => aux_vecs[*slot][out_col],
        EpilogueNode::ScalarConst(v) => *v,
        EpilogueNode::Add(l, r) => {
            eval_evt_post_swiglu(l, row, out_col, raw_n, out_n, accum_up, accum_gate, aux_vecs)
                + eval_evt_post_swiglu(r, row, out_col, raw_n, out_n, accum_up, accum_gate, aux_vecs)
        }
        EpilogueNode::Sub(l, r) => {
            eval_evt_post_swiglu(l, row, out_col, raw_n, out_n, accum_up, accum_gate, aux_vecs)
                - eval_evt_post_swiglu(r, row, out_col, raw_n, out_n, accum_up, accum_gate, aux_vecs)
        }
        EpilogueNode::Mul(l, r) => {
            eval_evt_post_swiglu(l, row, out_col, raw_n, out_n, accum_up, accum_gate, aux_vecs)
                * eval_evt_post_swiglu(r, row, out_col, raw_n, out_n, accum_up, accum_gate, aux_vecs)
        }
        EpilogueNode::LinearComb {
            alpha,
            beta,
            left,
            right,
        } => {
            let lv = eval_evt_post_swiglu(
                left, row, out_col, raw_n, out_n, accum_up, accum_gate, aux_vecs,
            );
            let rv = eval_evt_post_swiglu(
                right, row, out_col, raw_n, out_n, accum_up, accum_gate, aux_vecs,
            );
            (*alpha).mul_add(lv, *beta * rv)
        }
        EpilogueNode::Relu(inner) => {
            eval_evt_post_swiglu(inner, row, out_col, raw_n, out_n, accum_up, accum_gate, aux_vecs)
                .max(0.0)
        }
        EpilogueNode::Gelu(inner) => gelu_f32(eval_evt_post_swiglu(
            inner, row, out_col, raw_n, out_n, accum_up, accum_gate, aux_vecs,
        )),
        EpilogueNode::Silu(inner) => silu_f32(eval_evt_post_swiglu(
            inner, row, out_col, raw_n, out_n, accum_up, accum_gate, aux_vecs,
        )),
        EpilogueNode::SwiGluInterleaved(inner) => {
            let col_up = 2 * out_col;
            let col_gate = col_up + 1;
            let up = eval_evt_pre_swiglu(inner, row, col_up, raw_n, accum_up, aux_vecs);
            let gate = eval_evt_pre_swiglu(inner, row, col_gate, raw_n, accum_gate, aux_vecs);
            silu_f32(gate) * up
        }
        EpilogueNode::QuantizeFp8E4m3 { inv_scale, inner } => {
            let v = eval_evt_post_swiglu(
                inner, row, out_col, raw_n, out_n, accum_up, accum_gate, aux_vecs,
            );
            quant_dequant_fp8_e4m3_f32(v, *inv_scale)
        }
        EpilogueNode::RoundBf16(inner) => round_bf16_f32(eval_evt_post_swiglu(
            inner, row, out_col, raw_n, out_n, accum_up, accum_gate, aux_vecs,
        )),
    }
}

/// Multi-core tiled CPU PVT/EVT GEMM evaluating the full `EpilogueNode` DAG directly from L1
/// tile accumulators without allocating an intermediate `[M, N]` or `[M, 2*D_ff]` tensor.
#[allow(clippy::too_many_arguments)]
pub fn cpu_evt_matmul(
    ctx: &ComputeContext,
    cpu: &CpuDevice,
    a: &DenseTensor,
    b: &DenseTensor,
    transpose_b: bool,
    aux_tensors: &[&DenseTensor],
    plan: &EvtPlan,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let (a_eff, eff_m, eff_k) = cpu_apply_prologue_a(ctx, a, plan.prologue_a())?;
    let b_vec = b.to_f32_vec(ctx)?;
    let raw_n = if transpose_b { b.dims()[0] } else { b.dims()[1] };
    let out_n = out.dims()[1];
    let has_swiglu = plan.has_swiglu_interleaved();

    let mut aux_vecs = Vec::with_capacity(aux_tensors.len());
    for t in aux_tensors {
        aux_vecs.push(t.to_f32_vec(ctx)?);
    }

    let out_s = out.as_host_f32_mut()?;
    let epi = plan.epilogue();
    const TILE_N: usize = 32; // Even tile size guarantees paired (up, gate) columns stay together

    cpu.pool()
        .parallel_for_chunks_mut(&mut out_s[..eff_m * out_n], out_n, 4, |row, out_row| {
            let a_row = &a_eff[row * eff_k..(row + 1) * eff_k];
            let mut acc_tile = [0.0f32; TILE_N];
            let mut col_base = 0usize;

            while col_base < raw_n {
                let tn = (raw_n - col_base).min(TILE_N);
                acc_tile[..tn].fill(0.0);

                if transpose_b {
                    for (local_c, acc_slot) in acc_tile.iter_mut().enumerate().take(tn) {
                        let col = col_base + local_c;
                        let b_row = &b_vec[col * eff_k..(col + 1) * eff_k];
                        let mut sum = 0.0f32;
                        for kk in 0..eff_k {
                            sum = a_row[kk].mul_add(b_row[kk], sum);
                        }
                        *acc_slot = sum;
                    }
                } else {
                    for kk in 0..eff_k {
                        let av = a_row[kk];
                        let b_slice = &b_vec[kk * raw_n + col_base..kk * raw_n + col_base + tn];
                        for (acc_slot, &bv) in acc_tile.iter_mut().take(tn).zip(b_slice.iter()) {
                            *acc_slot = av.mul_add(bv, *acc_slot);
                        }
                    }
                }

                if has_swiglu {
                    let pairs = tn / 2;
                    let pair_base = col_base / 2;
                    for p in 0..pairs {
                        let out_col = pair_base + p;
                        out_row[out_col] = eval_evt_post_swiglu(
                            epi,
                            row,
                            out_col,
                            raw_n,
                            out_n,
                            acc_tile[2 * p],
                            acc_tile[2 * p + 1],
                            &aux_vecs,
                        );
                    }
                } else {
                    for (local_c, &acc_val) in acc_tile.iter().enumerate().take(tn) {
                        let col = col_base + local_c;
                        out_row[col] = eval_evt_pre_swiglu(epi, row, col, raw_n, acc_val, &aux_vecs);
                    }
                }
                col_base += tn;
            }
        });

    Ok(())
}

/// Applies SubCubic-LLM low-precision operand quantization to a `[rows, cols]` sub-matrix.
///
/// - `Fp32`: exact identity
/// - `Bf16`: exact IEEE BF16 round-to-nearest-even
/// - `Fp8E4m3Bf16Out`: per-submatrix dynamic symmetric FP8 E4M3FN (`scale = amax / 448.0`)
/// - `Fp4E2m1Bf16Out`: OCP MXFP4/NVFP4 block-16 microscaling along the contraction axis
///   (`k_is_cols == true` for A-side `[half_m, half_k]`, `false` for B-side `[half_k, half_n]`).
pub fn quantize_submatrix_inplace(
    data: &mut [f32],
    rows: usize,
    cols: usize,
    precision: SubCubicPrecisionMode,
    k_is_cols: bool,
) {
    match precision {
        SubCubicPrecisionMode::Fp32 => {}
        SubCubicPrecisionMode::Bf16 => {
            for v in data.iter_mut() {
                *v = round_bf16_f32(*v);
            }
        }
        SubCubicPrecisionMode::Fp8E4m3Bf16Out => {
            if k_is_cols {
                // Per-row (per-token) dynamic symmetric FP8 E4M3FN scaling for A-side operands
                for r in 0..rows {
                    let row = &mut data[r * cols..(r + 1) * cols];
                    let mut amax = 0.0f32;
                    for &v in row.iter() {
                        amax = amax.max(v.abs());
                    }
                    if amax > 1e-12f32 {
                        let inv_scale = 448.0f32 / amax;
                        for v in row.iter_mut() {
                            *v = quant_dequant_fp8_e4m3_f32(*v, inv_scale);
                        }
                    }
                }
            } else {
                // Per-column (per-output-channel) dynamic symmetric FP8 E4M3FN scaling for B-side operands
                for c in 0..cols {
                    let mut amax = 0.0f32;
                    for r in 0..rows {
                        amax = amax.max(data[r * cols + c].abs());
                    }
                    if amax > 1e-12f32 {
                        let inv_scale = 448.0f32 / amax;
                        for r in 0..rows {
                            let slot = &mut data[r * cols + c];
                            *slot = quant_dequant_fp8_e4m3_f32(*slot, inv_scale);
                        }
                    }
                }
            }
        }
        SubCubicPrecisionMode::Fp4E2m1Bf16Out => {
            const BLOCK: usize = 16;
            if k_is_cols {
                for r in 0..rows {
                    let row = &mut data[r * cols..(r + 1) * cols];
                    let mut c0 = 0usize;
                    while c0 < cols {
                        let c1 = (c0 + BLOCK).min(cols);
                        let mut amax = 0.0f32;
                        for &v in &row[c0..c1] {
                            amax = amax.max(v.abs());
                        }
                        if amax > 1e-12f32 {
                            let inv_scale = 6.0f32 / amax;
                            for v in &mut row[c0..c1] {
                                *v = quant_dequant_fp4_e2m1_f32(*v, inv_scale);
                            }
                        }
                        c0 = c1;
                    }
                }
            } else {
                for c in 0..cols {
                    let mut r0 = 0usize;
                    while r0 < rows {
                        let r1 = (r0 + BLOCK).min(rows);
                        let mut amax = 0.0f32;
                        for r in r0..r1 {
                            amax = amax.max(data[r * cols + c].abs());
                        }
                        if amax > 1e-12f32 {
                            let inv_scale = 6.0f32 / amax;
                            for r in r0..r1 {
                                let slot = &mut data[r * cols + c];
                                *slot = quant_dequant_fp4_e2m1_f32(*slot, inv_scale);
                            }
                        }
                        r0 = r1;
                    }
                }
            }
        }
    }
}

/// Fused K1 A-side Winograd input sums (`[A00, A01, A11, S0, S1, S2, S3]`) on host slices.
///
/// Exact Winograd equations:
/// - `S0 = A10 + A11`
/// - `S1 = S0 - A00`
/// - `S2 = A00 - A10`
/// - `S3 = A01 - S1`
#[allow(clippy::too_many_arguments)]
pub fn cpu_subcubic_k1_input_sums_slice(
    a: &[f32],
    m: usize,
    k: usize,
    half_m: usize,
    half_k: usize,
    row_perm: Option<&[usize]>,
    k_perm: Option<&[usize]>,
    precision: SubCubicPrecisionMode,
) -> [Vec<f32>; 7] {
    let len = half_m * half_k;
    let mut a00 = vec![0.0f32; len];
    let mut a01 = vec![0.0f32; len];
    let mut a11 = vec![0.0f32; len];
    let mut s0 = vec![0.0f32; len];
    let mut s1 = vec![0.0f32; len];
    let mut s2 = vec![0.0f32; len];
    let mut s3 = vec![0.0f32; len];

    for r in 0..half_m {
        let r1 = r + half_m;
        let src_r0 = if r < m {
            Some(row_perm.map_or(r, |p| p[r]))
        } else {
            None
        };
        let src_r1 = if r1 < m {
            Some(row_perm.map_or(r1, |p| p[r1]))
        } else {
            None
        };

        let base = r * half_k;
        for c in 0..half_k {
            let c1 = c + half_k;
            let src_c0 = if c < k {
                Some(k_perm.map_or(c, |p| p[c]))
            } else {
                None
            };
            let src_c1 = if c1 < k {
                Some(k_perm.map_or(c1, |p| p[c1]))
            } else {
                None
            };

            let v00 = match (src_r0, src_c0) {
                (Some(rr), Some(cc)) => a[rr * k + cc],
                _ => 0.0,
            };
            let v01 = match (src_r0, src_c1) {
                (Some(rr), Some(cc)) => a[rr * k + cc],
                _ => 0.0,
            };
            let v10 = match (src_r1, src_c0) {
                (Some(rr), Some(cc)) => a[rr * k + cc],
                _ => 0.0,
            };
            let v11 = match (src_r1, src_c1) {
                (Some(rr), Some(cc)) => a[rr * k + cc],
                _ => 0.0,
            };

            let vs0 = v10 + v11;
            let vs1 = vs0 - v00;
            let vs2 = v00 - v10;
            let vs3 = v01 - vs1;

            let idx = base + c;
            a00[idx] = v00;
            a01[idx] = v01;
            a11[idx] = v11;
            s0[idx] = vs0;
            s1[idx] = vs1;
            s2[idx] = vs2;
            s3[idx] = vs3;
        }
    }

    let mut bufs = [a00, a01, a11, s0, s1, s2, s3];
    for buf in &mut bufs {
        quantize_submatrix_inplace(buf, half_m, half_k, precision, true);
    }
    bufs
}

/// Fused B-side Winograd input sums (`[B00, B10, B11, T0, T1, T2, T3]`) on host slices.
///
/// Exact Winograd equations:
/// - `T0 = B01 - B00`
/// - `T1 = B11 - T0`
/// - `T2 = B11 - B01`
/// - `T3 = B10 - T1`
#[allow(clippy::too_many_arguments)]
pub fn cpu_subcubic_w_input_sums_slice(
    b: &[f32],
    k: usize,
    n: usize,
    half_k: usize,
    half_n: usize,
    k_perm: Option<&[usize]>,
    col_perm: Option<&[usize]>,
    precision: SubCubicPrecisionMode,
) -> [Vec<f32>; 7] {
    let len = half_k * half_n;
    let mut b00 = vec![0.0f32; len];
    let mut b10 = vec![0.0f32; len];
    let mut b11 = vec![0.0f32; len];
    let mut t0 = vec![0.0f32; len];
    let mut t1 = vec![0.0f32; len];
    let mut t2 = vec![0.0f32; len];
    let mut t3 = vec![0.0f32; len];

    for r in 0..half_k {
        let r1 = r + half_k;
        let src_r0 = if r < k {
            Some(k_perm.map_or(r, |p| p[r]))
        } else {
            None
        };
        let src_r1 = if r1 < k {
            Some(k_perm.map_or(r1, |p| p[r1]))
        } else {
            None
        };

        let base = r * half_n;
        for c in 0..half_n {
            let c1 = c + half_n;
            let src_c0 = if c < n {
                Some(col_perm.map_or(c, |p| p[c]))
            } else {
                None
            };
            let src_c1 = if c1 < n {
                Some(col_perm.map_or(c1, |p| p[c1]))
            } else {
                None
            };

            let v00 = match (src_r0, src_c0) {
                (Some(rr), Some(cc)) => b[rr * n + cc],
                _ => 0.0,
            };
            let v01 = match (src_r0, src_c1) {
                (Some(rr), Some(cc)) => b[rr * n + cc],
                _ => 0.0,
            };
            let v10 = match (src_r1, src_c0) {
                (Some(rr), Some(cc)) => b[rr * n + cc],
                _ => 0.0,
            };
            let v11 = match (src_r1, src_c1) {
                (Some(rr), Some(cc)) => b[rr * n + cc],
                _ => 0.0,
            };

            let vt0 = v01 - v00;
            let vt1 = v11 - vt0;
            let vt2 = v11 - v01;
            let vt3 = v10 - vt1;

            let idx = base + c;
            b00[idx] = v00;
            b10[idx] = v10;
            b11[idx] = v11;
            t0[idx] = vt0;
            t1[idx] = vt1;
            t2[idx] = vt2;
            t3[idx] = vt3;
        }
    }

    let mut bufs = [b00, b10, b11, t0, t1, t2, t3];
    for buf in &mut bufs {
        quantize_submatrix_inplace(buf, half_k, half_n, precision, false);
    }
    bufs
}

/// Fused K4 output assembly (`U1..U7 -> C00, C01, C10, C11`) with optional inverse row/col
/// unpermutation, optional BF16 output preservation, and optional register-fused
/// `SwiGluInterleaved` (`out[i, j] = silu(gate) * up` without materializing `[M, 2*D_ff]`).
#[allow(clippy::too_many_arguments)]
pub fn cpu_subcubic_k4_output_combine(
    cpu: &CpuDevice,
    m_prods: [&[f32]; 7],
    m: usize,
    n: usize,
    half_m: usize,
    half_n: usize,
    inv_row_perm: Option<&[usize]>,
    inv_col_perm: Option<&[usize]>,
    round_bf16: bool,
    swiglu_interleaved: bool,
    out: &mut [f32],
) -> ComputeResult<()> {
    let out_n = if swiglu_interleaved { n / 2 } else { n };
    let half_out_n = if swiglu_interleaved { half_n / 2 } else { half_n };
    if out.len() != m * out_n {
        return Err(ComputeError::InvalidArgument(
            "cpu_subcubic_k4_output_combine output length mismatch",
        ));
    }

    let [m0, m1, m2, m3, m4, m5, m6] = m_prods;

    #[inline(always)]
    fn eval_quad(
        quad_r: usize,
        quad_c: usize,
        idx: usize,
        m0: &[f32],
        m1: &[f32],
        m2: &[f32],
        m3: &[f32],
        m4: &[f32],
        m5: &[f32],
        m6: &[f32],
    ) -> f32 {
        match (quad_r, quad_c) {
            (0, 0) => m0[idx] + m1[idx],                            // C00 = U1 = M0 + M1
            (0, 1) => ((m0[idx] + m3[idx]) + m2[idx]) + m5[idx],    // C01 = U7 = (U2 + M2) + M5
            (1, 0) => ((m0[idx] + m3[idx]) + m4[idx]) + m6[idx],    // C10 = U4 = (U2 + M4) + M6
            _ => ((m0[idx] + m3[idx]) + m4[idx]) + m2[idx],         // C11 = U5 = (U2 + M4) + M2
        }
    }

    cpu.pool()
        .parallel_for_chunks_mut(&mut out[..m * out_n], out_n, 4, |orig_r, out_row| {
            let perm_r = inv_row_perm.map_or(orig_r, |inv| inv[orig_r]);
            let (quad_r, local_r) = if perm_r < half_m {
                (0usize, perm_r)
            } else {
                (1usize, perm_r - half_m)
            };
            let row_base = local_r * half_n;

            if swiglu_interleaved {
                for (orig_c, dst) in out_row.iter_mut().enumerate().take(out_n) {
                    let perm_c = inv_col_perm.map_or(orig_c, |inv| inv[orig_c]);
                    let (quad_c, local_pair_c) = if perm_c < half_out_n {
                        (0usize, perm_c)
                    } else {
                        (1usize, perm_c - half_out_n)
                    };
                    let idx_up = row_base + 2 * local_pair_c;
                    let idx_gate = idx_up + 1;
                    let up = eval_quad(quad_r, quad_c, idx_up, m0, m1, m2, m3, m4, m5, m6);
                    let gate = eval_quad(quad_r, quad_c, idx_gate, m0, m1, m2, m3, m4, m5, m6);
                    let val = silu_f32(gate) * up;
                    *dst = if round_bf16 { round_bf16_f32(val) } else { val };
                }
            } else {
                for (orig_c, dst) in out_row.iter_mut().enumerate().take(out_n) {
                    let perm_c = inv_col_perm.map_or(orig_c, |inv| inv[orig_c]);
                    let (quad_c, local_c) = if perm_c < half_out_n {
                        (0usize, perm_c)
                    } else {
                        (1usize, perm_c - half_out_n)
                    };
                    let idx = row_base + local_c;
                    let val = eval_quad(quad_r, quad_c, idx, m0, m1, m2, m3, m4, m5, m6);
                    *dst = if round_bf16 { round_bf16_f32(val) } else { val };
                }
            }
        });

    Ok(())
}

/// Packs `w_up: [K, D_ff]` and `w_gate: [K, D_ff]` into column-interleaved `[K, 2*D_ff]`
/// (`col 2j = w_up[:, j]`, `col 2j+1 = w_gate[:, j]`) in parallel across rows.
pub fn cpu_pack_swiglu_interleaved(
    cpu: &CpuDevice,
    w_up: &[f32],
    w_gate: &[f32],
    k: usize,
    d_ff: usize,
    out: &mut [f32],
) -> ComputeResult<()> {
    let out_cols = 2 * d_ff;
    if w_up.len() != k * d_ff || w_gate.len() != k * d_ff || out.len() != k * out_cols {
        return Err(ComputeError::InvalidArgument(
            "cpu_pack_swiglu_interleaved buffer length mismatch",
        ));
    }
    cpu.pool()
        .parallel_for_chunks_mut(&mut out[..k * out_cols], out_cols, 4, |row, out_row| {
            let u_row = &w_up[row * d_ff..(row + 1) * d_ff];
            let g_row = &w_gate[row * d_ff..(row + 1) * d_ff];
            for j in 0..d_ff {
                out_row[2 * j] = u_row[j];
                out_row[2 * j + 1] = g_row[j];
            }
        });
    Ok(())
}
