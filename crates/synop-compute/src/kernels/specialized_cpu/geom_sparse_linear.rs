//! CPU TripletMarginLoss, E(3) spherical harmonics / CG tensor product, SparseConv3d,
//! and linear attention recurrence kernels.

use synop_hal::CpuDevice;

use crate::tensor::{ComputeResult, DenseTensor};

// ============================================================================
// 7. TripletMarginLoss (`anchor[B, D], positive[B, D], negative[B, D]`)
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub fn cpu_triplet_margin_fwd_bwd_f32(
    anchor: &DenseTensor,
    positive: &DenseTensor,
    negative: &DenseTensor,
    margin: f32,
    eps: f32,
    da: &mut DenseTensor,
    dp: &mut DenseTensor,
    dn: &mut DenseTensor,
) -> ComputeResult<f32> {
    let (b, d) = (anchor.dims()[0], anchor.dims()[1]);
    let a_s = anchor.as_host_f32()?;
    let p_s = positive.as_host_f32()?;
    let n_s = negative.as_host_f32()?;
    let das = da.as_host_f32_mut()?;
    let dps = dp.as_host_f32_mut()?;
    let dns = dn.as_host_f32_mut()?;
    das.fill(0.0);
    dps.fill(0.0);
    dns.fill(0.0);

    let inv_b = 1.0f32 / (b as f32);
    let mut total = 0.0f64;
    for bi in 0..b {
        let base = bi * d;
        let mut sq_ap = eps as f64;
        let mut sq_an = eps as f64;
        for j in 0..d {
            let dap = (a_s[base + j] - p_s[base + j]) as f64;
            let dan = (a_s[base + j] - n_s[base + j]) as f64;
            sq_ap += dap * dap;
            sq_an += dan * dan;
        }
        let d_ap = sq_ap.sqrt() as f32;
        let d_an = sq_an.sqrt() as f32;
        let raw = d_ap - d_an + margin;
        if raw > 0.0 {
            total += raw as f64;
            for j in 0..d {
                let g_ap = (a_s[base + j] - p_s[base + j]) / d_ap;
                let g_an = (a_s[base + j] - n_s[base + j]) / d_an;
                das[base + j] = (g_ap - g_an) * inv_b;
                dps[base + j] = -g_ap * inv_b;
                dns[base + j] = g_an * inv_b;
            }
        }
    }
    Ok((total / b as f64) as f32)
}

// ============================================================================
// 8. 3D Spherical Harmonics (l=0,1,2) & E(3)/SE(3) Clebsch-Gordan Tensor Product
// ============================================================================

/// Computes real orthonormal 3D spherical harmonics Y_{lm}(r_hat) for l in {0, 1, 2} (9 components).
/// Input: `coords[N, 3]` (strictly FP32 `(x, y, z)`). Output: `y_sh[N, 9]`.
/// Basis order (e3nn convention):
/// - idx 0: l=0: 1
/// - idx 1..4: l=1: sqrt(3) * [y, z, x]
/// - idx 4..9: l=2: sqrt(15) * [xy, yz, (2z^2 - x^2 - y^2)/(2*sqrt(3)), xz, (x^2 - y^2)/2]
pub fn cpu_spherical_harmonics_l012_f32(
    coords: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = coords.dims()[0];
    let cs = coords.as_host_f32()?;
    let os = out.as_host_f32_mut()?;
    let s3 = 3.0f32.sqrt();
    let s5_half = 5.0f32.sqrt() * 0.5;
    let s15 = 15.0f32.sqrt();
    let s15_half = s15 * 0.5;
    for i in 0..n {
        let x = cs[i * 3];
        let y = cs[i * 3 + 1];
        let z = cs[i * 3 + 2];
        let inv_r = 1.0f32 / (x * x + y * y + z * z + 1e-12f32).sqrt();
        let ux = x * inv_r;
        let uy = y * inv_r;
        let uz = z * inv_r;
        let o = i * 9;
        os[o] = 1.0;
        os[o + 1] = s3 * uy;
        os[o + 2] = s3 * uz;
        os[o + 3] = s3 * ux;
        os[o + 4] = s15 * ux * uy;
        os[o + 5] = s15 * uy * uz;
        os[o + 6] = s5_half * (2.0 * uz * uz - ux * ux - uy * uy);
        os[o + 7] = s15 * ux * uz;
        os[o + 8] = s15_half * (ux * ux - uy * uy);
    }
    Ok(())
}

/// Exact SO(3)-equivariant Clebsch-Gordan Tensor Product over irreps `0⊕1⊕2` (9 components).
/// - `x`: `[N, C_in, 9]`
/// - `y_sh`: `[N, 9]`
/// - `w`: `[C_out, C_in, 9]` (learnable scalar weights for the 9 equivariant CG paths)
/// - `out`: `[N, C_out, 9]`
pub fn cpu_e3_cg_tp_fwd_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    y_sh: &DenseTensor,
    w: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = x.dims()[0];
    let c_in = x.dims()[1];
    let c_out = w.dims()[0];
    let xs = x.as_host_f32()?;
    let ys = y_sh.as_host_f32()?;
    let ws = w.as_host_f32()?;
    let os = out.as_host_f32_mut()?;

    let inv_s2 = 1.0f32 / 2.0f32.sqrt();
    let inv_s3 = 1.0f32 / 3.0f32.sqrt();
    let inv_s5 = 1.0f32 / 5.0f32.sqrt();
    let inv_s6 = 1.0f32 / 6.0f32.sqrt();

    cpu.pool()
        .parallel_for_chunks_mut(&mut os[..n * c_out * 9], 9, 16, |no, out_9| {
            let ni = no / c_out;
            let oc = no % c_out;
            let yb = ni * 9;
            let y0 = ys[yb];
            let y1 = ys[yb + 1]; // y
            let y2 = ys[yb + 2]; // z
            let y3 = ys[yb + 3]; // x
            let y4 = ys[yb + 4];
            let y5 = ys[yb + 5];
            let y6 = ys[yb + 6];
            let y7 = ys[yb + 7];
            let y8 = ys[yb + 8];

            let mut acc = [0.0f32; 9];
            for ic in 0..c_in {
                let xb = (ni * c_in + ic) * 9;
                let wb = (oc * c_in + ic) * 9;
                let x0 = xs[xb];
                let x1 = xs[xb + 1]; // y
                let x2 = xs[xb + 2]; // z
                let x3 = xs[xb + 3]; // x
                let x4 = xs[xb + 4];
                let x5 = xs[xb + 5];
                let x6 = xs[xb + 6];
                let x7 = xs[xb + 7];
                let x8 = xs[xb + 8];

                let w0 = ws[wb];
                let w1 = ws[wb + 1];
                let w2 = ws[wb + 2];
                let w3 = ws[wb + 3];
                let w4 = ws[wb + 4];
                let w5 = ws[wb + 5];
                let w6 = ws[wb + 6];
                let w7 = ws[wb + 7];
                let w8 = ws[wb + 8];

                // l=0 outputs: 0x0->0, 1x1->0, 2x2->0
                let dot1 = (x1 * y1 + x2 * y2 + x3 * y3) * inv_s3;
                let dot2 = (x4 * y4 + x5 * y5 + x6 * y6 + x7 * y7 + x8 * y8) * inv_s5;
                acc[0] += w0 * (x0 * y0) + w1 * dot1 + w2 * dot2;

                // l=1 outputs (y, z, x): 0x1->1, 1x0->1, 1x1->1 (cross product)
                let c_y = (x2 * y3 - x3 * y2) * inv_s2;
                let c_z = (x3 * y1 - x1 * y3) * inv_s2;
                let c_x = (x1 * y2 - x2 * y1) * inv_s2;
                acc[1] += w3 * (x0 * y1) + w4 * (x1 * y0) + w5 * c_y;
                acc[2] += w3 * (x0 * y2) + w4 * (x2 * y0) + w5 * c_z;
                acc[3] += w3 * (x0 * y3) + w4 * (x3 * y0) + w5 * c_x;

                // l=2 outputs: 0x2->2, 2x0->2, 1x1->2 (symmetric traceless)
                let t4 = (x3 * y1 + x1 * y3) * inv_s2;
                let t5 = (x1 * y2 + x2 * y1) * inv_s2;
                let t6 = (2.0 * x2 * y2 - x3 * y3 - x1 * y1) * inv_s6;
                let t7 = (x3 * y2 + x2 * y3) * inv_s2;
                let t8 = (x3 * y3 - x1 * y1) * inv_s2;
                acc[4] += w6 * (x0 * y4) + w7 * (x4 * y0) + w8 * t4;
                acc[5] += w6 * (x0 * y5) + w7 * (x5 * y0) + w8 * t5;
                acc[6] += w6 * (x0 * y6) + w7 * (x6 * y0) + w8 * t6;
                acc[7] += w6 * (x0 * y7) + w7 * (x7 * y0) + w8 * t7;
                acc[8] += w6 * (x0 * y8) + w7 * (x8 * y0) + w8 * t8;
            }
            out_9.copy_from_slice(&acc);
        });
    Ok(())
}

/// Exact analytical backward pass for `e3_cg_tp`: computes `dx`, `dy_sh`, and `dw`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_e3_cg_tp_bwd_f32(
    _cpu: &CpuDevice,
    dy: &DenseTensor,
    x: &DenseTensor,
    y_sh: &DenseTensor,
    w: &DenseTensor,
    dx: &mut DenseTensor,
    dy_sh: &mut DenseTensor,
    dw: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = x.dims()[0];
    let c_in = x.dims()[1];
    let c_out = w.dims()[0];
    let dys = dy.as_host_f32()?;
    let xs = x.as_host_f32()?;
    let ys = y_sh.as_host_f32()?;
    let ws = w.as_host_f32()?;
    let dxs = dx.as_host_f32_mut()?;
    let dysh = dy_sh.as_host_f32_mut()?;
    let dws = dw.as_host_f32_mut()?;
    dxs.fill(0.0);
    dysh.fill(0.0);
    dws.fill(0.0);

    let inv_s2 = 1.0f32 / 2.0f32.sqrt();
    let inv_s3 = 1.0f32 / 3.0f32.sqrt();
    let inv_s5 = 1.0f32 / 5.0f32.sqrt();
    let inv_s6 = 1.0f32 / 6.0f32.sqrt();

    for ni in 0..n {
        let yb = ni * 9;
        let (y0, y1, y2, y3) = (ys[yb], ys[yb + 1], ys[yb + 2], ys[yb + 3]);
        let (y4, y5, y6, y7, y8) = (ys[yb + 4], ys[yb + 5], ys[yb + 6], ys[yb + 7], ys[yb + 8]);

        for oc in 0..c_out {
            let ob = (ni * c_out + oc) * 9;
            let (g0, g1, g2, g3) = (dys[ob], dys[ob + 1], dys[ob + 2], dys[ob + 3]);
            let (g4, g5, g6, g7, g8) =
                (dys[ob + 4], dys[ob + 5], dys[ob + 6], dys[ob + 7], dys[ob + 8]);

            for ic in 0..c_in {
                let xb = (ni * c_in + ic) * 9;
                let wb = (oc * c_in + ic) * 9;
                let (x0, x1, x2, x3) = (xs[xb], xs[xb + 1], xs[xb + 2], xs[xb + 3]);
                let (x4, x5, x6, x7, x8) =
                    (xs[xb + 4], xs[xb + 5], xs[xb + 6], xs[xb + 7], xs[xb + 8]);
                let (w0, w1, w2) = (ws[wb], ws[wb + 1], ws[wb + 2]);
                let (w3, w4, w5) = (ws[wb + 3], ws[wb + 4], ws[wb + 5]);
                let (w6, w7, w8) = (ws[wb + 6], ws[wb + 7], ws[wb + 8]);

                // dW
                dws[wb] += g0 * (x0 * y0);
                dws[wb + 1] += g0 * (x1 * y1 + x2 * y2 + x3 * y3) * inv_s3;
                dws[wb + 2] += g0 * (x4 * y4 + x5 * y5 + x6 * y6 + x7 * y7 + x8 * y8) * inv_s5;
                dws[wb + 3] += x0 * (g1 * y1 + g2 * y2 + g3 * y3);
                dws[wb + 4] += y0 * (g1 * x1 + g2 * x2 + g3 * x3);
                dws[wb + 5] += (g1 * (x2 * y3 - x3 * y2)
                    + g2 * (x3 * y1 - x1 * y3)
                    + g3 * (x1 * y2 - x2 * y1))
                    * inv_s2;
                dws[wb + 6] += x0 * (g4 * y4 + g5 * y5 + g6 * y6 + g7 * y7 + g8 * y8);
                dws[wb + 7] += y0 * (g4 * x4 + g5 * x5 + g6 * x6 + g7 * x7 + g8 * x8);
                dws[wb + 8] += g4 * (x3 * y1 + x1 * y3) * inv_s2
                    + g5 * (x1 * y2 + x2 * y1) * inv_s2
                    + g6 * (2.0 * x2 * y2 - x3 * y3 - x1 * y1) * inv_s6
                    + g7 * (x3 * y2 + x2 * y3) * inv_s2
                    + g8 * (x3 * y3 - x1 * y1) * inv_s2;

                // dX
                let gw1 = g0 * w1 * inv_s3;
                let gw2 = g0 * w2 * inv_s5;
                let gw5 = w5 * inv_s2;
                let gw8_2 = w8 * inv_s2;
                let gw8_6 = w8 * inv_s6;

                dxs[xb] += g0 * w0 * y0
                    + w3 * (g1 * y1 + g2 * y2 + g3 * y3)
                    + w6 * (g4 * y4 + g5 * y5 + g6 * y6 + g7 * y7 + g8 * y8);
                dxs[xb + 1] += gw1 * y1
                    + w4 * g1 * y0
                    + gw5 * (g3 * y2 - g2 * y3)
                    + gw8_2 * (g4 * y3 + g5 * y2 - g8 * y1)
                    - gw8_6 * g6 * y1;
                dxs[xb + 2] += gw1 * y2
                    + w4 * g2 * y0
                    + gw5 * (g1 * y3 - g3 * y1)
                    + gw8_2 * (g5 * y1 + g7 * y3)
                    + gw8_6 * (2.0 * g6 * y2);
                dxs[xb + 3] += gw1 * y3
                    + w4 * g3 * y0
                    + gw5 * (g2 * y1 - g1 * y2)
                    + gw8_2 * (g4 * y1 + g7 * y2 + g8 * y3)
                    - gw8_6 * g6 * y3;
                dxs[xb + 4] += gw2 * y4 + w7 * g4 * y0;
                dxs[xb + 5] += gw2 * y5 + w7 * g5 * y0;
                dxs[xb + 6] += gw2 * y6 + w7 * g6 * y0;
                dxs[xb + 7] += gw2 * y7 + w7 * g7 * y0;
                dxs[xb + 8] += gw2 * y8 + w7 * g8 * y0;

                // dY_sh
                dysh[yb] += g0 * w0 * x0
                    + w4 * (g1 * x1 + g2 * x2 + g3 * x3)
                    + w7 * (g4 * x4 + g5 * x5 + g6 * x6 + g7 * x7 + g8 * x8);
                dysh[yb + 1] += gw1 * x1
                    + w3 * g1 * x0
                    + gw5 * (g2 * x3 - g3 * x2)
                    + gw8_2 * (g4 * x3 + g5 * x2 - g8 * x1)
                    - gw8_6 * g6 * x1;
                dysh[yb + 2] += gw1 * x2
                    + w3 * g2 * x0
                    + gw5 * (g3 * x1 - g1 * x3)
                    + gw8_2 * (g5 * x1 + g7 * x3)
                    + gw8_6 * (2.0 * g6 * x2);
                dysh[yb + 3] += gw1 * x3
                    + w3 * g3 * x0
                    + gw5 * (g1 * x2 - g2 * x1)
                    + gw8_2 * (g4 * x1 + g7 * x2 + g8 * x3)
                    - gw8_6 * g6 * x3;
                dysh[yb + 4] += gw2 * x4 + w6 * g4 * x0;
                dysh[yb + 5] += gw2 * x5 + w6 * g5 * x0;
                dysh[yb + 6] += gw2 * x6 + w6 * g6 * x0;
                dysh[yb + 7] += gw2 * x7 + w6 * g7 * x0;
                dysh[yb + 8] += gw2 * x8 + w6 * g8 * x0;
            }
        }
    }
    Ok(())
}

// ============================================================================
// 9. 3D Sparse Voxel Rulebook Submanifold Convolution (Zero-Atomic CSR/CSC/Tap)
// ============================================================================

/// Forward: `out[out_idx, oc] = bias[oc] + sum_{r in out_ptr[out_idx]} feats[in_idx, ic] * w[tap, ic, oc]`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_sparse_conv3d_fwd_f32(
    cpu: &CpuDevice,
    feats: &DenseTensor,
    weight: &DenseTensor,
    bias: Option<&DenseTensor>,
    out_ptr: &DenseTensor,
    out_in: &DenseTensor,
    out_tap: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n_active = feats.dims()[0];
    let c_in = feats.dims()[1];
    let c_out = weight.dims()[2];
    let fs = feats.as_host_f32()?;
    let ws = weight.as_host_f32()?;
    let bs = match bias {
        Some(b) => Some(b.as_host_f32()?),
        None => None,
    };
    let ptrs = out_ptr.as_host_u32()?;
    let ins = out_in.as_host_u32()?;
    let taps = out_tap.as_host_u32()?;
    let os = out.as_host_f32_mut()?;

    cpu.pool()
        .parallel_for_chunks_mut(&mut os[..n_active * c_out], c_out, 8, |oi, out_row| {
            let start = ptrs[oi] as usize;
            let end = ptrs[oi + 1] as usize;
            for oc in 0..c_out {
                let mut acc = bs.map(|b| b[oc]).unwrap_or(0.0f32);
                for r in start..end {
                    let ii = ins[r] as usize;
                    let tap = taps[r] as usize;
                    let fb = ii * c_in;
                    let wb = tap * c_in * c_out;
                    for ic in 0..c_in {
                        acc += fs[fb + ic] * ws[wb + ic * c_out + oc];
                    }
                }
                out_row[oc] = acc;
            }
        });
    Ok(())
}

/// Backward: zero-atomic CSC `dFeats`, tap-grouped `dWeight`, and `dBias`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_sparse_conv3d_bwd_f32(
    cpu: &CpuDevice,
    dy: &DenseTensor,
    feats: &DenseTensor,
    weight: &DenseTensor,
    in_ptr: &DenseTensor,
    in_out: &DenseTensor,
    in_tap: &DenseTensor,
    tap_ptr: &DenseTensor,
    tap_in: &DenseTensor,
    tap_out: &DenseTensor,
    dfeats: &mut DenseTensor,
    dweight: &mut DenseTensor,
    dbias: Option<&mut DenseTensor>,
) -> ComputeResult<()> {
    let n_active = feats.dims()[0];
    let k_vol = weight.dims()[0];
    let c_in = weight.dims()[1];
    let c_out = weight.dims()[2];
    let dys = dy.as_host_f32()?;
    let fs = feats.as_host_f32()?;
    let ws = weight.as_host_f32()?;

    // 1. dFeats via CSC (grouped by in_idx)
    let i_ptrs = in_ptr.as_host_u32()?;
    let i_outs = in_out.as_host_u32()?;
    let i_taps = in_tap.as_host_u32()?;
    let dfs = dfeats.as_host_f32_mut()?;
    cpu.pool()
        .parallel_for_chunks_mut(&mut dfs[..n_active * c_in], c_in, 8, |ii, df_row| {
            let start = i_ptrs[ii] as usize;
            let end = i_ptrs[ii + 1] as usize;
            for (ic, df_slot) in df_row[..c_in].iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for r in start..end {
                    let oi = i_outs[r] as usize;
                    let tap = i_taps[r] as usize;
                    let dyb = oi * c_out;
                    let wb = (tap * c_in + ic) * c_out;
                    for oc in 0..c_out {
                        acc += dys[dyb + oc] * ws[wb + oc];
                    }
                }
                *df_slot = acc;
            }
        });

    // 2. dWeight via tap-grouped rules
    let t_ptrs = tap_ptr.as_host_u32()?;
    let t_ins = tap_in.as_host_u32()?;
    let t_outs = tap_out.as_host_u32()?;
    let dws = dweight.as_host_f32_mut()?;
    let total_w = k_vol * c_in * c_out;
    cpu.pool()
        .parallel_for_slice_mut(&mut dws[..total_w], 16, |i0, dw_chunk| {
            for (k, slot) in dw_chunk.iter_mut().enumerate() {
                let idx = i0 + k;
                let oc = idx % c_out;
                let ic = (idx / c_out) % c_in;
                let tap = idx / (c_in * c_out);
                let start = t_ptrs[tap] as usize;
                let end = t_ptrs[tap + 1] as usize;
                let mut acc = 0.0f32;
                for r in start..end {
                    let ii = t_ins[r] as usize;
                    let oi = t_outs[r] as usize;
                    acc += fs[ii * c_in + ic] * dys[oi * c_out + oc];
                }
                *slot = acc;
            }
        });

    // 3. dBias
    if let Some(db) = dbias {
        let dbs = db.as_host_f32_mut()?;
        dbs.fill(0.0);
        for oi in 0..n_active {
            let base = oi * c_out;
            for oc in 0..c_out {
                dbs[oc] += dys[base + oc];
            }
        }
    }
    Ok(())
}

/// Unified CPU kernel for Linear Attention / GLA / Mamba-2 SSD / DeltaNet / GDN / GDN-2 / KDA.
///
/// Parallelizes across all `B * H * D_v` independent state columns `S[b, h, :, vi]`:
/// - `q, k, k_erase`: `[B, H, T, D_k]`
/// - `v, y_out`:      `[B, H, T, D_v]`
/// - `alpha`:         `[B, H, T, 1]` (scalar decay) or `[B, H, T, D_k]` (vector channel decay: KDA/GLA/GDN-2)
/// - `beta`:          `[B, H, T]` (write/delta step size)
/// - `init_state`:    optional `[B, H, D_k, D_v]`
/// - `final_state`:   `[B, H, D_k, D_v]`
#[allow(clippy::too_many_arguments)]
pub fn cpu_linear_attn_recurrence_fwd_f32(
    cpu: &CpuDevice,
    q: &DenseTensor,
    k: &DenseTensor,
    k_erase: &DenseTensor,
    v: &DenseTensor,
    alpha: &DenseTensor,
    beta: &DenseTensor,
    init_state: Option<&DenseTensor>,
    y_out: &mut DenseTensor,
    final_state: &mut DenseTensor,
    decay_is_vec: bool,
    use_delta: bool,
) -> ComputeResult<()> {
    let qd = q.dims();
    let (b, h, t_len, d_k) = (qd[0], qd[1], qd[2], qd[3]);
    let d_v = v.dims()[3];

    let qs = q.as_host_f32()?;
    let ks = k.as_host_f32()?;
    let kes = k_erase.as_host_f32()?;
    let vs = v.as_host_f32()?;
    let als = alpha.as_host_f32()?;
    let bts = beta.as_host_f32()?;
    let init_s = match init_state {
        Some(st) => Some(st.as_host_f32()?),
        None => None,
    };
    let ys = y_out.as_host_f32_mut()?;
    let ss = final_state.as_host_f32_mut()?;
    let total_bh = b * h;
    let state_bh_len = d_k * d_v;
    if t_len == 0 {
        if let Some(init) = init_s {
            ss[..total_bh * state_bh_len].copy_from_slice(&init[..total_bh * state_bh_len]);
        } else {
            ss[..total_bh * state_bh_len].fill(0.0);
        }
        return Ok(());
    }
    let y_bh_len = t_len * d_v;

    cpu.pool().parallel_for_2_chunks_mut(
        &mut ys[..total_bh * y_bh_len],
        y_bh_len,
        &mut ss[..total_bh * state_bh_len],
        state_bh_len,
        1,
        |bh, y_bh, s_bh| {
            let mut col = vec![0.0f32; d_k];
            let state_bh_base = bh * state_bh_len;
            for vi in 0..d_v {
                if let Some(init) = init_s {
                    for di in 0..d_k {
                        col[di] = init[state_bh_base + di * d_v + vi];
                    }
                } else {
                    col.fill(0.0);
                }

                for t in 0..t_len {
                    let bht = bh * t_len + t;
                    let k_base = bht * d_k;
                    let v_val = vs[bht * d_v + vi];
                    let beta_t = bts[bht];

                    // 1. Decay S <- Diag(alpha_t) * S
                    if decay_is_vec {
                        let a_base = bht * d_k;
                        for di in 0..d_k {
                            col[di] *= als[a_base + di];
                        }
                    } else {
                        let g = als[bht];
                        for v in &mut col[..d_k] {
                            *v *= g;
                        }
                    }

                    // 2. Delta erasure u = (S_dec)^T k_erase, delta = beta * (v - u)
                    let delta = if use_delta {
                        let mut u = 0.0f32;
                        for di in 0..d_k {
                            u += kes[k_base + di] * col[di];
                        }
                        beta_t * (v_val - u)
                    } else {
                        beta_t * v_val
                    };

                    // 3. Rank-1 write S <- S + k * delta, and readout y = q^T S
                    let mut yv = 0.0f32;
                    for di in 0..d_k {
                        let s_new = col[di] + ks[k_base + di] * delta;
                        col[di] = s_new;
                        yv += qs[k_base + di] * s_new;
                    }
                    y_bh[t * d_v + vi] = yv;
                }

                for di in 0..d_k {
                    s_bh[di * d_v + vi] = col[di];
                }
            }
        },
    );
    Ok(())
}
